"""Cloud-native ARCO-ERA5 + HRRR-Zarr curation pipeline for OroFlow Phase 1.

Streams paired 25 km ERA5 inputs and 3 km HRRR targets for the 4 configured
256x256 US regions using parallel batched ERA5 reads and parallel tile-sliced
HRRR Zarr v2 reads, fixes HRRR LCC wind rotation and mid-2024 dtype shifts,
filters NOAA outage hours, packs monthly float16 shards, and uploads directly
to Hugging Face Datasets with automatic resume.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import gc
import json
import logging
from pathlib import Path
import time
from typing import Iterable

import numpy as np

from oroflow.config import (
    ARCO_ERA5_URL,
    ERA5_CHANNEL_NAMES,
    ERA5_PRESSURE_VARS,
    ERA5_SURFACE_VARS,
    G0,
    REGIONS,
    SPLITS,
    TARGET_CHANNEL_NAMES,
)
from oroflow.data.features import compute_terrain_features
from oroflow.data.grid import (
    ERA5ToHRRRRegridder,
    default_hrrr_xy,
    hrrr_xy_to_latlon,
    rotate_hrrr_wind_to_earth,
)
from oroflow.data.normalization import ChannelNormalizer, forward_refc_transform

logger = logging.getLogger(__name__)


def generate_timestamps(
    start_date: str,
    end_date: str,
    stride_hours: int = 6,
) -> list[datetime]:
    """Generate UTC timestamps from start_date..end_date inclusive at stride_hours."""
    start = datetime.fromisoformat(start_date).replace(tzinfo=timezone.utc)
    end = datetime.fromisoformat(end_date).replace(
        hour=23, minute=59, second=59, tzinfo=timezone.utc
    )
    out: list[datetime] = []
    cur = start
    delta = timedelta(hours=stride_hours)
    while cur <= end:
        out.append(cur)
        cur += delta
    return out


def group_by_year_month(timestamps: Iterable[datetime]) -> dict[str, list[datetime]]:
    """Group timestamps into 'YYYY_MM' buckets for monthly sharding."""
    groups: dict[str, list[datetime]] = {}
    for dt in timestamps:
        key = f"{dt.year:04d}_{dt.month:02d}"
        groups.setdefault(key, []).append(dt)
    return groups


def _is_valid_array(arr: np.ndarray, min_finite_frac: float = 0.999) -> bool:
    """Return True if array has >= min_finite_frac finite values (catches blank chunks)."""
    if arr.size == 0:
        return False
    finite_frac = float(np.isfinite(arr).mean())
    return finite_frac >= min_finite_frac


def _sanitize_array(arr: np.ndarray) -> np.ndarray:
    """Replace rare (<0.1%) NaN/Inf pixels with the finite median."""
    arr = np.asarray(arr, dtype=np.float32)
    mask = ~np.isfinite(arr)
    if mask.any():
        med = float(np.nanmedian(arr))
        arr = arr.copy()
        arr[mask] = med
    return arr


@dataclass
class RunningChannelStats:
    """Numerically stable running mean & variance across tiles."""

    num_channels: int
    count: int = 0
    sum_c: np.ndarray | None = None
    sum_sq_c: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.sum_c is None:
            self.sum_c = np.zeros(self.num_channels, dtype=np.float64)
        if self.sum_sq_c is None:
            self.sum_sq_c = np.zeros(self.num_channels, dtype=np.float64)

    def update(self, batch_nchw: np.ndarray) -> None:
        """Update stats from a (N, C, H, W) float32/float64 array."""
        arr = np.asarray(batch_nchw, dtype=np.float64)
        n_pix = arr.shape[0] * arr.shape[2] * arr.shape[3]
        self.count += n_pix
        self.sum_c += arr.sum(axis=(0, 2, 3))
        self.sum_sq_c += (arr * arr).sum(axis=(0, 2, 3))

    def finalize(self, log_channels: tuple[int, ...] = ()) -> ChannelNormalizer:
        if self.count == 0:
            raise ValueError("Cannot finalize RunningChannelStats with 0 samples.")
        mean = self.sum_c / self.count
        var = np.maximum(self.sum_sq_c / self.count - mean * mean, 1e-8)
        return ChannelNormalizer(
            mean=mean.astype(np.float32),
            std=np.sqrt(var).astype(np.float32),
            log_channels=log_channels,
        )


def open_arco_era5():
    """Open Google Cloud ARCO-ERA5 Zarr v3 store anonymously."""
    import xarray as xr

    return xr.open_dataset(
        ARCO_ERA5_URL,
        engine="zarr",
        consolidated=False,
        storage_options={"token": "anon"},
    )


def _era5_conus_view(ds_era5):
    lat_slice = (
        slice(58.0, 18.0)
        if float(ds_era5.latitude[0]) > float(ds_era5.latitude[-1])
        else slice(18.0, 58.0)
    )
    return ds_era5.sel(latitude=lat_slice, longitude=slice(220.0, 305.0))


def _open_hrrr_var(
    dt: datetime,
    level: str,
    var: str,
    fs,
) -> np.ndarray | None:
    """Load one full 2D HRRR surface analysis variable from s3://hrrrzarr (Zarr v2)."""
    import zarr

    ymd = dt.strftime("%Y%m%d")
    hh = dt.strftime("%H")
    path = f"hrrrzarr/sfc/{ymd}/{ymd}_{hh}z_anl.zarr/{level}/{var}/{level}"
    try:
        store = zarr.storage.FsspecStore(fs, path=path)
        group = zarr.open_group(store=store, mode="r", zarr_format=2)
        return np.asarray(group[var][:], dtype=np.float32)
    except Exception as exc:
        logger.debug("HRRR read failed for %s %s/%s: %s", dt.isoformat(), level, var, exc)
        return None


def _fetch_hrrr_tiles_for_ts(
    dt: datetime,
    active_regions: list,
    fs_async,
) -> dict[str, dict[str, np.ndarray]] | None:
    """Read ONLY the active 256x256 tile slices for the 4 HRRR target variables."""
    import zarr

    ymd, hh = dt.strftime("%Y%m%d"), dt.strftime("%H")
    specs = (
        ("2m_above_ground", "TMP", "t2m"),
        ("10m_above_ground", "UGRD", "u10"),
        ("10m_above_ground", "VGRD", "v10"),
        ("entire_atmosphere", "REFC", "refc"),
    )
    out: dict[str, dict[str, np.ndarray]] = {t.name: {} for t in active_regions}
    for level, var, key in specs:
        path = f"hrrrzarr/sfc/{ymd}/{ymd}_{hh}z_anl.zarr/{level}/{var}/{level}"
        try:
            store = zarr.storage.FsspecStore(fs_async, path=path)
            group = zarr.open_group(store=store, mode="r", zarr_format=2)
            arr = group[var]
            for tile in active_regions:
                out[tile.name][key] = np.asarray(
                    arr[tile.y_slice, tile.x_slice], dtype=np.float32
                )
        except Exception as exc:
            logger.debug("HRRR tile read failed for %s %s/%s: %s", dt.isoformat(), level, var, exc)
            return None
    return out


def _fetch_era5_batch(
    era5_conus,
    ts_list: list[datetime],
    max_workers: int = 8,
) -> np.ndarray:
    """Fetch all 13 instantaneous ERA5 channels for a batch of timestamps in parallel.

    Returns:
        (N, 13, lat, lon) float32 array.
    """
    ts_np = [np.datetime64(dt.replace(tzinfo=None)) for dt in ts_list]
    sel = era5_conus.sel(time=ts_np)

    tasks: list[tuple[str, int | None]] = [
        *((v, None) for v in ERA5_SURFACE_VARS),
        *ERA5_PRESSURE_VARS,
    ]

    def _read_one(spec: tuple[str, int | None]) -> np.ndarray:
        var, level = spec
        da = sel[var] if level is None else sel[var].sel(level=level)
        arr = np.asarray(da.values, dtype=np.float32)
        if var == "geopotential":
            arr = arr / G0
        elif var == "mean_sea_level_pressure":
            arr = arr / 100.0  # Pa -> hPa (~920-1060), prevents float16 overflow
        elif var == "specific_humidity":
            arr = arr * 1000.0  # kg/kg -> g/kg (~0-25), preserves float16 precision
        return arr

    with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as ex:
        chans = list(ex.map(_read_one, tasks))
    return np.stack(chans, axis=1)


def build_static_terrain_bundle(
    ds_era5,
    fs_s3,
    output_path: Path,
    ref_dt: datetime = datetime(2023, 7, 1, 12, 0, tzinfo=timezone.utc),
) -> dict[str, dict[str, np.ndarray]]:
    """Build and save static 3 km terrain features, lats, lons, and regridders per region."""
    x_1d, y_1d = default_hrrr_xy()
    full_lats, full_lons = hrrr_xy_to_latlon(x_1d, y_1d)

    hgt_full = _open_hrrr_var(ref_dt, "surface", "HGT", fs_s3)
    land_full = _open_hrrr_var(ref_dt, "surface", "LAND", fs_s3)
    if hgt_full is None or land_full is None:
        raise RuntimeError(f"Failed to load HRRR static HGT/LAND from {ref_dt.isoformat()}")

    era5_conus = _era5_conus_view(ds_era5)
    era5_lats = np.asarray(era5_conus.latitude.values, dtype=np.float64)
    era5_lons = np.asarray(era5_conus.longitude.values, dtype=np.float64)
    ref_ts = np.datetime64(ref_dt.replace(tzinfo=None))
    z_surf_era5 = (
        np.asarray(
            era5_conus["geopotential_at_surface"].sel(time=ref_ts).values,
            dtype=np.float32,
        )
        / G0
    )
    if not _is_valid_array(z_surf_era5):
        raise RuntimeError("ARCO-ERA5 geopotential_at_surface returned NaNs at ref_dt")

    bundle: dict[str, dict[str, np.ndarray]] = {}
    npz_payload: dict[str, np.ndarray] = {
        "era5_lats": era5_lats,
        "era5_lons": era5_lons,
    }

    for name, tile in REGIONS.items():
        tile_lats = full_lats[tile.y_slice, tile.x_slice]
        tile_lons = full_lons[tile.y_slice, tile.x_slice]
        regridder = ERA5ToHRRRRegridder.from_coords(
            era5_lats=era5_lats,
            era5_lons=era5_lons,
            target_lats=tile_lats,
            target_lons=tile_lons,
        )
        z_era5_tile = regridder.regrid_2d(z_surf_era5)
        hgt_tile = hgt_full[tile.y_slice, tile.x_slice]
        land_tile = land_full[tile.y_slice, tile.x_slice]
        terrain_6ch = compute_terrain_features(hgt_tile, z_era5_tile, land_tile)

        bundle[name] = {
            "terrain": terrain_6ch,
            "lats": tile_lats.astype(np.float32),
            "lons": tile_lons.astype(np.float32),
            "regridder": regridder,
        }
        npz_payload[f"{name}_terrain"] = terrain_6ch
        npz_payload[f"{name}_lats"] = tile_lats.astype(np.float32)
        npz_payload[f"{name}_lons"] = tile_lons.astype(np.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **npz_payload)
    logger.info("Saved static terrain bundle to %s", output_path)
    return bundle


def curate_splits(
    output_dir: str | Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
    stride_hours: int = 6,
    max_runtime_hours: float = 4.5,
    hf_repo_id: str | None = None,
    hf_private: bool = True,
    delete_after_upload: bool = True,
    hrrr_workers: int = 8,
) -> dict:
    """Run Phase 1 data curation across splits with auto-resume and time-budget guard.

    Saves monthly compressed float16 .npz shards per split:
        {output_dir}/{split}/{split}_{YYYY_MM}.npz
    """
    import s3fs

    t0 = time.monotonic()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    ds_era5 = open_arco_era5()
    era5_conus = _era5_conus_view(ds_era5)
    fs_s3 = s3fs.S3FileSystem(anon=True, asynchronous=True)

    static_path = out_root / "static_terrain.npz"
    bundle = build_static_terrain_bundle(ds_era5, fs_s3, static_path)

    era5_stats = RunningChannelStats(len(ERA5_CHANNEL_NAMES))
    target_stats = RunningChannelStats(len(TARGET_CHANNEL_NAMES))

    manifest: dict = {
        "stride_hours": stride_hours,
        "regions": list(REGIONS.keys()),
        "era5_channels": list(ERA5_CHANNEL_NAMES),
        "target_channels": list(TARGET_CHANNEL_NAMES),
        "shards": {},
        "skipped_timestamps": [],
        "stopped_early_for_time": False,
    }

    hf_api = None
    existing_remote: set[str] = set()
    if hf_repo_id:
        from huggingface_hub import HfApi

        hf_api = HfApi()
        hf_api.create_repo(
            repo_id=hf_repo_id,
            repo_type="dataset",
            private=hf_private,
            exist_ok=True,
        )
        existing_remote = set(hf_api.list_repo_files(repo_id=hf_repo_id, repo_type="dataset"))
        if "static_terrain.npz" not in existing_remote:
            hf_api.upload_file(
                path_or_fileobj=str(static_path),
                path_in_repo="static_terrain.npz",
                repo_id=hf_repo_id,
                repo_type="dataset",
            )

    for split in splits:
        start_d, end_d = SPLITS[split]
        split_dir = out_root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        all_ts = generate_timestamps(start_d, end_d, stride_hours=stride_hours)
        monthly = group_by_year_month(all_ts)

        active_regions = (
            [r for r in REGIONS.values() if r.role == "train_eval"]
            if split == "train"
            else list(REGIONS.values())
        )

        for ym, ts_list in sorted(monthly.items()):
            elapsed_h = (time.monotonic() - t0) / 3600.0
            if elapsed_h >= max_runtime_hours:
                logger.warning("Reached max_runtime_hours=%.2f; stopping gracefully.", max_runtime_hours)
                manifest["stopped_early_for_time"] = True
                break

            rel_path = f"{split}/{split}_{ym}.npz"
            shard_path = split_dir / f"{split}_{ym}.npz"

            if rel_path in existing_remote or shard_path.exists():
                print(f"[SKIP] {rel_path} already exists (elapsed {elapsed_h:.2f}h)")
                manifest["shards"][rel_path] = "resumed"
                continue

            m_t0 = time.monotonic()
            valid_unix: list[int] = []
            era5_buf: dict[str, list[np.ndarray]] = {t.name: [] for t in active_regions}
            hrrr_buf: dict[str, list[np.ndarray]] = {t.name: [] for t in active_regions}

            # Process in small 8-timestamp mini-batches so peak RAM stays < 1.5 GB
            mini_batch_size = 8
            for mb_start in range(0, len(ts_list), mini_batch_size):
                mb_ts = ts_list[mb_start : mb_start + mini_batch_size]
                with ThreadPoolExecutor(max_workers=hrrr_workers) as ex:
                    hrrr_results = list(
                        ex.map(lambda dt: _fetch_hrrr_tiles_for_ts(dt, active_regions, fs_s3), mb_ts)
                    )

                ok_indices = [i for i, r in enumerate(hrrr_results) if r is not None]
                for i in range(len(mb_ts)):
                    if hrrr_results[i] is None:
                        manifest["skipped_timestamps"].append(mb_ts[i].isoformat())

                if not ok_indices:
                    del hrrr_results
                    continue

                ok_ts = [mb_ts[i] for i in ok_indices]
                era5_batch = _fetch_era5_batch(era5_conus, ok_ts, max_workers=4)

                for b_idx, orig_idx in enumerate(ok_indices):
                    dt = mb_ts[orig_idx]
                    era5_snap = era5_batch[b_idx]
                    if not _is_valid_array(era5_snap):
                        manifest["skipped_timestamps"].append(dt.isoformat())
                        continue

                    hrrr_tiles = hrrr_results[orig_idx]
                    tile_ok = True
                    staged_era5: dict[str, np.ndarray] = {}
                    staged_hrrr: dict[str, np.ndarray] = {}
                    for tile in active_regions:
                        tdict = hrrr_tiles[tile.name]
                        if not all(_is_valid_array(tdict[k]) for k in ("t2m", "u10", "v10", "refc")):
                            tile_ok = False
                            break

                        t_t2m = _sanitize_array(tdict["t2m"])
                        t_u_e, t_v_e = rotate_hrrr_wind_to_earth(
                            _sanitize_array(tdict["u10"]),
                            _sanitize_array(tdict["v10"]),
                            bundle[tile.name]["lons"],
                        )
                        t_refc = np.clip(_sanitize_array(tdict["refc"]), 0.0, 85.0)
                        staged_hrrr[tile.name] = np.stack([t_t2m, t_u_e, t_v_e, t_refc], axis=0)
                        staged_era5[tile.name] = bundle[tile.name]["regridder"].regrid_stack(era5_snap)

                    if not tile_ok:
                        manifest["skipped_timestamps"].append(dt.isoformat())
                        continue

                    valid_unix.append(int(dt.timestamp()))
                    for tile in active_regions:
                        e_t = staged_era5[tile.name]
                        h_t = staged_hrrr[tile.name]
                        if split == "train":
                            era5_stats.update(e_t[None, ...])
                            h_stat = h_t.copy()
                            h_stat[3] = forward_refc_transform(h_stat[3])
                            target_stats.update(h_stat[None, ...])
                        era5_buf[tile.name].append(e_t.astype(np.float16))
                        hrrr_buf[tile.name].append(h_t.astype(np.float16))

                del hrrr_results, era5_batch
                gc.collect()

            if not valid_unix:
                print(f"[WARN] No valid paired timestamps for {rel_path}")
                continue

            payload: dict[str, np.ndarray] = {
                "timestamps_unix": np.asarray(valid_unix, dtype=np.int64)
            }
            for tile in active_regions:
                payload[f"{tile.name}_era5"] = np.stack(era5_buf[tile.name], axis=0)
                payload[f"{tile.name}_hrrr"] = np.stack(hrrr_buf[tile.name], axis=0)
            del era5_buf, hrrr_buf
            gc.collect()

            np.savez_compressed(shard_path, **payload)
            del payload
            gc.collect()
            mb = shard_path.stat().st_size / 1e6
            manifest["shards"][rel_path] = len(valid_unix)

            if hf_api is not None and hf_repo_id:
                hf_api.upload_file(
                    path_or_fileobj=str(shard_path),
                    path_in_repo=rel_path,
                    repo_id=hf_repo_id,
                    repo_type="dataset",
                )
                if delete_after_upload:
                    shard_path.unlink(missing_ok=True)

            dt_m = time.monotonic() - m_t0
            print(
                f"[OK] {rel_path}: {len(valid_unix)}/{len(ts_list)} ts | {mb:.1f} MB | {dt_m:.1f}s | total {(time.monotonic()-t0)/60:.1f}m",
                flush=True,
            )

        if manifest["stopped_early_for_time"]:
            break

    if era5_stats.count > 0:
        era5_norm = era5_stats.finalize()
        target_norm = target_stats.finalize(log_channels=(3,))
        stats_path = out_root / "norm_stats.json"
        stats_path.write_text(
            json.dumps(
                {"era5": era5_norm.to_dict(), "target": target_norm.to_dict()},
                indent=2,
            )
        )
        if hf_api is not None and hf_repo_id:
            hf_api.upload_file(
                path_or_fileobj=str(stats_path),
                path_in_repo="norm_stats.json",
                repo_id=hf_repo_id,
                repo_type="dataset",
            )

    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    if hf_api is not None and hf_repo_id:
        hf_api.upload_file(
            path_or_fileobj=str(manifest_path),
            path_in_repo="manifest.json",
            repo_id=hf_repo_id,
            repo_type="dataset",
        )
    return manifest
