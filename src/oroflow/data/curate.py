"""Cloud-native ARCO-ERA5 + HRRR-Zarr curation pipeline for OroFlow Phase 1.

Streams paired 25 km ERA5 inputs and 3 km HRRR targets for the 4 configured
256x256 US regions, fixes HRRR LCC wind rotation and mid-2024 dtype shifts,
filters NOAA outage hours, packs monthly float16 shards, and computes strict
train-split normalization statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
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
    HRRR_ZARR_BASE,
    REGIONS,
    SPLITS,
    TARGET_CHANNEL_NAMES,
    RegionTile,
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
    """Numerically stable Welford-style running mean & variance across tiles."""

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

    ds = xr.open_dataset(
        ARCO_ERA5_URL,
        engine="zarr",
        consolidated=False,
        storage_options={"token": "anon"},
    )
    return ds


def _open_hrrr_var(
    dt: datetime,
    level: str,
    var: str,
    fs,
) -> np.ndarray | None:
    """Load one 2D HRRR surface analysis variable from s3://hrrrzarr (Zarr v2)."""
    import zarr

    ymd = dt.strftime("%Y%m%d")
    hh = dt.strftime("%H")
    path = f"hrrrzarr/sfc/{ymd}/{ymd}_{hh}z_anl.zarr/{level}/{var}/{level}"
    try:
        store = zarr.storage.FsspecStore(fs, path=path)
        group = zarr.open_group(store=store, mode="r", zarr_format=2)
        arr = np.asarray(group[var][:], dtype=np.float32)
        return arr
    except Exception as exc:
        logger.debug("HRRR read failed for %s %s/%s: %s", dt.isoformat(), level, var, exc)
        return None


def _extract_era5_snapshot(ds_era5, dt: datetime) -> np.ndarray | None:
    """Extract the 13 instantaneous ERA5 channels for one UTC timestamp -> (13, lat, lon)."""
    ts = np.datetime64(dt.replace(tzinfo=None))
    try:
        sel = ds_era5.sel(time=ts)
    except KeyError:
        return None

    # Crop ERA5 roughly to CONUS bounding box (lat 18..58, lon 220..305) for fast reads
    lat_slice = slice(58.0, 18.0) if float(ds_era5.latitude[0]) > float(ds_era5.latitude[-1]) else slice(18.0, 58.0)
    sel = sel.sel(latitude=lat_slice, longitude=slice(220.0, 305.0))

    chans: list[np.ndarray] = []
    for var in ERA5_SURFACE_VARS:
        chans.append(np.asarray(sel[var].values, dtype=np.float32))
    for var, level in ERA5_PRESSURE_VARS:
        arr = np.asarray(sel[var].sel(level=level).values, dtype=np.float32)
        if var == "geopotential":
            arr = arr / G0
        chans.append(arr)
    return np.stack(chans, axis=0)


def build_static_terrain_bundle(
    ds_era5,
    fs_s3,
    output_path: Path,
    ref_dt: datetime = datetime(2023, 7, 1, 12, 0, tzinfo=timezone.utc),
) -> dict[str, dict[str, np.ndarray]]:
    """Build and save static 3 km terrain features, lats, lons, and regridders per region."""
    x_1d, y_1d = default_hrrr_xy()
    full_lats, full_lons = hrrr_xy_to_latlon(x_1d, y_1d)

    # Load HRRR 3 km HGT and LAND once
    hgt_full = _open_hrrr_var(ref_dt, "surface", "HGT", fs_s3)
    land_full = _open_hrrr_var(ref_dt, "surface", "LAND", fs_s3)
    if hgt_full is None or land_full is None:
        raise RuntimeError(f"Failed to load HRRR static HGT/LAND from {ref_dt.isoformat()}")

    # Load ERA5 surface geopotential -> meters over CONUS
    lat_slice = slice(58.0, 18.0) if float(ds_era5.latitude[0]) > float(ds_era5.latitude[-1]) else slice(18.0, 58.0)
    era5_conus = ds_era5.sel(latitude=lat_slice, longitude=slice(220.0, 305.0))
    era5_lats = np.asarray(era5_conus.latitude.values, dtype=np.float64)
    era5_lons = np.asarray(era5_conus.longitude.values, dtype=np.float64)
    z_surf_era5 = np.asarray(
        era5_conus["geopotential_at_surface"].isel(time=0).values, dtype=np.float32
    ) / G0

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
) -> dict:
    """Run Phase 1 data curation across splits with auto-resume and time-budget guard.

    Saves monthly compressed float16 .npz shards per split:
        {output_dir}/{split}/{split}_{YYYY_MM}.npz
    Each shard stores:
        - timestamps_unix: (N,) int64
        - {region}_era5:   (N, 13, 256, 256) float16
        - {region}_hrrr:   (N, 4, 256, 256)  float16
    """
    import s3fs

    t0 = time.monotonic()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    ds_era5 = open_arco_era5()
    fs_s3 = s3fs.S3FileSystem(anon=True)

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
    if hf_repo_id:
        from huggingface_hub import HfApi
        hf_api = HfApi()
        hf_api.create_repo(repo_id=hf_repo_id, repo_type="dataset", exist_ok=True)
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

        # Train split only needs the 3 train regions; val/test include unseen cascades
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

            shard_path = split_dir / f"{split}_{ym}.npz"
            if shard_path.exists():
                logger.info("Skipping existing shard %s", shard_path.name)
                if split == "train":
                    with np.load(shard_path) as existing:
                        for tile in active_regions:
                            era5_stats.update(existing[f"{tile.name}_era5"])
                            hrrr_arr = existing[f"{tile.name}_hrrr"].astype(np.float32)
                            hrrr_arr[:, 3] = forward_refc_transform(hrrr_arr[:, 3])
                            target_stats.update(hrrr_arr)
                manifest["shards"][f"{split}/{shard_path.name}"] = "resumed"
                continue

            valid_unix: list[int] = []
            era5_buf: dict[str, list[np.ndarray]] = {t.name: [] for t in active_regions}
            hrrr_buf: dict[str, list[np.ndarray]] = {t.name: [] for t in active_regions}

            for dt in ts_list:
                # 1. Load HRRR 4 targets (full grid, fast chunked read)
                t2m = _open_hrrr_var(dt, "2m_above_ground", "TMP", fs_s3)
                u10 = _open_hrrr_var(dt, "10m_above_ground", "UGRD", fs_s3)
                v10 = _open_hrrr_var(dt, "10m_above_ground", "VGRD", fs_s3)
                refc = _open_hrrr_var(dt, "entire_atmosphere", "REFC", fs_s3)
                if any(a is None for a in (t2m, u10, v10, refc)):
                    manifest["skipped_timestamps"].append(dt.isoformat())
                    continue

                # 2. Load ERA5 13 channels
                era5_snap = _extract_era5_snapshot(ds_era5, dt)
                if era5_snap is None or not _is_valid_array(era5_snap):
                    manifest["skipped_timestamps"].append(dt.isoformat())
                    continue

                # 3. Validate and slice all active tiles
                tile_ok = True
                staged_era5: dict[str, np.ndarray] = {}
                staged_hrrr: dict[str, np.ndarray] = {}
                for tile in active_regions:
                    t_t2m = t2m[tile.y_slice, tile.x_slice]
                    t_u = u10[tile.y_slice, tile.x_slice]
                    t_v = v10[tile.y_slice, tile.x_slice]
                    t_refc = refc[tile.y_slice, tile.x_slice]
                    if not all(_is_valid_array(x) for x in (t_t2m, t_u, t_v, t_refc)):
                        tile_ok = False
                        break

                    t_t2m = _sanitize_array(t_t2m)
                    t_u_e, t_v_e = rotate_hrrr_wind_to_earth(
                        _sanitize_array(t_u),
                        _sanitize_array(t_v),
                        bundle[tile.name]["lons"],
                    )
                    t_refc = np.clip(_sanitize_array(t_refc), 0.0, 85.0)
                    staged_hrrr[tile.name] = np.stack([t_t2m, t_u_e, t_v_e, t_refc], axis=0)

                    regridder: ERA5ToHRRRRegridder = bundle[tile.name]["regridder"]
                    staged_era5[tile.name] = regridder.regrid_stack(era5_snap)

                if not tile_ok:
                    manifest["skipped_timestamps"].append(dt.isoformat())
                    continue

                valid_unix.append(int(dt.timestamp()))
                for tile in active_regions:
                    era5_buf[tile.name].append(staged_era5[tile.name])
                    hrrr_buf[tile.name].append(staged_hrrr[tile.name])

            if not valid_unix:
                logger.warning("No valid timestamps for %s %s; skipping shard.", split, ym)
                continue

            payload: dict[str, np.ndarray] = {
                "timestamps_unix": np.asarray(valid_unix, dtype=np.int64)
            }
            for tile in active_regions:
                e_arr = np.stack(era5_buf[tile.name], axis=0)  # (N, 13, 256, 256)
                h_arr = np.stack(hrrr_buf[tile.name], axis=0)  # (N, 4, 256, 256)
                if split == "train":
                    era5_stats.update(e_arr)
                    h_for_stats = h_arr.copy()
                    h_for_stats[:, 3] = forward_refc_transform(h_for_stats[:, 3])
                    target_stats.update(h_for_stats)
                payload[f"{tile.name}_era5"] = e_arr.astype(np.float16)
                payload[f"{tile.name}_hrrr"] = h_arr.astype(np.float16)

            np.savez_compressed(shard_path, **payload)
            manifest["shards"][f"{split}/{shard_path.name}"] = len(valid_unix)
            logger.info(
                "Saved %s (%d valid timestamps, %.1f MB)",
                shard_path.name,
                len(valid_unix),
                shard_path.stat().st_size / 1e6,
            )

            if hf_api is not None and hf_repo_id:
                hf_api.upload_file(
                    path_or_fileobj=str(shard_path),
                    path_in_repo=f"{split}/{shard_path.name}",
                    repo_id=hf_repo_id,
                    repo_type="dataset",
                )

        if manifest["stopped_early_for_time"]:
            break

    # Save normalization stats if train samples were processed
    if era5_stats.count > 0:
        era5_norm = era5_stats.finalize()
        target_norm = target_stats.finalize(log_channels=(3,))
        stats_path = out_root / "norm_stats.json"
        stats_path.write_text(
            json.dumps(
                {
                    "era5": era5_norm.to_dict(),
                    "target": target_norm.to_dict(),
                },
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
