"""Fast local-SSD shard-backed PyTorch Dataset & storm-stratified sampler."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from oroflow.config import REGIONS
from oroflow.data.features import compute_solar_features
from oroflow.data.normalization import ChannelNormalizer


class OroFlowShardDataset(Dataset):
    """Loads pre-curated monthly .npz shards from local NVMe (/content/) with zero Dask.

    Returns normalized tensors:
        era5:      (13, 256, 256) float32
        static_hr: (9, 256, 256)  float32  (6 terrain + 3 local solar channels)
        target:    (4, 256, 256)  float32  (T2m, U10, V10, log1p-REFC)
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        regions: tuple[str, ...] | None = None,
    ) -> None:
        self.root = Path(data_root)
        self.split = split
        if regions is None:
            self.regions = (
                tuple(k for k, v in REGIONS.items() if v.role == "train_eval")
                if split == "train"
                else tuple(REGIONS.keys())
            )
        else:
            self.regions = regions

        # Load static terrain + lats/lons
        with np.load(self.root / "static_terrain.npz") as st:
            self.terrain = {r: st[f"{r}_terrain"].astype(np.float32) for r in self.regions}
            self.lats = {r: st[f"{r}_lats"].astype(np.float32) for r in self.regions}
            self.lons = {r: st[f"{r}_lons"].astype(np.float32) for r in self.regions}

        # Standardize static terrain channels with fixed physical scales
        # [hgt(m)/2000, delta_z(m)/1000, grad_x/100, grad_y/100, ruggedness/500, land(0..1)]
        self.terrain_scale = np.array([2000.0, 1000.0, 100.0, 100.0, 500.0, 1.0], dtype=np.float32)[:, None, None]

        # Load train-only normalizers
        stats = json.loads((self.root / "norm_stats.json").read_text())
        self.era5_norm = ChannelNormalizer.from_dict(stats["era5"])
        self.target_norm = ChannelNormalizer.from_dict(stats["target"])

        # Index all monthly shards
        shard_paths = sorted((self.root / split).glob(f"{split}_*.npz"))
        if not shard_paths:
            raise FileNotFoundError(f"No shards found under {self.root / split}")

        self.samples: list[tuple[Path, str, int, int]] = []  # (path, region, idx, unix_ts)
        self.storm_scores: list[float] = []
        for sp in shard_paths:
            with np.load(sp) as npz:
                ts_arr = npz["timestamps_unix"]
                for r in self.regions:
                    key_h = f"{r}_hrrr"
                    if key_h not in npz:
                        continue
                    refc = npz[key_h][:, 3].astype(np.float32)
                    # Top-1% storm intensity per tile for optional stratified sampling
                    p99 = np.percentile(refc.reshape(len(ts_arr), -1), 99, axis=1)
                    for i in range(len(ts_arr)):
                        self.samples.append((sp, r, i, int(ts_arr[i])))
                        self.storm_scores.append(float(p99[i]))

        self._cache_path: Path | None = None
        self._cache_data: dict[str, np.ndarray] = {}

    def make_storm_stratified_sampler(self, storm_fraction: float = 0.28) -> WeightedRandomSampler:
        """Sample ~28% from top-10% storm tiles and ~72% uniformly (train split only)."""
        scores = np.asarray(self.storm_scores, dtype=np.float64)
        thresh = float(np.percentile(scores, 90))
        is_storm = scores >= thresh
        n_storm = max(int(is_storm.sum()), 1)
        n_calm = max(int((~is_storm).sum()), 1)
        weights = np.where(
            is_storm,
            storm_fraction / n_storm,
            (1.0 - storm_fraction) / n_calm,
        )
        return WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(self.samples),
            replacement=True,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _load_shard(self, path: Path) -> dict[str, np.ndarray]:
        if self._cache_path != path:
            with np.load(path) as npz:
                self._cache_data = {k: npz[k] for k in npz.files}
            self._cache_path = path
        return self._cache_data

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path, region, i, unix_ts = self.samples[index]
        shard = self._load_shard(path)
        era5_raw = shard[f"{region}_era5"][i].astype(np.float32)
        hrrr_raw = shard[f"{region}_hrrr"][i].astype(np.float32)

        era5_n = self.era5_norm.transform(era5_raw)
        target_n = self.target_norm.transform(hrrr_raw)

        dt = datetime.fromtimestamp(unix_ts, tz=timezone.utc)
        solar = compute_solar_features(self.lats[region], self.lons[region], dt)
        terr_n = self.terrain[region] / self.terrain_scale
        static_hr = np.concatenate([terr_n, solar], axis=0).astype(np.float32)

        return {
            "era5": torch.from_numpy(era5_n),
            "static_hr": torch.from_numpy(static_hr),
            "target": torch.from_numpy(target_n),
        }
