"""Earth2Studio-compatible diagnostic model wrapper for OroFlow-3km.

Provides a lightweight, pure-PyTorch ``OroFlow3kmDx`` wrapper implementing the
``earth2studio`` diagnostic model interface (``input_coords``, ``output_coords``,
``default_sources``, ``to``, and ``__call__``) without requiring ``earth2studio``
or ``xarray`` as hard dependencies.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download

from oroflow.config import G0, REGIONS, TILE_SIZE
from oroflow.data.features import compute_solar_features
from oroflow.data.normalization import ChannelNormalizer
from oroflow.models.sampler import sample_rectified_flow
from oroflow.models.stage1 import Stage1CNextUNet
from oroflow.models.stage2 import Stage2EDM2RFUNet
from oroflow.training.stage2_trainer import ResidualNormalizer

# Earth2Studio canonical variable names mapped 1-to-1 to OroFlow's 13 ERA5 channels
EARTH2STUDIO_IN_VARS: tuple[str, ...] = (
    "t2m",
    "d2m",
    "u10m",
    "v10m",
    "msl",
    "t850",
    "t500",
    "u850",
    "u500",
    "v850",
    "v500",
    "q850",
    "z500",
)

EARTH2STUDIO_OUT_VARS: tuple[str, ...] = ("t2m", "u10m", "v10m", "refc")

TERRAIN_SCALE = np.array([2000.0, 1000.0, 100.0, 100.0, 500.0, 1.0], dtype=np.float32)[:, None, None]


def _extract_unix_timestamp(coords: dict[str, Any] | None) -> int:
    """Extract a UTC unix timestamp from an Earth2Studio coords dict (fallback: 2025-07-01 00Z)."""
    if not coords or "time" not in coords:
        return int(datetime(2025, 7, 1, 0, 0, tzinfo=timezone.utc).timestamp())
    t_val = coords["time"]
    if isinstance(t_val, np.ndarray):
        t_val = t_val.reshape(-1)[0]
    elif isinstance(t_val, (list, tuple)):
        t_val = t_val[0]
    if isinstance(t_val, np.datetime64):
        return int(t_val.astype("datetime64[s]").astype(np.int64))
    if isinstance(t_val, datetime):
        dt = t_val if t_val.tzinfo is not None else t_val.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    return int(t_val)


class OroFlow3kmDx(nn.Module):
    """Earth2Studio-compatible diagnostic wrapper for OroFlow-3km (73.3M).

    Mirrors ``CorrDiffEra5Hrrr``'s ``input_coords`` / ``output_coords`` / ``__call__``
    conventions for 25 km ERA5 -> 3 km HRRR surface downscaling (`t2m`, `u10m`,
    `v10m`, `refc`) in pure PyTorch (~2 GB VRAM, 4-8 ODE steps).
    """

    def __init__(
        self,
        stage1: nn.Module,
        stage2: nn.Module,
        res_norm: ResidualNormalizer,
        era5_norm: ChannelNormalizer,
        target_norm: ChannelNormalizer,
        terrain_norm: np.ndarray,
        lats: np.ndarray,
        lons: np.ndarray,
        region: str = "cascades",
        number_of_samples: int = 8,
        num_steps: int = 4,
        method: str = "midpoint",
        amp: bool = True,
    ) -> None:
        super().__init__()
        self.stage1 = stage1.eval()
        self.stage2 = stage2.eval()
        self.res_norm = res_norm
        self.era5_norm = era5_norm
        self.target_norm = target_norm
        self.region = region
        self.number_of_samples = int(number_of_samples)
        self.num_steps = int(num_steps)
        self.method = method
        self.amp = amp

        self.register_buffer(
            "terrain_norm",
            torch.from_numpy(np.asarray(terrain_norm, dtype=np.float32)),
            persistent=False,
        )
        self.lats = np.asarray(lats, dtype=np.float32)
        self.lons = np.asarray(lons, dtype=np.float32)

    @classmethod
    def load_default_package(
        cls,
        repo_id: str = "Divi19/oroflow-3km",
        dataset_repo: str = "Divi19/oroflow-era5-hrrr-3km",
        token: str | None = None,
    ) -> dict[str, Path]:
        """Download and cache OroFlow-3km weights, normalization stats, and 3 km terrain."""
        model_dir = Path(
            snapshot_download(
                repo_id=repo_id,
                allow_patterns=["config.json", "stage1/*", "stage2/*", "residual_stats.json"],
                token=token,
            )
        )
        stats_path = Path(
            hf_hub_download(dataset_repo, "norm_stats.json", repo_type="dataset", token=token)
        )
        terrain_path = Path(
            hf_hub_download(dataset_repo, "static_terrain.npz", repo_type="dataset", token=token)
        )
        return {
            "model_dir": model_dir,
            "stats_path": stats_path,
            "terrain_path": terrain_path,
        }

    @classmethod
    def load_model(
        cls,
        package: dict[str, Path] | None = None,
        region: str = "cascades",
        number_of_samples: int = 8,
        num_steps: int = 4,
        method: str = "midpoint",
        amp: bool = True,
        device: str | torch.device | None = None,
    ) -> OroFlow3kmDx:
        """Instantiate ``OroFlow3kmDx`` from a local package dict (or download defaults)."""
        if region not in REGIONS:
            raise ValueError(f"Unknown region '{region}'. Choose from {sorted(REGIONS.keys())}.")
        pkg = package if package is not None else cls.load_default_package()
        model_dir = Path(pkg["model_dir"])
        stage1 = Stage1CNextUNet.from_pretrained(model_dir / "stage1").eval()
        stage2 = Stage2EDM2RFUNet.from_pretrained(model_dir / "stage2").eval()
        res_norm = ResidualNormalizer.from_json(model_dir / "residual_stats.json")

        stats = json.loads(Path(pkg["stats_path"]).read_text(encoding="utf-8"))
        era5_norm = ChannelNormalizer.from_dict(stats["era5"])
        target_norm = ChannelNormalizer.from_dict(stats["target"])

        with np.load(pkg["terrain_path"]) as st:
            terrain_norm = st[f"{region}_terrain"].astype(np.float32) / TERRAIN_SCALE
            lats = st[f"{region}_lats"].astype(np.float32)
            lons = st[f"{region}_lons"].astype(np.float32)

        model = cls(
            stage1=stage1,
            stage2=stage2,
            res_norm=res_norm,
            era5_norm=era5_norm,
            target_norm=target_norm,
            terrain_norm=terrain_norm,
            lats=lats,
            lons=lons,
            region=region,
            number_of_samples=number_of_samples,
            num_steps=num_steps,
            method=method,
            amp=amp,
        )
        if device is not None:
            model = model.to(device)
        return model

    def input_coords(self) -> OrderedDict[str, np.ndarray]:
        """Input coordinate specification compatible with Earth2Studio."""
        return OrderedDict(
            {
                "batch": np.empty(0),
                "variable": np.array(EARTH2STUDIO_IN_VARS),
                "y": np.arange(TILE_SIZE),
                "x": np.arange(TILE_SIZE),
            }
        )

    def output_coords(self, input_coords: dict[str, Any]) -> OrderedDict[str, np.ndarray]:
        """Output coordinate specification for a given input coordinate system."""
        out = OrderedDict()
        out["sample"] = np.arange(self.number_of_samples)
        for k, v in input_coords.items():
            if k in ("variable", "y", "x", "lat", "lon"):
                continue
            out[k] = v
        out["variable"] = np.array(EARTH2STUDIO_OUT_VARS)
        out["y"] = np.arange(TILE_SIZE)
        out["x"] = np.arange(TILE_SIZE)
        return out

    def default_sources(self) -> None:
        """Return ``None`` (caller supplies ERA5 / IFS tensors or DataArrays)."""
        return None

    def _prepare_era5_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """Convert physical (B, 13, H, W) ERA5 tensor (with z500 in m^2/s^2 or m) to normalized (B, 13, 256, 256)."""
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.ndim != 4 or x.shape[1] != 13:
            raise ValueError(f"Expected ERA5 input shape (B, 13, H, W), got {tuple(x.shape)}.")
        if x.shape[-2:] != (TILE_SIZE, TILE_SIZE):
            x = F.interpolate(x.float(), size=(TILE_SIZE, TILE_SIZE), mode="bilinear", align_corners=False)

        x_np = x.detach().float().cpu().numpy().copy()
        # Earth2Studio z500 is geopotential (m^2/s^2, ~50,000); OroFlow expects geopotential height (m, ~5,500)
        if np.nanmedian(np.abs(x_np[:, 12])) > 20000.0:
            x_np[:, 12] = x_np[:, 12] / G0
        x_norm = np.stack([self.era5_norm.transform(sample) for sample in x_np], axis=0)
        return torch.from_numpy(x_norm).to(device=x.device, dtype=torch.float32)

    @torch.inference_mode()
    def forward(
        self,
        x: torch.Tensor,
        coords: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, OrderedDict[str, np.ndarray]]:
        """Run 25 km ERA5 -> 3 km HRRR ensemble downscaling.

        Parameters
        ----------
        x : torch.Tensor
            Physical ERA5 input of shape ``(B, 13, H, W)`` ordered as ``EARTH2STUDIO_IN_VARS``.
        coords : dict, optional
            Earth2Studio coordinate dict (uses ``coords["time"]`` for solar geometry if present).

        Returns
        -------
        tuple[torch.Tensor, OrderedDict[str, np.ndarray]]
            Physical 3 km output of shape ``(sample, B, 4, 256, 256)`` ordered as
            ``("t2m", "u10m", "v10m", "refc")`` and matching output coords.
        """
        device = next(self.stage1.parameters()).device
        x_in = x.to(device=device)
        era5_norm = self._prepare_era5_tensor(x_in)
        bsz = era5_norm.shape[0]

        ts_unix = _extract_unix_timestamp(coords)
        solar_np = compute_solar_features(
            self.lats, self.lons, datetime.fromtimestamp(ts_unix, tz=timezone.utc)
        )
        solar_t = torch.from_numpy(solar_np).to(device=device, dtype=torch.float32)
        static_single = torch.cat([self.terrain_norm.to(device=device), solar_t], dim=0)
        static_hr = static_single.unsqueeze(0).expand(bsz, -1, -1, -1)

        m = self.number_of_samples
        use_amp = self.amp and device.type == "cuda"

        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mu_hat = self.stage1(era5_norm, static_hr).float()
        else:
            mu_hat = self.stage1(era5_norm, static_hr).float()

        # Expand batch across M ensemble members: (M * B, C, H, W)
        mu_rep = mu_hat.unsqueeze(0).expand(m, -1, -1, -1, -1).reshape(m * bsz, 4, TILE_SIZE, TILE_SIZE)
        e_rep = era5_norm.unsqueeze(0).expand(m, -1, -1, -1, -1).reshape(m * bsz, 13, TILE_SIZE, TILE_SIZE)
        s_rep = static_hr.unsqueeze(0).expand(m, -1, -1, -1, -1).reshape(m * bsz, 9, TILE_SIZE, TILE_SIZE)

        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                r_unit = sample_rectified_flow(
                    self.stage2,
                    mu_rep,
                    e_rep,
                    s_rep,
                    num_steps=self.num_steps,
                    method=self.method,
                ).float()
        else:
            r_unit = sample_rectified_flow(
                self.stage2,
                mu_rep,
                e_rep,
                s_rep,
                num_steps=self.num_steps,
                method=self.method,
            ).float()

        pred_norm = (mu_rep + self.res_norm.denormalize(r_unit)).reshape(m, bsz, 4, TILE_SIZE, TILE_SIZE)
        pred_phys_np = self.target_norm.inverse_transform(pred_norm.cpu().numpy())
        pred_phys = torch.from_numpy(pred_phys_np).to(device=device, dtype=torch.float32)

        out_coords = self.output_coords(coords or self.input_coords())
        return pred_phys, out_coords
