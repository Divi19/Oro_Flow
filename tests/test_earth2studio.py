"""Unit tests for the Earth2Studio-compatible OroFlow3kmDx wrapper."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from oroflow.data.normalization import ChannelNormalizer
from oroflow.earth2studio import (
    EARTH2STUDIO_IN_VARS,
    EARTH2STUDIO_OUT_VARS,
    OroFlow3kmDx,
)
from oroflow.training.stage2_trainer import ResidualNormalizer


class _DummyStage1(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, era5: torch.Tensor, static_hr: torch.Tensor) -> torch.Tensor:
        return era5[:, :4] * 0.0 + self.scale * 0.1


class _DummyStage2(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        mu_hat: torch.Tensor,
        era5: torch.Tensor,
        static_hr: torch.Tensor,
    ) -> torch.Tensor:
        return x_t * self.scale


def _make_wrapper(number_of_samples: int = 3) -> OroFlow3kmDx:
    era5_norm = ChannelNormalizer(
        mean=np.zeros(13, dtype=np.float32),
        std=np.ones(13, dtype=np.float32),
        log1p_channels=(),
    )
    target_norm = ChannelNormalizer(
        mean=np.array([285.0, 0.0, 0.0, 0.0], dtype=np.float32),
        std=np.array([10.0, 5.0, 5.0, 1.0], dtype=np.float32),
        log1p_channels=(3,),
    )
    res_norm = ResidualNormalizer(mean=[0.0, 0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0, 1.0])
    terrain = np.zeros((6, 256, 256), dtype=np.float32)
    lats = np.full((256, 256), 45.0, dtype=np.float32)
    lons = np.full((256, 256), -121.0, dtype=np.float32)
    return OroFlow3kmDx(
        stage1=_DummyStage1(),
        stage2=_DummyStage2(),
        res_norm=res_norm,
        era5_norm=era5_norm,
        target_norm=target_norm,
        terrain_norm=terrain,
        lats=lats,
        lons=lons,
        region="cascades",
        number_of_samples=number_of_samples,
        num_steps=2,
        method="euler",
        amp=False,
    )


def test_earth2studio_coords_and_forward() -> None:
    dx = _make_wrapper(number_of_samples=3)
    in_c = dx.input_coords()
    assert tuple(in_c["variable"]) == EARTH2STUDIO_IN_VARS
    assert len(in_c["variable"]) == 13

    coords = {
        "batch": np.array([0]),
        "time": np.array([np.datetime64("2025-07-07T00:00:00")]),
        "variable": in_c["variable"],
        "y": np.arange(256),
        "x": np.arange(256),
    }
    x = torch.zeros((1, 13, 64, 64), dtype=torch.float32)
    x[:, 12] = 55000.0  # Earth2Studio geopotential z500 in m^2/s^2

    y, out_c = dx(x, coords)
    assert y.shape == (3, 1, 4, 256, 256)
    assert tuple(out_c["variable"]) == EARTH2STUDIO_OUT_VARS
    assert len(out_c["sample"]) == 3
    assert dx.default_sources() is None
    assert torch.isfinite(y).all()


def test_earth2studio_z500_conversion() -> None:
    dx = _make_wrapper(number_of_samples=1)
    x_geopot = torch.zeros((1, 13, 256, 256), dtype=torch.float32)
    x_geopot[:, 12] = 54000.0
    normed = dx._prepare_era5_tensor(x_geopot)
    # 54000 / 9.80665 ~= 5506.47 m
    assert abs(float(normed[0, 12, 0, 0]) - (54000.0 / 9.80665)) < 1e-1
