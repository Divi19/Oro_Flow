"""Unit tests for location-blind terrain/solar features and skew-safe normalization."""

from __future__ import annotations

from datetime import datetime, timezone
import numpy as np

from oroflow.data.features import compute_solar_features, compute_terrain_features
from oroflow.data.normalization import (
    ChannelNormalizer,
    forward_refc_transform,
    inverse_refc_transform,
)


def test_terrain_features_shape_and_delta_z():
    hgt_hr = np.full((64, 64), 2500.0, dtype=np.float32)
    hgt_hr[20:40, 20:40] = 3500.0
    z_lr = np.full((64, 64), 2000.0, dtype=np.float32)
    land = np.ones((64, 64), dtype=np.float32)

    feat = compute_terrain_features(hgt_hr, z_lr, land)
    assert feat.shape == (6, 64, 64)
    assert np.isfinite(feat).all()
    # delta_z at peak should be 3500 - 2000 = 1500 m
    assert float(feat[1, 30, 30]) == 1500.0
    # ruggedness > 0 along step edge, 0 in flat interior
    assert float(feat[4, 20, 30]) > 0.0
    assert float(feat[4, 5, 5]) == 0.0


def test_solar_features_depend_on_local_sun_not_raw_utc():
    # Seattle (~-120 deg) at 20:00 UTC is local solar noon;
    # NYC (~-75 deg) at 17:00 UTC is also local solar noon.
    lats = np.full((4, 4), 40.0, dtype=np.float64)
    seattle_lons = np.full((4, 4), -120.0, dtype=np.float64)
    nyc_lons = np.full((4, 4), -75.0, dtype=np.float64)

    f_sea = compute_solar_features(lats, seattle_lons, datetime(2024, 6, 21, 20, 0, tzinfo=timezone.utc))
    f_nyc = compute_solar_features(lats, nyc_lons, datetime(2024, 6, 21, 17, 0, tzinfo=timezone.utc))

    assert f_sea.shape == (3, 4, 4)
    # Local solar zenith angle at local noon should match closely despite different UTC hours
    np.testing.assert_allclose(f_sea[0], f_nyc[0], atol=1e-4)
    assert float(f_sea[0, 0, 0]) > 0.9  # High summer noon sun


def test_refc_log_transform_clamps_negatives_and_inverts():
    raw = np.array([-10.0, -1.0, 0.0, 5.0, 25.0, 55.0, 75.0], dtype=np.float32)
    z = forward_refc_transform(raw)
    assert float(z[0]) == 0.0
    assert float(z[1]) == 0.0
    rec = inverse_refc_transform(z)
    np.testing.assert_allclose(rec[2:], raw[2:], atol=1e-5, rtol=1e-5)
    assert (rec >= 0.0).all()


def test_channel_normalizer_round_trip_and_serialization(tmp_path):
    rng = np.random.default_rng(7)
    x = np.stack(
        [
            rng.normal(285.0, 10.0, size=(2, 16, 16)),  # t2m
            rng.normal(2.0, 5.0, size=(2, 16, 16)),     # u10
            rng.normal(-1.0, 5.0, size=(2, 16, 16)),    # v10
            np.clip(rng.exponential(12.0, size=(2, 16, 16)), 0.0, 70.0),  # refc
        ],
        axis=1,
    ).astype(np.float32)

    norm = ChannelNormalizer(
        mean=np.array([285.0, 2.0, -1.0, 0.8], dtype=np.float32),
        std=np.array([10.0, 5.0, 5.0, 0.6], dtype=np.float32),
        log_channels=(3,),
    )
    path = tmp_path / "norm.json"
    norm.save(path)
    loaded = ChannelNormalizer.load(path)

    x_norm = loaded.transform(x)
    x_rec = loaded.inverse_transform(x_norm)
    np.testing.assert_allclose(x_rec, x, atol=1e-4, rtol=1e-4)
