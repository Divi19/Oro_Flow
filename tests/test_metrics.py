"""Unit tests for the standardized WeatherBench-X / CorrDiff evaluation suite."""

from __future__ import annotations

import numpy as np

from oroflow.eval.metrics import (
    csi,
    evaluate_ensemble_tile,
    fair_crps,
    fss,
    log_spectral_distance,
    mae,
    rmse,
    spread_skill_ratio,
)


def test_fair_crps_matches_bruteforce_pairwise_formula():
    rng = np.random.default_rng(0)
    ens = rng.normal(0.0, 1.0, size=(8, 12, 12))
    target = rng.normal(0.0, 1.0, size=(12, 12))

    fast = fair_crps(ens, target)
    m = ens.shape[0]
    t1 = np.mean(np.abs(ens - target[None, ...]))
    pair = 0.0
    for i in range(m):
        for j in range(m):
            if i != j:
                pair += np.mean(np.abs(ens[i] - ens[j]))
    brute = t1 - pair / (2.0 * m * (m - 1))
    np.testing.assert_allclose(fast, brute, atol=1e-10)


def test_spread_skill_ratio_near_one_for_calibrated_ensemble():
    rng = np.random.default_rng(42)
    # Draw truth and M=32 members from the exact same N(0, 1) distribution -> SSR ~= 1.0
    truth = rng.normal(0.0, 1.0, size=(128, 128))
    ens = rng.normal(0.0, 1.0, size=(32, 128, 128))
    ssr = spread_skill_ratio(ens, truth)
    assert 0.95 < ssr < 1.05


def test_lsd_penalizes_blurred_field_more_than_sharp_match():
    rng = np.random.default_rng(1)
    sharp = rng.normal(0.0, 1.0, size=(64, 64))
    blurred = 0.25 * (
        np.roll(sharp, 1, axis=0)
        + np.roll(sharp, -1, axis=0)
        + np.roll(sharp, 1, axis=1)
        + np.roll(sharp, -1, axis=1)
    )
    assert log_spectral_distance(sharp, sharp) < 1e-6
    assert log_spectral_distance(blurred, sharp) > 2.0


def test_csi_fss_and_full_tile_report():
    y = np.zeros((32, 32), dtype=np.float32)
    y[10:20, 10:20] = 40.0
    assert csi(y, y, 35.0) == 1.0
    assert fss(y, y, 35.0, window_px=9) == 1.0

    # Shifted storm by 2 pixels: CSI drops, but neighborhood FSS stays high
    p_shift = np.roll(y, 2, axis=1)
    assert fss(p_shift, y, 35.0, window_px=9) > csi(p_shift, y, 35.0)

    rng = np.random.default_rng(9)
    target = rng.normal(0.0, 5.0, size=(4, 32, 32)).astype(np.float32)
    target[3] = np.clip(np.abs(target[3]) * 5.0, 0.0, 60.0)
    ens = target[None, ...] + rng.normal(0.0, 1.0, size=(4, 4, 32, 32)).astype(np.float32)
    rep = evaluate_ensemble_tile(ens, target)
    assert set(rep.keys()) == {"t2m", "u10", "v10", "wind_speed", "refc"}
    assert "fair_crps" in rep["t2m"]
    assert "csi_35dbz" in rep["refc"]
    assert rmse(target, target) == 0.0
    assert mae(target, target) == 0.0
