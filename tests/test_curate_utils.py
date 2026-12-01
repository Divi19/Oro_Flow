"""Unit tests for Phase 1 curation utilities (timestamps, running stats, sanitization)."""

from __future__ import annotations

import numpy as np

from oroflow.data.curate import (
    RunningChannelStats,
    _is_valid_array,
    _sanitize_array,
    generate_timestamps,
    group_by_year_month,
)


def test_generate_timestamps_and_monthly_grouping():
    ts = generate_timestamps("2024-01-01", "2024-02-29", stride_hours=6)
    # 31 days in Jan + 29 days in leap Feb = 60 days * 4 timestamps/day = 240
    assert len(ts) == 240
    grouped = group_by_year_month(ts)
    assert list(grouped.keys()) == ["2024_01", "2024_02"]
    assert len(grouped["2024_01"]) == 124
    assert len(grouped["2024_02"]) == 116


def test_running_channel_stats_matches_numpy():
    rng = np.random.default_rng(123)
    b1 = rng.normal(loc=[280.0, 3.0, -2.0, 1.0], scale=[12.0, 5.0, 4.0, 0.5], size=(5, 16, 16, 4))
    b2 = rng.normal(loc=[280.0, 3.0, -2.0, 1.0], scale=[12.0, 5.0, 4.0, 0.5], size=(7, 16, 16, 4))
    b1 = np.transpose(b1, (0, 3, 1, 2)).astype(np.float32)
    b2 = np.transpose(b2, (0, 3, 1, 2)).astype(np.float32)

    stats = RunningChannelStats(4)
    stats.update(b1)
    stats.update(b2)
    norm = stats.finalize()

    full = np.concatenate([b1, b2], axis=0)
    np.testing.assert_allclose(norm.mean, full.mean(axis=(0, 2, 3)), atol=1e-4)
    np.testing.assert_allclose(norm.std, full.std(axis=(0, 2, 3)), atol=1e-4)


def test_array_validity_and_sanitization():
    good = np.ones((100, 100), dtype=np.float32)
    good[0, 0] = np.nan  # 0.01% NaN -> valid and sanitized
    assert _is_valid_array(good, min_finite_frac=0.999)
    clean = _sanitize_array(good)
    assert np.isfinite(clean).all()
    assert float(clean[0, 0]) == 1.0

    bad = np.ones((100, 100), dtype=np.float32)
    bad[:5, :] = np.nan  # 5% NaN -> rejected
    assert not _is_valid_array(bad, min_finite_frac=0.999)
