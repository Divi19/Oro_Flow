"""Unit tests for the standardized OroFlow benchmark table generator."""

from __future__ import annotations

import json

from oroflow.eval.benchmark import (
    BenchmarkRow,
    format_markdown_table,
    save_benchmark_report,
)


def test_benchmark_markdown_and_json_roundtrip(tmp_path) -> None:
    rows = [
        BenchmarkRow(
            model_name="ERA5 Bilinear",
            params_m=0.0,
            nfe=0,
            ms_per_member=0.8,
            t2m_rmse_k=1.82,
            u10_rmse_ms=1.79,
            t2m_crps_k=None,
            t2m_ssr=None,
            refc_lsd=3.50,
        ),
        BenchmarkRow(
            model_name="OroFlow (4-step RF)",
            params_m=100.0,
            nfe=8,
            ms_per_member=320.0,
            t2m_rmse_k=1.12,
            u10_rmse_ms=1.18,
            t2m_crps_k=0.71,
            t2m_ssr=0.98,
            refc_lsd=0.42,
            refc_csi_30dbz=0.41,
        ),
    ]
    md = format_markdown_table(rows, title="Test 2025")
    assert "### Test 2025" in md
    assert "| ERA5 Bilinear |" in md
    assert "| OroFlow (4-step RF) |" in md
    assert "| — |" in md

    jpath, mpath = save_benchmark_report(rows, tmp_path, title="Test 2025")
    parsed = json.loads(jpath.read_text())
    assert len(parsed) == 2
    assert parsed[1]["nfe"] == 8
    assert mpath.read_text() == md
