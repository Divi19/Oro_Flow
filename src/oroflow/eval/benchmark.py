"""Standardized 5-row OroFlow benchmark table generator (in-domain + zero-shot Cascades)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchmarkRow:
    """Single row in the standardized OroFlow comparison sheet."""

    model_name: str
    params_m: float
    nfe: int
    ms_per_member: float
    t2m_rmse_k: float
    u10_rmse_ms: float
    t2m_crps_k: float | None
    t2m_ssr: float | None
    refc_lsd: float
    refc_csi_30dbz: float | None = None
    split_tag: str = "test_2025_in_domain"


def format_markdown_table(rows: list[BenchmarkRow], title: str = "OroFlow Benchmark") -> str:
    """Render standardized comparison rows as a GitHub-flavored Markdown table."""
    header = (
        f"### {title}\n\n"
        "| Model | Params | NFE | ms / member | T2m RMSE (K) | U10 RMSE (m/s) | T2m CRPS (K) | Spread/Skill | REFC LSD (↓) | REFC CSI@30dBZ (↑) |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    lines = [header]
    for r in rows:
        crps = f"{r.t2m_crps_k:.3f}" if r.t2m_crps_k is not None else "—"
        ssr = f"{r.t2m_ssr:.3f}" if r.t2m_ssr is not None else "—"
        csi = f"{r.refc_csi_30dbz:.3f}" if r.refc_csi_30dbz is not None else "—"
        lines.append(
            f"| {r.model_name} | {r.params_m:.1f}M | {r.nfe} | {r.ms_per_member:.1f} | "
            f"{r.t2m_rmse_k:.3f} | {r.u10_rmse_ms:.3f} | {crps} | {ssr} | {r.refc_lsd:.3f} | {csi} |\n"
        )
    return "".join(lines)


def save_benchmark_report(
    rows: list[BenchmarkRow],
    out_dir: str | Path,
    title: str = "OroFlow 2025 Benchmark",
) -> tuple[Path, Path]:
    """Save benchmark comparison sheet as both JSON and Markdown."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "benchmark_results.json"
    md_path = out / "benchmark_table.md"
    payload: list[dict[str, Any]] = [r.__dict__ for r in rows]
    json_path.write_text(json.dumps(payload, indent=2))
    md_path.write_text(format_markdown_table(rows, title=title))
    return json_path, md_path
