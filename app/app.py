"""Interactive ZeroGPU Gradio Space for OroFlow-3km (25 km -> 3 km Weather Downscaling)."""

from __future__ import annotations

try:
    import spaces  # Must be imported before torch on Hugging Face ZeroGPU
    gpu_decorator = spaces.GPU(duration=60)
except Exception:
    def gpu_decorator(fn):  # type: ignore[misc]
        return fn

from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import time
from typing import Any

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from huggingface_hub import hf_hub_download, snapshot_download

from oroflow.data.features import compute_solar_features
from oroflow.data.normalization import ChannelNormalizer
from oroflow.models.sampler import sample_rectified_flow
from oroflow.models.stage1 import Stage1CNextUNet
from oroflow.models.stage2 import Stage2EDM2RFUNet
from oroflow.training.stage2_trainer import ResidualNormalizer

MODEL_REPO = os.environ.get("OROFLOW_MODEL_REPO", "Divi19/oroflow-3km")
DATASET_REPO = os.environ.get("OROFLOW_DATASET_REPO", "Divi19/oroflow-era5-hrrr-3km")
HF_TOKEN = os.environ.get("HF_TOKEN") or None

REGION_LABELS = {
    "Cascades (Unseen Mountains)": "cascades",
    "Rockies (Alpine Mountains)": "rockies",
    "Midwest (Storm Plains)": "midwest",
    "Gulf Coast (Coastline)": "gulf_coast",
}

SEASON_SHARDS = {
    "July 2025 — Summer": "test/test_2025_07.npz",
    "Jan 2025 — Winter": "test/test_2025_01.npz",
    "Apr 2025 — Spring": "test/test_2025_04.npz",
    "Oct 2025 — Fall": "test/test_2025_10.npz",
}

TERRAIN_SCALE = np.array([2000.0, 1000.0, 100.0, 100.0, 500.0, 1.0], dtype=np.float32)[:, None, None]

CUSTOM_CSS = """
::selection { background: rgba(56, 189, 248, 0.28); color: #f8fafc; }
:focus-visible { outline: 2px solid #38bdf8 !important; outline-offset: 2px !important; }
html, body { background: #090d16 !important; }
.gradio-container {
    max-width: 1240px !important;
    margin: 0 auto !important;
    padding: 16px 20px 32px !important;
    overflow-x: clip !important;
}
.of-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 16px;
    flex-wrap: wrap;
    border-bottom: 1px solid #1e293b;
    padding-bottom: 14px;
    margin-bottom: 18px;
}
.of-title {
    margin: 0;
    font-size: 1.5rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #f8fafc;
}
.of-sub {
    margin: 5px 0 0 0;
    font-size: 0.92rem;
    color: #a8b3cf;
    max-width: 68ch;
    line-height: 1.45;
}
.of-links {
    display: flex;
    gap: 16px;
    font-size: 0.875rem;
    font-weight: 500;
}
.of-links a {
    color: #cbd5e1;
    text-decoration: none;
    text-underline-offset: 4px;
    transition: color 160ms ease-out;
}
.of-links a:hover {
    color: #f8fafc;
    text-decoration: underline;
    text-decoration-color: #38bdf8;
}
.of-sidebar {
    background: #0d1322 !important;
    border: 1px solid #1e293b !important;
    border-radius: 12px !important;
    padding: 14px !important;
}
.of-telemetry {
    display: flex;
    flex-wrap: wrap;
    align-items: stretch;
    background: #0d1322;
    border: 1px solid #1e293b;
    border-radius: 12px;
    margin-bottom: 16px;
    font-variant-numeric: tabular-nums;
}
.of-tel-item {
    flex: 1 1 180px;
    padding: 12px 16px;
    border-right: 1px solid #1e293b;
}
.of-tel-item:last-child { border-right: none; }
.of-tel-label {
    font-size: 0.78rem;
    color: #a8b3cf;
    margin-bottom: 3px;
}
.of-tel-value {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 1.05rem;
    font-weight: 600;
    color: #f8fafc;
}
.of-tel-meta {
    font-size: 0.8rem;
    color: #94a3b8;
    margin-top: 2px;
}
.of-good { color: #34d399; font-weight: 600; }
.of-guide {
    background: #0d1322;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 24px 26px;
    color: #cbd5e1;
    line-height: 1.55;
}
.of-guide h3 {
    margin: 0 0 8px 0;
    font-size: 1.05rem;
    font-weight: 600;
    color: #f8fafc;
}
.of-guide p {
    margin: 0 0 14px 0;
    font-size: 0.92rem;
    color: #a8b3cf;
    max-width: 66ch;
}
.of-guide-list {
    margin: 0;
    padding-left: 18px;
    font-size: 0.9rem;
    color: #cbd5e1;
}
.of-guide-list li { margin-bottom: 6px; }
.of-sec-heading {
    margin: 18px 0 6px 0 !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    color: #e2e8f0 !important;
    letter-spacing: -0.01em !important;
}
@media (max-width: 760px) {
    .of-tel-item { border-right: none; border-bottom: 1px solid #1e293b; }
    .of-tel-item:last-child { border-bottom: none; }
}
"""

_CACHE: dict[str, Any] = {}


def _load_assets() -> dict[str, Any]:
    """Download and cache models, normalizers, and static terrain on CPU (ZeroGPU-safe)."""
    if "loaded" in _CACHE:
        return _CACHE

    local_model_dir = Path(
        snapshot_download(
            repo_id=MODEL_REPO,
            allow_patterns=["config.json", "stage1/*", "stage2/*", "residual_stats.json"],
            token=HF_TOKEN,
        )
    )
    stage1 = Stage1CNextUNet.from_pretrained(local_model_dir / "stage1").eval()
    stage2 = Stage2EDM2RFUNet.from_pretrained(local_model_dir / "stage2").eval()
    res_norm = ResidualNormalizer.from_json(local_model_dir / "residual_stats.json")

    stats_p = hf_hub_download(DATASET_REPO, "norm_stats.json", repo_type="dataset", token=HF_TOKEN)
    stats = json.loads(Path(stats_p).read_text())
    era5_norm = ChannelNormalizer.from_dict(stats["era5"])
    target_norm = ChannelNormalizer.from_dict(stats["target"])

    terr_p = hf_hub_download(DATASET_REPO, "static_terrain.npz", repo_type="dataset", token=HF_TOKEN)
    with np.load(terr_p) as st:
        terrain_raw = {r: st[f"{r}_terrain"].astype(np.float32) for r in REGION_LABELS.values()}
        terrain = {r: terrain_raw[r] / TERRAIN_SCALE for r in REGION_LABELS.values()}
        elevation_m = {r: np.clip(terrain_raw[r][0], 0.0, 4500.0) for r in REGION_LABELS.values()}
        lats = {r: st[f"{r}_lats"].astype(np.float32) for r in REGION_LABELS.values()}
        lons = {r: st[f"{r}_lons"].astype(np.float32) for r in REGION_LABELS.values()}

    _CACHE.update(
        {
            "loaded": True,
            "stage1": stage1,
            "stage2": stage2,
            "res_norm": res_norm,
            "era5_norm": era5_norm,
            "target_norm": target_norm,
            "terrain": terrain,
            "elevation_m": elevation_m,
            "lats": lats,
            "lons": lons,
            "shards": {},
        }
    )
    return _CACHE


def _load_shard(rel_path: str) -> dict[str, np.ndarray]:
    assets = _load_assets()
    if rel_path not in assets["shards"]:
        p = hf_hub_download(DATASET_REPO, rel_path, repo_type="dataset", token=HF_TOKEN)
        with np.load(p) as npz:
            assets["shards"][rel_path] = {k: npz[k] for k in npz.files}
    return assets["shards"][rel_path]


def _pick_strongest_storm_idx(region_label: str, season_label: str) -> int:
    region = REGION_LABELS[region_label]
    shard = _load_shard(SEASON_SHARDS[season_label])
    refc = shard[f"{region}_hrrr"][:, 3].astype(np.float32)
    p99 = np.percentile(refc.reshape(refc.shape[0], -1), 99, axis=1)
    return int(np.argmax(p99))


def _extract_variable(arr_mchw: np.ndarray, variable: str) -> tuple[np.ndarray, str, str]:
    if variable == "Temperature (°C)":
        return arr_mchw[..., 0, :, :] - 273.15, "°C", "coolwarm"
    if variable == "Wind Speed (mph)":
        wspd_ms = np.hypot(arr_mchw[..., 1, :, :], arr_mchw[..., 2, :, :])
        return wspd_ms * 2.23694, "mph", "viridis"
    return np.clip(arr_mchw[..., 3, :, :], 0.0, 75.0), "dBZ", "turbo"


def _fig_to_pil(fig: plt.Figure) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


@gpu_decorator
def run_downscaling(
    region_label: str,
    season_label: str,
    variable: str,
    sampler_mode: str,
    num_members: int,
    time_idx: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], str]:
    """Run OroFlow 25 km -> 3 km downscaling and render clean scientific figures."""
    assets = _load_assets()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    region = REGION_LABELS[region_label]
    shard = _load_shard(SEASON_SHARDS[season_label])

    ts_arr = shard["timestamps_unix"]
    idx = int(np.clip(time_idx, 0, len(ts_arr) - 1))
    unix_ts = int(ts_arr[idx])
    dt = datetime.fromtimestamp(unix_ts, tz=timezone.utc)

    era5_raw = shard[f"{region}_era5"][idx].astype(np.float32)
    hrrr_raw = shard[f"{region}_hrrr"][idx].astype(np.float32)

    era5_n = assets["era5_norm"].transform(era5_raw)
    solar = compute_solar_features(assets["lats"][region], assets["lons"][region], dt)
    static_hr = np.concatenate([assets["terrain"][region], solar], axis=0).astype(np.float32)

    stage1 = assets["stage1"]
    stage2 = assets["stage2"]
    res_norm: ResidualNormalizer = assets["res_norm"]
    M = int(np.clip(num_members, 2, 16))

    try:
        era5_t = torch.from_numpy(era5_n).unsqueeze(0).to(device)
        static_t = torch.from_numpy(static_hr).unsqueeze(0).to(device)
        stage1.to(device)
        stage2.to(device)

        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
            torch.cuda.synchronize()
        t0 = time.monotonic()

        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda"
            else torch.amp.autocast("cpu", enabled=False)
        )
        with torch.inference_mode(), amp_ctx:
            mu_hat = stage1(era5_t, static_t).float()
            if sampler_mode.startswith("Stage-1"):
                ens_norm = mu_hat.expand(M, -1, -1, -1)
            else:
                method = "euler" if "4 steps" in sampler_mode else "midpoint"
                r_unit = sample_rectified_flow(
                    stage2,
                    mu_hat.expand(M, -1, -1, -1),
                    era5_t.expand(M, -1, -1, -1),
                    static_t.expand(M, -1, -1, -1),
                    num_steps=4,
                    method=method,
                )
                ens_norm = mu_hat + res_norm.denormalize(r_unit)

        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        ens_cpu = ens_norm.cpu().numpy()
    finally:
        stage1.to("cpu")
        stage2.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ms_per_member = elapsed_ms / (1 if sampler_mode.startswith("Stage-1") else M)
    ens_phys = assets["target_norm"].inverse_transform(ens_cpu)

    era5_proxy = np.zeros_like(hrrr_raw)
    era5_proxy[0], era5_proxy[1], era5_proxy[2] = era5_raw[0], era5_raw[2], era5_raw[3]

    gt_v, unit, cmap = _extract_variable(hrrr_raw, variable)
    era5_v, _, _ = _extract_variable(era5_proxy, variable)
    ens_v, _, _ = _extract_variable(ens_phys, variable)
    mean_v = ens_v.mean(axis=0)
    spread_v = ens_v.std(axis=0)
    elev_m = assets["elevation_m"][region]

    if variable == "Storm Radar (dBZ)":
        vmin, vmax = 0.0, 55.0
    else:
        vmin, vmax = float(np.percentile(gt_v, 2)), float(np.percentile(gt_v, 98))

    # Figure 1: Main 4-panel comparison
    fig1, axes1 = plt.subplots(1, 4, figsize=(16.8, 4.2), facecolor="#090d16")
    fig1.subplots_adjust(wspace=0.05, top=0.83, bottom=0.03, left=0.01, right=0.925)
    panels = [
        ("25 km Input (ERA5)", era5_v),
        ("OroFlow-3km (Sample 1)", ens_v[0]),
        (f"OroFlow-3km ({M}-Sample Mean)", mean_v),
        ("3 km Ground Truth (HRRR)", gt_v),
    ]
    for ax, (title, arr) in zip(axes1, panels):
        im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10.5, fontweight="semibold", color="#e2e8f0", pad=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e293b")
            spine.set_linewidth(0.8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig1.suptitle(
        f"{region_label}  ·  {dt.strftime('%Y-%m-%d %H:%M UTC')}  ·  {variable}",
        fontsize=11.5,
        fontweight="medium",
        color="#a8b3cf",
        y=0.96,
    )
    cax1 = fig1.add_axes([0.938, 0.06, 0.012, 0.73])
    cbar1 = fig1.colorbar(im, cax=cax1)
    cbar1.outline.set_edgecolor("#1e293b")
    cbar1.set_label(unit, color="#a8b3cf", fontsize=9.5)
    cbar1.ax.yaxis.set_tick_params(color="#64748b", labelcolor="#a8b3cf", labelsize=8.5)
    img1 = _fig_to_pil(fig1)

    # Figure 2: 3 km Terrain + 2 Scenarios + Uncertainty Spread
    fig2, axes2 = plt.subplots(1, 4, figsize=(16.8, 4.0), facecolor="#090d16")
    fig2.subplots_adjust(wspace=0.14, top=0.86, bottom=0.04, left=0.01, right=0.96)

    im_t = axes2[0].imshow(elev_m, origin="lower", cmap="terrain")
    axes2[0].set_title("3 km Elevation Map", fontsize=10.5, fontweight="semibold", color="#e2e8f0", pad=7)
    cb_t = fig2.colorbar(im_t, ax=axes2[0], fraction=0.046, pad=0.03)
    cb_t.outline.set_edgecolor("#1e293b")
    cb_t.set_label("m", color="#a8b3cf", fontsize=8.5)
    cb_t.ax.yaxis.set_tick_params(color="#64748b", labelcolor="#a8b3cf", labelsize=8)

    for col, m_idx in enumerate([0, min(1, M - 1)], start=1):
        axes2[col].imshow(ens_v[m_idx], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        axes2[col].set_title(f"Ensemble Member {m_idx + 1}", fontsize=10.5, color="#cbd5e1", pad=7)

    im_sp = axes2[3].imshow(spread_v, origin="lower", cmap="magma")
    axes2[3].set_title(f"Ensemble Spread ({M} Runs)", fontsize=10.5, fontweight="semibold", color="#e2e8f0", pad=7)
    cb_s = fig2.colorbar(im_sp, ax=axes2[3], fraction=0.046, pad=0.03)
    cb_s.outline.set_edgecolor("#1e293b")
    cb_s.set_label(unit, color="#a8b3cf", fontsize=8.5)
    cb_s.ax.yaxis.set_tick_params(color="#64748b", labelcolor="#a8b3cf", labelsize=8)

    for ax in axes2:
        for spine in ax.spines.values():
            spine.set_edgecolor("#1e293b")
            spine.set_linewidth(0.8)
        ax.set_xticks([])
        ax.set_yticks([])
    img2 = _fig_to_pil(fig2)

    rmse_era5 = float(np.sqrt(np.mean((era5_v - gt_v) ** 2)))
    rmse_oro = float(np.sqrt(np.mean((mean_v - gt_v) ** 2)))
    imp_pct = (1.0 - rmse_oro / max(rmse_era5, 1e-6)) * 100.0
    max_elev = float(np.max(elev_m))
    hw_short = hw.replace("NVIDIA ", "").replace(" Server Edition", "")

    if variable == "Storm Radar (dBZ)":
        acc_val = f"{rmse_oro:.1f} dBZ"
        acc_sub = f"Synthesized from 25 km ERA5 (truth peak {float(np.max(gt_v)):.0f} dBZ)"
    else:
        acc_val = f"{rmse_oro:.2f} {unit}"
        delta_txt = (
            f"<span class='of-good'>{imp_pct:.1f}% less error</span>"
            if imp_pct >= 0.0
            else f"{abs(imp_pct):.1f}% more error"
        )
        acc_sub = f"vs. {rmse_era5:.2f} {unit} ERA5 · {delta_txt}"

    summary = (
        f"<div class='of-telemetry'>"
        f"  <div class='of-tel-item'>"
        f"    <div class='of-tel-label'>Inference Latency ({hw_short})</div>"
        f"    <div class='of-tel-value'>{ms_per_member:.1f} ms / member</div>"
        f"    <div class='of-tel-meta'>{elapsed_ms:.0f} ms total ({M} runs) · {dt.strftime('%Y-%m-%d %H:%MZ')}</div>"
        f"  </div>"
        f"  <div class='of-tel-item'>"
        f"    <div class='of-tel-label'>3 km Error (RMSE)</div>"
        f"    <div class='of-tel-value'>{acc_val}</div>"
        f"    <div class='of-tel-meta'>{acc_sub}</div>"
        f"  </div>"
        f"  <div class='of-tel-item'>"
        f"    <div class='of-tel-label'>Ensemble Uncertainty Spread</div>"
        f"    <div class='of-tel-value'>{float(np.mean(spread_v)):.2f} {unit}</div>"
        f"    <div class='of-tel-meta'>{M} scenarios · peak elevation {max_elev:.0f} m</div>"
        f"  </div>"
        f"</div>"
    )
    return (
        gr.update(visible=True),
        gr.update(value=img1, visible=True),
        gr.update(visible=True),
        gr.update(value=img2, visible=True),
        summary,
    )


def _run_preset(
    region_label: str,
    season_label: str,
    variable: str,
    sampler_mode: str,
    time_idx: int,
    seed: int,
):
    h1, i1, h2, i2, summary = run_downscaling(
        region_label, season_label, variable, sampler_mode, 8, time_idx, seed
    )
    return region_label, season_label, variable, sampler_mode, 8, time_idx, seed, h1, i1, h2, i2, summary


def _jump_and_run_storm(
    region_label: str,
    season_label: str,
    sampler_mode: str,
    num_members: int,
    seed: int,
):
    storm_idx = _pick_strongest_storm_idx(region_label, season_label)
    h1, i1, h2, i2, summary = run_downscaling(
        region_label,
        season_label,
        "Storm Radar (dBZ)",
        sampler_mode,
        num_members,
        storm_idx,
        seed,
    )
    return storm_idx, "Storm Radar (dBZ)", h1, i1, h2, i2, summary


BENCHMARK_MD = """
### Unified 5-Model Benchmark (Unseen 2025 NOAA HRRRv4)

| Model | Params | VRAM | Speed / Tile (**Lower = Better**) | In-Domain T2m RMSE (**↓**) | In-Domain CRPS (**↓**) | Unseen Cascades RMSE (**↓**) | Calibration (**1.00 = Ideal**) |
|---|---:|---:|---:|---:|---:|---:|---:|
| ERA5 Bilinear (25 km input) | 0M | — | 0.5 ms (A100) | 1.72 °C | 1.31 °C | 2.41 °C | — |
| NVIDIA `corrdiff-era5-hrrr` *(99 vars)* | 678M | 10.4 GB | 2,609 ms (A100) | 2.49 °C | 1.31 °C | 3.03 °C | — |
| CorrDiff-EDM (7 steps, fast) | 73.3M | ~2 GB | 493 ms (T4) | 2.01 °C *(collapses)* | 1.07 °C | 2.33 °C | 1.72 |
| CorrDiff-EDM (35 steps, matched) | 73.3M | ~2 GB | 2,729 ms (T4) | 1.52 °C | 0.82 °C | 1.76 °C | 0.77 |
| OroFlow Stage-1 *(1-step mean)* | **28.4M** | **<1 GB** | **16–29 ms (A100)** | **1.27 °C** | 0.98 °C | 1.75 °C | — |
| **OroFlow-3km (4 steps, Euler)** | **73.3M** | **~2 GB** | **41 ms (A100)** | **1.30 °C** | **0.72 °C** | **1.66 °C** *(−31%)* | 0.78 |
| **OroFlow-3km (8 steps, Midpoint)** | **73.3M** | **~2 GB** | **80 ms (A100)** | **1.31 °C** | **0.71 °C** | **1.68 °C** | **0.99–1.05** |

- **Model Weights:** [Divi19/oroflow-3km](https://huggingface.co/Divi19/oroflow-3km) (Apache-2.0)
- **5-Year Paired Dataset (2021–2025):** [Divi19/oroflow-era5-hrrr-3km](https://huggingface.co/datasets/Divi19/oroflow-era5-hrrr-3km)
- **Source Code:** [github.com/Divi19/Oro_Flow](https://github.com/Divi19/Oro_Flow)
"""


def build_demo() -> gr.Blocks:
    theme = gr.themes.Base(
        primary_hue="sky",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    ).set(
        body_background_fill="#090d16",
        body_background_fill_dark="#090d16",
        block_background_fill="#0d1322",
        block_background_fill_dark="#0d1322",
        block_border_color="#1e293b",
        block_border_color_dark="#1e293b",
        block_radius="12px",
        button_primary_background_fill="#0284c7",
        button_primary_background_fill_hover="#0369a1",
        button_primary_text_color="#ffffff",
        button_secondary_background_fill="#162033",
        button_secondary_background_fill_hover="#1e293b",
        button_secondary_text_color="#e2e8f0",
    )

    with gr.Blocks(title="OroFlow 3km", theme=theme, css=CUSTOM_CSS) as demo:
        gr.HTML(
            """
            <div class="of-header">
              <div>
                <h1 class="of-title">OroFlow 3km</h1>
                <p class="of-sub">
                  Physics-aware 25 km → 3 km weather downscaling and ensemble uncertainty · 73.3M pure PyTorch · 4–8 ODE steps
                </p>
              </div>
              <div class="of-links">
                <a href="https://huggingface.co/Divi19/oroflow-3km" target="_blank">Model Weights</a>
                <a href="https://huggingface.co/datasets/Divi19/oroflow-era5-hrrr-3km" target="_blank">5-Year Dataset</a>
                <a href="https://github.com/Divi19/Oro_Flow" target="_blank">GitHub</a>
              </div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Interactive Downscaling"):
                with gr.Row():
                    p1_btn = gr.Button("Preset: Cascades Zero-Shot Temp", variant="secondary", size="sm")
                    p2_btn = gr.Button("Preset: Rockies Winter Front", variant="secondary", size="sm")
                    p3_btn = gr.Button("Preset: Midwest Storm Radar", variant="secondary", size="sm")
                    p4_btn = gr.Button("Preset: Gulf Coast Wind", variant="secondary", size="sm")

                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=290, elem_classes=["of-sidebar"]):
                        region_dd = gr.Dropdown(
                            choices=list(REGION_LABELS.keys()),
                            value="Cascades (Unseen Mountains)",
                            label="Region (768 × 768 km)",
                            info="Cascades is held-out zero-shot terrain.",
                        )
                        season_dd = gr.Dropdown(
                            choices=list(SEASON_SHARDS.keys()),
                            value="July 2025 — Summer",
                            label="2025 Test Season",
                        )
                        var_dd = gr.Radio(
                            choices=["Temperature (°C)", "Wind Speed (mph)", "Storm Radar (dBZ)"],
                            value="Temperature (°C)",
                            label="Variable",
                        )
                        run_btn = gr.Button("Run 3 km Downscaling", variant="primary")
                        storm_btn = gr.Button("Find & Run Peak Storm in Month", variant="secondary")

                        with gr.Accordion("Advanced Settings", open=False):
                            mode_dd = gr.Dropdown(
                                choices=[
                                    "Best Calibrated (8 steps, Midpoint)",
                                    "Fastest (4 steps, Euler)",
                                    "Stage-1 Mean Only (1 step)",
                                ],
                                value="Best Calibrated (8 steps, Midpoint)",
                                label="Sampler Mode",
                            )
                            m_sl = gr.Slider(2, 16, value=8, step=2, label="Ensemble Members (M)")
                            time_sl = gr.Slider(0, 119, value=24, step=1, label="6-Hourly Snapshot Index")
                            seed_num = gr.Number(value=42, precision=0, label="Seed")

                    with gr.Column(scale=9, min_width=520):
                        metrics_md = gr.HTML(
                            """
                            <div class="of-guide">
                              <h3>How to test OroFlow 3km live</h3>
                              <p>
                                Pick any preset button above or choose a region, 2025 season, and variable on the left,
                                then click <strong>Run 3 km Downscaling</strong>. Every run executes live on ZeroGPU in ~2 seconds.
                              </p>
                              <ul class="of-guide-list">
                                <li><strong>Top strip:</strong> compares blurry 25 km ERA5 input, a single OroFlow-3km scenario, the multi-scenario mean, and real 3 km NOAA HRRR truth.</li>
                                <li><strong>Bottom strip:</strong> shows the 3 km mountain/coastline elevation map alongside individual ensemble members and forecast uncertainty spread.</li>
                                <li><strong>Zero-shot test:</strong> choose <em>Cascades (Unseen Mountains)</em> to evaluate on a mountain range never seen during training.</li>
                              </ul>
                            </div>
                            """
                        )
                        hdr_main = gr.Markdown(
                            "25 km input vs. OroFlow-3km vs. 3 km NOAA HRRR ground truth",
                            visible=False,
                            elem_classes=["of-sec-heading"],
                        )
                        img_main = gr.Image(show_label=False, container=False, type="pil", visible=False)
                        hdr_ens = gr.Markdown(
                            "3 km terrain conditioning, ensemble members, and forecast spread",
                            visible=False,
                            elem_classes=["of-sec-heading"],
                        )
                        img_ens = gr.Image(show_label=False, container=False, type="pil", visible=False)

                all_outputs = [hdr_main, img_main, hdr_ens, img_ens, metrics_md]
                preset_outputs = [region_dd, season_dd, var_dd, mode_dd, m_sl, time_sl, seed_num, *all_outputs]

                run_btn.click(
                    fn=run_downscaling,
                    inputs=[region_dd, season_dd, var_dd, mode_dd, m_sl, time_sl, seed_num],
                    outputs=all_outputs,
                )
                storm_btn.click(
                    fn=_jump_and_run_storm,
                    inputs=[region_dd, season_dd, mode_dd, m_sl, seed_num],
                    outputs=[time_sl, var_dd, *all_outputs],
                )

                p1_btn.click(
                    fn=lambda: _run_preset(
                        "Cascades (Unseen Mountains)", "July 2025 — Summer", "Temperature (°C)",
                        "Best Calibrated (8 steps, Midpoint)", 24, 42
                    ),
                    outputs=preset_outputs,
                )
                p2_btn.click(
                    fn=lambda: _run_preset(
                        "Rockies (Alpine Mountains)", "Jan 2025 — Winter", "Temperature (°C)",
                        "Best Calibrated (8 steps, Midpoint)", 16, 42
                    ),
                    outputs=preset_outputs,
                )
                p3_btn.click(
                    fn=lambda: _run_preset(
                        "Midwest (Storm Plains)", "July 2025 — Summer", "Storm Radar (dBZ)",
                        "Fastest (4 steps, Euler)", 45, 7
                    ),
                    outputs=preset_outputs,
                )
                p4_btn.click(
                    fn=lambda: _run_preset(
                        "Gulf Coast (Coastline)", "Apr 2025 — Spring", "Wind Speed (mph)",
                        "Best Calibrated (8 steps, Midpoint)", 36, 42
                    ),
                    outputs=preset_outputs,
                )

            with gr.Tab("Benchmarks"):
                gr.Markdown(BENCHMARK_MD)
    return demo


if __name__ == "__main__":
    try:
        _load_assets()
    except Exception as exc:
        print(f"Startup asset pre-warm skipped: {exc}", flush=True)
    build_demo().launch()
