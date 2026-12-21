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
    "July 2025 — Summer Storms": "test/test_2025_07.npz",
    "Jan 2025 — Winter Fronts": "test/test_2025_01.npz",
    "Apr 2025 — Spring Storms": "test/test_2025_04.npz",
    "Oct 2025 — Fall Weather": "test/test_2025_10.npz",
}

TERRAIN_SCALE = np.array([2000.0, 1000.0, 100.0, 100.0, 500.0, 1.0], dtype=np.float32)[:, None, None]

CUSTOM_CSS = """
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; }
.hero-box {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 18px 22px;
    margin-bottom: 14px;
}
.hero-box h1 { margin: 0 0 6px 0; font-size: 1.75rem; color: #f8fafc; }
.hero-box p { margin: 4px 0; color: #cbd5e1; font-size: 0.96rem; }
.step-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 12px;
}
.step-pill {
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: #e0f2fe;
    border-radius: 999px;
    padding: 5px 13px;
    font-size: 0.85rem;
    font-weight: 600;
}
.kpi-card {
    background: #0f172a;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 12px 16px;
    margin-bottom: 10px;
}
.section-hdr {
    margin: 10px 0 4px 0 !important;
    font-size: 1.02rem !important;
    font-weight: 700 !important;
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
            allow_patterns=["stage1/*", "stage2/*", "residual_stats.json"],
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
    """Return the timestamp index with the strongest radar reflectivity in the chosen month/region."""
    region = REGION_LABELS[region_label]
    shard = _load_shard(SEASON_SHARDS[season_label])
    refc = shard[f"{region}_hrrr"][:, 3].astype(np.float32)
    p99 = np.percentile(refc.reshape(refc.shape[0], -1), 99, axis=1)
    return int(np.argmax(p99))


def _extract_variable(arr_mchw: np.ndarray, variable: str) -> tuple[np.ndarray, str, str]:
    """Convert (..., 4, H, W) physical array to requested display variable, unit, and cmap."""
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
    """Run OroFlow 25 km -> 3 km downscaling and render clean comparison + terrain/uncertainty images."""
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

    # Figure 1: Main 4-panel comparison (dark theme, zero text clipping)
    fig1, axes1 = plt.subplots(1, 4, figsize=(16.8, 4.3), facecolor="#0b1120")
    fig1.subplots_adjust(wspace=0.06, top=0.84, bottom=0.04, left=0.01, right=0.92)
    panels = [
        ("Blurry 25 km Input (ERA5)", era5_v),
        ("OroFlow-3km (1 Scenario)", ens_v[0]),
        (f"OroFlow-3km ({M}-Scenario Avg)", mean_v),
        ("Real 3 km Truth (NOAA HRRR)", gt_v),
    ]
    for ax, (title, arr) in zip(axes1, panels):
        im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#f8fafc", pad=8)
        ax.axis("off")
    fig1.suptitle(
        f"{region_label}   •   {dt.strftime('%Y-%m-%d %H:%M UTC')}   •   {variable}",
        fontsize=13,
        fontweight="bold",
        color="#38bdf8",
        y=0.97,
    )
    cax1 = fig1.add_axes([0.935, 0.08, 0.013, 0.72])
    cbar1 = fig1.colorbar(im, cax=cax1)
    cbar1.set_label(unit, color="#e2e8f0", fontsize=10, fontweight="bold")
    cbar1.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=9)
    img1 = _fig_to_pil(fig1)

    # Figure 2: 3 km Terrain Map + 2 Distinct Scenarios + Uncertainty Spread
    fig2, axes2 = plt.subplots(1, 4, figsize=(16.8, 4.1), facecolor="#0b1120")
    fig2.subplots_adjust(wspace=0.14, top=0.86, bottom=0.05, left=0.01, right=0.96)

    im_t = axes2[0].imshow(elev_m, origin="lower", cmap="terrain")
    axes2[0].set_title("3 km Terrain Map (Input)", fontsize=11, fontweight="bold", color="#f8fafc", pad=7)
    axes2[0].axis("off")
    cb_t = fig2.colorbar(im_t, ax=axes2[0], fraction=0.046, pad=0.03)
    cb_t.set_label("Elev (m)", color="#cbd5e1", fontsize=8.5)
    cb_t.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8)

    for col, m_idx in enumerate([0, min(1, M - 1)], start=1):
        axes2[col].imshow(ens_v[m_idx], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        axes2[col].set_title(f"Possible Scenario #{m_idx + 1}", fontsize=11, color="#e2e8f0", pad=7)
        axes2[col].axis("off")

    im_sp = axes2[3].imshow(spread_v, origin="lower", cmap="magma")
    axes2[3].set_title(f"Forecast Uncertainty ({M} Runs)", fontsize=11, fontweight="bold", color="#f8fafc", pad=7)
    axes2[3].axis("off")
    cb_s = fig2.colorbar(im_sp, ax=axes2[3], fraction=0.046, pad=0.03)
    cb_s.set_label(f"Spread ({unit})", color="#cbd5e1", fontsize=8.5)
    cb_s.ax.yaxis.set_tick_params(color="#cbd5e1", labelcolor="#cbd5e1", labelsize=8)
    img2 = _fig_to_pil(fig2)

    rmse_era5 = float(np.sqrt(np.mean((era5_v - gt_v) ** 2)))
    rmse_oro = float(np.sqrt(np.mean((mean_v - gt_v) ** 2)))
    imp_pct = (1.0 - rmse_oro / max(rmse_era5, 1e-6)) * 100.0
    max_elev = float(np.max(elev_m))

    if variable == "Storm Radar (dBZ)":
        acc_str = (
            f"25 km ERA5 has no storm radar — OroFlow synthesized 3 km radar cells "
            f"(RMSE <code>{rmse_oro:.1f} dBZ</code>, peak truth <code>{float(np.max(gt_v)):.0f} dBZ</code>)"
        )
    else:
        acc_str = (
            f"<code>{rmse_era5:.2f} {unit}</code> (blurry 25 km) &rarr; <strong><code>{rmse_oro:.2f} {unit}</code></strong> (OroFlow 3 km) &mdash; "
            f"<strong style='color:#34d399;'>{imp_pct:+.1f}% error reduction</strong>"
        )

    summary = (
        f"<div class='kpi-card'>"
        f"<strong>Live ZeroGPU Run</strong> ({hw} &nbsp;•&nbsp; {dt.strftime('%Y-%m-%d %H:%M UTC')})<br/>"
        f"⚡ <strong>Speed:</strong> <code>{ms_per_member:.1f} ms / scenario</code> ({elapsed_ms:.0f} ms total for {M} scenarios)<br/>"
        f"🎯 <strong>Accuracy:</strong> {acc_str}<br/>"
        f"🗺️ <strong>Uncertainty:</strong> Avg spread <code>{float(np.mean(spread_v)):.2f} {unit}</code> "
        f"(brighter = higher storm/mountain uncertainty; peak elevation <code>{max_elev:.0f} m</code>)"
        f"</div>"
    )
    return (
        gr.update(visible=True),
        gr.update(value=img1, visible=True),
        gr.update(visible=True),
        gr.update(value=img2, visible=True),
        summary,
    )


def _jump_and_run_storm(
    region_label: str,
    season_label: str,
    sampler_mode: str,
    num_members: int,
    seed: int,
):
    """Find the strongest storm timestamp in this month/region and immediately run live radar downscaling."""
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
## Why OroFlow-3km Exists

Global weather models (ERA5, ECMWF IFS, GraphCast, GenCast, AIFS) run at ~25 km spacing, smoothing mountains, coastlines, and thunderstorm cells into coarse blocks.
**OroFlow-3km** is a lightweight (**73.3M**), **pure-PyTorch**, Apache-2.0 terrain-aware Residual Rectified Flow model — **9.2× smaller**, **~5× lower VRAM (~2 GB)**, and **33×–64× faster per tile** than 678M CorrDiff on the same A100.

## Unified 5-Model Benchmark (Unseen 2025 NOAA HRRRv4)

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
    with gr.Blocks(
        title="OroFlow 3km — Weather Downscaling",
        theme=gr.themes.Base(
            primary_hue="sky",
            neutral_hue="slate",
        ),
        css=CUSTOM_CSS,
    ) as demo:
        gr.HTML(
            """
            <div class="hero-box">
              <h1>⛈️ OroFlow 3km — Physics-Aware AI Zoom-In for Weather</h1>
              <p>
                Give it a <strong>blurry 25 km global weather forecast</strong> + a <strong>sharp 3 km mountain &amp; coastline map</strong>,
                and in ~1.5 seconds it generates <strong>sharp 3 km local temperature, wind, and storm radar</strong> plus multi-scenario uncertainty.
                (73.3M pure PyTorch · 9.2× smaller &amp; 33×–64× faster than 678M CorrDiff ·
                <a href="https://huggingface.co/Divi19/oroflow-3km" target="_blank" style="color:#38bdf8;">Model</a> ·
                <a href="https://huggingface.co/datasets/Divi19/oroflow-era5-hrrr-3km" target="_blank" style="color:#38bdf8;">Dataset</a> ·
                <a href="https://github.com/Divi19/Oro_Flow" target="_blank" style="color:#38bdf8;">GitHub</a>)
              </p>
              <div class="step-strip">
                <span class="step-pill">1. Pick a US Region &amp; Season</span>
                <span class="step-pill">2. Choose Temp, Wind, or Storm Radar</span>
                <span class="step-pill">3. Click Generate (runs live on ZeroGPU in ~1.5s)</span>
              </div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Live 3 km Weather Demo"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=300):
                        region_dd = gr.Dropdown(
                            choices=list(REGION_LABELS.keys()),
                            value="Cascades (Unseen Mountains)",
                            label="1. US Region (768 × 768 km)",
                            info="Cascades was never seen during training (zero-shot test).",
                        )
                        season_dd = gr.Dropdown(
                            choices=list(SEASON_SHARDS.keys()),
                            value="July 2025 — Summer Storms",
                            label="2. Unseen 2025 Weather",
                        )
                        var_dd = gr.Radio(
                            choices=["Temperature (°C)", "Wind Speed (mph)", "Storm Radar (dBZ)"],
                            value="Temperature (°C)",
                            label="3. What to Predict",
                        )
                        run_btn = gr.Button("▶ Generate 3 km Weather Map", variant="primary", size="lg")
                        storm_btn = gr.Button("⚡ Auto-Find & Run Strongest Storm", variant="secondary")

                        with gr.Accordion("⚙️ Advanced Settings", open=False):
                            mode_dd = gr.Dropdown(
                                choices=[
                                    "Best Calibrated (8 steps, Midpoint)",
                                    "Fastest (4 steps, Euler)",
                                    "Stage-1 Mean Only (1 step, blurry)",
                                ],
                                value="Best Calibrated (8 steps, Midpoint)",
                                label="Sampler Speed vs. Calibration",
                            )
                            m_sl = gr.Slider(2, 16, value=8, step=2, label="Ensemble Scenarios (M)")
                            time_sl = gr.Slider(0, 119, value=24, step=1, label="6-Hourly Snapshot Index")
                            seed_num = gr.Number(value=42, precision=0, label="Random Seed")

                    with gr.Column(scale=9, min_width=520):
                        metrics_md = gr.HTML(
                            "<div class='kpi-card'>"
                            "👈 <strong>Ready to run live on ZeroGPU!</strong> Pick any region/weather type on the left and click "
                            "<strong>▶ Generate 3 km Weather Map</strong> (or click one of the 1-click presets below)."
                            "</div>"
                        )
                        hdr_main = gr.Markdown(
                            "### Blurry 25 km Input → OroFlow-3km Output → Real 3 km NOAA Truth",
                            visible=False,
                            elem_classes=["section-hdr"],
                        )
                        img_main = gr.Image(
                            show_label=False,
                            container=False,
                            type="pil",
                            visible=False,
                        )
                        hdr_ens = gr.Markdown(
                            "### How It Works: 3 km Terrain Map + Realistic Scenarios + Forecast Uncertainty",
                            visible=False,
                            elem_classes=["section-hdr"],
                        )
                        img_ens = gr.Image(
                            show_label=False,
                            container=False,
                            type="pil",
                            visible=False,
                        )

                gr.Markdown("### ✨ One-Click Unseen 2025 Examples *(click any row to run live)*")
                gr.Examples(
                    examples=[
                        [
                            "Cascades (Unseen Mountains)",
                            "July 2025 — Summer Storms",
                            "Temperature (°C)",
                            "Best Calibrated (8 steps, Midpoint)",
                            8,
                            24,
                            42,
                        ],
                        [
                            "Rockies (Alpine Mountains)",
                            "Jan 2025 — Winter Fronts",
                            "Temperature (°C)",
                            "Best Calibrated (8 steps, Midpoint)",
                            8,
                            16,
                            42,
                        ],
                        [
                            "Midwest (Storm Plains)",
                            "July 2025 — Summer Storms",
                            "Storm Radar (dBZ)",
                            "Fastest (4 steps, Euler)",
                            8,
                            45,
                            7,
                        ],
                        [
                            "Gulf Coast (Coastline)",
                            "Apr 2025 — Spring Storms",
                            "Wind Speed (mph)",
                            "Best Calibrated (8 steps, Midpoint)",
                            8,
                            36,
                            42,
                        ],
                    ],
                    inputs=[region_dd, season_dd, var_dd, mode_dd, m_sl, time_sl, seed_num],
                    outputs=[hdr_main, img_main, hdr_ens, img_ens, metrics_md],
                    fn=run_downscaling,
                    cache_examples=False,
                )

                run_btn.click(
                    fn=run_downscaling,
                    inputs=[region_dd, season_dd, var_dd, mode_dd, m_sl, time_sl, seed_num],
                    outputs=[hdr_main, img_main, hdr_ens, img_ens, metrics_md],
                )
                storm_btn.click(
                    fn=_jump_and_run_storm,
                    inputs=[region_dd, season_dd, mode_dd, m_sl, seed_num],
                    outputs=[time_sl, var_dd, hdr_main, img_main, hdr_ens, img_ens, metrics_md],
                )

            with gr.Tab("Benchmarks & Architecture"):
                gr.Markdown(BENCHMARK_MD)
    return demo


if __name__ == "__main__":
    try:
        _load_assets()
    except Exception as exc:
        print(f"Startup asset pre-warm skipped: {exc}", flush=True)
    build_demo().launch()
