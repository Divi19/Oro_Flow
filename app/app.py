"""Interactive ZeroGPU Gradio Space for OroFlow (25 km -> 3 km Weather Downscaling)."""

from __future__ import annotations

from datetime import datetime, timezone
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
import torch
from huggingface_hub import hf_hub_download

from oroflow.data.features import compute_solar_features
from oroflow.data.normalization import ChannelNormalizer
from oroflow.models.sampler import sample_rectified_flow
from oroflow.models.stage1 import Stage1CNextUNet
from oroflow.models.stage2 import Stage2EDM2RFUNet
from oroflow.training.stage2_trainer import ResidualNormalizer

try:
    import spaces  # Hugging Face ZeroGPU decorator
    gpu_decorator = spaces.GPU(duration=60)
except Exception:
    def gpu_decorator(fn):  # type: ignore[misc]
        return fn


STAGE1_REPO = os.environ.get("OROFLOW_STAGE1_REPO", "Divi19/oroflow-stage1-cnext")
STAGE2_REPO = os.environ.get("OROFLOW_STAGE2_REPO", "Divi19/oroflow-stage2-rf")
DATASET_REPO = os.environ.get("OROFLOW_DATASET_REPO", "Divi19/oroflow-era5-hrrr-3km")
HF_TOKEN = os.environ.get("HF_TOKEN") or None

REGION_LABELS = {
    "Rockies Mountains (Trained)": "rockies",
    "Gulf Coast (Trained)": "gulf_coast",
    "Midwest Storms (Trained)": "midwest",
    "Cascades Mountains (Zero-Shot Unseen!)": "cascades",
}

SEASON_SHARDS = {
    "Summer 2025 (July — Severe Storms & Heat)": "test/test_2025_07.npz",
    "Winter 2025 (January — Mountain Cold Fronts)": "test/test_2025_01.npz",
}

TERRAIN_SCALE = np.array([2000.0, 1000.0, 100.0, 100.0, 500.0, 1.0], dtype=np.float32)[:, None, None]

_CACHE: dict[str, Any] = {}


def _load_assets() -> dict[str, Any]:
    """Lazily download and cache models, normalizers, and static terrain."""
    if "loaded" in _CACHE:
        return _CACHE

    stage1 = Stage1CNextUNet.from_pretrained(STAGE1_REPO, token=HF_TOKEN).eval()
    stage2 = Stage2EDM2RFUNet.from_pretrained(STAGE2_REPO, token=HF_TOKEN).eval()
    res_p = hf_hub_download(STAGE1_REPO, "residual_stats.json", token=HF_TOKEN)
    res_norm = ResidualNormalizer.from_json(res_p)

    stats_p = hf_hub_download(DATASET_REPO, "norm_stats.json", repo_type="dataset", token=HF_TOKEN)
    stats = json.loads(Path(stats_p).read_text())
    era5_norm = ChannelNormalizer.from_dict(stats["era5"])
    target_norm = ChannelNormalizer.from_dict(stats["target"])

    terr_p = hf_hub_download(DATASET_REPO, "static_terrain.npz", repo_type="dataset", token=HF_TOKEN)
    with np.load(terr_p) as st:
        terrain = {r: st[f"{r}_terrain"].astype(np.float32) / TERRAIN_SCALE for r in REGION_LABELS.values()}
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


def _extract_variable(arr_mchw: np.ndarray, variable: str) -> tuple[np.ndarray, str, str]:
    """Convert (..., 4, H, W) physical array to requested display variable, unit, and cmap."""
    if variable == "2m Temperature (°C)":
        return arr_mchw[..., 0, :, :] - 273.15, "°C", "coolwarm"
    if variable == "10m Wind Speed (mph)":
        wspd_ms = np.hypot(arr_mchw[..., 1, :, :], arr_mchw[..., 2, :, :])
        return wspd_ms * 2.23694, "mph", "viridis"
    return np.clip(arr_mchw[..., 3, :, :], 0.0, 75.0), "dBZ", "turbo"


@gpu_decorator
def run_downscaling(
    region_label: str,
    season_label: str,
    time_idx: int,
    variable: str,
    sampler_mode: str,
    num_members: int,
    seed: int,
) -> tuple[plt.Figure, plt.Figure, str]:
    """Run OroFlow 25 km -> 3 km downscaling and render comparison + ensemble spread figures."""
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

    era5_t = torch.from_numpy(era5_n).unsqueeze(0).to(device)
    static_t = torch.from_numpy(static_hr).unsqueeze(0).to(device)

    stage1 = assets["stage1"].to(device)
    stage2 = assets["stage2"].to(device)
    res_norm: ResidualNormalizer = assets["res_norm"]

    M = int(np.clip(num_members, 2, 16))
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
    ms_per_member = elapsed_ms / (1 if sampler_mode.startswith("Stage-1") else M)

    ens_phys = assets["target_norm"].inverse_transform(ens_norm.cpu().numpy())
    era5_proxy = np.zeros_like(hrrr_raw)
    era5_proxy[0], era5_proxy[1], era5_proxy[2] = era5_raw[0], era5_raw[2], era5_raw[3]

    gt_v, unit, cmap = _extract_variable(hrrr_raw, variable)
    era5_v, _, _ = _extract_variable(era5_proxy, variable)
    ens_v, _, _ = _extract_variable(ens_phys, variable)
    mean_v = ens_v.mean(axis=0)
    spread_v = ens_v.std(axis=0)

    if variable == "Storm Radar (dBZ)":
        vmin, vmax = 0.0, 55.0
    else:
        vmin, vmax = float(np.percentile(gt_v, 2)), float(np.percentile(gt_v, 98))

    # Figure 1: 4-panel comparison
    fig1, axes1 = plt.subplots(1, 4, figsize=(16.5, 4.2), dpi=135)
    panels = [
        ("Blurry 25 km ERA5 (Input)", era5_v),
        (f"OroFlow v2 (Scenario #1)", ens_v[0]),
        (f"OroFlow v2 ({M}-Scenario Mean)", mean_v),
        ("Actual 3 km HRRR Truth", gt_v),
    ]
    for ax, (title, arr) in zip(axes1, panels):
        im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")
    fig1.suptitle(
        f"{region_label}  |  {dt.strftime('%Y-%m-%d %H:%M UTC')}  |  {variable}",
        fontsize=13,
        fontweight="bold",
    )
    cbar1 = fig1.colorbar(im, ax=axes1.ravel().tolist(), shrink=0.82, pad=0.015)
    cbar1.set_label(unit)

    # Figure 2: Ensemble diversity + uncertainty map
    fig2, axes2 = plt.subplots(1, 4, figsize=(16.5, 4.0), dpi=135)
    show_members = [0, min(1, M - 1), min(2, M - 1)]
    for col, m_idx in enumerate(show_members):
        im_m = axes2[col].imshow(ens_v[m_idx], origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        axes2[col].set_title(f"Realistic Scenario #{m_idx + 1}", fontsize=11)
        axes2[col].axis("off")
    im_sp = axes2[3].imshow(spread_v, origin="lower", cmap="magma")
    axes2[3].set_title(f"Uncertainty Spread ({M} Scenarios)", fontsize=11, fontweight="bold")
    axes2[3].axis("off")
    fig2.colorbar(im_sp, ax=axes2[3], fraction=0.046, pad=0.03, label=f"Std ({unit})")
    fig2.tight_layout()

    rmse_era5 = float(np.sqrt(np.mean((era5_v - gt_v) ** 2)))
    rmse_oro = float(np.sqrt(np.mean((mean_v - gt_v) ** 2)))
    imp_pct = (1.0 - rmse_oro / max(rmse_era5, 1e-6)) * 100.0
    hw = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    summary = (
        f"### Live Run Metrics ({hw})\n"
        f"- **Inference Speed:** `{ms_per_member:.1f} ms / scenario` (`{elapsed_ms:.0f} ms` total for `{M}` scenarios)\n"
        f"- **Blurry 25 km ERA5 Error:** `{rmse_era5:.2f} {unit}` → **OroFlow v2 Error:** **`{rmse_oro:.2f} {unit}`** "
        f"(**{imp_pct:+.1f}%** error reduction)\n"
        f"- **Average Ensemble Uncertainty Spread:** `{float(np.mean(spread_v)):.2f} {unit}`"
    )
    return fig1, fig2, summary


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="OroFlow — 25 km to 3 km Weather Downscaling", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # OroFlow: Fast 25 km → 3 km Physics-Aware Weather Downscaling
            **73.3M pure-PyTorch Rectified Flow** — 9× smaller and 33×–64× faster per tile than 678M CorrDiff,
            generating calibrated multi-scenario 3 km local weather & storm radar in **4–8 ODE steps** (~2 GB VRAM).
            Try **Cascades Mountains (Zero-Shot Unseen!)** to see generalization on a mountain range never seen during training.
            """
        )
        with gr.Row():
            with gr.Column(scale=1):
                region_dd = gr.Dropdown(
                    choices=list(REGION_LABELS.keys()),
                    value="Cascades Mountains (Zero-Shot Unseen!)",
                    label="US Region (768 km × 768 km)",
                )
                season_dd = gr.Dropdown(
                    choices=list(SEASON_SHARDS.keys()),
                    value="Summer 2025 (July — Severe Storms & Heat)",
                    label="Unseen 2025 Test Season",
                )
                time_sl = gr.Slider(0, 119, value=24, step=1, label="2025 Snapshot Index (6-hourly)")
                var_dd = gr.Dropdown(
                    choices=["2m Temperature (°C)", "10m Wind Speed (mph)", "Storm Radar (dBZ)"],
                    value="2m Temperature (°C)",
                    label="Weather Variable",
                )
                mode_dd = gr.Dropdown(
                    choices=[
                        "OroFlow RF v2 — Best Calibrated (8 steps, Midpoint)",
                        "OroFlow RF v2 — Fast (4 steps, Euler)",
                        "Stage-1 v2 Mean Only (1 step, blurry)",
                    ],
                    value="OroFlow RF v2 — Best Calibrated (8 steps, Midpoint)",
                    label="Sampler Mode",
                )
                m_sl = gr.Slider(2, 16, value=8, step=2, label="Ensemble Scenarios (M)")
                seed_num = gr.Number(value=42, precision=0, label="Random Seed")
                run_btn = gr.Button("Generate 3 km Weather Map", variant="primary")

            with gr.Column(scale=3):
                metrics_md = gr.Markdown("Click **Generate 3 km Weather Map** to run live inference on unseen 2025 weather.")
                plot_main = gr.Plot(label="25 km Input vs. OroFlow v2 vs. 3 km HRRR Ground Truth")
                plot_ens = gr.Plot(label="Ensemble Scenarios & Uncertainty Spread")

        run_btn.click(
            fn=run_downscaling,
            inputs=[region_dd, season_dd, time_sl, var_dd, mode_dd, m_sl, seed_num],
            outputs=[plot_main, plot_ens, metrics_md],
        )
    return demo


if __name__ == "__main__":
    build_demo().launch()
