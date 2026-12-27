"""Training loops, AMP helpers, and Phase 2 smoke-test runner for OroFlow."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from oroflow.data.dataset import OroFlowShardDataset
from oroflow.eval.metrics import evaluate_ensemble_tile
from oroflow.models.layers import PostHocEMA
from oroflow.models.sampler import sample_rectified_flow
from oroflow.models.stage1 import Stage1CNextUNet
from oroflow.models.stage2 import Stage2EDM2RFUNet
from oroflow.training.losses import stage1_loss, stage2_rectified_flow_loss


def select_amp_config(device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Return (autocast_dtype, use_grad_scaler) tailored to the active GPU.

    - L4 / A100 / H100 (compute capability >= 8.0): bfloat16, no GradScaler needed.
    - T4 / V100 (compute capability < 8.0): float16 + GradScaler.
    - CPU: disabled (FP32).
    """
    if device.type != "cuda":
        return None, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return torch.bfloat16, False
    return torch.float16, True


def extract_era5_matched_targets(era5: torch.Tensor) -> torch.Tensor:
    """Slice ERA5 channels [2m_temperature, 10m_u, 10m_v] matching target[:3]."""
    return era5[:, [0, 2, 3]]


def train_stage1_steps(
    model: Stage1CNextUNet,
    loader: DataLoader,
    num_steps: int,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    grad_accum: int = 1,
    grad_clip: float = 1.0,
    device: torch.device | None = None,
    log_every: int = 25,
) -> list[dict[str, float]]:
    """Train Stage1CNextUNet for `num_steps` optimizer steps with auto AMP."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).train()
    amp_dtype, use_scaler = select_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(num_steps, 1), eta_min=lr * 0.05)

    history: list[dict[str, float]] = []
    data_iter = iter(loader)
    opt.zero_grad(set_to_none=True)

    for step in range(1, num_steps + 1):
        accum_metrics: dict[str, float] = {"loss": 0.0, "huber": 0.0, "fft": 0.0, "cons": 0.0}
        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            era5 = batch["era5"].to(device, non_blocking=True)
            static_hr = batch["static_hr"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)

            ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else torch.amp.autocast("cpu", enabled=False)
            )
            with ctx:
                mu_hat = model(era5, static_hr)
                loss, m = stage1_loss(
                    mu_hat,
                    target,
                    era5_matched=extract_era5_matched_targets(era5),
                )
                loss_scaled = loss / grad_accum

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Stage-1 loss at step {step}: {m}")

            scaler.scale(loss_scaled).backward()
            for k in accum_metrics:
                accum_metrics[k] += m[k] / grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()

        accum_metrics["step"] = float(step)
        history.append(accum_metrics)
        if log_every > 0 and (step == 1 or step % log_every == 0 or step == num_steps):
            print(
                f"[Stage1] step {step:4d}/{num_steps} | loss={accum_metrics['loss']:.4f} "
                f"huber={accum_metrics['huber']:.4f} fft={accum_metrics['fft']:.4f} cons={accum_metrics['cons']:.4f}",
                flush=True,
            )
    return history


def train_stage2_rf_steps(
    stage1: Stage1CNextUNet,
    stage2: Stage2EDM2RFUNet,
    loader: DataLoader,
    num_steps: int,
    lr: float = 2e-4,
    grad_accum: int = 1,
    grad_clip: float = 1.0,
    device: torch.device | None = None,
    log_every: int = 25,
    ema_betas: tuple[float, ...] = (0.995,),
) -> tuple[list[dict[str, float]], PostHocEMA]:
    """Train Stage2EDM2RFUNet with frozen Stage-1 mean predictor for `num_steps`."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1.to(device).eval()
    for p in stage1.parameters():
        p.requires_grad_(False)
    stage2.to(device).train()

    amp_dtype, use_scaler = select_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    opt = torch.optim.AdamW(stage2.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(num_steps, 1), eta_min=lr * 0.05)
    ema = PostHocEMA(stage2, sigma_rels=(0.05, 0.10))

    history: list[dict[str, float]] = []
    data_iter = iter(loader)
    opt.zero_grad(set_to_none=True)

    for step in range(1, num_steps + 1):
        accum_metrics: dict[str, float] = {"loss": 0.0, "fm": 0.0, "spec": 0.0, "vel_ratio": 0.0}
        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            era5 = batch["era5"].to(device, non_blocking=True)
            static_hr = batch["static_hr"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)

            ctx = (
                torch.amp.autocast("cuda", dtype=amp_dtype)
                if amp_dtype is not None
                else torch.amp.autocast("cpu", enabled=False)
            )
            with torch.no_grad(), ctx:
                mu_hat = stage1(era5, static_hr).to(torch.float32)
            r_1 = target.to(torch.float32) - mu_hat

            with ctx:
                loss, m = stage2_rectified_flow_loss(
                    stage2,
                    r_1=r_1,
                    mu_hat=mu_hat,
                    era5=era5,
                    static_hr=static_hr,
                )
                loss_scaled = loss / grad_accum

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Stage-2 loss at step {step}: {m}")

            scaler.scale(loss_scaled).backward()
            for k in accum_metrics:
                accum_metrics[k] += m[k] / grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(stage2.parameters(), grad_clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        ema.update(stage2, step)

        accum_metrics["step"] = float(step)
        history.append(accum_metrics)
        if log_every > 0 and (step == 1 or step % log_every == 0 or step == num_steps):
            print(
                f"[Stage2] step {step:4d}/{num_steps} | loss={accum_metrics['loss']:.4f} "
                f"fm={accum_metrics['fm']:.4f} spec={accum_metrics['spec']:.4f} vel={accum_metrics['vel_ratio']:.3f}",
                flush=True,
            )
    return history, ema


@torch.no_grad()
def evaluate_phase2_val(
    stage1: Stage1CNextUNet,
    stage2: Stage2EDM2RFUNet,
    val_ds: OroFlowShardDataset,
    num_eval_tiles: int = 16,
    ensemble_members: int = 4,
    rf_steps: int = 4,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Compare ERA5 Bilinear vs Stage-1 vs OroFlow (Stage-1 + Stage-2 RF) on val tiles."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1.to(device).eval()
    stage2.to(device).eval()
    amp_dtype, _ = select_amp_config(device)
    ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if amp_dtype is not None
        else torch.amp.autocast("cpu", enabled=False)
    )

    indices = np.linspace(0, len(val_ds) - 1, min(num_eval_tiles, len(val_ds)), dtype=int)
    era5_rmse_t2m, s1_rmse_t2m, of_rmse_t2m = [], [], []
    era5_rmse_u10, s1_rmse_u10, of_rmse_u10 = [], [], []
    of_crps_t2m, of_ssr_t2m, of_lsd_refc, s1_lsd_refc = [], [], [], []

    for idx in indices:
        sample = val_ds[int(idx)]
        era5 = sample["era5"][None].to(device)
        static_hr = sample["static_hr"][None].to(device)
        target_n = sample["target"].numpy()
        target_phys = val_ds.target_norm.inverse_transform(target_n)

        era5_phys = val_ds.era5_norm.inverse_transform(sample["era5"].numpy())
        era5_t2m = era5_phys[0]
        era5_u10 = era5_phys[2]

        with ctx:
            mu_hat = stage1(era5, static_hr).to(torch.float32)

        mu_phys = val_ds.target_norm.inverse_transform(mu_hat[0].cpu().numpy())

        # Generate M ensemble members via 4-step Midpoint Rectified Flow
        mu_rep = mu_hat.expand(ensemble_members, -1, -1, -1)
        e_rep = era5.expand(ensemble_members, -1, -1, -1)
        s_rep = static_hr.expand(ensemble_members, -1, -1, -1)
        with ctx:
            r_ens = sample_rectified_flow(
                stage2, mu_rep, e_rep, s_rep, num_steps=rf_steps, method="midpoint"
            )
        pred_ens_n = (mu_rep + r_ens).cpu().numpy()
        pred_ens_phys = np.stack(
            [val_ds.target_norm.inverse_transform(pred_ens_n[m]) for m in range(ensemble_members)],
            axis=0,
        )

        era5_rmse_t2m.append(float(np.sqrt(np.mean((era5_t2m - target_phys[0]) ** 2))))
        era5_rmse_u10.append(float(np.sqrt(np.mean((era5_u10 - target_phys[1]) ** 2))))
        s1_rmse_t2m.append(float(np.sqrt(np.mean((mu_phys[0] - target_phys[0]) ** 2))))
        s1_rmse_u10.append(float(np.sqrt(np.mean((mu_phys[1] - target_phys[1]) ** 2))))

        m_s1 = evaluate_ensemble_tile(mu_phys[None], target_phys)
        m_of = evaluate_ensemble_tile(pred_ens_phys, target_phys)
        of_rmse_t2m.append(m_of["t2m"]["rmse"])
        of_rmse_u10.append(m_of["u10"]["rmse"])
        of_crps_t2m.append(m_of["t2m"]["crps"])
        of_ssr_t2m.append(m_of["t2m"]["ssr"])
        s1_lsd_refc.append(m_s1["refc"]["lsd"])
        of_lsd_refc.append(m_of["refc"]["lsd"])

    return {
        "num_eval_tiles": int(len(indices)),
        "ensemble_members": int(ensemble_members),
        "rf_steps": int(rf_steps),
        "era5_bilinear": {
            "t2m_rmse_K": float(np.mean(era5_rmse_t2m)),
            "u10_rmse_ms": float(np.mean(era5_rmse_u10)),
        },
        "stage1_unet": {
            "t2m_rmse_K": float(np.mean(s1_rmse_t2m)),
            "u10_rmse_ms": float(np.mean(s1_rmse_u10)),
            "refc_lsd": float(np.mean(s1_lsd_refc)),
        },
        "oroflow_rf": {
            "t2m_rmse_K": float(np.mean(of_rmse_t2m)),
            "u10_rmse_ms": float(np.mean(of_rmse_u10)),
            "t2m_crps_K": float(np.mean(of_crps_t2m)),
            "t2m_ssr": float(np.mean(of_ssr_t2m)),
            "refc_lsd": float(np.mean(of_lsd_refc)),
        },
    }
