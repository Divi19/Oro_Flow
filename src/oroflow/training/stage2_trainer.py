"""Residual-normalized Stage-2 Rectified Flow & CorrDiff-EDM training helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from oroflow.models.layers import PostHocEMA
from oroflow.models.stage1 import Stage1CNextUNet
from oroflow.models.stage2 import Stage2EDM2RFUNet
from oroflow.training.losses import stage2_edm_loss, stage2_rectified_flow_loss
from oroflow.training.trainer import select_amp_config


@dataclass(frozen=True)
class ResidualNormalizer:
    """Scales Stage-1 residuals r = target - mu_hat to unit variance for Flow/EDM."""

    mean: tuple[float, ...]
    std: tuple[float, ...]

    @classmethod
    def from_json(cls, path: str | Path) -> "ResidualNormalizer":
        d = json.loads(Path(path).read_text())
        return cls(mean=tuple(d["mean"]), std=tuple(d["std"]))

    def to_tensors(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        mean_t = torch.tensor(self.mean, device=device, dtype=torch.float32).view(1, -1, 1, 1)
        std_t = torch.tensor(self.std, device=device, dtype=torch.float32).clamp(min=1e-4).view(1, -1, 1, 1)
        return mean_t, std_t

    def normalize(self, r: torch.Tensor) -> torch.Tensor:
        mean_t, std_t = self.to_tensors(r.device)
        return (r.to(torch.float32) - mean_t) / std_t

    def denormalize(self, r_norm: torch.Tensor) -> torch.Tensor:
        mean_t, std_t = self.to_tensors(r_norm.device)
        return r_norm.to(torch.float32) * std_t + mean_t


def train_stage2_steps(
    stage1: Stage1CNextUNet,
    stage2: Stage2EDM2RFUNet,
    loader: DataLoader,
    res_norm: ResidualNormalizer,
    num_steps: int,
    objective: str = "rectified_flow",
    lr: float = 2e-4,
    grad_accum: int = 1,
    grad_clip: float = 1.0,
    device: torch.device | None = None,
    ema_betas: tuple[float, ...] = (0.995, 0.999),
    log_every: int = 50,
) -> tuple[list[dict[str, float]], PostHocEMA]:
    """Train Stage2EDM2RFUNet under either 'rectified_flow' (Phase 4) or 'edm' (Phase 5)."""
    if objective not in ("rectified_flow", "edm"):
        raise ValueError(f"Unsupported objective: {objective}")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1.to(device).eval()
    for p in stage1.parameters():
        p.requires_grad_(False)
    stage2.to(device).train()

    amp_dtype, use_scaler = select_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    opt = torch.optim.AdamW(stage2.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(num_steps, 1), eta_min=lr * 0.05)
    ema = PostHocEMA(stage2, betas=ema_betas)

    history: list[dict[str, float]] = []
    data_iter = iter(loader)

    for step in range(1, num_steps + 1):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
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

            r_unit = res_norm.normalize(target.to(torch.float32) - mu_hat)

            with ctx:
                if objective == "rectified_flow":
                    loss, m = stage2_rectified_flow_loss(stage2, r_unit, mu_hat, era5, static_hr)
                else:
                    loss, m = stage2_edm_loss(stage2, r_unit, mu_hat, era5, static_hr)
                loss_scaled = loss / grad_accum

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite Stage-2 ({objective}) loss at step {step}: {m}")

            scaler.scale(loss_scaled).backward()
            step_loss += float(loss.detach()) / grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(stage2.parameters(), grad_clip)
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema.update(stage2)

        rec = {"step": float(step), "loss": step_loss}
        history.append(rec)
        if log_every > 0 and (step == 1 or step % log_every == 0 or step == num_steps):
            print(f"[Stage2-{objective}] step {step:4d}/{num_steps} | loss={step_loss:.4f}", flush=True)
    return history, ema
