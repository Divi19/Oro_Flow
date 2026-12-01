"""FP32-safe physical, spectral, Rectified Flow, and CorrDiff-EDM losses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from oroflow.models.sampler import edm_precond_forward


def rfft_log_amplitude_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """2D rFFT log-amplitude loss in FP32 to preserve mesoscale spectral sharpness."""
    p = pred.to(torch.float32)
    y = target.to(torch.float32)
    p_fft = torch.fft.rfft2(p, norm="ortho")
    y_fft = torch.fft.rfft2(y, norm="ortho")
    p_mag = torch.log1p(torch.abs(p_fft))
    y_mag = torch.log1p(torch.abs(y_fft))
    return F.l1_loss(p_mag, y_mag)


def stage1_loss(
    mu_hat: torch.Tensor,
    target: torch.Tensor,
    era5_matched: torch.Tensor | None = None,
    lambda_fft: float = 0.05,
    lambda_cons: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Stage-1 deterministic mean loss: Huber + 2D rFFT + coarse-grid conservation."""
    p = mu_hat.to(torch.float32)
    y = target.to(torch.float32)

    l_huber = F.huber_loss(p, y, delta=1.0)
    l_fft = rfft_log_amplitude_loss(p, y)
    l_cons = torch.tensor(0.0, device=p.device, dtype=torch.float32)
    if era5_matched is not None and lambda_cons > 0.0:
        # Compare 8x8 spatial averages of T2m/U10/V10 (first 3 channels) against coarse ERA5
        p_lr = F.avg_pool2d(p[:, :3], kernel_size=8, stride=8)
        e_lr = F.avg_pool2d(era5_matched[:, :3].to(torch.float32), kernel_size=8, stride=8)
        l_cons = F.l1_loss(p_lr, e_lr)

    total = l_huber + lambda_fft * l_fft + lambda_cons * l_cons
    return total, {
        "loss": float(total.detach()),
        "huber": float(l_huber.detach()),
        "fft": float(l_fft.detach()),
        "cons": float(l_cons.detach()),
    }


def stage2_rectified_flow_loss(
    model: nn.Module,
    r_1: torch.Tensor,
    mu_hat: torch.Tensor,
    era5: torch.Tensor,
    static_hr: torch.Tensor,
    logit_mean: float = 0.25,
    logit_std: float = 1.0,
    tail_alpha: float = 0.75,
    lambda_spec: float = 0.05,
    mu_dropout_prob: float = 0.10,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Residual Rectified Flow loss with EDM2 adaptive weighting and extreme-tail boost.

    Runs schedule, target velocity, uncertainty weighting, and spectral terms in FP32
    to guarantee zero bf16 NaNs.
    """
    b = r_1.shape[0]
    device = r_1.device
    r1 = r_1.to(torch.float32)

    # Shifted Logit-Normal timestep sampling clamped safely away from 0 and 1
    z = torch.randn(b, device=device, dtype=torch.float32) * logit_std + logit_mean
    t = torch.sigmoid(z).clamp(1e-4, 1.0 - 1e-4)
    t_4d = t.reshape(b, 1, 1, 1)

    eps = torch.randn_like(r1)
    r_t = (1.0 - t_4d) * eps + t_4d * r1
    target_v = r1 - eps

    # Light Stage-1 conditioning dropout prevents overfitting to Stage-1 errors
    if mu_dropout_prob > 0.0 and model.training:
        keep = (torch.rand(b, 1, 1, 1, device=device) >= mu_dropout_prob).to(mu_hat.dtype)
        mu_in = mu_hat * keep
    else:
        mu_in = mu_hat

    pred_v, logvar = model(r_t, t, mu_in, era5, static_hr, return_logvar=True)
    pred_v = pred_v.to(torch.float32)
    logvar = logvar.to(torch.float32).clamp(-6.0, 6.0)

    # Mild 95th-percentile extreme-storm pixel weight (keeps SSR ~ 1.0)
    sq_err = (pred_v - target_v) ** 2
    if tail_alpha > 0.0:
        q95 = torch.quantile(r1.abs().reshape(b, -1), 0.95, dim=-1).reshape(b, 1, 1, 1)
        w_tail = 1.0 + tail_alpha * (r1.abs() > q95).to(torch.float32)
        per_sample_mse = (sq_err * w_tail).mean(dim=(1, 2, 3))
    else:
        per_sample_mse = sq_err.mean(dim=(1, 2, 3))

    # EDM2 adaptive uncertainty weighting: 0.5 * exp(-u(t)) * mse + u(t)
    l_fm = (0.5 * torch.exp(-logvar) * per_sample_mse + logvar).mean()

    # Implied clean residual spectral loss weighted by t^2 (strongest near t -> 1)
    r1_hat = r_t + (1.0 - t_4d) * pred_v
    l_spec = ((t**2).mean()) * rfft_log_amplitude_loss(r1_hat, r1)

    total = l_fm + lambda_spec * l_spec
    vel_ratio = float(
        (pred_v.detach().norm() / target_v.detach().norm().clamp(min=1e-6)).item()
    )
    return total, {
        "loss": float(total.detach()),
        "fm": float(l_fm.detach()),
        "spec": float(l_spec.detach()),
        "vel_ratio": vel_ratio,
    }


def stage2_edm_loss(
    model: nn.Module,
    r_1: torch.Tensor,
    mu_hat: torch.Tensor,
    era5: torch.Tensor,
    static_hr: torch.Tensor,
    p_mean: float = -1.2,
    p_std: float = 1.2,
    sigma_data: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Canonical CorrDiff / Karras EDM loss for the fair Phase-5 Diffusion baseline."""
    b = r_1.shape[0]
    device = r_1.device
    y = r_1.to(torch.float32)

    rnd_normal = torch.randn(b, device=device, dtype=torch.float32)
    sigma = (rnd_normal * p_std + p_mean).exp()
    weight = (sigma**2 + sigma_data**2) / ((sigma * sigma_data) ** 2)

    noise = torch.randn_like(y) * sigma.reshape(b, 1, 1, 1)
    d_yn = edm_precond_forward(model, y + noise, sigma, mu_hat, era5, static_hr, sigma_data)
    per_sample_mse = ((d_yn - y) ** 2).mean(dim=(1, 2, 3))
    loss = (weight * per_sample_mse).mean()
    return loss, {
        "loss": float(loss.detach()),
        "mse": float(per_sample_mse.mean().detach()),
    }
