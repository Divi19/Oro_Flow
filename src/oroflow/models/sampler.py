"""Fast Rectified Flow (Midpoint/Heun/Euler) & CorrDiff-EDM samplers + MultiDiffusion tiling."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


@torch.no_grad()
def sample_rectified_flow(
    model: nn.Module,
    mu_hat: torch.Tensor,
    era5: torch.Tensor,
    static_hr: torch.Tensor,
    num_steps: int = 4,
    method: str = "midpoint",
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Integrate residual Rectified Flow ODE from t=0 (noise) -> t=1 (clean residual).

    Args:
        model: Stage-2 velocity network v(r_t, t, mu_hat, era5, static_hr).
        mu_hat: (B, 4, H, W) Stage-1 conditional mean (broadcast across ensemble members).
        era5: (B, 13, H, W) coarse inputs.
        static_hr: (B, 9, H, W) terrain + solar features.
        num_steps: ODE steps (4 Midpoint = 8 NFE, 4 Heun = 7 NFE, 4 Euler = 4 NFE).
        method: 'midpoint' (recommended), 'heun', or 'euler'.
        noise: Optional initial Gaussian noise (B, 4, H, W).
    """
    b, c, h, w = mu_hat.shape
    device = mu_hat.device
    x = (
        torch.randn((b, c, h, w), device=device, dtype=torch.float32)
        if noise is None
        else noise.to(device=device, dtype=torch.float32)
    )

    ts = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=torch.float32)
    for i in range(num_steps):
        t0 = ts[i].expand(b)
        t1 = ts[i + 1].expand(b)
        dt = float(ts[i + 1] - ts[i])

        v0 = model(x, t0, mu_hat, era5, static_hr).to(torch.float32)
        if method == "euler":
            x = x + dt * v0
        elif method == "midpoint":
            t_mid = (0.5 * (ts[i] + ts[i + 1])).expand(b)
            x_mid = x + 0.5 * dt * v0
            v_mid = model(x_mid, t_mid, mu_hat, era5, static_hr).to(torch.float32)
            x = x + dt * v_mid
        elif method == "heun":
            x_pred = x + dt * v0
            if i < num_steps - 1:
                v1 = model(x_pred, t1, mu_hat, era5, static_hr).to(torch.float32)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x_pred
        else:
            raise ValueError(f"Unknown Rectified Flow sampler method: {method}")
    return x


def edm_precond_forward(
    model: nn.Module,
    x: torch.Tensor,
    sigma: torch.Tensor,
    mu_hat: torch.Tensor,
    era5: torch.Tensor,
    static_hr: torch.Tensor,
    sigma_data: float = 1.0,
) -> torch.Tensor:
    """Canonical Karras et al. / CorrDiff EDM preconditioning wrapper."""
    sig = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
    c_skip = sigma_data**2 / (sig**2 + sigma_data**2)
    c_out = sig * sigma_data / torch.sqrt(sig**2 + sigma_data**2)
    c_in = 1.0 / torch.sqrt(sig**2 + sigma_data**2)
    c_noise = 0.25 * torch.log(sigma.to(torch.float32).clamp(min=1e-6))

    f_x = model(c_in * x.to(torch.float32), c_noise, mu_hat, era5, static_hr).to(torch.float32)
    return c_skip * x.to(torch.float32) + c_out * f_x


@torch.no_grad()
def sample_edm_heun(
    model: nn.Module,
    mu_hat: torch.Tensor,
    era5: torch.Tensor,
    static_hr: torch.Tensor,
    num_steps: int = 18,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    sigma_data: float = 1.0,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Canonical CorrDiff / Karras 2nd-order Heun ODE sampler for Phase-5 EDM baseline."""
    b, c, h, w = mu_hat.shape
    device = mu_hat.device
    step_idx = torch.arange(num_steps, device=device, dtype=torch.float32)
    sigmas = (
        sigma_max ** (1.0 / rho)
        + step_idx / max(num_steps - 1, 1) * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))
    ) ** rho
    sigmas = torch.cat([sigmas, torch.zeros(1, device=device, dtype=torch.float32)])

    x = (
        torch.randn((b, c, h, w), device=device, dtype=torch.float32) * sigmas[0]
        if noise is None
        else noise.to(device=device, dtype=torch.float32) * sigmas[0]
    )

    for i in range(num_steps):
        s_cur = sigmas[i].expand(b)
        s_next = sigmas[i + 1].expand(b)
        denoised = edm_precond_forward(model, x, s_cur, mu_hat, era5, static_hr, sigma_data)
        d_cur = (x - denoised) / s_cur.reshape(-1, 1, 1, 1)
        x_next = x + (s_next - s_cur).reshape(-1, 1, 1, 1) * d_cur
        if i < num_steps - 1 and float(sigmas[i + 1]) > 0.0:
            denoised_next = edm_precond_forward(
                model, x_next, s_next, mu_hat, era5, static_hr, sigma_data
            )
            d_prime = (x_next - denoised_next) / s_next.reshape(-1, 1, 1, 1)
            x = x + (s_next - s_cur).reshape(-1, 1, 1, 1) * 0.5 * (d_cur + d_prime)
        else:
            x = x_next
    return x


def cosine_blend_window(tile_size: int = 256, device: torch.device | str = "cpu") -> torch.Tensor:
    """2D Hann/cosine blending window for seamless overlapping MultiDiffusion tiling."""
    w1d = torch.hann_window(tile_size, periodic=False, device=device, dtype=torch.float32).clamp(min=1e-3)
    return w1d[:, None] * w1d[None, :]
