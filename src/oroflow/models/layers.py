"""Clean Apache-2.0 building blocks for OroFlow.

Implements magnitude-preserving convolutions/activations (from Karras et al.,
arXiv:2312.02696), multi-scale Spatial FiLM terrain conditioning, Fourier
timestep embeddings, and Post-Hoc EMA weight tracking.
"""

from __future__ import annotations

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_weights(w: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Force unit L2 norm per output channel (prevents activation drift on extremes)."""
    dims = tuple(range(1, w.ndim))
    norm = torch.linalg.vector_norm(w, dim=dims, keepdim=True, dtype=torch.float32)
    scale = (norm.numel() / max(w.numel(), 1)) ** 0.5
    return w * (1.0 / (norm.to(w.dtype) + eps)) * (1.0 / max(scale, 1e-6))


def mp_silu(x: torch.Tensor) -> torch.Tensor:
    """Magnitude-preserving SiLU (rescaled by 1 / 0.596 to preserve unit variance)."""
    return F.silu(x) * (1.0 / 0.596)


def mp_sum(a: torch.Tensor, b: torch.Tensor, t: float = 0.5) -> torch.Tensor:
    """Variance-preserving linear combination of two feature maps."""
    denom = math.sqrt((1.0 - t) ** 2 + t**2)
    return a.lerp(b, t) / denom


def mp_cat(a: torch.Tensor, b: torch.Tensor, dim: int = 1, t: float = 0.5) -> torch.Tensor:
    """Variance-preserving channel concatenation."""
    na = a.shape[dim]
    nb = b.shape[dim]
    c = math.sqrt((na + nb) / ((1.0 - t) ** 2 + t**2))
    wa = c / math.sqrt(na) * (1.0 - t)
    wb = c / math.sqrt(nb) * t
    return torch.cat([a * wa, b * wb], dim=dim)


class MPConv2d(nn.Module):
    """Magnitude-preserving 2D convolution with reflect padding for regional weather tiles."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.padding = kernel_size // 2
        self.groups = groups
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels // groups, kernel_size, kernel_size)
        )
        nn.init.kaiming_normal_(self.weight, nonlinearity="linear")

    def forward(self, x: torch.Tensor, gain: float = 1.0) -> torch.Tensor:
        w = self.weight.to(torch.float32)
        if self.training:
            with torch.no_grad():
                self.weight.copy_(normalize_weights(w).to(self.weight.dtype))
        w = normalize_weights(w) * (gain / math.sqrt(w[0].numel()))
        w = w.to(x.dtype)
        if self.padding > 0:
            x = F.pad(x, (self.padding, self.padding, self.padding, self.padding), mode="reflect")
        return F.conv2d(x, w, stride=self.stride, groups=self.groups)


class SpatialFiLM(nn.Module):
    """Multi-scale Spatial FiLM conditioning from 3 km terrain + solar features.

    Downsamples high-res static terrain to match the current UNet stage resolution
    and modulates feature maps via (1 + gamma) * h + beta so sharp ridges and
    coastlines are never washed out at deeper scales.
    """

    def __init__(self, cond_channels: int, feat_channels: int) -> None:
        super().__init__()
        hidden = max(32, feat_channels // 4)
        self.net = nn.Sequential(
            nn.Conv2d(cond_channels, hidden, kernel_size=3, padding=1, padding_mode="reflect"),
            nn.SiLU(),
            nn.Conv2d(hidden, feat_channels * 2, kernel_size=1),
        )
        # Initialize near identity: gamma=0, beta=0
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, h: torch.Tensor, static_hr: torch.Tensor) -> torch.Tensor:
        if static_hr.shape[-2:] != h.shape[-2:]:
            cond = F.interpolate(static_hr, size=h.shape[-2:], mode="area")
        else:
            cond = static_hr
        gamma, beta = self.net(cond).chunk(2, dim=1)
        return h * (1.0 + gamma) + beta


class FourierTimestepEmbedding(nn.Module):
    """FP32 sinusoidal/Fourier embedding for continuous Flow Matching / EDM timesteps."""

    def __init__(self, dim: int, max_period: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # Always compute frequencies in FP32 to prevent bf16 precision loss
        t_fp32 = t.to(torch.float32)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t_fp32[:, None] * freqs[None, :] * (2.0 * math.pi)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class PostHocEMA:
    """Dual-track power-function EMA (Karras et al. EDM2) stored in FP32.

    Maintains two EMA profiles (sigma_rel=0.05 and 0.10) during training so the
    optimal effective EMA horizon can be selected after training at zero extra CU cost.
    """

    def __init__(
        self,
        model: nn.Module,
        sigma_rels: tuple[float, ...] = (0.05, 0.10),
    ) -> None:
        self.sigma_rels = sigma_rels
        self.gammas = tuple(self._sigma_rel_to_gamma(s) for s in sigma_rels)
        self.tracks = [
            {k: v.detach().to(torch.float32).clone() for k, v in model.state_dict().items()}
            for _ in sigma_rels
        ]

    @staticmethod
    def _sigma_rel_to_gamma(sigma_rel: float) -> float:
        # Exact inversion of Karras et al. power-function EMA relative std
        t = sigma_rel ** -2
        return float(max((t - 1.0) / 2.0, 1.0))

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        step_f = float(max(step, 1))
        src = model.state_dict()
        for track, gamma in zip(self.tracks, self.gammas):
            beta = (1.0 - 1.0 / step_f) ** (gamma + 1.0)
            for k, v in src.items():
                if v.is_floating_point():
                    track[k].lerp_(v.detach().to(torch.float32), 1.0 - beta)
                else:
                    track[k].copy_(v.detach())

    def apply_to(self, model: nn.Module, track_index: int = 0) -> nn.Module:
        """Return a deep copy of model loaded with the selected EMA track."""
        out = copy.deepcopy(model)
        state = {
            k: v.to(dtype=orig.dtype, device=orig.device)
            for (k, orig), v in zip(out.state_dict().items(), self.tracks[track_index].values())
        }
        out.load_state_dict(state, strict=True)
        return out

    def state_dict(self) -> dict:
        return {"sigma_rels": self.sigma_rels, "tracks": self.tracks}

    def load_state_dict(self, state: dict) -> None:
        self.sigma_rels = tuple(state["sigma_rels"])
        self.gammas = tuple(self._sigma_rel_to_gamma(s) for s in self.sigma_rels)
        self.tracks = state["tracks"]
