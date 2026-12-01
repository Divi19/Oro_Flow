"""Stage-2 Generative Residual Backbone: EDM2-RF-UNet (~70-75M params, Apache-2.0).

Supports BOTH Rectified Flow velocity prediction (OroFlow) and Karras/CorrDiff
EDM preconditioned denoising (Phase 5 fair competitor) on the exact same backbone.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin

from oroflow.models.layers import (
    FourierTimestepEmbedding,
    MPConv2d,
    SpatialFiLM,
    mp_cat,
    mp_silu,
    mp_sum,
)


class MPResBlock(nn.Module):
    """Magnitude-preserving residual block with timestep AdaGN modulation."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = MPConv2d(in_ch, out_ch, kernel_size=3)
        self.conv2 = MPConv2d(out_ch, out_ch, kernel_size=3)
        self.skip = MPConv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
        self.time_proj = nn.Linear(time_dim, out_ch)
        nn.init.zeros_(self.time_proj.weight)
        nn.init.zeros_(self.time_proj.bias)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        res = self.skip(x)
        h = self.conv1(mp_silu(x))
        scale = 1.0 + self.time_proj(t_emb.to(h.dtype))[:, :, None, None]
        h = mp_silu(h * scale)
        h = self.conv2(self.drop(h))
        return mp_sum(res, h, t=0.3)


class BottleneckSelfAttention(nn.Module):
    """SDPA FlashAttention at the 32x32 bottleneck for mesoscale front coherence."""

    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = MPConv2d(dim, dim * 3, kernel_size=1)
        self.proj = MPConv2d(dim, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(x).reshape(b, 3, self.num_heads, c // self.num_heads, h * w)
        q, k, v = qkv.unbind(dim=1)
        # (B, heads, HW, head_dim)
        q, k, v = q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1)
        # Cosine-normalized Q/K prevents attention logit explosion in bf16
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.transpose(-2, -1).reshape(b, c, h, w)
        return mp_sum(x, self.proj(out), t=0.3)


class Stage2EDM2RFUNet(nn.Module, PyTorchModelHubMixin):
    """Magnitude-preserving 4-stage UNet for residual Rectified Flow & EDM baselines.

    Input channels: [r_t (4), mu_hat (4), era5 (13), static_hr (9)] = 30 channels.
    Also includes a lightweight learned uncertainty head u(t) for EDM2 adaptive
    loss weighting across timesteps.
    """

    def __init__(
        self,
        target_channels: int = 4,
        era5_channels: int = 13,
        static_channels: int = 9,
        channels: tuple[int, ...] = (128, 256, 384, 512),
        blocks_per_stage: int = 2,
        time_dim: int = 256,
        attn_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.target_channels = target_channels
        self.era5_channels = era5_channels
        self.static_channels = static_channels
        in_ch = target_channels * 2 + era5_channels + static_channels

        self.time_emb = FourierTimestepEmbedding(time_dim)
        self.logvar_head = nn.Linear(time_dim, 1)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.zeros_(self.logvar_head.bias)

        self.stem = MPConv2d(in_ch, channels[0], kernel_size=3)

        # Encoder
        self.enc_stages = nn.ModuleList()
        self.enc_films = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i, ch in enumerate(channels):
            blks = nn.ModuleList([MPResBlock(ch, ch, time_dim, dropout) for _ in range(blocks_per_stage)])
            self.enc_stages.append(blks)
            self.enc_films.append(SpatialFiLM(static_channels, ch))
            if i < len(channels) - 1:
                self.downs.append(MPConv2d(ch, channels[i + 1], kernel_size=3, stride=2))

        # Bottleneck (32x32 for 256x256 input) with SDPA self-attention
        mid_ch = channels[-1]
        self.mid_block1 = MPResBlock(mid_ch, mid_ch, time_dim, dropout)
        self.mid_attn = BottleneckSelfAttention(mid_ch, num_heads=attn_heads)
        self.mid_block2 = MPResBlock(mid_ch, mid_ch, time_dim, dropout)

        # Decoder
        self.dec_stages = nn.ModuleList()
        self.dec_films = nn.ModuleList()
        for i in reversed(range(len(channels) - 1)):
            in_dec = channels[i + 1] + channels[i]
            out_dec = channels[i]
            blks = nn.ModuleList(
                [MPResBlock(in_dec if j == 0 else out_dec, out_dec, time_dim, dropout) for j in range(blocks_per_stage)]
            )
            self.dec_stages.append(blks)
            self.dec_films.append(SpatialFiLM(static_channels, out_dec))

        self.out_conv = MPConv2d(channels[0], target_channels, kernel_size=3)
        self.out_gain = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        r_t: torch.Tensor,
        t: torch.Tensor,
        mu_hat: torch.Tensor,
        era5: torch.Tensor,
        static_hr: torch.Tensor,
        return_logvar: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        t_emb = self.time_emb(t)  # FP32
        x = torch.cat([r_t, mu_hat, era5, static_hr], dim=1)
        h = self.stem(x)

        skips: list[torch.Tensor] = []
        for i, (blks, film) in enumerate(zip(self.enc_stages, self.enc_films)):
            for blk in blks:
                h = blk(h, t_emb)
            h = film(h, static_hr)
            if i < len(self.downs):
                skips.append(h)
                h = self.downs[i](h)

        h = self.mid_block1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, t_emb)

        for blks, film in zip(self.dec_stages, self.dec_films):
            skip = skips.pop()
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = mp_cat(h, skip, dim=1, t=0.5)
            for blk in blks:
                h = blk(h, t_emb)
            h = film(h, static_hr)

        # Final projection strictly in FP32 to prevent bf16 NaN drift
        out = self.out_conv(mp_silu(h).to(torch.float32), gain=1.0) * (1.0 + self.out_gain.to(torch.float32))
        if return_logvar:
            logvar = self.logvar_head(t_emb).squeeze(-1)  # (B,) FP32
            return out, logvar
        return out
