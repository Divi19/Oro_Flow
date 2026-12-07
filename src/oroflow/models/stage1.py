"""Stage-1 Deterministic Mean Predictor: Terrain-Conditioned CNextU-Net (~25-30M params)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin

from oroflow.models.layers import SpatialFiLM


class ConvNeXtBlock(nn.Module):
    """Reflect-padded 7x7 depthwise ConvNeXt block for regional meteorological grids."""

    def __init__(self, dim: int, expansion: int = 3) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size=7, padding=3, groups=dim, padding_mode="reflect"
        )
        self.norm = nn.GroupNorm(min(32, dim), dim)
        self.pw1 = nn.Conv2d(dim, dim * expansion, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * expansion, dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pw2(self.act(self.pw1(h)))
        return x + self.gamma * h


class Stage1CNextUNet(nn.Module, PyTorchModelHubMixin):
    """Terrain-conditioned ConvNeXt-UNet predicting the conditional mean 3 km weather.

    Inherits from PyTorchModelHubMixin so save_pretrained() writes config.json +
    model.safetensors and Hugging Face Hub tracks official model downloads.
    """

    def __init__(
        self,
        era5_channels: int = 13,
        static_channels: int = 9,
        out_channels: int = 4,
        base_channels: int = 64,
        channel_mults: tuple[int, ...] = (1, 2, 4, 8),
        blocks_per_stage: int = 2,
        use_era5_skip: bool = True,
    ) -> None:
        super().__init__()
        self.era5_channels = era5_channels
        self.static_channels = static_channels
        self.out_channels = out_channels
        self.use_era5_skip = use_era5_skip

        dims = [base_channels * m for m in channel_mults]
        self.stem = nn.Conv2d(
            era5_channels + static_channels,
            dims[0],
            kernel_size=3,
            padding=1,
            padding_mode="reflect",
        )

        # Encoder
        self.enc_blocks = nn.ModuleList()
        self.enc_films = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i, d in enumerate(dims):
            self.enc_blocks.append(
                nn.Sequential(*[ConvNeXtBlock(d) for _ in range(blocks_per_stage)])
            )
            self.enc_films.append(SpatialFiLM(static_channels, d))
            if i < len(dims) - 1:
                self.downs.append(
                    nn.Conv2d(
                        d, dims[i + 1], kernel_size=3, stride=2, padding=1, padding_mode="reflect"
                    )
                )

        # Bottleneck
        self.mid = nn.Sequential(
            ConvNeXtBlock(dims[-1]),
            ConvNeXtBlock(dims[-1]),
        )

        # Decoder (bilinear upsampling + 3x3 conv -> zero checkerboard artifacts)
        self.up_projs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        self.dec_films = nn.ModuleList()
        for i in reversed(range(len(dims) - 1)):
            self.up_projs.append(
                nn.Conv2d(
                    dims[i + 1] + dims[i],
                    dims[i],
                    kernel_size=3,
                    padding=1,
                    padding_mode="reflect",
                )
            )
            self.dec_blocks.append(
                nn.Sequential(*[ConvNeXtBlock(dims[i]) for _ in range(blocks_per_stage)])
            )
            self.dec_films.append(SpatialFiLM(static_channels, dims[i]))

        self.head_norm = nn.GroupNorm(min(32, dims[0]), dims[0])
        self.head_out = nn.Conv2d(dims[0], out_channels, kernel_size=3, padding=1, padding_mode="reflect")
        if self.use_era5_skip:
            # Start near the coarse ERA5 baseline so every gradient step learns 3 km terrain/mesoscale corrections
            nn.init.zeros_(self.head_out.weight)
            nn.init.zeros_(self.head_out.bias)

    def forward(self, era5: torch.Tensor, static_hr: torch.Tensor) -> torch.Tensor:
        x = torch.cat([era5, static_hr], dim=1)
        h = self.stem(x)

        skips: list[torch.Tensor] = []
        for i, (blk, film) in enumerate(zip(self.enc_blocks, self.enc_films)):
            h = film(blk(h), static_hr)
            if i < len(self.downs):
                skips.append(h)
                h = self.downs[i](h)

        h = self.mid(h)

        for proj, blk, film in zip(self.up_projs, self.dec_blocks, self.dec_films):
            skip = skips.pop()
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = proj(torch.cat([h, skip], dim=1))
            h = film(blk(h), static_hr)

        # Force FP32 on final output projection for numerical stability
        h_fp32 = F.gelu(self.head_norm(h)).to(torch.float32)
        out = F.conv2d(
            F.pad(h_fp32, (1, 1, 1, 1), mode="reflect"),
            self.head_out.weight.to(torch.float32),
            self.head_out.bias.to(torch.float32),
        )
        if self.use_era5_skip and self.out_channels >= 3 and self.era5_channels >= 4:
            # Add normalized coarse ERA5 [t2m, u10, v10] directly to predicted corrections
            era5_base = era5[:, [0, 2, 3]].to(torch.float32)
            out = torch.cat([out[:, :3] + era5_base, out[:, 3:]], dim=1)
        return out
