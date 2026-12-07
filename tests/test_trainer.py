"""Fast CPU unit tests for OroFlow Stage-1 & Stage-2 training loops and checkpoints."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import DataLoader, Dataset

from oroflow.models.stage1 import Stage1CNextUNet
from oroflow.models.stage2 import Stage2EDM2RFUNet
from oroflow.training.trainer import (
    extract_era5_matched_targets,
    select_amp_config,
    train_stage1_steps,
    train_stage2_rf_steps,
)


class _TinyWeatherDataset(Dataset):
    def __init__(self, n: int = 4, size: int = 32) -> None:
        g = torch.Generator().manual_seed(42)
        self.era5 = torch.randn(n, 13, size, size, generator=g)
        self.static_hr = torch.randn(n, 9, size, size, generator=g)
        # Construct deterministic target strongly correlated with era5 + terrain
        self.target = torch.cat(
            [
                self.era5[:, [0, 2, 3]] + 0.25 * self.static_hr[:, :3],
                torch.relu(self.era5[:, 0:1]),
            ],
            dim=1,
        )

    def __len__(self) -> int:
        return len(self.era5)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "era5": self.era5[idx],
            "static_hr": self.static_hr[idx],
            "target": self.target[idx],
        }


def test_select_amp_config_cpu() -> None:
    dtype, scaler = select_amp_config(torch.device("cpu"))
    assert dtype is None
    assert scaler is False


def test_extract_era5_matched_targets_indices() -> None:
    era5 = torch.arange(13, dtype=torch.float32).view(1, 13, 1, 1)
    matched = extract_era5_matched_targets(era5)
    assert matched.shape == (1, 3, 1, 1)
    assert matched[0, :, 0, 0].tolist() == [0.0, 2.0, 3.0]


def test_stage1_and_stage2_smoke_and_checkpoint(tmp_path) -> None:
    ds = _TinyWeatherDataset(n=4, size=32)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    s1 = Stage1CNextUNet(base_channels=8, channel_mults=(1, 2), blocks_per_stage=1)
    h1 = train_stage1_steps(s1, loader, num_steps=4, lr=1e-2, device=torch.device("cpu"), log_every=0)
    assert len(h1) == 4
    assert h1[-1]["loss"] < h1[0]["loss"]

    s2 = Stage2EDM2RFUNet(channels=(8, 16), blocks_per_stage=1, time_dim=32, attn_heads=2)
    h2, ema = train_stage2_rf_steps(
        s1, s2, loader, num_steps=3, lr=1e-3, device=torch.device("cpu"), log_every=0
    )
    assert len(h2) == 3
    assert all(torch.isfinite(torch.tensor(m["loss"])) for m in h2)

    # Verify PyTorchModelHubMixin save_pretrained / from_pretrained round-trip
    s1_dir = tmp_path / "s1_ckpt"
    s2_dir = tmp_path / "s2_ckpt"
    s1.save_pretrained(s1_dir)
    s2.save_pretrained(s2_dir)
    assert (s1_dir / "config.json").exists()
    assert (s1_dir / "model.safetensors").exists()
    assert (s2_dir / "config.json").exists()
    assert (s2_dir / "model.safetensors").exists()

    s1_reloaded = Stage1CNextUNet.from_pretrained(s1_dir).eval()
    s1.eval()
    with torch.no_grad():
        x_e, x_s = ds.era5[:1], ds.static_hr[:1]
        assert torch.allclose(s1(x_e, x_s), s1_reloaded(x_e, x_s), atol=1e-6)
