"""Skew-safe variable normalization and physical clamping for OroFlow."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

# Radar reflectivity (REFC) log1p scale factor in dBZ
REFC_LOG_SCALE: float = 10.0
REFC_MAX_DBZ: float = 85.0


def forward_refc_transform(refc_dbz: np.ndarray) -> np.ndarray:
    """Clamp clear-sky negative HRRR REFC (-10 dBZ) to 0 and apply log1p compression."""
    clamped = np.clip(np.asarray(refc_dbz, dtype=np.float32), 0.0, REFC_MAX_DBZ)
    return np.log1p(clamped / REFC_LOG_SCALE).astype(np.float32)


def inverse_refc_transform(refc_log: np.ndarray) -> np.ndarray:
    """Safely invert log1p transform back to physical dBZ with hard physical clamping."""
    max_log = float(np.log1p(REFC_MAX_DBZ / REFC_LOG_SCALE))
    safe = np.clip(np.asarray(refc_log, dtype=np.float32), 0.0, max_log)
    return (np.expm1(safe) * REFC_LOG_SCALE).astype(np.float32)


@dataclass
class ChannelNormalizer:
    """Per-channel z-score normalizer with optional log1p transform on skewed channels."""

    mean: np.ndarray
    std: np.ndarray
    log_channels: tuple[int, ...] = ()

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Normalize (..., C, H, W) array using training-split statistics."""
        arr = np.asarray(x, dtype=np.float32).copy()
        for ch in self.log_channels:
            arr[..., ch, :, :] = forward_refc_transform(arr[..., ch, :, :])
        shape = (1,) * (arr.ndim - 3) + (len(self.mean), 1, 1)
        mean = self.mean.reshape(shape).astype(np.float32)
        std = np.maximum(self.std.reshape(shape).astype(np.float32), 1e-6)
        return (arr - mean) / std

    def inverse_transform(self, x_norm: np.ndarray) -> np.ndarray:
        """Invert normalization back to physical units with hard clamping on log channels."""
        arr = np.asarray(x_norm, dtype=np.float32)
        shape = (1,) * (arr.ndim - 3) + (len(self.mean), 1, 1)
        mean = self.mean.reshape(shape).astype(np.float32)
        std = np.maximum(self.std.reshape(shape).astype(np.float32), 1e-6)
        out = arr * std + mean
        for ch in self.log_channels:
            out[..., ch, :, :] = inverse_refc_transform(out[..., ch, :, :])
        return out.astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "mean": self.mean.astype(float).tolist(),
            "std": self.std.astype(float).tolist(),
            "log_channels": list(self.log_channels),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ChannelNormalizer":
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float32),
            std=np.asarray(data["std"], dtype=np.float32),
            log_channels=tuple(int(i) for i in data.get("log_channels", ())),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ChannelNormalizer":
        return cls.from_dict(json.loads(Path(path).read_text()))
