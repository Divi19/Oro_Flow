"""Fixed, paper-comparable evaluation suite (WeatherBench-X / CorrDiff standard).

Every model on our comparison sheet (ERA5 Bilinear, Stage-1 UNet, Matched-Budget
EDM Diffusion, NVIDIA corrdiff-era5-hrrr, and OroFlow) is scored by these exact
functions on identical 2025 in-domain and unseen-Cascades test splits.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.mean(np.abs(diff)))


def fair_crps(ensemble: np.ndarray, target: np.ndarray) -> float:
    """Unbiased Fair CRPS (Ferro 2014; WeatherBench 2 / WeatherBench-X standard).

    Args:
        ensemble: (M, ...) array of M ensemble members.
        target: (...) ground-truth array.
    """
    ens = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    m = ens.shape[0]
    term1 = np.mean(np.abs(ens - y[None, ...]))
    if m < 2:
        return float(term1)

    # Efficient O(M log M) exact computation of pairwise |x_i - x_j| sum via sorting
    ens_sorted = np.sort(ens, axis=0)
    idx = np.arange(m, dtype=np.float64).reshape((m,) + (1,) * (ens.ndim - 1))
    # Sum_{i < j} (x_j - x_i) = sum_k (2k - m + 1) * x_(k)
    pair_sum = np.sum((2.0 * idx - m + 1.0) * ens_sorted, axis=0)
    term2 = np.mean(pair_sum) / (m * (m - 1))
    return float(term1 - term2)


def spread_skill_ratio(ensemble: np.ndarray, target: np.ndarray) -> float:
    """Finite-ensemble corrected Spread-Skill Ratio (target ~= 1.0)."""
    ens = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    m = ens.shape[0]
    if m < 2:
        return 0.0
    ens_mean = np.mean(ens, axis=0)
    skill = rmse(ens_mean, y)
    if skill < 1e-12:
        return 1.0
    var_grid = np.var(ens, axis=0, ddof=1)
    spread = float(np.sqrt(np.mean(var_grid)))
    return float(np.sqrt((m + 1.0) / m) * (spread / skill))


def rapsd_2d(field: np.ndarray, dx_km: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """2D Hann-windowed Radially Averaged Power Spectral Density (RAPSD).

    Returns:
        wavelengths_km: 1D array of spatial wavelengths (km)
        power: 1D radial average power spectrum
    """
    arr = np.asarray(field, dtype=np.float64)
    arr = arr - np.mean(arr)
    h, w = arr.shape
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    window = wy * wx
    fft2 = np.fft.fftshift(np.fft.fft2(arr * window))
    psd2 = (np.abs(fft2) ** 2) / (np.sum(window**2) + 1e-12)

    fy = np.fft.fftshift(np.fft.fftfreq(h, d=dx_km))
    fx = np.fft.fftshift(np.fft.fftfreq(w, d=dx_km))
    fxx, fyy = np.meshgrid(fx, fy)
    fr = np.hypot(fxx, fyy)

    max_k = min(h, w) // 2
    df = 1.0 / (min(h, w) * dx_km)
    bins = np.arange(1, max_k + 1, dtype=np.float64) * df
    idx = np.digitize(fr.ravel(), bins)

    power = np.zeros(len(bins) - 1, dtype=np.float64)
    centers = 0.5 * (bins[:-1] + bins[1:])
    psd_flat = psd2.ravel()
    for b in range(1, len(bins)):
        mask = idx == b
        if np.any(mask):
            power[b - 1] = float(np.mean(psd_flat[mask]))
    wavelengths_km = 1.0 / np.maximum(centers, 1e-12)
    return wavelengths_km, power


def log_spectral_distance(
    pred: np.ndarray,
    target: np.ndarray,
    dx_km: float = 3.0,
    max_wavelength_km: float = 50.0,
) -> float:
    """Log-Spectral Distance (dB) on mesoscale wavelengths (< 50 km); lower is sharper."""
    wl, p_pred = rapsd_2d(pred, dx_km=dx_km)
    _, p_true = rapsd_2d(target, dx_km=dx_km)
    mask = wl <= max_wavelength_km
    eps = 1e-12
    diff_db = 10.0 * np.log10(p_pred[mask] + eps) - 10.0 * np.log10(p_true[mask] + eps)
    return float(np.sqrt(np.mean(diff_db * diff_db)))


def csi(pred: np.ndarray, target: np.ndarray, threshold: float) -> float:
    """Critical Success Index (Threat Score) at a hazard threshold."""
    p = np.asarray(pred) >= threshold
    y = np.asarray(target) >= threshold
    hits = float(np.sum(p & y))
    denom = float(np.sum(p | y))
    return hits / denom if denom > 0.0 else 1.0


def fss(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float,
    window_px: int = 9,
) -> float:
    """Fractions Skill Score (Roberts & Lean 2008) over an L x L pixel neighborhood."""
    p_bin = (np.asarray(pred) >= threshold).astype(np.float64)
    y_bin = (np.asarray(target) >= threshold).astype(np.float64)
    f_frac = uniform_filter(p_bin, size=window_px, mode="nearest")
    o_frac = uniform_filter(y_bin, size=window_px, mode="nearest")
    num = float(np.sum((o_frac - f_frac) ** 2))
    den = float(np.sum(o_frac**2 + f_frac**2))
    return 1.0 - (num / den) if den > 0.0 else 1.0


def tail_quantile_bias(pred: np.ndarray, target: np.ndarray, q: float = 0.99) -> float:
    """Signed bias at upper extreme quantile Q_q(pred) - Q_q(target)."""
    return float(np.quantile(pred, q) - np.quantile(target, q))


def evaluate_ensemble_tile(
    ensemble_mchw: np.ndarray,
    target_chw: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute the full standardized metric dictionary for one (M, 4, H, W) tile.

    Channels: 0=t2m (K), 1=u10 (m/s), 2=v10 (m/s), 3=refc (dBZ).
    """
    ens = np.asarray(ensemble_mchw, dtype=np.float64)
    y = np.asarray(target_chw, dtype=np.float64)
    ens_mean = np.mean(ens, axis=0)

    # Derived 10m wind speed
    wspd_ens = np.hypot(ens[:, 1], ens[:, 2])
    wspd_y = np.hypot(y[1], y[2])

    var_pairs = [
        ("t2m", ens[:, 0], y[0]),
        ("u10", ens[:, 1], y[1]),
        ("v10", ens[:, 2], y[2]),
        ("wind_speed", wspd_ens, wspd_y),
        ("refc", ens[:, 3], y[3]),
    ]

    report: dict[str, dict[str, float]] = {}
    for name, e_v, y_v in var_pairs:
        m_v = np.mean(e_v, axis=0)
        entry: dict[str, float] = {
            "rmse_mean": rmse(m_v, y_v),
            "mae_mean": mae(m_v, y_v),
            "fair_crps": fair_crps(e_v, y_v),
            "ssr": spread_skill_ratio(e_v, y_v),
            "lsd_50km_db": float(np.mean([log_spectral_distance(e_v[k], y_v) for k in range(e_v.shape[0])])),
            "q99_bias": tail_quantile_bias(e_v, y_v, q=0.99),
        }
        if name == "refc":
            for thr in (20.0, 35.0):
                entry[f"csi_{int(thr)}dbz"] = float(np.mean([csi(e_v[k], y_v, thr) for k in range(e_v.shape[0])]))
                entry[f"fss27km_{int(thr)}dbz"] = float(np.mean([fss(e_v[k], y_v, thr, window_px=9) for k in range(e_v.shape[0])]))
        if name == "wind_speed":
            entry["csi_15ms"] = float(np.mean([csi(e_v[k], y_v, 15.0) for k in range(e_v.shape[0])]))
        report[name] = entry
    return report
