"""Strictly location-blind physical terrain and local solar geometry features."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import numpy as np
from scipy.ndimage import uniform_filter

from oroflow.config import HRRR_DX_M, HRRR_DY_M


def compute_terrain_features(
    hgt_hr: np.ndarray,
    z_era5_m: np.ndarray,
    land_mask: np.ndarray,
) -> np.ndarray:
    """Build 6 strictly location-blind 3 km static terrain channels (6, H, W).

    Channels:
        0: hgt_hr      - 3 km surface elevation (m)
        1: delta_z     - sub-grid elevation anomaly: hgt_hr - z_era5_m (m)
        2: grad_x      - zonal terrain slope d(hgt)/dx (m/km)
        3: grad_y      - meridional terrain slope d(hgt)/dy (m/km)
        4: ruggedness  - 5x5 local elevation std (m)
        5: land_mask   - binary land-sea mask in [0, 1]
    """
    hgt = np.asarray(hgt_hr, dtype=np.float32)
    z_lr = np.asarray(z_era5_m, dtype=np.float32)
    land = np.clip(np.asarray(land_mask, dtype=np.float32), 0.0, 1.0)

    delta_z = hgt - z_lr
    # Slopes in meters of elevation change per kilometer of horizontal distance
    grad_y, grad_x = np.gradient(hgt, HRRR_DY_M / 1000.0, HRRR_DX_M / 1000.0)

    # Local 5x5 standard deviation (sub-grid topographic ruggedness)
    mean_h = uniform_filter(hgt, size=5, mode="reflect")
    mean_h2 = uniform_filter(hgt * hgt, size=5, mode="reflect")
    ruggedness = np.sqrt(np.maximum(mean_h2 - mean_h * mean_h, 0.0))

    return np.stack(
        [hgt, delta_z, grad_x, grad_y, ruggedness, land],
        axis=0,
    ).astype(np.float32)


def compute_solar_features(
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
    timestamp_utc: datetime,
) -> np.ndarray:
    """Compute 3 strictly location-blind solar/seasonal channels (3, H, W).

    Replaces raw UTC hour (which leaks longitude!) with local solar zenith angle
    and cyclical day-of-year:
        0: cos_sza - cosine of local solar zenith angle in [-1, 1]
        1: sin_doy - sin(2*pi * day_of_year / 365.25)
        2: cos_doy - cos(2*pi * day_of_year / 365.25)
    """
    if timestamp_utc.tzinfo is None:
        dt = timestamp_utc.replace(tzinfo=timezone.utc)
    else:
        dt = timestamp_utc.astimezone(timezone.utc)

    doy = dt.timetuple().tm_yday
    utc_hour = dt.hour + dt.minute / 60.0 + dt.second / 3600.0

    # Approximate solar declination (radians)
    gamma = 2.0 * math.pi * (doy - 1.0) / 365.25
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
    )

    lats_rad = np.deg2rad(np.asarray(lats_deg, dtype=np.float64))
    lons_wrapped = ((np.asarray(lons_deg, dtype=np.float64) + 180.0) % 360.0) - 180.0

    # Local solar hour angle (0 at local solar noon, +/-pi at midnight)
    solar_time_h = (utc_hour + lons_wrapped / 15.0) % 24.0
    hour_angle = np.deg2rad(15.0 * (solar_time_h - 12.0))

    cos_sza = (
        np.sin(lats_rad) * math.sin(decl)
        + np.cos(lats_rad) * math.cos(decl) * np.cos(hour_angle)
    )
    cos_sza = np.clip(cos_sza, -1.0, 1.0).astype(np.float32)

    sin_doy = np.full_like(cos_sza, math.sin(gamma), dtype=np.float32)
    cos_doy = np.full_like(cos_sza, math.cos(gamma), dtype=np.float32)
    return np.stack([cos_sza, sin_doy, cos_doy], axis=0)
