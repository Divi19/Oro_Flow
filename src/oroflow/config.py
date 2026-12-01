"""Central configuration for OroFlow grids, regions, variables, and splits."""

from __future__ import annotations

from dataclasses import dataclass

# Gravity constant for converting ERA5 geopotential (m^2/s^2) -> meters
G0: float = 9.80665

# Cloud public bucket paths (anonymous access)
ARCO_ERA5_URL: str = (
    "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
)
HRRR_ZARR_BASE: str = "s3://hrrrzarr"

# HRRR native Lambert Conformal Conic (LCC) projection parameters
HRRR_PROJ4: str = (
    "+proj=lcc +lat_0=38.5 +lon_0=-97.5 +lat_1=38.5 +lat_2=38.5 "
    "+a=6371229 +b=6371229 +units=m +no_defs"
)
HRRR_LAT_REF: float = 38.5
HRRR_LON_0: float = -97.5
HRRR_DX_M: float = 3000.0
HRRR_DY_M: float = 3000.0
HRRR_NY: int = 1059
HRRR_NX: int = 1799

# Standard tile size (256 x 256 at 3 km = 768 km x 768 km)
TILE_SIZE: int = 256


@dataclass(frozen=True)
class RegionTile:
    """Contiguous 256x256 HRRR grid tile (y0:y0+256, x0:x0+256)."""

    name: str
    y0: int
    x0: int
    role: str  # "train_eval" or "zero_shot_test"
    description: str

    @property
    def y_slice(self) -> slice:
        return slice(self.y0, self.y0 + TILE_SIZE)

    @property
    def x_slice(self) -> slice:
        return slice(self.x0, self.x0 + TILE_SIZE)


# 3 diverse training regions + 1 zero-shot unseen mountainous region (>32 px buffer)
REGIONS: dict[str, RegionTile] = {
    "rockies": RegionTile(
        name="rockies",
        y0=380,
        x0=480,
        role="train_eval",
        description="Rocky Mountains & Front Range (steep elevation gradients)",
    ),
    "gulf_coast": RegionTile(
        name="gulf_coast",
        y0=120,
        x0=920,
        role="train_eval",
        description="Gulf Coast & Southeast (coastal sea-breeze & deep convection)",
    ),
    "midwest": RegionTile(
        name="midwest",
        y0=440,
        x0=840,
        role="train_eval",
        description="Midwest & Great Plains (frontal systems & wind corridors)",
    ),
    "cascades": RegionTile(
        name="cascades",
        y0=660,
        x0=160,
        role="zero_shot_test",
        description="Pacific Northwest & Cascades (unseen coastal-to-alpine region)",
    ),
}

# 13 instantaneous ERA5 input channels (100% compatible with live ECMWF IFS 0.25 deg)
ERA5_SURFACE_VARS: tuple[str, ...] = (
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "mean_sea_level_pressure",
)

# (variable_name, pressure_level_hpa)
ERA5_PRESSURE_VARS: tuple[tuple[str, int], ...] = (
    ("temperature", 850),
    ("temperature", 500),
    ("u_component_of_wind", 850),
    ("u_component_of_wind", 500),
    ("v_component_of_wind", 850),
    ("v_component_of_wind", 500),
    ("specific_humidity", 850),
    ("geopotential", 500),  # converted to meters via / G0
)

ERA5_CHANNEL_NAMES: tuple[str, ...] = (
    *ERA5_SURFACE_VARS,
    "t850",
    "t500",
    "u850",
    "u500",
    "v850",
    "v500",
    "q850",
    "gh500",
)

# 9 strictly location-blind physical terrain & solar channels
STATIC_CHANNEL_NAMES: tuple[str, ...] = (
    "hgt_hr",
    "delta_z",
    "grad_x",
    "grad_y",
    "ruggedness",
    "land_mask",
    "cos_sza",
    "sin_doy",
    "cos_doy",
)

# 4 high-impact surface targets (matching CorrDiff Table 1 core suite)
TARGET_CHANNEL_NAMES: tuple[str, ...] = (
    "t2m",   # HRRR 2m_above_ground/TMP (K)
    "u10",   # HRRR 10m_above_ground/UGRD rotated to earth-relative (m/s)
    "v10",   # HRRR 10m_above_ground/VGRD rotated to earth-relative (m/s)
    "refc",  # HRRR entire_atmosphere/REFC clamped >= 0 (dBZ)
)

# Strict temporal splits (HRRRv4 homogeneous era: Dec 2020+)
SPLITS: dict[str, tuple[str, str]] = {
    "train": ("2021-01-01", "2023-12-31"),
    "val": ("2024-01-01", "2024-12-31"),
    "test": ("2025-01-01", "2025-12-31"),
}
