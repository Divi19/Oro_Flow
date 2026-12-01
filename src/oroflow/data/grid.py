"""Pure-Python HRRR LCC projection, ERA5->HRRR regridding, and wind-vector rotation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from pyproj import CRS, Transformer
from scipy.ndimage import map_coordinates

from oroflow.config import (
    HRRR_DX_M,
    HRRR_DY_M,
    HRRR_LAT_REF,
    HRRR_LON_0,
    HRRR_NX,
    HRRR_NY,
    HRRR_PROJ4,
)

# Official NOAA HRRRv4 CONUS LCC lower-left corner coordinates (meters)
HRRR_X0_M: float = -2697520.1425219304
HRRR_Y0_M: float = -1587306.1525566636


def default_hrrr_xy() -> tuple[np.ndarray, np.ndarray]:
    """Return 1D (x, y) coordinate arrays in meters for the native 1059x1799 HRRR grid."""
    x = HRRR_X0_M + np.arange(HRRR_NX, dtype=np.float64) * HRRR_DX_M
    y = HRRR_Y0_M + np.arange(HRRR_NY, dtype=np.float64) * HRRR_DY_M
    return x, y


def hrrr_xy_to_latlon(
    x_1d: np.ndarray,
    y_1d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert 1D HRRR LCC (x, y) coordinates (m) into 2D (lat, lon) arrays in degrees.

    Returns:
        lats: (ny, nx) float64 in [-90, 90]
        lons: (ny, nx) float64 in [-180, 180)
    """
    xx, yy = np.meshgrid(x_1d, y_1d)
    hrrr_crs = CRS.from_proj4(HRRR_PROJ4)
    wgs84_sphere = CRS.from_proj4("+proj=longlat +a=6371229 +b=6371229 +no_defs")
    transformer = Transformer.from_crs(hrrr_crs, wgs84_sphere, always_xy=True)
    lons, lats = transformer.transform(xx, yy)
    return np.asarray(lats, dtype=np.float64), np.asarray(lons, dtype=np.float64)


def lcc_convergence_angle_rad(lons_deg: np.ndarray) -> np.ndarray:
    """Compute HRRR tangent-LCC meridian convergence angle theta (radians).

    For HRRR (lat_1 = lat_2 = 38.5 deg, lon_0 = -97.5 deg):
        n = sin(38.5 deg) ~= 0.6225146
        theta = n * radians(lon - lon_0)
    """
    # Wrap longitudes into [-180, 180) so difference from -97.5 is always minimal
    lons_wrapped = ((np.asarray(lons_deg, dtype=np.float64) + 180.0) % 360.0) - 180.0
    cone_n = math.sin(math.radians(HRRR_LAT_REF))
    return cone_n * np.deg2rad(lons_wrapped - HRRR_LON_0)


def rotate_hrrr_wind_to_earth(
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    lons_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate HRRR LCC grid-relative (u_grid, v_grid) winds to Earth-relative (East, North).

    Matches ERA5 / ECMWF IFS Earth-relative wind convention:
        u_earth = u_grid * cos(theta) - v_grid * sin(theta)
        v_earth = u_grid * sin(theta) + v_grid * cos(theta)
    """
    theta = lcc_convergence_angle_rad(lons_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    u_earth = u_grid * cos_t - v_grid * sin_t
    v_earth = u_grid * sin_t + v_grid * cos_t
    return u_earth.astype(np.float32), v_earth.astype(np.float32)


def rotate_earth_wind_to_hrrr(
    u_earth: np.ndarray,
    v_earth: np.ndarray,
    lons_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse rotation: Earth-relative (East, North) -> HRRR LCC grid-relative."""
    theta = lcc_convergence_angle_rad(lons_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    u_grid = u_earth * cos_t + v_earth * sin_t
    v_grid = -u_earth * sin_t + v_earth * cos_t
    return u_grid.astype(np.float32), v_grid.astype(np.float32)


@dataclass(frozen=True)
class ERA5ToHRRRRegridder:
    """Fast, pure-Python bilinear regridder from regular 1D ERA5 lat/lon to HRRR tiles.

    Precomputes fractional index coordinates once so regridding any multi-channel
    ERA5 slice onto a 256x256 HRRR tile takes <1 ms on CPU with zero C++/ESMF deps.
    """

    lat_idx: np.ndarray  # (ny, nx) fractional index into ascending era5_lats
    lon_idx: np.ndarray  # (ny, nx) fractional index into [0, 360) era5_lons
    flip_lat: bool       # True when raw ERA5 latitudes are descending (90 -> -90)

    @classmethod
    def from_coords(
        cls,
        era5_lats: np.ndarray,
        era5_lons: np.ndarray,
        target_lats: np.ndarray,
        target_lons: np.ndarray,
    ) -> "ERA5ToHRRRRegridder":
        era5_lats = np.asarray(era5_lats, dtype=np.float64)
        era5_lons = np.asarray(era5_lons, dtype=np.float64)
        flip_lat = bool(era5_lats[0] > era5_lats[-1])
        lats_asc = era5_lats[::-1] if flip_lat else era5_lats

        # Wrap target longitudes into [0, 360) to match ARCO-ERA5 / ECMWF IFS convention
        lons_360 = np.mod(np.asarray(target_lons, dtype=np.float64), 360.0)
        era5_lons_360 = np.mod(era5_lons, 360.0)

        lat_idx = np.interp(target_lats, lats_asc, np.arange(len(lats_asc), dtype=np.float64))
        lon_idx = np.interp(lons_360, era5_lons_360, np.arange(len(era5_lons_360), dtype=np.float64))
        return cls(lat_idx=lat_idx, lon_idx=lon_idx, flip_lat=flip_lat)

    def regrid_2d(self, field_2d: np.ndarray) -> np.ndarray:
        """Bilinearly interpolate a single 2D (lat, lon) ERA5 array onto the target grid."""
        arr = np.asarray(field_2d, dtype=np.float32)
        if self.flip_lat:
            arr = arr[::-1, :]
        out = map_coordinates(
            arr,
            [self.lat_idx, self.lon_idx],
            order=1,
            mode="nearest",
        )
        return np.asarray(out, dtype=np.float32)

    def regrid_stack(self, fields_chw: np.ndarray) -> np.ndarray:
        """Bilinearly interpolate a (C, lat, lon) ERA5 stack onto (C, ny, nx)."""
        out = np.empty((fields_chw.shape[0], *self.lat_idx.shape), dtype=np.float32)
        for c in range(fields_chw.shape[0]):
            out[c] = self.regrid_2d(fields_chw[c])
        return out
