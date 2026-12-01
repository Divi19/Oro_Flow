"""Unit tests for HRRR LCC projection, ERA5->HRRR regridding, and wind rotation."""

from __future__ import annotations

import math
import numpy as np

from oroflow.config import HRRR_LON_0, REGIONS, TILE_SIZE
from oroflow.data.grid import (
    ERA5ToHRRRRegridder,
    default_hrrr_xy,
    hrrr_xy_to_latlon,
    lcc_convergence_angle_rad,
    rotate_earth_wind_to_hrrr,
    rotate_hrrr_wind_to_earth,
)


def test_hrrr_region_tiles_in_conus_and_cascades_buffered():
    x_1d, y_1d = default_hrrr_xy()
    lats, lons = hrrr_xy_to_latlon(x_1d, y_1d)

    for name, tile in REGIONS.items():
        tile_lats = lats[tile.y_slice, tile.x_slice]
        tile_lons = lons[tile.y_slice, tile.x_slice]
        assert tile_lats.shape == (TILE_SIZE, TILE_SIZE)
        assert tile_lons.shape == (TILE_SIZE, TILE_SIZE)
        # All 4 regions must lie cleanly inside CONUS bounds
        assert 22.0 < float(tile_lats.mean()) < 51.0, f"{name} lat out of CONUS"
        assert -126.0 < float(tile_lons.mean()) < -75.0, f"{name} lon out of CONUS"

    # Verify >= 32 px spatial buffer between unseen Cascades tile and every train tile
    casc = REGIONS["cascades"]
    for name, tile in REGIONS.items():
        if tile.role == "zero_shot_test":
            continue
        dy = max(0, max(casc.y0 - (tile.y0 + TILE_SIZE), tile.y0 - (casc.y0 + TILE_SIZE)))
        dx = max(0, max(casc.x0 - (tile.x0 + TILE_SIZE), tile.x0 - (casc.x0 + TILE_SIZE)))
        assert max(dy, dx) >= 32, f"Train tile {name} violates 32px buffer from cascades"


def test_wind_rotation_invertibility_and_magnitude():
    rng = np.random.default_rng(42)
    lons = np.linspace(-125.0, -70.0, 64, dtype=np.float64)[None, :]
    u_grid = rng.normal(0.0, 10.0, size=(32, 64)).astype(np.float32)
    v_grid = rng.normal(0.0, 10.0, size=(32, 64)).astype(np.float32)

    u_e, v_e = rotate_hrrr_wind_to_earth(u_grid, v_grid, lons)
    u_rt, v_rt = rotate_earth_wind_to_hrrr(u_e, v_e, lons)

    # Exact round-trip invertibility (<1e-5)
    np.testing.assert_allclose(u_rt, u_grid, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(v_rt, v_grid, atol=1e-5, rtol=1e-5)

    # Wind speed magnitude strictly preserved
    spd_in = np.hypot(u_grid, v_grid)
    spd_out = np.hypot(u_e, v_e)
    np.testing.assert_allclose(spd_out, spd_in, atol=1e-5, rtol=1e-5)

    # Zero rotation at central meridian (-97.5 deg) and ~15-17 deg at coasts
    theta_center = float(lcc_convergence_angle_rad(np.array([HRRR_LON_0]))[0])
    assert abs(theta_center) < 1e-12
    theta_west = abs(math.degrees(float(lcc_convergence_angle_rad(np.array([-124.0]))[0])))
    assert 15.0 < theta_west < 18.0


def test_era5_to_hrrr_regridder_handles_descending_lat_and_360_lon():
    # Synthetic ERA5 grid: descending latitudes 60..-10, longitudes 0..359.75
    era5_lats = np.arange(60.0, 15.0 - 0.1, -0.25)
    era5_lons = np.arange(220.0, 305.0 + 0.1, 0.25)
    lon2d, lat2d = np.meshgrid(era5_lons, era5_lats)

    # Linear physical field f(lat, lon) = 2*lat + 0.5*lon -> bilinear interp is exact
    field = (2.0 * lat2d + 0.5 * lon2d).astype(np.float32)

    target_lats = np.array([[35.125, 40.375], [45.625, 48.25]], dtype=np.float64)
    target_lons = np.array([[-115.25, -105.5], [-95.75, -80.125]], dtype=np.float64)

    regridder = ERA5ToHRRRRegridder.from_coords(
        era5_lats=era5_lats,
        era5_lons=era5_lons,
        target_lats=target_lats,
        target_lons=target_lons,
    )
    assert regridder.flip_lat is True
    out = regridder.regrid_2d(field)
    expected = (2.0 * target_lats + 0.5 * np.mod(target_lons, 360.0)).astype(np.float32)
    np.testing.assert_allclose(out, expected, atol=1e-3)
