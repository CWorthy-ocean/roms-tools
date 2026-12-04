"""choose_subdomain and topography for targets that span the whole circle (polar grids)."""

import logging
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from roms_tools import Grid
from roms_tools.datasets.lat_lon_datasets import choose_subdomain


def _h_true(lon, lat):
    """Smooth on the sphere, so the value at a pole does not depend on longitude."""
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    x, y, z = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)
    return 3000.0 + 400.0 * x + 300.0 * y + 200.0 * z + 100.0 * x * y


def _global_ds(res, lon0=-180.0):
    lon = lon0 + res * np.arange(round(360 / res))
    lat = -90.0 + res * np.arange(round(180 / res) + 1)
    lon2, lat2 = np.meshgrid(lon, lat)
    return xr.Dataset(
        {"z": (("lat", "lon"), -_h_true(lon2, lat2))}, coords={"lon": lon, "lat": lat}
    )


DIMS = {"latitude": "lat", "longitude": "lon"}


@pytest.mark.parametrize("use_dask", [False, True], ids=["eager", "dask"])
@pytest.mark.parametrize("lon0", [-180.0, 0.0], ids=["pm180", "0_360"])
@pytest.mark.parametrize("lat_sign", [1, -1], ids=["north", "south"])
@pytest.mark.parametrize("res", [1.0, 0.5])
def test_whole_circle_target_gives_unique_increasing_longitudes(
    res, lat_sign, lon0, use_dask
):
    ds = _global_ds(res, lon0)
    if use_dask:
        ds = ds.chunk({"lon": 37})
    # a polar cap: longitudes all around, straddle=True as get_target_coords reports
    target = {
        "lon": xr.DataArray(np.linspace(-179.62, 179.59, 50)),
        "lat": xr.DataArray(lat_sign * np.linspace(87.5, 89.9, 50)),
        "straddle": True,
    }
    sub = choose_subdomain(ds, DIMS, res, True, target, buffer_points=3)
    lon = sub.lon.values
    assert np.unique(lon).size == lon.size
    assert np.all(np.diff(lon) > 0)
    assert lon.min() <= target["lon"].min() and lon.max() >= target["lon"].max()
    # every kept column holds the source data of that longitude
    lon2, lat2 = np.meshgrid(lon, sub.lat.values)
    np.testing.assert_allclose(sub.z.values, -_h_true(lon2, lat2), rtol=1e-12)


@pytest.mark.parametrize(
    ("lon_range", "straddle"),
    [
        ((2.3, 3.7), True),
        ((-3.7, -2.3), True),
        ((177.8, 179.2), False),
        ((236.0, 244.0), False),
    ],
)
def test_regional_targets_unchanged(lon_range, straddle):
    """Ordinary targets select exactly the columns a plain slice gives."""
    ds = _global_ds(1.0)
    target = {
        "lon": xr.DataArray(np.linspace(*lon_range, 5)),
        "lat": xr.DataArray(np.linspace(10.0, 12.0, 5)),
        "straddle": straddle,
    }
    sub = choose_subdomain(ds, DIMS, 1.0, True, target, buffer_points=3)
    lo, hi = lon_range[0] - 3.0, lon_range[1] + 3.0
    expected = np.arange(np.ceil(lo), np.floor(hi) + 1.0)
    expected = (
        np.where(expected > 180, expected - 360, expected)
        if straddle
        else np.mod(expected, 360)
    )
    np.testing.assert_array_equal(sub.lon.values, expected)


@pytest.fixture(scope="module")
def topo_files(tmp_path_factory) -> dict[float, Path]:
    tmp = tmp_path_factory.mktemp("polar_topo")
    out = {}
    for res in (1.0, 0.5):
        path = tmp / f"topo_{res}.nc"
        _global_ds(res).to_netcdf(path)
        out[res] = path
    return out


@pytest.mark.parametrize(
    ("res", "center_lat"),
    [(1.0, 89.9), (0.5, 90.0), (1.0, -89.9), (0.5, -90.0)],
)
def test_polar_grid_generation(topo_files, res, center_lat, caplog):
    with caplog.at_level(logging.ERROR):
        grid = Grid(
            nx=12,
            ny=12,
            size_x=300,
            size_y=300,
            N=3,
            center_lon=30,
            center_lat=center_lat,
            rot=0,
            topography_source={"name": "SRTM15", "path": str(topo_files[res])},
            hmin=5.0,
        )
    # the smoothed bathymetry stays close to the smooth analytic field
    expected = _h_true(grid.ds.lon_rho.values, grid.ds.lat_rho.values)
    assert np.isfinite(grid.ds.h.values).all()
    np.testing.assert_allclose(grid.ds.h.values, expected, rtol=0.0, atol=5.0)
