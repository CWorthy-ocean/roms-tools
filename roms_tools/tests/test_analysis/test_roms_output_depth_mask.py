"""Bottom mask of ``ROMSOutput.regrid``: target depths below the seafloor."""

import itertools
import logging
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from roms_tools import Grid, ROMSOutput

try:
    import xesmf  # type: ignore
except ImportError:
    xesmf = None

pytestmark = pytest.mark.skipif(xesmf is None, reason="xesmf required")

_IDS = itertools.count()


def _salt(depth):
    """Linear in depth, so vertical and lateral interpolation are exact."""
    return 35.0 - 0.001 * depth


@pytest.fixture(scope="module")
def topo(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("depth_mask") / "topo.nc"
    lon = np.arange(-180.0, 180.0, 1.0)
    lat = np.arange(-90.0, 90.1, 1.0)
    xr.Dataset(
        {"z": (("lat", "lon"), np.full((lat.size, lon.size), -4000.0))},
        coords={"lon": lon, "lat": lat},
    ).to_netcdf(path)
    return path


def _roms_output(topo, tmp_path, h_value, use_dask):
    """All-wet grid with constant depth ``h_value`` and analytic output fields."""
    grid = Grid(
        nx=10,
        ny=8,
        size_x=300,
        size_y=240,
        center_lon=200,
        center_lat=10,
        rot=0,
        N=8,
        theta_s=5.0,
        theta_b=2.0,
        hc=50.0,
        topography_source={"name": "SRTM15", "path": str(topo)},
    )
    ds = grid.ds.copy(deep=True)
    ds["h"][:] = h_value
    for m in ("mask_rho", "mask_u", "mask_v"):
        ds[m][:] = 1
    ds = ds.drop_vars(
        [
            v
            for v in ("mask_coarse", "lon_coarse", "lat_coarse", "angle_coarse")
            if v in ds
        ]
    )
    gpath = tmp_path / f"grid_{next(_IDS)}.nc"
    ds.to_netcdf(gpath)
    grid = Grid(filename=gpath)

    from roms_tools.vertical_coordinate import compute_depth_coordinates

    depth = compute_depth_coordinates(grid.ds, 0, "layer", "rho").transpose(
        "s_rho", "eta_rho", "xi_rho"
    )
    salt = _salt(depth.values)
    shape_u = (2, grid.N, grid.ds.sizes["eta_rho"], grid.ds.sizes["xi_u"])
    shape_v = (2, grid.N, grid.ds.sizes["eta_v"], grid.ds.sizes["xi_rho"])
    out = xr.Dataset(
        {
            "salt": (("time", "s_rho", "eta_rho", "xi_rho"), np.stack([salt, salt])),
            "u": (
                ("time", "s_rho", "eta_rho", "xi_u"),
                np.full(shape_u, 0.1),
                {"long_name": "u-velocity", "units": "m/s"},
            ),
            "v": (
                ("time", "s_rho", "eta_v", "xi_rho"),
                np.full(shape_v, 0.2),
                {"long_name": "v-velocity", "units": "m/s"},
            ),
            "ocean_time": (
                ("time",),
                [0.0, 86400.0],
                {"long_name": "averaged time since initialization 2000/01/01"},
            ),
        },
        attrs={"theta_s": grid.theta_s, "theta_b": grid.theta_b, "hc": grid.hc},
    )
    opath = tmp_path / f"out_{next(_IDS)}.nc"
    out.to_netcdf(opath)
    return ROMSOutput(grid=grid, path=opath, use_dask=use_dask)


def _wet_columns(result):
    """Target columns that lie inside the source mesh (finite at the shallowest level)."""
    return np.isfinite(result.salt.isel(time=0, depth=0).values)


@pytest.mark.parametrize("use_dask", [False, True], ids=["eager", "dask"])
def test_regrid_masks_levels_below_the_seafloor(topo, tmp_path, use_dask, caplog):
    levels = [10.0, 500.0, 999.0, 1001.0, 1500.0, 3000.0]
    with caplog.at_level(logging.ERROR):
        ro = _roms_output(topo, tmp_path, 1000.0, use_dask)
        result = ro.regrid(depth_levels=levels).compute()
    wet = _wet_columns(result)
    assert wet.any()
    for name in ("salt", "u", "v"):
        da = result[name].isel(time=0).transpose("depth", "lat", "lon").values
        for k, d in enumerate(levels):
            if d < 1000.0:
                assert np.isfinite(da[k][wet]).all(), (name, d)
            else:
                assert np.isnan(da[k]).all(), (name, d)
    # linear-in-depth field: exact up to rounding between the top and deepest layers
    # (999 m lies below the deepest layer, where the deepest value is kept)
    salt = result.salt.isel(time=0).transpose("depth", "lat", "lon").values
    for k, d in enumerate(levels[:2]):
        np.testing.assert_allclose(salt[k][wet], _salt(np.float32(d)), atol=1e-9)


@pytest.mark.parametrize("use_dask", [False, True], ids=["eager", "dask"])
def test_regrid_keeps_shallow_water_levels(topo, tmp_path, use_dask, caplog):
    """In 10.25 m of water, every level above the seafloor is kept, however many
    levels there are (the seafloor itself is avoided: see the exact-bottom note).
    """
    levels = np.arange(0.0, 20.0, 0.5)  # 40 levels: level numbers exceed h
    with caplog.at_level(logging.ERROR):
        ro = _roms_output(topo, tmp_path, 10.25, use_dask)
        result = ro.regrid(var_names=["salt"], depth_levels=levels).compute()
    wet = _wet_columns(result)
    salt = result.salt.isel(time=0).transpose("depth", "lat", "lon").values
    for k, d in enumerate(levels):
        if d < 10.25:
            assert np.isfinite(salt[k][wet]).all(), d
        else:
            assert np.isnan(salt[k]).all(), d


def test_regrid_depth_levels_input_types_agree(topo, tmp_path, caplog):
    levels = [5.0, 250.0, 800.0, 1200.0]
    with caplog.at_level(logging.ERROR):
        ro = _roms_output(topo, tmp_path, 1000.0, False)
        results = [
            ro.regrid(var_names=["salt"], depth_levels=lv)
            for lv in (
                levels,
                np.asarray(levels),
                xr.DataArray(levels, dims=["depth"]),
                xr.DataArray(levels, dims=["depth"], coords={"depth": levels}),
            )
        ]
    for other in results[1:]:
        # values and coordinates agree; a user DataArray keeps its own attributes
        xr.testing.assert_equal(results[0], other)
    # the returned coordinate is still the float32 depth levels
    np.testing.assert_array_equal(
        results[0].depth.values, np.asarray(levels, dtype=np.float32)
    )
