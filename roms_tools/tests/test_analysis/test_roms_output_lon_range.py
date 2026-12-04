"""Target longitude range of ``ROMSOutput.regrid`` under different longitude conventions."""

import itertools
import logging
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from roms_tools import Grid, ROMSOutput
from roms_tools.analysis.roms_output import _target_longitude_bounds
from roms_tools.utils import generate_coordinate_range

try:
    import xesmf  # type: ignore
except ImportError:
    xesmf = None

_FILE_IDS = itertools.count()
LON_VARS = ("lon_rho", "lon_u", "lon_v", "lon_psi", "lon_coarse")


def _to_pm180(lon: np.ndarray) -> np.ndarray:
    lon = np.mod(lon, 360.0)
    return np.where(lon >= 180.0, lon - 360.0, lon)


def _to_neg360(lon: np.ndarray) -> np.ndarray:
    return np.mod(lon, 360.0) - 360.0


# ---------------------------------------------------------------------------
# _target_longitude_bounds
# ---------------------------------------------------------------------------


def _strip(lo: float, hi: float, n: int = 9) -> np.ndarray:
    """A 3 x n block of longitudes increasing from lo to hi along xi."""
    return np.tile(np.linspace(lo, hi, n), (3, 1))


@pytest.mark.parametrize(
    ("lon", "straddle", "expected"),
    [
        # ordinary regional domains keep their own convention
        (_strip(237.0, 243.0), False, (237.0, 243.0)),
        (_strip(-123.0, -117.0), False, (-123.0, -117.0)),
        (_strip(97.0, 103.0), False, (97.0, 103.0)),
        # Greenwich crossing in [0, 360): straddle shift gives [-180, 180]
        (np.mod(_strip(-2.0, 2.0), 360.0), True, (-2.0, 2.0)),
        # Greenwich crossing in [-180, 180): already compact
        (_strip(-2.0, 2.0), False, (-2.0, 2.0)),
        # antimeridian crossing in [0, 360): already compact
        (_strip(178.0, 182.0), False, (178.0, 182.0)),
    ],
)
def test_target_longitude_bounds_keeps_compact_ranges(lon, straddle, expected):
    assert _target_longitude_bounds(lon, straddle) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("lon", "straddle", "expected"),
    [
        # antimeridian crossing stored in [-180, 180): the defect case
        (_to_pm180(_strip(178.0, 182.0)), True, (178.0, 182.0)),
        # exact seam value -180 inside the domain
        (_to_pm180(_strip(179.0, 181.0, n=5)), True, (179.0, 181.0)),
        # Greenwich crossing stored in [-360, 0)
        (_to_neg360(_strip(-2.0, 2.0)), True, (-2.0, 2.0)),
        # antimeridian domain wider than 180 degrees stored in [-180, 180)
        (_to_pm180(_strip(70.0, 290.0, n=111)), True, (70.0, 290.0)),
    ],
)
def test_target_longitude_bounds_replaces_expanded_ranges(lon, straddle, expected):
    lo, hi = _target_longitude_bounds(lon, straddle)
    assert (lo, hi) == pytest.approx(expected)
    assert hi > lo


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    ("native_ends", "expected"),
    [
        # end exactly on a whole degree: start + width would round past it
        ((144.00000000000003, 205.0), (144.0, 205.0)),
        # end one ulp past a whole degree: start + width would round onto it
        ((150.0, 214.00000000000003), (150.0, 215.0)),
        ((175.0, 185.0), (175.0, 185.0)),
    ],
)
def test_target_longitude_bounds_exact_at_whole_degrees(native_ends, expected, dtype):
    """Bounds of a replaced range come from the stored values, not from start + width."""
    lo, hi = native_ends
    row = np.concatenate([[lo], np.linspace(lo, hi, 9)[1:-1], [hi]])
    stored = _to_pm180(np.tile(row, (3, 1))).astype(dtype)
    exact_lo = np.floor(np.mod(np.float64(stored[0, 0]), 360.0))
    exact_hi = np.ceil(np.float64(stored[0, -1]) + 360.0) if stored[0, -1] < 0 else None
    bounds = _target_longitude_bounds(stored.astype(np.float64), straddle=True)
    if dtype is np.float64:
        assert bounds == expected
    else:  # float32 storage rounds the ends; compare with the stored values
        assert bounds == (exact_lo, exact_hi)
    axis = generate_coordinate_range(*bounds, 1.0)
    assert axis[0] == bounds[0] and axis[-1] == bounds[1]


def test_target_longitude_bounds_whole_circle_keeps_existing_rule():
    # longitudes around a pole cover the whole circle: no shortest arc exists
    lon = np.tile(np.arange(0.0, 360.0, 10.0), (4, 1))
    assert _target_longitude_bounds(lon, straddle=False) == (0.0, 350.0)
    assert _target_longitude_bounds(_to_pm180(lon), straddle=True) == (-180.0, 170.0)


def test_target_longitude_bounds_whole_circle_wider_than_360_raises():
    lon = np.tile(np.arange(0.0, 360.0, 10.0), (4, 1))
    lon[0, 0] = -180.0  # same point as 180, but makes max - min = 530
    with pytest.raises(ValueError, match="whole circle"):
        _target_longitude_bounds(lon, straddle=False)


def test_target_longitude_bounds_rejects_non_finite():
    lon = _strip(178.0, 182.0)
    lon[1, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _target_longitude_bounds(lon, straddle=False)


# ---------------------------------------------------------------------------
# ROMSOutput.regrid with the real xESMF backend
# ---------------------------------------------------------------------------


def _field(lon, lat):
    """Smooth field on the sphere; identical for any longitude convention."""
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    x, y = np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon)
    return 10.0 + 3.0 * x + 2.0 * y - 1.5 * np.sin(lat) + 0.7 * x * y


@pytest.fixture(scope="module")
def grid_files(tmp_path_factory) -> dict[tuple[str, str], Path]:
    """Small domains across the antimeridian and Greenwich, in three conventions."""
    tmp = tmp_path_factory.mktemp("lon_range")

    # flat global topography so the test needs no downloads
    lon = np.arange(-180.0, 180.0, 1.0)
    lat = np.arange(-90.0, 90.1, 1.0)
    topo = tmp / "topo.nc"
    xr.Dataset(
        {"z": (("lat", "lon"), np.full((lat.size, lon.size), -4000.0))},
        coords={"lon": lon, "lat": lat},
    ).to_netcdf(topo)

    files = {}
    for crossing, center_lon, center_lat in [
        ("antimeridian", 180, 30),
        ("greenwich", 0, -40),
    ]:
        grid = Grid(
            nx=16,
            ny=16,
            size_x=365,
            size_y=420,
            center_lon=center_lon,
            center_lat=center_lat,
            rot=20,
            N=4,
            topography_source={"name": "SRTM15", "path": str(topo)},
        )
        for name, convert in {
            "0_360": None,
            "pm180": _to_pm180,
            "neg360": _to_neg360,
        }.items():
            ds = grid.ds.copy(deep=True)
            if convert is not None:
                for var in LON_VARS:
                    if var in ds.variables:
                        ds[var] = ds[var].copy(data=convert(ds[var].values))
            ds.attrs.pop("straddle", None)
            path = tmp / f"grid_{crossing}_{name}.nc"
            ds.to_netcdf(path)
            files[(crossing, name)] = path
    return files


def _roms_output(grid_file: Path, use_dask: bool) -> ROMSOutput:
    grid = Grid(filename=grid_file)
    lon, lat = grid.ds.lon_rho.values, grid.ds.lat_rho.values
    n_s = grid.ds.sizes["s_rho"]
    zeta = np.stack([_field(lon, lat) * 0.01, _field(lon, lat) * 0.02])
    temp = np.stack(
        [zeta[t][None] * 100.0 + np.arange(n_s)[:, None, None] for t in (0, 1)]
    )
    ds = xr.Dataset(
        {
            "zeta": (("time", "eta_rho", "xi_rho"), zeta),
            "temp": (("time", "s_rho", "eta_rho", "xi_rho"), temp),
            "ocean_time": (
                ("time",),
                [0.0, 86400.0],
                {"long_name": "averaged time since initialization 2000/01/01"},
            ),
        },
        attrs={"theta_s": grid.theta_s, "theta_b": grid.theta_b, "hc": grid.hc},
    )
    path = grid_file.with_name(f"out_{grid_file.stem}_{next(_FILE_IDS)}.nc")
    ds.to_netcdf(path)
    return ROMSOutput(grid=grid, path=path, use_dask=use_dask)


@pytest.mark.skipif(xesmf is None, reason="xesmf required")
@pytest.mark.parametrize("use_dask", [False, True], ids=["eager", "dask"])
@pytest.mark.parametrize("convention", ["pm180", "neg360"])
@pytest.mark.parametrize("crossing", ["antimeridian", "greenwich"])
def test_regrid_independent_of_longitude_convention(
    grid_files, crossing, convention, use_dask, caplog
):
    """A small domain regrids to the same target in any longitude convention."""
    with caplog.at_level(logging.ERROR):
        reference = _roms_output(grid_files[(crossing, "0_360")], use_dask).regrid()
        result = _roms_output(grid_files[(crossing, convention)], use_dask).regrid()
    if use_dask:
        reference, result = reference.compute(), result.compute()

    # the target spans the domain, not the globe
    ref_lon = reference.lon.values
    assert ref_lon.size < 40
    assert result.sizes == reference.sizes

    # same circle points, increasing, uniform spacing
    lon = result.lon.values
    assert np.all(np.diff(lon) > 0)
    np.testing.assert_allclose(np.diff(lon), np.diff(ref_lon), atol=1e-5)
    np.testing.assert_allclose(np.mod(lon, 360.0), np.mod(ref_lon, 360.0), atol=1e-5)
    np.testing.assert_array_equal(result.lat.values, reference.lat.values)

    # same interpolated values and coverage
    for var in ("zeta", "temp"):
        np.testing.assert_array_equal(
            np.isnan(result[var].values), np.isnan(reference[var].values)
        )
        np.testing.assert_allclose(
            result[var].values,
            reference[var].values,
            rtol=0,
            atol=1e-10,
            equal_nan=True,
        )
    assert np.isfinite(result.zeta.values).mean() > 0.3


@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_regrid_antimeridian_domain_matches_field(grid_files, caplog):
    """Interpolated values agree with the field that generated them."""
    with caplog.at_level(logging.ERROR):
        result = _roms_output(
            grid_files[("antimeridian", "pm180")], use_dask=False
        ).regrid(var_names=["zeta"])
    lon2d, lat2d = np.meshgrid(result.lon.values, result.lat.values)
    expected = _field(lon2d, lat2d) * 0.01
    zeta = result.zeta.isel(time=0).values
    valid = np.isfinite(zeta)
    assert valid.any()
    np.testing.assert_allclose(zeta[valid], expected[valid], atol=1e-6)
