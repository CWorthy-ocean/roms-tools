"""Velocity-point coordinates reconstructed by ``Grid(filename=...)``."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from roms_tools import Grid
from roms_tools.setup.grid import _add_lat_lon_at_velocity_points
from roms_tools.utils import interpolate_from_rho_to_u, interpolate_from_rho_to_v

UV = ("lat_u", "lon_u", "lat_v", "lon_v")
LON_VARS = ("lon_rho", "lon_u", "lon_v", "lon_coarse")


def _circ(a, b):
    """Signed shortest difference a - b in degrees."""
    return np.mod(np.asarray(a) - np.asarray(b) + 180.0, 360.0) - 180.0


def _rho_ds(lon, lat):
    return xr.Dataset(
        coords={
            "lon_rho": (("eta_rho", "xi_rho"), np.asarray(lon, dtype=np.float64)),
            "lat_rho": (("eta_rho", "xi_rho"), np.asarray(lat, dtype=np.float64)),
        }
    )


def _block(lon_1d, lat_1d):
    lon, lat = np.meshgrid(lon_1d, lat_1d)
    return lon, lat


def _straddle(lon):
    # Grid._straddle rule
    return bool(
        np.abs(np.diff(lon, axis=1)).max() > 300
        or np.abs(np.diff(lon, axis=0)).max() > 300
    )


# ---------------------------------------------------------------------------
# unit level
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lon_1d", "expected_u"),
    [
        # antimeridian in [-180, 180): the reported 0-degree midpoint
        ([179.0, 179.88, -179.88, -179.0], [179.44, 180.0, 180.56]),
        # exact seam value -180
        ([179.5, -180.0, -179.5], [179.75, 180.25]),
        # Greenwich in [-360, 0)
        ([-1.0, -0.2, -359.8, -359.0], [359.4, 0.0, 0.6]),
    ],
)
def test_u_longitude_across_seam(lon_1d, expected_u):
    lon, lat = _block(lon_1d, [10.0, 11.0, 12.0])
    ds = _add_lat_lon_at_velocity_points(_rho_ds(lon, lat), _straddle(lon))
    got = ds.lon_u.values
    assert np.all(np.abs(_circ(got, np.array(expected_u)[None, :])) < 1e-9)
    assert np.all((got >= 0.0) & (got <= 360.0))


def test_v_longitude_across_seam_independent_of_u():
    # seam crosses between eta rows; xi pairs never cross it
    lon = np.array([[179.6, 179.7, 179.8], [-179.9, -179.8, -179.7]])
    lat = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    ds = _add_lat_lon_at_velocity_points(_rho_ds(lon, lat), _straddle(lon))
    np.testing.assert_allclose(
        _circ(ds.lon_v.values, [[179.85, 179.95, 180.05]]), 0, atol=1e-9
    )
    # u pairs do not cross the seam: plain neighbor average, then the straddle rule
    plain_u = interpolate_from_rho_to_u(_rho_ds(lon, lat).lon_rho)
    np.testing.assert_allclose(_circ(ds.lon_u.values, plain_u.values), 0, atol=1e-12)


@pytest.mark.parametrize(
    ("lon_1d", "straddle"),
    [
        ([237.0, 238.5, 240.0, 241.5], False),
        ([-123.0, -121.5, -120.0], False),
        ([-182.0, -180.5, -179.0], False),
        ([358.0, 359.5, 1.0, 2.5], True),  # Greenwich in [0, 360)
    ],
)
def test_ordinary_grids_bitwise_unchanged(lon_1d, straddle):
    """Pairs that do not cross a seam give exactly the previous result."""
    lon, lat = _block(lon_1d, [20.0, 21.0, 22.0])
    ds = _add_lat_lon_at_velocity_points(_rho_ds(lon, lat), straddle)

    # previous implementation, written out
    lon_rho = _rho_ds(lon, lat).lon_rho
    if straddle:
        lon_rho = xr.where(lon_rho > 180, lon_rho - 360, lon_rho)
    old_u = interpolate_from_rho_to_u(lon_rho)
    old_v = interpolate_from_rho_to_v(lon_rho)
    if straddle:
        old_u = xr.where(old_u < 0, old_u + 360, old_u)
        old_v = xr.where(old_v < 0, old_v + 360, old_v)
    np.testing.assert_array_equal(ds.lon_u.values, old_u.values)
    np.testing.assert_array_equal(ds.lon_v.values, old_v.values)
    np.testing.assert_array_equal(
        ds.lat_u.values, interpolate_from_rho_to_u(_rho_ds(lon, lat).lat_rho).values
    )


def test_non_straddle_seam_pair_stays_in_rho_window():
    # high-latitude rows: a neighbor jump of 240 degrees, below the 300-degree
    # straddle threshold, in a [0, 360) grid
    lon = np.array([[10.0, 250.0, 260.0], [20.0, 240.0, 250.0]])
    lat = np.array([[85.0, 86.0, 86.0], [86.0, 87.0, 87.0]])
    assert not _straddle(lon)
    ds = _add_lat_lon_at_velocity_points(_rho_ds(lon, lat), False)
    lon_u = ds.lon_u.values
    np.testing.assert_allclose(_circ(lon_u[:, 0], [310.0, 310.0]), 0, atol=1e-9)
    assert lon_u.min() >= lon.min() and lon_u.max() < lon.min() + 360.0


# ---------------------------------------------------------------------------
# Grid(filename=...) round trip against the generator's own u/v points
# ---------------------------------------------------------------------------


def _to_conv(lon, conv):
    lon = np.mod(lon, 360.0)
    return {
        "0_360": lon,
        "pm180": np.where(lon >= 180, lon - 360, lon),
        "neg360": lon - 360,
    }[conv]


def _geodesic_m(lon1, lat1, lon2, lat2):
    def unit(lo, la):
        lo, la = np.deg2rad(lo), np.deg2rad(la)
        return np.stack(
            [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1
        )

    a, b = unit(lon1, lat1), unit(lon2, lat2)
    return 6371e3 * np.arctan2(
        np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, -1)
    )


@pytest.fixture(scope="module")
def topo(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("uv") / "topo.nc"
    lon = np.arange(-180.0, 180.0, 1.0)
    lat = np.arange(-90.0, 90.1, 1.0)
    xr.Dataset(
        {"z": (("lat", "lon"), np.full((lat.size, lon.size), -4000.0))},
        coords={"lon": lon, "lat": lat},
    ).to_netcdf(path)
    return path


DOMAINS = {
    "antimeridian": dict(center_lon=180, center_lat=30, rot=35),
    "antimeridian_rot90": dict(center_lon=180, center_lat=-20, rot=90),
    "greenwich": dict(center_lon=0, center_lat=-40, rot=-20),
    "regional": dict(center_lon=240, center_lat=20, rot=50),
}


@pytest.mark.parametrize("conv", ["0_360", "pm180", "neg360"])
@pytest.mark.parametrize("domain", list(DOMAINS))
def test_grid_from_file_velocity_points_match_generator(topo, tmp_path, domain, conv):
    grid = Grid(
        nx=12,
        ny=10,
        size_x=300,
        size_y=250,
        N=3,
        topography_source={"name": "SRTM15", "path": str(topo)},
        **DOMAINS[domain],
    )
    truth = {k: grid.ds[k].values for k in UV}
    ds = grid.ds.copy(deep=True)
    for v in LON_VARS:
        ds[v] = ds[v].copy(data=_to_conv(ds[v].values, conv))
    ds.attrs.pop("straddle", None)

    # supplied u/v points are kept as stored
    ds.to_netcdf(tmp_path / "keep.nc")
    kept = Grid(filename=tmp_path / "keep.nc")
    for k in UV:
        np.testing.assert_array_equal(kept.ds[k].values, ds[k].values)

    # reconstructed u/v points sit on the generator's points (well under 1% of dx)
    ds.drop_vars(list(UV)).to_netcdf(tmp_path / "drop.nc")
    rec = Grid(filename=tmp_path / "drop.nc")
    dx = 1.0 / np.maximum(grid.ds.pm.values, grid.ds.pn.values)
    for s, dxs in (("u", dx[:, 1:]), ("v", dx[1:, :])):
        err = _geodesic_m(
            rec.ds[f"lon_{s}"], rec.ds[f"lat_{s}"], truth[f"lon_{s}"], truth[f"lat_{s}"]
        )
        assert (err / dxs).max() < 1e-3, (s, float(err.max()))
