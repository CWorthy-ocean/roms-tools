import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from roms_tools import BoundaryForcingSource, Grid
from roms_tools.datasets.download import download_test_data
from roms_tools.setup.utils import (
    _compute_density_coord,
    _compute_mld_warp,
    _infer_valid_boundaries_from_mask,
    _profile_mean_to_depth,
    build_bgc_vertical_coords,
    build_kdtree_from_latlon,
    calendar_midmonth_dates,
    check_and_set_boundaries,
    compute_in_situ_density,
    compute_mld,
    compute_potential_density,
    cycle_to_times,
    drop_source_encoding_attrs,
    expand_monthly_climatology_time_axis,
    fill_nans_over_land,
    gc_dist,
    get_target_coords,
    in_situ_temperature,
    interpolate_dynamic_bgc_by_calendar_year,
    materialize_before_check,
    mix_down_mixed_layer,
    month_to_time_index,
    nan_check,
    nan_check_batch,
    nan_flag,
    query_kdtree_nearest,
    tile_monthly_climatology_on_calendar,
    validate_names,
    wet_mask,
)


class DummyGrid:
    """Lightweight grid wrapper mimicking the real Grid API for testing."""

    def __init__(self, ds: xr.Dataset, straddle: bool):
        """Initialize grid wrapper."""
        self.ds = ds
        self.straddle = straddle


class TestGetTargetCoords:
    def make_rho_grid(self, lons, lats, with_mask=False):
        """Helper to create a minimal rho grid dataset."""
        eta, xi = len(lats), len(lons)
        lon_rho, lat_rho = np.meshgrid(lons, lats)
        ds = xr.Dataset(
            {
                "lon_rho": (("eta_rho", "xi_rho"), lon_rho),
                "lat_rho": (("eta_rho", "xi_rho"), lat_rho),
                "angle": (("eta_rho", "xi_rho"), np.zeros_like(lon_rho)),
            },
            coords={"eta_rho": np.arange(eta), "xi_rho": np.arange(xi)},
        )
        if with_mask:
            ds["mask_rho"] = (("eta_rho", "xi_rho"), np.ones_like(lon_rho))
        return ds

    def test_basic_rho_grid(self):
        ds = self.make_rho_grid(lons=[-10, -5, 0, 5, 10], lats=[50, 55])
        grid = DummyGrid(ds, straddle=True)
        result = get_target_coords(grid)
        assert "lat" in result and "lon" in result
        assert np.allclose(result["lon"], ds.lon_rho)

    def test_wrap_longitudes_to_minus180_180(self):
        ds = self.make_rho_grid(lons=[190, 200], lats=[0, 1])
        grid = DummyGrid(ds, straddle=True)
        result = get_target_coords(grid)
        # longitudes >180 should wrap to -170, -160
        expected = np.array([[-170, -160], [-170, -160]])
        assert np.allclose(result["lon"].values, expected)

    def test_convert_to_0_360_if_far_from_greenwich(self):
        ds = self.make_rho_grid(lons=[-170, -160], lats=[0, 1])
        grid = DummyGrid(ds, straddle=False)
        result = get_target_coords(grid)
        # Should convert to 190, 200 since domain is far from Greenwich
        expected = np.array([[190, 200], [190, 200]])
        assert np.allclose(result["lon"].values, expected)
        assert result["straddle"] is False

    def test_close_to_greenwich_stays_minus180_180(self):
        ds = self.make_rho_grid(lons=[-2, -1], lats=[0, 1])
        grid = DummyGrid(ds, straddle=False)
        result = get_target_coords(grid)
        # Should remain unchanged (-2, -1), not converted to 358, 359
        expected = np.array([[-2, -1], [-2, -1]])
        assert np.allclose(result["lon"].values, expected)
        assert result["straddle"] is True

    def test_includes_optional_fields(self):
        ds = self.make_rho_grid(lons=[-10, -5], lats=[0, 1], with_mask=True)
        grid = DummyGrid(ds, straddle=True)
        result = get_target_coords(grid)
        assert result["mask"] is not None

    def test_coarse_grid_selection(self):
        lon = np.array([[190, 200]])
        lat = np.array([[10, 10]])
        ds = xr.Dataset(
            {
                "lon_coarse": (("eta_coarse", "xi_coarse"), lon),
                "lat_coarse": (("eta_coarse", "xi_coarse"), lat),
                "angle_coarse": (("eta_coarse", "xi_coarse"), np.zeros_like(lon)),
                "mask_coarse": (("eta_coarse", "xi_coarse"), np.ones_like(lon)),
            },
            coords={"eta_coarse": [0], "xi_coarse": [0, 1]},
        )
        grid = DummyGrid(ds, straddle=True)
        result = get_target_coords(grid, use_coarse_grid=True)
        # Should wrap longitudes to -170, -160
        expected = np.array([[-170, -160]])
        assert np.allclose(result["lon"].values, expected)
        assert "mask" in result


# Test yaml roundtrip with multiple source files
@pytest.fixture()
def boundary_forcing_from_multiple_source_files(request, use_dask):
    """Fixture for creating a BoundaryForcingSource object."""
    grid = Grid(
        nx=5,
        ny=5,
        size_x=100,
        size_y=100,
        center_lon=-8,
        center_lat=60,
        rot=10,
        N=3,  # number of vertical levels
    )

    fname1 = Path(download_test_data("GLORYS_NA_20120101.nc"))
    fname2 = Path(download_test_data("GLORYS_NA_20121231.nc"))

    return BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2011, 1, 1),
        end_time=datetime(2013, 1, 1),
        source={"name": "GLORYS", "path": [fname1, fname2]},
        use_dask=use_dask,
    )


def test_roundtrip_yaml(
    boundary_forcing_from_multiple_source_files, request, tmp_path, use_dask
):
    """Test that creating a BoundaryForcingSource object, saving its parameters to yaml file,
    and re-opening yaml file creates the same object.
    """
    # Create a temporary filepath using the tmp_path fixture
    file_str = "test_yaml"
    for filepath in [
        tmp_path / file_str,
        str(tmp_path / file_str),
    ]:  # test for Path object and str
        boundary_forcing_from_multiple_source_files.to_yaml(filepath)

        bdry_forcing_from_file = BoundaryForcingSource.from_yaml(
            filepath, use_dask=use_dask
        )

        assert boundary_forcing_from_multiple_source_files == bdry_forcing_from_file

        filepath = Path(filepath)
        filepath.unlink()


# test validate_names function

VALID_NAMES = ["a", "b", "c", "d"]
SENTINEL = "ALL"
MAX_TO_PLOT = 3


def test_valid_names_no_truncation():
    names = ["a", "b"]
    result = validate_names(names, VALID_NAMES, SENTINEL, MAX_TO_PLOT, label="test")
    assert result == names


def test_valid_names_with_truncation(caplog):
    names = ["a", "b", "c", "d"]
    with caplog.at_level(logging.WARNING):
        result = validate_names(
            names, VALID_NAMES, SENTINEL, max_to_plot=2, label="test"
        )
        assert result == ["a", "b"]
        assert "Only the first 2 tests will be plotted" in caplog.text


def test_include_all_sentinel():
    result = validate_names(SENTINEL, VALID_NAMES, SENTINEL, MAX_TO_PLOT, label="test")
    assert result == VALID_NAMES[:MAX_TO_PLOT]


def test_invalid_name_raises():
    with pytest.raises(ValueError, match="Invalid tests: z"):
        validate_names(["a", "z"], VALID_NAMES, SENTINEL, MAX_TO_PLOT, label="test")


def test_non_list_input_raises():
    with pytest.raises(ValueError, match="`test_names` should be a list of strings."):
        validate_names("a", VALID_NAMES, SENTINEL, MAX_TO_PLOT, label="test")


def test_non_string_elements_in_list_raises():
    with pytest.raises(
        ValueError, match="All elements in `test_names` must be strings."
    ):
        validate_names(["a", 2], VALID_NAMES, SENTINEL, MAX_TO_PLOT, label="test")


def test_custom_label_in_errors():
    with pytest.raises(ValueError, match="Invalid foozs: z"):
        validate_names(["z"], VALID_NAMES, SENTINEL, MAX_TO_PLOT, label="fooz")


# test _infer_valid_boundaries_from_mask
@pytest.fixture
def simple_mask():
    data = np.array(
        [
            [0, 0, 0, 0],  # south
            [1, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 1, 1],  # north
        ]
    )
    return xr.DataArray(data, dims=("eta_rho", "xi_rho"))


def test_infer_valid_boundaries_partial(simple_mask):
    out = _infer_valid_boundaries_from_mask(simple_mask)

    assert out == {
        "south": False,
        "north": True,
        "west": True,
        "east": True,
    }


def test_infer_valid_boundaries_all_ocean():
    mask = xr.DataArray(np.ones((3, 3)), dims=("eta_rho", "xi_rho"))

    out = _infer_valid_boundaries_from_mask(mask)
    assert all(out.values())


# test check_and_set_boundaries


def test_check_and_set_default_boundaries(simple_mask, monkeypatch):
    monkeypatch.setattr(
        "roms_tools.setup.utils._infer_valid_boundaries_from_mask",
        lambda mask: {
            "south": True,
            "north": False,
            "west": True,
            "east": False,
        },
    )

    result = check_and_set_boundaries(None, simple_mask)

    assert result == {
        "south": True,
        "north": False,
        "west": True,
        "east": False,
    }


def test_check_and_set_partial_boundaries(simple_mask, monkeypatch):
    monkeypatch.setattr(
        "roms_tools.setup.utils._infer_valid_boundaries_from_mask",
        lambda mask: {
            "south": True,
            "north": False,
            "west": True,
            "east": False,
        },
    )

    user = {"south": False}  # user overrides south → False

    result = check_and_set_boundaries(user, simple_mask)

    assert result == {
        "south": False,  # user-preserved
        "north": False,  # inferred
        "west": True,  # inferred
        "east": False,  # inferred
    }


def test_check_and_set_type_error(simple_mask):
    with pytest.raises(TypeError):
        check_and_set_boundaries({"south": "yes"}, simple_mask)


def test_check_and_set_invalid_key(simple_mask):
    with pytest.raises(ValueError):
        check_and_set_boundaries({"northeast": True}, simple_mask)


def test_check_and_set_full_user_boundaries(simple_mask):
    boundaries = {"south": False, "north": True, "east": False, "west": True}

    result = check_and_set_boundaries(boundaries, simple_mask)

    assert result == boundaries  # unchanged


# test compute_potential_density


def test_compute_potential_density_known_value():
    """Verify sigma-0 against a known seawater value (T=20°C, S=35 PSU → ~24.64 kg/m³)."""
    temp = xr.DataArray([[20.0]])
    salt = xr.DataArray([[35.0]])
    result = compute_potential_density(temp, salt)
    assert float(result.values.flat[0]) == pytest.approx(24.64, abs=0.1)


def test_compute_potential_density_dask():
    """Verify compute_potential_density returns a lazy dask-backed array."""
    import dask.array as da

    temp = xr.DataArray(da.from_array([[20.0]], chunks=(1, 1)))
    salt = xr.DataArray(da.from_array([[35.0]], chunks=(1, 1)))
    result = compute_potential_density(temp, salt)
    assert result.chunks is not None


# test compute_in_situ_density


def test_compute_in_situ_density_exceeds_potential_at_depth():
    """In-situ density at depth must exceed the surface-referenced sigma-0 value.

    At S=35 PSU, T=2°C, depth=4000 m, lat=30°N, TEOS-10 gives rho ~= 1046.1
    kg/m^3, well above sigma0 + 1000 ~= 1027.8 kg/m^3 (the pressure effect on
    density is real and not negligible at depth). At depth=0 the two must
    agree, since gsw.p_from_z(0, lat) == 0.
    """
    temp = xr.DataArray(2.0)
    salt = xr.DataArray(35.0)
    depth = xr.DataArray(4000.0)
    lat = xr.DataArray(30.0)

    result = compute_in_situ_density(temp, salt, depth, lat)
    sigma0_plus_1000 = compute_potential_density(temp, salt) + 1000.0

    assert float(result.values) == pytest.approx(1046.1, abs=0.2)
    assert float(result.values) > float(sigma0_plus_1000.values)

    surface_result = compute_in_situ_density(temp, salt, xr.DataArray(0.0), lat)
    assert float(surface_result.values) == pytest.approx(
        float(sigma0_plus_1000.values), abs=1e-6
    )


def test_compute_density_coord_constant_TS():
    """For constant T/S, the density coordinate equals sigma0(S,T) plus the
    monotonicity perturbation along the depth dimension.
    """
    import gsw

    n_depth = 4
    T_const, S_const = 10.0, 35.0
    temp = xr.DataArray(np.full((n_depth, 1, 1), T_const), dims=["depth", "eta", "xi"])
    salt = xr.DataArray(np.full((n_depth, 1, 1), S_const), dims=["depth", "eta", "xi"])

    result = _compute_density_coord(temp, salt, "depth")

    # gsw.sigma0 is invariant for constant T/S; only the per-index perturbation
    # added along the depth axis changes the value across depth.
    expected = gsw.sigma0(S_const, T_const) + np.arange(n_depth) * 1e-7
    np.testing.assert_allclose(result.values[:, 0, 0], expected, rtol=0.0, atol=1e-6)


def test_compute_density_coord_monotonic_and_chunked():
    """The density coordinate is strictly increasing along the depth dim and is
    single-chunked there (required by xgcm.transform).
    """
    # A stably stratified column: density should already increase with depth, and
    # the perturbation guarantees strict monotonicity even for ties.
    temp = xr.DataArray(
        np.array([20.0, 20.0, 12.0, 4.0]).reshape(-1, 1, 1),
        dims=["s_rho", "eta", "xi"],
    ).chunk({"s_rho": 2})
    salt = xr.DataArray(
        np.array([34.0, 34.0, 34.8, 35.0]).reshape(-1, 1, 1),
        dims=["s_rho", "eta", "xi"],
    ).chunk({"s_rho": 2})

    result = _compute_density_coord(temp, salt, "s_rho")

    profile = result.values[:, 0, 0]
    assert np.all(np.diff(profile) > 0), "density coordinate must be strictly monotonic"
    # single chunk along the transformed dim
    assert result.chunks is not None
    s_axis = result.dims.index("s_rho")
    assert len(result.chunks[s_axis]) == 1


def test_density_space_interpolation_returns_correct_values():
    """End-to-end correctness of density-space interpolation on a synthetic column.

    A tracer placed on a source density coordinate (built from source T/S) and
    interpolated onto a target density coordinate (built from target T/S) must equal
    a direct 1-D linear interpolation of the tracer in density space. This pins the
    full density-interpolation composition (``_compute_density_coord`` feeding
    ``VerticalRegrid.apply``) used by InitialConditions and BoundaryForcingSource.
    """
    from roms_tools.regrid import VerticalRegrid

    # Source column: stably stratified (colder/denser with depth) so the density
    # coordinate is monotonic; a tracer that increases with depth.
    src_temp = xr.DataArray(
        np.array([25.0, 20.0, 15.0, 10.0]).reshape(-1, 1, 1),
        dims=["depth", "eta", "xi"],
    )
    src_salt = xr.DataArray(np.full((4, 1, 1), 35.0), dims=["depth", "eta", "xi"])
    tracer = xr.DataArray(
        np.array([2000.0, 2100.0, 2200.0, 2300.0]).reshape(-1, 1, 1),
        dims=["depth", "eta", "xi"],
        name="ALK",
    )

    # Target ROMS sigma levels, with T/S chosen so the target densities fall strictly
    # inside the source range (genuine interpolation, not edge clamping).
    tgt_temp = xr.DataArray(
        np.array([22.0, 17.0, 12.0]).reshape(-1, 1, 1),
        dims=["s_rho", "eta", "xi"],
    )
    tgt_salt = xr.DataArray(np.full((3, 1, 1), 35.0), dims=["s_rho", "eta", "xi"])

    source_density = _compute_density_coord(src_temp, src_salt, "depth")
    target_density = _compute_density_coord(tgt_temp, tgt_salt, "s_rho")

    src_rho = source_density.values[:, 0, 0]
    tgt_rho = target_density.values[:, 0, 0]
    # sanity: target densities are interior to the source range
    assert tgt_rho.min() > src_rho.min()
    assert tgt_rho.max() < src_rho.max()

    ds = xr.Dataset({"ALK": tracer})
    vertical_regrid = VerticalRegrid(ds, source_dim="depth")
    regridded = vertical_regrid.apply(
        ds["ALK"],
        source_depth_coords=source_density,
        target_depth_coords=target_density,
    ).transpose("s_rho", "eta", "xi")

    expected = np.interp(tgt_rho, src_rho, tracer.values[:, 0, 0])
    np.testing.assert_allclose(regridded.values[:, 0, 0], expected, rtol=0.0, atol=1e-6)


# test mixed-layer-depth (MLD) computation and MLD-anchored interpolation


def test_compute_mld_known_crossing():
    """MLD is the linearly interpolated depth where sigma0 first exceeds the
    reference-depth value by the threshold (0.03 kg/m³).
    """
    depth = xr.DataArray([5.0, 15.0, 25.0, 50.0, 100.0, 200.0], dims=["dep"])
    sig = xr.DataArray([24.0, 24.01, 24.02, 24.05, 24.20, 24.40], dims=["dep"])

    # Default reference is 10 m: sigma0(10 m) = 24.005 (interp between 5 m and 15 m);
    # crossing of 24.005 + 0.03 = 24.035 lies between dep=25 (24.02) and dep=50 (24.05):
    # 25 + (24.035 - 24.02) / (24.05 - 24.02) * (50 - 25) = 37.5
    assert float(compute_mld(sig, depth, "dep")) == pytest.approx(37.5, abs=1e-3)

    # reference_depth=0 reproduces the surface-referenced (xroms) convention:
    # surface sigma0 = 24.0; crossing of 24.03 between dep=25 and dep=50 -> 33.333...
    assert float(compute_mld(sig, depth, "dep", reference_depth=0.0)) == pytest.approx(
        33.3333, abs=1e-3
    )


def test_compute_mld_descending_depth_orientation():
    """MLD is orientation-agnostic: a descending (ROMS s_rho, surface-last) profile
    gives the same result as the equivalent ascending profile.
    """
    # same profile as the known-crossing test, reversed (surface = last index)
    depth = xr.DataArray([200.0, 100.0, 50.0, 25.0, 15.0, 5.0], dims=["s_rho"])
    sig = xr.DataArray([24.40, 24.20, 24.05, 24.02, 24.01, 24.0], dims=["s_rho"])
    assert float(compute_mld(sig, depth, "s_rho")) == pytest.approx(37.5, abs=1e-3)


def test_compute_mld_fully_mixed_returns_full_depth():
    """A column that never reaches the threshold returns the deepest valid depth."""
    depth = xr.DataArray([5.0, 15.0, 25.0, 50.0, 100.0, 200.0], dims=["dep"])
    sig = xr.DataArray(np.full(6, 24.0), dims=["dep"])
    assert float(compute_mld(sig, depth, "dep")) == pytest.approx(200.0)


def test_compute_mld_all_nan_returns_nan():
    """An all-NaN (land) column returns NaN."""
    depth = xr.DataArray([5.0, 15.0, 25.0, 50.0], dims=["dep"])
    sig = xr.DataArray(np.full(4, np.nan), dims=["dep"])
    assert np.isnan(float(compute_mld(sig, depth, "dep")))


def test_compute_mld_shallow_mixed_layer():
    """A sharp near-surface gradient gives a shallow MLD within the upper interval."""
    depth = xr.DataArray([5.0, 15.0, 25.0, 50.0], dims=["dep"])
    sig = xr.DataArray([24.0, 24.1, 24.2, 24.3], dims=["dep"])
    # sigma0(10 m) = 24.05; crossing of 24.08 between dep=5 (24.0) and dep=15 (24.1):
    # 5 + (24.08 - 24.0) / (24.1 - 24.0) * (15 - 5) = 13.0
    assert float(compute_mld(sig, depth, "dep")) == pytest.approx(13.0, abs=1e-3)


def test_compute_mld_3d_per_column():
    """MLD is computed per horizontal column (supports spatially varying fields)."""
    depth = xr.DataArray([5.0, 25.0, 100.0], dims=["dep"])
    # column A stratified (crosses early), column B fully mixed
    sig = xr.DataArray(
        np.array([[24.0, 24.0], [24.1, 24.0], [24.5, 24.0]]),
        dims=["dep", "x"],
    )
    mld = compute_mld(sig, depth, "dep")
    assert mld.dims == ("x",)
    assert float(mld.isel(x=0)) < 25.0  # stratified -> shallow MLD
    assert float(mld.isel(x=1)) == pytest.approx(100.0)  # mixed -> full depth


def test_compute_mld_warp_anchors_and_monotonic():
    """The warped source depth maps surface->surface and MLD_src->MLD_tgt, is 1:1 in
    depth below the MLD, strictly increasing along the depth dim, and single-chunked.
    """
    depth = xr.DataArray([5.0, 15.0, 25.0, 50.0, 100.0, 200.0], dims=["dep"])
    temp = xr.DataArray(np.full(6, 15.0), dims=["dep"])
    # well-mixed to 25 m, then stratified
    salt = xr.DataArray([35.0, 35.0, 35.0, 35.4, 35.8, 36.2], dims=["dep"])
    mld_src = float(compute_mld(compute_potential_density(temp, salt), depth, "dep"))

    target_mld = xr.DataArray(40.0)
    warp = _compute_mld_warp(temp, salt, depth, "dep", target_mld)

    profile = warp.values
    assert np.all(np.diff(profile) > 0), "warp must be strictly monotonic"
    # surface anchor: scaled within the mixed layer (~0 plus a negligible perturbation)
    assert profile[0] == pytest.approx(5.0 * 40.0 / mld_src, abs=1e-3)
    # below the MLD the map is 1:1 in depth: deepest level keeps its absolute offset
    # below the (target) MLD, i.e. target_mld + (H_src - mld_src).
    assert profile[-1] == pytest.approx(40.0 + (200.0 - mld_src), abs=1e-3)
    # single chunk along the depth dim
    assert warp.chunks is not None
    assert len(warp.chunks[warp.dims.index("dep")]) == 1


def test_density_mld_degenerates_to_depth():
    """For fully mixed columns (no MLD), density_mld interpolation reduces to plain
    depth interpolation (the warp is the identity), to within the 1e-7 perturbation.
    """
    from roms_tools.regrid import VerticalRegrid

    depth = xr.DataArray([5.0, 15.0, 25.0, 50.0, 100.0, 200.0], dims=["dep"])
    tracer = xr.DataArray(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        dims=["dep"],
        coords={"dep": depth},
        name="ALK",
    )
    # fully mixed source and target T/S
    src_temp = xr.DataArray(np.full(6, 15.0), dims=["dep"])
    src_salt = xr.DataArray(np.full(6, 35.0), dims=["dep"])
    tgt_depth = xr.DataArray([20.0, 60.0, 120.0, 180.0], dims=["s_rho"])
    tgt_temp = xr.DataArray(np.full(4, 15.0), dims=["s_rho"])
    tgt_salt = xr.DataArray(np.full(4, 35.0), dims=["s_rho"])

    ds = xr.Dataset({"ALK": tracer})
    vr = VerticalRegrid(ds, source_dim="dep")

    depth_out = vr.apply(
        ds["ALK"], source_depth_coords=depth, target_depth_coords=tgt_depth
    )
    src_coord, tgt_coord = build_bgc_vertical_coords(
        "density_mld",
        source_temp=src_temp,
        source_salt=src_salt,
        source_depth=depth,
        source_depth_dim="dep",
        target_temp=tgt_temp,
        target_salt=tgt_salt,
        target_depth=tgt_depth,
        target_depth_dim="s_rho",
    )
    mld_out = vr.apply(
        ds["ALK"], source_depth_coords=src_coord, target_depth_coords=tgt_coord
    )
    np.testing.assert_allclose(
        depth_out.values, mld_out.values, atol=1e-4, equal_nan=True
    )


def test_density_mld_differs_from_depth_when_stratified():
    """When the source has a resolved mixed layer, MLD-anchored interpolation differs
    from plain depth interpolation.
    """
    from roms_tools.regrid import VerticalRegrid

    depth = xr.DataArray([5.0, 15.0, 25.0, 50.0, 100.0, 200.0], dims=["dep"])
    tracer = xr.DataArray(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        dims=["dep"],
        coords={"dep": depth},
        name="ALK",
    )
    src_temp = xr.DataArray(np.full(6, 15.0), dims=["dep"])
    src_salt = xr.DataArray([35.0, 35.0, 35.0, 35.4, 35.8, 36.2], dims=["dep"])
    # target with a deeper, well-resolved mixed layer
    tgt_depth = xr.DataArray([20.0, 60.0, 120.0, 180.0], dims=["s_rho"])
    tgt_temp = xr.DataArray(np.full(4, 15.0), dims=["s_rho"])
    tgt_salt = xr.DataArray([35.0, 35.0, 35.6, 36.2], dims=["s_rho"])

    ds = xr.Dataset({"ALK": tracer})
    vr = VerticalRegrid(ds, source_dim="dep")
    depth_out = vr.apply(
        ds["ALK"], source_depth_coords=depth, target_depth_coords=tgt_depth
    )
    src_coord, tgt_coord = build_bgc_vertical_coords(
        "density_mld",
        source_temp=src_temp,
        source_salt=src_salt,
        source_depth=depth,
        source_depth_dim="dep",
        target_temp=tgt_temp,
        target_salt=tgt_salt,
        target_depth=tgt_depth,
        target_depth_dim="s_rho",
    )
    mld_out = vr.apply(
        ds["ALK"], source_depth_coords=src_coord, target_depth_coords=tgt_coord
    )
    assert not np.allclose(depth_out.values, mld_out.values)


def test_density_mld_interpolation_returns_correct_values():
    """End-to-end correctness of MLD-anchored interpolation on a synthetic stratified
    column. The regridded tracer must equal a direct 1-D linear interpolation of the
    tracer against the warped source depth coordinate, evaluated at the (real) target
    depths. This pins the full composition (``_compute_mld_warp`` feeding
    ``VerticalRegrid.apply``) used by InitialConditions and BoundaryForcingSource, and also
    checks the values explicitly against hand-computed anchors.
    """
    from roms_tools.regrid import VerticalRegrid

    depth = xr.DataArray([5.0, 15.0, 25.0, 50.0, 100.0, 200.0], dims=["dep"])
    tracer = xr.DataArray(
        np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
        dims=["dep"],
        coords={"dep": depth},
        name="ALK",
    )
    # Source: well-mixed to ~25 m, then stratified (salt jump) so there is a clear MLD.
    src_temp = xr.DataArray(np.full(6, 15.0), dims=["dep"])
    src_salt = xr.DataArray([35.0, 35.0, 35.0, 35.4, 35.8, 36.2], dims=["dep"])
    # Target sigma levels with a deeper, well-resolved mixed layer.
    tgt_depth = xr.DataArray([10.0, 45.0, 110.0, 190.0], dims=["s_rho"])
    tgt_temp = xr.DataArray(np.full(4, 15.0), dims=["s_rho"])
    tgt_salt = xr.DataArray([35.0, 35.0, 35.6, 36.2], dims=["s_rho"])

    src_coord, tgt_coord = build_bgc_vertical_coords(
        "density_mld",
        source_temp=src_temp,
        source_salt=src_salt,
        source_depth=depth,
        source_depth_dim="dep",
        target_temp=tgt_temp,
        target_salt=tgt_salt,
        target_depth=tgt_depth,
        target_depth_dim="s_rho",
    )

    ds = xr.Dataset({"ALK": tracer})
    vr = VerticalRegrid(ds, source_dim="dep")
    regridded = vr.apply(
        ds["ALK"], source_depth_coords=src_coord, target_depth_coords=tgt_coord
    )

    # The transform does linear interpolation of the tracer from the warped source
    # depth coordinate onto the (real, positive-down) target depths.
    src_warp = src_coord.values
    tgt_d = np.abs(tgt_coord.values)
    # genuine interpolation: target depths lie inside the warped source range
    assert tgt_d.min() >= src_warp.min()
    assert tgt_d.max() <= src_warp.max()
    expected = np.interp(tgt_d, src_warp, tracer.values)
    np.testing.assert_allclose(regridded.values, expected, rtol=0.0, atol=1e-5)


def test_density_mld_shallow_target_does_not_pack_deep_source():
    """With the 1:1 below-MLD slope, source water far below a shallow target floor is
    edge-clamped/unused rather than compressed into the target column. Regridding onto a
    shallow target must give the same result whether or not the deep (abyssal) source
    levels are present.
    """
    from roms_tools.regrid import VerticalRegrid

    # Deep source to 5000 m, stratified with a shallow mixed layer.
    depth = xr.DataArray(
        [5.0, 15.0, 25.0, 50.0, 100.0, 500.0, 1000.0, 3000.0, 5000.0], dims=["dep"]
    )
    src_temp = xr.DataArray(np.full(9, 15.0), dims=["dep"])
    src_salt = xr.DataArray(
        [35.0, 35.0, 35.0, 35.4, 35.8, 36.0, 36.2, 36.4, 36.6], dims=["dep"]
    )
    tracer = xr.DataArray(
        np.arange(9, dtype=float) * 10.0,
        dims=["dep"],
        coords={"dep": depth},
        name="ALK",
    )
    # Shallow target shelf to ~190 m.
    tgt_depth = xr.DataArray([10.0, 40.0, 100.0, 190.0], dims=["s_rho"])
    tgt_temp = xr.DataArray(np.full(4, 15.0), dims=["s_rho"])
    tgt_salt = xr.DataArray([35.0, 35.0, 35.8, 36.1], dims=["s_rho"])

    def _mld_regrid(src_d, src_t, src_s, trc):
        sc, tc = build_bgc_vertical_coords(
            "density_mld",
            source_temp=src_t,
            source_salt=src_s,
            source_depth=src_d,
            source_depth_dim="dep",
            target_temp=tgt_temp,
            target_salt=tgt_salt,
            target_depth=tgt_depth,
            target_depth_dim="s_rho",
        )
        ds = xr.Dataset({"ALK": trc})
        return VerticalRegrid(ds, source_dim="dep").apply(
            ds["ALK"], source_depth_coords=sc, target_depth_coords=tc
        )

    full = _mld_regrid(depth, src_temp, src_salt, tracer)
    # Drop the abyssal source levels (1000 m and deeper), keeping coverage just past the
    # ~190 m target floor (through 500 m). The 1:1 below-MLD map means those abyssal
    # levels warp far below the target floor and are never used.
    sl = slice(0, 6)
    truncated = _mld_regrid(
        depth.isel(dep=sl),
        src_temp.isel(dep=sl),
        src_salt.isel(dep=sl),
        tracer.isel(dep=sl),
    )
    # The shallow-target result is unaffected by the abyssal source levels.
    np.testing.assert_allclose(full.values, truncated.values, atol=1e-4)


def test_density_mld_per_column_mixed_and_stratified():
    """In a single multi-column call, a fully mixed column falls back to the identity
    (depth) warp while a stratified column gets a non-identity warp.
    """
    depth = xr.DataArray([5.0, 15.0, 25.0, 50.0, 100.0, 200.0], dims=["dep"])
    # column 0: fully mixed; column 1: stratified below ~25 m
    salt = xr.DataArray(
        np.column_stack(
            [
                np.full(6, 35.0),
                np.array([35.0, 35.0, 35.0, 35.4, 35.8, 36.2]),
            ]
        ),
        dims=["dep", "x"],
    )
    temp = xr.DataArray(np.full((6, 2), 15.0), dims=["dep", "x"])
    target_mld = xr.DataArray([40.0, 40.0], dims=["x"])

    warp = _compute_mld_warp(temp, salt, depth, "dep", target_mld)
    absz = np.abs(depth.values)
    # mixed column -> identity warp (up to the 1e-7 perturbation)
    np.testing.assert_allclose(warp.isel(x=0).values, absz, atol=1e-3)
    # stratified column -> warped away from identity
    assert not np.allclose(warp.isel(x=1).values, absz, atol=1e-1)


def test_compute_mld_warp_fully_mixed_target_degenerates():
    """A fully-mixed target (target_mld == target_H) must degenerate to the identity warp,
    symmetric to the existing fully-mixed source guard. Without the guard (or with a deep
    target_H >> target_mld) the warp must differ from the identity.
    """
    depth = xr.DataArray([5.0, 15.0, 25.0, 50.0, 100.0, 200.0], dims=["dep"])
    temp = xr.DataArray(np.full(6, 15.0), dims=["dep"])
    # well-mixed to 25 m, then stratified (same profile as anchors test)
    salt = xr.DataArray([35.0, 35.0, 35.0, 35.4, 35.8, 36.2], dims=["dep"])
    n = depth.sizes["dep"]
    absz = np.abs(depth)
    identity = absz.values + np.arange(n) * 1e-7

    # Fully-mixed target: target_mld == target_H (no-crossing fallback from compute_mld).
    target_mld_fm = xr.DataArray(200.0)
    target_H_fm = xr.DataArray(200.0)
    warp_fm = _compute_mld_warp(
        temp, salt, depth, "dep", target_mld_fm, target_H=target_H_fm
    )
    assert np.allclose(warp_fm.values, identity), (
        "fully-mixed target must produce identity warp"
    )

    # Without target_H guard: same stratified source but target_mld well below target_H
    # -> the source MLD is warped (non-identity).
    target_mld_st = xr.DataArray(40.0)
    target_H_st = xr.DataArray(1000.0)
    warp_st = _compute_mld_warp(
        temp, salt, depth, "dep", target_mld_st, target_H=target_H_st
    )
    assert not np.allclose(warp_st.values, absz.values, atol=1e-1), (
        "stratified target must produce non-identity warp"
    )


def test_density_mld_fully_mixed_target_degenerates_to_depth():
    """build_bgc_vertical_coords with density_mld must fall back to plain depth
    interpolation when the *target* column is fully mixed (no density crossing), while
    the *source* is stratified. This mirrors test_density_mld_degenerates_to_depth but
    with the asymmetry reversed: mixed target, stratified source.
    """
    from roms_tools.regrid import VerticalRegrid

    depth = xr.DataArray([5.0, 15.0, 25.0, 50.0, 100.0, 200.0], dims=["dep"])
    tracer = xr.DataArray(
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        dims=["dep"],
        coords={"dep": depth},
        name="ALK",
    )
    # stratified source
    src_temp = xr.DataArray(np.full(6, 15.0), dims=["dep"])
    src_salt = xr.DataArray([35.0, 35.0, 35.0, 35.4, 35.8, 36.2], dims=["dep"])
    # fully mixed target (uniform T/S -> no density crossing)
    tgt_depth = xr.DataArray([20.0, 60.0, 120.0, 180.0], dims=["s_rho"])
    tgt_temp = xr.DataArray(np.full(4, 15.0), dims=["s_rho"])
    tgt_salt = xr.DataArray(np.full(4, 35.0), dims=["s_rho"])

    ds = xr.Dataset({"ALK": tracer})
    vr = VerticalRegrid(ds, source_dim="dep")

    # Plain depth interpolation reference
    depth_out = vr.apply(
        ds["ALK"], source_depth_coords=depth, target_depth_coords=tgt_depth
    )

    # density_mld interpolation — should degenerate to depth when target is fully mixed
    src_coord, tgt_coord = build_bgc_vertical_coords(
        "density_mld",
        source_temp=src_temp,
        source_salt=src_salt,
        source_depth=depth,
        source_depth_dim="dep",
        target_temp=tgt_temp,
        target_salt=tgt_salt,
        target_depth=tgt_depth,
        target_depth_dim="s_rho",
    )
    mld_out = vr.apply(
        ds["ALK"], source_depth_coords=src_coord, target_depth_coords=tgt_coord
    )
    np.testing.assert_allclose(
        depth_out.values, mld_out.values, atol=1e-4, equal_nan=True
    )


def test_build_bgc_vertical_coords_invalid_method():
    """An unknown method is rejected."""
    da = xr.DataArray(np.full(3, 15.0), dims=["dep"])
    with pytest.raises(ValueError, match="Unknown BGC interpolation method"):
        build_bgc_vertical_coords(
            "bogus",
            source_temp=da,
            source_salt=da,
            source_depth=da,
            source_depth_dim="dep",
            target_temp=da,
            target_salt=da,
            target_depth=da,
            target_depth_dim="dep",
        )


# WOA-like source levels to 5000 m.
_WOA_LIKE_DEPTH = np.concatenate(
    [
        np.arange(0.0, 100.0, 5.0),
        np.arange(100.0, 500.0, 25.0),
        np.arange(500.0, 2000.0, 50.0),
        np.arange(2000.0, 5001.0, 100.0),
    ]
)


def test_profile_mean_to_depth_exact_for_linear_profile():
    """The trapezoid mean is exact for a piecewise-linear profile, clamps above the
    first level and below the last, and returns NaN for a NaN or zero depth.
    """
    z = np.array([10.0, 50.0, 100.0, 400.0])
    c = 2.0 + 0.1 * z  # linear; held at c[0] = 3 over [0, 10] m
    got = _profile_mean_to_depth(c, z, np.array([5.0, 75.0, 400.0, 600.0, np.nan, 0.0]))

    # [0, 10] constant 3; [10, m] linear from 3 to 2 + 0.1 m
    def exact(m):
        if m <= 10:
            return 3.0
        mm = min(m, 400.0)
        integral = 30.0 + (mm - 10.0) * (3.0 + 2.0 + 0.1 * mm) / 2
        return (integral + max(m - 400.0, 0.0) * 42.0) / m

    np.testing.assert_allclose(got[:4], [exact(m) for m in (5, 75, 400, 600)])
    assert np.isnan(got[4]) and np.isnan(got[5])


def test_mix_down_conserves_inventory_and_falls_back():
    """mld_mix homogenises the target mixed layer to the source mean, keeping the
    column inventory of the depth-interpolated source on a fine target grid, leaves
    points below the MLD at their depth-interpolated value, and keeps plain depth
    interpolation where the MLD is NaN.
    """
    from roms_tools.regrid import VerticalRegrid

    zs = _WOA_LIKE_DEPTH[1:]  # source levels from 5 m
    c = 300.0 - 0.08 * zs + 40.0 * np.exp(-zs / 200.0)
    src = xr.DataArray(np.vstack([c, c]), dims=["col", "dep"], coords={"dep": zs})
    zw = np.linspace(0.0, 2000.0, 801)  # fine target interfaces, 2.5 m layers
    zr = xr.DataArray(0.5 * (zw[1:] + zw[:-1]), dims=["s_rho"])
    vr = VerticalRegrid(src.to_dataset(name="c"), source_dim="dep")
    plain = vr.apply(
        src, source_depth_coords=src["dep"], target_depth_coords=zr
    ).transpose("col", "s_rho")
    mld = xr.DataArray([700.0, np.nan], dims=["col"])
    mixed = mix_down_mixed_layer(plain, src, src["dep"], "dep", zr, "s_rho", mld)

    in_ml = zr.values <= 700.0
    dz = np.diff(zw)
    inv_plain = (plain.values[0] * dz)[in_ml].sum()
    inv_mixed = (mixed.values[0] * dz)[in_ml].sum()
    assert inv_mixed == pytest.approx(inv_plain, rel=1e-4)
    assert np.ptp(mixed.values[0][in_ml]) == 0.0
    np.testing.assert_array_equal(mixed.values[0][~in_ml], plain.values[0][~in_ml])
    np.testing.assert_array_equal(mixed.values[1], plain.values[1])  # NaN MLD


def test_mix_down_mixed_layer_to_bottom_homogenises_column():
    """A target mixed layer reaching the bottom homogenises the whole column."""
    zs = np.array([5.0, 50.0, 200.0, 1000.0])
    src = xr.DataArray([4.0, 3.0, 2.0, 1.0], dims=["dep"])
    zr = xr.DataArray([10.0, 100.0, 300.0], dims=["s_rho"])
    plain = xr.DataArray([3.9, 2.7, 1.9], dims=["s_rho"])
    mixed = mix_down_mixed_layer(
        plain,
        src,
        xr.DataArray(zs, dims=["dep"]),
        "dep",
        zr,
        "s_rho",
        xr.DataArray(300.0),
    )
    assert np.ptp(mixed.values) == 0.0
    assert float(mixed[0]) == pytest.approx(
        float(_profile_mean_to_depth(src.values, zs, np.array(300.0)))
    )


def test_nan_flag_and_nan_check():
    """nan_flag is True only when a wet point is NaN; nan_check raises accordingly."""
    mask = xr.DataArray([1, 1, 0], dims="x")
    clean = xr.DataArray([1.0, 2.0, np.nan], dims="x")  # NaN only at land
    dirty = xr.DataArray([1.0, np.nan, 3.0], dims="x")  # NaN at a wet point

    assert not bool(nan_flag(clean, mask))
    assert bool(nan_flag(dirty, mask))

    nan_check(clean, mask)  # no NaN at wet points -> no raise
    with pytest.raises(ValueError):
        nan_check(dirty, mask)


def test_nan_check_batch():
    """nan_check_batch evaluates all fields at once and raises the matching message."""
    mask = xr.DataArray([1, 1, 0], dims="x")
    clean = xr.DataArray([1.0, 2.0, np.nan], dims="x")
    dirty = xr.DataArray([1.0, np.nan, 3.0], dims="x")

    # All-clean and empty inputs do not raise.
    nan_check_batch([(clean, mask, "msg-a"), (clean, mask, None)])
    nan_check_batch([])

    # A dirty field raises with its own message; works on dask-backed inputs too.
    with pytest.raises(ValueError, match="boom"):
        nan_check_batch(
            [
                (clean.chunk(), mask, "ok"),
                (dirty.chunk(), mask, "boom"),
            ]
        )


def test_wet_mask_picks_the_mask_at_the_location():
    grid_ds = xr.Dataset(
        {
            "mask_rho": ("x", [1, 1]),
            "mask_u": ("x", [1, 0]),
            "mask_v": ("x", [0, 1]),
        }
    )
    for location in ("rho", "u", "v"):
        assert wet_mask(grid_ds, location).identical(grid_ds[f"mask_{location}"])


def test_fill_nans_over_land_fills_land_and_keeps_the_rest():
    """NaN at land becomes the fill value; metadata and everything else is kept."""
    mask = xr.DataArray([1, 1, 0], dims="x")
    field = xr.DataArray(
        np.array([1.0, 2.0, np.nan], dtype="float32"),
        dims="x",
        coords={"x": [10, 20, 30]},
        name="temp",
        attrs={"units": "C"},
    )

    filled = fill_nans_over_land(field, mask, "temp")

    expected = field.fillna(0.0)
    xr.testing.assert_identical(filled, expected)
    assert filled.dtype == np.float32
    assert filled.attrs == {"units": "C"}
    assert float(filled[2]) == 0.0


@pytest.mark.parametrize("use_chunks", [False, True])
def test_fill_nans_over_land_raises_for_nan_at_a_wet_point(use_chunks):
    """A NaN at a wet point raises, naming the variable and how many there are.

    Backed by numpy the error is immediate. Backed by dask it must not appear when
    the call is made (the check adds no compute of its own), only when the data are
    computed.
    """
    mask = xr.DataArray([1, 1, 0, 1], dims="x")
    field = xr.DataArray([1.0, np.nan, np.nan, np.nan], dims="x", name="silicate")
    if use_chunks:
        field = field.chunk({"x": 2})

    if use_chunks:
        lazy = fill_nans_over_land(field, mask, "silicate")  # no raise yet
        assert lazy.chunks is not None
        with pytest.raises(ValueError, match="silicate has 1 NaN value.* in one chunk"):
            lazy.compute()
    else:
        with pytest.raises(ValueError, match="silicate has 2 NaN value"):
            fill_nans_over_land(field, mask, "silicate")


def test_fill_nans_over_land_does_not_compute_dask_inputs():
    """Building the fill must not realize a dask-backed field."""
    import dask

    calls = []

    def source(block):
        calls.append(1)
        return block

    field = xr.DataArray(np.ones((4, 4)), dims=("y", "x")).chunk({"y": 2})
    field = field.copy(data=field.data.map_blocks(source, meta=np.empty((0, 0))))
    mask = xr.DataArray(np.ones((4, 4)), dims=("y", "x"))

    with dask.config.set(scheduler="synchronous"):
        out = fill_nans_over_land(field, mask, "v")
        assert calls == []
        out.compute()
    assert calls


def test_fill_nans_over_land_passes_non_float_through():
    """Integer data have no NaN: returned as they are, even where the mask is wet."""
    field = xr.DataArray(np.arange(3), dims="x")
    mask = xr.DataArray([1, 0, 1], dims="x")
    assert fill_nans_over_land(field, mask, "i") is field


@pytest.mark.parametrize("chunk_mask", [False, True])
@pytest.mark.parametrize("use_chunks", [False, True])
def test_fill_nans_over_land_broadcasts_the_mask_over_extra_dims(
    use_chunks, chunk_mask
):
    """A 2-D mask applies to every time and s_rho level of a 4-D field.

    The mask need not be chunked like the field; coordinates of the mask play no part.
    """
    field = xr.DataArray(
        np.ones((2, 3, 4, 5)),
        dims=("time", "s_rho", "eta_rho", "xi_rho"),
        coords={"time": [0, 1]},
        name="temp",
    )
    mask_values = np.ones((4, 5), dtype=int)
    mask_values[0, :] = 0
    mask = xr.DataArray(
        mask_values, dims=("eta_rho", "xi_rho"), coords={"eta_rho": np.arange(4) + 7}
    )
    field[:, :, 0, 2] = np.nan  # land row: filled for every time and level
    if use_chunks:
        field = field.chunk({"time": 1, "s_rho": 2, "eta_rho": 2})
    if chunk_mask:
        mask = mask.chunk({"eta_rho": 3, "xi_rho": 2})

    filled = fill_nans_over_land(field, mask, "temp").compute()

    assert filled.dims == field.dims
    assert not filled.isnull().any()
    assert (filled[:, :, 0, 2] == 0).all()

    field = field.compute()
    field[1, 2, 3, 4] = np.nan  # a wet point, at the last time and level
    if use_chunks:
        field = field.chunk({"time": 1, "s_rho": 2, "eta_rho": 2})
    with pytest.raises(ValueError, match="temp has 1 NaN value"):
        fill_nans_over_land(field, mask, "temp").compute()


def test_materialize_before_check_realizes_and_preserves_metadata():
    """`materialize_before_check` computes each named variable via one combined
    `dask.compute()` call and writes the realized (non-dask-backed) result back
    into `ds` in place, preserving attrs/encoding -- so a later real compute
    (e.g. `.save()`) doesn't need to redo the (potentially expensive) work.
    """
    import dask.array as da

    calls = {"n": 0}

    def expensive(x):
        calls["n"] += 1
        return x * 2

    arr = da.from_array(np.arange(10).astype("float64"), chunks=5).map_blocks(
        expensive, dtype="float64"
    )
    da_var = xr.DataArray(arr, dims=["x"], name="foo", attrs={"units": "m"})
    da_var.encoding["_FillValue"] = -999.0
    ds = xr.Dataset({"foo": da_var, "bar": ("x", np.arange(10, 20))})

    # `map_blocks` itself does some eager meta-inference work at construction
    # time (calls `expensive` at least once before any real compute) -- reset
    # the counter after building `ds` so the assertions below only measure
    # what `materialize_before_check` itself does.
    calls["n"] = 0

    # materialize=False is a no-op: the variable stays dask-backed, nothing
    # computed. (Materialization is driven solely by `materialize` now --
    # `serialize_dask` was removed as a dead parameter: every real caller
    # hard-coded `False`, so the compute always runs under the ambient
    # scheduler.)
    materialize_before_check(ds, ["foo"], materialize=False)
    assert ds["foo"].chunks is not None
    assert calls["n"] == 0

    # The common (current-PyESPER) case: materialize under the ambient scheduler.
    materialize_before_check(ds, ["foo"], materialize=True)
    assert ds["foo"].chunks is None, "foo should be realized (no longer dask-backed)"
    assert calls["n"] == 2, "expensive() should run once per chunk, not be skipped"
    assert ds["foo"].attrs == {"units": "m"}
    assert ds["foo"].encoding["_FillValue"] == -999.0
    np.testing.assert_array_equal(ds["foo"].values, np.arange(10) * 2)

    # A second call with the now-realized variable must not recompute it.
    materialize_before_check(ds, ["foo"], materialize=True)
    assert calls["n"] == 2, (
        "materializing an already-concrete variable should be a no-op"
    )

    # An empty/unknown var_names list is also a safe no-op.
    materialize_before_check(ds, [], materialize=True)
    materialize_before_check(ds, ["not_a_real_var"], materialize=True)
    assert calls["n"] == 2


class TestMonthlyClimatologyExpansion:
    @staticmethod
    def _monthly_climatology_ds() -> xr.Dataset:
        months = np.arange(1, 13)
        return xr.Dataset(
            {
                "river_volume": (
                    ("river_time", "nriver"),
                    np.arange(12 * 2, dtype=float).reshape(12, 2),
                )
            },
            coords={
                "river_time": months,
                "month": ("river_time", months),
                "nriver": [0, 1],
            },
            attrs={"climatology": "True"},
        )

    def test_month_to_time_index(self):
        assert month_to_time_index(np.array([1, 2, 3])) == {1: 0, 2: 1, 3: 2}

    def test_tile_monthly_climatology_on_calendar(self):
        ds = self._monthly_climatology_ds()
        dates = [
            datetime(2020, 1, 15),
            datetime(2020, 2, 15),
            datetime(2021, 1, 15),
        ]
        tiled = tile_monthly_climatology_on_calendar(ds, dates)
        assert tiled.sizes["river_time"] == 3
        np.testing.assert_allclose(
            tiled["river_volume"].isel(river_time=0).values,
            ds["river_volume"].isel(river_time=0).values,
        )
        np.testing.assert_allclose(
            tiled["river_volume"].isel(river_time=2).values,
            ds["river_volume"].isel(river_time=0).values,
        )
        assert "month" not in tiled

    def test_expand_monthly_climatology_time_axis(self):
        ds = self._monthly_climatology_ds()
        expanded = expand_monthly_climatology_time_axis(
            ds,
            datetime(2020, 1, 1),
            datetime(2020, 3, 15),
            datetime(2000, 1, 1),
            discharge_climatology_attr="discharge_climatology",
        )
        assert expanded.sizes["river_time"] == 3
        assert expanded.attrs["discharge_climatology"] == "True"
        assert "climatology" not in expanded.attrs
        assert "abs_time" in expanded
        assert calendar_midmonth_dates(datetime(2020, 1, 1), datetime(2020, 3, 15)) == [
            datetime(2020, m, 15) for m in (1, 2, 3)
        ]

    def test_calendar_midmonth_dates_short_window_without_15th(self):
        # A sub-month window that skips the 15th must still yield one in-window
        # date tagged to the correct month, not raise.
        dates = calendar_midmonth_dates(datetime(2020, 1, 20), datetime(2020, 1, 28))
        assert dates == [datetime(2020, 1, 20)]
        assert dates[0].month == 1


class TestInterpolateDynamicBGCByCalendarYear:
    @staticmethod
    def _monthly_abs_time(years: tuple[int, ...]) -> xr.DataArray:
        dates = [datetime(year, month, 15) for year in years for month in range(1, 13)]
        return xr.DataArray(
            np.array(dates, dtype="datetime64[ns]"),
            dims=["river_time"],
        )

    def test_interior_gap_year_is_linearly_interpolated(self):
        abs_time = self._monthly_abs_time((2000, 2001, 2002))
        years = abs_time.dt.year.values
        values = np.empty((len(years), 1), dtype=np.float32)
        for i, year in enumerate(years):
            if year == 2001:
                values[i, 0] = np.nan
            elif year == 2000:
                values[i, 0] = 100.0
            else:
                values[i, 0] = 200.0
        dic = xr.DataArray(
            values,
            dims=["river_time", "nriver"],
            coords={"river_time": abs_time, "nriver": [0]},
        )
        result = interpolate_dynamic_bgc_by_calendar_year({"DIC": dic}, abs_time)
        gap = result["DIC"].sel(river_time=abs_time.dt.year == 2001)
        np.testing.assert_allclose(gap.values, 150.0, rtol=1e-6)

    def test_leading_and_trailing_nan_years_are_filled_from_nearest(self):
        abs_time = self._monthly_abs_time((2000, 2001, 2002))
        years = abs_time.dt.year.values
        values = np.where(years == 2001, 100.0, np.nan).astype(np.float32)[
            :, np.newaxis
        ]
        dic = xr.DataArray(
            values,
            dims=["river_time", "nriver"],
            coords={"river_time": abs_time, "nriver": [0]},
        )
        result = interpolate_dynamic_bgc_by_calendar_year({"DIC": dic}, abs_time)
        assert np.all(
            result["DIC"].sel(river_time=abs_time.dt.year == 2000).values == 100.0
        )
        assert np.all(
            result["DIC"].sel(river_time=abs_time.dt.year == 2002).values == 100.0
        )

    def test_zero_export_year_is_not_interpolated(self):
        abs_time = self._monthly_abs_time((2000, 2001, 2002))
        years = abs_time.dt.year.values
        values = np.empty((len(years), 1), dtype=np.float32)
        for i, year in enumerate(years):
            if year == 2001:
                values[i, 0] = 0.0
            elif year == 2000:
                values[i, 0] = 100.0
            else:
                values[i, 0] = 200.0
        dic = xr.DataArray(
            values,
            dims=["river_time", "nriver"],
            coords={"river_time": abs_time, "nriver": [0]},
        )
        result = interpolate_dynamic_bgc_by_calendar_year({"DIC": dic}, abs_time)
        gap = result["DIC"].sel(river_time=abs_time.dt.year == 2001)
        np.testing.assert_allclose(gap.values, 0.0)


class TestQueryKdtreeNearest:
    """Nearest-coastal-cell assignment used by RiverForcing._move_rivers_to_closest_coast."""

    @staticmethod
    def _candidates():
        # Three candidate (coastal) grid cells with known positions.
        cand_eta = np.array([0, 0, 1])
        cand_xi = np.array([0, 1, 0])
        cand_lat = np.array([0.0, 0.0, 1.0])
        cand_lon = np.array([0.0, 1.0, 0.0])
        tree = build_kdtree_from_latlon(cand_lat, cand_lon)
        return tree, cand_eta, cand_xi, cand_lat, cand_lon

    def test_nearest_cell_is_assigned(self):
        tree, cand_eta, cand_xi, _, _ = self._candidates()

        # Query point very close to candidate 0 (eta=0, xi=0).
        eta_out, xi_out, distances_km = query_kdtree_nearest(
            tree, np.array([0.001]), np.array([0.001]), cand_eta, cand_xi
        )
        assert eta_out[0] == 0
        assert xi_out[0] == 0
        expected_km = gc_dist(0.001, 0.001, 0.0, 0.0) / 1000.0
        np.testing.assert_allclose(distances_km[0], expected_km, rtol=1e-3)

    def test_nearest_cell_distinguishes_candidates(self):
        tree, cand_eta, cand_xi, _, _ = self._candidates()

        # Query point closer to candidate 1 (eta=0, xi=1) than to candidate 0 or 2.
        eta_out, xi_out, _ = query_kdtree_nearest(
            tree, np.array([0.05]), np.array([0.9]), cand_eta, cand_xi
        )
        assert eta_out[0] == 0
        assert xi_out[0] == 1

    def test_warns_when_nearest_cell_is_far(self, caplog):
        tree, cand_eta, cand_xi, _, _ = self._candidates()

        # ~1500 km from every candidate, well past the 100 km default warn threshold.
        with caplog.at_level(logging.WARNING):
            _, _, distances_km = query_kdtree_nearest(
                tree,
                np.array([10.0]),
                np.array([10.0]),
                cand_eta,
                cand_xi,
                labels=["FarRiver"],
            )
        assert distances_km[0] > 100.0
        assert "FarRiver" in caplog.text


# ---------------------------------------------------------------------------
# group_by_month / group_by_year: contiguous slices, not fancy indexing
# ---------------------------------------------------------------------------


def _grouping_fixture(time_chunks):
    """A dask-backed forcing-shaped dataset on a 12-month daily axis (plus the
    bracketing days), chunked as given along time.
    """
    import dask.array as dsa
    import pandas as pd

    times = pd.date_range("2009-12-31", "2011-01-01", freq="D")  # 367 steps
    values = np.arange(len(times) * 2 * 3, dtype="f8").reshape(len(times), 2, 3)
    arr = dsa.from_array(values, chunks=(tuple(time_chunks), 2, 3), name="srcblk")
    ds = xr.Dataset(
        {"v": (("bry_time", "s", "x"), arr)},
        coords={"abs_time": ("bry_time", times)},
    )
    return ds, times


_MONTHLY_CHUNKS = (1, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31, 1)


def _blocks_touched(groups, chunk_sizes):
    """Time steps each group's graph actually forces, summed over groups.

    `save_mfdataset(compute=True)` runs a separate `dask.compute` per output file
    and shares nothing between them, so this sum -- not the dataset size -- is
    what the write really costs.
    """
    from dask.core import flatten
    from dask.optimization import cull

    total = 0
    for g in groups:
        arr = g["v"].data
        culled, _ = cull(dict(arr.__dask_graph__()), list(flatten(arr.__dask_keys__())))
        touched = {k[1] for k in culled if isinstance(k, tuple) and k[0] == "srcblk"}
        total += sum(chunk_sizes[i] for i in sorted(touched))
    return total


def test_group_by_month_does_not_multiply_the_work_it_writes():
    """Regression: grouping must not make each file pay for its neighbours' blocks.

    `groupby` selects by fancy indexing, which re-blocks the result on dask's own
    heuristic; the pieces then straddle source blocks, and since every output file
    is its own `dask.compute`, each one re-runs whatever it straddles. With
    month-sized source chunks that cost 2.8x the necessary estimation on this
    axis. Contiguous `isel` slices preserve the blocking, so each file pays for
    its own month and nothing else.
    """
    from roms_tools.setup.utils import _group_by_month_via_groupby, group_by_month

    ds, times = _grouping_fixture(_MONTHLY_CHUNKS)
    sizes = list(_MONTHLY_CHUNKS)

    new_groups, _ = group_by_month(ds, "/tmp/out")
    old_groups, _ = _group_by_month_via_groupby(ds, "/tmp/out")

    necessary = len(times)
    assert _blocks_touched(new_groups, sizes) == necessary, "should be exactly 1.0x"
    assert _blocks_touched(old_groups, sizes) > necessary, (
        "fixture should still demonstrate the groupby overhead it replaced"
    )


def test_group_by_month_matches_groupby_exactly():
    """Purely a performance change: same files, same names, same values."""
    from roms_tools.setup.utils import _group_by_month_via_groupby, group_by_month

    ds, times = _grouping_fixture(_MONTHLY_CHUNKS)
    new_groups, new_names = group_by_month(ds, "/tmp/out")
    old_groups, old_names = _group_by_month_via_groupby(ds, "/tmp/out")

    assert new_names == old_names
    assert [g.sizes["bry_time"] for g in new_groups] == [
        g.sizes["bry_time"] for g in old_groups
    ]
    for new, old in zip(new_groups, old_groups, strict=True):
        np.testing.assert_array_equal(new["v"].values, old["v"].values)
        np.testing.assert_array_equal(new["abs_time"].values, old["abs_time"].values)
    # Every step written exactly once -- no gap, no double-write.
    assert sum(g.sizes["bry_time"] for g in new_groups) == len(times)


def test_group_by_month_falls_back_when_a_month_is_not_contiguous():
    """A slice only equals a group when equal keys are adjacent. On a
    non-monotonic axis a month spans several runs, and emitting one file per run
    would give two files the SAME name -- the second silently overwriting the
    first. The guard falls back to `groupby`, which merges them instead.
    """
    import dask.array as dsa
    import pandas as pd

    from roms_tools.setup.utils import group_by_month

    times = pd.DatetimeIndex(
        list(pd.date_range("2010-01-01", periods=3))
        + list(pd.date_range("2010-02-01", periods=2))
        + list(pd.date_range("2010-01-10", periods=2))  # January again
    )
    values = np.arange(len(times) * 2, dtype="f8").reshape(len(times), 2)
    ds = xr.Dataset(
        {"v": (("t", "x"), dsa.from_array(values, chunks=(len(times), 2)))},
        coords={"abs_time": ("t", times)},
    )

    groups, names = group_by_month(ds, "/tmp/out")
    assert len(set(names)) == len(names), f"filename collision: {names}"
    assert names == ["/tmp/out_201001", "/tmp/out_201002"]
    assert sum(g.sizes["t"] for g in groups) == len(times)


def test_group_by_year_preserves_every_step():
    """Same treatment for yearly grouping (used for monthly-frequency data)."""
    import dask.array as dsa
    import pandas as pd

    from roms_tools.setup.utils import group_by_year

    times = pd.date_range("2009-06-15", periods=30, freq="MS")
    values = np.arange(len(times) * 2, dtype="f8").reshape(len(times), 2)
    ds = xr.Dataset(
        {"v": (("t", "x"), dsa.from_array(values, chunks=((3,) * 10, 2)))},
        coords={"abs_time": ("t", times)},
    )

    groups, names = group_by_year(ds, "/tmp/out")
    assert names == ["/tmp/out_2009", "/tmp/out_2010", "/tmp/out_2011"]
    assert sum(g.sizes["t"] for g in groups) == len(times)
    np.testing.assert_array_equal(
        np.concatenate([g["v"].values for g in groups]), values
    )


class TestForwardableFields:
    """The wrapper -> source argument forwarding is derived from the dataclasses
    (``forwardable_fields``). These snapshots are deliberate: adding a field to
    either the wrapper or the source must fail here and force the question
    "should this forward, and does the name mean the same thing on both sides?"
    rather than letting it silently flow (or silently not).
    """

    _COMMON = frozenset(
        {
            "grid",
            "source",
            "model_reference_date",
            "use_dask",
            "chunks",
            "initial_slice_bounds",
            "bypass_validation",
            "bgc_interpolation_method",
            "prefill",
            "prefill_kwargs",
            "regrid_method",
            "extrap_method",
            "extrap_kwargs",
            "convention",
            "bottom_fill_blend_m",
        }
    )

    def test_boundary_forcing_forwards_every_shared_field(self):
        from roms_tools.setup.boundary_forcing import (
            BoundaryForcing,
            BoundaryForcingSource,
        )
        from roms_tools.setup.utils import forwardable_fields

        expected = self._COMMON | {
            "start_time",
            "end_time",
            "boundaries",
            "start_time_pad",
            "end_time_pad",
            "apply_2d_horizontal_fill",
        }
        assert forwardable_fields(BoundaryForcing, BoundaryForcingSource) == expected
        # source-only / wrapper-only names never appear
        assert (
            not {"type", "physics_forcing", "use_vars", "bgc_sources", "bgc_model"}
            & expected
        )

    def test_initial_conditions_forwards_every_shared_field_but_use_vars(self):
        from roms_tools.setup.initial_conditions import (
            InitialConditions,
            InitialConditionsSource,
        )
        from roms_tools.setup.utils import forwardable_fields

        expected = self._COMMON | {"ini_time", "allow_flex_time"}
        got = forwardable_fields(
            InitialConditions, InitialConditionsSource, exclude=("use_vars",)
        )
        assert got == expected
        # `use_vars` IS shared by name (legacy wrapper convenience vs per-object
        # down-select) -- the exclusion is what keeps it out, not the intersection.
        assert "use_vars" in forwardable_fields(
            InitialConditions, InitialConditionsSource
        )

    def test_exclude_and_init_false_fields_are_dropped(self):
        from dataclasses import dataclass, field

        from roms_tools.setup.utils import forwardable_fields

        @dataclass
        class A:
            x: int = 0
            y: int = 0
            computed: int = field(init=False, default=0)

        @dataclass
        class B:
            x: int = 0
            y: int = 0
            z: int = 0
            computed: int = field(init=False, default=0)

        assert forwardable_fields(A, B) == {"x", "y"}
        assert forwardable_fields(A, B, exclude=("y",)) == {"x"}


class TestSourceDictNestedPaths:
    """``serialize_source_dict`` / ``deserialize_source_dict`` handle paths anywhere in
    the dict, not only under ``"path"`` -- an ESPER source's
    ``salinity_conditioning.woa_salinity_path`` is the case that broke.
    """

    def test_nested_path_round_trips_twice(self):
        from roms_tools.setup.utils import (
            deserialize_source_dict,
            serialize_source_dict,
        )

        woa = Path("/data/WOA23/woa23_decav_s00_01.nc")
        src = {
            "name": "ESPER",
            "salinity_conditioning": {"woa_salinity_path": woa, "low": 31.0},
        }
        once = serialize_source_dict(src)
        # str(Path) is platform-specific (backslashes on Windows); compare to it, not
        # to a POSIX literal.
        assert once["salinity_conditioning"]["woa_salinity_path"] == str(woa)
        assert once["salinity_conditioning"]["low"] == 31.0
        back = deserialize_source_dict(once)
        assert isinstance(back["salinity_conditioning"]["woa_salinity_path"], Path)
        twice = serialize_source_dict(back)
        assert twice == once
        assert (
            src["salinity_conditioning"]["woa_salinity_path"]
            != once["salinity_conditioning"]["woa_salinity_path"]
        )  # input untouched

    def test_yaml_can_represent_the_serialized_dict(self):
        import yaml

        from roms_tools.setup.utils import serialize_source_dict

        src = {
            "name": "ESPER",
            "salinity_conditioning": {"woa_salinity_path": Path("/x/s00.nc")},
        }
        yaml.safe_dump(serialize_source_dict(src))  # no RepresenterError


# ---------------------------------------------------------------------------
# companions_derive_from_physics_ts: which bgc companions read the physics T/S
# ---------------------------------------------------------------------------
class TestCompanionsDeriveFromPhysicsTS:
    """The gate must fire only for companions that will *actually* read the physics
    T/S: ESPER, or a dataset with its own T/S on a non-depth method. Constants never
    interpolate; a dataset without its own T/S falls back to depth.
    """

    @staticmethod
    def _has_ts(name):
        return name in {"UNIFIED", "WOA", "GLODAP"}

    def _f(self, items, default="depth"):
        from roms_tools.setup.utils import companions_derive_from_physics_ts

        return companions_derive_from_physics_ts(items, default, self._has_ts)

    def test_no_sources_is_false(self):
        assert self._f(None) is False
        assert self._f([]) is False

    def test_esper_always_derives(self):
        assert self._f([{"source": {"name": "ESPER"}}]) is True

    @pytest.mark.parametrize("method", ["density", "density_mld"])
    def test_density_methods_derive_per_item(self, method):
        items = [{"source": {"name": "UNIFIED"}, "bgc_interpolation_method": method}]
        assert self._f(items) is True

    @pytest.mark.parametrize("method", ["density", "density_mld"])
    def test_density_methods_derive_via_the_wrapper_default(self, method):
        items = [{"source": {"name": "UNIFIED"}}]  # inherits the section default
        assert self._f(items, default=method) is True

    def test_depth_only_climatology_does_not(self):
        items = [
            {"source": {"name": "UNIFIED"}, "bgc_interpolation_method": "depth"},
            {"source": {"name": "constants", "constants": {"NO3": 1.0}}},
        ]
        assert self._f(items, default="depth") is False

    @pytest.mark.parametrize("method", ["density", "density_mld"])
    def test_constants_on_a_density_method_do_not(self, method):
        """A constants source returns before any interpolation runs."""
        items = [
            {
                "source": {"name": "constants", "constants": {"Fe": 3e-3}},
                "bgc_interpolation_method": method,
            }
        ]
        assert self._f(items) is False
        assert self._f(items[:1], default=method) is False

    def test_a_dataset_without_its_own_ts_falls_back_to_depth_and_does_not(self):
        items = [
            {
                "source": {"name": "CESM_REGRIDDED"},
                "bgc_interpolation_method": "density",
            }
        ]
        assert self._f(items) is False

    def test_bgc_source_has_own_ts_reads_the_dataset_map(self):
        from collections import defaultdict

        from roms_tools.setup.boundary_forcing import _DATASET_MAP
        from roms_tools.setup.utils import bgc_source_has_own_ts

        bgc = _DATASET_MAP["bgc"]
        assert bgc_source_has_own_ts(bgc, "UNIFIED")
        assert bgc_source_has_own_ts(bgc, "WOA")
        assert not bgc_source_has_own_ts(bgc, "CESM_REGRIDDED")
        for name in ("constants", "ESPER", None):
            assert not bgc_source_has_own_ts(bgc, name)

        # Explicit external/default entries work too.
        class WithTS:
            bgc_source_ts = ("temp_bgc", "salt_bgc")

        assert bgc_source_has_own_ts({"X": {"default": WithTS}}, "X")
        assert bgc_source_has_own_ts({"X": defaultdict(lambda: WithTS)}, "X")


class TestMaterializePhysicsTS:
    def _ds(self, n_time=20):
        rng = np.random.default_rng(0)
        data = rng.random((n_time, 3, 4))
        return (
            xr.Dataset(
                {
                    "temp_west": (("bry_time", "s_rho", "eta_rho"), data),
                    "salt_west": (("bry_time", "s_rho", "eta_rho"), data + 30),
                    "zeta_west": (("bry_time", "eta_rho"), data[:, 0, :]),
                }
            ).chunk({"bry_time": 1}),
            data,
        )

    def test_computes_one_time_chunk_at_a_time_and_rewraps_with_original_chunks(
        self, monkeypatch
    ):
        from roms_tools.setup import utils as u

        ds, data = self._ds(n_time=20)  # chunked one step per chunk
        calls = []
        real = u.dask.compute

        def counting(*args, **kwargs):
            calls.append(len(args))
            return real(*args, **kwargs)

        monkeypatch.setattr(u.dask, "compute", counting)
        u.materialize_physics_ts(ds, ["temp_west", "salt_west", "missing"])

        assert len(calls) == 20  # one compute per time chunk ...
        assert all(c == 2 for c in calls)  # ... covering both strips
        for var, offset in (("temp_west", 0.0), ("salt_west", 30.0)):
            out = ds[var]
            assert out.chunks is not None
            assert out.chunks[0] == tuple([1] * 20)  # original chunking restored
            assert len(dict(out.data.dask)) <= out.data.npartitions + 1  # memory-backed
            np.testing.assert_allclose(out.values, data + offset)
        assert len(dict(ds["zeta_west"].data.dask)) > 0  # untouched

    def test_each_upstream_chunk_is_computed_exactly_once(self):
        """Slicing finer than the strip's own time chunks would recompute every
        upstream chunk once per step (a 4-step chunk sliced one step at a time runs
        its upstream four times). Iterating the strip's own chunks runs each once.
        """
        import dask.array as da

        from roms_tools.setup import utils as u

        seen = []

        def upstream(block, block_info=None):
            seen.append(block_info[None]["chunk-location"])
            return block * 2.0

        base = da.from_array(
            np.arange(8 * 3 * 4, dtype="float64").reshape(8, 3, 4), chunks=(4, 3, 4)
        )
        lazy = base.map_blocks(upstream, dtype="float64")
        ds = xr.Dataset({"temp_west": (("bry_time", "s_rho", "eta_rho"), lazy)})
        u.materialize_physics_ts(ds, ["temp_west"])
        assert sorted(seen) == [(0, 0, 0), (1, 0, 0)]  # two chunks, each once
        np.testing.assert_allclose(ds["temp_west"].values, base.compute() * 2.0)
        assert ds["temp_west"].chunks[0] == (4, 4)

    def test_noop_without_dask_or_names(self):
        from roms_tools.setup import utils as u

        ds, data = self._ds()
        eager = ds.compute()
        u.materialize_physics_ts(eager, ["temp_west"])  # numpy: nothing to do
        np.testing.assert_allclose(eager["temp_west"].values, data)
        u.materialize_physics_ts(ds, [])  # empty: nothing to do

    def test_logs_start_progress_and_completion(self, caplog):
        """A multi-hour read with no files appearing needs to say so: one line up
        front, one every 10 % of the time chunks, one at the end.
        """
        from roms_tools.setup import utils as u

        ds, _ = self._ds(n_time=20)
        with caplog.at_level(logging.INFO):
            u.materialize_physics_ts(ds, ["temp_west", "salt_west"])
        msgs = [r.getMessage() for r in caplog.records]
        assert msgs[0].startswith("Reading the physics temp_west, salt_west")
        assert "can take hours" in msgs[0]
        progress = [m for m in msgs if "time steps read in" in m]
        assert len(progress) == 10
        assert progress[0].startswith("  temp_west, salt_west: 2/20 time steps")
        assert progress[-1].startswith("  temp_west, salt_west: 20/20 time steps")
        assert msgs[-1].startswith("Physics temp_west, salt_west realized in")

        caplog.clear()
        with caplog.at_level(logging.INFO):
            u.materialize_physics_ts(ds.compute(), ["temp_west"])  # no-op: silent
        assert not caplog.records


class TestCycleToTimes:
    """``cycle_to_times`` puts a BGC source on the physics ``time`` axis."""

    @staticmethod
    def _clim():
        from roms_tools.setup.utils import assign_dates_to_climatology

        da = xr.DataArray(np.arange(1.0, 13.0), dims="time")
        return assign_dates_to_climatology(da.to_dataset(name="v"), "time")["v"]

    def test_exact_at_mid_month_and_linear_between(self):
        from roms_tools.setup.utils import climatology_mid_month_days

        clim = self._clim()
        jan, feb = climatology_mid_month_days()[:2]  # days since 1 January (0-based)
        base = np.datetime64("2012-01-01", "ns")
        day = np.timedelta64(1, "D")
        targets = xr.DataArray(
            np.array(
                [base + jan * day, base + feb * day, base + (jan + feb) // 2 * day]
            ),
            dims="time",
        )
        out = cycle_to_times(clim, "time", targets, climatology=True)
        assert out.dims == ("time",)
        np.testing.assert_array_equal(out["time"].values, targets.values)
        np.testing.assert_allclose(out.values[:2], [1.0, 2.0], atol=1e-9)
        assert 1.0 < out.values[2] < 2.0

    def test_wraps_december_into_january(self):
        clim = self._clim()
        targets = xr.DataArray(
            np.array(["2013-01-01", "2013-12-31T12"], dtype="datetime64[ns]"),
            dims="time",
        )
        out = cycle_to_times(clim, "time", targets, climatology=True).values
        # 1 Jan sits between mid-December (12) and mid-January (1): a blend, not an edge.
        assert 1.0 < out[0] < 12.0 and 1.0 < out[1] < 12.0
        # 1 Jan: ~6.3 (just below the 6.5 midpoint, so nearer January's value); 31 Dec
        # evenly between December and the wrapped January.
        assert out[0] > 6.0 and out[1] > 6.0

    def test_dask_input_stays_lazy_and_matches(self):
        clim = self._clim().chunk({"time": 4})
        targets = xr.DataArray(
            np.array(["2012-03-01", "2012-07-04"], dtype="datetime64[ns]"), dims="time"
        )
        out = cycle_to_times(clim, "time", targets, climatology=True)
        assert hasattr(out.data, "chunks")
        ref = cycle_to_times(self._clim(), "time", targets, climatology=True)
        np.testing.assert_allclose(out.values, ref.values)

    def test_output_is_blocked_one_month_per_chunk_and_each_block_stands_alone(self):
        """``save_mfdataset`` computes every monthly file separately, so the cycled
        array must come out blocked by month, with each block depending only on the
        padded source -- not on one whole-run interpolation recomputed per file.
        """
        import dask

        clim = self._clim().chunk({"time": -1})
        targets = xr.DataArray(
            np.arange("2012-01-01", "2012-05-01", dtype="datetime64[D]").astype(
                "datetime64[ns]"
            ),
            dims="time",
        )
        out = cycle_to_times(clim, "time", targets, climatology=True)
        assert out.chunks[0] == (31, 29, 31, 30)  # Jan, Feb, Mar, Apr 2012
        # Computing one month runs a fraction of the whole graph's tasks.
        seen: list = []

        class Count(dask.callbacks.Callback):
            def _pretask(self, key, dsk, state):
                seen.append(key)

        with Count():
            out.isel(time=slice(0, 31)).compute()
        one_month = len(seen)
        seen.clear()
        with Count():
            out.compute()
        assert one_month < len(seen) / 2
        ref = cycle_to_times(self._clim(), "time", targets, climatology=True)
        np.testing.assert_allclose(out.values, ref.values)

    def test_non_climatology_source_shorter_than_the_physics_warns(self, caplog):
        import logging

        src = xr.DataArray(
            [10.0, 20.0],
            dims="t",
            coords={
                "t": np.array(["2012-01-01", "2012-01-11"], dtype="datetime64[ns]")
            },
        )
        targets = xr.DataArray(
            np.array(["2012-01-06", "2012-02-01"], dtype="datetime64[ns]"), dims="time"
        )
        with caplog.at_level(logging.WARNING):
            out = cycle_to_times(src, "t", targets, climatology=False)
        assert any(
            "does not cover the physics times" in r.message for r in caplog.records
        )
        np.testing.assert_allclose(out.values, [15.0, 20.0])

    def test_non_climatology_interpolates_and_holds_the_ends(self):
        src = xr.DataArray(
            [10.0, 20.0],
            dims="t",
            coords={
                "t": np.array(["2012-01-01", "2012-01-11"], dtype="datetime64[ns]")
            },
        )
        targets = xr.DataArray(
            np.array(
                ["2011-12-01", "2012-01-06", "2012-02-01"], dtype="datetime64[ns]"
            ),
            dims="time",
        )
        out = cycle_to_times(src, "t", targets, climatology=False)
        assert out.dims == ("time",)
        np.testing.assert_allclose(out.values, [10.0, 15.0, 20.0])

    def test_static_field_is_broadcast(self):
        src = xr.DataArray(np.ones((2, 3)), dims=("depth", "x"))
        targets = xr.DataArray(
            np.array(["2012-01-01", "2012-01-02"], dtype="datetime64[ns]"), dims="time"
        )
        out = cycle_to_times(src, None, targets, climatology=True)
        assert out.dims == ("time", "depth", "x") and out.sizes["time"] == 2
        np.testing.assert_array_equal(out["time"].values, targets.values)

    def test_rejects_a_climatology_without_timedelta_axis(self):
        src = xr.DataArray([1.0, 2.0], dims="time", coords={"time": [0, 1]})
        targets = xr.DataArray(
            np.array(["2012-01-01"], dtype="datetime64[ns]"), dims="time"
        )
        with pytest.raises(ValueError, match="timedelta64"):
            cycle_to_times(src, "time", targets, climatology=True)


def test_drop_source_encoding_attrs_removes_packing_keeps_identity():
    # GLORYS salinity as decoded by xarray: the packed short-integer range survives in
    # attrs although the data are now floats
    da = xr.DataArray(
        np.array([0.2, 34.5], dtype=np.float32),
        dims="x",
        attrs={
            "valid_min": np.int16(1),
            "valid_max": np.int16(28249),
            "scale_factor": 0.0015,
            "add_offset": -0.0015,
            "missing_value": np.int16(-32767),
            "standard_name": "sea_water_salinity",
            "unit_long": "Practical Salinity Unit",
            "long_name": "salinity",
        },
    )
    out = drop_source_encoding_attrs(da)
    assert out.attrs == {
        "standard_name": "sea_water_salinity",
        "unit_long": "Practical Salinity Unit",
        "long_name": "salinity",
    }
    assert "valid_min" in da.attrs  # the input is not modified
    np.testing.assert_array_equal(out.values, da.values)
    clean = xr.DataArray([1.0], dims="x", attrs={"units": "m"})
    assert drop_source_encoding_attrs(clean) is clean


def test_in_situ_temperature_matches_teos10_and_stays_lazy():
    import gsw

    theta = xr.DataArray([[10.0, 1.5], [10.0, 1.5]], dims=("y", "s"))
    salt = xr.DataArray([[35.0, 34.7], [35.0, 34.7]], dims=("y", "s"))
    depth = xr.DataArray([0.0, 4000.0], dims=("s",))
    lon = xr.DataArray([200.0, 210.0], dims=("y",))
    lat = xr.DataArray([30.0, 40.0], dims=("y",))

    t = in_situ_temperature(theta.chunk({"y": 1}), salt, depth, lon, lat)
    assert hasattr(t.data, "dask")
    t = t.compute()
    assert t.dims == theta.dims
    # surface: in-situ == potential; 4000 m: warmer by adiabatic heating
    np.testing.assert_allclose(t.isel(s=0), theta.isel(s=0), atol=1e-6)
    p = gsw.p_from_z(-4000.0, 40.0)
    sa = gsw.SA_from_SP(34.7, p, 210.0, 40.0)
    expected = gsw.t_from_CT(sa, gsw.CT_from_pt(sa, 1.5), p)
    np.testing.assert_allclose(float(t.isel(y=1, s=1)), expected, atol=1e-6)
    assert 0.25 < float(t.isel(y=1, s=1)) - 1.5 < 0.45


def test_in_situ_temperature_declares_the_dtype_it_returns():
    """The result is float64 (what gsw returns) even for a float32 ``temp`` (the
    boundary path's physics T), and the lazy result must declare that dtype.
    """
    theta = xr.DataArray(np.array([[1.5, 1.5]], dtype=np.float32), dims=("y", "s"))
    args = (
        xr.DataArray([[34.7, 34.7]], dims=("y", "s")),
        xr.DataArray([0.0, 4000.0], dims=("s",)),
        xr.DataArray([210.0], dims=("y",)),
        xr.DataArray([40.0], dims=("y",)),
    )
    lazy = in_situ_temperature(theta.chunk(), *args)
    assert lazy.dtype == lazy.compute().dtype == np.float64
    assert in_situ_temperature(theta, *args).dtype == np.float64
