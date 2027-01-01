import copy
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
import yaml

from conftest import calculate_data_hash
from roms_tools import BGCMarbl, Grid, InitialConditions, InitialConditionsSource
from roms_tools.datasets.download import download_test_data
from roms_tools.datasets.lat_lon_datasets import (
    CESMBGCDataset,
    GLODAPv2BGCDataset,
    UnifiedBGCDataset,
)
from roms_tools.processing_methods import BOTTOM_FILL_BLEND_M
from roms_tools.setup.initial_conditions import _set_required_vars
from roms_tools.setup.utils import latlon_to_xyz
from roms_tools.tests.glodap_test_utils import write_synthetic_glodap
from roms_tools.tests.test_setup.utils import download_regional_and_bigger

try:
    import copernicusmarine  # type: ignore
except ImportError:
    copernicusmarine = None
try:
    import xesmf  # type: ignore
except ImportError:
    xesmf = None

skip_xesmf = pytest.mark.skipif(
    xesmf is None, reason="xesmf required for ROMS regridding"
)


@pytest.fixture
def example_grid():
    grid = Grid(
        nx=2,
        ny=2,
        size_x=500,
        size_y=1000,
        center_lon=0,
        center_lat=55,
        rot=10,
        N=3,  # number of vertical levels
        theta_s=5.0,  # surface control parameter
        theta_b=2.0,  # bottom control parameter
        hc=250.0,  # critical depth
    )

    return grid


@pytest.mark.parametrize(
    "ic_fixture",
    [
        "initial_conditions",
        "initial_conditions_with_bgc",
        "initial_conditions_with_bgc_from_climatology",
        "initial_conditions_with_unified_bgc_from_climatology",
        pytest.param("initial_conditions_from_roms_without_bgc", marks=skip_xesmf),
    ],
)
def test_initial_conditions_creation_with_nondefault_glorys_dataset(
    ic_fixture, request
):
    """Test the creation of the InitialConditions object."""
    ic = request.getfixturevalue(ic_fixture)
    assert hasattr(ic.ds, "adjust_depth_for_sea_surface_height")
    assert isinstance(ic.ds, xr.Dataset)
    assert ic.ds.coords["ocean_time"].attrs["units"] == "seconds"
    expected_vars = {"temp", "salt", "u", "v", "zeta", "ubar", "vbar"}
    assert set(ic.ds.data_vars).issuperset(expected_vars)


@pytest.mark.stream
@pytest.mark.use_copernicus
@pytest.mark.use_dask
def test_initial_conditions_creation_with_default_glorys_dataset(example_grid: Grid):
    """Verify the default GLORYS dataset is loaded when a path is not provided."""
    ic = InitialConditions(
        grid=example_grid,
        ini_time=datetime(2021, 6, 29),
        source={"name": "GLORYS"},
        use_dask=True,
        bypass_validation=True,
    )
    expected_vars = {"temp", "salt", "u", "v", "zeta", "ubar", "vbar"}
    assert set(ic.ds.data_vars).issuperset(expected_vars)


@pytest.mark.use_copernicus
@pytest.mark.skipif(copernicusmarine is None, reason="copernicusmarine required")
@pytest.mark.parametrize(
    "grid_fixture",
    [
        "tiny_grid_that_straddles_dateline",
        "tiny_grid_that_straddles_180_degree_meridian",
        "tiny_rotated_grid",
    ],
)
def test_invariance_to_get_glorys_bounds(tmp_path, grid_fixture, use_dask, request):
    ini_time = datetime(2012, 1, 1)
    grid = request.getfixturevalue(grid_fixture)
    regional_file, bigger_regional_file = download_regional_and_bigger(
        tmp_path, grid, ini_time
    )

    ic_from_regional = InitialConditions(
        grid=grid,
        source={"name": "GLORYS", "path": str(regional_file)},
        ini_time=ini_time,
        use_dask=use_dask,
    )
    ic_from_bigger_regional = InitialConditions(
        grid=grid,
        source={"name": "GLORYS", "path": str(bigger_regional_file)},
        ini_time=ini_time,
        use_dask=use_dask,
    )

    # Use assert_allclose instead of equals: necessary for grids that straddle the 180° meridian.
    # Copernicus returns data on [-180, 180] by default, but if you request a range
    # like [170, 190], it remaps longitudes. That remapping introduces tiny floating
    # point differences in the longitude coordinate, which will then propagate into further differences once you do regridding.
    # Need to adjust the tolerances for these grids that straddle the 180° meridian.
    xr.testing.assert_allclose(
        ic_from_bigger_regional.ds, ic_from_regional.ds, rtol=1e-4, atol=1e-5
    )


def test_initial_conditions_creation_with_duplicates(use_dask: bool) -> None:
    """Test the creation of the InitialConditions object with duplicates in source data
    works as expected.
    """
    fname1 = Path(download_test_data("GLORYS_NA_20120101.nc"))
    fname2 = Path(download_test_data("GLORYS_NA_20121231.nc"))

    grid = Grid(
        nx=3,
        ny=3,
        size_x=400,
        size_y=400,
        center_lon=-8,
        center_lat=58,
        rot=0,
        N=3,
    )

    initial_conditions = InitialConditions(
        grid=grid,
        ini_time=datetime(2012, 1, 1),
        source={"path": [fname1, fname2], "name": "GLORYS"},
        allow_flex_time=True,
        use_dask=use_dask,
    )

    initial_conditions_with_duplicates_in_source_data = InitialConditions(
        grid=grid,
        ini_time=datetime(2012, 1, 1),
        source={"path": [fname1, fname1, fname2], "name": "GLORYS"},
        allow_flex_time=True,
        use_dask=use_dask,
    )

    assert initial_conditions.ds.identical(
        initial_conditions_with_duplicates_in_source_data.ds
    )


def test_initial_conditions_drop_source_packed_valid_range(tmp_path, use_dask):
    """A source's packed ``valid_min``/``valid_max`` must not reach written variables.

    Copernicus GLORYS stores fields as packed shorts, and xarray leaves the packed
    range in ``attrs`` after decoding (e.g. 1..28249 for salinity). Copied onto the
    float output, netCDF4-python masks every value outside it, such as temp < 1 °C.
    The stored test files are unpacked, so add the attrs to a copy.
    """
    src = xr.open_dataset(download_test_data("GLORYS_coarse_test_data.nc")).load()
    for var in src.data_vars:
        src[var].attrs.update(valid_min=np.int16(1), valid_max=np.int16(28249))
    fname = tmp_path / "glorys_with_packed_range.nc"
    src.to_netcdf(fname)

    grid = Grid(
        nx=2,
        ny=2,
        size_x=500,
        size_y=1000,
        center_lon=0,
        center_lat=55,
        rot=10,
        N=3,
    )
    ic = InitialConditions(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        use_dask=use_dask,
    )
    for var in ("temp", "salt", "u", "v", "zeta"):
        assert not {"valid_min", "valid_max"} & set(ic.ds[var].attrs), (
            var,
            ic.ds[var].attrs,
        )


@pytest.mark.parametrize(
    "ic_fixture",
    [
        "initial_conditions_with_bgc",
        "initial_conditions_with_bgc_from_climatology",
        "initial_conditions_with_unified_bgc_from_climatology",
        pytest.param("initial_conditions_from_roms", marks=skip_xesmf),
    ],
)
def test_initial_condition_creation_with_bgc(ic_fixture, request):
    """The IC object's BGC variables are recognised MARBL names and the core
    nutrients are present.

    The ``InitialConditions`` wrapper auto-completes its bgc companion via
    :meth:`BGCMarbl.process_bgc_fields` internally, so this may see more than the
    source's own raw variables (e.g. derived tracers); either way, everything
    present must be a known MARBL name.
    """
    ic = request.getfixturevalue(ic_fixture)
    known = BGCMarbl().known_vars()
    present_bgc = {str(v) for v in ic.ds.data_vars if str(v) in known}
    assert present_bgc, "no BGC variables present"
    assert present_bgc <= known
    assert {"PO4", "NO3", "SiO3", "O2", "DIC", "ALK"} <= present_bgc


@pytest.mark.parametrize(
    "ic_fixture",
    [
        "initial_conditions_with_bgc",
        "initial_conditions_with_unified_bgc_from_climatology",
    ],
)
def test_process_bgc_fields_completes_initial_conditions(ic_fixture, request):
    """BGCMarbl.process_bgc_fields() fills the full MARBL tracer set and drops CHL.

    The ``InitialConditions`` wrapper already auto-completes its own ``.bgc``
    objects in ``__post_init__``, so the fixture's own bgc object is not a useful
    "before" state here. Build a fresh, not-yet-completed
    ``InitialConditionsSource`` bgc object from the same physics/source that the
    fixture used, mirroring what the wrapper does internally minus the
    ``process_bgc_fields()`` call, to exercise completion as a standalone step.
    """
    ic = request.getfixturevalue(ic_fixture)
    raw_bgc = InitialConditionsSource(
        grid=ic.physics.grid,
        ini_time=ic.physics.ini_time,
        type="bgc",
        source=copy.deepcopy(ic.bgc[0].source),
        physics_forcing=ic.physics,
        use_dask=ic.physics.use_dask,
    )

    result = BGCMarbl().process_bgc_fields(raw_bgc)
    assert result is raw_bgc

    for var in BGCMarbl().tracer_vars():
        assert var in raw_bgc.ds, f"{var} missing"
    assert "CHL" not in raw_bgc.ds


def test_wrapper_shared_knobs_reach_physics_and_companions(example_grid, use_dask):
    """A wrapper-level knob (prefill/regrid_method/...) must land on the physics
    source AND on each bgc companion; the legacy wrapper-level `use_vars` must NOT
    be forwarded (it is a different field on the source).
    """
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    ic = InitialConditions(
        grid=example_grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        regrid_method="scipy",
        prefill="nearest_neighbor",
        bottom_fill_blend_m=40.0,
        use_dask=use_dask,
        bgc_sources=[
            {"source": {"name": "constants", "constants": {"NO3": 24.0}}},
            {"source": {"name": "constants", "constants": {"PO4": 1.5}}},
        ],
        bgc_model=BGCMarbl,
    )
    for obj in (ic.physics, *ic.bgc):
        assert obj.regrid_method == "scipy"
        assert obj.prefill == "nearest_neighbor"
        assert obj.bottom_fill_blend_m == 40.0
        assert obj.bgc_interpolation_method == ic.bgc_interpolation_method
    assert ic.physics.use_vars is None
    assert all(b.use_vars is None for b in ic.bgc)


def test_wrapper_yaml_does_not_embed_physics_and_builds_it_once(
    example_grid, use_dask, tmp_path, monkeypatch
):
    """`InitialConditions.to_yaml` writes the wrapper's own fields (bgc_sources as the
    raw item dicts), never the companions' embedded `physics_forcing` that the
    standalone `InitialConditionsSource.to_yaml` needs for solo round-trips -- so
    `from_yaml` builds the physics source exactly once, not once per companion.
    """
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    built: list[str] = []
    real_init = InitialConditionsSource.__post_init__

    def spy(self_):
        built.append(self_.type)
        return real_init(self_)

    monkeypatch.setattr(InitialConditionsSource, "__post_init__", spy)
    ic = InitialConditions(
        grid=example_grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        regrid_method="scipy",
        bypass_validation=True,
        use_dask=use_dask,
        bgc_sources=[
            {"source": {"name": "constants", "constants": {"NO3": 24.0}}},
            {"source": {"name": "constants", "constants": {"PO4": 1.5}}},
        ],
        bgc_model=BGCMarbl,
    )
    assert built == ["physics", "bgc", "bgc"]

    yaml_path = tmp_path / "ic.yaml"
    ic.to_yaml(yaml_path)
    text = yaml_path.read_text()
    assert "physics_forcing" not in text
    docs = [d for d in yaml.safe_load_all(text) if isinstance(d, dict)]
    block = next(d for d in docs if "InitialConditions" in d)["InitialConditions"]
    assert block["bgc_sources"] == [
        {"source": {"name": "constants", "constants": {"NO3": 24.0}}},
        {"source": {"name": "constants", "constants": {"PO4": 1.5}}},
    ]

    built.clear()
    ic2 = InitialConditions.from_yaml(yaml_path, use_dask=use_dask)
    assert built == ["physics", "bgc", "bgc"]
    assert all(b.physics_forcing is ic2.physics for b in ic2.bgc)

    # The standalone Source class still embeds physics for its own solo round-trip;
    # the wrapper loader refuses such a file rather than misreading it.
    solo = tmp_path / "solo.yaml"
    ic.bgc[0].to_yaml(solo)
    assert "physics_forcing" in solo.read_text()
    with pytest.raises(ValueError, match="No InitialConditions configuration"):
        InitialConditions.from_yaml(solo)


def test_no_vertical_coordinate_raises_before_loading(
    example_grid, monkeypatch, use_dask
):
    example_grid.ds = example_grid.ds.drop_vars(["Cs_r", "Cs_w"])

    def fail(self, *args, **kwargs):
        raise AssertionError("source was loaded")

    monkeypatch.setattr(InitialConditionsSource, "_get_data", fail)
    with pytest.raises(ValueError, match="no vertical coordinate"):
        InitialConditionsSource(
            grid=example_grid,
            ini_time=datetime(2021, 6, 29),
            source={"name": "GLORYS", "path": "unused.nc"},
            use_dask=use_dask,
        )


def test_overlapping_bgc_sources_raises(example_grid, use_dask):
    """Two bgc sources supplying the same tracer must raise, not silently pick
    a winner -- the cheapest repro is two "constants" sources with the same
    key.
    """
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    with pytest.raises(ValueError, match="NO3"):
        InitialConditions(
            grid=example_grid,
            ini_time=datetime(2021, 6, 29),
            source={"path": fname, "name": "GLORYS"},
            prefill="2d_lateral_fill",
            regrid_method="scipy",
            use_dask=use_dask,
            bgc_sources=[
                {"source": {"name": "constants", "constants": {"NO3": 24.0}}},
                {"source": {"name": "constants", "constants": {"NO3": 30.0}}},
            ],
            bgc_model=BGCMarbl,
        )


@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_initial_conditions_raises_on_regridded_nans(use_dask):
    """Raise ValueError if regridded ROMS fields contain NaNs due to grid mismatch."""
    parent_grid = Grid(
        center_lon=-120, center_lat=30, nx=8, ny=13, size_x=3000, size_y=4000, rot=32
    )
    restart_file = Path(download_test_data("eastpac25km_rst.19980106000000.nc"))
    # create grid that is not entirely contained in the parent grid
    grid_params = {
        "nx": 5,
        "ny": 5,
        "center_lon": -128,
        "center_lat": 9,
        "size_x": 100,
        "size_y": 100,
    }
    grid = Grid(**grid_params)

    with pytest.raises(ValueError, match="NaN values found in regridded field."):
        InitialConditions(
            grid=grid,
            ini_time=datetime(1998, 1, 6),
            source={"name": "ROMS", "grid": parent_grid, "path": restart_file},
            use_dask=use_dask,
            bgc_source={
                "name": "ROMS",
                "grid": parent_grid,
                "path": restart_file,
            },
            bgc_model=BGCMarbl,
        )


def _ic_from_restart(use_dask: bool, **kwargs) -> InitialConditions:
    """Build physics + BGC initial conditions from the eastpac25km restart, whose
    ``ocean_time`` long_name records a 1995-01-01 model reference date.
    """
    grid = Grid(nx=5, ny=5, center_lon=-120, center_lat=34, size_x=100, size_y=100, N=3)
    parent_grid = Grid(
        center_lon=-120, center_lat=30, nx=8, ny=13, size_x=3000, size_y=4000, rot=32
    )
    restart_file = Path(download_test_data("eastpac25km_rst.19980106000000.nc"))
    source = {"name": "ROMS", "grid": parent_grid, "path": restart_file}
    return InitialConditions(
        grid=grid,
        ini_time=datetime(1998, 1, 6),
        source=source,  # type: ignore
        bgc_source=source,  # type: ignore
        bgc_model=BGCMarbl,
        use_dask=use_dask,
        **kwargs,
    )


@skip_xesmf
def test_model_reference_date_inherited_from_roms_source(use_dask, tmp_path):
    """Without an explicit date, IC from a ROMS restart use the parent's time origin."""
    ic = _ic_from_restart(use_dask)

    expected = datetime(1995, 1, 1)
    assert ic.model_reference_date == expected
    assert ic.physics.model_reference_date == expected
    assert [b.model_reference_date for b in ic.bgc] == [expected]
    assert ic.ds.attrs["model_reference_date"] == str(expected)
    assert str(expected) in ic.ds["ocean_time"].attrs["long_name"]
    seconds = (datetime(1998, 1, 6) - expected).total_seconds()
    assert ic.ds["ocean_time"].values.tolist() == [seconds]

    # The resolved date is serialized, so a YAML round-trip reproduces it.
    yaml_path = tmp_path / "ic.yaml"
    ic.to_yaml(yaml_path)
    params = list(yaml.safe_load_all(yaml_path.read_text()))[1]
    assert params["InitialConditions"]["model_reference_date"] == expected.isoformat()


@skip_xesmf
def test_explicit_model_reference_date_overrides_roms_source(use_dask):
    """An explicit date wins over the one recorded in the ROMS restart."""
    ic = _ic_from_restart(use_dask, model_reference_date=datetime(2000, 1, 1))

    assert ic.model_reference_date == datetime(2000, 1, 1)
    assert [b.model_reference_date for b in ic.bgc] == [datetime(2000, 1, 1)]
    assert ic.ds.attrs["model_reference_date"] == str(datetime(2000, 1, 1))


def test_model_reference_date_defaults_for_lat_lon_source(initial_conditions):
    """A non-ROMS source keeps the historical 2000-01-01 default."""
    assert initial_conditions.model_reference_date == datetime(2000, 1, 1)
    assert initial_conditions.physics.model_reference_date == datetime(2000, 1, 1)


@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_initial_conditions_unchanged_when_parent_and_child_grids_match(use_dask):
    grid_params = {
        "nx": 8,
        "ny": 13,
        "center_lon": -120,
        "center_lat": 30,
        "size_x": 3000,
        "size_y": 4000,
        "rot": 32,
    }
    parent_grid = Grid(**grid_params)
    grid = Grid(**grid_params)

    restart_file = Path(download_test_data("eastpac25km_rst.19980106000000.nc"))
    ds = xr.open_dataset(restart_file)

    # bypass_validation: with the child's edge on the parent's edge, u/v have no
    # parent velocity on the outermost ring (averaging u/v to rho-points needs a
    # neighbour beyond the parent edge), which the wet-point NaN check would reject.
    # Real nests keep the child inside the parent; u/v are not compared below.
    ic = InitialConditions(
        grid=grid,
        ini_time=datetime(1998, 1, 6),
        source={"name": "ROMS", "grid": parent_grid, "path": restart_file},
        use_dask=use_dask,
        bypass_validation=True,
    )

    mask = grid.ds.mask_rho

    # For scalar fields (temp, salt, zeta), values should be preserved exactly
    # when parent and child grids are identical.
    #
    # NOTE:
    # Velocity variables (u, v) are excluded here because their initialization
    # involves multiple non-exact operations:
    #   - interpolation from staggered (u/v) points to rho-points,
    #   - rotation between grid-relative and earth-relative coordinates,
    #   - interpolation back to staggered grids.
    #
    # These steps are not mathematically invertible and introduce small
    # numerical differences throughout the domain (not only at boundaries),
    # so bitwise or near-bitwise agreement cannot be expected.
    for var_name in ["temp", "salt", "zeta"]:
        restart_values = ds[var_name].isel(time=1).where(mask).values
        ic_values = ic.ds[var_name].squeeze().where(mask).values

        assert np.allclose(
            ic_values,
            restart_values,
            equal_nan=True,
        ), f"{var_name} values changed during initialization"


@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_roms_source_ic_reaching_the_parent_edge_raises_with_a_nesting_hint(use_dask):
    """A child grid that reaches its parent's edge gets no velocity on the outer ring.

    That used to be written as 0 without a message. It now raises, and the message says
    what applies to a ROMS restart source (not the `prefill` advice for lat/lon sources,
    which this path ignores).
    """
    grid_params = {
        "nx": 8,
        "ny": 13,
        "center_lon": -120,
        "center_lat": 30,
        "size_x": 3000,
        "size_y": 4000,
        "rot": 32,
    }
    restart_file = Path(download_test_data("eastpac25km_rst.19980106000000.nc"))
    match = r"(u|v|ubar|vbar) has \d+ NaN value.*ROMS restart.*inside the parent"
    with pytest.raises(ValueError, match=match):
        ic = InitialConditions(
            grid=Grid(**grid_params),
            ini_time=datetime(1998, 1, 6),
            source={"name": "ROMS", "grid": Grid(**grid_params), "path": restart_file},
            use_dask=use_dask,
        )
        ic.ds.compute()


@skip_xesmf
@pytest.mark.parametrize("blend_m", [None, 0.0, 100.0])
def test_roms_source_fills_levels_below_the_parent_bottom_from_deeper_water(
    use_dask, blend_m
):
    """A child deeper than its parent gets, below the parent's bottom, the value at the
    same depth of the nearest native parent column that is deeper than the cell,
    blended in from the clamped value over ``bottom_fill_blend_m`` (25 m by default),
    not the parent's deepest value repeated down the water column. Physics and BGC are
    checked against a brute-force search over the parent grid; the clamped values are
    those of the same object with an infinite blend length.
    """
    from roms_tools.regrid import LateralRegridFromROMS
    from roms_tools.vertical_coordinate import compute_depth_coordinates

    restart_file = Path(download_test_data("eastpac25km_rst.19980106000000.nc"))
    # A parent whose bottom deepens southwards, and a child that is 600 m deeper than
    # it in its northern half.
    parent_grid = Grid(
        center_lon=-120, center_lat=30, nx=8, ny=13, size_x=3000, size_y=4000, rot=32
    )
    parent_grid.ds["h"] = (4000.0 - 1300.0 * (parent_grid.ds["lat_rho"] - 33.0)).clip(
        min=300.0
    )
    source = {"name": "ROMS", "grid": parent_grid, "path": restart_file}
    child_grid = Grid(
        nx=5, ny=5, center_lon=-120, center_lat=34, size_x=100, size_y=100, N=30
    )
    lat = child_grid.ds["lat_rho"]
    parent_h = 4000.0 - 1300.0 * (lat - 33.0)
    child_grid.ds["h"] = parent_h.where(lat < 34.0, parent_h + 600.0)

    def build(**kwargs):
        return InitialConditions(
            grid=child_grid,
            ini_time=datetime(1998, 1, 6),
            source=source,  # type: ignore
            bgc_source=source,  # type: ignore
            bgc_model=BGCMarbl,
            model_reference_date=datetime(2000, 1, 1),
            use_dask=use_dask,
            **kwargs,
        )

    ic = build() if blend_m is None else build(bottom_fill_blend_m=blend_m)
    blend_m = BOTTOM_FILL_BLEND_M if blend_m is None else blend_m
    assert ic.ds.attrs["bottom_fill_blend_m"] == blend_m
    ic_clamped = build(bottom_fill_blend_m=np.inf)

    # The bottom of the parent is its ``h`` regridded to the child's points; its layer
    # depths follow from its own grid and the restart's sea surface height.
    ds_in = parent_grid.ds[["h"]].rename({"lat_rho": "lat", "lon_rho": "lon"})
    target = {"lat": child_grid.ds["lat_rho"], "lon": child_grid.ds["lon_rho"]}
    bottom = LateralRegridFromROMS(ds_in, target).apply(parent_grid.ds["h"]).values
    parent_ds = xr.open_dataset(restart_file).isel(time=1)
    parent_depth = compute_depth_coordinates(
        parent_grid.ds, parent_ds["zeta"], "layer", "rho"
    ).values
    parent_wet = parent_grid.ds["mask_rho"].values > 0.5
    parent_h = parent_grid.ds["h"].values
    parent_xyz = latlon_to_xyz(
        parent_grid.ds["lat_rho"].values.ravel(),
        parent_grid.ds["lon_rho"].values.ravel(),
    ).reshape(*parent_wet.shape, 3)

    depth = ic.physics.ds_depth_coords["layer_depth_rho"].squeeze().load().values
    wet = child_grid.ds["mask_rho"].values > 0.5
    below = (depth > bottom) & wet
    assert below.sum() > 20
    assert not below[:, lat.values < 34.0].any()

    xyz = latlon_to_xyz(lat.values.ravel(), child_grid.ds["lon_rho"].values.ravel())
    xyz = xyz.reshape(*wet.shape, 3)
    for name in ["temp", "NO3"]:
        out = ic.ds[name].squeeze().values
        clamped = ic_clamped.ds[name].squeeze().values
        field = parent_ds[name].values
        assert np.isfinite(out).all()
        # Everything that is not below the parent's bottom keeps the clamped value.
        np.testing.assert_array_equal(out[~below], clamped[~below])

        # Brute force: the nearest wet parent column deeper than the cell (any of the
        # nearest where several are equally near), the parent's value at that depth in
        # the column's layer depths, blended in over the blend length.
        for k, j, i in zip(*np.nonzero(below), strict=True):
            eligible = parent_wet & (parent_h > depth[k, j, i])
            distance = np.where(
                eligible, np.linalg.norm(parent_xyz - xyz[j, i], axis=-1), np.inf
            )
            assert eligible.any()
            nearest = np.argwhere(distance <= distance.min() * (1 + 1e-6))
            dz = depth[k, j, i] - bottom[j, i]
            weight = 1.0 if blend_m == 0 else min(dz / blend_m, 1.0)
            expected = [
                weight
                * np.interp(depth[k, j, i], parent_depth[::-1, a, b], field[::-1, a, b])
                + (1.0 - weight) * clamped[k, j, i]
                for a, b in nearest
            ]
            assert any(
                out[k, j, i] == pytest.approx(e, rel=1e-6, abs=1e-9) for e in expected
            ), (name, k, j, i)
        # Well below the bottom, not the parent's deepest value repeated.
        deep = below & (depth - bottom >= blend_m)
        assert deep.any()
        assert np.abs(out[deep] - clamped[deep]).max() > 1e-2, name

    # Velocities are not filled.
    for name in ["u", "v"]:
        np.testing.assert_array_equal(ic.ds[name].values, ic_clamped.ds[name].values)


# Test initialization with missing 'name' in source
def test_initial_conditions_missing_physics_name(example_grid, use_dask):
    with pytest.raises(ValueError, match="`source` must include a 'name'"):
        InitialConditions(
            grid=example_grid,
            ini_time=datetime(2021, 6, 29),
            source={"path": "physics_data.nc"},
            use_dask=use_dask,
        )


def test_ic_use_vars_on_physics_type_raises(example_grid):
    """`use_vars` only makes sense down-selecting a BGC source; setting it on a
    `type="physics"` object is a configuration error, not a silent no-op.
    """
    with pytest.raises(ValueError, match="only applies when"):
        InitialConditionsSource(
            grid=example_grid,
            ini_time=datetime(2021, 6, 29),
            type="physics",
            source={"name": "GLORYS"},
            use_vars=["NO3"],
        )


# Test initialization with a bgc_source dict missing its 'name'
def test_initial_conditions_missing_bgc_name(example_grid, use_dask):
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    with pytest.raises(ValueError, match="`source` must include a 'name'"):
        InitialConditions(
            grid=example_grid,
            ini_time=datetime(2021, 6, 29),
            source={"name": "GLORYS", "path": fname},
            bgc_source={"path": "bgc_data.nc"},
            bgc_model=BGCMarbl,
            use_dask=use_dask,
        )


# Test initialization with an invalid bgc_source name
def test_initial_conditions_invalid_bgc_name(example_grid, use_dask):
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    with pytest.raises(ValueError, match="Unknown BGC source name"):
        InitialConditions(
            grid=example_grid,
            ini_time=datetime(2021, 6, 29),
            source={"name": "GLORYS", "path": fname},
            bgc_source={"name": "INVALID_SOURCE", "path": "bgc_data.nc"},
            bgc_model=BGCMarbl,
            use_dask=use_dask,
        )


# Test initialization with missing ini_time
def test_initial_conditions_missing_ini_time(example_grid, use_dask):
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    with pytest.raises(
        TypeError,
        match="`ini_time` must be a datetime object",
    ):
        InitialConditions(
            grid=example_grid,
            ini_time=None,
            source={"name": "GLORYS", "path": fname},
            use_dask=use_dask,
        )


# Test default climatology value
def test_initial_conditions_default_climatology(example_grid, use_dask):
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))

    initial_conditions = InitialConditions(
        grid=example_grid,
        ini_time=datetime(2021, 6, 29),
        source={"name": "GLORYS", "path": fname},
        use_dask=use_dask,
    )

    assert initial_conditions.physics.source["climatology"] is False
    assert initial_conditions.bgc_source is None


def test_initial_conditions_default_bgc_climatology(example_grid, use_dask):
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    fname_bgc = Path(download_test_data("CESM_regional_test_data_one_time_slice.nc"))

    initial_conditions = InitialConditions(
        grid=example_grid,
        ini_time=datetime(2021, 6, 29),
        source={"name": "GLORYS", "path": fname},
        bgc_source={"name": "CESM_REGRIDDED", "path": fname_bgc},
        bgc_model=BGCMarbl,
        use_dask=use_dask,
    )

    assert initial_conditions.bgc[0].source["climatology"] is False


@pytest.mark.parametrize(
    "initial_conditions_fixture",
    [
        "initial_conditions",
        "initial_conditions_with_bgc",
        "initial_conditions_with_unified_bgc_from_climatology",
    ],
)
def test_correct_depth_coords_zero_zeta(initial_conditions_fixture, request, use_dask):
    # Depth-coordinate computation is purely a physics-grid concern (independent of
    # any bgc companion), so this exercises it on the wrapper's physics object.
    initial_conditions = request.getfixturevalue(initial_conditions_fixture).physics

    # compute interface depth at rho-points and write it into .ds_depth_coords
    initial_conditions._get_depth_coordinates(0, location="rho", depth_type="interface")
    # Test that lowermost interface coincides with topography
    assert np.allclose(
        initial_conditions.ds_depth_coords["interface_depth_rho"]
        .isel(s_w=0)
        .squeeze()
        .values,  # Extract raw NumPy array
        initial_conditions.grid.ds.h.values,
        atol=1e-6,  # Adjust tolerance as needed
    )

    # Test that uppermost interface coincides with sea surface height
    assert np.allclose(
        initial_conditions.ds_depth_coords["interface_depth_rho"]
        .isel(s_w=-1)
        .squeeze()
        .values,
        0 * initial_conditions.grid.ds.h.values,
        atol=1e-6,
    )


def test_interpolation_from_climatology(use_dask):
    # CESM climatology
    fname_bgc = download_test_data("CESM_regional_coarse_test_data_climatology.nc")
    ds = xr.open_dataset(fname_bgc)

    # check if interpolated value for Jan 15 is indeed January value from climatology
    bgc_data = CESMBGCDataset(
        filename=fname_bgc,
        start_time=datetime(2012, 1, 15),
        climatology=True,
        use_dask=use_dask,
        apply_post_processing=False,
    )
    assert np.allclose(ds["ALK"].sel(month=1), bgc_data.ds["ALK"], equal_nan=True)

    # check if interpolated value for Jan 30 is indeed average of January and February value from climatology
    bgc_data = CESMBGCDataset(
        filename=fname_bgc,
        start_time=datetime(2012, 1, 30),
        climatology=True,
        use_dask=use_dask,
        apply_post_processing=False,
    )
    assert np.allclose(
        0.5 * (ds["ALK"].sel(month=1) + ds["ALK"].sel(month=2)),
        bgc_data.ds["ALK"],
        equal_nan=True,
    )

    # Unified BGC climatology
    fname_bgc = download_test_data("coarsened_UNIFIED_bgc_dataset_v2_1.nc")
    ds = xr.open_dataset(fname_bgc)

    # check if interpolated value for Feb 14 is indeed February value from climatology
    bgc_data = UnifiedBGCDataset(
        filename=fname_bgc,
        start_time=datetime(2012, 2, 14),
        climatology=True,
        use_dask=use_dask,
        apply_post_processing=False,
    )
    assert np.allclose(ds["Alk"].isel(month=1), bgc_data.ds["Alk"], equal_nan=True)

    # check if interpolated value for Jan 30 is indeed average of January and February
    # value from climatology (the records sit at days 15 and 45, so day 30 is halfway)
    bgc_data = UnifiedBGCDataset(
        filename=fname_bgc,
        start_time=datetime(2012, 1, 30),
        climatology=True,
        use_dask=use_dask,
        apply_post_processing=False,
    )

    assert np.allclose(
        0.5 * (ds["Alk"].isel(month=0) + ds["Alk"].isel(month=1)),
        bgc_data.ds["Alk"],
        equal_nan=True,
    )


def test_computed_missing_optional_fields(
    initial_conditions_with_unified_bgc_from_climatology,
):
    ic = initial_conditions_with_unified_bgc_from_climatology

    # Missing tracers are filled by BGCMarbl.process_bgc_fields(), not at
    # construction time.  Work on a copy so the session fixture is not mutated.
    ic_copy = copy.copy(ic)
    ic_copy.ds = ic.ds.copy(deep=True)
    BGCMarbl().process_bgc_fields(ic_copy)
    ds = ic_copy.ds

    # Use tight tolerances because 'DOC' and 'DOCr' can have values order 1e-6

    # 'DOCr' was missing in the source data and should have been filled with a constant default value
    assert np.allclose(ds.DOCr.std(), 0.0, rtol=1e-10, atol=1e-10), (
        "DOCr should be constant across space and time"
    )
    # 'DOC' was present in the source data and should show spatial or temporal variability
    assert ds.DOC.std() > 1e-10, "DOC should vary across space and time"


@pytest.mark.parametrize(
    "initial_conditions_fixture",
    [
        "initial_conditions_with_bgc_from_climatology",
        "initial_conditions_with_unified_bgc_from_climatology",
        pytest.param("initial_conditions_from_roms", marks=skip_xesmf),
    ],
)
def test_initial_conditions_plot(initial_conditions_fixture, request):
    """Test plot method."""
    initial_conditions = request.getfixturevalue(initial_conditions_fixture)

    # horizontal slices plots
    for depth_contours in [True, False]:
        for var_name in ["temp", "u", "v", "ALK", "DOC"]:
            initial_conditions.plot(
                var_name=var_name, s=0, depth_contours=depth_contours
            )

    # section plots
    for layer_contours in [True, False]:
        for var_name in ["temp", "u", "v", "ALK", "DOC"]:
            initial_conditions.plot(
                var_name=var_name, eta=0, layer_contours=layer_contours
            )
            initial_conditions.plot(
                var_name=var_name, xi=0, layer_contours=layer_contours
            )

    for var_name in ["temp", "ALK", "DOC"]:
        # 1D plot in horizontal
        initial_conditions.plot(var_name=var_name, s=0, xi=0)
        # 1D plot in vertical
        initial_conditions.plot(var_name=var_name, eta=0, xi=0)

    initial_conditions.plot(var_name="zeta")
    initial_conditions.plot(var_name="ubar")
    initial_conditions.plot(var_name="vbar")

    # Test that passing a matplotlib.axes.Axes works
    fig, ax = plt.subplots(1, 1)
    initial_conditions.plot(var_name="temp", s=0, ax=ax)
    initial_conditions.plot(var_name="temp", eta=0, ax=ax)
    initial_conditions.plot(var_name="temp", s=0, xi=0, ax=ax)
    initial_conditions.plot(var_name="zeta", ax=ax)


@pytest.mark.parametrize(
    "initial_conditions_fixture",
    [
        "initial_conditions",
        "initial_conditions_with_bgc_from_climatology",
        "initial_conditions_with_unified_bgc_from_climatology",
        pytest.param("initial_conditions_from_roms", marks=skip_xesmf),
    ],
)
def test_initial_conditions_save(initial_conditions_fixture, request, tmp_path):
    """Test save method."""
    initial_conditions = request.getfixturevalue(initial_conditions_fixture)

    for file_str in ["test_ic", "test_ic.nc"]:
        # Create a temporary filepath using the tmp_path fixture
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            saved_filenames = initial_conditions.save(filepath)
            # Check if the .nc file was created
            filepath = Path(filepath).with_suffix(".nc")
            assert saved_filenames == [filepath]
            assert filepath.exists()
            # Clean up the .nc file
            filepath.unlink()


@pytest.mark.parametrize(
    "initial_conditions_fixture",
    [
        "initial_conditions",
        "initial_conditions_with_bgc_from_climatology",
        "initial_conditions_with_unified_bgc_from_climatology",
        pytest.param("initial_conditions_from_roms", marks=skip_xesmf),
    ],
)
def test_roundtrip_yaml(initial_conditions_fixture, request, tmp_path, use_dask):
    """Test that creating an InitialConditions object, saving its parameters to yaml
    file, and re-opening yaml file creates the same object.
    """
    initial_conditions = request.getfixturevalue(initial_conditions_fixture)

    # Create a temporary filepath using the tmp_path fixture
    file_str = "test_yaml"
    for filepath in [
        tmp_path / file_str,
        str(tmp_path / file_str),
    ]:  # test for Path object and str
        initial_conditions.to_yaml(filepath)

        initial_conditions_from_file = InitialConditions.from_yaml(
            filepath, use_dask=use_dask
        )

        assert initial_conditions == initial_conditions_from_file

        filepath = Path(filepath)
        filepath.unlink()


def test_ic_prefill_options_roundtrip_yaml(tmp_path, use_dask):
    """The prefill/regrid/extrap options survive a to_yaml -> from_yaml round-trip
    and are recorded in the saved-dataset metadata (releases.md claims this).
    """
    grid = _ic_grid()
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    ic = InitialConditions(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        prefill="2d_lateral_fill",
        regrid_method="scipy",
        extrap_method="nearest_s2d",
        use_dask=use_dask,
    )

    filepath = tmp_path / "ic_prefill.yaml"
    ic.to_yaml(filepath)
    ic_from_file = InitialConditions.from_yaml(filepath, use_dask=use_dask)

    assert ic_from_file.prefill == ic.prefill == "2d_lateral_fill"
    assert ic_from_file.regrid_method == ic.regrid_method == "scipy"
    assert ic_from_file.extrap_method == ic.extrap_method == "nearest_s2d"
    assert ic_from_file.prefill_kwargs == ic.prefill_kwargs
    assert ic_from_file.extrap_kwargs == ic.extrap_kwargs

    # Resolved values are also recorded in the saved-dataset metadata.
    assert ic.ds.attrs["prefill"] == "2d_lateral_fill"
    assert ic.ds.attrs["regrid_method"] == "scipy"


@pytest.mark.parametrize("blend_m", [0.0, 40.0, np.inf])
def test_ic_bottom_fill_blend_m_roundtrips_yaml_and_is_recorded(
    tmp_path, use_dask, blend_m
):
    """``bottom_fill_blend_m`` (also 0 and inf) survives a to_yaml -> from_yaml
    round-trip and is recorded, as a float, in the saved-dataset metadata.
    """
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    ic = InitialConditions(
        grid=_ic_grid(),
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        bottom_fill_blend_m=blend_m,
        use_dask=use_dask,
    )

    filepath = tmp_path / "ic_blend.yaml"
    ic.to_yaml(filepath)
    assert "bottom_fill_blend_m" in filepath.read_text()
    ic_from_file = InitialConditions.from_yaml(filepath, use_dask=use_dask)

    assert ic_from_file.bottom_fill_blend_m == ic.bottom_fill_blend_m == blend_m
    for obj in (ic, ic_from_file):
        assert obj.physics.bottom_fill_blend_m == blend_m
        assert isinstance(obj.ds.attrs["bottom_fill_blend_m"], float)
        assert obj.ds.attrs["bottom_fill_blend_m"] == blend_m


@pytest.mark.parametrize(
    "blend_m",
    [np.float64(40.0), np.float32(40.0), 40],
    ids=["float64", "float32", "int"],
)
def test_ic_bottom_fill_blend_m_is_stored_as_a_builtin_float(
    tmp_path, use_dask, blend_m
):
    """A NumPy scalar or an int is stored as a ``float``: YAML cannot represent a NumPy
    scalar (``to_yaml`` raised after the whole build), and an int used to come back as
    an int while the output attribute recorded a float.
    """
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    ic = InitialConditions(
        grid=_ic_grid(),
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        bottom_fill_blend_m=blend_m,
        use_dask=use_dask,
    )
    assert type(ic.bottom_fill_blend_m) is float
    assert type(ic.physics.bottom_fill_blend_m) is float

    filepath = tmp_path / "ic_blend_type.yaml"
    ic.to_yaml(filepath)
    ic_from_file = InitialConditions.from_yaml(filepath, use_dask=use_dask)
    assert type(ic_from_file.bottom_fill_blend_m) is float
    assert ic_from_file.bottom_fill_blend_m == 40.0


@pytest.mark.parametrize("value", [-1.0, float("nan"), "25"])
def test_ic_invalid_bottom_fill_blend_m_raises(value, use_dask):
    """A negative, NaN or non-numeric blend length is rejected before any data loads,
    by the source and by the wrapper alike.
    """
    kwargs = {
        "grid": _ic_grid(),
        "ini_time": datetime(2021, 6, 29),
        "source": {"path": "unused.nc", "name": "GLORYS"},
        "bottom_fill_blend_m": value,
        "use_dask": use_dask,
    }
    with pytest.raises(ValueError, match="bottom_fill_blend_m"):
        InitialConditionsSource(**kwargs)
    with pytest.raises(ValueError, match="bottom_fill_blend_m"):
        InitialConditions(**kwargs)


def test_ic_bottom_fill_blend_m_changes_tracers_but_not_velocities(use_dask):
    """Below a source column's bottom, tracers (physics and lat/lon BGC) take the nearest
    column's water at that depth, which a blend length of ``inf`` (copy the bottom value
    down) does not; velocities always copy the bottom value down.
    """
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    fname_bgc = Path(download_test_data("CESM_regional_test_data_climatology.nc"))
    ics = {
        blend_m: InitialConditions(
            grid=_ic_grid(),
            ini_time=datetime(2021, 6, 29),
            source={"path": fname, "name": "GLORYS"},
            bgc_source={
                "path": fname_bgc,
                "name": "CESM_REGRIDDED",
                "climatology": True,  # type: ignore[dict-item]
            },
            bgc_model=BGCMarbl,
            prefill="2d_lateral_fill",
            regrid_method="scipy",
            bottom_fill_blend_m=blend_m,
            use_dask=use_dask,
        )
        for blend_m in (0.0, np.inf)
    }
    for blend_m, ic in ics.items():
        assert ic.physics.bottom_fill_blend_m == blend_m
        assert [b.bottom_fill_blend_m for b in ic.bgc] == [blend_m]

    for name in ["u", "v", "ubar", "vbar", "zeta"]:
        np.testing.assert_array_equal(ics[0.0].ds[name], ics[np.inf].ds[name])
    for name in ["temp", "salt", "NO3"]:
        assert (ics[0.0].ds[name] != ics[np.inf].ds[name]).any(), name


@pytest.mark.parametrize(
    "initial_conditions_fixture",
    [
        "initial_conditions",
        "initial_conditions_with_bgc_from_climatology",
        "initial_conditions_with_unified_bgc_from_climatology",
        pytest.param("initial_conditions_from_roms_without_bgc", marks=skip_xesmf),
        pytest.param("initial_conditions_from_roms", marks=skip_xesmf),
    ],
)
def test_files_have_same_hash(initial_conditions_fixture, request, tmp_path, use_dask):
    initial_conditions = request.getfixturevalue(initial_conditions_fixture)

    yaml_filepath = tmp_path / "test_yaml.yaml"
    filepath1 = tmp_path / "test1.nc"
    filepath2 = tmp_path / "test2.nc"

    initial_conditions.to_yaml(yaml_filepath)
    initial_conditions.save(filepath1)
    ic_from_file = InitialConditions.from_yaml(yaml_filepath, use_dask)
    ic_from_file.save(filepath2)

    # Only compare hash of datasets because metadata is non-deterministic with dask
    hash1 = calculate_data_hash(filepath1)
    hash2 = calculate_data_hash(filepath2)

    assert hash1 == hash2, f"Hashes do not match: {hash1} != {hash2}"

    yaml_filepath.unlink()
    filepath1.unlink()
    filepath2.unlink()


def test_from_yaml_missing_initial_conditions(tmp_path, use_dask):
    yaml_content = textwrap.dedent(
        """\
    ---
    roms_tools_version: 0.0.0
    ---
    Grid:
      nx: 100
      ny: 100
      size_x: 1800
      size_y: 2400
      center_lon: -10
      center_lat: 61
      rot: -20
      topography_source:
        name: ETOPO5
      hmin: 5.0
    """
    )

    # Create a temporary filepath using the tmp_path fixture
    file_str = "test_yaml"
    for yaml_filepath in [
        tmp_path / file_str,
        str(tmp_path / file_str),
    ]:  # test for Path object and str
        # Write YAML content to file
        if isinstance(yaml_filepath, Path):
            yaml_filepath.write_text(yaml_content)
        else:
            with open(yaml_filepath, "w") as f:
                f.write(yaml_content)

        with pytest.raises(
            ValueError,
            match="No InitialConditions configuration found in the YAML file.",
        ):
            InitialConditions.from_yaml(yaml_filepath, use_dask)

        yaml_filepath = Path(yaml_filepath)
        yaml_filepath.unlink()


def test_from_yaml_rejects_pre_5_0_file_missing_bgc_model(
    example_grid, use_dask, tmp_path
):
    """A YAML file with `bgc_source`/`bgc_sources` but no `bgc_model` predates
    roms-tools 5.0 (`bgc_model` did not exist before it) and must raise a clear
    migration error rather than silently constructing a BGC-less object or
    failing deep inside `bgc_model_from_name`/derivation.

    Simulated by saving a real multi-bgc-source `InitialConditions` object and
    then stripping its `bgc_model:` line, as a legacy file would never have had
    it.
    """
    ic = InitialConditions(
        grid=example_grid,
        ini_time=datetime(2021, 6, 29),
        bgc_sources=[
            {"source": {"name": "constants", "constants": {"ALK": 2300.0}}},
        ],
        bgc_model=BGCMarbl,
        source={
            "path": Path(download_test_data("GLORYS_coarse_test_data.nc")),
            "name": "GLORYS",
        },
        prefill="2d_lateral_fill",
        regrid_method="scipy",
        use_dask=use_dask,
    )
    yaml_path = tmp_path / "legacy_ic.yaml"
    ic.to_yaml(yaml_path)
    legacy_text = "\n".join(
        line
        for line in yaml_path.read_text().splitlines()
        if not line.strip().startswith("bgc_model:")
    )
    yaml_path.write_text(legacy_text + "\n")

    with pytest.raises(ValueError, match="predates roms-tools 5.0"):
        InitialConditions.from_yaml(yaml_path, use_dask=use_dask)


# Test _set_required_vars


def test_default_var_type():
    vars_map = _set_required_vars()
    # Default is "physics"
    expected_keys = {"zeta", "temp", "salt", "u", "v"}
    assert set(vars_map.keys()) == expected_keys
    # Values should match keys
    for key, val in vars_map.items():
        assert key == val


def test_bgc_var_type():
    vars_map = _set_required_vars("bgc")
    # Check a few expected keys exist
    expected_keys = {"PO4", "NO3", "SiO3", "NH4", "Fe", "DIC", "spChl", "zooC"}
    assert expected_keys.issubset(vars_map.keys())
    # Values should match keys
    for key, val in vars_map.items():
        assert key == val


def test_invalid_var_type():
    with pytest.raises(ValueError, match="Unsupported var_type"):
        _set_required_vars("invalid_type")


# test density interpolation


def test_ic_default_depth_drops_source_ts(
    initial_conditions_with_unified_bgc_from_climatology,
):
    """The auxiliary source temperature/salinity (``temp_WOA``/... ) carried by the
    BGC dataset are not written to the output, even on the default depth-space path;
    only the physics temp/salt remain.
    """
    ic = initial_conditions_with_unified_bgc_from_climatology
    assert ic.bgc_interpolation_method == "depth"
    aux = [v for v in ic.ds.data_vars if str(v).startswith(("temp_", "salt_"))]
    assert aux == [], f"source T/S leaked into output: {aux}"
    # physics temperature/salinity are still present in the output
    assert "temp" in ic.ds.data_vars
    assert "salt" in ic.ds.data_vars


def test_ic_bgc_vars_present_default(
    initial_conditions_with_unified_bgc_from_climatology,
):
    """BGC variables are present in the dataset on the default depth-space path."""
    ic = initial_conditions_with_unified_bgc_from_climatology
    assert ic.bgc_interpolation_method == "depth"
    for var in ["NO3", "DIC", "ALK", "O2", "PO4"]:
        assert var in ic.ds


def _ic_grid():
    return Grid(
        nx=2,
        ny=2,
        size_x=500,
        size_y=1000,
        center_lon=0,
        center_lat=55,
        rot=10,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )


def test_ic_density_vs_depth_interpolation(use_dask):
    """The three BGC interpolation methods (depth/density/density_mld) produce the same
    shape/vars; values differ when the BGC source carries its own temperature/salinity
    (else the density methods fall back to depth).
    """
    grid = _ic_grid()
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    fname_bgc = Path(download_test_data("coarsened_UNIFIED_bgc_dataset_v2_1.nc"))

    common_kwargs = dict(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        bgc_source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
        bgc_model=BGCMarbl,
        use_dask=use_dask,
    )

    ic_depth = InitialConditions(**common_kwargs, bgc_interpolation_method="depth")
    ic_density = InitialConditions(**common_kwargs, bgc_interpolation_method="density")
    ic_mld = InitialConditions(**common_kwargs, bgc_interpolation_method="density_mld")

    for var in ["NO3", "DIC", "ALK"]:
        for ic in (ic_depth, ic_density, ic_mld):
            assert var in ic.ds
        assert ic_density.ds[var].shape == ic_depth.ds[var].shape
        assert ic_mld.ds[var].shape == ic_depth.ds[var].shape

    # Whether the density methods actually fire depends on the BGC source carrying its
    # own temperature/salinity (``temp_WOA``/...). If present, both density and
    # density_mld output must differ from depth somewhere; if absent (older test data),
    # the runs fall back to depth and are identical.
    bgc_src = xr.open_dataset(fname_bgc)
    source_has_ts = any(
        str(v).startswith(("temp_", "salt_")) for v in bgc_src.data_vars
    )

    def _differs(ic_a, ic_b):
        for var in ["NO3", "DIC", "ALK", "PO4", "O2"]:
            if var in ic_a.ds and var in ic_b.ds:
                a = ic_a.ds[var].values
                b = ic_b.ds[var].values
                valid = ~(np.isnan(a) | np.isnan(b))
                if valid.any() and np.abs(a[valid] - b[valid]).max() > 0:
                    return True
        return False

    if source_has_ts:
        # Wiring guard: confirm the density methods actually fire (do not silently fall
        # back to depth). Exact-value verification of the density output lives in the
        # ``initial_conditions_with_unified_bgc_density`` regression fixture.
        assert _differs(ic_density, ic_depth), (
            "Density interpolation produced identical output to depth-based"
        )
        assert _differs(ic_mld, ic_depth), (
            "MLD interpolation produced identical output to depth-based"
        )
    else:
        assert not _differs(ic_density, ic_depth), (
            "BGC source has no temperature/salinity, so density interpolation "
            "should fall back to depth-based and match exactly"
        )
        assert not _differs(ic_mld, ic_depth), (
            "BGC source has no temperature/salinity, so MLD interpolation "
            "should fall back to depth-based and match exactly"
        )


@pytest.mark.parametrize("method", ["density_mld", "mld_mix"])
def test_ic_density_mld_with_physics_forcing_matches_combined(use_dask, method):
    """A `physics_forcing`-driven, BGC-only IC object using density_mld or mld_mix
    interpolation
    must match the old combined (redundant-regrid) path to float32 precision, and
    must carry none of the physics variables in its own dataset.

    This is the motivating case: combining multiple BGC sources (e.g. ESPER +
    UNIFIED) for one initial-condition snapshot without each source paying for its
    own full physics regrid (u, v, zeta, w, barotropic velocities, ...).
    """
    grid = _ic_grid()
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    fname_bgc = Path(download_test_data("coarsened_UNIFIED_bgc_dataset_v2_1.nc"))

    combined = InitialConditions(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        bgc_source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
        bgc_interpolation_method=method,
        bgc_model=BGCMarbl,
        use_dask=use_dask,
    )

    # `physics_forcing` is a `InitialConditionsSource`-only mechanism (the
    # `InitialConditions` wrapper always builds its own physics companion
    # internally), so `phys`/`split` are built directly at that level here.
    phys = InitialConditionsSource(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        use_dask=use_dask,
    )
    split = InitialConditionsSource(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        type="bgc",
        source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
        bgc_interpolation_method=method,
        physics_forcing=phys,
        use_dask=use_dask,
    )

    for var in ("u", "v", "zeta", "w", "ubar", "vbar", "temp", "salt"):
        assert var not in split.ds
        assert var in phys.ds
    # The BGC source's own auxiliary T/S (used for the source density coordinate)
    # must never leak into the output either.
    assert not any(str(v).startswith(("temp_", "salt_")) for v in split.ds.data_vars)

    for var in ["NO3", "DIC", "ALK", "PO4", "O2"]:
        if var in combined.ds and var in split.ds:
            xr.testing.assert_allclose(
                split.ds[var], combined.ds[var], rtol=1e-3, atol=1e-3
            )


def test_ic_mld_mix_homogenises_the_physics_mixed_layer(tmp_path, use_dask):
    """``mld_mix`` gives every level at or above the physics mixed layer depth one
    value per column (the source mean over it), leaves deeper levels at the depth-
    interpolated value, and survives a YAML round trip.
    """
    from roms_tools.setup.utils import compute_target_mld

    grid = Grid(
        nx=2,
        ny=2,
        size_x=500,
        size_y=1000,
        center_lon=0,
        center_lat=55,
        rot=10,
        N=12,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    # Stratified UNIFIED-format source (the pooch file has only 0 and 5 m levels).
    src_name = Path(download_test_data("coarsened_UNIFIED_bgc_dataset_v2_1.nc"))
    with xr.open_dataset(src_name) as src:
        src = src.load()
    depth = np.array([0.0, 10, 20, 30, 50, 100, 200, 300, 500, 1000, 5000])
    bgc = src.isel(depth=0, drop=True)
    for name in [v for v in src.data_vars if "depth" in src[v].dims]:
        bgc[name] = bgc[name].expand_dims(depth=depth, axis=1)
    profile = 1 - np.exp(-(bgc["depth"] - 30.0).clip(min=0) / 300.0)
    bgc["temp_WOA"] = bgc["temp_WOA"] - 8.0 * profile
    bgc["NO3"] = bgc["NO3"] + 20.0 * profile
    fname_bgc = tmp_path / "unified_stratified.nc"
    bgc.to_netcdf(fname_bgc)

    kwargs = dict(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        bgc_source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
        bgc_model=BGCMarbl,
        use_dask=use_dask,
    )
    mix = InitialConditions(**kwargs, bgc_interpolation_method="mld_mix")
    plain = InitialConditions(**kwargs, bgc_interpolation_method="depth")
    layer_depth = mix.physics.ds_depth_coords["layer_depth_rho"]
    mld, _ = compute_target_mld(
        mix.ds["temp"].squeeze(drop=True),
        mix.ds["salt"].squeeze(drop=True),
        layer_depth,
        "s_rho",
    )
    in_ml = (np.abs(layer_depth) <= mld).transpose("s_rho", ...).values
    a = mix.ds["NO3"].squeeze(drop=True).transpose("s_rho", ...).values
    b = plain.ds["NO3"].squeeze(drop=True).transpose("s_rho", ...).values
    n_mixed = 0
    for j, i in np.ndindex(a.shape[1], a.shape[2]):
        sel = in_ml[:, j, i]
        if np.isfinite(a[:, j, i]).all() and sel.sum() >= 2:
            n_mixed += 1
            np.testing.assert_allclose(a[sel, j, i], a[sel, j, i][0], rtol=1e-6)
        np.testing.assert_allclose(a[~sel, j, i], b[~sel, j, i], rtol=1e-5)
    assert n_mixed > 0

    filepath = tmp_path / "mld_mix_ic.yaml"
    mix.to_yaml(filepath)
    reloaded = InitialConditions.from_yaml(filepath, use_dask=use_dask)
    assert reloaded.bgc_interpolation_method == "mld_mix"
    xr.testing.assert_allclose(reloaded.ds["NO3"], mix.ds["NO3"])


def test_ic_bgc_use_vars_subset_does_not_leak_into_validate(use_dask):
    """Regression: down-selecting a BGC source's variables via ``use_vars`` used to
    crash in ``_validate`` with e.g. ``KeyError: 'ALK'``.

    ``_apply_use_vars`` correctly pruned ``processed_fields`` (and thus the written
    ``ds``) down to the requested subset, but never pruned ``self.variable_info_bgc``
    -- populated earlier by ``_set_variable_info`` from the source's *full* available
    -variable catalog -- to match. ``_validate`` iterates ``variable_info_bgc``
    directly and does ``ds[var_name]`` for every entry, so a variable ``use_vars``
    excluded (still present only in the stale ``variable_info_bgc``) raised ``KeyError``
    instead of the dataset simply not including it.

    ``BoundaryForcing`` already gets this right (rebuilds ``variable_info`` from the
    variables actually present *after* ``_apply_use_vars``, see
    ``_present_bgc_bare_names``) -- this pins ``InitialConditions`` to the same
    contract.

    Built directly at the ``InitialConditionsSource`` level (bypassing the
    ``InitialConditions`` wrapper's ``bgc_model``): the wrapper's own
    ``process_bgc_fields()`` auto-completion would legitimately re-fill an
    excluded "required" tracer like ``ALK`` from a default, which is a separate
    (and correct) concern from what's under test here -- whether ``use_vars``
    down-selection and ``_validate`` agree on a raw, not-yet-completed object.
    """
    grid = _ic_grid()
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    fname_bgc = Path(download_test_data("coarsened_UNIFIED_bgc_dataset_v2_1.nc"))

    phys = InitialConditionsSource(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        use_dask=use_dask,
    )
    # NO3/DIC is a strict subset of what the UNIFIED source actually provides
    # (ALK, PO4, O2, ... among others) -- must not raise.
    ic = InitialConditionsSource(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        type="bgc",
        source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
        physics_forcing=phys,
        use_vars=["NO3", "DIC"],
        use_dask=use_dask,
    )
    assert "NO3" in ic.ds and "DIC" in ic.ds
    # The whole point of use_vars: excluded BGC variables are genuinely absent from
    # the written dataset, not just hidden -- and variable_info_bgc (validation's own
    # source of truth) must agree, or a future validate() call would KeyError again.
    for excluded in ("ALK", "PO4", "O2"):
        assert excluded not in ic.ds
        assert excluded not in ic.variable_info_bgc


def test_ic_invalid_interpolation_method_raises(use_dask):
    """An unknown ``bgc_interpolation_method`` is rejected."""
    grid = _ic_grid()
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    with pytest.raises(ValueError, match="bgc_interpolation_method"):
        InitialConditions(
            grid=grid,
            ini_time=datetime(2021, 6, 29),
            source={"path": fname, "name": "GLORYS"},
            bgc_interpolation_method="bogus",
            use_dask=use_dask,
        )


def test_ic_default_regrid_path(use_dask):
    """The default horizontal regrid path applies no source prefill, selects the engine
    by xESMF availability, produces NaN-free output, and records the resolved settings
    in the dataset metadata.
    """
    grid = _ic_grid()
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    ic = InitialConditionsSource(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        use_dask=use_dask,
    )
    assert ic.prefill is None
    assert ic._regrid.use_xesmf == (xesmf is not None)
    for var in ["temp", "salt", "u", "v", "zeta"]:
        assert not np.isnan(ic.ds[var].values).any()
    assert ic.ds.attrs["prefill"] == "None"
    assert ic.ds.attrs["regrid_method"] == ("xesmf" if xesmf is not None else "scipy")
    assert ic.ds.attrs["extrap_method"] == "inverse_dist"
    assert ic.bottom_fill_blend_m == 25.0
    assert ic.ds.attrs["bottom_fill_blend_m"] == 25.0


def test_ic_legacy_path(use_dask):
    """The legacy AMG-fill + scipy regrid path remains available via explicit options."""
    grid = _ic_grid()
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    ic = InitialConditionsSource(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        prefill="2d_lateral_fill",
        regrid_method="scipy",
        use_dask=use_dask,
    )
    assert ic.prefill == "2d_lateral_fill"
    assert ic._regrid.use_xesmf is False
    for var in ["temp", "salt", "u", "v", "zeta"]:
        assert not np.isnan(ic.ds[var].values).any()


@skip_xesmf
def test_ic_default_differs_from_legacy(use_dask):
    """With xESMF available, the default masked-bilinear path differs numerically from
    the legacy AMG-fill + scipy path.
    """
    grid = _ic_grid()
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    common = dict(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        use_dask=use_dask,
    )
    ic_default = InitialConditions(**common)
    ic_legacy = InitialConditions(
        **common, prefill="2d_lateral_fill", regrid_method="scipy"
    )
    assert not np.allclose(
        ic_default.ds["temp"].values, ic_legacy.ds["temp"].values, equal_nan=True
    )


@pytest.mark.parametrize(
    "prefill",
    [
        "2d_lateral_fill",
        pytest.param("inverse_dist", marks=skip_xesmf),
        pytest.param("nearest_s2d", marks=skip_xesmf),
        "nearest_neighbor",
        # "creep_fill" is a valid prefill but is not in released xESMF, so it
        # cannot be exercised end-to-end here; see test_prefill.py for its
        # config-level coverage.
    ],
)
def test_ic_prefill_methods_produce_nan_free_output(use_dask, prefill):
    """Every prefill method runnable with released xESMF yields NaN-free IC fields."""
    grid = _ic_grid()
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    ic = InitialConditions(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={"path": fname, "name": "GLORYS"},
        prefill=prefill,
        use_dask=use_dask,
    )
    assert ic.prefill == prefill
    for var in ["temp", "salt", "u", "v", "zeta"]:
        assert not np.isnan(ic.ds[var].values).any()


@skip_xesmf
def test_ic_source_coverage_error(use_dask):
    """On the default extrapolating path, a grid that outruns the source coverage raises
    a clear coverage error rather than silently extrapolating.
    """
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    # The coarse GLORYS test data covers lat ~46-70; this grid extends well below it.
    grid = Grid(
        nx=2,
        ny=2,
        size_x=500,
        size_y=3000,
        center_lon=0,
        center_lat=55,
        rot=10,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    with pytest.raises(ValueError, match="extends beyond"):
        InitialConditions(
            grid=grid,
            ini_time=datetime(2021, 6, 29),
            source={"path": fname, "name": "GLORYS"},
            use_dask=use_dask,
        )


@skip_xesmf
def test_ic_roms_source_ignores_regrid_options(use_dask, caplog):
    """A ROMS restart source keeps its legacy lateral-fill path; explicitly setting
    prefill/regrid options is a logged no-op (never an AttributeError).

    Marked ``skip_xesmf`` because the ROMS-restart lateral regrid uses
    ``LateralRegridFromROMS`` (xESMF), which has no scipy fallback.
    """
    import logging

    grid = Grid(nx=5, ny=5, center_lon=-120, center_lat=34, size_x=100, size_y=100, N=3)
    parent_grid = Grid(
        center_lon=-120, center_lat=30, nx=8, ny=13, size_x=3000, size_y=4000, rot=32
    )
    fname_restart = Path(download_test_data("eastpac25km_rst.19980106000000.nc"))
    with caplog.at_level(logging.INFO):
        ic = InitialConditions(
            grid=grid,
            ini_time=datetime(1998, 1, 6),
            source={"name": "ROMS", "path": fname_restart, "grid": parent_grid},
            prefill="2d_lateral_fill",
            regrid_method="scipy",
            use_dask=use_dask,
        )
    assert "lat/lon sources only" in caplog.text
    assert "temp" in ic.ds


# ---------------------------------------------------------------------------
# A static (no-time) BGC source in initial conditions
# ---------------------------------------------------------------------------


def test_static_bgc_source_takes_the_physics_time(tmp_path):
    """A BGC source with no time axis must be broadcast onto the physics time.

    ROMS's ``inifile`` is a single scalar path, so every bgc source is merged into one
    dataset with one time axis. A static source (GLODAP) has no axis to relabel, and
    the merge used to fail with `CoordinateValidationError: coordinate time has
    dimensions ('time',), but these are not a subset of the DataArray dimensions
    ('depth', 'eta_rho', 'xi_rho')` -- naming neither the source nor the reason.
    """
    from datetime import datetime
    from pathlib import Path

    import numpy as np

    from roms_tools import BGCMarbl, Grid, InitialConditions
    from roms_tools.datasets.download import download_test_data

    glodap_dir = write_synthetic_glodap(tmp_path / "glodap")
    grid = Grid(
        nx=2,
        ny=2,
        size_x=500,
        size_y=1000,
        center_lon=0,
        center_lat=55,
        rot=10,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    ic = InitialConditions(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={
            "name": "GLORYS",
            "path": Path(download_test_data("GLORYS_coarse_test_data.nc")),
        },
        bgc_sources=[
            {
                "source": {"name": "GLODAP", "path": str(glodap_dir)},
                "use_vars": ["ALK", "DIC"],
            }
        ],
        bgc_model=BGCMarbl,
        use_dask=False,
        bypass_validation=True,
    )

    # The static field now carries the physics time axis, and merged cleanly.
    assert "ocean_time" in ic.ds["ALK"].dims
    assert ic.ds.sizes["ocean_time"] == 1
    assert ic.ds["ALK"].dims == ic.ds["temp"].dims

    # Values survive the broadcast intact. Not the raw 2300: GLODAP ships umol/kg and
    # roms-tools converts to mmol/m3 via in-situ density (TEOS-10 gsw.rho with
    # pressure from depth), so the scaling now genuinely varies with depth (unlike
    # the old sigma-0/1025-fallback conversions) -- a spatially-uniform source is
    # therefore no longer uniform across depth once regridded onto the ROMS grid.
    alk = ic.ds["ALK"].values
    assert np.isfinite(alk).all()
    assert (alk > 2000.0).all()
    assert (alk < 2600.0).all()

    # Exact check of the unit-conversion formula itself, on GLODAP's own
    # depth/latitude grid before any ROMS-grid regridding: GLODAP ships uniform
    # T=2 degC, S=35 PSU, ALK=2300 umol/kg here, and roms-tools converts via
    # ``2300 * gsw.rho(35, 2, gsw.p_from_z(-depth, lat)) / 1000``.
    import gsw

    from roms_tools.datasets.lat_lon_datasets import GLODAPv2BGCDataset

    glodap_ds = GLODAPv2BGCDataset(filename=str(glodap_dir)).ds
    depth_val = float(glodap_ds["depth"].isel(depth=2))  # 200 m
    lat_val = float(glodap_ds["latitude"].isel(latitude=10))
    pressure = gsw.p_from_z(-depth_val, lat_val)
    expected_alk = 2300.0 * gsw.rho(35.0, 2.0, pressure) / 1000.0

    got_alk = float(glodap_ds["TAlk"].isel(depth=2, latitude=10, longitude=5))
    assert got_alk == pytest.approx(expected_alk, rel=1e-3)


@pytest.mark.parametrize("name", ["u", "v"])
def test_fill_nans_over_land_uses_the_mask_at_the_location_of_the_variable(
    use_dask, name
):
    """U and v are checked against their own masks, not the rho mask.

    A rho cell is made dry, which dries the u and v points that touch it. At a u (v)
    point that is dry while the rho mask at the same index says wet, a NaN is plain
    land: it becomes 0. At a wet point it raises, naming the variable.
    """
    grid = Grid(
        nx=2,
        ny=2,
        size_x=500,
        size_y=1000,
        center_lon=0,
        center_lat=55,
        rot=10,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    ic = InitialConditions(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={
            "name": "GLORYS",
            "path": Path(download_test_data("GLORYS_coarse_test_data.nc")),
        },
        prefill="2d_lateral_fill",
        regrid_method="scipy",
        use_dask=use_dask,
    )
    mask_rho = np.ones(grid.ds["mask_rho"].shape, dtype=int)
    mask_rho[1, 1] = 0
    grid.ds["mask_rho"].values[...] = mask_rho
    grid.ds["mask_u"].values[...] = mask_rho[:, :-1] * mask_rho[:, 1:]
    grid.ds["mask_v"].values[...] = mask_rho[:-1] * mask_rho[1:]
    mask = grid.ds[f"mask_{name}"].values
    wet = np.argwhere(mask == 1)[0]
    dry = np.argwhere(mask == 0)[0]
    assert mask_rho[tuple(dry)] == 1  # dry for u (v), though wet for rho

    def with_nan_at(index):
        hole = np.zeros(mask.shape, dtype=bool)
        hole[tuple(index)] = True
        ds = ic.physics.ds.copy()
        ds[name] = ds[name].where(
            ~xr.DataArray(hole, dims=grid.ds[f"mask_{name}"].dims)
        )
        return ds

    with pytest.raises(ValueError, match=rf"{name} has \d+ NaN value"):
        ic.physics._fill_nans_over_land(with_nan_at(wet))[name].compute()

    filled = ic.physics._fill_nans_over_land(with_nan_at(dry)).compute()
    assert not filled[name].isnull().any()
    assert (filled[name].isel(s_rho=0, ocean_time=0).values[tuple(dry)]) == 0


@pytest.mark.parametrize(
    "prefill", [pytest.param(None, marks=skip_xesmf), "2d_lateral_fill"]
)
def test_glodap_variables_missing_a_wet_column_leave_no_hole_at_wet_points(
    tmp_path, use_dask, prefill
):
    """A variable with no data in a column other variables have regrids without a hole.

    GLODAP variables do not all have data in the same columns. Silicate lacks the
    column at 55N/0E and TCO2 the one at 55N/1E, though NO3, which the shared mask
    was taken from, has both. That mask called them ocean for every variable, so the
    NaN stayed inside it and spread to the target points around it, both through the
    masked-bilinear regrid (no prefill) and through the lateral fill (``prefill``).
    """

    def field_fn(name, values):
        gap = {"silicate": (20, 30), "TCO2": (20, 31)}.get(name)  # lat 55, lon 0 / 1
        if gap is not None:
            values[:, gap[0], gap[1]] = np.nan
        return values

    glodap_dir = write_synthetic_glodap(tmp_path / "glodap", field_fn=field_fn)
    grid = Grid(
        nx=8,
        ny=8,
        size_x=400,
        size_y=400,
        center_lon=0,
        center_lat=55,
        rot=10,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    ic = InitialConditions(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={
            "name": "GLORYS",
            "path": Path(download_test_data("GLORYS_coarse_test_data.nc")),
        },
        bgc_sources=[
            {
                "source": {"name": "GLODAP", "path": str(glodap_dir)},
                "use_vars": ["ALK", "DIC", "SiO3"],
            }
        ],
        bgc_model=BGCMarbl,
        prefill=prefill,
        use_dask=use_dask,
        bypass_validation=True,
    )

    # The initial conditions replace a NaN by 0, so a leaked NaN reads as 0 here. The
    # source is uniform (about 2300 umol/kg ALK, 2100 DIC, 10 SiO3), so every wet
    # point must be far from 0.
    wet = grid.ds["mask_rho"] == 1
    assert wet.any()
    for name, lower in (("ALK", 1000.0), ("DIC", 1000.0), ("SiO3", 5.0)):
        assert (ic.ds[name].where(wet, np.inf) > lower).all(), name


def _ic_with_a_salt_hole(tmp_path, use_dask, **kwargs):
    """Initial conditions from a GLORYS source with salinity NaN in a block of ocean.

    The GLORYS mask comes from sea-surface height, which has data there, so the source
    calls the block ocean. The NaN starts at the surface, where no fill reaches it, and
    the masked regrid carries it onto the target points around the block.
    """
    source = xr.open_dataset(download_test_data("GLORYS_coarse_test_data.nc")).load()
    block = (abs(source["latitude"] - 55) < 1.5) & (abs(source["longitude"]) < 1.5)
    source["so"] = source["so"].where(~block)
    source.to_netcdf(tmp_path / "glorys.nc")
    source.close()
    grid = Grid(
        nx=8,
        ny=8,
        size_x=400,
        size_y=400,
        center_lon=0,
        center_lat=55,
        rot=10,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    ic = InitialConditions(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={"name": "GLORYS", "path": tmp_path / "glorys.nc"},
        use_dask=use_dask,
        **kwargs,
    )
    return grid, ic


@skip_xesmf
def test_nan_at_a_wet_point_in_the_source_raises_instead_of_becoming_zero(
    tmp_path, use_dask
):
    """A variable the source leaves NaN at ocean points is an error, not a 0.

    Initial conditions used to write such a NaN as 0 (e.g. silicate and DIC of 0 at
    ocean points from a GLODAP leak) without a message. Without dask the error is
    raised while the object is built; with dask, when the variable is computed.
    """
    match = r"salt has \d+ NaN value.* at ocean points"
    if use_dask:
        _, ic = _ic_with_a_salt_hole(tmp_path, use_dask)
        with pytest.raises(ValueError, match=match):
            ic.ds["salt"].compute()
    else:
        with pytest.raises(ValueError, match=match):
            _ic_with_a_salt_hole(tmp_path, use_dask)


@skip_xesmf
def test_bypass_validation_still_fills_a_wet_point_nan_with_zero(tmp_path, use_dask):
    """``bypass_validation=True`` keeps the plain fill, so the hole is written as 0."""
    grid, ic = _ic_with_a_salt_hole(tmp_path, use_dask, bypass_validation=True)

    # Salinity is never 0 in the ocean, so a 0 at a wet point is the filled NaN.
    wet = grid.ds["mask_rho"] == 1
    assert (ic.ds["salt"].where(wet, np.inf) == 0).any()
    assert not ic.ds["salt"].isnull().any()


def test_static_bgc_source_glodap_missing_ts_warns_and_uses_fallback(tmp_path, caplog):
    """When T/S are absent, GLODAP falls back to a uniform 1025 kg/m3 density.

    The fallback is silent no longer: it must log a warning naming the affected
    conversion, matching :class:`WOABGCDataset`'s behaviour for the same case.
    """
    import logging

    from roms_tools.datasets.lat_lon_datasets import GLODAPv2BGCDataset

    glodap_dir = write_synthetic_glodap(tmp_path / "glodap_no_ts", include_ts=False)

    with caplog.at_level(logging.WARNING):
        ds = GLODAPv2BGCDataset(filename=str(glodap_dir)).ds

    assert "temperature/salinity unavailable" in caplog.text

    got_alk = float(ds["TAlk"].isel(depth=2, latitude=10, longitude=5))
    assert got_alk == pytest.approx(2300.0 * 1025.0 / 1000.0, rel=1e-6)


def test_myroms_convention(initial_conditions, use_dask, tmp_path):
    kwargs = {
        "grid": initial_conditions.grid,
        "ini_time": initial_conditions.ini_time,
        "source": initial_conditions.source,
        "prefill": "2d_lateral_fill",
        "regrid_method": "scipy",
        "use_dask": use_dask,
    }
    ic_myroms = InitialConditions(**kwargs, convention="myroms")
    ds = ic_myroms.ds

    for var_name in initial_conditions.ds.data_vars:
        np.testing.assert_allclose(ds[var_name], initial_conditions.ds[var_name])
    assert ds["ocean_time"].attrs["units"] == "seconds since 2000-01-01 00:00:00"
    assert ds["temp"].attrs["time"] == "ocean_time"
    assert ds["Vtransform"] == 2 and ds["Vtransform"].dtype.kind == "i"
    assert ds["Vstretching"] == 4 and ds["Vstretching"].dtype.kind == "i"
    assert ds["hc"] == 250.0

    ini_paths = [
        ic_myroms.save(tmp_path / "ini.nc")[0],
        ic_myroms.physics.save(tmp_path / "ini_physics.nc")[0],
    ]
    for ini_path in ini_paths:
        with xr.open_dataset(ini_path, decode_times=False) as saved:
            assert "abs_time" not in saved

    filepath = tmp_path / "ic.yaml"
    ic_myroms.to_yaml(filepath)
    assert InitialConditions.from_yaml(filepath, use_dask=use_dask) == ic_myroms

    with pytest.raises(ValueError, match="does not support BGC sources"):
        InitialConditions(
            **kwargs,
            convention="myroms",
            bgc_sources=[{"source": {"name": "constants", "constants": {"NO3": 24.0}}}],
            bgc_model=BGCMarbl,
        )


def test_glodap_column_without_temperature_and_salinity_builds_with_density(
    tmp_path, use_dask
):
    """A GLODAP column that has tracers but no temperature or salinity at any depth is
    land to the fill, so the density interpolation still builds.

    The column used to be ocean in the tracers' eyes while T/S stayed NaN there, and
    the build raised ``NaN values found in regridded field``. Real GLODAPv2.2016b has
    five such columns; here the nearest column of every ROMS grid point has no T/S.
    """
    grid = _ic_grid()
    # The 1 degree synthetic GLODAP grid of ``write_synthetic_glodap``.
    lat_axis, lon_axis = np.arange(35.0, 76.0), np.arange(-30.0, 31.0)
    lon_rho = (grid.ds["lon_rho"].values + 180.0) % 360.0 - 180.0
    no_ts = {
        (np.abs(lat_axis - lat).argmin(), np.abs(lon_axis - lon).argmin())
        for lat, lon in zip(grid.ds["lat_rho"].values.ravel(), lon_rho.ravel())
    }

    def field_fn(name, values):
        if name in ("temperature", "salinity"):
            for i, j in no_ts:
                values[:, i, j] = np.nan
        return values

    glodap_dir = write_synthetic_glodap(tmp_path / "glodap_no_ts", field_fn=field_fn)
    ic = InitialConditions(
        grid=grid,
        ini_time=datetime(2021, 6, 29),
        source={
            "name": "GLORYS",
            "path": Path(download_test_data("GLORYS_coarse_test_data.nc")),
        },
        bgc_sources=[
            {
                "source": {"name": "GLODAP", "path": str(glodap_dir)},
                "use_vars": ["ALK", "DIC"],
            }
        ],
        bgc_model=BGCMarbl,
        bgc_interpolation_method="density",
        use_dask=use_dask,
    )
    for name in ("ALK", "DIC"):
        assert np.isfinite(ic.ds[name].values).all(), name


@pytest.mark.parametrize(
    ("blend_m", "expected"),
    [(None, BOTTOM_FILL_BLEND_M), (0.0, 0.0), (np.inf, np.inf)],
    ids=["default", "zero", "inf"],
)
def test_bottom_fill_blend_m_reaches_the_glodap_bgc_fill(
    tmp_path, monkeypatch, use_dask, blend_m, expected
):
    """``bottom_fill_blend_m`` is the blend length the GLODAP BGC source is filled with.

    The option used to be accepted by this source and ignored. The GLODAP fill is
    wrapped to record the ``blend_m`` it is called with: 25 m by default, and the
    value given otherwise (0 and ``inf`` included, as neither may fall back to the
    default).
    """
    calls = []
    original = GLODAPv2BGCDataset.extrapolate_deepest_to_bottom

    def record(self, blend_m=BOTTOM_FILL_BLEND_M):
        calls.append(blend_m)
        return original(self, blend_m=blend_m)

    monkeypatch.setattr(GLODAPv2BGCDataset, "extrapolate_deepest_to_bottom", record)

    glodap_dir = write_synthetic_glodap(tmp_path / "glodap")
    kwargs = {} if blend_m is None else {"bottom_fill_blend_m": blend_m}
    InitialConditions(
        grid=_ic_grid(),
        ini_time=datetime(2021, 6, 29),
        source={
            "name": "GLORYS",
            "path": Path(download_test_data("GLORYS_coarse_test_data.nc")),
        },
        bgc_sources=[
            {
                "source": {"name": "GLODAP", "path": str(glodap_dir)},
                "use_vars": ["ALK", "DIC"],
            }
        ],
        bgc_model=BGCMarbl,
        use_dask=use_dask,
        bypass_validation=True,
        **kwargs,
    )

    assert calls == [expected]
