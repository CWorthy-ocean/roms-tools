import logging
import textwrap
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from conftest import calculate_data_hash
from roms_tools import Grid, SurfaceForcing
from roms_tools.datasets.download import download_test_data
from roms_tools.setup.utils import RECIPE_ATTR, RawDataSource


@pytest.fixture
def grid_that_straddles_dateline():
    """Fixture for creating a domain that straddles the dateline and lies within the
    bounds of the regional ERA5 data.
    """
    grid = Grid(
        nx=20,
        ny=20,
        size_x=1800,
        size_y=2400,
        center_lon=-10,
        center_lat=61,
        rot=20,
    )

    return grid


@pytest.fixture
def grid_that_straddles_dateline_but_is_too_big_for_regional_test_data():
    """Fixture for creating a domain that straddles the dateline but exceeds the bounds
    of the regional ERA5 data.

    Centered east of dateline.
    """
    grid = Grid(
        nx=5,
        ny=5,
        size_x=2000,
        size_y=2400,
        center_lon=10,
        center_lat=61,
        rot=20,
    )

    return grid


@pytest.fixture
def another_grid_that_straddles_dateline_but_is_too_big_for_regional_test_data():
    """Fixture for creating a domain that straddles the dateline but exceeds the bounds
    of the regional ERA5 data.

    Centered west of dateline. This one was hard to catch for the nan_check for a long
    time, but should work now.
    """
    grid = Grid(
        nx=5,
        ny=5,
        size_x=1950,
        size_y=2400,
        center_lon=-30,
        center_lat=61,
        rot=25,
    )

    return grid


@pytest.fixture
def grid_that_lies_east_of_dateline_less_than_five_degrees_away():
    """Fixture for creating a domain that lies east of Greenwich meridian, but less than
    5 degrees away.

    We care about the 5 degree mark because it decides whether the code handles the
    longitudes as straddling the dateline or not.
    """
    grid = Grid(
        nx=5,
        ny=5,
        size_x=500,
        size_y=2000,
        center_lon=10,
        center_lat=61,
        rot=0,
    )

    return grid


@pytest.fixture
def grid_that_lies_east_of_dateline_more_than_five_degrees_away():
    """Fixture for creating a domain that lies east of Greenwich meridian, more than 5
    degrees away.

    We care about the 5 degree mark because it decides whether the code handles the
    longitudes as straddling the dateline or not.
    """
    grid = Grid(
        nx=5,
        ny=5,
        size_x=500,
        size_y=2400,
        center_lon=15,
        center_lat=61,
        rot=0,
    )

    return grid


@pytest.fixture
def grid_that_lies_west_of_dateline_less_than_five_degrees_away():
    """Fixture for creating a domain that lies west of Greenwich meridian, less than 5
    degrees away.

    We care about the 5 degree mark because it decides whether the code handles the
    longitudes as straddling the dateline or not.
    """
    grid = Grid(
        nx=5,
        ny=5,
        size_x=700,
        size_y=2400,
        center_lon=-15,
        center_lat=61,
        rot=0,
    )

    return grid


@pytest.fixture
def grid_that_lies_west_of_dateline_more_than_five_degrees_away():
    """Fixture for creating a domain that lies west of Greenwich meridian, more than 5
    degrees away.

    We care about the 5 degree mark because it decides whether the code handles the
    longitudes as straddling the dateline or not.
    """
    grid = Grid(
        nx=5,
        ny=5,
        size_x=1000,
        size_y=2400,
        center_lon=-25,
        center_lat=61,
        rot=0,
    )

    return grid


def _test_successful_initialization(
    grid: Grid,
    start_time: datetime,
    end_time: datetime,
    source: RawDataSource,
    coarse_grid_mode: str,
    use_dask: bool,
    caplog,
):
    with caplog.at_level(logging.INFO):
        sfc_forcing = SurfaceForcing(
            grid=grid,
            start_time=start_time,
            end_time=end_time,
            source=source,
            correct_radiation=True,
            wind_dropoff=True,
            coarse_grid_mode=coarse_grid_mode,
            use_dask=use_dask,
        )

        assert sfc_forcing.grid == grid
        assert sfc_forcing.start_time == start_time
        assert sfc_forcing.end_time == end_time
        assert sfc_forcing.type == "physics"
        assert sfc_forcing.source == source
        assert sfc_forcing.correct_radiation
        assert sfc_forcing.wind_dropoff

        if coarse_grid_mode == "always":
            assert sfc_forcing.use_coarse_grid
            assert (
                "Data will be interpolated onto the grid coarsened by factor 2."
                in caplog.text
            )
        elif coarse_grid_mode == "never":
            assert not sfc_forcing.use_coarse_grid
            assert "Data will be interpolated onto the fine grid." in caplog.text

        assert isinstance(sfc_forcing.ds, xr.Dataset)
        assert "uwnd" in sfc_forcing.ds
        assert "vwnd" in sfc_forcing.ds
        assert "swrad" in sfc_forcing.ds
        assert "lwrad" in sfc_forcing.ds
        assert "Tair" in sfc_forcing.ds
        assert "qair" in sfc_forcing.ds
        assert "rain" in sfc_forcing.ds
        assert sfc_forcing.ds.coords["time"].attrs["units"] == "days"

        assert sfc_forcing.ds.attrs["source"] == source["name"]
        assert sfc_forcing.ds.attrs["correct_radiation"] == "True"
        assert sfc_forcing.ds.attrs["wind_dropoff"] == "True"


@pytest.mark.parametrize(
    "grid_fixture",
    [
        "grid_that_straddles_dateline",
        "grid_that_lies_east_of_dateline_less_than_five_degrees_away",
        "grid_that_lies_east_of_dateline_more_than_five_degrees_away",
        "grid_that_lies_west_of_dateline_less_than_five_degrees_away",
        "grid_that_lies_west_of_dateline_more_than_five_degrees_away",
    ],
)
def test_successful_initialization_with_regional_data(
    grid_fixture, request, use_dask, caplog
):
    """Test the initialization of SurfaceForcing with regional ERA5 data.

    The test is performed twice:
    - First with the default fine grid.
    - Then with the coarse grid enabled.
    """
    fname = Path(download_test_data("ERA5_regional_test_data.nc"))
    grid = request.getfixturevalue(grid_fixture)

    for coarse_grid_mode in ["always", "never"]:
        _test_successful_initialization(
            grid=grid,
            start_time=datetime(2020, 1, 31),
            end_time=datetime(2020, 2, 2),
            source={"name": "ERA5", "path": fname, "climatology": False},
            coarse_grid_mode=coarse_grid_mode,
            use_dask=use_dask,
            caplog=caplog,
        )


@pytest.mark.parametrize(
    "grid_fixture",
    [
        "grid_that_straddles_dateline",
        "grid_that_lies_east_of_dateline_less_than_five_degrees_away",
        "grid_that_lies_east_of_dateline_more_than_five_degrees_away",
        "grid_that_lies_west_of_dateline_less_than_five_degrees_away",
        "grid_that_lies_west_of_dateline_more_than_five_degrees_away",
        "grid_that_straddles_dateline_but_is_too_big_for_regional_test_data",
        "another_grid_that_straddles_dateline_but_is_too_big_for_regional_test_data",
        "grid_that_straddles_180_degree_meridian",
    ],
)
def test_successful_initialization_with_global_data(
    grid_fixture, request, use_dask, caplog
):
    """Test initialization of SurfaceForcing with global data.

    Verifies that the SurfaceForcing object is correctly initialized with global data,
    including the correct handling of the grid and physics data. Checks both coarse and
    fine grid initialization.
    """
    fname = Path(download_test_data("ERA5_global_test_data.nc"))
    grid = request.getfixturevalue(grid_fixture)

    for coarse_grid_mode in ["always", "never"]:
        _test_successful_initialization(
            grid=grid,
            start_time=datetime(2020, 1, 31),
            end_time=datetime(2020, 2, 2),
            source={"name": "ERA5", "path": fname, "climatology": False},
            coarse_grid_mode=coarse_grid_mode,
            use_dask=use_dask,
            caplog=caplog,
        )


@pytest.mark.parametrize(
    "grid_fixture",
    [
        "grid_that_straddles_dateline_but_is_too_big_for_regional_test_data",
        "another_grid_that_straddles_dateline_but_is_too_big_for_regional_test_data",
    ],
)
def test_nan_detection_initialization_with_regional_data(
    grid_fixture, request, use_dask
):
    """Test handling of a grid that extends beyond the source data coverage.

    Both regrid paths reject a grid that outruns the regional ERA5 data, with
    different messages: the default (no-prefill xESMF) path raises an explicit
    coverage error ("extends beyond ...") before extrapolating, while the scipy
    fallback (no xESMF) propagates NaNs and is caught by the NaN check.
    """
    start_time = datetime(2020, 1, 31)
    end_time = datetime(2020, 2, 2)

    fname = Path(download_test_data("ERA5_regional_test_data.nc"))

    grid = request.getfixturevalue(grid_fixture)

    for coarse_grid_mode in ["always", "never"]:
        with pytest.raises(ValueError, match="extends beyond|NaN values found"):
            SurfaceForcing(
                grid=grid,
                coarse_grid_mode=coarse_grid_mode,
                start_time=start_time,
                end_time=end_time,
                source={"name": "ERA5", "path": fname},
                use_dask=use_dask,
            )


def test_physics_prefill_and_regrid_options(grid_that_straddles_dateline, use_dask):
    """Physics default is no-prefill masked xESMF (scipy fallback); the legacy
    scipy + 2d_lateral_fill path still works and produces different output.
    """
    from roms_tools.processing_methods import _xesmf_available

    fname = Path(download_test_data("ERA5_regional_test_data.nc"))
    common = dict(
        grid=grid_that_straddles_dateline,
        start_time=datetime(2020, 1, 31),
        end_time=datetime(2020, 2, 2),
        source={"name": "ERA5", "path": fname},
        use_dask=use_dask,
    )
    fields = ["uwnd", "swrad", "Tair", "qair", "rain"]

    # Default: no prefill; engine resolves to xESMF iff available.
    default = SurfaceForcing(**common)
    assert default.prefill is None
    assert default._regrid.use_xesmf == _xesmf_available()
    for var in fields:
        assert not bool(default.ds[var].isnull().any())

    # Legacy path (pre-change behavior) still works.
    legacy = SurfaceForcing(**common, prefill="2d_lateral_fill", regrid_method="scipy")
    assert legacy.prefill == "2d_lateral_fill"
    assert not legacy._regrid.use_xesmf
    for var in fields:
        assert not bool(legacy.ds[var].isnull().any())

    # The regrid/prefill choice actually changes the output (the "test that would
    # have changed" for the new default).
    if _xesmf_available():
        assert not np.allclose(
            default.ds["uwnd"].values, legacy.ds["uwnd"].values, equal_nan=True
        )


@pytest.mark.parametrize(
    "source, sf_type, restoring_forces",
    [
        (
            {
                "name": "UNIFIED",
                "path": "coarsened_UNIFIED_bgc_dataset_v2_1.nc",
                "climatology": True,
            },
            "bgc",
            None,
        ),
        (
            {"name": "CESM_REGRIDDED", "path": "CESM_surface_global_test_data.nc"},
            "bgc",
            None,
        ),
        (
            {
                "name": "UNIFIED",
                "path": "coarsened_UNIFIED_bgc_dataset_v2_1.nc",
                "climatology": True,
            },
            "restoring",
            ["sss"],
        ),
        (
            {"name": "SODA", "path": "coarsened_OceanSODA_dataset.nc"},
            "restoring",
            ["sDIC", "sALK"],
        ),
    ],
)
def test_bgc_restoring_default_regrid_path(source, sf_type, restoring_forces, use_dask):
    """bgc/restoring build NaN-free under the *default* masked-xESMF regrid.

    The regression fixtures pin these to scipy + 2d_lateral_fill for byte-
    reproducibility, so this guards the actual default path (which users get) --
    in particular that each source's dim ordering / mask flows through xESMF
    without error.
    """
    from roms_tools.processing_methods import _xesmf_available

    grid = Grid(
        nx=5, ny=5, size_x=1800, size_y=2400, center_lon=180, center_lat=61, rot=20
    )
    src = {**source, "path": Path(download_test_data(source["path"]))}
    kwargs = dict(
        grid=grid,
        start_time=datetime(2020, 2, 1),
        end_time=datetime(2020, 2, 1),
        source=src,
        type=sf_type,
        coarse_grid_mode="never",
        use_dask=use_dask,
    )
    if restoring_forces is not None:
        kwargs["restoring_forces"] = restoring_forces

    # No regrid_method/prefill args -> the default (masked xESMF + extrapolation,
    # scipy + nearest-neighbor fallback without xESMF).
    sf = SurfaceForcing(**kwargs)
    assert sf.prefill is None
    assert sf._regrid.use_xesmf == _xesmf_available()
    assert len(sf.ds.data_vars) > 0
    for var in sf.ds.data_vars:
        assert not bool(sf.ds[var].isnull().any()), f"{var} has NaNs"


def test_no_longitude_intersection_initialization_with_regional_data(
    grid_that_straddles_180_degree_meridian, use_dask
):
    """Test initialization of SurfaceForcing with a grid that straddles the 180°
    meridian.

    Ensures ValueError is raised when the longitude range does not intersect with the
    dataset.
    """
    start_time = datetime(2020, 1, 31)
    end_time = datetime(2020, 2, 2)

    fname = Path(download_test_data("ERA5_regional_test_data.nc"))

    for coarse_grid_mode in ["always", "never"]:
        with pytest.raises(
            ValueError, match="Selected longitude range does not intersect with dataset"
        ):
            SurfaceForcing(
                grid=grid_that_straddles_180_degree_meridian,
                coarse_grid_mode=coarse_grid_mode,
                start_time=start_time,
                end_time=end_time,
                source={"name": "ERA5", "path": fname},
                use_dask=use_dask,
            )


def test_start_time_end_time_error(use_dask):
    """Test error when start_time and end_time are not both provided or both None."""
    # Case 1: Only start_time provided
    with pytest.raises(
        ValueError, match="Both `start_time` and `end_time` must be provided together"
    ):
        SurfaceForcing(
            grid=None,
            start_time=datetime(2022, 1, 1),
            end_time=None,  # end_time is None, should raise an error
            source={"name": "ERA5", "path": "era5_data.nc"},
            use_dask=use_dask,
        )

    # Case 2: Only end_time provided
    with pytest.raises(
        ValueError, match="Both `start_time` and `end_time` must be provided together"
    ):
        SurfaceForcing(
            grid=None,
            start_time=None,  # start_time is None, should raise an error
            end_time=datetime(2022, 1, 2),
            source={"name": "ERA5", "path": "era5_data.nc"},
            use_dask=use_dask,
        )


def test_start_time_end_time_warning(grid_that_straddles_dateline, use_dask, caplog):
    """Test that a warning is triggered when both start_time and end_time are None."""
    fname = Path(download_test_data("ERA5_regional_test_data.nc"))

    with caplog.at_level(logging.INFO):
        SurfaceForcing(
            grid=grid_that_straddles_dateline,
            start_time=None,
            end_time=None,
            source={"name": "ERA5", "path": fname},
            use_dask=use_dask,
        )

    # Verify the warning message in the log
    assert (
        "Both `start_time` and `end_time` are None. No time filtering will be applied to the source data."
        in caplog.text
    )


@pytest.mark.parametrize(
    "name, fname, type, restoring_forces, climatology",
    [
        ("ERA5", "ERA5_regional_test_data.nc", "physics", None, False),
        (
            "CESM_REGRIDDED",
            "CESM_surface_global_test_data_climatology.nc",
            "bgc",
            None,
            True,
        ),
        ("UNIFIED", "coarsened_UNIFIED_bgc_dataset_v2_1.nc", "bgc", None, True),
        ("WOA", "WOA_2018_quarterDeg_coarsened.nc", "restoring", ["sss"], True),
        (
            "UNIFIED",
            "coarsened_UNIFIED_bgc_dataset_v2_1.nc",
            "restoring",
            ["sss"],
            True,
        ),
        (
            "SODA",
            "coarsened_OceanSODA_dataset.nc",
            "restoring",
            ["sDIC", "sALK"],
            False,
        ),
    ],
)
def test_nans_filled_in(
    grid_that_straddles_dateline,
    name,
    fname,
    type,
    restoring_forces,
    climatology,
    use_dask,
):
    """Test that the surface forcing fields contain no NaNs.

    The test is performed twice:
    - First with the default fine grid.
    - Then with the coarse grid enabled.
    """
    start_time = datetime(2020, 1, 31)
    end_time = datetime(2020, 2, 2)

    fname = Path(download_test_data(fname))
    print(fname)
    print(type)
    print(name)

    for coarse_grid_mode in ["always", "never"]:
        sfc_forcing = SurfaceForcing(
            grid=grid_that_straddles_dateline,
            coarse_grid_mode=coarse_grid_mode,
            start_time=start_time,
            end_time=end_time,
            source={"name": name, "path": fname, "climatology": climatology},
            type=type,
            restoring_forces=restoring_forces,
            use_dask=use_dask,
        )

        # Check that no NaNs are in surface forcing fields (they could make ROMS blow up)
        # Note that ROMS-Tools should replace NaNs with a fill value after the nan_check has successfully
        # completed; the nan_check passes if there are NaNs only over land
        for var in sfc_forcing.ds.data_vars:
            assert not sfc_forcing.ds[var].isnull().any().values.item()


def _surface_forcing_with_a_hole_in_rain(
    grid, tmp_path, use_dask, coarse_grid_mode, hole=True, **kwargs
):
    """Surface forcing from an ERA5 source with a block of NaN in the ocean.

    ``hole=False`` leaves the source as it is, for a control.

    ERA5's source mask is taken from the sea surface temperature, so a block of NaN in
    the precipitation, which the construction-time check does not look at, is ocean to
    the source mask: nothing fills it and it reaches the target points around it.
    """
    era5 = xr.open_dataset(download_test_data("ERA5_regional_test_data.nc")).load()
    if hole:
        era5["tp"][:, 66:86, 150:170] = np.nan  # around the centre of the grid
    fname = tmp_path / f"era5_{'with' if hole else 'without'}_a_hole.nc"
    era5.to_netcdf(fname)
    era5.close()
    return SurfaceForcing(
        grid=grid,
        coarse_grid_mode=coarse_grid_mode,
        start_time=datetime(2020, 1, 31),
        end_time=datetime(2020, 2, 2),
        source={"name": "ERA5", "path": fname},
        use_dask=use_dask,
        **kwargs,
    )


@pytest.mark.parametrize("coarse_grid_mode", ["always", "never"])
def test_nan_at_a_wet_point_in_surface_forcing_raises_instead_of_becoming_zero(
    grid_that_straddles_dateline, tmp_path, use_dask, coarse_grid_mode
):
    """A surface field the source leaves NaN at ocean points is an error, not a 0.

    Surface forcing used to write such a NaN as 0 (no rain at ocean points) without a
    message. Without dask the error is raised while the object is built; with dask,
    when the variable is computed. Both the fine and the coarse mask are exercised.
    """
    match = r"rain has \d+ NaN value.* at ocean points"
    if use_dask:
        sfc_forcing = _surface_forcing_with_a_hole_in_rain(
            grid_that_straddles_dateline, tmp_path, use_dask, coarse_grid_mode
        )
        with pytest.raises(ValueError, match=match):
            sfc_forcing.ds["rain"].compute()
    else:
        with pytest.raises(ValueError, match=match):
            _surface_forcing_with_a_hole_in_rain(
                grid_that_straddles_dateline, tmp_path, use_dask, coarse_grid_mode
            )


def test_surface_forcing_bypass_validation_still_fills_a_wet_point_nan_with_zero(
    grid_that_straddles_dateline, tmp_path, use_dask
):
    """``bypass_validation=True`` keeps the plain fill, so the hole is written as 0."""
    sfc_forcing = _surface_forcing_with_a_hole_in_rain(
        grid_that_straddles_dateline,
        tmp_path,
        use_dask,
        "never",
        bypass_validation=True,
    )

    control = _surface_forcing_with_a_hole_in_rain(
        grid_that_straddles_dateline, tmp_path, use_dask, "never", hole=False
    )

    # Rain is 0 over land and sometimes at sea, so count the zeros at ocean points
    # against a build from the source without the hole.
    wet = grid_that_straddles_dateline.ds["mask_rho"] == 1
    rain = sfc_forcing.ds["rain"].compute()
    assert not rain.isnull().any()
    n_zero = int((rain.where(wet, 1.0) == 0).sum())
    n_zero_control = int((control.ds["rain"].compute().where(wet, 1.0) == 0).sum())
    assert n_zero > n_zero_control


@pytest.mark.parametrize(
    "bgc_surface_forcing_fixture",
    [
        "bgc_surface_forcing_from_climatology",
        "bgc_surface_forcing_from_unified_climatology",
    ],
)
def test_time_attr_climatology(bgc_surface_forcing_fixture, request):
    """Test that the 'cycle_length' attribute is present in the time coordinate of the
    BGC dataset when using climatology data.
    """
    bgc_surface_forcing = request.getfixturevalue(bgc_surface_forcing_fixture)
    for time_coord in ["iron_time", "dust_time", "nox_time", "nhy_time"]:
        assert hasattr(
            bgc_surface_forcing.ds[time_coord],
            "cycle_length",
        )
    assert hasattr(bgc_surface_forcing.ds, "climatology")


def test_time_attr(bgc_surface_forcing):
    """Test that the 'cycle_length' attribute is not present in the time coordinate of
    the BGC dataset when not using climatology data.
    """
    for time_coord in ["iron_time", "dust_time", "nox_time", "nhy_time"]:
        assert not hasattr(
            bgc_surface_forcing.ds[time_coord],
            "cycle_length",
        )
    assert not hasattr(bgc_surface_forcing.ds, "climatology")


@pytest.mark.parametrize(
    "surface_forcing_fixture",
    [
        "restoring_surface_forcing_from_unified_climatology",
        "restoring_surface_forcing_from_woa_climatology",
        "restoring_surface_forcing_from_soda",
    ],
)
def test_time_attr_climatology_restoring(surface_forcing_fixture, request):
    """Test that the 'cycle_length' attribute is present in the time coordinate of the
    salinity restoring forces dataset when using climatology data, but not in sDIC and sALK
    restoring forces, when the data is not climatolgy.
    """
    restoring_surface_forcing = request.getfixturevalue(surface_forcing_fixture)
    if "sss" in restoring_surface_forcing.ds:
        time_coord = "sss_time"
        assert hasattr(
            restoring_surface_forcing.ds[time_coord],
            "cycle_length",
        )
        assert hasattr(restoring_surface_forcing.ds, "climatology")
    if "sDIC" in restoring_surface_forcing.ds:
        for time_coord in ["sDIC_time", "sALK_time"]:
            assert "cycle_length" not in restoring_surface_forcing.ds[time_coord].attrs
            assert "climatolgy" not in restoring_surface_forcing.ds.attrs


@pytest.mark.parametrize(
    "sfc_forcing_fixture, expected_name, expected_climatology, expected_fname",
    [
        (
            "bgc_surface_forcing",
            "CESM_REGRIDDED",
            False,
            Path(download_test_data("CESM_surface_global_test_data.nc")),
        ),
        (
            "bgc_surface_forcing_from_climatology",
            "CESM_REGRIDDED",
            True,
            Path(download_test_data("CESM_surface_global_test_data_climatology.nc")),
        ),
        (
            "bgc_surface_forcing_from_unified_climatology",
            "UNIFIED",
            True,
            Path(download_test_data("coarsened_UNIFIED_bgc_dataset_v2_1.nc")),
        ),
        (
            "bgc_surface_forcing_from_mbl_co2",
            "MBL_co2",
            False,
            Path(download_test_data("mbl_co2_bgc_dataset.nc")),
        ),
    ],
)
def test_surface_forcing_creation(
    sfc_forcing_fixture, expected_name, expected_climatology, expected_fname, request
):
    """Test the creation and initialization of the SurfaceForcing object with BGC.

    Verifies that the SurfaceForcing object is properly created with correct attributes.
    Ensures that expected variables are present in the dataset and that attributes match
    the given configurations.
    """
    sfc_forcing = request.getfixturevalue(sfc_forcing_fixture)

    assert sfc_forcing.ds is not None
    if expected_name == "MBL_co2":
        for var_name in ["xco2_air", "xco2_air_alt"]:
            assert var_name in sfc_forcing.ds
    else:
        for var_name in ["iron", "dust", "nox", "nhy"]:
            assert var_name in sfc_forcing.ds

    assert sfc_forcing.start_time == datetime(2020, 2, 1)
    assert sfc_forcing.end_time == datetime(2020, 2, 1)
    assert sfc_forcing.type == "bgc"
    assert sfc_forcing.source == {
        "name": expected_name,
        "path": expected_fname,
        "climatology": expected_climatology,
    }
    assert not sfc_forcing.use_coarse_grid
    assert sfc_forcing.ds.attrs["source"] == expected_name
    if expected_name == "MBL_co2":
        for time_coord in ["xco2_time"]:
            assert sfc_forcing.ds.coords[time_coord].attrs["units"] == "days"
    else:
        for time_coord in ["iron_time", "dust_time", "nox_time", "nhy_time"]:
            assert sfc_forcing.ds.coords[time_coord].attrs["units"] == "days"


@pytest.mark.parametrize(
    "sfc_forcing_fixture, expected_name, expected_climatology, expected_fname",
    [
        (
            "restoring_surface_forcing_from_woa_climatology",
            "WOA",
            True,
            Path(download_test_data("WOA_2018_quarterDeg_coarsened.nc")),
        ),
        (
            "restoring_surface_forcing_from_unified_climatology",
            "UNIFIED",
            True,
            Path(download_test_data("coarsened_UNIFIED_bgc_dataset_v2_1.nc")),
        ),
        (
            "restoring_surface_forcing_from_soda",
            "SODA",
            False,
            Path(download_test_data("coarsened_OceanSODA_dataset.nc")),
        ),
    ],
)
def test_surface_forcing_creation_restoring(
    sfc_forcing_fixture, expected_name, expected_climatology, expected_fname, request
):
    """Test the creation and initialization of the SurfaceForcing object for restoring.

    Verifies that the SurfaceForcing object is properly created with correct attributes.
    Ensures that expected variables are present in the dataset and that attributes match
    the given configurations.
    """
    sfc_forcing = request.getfixturevalue(sfc_forcing_fixture)

    assert sfc_forcing.ds is not None
    for var_name in sfc_forcing.restoring_forces:
        assert var_name in sfc_forcing.ds

    assert sfc_forcing.start_time == datetime(2020, 2, 1)
    assert sfc_forcing.end_time == datetime(2020, 2, 1)
    assert sfc_forcing.type == "restoring"
    assert sfc_forcing.source == {
        "name": expected_name,
        "path": expected_fname,
        "climatology": expected_climatology,
    }
    assert not sfc_forcing.use_coarse_grid
    assert sfc_forcing.ds.attrs["source"] == expected_name
    if expected_name in ["WOA", "UNIFIED"]:
        time_coord = "sss_time"
        assert sfc_forcing.ds.coords[time_coord].attrs["units"] == "days"
    if expected_name in ["SODA"]:
        for time_coord in ["sDIC_time", "sALK_time"]:
            assert sfc_forcing.ds.coords[time_coord].attrs["units"] == "days"


def test_surface_forcing_pco2_replication(bgc_surface_forcing_from_mbl_co2):
    """Test whether pco2_air and pco2_air_alt is the same after processing."""
    sfc_forcing = bgc_surface_forcing_from_mbl_co2
    xr.testing.assert_allclose(
        sfc_forcing.ds.xco2_air, sfc_forcing.ds.xco2_air_alt, rtol=1.0e-5
    )


def test_computed_missing_optional_fields(bgc_surface_forcing_from_unified_climatology):
    ds = bgc_surface_forcing_from_unified_climatology.ds

    # Use tight tolerances because 'nox' and 'nhy' can have values order 1e-12

    # 'nhy' was missing in the source data and should have been filled with a constant default value
    assert np.allclose(ds.nhy.std(), 0.0, rtol=1e-13, atol=1e-13), (
        "NHy should be constant across space and time"
    )
    # 'nox' was present in the source data and should show spatial or temporal variability
    assert ds.nox.std() > 1e-13, "NOx should vary across space and time"


def test_determine_usage_coarse_grid():
    # ERA5 data with 1/4 degree resolution spanning [-50E, 30E] and [40N, 80N]
    fname = download_test_data("ERA5_regional_test_data.nc")

    # at 50N, 1/4 degree of longitude is about 17.87 km; to automatically use the coarse grid, the ROMS grid needs to be of resolution < 17.87km / 2 = 8.9km
    grid_10km = Grid(
        nx=3, ny=3, size_x=30, size_y=30, center_lon=-10, center_lat=50, rot=0
    )
    surface_forcing = SurfaceForcing(
        grid=grid_10km,
        start_time=datetime(2020, 2, 1),
        end_time=datetime(2020, 2, 2),
        source={"name": "ERA5", "path": fname},
    )
    assert not surface_forcing.use_coarse_grid

    grid_7km = Grid(
        nx=3, ny=3, size_x=21, size_y=21, center_lon=-10, center_lat=50, rot=0
    )
    surface_forcing = SurfaceForcing(
        grid=grid_7km,
        start_time=datetime(2020, 2, 1),
        end_time=datetime(2020, 2, 2),
        source={"name": "ERA5", "path": fname},
    )
    assert surface_forcing.use_coarse_grid

    # at 70N, 1/4 degree of longitude is about 9.5 km; to automatically use the coarse grid, the ROMS grid needs to be of resolution < 9.5km / 2 = 4.75km
    grid_7km = Grid(
        nx=3, ny=3, size_x=21, size_y=21, center_lon=-10, center_lat=70, rot=0
    )
    surface_forcing = SurfaceForcing(
        grid=grid_7km,
        start_time=datetime(2020, 2, 1),
        end_time=datetime(2020, 2, 2),
        source={"name": "ERA5", "path": fname},
    )
    assert not surface_forcing.use_coarse_grid

    grid_4km = Grid(
        nx=3, ny=3, size_x=12, size_y=12, center_lon=-10, center_lat=70, rot=0
    )
    surface_forcing = SurfaceForcing(
        grid=grid_4km,
        start_time=datetime(2020, 2, 1),
        end_time=datetime(2020, 2, 2),
        source={"name": "ERA5", "path": fname},
    )
    assert surface_forcing.use_coarse_grid


def test_apply_wind_correction(surface_forcing):
    uwnd = surface_forcing.ds["uwnd"]
    vwnd = surface_forcing.ds["vwnd"]

    prev_coords = surface_forcing.target_coords.copy()
    uwnd_corr, vwnd_corr = surface_forcing._apply_wind_correction(uwnd, vwnd)

    assert isinstance(uwnd_corr, xr.DataArray)
    assert isinstance(vwnd_corr, xr.DataArray)

    # sanity check that the degrees conversion doesn't change the coords on our xarray
    assert prev_coords == surface_forcing.target_coords

    # Wind correction should not increase magnitude
    assert (abs(uwnd_corr) <= abs(uwnd)).all()
    assert (abs(vwnd_corr) <= abs(vwnd)).all()

    # Direction (sign) should be preserved
    assert (np.sign(uwnd_corr) == np.sign(uwnd)).all()
    assert (np.sign(vwnd_corr) == np.sign(vwnd)).all()

    # the ratio should be 1 far away, and 0.6 over/near land
    assert np.isclose((uwnd_corr / uwnd).max(), 1.0)
    assert np.isclose((vwnd_corr / vwnd).max(), 1.0)

    assert np.isclose((uwnd_corr / uwnd).min(), 0.6)
    assert np.isclose((vwnd_corr / vwnd).min(), 0.6)


@pytest.mark.parametrize(
    "sfc_forcing_fixture",
    [
        "surface_forcing",
        "corrected_surface_forcing",
        "surface_forcing_with_wind_dropoff",
        "coarse_surface_forcing",
    ],
)
def test_surface_forcing_plot(sfc_forcing_fixture, request, tmp_path):
    """Test save method."""
    sfc_forcing = request.getfixturevalue(sfc_forcing_fixture)
    sfc_forcing.plot(var_name="uwnd", time=0)


@pytest.mark.parametrize(
    "sfc_forcing_fixture",
    [
        "surface_forcing",
        "corrected_surface_forcing",
        "surface_forcing_with_wind_dropoff",
        "coarse_surface_forcing",
    ],
)
def test_surface_forcing_save(sfc_forcing_fixture, request, tmp_path):
    """Test save method."""
    sfc_forcing = request.getfixturevalue(sfc_forcing_fixture)

    for file_str in ["test_sf", "test_sf.nc"]:
        # Create a temporary filepath using the tmp_path fixture
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            # Test saving without grouping
            saved_filenames = sfc_forcing.save(filepath, group=False)
            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}.nc")
            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()

            # Test saving with grouping
            saved_filenames = sfc_forcing.save(filepath, group=True)
            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}_202002.nc")
            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()


@pytest.mark.parametrize(
    "sfc_forcing_fixture",
    [
        "bgc_surface_forcing",
        "bgc_surface_forcing_from_climatology",
        "bgc_surface_forcing_from_unified_climatology",
    ],
)
def test_surface_forcing_bgc_plot(sfc_forcing_fixture, request):
    """Test plot method."""
    sfc_forcing = request.getfixturevalue(sfc_forcing_fixture)
    sfc_forcing.plot(var_name="dust", time=0)


def test_surface_forcing_xco2_plot(bgc_surface_forcing_from_mbl_co2):
    """Test plot method."""
    sfc_forcing = bgc_surface_forcing_from_mbl_co2
    sfc_forcing.plot(var_name="xco2_air", time=0)


@pytest.mark.parametrize(
    "sfc_forcing_fixture",
    [
        "bgc_surface_forcing",
        "bgc_surface_forcing_from_mbl_co2",
    ],
)
def test_surface_forcing_bgc_save(sfc_forcing_fixture, request, tmp_path):
    sfc_forcing = request.getfixturevalue(sfc_forcing_fixture)
    """Test save method."""
    for file_str in ["test_sf", "test_sf.nc"]:
        # Create a temporary filepath using the tmp_path fixture
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            # Test saving without grouping
            saved_filenames = sfc_forcing.save(filepath, group=False)
            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}.nc")
            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()

            # Test saving with grouping
            saved_filenames = sfc_forcing.save(filepath, group=True)
            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}_2020.nc")
            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()


@pytest.mark.parametrize(
    "sfc_forcing_fixture",
    [
        "bgc_surface_forcing_from_climatology",
        "bgc_surface_forcing_from_unified_climatology",
    ],
)
def test_surface_forcing_bgc_from_clim_save(sfc_forcing_fixture, tmp_path, request):
    """Test save method."""
    bgc_surface_forcing_from_climatology = request.getfixturevalue(sfc_forcing_fixture)

    for file_str in ["test_sf", "test_sf.nc"]:
        # Create a temporary filepath using the tmp_path fixture
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            # Test saving without grouping
            saved_filenames = bgc_surface_forcing_from_climatology.save(
                filepath, group=False
            )
            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}.nc")
            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()

            # Test saving with grouping
            saved_filenames = bgc_surface_forcing_from_climatology.save(
                filepath, group=True
            )
            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}_clim.nc")
            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()


@pytest.mark.parametrize(
    "sfc_forcing_fixture",
    [
        "restoring_surface_forcing_from_woa_climatology",
        "restoring_surface_forcing_from_unified_climatology",
    ],
)
def test_surface_forcing_restoring_plot(sfc_forcing_fixture, request):
    """Test plot method."""
    sfc_forcing = request.getfixturevalue(sfc_forcing_fixture)
    sfc_forcing.plot(var_name="sss", time=0)


def test_surface_forcing_restoring_DIC_ALK_plot(restoring_surface_forcing_from_soda):
    """Test plot method."""
    restoring_surface_forcing_from_soda.plot(var_name="sDIC", time=0)
    restoring_surface_forcing_from_soda.plot(var_name="sALK", time=0)


def test_surface_forcing_restoring_save(
    restoring_surface_forcing_from_woa_climatology, tmp_path
):
    """Test save method."""
    for file_str in ["test_sf", "test_sf.nc"]:
        # Create a temporary filepath using the tmp_path fixture
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            # Test saving without grouping
            saved_filenames = restoring_surface_forcing_from_woa_climatology.save(
                filepath, group=False
            )
            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}.nc")
            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()

            # Test saving with grouping
            saved_filenames = restoring_surface_forcing_from_woa_climatology.save(
                filepath, group=True
            )
            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}_clim.nc")
            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()


def test_surface_forcing_restoring_DIC_ALK_save(
    restoring_surface_forcing_from_soda, tmp_path
):
    """Test save method."""
    for file_str in ["test_sf", "test_sf.nc"]:
        # Create a temporary filepath using the tmp_path fixture
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            # Test saving without grouping
            saved_filenames = restoring_surface_forcing_from_soda.save(
                filepath, group=False
            )
            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}.nc")
            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()

            # Test saving with grouping
            saved_filenames = restoring_surface_forcing_from_soda.save(
                filepath, group=True
            )
            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}_2020.nc")
            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()


@pytest.mark.parametrize(
    "sfc_forcing_fixture",
    [
        "surface_forcing",
        "coarse_surface_forcing",
        "corrected_surface_forcing",
        "surface_forcing_with_wind_dropoff",
        "bgc_surface_forcing",
        "bgc_surface_forcing_from_climatology",
        "bgc_surface_forcing_from_unified_climatology",
        "restoring_surface_forcing_from_unified_climatology",
        "restoring_surface_forcing_from_woa_climatology",
        "restoring_surface_forcing_from_soda",
        "bgc_surface_forcing_from_mbl_co2",
        "rutgers_surface_forcing",
    ],
)
def test_roundtrip_yaml(sfc_forcing_fixture, request, tmp_path, use_dask):
    """Test that creating an SurfaceForcing object, saving its parameters to yaml file,
    and re-opening yaml file creates the same object.
    """
    sfc_forcing = request.getfixturevalue(sfc_forcing_fixture)

    # Create a temporary filepath using the tmp_path fixture
    file_str = "test_yaml"
    for filepath in [
        tmp_path / file_str,
        str(tmp_path / file_str),
    ]:  # test for Path object and str
        sfc_forcing.to_yaml(filepath)

        sfc_forcing_from_file = SurfaceForcing.from_yaml(filepath, use_dask)

        assert sfc_forcing == sfc_forcing_from_file

        filepath = Path(filepath)
        filepath.unlink()


def test_dataset_carries_the_yaml_that_to_yaml_writes(surface_forcing, tmp_path):
    surface_forcing.to_yaml(tmp_path / "sf.yaml")
    assert surface_forcing.ds.attrs[RECIPE_ATTR] == (tmp_path / "sf.yaml").read_text()


@pytest.mark.parametrize("fmt", ["NETCDF4", "NETCDF3_64BIT_DATA"])
@pytest.mark.parametrize("group", [True, False])
def test_saved_file_carries_the_yaml(surface_forcing, tmp_path, fmt, group):
    (path,) = surface_forcing.save(tmp_path / "sf", group=group, format=fmt)
    with xr.open_dataset(path) as ds:
        assert ds.attrs[RECIPE_ATTR] == surface_forcing.ds.attrs[RECIPE_ATTR]


def test_yaml_attribute_rebuilds_the_dataset(surface_forcing, tmp_path, use_dask):
    path = tmp_path / "from_attr.yaml"
    path.write_text(surface_forcing.ds.attrs[RECIPE_ATTR])
    rebuilt = SurfaceForcing.from_yaml(path, use_dask=use_dask)
    xr.testing.assert_allclose(rebuilt.ds, surface_forcing.ds)


def test_blend_round_trips_through_its_yaml(
    surface_forcing, corrected_surface_forcing, tmp_path, use_dask
):
    from roms_tools import (
        blend_surface_forcing,
        blend_surface_forcing_from_yaml,
        blend_to_yaml,
    )

    blended = blend_surface_forcing(
        surface_forcing,
        corrected_surface_forcing,
        on_missing_primary_var="fallback",
        fill_value=1.0,
    )
    blend_to_yaml(blended, tmp_path / "blend.yaml")
    rebuilt = blend_surface_forcing_from_yaml(tmp_path / "blend.yaml", use_dask)
    xr.testing.assert_allclose(rebuilt, blended)
    assert (
        list(yaml.safe_load_all(rebuilt.attrs[RECIPE_ATTR]))[-1]
        == list(yaml.safe_load_all(blended.attrs[RECIPE_ATTR]))[-1]
    )


def assert_roundtrip_hash_equal(
    sfc_forcing,
    tmp_path,
    use_dask,
    expected_suffix,
):
    yaml_filepath = tmp_path / "test_yaml.yaml"
    filepath1 = tmp_path / "test1.nc"
    filepath2 = tmp_path / "test2.nc"

    sfc_forcing.to_yaml(yaml_filepath)
    sfc_forcing.save(filepath1, group=True)

    sfc_forcing_from_file = SurfaceForcing.from_yaml(yaml_filepath, use_dask=use_dask)
    sfc_forcing_from_file.save(filepath2, group=True)

    base1 = str(Path(filepath1).with_suffix(""))
    base2 = str(Path(filepath2).with_suffix(""))
    expected_filepath1 = f"{base1}_{expected_suffix}.nc"
    expected_filepath2 = f"{base2}_{expected_suffix}.nc"

    hash1 = calculate_data_hash(expected_filepath1)
    hash2 = calculate_data_hash(expected_filepath2)

    assert hash1 == hash2, f"Hashes do not match: {hash1} != {hash2}"

    yaml_filepath.unlink()
    Path(expected_filepath1).unlink()
    Path(expected_filepath2).unlink()


@pytest.mark.parametrize(
    "sfc_forcing_fixture, expected_suffix",
    [
        (
            "surface_forcing",
            "202002",
        ),
        (
            "corrected_surface_forcing",
            "202002",
        ),
        (
            "surface_forcing_with_wind_dropoff",
            "202002",
        ),
        (
            "coarse_surface_forcing",
            "202002",
        ),
        (
            "bgc_surface_forcing",
            "2020",
        ),
        (
            "bgc_surface_forcing_from_climatology",
            "clim",
        ),
        (
            "bgc_surface_forcing_from_unified_climatology",
            "clim",
        ),
        (
            "restoring_surface_forcing_from_unified_climatology",
            "clim",
        ),
        (
            "restoring_surface_forcing_from_woa_climatology",
            "clim",
        ),
        (
            "bgc_surface_forcing_from_mbl_co2",
            "2020",
        ),
        (
            "restoring_surface_forcing_from_soda",
            "2020",
        ),
    ],
)
def test_files_have_same_hash(
    sfc_forcing_fixture,
    expected_suffix,
    request,
    tmp_path,
    use_dask,
):
    sfc_forcing = request.getfixturevalue(sfc_forcing_fixture)

    assert_roundtrip_hash_equal(
        sfc_forcing=sfc_forcing,
        tmp_path=tmp_path,
        use_dask=use_dask,
        expected_suffix=expected_suffix,
    )


def test_from_yaml_missing_surface_forcing(tmp_path, use_dask):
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
            match="No SurfaceForcing configuration found in the YAML file.",
        ):
            SurfaceForcing.from_yaml(yaml_filepath, use_dask=use_dask)
        yaml_filepath = Path(yaml_filepath)
        yaml_filepath.unlink()


@pytest.mark.skip("Temporary skip until memory consumption issue is addressed. # TODO")
@pytest.mark.stream
@pytest.mark.use_dask
def test_surface_forcing_arco(surface_forcing_arco, tmp_path):
    """One big integration test for cloud-based ERA5 data because the streaming takes a
    long time.
    """
    # Test plotting
    surface_forcing_arco.plot(var_name="uwnd", time=0)

    # Roundtrip yaml
    yaml_filepath = tmp_path / "test_yaml.yaml"
    surface_forcing_arco.to_yaml(yaml_filepath)
    sfc_forcing_from_yaml = SurfaceForcing.from_yaml(yaml_filepath, use_dask=True)
    assert surface_forcing_arco == sfc_forcing_from_yaml

    # Compare hashes
    filepath1 = tmp_path / "test1.nc"
    filepath2 = tmp_path / "test2.nc"
    surface_forcing_arco.save(filepath1, group=True)
    sfc_forcing_from_yaml.save(filepath2, group=True)
    filepath_str1 = str(Path(filepath1).with_suffix(""))
    filepath_str2 = str(Path(filepath2).with_suffix(""))
    expected_filepath1 = f"{filepath_str1}_202002.nc"
    expected_filepath2 = f"{filepath_str2}_202002.nc"
    hash1 = calculate_data_hash(expected_filepath1)
    hash2 = calculate_data_hash(expected_filepath2)
    assert hash1 == hash2, f"Hashes do not match: {hash1} != {hash2}"

    yaml_filepath.unlink()
    Path(expected_filepath1).unlink()
    Path(expected_filepath2).unlink()


@pytest.mark.skip("Temporary skip until memory consumption issue is addressed. # TODO")
@pytest.mark.stream
@pytest.mark.use_dask
@pytest.mark.use_gcsfs
def test_default_era5_dataset_loading(small_grid: Grid) -> None:
    """Verify the default ERA5 dataset is loaded when a path is not provided."""
    start_time = datetime(2020, 2, 1)
    end_time = datetime(2020, 2, 2)

    sf = SurfaceForcing(
        grid=small_grid,
        source={"name": "ERA5"},
        type="physics",
        start_time=start_time,
        end_time=end_time,
        use_dask=True,
    )

    expected_vars = {"uwnd", "vwnd", "swrad", "lwrad", "Tair", "rain"}
    assert set(sf.ds.data_vars).issuperset(expected_vars)


def test_era5_default_path_requires_dask(small_grid: Grid, caplog) -> None:
    """Omitting a path for ERA5 defaults to the ARCO cloud path (resolved via
    `resolve_era5_source` in `_get_data`) and requires `use_dask=True`.

    Regression test for the dedup of `SurfaceForcing`'s ERA5 default-path
    logic into the shared `resolve_era5_source` helper: this doesn't touch
    the network, since the `use_dask` check fires before any streaming.
    """
    start_time = datetime(2020, 2, 1)
    end_time = datetime(2020, 2, 2)

    with (
        caplog.at_level(logging.INFO),
        pytest.raises(
            ValueError, match="Cloud-based ERA5 access requires `use_dask=True`"
        ),
    ):
        SurfaceForcing(
            grid=small_grid,
            source={"name": "ERA5"},
            type="physics",
            start_time=start_time,
            end_time=end_time,
            use_dask=False,
        )

    assert "defaulting to ARCO ERA5 dataset on Google Cloud" in caplog.text


@pytest.fixture
def rutgers_surface_forcing(surface_forcing, use_dask):
    """The `surface_forcing` fixture written for Rutgers ROMS."""
    return SurfaceForcing(
        grid=surface_forcing.grid,
        start_time=surface_forcing.start_time,
        end_time=surface_forcing.end_time,
        source=surface_forcing.source,
        correct_radiation=False,
        coarse_grid_mode="never",
        prefill="2d_lateral_fill",
        regrid_method="scipy",
        convention="rutgers",
        use_dask=use_dask,
    )


def test_rutgers_convention(surface_forcing, rutgers_surface_forcing, tmp_path):
    ds = surface_forcing.ds
    ds_rutgers = rutgers_surface_forcing.ds

    for var_name in ["uwnd", "vwnd", "qair", "lwrad"]:
        assert var_name not in ds_rutgers
    np.testing.assert_allclose(ds_rutgers["Uwind"], ds["uwnd"])
    np.testing.assert_allclose(ds_rutgers["Vwind"], ds["vwnd"])
    np.testing.assert_allclose(ds_rutgers["lwrad_down"], ds["lwrad"])
    np.testing.assert_allclose(ds_rutgers["rain"], ds["rain"] * 10 / 86400, rtol=1e-6)

    # relative humidity as a fraction, computed before regridding so that it stays
    # within the source range (at most about 1) where regridding absolute humidity
    # and air temperature separately would not
    assert 0 <= ds_rutgers["Qair"].min() and ds_rutgers["Qair"].max() <= 1.001

    # sea level pressure in millibar, written only for Rutgers ROMS
    assert "Pair" in ds_rutgers and "pair" not in ds_rutgers
    assert "pair" not in ds and "Pair" not in ds
    assert 900 < ds_rutgers["Pair"].min() and ds_rutgers["Pair"].max() < 1100
    assert ds_rutgers["Pair"].attrs["units"] == "millibar"

    # time units with the reference date, and the time variable of each field
    filepath = rutgers_surface_forcing.save(tmp_path / "rutgers_frc.nc", group=False)[0]
    with xr.open_dataset(filepath, decode_times=False) as saved:
        for time_name in ["time", "rad_time"]:
            assert saved[time_name].attrs["units"] == "days since 2000-01-01 00:00:00"
        # abs_time is dropped from the file, which Rutgers ROMS would read as the time
        assert "abs_time" not in saved and "abs_time" in ds_rutgers.coords
        for var_name in ["Uwind", "Vwind", "Tair", "Qair", "rain", "Pair"]:
            assert saved[var_name].attrs["time"] == "time"
        for var_name in ["swrad", "lwrad_down"]:
            assert saved[var_name].attrs["time"] == "rad_time"


def test_rutgers_convention_missing_pair(surface_forcing, use_dask, tmp_path):
    path = tmp_path / "era5_no_msl.nc"
    with xr.open_dataset(surface_forcing.source["path"]) as era5:
        era5.drop_vars("msl").to_netcdf(path)

    with pytest.raises(ValueError, match="sea level pressure"):
        SurfaceForcing(
            grid=surface_forcing.grid,
            start_time=surface_forcing.start_time,
            end_time=surface_forcing.end_time,
            source={"name": "ERA5", "path": path},
            correct_radiation=False,
            coarse_grid_mode="never",
            prefill="2d_lateral_fill",
            regrid_method="scipy",
            convention="rutgers",
            use_dask=use_dask,
        )


def test_rutgers_convention_restoring(use_dask):
    sfc_forcing = SurfaceForcing(
        grid=Grid(
            nx=5,
            ny=5,
            size_x=1800,
            size_y=2400,
            center_lon=180,
            center_lat=61,
            rot=20,
        ),
        start_time=datetime(2020, 2, 1),
        end_time=datetime(2020, 2, 1),
        source={
            "name": "WOA",
            "path": Path(download_test_data("WOA_2018_quarterDeg_coarsened.nc")),
            "climatology": True,
        },
        type="restoring",
        restoring_forces=["sss"],
        convention="rutgers",
        use_dask=use_dask,
    )

    assert "sss" not in sfc_forcing.ds
    assert sfc_forcing.ds["SSS"].attrs["time"] == "sss_time"
    # climatology, cycled from TIME_REF in Rutgers ROMS
    assert sfc_forcing.ds["sss_time"].attrs["units"] == "days"
    assert sfc_forcing.ds["sss_time"].attrs["cycle_length"] == 365.25


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"convention": "Rutgers"}, "must be 'ucla' or 'rutgers'"),
        ({"convention": "rutgers", "type": "bgc"}, "supports type='physics'"),
        ({"convention": "rutgers", "coarse_grid_mode": "always"}, "coarse grid"),
    ],
)
def test_rutgers_convention_errors(kwargs, match, use_dask):
    grid = Grid(nx=2, ny=2, size_x=500, size_y=500, center_lon=0, center_lat=55, rot=10)
    with pytest.raises(ValueError, match=match):
        SurfaceForcing(
            grid=grid,
            start_time=datetime(2020, 2, 1),
            end_time=datetime(2020, 2, 2),
            source={"name": "ERA5", "path": "era5.nc"},
            use_dask=use_dask,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# CONUS404 (curvilinear source)
# ---------------------------------------------------------------------------

from roms_tools.processing_methods import _xesmf_available  # noqa: E402
from roms_tools.tests.conus404_test_utils import (  # noqa: E402
    synthetic_conus404,
    write_conus404_store,
)

# A curvilinear source is regridded with xESMF; the scipy engine cannot
# interpolate on a 2D source grid, so there is nothing to fall back to.
requires_xesmf = pytest.mark.skipif(
    not _xesmf_available(), reason="curvilinear regridding requires xesmf"
)

CONUS404_START = datetime(2020, 6, 15, 3)
CONUS404_END = datetime(2020, 6, 15, 9)
# Centre of the synthetic patch built below.
CONUS404_CENTER = (-124.0, 36.0)


@pytest.fixture(scope="module")
def synthetic_conus404_store(tmp_path_factory):
    """A synthetic CONUS404 zarr store large enough to contain a small ROMS grid."""
    ds, _ = synthetic_conus404(
        ny=100,
        nx=120,
        ntime=24,
        center_lon=CONUS404_CENTER[0],
        center_lat=CONUS404_CENTER[1],
        rot_deg=15.0,
    )
    return write_conus404_store(
        tmp_path_factory.mktemp("conus404_sf") / "synthetic", ds, fmt="zarr"
    )


def _conus404_grid(size_km: float, center=None) -> Grid:
    lon, lat = center or CONUS404_CENTER
    return Grid(
        nx=12,
        ny=12,
        size_x=size_km,
        size_y=size_km,
        center_lon=lon,
        center_lat=lat,
        rot=0,
    )


@requires_xesmf
def test_conus404_surface_forcing_structure(synthetic_conus404_store):
    """A grid inside the footprint produces the standard physics variable set."""
    sfc = SurfaceForcing(
        grid=_conus404_grid(150),
        start_time=CONUS404_START,
        end_time=CONUS404_END,
        source={"name": "CONUS404", "path": str(synthetic_conus404_store)},
        type="physics",
        correct_radiation=False,
        use_dask=True,
    )
    assert set(sfc.ds.data_vars) == {
        "uwnd",
        "vwnd",
        "swrad",
        "lwrad",
        "Tair",
        "qair",
        "rain",
    }
    assert "rad_time" in sfc.ds.coords
    assert sfc.ds.attrs["source"] == "CONUS404"


@requires_xesmf
def test_conus404_rad_time_is_shifted_thirty_minutes(synthetic_conus404_store):
    """CONUS404 radiation is a backward hourly mean, like ERA5's."""
    sfc = SurfaceForcing(
        grid=_conus404_grid(150),
        start_time=CONUS404_START,
        end_time=CONUS404_END,
        source={"name": "CONUS404", "path": str(synthetic_conus404_store)},
        type="physics",
        correct_radiation=False,
        use_dask=True,
    )
    np.testing.assert_allclose(
        sfc.ds.rad_time.values, sfc.ds.time.values - 30 / 60 / 24
    )


@requires_xesmf
def test_conus404_metadata_reports_no_extrapolation(synthetic_conus404_store):
    """The curvilinear path bypasses RegridConfig, so the attrs must say so."""
    sfc = SurfaceForcing(
        grid=_conus404_grid(150),
        start_time=CONUS404_START,
        end_time=CONUS404_END,
        source={"name": "CONUS404", "path": str(synthetic_conus404_store)},
        type="physics",
        correct_radiation=False,
        use_dask=True,
    )
    assert sfc.ds.attrs["extrap_method"] == "None"
    assert sfc.ds.attrs["prefill"] == "None"
    assert sfc.ds.attrs["regrid_method"] == "xesmf"


@requires_xesmf
def test_conus404_outside_footprint_is_nan(synthetic_conus404_store, caplog):
    """A grid outrunning the source is partially NaN, not extrapolated or zeroed.

    The NaNs are the coverage signal that ``roms_tools.blend_surface_forcing``
    uses to know where a second source must fill in, so they must survive to ``ds`` (no NaN-to-zero substitution, no wet-point NaN
    validation error). The partial coverage is logged as a warning, since ROMS
    cannot run on the result as it stands.
    """
    footprint_warning = "outside the CONUS404 footprint"
    with caplog.at_level(logging.WARNING):
        inside = SurfaceForcing(
            grid=_conus404_grid(150),
            start_time=CONUS404_START,
            end_time=CONUS404_END,
            source={"name": "CONUS404", "path": str(synthetic_conus404_store)},
            type="physics",
            correct_radiation=False,
            use_dask=True,
        )
    assert not bool(inside.ds["qair"].isnull().any())
    assert footprint_warning not in caplog.text

    caplog.clear()
    # Shift the grid north-west so roughly half of it leaves the patch.
    with caplog.at_level(logging.WARNING):
        straddling = SurfaceForcing(
            grid=_conus404_grid(300, center=(-125.6, 37.6)),
            start_time=CONUS404_START,
            end_time=CONUS404_END,
            source={"name": "CONUS404", "path": str(synthetic_conus404_store)},
            type="physics",
            correct_radiation=False,
            use_dask=True,
        )
    covered = straddling.ds["qair"].isel(time=0).notnull().values
    assert 0.0 < covered.mean() < 1.0, (
        f"expected partial coverage, got {covered.mean():.3f}"
    )
    n_outside = int((~covered).sum())
    assert f"{n_outside} of {covered.size} surface forcing grid points" in caplog.text
    assert footprint_warning in caplog.text
    assert straddling.ds.attrs["nan_outside_source_footprint"] == "True"
    # Every variable shares the footprint.
    for var_name in straddling.ds.data_vars:
        np.testing.assert_array_equal(
            straddling.ds[var_name].isel(time=0).notnull().values, covered
        )


@requires_xesmf
def test_conus404_grid_outside_footprint_raises(synthetic_conus404_store):
    """A grid with no coverage at all is rejected when the object is built.

    The grid sits ~50 km north of the patch: outside the footprint, but within the
    margin used to subset the source, so the bounding-box check does not catch it.
    Without the coverage check this built fine and only failed at ``save()``, with
    an error that blamed gaps in the source record.
    """
    grid = Grid(
        nx=8, ny=8, size_x=40, size_y=40, center_lon=-124.0, center_lat=38.3, rot=0
    )
    with pytest.raises(ValueError, match="entirely outside the CONUS404 footprint"):
        SurfaceForcing(
            grid=grid,
            start_time=CONUS404_START,
            end_time=CONUS404_END,
            source={"name": "CONUS404", "path": str(synthetic_conus404_store)},
            type="physics",
            correct_radiation=False,
            coarse_grid_mode="never",
            use_dask=True,
        )


@requires_xesmf
def test_conus404_time_step_with_no_data_raises_at_save(tmp_path):
    """A time step that is NaN everywhere on the grid is an error, raised at save.

    NaN outside the footprint is kept by design, but a record with no value at
    all means the source has nothing for this grid then; writing it would hand
    ROMS a forcing record of pure NaN.
    """
    ds, _ = synthetic_conus404(
        ny=100,
        nx=120,
        ntime=24,
        center_lon=CONUS404_CENTER[0],
        center_lat=CONUS404_CENTER[1],
        rot_deg=15.0,
    )
    ds["T2"][5] = np.nan  # one record with no 2 m temperature anywhere
    store = write_conus404_store(tmp_path / "gappy", ds, fmt="zarr")
    sfc = SurfaceForcing(
        grid=_conus404_grid(150),
        start_time=CONUS404_START,
        end_time=CONUS404_END,
        source={"name": "CONUS404", "path": str(store)},
        type="physics",
        correct_radiation=False,
        use_dask=True,
    )
    with pytest.raises(ValueError, match="Tair is NaN at every grid point"):
        sfc.save(tmp_path / "out")
    assert not list(tmp_path.glob("out*.nc"))


@requires_xesmf
def test_conus404_surface_forcing_blends_with_a_global_product(
    synthetic_conus404_store,
):
    """End to end: a straddling CONUS404 SurfaceForcing filled from a second product."""
    from roms_tools import blend_surface_forcing

    primary = SurfaceForcing(
        grid=_conus404_grid(300, center=(-125.6, 37.6)),
        start_time=CONUS404_START,
        end_time=CONUS404_END,
        source={"name": "CONUS404", "path": str(synthetic_conus404_store)},
        type="physics",
        correct_radiation=False,
        use_dask=True,
    )
    # A stand-in global product: constant everywhere, same grid/time/attrs.
    fallback_ds = primary.ds.fillna(0.0) * 0.0 + 1.0
    fallback_ds = fallback_ds.assign_coords(rad_time=primary.ds["rad_time"])
    fallback_ds.attrs = dict(primary.ds.attrs, source="ERA5")

    blended = blend_surface_forcing(primary, fallback_ds, blend_width_km=50.0)
    covered = primary.ds["qair"].isel(time=0).notnull().values
    assert not bool(blended["qair"].isnull().any())
    # Outside the footprint: pure fallback.
    assert (blended["qair"].isel(time=0).values[~covered] == 1.0).all()
    assert blended.attrs["blend_method"] == "feathered"
    assert blended.attrs["fallback_source"] == "ERA5"


@requires_xesmf
def test_conus404_correct_radiation_raises(synthetic_conus404_store):
    """The ERA5 correction climatology cannot be matched to a curvilinear grid."""
    with pytest.raises(ValueError, match="not supported for the CONUS404 source"):
        SurfaceForcing(
            grid=_conus404_grid(150),
            start_time=CONUS404_START,
            end_time=CONUS404_END,
            source={"name": "CONUS404", "path": str(synthetic_conus404_store)},
            type="physics",
            correct_radiation=True,
            use_dask=True,
        )


@requires_xesmf
def test_conus404_climatology_raises(synthetic_conus404_store):
    with pytest.raises(ValueError, match="'climatology' must be 'False'"):
        SurfaceForcing(
            grid=_conus404_grid(150),
            start_time=CONUS404_START,
            end_time=CONUS404_END,
            source={
                "name": "CONUS404",
                "path": str(synthetic_conus404_store),
                "climatology": True,
            },
            type="physics",
            correct_radiation=False,
            use_dask=True,
        )


def test_conus404_scipy_engine_raises(synthetic_conus404_store):
    with pytest.raises(ValueError, match="requires the xESMF regrid engine"):
        SurfaceForcing(
            grid=_conus404_grid(150),
            start_time=CONUS404_START,
            end_time=CONUS404_END,
            source={"name": "CONUS404", "path": str(synthetic_conus404_store)},
            type="physics",
            correct_radiation=False,
            use_dask=True,
            regrid_method="scipy",
        )


@requires_xesmf
def test_conus404_default_path_requires_dask():
    """The default (cloud) store cannot be read eagerly."""
    with pytest.raises(ValueError, match="requires `use_dask=True`"):
        SurfaceForcing(
            grid=_conus404_grid(150),
            start_time=CONUS404_START,
            end_time=CONUS404_END,
            source={"name": "CONUS404"},
            type="physics",
            correct_radiation=False,
            use_dask=False,
        )


@requires_xesmf
def test_conus404_roundtrip_yaml(synthetic_conus404_store, tmp_path):
    """The source dict, including an explicit store path, survives to_yaml.

    The path is passed as a ``Path`` because ``normalize_paths`` reconstitutes any
    path-like string as a ``Path`` on load, so a ``str`` in would not compare equal
    coming out. That applies to every local source, not just this one.
    """
    sfc = SurfaceForcing(
        grid=_conus404_grid(150),
        start_time=CONUS404_START,
        end_time=CONUS404_END,
        source={"name": "CONUS404", "path": synthetic_conus404_store},
        type="physics",
        correct_radiation=False,
        use_dask=True,
    )
    filepath = tmp_path / "conus404_surface_forcing.yaml"
    sfc.to_yaml(filepath)
    restored = SurfaceForcing.from_yaml(filepath, use_dask=True)
    assert sfc == restored


@pytest.mark.stream
@pytest.mark.use_s3fs
@pytest.mark.use_dask
def test_conus404_streaming_from_osn():
    """Read the real CONUS404 store. Structure and plausibility only."""
    sfc = SurfaceForcing(
        grid=_conus404_grid(200),
        start_time=datetime(2020, 6, 15, 0),
        end_time=datetime(2020, 6, 15, 2),
        source={"name": "CONUS404"},
        type="physics",
        correct_radiation=False,
        use_dask=True,
    )
    assert sfc.source["path"].startswith("s3://hytest/")
    ds = sfc.ds.compute()
    assert set(ds.data_vars) == {
        "uwnd",
        "vwnd",
        "swrad",
        "lwrad",
        "Tair",
        "qair",
        "rain",
    }
    # Physically plausible ranges, deliberately loose.
    assert -60.0 < float(ds["Tair"].min()) and float(ds["Tair"].max()) < 60.0
    assert 0.0 <= float(ds["swrad"].min()) and float(ds["swrad"].max()) < 1400.0
    assert 50.0 < float(ds["lwrad"].max()) < 700.0
    assert 0.0 < float(ds["qair"].max()) < 0.06
    assert float(np.abs(ds["uwnd"]).max()) < 80.0
