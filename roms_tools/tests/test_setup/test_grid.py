import copy
import importlib.metadata
import logging
import textwrap
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest
import xarray as xr
from matplotlib.collections import PathCollection, QuadMesh
from scipy.ndimage import label
from shapely.geometry import box

import roms_tools.plot
from conftest import calculate_file_hash
from roms_tools import Grid
from roms_tools.constants import (
    MAXIMUM_GRID_SIZE,
    R_EARTH,
    UPPER_BOUND_THETA_B,
    UPPER_BOUND_THETA_S,
)
from roms_tools.datasets.custom_topography import ScatteredTopography
from roms_tools.datasets.download import download_test_data
from roms_tools.setup.grid import add_classic_grid_variables
from roms_tools.setup.mask import _close_narrow_channels, add_mask
from roms_tools.setup.topography import (
    _compute_rfactor,
    _make_raw_topography_from_points,
)
from roms_tools.vertical_coordinate import compute_depth_coordinates, sigma_stretch

try:
    import xesmf  # type: ignore
except ImportError:
    xesmf = None


@pytest.fixture()
def counter_clockwise_rotated_grid():
    grid = Grid(
        nx=1, ny=1, size_x=100, size_y=100, center_lon=-20, center_lat=0, rot=20
    )

    return grid


@pytest.fixture()
def clockwise_rotated_grid():
    grid = Grid(
        nx=1, ny=1, size_x=100, size_y=100, center_lon=-20, center_lat=0, rot=-20
    )

    return grid


@pytest.fixture()
def grid_that_straddles_dateline_with_shifted_global_etopo_data():
    grid = Grid(
        nx=5,
        ny=5,
        size_x=1000,
        size_y=1000,
        center_lon=0,
        center_lat=0,
        rot=20,
        topography_source={
            "name": "ETOPO5",
            "path": download_test_data("etopo5_coarsened_and_shifted.nc"),
        },
    )

    return grid


@pytest.fixture()
def grid_that_straddles_dateline_with_global_srtm15_data():
    grid = Grid(
        nx=5,
        ny=5,
        size_x=1000,
        size_y=1000,
        center_lon=0,
        center_lat=0,
        rot=20,
        topography_source={
            "name": "SRTM15",
            "path": download_test_data("srtm15_coarsened.nc"),
        },
    )

    return grid


@pytest.fixture()
def grid_that_straddles_180_degree_meridian_with_shifted_global_etopo_data():
    grid = Grid(
        nx=5,
        ny=5,
        size_x=1000,
        size_y=1000,
        center_lon=180,
        center_lat=0,
        rot=20,
        topography_source={
            "name": "ETOPO5",
            "path": download_test_data("etopo5_coarsened_and_shifted.nc"),
        },
    )

    return grid


@pytest.fixture()
def grid_that_straddles_180_degree_meridian_with_global_srtm15_data():
    grid = Grid(
        nx=5,
        ny=5,
        size_x=1000,
        size_y=1000,
        center_lon=180,
        center_lat=0,
        rot=20,
        topography_source={
            "name": "SRTM15",
            "path": download_test_data("srtm15_coarsened.nc"),
        },
    )

    return grid


@pytest.fixture()
def grid_with_emod_data():
    grid = Grid(
        nx=2,
        ny=2,
        size_x=32,
        size_y=19.2,
        center_lon=-21.68,
        center_lat=64.325,
        rot=0,
        topography_source={
            "name": "EMOD",
            "path": download_test_data("EMODnet_C2_coarse100.nc"),
        },
    )

    return grid


@pytest.fixture()
def grid_with_gshhs_coastlines():
    iceland_fjord_kwargs = {
        "nx": 80,
        "ny": 40,
        "size_x": 40,
        "size_y": 20,
        "center_lon": -21.76,
        "center_lat": 64.325,
        "rot": 0,
        "N": 3,
    }

    # Make sure all 4 L1 files are downloaded
    _ = download_test_data("GSHHS_l_L1.dbf")
    _ = download_test_data("GSHHS_l_L1.prj")
    _ = download_test_data("GSHHS_l_L1.shx")
    shapefile = download_test_data("GSHHS_l_L1.shp")

    grid = Grid(
        **iceland_fjord_kwargs,
        mask_shapefile=shapefile,
    )

    return grid


def test_grid_creation(grid):
    assert grid.nx == 1
    assert grid.ny == 1
    assert grid.size_x == 100
    assert grid.size_y == 100
    assert grid.center_lon == -20
    assert grid.center_lat == 0
    assert grid.rot == 0
    assert isinstance(grid.ds, xr.Dataset)


@pytest.mark.parametrize(
    "grid_fixture",
    ["grid", "counter_clockwise_rotated_grid", "clockwise_rotated_grid"],
)
def test_coords_relation(grid_fixture, request):
    """Test that the coordinates satisfy the expected relations on a C-grid."""
    grid = request.getfixturevalue(grid_fixture)

    # psi versus rho
    # assert grid.ds.lon_psi.min() < grid.ds.lon_rho.min()
    # assert grid.ds.lon_psi.max() > grid.ds.lon_rho.max()
    # assert grid.ds.lat_psi.min() < grid.ds.lat_rho.min()
    # assert grid.ds.lat_psi.max() > grid.ds.lat_rho.max()

    # Assertion with tolerance is necessary for non-rotated grids
    def assert_larger_equal_than_with_tolerance(value1, value2, tolerance=1e-5):
        assert value1 >= value2 - tolerance

    def assert_smaller_equal_than_with_tolerance(value1, value2, tolerance=1e-5):
        assert value1 <= value2 + tolerance

    # u versus rho
    assert_larger_equal_than_with_tolerance(grid.ds.lon_u.min(), grid.ds.lon_rho.min())
    assert_larger_equal_than_with_tolerance(grid.ds.lat_u.min(), grid.ds.lat_rho.min())
    assert_smaller_equal_than_with_tolerance(grid.ds.lon_u.max(), grid.ds.lon_rho.max())
    assert_smaller_equal_than_with_tolerance(grid.ds.lon_u.max(), grid.ds.lon_rho.max())

    # v versus rho
    assert_larger_equal_than_with_tolerance(grid.ds.lon_v.min(), grid.ds.lon_rho.min())
    assert_larger_equal_than_with_tolerance(grid.ds.lat_v.min(), grid.ds.lat_rho.min())
    assert_smaller_equal_than_with_tolerance(grid.ds.lon_v.max(), grid.ds.lon_rho.max())
    assert_smaller_equal_than_with_tolerance(grid.ds.lon_v.max(), grid.ds.lon_rho.max())


def _bearing(lat1, lon1, lat2, lon2):
    """Initial great-circle bearing from point 1 to point 2, counterclockwise from
    east, in radians. Inputs are in radians.
    """
    dlon = lon2 - lon1
    y = np.sin(dlon) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    return np.pi / 2 - np.arctan2(y, x)


def _xi_bearing(ds: xr.Dataset) -> np.ndarray:
    """Direction of +xi at interior rho-points, in radians counterclockwise from east.

    Averages the spherical bearing from each rho-point toward its high-xi neighbor
    with the reversed bearing toward its low-xi neighbor, independently of the
    planar formula the grid uses.
    """
    lon = np.deg2rad(ds.lon_rho.values)
    lat = np.deg2rad(ds.lat_rho.values)
    here = (lat[:, 1:-1], lon[:, 1:-1])
    forward = _bearing(*here, lat[:, 2:], lon[:, 2:])
    backward = _bearing(*here, lat[:, :-2], lon[:, :-2]) + np.pi
    return np.arctan2(
        np.sin(forward) + np.sin(backward), np.cos(forward) + np.cos(backward)
    )


def _rotated_grid(rot: float) -> Grid:
    return Grid(
        nx=8, ny=8, size_x=400, size_y=400, center_lon=0, center_lat=40, rot=rot
    )


@pytest.mark.parametrize("rot", [-170, -105, -90, 0, 90, 135, 170, 180])
def test_angle_matches_grid_geometry(rot):
    """The stored angle points along the grid's own xi axis at any rotation."""
    grid = _rotated_grid(rot)

    error = grid.ds.angle.values[:, 1:-1] - _xi_bearing(grid.ds)

    assert np.cos(error).min() > np.cos(np.deg2rad(1))


def test_angle_points_west_on_grid_rotated_170_degrees():
    grid = _rotated_grid(170)

    assert (np.cos(grid.ds.angle) < 0).all()


def test_angle_matches_geometry_on_large_high_latitude_grid():
    """A large high-latitude grid rotated well below 90° has cells whose xi axis
    points westward, and the stored angle follows the grid there too.
    """
    grid = Grid(
        nx=20, ny=20, size_x=3000, size_y=3000, center_lon=0, center_lat=65, rot=60
    )
    assert (np.cos(grid.ds.angle) < 0).any()

    error = grid.ds.angle.values[:, 1:-1] - _xi_bearing(grid.ds)

    assert np.cos(error).min() > np.cos(np.deg2rad(1))


def test_coarse_angle_where_angle_wraps_at_180_degrees():
    """Coarsening an angle field that crosses ±180° keeps it near 180°."""
    grid = _rotated_grid(179)
    assert grid.ds.angle.max() - grid.ds.angle.min() > np.pi  # the field wraps

    error = grid.ds.angle_coarse - np.deg2rad(179)

    assert np.cos(error).min() > np.cos(np.deg2rad(5))


def _reverse_stored_angle(path: Path, *, written_by_roms_tools: bool = True) -> int:
    """Shift the angle stored in a grid file by 180 degrees, as older roms-tools did.

    Returns the number of interior rho-points, all of which are now reversed.
    """
    with xr.open_dataset(path) as f:
        ds = f.load()
    ds["angle"] = ds["angle"] - np.pi
    if not written_by_roms_tools:
        del ds.attrs["roms_tools_version"]
    ds.to_netcdf(path)
    return ds["angle"].isel(xi_rho=slice(1, -1)).size


def test_from_file_warns_on_reversed_angle(tmp_path, caplog):
    """A grid file whose angle points against its own xi axis is flagged on load."""
    path = tmp_path / "grid.nc"
    _rotated_grid(135).save(path)

    with caplog.at_level(logging.WARNING):
        Grid(filename=path)
    assert "points against the grid's own xi axis" not in caplog.text

    n_interior = _reverse_stored_angle(path)

    with caplog.at_level(logging.WARNING):
        Grid(filename=path)
    assert (
        f"points against the grid's own xi axis in {n_interior} of {n_interior} "
        in caplog.text
    )
    assert "roms-tools 2.1.0 through 5.4.0" in caplog.text
    assert "Regenerate the grid from its parameters" in caplog.text


def test_from_file_reversed_angle_warning_for_grid_from_another_tool(tmp_path, caplog):
    """A reversed angle in a file roms-tools did not write is flagged without
    telling the user to regenerate it with roms-tools.
    """
    path = tmp_path / "grid.nc"
    _rotated_grid(135).save(path)
    n_interior = _reverse_stored_angle(path, written_by_roms_tools=False)

    with caplog.at_level(logging.WARNING):
        Grid(filename=path)

    assert (
        f"points against the grid's own xi axis in {n_interior} of {n_interior} "
        in caplog.text
    )
    assert "Correct the angle in the grid file" in caplog.text
    assert "roms-tools 2.1.0" not in caplog.text
    assert "Regenerate the grid" not in caplog.text


@pytest.mark.parametrize(
    "grid_fixture",
    [
        "grid_that_straddles_dateline",
        "grid_that_straddles_180_degree_meridian",
        "grid_that_straddles_dateline_with_shifted_global_etopo_data",
        "grid_that_straddles_180_degree_meridian_with_shifted_global_etopo_data",
        "grid_that_straddles_dateline_with_global_srtm15_data",
        "grid_that_straddles_180_degree_meridian_with_global_srtm15_data",
        "grid_with_gshhs_coastlines",
        "grid_with_emod_data",
        "grid_with_closed_channels",
    ],
)
def test_successful_initialization_with_topography(grid_fixture, request):
    grid = request.getfixturevalue(grid_fixture)

    expected_attrs = [
        "nx",
        "ny",
        "size_x",
        "size_y",
        "center_lon",
        "center_lat",
        "rot",
        "N",
        "theta_s",
        "theta_b",
        "hc",
        "topography_source",
        "hmin",
        "mask_shapefile",
        "verbose",
        "straddle",
    ]

    for attr in expected_attrs:
        assert hasattr(grid, attr), f"Missing attribute: {attr}"


def test_plot(grid_that_straddles_180_degree_meridian):
    grid_that_straddles_180_degree_meridian.plot(with_dim_names=False)
    grid_that_straddles_180_degree_meridian.plot(with_dim_names=True)


def test_plot_wide_grid():
    # This grid should be handled via different cartopy projection
    grid = Grid(
        nx=10,
        ny=10,
        size_x=15000,
        size_y=15000,
        center_lon=-161,
        center_lat=14.4,
        rot=-3,
    )
    grid.plot()


@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_plot_along_lat_lon(grid_that_straddles_180_degree_meridian):
    grid_that_straddles_180_degree_meridian.plot(lat=61)
    grid_that_straddles_180_degree_meridian.plot(lon=180)

    with pytest.raises(ValueError, match="Specify either `lat` or `lon`, not both"):
        grid_that_straddles_180_degree_meridian.plot(lat=61, lon=180)


def test_save(tmp_path):
    grid = Grid(
        nx=20, ny=20, size_x=100, size_y=100, center_lon=-20, center_lat=0, rot=0
    )

    for file_str in ["test_grid", "test_grid.nc"]:
        # Create a temporary filepath using the tmp_path fixture
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            saved_filenames = grid.save(filepath)
            # Check if the .nc file was created
            filepath = Path(filepath).with_suffix(".nc")

            assert saved_filenames == [filepath]
            assert filepath.exists()
            # Clean up the .nc file
            filepath.unlink()


def test_raise_if_domain_too_large():
    with pytest.raises(ValueError, match="Domain size exceeds"):
        Grid(
            nx=3,
            ny=3,
            size_x=MAXIMUM_GRID_SIZE + 10,
            size_y=1000,
            center_lon=0,
            center_lat=51.5,
        )
    with pytest.raises(ValueError, match="Domain size exceeds"):
        Grid(
            nx=3,
            ny=3,
            size_x=1000,
            size_y=MAXIMUM_GRID_SIZE + 10,
            center_lon=0,
            center_lat=51.5,
        )

    # test grid with reasonable domain size
    grid = Grid(
        nx=3,
        ny=3,
        size_x=1800,
        size_y=2400,
        center_lon=-21,
        center_lat=61,
        rot=20,
    )
    assert isinstance(grid, Grid)


def test_grid_straddle_crosses_meridian():
    grid = Grid(
        nx=3,
        ny=3,
        size_x=100,
        size_y=100,
        center_lon=0,
        center_lat=61,
        rot=20,
    )
    assert grid.straddle

    grid = Grid(
        nx=3,
        ny=3,
        size_x=100,
        size_y=100,
        center_lon=180,
        center_lat=61,
        rot=20,
    )
    assert not grid.straddle


@pytest.mark.parametrize(
    "grid_fixture",
    [
        "grid",
        "grid_that_straddles_dateline_with_shifted_global_etopo_data",
        "grid_that_straddles_dateline_with_global_srtm15_data",
        "grid_with_gshhs_coastlines",
        "grid_with_emod_data",
        "grid_with_closed_channels",
    ],
)
def test_roundtrip_netcdf(grid_fixture, tmp_path, request):
    """Test that creating a grid, saving it to file, and re-opening it is the same as
    just creating it.
    """
    grid = request.getfixturevalue(grid_fixture)

    for file_str in ["test_grid", "test_grid.nc"]:
        # Create a temporary filepath using the tmp_path fixture
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            grid.save(filepath)

            filepath = Path(filepath)

            # Load the grid from the file
            grid_from_file = Grid(filename=filepath.with_suffix(".nc"))

            # for this test case, filename won't match; that's ok
            grid.filename = grid_from_file.filename

            assert grid == grid_from_file
            xr.testing.assert_equal(grid.ds, grid_from_file.ds)

            # Clean up the .nc file
            (filepath.with_suffix(".nc")).unlink()


def test_grid_save_netcdf3_64bit_data(counter_clockwise_rotated_grid, tmp_path):
    grid = counter_clockwise_rotated_grid
    filepath = tmp_path / "test_grid"

    grid.save(filepath, format="NETCDF3_64BIT_DATA")

    nc_path = filepath.with_suffix(".nc")
    assert nc_path.exists()

    grid_from_file = Grid(filename=nc_path)
    grid.filename = grid_from_file.filename
    assert grid == grid_from_file
    xr.testing.assert_equal(grid.ds, grid_from_file.ds)


@pytest.mark.parametrize(
    "grid_fixture",
    [
        "grid",
        "grid_that_straddles_dateline_with_shifted_global_etopo_data",
        "grid_that_straddles_dateline_with_global_srtm15_data",
        "grid_with_gshhs_coastlines",
        "grid_with_emod_data",
        "grid_with_closed_channels",
    ],
)
def test_roundtrip_yaml(grid_fixture, tmp_path, request):
    """Test that creating a grid, saving its parameters to yaml file, and re-opening
    yaml file creates the same grid.
    """
    grid = request.getfixturevalue(grid_fixture)

    # Create a temporary filepath using the tmp_path fixture
    file_str = "test_yaml"
    for filepath in [
        tmp_path / file_str,
        str(tmp_path / file_str),
    ]:  # test for Path object and str
        grid.to_yaml(filepath)

        grid_from_file = Grid.from_yaml(filepath)

        # null out filename for comparison
        grid.filename = None

        assert grid == grid_from_file
        xr.testing.assert_equal(grid.ds, grid_from_file.ds)

        filepath = Path(filepath)
        filepath.unlink()


@pytest.mark.parametrize(
    "grid_fixture",
    [
        "grid",
        "grid_that_straddles_dateline_with_shifted_global_etopo_data",
        "grid_that_straddles_dateline_with_global_srtm15_data",
        "grid_with_gshhs_coastlines",
        "grid_with_emod_data",
        "grid_with_closed_channels",
    ],
)
def test_roundtrip_from_file_yaml(grid_fixture, tmp_path, request):
    """Test that reading a grid from file and then saving it to yaml works."""
    grid = request.getfixturevalue(grid_fixture)

    filepath = Path(tmp_path / "test.nc")
    grid.save(filepath)

    grid_from_file = Grid(filename=filepath)

    filepath_yaml = Path(tmp_path / "test.yaml")
    grid_from_file.to_yaml(filepath_yaml)

    grid_from_yaml = Grid.from_yaml(filepath_yaml)

    assert grid_from_yaml == grid
    xr.testing.assert_equal(grid.ds, grid_from_yaml.ds)

    filepath.unlink()
    filepath_yaml.unlink()


@pytest.mark.parametrize(
    "grid_fixture",
    [
        "grid",
        "grid_that_straddles_dateline_with_shifted_global_etopo_data",
        "grid_that_straddles_dateline_with_global_srtm15_data",
        "grid_with_gshhs_coastlines",
        "grid_with_emod_data",
        "grid_with_closed_channels",
    ],
)
def test_files_have_same_hash(grid_fixture, tmp_path, request):
    grid = request.getfixturevalue(grid_fixture)

    yaml_filepath = tmp_path / "test_yaml"
    filepath1 = tmp_path / "test1.nc"
    filepath2 = tmp_path / "test2.nc"

    grid.to_yaml(yaml_filepath)
    grid.save(filepath1)

    grid_from_file = Grid.from_yaml(yaml_filepath)
    grid_from_file.save(filepath2)

    hash1 = calculate_file_hash(filepath1)
    hash2 = calculate_file_hash(filepath2)

    assert hash1 == hash2, f"Hashes do not match: {hash1} != {hash2}"

    yaml_filepath.unlink()
    filepath1.unlink()
    filepath2.unlink()


def test_from_yaml_missing_version(tmp_path):
    yaml_content = textwrap.dedent(
        """\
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
            ValueError, match="Version of ROMS-Tools not found in the YAML file."
        ):
            Grid.from_yaml(yaml_filepath)

        yaml_filepath = Path(yaml_filepath)
        yaml_filepath.unlink()


def test_from_yaml_missing_grid(tmp_path):
    roms_tools_version = importlib.metadata.version("roms-tools")

    yaml_content = f"---\nroms_tools_version: {roms_tools_version}\n---\n"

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
            ValueError, match="No Grid configuration found in the YAML file."
        ):
            Grid.from_yaml(yaml_filepath)

        yaml_filepath = Path(yaml_filepath)
        yaml_filepath.unlink()


def test_from_yaml_version_mismatch(tmp_path, caplog):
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

        with caplog.at_level(logging.WARNING):
            Grid.from_yaml(yaml_filepath)

        # Verify the warning message in the log
        assert "Current roms-tools version" in caplog.text

        yaml_filepath = Path(yaml_filepath)
        yaml_filepath.unlink()


# Vertical coordinate tests


def test_invalid_theta_s_value():
    """Test the validation of the theta_s value."""
    with pytest.raises(ValueError):
        Grid(
            nx=2,
            ny=2,
            size_x=500,
            size_y=1000,
            center_lon=0,
            center_lat=55,
            rot=10,
            N=3,
            theta_s=UPPER_BOUND_THETA_S + 1,
        )


@pytest.mark.parametrize("kwargs", [{"vstretching": 6}, {"vtransform": 0}])
def test_invalid_vtransform_vstretching(kwargs):
    """Invalid options raise instead of silently falling back to the defaults."""
    with pytest.raises(ValueError, match="vtransform must be 1 or 2"):
        Grid(
            nx=2,
            ny=2,
            size_x=500,
            size_y=1000,
            center_lon=0,
            center_lat=55,
            **kwargs,
        )


def test_invalid_theta_b_value():
    """Test the validation of the theta_b value."""
    with pytest.raises(ValueError):
        Grid(
            nx=2,
            ny=2,
            size_x=500,
            size_y=1000,
            center_lon=0,
            center_lat=55,
            rot=10,
            N=3,
            theta_b=UPPER_BOUND_THETA_B + 1,
        )


def test_grid_preserves_explicit_zero_stretching_parameters():
    """Explicit zeros are used, not replaced by the defaults."""
    grid = Grid(
        nx=2,
        ny=2,
        size_x=500,
        size_y=1000,
        center_lon=0,
        center_lat=55,
        N=3,
        theta_s=0.0,
        theta_b=0.0,
    )
    assert grid.theta_s == 0.0
    assert grid.theta_b == 0.0
    assert grid.ds.attrs["theta_s"] == 0.0
    assert grid.ds.attrs["theta_b"] == 0.0
    npt.assert_allclose(grid.ds["Cs_r"], -(grid.ds["sigma_r"] ** 2), rtol=1e-6)


def test_update_vertical_coordinate():
    grid = Grid(
        nx=2, ny=2, size_x=500, size_y=1000, center_lon=0, center_lat=55, rot=10
    )

    assert grid.N == 100
    assert grid.theta_s == 5.0
    assert grid.theta_b == 2.0
    assert grid.hc == 300.0
    assert len(grid.ds.s_rho) == 100

    grid.update_vertical_coordinate(N=3, theta_s=10.0, theta_b=1.0, hc=400.0)

    assert grid.N == 3
    assert grid.theta_s == 10.0
    assert grid.theta_b == 1.0
    assert grid.hc == 400.0
    assert len(grid.ds.s_rho) == 3

    grid.update_vertical_coordinate(N=5)

    assert grid.N == 5
    assert grid.theta_s == 10.0
    assert grid.theta_b == 1.0
    assert grid.hc == 400.0
    assert len(grid.ds.s_rho) == 5

    grid.update_vertical_coordinate()

    assert grid.N == 5
    assert grid.theta_s == 10.0
    assert grid.theta_b == 1.0
    assert grid.hc == 400.0
    assert len(grid.ds.s_rho) == 5


def test_plot_vertical_coordinate():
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
    grid.plot_vertical_coordinate(s=-1)
    grid.plot_vertical_coordinate(eta=0)
    grid.plot_vertical_coordinate(xi=0)
    # Test that passing a maximum number of layer contours works
    grid.plot_vertical_coordinate(xi=0, max_nr_layer_contours=2)
    grid.plot_vertical_coordinate(xi=0, max_nr_layer_contours=100)
    # Test that passing a matplotlib.axes.Axes works
    fig, ax = plt.subplots(1, 1)
    grid.plot_vertical_coordinate(s=-1, ax=ax)
    grid.plot_vertical_coordinate(eta=0, ax=ax)

    with pytest.raises(ValueError, match="Exactly one of"):
        grid.plot_vertical_coordinate(s=-1, eta=0)
    with pytest.raises(ValueError, match="Exactly one of"):
        grid.plot_vertical_coordinate(s=-1, xi=0)
    with pytest.raises(ValueError, match="Exactly one of"):
        grid.plot_vertical_coordinate(eta=-1, xi=0)
    with pytest.raises(ValueError, match="Exactly one of"):
        grid.plot_vertical_coordinate(eta=-1, xi=0, s=-1)


# Topography tests


def test_enclosed_regions():
    """Test that there is only one connected wet region after basin filling."""
    grid = Grid(
        nx=100,
        ny=100,
        size_x=1800,
        size_y=2400,
        center_lon=30,
        center_lat=61,
        rot=20,
    )

    reg, nreg = label(grid.ds.mask_rho)
    npt.assert_equal(nreg, 1)


def test_rmax_criterion():
    grid = Grid(
        nx=100,
        ny=100,
        size_x=1800,
        size_y=2400,
        center_lon=30,
        center_lat=61,
        rot=20,
    )
    r_eta, r_xi = _compute_rfactor(grid.ds.h)
    rmax0 = np.max([r_eta.max(), r_xi.max()])
    npt.assert_array_less(rmax0, 0.2)


def test_hmin_criterion_and_update_topography():
    grid = Grid(
        nx=100,
        ny=100,
        size_x=1800,
        size_y=2400,
        center_lon=30,
        center_lat=61,
        rot=20,
        hmin=5.0,
    )

    assert grid.hmin == 5.0
    assert np.less_equal(grid.hmin, grid.ds.h.min())

    grid.update_topography(hmin=10.0)

    assert grid.hmin == 10.0
    assert np.less_equal(grid.hmin, grid.ds.h.min())

    # this should not do anything
    grid.update_topography()

    assert grid.hmin == 10.0
    assert np.less_equal(grid.hmin, grid.ds.h.min())


def test_update_topography_raises_if_grid_loaded_from_file_has_no_source_info():
    fname = download_test_data("grid_created_with_matlab.nc")
    grid = Grid(filename=fname)

    with pytest.raises(
        ValueError,
        match="Topography source information is not available",
    ):
        grid.update_topography(hmin=15)

    with pytest.raises(
        ValueError,
        match="Minimal ocean depth is not available",
    ):
        grid.update_topography(topography_source={"name": "ETOPO5"})


# Mask tests


def test_update_mask():
    iceland_fjord_kwargs = {
        "nx": 80,
        "ny": 40,
        "size_x": 40,
        "size_y": 20,
        "center_lon": -21.76,
        "center_lat": 64.325,
        "rot": 0,
        "N": 3,
    }

    # Make sure all 4 L1 files are downloaded
    _ = download_test_data("GSHHS_l_L1.dbf")
    _ = download_test_data("GSHHS_l_L1.prj")
    _ = download_test_data("GSHHS_l_L1.shx")
    shapefile = download_test_data("GSHHS_l_L1.shp")

    grid = Grid(
        **iceland_fjord_kwargs,
        mask_shapefile=shapefile,
    )

    assert grid.mask_shapefile == shapefile

    # Save original mask
    mask_orig = grid.ds.mask_rho.copy()

    # Update mask (switches to Natural Earth)
    grid.update_mask()

    assert grid.mask_shapefile is None

    # New mask after update
    mask_new = grid.ds.mask_rho.copy()

    assert abs(mask_new - mask_orig).max() == 1, (
        "Mask should change after update_mask()"
    )


def test_close_narrow_channels():
    """Test that close_narrow_channels closes 1-pixel wide water channels.

    Creates a mask with a vertical line of ocean, a small lake connected by a narrow
    channel.
    All narrow channels should be closed by the algorithm.

    """
    # Create a small grid with close_narrow_channels=False to avoid closing during init
    grid = Grid(
        nx=15,
        ny=15,
        size_x=100,
        size_y=100,
        center_lon=-20,
        center_lat=64,
        rot=0,
        N=3,
        close_narrow_channels=False,
    )

    mask_shape = grid.ds["mask_rho"].shape
    mask = np.zeros(mask_shape, dtype=np.int32)

    # Create test mask: vertical ocean line, lower half ocean, small lake with narrow channel
    line_xi = 8
    mask[5:11, line_xi] = 1
    mask[mask_shape[0] // 2 :, :] = 1
    mask[3:6, 4:7] = 1  # Small lake
    mask[4, 6:8] = 1  # Narrow channel connecting lake to ocean

    grid.ds["mask_rho"].values[:] = mask
    mask_before = grid.ds.mask_rho.copy()

    mask_after = _close_narrow_channels(
        grid.ds["mask_rho"],
        max_iterations=10,
    )

    assert mask_after[6, 7] == 0, "Narrow channel at [6, 7] should be closed"
    assert mask_after[6, 9] == 0, "Narrow channel at [6, 9] should be closed"
    assert mask_after[4, 7] == 0, "Lake channel at [4, 7] should be closed"
    assert np.any(mask_before != mask_after), "Mask should have changed"
    assert mask_after.any(), "Mask should not be all zeros"
    assert "mask_u" in grid.ds.variables
    assert "mask_v" in grid.ds.variables


def _assert_closing_only(grid, grid_closed):
    """Assert that closing narrow channels only removes points, never adds."""
    assert grid_closed.ds.mask_rho.any(), "Mask should not be all zeros"
    diff = grid.ds.mask_rho - grid_closed.ds.mask_rho
    assert (diff >= 0).all(), "Filling should only close points, never open them"
    assert (diff > 0).any(), "At least one point should have been closed"


def test_close_narrow_channel_integration():
    # Grid with ETOPO5 bathy
    kwargs = {
        "nx": 15,
        "ny": 15,
        "size_x": 100,
        "size_y": 100,
        "center_lon": -22,
        "center_lat": 64,
        "rot": 0,
        "N": 3,
    }
    _assert_closing_only(Grid(**kwargs), Grid(**kwargs, close_narrow_channels=True))

    # Grid with GSHHS bathy
    kwargs = {
        "nx": 80,
        "ny": 40,
        "size_x": 40,
        "size_y": 20,
        "center_lon": -21.76,
        "center_lat": 64.325,
        "rot": 0,
        "N": 3,
    }
    for ext in ["dbf", "prj", "shx"]:
        download_test_data(f"GSHHS_l_L1.{ext}")
    shapefile = download_test_data("GSHHS_l_L1.shp")

    kwargs["mask_shapefile"] = shapefile
    _assert_closing_only(Grid(**kwargs), Grid(**kwargs, close_narrow_channels=True))


def test_add_mask_shapefile_without_land_in_domain(tmp_path):
    """A shapefile with no land inside the domain gives an all-ocean mask."""
    # land polygon far away from the domain below
    shapefile = tmp_path / "land.shp"
    gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_file(shapefile)

    lon, lat = np.meshgrid(np.linspace(130, 134, 5), np.linspace(16, 20, 5))
    ds = xr.Dataset(
        coords={
            "lon_rho": (("eta_rho", "xi_rho"), lon),
            "lat_rho": (("eta_rho", "xi_rho"), lat),
        }
    )

    ds = add_mask(ds, shapefile=shapefile)

    assert (ds["mask_rho"] == 1).all()


# Boundary tests


def test_mask_topography_boundary():
    """Test that the mask and topography along the grid boundaries (north, south, east,
    west) are identical to the adjacent inland cells.
    """
    # Create a grid with some land along the northern boundary
    grid = Grid(
        nx=10, ny=10, size_x=1000, size_y=1000, center_lon=-20, center_lat=60, rot=0
    )

    # Toopography
    np.testing.assert_array_equal(
        grid.ds.h.isel(eta_rho=0).data, grid.ds.h.isel(eta_rho=1).data
    )
    np.testing.assert_array_equal(
        grid.ds.h.isel(eta_rho=-1).data, grid.ds.h.isel(eta_rho=-2).data
    )
    np.testing.assert_array_equal(
        grid.ds.h.isel(xi_rho=0).data, grid.ds.h.isel(xi_rho=1).data
    )
    np.testing.assert_array_equal(
        grid.ds.h.isel(xi_rho=-1).data, grid.ds.h.isel(xi_rho=-2).data
    )

    # Mask
    np.testing.assert_array_equal(
        grid.ds.mask_rho.isel(eta_rho=0).data, grid.ds.mask_rho.isel(eta_rho=1).data
    )
    np.testing.assert_array_equal(
        grid.ds.mask_rho.isel(eta_rho=-1).data, grid.ds.mask_rho.isel(eta_rho=-2).data
    )
    np.testing.assert_array_equal(
        grid.ds.mask_rho.isel(xi_rho=0).data, grid.ds.mask_rho.isel(xi_rho=1).data
    )
    np.testing.assert_array_equal(
        grid.ds.mask_rho.isel(xi_rho=-1).data, grid.ds.mask_rho.isel(xi_rho=-2).data
    )


def test_grid_copy_with_ds_does_not_mutate_original(grid):
    """
    copy_with_ds should return a new Grid instance with the same metadata
    but a different backing Dataset, leaving the original Grid unchanged.
    """
    orig_ds = grid.ds
    new_ds = orig_ds.isel(xi_rho=slice(0, 2), eta_rho=slice(0, 2))

    new_grid = grid.copy_with_ds(new_ds)

    # New object
    assert new_grid is not grid

    # Dataset replaced on copy
    assert new_grid.ds is new_ds

    # Original grid untouched
    assert grid.ds is orig_ds

    # Metadata preserved (adjust as needed for your Grid attributes)
    for attr in ["nx", "ny", "size_x", "size_y", "center_lon", "center_lat", "rot"]:
        assert getattr(new_grid, attr) == getattr(grid, attr)


# More Grid.from_file() tests


def test_compatability_with_matlab_grid(tmp_path):
    fname = download_test_data("grid_created_with_matlab.nc")

    grid = Grid(filename=fname)

    assert not grid.straddle
    # no vertical coordinate in the file, and none assumed
    assert grid.N is None
    assert grid.theta_s is None
    assert "Cs_r" not in grid.ds
    assert grid.nx == 24
    assert grid.ny == 24
    assert grid.center_lon == -4.1
    assert grid.center_lat == 52.4
    assert grid.rot == 0.0

    expected_coords = set(
        [
            "lat_rho",
            "lon_rho",
            "lat_u",
            "lon_u",
            "lat_v",
            "lon_v",
            "lat_coarse",
            "lon_coarse",
        ]
    )
    actual_coords = set(grid.ds.coords.keys())
    assert actual_coords == expected_coords

    grid.plot()

    for file_str in ["test_grid", "test_grid.nc"]:
        # Create a temporary filepath using the tmp_path fixture
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            # Test saving without partitioning
            _ = grid.save(filepath)

            filepath = Path(filepath)

            # Load the grid from the file
            grid_from_file = Grid(filename=filepath.with_suffix(".nc"))

            # it won't get the filenames right and that's ok; overwrite one
            grid.filename = grid_from_file.filename

            # Assert that the initial grid and the loaded grid are equivalent (including the 'ds' attribute)
            assert grid == grid_from_file

            # Clean up the .nc file
            (filepath.with_suffix(".nc")).unlink()


def test_from_file_with_vertical_coords(grid, tmp_path):
    theta_s = 6.0
    theta_b = 4.0
    hc = 300.0
    N = 10

    grid_copy = copy.deepcopy(grid)
    grid_copy.update_vertical_coordinate(theta_s=theta_s, theta_b=theta_b, hc=hc, N=N)
    Cs_r = grid_copy.ds.Cs_r
    Cs_w = grid_copy.ds.Cs_w
    path = tmp_path / "grid.nc"
    grid_copy.save(path)

    grid_from_file = Grid(filename=path, theta_s=theta_s, theta_b=theta_b, hc=hc, N=N)
    assert np.allclose(grid_from_file.ds.Cs_r, Cs_r)
    assert np.allclose(grid_from_file.ds.Cs_w, Cs_w)
    assert grid_from_file.theta_s == theta_s
    assert grid_from_file.theta_b == theta_b
    assert grid_from_file.hc == hc
    assert grid_from_file.N == N


def test_from_file_with_conflicting_vertical_coords(grid, tmp_path):
    theta_s = 6.0
    theta_b = 4.0
    hc = 300.0
    N = 10

    grid_copy = copy.deepcopy(grid)
    grid_copy.update_vertical_coordinate(theta_s=theta_s, theta_b=theta_b, hc=hc, N=N)

    path = tmp_path / "grid.nc"
    grid_copy.save(path)

    with pytest.raises(ValueError, match="inconsistent with the provided N"):
        Grid(filename=path, theta_s=5.0, theta_b=2.0, hc=300.0, N=100)

    with pytest.raises(ValueError, match="inconsistent with the provided theta_s, "):
        Grid(filename=path, theta_s=5.0, theta_b=2.0, hc=300.0, N=10)


def test_from_file_partial_parameters_raises_error(grid, tmp_path):
    path = tmp_path / "grid.nc"
    grid.save(path)

    with pytest.raises(ValueError, match="must provide all of"):
        Grid(filename=path, theta_s=5.0)


def test_save_myroms_convention(grid, tmp_path, caplog):
    path = tmp_path / "myroms_grid.nc"
    grid.save(path, convention="myroms")
    ds = xr.open_dataset(path)

    n_eta, n_xi = ds.mask_rho.shape
    assert ds.xl.dims == ds.el.dims == ()
    for name in ["mask_psi", "lon_psi", "lat_psi"]:
        assert ds[name].dims == ("eta_psi", "xi_psi")

    pm, pn = ds.pm.values, ds.pn.values
    npt.assert_allclose(ds.xl, np.sum(1 / pm[n_eta // 2, 1:-1]))
    npt.assert_allclose(ds.el, np.sum(1 / pn[1:-1, n_xi // 2]))
    npt.assert_allclose(ds.dndx.values[1, 1:-1], 0.5 * (1 / pn[1, 2:] - 1 / pn[1, :-2]))
    npt.assert_allclose(ds.dmde.values[1:-1, 1], 0.5 * (1 / pm[2:, 1] - 1 / pm[:-2, 1]))
    assert (ds.dndx.values[:, [0, -1]] == 0).all()
    assert (ds.dmde.values[[0, -1], :] == 0).all()

    m = ds.mask_rho.values
    npt.assert_array_equal(
        ds.mask_psi.values, m[:-1, :-1] * m[1:, :-1] * m[:-1, 1:] * m[1:, 1:]
    )

    lat = ds.lat_rho.values
    npt.assert_allclose(
        ds.lat_psi, 0.25 * (lat[:-1, :-1] + lat[1:, :-1] + lat[:-1, 1:] + lat[1:, 1:])
    )

    assert "xl" not in grid.ds
    assert "mask_psi" not in grid.ds
    with pytest.raises(ValueError, match="must be 'ucla' or 'myroms'"):
        grid.save(tmp_path / "invalid", convention="Myroms")

    with caplog.at_level(logging.WARNING):
        reloaded = Grid(filename=path)
    assert "classic ROMS grid layout" not in caplog.text
    xr.testing.assert_equal(reloaded.ds["h"], grid.ds["h"])


def test_save_myroms_convention_straddling_grid(tmp_path):
    """lon_psi is averaged across the Greenwich meridian without a 360-to-0 jump."""
    grid = Grid(nx=4, ny=4, size_x=300, size_y=300, center_lon=0, center_lat=50, N=3)
    assert grid.ds.attrs["straddle"] == "True"
    path = tmp_path / "straddling_grid.nc"
    grid.save(path, convention="myroms")
    lon_psi = xr.open_dataset(path).lon_psi.values
    assert ((0 <= lon_psi) & (lon_psi <= 360)).all()  # a -0 average wraps to 360
    assert (lon_psi > 180).any() and (lon_psi < 180).any()
    assert (
        np.abs(np.diff(np.where(lon_psi > 180, lon_psi - 360, lon_psi), axis=1)).max()
        < 5
    )


def test_add_classic_grid_variables_antimeridian():
    """lon_psi is averaged across the antimeridian of a rotated grid in -180..180."""
    grid = Grid(
        nx=15, ny=25, size_x=800, size_y=1200, center_lon=179.9, center_lat=10, rot=-70
    )
    lon = grid.ds.lon_rho
    ds = grid.ds.assign(lon_rho=xr.where(lon > 180, lon - 360, lon))
    lon_psi = add_classic_grid_variables(ds).lon_psi.values
    assert ((-180 <= lon_psi) & (lon_psi <= 180)).all()
    npt.assert_allclose(
        lon_psi % 360, add_classic_grid_variables(grid.ds).lon_psi.values % 360
    )


def test_myroms_grid(grid, tmp_path, caplog):
    # UCLA-ROMS Vtransform and Vstretching are not written to YAML
    assert "vtransform" not in grid.grid_to_dict()

    # Mimic a myroms grid file: no vertical coordinate, xl/el and psi-point
    # variables, and a descriptive title
    ds = grid.ds.drop_vars(["Cs_r", "Cs_w", "sigma_r", "sigma_w"])
    ds.attrs = {"title": "myroms grid"}
    ds["xl"] = 1.0
    ds["el"] = 1.0
    ds["mask_psi"] = 1.0
    path = tmp_path / "myroms_grid.nc"
    ds.to_netcdf(path)

    with caplog.at_level(logging.WARNING):
        myroms_grid = Grid(filename=path)
    assert "classic ROMS grid layout" in caplog.text
    assert myroms_grid.N is None
    with pytest.raises(ValueError, match="no vertical coordinate"):
        compute_depth_coordinates(myroms_grid.ds)
    with pytest.raises(ValueError, match="no vertical coordinate"):
        myroms_grid.plot_vertical_coordinate(eta=0)
    with pytest.raises(ValueError, match="together with"):
        Grid(filename=path, vtransform=1)

    params = {"N": 5, "theta_s": 4.5, "theta_b": 0.95, "hc": 1e4}
    assert Grid(filename=path, **params).vtransform == 2

    myroms_grid = Grid(filename=path, **params, vtransform=1, vstretching=1)
    # ROMS uses hc = min(hmin, Tcline) with Vtransform 1
    assert myroms_grid.hc == pytest.approx(float(ds.h.min()))
    assert myroms_grid.ds.attrs["Vtransform"] == 1
    npt.assert_allclose(
        myroms_grid.ds.Cs_r, sigma_stretch(4.5, 0.95, 5, "r", 1)[0], rtol=1e-6
    )
    compute_depth_coordinates(myroms_grid.ds)

    # theta_b = 0 is valid with Vstretching 1
    kwargs = {"size_x": 100, "size_y": 100, "center_lon": -20, "center_lat": 0}
    assert Grid(nx=1, ny=1, **kwargs, vstretching=1, theta_b=0.0).theta_b == 0.0


# --- custom topography (CSV or NetCDF) ---


def _custom_bathymetry(lon_range, lat_range, step, tmp_path, name="bathy.csv"):
    """Write a smooth, all-negative bathymetry on a regular grid to CSV and NetCDF."""
    lons = np.arange(lon_range[0], lon_range[1] + step / 2, step)
    lats = np.arange(lat_range[0], lat_range[1] + step / 2, step)
    lon2d, lat2d = np.meshgrid(lons, lats)
    z = -2000 - 500 * np.sin(np.radians(3 * lon2d)) * np.cos(np.radians(3 * lat2d))
    df = pd.DataFrame({"lat": lat2d.ravel(), "lon": lon2d.ravel(), "z": z.ravel()})
    csv = tmp_path / name
    df.to_csv(csv, index=False)
    nc = tmp_path / (Path(name).stem + ".nc")
    xr.Dataset({"z": (("lat", "lon"), z)}, coords={"lat": lats, "lon": lons}).to_netcdf(
        nc
    )
    return df, csv, nc


def _custom_grid(source, **kwargs):
    params = {
        "nx": 6,
        "ny": 6,
        "size_x": 300,
        "size_y": 300,
        "center_lon": -15,
        "center_lat": 65,
        "rot": -30,
        "N": 10,
    }
    params.update(kwargs)
    return Grid(topography_source=source, **params)


def test_custom_topography_matches_netcdf(tmp_path):
    _, csv, nc = _custom_bathymetry((-25, -5), (60, 70), 0.25, tmp_path)
    grid_csv = _custom_grid({"name": "custom", "path": csv})
    grid_nc = _custom_grid({"name": "SRTM15", "path": nc})
    grid_custom_nc = _custom_grid({"name": "custom", "path": nc})
    xr.testing.assert_allclose(grid_csv.ds["h"], grid_nc.ds["h"])
    xr.testing.assert_allclose(grid_custom_nc.ds["h"], grid_nc.ds["h"])
    xr.testing.assert_allclose(grid_custom_nc.ds["h"], grid_csv.ds["h"])


def test_custom_topography_prime_meridian_conventions(tmp_path):
    df, csv_180, _ = _custom_bathymetry((-8, 8), (60, 70), 0.25, tmp_path, "a.csv")
    df["lon"] = df["lon"] % 360
    csv_360 = tmp_path / "b.csv"
    df.to_csv(csv_360, index=False)

    kwargs = {"center_lon": 0, "center_lat": 65, "rot": 0}
    grid_180 = _custom_grid({"name": "custom", "path": csv_180}, **kwargs)
    grid_360 = _custom_grid({"name": "custom", "path": csv_360}, **kwargs)
    xr.testing.assert_allclose(grid_180.ds["h"], grid_360.ds["h"])


def test_custom_topography_scattered(tmp_path, caplog):
    df, csv, _ = _custom_bathymetry((-25, -5), (60, 70), 0.25, tmp_path)
    rng = np.random.default_rng(0)
    thinned = tmp_path / "thinned.csv"
    df[rng.random(len(df)) > 0.1].to_csv(thinned, index=False)

    grid_full = _custom_grid({"name": "custom", "path": csv})
    with caplog.at_level(logging.WARNING):
        grid_scat = _custom_grid({"name": "custom", "path": thinned})
    assert "do not form a complete regular lat/lon grid" in caplog.text
    npt.assert_allclose(grid_scat.ds["h"], grid_full.ds["h"], rtol=0.05)


def test_custom_topography_scattered_netcdf(tmp_path, caplog):
    df, csv, _ = _custom_bathymetry((-25, -5), (60, 70), 0.25, tmp_path)
    rng = np.random.default_rng(0)
    kept = df[rng.random(len(df)) > 0.1]
    thinned = tmp_path / "thinned.nc"
    xr.Dataset(
        {"z": ("point", kept["z"].to_numpy())},
        coords={
            "lat": ("point", kept["lat"].to_numpy()),
            "lon": ("point", kept["lon"].to_numpy()),
        },
    ).to_netcdf(thinned)

    grid_full = _custom_grid({"name": "custom", "path": csv})
    with caplog.at_level(logging.WARNING):
        grid_scat = _custom_grid({"name": "custom", "path": thinned})
    assert "do not form a complete regular lat/lon grid" in caplog.text
    npt.assert_allclose(grid_scat.ds["h"], grid_full.ds["h"], rtol=0.05)


def test_custom_topography_sparse_scattered_warns(tmp_path, caplog):
    rng = np.random.default_rng(1)
    n = 400
    df = pd.DataFrame(
        {
            "lat": rng.uniform(58, 72, n),
            "lon": rng.uniform(-27, -3, n),
            "z": -2000 - 300 * rng.random(n),
        }
    )
    csv = tmp_path / "sparse.csv"
    df.to_csv(csv, index=False)
    # Points about 66 km apart on a 15 km grid: sparser than 2 grid spacings
    with caplog.at_level(logging.WARNING):
        _custom_grid(
            {"name": "custom", "path": csv}, nx=20, ny=20, size_x=300, size_y=300
        )
    assert (
        "farther from the nearest point of the custom scattered data provided"
        in caplog.text
    )


@pytest.mark.parametrize("scattered", [False, True])
def test_custom_topography_domain_beyond_data(tmp_path, scattered):
    df, csv, _ = _custom_bathymetry((-16, -14), (64, 66), 0.25, tmp_path)
    if scattered:
        df.iloc[1:].to_csv(csv, index=False)
    with pytest.raises(
        ValueError, match="NaN values found|does not intersect|does not cover"
    ):
        _custom_grid({"name": "custom", "path": csv}, size_x=500, size_y=500)


@pytest.mark.parametrize("as_path", [False, True], ids=["str", "Path"])
def test_custom_topography_roundtrip_yaml(tmp_path, as_path):
    _, csv, _ = _custom_bathymetry((-25, -5), (60, 70), 0.25, tmp_path)
    grid = _custom_grid({"name": "custom", "path": csv if as_path else str(csv)})
    assert grid.topography_source["path"] == str(csv)
    yaml_path = tmp_path / "grid.yaml"
    grid.to_yaml(yaml_path)
    grid_from_file = Grid.from_yaml(yaml_path)
    xr.testing.assert_equal(grid.ds, grid_from_file.ds)
    grid.save(tmp_path / "grid.nc")
    assert grid.ds.attrs["topography_source_path"] == str(csv)


@pytest.mark.parametrize("fmt", ["csv", "nc"])
def test_custom_topography_nan_land_matches_emod(tmp_path, caplog, monkeypatch, fmt):
    """Gridded data with NaN over land is filled like EMOD data and warns."""
    import roms_tools.setup.topography as topography

    # EMOD reads 3 cells around the grid; read the same area, so the fill is the same
    monkeypatch.setattr(topography, "CUSTOM_BUFFER_POINTS", topography.BUFFER_POINTS)
    lons = np.arange(-25, -5 + 0.125, 0.25)
    lats = np.arange(60, 70 + 0.125, 0.25)
    lon2d, lat2d = np.meshgrid(lons, lats)
    z = -2000 - 500 * np.sin(np.radians(3 * lon2d)) * np.cos(np.radians(3 * lat2d))
    z[(lat2d > 63.4) & (lat2d < 66.6) & (lon2d > -24.5) & (lon2d < -13.5)] = np.nan
    if fmt == "csv":
        custom = tmp_path / "nan_land.csv"
        pd.DataFrame(
            {"lat": lat2d.ravel(), "lon": lon2d.ravel(), "z": z.ravel()}
        ).to_csv(custom, index=False)
    else:
        custom = tmp_path / "nan_land.nc"
        xr.Dataset(
            {"z": (("lat", "lon"), z)}, coords={"lat": lats, "lon": lons}
        ).to_netcdf(custom)
    emod_nc = tmp_path / "emod_like.nc"
    xr.Dataset(
        {"elevation": (("lat", "lon"), z)}, coords={"lat": lats, "lon": lons}
    ).to_netcdf(emod_nc)

    with caplog.at_level(logging.WARNING):
        grid_custom = _custom_grid({"name": "custom", "path": custom})
    assert "have no z (NaN)" in caplog.text
    assert "water grid points" in caplog.text
    assert "do not form a complete regular lat/lon grid" not in caplog.text
    assert np.isfinite(grid_custom.ds["h"]).all()

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        grid_emod = _custom_grid({"name": "EMOD", "path": emod_nc})
    assert "water grid points" not in caplog.text  # EMOD's checks are unchanged
    xr.testing.assert_allclose(grid_custom.ds["h"], grid_emod.ds["h"])


def _nan_box_csv(tmp_path, lat_range, lon_range):
    df, csv, _ = _custom_bathymetry((-25, -5), (60, 70), 0.25, tmp_path)
    box = df["lat"].between(*lat_range) & df["lon"].between(*lon_range)
    df.loc[box, "z"] = np.nan
    df.to_csv(csv, index=False)
    return csv


def test_custom_topography_nan_only_away_from_domain(tmp_path, caplog):
    """Missing z away from the grid domain is neither filled nor reported."""
    csv = _nan_box_csv(tmp_path, (60, 61), (-25, -23))
    with caplog.at_level(logging.WARNING):
        grid = _custom_grid({"name": "custom", "path": csv})
    assert "have no z (NaN)" not in caplog.text
    assert "water grid points" not in caplog.text
    assert np.isfinite(grid.ds["h"]).all()


def test_custom_topography_no_valid_data_over_domain(tmp_path):
    """No valid z within 5 cells of the grid raises; the nearest is 8 cells away."""
    csv = _nan_box_csv(tmp_path, (61, 69), (-24, -6))
    with pytest.raises(ValueError, match="no valid values in or around the grid"):
        _custom_grid({"name": "custom", "path": csv})


def test_custom_topography_gridded_reads_five_cells_around_grid(tmp_path, monkeypatch):
    """Valid z 4.4 cells from the grid is used; with 3 cells there would be none."""
    import roms_tools.setup.topography as topography

    csv = _nan_box_csv(tmp_path, (62, 68), (-24, -6))
    grid = _custom_grid({"name": "custom", "path": csv})
    assert np.isfinite(grid.ds["h"]).all()
    # plot_compare reads the same area, so it does not raise either
    plt.close("all")
    grid.plot_compare(save_path=str(tmp_path / "compare.png"))
    plt.close("all")

    monkeypatch.setattr(topography, "CUSTOM_BUFFER_POINTS", 3)
    with pytest.raises(ValueError, match="no valid values in or around the grid"):
        _custom_grid({"name": "custom", "path": csv})


def test_custom_topography_gridded_uses_the_cells_available(tmp_path):
    """A file that ends 3 cells from the grid is used as it is."""
    df, csv, _ = _custom_bathymetry((-25, -5), (60, 70), 0.25, tmp_path)
    grid = _custom_grid({"name": "custom", "path": csv})
    lat, lon = grid.ds["lat_rho"], grid.ds["lon_rho"] - 360
    margin = 3 * 0.25
    near = df["lat"].between(float(lat.min()) - margin, float(lat.max()) + margin) & df[
        "lon"
    ].between(float(lon.min()) - margin, float(lon.max()) + margin)
    cropped = tmp_path / "cropped.csv"
    df[near].to_csv(cropped, index=False)
    grid_cropped = _custom_grid({"name": "custom", "path": cropped})
    xr.testing.assert_allclose(grid_cropped.ds["h"], grid.ds["h"])


def _thinned_csv(df, tmp_path, name="thinned.csv"):
    rng = np.random.default_rng(0)
    thinned = df[rng.random(len(df)) > 0.1]
    path = tmp_path / name
    thinned.to_csv(path, index=False)
    return thinned, path


def test_custom_topography_scattered_trimmed_before_kdtree(tmp_path, monkeypatch):
    """Scattered points far from the grid are dropped before the KD-tree is built."""
    import roms_tools.setup.topography as topography

    df, csv, _ = _custom_bathymetry((-25, -5), (60, 70), 0.25, tmp_path)
    thinned, path = _thinned_csv(df, tmp_path)
    tree_sizes = []
    build = topography.build_kdtree_from_latlon

    def recording_build(lat, lon):
        tree_sizes.append(len(lat))
        return build(lat, lon)

    monkeypatch.setattr(topography, "build_kdtree_from_latlon", recording_build)
    grid_scat = _custom_grid({"name": "custom", "path": path})
    assert tree_sizes
    assert max(tree_sizes) < len(thinned)

    grid_full = _custom_grid({"name": "custom", "path": csv})
    npt.assert_allclose(grid_scat.ds["h"], grid_full.ds["h"], rtol=0.05)


def test_custom_topography_scattered_sparser_than_buffer(tmp_path, caplog):
    """Data points farther apart than the initial buffer still cover the grid."""
    df, _, _ = _custom_bathymetry((-25, -5), (60, 70), 1.0, tmp_path)
    csv = tmp_path / "coarse.csv"
    df.iloc[1:].to_csv(csv, index=False)  # scattered: one point missing
    # A 30 km grid between data rows, so no point lies within 3 grid spacings
    with caplog.at_level(logging.WARNING):
        grid = _custom_grid(
            {"name": "custom", "path": csv},
            nx=3,
            ny=3,
            size_x=30,
            size_y=30,
            center_lon=-14.5,
            center_lat=65.5,
            rot=0,
        )
    assert (
        "farther from the nearest point of the custom scattered data provided"
        in caplog.text
    )
    assert np.isfinite(grid.ds["h"]).all()


def test_custom_topography_scattered_repeated_soundings(tmp_path, caplog):
    """Repeated positions in scattered data are averaged, not rejected."""
    df, _, _ = _custom_bathymetry((-25, -5), (60, 70), 0.25, tmp_path)
    thinned, path = _thinned_csv(df, tmp_path)
    repeated = tmp_path / "repeated.csv"
    pd.concat([thinned, thinned.iloc[::50]]).to_csv(repeated, index=False)

    grid = _custom_grid({"name": "custom", "path": path})
    with caplog.at_level(logging.INFO):
        grid_rep = _custom_grid({"name": "custom", "path": repeated})
    assert "z is averaged over each repeated position" in caplog.text
    npt.assert_allclose(grid_rep.ds["h"], grid.ds["h"], rtol=1e-3)


def _coastal_csvs(tmp_path, east_of):
    """Write bathymetry off California, with no data east of ``east_of``, as a
    gridded CSV with NaN there, a scattered CSV with NaN there, and a scattered CSV
    without those rows.
    """
    lons = np.arange(-130, -118 + 0.125, 0.25)
    lats = np.arange(35, 45 + 0.125, 0.25)
    lon2d, lat2d = np.meshgrid(lons, lats)
    z = -1500 - 300 * np.sin(np.radians(5 * lon2d)) * np.cos(np.radians(5 * lat2d))
    z[lon2d > east_of] = np.nan
    df = pd.DataFrame({"lat": lat2d.ravel(), "lon": lon2d.ravel(), "z": z.ravel()})
    paths = {}
    for name, frame in (
        ("gridded", df),
        ("scattered_nan", df.iloc[1:]),
        ("scattered_absent", df.dropna().iloc[1:]),
    ):
        paths[name] = tmp_path / f"{name}.csv"
        frame.to_csv(paths[name], index=False)
    return paths


@pytest.mark.parametrize("scattered", ["scattered_nan", "scattered_absent"])
def test_custom_topography_scattered_water_only(tmp_path, caplog, scattered):
    """Scattered points that cover only the water build a coastal grid.

    Grid points outside the area the points cover take the depth of the nearest
    point, like the lateral fill of gridded data with NaN over land.
    """
    paths = _coastal_csvs(tmp_path, east_of=-124.5)
    kwargs = {"nx": 12, "ny": 12, "size_x": 400, "size_y": 400}
    kwargs.update({"center_lon": -124, "center_lat": 40, "rot": 0})
    grid_gridded = _custom_grid({"name": "custom", "path": paths["gridded"]}, **kwargs)
    with caplog.at_level(logging.WARNING):
        grid = _custom_grid({"name": "custom", "path": paths[scattered]}, **kwargs)
    assert (
        "lie outside the area covered by the custom scattered data provided"
        in caplog.text
    )
    assert np.isfinite(grid.ds["h"]).all()
    water = grid.ds["mask_rho"] == 1
    npt.assert_allclose(
        grid.ds["h"].where(water), grid_gridded.ds["h"].where(water), rtol=0.05
    )


@pytest.mark.parametrize(("cells_short", "raises"), [(2, False), (10, True)])
def test_custom_topography_scattered_water_beyond_extent(
    tmp_path, caplog, cells_short, raises
):
    """Water beyond the extent of scattered points raises unless it is near them.

    The points stop ``cells_short`` grid spacings short of the east edge of an
    open-ocean grid. Up to 4 grid spacings of water are filled from the nearest
    point, as where the points and the mask trace a coast differently; beyond that,
    the depth would be made up, so it raises.
    """
    kwargs = {"nx": 20, "ny": 20, "size_x": 200, "size_y": 200}
    kwargs.update({"center_lon": -140, "center_lat": 10, "rot": 0})
    east_edge = float(_custom_grid(None, **kwargs).ds["lon_rho"].max()) - 360
    spacing_deg = 10 / (111.32 * np.cos(np.radians(10)))
    lons = np.arange(-142, east_edge - cells_short * spacing_deg, 0.05)
    lats = np.arange(8, 12, 0.05)
    lon2d, lat2d = np.meshgrid(lons, lats)
    z = -4000 - 200 * np.sin(np.radians(20 * lon2d)) * np.cos(np.radians(20 * lat2d))
    df = pd.DataFrame({"lat": lat2d.ravel(), "lon": lon2d.ravel(), "z": z.ravel()})
    scattered = tmp_path / "scattered.csv"
    df.iloc[1:].to_csv(scattered, index=False)
    source = {"name": "custom", "path": scattered}
    if raises:
        with pytest.raises(ValueError, match="lie outside the lat/lon extent"):
            _custom_grid(source, **kwargs)
    else:
        with caplog.at_level(logging.WARNING):
            grid = _custom_grid(source, **kwargs)
        assert "lie outside the area covered" in caplog.text
        assert np.isfinite(grid.ds["h"]).all()


def test_custom_topography_scattered_stray_points_do_not_widen_extent(tmp_path):
    """Points far from the grid do not stretch the extent, so water past it raises.

    A survey covers the western part of an open-ocean grid, and two stray points lie
    about 120 km east of it, beyond the 4 grid spacings that count as near the grid.
    """
    kwargs = {"nx": 20, "ny": 20, "size_x": 200, "size_y": 200}
    kwargs.update({"center_lon": -140, "center_lat": 10, "rot": 0})
    lons = np.arange(-142, -140.5, 0.05)
    lats = np.arange(8, 12, 0.05)
    lon2d, lat2d = np.meshgrid(lons, lats)
    z = -4000 - 200 * np.sin(np.radians(20 * lon2d)) * np.cos(np.radians(20 * lat2d))
    survey = pd.DataFrame({"lat": lat2d.ravel(), "lon": lon2d.ravel(), "z": z.ravel()})
    stray = pd.DataFrame({"lat": [9.0, 11.0], "lon": [-138.0, -138.0], "z": -4000.0})
    path = tmp_path / "survey_and_strays.csv"
    pd.concat([survey, stray]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="by more than 4 grid spacings"):
        _custom_grid({"name": "custom", "path": path}, **kwargs)


def test_custom_topography_scattered_grid_inside_hole_raises(tmp_path):
    """A grid inside a hole in the data, with no point within 4 spacings, raises.

    The data surrounds the grid, so its extent covers it, but the nearest point is
    about 60 km past the grid's edge, beyond 4 grid spacings (40 km).
    """
    kwargs = {"nx": 20, "ny": 20, "size_x": 200, "size_y": 200}
    kwargs.update({"center_lon": -140, "center_lat": 10, "rot": 0})
    lon2d, lat2d = np.meshgrid(np.arange(-143, -137, 0.05), np.arange(7, 13, 0.05))
    hole = (np.abs(lon2d + 140) < 1.5) & (np.abs(lat2d - 10) < 1.5)
    lon, lat = lon2d[~hole], lat2d[~hole]
    z = -4000 - 200 * np.sin(np.radians(20 * lon)) * np.cos(np.radians(20 * lat))
    path = tmp_path / "hole.csv"
    pd.DataFrame({"lat": lat, "lon": lon, "z": z}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="lie within 4 grid spacings of it"):
        _custom_grid({"name": "custom", "path": path}, **kwargs)


@pytest.mark.parametrize(("cells_short", "raises"), [(1, False), (3, False), (6, True)])
def test_custom_topography_sparse_scattered_beyond_extent(
    tmp_path, caplog, cells_short, raises
):
    """For data 2 times coarser than the grid, the distance past the extent counts.

    Points 2 grid spacings apart stop ``cells_short`` grid spacings short of the
    east edge of an open-ocean grid. The nearest point to a cell just past the edge
    can be farther than the cell lies past the edge, so only the latter is checked:
    up to 4 grid spacings are filled from the nearest point, and farther raises.
    Data this dense does not trigger the warning about points far from the data.
    """
    kwargs = {"nx": 50, "ny": 50, "size_x": 100, "size_y": 100}
    kwargs.update({"center_lon": -140, "center_lat": 10, "rot": 0})
    east_edge = float(_custom_grid(None, **kwargs).ds["lon_rho"].max()) - 360
    spacing_lat = 2 / 111.32
    spacing_lon = spacing_lat / np.cos(np.radians(10))
    east_stop = east_edge - cells_short * spacing_lon
    lons = east_stop - np.arange(0, 1.4, 2 * spacing_lon)[::-1]
    lats = np.arange(9.3, 10.7 + 1e-9, 2 * spacing_lat)
    lon2d, lat2d = np.meshgrid(lons, lats)
    z = -4000 - 200 * np.sin(np.radians(20 * lon2d)) * np.cos(np.radians(20 * lat2d))
    df = pd.DataFrame({"lat": lat2d.ravel(), "lon": lon2d.ravel(), "z": z.ravel()})
    scattered = tmp_path / "coarse.csv"
    df.iloc[1:].to_csv(scattered, index=False)
    source = {"name": "custom", "path": scattered}
    if raises:
        with pytest.raises(ValueError, match="by more than 4 grid spacings"):
            _custom_grid(source, **kwargs)
    else:
        with caplog.at_level(logging.WARNING):
            grid = _custom_grid(source, **kwargs)
        assert "lie outside the area covered" in caplog.text
        assert "farther from the nearest point" not in caplog.text
        assert np.isfinite(grid.ds["h"]).all()


def test_custom_topography_scattered_across_seam(tmp_path, caplog, monkeypatch):
    """Global scattered points are interpolated across the longitude seam.

    The points end at -179.875 and 179.875, so grid points near 180 lie between
    the two ends; only the points near the grid are triangulated.
    """
    import roms_tools.setup.topography as topography

    lons = np.arange(-179.875, 180, 0.25)
    lats = np.arange(-5, 5 + 0.125, 0.25)
    lon2d, lat2d = np.meshgrid(lons, lats)
    z = -3000 - 500 * np.sin(np.radians(3 * lon2d)) * np.cos(np.radians(3 * lat2d))
    df = pd.DataFrame({"lat": lat2d.ravel(), "lon": lon2d.ravel(), "z": z.ravel()})
    gridded, scattered = tmp_path / "gridded.csv", tmp_path / "scattered.csv"
    df.to_csv(gridded, index=False)
    df.iloc[1:].to_csv(scattered, index=False)

    tree_sizes = []
    build = topography.build_kdtree_from_latlon

    def recording_build(lat, lon):
        tree_sizes.append(len(lat))
        return build(lat, lon)

    monkeypatch.setattr(topography, "build_kdtree_from_latlon", recording_build)
    kwargs = {"center_lon": 180, "center_lat": 0, "rot": 0}
    with caplog.at_level(logging.WARNING):
        grid = _custom_grid({"name": "custom", "path": scattered}, **kwargs)
    assert "lie outside the area covered" not in caplog.text
    assert max(tree_sizes) < len(df) / 10
    grid_gridded = _custom_grid({"name": "custom", "path": gridded}, **kwargs)
    npt.assert_allclose(grid.ds["h"], grid_gridded.ds["h"], rtol=0.01)


def test_custom_topography_scattered_scaled_at_high_latitude():
    """Irregular points at high latitude are triangulated in distance, not degrees.

    At 70 N, triangles drawn in raw degrees are stretched north-south by about
    1 / cos(70) = 3 and interpolate 60 km bathymetry features less accurately: the
    RMS error is about 67 m without the longitude scaling and 43 m with it.
    """
    lat0, feature = 70.0, 60e3
    cos0 = np.cos(np.radians(lat0))

    def to_latlon(x, y):
        return lat0 + np.degrees(y / R_EARTH), np.degrees(x / (R_EARTH * cos0))

    def depth(lat, lon):
        x = np.radians(lon) * R_EARTH * np.cos(np.radians(lat))
        y = np.radians(lat - lat0) * R_EARTH
        k = 2 * np.pi / feature
        return -3000 - 500 * np.sin(k * x) * np.sin(k * y)

    rng = np.random.default_rng(0)
    lat, lon = to_latlon(*rng.uniform(-200e3, 200e3, (2, 4000)))
    points = ScatteredTopography(lat=lat, lon=lon, z=depth(lat, lon))
    tlat, tlon = to_latlon(*np.meshgrid(*[np.linspace(-150e3, 150e3, 40)] * 2))
    dims = ("eta_rho", "xi_rho")
    target_coords = {
        "lat": xr.DataArray(tlat, dims=dims),
        "lon": xr.DataArray(tlon, dims=dims),
        "mask": None,
    }
    spacing = xr.DataArray(np.full(tlat.shape, 7.7e3), dims=dims)
    h = _make_raw_topography_from_points(points, target_coords, spacing).values
    rms = np.sqrt(np.mean((-h - depth(tlat, tlon)) ** 2))
    assert rms < 55


def _compare_axes(grid, **kwargs):
    """Run plot_compare and return its data and grid panels."""
    plt.close("all")
    grid.plot_compare(**kwargs)
    ax_data, ax_grid = plt.gcf().axes[:2]
    return ax_data, ax_grid


@pytest.mark.parametrize("include_data_points", [False, True])
@pytest.mark.parametrize("fmt", ["gridded_csv", "gridded_netcdf", "scattered"])
def test_custom_topography_plot_compare(tmp_path, fmt, include_data_points):
    """Both panels show the grid's own map extent and share one color scale."""
    df, csv, nc = _custom_bathymetry((-25, -5), (60, 70), 0.25, tmp_path)
    path = {"gridded_csv": csv, "gridded_netcdf": nc}.get(fmt)
    if fmt == "scattered":
        path = tmp_path / "thinned.csv"
        df[np.random.default_rng(0).random(len(df)) > 0.1].to_csv(path, index=False)
    grid = _custom_grid({"name": "custom", "path": path})

    plt.close("all")
    grid.plot()
    grid_xlim, grid_ylim = plt.gcf().axes[0].get_xlim(), plt.gcf().axes[0].get_ylim()

    save_path = tmp_path / "compare.png"
    ax_data, ax_grid = _compare_axes(
        grid, include_data_points=include_data_points, save_path=str(save_path)
    )
    assert save_path.exists()
    # The data around the grid, and the data points, do not widen either panel
    for ax in (ax_data, ax_grid):
        npt.assert_allclose(ax.get_xlim(), grid_xlim)
        npt.assert_allclose(ax.get_ylim(), grid_ylim)

    data_type = QuadMesh if fmt.startswith("gridded") else PathCollection
    (data_artist,) = [c for c in ax_data.collections if isinstance(c, data_type)]
    (h_mesh,) = [c for c in ax_grid.collections if isinstance(c, QuadMesh)]
    assert data_artist.norm.vmin == h_mesh.norm.vmin
    assert data_artist.norm.vmax == h_mesh.norm.vmax
    points = [c for c in ax_grid.collections if isinstance(c, PathCollection)]
    assert len(points) == int(include_data_points)
    plt.close("all")


@pytest.mark.parametrize("fmt", ["gridded", "scattered"])
def test_custom_topography_plot_compare_thins_many_points(tmp_path, monkeypatch, fmt):
    """More points than MAX_COMPARISON_POINTS are thinned, and the title says so."""
    df, csv, _ = _custom_bathymetry((-25, -5), (60, 70), 0.25, tmp_path)
    path = csv
    if fmt == "scattered":
        path = tmp_path / "thinned.csv"
        df[np.random.default_rng(0).random(len(df)) > 0.1].to_csv(path, index=False)
    grid = _custom_grid({"name": "custom", "path": path})
    monkeypatch.setattr(roms_tools.plot, "MAX_COMPARISON_POINTS", 200)

    ax_data, ax_grid = _compare_axes(grid, include_data_points=True)
    assert "every" in ax_data.get_title()
    (points,) = [c for c in ax_grid.collections if isinstance(c, PathCollection)]
    assert 0 < len(points.get_offsets()) <= 200
    plt.close("all")


def test_plot_compare_needs_custom_topography(tmp_path):
    _, _, nc = _custom_bathymetry((-25, -5), (60, 70), 0.25, tmp_path)
    grid = _custom_grid({"name": "SRTM15", "path": nc})
    with pytest.raises(ValueError, match='topography_source name "custom"'):
        grid.plot_compare()


def test_custom_topography_plot_compare_grays_only_land(tmp_path):
    """Only land is gray on the data panel, also where water lies off the color scale.

    On a rotated grid, the data panel shows water outside the grid's lat/lon box,
    which can lie outside the color scale; it is clipped, not drawn as land.
    """
    df, _, _ = _custom_bathymetry((-25, -5), (60, 70), 0.25, tmp_path)
    island = (df["lon"].sub(-15).abs() <= 0.5) & (df["lat"].sub(65).abs() <= 0.25)
    df.loc[island, "z"] = 100.0
    path = tmp_path / "island.csv"
    df.to_csv(path, index=False)
    grid = _custom_grid({"name": "custom", "path": path})

    ax_data, _ = _compare_axes(grid)
    (mesh,) = [c for c in ax_data.collections if isinstance(c, QuadMesh)]
    gray = np.ma.count_masked(np.ma.masked_invalid(mesh.get_array()))
    assert gray == island.sum()
    plt.close("all")
