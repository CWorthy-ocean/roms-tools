import logging
import textwrap
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from conftest import calculate_file_hash
from roms_tools import Grid, RiverForcing
from roms_tools.constants import MAX_DISTINCT_COLORS
from roms_tools.datasets.download import download_test_data
from roms_tools.datasets.lat_lon_datasets import (
    DEFAULT_ERA5_ARCO_PATH,
    ERA5ARCODataset,
    ERA5Dataset,
)
from roms_tools.setup.bgc_model import BGCMarbl
from roms_tools.setup.river_forcing import (
    AIR_TEMP_COVERAGE_TOLERANCE_DAYS,
    OVERLAP_RIVER_PREFIX,
    _climatological_river_temp,
    _sample_tair_at_river_mouths,
    _smooth_and_floor_air_temp,
    check_river_locations_are_along_coast,
)
from roms_tools.setup.utils import find_coastal_cells, to_dict
from roms_tools.tests.river_test_utils import (
    write_glofas_file,
    write_glofas_file_with_rivr2o,
)
from roms_tools.tests.rivr2o_test_utils import write_rivr2o_file

STANDARD_RIVER_FIXTURES = [
    "river_forcing",
    "river_forcing_with_bgc",
    "river_forcing_with_prescribed_multi_cell_indices",
    "river_forcing_with_glofas",
]

INITIALIZATION_FIXTURES = [
    *STANDARD_RIVER_FIXTURES,
    "river_forcing_for_grid_that_straddles_dateline",
]

CLIMATOLOGY_FIXTURES = [
    "river_forcing",
    "river_forcing_climatology",
]

TRACER_FIXTURES = [
    "river_forcing_no_climatology",
    "river_forcing_with_bgc",
    "river_forcing_with_glofas",
]

COAST_FIXTURES = [
    "river_forcing",
    "river_forcing_with_prescribed_multi_cell_indices",
    "river_forcing_with_glofas",
]

ROUNDTRIP_FIXTURES = [
    "river_forcing_with_bgc",
    "river_forcing_with_prescribed_multi_cell_indices",
    "river_forcing_with_glofas",
]


@pytest.fixture
def iceland_test_grid():
    return Grid(
        nx=18, ny=18, size_x=800, size_y=800, center_lon=-18, center_lat=65, rot=20, N=3
    )


@pytest.fixture
def river_forcing_climatology(iceland_test_grid):
    """Fixture for creating a RiverForcing object from the global Dai river dataset."""
    start_time = datetime(1998, 1, 1)
    end_time = datetime(1998, 3, 1)

    return RiverForcing(
        grid=iceland_test_grid,
        start_time=start_time,
        end_time=end_time,
        convert_to_climatology="always",
    )


@pytest.fixture
def river_forcing_for_grid_that_straddles_dateline():
    """Fixture for creating a RiverForcing object from the global Dai river dataset for
    a grid that straddles the dateline.
    """
    grid = Grid(
        nx=18,
        ny=18,
        size_x=1500,
        size_y=1500,
        center_lon=-0,
        center_lat=65,
        rot=20,
        N=3,
    )
    start_time = datetime(1998, 1, 1)
    end_time = datetime(1998, 3, 1)

    return RiverForcing(
        grid=grid,
        start_time=start_time,
        end_time=end_time,
    )


@pytest.fixture
def river_forcing_for_gulf_of_mexico():
    """Fixture for creating a RiverForcing object for the Gulf of Mexico with 45 rivers."""
    grid = Grid(
        nx=20,
        ny=15,
        size_x=2000,
        size_y=1500,
        center_lon=-89,
        center_lat=24,
        rot=0,
        N=3,
    )
    start_time = datetime(2012, 1, 1)
    end_time = datetime(2012, 1, 31)

    return RiverForcing(
        grid=grid,
        start_time=start_time,
        end_time=end_time,
    )


@pytest.fixture
def single_cell_indices():
    # These are the indices that the `river_forcing` fixture generates automatically.
    return {
        "Hvita(Olfusa)": [(8, 6)],
        "Thjorsa": [(8, 6)],
        "JkulsFjll": [(11, 12)],
        "Lagarfljot": [(9, 13)],
        "Bruara": [(8, 6)],
        "Svarta": [(12, 9)],
    }


@pytest.fixture
def multi_cell_indices():
    # These are the indices that the `river_forcing` fixture generates automatically.
    return {
        "Hvita(Olfusa)": [(8, 6)],
        "Thjorsa": [(8, 6)],
        "JkulsFjll": [(11, 12)],
        "Lagarfljot": [(9, 13), (10, 13)],
        "Bruara": [(8, 6)],
        "Svarta": [(12, 8), (12, 9), (12, 10)],
    }


@pytest.fixture
def river_forcing_with_prescribed_single_cell_indices(
    single_cell_indices, iceland_test_grid
):
    """Fixture for creating a RiverForcing object based on the global Dai river dataset,
    using manually specified single-cell river indices instead of relying on automatic
    detection.
    """
    start_time = datetime(1998, 1, 1)
    end_time = datetime(1998, 3, 1)

    return RiverForcing(
        grid=iceland_test_grid,
        start_time=start_time,
        end_time=end_time,
        indices=single_cell_indices,
    )


@pytest.fixture
def river_forcing_with_prescribed_multi_cell_indices(
    multi_cell_indices, iceland_test_grid
):
    """Fixture for creating a RiverForcing object based on the global Dai river dataset,
    using manually specified multi-cell river indices instead of relying on automatic
    detection.
    """
    start_time = datetime(1998, 1, 1)
    end_time = datetime(1998, 3, 1)

    return RiverForcing(
        grid=iceland_test_grid,
        start_time=start_time,
        end_time=end_time,
        indices=multi_cell_indices,
    )


# Coastal (eta_rho, xi_rho) pairs for `iceland_test_grid`, matching the
# `multi_cell_indices` fixture's `Svarta` entry above (already verified
# coastal for this exact grid configuration).
MULTI_CELL_COASTAL_INDICES = [(12, 8), (12, 9), (12, 10)]


def _write_synthetic_era5_tair_file(path, lats, lons, times, tair_kelvin):
    """Write a minimal local-ERA5-format Tair-only NetCDF file for tests.

    Only ``t2m`` (the local ``ERA5Dataset``'s raw ``Tair`` name) is written,
    since ``_get_river_surface_temp`` requests only ``Tair`` via an
    overridden ``var_names``.
    """
    ds = xr.Dataset(
        {"t2m": (["time", "latitude", "longitude"], tair_kelvin)},
        coords={"time": times, "latitude": lats, "longitude": lons},
    )
    ds.to_netcdf(path)


@pytest.fixture
def synthetic_era5_tair_file(tmp_path):
    """A small local ERA5-format Tair file spanning the Iceland domain.

    Covers 1998-01-01 through 1998-01-10 (daily), with a temperature ramp
    that dips below 0 degC early on and rises above it later, to exercise
    both the smoothing and the 0 degC floor.
    """
    path = tmp_path / "synthetic_era5_tair.nc"
    lats = np.arange(55.0, 72.0, 0.5, dtype=np.float32)
    lons = np.arange(320.0, 357.0, 0.5, dtype=np.float32)
    times = np.arange(np.datetime64("1998-01-01"), np.datetime64("1998-01-11")).astype(
        "datetime64[ns]"
    )

    day_index = np.arange(len(times))
    # degC ramp from -15 to +5, broadcast uniformly over the spatial grid.
    temp_degc = -15.0 + 20.0 * (day_index / (len(times) - 1))
    temp_kelvin = (temp_degc + 273.15).astype(np.float64)

    tair_kelvin = np.broadcast_to(
        temp_kelvin[:, None, None], (len(times), len(lats), len(lons))
    ).copy()

    _write_synthetic_era5_tair_file(path, lats, lons, times, tair_kelvin)
    return path


@pytest.fixture
def synthetic_era5_tair_file_with_lon_gradient(tmp_path):
    """A local ERA5-format Tair file whose value depends only on longitude.

    Constant in time and latitude (``temp_degC = lon - 320.0``, i.e. 0 to
    37 degC across the fixture's own longitude range) so that sampling at a
    river's *averaged* mouth coordinate is distinguishable from sampling at
    any one of its individual grid cells, without smoothing or time-ramp
    effects muddying the comparison.
    """
    path = tmp_path / "synthetic_era5_tair_lon_gradient.nc"
    lats = np.arange(55.0, 72.0, 0.5, dtype=np.float32)
    lons = np.arange(320.0, 357.0, 0.5, dtype=np.float32)
    times = np.arange(np.datetime64("1998-01-01"), np.datetime64("1998-01-11")).astype(
        "datetime64[ns]"
    )

    temp_degc = lons - 320.0
    temp_kelvin = (temp_degc + 273.15).astype(np.float64)

    tair_kelvin = np.broadcast_to(
        temp_kelvin[None, None, :], (len(times), len(lats), len(lons))
    ).copy()

    _write_synthetic_era5_tair_file(path, lats, lons, times, tair_kelvin)
    return path


@pytest.fixture
def synthetic_glofas_single_station_file(tmp_path):
    """A synthetic single-station GloFAS file spanning 1998-01-01 to 01-10."""
    path = tmp_path / "glofas_single_station.nc"
    times = np.arange(np.datetime64("1998-01-01"), np.datetime64("1998-01-11")).astype(
        "datetime64[ns]"
    )
    lats = np.array([65.0], dtype=np.float32)
    lons = np.array([-20.0], dtype=np.float32)
    names = ["GloFAS_65.00N_20.00W"]
    flow = np.full((len(times), 1), 300.0, dtype=np.float32)
    vol = np.array([300.0], dtype=np.float32)
    write_glofas_file(path, lats, lons, flow, names, times, vol=vol)
    return path, names[0]


def compare_dictionaries(dict1, dict2):
    assert dict1.keys() == dict2.keys()

    for key in dict1.keys():
        assert np.array_equal(dict1[key], dict2[key])


class TestRiverForcingGeneral:
    @pytest.mark.parametrize("river_forcing_fixture", INITIALIZATION_FIXTURES)
    def test_successful_initialization(self, river_forcing_fixture, request):
        river_forcing = request.getfixturevalue(river_forcing_fixture)
        assert isinstance(river_forcing.ds, xr.Dataset)
        assert len(river_forcing.ds.nriver) > 0
        assert len(river_forcing.indices) > 0
        assert "river_volume" in river_forcing.ds
        assert "river_tracer" in river_forcing.ds
        assert "river_time" in river_forcing.ds

    @pytest.mark.parametrize("river_forcing_fixture", TRACER_FIXTURES)
    def test_river_tracer_dimension_order(self, river_forcing_fixture, request):
        river_forcing = request.getfixturevalue(river_forcing_fixture)
        assert river_forcing.ds["river_tracer"].dims == (
            "river_time",
            "ntracers",
            "nriver",
        )

    @pytest.mark.parametrize("river_forcing_fixture", CLIMATOLOGY_FIXTURES)
    def test_climatology_attributes(self, river_forcing_fixture, request):
        river_forcing = request.getfixturevalue(river_forcing_fixture)
        assert river_forcing.climatology
        assert hasattr(
            river_forcing.ds.river_time,
            "cycle_length",
        )
        assert hasattr(river_forcing.ds, "climatology")

    def test_no_climatology_attributes(self, river_forcing_no_climatology, request):
        assert not river_forcing_no_climatology.climatology
        assert not hasattr(
            river_forcing_no_climatology.ds.river_time,
            "cycle_length",
        )
        assert not hasattr(river_forcing_no_climatology.ds, "climatology")

    @pytest.mark.parametrize("river_forcing_fixture", TRACER_FIXTURES)
    def test_tracers_are_filled(self, river_forcing_fixture, request):
        river_forcing = request.getfixturevalue(river_forcing_fixture)
        assert (river_forcing.ds.river_tracer >= 0.0).all()
        # Test that tracers are constant across rivers and time.
        # Cast to float64 before std to avoid catastrophic cancellation in float32
        # arithmetic when summing O(100) identical large values (e.g. DIC ~1640).
        assert np.allclose(
            river_forcing.ds.river_tracer.astype(float).std(
                dim=["river_time", "nriver"]
            ),
            0.0,
            rtol=1e-5,
            atol=1e-5,
        )

    def test_reproducibility_same_grid(self, river_forcing):
        the_same_river_forcing = RiverForcing(
            grid=river_forcing.grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
        )

        assert river_forcing == the_same_river_forcing

    @pytest.mark.parametrize("river_forcing_fixture", COAST_FIXTURES)
    def test_river_locations_are_along_coast(self, river_forcing_fixture, request):
        river_forcing = request.getfixturevalue(river_forcing_fixture)

        coast = find_coastal_cells(river_forcing.grid.ds.mask_rho.values)

        indices = river_forcing.indices
        for name in indices.keys():
            for eta_rho, xi_rho in indices[name]:
                assert coast[eta_rho, xi_rho]
                assert river_forcing.ds["river_index"][eta_rho, xi_rho] > 0
                assert river_forcing.ds["river_fraction"][eta_rho, xi_rho] > 0

    def test_missing_source_name(self, iceland_test_grid):
        with pytest.raises(ValueError, match="`source` must include a 'name'."):
            RiverForcing(
                grid=iceland_test_grid,
                start_time=datetime(1998, 1, 1),
                end_time=datetime(1998, 3, 1),
                source={"path": "river_data.nc"},
            )

    def test_invalid_convert_to_climatology(self, iceland_test_grid):
        with pytest.raises(ValueError, match="Invalid convert_to_climatology"):
            RiverForcing(
                grid=iceland_test_grid,
                start_time=datetime(1998, 1, 1),
                end_time=datetime(1998, 3, 1),
                convert_to_climatology="sometimes",
            )

    def test_glofas_requires_path(self, iceland_test_grid):
        with pytest.raises(ValueError, match="must include a 'path'"):
            RiverForcing(
                grid=iceland_test_grid,
                start_time=datetime(1998, 1, 1),
                end_time=datetime(1998, 3, 1),
                source={"name": "GLOFAS"},
            )

    def test_river_forcing_plot(self, river_forcing_with_bgc):
        """Test plot methods with and without specifying river_names."""
        river_names = list(river_forcing_with_bgc.indices.keys())[0:2]

        # Test plot_locations
        river_forcing_with_bgc.plot_locations()
        river_forcing_with_bgc.plot_locations(river_names=river_names)

        # Fields to test
        variables = [
            "river_volume",
            "river_temp",
            "river_salt",
            "river_ALK",
            "river_PO4",
        ]

        for var in variables:
            river_forcing_with_bgc.plot(var)
            river_forcing_with_bgc.plot(var, river_names=river_names)

    def test_plot_max_releases(self, caplog, river_forcing_for_gulf_of_mexico):
        river_names = list(river_forcing_for_gulf_of_mexico.indices.keys())

        caplog.clear()
        with caplog.at_level("WARNING"):
            river_forcing_for_gulf_of_mexico.plot_locations()
        assert any(
            f"Only the first {MAX_DISTINCT_COLORS} rivers will be plotted" in message
            for message in caplog.messages
        )

        with caplog.at_level("WARNING"):
            river_forcing_for_gulf_of_mexico.plot(
                "river_volume", river_names=river_names
            )

        assert any(
            f"Only the first {MAX_DISTINCT_COLORS} rivers will be plotted" in message
            for message in caplog.messages
        )

    @pytest.mark.parametrize("river_forcing_fixture", ROUNDTRIP_FIXTURES)
    def test_river_forcing_save(self, river_forcing_fixture, tmp_path, request):
        """Test save method."""
        river_forcing = request.getfixturevalue(river_forcing_fixture)
        filepath = tmp_path / "test_rivers.nc"
        saved_filenames = river_forcing.save(filepath)
        assert saved_filenames == [filepath]
        assert filepath.exists()
        filepath.unlink()

    @pytest.mark.parametrize("river_forcing_fixture", ROUNDTRIP_FIXTURES)
    def test_roundtrip_yaml(self, river_forcing_fixture, request, tmp_path, caplog):
        """Test that creating an RiverForcing object, saving its parameters to yaml
        file, and re-opening yaml file creates the same object.
        """
        river_forcing = request.getfixturevalue(river_forcing_fixture)

        filepath = tmp_path / "test_yaml"
        river_forcing.to_yaml(filepath)

        caplog.clear()
        with caplog.at_level(logging.INFO):
            river_forcing_from_file = RiverForcing.from_yaml(filepath)

        assert "Use provided river indices." in caplog.text
        assert river_forcing == river_forcing_from_file
        filepath.unlink()

    @pytest.mark.parametrize("river_forcing_fixture", ROUNDTRIP_FIXTURES)
    def test_files_have_same_hash(self, river_forcing_fixture, request, tmp_path):
        river_forcing = request.getfixturevalue(river_forcing_fixture)

        yaml_filepath = tmp_path / "test_yaml.yaml"
        filepath1 = tmp_path / "test1.nc"
        filepath2 = tmp_path / "test2.nc"

        river_forcing.to_yaml(yaml_filepath)
        river_forcing.save(filepath1)
        rf_from_file = RiverForcing.from_yaml(yaml_filepath)
        rf_from_file.save(filepath2)

        hash1 = calculate_file_hash(filepath1)
        hash2 = calculate_file_hash(filepath2)

        assert hash1 == hash2, f"Hashes do not match: {hash1} != {hash2}"

        yaml_filepath.unlink()
        filepath1.unlink()
        filepath2.unlink()

    def test_from_yaml_missing_river_forcing(self, tmp_path):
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
                match="No RiverForcing configuration found in the YAML file.",
            ):
                RiverForcing.from_yaml(yaml_filepath)

            yaml_filepath = Path(yaml_filepath)
            yaml_filepath.unlink()


class TestRiverForcingWithoutPrescribedIndices:
    start_time = datetime(1998, 1, 1)
    end_time = datetime(1998, 3, 1)

    def test_reproducibility(self, river_forcing, river_forcing_climatology):
        """Verify that `river_forcing` and `river_forcing_climatology` produce identical
        outputs.

        `river_forcing` is initialized with `convert_to_climatology="if_any_missing"`, meaning
        it fell back to climatology. This test ensures that the resulting datasets
        and river index mappings are the same between the two cases.
        """
        xr.testing.assert_allclose(river_forcing.ds, river_forcing_climatology.ds)
        compare_dictionaries(river_forcing.indices, river_forcing_climatology.indices)

    def test_no_rivers_found(self):
        # Create a grid over open ocean
        grid = Grid(
            nx=2, ny=2, size_x=50, size_y=50, center_lon=0, center_lat=55, rot=10, N=3
        )

        with pytest.raises(ValueError, match="No relevant rivers found."):
            RiverForcing(grid=grid, start_time=self.start_time, end_time=self.end_time)


class TestRiverForcingWithPrescribedIndices:
    start_time = datetime(1998, 1, 1)
    end_time = datetime(1998, 3, 1)

    @pytest.mark.parametrize(
        "indices_fixture", ["single_cell_indices", "multi_cell_indices"]
    )
    def test_indices_stay_untouched(self, indices_fixture, request, iceland_test_grid):
        indices = request.getfixturevalue(indices_fixture)

        river_forcing = RiverForcing(
            grid=iceland_test_grid,
            start_time=self.start_time,
            end_time=self.end_time,
            indices=indices,
        )
        # indices may be reordered (volume sort) and extended (overlap synthetics);
        # verify all user-specified rivers are still present
        assert set(indices.keys()).issubset(set(river_forcing.indices.keys()))

    def test_fraction(
        self,
        river_forcing_with_prescribed_single_cell_indices,
        river_forcing_with_prescribed_multi_cell_indices,
    ):
        def list_non_zero_values(data_array):
            non_zero_values = data_array.values
            return non_zero_values[non_zero_values != 0].tolist()

        # check that all values are integers for single cell rivers
        non_zero_values = river_forcing_with_prescribed_single_cell_indices.ds[
            "river_fraction"
        ]
        is_integer = non_zero_values == np.floor(non_zero_values)
        assert (is_integer).all()

        # check that not all values are integers for multi cell rivers
        non_zero_values = river_forcing_with_prescribed_multi_cell_indices.ds[
            "river_fraction"
        ]
        is_integer = non_zero_values == np.floor(non_zero_values)
        assert not (is_integer).all()

    def test_reproducibility(
        self, river_forcing, river_forcing_with_prescribed_single_cell_indices
    ):
        """river_forcing_with_prescribed_single_cell_indices was created with the
        indices that were automatically inferred for river_forcing.

        Test that these two are identical.
        """
        assert (
            river_forcing.indices
            == river_forcing_with_prescribed_single_cell_indices.indices
        )
        assert river_forcing.ds.identical(
            river_forcing_with_prescribed_single_cell_indices.ds
        )
        assert river_forcing == river_forcing_with_prescribed_single_cell_indices

    @pytest.mark.parametrize(
        "indices,match",
        [
            ({"Hvita(Olfusa)": [(0, 6)]}, "is not located on the coast at grid cell"),
            (
                {"Hvita(Olfusa)": [(8, 6), (0, 6)]},
                "is not located on the coast at grid cell",
            ),
            (
                {"Hvita(Olfusa)": [(8, 6)], "fake": [(11, 12)]},
                "The following rivers were not found in the dataset",
            ),
            ("invalid", "`indices` must be a dictionary."),
            ({}, "The provided 'indices' dictionary must contain at least one river."),
            ({123: [(8, 6)]}, "River name `123` must be a string."),
            ({"Hvita(Olfusa)": "8, 6"}, "must be a list of tuples."),
            ({"Hvita(Olfusa)": []}, "must have at least one location"),
            ({"Hvita(Olfusa)": [(8, 6, 7)]}, "must be a tuple of length 2"),
            ({"Hvita(Olfusa)": [("a", 6)]}, "First element of tuple for river"),
            ({"Hvita(Olfusa)": [(8, "b")]}, "Second element of tuple for river"),
            ({"Hvita(Olfusa)": [(20, 6)]}, "Value of eta_rho for river"),
            ({"Hvita(Olfusa)": [(8, 20)]}, "Value of xi_rho for river"),
            ({"Hvita(Olfusa)": [(8, 6), (8, 6)]}, "Duplicate location"),
        ],
    )
    def test_invalid_indices(self, iceland_test_grid, indices, match):
        with pytest.raises(ValueError, match=match):
            RiverForcing(
                grid=iceland_test_grid,
                start_time=self.start_time,
                end_time=self.end_time,
                indices=indices,
            )


class TestCheckRiverLocationsAreAlongCoast:
    """The coast check on the ``from_yaml`` path must agree with the coast
    definition used by auto-discovery (``find_coastal_cells``), including at
    the domain edges.
    """

    @pytest.fixture
    def mask(self):
        # Land column along the western edge (xi_rho=0) and a land island
        # in the interior; everything else is ocean.
        m = np.ones((6, 6))
        m[:, 0] = 0
        m[2:4, 2:4] = 0
        return xr.DataArray(m, dims=("eta_rho", "xi_rho"))

    def test_accepts_coastal_cell_on_domain_edge(self, mask):
        # Regression: a river snapped to the domain-edge land column by
        # auto-discovery used to be rejected when reloaded via from_yaml.
        check_river_locations_are_along_coast(mask, {"edge_river": [(3, 0)]})

    def test_accepts_interior_coastal_cell(self, mask):
        check_river_locations_are_along_coast(mask, {"island": [(2, 2)]})

    def test_rejects_ocean_cell(self, mask):
        with pytest.raises(ValueError, match="not located on the coast"):
            check_river_locations_are_along_coast(mask, {"ocean": [(0, 5)]})

    def test_rejects_inland_cell(self):
        m = np.ones((7, 7))
        m[1:6, 1:6] = 0  # 5x5 land block; (3, 3) is land with no ocean neighbor
        mask = xr.DataArray(m, dims=("eta_rho", "xi_rho"))
        with pytest.raises(ValueError, match="not located on the coast"):
            check_river_locations_are_along_coast(mask, {"inland": [(3, 3)]})

    def test_matches_find_coastal_cells_everywhere(self, mask):
        coast = find_coastal_cells(mask.values)
        for eta in range(mask.sizes["eta_rho"]):
            for xi in range(mask.sizes["xi_rho"]):
                idx = {"r": [(eta, xi)]}
                if coast[eta, xi]:
                    check_river_locations_are_along_coast(mask, idx)
                else:
                    with pytest.raises(ValueError):
                        check_river_locations_are_along_coast(mask, idx)


def _bare_forcing(indices, grid_shape=None):
    """``RiverForcing`` with only ``indices`` (copied) set, for overlap-method tests."""
    rf = RiverForcing.__new__(RiverForcing)
    rf.indices = {name: list(cells) for name, cells in indices.items()}
    rf._river_name_prefix = ""
    if grid_shape is not None:
        h = xr.DataArray(np.zeros(grid_shape), dims=("eta_rho", "xi_rho"))
        rf.grid = SimpleNamespace(ds=xr.Dataset({"h": h}))
    return rf


class TestRiverForcingWithOverlappingIndices:
    def test_get_overlapping_rivers(self):
        indices = {
            "RiverA": [(1, 2), (3, 4)],
            "RiverB": [(1, 2), (5, 6)],
            "RiverC": [(7, 8)],
            "RiverD": [(3, 4)],
        }

        rf = _bare_forcing(indices)

        overlapping = rf._get_overlapping_rivers()

        expected = {
            (1, 2): ["RiverA", "RiverB"],
            (3, 4): ["RiverA", "RiverD"],
        }

        # Check keys
        assert set(overlapping.keys()) == set(expected.keys())

        # Check that all expected rivers are present for each overlapping cell
        for idx, rivers in expected.items():
            assert set(overlapping[idx]) == set(rivers)

        # Confirm non-overlapping indices are not present
        assert (5, 6) not in overlapping
        assert (7, 8) not in overlapping

    @pytest.fixture
    def mock_river_dataset_with_simple_overlap(self):
        """Creates a small mock dataset with overlapping rivers."""
        ntracers = 1
        river_names = ["RiverA", "RiverB", "RiverC"]
        tracer_names = ["temp"]
        nriver = len(river_names)

        ds = xr.Dataset(
            {
                "river_volume": (("time", "nriver"), [[2.0, 3.0, 4.0]]),
                "river_tracer": (
                    ("time", "ntracers", "nriver"),
                    [[[10.0, 20.0, 30.0]]],
                ),
            },
            coords={
                "time": [0],
                "ntracers": range(ntracers),
                "nriver": range(nriver),
                "river_name": ("nriver", river_names),
                "tracer_name": ("ntracers", tracer_names),
            },
        )

        # Assign overlapping indices to two rivers
        indices = {
            "RiverA": [(10, 20), (10, 21)],
            "RiverB": [(10, 20)],
            "RiverC": [(15, 25)],
        }

        return ds, indices

    @pytest.fixture
    def mock_river_dataset_with_complex_overlap(self):
        """Creates a small mock dataset with overlapping rivers."""
        ntracers = 1
        river_names = ["RiverA", "RiverB", "RiverC"]
        tracer_names = ["temp"]
        nriver = len(river_names)

        ds = xr.Dataset(
            {
                "river_volume": (("time", "nriver"), [[1.0, 2.0, 3.0]]),
                "river_tracer": (
                    ("time", "ntracers", "nriver"),
                    [[[10.0, 20.0, 30.0]]],
                ),
            },
            coords={
                "time": [0],
                "ntracers": range(ntracers),
                "nriver": range(nriver),
                "river_name": ("nriver", river_names),
                "tracer_name": ("ntracers", tracer_names),
            },
        )

        # Assign overlapping indices to two rivers
        indices = {
            "RiverA": [(10, 20), (10, 22), (11, 20)],
            "RiverB": [(10, 20), (10, 21), (10, 22)],
            "RiverC": [(15, 25), (10, 21), (11, 23)],
        }

        return ds, indices

    @pytest.mark.parametrize(
        "fixture_name, river_list, idx_pair, expected_volume, expected_tracer",
        [
            (
                "mock_river_dataset_with_simple_overlap",
                ["RiverA", "RiverB"],
                (10, 20),
                2.0 / 2 + 3.0 / 1,
                (10 * (2.0 / 2) + 20 * (3.0 / 1)) / (2.0 / 2 + 3.0 / 1),
            ),
        ],
    )
    def test_create_combined_river(
        self,
        request,
        fixture_name,
        river_list,
        idx_pair,
        expected_volume,
        expected_tracer,
    ):
        ds, indices = request.getfixturevalue(fixture_name)

        rf = _bare_forcing(indices)

        name_to_idx = {n: i for i, n in enumerate(ds.river_name.values)}
        name = "overlap_" + sorted(river_list)[0].replace("GloFAS_", "")
        new_nriver = ds.sizes["nriver"] + 1  # first overlap group (i=0)
        rf.indices[name] = [idx_pair]
        members = rf._source_volume_fraction()[name][idx_pair]
        assert sorted(members) == sorted(river_list)

        combined_volume, combined_tracer = rf._create_combined_river(
            ds=ds,
            name=name,
            new_nriver=new_nriver,
            members=members,
            name_to_idx=name_to_idx,
        )

        assert combined_volume.sizes["nriver"] == 1
        assert combined_tracer.sizes["nriver"] == 1
        assert combined_volume.coords["river_name"].item() == name
        assert combined_tracer.coords["river_name"].item() == name

        np.testing.assert_allclose(combined_volume.values, expected_volume, rtol=1e-6)
        np.testing.assert_allclose(
            combined_tracer.values, [[[expected_tracer]]], rtol=1e-6
        )

    @pytest.mark.parametrize(
        "fixture_name, expected_volumes",
        [
            # RiverA has 2 cells, 1 overlap -> scale = 0.5
            # RiverB has 1 cell, 1 overlap -> scale = 0.0
            # RiverC has 1 cell, 0 overlap -> stays the same
            ("mock_river_dataset_with_simple_overlap", [1.0, 0.0, 4.0]),
            # RiverA has 3 cells, 2 overlaps -> scale = 1/3
            # RiverB has 3 cells, 3 overlaps -> scale = 0.0
            # RiverC has 3 cells, 1 overlap -> scale = 2/3
            (
                "mock_river_dataset_with_complex_overlap",
                [1.0 * (1 / 3), 0.0, 3.0 * (2 / 3)],
            ),
        ],
    )
    def test_reduce_river_volumes(self, request, fixture_name, expected_volumes):
        ds, indices = request.getfixturevalue(fixture_name)

        # Manually create RiverForcing instance with mock indices, plus one
        # overlap river per shared cell
        rf = _bare_forcing(indices)
        for i, cell in enumerate(rf._get_overlapping_rivers()):
            rf.indices[f"{OVERLAP_RIVER_PREFIX}{i}"] = [cell]

        # Apply volume reduction
        ds_out = rf._reduce_river_volumes(ds.copy())

        # Validate reduced volumes
        actual = ds_out["river_volume"].sel(time=0).values
        np.testing.assert_allclose(actual, expected_volumes, rtol=1e-6)

    @pytest.mark.parametrize(
        "mock_river_dataset_fixture, expected_synthetic_count",
        [
            ("mock_river_dataset_with_simple_overlap", 1),
            ("mock_river_dataset_with_complex_overlap", 3),
        ],
    )
    def test_handle_overlapping_rivers(
        self, mock_river_dataset_fixture, expected_synthetic_count, request
    ):
        ds, indices = request.getfixturevalue(mock_river_dataset_fixture)

        rf = _bare_forcing(indices)

        ds_out = rf._handle_overlapping_rivers(ds)

        # Assert number of synthetic rivers added
        expected_nriver = ds.sizes["nriver"] + expected_synthetic_count
        assert ds_out.sizes["nriver"] == expected_nriver

        # Check no river's volume increased
        for name in ds["river_name"].values:
            river_idx = np.where(ds["river_name"].values == name)[0].item()
            assert (
                ds_out["river_volume"].isel(nriver=river_idx).item()
                <= ds["river_volume"].isel(nriver=river_idx).item()
            )

        # Check rivers that contribute to overlapping indices have strictly decreased volume
        overlapping = rf._get_overlapping_rivers()
        for name, idx_list in indices.items():
            if name in ds["river_name"].values and any(
                idx in overlapping for idx in idx_list
            ):
                river_idx = np.where(ds["river_name"].values == name)[0].item()
                assert (
                    ds_out["river_volume"].isel(nriver=river_idx).item()
                    < ds["river_volume"].isel(nriver=river_idx).item()
                )

        # Check that total volume is preserved (within tolerance)
        np.testing.assert_allclose(
            ds_out["river_volume"].sum(dim="nriver").values,
            ds["river_volume"].sum(dim="nriver").values,
            rtol=1e-6,
        )

        # Check that the synthetic river volume is positive and tracer is not NaN
        synthetic_idx = ds_out.sizes["nriver"] - 1
        assert ds_out["river_volume"].isel(nriver=synthetic_idx).item() > 0
        assert not np.isnan(ds_out["river_tracer"].isel(nriver=synthetic_idx).item())

    def test_static_sort_keys(self, mock_river_dataset_with_complex_overlap):
        ds, indices = mock_river_dataset_with_complex_overlap
        rf = _bare_forcing(indices)
        ds_out = rf._handle_overlapping_rivers(ds)
        names = [str(n) for n in ds_out.river_name.values]
        size = {"RiverA": 3.0, "RiverB": 6.0, "RiverC": 9.0}

        keys = dict(zip(names, rf._static_sort_keys(names, size)))

        # Each member gives size / n_cells to every overlap cell it shares and
        # keeps that amount per unshared cell.
        assert keys["RiverA"] == pytest.approx(1.0)
        assert keys["RiverB"] == pytest.approx(0.0)
        assert keys["RiverC"] == pytest.approx(6.0)
        overlap_keys = sorted(
            v for n, v in keys.items() if n.startswith(OVERLAP_RIVER_PREFIX)
        )
        np.testing.assert_allclose(overlap_keys, [3.0, 3.0, 5.0])
        assert sum(keys.values()) == pytest.approx(sum(size.values()))

    def test_source_volume_fraction(self, mock_river_dataset_with_complex_overlap):
        ds, indices = mock_river_dataset_with_complex_overlap
        rf = _bare_forcing(indices)
        rf._handle_overlapping_rivers(ds)

        src_fraction = rf._source_volume_fraction()

        # Every source river's volume is fully placed
        totals: dict[str, float] = {}
        for cells in src_fraction.values():
            for members in cells.values():
                for src, fraction in members.items():
                    totals[src] = totals.get(src, 0.0) + fraction
        assert totals == pytest.approx(dict.fromkeys(indices, 1.0))
        # Each overlap river owns exactly its one cell; RiverB is fully absorbed
        for name, cells in src_fraction.items():
            if name.startswith(OVERLAP_RIVER_PREFIX):
                assert list(cells) == [tuple(rf.indices[name][0])]
        assert src_fraction["RiverB"] == {}

    @pytest.mark.parametrize(
        "indices",
        [
            {
                "RiverA": [(10, 20), (10, 21)],
                "RiverB": [(10, 20)],
                "RiverC": [(15, 25)],
            },
            {"RiverA": [(1, 1), (1, 2)], "RiverB": [(2, 2)], "RiverC": [(3, 3)]},
        ],
        ids=["overlap", "no_overlap"],
    )
    def test_handle_overlapping_rivers_does_not_mutate_input(
        self, mock_river_dataset_with_simple_overlap, indices
    ):
        ds, _ = mock_river_dataset_with_simple_overlap
        rf = _bare_forcing(indices)
        before = ds["river_volume"].values.copy()

        rf._handle_overlapping_rivers(ds)

        np.testing.assert_array_equal(ds["river_volume"].values, before)

    def test_order_independent_of_time_window(self, iceland_test_grid):
        def build(start, end):
            return RiverForcing(
                grid=iceland_test_grid,
                start_time=start,
                end_time=end,
                convert_to_climatology="never",
            ).ds

        # 1998 has no Dai data for four of these rivers; 1980 has all of them.
        sparse = build(datetime(1998, 1, 1), datetime(1998, 3, 1))
        full = build(datetime(1980, 6, 1), datetime(1980, 9, 1))

        # Descending Dai vol_stn after the (8, 6) merge; absorbed rivers by name.
        expected = [
            "overlap_Bruara",
            "JkulsFjll",
            "Lagarfljot",
            "Svarta",
            "Bruara",
            "Hvita(Olfusa)",
            "Thjorsa",
        ]
        assert list(sparse.river_name.values) == expected
        assert list(full.river_name.values) == expected
        np.testing.assert_array_equal(
            sparse.river_index.values, full.river_index.values
        )

    @pytest.mark.parametrize(
        "fixture_name",
        [
            "mock_river_dataset_with_simple_overlap",
            "mock_river_dataset_with_complex_overlap",
        ],
    )
    @pytest.mark.parametrize("overlap_first", [True, False])
    def test_overlap_cells_placed_and_volume_conserved(
        self, request, fixture_name, overlap_first
    ):
        ds, indices = request.getfixturevalue(fixture_name)
        rf = _bare_forcing(indices, grid_shape=(20, 30))
        total_in = float(ds["river_volume"].sum())

        ds_out = rf._handle_overlapping_rivers(ds)
        names = [str(n) for n in ds_out.river_name.values]
        order = sorted(
            range(len(names)), key=lambda i: names[i].startswith(OVERLAP_RIVER_PREFIX)
        )
        if overlap_first:
            order = order[::-1]
        ds_out = rf._reindex_nriver(ds_out.isel(nriver=order))
        ds_out = rf._write_indices_into_dataset(ds_out)

        river_index = ds_out["river_index"].values
        river_fraction = ds_out["river_fraction"].values
        volume = ds_out["river_volume"].isel(time=0).values
        names = [str(n) for n in ds_out.river_name.values]
        assert len(set(names)) == len(names)
        for name, cells in rf.indices.items():
            if name.startswith(OVERLAP_RIVER_PREFIX):
                assert river_index[cells[0]] == names.index(name) + 1
        placed = sum(
            volume[int(i) - 1] * f
            for i, f in zip(river_index.ravel(), river_fraction.ravel())
            if i > 0
        )
        np.testing.assert_allclose(placed, total_in, rtol=1e-6)

    def test_overlap_names_unique_with_suffixed_river_names(self):
        names = ["RiverA", "RiverA_2", "RiverB", "RiverC", "RiverD"]
        ds = xr.Dataset(
            {
                "river_volume": (("time", "nriver"), [[1.0] * 5]),
                "river_tracer": (("time", "ntracers", "nriver"), [[[10.0] * 5]]),
            },
            coords={
                "time": [0],
                "ntracers": [0],
                "nriver": range(5),
                "river_name": ("nriver", names),
                "tracer_name": ("ntracers", ["temp"]),
            },
        )
        rf = _bare_forcing(
            {
                "RiverA": [(1, 1), (2, 2)],
                "RiverB": [(1, 1)],
                "RiverC": [(2, 2)],
                "RiverA_2": [(3, 3)],
                "RiverD": [(3, 3)],
            }
        )

        ds_out = rf._handle_overlapping_rivers(ds)

        out_names = [str(n) for n in ds_out.river_name.values]
        assert len(set(out_names)) == len(out_names)
        assert sum(n.startswith(OVERLAP_RIVER_PREFIX) for n in out_names) == 3

    def test_overlap_strip_from_provided_indices(
        self, iceland_test_grid, single_cell_indices
    ):
        # Simulate indices saved from a prior run that includes a synthetic river.
        # Constructing RiverForcing with these indices must not raise ValueError
        # about overlap_ not found in the source dataset.
        indices_with_overlap = {
            **single_cell_indices,
            "overlap_Bruara": [(8, 6)],
        }
        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            indices=indices_with_overlap,
        )
        # The real check is that construction above didn't raise: a leaked stale
        # "overlap_Bruara" key would have made extract_named_rivers look it up
        # in the source dataset and fail.
        assert len(rf.indices) > 0


class TestRiverForcingBGCSource:
    def test_bgc_constants_by_default(self, iceland_test_grid, single_cell_indices):
        defaults = BGCMarbl.river_defaults()
        river_forcing = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            indices=single_cell_indices,
            include_bgc=True,
        )

        assert river_forcing.bgc_source.model_dump() == {
            "name": "CONSTANTS",
            "fill": {"name": "CONSTANTS"},
        }
        tracer_names = list(river_forcing.ds.tracer_name.values)
        po4 = river_forcing.ds.river_tracer.isel(ntracers=tracer_names.index("PO4"))
        alk = river_forcing.ds.river_tracer.isel(ntracers=tracer_names.index("ALK"))
        np.testing.assert_allclose(float(po4.min()), defaults["PO4"], rtol=1e-6)
        np.testing.assert_allclose(float(alk.min()), defaults["ALK"], rtol=1e-6)

    def test_bgc_rivr2o_requires_path(self, iceland_test_grid, single_cell_indices):
        with pytest.raises(ValueError, match="path"):
            RiverForcing(
                grid=iceland_test_grid,
                start_time=datetime(1998, 1, 1),
                end_time=datetime(1998, 3, 1),
                indices=single_cell_indices,
                include_bgc=True,
                bgc_source={"name": "RIVR2O"},
            )

    def test_bgc_rivr2o_default_fill_source(
        self, tmp_path, iceland_test_grid, single_cell_indices
    ):
        lat = np.arange(55.0, 75.5, 0.5)
        lon = np.arange(325.0, 355.5, 0.5)
        path = tmp_path / "rivr2o_riverinputs_1998.nc"
        write_rivr2o_file(
            path,
            lat,
            lon,
            {
                "DIC": np.full((len(lat), len(lon)), 100.0),
                "DIN": np.full((len(lat), len(lon)), 100.0),
                "DOC_l": np.full((len(lat), len(lon)), 50.0),
                "DOC_sl": np.full((len(lat), len(lon)), 50.0),
                "POC": np.full((len(lat), len(lon)), 25.0),
                "DIP": np.full((len(lat), len(lon)), 100.0),
            },
        )
        river_forcing = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            indices=single_cell_indices,
            include_bgc=True,
            bgc_source={"name": "RIVR2O", "path": str(path)},
        )
        assert river_forcing.bgc_source.fill.name == "CONSTANTS"

    def test_rivr2o_climatology_discharge_repeats_bgc_varies_by_year(
        self, tmp_path, iceland_test_grid, single_cell_indices
    ):
        """Dai climatology + RIVR2O: repeating Q, year-varying alkalinity (like plot)."""
        lat = np.arange(55.0, 75.5, 0.5)
        lon = np.arange(325.0, 355.5, 0.5)
        paths = []
        for year in (1998, 1999, 2000):
            export = float(year)
            tracer_values = {
                "DIC": np.full((len(lat), len(lon)), export),
                "DIN": np.full((len(lat), len(lon)), export),
                "DOC_l": np.full((len(lat), len(lon)), export / 2),
                "DOC_sl": np.full((len(lat), len(lon)), export / 2),
                "POC": np.full((len(lat), len(lon)), export / 4),
                "DIP": np.full((len(lat), len(lon)), export),
            }
            paths.append(
                tmp_path / f"rivr2o_riverinputs_{year}.nc",
            )
            write_rivr2o_file(paths[-1], lat, lon, tracer_values)

        river_forcing = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(2000, 12, 31),
            indices=single_cell_indices,
            include_bgc=True,
            bgc_source={"name": "RIVR2O", "path": [str(p) for p in paths]},
            convert_to_climatology="always",
        )

        assert river_forcing.climatology
        assert (
            str(river_forcing.ds.attrs.get("discharge_climatology")).lower() == "true"
        )
        assert river_forcing.ds.sizes["river_time"] == 36
        assert not hasattr(river_forcing.ds.river_time, "cycle_length")

        abs_time = river_forcing.ds["abs_time"]
        jan_steps = np.where(abs_time.dt.month.values == 1)[0]

        volume = river_forcing.ds["river_volume"].isel(nriver=0)
        np.testing.assert_allclose(
            float(volume.isel(river_time=jan_steps[0]).values),
            float(volume.isel(river_time=jan_steps[-1]).values),
            rtol=1e-6,
        )

        alk = river_forcing.ds.river_tracer.sel(
            ntracers=river_forcing.ds.tracer_name == "ALK"
        ).isel(nriver=0)
        alk_jan_first = float(alk.isel(river_time=jan_steps[0]).squeeze().values)
        alk_jan_last = float(alk.isel(river_time=jan_steps[-1]).squeeze().values)
        assert alk_jan_first != alk_jan_last


class TestRiverForcingBGCModel:
    """The bgc_model field: axis definition, validation, YAML round-trip."""

    def _make(self, iceland_test_grid, single_cell_indices, **kwargs):
        return RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            indices=single_cell_indices,
            **kwargs,
        )

    def test_physics_only_two_tracer_axis(self, iceland_test_grid, single_cell_indices):
        # Invariant: include_bgc=False (the default) produces a physics-only
        # file regardless of bgc_model; the field is inert.
        rf = self._make(iceland_test_grid, single_cell_indices)
        assert rf.ds.sizes["ntracers"] == 2
        assert list(rf.ds.tracer_name.values) == ["temp", "salt"]

    def test_bgc_axis_follows_model(self, iceland_test_grid, single_cell_indices):
        from roms_tools import BGCMarbl

        rf = self._make(iceland_test_grid, single_cell_indices, include_bgc=True)
        assert rf.bgc_model is BGCMarbl
        assert tuple(rf.ds.tracer_name.values) == BGCMarbl.TRACER_NAMES

    def test_bgc_model_instance_rejected(self, iceland_test_grid, single_cell_indices):
        from roms_tools import BGCMarbl

        with pytest.raises(ValueError, match="class"):
            self._make(
                iceland_test_grid,
                single_cell_indices,
                include_bgc=True,
                bgc_model=BGCMarbl(),
            )

    def test_bgc_model_yaml_round_trip(
        self, iceland_test_grid, single_cell_indices, tmp_path
    ):
        from roms_tools import BGCMarbl

        rf = self._make(iceland_test_grid, single_cell_indices, include_bgc=True)
        filepath = tmp_path / "test_bgc_model_yaml"
        rf.to_yaml(filepath)
        assert "bgc_model: BGCMarbl" in filepath.read_text()
        restored = RiverForcing.from_yaml(filepath)
        assert restored.bgc_model is BGCMarbl
        assert restored == rf

    def test_yaml_without_bgc_model_key_uses_default(
        self, iceland_test_grid, single_cell_indices, tmp_path
    ):
        from roms_tools import BGCMarbl

        # YAML files written before the bgc_model field existed must load
        # with the default model.
        rf = self._make(iceland_test_grid, single_cell_indices)
        filepath = tmp_path / "test_no_bgc_model_key"
        rf.to_yaml(filepath)
        stripped = "\n".join(
            line
            for line in filepath.read_text().splitlines()
            if not line.strip().startswith("bgc_model:")
        )
        filepath.write_text(stripped)
        restored = RiverForcing.from_yaml(filepath)
        assert restored.bgc_model is BGCMarbl


class TestRiverForcingRivr2oFromTestData:
    def test_dynamic_tracers_differ_from_defaults(self, river_forcing_with_rivr2o_bgc):
        defaults = BGCMarbl.river_defaults()
        river_forcing = river_forcing_with_rivr2o_bgc

        def tracer(name):
            return river_forcing.ds.river_tracer.sel(
                ntracers=river_forcing.ds.tracer_name == name
            ).squeeze("ntracers", drop=True)

        assert not np.allclose(tracer("DIC").values, defaults["DIC"])
        assert not np.allclose(tracer("ALK").values, defaults["ALK"])
        np.testing.assert_allclose(
            float(tracer("SiO3").min()), defaults["SiO3"], rtol=1e-6
        )

    def test_roundtrip_yaml(self, river_forcing_with_rivr2o_bgc, tmp_path):
        filepath = tmp_path / "river_forcing_rivr2o.yaml"
        river_forcing_with_rivr2o_bgc.to_yaml(filepath)
        restored = RiverForcing.from_yaml(filepath)
        assert river_forcing_with_rivr2o_bgc == restored


class TestRiverForcingWithGloFAS:
    def test_successful_initialization(self, river_forcing_with_glofas):
        rf = river_forcing_with_glofas
        assert isinstance(rf.ds, xr.Dataset)
        assert len(rf.ds.nriver) > 0
        assert len(rf.indices) > 0
        assert "river_volume" in rf.ds
        assert "river_tracer" in rf.ds
        assert "river_time" in rf.ds

    def test_river_names_have_coordinate_format(self, river_forcing_with_glofas):
        rf = river_forcing_with_glofas
        for name in rf.indices:
            if name.startswith("overlap_"):
                continue
            assert name.startswith("GloFAS_"), f"{name!r} missing GloFAS_ prefix"
            parts = name.split("_")
            assert len(parts) >= 3, f"{name!r} does not match GloFAS_<lat>_<lon> format"
            assert parts[1][-1] in ("N", "S"), f"lat part {parts[1]!r} missing N/S"
            assert parts[2][-1] in ("E", "W"), f"lon part {parts[2]!r} missing E/W"

    def test_overlap_rivers_created(self, river_forcing_with_glofas):
        rf = river_forcing_with_glofas
        overlap_keys = [k for k in rf.indices if k.startswith("overlap_")]
        assert len(overlap_keys) >= 1, (
            "Expected at least one overlap_ river from two stations at the same coordinate"
        )

    def test_round_trip_yaml(self, river_forcing_with_glofas, tmp_path, caplog):
        filepath = tmp_path / "test_yaml_glofas"
        river_forcing_with_glofas.to_yaml(filepath)

        caplog.clear()
        with caplog.at_level(logging.INFO):
            river_forcing_from_file = RiverForcing.from_yaml(filepath)

        assert "Use provided river indices." in caplog.text
        assert river_forcing_with_glofas == river_forcing_from_file
        filepath.unlink()

    def test_min_discharge_m3s_override(self, iceland_test_grid, glofas_test_file):
        """``min_discharge_m3s`` overrides GloFAS's 1.0 m3/s default: a
        100 m3/s station keeps its discharge under the default floor and is
        kept with zero discharge under a 250 m3/s one.
        """
        rf_default = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            source={"name": "GLOFAS", "path": Path(glofas_test_file)},
        )
        assert "GloFAS_64.82N_22.78W" in rf_default.indices

        rf_override = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            source={"name": "GLOFAS", "path": Path(glofas_test_file)},
            min_discharge_m3s=250.0,
        )
        assert rf_override.indices.keys() == rf_default.indices.keys()
        names = [str(n) for n in rf_override.ds.river_name.values]
        volume = rf_override.ds.river_volume.mean("river_time").values
        assert volume[names.index("GloFAS_64.82N_22.78W")] == 0.0
        assert volume[names.index("GloFAS_65.47N_23.62W")] > 0.0

    def test_below_floor_overlap_merge_is_zeroed(
        self, iceland_test_grid, tmp_path_factory
    ):
        """A merged 'overlap_*' river below the floor is kept with zero
        discharge.
        """
        path = tmp_path_factory.mktemp("glofas_tiny_overlap") / "glofas_tiny.nc"
        times = np.array(["1998-01-15", "1998-02-15"], dtype="datetime64[ns]")
        lats = np.array([65.12, 65.12], dtype=np.float32)
        lons = np.array([-20.43, -20.43], dtype=np.float32)
        names = ["GloFAS_65.12N_20.43W", "GloFAS_65.12N_20.43W_b"]
        flow = np.tile(np.array([0.3, 0.4], dtype=np.float32), (2, 1))
        vol = np.array([0.3, 0.4], dtype=np.float32)
        write_glofas_file(path, lats, lons, flow, names, times, vol=vol)

        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            source={"name": "GLOFAS", "path": path},
        )
        river_names = [str(n) for n in rf.ds.river_name.values]
        merged = [
            i for i, n in enumerate(river_names) if n.startswith(OVERLAP_RIVER_PREFIX)
        ]
        assert len(merged) == 1
        assert np.all(rf.ds.river_volume.isel(nriver=merged[0]).values == 0.0)

    def test_partly_shared_river_below_floor_is_zeroed(self, iceland_test_grid):
        """A two-cell river below the floor that shares one cell is zeroed like any
        other river below the floor.
        """
        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            convert_to_climatology="never",
            indices={"Bruara": [(8, 6), (7, 6)], "Thjorsa": [(8, 6)]},
            min_discharge_m3s=100.0,
        )
        names = [str(n) for n in rf.ds.river_name.values]
        volume = rf.ds.river_volume.mean("river_time").values
        assert volume[names.index("Bruara")] == 0.0


class TestRiverForcingGloFASClimatology:
    """GloFAS-specific time/climatology behavior, pinned to a daily multi-year case."""

    @staticmethod
    def _write_daily_glofas_file(tmp_path):
        path = tmp_path / "glofas_daily.nc"
        lats = np.array([65.12, 64.82, 65.47], dtype=np.float32)
        lons = np.array([-20.43, -22.78, -23.62], dtype=np.float32)
        names = [
            "GloFAS_65.12N_20.43W",
            "GloFAS_64.82N_22.78W",
            "GloFAS_65.47N_23.62W",
        ]
        times = np.arange(
            np.datetime64("1998-01-01"), np.datetime64("2000-01-01")
        ).astype("datetime64[ns]")
        day_of_year = (
            (times - times.astype("datetime64[Y]")).astype("timedelta64[D]").astype(int)
        )
        seasonal = 100.0 + 50.0 * np.sin(2 * np.pi * day_of_year / 365.0)
        flow = np.stack([seasonal * scale for scale in (1.0, 0.5, 0.8)], axis=1).astype(
            np.float32
        )
        vol = np.array([100.0, 50.0, 80.0], dtype=np.float32)
        write_glofas_file(path, lats, lons, flow, names, times, vol=vol)
        return path

    @pytest.mark.parametrize(
        "convert_to_climatology", ["never", "if_any_missing", "always"]
    )
    def test_convert_to_climatology_options(
        self, iceland_test_grid, tmp_path, convert_to_climatology
    ):
        path = self._write_daily_glofas_file(tmp_path)
        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1999, 12, 31),
            source={"name": "GLOFAS", "path": path},
            convert_to_climatology=convert_to_climatology,
        )
        if convert_to_climatology == "always":
            assert rf.climatology
            assert len(rf.ds.month) == 12
        else:
            # The synthetic daily series has no missing values, so
            # "if_any_missing" behaves like "never": the full daily time
            # series is retained rather than collapsed to a climatology.
            assert not rf.climatology
            assert len(rf.ds.river_time) > 365

    def test_daily_multiyear_output_is_reproducible(self, iceland_test_grid, tmp_path):
        path = self._write_daily_glofas_file(tmp_path)
        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1999, 12, 31),
            source={"name": "GLOFAS", "path": path},
        )

        yaml_filepath = tmp_path / "daily_glofas.yaml"
        filepath1 = tmp_path / "daily1.nc"
        filepath2 = tmp_path / "daily2.nc"

        rf.to_yaml(yaml_filepath)
        rf.save(filepath1)
        rf_from_file = RiverForcing.from_yaml(yaml_filepath)
        rf_from_file.save(filepath2)

        hash1 = calculate_file_hash(filepath1)
        hash2 = calculate_file_hash(filepath2)
        assert hash1 == hash2, f"Hashes do not match: {hash1} != {hash2}"


class TestRiverTemperaturePureHelpers:
    """Unit tests for the free-function helpers, using small synthetic data."""

    @pytest.mark.parametrize("straddle", [False, True])
    def test_sample_tair_at_river_mouths_picks_nearest_cell(self, straddle):
        # A 3x3 native grid in 0-360 convention; each cell has a distinct value
        # so we can confirm exactly which cell was picked.
        lat = np.array([10.0, 20.0, 30.0])
        lon = np.array([350.0, 355.0, 0.0])  # wraps past 360 -> 0
        time = np.array([np.datetime64("2020-01-01"), np.datetime64("2020-01-02")])
        values = np.arange(2 * 3 * 3, dtype=np.float64).reshape(2, 3, 3)
        tair = xr.DataArray(
            values,
            dims=("time", "latitude", "longitude"),
            coords={"time": time, "latitude": lat, "longitude": lon},
        )

        # River sits right at lat=20, and near lon=0 (i.e. 360 in native
        # convention). In non-straddle (0-360) space that's lon=360=0;
        # in straddle (-180-180) space that's also lon=0.
        river_lats = np.array([20.0])
        river_lons = np.array([0.0])

        result = _sample_tair_at_river_mouths(
            tair, "latitude", "longitude", river_lons, river_lats, straddle
        )
        assert result.dims == ("time", "nriver")
        # Nearest cell to (lat=20, lon=0/360) is grid index (row=1, col=2).
        expected = values[:, 1, 2]
        np.testing.assert_array_equal(result.values[:, 0], expected)

    def test_sample_tair_at_river_mouths_dask_backed_matches_eager(self):
        """Chunkwise sampling matches plain `.isel()` exactly for real-world
        `(time, latitude, longitude)` input -- a performance path, not a
        different algorithm. Dim order can differ for other orderings; see
        `_sample_points_chunkwise`.
        """
        lat = np.array([10.0, 20.0, 30.0])
        lon = np.array([350.0, 355.0, 0.0])
        time = np.array([np.datetime64("2020-01-01"), np.datetime64("2020-01-02")])
        values = np.arange(2 * 3 * 3, dtype=np.float64).reshape(2, 3, 3)
        river_lats = np.array([20.0, 10.0])
        river_lons = np.array([0.0, 355.0])

        def make_tair(chunk):
            tair = xr.DataArray(
                values,
                dims=("time", "latitude", "longitude"),
                coords={"time": time, "latitude": lat, "longitude": lon},
            )
            return tair.chunk(chunk) if chunk else tair

        eager_result = _sample_tair_at_river_mouths(
            make_tair(None), "latitude", "longitude", river_lons, river_lats, False
        )
        dask_result = _sample_tair_at_river_mouths(
            make_tair({"time": 1}),
            "latitude",
            "longitude",
            river_lons,
            river_lats,
            False,
        )
        assert dask_result.chunks is not None
        np.testing.assert_array_equal(dask_result.values, eager_result.values)
        assert dask_result.dims == eager_result.dims

    def test_sample_tair_at_river_mouths_dask_many_time_chunks_matches_eager(self):
        """Regression test for the ERA5 OOM: a source chunked one step per
        time index (like ARCO) used to materialize far more than the
        sampled points needed. Uses enough chunks/rivers to actually
        exercise multiple blocks, not just one.
        """
        rng = np.random.default_rng(0)
        n_time, n_lat, n_lon, n_rivers = 12, 5, 6, 8
        lat = np.linspace(10.0, 30.0, n_lat)
        lon = np.linspace(300.0, 359.0, n_lon)
        time = np.arange(
            np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + n_time
        )
        values = rng.random((n_time, n_lat, n_lon))
        river_lats = rng.uniform(lat.min(), lat.max(), n_rivers)
        river_lons = rng.uniform(lon.min(), lon.max(), n_rivers)

        def make_tair(chunk):
            tair = xr.DataArray(
                values,
                dims=("time", "latitude", "longitude"),
                coords={"time": time, "latitude": lat, "longitude": lon},
            )
            return tair.chunk(chunk) if chunk else tair

        eager_result = _sample_tair_at_river_mouths(
            make_tair(None), "latitude", "longitude", river_lons, river_lats, False
        )
        dask_result = _sample_tair_at_river_mouths(
            make_tair({"time": 1}),
            "latitude",
            "longitude",
            river_lons,
            river_lats,
            False,
        )
        assert len(dask_result.chunks[0]) == n_time  # actually multi-chunk, not merged
        np.testing.assert_array_equal(dask_result.values, eager_result.values)

    def test_sample_tair_at_river_mouths_dask_backed_raises_no_deprecation_warning(
        self, recwarn
    ):
        """Regression test: without explicit `meta`, `map_blocks` probes the
        function on a synthetic zero-sized array to infer dtype, and
        indexing that empty array raised a DeprecationWarning on every call.
        Checks for that warning specifically, not "zero warnings of any
        kind", so this stays robust if an unrelated library starts warning
        here.
        """
        lat = np.array([10.0, 20.0, 30.0])
        lon = np.array([350.0, 355.0, 0.0])
        time = np.array([np.datetime64("2020-01-01"), np.datetime64("2020-01-02")])
        values = np.arange(2 * 3 * 3, dtype=np.float64).reshape(2, 3, 3)
        tair = xr.DataArray(
            values,
            dims=("time", "latitude", "longitude"),
            coords={"time": time, "latitude": lat, "longitude": lon},
        ).chunk({"time": 1})

        result = _sample_tair_at_river_mouths(
            tair, "latitude", "longitude", np.array([0.0]), np.array([20.0]), False
        )
        result.compute()
        assert not any(issubclass(w.category, DeprecationWarning) for w in recwarn)

    def test_smooth_and_floor_air_temp_floors_negative_values(self):
        time = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-11"))
        # Constant -5 degC everywhere: after smoothing it should still be
        # exactly -5, then floored to 0.
        values = np.full((len(time), 1), -5.0)
        tair = xr.DataArray(values, dims=("time", "nriver"), coords={"time": time})
        result = _smooth_and_floor_air_temp(tair, "time", window_days=3)
        assert (result.values >= 0.0).all()
        np.testing.assert_allclose(result.values, 0.0)

    def test_smooth_and_floor_air_temp_smooths_in_time(self):
        time = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-11"))
        # A single spike on day 5; a wide smoothing window should pull it
        # most of the way down towards the surrounding baseline of 10.
        values = np.full((len(time),), 10.0)
        values[5] = 100.0
        tair = xr.DataArray(values, dims=("time",), coords={"time": time})
        result = _smooth_and_floor_air_temp(tair, "time", window_days=10)
        assert result.values[5] < 100.0
        assert result.values[5] > 10.0

    def test_smooth_and_floor_air_temp_window_wider_than_record_does_not_crash(self):
        """Regression test: a smoothing window longer than the available time
        series (e.g. the default 30-day window against a short forcing period)
        used to make dask's rolling `map_overlap` raise an opaque
        "overlapping depth ... larger than your array" error. The window
        should be clamped to the record length instead.
        """
        time = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-11"))
        values = np.full((len(time),), 5.0)
        tair = xr.DataArray(values, dims=("time",), coords={"time": time}).chunk(
            {"time": -1}
        )
        result = _smooth_and_floor_air_temp(tair, "time", window_days=30)
        np.testing.assert_allclose(result.compute().values, 5.0)

    def test_smooth_and_floor_air_temp_single_timestep_does_not_crash(self):
        """Regression test: with a single time step, `np.diff` on the time
        coordinate is empty, so `np.median` of it is NaN -- `round(NaN)` used
        to raise `ValueError: cannot convert float NaN to integer`. A single
        step has nothing to smooth over, so this should just apply the floor.
        """
        time = np.array([np.datetime64("2020-01-01")])
        tair = xr.DataArray([-3.0], dims=("time",), coords={"time": time})
        result = _smooth_and_floor_air_temp(tair, "time", window_days=30)
        np.testing.assert_allclose(result.values, [0.0])

    def test_climatological_river_temp_reduces_to_day_of_year(self):
        # Two years of data, identical seasonal cycle each year, so the
        # multi-year day-of-year mean should reproduce that cycle exactly.
        times = np.arange(np.datetime64("1998-01-01"), np.datetime64("2000-01-01"))
        doy = (
            (times - times.astype("datetime64[Y]")).astype("timedelta64[D]").astype(int)
        )
        values = np.sin(2 * np.pi * doy / 365.0)
        tair = xr.DataArray(values, dims=("time",), coords={"time": times})

        # Target: a single climatology day, Jan 1 on a placeholder year.
        river_time_coord = xr.DataArray(
            [np.datetime64("2000-01-01")], dims=("river_time",)
        )
        result = _climatological_river_temp(tair, "time", river_time_coord)
        assert result.dims == ("time",)
        # Jan 1 has doy=0 in both years -> sin(0) == 0.
        np.testing.assert_allclose(result.values, 0.0, atol=1e-8)

    def test_climatological_river_temp_wraps_around_year_end(self):
        # Source spans a single non-leap year, so its dayofyear bins run
        # 1..365 (period=365). Mark only dayofyear=1 (Jan 1) with a unique
        # value; everything else (including dayofyear=365, Dec 31) is 0.
        times = np.arange(np.datetime64("1999-01-01"), np.datetime64("2000-01-01"))
        doy = times[0].astype("datetime64[D]")
        is_jan_1 = times.astype("datetime64[D]") == doy
        values = np.where(is_jan_1, 42.0, 0.0)
        tair = xr.DataArray(values, dims=("time",), coords={"time": times})

        # Target: Dec 31 of a *leap* placeholder year -> dayofyear=366. Raw
        # distance to doy=1 is 365 (huge), but wrapped around a period-365
        # cycle it's the *nearest* bin (distance 0) -- nearer than the
        # unmarked doy=365 bin (wrapped distance 1). Confirms wraparound,
        # not just naive nearest-by-raw-difference.
        river_time_coord = xr.DataArray(
            [np.datetime64("2000-12-31")], dims=("river_time",)
        )
        result = _climatological_river_temp(tair, "time", river_time_coord)
        assert result.values[0] == pytest.approx(42.0)


class TestCheckSurfaceForcingSourceCoverage:
    """Unit tests for `RiverForcing._check_surface_forcing_source_coverage`."""

    @staticmethod
    def _make_dummy(start_time, end_time):
        rf = RiverForcing.__new__(RiverForcing)
        rf.start_time = start_time
        rf.end_time = end_time
        return rf

    def test_raises_when_source_does_not_cover_requested_range(self):
        rf = self._make_dummy(datetime(2020, 1, 1), datetime(2020, 1, 10))
        tair = xr.DataArray(
            [1.0, 2.0],
            dims=("time",),
            coords={
                "time": [
                    np.datetime64("2020-01-01"),
                    np.datetime64("2020-01-02"),
                ]
            },
        )
        with pytest.raises(ValueError, match="does not fully cover"):
            rf._check_surface_forcing_source_coverage(tair)

    def test_passes_when_source_covers_requested_range(self):
        rf = self._make_dummy(datetime(2020, 1, 2), datetime(2020, 1, 9))
        tair = xr.DataArray(
            [1.0, 2.0],
            dims=("time",),
            coords={
                "time": [
                    np.datetime64("2020-01-01"),
                    np.datetime64("2020-01-10"),
                ]
            },
        )
        # Should not raise.
        rf._check_surface_forcing_source_coverage(tair)

    def test_passes_within_tolerance_of_boundary(self):
        rf = self._make_dummy(datetime(2020, 1, 1), datetime(2020, 1, 10))
        just_inside_tolerance = AIR_TEMP_COVERAGE_TOLERANCE_DAYS * 24 - 1
        tair = xr.DataArray(
            [1.0, 2.0],
            dims=("time",),
            coords={
                "time": [
                    np.datetime64("2020-01-01")
                    + np.timedelta64(int(just_inside_tolerance), "h"),
                    np.datetime64("2020-01-10"),
                ]
            },
        )
        rf._check_surface_forcing_source_coverage(tair)


class TestNormalizedSurfaceForcingSource:
    """Unit tests for `RiverForcing._normalized_surface_forcing_source`."""

    @staticmethod
    def _make_dummy(surface_forcing_source):
        rf = RiverForcing.__new__(RiverForcing)
        rf.surface_forcing_source = surface_forcing_source
        return rf

    def test_none_passes_through(self):
        rf = self._make_dummy(None)
        assert rf._normalized_surface_forcing_source() is None

    def test_missing_name_raises(self):
        rf = self._make_dummy({"path": "foo.nc"})
        with pytest.raises(ValueError, match="must include a 'name'"):
            rf._normalized_surface_forcing_source()

    def test_wrong_name_raises(self):
        rf = self._make_dummy({"name": "GLORYS"})
        with pytest.raises(ValueError, match="must be 'ERA5'"):
            rf._normalized_surface_forcing_source()

    def test_stray_climatology_key_is_inert(self):
        """`surface_forcing_source` has no climatology option: a caller-supplied
        'climatology' key is neither rejected nor honored -- it passes through
        `_normalized_surface_forcing_source` unchanged, but river temperature
        always samples real ERA5 data regardless (see `_get_river_surface_temp`,
        which hardcodes `climatology=False` and never reads this key).
        """
        rf = self._make_dummy({"name": "ERA5", "climatology": True})
        normalized = rf._normalized_surface_forcing_source()
        assert normalized["name"] == "ERA5"
        assert normalized["climatology"] is True


class TestResolveSurfaceForcingSource:
    """Unit tests for `RiverForcing._resolve_surface_forcing_source`."""

    @staticmethod
    def _make_dummy(surface_forcing_source):
        rf = RiverForcing.__new__(RiverForcing)
        rf.surface_forcing_source = surface_forcing_source
        return rf

    def test_local_path_is_not_arco(self):
        rf = self._make_dummy({"name": "ERA5", "path": "/local/era5_data.nc"})
        cell_lon = np.array([-30.0, 10.0])
        dataset_cls, resolved_path, out_lon, raw_tair_name, is_arco = (
            rf._resolve_surface_forcing_source(cell_lon)
        )
        assert dataset_cls is ERA5Dataset
        assert resolved_path == "/local/era5_data.nc"
        assert raw_tair_name == "t2m"
        assert is_arco is False
        # A local file's longitude convention isn't guessed at -- left as-is.
        np.testing.assert_array_equal(out_lon, cell_lon)

    def test_missing_path_defaults_to_arco_and_converts_longitude(self):
        rf = self._make_dummy({"name": "ERA5"})
        cell_lon = np.array([-30.0, 10.0])
        dataset_cls, resolved_path, out_lon, raw_tair_name, is_arco = (
            rf._resolve_surface_forcing_source(cell_lon)
        )
        assert dataset_cls is ERA5ARCODataset
        assert resolved_path == DEFAULT_ERA5_ARCO_PATH
        assert raw_tair_name == "2m_temperature"
        assert is_arco is True
        # ARCO's native convention is 0-360 -- negative longitudes wrap.
        np.testing.assert_array_equal(out_lon, np.array([330.0, 10.0]))

    def test_gs_path_is_arco_and_converts_longitude(self):
        rf = self._make_dummy(
            {"name": "ERA5", "path": "gs://some-bucket/some-object.zarr"}
        )
        cell_lon = np.array([-30.0, 10.0])
        dataset_cls, resolved_path, out_lon, raw_tair_name, is_arco = (
            rf._resolve_surface_forcing_source(cell_lon)
        )
        assert dataset_cls is ERA5ARCODataset
        assert resolved_path == "gs://some-bucket/some-object.zarr"
        assert raw_tair_name == "2m_temperature"
        assert is_arco is True
        np.testing.assert_array_equal(out_lon, np.array([330.0, 10.0]))

    def test_wrong_name_raises(self):
        rf = self._make_dummy({"name": "GLORYS"})
        with pytest.raises(ValueError, match="must be 'ERA5'"):
            rf._resolve_surface_forcing_source(np.array([0.0]))


class TestRiverForcingTemperatureFromERA5:
    """Integration tests for `RiverForcing(surface_forcing_source=...)`."""

    def test_default_keeps_flat_tracer_default(self, iceland_test_grid):
        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
        )
        temp = rf.ds["river_tracer"].isel(
            ntracers=rf.ds.tracer_name.values.tolist().index("temp")
        )
        expected = BGCMarbl.river_defaults()["temp"]
        np.testing.assert_allclose(temp.values, expected)

    def test_real_time_temperature_differs_from_default_and_is_floored(
        self,
        iceland_test_grid,
        synthetic_glofas_single_station_file,
        synthetic_era5_tair_file,
    ):
        glofas_path, _station_name = synthetic_glofas_single_station_file
        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 1, 10),
            source={"name": "GLOFAS", "path": glofas_path},
            convert_to_climatology="never",
            surface_forcing_source={"name": "ERA5", "path": synthetic_era5_tair_file},
        )
        assert not rf.climatology

        temp = rf.ds["river_tracer"].isel(
            ntracers=rf.ds.tracer_name.values.tolist().index("temp")
        )
        default = BGCMarbl.river_defaults()["temp"]
        assert not np.allclose(temp.values, default)
        assert (temp.values >= 0.0).all()
        # Ramp spans -15 to +5 degC; smoothed/floored result should stay
        # within a physically sane band, not blow up.
        assert (temp.values <= 10.0).all()

    def test_multi_cell_river_uses_averaged_sample_point(
        self,
        iceland_test_grid,
        synthetic_glofas_single_station_file,
        synthetic_era5_tair_file_with_lon_gradient,
    ):
        """The multi-cell river's temperature must come from one sample at
        the *mean* of its cells' coordinates, not e.g. an average of
        per-cell samples or a single cell's own value.

        `MULTI_CELL_COASTAL_INDICES`' real longitudes on `iceland_test_grid`
        are 339.80, 340.70, 341.62 (mean 340.71). Against the lon-gradient
        fixture's 0.5-degree grid (`temp_degC = lon - 320.0`), the nearest
        grid longitude to each of those differs from the nearest grid
        longitude to their mean:

        - cell 1 (339.80) -> nearest grid lon 340.0 -> 20.0 degC
        - cell 2 (340.70) -> nearest grid lon 340.5 -> 20.5 degC
        - cell 3 (341.62) -> nearest grid lon 341.5 -> 21.5 degC
        - naive average of the three per-cell samples -> 20.667 degC
        - mean coordinate (340.71) -> nearest grid lon 340.5 -> 20.5 degC

        Only the last of these matches the code's documented "one sample at
        the averaged coordinate" behavior; the others would still pass a
        weaker "is finite and non-negative" check.
        """
        glofas_path, station_name = synthetic_glofas_single_station_file
        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 1, 10),
            source={"name": "GLOFAS", "path": glofas_path},
            convert_to_climatology="never",
            indices={station_name: list(MULTI_CELL_COASTAL_INDICES)},
            surface_forcing_source={
                "name": "ERA5",
                "path": synthetic_era5_tair_file_with_lon_gradient,
            },
        )
        temp = rf.ds["river_tracer"].isel(
            ntracers=rf.ds.tracer_name.values.tolist().index("temp")
        )
        np.testing.assert_allclose(temp.values, 20.5, atol=1e-3)

    def test_climatological_path_uses_downloaded_era5_file(self, iceland_test_grid):
        fname = download_test_data("ERA5_regional_test_data.nc")
        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            convert_to_climatology="always",
            surface_forcing_source={"name": "ERA5", "path": fname},
        )
        assert rf.climatology
        temp = rf.ds["river_tracer"].isel(
            ntracers=rf.ds.tracer_name.values.tolist().index("temp")
        )
        default = BGCMarbl.river_defaults()["temp"]
        assert not np.allclose(temp.values, default)
        assert (temp.values >= 0.0).all()

    def test_insufficient_coverage_raises(
        self, iceland_test_grid, synthetic_glofas_single_station_file
    ):
        glofas_path, _station_name = synthetic_glofas_single_station_file
        fname = download_test_data("ERA5_regional_test_data.nc")
        with pytest.raises(ValueError, match="does not fully cover"):
            RiverForcing(
                grid=iceland_test_grid,
                start_time=datetime(1998, 1, 1),
                end_time=datetime(1998, 1, 10),
                source={"name": "GLOFAS", "path": glofas_path},
                convert_to_climatology="never",
                surface_forcing_source={"name": "ERA5", "path": fname},
            )

    def test_yaml_roundtrip_with_surface_forcing_source(
        self,
        iceland_test_grid,
        synthetic_glofas_single_station_file,
        synthetic_era5_tair_file,
        tmp_path,
        caplog,
    ):
        glofas_path, _station_name = synthetic_glofas_single_station_file
        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 1, 10),
            source={"name": "GLOFAS", "path": glofas_path},
            convert_to_climatology="never",
            surface_forcing_source={"name": "ERA5", "path": synthetic_era5_tair_file},
        )

        filepath = tmp_path / "test_yaml_river_temp"
        rf.to_yaml(filepath)

        caplog.clear()
        with caplog.at_level(logging.INFO):
            rf_from_file = RiverForcing.from_yaml(filepath)

        assert "Use provided river indices." in caplog.text
        assert rf == rf_from_file
        # `RiverForcing`'s dataclass-generated `==` is a weaker check than it
        # looks: `xr.Dataset.__bool__` returns `bool(self.data_vars)` (just
        # "is it non-empty"), not an element-wise reduction, so `==` above
        # would report equal even if `ds`'s actual contents diverged.
        # `assert_equal` catches that (same pattern as `test_grid.py`'s
        # `xr.testing.assert_equal(grid.ds, grid_from_file.ds)`).
        xr.testing.assert_equal(rf.ds, rf_from_file.ds)
        filepath.unlink()


@pytest.mark.skip("Temporary skip until memory consumption issue is addressed. # TODO")
@pytest.mark.stream
@pytest.mark.use_dask
@pytest.mark.use_gcsfs
def test_river_temperature_from_real_arco_era5(iceland_test_grid):
    """One integration test against the real cloud ARCO ERA5 archive.

    Mirrors `test_default_era5_dataset_loading` in test_surface_forcing.py
    (same markers, same temporary skip pending that memory investigation --
    this path shares `resolve_era5_source`/`ERA5ARCODataset` with
    `SurfaceForcing`, so it's expected to have the same characteristics).
    """
    rf = RiverForcing(
        grid=iceland_test_grid,
        start_time=datetime(1998, 1, 1),
        end_time=datetime(1998, 3, 1),
        convert_to_climatology="always",
        surface_forcing_source={"name": "ERA5"},
    )

    temp = rf.ds["river_tracer"].isel(
        ntracers=rf.ds.tracer_name.values.tolist().index("temp")
    )
    default = BGCMarbl.river_defaults()["temp"]
    assert not np.allclose(temp.values, default)
    assert (temp.values >= 0.0).all()


class TestRiverForcingTotalDischargeMode:
    """RIVR2O BGC's new 'total_discharge' mode (GloFAS-paired, no runtime
    lookup -- concentrations are pre-embedded per station on the discharge
    file and just extracted/merged like any other per-station field).
    """

    @pytest.fixture
    def glofas_rivr2o_test_file(self, tmp_path_factory):
        """Synthetic enriched GloFAS file: two stations share one lat/lon
        (forcing an overlap-merge onto the same ROMS grid cell, matching
        `glofas_test_file`'s geometry, already confirmed by
        `test_overlap_rivers_created` to produce an overlap on this grid),
        a third station is distinct.
        """
        path = tmp_path_factory.mktemp("glofas_rivr2o") / "glofas_rivr2o_test.nc"
        times = np.array(["1998-01-15", "1998-02-15"], dtype="datetime64[ns]")
        lats = np.array([65.12, 65.12, 63.72], dtype=np.float32)
        lons = np.array([-20.43, -20.43, -17.53], dtype=np.float32)
        names = [
            "GloFAS_65.12N_20.43W",
            "GloFAS_65.12N_20.43W_b",
            "GloFAS_63.72N_17.53W",
        ]
        flow = np.tile(np.array([500.0, 200.0, 400.0], dtype=np.float32), (2, 1))
        vol = np.array([500.0, 200.0, 400.0], dtype=np.float32)
        years = np.array([1998])
        rivr2o_concentrations = {
            "DIC": np.array([[10.0, 20.0, 30.0]]),
            "ALK": np.array([[10.0, 20.0, 30.0]]),
            "NO3": np.array([[1.0, 2.0, 3.0]]),
            "PO4": np.array([[0.1, 0.2, 0.3]]),
        }
        write_glofas_file_with_rivr2o(
            path,
            lats,
            lons,
            flow,
            names,
            times,
            years=years,
            rivr2o_concentrations=rivr2o_concentrations,
            vol=vol,
        )
        return path

    def test_auto_selected_for_glofas(self, iceland_test_grid, glofas_rivr2o_test_file):
        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            source={"name": "GLOFAS", "path": glofas_rivr2o_test_file},
            include_bgc=True,
            bgc_source={"name": "RIVR2O"},
        )
        assert rf.bgc_source.discharge_accounting == "total_discharge"

        dic = rf.ds["river_tracer"].isel(
            ntracers=rf.ds.tracer_name.values.tolist().index("DIC")
        )
        default_dic = BGCMarbl.river_defaults()["DIC"]
        assert not np.allclose(dic.values, default_dic)

    def test_round_trip_yaml(
        self, iceland_test_grid, glofas_rivr2o_test_file, tmp_path
    ):
        """The auto-resolved discharge_accounting and a min_discharge_m3s
        override must both survive a YAML round-trip unchanged.
        """
        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            source={"name": "GLOFAS", "path": glofas_rivr2o_test_file},
            include_bgc=True,
            bgc_source={"name": "RIVR2O"},
            min_discharge_m3s=0.5,
        )
        filepath = tmp_path / "test_yaml_total_discharge"
        rf.to_yaml(filepath)
        rf_from_file = RiverForcing.from_yaml(filepath)

        assert rf_from_file.bgc_source.discharge_accounting == "total_discharge"
        assert rf_from_file.min_discharge_m3s == 0.5
        assert rf == rf_from_file
        filepath.unlink()

    def test_merges_overlapping_stations_by_volume(
        self, iceland_test_grid, glofas_rivr2o_test_file
    ):
        """Two stations at the identical location (500 and 200 m3/s, DIC
        10 and 20 mmol/m3) should merge into one synthetic 'overlap_*'
        river with volume-weighted DIC = (500*10 + 200*20) / 700.
        """
        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            source={"name": "GLOFAS", "path": glofas_rivr2o_test_file},
            include_bgc=True,
            bgc_source={"name": "RIVR2O"},
        )
        overlap_names = [
            n for n in rf.ds.river_name.values if str(n).startswith("overlap_")
        ]
        assert len(overlap_names) == 1
        nriver_idx = list(rf.ds.river_name.values).index(overlap_names[0])
        dic_idx = rf.ds.tracer_name.values.tolist().index("DIC")
        dic_val = float(
            rf.ds["river_tracer"]
            .isel(nriver=nriver_idx, ntracers=dic_idx)
            .isel(river_time=0)
        )
        expected = (500.0 * 10.0 + 200.0 * 20.0) / (500.0 + 200.0)
        assert dic_val == pytest.approx(expected, rel=1e-4)

    def test_requires_glofas_when_explicitly_requested(
        self, iceland_test_grid, single_cell_indices
    ):
        with pytest.raises(ValueError, match="GLOFAS"):
            RiverForcing(
                grid=iceland_test_grid,
                start_time=datetime(1998, 1, 1),
                end_time=datetime(1998, 3, 1),
                indices=single_cell_indices,
                include_bgc=True,
                bgc_source={
                    "name": "RIVR2O",
                    "discharge_accounting": "total_discharge",
                },
            )

    def test_plain_glofas_file_raises_not_silently_falls_back(
        self, iceland_test_grid, glofas_test_file
    ):
        """A plain (non-enriched) GloFAS file must raise, not silently fall
        back to CONSTANTS, when total_discharge mode is auto-selected.
        """
        with pytest.raises(ValueError, match="enriched"):
            RiverForcing(
                grid=iceland_test_grid,
                start_time=datetime(1998, 1, 1),
                end_time=datetime(1998, 3, 1),
                source={"name": "GLOFAS", "path": Path(glofas_test_file)},
                include_bgc=True,
                bgc_source={"name": "RIVR2O"},
            )

    def test_zero_discharge_station_is_kept(self, iceland_test_grid, tmp_path_factory):
        """A station below GloFAS's MIN_DISCHARGE_M3S is kept with zero
        discharge; a normally-flowing station is unaffected.
        """
        path = tmp_path_factory.mktemp("glofas_rivr2o_zero") / "glofas_zero.nc"
        times = np.array(["1998-01-15", "1998-02-15"], dtype="datetime64[ns]")
        lats = np.array([65.12, 63.72], dtype=np.float32)
        lons = np.array([-20.43, -17.53], dtype=np.float32)
        names = ["GloFAS_65.12N_20.43W", "GloFAS_63.72N_17.53W"]
        # Station 0 has zero discharge every day; station 1 flows normally.
        flow = np.array([[0.0, 400.0], [0.0, 400.0]], dtype=np.float32)
        vol = np.array([0.0, 400.0], dtype=np.float32)
        years = np.array([1998])
        rivr2o_concentrations = {
            "DIC": np.array([[999.0, 20.0]]),
            "ALK": np.array([[999.0, 20.0]]),
            "NO3": np.array([[99.0, 2.0]]),
            "PO4": np.array([[9.0, 0.2]]),
        }
        write_glofas_file_with_rivr2o(
            path,
            lats,
            lons,
            flow,
            names,
            times,
            years=years,
            rivr2o_concentrations=rivr2o_concentrations,
            vol=vol,
        )

        rf = RiverForcing(
            grid=iceland_test_grid,
            start_time=datetime(1998, 1, 1),
            end_time=datetime(1998, 3, 1),
            source={"name": "GLOFAS", "path": path},
            include_bgc=True,
            bgc_source={"name": "RIVR2O"},
        )

        river_names = [str(n) for n in rf.ds.river_name.values]
        zero_col = river_names.index("GloFAS_65.12N_20.43W")
        assert np.all(rf.ds.river_volume.isel(nriver=zero_col).values == 0.0)

        dic_idx = rf.ds.tracer_name.values.tolist().index("DIC")
        dic_vals = rf.ds["river_tracer"].isel(ntracers=dic_idx).values
        flowing_col = river_names.index("GloFAS_63.72N_17.53W")
        assert np.allclose(dic_vals[:, flowing_col], 20.0)


def test_myroms_convention_luvsrc(iceland_test_grid, multi_cell_indices, tmp_path):
    kwargs = {
        "grid": iceland_test_grid,
        "start_time": datetime(1998, 1, 1),
        "end_time": datetime(1998, 3, 1),
        "indices": multi_cell_indices,
    }
    ds = RiverForcing(**kwargs).ds
    river_forcing = RiverForcing(
        **kwargs, convention="myroms", myroms_point_source="LuvSrc"
    )
    ds_myroms = river_forcing.ds

    # each source is on the face between a river cell and an ocean cell, with positive
    # transport when the ocean cell is on the positive side
    mask = iceland_test_grid.ds.mask_rho.values
    river_index = ds["river_index"].values
    for i, j, direction, transport in zip(
        ds_myroms["river_Xposition"].values.astype(int),
        ds_myroms["river_Eposition"].values.astype(int),
        ds_myroms["river_direction"].values,
        ds_myroms["river_transport"].isel(river_time=0).values,
    ):
        if direction == 0:
            negative_side, positive_side = (j, i - 1), (j, i)
        else:
            negative_side, positive_side = (j - 1, i), (j, i)
        if mask[positive_side] == 1:
            assert mask[negative_side] == 0 and river_index[negative_side] > 0
            assert transport >= 0
        else:
            assert mask[negative_side] == 1 and river_index[positive_side] > 0
            assert transport <= 0

    # the sources of each river carry its discharge through its cells
    river_fraction = ds["river_fraction"].values
    for name, nriver in zip(ds["river_name"].values, ds["nriver"].values):
        is_river = ds_myroms["river_name"] == str(name)
        np.testing.assert_allclose(
            abs(ds_myroms["river_transport"].where(is_river)).sum("river"),
            ds["river_volume"].sel(nriver=nriver)
            * river_fraction[river_index == nriver].sum(),
        )

    np.testing.assert_allclose(ds_myroms["river_Vshape"].sum("s_rho"), 1)
    assert ds_myroms["river_temp"].dims == ("river_time", "s_rho", "river")
    # climatology, cycled from TIME_REF in myroms
    assert ds_myroms["river_time"].attrs["units"] == "days"
    assert ds_myroms["river_time"].attrs["cycle_length"] == 365.25
    assert ds_myroms["river_transport"].attrs["time"] == "river_time"

    # abs_time and month are dropped from the file, which myroms would read as
    # the time (and so miss river_time's cycle_length)
    rivers_path = river_forcing.save(tmp_path / "rivers.nc")[0]
    with xr.open_dataset(rivers_path, decode_times=False) as saved:
        assert "abs_time" not in saved and "month" not in saved
        assert saved["river_time"].attrs["cycle_length"] == 365.25
    assert "abs_time" in ds_myroms.coords and "month" in ds_myroms.coords

    with pytest.raises(NotImplementedError):
        river_forcing.plot()

    filepath = tmp_path / "river_forcing.yaml"
    river_forcing.to_yaml(filepath)
    xr.testing.assert_identical(RiverForcing.from_yaml(filepath).ds, ds_myroms)


def test_myroms_convention_lwsrc(iceland_test_grid, multi_cell_indices):
    kwargs = {
        "grid": iceland_test_grid,
        "start_time": datetime(1998, 1, 1),
        "end_time": datetime(1998, 3, 1),
        "indices": multi_cell_indices,
    }
    river_forcing_ucla = RiverForcing(**kwargs)
    ds = river_forcing_ucla.ds
    river_forcing = RiverForcing(**kwargs, convention="myroms")
    assert river_forcing.myroms_point_source == "LwSrc"
    # recorded in the YAML for myroms only, so UCLA-ROMS YAML is unchanged
    assert to_dict(river_forcing)["RiverForcing"]["myroms_point_source"] == "LwSrc"
    ucla_params = to_dict(river_forcing_ucla)["RiverForcing"]
    assert "convention" not in ucla_params and "myroms_point_source" not in ucla_params
    ds_myroms = river_forcing.ds

    # one source per interior ocean cell next to a river cell
    mask = iceland_test_grid.ds.mask_rho.values
    river_index = ds["river_index"].values
    i = ds_myroms["river_Xposition"].values.astype(int)
    j = ds_myroms["river_Eposition"].values.astype(int)
    assert (ds_myroms["river_direction"] == 2).all()
    assert len(set(zip(i, j))) == len(i)
    assert (mask[j, i] == 1).all()
    assert (i > 0).all() and (i < mask.shape[1] - 1).all()
    assert (j > 0).all() and (j < mask.shape[0] - 1).all()
    next_to_river = (
        (river_index[j, i - 1] > 0)
        | (river_index[j, i + 1] > 0)
        | (river_index[j - 1, i] > 0)
        | (river_index[j + 1, i] > 0)
    )
    assert next_to_river.all()

    # all the discharge enters the ocean, at temperatures within the rivers' range
    transport = ds_myroms["river_transport"]
    assert (transport >= 0).all()
    river_fraction = ds["river_fraction"].values
    discharge = sum(
        ds["river_volume"].sel(nriver=nriver)
        * river_fraction[river_index == nriver].sum()
        for nriver in ds["nriver"].values
    )
    np.testing.assert_allclose(transport.sum("river"), discharge)
    temp = ds["river_tracer"].isel(ntracers=0)
    temp_myroms = ds_myroms["river_temp"].isel(s_rho=0)
    assert (temp_myroms >= temp.min("nriver") - 1e-12).all()
    assert (temp_myroms <= temp.max("nriver") + 1e-12).all()


def test_myroms_convention_lwsrc_combines_sources(iceland_test_grid):
    """Two river cells next to the same ocean cell give one LwSrc source there."""
    indices = {"Svarta": [(12, 10)], "JkulsFjll": [(11, 11)]}
    kwargs = {
        "grid": iceland_test_grid,
        "start_time": datetime(1998, 1, 1),
        "end_time": datetime(1998, 3, 1),
        "indices": indices,
    }
    ds = RiverForcing(**kwargs).ds
    ds_myroms = RiverForcing(**kwargs, convention="myroms").ds

    shared = (ds_myroms["river_Eposition"] == 12) & (ds_myroms["river_Xposition"] == 11)
    assert int(shared.sum()) == 1
    source = ds_myroms.isel(river=int(np.flatnonzero(shared.values)[0]))
    assert set(str(source["river_name"].values).split(", ")) == set(indices)

    # each river cell's discharge flows equally through its faces with ocean cells
    mask = iceland_test_grid.ds.mask_rho.values
    transports, temps = [], []
    for name, [(j, i)] in indices.items():
        faces = mask[j, i - 1] + mask[j, i + 1] + mask[j - 1, i] + mask[j + 1, i]
        river = ds.isel(nriver=int(np.flatnonzero(ds["river_name"] == name)[0]))
        transports.append(river["river_volume"].values / faces)
        temps.append(river["river_tracer"].isel(ntracers=0).values)
    np.testing.assert_allclose(source["river_transport"], sum(transports))
    np.testing.assert_allclose(
        source["river_temp"].isel(s_rho=0),
        sum(q * t for q, t in zip(transports, temps)) / sum(transports),
    )


def test_myroms_convention_domain_edge():
    """Sources for myroms can't be on the outermost rows and columns, so rivers are
    only placed next to ocean cells inside the domain.
    """
    grid = Grid(
        nx=18, ny=18, size_x=1500, size_y=1500, center_lon=-20, center_lat=65, N=3
    )
    kwargs = {
        "grid": grid,
        "start_time": datetime(1998, 1, 1),
        "end_time": datetime(1998, 3, 1),
        # a land cell on the domain edge whose only ocean neighbor is also on the edge
        "indices": {"Thjorsa": [(13, 0)]},
    }
    RiverForcing(**kwargs)
    with pytest.raises(ValueError, match="not located on the coast"):
        RiverForcing(**kwargs, convention="myroms")


def test_myroms_convention_errors(iceland_test_grid):
    kwargs = {
        "grid": iceland_test_grid,
        "start_time": datetime(1998, 1, 1),
        "end_time": datetime(1998, 3, 1),
    }
    with pytest.raises(ValueError, match="must be 'ucla' or 'myroms'"):
        RiverForcing(**kwargs, convention="Myroms")
    with pytest.raises(ValueError, match="does not support BGC tracers"):
        RiverForcing(**kwargs, convention="myroms", include_bgc=True)
    with pytest.raises(ValueError, match="must be 'LwSrc' or 'LuvSrc'"):
        RiverForcing(**kwargs, convention="myroms", myroms_point_source="lwsrc")
    with pytest.raises(ValueError, match="only applies to convention='myroms'"):
        RiverForcing(**kwargs, myroms_point_source="LwSrc")
