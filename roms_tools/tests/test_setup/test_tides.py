import textwrap
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from conftest import calculate_data_hash
from roms_tools import Grid, TidalForcing
from roms_tools.datasets.download import download_test_data
from roms_tools.utils import interpolate_from_rho_to_u, rotate_velocities

try:
    import xesmf  # type: ignore
except ImportError:
    xesmf = None

skip_xesmf = pytest.mark.skipif(
    xesmf is None, reason="xesmf required for ROMS regridding"
)


def _regional_tpxo10v2_files():
    fname_grid = Path(download_test_data("regional_grid_tpxo10v2.nc"))
    fname_h = Path(download_test_data("regional_h_tpxo10v2.nc"))
    fname_u = Path(download_test_data("regional_u_tpxo10v2.nc"))
    return {"grid": fname_grid, "h": fname_h, "u": fname_u}


def _tides_grid():
    return Grid(
        nx=3, ny=3, size_x=1500, size_y=1500, center_lon=235, center_lat=25, rot=-20
    )


@pytest.fixture(scope="session")
def tidal_forcing_9v5a(use_dask):
    grid = Grid(
        nx=3, ny=3, size_x=1500, size_y=1500, center_lon=235, center_lat=25, rot=-20
    )
    fname_grid = Path(download_test_data("regional_grid_tpxo9v5a.nc"))
    fname_h = Path(download_test_data("regional_h_tpxo9v5a.nc"))
    fname_u = Path(download_test_data("regional_u_tpxo9v5a.nc"))
    fname_dict = {"grid": fname_grid, "h": fname_h, "u": fname_u}

    return TidalForcing(
        grid=grid,
        source={"name": "TPXO", "path": fname_dict},
        ntides=1,
        use_dask=use_dask,
    )


@pytest.fixture(scope="session")
def tidal_forcing_10v2a(use_dask):
    grid = Grid(
        nx=3, ny=3, size_x=1500, size_y=1500, center_lon=235, center_lat=25, rot=-20
    )
    fname_grid = Path(download_test_data("regional_grid_tpxo10v2a.nc"))
    fname_h = Path(download_test_data("regional_h_tpxo10v2a.nc"))
    fname_u = Path(download_test_data("regional_u_tpxo10v2a.nc"))
    fname_dict = {"grid": fname_grid, "h": fname_h, "u": fname_u}

    return TidalForcing(
        grid=grid,
        source={"name": "TPXO", "path": fname_dict},
        ntides=1,
        use_dask=use_dask,
    )


@pytest.fixture(scope="session")
def tidal_forcing_from_global_data(use_dask):
    grid = Grid(
        nx=3, ny=3, size_x=1800, size_y=1500, center_lon=235, center_lat=25, rot=-20
    )

    fname_grid = Path(download_test_data("global_grid_tpxo10.v2.nc"))
    fname_h = Path(download_test_data("global_h_tpxo10.v2.nc"))
    fname_u = Path(download_test_data("global_u_tpxo10.v2.nc"))
    fname_dict = {"grid": fname_grid, "h": fname_h, "u": fname_u}

    return TidalForcing(
        grid=grid,
        source={"name": "TPXO", "path": fname_dict},
        ntides=1,
        use_dask=use_dask,
    )


@pytest.fixture(scope="session")
def tidal_forcing_myroms(use_dask):
    return TidalForcing(
        grid=_tides_grid(),
        source={"name": "TPXO", "path": _regional_tpxo10v2_files()},
        ntides=3,
        model_reference_date=datetime(2012, 1, 1, 12),
        convention="myroms",
        # scipy regridding is deterministic, unlike ESMF weight generation
        prefill="2d_lateral_fill",
        regrid_method="scipy",
        use_dask=use_dask,
    )


@pytest.mark.parametrize(
    "tidal_forcing_fixture",
    ["tidal_forcing", "tidal_forcing_9v5a", "tidal_forcing_10v2a"],  # 10v2
)
def test_successful_initialization(tidal_forcing_fixture, request, use_dask):
    tidal_forcing = request.getfixturevalue(tidal_forcing_fixture)

    assert isinstance(tidal_forcing.ds, xr.Dataset)
    assert "omega" in tidal_forcing.ds
    assert "ssh_Re" in tidal_forcing.ds
    assert "ssh_Im" in tidal_forcing.ds
    assert "pot_Re" in tidal_forcing.ds
    assert "pot_Im" in tidal_forcing.ds
    assert "u_Re" in tidal_forcing.ds
    assert "u_Im" in tidal_forcing.ds
    assert "v_Re" in tidal_forcing.ds
    assert "v_Im" in tidal_forcing.ds

    assert tidal_forcing.ntides == 1


@pytest.fixture
def grid_that_is_out_of_bounds_of_regional_tpxo_data():
    grid = Grid(
        nx=3, ny=3, size_x=1800, size_y=1500, center_lon=235, center_lat=25, rot=-20
    )
    return grid


@pytest.fixture
def grid_that_straddles_dateline():
    """Fixture for creating a domain that straddles the dateline."""
    grid = Grid(
        nx=5,
        ny=5,
        size_x=1800,
        size_y=2400,
        center_lon=-10,
        center_lat=30,
        rot=20,
    )

    return grid


@pytest.fixture
def grid_that_straddles_180_degree_meridian():
    """Fixture for creating a domain that straddles 180 degree meridian."""
    grid = Grid(
        nx=5,
        ny=5,
        size_x=1800,
        size_y=2400,
        center_lon=180,
        center_lat=30,
        rot=20,
    )

    return grid


@pytest.mark.parametrize(
    "grid_fixture",
    [
        "grid_that_is_out_of_bounds_of_regional_tpxo_data",
        "grid_that_straddles_dateline",
        "grid_that_straddles_180_degree_meridian",
    ],
)
def test_successful_initialization_with_global_data(grid_fixture, request, use_dask):
    fname_grid = Path(download_test_data("global_grid_tpxo10.v2.nc"))
    fname_h = Path(download_test_data("global_h_tpxo10.v2.nc"))
    fname_u = Path(download_test_data("global_u_tpxo10.v2.nc"))
    fname_dict = {"grid": fname_grid, "h": fname_h, "u": fname_u}

    grid = request.getfixturevalue(grid_fixture)

    tidal_forcing = TidalForcing(
        grid=grid,
        source={"name": "TPXO", "path": fname_dict},
        ntides=1,
        use_dask=use_dask,
    )

    assert isinstance(tidal_forcing.ds, xr.Dataset)
    assert "omega" in tidal_forcing.ds
    assert "ssh_Re" in tidal_forcing.ds
    assert "ssh_Im" in tidal_forcing.ds
    assert "pot_Re" in tidal_forcing.ds
    assert "pot_Im" in tidal_forcing.ds
    assert "u_Re" in tidal_forcing.ds
    assert "u_Im" in tidal_forcing.ds
    assert "v_Re" in tidal_forcing.ds
    assert "v_Im" in tidal_forcing.ds

    assert tidal_forcing.ntides == 1


def test_unsuccessful_initialization_with_regional_data_due_to_nans(
    grid_that_is_out_of_bounds_of_regional_tpxo_data, use_dask
):
    fname_dict = _regional_tpxo10v2_files()

    # Pinned to the legacy (prefill + scipy) path: there, out-of-coverage points
    # become NaN and are caught by the standard NaN validation. On the default
    # extrapolating path the coverage check fires first instead (see
    # test_tides_source_coverage_error).
    with pytest.raises(ValueError, match="NaN values found"):
        TidalForcing(
            grid=grid_that_is_out_of_bounds_of_regional_tpxo_data,
            source={"name": "TPXO", "path": fname_dict},
            ntides=10,
            prefill="2d_lateral_fill",
            regrid_method="scipy",
            use_dask=use_dask,
        )


@pytest.mark.parametrize(
    "grid_fixture",
    ["grid_that_straddles_dateline", "grid_that_straddles_180_degree_meridian"],
)
def test_unsuccessful_initialization_with_regional_data_due_to_no_overlap(
    grid_fixture, request, use_dask
):
    fname_grid = Path(download_test_data("regional_grid_tpxo10v2.nc"))
    fname_h = Path(download_test_data("regional_h_tpxo10v2.nc"))
    fname_u = Path(download_test_data("regional_u_tpxo10v2.nc"))
    fname_dict = {"grid": fname_grid, "h": fname_h, "u": fname_u}

    grid = request.getfixturevalue(grid_fixture)

    with pytest.raises(
        ValueError, match="Selected longitude range does not intersect with dataset"
    ):
        TidalForcing(
            grid=grid,
            source={"name": "TPXO", "path": fname_dict},
            ntides=10,
            use_dask=use_dask,
        )


def test_insufficient_number_of_consituents(grid_that_straddles_dateline, use_dask):
    fname_grid = Path(download_test_data("global_grid_tpxo10.v2.nc"))
    fname_h = Path(download_test_data("global_h_tpxo10.v2.nc"))
    fname_u = Path(download_test_data("global_u_tpxo10.v2.nc"))
    fname_dict = {"grid": fname_grid, "h": fname_h, "u": fname_u}

    with pytest.raises(ValueError, match="The dataset contains tidal"):
        TidalForcing(
            grid=grid_that_straddles_dateline,
            source={"name": "TPXO", "path": fname_dict},
            ntides=10,
            use_dask=use_dask,
        )


def test_tidal_forcing_plot(tidal_forcing):
    """Test plot method."""
    tidal_forcing.plot(var_name="ssh_Re", ntides=0)


def test_tidal_forcing_save(tidal_forcing, tmp_path):
    """Test save method."""
    for file_str in ["test_tides", "test_tides.nc"]:
        # Create a temporary filepath using the tmp_path fixture
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            saved_filenames = tidal_forcing.save(filepath)
            # Check if the .nc file was created
            filepath = Path(filepath).with_suffix(".nc")
            assert saved_filenames == [filepath]
            assert filepath.exists()
            # Clean up the .nc file
            filepath.unlink()


@pytest.mark.parametrize(
    "tidal_forcing_fixture",
    ["tidal_forcing", "tidal_forcing_from_global_data", "tidal_forcing_myroms"],
)
def test_roundtrip_yaml(tidal_forcing_fixture, tmp_path, use_dask, request):
    """Test that creating a TidalForcing object, saving its parameters to yaml file, and
    re-opening yaml file creates the same object.
    """
    tidal_forcing = request.getfixturevalue(tidal_forcing_fixture)

    # Create a temporary filepath using the tmp_path fixture
    file_str = "test_yaml"
    for filepath in [
        tmp_path / file_str,
        str(tmp_path / file_str),
    ]:  # test for Path object and str
        tidal_forcing.to_yaml(filepath)

        tidal_forcing_from_file = TidalForcing.from_yaml(filepath, use_dask=use_dask)

        assert tidal_forcing == tidal_forcing_from_file

        filepath = Path(filepath)
        filepath.unlink()


@pytest.mark.parametrize(
    "tidal_forcing_fixture",
    ["tidal_forcing", "tidal_forcing_from_global_data", "tidal_forcing_myroms"],
)
def test_files_have_same_hash(tidal_forcing_fixture, tmp_path, use_dask, request):
    tidal_forcing = request.getfixturevalue(tidal_forcing_fixture)

    yaml_filepath = tmp_path / "test_yaml.yaml"
    filepath1 = tmp_path / "test1.nc"
    filepath2 = tmp_path / "test2.nc"

    tidal_forcing.to_yaml(yaml_filepath)
    tidal_forcing.save(filepath1)
    tidal_forcing_from_file = TidalForcing.from_yaml(yaml_filepath, use_dask=use_dask)
    tidal_forcing_from_file.save(filepath2)

    # Only compare hash of datasets because metadata is non-deterministic with dask
    hash1 = calculate_data_hash(filepath1)
    hash2 = calculate_data_hash(filepath2)

    assert hash1 == hash2, f"Hashes do not match: {hash1} != {hash2}"

    yaml_filepath.unlink()
    filepath1.unlink()
    filepath2.unlink()


def test_from_yaml_missing_tidal_forcing(tmp_path, use_dask):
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
            ValueError, match="No TidalForcing configuration found in the YAML file."
        ):
            TidalForcing.from_yaml(yaml_filepath, use_dask=use_dask)

        yaml_filepath = Path(yaml_filepath)
        yaml_filepath.unlink()


def test_tides_default_regrid_path(use_dask):
    """The default horizontal regrid path applies no source prefill, selects the engine
    by xESMF availability, produces NaN-free output, and records the resolved settings
    in the dataset metadata.
    """
    tidal_forcing = TidalForcing(
        grid=_tides_grid(),
        source={"name": "TPXO", "path": _regional_tpxo10v2_files()},
        ntides=1,
        use_dask=use_dask,
    )
    assert tidal_forcing.prefill is None
    assert tidal_forcing._regrid.use_xesmf == (xesmf is not None)
    for var in ["ssh_Re", "ssh_Im", "pot_Re", "pot_Im", "u_Re", "u_Im", "v_Re", "v_Im"]:
        assert not np.isnan(tidal_forcing.ds[var].values).any()
    assert tidal_forcing.ds.attrs["prefill"] == "None"
    assert tidal_forcing.ds.attrs["regrid_method"] == (
        "xesmf" if xesmf is not None else "scipy"
    )
    assert tidal_forcing.ds.attrs["extrap_method"] == "inverse_dist"


def test_tides_legacy_path(use_dask):
    """The legacy AMG-fill + scipy regrid path remains available via explicit options."""
    tidal_forcing = TidalForcing(
        grid=_tides_grid(),
        source={"name": "TPXO", "path": _regional_tpxo10v2_files()},
        ntides=1,
        prefill="2d_lateral_fill",
        regrid_method="scipy",
        use_dask=use_dask,
    )
    assert tidal_forcing.prefill == "2d_lateral_fill"
    assert tidal_forcing._regrid.use_xesmf is False
    for var in ["ssh_Re", "ssh_Im", "pot_Re", "pot_Im", "u_Re", "u_Im", "v_Re", "v_Im"]:
        assert not np.isnan(tidal_forcing.ds[var].values).any()
    assert tidal_forcing.ds.attrs["prefill"] == "2d_lateral_fill"
    assert tidal_forcing.ds.attrs["regrid_method"] == "scipy"


@skip_xesmf
def test_tides_default_differs_from_legacy(use_dask):
    """With xESMF available, the default masked-bilinear path differs numerically from
    the legacy AMG-fill + scipy path.
    """
    common = dict(
        source={"name": "TPXO", "path": _regional_tpxo10v2_files()},
        ntides=1,
        use_dask=use_dask,
    )
    tides_default = TidalForcing(grid=_tides_grid(), **common)
    tides_legacy = TidalForcing(
        grid=_tides_grid(), prefill="2d_lateral_fill", regrid_method="scipy", **common
    )
    assert not np.allclose(
        tides_default.ds["ssh_Re"].values,
        tides_legacy.ds["ssh_Re"].values,
        equal_nan=True,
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
def test_tides_prefill_methods_produce_nan_free_output(use_dask, prefill):
    """Every prefill method runnable with released xESMF yields NaN-free tidal
    fields.
    """
    tidal_forcing = TidalForcing(
        grid=_tides_grid(),
        source={"name": "TPXO", "path": _regional_tpxo10v2_files()},
        ntides=1,
        prefill=prefill,
        use_dask=use_dask,
    )
    assert tidal_forcing.prefill == prefill
    for var in ["ssh_Re", "ssh_Im", "pot_Re", "pot_Im", "u_Re", "u_Im", "v_Re", "v_Im"]:
        assert not np.isnan(tidal_forcing.ds[var].values).any()


@skip_xesmf
def test_tides_source_coverage_error(
    grid_that_is_out_of_bounds_of_regional_tpxo_data, use_dask
):
    """On the default extrapolating path, a grid that outruns the source coverage raises
    a clear coverage error rather than silently extrapolating.
    """
    with pytest.raises(ValueError, match="extends beyond"):
        TidalForcing(
            grid=grid_that_is_out_of_bounds_of_regional_tpxo_data,
            source={"name": "TPXO", "path": _regional_tpxo10v2_files()},
            ntides=1,
            use_dask=use_dask,
        )


def _tides_with_a_hole_in_the_second_constituent(
    tmp_path, use_dask, file="h", source_var="hRe", **kwargs
):
    """Tidal forcing from a TPXO source with a block of NaN in the ocean.

    The block is in ``source_var`` of the TPXO ``file`` ("h" or "u"), for the second
    constituent (m2 is the first). The construction-time check only looks at the first
    constituent, so it does not see it.
    """
    files = _regional_tpxo10v2_files()
    source = xr.open_dataset(files[file]).load()
    source[source_var][1, 100:120, 80:100] = (
        np.nan
    )  # around the centre of the test grid
    source.to_netcdf(tmp_path / f"{file}.nc")
    source.close()
    return TidalForcing(
        grid=_tides_grid(),
        source={"name": "TPXO", "path": {**files, file: tmp_path / f"{file}.nc"}},
        ntides=2,
        use_dask=use_dask,
        **kwargs,
    )


# Velocities are rotated after regridding, so a hole in either TPXO component reaches
# both u_Re and v_Re; the error names whichever is filled first.
_TIDAL_HOLES = {
    "ssh_Re": ("h", "hRe", "ssh_Re"),
    "u_Re": ("u", "URe", "(u|v)_Re"),
    "v_Re": ("u", "VRe", "(u|v)_Re"),
}


@pytest.mark.parametrize("var_name", list(_TIDAL_HOLES))
def test_nan_at_a_wet_point_in_tides_raises_instead_of_becoming_zero(
    tmp_path, use_dask, var_name
):
    """A tidal field the source leaves NaN at ocean points is an error, not a 0.

    Tidal forcing used to write such a NaN as 0 without a message. Without dask the
    error is raised while the object is built; with dask, when the variable is computed.
    Elevation is checked against the rho mask, velocities against the u and v masks.
    """
    file, source_var, reported = _TIDAL_HOLES[var_name]
    match = rf"{reported} has \d+ NaN value.* at ocean points"
    if use_dask:
        tidal_forcing = _tides_with_a_hole_in_the_second_constituent(
            tmp_path, use_dask, file, source_var
        )
        with pytest.raises(ValueError, match=match):
            tidal_forcing.ds[var_name].compute()
    else:
        with pytest.raises(ValueError, match=match):
            _tides_with_a_hole_in_the_second_constituent(
                tmp_path, use_dask, file, source_var
            )


def test_tides_save_that_hits_a_wet_point_nan_leaves_no_file(tmp_path):
    """With dask the error comes during ``save()``; the half-written file is removed.

    Otherwise a later run that skips existing files (e.g. C-Star Forge) would take the
    truncated file as finished.
    """
    tidal_forcing = _tides_with_a_hole_in_the_second_constituent(tmp_path, True)
    filepath = tmp_path / "out" / "tides.nc"
    filepath.parent.mkdir()
    # The hole reaches both elevation components; either may be computed first.
    with pytest.raises(ValueError, match=r"ssh_(Re|Im) has \d+ NaN value"):
        tidal_forcing.save(filepath)
    assert list(filepath.parent.iterdir()) == []


def test_tides_bypass_validation_still_fills_a_wet_point_nan_with_zero(
    tmp_path, use_dask
):
    """``bypass_validation=True`` keeps the plain fill, so the hole is written as 0."""
    tidal_forcing = _tides_with_a_hole_in_the_second_constituent(
        tmp_path, use_dask, bypass_validation=True
    )

    ssh_Re = tidal_forcing.ds["ssh_Re"].compute()
    assert not ssh_Re.isnull().any()
    assert (ssh_Re.isel(ntides=1) == 0).any()
    assert (ssh_Re.isel(ntides=0) != 0).all()


def test_tides_regrid_options_roundtrip_yaml(tmp_path, use_dask):
    """The prefill/regrid options survive the to_yaml/from_yaml round-trip."""
    tidal_forcing = TidalForcing(
        grid=_tides_grid(),
        source={"name": "TPXO", "path": _regional_tpxo10v2_files()},
        ntides=1,
        prefill="nearest_neighbor",
        regrid_method="scipy",
        use_dask=use_dask,
    )

    yaml_filepath = tmp_path / "test_yaml.yaml"
    tidal_forcing.to_yaml(yaml_filepath)
    tidal_forcing_from_file = TidalForcing.from_yaml(yaml_filepath, use_dask=use_dask)

    assert tidal_forcing_from_file.prefill == "nearest_neighbor"
    assert tidal_forcing_from_file.regrid_method == "scipy"
    assert tidal_forcing_from_file.prefill_kwargs == tidal_forcing.prefill_kwargs
    assert tidal_forcing_from_file.extrap_method == tidal_forcing.extrap_method
    assert tidal_forcing_from_file.extrap_kwargs == tidal_forcing.extrap_kwargs
    assert tidal_forcing == tidal_forcing_from_file

    yaml_filepath.unlink()


def test_myroms_convention_matches_ucla(tidal_forcing_myroms, use_dask):
    """The myroms amplitudes, phases and current ellipses describe the same tide as the
    UCLA complex harmonics.
    """
    ucla = TidalForcing(
        grid=tidal_forcing_myroms.grid,
        source=tidal_forcing_myroms.source,
        ntides=3,
        model_reference_date=datetime(2012, 1, 1, 12),
        prefill="2d_lateral_fill",
        regrid_method="scipy",
        use_dask=use_dask,
    ).ds
    myroms = tidal_forcing_myroms.ds.rename({"tide_period": "ntides"})
    grid_ds = tidal_forcing_myroms.grid.ds

    assert myroms.zero_phase_date.item() == 20120101.5
    assert myroms.attrs["tidal_constituents"] == "m2, s2, n2"

    # UCLA-ROMS reconstructs Re cos(wt) - Im sin(wt), myroms A cos(wt - phase)
    wt = xr.DataArray(np.linspace(0, 2 * np.pi, 13), dims="time")
    zeta = ucla.ssh_Re * np.cos(wt) - ucla.ssh_Im * np.sin(wt)
    zeta_myroms = myroms.tide_Eamp * np.cos(wt - np.deg2rad(myroms.tide_Ephase))
    np.testing.assert_allclose(
        zeta_myroms.transpose(*zeta.dims).values, zeta.values, atol=1e-5
    )

    # myroms ellipses (set_tides.F) rotated to the grid and staggered to u-points
    cmax, cmin = myroms.tide_Cmax, myroms.tide_Cmin
    angle = np.deg2rad(myroms.tide_Cangle)
    phase = wt - np.deg2rad(myroms.tide_Cphase)
    cos, sin = np.cos(phase), np.sin(phase)
    u_east = cmax * np.cos(angle) * cos - cmin * np.sin(angle) * sin
    v_north = cmax * np.sin(angle) * cos + cmin * np.cos(angle) * sin
    u_grid, _ = rotate_velocities(u_east, v_north, grid_ds.angle)
    u_myroms = interpolate_from_rho_to_u(u_grid)
    u = ucla.u_Re * np.cos(wt) - ucla.u_Im * np.sin(wt)
    wet = grid_ds.mask_u == 1
    np.testing.assert_allclose(
        u_myroms.where(wet).transpose(*u.dims).values, u.where(wet).values, atol=1e-6
    )

    tidal_forcing_myroms.plot("tide_Eamp", ntides=0)


def test_invalid_convention():
    with pytest.raises(ValueError, match="`convention` must be"):
        TidalForcing(
            grid=_tides_grid(),
            source={"name": "TPXO", "path": _regional_tpxo10v2_files()},
            convention="coawst",
        )
