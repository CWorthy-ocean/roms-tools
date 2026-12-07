from pathlib import Path
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from roms_tools import Grid, ROMSOutput
from roms_tools.datasets.download import download_test_data
from roms_tools.plot import format_timestamp

try:
    import xesmf  # type: ignore
except ImportError:
    xesmf = None

try:
    from matplotlib.animation import FFMpegWriter

    HAS_FFMPEG = FFMpegWriter.isAvailable()
except ImportError:
    HAS_FFMPEG = False


@pytest.fixture
def roms_output_from_restart_file(use_dask):
    fname_grid = Path(download_test_data("epac25km_grd.nc"))
    grid = Grid(filename=fname_grid)

    # Single file
    return ROMSOutput(
        grid=grid,
        path=Path(download_test_data("eastpac25km_rst.19980106000000.nc")),
        use_dask=use_dask,
    )


@pytest.fixture
def roms_output_from_restart_file_adjusted_for_zeta(use_dask):
    fname_grid = Path(download_test_data("epac25km_grd.nc"))
    grid = Grid(filename=fname_grid)

    # Single file
    return ROMSOutput(
        grid=grid,
        path=Path(download_test_data("eastpac25km_rst.19980106000000.nc")),
        adjust_depth_for_sea_surface_height=True,
        use_dask=use_dask,
    )


@pytest.fixture
def roms_output_from_restart_file_with_straddling_grid(use_dask):
    # Make fake grid that straddles the dateline and that has consistent sizes with test data below
    grid = Grid(
        nx=8, ny=13, center_lon=0, center_lat=60, rot=32, size_x=244, size_y=365
    )

    return ROMSOutput(
        grid=grid,
        path=Path(download_test_data("eastpac25km_rst.19980106000000.nc")),
        use_dask=use_dask,
    )


@pytest.fixture
def roms_output_from_two_restart_files(use_dask):
    fname_grid = Path(download_test_data("epac25km_grd.nc"))
    grid = Grid(filename=fname_grid)

    # List of files
    file1 = Path(download_test_data("eastpac25km_rst.19980106000000.nc"))
    file2 = Path(download_test_data("eastpac25km_rst.19980126000000.nc"))
    return ROMSOutput(grid=grid, path=[file1, file2], use_dask=use_dask)


@pytest.mark.parametrize(
    "roms_output_fixture",
    [
        "roms_output_from_restart_file",
        "roms_output_from_restart_file_adjusted_for_zeta",
        "roms_output_from_restart_file_with_straddling_grid",
    ],
)
def test_plot_on_native_model_grid(roms_output_fixture, request):
    roms_output = request.getfixturevalue(roms_output_fixture)

    for include_boundary in [False, True]:
        for depth_contours in [False, True]:
            # 3D fields
            for var_name in ["temp", "u", "v"]:
                kwargs = {
                    "include_boundary": include_boundary,
                    "depth_contours": depth_contours,
                }

                roms_output.plot(var_name, time=1, s=-1, **kwargs)
                roms_output.plot(var_name, time=1, depth=1000, **kwargs)

                roms_output.plot(var_name, time=1, eta=1, **kwargs)
                roms_output.plot(var_name, time=1, xi=1, **kwargs)

                roms_output.plot(
                    var_name,
                    time=1,
                    eta=1,
                    xi=1,
                    **kwargs,
                )

                roms_output.plot(
                    var_name,
                    time=1,
                    s=-1,
                    eta=1,
                    **kwargs,
                )
                roms_output.plot(
                    var_name,
                    time=1,
                    depth=1000,
                    eta=1,
                    **kwargs,
                )

                roms_output.plot(
                    var_name,
                    time=1,
                    s=-1,
                    xi=1,
                    **kwargs,
                )
                roms_output.plot(
                    var_name,
                    time=1,
                    depth=1000,
                    xi=1,
                    **kwargs,
                )

            # 2D fields
            roms_output.plot("zeta", time=1, **kwargs)
            roms_output.plot("zeta", time=1, eta=1, **kwargs)
            roms_output.plot("zeta", time=1, xi=1, **kwargs)

    # Test that passing a matplotlib.axes.Axes works
    fig, ax = plt.subplots(1, 1)
    roms_output.plot(var_name="temp", time=1, s=-1, ax=ax)
    roms_output.plot(var_name="temp", time=1, depth=1000, ax=ax)
    roms_output.plot(var_name="temp", time=1, eta=1, ax=ax)
    roms_output.plot(var_name="temp", time=1, eta=1, xi=1, ax=ax)
    roms_output.plot(var_name="temp", time=1, s=-1, eta=1, ax=ax)
    roms_output.plot(var_name="temp", time=1, depth=1000, eta=1, ax=ax)
    roms_output.plot(var_name="zeta", time=1, ax=ax)
    roms_output.plot(var_name="zeta", time=1, eta=1, ax=ax)


@pytest.mark.parametrize(
    "roms_output_fixture, lat, lon",
    [
        ("roms_output_from_restart_file", 9, -128),
        ("roms_output_from_restart_file_adjusted_for_zeta", 9, -128),
        ("roms_output_from_restart_file_with_straddling_grid", 60, 0),
    ],
)
@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_plot_on_lat_lon(roms_output_fixture, lat, lon, request):
    roms_output = request.getfixturevalue(roms_output_fixture)

    for include_boundary in [False, True]:
        for depth_contours in [False, True]:
            # 3D fields
            for var_name in ["temp", "u", "v"]:
                kwargs = {
                    "include_boundary": include_boundary,
                    "depth_contours": depth_contours,
                }
                roms_output.plot(
                    var_name,
                    time=1,
                    lat=lat,
                    lon=lon,
                    **kwargs,
                )
                roms_output.plot(
                    var_name,
                    time=1,
                    lat=lat,
                    **kwargs,
                )
                roms_output.plot(
                    var_name,
                    time=1,
                    lat=lat,
                    s=-1,
                    **kwargs,
                )
                roms_output.plot(
                    var_name,
                    time=1,
                    lat=lat,
                    depth=1000,
                    **kwargs,
                )
                roms_output.plot(
                    var_name,
                    time=1,
                    lon=lon,
                    **kwargs,
                )
                roms_output.plot(
                    var_name,
                    time=1,
                    lon=lon,
                    s=-1,
                    **kwargs,
                )
                roms_output.plot(
                    var_name,
                    time=1,
                    lon=lon,
                    depth=1000,
                    **kwargs,
                )

            # 2D fields
            roms_output.plot("zeta", time=1, lat=lat, **kwargs)
            roms_output.plot("zeta", time=1, lon=lon, **kwargs)

    # Test that passing a matplotlib.axes.Axes works
    fig, ax = plt.subplots(1, 1)
    roms_output.plot(var_name="temp", time=1, lat=lat, lon=lon, ax=ax)
    roms_output.plot(var_name="temp", time=1, lat=lat, ax=ax)
    roms_output.plot(var_name="temp", time=1, lat=lat, s=-1, ax=ax)
    roms_output.plot(var_name="temp", time=1, lat=lat, depth=1000, ax=ax)
    roms_output.plot(var_name="zeta", time=1, lat=lat, ax=ax)


def test_plot_errors(roms_output_from_restart_file):
    """Test error conditions for the ROMSOutput.plot() method."""
    # Invalid time index
    with pytest.raises(ValueError, match="Invalid time index"):
        roms_output_from_restart_file.plot("temp", time=10, s=-1)

    with pytest.raises(
        ValueError,
        match="Conflicting input: You cannot specify both 's' and 'depth' at the same time.",
    ):
        roms_output_from_restart_file.plot("temp", time=0, s=-1, depth=10)

    # Ambiguous input: Too many dimensions specified for 3D fields
    with pytest.raises(ValueError, match="Ambiguous input"):
        roms_output_from_restart_file.plot("temp", time=1, s=-1, eta=0, xi=0)

    # Vertical dimension specified for 2D fields
    with pytest.raises(
        ValueError, match="Vertical dimension 's' should be None for 2D fields"
    ):
        roms_output_from_restart_file.plot("zeta", time=1, s=-1)
    with pytest.raises(
        ValueError, match="Vertical dimension 'depth' should be None for 2D fields"
    ):
        roms_output_from_restart_file.plot("zeta", time=1, depth=100)

    # Conflicting input: Both eta and xi specified for 2D fields
    with pytest.raises(
        ValueError,
        match="Conflicting input: For 2D fields, specify only one dimension, either 'eta' or 'xi', not both.",
    ):
        roms_output_from_restart_file.plot("zeta", time=1, eta=0, xi=0)
    # Conflicting input: Both lat and lon specified for 2D fields
    with pytest.raises(
        ValueError,
        match="Conflicting input: For 2D fields, specify only one dimension, either 'lat' or 'lon', not both.",
    ):
        roms_output_from_restart_file.plot("zeta", time=1, lat=0, lon=0)

    # Conflicting input: lat or lon provided with eta or xi
    with pytest.raises(
        ValueError,
        match="Conflicting input: You cannot specify 'lat' or 'lon' simultaneously with 'eta' or 'xi'.",
    ):
        roms_output_from_restart_file.plot("temp", time=1, lat=10, lon=20, eta=5)

    # Invalid eta index out of bounds
    with pytest.raises(ValueError, match="Invalid eta index"):
        roms_output_from_restart_file.plot("temp", time=1, eta=999)

    # Invalid xi index out of bounds
    with pytest.raises(ValueError, match="Invalid eta index"):
        roms_output_from_restart_file.plot("temp", time=1, xi=999)

    # Boundary exclusion error for eta
    with pytest.raises(ValueError, match="Invalid eta index.*boundary.*excluded"):
        roms_output_from_restart_file.plot(
            "temp", time=1, eta=0, include_boundary=False
        )

    # Boundary exclusion error for xi
    with pytest.raises(ValueError, match="Invalid xi index.*boundary.*excluded"):
        roms_output_from_restart_file.plot("temp", time=1, xi=0, include_boundary=False)

    # No dimension specified for 3D field
    with pytest.raises(
        ValueError,
        match="Invalid input: For 3D fields, you must specify at least one of the dimensions",
    ):
        roms_output_from_restart_file.plot("temp", time=1)


def test_format_timestamp(roms_output_from_two_restart_files):
    label = format_timestamp(
        roms_output_from_two_restart_files.ds,
        0,
        model_reference_date=roms_output_from_two_restart_files.model_reference_date,
    )
    assert label.startswith("TIME:")
    assert "1998" in label
    assert len(label) < 30


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg required")
def test_create_movie(roms_output_from_two_restart_files, tmp_path):
    output_file = tmp_path / "simulation.mp4"

    with patch("roms_tools.analysis.roms_output.FuncAnimation") as mock_animation:
        mock_ani = mock_animation.return_value
        roms_output_from_two_restart_files.create_movie(
            "temp",
            time_range=slice(0, 2),
            fps=5,
            output_file=str(output_file),
            s=-1,
            include_boundary=True,
        )
        mock_animation.assert_called_once()
        mock_ani.save.assert_called_once()
        save_args, save_kwargs = mock_ani.save.call_args
        assert save_args[0] == str(output_file)
        assert "writer" in save_kwargs


@patch("roms_tools.analysis.roms_output.FFMpegWriter")
def test_create_movie_errors(mock_writer, roms_output_from_restart_file):
    mock_writer.isAvailable.return_value = True
    with pytest.raises(ValueError, match="not found"):
        roms_output_from_restart_file.create_movie("fake_var", s=-1)

    with pytest.raises(ValueError, match="Invalid time index"):
        roms_output_from_restart_file.create_movie("temp", time_range=[99], s=-1)

    with pytest.raises(ValueError, match="time_range selects no"):
        roms_output_from_restart_file.create_movie("temp", time_range=slice(0, 0), s=-1)

    with pytest.raises(ValueError, match="Movie creation only supports"):
        roms_output_from_restart_file.create_movie("temp", eta=1, s=-1)

    with pytest.raises(ValueError, match="timestamp_xy must be"):
        roms_output_from_restart_file.create_movie(
            "temp", time_range=slice(0, 1), s=-1, timestamp_xy=(0.5,)
        )


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg required")
def test_create_movie_timestamp_xy(roms_output_from_two_restart_files):
    with patch("roms_tools.analysis.roms_output.FuncAnimation"):
        with patch(
            "roms_tools.analysis.roms_output.init_horizontal_movie_plot"
        ) as mock_init:
            mock_ax = MagicMock()
            mock_init.return_value = (MagicMock(), mock_ax, MagicMock(), None)

            roms_output_from_two_restart_files.create_movie(
                "temp",
                time_range=slice(0, 1),
                s=-1,
                include_boundary=True,
                timestamp_xy=None,
            )
            mock_ax.text.assert_not_called()

            mock_ax.reset_mock()
            roms_output_from_two_restart_files.create_movie(
                "temp",
                time_range=slice(0, 1),
                s=-1,
                include_boundary=True,
                timestamp_xy=[0.1, 0.85],
            )
            mock_ax.text.assert_called_once()
            assert mock_ax.text.call_args.args[:2] == (0.1, 0.85)


def test_figure_gets_saved(roms_output_from_restart_file, tmp_path):
    filename = tmp_path / "figure.png"
    roms_output_from_restart_file.plot("temp", time=0, depth=1000, save_path=filename)

    assert filename.exists()
    filename.unlink()


@pytest.mark.parametrize(
    "roms_output_fixture",
    [
        "roms_output_from_restart_file",
        "roms_output_from_restart_file_adjusted_for_zeta",
        "roms_output_from_restart_file_with_straddling_grid",
    ],
)
@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_regrid_all_variables(roms_output_fixture, request):
    roms_output = request.getfixturevalue(roms_output_fixture)
    ds_regridded = roms_output.regrid()
    assert isinstance(ds_regridded, xr.Dataset)
    assert set(ds_regridded.data_vars).issubset(set(roms_output.ds.data_vars))
    assert "lon" in ds_regridded.coords
    assert "lat" in ds_regridded.coords
    assert "depth" in ds_regridded.coords
    assert "time" in ds_regridded.coords


@pytest.mark.parametrize(
    "roms_output_fixture",
    [
        "roms_output_from_restart_file",
        "roms_output_from_restart_file_adjusted_for_zeta",
        "roms_output_from_restart_file_with_straddling_grid",
    ],
)
@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_regrid_specific_variables(roms_output_fixture, request):
    roms_output = request.getfixturevalue(roms_output_fixture)
    var_names = ["temp", "salt"]
    ds_regridded = roms_output.regrid(var_names=var_names)
    assert isinstance(ds_regridded, xr.Dataset)
    assert set(ds_regridded.data_vars) == set(var_names)

    var_names = ["temp", "salt", "u"]
    ds_regridded = roms_output.regrid(var_names=var_names)
    assert isinstance(ds_regridded, xr.Dataset)
    # Expect 'v' to be included automatically with 'u'
    expected_vars = set([*var_names, "v"])
    assert set(ds_regridded.data_vars) == expected_vars

    for name in expected_vars:
        assert "depth" in ds_regridded[name].dims
        assert "s_rho" not in ds_regridded[name].dims

    depths = [10.0, 50.0, 100.0]
    reference = roms_output.regrid(var_names=["u", "v"], depth_levels=depths)

    for component in ["u", "v"]:
        selected = roms_output.regrid(var_names=[component], depth_levels=depths)
        assert set(selected.data_vars) == {"u", "v"}

        for name in ["u", "v"]:
            assert "depth" in selected[name].dims
            assert "s_rho" not in selected[name].dims
            xr.testing.assert_allclose(selected[name], reference[name])

    ds_regridded = roms_output.regrid(var_names=[])
    assert isinstance(ds_regridded, xr.Dataset)
    assert "lat" in ds_regridded.coords
    assert "lon" in ds_regridded.coords
    assert set(ds_regridded.data_vars) == set(roms_output.ds.data_vars)


@pytest.mark.parametrize(
    "roms_output_fixture",
    [
        "roms_output_from_restart_file",
        "roms_output_from_restart_file_adjusted_for_zeta",
        "roms_output_from_restart_file_with_straddling_grid",
    ],
)
@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_regrid_missing_variable_raises_error(roms_output_fixture, request):
    roms_output = request.getfixturevalue(roms_output_fixture)
    with pytest.raises(ValueError, match="Variables not found"):
        roms_output.regrid(var_names=["fake_variable"])


@pytest.mark.parametrize(
    "roms_output_fixture",
    [
        "roms_output_from_restart_file",
        "roms_output_from_restart_file_adjusted_for_zeta",
        "roms_output_from_restart_file_with_straddling_grid",
    ],
)
@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_regrid_with_custom_horizontal_resolution(roms_output_fixture, request):
    roms_output = request.getfixturevalue(roms_output_fixture)
    ds_regridded = roms_output.regrid(horizontal_resolution=0.1)
    assert isinstance(ds_regridded, xr.Dataset)
    assert "lon" in ds_regridded.coords
    assert "lat" in ds_regridded.coords

    assert np.allclose(ds_regridded.lon.diff(dim="lon"), 0.1, atol=1e-4)
    assert np.allclose(ds_regridded.lat.diff(dim="lat"), 0.1, atol=1e-4)


@pytest.mark.parametrize(
    "roms_output_fixture",
    [
        "roms_output_from_restart_file",
        "roms_output_from_restart_file_adjusted_for_zeta",
        "roms_output_from_restart_file_with_straddling_grid",
    ],
)
@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_regrid_with_custom_depth_levels(roms_output_fixture, request):
    roms_output = request.getfixturevalue(roms_output_fixture)
    depth_levels = xr.DataArray(
        np.linspace(0, 500, 51), dims=["depth"], attrs={"units": "m"}
    )
    ds_regridded = roms_output.regrid(depth_levels=depth_levels)
    assert isinstance(ds_regridded, xr.Dataset)
    assert "depth" in ds_regridded.coords
    np.allclose(ds_regridded.depth, depth_levels, atol=0.0)


def _assert_unchanged(regridded: xr.DataArray, source: xr.DataArray) -> None:
    """Dims, dtype, attrs and values (bitwise, NaN-aware) match the source."""
    assert regridded.dims == source.dims
    assert regridded.dtype == source.dtype
    assert regridded.attrs == source.attrs
    np.testing.assert_array_equal(regridded.values, source.values, strict=True)


@pytest.mark.parametrize(
    "var_names",
    [["ocean_time"], ["time_step"], ["ocean_time", "time_step"]],
)
@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_regrid_metadata_only_selection(roms_output_from_restart_file, var_names):
    """Selecting only variables without horizontal dimensions returns them
    unchanged on the same target coordinates as a horizontal selection.
    """
    roms_output = roms_output_from_restart_file
    ds_regridded = roms_output.regrid(var_names=var_names)
    reference = roms_output.regrid(var_names=["zeta"])

    assert set(ds_regridded.data_vars) == set(var_names)
    for name in var_names:
        _assert_unchanged(ds_regridded[name], roms_output.ds[name])
    for coord in ("lat", "lon"):
        xr.testing.assert_identical(ds_regridded[coord], reference[coord])
    assert ds_regridded["time"].attrs == {"long_name": "Time"}


@pytest.mark.parametrize(
    "var_names", [None, [], ["temp", "ocean_time", "zeta", "time_step"]]
)
@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_regrid_preserves_non_horizontal_variables(
    roms_output_from_restart_file, var_names
):
    """Default, empty and mixed selections return non-horizontal variables with
    their original dims, dtype, attrs and values, and leave the regridded
    horizontal variables unaffected by their presence.
    """
    roms_output = roms_output_from_restart_file
    ds_regridded = roms_output.regrid(var_names=var_names)

    for name in ("ocean_time", "time_step"):
        _assert_unchanged(ds_regridded[name], roms_output.ds[name])

    horizontal_only = roms_output.regrid(var_names=["temp", "zeta"])
    for name in ("temp", "zeta"):
        xr.testing.assert_identical(ds_regridded[name], horizontal_only[name])


@pytest.mark.skipif(xesmf is None, reason="xesmf required")
def test_regrid_preserves_scalar_and_auxiliary_dim_variables(
    roms_output_from_restart_file,
):
    """A 0-d variable and a non-horizontal variable with a non-time auxiliary
    dimension are returned unchanged next to regridded fields.
    """
    roms_output = roms_output_from_restart_file
    roms_output.ds["rho0"] = xr.DataArray(
        np.float32(1025.0), attrs={"long_name": "reference density", "units": "kg m-3"}
    )
    roms_output.ds["layer_flags"] = xr.DataArray(
        np.arange(4 * roms_output.ds.sizes["time"], dtype=np.int16).reshape(-1, 4),
        dims=("time", "flag"),
        attrs={"long_name": "auxiliary integer flags"},
    )
    ds_regridded = roms_output.regrid(var_names=["rho0", "layer_flags", "zeta"])

    for name in ("rho0", "layer_flags"):
        _assert_unchanged(ds_regridded[name], roms_output.ds[name])
    assert ds_regridded["zeta"].dims == ("time", "lat", "lon")


@pytest.fixture
def roms_output_with_cdr_vars(roms_output_from_two_restart_files):
    """Adds minimal CDR variables to the ROMSOutput dataset."""
    ds = roms_output_from_two_restart_files.ds.copy()

    # Dimensions
    time = ds.sizes["time"]
    eta_rho = ds.sizes["eta_rho"]
    xi_rho = ds.sizes["xi_rho"]
    s_rho = ds.sizes["s_rho"]

    # Add required variables for CDR metrics
    ds["ALK_source"] = xr.DataArray(
        np.abs(np.random.randn(time, s_rho, eta_rho, xi_rho)),
        dims=("time", "s_rho", "eta_rho", "xi_rho"),
    )
    ds["DIC_source"] = xr.DataArray(
        -np.abs(np.random.randn(time, s_rho, eta_rho, xi_rho)),
        dims=("time", "s_rho", "eta_rho", "xi_rho"),
    )
    ds["FG_CO2"] = xr.DataArray(
        np.random.randn(time, eta_rho, xi_rho), dims=("time", "eta_rho", "xi_rho")
    )
    ds["FG_ALT_CO2"] = xr.DataArray(
        np.random.randn(time, eta_rho, xi_rho), dims=("time", "eta_rho", "xi_rho")
    )
    ds["hDIC"] = xr.DataArray(
        np.random.randn(time, s_rho, eta_rho, xi_rho),
        dims=("time", "s_rho", "eta_rho", "xi_rho"),
    )
    ds["hDIC_ALT_CO2"] = xr.DataArray(
        np.random.randn(time, s_rho, eta_rho, xi_rho),
        dims=("time", "s_rho", "eta_rho", "xi_rho"),
    )

    # Add average begin/end times (simulate seconds)
    ds["avg_begin_time"] = xr.DataArray(np.arange(time) * 3600, dims=("time",))
    ds["avg_end_time"] = xr.DataArray((np.arange(time) + 1) * 3600, dims=("time",))

    roms_output_from_two_restart_files.ds = ds
    return roms_output_from_two_restart_files


def test_cdr_metrics_computes_and_plots(roms_output_with_cdr_vars):
    with patch("matplotlib.pyplot.show"):
        roms_output_with_cdr_vars.cdr_metrics()
        assert hasattr(roms_output_with_cdr_vars, "ds_cdr")

        ds_cdr = roms_output_with_cdr_vars.ds_cdr

        # Check presence of efficiency and uptake variables
        assert "cdr_efficiency_from_flux" in ds_cdr
        assert "cdr_efficiency_from_DIC_difference" in ds_cdr
        assert "cdr_carbon_uptake_from_flux" in ds_cdr
        assert "cdr_carbon_uptake_from_DIC_difference" in ds_cdr

        # Re-plotting with the same role reuses the cached dataset
        roms_output_with_cdr_vars.cdr_metrics(source_role="release")
        assert ds_cdr is roms_output_with_cdr_vars.ds_cdr

        # A different role must not silently reuse the cached dataset
        with pytest.raises(ValueError, match="source_role"):
            roms_output_with_cdr_vars.cdr_metrics(source_role="transfer")

        # A ds_cdr from before roles existed is treated as a release
        del roms_output_with_cdr_vars.ds_cdr.attrs["cdr_source_role"]
        roms_output_with_cdr_vars.cdr_metrics()

    plt.close("all")


@pytest.mark.skipif(xesmf is None, reason="xesmf required")
@pytest.mark.parametrize(
    "var_names",
    [
        ["layer_reference"],
        ["layer_reference", "zeta"],
        ["layer_reference", "temp"],
    ],
)
def test_regrid_preserves_non_horizontal_vertical_variable(
    roms_output_from_restart_file, var_names
):
    output = roms_output_from_restart_file
    output.ds["layer_reference"] = xr.DataArray(
        np.arange(output.ds.sizes["s_rho"], dtype=np.float64),
        dims=("s_rho",),
        attrs={"long_name": "Non-horizontal layer reference"},
    )

    expected = output.ds["layer_reference"].copy(deep=True)

    result = output.regrid(
        var_names=var_names,
        depth_levels=[10.0, 50.0, 100.0],
    )

    actual = result["layer_reference"]
    assert actual.dims == expected.dims
    assert actual.dtype == expected.dtype
    assert actual.attrs == expected.attrs
    np.testing.assert_array_equal(actual.values, expected.values, strict=True)
