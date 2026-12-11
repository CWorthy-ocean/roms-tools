import json
import os
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from roms_tools import Grid
from roms_tools.datasets.download import download_test_data
from roms_tools.datasets.lat_lon_datasets import ERA5Correction, GLORYSDataset
from roms_tools.datasets.roms_dataset import ROMSDataset
from roms_tools.utils import (
    DEFAULT_NETCDF_FORMAT,
    NetCDFFormat,
    _interpolate_generic,
    _path_list_from_input,
    average_angle,
    generate_focused_coordinate_range,
    get_dask_chunks,
    has_copernicus,
    has_dask,
    has_gcsfs,
    interpolate_cyclic_time,
    interpolate_from_climatology,
    interpolate_from_rho_to_u,
    interpolate_from_rho_to_v,
    interpolate_from_u_to_rho,
    interpolate_from_v_to_rho,
    load_data,
    rotate_velocities,
    save_datasets,
    unchunk_dask,
    wrap_longitudes,
)


@pytest.mark.parametrize(
    "min_val, max_val, center, sc, N",
    [
        (-20.0, 5.5, -3.1, 1.0, 100),
        (100.0, 200.0, 150.0, 30.0, 100),
        (0.0, 2000.0, 150.0, 0.0, 100),
        (0.0, 2000.0, 150.0, 30.0, 100),
    ],
)
def test_coordinate_range_monotonicity(min_val, max_val, center, sc, N):
    centers, faces = generate_focused_coordinate_range(
        min_val=min_val, max_val=max_val, center=center, sc=sc, N=N
    )
    assert np.all(np.diff(faces) > 0), "faces is not strictly increasing"
    assert np.all(np.diff(centers) > 0), "centers is not strictly increasing"


class TestPathListFromInput:
    """A collection of tests for the _path_list_from_input function."""

    # Test cases that don't require I/O
    def test_list_of_strings(self):
        """Test with a list of file paths as strings."""
        files_list = ["path/to/file1.txt", "path/to/file2.txt"]
        result = _path_list_from_input(files_list)
        assert len(result) == 2
        assert result[0] == Path("path/to/file1.txt")
        assert result[1] == Path("path/to/file2.txt")

    def test_list_of_path_objects(self):
        """Test with a list of pathlib.Path objects."""
        files_list = [Path("file_a.txt"), Path("file_b.txt")]
        result = _path_list_from_input(files_list)
        assert len(result) == 2
        assert result[0] == Path("file_a.txt")
        assert result[1] == Path("file_b.txt")

    def test_single_path_object(self):
        """Test with a single pathlib.Path object."""
        file_path = Path("a_single_file.csv")
        result = _path_list_from_input(file_path)
        assert len(result) == 1
        assert result[0] == file_path

    def test_invalid_input_type_raises(self):
        """Test that an invalid input type raises a TypeError."""
        with pytest.raises(TypeError, match="'files' should be str, Path, or List"):
            _path_list_from_input(123)

    # Test cases that require I/O and `tmp_path`
    def test_single_file_as_str(self, tmp_path):
        """Test with a single file given as a string, requiring a file to exist."""
        p = tmp_path / "test_file.txt"
        p.touch()
        result = _path_list_from_input(str(p))
        assert len(result) == 1
        assert result[0] == p

    def test_wildcard_pattern(self, tmp_path, monkeypatch):
        """Test with a wildcard pattern, requiring files to exist, using monkeypatch."""
        # Setup
        d = tmp_path / "data"
        d.mkdir()
        (d / "file1.csv").touch()
        (d / "file2.csv").touch()
        (d / "other_file.txt").touch()

        # Action: Temporarily change the current working directory
        monkeypatch.chdir(tmp_path)

        result = _path_list_from_input("data/*.csv")

        # Assertion
        assert len(result) == 2
        assert result[0].name == "file1.csv"
        assert result[1].name == "file2.csv"

    def test_non_matching_pattern_raises(self, tmp_path):
        """Test that a non-matching pattern raises a FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="No files matched"):
            _path_list_from_input(str(tmp_path / "non_existent_file_*.txt"))


def test_has_dask() -> None:
    """Verify that dask existence is correctly reported when found."""
    with mock.patch("roms_tools.utils.find_spec", return_value=mock.MagicMock):
        assert has_dask()


def test_has_dask_error_when_missing() -> None:
    """Verify that dask existence is correctly reported when not found."""
    with mock.patch("roms_tools.utils.find_spec", return_value=None):
        assert not has_dask()


def test_has_gcfs() -> None:
    """Verify that GCFS existence is correctly reported when found."""
    with mock.patch("roms_tools.utils.find_spec", return_value=mock.MagicMock):
        assert has_gcsfs()


def test_has_gcfs_error_when_missing() -> None:
    """Verify that GCFS existence is correctly reported when not found."""
    with mock.patch("roms_tools.utils.find_spec", return_value=None):
        assert not has_gcsfs()


def test_has_copernicus() -> None:
    """Verify that copernicus existence is correctly reported when found."""
    with mock.patch("roms_tools.utils.find_spec", return_value=mock.MagicMock):
        assert has_copernicus()


def test_has_copernicus_error_when_missing() -> None:
    """Verify that copernicus existence is correctly reported when not found."""
    with mock.patch("roms_tools.utils.find_spec", return_value=None):
        assert not has_copernicus()


def test_load_data_dask_not_found() -> None:
    """Verify that load data raises an exception when dask is requested and missing."""
    with (
        mock.patch("roms_tools.utils.has_dask", return_value=False),
        pytest.raises(RuntimeError),
    ):
        load_data("foo.zarr", {"a": "a"}, use_dask=True)


def test_load_data_open_zarr_without_dask() -> None:
    """Verify that load data raises an exception when zarr is requested without dask."""
    with (
        mock.patch("roms_tools.utils.has_dask", return_value=False),
        pytest.raises(ValueError),
    ):
        # read_zarr should require use_dask to be True
        load_data("foo.zarr", {"a": ""}, use_dask=False, read_zarr=True)


@pytest.mark.parametrize(
    ("dataset_name", "expected_dim"),
    [
        ("surface_forcing", "time"),
        ("bgc_surface_forcing", "time"),
        ("tidal_forcing", "eta_rho"),
        ("coarse_surface_forcing", "eta_rho"),
    ],
)
def test_load_data_open_dataset(
    dataset_name: str,
    expected_dim: str,
    get_test_data_path: Callable[[str], Path],
) -> None:
    """Verify that a zarr file is correctly loaded when not using Dask.

    This must use xr.open_dataset
    """
    ds_path = get_test_data_path(dataset_name)

    with mock.patch(
        "roms_tools.utils.xr.open_dataset",
        wraps=xr.open_dataset,
    ) as fn_od:
        ds = load_data(
            ds_path,
            {"latitude": "latitude"},
            use_dask=False,
        )
        assert fn_od.called

    assert expected_dim in ds.dims


def _from_array_source_chain(dask_array) -> list:
    """The objects ``dask.from_array`` wrapped, outermost first, for each source key."""
    import dask

    chain = []
    for key, task in dict(dask_array.dask).items():
        if isinstance(key, tuple) or callable(task):
            continue
        obj = getattr(task, "value", task)
        while obj is not None:
            chain.append(obj)
            if dask.is_dask_collection(obj):
                break
            obj = getattr(obj, "array", None)
    return chain


@pytest.fixture(params=["json", "parquet"])
def kerchunk_reference(tmp_path: Path, request) -> tuple[Path, xr.Dataset]:
    """A kerchunk reference to a small netCDF file, plus the source dataset.

    Parametrised over the two reference formats: a ``.json`` file and a ``.parquet``
    *directory* (what Forge writes by default). The directory form matters because
    ``_is_zarr_store`` takes any directory for a zarr store.
    """
    kerchunk = pytest.importorskip("kerchunk")  # in the dev extras; CI runs these
    from kerchunk.hdf import SingleHdf5ToZarr

    rng = np.random.default_rng(0)
    src = xr.Dataset(
        {"temp": (("time", "lat", "lon"), rng.random((4, 5, 6), dtype="float32"))},
        coords={
            "time": np.arange(4, dtype="int64"),
            "lat": np.linspace(-2, 2, 5, dtype="float32"),
            "lon": np.linspace(0, 5, 6, dtype="float32"),
        },
    )
    nc = tmp_path / "src.nc"
    src.to_netcdf(nc, engine="h5netcdf")
    refs = SingleHdf5ToZarr(str(nc), inline_threshold=0).translate()
    if request.param == "json":
        ref = tmp_path / "src.json"
        ref.write_text(json.dumps(refs))
    else:
        pytest.importorskip("fastparquet")
        from kerchunk.df import refs_to_dataframe

        ref = tmp_path / "src.parquet"
        refs_to_dataframe(refs, str(ref))
    del kerchunk
    return ref, src


def test_kerchunk_parquet_reference_wins_over_the_zarr_directory_guess(
    kerchunk_reference: tuple[Path, xr.Dataset],
) -> None:
    """A ``.parquet`` reference is a directory, so ``_is_zarr_store`` says "zarr" --
    and opening it with the zarr engine raises ``GroupNotFoundError``. The eager path
    must let the kerchunk engine take precedence (``{"engine": engine} |
    _kerchunk_open_kwargs(file)``); this pins that order.
    """
    from roms_tools.utils import _is_kerchunk_reference, _is_zarr_store

    ref, src = kerchunk_reference
    if ref.suffix != ".parquet":
        pytest.skip("the precedence only matters for the directory form")
    assert _is_zarr_store(ref) and _is_kerchunk_reference(ref)
    ds = load_data(
        ref, {"time": "time", "latitude": "lat", "longitude": "lon"}, use_dask=False
    )
    xr.testing.assert_allclose(ds["temp"], src["temp"])


def test_load_data_kerchunk_reference_uses_a_single_dask_layer(
    kerchunk_reference: tuple[Path, xr.Dataset],
) -> None:
    """A kerchunk reference must not come back as dask-inside-dask.

    The kerchunk backend's ``open_zarr`` defaults to ``chunks="auto"``, and xarray
    wraps whatever the backend returns before applying the outer ``chunks=`` -- so
    without ``_kerchunk_open_kwargs`` every outer chunk hides a nested ``compute()``
    of an inner dask array. Walk the objects ``from_array`` wrapped and require that
    none of them is a dask collection.
    """
    ref, src = kerchunk_reference
    ds = load_data(
        ref, {"time": "time", "latitude": "lat", "longitude": "lon"}, use_dask=True
    )
    data = ds["temp"].data
    assert hasattr(data, "dask"), "expected a dask-backed variable with use_dask=True"

    chain = _from_array_source_chain(data)
    assert chain, "no from_array source found in the graph"
    nested = [type(o).__name__ for o in chain if hasattr(o, "dask")]
    assert not nested, f"kerchunk reference is wrapped dask-inside-dask via {nested}"

    xr.testing.assert_allclose(ds["temp"].load(), src["temp"])


def test_load_data_kerchunk_reference_ignores_lateral_chunks(
    kerchunk_reference: tuple[Path, xr.Dataset],
) -> None:
    """Lateral dask tiles over a reference would re-read every source chunk per
    tile; the loader keeps time chunking and inherits the source's lateral extent.
    """
    ref, src = kerchunk_reference
    ds = load_data(
        ref,
        {"time": "time", "latitude": "lat", "longitude": "lon"},
        use_dask=True,
        chunks={"time": 1, "lat": 2, "lon": 2},
    )
    chunks = ds["temp"].chunksizes
    assert chunks["time"] == (1, 1, 1, 1)  # time chunking honoured
    assert chunks["lat"] == (src.sizes["lat"],)  # lateral tiles dropped
    assert chunks["lon"] == (src.sizes["lon"],)
    xr.testing.assert_allclose(ds["temp"].load(), src["temp"])


def test_load_data_kerchunk_reference_eager_is_not_dask(
    kerchunk_reference: tuple[Path, xr.Dataset],
) -> None:
    """With ``use_dask=False`` the backend must not smuggle dask arrays in either."""
    ref, src = kerchunk_reference
    ds = load_data(
        ref, {"time": "time", "latitude": "lat", "longitude": "lon"}, use_dask=False
    )
    assert not hasattr(ds["temp"].data, "dask")
    xr.testing.assert_allclose(ds["temp"], src["temp"])


@pytest.fixture(scope="module")
def padded_parquet_reference(tmp_path_factory) -> Path:
    """A parquet reference to three files whose partitions carry padding rows.

    ``kerchunk_reference`` has one chunk per variable, so its partitions are full.
    Here every record is padded to 10 rows, which is what exposes fsspec's
    ``remote_protocol`` guess (see `_reference_protocol`). ``inline_threshold=0``
    makes ``temp``'s chunks ``[path, offset, size]`` references, but ``time``, the
    joined coordinate, is still stored raw: a raw first row, then 9 padding rows.
    That makes ``time`` the only record that can trigger the bug, since the guess
    fails exactly when ``LazyReferenceMapper.listdir()`` yields ``time`` first
    (the other records' first rows are real paths, so they never fail). The order
    follows ``PYTHONHASHSEED``; the test checks that precondition for each seed.
    Source file ``i`` holds the value ``i`` at times ``2i`` and ``2i + 1``.
    """
    pytest.importorskip("kerchunk")
    pytest.importorskip("fastparquet")
    from fsspec.implementations.reference import LazyReferenceMapper
    from kerchunk.combine import MultiZarrToZarr
    from kerchunk.hdf import SingleHdf5ToZarr

    root = tmp_path_factory.mktemp("padded_parquet")
    refs = []
    for i in range(3):
        src = xr.Dataset(
            {"temp": (("time", "lat", "lon"), np.full((2, 5, 6), i, dtype="float32"))},
            coords={
                "time": np.arange(2 * i, 2 * i + 2, dtype="int64"),
                "lat": np.linspace(-2, 2, 5, dtype="float32"),
                "lon": np.linspace(0, 5, 6, dtype="float32"),
            },
        )
        nc = root / f"src{i}.nc"
        src.to_netcdf(nc, engine="h5netcdf")
        refs.append(SingleHdf5ToZarr(str(nc), inline_threshold=0).translate())
    combined = MultiZarrToZarr(
        refs, concat_dims=["time"], identical_dims=["lat", "lon"], inline_threshold=0
    ).translate()

    # Metadata first: LazyReferenceMapper only sees a variable's .zarray once flushed.
    ref = root / "src.parquet"
    out = LazyReferenceMapper.create(str(ref), record_size=10)
    for key, value in combined["refs"].items():
        if ".z" in key or "/" not in key:
            out[key] = value
    out.flush()
    for key, value in combined["refs"].items():
        if ".z" not in key and "/" in key:
            out[key] = value
    out.flush()
    return ref


@pytest.mark.parametrize("seed", ["0", "16", "18"])
def test_load_data_parquet_reference_opens_under_any_hash_seed(
    padded_parquet_reference: Path, seed: str
) -> None:
    """Without a ``remote_protocol``, fsspec guesses one by scanning the references;
    for some hash seeds that scan meets a padding row first and raises ``TypeError``.
    Run in a subprocess so the seed can be set.
    """
    import roms_tools

    code = textwrap.dedent(
        f"""
        from fsspec.implementations.reference import LazyReferenceMapper
        from roms_tools.utils import load_data

        # Precondition: the reference must still be able to trigger the bug, or this
        # test passes while testing nothing. fsspec's remote_protocol guess walks the
        # fields in listdir() order, so ``time`` (stored raw, then padding rows) has
        # to come first.
        mapper = LazyReferenceMapper({str(padded_parquet_reference)!r})
        fields = list(mapper.listdir())
        assert fields[0] == "time", (
            "PYTHONHASHSEED={seed}: listdir() no longer yields 'time' first: "
            f"{{fields}}; choose seeds that do"
        )
        assert isinstance(mapper["time/0"], bytes), (
            "kerchunk no longer stores 'time' raw: " + repr(mapper["time/0"])
        )
        assert isinstance(mapper["temp/0.0.0"], list), "temp should be path references"

        dims = {{"time": "time", "latitude": "lat", "longitude": "lon"}}
        for use_dask in (True, False):
            ds = load_data({str(padded_parquet_reference)!r}, dims, use_dask=use_dask)
            assert ds["temp"].sizes["time"] == 6
            for i in range(3):
                values = ds["temp"].isel(time=slice(2 * i, 2 * i + 2)).values
                assert (values == i).all(), (use_dask, i, values)
        """
    )
    env = {
        **os.environ,
        "PYTHONHASHSEED": seed,
        "PYTHONPATH": os.pathsep.join(
            [
                str(Path(roms_tools.__file__).parents[1]),
                os.environ.get("PYTHONPATH", ""),
            ]
        ),
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


def test_reference_protocol(
    kerchunk_reference: tuple[Path, xr.Dataset], tmp_path: Path
) -> None:
    """A parquet reference gives the protocol of the files it points at, and the
    kerchunk open passes it on; a JSON reference is left to fsspec, unread.
    """
    from roms_tools.utils import _kerchunk_open_kwargs, _reference_protocol

    ref, _ = kerchunk_reference
    backend_kwargs = _kerchunk_open_kwargs(ref)["backend_kwargs"]
    if ref.suffix == ".parquet":
        assert _reference_protocol(ref) == "file"
        assert backend_kwargs["storage_options"] == {"remote_protocol": "file"}
    else:
        with mock.patch("fsspec.open") as fsspec_open:
            assert _reference_protocol(ref) is None
        fsspec_open.assert_not_called()
        assert "storage_options" not in backend_kwargs
    assert _reference_protocol(tmp_path / "missing.parquet") is None


def test_reference_protocol_logs_unreadable_reference(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An unreadable reference falls back to fsspec's guess, and says why at debug level."""
    from roms_tools.utils import _reference_protocol

    ref = tmp_path / "broken.parquet"
    ref.mkdir()
    (ref / ".zmetadata").write_text("not json")
    with caplog.at_level("DEBUG"):
        assert _reference_protocol(ref) is None
    assert any(str(ref) in r.getMessage() and r.exc_info for r in caplog.records)


def test_reference_protocol_rereads_rewritten_reference(
    kerchunk_reference: tuple[Path, xr.Dataset], tmp_path: Path
) -> None:
    """The memo is keyed on ``.zmetadata``, which changes whenever the reference is
    rewritten; the directory's own mtime does not change when files inside it are.
    """
    from roms_tools.utils import _reference_protocol

    ref, _ = kerchunk_reference
    if ref.suffix != ".parquet":
        pytest.skip("only parquet references are read")
    copy = tmp_path / "copy.parquet"
    shutil.copytree(ref, copy)
    assert _reference_protocol(copy) == "file"

    with mock.patch("roms_tools.utils.pd.read_parquet", wraps=pd.read_parquet) as rp:
        assert _reference_protocol(copy) == "file"
        assert rp.call_count == 0  # memoised
        with (copy / ".zmetadata").open("a") as fh:
            fh.write("\n")
        assert _reference_protocol(copy) == "file"
        assert rp.call_count == 1  # read again after the rewrite


def test_load_data_rejects_kerchunk_references_on_different_filesystems(
    tmp_path: Path,
) -> None:
    """``open_mfdataset`` passes one ``remote_protocol`` to every reference, so
    references that point at different filesystems cannot be loaded together.
    """
    local, remote = tmp_path / "local.parquet", tmp_path / "remote.parquet"
    protocols = {str(local): "file", str(remote): "s3"}
    with (
        mock.patch(
            "roms_tools.utils._reference_protocol",
            side_effect=lambda p: protocols.get(str(p)),
        ),
        pytest.raises(ValueError, match="one filesystem"),
    ):
        load_data([local, remote], {"time": "time"}, use_dask=True)


def test_kerchunk_parquet_reference_without_suffix(
    kerchunk_reference: tuple[Path, xr.Dataset], tmp_path: Path
) -> None:
    """A parquet reference directory is recognised by its contents, not its name."""
    from roms_tools.utils import _is_kerchunk_reference

    ref, src = kerchunk_reference
    if ref.suffix != ".parquet":
        pytest.skip("only the directory form can be renamed this way")
    renamed = tmp_path / "refs_without_suffix"
    shutil.copytree(ref, renamed)
    plain = tmp_path / "plain_dir"
    plain.mkdir()

    assert _is_kerchunk_reference(renamed)
    assert not _is_kerchunk_reference(plain)
    ds = load_data(
        renamed, {"time": "time", "latitude": "lat", "longitude": "lon"}, use_dask=False
    )
    xr.testing.assert_allclose(ds["temp"], src["temp"])


def test_load_data_rejects_kerchunk_references_mixed_with_files(
    kerchunk_reference: tuple[Path, xr.Dataset], tmp_path: Path
) -> None:
    """References and other files cannot be loaded together: ``open_mfdataset`` takes
    one engine for all of them.
    """
    ref, src = kerchunk_reference
    nc = tmp_path / "other.nc"
    src.to_netcdf(nc, engine="h5netcdf")
    with pytest.raises(ValueError, match="kerchunk references"):
        load_data([ref, nc], {"time": "time"}, use_dask=False)


# test get_dask_chunks


def test_latlon_default_chunks():
    dim_names = {"latitude": "lat", "longitude": "lon"}
    expected = {"lat": -1, "lon": -1}
    result = get_dask_chunks(dim_names)
    assert result == expected


def test_latlon_with_depth_and_time():
    dim_names = {"latitude": "lat", "longitude": "lon", "depth": "z", "time": "t"}
    expected = {"lat": -1, "lon": -1, "z": -1, "t": 1}
    result = get_dask_chunks(dim_names)
    assert result == expected


def test_latlon_with_time_chunking_false():
    dim_names = {"latitude": "lat", "longitude": "lon", "time": "t"}
    expected = {"lat": -1, "lon": -1}
    result = get_dask_chunks(dim_names, time_chunking=False)
    assert result == expected


def test_roms_default_chunks():
    dim_names = {}
    expected_keys = {"eta_rho", "eta_v", "xi_rho", "xi_u", "s_rho"}
    result = get_dask_chunks(dim_names)
    assert set(result.keys()) == expected_keys
    assert all(v == -1 for v in result.values())


def test_roms_with_depth_and_time():
    dim_names = {"depth": "s_rho", "time": "ocean_time"}
    result = get_dask_chunks(dim_names)
    # ROMS default keys + depth + time
    expected_keys = {"eta_rho", "eta_v", "xi_rho", "xi_u", "s_rho", "ocean_time"}
    assert set(result.keys()) == expected_keys
    assert result["ocean_time"] == 1
    assert result["s_rho"] == -1


def test_roms_with_ntides():
    dim_names = {"ntides": "nt"}
    result = get_dask_chunks(dim_names)
    assert result["nt"] == 1


def test_time_chunking_false_roms():
    dim_names = {"time": "ocean_time"}
    result = get_dask_chunks(dim_names, time_chunking=False)
    assert "ocean_time" not in result


# test interpolate_from_climatology


@pytest.fixture
def climatology_data():
    """Create a simple annual cycle dataset with 12 time points."""
    time_coord = np.arange(1, 13)  # months as day_of_year approximation
    da = xr.DataArray(np.arange(12), dims=("time",), coords={"time": time_coord})
    ds = xr.Dataset({"var1": da, "var2": da * 2})
    return da, ds, "time", "time"


def test_interpolate_dataarray_single_time(climatology_data):
    da, _, time_dim, time_coord = climatology_data
    target_time = pd.Timestamp("2000-03-15")  # day_of_year ~ 75
    interpolated = interpolate_from_climatology(da, time_dim, time_coord, target_time)
    assert isinstance(interpolated, xr.DataArray)
    assert interpolated.sizes[time_dim] == 1


def test_interpolate_dataset_multiple_times(climatology_data):
    _, ds, time_dim, time_coord = climatology_data
    target_times = pd.date_range("2000-01-01", periods=3, freq="ME")
    interpolated = interpolate_from_climatology(ds, time_dim, time_coord, target_times)
    assert isinstance(interpolated, xr.Dataset)
    assert all(interpolated[var].sizes[time_dim] == 3 for var in interpolated.data_vars)


def test_interpolate_dataarray_time_dim_not_equal_time_coord():
    time_values = np.arange(1, 13)
    da = xr.DataArray(
        np.arange(12),
        dims=("time_dim",),
        coords={"time_coord": ("time_dim", time_values)},
    )
    target_time = pd.Timestamp("2000-06-15")
    interpolated = interpolate_from_climatology(
        da, time_dim="time_dim", time_coord="time_coord", time=target_time
    )
    assert interpolated.sizes["time_dim"] == 1
    assert np.issubdtype(interpolated.dtype, np.number)


def test_interpolate_cyclic_time_basic():
    time_values = np.arange(1, 13)
    da = xr.DataArray(np.arange(12), dims=("time",), coords={"time": time_values})
    target_days = [0.5, 6.5, 12.5]  # fractional days, include cyclic behavior
    interpolated = interpolate_cyclic_time(
        da, time_dim="time", time_coord="time", day_of_year=target_days
    )
    assert isinstance(interpolated, xr.DataArray)
    assert interpolated.sizes["time"] == len(target_days)


def test_interpolate_from_climatology_invalid_input():
    with pytest.raises(TypeError):
        interpolate_from_climatology(
            "not a dataset", "time", "time", pd.Timestamp("2000-01-01")
        )


def test_interpolate_from_real_climatology(use_dask):
    fname = download_test_data("ERA5_regional_test_data.nc")
    era5_times = xr.open_dataset(fname).time

    climatology = ERA5Correction(use_dask=use_dask)
    field = climatology.ds["ssr_corr"]
    field["time"] = field["time"].dt.days

    interpolated_field = interpolate_from_climatology(field, "time", "time", era5_times)
    assert len(interpolated_field.time) == len(era5_times)


def test_wrap_longitudes_staggered():
    # Dimensions
    eta_rho, xi_rho, xi_u = 3, 4, 5
    eta_v = 2

    # Create 2D coordinates
    lon_rho = xr.DataArray(
        np.linspace(0, 360, eta_rho * xi_rho).reshape(eta_rho, xi_rho),
        dims=("eta_rho", "xi_rho"),
        attrs={"units": "degrees_east"},
    )
    lon_u = xr.DataArray(
        np.linspace(-190, 190, eta_rho * xi_u).reshape(eta_rho, xi_u),
        dims=("eta_rho", "xi_u"),
        attrs={"units": "degrees_east"},
    )
    lon_v = xr.DataArray(
        np.linspace(-180, 180, eta_v * xi_rho).reshape(eta_v, xi_rho),
        dims=("eta_v", "xi_rho"),
        attrs={"units": "degrees_east"},
    )

    # Dummy variables
    ds = xr.Dataset(
        {
            "dummy_rho": (("eta_rho", "xi_rho"), np.zeros((eta_rho, xi_rho))),
            "dummy_u": (("eta_rho", "xi_u"), np.zeros((eta_rho, xi_u))),
            "dummy_v": (("eta_v", "xi_rho"), np.zeros((eta_v, xi_rho))),
        },
        coords={"lon_rho": lon_rho, "lon_u": lon_u, "lon_v": lon_v},
    )

    # Wrap to [-180, 180]
    ds_wrapped = wrap_longitudes(ds, straddle=True)

    # Check values: all >180 should be shifted
    assert ds_wrapped.lon_rho.max().values <= 180
    assert ds_wrapped.lon_u.max().values <= 180
    assert ds_wrapped.lon_v.max().values <= 180

    # Wrap to [0, 360]
    ds_wrapped2 = wrap_longitudes(ds, straddle=False)
    assert ds_wrapped2.lon_rho.min().values >= 0
    assert ds_wrapped2.lon_u.min().values >= 0
    assert ds_wrapped2.lon_v.min().values >= 0

    # Check attributes preserved
    for name in ["lon_rho", "lon_u", "lon_v"]:
        assert ds.coords[name].attrs == ds_wrapped.coords[name].attrs


# test _interpolate_generic and its wrappers

# -------------------------
# Fixtures
# -------------------------


@pytest.fixture
def sample_rho_field() -> xr.DataArray:
    """Create a simple rho-point field for testing."""
    data = np.arange(12, dtype=float).reshape(3, 4)
    eta = np.arange(3)
    xi = np.arange(4)

    return xr.DataArray(
        data,
        dims=("eta_rho", "xi_rho"),
        coords={
            "lat_rho": (("eta_rho", "xi_rho"), eta[:, None] * np.ones((1, 4))),
            "lon_rho": (("eta_rho", "xi_rho"), np.ones((3, 1)) * xi[None, :]),
        },
    )


@pytest.fixture
def sample_u_field() -> xr.DataArray:
    """Create a simple u-point field for testing."""
    data = np.arange(9, dtype=float).reshape(3, 3)
    eta = np.arange(3)
    xi = np.arange(3)

    return xr.DataArray(
        data,
        dims=("eta_rho", "xi_u"),
        coords={
            "lat_u": (("eta_rho", "xi_u"), eta[:, None] * np.ones((1, 3))),
            "lon_u": (("eta_rho", "xi_u"), np.ones((3, 1)) * xi[None, :]),
        },
    )


@pytest.fixture
def sample_v_field() -> xr.DataArray:
    """Create a simple v-point field for testing."""
    data = np.arange(8, dtype=float).reshape(2, 4)
    eta = np.arange(2)
    xi = np.arange(4)

    return xr.DataArray(
        data,
        dims=("eta_v", "xi_rho"),
        coords={
            "lat_v": (("eta_v", "xi_rho"), eta[:, None] * np.ones((1, 4))),
            "lon_v": (("eta_v", "xi_rho"), np.ones((2, 1)) * xi[None, :]),
        },
    )


# -------------------------
# Generic interpolation tests
# -------------------------


def test_interpolate_from_rho_to_u_additive(sample_rho_field: xr.DataArray):
    result = _interpolate_generic(
        sample_rho_field, dim_in="xi_rho", dim_out="xi_u", method="additive"
    )

    # One fewer point along xi
    assert result.shape[1] == sample_rho_field.shape[1] - 1

    expected = 0.5 * (sample_rho_field.values[:, 1:] + sample_rho_field.values[:, :-1])
    np.testing.assert_allclose(result.values, expected)


def test_interpolate_from_rho_to_u_multiplicative(sample_rho_field: xr.DataArray):
    result = _interpolate_generic(
        sample_rho_field, dim_in="xi_rho", dim_out="xi_u", method="multiplicative"
    )

    expected = sample_rho_field.values[:, 1:] * sample_rho_field.values[:, :-1]
    np.testing.assert_allclose(result.values, expected)


# -------------------------
# Wrapper tests
# -------------------------


def test_rho_to_u_wrapper_additive(sample_rho_field: xr.DataArray):
    result = interpolate_from_rho_to_u(sample_rho_field, method="additive")

    # Dimension swap
    assert "xi_u" in result.dims
    assert "xi_rho" not in result.dims

    # Coordinates dropped
    for coord in ("lat_rho", "lon_rho"):
        assert coord not in result.coords

    # Shape check
    assert result.sizes["xi_u"] == sample_rho_field.sizes["xi_rho"] - 1


def test_rho_to_v_wrapper_additive(sample_rho_field: xr.DataArray):
    result = interpolate_from_rho_to_v(sample_rho_field, method="additive")

    # Dimension swap
    assert "eta_v" in result.dims
    assert "eta_rho" not in result.dims

    # Coordinates dropped
    for coord in ("lat_rho", "lon_rho"):
        assert coord not in result.coords

    # Shape check
    assert result.sizes["eta_v"] == sample_rho_field.sizes["eta_rho"] - 1


def test_u_to_rho_wrapper_additive(sample_u_field: xr.DataArray):
    result = interpolate_from_u_to_rho(sample_u_field, method="additive")

    # Dimension swap
    assert "xi_rho" in result.dims
    assert "xi_u" not in result.dims

    # Coordinates dropped
    for coord in ("lat_u", "lon_u"):
        assert coord not in result.coords

    # Shape: one more along xi due to padding
    assert result.sizes["xi_rho"] == sample_u_field.sizes["xi_u"] + 1


def test_v_to_rho_wrapper_additive(sample_v_field: xr.DataArray):
    result = interpolate_from_v_to_rho(sample_v_field, method="additive")

    # Dimension swap
    assert "eta_rho" in result.dims
    assert "eta_v" not in result.dims

    # Coordinates dropped
    for coord in ("lat_v", "lon_v"):
        assert coord not in result.coords

    # Shape: one more along eta due to padding
    assert result.sizes["eta_rho"] == sample_v_field.sizes["eta_v"] + 1


# -------------------------
# Error handling
# -------------------------


def test_invalid_method_raises(
    sample_rho_field: xr.DataArray,
    sample_u_field: xr.DataArray,
    sample_v_field: xr.DataArray,
):
    with pytest.raises(NotImplementedError):
        interpolate_from_rho_to_u(sample_rho_field, method="unsupported")

    with pytest.raises(NotImplementedError):
        interpolate_from_rho_to_v(sample_rho_field, method="unsupported")

    with pytest.raises(NotImplementedError):
        interpolate_from_u_to_rho(sample_u_field, method="unsupported")

    with pytest.raises(NotImplementedError):
        interpolate_from_v_to_rho(sample_v_field, method="unsupported")


# Test rotate_velocities
@pytest.fixture
def sample_velocities_centered():
    """Create a centered-grid velocity field with random values and grid angle."""
    np.random.seed(42)  # For reproducibility

    eta_rho, xi_rho = 10, 15

    u = xr.DataArray(
        np.random.rand(eta_rho, xi_rho),
        dims=("eta_rho", "xi_rho"),
        coords={
            "eta_rho": np.arange(eta_rho),
            "xi_rho": np.arange(xi_rho),
        },
    )

    v = xr.DataArray(
        np.random.rand(eta_rho, xi_rho),
        dims=("eta_rho", "xi_rho"),
        coords={
            "eta_rho": np.arange(eta_rho),
            "xi_rho": np.arange(xi_rho),
        },
    )

    angle = xr.DataArray(
        np.random.rand(eta_rho, xi_rho) * np.pi / 2
        - np.pi / 4,  # random angles in [-45°, 45°]
        dims=("eta_rho", "xi_rho"),
        coords={
            "eta_rho": np.arange(eta_rho),
            "xi_rho": np.arange(xi_rho),
        },
    )

    return u, v, angle


def test_rotate_velocities_roundtrip(sample_velocities_centered):
    """Test rotation to grid and back recovers original velocities."""
    u, v, angle = sample_velocities_centered

    # Rotate forward: lat-lon → model grid
    u_rot, v_rot = rotate_velocities(
        u, v, angle, interpolate_before=False, interpolate_after=False
    )

    # Rotate backward: model grid → lat-lon
    u_back, v_back = rotate_velocities(
        u_rot, v_rot, -angle, interpolate_before=False, interpolate_after=False
    )

    np.testing.assert_allclose(u.values, u_back.values)
    np.testing.assert_allclose(v.values, v_back.values)


def test_average_angle_across_180_degrees():
    """Averaging angles on both sides of ±180° gives an angle near 180°, not 0°."""
    angle = xr.DataArray(
        np.deg2rad([[179.0, -179.0, -177.0]]), dims=("eta_rho", "xi_rho")
    )

    averaged = average_angle(angle, interpolate_from_rho_to_u)

    error = averaged.values - np.deg2rad([[180.0, -178.0]])
    np.testing.assert_allclose(np.cos(error), 1.0)


def test_average_angle_without_wrap_is_plain_average():
    angle = xr.DataArray(np.deg2rad([[10.0, 20.0, 40.0]]), dims=("eta_rho", "xi_rho"))

    xr.testing.assert_identical(
        average_angle(angle, interpolate_from_rho_to_u),
        interpolate_from_rho_to_u(angle),
    )


def _assert_single_full_chunk(da: xr.DataArray, dim: str) -> None:
    """Assert dim is chunked like ``get_dask_chunks`` lateral ``-1`` after ``ds.chunk``.

    ``ds.chunk({dim: -1})`` does not leave ``-1`` in ``da.chunks``; Dask normalizes it
    to a single partition whose **length** equals the dimension size. So we check
    ``len(chunks_along) == 1`` (one partition along the axis), not chunk **size** 1;
    we also require that partition's size ``== da.sizes[dim]`` (full extent).
    """
    assert da.chunks is not None, "expected a dask-backed array"
    axis = da.get_axis_num(dim)
    chunks_along = da.chunks[axis]
    assert len(chunks_along) == 1, f"{dim}: expected one chunk, got {chunks_along}"
    assert chunks_along[0] == da.sizes[dim], (
        f"{dim}: chunk {chunks_along[0]} != dim size {da.sizes[dim]}"
    )


@pytest.mark.skipif(not has_dask(), reason="dask not installed")
def test_unchunk_dask_glorys_test_data():
    """After unchunk_dask, lat/lon use one full chunk (-1 semantics from get_dask_chunks)."""
    fname = Path(download_test_data("GLORYS_test_data.nc"))
    data = GLORYSDataset(
        filename=fname,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2013, 1, 1),
        climatology=False,
        use_dask=True,
    )
    lat = data.dim_names["latitude"]
    lon = data.dim_names["longitude"]
    tdim = data.dim_names["time"]
    # Deliberately split lateral dims so unchunk_dask effect is visible
    ds = data.ds.chunk(
        {
            lat: max(1, data.ds.sizes[lat] // 4),
            lon: max(1, data.ds.sizes[lon] // 4),
            tdim: 1,
        }
    )
    var = data.var_names["temp"]
    assert len(ds[var].chunks[ds[var].get_axis_num(lat)]) > 1

    out = unchunk_dask(ds, data.dim_names, time_chunking=True)
    _assert_single_full_chunk(out[var], lat)
    _assert_single_full_chunk(out[var], lon)


@pytest.mark.skipif(not has_dask(), reason="dask not installed")
def test_unchunk_dask_roms_restart_test_data():
    """After unchunk_dask, eta_rho (and xi_rho) use one full chunk for ROMS layout."""
    fname_grid = Path(download_test_data("epac25km_grd.nc"))
    grid = Grid(filename=fname_grid)
    roms = ROMSDataset(
        grid=grid,
        path=Path(download_test_data("eastpac25km_rst.19980106000000.nc")),
        use_dask=True,
    )
    eta = roms.dim_names["eta_rho"]
    xi = roms.dim_names["xi_rho"]
    tdim = roms.dim_names["time"]
    ds = roms.ds.chunk(
        {
            eta: max(1, roms.ds.sizes[eta] // 3),
            xi: max(1, roms.ds.sizes[xi] // 3),
            tdim: 1,
        }
    )
    da = ds["temp"]
    assert len(da.chunks[da.get_axis_num(eta)]) > 1

    out = unchunk_dask(ds, roms.dim_names, time_chunking=True)
    _assert_single_full_chunk(out["temp"], eta)
    _assert_single_full_chunk(out["temp"], xi)


@pytest.mark.parametrize(
    "netcdf_format",
    [
        DEFAULT_NETCDF_FORMAT,
        "NETCDF3_64BIT_DATA",
    ],
)
def test_save_datasets_netcdf_format(tmp_path, netcdf_format: NetCDFFormat):
    ds = xr.Dataset({"a": ("x", np.arange(10))})
    output_path = tmp_path / "test_output"

    saved = save_datasets([ds], [str(output_path)], format=netcdf_format)

    assert saved == [output_path.with_suffix(".nc")]
    assert output_path.with_suffix(".nc").exists()

    with xr.open_dataset(output_path.with_suffix(".nc")) as loaded:
        xr.testing.assert_equal(ds, loaded)


@pytest.mark.parametrize(
    "serialize_dask,expect_progressbar",
    [
        (True, False),
        (False, True),
    ],
)
def test_save_datasets_progressbar_skipped_when_serialize_dask(
    tmp_path, monkeypatch, serialize_dask, expect_progressbar
):
    """A dask ``ProgressBar`` is only meaningful/accurate for the ordinary
    ambient-scheduler write (many small chunks). When ``serialize_dask`` forces
    the synchronous scheduler (the manual serialize_dask=True write), a
    handful of large, uneven-duration chunks make the percentage barely move
    for minutes then jump, and its background redraw garbles the per-chunk
    print()s those sources emit -- looking broken rather than informative. It
    must be skipped whenever ``serialize_dask`` is True, and still shown
    otherwise.
    """
    import dask.diagnostics

    entered = []

    class _SpyProgressBar:
        def __enter__(self):
            entered.append(True)
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(dask.diagnostics, "ProgressBar", _SpyProgressBar)

    ds = xr.Dataset({"a": ("x", np.arange(10))}).chunk({"x": 5})
    output_path = tmp_path / "test_output"

    save_datasets(
        [ds],
        [str(output_path)],
        use_dask=True,
        serialize_dask=serialize_dask,
    )

    assert bool(entered) is expect_progressbar


def test_save_datasets_serialize_dask_logs_plain_start_done_messages(tmp_path, caplog):
    """With no ProgressBar, the serialize_dask=True write must still log a
    plain start/done message pair so it doesn't look silent/stalled.
    """
    ds = xr.Dataset({"a": ("x", np.arange(10))}).chunk({"x": 5})
    output_path = tmp_path / "test_output"

    with caplog.at_level("INFO"):
        save_datasets(
            [ds],
            [str(output_path)],
            use_dask=True,
            serialize_dask=True,
        )

    messages = [r.message for r in caplog.records]
    assert any("Writing NetCDF file(s)..." in m for m in messages)
    assert any(m.startswith("Finished writing NetCDF file(s) in") for m in messages)


def test_save_datasets_defaults_to_concurrent_write(tmp_path, monkeypatch):
    """`save_datasets` must not serialize unless explicitly asked.

    Regression: `serialize_dask` was introduced on this branch with a default of
    True, so every caller that did not pass it -- `SurfaceForcing.save` and
    `Tides.save` both omit it and forward `use_dask=self.use_dask` -- silently
    dropped onto dask's synchronous scheduler (and lost its progress bar). On
    `main`, before the parameter existed, those writes were always concurrent.
    The serialized path is a manual low-memory/troubleshooting tool; nothing may
    turn it on by default.
    """
    import numpy as np
    import xarray as xr

    import roms_tools.utils as utils_mod

    calls = []
    real = utils_mod.serialize_dask_and_boost_threads

    def spy(serialize):
        calls.append(serialize)
        return real(serialize)

    monkeypatch.setattr(utils_mod, "serialize_dask_and_boost_threads", spy)

    ds = xr.Dataset({"foo": ("x", np.arange(4, dtype="float64"))}).chunk({"x": 2})
    utils_mod.save_datasets([ds], [str(tmp_path / "default")], use_dask=True)

    assert True not in calls, (
        "save_datasets serialized the write without being asked -- the "
        "serialize_dask default is not False"
    )


def test_serialize_dask_and_boost_threads_caps_at_numba_ceiling_and_restores(
    monkeypatch,
):
    """The numba thread boost must never ask for more threads than numba's own
    configured ceiling (``numba.set_num_threads`` raises if it does), and must
    restore the prior thread count afterward -- both on a clean exit and when
    the block raises.

    Regression scenario: a process with many visible CPUs (here spoofed via
    ``os.cpu_count``) but a lower ``NUMBA_NUM_THREADS`` ceiling (e.g. set via
    the env var, or numba's own detection) used to be asked to raise past that
    ceiling unconditionally.
    """
    import os

    import numba

    import roms_tools.utils as utils_mod

    # Force the os.cpu_count() fallback path deterministically across
    # platforms: os.sched_getaffinity doesn't exist on macOS/Windows, but does
    # on Linux, so make it look absent everywhere this test runs.
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setattr(numba.config, "NUMBA_NUM_THREADS", 2)

    prev = numba.get_num_threads()
    seen = {}
    with utils_mod.serialize_dask_and_boost_threads(True):
        seen["during"] = numba.get_num_threads()
    assert seen["during"] == 2, (
        "numba thread count must be capped at NUMBA_NUM_THREADS (2), not "
        "raised to the spoofed cpu_count (64)"
    )
    assert numba.get_num_threads() == prev, (
        "numba thread count must be restored on clean exit"
    )

    with pytest.raises(RuntimeError):
        with utils_mod.serialize_dask_and_boost_threads(True):
            raise RuntimeError("boom")
    assert numba.get_num_threads() == prev, (
        "numba thread count must be restored even when the block raises"
    )
