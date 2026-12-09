import contextlib
import glob
import json
import logging
import os
import re
import textwrap
import time
import warnings
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
import pandas as pd
import xarray as xr

from roms_tools.constants import R_EARTH, Convention, validate_convention


@contextlib.contextmanager
def serialize_dask_and_boost_threads(serialize: bool):
    """If ``serialize``, force dask onto its ``"synchronous"`` scheduler (one
    task at a time, in this thread) for the duration of the block, while
    raising numba's thread count to every visible core (capped at numba's own
    ceiling; BLAS is deliberately left alone -- see below) for that same
    one-task-at-a-time execution -- restored on exit, regardless of success or
    failure. If not ``serialize``, this is a no-op: the ambient dask/numba
    configuration (typically several concurrent dask workers) applies unchanged.

    This is a **manual** tool -- nothing enables it automatically. It exists
    because an earlier PyESPER (one without ``PyESPER.concurrency``) multiplied its
    already-large per-chunk memory cost (~10 KB/point, tens of GB per chunk at
    production grid scale) by however many dask workers ran its chunks
    concurrently -- confirmed via a kernel OOM-kill log to exhaust all memory
    on a 251 GB machine -- and could deadlock outright under concurrent kernel
    entry. Serializing bounds peak memory to ONE chunk's own cost regardless of
    the ambient worker count; the thread boost compensates for the lost
    cross-chunk parallelism (nothing else competes for cores while dask has
    only one task in flight).

    PyESPER now serialises its own kernels, budgets its own chunk memory, and
    does not use BLAS on the hot path, so none of this is *required* any more
    and nothing turns it on automatically. It remains available as a manual
    tool: on a low-memory machine it bounds peak memory to a single task's
    footprint (a guarantee plain dask's threaded scheduler cannot make), and
    when troubleshooting it answers "does this still fail with all concurrency
    removed?". Bear in mind the cost: it also serialises every physics/regrid/
    write task sharing the graph (measured 1.57x slower end-to-end on a
    production initial-conditions save).

    Thread/BLAS boost, precisely: the numba thread count is raised to the
    number of CPUs visible to *this process* (``os.sched_getaffinity(0)``,
    which respects cgroup/taskset restrictions unlike ``os.cpu_count()`` --
    falling back to ``os.cpu_count() or 1`` where affinity queries aren't
    supported, e.g. macOS/Windows), capped at numba's own configured ceiling
    (``numba.config.NUMBA_NUM_THREADS``, itself set at import time from the
    ``NUMBA_NUM_THREADS`` env var or numba's own CPU detection) --
    ``numba.set_num_threads`` raises if asked for more threads than that
    ceiling. BLAS is deliberately left alone here: raising its thread limit
    would require knowing the *current* limit of every active BLAS pool
    (``threadpoolctl.threadpool_info()`` reports each pool's current setting,
    not a maximum it's safe to exceed), and getting that wrong risks
    oversubscription rather than fixing it, so only numba's own thread count is
    adjusted.
    """
    if not serialize:
        yield
        return
    import os

    import dask
    import numba

    try:
        # Not available on macOS/Windows (AttributeError there); mypy's stubs
        # mark it Linux-only regardless of the platform actually running.
        cpu_count = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        cpu_count = os.cpu_count() or 1
    n = min(cpu_count, numba.config.NUMBA_NUM_THREADS)

    prev_numba_threads = numba.get_num_threads()
    numba.set_num_threads(n)
    try:
        with dask.config.set(scheduler="synchronous"):
            yield
    finally:
        numba.set_num_threads(prev_numba_threads)


FilePaths: TypeAlias = str | Path | list[Path | str]

NetCDFFormat = Literal[
    "NETCDF4",
    "NETCDF3_CLASSIC",
    "NETCDF3_64BIT_OFFSET",
    "NETCDF3_64BIT_DATA",
]
DEFAULT_NETCDF_FORMAT: NetCDFFormat = "NETCDF4"
# Always name the write engine: since xarray 2026.9 the default engine is chosen from
# `format` and refuses NETCDF3_64BIT_OFFSET / NETCDF3_64BIT_DATA. netcdf4 is what
# roms-tools has always written with and supports every `NetCDFFormat`.
NETCDF_WRITE_ENGINE: Literal["netcdf4"] = "netcdf4"


def _path_list_from_input(files: FilePaths) -> list[Path]:
    """Converts a generic user input to a list of Paths.

    Takes a list of strings or paths, or wildcard pattern, and
    returns a list of pathlib.Path objects

    Parameters
    ----------
    files: FilePaths
        A list of files (str, Path), single path as a str or Path, or a wildcard string

    Returns
    -------
    List[Path]
        A list of pathlib.Paths
    """
    if isinstance(files, str):
        filepaths = sorted(Path(files).parent.glob(Path(files).name))
        if not filepaths:
            raise FileNotFoundError(f"No files matched: {files}")
    elif isinstance(files, Path):
        filepaths = [
            files,
        ]
    elif isinstance(files, list):
        filepaths = [Path(f) for f in files]
    else:
        raise TypeError("'files' should be str, Path, or List[Path | str]")

    return filepaths


def _is_zarr_store(path: str | Path) -> bool:
    """Heuristically detect whether `path` points to a local Zarr store.

    Used to select the xarray "zarr" engine explicitly instead of relying on
    xarray's own engine auto-detection (`xr.open_dataset` with no `engine`
    given). That auto-detection probes each installed backend's
    ``guess_can_open`` in turn and deliberately re-raises ``PermissionError``
    rather than treating it as "this backend can't open it" (see
    ``xarray.backends.plugins.guess_engine``). On Windows, opening a directory
    (which is what a Zarr store is) via the netCDF backends' sniffing raises
    ``PermissionError``/``EACCES``, so detection aborts before the zarr
    backend ever gets a chance to try. POSIX raises ``IsADirectoryError``
    there instead, which xarray does catch, masking the bug on Linux/macOS.

    Parameters
    ----------
    path : str | Path
        A local file or directory path. Remote/fsspec paths (e.g. ``s3://...``)
        are not directories on the local filesystem, so this returns `False`
        for them; those are handled via the explicit `read_zarr` flag instead.
    """
    p = Path(path)
    return p.suffix == ".zarr" or p.is_dir()


@dataclass
class FileMatchResult:
    """The result of performing a wildcard search."""

    contains_wildcard: bool
    """Return `True` if the search contained a wildcard."""
    matches: list[str]
    """The items matching the wildcard search."""


def _get_file_matches(
    filename: str | Path | Sequence[str | Path],
) -> FileMatchResult:
    """Filter the filename using an optional wildcard search in the filename.

    Parameters
    ----------
    filename : str | Path | Sequence[str | Path]
        An item to search for matches.
    """
    # Precompile the regex for matching wildcard characters
    wildcard_regex = re.compile(r"[\*\?\[\]]")

    # Normalize input into a list of strings
    if isinstance(filename, (str | Path)):
        filenames: list[str] = [str(filename)]
    elif isinstance(filename, Sequence):
        filenames = [str(f) for f in filename]
    else:
        msg = "filename must be a string, Path, or a sequence of strings/Paths."
        raise ValueError(msg)

    contains_wildcard = any(wildcard_regex.search(f) for f in filenames)
    matching_files: list[str] = []

    for f in filenames:
        if wildcard_regex.search(f):
            files = glob.glob(f)
            if not files:
                raise FileNotFoundError(f"No files found matching the pattern '{f}'.")
            matching_files.extend(files)
        else:
            matching_files.append(f)

    return FileMatchResult(
        contains_wildcard=contains_wildcard,
        matches=sorted(matching_files),
    )


def _get_ds_combination_params(
    force_combine_nested: bool,
    dim_names: dict[str, str],
    match_result: FileMatchResult,
) -> dict[str, str]:
    """Determine the non-base parameters for combining datasets.

    Parameters
    ----------
    force_combine_nested: bool, optional
        If True, forces the use of nested combination (`combine_nested`) regardless of whether wildcards are used.
        Defaults to False.
    dim_names : Dict[str, str], optional
        Dictionary specifying the names of dimensions in the dataset.
        Required only for lat-lon datasets to map dimension names like "latitude" and "longitude".
        For ROMS datasets, this parameter can be omitted, as default ROMS dimensions ("eta_rho", "xi_rho", "s_rho") are assumed.
    match_result : FileMatchResult
        The result of an optional wildcard search of dataset filename(s).

    Returns
    -------
    dict[str, str]
        The default dataset combination parameters

    """
    if force_combine_nested:
        load_kwargs = {"combine": "nested", "concat_dim": dim_names["time"]}
    elif match_result.contains_wildcard or len(match_result.matches) == 1:
        load_kwargs = {"combine": "by_coords"}
    else:
        load_kwargs = {"combine": "nested", "concat_dim": dim_names["time"]}

    return load_kwargs


def _get_ds_combine_base_params() -> dict[str, str]:
    """Return the base parameters used when combining an xr.Dataset.

    Returns
    -------
    dict[str, str]
        The default dataset combination parameters

    """
    return {
        "coords": "minimal",
        "compat": "override",
        "combine_attrs": "override",
    }


def dataset_using_dask(ds: xr.Dataset, first_var_only: bool = True) -> bool:
    """Return True if the dataset is using dask, without needing dask to check.

    Parameters
    ----------
    ds : xr.Dataset
        The dataset to check.
    first_var_only: bool
        If True, check only the first variable in the dataset.
        If False, check all variables in the dataset.
        Defaults to True.
    """
    if first_var_only:
        var_name = next(iter(ds.data_vars))
        return ds[var_name].chunks is not None
    else:
        return any(ds[var].chunks is not None for var in ds.data_vars)


def get_dask_chunks(
    dim_names: dict[str, str], time_chunking: bool = True, lateral_chunk: int = -1
) -> dict[str, int]:
    """Return the default dask chunks for ROMS datasets.

    Parameters
    ----------
    dim_names : dict[str, str]
        Dictionary specifying the names of dimensions in the dataset.
        - For lat-lon datasets, provide keys "latitude" and "longitude" (and optionally "depth" and "time").
        - For ROMS datasets, the default ROMS dimensions are assumed ("eta_rho", "xi_rho", "s_rho", etc.).
    time_chunking : bool, optional
        If True and `use_dask=True`, the data will be chunked along the time dimension with a chunk size of 1.
        If False, the data will not be chunked explicitly along the time dimension, but will follow the default auto chunking scheme. This option is useful for ROMS restart files.
        Defaults to True.
    lateral_chunk : int, optional
        The chunk size for the lateral dimensions. Defaults to -1.
        If -1, the chunk size will be determined by the data (e.g. the entire DataArray dimension is one chunk).
        If a positive integer, the chunk size will be set to the specified value.

    Returns
    -------
    dict[str, int]
        The default dask chunks for ROMS datasets.
    """
    # TODO: move dask chunking to dataset classes.  We may want different default chunks load loading different datasets,
    # and perhaps dynmically set chunking.
    if "latitude" in dim_names and "longitude" in dim_names:
        # for lat-lon datasets
        chunks = {
            dim_names["latitude"]: lateral_chunk,
            dim_names["longitude"]: lateral_chunk,
        }
    else:
        # For ROMS datasets
        chunks = {
            "eta_rho": lateral_chunk,
            "eta_v": lateral_chunk,
            "xi_rho": lateral_chunk,
            "xi_u": lateral_chunk,
            "s_rho": lateral_chunk,
        }

    if "depth" in dim_names:
        chunks[dim_names["depth"]] = -1
    if "time" in dim_names and time_chunking:
        chunks[dim_names["time"]] = 1
    if "ntides" in dim_names:
        chunks[dim_names["ntides"]] = 1

    return chunks


def unchunk_dask(
    ds: xr.Dataset, dim_names: dict[str, str], time_chunking: bool = True
) -> xr.Dataset:
    """Reset the dask chunks for a dataset so unchunk geographic dimensions.

    Parameters
    ----------
    ds : xr.Dataset
        The dataset to unchunk.
    dim_names : dict[str, str]
        Dictionary specifying the names of dimensions in the dataset, with standardized dims as keys.
    time_chunking : bool, optional
        If True, the time dimension will be chunked = 1.
    """
    if dataset_using_dask(ds):
        chunks = get_dask_chunks(dim_names, time_chunking)
        chunks_ds = {dim: size for dim, size in chunks.items() if dim in ds.dims}
        return ds.chunk(chunks_ds)
    return ds


def _apply_slices(ds, selectors, use_isel: bool = False):
    """
    The method passed to 'preprocess'.
    It checks which dimensions exist in the current file before slicing.
    """
    # Intersection: only use keys that exist in the current file's dimensions
    # This prevents 'KeyError' if some files have different dim names
    active_selectors = {k: v for k, v in selectors.items() if k in ds.dims}

    if active_selectors:
        if use_isel:
            return ds.isel(**active_selectors)
        return ds.sel(**active_selectors)

    return ds


def _get_ds_preprocessor(initial_slice_bounds, initial_slice_bounds_use_isel):
    bounds = initial_slice_bounds or {}
    if initial_slice_bounds_use_isel:
        selectors = {
            dim: slice(int(pair[0]), int(pair[1]) + 1) for dim, pair in bounds.items()
        }
    else:
        selectors = {
            # type checkers failing here (wants only int), but slice can actually take any type
            dim: slice(pair[0], pair[1])  # type: ignore[arg-type]
            for dim, pair in bounds.items()  # type: ignore[arg-type]
        }

    prep_func = partial(
        _apply_slices,
        selectors=selectors,
        use_isel=initial_slice_bounds_use_isel,
    )

    return prep_func


def _load_data_dask(
    filenames: list[str],
    dim_names: dict[str, str],
    time_chunking: bool = True,
    decode_times: bool = True,
    decode_timedelta: bool = True,
    read_zarr: bool = True,
    load_kwargs: dict[str, str] | None = None,
    chunks: dict[str, int] | None = None,
    initial_slice_bounds: dict[str, tuple[int | float, int | float]] | None = None,
    initial_slice_bounds_use_isel: bool = False,
    storage_options: dict[str, object] | None = None,
) -> xr.Dataset:
    """Load dataset from the specified file using Dask.

    Parameters
    ----------
    filename : Union[str, Path, List[Union[str, Path]]]
        The path to the data file(s). Can be a single string (with or without wildcards), a single Path object,
        or a list of strings or Path objects containing multiple files.
    dim_names : Dict[str, str], optional
        Dictionary specifying the names of dimensions in the dataset.
        Required only for lat-lon datasets to map dimension names like "latitude" and "longitude".
        For ROMS datasets, this parameter can be omitted, as default ROMS dimensions ("eta_rho", "xi_rho", "s_rho") are assumed.
    time_chunking : bool, optional
        If True and `use_dask=True`, the data will be chunked along the time dimension with a chunk size of 1.
        If False, the data will not be chunked explicitly along the time dimension, but will follow the default auto chunking scheme. This option is useful for ROMS restart files.
        Defaults to True.
    decode_times: bool, optional
        If True, decode times and timedeltas encoded in the standard NetCDF datetime format into datetime objects. Otherwise, leave them encoded as numbers.
        Defaults to True.
    decode_timedelta: bool, optional
        If True, decode timedeltas encoded in the standard NetCDF datetime format into datetime objects. Otherwise, leave them encoded as numbers.
        Defaults to True.
    read_zarr: bool, optional
        If True, use the zarr engine to read the dataset, and don't use mfdataset.
        Defaults to False.
    chunks : dict[str, int], optional
        Dictionary specifying chunk sizes for dask dimensions, e.g., ``{"latitude": 100, "longitude": 100}``.
        If provided, these chunks override the default chunking scheme when ``use_dask=True``.
        Defaults to None.
    initial_slice_bounds: dict[str, tuple[int | float, int | float]] | None | None = None,
        Optional horizontal subset to apply when loading.
        - Index bounds on dimensions: keys are the dataset dimension names for rho
          points (usually ``"eta_rho"`` and ``"xi_rho"``, or ``"latitide"`` and ``"longitude"``),
          values are inclusive ``(min_index, max_index)`` tuples.
    initial_slice_bounds_use_isel : bool, optional
        Passed to :class:`DaskInitalSliceLoader`. Use ``True`` for inclusive integer
        index bounds on ROMS rho dimensions.
    storage_options : dict, optional
        fsspec storage options for a remote zarr store (e.g. anonymous S3 access with
        a custom endpoint). Used only when ``read_zarr=True``.

    Returns
    -------
    ds : xr.Dataset
        The loaded xarray Dataset containing the forcing data.

    Raises
    ------
    FileNotFoundError
        If the specified file does not exist.
    ValueError
        If a list of files is provided but dim_names["time"] is not available or use_dask=False.

    """
    if chunks is None:
        chunks = get_dask_chunks(dim_names, time_chunking)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=UserWarning,
            message=r"^The specified chunks separate.*",
        )

        if read_zarr:
            # zarr data is always chunked, so we remove any dask chunks except time to let
            # dask inherit the zarr intrinsic chunking. Otherwise conflicting/non-aligned
            # chunking causes errors. Testing with {'time': 1} chunks works, but is slower
            # than passing None.
            # TODO: Possibly refactor this into defaults for zarr-based datasets; perhaps there is
            # some situation where we want to impose dask chunks on zarr datasets?

            return xr.open_zarr(
                filenames[0],
                decode_times=decode_times,
                decode_timedelta=decode_timedelta,
                chunks={},  # {} is fastest, and indicates that dask should only use on-disk zarr chunking
                consolidated=None,
                # Credential/endpoint options are supplied by the dataset class, since
                # they are backend-specific: GCS wants {"token": "anon"}, while an S3
                # store needs {"anon": True} plus an endpoint_url.
                storage_options=storage_options,
            )

        kwargs = {**_get_ds_combine_base_params(), **(load_kwargs or {})}
        if _is_kerchunk_reference(filenames[0]):
            # open_mfdataset takes one set of open keywords for every file. load_data
            # has checked that the references agree on their remote protocol, so take
            # the keywords from the first one whose protocol is known.
            known = next((f for f in filenames if _reference_protocol(f)), filenames[0])
            kwargs.update(_kerchunk_open_kwargs(known))
            chunks = _without_lateral_chunks(chunks, dim_names)

        preprocessor = (
            _get_ds_preprocessor(initial_slice_bounds, initial_slice_bounds_use_isel)
            if initial_slice_bounds is not None
            else None
        )
        return xr.open_mfdataset(
            filenames,
            decode_times=decode_times,
            decode_timedelta=decode_timedelta,
            chunks=chunks,
            preprocess=preprocessor,
            **kwargs,
        )


_KERCHUNK_SUFFIXES = (".json", ".json.zstd", ".parquet")


def _is_kerchunk_reference(path: str | Path) -> bool:
    """True for a kerchunk reference: a ``.json`` / ``.json.zstd`` file or a ``.parquet``
    directory. Wider than ``KerchunkBackend.guess_can_open`` (kerchunk 0.2.10 does not
    list ``.json.zstd``), so a zstd-compressed reference is still opened explicitly
    through the kerchunk engine instead of falling to xarray's engine guessing.

    A local directory holding ``.zmetadata`` plus ``<var>/refs.<n>.parq`` files is
    also a parquet reference, whatever its name.
    """
    if str(path).rstrip("/").endswith(_KERCHUNK_SUFFIXES):
        return True
    p = Path(path)
    return (
        p.is_dir()
        and (p / ".zmetadata").is_file()
        and next(p.glob("*/refs.*.parq"), None) is not None
    )


# `_reference_protocol` memo: the answer costs a parquet read (a remote one for a
# remote reference), and every open of the same reference would otherwise pay it again.
_REFERENCE_PROTOCOLS: dict[object, str] = {}


def _reference_protocol(path: str | Path) -> str | None:
    """Return the protocol of the files a parquet kerchunk reference points at.

    This is not the protocol of the reference itself: a reference on local disk can
    index ``s3://`` files. fsspec's ``ReferenceFileSystem`` guesses it when it is not
    given, by scanning every reference value. A parquet reference pads each partition
    to its record size, the padding rows read back as missing paths, and with pandas 3
    that scan raises ``TypeError`` for some hash seeds (whichever row it meets first).
    Passing the protocol skips the scan.

    JSON references give `None` without being read: they have no padding rows, so
    fsspec's guess is safe, and reading one here would parse the whole reference a
    second time.

    For a parquet reference only the first non-empty ``path`` of the first
    ``<var>/refs.0.parq`` is read. The answer is memoised per path plus the mtime and
    size of ``.zmetadata`` for a local reference (``.zmetadata`` is rewritten whenever
    the reference is), and per path for a remote one. Anything unexpected gives `None`,
    leaving fsspec to guess as before; this never raises.

    Parameters
    ----------
    path : str | Path
        A kerchunk reference (see `_is_kerchunk_reference`).
    """
    locator = str(path).rstrip("/")
    if locator.endswith((".json", ".json.zstd")):
        return None
    try:
        key: object = locator
        if "://" not in locator:
            st = os.stat(os.path.join(os.path.expanduser(locator), ".zmetadata"))
            key = (locator, st.st_mtime_ns, st.st_size)
        if key in _REFERENCE_PROTOCOLS:
            return _REFERENCE_PROTOCOLS[key]

        import fsspec
        from fsspec.core import split_protocol

        found = None
        with fsspec.open(f"{locator}/.zmetadata", "rt") as fh:
            meta = json.load(fh).get("metadata", {})
        fs, _, _ = fsspec.get_fs_token_paths(locator)
        for name in meta:
            if not name.endswith("/.zarray"):
                continue
            part = f"{locator}/{name[: -len('/.zarray')]}/refs.0.parq"
            if not fs.exists(part):
                continue
            with fsspec.open(part, "rb") as fh:
                column = pd.read_parquet(fh, columns=["path"])["path"].dropna()
            column = column[column.astype(str).str.len() > 0]
            if len(column):
                found = str(column.iloc[0])
                break

        if found is None:
            return None
        protocol = split_protocol(found)[0] or "file"
        _REFERENCE_PROTOCOLS[key] = protocol
        return protocol
    except Exception:
        logging.debug(
            "Could not read the remote protocol of %s; fsspec will guess it.",
            locator,
            exc_info=True,
        )
        return None


def _without_lateral_chunks(
    chunks: dict[str, int] | None, dim_names: dict[str, str] | None
) -> dict[str, int] | None:
    """Drop the latitude/longitude entries from a dask ``chunks`` dict.

    For a kerchunk reference the source is zarr-chunked, and GLORYS references
    carry one chunk per (day, depth level) spanning the whole 2041x4320 level.
    Imposing lateral dask tiles on top of that -- ``LatLonDataset``'s default
    ``_default_lateral_dask_chunk`` of 50 gives 41x87 tiles per level -- makes
    every tile's getter read and CF-decode the entire level slab and keep a 50x50
    corner. Cropping a 12 km domain then touches 195 tiles per level, i.e. a 195x
    read-and-decode amplification: one day's bbox crop took 19.7 s tiled against
    0.8 s with the lateral dims inherited (0.3 s per-level), bit-identical.
    ``read_zarr`` already avoids this by passing ``chunks={}``; this applies the
    same rule to references. Time and depth entries are kept: one outer chunk per
    day with the water column whole suits the vertical interpolation.
    """
    if not chunks or not dim_names:
        return chunks
    lateral = {dim_names.get("latitude"), dim_names.get("longitude")} - {None}
    return {dim: size for dim, size in chunks.items() if dim not in lateral}


def _kerchunk_open_kwargs(path: str | Path) -> dict:
    """Extra ``xr.open_dataset`` kwargs so a kerchunk reference is read through ONE dask layer.

    The kerchunk backend implements ``open_dataset`` as ``xr.open_zarr(store, ...)``,
    and ``open_zarr`` defaults to ``chunks="auto"`` -- so the *backend* already hands
    xarray dask-backed variables. xarray then wraps every backend variable in
    ``CopyOnWriteArray`` unconditionally (``_protect_dataset_variables_inplace`` has
    no dask check), and ``Variable.chunk()`` cannot see through that wrapper, so the
    outer ``chunks=`` we pass ends up as ``dask.from_array`` over an indexing adapter
    whose leaf is the inner dask array:

        ImplicitToExplicitIndexingAdapter -> CopyOnWriteArray -> DaskIndexingAdapter -> dask.Array

    Every outer chunk then runs a *nested* ``compute()`` of the inner array inside its
    own task, and because CF decoding lives in that inner graph it is applied to whole
    chunks *before* the outer task slices them. Profiled with py-spy on a 12 km ESPER
    boundary month against the GLORYS subchunk reference (18 400 chunks per 3-D
    variable, one per day and depth level): 84 % of all compute samples sat inside
    those nested computes, 64 % of them decoding full 2041x4320 global slabs
    (mask/scale/offset) and concatenating 50 levels into a ~1.8 GB array that the
    outer task then cut down to a boundary strip; PyESPER itself was 0.1 %. A single
    (time, depth) chunk read cost 0.49 s against 0.15 s once fixed, and the lazy
    decode then runs on the slice rather than the slab.

    Telling the backend's ``open_zarr`` ``chunks=None`` makes it return plain lazy
    zarr wrappers, so the outer ``chunks=`` builds the only dask layer. The engine is
    pinned too: ``open_mfdataset`` would otherwise re-run xarray's engine guessing per
    file. Returns ``{}`` for anything that is not a reference file.

    For a parquet reference the ``remote_protocol`` storage option is filled in from
    the reference (see `_reference_protocol`), so fsspec does not have to guess it.
    """
    if not _is_kerchunk_reference(path):
        return {}
    backend_kwargs: dict = {"open_dataset_options": {"chunks": None}}
    protocol = _reference_protocol(path)
    if protocol:
        backend_kwargs["storage_options"] = {"remote_protocol": protocol}
    return {"engine": "kerchunk", "backend_kwargs": backend_kwargs}


def _check_load_data_dask(use_dask: bool) -> None:
    """Determine if dask is installed.

    Parameters
    ----------
    use_dask: bool
        Indicates whether to use dask for chunking. If True, data is loaded with dask; if False, data is loaded eagerly. Defaults to False.

    Raises
    ------
    RuntimeError
        If dask is requested but not installed.
    """
    if use_dask and not has_dask():
        msg = (
            "Dask is required but not installed. Install it with:\n"
            "  • `pip install dask[diagnostics]` or\n"
            "  • `conda install dask`\n"
            "Alternatively, install `roms-tools` with conda to include all dependencies."
        )
        raise RuntimeError(msg)


def _check_load_data_zarr(
    use_dask: bool, read_zarr: bool, filename: str | Path | list[str | Path]
) -> None:
    """Determine if zarr streaming will conflict with the current request configuration.

    Parameters
    ----------
    filename : Union[str, Path, List[Union[str, Path]]]
        The path to the data file(s). Can be a single string (with or without wildcards), a single Path object,
        or a list of strings or Path objects containing multiple files.
    use_dask: bool
        Indicates whether to use dask for chunking. If True, data is loaded with dask; if False, data is loaded eagerly. Defaults to False.
    read_zarr: bool, optional
        If True, use the zarr engine to read the dataset, and don't use mfdataset.
        Defaults to False.

    Raises
    ------
    RuntimeError
        If read_zarr is requested, but:
        - the request doesn't specify a dependency on dask
        - the request includes a list of filenames

    """
    if read_zarr:
        if isinstance(filename, list):
            msg = "read_zarr requires a single path, not a list of paths"
            raise ValueError(msg)

        if not use_dask:
            msg = "read_zarr must be used with use_dask"
            raise ValueError(msg)


def _check_load_data_filename(
    filename: str | Path | list[str | Path], dim_names: Iterable[str]
) -> None:
    """Determine if time dimension is available when multiple files are provided.

    Parameters
    ----------
    filename : Union[str, Path, List[Union[str, Path]]]
        The path to the data file(s). Can be a single string (with or without wildcards), a single Path object,
        or a list of strings or Path objects containing multiple files.
    dim_names : Dict[str, str], optional
        Dictionary specifying the names of dimensions in the dataset.
        Required only for lat-lon datasets to map dimension names like "latitude" and "longitude".
        For ROMS datasets, this parameter can be omitted, as default ROMS dimensions ("eta_rho", "xi_rho", "s_rho") are assumed.

    Raises
    ------
    ValueError
        If time dimension is not found and a list of files is provided.

    """
    if isinstance(filename, list) and "time" not in dim_names:
        msg = (
            "A list of files is provided, but time dimension is not available. "
            "A time dimension must be available to concatenate the files."
        )
        raise ValueError(msg)


def load_data(
    filename: str | Path | list[str | Path],
    dim_names: dict[str, str] | None = None,
    use_dask: bool = False,
    time_chunking: bool = True,
    decode_times: bool = True,
    decode_timedelta: bool = True,
    force_combine_nested: bool = False,
    read_zarr: bool = False,
    ds_loader_fn: Callable[[], xr.Dataset] | None = None,
    chunks: dict[str, int] | None = None,
    initial_slice_bounds: dict[str, tuple[int | float, int | float]] | None = None,
    initial_slice_bounds_use_isel: bool = False,
    storage_options: dict[str, object] | None = None,
):
    """Load dataset from the specified file.

    Parameters
    ----------
    filename : str | Path | list[str | Path]
        The path to the data file(s). Can be a single string (with or without wildcards), a single Path object,
        or a list of strings or Path objects containing multiple files.
    dim_names : dict[str, str], optional
        Dictionary specifying the names of dimensions in the dataset.
        Required only for lat-lon datasets to map dimension names like "latitude" and "longitude".
        For ROMS datasets, this parameter can be omitted, as default ROMS dimensions ("eta_rho", "xi_rho", "s_rho") are assumed.
    use_dask: bool, optional
        Indicates whether to use dask for chunking. If True, data is loaded with dask; if False, data is loaded eagerly. Defaults to False.
    time_chunking : bool, optional
        If True and `use_dask=True`, the data will be chunked along the time dimension with a chunk size of 1.
        If False, the data will not be chunked explicitly along the time dimension, but will follow the default auto chunking scheme. This option is useful for ROMS restart files.
        Defaults to True.
    decode_times: bool, optional
        If True, decode times encoded in the standard NetCDF datetime format into datetime objects. Otherwise, leave them encoded as numbers.
        Defaults to True.
    decode_timedelta: bool, optional
        If True, decode timedeltas encoded in the standard NetCDF datetime format into datetime objects. Otherwise, leave them encoded as numbers.
        Defaults to True.
    force_combine_nested: bool, optional
        If True, forces the use of nested combination (`combine_nested`) regardless of whether wildcards are used.
        Defaults to False.
    read_zarr: bool, optional
        If True, use the zarr engine to read the dataset, and don't use mfdataset.
        Defaults to False.
    chunks : dict[str, int], optional
        Dictionary specifying chunk sizes for dask dimensions, e.g., ``{"latitude": 100, "longitude": 100}``.
        If provided, these chunks override the default chunking scheme when ``use_dask=True``.
        For a kerchunk reference the latitude/longitude entries are ignored, caller-supplied
        or not: the reference is read with the source's own lateral chunking (see
        ``_without_lateral_chunks``) and only the time/depth entries apply.
        Defaults to None.
    initial_slice_bounds: dict[str, tuple[int | float, int | float]] | None = None,
        Optional horizontal subset to apply when loading.
        - Index bounds on dimensions: keys are the dataset dimension names for rho
          points (usually ``"eta_rho"`` and ``"xi_rho"``, or ``"latitide"`` and ``"longitude"``),
          values are inclusive ``(min_index, max_index)`` tuples.
    initial_slice_bounds_use_isel : bool, optional
        When ``use_dask=True``, if True apply ``initial_slice_bounds`` with
        :meth:`xarray.Dataset.isel` so integer pairs are inclusive index ranges (ROMS).
        Lat/lon datasets should leave this False (default).
    storage_options : dict, optional
        Backend-specific options forwarded to :func:`xarray.open_zarr` for remote
        stores; only used on the ``read_zarr`` path. These are not interchangeable
        across backends, so the dataset class supplies them: GCS wants
        ``{"token": "anon"}``, whereas an S3-compatible store wants
        ``{"anon": True, "client_kwargs": {"endpoint_url": ...}}``.

    Returns
    -------
    ds : xr.Dataset
        The loaded xarray Dataset containing the forcing data.

    Raises
    ------
    FileNotFoundError
        If the specified file does not exist.
    ValueError
        If a list of files is provided but dim_names["time"] is not available or use_dask=False,
        or if kerchunk references are mixed with other files or point at files on
        different filesystems.
    RuntimeError
        If loading the dataset fails
    """
    dim_names = dim_names or {}

    _check_load_data_dask(use_dask)
    _check_load_data_zarr(use_dask, read_zarr, filename)
    _check_load_data_filename(filename, dim_names.keys())

    match_result = _get_file_matches(filename)

    is_reference = [_is_kerchunk_reference(f) for f in match_result.matches]
    if any(is_reference) and not all(is_reference):
        msg = "kerchunk references cannot be combined with other files in one load."
        raise ValueError(msg)
    if all(is_reference) and len(match_result.matches) > 1:
        protocols = {
            p for f in match_result.matches if (p := _reference_protocol(f)) is not None
        }
        if len(protocols) > 1:
            msg = (
                "kerchunk references loaded together must point at files on one "
                f"filesystem, but these use {sorted(protocols)}."
            )
            raise ValueError(msg)

    load_kwargs = _get_ds_combination_params(
        force_combine_nested,
        dim_names,
        match_result,
    )

    ds: xr.Dataset | xr.DataArray | None = None

    if ds_loader_fn is not None:
        ds = ds_loader_fn()
    elif use_dask:
        ds = _load_data_dask(
            match_result.matches,
            dim_names,
            time_chunking,
            decode_times,
            decode_timedelta,
            read_zarr,
            load_kwargs,
            chunks,
            initial_slice_bounds,
            initial_slice_bounds_use_isel,
            storage_options,
        )
    else:
        ds_list = []
        for file in match_result.matches:
            # Decide the engine explicitly for zarr stores rather than letting
            # xr.open_dataset auto-detect it; see `_is_zarr_store` for why. A kerchunk
            # reference would otherwise come back dask-backed from its own backend even
            # on this eager path; see `_kerchunk_open_kwargs`.
            engine = "zarr" if _is_zarr_store(file) else None
            ds = xr.open_dataset(
                file,
                decode_times=decode_times,
                decode_timedelta=decode_timedelta,
                chunks=None,
                **({"engine": engine} | _kerchunk_open_kwargs(file)),
            )
            ds_list.append(ds)

        combine_kwargs = _get_ds_combine_base_params()

        if load_kwargs["combine"] == "by_coords":
            ds = xr.combine_by_coords(ds_list, **combine_kwargs)
        elif load_kwargs["combine"] == "nested":
            ds = xr.combine_nested(
                ds_list, concat_dim=load_kwargs["concat_dim"], **combine_kwargs
            )

    if ds is None:
        msg = "A dataset was not loaded."
        raise RuntimeError(msg)

    if "time" in dim_names and dim_names["time"] not in ds.dims:
        ds = ds.expand_dims(dim_names["time"])

    if "time" in dim_names and not read_zarr:
        ds = ds.drop_duplicates(dim=dim_names["time"])

    return ds


def _interpolate_generic(
    field: xr.DataArray,
    dim_in: str,
    dim_out: str,
    method: str = "additive",
    drop_coords: Sequence[str] | None = None,
    pad_end: bool = False,
) -> xr.DataArray:
    """
    Generic interpolation along one horizontal dimension.

    Parameters
    ----------
    field : xr.DataArray
        Input array to interpolate.
    dim_in : str
        Dimension along which to interpolate (e.g., "xi_rho").
    dim_out : str
        New dimension name after interpolation (e.g., "xi_u").
    method : str, default "additive"
        Interpolation method:
        - "additive": average adjacent points
        - "multiplicative": multiply adjacent points (useful for masks)
    drop_coords : Sequence[str] or None, optional
        Coordinate variables to drop (e.g., ["lat_rho", "lon_rho"]).
    pad_end : bool, default False
        Whether to pad the last point with NaN (useful when interpolating back to rho grid).

    Returns
    -------
    xr.DataArray
        Interpolated array with dimension `dim_out`.
    """
    if not isinstance(field, xr.DataArray):
        raise TypeError(
            "_interpolate_generic expects an xarray.DataArray, "
            f"got {type(field).__name__}"
        )

    if drop_coords:
        for coord in drop_coords:
            if coord in field.coords:
                field = field.drop_vars(coord)

    if method == "additive":
        interp = 0.5 * (field + field.shift(**{dim_in: 1}))
    elif method == "multiplicative":
        interp = field * field.shift(**{dim_in: 1})
    else:
        raise NotImplementedError(f"Unsupported method '{method}' specified.")

    if pad_end:
        pad_shape = {d: field.sizes[d] for d in field.dims}
        pad_shape[dim_in] = 1
        pad = xr.DataArray(
            np.nan * np.ones(tuple(pad_shape[d] for d in field.dims)),
            dims=field.dims,
        )
        interp = xr.concat([interp, pad], dim=dim_in)
    else:
        interp = interp.isel({dim_in: slice(1, None)})

    interp = interp.swap_dims({dim_in: dim_out})

    return interp


def interpolate_from_rho_to_u(
    field: xr.DataArray, method: str = "additive"
) -> xr.DataArray:
    """Interpolate a field from rho points to u points (xi direction)."""
    return _interpolate_generic(
        field,
        dim_in="xi_rho",
        dim_out="xi_u",
        method=method,
        drop_coords=["lat_rho", "lon_rho", "eta_rho", "xi_rho"],
    )


def interpolate_from_rho_to_v(
    field: xr.DataArray, method: str = "additive"
) -> xr.DataArray:
    """Interpolate a field from rho points to v points (eta direction)."""
    return _interpolate_generic(
        field,
        dim_in="eta_rho",
        dim_out="eta_v",
        method=method,
        drop_coords=["lat_rho", "lon_rho", "eta_rho", "xi_rho"],
    )


def interpolate_from_u_to_rho(
    field: xr.DataArray, method: str = "additive"
) -> xr.DataArray:
    """Interpolate a field from u points back to rho points (xi direction)."""
    return _interpolate_generic(
        field,
        dim_in="xi_u",
        dim_out="xi_rho",
        method=method,
        drop_coords=["lat_u", "lon_u", "eta_rho", "xi_u"],
        pad_end=True,
    )


def interpolate_from_v_to_rho(
    field: xr.DataArray, method: str = "additive"
) -> xr.DataArray:
    """Interpolate a field from v points back to rho points (eta direction)."""
    return _interpolate_generic(
        field,
        dim_in="eta_v",
        dim_out="eta_rho",
        method=method,
        drop_coords=["lat_v", "lon_v", "eta_v", "xi_rho"],
        pad_end=True,
    )


def average_angle(
    angle: xr.DataArray, average: Callable[[xr.DataArray], xr.DataArray]
) -> xr.DataArray:
    """Apply a linear averaging operator to an angle field without breaking at ±π.

    On a grid whose xi axis points close to west, the angle field holds values on
    both sides of ±π, and a plain average of 179° and -179° gives 0° instead of
    180°. When the field spans more than π, this averages the unit vector
    (cos, sin) and returns its direction. Otherwise it averages the angles
    directly, giving exactly the values a plain average gives.

    Parameters
    ----------
    angle : xr.DataArray
        Angle field in radians.
    average : Callable[[xr.DataArray], xr.DataArray]
        A linear averaging operator, such as ``interpolate_from_rho_to_u``.

    Returns
    -------
    xr.DataArray
        The averaged angle field in radians.
    """
    if float(angle.max() - angle.min()) <= np.pi:
        return average(angle)
    return np.arctan2(average(np.sin(angle)), average(np.cos(angle)))


def rotate_velocities(
    u: xr.DataArray,
    v: xr.DataArray,
    angle: xr.DataArray,
    interpolate_before: bool = False,
    interpolate_after: bool = False,
) -> tuple[xr.DataArray, xr.DataArray]:
    """
    Rotate horizontal velocity components to align with a rotated grid.

    This function rotates zonal (u) and meridional (v) velocity components
    using a grid angle field. It can be used to:

    1. Rotate model velocities from the ROMS model grid to a lat-lon reference frame.
    2. Rotate lat-lon velocities onto the ROMS model grid.

    Optionally, velocities can be interpolated between staggered C-grid
    locations (u-, v-, and rho-points) before and/or after rotation.

    Parameters
    ----------
    u : xarray.DataArray
        Zonal (east-west) velocity component defined on u-points.
    v : xarray.DataArray
        Meridional (north-south) velocity component defined on v-points.
    angle : xarray.DataArray
        Grid orientation angle in radians, defined at rho-points. This is the
        ROMS grid angle: the angle between the model xi-direction and true east.
        Positive values indicate that the model grid is rotated counterclockwise
        relative to east (which is mathematically equivalent to rotating velocity
        vectors clockwise).
        The rotation transforms velocity components between earth-relative
        (east/north) and grid-relative (xi/eta) coordinates. To reverse the
        transformation (e.g., model → lat-lon), provide ``-angle``.
    interpolate_before : bool, optional
        If True, interpolate ``u`` and ``v`` to rho-points before rotation.
        Default is False.
    interpolate_after : bool, optional
        If True, interpolate the rotated velocities back to u- and v-points
        after rotation. Default is True.

    Returns
    -------
    u_rot, v_rot : tuple of xarray.DataArray
        Rotated velocity components. If ``interpolate_after`` is True, ``u_rot``
        is defined on u-points and ``v_rot`` on v-points; otherwise, both are
        defined at rho-points.

    Notes
    -----
    The rotation follows the standard ROMS convention:
    - ``u_rot =  u * cos(angle) + v * sin(angle)``
    - ``v_rot =  v * cos(angle) - u * sin(angle)``
    This function is versatile and can be used for both directions of rotation:
    - Lat-lon → model grid: provide the grid angle.
    - Model grid → lat-lon: provide the negative of the grid angle.
    """
    # Interpolate to rho-points
    if interpolate_before:
        u = interpolate_from_u_to_rho(u)
        v = interpolate_from_v_to_rho(v)

    # Rotate velocities to grid orientation
    u_rot = u * np.cos(angle) + v * np.sin(angle)
    v_rot = v * np.cos(angle) - u * np.sin(angle)

    # Interpolate to u- and v-points
    if interpolate_after:
        u_rot = interpolate_from_rho_to_u(u_rot)
        v_rot = interpolate_from_rho_to_v(v_rot)

    return u_rot, v_rot


def transpose_dimensions(da: xr.DataArray) -> xr.DataArray:
    """Transpose the dimensions of an xarray.DataArray to ensure that 'time', any
    dimension starting with 's_', 'eta_', and 'xi_' are ordered first, followed by the
    remaining dimensions in their original order.

    Parameters
    ----------
    da : xarray.DataArray
        The input DataArray whose dimensions are to be reordered.

    Returns
    -------
    xarray.DataArray
        The DataArray with dimensions reordered so that 'time', 's_*', 'depth', 'eta_*',
        and 'xi_*' are first, in that order, if they exist.
    """
    # List of preferred dimension patterns
    preferred_order = ["time", "s_", "depth", "eta_", "xi_"]

    # Get the existing dimensions in the DataArray
    dims = list(da.dims)

    # Collect dimensions that match any of the preferred patterns
    matched_dims = []
    for pattern in preferred_order:
        # Find dimensions that start with the pattern
        matched_dims += [dim for dim in dims if dim.startswith(pattern)]

    # Create a new order: first the matched dimensions, then the rest
    remaining_dims = [dim for dim in dims if dim not in matched_dims]
    new_order = matched_dims + remaining_dims

    # Transpose the DataArray to the new order
    transposed_da = da.transpose(*new_order)

    return transposed_da


def _format_elapsed(seconds: float) -> str:
    """Format a duration as e.g. ``"17m 46.2s"`` or ``"8.1s"`` (no minutes)."""
    minutes, secs = divmod(seconds, 60)
    if minutes:
        return f"{int(minutes)}m {secs:.1f}s"
    return f"{secs:.1f}s"


def save_datasets(
    dataset_list,
    output_filenames,
    use_dask=False,
    verbose=True,
    format: NetCDFFormat = DEFAULT_NETCDF_FORMAT,
    serialize_dask: bool = False,
    show_progress: bool = True,
    convention: Convention = "ucla",
):
    """Save the list of datasets to NetCDF files.

    Parameters
    ----------
    dataset_list : list
        List of datasets to be saved.
    output_filenames : list
        List of filenames for the output files.
    use_dask : bool, optional
        Whether to use Dask diagnostics (e.g., progress bars) when saving the datasets, by default False.
        The progress bar itself is only shown when ``serialize_dask`` resolves to ``False``; see that
        parameter below for why it's skipped otherwise.
    verbose : bool, optional
        Whether to log information about the files being written. If True, logs the output filenames.
        Defaults to True.
    format : {"NETCDF4", "NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"}, optional
        NetCDF file format passed to ``xarray.save_mfdataset``. Defaults to ``"NETCDF4"``.
    serialize_dask : bool, optional
        Only meaningful when ``use_dask=True``. Defaults to ``False`` -- the
        ordinary concurrent write. Controls how any dataset in ``dataset_list``
        that's still lazy gets computed/written:

        - ``True``: force the actual ``xarray.save_mfdataset`` call onto
          dask's ``"synchronous"`` scheduler -- every remaining lazy read and every
          write happens one task at a time, in this one thread -- while boosting
          BLAS/numba to every visible core for the same call, so that one-at-a-time
          execution still uses the whole machine rather than one core. This is the
          **legacy-PyESPER** protection (see
          :func:`serialize_dask_and_boost_threads`): safe regardless of how
          memory-hungry a single chunk's own computation is, since peak memory is
          bounded by ONE chunk's own footprint, never multiplied by the ambient
          worker count, and no concurrent netCDF4/HDF5 library calls can race each
          other either. Nothing turns this on automatically any more -- it runs
          only on explicit request (a manual low-memory / troubleshooting tool).
        - ``False``: no intervention at all -- ``xarray.save_mfdataset`` runs under
          whatever the ambient dask scheduler/thread configuration already is
          (typically several concurrent workers). This is the normal path: plain
          regrid-only forcing has always been saved this way, and ESPER sources
          are saved this way too -- PyESPER's own kernel lock keeps its chunks
          one-at-a-time and its memory budgeted while every other task in the
          graph runs concurrently. (Historically a pre-lock PyESPER could not be
          run like this: its chunks' concurrent memory cost exhausted a 251 GB
          machine, confirmed via a kernel OOM-kill log -- the reason the
          serialized option exists.)

    show_progress : bool, optional
        Only meaningful when ``use_dask=True`` and ``serialize_dask`` is False
        (the serialized write never draws a bar). Defaults to True. Pass False
        for a source whose chunks are few, large and uneven -- an ESPER/PyESPER
        write -- where the dask bar is misleading and collides with the source's
        own per-chunk prints. Purely cosmetic: it decides whether a bar is drawn,
        never how the write is scheduled.
    convention : {"ucla", "myroms"}, optional
        ROMS convention of the files. For ``"myroms"``, the ``abs_time`` and ``month``
        coordinates are dropped: myroms takes the first 1-D variable whose name
        contains "time" as the time record of a file, so ``abs_time`` would hide the
        ``cycle_length`` of a climatology. Defaults to ``"ucla"``.

    Returns
    -------
    List[Path]
        A list of Path objects for the filenames that were saved.
    """

    def _patch_1d_encodings(dataset_list: list[xr.Dataset]) -> None:
        """Replaces problematic encodings in 1D variables.

        ROMS' Fortran-based tools fail with certain encoding types that are common
        in roms-tools' exported 1D vars (e.g. `abs_time`, `river_name`). This function
        replaces int64 -> int32 (for true integers), int64 -> float64
        (for non-integer vars encoded as int64 on disk), and NC_STRING -> char.

        Parameters
        ----------
        dataset_list: list[xr.Dataset]
            List of datasets to be saved

        """
        for ds in dataset_list:
            for name in ds.variables:
                da = ds[name]
                if da.ndim != 1:
                    continue

                enc_var = xr.conventions.encode_cf_variable(da.variable, name=name)
                enc_dtype = enc_var.dtype

                # NC_STRING → fixed-width char
                if enc_dtype.kind in ("O", "U", "S"):
                    da.encoding["dtype"] = "S1"
                    continue

                # NC_INT64 → int32 for true integers; float64 otherwise
                if enc_dtype == np.int64:
                    if da.dtype.kind in ("i", "u"):
                        da.encoding["dtype"] = "int32"
                    else:
                        da.encoding["dtype"] = "float64"

    validate_convention(convention)
    if convention == "myroms":
        dataset_list = [
            ds.drop_vars(["abs_time", "month"], errors="ignore") for ds in dataset_list
        ]

    saved_filenames: list[Path] = []
    _patch_1d_encodings(dataset_list)

    output_filenames = [f"{filename}.nc" for filename in output_filenames]

    def _file_state(path: str) -> tuple[int, int, int] | None:
        try:
            st = os.stat(path)
        except FileNotFoundError:
            return None
        return (st.st_ino, st.st_mtime_ns, st.st_size)

    def _save_mfdataset() -> None:
        """Write ``dataset_list``, removing the files this write touched if it fails.

        ``save_mfdataset`` creates every file before the one compute that fills them,
        so an error raised by that compute (e.g. a NaN at an ocean point, see
        :func:`~roms_tools.setup.utils.fill_nans_over_land`) would otherwise leave
        partly written files that look finished. Files the write never touched are
        left alone.
        """
        before = {f: _file_state(f) for f in output_filenames}
        try:
            xr.save_mfdataset(
                dataset_list,
                output_filenames,
                format=format,
                engine=NETCDF_WRITE_ENGINE,
            )
        except BaseException:
            for f in output_filenames:
                if _file_state(f) != before[f]:
                    Path(f).unlink(missing_ok=True)
            raise

    if verbose:
        logging.info(
            "Writing the following NetCDF files:\n%s", "\n".join(output_filenames)
        )

    if use_dask:
        # `save_mfdataset` both finishes computing whatever's still lazy in
        # `dataset_list` (e.g. any not-yet-materialised source regrid) AND writes
        # the result to `output_filenames`, in one `.store(compute=True)` call.
        # Under the ambient threaded scheduler, that means several dask workers
        # run concurrently -- fine for an ordinary (regrid-only) per-chunk memory
        # cost, but dangerous for a high-memory source; see
        # `serialize_dask_and_boost_threads`'s docstring for the full mechanism
        # and the confirmed real-world failures (a kernel OOM-kill, and a
        # separate netCDF4-lock hang) this guards against.
        #
        # A dask `ProgressBar` is skipped when `serialize_dask` forces the
        # synchronous scheduler, and independently whenever `show_progress` is
        # False. Both cases are the same pathology: with only a handful of large,
        # uneven-duration chunks (e.g. one PyESPER call per chunk, tens of
        # seconds each), the percentage barely moves for minutes at a time then
        # jumps -- and the bar's background redraw interleaves with each chunk's
        # own print()s on the same terminal line, garbling both. It looks broken
        # rather than informative.
        #
        # That chunk profile comes from the *source*, not from the scheduler, so
        # it shows up on the ordinary concurrent write too -- which is why
        # `show_progress` exists rather than this keying off `serialize_dask`
        # alone. Callers that know they are writing such a source pass
        # `show_progress=False` (see `BoundaryForcingSource.save` /
        # `InitialConditions.save`, which key it off `_is_esper_source`); the
        # per-chunk progress is already visible via whatever the source itself
        # prints, e.g. PyESPER's "PyESPER_NN took ... to run".
        #
        # Left on for every ordinary regrid-backed write, where many small,
        # evenly-sized chunks make the dask bar an accurate, useful signal. Note
        # this only decides whether to *draw* a bar -- it never influences how
        # the write is scheduled.
        if serialize_dask:
            if verbose:
                logging.info("Writing NetCDF file(s)...")
            _start = time.perf_counter()
            with serialize_dask_and_boost_threads(serialize_dask):
                _save_mfdataset()
            if verbose:
                logging.info(
                    "Finished writing NetCDF file(s) in %s",
                    _format_elapsed(time.perf_counter() - _start),
                )
        elif show_progress:
            from dask.diagnostics import ProgressBar

            with ProgressBar():
                _save_mfdataset()
        else:
            _save_mfdataset()
    else:
        _save_mfdataset()

    saved_filenames.extend(Path(f) for f in output_filenames)

    return saved_filenames


def generate_coordinate_range(min_val: float, max_val: float, resolution: float):
    """Generate an array of target coordinates (e.g., latitude or longitude) within a
    specified range, with a resolution that is rounded to the nearest value of the form
    `1/n` (or integer).

    This method generates an array of target coordinates between the provided `min_val` and `max_val`
    values, ensuring that both `min_val` and `max_val` are included in the resulting range. The resolution
    is rounded to the nearest fraction of the form `1/n` or an integer, based on the input.

    Parameters
    ----------
    min_val : float
        The minimum value (in degrees) of the coordinate range (inclusive).

    max_val : float
        The maximum value (in degrees) of the coordinate range (inclusive).

    resolution : float
        The spacing (in degrees) between each coordinate in the array. The resolution will
        be rounded to the nearest value of the form `1/n` or an integer, depending on the size
        of the resolution value.

    Returns
    -------
    numpy.ndarray
        An array of target coordinates generated from the specified range, with the resolution
        rounded to a suitable fraction (e.g., `1/n`) or integer, depending on the input resolution.
    """
    # Find the closest fraction of the form 1/n or integer to match the resolution
    resolution_rounded = None
    min_diff = float("inf")  # Initialize the minimum difference as infinity

    # Search for the best fraction or integer approximation to the resolution
    for n in range(1, 1000):  # Try fractions 1/n, where n ranges from 1 to 999
        if resolution <= 1:
            fraction = (
                1 / n
            )  # For small resolutions (<= 1), consider fractions of the form 1/n
        else:
            fraction = n  # For larger resolutions (>1), consider integers (n)

        diff = abs(
            fraction - resolution
        )  # Calculate the difference between the fraction and the resolution

        if diff < min_diff:  # If the current fraction is a better approximation
            min_diff = diff
            resolution_rounded = fraction  # Update the best fraction (or integer) found

    # Adjust the start and end of the range to include integer values
    start_int = np.floor(min_val)  # Round the minimum value down to the nearest integer
    end_int = np.ceil(max_val)  # Round the maximum value up to the nearest integer

    # Generate the array of target coordinates, including both the min and max values
    target = np.arange(start_int, end_int + resolution_rounded, resolution_rounded)

    # Truncate any values that exceed max (including small floating point errors)
    target = target[target <= end_int + 1e-10]

    return target.astype(np.float32)


def generate_focused_coordinate_range(
    center: float,
    sc: float,
    min_val: float,
    max_val: float,
    N: int,
    stretch_factor: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate an array of target coordinates within [min_val, max_val] with two.

    resolution zones: a higher resolution region centered near `center` ± stretch_factor
    * `sc`, and coarser resolution outside.

    Parameters
    ----------
    min_val : float
        Minimum coordinate value (inclusive).
        Units: degrees or meters.
    max_val : float
        Maximum coordinate value (inclusive).
        Units: degrees or meters.
    center : float
        Coordinate around which to increase resolution.
        Units: degrees or meters.
    sc : float
        Width controlling the size of the high-resolution region.
        If 0, treated as a small default to avoid zero-width window.
        Units: degrees or meters.
    N : int
        Number of desired coordinate points.
    stretch_factor : float, default 3.0
        Multiplier for `sc` to define the width of the high-resolution window.

    Returns
    -------
    tuple of np.ndarray
        Tuple of two arrays:
        - centers: cell centers.
        - faces: cell faces.

    Notes
    -----
    - About 20% of the faces are placed in the high-resolution region.
    - Remaining faces are split evenly in the coarse resolution regions
    - Faces and centers are returned sorted and unique.
    """
    # Define the bounds of the high-res region
    if sc == 0.0:
        sc = 1
    low_bound = max(center - stretch_factor * sc, min_val)
    high_bound = min(center + stretch_factor * sc, max_val)

    # Decide how many points for high and low resolution
    high_res_points = int(N * 0.2)  # 20% of the points in high-res region
    low_res_points = N + 1 - high_res_points * 2  # rest split

    # First coarse region
    first_coarse_res_faces = (
        np.linspace(min_val, low_bound, low_res_points // 2, endpoint=False)
        if low_bound > 0
        else np.array([])
    )
    # High-res region faces (low_bound to high_bound)
    high_res_faces = np.linspace(low_bound, high_bound, high_res_points, endpoint=False)
    # Second coarse region
    second_coarse_res_faces = (
        np.linspace(
            high_bound,
            max_val,
            low_res_points - len(first_coarse_res_faces),
            endpoint=True,
        )
        if high_bound < max_val
        else np.array([])
    )

    faces = np.unique(
        np.concatenate(
            [first_coarse_res_faces, high_res_faces, second_coarse_res_faces]
        )
    )
    centers = (faces[:-1] + faces[1:]) / 2

    return centers, faces


def remove_edge_nans(
    field: xr.DataArray, xdim: str, layer_depth: xr.DataArray | None = None
) -> tuple[xr.DataArray, xr.DataArray | None]:
    """Remove NaN-only slices at the edges of a specified dimension.

    This function trims leading and trailing slices along the specified `xdim` where all values
    are NaN. It assumes that the data has only one other relevant dimension (typically depth).
    If `layer_depth` is provided, it is used instead of `field` to determine which slices are NaN-only.

    Parameters
    ----------
    field : xr.DataArray
        Input array to trim. May contain NaNs at the edges along `xdim`.
    xdim : str
        The dimension along which to remove NaN-only slices.
    layer_depth : xr.DataArray, optional
        Optional array to evaluate NaN positions. If not provided, `field` is used instead.

    Returns
    -------
    field : xr.DataArray
        Trimmed `field`, with leading and trailing NaN-only slices removed along `xdim`.
    layer_depth : xr.DataArray or None
        Trimmed `layer_depth`, if provided. Otherwise, returns None.

    Raises
    ------
    ValueError
        If `field` has more than one additional dimension besides `xdim`.

    Notes
    -----
    - If `xdim` is not in `field.dims`, no trimming is performed.
    - This is typically used for visualizing or extracting clean sections from 2D slices
      (e.g., vertical sections) that have NaNs at the spatial boundaries.
    """
    if xdim in field.dims:
        other_dims = [dim for dim in field.dims if dim != xdim]
        if len(other_dims) == 0:
            if layer_depth is not None:
                nan_mask = layer_depth.isnull()
            else:
                nan_mask = field.isnull()

        elif len(other_dims) == 1:
            depth_dim = other_dims[0]

            if layer_depth is not None:
                if depth_dim in layer_depth.dims:
                    nan_mask = layer_depth.isnull().sum(dim=depth_dim)
                else:
                    nan_mask = layer_depth.isnull()
            else:
                N = field.sizes[depth_dim]
                nan_mask = field.isnull().sum(dim=depth_dim) == N

        else:
            raise ValueError(
                f"Cannot trim along dimension '{xdim}': expected at most one other dimension, "
                f"but got {len(other_dims)} ({other_dims})."
            )

        valid_indices = np.where(nan_mask.values == 0)[0]

        if len(valid_indices) > 0:
            first_valid = valid_indices[0]
            last_valid = valid_indices[-1]
            field = field.isel({xdim: slice(first_valid, last_valid + 1)})
            if layer_depth is not None:
                layer_depth = layer_depth.isel(
                    {xdim: slice(first_valid, last_valid + 1)}
                )

    return field, layer_depth


def has_dask() -> bool:
    """Determine if the Dask package is installed.

    Returns
    -------
    bool
        `True` if package is found, `False` otherwise.

    """
    return find_spec("dask") is not None


def has_gcsfs() -> bool:
    """Determine if the GCSFS package is installed.

    Returns
    -------
    bool
        `True` if package is found, `False` otherwise.

    """
    return find_spec("gcsfs") is not None


def has_s3fs() -> bool:
    """Determine if the s3fs package is installed.

    Returns
    -------
    bool
        `True` if package is found, `False` otherwise.

    """
    return find_spec("s3fs") is not None


def has_copernicus() -> bool:
    """Determine if the Copernicus Marine Toolkit package is installed.

    Returns
    -------
    bool
        `True` if package is found, `False` otherwise.

    """
    return find_spec("copernicusmarine") is not None


def normalize_longitude(lon: float, straddle: bool) -> float:
    """Normalize longitude to the appropriate range depending on whether the grid
    straddles the dateline.

    Parameters
    ----------
    lon : float
        Longitude in degrees (can be any value, including multiples of 360 or negative values).
    straddle : bool
        Whether the grid straddles the dateline. If True, output will be in (-180, 180];
        if False, output will be in [0, 360).
    Returns
    -------
    float
        Normalized longitude.
    """
    lon = lon % 360
    if straddle:
        return lon - 360 if lon > 180 else lon
    else:
        return lon + 360 if lon < 0 else lon


def infer_nominal_horizontal_resolution(
    grid_ds: xr.Dataset, lat: float | None = None
) -> float:
    """Estimate the nominal horizontal resolution of the ROMS grid in degrees at a
    specified latitude.

    This function calculates the average horizontal grid spacing (based on `pm` and `pn`),
    then converts that spacing from meters to degrees longitude, accounting for Earth's curvature
    and the cosine of the latitude.

    Parameters
    ----------
    grid_ds : xr.Dataset
        ROMS grid dataset containing `pm`, `pn`, and `lat_rho` coordinates.
    lat : float, optional
        Latitude (in degrees) at which to estimate resolution. If None, the average latitude
        over the grid is used.

    Returns
    -------
    float
        Estimated nominal horizontal resolution in degrees longitude.
    """
    if lat is None:
        # Use center of the domain in latitude
        lat = float((grid_ds.lat_rho.max() + grid_ds.lat_rho.min()) / 2)

    lat_rad = np.deg2rad(lat)

    # Mean grid spacing in meters (pm and pn are in 1/m)
    resolution_in_m = ((1 / grid_ds.pm).mean() + (1 / grid_ds.pn).mean()) / 2

    # Meters per degree at the equator
    meters_per_degree = 2 * np.pi * R_EARTH / 360

    # Adjust resolution to degrees longitude at the specified latitude
    resolution_in_degrees = resolution_in_m / (meters_per_degree * np.cos(lat_rad))

    return float(resolution_in_degrees)


def get_pkg_error_msg(purpose: str, package_name: str, option_name: str) -> str:
    """Generate an error message indicating how to install an optional dependency.

    Parameters
    ----------
    purpose : str
        Description of the feature the package enables.
    package_name : str
        The package name
    option_name : str
        The optional dependency containing the package

    Returns
    -------
    str
        The formatted error message
    """
    return textwrap.dedent(f"""\
        To use {purpose}, {package_name} is required but not installed. Install it with:
          • `pip install roms-tools[{option_name}]` or
          • `pip install {package_name}` or
          • `conda install {package_name}`
        Alternatively, install `roms-tools` with conda to include all dependencies.""")


def wrap_longitudes(
    ds: xr.Dataset,
    straddle: bool,
    lon_names: Sequence[str] = ("lon_rho", "lon_u", "lon_v"),
) -> xr.Dataset:
    """
    Safely adjust longitude coordinates for datasets that may or may not cross
    the dateline. Only modifies longitude-like coordinates that are present.

    Parameters
    ----------
    ds : xr.Dataset
        Dataset containing longitude coordinates (e.g., lon_rho, lon_u, lon_v).
    straddle : bool
        - True: force longitudes into [-180, 180]
        - False: force longitudes into [0, 360]
    lon_names : Sequence[str], optional
        Names of the longitude coordinates to adjust; names not present in ``ds``
        are skipped. Defaults to ``("lon_rho", "lon_u", "lon_v")``.

    Returns
    -------
    xr.Dataset
        A new dataset with adjusted longitude coordinates.
    """
    for lon_name in lon_names:
        if lon_name not in ds.coords:
            continue  # skip missing coordinate

        lon = ds.coords[lon_name]

        if straddle:
            # wrap into [-180, 180]
            lon_wrapped = xr.where(lon > 180, lon - 360, lon)
        else:
            # wrap into [0, 360]
            lon_wrapped = xr.where(lon < 0, lon + 360, lon)

        # preserve attributes
        lon_wrapped.attrs = lon.attrs.copy()

        # reassign explicitly as a coordinate
        ds = ds.assign_coords({lon_name: lon_wrapped})

    return ds


def interpolate_from_climatology(
    field: xr.DataArray | xr.Dataset,
    time_dim: str,
    time_coord: str,
    time: xr.DataArray | pd.DatetimeIndex,
    interp_chunk_size: int | None = None,
) -> xr.DataArray | xr.Dataset:
    """Interpolates a climatological field to specified time points.

    This function interpolates the input `field` based on `day_of_year` values
    extracted from the provided `time` points. If `field` is an `xarray.Dataset`,
    interpolation is applied to all its data variables individually.

    Parameters
    ----------
    field : xarray.DataArray or xarray.Dataset
        The input field to be interpolated.
        - If `field` is an `xarray.DataArray`, it must have a time dimension identified by `time_dim_name`.
        - If `field` is an `xarray.Dataset`, all variables within the dataset are interpolated along `time_dim_name`.
        The time dimension is assumed to represent `day_of_year` for climatological purposes.
    time_dim : str
        The name of the time dimension in `field`.
    time_coord : str
        The name of the time coordinate in `field`.
    time : xarray.DataArray or pandas.DatetimeIndex
        The target time points for interpolation. These are internally converted to `day_of_year`
        before performing interpolation.
    interp_chunk_size : int, optional
        If given, the temporal interpolation is performed in blocks of this many
        target time steps and concatenated, so the interpolated time axis stays
        chunked (bounded memory, cheap time-slicing) instead of being produced as a
        single large chunk. Defaults to None (a single interpolation call).

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        The interpolated field, maintaining the same type (`xarray.DataArray` or `xarray.Dataset`)
        but aligned to the specified `time` values.

    Notes
    -----
    - This function assumes that `field` represents a climatological dataset, where time is expressed as `day_of_year` (1-365).
    - The `time` input is automatically converted to `day_of_year`, so manual conversion is not required before calling this function.
    """

    def np_times_to_fractional_days(
        np_times: np.ndarray | pd.DatetimeIndex | np.datetime64 | pd.Timestamp,
    ) -> np.ndarray:
        """Convert datetime(s) to fractional day-of-year values."""
        pd_times = pd.to_datetime(np_times)

        # scalar input -> make it a 1-element array
        if np.isscalar(pd_times):
            pd_times = np.array([pd_times])

        fractional_days = pd_times.dayofyear + (
            pd_times.hour / 24 + pd_times.minute / 1440 + pd_times.second / 86400
        )
        return (
            fractional_days.values
            if hasattr(fractional_days, "values")
            else np.array(fractional_days)
        )

    def interpolate_single_field(data_array: xr.DataArray) -> xr.DataArray:
        if isinstance(time, xr.DataArray):
            day_of_year = time.dt.dayofyear
        else:
            day_of_year = np_times_to_fractional_days(time)

        data_array_interpolated = interpolate_cyclic_time(
            data_array,
            time_dim,
            time_coord,
            day_of_year,
            interp_chunk_size=interp_chunk_size,
        )

        # expand dims if single element
        if day_of_year.size == 1:
            data_array_interpolated = data_array_interpolated.expand_dims({time_dim: 1})
        return data_array_interpolated

    if isinstance(field, xr.DataArray):
        return interpolate_single_field(field)
    elif isinstance(field, xr.Dataset):
        interpolated_data_vars = {
            var: interpolate_single_field(data_array)
            for var, data_array in field.data_vars.items()
        }
        return xr.Dataset(interpolated_data_vars, attrs=field.attrs)

    else:
        raise TypeError("Input 'field' must be an xarray.DataArray or xarray.Dataset.")


def _interpolate_in_time_blocks(
    source: xr.DataArray,
    time_dim: str,
    targets: np.ndarray | xr.DataArray,
    block_size: int,
) -> xr.DataArray:
    """Interpolate ``source`` onto ``targets`` along ``time_dim`` in blocks.

    Interpolating the target axis block-by-block (rather than in a single
    ``.interp`` call) keeps each block a separate dask task, so the interpolated
    time axis stays chunked. This bounds peak memory for long target axes and makes
    slicing a few time steps cheap, at the cost of a larger task graph. The result is
    identical to a single ``.interp`` call; only the chunking differs.

    Parameters
    ----------
    source : xarray.DataArray
        The field to interpolate; its ``time_dim`` must be a single chunk.
    time_dim : str
        Name of the dimension in ``source`` being interpolated.
    targets : numpy.ndarray or xarray.DataArray
        The 1-D target coordinate values to interpolate onto.
    block_size : int
        Number of target steps per block.

    Returns
    -------
    xarray.DataArray
        ``source`` interpolated onto ``targets``, chunked along the target axis.
    """
    if isinstance(targets, xr.DataArray):
        concat_dim = targets.dims[0]
        n = targets.sizes[concat_dim]
        blocks = (
            targets.isel({concat_dim: slice(i, i + block_size)})
            for i in range(0, n, block_size)
        )
    else:
        # An ndarray target keeps the source dimension name on the output.
        concat_dim = time_dim
        targets = np.atleast_1d(np.asarray(targets))
        n = targets.shape[0]
        blocks = (targets[i : i + block_size] for i in range(0, n, block_size))

    pieces = [source.interp(**{time_dim: block}, method="linear") for block in blocks]
    return xr.concat(pieces, dim=concat_dim)


def interpolate_cyclic_time(
    data_array: xr.DataArray,
    time_dim: str,
    time_coord: str,
    day_of_year: int | float | np.ndarray | xr.DataArray | Sequence[int | float],
    interp_chunk_size: int | None = None,
) -> xr.DataArray:
    """Interpolates a DataArray cyclically across the start and end of the year.

    This function extends the data cyclically by appending the last time step
    (shifted back by one year) at the beginning and the first time step
    (shifted forward by one year) at the end. It then performs linear interpolation
    to match the specified `day_of_year` values.

    Parameters
    ----------
    data_array : xr.DataArray
        The input data array containing a time-like dimension.
    time_dim : str
        The name of the time dimension in the dataset.
    time_coord : str
        The name of the time coordinate in the dataset.
    day_of_year : Union[int, float, np.ndarray, xr.DataArray, Sequence[Union[int, float]]]
        The target day(s) of the year for interpolation. This can be:
        - A single integer or float representing the day of the year.
        - A NumPy array or xarray DataArray containing multiple days.
        - A list or tuple of integers or floats for multiple target days.

    Returns
    -------
    xr.DataArray
        The interpolated DataArray, ensuring cyclic continuity across year boundaries.

    Notes
    -----
    - This function is useful for interpolating climatological data, where the time axis
      represents a repeating annual cycle.
    - The `day_of_year` values should be within the range [1, 365] or [1, 366] for leap years.
    """
    # Concatenate across the beginning and end of the year
    time_concat = xr.concat(
        [
            data_array[time_coord][-1] - 365.25,  # Shift last time backward
            data_array[time_coord],
            data_array[time_coord][0] + 365.25,  # Shift first time forward
        ],
        dim=time_dim,
    )

    data_array_concat = xr.concat(
        [
            data_array.isel(**{time_dim: -1}),  # Append last value at the beginning
            data_array,
            data_array.isel(**{time_dim: 0}),  # Append first value at the end
        ],
        dim=time_dim,
    )
    data_array_concat[time_dim] = time_concat
    # Interpolate in float64: xarray >= 2026.12 keeps float32 through ``interp``
    # (earlier versions upcast), which changes results by float32 rounding.
    data_array_concat = data_array_concat.astype(np.float64, copy=False)

    # A single interpolation call emits the interpolated axis as one dask chunk, which
    # for a long target axis materialises one large (N, ...) block. When a chunk size
    # is given and the target is longer than one block, interpolate the target in
    # blocks instead so the axis stays chunked. Short/scalar targets fall through to a
    # single call, which is behaviour-identical and avoids edge cases.
    n_targets = getattr(day_of_year, "size", None) or np.size(day_of_year)
    if interp_chunk_size is not None and n_targets > interp_chunk_size:
        return _interpolate_in_time_blocks(
            data_array_concat, time_dim, day_of_year, interp_chunk_size
        )

    return data_array_concat.interp(**{time_dim: day_of_year}, method="linear")
