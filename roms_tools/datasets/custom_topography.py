import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import pandas as pd
import xarray as xr

from roms_tools.datasets.lat_lon_datasets import (
    _DEFAULT_LAT_LON_LATERAL_CHUNK,
    DEFAULT_NR_BUFFER_POINTS,
    LatLonDataset,
)
from roms_tools.utils import wrap_longitudes

CUSTOM_TOPOGRAPHY_VARIABLES = ("lat", "lon", "z")
CSV_SUFFIXES = (".csv",)
NETCDF_SUFFIXES = (".nc", ".nc4", ".netcdf")

# Plausible elevation range in meters (Challenger Deep ~ -10,935 m, Everest ~ 8,849 m)
Z_MIN = -11100.0
Z_MAX = 9000.0

# A common no-data marker that lies inside [Z_MIN, Z_MAX]. More than
# NODATA_MAX_POINTS points at exactly this value are taken to be land or missing
# data marked with it, not real depths, and raise an error.
NODATA_MARKER = -9999.0
NODATA_MAX_POINTS = 5

# Number of example points named in the error for repeated (lat, lon) pairs
N_DUPLICATE_EXAMPLES = 5


@dataclass(kw_only=True)
class CustomTopographyDataset(LatLonDataset):
    """Topography from a user file whose points form a complete regular lat/lon grid.

    The data is handed over through ``ds_loader_fn`` by
    :func:`load_custom_topography`: lazily opened for a NetCDF file with ``z`` on
    1-D ``lat`` and ``lon``, so that only the subdomain is read, and in memory
    otherwise. ``z`` is checked, and cells without data (NaN ``z``) are masked
    for lateral filling as for EMOD data, when :meth:`choose_subdomain` selects
    the subdomain.
    """

    _default_lateral_dask_chunk: ClassVar[int] = _DEFAULT_LAT_LON_LATERAL_CHUNK

    var_names: dict[str, str] = field(default_factory=lambda: {"topo": "z"})
    dim_names: dict[str, str] = field(
        default_factory=lambda: {"longitude": "lon", "latitude": "lat"}
    )
    # Set by choose_subdomain, from the cells without data in the subdomain
    needs_lateral_fill: bool = field(default=False, init=False)

    def choose_subdomain(
        self,
        target_coords: dict[str, Any],
        buffer_points: int = DEFAULT_NR_BUFFER_POINTS,
        return_copy: bool = False,
        return_coords_only: bool = False,
        verbose: bool = False,
        unchunk_lateral_dims: bool = False,
    ) -> xr.Dataset | LatLonDataset | None:
        """Select the subdomain as other lat/lon datasets do, then read and check ``z``.

        See :meth:`LatLonDataset.choose_subdomain` for the parameters. Unless only
        coordinates are returned, ``z`` in the subdomain is read and checked like
        the whole file in :func:`load_custom_topography`, and cells without data
        are masked (``mask`` is 0 there) and set to be filled laterally.

        Raises
        ------
        ValueError
            If ``z`` in the subdomain is invalid or missing everywhere.
        """
        result = super().choose_subdomain(
            target_coords,
            buffer_points=buffer_points,
            return_copy=return_copy,
            return_coords_only=return_coords_only,
            verbose=verbose,
            unchunk_lateral_dims=unchunk_lateral_dims,
        )
        if not return_coords_only:
            dataset = cast(CustomTopographyDataset, result) if return_copy else self
            dataset._read_and_check_subdomain()
        return result

    def _read_and_check_subdomain(self) -> None:
        """Read ``z`` in the subdomain, check it, and mask cells without data."""
        self.ds = self.ds.load()
        z = self.ds[self.var_names["topo"]]
        missing = np.isnan(z.values)
        if missing.all():
            raise ValueError(
                f"The custom topography file {self.filename} has no valid values in "
                "or around the grid domain (every cell there is missing), so the gaps "
                "cannot be filled."
            )
        # load_custom_topography passes a single path
        path = cast(Path, self.filename)
        _validate_z(path, z.values, where=" in or around the grid domain")
        n_missing = int(missing.sum())
        self.needs_lateral_fill = n_missing > 0
        if n_missing:
            logging.warning(
                f"{n_missing} of {missing.size} cells of the topography file "
                f"{self.filename} in or around the grid domain have no z (NaN); they "
                "are filled laterally from the cells around them before regridding."
            )
            self.ds["mask"] = xr.where(z.isnull(), 0, 1)


@dataclass(frozen=True)
class ScatteredTopography:
    """Topography points from a user file that do not form a regular lat/lon grid.

    Attributes
    ----------
    lat, lon : np.ndarray
        1-D float64 latitudes and longitudes in degrees.
    z : np.ndarray
        1-D float64 elevation in meters (negative below sea level).
    """

    lat: np.ndarray
    lon: np.ndarray
    z: np.ndarray


def _points_dataset(arrays: dict[str, np.ndarray]) -> xr.Dataset:
    """Build the common representation: ``z`` with ``lat``/``lon`` along ``point``."""
    return xr.Dataset(
        {"z": ("point", arrays["z"])},
        coords={"lat": ("point", arrays["lat"]), "lon": ("point", arrays["lon"])},
    )


def _read_csv(path: Path) -> xr.Dataset:
    """Read a CSV with a header row naming ``lat``, ``lon``, ``z`` into points.

    Other columns are ignored, with a log message naming them.
    """
    # utf-8-sig strips a byte-order mark (e.g. from Excel); index_col=False keeps
    # trailing delimiters from turning the first column into the index.
    try:
        df = pd.read_csv(path, engine="c", encoding="utf-8-sig", index_col=False)
    except pd.errors.EmptyDataError as e:
        raise ValueError(f"Topography file {path} is empty.") from e
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in CUSTOM_TOPOGRAPHY_VARIABLES if c not in df.columns]
    if missing:
        raise ValueError(
            f"Topography file {path} has columns {list(df.columns)}, but needs the "
            f"columns {list(CUSTOM_TOPOGRAPHY_VARIABLES)}; missing: {missing}."
        )
    ignored = [c for c in df.columns if c not in CUSTOM_TOPOGRAPHY_VARIABLES]
    if ignored:
        logging.info(
            f"Using the columns {list(CUSTOM_TOPOGRAPHY_VARIABLES)} of {path}; "
            f"ignoring all other columns: {ignored}."
        )
    arrays = {}
    for name in CUSTOM_TOPOGRAPHY_VARIABLES:
        values = pd.to_numeric(df[name], errors="coerce")
        # Blank and "NaN" cells are missing values (dropped later); anything else
        # that is not a number is an error.
        n_bad = int((values.isna() & df[name].notna()).sum())
        if n_bad:
            raise ValueError(
                f"Topography file {path}: '{name}' has {n_bad} non-numeric values."
            )
        arrays[name] = values.to_numpy(dtype=np.float64)
    return _points_dataset(arrays)


def _check_netcdf_variables(path: Path, ds: xr.Dataset) -> None:
    """Check that a NetCDF file has the variables ``lat``, ``lon``, and ``z``."""
    missing = [v for v in CUSTOM_TOPOGRAPHY_VARIABLES if v not in ds.variables]
    if missing:
        raise ValueError(
            f"Topography file {path} has no variable(s) {missing}; it has "
            f"{sorted(map(str, ds.variables))}, but "
            f"{list(CUSTOM_TOPOGRAPHY_VARIABLES)} are expected."
        )


def _check_numeric(path: Path, name: str, da: xr.DataArray) -> None:
    """Check that a NetCDF variable is numeric, from its dtype alone."""
    if not np.issubdtype(da.dtype, np.number):
        raise ValueError(
            f"Topography file {path}: '{name}' must be numeric, but has dtype "
            f"{da.dtype}."
        )


def _open_gridded_netcdf(path: Path) -> xr.Dataset | None:
    """Open a NetCDF file lazily if ``z`` is gridded on 1-D ``lat`` and ``lon``.

    Only the coordinates are read and checked, as :func:`load_custom_topography`
    checks the points of other files; ``z`` stays unread until a subdomain is
    chosen. Longitudes are switched to the convention in which they span less
    longitude and sorted, lazily.

    Parameters
    ----------
    path : Path
        A NetCDF file.

    Returns
    -------
    xr.Dataset | None
        ``z`` on dimensions ``lat`` and ``lon`` with those coordinates; or None,
        with the file closed, if ``z`` is not 2-D on 1-D ``lat`` and ``lon`` or a
        coordinate value is missing (NaN), so that the file is read into points.

    Raises
    ------
    ValueError
        If the variables or coordinates are invalid, or a coordinate value repeats.
    """
    ds = xr.open_dataset(path)
    try:
        _check_netcdf_variables(path, ds)
        lat, lon, z = (ds[v] for v in CUSTOM_TOPOGRAPHY_VARIABLES)
        if not (
            lat.ndim == 1
            and lon.ndim == 1
            and z.ndim == 2
            and set(z.dims) == {lat.dims[0], lon.dims[0]}
        ):
            ds.close()
            return None
        for name, da in zip(CUSTOM_TOPOGRAPHY_VARIABLES, (lat, lon, z), strict=True):
            _check_numeric(path, name, da)
        lat_values = lat.values.astype(np.float64)
        file_lon = lon.values.astype(np.float64)
        if np.isnan(lat_values).any() or np.isnan(file_lon).any():
            ds.close()
            return None

        lon_values = _switch_at_seam(
            file_lon, _validate_coords(path, lat_values, file_lon)
        )
        n_lat, n_lon = np.unique(lat_values).size, np.unique(lon_values).size
        _check_extent(path, n_lat, n_lon)
        if n_lat < lat_values.size or n_lon < lon_values.size:
            raise _repeated_coordinates_error(path, lat_values, file_lon, lon_values)

        gridded = ds[["z"]]
        gridded = gridded.drop_vars(list(gridded.coords))
        renames = {
            dim: name
            for dim, name in ((lat.dims[0], "lat"), (lon.dims[0], "lon"))
            if dim != name
        }
        if renames:
            gridded = gridded.rename_dims(renames)
        gridded = gridded.assign_coords(lat=lat_values, lon=lon_values).transpose(
            "lat", "lon"
        )
        # Sort coordinates that are neither ascending nor descending (descending
        # latitudes are reversed by LatLonDataset).
        for name, values in (("lat", lat_values), ("lon", lon_values)):
            step = np.diff(values)
            if not (np.all(step > 0) or np.all(step < 0)):
                gridded = gridded.isel({name: np.argsort(values)})
        return gridded
    except Exception:
        ds.close()
        raise


def _read_netcdf(path: Path) -> xr.Dataset:
    """Read a NetCDF file with variables ``lat``, ``lon``, ``z`` into points.

    ``lat`` and ``lon`` may be 1-D coordinates of a gridded ``z(lat, lon)``, 2-D
    arrays, or 1-D along the same dimension as ``z``; together their dimensions
    must be exactly those of ``z``.
    """
    with xr.open_dataset(path) as ds:
        _check_netcdf_variables(path, ds)
        lat, lon, z = (ds[v] for v in CUSTOM_TOPOGRAPHY_VARIABLES)
        if set(z.dims) != set(lat.dims) | set(lon.dims):
            raise ValueError(
                f"Topography file {path}: 'z' has dimensions {z.dims}, but it must "
                f"have exactly the dimensions of 'lat' {lat.dims} and 'lon' "
                f"{lon.dims} combined."
            )
        arrays = {}
        for name, da in zip(
            CUSTOM_TOPOGRAPHY_VARIABLES, xr.broadcast(lat, lon, z), strict=True
        ):
            _check_numeric(path, name, da)
            arrays[name] = da.transpose(*z.dims).to_numpy().astype(np.float64).ravel()
    return _points_dataset(arrays)


def _read_points(path: Path) -> xr.Dataset:
    """Read a CSV or NetCDF file, chosen by its extension, into points."""
    suffix = path.suffix.lower()
    if suffix in CSV_SUFFIXES:
        return _read_csv(path)
    if suffix in NETCDF_SUFFIXES:
        return _read_netcdf(path)
    raise ValueError(
        f"Topography file {path} has extension '{path.suffix}'; a custom "
        f"topography file must be CSV ({', '.join(CSV_SUFFIXES)}) or NetCDF "
        f"({', '.join(NETCDF_SUFFIXES)})."
    )


def _drop_missing(path: Path, points: xr.Dataset, names: tuple[str, ...]) -> xr.Dataset:
    """Drop, with a warning, points where any of ``names`` is NaN."""
    missing = np.zeros(points.sizes["point"], dtype=bool)
    for name in names:
        missing |= np.isnan(points[name].values)
    n_missing = int(missing.sum())
    if n_missing:
        logging.warning(
            f"Dropping {n_missing} of {missing.size} points in {path} that have a "
            f"missing (NaN) {' or '.join(names)}."
        )
        points = points.isel(point=~missing)
    return points


def _check_finite(path: Path, name: str, values: np.ndarray) -> None:
    """Raise if any value is infinite."""
    n_bad = int(np.isinf(values).sum())
    if n_bad:
        raise ValueError(
            f"Topography file {path}: '{name}' has {n_bad} infinite values."
        )


def _validate_coords(path: Path, lat: np.ndarray, lon: np.ndarray) -> bool:
    """Validate latitudes and longitudes; return whether longitudes are in [0, 360]."""
    _check_finite(path, "lat", lat)
    _check_finite(path, "lon", lon)

    lat_min, lat_max = float(lat.min()), float(lat.max())
    if lat_min < -90 or lat_max > 90:
        raise ValueError(
            f"Topography file {path}: 'lat' must be within [-90, 90], but ranges "
            f"from {lat_min} to {lat_max}."
        )

    lon_min, lon_max = float(lon.min()), float(lon.max())
    if lon_min >= -180 and lon_max <= 180:
        return False
    if lon_min >= 0 and lon_max <= 360:
        return True
    raise ValueError(
        f"Topography file {path}: 'lon' must be entirely in [-180, 180] or "
        f"entirely in [0, 360], not a mix; it ranges from {lon_min} to {lon_max}."
    )


def _validate_z(path: Path, z: np.ndarray, where: str = "") -> None:
    """Validate elevations, some of which may be missing (NaN) but not all.

    ``where`` (e.g. " in or around the grid domain") says in the messages which
    part of the file was checked.
    """
    _check_finite(path, "z", z)
    z_min, z_max = float(np.nanmin(z)), float(np.nanmax(z))
    if z_min >= 0:
        raise ValueError(
            f"Topography file {path}: 'z' has no negative values{where} (range "
            f"{z_min} to {z_max}); z must be elevation, negative below sea level (1 m "
            "of water depth is -1). Positive-down depths must be negated."
        )
    if z_min < Z_MIN or z_max > Z_MAX:
        raise ValueError(
            f"Topography file {path}: 'z' must be within [{Z_MIN}, {Z_MAX}] "
            f"meters{where}, but ranges from {z_min} to {z_max}."
        )
    n_marker = int(np.count_nonzero(z == NODATA_MARKER))
    if n_marker > NODATA_MAX_POINTS:
        raise ValueError(
            f"Topography file {path}: 'z' is exactly {NODATA_MARKER:g} at {n_marker} "
            f"points{where}. {NODATA_MARKER:g} is a common no-data marker, so these "
            "points are probably land or missing data rather than "
            f"{-NODATA_MARKER:g} m of water. Use a different value for them: leave "
            "the CSV cell blank or set the NetCDF value to NaN (missing z is filled "
            "in gridded data and dropped from scattered points), or give the land "
            "elevation."
        )


def _switch_at_seam(lon: np.ndarray, lon_0_360: bool) -> np.ndarray:
    """Return the longitudes in the convention in which they span less longitude."""
    # wrap_longitudes: straddle=True gives [-180, 180], False gives [0, 360]
    other = wrap_longitudes(
        xr.Dataset(coords={"lon": ("point", lon)}),
        straddle=lon_0_360,
        lon_names=("lon",),
    )["lon"].values
    return other if np.ptp(other) < np.ptp(lon) else lon


def _check_extent(path: Path, n_lat: int, n_lon: int) -> None:
    """Raise unless there are at least 2 distinct latitudes and longitudes."""
    if n_lat < 2 or n_lon < 2:
        raise ValueError(
            f"Topography file {path} has {n_lat} distinct latitudes and {n_lon} "
            "distinct longitudes; at least 2 of each are needed to cover an area."
        )


def load_custom_topography(
    path: str | Path,
) -> CustomTopographyDataset | ScatteredTopography:
    """Load and validate topography from a user-supplied CSV or NetCDF file.

    The file rules users see are documented once, under ``topography_source`` in
    :class:`roms_tools.Grid`. Here, the file type is chosen by extension. A NetCDF
    file with ``z`` on 1-D ``lat`` and ``lon`` is opened lazily: its coordinates
    are checked here, and ``z`` only where :meth:`CustomTopographyDataset.choose_subdomain`
    reads it. Any other file is read whole into a dataset of points, which is
    checked and processed identically for both formats. Points with a missing
    ``lat`` or ``lon`` are dropped, and more than ``NODATA_MAX_POINTS`` values of
    exactly ``NODATA_MARKER`` raise an error.

    If every pair of the distinct latitudes and longitudes is present, the data is
    gridded and each pair must appear exactly once; a gridded dataset is returned.
    Otherwise the points are returned as scattered points, without missing ``z``
    and with ``z`` averaged over points that share a position. If the points are
    split at the longitude seam of their convention (0/360 or -180/180),
    longitudes are switched to the convention in which the points span less
    longitude.

    Parameters
    ----------
    path : str | Path
        Path to a single CSV or NetCDF file.

    Returns
    -------
    CustomTopographyDataset | ScatteredTopography
        Gridded data, or scattered points.

    Raises
    ------
    ValueError
        If ``path`` is not a single CSV or NetCDF file, or its variables or values
        are invalid.
    """
    if isinstance(path, list | tuple):
        raise ValueError("Custom topography requires a single file path.")

    path = Path(path)
    if path.suffix.lower() in NETCDF_SUFFIXES:
        gridded = _open_gridded_netcdf(path)
        if gridded is not None:
            return CustomTopographyDataset(
                filename=path, ds_loader_fn=lambda: gridded, use_dask=False
            )

    # A point without a location is meaningless; a missing z is handled below.
    points = _drop_missing(path, _read_points(path), ("lat", "lon"))
    if points.sizes["point"] == 0 or points.z.isnull().all():
        raise ValueError(f"Topography file {path} contains no valid data points.")
    lon_0_360 = _validate_coords(path, points.lat.values, points.lon.values)
    _validate_z(path, points.z.values)
    file_lon = points.lon.values  # as written in the file, for error messages
    points = points.assign_coords(lon=("point", _switch_at_seam(file_lon, lon_0_360)))

    lat, lon, z = (points[v].values for v in CUSTOM_TOPOGRAPHY_VARIABLES)
    lat_vals, lat_idx = np.unique(lat, return_inverse=True)
    lon_vals, lon_idx = np.unique(lon, return_inverse=True)
    n_lat, n_lon = lat_vals.size, lon_vals.size
    _check_extent(path, n_lat, n_lon)
    n_points = z.size

    pair_id = lat_idx.astype(np.int64) * n_lon + lon_idx
    # Gridded data holds every pair, so it has at least n_lat * n_lon points. With
    # fewer points, as for any scattered data, the pairs need no sort to tell.
    n_pairs = np.unique(pair_id).size if n_lat * n_lon <= n_points else None

    if n_pairs == n_lat * n_lon:
        # Every lat/lon pair is present, so the data is gridded and each pair must
        # appear exactly once.
        if n_lat * n_lon < n_points:
            raise _repeated_pairs_error(path, pair_id, lat, file_lon)
        z2d = np.empty((n_lat, n_lon))
        z2d[lat_idx, lon_idx] = z
        ds = xr.Dataset(
            {"z": (("lat", "lon"), z2d)}, coords={"lat": lat_vals, "lon": lon_vals}
        )
        return CustomTopographyDataset(
            filename=path, ds_loader_fn=lambda: ds, use_dask=False
        )

    found = (
        f"{n_points} points" if n_pairs is None else f"{n_pairs} unique lat/lon pairs"
    )
    logging.warning(
        f"The {n_points} points in {path} do not form a complete regular lat/lon "
        f"grid ({n_lat} unique lats x {n_lon} unique lons, but {found}), so they "
        "will be interpolated as scattered points, which may be slow for many points. "
        "If the data is meant to be gridded, every lat/lon pair must appear exactly "
        "once with identical coordinate values."
    )
    has_z = ~np.isnan(z)  # the points _drop_missing keeps, in the same order
    points = _drop_missing(path, points, ("z",))
    # A position repeats only if both its latitude and its longitude repeat.
    if n_lat < n_points and n_lon < n_points:
        points = _average_repeated_points(path, points, pair_id[has_z])
    lat, lon, z = (points[v].values for v in CUSTOM_TOPOGRAPHY_VARIABLES)
    return ScatteredTopography(lat=lat, lon=lon, z=z)


def _repeated_pairs_error(
    path: Path, pair_id: np.ndarray, lat: np.ndarray, lon: np.ndarray
) -> ValueError:
    """Build the error for gridded data in which some (lat, lon) pairs repeat.

    ``lat`` and ``lon`` are the coordinates as written in the file, so the message
    names the points the user wrote (e.g. both -180 and 180), not the points after
    a longitude-convention switch.
    """
    ids, counts = np.unique(pair_id, return_counts=True)
    repeated = ids[counts > 1]
    examples = [
        " and ".join(
            f"({float(lat[i])}, {float(lon[i])})"
            for i in np.flatnonzero(pair_id == pid)
        )
        for pid in repeated[:N_DUPLICATE_EXAMPLES]
    ]
    return _repeated_pairs_message(path, repeated.size, examples)


def _repeated_pairs_message(
    path: Path, n_repeated: int, examples: list[str]
) -> ValueError:
    """Build the error naming repeated (lat, lon) pairs from a few examples."""
    n_more = n_repeated - len(examples)
    more = f"; and {n_more} more" if n_more else ""
    return ValueError(
        f"Topography file {path} forms a regular lat/lon grid, but "
        f"{n_repeated} (lat, lon) pairs appear more than once: "
        f"{'; '.join(examples)}{more}. Gridded data needs each pair exactly once, "
        "so remove the repeated points. Longitudes 0 and 360, or -180 and 180, are "
        "the same meridian, so a global file must not include both."
    )


def _repeated_coordinates_error(
    path: Path, lat: np.ndarray, file_lon: np.ndarray, lon: np.ndarray
) -> ValueError:
    """Build the repeated-pairs error for 1-D coordinates in which values repeat.

    Gives the same message as :func:`_repeated_pairs_error` for the same data read
    as points, but from the coordinates alone, without reading ``z`` or building
    the grid of points.

    Parameters
    ----------
    path : Path
        The topography file, for the message.
    lat : np.ndarray
        The latitudes.
    file_lon, lon : np.ndarray
        The longitudes as written in the file, and in the convention used.
    """
    _, lat_idx, lat_counts = np.unique(lat, return_inverse=True, return_counts=True)
    _, lon_idx, lon_counts = np.unique(lon, return_inverse=True, return_counts=True)
    # A pair of distinct values repeats if either of its values repeats.
    n_repeated = lat_counts.size * lon_counts.size - int(
        (lat_counts == 1).sum() * (lon_counts == 1).sum()
    )
    # List the first few repeated pairs in the order the points path lists them
    # (by latitude, then longitude), each with its points in file order; only the
    # rows and columns of the listed pairs are looked at.
    repeated_lons = np.flatnonzero(lon_counts > 1)
    lat_ids = (
        range(lat_counts.size) if repeated_lons.size else np.flatnonzero(lat_counts > 1)
    )
    examples: list[str] = []
    for a in lat_ids:
        lon_ids = range(lon_counts.size) if lat_counts[a] > 1 else repeated_lons
        for b in lon_ids:
            rows, cols = np.flatnonzero(lat_idx == a), np.flatnonzero(lon_idx == b)
            examples.append(
                " and ".join(
                    f"({float(lat[i])}, {float(file_lon[j])})"
                    for i in rows
                    for j in cols
                )
            )
            if len(examples) == N_DUPLICATE_EXAMPLES:
                return _repeated_pairs_message(path, n_repeated, examples)
    return _repeated_pairs_message(path, n_repeated, examples)


def _average_repeated_points(
    path: Path, points: xr.Dataset, pair_id: np.ndarray
) -> xr.Dataset:
    """Average ``z`` over scattered points that share a (lat, lon) position.

    The linear interpolator accepts repeated positions but keeps only one of their
    values, chosen by the order of the points; averaging makes the result
    independent of that order.

    Parameters
    ----------
    path : Path
        The topography file, for the log message.
    points : xr.Dataset
        The points, with no missing ``z``.
    pair_id : np.ndarray
        Integer id of each point's (lat, lon) position, equal for equal positions
        and aligned with ``points``.
    """
    ids, first, inverse = np.unique(pair_id, return_index=True, return_inverse=True)
    n_repeated = pair_id.size - ids.size
    if not n_repeated:
        return points
    lat, lon, z = (points[v].values for v in CUSTOM_TOPOGRAPHY_VARIABLES)
    inverse = inverse.ravel()
    z_mean = np.bincount(inverse, weights=z) / np.bincount(inverse)
    logging.info(
        f"{n_repeated} of {z.size} points in {path} repeat the (lat, lon) of another "
        "point; z is averaged over each repeated position."
    )
    return _points_dataset({"lat": lat[first], "lon": lon[first], "z": z_mean})
