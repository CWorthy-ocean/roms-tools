import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import xarray as xr

from roms_tools.datasets.lat_lon_datasets import (
    _DEFAULT_LAT_LON_LATERAL_CHUNK,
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

    The data is not read from a file by this class; it is handed over through
    ``ds_loader_fn`` by :func:`load_custom_topography`. Grid cells without data
    (NaN ``z``) are masked and filled laterally, as for EMOD data; pass
    ``needs_lateral_fill=True`` when there are any.
    """

    _default_lateral_dask_chunk: ClassVar[int] = _DEFAULT_LAT_LON_LATERAL_CHUNK

    var_names: dict[str, str] = field(default_factory=lambda: {"topo": "z"})
    dim_names: dict[str, str] = field(
        default_factory=lambda: {"longitude": "lon", "latitude": "lat"}
    )
    needs_lateral_fill: bool = False

    def post_process(self) -> None:
        """Assign the mask of cells with data when some cells need filling."""
        if self.needs_lateral_fill:
            self.ds["mask"] = xr.where(self.ds[self.var_names["topo"]].isnull(), 0, 1)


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


def _read_netcdf(path: Path) -> xr.Dataset:
    """Read a NetCDF file with variables ``lat``, ``lon``, ``z`` into points.

    ``lat`` and ``lon`` may be 1-D coordinates of a gridded ``z(lat, lon)``, 2-D
    arrays, or 1-D along the same dimension as ``z``; together their dimensions
    must be exactly those of ``z``.
    """
    with xr.open_dataset(path) as ds:
        missing = [v for v in CUSTOM_TOPOGRAPHY_VARIABLES if v not in ds.variables]
        if missing:
            raise ValueError(
                f"Topography file {path} has no variable(s) {missing}; it has "
                f"{sorted(map(str, ds.variables))}, but "
                f"{list(CUSTOM_TOPOGRAPHY_VARIABLES)} are expected."
            )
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
            if not np.issubdtype(da.dtype, np.number):
                raise ValueError(
                    f"Topography file {path}: '{name}' must be numeric, but has "
                    f"dtype {da.dtype}."
                )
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


def _validate(path: Path, points: xr.Dataset) -> bool:
    """Validate the points; return whether longitudes are in [0, 360]."""
    for name in CUSTOM_TOPOGRAPHY_VARIABLES:
        n_bad = int(np.isinf(points[name].values).sum())
        if n_bad:
            raise ValueError(
                f"Topography file {path}: '{name}' has {n_bad} infinite values."
            )

    lat_min, lat_max = float(points.lat.min()), float(points.lat.max())
    if lat_min < -90 or lat_max > 90:
        raise ValueError(
            f"Topography file {path}: 'lat' must be within [-90, 90], but ranges "
            f"from {lat_min} to {lat_max}."
        )

    lon_min, lon_max = float(points.lon.min()), float(points.lon.max())
    if lon_min >= -180 and lon_max <= 180:
        lon_0_360 = False
    elif lon_min >= 0 and lon_max <= 360:
        lon_0_360 = True
    else:
        raise ValueError(
            f"Topography file {path}: 'lon' must be entirely in [-180, 180] or "
            f"entirely in [0, 360], not a mix; it ranges from {lon_min} to "
            f"{lon_max}."
        )

    z_min, z_max = float(np.nanmin(points.z.values)), float(np.nanmax(points.z.values))
    if z_min >= 0:
        raise ValueError(
            f"Topography file {path}: 'z' has no negative values (range {z_min} to "
            f"{z_max}); z must be elevation, negative below sea level (1 m of water "
            "depth is -1). Positive-down depths must be negated."
        )
    if z_min < Z_MIN or z_max > Z_MAX:
        raise ValueError(
            f"Topography file {path}: 'z' must be within [{Z_MIN}, {Z_MAX}] meters, "
            f"but ranges from {z_min} to {z_max}."
        )
    n_marker = int(np.count_nonzero(points.z.values == NODATA_MARKER))
    if n_marker > NODATA_MAX_POINTS:
        raise ValueError(
            f"Topography file {path}: 'z' is exactly {NODATA_MARKER:g} at {n_marker} "
            f"points. {NODATA_MARKER:g} is a common no-data marker, so these points "
            "are probably land or missing data rather than "
            f"{-NODATA_MARKER:g} m of water. Use a different value for them: leave "
            "the CSV cell blank or set the NetCDF value to NaN (missing z is filled "
            "in gridded data and dropped from scattered points), or give the land "
            "elevation."
        )
    return lon_0_360


def _switch_at_seam(points: xr.Dataset, lon_0_360: bool) -> xr.Dataset:
    """Return the points in the lon convention in which they span less longitude."""
    # wrap_longitudes: straddle=True gives [-180, 180], False gives [0, 360]
    other = wrap_longitudes(points, straddle=lon_0_360, lon_names=("lon",))
    if np.ptp(other.lon.values) < np.ptp(points.lon.values):
        return other
    return points


def load_custom_topography(
    path: str | Path,
) -> CustomTopographyDataset | ScatteredTopography:
    """Load and validate topography from a user-supplied CSV or NetCDF file.

    The file type is chosen by extension. A CSV needs a header row naming the
    columns ``lat``, ``lon``, and ``z`` (in any order; other columns are ignored);
    a NetCDF file needs variables (or coordinates) named ``lat``, ``lon``, and
    ``z``. Both are first read into the same dataset of points and then processed
    identically. ``z`` is elevation in meters, negative below sea level; more than
    ``NODATA_MAX_POINTS`` values of exactly ``NODATA_MARKER`` (-9999) raise an
    error, because they are probably land or missing data. Points with a missing
    (NaN) ``lat`` or ``lon`` are dropped with a warning. A missing ``z`` (a blank
    cell or a NetCDF fill value, e.g. land marked as missing) is filled laterally
    in gridded data, as for EMOD data, and dropped from scattered points, with a
    warning either way.

    If every pair of the distinct latitudes and longitudes is present, the data is
    gridded and each pair must appear exactly once; a gridded dataset is returned.
    Otherwise the points are returned as scattered points, with ``z`` averaged
    over points that share a position. If the points are split at the longitude
    seam of their convention (0/360 or -180/180), longitudes are switched to the
    convention in which the points span less longitude.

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
    # A point without a location is meaningless; a missing z is handled below.
    points = _drop_missing(path, _read_points(path), ("lat", "lon"))
    if points.sizes["point"] == 0 or points.z.isnull().all():
        raise ValueError(f"Topography file {path} contains no valid data points.")
    lon_0_360 = _validate(path, points)
    file_lon = points.lon.values  # as written in the file, for error messages
    points = _switch_at_seam(points, lon_0_360)

    lat, lon, z = (points[v].values for v in CUSTOM_TOPOGRAPHY_VARIABLES)
    lat_vals, lat_idx = np.unique(lat, return_inverse=True)
    lon_vals, lon_idx = np.unique(lon, return_inverse=True)
    n_lat, n_lon = lat_vals.size, lon_vals.size
    if n_lat < 2 or n_lon < 2:
        raise ValueError(
            f"Topography file {path} has {n_lat} distinct latitudes and {n_lon} "
            "distinct longitudes; at least 2 of each are needed to cover an area."
        )
    n_points = z.size

    pair_id = lat_idx.astype(np.int64) * n_lon + lon_idx
    n_pairs = np.unique(pair_id).size

    if n_pairs == n_lat * n_lon:
        # Every lat/lon pair is present, so the data is gridded and each pair must
        # appear exactly once.
        if n_pairs < n_points:
            raise _repeated_pairs_error(path, pair_id, lat, file_lon)
        z2d = np.empty((n_lat, n_lon))
        z2d[lat_idx, lon_idx] = z
        ds = xr.Dataset(
            {"z": (("lat", "lon"), z2d)}, coords={"lat": lat_vals, "lon": lon_vals}
        )
        n_nan = int(np.isnan(z).sum())
        if n_nan:
            logging.warning(
                f"{n_nan} of {n_points} grid cells in the file {path} have no z (NaN); "
                "those in or near the grid domain are filled laterally from the cells "
                "around them before regridding."
            )
        return CustomTopographyDataset(
            filename=path,
            ds_loader_fn=lambda: ds,
            use_dask=False,
            needs_lateral_fill=n_nan > 0,
        )

    logging.warning(
        f"The {n_points} points in {path} do not form a complete regular lat/lon "
        f"grid ({n_lat} unique lats x {n_lon} unique lons != {n_pairs} unique "
        "lat/lon pairs), so they will be interpolated as scattered points, which may "
        "be slow for many points. If the data is meant to be gridded, every lat/lon "
        "pair must appear exactly once with identical coordinate values."
    )
    has_z = ~np.isnan(z)  # the points _drop_missing keeps, in the same order
    points = _drop_missing(path, points, ("z",))
    if n_pairs < n_points:  # some positions repeat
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
    n_more = repeated.size - len(examples)
    more = f"; and {n_more} more" if n_more else ""
    return ValueError(
        f"Topography file {path} forms a regular lat/lon grid, but "
        f"{repeated.size} (lat, lon) pairs appear more than once: "
        f"{'; '.join(examples)}{more}. Gridded data needs each pair exactly once, "
        "so remove the repeated points. Longitudes 0 and 360, or -180 and 180, are "
        "the same meridian, so a global file must not include both."
    )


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
