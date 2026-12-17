import logging
import time
import warnings
from itertools import count

import gcm_filters
import numpy as np
import xarray as xr
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError

from roms_tools.constants import R_EARTH
from roms_tools.datasets.custom_topography import (
    CustomTopographyDataset,
    ScatteredTopography,
    load_custom_topography,
)
from roms_tools.datasets.lat_lon_datasets import (
    EMODDataset,
    ETOPO5Dataset,
    ETOPO2022Dataset,
    SRTM15Dataset,
)
from roms_tools.regrid import LateralRegridToROMS
from roms_tools.setup.utils import (
    build_kdtree_from_latlon,
    handle_boundaries,
    latlon_to_xyz,
)

# Buffer around the grid when trimming the topography data: in data points for
# gridded sources, in grid spacings (or data spacings, if sparser) for the custom
# scattered data provided.
BUFFER_POINTS = 3

# Buffer, in the file's cells, around the grid for gridded custom topography: the
# area whose z is read, checked and filled. A file that ends sooner gives the cells
# it has.
CUSTOM_BUFFER_POINTS = 5

# Water grid points may lie outside the lat/lon extent of the custom scattered data
# provided near the grid (its points within this many grid spacings of the grid's
# lat/lon box) by up to this many local grid spacings, as where the ROMS mask and
# the custom data trace the coast slightly differently; farther out is an error. The
# Grid docstring states this number.
EXTENT_TOLERANCE_SPACINGS = 4

# Water grid points inside the area the custom scattered data provided covers, but
# farther than this many local grid spacings from its nearest point, are counted in
# a warning. Data up to 2 times coarser than the grid does not trigger it.
SPARSE_WARNING_SPACINGS = 2


def add_topography(
    ds,
    target_coords,
    topography_source,
    hmin,
    smooth_factor=5.0,
    rmax=0.2,
    verbose=False,
) -> xr.Dataset:
    """Adds topography to the dataset based on the provided topography source.

    Parameters
    ----------
    ds : xr.Dataset
        The dataset to which topography will be added.
    topography_source : Dict[str, Union[str, Path]], optional
        Dictionary specifying the source of the topography data:

        - "name" (str): The name of the topography data source (e.g., "SRTM15").
        - "path" (Union[str, Path, List[Union[str, Path]]]): The path to the raw data file. Can be a string or a Path object.

        The default is "ETOPO5", which does not require a path.
    hmin : float
        The minimum allowable depth for the topography.
    smooth_factor : float, optional
        The smoothing factor used in the domain-wide Gaussian smoothing of the
        topography. Smaller values result in less smoothing, while larger
        values produce more smoothing. The default is 6.0.
    rmax : float, optional
        The maximum allowable steepness ratio for the topography smoothing.
        This parameter controls the local smoothing of the topography. Smaller values result in
        smoother topography, while larger values preserve more detail. The default is 0.2.
    verbose: bool, optional
        Indicates whether to print topography generation steps with timing. Defaults to False.

    Returns
    -------
    xr.Dataset
        Updated dataset with added topography and metadata.
    """
    if verbose:
        start_time = time.time()
    data = _get_topography_data(topography_source)
    if verbose:
        logging.info(
            f"Reading the topography data: {time.time() - start_time:.3f} seconds"
        )

    area = 1 / ds["pm"] / ds["pn"]

    # interpolate topography onto desired grid
    if isinstance(data, ScatteredTopography):
        hraw = _make_raw_topography_from_points(
            data, target_coords, grid_spacing=np.sqrt(area), verbose=verbose
        )
    elif isinstance(data, CustomTopographyDataset):
        hraw = _make_raw_topography(
            data, target_coords, buffer_points=CUSTOM_BUFFER_POINTS, verbose=verbose
        )
        if data.needs_lateral_fill:
            _check_filled_custom_cells(data, target_coords)
    else:
        hraw = _make_raw_topography(data, target_coords, verbose=verbose)
    nan_check(hraw)

    # smooth topography domain-wide with Gaussian kernel to avoid grid scale instabilities
    if verbose:
        start_time = time.time()
    hraw = _smooth_topography_globally(hraw, smooth_factor, area)
    if verbose:
        logging.info(
            f"Domain-wide topography smoothing: {time.time() - start_time:.3f} seconds"
        )

    # smooth topography locally to satisfy r < rmax
    if verbose:
        start_time = time.time()

    ds["h"] = _smooth_topography_locally(hraw, hmin, rmax)
    ds["h"].attrs = {
        "long_name": "Bathymetry at rho-points",
        "units": "meter",
    }
    if verbose:
        logging.info(
            f"Local topography smoothing: {time.time() - start_time:.3f} seconds"
        )

    ds = _add_topography_metadata(ds, topography_source, smooth_factor, hmin, rmax)

    return ds


def _get_topography_data(source):
    """Load topography data based on the specified source.

    Parameters
    ----------
    source : dict
        A dictionary containing the source details (e.g., "name" and "path").

    Returns
    -------
    data : object
        The loaded topography dataset, or the points of the custom scattered data
        provided.
    """
    kwargs = {"use_dask": False}

    if source["name"] == "ETOPO5":
        if "path" in source.keys():
            kwargs["filename"] = source["path"]
        data = ETOPO5Dataset(**kwargs)
    elif source["name"] == "SRTM15":
        kwargs["filename"] = source["path"]
        data = SRTM15Dataset(**kwargs)
    elif source["name"] == "EMOD":
        kwargs["filename"] = source["path"]
        data = EMODDataset(**kwargs)
    elif source["name"] == "ETOPO2022":
        kwargs["filename"] = source["path"]
        data = ETOPO2022Dataset(**kwargs)
    elif source["name"] == "custom":
        data = load_custom_topography(source["path"])
    else:
        raise ValueError(
            'Only "ETOPO5", "SRTM15", "EMOD", "ETOPO2022", and "custom" are valid options for topography_source["name"].'
        )

    return data


def _make_raw_topography(
    data, target_coords, method="linear", buffer_points=BUFFER_POINTS, verbose=False
) -> xr.DataArray:
    """Regrid topography data to match target coordinates.

    Parameters
    ----------
    data : object
        The dataset object containing the topography data.
    target_coords : object
        The target coordinates to which the data will be regridded.
    method : str, optional
        The regridding method to use, by default "linear".
    buffer_points : int, optional
        Buffer, in the data's cells, around the grid domain, by default
        ``BUFFER_POINTS``.
    verbose : bool, optional
        If True, logs the time taken for regridding, by default False.

    Returns
    -------
    xr.DataArray
        The regridded topography data with the sign flipped (bathymetry positive).
    """
    data.choose_subdomain(
        target_coords,
        buffer_points=buffer_points,
        unchunk_lateral_dims=True,
        verbose=verbose,
    )
    # Enforce double precision to ensure reproducibility
    data.convert_to_float64()
    data.apply_lateral_fill()

    if verbose:
        start_time = time.time()
    lateral_regrid = LateralRegridToROMS(target_coords, data.dim_names)
    hraw = lateral_regrid.apply(data.ds[data.var_names["topo"]], method=method)
    if verbose:
        logging.info(
            f"Regridding the topography: {time.time() - start_time:.3f} seconds"
        )

    # flip sign so that bathmetry is positive
    hraw = -hraw

    return hraw


def _check_filled_custom_cells(data: CustomTopographyDataset, target_coords) -> None:
    """Warn about water points whose depth comes partly from filled cells.

    Called after :func:`_make_raw_topography`, so ``data.ds`` is the subdomain and
    its ``mask`` (1 where the file had data, 0 where it was filled) is unchanged
    by the fill.

    Parameters
    ----------
    data : CustomTopographyDataset
        The custom topography, after :func:`_make_raw_topography`.
    target_coords : dict
        Target coordinates; ``target_coords["mask"]`` is the ROMS land mask
        (1 = water), or None, in which case no warning is given.
    """
    roms_mask = target_coords.get("mask")
    if roms_mask is None:
        return
    source_mask = LateralRegridToROMS(target_coords, data.dim_names).apply(
        data.ds["mask"], method="linear"
    )
    water = roms_mask == 1
    # Linear weights of a 0/1 mask sum to 1, so allow for rounding only.
    n_from_filled = int(((source_mask < 0.999) & water).sum())
    if n_from_filled:
        n_water = int(water.sum())
        logging.warning(
            f"{n_from_filled} of {n_water} water grid points "
            f"({100 * n_from_filled / n_water:.1f}%) take their depth at least "
            "partly from topography cells that had no data and were filled "
            "laterally. Check the depth there, or use data that covers them."
        )


def _make_raw_topography_from_points(
    data: ScatteredTopography,
    target_coords,
    grid_spacing: xr.DataArray,
    verbose: bool = False,
) -> xr.DataArray:
    """Interpolate the custom scattered data provided onto the target rho-points.

    Grid points inside the area the custom scattered data covers (the convex hull
    of its points) are interpolated linearly. Grid points outside it take the depth
    of the nearest point of that data, as gridded sources fill cells without data
    from the cells around them, so custom data that covers only the water is
    enough. Water grid points must lie within the lat/lon extent of the custom data
    near the grid (its points within ``EXTENT_TOLERANCE_SPACINGS`` grid spacings of
    the grid's lat/lon box), or at most ``EXTENT_TOLERANCE_SPACINGS`` grid spacings
    outside it. Only water grid points decide how far to search for points of the
    custom data and are counted in the warnings.

    Parameters
    ----------
    data : ScatteredTopography
        The custom scattered data provided (lat, lon in degrees; z elevation in
        meters).
    target_coords : dict
        Target coordinates: ``"lat"`` and ``"lon"`` are 2-D arrays on
        (eta_rho, xi_rho), with longitudes that do not jump at a seam, and
        ``"mask"`` is the ROMS land mask (1 = water), or None, in which case every
        grid point counts as water.
    grid_spacing : xr.DataArray
        Local grid spacing in meters on (eta_rho, xi_rho), used to flag grid points
        that are far from every point of the custom data.
    verbose : bool, optional
        If True, logs timing information. Defaults to False.

    Returns
    -------
    xr.DataArray
        The topography with the sign flipped (bathymetry positive).

    Raises
    ------
    ValueError
        If fewer than three points of the custom scattered data provided lie near
        the grid domain, water grid points lie well outside the lat/lon extent of the
        custom data near the grid, its points do not span an area, or no water grid
        point lies inside the area they cover.
    """
    tlat = target_coords["lat"]
    tlon = target_coords["lon"]
    tlat_values, tlon_values = tlat.values, tlon.values
    mask = target_coords.get("mask")
    water = np.ones(tlat.shape, dtype=bool) if mask is None else mask.values == 1
    if not water.any():
        water[:] = True
    spacing = grid_spacing.values

    lon = _wrap_to_grid_window(data.lon, tlon_values)

    if verbose:
        start_time = time.time()
    # Trim the custom scattered data provided to the grid's bounding box plus a
    # buffer before any further work, as choose_subdomain does for the gridded
    # sources: first a buffer of BUFFER_POINTS grid spacings, widened to
    # BUFFER_POINTS nearest-data distances where the custom data is sparser than the
    # grid at a water point. A point of the custom data outside the trimmed set is
    # farther from every grid point than the buffer, so the distances measured on
    # the trimmed set are the distances to its nearest point in the whole file. Land
    # grid points, where the custom data may end at the coast, do not widen the
    # buffer.
    max_spacing = float(spacing.max())
    buffer = BUFFER_POINTS * max_spacing
    keep = _points_near_grid(data.lat, lon, tlat_values, tlon_values, buffer)
    if not keep.any():
        # No point of the custom data lies that close to the grid: measure from all
        # of its points instead.
        keep = np.ones(data.z.size, dtype=bool)
    dist, nearest = _nearest_data_point(
        data.lat[keep], lon[keep], tlat_values, tlon_values
    )
    needed = BUFFER_POINTS * float(dist[water].max()) + max_spacing
    if needed > buffer:
        keep = _points_near_grid(data.lat, lon, tlat_values, tlon_values, needed)
        dist, nearest = _nearest_data_point(
            data.lat[keep], lon[keep], tlat_values, tlon_values
        )
    if verbose:
        logging.info(
            f"Trimming the custom scattered data and measuring nearest-data distances: {time.time() - start_time:.3f} seconds"
        )

    if keep.sum() < 3:
        raise ValueError(
            "The custom topography data does not cover the grid domain: fewer than 3 "
            "points of the custom scattered data provided lie near it."
        )
    # The extent is that of the custom scattered data near the grid, so that its
    # points far from the grid do not stretch it. The widened trim above can reach
    # such points.
    near = _points_near_grid(
        data.lat, lon, tlat_values, tlon_values, EXTENT_TOLERANCE_SPACINGS * max_spacing
    )
    if not near.any():
        raise ValueError(
            "The custom topography data does not cover the grid domain: no points of "
            "the custom scattered data provided lie within "
            f"{EXTENT_TOLERANCE_SPACINGS} grid spacings of it."
        )
    _check_water_within_extent(
        data.lat[near], lon[near], tlat_values, tlon_values, water, spacing
    )

    if verbose:
        start_time = time.time()
    z_kept = data.z[keep]
    # Scale the longitudes by cos(latitude), so that a degree of longitude and one
    # of latitude are about the same distance and the triangles are not stretched
    # at high latitude. One factor serves the whole grid, which suits regional
    # grids but not very tall grids or grids near the pole.
    lon_scale = np.cos(np.radians(tlat_values.mean()))
    # Linear rather than spline interpolation avoids overshoot in sparse gaps; the
    # domain-wide and local smoothing that follow remove the resulting faceting.
    try:
        interp = LinearNDInterpolator(
            np.column_stack([lon[keep] * lon_scale, data.lat[keep]]), z_kept
        )
    except QhullError as e:
        raise ValueError(
            "The points of the custom scattered data provided near the grid domain "
            "do not span an area (they lie on a line or coincide), so they cannot be "
            "interpolated."
        ) from e
    z = interp(tlon_values * lon_scale, tlat_values)
    if verbose:
        logging.info(
            f"Triangulating and interpolating the topography: {time.time() - start_time:.3f} seconds"
        )

    outside = np.isnan(z)
    if not (water & ~outside).any():
        raise ValueError(
            "The custom topography data does not cover the grid domain: no water grid "
            "point lies inside the area covered by the custom scattered data provided."
        )
    z[outside] = z_kept[nearest[outside]]
    _warn_about_point_coverage(water, outside, dist, spacing)

    # flip sign so that bathymetry is positive
    return -tlat.copy(data=z)


def _check_water_within_extent(
    lat: np.ndarray,
    lon: np.ndarray,
    tlat: np.ndarray,
    tlon: np.ndarray,
    water: np.ndarray,
    spacing: np.ndarray,
) -> None:
    """Raise if water grid points lie well past the extent of the custom data provided.

    Beyond the lat/lon extent of the custom scattered data provided, its nearest
    point can be arbitrarily far away, so filling water there from it would make up
    the bathymetry. Water up to ``EXTENT_TOLERANCE_SPACINGS`` local grid spacings
    past the extent, land outside the extent, and gaps inside it are filled from the
    nearest point. The distance past the extent does not depend on how far apart the
    points of the custom data are.

    Parameters
    ----------
    lat, lon : np.ndarray
        Latitudes and longitudes in degrees of the points of the custom scattered
        data provided near the grid, the longitudes in the same 360-degree window as
        ``tlon``.
    tlat, tlon : np.ndarray
        Target latitudes and longitudes in degrees.
    water : np.ndarray
        Boolean mask of the water grid points.
    spacing : np.ndarray
        Local grid spacing in meters.

    Raises
    ------
    ValueError
        If any such water grid point lies too far past the extent.
    """
    lat_min, lat_max = float(lat.min()), float(lat.max())
    lon_min, lon_max = float(lon.min()), float(lon.max())
    # How far each grid point lies past the extent, in meters (0 inside it)
    past_lat = np.maximum(lat_min - tlat, tlat - lat_max).clip(min=0)
    past_lon = np.maximum(lon_min - tlon, tlon - lon_max).clip(min=0)
    past = (
        np.hypot(past_lat, past_lon * np.cos(np.radians(tlat)))
        * np.radians(1)
        * R_EARTH
    )
    beyond = water & (past > EXTENT_TOLERANCE_SPACINGS * spacing)
    n_beyond = int(beyond.sum())
    if n_beyond:

        def wrap(x: float) -> float:
            return (x + 180) % 360 - 180

        raise ValueError(
            "The custom topography data does not cover the grid domain: "
            f"{n_beyond} of {int(water.sum())} water grid points lie outside the "
            "lat/lon extent of the topography points near the edge of the grid "
            f"(lat {lat_min:.2f} to {lat_max:.2f}, lon {wrap(lon_min):.2f} to "
            f"{wrap(lon_max):.2f}) by more than {EXTENT_TOLERANCE_SPACINGS} grid "
            "spacings (up to "
            f"{float(past[beyond].max()) / 1000:.1f} km), while the grid spans "
            f"lat {float(tlat.min()):.2f} to {float(tlat.max()):.2f}, lon "
            f"{wrap(float(tlon.min())):.2f} to {wrap(float(tlon.max())):.2f}. Use "
            "data that covers all the water in the domain."
        )


def _warn_about_point_coverage(
    water: np.ndarray, outside: np.ndarray, dist: np.ndarray, spacing: np.ndarray
) -> None:
    """Warn about water grid points that the custom scattered data covers poorly.

    Parameters
    ----------
    water : np.ndarray
        Boolean mask of the water grid points.
    outside : np.ndarray
        Boolean mask of the grid points outside the area the custom scattered data
        provided covers, which take the depth of its nearest point.
    dist : np.ndarray
        Distance in meters from each grid point to the nearest point of the custom
        data.
    spacing : np.ndarray
        Local grid spacing in meters.
    """
    n_water = int(water.sum())
    filled = water & outside
    n_filled = int(filled.sum())
    if n_filled:
        logging.warning(
            f"{n_filled} of {n_water} water grid points "
            f"({100 * n_filled / n_water:.1f}%) lie outside the area covered by the "
            "custom scattered data provided and take the depth of its nearest point, "
            f"up to {float(dist[filled].max()) / 1000:.1f} km away. Check the depth "
            "there, or use data that covers them."
        )
    far = water & ~outside & (dist > SPARSE_WARNING_SPACINGS * spacing)
    n_far = int(far.sum())
    if n_far:
        logging.warning(
            f"{n_far} of {n_water} water grid points ({100 * n_far / n_water:.1f}%) "
            "are farther from the nearest point of the custom scattered data provided "
            f"than {SPARSE_WARNING_SPACINGS} local grid spacings (up to "
            f"{float(dist[far].max()) / 1000:.1f} km). Topography there is linearly "
            "interpolated between distant points of that data and may be inaccurate; "
            "consider denser data."
        )


def custom_topography_near_grid(
    topography_source: dict, target_coords: dict, grid_spacing: xr.DataArray
) -> xr.DataArray:
    """Read the custom topography data in and around the grid domain, for plotting.

    Parameters
    ----------
    topography_source : dict
        The topography source, with ``"name"`` ``"custom"`` and ``"path"``.
    target_coords : dict
        Target coordinates, as for :func:`add_topography`.
    grid_spacing : xr.DataArray
        Local grid spacing in meters on (eta_rho, xi_rho).

    Returns
    -------
    xr.DataArray
        Elevation ``z`` in meters with ``lat`` and ``lon`` coordinates in degrees:
        on (lat, lon) for gridded data, or on ``point`` for the custom scattered
        data provided, with the longitudes in the same 360-degree window as the
        grid's.
    """
    data = load_custom_topography(topography_source["path"])
    if isinstance(data, ScatteredTopography):
        tlat, tlon = target_coords["lat"].values, target_coords["lon"].values
        lon = _wrap_to_grid_window(data.lon, tlon)
        buffer = BUFFER_POINTS * float(grid_spacing.max())
        keep = _points_near_grid(data.lat, lon, tlat, tlon, buffer)
        return xr.DataArray(
            data.z[keep],
            dims="point",
            coords={"lat": ("point", data.lat[keep]), "lon": ("point", lon[keep])},
        )
    # A CustomTopographyDataset names its dimensions lat and lon.
    data.choose_subdomain(target_coords, buffer_points=CUSTOM_BUFFER_POINTS)
    return data.ds[data.var_names["topo"]]


def _wrap_to_grid_window(lon: np.ndarray, tlon: np.ndarray) -> np.ndarray:
    """Wrap longitudes into the 360-degree window centred on the grid.

    Points of the custom scattered data provided on both sides of a longitude seam
    then lie next to each other.

    Parameters
    ----------
    lon : np.ndarray
        Longitudes of the custom scattered data provided, in degrees.
    tlon : np.ndarray
        Target longitudes in degrees, without a jump at a seam.

    Returns
    -------
    np.ndarray
        The wrapped longitudes, a new array.
    """
    offset = (float(tlon.min()) + float(tlon.max())) / 2 - 180
    wrapped = lon - offset
    np.mod(wrapped, 360, out=wrapped)
    wrapped += offset
    return wrapped


def _points_near_grid(
    lat: np.ndarray,
    lon: np.ndarray,
    tlat: np.ndarray,
    tlon: np.ndarray,
    buffer: float,
) -> np.ndarray:
    """Select custom scattered data points inside the grid's lat/lon box plus a buffer.

    Parameters
    ----------
    lat, lon : np.ndarray
        Latitudes and longitudes in degrees of the custom scattered data provided,
        the longitudes in the same 360-degree window as ``tlon``.
    tlat, tlon : np.ndarray
        Target latitudes and longitudes in degrees.
    buffer : float
        Buffer around the bounding box in meters.

    Returns
    -------
    np.ndarray
        Boolean mask over the points of the custom data.
    """
    meters_to_deg = 360 / (2 * np.pi * R_EARTH)
    margin_lat = buffer * meters_to_deg
    max_abs_lat = min(np.abs(tlat).max() + margin_lat, 90.0)
    margin_lon = margin_lat / max(np.cos(np.radians(max_abs_lat)), 0.01)
    return (
        (lat >= tlat.min() - margin_lat)
        & (lat <= tlat.max() + margin_lat)
        & (lon >= tlon.min() - margin_lon)
        & (lon <= tlon.max() + margin_lon)
    )


def _nearest_data_point(
    lat: np.ndarray, lon: np.ndarray, tlat: np.ndarray, tlon: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Find the nearest custom scattered data point to each target, on the sphere.

    Parameters
    ----------
    lat, lon : np.ndarray
        Latitudes and longitudes in degrees of the custom scattered data provided.
    tlat, tlon : np.ndarray
        Target latitudes and longitudes in degrees, 2-D on (eta_rho, xi_rho).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The great-circle distance in meters to the nearest point of the custom data
        and that point's index in ``lat`` and ``lon``, both shaped like ``tlat``.
    """
    tree = build_kdtree_from_latlon(lat, lon)
    chord, index = tree.query(latlon_to_xyz(tlat.ravel(), tlon.ravel()), workers=-1)
    dist = 2 * R_EARTH * np.arcsin(np.minimum(chord / 2, 1.0))
    return dist.reshape(tlat.shape), index.reshape(tlat.shape)


def _smooth_topography_globally(hraw, factor, area) -> xr.DataArray:
    """Apply global smoothing to the topography using a Gaussian filter.

    Parameters
    ----------
    hraw : xr.DataArray
        The raw topography data to be smoothed.
    factor : float
        The smoothing factor (controls the width of the Gaussian filter).

    Returns
    -------
    xr.DataArray
        The smoothed topography data.
    """
    # since GCM-Filters assumes periodic domain, we extend the domain by one grid cell in each dimension
    # and set that margin to land
    mask = xr.ones_like(hraw)
    margin_mask = xr.concat([mask, 0 * mask.isel(eta_rho=-1)], dim="eta_rho")
    margin_mask = xr.concat(
        [margin_mask, 0 * margin_mask.isel(xi_rho=-1)], dim="xi_rho"
    )
    area_extended = xr.concat([area, area.isel(eta_rho=-1)], dim="eta_rho")
    area_extended = xr.concat(
        [area_extended, area_extended.isel(xi_rho=-1)], dim="xi_rho"
    )

    # we choose a Gaussian filter kernel corresponding to a Gaussian with standard deviation factor/sqrt(12);
    # this standard deviation matches the standard deviation of a boxcar kernel with total width equal to factor.
    filter = gcm_filters.Filter(
        filter_scale=factor,
        dx_min=1,
        filter_shape=gcm_filters.FilterShape.GAUSSIAN,
        grid_type=gcm_filters.GridType.REGULAR_WITH_LAND_AREA_WEIGHTED,
        grid_vars={"wet_mask": margin_mask, "area": area_extended},
    )
    hraw_extended = xr.concat([hraw, hraw.isel(eta_rho=-1)], dim="eta_rho")
    hraw_extended = xr.concat(
        [hraw_extended, hraw_extended.isel(xi_rho=-1)], dim="xi_rho"
    )

    hsmooth = filter.apply(hraw_extended, dims=["eta_rho", "xi_rho"])
    hsmooth = hsmooth.isel(eta_rho=slice(None, -1), xi_rho=slice(None, -1))

    return hsmooth


def _smooth_topography_locally(h, hmin=5, rmax=0.2):
    """Smooths topography locally to ensure the slope (r-factor) is below the specified
    threshold.

    This function applies a logarithmic transformation to the topography and iteratively smooths
    it in four directions (eta, xi, and two diagonals) until the maximum slope parameter (r) is
    below `rmax`. A threshold `hmin` is applied to prevent values from going below a minimum height.

    Parameters
    ----------
    h : xarray.DataArray
        The topography data to be smoothed.
    hmin : float, optional
        The minimum height threshold. Default is 5.
    rmax : float, optional
        The maximum allowable slope parameter (r-factor). Default is 0.2.

    Returns
    -------
    xarray.DataArray
        The smoothed topography data.
    """
    # Compute rmax_log
    if rmax > 0.0:
        rmax_log = np.log((1.0 + rmax * 0.9) / (1.0 - rmax * 0.9))
    else:
        rmax_log = 0.0

    # Apply hmin threshold
    h = clip_depth(h, hmin)

    # Perform logarithmic transformation of the height field
    h_log = np.log(h / hmin)

    # Constants for smoothing
    smoothing_factor_1 = 1.0 / 6
    smoothing_factor_2 = 0.25

    # Iterate until convergence
    for iter in count():
        # Compute gradients and smoothing for eta, xi, and diagonal directions

        # Gradient in eta-direction
        delta_eta = h_log.diff("eta_rho").isel(xi_rho=slice(1, -1))
        abs_eta_gradient = np.abs(delta_eta)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Ignore division by zero warning
            eta_correction = xr.where(
                abs_eta_gradient < rmax_log,
                0,
                delta_eta * (1 - rmax_log / abs_eta_gradient),
            )

        # Gradient in xi-direction
        delta_xi = h_log.diff("xi_rho").isel(eta_rho=slice(1, -1))
        abs_xi_gradient = np.abs(delta_xi)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Ignore division by zero warning
            xi_correction = xr.where(
                abs_xi_gradient < rmax_log,
                0,
                delta_xi * (1 - rmax_log / abs_xi_gradient),
            )

        # Gradient in first diagonal direction
        delta_diag_1 = (h_log - h_log.shift(eta_rho=1, xi_rho=1)).isel(
            eta_rho=slice(1, None), xi_rho=slice(1, None)
        )
        abs_diag_1_gradient = np.abs(delta_diag_1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Ignore division by zero warning
            diag_1_correction = xr.where(
                abs_diag_1_gradient < rmax_log,
                0,
                delta_diag_1 * (1 - rmax_log / abs_diag_1_gradient),
            )

        # Gradient in second diagonal direction
        delta_diag_2 = (h_log.shift(eta_rho=1) - h_log.shift(xi_rho=1)).isel(
            eta_rho=slice(1, None), xi_rho=slice(1, None)
        )
        abs_diag_2_gradient = np.abs(delta_diag_2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Ignore division by zero warning
            diag_2_correction = xr.where(
                abs_diag_2_gradient < rmax_log,
                0,
                delta_diag_2 * (1 - rmax_log / abs_diag_2_gradient),
            )

        # Update h_log in domain interior
        h_log[1:-1, 1:-1] += smoothing_factor_1 * (
            eta_correction[1:, :]
            - eta_correction[:-1, :]
            + xi_correction[:, 1:]
            - xi_correction[:, :-1]
            + smoothing_factor_2
            * (
                diag_1_correction[1:, 1:]
                - diag_1_correction[:-1, :-1]
                + diag_2_correction[:-1, 1:]
                - diag_2_correction[1:, :-1]
            )
        )

        # No gradient at the domain boundaries
        h_log = handle_boundaries(h_log)

        # Recompute the topography after smoothing
        h = hmin * np.exp(h_log)

        # Apply hmin threshold again
        h = clip_depth(h, hmin)

        # Compute maximum slope parameter r
        r_eta, r_xi = _compute_rfactor(h)
        rmax0 = np.max([r_eta.max(), r_xi.max()])
        if rmax0 < rmax:
            break

    return h


def clip_depth(h: xr.DataArray, hmin: float) -> xr.DataArray:
    """Ensures that depth values do not fall below a minimum threshold.

    This function replaces all depth values in `h` that are less than `hmin` with `hmin`,
    ensuring a minimum depth constraint.

    Parameters
    ----------
    h : xr.DataArray
        The depth (bathymetry) array.
    hmin : float
        The minimum allowable depth value.

    Returns
    -------
    xr.DataArray
        The modified depth array with values clipped at `hmin`.
    """
    return xr.where(h < hmin, hmin, h)


def _compute_rfactor(h):
    """Computes the slope parameter (r-factor) in both horizontal directions.

    The r-factor is calculated as |Δh| / (2h) in the eta and xi directions:
        - r_eta = |h_i - h_{i-1}| / (h_i + h_{i+1})
        - r_xi = |h_i - h_{i-1}| / (h_i + h_{i+1})

    Parameters
    ----------
    h : xarray.DataArray
        The topography data.

    Returns
    -------
    tuple of xarray.DataArray
        r_eta : r-factor in the eta direction.
        r_xi : r-factor in the xi direction.
    """
    # compute r_{i-1/2} = |h_i - h_{i-1}| / (h_i + h_{i+1})
    r_eta = np.abs(h.diff("eta_rho")) / (h + h.shift(eta_rho=1)).isel(
        eta_rho=slice(1, None)
    )
    r_xi = np.abs(h.diff("xi_rho")) / (h + h.shift(xi_rho=1)).isel(
        xi_rho=slice(1, None)
    )

    return r_eta, r_xi


def _add_topography_metadata(ds, topography_source, smooth_factor, hmin, rmax):
    """Adds topography metadata to the dataset.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to update.
    topography_source : dict
        Dictionary with topography source information (requires 'name' key).
    smooth_factor : float
        Smoothing factor (unused in this function).
    hmin : float
        Minimum height threshold for smoothing.
    rmax : float
        Maximum slope parameter (unused in this function).

    Returns
    -------
    xarray.Dataset
        Updated dataset with added metadata.
    """
    ds.attrs["topography_source_name"] = topography_source["name"]
    if "path" in topography_source:
        ds.attrs["topography_source_path"] = topography_source["path"]
    ds.attrs["hmin"] = hmin

    return ds


def nan_check(hraw):
    """Checks for NaN values in the topography data.

    Parameters
    ----------
    hraw : xarray.DataArray
        Input topography data to check for NaN values.

    Raises
    ------
    ValueError
        If NaN values are found in the data, raises an error with a descriptive message.
    """
    error_message = (
        "NaN values found in regridded topography. This likely occurs because the ROMS grid, including "
        "a small safety margin for interpolation, is not fully contained within the topography dataset's longitude/latitude range. Please ensure that the "
        "dataset covers the entire area required by the ROMS grid."
    )
    if hraw.isnull().any().values:
        raise ValueError(error_message)
