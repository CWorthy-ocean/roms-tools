import logging
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import xarray as xr
from scipy.interpolate import LinearNDInterpolator, griddata, interp1d
from scipy.spatial import Delaunay, QhullError

from roms_tools.setup.grid import Grid
from roms_tools.setup.mask import add_velocity_masks
from roms_tools.setup.topography import clip_depth
from roms_tools.setup.utils import (
    Timed,
    check_and_set_boundaries,
    get_boundary_coords,
    handle_boundaries,
)
from roms_tools.utils import (
    DEFAULT_NETCDF_FORMAT,
    NetCDFFormat,
    average_angle,
    interpolate_from_rho_to_u,
    interpolate_from_rho_to_v,
    save_datasets,
    wrap_longitudes,
)


def align_grids(
    parent_grid: Grid,
    child_grid: Grid,
    boundaries: dict | None = None,
    hmin: float | None = None,
    verbose: bool = False,
) -> "Grid":
    """This function establishes the relationship between a parent grid and a child grid in ROMS simulations.
    It alters the child_grid dataset, ``child_grid.ds`` ensuring compatibility with the parent grid by adjusting
    the child grid mask and topography to match the parent grid at the boundaries.

    To update the child grid mask and ensure consistency with the parent grid, this function performs
    the following steps:

       1. Adjusts the child mask to ensure consistency with the parent mask.
       2. Recomputes the coarse mask and the u- and v-point masks (``mask_coarse``,
          ``mask_u`` and ``mask_v``) from the new ``mask_rho``.

    To update the child grid topography, this function performs the following operations:

       1. Enforces the minimum depth constraint ``hmin``.
       2. Adjusts the child grid topography to maintain consistency with the
          parent grid.
       3. Updates the internal dataset (``child_grid.ds``) with the processed bathymetry.

    The child grid may extend beyond the parent grid only over land. Child points
    outside the parent grid keep their own mask and topography.

    Parameters
    ----------
    parent_grid : Grid
        The parent grid object, providing the reference for the topography and mask of the child grid.
    child_grid : Grid
        The child grid object to be adapted and mapped onto the parent_grid.
    boundaries : Dict[str, bool]
        Specifies which child grid boundaries ('south', 'east', 'north', 'west') should be adjusted for topography/mask
        and included in `ds_nesting`. If not provided, valid (non-land) boundaries are enabled automatically.
    hmin : float, optional
        Minimum allowable ocean depth (meters). If ``None``, the existing value
        is retained.
    verbose: bool, optional
        Indicates whether to print grid generation steps with timing. Defaults to False.

    Returns
    -------
    child_grid : Grid
        Updates the internal dataset (``child_grid.ds``) in place, modifying the mask
         and topography, and ensuring consistent parent-child boundary mapping.

    Raises
    ------
    ValueError
        If any ocean point of the child grid lies outside the parent grid.
    """
    boundaries = check_and_set_boundaries(boundaries, child_grid.ds.mask_rho)

    parent_grid_ds, child_grid_ds = _prepare_grid_datasets(parent_grid, child_grid)
    _check_child_outside_parent(parent_grid_ds, child_grid_ds, boundaries)

    # Call Grid update_mask, then modify the child mask:
    child_grid.ds = _apply_child_modification(
        parent_grid,
        child_grid,
        modifier=lambda p, c: modify_child_mask(p, c, boundaries),  # type: ignore[arg-type]
        modifier_name="mask",
        verbose=verbose,
    )

    # re-derive the coarse and velocity masks from the new mask
    child_grid._coarsen()
    add_velocity_masks(child_grid.ds)

    # Call Grid update_topography, then modify the child topography:
    child_grid.ds = _apply_child_modification(
        parent_grid,
        child_grid,
        modifier=lambda p, c: modify_child_topography(
            p, c, boundaries, hmin or child_grid.hmin
        ),
        modifier_name="topography",
        verbose=verbose,
    )

    child_grid.parent_info = parent_grid.grid_to_dict()

    return child_grid


def make_nesting_info(
    parent_grid: Grid,
    child_grid: Grid,
    filepath: str | None = None,
    prefix: str = "child",
    period: float = 3600.0,
    include_bgc: bool = False,
    include_pressure_fluxes: bool = False,
    boundaries: dict | None = None,
    verbose: bool = False,
    format: NetCDFFormat = DEFAULT_NETCDF_FORMAT,
) -> xr.Dataset:
    """Maps child grid boundary points onto absolute indices of the parent grid, and saves
    the nesting information to NetCDF files.

    This function updates the mapping of child boundaries to parent-grid indices. This
    mapping depends on the updated mask from ``align_grid``, since masked (land) points may
    extend outside the parent grid.

    The mapping is done by interpolating the spatial indices of the child grid boundaries onto
    the parent grid, ensuring alignment between the two grids. It supports all four
    boundaries (south, east, north, and west) and considers different grid locations
    (`rho`, `u`, and `v`). Additionally, it updates land indices if they fall onto
    land points in the parent grid.

    Parameters
    ----------
    parent_grid : Grid
        The parent grid dataset containing longitude, latitude, and mask variables.
    child_grid : Grid
        The child grid dataset containing longitude, latitude, mask, and angle variables.
    filepath : Union[str, Path]
        The base path and filename for the output files. The filenames will include the specified path and the `.nc` extension.
        If `None` is provided, the dataset will not be saved. Defaults to `None`.
    prefix : str
        Prefix for variable names in `ds_nesting`. Defaults to `"child"`.
    period : float
        Temporal resolution for boundary outputs in seconds. Defaults to 3600 (hourly).
    include_bgc : bool
        Whether to include BGC variables in boundary outputs. Defaults to `False`.
    include_pressure_fluxes: bool, optional
        Whether to include baroclinic pressure fluxes in boundary outputs. Defaults to `False`.
    boundaries : dict, optional
        A dictionary specifying which child boundaries should be mapped onto the parent grid.
        Keys should be `"south"`, `"east"`, `"north"`, and `"west"`, with boolean values
        indicating whether to process each boundary. Defaults to mapping all boundaries.
    verbose: bool, optional
        Indicates whether to print grid generation steps with timing. Defaults to False.
    format : {"NETCDF4", "NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"}, optional
        NetCDF file format when ``filepath`` is provided. Defaults to ``"NETCDF4"``.


    Returns
    -------
    xarray.Dataset
        A dataset containing the mapped boundary indices for `rho`, `u`, and `v` grid points.
        - For `rho` points: Contains mapped `xi` and `eta` indices.
        - For `u` and `v` points: Contains mapped `xi`, `eta`, and angle values.
        - Attributes include long names, output variable names, units, and output period.
    """
    boundaries = check_and_set_boundaries(boundaries, child_grid.ds.mask_rho)

    with Timed(
        "=== Mapping the child grid boundary points onto the indices of the parent grid ===",
        verbose=verbose,
    ):
        # Prepare parent and child grid datasets by adjusting longitudes for dateline crossing
        parent_grid_ds, child_grid_ds = _prepare_grid_datasets(parent_grid, child_grid)

        # Map child boundaries onto parent grid indices
        ds_nesting = map_child_boundaries_onto_parent_grid_indices(
            parent_grid_ds,
            child_grid_ds,
            boundaries,
            prefix,
            period,
            include_bgc,
            include_pressure_fluxes,
        )

    # Save the nesting file and return nesting dataset
    if filepath is not None:
        _save_nesting_info(ds_nesting, filepath, format=format)

    return ds_nesting


def _prepare_grid_datasets(
    parent_grid: Grid,
    child_grid: Grid,
) -> tuple[xr.Dataset, xr.Dataset]:
    """Prepare parent and child grid datasets by adjusting longitudes for dateline
    crossing.

    This method ensures that longitudes are properly wrapped to avoid interpolation artifacts
    and returns the updated parent and child grid datasets.

    Returns
    -------
    Tuple[xr.Dataset, xr.Dataset]
        A tuple containing:
        - The modified parent grid dataset.
        - The modified child grid dataset.
    """
    parent_grid_ds = wrap_longitudes(
        parent_grid.ds.copy(), straddle=parent_grid.straddle
    )
    child_grid_ds = wrap_longitudes(child_grid.ds.copy(), straddle=parent_grid.straddle)

    return parent_grid_ds, child_grid_ds


def _interpolate_parent(
    parent_da: xr.DataArray, child_da: xr.DataArray
) -> xr.DataArray:
    """
    Interpolate data from a parent grid onto a child grid using linear interpolation.

    Parameters
    ----------
    parent_da : xr.DataArray
        The data array on the parent grid. Must have coordinates `lon_rho` and `lat_rho`.
    child_da : xr.DataArray
        The target child grid data array. Must have coordinates `lon_rho` and `lat_rho`.

    Returns
    -------
    xr.DataArray
        The interpolated data on the child grid, with dimensions ("eta_rho", "xi_rho").
        NaN where a child point lies outside the parent grid.
    """
    lon_parent = parent_da.lon_rho.values
    lat_parent = parent_da.lat_rho.values
    lon_child = child_da.lon_rho.values
    lat_child = child_da.lat_rho.values

    # Restrict the parent points to a neighborhood of the child grid before
    # triangulating. Linear interpolation is local -- each child point only depends
    # on the parent triangle enclosing it -- so cropping with a generous margin
    # leaves the result unchanged while drastically shrinking the triangulation that
    # `griddata` must build and (more importantly) query.
    keep = _parent_crop_mask(lon_parent, lat_parent, lon_child, lat_child)

    points = np.column_stack((lon_parent[keep], lat_parent[keep]))
    values = parent_da.values[keep]
    xi = (lon_child, lat_child)

    # If too few parent points lie near the child to span an area, the child lies
    # outside the parent grid: every child point gets NaN, as outside the hull.
    outside_parent = np.full(lon_child.shape, np.nan)
    if len(points) < 3:
        parent_interpolated = outside_parent
    else:
        try:
            parent_interpolated = griddata(points, values, xi, method="linear")
        except QhullError:  # e.g. the kept parent points are collinear
            parent_interpolated = outside_parent

    return xr.DataArray(parent_interpolated, dims=("eta_rho", "xi_rho"))


def _blend_parent_into_child(
    parent_da: xr.DataArray, child_da: xr.DataArray, alpha: xr.DataArray
) -> xr.DataArray:
    """Blend a parent field into a child field with boundary weights ``alpha``.

    Returns ``alpha * child + (1 - alpha) * parent``, with the parent field linearly
    interpolated onto the child grid. Child points outside the parent grid have no
    parent value, so the child's own value stands in for it there. Otherwise those
    points would be NaN even where ``alpha`` is 1, because ``0 * NaN`` is NaN.

    Parameters
    ----------
    parent_da : xr.DataArray
        The field on the parent grid. Must have coordinates `lon_rho` and `lat_rho`.
    child_da : xr.DataArray
        The same field on the child grid. Must have coordinates `lon_rho` and `lat_rho`.
    alpha : xr.DataArray
        Blending weights on the child grid, from 0 (parent) to 1 (child), as returned
        by `compute_boundary_distance`.

    Returns
    -------
    xr.DataArray
        The blended field on the child grid, with dimensions ("eta_rho", "xi_rho").
    """
    parent_interpolated = _interpolate_parent(parent_da, child_da).fillna(child_da)

    return alpha * child_da + (1 - alpha) * parent_interpolated


def _parent_crop_mask(
    lon_parent: np.ndarray,
    lat_parent: np.ndarray,
    lon_child: np.ndarray,
    lat_child: np.ndarray,
    n_cells_margin: int = 5,
) -> np.ndarray:
    """Return a boolean mask selecting parent points near the child grid.

    The mask keeps every parent point within a bounding box around the child grid,
    padded by ``n_cells_margin`` parent grid cells. The margin is expressed in units
    of the parent cell size (a robust high percentile of adjacent-point spacing), so
    it adapts to the local resolution of stretched or high-latitude grids.

    Because linear interpolation only uses the parent triangle enclosing each child
    point, a margin of a few parent cells is sufficient for a triangulation built
    from the cropped points to yield results identical to the full-grid
    triangulation (to floating-point precision).

    Parameters
    ----------
    lon_parent, lat_parent : np.ndarray
        2D parent grid longitude/latitude arrays.
    lon_child, lat_child : np.ndarray
        Child grid longitude/latitude arrays.
    n_cells_margin : int, optional
        Bounding-box padding in units of parent grid cells. Defaults to 5.

    Returns
    -------
    np.ndarray
        Boolean array with the same shape as ``lon_parent`` that is ``True`` for
        parent points to keep.
    """
    # Estimate an (isotropic) parent cell size from adjacent-point spacing. Using a
    # high percentile makes the margin robust to a few large cells.
    d_eta = np.hypot(np.diff(lon_parent, axis=0), np.diff(lat_parent, axis=0))
    d_xi = np.hypot(np.diff(lon_parent, axis=1), np.diff(lat_parent, axis=1))
    cell = np.percentile(np.concatenate((d_eta.ravel(), d_xi.ravel())), 99)
    margin = n_cells_margin * cell

    lon_lo, lon_hi = lon_child.min() - margin, lon_child.max() + margin
    lat_lo, lat_hi = lat_child.min() - margin, lat_child.max() + margin

    return (
        (lon_parent >= lon_lo)
        & (lon_parent <= lon_hi)
        & (lat_parent >= lat_lo)
        & (lat_parent <= lat_hi)
    )


def _build_parent_index_interpolators(
    parent_grid_ds: xr.Dataset,
) -> tuple[LinearNDInterpolator, LinearNDInterpolator]:
    """Build linear interpolators mapping parent (lon, lat) onto fractional indices.

    Two interpolators are returned, one for the ``i_eta`` index field and one for the
    ``i_xi`` index field. They share a single Delaunay triangulation of the parent
    ``lon_rho``/``lat_rho`` points, so the (relatively expensive) triangulation is
    built once and reused for both fields and across every boundary/grid location,
    rather than being rebuilt on each ``griddata`` call.

    The results are identical to calling ``scipy.interpolate.griddata`` with
    ``method="linear"`` separately for each index field, since ``griddata`` builds
    the same triangulation internally.

    Parameters
    ----------
    parent_grid_ds : xr.Dataset
        Parent grid dataset providing ``lon_rho``/``lat_rho`` and the
        ``eta_rho``/``xi_rho`` dimensions.

    Returns
    -------
    tuple[LinearNDInterpolator, LinearNDInterpolator]
        Interpolators ``(interp_i_eta, interp_i_xi)`` returning fractional parent
        ``i_eta`` and ``i_xi`` indices, respectively.
    """
    i_eta = np.arange(-0.5, len(parent_grid_ds.eta_rho) + -0.5, 1)
    i_xi = np.arange(-0.5, len(parent_grid_ds.xi_rho) + -0.5, 1)

    # i_eta varies along eta_rho (rows); i_xi varies along xi_rho (columns).
    j_parent, i_parent = np.meshgrid(i_xi, i_eta)

    points = np.column_stack(
        (parent_grid_ds.lon_rho.values.ravel(), parent_grid_ds.lat_rho.values.ravel())
    )

    tri = Delaunay(points)
    interp_i_eta = LinearNDInterpolator(tri, i_parent.ravel())
    interp_i_xi = LinearNDInterpolator(tri, j_parent.ravel())

    return interp_i_eta, interp_i_xi


def _check_child_outside_parent(
    parent_grid_ds: xr.Dataset,
    child_grid_ds: xr.Dataset,
    boundaries: dict[str, bool],
) -> None:
    """Check that only land points of the child grid lie outside the parent grid.

    Child grid points may extend beyond the parent grid only over land. A child rho
    point lies outside the parent grid where ``_interpolate_parent`` returns NaN.
    This is the same interpolation that ``align_grids`` uses to blend the parent
    into the child, so the check and the blend agree on which points are outside.

    Wet u and v points need both neighboring rho points wet, and a point between two
    rho points inside the parent is inside it too, so checking rho points covers them.

    Land points outside the parent grid are allowed: they keep the child grid's own
    topography and mask, and a warning reports how many there are.

    Parameters
    ----------
    parent_grid_ds : xarray.Dataset
        Grid information of parent grid.
    child_grid_ds : xarray.Dataset
        Grid information of child grid.
    boundaries : dict[str, bool]
        Indicator for whether each boundaries is open (True) or closed (False)
        Used for generating informative warnings or errors.

    Raises
    ------
    ValueError
        If any wet point of the child grid lies outside the parent grid.
    """
    outside = _interpolate_parent(
        parent_grid_ds["mask_rho"], child_grid_ds["mask_rho"]
    ).isnull()
    wet_outside = outside & (child_grid_ds["mask_rho"] > 0)

    # Name the boundary when wet points on an open boundary lie outside the parent
    rho_bdry_coords = get_boundary_coords()["rho"]
    for direction in ["south", "east", "north", "west"]:
        if (
            boundaries[direction]
            and wet_outside.isel(**rho_bdry_coords[direction]).any()
        ):
            raise ValueError(
                f"Some wet points on the {direction}ern boundary of the child grid lie "
                "outside the parent grid. Please use a larger parent grid or a smaller child grid."
            )

    # Wet points elsewhere, e.g. behind a closed boundary
    if wet_outside.any():
        eta, xi = np.nonzero(wet_outside.values)
        raise ValueError(
            f"{eta.size} wet points of the child grid lie outside the parent grid, at "
            f"eta_rho {eta.min()}-{eta.max()} and xi_rho {xi.min()}-{xi.max()}. "
            "Child grid points may extend beyond the parent grid only over land. "
            "Please use a larger parent grid or a smaller child grid."
        )

    n_land_outside = int(outside.sum())
    if n_land_outside > 0:
        logging.warning(
            f"{n_land_outside} land points of the child grid lie outside the parent grid "
            "and keep the child grid's own topography and mask."
        )


def _finalize_grid_datasets(
    parent_grid_ds: xr.Dataset, child_grid_ds: xr.Dataset
) -> tuple[xr.Dataset, xr.Dataset]:
    """Finalize the grid datasets by converting longitudes back to the [0, 360]
    range.

    Parameters
    ----------
    parent_grid_ds : xr.Dataset
        The parent grid dataset after modifications.

    child_grid_ds : xr.Dataset
        The child grid dataset after modifications.

    Returns
    -------
    tuple[xr.Dataset, xr.Dataset]
        The finalized parent and child grid datasets with longitudes wrapped to [0, 360].
    """
    parent_grid_ds = wrap_longitudes(parent_grid_ds, straddle=False)
    child_grid_ds = wrap_longitudes(child_grid_ds, straddle=False)

    return parent_grid_ds, child_grid_ds


def _apply_child_modification(
    parent_grid: Grid,
    child_grid: Grid,
    modifier: Callable,
    modifier_name: str,
    verbose: bool = False,
) -> xr.Dataset:
    """Shared logic for modifying child mask/topography."""
    with Timed(f"=== Modifying the child {modifier_name} ===", verbose=verbose):
        # Prepare datasets (fix dateline)
        parent_grid_ds, child_grid_ds = _prepare_grid_datasets(parent_grid, child_grid)

        # Apply modification function
        child_grid_ds = modifier(parent_grid_ds, child_grid_ds)

        # Restore longitudes to 0-360
        _, child_grid_ds = _finalize_grid_datasets(parent_grid_ds, child_grid_ds)

    return child_grid_ds


def _save_nesting_info(
    ds_nesting: xr.Dataset,
    filepath: str | Path,
    format: NetCDFFormat = DEFAULT_NETCDF_FORMAT,
) -> None:
    """Save the nesting information to NetCDF files.

    Parameters
    ----------
    filepath : Union[str, Path]
        The base path and filename for the output files. The filenames will include the specified path and the `.nc` extension.
    format : {"NETCDF4", "NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"}, optional
        NetCDF file format. Defaults to ``"NETCDF4"``.

    Returns
    -------
    List[Path]
        A list of `Path` objects for the saved files. Each element in the list corresponds to a file that was saved.
    """
    # Ensure filepath is a Path object
    filepath = Path(filepath)

    # Remove ".nc" suffix if present
    if filepath.suffix == ".nc":
        filepath = filepath.with_suffix("")

    dataset_list = [ds_nesting]
    output_filenames = [str(filepath)]

    save_datasets(dataset_list, output_filenames, format=format)


def compute_boundary_distance(
    child_mask, boundaries={"south": True, "east": True, "north": True, "west": True}
):
    """Computes a normalized distance field from the boundaries of a grid, given a mask
    and boundary conditions. The normalized distance values range from 0 (boundary) to 1
    (inner grid).

    Parameters
    ----------
    child_mask : xr.DataArray
        A 2D xarray DataArray representing the land/sea mask of the grid (1 for sea, 0 for land),
        with dimensions ("eta_rho", "xi_rho").
    boundaries : dict, optional
        A dictionary specifying which boundaries are open. Keys are "south", "east", "north", "west",
        with boolean values indicating whether the boundary is open. Edges follow the ROMS
        convention used throughout roms-tools (see `get_boundary_coords`): "south" and "north"
        are the first and last ``eta_rho`` rows, "west" and "east" the first and last ``xi_rho``
        columns.

    Returns
    -------
    xr.DataArray
        A 2D DataArray with normalized distance values, with dimensions ("eta_rho", "xi_rho").
        Values are 0 on open boundaries and rise to 1 in the interior.
    """
    dist = np.full_like(child_mask, 1e6, dtype=float)
    n_eta, n_xi = child_mask.shape
    n = max(n_eta, n_xi)

    # Normalized grid coordinates along each dimension.
    eta = np.arange(n_eta) / n
    xi = np.arange(n_xi) / n
    eta, xi = np.meshgrid(eta, xi, indexing="ij")

    trans = 0.05
    width = int(np.ceil(n * trans))

    # For each open edge, `dist` within a band of `width` cells along that edge is
    # the squared distance to the nearest wet boundary point. Edges follow the ROMS
    # convention used b_xi `get_boundary_coords`: south/north are the first/last
    # eta_rho rows, west/east the first/last xi_rho columns.
    if boundaries["south"]:
        b_eta = eta[0, :][child_mask[0, :] > 0]
        b_xi = xi[0, :][child_mask[0, :] > 0]
        for i in range(len(b_eta)):
            dtmp = (eta[:width, :] - b_eta[i]) ** 2 + (xi[:width, :] - b_xi[i]) ** 2
            dist[:width, :] = np.minimum(dist[:width, :], dtmp)

    if boundaries["east"]:
        b_eta = eta[:, -1][child_mask[:, -1] > 0]
        b_xi = xi[:, -1][child_mask[:, -1] > 0]
        for i in range(len(b_eta)):
            dtmp = (eta[:, n_xi - width : n_xi] - b_eta[i]) ** 2 + (
                xi[:, n_xi - width : n_xi] - b_xi[i]
            ) ** 2
            dist[:, n_xi - width : n_xi] = np.minimum(
                dist[:, n_xi - width : n_xi], dtmp
            )

    if boundaries["north"]:
        b_eta = eta[-1, :][child_mask[-1, :] > 0]
        b_xi = xi[-1, :][child_mask[-1, :] > 0]
        for i in range(len(b_eta)):
            dtmp = (eta[n_eta - width : n_eta, :] - b_eta[i]) ** 2 + (
                xi[n_eta - width : n_eta, :] - b_xi[i]
            ) ** 2
            dist[n_eta - width : n_eta, :] = np.minimum(
                dist[n_eta - width : n_eta, :], dtmp
            )

    if boundaries["west"]:
        b_eta = eta[:, 0][child_mask[:, 0] > 0]
        b_xi = xi[:, 0][child_mask[:, 0] > 0]
        for i in range(len(b_eta)):
            dtmp = (eta[:, :width] - b_eta[i]) ** 2 + (xi[:, :width] - b_xi[i]) ** 2
            dist[:, :width] = np.minimum(dist[:, :width], dtmp)

    dist = np.sqrt(dist)
    dist[dist > trans] = trans
    dist = dist / trans
    alpha = 0.5 - 0.5 * np.cos(np.pi * dist)

    alpha = xr.DataArray(alpha, dims=("eta_rho", "xi_rho"))

    return alpha


def modify_child_mask(
    parent_grid_ds: xr.Dataset,
    child_grid_ds: xr.Dataset,
    boundaries: dict = {"south": True, "east": True, "north": True, "west": True},
) -> xr.Dataset:
    """Adjust the child gridmask to align with the parent grid.

    The mask of the child grid is adjusted using a weighted sum based on the boundary distance.

    Parameters
    ----------
    parent_grid_ds : xarray.Dataset
        The parent grid dataset containing `mask_rho` (land-sea mask).

    child_grid_ds : xarray.Dataset
        The child grid dataset whose `mask_rho` will be modified.

    boundaries : dict, optional
        A dictionary specifying which boundaries should be modified. Expected keys:
        - `"south"` (bool): Whether to adjust the southern boundary.
        - `"east"` (bool): Whether to adjust the eastern boundary.
        - `"north"` (bool): Whether to adjust the northern boundary.
        - `"west"` (bool): Whether to adjust the western boundary.
        Defaults to modifying all boundaries.

    Returns
    -------
    xarray.Dataset
        The updated child grid dataset with modified mask (`mask_rho`).
    """
    # compute weight based on distance
    alpha = compute_boundary_distance(child_grid_ds["mask_rho"], boundaries)

    # update child mask to be weighted sum between original child and interpolated parent
    child_mask = _blend_parent_into_child(
        parent_grid_ds["mask_rho"], child_grid_ds["mask_rho"], alpha
    )
    attrs = child_grid_ds["mask_rho"].attrs

    mask = xr.where(child_mask >= 0.5, 1, 0).astype("int32")
    # mask edge points that have land just inside them
    child_grid_ds["mask_rho"] = mask * handle_boundaries(mask.copy())
    child_grid_ds["mask_rho"].attrs = attrs

    return child_grid_ds


def modify_child_topography(
    parent_grid_ds,
    child_grid_ds,
    boundaries={"south": True, "east": True, "north": True, "west": True},
    hmin=5.0,
) -> xr.Dataset:
    """Adjust the child grid topography to align with the parent grid.

    The topography of the child grid is adjusted using a weighted sum based on the boundary distance,
    and the depth values are clipped to enforce a minimum depth constraint.

    Parameters
    ----------
    parent_grid_ds : xarray.Dataset
        The parent grid dataset containing `h` (topography).

    child_grid_ds : xarray.Dataset
        The child grid dataset whose `h` will be modified.

    boundaries : dict, optional
        A dictionary specifying which boundaries should be modified. Expected keys:
        - `"south"` (bool): Whether to adjust the southern boundary.
        - `"east"` (bool): Whether to adjust the eastern boundary.
        - `"north"` (bool): Whether to adjust the northern boundary.
        - `"west"` (bool): Whether to adjust the western boundary.
        Defaults to modifying all boundaries.

    hmin : float, optional
        The minimum allowable ocean depth (in meters). Depth values in the modified
        child topography will be clipped to ensure they meet or exceed this value.
        Defaults to `5.0` meters.

    Returns
    -------
    xarray.Dataset
        The updated child grid dataset with modified topography (`h`).
    """
    # compute weight based on distance
    alpha = compute_boundary_distance(child_grid_ds["mask_rho"], boundaries)

    # update child topography to be weighted sum between original child and interpolated parent
    attrs = child_grid_ds["h"].attrs
    child_grid_ds["h"] = _blend_parent_into_child(
        parent_grid_ds["h"], child_grid_ds["h"], alpha
    )

    # Clip depth on modified child topography
    child_grid_ds["h"] = clip_depth(child_grid_ds["h"], hmin)
    child_grid_ds["h"].attrs = attrs

    return child_grid_ds


def interpolate_indices(
    parent_grid_ds: xr.Dataset,
    lon: xr.DataArray,
    lat: xr.DataArray,
    mask: xr.DataArray,
    direction: str,
    interpolators: tuple[LinearNDInterpolator, LinearNDInterpolator] | None = None,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Interpolate the parent indices to the child grid boundary.

    Uses the parent grid ``lon_rho``/``lat_rho`` coordinates to compute
    fractional i/j indices at child-boundary longitude/latitude points using
    linear interpolation. The function verifies that all ocean child points
    (based on ``mask``) lie within the parent grid and warns if child
    boundary points fall near the parent-grid edges. Land child points that fall
    outside the parent grid (i.e., interpolation returns NaN) are filled with
    ``-1e5``.

    Parameters
    ----------
    parent_grid_ds : xarray.Dataset
        Grid information of parent grid.
    lon : xarray.DataArray
        Longitudes of the child grid where interpolation is desired.
    lat : xarray.DataArray
        Latitudes of the child grid where interpolation is desired.
    mask: xarray.DataArray
        Mask for the child longitudes and latitudes under consideration.
    direction : str
        Boundary identifier (``"south"``, ``"north"``, ``"east"``, ``"west"``).
        Used for generating informative warnings or errors.
    interpolators : tuple[LinearNDInterpolator, LinearNDInterpolator], optional
        Pre-built ``(i_eta, i_xi)`` index interpolators from
        :func:`_build_parent_index_interpolators`. Passing them avoids rebuilding
        the parent triangulation on every call (e.g. once per boundary/grid
        location). If ``None``, they are built from ``parent_grid_ds``.
    Returns
    -------
    i : xarray.DataArray
        Interpolated i-indices for the child grid.
    j : xarray.DataArray
        Interpolated j-indices for the child grid.
    """
    lon_parent = parent_grid_ds.lon_rho

    # Build (or reuse) the parent (lon, lat) -> index interpolators. Reusing a
    # single triangulation across boundaries/grid locations avoids rebuilding it
    # on every call.
    if interpolators is None:
        interp_i_eta, interp_i_xi = _build_parent_index_interpolators(parent_grid_ds)
    else:
        interp_i_eta, interp_i_xi = interpolators

    # Interpolate the i and j indices
    i = interp_i_eta(lon.values, lat.values)
    j = interp_i_xi(lon.values, lat.values)

    i = xr.DataArray(i, dims=lon.dims)
    j = xr.DataArray(j, dims=lon.dims)

    # Check whether ocean child points fall outside the parent grid
    if (
        i.where(mask, other=0.0).isnull().any()
        or j.where(mask, other=0.0).isnull().any()
    ):
        raise ValueError(
            f"Some wet points on the {direction}ern boundary of the child grid lie "
            "outside the parent grid. Please use a larger parent grid or a smaller child grid."
        )

    # Try to fix NaNs if there only a few per boundary. Fix with out-of-bounds points is not valid.
    nxp, nyp = lon_parent.shape
    nan_idx = (
        i.isnull() | j.isnull() | (i > nxp - 2) | (i < 0) | (j > nyp - 2) | (j < 0)
    )

    idx = xr.DataArray(np.arange(i.size), dims=i.dims)

    # Interpolate indices for points that are invalid (NaN or out-of-bounds)
    if nan_idx.any() and not nan_idx.all():
        idx_tmp = idx.where(~nan_idx, drop=True)  # valid poins
        i_tmp = i.where(~nan_idx, drop=True)  # valid points
        j_tmp = j.where(~nan_idx, drop=True)  # valid points

        interp_i = interp1d(
            idx_tmp.values, i_tmp.values, kind="nearest", fill_value="extrapolate"
        )
        interp_j = interp1d(
            idx_tmp.values, j_tmp.values, kind="nearest", fill_value="extrapolate"
        )

        i[nan_idx.values] = interp_i(idx[nan_idx].values)
        j[nan_idx.values] = interp_j(idx[nan_idx].values)

    # This should only occur in rare edge cases
    if i.isnull().any() or j.isnull().any():
        raise ValueError(
            f"Mapping failed: the {direction}ern boundary of the child grid could not be "
            "mapped onto parent-grid indices. Please adjust the parent/child grid configuration."
        )

    # Warn if child boundary points are near the edges of the parent grid
    if (
        i.where(mask).min() < 0
        or i.where(mask).max() > nxp - 2
        or j.where(mask).min() < 0
        or j.where(mask).max() > nyp - 2
    ):
        logging.warning(
            f"Some wet points on the {direction}ern boundary of the child grid lie very close to the edges of the parent grid."
        )

    return i, j


def map_child_boundaries_onto_parent_grid_indices(
    parent_grid_ds: xr.Dataset,
    child_grid_ds: xr.Dataset,
    boundaries: dict[str, bool] = {
        "south": True,
        "east": True,
        "north": True,
        "west": True,
    },
    prefix: str = "child",
    period: float = 3600.0,
    include_bgc: bool = False,
    include_pressure_fluxes: bool = False,
    update_land_indices: bool = True,
) -> xr.Dataset:
    """Maps child grid boundary points onto absolute indices of the parent grid.

    This function interpolates the spatial indices of the child grid boundaries onto
    the parent grid, ensuring alignment between the two grids. It supports all four
    boundaries (south, east, north, and west) and considers different grid locations
    (`rho`, `u`, and `v`). Additionally, it updates land indices if they fall onto
    land points in the parent grid.

    Parameters
    ----------
    parent_grid_ds : xarray.Dataset
        The parent grid dataset containing longitude, latitude, and mask variables.

    child_grid_ds : xarray.Dataset
        The child grid dataset containing longitude, latitude, mask, and angle variables.

    boundaries : dict, optional
        A dictionary specifying which child boundaries should be mapped onto the parent grid.
        Keys should be `"south"`, `"east"`, `"north"`, and `"west"`, with boolean values
        indicating whether to process each boundary. Defaults to mapping all boundaries.

    prefix : str, optional
        A string prefix for naming the output variables in the resulting dataset.
        Defaults to `"child"`.

    period : float, optional
        The output period (in seconds) to be assigned to the mapped boundary indices.
        Defaults to `3600.0` (1 hour).

    include_bgc: bool, optional
        Whether to include BGC variables in the boundary outputs.

    include_pressure_fluxes: bool, optional
        Whether to include baroclinic pressure fluxes in boundary outputs. Defaults to `False`.

    update_land_indices : bool, optional
        If `True`, updates indices that fall on land in the parent grid to nearby ocean points.
        Defaults to `True`.

    Returns
    -------
    xarray.Dataset
        A dataset containing the mapped boundary indices for `rho`, `u`, and `v` grid points.
        - For `rho` points: Contains mapped `xi` and `eta` indices.
        - For `u` and `v` points: Contains mapped `xi`, `eta`, and angle values.
        - Attributes include long names, output variable names, units, and output period.
    """
    bdry_coords_dict = get_boundary_coords()

    # Build the parent (lon, lat) -> index interpolators once and reuse them for
    # every boundary and grid location, so the parent triangulation is not rebuilt
    # on each interpolate_indices call.
    interpolators = _build_parent_index_interpolators(parent_grid_ds)

    # add angles at u- and v-points

    child_grid_ds["angle_u"] = average_angle(
        child_grid_ds["angle"], interpolate_from_rho_to_u
    )
    child_grid_ds["angle_v"] = average_angle(
        child_grid_ds["angle"], interpolate_from_rho_to_v
    )

    ds = xr.Dataset()

    for direction in ["south", "east", "north", "west"]:
        if boundaries[direction]:
            for grid_location in ["rho", "u", "v"]:
                names = {
                    "latitude": f"lat_{grid_location}",
                    "longitude": f"lon_{grid_location}",
                    "mask": f"mask_{grid_location}",
                    "angle": f"angle_{grid_location}",
                }
                bdry_coords = bdry_coords_dict[grid_location]
                if grid_location == "rho":
                    suffix = "r"
                else:
                    suffix = grid_location

                lon_child = child_grid_ds[names["longitude"]].isel(
                    **bdry_coords[direction]
                )
                lat_child = child_grid_ds[names["latitude"]].isel(
                    **bdry_coords[direction]
                )

                mask_child = child_grid_ds[names["mask"]].isel(**bdry_coords[direction])

                i_eta, i_xi = interpolate_indices(
                    parent_grid_ds,
                    lon_child,
                    lat_child,
                    mask_child,
                    direction,
                    interpolators,
                )

                if update_land_indices and mask_child.sum() > 0:
                    i_eta, i_xi = update_indices_if_on_parent_land(
                        i_eta, i_xi, grid_location, parent_grid_ds, direction
                    )

                var_name = f"{prefix}_{direction}_{suffix}"
                if grid_location == "rho":
                    ds[var_name] = xr.concat([i_xi, i_eta], dim="two")
                    ds[var_name].attrs["long_name"] = (
                        f"{grid_location}-points of {direction}ern child boundary mapped onto parent (absolute) grid indices"
                    )
                    ds[var_name].attrs["units"] = "non-dimensional"
                    if include_bgc:
                        ds[var_name].attrs["output_vars"] = "zeta, temp, salt, bgc"
                    else:
                        ds[var_name].attrs["output_vars"] = "zeta, temp, salt"
                else:
                    angle_child = child_grid_ds[names["angle"]].isel(
                        **bdry_coords[direction]
                    )
                    ds[var_name] = xr.concat([i_xi, i_eta, angle_child], dim="three")
                    ds[var_name].attrs["long_name"] = (
                        f"{grid_location}-points  of {direction}ern child boundary mapped onto parent grid (absolute) indices and angle"
                    )
                    ds[var_name].attrs["units"] = "non-dimensional and radian"

                    if grid_location == "u":
                        ds[var_name].attrs["output_vars"] = (
                            "ubar, u, up" if include_pressure_fluxes else "ubar, u"
                        )
                    elif grid_location == "v":
                        ds[var_name].attrs["output_vars"] = (
                            "vbar, v, vp" if include_pressure_fluxes else "vbar, v"
                        )

                ds[var_name].attrs["output_period"] = period

    vars_to_drop = ["lat_rho", "lon_rho", "lat_u", "lon_u", "lat_v", "lon_v"]
    vars_to_drop_existing = [var for var in vars_to_drop if var in ds]
    ds = ds.drop_vars(vars_to_drop_existing)

    # Rename dimensions
    dims_to_rename = {
        dim: f"{prefix}_{dim}" for dim in ds.dims if dim not in ["two", "three"]
    }
    ds = ds.rename(dims_to_rename)

    return ds


# The interpolation stencils that ucla-roms builds for each child boundary point in
# `init_extract_data` (src/extract_data.F90), as (parent mask, xi offset, eta offset).
# An offset takes the point's absolute parent index (x, y), as stored in the nesting
# file, to the stencil's fractional index into that mask's array. ucla-roms shifts
# (x, y) by (+0.5, +0.5) to reach rho-points, then by (+0.5, 0) to reach u-points and
# by (0, +0.5) to reach v-points. Index 0 of mask_u along xi_u is ucla-roms' umask
# index 1, and index 0 of mask_v along eta_v is its vmask index 1, which takes 1 off
# the u-point xi offset and the v-point eta offset.
# - coef (every object): rho-points, for scalars, and for the angle and the vertical
#   remap thickness of u- and v-objects
# - coef_w (u-objects): rho-points west of the u-point, for the u remap thickness
# - coef_s (v-objects): rho-points south of the v-point, for the v remap thickness
# - cfu, cfv (u- and v-objects): u- and v-points, for both velocity components
class _Stencil(NamedTuple):
    mask: str
    xi_offset: float
    eta_offset: float


_COEF = _Stencil("mask_rho", xi_offset=0.5, eta_offset=0.5)
_COEF_W = _Stencil("mask_rho", xi_offset=-0.5, eta_offset=0.5)
_COEF_S = _Stencil("mask_rho", xi_offset=0.5, eta_offset=-0.5)
_CFU = _Stencil("mask_u", xi_offset=0.0, eta_offset=0.5)
_CFV = _Stencil("mask_v", xi_offset=0.5, eta_offset=0.0)
_UCLA_ROMS_EXTRACTION_STENCILS = {
    "rho": (_COEF,),
    "u": (_COEF, _COEF_W, _CFU, _CFV),
    "v": (_COEF, _COEF_S, _CFU, _CFV),
}


def _stencil_weight_sum(
    mask: np.ndarray, i_eta: np.ndarray, i_xi: np.ndarray
) -> np.ndarray:
    """Sum the mask-weighted bilinear weights of a stencil, as ucla-roms does.

    Mirrors `compute_coef` in ucla-roms (src/extract_data.F90), which multiplies the
    bilinear weight of each of the four cells around a fractional index by the cell's
    mask value and then divides by the sum. A zero sum is where ucla-roms divides by
    zero and writes NaN. A wet cell with zero weight adds nothing, and cells outside
    `mask` count as land.

    Parameters
    ----------
    mask : np.ndarray
        2-D mask, 1 over water and 0 over land, indexed [eta, xi].
    i_eta : np.ndarray
        Fractional eta indices into `mask`.
    i_xi : np.ndarray
        Fractional xi indices into `mask`, the same shape as `i_eta`.

    Returns
    -------
    np.ndarray
        The sum of the weighted mask values at each point.
    """
    n_eta, n_xi = mask.shape
    eta_lower = np.floor(i_eta).astype(int)
    xi_lower = np.floor(i_xi).astype(int)
    eta_weights = (1 - (i_eta - eta_lower), i_eta - eta_lower)
    xi_weights = (1 - (i_xi - xi_lower), i_xi - xi_lower)

    # A stencil can reach one cell past the parent grid: coef_w at the parent's
    # western edge reaches rho index -1. ucla-roms reads its halo there, which holds
    # no parent data, so such cells count as land here, rather than wrapping around
    # to the opposite edge as plain indexing would.
    weight_sum = np.zeros(np.shape(i_eta))
    for d_eta, eta_weight in enumerate(eta_weights):
        eta = eta_lower + d_eta
        for d_xi, xi_weight in enumerate(xi_weights):
            xi = xi_lower + d_xi
            inside = (eta >= 0) & (eta < n_eta) & (xi >= 0) & (xi < n_xi)
            cell = mask[np.clip(eta, 0, n_eta - 1), np.clip(xi, 0, n_xi - 1)]
            weight_sum += eta_weight * xi_weight * np.where(inside, cell, 0)
    return weight_sum


def update_indices_if_on_parent_land(
    i_eta: xr.DataArray,
    i_xi: xr.DataArray,
    grid_location: str,
    parent_grid_ds: xr.Dataset,
    direction: str,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Move child boundary points whose ucla-roms stencils are all parent land.

    ucla-roms interpolates parent fields onto each child boundary point with the
    stencils it builds in `init_extract_data`: a rho-point stencil for every point,
    and for u- and v-points also a second rho-point stencil for the vertical remap
    and the u- and v-point stencils. Where any of these stencils holds no wet parent
    cell with nonzero weight, ucla-roms writes NaN into the child boundary file. Such
    points take the parent indices of the nearest valid point on the same boundary.

    Parameters
    ----------
    i_eta : xarray.DataArray
        Interpolated i_eta-indices for the child grid.
    i_xi : xarray.DataArray
        Interpolated i_xi-indices for the child grid.
    grid_location : str
        Location type ('rho', 'u', 'v').
    parent_grid_ds : xarray.Dataset
        Grid information of parent grid.
    direction : str
        Boundary identifier (``"south"``, ``"north"``, ``"east"``, ``"west"``),
        used in the error message.

    Returns
    -------
    i_eta : xarray.DataArray
        Updated i_eta-indices for the child grid.
    i_xi : xarray.DataArray
        Updated i_xi-indices for the child grid.

    Raises
    ------
    ValueError
        If no point on the boundary has a wet parent cell in every stencil.
    """
    valid_points = np.ones(i_eta.shape, dtype=bool)
    for stencil in _UCLA_ROMS_EXTRACTION_STENCILS[grid_location]:
        weight_sum = _stencil_weight_sum(
            parent_grid_ds[stencil.mask].values,
            i_eta.values + stencil.eta_offset,
            i_xi.values + stencil.xi_offset,
        )
        valid_points &= weight_sum > 0

    if not valid_points.any():
        raise ValueError(
            f"Every {grid_location}-point on the {direction}ern boundary of the child "
            "grid maps onto parent land, so ucla-roms would have no wet parent cell "
            "to interpolate from. Move the child grid so this boundary lies over "
            "parent ocean."
        )

    x_mod = np.arange(len(valid_points))[valid_points]
    i_eta_mod = i_eta[valid_points]
    i_xi_mod = i_xi[valid_points]

    # Move the invalid points to the indices of the nearest valid point
    indx = np.where(~valid_points)[0]
    if len(indx) > 0:
        i_eta_interp = interp1d(
            x_mod, i_eta_mod, kind="nearest", fill_value="extrapolate"
        )
        i_xi_interp = interp1d(
            x_mod, i_xi_mod, kind="nearest", fill_value="extrapolate"
        )

        i_eta[indx] = i_eta_interp(indx)
        i_xi[indx] = i_xi_interp(indx)

    return i_eta, i_xi
