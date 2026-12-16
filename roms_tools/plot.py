from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Literal, cast

import cartopy.crs as ccrs
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure

from roms_tools.regrid import LateralRegridFromROMS, VerticalRegrid
from roms_tools.utils import (
    generate_coordinate_range,
    infer_nominal_horizontal_resolution,
    normalize_longitude,
    remove_edge_nans,
)
from roms_tools.vertical_coordinate import compute_depth_coordinates

LABEL_COLOR = "k"
LABEL_SZ = 10
FONT_SZ = 10

# Most data points plot_topography_comparison draws; more are thinned evenly, and
# the panel's title says so.
MAX_COMPARISON_POINTS = 1_000_000


def _add_gridlines(ax: Axes) -> None:
    """Add styled gridlines with latitude and longitude labels to the plot.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to which gridlines will be added.
    """
    gridlines = ax.gridlines(
        draw_labels=True, linewidth=0.5, color="gray", alpha=0.7, linestyle="--"
    )
    gridlines.top_labels = False  # Hide top labels
    gridlines.right_labels = False  # Hide right labels
    gridlines.xlabel_style = {
        "size": LABEL_SZ,
        "color": LABEL_COLOR,
    }  # Customize longitude label style
    gridlines.ylabel_style = {
        "size": LABEL_SZ,
        "color": LABEL_COLOR,
    }  # Customize latitude label style


def plot_2d_horizontal_field(
    field: xr.DataArray,
    depth_contours: bool = False,
    c: str = "k",
    title: str = "",
    with_dim_names: bool = False,
    plot_data: bool = True,
    add_colorbar: bool = True,
    kwargs: dict[str, Any] | None = None,
    ax: Axes | None = None,
    return_mesh: bool = False,
) -> Figure | None | tuple[Figure | None, Axes, QuadMesh]:
    """Plot a grid or field on a map using Cartopy projection.

    Supports adding depth contours, if desired.

    Parameters
    ----------
    field : xarray.DataArray
        The field to plot.
    depth_contours : bool, optional
        If True, adds depth contours to the plot.
    c : str, optional
        Color for the boundary plot (default is "k").
    title : str, optional
        Title of the plot.
    plot_data : bool, optional
        If True, plots the provided field data on the map. If False, only the grid
        boundaries and optional depth contours are plotted. Default is True.
    add_colorbar : bool, optional
        If True, add colobar.
    kwargs : dict, optional
        Additional keyword arguments to pass to `pcolormesh` (e.g., colormap or color limits).
    ax : matplotlib.axes.Axes, optional
        Pre-existing axes to draw the plot on. If None, a new figure and axes are created.
    return_mesh : bool, optional
        If True, return ``(fig, ax, mesh)`` where ``mesh`` is the ``pcolormesh`` artist.

    Returns
    -------
    matplotlib.figure.Figure or tuple, optional
        If ``return_mesh`` is False, the figure when ``ax`` is None; otherwise None.
        If ``return_mesh`` is True, ``(fig, ax, mesh)``.

    Raises
    ------
    NotImplementedError
        If the domain contains the North or South Pole.
    """
    fig: Figure | None = None
    mesh: QuadMesh | None = None

    field = field.squeeze()
    lon_deg = field.lon
    lat_deg = field.lat

    trans = get_projection(lon_deg, lat_deg)

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(13, 7), subplot_kw={"projection": trans})

    _add_boundary_to_ax(ax, lon_deg, lat_deg, trans, c, with_dim_names=with_dim_names)

    if plot_data:
        mesh = _add_field_to_ax(
            ax,
            lon_deg,
            lat_deg,
            field,
            depth_contours,
            add_colorbar=add_colorbar,
            kwargs=kwargs,
        )

    _add_gridlines(ax)

    ax.set_title(title)

    if return_mesh:
        if mesh is None:
            raise ValueError("return_mesh=True requires plot_data=True.")
        return fig, ax, mesh
    return fig


def plot_nesting(parent_grid, child_grid, with_dim_names=False):
    """Plots nested parent and child grids with boundary overlays and grid masking.

    Parameters
    ----------
    parent_grid : Grid
        The parent grid object with a dataset containing `lon_rho`, `lat_rho`, and `mask_rho` variables.
    child_grid : Grid
        The child grid object with a dataset containing `lon_rho` and `lat_rho` variables.
    with_dim_names : bool, optional
        Whether to include dimension names in the plotted grid boundaries. Defaults to False.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure displaying the parent and child grid boundaries, mask,
        and additional map features.
    """
    parent_lon_deg = parent_grid.ds["lon_rho"]
    parent_lat_deg = parent_grid.ds["lat_rho"]

    child_lon_deg = child_grid.ds["lon_rho"]
    child_lat_deg = child_grid.ds["lat_rho"]

    parent_straddle = parent_grid.straddle

    if parent_straddle:
        parent_lon_deg = xr.where(
            parent_lon_deg > 180, parent_lon_deg - 360, parent_lon_deg
        )
        child_lon_deg = xr.where(
            child_lon_deg > 180, child_lon_deg - 360, child_lon_deg
        )

    trans = get_projection(parent_lon_deg, parent_lat_deg)

    fig, ax = plt.subplots(1, 1, figsize=(13, 7), subplot_kw={"projection": trans})

    _add_boundary_to_ax(
        ax,
        parent_lon_deg,
        parent_lat_deg,
        trans,
        c="r",
        label="parent grid",
        with_dim_names=with_dim_names,
    )

    _add_boundary_to_ax(
        ax,
        child_lon_deg,
        child_lat_deg,
        trans,
        c="g",
        label="child grid",
        with_dim_names=with_dim_names,
    )

    _add_gridlines(ax)
    ax.coastlines()

    ax.legend(loc="best")

    plt.show()


def section_plot(
    field: xr.DataArray,
    interface_depth: xr.DataArray | None = None,
    title: str = "",
    yincrease: bool | None = False,
    kwargs: dict = {},
    ax: Axes | None = None,
):
    """Plots a vertical section of a field with optional interface depths.

    Parameters
    ----------
    field : xarray.DataArray
        The field to plot, typically representing a vertical section of ocean data.
    interface_depth : xarray.DataArray, optional
        Interface depth values to overlay on the plot, useful for visualizing vertical layers.
        Defaults to None.
    title : str, optional
        Title of the plot. Defaults to an empty string.
    yincrease : bool or None, optional
        Whether to orient the y-axis with increasing values upward.
        If True, y-values increase upward (standard).
        If False, y-values decrease upward (inverted).
        If None (default), behavior is equivalent to False (inverted axis).
    kwargs : dict, optional
        Additional keyword arguments to pass to `xarray.plot`. Defaults to an empty dictionary.
    ax : matplotlib.axes.Axes, optional
        Pre-existing axes to draw the plot on. If None, a new figure and axes are created.

    Returns
    -------
    matplotlib.figure.Figure, optional
        The generated figure with the plotted section, only returned if `ax` is None.

    Raises
    ------
    ValueError
        If no dimension in `field.dims` starts with any of the recognized horizontal dimension
        prefixes (`eta_rho`, `eta_v`, `xi_rho`, `xi_u`, `lat`, `lon`).
    ValueError
        If no coordinate in `field.coords` starts with either `layer` or `interface`.

    Notes
    -----
    - NaN values at the horizontal ends are dropped before plotting.
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    if yincrease is None:
        yincrease = False

    dims_to_check = ["eta_rho", "eta_v", "xi_rho", "xi_u", "lat", "lon"]
    try:
        xdim = next(
            dim
            for dim in field.dims
            if any(dim.startswith(prefix) for prefix in dims_to_check)
        )
    except StopIteration:
        raise ValueError(
            "None of the dimensions found in field.dims starts with (eta_rho, eta_v, xi_rho, xi_u, lat, lon)"
        )

    depths_to_check = [
        "layer",
        "interface",
    ]
    try:
        depth_label = next(
            depth_label
            for depth_label in field.coords
            if any(depth_label.startswith(prefix) for prefix in depths_to_check)
        )
    except StopIteration:
        raise ValueError(
            "None of the coordinates found in field.coords starts with (layer_depth, interface_depth)"
        )

    # Handle NaNs on either horizontal end
    field = field.where(~field[depth_label].isnull(), drop=True)

    more_kwargs = {"x": xdim, "y": depth_label, "yincrease": yincrease}

    field.plot(**kwargs, **more_kwargs, ax=ax)

    if interface_depth is not None:
        layer_key = "s_rho" if "s_rho" in interface_depth.dims else "s_w"

        for i in range(len(interface_depth[layer_key])):
            ax.plot(
                interface_depth[xdim], interface_depth.isel({layer_key: i}), color="k"
            )
    # Fill everything below the bathymetry line in gray
    ax.fill_between(
        field[xdim],
        field[depth_label][0],
        y2=ax.get_ylim()[0],
        color="gray",
    )

    ax.set_title(title)
    ax.set_ylabel("Depth [m]")

    if xdim == "lon":
        xlabel = "Longitude [°E]"
    elif xdim == "lat":
        xlabel = "Latitude [°N]"
    else:
        xlabel = xdim
    ax.set_xlabel(xlabel)

    if ax is None:
        return fig


def profile_plot(
    field: xr.DataArray,
    title: str = "",
    yincrease: bool | None = False,
    ax: Axes | None = None,
):
    """Plots a vertical profile of the given field against depth.

    This function generates a profile plot by plotting the field values against
    depth. It automatically detects the appropriate depth coordinate and
    reverses the y-axis to follow the convention of increasing depth downward.

    Parameters
    ----------
    field : xarray.DataArray
        The field to plot, typically representing vertical profile data.
    title : str, optional
        Title of the plot. Defaults to an empty string.
    yincrease : bool or None, optional
        Whether to orient the y-axis with increasing values upward.
        If True, y-values increase upward (standard).
        If False, y-values decrease upward (inverted).
        If None (default), behavior is equivalent to False (inverted axis).
    ax : matplotlib.axes.Axes, optional
        Pre-existing axes to draw the plot on. If None, a new figure and axes are created.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure with the plotted profile, only returned if `ax` is None.

    Raises
    ------
    ValueError
        If no coordinate in `field.coords` starts with either `layer_depth` or `interface_depth`.

    Notes
    -----
    - The y-axis is inverted to ensure that depth increases downward.
    """
    if yincrease is None:
        yincrease = False

    depths_to_check = [
        "layer_depth",
        "interface_depth",
    ]
    try:
        depth_label = next(
            depth_label
            for depth_label in field.coords
            if any(depth_label.startswith(prefix) for prefix in depths_to_check)
        )
    except StopIteration:
        raise ValueError(
            "None of the coordinates found in field.coords starts with (layer_depth, interface_depth)"
        )

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(4, 7))
    kwargs = {"y": depth_label, "yincrease": yincrease}
    field.plot(ax=ax, linewidth=2, **kwargs)
    ax.set_title(title)
    ax.set_ylabel("Depth [m]")
    ax.grid()

    if ax is None:
        return fig


def line_plot(
    field: xr.DataArray,
    title: str = "",
    ax: Axes | None = None,
    yincrease: bool | None = False,
):
    """Plots a line graph of the given field with grey vertical bars indicating NaN
    regions.

    Parameters
    ----------
    field : xarray.DataArray
        The field to plot, typically a 1D or 2D field with one spatial dimension.
    title : str, optional
        Title of the plot. Defaults to an empty string.
    ax : matplotlib.axes.Axes, optional
        Pre-existing axes to draw the plot on. If None, a new figure and axes are created.
    yincrease : bool, optional
        Whether to orient the y-axis with increasing values upward.
        If True, y-values increase upward (standard).
        If False, y-values decrease upward (inverted).
        If None (default), behavior is equivalent to True (standard axis).

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure with the plotted data and highlighted NaN regions, only
        returned if `ax` is None.

    Raises
    ------
    ValueError
        If none of the dimensions in `field.dims` starts with one of the expected
        prefixes: `eta_rho`, `eta_v`, `xi_rho`, `xi_u`, `lat`, or `lon`.

    Notes
    -----
    - NaN regions are identified and marked using `axvspan` with a grey shade.
    """
    if yincrease is None:
        yincrease = True
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(7, 4))

    field.plot(ax=ax, linewidth=2, yincrease=yincrease)

    # Loop through the NaNs in the field and add grey vertical bars
    dims_to_check = ["eta_rho", "eta_v", "xi_rho", "xi_u", "lat", "lon"]
    try:
        xdim = next(
            dim
            for dim in field.dims
            if any(dim.startswith(prefix) for prefix in dims_to_check)
        )
    except StopIteration:
        raise ValueError(
            "None of the dimensions found in field.dims starts with (eta_rho, eta_v, xi_rho, xi_u, lat, lon)"
        )

    nan_mask = np.isnan(field.values)
    nan_indices = np.where(nan_mask)[0]

    if len(nan_indices) > 0:
        # Add grey vertical bars for each NaN region
        start_idx = nan_indices[0]
        for idx in range(1, len(nan_indices)):
            if nan_indices[idx] != nan_indices[idx - 1] + 1:
                ax.axvspan(
                    field[xdim][start_idx],
                    field[xdim][nan_indices[idx - 1] + 1],
                    color="gray",
                    alpha=0.3,
                )
                start_idx = nan_indices[idx]
        # Add the last region of NaNs, making sure we don't go out of bounds
        ax.axvspan(
            field[xdim][start_idx],
            field[xdim][nan_indices[-1]],
            color="gray",
            alpha=0.3,
        )

    # Set plot title and grid
    ax.set_title(title)
    ax.grid()
    ax.set_xlim([field[xdim][0], field[xdim][-1]])

    if xdim == "lon":
        xlabel = "Longitude [°E]"
    elif xdim == "lat":
        xlabel = "Latitude [°N]"
    else:
        xlabel = xdim
    ax.set_xlabel(xlabel)

    if ax is None:
        return fig


def plot_topography_comparison(
    data_z: xr.DataArray,
    grid_ds: xr.Dataset,
    data_name: str,
    include_data_points: bool = False,
    save_path: str | None = None,
) -> None:
    """Plot topography data beside the grid's bathymetry, with the same map extent.

    The left panel shows the data at its own positions, and the right panel the
    bathymetry ``h`` on the grid. Both panels show the right panel's extent and
    share one color scale of depth; land, and data cells without a depth, are gray.

    Parameters
    ----------
    data_z : xr.DataArray
        Elevation in meters (negative below sea level) with ``lat`` and ``lon``
        coordinates in degrees: on (lat, lon) for gridded data, or on ``point`` for
        scattered points. More than ``MAX_COMPARISON_POINTS`` points are thinned
        evenly.
    grid_ds : xr.Dataset
        The grid dataset, with ``h``, the rho-point coordinates and mask, and the
        ``straddle`` attribute.
    data_name : str
        Name of the data, for the left panel's title.
    include_data_points : bool, optional
        If True, mark the position of each data point on the right panel. Default
        is False.
    save_path : str, optional
        File path to save the plot. If None, the plot is shown interactively.
        Default is None.
    """
    prepared = prepare_field_for_plot(
        field=grid_ds["h"], grid_ds=grid_ds, cmap_name="YlGnBu"
    )
    h = prepared.field

    depth = -data_z
    gridded = depth.ndim == 2
    n_points = depth.size
    stride = int(np.ceil(n_points / MAX_COMPARISON_POINTS))
    if gridded:
        step = int(np.ceil(np.sqrt(stride)))
        thinned = f", every {step}th row and column shown" if step > 1 else ""
        data_title = f"{depth.sizes['lat']} x {depth.sizes['lon']} grid{thinned}"
        depth = depth.isel(lat=slice(None, None, step), lon=slice(None, None, step))
        lon, lat = np.meshgrid(depth.lon.values, depth.lat.values)
    else:
        depth = depth.isel(point=slice(None, None, stride))
        lon, lat = depth.lon.values, depth.lat.values
        thinned = f", every {stride}th shown" if stride > 1 else ""
        data_title = f"{n_points:,} points{thinned}"

    # Data at or above sea level is land: gray, like the land in the grid and the
    # cells without data. The color scale runs over the water in the grid and in
    # the data inside the grid's lat/lon box; the data around it is cut off.
    values = np.where(depth.values > 0, depth.values, np.nan)
    lon_min, lon_max = float(h.lon.min()), float(h.lon.max())
    in_box = (
        (lat >= float(h.lat.min()))
        & (lat <= float(h.lat.max()))
        & ((lon - lon_min) % 360 <= lon_max - lon_min)
    )
    shown = values[in_box & np.isfinite(values)]
    vmin = min(float(h.min()), float(shown.min(initial=np.inf)))
    vmax = max(float(h.max()), float(shown.max(initial=-np.inf)))
    kwargs = {"cmap": prepared.kwargs["cmap"], "vmin": vmin, "vmax": vmax}
    water = values[np.isfinite(values)]
    below = bool(water.min(initial=np.inf) < vmin)
    above = bool(water.max(initial=-np.inf) > vmax)
    extend = ("neither", "min", "max", "both")[below + 2 * above]
    # Markers fill the panel for many points and stay visible for few
    n_shown = lon.size
    marker_size = float(np.clip(100_000 / n_shown, 1, 20))
    point_size = float(np.clip(2_000 / n_shown, 0.05, 4))

    trans = get_projection(h.lon, h.lat)
    fig, (ax_data, ax_grid) = plt.subplots(
        1, 2, layout="constrained", subplot_kw={"projection": trans}
    )
    result = plot_2d_horizontal_field(
        field=h,
        title="Grid bathymetry h",
        add_colorbar=False,
        kwargs=kwargs,
        ax=ax_grid,
        return_mesh=True,
    )
    mesh = cast(tuple[Figure | None, Axes, QuadMesh], result)[2]
    xlim, ylim = ax_grid.get_xlim(), ax_grid.get_ylim()

    proj = ccrs.PlateCarree()
    if gridded:
        ax_data.pcolormesh(lon, lat, values, transform=proj, **kwargs)
    else:
        ax_data.scatter(
            lon,
            lat,
            c=values,
            s=marker_size,
            linewidths=0,
            transform=proj,
            plotnonfinite=True,
            rasterized=True,
            **kwargs,
        )
    _add_boundary_to_ax(ax_data, h.lon, h.lat, trans)
    _add_gridlines(ax_data)
    ax_data.set_title(f"Topography data: {data_name}\n{data_title}")

    if include_data_points:
        ax_grid.scatter(
            lon,
            lat,
            s=point_size,
            c="k",
            linewidths=0,
            transform=proj,
            rasterized=True,
        )
        ax_grid.set_title("Grid bathymetry h, with the data points")

    for ax in (ax_data, ax_grid):
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
    fig.colorbar(mesh, ax=[ax_data, ax_grid], label="Depth [m]", extend=extend)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")


def _get_edge(
    arr: xr.DataArray, dim_name: str, pos: Literal["start", "end"]
) -> xr.DataArray:
    """Extract the first ("start") or last ("end") slice along the given dimension."""
    if pos == "start":
        return arr.isel({dim_name: 0})

    if pos == "end":
        return arr.isel({dim_name: -1})

    raise ValueError("pos must be `start` or `end`")


def _add_boundary_to_ax(
    ax, lon_deg, lat_deg, trans, c="k", label="", with_dim_names=False
):
    """Plots a grid or field on a map with optional depth contours.

    Parameters
    ----------
    ax : matplotlib.axes._axes.Axes
        The axes on which to plot the data (Cartopy axis with projection).

    lon_deg : np.ndarray
        Longitude values in degrees.

    lat_deg : np.ndarray
        Latitude values in degrees.

    trans : cartopy.crs.Projection
        The projection for transforming coordinates.

    c : str, optional
        Color of the grid boundary (default is 'k').
    """
    proj = ccrs.PlateCarree()

    xi_dim = next(d for d in lon_deg.dims if d.startswith("xi_"))
    eta_dim = next(d for d in lon_deg.dims if d.startswith("eta_"))

    edges = [
        (
            _get_edge(lon_deg, xi_dim, "start"),
            _get_edge(lat_deg, xi_dim, "start"),
            r"$\eta$",
        ),  # left
        (
            _get_edge(lon_deg, xi_dim, "end"),
            _get_edge(lat_deg, xi_dim, "end"),
            r"$\eta$",
        ),  # right
        (
            _get_edge(lon_deg, eta_dim, "start"),
            _get_edge(lat_deg, eta_dim, "start"),
            r"$\xi$",
        ),  # bottom
        (
            _get_edge(lon_deg, eta_dim, "end"),
            _get_edge(lat_deg, eta_dim, "end"),
            r"$\xi$",
        ),  # top
    ]

    for i, (lon, lat, dim_name) in enumerate(edges):
        ax.plot(lon, lat, transform=proj, c=c, label=label if i == 0 else None)

        if with_dim_names:
            # Get start and end point
            start_lon = float(lon[0])
            start_lat = float(lat[0])
            end_lon = float(lon[-1])
            end_lat = float(lat[-1])

            # Midpoint of the edge
            mid_lon = float(lon[len(lon) // 2])
            mid_lat = float(lat[len(lat) // 2])

            # Direction of edge (unit vector)
            dx = end_lon - start_lon
            dy = end_lat - start_lat
            norm = np.hypot(dx, dy)
            if norm == 0:
                continue
            ux = dx / norm
            uy = dy / norm

            # Arrowhead only (zero-length shaft)
            head_size = 0.02 * norm
            ax.annotate(
                "",
                xy=(mid_lon + ux * head_size, mid_lat + uy * head_size),
                xytext=(mid_lon, mid_lat),
                transform=proj,
                arrowprops=dict(
                    arrowstyle="->",
                    color=c,
                    lw=1.5,
                    mutation_scale=20,
                ),
            )

            # Label position on edge
            label_lon = float(lon[len(lon) // 4 * 3])
            label_lat = float(lat[len(lat) // 4 * 3])

            ax.text(
                label_lon,
                label_lat,
                dim_name,
                transform=proj,
                color=c,
                fontsize=FONT_SZ,
                ha="center",
                va="center",
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.7,
                    boxstyle="round,pad=0.2",
                ),
            )


def _add_field_to_ax(
    ax,
    lon_deg,
    lat_deg,
    field,
    depth_contours=False,
    add_colorbar=True,
    kwargs: dict[str, Any] | None = None,
) -> QuadMesh:
    """Plots a grid or field on a map with optional depth contours.

    Parameters
    ----------
    ax : matplotlib.axes._axes.Axes
        The axes on which to plot the data (Cartopy axis with projection).

    lon_deg : np.ndarray
        Longitude values in degrees.

    lat_deg : np.ndarray
        Latitude values in degrees.

    field : xarray.DataArray, optional
        Field data to plot (e.g., temperature, salinity). If None, only the grid is plotted.

    depth_contours : bool, optional
        If True, adds depth contours to the plot.

    add_colorbar : bool, optional
        If True, add colobar.

    kwargs : dict, optional
        Additional keyword arguments passed to `pcolormesh` (e.g., colormap, limits).

    Notes
    -----
    - If `depth_contours` is True, the `layer_depth` of `field` is used to add contours.
    """
    proj = ccrs.PlateCarree()
    if kwargs is None:
        kwargs = {}

    p = ax.pcolormesh(lon_deg, lat_deg, field, transform=proj, **kwargs)
    if hasattr(field, "long_name") and hasattr(field, "units"):
        label = f"{field.long_name} [{field.units}]"
    elif hasattr(field, "Long_name"):
        # this is the case for matlab generated grids
        label = f"{field.Long_name} [{field.units}]"
    else:
        label = ""
    if add_colorbar:
        plt.colorbar(p, label=label)

    if depth_contours and "layer_depth" in field.coords:
        cs = ax.contour(lon_deg, lat_deg, field.layer_depth, transform=proj, colors="k")
        ax.clabel(cs, inline=True, fontsize=FONT_SZ)

    return p


def get_projection(lon: xr.DataArray, lat: xr.DataArray):
    """
    Return a Cartopy projection appropriate for the given lon/lat domain.

    - Raises an error if the domain includes either pole.
    - Uses PlateCarree if the longitudinal span > 90°.
    - Otherwise uses NearsidePerspective centered on the domain.

    Parameters
    ----------
    lon, lat : xr.DataArray
        Longitude and latitude values in degrees.

    Returns
    -------
    cartopy.crs.Projection
        The chosen Cartopy projection.
    """
    # check if North or South pole are in domain
    if lat.max() > 89 or lat.min() < -89:
        raise NotImplementedError(
            "Plotting is not implemented for the case that the domain contains the North or South pole."
        )

    if lon.max() - lon.min() > 90:
        return ccrs.PlateCarree(central_longitude=lon.mean().values)
    else:
        return ccrs.NearsidePerspective(
            central_longitude=lon.mean().values, central_latitude=lat.mean().values
        )


def _validate_plot_inputs(
    field: xr.DataArray,
    s: int | None,
    eta: int | None,
    xi: int | None,
    depth: float | None,
    lat: float | None,
    lon: float | None,
    include_boundary: bool,
) -> None:
    """Validate input parameters for the plot method.

    Parameters
    ----------
    field : xr.DataArray
        Input data to be plotted.
    s : int, float, or None
        Depth level index or value for the s-coordinate. Use None for surface plotting.
    eta : int or None
        Eta index for ROMS grid selection. Must be within bounds.
    xi : int or None
        Xi index for ROMS grid selection. Must be within bounds.
    depth : int, float, or None
        Depth value for slicing. Not yet implemented.
    lat : float or None
        Latitude value for slicing. Must be specified with `lon` if provided.
    lon : float or None
        Longitude value for slicing. Must be specified with `lat` if provided.
    include_boundary : bool
        Whether to include boundary points when selecting grid indices.

    Raises
    ------
    ValueError
        If conflicting dimensions are specified.
        If eta or xi indices are out of bounds.
        If eta or xi lie on the boundary when `include_boundary=False`.
    """
    # Check conflicting dimension choices
    if s is not None and depth is not None:
        raise ValueError(
            "Conflicting input: You cannot specify both 's' and 'depth' at the same time."
        )
    if any([eta is not None, xi is not None]) and any(
        [lat is not None, lon is not None]
    ):
        raise ValueError(
            "Conflicting input: You cannot specify 'lat' or 'lon' simultaneously with 'eta' or 'xi'."
        )

    # 3D fields: Check for valid dimension specification
    if len(field.dims) == 3:
        if all(val is None for val in [s, eta, xi, depth, lat, lon]):
            raise ValueError(
                "Invalid input: For 3D fields, you must specify at least one of the dimensions 's', 'eta', 'xi', 'depth', 'lat', or 'lon'."
            )
        if sum([dim is not None for dim in [s, eta, xi, depth, lat, lon]]) > 2:
            raise ValueError(
                "Ambiguous input: For 3D fields, specify at most two of 's', 'eta', 'xi', 'depth', 'lat', or 'lon'. Specifying more than two is not allowed."
            )

    # 2D fields: Check for conflicts in dimension choices
    if len(field.dims) == 2:
        if s is not None:
            raise ValueError("Vertical dimension 's' should be None for 2D fields.")
        if depth is not None:
            raise ValueError("Vertical dimension 'depth' should be None for 2D fields.")
        if all([eta is not None, xi is not None]):
            raise ValueError(
                "Conflicting input: For 2D fields, specify only one dimension, either 'eta' or 'xi', not both."
            )
        if all([lat is not None, lon is not None]):
            raise ValueError(
                "Conflicting input: For 2D fields, specify only one dimension, either 'lat' or 'lon', not both."
            )

    # Check that indices are within bounds
    if eta is not None:
        dim = "eta_rho" if "eta_rho" in field.dims else "eta_v"
        if eta >= len(field[dim]):
            raise ValueError(
                f"Invalid eta index: {eta} is out of bounds. Must be less than {len(field[dim])}."
            )
        if not include_boundary:
            if eta == 0 or eta == len(field[dim]) - 1:
                raise ValueError(
                    f"Invalid eta index: {eta} lies on the boundary, which is excluded when `include_boundary = False`. "
                    "Either set `include_boundary = True`, or adjust eta to avoid boundary values."
                )

    if xi is not None:
        dim = "xi_rho" if "xi_rho" in field.dims else "xi_u"
        if not xi < len(field[dim]):
            raise ValueError(
                f"Invalid eta index: {xi} is out of bounds. Must be less than {len(field[dim])}."
            )
        if not include_boundary:
            if xi == 0 or xi == len(field[dim]) - 1:
                raise ValueError(
                    f"Invalid xi index: {xi} lies on the boundary, which is excluded when `include_boundary = False`. "
                    "Either set `include_boundary = True`, or adjust eta to avoid boundary values."
                )


def _set_plotting_kwargs(field: xr.DataArray, cmap_name: str) -> dict[str, Any]:
    """Return vmin, vmax, and colormap for plotting."""
    if cmap_name == "RdBu_r":
        vmax = max(field.max().values, -field.min().values)
        vmin = -vmax
    else:
        vmax = field.max().values
        vmin = field.min().values

    cmap = plt.colormaps.get_cmap(cmap_name)
    cmap.set_bad(color="gray")

    return {"vmax": vmax, "vmin": vmin, "cmap": cmap}


@dataclass
class PreparedPlotField:
    """Processed ROMS field and metadata for plotting or animation."""

    field: xr.DataArray
    title: str
    kwargs: dict[str, Any]
    plot_kind: Literal["horizontal", "section", "profile", "line"]
    depth_contours: bool = False
    with_dim_names: bool = False
    interface_depth: xr.DataArray | None = None
    max_nr_layer_contours: int | None = 10
    lateral_regrid: Any = None


def prepare_field_for_plot(
    field: xr.DataArray,
    grid_ds: xr.DataArray,
    zeta: xr.DataArray | float = 0.0,
    s: int | None = None,
    eta: int | None = None,
    xi: int | None = None,
    depth: float | None = None,
    lat: float | None = None,
    lon: float | None = None,
    include_boundary: bool = True,
    depth_contours: bool = False,
    layer_contours: bool = False,
    max_nr_layer_contours: int | None = 10,
    use_coarse_grid: bool = False,
    with_dim_names: bool = False,
    apply_mask: bool = True,
    cmap_name: str = "YlOrRd",
    lateral_regrid: Any = None,
) -> PreparedPlotField:
    """Prepare a single-time ROMS field for plotting (shared by ``plot`` and movies)."""
    _validate_plot_inputs(field, s, eta, xi, depth, lat, lon, include_boundary)

    if "straddle" not in grid_ds.attrs:
        raise AttributeError("Grid dataset must have a 'straddle' attribute.")

    straddle = grid_ds.attrs["straddle"]
    straddle = straddle == "True"  # convert string 'True' / 'False' into boolean

    # Get horizontal dimensions and grid location
    horizontal_dims_dict = {
        "rho": {"eta": "eta_rho", "xi": "xi_rho"},
        "u": {"eta": "eta_rho", "xi": "xi_u"},
        "v": {"eta": "eta_v", "xi": "xi_rho"},
    }
    for loc, horizontal_dims in horizontal_dims_dict.items():
        if all(dim in field.dims for dim in horizontal_dims.values()):
            break

    def _get_absolute_index(idx, field, dim_name):
        index = field[dim_name].isel(**{dim_name: idx}).item()
        return index

    if eta is not None and eta < 0:
        eta = _get_absolute_index(eta, field, horizontal_dims["eta"])
    if xi is not None and xi < 0:
        xi = _get_absolute_index(xi, field, horizontal_dims["xi"])
    if s is not None and s < 0:
        s = _get_absolute_index(s, field, "s_rho")

    # Set spatial coordinates
    if use_coarse_grid:
        if loc != "rho":
            raise ValueError("If using coarse grid, can only plot on rho-points.")
        lat_deg = grid_ds["lat_coarse"].rename(
            {"eta_coarse": "eta_rho", "xi_coarse": "xi_rho"}
        )
        lon_deg = grid_ds["lon_coarse"].rename(
            {"eta_coarse": "eta_rho", "xi_coarse": "xi_rho"}
        )
        mask = grid_ds["mask_coarse"].rename(
            {"eta_coarse": "eta_rho", "xi_coarse": "xi_rho"}
        )
    else:
        lat_deg = grid_ds[f"lat_{loc}"]
        lon_deg = grid_ds[f"lon_{loc}"]
        mask = grid_ds[f"mask_{loc}"]

    if straddle:
        lon_deg = xr.where(lon_deg > 180, lon_deg - 360, lon_deg)
    if lon is not None:
        lon = normalize_longitude(lon, straddle)

    field = field.assign_coords({"lon": lon_deg, "lat": lat_deg})

    # Mask the field
    if apply_mask:
        field = field.where(mask)

    # Assign eta and xi as coordinates
    coords_to_assign = {dim: field[dim] for dim in horizontal_dims.values()}
    field = field.assign_coords(**coords_to_assign)

    # Remove horizontal boundary if desired
    slice_dict = {
        "rho": {"eta_rho": slice(1, -1), "xi_rho": slice(1, -1)},
        "u": {"eta_rho": slice(1, -1), "xi_u": slice(1, -1)},
        "v": {"eta_v": slice(1, -1), "xi_rho": slice(1, -1)},
    }
    if not include_boundary:
        field = field.isel(**slice_dict[loc])

    # Prepare figure title
    if field.name in ["swrad", "lwrad"]:
        # Handle variables that have shifted times
        time_removed = np.round((field.time.values - field.rad_time.values) * 24 * 60)
        formatted_time = np.datetime_as_string(
            field.abs_time.values - np.timedelta64(int(time_removed), "m"), unit="m"
        )
        title = f"time: {formatted_time}"
    elif "abs_time" in field.coords:
        formatted_time = np.datetime_as_string(field.abs_time.values, unit="m")
        title = f"time: {formatted_time}"
    elif "ntides" in field.coords:
        title = f"constituent: {field.ntides.values.item().decode('utf-8')}"
    elif "long_name" in field.attrs:
        title = field.long_name
    else:
        title = ""

    def _slice_along_dimension(field, title, dim_name, idx):
        field = field.sel(**{dim_name: idx})
        title = title + f", {dim_name} = {idx}"
        return field, title

    if eta is not None:
        field, title = _slice_along_dimension(field, title, horizontal_dims["eta"], eta)
    if xi is not None:
        field, title = _slice_along_dimension(field, title, horizontal_dims["xi"], xi)
    if s is not None:
        field, title = _slice_along_dimension(field, title, "s_rho", s)

    # Compute layer and interface depth if necessary
    compute_layer_depth = ("s_rho" in field.dims) or (
        depth_contours and s is not None and lat is None and lon is None
    )
    compute_interface_depth = (
        len(field.dims) == 2
        and "s_rho" in field.dims
        and layer_contours
        and (lat is None)
        and (lon is None)
        and (depth is None)
    )

    def _compute_and_slice_depth(depth_type):
        depth = compute_depth_coordinates(
            grid_ds, zeta, depth_type=depth_type, location=loc, eta=eta, xi=xi
        )
        if not include_boundary:
            depth = depth.isel(
                **{
                    dim: i
                    for dim, i in slice_dict.get(loc, {}).items()
                    if dim in depth.dims
                }
            )
        if s is not None:
            depth = depth.isel(s_rho=s)
        return depth.load()

    interface_depth = None
    if compute_layer_depth:
        layer_depth = _compute_and_slice_depth("layer")

    if compute_interface_depth:
        interface_depth = _compute_and_slice_depth("interface")

    # Regrid laterally
    if lat is not None or lon is not None:
        if lat is not None:
            lats = [lat]
            title = title + f", lat = {lat}°N"
        else:
            resolution = infer_nominal_horizontal_resolution(grid_ds)
            lats = generate_coordinate_range(
                field.lat.min().values, field.lat.max().values, resolution
            )
        lats = xr.DataArray(lats, dims=["lat"], attrs={"units": "°N"})

        if lon is not None:
            lons = [lon]
            title = title + f", lon = {lon}°E"
        else:
            resolution = infer_nominal_horizontal_resolution(grid_ds, lat)
            lons = generate_coordinate_range(
                field.lon.min().values, field.lon.max().values, resolution
            )
        lons = xr.DataArray(lons, dims=["lon"], attrs={"units": "°E"})

        target_coords = {"lat": lats, "lon": lons}
        if lateral_regrid is None:
            lateral_regrid = LateralRegridFromROMS(field, target_coords)
        field = lateral_regrid.apply(field).squeeze()

        if compute_layer_depth:
            layer_depth = lateral_regrid.apply(layer_depth).squeeze()

    # Assign depth as coordinate
    if compute_layer_depth:
        field = field.assign_coords({"layer_depth": layer_depth})

    if lat is not None:
        field, layer_depth = remove_edge_nans(
            field, "lon", layer_depth if "layer_depth" in locals() else None
        )
    if lon is not None:
        field, layer_depth = remove_edge_nans(
            field, "lat", layer_depth if "layer_depth" in locals() else None
        )

    # Regrid vertically
    if depth is not None:
        ds = xr.Dataset()
        ds["s_rho"] = field["s_rho"]
        vertical_regrid = VerticalRegrid(ds, source_dim="s_rho")
        # Save attributes before vertical regridding
        attrs = field.attrs
        field = vertical_regrid.apply(
            field,
            source_depth_coords=layer_depth,
            target_depth_coords=xr.DataArray(np.array([depth]), dims=["depth"]),
        ).squeeze()

        # Reset attributes
        field.attrs = attrs
        title = title + f", depth = {depth}m"
        depth_contours = False

    kwargs = _set_plotting_kwargs(field, cmap_name)

    if (eta is None and xi is None) and (lat is None and lon is None):
        plot_kind: Literal["horizontal", "section", "profile", "line"] = "horizontal"
    elif len(field.dims) == 2:
        plot_kind = "section"
    elif "s_rho" in field.dims:
        plot_kind = "profile"
    else:
        plot_kind = "line"

    return PreparedPlotField(
        field=field,
        title=title,
        kwargs=kwargs,
        plot_kind=plot_kind,
        depth_contours=depth_contours,
        with_dim_names=with_dim_names,
        interface_depth=interface_depth,
        max_nr_layer_contours=max_nr_layer_contours,
        lateral_regrid=lateral_regrid,
    )


def format_timestamp(
    ds: xr.Dataset,
    time_index: int,
    model_reference_date: datetime | None = None,
) -> str:
    """Format a time label from a ROMS dataset time index.

    Uses ``ds.indexes['time']``, which returns a ``pandas.DatetimeIndex``
    or ``CFTimeIndex`` — both expose ``.strftime()`` directly, eliminating
    manual datetime64 gymnastics.  Falls back to seconds +
    ``model_reference_date`` for non-datetime indexes (legacy ROMS output).
    """
    if "time" not in ds.dims:
        raise ValueError("Dataset has no 'time' dimension.")

    t = ds.indexes["time"][time_index]

    if hasattr(t, "strftime"):
        return f"TIME: {t.strftime('%Y-%m-%d %H:%M')}"

    if model_reference_date is not None:
        dt = model_reference_date + timedelta(seconds=float(t))
        return f"TIME: {dt.strftime('%Y-%m-%d %H:%M')}"

    raise ValueError(
        "Cannot format timestamp: 'time' index is not datetime-like and "
        "'model_reference_date' was not provided."
    )


def plot_update(
    mesh: QuadMesh,
    time_text: Any | None,
    field: xr.DataArray,
    ds: xr.Dataset | None = None,
    time_index: int | None = None,
    model_reference_date: datetime | None = None,
) -> tuple[QuadMesh, ...]:
    """Update a horizontal map animation frame."""
    mesh.set_array(np.asarray(field.values).ravel())
    if time_text is None:
        return (mesh,)
    if ds is None or time_index is None:
        raise ValueError("plot_update requires ds and time_index for the timestamp.")
    time_text.set_text(
        format_timestamp(ds, time_index, model_reference_date=model_reference_date)
    )
    return mesh, time_text


def init_horizontal_movie_plot(
    field: xr.DataArray,
    grid_ds: xr.DataArray,
    zeta: xr.DataArray | float = 0.0,
    s: int | None = None,
    eta: int | None = None,
    xi: int | None = None,
    depth: float | None = None,
    lat: float | None = None,
    lon: float | None = None,
    include_boundary: bool = True,
    depth_contours: bool = False,
    use_coarse_grid: bool = False,
    apply_mask: bool = True,
    with_dim_names: bool = False,
    cmap_name: str = "YlOrRd",
    add_colorbar: bool = True,
) -> tuple[Figure, Axes, QuadMesh, Any]:
    """Build the initial figure and ``pcolormesh`` artist for a horizontal map movie.

    Returns ``(fig, ax, mesh, lateral_regrid)`` where ``lateral_regrid`` is a
    ``LateralRegridFromROMS`` instance (or ``None``) that the caller should reuse
    for subsequent frames and destroy when the animation is complete.
    """
    prepared = prepare_field_for_plot(
        field=field,
        grid_ds=grid_ds,
        zeta=zeta,
        s=s,
        eta=eta,
        xi=xi,
        depth=depth,
        lat=lat,
        lon=lon,
        include_boundary=include_boundary,
        depth_contours=depth_contours,
        use_coarse_grid=use_coarse_grid,
        with_dim_names=with_dim_names,
        apply_mask=apply_mask,
        cmap_name=cmap_name,
    )
    if prepared.plot_kind != "horizontal":
        raise ValueError(
            "Movie creation only supports top-down horizontal map plots. "
            "Use native grid slices (``s`` or ``depth``) without ``eta``, ``xi``, "
            "``lat``, or ``lon`` section arguments."
        )

    fig, ax, mesh = cast(
        tuple[Figure | None, Axes, QuadMesh],
        plot_2d_horizontal_field(
            field=prepared.field,
            depth_contours=prepared.depth_contours,
            with_dim_names=prepared.with_dim_names,
            title=prepared.title,
            kwargs=prepared.kwargs,
            add_colorbar=add_colorbar,
            return_mesh=True,
        ),
    )
    return fig, ax, mesh, prepared.lateral_regrid


def plot(
    field: xr.DataArray,
    grid_ds: xr.DataArray,
    zeta: xr.DataArray | float = 0.0,
    s: int | None = None,
    eta: int | None = None,
    xi: int | None = None,
    depth: float | None = None,
    lat: float | None = None,
    lon: float | None = None,
    include_boundary: bool = True,
    depth_contours: bool = False,
    layer_contours: bool = False,
    max_nr_layer_contours: int | None = 10,
    yincrease: bool | None = None,
    use_coarse_grid: bool = False,
    with_dim_names: bool = False,
    apply_mask: bool = True,
    ax: Axes | None = None,
    save_path: str | None = None,
    cmap_name: str = "YlOrRd",
    add_colorbar: bool = True,
) -> None:
    """Generate a plot of a 2D or 3D ROMS field for a horizontal or vertical slice.

    This function supports plotting:

    - horizontal slices at a specific vertical level or depth,
    - vertical sections along constant indices or geographic lines,
    - or 2D fields directly.

    Parameters
    ----------
    field : xr.DataArray
        ROMS variable already selected at a single time index.

    grid_ds : xr.DataArray
        ROMS grid dataset containing the grid geometry, including latitude/longitude,
        inverse grid spacing (`pm`, `pn`), depth (`h`), and land/sea mask.
        It must also include the attribute `"straddle"` to indicate whether
        the grid crosses the dateline.

    zeta : xr.DataArray or float, optional
        Sea surface height for computing vertical coordinates. Defaults to 0.0 (flat surface).

    s : int, optional
        Vertical layer index (`s_rho`) to plot. Cannot be used with `depth`. Default is None.

    eta : int, optional
        Eta index for vertical sections or constant-eta horizontal slices.
        Cannot be used with `lat` or `lon`. Default is None.

    xi : int, optional
        Xi index for vertical sections or constant-xi horizontal slices.
        Cannot be used with `lat` or `lon`. Default is None.

    depth : float, optional
        Physical depth (in meters) for horizontal slices. Cannot be used with `s`. Default is None.

    lat : float, optional
        Latitude (in degrees) for vertical sections. Cannot be combined with `eta` or `xi`. Default is None.

    lon : float, optional
        Longitude (in degrees) for vertical sections. Cannot be combined with `eta` or `xi`. Default is None.

    include_boundary : bool, optional
        Whether to include the outermost grid cells along the `eta`- and `xi`-boundaries in the plot.
        Useful to exclude ghost points. Default is True.

    depth_contours : bool, optional
        If True, add contours of constant bathymetry to horizontal plots. Ignored otherwise.
        Default is False.

    layer_contours : bool, optional
        If True, show vertical layer boundaries in vertical sections. Default is False.

    max_nr_layer_contours : int, optional
        Maximum number of vertical layer contours to draw. Default is 10.

    yincrease: bool, optional
        If True, the y-axis values increase upward (standard orientation).
        If False, the y-axis values decrease upward (inverted axis).
        If None (default), the orientation is determined by the default behavior
        of the underlying plotting function.

    use_coarse_grid : bool, optional
        Use precomputed coarse-resolution grid. Default is False.

    with_dim_names : bool, optional
        Add grid dimension names (`xi`, `eta`) to the outer plot edges. Only for 2D plots. Default is False.

    apply_mask: bool, optional
        Whether to apply the land mask to the field. Default is True.

    ax : Axes, optional
        Matplotlib axes object. If None, a new figure is created. Default is None.

    save_path : str, optional
        File path to save the plot. If None, the plot is shown interactively. Default is None.

    cmap_name : str, optional
        Name of matplotlib colormap. Default is "YlOrRd".

    add_colorbar : bool, optional
        Whether to add a colorbar to the plot. Default is True.

    Returns
    -------
    None
        The function generates and shows or saves a plot. No value is returned.

    Raises
    ------
    ValueError
        - If no plotting dimensions are specified for 3D fields.
        - If conflicting dimensions are specified (e.g., both `s` and `depth`).
        - If incompatible combinations of grid indices and geographic coordinates are provided.
        - If specified `eta` or `xi` indices are out of bounds.
        - If boundary indices are used when `include_boundary=False`.
    """
    prepared = prepare_field_for_plot(
        field=field,
        grid_ds=grid_ds,
        zeta=zeta,
        s=s,
        eta=eta,
        xi=xi,
        depth=depth,
        lat=lat,
        lon=lon,
        include_boundary=include_boundary,
        depth_contours=depth_contours,
        layer_contours=layer_contours,
        max_nr_layer_contours=max_nr_layer_contours,
        use_coarse_grid=use_coarse_grid,
        with_dim_names=with_dim_names,
        apply_mask=apply_mask,
        cmap_name=cmap_name,
    )

    if prepared.plot_kind == "horizontal":
        plot_2d_horizontal_field(
            field=prepared.field,
            depth_contours=prepared.depth_contours,
            with_dim_names=prepared.with_dim_names,
            title=prepared.title,
            kwargs=prepared.kwargs,
            add_colorbar=add_colorbar,
        )
    elif prepared.plot_kind == "section":
        interface_depth = prepared.interface_depth
        if interface_depth is not None and prepared.max_nr_layer_contours:
            nr_layers = len(interface_depth["s_w"])
            selected_layers = np.linspace(
                0,
                nr_layers - 1,
                min(nr_layers, prepared.max_nr_layer_contours),
                dtype=int,
            )
            interface_depth = interface_depth.isel(s_w=selected_layers)

        section_plot(
            prepared.field,
            interface_depth=interface_depth,
            title=prepared.title,
            yincrease=yincrease,
            kwargs={**prepared.kwargs, "add_colorbar": add_colorbar},
            ax=ax,
        )
    elif prepared.plot_kind == "profile":
        profile_plot(prepared.field, title=prepared.title, yincrease=yincrease, ax=ax)
    else:
        line_plot(prepared.field, title=prepared.title, ax=ax, yincrease=yincrease)

    if prepared.lateral_regrid is not None:
        prepared.lateral_regrid.destroy()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")


def assign_category_colors(names: list[str]) -> dict[str, tuple]:
    """
    Assign a distinct color to each name using a Matplotlib categorical colormap.

    Parameters
    ----------
    names : list[str]
        List of category names (e.g., releases, rivers, etc.) to assign colors to.

    Returns
    -------
    dict[str, tuple]
        Dictionary mapping each name to a unique RGBA color.

    Raises
    ------
    ValueError
        If the number of names exceeds the selected colormap's capacity.

    Notes
    -----
    Colormap selection is based on the number of items:
    - <= 10: 'tab10'
    - <= 20: 'tab20'
    - > 20 : 'tab20b'
    """
    n = len(names)

    if n <= 10:
        cmap = plt.get_cmap("tab10")
    elif n <= 20:
        cmap = plt.get_cmap("tab20")

    if n > cmap.N:
        raise ValueError(
            f"Too many categories ({n}) for selected colormap ({cmap.name}) "
            f"which supports only {cmap.N} distinct entries."
        )

    return {name: cmap(i) for i, name in enumerate(names)}


def plot_location(
    grid_ds: xr.Dataset,
    points: dict[str, dict],
    ax: Axes,
    include_legend: bool = True,
) -> None:
    """Plot named geographic points on a top-down map view.

    Each point is represented as a marker on the map, optionally colored.
    This function is generic and can be used for releases, rivers, etc.

    Parameters
    ----------
    grid_ds : xr.Dataset
        The grid dataset containing 'lon_rho' and 'lat_rho', and a 'straddle' attribute.

    points : dict[str, dict]
        Dictionary of points to plot. Keys are point names. Each value is a dict with:
        - "lat": float, latitude in degrees
        - "lon": float, longitude in degrees
        - Optional "color": tuple or str, matplotlib color

    ax : matplotlib.axes.Axes
        The axis object to plot on.

    include_legend : bool, default True
        Whether to include a legend showing point names.

    Returns
    -------
    None
    """
    lon_deg = grid_ds.lon_rho
    lat_deg = grid_ds.lat_rho

    if "straddle" not in grid_ds.attrs:
        raise AttributeError("Grid dataset must have a 'straddle' attribute.")

    straddle = grid_ds.attrs["straddle"] == "True"
    if straddle:
        lon_deg = xr.where(lon_deg > 180, lon_deg - 360, lon_deg)

    trans = get_projection(lon_deg, lat_deg)
    proj = ccrs.PlateCarree()

    for name, info in points.items():
        lon = info["lon"]
        lat = info["lat"]
        color = info.get("color", "k")  # Default to black if no color specified

        x, y = trans.transform_point(lon, lat, proj)

        ax.plot(
            x,
            y,
            marker="x",
            markersize=8,
            markeredgewidth=2,
            label=name,
            color=color,
        )

    if include_legend:
        ax.legend(loc="center left", bbox_to_anchor=(1.1, 0.5))


def plot_uptake_efficiency(ds: xr.Dataset) -> None:
    """
    Plot CDR uptake efficiency and CO2 uptake mass over time.

    CDR efficiency is shown on the left y-axis; CO2 uptake in tonnes of CO2 is
    shown on the right using matplotlib mathtext (subscript 2 on the axis
    label). Each axis carries flux-based and DIC-difference-based estimates.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing:
        - "time": model time coordinate for the x-axis.
        - "cdr_efficiency_from_flux": flux-based CDR uptake efficiency (dimensionless).
        - "cdr_efficiency_from_DIC_difference": DIC-difference-based CDR uptake
          efficiency (dimensionless).
        - "cdr_carbon_uptake_from_flux": cumulative flux-based CO2 uptake (tonnes CO2).
        - "cdr_carbon_uptake_from_DIC_difference": DIC-difference-based CO2 uptake
          (tonnes CO2).

    Raises
    ------
    ValueError
        If required variables are missing or empty.

    Returns
    -------
    None
    """
    required_vars = [
        "time",
        "cdr_efficiency_from_flux",
        "cdr_efficiency_from_DIC_difference",
        "cdr_carbon_uptake_from_flux",
        "cdr_carbon_uptake_from_DIC_difference",
    ]
    for var in required_vars:
        if var not in ds or ds[var].size == 0:
            raise ValueError(f"Dataset must contain non-empty variable '{var}'.")

    times = ds["time"]

    # Check for monotonically increasing times
    if not np.all(times[1:] >= times[:-1]):
        raise ValueError("time must be strictly increasing.")

    fig, ax_eff = plt.subplots(figsize=(10, 4))

    c0, c1 = "C0", "C1"
    ax_eff.plot(
        times,
        ds["cdr_efficiency_from_flux"],
        color=c0,
        lw=2,
        label=r"CDR efficiency (CO$_2$ flux)",
    )
    ax_eff.plot(
        times,
        ds["cdr_efficiency_from_DIC_difference"],
        color=c1,
        lw=2,
        label="CDR efficiency (DIC difference)",
    )
    ax_eff.set_ylabel("CDR efficiency")
    ax_eff.grid()

    ax_mass = ax_eff.twinx()
    ax_mass.plot(
        times,
        ds["cdr_carbon_uptake_from_flux"],
        color=c0,
        lw=2,
        ls="--",
        label=r"CO$_2$ uptake (flux)",
    )
    ax_mass.plot(
        times,
        ds["cdr_carbon_uptake_from_DIC_difference"],
        color=c1,
        lw=2,
        ls="--",
        label=r"CO$_2$ uptake (DIC difference)",
    )
    ax_mass.set_ylabel(r"CO$_2$ uptake (tonnes CO$_2$)")

    ax_eff.set_title(r"CO$_2$ uptake and CDR efficiency")

    lines_eff, labels_eff = ax_eff.get_legend_handles_labels()
    lines_mass, labels_mass = ax_mass.get_legend_handles_labels()
    ax_eff.legend(
        lines_eff + lines_mass,
        labels_eff + labels_mass,
        loc="upper left",
        framealpha=0.9,
    )

    # Format x-axis as YYYY-MM-DD
    ax_eff.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    fig.autofmt_xdate()
    plt.show()
