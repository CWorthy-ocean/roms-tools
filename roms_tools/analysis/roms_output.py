from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.axes import Axes

from roms_tools.analysis.cdr_analysis import SourceRole, compute_cdr_metrics
from roms_tools.datasets.roms_dataset import ROMSDataset
from roms_tools.plot import (
    format_timestamp,
    init_horizontal_movie_plot,
    plot,
    plot_update,
    plot_uptake_efficiency,
    prepare_field_for_plot,
)
from roms_tools.regrid import LateralRegridFromROMS, VerticalRegrid
from roms_tools.utils import (
    generate_coordinate_range,
    infer_nominal_horizontal_resolution,
    rotate_velocities,
    unchunk_dask,
)

_LON_TOL: Final[float] = 1e-6
"""Tolerance (degrees) for comparing longitude spans in ``_target_longitude_bounds``."""


def _target_longitude_bounds(lon: np.ndarray, straddle: bool) -> tuple[float, float]:
    """Return the longitude bounds of the regular target grid for ``ROMSOutput.regrid``.

    The bounds start from the existing rule: the minimum and maximum of ``lon_rho``,
    shifted to [-180, 180] when ``straddle`` is True. When those bounds span more
    longitude than the domain covers on the circle, the seam of the file's longitude
    convention cuts through the domain (for example, a domain crossing the
    antimeridian stored in [-180, 180)). The bounds are then replaced by the
    shortest arc that contains every ``lon_rho`` value, written as an increasing
    interval: in [-180, 180] when the arc contains the Greenwich meridian, and in
    [0, 360] otherwise, the same conventions a generated ``Grid`` uses. In that case
    the bounds are whole degrees, snapped outward exactly from the stored values;
    ``generate_coordinate_range`` snaps bounds to whole degrees in the same way.

    A domain whose longitudes cover the whole circle (for example, a grid
    containing a pole) has no shortest arc; it keeps the existing bounds, which
    must then span at most 360 degrees.

    Parameters
    ----------
    lon : np.ndarray
        Longitudes of the rho points, in degrees east.
    straddle : bool
        The grid's ``straddle`` attribute.

    Returns
    -------
    tuple[float, float]
        Increasing lower and upper longitude bounds, in degrees east.

    Raises
    ------
    ValueError
        If ``lon`` holds non-finite values, or if the domain covers the whole
        circle and its longitudes span more than 360 degrees.
    """
    lon = np.asarray(lon, dtype=np.float64)
    if lon.size == 0 or not np.all(np.isfinite(lon)):
        raise ValueError("lon_rho must contain only finite longitudes.")

    shifted = np.where(lon > 180, lon - 360, lon) if straddle else lon
    lon_min, lon_max = float(shifted.min()), float(shifted.max())

    # Shortest arc containing every longitude: the complement of the largest gap
    # between consecutive longitudes on the circle.
    flat = lon.ravel()
    mods = np.mod(flat, 360.0)
    order = np.argsort(mods, kind="stable")
    points = mods[order]
    gaps = np.diff(np.append(points, points[0] + 360.0))
    i_gap = int(np.argmax(gaps))
    width = 360.0 - float(gaps[i_gap])

    # Largest longitude step between neighbouring rho points. A gap no larger
    # than this step lies inside the domain, so the domain covers the circle.
    step = 0.0
    for axis in range(lon.ndim):
        if lon.shape[axis] > 1:
            d = np.mod(np.diff(lon, axis=axis) + 180.0, 360.0) - 180.0
            step = max(step, float(np.abs(d).max()))

    if float(gaps[i_gap]) <= step + _LON_TOL:
        if lon_max - lon_min > 360.0 + _LON_TOL:
            raise ValueError(
                "lon_rho covers the whole circle but spans "
                f"{lon_max - lon_min:.6f} degrees; cannot build a target "
                "longitude axis of at most 360 degrees."
            )
        return lon_min, lon_max

    if lon_max - lon_min <= width + _LON_TOL:
        return lon_min, lon_max

    # The arc runs from the stored value after the gap to the stored value before
    # it. Each end is snapped outward to a whole degree on the stored value itself
    # and then moved by a whole multiple of 360 degrees, so no rounding from adding
    # 360 or from the arc width can move a bound across a whole degree.
    v_start = float(flat[order[(i_gap + 1) % points.size]])
    v_end = float(flat[order[i_gap]])
    start = np.floor(v_start) + 360.0 * np.round(
        (points[(i_gap + 1) % points.size] - v_start) / 360.0
    )
    end = np.ceil(v_end) + 360.0 * np.round((points[i_gap] - v_end) / 360.0)
    if i_gap != points.size - 1:  # the arc passes 360 degrees
        end += 360.0
    if end > 360.0:  # the arc contains the Greenwich meridian
        start -= 360.0
        end -= 360.0
    return float(start), float(end)


@dataclass(kw_only=True)
class ROMSOutput(ROMSDataset):
    """Represents ROMS model output.

    Parameters
    ----------
    path: str | Path | list[str | Path]
        Filename, or list of filenames with model output.
    grid : Grid
        Object representing the grid information.
    model_reference_date : datetime, optional
        Reference date of ROMS simulation.
        If not specified, this is inferred from metadata of the model output
        If specified and does not coincide with metadata, a warning is raised.
    adjust_depth_for_sea_surface_height : bool, optional
        Whether to account for sea surface height variations when computing depth coordinates.
        Defaults to `False`.
    use_dask: bool, optional
        Indicates whether to use dask for processing. If True, data is processed with dask; if False, data is processed eagerly. Defaults to False.
    """

    def cdr_metrics(self, source_role: SourceRole = "release") -> None:
        """
        Compute and plot Carbon Dioxide Removal (CDR) metrics.

        If the CDR metrics dataset (`self.ds_cdr`) does not already exist,
        it computes the metrics using model output and grid information.
        Afterwards, it generates a figure titled "CO2 uptake and CDR efficiency"
        with twin y-axes: dimensionless efficiency and CO2 uptake in tonnes CO2.

        Parameters
        ----------
        source_role : {"release", "transfer"}, optional
            Role of the ALK/DIC source in this domain: ``"release"`` (default) for
            the CDR intervention itself, ``"transfer"`` for a parent domain that
            receives a child's boundary perturbation. See
            `roms_tools.analysis.cdr_analysis.compute_cdr_metrics`.

        Raises
        ------
        ValueError
            If `self.ds_cdr` was already computed with a different `source_role`.

        Notes
        -----
        Metrics include:
          - Grid cell area
          - Selected tracer and flux variables
          - Uptake efficiency computed from flux differences and DIC differences
            (all-NaN for a ``"transfer"`` domain)
          - Total carbon uptake from the same flux and DIC constructions (not
            normalized by the alkalinity/DIC source)
          - Cumulative source (``cdr_cumulative_source``)
        """
        if not hasattr(self, "ds_cdr"):
            # Compute metrics and store
            self.ds_cdr = compute_cdr_metrics(
                self.ds, self.grid.ds, source_role=source_role
            )
        elif self.ds_cdr.attrs.get("cdr_source_role", "release") != source_role:
            # A ds_cdr without the attribute predates roles and was a release.
            raise ValueError(
                f"ds_cdr was computed with source_role="
                f"{self.ds_cdr.attrs.get('cdr_source_role', 'release')!r}, "
                f"but source_role={source_role!r} was requested."
            )

        plot_uptake_efficiency(self.ds_cdr)

    def plot(
        self,
        var_name: str,
        time: int = 0,
        s: int | None = None,
        eta: int | None = None,
        xi: int | None = None,
        depth: float | None = None,
        lat: float | None = None,
        lon: float | None = None,
        include_boundary: bool = False,
        depth_contours: bool = False,
        ax: Axes | None = None,
        save_path: str | None = None,
    ) -> None:
        """Generate a plot of a ROMS output field for a specified vertical or horizontal
        slice.

        Parameters
        ----------
        var_name : str
            Name of the variable to plot. Supported options include:

                - Oceanographic fields: "temp", "salt", "zeta", "u", "v", "w", etc.
                - Biogeochemical tracers: "PO4", "NO3", "O2", "DIC", "ALK", etc.

        time : int, optional
            Index of the time dimension to plot. Default is 0.

        s : int, optional
            The index of the vertical layer (`s_rho`) to plot. If specified, the plot
            will display a horizontal slice at that layer. Cannot be used simultaneously
            with `depth`. Default is None.

        eta : int, optional
            The eta-index to plot. Used for generating vertical sections or plotting
            horizontal slices along a constant eta-coordinate. Cannot be used simultaneously
            with `lat` or `lon`, but can be combined with `xi`. Default is None.

        xi : int, optional
            The xi-index to plot. Used for generating vertical sections or plotting
            horizontal slices along a constant xi-coordinate. Cannot be used simultaneously
            with `lat` or `lon`, but can be combined with `eta`. Default is None.

        depth : float, optional
            Depth (in meters) to plot a horizontal slice at a specific depth level.
            If specified, the plot will interpolate the field to the given depth.
            Cannot be used simultaneously with `s` or for fields that are inherently
            2D (such as "zeta"). Default is None.

        lat : float, optional
            Latitude (in degrees) to plot a vertical section at a specific
            latitude. This option is useful for generating zonal (west-east)
            sections. Cannot be used simultaneously with `eta` or `xi`, bu can be
            combined with `lon`. Default is None.

        lon : float, optional
            Longitude (in degrees) to plot a vertical section at a specific
            longitude. This option is useful for generating meridional (south-north) sections.
            Cannot be used simultaneously with `eta` or `xi`, but can be combined
            with `lat`. Default is None.

        include_boundary : bool, optional
            Whether to include the outermost grid cells along the `eta`- and `xi`-boundaries in the plot.
            In diagnostic ROMS output fields, these boundary cells are set to zero, so excluding them can improve visualization.
            Default is False.

        depth_contours : bool, optional
            If True, overlays contours representing lines of constant depth on the plot.
            This option is only relevant when the `s` parameter is provided (i.e., not None).
            By default, depth contours are not shown (False).

        ax : matplotlib.axes.Axes, optional
            The axes to plot on. If None, a new figure is created. Note that this argument is ignored for 2D horizontal plots. Default is None.

        save_path : str, optional
            Path to save the generated plot. If None, the plot is shown interactively.
            Default is None.

        Returns
        -------
        None
            This method does not return any value. It generates and displays a plot.

        Raises
        ------
        ValueError
            - If the specified `var_name` is not one of the valid options.
            - If the field specified by `var_name` is 3D and none of `s`, `eta`, `xi`, `depth`, `lat`, or `lon` are specified.
            - If the field specified by `var_name` is 2D and both `eta` and `xi` or both `lat` and `lon` are specified.
            - If conflicting dimensions are specified (e.g., specifying `eta`/`xi` with `lat`/`lon` or both `s` and `depth`).
            - If more than two dimensions are specified for a 3D field.
            - If `time` exceeds the bounds of the time dimension.
            - If `time` is specified for a field that does not have a time dimension.
            - If `eta` or `xi` indices are out of bounds.
            - If `eta` or `xi` lie on the boundary when `include_boundary=False`.
        """
        # Check if variable exists
        if var_name not in self.ds:
            raise ValueError(f"Variable '{var_name}' is not found in self.ds.")

        # Pick the variable
        field = self.ds[var_name]

        # Check and pick time
        if "time" in field.dims:
            if time >= len(field.time):
                raise ValueError(
                    f"Invalid time index: The specified time index ({time}) exceeds the maximum index "
                    f"({len(field.time) - 1}) for the 'time' dimension."
                )
            field = field.isel(time=time)
        else:
            if time > 0:
                raise ValueError(
                    f"Invalid input: The field does not have a 'time' dimension, "
                    f"but a time index ({time}) greater than 0 was provided."
                )
        # Load the data
        if self.use_dask:
            from dask.diagnostics import ProgressBar

            with ProgressBar():
                field.load()

        if self.adjust_depth_for_sea_surface_height:
            zeta = self.ds.zeta.isel(time=time)
        else:
            zeta = 0

        # Choose colorbar
        if var_name in ["u", "v", "w", "ubar", "vbar", "zeta"]:
            cmap_name = "RdBu_r"
        elif var_name in ["temp", "salt"]:
            cmap_name = "YlOrRd"
        else:
            cmap_name = "YlGn"

        plot(
            field=field,
            grid_ds=self.grid.ds,
            zeta=zeta,
            s=s,
            eta=eta,
            xi=xi,
            depth=depth,
            lat=lat,
            lon=lon,
            include_boundary=include_boundary,
            depth_contours=depth_contours,
            layer_contours=False,
            ax=ax,
            save_path=save_path,
            cmap_name=cmap_name,
        )

    @staticmethod
    def _cmap_name_for_var(var_name: str) -> str:
        if var_name in ["u", "v", "w", "ubar", "vbar", "zeta"]:
            return "RdBu_r"
        if var_name in ["temp", "salt"]:
            return "YlOrRd"
        return "YlGn"

    @staticmethod
    def _select_time_indices(
        n_times: int, time_range: slice | Sequence[int] | None
    ) -> list[int]:
        if time_range is None:
            return list(range(n_times))
        if isinstance(time_range, slice):
            return list(range(n_times)[time_range])
        return list(time_range)

    def _zeta_for_time(self, time_index: int) -> xr.DataArray | int:
        if self.adjust_depth_for_sea_surface_height:
            return self.ds.zeta.isel(time=time_index)
        return 0

    def _load_field_slice(self, field: xr.DataArray) -> xr.DataArray:
        if self.use_dask:
            from dask.diagnostics import ProgressBar

            with ProgressBar():
                field.load()
        return field

    def create_movie(
        self,
        var_name: str,
        time_range: slice | Sequence[int] | None = None,
        fps: int = 10,
        output_file: str = "simulation.mp4",
        s: int | None = None,
        eta: int | None = None,
        xi: int | None = None,
        depth: float | None = None,
        lat: float | None = None,
        lon: float | None = None,
        include_boundary: bool = False,
        depth_contours: bool = False,
        use_coarse_grid: bool = False,
        with_dim_names: bool = False,
        add_colorbar: bool = True,
        timestamp_xy: tuple[float, float] | list[float] | Sequence[float] | None = None,
    ) -> None:
        """Create an MP4 movie of a horizontal map using the same logic as :meth:`plot`.

        Each frame corresponds to one time step. Only top-down horizontal map
        views are supported (no vertical sections). For 3D fields, specify
        either ``s`` or ``depth`` to select the horizontal level to animate.

        Parameters
        ----------
        var_name : str
            Name of the variable to animate. Must be present in ``self.ds``
            and have a ``time`` dimension.
        time_range : slice or sequence of int, optional
            Subset of time indices to include. A ``slice`` is interpreted as
            ``range(*time_range.indices(n_times))``. Defaults to all times.
        fps : int, optional
            Frames per second for the output movie. Default is 10.
        output_file : str, optional
            Path to the output MP4 file. Default is ``"simulation.mp4"``.
        s : int, optional
            Index of the vertical s-layer to animate. For 3D fields, exactly
            one of ``s`` or ``depth`` must be given. Cannot be combined with
            ``depth``. Default is None.
        eta : int, optional
            eta-index for a horizontal slice. Cannot be combined with ``lat``
            or ``lon``. Default is None.
        xi : int, optional
            xi-index for a horizontal slice. Cannot be combined with ``lat``
            or ``lon``. Default is None.
        depth : float, optional
            Depth in metres at which to interpolate and animate a horizontal
            slice. Cannot be combined with ``s``. Default is None.
        lat : float, optional
            Latitude (degrees) for a horizontal slice. Cannot be combined with
            ``eta`` or ``xi``. Default is None.
        lon : float, optional
            Longitude (degrees) for a horizontal slice. Cannot be combined
            with ``eta`` or ``xi``. Default is None.
        include_boundary : bool, optional
            Whether to include the outermost grid cells in the plot. Default
            is False.
        depth_contours : bool, optional
            If True, overlays constant-depth contour lines on each frame.
            Only relevant when ``s`` is provided. Default is False.
        use_coarse_grid : bool, optional
            If True, regrids to the coarsened grid (factor 2) before plotting.
            Default is False.
        with_dim_names : bool, optional
            If True, labels axes with ROMS dimension names instead of physical
            coordinates. Default is False.
        add_colorbar : bool, optional
            If True, adds a colorbar to the figure. Default is True.
        timestamp_xy : tuple, list, or sequence of float, optional
            ``(x, y)`` position of the timestamp label in axes coordinates
            (origin at bottom-left corner, ``transform=ax.transAxes``).
            Default is ``(0.75, 0.95)``. Pass ``None`` to omit the timestamp.

        Raises
        ------
        ValueError
            If ``var_name`` is not in ``self.ds``, the variable has no
            ``time`` dimension, ``time_range`` selects no indices, any
            selected index is out of bounds, or ``timestamp_xy`` is not a
            length-2 sequence.

        Notes
        -----
        Requires ``ffmpeg`` to be installed and accessible to matplotlib's
        ``FFMpegWriter``.
        """
        if not FFMpegWriter.isAvailable():
            raise RuntimeError(
                "ffmpeg not found. Install it via:\n"
                "  conda: conda install -c conda-forge ffmpeg\n"
                "  pip:   pip install imageio-ffmpeg\n"
                "  HPC:   module load ffmpeg"
            )

        if var_name not in self.ds:
            raise ValueError(f"Variable '{var_name}' is not found in self.ds.")

        field = self.ds[var_name]
        if "time" not in field.dims:
            raise ValueError(
                f"Variable '{var_name}' has no 'time' dimension; cannot create a movie."
            )

        time_indices = self._select_time_indices(len(field.time), time_range)
        if not time_indices:
            raise ValueError("time_range selects no time indices.")

        for time_index in time_indices:
            if time_index >= len(field.time) or time_index < 0:
                raise ValueError(
                    f"Invalid time index {time_index} for 'time' dimension "
                    f"(size {len(field.time)})."
                )

        cmap_name = self._cmap_name_for_var(var_name)
        prepare_kwargs: dict[str, Any] = dict(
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
            cmap_name=cmap_name,
        )

        field_0 = self._load_field_slice(field.isel(time=time_indices[0]))
        zeta_0 = self._zeta_for_time(time_indices[0])

        fig, ax, mesh, shared_lateral_regrid = init_horizontal_movie_plot(
            field=field_0,
            grid_ds=self.grid.ds,
            zeta=zeta_0,
            add_colorbar=add_colorbar,
            **prepare_kwargs,
        )

        time_text = None
        if timestamp_xy is not None:
            if len(timestamp_xy) != 2:
                raise ValueError(
                    "timestamp_xy must be a (x, y) pair in axes coordinates, "
                    f"got length {len(timestamp_xy)}."
                )
            x_pos, y_pos = float(timestamp_xy[0]), float(timestamp_xy[1])
            props = dict(boxstyle="round", facecolor="white", alpha=0.8)
            time_text = ax.text(
                x_pos,
                y_pos,
                format_timestamp(
                    self.ds,
                    time_indices[0],
                    model_reference_date=self.model_reference_date,
                ),
                transform=ax.transAxes,
                fontsize=12,
                verticalalignment="top",
                bbox=props,
                family="monospace",
            )

        def update(frame: int) -> tuple:
            time_index = time_indices[frame]
            field_t = self._load_field_slice(field.isel(time=time_index))
            zeta_t = self._zeta_for_time(time_index)
            prepared = prepare_field_for_plot(
                field=field_t,
                grid_ds=self.grid.ds,
                zeta=zeta_t,
                lateral_regrid=shared_lateral_regrid,
                **prepare_kwargs,
            )
            return plot_update(
                mesh,
                time_text,
                prepared.field,
                ds=self.ds,
                time_index=time_index,
                model_reference_date=self.model_reference_date,
            )

        writer = FFMpegWriter(
            fps=fps,
            metadata=dict(artist="roms-tools"),
            codec="libx264",
            extra_args=["-pix_fmt", "yuv420p", "-preset", "fast"],
        )

        ani = FuncAnimation(
            fig,
            update,
            frames=len(time_indices),
            interval=1000 / fps,
            blit=False,
        )
        ani.save(output_file, writer=writer)
        if shared_lateral_regrid is not None:
            shared_lateral_regrid.destroy()
        plt.close(fig)
        print(f"Movie saved to {output_file}")

    def regrid(
        self,
        var_names: Sequence[str] | None = None,
        horizontal_resolution: float | None = None,
        depth_levels: xr.DataArray | np.ndarray | Sequence[float] | None = None,
    ) -> xr.Dataset:
        """Regrid the dataset both horizontally and vertically.

        This method selects the specified variables, interpolates them onto a
        lat-lon-depth grid, and rotates velocity components to east/north
        directions when required.

        Parameters
        ----------
        var_names : sequence of str, optional
            Variables to regrid. If None, all variables in the dataset are used.
        horizontal_resolution : float, optional
            Target horizontal resolution in degrees. If None, the nominal horizontal resolution is inferred from the grid.
        depth_levels : xarray.DataArray, numpy.ndarray, sequence, optional
            Target depth levels. If None, depth levels are determined dynamically.

        Returns
        -------
        xr.Dataset
            The regridded dataset.
        """
        VELOCITY_PAIRS: Final[list[tuple[str, str]]] = [
            ("u", "v"),
            ("ubar", "vbar"),
            ("u_slow", "v_slow"),
        ]

        def _select_variables(var_names: Sequence[str] | None) -> xr.Dataset:
            requested: set[str] = set(var_names or self.ds.data_vars)

            # bidirectional map
            DEPENDENCY_MAP: Final[dict[str, str]] = {k: v for k, v in VELOCITY_PAIRS}
            DEPENDENCY_MAP.update({v: k for k, v in VELOCITY_PAIRS})

            required: set[str] = set(requested)
            for var in requested:
                if var in DEPENDENCY_MAP:
                    required.add(DEPENDENCY_MAP[var])

            missing = required - set(self.ds.data_vars)
            if missing:
                raise ValueError(f"Variables not found: {', '.join(sorted(missing))}")

            return self.ds[list(required)].copy()

        def _prepare_horizontal_grid() -> dict[str, xr.DataArray]:
            lat = self.grid.ds["lat_rho"]
            lon_min, lon_max = _target_longitude_bounds(
                self.grid.ds["lon_rho"].values, self.grid.straddle
            )

            hres = horizontal_resolution or infer_nominal_horizontal_resolution(
                self.grid.ds
            )
            lons = xr.DataArray(
                generate_coordinate_range(lon_min, lon_max, hres),
                dims=["lon"],
                attrs={"units": "°E"},
            )
            lats = xr.DataArray(
                generate_coordinate_range(float(lat.min()), float(lat.max()), hres),
                dims=["lat"],
                attrs={"units": "°N"},
            )
            return {"lon": lons, "lat": lats}

        def _prepare_vertical_grid() -> xr.DataArray:
            if depth_levels is None:
                dz, _ = self.grid._compute_exponential_depth_levels()
            else:
                dz = depth_levels

            if not isinstance(dz, xr.DataArray):
                dz = xr.DataArray(
                    np.asarray(dz, dtype=np.float32),
                    dims=["depth"],
                    attrs={"long_name": "Depth", "units": "m"},
                )
            return dz.astype(np.float32)

        def _rotate_velocities(ds: xr.Dataset) -> xr.Dataset:
            # Use -angle here to transform model (xi/eta) → lat-lon coordinates
            # (whereas angle would transform lat-lon → model)
            angle = -self.grid.ds["angle"]
            for u_name, v_name in VELOCITY_PAIRS:
                if u_name in ds.data_vars and v_name in ds.data_vars:
                    u_attrs = ds[u_name].attrs
                    v_attrs = ds[v_name].attrs

                    u_rot, v_rot = rotate_velocities(
                        ds[u_name], ds[v_name], angle, interpolate_before=True
                    )
                    ds[u_name] = u_rot
                    ds[v_name] = v_rot

                    # Copy attributes and indicate original long name
                    ds[u_name].attrs.update(
                        {
                            "long_name": f"{u_attrs['long_name']}, rotated to zonal component",
                            "units": u_attrs["units"],
                        }
                    )
                    ds[v_name].attrs.update(
                        {
                            "long_name": f"{v_attrs['long_name']}, rotated to meridional component",
                            "units": v_attrs["units"],
                        }
                    )

            return ds

        # -------------------------------
        # Main regrid workflow
        # -------------------------------
        ds = _select_variables(var_names)
        target_coords = _prepare_horizontal_grid()
        depth_levels = _prepare_vertical_grid()

        # Rotate velocities first
        ds = _rotate_velocities(ds)

        # Rename coordinates
        ds = ds.rename({"lat_rho": "lat", "lon_rho": "lon"}).where(
            self.grid.ds.mask_rho
        )

        # Compute source depth coordinates
        self._get_depth_coordinates(depth_type="layer", locations=["rho"])
        layer_depth = self.ds_depth_coords["layer_depth_rho"]
        h = self.grid.ds["h"]

        # Exclude boundary cells
        ds = ds.isel(eta_rho=slice(1, -1), xi_rho=slice(1, -1))
        layer_depth = layer_depth.isel(eta_rho=slice(1, -1), xi_rho=slice(1, -1))
        h = h.isel(eta_rho=slice(1, -1), xi_rho=slice(1, -1))

        # unchunk geographic dimensions before regridding
        if self.use_dask:
            ds = unchunk_dask(ds, self.dim_names)

        # Lateral regridding
        lateral_regrid = LateralRegridFromROMS(ds, target_coords)
        ds = lateral_regrid.apply(ds)
        layer_depth = lateral_regrid.apply(layer_depth)
        h = lateral_regrid.apply(h)

        # Vertical regridding
        if "s_rho" in ds.dims:
            vertical_regrid = VerticalRegrid(ds, source_dim="s_rho")
            for var in var_names or ds.data_vars:
                if "s_rho" in ds[var].dims:
                    attrs = ds[var].attrs
                    regridded = vertical_regrid.apply(
                        ds[var],
                        source_depth_coords=layer_depth,
                        target_depth_coords=depth_levels,
                        mask_edges=False,
                    )
                    ds[var] = regridded.where(regridded.depth < h)
                    ds[var].attrs = attrs
            ds = ds.assign_coords({"depth": depth_levels})

        # Final attributes
        ds["time"].attrs = {"long_name": "Time"}
        ds["lon"].attrs = {"long_name": "Longitude", "units": "Degrees East"}
        ds["lat"].attrs = {"long_name": "Latitude", "units": "Degrees North"}

        return ds
