import copy
import importlib.metadata
import logging
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
import xarray as xr
import yaml
from matplotlib.axes import Axes

from roms_tools.constants import (
    MAXIMUM_GRID_SIZE,
    R_EARTH,
    UCLA_VSTRETCHING,
    UCLA_VTRANSFORM,
    Convention,
    validate_convention,
)
from roms_tools.plot import plot, plot_topography_comparison
from roms_tools.setup.mask import add_mask, add_velocity_masks
from roms_tools.setup.topography import add_topography, custom_topography_near_grid
from roms_tools.setup.utils import (
    Timed,
    extract_single_value,
    gc_dist,
    get_target_coords,
    pop_grid_data,
    write_to_yaml,
)
from roms_tools.utils import (
    DEFAULT_NETCDF_FORMAT,
    NetCDFFormat,
    average_angle,
    interpolate_from_rho_to_u,
    interpolate_from_rho_to_v,
    save_datasets,
)
from roms_tools.vertical_coordinate import (
    compute_depth_coordinates,
    get_vertical_coordinate,
    sigma_stretch,
)


@dataclass(kw_only=True)
class Grid:
    """A single ROMS grid, used for creating, plotting, and then saving a new ROMS
    domain grid.

    The grid generation consists of four steps:

    1.  Creating the horizontal grid
    2.  Creating the mask
    3.  Generating the topography
    4.  Preparing the vertical coordinate system

    Parameters
    ----------
    nx : int
        Number of grid points in the x-direction.
    ny : int
        Number of grid points in the y-direction.
    size_x : float
        Domain size in the x-direction (in kilometers).
    size_y : float
        Domain size in the y-direction (in kilometers).
    center_lon : float
        Longitude of grid center.
    center_lat : float
        Latitude of grid center.
    rot : float, optional
        Rotation of grid x-direction from lines of constant latitude, measured in degrees.
        Positive values represent a counterclockwise rotation.
        The default is 0, which means that the x-direction of the grid is aligned with lines of constant latitude.
    topography_source : Dict[str, Union[str, Path]], optional
        Dictionary specifying the source of the topography data:

        - "name" (str): The name of the topography data source (e.g., "SRTM15", "custom").
          With "custom", ``path`` is user-provided topography file:

          - A CSV file (``.csv``) has a header row naming the columns ``lat``, ``lon``,
            and ``z``, in any order. Other columns are ignored.
          - A NetCDF file (``.nc``) has variables ``lat``, ``lon``, and ``z``: a gridded
            ``z(lat, lon)``, 2-D ``lat`` and ``lon``, or a list of points. A gridded
            ``z(lat, lon)`` on 1-D ``lat`` and ``lon`` is read only around the grid,
            so the file can be large; use this layout for large data.
          - ``z`` is elevation in meters, negative below sea level (1 m of water is -1).
            Mark land and missing values as NaN (a blank CSV cell), not -9999.
          - ``lat`` is within [-90, 90], and ``lon`` is entirely in [-180, 180] or
            entirely in [0, 360].
          - If every lat/lon pair appears exactly once, the file is gridded and is
            processed like the named sources, with missing ``z`` filled from the
            surrounding cells.
          - Any other set of points is scattered and is interpolated linearly, which is
            slower and warns where the points are sparse. Missing ``z`` is dropped, and
            ``z`` is averaged over repeated positions. Grid points outside the area the
            scattered data cover, such as land, take the depth of the nearest scattered
            data point, so the scattered data need to cover only the water. Water grid
            points more than 4 grid spacings outside the lat/lon extent of the provided
            data will raise an error.

        - "path" (Union[str, Path, List[Union[str, Path]]]): The path to the raw data file. Can be a string or a Path object.

        The default is "ETOPO5", which does not require a path.
    mask_shapefile: str | Path | None, optional
        Path to a custom shapefile to use to determine the land mask; if None, use NaturalEarth 10m.
    close_narrow_channels : bool, optional
        Whether to close narrow water channels in the mask after it is generated.
        The default is False.
    hmin : float, optional
       The minimum ocean depth (in meters). The default is 5.0.
    N : int, optional
        The number of vertical levels. The default for a new grid is 100.
    theta_s : float, optional
        The surface control parameter. Must satisfy 0 < theta_s <= 10 for `vstretching`
        4 and 5. The default for a new grid is 5.0.
    theta_b : float, optional
        The bottom control parameter. Must satisfy 0 < theta_b <= 10 for `vstretching`
        4 and 5. The default for a new grid is 2.0.
    hc : float, optional
        The critical depth (in meters). The default for a new grid is 300.0.
    vtransform : int, optional
        The ROMS vertical transformation equation (``Vtransform``), 1 or 2. The default
        is 2, the only option in UCLA-ROMS.
    vstretching : int, optional
        The ROMS vertical stretching function (``Vstretching``), 1 to 5. The default is
        4, the only option in UCLA-ROMS.
    verbose: bool, optional
        Indicates whether to print grid generation steps with timing. Defaults to False.
    filename : str or Path, optional
        An existing grid file to load instead of generating a new grid. The vertical
        coordinate parameters are then read from the file. If the file has none, they
        are not assumed: pass `N`, `theta_s`, `theta_b` and `hc` (and `vtransform` and
        `vstretching` for myroms) if the vertical coordinate is needed.

    Raises
    ------
    ValueError
        If you try to create a grid with domain size larger than 25000 km.
    """

    nx: int | None = None
    """Number of grid points in the x-direction."""
    ny: int | None = None
    """Number of grid points in the y-direction."""
    size_x: float | None = None
    """Domain size in the x-direction (in kilometers)."""
    size_y: float | None = None
    """Domain size in the y-direction (in kilometers)."""
    center_lon: float | None = None
    """Longitude of grid center."""
    center_lat: float | None = None
    """Latitude of grid center."""
    rot: float = 0
    """Rotation of grid x-direction from lines of constant latitude, measured in
    degrees."""
    N: int | None = None
    """The number of vertical levels."""
    theta_s: float | None = None
    """The surface control parameter."""
    theta_b: float | None = None
    """The bottom control parameter."""
    hc: float | None = None
    """The critical depth (in meters)."""
    vtransform: int | None = None
    """The ROMS vertical transformation equation (``Vtransform``)."""
    vstretching: int | None = None
    """The ROMS vertical stretching function (``Vstretching``)."""
    topography_source: dict[str, str | Path | list[str | Path]] | None = None
    """Dictionary specifying the source of the topography data."""
    mask_shapefile: str | Path | None = None
    """Path to a custom shapefile to use to determine the landmask; if None, use NaturalEarth 10m."""
    close_narrow_channels: bool = False
    """Whether to close narrow water channels in the mask.
    Default is False."""
    hmin: float = 5.0
    """The minimum ocean depth (in meters)."""
    verbose: bool = False
    """Whether to print grid generation steps with timing."""
    filename: str | Path | None = None
    """An external file to load instead of generating the grid from params"""

    ds: xr.Dataset = field(init=False, repr=False)
    """An xarray Dataset containing post-processed variables ready for input into
    ROMS."""
    straddle: bool = field(init=False, repr=False)
    """Whether the grid straddles the dateline."""

    def __post_init__(self):
        if self.filename is not None:
            conflicting_params = {
                "nx",
                "ny",
                "size_x",
                "size_y",
                "center_lon",
                "center_lat",
            }
            # Check to confirm other parameters are not provided with filename
            param_provided = [k for k, v in vars(self).items() if v is not None]

            extra = set(param_provided).intersection(conflicting_params)
            if extra:
                raise ValueError(
                    f"Unexpected parameter included with `filename`: {extra}.\n"
                    + " Either `filename` or (`nx`, `ny`, `size_x`, `size_y`, `center_lon`, `center_lat`) are accepted."
                )

            loaded = type(self)._from_file(
                filename=self.filename,
                theta_s=self.theta_s,
                theta_b=self.theta_b,
                hc=self.hc,
                N=self.N,
                vtransform=self.vtransform,
                vstretching=self.vstretching,
                verbose=self.verbose,
            )

            self.__dict__.update(loaded.__dict__)

        else:
            # assign defaults here for non-required params
            self.N = self.N or 100
            self.theta_s = 5.0 if self.theta_s is None else self.theta_s
            self.theta_b = 2.0 if self.theta_b is None else self.theta_b
            self.hc = 300.0 if self.hc is None else self.hc
            self.vtransform = (
                UCLA_VTRANSFORM if self.vtransform is None else self.vtransform
            )
            self.vstretching = (
                UCLA_VSTRETCHING if self.vstretching is None else self.vstretching
            )
            _check_vertical_options(self.vtransform, self.vstretching)

            self._input_checks()

            # Horizontal grid
            self._create_horizontal_grid()

            # Check if the Greenwich meridian goes through the domain.
            self._straddle()

            # Mask
            self.update_mask(
                mask_shapefile=self.mask_shapefile,
                close_narrow_channels=self.close_narrow_channels,
                verbose=self.verbose,
            )

            # Coarsen the dataset if needed
            self._coarsen()

            # Topography
            self.update_topography(
                topography_source=self.topography_source,
                hmin=self.hmin,
                verbose=self.verbose,
            )

            # Vertical coordinate system
            self.update_vertical_coordinate(
                N=self.N,
                theta_s=self.theta_s,
                theta_b=self.theta_b,
                hc=self.hc,
                verbose=self.verbose,
                vtransform=self.vtransform,
                vstretching=self.vstretching,
            )

            self.parent_info = None

    def _input_checks(self):
        for var in ("nx", "ny", "size_x", "size_y", "center_lon", "center_lat"):
            if getattr(self, var) is None:
                raise ValueError(
                    f"{var} is required unless loading from an existing grid."
                )

        if self.topography_source is None:
            self.topography_source = {"name": "ETOPO5"}

        if "name" not in self.topography_source:
            raise ValueError(
                "`topography_source` must include a 'name' key specifying the data source."
            )

        if self.topography_source["name"] != "ETOPO5":
            if "path" not in self.topography_source:
                raise ValueError(
                    "`topography_source` must include a 'path' key when the 'name' is not 'ETOPO5'."
                )

    def update_mask(
        self,
        mask_shapefile: str | Path | None = None,
        close_narrow_channels: bool | None = None,
        verbose: bool = False,
    ) -> None:
        """
        Update the land mask of the current grid dataset.

        The following steps are executed:

        1. Infer mask from coastlines
        2. Close narrow channels if requested
        3. Fill enclosed basins
        4. Update dataset stored in `self.ds`.

        Parameters
        ----------
        mask_shapefile : str or Path, optional
            Path to a coastal shapefile to derive the land mask. If `None`,
            the default Natural Earth 10m coastline dataset is used.
        close_narrow_channels : bool, optional
            Whether to close narrow water channels. If `None`, uses
            the value from `self.close_narrow_channels`. Default is `None`.
        verbose : bool, default False
            If True, prints timing and progress information.

        Returns
        -------
        None
            Updates the `self.ds` attribute in place with the new mask.

        """
        # Determine if we should close narrow channels
        should_close = (
            close_narrow_channels
            if close_narrow_channels is not None
            else self.close_narrow_channels
        )
        with Timed("=== Making the mask ===", verbose=verbose):
            ds = add_mask(
                self.ds,
                shapefile=mask_shapefile,
                close_narrow_channels=should_close,
                verbose=verbose,
            )
            self.ds = ds
            self.mask_shapefile = mask_shapefile
            self.close_narrow_channels = should_close

        # Update velocity masks after modifying mask_rho
        add_velocity_masks(self.ds)

    def update_topography(
        self,
        topography_source: dict | None = None,
        hmin: float | None = None,
        verbose: bool = False,
    ) -> None:
        """
        Update the grid dataset with processed topography.

        This method performs the following operations:

        1. Regrids the topography from the specified source.
        2. Applies domain-wide and local smoothing.
        3. Enforces the minimum depth constraint ``hmin``.
        4. Updates the internal dataset (``self.ds``) with the processed bathymetry.

        Parameters
        ----------
        topography_source : dict, optional
            Dictionary specifying the topography data source with keys:

            - ``"name"`` (str): Name of the topography dataset (e.g. ``"SRTM15"``,
              ``"custom"``). For the file a ``"custom"`` source needs, see
              ``topography_source`` in :class:`Grid`.
            - ``"path"`` (str or pathlib.Path): Path to the raw data file

            If not provided, `topography_source` will remain unchanged (i.e., the existing value will not be overwritten).

        hmin : float, optional
            Minimum ocean depth in meters.
            If not provided, `hmin` will remain unchanged (i.e., the existing value will not be overwritten).

        verbose : bool, optional
            If True, print detailed information about the processing steps and timing.
            Defaults to False.

        Returns
        -------
        None
            Updates ``self.ds`` in place.
        """
        if topography_source is None:
            topography_source = self.topography_source

        if hmin is None:
            hmin = self.hmin

        # This can only happen for externally generated grids read via Grid.from_file()
        if topography_source is None:
            raise ValueError(
                "Topography source information is not available. "
                "Please provide `topography_source` explicitly when calling "
                "`update_topography()`."
            )
        # This can only happen for externally generated grids read via Grid.from_file()
        if hmin is None:
            raise ValueError(
                "Minimal ocean depth is not available. "
                "Please provide `hmin` explicitly when calling `update_topography()`."
            )

        name = topography_source["name"]  # type: ignore[index]
        # Store the path as a string, so the source can be written to YAML and NetCDF
        path = topography_source.get("path")  # type: ignore[union-attr]
        if path is not None:
            topography_source = {
                **topography_source,
                "path": [str(p) for p in path]
                if isinstance(path, list | tuple)
                else str(path),
            }

        # Extract target coordinates for processing
        target_coords = get_target_coords(self)

        with Timed(
            f"=== Generating the topography using {name} data and hmin = {hmin} meters ===",
            verbose=verbose,
        ):
            ds = add_topography(
                ds=self.ds,
                target_coords=target_coords,
                topography_source=topography_source,
                hmin=hmin,
                verbose=verbose,
            )

            # Update the grid's dataset and related attributes
            self.ds = ds
            self.topography_source = topography_source
            self.hmin = hmin

    def update_vertical_coordinate(
        self,
        N=None,
        theta_s=None,
        theta_b=None,
        hc=None,
        verbose=False,
        vtransform=None,
        vstretching=None,
    ) -> None:
        """Create vertical coordinate variables for the ROMS grid.

        This method computes the S-coordinate stretching curves at rho- and
        w-points.

        Parameters
        ----------
        N : int
            Number of vertical levels.
            If not provided, `N` will remain unchanged (i.e., the existing value will not be overwritten).
        theta_s : float
            S-coordinate surface control parameter.
            If not provided, `theta_s` will remain unchanged (i.e., the existing value will not be overwritten).
        theta_b : float
            S-coordinate bottom control parameter.
            If not provided, `theta_b` will remain unchanged (i.e., the existing value will not be overwritten).
        hc : float
            Critical depth (m) used in ROMS vertical coordinate stretching. With
            `vtransform` 1, ROMS uses the smaller of `hc` (``Tcline``) and the minimum depth.
            If not provided, `hc` will remain unchanged (i.e., the existing value will not be overwritten).
        verbose: bool, optional
            Indicates whether to print vertical coordinate generation steps with timing. Defaults to False.
        vtransform : int, optional
            ROMS vertical transformation equation, 1 or 2.
            If not provided, `vtransform` will remain unchanged.
        vstretching : int, optional
            ROMS vertical stretching function, 1 to 5.
            If not provided, `vstretching` will remain unchanged.

        Returns
        -------
        None
            This method modifies the dataset in place by adding vertical coordinate variables.
        """
        N = self.N if N is None else N
        theta_s = self.theta_s if theta_s is None else theta_s
        theta_b = self.theta_b if theta_b is None else theta_b
        hc = self.hc if hc is None else hc
        vtransform = self.vtransform if vtransform is None else vtransform
        vstretching = self.vstretching if vstretching is None else vstretching
        _check_vertical_options(vtransform, vstretching)

        if vtransform == 1:
            # ROMS uses hc = min(hmin, Tcline) with Vtransform 1
            min_depth = max(float(self.ds.h.min()), 0.0)
            if hc > min_depth:
                logging.warning(
                    f"Using hc = {min_depth} (the minimum depth) since vtransform = 1."
                )
                hc = min_depth

        with Timed(
            f"=== Preparing the vertical coordinate system using N = {N}, theta_s = {theta_s}, theta_b = {theta_b}, hc = {hc}, vtransform = {vtransform}, vstretching = {vstretching} ===",
            verbose=verbose,
        ):
            ds = self.ds
            # need to drop vertical coordinates because they could cause conflict if N changed
            vars_to_drop = [
                "layer_depth_rho",
                "layer_depth_u",
                "layer_depth_v",
                "interface_depth_rho",
                "interface_depth_u",
                "interface_depth_v",
                "sigma_r",
                "sigma_w",
                "Cs_w",
                "Cs_r",
            ]

            for var in vars_to_drop:
                if var in ds.variables:
                    ds = ds.drop_vars(var)

            cs_r, sigma_r = sigma_stretch(theta_s, theta_b, N, "r", vstretching)
            cs_w, sigma_w = sigma_stretch(theta_s, theta_b, N, "w", vstretching)

            ds["sigma_r"] = sigma_r.astype(np.float32)
            ds["sigma_r"].attrs["long_name"] = (
                "Fractional vertical stretching coordinate at rho-points"
            )
            ds["sigma_r"].attrs["units"] = "nondimensional"

            ds["Cs_r"] = cs_r.astype(np.float32)
            ds["Cs_r"].attrs["long_name"] = "Vertical stretching function at rho-points"
            ds["Cs_r"].attrs["units"] = "nondimensional"

            ds["sigma_w"] = sigma_w.astype(np.float32)
            ds["sigma_w"].attrs["long_name"] = (
                "Fractional vertical stretching coordinate at w-points"
            )
            ds["sigma_w"].attrs["units"] = "nondimensional"

            ds["Cs_w"] = cs_w.astype(np.float32)
            ds["Cs_w"].attrs["long_name"] = "Vertical stretching function at w-points"
            ds["Cs_w"].attrs["units"] = "nondimensional"

            ds.attrs["theta_s"] = np.float32(theta_s)
            ds.attrs["theta_b"] = np.float32(theta_b)
            ds.attrs["hc"] = np.float32(hc)
            # only recorded if they differ from UCLA-ROMS's
            for name, value, default in [
                ("Vtransform", vtransform, UCLA_VTRANSFORM),
                ("Vstretching", vstretching, UCLA_VSTRETCHING),
            ]:
                if value == default:
                    ds.attrs.pop(name, None)
                else:
                    ds.attrs[name] = value

            self.ds = ds
            self.theta_s = theta_s
            self.theta_b = theta_b
            self.hc = hc
            self.N = N
            self.vtransform = vtransform
            self.vstretching = vstretching

    def _straddle(self) -> None:
        """Check if the Greenwich meridian goes through the domain.

        This method sets the `straddle` attribute to `True` if the Greenwich meridian
        (0° longitude) intersects the domain defined by `lon_rho`. Otherwise, it sets
        the `straddle` attribute to `False`.

        The check is based on whether the longitudinal differences between adjacent
        points exceed 300 degrees, indicating a potential wraparound of longitude.
        """
        if (
            np.abs(self.ds.lon_rho.diff("xi_rho")).max() > 300
            or np.abs(self.ds.lon_rho.diff("eta_rho")).max() > 300
        ):
            self.straddle = True
        else:
            self.straddle = False

        self.ds.attrs["straddle"] = str(self.straddle)

    def _coarsen(self):
        """Update the grid by adding grid variables that are coarsened versions of the
        original fine-resoluion grid variables. The coarsening is by a factor of two.

        The specific variables being coarsened are:
        - `lon_rho` -> `lon_coarse`: Longitude at rho points.
        - `lat_rho` -> `lat_coarse`: Latitude at rho points.
        - `angle` -> `angle_coarse`: Angle between the xi axis and true east.
        - `mask_rho` -> `mask_coarse`: Land/sea mask at rho points.
        """
        d = {
            "angle": "angle_coarse",
            "mask_rho": "mask_coarse",
            "lat_rho": "lat_coarse",
            "lon_rho": "lon_coarse",
        }

        ds = self.ds

        for fine_var, coarse_var in d.items():
            fine_field = ds[fine_var]
            if self.straddle and fine_var == "lon_rho":
                fine_field = xr.where(fine_field > 180, fine_field - 360, fine_field)

            if fine_var == "angle":
                coarse_field = average_angle(fine_field, _f2c)
            else:
                coarse_field = _f2c(fine_field)
            if fine_var == "lon_rho":
                coarse_field = xr.where(
                    coarse_field < 0, coarse_field + 360, coarse_field
                )
            if coarse_var in ["lon_coarse", "lat_coarse"]:
                ds = ds.assign_coords({coarse_var: coarse_field})
            else:
                ds[coarse_var] = coarse_field

            del fine_field, coarse_field

        ds["mask_coarse"] = xr.where(ds["mask_coarse"] > 0.5, 1, 0).astype(np.int32)

        for fine_var, coarse_var in d.items():
            long_name = ds[fine_var].attrs.get(
                "long_name", ds[fine_var].attrs.get("Long_name", "")
            )
            ds[coarse_var].attrs["long_name"] = f"{long_name} on coarsened grid"
            if "units" in ds[fine_var].attrs:
                ds[coarse_var].attrs["units"] = ds[fine_var].attrs["units"]

        self.ds = ds

    def plot(
        self,
        lat: float | None = None,
        lon: float | None = None,
        with_dim_names: bool = False,
        save_path: str | None = None,
    ) -> None:
        """Plot the grid with bathymetry.

        Depending on the arguments, this will either:
          * Plot the full horizontal grid (if both `lat` and `lon` are None),
          * Plot a zonal (east-west) vertical section at a given latitude (`lat`),
          * Plot a meridional (south-north) vertical section at a given longitude (`lon`).

        Parameters
        ----------
        lat : float, optional
            Latitude in degrees at which to plot a vertical (zonal) section. Cannot be
            provided together with `lon`. Default is None.

        lon : float, optional
            Longitude in degrees at which to plot a vertical (meridional) section. Cannot be
            provided together with `lat`. Default is None.

        with_dim_names : bool, optional
            If True and no section is requested (i.e., both `lat` and `lon` are None), annotate
            the plot with the underlying dimension names. Default is False.

        save_path : str, optional
            Path to save the generated plot. If None, the plot is shown interactively.
            Default is None.

        Raises
        ------
        ValueError
            If both `lat` and `lon` are specified simultaneously.

        Returns
        -------
        None
            This method does not return any value. It generates and displays a plot.
        """
        if lat is not None and lon is not None:
            raise ValueError("Specify either `lat` or `lon`, not both.")

        field = self.ds["h"]

        plot(
            field=field,
            grid_ds=self.ds,
            lat=lat,
            lon=lon,
            yincrease=False,
            with_dim_names=with_dim_names,
            save_path=save_path,
            cmap_name="YlGnBu",
        )

    def plot_compare(
        self, include_data_points: bool = False, save_path: str | None = None
    ) -> None:
        """Plot custom topography data beside the grid's bathymetry.

        Only for a grid whose topography comes from the user-provided data file
        (``topography_source={"name": "custom", ...}``), which is read again. The
        left panel shows the data at its own positions: a map for gridded data, dots
        for scattered points. The right panel shows the bathymetry ``h`` on the grid, as
        :meth:`plot` does. Both panels show the grid's extent and share one color
        scale of depth; land, and data cells without a depth, are gray. More than a
        million data points are thinned evenly for the plot, as the left panel's
        title then says.

        Parameters
        ----------
        include_data_points : bool, optional
            If True, mark the position of each data point on the right panel, to
            show where the bathymetry was interpolated or filled between points.
            Default is False.
        save_path : str, optional
            Path to save the generated plot. If None, the plot is shown
            interactively. Default is None.

        Raises
        ------
        ValueError
            If the grid's topography does not come from a custom file.
        """
        source = self.topography_source or {}
        if source.get("name") != "custom":
            raise ValueError(
                "plot_compare needs a grid whose topography comes from a custom data file "
                f'(topography_source name "custom"), but this grid uses '
                f'"{source.get("name")}".'
            )
        data_z = custom_topography_near_grid(
            source,
            get_target_coords(self),
            grid_spacing=np.sqrt(1 / self.ds["pm"] / self.ds["pn"]),
        )
        # A custom source has a single path
        path = cast(str | Path, source["path"])
        plot_topography_comparison(
            data_z,
            self.ds,
            data_name=Path(path).name,
            include_data_points=include_data_points,
            save_path=save_path,
        )

    def plot_vertical_coordinate(
        self,
        s: int | None = None,
        eta: int | None = None,
        xi: int | None = None,
        max_nr_layer_contours: int | None = None,
        ax: Axes | None = None,
    ) -> None:
        """Plot the layer depth for a given eta-, xi-, or s-slice.

        Parameters
        ----------
        s: int, optional
            The s-index to plot. Default is None.
        eta : int, optional
            The eta-index to plot. Default is None.
        xi : int, optional
            The xi-index to plot. Default is None.
        max_nr_layer_contours : int, optional
            Number of layer contours displayed. Only relevant when plotting a vertical section. Default is all.
        ax : matplotlib.axes.Axes, optional
            The axes to plot on. If None, a new figure is created. Note that this argument is ignored for 2D horizontal plots.

        Returns
        -------
        None
            This method does not return any value. It generates and displays a plot.

        Raises
        ------
        ValueError
            If not exactly one of s, eta, xi is specified.
        """
        if sum(i is not None for i in [s, eta, xi]) != 1:
            raise ValueError("Exactly one of s, eta, or xi must be specified.")

        if s is not None:
            field = compute_depth_coordinates(
                self.ds, zeta=0, depth_type="layer", location="rho"
            )
            layer_contours = False
            add_colorbar = True
        else:
            get_vertical_coordinate(
                self.ds
            )  # raises if there is no vertical coordinate
            field = xr.zeros_like(self.ds.s_rho * self.ds["h"])
            field.attrs["long_name"] = "layer depth at rho-points"
            layer_contours = True
            add_colorbar = False

        plot(
            field=field,
            grid_ds=self.ds,
            s=s,
            eta=eta,
            xi=xi,
            layer_contours=layer_contours,
            max_nr_layer_contours=max_nr_layer_contours,
            cmap_name="YlGnBu",
            add_colorbar=add_colorbar,
        )

    def save(
        self,
        filepath: str | Path,
        format: NetCDFFormat = DEFAULT_NETCDF_FORMAT,
        convention: Convention = "ucla",
    ) -> None:
        """Save the grid information to a NetCDF file.

        Parameters
        ----------
        filepath : Union[str, Path]
            The base path or filename where the dataset should be saved.
        format : {"NETCDF4", "NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"}, optional
            NetCDF file format. Defaults to ``"NETCDF4"``.
        convention : {"ucla", "myroms"}, optional
            ROMS convention to write the file for. ``"myroms"`` also writes the classic ROMS grid variables ``xl``, ``el``, ``dndx``, ``dmde``, ``mask_psi``, ``lon_psi`` and ``lat_psi`` that myroms (https://www.myroms.org) requires. Defaults to ``"ucla"``.

        Returns
        -------
        List[Path]
            A list of Path objects for the filenames that were saved.
        """
        validate_convention(convention)

        # Ensure filepath is a Path object
        filepath = Path(filepath)

        # Remove ".nc" suffix if present
        if filepath.suffix == ".nc":
            filepath = filepath.with_suffix("")

        ds = self.ds.load()
        if convention == "myroms":
            ds = add_classic_grid_variables(ds)
        dataset_list = [ds]
        output_filenames = [str(filepath)]

        saved_filenames = save_datasets(dataset_list, output_filenames, format=format)

        return saved_filenames

    @classmethod
    def _from_file(
        cls,
        filename: str | Path,
        theta_s: float | None = None,
        theta_b: float | None = None,
        hc: float | None = None,
        N: int | None = None,
        vtransform: int | None = None,
        vstretching: int | None = None,
        **kwargs,
    ) -> "Grid":
        """Create a Grid instance from an existing file.

        Parameters
        ----------
        filename : Union[str, Path]
            Path to the file containing the grid information.
        theta_s : float, optional
            Surface stretching parameter for vertical coordinate.
        theta_b : float, optional
            Bottom stretching parameter for vertical coordinate.
        hc : float, optional
            Critical depth for vertical coordinate.
        N : int, optional
            Number of vertical levels for vertical coordinate.
        vtransform : int, optional
            ROMS vertical transformation equation, given with the other vertical
            coordinate parameters. Defaults to the file's value, or 2.
        vstretching : int, optional
            ROMS vertical stretching function, given with the other vertical
            coordinate parameters. Defaults to the file's value, or 4.
        verbose: bool, optional
            Indicates whether to print grid generation steps with timing. Defaults to False.

        Returns
        -------
        Grid
            A new instance of Grid populated with data from the file.
        """
        # Validate that either all or none of the vertical grid parameters are provided
        user_params = [theta_s, theta_b, hc, N]
        num_provided = sum(p is not None for p in user_params)
        if 0 < num_provided < 4:
            raise ValueError(
                "If specifying vertical coordinate parameters, you must provide all of: "
                "theta_s, theta_b, hc, and N."
            )
        if num_provided == 0 and (vtransform is not None or vstretching is not None):
            raise ValueError(
                "vtransform and vstretching must be provided together with theta_s, "
                "theta_b, hc, and N."
            )

        # Load the dataset from the file. Grid files are small, so eagerly load
        # the data and close the underlying file handle immediately, rather than
        # keeping it open via lazy loading. On Windows, an open file handle
        # prevents the file from later being overwritten or deleted (e.g. by a
        # subsequent grid.save() to the same path, or pytest tmp dir cleanup),
        # raising PermissionError; POSIX systems allow this, which masks the
        # leak there.
        with xr.open_dataset(filename) as f:
            ds = f.load()

        _warn_if_angle_reversed(ds, filename)

        if not all(mask in ds for mask in ["mask_u", "mask_v"]):
            ds = add_velocity_masks(ds)

        # Create a new Grid instance without calling __init__ and __post_init__
        grid = cls.__new__(cls)

        # Set the dataset for the grid instance
        grid.ds = ds

        # Check if the Greenwich meridian goes through the domain.
        grid._straddle()

        if not all(coord in grid.ds for coord in ["lat_u", "lon_u", "lat_v", "lon_v"]):
            ds = _add_lat_lon_at_velocity_points(grid.ds, grid.straddle)
            grid.ds = ds

        # Coarsen the grid if necessary
        if not all(
            var in grid.ds
            for var in [
                "lon_coarse",
                "lat_coarse",
                "angle_coarse",
                "mask_coarse",
            ]
        ):
            grid._coarsen()

        # Move variables to coordinates if necessary
        for var in ["lat_rho", "lon_rho", "lat_coarse", "lon_coarse"]:
            if var not in ds.coords:
                ds = grid.ds.set_coords(var)
                grid.ds = ds

        if "xl" in ds and "roms_tools_version" not in ds.attrs:
            logging.warning(
                "This grid file was not made by ROMS-Tools and uses the classic ROMS grid "
                "layout. If it is for myroms, pass vtransform and vstretching (defaults 2 "
                "and 4) with the vertical coordinate parameters and convention='myroms' to "
                "the forcing classes; ROMS-Tools writes UCLA-ROMS inputs by default."
            )
        grid.vtransform = (
            int(grid.ds.attrs.get("Vtransform", UCLA_VTRANSFORM))
            if vtransform is None
            else vtransform
        )
        grid.vstretching = (
            int(grid.ds.attrs.get("Vstretching", UCLA_VSTRETCHING))
            if vstretching is None
            else vstretching
        )
        _check_vertical_options(grid.vtransform, grid.vstretching)

        # Check if vertical coordinates already exist
        if all(var in grid.ds for var in ["Cs_r", "Cs_w"]):
            prior_Cs_r = grid.ds.Cs_r.copy(deep=True)
            prior_Cs_w = grid.ds.Cs_w.copy(deep=True)
        else:
            prior_Cs_r = None
            prior_Cs_w = None

        # Case: user provides all vertical coordinate parameters
        if num_provided == 4:
            grid.update_vertical_coordinate(
                N=N, theta_s=theta_s, theta_b=theta_b, hc=hc, verbose=True
            )

            if prior_Cs_r is not None and prior_Cs_w is not None:
                # Check for consistency between provided and file-stored vertical coordinates
                if (grid.ds.Cs_r.shape != prior_Cs_r.shape) or (
                    grid.ds.Cs_w.shape != prior_Cs_w.shape
                ):
                    raise ValueError(
                        "The grid file contains vertical coordinates (Cs_r, Cs_w), but their shapes "
                        "are inconsistent with the provided N."
                    )
                if not (
                    np.allclose(grid.ds.Cs_r, prior_Cs_r)
                    and np.allclose(grid.ds.Cs_w, prior_Cs_w)
                ):
                    raise ValueError(
                        "The grid file contains vertical coordinates (Cs_r, Cs_w), "
                        "but they are inconsistent with the provided theta_s, theta_b, hc, and N."
                    )

        elif all(attr in grid.ds.attrs for attr in ["theta_s", "theta_b", "hc"]):
            if prior_Cs_r is None or prior_Cs_w is None:
                theta_s = grid.ds.attrs["theta_s"].item()
                theta_b = grid.ds.attrs["theta_b"].item()
                hc = grid.ds.attrs["hc"].item()
                N = len(grid.ds.s_rho)

                grid.update_vertical_coordinate(
                    N=N, theta_s=theta_s, theta_b=theta_b, hc=hc, verbose=True
                )

        # Case: user did not provide vertical coordinate parameters
        else:
            logging.warning(
                "The grid file has no vertical coordinate parameters (theta_s, theta_b, hc). "
                "Provide N, theta_s, theta_b and hc if the vertical coordinate is needed."
            )

        # Assign vertical coordinate metadata
        if all(attr in grid.ds.attrs for attr in ["theta_s", "theta_b", "hc"]):
            grid.theta_s = grid.ds.attrs["theta_s"].item()
            grid.theta_b = grid.ds.attrs["theta_b"].item()
            grid.hc = grid.ds.attrs["hc"].item()
            grid.N = len(grid.ds.s_rho)

        # Manually set the remaining attributes by extracting parameters from dataset
        grid.nx = ds.sizes["xi_rho"] - 2
        grid.ny = ds.sizes["eta_rho"] - 2

        _T = TypeVar("_T")

        def _get_value_from_file(
            attr_name: str, var_name: str, title_key: str, default: _T
        ) -> float | _T:
            if attr_name in ds.attrs:
                return float(ds.attrs[attr_name])
            if var_name in ds:
                return float(extract_single_value(ds[var_name]))
            if "title" in ds.attrs:
                match = re.search(
                    rf"{title_key}:\s*(-?\d+(?:\.\d+)?)", ds.attrs["title"]
                )
                if match:
                    return float(match.group(1))
            if filename is not None:
                return default

            raise ValueError(
                f"Missing grid information: '{attr_name}' attribute, '{var_name}' variable, or "
                f"'{title_key}' in 'title' attribute must be present in the dataset."
            )

        grid.center_lon = _get_value_from_file("center_lon", "tra_lon", "Lon", None)
        grid.center_lat = _get_value_from_file("center_lat", "tra_lat", "Lat", None)
        grid.rot = _get_value_from_file("rot", "rotate", "rotate", 0)

        for attr in [
            "size_x",
            "size_y",
            "hmin",
        ]:
            if attr in ds.attrs:
                value = float(ds.attrs[attr])
            else:
                value = None

            object.__setattr__(grid, attr, value)

        if "topography_source_name" in ds.attrs:
            if "topography_source_path" in ds.attrs:
                topo_source = {
                    "name": ds.attrs["topography_source_name"],
                    "path": ds.attrs["topography_source_path"],
                }
            else:
                topo_source = {"name": ds.attrs["topography_source_name"]}
        else:
            topo_source = None
        grid.topography_source = topo_source

        if "mask_shapefile" in ds.attrs:
            mask_shapefile = ds.attrs["mask_shapefile"]
        else:
            mask_shapefile = None

        grid.mask_shapefile = mask_shapefile

        if "close_narrow_channels" in ds.attrs:
            close_narrow_channels = ds.attrs["close_narrow_channels"].lower() == "true"
        else:
            close_narrow_channels = None

        grid.close_narrow_channels = close_narrow_channels

        return grid

    def grid_to_dict(self) -> dict:
        """Put all grid parameters into a dictionary."""
        data = asdict(self)
        data = pop_grid_data(data)

        # If parameters needed for ROMS-Tools replication are missing, store only filepath
        # Only if externally-generated grid
        if any(
            data[k] is None for k in ["size_x", "size_y", "topography_source", "hmin"]
        ):
            data = {"filename": os.path.abspath(data["filename"])}
        elif "filename" in data:
            del data["filename"]

        return data

    def to_yaml(self, filepath: str | Path) -> None:
        """Export the parameters of the class to a YAML file, including the version of
        roms-tools.

        Parameters
        ----------
        filepath : Union[str, Path]
            The path to the YAML file where the parameters will be saved.
        """
        data = self.grid_to_dict()

        if "parent_info" in self.__dict__:
            data["parent_info"] = self.__dict__["parent_info"]

        forcing_dict = {self.__class__.__name__: data}

        write_to_yaml(forcing_dict, filepath)

    @classmethod
    def from_yaml(
        cls, filepath: str | Path, verbose: bool = False, **kwargs: Any
    ) -> "Grid":
        """Create an instance of the class from a YAML file.

        Parameters
        ----------
        filepath : Union[str, Path]
            The path to the YAML file from which the parameters will be read.
        verbose : bool, optional
            Indicates whether to print grid generation steps with timing. Defaults to False.
        **kwargs : Any
            Additional keyword arguments:

            - section_name : str, optional (default: "Grid")
              The name of the YAML section containing the grid configuration.

        Returns
        -------
        Grid
            An instance of the Grid class initialized with the parameters from the YAML file.

        Raises
        ------
        ValueError
            If the ROMS-Tools version is not found in the YAML file or if the specified section
            does not exist in the file.

        Warnings
        --------
        Issues a warning if the ROMS-Tools version in the YAML header does not match the
        currently installed version.
        """
        section_name: str = kwargs.pop("section_name", None) or "Grid"

        filepath = Path(filepath)
        # Read the entire file content
        with filepath.open("r") as file:
            file_content = file.read()

        # Split the content into YAML documents
        documents = list(yaml.safe_load_all(file_content))

        header_data = None
        grid_data = None

        # Iterate over documents to find the header and grid configuration
        for doc in documents:
            if doc is None:
                continue
            if "roms_tools_version" in doc:
                header_data = doc
            elif section_name in doc:
                grid_data = doc[section_name]

        if header_data is None:
            raise ValueError("Version of ROMS-Tools not found in the YAML file.")
        else:
            # Check the roms_tools_version
            roms_tools_version_header = header_data.get("roms_tools_version")
            # Get current version of roms-tools
            try:
                roms_tools_version_current = importlib.metadata.version("roms-tools")
            except importlib.metadata.PackageNotFoundError:
                roms_tools_version_current = "unknown"

            if roms_tools_version_header != roms_tools_version_current:
                logging.warning(
                    f"Current roms-tools version ({roms_tools_version_current}) does not match the version in the YAML header ({roms_tools_version_header}).",
                )

        if grid_data is None:
            raise ValueError("No Grid configuration found in the YAML file.")

        parent_info = grid_data.pop("parent_info", None)
        if parent_info:
            from roms_tools.setup.nesting import align_grids

            parent_grid = cls(**parent_info, verbose=verbose)
            child_grid = cls(**grid_data, verbose=verbose)

            logging.info("Recreating parent grid and aligning...")
            logging.disable(logging.INFO)
            child_grid = align_grids(parent_grid, child_grid, verbose=False)
            logging.disable(logging.NOTSET)
            logging.info("Grid alignment complete.")
            return child_grid

        return cls(**grid_data, verbose=verbose)

    def __repr__(self) -> str:
        """Return a string representation of the object with non-None attributes,
        excluding 'ds'.
        """
        cls = self.__class__
        cls_name = cls.__name__
        # Filter attributes to exclude 'ds' and those with None values
        attr_dict = {
            k: v for k, v in self.__dict__.items() if k != "ds" and v is not None
        }
        attr_str = ", ".join(f"{k}={v!r}" for k, v in attr_dict.items())
        return f"{cls_name}({attr_str})"

    def _create_horizontal_grid(self) -> xr.Dataset:
        """Create the horizontal grid based on a Mercator projection and store it in the
        'ds' attribute.

        Parameters
        ----------
        None

        Returns
        -------
        xr.Dataset
            The created horizontal grid dataset, including coordinates, grid metrics, angles, and metadata.

        Notes
        -----
        - Longitude values are adjusted to fall within the range [0, 360].
        - Grid rotation and translation are applied based on the specified parameters.
        """
        with Timed("=== Creating the horizontal grid ===", verbose=self.verbose):
            self._raise_if_domain_size_too_large()

            coords = self._make_initial_lon_lat_ds()

            # rotate coordinate system
            coords = _rotate(coords, self.rot)

            # translate coordinate system
            coords = _translate(coords, self.center_lat, self.center_lon)

            # compute 1/dx and 1/dy
            coords["pm"], coords["pn"] = _compute_coordinate_metrics(coords)

            # compute angle of local grid positive x-axis relative to east
            coords["angle"] = _compute_angle(coords)

            # make sure lons are in [0, 360] range
            for lon in ["lon", "lonu", "lonv", "lonq"]:
                coords[lon] = coords[lon] % (2 * np.pi)

            ds = self._create_grid_ds(coords)

            ds = self._add_global_metadata(ds)

            self.ds = ds

    def _add_global_metadata(self, ds):
        """Add global metadata and attributes to the dataset.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset to which global metadata and attributes will be added.

        Returns
        -------
        xr.Dataset
            The dataset with added global metadata, including grid type, tool version,
            grid dimensions, center coordinates, and rotation.

        Notes
        -----
        - The "spherical" attribute indicates the grid type and is set to "T" (spherical).
        - The ROMS-Tools version is included as "roms_tools_version". If unavailable, it defaults to "unknown".
        """
        ds["spherical"] = xr.DataArray(np.array("T", dtype="S1"))
        ds["spherical"].attrs["Long_name"] = "Grid type logical switch"
        ds["spherical"].attrs["option_T"] = "spherical"

        ds.attrs["title"] = "ROMS grid created by ROMS-Tools"

        # Include the version of roms-tools
        try:
            roms_tools_version = importlib.metadata.version("roms-tools")
        except importlib.metadata.PackageNotFoundError:
            roms_tools_version = "unknown"

        ds.attrs["roms_tools_version"] = roms_tools_version
        ds.attrs["size_x"] = self.size_x
        ds.attrs["size_y"] = self.size_y
        ds.attrs["center_lon"] = self.center_lon
        ds.attrs["center_lat"] = self.center_lat
        ds.attrs["rot"] = self.rot

        return ds

    def _raise_if_domain_size_too_large(self):
        """Raise a ValueError if the domain size exceeds the allowable threshold.

        Checks if either the x or y domain size exceeds the threshold and raises an
        error with appropriate details if the threshold is surpassed.
        """
        if self.size_x > MAXIMUM_GRID_SIZE or self.size_y > MAXIMUM_GRID_SIZE:
            raise ValueError(
                f"Domain size exceeds the allowable limit of {MAXIMUM_GRID_SIZE} km. "
                f"Received dimensions: size_x = {self.size_x} km, size_y = {self.size_y} km. "
                "Please reduce the domain size to meet the threshold."
            )

    def _make_initial_lon_lat_ds(self):
        """Generate initial longitude and latitude arrays with Mercator projection
        around the equator.

        Returns
        -------
        dict
            A dictionary containing the following arrays:
            - lon, lat: 2D arrays of longitudes and latitudes at cell centers.
            - lonu, latu: 2D arrays of longitudes and latitudes at u-points.
            - lonv, latv: 2D arrays of longitudes and latitudes at v-points.
            - lonq, latq: 2D arrays of longitudes and latitudes at cell corners.
        """
        # initially define the domain to be longer in x-direction (dimension "length")
        # than in y-direction (dimension "width") to keep grid distortion minimal
        if self.size_y > self.size_x:
            domain_length = self.size_y * 1e3  # in meters
            domain_width = self.size_x * 1e3
            nl, nw = self.ny, self.nx
        else:
            domain_length = self.size_x * 1e3
            domain_width = self.size_y * 1e3
            nl, nw = self.nx, self.ny

        dlon = domain_length / R_EARTH
        dlat = domain_width / R_EARTH

        # 1D longitude arrays at centers and corners (cell and cell+1)
        lon_array_1d_in_degrees = dlon * np.arange(-0.5, nl + 1.5) / nl - dlon / 2
        lonq_array_1d_in_degrees = dlon * np.arange(-1, nl + 2) / nl - dlon / 2

        mul = 1.0
        # Central longitude spacing (in radians)
        dlon_cen = dlon / nl

        # Iteratively adjust latitude to make grid cells square using aspect ratio correction
        for _ in range(100):
            # Compute Mercator y-limits
            y1 = np.log(np.tan(np.pi / 4 - dlat / 4))
            y2 = np.log(np.tan(np.pi / 4 + dlat / 4))

            # Mercator-transformed latitude coordinates
            y = (y2 - y1) * np.arange(-0.5, nw + 1.5) / nw + y1
            lat_array_1d_in_degrees = np.arctan(np.sinh(y))  # Inverse Mercator

            # Central latitude spacing (in radians)
            i_mid = round(nw / 2)
            dlat_cen = 0.5 * (
                lat_array_1d_in_degrees[i_mid + 1] - lat_array_1d_in_degrees[i_mid - 1]
            )

            # Update multiplicative scaling factor
            mul = dlat_cen / dlon_cen * domain_length / domain_width * nw / nl

            # Update dlat for next iteration
            dlat /= mul

        # Latitudes of corners
        latq_array_1d_in_degrees = np.arctan(
            np.sinh((y2 - y1) * np.arange(-1, nw + 2) / nw + y1)
        )

        # 2D grids for cell centers and corners
        lon, lat = np.meshgrid(lon_array_1d_in_degrees, lat_array_1d_in_degrees)
        lonq, latq = np.meshgrid(lonq_array_1d_in_degrees, latq_array_1d_in_degrees)

        if self.size_y > self.size_x:
            # Rotate grid by 90 degrees because until here the grid has been defined
            # to be longer in x-direction than in y-direction

            lon, lat = _rot_sphere(lon, lat, 90)
            lonq, latq = _rot_sphere(lonq, latq, 90)

            lon = np.transpose(np.flip(lon, 0))
            lat = np.transpose(np.flip(lat, 0))
            lonq = np.transpose(np.flip(lonq, 0))
            latq = np.transpose(np.flip(latq, 0))

        # Inference for u- and v-point coordinates
        lonu = 0.5 * (lon[:, :-1] + lon[:, 1:])
        latu = 0.5 * (lat[:, :-1] + lat[:, 1:])
        lonv = 0.5 * (lon[:-1, :] + lon[1:, :])
        latv = 0.5 * (lat[:-1, :] + lat[1:, :])

        coords = {
            "lon": lon,
            "lat": lat,
            "lonu": lonu,
            "latu": latu,
            "lonv": lonv,
            "latv": latv,
            "lonq": lonq,
            "latq": latq,
        }

        return coords

    def _create_grid_ds(self, coords):
        """Create an xarray Dataset with grid coordinates and metrics.

        Parameters
        ----------
        coords : dict
            Dictionary containing:
            - lon, lat, lonu, latu, lonv, latv : 1d arrays of coordinates (degrees)
            - angle : 2d array (radians)
            - pm, pn : 2d arrays (meter^-1)

        Returns
        -------
        xarray.Dataset
            Dataset with variables: lon_rho, lat_rho, lon_u, lat_u, lon_v, lat_v,
            angle, f (Coriolis parameter), pm, pn.
        """
        ds = xr.Dataset()

        lon_rho = xr.Variable(
            data=coords["lon"] * 180 / np.pi,
            dims=["eta_rho", "xi_rho"],
            attrs={"long_name": "longitude of rho-points", "units": "degrees East"},
        )
        lat_rho = xr.Variable(
            data=coords["lat"] * 180 / np.pi,
            dims=["eta_rho", "xi_rho"],
            attrs={"long_name": "latitude of rho-points", "units": "degrees North"},
        )
        lon_u = xr.Variable(
            data=coords["lonu"] * 180 / np.pi,
            dims=["eta_rho", "xi_u"],
            attrs={"long_name": "longitude of u-points", "units": "degrees East"},
        )
        lat_u = xr.Variable(
            data=coords["latu"] * 180 / np.pi,
            dims=["eta_rho", "xi_u"],
            attrs={"long_name": "latitude of u-points", "units": "degrees North"},
        )
        lon_v = xr.Variable(
            data=coords["lonv"] * 180 / np.pi,
            dims=["eta_v", "xi_rho"],
            attrs={"long_name": "longitude of v-points", "units": "degrees East"},
        )
        lat_v = xr.Variable(
            data=coords["latv"] * 180 / np.pi,
            dims=["eta_v", "xi_rho"],
            attrs={"long_name": "latitude of v-points", "units": "degrees North"},
        )
        # lon_q = xr.Variable(
        #    data=coords["lonq"] * 180 / np.pi,
        #    dims=["eta_psi", "xi_psi"],
        #    attrs={"long_name": "longitude of psi-points", "units": "degrees East"},
        # )
        # lat_q = xr.Variable(
        #    data=coords["latq"] * 180 / np.pi,
        #    dims=["eta_psi", "xi_psi"],
        #    attrs={"long_name": "latitude of psi-points", "units": "degrees North"},
        # )

        ds = ds.assign_coords(
            {
                "lat_rho": lat_rho,
                "lon_rho": lon_rho,
                "lat_u": lat_u,
                "lon_u": lon_u,
                "lat_v": lat_v,
                "lon_v": lon_v,
                # "lat_psi": lat_q,
                # "lon_psi": lon_q,
            }
        )

        ds["angle"] = xr.Variable(
            data=coords["angle"],
            dims=["eta_rho", "xi_rho"],
            attrs={"long_name": "Angle between xi axis and east", "units": "radians"},
        )

        # Coriolis frequency
        f0 = 4 * np.pi * np.sin(coords["lat"]) / (24 * 3600)

        ds["f"] = xr.Variable(
            data=f0,
            dims=["eta_rho", "xi_rho"],
            attrs={
                "long_name": "Coriolis parameter at rho-points",
                "units": "second-1",
            },
        )

        ds["pm"] = xr.Variable(
            data=coords["pm"],
            dims=["eta_rho", "xi_rho"],
            attrs={
                "long_name": "Curvilinear coordinate metric in xi-direction",
                "units": "meter-1",
            },
        )
        ds["pn"] = xr.Variable(
            data=coords["pn"],
            dims=["eta_rho", "xi_rho"],
            attrs={
                "long_name": "Curvilinear coordinate metric in eta-direction",
                "units": "meter-1",
            },
        )

        return ds

    def _compute_exponential_depth_levels(self, Nz=None, max_depth=None, h=None):
        """Compute vertical grid center and face depths using an exponential profile.

        Parameters
        ----------
        Nz : int, optional
            Number of vertical levels. Defaults to `self.N`.

        max_depth : float, optional
            Total depth of the domain. Defaults to `self.ds.h.max().values`.

        h : float, optional
            Scaling parameter for the exponential profile. Defaults to `Nz / 4.5`.

        Returns
        -------
        tuple of numpy.ndarray
            Depth values at the vertical grid centers (`z_centers`) and grid faces (`z_faces`),
            both rounded to two decimal places.
        """
        if Nz is None:
            Nz = self.N
        if max_depth is None:
            max_depth = self.ds.h.max().values
        if h is None:
            h = Nz / 4.5

        k = np.arange(1, Nz + 2)

        z_faces = np.exp(k / h)

        # Normalize
        z_faces -= z_faces[0]
        z_faces *= max_depth / z_faces[-1]
        z_faces[0] = 0.0

        # Calculate center depths (average between adjacent face depths)
        z_centers = (z_faces[:-1] + z_faces[1:]) / 2

        # Round both z_faces and z_centers to two decimal places
        z_faces = np.round(z_faces, 2)
        z_centers = np.round(z_centers, 2)

        return z_centers, z_faces

    def copy_with_ds(self, ds: xr.Dataset) -> "Grid":
        """
        Return a copy of this Grid with the given Dataset.

        Grid metadata is preserved; only the backing xarray Dataset
        is replaced. The original Grid is not modified.
        """
        new = copy.copy(self)  # shallow copy of metadata
        new.ds = ds
        return new


def _check_vertical_options(vtransform, vstretching):
    if vtransform not in [1, 2] or vstretching not in [1, 2, 3, 4, 5]:
        raise ValueError("vtransform must be 1 or 2, and vstretching 1 to 5.")


def _rotate(coords, rot):
    """Rotate grid counterclockwise relative to surface of Earth by rot degrees."""
    (coords["lon"], coords["lat"]) = _rot_sphere(coords["lon"], coords["lat"], rot)
    (coords["lonu"], coords["latu"]) = _rot_sphere(coords["lonu"], coords["latu"], rot)
    (coords["lonv"], coords["latv"]) = _rot_sphere(coords["lonv"], coords["latv"], rot)
    (coords["lonq"], coords["latq"]) = _rot_sphere(coords["lonq"], coords["latq"], rot)

    return coords


def _translate(coords, tra_lat, tra_lon):
    """Translate grid so that the centre lies at the position (tra_lat, tra_lon)."""
    (lon, lat) = _tra_sphere(coords["lon"], coords["lat"], tra_lat)
    (lonu, latu) = _tra_sphere(coords["lonu"], coords["latu"], tra_lat)
    (lonv, latv) = _tra_sphere(coords["lonv"], coords["latv"], tra_lat)
    (lonq, latq) = _tra_sphere(coords["lonq"], coords["latq"], tra_lat)

    lon = lon + tra_lon * np.pi / 180
    lonu = lonu + tra_lon * np.pi / 180
    lonv = lonv + tra_lon * np.pi / 180
    lonq = lonq + tra_lon * np.pi / 180

    lon[lon < -np.pi] = lon[lon < -np.pi] + 2 * np.pi
    lonu[lonu < -np.pi] = lonu[lonu < -np.pi] + 2 * np.pi
    lonv[lonv < -np.pi] = lonv[lonv < -np.pi] + 2 * np.pi
    lonq[lonq < -np.pi] = lonq[lonq < -np.pi] + 2 * np.pi

    coords = {
        "lon": lon,
        "lat": lat,
        "lonu": lonu,
        "latu": latu,
        "lonv": lonv,
        "latv": latv,
        "lonq": lonq,
        "latq": latq,
    }

    return coords


def _rot_sphere(lon, lat, rot):
    """Rotate longitude and latitude coordinates on a sphere.

    Parameters
    ----------
    lon : ndarray
        2D array of longitudes in radians.
    lat : ndarray
        2D array of latitudes in radians.
    rot : float
        Rotation angle in degrees.

    Returns
    -------
    tuple
        Rotated longitude and latitude arrays (lon, lat) in radians.
    """
    # Convert rotation angle from degrees to radians
    rot = rot * np.pi / 180

    # Convert spherical coordinates to Cartesian coordinates (x, y, z)
    x1 = np.sin(lon) * np.cos(lat)
    y1 = np.cos(lon) * np.cos(lat)
    z1 = np.sin(lat)

    # Calculate the radial distance in the x-z plane
    rp1 = np.sqrt(x1**2 + z1**2)

    # Compute azimuthal angle
    ap1 = np.arctan2(np.abs(z1), np.abs(x1))
    ap1[x1 < 0] = np.pi - ap1[x1 < 0]
    ap1[z1 < 0] = -ap1[z1 < 0]

    # Apply rotation to the azimuthal angle
    ap2 = ap1 + rot
    x2 = rp1 * np.cos(ap2)
    y2 = y1
    z2 = rp1 * np.sin(ap2)

    # Recompute longitude and latitude
    lon_rot = np.arctan2(np.abs(x2), np.abs(y2))
    lon_rot[y2 < 0] = np.pi - lon_rot[y2 < 0]
    lon_rot[x2 < 0] = -lon_rot[x2 < 0]

    pr2 = np.sqrt(x2**2 + y2**2)
    lat_rot = np.arctan2(np.abs(z2), pr2)
    lat_rot[z2 < 0] = -lat_rot[z2 < 0]

    return lon_rot, lat_rot


def _tra_sphere(lon, lat, tra):
    """Translate longitude and latitude coordinates on a sphere in the latitude
    direction.

    Parameters
    ----------
    lon : ndarray
        2D array of longitudes in radians.
    lat : ndarray
        2D array of latitudes in radians.
    tra : float
        Translation angle in degrees.

    Returns
    -------
    tuple
        Translated longitude and latitude arrays (lon, lat) in radians.
    """
    # Convert translation angle from degrees to radians
    tra = tra * np.pi / 180

    # Convert spherical coordinates to Cartesian coordinates (x, y, z)
    x1 = np.sin(lon) * np.cos(lat)
    y1 = np.cos(lon) * np.cos(lat)
    z1 = np.sin(lat)

    # Radial distance in the y-z plane
    rp1 = np.sqrt(y1**2 + z1**2)

    # Compute azimuthal angle in the y-z plane
    ap1 = np.arctan2(np.abs(z1), np.abs(y1))
    ap1[y1 < 0] = np.pi - ap1[y1 < 0]
    ap1[z1 < 0] = -ap1[z1 < 0]

    # Apply translation in the azimuthal angle
    ap2 = ap1 + tra
    y2 = rp1 * np.cos(ap2)
    z2 = rp1 * np.sin(ap2)

    # Convert back to spherical coordinates
    lon_rot = np.arctan2(np.abs(x1), np.abs(y2))
    lon_rot[y2 < 0] = np.pi - lon_rot[y2 < 0]
    lon_rot[x1 < 0] = -lon_rot[x1 < 0]

    pr2 = np.sqrt(x1**2 + y2**2)
    lat_rot = np.arctan2(np.abs(z2), pr2)
    lat_rot[z2 < 0] = -lat_rot[z2 < 0]

    return lon_rot, lat_rot


def _compute_coordinate_metrics(coords):
    """Compute the reciprocal of grid spacing (`pn` and `pm`) in the latitude and
    longitude directions.

    Parameters
    ----------
    coords : dict
        A dictionary containing coordinate arrays 'lonu', 'latu', 'lonv', and 'latv' for the u- and v-velocity points.

    Returns
    -------
    pn : ndarray
        The metric for the latitude direction (1/dy).

    pm : ndarray
        The metric for the longitude direction (1/dx).

    Notes
    -----
    Boundary values of `pn` and `pm` are copied from adjacent interior values.
    """
    # pm = 1/dx
    pmu = gc_dist(
        coords["lonu"][:, :-1],
        coords["latu"][:, :-1],
        coords["lonu"][:, 1:],
        coords["latu"][:, 1:],
        input_in_degrees=False,
    )
    pm = np.zeros_like(coords["lon"])
    pm[:, 1:-1] = pmu
    # Handle boundary conditions
    pm[:, 0] = pm[:, 1]
    pm[:, -1] = pm[:, -2]
    pm = 1 / pm

    # pn = 1/dy
    pnv = gc_dist(
        coords["lonv"][:-1, :],
        coords["latv"][:-1, :],
        coords["lonv"][1:, :],
        coords["latv"][1:, :],
        input_in_degrees=False,
    )
    pn = np.zeros_like(coords["lon"])
    pn[1:-1, :] = pnv
    # Handle boundary conditions
    pn[0, :] = pn[1, :]
    pn[-1, :] = pn[-2, :]
    pn = 1 / pn

    return pn, pm


def _xi_direction(lat_low, lon_low, lat_high, lon_high):
    """Direction of the positive xi axis between neighboring points.

    For each target point, ``*_low`` holds its neighbor on the low-xi side and
    ``*_high`` its neighbor on the high-xi side. All inputs are in radians.

    Parameters
    ----------
    lat_low, lon_low : ndarray
        Latitudes and longitudes of the points on the low-xi side.
    lat_high, lon_high : ndarray
        Latitudes and longitudes of the points on the high-xi side.

    Returns
    -------
    ndarray
        Angle (in radians, in [-π, π]) of the positive xi direction,
        counterclockwise from east.
    """
    dellat = lat_high - lat_low
    # Normalize longitude differences to the range [-π, π]
    dellon = (lon_high - lon_low + np.pi) % (2 * np.pi) - np.pi
    dellon *= np.cos(0.5 * (lat_high + lat_low))

    # arctan2 already returns the full-quadrant angle; no sign correction is needed.
    return np.arctan2(dellat, dellon)


def _warn_if_angle_reversed(ds: xr.Dataset, filename: str | Path) -> None:
    """Warn if a grid file's stored angle points against the grid's own xi axis.

    The xi direction is computed from ``lon_rho`` and ``lat_rho`` at interior
    rho-points and compared with ``angle``. roms-tools 2.1.0 through 5.4.0
    stored an angle off by π wherever the xi axis points westward, which
    reverses winds and currents in forcing made from the grid. The warning tells
    users to regenerate the grid only when the file carries a
    ``roms_tools_version`` attribute; grids from other tools are told to correct
    the stored angle instead.

    Parameters
    ----------
    ds : xr.Dataset
        The grid dataset as read from the file, with ``lon_rho`` and ``lat_rho``
        in degrees and ``angle`` in radians.
    filename : str or Path
        The file the dataset came from, named in the warning.
    """
    if not all(var in ds for var in ["angle", "lon_rho", "lat_rho"]):
        return

    lon = np.deg2rad(ds["lon_rho"].values)
    lat = np.deg2rad(ds["lat_rho"].values)
    xi_direction = _xi_direction(lat[:, :-2], lon[:, :-2], lat[:, 2:], lon[:, 2:])
    reversed_cells = np.cos(ds["angle"].values[:, 1:-1] - xi_direction) < 0

    if not reversed_cells.any():
        return

    message = (
        f"The grid angle stored in {filename} points against the grid's own xi "
        f"axis in {reversed_cells.sum()} of {reversed_cells.size} interior "
        "rho-points. Forcing made with it has winds and currents reversed in those "
        "cells, and ROMSOutput rotates velocities with it."
    )
    version = ds.attrs.get("roms_tools_version")
    if version is not None:
        message += (
            f" The file was written by roms-tools {version}; roms-tools 2.1.0 "
            "through 5.4.0 stored this wrong angle wherever a grid's xi axis points "
            "westward. Regenerate the grid from its parameters (Grid(nx=..., ...) or "
            "Grid.from_yaml), then regenerate its forcing."
        )
    else:
        message += " Correct the angle in the grid file before making forcing from it."
    logging.warning(message)


def _compute_angle(coords):
    """Compute angles of the local grid's positive x-axis relative to east.

    The angle at each interior rho-point is the direction from the u-point on
    its low-xi side to the u-point on its high-xi side.

    Parameters
    ----------
    coords : dict
        A dictionary containing 'latu' (latitudes) and 'lonu' (longitudes) arrays,
        in radians.

    Returns
    -------
    ang : ndarray
        An array of angles (in radians, in [-π, π]) of the local grid's positive
        x-axis relative to east for each grid point.
    """
    ang_s = _xi_direction(
        coords["latu"][:, :-1],
        coords["lonu"][:, :-1],
        coords["latu"][:, 1:],
        coords["lonu"][:, 1:],
    )
    # arctan2 already returns [-π, π]; this wrap also keeps the stored angles of
    # grids that never point westward bit-identical, so keep it.
    ang_s = np.mod(ang_s + np.pi, 2 * np.pi) - np.pi

    # Create output array and set angles
    ang = np.zeros_like(coords["lon"])
    ang[:, 1:-1] = ang_s
    ang[:, 0] = ang[:, 1]  # Set first column to the second column
    ang[:, -1] = ang[:, -2]  # Set last column to the second-to-last column

    return ang


def _f2c(f):
    """Coarsen input xarray DataArray f in both x- and y-direction.

    Parameters
    ----------
    f : xarray.DataArray
        Input DataArray with dimensions (nxp, nyp).

    Returns
    -------
    fc : xarray.DataArray
        Output DataArray with modified dimensions and values.
    """
    fc = _f2c_xdir(f)
    fc = fc.transpose()
    fc = _f2c_xdir(fc)
    fc = fc.transpose()
    fc = fc.rename({"eta_rho": "eta_coarse", "xi_rho": "xi_coarse"})

    return fc


def _f2c_xdir(f):
    """Coarsen input xarray DataArray f in x-direction.

    Parameters
    ----------
    f : xarray.DataArray
        Input DataArray with dimensions (nxp, nyp).

    Returns
    -------
    fc : xarray.DataArray
        Output DataArray with modified dimensions and values.
    """
    nxp, nyp = f.shape
    nxcp = (nxp - 2) // 2 + 2

    fc = xr.DataArray(np.zeros((nxcp, nyp)), dims=f.dims)

    # Calculate the interior values
    fc[1:-1, :] = 0.5 * (f[1:-2:2, :] + f[2:-1:2, :])

    # Calculate the first row
    fc[0, :] = f[0, :] + 0.5 * (f[0, :] - f[1, :])

    # Calculate the last row
    fc[-1, :] = f[-1, :] + 0.5 * (f[-1, :] - f[-2, :])

    return fc


def _circular_neighbor_mean(
    lon: xr.DataArray, dim_in: str, dim_out: str
) -> xr.DataArray:
    """Average each longitude with its previous neighbor along the shorter arc.

    Matches ``interpolate_from_rho_to_u`` / ``interpolate_from_rho_to_v``
    (``0.5 * (lon + previous)``), except that a previous neighbor more than 180
    degrees away is first shifted by a multiple of 360 degrees. Pairs closer than
    180 degrees are unchanged, so their averages are bit-for-bit the same as the
    plain neighbor average.
    """
    lon = lon.drop_vars([c for c in ("lat_rho", "lon_rho") if c in lon.coords])
    prev = lon.shift({dim_in: 1})
    prev = prev + 360.0 * np.round((lon - prev) / 360.0)
    mid = 0.5 * (lon + prev)
    mid = mid.isel({dim_in: slice(1, None)}).swap_dims({dim_in: dim_out})
    return mid.drop_vars([c for c in (dim_in, "eta_rho", "xi_rho") if c in mid.coords])


def _wrap_outside_window(lon: xr.DataArray, lon_low: float) -> xr.DataArray:
    """Shift values outside ``[lon_low, lon_low + 360)`` by multiples of 360 degrees.

    Values inside the window are returned unchanged.
    """
    outside = (lon < lon_low) | (lon >= lon_low + 360.0)
    return xr.where(outside, lon_low + np.mod(lon - lon_low, 360.0), lon)


def _add_lat_lon_at_velocity_points(ds, straddle):
    """Adds latitude and longitude coordinates at velocity points (u and v points) to
    the dataset. This function computes approximate latitude and longitude values at u
    and v velocity points based on the rho points (cell centers). If the grid straddles
    the Greenwich meridian, it adjusts the longitudes to avoid jumps from 360 to 0
    degrees. The computed coordinates are added to the dataset as new variables with
    appropriate metadata.

    Parameters
    ----------
    ds : xarray.Dataset
        The input dataset containing rho point coordinates ("lat_rho", "lon_rho").
    straddle : bool
        Indicates whether the grid straddles the Greenwich meridian. If True, longitudes are adjusted
        to avoid discontinuities.
    Returns
    -------
    ds : xarray.Dataset
        The dataset with added coordinates for u and v points ("lat_u", "lon_u", "lat_v", "lon_v").
    Notes
    -----
    This function only computes approximate latitude and longitude values. It should only be used if
    more accurate values are not available from grid generation.
    """
    if straddle:
        # avoid jump from 360 to 0 in interpolation
        lon_rho = xr.where(ds["lon_rho"] > 180, ds["lon_rho"] - 360, ds["lon_rho"])
    else:
        lon_rho = ds["lon_rho"]
    lat_rho = ds["lat_rho"]

    lat_u = interpolate_from_rho_to_u(lat_rho)
    lon_u = _circular_neighbor_mean(lon_rho, "xi_rho", "xi_u")
    lat_v = interpolate_from_rho_to_v(lat_rho)
    lon_v = _circular_neighbor_mean(lon_rho, "eta_rho", "eta_v")

    if straddle:
        # convert back to range [0, 360]
        lon_u = _wrap_outside_window(lon_u, 0.0)
        lon_v = _wrap_outside_window(lon_v, 0.0)
    else:
        # keep midpoints in the longitude window of the rho points
        lon_low = float(ds["lon_rho"].min())
        lon_u = _wrap_outside_window(lon_u, lon_low)
        lon_v = _wrap_outside_window(lon_v, lon_low)

    lat_u.attrs = {"long_name": "latitude of u-points", "units": "degrees North"}
    lon_u.attrs = {"long_name": "longitude of u-points", "units": "degrees East"}
    lat_v.attrs = {"long_name": "latitude of v-points", "units": "degrees North"}
    lon_v.attrs = {"long_name": "longitude of v-points", "units": "degrees East"}

    ds = ds.assign_coords(
        {
            "lat_u": lat_u,
            "lon_u": lon_u,
            "lat_v": lat_v,
            "lon_v": lon_v,
        }
    )

    return ds


def add_classic_grid_variables(ds: xr.Dataset) -> xr.Dataset:
    """Return a copy of the grid dataset with the classic ROMS grid variables.

    These variables of the classic ROMS grid layout (``xl``, ``el``, ``dndx``,
    ``dmde``, ``mask_psi``, ``lon_psi``, ``lat_psi``) are read by myroms;
    ROMS-Tools itself never reads them. They are always recomputed from ``pm``,
    ``pn``, ``mask_rho``, ``lon_rho`` and ``lat_rho``, overwriting existing ones.
    """
    pm, pn = ds["pm"].values, ds["pn"].values
    dx, dy = 1.0 / pm, 1.0 / pn

    dndx = np.zeros_like(pn)
    dmde = np.zeros_like(pm)
    dndx[:, 1:-1] = 0.5 * (dy[:, 2:] - dy[:, :-2])
    dmde[1:-1, :] = 0.5 * (dx[2:, :] - dx[:-2, :])

    def at_psi(field: np.ndarray) -> np.ndarray:
        return 0.25 * (
            field[:-1, :-1] + field[1:, :-1] + field[:-1, 1:] + field[1:, 1:]
        )

    mask = ds["mask_rho"].values
    lon = ds["lon_rho"].values
    # avoid the jump at 0 or 180 degrees in the average
    lon_psi = at_psi(np.unwrap(np.unwrap(lon, period=360), period=360, axis=0)) % 360
    if (lon < 0).any():
        lon_psi = np.where(lon_psi > 180, lon_psi - 360, lon_psi)

    psi_dims = ("eta_psi", "xi_psi")
    rho_dims = ("eta_rho", "xi_rho")
    ds = ds.assign(
        xl=dx[dx.shape[0] // 2, 1:-1].sum(),
        el=dy[1:-1, dy.shape[1] // 2].sum(),
        dndx=(rho_dims, dndx),
        dmde=(rho_dims, dmde),
        mask_psi=(
            psi_dims,
            (mask[:-1, :-1] * mask[1:, :-1] * mask[:-1, 1:] * mask[1:, 1:]).astype(
                mask.dtype
            ),
        ),
        lon_psi=(psi_dims, lon_psi),
        lat_psi=(psi_dims, at_psi(ds["lat_rho"].values)),
    )
    lon_units = ds["lon_rho"].attrs.get("units", "")
    lat_units = ds["lat_rho"].attrs.get("units", "")
    attrs = {
        "xl": {"long_name": "domain length in the XI-direction", "units": "meter"},
        "el": {"long_name": "domain length in the ETA-direction", "units": "meter"},
        "dndx": {
            "long_name": "xi-derivative of inverse metric factor pn",
            "units": "meter",
        },
        "dmde": {
            "long_name": "eta-derivative of inverse metric factor pm",
            "units": "meter",
        },
        "mask_psi": {
            "long_name": "mask on psi-points",
            "flag_values": "0, 1",
            "flag_meanings": "land water",
        },
        "lon_psi": {"long_name": "longitude of psi-points", "units": lon_units},
        "lat_psi": {"long_name": "latitude of psi-points", "units": lat_units},
    }
    for name, var_attrs in attrs.items():
        ds[name].attrs = var_attrs
    return ds
