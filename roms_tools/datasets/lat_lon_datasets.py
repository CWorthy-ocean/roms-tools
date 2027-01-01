from __future__ import annotations

import importlib.util
import logging
import typing
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar, Literal, cast

if typing.TYPE_CHECKING:
    from roms_tools.setup.grid import Grid

import dask
import fsspec
import numpy as np
import pandas as pd
import xarray as xr

from roms_tools.constants import R_EARTH
from roms_tools.datasets.download import (
    WOA23_BGC_VARIABLES,
    download_correction_data,
    download_sal_data,
    download_topo,
)
from roms_tools.datasets.utils import (
    check_dataset,
    convert_to_float64,
    select_relevant_fields,
    select_relevant_times,
    specific_humidity_from_dewpoint,
    validate_start_end_time,
)
from roms_tools.fill import (
    BelowBottomFill,
    LateralFill,
    nearest_neighbor_fill,
    one_dim_fill,
)
from roms_tools.processing_methods import (
    BOTTOM_FILL_BLEND_M,
    METHOD_META,
    PrefillMethod,
)
from roms_tools.regrid import (
    _xesmf_extrap_kwargs,
    per_variable_mask_name,
    source_mask_name,
)
from roms_tools.setup.utils import (
    Timed,
    assign_dates_to_climatology,
    climatology_mid_month_days,
    compute_in_situ_density,
    compute_potential_density,
    get_target_coords,
)
from roms_tools.utils import (
    dataset_using_dask,
    get_dask_chunks,
    get_pkg_error_msg,
    has_gcsfs,
    interpolate_cyclic_time,
    load_data,
    unchunk_dask,
)

TConcatEndTypes = Literal["lower", "upper", "both"]
REPO_ROOT = Path(__file__).resolve().parents[2]
GLORYS_GLOBAL_GRID_PATH = (
    REPO_ROOT / "roms_tools" / "data" / "grids" / "GLORYS_global_grid.nc"
)
DEFAULT_NR_BUFFER_POINTS = (
    20  # Default number of buffer points for subdomain selection.
)
# Balances performance and accuracy:
# - Too many points → more expensive computations
# - Too few points → potential boundary artifacts when lateral refill is performed
# See discussion: https://github.com/CWorthy-ocean/roms-tools/issues/153
# This default will be applied consistently across all datasets requiring lateral fill.

# Default streaming path to the ARCO ERA5 archive on Google Cloud. Shared by
# any forcing class that can source Tair from ERA5 (e.g. SurfaceForcing,
# RiverForcing) via `resolve_era5_source`.
DEFAULT_ERA5_ARCO_PATH = (
    "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
)

# Default lateral chunk size for Dask-backed LatLonDataset subclasses (latitude/longitude).
_DEFAULT_LAT_LON_LATERAL_CHUNK = 50


@dataclass(kw_only=True)
class LatLonDataset:
    """Represents forcing data on original grid.

    Parameters
    ----------
    filename : Union[str, Path, List[Union[str, Path]]]
        The path to the data file(s). Can be a single string (with or without wildcards), a single Path object,
        or a list of strings or Path objects containing multiple files.
    start_time : Optional[datetime], optional
        Start time for selecting relevant data. If not provided, no time-based filtering is applied.
    end_time : Optional[datetime], optional
        End time for selecting relevant data. If not provided, the dataset selects the time entry
        closest to `start_time` within the range `[start_time, start_time + 24 hours)`.
        If `start_time` is also not provided, no time-based filtering is applied.
    dim_names: Dict[str, str], optional
        Dictionary specifying the names of dimensions in the dataset.
    var_names: Dict[str, str]
        Dictionary of variable names that are required in the dataset.
    opt_var_names: Dict[str, str], optional
        Dictionary of variable names that are optional in the dataset.
        Defaults to an empty dictionary.
    climatology : bool
        Indicates whether the dataset is climatological. Defaults to False.
    has_encoded_times : bool
        Indicates whether the dataset has a time variable with units that are decodable. Defaults to True.
    needs_lateral_fill: bool, optional
        Indicates whether land values require lateral filling. If `True`, ocean values will be extended into land areas
        to replace NaNs or non-ocean values (such as atmospheric values in ERA5 data). If `False`, it is assumed that
        land values are already correctly assigned, and lateral filling will be skipped. Defaults to `True`.
    use_dask: bool, optional
        Indicates whether to use dask for chunking. If True, data is loaded with dask; if False, data is loaded eagerly. Defaults to False.
    chunks : dict[str, int], optional
        Dictionary specifying chunk sizes for dask dimensions, e.g., ``{"latitude": 100, "longitude": 100}``.
        If provided, these chunks override the default chunking scheme when ``use_dask=True``.
        Defaults to None (default chunking is used).
    initial_slice_bounds : dict, optional
        Optional horizontal subset to apply when loading with dask. Only Geographic bounds are supported:
         ``{"latitude": (min_lat, max_lat), "longitude": (min_lon, max_lon)}`` in degrees. The
         bounds are applied to the dataset before reading the underlying datasets to reduce memory usage.
    read_zarr: bool, optional
        If True, use the zarr engine to read the dataset, and don't use mfdataset.
        Defaults to False.
    allow_flex_time: bool, optional
        Controls how strictly the dataset selects a time entry when `end_time` is not provided (relevant for initial conditions):

        - If False (default): requires an exact match to `start_time`. Raises a ValueError if no match exists.
        - If True: allows a +24h search window after `start_time` and selects the closest available
          time entry within that window. Raises a ValueError if none are found.

        Only used when `end_time` is None. Has no effect otherwise.
    start_time_pad : bool, optional
        If True (default), time selection includes one record before `start_time` so that
        ROMS can interpolate forcing at the exact simulation start boundary. If False, the
        lower selection bound is `start_time` itself. Has no effect when `end_time` is None
        or `climatology` is True.
    end_time_pad : bool, optional
        If True (default), time selection includes one record after `end_time` so that
        ROMS can interpolate forcing at the exact simulation end boundary. If False, the
        upper selection bound is `end_time` itself. Has no effect when `end_time` is None
        or `climatology` is True.
    apply_post_processing: bool
        Indicates whether to post-process the dataset for futher use. Defaults to True.


    Attributes
    ----------
    is_global : bool
        Indicates whether the dataset covers the entire globe.
    ds : xr.Dataset
        The xarray Dataset containing the forcing data on its original grid.

    Examples
    --------
    >>> dataset = Dataset(
    ...     filename="data.nc",
    ...     start_time=datetime(2022, 1, 1),
    ...     end_time=datetime(2022, 12, 31),
    ... )
    """

    filename: str | Path | list[str | Path]
    start_time: datetime | None = None
    end_time: datetime | None = None
    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "longitude",
            "latitude": "latitude",
            "time": "time",
        }
    )
    var_names: dict[str, str]
    opt_var_names: dict[str, str] = field(default_factory=dict)
    climatology: bool = False
    has_encoded_times: bool = True
    needs_lateral_fill: bool = True
    use_dask: bool = False
    chunks: dict[str, int] | None = None
    initial_slice_bounds: dict[str, tuple[int | float, int | float]] | None = None
    read_zarr: bool = False
    storage_options: dict[str, object] | None = None
    allow_flex_time: bool = False
    start_time_pad: bool = True
    end_time_pad: bool = True
    apply_post_processing: bool = True
    ds_loader_fn: Callable[[], xr.Dataset] | None = None
    _default_lateral_dask_chunk: ClassVar[int | None] = None

    rad_time_offset: ClassVar[timedelta | None] = None
    """Offset from the radiation time stamp to the middle of its averaging period.

    ``None`` for a source without time-averaged radiation; ``SurfaceForcing``
    builds a ``rad_time`` coordinate only when this is set.
    """

    nan_outside_footprint: ClassVar[bool] = False
    """Whether regridded fields are NaN outside the source footprint by design.

    ``False`` for lat/lon sources: they are filled and extrapolated, and
    ``SurfaceForcing`` treats any NaN at an ocean point as an error.
    """

    is_global: bool = field(init=False, repr=False)
    ds: xr.Dataset = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Perform post-initialization processing.

        1. Loads the dataset from the specified filename.
        2. Applies time filtering based on start_time and end_time (if provided).
        3. Selects relevant fields as specified by `var_names`.
        4. Ensures latitude, longitude, and depth values are in ascending order.
        5. Checks if the dataset covers the entire globe and adjusts if necessary.
        """
        validate_start_end_time(self.start_time, self.end_time)
        if self.chunks is None:
            lateral = type(self)._default_lateral_dask_chunk
            if lateral is not None:
                self.chunks = get_dask_chunks(self.dim_names, lateral_chunk=lateral)

        ds = self.load_data()
        ds = self.clean_up(ds)
        check_dataset(ds, self.dim_names, self.var_names, self.opt_var_names)

        ds = self.select_relevant_fields(ds)

        # Select relevant times
        if "time" in self.dim_names and self.start_time is not None:
            ds = self.add_time_info(ds)
            ds = self.select_relevant_times(ds)

            if self.dim_names["time"] != "time":
                ds = ds.rename({self.dim_names["time"]: "time"})

        # Make sure that latitude is ascending
        ds = self.ensure_dimension_is_ascending(ds, dim="latitude")
        # Make sure there are no 360 degree jumps in longitude
        ds = self.ensure_dimension_is_ascending(ds, dim="longitude")

        if "depth" in self.dim_names:
            # Make sure that depth is ascending
            ds = self.ensure_dimension_is_ascending(ds, dim="depth")

        self.infer_horizontal_resolution(ds)

        # Check whether the data covers the entire globe
        self.is_global = self.check_if_global(ds)
        self.ds = ds

        if self.apply_post_processing:
            self.post_process()

    def load_data(self) -> xr.Dataset:
        """Load dataset from the specified file.

        Returns
        -------
        ds : xr.Dataset
            The loaded xarray Dataset containing the forcing data.

        Raises
        ------
        FileNotFoundError
            If the specified file does not exist.
        ValueError
            If a list of files is provided but self.dim_names["time"] is not available or use_dask=False.
        """
        ds = load_data(
            filename=self.filename,
            dim_names=self.dim_names,
            use_dask=self.use_dask,
            decode_times=self.has_encoded_times,
            read_zarr=self.read_zarr,
            ds_loader_fn=self.ds_loader_fn,
            chunks=self.chunks,
            initial_slice_bounds=self.initial_slice_bounds,
            storage_options=self.storage_options,
        )

        return ds

    def clean_up(self, ds: xr.Dataset) -> xr.Dataset:
        """Dummy method to be overridden by child classes to clean up the dataset.

        This method is intended as a placeholder and should be implemented in subclasses
        to provide specific functionality.

        Parameters
        ----------
        ds : xr.Dataset
            The xarray Dataset to be cleaned up.

        Returns
        -------
        xr.Dataset
            The cleaned-up xarray Dataset (as implemented by child classes).
        """
        return ds  # Default behavior (no-op, subclasses should override)

    def select_relevant_fields(self, ds: xr.Dataset) -> xr.Dataset:
        """
        Return a subset of the dataset containing only the required and optional
        variables defined for this object.

        Variables retained are those listed in ``self.var_names`` and
        ``self.opt_var_names``. Any other data variables are removed, except for
        the special variable ``"mask"``, which is always preserved if present.

        Parameters
        ----------
        ds : xr.Dataset
            The input dataset from which relevant variables will be selected.

        Returns
        -------
        xr.Dataset
            A new dataset containing only the required variables specified in
            ``self.var_names`` and the optional variables specified in
            ``self.opt_var_names``, along with ``"mask"`` if present.
        """
        return select_relevant_fields(
            ds, [*self.var_names.values(), *self.opt_var_names.values()]
        )

    def add_time_info(self, ds: xr.Dataset) -> xr.Dataset:
        """Dummy method to be overridden by child classes to add time information to the
        dataset.

        This method is intended as a placeholder and should be implemented in subclasses
        to provide specific functionality for adding time-related information to the dataset.

        Parameters
        ----------
        ds : xr.Dataset
            The xarray Dataset to which time information will be added.

        Returns
        -------
        xr.Dataset
            The xarray Dataset with time information added (as implemented by child classes).
        """
        return ds

    def select_relevant_times(self, ds: xr.Dataset) -> xr.Dataset:
        """Select a subset of the dataset based on the specified time range.

        This method filters the dataset to include all records between `start_time` and `end_time`.
        Additionally, it ensures that one record at or before `start_time` and one record at or
        after `end_time` are included, even if they fall outside the strict time range.

        If no `end_time` is specified, the method will select the time range of
        [start_time, start_time + 24 hours) and return the closest time entry to `start_time` within that range.

        Parameters
        ----------
        ds : xr.Dataset
            The input dataset to be filtered. Must contain a time dimension.

        Returns
        -------
        xr.Dataset
            A dataset filtered to the specified time range, including the closest entries
            at or before `start_time` and at or after `end_time` if applicable.

        Raises
        ------
        ValueError
            If no matching times are found between `start_time` and `start_time + 24 hours`.

        Warns
        -----
        UserWarning
            If the dataset contains exactly 12 time steps but the climatology flag is not set.
            This may indicate that the dataset represents climatology data.

        UserWarning
            If no records at or before `start_time` or no records at or after `end_time` are found.

        UserWarning
            If the dataset does not contain any time dimension or the time dimension is incorrectly named.

        Notes
        -----
        - If the `climatology` flag is set and `end_time` is not provided, the method will
          interpolate initial conditions from climatology data.
        - If the dataset uses `cftime` datetime objects, these will be converted to standard
          `np.datetime64` objects before filtering.
        """
        time_dim = self.dim_names["time"]

        # Ensure start_time is not None for type safety
        if self.start_time is None:
            raise ValueError("select_relevant_times called but start_time is None.")

        ds = select_relevant_times(
            ds=ds,
            time_dim=time_dim,
            time_coord=time_dim,
            start_time=self.start_time,
            end_time=self.end_time,
            climatology=self.climatology,
            allow_flex_time=self.allow_flex_time,
            start_time_pad=self.start_time_pad,
            end_time_pad=self.end_time_pad,
        )

        return ds

    def ensure_dimension_is_ascending(
        self, ds: xr.Dataset, dim="latitude"
    ) -> xr.Dataset:
        """Ensure that the specified dimension in the dataset is in ascending order.

        This function checks the order of values along the specified dimension. If they
        are in descending order, it reverses the dimension to make it ascending. For
        the "longitude" dimension, if it has a discontinuity (e.g., [0, 180][-180, 0]),
        the function adjusts values to eliminate the 360-degree jump, transforming
        the range into a continuous [0, 360) span.

        Parameters
        ----------
        ds : xr.Dataset
            The input `xarray.Dataset` whose dimension is to be checked and, if necessary, reordered.
        dim : str, optional
            The name of the dimension to check for ascending order.
            Defaults to "latitude". The dimension is expected to be one of the keys in `self.dim_names`.

        Returns
        -------
        xr.Dataset
            A new `xarray.Dataset` with the specified dimension in ascending order.
            - If the dimension was already in ascending order, the original dataset is returned unchanged.
            - If the dimension was in descending order, the dataset is returned with the dimension reversed.
            - If the dimension is "longitude" with a discontinuity (e.g., [0, 180][-180, 0]), the values are adjusted to eliminate the 360-degree jump.
        """
        # Check if the dimension is in descending order and reverse if needed
        diff = np.diff(ds[self.dim_names[dim]])
        if np.all(diff < 0):
            ds = ds.isel(**{self.dim_names[dim]: slice(None, None, -1)})

        # Check for a discontinuity in longitude and adjust values if present
        elif np.any(diff < 0) and dim == "longitude":
            ds[self.dim_names[dim]] = xr.where(
                ds[self.dim_names[dim]] < 0,
                ds[self.dim_names[dim]] + 360,
                ds[self.dim_names[dim]],
            )

        return ds

    def infer_horizontal_resolution(self, ds: xr.Dataset) -> None:
        """Estimate and set the average horizontal resolution of a dataset based on
        latitude and longitude spacing.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset containing latitude and longitude dimensions.

        Sets
        ----
        resolution : float
            The average horizontal resolution, derived from the mean spacing
            between points in latitude and longitude.
        """
        lat_dim = self.dim_names["latitude"]
        lon_dim = self.dim_names["longitude"]

        # Calculate mean difference along latitude and longitude
        lat_resolution = ds[lat_dim].diff(dim=lat_dim).mean(dim=lat_dim)
        lon_resolution = ds[lon_dim].diff(dim=lon_dim).mean(dim=lon_dim)

        # Compute the average horizontal resolution
        resolution = np.mean([lat_resolution, lon_resolution])

        # Set the computed resolution as an attribute
        self.resolution = resolution

    def compute_minimal_grid_spacing(self, ds: xr.Dataset) -> float:
        """Compute the minimal grid spacing in a dataset based on latitude and longitude
        spacing, considering Earth's radius.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset containing latitude and longitude dimensions.

        Returns
        -------
        minimal_spacing : float
            The smallest horizontal grid spacing derived from the latitude
            and longitude differences, in meters.
        """
        lat_dim = self.dim_names["latitude"]
        lon_dim = self.dim_names["longitude"]

        # Get latitude and longitude values from the dataset
        latitudes = ds[lat_dim].values
        longitudes = ds[lon_dim].values

        # Compute differences along latitude and longitude
        lat_diff = np.abs(np.diff(latitudes)).min()  # Minimal latitude spacing
        lon_diff = np.abs(np.diff(longitudes)).min()  # Minimal longitude spacing

        # Latitude spacing is constant at all longitudes
        min_lat_spacing = (2 * np.pi * R_EARTH * lat_diff) / 360

        # Longitude spacing varies with latitude
        min_lon_spacing = (
            2 * np.pi * R_EARTH * lon_diff * np.cos(np.radians(latitudes.min()))
        ) / 360

        # The minimal spacing is the smaller of the two
        minimal_spacing = min(min_lat_spacing, min_lon_spacing)

        return minimal_spacing

    def check_if_global(self, ds) -> bool:
        """Checks if the dataset covers the entire globe in the longitude dimension.

        This function calculates the mean difference between consecutive longitude values.
        It then checks if the difference between the first and last longitude values (plus 360 degrees)
        is close to this mean difference, within a specified tolerance. If it is, the dataset is considered
        to cover the entire globe in the longitude dimension.

        Returns
        -------
        bool
            True if the dataset covers the entire globe in the longitude dimension, False otherwise.
        """
        dlon_mean = (
            ds[self.dim_names["longitude"]].diff(dim=self.dim_names["longitude"]).mean()
        )
        dlon = (
            ds[self.dim_names["longitude"]][0] - ds[self.dim_names["longitude"]][-1]
        ) % 360.0
        is_global = np.isclose(dlon, dlon_mean, rtol=0.0, atol=1e-3).item()

        return is_global

    def concatenate_longitudes(
        self,
        ds: xr.Dataset,
        end: TConcatEndTypes = "upper",
        verbose: bool = False,
    ) -> xr.Dataset:
        """Concatenates fields in dataset twice along the longitude dimension.

        Parameters
        ----------
        ds: xr.Dataset
            The dataset to be concatenated. The longitude dimension must be present in this dataset.
        end : str, optional
            Specifies which end to shift the longitudes.
            Options are:
                - "lower": shifts longitudes by -360 degrees and concatenates to the lower end.
                - "upper": shifts longitudes by +360 degrees and concatenates to the upper end.
                - "both": shifts longitudes by -360 degrees and 360 degrees and concatenates to both ends.
            Default is "upper".
        verbose : bool, optional
            If True, print message if dataset is concatenated along longitude dimension.
            Defaults to False.

        Returns
        -------
        ds_concatenated : xr.Dataset
            The concatenated dataset.
        """
        with Timed(
            "=== Concatenating the data along the longitude dimension ===",
            verbose=verbose,
        ):
            ds_concatenated = _concatenate_longitudes(ds, self.dim_names, end)

        return ds_concatenated

    def post_process(self):
        """Placeholder method to be overridden by subclasses for dataset post-
        processing.

        Returns
        -------
        None
            This method does not return any value. Subclasses are expected to modify the dataset in-place.
        """
        pass

    def convert_to_float64(self) -> None:
        """Convert all data variables in the dataset to float64.

        This method updates the dataset by converting all of its data variables to the
        `float64` data type, ensuring consistency for numerical operations that require
        high precision. The dataset is modified in place.

        Parameters
        ----------
        None

        Returns
        -------
        None
            This method modifies the dataset in place and does not return anything.
        """
        ds = convert_to_float64(self.ds)
        self.ds = ds

        return None

    def choose_subdomain(
        self,
        target_coords: dict[str, Any],
        buffer_points: int = DEFAULT_NR_BUFFER_POINTS,
        return_copy: bool = False,
        return_coords_only: bool = False,
        verbose: bool = False,
        unchunk_lateral_dims: bool = False,
    ) -> xr.Dataset | LatLonDataset | None:
        """Selects a subdomain from the xarray Dataset based on specified target
        coordinates, extending the selection by a defined buffer. Adjusts longitude
        ranges as necessary to accommodate the dataset's expected range and handles
        potential discontinuities.

        Parameters
        ----------
        target_coords : dict
            A dictionary containing the target latitude and longitude coordinates, typically
            with keys "lat", "lon", and "straddle".
        buffer_points : int
            The number of grid points to extend beyond the specified latitude and longitude
            ranges when selecting the subdomain. Defaults to 20.
        return_subdomain : bool, optional
            If True, returns the subset of the original dataset representing the chosen
            subdomain. If False, assigns the subset to `self.ds`. Defaults to False.
        return_coords_only : bool, optional
            If True, returns a new xarray.Dataset containing only the latitude and longitude
            of the subdomain. Defaults to False.
        verbose : bool, optional
            If True, print message if dataset is concatenated along longitude dimension.
            Defaults to False.
        unchunk_lateral_dims : bool
            Optionally set the dask chunking of the dataset to tell dask that full (non-time)
            dimensions are required for subsequent operations. Defaults to False.

        Returns
        -------
        xr.Dataset or None
            Returns the subset of the original dataset as an xarray Dataset if
            `return_subdomain` is True, including an extended area covering additional
            grid points beyond the specified ranges. Returns None if `return_subdomain`
            is False, as the subset is assigned to `self.ds`.

        Raises
        ------
        ValueError
            If the selected latitude or longitude range does not intersect with the dataset.
        """
        if return_coords_only and self.is_global:
            # Fast path: build a minimal 2-variable dataset (just lat/lon coordinate
            # arrays) so that _concatenate_longitudes only operates on small 1D arrays
            # rather than the full multi-dimensional data — the caller only needs
            # the coordinate values, not any data variables.
            lat_name = self.dim_names["latitude"]
            lon_name = self.dim_names["longitude"]
            coords_only_ds = xr.Dataset(
                {
                    lat_name: self.ds[lat_name],
                    lon_name: self.ds[lon_name],
                }
            )
            subdomain = choose_subdomain(
                ds=coords_only_ds,
                dim_names=self.dim_names,
                resolution=self.resolution,
                is_global=self.is_global,
                target_coords=target_coords,
                buffer_points=buffer_points,
                use_dask=False,
                unchunk_lateral_dims=False,
            )
            return subdomain[[lat_name, lon_name]]

        subdomain = choose_subdomain(
            ds=self.ds,
            dim_names=self.dim_names,
            resolution=self.resolution,
            is_global=self.is_global,
            target_coords=target_coords,
            buffer_points=buffer_points,
            use_dask=self.use_dask,
            unchunk_lateral_dims=unchunk_lateral_dims,
        )

        if return_coords_only:
            # Non-global case: dataset doesn't need longitude wrapping, so the
            # standard subdomain selection is already efficient.
            coords_ds = subdomain[
                [self.dim_names["latitude"], self.dim_names["longitude"]]
            ]
            return coords_ds

        if return_copy:
            return type(self).from_ds(self, subdomain)
        else:
            self.ds = subdomain
            return None

    def apply_prefill(
        self,
        method: str,
        prefill_kwargs: dict | None = None,
        prefill_was_user_set: bool = False,
    ):
        """Fill masked (land/void) cells in the source by the chosen method.

        Thin dispatcher over the concrete fills so callers select a strategy by
        name. After a prefill the source is NaN-free, so a subsequent regrid can
        use plain bilinear (no destination extrapolation needed).

        Parameters
        ----------
        method : str
            One of:

            - ``"2d_lateral_fill"`` -- iterative AMG Poisson fill
              (:meth:`apply_lateral_fill`); no xESMF required.
            - ``"nearest_neighbor"`` -- cheap distance-transform fill
              (:meth:`apply_nearest_neighbor_fill`); no xESMF required.
            - ``"inverse_dist"`` / ``"nearest_s2d"`` / ``"creep_fill"`` -- xESMF
              source-on-source fill (:meth:`apply_xesmf_source_fill`).
        prefill_kwargs : dict, optional
            Method-specific kwargs. For the xESMF methods these are forwarded to
            :meth:`apply_xesmf_source_fill` (e.g. ``num_src_pnts`` /
            ``dist_exponent`` for ``"inverse_dist"``, ``num_levels`` for
            ``"creep_fill"``). Ignored by the AMG and nearest-neighbor methods.
        prefill_was_user_set : bool, optional
            Whether the caller's ``prefill`` was set explicitly by the user (vs a
            class default). Only used to decide whether to emit the
            "source already NaN-free; prefill is a no-op" info-log when this
            dataset does not need a lateral fill.

        Notes
        -----
        All underlying fills early-return when ``self.needs_lateral_fill`` is
        ``False`` (the source is already NaN-free, e.g. the unified BGC dataset).
        In that case an explicit user ``prefill`` is a no-op; this is surfaced as
        an info-log rather than silently ignored.
        """
        prefill_kwargs = prefill_kwargs or {}

        if not self.needs_lateral_fill:
            if prefill_was_user_set:
                logging.info(
                    "Source data is already NaN-free (needs_lateral_fill=False); "
                    "prefill=%r is a no-op.",
                    method,
                )
            return

        # The two non-xESMF fills dispatch to dedicated methods; everything else in
        # the registry that requires xESMF (inverse_dist / nearest_s2d / creep_fill)
        # goes through the single source-on-source xESMF fill.
        match method:
            case PrefillMethod.lateral_fill_2d:
                self.apply_lateral_fill()
            case PrefillMethod.nearest_neighbor:
                self.apply_nearest_neighbor_fill()
            case _ if (
                spec := METHOD_META.get(method)
            ) is not None and spec.requires_xesmf:
                self.apply_xesmf_source_fill(method=str(method), **prefill_kwargs)
            case _:
                raise ValueError(f"Unknown prefill method: {method!r}")

    def _iter_fillable_vars(self):
        """Yield ``(var_name, mask_name)`` for each non-mask data variable.

        Centralizes the mask-selection rule shared by every fill method, which is
        :func:`roms_tools.regrid.source_mask_name`: a variable's own mask when the
        source carries one (see :func:`roms_tools.regrid.per_variable_mask_name`),
        else ``"mask_vel"`` for a velocity component when both ``u`` and ``v`` are
        known source variables, else ``"mask"``. Iterating over ``self.ds.data_vars``
        (not ``self.var_names``) ensures each dataset variable is filled exactly
        once even when several ``var_names`` entries alias the same variable.
        """
        has_vel = "u" in self.var_names and "v" in self.var_names
        vel_vars = {self.var_names["u"], self.var_names["v"]} if has_vel else set()
        for var_name in self.ds.data_vars:
            if var_name.startswith("mask"):
                continue
            yield (
                var_name,
                source_mask_name(self.ds, var_name, is_vector=var_name in vel_vars),
            )

    def _fill_masked_vars(self, fill_one):
        """Apply ``fill_one(da, mask_name)`` to every fillable variable.

        ``fill_one`` receives the variable's DataArray and the name of the mask to
        fill against (chosen by :meth:`_iter_fillable_vars`) and returns the filled
        DataArray. No-op when the source is already NaN-free (``needs_lateral_fill``
        is False).
        """
        if not self.needs_lateral_fill:
            return
        for var_name, mask_name in self._iter_fillable_vars():
            self.ds[var_name] = fill_one(self.ds[var_name], mask_name)

    def apply_lateral_fill(self):
        """Fill masked values in `self.ds` with the iterative `LateralFill` (AMG).

        A separate mask (`mask_vel` for velocity variables, or a per-variable mask)
        is used when present; see :meth:`_iter_fillable_vars`. Assumes a
        ('latitude', 'longitude') dimension ordering.
        """
        dims = (self.dim_names["latitude"], self.dim_names["longitude"])
        fillers: dict[str, LateralFill] = {}

        def fill_one(da, mask_name):
            if mask_name not in fillers:
                fillers[mask_name] = LateralFill(self.ds[mask_name], dims)
            return fillers[mask_name].apply(da)

        self._fill_masked_vars(fill_one)

    def apply_nearest_neighbor_fill(self):
        """Fill masked values in `self.ds` using nearest-neighbor lookup.

        A cheap alternative to :meth:`apply_lateral_fill` (the iterative Poisson
        solver): each masked cell takes the value of the nearest valid (ocean) cell
        via :func:`roms_tools.fill.nearest_neighbor_fill`, with the same per-variable
        mask selection (:meth:`_iter_fillable_vars`).
        """
        dims = (self.dim_names["latitude"], self.dim_names["longitude"])
        self._fill_masked_vars(
            lambda da, mask_name: nearest_neighbor_fill(da, self.ds[mask_name], dims)
        )

    def apply_xesmf_source_fill(
        self,
        method: str = "inverse_dist",
        num_levels: int = 100,
        num_src_pnts: int | None = None,
        dist_exponent: float | None = None,
    ):
        """Fill masked values by regridding the source onto its own grid (xESMF).

        Unlike destination-side extrapolation during the boundary regrid, this
        fills the 2D *source* field itself, where the valid ocean cells act as
        seeds spread across the whole grid. Each variable uses the same mask as in
        the other fills (see :meth:`_iter_fillable_vars`). The ``apply_xesmf_`` prefix
        distinguishes this from the non-xESMF :meth:`apply_lateral_fill` (AMG) and
        :meth:`apply_nearest_neighbor_fill` (scipy) fills.

        Parameters
        ----------
        method : str
            xESMF extrapolation method used for the fill (default
            ``"inverse_dist"``):

            - ``"inverse_dist"`` -- inverse-distance-weighted average of the
              nearest source points; tuned by ``num_src_pnts`` / ``dist_exponent``.
            - ``"nearest_s2d"`` -- single nearest source point.
            - ``"creep_fill"`` -- truncated Laplace-style diffusion; smooth but
              only reaches ``num_levels`` cells from ocean. **Not available in
              current released xESMF** (requires a newer/unreleased xESMF + ESMF);
              exposed through ``BoundaryForcing``'s ``prefill`` argument for use
              once a supporting xESMF is installed.
        num_levels : int
            Number of creep iterations (``creep_fill`` only).
        num_src_pnts : int, optional
            Number of nearest source points to average (``inverse_dist`` only;
            xESMF default is 8).
        dist_exponent : float, optional
            Inverse-distance weighting exponent (``inverse_dist`` only; xESMF
            default is 2.0).
        """
        if not self.needs_lateral_fill:
            return
        import warnings

        import xesmf as xe

        lat = self.dim_names["latitude"]
        lon = self.dim_names["longitude"]
        lat_vals = self.ds[lat].values
        lon_vals = self.ds[lon].values

        def _build(mask_da):
            ds_in = xr.Dataset(
                {
                    "mask": (
                        ("lat", "lon"),
                        mask_da.transpose(lat, lon).values.astype("int32"),
                    )
                },
                coords={"lat": lat_vals, "lon": lon_vals},
            )
            ds_out = xr.Dataset(coords={"lat": lat_vals, "lon": lon_vals})
            kwargs = dict(method="bilinear", unmapped_to_nan=True, extrap_method=method)
            kwargs.update(
                _xesmf_extrap_kwargs(
                    method,
                    {
                        "num_levels": num_levels,
                        "num_src_pnts": num_src_pnts,
                        "dist_exponent": dist_exponent,
                    },
                )
            )
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module="xesmf")
                return xe.Regridder(ds_in, ds_out, **kwargs)

        def _fill(da, rg):
            renamed = da.rename({lat: "lat", lon: "lon"})
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=UserWarning, module="xesmf")
                out = rg(renamed, keep_attrs=True)
            return out.rename({"lat": lat, "lon": lon})

        regridders: dict[str, xe.Regridder] = {}

        def fill_one(da, mask_name):
            if mask_name not in regridders:
                regridders[mask_name] = _build(self.ds[mask_name])
            return _fill(da, regridders[mask_name])

        self._fill_masked_vars(fill_one)

    def extrapolate_deepest_to_bottom(self, blend_m: float = BOTTOM_FILL_BLEND_M):
        """Fill the NaNs below each column's bottom along the depth dimension.

        Velocities (``var_names["u"]``/``["v"]``) propagate the column's deepest value
        downward. Every other variable with a depth dimension takes, below a column's
        bottom, the value of the nearest column that has water at that depth, blended
        in from the column's own deepest value over ``blend_m`` metres (see
        :class:`~roms_tools.fill.BelowBottomFill`). The wet mask of a variable is its
        NaN pattern at the first time record, and variables with the same mask share
        one fill.

        Parameters
        ----------
        blend_m : float, optional
            Depth (m) below a column's bottom over which a cell goes from the column's
            own deepest value to the nearest same-depth column's value; ``0`` takes the
            nearest column's value immediately and ``inf`` copies the deepest value
            down for every variable (a plain forward fill, with no wet mask or donor
            map). Defaults to ``BOTTOM_FILL_BLEND_M``.
        """
        if "depth" not in self.dim_names:
            return
        depth_dim = self.dim_names["depth"]
        horizontal = (self.dim_names["latitude"], self.dim_names["longitude"])
        velocities = {self.var_names[v] for v in ("u", "v") if v in self.var_names}
        fillers: dict[bytes, BelowBottomFill] = {}
        if not np.isinf(blend_m):
            # The fill works on whole (depth, lat, lon) blocks; a copy-down needs none.
            self.ds = unchunk_dask(self.ds, self.dim_names, time_chunking=False)

        names = [
            name
            for name in self.ds.data_vars
            if not name.startswith("mask") and depth_dim in self.ds[name].dims
        ]
        blended = []
        for name in names:
            if name in velocities or np.isinf(blend_m):
                self.ds[name] = one_dim_fill(
                    self.ds[name], depth_dim, direction="forward"
                )
            else:
                blended.append(name)

        # Only the first record of each 3D wet mask is computed, all in one compute so
        # that a source read lazily (e.g. streamed) is traversed once, not per variable.
        wet_masks = []
        for name in blended:
            da = self.ds[name]
            first = {d: 0 for d in da.dims if d not in (depth_dim, *horizontal)}
            wet_masks.append(da.isel(first).transpose(depth_dim, *horizontal).notnull())
        for name, wet in zip(blended, dask.compute(*wet_masks), strict=True):
            wet = wet.values
            key = wet.tobytes()
            if key not in fillers:
                fillers[key] = BelowBottomFill(
                    wet,
                    self.ds[depth_dim].values,
                    self.ds[horizontal[0]].values,
                    self.ds[horizontal[1]].values,
                    dims=(depth_dim, *horizontal),
                    blend_m=blend_m,
                )
            self.ds[name] = fillers[key].apply(self.ds[name])

    def rotate_velocities_to_east_and_north(self) -> None:
        """
        Rotate velocity components to east/north directions.

        For lat-lon datasets, velocity components are already defined in
        earth-relative east/north coordinates. Therefore, no rotation is
        required and this method is a no-op.
        This method is provided for API compatibility with ROMSDataset,
        where an explicit rotation using the grid angle is necessary.
        """
        return None

    @classmethod
    def from_ds(cls, original_dataset: LatLonDataset, ds: xr.Dataset) -> LatLonDataset:
        """Substitute the internal dataset of a LatLonDataset object with a new xarray
        Dataset.

        This method creates a new Dataset instance, bypassing the usual `__init__`
        and `__post_init__` processes. It allows for the direct assignment of the
        provided xarray Dataset (`ds`) to the new instance's `ds` attribute. All
        other attributes from the original dataset instance are copied to the new one.

        Parameters
        ----------
        original_dataset : LatLonDataset
            The original LatLonDataset instance from which attributes will be copied.
        ds : xarray.Dataset
            The new xarray Dataset to assign to the `ds` attribute of the new instance.

        Returns
        -------
        LatLonDataset
            A new Dataset instance with the `ds` attribute set to the provided dataset
            and other attributes copied from the original instance.
        """
        # Create a new LatLonDataset instance without calling __init__ or __post_init__
        dataset = cls.__new__(cls)

        # Directly set the provided dataset as the 'ds' attribute
        dataset.ds = ds

        # Copy all other attributes from the original data instance
        for attr in vars(original_dataset):
            if attr != "ds":
                object.__setattr__(dataset, attr, getattr(original_dataset, attr))

        return dataset


@dataclass(kw_only=True)
class TPXODataset(LatLonDataset):
    """Represents tidal data on the original grid from the TPXO dataset.

    Parameters
    ----------
    filename : str
        The path to the TPXO dataset file.
    grid_filename : str
        The path to the TPXO grid file.
    location : str
        "h", "u", "v"
    var_names : Dict[str, str]
        Dictionary of variable names required in the dataset.
    dim_names : Dict[str, str], optional
        Dictionary specifying the names of dimensions in the dataset. Defaults to:
        {"longitude": "ny", "latitude": "nx", "ntides": "nc"}.
    tolerate_coord_mismatch : bool, optional
        If True, allows mismatched latitude/longitude coordinates between the TPXO dataset and the TPXO grid
        by selecting the nearest grid-aligned coordinates. Default is False.

    Attributes
    ----------
    ds : xr.Dataset
        The xarray Dataset containing the TPXO tidal model data, loaded from the specified file.
    """

    _default_lateral_dask_chunk: ClassVar[int] = _DEFAULT_LAT_LON_LATERAL_CHUNK

    filename: str
    grid_filename: str
    location: str
    var_names: dict[str, str]
    dim_names: dict[str, str] = field(
        default_factory=lambda: {"longitude": "nx", "latitude": "ny", "ntides": "nc"}
    )
    tolerate_coord_mismatch: bool = False
    ds: xr.Dataset = field(init=False, repr=False)

    def clean_up(self, ds: xr.Dataset) -> xr.Dataset:
        """Standardize the dataset's dimensions and coordinates for further processing.

            This method performs the following operations:
            - Assigns 'longitude' and 'latitude' coordinates from existing dataset variables.
            - Adds a `mask` variable indicating valid data points based on grid conditions.
            - Renames dimensions:
              - 'nx' → 'longitude'
              - 'ny' → 'latitude'
              - Tidal dimension → 'ntides'
            - Updates `dim_names` to reflect the new dimension names.
            - If coordinates do not match and `self.tolerate_coord_mismatch=True`, the dataset is reindexed
        to the grid's coordinates using nearest-neighbor selection. Otherwise, a ValueError is raised.

            Parameters
            ----------
            ds : xr.Dataset
                The dataset to be standardized.

            Returns
            -------
            xr.Dataset
                The cleaned dataset with updated coordinates and dimensions.

            Raises
            ------
            ValueError
                If longitude or latitude values do not match the grid.
        """
        ds_grid = load_data(self.grid_filename, self.dim_names, self.use_dask)

        # Define mask and coordinate names based on location
        if self.location == "h":
            mask_name = "mz"
            lon_name = "lon_z"
            lat_name = "lat_z"
        elif self.location == "u":
            mask_name = "mu"
            lon_name = "lon_u"
            lat_name = "lat_u"
        elif self.location == "v":
            mask_name = "mv"
            lon_name = "lon_v"
            lat_name = "lat_v"

        # Assign and rename coordinates
        ds_grid = ds_grid.assign_coords(
            {
                "nx": ds_grid[lon_name].isel(
                    ny=0
                ),  # lon is constant along ny, i.e., is only a function of nx
                "ny": ds_grid[lat_name].isel(
                    nx=0
                ),  # lat is constant along nx, i.e., is only a function of ny
            }
        )
        ds_grid = ds_grid.rename({"nx": "longitude", "ny": "latitude"})

        # Drop all dimensions except 'longitude' and 'latitude'
        dims_to_keep = {"longitude", "latitude"}
        dims_to_drop: set[str] = set(ds_grid.dims) - dims_to_keep
        if dims_to_drop:
            ds_grid = ds_grid.isel({dim: 0 for dim in dims_to_drop})

        # Ensure correct dimension order
        ds_grid = ds_grid.transpose("latitude", "longitude")

        ds = ds.rename({"con": "nc"})
        ds = ds.assign_coords(
            {
                "nc": ("nc", [c.strip() for c in ds["nc"].values]),  # Strip padding
                "nx": ds[lon_name].isel(
                    ny=0
                ),  # lon is constant along ny, i.e., is only a function of nx
                "ny": ds[lat_name].isel(
                    nx=0
                ),  # lat is constant along nx, i.e., is only a function of ny
            }
        )
        ds = ds.rename(
            {"nx": "longitude", "ny": "latitude", self.dim_names["ntides"]: "ntides"}
        )

        ds = ds.transpose("latitude", "longitude", "ntides")

        self.dim_names = {
            "latitude": "latitude",
            "longitude": "longitude",
            "ntides": "ntides",
        }

        if self.tolerate_coord_mismatch:
            # Reindex dataset to match grid lat/lon using nearest-neighbor method
            ds = ds.sel(
                {
                    "latitude": ds_grid["latitude"],
                    "longitude": ds_grid["longitude"],
                },
                method="nearest",
            )

        # Validate matching lat/lon shapes and values
        for coord in [lon_name, lat_name]:
            if ds[coord].shape != ds_grid[coord].shape:
                raise ValueError(
                    f"Mismatch in {coord} array sizes. Dataset: {ds[coord].shape}, Grid: {ds_grid[coord].shape}"
                )
            if not np.allclose(ds[coord].values, ds_grid[coord].values):
                raise ValueError(
                    f"{coord.capitalize()} values from dataset do not match grid. Dataset: {ds[coord].values}, Grid: {ds_grid[coord].values}"
                )

        # Add mask
        mask = ds_grid[mask_name].isnull()
        # Create a fresh xarray.DataArray for the mask using only the dimension names.
        # This avoids issues that can arise from small coordinate mismatches when assigning directly.
        ds["mask"] = xr.DataArray(
            ds_grid[mask_name].isnull().values, dims=list(mask.dims)
        )

        return ds

    def select_constituents(self, ntides: int, omega: dict[str, float]):
        """Selects the first `ntides` tidal constituents based on the provided omega
        values.

        This method filters the dataset to retain only the tidal constituents that match
        the first `ntides` from the provided `omega` dictionary. It ensures that the dataset
        contains the expected constituents before proceeding with the selection. If the dataset
        does not contain the required constituents, an error is raised.

        Parameters
        ----------
        ntides : int
            The number of tidal constituents to retain from the omega values. The method selects
            the first `ntides` constituents based on the provided omega dictionary and maps their
            corresponding values to the dataset.

        omega : dict
            A dictionary where keys are tidal constituent names and values are their associated omega
            values. The first `ntides` keys from this dictionary will be used to filter the tidal
            constituents in the dataset.

        Raises
        ------
        ValueError
            If the dataset does not contain all required tidal constituents from the first `ntides`
            selected from the `omega` dictionary, a `ValueError` is raised, indicating the mismatch
            between the expected and present constituents in the dataset.
        """
        # Expected constituents based on the first 'ntides' from the omega dictionary
        expected_constituents = list(omega.keys())[:ntides]

        # Extract the current tidal constituents from the dataset
        dataset_constituents = [
            c.decode("utf-8").strip() for c in self.ds["ntides"].values
        ]

        # Check if the dataset contains the expected constituents
        if not all(c in dataset_constituents for c in expected_constituents):
            raise ValueError(
                f"The dataset contains tidal constituents {dataset_constituents} that do not match the first {ntides} required constituents "
                f"from the TPXO dataset: {expected_constituents}. "
                "Ensure the dataset includes the required constituents or reduce the 'ntides' parameter."
            )

        # Select only the expected constituents from the dataset
        filtered_constituents = [
            c for c in dataset_constituents if c in expected_constituents
        ]

        # Encode the filtered constituents back to byte strings before selecting in xarray
        filtered_constituents_bytes = [c.encode("utf-8") for c in filtered_constituents]

        # Update the dataset with the filtered constituents
        self.ds = self.ds.sel(ntides=filtered_constituents_bytes)


@dataclass(kw_only=True)
class GLORYSDataset(LatLonDataset):
    """Represents GLORYS data on original grid."""

    _default_lateral_dask_chunk: ClassVar[int] = _DEFAULT_LAT_LON_LATERAL_CHUNK

    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "temp": "thetao",
            "salt": "so",
            "u": "uo",
            "v": "vo",
            "zeta": "zos",
        }
    )

    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "longitude",
            "latitude": "latitude",
            "depth": "depth",
            "time": "time",
        }
    )

    climatology: bool = False

    def post_process(self):
        """Apply a mask to the dataset based on the 'zeta' variable, with 0 where 'zeta'
        is NaN.

        This method creates a mask based on the
        first time step (time=0) of 'zeta'. The mask has 1 for valid data and 0 where 'zeta' is NaN. This mask is applied
        to all data variables, replacing values with NaN where 'zeta' is NaN at time=0.
        The mask itself is stored in the dataset under the variable 'mask'.

        Returns
        -------
        None
            The dataset is modified in-place by applying the mask to each variable.
        """
        zeta = self.ds[self.var_names["zeta"]]
        u = self.ds[self.var_names["u"]]

        # Select time=0 if time dimension exists, otherwise use data as-is
        if self.dim_names["time"] in zeta.dims:
            zeta_ref = zeta.isel({self.dim_names["time"]: 0})
        else:
            zeta_ref = zeta

        if self.dim_names["time"] in u.dims:
            u_ref = u.isel({self.dim_names["time"]: 0})
        else:
            u_ref = u

        # Also handle depth for velocity
        if self.dim_names["depth"] in u_ref.dims:
            u_ref = u_ref.isel({self.dim_names["depth"]: 0})

        # Create masks
        mask = xr.where(zeta_ref.isnull(), 0, 1)
        mask_vel = xr.where(u_ref.isnull(), 0, 1)

        # Save to dataset
        self.ds["mask"] = mask
        self.ds["mask_vel"] = mask_vel


@dataclass(kw_only=True)
class GLORYSDefaultDataset(GLORYSDataset):
    """A GLORYS dataset that is loaded from the Copernicus Marine Data Store."""

    dataset_name: ClassVar[str] = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
    """The GLORYS dataset-id for requests to the Copernicus Marine Toolkit"""
    _tk_module: ModuleType | None = None
    """The dynamically imported Copernicus Marine module."""

    def __post_init__(self) -> None:
        """Configure attributes to ensure use of the correct upstream data-source."""
        self.read_zarr = True
        self.use_dask = True
        self.filename = self.dataset_name
        self.ds_loader_fn = self._load_from_copernicus

        super().__post_init__()

    def _check_auth(self, package_name: str) -> None:
        """Check the local credential hierarchy for auth credentials.

        Raises
        ------
        RuntimeError
            If auth credentials cannot be found.
        """
        if self._tk_module and not self._tk_module.login(check_credentials_valid=True):
            msg = f"Authenticate with `{package_name} login` to retrieve GLORYS data."
            raise RuntimeError(msg)

    def _load_copernicus(self) -> ModuleType:
        """Dynamically load the optional Copernicus Marine Toolkit dependency.

        Raises
        ------
        RuntimeError
            - If the toolkit module is not available or cannot be imported.
            - If auth credentials cannot be found.
        """
        package_name = "copernicusmarine"
        if self._tk_module:
            self._check_auth(package_name)
            return self._tk_module

        spec = importlib.util.find_spec(package_name)
        if not spec:
            msg = get_pkg_error_msg("cloud-based GLORYS data", package_name, "stream")
            raise RuntimeError(msg)

        try:
            self._tk_module = importlib.import_module(package_name)
        except ImportError as e:
            msg = f"Package `{package_name}` was found but could not be loaded."
            raise RuntimeError(msg) from e

        self._check_auth(package_name)
        return self._tk_module

    def _load_from_copernicus(self) -> xr.Dataset:
        """Load a GLORYS dataset supporting streaming.

        This reads in using zarr on the Copernicus Marine Data Store.
        The impact of chunk_size_limit=-1 is to let the toolkit determine optimal chunking
        based on the dataset and request parameters, which can help improve performance
        when working with large datasets. So, this is dask-backed but does not use the
        parameter _DEFAULT_LAT_LON_LATERAL_CHUNK for chunking, which does not work well
        for streaming.

        Returns
        -------
        xr.Dataset
            The streaming dataset
        """
        copernicusmarine = self._load_copernicus()

        # ds = copernicusmarine.download_functions.download_zarr.open_dataset_from_arco_series(
        #    dataset_url="https://s3.waw3-1.cloudferro.com/mdl-arco-geo-025/arco/GLOBAL_MULTIYEAR_PHY_001_030/cmems_mod_glo_phy_my_0.083deg_P1D-m_202311/geoChunked.zarr",
        #    variables=["thetao", "so", "uo", "vo", "zos"],
        #    geographical_parameters=copernicusmarine.download_functions.subset_parameters.GeographicalParameters(),
        #    temporal_parameters=copernicusmarine.download_functions.subset_parameters.TemporalParameters(
        #        start_datetime=self.start_time, end_datetime=self.end_time
        #    ),
        #    depth_parameters=copernicusmarine.download_functions.subset_parameters.DepthParameters(),
        #    coordinates_selection_method="outside",
        #    optimum_dask_chunking={
        #        "time": 1,
        #        "depth": -1,
        #        "latitude": -1,
        #        "longitude": -1,
        #    },
        # )

        ds = copernicusmarine.open_dataset(
            self.dataset_name,
            start_datetime=self.start_time,
            end_datetime=self.end_time
            if self.end_time is not None
            else self.start_time,
            service="arco-geo-series",
            coordinates_selection_method="outside",
            chunk_size_limit=-1,  # auto-chunks internally
        )

        return ds


# ``time_resolution`` values of `GLORYSRestoringSurfaceDataset`; monthly is the
# default.
_GLORYS_RESTORING_MONTHLY = "monthly"
_GLORYS_RESTORING_DAILY = "daily"
GLORYS_RESTORING_TIME_RESOLUTIONS: tuple[str, ...] = (
    _GLORYS_RESTORING_MONTHLY,
    _GLORYS_RESTORING_DAILY,
)


def _month_midpoints(month_starts: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the midpoint of each calendar month, given the months' first instants."""
    next_starts = month_starts + pd.offsets.MonthBegin(1)
    return month_starts + (next_starts - month_starts) / 2


@dataclass(kw_only=True)
class GLORYSRestoringSurfaceDataset(GLORYSDataset):
    """Surface salinity from daily GLORYS files, as a time-varying restoring target.

    Only the ``so`` variable is read, and only its top level (GLORYS' first level,
    0.494 m) is kept. ``path`` is required: nothing is downloaded or streamed.

    Parameters
    ----------
    time_resolution : str, optional
        ``"monthly"`` (default) or ``"daily"``.

        - ``"monthly"``: calendar-month means of the daily records, stamped at
          the midpoint of each month. The records read cover whole months
          where the files allow: with ``start_time_pad=True`` the first month
          is the last month whose midpoint is at or before ``start_time``
          (otherwise the first month whose midpoint is at or after it); with
          ``end_time_pad=True`` the last month is the first month whose midpoint
          is at or after ``end_time`` (otherwise the last month whose midpoint
          is at or before it). A first or last month the files do not cover
          completely (e.g. files staged only for the run window plus a day, or
          the end of the GLORYS record) keeps its days as daily records, so
          the time axis can mix daily and monthly records; ROMS interpolates
          linearly between records at any spacing. The records read must be
          consecutive days with no gaps or repeated dates, and must reach
          ``start_time`` and ``end_time`` when they are padded. Only the time
          coordinate is inspected for these checks, never the data.
        - ``"daily"``: the daily records are used as they are, selected like
          any other time-varying source.

    Raises
    ------
    ValueError
        If ``time_resolution`` is not valid, if ``climatology`` is True (a GLORYS
        climatology is not supported), or, in monthly mode, if the records read
        are empty, have a gap or a repeated date, or do not reach the padded
        ``start_time`` or ``end_time``.
    """

    var_names: dict[str, str] = field(default_factory=lambda: {"sss": "so"})
    opt_var_names: dict[str, str] = field(default_factory=dict)

    time_resolution: str = _GLORYS_RESTORING_MONTHLY

    #: Lateral dask chunk when the caller gives none. Only the top level is kept,
    #: so chunks are one level deep: the parent's all-depth 50x50 chunks read all
    #: 50 levels of a global day in ~3,500 tasks to keep one, which made a
    #: 2-month CCS build many times slower. 512 still lets the subdomain
    #: selection skip tiles outside the domain.
    _restoring_lateral_dask_chunk: ClassVar[int] = 512

    def __post_init__(self) -> None:
        """Validate the options and set surface-only chunks before loading."""
        if self.time_resolution not in GLORYS_RESTORING_TIME_RESOLUTIONS:
            raise ValueError(
                f"`time_resolution` must be one of "
                f"{list(GLORYS_RESTORING_TIME_RESOLUTIONS)}, "
                f"but got '{self.time_resolution}'."
            )
        if self.climatology:
            raise ValueError(
                "GLORYS restoring provides a time-varying target; "
                "a GLORYS climatology is not supported."
            )
        if self.chunks is None:
            self.chunks = get_dask_chunks(
                self.dim_names, lateral_chunk=self._restoring_lateral_dask_chunk
            )
            self.chunks[self.dim_names["depth"]] = 1
        super().__post_init__()

    @property
    def _is_monthly(self) -> bool:
        return self.time_resolution == _GLORYS_RESTORING_MONTHLY

    def select_relevant_times(self, ds: xr.Dataset) -> xr.Dataset:
        """Select the daily records of the months the restoring window needs.

        In daily mode this is the parent's selection. In monthly mode the window
        is widened to whole calendar months (see the class docstring), and the
        records found are checked for gaps and for reaching the run window.

        Parameters
        ----------
        ds : xr.Dataset
            The input dataset, with a daily time dimension.

        Returns
        -------
        xr.Dataset
            The selected daily records.

        Raises
        ------
        ValueError
            In monthly mode, if ``end_time`` is missing, the selection is empty
            or has a gap or repeated date, or it does not reach the padded window.
        """
        if not self._is_monthly:
            return super().select_relevant_times(ds)
        if self.start_time is None or self.end_time is None:
            raise ValueError(
                "Monthly GLORYS restoring requires both `start_time` and `end_time`."
            )

        first, last = self._month_window(self.start_time, self.end_time)
        if first > last:
            raise ValueError(
                "No month midpoint lies between `start_time` and `end_time`, so "
                "an unpadded monthly window is empty. Pad the window "
                '(`start_time_pad`/`end_time_pad`) or use `time_resolution="daily"`.'
            )
        # The utility's upper bound is inclusive; stop just short of the next month.
        upper = last + pd.offsets.MonthBegin(1) - pd.Timedelta(microseconds=1)
        time_dim = self.dim_names["time"]
        ds = select_relevant_times(
            ds=ds,
            time_dim=time_dim,
            time_coord=time_dim,
            start_time=first.to_pydatetime(),
            end_time=upper.to_pydatetime(),
            start_time_pad=False,
            end_time_pad=False,
        )
        self._check_consecutive_days(ds[time_dim].values)
        return ds

    def _month_window(
        self, start_time: datetime, end_time: datetime
    ) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Return the first instants of the first and last month the window needs."""
        start = pd.Timestamp(start_time)
        end = pd.Timestamp(end_time)
        month = pd.offsets.MonthBegin(1)

        first = start.normalize().replace(day=1)
        mid_first = _month_midpoints(pd.DatetimeIndex([first]))[0]
        if self.start_time_pad and mid_first > start:
            first = first - month
        elif not self.start_time_pad and mid_first < start:
            first = first + month

        last = end.normalize().replace(day=1)
        mid_last = _month_midpoints(pd.DatetimeIndex([last]))[0]
        if self.end_time_pad and mid_last < end:
            last = last + month
        elif not self.end_time_pad and mid_last > end:
            last = last - month
        return first, last

    @staticmethod
    def _check_consecutive_days(times: np.ndarray) -> pd.DatetimeIndex:
        """Return the records' dates, raising unless they are consecutive days."""
        if len(times) == 0:
            raise ValueError("No GLORYS records were found in the requested window.")
        days = pd.DatetimeIndex(times).normalize()
        steps = np.diff(days.values) // np.timedelta64(1, "D")
        repeated = sorted({f"{d:%Y-%m-%d}" for d in days[1:][steps == 0]})
        if repeated:
            raise ValueError(
                "Monthly GLORYS restoring needs one record per day, but these "
                f"dates appear more than once: {repeated}."
            )
        gaps = [
            f"{a:%Y-%m-%d} to {b:%Y-%m-%d}"
            for a, b, n in zip(days[:-1], days[1:], steps, strict=True)
            if n != 1
        ]
        if gaps:
            raise ValueError(
                "Monthly GLORYS restoring needs consecutive daily records, but "
                f"days are missing between: {'; '.join(gaps)}. Supply the missing "
                'files, or use `time_resolution="daily"`.'
            )
        return days

    def _check_reaches_window(self, times: pd.DatetimeIndex) -> None:
        """Raise unless the records bracket the padded ``start_time``/``end_time``."""
        if self.start_time_pad and self.start_time is not None:
            if times[0] > pd.Timestamp(self.start_time):
                raise ValueError(
                    f"The first GLORYS record ({times[0]:%Y-%m-%d %H:%M}) is after "
                    f"`start_time` ({self.start_time:%Y-%m-%d %H:%M}); supply the "
                    "file for the day before `start_time`."
                )
        if self.end_time_pad and self.end_time is not None:
            if times[-1] < pd.Timestamp(self.end_time):
                raise ValueError(
                    f"The last GLORYS record ({times[-1]:%Y-%m-%d %H:%M}) is before "
                    f"`end_time` ({self.end_time:%Y-%m-%d %H:%M}); supply the "
                    "file for the day after `end_time`."
                )

    def post_process(self) -> None:
        """Reduce to the surface level, average to months if requested, and mask.

        The mask is 1 where the first daily record of salinity is valid and 0
        elsewhere, and stays lazy.
        """
        depth_dim = self.dim_names["depth"]
        self.ds = self.ds.isel({depth_dim: 0}).drop_vars(depth_dim)
        del self.dim_names["depth"]

        time_dim = self.dim_names["time"]
        # Mask from the first daily record: one file, rather than a month of them.
        sss = self.ds[self.var_names["sss"]]
        first = sss.isel({time_dim: 0}) if time_dim in sss.dims else sss
        mask = xr.where(first.isnull(), 0, 1)

        if self._is_monthly:
            if self.start_time is None:
                days = self._check_consecutive_days(self.ds[time_dim].values)
            else:
                days = pd.DatetimeIndex(self.ds[time_dim].values).normalize()
            self.ds = self._monthly_means_with_daily_edges(self.ds, days, time_dim)
            self._check_reaches_window(pd.DatetimeIndex(self.ds[time_dim].values))

        self.ds["mask"] = mask

    def _monthly_means_with_daily_edges(
        self, ds: xr.Dataset, days: pd.DatetimeIndex, time_dim: str
    ) -> xr.Dataset:
        """Average the complete months; keep the days of the others as they are.

        ``days`` are consecutive, so only the first and last month can be
        incomplete. An edge month is also kept daily when its mid-month record
        would not reach a padded ``start_time`` or ``end_time`` (the month the
        window wanted beyond it is missing from the files).
        """
        months = days.to_period("M")
        counts = months.value_counts()
        full = np.array([counts[m] == m.days_in_month for m in months], dtype=bool)
        mids = _month_midpoints(
            pd.DatetimeIndex([months[0].to_timestamp(), months[-1].to_timestamp()])
        )
        if self.start_time_pad and self.start_time is not None:
            if mids[0] > pd.Timestamp(self.start_time):
                full &= months != months[0]
        if self.end_time_pad and self.end_time is not None:
            if mids[1] < pd.Timestamp(self.end_time):
                full &= months != months[-1]
        pieces = []
        if full.any():
            means = (
                ds.isel({time_dim: np.flatnonzero(full)})
                .resample({time_dim: "1MS"})
                .mean(keep_attrs=True)
            )
            month_starts = pd.DatetimeIndex(means[time_dim].values)
            pieces.append(
                means.assign_coords(
                    {time_dim: _month_midpoints(month_starts).astype("datetime64[ns]")}
                )
            )
        if not full.all():
            pieces.append(ds.isel({time_dim: np.flatnonzero(~full)}))
        if len(pieces) == 1:
            return pieces[0]
        return xr.concat(pieces, dim=time_dim).sortby(time_dim)


def _umol_kg_to_mmol_m3_factor(
    ds: xr.Dataset,
    temp_var: str | None,
    salt_var: str | None,
    depth_dim: str,
    lat_dim: str,
    lon_dim: str,
    source_label: str,
) -> xr.DataArray | float:
    """Return the factor that converts a BGC tracer from umol/kg to mmol/m3.

    Shared by the WOA and GLODAP BGC datasets, which must convert units by the same
    rule. The factor is the in-situ density (kg/m3) divided by 1000, computed lazily
    from the temperature and salinity in ``ds``. Where T or S is NaN but the tracer is
    not, the density is replaced by its mean over the horizontal dimensions at that
    depth level, so the tracer is not lost; the mean is taken over the whole loaded
    source (before any subset to the model domain), and a level with no temperature or
    salinity anywhere uses 1025 kg/m3. If T/S are absent from ``ds``, a uniform
    density of 1025 kg/m3 is used and a warning is logged.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset holding the temperature and salinity variables.
    temp_var, salt_var : str or None
        Names of the temperature and salinity variables in ``ds``.
    depth_dim, lat_dim, lon_dim : str
        Names of the depth, latitude and longitude dimensions (and coordinates).
    source_label : str
        Name of the source dataset, used in the warning (e.g. ``"WOA"``).

    Returns
    -------
    xarray.DataArray or float
        The density divided by 1000, to multiply each tracer by.
    """
    if temp_var in ds.data_vars and salt_var in ds.data_vars:
        density = compute_in_situ_density(
            ds[temp_var], ds[salt_var], ds[depth_dim], ds[lat_dim]
        )
        density = density.fillna(density.mean(dim=(lat_dim, lon_dim))).fillna(1025.0)
    else:
        logging.warning(
            "%s temperature/salinity unavailable; using a uniform 1025 kg m-3 "
            "for the umol/kg -> mmol/m3 conversion.",
            source_label,
        )
        density = 1025.0
    return density / 1000.0


def _surface_ocean_mask(
    ds: xr.Dataset, depth_dim: str, time_dim: str | None = None
) -> xr.DataArray | None:
    """Return the land/ocean mask of the depth-filled WOA or GLODAP ``ds``.

    A cell is ocean (1) only where every variable with a depth dimension, temperature
    and salinity included, is finite at the first depth level (and first time record);
    anywhere else it is land (0). A column where any variable has no data at all is
    therefore land, and is filled laterally for every variable, so that no variable is
    NaN where the mask is 1 (the lateral fill and the density regridding need that).

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset whose variables have already been filled along depth, so that a
        variable with data at any depth is finite at the first level.
    depth_dim : str
        Name of the depth dimension.
    time_dim : str, optional
        Name of the time dimension, if any; only its first record is used.

    Returns
    -------
    xarray.DataArray or None
        The mask, 1 for ocean and 0 for land; ``None`` if no variable has a depth
        dimension.
    """
    wet = None
    for name, da in ds.data_vars.items():
        if name.startswith("mask") or depth_dim not in da.dims:
            continue
        surface = da.isel({depth_dim: 0}, drop=True)
        if time_dim in surface.dims:
            surface = surface.isel({time_dim: 0}, drop=True)
        wet = surface.notnull() if wet is None else wet & surface.notnull()
    return None if wet is None else xr.where(wet, 1, 0)


@dataclass(kw_only=True)
class WOADataset(LatLonDataset):
    """Represents World Ocean Atlas data on original grid.

    Notes
    -----
    No pre-processing is done so land points are nans. The `needs_lateral_fill` attribute is set to `True`.
    Time units provided in WOA datasets are not decoded by xarray, so `decode_times` is set to `False` when reading data.
    """

    # Annotated `int | None` (like `LatLonDataset`) rather than `int` so the
    # `WOABGCDataset` subclass can override it with None; see its own comment.
    _default_lateral_dask_chunk: ClassVar[int | None] = _DEFAULT_LAT_LON_LATERAL_CHUNK

    needs_lateral_fill: bool = True
    has_encoded_times: bool = False

    # overwrite clean_up method from parent class
    def clean_up(self, ds: xr.Dataset) -> xr.Dataset:
        """Ensure the dataset's time dimension is correctly defined and standardized.

        This method verifies that the time dimension exists in the dataset and assigns it appropriately.

        Returns
        -------
        ds : xr.Dataset
            The xarray Dataset with the 12 climatology times.
        """
        ds = ds.rename({"lon": "longitude", "lat": "latitude"})
        ds = ds.assign_coords(
            {
                "latitude": ds["latitude"],
                "longitude": ds["longitude"],
            }
        )

        self.dim_names = {
            "latitude": "latitude",
            "longitude": "longitude",
            "depth": "depth",
        }

        # Handle time dimension
        if "time" not in ds.dims:
            raise ValueError("Expecting WOA data containing dimension of 'time'")

        if len(ds["time"]) != 12:
            raise ValueError(
                "The WOA data must be climatological and contain a 'time' dimension of length 12."
            )

        # Reassign dimension and convert from float64 days to timedelta
        ds = assign_dates_to_climatology(ds, "time")

        self.dim_names["time"] = "time"

        return ds


@dataclass(kw_only=True)
class WOABGCDataset(WOADataset):
    """World Ocean Atlas 2023 nutrients and oxygen as a gridded BGC source.

    Reads a directory of per-variable, per-month WOA23 netCDF files and merges them
    into one twelve-month climatology carrying the four BGC tracers WOA measures
    (``NO3``, ``PO4``, ``SiO3``, ``O2``) plus the temperature and salinity used to
    convert units and to build the density coordinate for ``"density"`` /
    ``"density_mld"`` vertical interpolation.

    WOA has no DIC, alkalinity or iron, so this source cannot satisfy MARBL on its
    own; combine it with GLODAP, ESPER or a constants source via ``bgc_sources``.

    Notes
    -----
    **Resolution.** WOA23 publishes nutrients and oxygen on the 1 degree grid only
    (0.25 degree exists for T/S alone), so everything here is 1 degree.

    **Month pairing.** In the NCEI layout the ``decav``/``all`` token is the
    averaging period *over years*, not the period within a year; the month is the
    two-digit filename suffix. Each variable is read from its files in ``01``-``12``
    order, so index ``k`` is month ``k+1`` for every variable, and monthly tracers are
    paired with the matching monthly T/S. The raw ``time`` values are dropped before
    merging because they differ between variable families (January temperature is
    396.5 "months since 1965-01-01" while January nitrate is 336.5, reflecting the
    different start years); merging on them would yield a 24-step union axis. The
    inherited :meth:`WOADataset.clean_up` then installs the shared mid-month axis.

    **Depth.** Monthly WOA fields are shallow: 800 m (43 levels) for the nutrients
    and 1500 m (57 levels) for oxygen and T/S. Only the annual field is full-depth
    (5500 m, 102 levels). Since the shallow axes are exact leading slices of the
    annual axis, each variable is extended to the full 102-level grid according to
    ``deep_fill``.

    **Noise at depth.** The monthly fields rest on few measurements below a few
    hundred meters, often none or one per box and month, so their profiles zigzag from
    level to level and jump from month to month. The default therefore changes to the
    annual field around ``deep_blend_depth``, well above the deepest monthly level.
    """

    # Follow the files' own chunking rather than the generic lateral 50. This class
    # overrides ``load_data`` and opens the NCEI files itself as
    # ``chunks=self.chunks or {}``, so leaving this None reaches xarray as ``{}`` --
    # "chunk as stored". 50 fits these files badly: they store lat/lon in 90 x 180
    # blocks, which 50 divides evenly into neither, so every dask chunk straddled a
    # stored one -- twenty "specified chunks separate the stored chunks" warnings per
    # open, and redundant decompression behind them.
    #
    # Only safe *because* of that override. On the generic path (``WOADataset``)
    # None would not mean on-disk: ``_load_data_dask`` substitutes
    # ``get_dask_chunks()``, whose lateral default is -1.
    _default_lateral_dask_chunk: ClassVar[int | None] = None

    #: Internal key -> (NCEI directory, decade token, one-letter code, netCDF variable).
    #: The netCDF variable is always ``{code}_an`` (the objectively-analyzed field);
    #: derived from :data:`~roms_tools.datasets.download.WOA23_BGC_VARIABLES` so the
    #: (directory, decade, code) triple has a single source of truth shared with
    #: :func:`~roms_tools.datasets.download.download_woa23_bgc`.
    _woa_files: ClassVar[dict[str, tuple[str, str, str, str]]] = {
        key: (subdir, decade, code, f"{code}_an")
        for key, (subdir, decade, code) in WOA23_BGC_VARIABLES.items()
    }

    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "lon",
            "latitude": "lat",
            "depth": "depth",
            "time": "time",
        }
    )
    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "NO3": "n_an",
            "PO4": "p_an",
            "SiO3": "i_an",
            "O2": "o_an",
        }
    )
    opt_var_names: dict[str, str] = field(
        default_factory=lambda: {
            # Source temperature/salinity, under the stable internal keys the
            # pipeline looks for via ``bgc_source_ts``. Used for the umol/kg ->
            # mmol/m3 conversion and as the source density coordinate; dropped
            # after vertical regridding, never written to ROMS output.
            "temp_bgc": "t_an",
            "salt_bgc": "s_an",
        }
    )
    #: The opt_var_names keys that supply the density-coordinate source.
    bgc_source_ts: ClassVar[tuple[str, str]] = ("temp_bgc", "salt_bgc")

    climatology: bool = True
    needs_lateral_fill: bool = True
    has_encoded_times: bool = False

    #: Over-years averaging token for T/S. The nutrients have only ``"all"``.
    ts_decade: str = "decav"
    #: How to extend the shallow monthly fields to full depth: ``"annual_blend"``
    #: changes to the full-depth annual climatology with a linear taper around
    #: ``deep_blend_depth``; ``"ffill"`` persists the deepest monthly value downward. In
    #: both modes, cells below the seafloor are left to
    #: :meth:`extrapolate_deepest_to_bottom`.
    deep_fill: str = "annual_blend"
    #: Depth, in metres, where ``"annual_blend"`` changes from the monthly to the
    #: annual field; the center of the taper band. It applies to every variable, so that
    #: the tracers and the T/S used for their units and density stay consistent.
    #: ``None`` uses each variable's own deepest monthly level (800 m for the nutrients,
    #: 1500 m for oxygen and T/S), which is also the limit for larger values.
    deep_blend_depth: float | None = 500.0
    #: Half-width, in metres, of the ``"annual_blend"`` taper band. The defaults blend
    #: over 400-600 m.
    deep_blend_halfwidth: float = 100.0

    def __post_init__(self) -> None:
        if self.deep_fill not in ("ffill", "annual_blend"):
            raise ValueError(
                f"`deep_fill` must be 'ffill' or 'annual_blend', got "
                f"{self.deep_fill!r}."
            )
        if self.deep_blend_depth is not None and self.deep_blend_depth <= 0:
            raise ValueError(
                f"`deep_blend_depth` must be positive or None, got "
                f"{self.deep_blend_depth!r}."
            )
        if self.deep_blend_halfwidth <= 0:
            raise ValueError(
                f"`deep_blend_halfwidth` must be positive, got "
                f"{self.deep_blend_halfwidth!r}."
            )
        if not self.filename:
            from roms_tools.datasets.download import download_woa23_bgc

            self.filename = download_woa23_bgc(
                include_annual=self.deep_fill == "annual_blend",
                ts_decade=self.ts_decade,
            )
        super().__post_init__()

    def _decade_for(self, key: str, decade: str) -> str:
        """Return the over-years token to use for ``key``.

        Temperature and salinity honour ``ts_decade``; the nutrients and oxygen are
        published under a single token and ignore it.
        """
        return self.ts_decade if key in self.bgc_source_ts else decade

    def load_data(self) -> xr.Dataset:
        """Open and merge the per-variable, per-month WOA23 files.

        ``self.filename`` is the **directory** holding the files, as with
        :class:`GLODAPv2Dataset`. Only the objectively-analyzed ``*_an`` field is
        read from each file; the eight other statistical fields WOA ships alongside
        it (``*_mn``, ``*_dd``, ``*_sd``, ...) are never touched.
        """
        from roms_tools.datasets.download import woa23_filename

        if isinstance(self.filename, list):
            raise ValueError(
                f"WOA expects `filename` to be a single directory, not a list "
                f"of files (got {len(self.filename)} entries)."
            )
        base_dir = Path(self.filename)
        if not base_dir.is_dir():
            raise FileNotFoundError(f"WOA directory not found: {base_dir}")

        required = set(self.var_names)
        wanted = list(self.var_names) + list(self.opt_var_names)

        open_kwargs: dict = {"decode_times": False}
        if self.use_dask:
            open_kwargs["chunks"] = self.chunks or {}

        datasets: list[xr.Dataset] = []
        missing_required: list[str] = []
        for key in wanted:
            _subdir, decade, code, file_var = self._woa_files[key]
            decade = self._decade_for(key, decade)

            monthly_paths = [
                base_dir / woa23_filename(code, month, decade) for month in range(1, 13)
            ]
            absent = [p for p in monthly_paths if not p.exists()]
            if absent:
                if key in required:
                    missing_required.extend(str(p) for p in absent)
                else:
                    logging.warning(
                        "Optional WOA variable %r is incomplete in %s (%d of 12 "
                        "monthly files missing); density-space BGC interpolation "
                        "will fall back to depth space.",
                        key,
                        base_dir,
                        len(absent),
                    )
                continue

            da = self._open_monthly(monthly_paths, file_var, open_kwargs)
            da = self._extend_to_full_depth(
                da, base_dir, code, decade, file_var, open_kwargs
            )
            datasets.append(da.to_dataset(name=file_var))

        if missing_required:
            raise FileNotFoundError(
                "Required WOA23 files are missing:\n  "
                + "\n  ".join(sorted(missing_required))
                + "\nRun roms_tools.datasets.download.download_woa23_bgc() to fetch "
                "them, or point the source at a directory that already holds them."
            )

        # Spell out xarray's current merge defaults so a future change to them
        # cannot alter the result.
        merged = xr.merge(datasets, compat="no_conflicts", join="outer")
        if not self.use_dask:
            # `xr.open_mfdataset` (via `_open_monthly`) is always dask-backed
            # regardless of `use_dask` -- unlike every other dataset class here,
            # which only goes lazy when `use_dask=True`. Materialize eagerly so
            # this class behaves the same way.
            merged = merged.load()
        return merged

    def _open_monthly(
        self, paths: list[Path], file_var: str, open_kwargs: dict
    ) -> xr.DataArray:
        """Concatenate one variable's twelve monthly files along a bare time axis.

        The raw ``time`` coordinate is dropped: its values differ between the
        nutrient and T/S families, so keeping it would make :func:`xarray.merge`
        build a 24-step union axis instead of aligning the months.
        """
        ds = xr.open_mfdataset(
            paths,
            concat_dim="time",
            combine="nested",
            data_vars="minimal",
            coords="minimal",
            compat="override",
            **open_kwargs,
        )
        da = ds[file_var]
        if da.sizes.get("time") != 12:
            raise ValueError(
                f"Expected 12 monthly records for {file_var!r}, got "
                f"{da.sizes.get('time')}. The WOA directory is incomplete."
            )
        return da.drop_vars(
            [c for c in ("time", "climatology_bounds", "crs") if c in da.coords]
        )

    def _extend_to_full_depth(
        self,
        monthly: xr.DataArray,
        base_dir: Path,
        code: str,
        decade: str,
        file_var: str,
        open_kwargs: dict,
    ) -> xr.DataArray:
        """Extend a shallow monthly field onto the full-depth annual axis.

        Returns ``monthly`` unchanged when the annual file is unavailable and the
        mode is ``"ffill"``; otherwise the result spans all 102 standard levels.
        """
        from roms_tools.datasets.download import woa23_filename

        annual_path = base_dir / woa23_filename(code, 0, decade)
        if not annual_path.exists():
            if self.deep_fill == "annual_blend":
                logging.warning(
                    "Annual WOA file %s not found; falling back to 'ffill' for %r. "
                    "Values below %.0f m will be the deepest monthly value rather "
                    "than the annual climatology.",
                    annual_path.name,
                    file_var,
                    float(monthly["depth"].max()),
                )
            return monthly

        annual = xr.open_dataset(annual_path, **open_kwargs)[file_var]
        annual = annual.isel(time=0, drop=True)

        # The shallow axis is an exact leading slice of the annual axis, so a plain
        # reindex places the monthly values on the full grid without interpolating.
        monthly_on_annual_axis = monthly.reindex(depth=annual["depth"])
        extended = monthly_on_annual_axis.ffill("depth")
        # Both modes copy a value into every cell below the seafloor of both fields.
        # Those cells are masked back to NaN on return, so
        # extrapolate_deepest_to_bottom() can fill them with the same-depth value of
        # the nearest column that has water there, as it does for other sources.
        has_data = annual.notnull() | monthly_on_annual_axis.notnull()

        if self.deep_fill == "ffill":
            return extended.where(has_data)

        depth = annual["depth"]
        center = float(monthly["depth"].max())
        if self.deep_blend_depth is not None:
            center = min(center, self.deep_blend_depth)
        low = center - self.deep_blend_halfwidth
        high = center + self.deep_blend_halfwidth
        # 1 above the band (pure monthly), 0 below it (pure annual), linear between.
        weight = ((high - depth) / (high - low)).clip(0.0, 1.0)
        # NaN in either field would otherwise poison the blend even where its own
        # weight is 0: `NaN * 0.0` is NaN, not 0, so a NaN annual value corrupts
        # the result in the pure-monthly region above the band, and a NaN
        # ``extended`` value (e.g. an all-NaN monthly column) corrupts the result
        # in the pure-annual region below it. Filling each field with the other
        # first guarantees a valid weighted value wherever at least one of them
        # has data.
        extended = extended.fillna(annual)
        annual = annual.fillna(extended)
        return (extended * weight + annual * (1.0 - weight)).where(has_data)

    def post_process(self) -> None:
        """Convert the tracers to mmol/m3 and build the land/ocean mask.

        WOA reports nutrients and oxygen in umol/kg, while ROMS expects mmol/m3.
        The conversion uses in-situ density (TEOS-10 gsw.rho with pressure from
        depth) from the loaded T/S, matching :meth:`GLODAPv2BGCDataset.post_process`.
        Where T or S is NaN but a tracer is not, the mean density of that depth level
        is used instead so the tracer is kept. T/S stay in ``self.ds`` so the
        pipeline can use them as the source density coordinate; it drops them after
        vertical regridding via ``bgc_source_ts``.
        """
        conversion_factor = _umol_kg_to_mmol_m3_factor(
            self.ds,
            self.opt_var_names.get("temp_bgc"),
            self.opt_var_names.get("salt_bgc"),
            self.dim_names["depth"],
            self.dim_names["latitude"],
            self.dim_names["longitude"],
            "WOA",
        )
        for file_var in self.var_names.values():
            if file_var in self.ds.data_vars:
                self.ds[file_var] = self.ds[file_var] * conversion_factor

        # apply_lateral_fill() expects self.ds["mask"]. Build it from the NaN
        # pattern of the first tracer at the surface; extrapolate_deepest_to_bottom()
        # rebuilds it after the vertical fill pass.
        first = next(iter(self.var_names.values()))
        if first in self.ds.data_vars:
            surface = self.ds[first].isel(
                {self.dim_names["depth"]: 0, self.dim_names["time"]: 0}, drop=True
            )
            self.ds["mask"] = xr.where(surface.isnull(), 0, 1)

    def extrapolate_deepest_to_bottom(
        self, blend_m: float = BOTTOM_FILL_BLEND_M
    ) -> None:
        """Fill vertical NaN gaps downward and upward, then rebuild the mask.

        Downward this is :meth:`LatLonDataset.extrapolate_deepest_to_bottom`; NaN above
        the data then takes the shallowest value below it. WOA can be NaN at the
        surface where deeper data exist, and coverage differs between variables, so
        the mask built from the first tracer can mark a cell as ocean where another
        variable is NaN. The mask is therefore rebuilt after the fill: a cell is ocean
        only where every variable, temperature and salinity included, has data at some
        depth, and a column where any variable has none is land, filled laterally for
        every variable. (GLODAP, whose variables differ in coverage, instead gives each
        variable its own mask; see :meth:`GLODAPv2Dataset.extrapolate_deepest_to_bottom`.)

        Parameters
        ----------
        blend_m : float, optional
            See :meth:`LatLonDataset.extrapolate_deepest_to_bottom`.
        """
        if "depth" not in self.dim_names:
            return
        dim = self.dim_names["depth"]
        super().extrapolate_deepest_to_bottom(blend_m=blend_m)
        for var_name in self.ds.data_vars:
            if var_name.startswith("mask") or dim not in self.ds[var_name].dims:
                continue
            self.ds[var_name] = self.ds[var_name].bfill(dim=dim)

        mask = _surface_ocean_mask(self.ds, dim, self.dim_names.get("time"))
        if mask is not None:
            self.ds["mask"] = mask


@dataclass(kw_only=True)
class MBLDataset(LatLonDataset):
    """Represents Marine Boundary Layer data from NOAA's Global Monitoring Laboratory on original grid.

    Notes
    -----
    Data is only available for time vs latitude. The data are replicated for all longitude points to
    create a full global lat, lon dataset.
    """

    needs_lateral_fill: bool = False
    has_encoded_times: bool = False

    # overwrite clean_up method from parent class
    def clean_up(self, ds: xr.Dataset) -> xr.Dataset:
        """Ensure the dataset's time dimension is correctly defined and standardized.

        This method creates an xarray dataset from a numpy ndarray. It then converts the time type
        and extrapolates the latitude values across all longitudes.

        Returns
        -------
        ds : xr.Dataset
            The xarray Dataset with time-varying CO2 values.
        """
        self.dim_names = {
            "latitude": "latitude",
            "longitude": "longitude",
        }

        # Handle time dimension
        if len(ds["time"]) != 2209:
            MBL_URL = "https://gml.noaa.gov/ccgg/mbl/tmp/co2_GHGreference.1785677502_surface.txt"
            raise ValueError(f"Please use the MBL dataset provided at {MBL_URL}")

        # Convert decimal year to datetime
        decimal_yr = ds["time"].values
        years = np.floor(decimal_yr).astype(int)
        # the data provides 48 evenly spaced times per year
        step = np.round((decimal_yr - years) * 48).astype(int)

        year_start = np.array([np.datetime64(f"{y}-01-01", "s") for y in years])
        year_end = np.array([np.datetime64(f"{y + 1}-01-01", "s") for y in years])
        dur_s = (year_end - year_start).astype("timedelta64[s]").astype(np.int64)

        times = year_start + (step * dur_s // 48).astype("timedelta64[s]")
        ds = ds.assign_coords(time=("time", times))
        ds["time"].attrs = {"units": "Datetime", "long_name": "Time"}

        self.dim_names["time"] = "time"

        return ds


@dataclass(kw_only=True)
class MBLco2Dataset(MBLDataset):
    dataset_name: ClassVar[str] = (
        "https://gml.noaa.gov/ccgg/mbl/tmp/co2_GHGreference.1785677502_surface.txt"
    )
    """The MBL dataset url"""

    def __post_init__(self) -> None:
        if not self.filename:
            self.filename = self.dataset_name
        self.ds_loader_fn = self._load_from_mbl

        super().__post_init__()

    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "longitude",
            "latitude": "latitude",
            "time": "time",
        }
    )
    var_names: dict[str, str] = field(default_factory=lambda: {"xco2_air": "co2"})
    opt_var_names: dict[str, str] = field(
        default_factory=lambda: {
            "xco2_air_alt": "co2",
        }
    )

    def _load_from_mbl(self) -> xr.Dataset:
        """Load a MBL CO2 dataset.

        This reads in a txt file from NOAA's Global Monitory Laboratory, containing co2 values and uncertainty for
        the dates 1979-01-01, 2025-01-01.

        Returns
        -------
        xr.Dataset
            The converted xarray dataset
        """
        data = np.loadtxt(self.filename)

        # Create latitude array corresponding to data
        sat_lat = [
            -1.00,
            -0.95,
            -0.90,
            -0.85,
            -0.80,
            -0.75,
            -0.70,
            -0.65,
            -0.60,
            -0.55,
            -0.50,
            -0.45,
            -0.40,
            -0.35,
            -0.30,
            -0.25,
            -0.20,
            -0.15,
            -0.10,
            -0.05,
            0.00,
            0.05,
            0.10,
            0.15,
            0.20,
            0.25,
            0.30,
            0.35,
            0.40,
            0.45,
            0.50,
            0.55,
            0.60,
            0.65,
            0.70,
            0.75,
            0.80,
            0.85,
            0.90,
            0.95,
            1.00,
        ]

        lat = np.asin(sat_lat) * 180 / np.pi
        # Remove columns with uncertainty data
        num_cols = data.shape[1]
        cols_to_use = [0, 1, *list(range(3, num_cols, 2))]

        data = data[:, cols_to_use]
        time = data[:, 0]
        co2 = data[:, 1:]

        ds = xr.Dataset(
            {
                "co2": (
                    ("time", "latitude"),
                    co2,
                    {"units": "umol mol-1", "long_name": "CO2, Marine boundary layer"},
                )
            },
            coords={
                "time": ("time", time, {"units": "decimal_year"}),
                "latitude": (
                    "latitude",
                    lat,
                    {"units": "Degrees North", "long_name": "Latitude"},
                ),
            },
        )

        # Expand CO2 value across all longitude, for each time, lat value
        lon = np.arange(-180.0, 180.0, 2.0)
        ds = ds.assign_coords(longitude=("longitude", lon))
        ds["longitude"].attrs = {"units": "Degrees East", "long_name": "Longitude"}

        ds["co2"] = (
            ds["co2"]
            .expand_dims(longitude=ds["longitude"])
            .transpose("time", "latitude", "longitude")
        )

        return ds


@dataclass(kw_only=True)
class SODADataset(LatLonDataset):
    """Represents global gridded marine carbonate system data calculated from machine learning estimates of Total Alkalinity and the fugacity of carbon dioxide. Data taken from NOAA's OceanSODA-ETHZ version 2025. Monthly data for years 1982-2024 at 1 degree resolution for the surface water.

    Notes
    -----
    No pre-processing is done so land points are nans. The `needs_lateral_fill` attribute is set to `True`.
    Both variables `dic` and `talk` have units of micromol/kg, so density is calulated from the `temperature` and `salinity` in the datset to convert to units of mmol/m^3.
    """

    needs_lateral_fill: bool = True

    # overwrite clean_up method from parent class
    def clean_up(self, ds: xr.Dataset) -> xr.Dataset:
        """This method calculates density from T and S in the dataset, and then uses it to convert
        dic and talk from units of micromol/kg to mmol/m^3.

        Returns
        -------
        ds : xr.Dataset
            The xarray Dataset with monthly dic and talk data.
        """
        ds = ds.rename({"lon": "longitude", "lat": "latitude"})

        self.dim_names = {
            "latitude": "latitude",
            "longitude": "longitude",
            "time": "time",
        }

        ds = ds.assign_coords(
            {
                "latitude": ds["latitude"],
                "longitude": ds["longitude"],
            }
        )

        # Confirm the correct dataset is being used
        if len(ds["time"]) != 516:
            SODA_URL = "https://www.ncei.noaa.gov/data/oceans/archive/arc0160/0220059/6.6/data/0-data/OceanSODA_ETHZ-v2025.OCADS.01-1982-2024.nc"
            raise ValueError(f"Please use the OceanSODA dataset provided at {SODA_URL}")

        ds["time"].attrs = {"units": "Datetime", "long_name": "Time"}

        # Calculate density
        sigma0 = compute_potential_density(ds["temperature"], ds["salinity"])
        potential_density = sigma0 + 1000  # [kg/m^3]

        # convert from micromol/kg to mmol/m^3
        ds["dic"] = ds["dic"] * potential_density / 1000
        ds["talk"] = ds["talk"] * potential_density / 1000

        return ds


@dataclass(kw_only=True)
class SODARestoringSurfaceDataset(SODADataset):
    dataset_name: ClassVar[str] = (
        "https://www.ncei.noaa.gov/data/oceans/archive/arc0160/0220059/6.6/data/0-data/OceanSODA_ETHZ-v2025.OCADS.01-1982-2024.nc"
    )
    """The SODA dataset url"""

    def __post_init__(self) -> None:
        if not self.filename:
            self.filename = self.dataset_name
        self.ds_loader_fn = self._load_from_soda

        super().__post_init__()

    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "lon",
            "latitude": "lat",
            "time": "time",
        }
    )
    var_names: dict[str, str] = field(
        default_factory=lambda: {"sDIC": "dic", "sALK": "talk"}
    )
    opt_var_names: dict[str, str] = field(
        default_factory=lambda: {
            "sDIC": "dic",
            "sALK": "talk",
        }
    )

    def _load_from_soda(self) -> xr.Dataset:
        """Load a OceanSODA carbonate system dataset.

        This reads in a nedCDF file from NOAA. The carbonate systme is determined via machine learning.
        Data are available from 1982 through 2024.

        Returns
        -------
        xr.Dataset
            The converted xarray dataset
        """
        ds = xr.open_dataset(fsspec.open(self.filename).open(), engine="h5netcdf")

        return ds

    def post_process(self) -> None:
        """
        Processes SODAv2025 data values as follows:
        - drop the year coordinate
        - Apply a mask to the dataset based on locations of NaN values.
        """
        self.ds = self.ds.drop_vars("year")

        condition = self.ds["dic"].isnull().any(dim=self.dim_names["time"])
        self.ds["mask"] = xr.where(condition, 0, 1)


@dataclass(kw_only=True)
class UnifiedDataset(LatLonDataset):
    """Represents unified BGC data on original grid.

    Notes
    -----
    The dataset is filled across land (and below the seafloor) during preprocessing,
    so it is NaN-free at every depth level. Since it carries no mask and needs no
    lateral filling, the `needs_lateral_fill` attribute is set to `False`.

    Two file generations are supported. From v2.1 on, the horizontal and vertical
    dimensions are named ``longitude``/``latitude``/``depth`` and ``month`` is an
    integer index 1-12. Earlier files name those dimensions ``lon``/``lat``/``dep``
    and store ``month`` as a day-of-year; they are still read, with a warning.
    """

    _default_lateral_dask_chunk: ClassVar[int] = _DEFAULT_LAT_LON_LATERAL_CHUNK

    #: Pre-v2.1 names of the dimensions, keyed by their current name.
    _legacy_dim_names: ClassVar[dict[str, str]] = {
        "longitude": "lon",
        "latitude": "lat",
        "depth": "dep",
    }

    needs_lateral_fill: bool = False

    # overwrite load_data method from parent class
    def load_data(self) -> xr.Dataset:
        """Load the dataset, chunking either file generation's lateral dimensions.

        The chunk sizes are keyed by on-disk dimension name, which differs between
        file generations. xarray silently ignores chunk keys that are not dimensions
        of the file, so listing both generations' names keeps lateral chunking
        effective either way.

        Returns
        -------
        ds : xr.Dataset
            The loaded xarray Dataset containing the forcing data.
        """
        original_chunks = self.chunks
        if original_chunks:
            chunks = dict(original_chunks)
            for canonical, legacy in self._legacy_dim_names.items():
                current = self.dim_names.get(canonical)
                if current in chunks:
                    chunks.setdefault(legacy, chunks[current])
            self.chunks = chunks
        try:
            return super().load_data()
        finally:
            self.chunks = original_chunks

    # overwrite clean_up method from parent class
    def clean_up(self, ds: xr.Dataset) -> xr.Dataset:
        """Ensure the dataset's dimensions and time dimension are standardized.

        Dimensions are renamed to ``longitude``/``latitude``/``depth`` where a pre-v2.1
        file still uses ``lon``/``lat``/``dep``. This method then verifies that the time
        dimension exists in the dataset and assigns it appropriately. If the "time"
        dimension is missing, the method attempts to assign an existing "time" or "month"
        dimension. If neither exists, it expands the dataset to include a "time"
        dimension with a size of one.

        Returns
        -------
        ds : xr.Dataset
            The xarray Dataset with the correct time dimension assigned or added.
        """
        renames = {
            legacy: canonical
            for canonical, legacy in self._legacy_dim_names.items()
            if legacy in ds.dims or legacy in ds.variables
        }
        month_is_day_of_year = "month" in ds.coords and float(ds["month"].max()) > 12
        if renames or month_is_day_of_year:
            logging.warning(
                "The unified BGC file appears to predate v2.1 (dimensions named "
                f"{sorted(renames)} and/or a day-of-year 'month' coordinate). It is "
                "still supported, but consider updating to the latest version; see "
                "https://roms-tools.readthedocs.io/en/latest/datasets.html#Downloading-the-Unified-BGC-Dataset"
            )
        if renames:
            # A pre-v2.1 file carries e.g. a `depth(dep)` coordinate variable, so swap
            # the dimension onto that variable where possible; renaming the dimension
            # instead would leave the coordinate unindexed. Fall back to a plain rename
            # for any dimension whose coordinate variable is missing.
            swaps = {
                legacy: canonical
                for legacy, canonical in renames.items()
                if ds.get(canonical) is not None and ds[canonical].dims == (legacy,)
            }
            if swaps:
                ds = ds.swap_dims(swaps)
            leftover = {k: v for k, v in renames.items() if k not in swaps}
            if leftover:
                ds = ds.rename(leftover)
        ds = ds.assign_coords(
            {
                "latitude": ds["latitude"],
                "longitude": ds["longitude"],
                "depth": ds["depth"],
            }
        )

        self.dim_names = {
            "latitude": "latitude",
            "longitude": "longitude",
            "depth": "depth",
        }

        # Handle time dimension
        if "time" not in self.dim_names:
            if "month" in ds.dims or "season" in ds.dims:
                time_dim = "month" if "month" in ds.dims else "season"

                if time_dim == "month":
                    if not month_is_day_of_year:
                        # From v2.1 on, 'month' is an integer index 1-12 ("take at
                        # center of month"), so place each record at its month center.
                        ds = ds.assign_coords(
                            month=xr.DataArray(
                                climatology_mid_month_days().astype("float64"),
                                dims="month",
                            )
                        )

                    # Interpolate season to month so all variables have the same time dimension
                    for var_name in list(self.var_names.values()) + list(
                        self.opt_var_names.values()
                    ):
                        if var_name in ds.data_vars and "season" in ds[var_name].dims:
                            ds[var_name] = interpolate_cyclic_time(
                                ds[var_name],
                                time_dim="season",
                                time_coord="season",
                                day_of_year=ds["month"],
                            )

                # Rename dimension and convert from float64 days to timedelta
                ds = ds.rename({time_dim: "time"})
                self.dim_names["time"] = "time"

                ds["time"] = xr.DataArray(
                    (ds["time"].values * 86400 * 1e9).astype("timedelta64[ns]"),
                    dims="time",
                )

            else:
                # Handle case where all variables are time-invariant
                ds = ds.expand_dims(time=1)
                self.dim_names["time"] = "time"

        return ds


@dataclass(kw_only=True)
class UnifiedBGCDataset(UnifiedDataset):
    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "longitude",
            "latitude": "latitude",
            "depth": "depth",
        }
    )
    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "PO4": "PO4",
            "NO3": "NO3",
            "SiO3": "SiO3",
            "Fe": "Fe",
            "O2": "O2",
            "DIC": "DIC",
            "ALK": "Alk",
        }
    )
    opt_var_names: dict[str, str] = field(
        default_factory=lambda: {
            "NH4": "NH4",
            "Lig": "Lig",
            "DIC_ALT_CO2": "DIC_ALT_CO2",
            "ALK_ALT_CO2": "Alk_ALT_CO2",
            "DOC": "DOC",
            "DON": "DON",
            "DOP": "DOP",
            "DOPr": "DOPr",
            "DONr": "DONr",
            "DOCr": "DOCr",
            "spChl": "spChl",
            "spC": "spC",
            "spP": "spP",
            "spFe": "spFe",
            "diatChl": "diatChl",
            "diatC": "diatC",
            "diatP": "diatP",
            "diatFe": "diatFe",
            "diatSi": "diatSi",
            "diazChl": "diazChl",
            "diazC": "diazC",
            "diazP": "diazP",
            "diazFe": "diazFe",
            "spCaCO3": "spCaCO3",
            "zooC": "zooC",
            "CHL": "CHL",
            # Source temperature/salinity used to build the density coordinate for
            # density-space interpolation of BGC tracers, under the stable internal keys
            # ``temp_bgc``/``salt_bgc`` (declared as the density source in
            # ``bgc_source_ts`` below). Optional: absent in older files, in which case
            # interpolation falls back to depth space. If the file renames these
            # variables, update only the values here.
            "temp_bgc": "temp_WOA",
            "salt_bgc": "salt_WOA",
        }
    )
    # The opt_var_names keys (temp, salt) that supply the density-coordinate source.
    bgc_source_ts: ClassVar[tuple[str, str]] = ("temp_bgc", "salt_bgc")

    climatology: bool = True


@dataclass(kw_only=True)
class GLODAPv2Dataset(LatLonDataset):
    """GLODAPv2 2016b gridded dataset — one per-variable file per data variable.

    Files are named ``GLODAPv2.2016b.{var}.nc`` and live in the directory given by
    ``filename``.  Each file holds one variable on a 1° x 1° lat/lon grid with
    coordinate names ``lat``, ``lon``, and ``Depth``.  There is **no time dimension**;
    the data represent an observational climatology.

    Parameters
    ----------
    filename : str or Path
        Path to the **directory** that contains the GLODAP 2016b netCDF files.
    """

    _default_lateral_dask_chunk: ClassVar[int] = _DEFAULT_LAT_LON_LATERAL_CHUNK
    _file_prefix: ClassVar[str] = "GLODAPv2.2016b"

    needs_lateral_fill: bool = True
    has_encoded_times: bool = False  # no time coordinate in these files

    def load_data(self) -> xr.Dataset:
        """Open and merge per-variable GLODAP files from the given directory.

        Each variable named in ``var_names`` / ``opt_var_names`` maps to a file
        ``{directory}/{prefix}.{file_var_name}.nc``.  Files for optional variables
        that are not present on disk are silently skipped.  All datasets are merged
        into one using :func:`xarray.merge`, which is dask-lazy when ``use_dask=True``.
        """
        if isinstance(self.filename, list):
            raise ValueError(
                f"GLODAP expects `filename` to be a single directory, not a list "
                f"of files (got {len(self.filename)} entries)."
            )
        base_dir = Path(self.filename)
        if not base_dir.is_dir():
            raise FileNotFoundError(f"GLODAP directory not found: {base_dir}")

        all_file_vars = set(self.var_names.values()) | set(self.opt_var_names.values())
        required_file_vars = set(self.var_names.values())

        open_kwargs: dict = {"decode_times": False}
        if self.use_dask:
            open_kwargs["chunks"] = self.chunks or {}

        datasets: list[xr.Dataset] = []
        missing_required: list[str] = []
        for file_var in sorted(all_file_vars):
            filepath = base_dir / f"{self._file_prefix}.{file_var}.nc"
            if not filepath.exists():
                if file_var in required_file_vars:
                    missing_required.append(file_var)
                continue
            ds_one = xr.open_dataset(filepath, **open_kwargs)
            # Each GLODAP file carries per-variable metadata arrays (e.g.
            # Input_mean, SnR) that conflict across files at merge time.
            # Keep only the target data variable plus the shared 1-D depth
            # lookup (Depth) so that clean_up() can promote it to a coordinate.
            keep = [v for v in [file_var, "Depth"] if v in ds_one.data_vars]
            datasets.append(ds_one[keep])

        if missing_required:
            raise FileNotFoundError(
                f"Required GLODAP variable files not found in {base_dir}: "
                f"{sorted(missing_required)}"
            )
        if not datasets:
            raise FileNotFoundError(
                f"No GLODAP files found in {base_dir} with prefix '{self._file_prefix}'."
            )

        # Spell out xarray's current merge defaults so a future change to them
        # cannot alter the result.
        return xr.merge(datasets, compat="no_conflicts", join="outer")

    def clean_up(self, ds: xr.Dataset) -> xr.Dataset:
        """Rename GLODAP native coordinates/variables to roms-tools conventions.

        GLODAP files store the depth grid as a 1-D data variable ``Depth`` on
        an unlabelled ``depth_surface`` dimension.  This method promotes it to a
        proper dimension coordinate and renames all axes to the package standard
        (``latitude``, ``longitude``, ``depth``).
        """
        # Promote the 1-D Depth data variable to a dimension coordinate and
        # rename the underlying dimension from depth_surface → depth.
        if "Depth" in ds.data_vars:
            depth_dim = ds["Depth"].dims[0]  # "depth_surface"
            ds = ds.assign_coords({depth_dim: ds["Depth"].values})
            ds = ds.drop_vars("Depth")
            ds = ds.rename({depth_dim: "depth"})
        # Rename the lat/lon dimension coordinates to package convention.
        rename = {}
        if "lon" in ds.coords:
            rename["lon"] = "longitude"
        if "lat" in ds.coords:
            rename["lat"] = "latitude"
        if rename:
            ds = ds.rename(rename)
        self.dim_names = {
            "latitude": "latitude",
            "longitude": "longitude",
            "depth": "depth",
        }
        # Build a preliminary land/ocean mask from the NaN pattern at the
        # surface depth of the first available data variable.  apply_lateral_fill()
        # expects self.ds["mask"] to exist.  For GLODAP the mask is rebuilt after
        # the depth-fill pass in extrapolate_deepest_to_bottom() so that variables
        # whose shallowest data is below depth[0] are also correctly treated as
        # ocean, and variables whose wet cells differ from the first one's get a
        # per-variable mask of their own there.
        data_vars = [v for v in ds.data_vars if not v.startswith("mask")]
        if data_vars:
            surface = ds[data_vars[0]].isel(depth=0, drop=True)
            ds["mask"] = xr.where(surface.isnull(), 0, 1)
        return ds

    def extrapolate_deepest_to_bottom(
        self, blend_m: float = BOTTOM_FILL_BLEND_M
    ) -> None:
        """Fill the vertical NaN gaps of the sparse GLODAP grid, then rebuild the masks.

        Downward this is :meth:`LatLonDataset.extrapolate_deepest_to_bottom`; a
        backward (upward) fill then gives NaN above the data the shallowest value
        below it. A variable can be NaN at the surface even when data exists at a
        deeper level, or two variables can have different surface coverage so the
        mask (built from the first variable) marks a cell as ocean while a second
        variable has NaN there. The masks are therefore rebuilt so that the lateral
        fills and regridders never encounter NaN values at ocean grid points:
        ``mask`` comes from the first non-mask variable at depth=0, and every other
        variable whose surface wet pattern differs from it also gets its own mask,
        ``ds[per_variable_mask_name(var)]`` (a variable can have no data in a whole
        column that the first variable calls ocean). Variables that match ``mask``
        get none, so sources whose variables share one pattern carry only ``mask``.

        Parameters
        ----------
        blend_m : float, optional
            See :meth:`LatLonDataset.extrapolate_deepest_to_bottom`.
        """
        if "depth" not in self.dim_names:
            return
        dim = self.dim_names["depth"]
        super().extrapolate_deepest_to_bottom(blend_m=blend_m)
        for var_name in self.ds.data_vars:
            if var_name.startswith("mask") or dim not in self.ds[var_name].dims:
                continue
            self.ds[var_name] = self.ds[var_name].bfill(dim=dim)

        # Rebuild the masks now that all variables have surface values wherever
        # data exists at any depth. Drop per-variable masks from an earlier call so
        # none go stale.
        data_vars = [v for v in self.ds.data_vars if not v.startswith("mask")]
        self.ds = self.ds.drop_vars(
            [
                per_variable_mask_name(v)
                for v in data_vars
                if per_variable_mask_name(v) in self.ds.data_vars
            ]
        )
        if data_vars:
            # One compute for every variable's surface slab under dask, rather than
            # one per `.equals` below (as the wet masks of the depth fill are batched).
            wet = dict(
                zip(
                    data_vars,
                    dask.compute(
                        *(
                            xr.where(self.ds[v].isel(depth=0, drop=True).isnull(), 0, 1)
                            for v in data_vars
                        )
                    ),
                )
            )
            mask = wet[data_vars[0]]
            self.ds["mask"] = mask
            for v in data_vars[1:]:
                if not wet[v].equals(mask):
                    self.ds[per_variable_mask_name(v)] = wet[v]


@dataclass(kw_only=True)
class GLODAPv2BGCDataset(GLODAPv2Dataset):
    """GLODAPv2 2016b mapped to ROMS BGC variable names.

    Loads six core BGC tracers plus temperature and salinity (T/S).  T/S serve
    two roles:

    1. **Unit conversion** in :meth:`post_process`: µmol kg⁻¹ → mmol m⁻³ using
       in-situ density (TEOS-10 gsw.rho with pressure from depth).
    2. **Density coordinate** for density-space vertical interpolation when the
       downstream pipeline uses ``bgc_interpolation_method`` of ``"density"`` /
       ``"density_mld"``.

    After vertical interpolation the pipeline drops T/S via the
    ``bgc_source_ts`` mechanism; they are never written to ROMS output.

    Variables loaded
    ----------------
    BGC (kept in output): PO4, NO3, SiO3 (silicate), O2 (oxygen), DIC (TCO2),
    ALK (TAlk).

    Ancillary (for density, dropped by pipeline after vertical regrid):
    temperature, salinity (stored internally as ``temp_bgc`` / ``salt_bgc``).

    Notes
    -----
    GLODAPv2 values are in **µmol kg⁻¹**.  :meth:`post_process` converts to
    **mmol m⁻³** using in-situ density (TEOS-10 ``gsw.rho`` with pressure from
    depth) divided by 1000.
    """

    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "lon",
            "latitude": "lat",
            "depth": "Depth",
        }
    )
    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "PO4": "PO4",
            "NO3": "NO3",
            "SiO3": "silicate",
            "O2": "oxygen",
            "DIC": "TCO2",
            "ALK": "TAlk",
        }
    )
    opt_var_names: dict[str, str] = field(
        default_factory=lambda: {
            # T/S for density-coordinate interpolation and unit conversion.
            # Stable internal keys so the pipeline can locate them without
            # knowing dataset-specific variable names.
            "temp_bgc": "temperature",
            "salt_bgc": "salinity",
        }
    )
    # Internal keys of the T/S pair that define the source density coordinate.
    bgc_source_ts: ClassVar[tuple[str, str]] = ("temp_bgc", "salt_bgc")

    def post_process(self) -> None:
        """Convert BGC tracers from µmol kg⁻¹ to mmol m⁻³.

        Uses in-situ density (TEOS-10 gsw.rho with pressure from depth) from
        the loaded T/S to compute density (dask-lazy). Where T or S is NaN but a
        tracer is not, the mean density of that depth level is used instead so the
        tracer is kept. T/S remain in ``self.ds`` so the downstream pipeline can
        use them as the source density coordinate for density-space vertical
        interpolation; the pipeline drops them after regridding via
        ``bgc_source_ts``.

        If T/S are absent (e.g. the file did not include them), falls back to a
        uniform 1025 kg m⁻³ density.
        """
        # µmol kg⁻¹ → mmol m⁻³
        conversion_factor = _umol_kg_to_mmol_m3_factor(
            self.ds,
            self.opt_var_names.get("temp_bgc"),
            self.opt_var_names.get("salt_bgc"),
            self.dim_names["depth"],
            self.dim_names["latitude"],
            self.dim_names["longitude"],
            "GLODAP",
        )

        for file_var in self.var_names.values():
            if file_var in self.ds.data_vars:
                self.ds[file_var] = self.ds[file_var] * conversion_factor


@dataclass(kw_only=True)
class UnifiedBGCSurfaceDataset(UnifiedDataset):
    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "longitude",
            "latitude": "latitude",
        }
    )
    var_names: dict[str, str] = field(
        default_factory=lambda: {"dust": "dust", "iron": "iron"}
    )
    opt_var_names: dict[str, str] = field(
        default_factory=lambda: {
            "nox": "nox",
            "nhy": "nhy",
        }
    )

    climatology: bool = True


@dataclass(kw_only=True)
class UnifiedRestoringSurfaceDataset(UnifiedDataset):
    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "longitude",
            "latitude": "latitude",
        }
    )
    var_names: dict[str, str] = field(default_factory=lambda: {"sss": "salt_WOA"})
    opt_var_names: dict[str, str] = field(
        default_factory=lambda: {
            "sss": "salt_WOA",
        }
    )

    climatology: bool = True

    def post_process(self) -> None:
        """
        Processes the unified dataset's WOA salinity as follows:
        - Reduce 3D field to surface values.

        No mask is derived: the unified dataset is filled across land, so the surface
        salinity is NaN-free.
        """
        if "depth" in self.dim_names:
            self.ds = self.ds.sel(depth=0)
            self.ds = self.ds.drop_vars("depth")
            del self.dim_names["depth"]


@dataclass(kw_only=True)
class WOARestoringSurfaceDataset(WOADataset):
    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "lon",
            "latitude": "lat",
            "time": "time",
        }
    )
    var_names: dict[str, str] = field(default_factory=lambda: {"sss": "s_an"})
    opt_var_names: dict[str, str] = field(
        default_factory=lambda: {
            "sss": "s_an",
        }
    )

    climatology: bool = True

    def post_process(self) -> None:
        """
        Processes WOA2018 data values as follows:
        - Reduce 3D field to surface values.
        - Apply a mask to the dataset based on locations of NaN values.
        """
        if "depth" in self.dim_names:
            self.ds = self.ds.sel(depth=0)
            self.ds = self.ds.drop_vars("depth")
            del self.dim_names["depth"]

        mask = xr.where(
            self.ds["s_an"].isnull().any(dim=self.dim_names["time"]),
            0,
            1,
        )

        self.ds["mask"] = mask


@dataclass(kw_only=True)
class CESMDataset(LatLonDataset):
    """Represents CESM data on original grid."""

    _default_lateral_dask_chunk: ClassVar[int] = _DEFAULT_LAT_LON_LATERAL_CHUNK

    # overwrite clean_up method from parent class
    def clean_up(self, ds: xr.Dataset) -> xr.Dataset:
        """Ensure the dataset's time dimension is correctly defined and standardized.

        This method verifies that the time dimension exists in the dataset and assigns it appropriately. If the "time" dimension is missing, the method attempts to assign an existing "time" or "month" dimension. If neither exists, it expands the dataset to include a "time" dimension with a size of one.

        Returns
        -------
        ds : xr.Dataset
            The xarray Dataset with the correct time dimension assigned or added.
        """
        if "time" not in self.dim_names:
            if "time" in ds.dims:
                self.dim_names["time"] = "time"
            else:
                if "month" in ds.dims:
                    self.dim_names["time"] = "month"
                else:
                    ds = ds.expand_dims({"time": 1})
                    self.dim_names["time"] = "time"

        return ds

    def add_time_info(self, ds: xr.Dataset) -> xr.Dataset:
        """Adds time information to the dataset based on the climatology flag and
        dimension names.

        This method processes the dataset to include time information according to the climatology
        setting. If the dataset represents climatology data and the time dimension is labeled as
        "month", it assigns dates to the dataset based on a monthly climatology. Additionally, it
        handles dimension name updates if necessary.

        Parameters
        ----------
        ds : xr.Dataset
            The input dataset to which time information will be added.

        Returns
        -------
        xr.Dataset
            The dataset with time information added, including adjustments for climatology and
            dimension names.
        """
        time_dim = self.dim_names["time"]

        if self.climatology and time_dim == "month":
            ds = assign_dates_to_climatology(ds, time_dim)
            # rename dimension
            ds = ds.swap_dims({time_dim: "time"})
            if time_dim in ds.variables:
                ds = ds.drop_vars(time_dim)
            # Update dimension names
            updated_dim_names = self.dim_names.copy()
            updated_dim_names["time"] = "time"
            self.dim_names = updated_dim_names

        return ds


@dataclass(kw_only=True)
class CESMBGCDataset(CESMDataset):
    """Represents CESM BGC data on original grid."""

    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "PO4": "PO4",
            "NO3": "NO3",
            "SiO3": "SiO3",
            "NH4": "NH4",
            "Fe": "Fe",
            "Lig": "Lig",
            "O2": "O2",
            "DIC": "DIC",
            "DIC_ALT_CO2": "DIC_ALT_CO2",
            "ALK": "ALK",
            "ALK_ALT_CO2": "ALK_ALT_CO2",
            "DOC": "DOC",
            "DON": "DON",
            "DOP": "DOP",
            "DOPr": "DOPr",
            "DONr": "DONr",
            "DOCr": "DOCr",
            "spChl": "spChl",
            "spC": "spC",
            "spP": "spP",
            "spFe": "spFe",
            "diatChl": "diatChl",
            "diatC": "diatC",
            "diatP": "diatP",
            "diatFe": "diatFe",
            "diatSi": "diatSi",
            "diazChl": "diazChl",
            "diazC": "diazC",
            "diazP": "diazP",
            "diazFe": "diazFe",
            "spCaCO3": "spCaCO3",
            "zooC": "zooC",
        }
    )

    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "lon",
            "latitude": "lat",
            "depth": "z_t",
        }
    )

    climatology: bool = False

    def post_process(self) -> None:
        """
        Processes and converts CESM data values as follows:
        - Convert depth values from cm to m.
        - Apply a mask to the dataset based on the 'P04' variable at the surface.
        """
        if self.dim_names["depth"] == "z_t":
            # Fill variables that only have data in upper 150m with NaNs below
            if (
                "z_t_150m" in self.ds.dims
                and np.equal(
                    self.ds.z_t[: len(self.ds.z_t_150m)].values, self.ds.z_t_150m.values
                ).all()
            ):
                for var in self.var_names:
                    if "z_t_150m" in self.ds[var].dims:
                        self.ds[var] = self.ds[var].rename({"z_t_150m": "z_t"})
                        if self.use_dask:
                            self.ds[var] = self.ds[var].chunk({"z_t": -1})
            # Convert depth from cm to m
            ds = self.ds.assign_coords({"depth": self.ds["z_t"] / 100})
            ds["depth"].attrs["long_name"] = "Depth"
            ds["depth"].attrs["units"] = "m"
            ds = ds.swap_dims({"z_t": "depth"})
            if "z_t" in ds.variables:
                ds = ds.drop_vars("z_t")
            if "z_t_150m" in ds.variables:
                ds = ds.drop_vars("z_t_150m")
            # update dataset
            self.ds = ds

            # Update dim_names with "depth": "depth" key-value pair
            updated_dim_names = self.dim_names.copy()
            updated_dim_names["depth"] = "depth"
            self.dim_names = updated_dim_names

        mask = xr.where(
            self.ds[self.var_names["PO4"]]
            .isel({self.dim_names["time"]: 0, self.dim_names["depth"]: 0})
            .isnull(),
            0,
            1,
        )

        self.ds["mask"] = mask


@dataclass(kw_only=True)
class CESMBGCSurfaceForcingDataset(CESMDataset):
    """Represents CESM BGC surface forcing data on original grid."""

    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "iron": "IRON_FLUX",
            "dust": "dust_FLUX_IN",
            "nox": "NOx_FLUX",
            "nhy": "NHy_FLUX",
        }
    )

    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "lon",
            "latitude": "lat",
        }
    )

    climatology: bool = False

    def post_process(self) -> None:
        """Perform post-processing on the dataset to remove specific variables.

        This method checks if the variable "z_t" exists in the dataset. If it does,
        the variable is removed from the dataset. The modified dataset is then
        reassigned to the `ds` attribute of the object.
        """
        if "z_t" in self.ds.variables:
            ds = self.ds.drop_vars("z_t")
            self.ds = ds

        mask = xr.where(
            self.ds[self.var_names["dust"]].isel({self.dim_names["time"]: 0}).isnull(),
            0,
            1,
        )

        self.ds["mask"] = mask


@dataclass(kw_only=True)
class ERA5Dataset(LatLonDataset):
    """Represents ERA5 data on original grid.

    Specific humidity is derived from 2 m dewpoint and the source's own surface
    pressure: ``sp`` if present, else ``msl``, else a fixed 1010 hPa with a warning
    (see ``_resolve_surface_pressure``).
    """

    _default_lateral_dask_chunk: ClassVar[int] = _DEFAULT_LAT_LON_LATERAL_CHUNK
    #: Sea level pressure, read as ``pair`` when ``read_pair`` is set.
    pair_var_name: ClassVar[str] = "msl"

    rad_time_offset: ClassVar[timedelta] = timedelta(minutes=-30)
    """Offset from the radiation time stamp to the middle of its averaging period.

    ERA5's hourly ``ssr``/``strd`` are accumulations over the *preceding* hour, so
    the flux labelled at ``t`` represents the interval centred on ``t - 30 min``.
    ``SurfaceForcing`` reads this to build the ``rad_time`` coordinate; a source
    with instantaneous radiation should leave it unset.
    """

    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "uwnd": "u10",
            "vwnd": "v10",
            "swrad": "ssr",
            "lwrad": "strd",
            "Tair": "t2m",
            "d2m": "d2m",
            "rain": "tp",
            "mask": "sst",
        }
    )

    # Surface pressure, used to convert vapour pressure into specific humidity.
    # Optional because an ERA5 extract downloaded for surface forcing may carry
    # neither field; `post_process` then falls back to a fixed value and says so.
    # `sp` is preferred, with `msl` accepted as a stand-in: the two are equal at
    # sea level by construction, and ROMS only consumes the ocean points.
    opt_var_names: dict[str, str] = field(
        default_factory=lambda: {
            "sp": "sp",
            "msl": "msl",
        }
    )

    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "longitude",
            "latitude": "latitude",
            "time": "time",
        }
    )

    climatology: bool = False
    read_pair: bool = False
    """Also read sea level pressure, as ``pair`` in millibar (myroms ``Pair``)."""

    # Fallback pressure, in hPa, when the source carries no pressure field. This
    # was the value hardcoded for every point and every time step before ERA5's
    # own surface pressure was used; it is a fair global mean but a poor ocean
    # value (the sea surface averages ~1013 hPa, and 1018-1023 under a summer
    # subtropical high), which biased `qair` by ~1% over the open ocean (usually
    # high; low under low pressure) and by more over land.
    _FALLBACK_PATM_HPA: ClassVar[float] = 1010.0

    def _resolve_surface_pressure(self, ds: xr.Dataset) -> xr.DataArray | float:
        """Return surface pressure in hPa for the humidity conversion.

        Specific humidity is a mass ratio, so converting a vapour pressure into
        one requires dividing by the total air pressure: assuming a pressure
        11 hPa below the truth inflates ``qair`` by ~1%, which in turn shifts the
        ``q_sat(SST) - qair`` deficit that drives evaporation by ~3%.

        Prefers ``sp`` (true surface pressure). Falls back to ``msl`` (mean sea
        level pressure), which is equal to ``sp`` at sea level by construction and
        so is a good stand-in over the ocean, where ROMS consumes these fields;
        over land the two diverge, but those points are masked and refilled from
        ocean neighbours anyway. Falls back last to a fixed value, with a warning,
        so an extract carrying neither field still works.
        """
        for key in ("sp", "msl"):
            name = self.opt_var_names.get(key)
            if name and name in ds.data_vars:
                if key == "msl":
                    logging.info(
                        "Using mean sea level pressure (%s) for the humidity "
                        "conversion; %r is absent. The two agree at sea level, so "
                        "this is accurate over the ocean.",
                        name,
                        self.opt_var_names.get("sp"),
                    )
                return ds[name] / 100.0  # Pa -> hPa

        logging.warning(
            "No surface pressure field found in the ERA5 source, so specific "
            "humidity falls back to a fixed %.1f hPa. Over the ocean this "
            "typically overestimates `qair` by ~1%%, and the evaporation-driving "
            "humidity deficit by ~3%%. Include `sp` (or `msl`) in your ERA5 "
            "download to avoid this.",
            self._FALLBACK_PATM_HPA,
        )
        return self._FALLBACK_PATM_HPA

    def __post_init__(self) -> None:
        if self.read_pair:
            self.opt_var_names = {**self.opt_var_names, "pair": self.pair_var_name}
        super().__post_init__()

    def post_process(self) -> None:
        """
        Processes and converts ERA5 data values as follows:
        - Convert radiation values from J/m^2 to W/m^2.
        - Convert rainfall from meters to cm/day.
        - Convert temperature from Kelvin to Celsius.
        - Convert sea level pressure, if requested, from Pa to millibar.
        - Compute specific humidity ``qair`` from 2 m dewpoint if not present, using
          the surface pressure ``sp`` (or ``msl``); falls back to a fixed 1010 hPa,
          with a warning, if neither is present.
        - Use SST to create mask.

        revised to be dask-lazy
        """
        ds = self.ds
        vn = self.var_names

        # --- Build dict of all modifications, applied lazily via assign ---
        updates = {}

        # Convert radiation from J/m^2 to W/m^2 (ERA5 integrates over 1 hour)
        updates[vn["swrad"]] = ds[vn["swrad"]] / 3600
        updates[vn["lwrad"]] = ds[vn["lwrad"]] / 3600

        # Convert rainfall from m to cm/day
        updates[vn["rain"]] = ds[vn["rain"]] * (100 * 24)

        # Convert temperature from Kelvin to Celsius
        updates[vn["Tair"]] = ds[vn["Tair"]] - 273.15
        updates[vn["d2m"]] = ds[vn["d2m"]] - 273.15

        # Sea level pressure, if requested, as its own variable in millibar
        pair_name = self.opt_var_names.pop("pair", None)
        if pair_name is not None and pair_name in ds:
            updates["pair"] = ds[pair_name] / 100
            vn["pair"] = "pair"

        # Apply all scalar transforms in one lazy assign
        ds = ds.assign(updates)

        # Update units attributes (metadata only, never triggers compute)
        ds[vn["swrad"]].attrs["units"] = "W/m^2"
        ds[vn["lwrad"]].attrs["units"] = "W/m^2"
        ds[vn["Tair"]].attrs["units"] = "degrees C"
        ds[vn["d2m"]].attrs["units"] = "degrees C"
        if "pair" in ds:
            ds["pair"].attrs["units"] = "millibar"

        # --- Humidity (lazy - all xarray/numpy ops on dask arrays stay lazy) ---
        if "qair" not in ds.data_vars:
            # Use the already-updated (Celsius) versions from ds
            tair = ds[vn["Tair"]]
            d2m = ds[vn["d2m"]]

            # Magnus relative humidity -> specific humidity, using ERA5's own
            # surface pressure. Shared with every other surface-forcing source
            # (see `specific_humidity_from_dewpoint`) so that `qair` is computed
            # identically across products.
            patm = self._resolve_surface_pressure(ds)
            qair_abs = specific_humidity_from_dewpoint(tair, d2m, patm=patm)

            # Assign qair and drop d2m in one lazy operation
            ds = ds.assign({"qair": qair_abs})
            ds["qair"].attrs["long_name"] = "Absolute humidity at 2m"
            ds["qair"].attrs["units"] = "kg/kg"
            ds = ds.drop_vars([vn["d2m"]])

            # The pressure fields have served their purpose; drop them so nothing
            # downstream tries to regrid or write them.
            pressure_vars = [
                name for name in self.opt_var_names.values() if name in ds.data_vars
            ]
            if pressure_vars:
                ds = ds.drop_vars(pressure_vars)
            self.opt_var_names = {}

            # Update var_names
            self.var_names = {
                **{k: v for k, v in vn.items() if k != "d2m"},
                "qair": "qair",
            }
            vn = self.var_names

        # --- Mask (lazy) ---
        if "mask" in vn:
            mask = xr.where(ds[vn["mask"]].isel(time=0).isnull(), 0, 1)
            ds = ds.assign({"mask": mask})
            ds = ds.drop_vars([vn["mask"]])

            # Remove mask from var_names
            self.var_names = {k: v for k, v in vn.items() if k != "mask"}

        self.ds = ds


@dataclass(kw_only=True)
class ERA5ARCODataset(ERA5Dataset):
    # The GCP ARCO version of the dataset has different variable names

    pair_var_name: ClassVar[str] = "mean_sea_level_pressure"

    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "uwnd": "10m_u_component_of_wind",
            "vwnd": "10m_v_component_of_wind",
            "swrad": "surface_net_solar_radiation",
            "lwrad": "surface_thermal_radiation_downwards",
            "Tair": "2m_temperature",
            "d2m": "2m_dewpoint_temperature",
            "rain": "total_precipitation",
            "mask": "sea_surface_temperature",
        }
    )

    # The ARCO archive always carries surface pressure, so there is no need to
    # also read mean sea level pressure as a stand-in.
    opt_var_names: dict[str, str] = field(
        default_factory=lambda: {
            "sp": "surface_pressure",
        }
    )

    def __post_init__(self) -> None:
        self.read_zarr = True
        # Anonymous GCS access. This used to be hardcoded inside
        # `_load_data_dask`, but credential options are backend-specific, so each
        # zarr-backed class now supplies its own. (`GLORYSDefaultDataset` also sets
        # `read_zarr`, but it reads through `ds_loader_fn`, so it never needs these.)
        if self.storage_options is None:
            self.storage_options = {"token": "anon"}
        if not has_gcsfs():
            msg = get_pkg_error_msg("cloud-based ERA5 data", "gcsfs", "stream")
            raise RuntimeError(msg)

        super().__post_init__()


def resolve_era5_source(
    path: str | Path | None,
) -> tuple[str, bool, type[ERA5Dataset]]:
    """Resolve an ERA5 source path, defaulting to the ARCO cloud archive when
    none is given, and pick the matching dataset class.

    This is a free function rather than a method on ``ERA5Dataset`` or
    ``ERA5Dataset`` because it decides *which* of the two classes to
    instantiate, and because it's shared by unrelated forcing classes
    (``SurfaceForcing``, ``RiverForcing``) that have no inheritance
    relationship to either.

    Parameters
    ----------
    path : str, Path, or None
        User-provided ERA5 path. If falsy, defaults to
        ``DEFAULT_ERA5_ARCO_PATH``.

    Returns
    -------
    resolved_path : str
        The path to use, with the ARCO default applied if none was given.
    is_arco : bool
        Whether ``resolved_path`` points at the ARCO cloud archive
        (``gs://`` or ``gcs://``).
    dataset_cls : type[ERA5Dataset]
        ``ERA5ARCODataset`` for cloud paths, ``ERA5Dataset`` otherwise.
    """
    resolved_path = str(path) if path else DEFAULT_ERA5_ARCO_PATH
    is_arco = resolved_path.startswith("gs://") or resolved_path.startswith("gcs://")
    dataset_cls = ERA5ARCODataset if is_arco else ERA5Dataset
    return resolved_path, is_arco, dataset_cls


@dataclass(kw_only=True)
class ERA5Correction(LatLonDataset):
    """Global dataset to correct ERA5 radiation.

    The dataset contains multiplicative correction factors for both ERA5 shortwave
    and longwave radiation, obtained by comparing the COREv2 climatology to the
    ERA5 climatology.
    """

    _default_lateral_dask_chunk: ClassVar[int] = _DEFAULT_LAT_LON_LATERAL_CHUNK

    filename: str = field(
        default_factory=lambda: download_correction_data("ERA5_correction.nc")
    )
    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "swr_corr": "ssr_corr",  # multiplicative correction factor for ERA5 shortwave radiation
            "lwr_corr": "strd_corr",  # multiplicative correction factor for ERA5 longwave radiation
        }
    )
    dim_names: dict[str, str] = field(
        default_factory=lambda: {
            "longitude": "longitude",
            "latitude": "latitude",
            "time": "time",
        }
    )
    climatology: bool = True

    def __post_init__(self) -> None:
        if not self.climatology:
            raise NotImplementedError(
                "Correction data must be a climatology. Set climatology to True."
            )

        super().__post_init__()

    def match_subdomain(
        self, target_coords: dict[str, Any], unchunk_lateral_dims: bool = False
    ) -> None:
        """
        Selects a subdomain from the dataset matching the specified coordinates.

        This method extracts a subset of the dataset (`self.ds`) based on given latitude
        and longitude values. If the dataset spans the globe, it concatenates longitudes
        to ensure seamless wrapping.

        Parameters
        ----------
        target_coords : dict[str, Any]
            A dictionary containing the target latitude and longitude values to select.
            Expected keys: "lat" and "lon", each mapped to a DataArray of coordinates.

        unchunk_lateral_dims : bool
            Optionally set the dask chunking of the dataset to tell dask that full (non-time)
            dimensions are required for subsequent operations. Defaults to False.

        Raises
        ------
        ValueError
            If the selected subdomain does not contain all specified latitude or
            longitude values.

        Notes
        -----
        - The dataset (`self.ds`) is updated in place.
        - Assumes latitude values in `target_coords["lat"]` are within dataset bounds.
        - For global datasets, longitude concatenation is applied unconditionally.
        """
        # Select the subdomain in latitude direction (so that we have to concatenate fewer latitudes below if concatenation is performed)
        subdomain = self.ds.sel({self.dim_names["latitude"]: target_coords["lat"]})

        if self.is_global:
            # Always concatenate because computational overhead should be managable for 1/4 degree ERA5 resolution
            subdomain = self.concatenate_longitudes(
                subdomain, end="both", verbose=False
            )

        # Select the subdomain in longitude direction
        subdomain = subdomain.sel({self.dim_names["longitude"]: target_coords["lon"]})

        # Check if the selected subdomain contains the specified latitude and longitude values
        if not subdomain[self.dim_names["latitude"]].equals(target_coords["lat"]):
            raise ValueError(
                "The correction dataset does not contain all specified latitude values."
            )
        if not subdomain[self.dim_names["longitude"]].equals(target_coords["lon"]):
            raise ValueError(
                "The correction dataset does not contain all specified longitude values."
            )

        if self.use_dask and unchunk_lateral_dims:
            subdomain = unchunk_dask(subdomain, self.dim_names)

        self.ds = subdomain


@dataclass(kw_only=True)
class ETOPO5Dataset(LatLonDataset):
    """Represents topography data on the original grid from the ETOPO5 dataset."""

    _default_lateral_dask_chunk: ClassVar[int] = _DEFAULT_LAT_LON_LATERAL_CHUNK

    filename: str = field(default_factory=lambda: download_topo("etopo5.nc"))
    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "topo": "topo",
        }
    )
    dim_names: dict[str, str] = field(
        default_factory=lambda: {"longitude": "lon", "latitude": "lat"}
    )
    needs_lateral_fill: bool = False

    def clean_up(self, ds: xr.Dataset) -> xr.Dataset:
        """Assign lat and lon as coordinates.

        Parameters
        ----------
        ds : xr.Dataset
            The input dataset.

        Returns
        -------
        ds : xr.Dataset
            A cleaned `xarray.Dataset` with updated coordinates.
        """
        ds = ds.assign_coords(
            {
                "lon": ds["topo_lon"],
                "lat": ds["topo_lat"],
            }
        )
        return ds


@dataclass(kw_only=True)
class SRTM15Dataset(LatLonDataset):
    """Represents topography data on the original grid from the SRTM15 dataset."""

    _default_lateral_dask_chunk: ClassVar[int] = _DEFAULT_LAT_LON_LATERAL_CHUNK

    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "topo": "z",
        }
    )
    dim_names: dict[str, str] = field(
        default_factory=lambda: {"longitude": "lon", "latitude": "lat"}
    )
    needs_lateral_fill: bool = False


@dataclass(kw_only=True)
class EMODDataset(LatLonDataset):
    """Represents topography data on the original grid from the EMOD dataset."""

    _default_lateral_dask_chunk: ClassVar[int] = _DEFAULT_LAT_LON_LATERAL_CHUNK

    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "topo": "elevation",
        }
    )
    dim_names: dict[str, str] = field(
        default_factory=lambda: {"longitude": "lon", "latitude": "lat"}
    )
    needs_lateral_fill: bool = True

    def post_process(self) -> None:
        """Assign land mask."""
        mask = xr.where(
            self.ds[self.var_names["topo"]].isnull(),
            0,
            1,
        )

        self.ds["mask"] = mask


@dataclass(kw_only=True)
class ETOPO2022Dataset(LatLonDataset):
    """Represents topography data on the original grid from the ETOPO2022 dataset."""

    var_names: dict[str, str] = field(
        default_factory=lambda: {
            "topo": "z",
        }
    )

    dim_names: dict[str, str] = field(
        default_factory=lambda: {"longitude": "lon", "latitude": "lat"}
    )
    needs_lateral_fill: bool = False


@dataclass
class TPXOManager:
    """Manages multiple TPXODataset instances and selects and processes tidal
    constituents from the TPXO dataset.

    This class handles multiple tidal constituents following the TPXO9v2a standard.
    The self-attraction and loading (SAL) correction data is sourced internally from TPXO10v2a, which follows the TPXO9v2a standard.

    Parameters
    ----------
    filenames : dict
        Dictionary containing paths to TPXO dataset files. Expected keys:
        - "h" : Path to the elevation file.
        - "u" : Path to the u-velocity component file.
        - "grid" : Path to the grid file.

    ntides : int
        Number of tidal constituents to select for processing.

    reference_date : datetime, optional
        Reference date for the TPXO data. Defaults to January 1, 1992.
        Used as the baseline for tidal time series calculations.

    use_dask : bool, optional
        Whether to use Dask for chunking. If True, data is loaded lazily; if False, data is loaded eagerly. Defaults to False.

    Notes
    -----
    In TPXO products newer then 9v2a, the order of tidal constituents may change beyond the 10th constituent.
    Before selecting the first `ntides` constituents, newer products are reordered to match the TPXO9v2a standard.
    However, this reordering has minimal impact, as constituents beyond the 10th have negligible amplitudes.
    """

    filenames: dict
    ntides: int
    reference_date: datetime = datetime(1992, 1, 1)
    use_dask: bool | None = False

    def __post_init__(self):
        fname_sal = download_sal_data("sal_tpxo10.v2a.nc")

        # Initialize the data_dict with TPXODataset instances
        data_dict = {
            "h": TPXODataset(
                filename=self.filenames["h"],
                grid_filename=self.filenames["grid"],
                location="h",
                var_names={"ssh_Re": "hRe", "ssh_Im": "hIm"},
                use_dask=self.use_dask,
            ),
            "sal": TPXODataset(
                filename=fname_sal,
                grid_filename=self.filenames["grid"],
                location="h",
                var_names={"sal_Re": "hRe", "sal_Im": "hIm"},
                use_dask=self.use_dask,
                tolerate_coord_mismatch=True,  # Allow coordinate mismatch since SAL is from TPXO10v2a and may not align exactly with newer grids
            ),
            "u": TPXODataset(
                filename=self.filenames["u"],
                grid_filename=self.filenames["grid"],
                location="u",
                var_names={"u_Re": "URe", "u_Im": "UIm"},
                use_dask=self.use_dask,
            ),
            "v": TPXODataset(
                filename=self.filenames["u"],
                grid_filename=self.filenames["grid"],
                location="v",
                var_names={"v_Re": "VRe", "v_Im": "VIm"},
                use_dask=self.use_dask,
            ),
        }

        omega = self.get_omega()

        for data in data_dict.values():
            data.select_constituents(self.ntides, omega)

        data_dict["omega"] = xr.DataArray(
            data=list(omega.values())[: self.ntides],
            dims="ntides",
            attrs={"long_name": "angular frequency", "units": "radians per second"},
        )

        object.__setattr__(self, "datasets", data_dict)

    def get_omega(self):
        """Retrieve angular frequencies (omega) for tidal constituents from the TPXO9.v2
        atlas. Confirmed to be the same as for TPXO10v2a, 2026-06-12.

        This method returns the angular frequencies (in radians per second) for 15 tidal constituents,
        sourced from the TPXO tidal model and defined in the OTPSnc `constit.h` file, see https://www.tpxo.net/otps.
        These values are essential for tidal modeling and analysis.

        Returns
        -------
        dict
            A dictionary where the keys are tidal constituent labels (str) and the values
            are their respective angular frequencies (float, in radians per second).
        """
        omega = {
            "m2": 1.405189e-04,  # Principal lunar semidiurnal
            "s2": 1.454441e-04,  # Principal solar semidiurnal
            "n2": 1.378797e-04,  # Larger lunar elliptic semidiurnal
            "k2": 1.458423e-04,  # Lunisolar semidiurnal
            "k1": 7.292117e-05,  # Lunar diurnal
            "o1": 6.759774e-05,  # Lunar diurnal
            "p1": 7.252295e-05,  # Solar diurnal
            "q1": 6.495854e-05,  # Larger lunar elliptic diurnal
            "mm": 0.026392e-04,  # Lunar monthly
            "mf": 0.053234e-04,  # Lunar fortnightly
            "m4": 2.810377e-04,  # Shallow water overtide of M2
            "mn4": 2.783984e-04,  # Shallow water quarter diurnal
            "ms4": 2.859630e-04,  # Shallow water quarter diurnal
            "2n2": 1.352405e-04,  # Shallow water semidiurnal
            "s1": 7.2722e-05,  # Solar diurnal
        }
        return omega

    def compute_equilibrium_tide(self, lon, lat):
        """Compute equilibrium tide for given longitudes and latitudes.

        Parameters
        ----------
        lon : xr.DataArray
            Longitudes in degrees.
        lat : xr.DataArray
            Latitudes in degrees.

        Returns
        -------
        tpc : xr.DataArray
            Equilibrium tide complex amplitude.

        Notes
        -----
        This method calculates the equilibrium tide complex amplitude for specified
        longitudes and latitudes, considering 15 tidal constituents and their corresponding
        amplitudes and elasticity factors. The order of the tidal constituents corresponds
        to the order in `self.get_omega()`, which must remain consistent for future use.

        The tidal constituents are categorized as follows:
        - **2**: Semidiurnal
        - **1**: Diurnal
        - **0**: Long-period

        The amplitudes and elasticity factors are sourced from the `constit.h` file in the OTPSnc package.
        """
        # Amplitudes for 15 tidal constituents (from variable amp_d in constit.h of OTPSnc package)
        A = xr.DataArray(
            data=np.array(
                [
                    0.242334,  # M2
                    0.112743,  # S2
                    0.046397,  # N2
                    0.030684,  # K2
                    0.141565,  # K1
                    0.100661,  # O1
                    0.046848,  # P1
                    0.019273,  # Q1
                    0.022191,  # Mm
                    0.042041,  # Mf
                    0.0,  # M4
                    0.0,  # Mn4
                    0.0,  # Ms4
                    0.006141,  # 2n2
                    0.000764,  # S1
                ]
            ),
            dims="ntides",
        )

        # Elasticity factors for 15 tidal constituents (from variable alpha_d in constit.h of OTPSnc package)
        B = xr.DataArray(
            data=np.array(
                [
                    0.693,  # M2
                    0.693,  # S2
                    0.693,  # N2
                    0.693,  # K2
                    0.736,  # K1
                    0.695,  # O1
                    0.706,  # P1
                    0.695,  # Q1
                    0.693,  # Mm
                    0.693,  # Mf
                    0.693,  # M4
                    0.693,  # Mn4
                    0.693,  # Ms4
                    0.693,  # 2n2
                    0.693,  # S1
                ]
            ),
            dims="ntides",
        )

        # Tidal type (from variable ispec_d in constit.h of OTPSnc package)
        # types: 2 = semidiurnal, 1 = diurnal, 0 = long-term
        ityp = xr.DataArray(
            data=np.array(
                [
                    2,  # M2
                    2,  # S2
                    2,  # N2
                    2,  # K2
                    1,  # K1
                    1,  # O1
                    1,  # P1
                    1,  # Q1
                    0,  # Mm
                    0,  # Mf
                    0,  # M4
                    0,  # Mn4
                    0,  # Ms4
                    2,  # 2n2
                    1,  # S1
                ]
            ),
            dims="ntides",
        )

        d2r = np.pi / 180
        coslat2 = np.cos(d2r * lat) ** 2
        sin2lat = np.sin(2 * d2r * lat)

        p_amp = (
            xr.where(ityp == 2, 1, 0) * A * B * coslat2  # semidiurnal
            + xr.where(ityp == 1, 1, 0) * A * B * sin2lat  # diurnal
            + xr.where(ityp == 0, 1, 0) * A * B * (0.5 - 1.5 * coslat2)  # long-term
        )
        p_pha = (
            xr.where(ityp == 2, 1, 0) * (-2 * lon * d2r)  # semidiurnal
            + xr.where(ityp == 1, 1, 0) * (-lon * d2r)  # diurnal
            + xr.where(ityp == 0, 1, 0) * xr.zeros_like(lon)  # long-term
        )

        tpc = p_amp * np.exp(-1j * p_pha)
        tpc = tpc.isel(ntides=slice(None, self.ntides))

        return tpc

    def egbert_correction(self, date):
        """Correct phases and amplitudes for real-time runs using parts of the post-
        processing code from Egbert's & Erofeeva's (OSU) TPXO model.

        Parameters
        ----------
        date : datetime.datetime
            The date and time for which corrections are to be applied.

        Returns
        -------
        pf : xr.DataArray
            Amplitude scaling factor for each of the 15 tidal constituents.
        pu : xr.DataArray
            Phase correction [radians] for each of the 15 tidal constituents.
        aa : xr.DataArray
            Astronomical arguments [radians] associated with the corrections.

        Notes
        -----
        The order of the tidal constituents corresponds
        to the order in `self.get_omega()`, which must remain consistent for future use.

        References
        ----------
        - Egbert, G.D., and S.Y. Erofeeva. "Efficient inverse modeling of barotropic ocean
          tides." Journal of Atmospheric and Oceanic Technology 19, no. 2 (2002): 183-204.
        """
        year = date.year
        month = date.month
        day = date.day
        hour = date.hour
        minute = date.minute
        second = date.second

        rad = np.pi / 180.0
        deg = 180.0 / np.pi
        mjd = modified_julian_days(year, month, day)
        tstart = mjd + hour / 24 + minute / (60 * 24) + second / (60 * 60 * 24)

        # Determine nodal corrections pu & pf : these expressions are valid for period 1990-2010 (Cartwright 1990).
        # Reset time origin for astronomical arguments to 4th of May 1860:
        timetemp = tstart - 51544.4993

        # mean longitude of lunar perigee
        P = 83.3535 + 0.11140353 * timetemp
        P = np.mod(P, 360.0)
        if P < 0:
            P = +360
        P *= rad

        # mean longitude of ascending lunar node
        N = 125.0445 - 0.05295377 * timetemp
        N = np.mod(N, 360.0)
        if N < 0:
            N = +360
        N *= rad

        sinn = np.sin(N)
        cosn = np.cos(N)
        sin2n = np.sin(2 * N)
        cos2n = np.cos(2 * N)
        sin3n = np.sin(3 * N)

        pftmp = np.sqrt(
            (1 - 0.03731 * cosn + 0.00052 * cos2n) ** 2
            + (0.03731 * sinn - 0.00052 * sin2n) ** 2
        )

        pf = np.zeros(15)
        pf[0] = pftmp  # M2
        pf[1] = 1.0  # S2
        pf[2] = pftmp  # N2
        pf[3] = np.sqrt(
            (1 + 0.2852 * cosn + 0.0324 * cos2n) ** 2
            + (0.3108 * sinn + 0.0324 * sin2n) ** 2
        )  # K2
        pf[4] = np.sqrt(
            (1 + 0.1158 * cosn - 0.0029 * cos2n) ** 2
            + (0.1554 * sinn - 0.0029 * sin2n) ** 2
        )  # K1
        pf[5] = np.sqrt(
            (1 + 0.189 * cosn - 0.0058 * cos2n) ** 2
            + (0.189 * sinn - 0.0058 * sin2n) ** 2
        )  # O1
        pf[6] = 1.0  # P1
        pf[7] = np.sqrt((1 + 0.188 * cosn) ** 2 + (0.188 * sinn) ** 2)  # Q1
        pf[8] = 1.0 - 0.130 * cosn  # Mm
        pf[9] = 1.043 + 0.414 * cosn  # Mf
        pf[10] = pftmp**2  # M4
        pf[11] = pftmp**2  # Mn4
        pf[12] = pftmp**2  # Ms4
        pf[13] = pftmp  # 2n2
        pf[14] = 1.0  # S1
        pf = xr.DataArray(pf, dims="ntides")

        putmp = (
            np.arctan(
                (-0.03731 * sinn + 0.00052 * sin2n)
                / (1.0 - 0.03731 * cosn + 0.00052 * cos2n)
            )
            * deg
        )

        pu = np.zeros(15)
        pu[0] = putmp  # M2
        pu[1] = 0.0  # S2
        pu[2] = putmp  # N2
        pu[3] = (
            np.arctan(
                -(0.3108 * sinn + 0.0324 * sin2n)
                / (1.0 + 0.2852 * cosn + 0.0324 * cos2n)
            )
            * deg
        )  # K2
        pu[4] = (
            np.arctan(
                (-0.1554 * sinn + 0.0029 * sin2n)
                / (1.0 + 0.1158 * cosn - 0.0029 * cos2n)
            )
            * deg
        )  # K1
        pu[5] = 10.8 * sinn - 1.3 * sin2n + 0.2 * sin3n  # O1
        pu[6] = 0.0  # P1
        pu[7] = np.arctan(0.189 * sinn / (1.0 + 0.189 * cosn)) * deg  # Q1
        pu[8] = 0.0  # Mm
        pu[9] = -23.7 * sinn + 2.7 * sin2n - 0.4 * sin3n  # Mf
        pu[10] = putmp * 2.0  # M4
        pu[11] = putmp * 2.0  # Mn4
        pu[12] = putmp  # Ms4
        pu[13] = putmp  # 2n2
        pu[14] = 0.0  # S1
        pu = xr.DataArray(pu, dims="ntides")
        # convert from degrees to radians
        pu = pu * rad

        aa = xr.DataArray(
            data=np.array(
                [
                    1.731557546,  # M2
                    0.0,  # S2
                    6.050721243,  # N2
                    3.487600001,  # K2
                    0.173003674,  # K1
                    1.558553872,  # O1
                    6.110181633,  # P1
                    5.877717569,  # Q1
                    1.964021610,  # Mm
                    1.756042456,  # Mf
                    3.463115091,  # M4
                    1.499093481,  # Mn4
                    1.731557546,  # Ms4
                    4.086699633,  # 2n2
                    0.0,  # S1
                ]
            ),
            dims="ntides",
        )
        pf = pf.isel(ntides=slice(None, self.ntides))
        pu = pu.isel(ntides=slice(None, self.ntides))
        aa = aa.isel(ntides=slice(None, self.ntides))

        return pf, pu, aa

    def correct_tides(self, model_reference_date):
        """Apply tidal corrections to the dataset. This method corrects the dataset for
        equilibrium tides, self-attraction and loading (SAL) effects, and adjusts phases
        and amplitudes of tidal elevations and transports using Egbert's correction.

        Parameters
        ----------
        model_reference_date : datetime
            The reference date for the ROMS simulation.

        Returns
        -------
        None
            The dataset is modified in-place with corrected real and imaginary components for ssh, u, v, and the
            potential field ('pot_Re', 'pot_Im').
        """
        datasets = self.datasets
        omega = self.datasets["omega"].isel(ntides=slice(None, self.ntides))

        # Get equilibrium tides
        lon = datasets["sal"].ds[datasets["sal"].dim_names["longitude"]]
        lat = datasets["sal"].ds[datasets["sal"].dim_names["latitude"]]
        tpc = self.compute_equilibrium_tide(lon, lat)

        # Correct for SAL
        tsc = (
            datasets["sal"].ds[datasets["sal"].var_names["sal_Re"]]
            + 1j * datasets["sal"].ds[datasets["sal"].var_names["sal_Im"]]
        )
        tpc = tpc + tsc

        # Elevations and transports
        thc = (
            datasets["h"].ds[datasets["h"].var_names["ssh_Re"]]
            + 1j * datasets["h"].ds[datasets["h"].var_names["ssh_Im"]]
        )
        tuc = (
            datasets["u"].ds[datasets["u"].var_names["u_Re"]]
            + 1j * datasets["u"].ds[datasets["u"].var_names["u_Im"]]
        )
        tvc = (
            datasets["v"].ds[datasets["v"].var_names["v_Re"]]
            + 1j * datasets["v"].ds[datasets["v"].var_names["v_Im"]]
        )

        # Apply correction for phases and amplitudes
        pf, pu, aa = self.egbert_correction(model_reference_date)

        dt = (model_reference_date - self.reference_date).days * 3600 * 24

        thc = pf * thc * np.exp(1j * (omega * dt + pu + aa))
        tuc = pf * tuc * np.exp(1j * (omega * dt + pu + aa))
        tvc = pf * tvc * np.exp(1j * (omega * dt + pu + aa))
        tpc = pf * tpc * np.exp(1j * (omega * dt + pu + aa))

        datasets["h"].ds[datasets["h"].var_names["ssh_Re"]] = thc.real
        datasets["h"].ds[datasets["h"].var_names["ssh_Im"]] = thc.imag
        datasets["u"].ds[datasets["u"].var_names["u_Re"]] = tuc.real
        datasets["u"].ds[datasets["u"].var_names["u_Im"]] = tuc.imag
        datasets["v"].ds[datasets["v"].var_names["v_Re"]] = tvc.real
        datasets["v"].ds[datasets["v"].var_names["v_Im"]] = tvc.imag
        datasets["sal"].ds["pot_Re"] = tpc.real
        datasets["sal"].ds["pot_Im"] = tpc.imag

        object.__setattr__(self, "datasets", datasets)

        # Update var_names dictionary
        var_names = {
            **datasets["sal"].var_names,
            "pot_Re": "pot_Re",
            "pot_Im": "pot_Im",
        }
        var_names.pop("sal_Re", None)  # Remove "sal_Re" if it exists
        var_names.pop("sal_Im", None)  # Remove "sal_Im" if it exists
        object.__setattr__(self.datasets["sal"], "var_names", var_names)


def modified_julian_days(year, month, day, hour=0):
    """Calculate the Modified Julian Day (MJD) for a given date and time.

    The Modified Julian Day (MJD) is a modified Julian day count starting from
    November 17, 1858 AD. It is commonly used in astronomy and geodesy.

    Parameters
    ----------
    year : int
        The year.
    month : int
        The month (1-12).
    day : int
        The day of the month.
    hour : float, optional
        The hour of the day as a fractional number (0 to 23.999...). Default is 0.

    Returns
    -------
    mjd : float
        The Modified Julian Day (MJD) corresponding to the input date and time.

    Notes
    -----
    The algorithm assumes that the input date (year, month, day) is within the
    Gregorian calendar, i.e., after October 15, 1582. Negative MJD values are
    allowed for dates before November 17, 1858.

    References
    ----------
    - Wikipedia article on Julian Day: https://en.wikipedia.org/wiki/Julian_day
    - Wikipedia article on Modified Julian Day: https://en.wikipedia.org/wiki/Modified_Julian_day

    Examples
    --------
    >>> modified_julian_days(2024, 5, 20, 12)
    58814.0
    >>> modified_julian_days(1858, 11, 17)
    0.0
    >>> modified_julian_days(1582, 10, 4)
    -141428.5
    """
    if month < 3:
        year -= 1
        month += 12

    A = year // 100
    B = A // 4
    C = 2 - A + B
    E = int(365.25 * (year + 4716))
    F = int(30.6001 * (month + 1))
    jd = C + day + hour / 24 + E + F - 1524.5
    mjd = jd - 2400000.5

    return mjd


def _concatenate_longitudes(
    ds: xr.Dataset,
    dim_names: Mapping[str, str],
    end: TConcatEndTypes,
    use_dask: bool = False,
) -> xr.Dataset:
    """
    Extend the longitude dimension to handle global grids that cross
    the 0/360-degree or -180/180-degree boundary.

    Wraps data from the opposite side of the globe using
    :func:`xarray.Dataset.pad` with ``mode="wrap"``, then assigns the
    correct shifted longitude coordinates.  Only the longitude dimension
    is padded; all other dimensions and variables are left unchanged.

    Parameters
    ----------
    ds : xr.Dataset
        Input xarray Dataset to be extended.
    dim_names : Mapping[str, str]
        Dictionary or mapping containing dimension names. Must include "longitude".
    end : str
        Specifies which side(s) to extend:
        - "lower": extend by subtracting 360 degrees (prepend wrapped data).
        - "upper": extend by adding 360 degrees (append wrapped data).
        - "both": extend on both sides.
    use_dask : bool, default False
        Accepted for backward compatibility; no longer causes eager rechunking.
        Rechunking should be applied by the caller after longitude selection so it
        operates on the small regional subset rather than the full global dataset.

    Returns
    -------
    xr.Dataset
        Dataset with longitude dimension extended and data variables wrapped.

    Notes
    -----
    Data variables that do not contain the longitude dimension are left
    unchanged by :func:`xarray.Dataset.pad`.
    """
    lon_name = dim_names["longitude"]
    lon = ds[lon_name]
    n = lon.sizes[lon_name]

    match end:
        case "lower":
            pad_width = (n, 0)
            lon_new = xr.concat([lon - 360, lon], dim=lon_name)
        case "upper":
            pad_width = (0, n)
            lon_new = xr.concat([lon, lon + 360], dim=lon_name)
        case "both":
            pad_width = (n, n)
            lon_new = xr.concat([lon - 360, lon, lon + 360], dim=lon_name)
        case _:
            raise ValueError(f"Invalid `end` value: {end}")

    ds_extended = ds.pad({lon_name: pad_width}, mode="wrap")
    ds_extended = ds_extended.assign_coords({lon_name: lon_new.values})

    return ds_extended


def choose_subdomain(
    ds: xr.Dataset,
    dim_names: Mapping[str, str],
    resolution: float,
    is_global: bool,
    target_coords: Mapping[str, Any],
    buffer_points: int = DEFAULT_NR_BUFFER_POINTS,
    use_dask: bool = False,
    unchunk_lateral_dims: bool = False,
) -> xr.Dataset:
    """
    Select a subdomain from an xarray Dataset based on target coordinates,
    with optional buffer points and global longitude handling.

    Parameters
    ----------
    ds : xr.Dataset
        The full xarray Dataset to subset.
    dim_names : Mapping[str, str]
        Dictionary mapping logical dimension names to dataset dimension names.
        Example: {"latitude": "latitude", "longitude": "longitude"}.
    resolution : float
        Spatial resolution of the dataset, used to compute buffer margin.
    is_global : bool
        Whether the dataset covers global longitude (affects concatenation logic).
    target_coords : Mapping[str, Any]
        Dictionary containing target latitude and longitude coordinates.
        Expected keys: "lat", "lon", and "straddle" (boolean for crossing 180°).
    buffer_points : int, default 20
        Number of grid points to extend beyond the target coordinates.
    use_dask: bool, optional
        Accepted for backward compatibility; no longer used internally. Rechunking
        is deferred to the caller via ``unchunk_lateral_dims``. Defaults to False.
    unchunk_lateral_dims : bool
            Optionally set the dask chunking of the dataset to tell dask that full (non-time)
            dimensions are required for subsequent operations. Defaults to False.
    Returns
    -------
    xr.Dataset
        Subset of the input Dataset covering the requested coordinates plus buffer.

    Raises
    ------
    ValueError
        If the selected latitude or longitude range does not intersect the dataset.
    """
    lat_min = target_coords["lat"].min().values
    lat_max = target_coords["lat"].max().values
    lon_min = target_coords["lon"].min().values
    lon_max = target_coords["lon"].max().values

    margin = resolution * buffer_points

    # Select the subdomain in latitude direction (so that we have to concatenate fewer latitudes below if concatenation is necessary)
    subdomain = ds.sel(
        **{
            dim_names["latitude"]: slice(lat_min - margin, lat_max + margin),
        }
    )
    lon = subdomain[dim_names["longitude"]]

    if is_global:
        concats = []
        # Concatenate only if necessary
        if lon_max + margin > lon.max():
            # See if shifting by +360 degrees helps
            if (lon_min - margin > (lon + 360).min()) and (
                lon_max + margin < (lon + 360).max()
            ):
                subdomain[dim_names["longitude"]] = lon + 360
                lon = subdomain[dim_names["longitude"]]
            else:
                concats.append("upper")
        if lon_min - margin < lon.min():
            # See if shifting by -360 degrees helps
            if (lon_min - margin > (lon - 360).min()) and (
                lon_max + margin < (lon - 360).max()
            ):
                subdomain[dim_names["longitude"]] = lon - 360
                lon = subdomain[dim_names["longitude"]]
            else:
                concats.append("lower")

        if concats:
            end = "both" if len(concats) == 2 else concats[0]
            end = cast(TConcatEndTypes, end)
            subdomain = _concatenate_longitudes(
                subdomain, dim_names=dim_names, end=end, use_dask=use_dask
            )
            lon = subdomain[dim_names["longitude"]]

    else:
        # Adjust longitude range if needed to match the expected range
        if not target_coords["straddle"]:
            if lon.min() < -180:
                if lon_max + margin > 0:
                    lon_min -= 360
                    lon_max -= 360
            elif lon.min() < 0:
                if lon_max + margin > 180:
                    lon_min -= 360
                    lon_max -= 360

        if target_coords["straddle"]:
            if lon.max() > 360:
                if lon_min - margin < 180:
                    lon_min += 360
                    lon_max += 360
            elif lon.max() > 180:
                if lon_min - margin < 0:
                    lon_min += 360
                    lon_max += 360

    # Select the subdomain in longitude direction
    subdomain = subdomain.sel(
        **{
            dim_names["longitude"]: slice(lon_min - margin, lon_max + margin),
        }
    )
    # Check if the selected subdomain has zero dimensions in latitude or longitude
    if (
        dim_names["latitude"] not in subdomain
        or subdomain[dim_names["latitude"]].size == 0
    ):
        raise ValueError("Selected latitude range does not intersect with dataset.")

    if (
        dim_names["longitude"] not in subdomain
        or subdomain[dim_names["longitude"]].size == 0
    ):
        raise ValueError("Selected longitude range does not intersect with dataset.")

    # Adjust longitudes to expected range if needed
    lon = subdomain[dim_names["longitude"]]
    if target_coords["straddle"]:
        subdomain[dim_names["longitude"]] = xr.where(lon > 180, lon - 360, lon)
    else:
        subdomain[dim_names["longitude"]] = xr.where(lon < 0, lon + 360, lon)

    # if subsequent operations require this entire chunk, and dask if currently used,
    # reset the chunking to load the rest of the dataset
    if unchunk_lateral_dims and dataset_using_dask(subdomain):
        subdomain = unchunk_dask(subdomain, dict(dim_names))

    return subdomain


def get_glorys_bounds(
    grid: Grid,
    glorys_grid_path: Path | str | None = None,
) -> dict[str, float]:
    """
    Compute the latitude/longitude bounds of a GLORYS spatial subset
    that fully covers the given ROMS grid (with margin for regridding).

    Parameters
    ----------
    grid : Grid
        The grid object.
    glorys_grid_path : str, optional
        Path to the GLORYS global grid file. If None, defaults to
        "<repo_root>/data/grids/GLORYS_global_grid.nc".

    Returns
    -------
    dict[str, float]
        Dictionary containing the bounding box values:

        - `"minimum_latitude"` : float
        - `"maximum_latitude"` : float
        - `"minimum_longitude"` : float
        - `"maximum_longitude"` : float

    Notes
    -----
    - The resolution is estimated as the mean of latitude and longitude spacing.
    """
    if glorys_grid_path is None:
        glorys_grid_path = GLORYS_GLOBAL_GRID_PATH

    ds = xr.open_dataset(glorys_grid_path)

    # Estimate grid resolution (mean spacing in degrees)
    res_lat = ds.latitude.diff("latitude").mean()
    res_lon = ds.longitude.diff("longitude").mean()
    resolution = (res_lat + res_lon) / 2

    # Extract target grid coordinates
    target_coords = get_target_coords(grid)

    # Select subdomain with margin
    ds_subset = choose_subdomain(
        ds=ds,
        dim_names={"latitude": "latitude", "longitude": "longitude"},
        resolution=resolution,
        is_global=True,
        target_coords=target_coords,
        buffer_points=DEFAULT_NR_BUFFER_POINTS + 1,
    )

    # Compute bounds
    return {
        "minimum_latitude": float(ds_subset.latitude.min()),
        "maximum_latitude": float(ds_subset.latitude.max()),
        "minimum_longitude": float(ds_subset.longitude.min()),
        "maximum_longitude": float(ds_subset.longitude.max()),
    }
