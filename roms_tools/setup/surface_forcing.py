import importlib.metadata
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from roms_tools import Grid
from roms_tools.constants import Convention, validate_convention
from roms_tools.datasets.curvilinear_datasets import (
    DEFAULT_CONUS404_PATH,
    CONUS404Dataset,
    CurvilinearDataset,
)
from roms_tools.datasets.lat_lon_datasets import (
    CESMBGCSurfaceForcingDataset,
    ERA5Correction,
    GLORYSRestoringSurfaceDataset,
    LatLonDataset,
    MBLco2Dataset,
    SODARestoringSurfaceDataset,
    UnifiedBGCSurfaceDataset,
    UnifiedRestoringSurfaceDataset,
    WOARestoringSurfaceDataset,
    resolve_era5_source,
)
from roms_tools.datasets.utils import relative_humidity_from_specific_humidity
from roms_tools.plot import plot
from roms_tools.processing_methods import (
    RegridConfig,
    _xesmf_available,
)
from roms_tools.regrid import (
    LateralRegridFromROMS,
    build_lateral_regridder,
    select_source_mask,
)
from roms_tools.setup.utils import (
    RECIPE_ATTR,
    RawDataSource,
    add_time_info_to_ds,
    apply_scipy_fallback_fill,
    apply_source_prefill,
    check_source_coverage,
    compute_missing_surface_bgc_variables,
    drop_source_encoding_attrs,
    fill_nans_over_land,
    from_yaml,
    get_target_coords,
    get_variable_metadata,
    group_dataset,
    min_dist_to_land,
    nan_check,
    set_myroms_time,
    substitute_nans_by_fillvalue,
    to_dict,
    write_to_yaml,
    yaml_text,
)
from roms_tools.utils import (
    DEFAULT_NETCDF_FORMAT,
    NetCDFFormat,
    interpolate_from_climatology,
    rotate_velocities,
    save_datasets,
    transpose_dimensions,
)

# Number of forcing time steps per block when interpolating the radiation-correction
# climatology onto the forcing time axis. Keeps the interpolated time axis chunked so
# long records don't build one giant task and slicing a few steps stays cheap. Larger
# values mean fewer, bigger dask tasks; smaller values mean cheaper per-slice reads.
_DEFAULT_CLIMATOLOGY_TIME_CHUNK = 100

DEFAULT_MBL_co2_PATH = (
    "https://gml.noaa.gov/ccgg/mbl/tmp/co2_GHGreference.1785677502_surface.txt"
)

DEFAULT_SODA_PATH = "https://www.ncei.noaa.gov/data/oceans/archive/arc0160/0220059/6.6/data/0-data/OceanSODA_ETHZ-v2025.OCADS.01-1982-2024.nc"


@dataclass(kw_only=True)
class SurfaceForcing:
    """Represents surface forcing input data for ROMS.

    Parameters
    ----------
    grid : Grid
        Object representing the grid information.
    start_time : datetime, optional
        The start time of the desired surface forcing data. This time is used to filter the dataset
        to include only records on or after this time, with a single record at or before this time.
        If no time filtering is desired, set it to None. Default is None.
    end_time : datetime, optional
        The end time of the desired surface forcing data. This time is used to filter the dataset
        to include only records on or before this time, with a single record at or after this time.
        If no time filtering is desired, set it to None. Default is None.
    source : RawDataSource
        Dictionary specifying the source of the surface forcing data. Keys include:

          - "name" (str): Name of the data source. The valid names depend on
            ``type``:

            - ``"physics"``: "ERA5" (global, ~28 km) or "CONUS404" (North America
              only, 4 km; see Notes).
            - ``"bgc"``: "CESM_REGRIDDED", "UNIFIED" or "MBL_co2".
            - ``"restoring"``: "WOA", "UNIFIED" or "GLORYS" for
              ``restoring_forces=["sss"]``, and "SODA" for ``restoring_forces=["sDIC", "sALK"]``.

          - "path" (optional; Union[str, Path, List[Union[str, Path]]]): Path(s) to the raw data file(s). Accepted formats:

            - A single string (supports wildcards),
            - A single Path object,
            - A list of strings or Path objects.

            Required, except for these sources, which use a default when it is
            omitted:

            - "ERA5": streamed from the ARCO ERA5 archive on Google Cloud (as it
              is when ``path`` is the ARCO URL).
            - "CONUS404": streamed from the USGS/OSN zarr store.
            - "MBL_co2": the NOAA GML Marine Boundary Layer reference, read from
              its URL.
            - "SODA": the OceanSODA-ETHZ v2025 file, read from NCEI.

          - "climatology" (bool): Indicates if the data is climatology data. Defaults to False.
            Must be False for "GLORYS".
          - "time_resolution" (str, optional): Only for ``"GLORYS"`` restoring, whose
            ``path`` must point to daily GLORYS files. ``"monthly"`` (default) uses
            calendar-month means of the daily records, stamped at the midpoint of
            each month. A first or last month keeps its days as daily records
            when the files do not cover it completely (e.g. files staged only for
            the run window plus a day), or when its mid-month record would not
            reach a padded ``start_time`` or ``end_time``; the records read must
            be consecutive days, with no gaps or repeated dates.
            ``"daily"`` uses the daily records as they are.

    type : str
        Specifies the type of forcing data. Options are:

          - "physics": for physical atmospheric forcing.
          - "bgc": for biogeochemical forcing.
          - "restoring": for restoring forces.

    correct_radiation : bool
        Whether to correct shortwave and longwave radiation. Default is True. Only
        supported for ERA5; must be ``False`` for ``"CONUS404"``.

    wind_dropoff : bool, optional
        Whether to apply a coastal wind speed reduction to mimic nearshore wind drop-off.
        This applies an exponential decay to wind magnitude near the coast, based on
        a 12.5 km e-folding scale, with up to 40% reduction at the coastline. Default is False.

    restoring_forces : list[str], optional
        Specifies which variables to apply restoring forces to. Sea surface salinity, DIC and alkalinity are supported:
        ```['sss', 'sDIC', 'sALK']```.

    coarse_grid_mode : str, optional
        Specifies whether to interpolate onto grid coarsened by a factor of two. Options are:

          - "auto" (default): Automatically decide based on the comparison of source and target spatial resolutions.
          - "always": Always interpolate onto the coarse grid.
          - "never": Never use the coarse grid; interpolate onto the fine grid instead.

    model_reference_date : datetime, optional
        Reference date for the model. Default is January 1, 2000.
    use_dask: bool, optional
        Indicates whether to use dask for processing. If True, data is processed with dask; if False, data is processed eagerly. Defaults to False.
    chunks : dict[str, int], optional
        Dictionary specifying chunk sizes for dask dimensions, e.g., ``{"latitude": 100, "longitude": 100}``.
        If provided, these chunks override the default chunking scheme when ``use_dask=True``.
        Defaults to None (default chunking is used).
    initial_slice_bounds : dict, optional
        Optional horizontal subset to apply when loading with dask. Only Geographic bounds are supported:
         ``{"latitude": (min_lat, max_lat), "longitude": (min_lon, max_lon)}`` in degrees. The
         bounds are applied to the dataset before reading the underlying datasets to reduce memory usage.
    bypass_validation: bool, optional
        Indicates whether to skip validation checks in the processed data. When set to True,
        the validation process that ensures no NaN values exist at wet points
        in the processed dataset is bypassed. Defaults to False. Has no effect for
        CONUS404, whose output keeps NaN outside its footprint (see Notes).
    convention : {"ucla", "myroms"}, optional
        ROMS version the surface forcing is written for. ``"myroms"`` writes the names,
        units and time attributes read by myroms (https://www.myroms.org): ``Uwind``,
        ``Vwind``, ``Qair`` (relative humidity in percent), ``rain`` (kg m-2 s-1),
        ``lwrad_down`` (downward longwave radiation, which needs ``LONGWAVE_OUT``) and,
        for restoring, ``SSS``. Air pressure ``Pair`` is written from ERA5 sea level pressure in
        millibar, so the ERA5 source must contain it (``msl``, or
        ``mean_sea_level_pressure`` in the ARCO archive). Only ``"physics"`` and
        ``"sss"`` restoring are supported, without the coarse grid. Defaults to
        ``"ucla"``.


    Notes
    -----
    **CONUS404** is regional. ROMS grid points outside its footprint are written
    as NaN, and the output carries ``nan_outside_source_footprint="True"``; a
    warning says how many points are affected, and a grid entirely outside the
    footprint is an error. ROMS cannot run on NaN forcing, so use a grid inside
    the footprint, or fill those points from a global product such as ERA5 with
    :func:`~roms_tools.blend_surface_forcing` (see **Combining sources** below)
    before running. CONUS404 needs xESMF and ``correct_radiation=False``. Its
    footprint, radiation precision and fields are described in
    :class:`~roms_tools.datasets.curvilinear_datasets.CONUS404Dataset`.

    **Combining sources.** A regional source such as CONUS404 leaves ``NaN`` in the
    output wherever the target grid lies outside its footprint (see above). To fill
    those points from a global source, optionally with a smooth transition, build a
    second ``SurfaceForcing`` (e.g. ERA5) on the same grid, for the same times and
    with the same explicit ``coarse_grid_mode``, and combine the two with
    :func:`~roms_tools.blend_surface_forcing`; write
    the result with
    :func:`~roms_tools.save_blended_surface_forcing`.

    Examples
    --------
    >>> surface_forcing = SurfaceForcing(
    ...     grid=grid,
    ...     start_time=datetime(2000, 1, 1),
    ...     end_time=datetime(2000, 1, 2),
    ...     source={"name": "ERA5", "path": "era5_data.nc"},
    ...     type="physics",
    ...     correct_radiation=True,
    ... )
    """

    grid: Grid
    """Object representing the grid information."""
    start_time: datetime | None = None
    """The start time of the desired surface forcing data."""
    end_time: datetime | None = None
    """The end time of the desired surface forcing data."""
    source: RawDataSource
    """Dictionary specifying the source of the surface forcing data."""
    type: str = "physics"
    """Specifies the type of forcing data ("physics", "bgc", "restoring")."""
    correct_radiation: bool = True
    """Whether to correct shortwave and longwave radiation."""
    wind_dropoff: bool = False
    """Whether to apply a coastal wind speed reduction to mimic nearshore wind drop-
    off."""
    restoring_forces: list[str] | None = None
    """The variables to create the restoring forces for."""
    coarse_grid_mode: str = "auto"
    """Specifies whether to interpolate onto grid coarsened by a factor of two."""
    model_reference_date: datetime = datetime(2000, 1, 1)
    """Reference date for the model."""
    use_dask: bool = False
    """Whether to use dask for processing."""
    chunks: dict[str, int] | None = None
    """Dask chunk sizes for lat/lon surface-forcing sources; default None."""
    initial_slice_bounds: dict[str, tuple[int | float, int | float]] | None = None
    """Optional initial bounding slice when loading source data (Dask); see dataset classes."""
    bypass_validation: bool = False
    """Whether to skip validation checks in the processed data."""
    start_time_pad: bool = True
    """If True (default), include one dataset record before start_time so ROMS can
    interpolate at the exact simulation start boundary. If False, select only records
    at or after start_time."""
    end_time_pad: bool = True
    """If True (default), include one dataset record after end_time so ROMS can
    interpolate at the exact simulation end boundary. If False, select only records
    at or before end_time."""
    regrid_method: str = "auto"
    """Horizontal regrid engine: ``"auto"`` (xESMF if installed, else scipy),
    ``"xesmf"``, or ``"scipy"``."""
    prefill: str | None = None
    """Source-side fill applied before regridding. ``None`` (default) applies no
    whole-domain fill: with xESMF the regrid is masked bilinear with inverse-distance
    destination extrapolation; without xESMF the source is nearest-neighbor pre-filled
    before scipy interpolation. Set to ``"2d_lateral_fill"`` (legacy AMG Poisson),
    ``"nearest_neighbor"``, ``"inverse_dist"``, ``"nearest_s2d"``, or ``"creep_fill"``
    to fill the whole-domain source first (the last three require xESMF)."""
    prefill_kwargs: dict | None = None
    """Method-specific keyword arguments for ``prefill`` (e.g. ``num_src_pnts`` /
    ``dist_exponent`` for ``"inverse_dist"``)."""
    extrap_method: str | None = None
    """xESMF destination extrapolation on the default no-prefill path; defaults to
    ``"inverse_dist"``. Ignored when a ``prefill`` is set or on the scipy path."""
    extrap_kwargs: dict | None = None
    """Method-specific keyword arguments for ``extrap_method``."""
    convention: Convention = "ucla"
    """ROMS version the surface forcing is written for."""

    ds: xr.Dataset = field(init=False, repr=False)
    """An xarray Dataset containing post-processed variables ready for input into
    ROMS."""
    use_coarse_grid: bool = field(init=False, repr=False)
    """Whether data is interpolated onto grid coarsened by factor 2."""

    def __post_init__(self):
        self._input_checks()
        # Resolve/validate the regrid engine + source-prefill + extrapolation options
        # once (mirrors BoundaryForcing); derived decisions are read off self._regrid.
        self._regrid = RegridConfig.from_options(
            prefill=self.prefill,
            prefill_kwargs=self.prefill_kwargs,
            regrid_method=self.regrid_method,
            extrap_method=self.extrap_method,
            extrap_kwargs=self.extrap_kwargs,
            xesmf_available=_xesmf_available(),
        )
        # Persist the resolved prefill as a plain string (or None) for the YAML round-trip.
        self.prefill = (
            None if self._regrid.prefill is None else str(self._regrid.prefill)
        )

        data = self._get_data_for(self.source)

        if self.coarse_grid_mode == "always":
            use_coarse_grid = True
        elif self.coarse_grid_mode == "never" or self.convention == "myroms":
            use_coarse_grid = False
        elif self.coarse_grid_mode == "auto":
            use_coarse_grid = self._determine_coarse_grid_usage(data)
        self.use_coarse_grid = use_coarse_grid

        if self.type == "bgc":
            if self.source["name"] == "MBL_co2":
                cppdefs_flags = set()
                cppdefs_flags.add("PCO2AIR_FORCING")
        elif self.type == "restoring":
            opt_file = "cppdefs.opt"
            cppdefs_flags = set()

            for var in self.restoring_forces:
                if var == "sss":
                    cppdefs_flags.add("SFLX_CORR")
                if var == "sDIC":
                    cppdefs_flags.add("CFLX_CORR")
                if var == "sALK":
                    cppdefs_flags.add("CFLX_CORR")

        grid_desc = "grid coarsened by factor 2" if use_coarse_grid else "fine grid"

        if self.convention == "ucla" and self.type in ["physics", "bgc"]:
            if self.type == "physics":
                nml_key, nml_group = "interp_bulk_frc", "SURF_FRC_SETTINGS"
            else:
                nml_key, nml_group = "interp_bgc_frc", "BGC_SETTINGS"
            nml_value = ".true." if use_coarse_grid else ".false."
            logging.info(
                "Data will be interpolated onto the %s. Remember to set "
                "`%s = %s` in the `&%s` group of your ROMS `namelist.nml` file.",
                grid_desc,
                nml_key,
                nml_value,
                nml_group,
            )
            if self.source["name"] == "MBL_co2":
                logging.info(
                    "Time-varying CO2 values being used."
                    "Remember to define the following flags in your `cppdefs.opt` file: %s`.",
                    cppdefs_flags,
                )
        elif self.convention == "ucla" and self.type == "restoring":
            logging.info(
                "Data will be interpolated onto the %s. "
                "Restoring data being created for %s. "
                "Remember to define the following flags in your `%s` file: %s`.",
                grid_desc,
                self.restoring_forces,
                opt_file,
                cppdefs_flags,
            )

        target_coords = get_target_coords(self.grid, self.use_coarse_grid)
        self.target_coords = target_coords

        processed_fields, applied_regrid = self._build_processed_fields(
            data, target_coords, self.source["name"]
        )

        # rotation of velocities
        if "uwnd" in processed_fields and "vwnd" in processed_fields:
            processed_fields["uwnd"], processed_fields["vwnd"] = rotate_velocities(
                processed_fields["uwnd"],
                processed_fields["vwnd"],
                target_coords["angle"],
            )

        if self.type == "physics":
            if self.wind_dropoff:
                (
                    processed_fields["uwnd"],
                    processed_fields["vwnd"],
                ) = self._apply_wind_correction(
                    processed_fields["uwnd"], processed_fields["vwnd"]
                )

        if self.type == "bgc" and self.source["name"] != "MBL_co2":
            processed_fields = compute_missing_surface_bgc_variables(processed_fields)

        # Reorder dimensions
        for var_name in processed_fields:
            processed_fields[var_name] = transpose_dimensions(
                processed_fields[var_name]
            )

        d_meta = get_variable_metadata()

        ds = self._write_into_dataset(processed_fields, data, d_meta, applied_regrid)

        # Shift radiation time for sources whose radiation is a backward-hourly
        # mean. Driven by the dataset class's `rad_time_offset` rather than the
        # source name, so a source with instantaneous radiation gets no shift.
        if self.type == "physics" and data.rad_time_offset:
            ds = self._apply_rad_time(ds, data.rad_time_offset)

        if data.nan_outside_footprint:
            # A regional source's NaNs outside its footprint mark where it has no
            # data; filling them with 0 would hide that. Such a source is instead
            # checked for time steps with no data at all.
            ds = ds.map(_raise_on_all_nan_time_steps, keep_attrs=True)
            ds.attrs["nan_outside_source_footprint"] = "True"
        else:
            if not self.bypass_validation:
                self._validate(ds)
            # substitute NaNs over land by a fill value to avoid blow-up of ROMS
            ds = self._fill_nans_over_land(ds)

        if self.convention == "myroms":
            ds = self._to_myroms(ds)

        self.ds = ds

    def _fill_nans_over_land(self, ds):
        """Fill NaN over land with 0, raising on NaN at a wet point.

        All surface variables sit at rho-points, so they share ``target_coords["mask"]``
        (the coarse mask in coarse-grid mode), as in ``_validate``. The check is skipped
        (plain fill) under ``bypass_validation``.
        """
        for var_name in ds.data_vars:
            if self.bypass_validation:
                ds[var_name] = substitute_nans_by_fillvalue(ds[var_name])
            else:
                ds[var_name] = fill_nans_over_land(
                    ds[var_name], self.target_coords["mask"], var_name
                )
        return ds

    def _normalize_source_dict(
        self, source: dict[str, Any], label: str = "source"
    ) -> dict[str, Any]:
        """Validate one source dict and fill in its defaults.

        Returns a new dict rather than mutating the one passed in, so the caller's
        dict -- and the YAML written from it -- is left as given.

        Parameters
        ----------
        source : RawDataSource
            The source dict to normalize.
        label : str
            Field name, used in error messages.

        Returns
        -------
        dict
            The normalized source dict.
        """
        if "name" not in source:
            raise ValueError(f"`{label}` must include a 'name'.")

        source = dict(source)
        if "path" not in source:
            if source["name"] == "ERA5":
                # ERA5's default path (the ARCO cloud archive) is applied
                # later, by `resolve_era5_source` in `_get_data_for`.
                source["path"] = None
            elif source["name"] == "CONUS404":
                # CONUS404's default path (the OSN zarr store) is applied later,
                # by `_get_data_for`, so an explicitly provided path round-trips
                # through `to_yaml` exactly as given.
                source["path"] = None
            elif source["name"] == "MBL_co2":
                logging.info(
                    "No path specified for MBL_co2 source; defaulting to the MBL dataset from GML, NOAA."
                )
                source["path"] = DEFAULT_MBL_co2_PATH
            elif source["name"] == "SODA":
                logging.info(
                    "No path specified for SODA source; defaulting to the OceanSODA-ETHZ v2025 dataset from NCEI, NOAA."
                )
                source["path"] = DEFAULT_SODA_PATH
            else:
                raise ValueError(f"`{label}` must include a 'path'.")

        # Set 'climatology' to False if not provided
        source["climatology"] = source.get("climatology", False)
        return source

    def _input_checks(self):
        # Check that start_time and end_time are both None or none of them is
        if (self.start_time is None) != (self.end_time is None):
            raise ValueError(
                "Both `start_time` and `end_time` must be provided together as datetime objects or both should be None."
            )

        # Trigger a warning if both are None
        if self.start_time is None and self.end_time is None:
            logging.warning(
                "Both `start_time` and `end_time` are None. No time filtering will be applied to the source data."
            )

        # Validate the 'type' parameter
        if self.type not in ["physics", "bgc", "restoring"]:
            raise ValueError("`type` must be either 'physics', 'bgc', or 'restoring'.")

        self.source = self._normalize_source_dict(self.source, label="source")

        # Validate 'coarse_grid_mode'
        valid_modes = ["auto", "always", "never"]
        if self.coarse_grid_mode not in valid_modes:
            raise ValueError(
                f"`coarse_grid_mode` must be one of {valid_modes}, but got '{self.coarse_grid_mode}'."
            )

        # Check if restoring variables are accepted
        if self.type == "restoring":
            if not self.restoring_forces:
                raise ValueError(
                    "When type='restoring', `restoring_forces` must be defined."
                )

            valid_vars = ["sss", "sDIC", "sALK"]
            for var in self.restoring_forces:
                if var not in valid_vars:
                    raise ValueError(
                        f"`restoring_forces` must be any of {valid_vars}, but got '{var}'."
                    )
            has_dic = "sDIC" in self.restoring_forces
            has_alk = "sALK" in self.restoring_forces
            has_sss = "sss" in self.restoring_forces

            if has_dic != has_alk:
                raise ValueError(
                    "'sDIC' and 'sALK' must both be present or both absent"
                )

            if has_dic and has_sss:
                raise ValueError(
                    "'sss' must be called separately from 'sDIC' and 'sALK'."
                )

        # The radiation correction is an ERA5-vs-observations ratio climatology
        # defined on the ERA5 0.25-degree lat/lon grid, and
        # `ERA5Correction.match_subdomain` selects by exact coordinate match --
        # which a curvilinear source cannot satisfy. (`_get_correction_data` would
        # also raise, but its message tells the user to switch to ERA5, which is
        # not the useful advice here.)
        if self.type == "physics" and self.source["name"] == "CONUS404":
            if self.correct_radiation:
                raise ValueError(
                    "`correct_radiation=True` is not supported for the CONUS404 "
                    "source: the ERA5 correction climatology is defined on the "
                    "ERA5 lat/lon grid and is matched by exact coordinate value, "
                    "which a curvilinear source cannot satisfy. Set "
                    "`correct_radiation=False`."
                )
            if self.source["climatology"]:
                raise ValueError(
                    "CONUS404 provides hourly time-varying data; "
                    "'climatology' must be 'False'."
                )

        # Check that climatology is false for t-varying co2
        if self.type == "bgc" and self.source["name"] == "MBL_co2":
            if self.source["climatology"]:
                raise ValueError(
                    "When 'name' is 'MBL_co2', time-varying xco2 data is expected. 'climatology' must be 'False'"
                )

        if "time_resolution" in self.source and self.source["name"] != "GLORYS":
            raise ValueError(
                '`source["time_resolution"]` is only valid for the "GLORYS" source, '
                f'but the source is "{self.source["name"]}".'
            )
        # `climatology` and the `time_resolution` value are validated by
        # `GLORYSRestoringSurfaceDataset` itself, before any data is read.
        if (
            self.type == "restoring"
            and self.source["name"] == "GLORYS"
            and self.restoring_forces != ["sss"]
        ):
            raise ValueError(
                "When 'name' is \"GLORYS\", `restoring_forces` must be "
                f'["sss"], but got {self.restoring_forces}.'
            )

        # Check that climatology is false for restoring of 'sDIC' and 'sALK'
        if self.type == "restoring" and self.source["name"] == "SODA":
            if self.source["climatology"]:
                raise ValueError(
                    "When 'name' is 'SODA', monthly `dic` and `talk` data is expected. 'climatology' must be 'False'"
                )

        validate_convention(self.convention)
        if self.convention == "myroms":
            if self.type == "bgc" or (
                self.type == "restoring" and list(self.restoring_forces) != ["sss"]
            ):
                raise ValueError(
                    "convention='myroms' supports type='physics' and 'sss' restoring only."
                )
            if self.coarse_grid_mode == "always":
                raise ValueError(
                    "convention='myroms' does not support the coarse grid; use coarse_grid_mode='never'."
                )
            if self.type == "physics" and self.source["name"] != "ERA5":
                raise ValueError(
                    "convention='myroms' supports ERA5 physics only, which provides "
                    "the sea level pressure written as `Pair`."
                )

    def _determine_coarse_grid_usage(self, data):
        """Determine if coarse grid interpolation should be used based on the resolution
        of the dataset and the target grid.

        Parameters
        ----------
        data : object
            The dataset object containing the data to be analyzed for grid spacing.

        Returns
        -------
        use_coarse_grid : bool
            Whether to use the coarse grid or not.
        """
        # Get the target coordinates and select the subdomain of the data
        target_coords = get_target_coords(self.grid, use_coarse_grid=False)
        data_coords = data.choose_subdomain(
            target_coords, buffer_points=1, return_coords_only=True
        )

        # Compute minimal grid spacing in the data subdomain
        min_grid_spacing_data = data.compute_minimal_grid_spacing(data_coords)

        # Compute the maximum grid spacing in the ROMS grid
        max_grid_spacing = max((1 / self.grid.ds.pm).max(), (1 / self.grid.ds.pn).max())

        # Determine whether to use coarse grid based on grid spacing comparison
        if 2 * max_grid_spacing < min_grid_spacing_data:
            use_coarse_grid = True
        else:
            use_coarse_grid = False

        return use_coarse_grid

    def _build_processed_fields(
        self,
        data,
        target_coords: dict[str, xr.DataArray],
        source_name: str,
    ) -> tuple[dict[str, xr.DataArray], dict[str, str]]:
        """Take one source dataset from raw to ROMS-grid fields.

        Everything from here is per-source: subdomain selection, the coverage
        guard, the source fills, the lateral regrid, and that source's own
        radiation correction. Wind rotation and the coastal wind drop-off are
        deliberately *not* here -- they are target-grid operations, applied by the
        caller once the fields are on the ROMS grid.

        Parameters
        ----------
        data : LatLonDataset or CurvilinearDataset
            The source dataset, mutated in place by the subdomain selection and
            any fill.
        target_coords : dict
            Target grid coordinates from :func:`get_target_coords`.
        source_name : str
            Used in the coverage-guard error message.

        Returns
        -------
        processed_fields : dict[str, xr.DataArray]
            Regridded fields on the ROMS grid, keyed by ROMS variable name.
        applied_regrid : dict[str, str]
            The ``prefill``, ``regrid_method`` and ``extrap_method`` that actually
            ran, for the output attributes.
        """
        # Unifies chunking on the *source* grid (data.ds). Output self.ds is built
        # later from the regridded fields, so its chunks follow the regrid ops.
        data.choose_subdomain(
            target_coords,
            # unchunk_lateral_dims=True required for lateral fill, consider trying False if lateral fill ever becomes optional
            unchunk_lateral_dims=True,
        )
        # Enforce double precision to ensure reproducibility
        data.convert_to_float64()

        if self.convention == "myroms" and self.type == "physics":
            # myroms reads relative humidity in percent. Computing it on the source
            # grid keeps it within the source range when regridded. Sea level pressure
            # (hPa) equals the surface pressure used for qair over the ocean.
            vn = data.var_names
            data.ds[vn["qair"]] = 100 * relative_humidity_from_specific_humidity(
                data.ds[vn["qair"]],
                data.ds[vn["Tair"]],
                data.ds[data.var_names["pair"]],
            )

        self._set_variable_info(data)

        # The one place a curvilinear source is told apart from a lat/lon one: it is
        # regridded by `LateralRegridFromROMS`, which never consults `RegridConfig`.
        if isinstance(data, CurvilinearDataset):
            self._warn_if_regrid_options_set_for_curvilinear()
            processed_fields = self._regrid_curvilinear(
                data, target_coords, _source_var_names(data), source_name
            )
            # What actually ran, not the resolved RegridConfig, which this path
            # bypasses.
            applied_regrid = {
                "prefill": "None",
                "regrid_method": "xesmf",
                "extrap_method": "None",
            }
        else:
            regrid = self._regrid
            # On the no-prefill xESMF path, destination extrapolation would silently fill
            # points outside the source coverage. Guard against a grid that outruns the
            # data (coastal gaps *within* coverage are still filled by the masked regrid).
            if regrid.extrap_is_active:
                check_source_coverage(data, target_coords, source_name)

            # Whole-domain source prefill when requested, else a nearest-neighbor
            # pre-fill on the scipy path so interpolation cannot propagate NaNs.
            apply_source_prefill(data, regrid, self.prefill_kwargs)
            apply_scipy_fallback_fill(data, regrid)

            processed_fields = self._regrid_lat_lon(
                data, target_coords, _source_var_names(data)
            )
            applied_regrid = {
                "prefill": str(self.prefill),
                "regrid_method": "xesmf" if regrid.use_xesmf else "scipy",
                "extrap_method": str(regrid.effective_extrap),
            }

        # The radiation correction is welded to its source: the climatology is
        # regridded through that source's own lat/lon grid and borrows its mask, so
        # it has to be applied here, while that source's grid is still at hand.
        if self.type == "physics" and self.correct_radiation:
            (
                processed_fields["swrad"],
                processed_fields["lwrad"],
            ) = self._apply_radiation_corrections(
                processed_fields["swrad"], processed_fields["lwrad"], data, source_name
            )

        return processed_fields, applied_regrid

    def _warn_if_regrid_options_set_for_curvilinear(self) -> None:
        """Log a note when prefill/regrid options are set but the source is curvilinear.

        Mirrors ``InitialConditions._warn_if_regrid_options_set_for_roms``: the
        options are accepted but have no effect, because a curvilinear source is
        regridded by :class:`~roms_tools.regrid.LateralRegridFromROMS`, which does
        not consult ``RegridConfig``. Noted in the log rather than raised, so a
        blueprint that sets them globally still runs.
        """
        if any(
            opt is not None
            for opt in (
                self.prefill,
                self.prefill_kwargs,
                self.extrap_method,
                self.extrap_kwargs,
            )
        ):
            logging.info(
                "prefill/extrap_method apply to lat/lon sources only; ignoring them "
                "for the curvilinear %s source, which is regridded with "
                "non-extrapolating xESMF bilinear.",
                self.source["name"],
            )

    def _regrid_curvilinear(
        self,
        data: CurvilinearDataset,
        target_coords: dict[str, xr.DataArray],
        var_names: dict[str, dict[str, str]],
        source_name: str,
    ) -> dict[str, xr.DataArray]:
        """Regrid every variable of a curvilinear source onto the ROMS grid.

        Goes through :class:`~roms_tools.regrid.LateralRegridFromROMS` (xESMF,
        ``unmapped_to_nan=True``, no extrapolation), mirroring the ROMS-source
        branch in ``InitialConditions._regrid_laterally``, so a target point
        outside the source footprint comes back as NaN. The footprint coverage is
        checked here, once, from the 2D coordinates alone: no coverage raises,
        partial coverage logs a warning.

        Wind components are regridded as scalars here and rotated onto the ROMS
        grid angle by the caller.
        """
        # xESMF locates the source grid by the names "lat"/"lon".
        rename = {
            data.coord_names["latitude"]: "lat",
            data.coord_names["longitude"]: "lon",
        }
        rename = {k: v for k, v in rename.items() if k != v}

        # dict.fromkeys keeps insertion order while de-duplicating the several
        # var_names entries that may alias one source variable.
        source_vars = list(dict.fromkeys(var_names[var]["name"] for var in var_names))
        ds_in = data.ds[source_vars]
        if rename:
            ds_in = ds_in.rename(rename)

        regridder = LateralRegridFromROMS(ds_in, target_coords)
        try:
            # A field of ones regrids to 1 where the source covers a target point
            # and to NaN where it does not: the footprint on the ROMS grid, with
            # no data read.
            coverage = regridder.apply(xr.ones_like(ds_in["lat"])).notnull()
            _check_footprint_coverage(coverage, source_name)
            regridded = regridder.apply(ds_in)
        finally:
            regridder.destroy()

        return {
            var_name: regridded[var_names[var_name]["name"]] for var_name in var_names
        }

    def _regrid_lat_lon(
        self,
        data: LatLonDataset,
        target_coords: dict[str, xr.DataArray],
        var_names: dict[str, dict[str, str]],
    ) -> dict[str, xr.DataArray]:
        """Regrid every variable of a lat/lon source onto the ROMS grid.

        Uses the engine resolved by ``RegridConfig``. Wind components are regridded
        as scalars here and rotated onto the ROMS grid angle by the caller.
        """
        processed_fields: dict[str, xr.DataArray] = {}
        regrid = self._regrid
        # On the default (no-prefill) xESMF path, use the source "mask" for masked
        # bilinear regridding; a set prefill / the scipy path leaves the source
        # already NaN-free, so no mask is needed (plain bilinear / scipy interp).
        source_mask = select_source_mask(
            data.ds, is_vector=False, use_xesmf=regrid.use_xesmf, prefill=regrid.prefill
        )
        lateral_regrid = build_lateral_regridder(
            target_coords, data, regrid, source_mask
        )
        for var_name in var_names:
            processed_fields[var_name] = lateral_regrid.apply(
                data.ds[var_names[var_name]["name"]]
            )
        return processed_fields

    def _get_data_for(
        self, source: dict[str, Any]
    ) -> "LatLonDataset | CurvilinearDataset":
        """Build the source-dataset object for one normalized source dict.

        Note that the ERA5 and CONUS404 branches write a resolved default path
        back into the dict they are handed, which the caller relies on for the
        YAML round-trip.
        """
        data_dict: dict[str, Any] = {
            "filename": source["path"],
            "start_time": self.start_time,
            "end_time": self.end_time,
            "climatology": source["climatology"],
            "use_dask": self.use_dask,
            "chunks": self.chunks,
            "initial_slice_bounds": self.initial_slice_bounds,
            "start_time_pad": self.start_time_pad,
            "end_time_pad": self.end_time_pad,
        }

        data: LatLonDataset | CurvilinearDataset
        if self.type == "physics":
            if source["name"] == "ERA5":
                # Add 1 hr since radiation time will shift by 1 hr
                if data_dict["end_time"] is not None:
                    data_dict["end_time"] = data_dict["end_time"] + timedelta(hours=1)
                resolved_path, is_arco, dataset_cls = resolve_era5_source(
                    source["path"]
                )
                if not source["path"]:
                    # Only rewrite when defaulting -- an explicitly provided
                    # path (str or Path) is left exactly as given, so
                    # the source dict round-trips (e.g. through `to_yaml`)
                    # without silently changing its type.
                    logging.info(
                        "No path specified for ERA5 source; defaulting to ARCO ERA5 dataset on Google Cloud."
                    )
                    source["path"] = resolved_path
                    data_dict["filename"] = resolved_path
                if is_arco and not self.use_dask:
                    raise ValueError(
                        "Cloud-based ERA5 access requires `use_dask=True`. Please enable Dask by setting `use_dask=True`."
                    )
                data = dataset_cls(**data_dict, read_pair=self.convention == "myroms")
                if self.convention == "myroms" and "pair" not in data.ds:
                    raise ValueError(
                        "convention='myroms' needs sea level pressure "
                        f"(`{dataset_cls.pair_var_name}`) in the ERA5 source to write "
                        "`Pair`; add it, or define ANA_PAIR in myroms and use 'ucla'."
                    )
            elif source["name"] == "CONUS404":
                if not self._regrid.use_xesmf:
                    raise ValueError(
                        "CONUS404 is a curvilinear source and requires the xESMF "
                        "regrid engine; the scipy engine interpolates along 1D "
                        "coordinate axes and cannot handle a 2D source grid. "
                        "Install `roms-tools` via conda (which includes xesmf) and "
                        "leave `regrid_method='auto'`."
                    )
                # Add 1 hr since radiation time will shift by 1 hr
                if data_dict["end_time"] is not None:
                    data_dict["end_time"] = data_dict["end_time"] + timedelta(hours=1)
                if not source["path"]:
                    logging.info(
                        "No path specified for CONUS404 source; defaulting to the "
                        "HyTEST zarr store on the USGS/OSN pod (%s).",
                        DEFAULT_CONUS404_PATH,
                    )
                    source["path"] = DEFAULT_CONUS404_PATH
                    data_dict["filename"] = DEFAULT_CONUS404_PATH
                # (`CONUS404Dataset` itself raises if its store needs dask and
                # `use_dask=False`.)
                # `initial_slice_bounds` names lat/lon dimensions and is a no-op on
                # the zarr path; CurvilinearDataset logs and ignores it, so don't
                # pass it at all.
                data_dict.pop("initial_slice_bounds", None)
                data = CONUS404Dataset(**data_dict)
            else:
                raise ValueError(
                    'Only "ERA5" and "CONUS404" are valid options for '
                    'source["name"] when type is "physics".'
                )

        elif self.type == "bgc":
            if source["name"] == "CESM_REGRIDDED":
                data = CESMBGCSurfaceForcingDataset(**data_dict)
            elif source["name"] == "UNIFIED":
                data = UnifiedBGCSurfaceDataset(**data_dict)
            elif source["name"] == "MBL_co2":
                data = MBLco2Dataset(**data_dict)
            else:
                raise ValueError(
                    'Only "CESM_REGRIDDED", "UNIFIED", and "MBL_co2" are valid options for source["name"] when type is "bgc".'
                )

        elif self.type == "restoring":
            restoring_forces = self.restoring_forces or []
            if "sss" in restoring_forces:
                if source["name"] == "WOA":
                    data = WOARestoringSurfaceDataset(**data_dict)
                elif source["name"] == "UNIFIED":
                    data = UnifiedRestoringSurfaceDataset(**data_dict)
                elif source["name"] == "GLORYS":
                    # Only pass what the caller gave, so the dataclass owns the default.
                    if "time_resolution" in source:
                        data_dict["time_resolution"] = source["time_resolution"]
                    data = GLORYSRestoringSurfaceDataset(**data_dict)
                else:
                    raise ValueError(
                        'Only "WOA", "UNIFIED" and "GLORYS" are valid options for source["name"] when type is "restoring", and restoring_forces is ["sss"].'
                    )
            if "sDIC" in restoring_forces:
                if source["name"] == "SODA":
                    data = SODARestoringSurfaceDataset(**data_dict)
                else:
                    raise ValueError(
                        'Only "SODA" is a valid option for source["name"] when type is "restoring", and restoring_forces is ["sDIC", "sALK"].'
                    )

        return data

    def _get_correction_data(self, source_name: str):
        """Return the radiation-correction climatology for one source.

        The correction is an ERA5-vs-observations ratio field, so it belongs to
        ERA5 alone. Applying it to another product would not be a correction, so any
        other source is an error rather than a silently uncorrected result.
        """
        if source_name == "ERA5":
            return ERA5Correction(use_dask=self.use_dask)
        raise ValueError(
            "The 'correct_radiation' feature is currently only supported for 'ERA5' as the source. "
            "Please ensure your 'source' is set to 'ERA5' or implement additional handling for other sources."
        )

    def _set_variable_info(self, data):
        """Sets up a dictionary with metadata for variables based on the type of data
        (physics or BGC).

        The dictionary contains the following information:
        - `location`: Where the variable resides in the grid (e.g., rho, u, or v points).
        - `is_vector`: Whether the variable is part of a vector (True for velocity components like 'u' and 'v').
        - `vector_pair`: For vector variables, this indicates the associated variable that forms the vector (e.g., 'u' and 'v').
        - `is_3d`: Indicates whether the variable is 3D (True for variables like 'temp' and 'salt') or 2D (False for 'zeta').

        Returns
        -------
        None
            This method updates the instance attribute `variable_info` with the metadata dictionary for the variables.
        """
        default_info = {
            "location": "rho",
            "is_vector": False,
            "vector_pair": None,
            "is_3d": False,
        }

        # Define a dictionary for variable names and their associated information
        if self.type == "physics":
            variable_info = {
                "swrad": {**default_info, "validate": True},
                "lwrad": {**default_info, "validate": False},
                "Tair": {**default_info, "validate": False},
                "qair": {**default_info, "validate": True},
                "rain": {**default_info, "validate": False},
                "uwnd": {
                    "location": "rho",
                    "is_vector": True,
                    "vector_pair": "vwnd",
                    "is_3d": False,
                    "validate": True,
                },
                "vwnd": {
                    "location": "rho",
                    "is_vector": True,
                    "vector_pair": "uwnd",
                    "is_3d": False,
                    "validate": True,
                },
            }
            if self.convention == "myroms":
                variable_info["pair"] = {**default_info, "validate": True}
        elif self.type == "bgc":
            if self.source["name"] == "MBL_co2":
                variable_info = {}
                for var_name in list(data.var_names.keys()) + list(
                    data.opt_var_names.keys()
                ):
                    variable_info[var_name] = default_info
                    if var_name == "xco2_air":
                        variable_info[var_name] = {**default_info, "validate": True}
                    else:
                        variable_info[var_name] = {**default_info, "validate": False}
            else:
                variable_info = {}
                for var_name in list(data.var_names.keys()) + list(
                    data.opt_var_names.keys()
                ):
                    variable_info[var_name] = {**default_info, "validate": False}
        elif self.type == "restoring":
            variable_info = {}
            for var_name in list(data.var_names.keys()) + list(
                data.opt_var_names.keys()
            ):
                variable_info[var_name] = default_info
                if var_name in ["sss", "sDIC", "sALK"]:
                    variable_info[var_name] = {**default_info, "validate": True}
                else:
                    variable_info[var_name] = {**default_info, "validate": False}

        self.variable_info = variable_info

    def _apply_radiation_corrections(
        self,
        swrad: xr.DataArray,
        lwrad: xr.DataArray,
        data: LatLonDataset,
        source_name: str,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Apply climatological corrections to shortwave and longwave radiation.

        The correction dataset is loaded and preprocessed once. The 12-month
        climatology is spatially regridded to the ROMS grid first (only 12
        spatial interpolations per variable), then lazily interpolated in time
        to match the full forcing time axis. Correction factors are rechunked
        to align with the radiation fields before multiplication so that dask
        can execute the multiply chunk-by-chunk during save().

        Parameters
        ----------
        swrad : xr.DataArray
            Shortwave radiation field to be corrected. Must include a ``time`` coordinate.
        lwrad : xr.DataArray
            Longwave radiation field to be corrected. Must include a ``time`` coordinate.
        data : LatLonDataset
            ERA5 dataset providing the mask and spatial coordinates used to
            align the correction data.
        source_name : str
            Name of the source these fields came from; only ``"ERA5"`` has a
            correction (see ``_get_correction_data``, which raises otherwise).

        Returns
        -------
        swrad_corrected : xr.DataArray
            Shortwave radiation scaled by the SSR correction factor.
        lwrad_corrected : xr.DataArray
            Longwave radiation scaled by the STRD correction factor.
        """
        correction_data = self._get_correction_data(source_name)

        coords_correction = {
            "lat": data.ds[data.dim_names["latitude"]],
            "lon": data.ds[data.dim_names["longitude"]],
        }
        # unchunk_lateral_dims=True required for lateral fill, consider trying False if lateral fill ever becomes optional
        correction_data.match_subdomain(coords_correction, unchunk_lateral_dims=True)
        correction_data.ds["mask"] = data.ds["mask"]
        correction_data.ds["time"] = correction_data.ds["time"].dt.days

        # Use the same regrid engine / source-fill choice as the main data so the
        # correction climatology is treated consistently.
        regrid = self._regrid
        apply_source_prefill(correction_data, regrid, self.prefill_kwargs)
        apply_scipy_fallback_fill(correction_data, regrid)

        source_mask = select_source_mask(
            correction_data.ds,
            is_vector=False,
            use_xesmf=regrid.use_xesmf,
            prefill=regrid.prefill,
        )

        # Spatial regrid first: only 12 interpolations per variable regardless of
        # the length of the forcing time series. lateral_regrid.apply() forces eager
        # compute on the 12-step climatology, which is acceptable (~MB of data).
        lateral_regrid = build_lateral_regridder(
            self.target_coords, correction_data, regrid, source_mask
        )
        time_dim = correction_data.dim_names["time"]

        swr_12 = lateral_regrid.apply(
            correction_data.ds[correction_data.var_names["swr_corr"]]
        )
        lwr_12 = lateral_regrid.apply(
            correction_data.ds[correction_data.var_names["lwr_corr"]]
        )

        # Wrap back to dask so that temporal interpolation builds a lazy graph
        # rather than materialising the full (N, ny, nx) output as numpy.
        if self.use_dask:
            swr_12 = swr_12.chunk({time_dim: len(swr_12[time_dim])})
            lwr_12 = lwr_12.chunk({time_dim: len(lwr_12[time_dim])})

        # Interpolate onto the forcing time axis in blocks (when using dask) so the
        # result stays chunked along time: this bounds peak memory for long forcing
        # records and makes slicing a few time steps (e.g. validation) cheap, instead
        # of producing a single (N, ny, nx) chunk.
        interp_chunk_size = _DEFAULT_CLIMATOLOGY_TIME_CHUNK if self.use_dask else None
        swr_corr_factor = interpolate_from_climatology(
            field=swr_12,
            time_dim=time_dim,
            time_coord=time_dim,
            time=swrad.time,
            interp_chunk_size=interp_chunk_size,
        )
        lwr_corr_factor = interpolate_from_climatology(
            field=lwr_12,
            time_dim=time_dim,
            time_coord=time_dim,
            time=lwrad.time,
            interp_chunk_size=interp_chunk_size,
        )

        # Rechunk time to match the radiation fields so that the element-wise
        # multiply is chunk-aligned and dask can execute it slice-by-slice.
        if self.use_dask:
            swr_corr_factor = swr_corr_factor.chunk(swrad.chunksizes)
            lwr_corr_factor = lwr_corr_factor.chunk(lwrad.chunksizes)

        return swrad * swr_corr_factor, lwrad * lwr_corr_factor

    def _apply_wind_correction(
        self, uwnd: xr.DataArray, vwnd: xr.DataArray
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Apply coastal wind drop-off correction to wind components.

        This correction reduces wind speed near the coastline by up to 40%,
        transitioning smoothly from full magnitude offshore using an
        exponential decay with an e-folding scale of 12.5 km.

        Reanalysis wind products often lack sufficient resolution to capture
        sharp coastal wind gradients caused by orography and land-sea contrasts.
        This method adjusts wind magnitude to better reflect these coastal effects.

        Parameters
        ----------
        uwnd : xr.DataArray
            Zonal (east-west) wind component on the ROMS grid.
        vwnd : xr.DataArray
            Meridional (north-south) wind component on the ROMS grid.

        Returns
        -------
        uwnd_corrected : xr.DataArray
            Corrected zonal wind component with reduced coastal values.
        vwnd_corrected : xr.DataArray
            Corrected meridional wind component with reduced coastal values.
        """
        # calculate the distance from each ocean point to the closest land point
        cdist = min_dist_to_land(
            self.target_coords["lon"].values,
            self.target_coords["lat"].values,
            self.target_coords["mask"].values,
        )

        # Compute a spatially varying scaling factor to reduce wind near the coast.
        # This uses an exponential decay with a 12.5 km e-folding scale,
        # reducing wind magnitude by up to 40% at the coastline.
        mult = 1 - 0.4 * np.exp(-0.08 * cdist / 1000)

        mult = xr.DataArray(data=mult, dims=["eta_rho", "xi_rho"])

        uwnd_corrected = mult * uwnd
        vwnd_corrected = mult * vwnd

        return uwnd_corrected, vwnd_corrected

    def _write_into_dataset(self, processed_fields, data, d_meta, applied_regrid):
        # save in new dataset
        ds = xr.Dataset()

        for var_name in list(processed_fields.keys()):
            ds[var_name] = drop_source_encoding_attrs(
                processed_fields[var_name].astype(np.float32)
            )
            del processed_fields[var_name]
            ds[var_name].attrs["long_name"] = d_meta[var_name]["long_name"]
            ds[var_name].attrs["units"] = d_meta[var_name]["units"]

        ds = self._add_global_metadata(ds, applied_regrid)

        # Convert the time coordinate to the format expected by ROMS
        ds, sfc_time = add_time_info_to_ds(
            ds, self.model_reference_date, data.climatology
        )

        if self.type == "physics":
            if data.rad_time_offset:
                time_coords = [
                    "time",
                    "rad_time",
                ]
            else:
                time_coords = [
                    "time",
                ]
        elif self.type == "bgc":
            if self.source["name"] == "MBL_co2":
                time_coords = [
                    "xco2_time",
                ]
            else:
                time_coords = [
                    "iron_time",
                    "dust_time",
                    "nox_time",
                    "nhy_time",
                ]
        elif self.type == "restoring":
            time_coords = []
            for var in self.restoring_forces:
                if var == "sss":
                    time_coords.append("sss_time")
                if var == "sDIC":
                    time_coords.append("sDIC_time")
                if var == "sALK":
                    time_coords.append("sALK_time")
        for time_coord in time_coords:
            ds = ds.assign_coords({time_coord: sfc_time})

        if self.type == "bgc":
            ds = ds.drop_vars(["time"])

        if self.type == "restoring":
            ds = ds.drop_vars(["time"])

        variables_to_drop = ["lat_rho", "lon_rho", "lat_coarse", "lon_coarse"]
        existing_vars = [var_name for var_name in variables_to_drop if var_name in ds]
        ds = ds.drop_vars(existing_vars)

        return ds

    def _validate(self, ds):
        """Validates the dataset by checking for NaN values at wet points, which would
        indicate missing raw data coverage over the target domain.

        Parameters
        ----------
        ds : xarray.Dataset
            The dataset to validate.

        Raises
        ------
        ValueError
            If NaN values are found in any of the specified variables at wet points,
            indicating incomplete data coverage.

        Notes
        -----
        This check is applied to the first time step (`time=0`) of each variable in the provided dataset.
        """
        for var_name in ds.data_vars:
            if self.variable_info[var_name]["validate"]:
                # all variables are at rho-points
                mask = self.target_coords["mask"]
                nan_check(ds[var_name].isel(time=0), mask)

    def _apply_rad_time(self, ds, offset: timedelta):
        """Add a ``rad_time`` coordinate offset from ``time``.

        Sources whose radiation is an average over the preceding hour (ERA5's
        hourly ``ssr``/``strd``, or a differenced CONUS404 accumulation) label the
        flux at the end of its averaging interval, so the value is representative
        of the interval midpoint. ROMS reads radiation on ``rad_time`` to account
        for that.

        Parameters
        ----------
        ds : xarray.Dataset
            The dataset to add ``rad_time`` to. Its ``time`` coordinate is already
            in days relative to ``model_reference_date``.
        offset : timedelta
            The source dataset's ``rad_time_offset``; negative for a
            backward-looking average.

        """
        # `time` is in relative days at this point, so express the offset in days.
        offset_days = offset.total_seconds() / 86400.0
        ds = ds.assign_coords(rad_time=("time", ds["time"].values + offset_days))
        ds.rad_time.attrs["long_name"] = ds.time.attrs["long_name"]
        ds.rad_time.attrs["units"] = ds.time.attrs["units"]

        return ds

    def _to_myroms(self, ds):
        """Convert to the variable names, units and time attributes read by myroms."""
        if self.type == "physics":
            # qair holds relative humidity, computed before regridding
            ds["qair"] = ds["qair"].assign_attrs(
                long_name="relative humidity at 2m", units="percentage"
            )
            # cm/day to kg m-2 s-1
            ds["rain"] = (ds["rain"] * 10 / (24 * 3600)).assign_attrs(
                long_name="total precipitation", units="kg m-2 s-1"
            )
            ds = ds.rename(
                {
                    "uwnd": "Uwind",
                    "vwnd": "Vwind",
                    "qair": "Qair",
                    "lwrad": "lwrad_down",
                    "pair": "Pair",
                }
            )
            ds = set_myroms_time(ds, "time", self.model_reference_date)
            if "rad_time" in ds:
                ds = set_myroms_time(
                    ds, "rad_time", self.model_reference_date, ["swrad", "lwrad_down"]
                )
        else:
            ds = ds.rename({"sss": "SSS"})
            ds = set_myroms_time(ds, "sss_time", self.model_reference_date)

        return ds

    def _add_global_metadata(self, ds, applied_regrid: dict[str, str]):
        ds.attrs["title"] = "ROMS surface forcing file created by ROMS-Tools"
        # Include the version of roms-tools
        try:
            roms_tools_version = importlib.metadata.version("roms-tools")
        except importlib.metadata.PackageNotFoundError:
            roms_tools_version = "unknown"
        ds.attrs["roms_tools_version"] = roms_tools_version
        ds.attrs["start_time"] = str(self.start_time)
        ds.attrs["end_time"] = str(self.end_time)
        ds.attrs["source"] = self.source["name"]
        ds.attrs["correct_radiation"] = str(self.correct_radiation)
        ds.attrs["wind_dropoff"] = str(self.wind_dropoff)
        ds.attrs["use_coarse_grid"] = str(self.use_coarse_grid)
        ds.attrs["model_reference_date"] = str(self.model_reference_date)
        ds.attrs[RECIPE_ATTR] = yaml_text(self._yaml_data())
        # prefill / regrid_method / extrap_method, as returned by the regrid step.
        ds.attrs.update(applied_regrid)
        ds.attrs["type"] = self.type

        return ds

    def plot(
        self,
        var_name: str,
        time: int = 0,
        save_path: str | None = None,
    ) -> None:
        """Plot the specified surface forcing field for a given time slice.

        Parameters
        ----------
        var_name : str
            The name of the surface forcing field to plot. Options include:

            - "uwnd": 10 meter wind in x-direction.
            - "vwnd": 10 meter wind in y-direction.
            - "swrad": Downward short-wave (solar) radiation.
            - "lwrad": Downward long-wave (thermal) radiation.
            - "Tair": Air temperature at 2m.
            - "qair": Absolute humidity at 2m.
            - "rain": Total precipitation.
            - "xco2_air": CO2 in Marine boundary layer.
            - "xco2_air_alt": CO2 in Marine boundary layer, alternative CO2.
            - "iron": Iron decomposition.
            - "dust": Dust decomposition.
            - "nox": NOx decomposition.
            - "nhy": NHy decomposition.

        time : int, optional
            The time index to plot. Default is 0, which corresponds to the first
            time slice.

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
            If the specified var_name is not found in dataset.


        Examples
        --------
        >>> atm_forcing.plot("uwnd", time=0)
        """
        if var_name not in self.ds:
            raise ValueError(f"Variable '{var_name}' is not found in dataset.")

        field = self.ds[var_name].isel(time=time)

        if self.use_dask:
            from dask.diagnostics import ProgressBar

            with ProgressBar():
                field = field.load()

        if var_name in ["uwnd", "vwnd", "Uwind", "Vwind"]:
            cmap_name = "RdBu_r"
        elif var_name in ["swrad", "lwrad", "lwrad_down", "Tair", "qair", "Qair"]:
            cmap_name = "YlOrRd"
        else:
            cmap_name = "YlGnBu"

        plot(
            field=field,
            grid_ds=self.grid.ds,
            use_coarse_grid=self.use_coarse_grid,
            save_path=save_path,
            cmap_name=cmap_name,
        )

    def save(
        self,
        filepath: str | Path,
        group: bool = True,
        format: NetCDFFormat = DEFAULT_NETCDF_FORMAT,
    ) -> None:
        """Save the surface forcing fields to one or more NetCDF files.

        This method saves the dataset to disk as either a single NetCDF file or multiple files, depending on the `group` parameter.
        If `group` is `True`, the dataset is divided into subsets (e.g., monthly or yearly) based on the temporal frequency
        of the data, and each subset is saved to a separate file.

        Parameters
        ----------
        filepath : Union[str, Path]
            The base path and filename for the output file(s). If `group` is `True`, the filenames will include additional
            time-based information (e.g., year or month) to distinguish the subsets.
        group : bool, optional
            Whether to divide the dataset into multiple files based on temporal frequency. Defaults to `True`.
        format : {"NETCDF4", "NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"}, optional
            NetCDF file format. Defaults to ``"NETCDF4"``.

        Returns
        -------
        List[Path]
            A list of `Path` objects representing the filenames of the saved file(s).

        Raises
        ------
        ValueError
            With ``use_dask=True``, if a variable has NaN at an ocean point. The data
            are first computed here, so this is where that check runs; the files this
            call started writing are removed, including a file that was already at an
            output path (it is truncated when the write opens it). Not raised for a
            curvilinear source such as CONUS404, whose NaN outside the footprint is
            written as-is.
        ValueError
            For a curvilinear source such as CONUS404 with ``use_dask=True``, if a
            variable is NaN at every grid point at some time step. Partly written
            files are removed in the same way.
        """
        # Ensure filepath is a Path object
        filepath = Path(filepath)

        # Remove ".nc" suffix if present
        if filepath.suffix == ".nc":
            filepath = filepath.with_suffix("")

        if group:
            dataset_list, output_filenames = group_dataset(self.ds, str(filepath))
        else:
            dataset_list = [self.ds]
            output_filenames = [str(filepath)]

        saved_filenames = save_datasets(
            dataset_list,
            output_filenames,
            use_dask=self.use_dask,
            format=format,
            convention=self.convention,
        )

        return saved_filenames

    def to_yaml(self, filepath: str | Path) -> None:
        """Export the parameters of the class to a YAML file, including the version of
        roms-tools.

        Parameters
        ----------
        filepath : Union[str, Path]
            The path to the YAML file where the parameters will be saved.
        """
        write_to_yaml(self._yaml_data(), filepath)

    def _yaml_data(self) -> dict:
        return to_dict(self, exclude=["use_dask", "use_coarse_grid"])

    @classmethod
    def from_yaml(
        cls,
        filepath: str | Path,
        use_dask: bool = False,
    ) -> "SurfaceForcing":
        """Create an instance of the SurfaceForcing class from a YAML file.

        Parameters
        ----------
        filepath : Union[str, Path]
            The path to the YAML file from which the parameters will be read.
        use_dask: bool, optional
            Indicates whether to use dask for processing. If True, data is processed with dask; if False, data is processed eagerly. Defaults to False.

        Returns
        -------
        SurfaceForcing
            An instance of the SurfaceForcing class.
        """
        filepath = Path(filepath)

        grid = Grid.from_yaml(filepath)
        params = from_yaml(cls, filepath)

        return cls(grid=grid, **params, use_dask=use_dask)


def _source_var_names(
    data: LatLonDataset | CurvilinearDataset,
) -> dict[str, dict[str, str]]:
    """Map each ROMS variable to the source variable present in ``data.ds``."""
    return {
        var: {"name": name}
        for d in [data.var_names, data.opt_var_names]
        for var, name in d.items()
        if name in data.ds.data_vars
    }


def _check_footprint_coverage(covered: xr.DataArray, source_name: str) -> None:
    """Raise if no ROMS grid point is covered by the source; warn if some are not.

    Parameters
    ----------
    covered : xr.DataArray
        Boolean, on the surface forcing grid (the coarsened grid in coarse-grid
        mode): True where the source's regrid maps a value.
    source_name : str
        Used in the messages.

    Raises
    ------
    ValueError
        If no grid point is covered.
    """
    n_total = covered.size
    n_outside = int((~covered).sum())
    if n_outside == n_total:
        raise ValueError(
            f"The ROMS grid lies entirely outside the {source_name} footprint, so "
            f"every grid point would be NaN. Use a grid inside the footprint, or a "
            f"global source such as ERA5."
        )
    if n_outside:
        logging.warning(
            "%d of %d surface forcing grid points (%.1f%%) lie outside the %s "
            "footprint and are "
            "written as NaN. ROMS cannot run on NaN forcing: use a grid inside the "
            "footprint, or fill those points from a global product such as ERA5 "
            "before running ROMS.",
            n_outside,
            n_total,
            100.0 * n_outside / n_total,
            source_name,
        )


def _raise_on_all_nan_time_steps(field: xr.DataArray) -> xr.DataArray:
    """Raise if ``field`` is NaN at every horizontal point at some time step.

    Used for a regional (curvilinear) source, whose NaN outside its footprint is
    kept. A time step with no value anywhere means the source has nothing for the
    grid at that time (e.g. a gap or NaN record in the source), which ROMS cannot
    run on. A grid with no overlap at all is rejected earlier, by
    :func:`_check_footprint_coverage`.

    For numpy-backed data the check runs immediately. For dask-backed data it is
    part of the lazy graph and is raised when the data are computed (e.g. at
    ``.save()``); it reuses the blocks being computed anyway.

    Parameters
    ----------
    field : xr.DataArray
        The field to check. Fields without a time dimension, or with a non-floating
        dtype, are returned unchanged.

    Returns
    -------
    xr.DataArray
        ``field``, unchanged in value.

    Raises
    ------
    ValueError
        If ``field`` is NaN at every non-time point for one or more time steps.
    """
    time_dims = [d for d in field.dims if d in ("time", "rad_time")]
    if not time_dims or not np.issubdtype(field.dtype, np.floating):
        return field
    time_dim = time_dims[0]
    other_dims = [d for d in field.dims if d != time_dim]
    empty = field.isnull().all(dim=other_dims)
    name = field.name

    def _message(n: int, where: str) -> str:
        return (
            f"{name} is NaN at every grid point at {n} time step(s){where}: the "
            "source has no data for this grid at those times. Check the source "
            "record for gaps or NaN records in that period."
        )

    if field.chunks is None:
        if bool(empty.any()):
            times = field[time_dim].values[empty.values]
            raise ValueError(
                _message(len(times), f" ({', '.join(map(str, times[:5]))})")
            )
        return field

    def _check(values, is_empty):
        n = int(np.count_nonzero(is_empty))
        if n:
            raise ValueError(_message(n, " in one chunk of the data"))
        return values

    bare_empty = xr.DataArray(empty.data, dims=empty.dims)
    return xr.apply_ufunc(
        _check,
        field,
        bare_empty,
        dask="parallelized",
        output_dtypes=[field.dtype],
        keep_attrs=True,
    ).rename(name)
