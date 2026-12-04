import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, TypeAlias, cast

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from roms_tools import Grid
from roms_tools.constants import MAX_DISTINCT_COLORS
from roms_tools.datasets.lat_lon_datasets import (
    ERA5Dataset,
    resolve_era5_source,
)
from roms_tools.datasets.river_datasets import (
    DaiRiverDataset,
    GloFASRiverDataset,
    RiverBGCDataset,
    RiverDataset,
    RiverTracerDefaultsDataset,
    Rivr2oRiverBGCDataset,
    Rivr2oTotalDischargeBGCDataset,
    fill_river_bgc_concentrations,
)
from roms_tools.plot import (
    assign_category_colors,
    get_projection,
    plot_2d_horizontal_field,
    plot_location,
)
from roms_tools.setup.bgc_model import (
    BGCMarbl,
    BGCModel,
    bgc_model_from_name,
    bgc_model_to_name,
    validate_bgc_model,
)
from roms_tools.setup.utils import (
    RawDataSource,
    add_time_info_to_ds,
    add_tracer_metadata_to_ds,
    expand_monthly_climatology_time_axis,
    find_coastal_cells,
    from_yaml,
    get_target_coords,
    get_variable_metadata,
    interpolate_dynamic_bgc_by_calendar_year,
    serialize_paths,
    set_myroms_time,
    substitute_nans_by_fillvalue,
    to_dict,
    validate_names,
    write_to_yaml,
)
from roms_tools.utils import DEFAULT_NETCDF_FORMAT, NetCDFFormat, save_datasets

INCLUDE_ALL_RIVER_NAMES = "all"
MAX_RIVERS_TO_PLOT = 20  # must be <= MAX_DISTINCT_COLORS
DISCHARGE_CLIMATOLOGY_ATTR = "discharge_climatology"
VALID_CONVERT_TO_CLIMATOLOGY = ("never", "if_any_missing", "always")
AIR_TEMP_COVERAGE_TOLERANCE_DAYS = 1.0
# Name prefix of the synthetic rivers that merge rivers sharing a grid cell.
OVERLAP_RIVER_PREFIX = "overlap_"

TRiverIndex: TypeAlias = dict[tuple[int, int], list[str]]
# river name -> grid cell -> source river name -> fraction of that source's volume
TSourceVolumeFraction: TypeAlias = dict[str, dict[tuple[int, ...], dict[str, float]]]


class FillSource(BaseModel):
    """Secondary BGC source supplying tracers missing from the primary result."""

    model_config = ConfigDict(extra="forbid")
    name: Literal["CONSTANTS"] = "CONSTANTS"


class BgcSourceModel(BaseModel, ABC):
    """Base for validated BGC source configurations.

    Each subclass is one valid BGC source: it declares its discriminator
    ``name`` and knows how to build its dataset via ``build_dataset``. Adding a
    source means adding a subclass and listing it in ``BgcSource`` — no changes
    to ``RiverForcing`` dispatch logic.
    """

    model_config = ConfigDict(extra="forbid")
    name: str
    fill: FillSource = Field(default_factory=FillSource)

    @abstractmethod
    def build_dataset(
        self, *, start_time: datetime, end_time: datetime, bgc_model: type[BGCModel]
    ) -> RiverBGCDataset:
        """Instantiate the BGC dataset this source describes."""
        ...

    def resolve_discharge_pairing(self, discharge_source_name: str | None) -> None:
        """Resolve/validate this source's pairing with the discharge source.

        Called once by ``RiverForcing`` during input checks. Default: no-op.
        """


class ConstantsBgcSource(BgcSourceModel):
    """Constant default MARBL river tracer concentrations."""

    name: Literal["CONSTANTS"] = "CONSTANTS"

    def build_dataset(
        self, *, start_time: datetime, end_time: datetime, bgc_model: type[BGCModel]
    ) -> RiverBGCDataset:
        return RiverTracerDefaultsDataset(bgc_model=bgc_model)


class Rivr2oBgcSource(BgcSourceModel):
    """River BGC export from the RIVR2O product.

    ``discharge_accounting`` selects ``"per_river"`` (samples RIVR2O's
    yearly files by lon/lat, requires ``path``) or ``"total_discharge"``
    (reads concentrations precomputed per GloFAS station, already on the
    GloFAS discharge file; ``path`` unused). Left unset, it auto-selects
    based on the paired discharge ``source`` -- see
    ``resolve_discharge_pairing``.
    """

    name: Literal["RIVR2O"] = "RIVR2O"
    path: str | Path | list[str | Path] | None = None
    discharge_accounting: Literal["per_river", "total_discharge"] | None = None

    def resolve_discharge_pairing(self, discharge_source_name: str | None) -> None:
        """Auto-select ``discharge_accounting`` ("total_discharge" for GloFAS,
        "per_river" otherwise) and validate the pairing.
        """
        if self.discharge_accounting is None:
            self.discharge_accounting = (
                "total_discharge" if discharge_source_name == "GLOFAS" else "per_river"
            )

        if (
            self.discharge_accounting == "total_discharge"
            and discharge_source_name != "GLOFAS"
        ):
            raise ValueError(
                "bgc_source={'name': 'RIVR2O', 'discharge_accounting': "
                "'total_discharge', ...} requires source={'name': 'GLOFAS', "
                f"...}}; got source name {discharge_source_name!r}. "
                "'total_discharge' mode needs concentrations precomputed from "
                "GloFAS's full station catalog and is not available for other "
                "discharge sources."
            )

        if self.discharge_accounting == "per_river" and self.path is None:
            raise ValueError(
                "bgc_source={'name': 'RIVR2O', ...} in 'per_river' mode "
                "requires 'path' (pointing to RIVR2O yearly export files)."
            )

    def build_dataset(
        self, *, start_time: datetime, end_time: datetime, bgc_model: type[BGCModel]
    ) -> RiverBGCDataset:
        # The RIVR2O file->tracer mapping (DOC/DON/DOP stoichiometry, ALK=DIC)
        # is intrinsically MARBL-targeted.
        if not issubclass(bgc_model, BGCMarbl):
            raise ValueError(
                "bgc_source={'name': 'RIVR2O', ...} supplies MARBL tracers and "
                f"requires bgc_model=BGCMarbl; got {bgc_model.__name__}."
            )
        if self.discharge_accounting is None:
            raise RuntimeError(
                "resolve_discharge_pairing() must run before build_dataset()."
            )
        if self.discharge_accounting == "total_discharge":
            return Rivr2oTotalDischargeBGCDataset()
        assert self.path is not None  # enforced by resolve_discharge_pairing()
        return Rivr2oRiverBGCDataset(
            filename=self.path,
            start_time=start_time,
            end_time=end_time,
        )


# Discriminated on ``name``: these variant classes are the registry of valid
# BGC sources. Users pass a plain dict; the adapter validates and coerces it,
# rejecting unknown names, missing RIVR2O paths, and unexpected keys.
BgcSource: TypeAlias = Annotated[
    ConstantsBgcSource | Rivr2oBgcSource, Field(discriminator="name")
]
_BGC_SOURCE_ADAPTER: TypeAdapter[ConstantsBgcSource | Rivr2oBgcSource] = TypeAdapter(
    BgcSource
)

_FILL_DATASET_MAP: dict[str, type[RiverTracerDefaultsDataset]] = {
    "CONSTANTS": RiverTracerDefaultsDataset,
}


def _tracer_index(tracer_names_arr: np.ndarray, tracer_name: str) -> int:
    """Positional index of ``tracer_name`` along the ``ntracers`` axis."""
    return tracer_names_arr.tolist().index(str(tracer_name))


def _mask_invalid_dynamic_bgc_concentrations(
    dynamic: dict[str, xr.DataArray],
    *,
    fill_value: float | None = None,
) -> dict[str, xr.DataArray]:
    """Replace fill values, negative values, and non-finite values with NaN."""
    masked: dict[str, xr.DataArray] = {}
    for tracer_name, values in dynamic.items():
        valid = np.isfinite(values) & (values >= 0)
        if fill_value is not None:
            valid = valid & (values != fill_value)
        masked[tracer_name] = values.where(valid)
    return masked


def _climatological_river_temp(
    tair: xr.DataArray,
    time_dim: str,
    river_time_coord: xr.DataArray,
) -> xr.DataArray:
    """Reduce a real, multi-year air-temperature record to river's
    climatological time axis.

    Computes a multi-year mean at each day of year before sampling onto the
    river's climatology days.

    Parameters
    ----------
    tair : xr.DataArray
        Air temperature with a real, multi-year datetime64 time dimension
        named ``time_dim``.
    time_dim : str
        Name of the time dimension in ``tair``.
    river_time_coord : xr.DataArray
        River climatology's target time coordinate: ``datetime64`` dates
        (on a placeholder year), as produced by ``add_time_info_to_ds``.

    Returns
    -------
    xr.DataArray
        The multi-year day-of-year mean of ``tair``, sampled at
        ``river_time_coord``, with time dimension still named ``time_dim``
        and coordinate set to ``river_time_coord``.
    """
    doy_mean = tair.groupby(f"{time_dim}.dayofyear").mean(time_dim)

    target_doy = river_time_coord.dt.dayofyear.values.astype(float)
    period = float(doy_mean.sizes["dayofyear"])
    doy_values = doy_mean["dayofyear"].values.astype(float)
    diff = np.abs(doy_values[None, :] - target_doy[:, None])
    nearest = np.minimum(diff, period - diff).argmin(axis=1)

    result = doy_mean.isel(dayofyear=nearest).rename({"dayofyear": time_dim})
    return result.assign_coords({time_dim: river_time_coord.values})


def _smooth_and_floor_air_temp(
    tair: xr.DataArray,
    time_dim: str,
    window_days: float,
) -> xr.DataArray:
    """Smooth air temperature in time and floor it at 0 degC.

    A simple, zero-calibration stand-in for river water temperature: air
    temperature is averaged over a rolling window (default one month) to
    approximate the thermal inertia that damps a river's response to
    day-to-day air temperature swings, then floored at 0 degC since flowing
    water does not track air temperature below freezing.

    The window is a physically motivated choice, not fit to any observed
    river temperature data, so this is a placeholder for a more physically
    complete method (e.g. an equilibrium-temperature energy budget) rather
    than a calibrated model in its own right.

    Parameters
    ----------
    tair : xr.DataArray
        Air temperature, degC, with a datetime64 time dimension named
        ``time_dim``.
    time_dim : str
        Name of the time dimension in ``tair``.
    window_days : float
        Length of the rolling-mean window, in days.

    Returns
    -------
    xr.DataArray
        Smoothed, floored air temperature, degC, same shape as ``tair``.
    """
    if tair.sizes[time_dim] < 2:
        # A single time step has nothing to smooth over (and `np.diff` on it
        # is empty, making `dt_days` NaN below) -- just floor it.
        return tair.clip(min=0.0)

    dt_days = np.median(np.diff(tair[time_dim].values)) / np.timedelta64(1, "D")
    window_size = max(round(window_days / dt_days), 1)
    # Clamp to the available record length: a window wider than the data
    # (e.g. the default 30-day window against a short forcing period) would
    # otherwise make dask's rolling `map_overlap` raise an opaque
    # "overlapping depth ... larger than your array" error instead of just
    # smoothing over what's available.
    window_size = min(window_size, tair.sizes[time_dim])

    if tair.chunks is not None:
        # Rolling reductions need the rolled dimension in a single chunk.
        tair = tair.chunk({time_dim: -1})

    smoothed = tair.rolling({time_dim: window_size}, center=True, min_periods=1).mean()

    return smoothed.clip(min=0.0)


def _sample_tair_at_river_mouths(
    tair: xr.DataArray,
    lat_name: str,
    lon_name: str,
    river_lons: np.ndarray,
    river_lats: np.ndarray,
    straddle: bool,
) -> xr.DataArray:
    """Nearest-neighbor sample Tair at each river's mouth coordinate.

    Builds a KDTree over ``tair``'s native lat/lon grid and looks up the
    single nearest source cell for each river in one vectorized query --
    samples once per river, not once per grid cell, which is what made this
    fast before.

    Parameters
    ----------
    tair : xr.DataArray
        Raw (unregridded) air temperature, with native latitude/longitude
        dimensions named ``lat_name``/``lon_name``.
    lat_name, lon_name : str
        Names of ``tair``'s latitude/longitude dimensions.
    river_lons, river_lats : np.ndarray
        Each river's mean discharge-point longitude/latitude, in river order,
        already in ``tair``'s native longitude convention.
    straddle : bool
        Whether the ROMS grid straddles the dateline (``self.grid.straddle``).

    Returns
    -------
    xr.DataArray
        Per-river Tair, dims ``(time, nriver)``, with a plain 0-based
        ``nriver`` index already in ``river_lons``/``river_lats`` order.
    """
    from roms_tools.setup.utils import build_kdtree_from_latlon, query_kdtree_nearest

    grid_lat = tair[lat_name].values
    grid_lon = tair[lon_name].values
    grid_lon = np.where(grid_lon < 0, grid_lon + 360, grid_lon)  # ERA5 is always 0-360

    lon2d, lat2d = np.meshgrid(grid_lon, grid_lat)
    row2d, col2d = np.meshgrid(
        np.arange(grid_lat.size), np.arange(grid_lon.size), indexing="ij"
    )

    tree = build_kdtree_from_latlon(lat2d.ravel(), lon2d.ravel())
    nearest_row, nearest_col, _ = query_kdtree_nearest(
        tree,
        river_lats,
        river_lons,
        row2d.ravel(),
        col2d.ravel(),
    )

    if tair.chunks is not None:
        return _sample_points_chunkwise(
            tair, lat_name, lon_name, nearest_row, nearest_col
        )

    return tair.isel(
        {
            lat_name: xr.DataArray(nearest_row, dims="nriver"),
            lon_name: xr.DataArray(nearest_col, dims="nriver"),
        }
    )


def _sample_points_chunkwise(
    tair: xr.DataArray,
    lat_name: str,
    lon_name: str,
    nearest_row: np.ndarray,
    nearest_col: np.ndarray,
) -> xr.DataArray:
    """Point-samples air temperature at river mouths, streaming one Dask chunk at a time.

    Assumes ``tair`` is chunked only along dims other than ``lat_name``/``lon_name``
    (e.g. one chunk per time step, each holding the full lat/lon slab) — sampling
    each chunk as it arrives then bounds memory to a handful of in-flight chunks,
    regardless of the time range requested.

    Uses ``map_blocks`` instead of the usual ``apply_ufunc(dask="parallelized")``
    because ``apply_ufunc`` needs single-chunked core dims, which isn't guaranteed
    here (``ensure_dimension_is_ascending`` can fragment chunking when it reverses
    a descending-latitude source like ERA5).

    Parameters
    ----------
    tair : xr.DataArray
        Dask-backed source array with ``lat_name``/``lon_name`` dims.
    lat_name, lon_name : str
        Names of ``tair``'s latitude/longitude dimensions.
    nearest_row, nearest_col : np.ndarray
        Per-river nearest-neighbor grid indices into ``tair``'s native
        (raveled) lat/lon grid, as returned by ``query_kdtree_nearest``.

    Returns
    -------
    xr.DataArray
        Per-river ``tair``, dims ``(*other_dims, "nriver")``. A coordinate
        depending on ``lat_name``/``lon_name`` without being one of them
        (e.g. a 2-D auxiliary coordinate) isn't carried over and will raise.
    """
    # Output dims may get reordered (``nriver`` moves last) —
    # callers must pass ``(time, latitude, longitude)``
    if tair.dims[-2:] != (lat_name, lon_name):
        raise ValueError(
            f"_sample_points_chunkwise assumes {lat_name!r}/{lon_name!r} are already "
            f"the trailing dims of `tair`; got dims={tair.dims!r}"
        )

    other_dims = [d for d in tair.dims if d not in (lat_name, lon_name)]
    tair = tair.transpose(*other_dims, lat_name, lon_name)
    darr = tair.data
    n_lead = darr.ndim - 2

    def _sample_block(block: np.ndarray) -> np.ndarray:
        return block[..., nearest_row, nearest_col]

    # Explicit `meta` skips dask's own probe call (running `_sample_block`
    # on a synthetic zero-sized array to infer dtype), which otherwise warns
    # about indexing an empty array.
    meta = np.empty((0,) * (n_lead + 1), dtype=darr.dtype)
    sampled = darr.map_blocks(
        _sample_block,
        dtype=darr.dtype,
        chunks=(*darr.chunks[:n_lead], (len(nearest_row),)),
        drop_axis=[n_lead, n_lead + 1],
        new_axis=[n_lead],
        meta=meta,
    )
    out_coords = {k: v for k, v in tair.coords.items() if k not in (lat_name, lon_name)}
    return xr.DataArray(
        sampled, dims=(*other_dims, "nriver"), coords=out_coords, name=tair.name
    )


@dataclass(kw_only=True)
class RiverForcing:
    """Represents river forcing input data for ROMS.

    Parameters
    ----------
    grid : Grid
        Object representing the grid information.
    start_time : datetime
        Start time of the desired river forcing data.
    end_time : datetime
        End time of the desired river forcing data.
    source : RawDataSource, optional
        Dictionary specifying the source of the river forcing data. Keys include:

          - "name" (str): Name of the data source (e.g., "DAI").
          - "path" (Union[str, Path, List[Union[str, Path]]]): The path to the raw data file(s). This can be:

            - A single string (with or without wildcards).
            - A single Path object.
            - A list of strings or Path objects containing multiple files.

          - "climatology" (bool): Indicates if the data is climatology data. Defaults to False.

        The default is the Dai and Trenberth global river dataset (updated in May 2019), which does not require a path.

        Rivers whose final mean discharge is below the source's
        minimum-discharge default get zero discharge; see ``min_discharge_m3s``.

    convert_to_climatology : str, optional
        Determines when to compute climatology for river forcing. Options are:
          - "if_any_missing" (default): Compute climatology for all rivers if any river has missing values.
          - "never": Do not compute climatology.
          - "always": Compute climatology for all rivers, regardless of missing data.

    include_bgc : bool, optional
        Whether to include BGC tracers. Defaults to `False`.
    bgc_source : dict, optional
        Primary river BGC dataset configuration. Only used when
        ``include_bgc=True``. Keys include:

          - ``name`` (str): Registered dataset identifier.
          - ``path`` (str, Path, or list): File path(s), when required by the
            dataset.
          - ``fill`` (dict, optional): Secondary dataset with the same key
            structure. Supplies tracers missing from the primary result, or
            replaces non-finite primary values.

        If omitted when ``include_bgc=True``, only constant default
        concentrations are used.

        Concentrations come from the primary dataset's
        ``forcing_concentrations()``, then are merged with fill via
        ``fill_river_bgc_concentrations``.

        For ``{"name": "RIVR2O"}``, an additional ``discharge_accounting`` key
        selects ``"per_river"`` (samples RIVR2O's yearly export files via
        ``path``) or ``"total_discharge"`` (reads concentrations already
        precomputed per GloFAS station, no ``path`` needed). Left unset,
        this auto-selects based on ``source["name"]``.
    bgc_model : type[BGCModel], optional
        The BGC model class defining the ordered tracer axis and tracer
        metadata of the output when ``include_bgc=True``. Defaults to
        :class:`BGCMarbl`. Ignored when ``include_bgc=False`` (the axis is
        then just ``temp`` / ``salt``).
    model_reference_date : datetime, optional
        Reference date for the ROMS simulation. Default is January 1, 2000.
    surface_forcing_source : dict, optional
        ERA5 source dict (e.g. ``{"name": "ERA5", "path": ...}``) specifying
        where to sample air temperature from at each river's injection
        point(s), used to derive river temperature. When not provided,
        river temperature keeps its flat default from ``BGCMarbl.river_defaults()``.

        Always samples real (non-climatological) ERA5 air temperature --
        like every other river tracer, river temperature is written onto
        the single ``river_time`` axis shared by the whole ``river_tracer``
        array, so it has no independent climatology setting of its own.
        Whether the stored result ends up climatological is decided by the
        discharge data / ``convert_to_climatology`` when ``include_bgc`` is
        ``False``, or by the BGC dataset's own time axis requirements
        (``requires_calendar_discharge_time``) when BGC is included, since
        that can force a climatological discharge record onto a real
        calendar-year axis. Not by this parameter.
    river_temp_smoothing_window_days : float, optional
        Length (days) of the rolling-mean window applied to air temperature
        before using it as a river temperature estimate. Defaults to 30 (one month). The
        result is also floored at 0 degC, since flowing water doesn't track
        air temperature below freezing. This is a deliberately simple,
        zero-calibration placeholder, not a physically complete model.
    indices : dict[str, list[tuple[int, int]]], optional
        A dictionary specifying the river indices for each river to be included in the river forcing. This parameter is optional. If not provided,
        the river indices will be automatically determined based on the grid and the source dataset. If provided, it allows for explicit specification
        of river locations. The dictionary structure consists of river names as keys, and each value is a list of tuples. Each tuple represents
        a pair of indices corresponding to the `eta_rho` and `xi_rho` grid coordinates of the river.

        Example:
            indices = {
                'Hvita(Olfusa)': [(8, 6), (7, 6)],
                'Thjorsa': [(8, 6)],
                'JkulsFjll': [(11, 12)],
                'Lagarfljot': [(9, 13), (8, 13), (10, 13)],
                'Bruara': [(8, 6)],
                'Svarta': [(12, 9)]
            }

        In the example, the dictionary provides the river names as keys, and the values are lists of tuples, where each tuple represents the
        `(eta_rho, xi_rho)` indices for a river location.

        Only the rivers named in ``indices`` are included: it replaces the
        automatic discovery. To change one river, read the automatic result
        from the ``indices`` attribute of a ``RiverForcing`` created without
        this argument, edit that dictionary, and pass it back.

        Each river's discharge is split evenly over its listed cells
        (``river_fraction = 1 / len(cells)``), and each cell must be a coastal
        land cell: a land cell with at least one wet neighbor, as UCLA-ROMS
        requires. Rivers that share a cell are merged into one ``overlap_*``
        river.

        Without ``indices``, each river's whole discharge enters the single
        coastline cell nearest its mouth. At high resolution this can be too
        much water for one cell. For example, a discharge of 3,850 m3/s into
        one cell of a 2 km grid is about 83 m/day through that cell, which can
        drive salinity negative in a shallow cell and make the run fail days
        later, so a short test run does not reveal it. On an 8 km grid the
        same discharge is about 5 m/day. Before a long run, divide each
        river's discharge by the area of its river cell, and spread large
        rivers over several coastline cells with ``indices``.
    coast_snap_buffer_km : float, optional
        Maximum distance (in km) between a river mouth and the nearest
        coastal grid cell. River stations farther than this threshold are
        excluded in mapping. Defaults to ``None``, which uses the dataset's
        own default (50 km for GloFAS, 200 km for Dai). Can be overridden
        for domains where the default is inappropriate.
    domain_edge_buffer : int, optional
        Number of grid cells to include beyond the domain boundary when
        searching for relevant rivers. Defaults to 20. For small
        high-resolution domains, a smaller value (e.g. 5) may be more
        appropriate.
    min_discharge_m3s : float, optional
        Minimum time-mean discharge (m3/s); rivers below it are kept with
        zero discharge. Defaults to ``None``, which uses the source dataset's
        ``MIN_DISCHARGE_M3S`` (1.0 m3/s for GloFAS, disabled for Dai). Set to
        0 to disable.
    convention : {"ucla", "myroms"}, optional
        ROMS version the river forcing is written for. ``"myroms"`` writes the point
        sources read by myroms (https://www.myroms.org, ``frc_rivers.cdl``): as in
        UCLA-ROMS, a river cell's discharge flows equally through its faces with ocean
        cells, written as set by ``myroms_point_source``. Only ocean cells inside the
        domain (not on its outer rows and columns) count as coast for placing rivers,
        since myroms sources cannot be on the outermost rows and columns.
        ``river_Vshape`` is uniform over the vertical levels and can be replaced in
        ``ds`` before saving. Needs the grid's number of vertical levels ``N``. BGC
        tracers are not supported, and ``plot`` is not available. Defaults to
        ``"ucla"``.
    myroms_point_source : {"LwSrc", "LuvSrc"}, optional
        How the rivers enter myroms, for ``convention="myroms"`` only:

        - ``"LwSrc"`` (the default): no momentum, as a source in the ocean cell next to
          each face (``river_direction`` 2), with positive ``river_transport``.
          Sources in the same ocean cell are combined, with their transport summed
          and their temperature and salinity weighted by transport.
        - ``"LuvSrc"``: with momentum, as a source on each u-face
          (``river_direction`` 0) or v-face (1), with ``river_transport`` negative
          for flow in the negative xi or eta direction.

        The same option must be set in myroms (``LwSrc`` or ``LuvSrc`` in
        ``ocean.in``).
    """

    grid: Grid
    """Object representing the grid information."""
    start_time: datetime
    """Start time of the desired river forcing data."""
    end_time: datetime
    """End time of the desired river forcing data."""
    source: RawDataSource | None = None
    """Dictionary specifying the source of the river forcing data."""
    convert_to_climatology: str = "if_any_missing"
    """Determines when to compute climatology for river forcing."""
    include_bgc: bool = False
    """Whether to include BGC tracers."""
    bgc_source: dict | BgcSource | None = None
    """Primary and fill BGC dataset configuration.

    Accepts a plain dict on input; normalized to a validated ``BgcSource`` model
    (or ``None`` when ``include_bgc`` is False) during initialization.
    """
    bgc_model: type[BGCModel] = BGCMarbl
    """The BGCModel subclass defining the ordered ``ntracers`` axis and tracer
    metadata when ``include_bgc=True``. Inert when ``include_bgc=False`` (the
    axis is then just temp/salt). Unlike ``BoundaryForcing`` /
    ``InitialConditions`` this is non-Optional: rivers always have a working
    default (constant fill values), so there is no "BGC requested but no
    model" error state for ``None`` to represent."""
    model_reference_date: datetime = datetime(2000, 1, 1)
    """Reference date for the ROMS simulation."""

    surface_forcing_source: RawDataSource | None = None
    """ERA5 source dict used to sample air temperature at each river's
    injection point(s) and derive river temperature. See class docstring for
    climatology behavior. When ``None``, river temperature keeps its flat
    default."""

    river_temp_smoothing_window_days: float = 30.0
    """Length of the rolling-mean window (days) used to smooth air temperature
    before it's used as a river temperature estimate. Approximates a river's thermal inertia
    without fitting to any observed river-temperature data."""

    indices: dict[str, list[tuple[int, int]]] | None = None
    """A dictionary of river indices.

    If not provided during initialization, it will be automatically determined based on
    the grid and the source dataset.
    """
    ds: xr.Dataset = field(init=False, repr=False)
    """An xarray Dataset containing post-processed variables ready for input into
    ROMS."""

    climatology: bool = field(init=False, repr=False)
    """Indicates whether the final river forcing is climatological."""

    coast_snap_buffer_km: float | None = None
    """Maximum distance (in km) between a river mouth and the nearest coastal
    grid cell. River stations farther than this threshold are excluded in mapping.
    ``None`` will use the dataset's default (50km for GloFAS, 200km for Dai) or it
    can be overridden by the user for domains where the default is inappropriate."""

    domain_edge_buffer: int = 20
    """Number of grid cells to include beyond the domain boundary when
    searching for relevant rivers. Defaults to 20. For small high-resolution
    domains, a smaller value (e.g. 5) may be more appropriate."""

    min_discharge_m3s: float | None = None
    """Minimum time-mean discharge (m3/s); rivers below it are kept with zero
    discharge. ``None`` uses the source dataset's ``MIN_DISCHARGE_M3S``; 0
    disables it. See ``_resolve_min_discharge``."""

    convention: Literal["ucla", "myroms"] = "ucla"
    """ROMS version the river forcing is written for."""

    myroms_point_source: Literal["LwSrc", "LuvSrc"] | None = None
    """How the rivers enter myroms; ``"LwSrc"`` when ``None`` and
    ``convention="myroms"``."""

    _bgc_dataset: RiverBGCDataset | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Build ``self.ds`` from ``source`` (and ``bgc_source``, if BGC is enabled).

        Resolves river locations (auto-discovered or user-provided), builds
        volume/tracer forcing, resolves overlapping grid cells, orders rivers
        largest first by ``vol_stn`` (see ``_static_sort_keys``), and reassigns
        sequential 1-based ``nriver`` IDs in that order. The reassignment step
        guarantees that the auto-discovery path (``indices=None``) and the YAML
        round-trip path (``indices`` provided) produce the same ``river_index``
        values for the same physical rivers, even though they reach this point
        by different routes.
        """
        self._input_checks()
        data = self._get_data()
        self._river_name_prefix = data.name_prefix

        if self.indices is None:
            logging.info(
                "No river indices provided. Identifying all rivers within the ROMS domain "
                "and assigning each to the nearest coastal point."
            )
            target_coords = get_target_coords(self.grid)
            target_coords["mask"] = self.grid.ds.mask_rho
            # maximum dx in grid
            dx = (
                np.sqrt((1 / self.grid.ds.pm) ** 2 + (1 / self.grid.ds.pn) ** 2) / 2
            ).max()

            if self.coast_snap_buffer_km is not None:
                data.extract_relevant_rivers(
                    target_coords,
                    dx,
                    coast_snap_buffer_km=self.coast_snap_buffer_km,
                    domain_edge_buffer=self.domain_edge_buffer,
                )
            else:
                data.extract_relevant_rivers(
                    target_coords,
                    dx,
                    domain_edge_buffer=self.domain_edge_buffer,
                )
            updated_indices = self._move_rivers_to_closest_coast(target_coords, data)
            self.indices = updated_indices

        else:
            logging.info("Use provided river indices.")
            # Strip synthetic overlap rivers — they are recreated by
            # _handle_overlapping_rivers and don't exist in the source dataset.
            source_indices = {
                k: v
                for k, v in self.indices.items()
                if not k.startswith(OVERLAP_RIVER_PREFIX)
            }
            self.indices = source_indices
            check_river_locations_are_along_coast(
                self.grid.ds.mask_rho,
                source_indices,
                interior_only=self.convention == "myroms",
            )
            data.extract_named_rivers(source_indices)

        ds = self._create_river_forcing(data)
        ds = self._handle_overlapping_rivers(ds)
        # Largest rivers first, by a time-independent size, so the order and
        # river IDs do not depend on the requested time window.
        volume_means = ds["river_volume"].mean(dim="river_time")
        names = [str(n) for n in ds.river_name.values]
        sort_keys = self._static_sort_keys(names, data.static_river_size())
        sorted_nriver = sorted(
            range(len(names)), key=lambda i: (-sort_keys[i], names[i])
        )
        sorted_names = [names[i] for i in sorted_nriver]
        self.indices = {
            name: self.indices[name] for name in sorted_names if name in self.indices
        }
        ds = ds.isel(nriver=sorted_nriver)
        # Reassign sequential 1-based IDs in final sorted order
        ds = self._reindex_nriver(ds)

        # Per-river means are unchanged by the nriver reorder -- reuse them
        # instead of recomputing the reduction over river_time.
        mean_discharge = volume_means.values[sorted_nriver]
        ds = self._zero_rivers_below_min_discharge(ds, data, mean_discharge)

        if self.include_bgc and self.bgc_source is not None:
            ds = self._apply_bgc_tracers(ds)

        if self.surface_forcing_source is not None:
            ds = self._apply_river_temperature(ds)

        ds = self._write_indices_into_dataset(ds)
        self._validate(ds)

        for var_name in ds.data_vars:
            ds[var_name] = substitute_nans_by_fillvalue(ds[var_name], fill_value=0.0)

        if self.convention == "myroms":
            ds = self._to_myroms(ds)

        self.ds = ds

    def _input_checks(self):
        if self.convert_to_climatology not in VALID_CONVERT_TO_CLIMATOLOGY:
            raise ValueError(
                f'Invalid convert_to_climatology "{self.convert_to_climatology}". '
                f"Valid options: {', '.join(VALID_CONVERT_TO_CLIMATOLOGY)}."
            )
        if self.convention not in ["ucla", "myroms"]:
            raise ValueError("`convention` must be 'ucla' or 'myroms'.")
        if self.convention == "myroms":
            if self.include_bgc:
                raise ValueError("convention='myroms' does not support BGC tracers.")
            if self.grid.N is None:
                raise ValueError(
                    "convention='myroms' needs the number of vertical levels; "
                    "provide N (and the other vertical coordinate parameters) for the grid."
                )
            if self.myroms_point_source is None:
                self.myroms_point_source = "LwSrc"
            if self.myroms_point_source not in ["LwSrc", "LuvSrc"]:
                raise ValueError("`myroms_point_source` must be 'LwSrc' or 'LuvSrc'.")
        elif self.myroms_point_source is not None:
            raise ValueError(
                "`myroms_point_source` only applies to convention='myroms'."
            )
        self.bgc_model = validate_bgc_model(self.bgc_model)
        self.source = self._normalized_source()
        self.bgc_source = self._normalized_bgc_source()
        if self.bgc_source is not None:
            self.bgc_source.resolve_discharge_pairing(
                self.source["name"] if self.source is not None else None
            )
        self._validate_indices()
        self.surface_forcing_source = self._normalized_surface_forcing_source()

    def _normalized_source(self) -> RawDataSource:
        """Apply defaults to ``source`` and validate its required keys.

        Returns
        -------
        RawDataSource
            ``source`` with a ``"climatology"`` key always present, defaulting
            to ``False`` if not provided.

        Raises
        ------
        ValueError
            If ``source`` has no ``"name"``, an unrecognized ``"name"``
            (must be ``"DAI"`` or ``"GLOFAS"``), or is missing ``"path"``
            for a source other than ``"DAI"``.
        """
        source: RawDataSource = (
            self.source if self.source is not None else {"name": "DAI"}
        )

        if "name" not in source:
            raise ValueError("`source` must include a 'name'.")
        if source["name"] not in ("DAI", "GLOFAS"):
            raise ValueError("`source` 'name' must be 'DAI' or 'GLOFAS'.")
        if "path" not in source and source["name"] != "DAI":
            raise ValueError(
                "`source` must include a 'path' for all sources except 'DAI'."
            )

        # Set 'climatology' to False if not provided in 'source'
        return {**source, "climatology": source.get("climatology", False)}

    def _normalized_surface_forcing_source(self) -> RawDataSource | None:
        """Validate ``surface_forcing_source``.

        Returns ``None`` when not provided. Otherwise checks that
        ``"name"`` is ``"ERA5"`` -- currently the only source supported for
        sampling river temperature. The ARCO default path is applied later,
        by ``resolve_era5_source``, so ``"path"`` is left as-is here.

        Raises
        ------
        ValueError
            If ``surface_forcing_source`` has no ``"name"``, or if
            ``"name"`` is not ``"ERA5"``.
        """
        if self.surface_forcing_source is None:
            return None

        source = self.surface_forcing_source
        if "name" not in source:
            raise ValueError("`surface_forcing_source` must include a 'name'.")
        if source["name"] != "ERA5":
            raise ValueError(
                "`surface_forcing_source['name']` must be 'ERA5'; it is "
                "currently the only source supported for sampling river "
                "temperature."
            )

        return dict(source)

    def _normalized_bgc_source(self) -> BgcSource | None:
        """Validate ``bgc_source`` into a typed model when BGC is enabled.

        Returns ``None`` when BGC is disabled. Otherwise the input dict is
        validated into the discriminated ``BgcSource`` union, which applies the
        ``CONSTANTS`` default and rejects unknown names, missing RIVR2O paths,
        and unexpected keys.
        """
        if not self.include_bgc:
            if self.bgc_source is not None:
                logging.warning(
                    "`bgc_source` is ignored because `include_bgc` is False."
                )
            return None

        raw: Any = (
            self.bgc_source if self.bgc_source is not None else {"name": "CONSTANTS"}
        )
        if isinstance(raw, dict) and "path" in raw:
            # Normalize Path -> str so the stored config round-trips through YAML.
            raw = {**raw, "path": serialize_paths(raw["path"])}
        return _BGC_SOURCE_ADAPTER.validate_python(raw)

    def _validate_indices(self) -> None:
        """Validate the format of a provided ``indices`` mapping, if any."""
        if self.indices is None:
            return
        if not isinstance(self.indices, dict):
            raise ValueError("`indices` must be a dictionary.")

        # Ensure the dictionary contains at least one river
        if len(self.indices) == 0:
            raise ValueError(
                "The provided 'indices' dictionary must contain at least one river."
            )

        for river_name, river_data in self.indices.items():
            self._validate_river_index_entry(river_name, river_data)

    def _validate_river_index_entry(self, river_name, river_data) -> None:
        """Validate one ``indices`` entry: a river name and its list of locations."""
        if not isinstance(river_name, str):
            raise ValueError(f"River name `{river_name}` must be a string.")

        if not isinstance(river_data, list):
            raise ValueError(f"Data for river `{river_name}` must be a list of tuples.")
        if not river_data:
            raise ValueError(f"River `{river_name}` must have at least one location.")

        seen_tuples = set()
        # Ensure each element in the list is a tuple of length 2
        for idx_pair in river_data:
            if not isinstance(idx_pair, tuple) or len(idx_pair) != 2:
                raise ValueError(
                    f"Each item for river `{river_name}` must be a tuple of length 2 representing (eta_rho, xi_rho)."
                )

            eta_rho, xi_rho = idx_pair

            # Ensure both eta_rho and xi_rho are integers
            if not isinstance(eta_rho, int):
                raise ValueError(
                    f"First element of tuple for river `{river_name}` must be an integer (eta_rho), but got {type(eta_rho)}."
                )
            if not isinstance(xi_rho, int):
                raise ValueError(
                    f"Second element of tuple for river `{river_name}` must be an integer (xi_rho), but got {type(xi_rho)}."
                )

            # Check that eta_rho and xi_rho are within the valid range
            if not (0 <= eta_rho < len(self.grid.ds.eta_rho)):
                raise ValueError(
                    f"Value of eta_rho for river `{river_name}` ({eta_rho}) is out of valid range [0, {len(self.grid.ds.eta_rho) - 1}]."
                )
            if not (0 <= xi_rho < len(self.grid.ds.xi_rho)):
                raise ValueError(
                    f"Value of xi_rho for river `{river_name}` ({xi_rho}) is out of valid range [0, {len(self.grid.ds.xi_rho) - 1}]."
                )

            # Check for duplicate tuples for a single river
            if idx_pair in seen_tuples:
                raise ValueError(
                    f"Duplicate location {idx_pair} found for river `{river_name}`."
                )
            seen_tuples.add(idx_pair)

    def _get_data(self) -> RiverDataset:
        """Instantiate the discharge dataset for the configured ``source``.

        Returns
        -------
        RiverDataset
            A :class:`DaiRiverDataset` or :class:`GloFASRiverDataset`,
            depending on ``self.source["name"]``.

        Raises
        ------
        ValueError
            If ``self.source`` is ``None``.
        ValueError
            If ``self.source["name"]`` is not ``"DAI"`` or ``"GLOFAS"``.
        ValueError
            If ``self.source["name"]`` is ``"GLOFAS"`` and ``"path"`` is not
            provided in ``self.source``.
        """
        if self.source is None:
            raise ValueError("No source provided.")

        data: DaiRiverDataset | GloFASRiverDataset

        if self.source["name"] == "DAI":
            if "path" in self.source:
                data = DaiRiverDataset(
                    start_time=self.start_time,
                    end_time=self.end_time,
                    climatology=bool(self.source["climatology"]),
                    filename=str(self.source["path"]),
                )
            else:
                data = DaiRiverDataset(
                    start_time=self.start_time,
                    end_time=self.end_time,
                    climatology=bool(self.source["climatology"]),
                )
        elif self.source["name"] == "GLOFAS":
            if "path" not in self.source:
                raise ValueError('GloFAS source requires a "path" to be specified.')
            data = GloFASRiverDataset(
                start_time=self.start_time,
                end_time=self.end_time,
                climatology=bool(self.source["climatology"]),
                filename=str(self.source["path"]),
            )
        else:
            raise ValueError(
                'Only "DAI" and GLOFAS are valid options for source["name"].'
            )

        return data

    def _get_bgc_dataset(self) -> RiverBGCDataset:
        """Instantiate the BGC dataset for the configured ``bgc_source``.

        ``bgc_source`` is a validated ``BgcSourceModel`` (see ``_input_checks``),
        which knows how to build its own dataset.
        """
        if self._bgc_dataset is not None:
            return self._bgc_dataset

        bgc_source = self.bgc_source
        if not isinstance(bgc_source, BgcSourceModel):
            raise RuntimeError("bgc_source must be a validated BgcSource model.")
        self._bgc_dataset = bgc_source.build_dataset(
            start_time=self.start_time,
            end_time=self.end_time,
            bgc_model=self.bgc_model,
        )
        return self._bgc_dataset

    def _get_fill_defaults(self) -> dict[str, float]:
        """Load scalar fill concentrations for missing or non-finite BGC tracers."""
        bgc_source = self.bgc_source
        if not isinstance(bgc_source, BgcSourceModel):
            raise RuntimeError("bgc_source must be a validated BgcSource model.")
        return _FILL_DATASET_MAP[bgc_source.fill.name](
            bgc_model=self.bgc_model
        ).defaults

    def _get_river_sample_coords(
        self, river_names: list[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return mean lat/lon at each river's coastal injection point(s)."""
        if self.indices is None:
            raise RuntimeError("River indices are not set.")
        indices = self.indices
        lons = []
        lats = []
        for river_name in river_names:
            cell_lons = []
            cell_lats = []
            for eta_rho, xi_rho in indices[river_name]:
                cell_lons.append(float(self.grid.ds.lon_rho[eta_rho, xi_rho]))
                cell_lats.append(float(self.grid.ds.lat_rho[eta_rho, xi_rho]))
            lons.append(np.mean(cell_lons))
            lats.append(np.mean(cell_lats))
        lons_arr = np.asarray(lons)
        # Match ERA5 convention: ERA5 uses 0-360, so convert negative longitudes
        lons_arr = np.where(lons_arr < 0, lons_arr + 360, lons_arr)
        return lons_arr, np.asarray(lats)

    def _check_surface_forcing_source_coverage(self, tair: xr.DataArray) -> None:
        """Raise if the air-temperature source's real time range doesn't
        cover the requested ``start_time``/``end_time`` (within a small
        tolerance).

        In practice this should always pass, since ``_get_river_surface_temp``
        requests exactly ``self.start_time``/``self.end_time`` from the
        source -- this is a defensive check against an unexpectedly narrow
        result, not a check on user-supplied bounds.
        """
        surface_start = tair["time"].min().values
        surface_end = tair["time"].max().values
        requested_start = np.datetime64(self.start_time)
        requested_end = np.datetime64(self.end_time)
        tolerance = np.timedelta64(int(AIR_TEMP_COVERAGE_TOLERANCE_DAYS * 24), "h")
        if (
            surface_start - tolerance > requested_start
            or surface_end + tolerance < requested_end
        ):
            raise ValueError(
                f"The air-temperature source only covers {surface_start} to "
                f"{surface_end}, which does not fully cover this river "
                f"forcing's requested time range ({requested_start} to "
                f"{requested_end})."
            )

    def _get_river_surface_temp(
        self,
        ds: xr.Dataset,
        river_names: list[str],
        smooth_window_days: float | None = None,
    ) -> xr.DataArray:
        """Sample air temperature at each river's mouth coordinate.

        Builds a dataset for ``surface_forcing_source`` (see
        ``_resolve_surface_forcing_source``), then nearest-neighbor samples
        the raw source grid once per river via a KDTree
        (``_sample_tair_at_river_mouths``) -- not once per grid cell, since
        that scales both the sampling and the downstream ``.compute()`` with
        the number of grid cells a river occupies rather than the number of
        rivers, which is much slower for domains with multi-cell rivers.

        If the river forcing is climatological, the multi-year Tair record
        is first reduced to its own day-of-year climatology
        (``_climatological_river_temp``) before sampling onto the river's
        climatology days. Otherwise, Tair is aligned onto ``river_time`` via
        real-calendar nearest-time selection.

        Parameters
        ----------
        ds : xr.Dataset
            The in-progress river forcing dataset. Must already have
            ``river_time``/``abs_time`` coordinates assigned (i.e. called
            after ``_create_river_forcing``).
        river_names : list[str]
            River names in ``ds``'s ``nriver`` order (matches
            ``_get_river_sample_coords``' output order).
        smooth_window_days : float, optional
            If given, smooth ``Tair`` in time with ``_smooth_and_floor_air_temp``
            (rolling mean + 0 degC floor) after sampling. If None, returns
            the raw sampled ``Tair`` unmodified.

        Returns
        -------
        xr.DataArray
            ``Tair``-derived river temperature, dims ``(river_time, nriver)``, degC.
        """
        if self.surface_forcing_source is None:
            raise RuntimeError("`surface_forcing_source` is not set.")

        river_lons, river_lats = self._get_river_sample_coords(river_names)

        dataset_cls, resolved_path, river_lons, raw_tair_name, is_arco = (
            self._resolve_surface_forcing_source(river_lons)
        )
        # river_lons is only converted to 0-360 when `is_arco` -- a local
        # file's native convention isn't guessed.
        logging.info("Opening ERA5 source for river temperatures...")

        # No initial_slice_bounds: ARCO's chunks are one full lat/lon slab
        # per time step, so cropping shrinks the logical shape but not what
        # gets fetched. `_sample_points_chunkwise` bounds memory by
        # streaming chunks, not by pre-cropping the source.
        data = dataset_cls(
            filename=resolved_path,
            start_time=self.start_time,
            end_time=self.end_time,
            climatology=False,
            use_dask=True,
            var_names={"Tair": raw_tair_name},
            needs_lateral_fill=False,
            apply_post_processing=False,
        )

        tair = data.ds[data.var_names["Tair"]] - 273.15
        tair.attrs["units"] = "degrees C"

        river_tair = _sample_tair_at_river_mouths(
            tair,
            data.dim_names["latitude"],
            data.dim_names["longitude"],
            river_lons,
            river_lats,
            self.grid.straddle,
        )

        if smooth_window_days is not None:
            river_tair = _smooth_and_floor_air_temp(
                river_tair, "time", smooth_window_days
            )

        logging.info("Loading surface air temperature...")
        with ProgressBar():
            river_tair = river_tair.compute()

        if river_tair.isnull().any():
            nan_rivers = [
                river_names[i]
                for i in np.where(river_tair.isnull().any(dim="time").values)[0]
            ]
            raise ValueError(
                "Sampled air temperature contains NaN for river(s): "
                f"{nan_rivers}. Please check source data."
            )

        discharge_climatology = (
            str(ds.attrs.get(DISCHARGE_CLIMATOLOGY_ATTR, "")).lower() == "true"
        )

        discharge_climatology = (
            str(ds.attrs.get(DISCHARGE_CLIMATOLOGY_ATTR, "")).lower() == "true"
        )
        effective_climatology = self.climatology and not discharge_climatology

        if not effective_climatology:
            self._check_surface_forcing_source_coverage(river_tair)

        if effective_climatology:
            river_tair = _climatological_river_temp(river_tair, "time", ds["abs_time"])
        else:
            # Both sides are datetime64.
            river_tair = river_tair.sel(time=ds["abs_time"], method="nearest")

        if "time" in river_tair.dims:
            river_tair = river_tair.rename({"time": "river_time"})
        river_tair = river_tair.assign_coords(
            river_time=ds["river_time"], nriver=ds["nriver"]
        )
        if "time" in river_tair.coords:
            river_tair = river_tair.drop_vars("time")
        return river_tair

    def _resolve_surface_forcing_source(
        self, cell_lon: np.ndarray
    ) -> tuple[type[ERA5Dataset], str, np.ndarray, str, bool]:
        """Resolve ``surface_forcing_source`` to a dataset class, path, and
        raw ``Tair`` variable name.

        A thin, explicit dispatch on ``surface_forcing_source["name"]`` --
        mirrors the dispatch in ``_get_data`` (river source) and
        ``SurfaceForcing._get_data`` (``source["name"]``). ERA5 is currently
        the only supported source (as it is for ``SurfaceForcing``'s
        ``type="physics"``); adding another source means adding a branch
        here, not restructuring the caller.

        Also converts ``cell_lon`` to the source's native longitude
        convention, since this varies by source (ERA5 uses 0-360).

        Parameters
        ----------
        cell_lon : np.ndarray
            River grid-cell longitudes, in the ROMS grid's own convention.

        Returns
        -------
        dataset_cls : type[ERA5Dataset]
            The ``LatLonDataset`` subclass to instantiate.
        resolved_path : str
            The path to use, with the source's own default applied.
        cell_lon : np.ndarray
            ``cell_lon`` converted to the source's native longitude convention.
        raw_tair_name : str
            The dataset class's own raw name for ``Tair`` (e.g. ``"t2m"`` for
            local ERA5, ``"2m_temperature"`` for the ARCO archive), read off
            its ``var_names`` default rather than hardcoded, so the dataset
            can be told to load only ``Tair``.
        is_arco : bool
            Whether ``resolved_path`` points at the ARCO cloud archive.
        """
        surface_forcing_source = self.surface_forcing_source
        if surface_forcing_source is None:
            raise RuntimeError("`surface_forcing_source` is not set.")

        name = surface_forcing_source["name"]
        if name == "ERA5":
            path_value = cast("str | Path | None", surface_forcing_source.get("path"))
            resolved_path, is_arco, dataset_cls = resolve_era5_source(path_value)
            if is_arco:
                # ARCO's convention is known to be 0-360; a local extract's
                # isn't known in advance (may already be -180-180), so only
                # convert for ARCO.
                cell_lon = np.where(cell_lon < 0, cell_lon + 360, cell_lon)

            default_factory = next(
                f.default_factory for f in fields(dataset_cls) if f.name == "var_names"
            )
            if not callable(default_factory):
                raise RuntimeError(
                    f"{dataset_cls.__name__}.var_names has no default_factory."
                )
            raw_tair_name = default_factory()["Tair"]
            return dataset_cls, resolved_path, cell_lon, raw_tair_name, is_arco

        raise ValueError(
            f"`surface_forcing_source['name']` must be 'ERA5'; got {name!r}. "
            "ERA5 is currently the only source supported for sampling river "
            "temperature."
        )

    def _set_river_tracer_values(
        self, ds: xr.Dataset, tracer_name: str, values: xr.DataArray
    ) -> None:
        ntracer = int(np.where(ds.tracer_name.values == tracer_name)[0][0])
        ds["river_tracer"].loc[{"ntracers": ntracer}] = values

    def _apply_river_temperature(self, ds: xr.Dataset) -> xr.Dataset:
        """Overwrite the flat default river temperature with an air-temperature-
        based estimate.

        Only runs when ``surface_forcing_source`` is set. Otherwise the
        ``temp`` slice of ``river_tracer`` keeps the flat default written in
        ``_create_river_forcing`` (from ``BGCMarbl.river_defaults()``, or NaN
        pending BGC fill when ``include_bgc=True``).

        Parameters
        ----------
        ds : xr.Dataset
            The in-progress river forcing dataset, with ``river_tracer`` and
            final (post-sort) ``nriver``/``river_name`` coordinates already
            set.

        Returns
        -------
        xr.Dataset
            ``ds`` with the ``temp`` tracer overwritten in place.
        """
        river_names = [str(name) for name in ds.river_name.values]
        river_temp = self._get_river_surface_temp(
            ds, river_names, smooth_window_days=self.river_temp_smoothing_window_days
        )

        logging.info("Computing river temperature from surface air temperature...")
        with ProgressBar():
            river_temp = river_temp.compute()

        self._set_river_tracer_values(ds, "temp", river_temp.astype(np.float32))
        return ds

    def _apply_bgc_tracers(self, ds: xr.Dataset) -> xr.Dataset:
        """Apply BGC tracer concentrations from the primary source, with fill."""
        bgc_source = self.bgc_source
        if not isinstance(bgc_source, BgcSourceModel):
            raise RuntimeError("bgc_source must be a validated BgcSource model.")
        bgc_data = self._get_bgc_dataset()
        if isinstance(bgc_data, RiverTracerDefaultsDataset) and (
            bgc_source.fill.name == "CONSTANTS"
        ):
            fill_defaults = bgc_data.defaults
        else:
            fill_defaults = self._get_fill_defaults()

        if bgc_data.precomputed_concentrations:
            dynamic = self._extract_attached_concentrations(ds, bgc_data)
        else:
            dynamic = self._sample_dynamic_concentrations(ds, bgc_data)
        dynamic = _mask_invalid_dynamic_bgc_concentrations(
            dynamic,
            fill_value=bgc_data.fill_value,
        )
        if bgc_data.temporal_interpolation == "calendar_year":
            dynamic = interpolate_dynamic_bgc_by_calendar_year(dynamic, ds["abs_time"])
        merged = fill_river_bgc_concentrations(
            dynamic,
            fill_defaults,
            ds.tracer_name.values,
            ds["river_volume"],
        )
        # Build full tracer array at once instead of assigning slice by slice
        tracer_arrays = []
        for idx, tracer_name in enumerate(ds.tracer_name.values):
            if str(tracer_name) in merged:
                tracer_arrays.append(merged[str(tracer_name)])
            else:
                tracer_arrays.append(ds["river_tracer"].isel(ntracers=idx))

        ds["river_tracer"] = (
            xr.concat(tracer_arrays, dim="ntracers")
            .assign_coords(ntracers=ds["river_tracer"].ntracers)
            .astype(np.float32)
            .transpose("river_time", "ntracers", "nriver")
        )
        return ds

    def _extract_attached_concentrations(
        self, ds: xr.Dataset, bgc_data: RiverBGCDataset
    ) -> dict[str, xr.DataArray]:
        """Read a precomputed source's tracer values back out of
        ``ds["river_tracer"]``.

        They were attached per station by
        ``_attach_precomputed_station_concentrations`` and merged by
        ``_handle_overlapping_rivers``. Any tracer never actually attached is
        still NaN here, which the fill logic in ``_apply_bgc_tracers``
        correctly treats as "use fill defaults".
        """
        tracer_names_arr = ds.tracer_name.values
        return {
            tracer_name: ds["river_tracer"]
            .isel(ntracers=_tracer_index(tracer_names_arr, tracer_name))
            .drop_vars(["tracer_name", "tracer_unit", "tracer_long_name"])
            for tracer_name in bgc_data.provided_tracers
            if tracer_name in tracer_names_arr
        }

    def _sample_dynamic_concentrations(
        self, ds: xr.Dataset, bgc_data: RiverBGCDataset
    ) -> dict[str, xr.DataArray]:
        """Sample the BGC source at each river's coastal injection point(s)."""
        river_names = [str(name) for name in ds.river_name.values]
        lons, lats = self._get_river_sample_coords(river_names)
        return bgc_data.forcing_concentrations(
            ds["river_volume"],
            ds["abs_time"],
            lons,
            lats,
            straddle=self.grid.straddle,
            river_names=river_names,
        )

    def _move_rivers_to_closest_coast(self, target_coords, data):
        """Move river mouths to the closest coastal grid cell.

        Uses cKDTree for nearest-neighbor lookup instead of pairwise distance computation,
        making it significantly faster for large river datasets

        Parameters
        ----------
        target_coords : dict
            A dictionary containing the following keys:
            - "lon" (xarray.DataArray): Longitude coordinates of the target grid points.
            - "lat" (xarray.DataArray): Latitude coordinates of the target grid points.
            - "straddle" (bool): A flag indicating whether the river mouth crosses the
            International Date Line.

        data : RiverDataset
            the river dataset that contains the dataset and related variables. It must have
            the following attributes:
            - `ds`: The dataset containing river information.
            - `var_names`: A dictionary of variable names in the dataset (e.g.,
            longitude, latitude, station names).

        Returns
        -------
        indices : dict[str, list[tuple]]
            A dictionary consisting of river names as keys, and each value is a list
            of tuples. Each tuple represents a pair of indices corresponding to the
            `eta_rho` and `xi_rho` grid coordinates of the river.
        """
        from roms_tools.setup.utils import (
            build_kdtree_from_latlon,
            query_kdtree_nearest,
        )

        # Retrieve longitude and latitude of river mouths.
        river_lon = data.ds[data.var_names["longitude"]].values
        river_lat = data.ds[data.var_names["latitude"]].values

        # Adjust longitude based on whether it crosses the International Date Line (straddle case).
        if target_coords["straddle"]:
            river_lon = np.where(river_lon > 180, river_lon - 360, river_lon)
        else:
            river_lon = np.where(river_lon < 0, river_lon + 360, river_lon)

        # Identify coastal grid cells — land cells adjacent to ocean. Must use the
        # same definition as check_river_locations_are_along_coast so that a
        # YAML round-trip accepts every location chosen here.
        coast = find_coastal_cells(
            self.grid.ds.mask_rho.values, interior_only=self.convention == "myroms"
        )

        # Get eta, xi indices and lat/lon of coastal cells
        coast_eta, coast_xi = np.where(coast)
        grid_lat = target_coords["lat"].values
        grid_lon = target_coords["lon"].values
        coast_lat = grid_lat[coast_eta, coast_xi]
        coast_lon = grid_lon[coast_eta, coast_xi]

        # Find the indices of the closest coastal grid cell to the river mouth using kdtree.
        tree = build_kdtree_from_latlon(coast_lat, coast_lon)
        station_names = data.ds[data.var_names["name"]].values

        eta_argmin, xi_argmin, _ = query_kdtree_nearest(
            tree,
            river_lat,
            river_lon,
            coast_eta,
            coast_xi,
            labels=list(station_names),
        )
        river_indices = {
            str(station_names[i]): [(int(eta_argmin[i]), int(xi_argmin[i]))]
            for i in range(len(station_names))
        }

        return river_indices

    def _create_river_forcing(self, data: RiverDataset):
        """Create river forcing data for volume flux and tracers (temperature, salinity,
        BGC tracers).

        This method computes the river volume flux and associated tracers (temperature, salinity, BGC tracers)
        based on the provided input data. It generates a new `xarray.Dataset` that contains:
        - `river_volume`: The river volume flux, calculated as the product of river flux and a specified ratio, with units of m³/s.
        - `river_tracer`: A tracer array containing temperature, salinity, and BGC tracer values for each river over time.

        The method also handles climatological adjustments for missing or incomplete data, depending on the `convert_to_climatology` setting.

        Parameters
        ----------
        data : RiverDataset
            A river dataset providing the necessary data and variables for river forcing creation, with the following attributes:
            - `ds`: The dataset containing the river flux, ratio, and other related variables.
            - `var_names`: A dictionary mapping variable names (e.g., `"flux"`, `"ratio"`, `"name"`) to the corresponding variable names in the dataset.
            - `dim_names`: A dictionary mapping dimension names (e.g., `"time"`, `"station"`) to the corresponding dimension names in the dataset.

        Returns
        -------
        xr.Dataset
            A new `xarray.Dataset` containing the computed river forcing data. The dataset includes:
            - `river_volume`: A `DataArray` representing the river volume flux (m³/s).
            - `river_tracer`: A `DataArray` representing tracer data for temperature, salinity and BGC tracers (if specified) for each river over time.
        """
        source = self.source
        if source is None:
            raise RuntimeError("source must be set.")
        if source["climatology"]:
            self.climatology = True
        else:
            if self.convert_to_climatology in ["never", "if_any_missing"]:
                data_ds = data.select_relevant_times(data.ds)
                if self.convert_to_climatology == "if_any_missing":
                    if data_ds[data.var_names["flux"]].isnull().any():
                        data.compute_climatology()
                        self.climatology = True
                    else:
                        data.ds = data_ds
                        self.climatology = False
                else:
                    data.ds = data_ds
                    self.climatology = False
            elif self.convert_to_climatology == "always":
                data.compute_climatology()
                self.climatology = True

        ds = xr.Dataset()

        # Tracer metadata
        # The single seam defining the file's ordered ntracers axis. A future
        # schema-driven axis (e.g. PR #673's CDRTracerSchema for CDR_LITE
        # runs, where rivers would carry zero for every CDR tracer) plugs in
        # here by passing its own ordered name list via `tracer_names=`.
        ds = add_tracer_metadata_to_ds(
            ds,
            self.include_bgc,
            tracer_names=self.bgc_model.TRACER_NAMES if self.include_bgc else None,
        )

        # River volume
        river_volume = (
            data.ds[data.var_names["flux"]] * data.ds[data.var_names["ratio"]]
        ).astype(np.float32)
        river_volume = river_volume.rename(
            {data.dim_names["time"]: "river_time", data.dim_names["station"]: "nriver"}
        )
        ds["river_volume"] = river_volume
        ds["river_volume"].attrs["long_name"] = "River volume flux"
        ds["river_volume"].attrs["units"] = "m^3/s"

        n_tracers = len(ds["tracer_name"])
        n_river_time = (
            len(ds["river_time"])
            if "river_time" in ds
            else river_volume.sizes["river_time"]
        )
        n_rivers = river_volume.sizes["nriver"]

        ds["river_tracer"] = xr.DataArray(
            np.zeros((n_river_time, n_tracers, n_rivers), dtype=np.float32),
            dims=("river_time", "ntracers", "nriver"),
        )
        ds["river_tracer"].attrs = {"long_name": "River tracer data"}

        if self.include_bgc:
            ds["river_tracer"] = ds["river_tracer"] * np.nan
            if self.bgc_source is not None:
                bgc = self._get_bgc_dataset()
                if bgc.precomputed_concentrations:
                    self._attach_precomputed_station_concentrations(ds, data, bgc)
        else:
            defaults = BGCMarbl.river_defaults()
            for ntracer in range(ds.ntracers.size):
                tracer_name = ds.tracer_name[ntracer].item()
                ds["river_tracer"].loc[{"ntracers": ntracer}] = defaults[tracer_name]

        # River names
        river_names = data.ds[data.var_names["name"]].rename(
            {data.dim_names["station"]: "nriver"}
        )
        river_names.attrs["long_name"] = "River name"
        ds = ds.assign_coords({"river_name": river_names})

        # River IDs
        nriver = xr.DataArray(np.arange(1, len(ds.nriver) + 1), dims="nriver")
        nriver.attrs["long_name"] = "River ID (1-based Fortran indexing)"
        ds = ds.assign_coords({"nriver": nriver})

        # River time
        ds["river_time"] = data.ds[data.dim_names["time"]].rename(
            {"time": "river_time"}
        )
        ds, time = add_time_info_to_ds(
            ds, self.model_reference_date, self.climatology, time_name="river_time"
        )
        ds = ds.assign_coords({"river_time": time})

        if self.climatology and self.bgc_source is not None:
            bgc = self._get_bgc_dataset()
            if bgc.requires_calendar_discharge_time:
                ds = expand_monthly_climatology_time_axis(
                    ds,
                    self.start_time,
                    self.end_time,
                    self.model_reference_date,
                    discharge_climatology_attr=DISCHARGE_CLIMATOLOGY_ATTR,
                )

        logging.info("Loading river discharge volume and tracer data from source...")
        with ProgressBar():
            ds["river_volume"] = ds["river_volume"].compute(keep_attrs=True)
            ds["river_tracer"] = ds["river_tracer"].compute(keep_attrs=True)

        return ds

    def _attach_precomputed_station_concentrations(
        self, ds: xr.Dataset, data: RiverDataset, bgc: RiverBGCDataset
    ) -> None:
        """Write a ``precomputed_concentrations`` BGC source's per-station
        values into ``ds["river_tracer"]`` in place, before overlap merging,
        so ``_handle_overlapping_rivers`` combines co-located stations
        correctly.
        """
        station_concentrations = bgc.extract_station_concentrations(data)
        tracer_names_arr = ds.tracer_name.values
        for tracer_name, values in station_concentrations.items():
            if tracer_name not in tracer_names_arr:
                continue
            values = values.transpose(
                data.dim_names["time"], data.dim_names["station"]
            ).values.astype(np.float32)
            ntracer_idx = _tracer_index(tracer_names_arr, tracer_name)
            ds["river_tracer"].loc[{"ntracers": ntracer_idx}] = values

    def _handle_overlapping_rivers(self, ds: xr.Dataset) -> xr.Dataset:
        """Detect and resolve overlapping river grid cell assignments.

        If multiple rivers are assigned to the same grid cell (i.e., overlapping index pairs),
        this method creates new uniquely named rivers that consolidate the contributions
        from all original rivers sharing that location. Each is named after its
        alphabetically first member ("overlap_<river>"), with "_2", "_3", ... added
        when that name repeats.

        For each overlapping grid cell:
        - A new river is registered in `self.indices` and appended to the dataset.
        - Its volume sums each member's volume times its fraction on that cell
          (``_source_volume_fraction``); its tracers are the volume-weighted mix.
        - Each member's own volume is reduced by the fraction it gave up.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset containing the existing river forcing fields, including:
            - `river_volume` : volume transport per river [river_time, nriver]
            - `river_tracer` : tracer concentration per river [river_time, ntracers, nriver]
            - `river_name`   : river name labels [nriver]

        Returns
        -------
        xr.Dataset
            A new dataset with overlapping rivers resolved and new entries added.
        """
        overlapping_rivers = self._get_overlapping_rivers()
        if not overlapping_rivers:
            return self._reduce_river_volumes(ds.copy())

        logging.info(
            f"Creating {len(overlapping_rivers)} synthetic river(s) to handle overlapping entries."
        )
        assert self.indices is not None

        # Name and register every overlap river first, so every owner is known.
        # Fixed group order so names match between auto-discovery and the
        # YAML-roundtrip path, whose dict-iteration orders differ.
        groups = sorted(
            overlapping_rivers.items(), key=lambda kv: (sorted(kv[1]), kv[0])
        )
        used_names = {str(n) for n in ds.river_name.values}
        new_rivers = []
        for idx_pair, river_list in groups:
            base = OVERLAP_RIVER_PREFIX + sorted(river_list)[0].replace(
                self._river_name_prefix, ""
            )
            name, k = base, 1
            while name in used_names:
                k += 1
                name = f"{base}_{k}"
            used_names.add(name)
            logging.debug(f"{name} at {idx_pair}: {', '.join(river_list)}")
            self.indices[name] = [idx_pair]
            new_rivers.append((name, tuple(idx_pair)))

        src_fraction = self._source_volume_fraction()
        name_to_idx = {name: i for i, name in enumerate(ds.river_name.values)}
        combined = [
            self._create_combined_river(
                ds,
                name,
                ds.sizes["nriver"] + i + 1,
                src_fraction[name][cell],
                name_to_idx,
            )
            for i, (name, cell) in enumerate(new_rivers)
        ]

        ds_reduced = self._reduce_river_volumes(ds.copy())
        ds_updated = xr.Dataset()
        ds_updated["river_volume"] = xr.concat(
            [ds_reduced["river_volume"], *(vol for vol, _ in combined)], dim="nriver"
        )
        ds_updated["river_tracer"] = xr.concat(
            [ds_reduced["river_tracer"], *(tr for _, tr in combined)], dim="nriver"
        )
        ds_updated.attrs = ds.attrs
        return ds_updated

    def _source_volume_fraction(self) -> TSourceVolumeFraction:
        """For each river in ``self.indices``: its grid cells and, per cell, the
        fraction of each source river's volume placed there.

        A source river with ``n`` cells places ``1/n`` of its volume on each; a
        cell shared by several sources belongs to their ``overlap_*`` river.
        Volume scaling, merged volumes, placement fractions and sort keys all
        derive from this.
        """
        assert self.indices is not None
        overlap_names = {
            name for name in self.indices if name.startswith(OVERLAP_RIVER_PREFIX)
        }
        owners = {
            tuple(cell): name for name in overlap_names for cell in self.indices[name]
        }
        src_fraction: TSourceVolumeFraction = {name: {} for name in self.indices}
        for src, cells in self.indices.items():
            if src in overlap_names:
                continue
            for cell in map(tuple, cells):
                owner = owners.get(cell, src)
                src_fraction[owner].setdefault(cell, {})[src] = 1 / len(cells)
        return src_fraction

    def _static_sort_keys(self, names: list[str], size: dict[str, float]) -> np.ndarray:
        """Time-independent size of each river in ``names`` after overlap merging:
        the sum of ``size`` over its source fractions (``_source_volume_fraction``).
        Rivers missing from ``size`` count as 0.
        """
        src_fraction = self._source_volume_fraction()
        return np.array(
            [
                sum(
                    fraction * size.get(src, 0.0)
                    for members in src_fraction.get(name, {}).values()
                    for src, fraction in members.items()
                )
                for name in names
            ]
        )

    def _resolve_min_discharge(self, data: RiverDataset) -> float | None:
        """Resolve the min-discharge floor (m3/s), or ``None`` if disabled.

        The user's ``min_discharge_m3s`` override wins when set; otherwise the
        source dataset's own ``MIN_DISCHARGE_M3S`` class default applies (the
        per-source value lives on the dataset class, alongside the source's
        preprocessing conventions -- e.g. 1.0 for GloFAS, ``None`` for Dai).
        """
        if self.min_discharge_m3s is not None:
            return self.min_discharge_m3s
        return data.MIN_DISCHARGE_M3S

    def _zero_rivers_below_min_discharge(
        self,
        ds: xr.Dataset,
        data: RiverDataset,
        mean_discharge: np.ndarray,
    ) -> xr.Dataset:
        """Set ``river_volume`` to 0 for rivers whose ``mean_discharge`` is below
        the resolved min-discharge floor (see ``_resolve_min_discharge``).

        Rivers keep their IDs and grid cells.
        """
        min_discharge = self._resolve_min_discharge(data)
        if min_discharge is None:
            return ds

        low = (mean_discharge < min_discharge) & (mean_discharge > 0)
        if low.any():
            logging.info(
                "Zeroing discharge of %d river(s) with mean discharge below %.2f m3/s.",
                int(low.sum()),
                min_discharge,
            )
            attrs = ds["river_volume"].attrs
            ds["river_volume"] = ds["river_volume"].where(
                ~xr.DataArray(low, dims="nriver"), 0.0
            )
            ds["river_volume"].attrs = attrs
        return ds

    @staticmethod
    def _reindex_nriver(ds: xr.Dataset) -> xr.Dataset:
        """Reassign sequential 1-based ``nriver`` IDs, preserving attrs."""
        return ds.assign_coords(
            nriver=xr.DataArray(
                np.arange(1, ds.sizes["nriver"] + 1),
                dims="nriver",
                attrs=ds["nriver"].attrs,
            )
        )

    def _get_overlapping_rivers(self) -> TRiverIndex:
        """Identify grid cells shared by multiple rivers.

        Scans through the river indices and finds all grid cell indices
        (as tuples) that are associated with more than one river.

        Returns
        -------
        overlapping_rivers : dict[tuple[int, int], list[str]]
            A dictionary mapping grid cell indices (eta_rho, xi_rho) to a list
            of river names that overlap at that grid cell.
        """
        if self.indices is None:
            return {}

        index_to_rivers: TRiverIndex = defaultdict(list)

        # Collect all index pairs used by multiple rivers
        for river_name, index_list in self.indices.items():
            for idx_pair in index_list:
                index_to_rivers[idx_pair].append(river_name)

        overlapping_rivers = {
            idx: names for idx, names in index_to_rivers.items() if len(names) > 1
        }

        return overlapping_rivers

    def _create_combined_river(
        self,
        ds: xr.Dataset,
        name: str,
        new_nriver: int,
        members: dict[str, float],
        name_to_idx: dict[str, int],
    ) -> tuple[xr.DataArray, xr.DataArray]:
        """Create a combined river entry from multiple overlapping rivers.

        This method generates a synthetic river by merging contributions from several rivers
        that map to the same grid cell. It performs a weighted sum of river volumes and
        computes volume-weighted averages of tracer concentrations.

        Parameters
        ----------
        ds : xr.Dataset
            Dataset containing river data, including `river_volume`, `river_tracer`, and `river_name`.
        name : str
            Name for the new synthetic river Derived from the first contributing river
            name with the dataset prefix removed (e.g., "overlap_Mississippi" for Dai/Trenberth,
            "overlap_12.5N_34.2E" for GloFAS coordinate-based names).
        new_nriver : int
            Index for the new river along the nriver dimension.
        members : dict[str, float]
            Contributing river names mapped to the fraction of their volume placed
            on the shared cell (from ``_source_volume_fraction``).
        name_to_idx : dict
            It's a dictionary built from the river_name coordinate of the dataset,
            mapping each river's name (string) to its integer position along the nriver dimension.

        Returns
        -------
        combined_river_volume : xr.DataArray
            The total river volume at the overlapping grid cell, as a new 1-entry DataArray with updated coordinates.
        combined_river_tracer : xr.DataArray
            The volume-weighted tracer concentration at the overlapping grid cell,
            as a new 1-entry DataArray with updated coordinates.
        """
        contributing_indices = [name_to_idx[rname] for rname in members]
        weighted_volumes = xr.concat(
            [
                (ds["river_volume"].isel(nriver=idx) * fraction).astype("float64")
                for idx, fraction in zip(contributing_indices, members.values())
            ],
            dim="tmp",
        )
        combined_river_volume = weighted_volumes.sum(dim="tmp", skipna=True)

        # Volume-weighted sum of river tracer contributions at the overlapping location
        weighted_tracers = xr.concat(
            [
                (ds["river_tracer"].isel(nriver=idx) * weight.fillna(0.0)).astype(
                    "float64"
                )
                for idx, weight in zip(contributing_indices, weighted_volumes)
            ],
            dim="tmp",
        )
        combined_river_tracer = (
            weighted_tracers.sum(dim="tmp", skipna=True) / combined_river_volume
        )
        # If combined_river_volume is 0.0, the result will be NaN. Replace with default for clarity.
        # This is mainly for plotting and to avoid confusing users—ROMS will ignore tracers with zero volume anyway.
        defaults = BGCMarbl.river_defaults()
        for ntracer in range(combined_river_tracer.sizes["ntracers"]):
            tracer_name = combined_river_tracer.tracer_name[ntracer].item()
            default = defaults[tracer_name]
            combined_river_tracer.loc[{"ntracers": ntracer}] = (
                combined_river_tracer.loc[{"ntracers": ntracer}].fillna(default)
            )

        # Expand, assign coordinates, and name for both volume and tracer
        combined_river_volume = combined_river_volume.expand_dims(nriver=1)
        combined_river_volume = combined_river_volume.assign_coords(
            nriver=[new_nriver], river_name=name
        )
        combined_river_tracer = combined_river_tracer.expand_dims(nriver=1)
        combined_river_tracer = combined_river_tracer.assign_coords(
            nriver=[new_nriver], river_name=name
        )

        return combined_river_volume, combined_river_tracer

    def _reduce_river_volumes(self, ds: xr.Dataset) -> xr.Dataset:
        """Reduce river volumes for rivers contributing to overlapping grid cells.

        Each river in ``ds`` keeps the sum of its own fractions on the cells it
        still owns (``_source_volume_fraction``).

        Parameters
        ----------
        ds : xr.Dataset
            Dataset containing `river_name` and `river_volume` variables.

        Returns
        -------
        ds : xr.Dataset
            Updated dataset with reduced river volumes.
        """
        if self.indices is None:
            raise ValueError(
                "`self.indices` must be set before calling _reduce_river_volumes"
            )

        src_fraction = self._source_volume_fraction()
        names = [str(n) for n in ds["river_name"].values]
        scale_factors = np.ones(len(names), dtype=np.float64)
        for i, name in enumerate(names):
            if name in src_fraction:
                scale_factors[i] = sum(m[name] for m in src_fraction[name].values())

        # Apply all scale factors in a single operation
        attrs = ds["river_volume"].attrs
        ds["river_volume"] = ds["river_volume"] * xr.DataArray(
            scale_factors, dims="nriver"
        )
        ds["river_volume"].attrs = attrs

        return ds

    def _write_indices_into_dataset(self, ds):
        """Adds river location indices to the dataset as the "river_index" and
        "river_fraction" variables.

        This method creates new "river_index" and "river_fraction" variables using river station indices
        from `self.indices` and assigns them to the dataset. Builds numpy arrays first and wraps in
        xr.DataArray at the end, avoiding repeated xarray indexing overhead in the assignment loop.

        Each river spreads its volume evenly over its cells in
        ``_source_volume_fraction``; a river with no cells there is not placed.

        Parameters
        ----------
        ds : xarray.Dataset
            The dataset to which the "river_index" and "river_fraction" variables will be added.

        Returns
        -------
        xarray.Dataset
            The modified dataset with the "river_index" and "river_fraction" variables added.
        """
        river_index_arr = np.zeros(self.grid.ds.h.shape, dtype=np.float32)
        river_fraction_arr = np.zeros(self.grid.ds.h.shape, dtype=np.float32)

        river_names = ds["river_name"].values
        nriver_vals = ds["nriver"].values

        src_fraction = self._source_volume_fraction()

        for river_name, nriver_val in zip(river_names, nriver_vals):
            cells = src_fraction[str(river_name)]
            if not cells:
                continue
            cell_fraction = 1.0 / len(cells)
            for eta_index, xi_index in cells:
                river_index_arr[eta_index, xi_index] = nriver_val
                river_fraction_arr[eta_index, xi_index] = cell_fraction

        river_index = xr.DataArray(
            river_index_arr,
            dims=self.grid.ds.h.dims,
            attrs={"long_name": "River ID", "units": "none"},
        )
        river_fraction = xr.DataArray(
            river_fraction_arr,
            dims=self.grid.ds.h.dims,
            attrs={"long_name": "River volume fraction", "units": "none"},
        )

        ds["river_index"] = river_index
        ds["river_fraction"] = river_fraction
        ds = ds.drop_vars([v for v in ["lat_rho", "lon_rho"] if v in ds])

        return ds

    def _to_myroms(self, ds):
        """Convert to the point sources read by myroms (``frc_rivers.cdl``).

        As in UCLA-ROMS, each river cell is a land cell whose share of the river's
        volume flux flows equally through its faces with ocean cells. For ``LuvSrc``,
        each face becomes a source located by the face's u- or v-point indices, which
        number the faces between rho-points i-1 and i (or j-1 and j) as i (or j). For
        ``LwSrc``, the flux through each face enters the ocean cell behind it, and the
        sources in the same ocean cell are combined.
        """
        lwsrc = self.myroms_point_source == "LwSrc"
        river_index = ds["river_index"].values
        river_fraction = ds["river_fraction"].values
        eta, xi = np.nonzero(river_index)
        # interior ocean cells (river placement uses only these for myroms),
        # padded with land
        wet = np.pad(self.grid.ds.mask_rho.values[1:-1, 1:-1], 2) == 1

        # west, east, south and north neighbors: (d_eta, d_xi, direction)
        neighbors = [(0, -1, 0), (0, 1, 0), (-1, 0, 1), (1, 0, 1)]
        is_wet = [wet[eta + 1 + d_eta, xi + 1 + d_xi] for d_eta, d_xi, _ in neighbors]
        faces = np.sum(is_wet, axis=0)

        cell, xpos, epos, direction, sign = [], [], [], [], []
        for (d_eta, d_xi, dir_flag), wet_face in zip(neighbors, is_wet):
            n = wet_face.sum()
            cell.append(np.flatnonzero(wet_face))
            if lwsrc:
                # the ocean cell
                xpos.append(xi[wet_face] + d_xi)
                epos.append(eta[wet_face] + d_eta)
                direction.append(np.full(n, 2))
                sign.append(np.ones(n))
            else:
                xpos.append(xi[wet_face] + max(d_xi, 0))
                epos.append(eta[wet_face] + max(d_eta, 0))
                direction.append(np.full(n, dir_flag))
                sign.append(np.full(n, d_eta + d_xi))
        cell, xpos, epos, direction, sign = (
            np.concatenate(a) for a in [cell, xpos, epos, direction, sign]
        )
        order = np.lexsort((xpos, epos, river_index[eta[cell], xi[cell]]))
        cell, xpos, epos, direction, sign = (
            a[order] for a in [cell, xpos, epos, direction, sign]
        )

        ids = river_index[eta[cell], xi[cell]].astype(int)
        weight = sign * river_fraction[eta[cell], xi[cell]] / faces[cell]
        sources = ds.sel(nriver=ids).transpose("river_time", "ntracers", "nriver", ...)
        names = sources["river_name"].values.astype(str)
        transport = sources["river_volume"].values * weight
        tracer_names = ds["tracer_name"].values
        tracers = {
            name: sources["river_tracer"].values[:, _tracer_index(tracer_names, name)]
            for name in ["temp", "salt"]
        }

        if lwsrc:
            # one source per ocean cell
            _, first, group = np.unique(
                epos * wet.shape[1] + xpos, return_index=True, return_inverse=True
            )

            def total(a):
                out = np.zeros((a.shape[0], len(first)))
                np.add.at(out, (slice(None), group), a)
                return out

            combined = total(transport)
            for name, tracer in tracers.items():
                weighted = total(transport * tracer) / np.where(
                    combined > 0, combined, np.nan
                )
                # a cell without discharge takes the mean of its sources
                mean = total(tracer) / np.bincount(group)
                tracers[name] = np.where(combined > 0, weighted, mean)
            transport = combined
            names = np.array(
                [", ".join(dict.fromkeys(names[group == g])) for g in range(len(first))]
            )
            xpos, epos, direction = xpos[first], epos[first], direction[first]

        N = self.grid.N
        dims = ("river_time", "s_rho", "river")

        # keep the time coordinates and global attributes
        ds_myroms = ds.drop_vars(list(ds.data_vars)).drop_dims(["nriver", "ntracers"])
        ds_myroms["river"] = ("river", np.arange(1.0, len(xpos) + 1))
        ds_myroms["river"].attrs["long_name"] = "river runoff identification number"
        ds_myroms["river_name"] = ("river", names)
        ds_myroms["river_name"].attrs["long_name"] = "River name"
        ds_myroms["river_direction"] = ("river", direction.astype(float))
        ds_myroms["river_direction"].attrs = {
            "long_name": "river runoff grid-cell face flag",
            "flag_values": "0, 1, 2",
            "flag_meanings": "flow across U-face, flow across V-face, "
            "flow across W-face",
        }
        ds_myroms["river_Xposition"] = ("river", xpos.astype(float))
        ds_myroms["river_Xposition"].attrs = {
            "long_name": "river XI-position at RHO-points",
            "LuvSrc_meaning": "i-index grid cell of U- or V-face source/sink",
            "LwSrc_meaning": "i-index grid cell of W-face source/sink",
        }
        ds_myroms["river_Eposition"] = ("river", epos.astype(float))
        ds_myroms["river_Eposition"].attrs = {
            "long_name": "river ETA-position at RHO-points",
            "LuvSrc_meaning": "j-index grid cell of U- or V-face source/sink",
            "LwSrc_meaning": "j-index grid cell of W-face source/sink",
        }
        ds_myroms["river_Vshape"] = (("s_rho", "river"), np.full((N, len(xpos)), 1 / N))
        ds_myroms["river_Vshape"].attrs = {
            "long_name": "river runoff mass transport vertical profile",
            "requires": "must sum to 1 over the s_rho coordinate",
        }
        ds_myroms["river_transport"] = (("river_time", "river"), transport)
        ds_myroms["river_transport"].attrs = {
            "long_name": "river runoff vertically integrated mass transport",
            "units": "meter3 second-1",
            "positive": "LuvSrc: flow in positive u,v direction; "
            "LwSrc: flow into the RHO-cell",
        }
        for name, long_name in [
            ("temp", "river runoff potential temperature"),
            ("salt", "river runoff salinity"),
        ]:
            ds_myroms[f"river_{name}"] = (
                dims,
                np.repeat(tracers[name][:, np.newaxis, :], N, axis=1),
            )
            ds_myroms[f"river_{name}"].attrs = {"long_name": long_name}
        ds_myroms["river_temp"].attrs["units"] = "Celsius"

        ds_myroms = set_myroms_time(
            ds_myroms,
            "river_time",
            self.model_reference_date,
            ["river_transport", "river_temp", "river_salt"],
        )
        ds_myroms.encoding = ds.encoding

        return ds_myroms

    def _validate(self, ds):
        """Validates the dataset by checking for NaN values in river forcing data.

        Parameters
        ----------
        ds : xarray.Dataset
            The dataset to validate.

        Raises
        ------
        Warning
            If NaN values are found in any of the dataset variables, a warning message is logged.
        """
        var_name = "river_volume"
        da = ds[var_name]
        if da.isnull().any().values:
            logging.warning(
                f"NaNs detected in '{var_name}' and set to zero. This may indicate missing river data and affect model accuracy. "
            )
            if not self.climatology:
                logging.warning(
                    "Consider `convert_to_climatology='if_any_missing'` to fill missing values with climatological data."
                )

    def plot_locations(self, river_names: list[str] | str = INCLUDE_ALL_RIVER_NAMES):
        """Plots the original and updated river locations on a map projection.

        Parameters
        ----------
        river_names : list[str], or str, optional
            A list of release names to plot.
            If a string equal to "all", all rivers will be plotted.
            Defaults to "all".

        """
        if self.indices is None:
            return

        valid_river_names = list(self.indices or [])

        river_names = _validate_river_names(river_names, valid_river_names)
        if len(valid_river_names) > MAX_DISTINCT_COLORS:
            colors = assign_category_colors(river_names)
        else:
            colors = assign_category_colors(valid_river_names)

        field = self.grid.ds.mask_rho
        lon_deg = self.grid.ds.lon_rho
        lat_deg = self.grid.ds.lat_rho
        if self.grid.straddle:
            lon_deg = xr.where(lon_deg > 180, lon_deg - 360, lon_deg)
        field = field.assign_coords({"lon": lon_deg, "lat": lat_deg})

        vmax = 6
        vmin = 0
        cmap = plt.colormaps.get_cmap("Blues")
        kwargs = {"vmax": vmax, "vmin": vmin, "cmap": cmap}

        trans = get_projection(lon_deg, lat_deg)

        fig, ax = plt.subplots(1, 1, figsize=(5, 5), subplot_kw={"projection": trans})
        plot_2d_horizontal_field(field, kwargs=kwargs, ax=ax, add_colorbar=False)

        points: dict[str, dict] = {}
        for name in river_names:
            if name in self.indices:
                for i, (eta_index, xi_index) in enumerate(self.indices[name]):
                    lon = self.grid.ds.lon_rho[eta_index, xi_index].item()
                    lat = self.grid.ds.lat_rho[eta_index, xi_index].item()
                    key = name if i == 0 else f"_{name}_{i}"
                    points[key] = {
                        "lon": lon,
                        "lat": lat,
                        "color": colors[name],
                    }

        plot_location(
            grid_ds=self.grid.ds,
            points=points,
            ax=ax,
            include_legend=True,
        )
        ax.set_title("River locations")

    def plot(
        self,
        var_name: str = "river_volume",
        river_names: list[str] | str = INCLUDE_ALL_RIVER_NAMES,
    ):
        """Plots the river flux (e.g., volume, temperature, or salinity) over time for
        all rivers.

        This method generates a time-series plot for a specified river-related variable (such as river volume,
        river temperature, or river salinity) for each river in the dataset. It can handle climatology data
        as well as time series data, and customizes the x-axis and labels accordingly.

        Parameters
        ----------
        var_name : str, optional
            The variable to plot. It can be one of the following:

            - 'river_volume' : river volume flux.
            - 'river_temp' : river temperature (from river_tracer).
            - 'river_salt' : river salinity (from river_tracer).
            - 'river_PO4' : river PO4 (from river_tracer).
            - 'river_NO3' : river NO3 (from river_tracer).
            - 'river_SiO3' : river SiO3 (from river_tracer).
            - 'river_NH4' : river NH4 (from river_tracer).
            - 'river_Fe' : river Fe (from river_tracer).
            - 'river_Lig' : river Lig (from river_tracer).
            - 'river_O2' : river O2 (from river_tracer).
            - 'river_DIC' : river DIC (from river_tracer).
            - 'river_DIC_ALT_CO2' : river DIC_ALT_CO2 (from river_tracer).
            - 'river_ALK' : river ALK (from river_tracer).
            - 'river_ALK_ALT_CO2' : river ALK_ALT_CO2 (from river_tracer).
            - 'river_DOC' : river DOC (from river_tracer).
            - 'river_DON' : river DON (from river_tracer).
            - 'river_DOP' : river DOP (from river_tracer).
            - 'river_DOPr' : river DOPr (from river_tracer).
            - 'river_DONr' : river DONr (from river_tracer).
            - 'river_DOCr' : river DOCr (from river_tracer).
            - 'river_zooC' : river zooC (from river_tracer).
            - 'river_spChl' : river sphChl (from river_tracer).
            - 'river_spC' : river spC (from river_tracer).
            - 'river_spP' : river spP (from river_tracer).
            - 'river_spFe' : river spFe (from river_tracer).
            - 'river_spCaCO3' : river spCaCO3 (from river_tracer).
            - 'river_diatChl' : river diatChl (from river_tracer).
            - 'river_diatC' : river diatC (from river_tracer).
            - 'river_diatP' : river diatP (from river_tracer).
            - 'river_diatFe' : river diatFe (from river_tracer).
            - 'river_diatSi' : river diatSi (from river_tracer).
            - 'river_diazChl' : river diazChl (from river_tracer).
            - 'river_diazC' : river diazC (from river_tracer).
            - 'river_diazP' : river diazP (from river_tracer).
            - 'river_diazFe' : river diazFe (from river_tracer).

            The default is 'river_volume'.

        river_names : list[str], or str, optional
            A list of release names to plot.
            If a string equal to "all", all rivers will be plotted.
            Defaults to "all".

        """
        if self.convention == "myroms":
            raise NotImplementedError(
                "`plot` is not available for convention='myroms'; make the same "
                "RiverForcing with convention='ucla' to plot the river locations."
            )
        valid_river_names = list(self.indices or [])

        river_names = _validate_river_names(river_names, valid_river_names)
        if len(valid_river_names) > MAX_DISTINCT_COLORS:
            colors = assign_category_colors(river_names)
        else:
            colors = assign_category_colors(valid_river_names)

        discharge_climatology = (
            str(self.ds.attrs.get(DISCHARGE_CLIMATOLOGY_ATTR, "")).lower() == "true"
        )
        if self.climatology and not discharge_climatology:
            xticks = self.ds.month.values
            xlabel = "month"
        else:
            xticks = self.ds.abs_time.values
            xlabel = "time"

        if var_name == "river_volume":
            field = self.ds[var_name]
            units = f"${self.ds.river_volume.units}$"
            long_name = self.ds[var_name].long_name
        else:
            d = get_variable_metadata()
            var_name_wo_river = var_name.split("_")[1]
            field = (
                self.ds["river_tracer"]
                .isel(ntracers=self.ds.tracer_name == var_name_wo_river)
                .squeeze("ntracers")
            )
            units = d[var_name_wo_river]["units"]
            long_name = f"River {d[var_name_wo_river]['long_name']}"

        fig, ax = plt.subplots(1, 1, figsize=(9, 5))
        for name in river_names:
            nriver = np.where(self.ds["river_name"].values == name)[0].item()

            ax.plot(
                xticks,
                field.isel(nriver=nriver),
                marker=".",
                markersize=4,
                lw=1.5,
                label=name,
                color=colors[name],
            )

        ax.set_xticks(xticks)
        ax.set_xlabel(xlabel)
        if discharge_climatology or not self.climatology:
            n = len(self.ds.river_time)
            ticks = self.ds.abs_time.values[:: n // 6 + 1]
            ax.set_xticks(ticks)
        ax.set_ylabel(units)
        ax.set_title(long_name)
        ax.grid()
        ax.legend(loc="center left", bbox_to_anchor=(1.1, 0.5))

    def save(
        self,
        filepath: str | Path,
        format: NetCDFFormat = DEFAULT_NETCDF_FORMAT,
    ) -> None:
        """Save the river forcing to a NetCDF file.

        Parameters
        ----------
        filepath : Union[str, Path]
            The base path and filename for the output files.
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

        dataset_list = [self.ds]
        output_filenames = [str(filepath)]

        saved_filenames = save_datasets(
            dataset_list, output_filenames, format=format, convention=self.convention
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
        forcing_dict = to_dict(self, exclude=["climatology", "bgc_model"])
        # A class object is not YAML-serializable; store its registered name
        # (mirrors BoundaryForcing / InitialConditions).
        forcing_dict["RiverForcing"]["bgc_model"] = bgc_model_to_name(self.bgc_model)

        indices_data = forcing_dict.get("RiverForcing", {}).get("indices")
        if not indices_data:
            # If no indices, just write the dict as is
            write_to_yaml(forcing_dict, filepath)
            return

        # Convert tuple indices to string format for YAML
        serialized_indices: dict[str, str | list[str]] = {}
        for key, value in indices_data.items():
            serialized_indices[key] = [f"{tup[0]}, {tup[1]}" for tup in value]
        serialized_indices["_convention"] = "eta_rho, xi_rho"

        # Synthetic overlap rivers are recreated on load
        filtered_indices = {
            key: value
            for key, value in serialized_indices.items()
            if not key.startswith(OVERLAP_RIVER_PREFIX)
        }

        forcing_dict["RiverForcing"]["indices"] = filtered_indices

        write_to_yaml(forcing_dict, filepath)

    @classmethod
    def from_yaml(cls, filepath: str | Path) -> "RiverForcing":
        """Create an instance of the RiverForcing class from a YAML file.

        Parameters
        ----------
        filepath : Union[str, Path]
            The path to the YAML file from which the parameters will be read.

        Returns
        -------
        RiverForcing
            An instance of the RiverForcing class.
        """
        filepath = Path(filepath)

        grid = Grid.from_yaml(filepath)
        params = from_yaml(cls, filepath)

        # pop-if-present: YAML files written before the bgc_model field (e.g.
        # physics-only configs) resolve to the field default.
        bgc_model_name = params.pop("bgc_model", None)
        if bgc_model_name is not None:
            params["bgc_model"] = bgc_model_from_name(bgc_model_name)

        def convert_indices_format(indices):
            indices = {
                key: value for key, value in indices.items() if key != "_convention"
            }

            for river, index_list in indices.items():
                indices[river] = [tuple(map(int, idx.split(","))) for idx in index_list]

            return indices

        params["indices"] = convert_indices_format(params["indices"])

        return cls(grid=grid, **params)


def check_river_locations_are_along_coast(mask, indices, interior_only=False):
    """Check if the river locations are along the coast.

    This function checks if the river locations specified in the `indices` dictionary are located on coastal grid cells.
    A coastal grid cell is defined as a land grid cell adjacent to an ocean grid cell.

    Parameters
    ----------
    mask : xarray.DataArray
        A mask representing the land and ocean cells in the grid, where 1 represents ocean and 0 represents land.

    indices : dict
        A dictionary where the keys are river names, and the values are dictionaries containing the river's grid locations (`eta_rho` and `xi_rho`).
        Each entry should have keys `"eta_rho"` and `"xi_rho"`, which are lists of grid cell indices representing river mouth locations.

    interior_only : bool, optional
        Whether the adjacent ocean grid cell must be inside the domain, not on its
        outer rows and columns (as for myroms). Defaults to False.

    Raises
    ------
    ValueError
        If any river is not located on the coast.
    """
    # Use the same coast definition as the auto-discovery path
    # (find_coastal_cells). The previous xarray ``shift``-based implementation
    # produced NaN along the domain edges, so edge cells were never counted as
    # coast and RiverForcing.from_yaml rejected rivers that the auto-discovery
    # path had legitimately placed there.
    coast = find_coastal_cells(np.asarray(mask), interior_only=interior_only)

    for key, river_data in indices.items():
        for idx_pair in river_data:
            eta_rho, xi_rho = idx_pair

            # Check if the river location is along the coast
            if not coast[eta_rho, xi_rho]:
                raise ValueError(
                    f"River `{key}` is not located on the coast at grid cell ({eta_rho}, {xi_rho})."
                )


def _validate_river_names(
    river_names: list[str] | str, valid_river_names: list[str]
) -> list[str]:
    """
    Validate and filter a list of river names.

    Ensures that each river name exists in `valid_river_names` and limits the list
    to `MAX_RIVERS_TO_PLOT` entries with a warning if truncated.

    Parameters
    ----------
    river_names : list of str or INCLUDE_ALL_RIVER_NAMES
        Names of rivers to plot, or sentinel to include all.
    valid_river_names : list of str
        List of valid river names.

    Returns
    -------
    list of str
        Validated and truncated list of river names.

    Raises
    ------
    ValueError
        If any names are invalid.
    """
    return validate_names(
        river_names,
        valid_river_names,
        INCLUDE_ALL_RIVER_NAMES,
        MAX_RIVERS_TO_PLOT,
        label="river",
    )
