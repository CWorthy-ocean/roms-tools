# Release notes

<!-- towncrier release notes start -->

## 5.6.0

### Changes to Output

* `align_grids` no longer leaves wet child boundary points with land just inside them, where ROMS's Flather boundary condition pulls the sea level to 0. These points are now land, so child masks, and depths near them, can change along the edges. ([#762](https://github.com/CWorthy-ocean/roms-tools/pull/762))
* `align_grids` now updates the child grid's `mask_u` and `mask_v` to match its blended `mask_rho`, so the saved child grid and the velocities in forcing made for it can change near the open boundaries. ([#763](https://github.com/CWorthy-ocean/roms-tools/pull/763))
  * A child grid saved by an earlier version keeps its old velocity masks when read with `Grid(filename=...)`; rebuild it with `align_grids` or `Grid.from_yaml`.

### New Features

* `Grid` can take its topography from your own CSV or NetCDF file of `lat`, `lon`, and `z` with `topography_source={"name": "custom", "path": ...}`; the `Grid` docstring lists the file rules. ([#757](https://github.com/CWorthy-ocean/roms-tools/pull/757))
  * `Grid.plot_compare()` plots your data beside the grid's bathymetry, on the same map extent and color scale.

### Bug Fixes

* `ROMSOutput.regrid` now regrids the automatically added velocity partner (`v` when only `u` is requested, and vice versa) onto the requested depths; it was left on `s_rho`. ([#744](https://github.com/CWorthy-ocean/roms-tools/pull/744))
* `RiverForcing` now records `model_reference_date` as a global attribute of its dataset and saved file, like the other forcing classes. ([#758](https://github.com/CWorthy-ocean/roms-tools/pull/758))

### Miscellaneous

* `UpscaledCDR` no longer describes the `<parent>_DIC_difference_inside_<child>` diagnostic as double counting: under one-way nesting it measures perturbation that only the parent carries, simulated with the parent's coarser physics. ([#761](https://github.com/CWorthy-ocean/roms-tools/pull/761))

## 5.5.0

### Breaking Changes

* `Grid(filename=...)` no longer gives a grid file without a vertical coordinate the defaults `N=100`, `theta_s=5`, `theta_b=2` and `hc=300`; pass them for anything that needs depths, such as initial conditions, boundary and CDR forcing, BGC grooming or `plot_vertical_coordinate`. ([#753](https://github.com/CWorthy-ocean/roms-tools/pull/753))

### New Features

* Add `CarbonateSensitivity`, which computes the eta (dDIC/dALK) and beta (dDIC/dCO2) carbonate sensitivities from ROMS-MARBL control-run output and saves them to monthly files for CDR-LiTE. See the new "Making carbonate sensitivities for CDR-LiTE" example. ([#687](https://github.com/CWorthy-ocean/roms-tools/pull/687))
  * roms-tools now depends on PyCO2SYS (`>=1.8,<2`).
  * Pass the run's initial conditions file as `ic_path` when the history and BGC files hold averaged output, which has no record at the start time. Its time must be the start of the first averaging window.
  * Averaged output must come from ucla-roms 0.16.0 or later, which writes each record's averaging window (`avg_begin_time`, `avg_end_time`). Each averaged eta and beta record is stamped at the middle of its window, as ucla-roms stamps its averaged `_cdrgas` records, and the last window is repeated at the end of the run, so the files cover the whole run.
  * For runs of months or years, pass `use_dask=True`: eta and beta are then computed one record at a time as `save` writes each month, so memory use does not grow with the length of the run.
* `SurfaceForcing` accepts `"GLORYS"` as a source for surface-salinity restoring (`type="restoring"`, `restoring_forces=["sss"]`), giving a time-varying target from daily GLORYS files as monthly means (default) or daily records (`source["time_resolution"]`). ([#739](https://github.com/CWorthy-ocean/roms-tools/pull/739))
* Write inputs for myroms (the ROMS at https://www.myroms.org, often called Rutgers ROMS) with `convention="myroms"` in `Grid.save`, `InitialConditions`, `BoundaryForcing`, `SurfaceForcing`, `TidalForcing` and `RiverForcing`. ([#753](https://github.com/CWorthy-ocean/roms-tools/pull/753))
  * Grids made for myroms load with `Grid(filename=...)`, including its vertical coordinate options `vtransform` (1 or 2) and `vstretching` (1 to 5).
  * `Grid.save(..., convention="myroms")` adds the classic grid variables (`xl`, `el`, `dndx`, `dmde` and the psi-point variables) that myroms requires.
  * Rivers are written as `LwSrc` sources by default, or as `LuvSrc` sources with `myroms_point_source="LuvSrc"`.

### Bug Fixes

* Regenerate any grid you made with roms-tools 2.1.0 through 5.4.0 whose xi axis points westward anywhere, together with its forcing: the grid's `angle` was 180 degrees off in those cells, which reversed surface winds and the currents in initial-condition, boundary, tidal and nesting files there. ([#737](https://github.com/CWorthy-ocean/roms-tools/pull/737))
  * This includes grids rotated by more than about 90 degrees, large high-latitude grids rotated by less (a 3000 km grid centered at 70°N and rotated by 60 degrees has more than a tenth of its cells reversed), and grids that reach within about a degree of a pole, even unrotated.
  * To check a grid file, load it with `Grid(filename=...)`, which keeps the angle stored in the file and now logs a warning naming how many cells are reversed. Regenerate an affected grid from its parameters (`Grid(nx=..., ...)` or `Grid.from_yaml`), not from the file.
  * `ROMSOutput` rotates velocities to east and north with the grid's angle, so analyze output with the regenerated grid.
* Regenerate any child grid that extends beyond its parent grid over land and was aligned with roms-tools 3.3.0 through 5.4.0, along with its forcing: its depth `h` was NaN outside the parent, so ucla-roms stopped with a BLOWUP at the first step. ([#738](https://github.com/CWorthy-ocean/roms-tools/pull/738))
  * Those points now keep the child grid's own depth and mask, and `align_grids` logs a warning with their count.
  * `align_grids` now raises an error if any ocean point of the child grid lies outside the parent grid, including points behind a closed boundary; the error gives their index range. Such grids already had NaN depths at those points, so no working setup is affected.
* Regenerate the nesting file of any nested run whose child boundary file holds NaN: roms-tools 2.1.0 through 5.4.0 could map child boundary points where ucla-roms has only parent land to interpolate from. ([#740](https://github.com/CWorthy-ocean/roms-tools/pull/740))
  * Such points, mostly u- and v-points when the parent and child vertical grids differ, now take the parent indices of the nearest valid point on the same boundary.
  * If no point on a child boundary is valid, `make_nesting_info` now raises an error naming the boundary.
* `Grid(filename=...)` now loads grid files whose `title` attribute was not written by ROMS-Tools, instead of failing to read the domain center from it. ([#753](https://github.com/CWorthy-ocean/roms-tools/pull/753))
* `Grid` no longer silently replaces `theta_s=0`, `theta_b=0` or `hc=0` with its defaults: `hc=0` is now used, and a zero `theta_s` or `theta_b` raises an error. ([#753](https://github.com/CWorthy-ocean/roms-tools/pull/753))
* Fields interpolated in time from a climatology (initial conditions, the surface radiation correction, and BGC boundary forcing with a density interpolation method) are again computed in double precision, so with xarray 2026.12 or later they match what earlier xarray versions gave instead of differing in the last float32 digit. ([#754](https://github.com/CWorthy-ocean/roms-tools/pull/754))

### Improvements

* `ROMSOutput` takes the vertical coordinate from the model output when its grid has none. ([#753](https://github.com/CWorthy-ocean/roms-tools/pull/753))

### Miscellaneous

* Release-note fragments now go in `docs/changes/` instead of `changes/`. ([#736](https://github.com/CWorthy-ocean/roms-tools/pull/736))

## 5.4.0

### Breaking Changes

* `InitialConditions`, `BoundaryForcing`, `TidalForcing` and `SurfaceForcing` now raise a `ValueError` where regridding left NaN at ocean points, instead of silently writing 0 there; setups that built before may now fail. ([#719](https://github.com/CWorthy-ocean/roms-tools/pull/719))
  * The error names the variable and the number of such points, and suggests a likely cause.
  * Without dask it is raised at construction; with dask it is raised at `.save()`, possibly after a long compute, and the files that save started are removed, including any earlier file at an output path, which the save has already truncated.
  * `bypass_validation=True` restores the old behavior and writes 0 there.
  * A ROMS-restart (nesting) initial condition whose child grid reaches the parent's edge now raises: velocities there have no parent value.

### Changes to Output

* ESPER-derived tracers are now groomed by default, so ESPER initial conditions and boundary forcing change wherever cells are flagged; pass `groom=False` to `InitialConditions`/`BoundaryForcing` for the raw estimates. ([#715](https://github.com/CWorthy-ocean/roms-tools/pull/715))
  * A YAML written by roms-tools 5.0–5.3 has no `groom` key and loads with grooming on; add `groom: false` to its section to skip grooming.
* ESPER oxygen below 5.0 mmol/m³ now reads 5.0 (previously 2.0), matching MARBL's default `parm_o2_min`; there is no setting to restore 2.0. ([#715](https://github.com/CWorthy-ocean/roms-tools/pull/715))
* Initial conditions and boundary forcing change wherever the ROMS grid is deeper than its lat/lon source or ROMS parent: tracers below the source's bottom differ, velocities do not. ([#717](https://github.com/CWorthy-ocean/roms-tools/pull/717))
  * YAML files saved by earlier versions load with the new 25 m default; setting `bottom_fill_blend_m=float("inf")` restores the old output for GLORYS and CESM sources.
  * Nested initial conditions change too: #709's fixed 100 m blend and child-grid donors are replaced by the 25 m default and the parent's own columns; no setting reproduces 5.3.0's nested output, and `inf` gives the copy-down from before 5.3.0.
  * BGC fields from the WOA and GLODAP climatologies change below the source's seafloor in the same way; no setting reproduces WOA's earlier `deep_fill="annual_blend"` values below the seafloor.
* **ERA5 `qair` values change.** Specific humidity now uses ERA5's surface pressure (`sp`, or `msl` if `sp` is absent) instead of a fixed 1010 hPa, which biased `qair` by about 1% over the open ocean (usually high) and by more over land. ([#722](https://github.com/CWorthy-ocean/roms-tools/pull/722))
  * Streamed ARCO ERA5 picks up `surface_pressure` automatically.
  * A local ERA5 extract with neither `sp` nor `msl` keeps the 1010 hPa value and now logs a warning.
  * The three ERA5 physics zarr reference fixtures are regenerated (`qair` only).

### New Features

* New `bgc_check` and `bgc_groom` check or groom BGC tracers in a Dataset or NetCDF file, for analysis or one-off repair; `bgc_check` also accepts `InitialConditions`/`BoundaryForcing`. ([#715](https://github.com/CWorthy-ocean/roms-tools/pull/715))
  * Checks cover plausible bounds, nutrients and oxygen at their floor beside ordinary water, salinity-normalized spikes, ALK/DIC consistency, and oxygen above 1.25 times saturation, which is clipped.
  * Results are identical for any chunking or tiling.
* `InitialConditions` and `BoundaryForcing` take `groom` (default `True`) and `groom_settings`, optional overrides of the grooming thresholds and fill parameters; both are recorded in the YAML. ([#715](https://github.com/CWorthy-ocean/roms-tools/pull/715))
  * `groom_settings` is validated before any regridding; unknown keys or invalid values raise.
* `InitialConditions` and `BoundaryForcing` take `bottom_fill_blend_m`, the depth (m) below the source bottom over which tracers go from the column's own bottom value to the nearest same-depth source column's value. ([#717](https://github.com/CWorthy-ocean/roms-tools/pull/717))
  * `0` takes the neighbouring column's value right below the bottom, `inf` copies the bottom value down, and negative or NaN values raise.
  * The value is forwarded to BGC sources, written to the output file's attributes and kept in YAML.
* `SurfaceForcing(source={"name": "CONUS404"}, type="physics", correct_radiation=False, use_dask=True)`. ([#722](https://github.com/CWorthy-ocean/roms-tools/pull/722))
  * Streams from `s3://hytest/conus404/conus404_hourly.zarr`. This needs `s3fs`, which is added to the `stream` extra and `ci/environment.yml`.
  * Regridded with xESMF bilinear without extrapolation.
  * Winds are rotated from the WRF grid to east/north.
  * Net shortwave and downward longwave are differenced from the accumulations, matching ERA5's `ssr`/`strd`.
  * `qair` is computed from dewpoint and `PSFC`.
  * `rad_time` uses the same 30-minute offset as ERA5.
* New `roms_tools.datasets.curvilinear_datasets` module, with a `CurvilinearDataset` base and `CONUS404Dataset`, listed in the API docs. ([#722](https://github.com/CWorthy-ocean/roms-tools/pull/722))
* Points outside a curvilinear source's footprint are kept as `NaN`, not replaced by 0, so that they show where the source has no data. The output carries `nan_outside_source_footprint="True"`. `SurfaceForcing` skips its NaN-to-zero fill and its ocean-NaN validation for such sources. ([#722](https://github.com/CWorthy-ocean/roms-tools/pull/722))
  * `SurfaceForcing` logs a warning with the number of grid points outside the footprint, and raises when the grid lies entirely outside it.
  * Instead, a time step at which a variable is `NaN` at every grid point raises, for example a gap or `NaN` record in the source. The check is lazy, like the ocean-NaN check of #719, so with `use_dask=True` it is raised at `save()`, and partly written files are removed.
* `blend_surface_forcing(primary, fallback, *, grid, blend_width_km=0.0, blend_profile="smoothstep", time_align="exact", time_tolerance=None, on_missing_primary_var="error", fill_value=0.0)`. ([#723](https://github.com/CWorthy-ocean/roms-tools/pull/723))
  * **Inputs:** `SurfaceForcing` objects, `xarray.Dataset`s, or paths, globs or lists of NetCDF files written by `SurfaceForcing.save`. Files are read lazily in blocks of one day.
  * **Edge:** a hard edge by default. `blend_width_km` gives a one-sided feathered band inside the primary's footprint, with a smoothstep or linear profile. A feathered blend raises if the primary's variables have no point in common at the first time step.
  * **Checks:** the products must agree on grid shape, units, `model_reference_date` and `use_coarse_grid`. When their recorded grids are known, those must agree too, and must match `grid`.
  * **`grid` is required**, but can be left out when either input is a `SurfaceForcing`, whose grid is then used.
  * Its land mask means only land points are filled. A `NaN` left at an ocean point raises, as `SurfaceForcing` does since #719.
  * A missing grid is reported before any file is opened.
  * **Time alignment:**
  * The fallback's time axis is aligned with `exact` (the default), `nearest` or `linear`.
  * `nearest` requires a `time_tolerance`.
  * `linear` reads only the two records on either side of each target time.
  * **Radiation timing:** if the two products label radiation differently, the fallback's `swrad`/`lwrad` are re-timed by linear interpolation. The end value is held for the half step past either end of its record.
  * **Output attributes:** `fallback_source`, `blend_method`, `blend_width_km`, `blend_profile` (feathered only), `primary_coverage_fraction`, and `fallback_radiation_shift_s` (only when radiation was re-timed).
* `compute_blend_weights`, `layer_field(s)`, `align_fallback_time` and `coverage_fraction` are available for custom use. The first is in the API docs. ([#723](https://github.com/CWorthy-ocean/roms-tools/pull/723))
* **Rebuilding a blend.** A blend records how it was made in a `roms_tools_yaml` attribute: the grid, both products' settings and the blend arguments. ([#723](https://github.com/CWorthy-ocean/roms-tools/pull/723))
  * `blend_to_yaml` writes that record to a YAML file, and `blend_surface_forcing_from_yaml` rebuilds the blend from it. A product streamed from the cloud, such as CONUS404, needs `use_dask=True`.
  * The record holds each product's whole time range, so a blend of one month's files rebuilds the full period.
* `save_blended_surface_forcing(ds, filepath, *, group=True, format=...)` writes monthly (or yearly) files like `SurfaceForcing.save`, with the same encodings. ([#723](https://github.com/CWorthy-ocean/roms-tools/pull/723))
  * `abs_time` is written as float64 rather than int64, which ParallelIO cannot read.
  * CDF5 is available via `format="NETCDF3_64BIT_DATA"`.
  * `time` is written as an unlimited dimension, including for blends of saved files.
* Grooming checks accept a `soft_floor` band width, set through `groom_settings` (for example `{"checks": {"O2": {"soft_floor": 10.0}}}`); it is off by default. ([#729](https://github.com/CWorthy-ocean/roms-tools/pull/729))
  * Values between the floor and floor + band move down toward the floor, by at most 4/27 of the band, and never below it.
  * The floor value and values above the band are unchanged.
  * The setting is recorded in the file's `bgc_groom` attribute only when used, so files groomed without it are unchanged.

### Bug Fixes

* GLODAP BGC tracers are no longer dropped where GLODAP has no temperature or salinity (1.7–3.4 % of each tracer's values, mostly in the Arctic); the unit conversion uses that depth's mean density there. ([#717](https://github.com/CWorthy-ocean/roms-tools/pull/717))
  * GLODAP columns where one variable has no data at any depth are now treated as land and filled from neighbouring columns, instead of that variable being written as 0.
* Nested initial conditions no longer take below-bottom water from distant child columns because of #709's 50 m depth bins; each cell's donor is the nearest parent column deep enough for it. ([#717](https://github.com/CWorthy-ocean/roms-tools/pull/717))
* Initial conditions and boundary forcing from lat/lon sources (GLORYS, CESM, WOA, GLODAP) no longer copy a shallow source column's deepest water down to the ROMS bottom; tracers there now come from the nearest source column with water at that depth. ([#717](https://github.com/CWorthy-ocean/roms-tools/pull/717))
  * On the Pacific 12 km initial state this removes about 70 % of the temperature spikes found by the #715 spike test, and most columns with warm water at the bottom.
  * WOA BGC no longer fills every cell below the seafloor with the monthly 800 m or 1500 m value.
* GLODAP BGC initial conditions and boundary forcing no longer get 0 (or a NaN error from the lateral fill) where a variable has no data in a column that the others have, such as silicate in the Black Sea and DIC in Hudson Bay. Each variable is filled from its own data. ([#718](https://github.com/CWorthy-ocean/roms-tools/pull/718))
* GLODAP variables that have data in columns where NO3 has none (up to about 70 columns each for ALK, O2, T and S) keep those values instead of having them overwritten by the land fill. ([#718](https://github.com/CWorthy-ocean/roms-tools/pull/718))
* A dask `.save()` that fails during its compute no longer leaves partly written NetCDF files behind. ([#719](https://github.com/CWorthy-ocean/roms-tools/pull/719))
* N/A (new code). Issues fixed during review, before this PR: ([#723](https://github.com/CWorthy-ocean/roms-tools/pull/723))
  * a `NaN` in the fallback could remove a full-weight primary value;
  * variables only the fallback has skipped time alignment;
  * a `np.timedelta64` `time_tolerance` failed on a time axis in days;
  * float32 fields were promoted to float64 by the feathering weights;
  * every remaining `NaN`, including at ocean points, was zero-filled;
  * re-timing radiation left a `NaN` record at one end;
  * re-timed radiation was lined up on the fallback's time stamps, so any stamp the products did not share exactly became `NaN`;
  * `time_align="nearest"` without a tolerance accepted a fallback from any period.
* ESPER BGC fields are now estimated from in-situ temperature; feeding potential temperature made deep water too high in O2 and too low in silicate, ALK and DIC. ([#728](https://github.com/CWorthy-ocean/roms-tools/pull/728))
  * The bias grew with depth, reaching about +25 O2, −21 silicate and −28 ALK (µmol/kg) at 5 km against GLODAP bottle data.
  * Above ~2 km the change is within a few µmol/kg.
* Initial conditions, boundary, surface and tidal forcing no longer copy a source file's packed `valid_min`/`valid_max` onto written variables, which made netCDF4 readers mask valid values (for example NO3 below 1). ([#728](https://github.com/CWorthy-ocean/roms-tools/pull/728))
* ESPER-derived variables no longer carry salinity's attributes (`standard_name: sea_water_salinity`, PSU units, packed `valid_min`/`valid_max`). ([#728](https://github.com/CWorthy-ocean/roms-tools/pull/728))

### Improvements

* `SurfaceForcing` is split into per-source steps: normalise the source dict, build the dataset, regrid, then apply that source's radiation correction. The radiation-time shift and the NaN-outside-the-footprint handling now come from the dataset class (`rad_time_offset`, `nan_outside_footprint`) instead of the source name or type. ([#722](https://github.com/CWorthy-ocean/roms-tools/pull/722))
* The shared helpers `specific_humidity_from_dewpoint` and `bbox_indices_from_2d_latlon` move to `roms_tools/datasets/utils.py`, and `load_data` accepts `storage_options` for remote zarr stores. ([#722](https://github.com/CWorthy-ocean/roms-tools/pull/722))
* **Every `SurfaceForcing` dataset, and so every saved surface-forcing file, now carries its own recipe in a `roms_tools_yaml` global attribute.** It is the YAML that `to_yaml` writes, including any local source paths. This is what lets a blend of saved files record how they were made. Writing that YAML goes through a new `yaml_text` helper, and `write_to_yaml` now uses it too. ([#723](https://github.com/CWorthy-ocean/roms-tools/pull/723))
* `fill_nans_over_land` (`roms_tools/setup/utils.py`) takes an optional `override_hint`, so a caller other than the setup classes can name its own way to skip the check. The blend names `fill_value=None` instead of `bypass_validation`. The default message is unchanged. ([#723](https://github.com/CWorthy-ocean/roms-tools/pull/723))
* New public helper `roms_tools.setup.esper.in_situ_temperature` converts potential to in-situ temperature (TEOS-10), lazily for dask-backed inputs. ([#728](https://github.com/CWorthy-ocean/roms-tools/pull/728))

### Miscellaneous

* The datasets overview documents ESPER grooming, `groom`/`groom_settings` and the oxygen floor; `bgc_check`, `bgc_groom`, `summarize_flags` and `resolve_groom_settings` are in the API reference. ([#715](https://github.com/CWorthy-ocean/roms-tools/pull/715))
* The methods page describes the fill and has a new section on choosing `bottom_fill_blend_m` for different kinds of domain; the nesting, initial conditions and boundary forcing notebooks drop the old 100 m wording. ([#717](https://github.com/CWorthy-ocean/roms-tools/pull/717))
* Six reference fixtures are regenerated; only tracers in cells below the source bottom change, and velocities and zeta do not. ([#717](https://github.com/CWorthy-ocean/roms-tools/pull/717))
* Docs: ([#722](https://github.com/CWorthy-ocean/roms-tools/pull/722))
  * `datasets_overview.rst` gets a CONUS404 entry with how to select and stream it, its required fields and a short coverage warning, and an `sp`/`msl` row for ERA5.
  * `features.rst` mentions CONUS404.
  * `surface_forcing.ipynb` gets an executed CONUS404 section.
  * `api.rst` lists `CONUS404Dataset`, whose docstring holds the full footprint, radiation-precision and requirements notes.
* Known CONUS404 limitations, documented in `CONUS404Dataset`: ([#722](https://github.com/CWorthy-ocean/roms-tools/pull/722))
  * The bounding box overstates coverage. The northern limit is about 55° N at 125° W, with nothing west of about 139° W.
  * `correct_radiation` must be `False`.
  * xESMF is required.
  * Radiation is quantized by the float32 accumulations. The step grows over the record: about 1 W/m² in the 1980s; by 2020 4.6–9.1 W/m² for `swrad` and 9.1 W/m² for `lwrad`; up to 18 W/m² for `lwrad` in 2024 (measured on the store).
* New notebooks, executed with stored outputs: ([#723](https://github.com/CWorthy-ocean/roms-tools/pull/723))
  * `docs/blend_surface_forcing.ipynb`: the method on a small grid straddling the CONUS404 edge. It includes a product comparison, hard vs feathered blends, the weight map and a transect.
  * `docs/blend_surface_forcing_files.ipynb`: save both products, blend from files, write CDF5, check the files, and blend month by month.
* Includes #724 (review fixes, the move to `roms_tools.setup`, and the blend record). ([#723](https://github.com/CWorthy-ocean/roms-tools/pull/723))
* Both notebooks are in `examples.rst`, and the functions are in `api.rst`. ([#723](https://github.com/CWorthy-ocean/roms-tools/pull/723))
* The surface-forcing notebook, `datasets_overview.rst`, `features.rst` and the `SurfaceForcing` docstring point to the blend. ([#723](https://github.com/CWorthy-ocean/roms-tools/pull/723))
* Release notes are now assembled by towncrier from one fragment file per pull request in `changes/`, instead of being collected from pull request descriptions; the contributor guide explains how to write one. ([#725](https://github.com/CWorthy-ocean/roms-tools/pull/725))
* Fix the CI test and docs jobs, which failed on Ubuntu 26.04 runners because the image no longer includes conda. ([#726](https://github.com/CWorthy-ocean/roms-tools/pull/726))
* Pull request descriptions now carry an `AI disclosure:` line, and the contributing guide links the organization's AI policy. ([#733](https://github.com/CWorthy-ocean/roms-tools/pull/733))
* `AGENTS.md` gives AI coding agents this project's setup, test, lint, and contribution rules. ([#734](https://github.com/CWorthy-ocean/roms-tools/pull/734))
* The `RiverForcing` docstring explains when to spread a river over several grid cells with `indices`. ([#734](https://github.com/CWorthy-ocean/roms-tools/pull/734))

## 5.3.0

### Breaking Changes

* River order and `nriver` IDs in output files change: rivers are now ordered largest first by `vol_stn` (ties by name) instead of by mean discharge over the requested window. ([#707](https://github.com/CWorthy-ocean/roms-tools/pull/707))
* GloFAS river files now contain rivers below `min_discharge_m3s` (default 1 m³/s) with zero discharge instead of omitting them, so files have more rivers. ([#707](https://github.com/CWorthy-ocean/roms-tools/pull/707))
* At grid cells shared by several rivers, `river_index` now points to the merged `overlap_*` river, and repeated merged-river names get `_2`, `_3`, … suffixes. ([#707](https://github.com/CWorthy-ocean/roms-tools/pull/707))

### Bug Fixes

* `compute_cdr_metrics` (and `ROMSOutput.cdr_metrics`) counted the perturbation in a domain's outermost boundary rows and columns, which a nested child has already exported to its parent, so `UpscaledCDR` counted it twice and its `closure_residual` did not close. ([#713](https://github.com/CWorthy-ocean/roms-tools/pull/713))
  * Both the flux-based and the DIC-difference uptake now sum over the interior rho points only, for release and transfer domains alike.
  * `UpscaledCDR`'s `<parent>_DIC_difference_inside_<child>` diagnostic uses the child's interior as its footprint, to match.
* Discharge from rivers sharing a grid cell now reaches the grid; previously the merged river was overwritten by a zero-volume original and its discharge was lost. ([#707](https://github.com/CWorthy-ocean/roms-tools/pull/707))
* Rivers split across several cells, some shared, no longer have the discharge on their remaining cells cut twice. ([#707](https://github.com/CWorthy-ocean/roms-tools/pull/707))
* Merged rivers for overlapping cells now always get unique names; a river in two overlaps no longer produces duplicate names that lose a cell. ([#707](https://github.com/CWorthy-ocean/roms-tools/pull/707))
* grids whose domain has no land from the mask_shapefile (e.g. open ocean) no longer crash in mask creation. you get an all-water mask. ([#711](https://github.com/CWorthy-ocean/roms-tools/pull/711))
* Initial conditions from a ROMS restart no longer repeat the parent's deepest water at child levels below the parent's bottom; those tracers now come from the nearest deeper parent column at the same depth. ([#709](https://github.com/CWorthy-ocean/roms-tools/pull/709))
  * This changes the initial state of any nested child that is deeper than its parent somewhere, for physics and BGC tracers alike; velocities are unchanged.
  * If no parent column anywhere is deep enough, the old value is kept and a warning reports how many cells were affected.

### Improvements

* River order and river IDs no longer depend on `start_time`/`end_time`, and YAML round trips produce the same order. ([#707](https://github.com/CWorthy-ocean/roms-tools/pull/707))
* Rivers below the minimum discharge keep their IDs and grid cells, so the river set is the same for every time window. ([#707](https://github.com/CWorthy-ocean/roms-tools/pull/707))

### Miscellaneous

* The end-to-end notebook now creates its BGC boundary forcing with `BoundaryForcing` and `bgc_model=BGCMarbl`, so the file it writes includes `Lig`, `DIC_ALT_CO2` and `ALK_ALT_CO2`. ([#712](https://github.com/CWorthy-ocean/roms-tools/pull/712))
* The end-to-end tutorial's "Download as .py script" file now runs with plain `python` instead of failing on IPython-only syntax. ([#712](https://github.com/CWorthy-ocean/roms-tools/pull/712))
* The end-to-end notebook's outputs before "Running ROMS" were re-run against current ROMS-Tools, and several small text errors are fixed. ([#712](https://github.com/CWorthy-ocean/roms-tools/pull/712))
* The CDR analysis docs say that both uptake integrals leave out the boundary rows and columns. ([#713](https://github.com/CWorthy-ocean/roms-tools/pull/713))
* River forcing documentation updated for the new river ordering and overlap handling (executed notebook outputs not re-run). ([#707](https://github.com/CWorthy-ocean/roms-tools/pull/707))
* `river_forcing_no_climatology` and `river_forcing_with_bgc` reference fixtures regenerated; per-river volumes and tracers are unchanged, only river order and the owner of the one shared cell differ. ([#707](https://github.com/CWorthy-ocean/roms-tools/pull/707))
* The methods page and the initial-conditions and nesting notebooks explain how levels below the parent's bottom are filled. ([#709](https://github.com/CWorthy-ocean/roms-tools/pull/709))

## 5.2.2

### New Features

* roms-tools now supports Python 3.14. ([#708](https://github.com/CWorthy-ocean/roms-tools/pull/708))
  * On Python 3.14, `pip install roms-tools` builds pyamg from source (it has no 3.14 wheel yet), which needs a C++ compiler; conda-forge installs are unaffected.

### Bug Fixes

* Fixed `align_grids` blending the wrong child edge when a boundary is closed: with one boundary closed (by the user, or inferred because that edge is entirely land), the child's topography and mask on a different, open boundary were left unblended and could differ substantially from the parent's there. ([#705](https://github.com/CWorthy-ocean/roms-tools/pull/705))

### Improvements

* roms-tools now accepts numpy 2.3 (previously capped below 2.3). ([#708](https://github.com/CWorthy-ocean/roms-tools/pull/708))

### Miscellaneous

* CI runs the `use_dask=False` test job on Python 3.14 in addition to 3.12 and 3.13. ([#708](https://github.com/CWorthy-ocean/roms-tools/pull/708))

## 5.2.1

### Breaking Changes

* `UpscaledCDR` takes its per-domain metrics as `domains=` instead of `members=`, and writes the domain list to the `domains` attribute instead of `members`. ([#700](https://github.com/CWorthy-ocean/roms-tools/pull/700))

### New Features

* `UpscaledCDR.plot_domains()` maps the outline of every nested domain, labelled with its role, on a map with coastlines, zoomed out around the outermost domain so the location of the experiment is clear. ([#700](https://github.com/CWorthy-ocean/roms-tools/pull/700))

### Improvements

* `Ensemble` rejects the metrics of a parent ("transfer") domain of a nested experiment, with an error pointing to the combined `UpscaledCDR` dataset; previously this failed later with an unclear error. ([#700](https://github.com/CWorthy-ocean/roms-tools/pull/700))
* The `closure_residual` description of `UpscaledCDR` no longer claims the residual should be small, which does not hold once the perturbation leaves a domain. ([#700](https://github.com/CWorthy-ocean/roms-tools/pull/700))

### Miscellaneous

* The CDR analysis notebook's nested-experiment section is revised. ([#700](https://github.com/CWorthy-ocean/roms-tools/pull/700))
  * It maps the nested domains with `plot_domains()`.
  * It corrects where the uptake and the DIC perturbation sit at the end of the example run.
  * It explains that the combined `UpscaledCDR` dataset, not a single domain, represents a nested experiment in an `Ensemble`.

## 5.2.0

### Breaking Changes

* ESPER-derived `O2` is now floored at 2.0 mmol/m³ instead of 0 (every ESPER estimate, with or without conditioning): the nets go negative inside the oxygen minimum zones where the WOA23 climatology sits at 3–10 mmol/m³ on the boundaries measured, so the old clip handed MARBL anoxic boundary water. Points ESPER put in [0, 2) now read 2.0; MARBL's suboxic behaviour (`parm_o2_min` = 5) is unchanged by it. ([#693](https://github.com/CWorthy-ocean/roms-tools/pull/693))
* BGC `BoundaryForcing` built with `bgc_interpolation_method='density'` or `'density_mld'` is now a series on the physics boundary time axis, grouped into files like the physics (monthly for daily physics) instead of one 12-record `_clim` file. It is cyclic (`cycle_length`) only when the physics itself is a climatology. It is about N_physics/12 times larger and covers only the physics window: ~11 GB per year against 0.37 GB before for a 600×600×100 grid with 32 tracers, and ~12 more forcing files per simulated year per density source (ucla-roms caps `frcfiles` at `max_frc_files = 360`). `'depth'` is unchanged. The old anchored-climatology output is removed, not optional. ([#694](https://github.com/CWorthy-ocean/roms-tools/pull/694))

### New Features

* ESPER sources take `salinity_conditioning: {"woa_salinity_path": ..., "low": 31, "high": 34}` (needs the PyESPER fork at tag `v1.1.1+cworthy.1` or later): PyESPER evaluates the nets at a salinity blended toward the WOA23 annual climatology below the band (raised cosine), then dilutes TA and DIC back to the model salinity along a conservative mixing line. Above the band nothing changes. The file is `woa23_decav_s00_01.nc`, which `download_woa23_bgc(variables=["salt_bgc"])` fetches; a missing file fails before any regridding, naming the URL. Output variables record the conditioning and floor in `esper_salinity_conditioning` / `esper_floor` attributes. ([#693](https://github.com/CWorthy-ocean/roms-tools/pull/693))
* `roms_tools.setup.utils.cycle_to_times` puts a climatology (or a dated BGC series, or a static field) on a physics time axis by linear interpolation in day of year with the December→January wrap, blocked one calendar month per chunk. ([#694](https://github.com/CWorthy-ocean/roms-tools/pull/694))
* BGC boundary datasets record `bgc_interpolation_method` (the method actually used, after any fallback to depth) and `bgc_time_axis` (`physics`, `source` or `static`). ([#694](https://github.com/CWorthy-ocean/roms-tools/pull/694))
* `compute_cdr_metrics` and `ROMSOutput.cdr_metrics` take `source_role="release"` (default) or `"transfer"` for a parent domain that receives a child's boundary perturbation. ([#695](https://github.com/CWorthy-ocean/roms-tools/pull/695))
  * For a transfer the sign checks on `ALK_source`/`DIC_source` are skipped and the efficiency curves are NaN (the member's source is not a release); uptake in tonnes CO₂ is computed as before.
  * `ds_cdr` now also contains `cdr_cumulative_source`, a `tonnes_co2_per_native_unit` attribute on both uptake variables, and a `cdr_source_role` dataset attribute, so saved metrics can be recombined later.
* `roms_tools.UpscaledCDR(members)` combines the `ds_cdr` of a child → parent chain of domains into a single CDR efficiency and CO₂ uptake dataset with the same variable names as `ds_cdr`, plus per-member uptake series and a `plot()` method. ([#695](https://github.com/CWorthy-ocean/roms-tools/pull/695))
  * Uptake is summed over all members; the efficiency denominator is the cumulative source of the release members only.
  * Construction fails with a clear error if two members share a grid, members are not strictly nested in the given order, no member is a release, or members differ in averaging window or native carbon units.
  * Two diagnostics are emitted: `closure_residual` (flux-based minus inventory-based uptake) and `{parent}_DIC_difference_inside_{child}` (parent perturbation inside the child's footprint, i.e. double counting if nonzero).

### Bug Fixes

* Loading a kerchunk `.parquet` reference with `use_dask=False` no longer fails (`GroupNotFoundError`: the directory was taken for a zarr store), and kerchunk references opened without dask no longer come back as dask arrays. ([#692](https://github.com/CWorthy-ocean/roms-tools/pull/692))
* Boundary forcing and initial conditions with an ESPER or density-interpolated BGC source no longer re-run the physics regrid for every BGC variable at save time, which grew memory without bound (~12 GB/h on a 12 km ESPER boundary month, the signature that ended a 5-year run at >112 GB). The physics temperature and salinity are computed once when the object is built, one time chunk at a time, and held in memory until saved; the footprint scales with the run length (order 16 GB per year on a 100-level 1858×962 grid). ([#692](https://github.com/CWorthy-ocean/roms-tools/pull/692))
* A source dict with nested paths (the conditioning key) now survives `to_yaml` → `from_yaml` → `to_yaml`: `serialize_source_dict` / `deserialize_source_dict` convert paths anywhere in the dict, not only under `path`. ([#693](https://github.com/CWorthy-ocean/roms-tools/pull/693))
* Density-interpolated BGC boundaries no longer place every year of a run on the density structure of a single sampled physics day. ([#694](https://github.com/CWorthy-ocean/roms-tools/pull/694))
* Opening a parquet kerchunk reference no longer fails intermittently with `TypeError` under pandas 3. The `remote_protocol` is read from the reference and passed to the kerchunk backend, so fsspec no longer guesses it from padding rows. ([#698](https://github.com/CWorthy-ocean/roms-tools/pull/698))

### Improvements

* Tests run with `--use_copernicus` now check the Copernicus Marine credentials once per session instead of failing test by test. ([#696](https://github.com/CWorthy-ocean/roms-tools/pull/696))
  * If the Copernicus auth server is unreachable or doesn't answer within 60 s, every Copernicus test is skipped with the reason shown.
  * Missing or rejected credentials make every Copernicus test error with a message naming the environment variables to set.
* `materialize_physics_ts` logs when the whole-run physics T/S read starts (naming what is read and that it can take hours), every 10 % of the time chunks with the elapsed time, and when it is done, so a multi-hour boundary build is no longer silent. ([#692](https://github.com/CWorthy-ocean/roms-tools/pull/692))
* Kerchunk reference files (e.g. Forge's GLORYS subchunk references) are read through a single dask layer and keep the reference's own lateral chunking, so a boundary crop reads the slabs it needs instead of decoding whole global levels: one day's 12 km crop went from 19.7 s to 0.8 s. ([#692](https://github.com/CWorthy-ocean/roms-tools/pull/692))
* `estimate_bgc_fields` forwards `salinity_conditioning` to PyESPER only when set, so a PyESPER fork that predates the keyword keeps working with conditioning off. ([#693](https://github.com/CWorthy-ocean/roms-tools/pull/693))
* The PyESPER install guidance (import error, missing-module error, docs) clones the fork at tag `v1.1.1+cworthy.1`; the tag lives in one constant, bumped with each fork tag. ([#693](https://github.com/CWorthy-ocean/roms-tools/pull/693))
* The physics-time helpers the ESPER path grew (`time_dim_of`, `month_aligned_time_chunks`, `apply_chunk_plan`, `physics_time_view`) live in `roms_tools.setup.utils` and are shared by both companions. ([#694](https://github.com/CWorthy-ocean/roms-tools/pull/694))
* A parquet kerchunk reference directory is recognised by its contents (`.zmetadata` plus `<var>/refs.*.parq`), not only by a `.parquet` suffix. ([#698](https://github.com/CWorthy-ocean/roms-tools/pull/698))
* `load_data` raises a clear `ValueError` when kerchunk references are mixed with other files in one call, or when references loaded together point at files on different filesystems. ([#698](https://github.com/CWorthy-ocean/roms-tools/pull/698))
* A `ds_cdr` produced before source roles existed is treated as a release by `ROMSOutput.cdr_metrics`. ([#695](https://github.com/CWorthy-ocean/roms-tools/pull/695))

### Miscellaneous

* The CDR forcing docs and API docstrings now refer to the ucla-roms CDR-LiTE CPP option by its new name, `CDR_LITE`. ([#691](https://github.com/CWorthy-ocean/roms-tools/pull/691))
* CI no longer runs `copernicusmarine login` before the Copernicus tests; credentials come from the `COPERNICUSMARINE_SERVICE_*` environment variables. ([#696](https://github.com/CWorthy-ocean/roms-tools/pull/696))
* CI test steps for the two Copernicus jobs stop on the first failing command, print skip reasons, and the GLORYS invariance step is capped at 30 minutes. ([#696](https://github.com/CWorthy-ocean/roms-tools/pull/696))
* `kerchunk` and `fastparquet` are dev/CI dependencies, so the kerchunk reference tests now run in CI over both `.json` and `.parquet` references. ([#692](https://github.com/CWorthy-ocean/roms-tools/pull/692))
* `docs/datasets_overview.rst` gains an ESPER section (keys, conditioning, floors, attributes). ([#693](https://github.com/CWorthy-ocean/roms-tools/pull/693))
* Two ESPER tests that stub the PyESPER entry points no longer need PyESPER, so the floor and the keyword contract have CI coverage. ([#693](https://github.com/CWorthy-ocean/roms-tools/pull/693))
* The GLORYS subchunking recipe in `docs/datasets_read.ipynb` now opens the reference with `engine="kerchunk"`, `open_dataset_options={"chunks": None}` and `storage_options={"remote_protocol": "file"}`. A new note explains each option and that ROMS-Tools does this automatically when the reference is given as the source `path`. ([#698](https://github.com/CWorthy-ocean/roms-tools/pull/698))
* New tests: ([#698](https://github.com/CWorthy-ocean/roms-tools/pull/698))
  * A parquet fixture with padding rows is opened under several hash seeds in subprocesses. Each seed fails without the fix.
  * Protocol detection, and that JSON references are not read for it.
  * The protocol cache re-reads a rewritten reference.
  * An unreadable reference falls back with a debug log.
  * A parquet directory without the suffix, and the mixed-input and mixed-filesystem errors.
* The CDR analysis notebook gains a section on nested (upscaled) experiments: per-domain metrics with source roles, `UpscaledCDR`, its diagnostics and the wrong-grid error, executed on a three-domain test case. ([#695](https://github.com/CWorthy-ocean/roms-tools/pull/695))
* `UpscaledCDR` is listed in the API reference. ([#695](https://github.com/CWorthy-ocean/roms-tools/pull/695))

## 5.1.1

### Bug Fixes

* Switching from a regular to an editable install no longer fails with `cannot import name 'Grid' from 'roms_tools' (unknown location)` due to leftover numba cache files in site-packages. ([#688](https://github.com/CWorthy-ocean/roms-tools/pull/688))
* Saving boundary forcing no longer fails (xarray 2025.8) or warns (later releases) about an unlimited `time` dimension the dataset no longer has. ([#689](https://github.com/CWorthy-ocean/roms-tools/pull/689))
  * Boundary files also no longer carry the empty, unused `time` dimension that older xarray wrote; `bry_time` is unchanged.
* Saving with `format="NETCDF3_64BIT_OFFSET"` or `"NETCDF3_64BIT_DATA"` works with xarray 2026.9 and newer. ([#689](https://github.com/CWorthy-ocean/roms-tools/pull/689))

### Improvements

* Compiled numba kernels are now cached in `roms-tools-numba` under the user cache directory (e.g. `~/Library/Caches/roms-tools-numba`), or under `NUMBA_CACHE_DIR` if set. ([#688](https://github.com/CWorthy-ocean/roms-tools/pull/688))
* Merge and concat calls that xarray warns will change default behaviour now spell out today's defaults, so a future xarray default change cannot silently alter results. ([#689](https://github.com/CWorthy-ocean/roms-tools/pull/689))

### Miscellaneous

* Release notes no longer truncate PR-description bullets that are wrapped across several lines, and no longer include `N/A (reason)`-style placeholders. ([#686](https://github.com/CWorthy-ocean/roms-tools/pull/686))
* The release-notes branch is now deleted when a release is published and recreated from `main`, so a finalize PR can no longer re-include the previous release's notes and conflict with them. ([#686](https://github.com/CWorthy-ocean/roms-tools/pull/686))
* The release-notes workflows run `main`'s copy of their scripts, so a fix to them applies immediately rather than whenever the notes branch next catches up with `main`. ([#686](https://github.com/CWorthy-ocean/roms-tools/pull/686))
* Minimum numba version raised to 0.62. ([#688](https://github.com/CWorthy-ocean/roms-tools/pull/688))
* The xarray upper bound is removed; roms-tools now runs with xarray 2026.9 and newer. ([#689](https://github.com/CWorthy-ocean/roms-tools/pull/689))

## 5.1.0

### Breaking Changes

* **Requires updating the GloFAS source path to the RIVR2O-enriched file**: `source={"name": "GLOFAS", "path": ...}` must now point to a new pre-compted file:`.../glofas_v4_rivers_daily_w_rivr2o.nc` instead of `.../glofas_v4_rivers_daily.nc`. Note `discharge_accounting` auto-selects `"total_discharge"` whenever `bgc_source={"name": "RIVR2O"}` is paired with GloFAS, breaking the previous method for pairing RIVR2O with GLOFAS. ([#679](https://github.com/CWorthy-ocean/roms-tools/pull/679))
* GloFAS-sourced `RiverForcing` now drops rivers whose mean discharge falls below `GloFASRiverDataset.MIN_DISCHARGE_M3S` (1.0 m3/s by default) from the final output, regardless of `include_bgc`. Existing GloFAS-based configs may produce fewer rivers than before. Set `min_discharge_m3s=0` to restore the previous behavior. (This is not applied to Dai & Trenberth by default, preserving that process) ([#679](https://github.com/CWorthy-ocean/roms-tools/pull/679))

### New Features

* In CDR releases `tracer_set="cdr_lite"` corresponds to either a 2-tracer (OAE) or single tracer (DOR) in ROMS, which requires CDR-LiTE forcing fields and run options to be setup in ROMS before use.  The release applies to tracers auto-generated inside of ROMS (e.g. no initial conditions/boundary forcing required), and the CDR-LiTE linearized gas-transfer model is computed. ([#673](https://github.com/CWorthy-ocean/roms-tools/pull/673))
* In CDR releases `tracer_set="passive"` corresponds to a single tracer addition to ROMS, which requires run options to be setup in ROMS before use.  The release applies to tracers auto-generated inside of ROMS (e.g. no initial conditions/boundary forcing required). ([#673](https://github.com/CWorthy-ocean/roms-tools/pull/673))
* New `discharge_accounting` option on the RIVR2O `bgc_source` (`{"name": "RIVR2O", "discharge_accounting": "per_river" | "total_discharge"}`): ([#679](https://github.com/CWorthy-ocean/roms-tools/pull/679))
  * `"per_river"` (existing behavior): samples RIVR2O's yearly export files by lon/lat, requires `path`.
  * `"total_discharge"` (new): reads concentrations already precomputed per GloFAS station/year and embedded on the GloFAS discharge file itself; no RIVR2O file needed.
  * Left unset, auto-selects `"total_discharge"` when paired with GloFAS discharge, `"per_river"` otherwise. Requesting `"total_discharge"` with a non-GloFAS discharge source raises a clear `ValueError`.
* New `min_discharge_m3s` parameter on `RiverForcing` to override the discharge source's default minimum-discharge threshold, or disable filtering entirely (`0`) for GloFAS. ([#679](https://github.com/CWorthy-ocean/roms-tools/pull/679))

### Bug Fixes

* Initial conditions created from a ROMS restart ignored the reference date recorded in the restart, giving the new initial conditions the wrong time origin whenever the parent simulation did not use 2000-01-01. ([#684](https://github.com/CWorthy-ocean/roms-tools/pull/684))
* Previous GloFAS+RIVR2O BGC pairing produced unphysical tracer concentrations from mismatched spatial matching of RIVR2O export fluxes to GloFAS discharge stations; total_discharge mode consumes concentrations from an improved offline preprocessing pipeline that matches large fluxes to large-discharge stations. ([#679](https://github.com/CWorthy-ocean/roms-tools/pull/679))
* `RiverForcing`'s ERA5 river-mouth temperature sampling no longer OOMs ([#681](https://github.com/CWorthy-ocean/roms-tools/pull/681))

### Improvements

* The resolved `model_reference_date` is written to the YAML export, so a round-trip reproduces the same time origin. ([#684](https://github.com/CWorthy-ocean/roms-tools/pull/684))
* `InitialConditions` / `InitialConditionsSource` built from a `"ROMS"` source without an explicit `model_reference_date` now write `ocean_time` relative to the reference date recorded in the restart file rather than 2000-01-01. Output is unchanged when the restart's reference date is 2000-01-01, when `model_reference_date` is passed explicitly, or for non-ROMS sources. ([#684](https://github.com/CWorthy-ocean/roms-tools/pull/684))
* The `model_reference_date` default is now `None` (resolved at construction); after construction the attribute always holds the resolved `datetime`. ([#684](https://github.com/CWorthy-ocean/roms-tools/pull/684))
* Absorbed *original* entries of an overlap-merge (not the mergedriver itself) are exempt from the min-discharge filter, their post-merge volume is deliberately zeroed as bookkeeping for the YAML round-trip, not a real low-discharge signal. ([#679](https://github.com/CWorthy-ocean/roms-tools/pull/679))
* Added `write_glofas_file_with_rivr2o` test helper for synthesizing a GloFAS file enriched with precomputed RIVR2O concentrations, used by the new `total_discharge` mode tests. ([#679](https://github.com/CWorthy-ocean/roms-tools/pull/679))

### Miscellaneous

* The "Initializing from ROMS Restart Files" section of the initial conditions tutorial notes that the reference date is inherited from the restart and must match the child's ROMS namelist. ([#684](https://github.com/CWorthy-ocean/roms-tools/pull/684))

## 5.0.0

### Breaking Changes

* `BoundaryForcing` is now a wrapper over multiple constituent sources; the previous single-source class is available as `BoundaryForcingSource`. The wrapper takes the physics dataset as `source` plus a list of `bgc_sources`, exposes the constituent objects as `.physics` and `.bgc` (a list), and does **not** accept `type=` or `physics_forcing=` or provide `.ds`/`.plot()` of its own. Existing single-source code keeps working by renaming the class to `BoundaryForcingSource`. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `BoundaryForcing.save()` is now `save(physics_filepath, bgc_filepaths=None, group=True, format=..., serialize_dask=None)` and returns `(physics_paths, bgc_paths)`, where `bgc_paths` is a `list[list[Path]]` of the files actually written, one list per source in `.bgc` order. Each BGC source is written to its own file (ROMS's `frcfiles` accepts a list), so unlike initial conditions there is no merge into one dataset. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `bgc_model` is required whenever `bgc_source` or `bgc_sources` is given, on both `InitialConditions` and `BoundaryForcing`; omitting it raises `ValueError`. Pass `bgc_model=BGCMarbl` to reproduce the previous behaviour. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `InitialConditions` is a smaller change: it keeps `source`, `bgc_source`, `use_vars`, `.ds` and `.plot()`, and gains `bgc_sources`, `bgc_model`, `.physics` and `.bgc`; existing code needs only the `bgc_model` addition. Its single-source class is available as `InitialConditionsSource`. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* Two BGC sources supplying the same tracer (after derivation) is now a `ValueError`; partition sources with `use_vars`. Derivation defers to any source that already supplies a tracer (an explicit `Lig` suppresses `Fe -> Lig` elsewhere). ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* Tracer unit conversion for WOA23, GLODAP and ESPER (µmol kg⁻¹ → mmol m⁻³) uses in-situ density (TEOS-10 `gsw.rho` at the pressure of each depth). Deep values increase by up to ~1.7% at 4000 m relative to a σ₀-based conversion. The density coordinate used for `density`/`density_mld` vertical interpolation is unchanged (σ₀). ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `BGCModel` is an ABC: `process_bgc_fields` is abstract, concrete subclasses must declare a non-empty `_TRACER_VARS`, and `process_bgc_fields()` no longer accepts `filepath=`/`serialize_dask=` (saving is the wrapper's job). ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* Pre-5.0 YAML files fail with an explicit migration message: a `BoundaryForcingSource`-shaped file (carrying `type`/`physics_forcing`) must be loaded with `BoundaryForcingSource.from_yaml`, and an initial-conditions file with `bgc_source(s)` needs `bgc_model: BGCMarbl` added. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* Derived tracers are computed after the float32 cast, so existing single-source initial-condition output changes by at most one float32 ULP. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* New runtime dependency: `threadpoolctl`. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))

### New Features

* `InitialConditions` and `BoundaryForcing` accept **multiple BGC sources** through `bgc_sources`, a list of `{"source": {...}, "use_vars": [...], "bgc_interpolation_method": ...}` entries. Each entry is regridded independently and narrowed with `use_vars`, so a run can draw `NO3`/`PO4`/`SiO3`/`O2` from one dataset and `DIC`/`ALK`/`Fe` from another. `bgc_source` is still accepted for a single source. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `"WOA"`: World Ocean Atlas 2023 nutrients and oxygen (`NO3`, `PO4`, `SiO3`, `O2`) read directly from NCEI as a gridded BGC source, with the matching monthly T/S used for the unit conversion and as the source density coordinate. WOA23 publishes these on the 1° grid only. Monthly fields stop at 800 m (nutrients) and 1500 m (oxygen, T/S), so each variable is extended onto the 102-level annual grid per a new `deep_fill` option: `"annual_blend"` (default) splices the annual climatology underneath with a linear taper centred on each variable's own seam (half-width `deep_blend_halfwidth`, default 100 m), while `"ffill"` persists the deepest monthly value downward. Omitting `path` downloads the files to the `roms-tools` cache via the new `download_woa23_bgc()` helper. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `"GLODAP"`: the GLODAPv2.2016b mapped climatology (`ALK`, `DIC`, `NO3`, `PO4`, `SiO3`, `O2`) as a static gridded BGC source; optional temperature/salinity files drive the unit conversion (a uniform 1025 kg m⁻³ fallback is used, with a warning, when they are absent). ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `"constants"`: depth-invariant inline tracer values (`{"name": "constants", "constants": {"NO3": 24.0, ...}}`). ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* Static sources (GLODAP, constants, ESPER) have no time axis: for boundary forcing two records bracketing the start/end times are written so values stay constant over the run; for initial conditions the fields take the physics time. Passing `climatology=True` for them is rejected at construction. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `"ESPER"` (**experimental**): derives `ALK`, `DIC`, `NO3`, `PO4`, `SiO3`, `O2` from the physics temperature and salinity already on the ROMS grid using PyESPER's empirical routines, with configurable `method` (`lir`/`nn`/`mixed`) and `equation` (8/16). Requires CWorthy's PyESPER fork installed from source; a missing or upstream PyESPER fails up front, before any data is loaded, with install guidance. Only the tracers named in `use_vars` are estimated. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `BGCModel` / `BGCMarbl`: the BGC tracer set is completed by a pluggable model class rather than hard-coded helpers, with every MARBL tracer derived from one rule table (identity copies `DIC -> DIC_ALT_CO2`, `ALK -> ALK_ALT_CO2`; derivations `Fe -> Lig`, `CHL -> the phytoplankton/zooplankton set`; constant open-ocean fills for the rest). Unsourced tracers with no background value are set to zero with a warning. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `roms_tools.utils.save_datasets` gained `serialize_dask` and `show_progress`, and the forcing objects' `save()` methods gained `serialize_dask`: a manual low-memory tool that writes one dask task at a time. Off by default. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* New public exports, all in the API reference: `BoundaryForcingSource`, `InitialConditionsSource`, `BGCModel`, `BGCMarbl`, `compute_potential_density`, `compute_in_situ_density`, `WOABGCDataset`, `GLODAPv2BGCDataset`, `download_woa23_bgc`. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))

### Bug Fixes

* `RiverForcing.from_yaml` no longer rejects rivers that auto-discovery placed on a coastal cell along the domain edge, so YAML files written by `RiverForcing` always round-trip. ([#676](https://github.com/CWorthy-ocean/roms-tools/pull/676))
* `BoundaryForcing.save()` ignored `group` and `format` for BGC files (they came out NETCDF4 and monthly-grouped regardless) and returned the requested rather than the written paths. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `serialize_dask=True` raised `ValueError` whenever `NUMBA_NUM_THREADS` was pinned below the core count, i.e. on the HPC allocations it targets; numba threads are now capped at that ceiling and BLAS threads are left alone. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* Constant tracer fills silently did nothing when the first BGC object had no tracer to use as a template, while logging that they had filled. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* The WOA `annual_blend` turned a valid monthly value into NaN wherever the annual field was NaN (and vice versa). ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `roms_tools_git_commit` provenance could record the *user's* repository commit for installs inside a project-local environment (`.pixi`, `.venv`), and wrote the string `'None'` into YAML headers when unknown; it now runs only inside a checkout containing `roms_tools/`, once per process, and emits `null`. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* Unknown `bgc_sources` item keys (e.g. `use_var`) were silently ignored and round-tripped into YAML; they now raise. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `use_vars` on a `type="physics"` source was silently ignored; it now raises. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* A failed PyESPER import left stale entries on `sys.path` and in `sys.modules`, so a corrected `path` could not be retried in the same process. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* WOA downloads had no timeout and retried 4xx responses; they now time out, fail fast on client errors with a pre-staging hint, verify `Content-Length`, and never leave a `.part` file. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* Regenerated the stale `initial_conditions_with_bgc_from_climatology` reference store; it had been baked from a dirty working tree and never matched a committed state (differences were ≤1 float32 ULP). ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))

### Improvements

* Added code so that ETOPO2022 can be used with ROMS-Tools ([#668](https://github.com/CWorthy-ocean/roms-tools/pull/668))
* `import roms_tools` is about 1.5 seconds faster after the first import in a given environment (about 3.4 s to 1.9 s on a laptop), because the great-circle-distance and distance-to-land numba kernels are now loaded from numba's on-disk cache instead of being recompiled in every process. ([#674](https://github.com/CWorthy-ocean/roms-tools/pull/674))
* Datasets written with `group=True` are split into per-month (or per-year) files by contiguous index slices rather than `xarray.groupby`, whose fancy indexing re-blocked the dask array and cost roughly 2.8× the necessary computation on a year-long boundary write. Time axes that do not form contiguous runs fall back to the previous path. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* Merged initial-condition output records the contributing BGC sources (`bgc_sources` global attribute, with each source's `use_vars`). ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* Dataclass equality on the forcing classes compares parameters, not the computed datasets, so `from_yaml` round-trip assertions are meaningful. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `WOABGCDataset` loads eagerly when `use_dask=False`, like every other dataset; its file table is derived from `download.WOA23_BGC_VARIABLES`. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* The wrappers derive the constructor arguments they forward to the physics source and each BGC companion from the two dataclasses' fields (`forwardable_fields`) instead of hand-maintained lists; `bgc_model` is validated before the physics source is built. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* Git provenance lookups run once per process instead of twice per saved object. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))

### Miscellaneous

* Update datasets list to include ETOPO2022 ([#668](https://github.com/CWorthy-ocean/roms-tools/pull/668))
* The tagged GitHub release is now created automatically when the "Finalize release notes for `<tag>`" PR is merged, using the release notes just finalized in the docs as the release body — instead of the manual tag-and-publish step with GitHub's weaker auto-generated summary. ([#670](https://github.com/CWorthy-ocean/roms-tools/pull/670))
* Merging the release-notes finalization PR no longer causes the release-notes updater to re-open a spurious "Unreleased" section. ([#670](https://github.com/CWorthy-ocean/roms-tools/pull/670))
* Docs: `api.rst` gains the source classes, a Biogeochemistry section and the new dataset/utility entries; `datasets_overview.rst` gains WOA23 and GLODAPv2 sections and states the unit-conversion convention; `boundary_forcing.ipynb` and `initial_conditions.ipynb` gain a multi-source Quick Start; `end_to_end.ipynb` and `using_dask.ipynb` are updated for the split classes. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* `ci/environment.yml` lists `threadpoolctl`. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))
* ESPER tests are gated behind `ROMS_TOOLS_PYESPER_PATH` (skipped, with that reason, when unset); the previous default pointed at a developer's home directory. ([#672](https://github.com/CWorthy-ocean/roms-tools/pull/672))

## 4.1.1

### New Features

* KWARGs "start_time_pad" and "end_time_pad" were added to time-resolving roms-tools classes, defaulting to True. These KWARGs allows a user to switch off the existing behavior of adding time increments of data beyond designated start/end times, and to avoid potentially overwriting existing forcing files. ([#656](https://github.com/CWorthy-ocean/roms-tools/pull/656))

### Miscellaneous

* Fix test flakiness (exit code 143) from MPI-flavored esmf installations ([#659](https://github.com/CWorthy-ocean/roms-tools/pull/659))
* Use a github cache for pooch data to speed up CI and avoid network errors ([#659](https://github.com/CWorthy-ocean/roms-tools/pull/659))
* Exclude test files from packaged wheel to increase build speed and reduce package size ([#659](https://github.com/CWorthy-ocean/roms-tools/pull/659))
* Documentation and log messages now refer to the newer namelist conventions in the CWorthy fork of ucla-roms. ([#661](https://github.com/CWorthy-ocean/roms-tools/pull/661))

## 4.1.0

### Breaking Changes

* The unified BGC dataset is now expected to be **v2.1 or later** (`BGCdataset_v2_1.nc`), which names its dimensions `longitude`/`latitude`/`depth` and stores `month` as an integer index 1-12. Earlier files are still read, but log a warning pointing to the [datasets documentation](https://roms-tools.readthedocs.io/en/latest/datasets.html#Downloading-the-Unified-BGC-Dataset). Because v2.1 no longer carries day-of-year values, `ROMS-Tools` places the twelve monthly records at the mid-month days already used for other monthly climatologies. Compared with output built from a pre-v2.1 file, this moves the source time axis by at most half a day, with three consequences: the `*_time` coordinates shift correspondingly; the seasonal dust deposition field, which is interpolated from the seasonal axis onto those monthly targets, shifts by up to ~0.4%; and anything interpolated *in time* from the climatology — `InitialConditions` at a given `ini_time`, for instance — picks up the slightly different interpolation weights. The twelve climatology records themselves are unchanged, so `BoundaryForcing` and `SurfaceForcing` tracer values are identical apart from their time labels. ([#655](https://github.com/CWorthy-ocean/roms-tools/pull/655))
* Note for users still on the oldest `BGCdataset.nc`: it predates the `temp_WOA`/`salt_WOA` fields, so it cannot be used for salinity restoring (`SurfaceForcing` with `type="restoring"`) or for `bgc_interpolation_method="density"`/`"density_mld"`. ([#655](https://github.com/CWorthy-ocean/roms-tools/pull/655))

### New Features

### Bug Fixes

* The unified BGC dataset now actually receives the lateral dask chunking it asks for. The chunk sizes were keyed by the pre-v2.1 dimension names, and xarray silently ignores chunk keys that are not dimensions of the file, so a v2.1 file was read as a single lateral chunk. This is a correctness fix rather than a speed-up: a regional read is unaffected either way (the netCDF backend pushes the spatial selection down to the file, so the oversized chunk never materializes), but peak memory for operations that touch the full global field is roughly halved. ([#655](https://github.com/CWorthy-ocean/roms-tools/pull/655))

### Improvements

* `UnifiedDataset` reads both unified BGC file generations: dimensions are renamed only where a pre-v2.1 file still uses `lon`/`lat`/`dep`, and `month` is recognised as either a day-of-year or an integer month index. New `roms_tools.setup.utils.climatology_mid_month_days` helper gives monthly climatologies a single mid-month day convention, shared by `assign_dates_to_climatology` and the unified BGC dataset. A pre-v2.1 file's dimensions are swapped onto their coordinate variables rather than renamed, so `depth`/`latitude`/`longitude` come out indexed for either file generation (this also silences an xarray `UserWarning` on every legacy load). ([#655](https://github.com/CWorthy-ocean/roms-tools/pull/655))

### Miscellaneous

* Update release notes finalizer to remove sections with nothing in them ([#652](https://github.com/CWorthy-ocean/roms-tools/pull/652))
* Update release notes updater to handle unbulleted content ([#652](https://github.com/CWorthy-ocean/roms-tools/pull/652))
* Test data: `coarsened_UNIFIED_bgc_dataset_v2_1.nc` is added and used by the unified BGC fixtures; the pre-v2.1 coarse file stays registered so both layouts remain covered by the tests. ([#655](https://github.com/CWorthy-ocean/roms-tools/pull/655))
* Notebooks and dataset pages point at `BGCdataset_v2_1.nc`. ([#655](https://github.com/CWorthy-ocean/roms-tools/pull/655))

## 4.0.1

### Miscellaneous

* Simplified installation instructions: prefer conda for most end users, only use pip for Windows (no xesmf), only install from github if contributing or you need bleeding-edge updates. ([#648](https://github.com/CWorthy-ocean/roms-tools/pull/648))
* Removed xesmf/no-xesmf and dask/no-dask installation permutations for non-Windows users. Dask and xesmf are part of the core requirements to simplify the packaging matrix. You can still opt out of _using_ either one using per-method flags, but both are recommended for performance reasons. ([#648](https://github.com/CWorthy-ocean/roms-tools/pull/648))
* Added an explicit Windows CI job; got rid of -no-xesmf jobs (which get tested through the Windows job) ([#648](https://github.com/CWorthy-ocean/roms-tools/pull/648))
* Added explicit [dev] and [docs] pip extras ([#648](https://github.com/CWorthy-ocean/roms-tools/pull/648))
* Changed default conda env name from `romstools-test` to `roms-tools-env` for standardization across the stack ([#648](https://github.com/CWorthy-ocean/roms-tools/pull/648))
* Add tool to finalize release notes prior to a release ([#649](https://github.com/CWorthy-ocean/roms-tools/pull/649))

## v4.0.0

### Breaking Changes

* The underlying data allowing self attraction and loading (SAL) correction to tidal forcing has been updated for accuracy, and was derived from the TPXO10v2a datasets. This is not a functional breaking change, but will change (improve) output from `TidalForcing` based on TPXO data compared to previos versions of ROMS-Tools. See ([#617](https://github.com/CWorthy-ocean/roms-tools/pull/617))
* ERA5 data correction in `SurfaceForcing` now includes longwave radiation, and the shortwave radiation correction multipliers are updated ([#614](https://github.com/CWorthy-ocean/roms-tools/pull/614)).  This is a breaking change only in the sense that input radiation fields generated by ROMS-Tools using ERA5 forcing data will be slightly different (but more correct) compared to previous ROMS-Tools versions. Correction factors for previous versions of ROMS-Tools remain functional and available.
* pco2 is no longer read in during `SurfaceForcing` `type='bgc'` ([#608](https://github.com/CWorthy-ocean/roms-tools/pull/608)).
* `BoundaryForcing`'s `apply_2d_horizontal_fill` argument is **deprecated** in favor of the new `prefill` argument (`apply_2d_horizontal_fill=True` → `prefill="2d_lateral_fill"`, `False` → `prefill=None`); it still works but emits a `DeprecationWarning`. Note that `prefill="2d_lateral_fill"` now regrids with the default `"auto"` engine (xESMF when installed), so its output differs slightly from the pre-v4 AMG+scipy path; pass `regrid_method="scipy"` to reproduce the legacy output byte-for-byte. ([#616](https://github.com/CWorthy-ocean/roms-tools/pull/616)).
* `SurfaceForcing` now regrids horizontally with the same NaN-aware approach as `BoundaryForcing` by default (all types — `physics`, `bgc`, `restoring`): masked xESMF bilinear regridding plus inverse-distance-weighted extrapolation (nearest-neighbor pre-fill + scipy linear interpolation fallback when xESMF is unavailable), replacing the AMG Poisson 2D fill + scipy interpolation. Output shifts slightly for users on the defaults; pass `prefill="2d_lateral_fill", regrid_method="scipy"` to reproduce the legacy output. On the default extrapolating path, a ROMS grid that extends beyond the source data coverage now raises a clear coverage error rather than being silently extrapolated. ([#629](https://github.com/CWorthy-ocean/roms-tools/pull/629))
* `InitialConditions` now regrids horizontally with the same NaN-aware approach as `BoundaryForcing` by default (masked xESMF bilinear regridding plus inverse-distance-weighted extrapolation; nearest-neighbor pre-fill + scipy linear interpolation fallback when xESMF is unavailable), replacing the always-on AMG Poisson 2D fill + scipy interpolation. Output shifts slightly for users on the defaults; pass `prefill="2d_lateral_fill", regrid_method="scipy"` to reproduce the legacy output. These options apply to lat/lon sources only and are ignored (with a log note) for a ROMS restart source. ([#635](https://github.com/CWorthy-ocean/roms-tools/pull/635))
* `TidalForcing` now regrids horizontally with the same NaN-aware approach as `BoundaryForcing` by default (masked xESMF bilinear regridding plus inverse-distance-weighted extrapolation; nearest-neighbor pre-fill + scipy linear interpolation fallback when xESMF is unavailable), replacing the always-on AMG Poisson 2D fill + scipy interpolation. Tidal output shifts slightly for users on the defaults; pass `prefill="2d_lateral_fill", regrid_method="scipy"` to reproduce the legacy output. ([#636](https://github.com/CWorthy-ocean/roms-tools/pull/636))
* Default river/CDR tracer concentrations are now read from `river_tracer_defaults.nc` and differ from the previous hardcoded values (e.g. DIC, NO3, ALK, temperature) ([#615](https://github.com/CWorthy-ocean/roms-tools/pull/615))
* CDR metrics on `ds_cdr` rename efficiency fields: `cdr_efficiency` to `cdr_efficiency_from_flux`, and `cdr_efficiency_from_delta_diff` to `cdr_efficiency_from_DIC_difference`. Saved datasets, ensemble inputs, or downstream code using the old names need updating. ([#591](https://github.com/CWorthy-ocean/roms-tools/pull/591))
* CDR ensemble statistics on `Ensemble.ds` rename efficiency fields: `ensemble_mean` to `ensemble_efficiency_mean` and `ensemble_std` to `ensemble_efficiency_std` ([#591](https://github.com/CWorthy-ocean/roms-tools/pull/591)).
* Drop support for Python 3.11.

### New Features

* `SurfaceForcing` was refactored to be more dask-lazy, such that data loading/streaming is minimized until `save` is called on the class, and thereby supports longer periods between start/end dates.
* `SurfaceForcing` with `type='bgc'` has new data source option of 'MBL_co2' for time-varying co2; climatology no longer acceptd for xco2. ([#608](https://github.com/CWorthy-ocean/roms-tools/pull/608))
* Density-space vertical interpolation for BGC tracers in `InitialConditions` and `BoundaryForcing` via the new `bgc_interpolation_method="density"` option. The source density coordinate is built from the BGC dataset's own temperature/salinity (the unified dataset provides `temp_WOA`/`salt_WOA`). The target density uses the model's temperature/salinity: for `InitialConditions` this is the physics already in the same object, while for `BoundaryForcing` the physics `BoundaryForcing` must be passed as `physics_forcing=`. When a BGC source lacks temperature/salinity (e.g. CESM), interpolation falls back to depth space. A density `BoundaryForcing`'s `physics_forcing` companion is now embedded in and restored from its YAML, so `to_yaml`/`from_yaml` round-trips preserve density-space interpolation instead of silently falling back to depth ([#620](https://github.com/CWorthy-ocean/roms-tools/pull/620)).
* BGC tracer vertical interpolation is now selected via a `bgc_interpolation_method` string parameter on `InitialConditions` and `BoundaryForcing`, accepting `"depth"` (default), `"density"`, or `"density_mld"`. The new `"density_mld"` method identifies the mixed layer depth (MLD) in the source and target density fields (potential density exceeding the surface value by 0.03 kg/m³, the xroms `mld` convention); the source mixed layer is scaled so its MLD matches the target's, and below the MLD the tracer is interpolated 1:1 in depth. This keeps the source and target mixed layers aligned while preserving the absolute depth of sub-mixed-layer features, and avoids the surface degeneracy of pure density-space interpolation. For `BoundaryForcing`, the physics temperature/salinity that define the target density coordinate are sampled at the nearest time to each BGC record (sufficient given the climatological output cadence and ROMS' linear-in-time boundary interpolation), which avoids loading the full physics time series into memory. ([#626](https://github.com/CWorthy-ocean/roms-tools/pull/626))
* `BoundaryForcing` now regrids horizontally with a NaN-aware approach by default, removing the need for the slow and memory-hungry 2D Poisson horizontal fill on large multi-year domains. When xESMF is available, masked bilinear regridding (weights renormalized over valid ocean cells) plus inverse-distance-weighted extrapolation (configurable via the `extrap_method` / `extrap_kwargs` arguments) produces NaN-free boundaries directly. When xESMF is unavailable (e.g. Windows/pip installs), a nearest-neighbor pre-fill of the source followed by scipy linear interpolation provides an equivalent NaN-free fallback. **Note:** boundary values shift slightly compared to previous releases for users on the default settings.  ([#616](https://github.com/CWorthy-ocean/roms-tools/pull/616))
* `BoundaryForcing` gains a unified `prefill` argument (with `prefill_kwargs`) to optionally fill the *source* before regridding: `None` (default, no prefill), `"2d_lateral_fill"` (legacy AMG Poisson fill), `"inverse_dist"` / `"nearest_s2d"` (xESMF source-on-source fills), or `"nearest_neighbor"` (cheap scipy distance-transform fill; also the automatic fallback when xESMF is unavailable). The horizontal regrid engine is now selected independently via `regrid_method` (`"auto"` (default; xESMF if installed else scipy), `"xesmf"`, or `"scipy"`).  ([#616](https://github.com/CWorthy-ocean/roms-tools/pull/616))
* `InitialConditions` gains the same regrid/prefill controls as `BoundaryForcing` for lat/lon sources: `regrid_method` (`"auto"` (default; xESMF if installed else scipy), `"xesmf"`, `"scipy"`), `prefill` (with `prefill_kwargs`; `None` default = no source fill, or `"2d_lateral_fill"`/`"nearest_neighbor"`/`"inverse_dist"`/`"nearest_s2d"`/`"creep_fill"`), and `extrap_method` (with `extrap_kwargs`) for the default no-prefill path. On the default extrapolating path, a grid that extends beyond the source data coverage now raises a clear coverage error rather than silently extrapolating. These settings are recorded in the saved dataset metadata and round-trip through `to_yaml`/`from_yaml`. ([#635](https://github.com/CWorthy-ocean/roms-tools/pull/635))
* `TidalForcing` gains the same regrid/prefill controls as `BoundaryForcing`: `regrid_method` (`"auto"` (default; xESMF if installed else scipy), `"xesmf"`, `"scipy"`), `prefill` (with `prefill_kwargs`; `None` default = no source fill, or `"2d_lateral_fill"`/`"nearest_neighbor"`/`"inverse_dist"`/`"nearest_s2d"`/`"creep_fill"`), and `extrap_method` (with `extrap_kwargs`) for the default no-prefill path. On the default extrapolating path, a grid that extends beyond the source data coverage now raises a clear coverage error rather than silently extrapolating. These settings are recorded in the saved dataset metadata and round-trip through `to_yaml`/`from_yaml`. ([#636](https://github.com/CWorthy-ocean/roms-tools/pull/636))
* New `type` is added to SurfaceForcing. `restoring` creates restoring forces files for ROMS ('sss' is the only option) ([#589](https://github.com/CWorthy-ocean/roms-tools/pull/589))
* `CDRForcing` has an option `time_interpolation` to choose step-like or interpolated releases ([#601](https://github.com/CWorthy-ocean/roms-tools/pull/601))
* `RiverForcing` supports time-varying river BGC from the RIVR2O export product via `bgc_source={"name": "RIVR2O", "path": ...}`; MARBL tracers not supplied dynamically are filled from `bgc_source["fill"]` (default: recommended constants from `river_tracer_defaults.nc`) ([#615](https://github.com/CWorthy-ocean/roms-tools/pull/615))
* RIVR2O concentrations vary by calendar year and are discharge-partitioned when rivers share a grid cell; missing annual files are linearly interpolated on the year axis ([#615](https://github.com/CWorthy-ocean/roms-tools/pull/615))
* CDR metrics report CO2 uptake as mass in tonnes of CO2 for both the air-sea flux-difference and DIC-difference constructions (using CO2 molar mass and native flux or inventory units when available). ([#591](https://github.com/CWorthy-ocean/roms-tools/pull/591))
* The CDR metrics figure from `ROMSOutput.cdr_metrics()` uses twin y-axes: CDR efficiency (dimensionless) and CO2 uptake (tonnes CO2), with title "CO2 uptake and CDR efficiency". ([#591](https://github.com/CWorthy-ocean/roms-tools/pull/591))
* `SurfaceForcing` with `type='restoring'` now allows for making DIC and ALK restoring forces files ([#619](https://github.com/CWorthy-ocean/roms-tools/pull/619))
* `SurfaceForcing` gains the same regrid/prefill controls as `BoundaryForcing` (all types): `regrid_method` (`"auto"` (default; xESMF if installed else scipy), `"xesmf"`, `"scipy"`), `prefill` (with `prefill_kwargs`; `None` default = no source fill, or `"2d_lateral_fill"`/`"nearest_neighbor"`/`"inverse_dist"`/`"nearest_s2d"`/`"creep_fill"`), and `extrap_method` (with `extrap_kwargs`) for the default no-prefill path. These are recorded in the saved dataset metadata and round-trip through `to_yaml`/`from_yaml`. ([#629](https://github.com/CWorthy-ocean/roms-tools/pull/629))
* `SurfaceForcing` with `correct_radiation=True` now scales to long (multi-year) records: the ERA5 radiation-correction climatology is interpolated onto the forcing time axis in chunks, so the correction no longer materializes the full `(time, y, x)` field at once. This also keeps per-timestep access (e.g. validation) cheap. ([#629](https://github.com/CWorthy-ocean/roms-tools/pull/629))
* New "Downloading ERA5 data" section in the datasets documentation shows how to pre-save ERA5 surface forcing (one file per day, NetCDF or Zarr) from the analysis-ready ARCO cloud store for offline/local use. ([#629](https://github.com/CWorthy-ocean/roms-tools/pull/629))
* Added support for the GloFAS v4.0 global river discharge dataset as an alternative to Dai & Trenberth, along with performance improvements and bug fixes to the river forcing pipeline. ([#625](https://github.com/CWorthy-ocean/roms-tools/pull/625))
* A `format` flag can be now passed to `.save()` functions to specify a different netcdf data type. Defaults to netcdf4.
* `RiverForcing` gains a `surface_forcing_source` parameter (an ERA5 source dict, e.g. `{"name": "ERA5", "path": ...}`) to derive river temperature from air temperature sampled at each river's mouth, smoothed over time (`river_temp_smoothing_window_days`, default 30 days) and floored at 0°C. When omitted, river temperature keeps its existing constant default. ([#639](https://github.com/CWorthy-ocean/roms-tools/pull/639))

### Internal Changes

* Extracted shared lateral-regrid helpers (`build_lateral_regridder`, `select_source_mask` in `regrid.py`; `check_source_coverage`, `apply_source_prefill`, `apply_scipy_fallback_fill` in `setup/utils.py`); `BoundaryForcing`, `InitialConditions`, and `SurfaceForcing` now share this machinery (no user-facing change for `BoundaryForcing` or `SurfaceForcing`). ([#635](https://github.com/CWorthy-ocean/roms-tools/pull/635)) `TidalForcing` also uses these helpers. ([#636](https://github.com/CWorthy-ocean/roms-tools/pull/636))
* The coarse UNIFIED BGC dataset used for testing was updated to have depths of 0 and 5 m available ([#589](https://github.com/CWorthy-ocean/roms-tools/pull/589))
* 2 checks added for a point source when plotting `CDRForcing.plot_distribution()`. Low hsc is treated as a point source ([#600](https://github.com/CWorthy-ocean/roms-tools/pull/600))
* River BGC refactored behind a `RiverBGCDataset` protocol; `RiverForcing` merges dynamic and fill tracers via `fill_river_bgc_concentrations`([#615](https://github.com/CWorthy-ocean/roms-tools/pull/615))
* `Rivr2oRiverBGCDataset` handles yearly file loading, spatial sampling, export-to-concentration conversion, and MARBL tracer mapping ([#615](https://github.com/CWorthy-ocean/roms-tools/pull/615))
* Monthly discharge climatology is expanded to calendar mid-month dates when combined with year-indexed RIVR2O BGC (`expand_monthly_climatology_time_axis`) ([#615](https://github.com/CWorthy-ocean/roms-tools/pull/615))
* CDR analysis tests cover tonnes-CO2 uptake and renamed efficiency fields; `compute_cdr_metrics` requires `DIC_source` in the input dataset alongside other CDR variables. ([#591](https://github.com/CWorthy-ocean/roms-tools/pull/591))
* Nesting operations (align_grids and make_nesting_info) now use more efficient gridding techniques
* Update xgcm API calls to enable support for xgcm>0.10

### Documentation

* The boundary forcing notebook is updated to describe the new NaN-aware horizontal regridding (masked bilinear with inverse-distance extrapolation), replacing the previous "1D versus 2D horizontal fill" discussion, and adds a section comparing the `prefill` source-fill methods (`2d_lateral_fill`, `inverse_dist`, `nearest_s2d`, `nearest_neighbor`) with a strategy table and side-by-side plots of the pre-filled source.
* Both the surface forcing and datasets notebooks are updated to reflect `restoring` function and WOA data ([#589](https://github.com/CWorthy-ocean/roms-tools/pull/589))
* The cdr notebook is updated to reflect interpolation option. Default is same as ROMS, no interpolation ([#601](https://github.com/CWorthy-ocean/roms-tools/pull/601))
* `river_forcing.ipynb` documents GloFAS discharge forcing, RIVR2O BGC forcing, and climatological discharge with year-varying tracers ([#615](https://github.com/CWorthy-ocean/roms-tools/pull/615), [#625](https://github.com/CWorthy-ocean/roms-tools/pull/625))
* Expanded River Forcing methodology in `methods.md` and dataset pages for GloFAS, RIVR2O, and river BGC options ([#615](https://github.com/CWorthy-ocean/roms-tools/pull/615), [#625](https://github.com/CWorthy-ocean/roms-tools/pull/625))
* CDR analysis notebook: describe CO2 uptake (tonnes CO2) and CDR efficiency together, consistent with the metrics and figure. ([#591](https://github.com/CWorthy-ocean/roms-tools/pull/591))
* Notebooks updated to document density-space BGC interpolation ([#620](https://github.com/CWorthy-ocean/roms-tools/pull/620))
* Remove example support for CESM data. Boundary, Surface, Initial. ([#633](https://github.com/CWorthy-ocean/roms-tools/pull/633))
* Added subchunking example code and information on new datasets docs page. ([#627](https://github.com/CWorthy-ocean/roms-tools/pull/627))

### Bugfixes

* Fix for hanging when using the default of streaming from Copernicus for GLORYS output. ([#604](https://github.com/CWorthy-ocean/roms-tools/pull/604))
* Fix for river forcing indexing, sorting and plotting so that river_forcing.plot() and river_forcing.plot_locations() correctly shows top 20 largest rivers when plotting.
* The CO2 unit "µmol mol⁻¹" was causing a netcdf conversion error so these units have been changed to "umol mol-1". ([#645](https://github.com/CWorthy-ocean/roms-tools/pull/645))

## v3.7.0

### Breaking Changes
* `from_file` is now a private function to `Grid`. Files are now loaded as `Grid(filename='grid.nc')` ([#573](https://github.com/CWorthy-ocean/roms-tools/pull/573))
* The `ChildGrid` has been removed. Both a child and parent grid are created using `Grid`, and the functions `align_grids` and `make_edata` are called to adjust bathymetry and do the mapping ([#573](https://github.com/CWorthy-ocean/roms-tools/pull/573)).

### New Features

* `make_edata` changed to `make_nesting_info`
* `to_yaml` and `from_yaml` were adjusted to handle child grids after they've been modified ([#573](https://github.com/CWorthy-ocean/roms-tools/pull/573))
* Nesting now supports optional baroclinic pressure fluxes via metadata ([#568](https://github.com/CWorthy-ocean/roms-tools/pull/568))
* Include time records strictly outside start/end bounds for `SurfaceForcing`, `BoundaryForcing` ([#547](https://github.com/CWorthy-ocean/roms-tools/pull/547))
* Nesting operations now infer open boundaries from the mask by default and supports optional BGC boundary outputs via metadata ([#550](https://github.com/CWorthy-ocean/roms-tools/pull/550))
* Memory savings and speedup for vertical regridding in `InitialConditions` and `BoundaryForcing` ([#528](https://github.com/CWorthy-ocean/roms-tools/pull/528))
* Potential memory savings and speedup for reading of optimally-chunked netcdf source data files in `InitialConditions`, `BoundaryForcing`, and `SurfaceForcing` ([#572](https://github.com/CWorthy-ocean/roms-tools/pull/572))
* Option to automatically close narrow 1-cell water channels during mask generation via `Grid.update_mask(close_narrow_channels=True)` or `Grid(close_narrow_channels=True)`; integrated into the standard mask workflow
* The end-to-end example notebook can now be downloaded as a plain Python script from the docs ([#630](https://github.com/CWorthy-ocean/roms-tools/pull/630))


### Internal Changes

* A function to create a dict from a `Grid` obj ([#573](https://github.com/CWorthy-ocean/roms-tools/pull/573))
* A function to check if child wet points are outside the parent ([#573](https://github.com/CWorthy-ocean/roms-tools/pull/573))
* `ChildGrid` tests were adapted to the new framework ([#573](https://github.com/CWorthy-ocean/roms-tools/pull/573))
* Regression tests for `ChildGrid` ([#550](https://github.com/CWorthy-ocean/roms-tools/pull/550))
* Consolidate vertical regridding objects ([#528](https://github.com/CWorthy-ocean/roms-tools/pull/528))
* Enforce `int32` type on `ChildGrid` mask ([#559](https://github.com/CWorthy-ocean/roms-tools/pull/559))
* Ensure `regionmask>=0.11.0` in `pyproject.toml` ([#565](https://github.com/CWorthy-ocean/roms-tools/pull/565))
* Integrate narrow-channel closing directly into `Grid.update_mask()` (internal `_close_narrow_channels`), iterating north–south and east–west up to 10 passes
* short and long wave radiation time is shifted 1/2 a timestep sooner and have a dim of `rad_time` ([#586](https://github.com/CWorthy-ocean/roms-tools/pull/586))

### Documentation

* Nesting notebook is updated to match refactoring of `ChildGrid` to `Grid` objects. ([#573](https://github.com/CWorthy-ocean/roms-tools/pull/573))
* Move "overview of ROMS-Tools functionality" section from paper to docs ([#554](https://github.com/CWorthy-ocean/roms-tools/pull/554))
* Document `close_narrow_channels` option in `Grid` and `update_mask()`; update notebook examples

### Bugfixes

* Rotate ROMS velocities before regridding ([#522](https://github.com/CWorthy-ocean/roms-tools/pull/522))
* Corrected enclosed-basin filling in mask generation by iterating connected-component labels `1..nreg` in `_fill_enclosed_basins`, preventing spurious interior lakes; updated the enclosed-region test to expect a single connected wet region. ([#577](https://github.com/CWorthy-ocean/roms-tools/pull/577))
* Fix timer logging messages during mask generation so durations render correctly when closing narrow channels and filling enclosed basins

## v3.5.0

### New Features

* Initialize inner-nest initial conditions from outer-nest ROMS restart file ([#513](https://github.com/CWorthy-ocean/roms-tools/pull/513/files))

## v3.4.0

### New Features

* Default boundary selection respects land-only boundaries for `BoundaryForcing` and `ChildGrid` ([#504](https://github.com/CWorthy-ocean/roms-tools/pull/504))
* Partition `eta_u` and `xi_v` dimension if present ([#526](https://github.com/CWorthy-ocean/roms-tools/pull/526))
* Add support for EMOD bathymetry ([#531](https://github.com/CWorthy-ocean/roms-tools/pull/531))

### Breaking Changes

* Remove user-facing control of SSH-adjusted depth coordinates (`adjust_depth_for_sea_surface_height` parameter) for `InitialConditions` and `BoundaryForcing`, enforcing consistent and physically sensible defaults ([#514](https://github.com/CWorthy-ocean/roms-tools/pull/514))
* Remove `horizontal_chunk_size` parameter from `InitialConditions`; the new vertical regridding scheme is sufficiently memory-efficient without it ([#528](https://github.com/CWorthy-ocean/roms-tools/pull/528))

### Internal Changes

* Introduce `ROMSDataset` class analogous to `LatLonDataset` ([#507](https://github.com/CWorthy-ocean/roms-tools/pull/507))
* `LateralFill`: enforce correct dimension order for mask and input arrays ([#517](https://github.com/CWorthy-ocean/roms-tools/pull/517))
* Refactor `rotate_velocities` and staggered interpolation ([#527](https://github.com/CWorthy-ocean/roms-tools/pull/527))

### Bugfixes

* Allow negative tracer flux values for `CDRForcing` ([#510](https://github.com/CWorthy-ocean/roms-tools/pull/510))
* Improve robustness of `Grid.update_topography` for externally generated grids ([#523](https://github.com/CWorthy-ocean/roms-tools/pull/523))

## v3.3.0

### New Features

* Plot wide grids with different cartopy projection ([#496](https://github.com/CWorthy-ocean/roms-tools/pull/496))
* Allow child domains with land points outside parent ([#491](https://github.com/CWorthy-ocean/roms-tools/pull/491))
* Add `apply_mask` option to `plot` function ([#491](https://github.com/CWorthy-ocean/roms-tools/pull/491))
* Improved bathymetry smoothing to better match UCLA MATLAB tools ([#506](https://github.com/CWorthy-ocean/roms-tools/pull/506))

### Internal Changes

* Reorder operations in `ChildGrid` for correctness and clarity ([#491](https://github.com/CWorthy-ocean/roms-tools/pull/491))
* Update `ChildGrid.plot_nesting` to support nesting configurations where the child grid extends beyond the parent domain ([#491](https://github.com/CWorthy-ocean/roms-tools/pull/491))
* Rename `Dataset` to `LatLonDataset` and modularize `RiverDataset` ([#500](https://github.com/CWorthy-ocean/roms-tools/pull/500))

### Documentation

* Document support for child grids that extend beyond parent grids ([#491](https://github.com/CWorthy-ocean/roms-tools/pull/491))

### Bugfixes

* Make unit handling in `RiverForcing.plot_locations()` robust for grids without `mask_rho` units ([#499](https://github.com/CWorthy-ocean/roms-tools/pull/499))
* Only update child boundary indices if boundary not entirely on land ([#503](https://github.com/CWorthy-ocean/roms-tools/pull/503))


## v3.2.0

### New Features

* Enhance `partition_netcdf` flexibility: now supports partitioning multiple input files and allows specifying a custom output directory for saved tiles ([#394](https://github.com/CWorthy-ocean/roms-tools/pull/394))
* Add `join_netcdf` function: users can now re-join ROMS output and partitioned files ([#412](https://github.com/CWorthy-ocean/roms-tools/pull/412))
* Option to plot bathymetry along fixed lat/lon section ([#399](https://github.com/CWorthy-ocean/roms-tools/pull/399))
* Truly centered Gaussian CDR releases, reflecting recent changes in ucla-roms ([#413](https://github.com/CWorthy-ocean/roms-tools/pull/413))
* Introduce GLORYS streaming support for `InitialConditions` using copernicusmarine — not recommended yet; performance remains a blocker ([#424](https://github.com/CWorthy-ocean/roms-tools/pull/424))
* Allow performing CDR analysis, including plotting CDR uptake curves ([#417](https://github.com/CWorthy-ocean/roms-tools/pull/417))
* Introduce parameter `allow_flex_time` for `InitialConditions` controlling how strictly `ini_time` is handled ([#460](https://github.com/CWorthy-ocean/roms-tools/pull/460))
* Add utility function `get_glorys_bounds` to return the min/max latitude and longitude required for GLORYS downloads for a fixed domain ([#445](https://github.com/CWorthy-ocean/roms-tools/pull/445))
* Add `compute_total_cdr_source ` method to `CDRForcing`, which computes integrated tracer quantities for all releases and returns a pandas DataFrame including a units row ([#444](https://github.com/CWorthy-ocean/roms-tools/pull/444))
* Plot ensembles of CDR uptake curves and their mean and standard deviation ([#467](https://github.com/CWorthy-ocean/roms-tools/pull/467))
* Allow custom shapefiles (such as GSHHS) to be used for coastline masking ([#475](https://github.com/CWorthy-ocean/roms-tools/pull/475))

### Breaking Changes

* Default of new `allow_flex_time` parameter for `InitialConditions` is set to `False`. Old behaviour was `allow_flex_time = True`. ([#460](https://github.com/CWorthy-ocean/roms-tools/pull/460))

### Documentation

* Add an end-to-end example to help users run through the full workflow ([#468](https://github.com/CWorthy-ocean/roms-tools/pull/468))

### Bugfixes

* Fix bug in creation of `InitialConditions` ([#460](https://github.com/CWorthy-ocean/roms-tools/pull/460))
* Remove coordinate variables in nesting info file that conflict with ROMS expectations ([#487](https://github.com/CWorthy-ocean/roms-tools/pull/487))
* Allow regridding of 2D fields ([#485](https://github.com/CWorthy-ocean/roms-tools/pull/485))

## v3.1.2

### New Features

* Enhance `partition_netcdf` flexibility: now supports partitioning multiple input files and allows specifying a custom output directory for saved tiles ([#394](https://github.com/CWorthy-ocean/roms-tools/pull/394))
* Option to plot bathymetry along fixed lat/lon section ([#399](https://github.com/CWorthy-ocean/roms-tools/pull/399))
* Truly centered Gaussian CDR releases, reflecting recent changes in ucla-roms ([#413](https://github.com/CWorthy-ocean/roms-tools/pull/413))

### Internal Changes

* Require xgcm version >= 0.9.0 ([#425](https://github.com/CWorthy-ocean/roms-tools/pull/425))

### Documentation

* Fix broken link to GLORYS dataset ([#397](https://github.com/CWorthy-ocean/roms-tools/pull/397))
* Include recommendation about `interp_frc` in INFO message ([#352](https://github.com/CWorthy-ocean/roms-tools/issues/352))
* Document downloading of external datasets ([#445](https://github.com/CWorthy-ocean/roms-tools/pull/445))

## v3.1.1

### Internal Changes

* Add zarr as optional dependency ([#393](https://github.com/CWorthy-ocean/roms-tools/pull/393))

## v3.1.0

### New Features

* Allow plotting of a selected subset of river locations or time series, using the `river_names` argument ([#389](https://github.com/CWorthy-ocean/roms-tools/pull/389))
* Limit plotting to a maximum of 20 rivers/CDR forcings to match colormap constraints, with a warning if more are provided ([#389](https://github.com/CWorthy-ocean/roms-tools/pull/389))
* A unified `plot` function is now available, enabling users to create custom plots more easily ([#375](https://github.com/CWorthy-ocean/roms-tools/pull/375))
```python
from roms_tools.plot import plot
plot(field, grid.ds)
```
* Gaussian CDR plots replicate the internal behavior of ROMS more accurately ([#379](https://github.com/CWorthy-ocean/roms-tools/pull/379))
* Section plots now include gray topography shading ([#379](https://github.com/CWorthy-ocean/roms-tools/pull/379))
* Grid latitude/longitude generation is updated to match UCLA MATLAB tools ([#381](https://github.com/CWorthy-ocean/roms-tools/pull/381))
* Bathymetry smoothing is modified by reducing the smoothing scale and applying an area-weighted scheme ([#381](https://github.com/CWorthy-ocean/roms-tools/pull/381))
* Remove cartopy coastlines from plots for the sake of clarity ([#387](https://github.com/CWorthy-ocean/roms-tools/pull/387))

### Breaking Changes

* `Grid.plot()` no longer accepts the `bathymetry` argument. Bathymetry is now always plotted by default. ([#375](https://github.com/CWorthy-ocean/roms-tools/pull/375))

### Internal Changes

* Most classes now delegate their `.plot()` methods to the centralized plot function, reducing code duplication and simplifying maintenance. ([#375](https://github.com/CWorthy-ocean/roms-tools/pull/375))
* Implement ruff rules ([#382](https://github.com/CWorthy-ocean/roms-tools/pull/382))
* Implement streamable default datasources for GLORYS ([#386](https://github.com/CWorthy-ocean/roms-tools/pull/386))

### Documentation

### Bugfixes

* Prevent plotting errors when more than 20 CDR or river forcings are present ([#389](https://github.com/CWorthy-ocean/roms-tools/pull/389))
* Fix bug incorrectly identifying CDR releases as outside the domain ([#377](https://github.com/CWorthy-ocean/roms-tools/pull/377))
* Add a de-duplication step that ensures that river names are unique ([#378](https://github.com/CWorthy-ocean/roms-tools/pull/378))
* Grid boundary plotting now provides a more accurate and consistent visual representation, with a default edge color of black. ([#375](https://github.com/CWorthy-ocean/roms-tools/pull/375))
* Handle overlapping rivers correctly ([#356](https://github.com/CWorthy-ocean/roms-tools/pull/356))

## v3.0.0

### New Features

* Visualize Gaussian distribution associated with CDR releases ([#345](https://github.com/CWorthy-ocean/roms-tools/pull/345))
* Make `Grid.from_file()` more robust for non-ROMS-Tools-generated grids ([#365](https://github.com/CWorthy-ocean/roms-tools/pull/365))
* Optimize wind drop-off calculation to avoid out-of-memory errors ([#367](https://github.com/CWorthy-ocean/roms-tools/pull/367))
* Option to stream ERA5 data directly from the cloud so that users do not have to pre-download ERA5 data ([#357](https://github.com/CWorthy-ocean/roms-tools/pull/357))
* Option for wind drop-off near the coasts in `SurfaceForcing` ([#351](https://github.com/CWorthy-ocean/roms-tools/pull/351))
* Option to ignore coarse dimensions when partitioning ([#348](https://github.com/CWorthy-ocean/roms-tools/pull/348))
* Ensure clean initialization of `SurfaceForcing` with ERA5 data (no warnings) ([#337](https://github.com/CWorthy-ocean/roms-tools/pull/337))
* Handle duplicate time entries in source data ([#336](https://github.com/CWorthy-ocean/roms-tools/pull/336))
* Set BGC tracers in rivers to non-zero default values ([#326](https://github.com/CWorthy-ocean/roms-tools/pull/326))
* Add `.get_tracer_metadata()` method to `VolumeRelease` and `TracerPerturbation` to allow users to inspect expected tracer units ahead of time ([#327](https://github.com/CWorthy-ocean/roms-tools/pull/327))
* Include tracer units in CDR forcing YAML files ([#327](https://github.com/CWorthy-ocean/roms-tools/pull/327))
* Add `CDRForcing` as a unified interface for CDR releases with and without volume flux ([#301](https://github.com/CWorthy-ocean/roms-tools/pull/301))
* Introduce `TracerPerturbation` for tracer-only CDR scenarios ([#301](https://github.com/CWorthy-ocean/roms-tools/pull/301))
* Add `.plot_tracer_flux()` method for visualizing tracer flux time series ([#301](https://github.com/CWorthy-ocean/roms-tools/pull/301))
* Allow bigger grid sizes of up to 25000 km ([#311](https://github.com/CWorthy-ocean/roms-tools/pull/311))
* Allow larger bottom control parameter `theta_b` up to 10 ([#317](https://github.com/CWorthy-ocean/roms-tools/pull/317))

### Breaking Changes

* Remove class `CDRVolumePointSource` ([#301](https://github.com/CWorthy-ocean/roms-tools/pull/301))
* Require users to explicitly construct `VolumeRelease` and `TracerPerturbation` objects ([#301](https://github.com/CWorthy-ocean/roms-tools/pull/301))
* Drop support for Python 3.10 ([#309](https://github.com/CWorthy-ocean/roms-tools/pull/309))

### Internal Changes

* Introduce Pydantic `Release` object refactoring the `CDRVolumePointSource` ([#298](https://github.com/CWorthy-ocean/roms-tools/pull/298))
* Add zero padding to `partition_netcdf` file numbers in filenames ([#300](https://github.com/CWorthy-ocean/roms-tools/pull/300))
* Refactor `Release` into its own module with subclassing (`VolumeRelease`, `TracerPerturbation`) ([#301](https://github.com/CWorthy-ocean/roms-tools/pull/301))
* Add new core classes: `ReleaseSimulationManager`, `ReleaseCollector`, and `CDRForcingDatasetBuilder` ([#301](https://github.com/CWorthy-ocean/roms-tools/pull/301))

### Documentation

* Update example notebook demonstrating new `CDRForcing` workflow and release configuration ([#301](https://github.com/CWorthy-ocean/roms-tools/pull/301))
* Example notebooks now use updated unified BGC datasets ([#320](https://github.com/CWorthy-ocean/roms-tools/pull/320))

### Bugfixes

* Fix plotting `ROMSOutput` for grids that straddle the dateline ([#347](https://github.com/CWorthy-ocean/roms-tools/pull/347))
* Report topography source path in NetCDF grid file so that the sequence `Grid.from_file()` --> `grid.to_yaml()` works ([#353](https://github.com/CWorthy-ocean/roms-tools/pull/353))
* Fix bug related to passing an `ax` to plotting methods ([#325](https://github.com/CWorthy-ocean/roms-tools/pull/325))
* Fix bug for `grid = Grid.from_file()` --> `grid.to_yaml()` sequence ([#334](https://github.com/CWorthy-ocean/roms-tools/pull/334))
* Fix handling of optional variables in Unified BGC datasets ([#320](https://github.com/CWorthy-ocean/roms-tools/pull/320))

## v2.7.0

### New Features

* New class `CDRVolumePointSource` for creating Carbon Dioxide Removal (CDR) forcing in ROMS simulations. It supports point-source injection of water and BGC tracers at fixed locations, designed for field-scale deployments, where localized mixing is essential ([#295](https://github.com/CWorthy-ocean/roms-tools/pull/295))
* `TidalForcing` class now works with original (rather than postprocessed) TPXO data ([#254](https://github.com/CWorthy-ocean/roms-tools/pull/254))

### Breaking Changes

* `TidalForcing` class now expects original (rather than postprocessed) TPXO data. See documentation for details. ([#254](https://github.com/CWorthy-ocean/roms-tools/pull/254))

### Internal Changes

* Correct default value for NOx from 1e-13 to 1e-12 kg/m2/s ([#294](https://github.com/CWorthy-ocean/roms-tools/pull/294))
* The `TidalForcing` class now correctly handles staggered grid of TPXO data ([#254](https://github.com/CWorthy-ocean/roms-tools/pull/254))
* The `TidalForcing` class now includes enhanced and more robust constituent correction, making it compatible with newer TPXO products ([#254](https://github.com/CWorthy-ocean/roms-tools/pull/254))
* The  Self-Attraction and Loading (SAL) correction for the tidal forcing is sourced internally from the TPXO09v2a dataset since it is not included in the regularly updated TPXO datasets ([#254](https://github.com/CWorthy-ocean/roms-tools/pull/254))

### Documentation

* Updated documentation for the `TidalForcing` class and its dataset requirements ([#254](https://github.com/CWorthy-ocean/roms-tools/pull/254))

## v2.6.2

### New Features

* Enable reading from unified BGC dataset ([#274](https://github.com/CWorthy-ocean/roms-tools/pull/274))

### Internal Changes

* Refactoring of `InitialConditions`, `BoundaryForcing`, and `SurfaceForcing` to accommodate optional variable names ([#274](https://github.com/CWorthy-ocean/roms-tools/pull/274))
* Modification of the `Dataset` class including the `choose_subdomain` method, the capability to handle fractional days in a climatology, and the addition of a `needs_lateral_fill` attribute ([#274](https://github.com/CWorthy-ocean/roms-tools/pull/274))
* Separation of `river_flux` variable into `river_index` and `river_fraction` ([#291](https://github.com/CWorthy-ocean/roms-tools/pull/291))

## v2.6.1

### New Features

* Support to regrid ROMS output data onto lat-lon-z grid ([#286](https://github.com/CWorthy-ocean/roms-tools/pull/286))

### Internal Changes

* Rename `river_location` to `river_flux` ([#283](https://github.com/CWorthy-ocean/roms-tools/pull/283))

### Bugfixes

## v2.6.0

### New Features

* Support to plot ROMS output data at lat/lon locations ([#277](https://github.com/CWorthy-ocean/roms-tools/pull/277))
* Support to plot ROMS output data along sections of fixed latitude or longitude ([#278](https://github.com/CWorthy-ocean/roms-tools/pull/278))
* Support to plot ROMS output data at fixed depth ([#279](https://github.com/CWorthy-ocean/roms-tools/pull/279))
* Support for saving a figure of ROMS output data ([#280](https://github.com/CWorthy-ocean/roms-tools/pull/280))

### Internal Changes

* Unfreeze arguments in all dataclasses ([#276](https://github.com/CWorthy-ocean/roms-tools/pull/276))
* Integration with xesmf for horizontal regridding from ROMS ([#277](https://github.com/CWorthy-ocean/roms-tools/pull/277))
* Computation of nominal horizontal resolution in degrees ([#278](https://github.com/CWorthy-ocean/roms-tools/pull/278))
* Integration with xgcm and numba for vertical regridding from ROMS ([#279](https://github.com/CWorthy-ocean/roms-tools/pull/279))

## v2.5.0

### New Features

* Support for creating multi-cell rivers ([#258](https://github.com/CWorthy-ocean/roms-tools/pull/258))
* Support for writing and reading single-cell and multi-cell rivers to/from YAML ([#258](https://github.com/CWorthy-ocean/roms-tools/pull/258))
* Enable plotting ROMS output without boundary; helpful because boundary for ROMS diagnostics consists of zeros ([#265](https://github.com/CWorthy-ocean/roms-tools/pull/265))
* Nicer y-labels for depth plots ([#265](https://github.com/CWorthy-ocean/roms-tools/pull/265))
* Option to enable or disable adjusting for SSH in depth coordinate calculation for `ROMSOutput` ([#269](https://github.com/CWorthy-ocean/roms-tools/pull/269))

### Breaking Changes

* Deprecate `type` parameter in `ROMSOutput` ([#253](https://github.com/CWorthy-ocean/roms-tools/pull/253))
* Write and read the parameter `bypass_validation` to/from YAML ([#249](https://github.com/CWorthy-ocean/roms-tools/pull/249))
* Refactor `Nesting` class and renamed it to `ChildGrid` class to ensure definite serialization ([#250](https://github.com/CWorthy-ocean/roms-tools/pull/250))

### Internal Changes

* Enforce double precision on source data to ensure reproducible results ([#244](https://github.com/CWorthy-ocean/roms-tools/pull/244))
* Results produced with vs. without Dask in test suite now pass with `xr.testing.assert_equal` confirming reproducibility ([#244](https://github.com/CWorthy-ocean/roms-tools/pull/244))
* Document the option for `start_time = None` and `end_time = None` in the docstrings for `BoundaryForcing` and `SurfaceForcing`, specifying that when both are `None`, no time filtering is applied to the data. Also, ensure a warning is raised in this case to inform the user. ([#249](https://github.com/CWorthy-ocean/roms-tools/pull/249))
* Move conversion to double precision to after choosing subdomain of source data, ensuring a speed-up in grid generation and other forcing datasets that do not use Dask ([#264](https://github.com/CWorthy-ocean/roms-tools/pull/264))

### Documentation

* Documentation on how to use ROMS-Tools with Dask ([#245](https://github.com/CWorthy-ocean/roms-tools/pull/245))
* More detailed documentation of `ROMSOutput` ([#269](https://github.com/CWorthy-ocean/roms-tools/pull/269))

### Bugfixes

## v2.4.0

### New Features

* Introduce new parameter `coarse_grid_mode` for `SurfaceForcing`. The default `coarse_grid_mode = "auto"` automatically decides whether it makes sense to interpolate onto the coarse grid, which saves computations ([#228](https://github.com/CWorthy-ocean/roms-tools/pull/228))
* New default for `correct_radiation` in `SurfaceForcing` is `True` ([#228](https://github.com/CWorthy-ocean/roms-tools/pull/228))
* New default for `bathymetry` in `Grid.plot()` is `True` ([#234](https://github.com/CWorthy-ocean/roms-tools/pull/234))
* New default for `group` in `SurfaceForcing.save()` and `BoundaryForcing.save()` is `True` ([#236](https://github.com/CWorthy-ocean/roms-tools/pull/236))
* Option to adjust depth for sea surface height when creating `InitialConditions` and `BoundaryForcing` ([#240](https://github.com/CWorthy-ocean/roms-tools/pull/240))
* New parameter `horizontal_chunk_size` for `InitialConditions`, which ensures the feasibility of processing initial conditions for large domains, both in terms of memory footprint and compute times ([#241](https://github.com/CWorthy-ocean/roms-tools/pull/241))

### Breaking Changes

* Remove support for partitioning files upon saving ([#221](https://github.com/CWorthy-ocean/roms-tools/pull/221))
* Remove parameter `use_coarse_grid` for `SurfaceForcing` class ([#228](https://github.com/CWorthy-ocean/roms-tools/pull/228))
* Remove parameter `filepath_grid` from `RiverForcing.save()` method ([#232](https://github.com/CWorthy-ocean/roms-tools/pull/232))

### Internal Changes

* Parallelize computation of radiation correction, leading to a hugely improved memory footprint for surface forcing generation ([#227](https://github.com/CWorthy-ocean/roms-tools/pull/227))
* For computation of radiation correction, swap order of temporal and spatial interpolation to further improve memory footprint ([#227](https://github.com/CWorthy-ocean/roms-tools/pull/227))
* Write river locations into river forcing file rather than into grid file ([#232](https://github.com/CWorthy-ocean/roms-tools/pull/232))
* When appropriate, only compare data hashes rather than file hashes in automated test suite ([#235](https://github.com/CWorthy-ocean/roms-tools/pull/235))
* Slightly shift one of the test grids away from the Greenwich meridian ([#235](https://github.com/CWorthy-ocean/roms-tools/pull/235))
* The partitioning functions are moved to their own subdirectory `tiling` ([#236](https://github.com/CWorthy-ocean/roms-tools/pull/236))
* Internal refactoring of depth coordinate computation ([#240](https://github.com/CWorthy-ocean/roms-tools/pull/240))

### Documentation

* New features and defaults are documented for `SurfaceForcing` (([#228](https://github.com/CWorthy-ocean/roms-tools/pull/228))
* Improvements to the notebook that documents the partioning functionality ([#236](https://github.com/CWorthy-ocean/roms-tools/pull/236))
* Document the option to adjust depth for sea surface height ([#240](https://github.com/CWorthy-ocean/roms-tools/pull/240))
* More realistic, higher-resolution domains in the example notebooks, which use the SRTM15 topography to discourage the user from employing the default ETOPO5 topography ([#241](https://github.com/CWorthy-ocean/roms-tools/pull/241))

### Bugfixes

* Fix bug in validation step for surface forcing ([#227](https://github.com/CWorthy-ocean/roms-tools/pull/227))

## v2.3.0

### New Features

* `ROMSOutput` class for analyzing ROMS model output ([#217](https://github.com/CWorthy-ocean/roms-tools/pull/217))

### Bugfixes

* Correctly handle list of files in `source` and `bgc_source` in YAML files ([#218](https://github.com/CWorthy-ocean/roms-tools/pull/218))

## v2.2.1

### Bugfixes

* Correctly write Pathlib `bgc_source` to YAML file ([#215](https://github.com/CWorthy-ocean/roms-tools/pull/215))

## v2.2.0

### Bugfixes

* Fix bug in validation of tidal forcing which led to memory blow-ups ([#211](https://github.com/CWorthy-ocean/roms-tools/pull/211))
* Make sure correct masks are used for validation ([#214](https://github.com/CWorthy-ocean/roms-tools/pull/214))
* Correctly write Pathlib objects to YAML file ([#212](https://github.com/CWorthy-ocean/roms-tools/pull/212))

## v2.1.0

### New Features

* Nesting capability ([#204](https://github.com/CWorthy-ocean/roms-tools/pull/204))
* Option to bypass validation ([#206](https://github.com/CWorthy-ocean/roms-tools/pull/206))
* Latitude and longitude labels are added to spatial plots ([#208](https://github.com/CWorthy-ocean/roms-tools/pull/208))

### Internal Changes

* Dirty tagging in the versioning has been removed ([#202](https://github.com/CWorthy-ocean/roms-tools/pull/202)).

### Documentation

* Release notes have been added to the documentation ([#202](https://github.com/CWorthy-ocean/roms-tools/pull/202)).

### Bugfixes

* Bug with radiation correction in surface forcing has been fixed ([#209](https://github.com/CWorthy-ocean/roms-tools/pull/209)).

## v2.0.0

### New Features

* This release supports more accurate topography regridded from SRTM15, but also still supports the previous ETOPO5 topography ([#172](https://github.com/CWorthy-ocean/roms-tools/pull/172)).
* The land mask is improved since it is now inferred from a separate coastline dataset rather than from the regridded topography ([#172](https://github.com/CWorthy-ocean/roms-tools/pull/172)).

### Breaking Changes

* The topography format is no longer backward compatible. The syntax for specifying the topography source has changed ([#172](https://github.com/CWorthy-ocean/roms-tools/pull/172)). The new format is
```
grid = Grid(topography_source={"name": "ETOPO5"})
```
instead of the  previous format
```
grid = Grid(topography_source="ETOPO5")
```

### Internal Changes

* Topography regridding function has been generalized ([#172](https://github.com/CWorthy-ocean/roms-tools/pull/172)).
* The classes {py:obj}`roms_tools.setup.datasets.ETOPO5Dataset` and {py:obj}`roms_tools.setup.datasets.SRTM15Dataset` have been introduced ([#172](https://github.com/CWorthy-ocean/roms-tools/pull/172)).
* The {py:obj}`roms_tools.setup.datasets.Dataset` class has been made more performant by
    - ensuring that global datasets are only concatenated along the longitude dimension when necessary and
    - restricting to the necessary latitute range first before concatenation ([#172](https://github.com/CWorthy-ocean/roms-tools/pull/172)).
* Layer and interface depths are not computed as part of grid generation any longer because this can blow memory for large domains. Instead, layer and interface depths are only computed when needed as part of initial conditions and boundary forcing generation ([#172](https://github.com/CWorthy-ocean/roms-tools/pull/172)).

### Documentation

* SRTM15 topography examples have been added to the documentation ([#172](https://github.com/CWorthy-ocean/roms-tools/pull/172)).

### Bugfixes
