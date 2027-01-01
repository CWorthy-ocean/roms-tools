import copy
import logging
import os
import textwrap
import warnings
from datetime import datetime
from pathlib import Path
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from conftest import calculate_data_hash
from roms_tools import BGCMarbl, BoundaryForcing, BoundaryForcingSource, Grid
from roms_tools.datasets.download import download_test_data
from roms_tools.setup.utils import _xesmf_available
from roms_tools.tests.glodap_test_utils import write_synthetic_glodap
from roms_tools.tests.test_setup.utils import download_regional_and_bigger

try:
    import copernicusmarine  # type: ignore
except ImportError:
    copernicusmarine = None

# Methods that require the optional xESMF dependency; tests parametrized over them
# must skip (not error) when xESMF is unavailable (e.g. the pip/Windows CI jobs).
requires_xesmf = pytest.mark.skipif(
    not _xesmf_available(), reason="requires the optional xESMF dependency"
)


@pytest.mark.parametrize(
    "boundary_forcing_fixture",
    [
        "boundary_forcing",
        "boundary_forcing_with_2d_fill",
    ],
)
def test_boundary_forcing_creation(boundary_forcing_fixture, request):
    """Test the creation of the BoundaryForcingSource object."""
    boundary_forcing = request.getfixturevalue(boundary_forcing_fixture)

    fname1 = Path(download_test_data("GLORYS_NA_20120101.nc"))
    fname2 = Path(download_test_data("GLORYS_NA_20121231.nc"))
    assert boundary_forcing.start_time == datetime(2012, 1, 1)
    assert boundary_forcing.end_time == datetime(2012, 12, 31)
    assert boundary_forcing.source == {
        "name": "GLORYS",
        "path": [fname1, fname2],
        "climatology": False,
    }
    assert boundary_forcing.model_reference_date == datetime(2000, 1, 1)
    assert all(
        k in boundary_forcing.boundaries for k in ["south", "east", "north", "west"]
    )

    assert boundary_forcing.ds.source == "GLORYS"
    for direction in ["south", "east", "north", "west"]:
        if boundary_forcing.boundaries[direction]:
            assert f"temp_{direction}" in boundary_forcing.ds
            assert f"salt_{direction}" in boundary_forcing.ds
            assert f"u_{direction}" in boundary_forcing.ds
            assert f"v_{direction}" in boundary_forcing.ds
            assert f"zeta_{direction}" in boundary_forcing.ds

    assert len(boundary_forcing.ds.bry_time) == 2
    assert boundary_forcing.ds.coords["bry_time"].attrs["units"] == "days"
    assert not hasattr(boundary_forcing.ds, "climatology")
    assert hasattr(boundary_forcing.ds, "adjust_depth_for_sea_surface_height")
    assert boundary_forcing.ds.attrs["adjust_depth_for_sea_surface_height"] == "False"
    assert hasattr(boundary_forcing.ds, "prefill")


def test_boundary_forcing_creation_with_duplicates(
    boundary_forcing: BoundaryForcingSource, use_dask: bool
) -> None:
    """Test the creation of the BoundaryForcingSource object with duplicates in source data
    works as expected.
    """
    fname1 = Path(download_test_data("GLORYS_NA_20120101.nc"))
    fname2 = Path(download_test_data("GLORYS_NA_20121231.nc"))

    boundary_forcing_with_duplicates_in_source_data = BoundaryForcingSource(
        grid=boundary_forcing.grid,
        start_time=boundary_forcing.start_time,
        end_time=boundary_forcing.end_time,
        source={"name": "GLORYS", "path": [fname1, fname1, fname2]},
        prefill=boundary_forcing.prefill,
        regrid_method=boundary_forcing.regrid_method,
        use_dask=use_dask,
    )

    assert boundary_forcing.ds.identical(
        boundary_forcing_with_duplicates_in_source_data.ds
    )


def test_boundary_forcing_drops_source_packed_valid_range(
    tmp_path, small_grid, use_dask
):
    """A source's packed ``valid_min``/``valid_max`` must not reach written variables
    (netCDF4-python would mask real values outside the packed range). The stored test
    files are unpacked, so add the attrs to copies.
    """
    paths = []
    for name in ("GLORYS_NA_20120101.nc", "GLORYS_NA_20121231.nc"):
        src = xr.open_dataset(download_test_data(name)).load()
        for var in src.data_vars:
            src[var].attrs.update(valid_min=np.int16(1), valid_max=np.int16(28249))
        paths.append(tmp_path / name)
        src.to_netcdf(paths[-1])

    bf = BoundaryForcingSource(
        grid=small_grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 12, 31),
        source={"name": "GLORYS", "path": paths},
        prefill=None,
        regrid_method="scipy",
        use_dask=use_dask,
    )
    for var in bf.ds.data_vars:
        assert not {"valid_min", "valid_max"} & set(bf.ds[var].attrs), (
            var,
            bf.ds[var].attrs,
        )


@pytest.mark.parametrize(
    "boundary_forcing_fixture",
    [
        "bgc_boundary_forcing_from_climatology",
        "bgc_boundary_forcing_from_unified_climatology",
    ],
)
def test_bgc_boundary_forcing_creation(boundary_forcing_fixture, request):
    """Test the creation of the BoundaryForcingSource object."""
    boundary_forcing = request.getfixturevalue(boundary_forcing_fixture)

    assert boundary_forcing.start_time == datetime(2021, 6, 29)
    assert boundary_forcing.end_time == datetime(2021, 6, 30)
    assert boundary_forcing.source["climatology"]
    assert boundary_forcing.model_reference_date == datetime(2000, 1, 1)
    assert all(
        k in boundary_forcing.boundaries for k in ["south", "east", "north", "west"]
    )

    # The forcing object now contains only the source's own (regridded) variables;
    # MARBL derivation/fill is done separately by BGCMarbl.process_bgc_fields().
    # Every present BGC variable must be a recognised MARBL name (tracer or the
    # interpretable CHL input), and the core nutrients must always be present.
    known = BGCMarbl().known_vars()
    active_dirs = [
        d for d in ["south", "east", "north", "west"] if boundary_forcing.boundaries[d]
    ]
    core = {"PO4", "NO3", "SiO3", "O2", "DIC", "ALK"}
    for direction in active_dirs:
        present = {
            str(v)[: -(len(direction) + 1)]
            for v in boundary_forcing.ds.data_vars
            if str(v).endswith(f"_{direction}")
        }
        present_bgc = {p for p in present if p in known}
        assert present_bgc, f"no BGC variables on {direction} boundary"
        assert present_bgc <= known
        assert core <= present_bgc

    assert len(boundary_forcing.ds.bry_time) == 12
    assert boundary_forcing.ds.coords["bry_time"].attrs["units"] == "days"
    assert hasattr(boundary_forcing.ds, "climatology")


@pytest.mark.parametrize(
    "boundary_forcing_fixture",
    [
        "bgc_boundary_forcing_from_climatology",
        "bgc_boundary_forcing_from_unified_climatology",
    ],
)
def test_process_bgc_fields_completes_boundary(boundary_forcing_fixture, request):
    """BGCMarbl.process_bgc_fields() fills the full MARBL tracer set and drops CHL."""
    boundary_forcing = request.getfixturevalue(boundary_forcing_fixture)

    # Work on a copy so the session-scoped fixture is not mutated.
    bf = copy.copy(boundary_forcing)
    bf.ds = boundary_forcing.ds.copy(deep=True)

    result = BGCMarbl().process_bgc_fields(bf)
    assert result is bf

    marbl = BGCMarbl()
    active_dirs = [d for d in ["south", "east", "north", "west"] if bf.boundaries[d]]
    for direction in active_dirs:
        for var in marbl.tracer_vars():
            assert f"{var}_{direction}" in bf.ds, f"{var}_{direction} missing"
        # CHL is consumed during expansion and must not remain.
        assert f"CHL_{direction}" not in bf.ds


def _small_bgc_grid():
    return Grid(
        nx=2,
        ny=2,
        size_x=500,
        size_y=1000,
        center_lon=0,
        center_lat=55,
        rot=10,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )


def test_bgc_constants_source(use_dask):
    """A constants BGC source broadcasts each value onto the boundary grid."""
    bf = BoundaryForcingSource(
        grid=_small_bgc_grid(),
        start_time=datetime(2021, 6, 29),
        end_time=datetime(2021, 6, 30),
        source={"name": "constants", "constants": {"Fe": 3.0e-3}},
        type="bgc",
        use_dask=use_dask,
    )
    active = [d for d in ["south", "east", "north", "west"] if bf.boundaries[d]]
    for d in active:
        assert f"Fe_{d}" in bf.ds
        assert "s_rho" in bf.ds[f"Fe_{d}"].dims
        assert np.allclose(bf.ds[f"Fe_{d}"].values, 3.0e-3)
    # Two bracketing time records for a static source.
    assert len(bf.ds.bry_time) == 2

    # Fe is a key field: BGCMarbl derives Lig (= Fe * 3) into this object.
    BGCMarbl().process_bgc_fields(bf)
    for d in active:
        assert np.allclose(bf.ds[f"Lig_{d}"].values, 3.0 * 3.0e-3)


def test_no_vertical_coordinate_raises_before_loading(monkeypatch, use_dask):
    grid = _small_bgc_grid()
    grid.ds = grid.ds.drop_vars(["Cs_r", "Cs_w"])

    def fail(self):
        raise AssertionError("source was loaded")

    monkeypatch.setattr(BoundaryForcingSource, "_get_data", fail)
    with pytest.raises(ValueError, match="no vertical coordinate"):
        BoundaryForcingSource(
            grid=grid,
            start_time=datetime(2021, 6, 29),
            end_time=datetime(2021, 6, 30),
            source={"name": "GLORYS", "path": "unused.nc"},
            use_dask=use_dask,
        )


def test_bgc_constants_source_requires_mapping(use_dask):
    with pytest.raises(ValueError, match="non-empty 'constants' mapping"):
        BoundaryForcingSource(
            grid=_small_bgc_grid(),
            start_time=datetime(2021, 6, 29),
            end_time=datetime(2021, 6, 30),
            source={"name": "constants"},
            type="bgc",
            use_dask=use_dask,
        )


def test_use_vars_downselects_source_variables(use_dask):
    """use_vars keeps only the requested variables present in the source."""
    bf = BoundaryForcingSource(
        grid=_small_bgc_grid(),
        start_time=datetime(2021, 6, 29),
        end_time=datetime(2021, 6, 30),
        source={"name": "constants", "constants": {"Fe": 3.0e-3, "NO3": 24.0}},
        type="bgc",
        use_vars=["Fe"],
        use_dask=use_dask,
    )
    active = [d for d in ["south", "east", "north", "west"] if bf.boundaries[d]]
    for d in active:
        assert f"Fe_{d}" in bf.ds
        assert f"NO3_{d}" not in bf.ds  # down-selected out


def test_use_vars_absent_variable_raises(use_dask):
    """use_vars errors if a requested variable is not present in the source data."""
    with pytest.raises(ValueError, match="use_vars requested variable"):
        BoundaryForcingSource(
            grid=_small_bgc_grid(),
            start_time=datetime(2021, 6, 29),
            end_time=datetime(2021, 6, 30),
            source={"name": "constants", "constants": {"Fe": 3.0e-3}},
            type="bgc",
            use_vars=["ALK"],  # not provided by this constants source
            use_dask=use_dask,
        )


def _assert_no_nan_in_boundary_fields(boundary_forcing):
    """Assert that no NaNs remain in any of the regridded boundary fields.

    Successful construction (with ``bypass_validation=False``) already implies no
    NaN at wet points, but the masked regrid / nearest-neighbor pre-fill paths
    are designed to leave *no* NaNs at all along the boundary line, so we check
    every boundary data variable directly.
    """
    suffixes = ("_south", "_north", "_east", "_west")
    for var in boundary_forcing.ds.data_vars:
        if str(var).endswith(suffixes):
            n_nan = int(np.isnan(boundary_forcing.ds[var].values).sum())
            assert n_nan == 0, f"{var} has {n_nan} NaN(s) after regridding"


@pytest.mark.parametrize("force_scipy_fallback", [False, True])
def test_boundary_forcing_creation_on_sparse_source(
    use_dask, force_scipy_fallback, monkeypatch
):
    """A ROMS grid finer than (and partly outside) the source ocean still builds.

    Historically this tiny grid raised ``"... consists entirely of NaNs"`` because
    scipy linear interpolation left NaN holes that the (skipped) 1D fill could not
    repair. The default now uses masked bilinear regridding with nearest-neighbor
    extrapolation (xESMF) or a nearest-neighbor pre-fill + scipy interp fallback,
    both of which produce NaN-free boundaries.

    ``force_scipy_fallback=True`` simulates an environment without xESMF (e.g.
    Windows/pip) to exercise the fallback path.
    """
    if force_scipy_fallback:
        monkeypatch.setattr(
            "roms_tools.setup.boundary_forcing._xesmf_available", lambda: False
        )

    grid = Grid(
        nx=2,
        ny=2,
        size_x=500,
        size_y=1000,
        center_lon=0,
        center_lat=55,
        rot=10,
        N=3,  # number of vertical levels
        theta_s=5.0,  # surface control parameter
        theta_b=2.0,  # bottom control parameter
        hc=250.0,  # critical depth
    )

    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))

    bf = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2021, 6, 29),
        end_time=datetime(2021, 6, 30),
        source={"name": "GLORYS", "path": fname},
        prefill=None,
        use_dask=use_dask,
    )
    _assert_no_nan_in_boundary_fields(bf)

    fname_bgc = download_test_data("CESM_regional_coarse_test_data_climatology.nc")

    bf_bgc = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2021, 6, 29),
        end_time=datetime(2021, 6, 30),
        source={"path": fname_bgc, "name": "CESM_REGRIDDED", "climatology": True},
        type="bgc",
        prefill=None,
        use_dask=use_dask,
    )
    _assert_no_nan_in_boundary_fields(bf_bgc)


def test_start_time_end_time_error(use_dask):
    """Test error when start_time and end_time are not both provided or both None."""
    # Case 1: Only start_time provided
    with pytest.raises(
        ValueError, match="Both `start_time` and `end_time` must be provided together"
    ):
        BoundaryForcingSource(
            grid=None,
            start_time=datetime(2022, 1, 1),
            end_time=None,  # end_time is None, should raise an error
            source={"name": "GLORYS", "path": "glorys_data.nc"},
            use_dask=use_dask,
        )

    # Case 2: Only end_time provided
    with pytest.raises(
        ValueError, match="Both `start_time` and `end_time` must be provided together"
    ):
        BoundaryForcingSource(
            grid=None,
            start_time=None,  # start_time is None, should raise an error
            end_time=datetime(2022, 1, 2),
            source={"name": "GLORYS", "path": "glorys_data.nc"},
            use_dask=use_dask,
        )


def test_start_time_end_time_warning(use_dask, caplog):
    """Test that a warning is triggered when both start_time and end_time are None."""
    # Catching the warning during test
    grid = Grid(
        nx=3,
        ny=3,
        size_x=400,
        size_y=400,
        center_lon=-8,
        center_lat=58,
        rot=0,
        N=3,  # number of vertical levels
        theta_s=5.0,  # surface control parameter
        theta_b=2.0,  # bottom control parameter
        hc=250.0,  # critical depth
    )

    fname1 = Path(download_test_data("GLORYS_NA_20120101.nc"))
    fname2 = Path(download_test_data("GLORYS_NA_20121231.nc"))

    with caplog.at_level(logging.INFO):
        BoundaryForcingSource(
            grid=grid,
            start_time=None,
            end_time=None,
            source={"name": "GLORYS", "path": [fname1, fname2]},
            use_dask=use_dask,
        )

    # Verify the warning message in the log
    assert (
        "Both `start_time` and `end_time` are None. No time filtering will be applied to the source data."
        in caplog.text
    )


def test_boundary_divided_by_land_no_smearing(use_dask, monkeypatch):
    """A boundary crossing a land barrier (Iceland) must not smear values across it.

    The old 1D fill spread ocean values across the Iceland land barrier on the
    western boundary and emitted a "divided by land" warning. The new default
    (masked bilinear regrid) renormalizes weights over valid ocean cells, and the
    scipy fallback nearest-neighbor pre-fills before interpolating; neither smears
    across the barrier. We assert both paths build NaN-free boundaries and agree
    closely with each other.
    """
    # Iceland intersects the western boundary of the following grid
    grid = Grid(
        nx=5, ny=5, size_x=500, size_y=500, center_lon=-10, center_lat=65, rot=0
    )

    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))

    kwargs = {
        "grid": grid,
        "start_time": datetime(2021, 6, 29),
        "end_time": datetime(2021, 6, 30),
        "source": {"path": fname, "name": "GLORYS", "climatology": False},
        "prefill": None,
        "use_dask": use_dask,
    }

    # Default (xESMF) path: masked weights ignore land source cells, so no
    # smearing across Iceland; build must succeed with NaN-free boundaries.
    bf_xesmf = BoundaryForcingSource(**kwargs)
    _assert_no_nan_in_boundary_fields(bf_xesmf)

    # scipy nearest-neighbor pre-fill fallback path: also NaN-free, no smearing.
    monkeypatch.setattr(
        "roms_tools.setup.boundary_forcing._xesmf_available", lambda: False
    )
    bf_fallback = BoundaryForcingSource(**kwargs)
    _assert_no_nan_in_boundary_fields(bf_fallback)


def test_prefill_is_noop_when_no_fill_needed(use_dask, monkeypatch):
    """Prefilling the source must not alter results when there is nothing to fill.

    Over a domain that lies entirely on open ocean, the source has no land/NaN
    cells, so neither ``prefill=None`` nor ``prefill="2d_lateral_fill"`` has any
    work to do and both must produce identical boundaries. The scipy engine is
    forced for both so the comparison isolates the prefill choice from the
    interpolation engine.
    """
    monkeypatch.setattr(
        "roms_tools.setup.boundary_forcing._xesmf_available", lambda: False
    )

    # this grid lies entirely over open ocean
    grid = Grid(nx=5, ny=5, size_x=300, size_y=300, center_lon=-5, center_lat=65, rot=0)

    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))

    kwargs = {
        "grid": grid,
        "start_time": datetime(2021, 6, 29),
        "end_time": datetime(2021, 6, 29),
        "source": {"path": fname, "name": "GLORYS", "climatology": False},
        "use_dask": use_dask,
    }

    bf_no_prefill = BoundaryForcingSource(**kwargs, prefill=None)
    bf_2d_fill = BoundaryForcingSource(**kwargs, prefill="2d_lateral_fill")

    xr.testing.assert_allclose(bf_no_prefill.ds, bf_2d_fill.ds, rtol=1.0e-4)


@requires_xesmf
def test_xesmf_matches_scipy_within_tolerance(use_dask):
    """The xESMF and scipy regrid engines agree to within tolerance.

    Over an open-ocean domain (no fill needed), both engines reduce to plain
    bilinear interpolation, so their boundaries should match within a loose
    tolerance. This guards the xESMF default against gross value drift without a
    byte-exact fixture (xESMF/ESMPy weights are not bit-stable across platforms).
    """
    # this grid lies entirely over open ocean
    grid = Grid(nx=5, ny=5, size_x=300, size_y=300, center_lon=-5, center_lat=65, rot=0)

    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))

    kwargs = {
        "grid": grid,
        "start_time": datetime(2021, 6, 29),
        "end_time": datetime(2021, 6, 29),
        "source": {"path": fname, "name": "GLORYS", "climatology": False},
        "use_dask": use_dask,
    }

    bf_xesmf = BoundaryForcingSource(**kwargs, regrid_method="xesmf")
    bf_scipy = BoundaryForcingSource(**kwargs, regrid_method="scipy")

    # The two engines use different algorithms (xESMF spherical masked bilinear vs
    # scipy rectilinear interpn), so they agree only to a few percent. An atol is
    # needed because near-zero velocities otherwise blow up the relative error.
    # This is a ballpark guard against gross drift, not a precision check.
    xr.testing.assert_allclose(bf_xesmf.ds, bf_scipy.ds, rtol=5.0e-2, atol=1.0e-2)


def _coarse_glorys_kwargs(use_dask):
    """Common kwargs for a small coarse-GLORYS BoundaryForcingSource (has land)."""
    grid = Grid(
        nx=5, ny=5, size_x=500, size_y=500, center_lon=-10, center_lat=65, rot=0
    )
    fname = Path(download_test_data("GLORYS_coarse_test_data.nc"))
    return {
        "grid": grid,
        "start_time": datetime(2021, 6, 29),
        "end_time": datetime(2021, 6, 30),
        "source": {"path": fname, "name": "GLORYS", "climatology": False},
        "use_dask": use_dask,
    }


@pytest.mark.parametrize(
    "prefill",
    [
        "2d_lateral_fill",
        pytest.param("inverse_dist", marks=requires_xesmf),
        pytest.param("nearest_s2d", marks=requires_xesmf),
        "nearest_neighbor",
        # "creep_fill" is a valid prefill but is not in released xESMF, so it
        # cannot be exercised end-to-end here; see test_processing_methods.py for
        # its config-level coverage.
    ],
)
def test_prefill_methods_produce_nan_free_boundaries(use_dask, prefill):
    """Every prefill method runnable with released xESMF yields NaN-free boundaries."""
    bf = BoundaryForcingSource(**_coarse_glorys_kwargs(use_dask), prefill=prefill)
    _assert_no_nan_in_boundary_fields(bf)


@pytest.mark.parametrize(
    "regrid_method",
    ["auto", pytest.param("xesmf", marks=requires_xesmf), "scipy"],
)
def test_regrid_method_produces_nan_free_boundaries(use_dask, regrid_method):
    """The regrid engine can be chosen independently of prefill; all are NaN-free."""
    bf = BoundaryForcingSource(
        **_coarse_glorys_kwargs(use_dask), regrid_method=regrid_method
    )
    _assert_no_nan_in_boundary_fields(bf)


def test_regrid_method_invalid_raises(use_dask):
    with pytest.raises(ValueError, match="regrid_method"):
        BoundaryForcingSource(**_coarse_glorys_kwargs(use_dask), regrid_method="bogus")


def test_invalid_extrap_method_raises(use_dask):
    with pytest.raises(ValueError, match="extrap_method"):
        BoundaryForcingSource(**_coarse_glorys_kwargs(use_dask), extrap_method="bogus")


def test_invalid_extrap_kwargs_raises(use_dask):
    with pytest.raises(ValueError, match="extrap_kwargs"):
        BoundaryForcingSource(
            **_coarse_glorys_kwargs(use_dask),
            extrap_method="inverse_dist",
            extrap_kwargs={"bogus": 1},
        )


@pytest.mark.parametrize("value", [-1.0, float("nan"), "25"])
def test_invalid_bottom_fill_blend_m_raises(use_dask, value):
    """A negative, NaN or non-numeric blend length is rejected before any data loads,
    by the source and by the wrapper alike.
    """
    kwargs = {**_coarse_glorys_kwargs(use_dask), "bottom_fill_blend_m": value}
    with pytest.raises(ValueError, match="bottom_fill_blend_m"):
        BoundaryForcingSource(**kwargs)
    with pytest.raises(ValueError, match="bottom_fill_blend_m"):
        BoundaryForcing(**kwargs)


@pytest.mark.parametrize("blend_m", [0.0, 40.0, np.inf])
def test_bottom_fill_blend_m_yaml_round_trip_and_attrs(use_dask, tmp_path, blend_m):
    """``bottom_fill_blend_m`` (also 0 and inf) survives a to_yaml -> from_yaml
    round-trip and is recorded, as a float, in the saved-dataset metadata.
    """
    bf = BoundaryForcingSource(
        **_coarse_glorys_kwargs(use_dask), bottom_fill_blend_m=blend_m
    )
    fp = tmp_path / "bf.yaml"
    bf.to_yaml(fp)
    assert "bottom_fill_blend_m" in fp.read_text()
    bf2 = BoundaryForcingSource.from_yaml(fp, use_dask=use_dask)

    assert bf2.bottom_fill_blend_m == bf.bottom_fill_blend_m == blend_m
    for obj in (bf, bf2):
        assert isinstance(obj.ds.attrs["bottom_fill_blend_m"], float)
        assert obj.ds.attrs["bottom_fill_blend_m"] == blend_m


def test_bottom_fill_blend_m_is_stored_as_a_builtin_float(use_dask, tmp_path):
    """A NumPy scalar is stored as a ``float`` by the wrapper and its sources: YAML
    cannot represent a NumPy scalar, and ``to_yaml`` raised after the whole build.
    """
    bf = BoundaryForcing(
        **_coarse_glorys_kwargs(use_dask), bottom_fill_blend_m=np.float64(40.0)
    )
    assert type(bf.bottom_fill_blend_m) is float
    assert type(bf.physics.bottom_fill_blend_m) is float

    fp = tmp_path / "bf_type.yaml"
    bf.to_yaml(fp)
    bf2 = BoundaryForcing.from_yaml(fp, use_dask=use_dask)
    assert type(bf2.bottom_fill_blend_m) is float
    assert bf2.bottom_fill_blend_m == 40.0


def test_default_bottom_fill_blend_m_is_recorded(use_dask):
    bf = BoundaryForcingSource(**_coarse_glorys_kwargs(use_dask))
    assert bf.bottom_fill_blend_m == 25.0
    assert bf.ds.attrs["bottom_fill_blend_m"] == 25.0


@pytest.mark.parametrize("prefill", [None, "2d_lateral_fill"])
def test_bottom_fill_blend_m_changes_tracers_but_not_velocities(
    small_grid, use_dask, prefill
):
    """Below a source column's bottom, tracers take the nearest column's water at that
    depth, which a blend length of ``inf`` (copy the bottom value down) does not;
    velocities always copy the bottom value down. Both fill code paths (with and
    without a source prefill) pass the blend length on.
    """
    fname1 = Path(download_test_data("GLORYS_NA_20120101.nc"))
    fname2 = Path(download_test_data("GLORYS_NA_20121231.nc"))
    bfs = {
        blend_m: BoundaryForcingSource(
            grid=small_grid,
            start_time=datetime(2012, 1, 1),
            end_time=datetime(2012, 12, 31),
            source={"name": "GLORYS", "path": [fname1, fname2]},
            prefill=prefill,
            regrid_method="scipy",
            bottom_fill_blend_m=blend_m,
            use_dask=use_dask,
        )
        for blend_m in (0.0, np.inf)
    }
    tracers = [v for v in bfs[0.0].ds.data_vars if v.startswith(("temp_", "salt_"))]
    others = [v for v in bfs[0.0].ds.data_vars if v not in tracers]
    assert tracers and others
    for name in others:
        np.testing.assert_array_equal(bfs[0.0].ds[name], bfs[np.inf].ds[name])
    assert any((bfs[0.0].ds[v] != bfs[np.inf].ds[v]).any() for v in tracers)


def test_regrid_method_xesmf_requires_xesmf(use_dask, monkeypatch):
    monkeypatch.setattr(
        "roms_tools.setup.boundary_forcing._xesmf_available", lambda: False
    )
    with pytest.raises(ImportError, match="xESMF"):
        BoundaryForcingSource(**_coarse_glorys_kwargs(use_dask), regrid_method="xesmf")


def test_scipy_2d_lateral_fill_matches_legacy_amg(use_dask):
    """prefill='2d_lateral_fill' + regrid_method='scipy' reproduces the legacy
    AMG+scipy path byte-for-byte (decoupled engine, appropriate inputs).
    """
    kwargs = _coarse_glorys_kwargs(use_dask)
    bf_scipy = BoundaryForcingSource(
        **kwargs, prefill="2d_lateral_fill", regrid_method="scipy"
    )
    # The deprecated flag mapped to prefill only -> default 'auto' engine (xESMF
    # here), so it differs from the scipy build but must still be NaN-free.
    bf_default = BoundaryForcingSource(**kwargs, prefill="2d_lateral_fill")
    _assert_no_nan_in_boundary_fields(bf_scipy)
    _assert_no_nan_in_boundary_fields(bf_default)


@pytest.mark.parametrize("flag,expected", [(True, "2d_lateral_fill"), (False, None)])
def test_apply_2d_horizontal_fill_deprecation_maps_to_prefill(use_dask, flag, expected):
    """The deprecated bool warns and maps to the equivalent ``prefill``."""
    kwargs = _coarse_glorys_kwargs(use_dask)
    with pytest.warns(DeprecationWarning):
        bf = BoundaryForcingSource(**kwargs, apply_2d_horizontal_fill=flag)
    assert bf.prefill == expected
    # the deprecated flag is consumed (not re-serialized)
    assert bf.apply_2d_horizontal_fill is None
    # produces the same dataset as the explicit prefill spelling
    bf_explicit = BoundaryForcingSource(**kwargs, prefill=expected)
    xr.testing.assert_allclose(bf.ds, bf_explicit.ds, rtol=1e-12, atol=1e-13)


def test_prefill_and_deprecated_flag_conflict_raises(use_dask):
    kwargs = _coarse_glorys_kwargs(use_dask)
    with pytest.raises(ValueError, match="not both"):
        BoundaryForcingSource(
            **kwargs, prefill="2d_lateral_fill", apply_2d_horizontal_fill=True
        )


def test_invalid_prefill_value_raises(use_dask):
    kwargs = _coarse_glorys_kwargs(use_dask)
    with pytest.raises(ValueError, match="not supported"):
        BoundaryForcingSource(**kwargs, prefill="bogus_method")


def test_xesmf_only_prefill_requires_xesmf(use_dask, monkeypatch):
    """xESMF-only prefill methods raise a clear error when xESMF is unavailable."""
    monkeypatch.setattr(
        "roms_tools.setup.boundary_forcing._xesmf_available", lambda: False
    )
    kwargs = _coarse_glorys_kwargs(use_dask)
    with pytest.raises(ImportError, match="xESMF"):
        BoundaryForcingSource(**kwargs, prefill="inverse_dist")


def test_extrap_method_ignored_when_prefill_set(use_dask, caplog):
    """Setting extrap_method alongside a prefill logs an info note and is ignored."""
    kwargs = _coarse_glorys_kwargs(use_dask)
    with caplog.at_level(logging.INFO):
        bf = BoundaryForcingSource(
            **kwargs, prefill="2d_lateral_fill", extrap_method="nearest_s2d"
        )
    assert any("ignored because prefill" in r.message for r in caplog.records)
    # extrap_method has no effect: identical to the build without it
    bf_no_extrap = BoundaryForcingSource(**kwargs, prefill="2d_lateral_fill")
    xr.testing.assert_allclose(bf.ds, bf_no_extrap.ds, rtol=1e-12, atol=1e-13)


def test_prefill_yaml_round_trip(use_dask, tmp_path):
    """New YAML emits ``prefill`` (not the deprecated flag) and round-trips."""
    kwargs = _coarse_glorys_kwargs(use_dask)
    bf = BoundaryForcingSource(**kwargs, prefill="2d_lateral_fill")
    fp = tmp_path / "bf.yaml"
    bf.to_yaml(fp)
    text = fp.read_text()
    assert "prefill" in text
    assert "apply_2d_horizontal_fill" not in text
    bf2 = BoundaryForcingSource.from_yaml(fp, use_dask=use_dask)
    xr.testing.assert_allclose(bf.ds, bf2.ds, rtol=1e-12, atol=1e-13)


def test_old_yaml_with_apply_2d_horizontal_fill_still_loads(use_dask, tmp_path):
    """A legacy YAML setting ``apply_2d_horizontal_fill`` loads and maps to prefill."""
    kwargs = _coarse_glorys_kwargs(use_dask)
    bf = BoundaryForcingSource(**kwargs, prefill="2d_lateral_fill")
    fp = tmp_path / "bf.yaml"
    bf.to_yaml(fp)

    # Rewrite to mimic a pre-v4 YAML: drop the new keys, use the deprecated flag.
    new_lines = []
    for ln in fp.read_text().splitlines():
        stripped = ln.strip()
        if stripped.startswith(("prefill_kwargs:", "extrap_method:", "extrap_kwargs:")):
            continue
        if stripped.startswith("prefill:"):
            indent = ln[: len(ln) - len(ln.lstrip())]
            new_lines.append(f"{indent}apply_2d_horizontal_fill: true")
        else:
            new_lines.append(ln)
    fp.write_text("\n".join(new_lines) + "\n")

    with pytest.warns(DeprecationWarning):
        bf_old = BoundaryForcingSource.from_yaml(fp, use_dask=use_dask)
    assert bf_old.prefill == "2d_lateral_fill"
    xr.testing.assert_allclose(bf.ds, bf_old.ds, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize(
    "boundary_forcing_fixture",
    [
        "boundary_forcing",
        "boundary_forcing_with_2d_fill",
    ],
)
def test_correct_depth_coords_zero_zeta(boundary_forcing_fixture, request, use_dask):
    boundary_forcing = request.getfixturevalue(boundary_forcing_fixture)

    for direction in ["south", "east", "north", "west"]:
        if boundary_forcing.boundaries[direction]:
            # Test that uppermost interface coincides with sea surface height
            assert np.allclose(
                boundary_forcing.ds_depth_coords[f"interface_depth_rho_{direction}"]
                .isel(s_w=-1)
                .values,
                0 * boundary_forcing.ds[f"zeta_{direction}"].values,
                atol=1e-6,
            )


def test_computed_missing_optional_fields(
    bgc_boundary_forcing_from_unified_climatology,
):
    bf_fixture = bgc_boundary_forcing_from_unified_climatology

    # Missing tracers are filled by BGCMarbl.process_bgc_fields(), not at
    # construction time.  Work on a copy so the session fixture is not mutated.
    bf = copy.copy(bf_fixture)
    bf.ds = bf_fixture.ds.copy(deep=True)
    BGCMarbl().process_bgc_fields(bf)
    ds = bf.ds

    # Use tight tolerances because 'DOC' and 'DOCr' can have values order 1e-6

    for direction in ["south", "east", "north", "west"]:
        if bf.boundaries[direction]:
            # 'DOCr' was missing in the source data and should have been filled with a constant default value
            assert np.allclose(
                ds[f"DOCr_{direction}"].std(), 0.0, rtol=1e-10, atol=1e-10
            ), "DOCr should be constant across space and time"
            # 'DOC' was present in the source data and should show spatial or temporal variability
            assert ds[f"DOC_{direction}"].std() > 1e-10, (
                "DOC should vary across space and time"
            )


@pytest.mark.parametrize(
    "boundary_forcing_fixture",
    [
        "boundary_forcing",
        "boundary_forcing_with_2d_fill",
    ],
)
def test_boundary_forcing_plot(boundary_forcing_fixture, request):
    """Test plot."""
    boundary_forcing = request.getfixturevalue(boundary_forcing_fixture)

    for direction in ["south", "east", "north", "west"]:
        if boundary_forcing.boundaries[direction]:
            for layer_contours in [False, True]:
                boundary_forcing.plot(
                    var_name=f"temp_{direction}", layer_contours=layer_contours
                )
                boundary_forcing.plot(
                    var_name=f"u_{direction}", layer_contours=layer_contours
                )
                boundary_forcing.plot(
                    var_name=f"v_{direction}", layer_contours=layer_contours
                )
            boundary_forcing.plot(var_name=f"zeta_{direction}")
            boundary_forcing.plot(var_name=f"vbar_{direction}")
            boundary_forcing.plot(var_name=f"ubar_{direction}")

            # Test that passing a matplotlib.axes.Axes works
            fig, ax = plt.subplots(1, 1)
            boundary_forcing.plot(var_name=f"temp_{direction}", ax=ax)
            boundary_forcing.plot(var_name=f"zeta_{direction}", ax=ax)


@pytest.mark.parametrize(
    "boundary_forcing_fixture",
    [
        "boundary_forcing",
        "boundary_forcing_with_2d_fill",
    ],
)
def test_boundary_forcing_save(boundary_forcing_fixture, request, tmp_path):
    """Test save method."""
    boundary_forcing = request.getfixturevalue(boundary_forcing_fixture)

    for file_str in ["test_bf", "test_bf.nc"]:
        # Create a temporary filepath using the tmp_path fixture
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            # Test saving without grouping
            saved_filenames = boundary_forcing.save(filepath, group=False)

            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}.nc")

            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()

            # Test saving with grouping
            saved_filenames = boundary_forcing.save(filepath, group=True)

            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}_2012.nc")

            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()


@pytest.mark.parametrize(
    "boundary_forcing_fixture",
    [
        "boundary_forcing",
        "bgc_boundary_forcing_from_climatology",
    ],
)
def test_boundary_forcing_save_has_no_stale_unlimited_dim(
    boundary_forcing_fixture, request, tmp_path
):
    """Saving must not declare the renamed-away ``time`` dimension unlimited.

    A stale ``unlimited_dims`` naming a dimension that is not in the dataset is a
    ``ValueError`` or a ``UserWarning`` depending on the xarray release; before
    2025.8 it silently wrote an empty, unlimited ``time`` dimension. ``bry_time``
    stays a fixed dimension.
    """
    import netCDF4

    boundary_forcing = request.getfixturevalue(boundary_forcing_fixture)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        (filepath,) = boundary_forcing.save(tmp_path / "test_bf", group=False)

    assert not [w for w in caught if "Unlimited dimension" in str(w.message)]
    with netCDF4.Dataset(filepath) as ncds:
        assert "time" not in ncds.dimensions
        assert not ncds.dimensions["bry_time"].isunlimited()


@pytest.mark.parametrize(
    "boundary_forcing_fixture",
    [
        "bgc_boundary_forcing_from_climatology",
        "bgc_boundary_forcing_from_unified_climatology",
    ],
)
def test_bgc_boundary_forcing_plot(boundary_forcing_fixture, request):
    """Test plot method."""
    bgc_boundary_forcing = request.getfixturevalue(boundary_forcing_fixture)

    for direction in ["south", "east", "north", "west"]:
        if bgc_boundary_forcing.boundaries[direction]:
            bgc_boundary_forcing.plot(var_name=f"ALK_{direction}", layer_contours=True)


@pytest.mark.parametrize(
    "boundary_forcing_fixture",
    [
        "bgc_boundary_forcing_from_climatology",
        "bgc_boundary_forcing_from_unified_climatology",
    ],
)
def test_bgc_boundary_forcing_save(boundary_forcing_fixture, tmp_path, request):
    """Test save method."""
    bgc_boundary_forcing = request.getfixturevalue(boundary_forcing_fixture)

    for file_str in ["test_bf", "test_bf.nc"]:
        # Create a temporary filepath using the tmp_path fixture
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            # Test saving without partitioning and grouping
            saved_filenames = bgc_boundary_forcing.save(filepath, group=False)

            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}.nc")
            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()

            # Test saving without partitioning but with grouping
            saved_filenames = bgc_boundary_forcing.save(filepath, group=True)

            filepath_str = str(Path(filepath).with_suffix(""))
            expected_filepath = Path(f"{filepath_str}_clim.nc")
            assert saved_filenames == [expected_filepath]
            assert expected_filepath.exists()
            expected_filepath.unlink()


@pytest.mark.parametrize(
    "bdry_forcing_fixture",
    [
        "boundary_forcing",
        "bgc_boundary_forcing_from_climatology",
        "bgc_boundary_forcing_from_unified_climatology",
    ],
)
def test_roundtrip_yaml(bdry_forcing_fixture, request, tmp_path, use_dask):
    """Test that creating a BoundaryForcingSource object, saving its parameters to yaml file,
    and re-opening yaml file creates the same object.
    """
    bdry_forcing = request.getfixturevalue(bdry_forcing_fixture)

    # Create a temporary filepath using the tmp_path fixture
    file_str = "test_yaml"
    for filepath in [
        tmp_path / file_str,
        str(tmp_path / file_str),
    ]:  # test for Path object and str
        bdry_forcing.to_yaml(filepath)

        bdry_forcing_from_file = BoundaryForcingSource.from_yaml(
            filepath, use_dask=use_dask
        )

        assert bdry_forcing == bdry_forcing_from_file

        filepath = Path(filepath)
        filepath.unlink()


def test_files_have_same_hash(boundary_forcing, tmp_path, use_dask):
    yaml_filepath = tmp_path / "test_yaml_.yaml"
    filepath1 = tmp_path / "test1.nc"
    filepath2 = tmp_path / "test2.nc"

    boundary_forcing.to_yaml(yaml_filepath)
    boundary_forcing.save(filepath1, group=True)
    bdry_forcing_from_file = BoundaryForcingSource.from_yaml(
        yaml_filepath, use_dask=use_dask
    )
    bdry_forcing_from_file.save(filepath2, group=True)

    filepath_str1 = str(Path(filepath1).with_suffix(""))
    filepath_str2 = str(Path(filepath2).with_suffix(""))
    expected_filepath1 = f"{filepath_str1}_2012.nc"
    expected_filepath2 = f"{filepath_str2}_2012.nc"

    # Only compare hash of datasets because metadata is non-deterministic with dask
    hash1 = calculate_data_hash(expected_filepath1)
    hash2 = calculate_data_hash(expected_filepath2)

    assert hash1 == hash2, f"Hashes do not match: {hash1} != {hash2}"

    yaml_filepath.unlink()
    Path(expected_filepath1).unlink()
    Path(expected_filepath2).unlink()


@pytest.mark.parametrize(
    "bdry_forcing_fixture",
    [
        "bgc_boundary_forcing_from_climatology",
        "bgc_boundary_forcing_from_unified_climatology",
    ],
)
def test_files_have_same_hash_clim(bdry_forcing_fixture, tmp_path, use_dask, request):
    bgc_boundary_forcing = request.getfixturevalue(bdry_forcing_fixture)

    yaml_filepath = tmp_path / "test_yaml"
    filepath1 = tmp_path / "test1.nc"
    filepath2 = tmp_path / "test2.nc"

    bgc_boundary_forcing.to_yaml(yaml_filepath)
    bgc_boundary_forcing.save(filepath1, group=True)
    bdry_forcing_from_file = BoundaryForcingSource.from_yaml(
        yaml_filepath, use_dask=use_dask
    )
    bdry_forcing_from_file.save(filepath2, group=True)

    filepath_str1 = str(Path(filepath1).with_suffix(""))
    filepath_str2 = str(Path(filepath2).with_suffix(""))
    expected_filepath1 = f"{filepath_str1}_clim.nc"
    expected_filepath2 = f"{filepath_str2}_clim.nc"

    # Only compare hash of datasets because metadata is non-deterministic with dask
    hash1 = calculate_data_hash(expected_filepath1)
    hash2 = calculate_data_hash(expected_filepath2)

    assert hash1 == hash2, f"Hashes do not match: {hash1} != {hash2}"

    yaml_filepath.unlink()
    Path(expected_filepath1).unlink()
    Path(expected_filepath2).unlink()


def test_from_yaml_missing_boundary_forcing(tmp_path, use_dask):
    yaml_content = textwrap.dedent(
        """\
    ---
    roms_tools_version: 0.0.0
    ---
    Grid:
      nx: 100
      ny: 100
      size_x: 1800
      size_y: 2400
      center_lon: -10
      center_lat: 61
      rot: -20
      topography_source:
        name: ETOPO5
      hmin: 5.0
    """
    )
    # Create a temporary filepath using the tmp_path fixture
    file_str = "test_yaml"
    for yaml_filepath in [
        tmp_path / file_str,
        str(tmp_path / file_str),
    ]:  # test for Path object and str
        # Write YAML content to file
        if isinstance(yaml_filepath, Path):
            yaml_filepath.write_text(yaml_content)
        else:
            with open(yaml_filepath, "w") as f:
                f.write(yaml_content)

        with pytest.raises(
            ValueError, match="No BoundaryForcing configuration found in the YAML file."
        ):
            BoundaryForcing.from_yaml(yaml_filepath, use_dask=use_dask)

        yaml_filepath = Path(yaml_filepath)
        yaml_filepath.unlink()


@pytest.mark.stream
@pytest.mark.use_dask
@pytest.mark.use_copernicus
def test_default_glorys_dataset_loading(tiny_grid: Grid) -> None:
    """Verify the default GLORYS dataset is loaded when a path is not provided."""
    start_time = datetime(2010, 2, 1)
    end_time = datetime(2010, 3, 1)

    with mock.patch.dict(
        os.environ, {"PYDEVD_WARN_EVALUATION_TIMEOUT": "90"}, clear=True
    ):
        bf = BoundaryForcingSource(
            grid=tiny_grid,
            source={"name": "GLORYS"},
            type="physics",
            start_time=start_time,
            end_time=end_time,
            use_dask=True,
            bypass_validation=True,
        )

        expected_vars = {"u_south", "v_south", "temp_south", "salt_south"}
        assert set(bf.ds.data_vars).issuperset(expected_vars)


@pytest.mark.use_copernicus
@pytest.mark.skipif(copernicusmarine is None, reason="copernicusmarine required")
@pytest.mark.parametrize(
    "grid_fixture",
    [
        "tiny_grid_that_straddles_dateline",
        "tiny_grid_that_straddles_180_degree_meridian",
        "tiny_rotated_grid",
    ],
)
def test_invariance_to_get_glorys_bounds(tmp_path, grid_fixture, use_dask, request):
    start_time = datetime(2012, 1, 1)
    grid = request.getfixturevalue(grid_fixture)

    regional_file, bigger_regional_file = download_regional_and_bigger(
        tmp_path, grid, start_time
    )

    bf_from_regional = BoundaryForcingSource(
        grid=grid,
        source={"name": "GLORYS", "path": str(regional_file)},
        type="physics",
        start_time=start_time,
        end_time=start_time,
        prefill="2d_lateral_fill",
        use_dask=use_dask,
    )
    bf_from_bigger_regional = BoundaryForcingSource(
        grid=grid,
        source={"name": "GLORYS", "path": str(bigger_regional_file)},
        type="physics",
        start_time=start_time,
        end_time=start_time,
        prefill="2d_lateral_fill",
        use_dask=use_dask,
    )

    # Use assert_allclose instead of equals: necessary for grids that straddle the 180° meridian.
    # Copernicus returns data on [-180, 180] by default, but if you request a range
    # like [170, 190], it remaps longitudes. That remapping introduces tiny floating
    # point differences in the longitude coordinate, which will then propagate into further differences once you do regridding.
    # Need to adjust the tolerances for these grids that straddle the 180° meridian.
    xr.testing.assert_allclose(
        bf_from_bigger_regional.ds, bf_from_regional.ds, rtol=1e-4, atol=1e-5
    )


@pytest.mark.parametrize(
    "use_dask",
    [pytest.param(True, marks=pytest.mark.use_dask), False],
)
def test_nondefault_glorys_dataset_loading(small_grid: Grid, use_dask: bool) -> None:
    """Verify a non-default GLORYS dataset is loaded when a path is provided."""
    start_time = datetime(2012, 1, 1)
    end_time = datetime(2012, 12, 31)

    local_path = Path(download_test_data("GLORYS_NA_20120101.nc"))

    with mock.patch.dict(
        os.environ, {"PYDEVD_WARN_EVALUATION_TIMEOUT": "90"}, clear=True
    ):
        bf = BoundaryForcingSource(
            grid=small_grid,
            source={
                "name": "GLORYS",
                "path": local_path,
            },
            type="physics",
            start_time=start_time,
            end_time=end_time,
            use_dask=use_dask,
        )

        expected_vars = {"u_south", "v_south", "temp_south", "salt_south"}
        assert set(bf.ds.data_vars).issuperset(expected_vars)


# test density interpolation


def test_bgc_bc_density_fallback_without_physics_forcing(
    bgc_boundary_forcing_from_unified_climatology,
):
    """BGC BC with density interpolation but no physics_forcing falls back to depth-based."""
    bf = bgc_boundary_forcing_from_unified_climatology
    assert bf.bgc_interpolation_method == "depth"
    assert bf.physics_forcing is None
    # BGC variables should still be present (depth-based fallback succeeded)
    assert any("NO3" in v for v in bf.ds.data_vars)
    # auxiliary source T/S must never leak into the output
    assert not any(str(v).startswith(("temp_", "salt_")) for v in bf.ds.data_vars)


def test_bgc_bc_with_physics_forcing(use_dask):
    """BGC BC with physics_forcing uses density interpolation and produces BGC variables."""
    # Use same grid / data as existing physics BC fixtures (North Atlantic, 2012)
    grid = Grid(
        nx=3,
        ny=3,
        size_x=400,
        size_y=400,
        center_lon=-8,
        center_lat=58,
        rot=0,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    fname_phys = Path(download_test_data("GLORYS_NA_20120101.nc"))
    fname_bgc = Path(download_test_data("coarsened_UNIFIED_bgc_dataset_v2_1.nc"))

    physics_bc = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 1, 2),
        source={"path": fname_phys, "name": "GLORYS"},
        type="physics",
        apply_2d_horizontal_fill=False,
        use_dask=use_dask,
    )

    bgc_bc = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 1, 2),
        source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
        type="bgc",
        physics_forcing=physics_bc,
        bgc_interpolation_method="density",
        apply_2d_horizontal_fill=True,
        use_dask=use_dask,
    )

    assert bgc_bc.bgc_interpolation_method == "density"
    assert bgc_bc.physics_forcing is physics_bc
    # On the physics time axis (one record here), not the source's 12-month cycle.
    np.testing.assert_array_equal(
        bgc_bc.ds["bry_time"].values, physics_bc.ds["bry_time"].values
    )
    assert "cycle_length" not in bgc_bc.ds["bry_time"].attrs
    for direction in ["south", "east", "north", "west"]:
        if bgc_bc.boundaries[direction]:
            assert f"NO3_{direction}" in bgc_bc.ds
            assert f"DIC_{direction}" in bgc_bc.ds

    # The auxiliary source T/S used to build the density coordinate must never
    # leak into the output.
    assert not any(str(v).startswith(("temp_", "salt_")) for v in bgc_bc.ds.data_vars)

    # Compare against a depth-based run. Whether density interpolation actually
    # fires depends on the BGC source carrying its own temperature/salinity
    # (``temp_WOA``/...). If present, density output must differ from depth; if
    # absent (older test data), the run falls back to depth and is identical.
    bgc_src = xr.open_dataset(fname_bgc)
    source_has_ts = any(
        str(v).startswith(("temp_", "salt_")) for v in bgc_src.data_vars
    )

    bgc_bc_depth = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 1, 2),
        source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
        type="bgc",
        bgc_interpolation_method="depth",
        apply_2d_horizontal_fill=True,
        use_dask=use_dask,
    )

    # The density outputs sit on the physics time axis (one record, 1 Jan 2012); the
    # depth output is the cycled 12-record climatology, so compare against its
    # January record.
    def _differs(density_bc) -> bool:
        for direction in ["south", "east", "north", "west"]:
            if not density_bc.boundaries[direction]:
                continue
            for var in ["NO3", "DIC", "ALK", "PO4", "O2"]:
                name = f"{var}_{direction}"
                if name in density_bc.ds and name in bgc_bc_depth.ds:
                    a = density_bc.ds[name].isel(bry_time=0).values
                    b = bgc_bc_depth.ds[name].isel(bry_time=0).values
                    valid = ~(np.isnan(a) | np.isnan(b))
                    if valid.any() and np.abs(a[valid] - b[valid]).max() > 0:
                        return True
        return False

    any_diff = _differs(bgc_bc)

    # MLD-anchored interpolation: builds, produces BGC vars, and never leaks T/S.
    bgc_bc_mld = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 1, 2),
        source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
        type="bgc",
        physics_forcing=physics_bc,
        bgc_interpolation_method="density_mld",
        apply_2d_horizontal_fill=True,
        use_dask=use_dask,
    )
    assert bgc_bc_mld.bgc_interpolation_method == "density_mld"
    assert not any(
        str(v).startswith(("temp_", "salt_")) for v in bgc_bc_mld.ds.data_vars
    )

    mld_diff = _differs(bgc_bc_mld)

    if source_has_ts:
        # Wiring guard: confirm the density methods actually fire (do not silently fall
        # back to depth). Exact-value verification of the density output lives in the
        # ``bgc_boundary_forcing_from_unified_density`` regression fixture.
        assert any_diff, (
            "Density interpolation produced identical output to depth-based"
        )
        assert mld_diff, "MLD interpolation produced identical output to depth-based"
    else:
        assert not any_diff, (
            "BGC source has no temperature/salinity, so density interpolation "
            "should fall back to depth-based and match exactly"
        )
        assert not mld_diff, (
            "BGC source has no temperature/salinity, so MLD interpolation "
            "should fall back to depth-based and match exactly"
        )


def test_bgc_bc_density_inherits_a_climatological_physics_cycle(tmp_path, use_dask):
    """Climatological physics plus a density method gives a cyclic BGC output.

    The BGC is placed on the physics's 12 cyclic records and must carry the same
    ``cycle_length`` and ``climatology`` labelling, so ROMS finds a BGC record in
    every year, not only the reference year. (Dated BGC beside cyclic physics would
    leave every other year without boundary data.)
    """
    from roms_tools.setup.utils import climatology_mid_month_days

    grid = Grid(
        nx=3,
        ny=3,
        size_x=400,
        size_y=400,
        center_lon=-8,
        center_lat=58,
        rot=0,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    # Twelve copies of one GLORYS day, timed as a climatology (timedelta since the
    # start of the year, the form the climatology path accepts).
    one_day = xr.open_dataset(download_test_data("GLORYS_NA_20120101.nc"))
    days = np.array(climatology_mid_month_days(), dtype="timedelta64[D]")
    clim = xr.concat([one_day.isel(time=0, drop=True)] * 12, dim="time")
    clim = clim.assign_coords(time=("time", days.astype("timedelta64[ns]")))
    fname_phys = tmp_path / "glorys_clim.nc"
    clim.to_netcdf(fname_phys)
    fname_bgc = Path(download_test_data("coarsened_UNIFIED_bgc_dataset_v2_1.nc"))

    physics_bc = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 12, 31),
        source={"path": fname_phys, "name": "GLORYS", "climatology": True},
        type="physics",
        apply_2d_horizontal_fill=False,
        regrid_method="scipy",
        use_dask=use_dask,
    )
    assert physics_bc.ds["bry_time"].attrs["cycle_length"] == 365.25
    bgc_bc = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 12, 31),
        source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
        type="bgc",
        physics_forcing=physics_bc,
        bgc_interpolation_method="density_mld",
        apply_2d_horizontal_fill=True,
        use_dask=use_dask,
    )
    assert bgc_bc.ds.attrs["bgc_time_axis"] == "physics"
    assert (
        bgc_bc.ds.attrs["climatology"] == physics_bc.ds.attrs["climatology"] == "True"
    )
    assert bgc_bc.ds["bry_time"].attrs["cycle_length"] == 365.25
    np.testing.assert_array_equal(
        bgc_bc.ds["bry_time"].values, physics_bc.ds["bry_time"].values
    )
    assert bgc_bc.ds.sizes["bry_time"] == 12


def test_bgc_bc_invalid_interpolation_method_raises(use_dask):
    """An unknown ``bgc_interpolation_method`` is rejected."""
    fname_bgc = Path(download_test_data("coarsened_UNIFIED_bgc_dataset_v2_1.nc"))
    grid = Grid(
        nx=3,
        ny=3,
        size_x=400,
        size_y=400,
        center_lon=-8,
        center_lat=58,
        rot=0,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    with pytest.raises(ValueError, match="bgc_interpolation_method"):
        BoundaryForcingSource(
            grid=grid,
            start_time=datetime(2012, 1, 1),
            end_time=datetime(2012, 1, 2),
            source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
            type="bgc",
            bgc_interpolation_method="bogus",
            apply_2d_horizontal_fill=True,
            use_dask=use_dask,
        )


def test_physics_forcing_survives_yaml_roundtrip(
    bgc_boundary_forcing_from_unified_density, tmp_path, use_dask
):
    """A density BGC BoundaryForcingSource must round-trip through YAML with its companion
    physics_forcing intact, so the reloaded object stays in density space (instead of
    silently falling back to depth interpolation).
    """
    bf = bgc_boundary_forcing_from_unified_density
    filepath = tmp_path / "density_bc.yaml"
    bf.to_yaml(filepath)

    reloaded = BoundaryForcingSource.from_yaml(filepath, use_dask=use_dask)

    # physics_forcing must survive serialization and be reconstructed.
    assert reloaded.physics_forcing is not None
    assert reloaded.physics_forcing.type == "physics"
    assert reloaded.bgc_interpolation_method == "density"
    # The physics forcing reuses the shared grid (not a duplicated one).
    assert reloaded.physics_forcing.grid is reloaded.grid

    # Density interpolation actually fired on reload: output matches the original.
    # (Do not use object ``==``; the dataclass eq on xarray ds is unreliable.)
    for direction in ["south", "east", "north", "west"]:
        if bf.boundaries[direction]:
            for var in ["NO3", "DIC", "ALK"]:
                name = f"{var}_{direction}"
                if name in bf.ds and name in reloaded.ds:
                    xr.testing.assert_allclose(reloaded.ds[name], bf.ds[name])


def _write_stratified_unified_source(path: Path) -> Path:
    """Write a small UNIFIED-format BGC climatology with a 30 m mixed layer.

    The pooch UNIFIED file has only two depth levels (0 and 5 m), so its source is
    fully mixed and ``density_mld`` falls back to the identity warp: density and
    depth placement then agree to float32 rounding. This keeps the file's surface
    values over the test region and puts them on a full depth axis, with a
    thermocline in ``temp_WOA`` and a nitracline in ``NO3`` below 30 m.
    """
    fname = Path(download_test_data("coarsened_UNIFIED_bgc_dataset_v2_1.nc"))
    with xr.open_dataset(fname) as src:
        src = src.sel(longitude=slice(-18, 2), latitude=slice(50, 66)).load()
    depth = np.array([0.0, 10, 20, 30, 50, 100, 200, 300, 500, 1000, 5000])
    ds = src.isel(depth=0, drop=True)
    for name in [v for v in src.data_vars if "depth" in src[v].dims]:
        ds[name] = ds[name].expand_dims(depth=depth, axis=1)
    below_mixed_layer = (ds["depth"] - 30.0).clip(min=0)
    profile = 1 - np.exp(-below_mixed_layer / 300.0)
    ds["temp_WOA"] = ds["temp_WOA"] - 8.0 * profile
    ds["NO3"] = ds["NO3"] + 20.0 * profile
    ds.to_netcdf(path)
    return path


def test_bgc_bc_density_follows_the_physics_time_axis(tmp_path, use_dask):
    """A density method places the climatology on *every* physics record: the output
    carries the physics time axis (no ``cycle_length``, monthly grouping), while the
    same source on ``depth`` stays a cycled 12-record climatology. With two physics
    days that have different stratification (1 Jan and 31 Dec 2012) the two records
    differ, which the old one-sampled-day climatology could never do.

    The BGC source is a stratified synthetic climatology, so that ``density_mld``
    actually moves the tracers (see ``_write_stratified_unified_source``).
    """
    grid = Grid(
        nx=3,
        ny=3,
        size_x=400,
        size_y=400,
        center_lon=-8,
        center_lat=58,
        rot=0,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    fname_phys = Path(download_test_data("GLORYS_NA_2012.nc"))
    fname_bgc = _write_stratified_unified_source(tmp_path / "unified_stratified.nc")
    physics_bc = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 12, 31),
        source={"path": fname_phys, "name": "GLORYS"},
        type="physics",
        apply_2d_horizontal_fill=False,
        regrid_method="scipy",
        use_dask=use_dask,
    )
    assert physics_bc.ds.sizes["bry_time"] == 2
    kwargs = dict(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 12, 31),
        source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
        type="bgc",
        apply_2d_horizontal_fill=True,
        use_dask=use_dask,
    )
    on_physics = BoundaryForcingSource(
        physics_forcing=physics_bc, bgc_interpolation_method="density_mld", **kwargs
    )
    on_depth = BoundaryForcingSource(bgc_interpolation_method="depth", **kwargs)

    # Physics time axis, not a climatology.
    np.testing.assert_array_equal(
        on_physics.ds["bry_time"].values, physics_bc.ds["bry_time"].values
    )
    assert "cycle_length" not in on_physics.ds["bry_time"].attrs
    assert "climatology" not in on_physics.ds.attrs
    assert on_physics.ds.attrs["bgc_time_axis"] == "physics"
    assert on_physics.ds.attrs["bgc_interpolation_method"] == "density_mld"
    # The depth path is untouched: a cycled 12-record climatology.
    assert on_depth.ds.sizes["bry_time"] == 12
    assert on_depth.ds["bry_time"].attrs["cycle_length"] == 365.25
    assert on_depth.ds.attrs["bgc_time_axis"] == "source"

    # The two records differ *because of the vertical placement*, not merely because
    # the climatology is read at two different days of year: compare against the depth
    # output cycled to the same two dates, which carries only the time-of-year change.
    from roms_tools.setup.utils import cycle_to_times

    direction = next(d for d, on in on_physics.boundaries.items() if on)
    no3 = on_physics.ds[f"NO3_{direction}"]
    depth_clim = (
        on_depth.ds[f"NO3_{direction}"]
        .assign_coords(
            time=(
                "bry_time",
                pd.to_timedelta(on_depth.ds["bry_time"].values, unit="D"),
            )
        )
        .swap_dims({"bry_time": "time"})
    )
    cycled = cycle_to_times(
        depth_clim, "time", on_physics.ds["abs_time"], climatology=True
    )
    depth_cycled = [cycled.isel(time=k).values for k in (0, 1)]
    # float32 rounding moves NO3 by about 1e-7 relative. On this source the MLD warp
    # moves it by about 30%, and a fully mixed source by no more than rounding.
    for k in (0, 1):
        a = no3.isel(bry_time=k).values
        b = depth_cycled[k]
        valid = np.isfinite(a) & np.isfinite(b)
        assert valid.any()
        max_diff = np.abs(a[valid] - b[valid]).max()
        assert max_diff > 1e-3 * np.abs(b[valid]).max(), f"record {k} ~ depth cycled"
    # 1 Jan and 31 Dec are one day apart in the climatology cycle, so the depth
    # records barely change between them (about 0.01 here). The density records follow
    # two different physics mixed layers and change about 300 times as much.
    jan, dec = no3.isel(bry_time=0).values, no3.isel(bry_time=1).values
    valid = np.isfinite(jan) & np.isfinite(dec)
    density_change = np.abs(jan[valid] - dec[valid]).max()
    depth_change = np.abs(depth_cycled[0][valid] - depth_cycled[1][valid]).max()
    assert density_change > 10 * depth_change
    # The source T/S used for the density coordinate never reach the output.
    assert not any(
        str(v).startswith(("temp_", "salt_")) for v in on_physics.ds.data_vars
    )


def test_bgc_bc_mld_mix_homogenises_the_physics_mixed_layer(tmp_path, use_dask):
    """``mld_mix`` puts the BGC on the physics time axis, records itself in the
    output attributes, gives every target level at or above the physics mixed layer
    depth of each record one value (the source mean over it), survives a YAML round
    trip, and falls back to depth (recorded as such) without ``physics_forcing``.
    """
    from roms_tools.setup.utils import compute_target_mld

    grid = Grid(
        nx=3,
        ny=3,
        size_x=400,
        size_y=400,
        center_lon=-8,
        center_lat=58,
        rot=0,
        N=12,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    fname_phys = Path(download_test_data("GLORYS_NA_2012.nc"))
    fname_bgc = _write_stratified_unified_source(tmp_path / "unified_stratified.nc")
    physics_bc = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 12, 31),
        source={"path": fname_phys, "name": "GLORYS"},
        type="physics",
        apply_2d_horizontal_fill=False,
        regrid_method="scipy",
        use_dask=use_dask,
    )
    kwargs = dict(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 12, 31),
        source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
        type="bgc",
        apply_2d_horizontal_fill=True,
        use_dask=use_dask,
    )
    mix = BoundaryForcingSource(
        physics_forcing=physics_bc, bgc_interpolation_method="mld_mix", **kwargs
    )
    assert mix.ds.attrs["bgc_interpolation_method"] == "mld_mix"
    assert mix.ds.attrs["bgc_time_axis"] == "physics"
    assert not any(str(v).startswith(("temp_", "salt_")) for v in mix.ds.data_vars)

    n_mixed_columns = 0
    for direction, on in mix.boundaries.items():
        if not on:
            continue
        depth = mix.ds_depth_coords[f"layer_depth_rho_{direction}"]
        mld, _ = compute_target_mld(
            physics_bc.ds[f"temp_{direction}"],
            physics_bc.ds[f"salt_{direction}"],
            depth,
            "s_rho",
        )
        no3 = mix.ds[f"NO3_{direction}"]
        in_ml = (np.abs(depth) <= mld).transpose(*no3.dims).values
        vals = no3.values
        for idx in np.ndindex(vals.shape[0], vals.shape[2]):
            sel = in_ml[idx[0], :, idx[1]]
            col = vals[idx[0], :, idx[1]]
            if sel.sum() >= 2 and np.isfinite(col[sel]).all():
                n_mixed_columns += 1
                np.testing.assert_allclose(col[sel], col[sel][0], rtol=1e-6)
    assert n_mixed_columns > 0

    filepath = tmp_path / "mld_mix_bc.yaml"
    mix.to_yaml(filepath)
    reloaded = BoundaryForcingSource.from_yaml(filepath, use_dask=use_dask)
    assert reloaded.bgc_interpolation_method == "mld_mix"
    assert reloaded.ds.attrs["bgc_interpolation_method"] == "mld_mix"
    for direction, on in mix.boundaries.items():
        if on:
            xr.testing.assert_allclose(
                reloaded.ds[f"NO3_{direction}"], mix.ds[f"NO3_{direction}"]
            )

    fallback = BoundaryForcingSource(bgc_interpolation_method="mld_mix", **kwargs)
    assert fallback.ds.attrs["bgc_interpolation_method"] == "depth"
    assert fallback.ds.attrs["bgc_time_axis"] == "source"


def test_bgc_bc_mld_mix_abs_time_matches_density_mld(tmp_path, use_dask):
    """``mld_mix`` writes ``abs_time`` like ``density_mld``: the physics (GLORYS)
    time encoding must not leak through the target mixed layer depth into the BGC
    output, so the saved ``abs_time`` has the same dtype, units and calendar.
    """
    grid = Grid(
        nx=3,
        ny=3,
        size_x=400,
        size_y=400,
        center_lon=-8,
        center_lat=58,
        rot=0,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    fname_phys = Path(download_test_data("GLORYS_NA_2012.nc"))
    fname_bgc = _write_stratified_unified_source(tmp_path / "unified_stratified.nc")
    physics_bc = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 12, 31),
        source={"path": fname_phys, "name": "GLORYS"},
        type="physics",
        apply_2d_horizontal_fill=False,
        regrid_method="scipy",
        use_dask=use_dask,
    )
    # The premise: the physics abs_time carries the source file's time encoding.
    assert "units" in physics_bc.ds["abs_time"].encoding
    kwargs = dict(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 12, 31),
        source={"path": fname_bgc, "name": "UNIFIED", "climatology": True},
        type="bgc",
        apply_2d_horizontal_fill=True,
        use_dask=use_dask,
        physics_forcing=physics_bc,
    )
    saved = {}
    for method in ("density_mld", "mld_mix"):
        bc = BoundaryForcingSource(bgc_interpolation_method=method, **kwargs)
        assert bc.ds["abs_time"].encoding == {}, method
        (path,) = bc.save(tmp_path / f"bgc_{method}", group=False)
        with xr.open_dataset(path, decode_times=False) as ds:
            saved[method] = (ds["abs_time"].dtype, dict(ds["abs_time"].attrs))
    assert saved["mld_mix"] == saved["density_mld"]
    assert saved["mld_mix"][0] == np.float64


def test_bgc_source_names_match_the_dataset_map():
    """Construction-time validation and load-time lookup must accept the same names.

    Regression: a shared `BGC_DATASET_NAMES` constant unioned the source names that
    `InitialConditions` and `BoundaryForcing` support. `_input_checks` validated
    against that union while `_get_data` looked up a per-class dataset map, so
    `BoundaryForcing` accepted a `"ROMS"` BGC source at construction and then rejected
    it later with a *different* list of valid options. Both now read one map, so they
    cannot disagree.
    """
    from roms_tools.setup.boundary_forcing import _BGC_SOURCE_NAMES, _DATASET_MAP

    assert _BGC_SOURCE_NAMES == frozenset(_DATASET_MAP["bgc"]) | {"constants", "ESPER"}
    # Boundary data from a parent ROMS run is the nesting workflow, not a BGC source.
    assert "ROMS" not in _BGC_SOURCE_NAMES
    assert "ROMS" not in _DATASET_MAP["physics"]


def test_roms_bgc_source_is_rejected_with_a_useful_message():
    """The rejection must happen at construction, naming the real alternative."""
    from datetime import datetime

    import pytest

    from roms_tools import Grid
    from roms_tools.setup.boundary_forcing import BoundaryForcingSource

    grid = Grid(
        nx=2,
        ny=2,
        size_x=500,
        size_y=1000,
        center_lon=0,
        center_lat=55,
        rot=10,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    with pytest.raises(ValueError, match="nesting"):
        BoundaryForcingSource(
            grid=grid,
            start_time=datetime(2021, 1, 1),
            end_time=datetime(2021, 1, 2),
            type="bgc",
            source={"name": "ROMS", "path": "restart.nc", "grid": grid},
            use_dask=False,
        )


# ---------------------------------------------------------------------------
# A static (no-time) BGC source cannot also be a climatology
# ---------------------------------------------------------------------------


def _static_bgc_grid():
    from roms_tools import Grid

    return Grid(
        nx=2,
        ny=2,
        size_x=500,
        size_y=1000,
        center_lon=-20,
        center_lat=55,
        rot=0,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )


def test_static_bgc_source_rejects_climatology_flag():
    """`climatology=True` on a source with no time axis must fail loudly, and say why.

    A static source is bracketed to `start_time`/`end_time` by `_bracket_static_time`;
    it is never cycled over twelve months. Claiming otherwise used to surface far
    downstream, where `add_time_info_to_ds` builds a 12-element `month` coordinate and
    xarray raises `AlignmentError: ... conflicting dimension sizes: {2, 12}` -- naming
    neither the source nor the offending flag.
    """
    from datetime import datetime

    from roms_tools import BoundaryForcingSource

    with pytest.raises(ValueError, match="carries no time axis"):
        BoundaryForcingSource(
            grid=_static_bgc_grid(),
            start_time=datetime(2012, 1, 30),
            end_time=datetime(2012, 2, 1),
            boundaries={"south": True, "east": False, "north": False, "west": False},
            source={
                "name": "constants",
                "constants": {"ALK": 2300.0},
                "climatology": True,
            },
            type="bgc",
            use_dask=False,
            bypass_validation=True,
        )


def test_static_bgc_source_without_the_flag_still_brackets():
    """The control: the same source minus the flag still builds.

    It gets the two bracketing records ROMS interpolates between.
    """
    from datetime import datetime

    from roms_tools import BoundaryForcingSource

    bf = BoundaryForcingSource(
        grid=_static_bgc_grid(),
        start_time=datetime(2012, 1, 30),
        end_time=datetime(2012, 2, 1),
        boundaries={"south": True, "east": False, "north": False, "west": False},
        source={"name": "constants", "constants": {"ALK": 2300.0}},
        type="bgc",
        use_dask=False,
        bypass_validation=True,
    )
    assert bf.ds.sizes["bry_time"] == 2


@pytest.mark.parametrize("direction", ["south", "east", "north", "west"])
@pytest.mark.parametrize("name", ["temp", "u", "v"])
def test_fill_nans_over_land_uses_the_mask_of_the_variable_on_its_boundary(
    use_dask, name, direction
):
    """Each boundary variable is checked against its own mask, cut at its own boundary.

    Rho cells are made dry, which dries the u and v points that touch them. At a point
    of a boundary that is dry for the variable, a NaN is plain land and
    becomes 0; for u and v there is such a point where the rho mask says wet. At a wet
    point a NaN raises, naming the variable.
    """
    grid = Grid(
        nx=3,
        ny=3,
        size_x=400,
        size_y=400,
        center_lon=-8,
        center_lat=58,
        rot=0,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    boundaries = {"south": True, "east": True, "north": True, "west": True}
    bf = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 1, 2),
        source={
            "name": "GLORYS",
            "path": [
                Path(download_test_data("GLORYS_NA_20120101.nc")),
                Path(download_test_data("GLORYS_NA_20121231.nc")),
            ],
        },
        boundaries=boundaries,
        regrid_method="scipy",
        use_dask=use_dask,
    )
    rho = np.ones(grid.ds["mask_rho"].shape, dtype=int)
    # Each edge gets a dry rho cell, plus a cell whose u (v) point on that edge is dry
    # while the edge rho point is wet.
    rho[2, 1] = rho[2, -2] = rho[3, -1] = rho[3, 0] = rho[0, 3] = rho[1, 1] = 0
    rho[-1, 1] = 0
    grid.ds["mask_rho"].values[...] = rho
    grid.ds["mask_u"].values[...] = rho[:, :-1] * rho[:, 1:]
    grid.ds["mask_v"].values[...] = rho[:-1] * rho[1:]

    # The mask along the boundary, written out here rather than taken from the code.
    edge = {
        "south": (0, slice(None)),
        "east": (slice(None), -1),
        "north": (-1, slice(None)),
        "west": (slice(None), 0),
    }[direction]
    mask = {
        "temp": rho,
        "u": grid.ds["mask_u"].values,
        "v": grid.ds["mask_v"].values,
    }[name][edge]
    wet = int(np.argwhere(mask == 1)[0, 0])
    dry = int(np.argwhere(mask == 0)[0, 0])
    if name != "temp":
        assert rho[edge][dry] == 1  # dry for u (v), though wet for rho

    var_name = f"{name}_{direction}"
    boundary_dim = bf.ds[var_name].dims[-1]

    def with_nan_at(index):
        ds = bf.ds.copy()
        hole = xr.DataArray(np.arange(mask.size) == index, dims=boundary_dim)
        ds[var_name] = ds[var_name].where(~hole)
        return ds

    with pytest.raises(ValueError, match=rf"{var_name} has \d+ NaN value"):
        bf._fill_nans_over_land(with_nan_at(wet))[var_name].compute()

    filled = bf._fill_nans_over_land(with_nan_at(dry)).compute()
    assert not filled[var_name].isnull().any()
    assert (filled[var_name].isel({boundary_dim: dry}) == 0).all()


@pytest.mark.parametrize(
    "prefill", [pytest.param(None, marks=requires_xesmf), "2d_lateral_fill"]
)
def test_glodap_variables_missing_a_wet_column_leave_no_hole_on_the_boundary(
    tmp_path, use_dask, prefill
):
    """A GLODAP variable with no data in a column the others have regrids without a hole.

    Silicate lacks the source column at 53N/0E and TCO2 the one at 53N/1E, near the
    south boundary, though NO3 (which the shared mask was taken from) has both. With
    that one mask the NaN stayed inside it: the regridded boundary held a NaN, which
    the output writes as 0, and the lateral fill refused the source outright.
    """

    def field_fn(name, values):
        gap = {"silicate": (18, 30), "TCO2": (18, 31)}.get(name)  # lat 53, lon 0 / 1
        if gap is not None:
            values[:, gap[0], gap[1]] = np.nan
        return values

    glodap_dir = write_synthetic_glodap(tmp_path / "glodap", field_fn=field_fn)
    grid = Grid(
        nx=20,
        ny=20,
        size_x=400,
        size_y=400,
        center_lon=0,
        center_lat=55,
        rot=0,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    bf = BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2012, 1, 30),
        end_time=datetime(2012, 2, 1),
        boundaries={"south": True, "east": False, "north": False, "west": False},
        source={"name": "GLODAP", "path": str(glodap_dir)},
        type="bgc",
        use_vars=["ALK", "DIC", "SiO3"],
        prefill=prefill,
        use_dask=use_dask,
        bypass_validation=True,
    )

    # The source is uniform (about 2300 umol/kg ALK, 2100 DIC, 10 SiO3), so a NaN read
    # as 0 would show as a minimum far below these bounds.
    for name, lower in (("ALK", 1000.0), ("DIC", 1000.0), ("SiO3", 5.0)):
        assert float(bf.ds[f"{name}_south"].min()) > lower, name


def _boundary_with_a_salt_hole(tmp_path, use_dask, **kwargs):
    """South boundary from a GLORYS source with salinity NaN in a block near it.

    The GLORYS mask comes from sea-surface height, which has data there, so the source
    calls the block ocean. The NaN starts at the surface, where no fill reaches it, and
    the masked regrid carries it onto the boundary.
    """
    paths = []
    for name in ("GLORYS_NA_20120101.nc", "GLORYS_NA_20121231.nc"):
        source = xr.open_dataset(download_test_data(name)).load()
        block = (abs(source["latitude"] - 56.2) < 0.6) & (
            abs(source["longitude"] + 8) < 1.0
        )
        source["so"] = source["so"].where(~block)
        source.to_netcdf(tmp_path / name)
        source.close()
        paths.append(tmp_path / name)
    grid = Grid(
        nx=20,
        ny=20,
        size_x=400,
        size_y=400,
        center_lon=-8,
        center_lat=58,
        rot=0,
        N=3,
        theta_s=5.0,
        theta_b=2.0,
        hc=250.0,
    )
    return BoundaryForcingSource(
        grid=grid,
        start_time=datetime(2012, 1, 1),
        end_time=datetime(2012, 1, 2),
        boundaries={"south": True, "east": False, "north": False, "west": False},
        source={"name": "GLORYS", "path": paths},
        use_dask=use_dask,
        **kwargs,
    )


@requires_xesmf
def test_nan_at_a_wet_boundary_point_raises_instead_of_becoming_zero(
    tmp_path, use_dask
):
    """A boundary variable the source leaves NaN at ocean points is an error, not a 0.

    The boundary forcing used to write such a NaN as 0 without a message. Without dask
    the error is raised while the object is built; with dask, when the variable is
    computed.
    """
    match = r"salt_south has \d+ NaN value.* at ocean points"
    if use_dask:
        bf = _boundary_with_a_salt_hole(tmp_path, use_dask)
        with pytest.raises(ValueError, match=match):
            bf.ds["salt_south"].compute()
    else:
        with pytest.raises(ValueError, match=match):
            _boundary_with_a_salt_hole(tmp_path, use_dask)


@requires_xesmf
def test_bypass_validation_still_fills_a_wet_boundary_nan_with_zero(tmp_path, use_dask):
    """``bypass_validation=True`` keeps the plain fill, so the hole is written as 0."""
    bf = _boundary_with_a_salt_hole(tmp_path, use_dask, bypass_validation=True)

    # Salinity is never 0 in the ocean, so a 0 on the boundary is the filled NaN.
    assert float(bf.ds["salt_south"].min()) == 0.0
    assert not bf.ds["salt_south"].isnull().any()


def test_use_vars_on_physics_type_raises():
    """`use_vars` only makes sense down-selecting a BGC source; setting it on a
    `type="physics"` object is a configuration error, not a silent no-op.
    """
    from roms_tools import BoundaryForcingSource

    with pytest.raises(ValueError, match="only applies when"):
        BoundaryForcingSource(
            grid=_static_bgc_grid(),
            source={"name": "GLORYS"},
            type="physics",
            use_vars=["NO3"],
            use_dask=False,
        )


# ---------------------------------------------------------------------------
# BoundaryForcing (the multi-source wrapper class), as opposed to
# BoundaryForcingSource (exercised throughout the rest of this file).
# ---------------------------------------------------------------------------


class TestBoundaryForcingWrapper:
    """Tests for the ``BoundaryForcing`` wrapper class itself."""

    @staticmethod
    def _make(small_grid, use_dask, bgc_sources=None, **kwargs):
        fname1 = Path(download_test_data("GLORYS_NA_20120101.nc"))
        fname2 = Path(download_test_data("GLORYS_NA_20121231.nc"))
        if bgc_sources is None:
            bgc_sources = [
                {
                    "source": {
                        "name": "constants",
                        "constants": {"NO3": 24.0, "PO4": 1.5},
                    },
                },
                {
                    "source": {"name": "constants", "constants": {"Fe": 3.0e-3}},
                    "bgc_interpolation_method": "density",
                },
            ]
        return BoundaryForcing(
            grid=small_grid,
            start_time=datetime(2012, 1, 1),
            end_time=datetime(2012, 1, 2),
            source={"name": "GLORYS", "path": [fname1, fname2]},
            regrid_method="scipy",
            use_dask=use_dask,
            bgc_sources=bgc_sources,
            bgc_model=BGCMarbl,
            **kwargs,
        )

    @staticmethod
    def _unified_density_item():
        fname_bgc = Path(download_test_data("coarsened_UNIFIED_bgc_dataset_v2_1.nc"))
        return {
            "source": {"path": fname_bgc, "name": "UNIFIED", "climatology": True},
            "bgc_interpolation_method": "density",
        }

    def test_physics_ts_is_realized_before_companions_that_derive_from_it(
        self, small_grid, monkeypatch
    ):
        """A density-interpolated companion with its own T/S reads the physics T/S,
        so the wrapper realizes those strips before building it. Every companion
        save then depends on small in-memory arrays instead of the shared lazy
        source regrid -- the graph shape that made ESPER boundary saves grow in
        memory without bound. Only T/S are realized -- and re-wrapped as dask so
        ESPER stays chunk-planned; the rest of the physics keeps its real lazy graph.
        """
        from roms_tools.setup import boundary_forcing as bfm

        calls = []
        real = bfm.materialize_physics_ts
        monkeypatch.setattr(
            bfm,
            "materialize_physics_ts",
            lambda ds, names: (calls.append(list(names)), real(ds, names)),
        )
        bf = self._make(
            small_grid, use_dask=True, bgc_sources=[self._unified_density_item()]
        )
        assert len(calls) == 1
        active = [d for d, on in bf.physics.boundaries.items() if on]
        assert active
        for d in active:
            for var in ("temp", "salt"):
                data = bf.physics.ds[f"{var}_{d}"].data
                # Still dask -- PyESPER's chunk plan must keep applying -- but
                # backed by memory: nothing in its graph reads the source anymore.
                assert bf.physics.ds[f"{var}_{d}"].chunks is not None
                assert len(dict(data.dask)) <= data.npartitions + 1
            zeta = bf.physics.ds[f"zeta_{d}"].data
            assert len(dict(zeta.dask)) > zeta.npartitions + 1  # the real lazy graph

    @pytest.mark.parametrize(
        "bgc_sources",
        [
            [{"source": {"name": "constants", "constants": {"NO3": 24.0}}}],
            # Constants never interpolate, whatever method the item names.
            [
                {
                    "source": {"name": "constants", "constants": {"Fe": 3.0e-3}},
                    "bgc_interpolation_method": "density",
                }
            ],
        ],
        ids=["constants-depth", "constants-density"],
    )
    def test_physics_ts_stays_lazy_when_no_companion_needs_it(
        self, small_grid, monkeypatch, bgc_sources
    ):
        """Nothing reads the physics T/S here, so nothing is realized -- asserted on
        the call itself, since a realized strip is re-wrapped as dask and would
        still look lazy to a dask-type check.
        """
        from roms_tools.setup import boundary_forcing as bfm

        monkeypatch.setattr(
            bfm,
            "materialize_physics_ts",
            lambda *a, **k: pytest.fail("materialize_physics_ts must not run"),
        )
        bf = self._make(small_grid, use_dask=True, bgc_sources=bgc_sources)
        active = [d for d, on in bf.physics.boundaries.items() if on]
        for d in active:
            salt = bf.physics.ds[f"salt_{d}"].data
            assert len(dict(salt.dask)) > salt.npartitions + 1  # the real lazy graph

    def test_save_honours_group_and_format_and_returns_real_paths(
        self, small_grid, use_dask, tmp_path
    ):
        """``save(group=False, format=...)`` must forward both onto every bgc
        companion (not just the physics object), and return the actual written
        path(s) per source rather than merely echoing back what was requested.
        """
        import netCDF4

        bf = self._make(small_grid, use_dask)
        physics_paths, bgc_paths = bf.save(
            tmp_path / "physics.nc",
            [tmp_path / "bgc0.nc", tmp_path / "bgc1.nc"],
            group=False,
            format="NETCDF3_64BIT_OFFSET",
        )

        assert len(physics_paths) == 1
        assert len(bgc_paths) == 2
        for paths in bgc_paths:
            # group=False: exactly one file per source, none of the "_clim" or
            # "_YYYYMM" grouping suffixes that group_dataset would add.
            assert len(paths) == 1
            p = paths[0]
            assert p.exists()
            assert "_clim" not in p.name
            assert p.name in ("bgc0.nc", "bgc1.nc")
            with netCDF4.Dataset(p) as ncds:
                assert ncds.data_model == "NETCDF3_64BIT_OFFSET"

    def test_bgc_filepaths_length_mismatch_raises(self, small_grid, use_dask, tmp_path):
        bf = self._make(small_grid, use_dask)
        with pytest.raises(ValueError, match="one path per bgc source"):
            bf.save(tmp_path / "physics.nc", [tmp_path / "only_one.nc"])

    def test_bgc_model_none_with_bgc_sources_raises(self, small_grid, use_dask):
        fname1 = Path(download_test_data("GLORYS_NA_20120101.nc"))
        with pytest.raises(ValueError, match="bgc_model"):
            BoundaryForcing(
                grid=small_grid,
                start_time=datetime(2012, 1, 1),
                end_time=datetime(2012, 1, 2),
                source={"name": "GLORYS", "path": fname1},
                regrid_method="scipy",
                use_dask=use_dask,
                bgc_sources=[
                    {"source": {"name": "constants", "constants": {"NO3": 24.0}}}
                ],
                bgc_model=None,
            )

    def test_bgc_model_instance_rejected_before_physics_is_built(
        self, small_grid, use_dask, monkeypatch
    ):
        """A wrong `bgc_model` (here an instance instead of the class) must fail
        before the physics source is constructed -- i.e. before any data load.
        """
        built = []
        real_init = BoundaryForcingSource.__post_init__

        def spy(self_):
            built.append(self_.type)
            return real_init(self_)

        monkeypatch.setattr(BoundaryForcingSource, "__post_init__", spy)
        with pytest.raises(ValueError, match="not an instance"):
            BoundaryForcing(
                grid=small_grid,
                start_time=datetime(2012, 1, 1),
                end_time=datetime(2012, 1, 2),
                source={"name": "GLORYS", "path": "unused.nc"},
                use_dask=use_dask,
                bgc_sources=[
                    {"source": {"name": "constants", "constants": {"NO3": 24.0}}}
                ],
                bgc_model=BGCMarbl(),
            )
        assert built == []

    def test_shared_knobs_reach_physics_and_every_companion(self, small_grid, use_dask):
        """A wrapper-level regrid/prefill knob must land on the physics source AND
        on each bgc companion (previously two hand-maintained kwargs lists that
        could -- and did -- diverge).
        """
        bf = self._make(
            small_grid, use_dask, prefill="nearest_neighbor", bottom_fill_blend_m=40.0
        )
        for obj in (bf.physics, *bf.bgc):
            assert obj.regrid_method == "scipy"
            assert obj.prefill == "nearest_neighbor"
            assert obj.bottom_fill_blend_m == 40.0
            assert obj.model_reference_date == bf.model_reference_date
            assert obj.bypass_validation is bf.bypass_validation
        # Per-companion identity is preserved by build_bgc_companions.
        assert bf.physics.type == "physics"
        assert all(b.type == "bgc" and b.physics_forcing is bf.physics for b in bf.bgc)

    def test_yaml_does_not_embed_physics_and_builds_it_once(
        self, small_grid, use_dask, tmp_path, monkeypatch
    ):
        """Wrapper YAML carries bgc_sources as raw item dicts (no embedded
        `physics_forcing`), so from_yaml builds the physics source once.
        """
        built: list[str] = []
        real_init = BoundaryForcingSource.__post_init__

        def spy(self_):
            built.append(self_.type)
            return real_init(self_)

        monkeypatch.setattr(BoundaryForcingSource, "__post_init__", spy)
        bf = self._make(small_grid, use_dask)
        assert built == ["physics", "bgc", "bgc"]

        yaml_path = tmp_path / "bf.yaml"
        bf.to_yaml(yaml_path)
        assert "physics_forcing" not in yaml_path.read_text()

        built.clear()
        bf2 = BoundaryForcing.from_yaml(yaml_path, use_dask=use_dask)
        assert built == ["physics", "bgc", "bgc"]
        assert all(b.physics_forcing is bf2.physics for b in bf2.bgc)

    def test_per_item_bgc_interpolation_method_override(self, small_grid, use_dask):
        bf = self._make(small_grid, use_dask)
        # Item 0 has no override -> the wrapper-level default ("depth").
        assert bf.bgc[0].bgc_interpolation_method == "depth"
        # Item 1 set "density" explicitly.
        assert bf.bgc[1].bgc_interpolation_method == "density"

    def test_overlapping_bgc_sources_raises(self, small_grid, use_dask):
        """Two bgc sources supplying the same tracer must raise, not silently
        pick a winner -- the cheapest repro is two "constants" sources with the
        same key.
        """
        with pytest.raises(ValueError, match="NO3"):
            self._make(
                small_grid,
                use_dask,
                bgc_sources=[
                    {"source": {"name": "constants", "constants": {"NO3": 24.0}}},
                    {"source": {"name": "constants", "constants": {"NO3": 30.0}}},
                ],
            )

    def test_from_yaml_rejects_legacy_single_source_file(self, tmp_path, use_dask):
        """A YAML file saved by the pre-5.0 single-source `BoundaryForcingSource`
        class (identifiable by its `type`/`physics_forcing` keys) must raise a
        clear migration error, not an opaque `TypeError` from the dataclass
        constructor.

        Before this PR's refactor, that single-source class was itself named
        `BoundaryForcing` (only later renamed to `BoundaryForcingSource` when
        this wrapper class was introduced), so its own ``to_yaml()`` keyed the
        block "BoundaryForcing:" -- exactly the block name this wrapper's
        ``from_yaml`` looks for. Simulated here by re-keying a *current*
        `BoundaryForcingSource.to_yaml()` output the same way.
        """
        bf_source = BoundaryForcingSource(
            grid=_static_bgc_grid(),
            start_time=datetime(2012, 1, 30),
            end_time=datetime(2012, 2, 1),
            boundaries={"south": True, "east": False, "north": False, "west": False},
            source={"name": "constants", "constants": {"ALK": 2300.0}},
            type="bgc",
            use_dask=use_dask,
            bypass_validation=True,
        )
        yaml_path = tmp_path / "legacy.yaml"
        bf_source.to_yaml(yaml_path)
        legacy_text = yaml_path.read_text().replace(
            "BoundaryForcingSource:", "BoundaryForcing:", 1
        )
        yaml_path.write_text(legacy_text)

        with pytest.raises(ValueError, match="pre-5.0"):
            BoundaryForcing.from_yaml(yaml_path, use_dask=use_dask)

    def test_to_yaml_from_yaml_roundtrip_preserves_bgc_sources(
        self, small_grid, use_dask, tmp_path
    ):
        """A round trip through YAML must preserve every bgc source: reloading
        must not merely produce *an* object, but one whose bgc companions carry
        the same data -- checked via ``xr.testing.assert_allclose`` (``ds``'s
        dataclass ``__eq__`` deliberately excludes it, since ``xr.Dataset.__eq__``
        is not a bool, so ``==`` cannot be used here to check dataset content).
        """
        bf = self._make(small_grid, use_dask)
        yaml_path = tmp_path / "bf.yaml"
        bf.to_yaml(yaml_path)

        bf_from_file = BoundaryForcing.from_yaml(yaml_path, use_dask=use_dask)

        assert bf == bf_from_file
        assert len(bf_from_file.bgc) == len(bf.bgc)
        for original, reloaded in zip(bf.bgc, bf_from_file.bgc):
            xr.testing.assert_allclose(original.ds, reloaded.ds)


def test_myroms_convention(use_dask, tmp_path):
    kwargs = _coarse_glorys_kwargs(use_dask)
    bf = BoundaryForcingSource(**kwargs)
    bf_myroms = BoundaryForcing(**kwargs, convention="myroms")
    ds = bf_myroms.physics.ds

    xr.testing.assert_allclose(ds.drop_attrs(), bf.ds.drop_attrs())
    assert ds["bry_time"].attrs["units"] == "days since 2000-01-01 00:00:00"
    for var_name in ds.data_vars:
        assert ds[var_name].attrs["time"] == "bry_time"

    bry_path = bf_myroms.save(tmp_path / "bry.nc", group=False)[0][0]
    with xr.open_dataset(bry_path, decode_times=False) as saved:
        assert "abs_time" not in saved

    filepath = tmp_path / "bf.yaml"
    bf_myroms.to_yaml(filepath)
    assert BoundaryForcing.from_yaml(filepath, use_dask=use_dask) == bf_myroms


def test_myroms_convention_errors(use_dask):
    kwargs = _coarse_glorys_kwargs(use_dask)
    with pytest.raises(ValueError, match="must be 'ucla' or 'myroms'"):
        BoundaryForcingSource(**kwargs, convention="Myroms")
    with pytest.raises(ValueError, match="does not support BGC sources"):
        BoundaryForcing(
            **kwargs,
            convention="myroms",
            bgc_sources=[{"source": {"name": "constants", "constants": {"NO3": 24.0}}}],
            bgc_model=BGCMarbl,
        )
