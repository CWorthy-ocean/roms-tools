import logging
import math
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import xarray as xr

from conftest import calculate_file_hash
from roms_tools import Grid
from roms_tools.plot import plot_nesting
from roms_tools.setup.mask import add_velocity_masks
from roms_tools.setup.nesting import (
    _check_child_outside_parent,
    _interpolate_parent,
    _prepare_grid_datasets,
    align_grids,
    compute_boundary_distance,
    interpolate_indices,
    make_nesting_info,
    map_child_boundaries_onto_parent_grid_indices,
    modify_child_mask,
    modify_child_topography,
    update_indices_if_on_parent_land,
)
from roms_tools.setup.topography import clip_depth
from roms_tools.setup.utils import check_and_set_boundaries, get_boundary_coords
from roms_tools.utils import wrap_longitudes


@pytest.fixture()
def small_grid():
    return Grid(
        nx=10, ny=10, center_lon=-23, center_lat=61, rot=-20, size_x=500, size_y=500
    )


@pytest.fixture()
def baby_grid():
    return Grid(
        nx=3, ny=5, center_lon=-23, center_lat=61, rot=0, size_x=200, size_y=200
    )


@pytest.fixture()
def big_grid_that_straddles0():
    return Grid(
        nx=5, ny=7, center_lon=0, center_lat=61, rot=20, size_x=1800, size_y=2400
    )


@pytest.fixture()
def big_grid_that_straddles180():
    return Grid(
        nx=5, ny=7, center_lon=180, center_lat=61, rot=20, size_x=1800, size_y=2400
    )


@pytest.fixture()
def small_grid_that_straddles0():
    return Grid(nx=10, ny=10, center_lon=0, center_lat=61, rot=0, size_x=50, size_y=200)


@pytest.fixture()
def small_grid_that_straddles180():
    return Grid(
        nx=10, ny=10, center_lon=180, center_lat=61, rot=0, size_x=50, size_y=200
    )


# Off Chile: main's land check left 13 child boundary points of this pair where
# ucla-roms has only parent land to interpolate from.
@pytest.fixture()
def coastal_parent_grid():
    return Grid(
        nx=20, ny=20, center_lon=-73.5, center_lat=-43.0, rot=0, size_x=240, size_y=240
    )


@pytest.fixture()
def coastal_child_grid(coastal_parent_grid):
    child_grid = Grid(
        nx=20, ny=20, center_lon=-73.4, center_lat=-42.95, rot=7, size_x=60, size_y=60
    )
    return align_grids(coastal_parent_grid, child_grid)


@pytest.fixture()
def small_grid_that_straddles0_large_lon():
    return Grid(
        nx=10, ny=10, center_lon=720, center_lat=61, rot=0, size_x=50, size_y=200
    )


@pytest.fixture()
def small_grid_that_straddles0_large_negative_lon():
    return Grid(
        nx=10, ny=10, center_lon=-720, center_lat=61, rot=0, size_x=50, size_y=200
    )


@pytest.mark.parametrize(
    "parent_name,child_name,context",
    [
        ("big_grid_that_straddles0", "small_grid_that_straddles0", nullcontext()),
        (
            "big_grid_that_straddles0",
            "small_grid_that_straddles180",
            pytest.raises(ValueError),
        ),
        (
            "big_grid_that_straddles180",
            "small_grid_that_straddles0",
            pytest.raises(ValueError),
        ),
        ("big_grid_that_straddles180", "small_grid_that_straddles180", nullcontext()),
    ],
)
def test_check_child_inside_parent(request, parent_name, child_name, context):
    parent = request.getfixturevalue(parent_name)
    child = request.getfixturevalue(child_name)
    boundaries = check_and_set_boundaries(None, child.ds.mask_rho)
    parent_grid_ds, child_grid_ds = _prepare_grid_datasets(parent, child)

    with context:
        _check_child_outside_parent(parent_grid_ds, child_grid_ds, boundaries)


def test_child_boundary_angle_where_angle_wraps_at_180_degrees(
    big_grid_that_straddles0,
):
    """Child boundary angles at u- and v-points stay near 180° where the child's
    angle field crosses ±180°.
    """
    child = Grid(
        nx=10, ny=10, center_lon=0, center_lat=61, rot=179, size_x=200, size_y=200
    )
    assert child.ds.angle.max() - child.ds.angle.min() > np.pi  # the field wraps
    parent_grid_ds, child_grid_ds = _prepare_grid_datasets(
        big_grid_that_straddles0, child
    )

    ds = map_child_boundaries_onto_parent_grid_indices(parent_grid_ds, child_grid_ds)

    for direction in ["south", "east", "north", "west"]:
        for location in ["u", "v"]:
            angle = ds[f"child_{direction}_{location}"].isel(three=2)
            error = angle - np.deg2rad(179)
            assert np.cos(error).min() > np.cos(np.deg2rad(5))


@pytest.mark.parametrize(
    "grid",
    [
        "small_grid_that_straddles0_large_lon",
        "small_grid_that_straddles0_large_negative_lon",
    ],
)
def test_check_straddle_lon_range(request, grid):
    grid = request.getfixturevalue(grid)

    expected_lon_rho_min = 0.0
    expected_lon_rho_max = 360.0

    assert grid.ds["lon_rho"].min() >= expected_lon_rho_min
    assert grid.ds["lon_rho"].max() <= expected_lon_rho_max
    assert grid.straddle


class TestInterpolateIndices:
    @pytest.mark.parametrize(
        "grid",
        [
            "big_grid",
            "big_grid_that_straddles0",
        ],
    )
    def test_correct_indices_of_same_grid(self, grid, caplog, request):
        """Verify boundary indices are correctly interpolated for the same grid."""
        grid = request.getfixturevalue(grid)

        bdry_coords_dict = get_boundary_coords()
        location = "rho"
        for direction in ["south", "east", "north", "west"]:
            bdry_coords = bdry_coords_dict[location][direction]
            lon = grid.ds[f"lon_{location}"].isel(**bdry_coords)
            lat = grid.ds[f"lat_{location}"].isel(**bdry_coords)
            mask = grid.ds[f"mask_{location}"].isel(**bdry_coords)

            with caplog.at_level(logging.WARNING):
                i_eta, i_xi = interpolate_indices(grid.ds, lon, lat, mask, direction)

            if mask.sum() > 0:
                # Verify the warning message in the log
                assert (
                    "boundary of the child grid lie very close to the edges of the parent grid"
                    in caplog.text
                )

            if direction == "south":
                expected_i_eta = -0.5 * xr.ones_like(grid.ds.xi_rho)
                expected_i_xi = np.arange(-0.5, grid.ds.xi_rho[-1] + 0.5)
            elif direction == "east":
                expected_i_eta = np.arange(-0.5, grid.ds.eta_rho[-1] + 0.5)
                expected_i_xi = (grid.ds.xi_rho[-1] - 0.5) * xr.ones_like(
                    grid.ds.eta_rho
                )
            elif direction == "north":
                expected_i_eta = (grid.ds.eta_rho[-1] - 0.5) * xr.ones_like(
                    grid.ds.xi_rho
                )
                expected_i_xi = np.arange(-0.5, grid.ds.xi_rho[-1] + 0.5)
            elif direction == "west":
                expected_i_eta = np.arange(-0.5, grid.ds.eta_rho[-1] + 0.5)
                expected_i_xi = -0.5 * xr.ones_like(grid.ds.eta_rho)

            np.testing.assert_allclose(i_eta.values, expected_i_eta)
            np.testing.assert_allclose(i_xi.values, expected_i_xi)

    @pytest.mark.parametrize(
        "big_grid_fixture, small_grid_fixture",
        [
            ("big_grid", "small_grid"),
            ("big_grid_that_straddles0", "small_grid_that_straddles0"),
            ("big_grid_that_straddles180", "small_grid_that_straddles180"),
        ],
    )
    def test_indices_are_within_range_of_parent_grid(
        self, big_grid_fixture, small_grid_fixture, request
    ):
        """Ensure interpolated indices fall within the parent grid's bounds."""
        big_grid = request.getfixturevalue(big_grid_fixture)
        small_grid = request.getfixturevalue(small_grid_fixture)

        big_grid_ds = wrap_longitudes(big_grid.ds.copy(), straddle=big_grid.straddle)
        small_grid_ds = wrap_longitudes(
            small_grid.ds.copy(), straddle=big_grid.straddle
        )

        bdry_coords_dict = get_boundary_coords()
        for location in ["rho", "u", "v"]:
            for direction in ["south", "east", "north", "west"]:
                bdry_coords = bdry_coords_dict[location][direction]
                lon = small_grid_ds[f"lon_{location}"].isel(**bdry_coords)
                lat = small_grid_ds[f"lat_{location}"].isel(**bdry_coords)
                mask = small_grid_ds[f"mask_{location}"].isel(**bdry_coords)

                i_eta, i_xi = interpolate_indices(
                    big_grid_ds, lon, lat, mask, direction
                )

                expected_i_eta_min = -0.5
                expected_i_eta_max = big_grid_ds.eta_rho[-1] - 0.5
                expected_i_xi_min = -0.5
                expected_i_xi_max = big_grid_ds.xi_rho[-1] - 0.5

                assert (i_eta >= expected_i_eta_min).all()
                assert (i_eta <= expected_i_eta_max).all()
                assert (i_xi >= expected_i_xi_min).all()
                assert (i_xi <= expected_i_xi_max).all()


# The stencils ucla-roms interpolates from for each kind of child boundary point
# (init_extract_data in src/extract_data.F90)
UCLA_ROMS_STENCILS = {
    "rho": ("coef",),
    "u": ("coef", "coef_w", "cfu", "cfv"),
    "v": ("coef", "coef_s", "cfu", "cfv"),
}


def _ucla_roms_stencil_sums(
    parent_grid_ds: xr.Dataset, grid_location: str, i_xi, i_eta
) -> dict[str, np.ndarray]:
    """Weight sums of the stencils ucla-roms builds for child boundary points.

    Follows `init_extract_data` and `compute_coef` in ucla-roms
    (src/extract_data.F90) in its own Fortran index form, independently of
    roms-tools: rmask(i, j) = mask_rho[j, i], umask(i, j) = mask_u[j, i - 1] and
    vmask(i, j) = mask_v[j - 1, i]. A zero sum is where ucla-roms divides by zero
    and writes NaN. Cells outside the grid count as land: ucla-roms reads its halo
    there, which holds no parent data.
    """

    def fortran_mask(name, i_shift, j_shift):
        values = parent_grid_ds[name].values

        def mask(i, j):
            jj, ii = j - j_shift, i - i_shift
            if 0 <= jj < values.shape[0] and 0 <= ii < values.shape[1]:
                return values[jj, ii]
            return 0

        return mask

    rmask = fortran_mask("mask_rho", 0, 0)
    umask = fortran_mask("mask_u", 1, 0)
    vmask = fortran_mask("mask_v", 0, 1)

    def compute_coef_sum(ipos, jpos, mask):
        ip, jp = math.floor(ipos), math.floor(jpos)
        cfx, cfy = ipos - ip, jpos - jp
        return (
            (1 - cfx) * (1 - cfy) * mask(ip, jp)
            + cfx * (1 - cfy) * mask(ip + 1, jp)
            + (1 - cfx) * cfy * mask(ip, jp + 1)
            + cfx * cfy * mask(ip + 1, jp + 1)
        )

    sums: dict[str, list[float]] = {
        name: [] for name in ("coef", "coef_w", "coef_s", "cfu", "cfv")
    }
    for x, y in zip(np.asarray(i_xi), np.asarray(i_eta), strict=True):
        # from absolute index to rho-index
        ipos, jpos = x + 0.5, y + 0.5
        sums["coef"].append(compute_coef_sum(ipos, jpos, rmask))
        sums["coef_w"].append(compute_coef_sum(ipos - 1, jpos, rmask))
        sums["coef_s"].append(compute_coef_sum(ipos, jpos - 1, rmask))
        # from rho-index to u-index, and from rho-index to v-index
        sums["cfu"].append(compute_coef_sum(ipos + 0.5, jpos, umask))
        sums["cfv"].append(compute_coef_sum(ipos, jpos + 0.5, vmask))
    return {name: np.array(sums[name]) for name in UCLA_ROMS_STENCILS[grid_location]}


def _parent_with_land(eta_rho: slice, xi_rho: slice) -> xr.Dataset:
    """A 10 x 10 parent grid mask that is ocean except for one block of land."""
    mask_rho = np.ones((10, 10), dtype=np.int32)
    mask_rho[eta_rho, xi_rho] = 0
    return add_velocity_masks(
        xr.Dataset({"mask_rho": (("eta_rho", "xi_rho"), mask_rho)})
    )


class TestMapChildBoundaries:
    def test_update_indices_does_nothing_if_no_parent_land(self, small_grid, baby_grid):
        """Verify no change in indices when parent grid has no land at boundaries."""
        small_grid_ds = wrap_longitudes(
            small_grid.ds.copy(), straddle=small_grid.straddle
        )
        baby_grid_ds = wrap_longitudes(baby_grid.ds.copy(), straddle=baby_grid.straddle)

        ds_without_updated_indices = map_child_boundaries_onto_parent_grid_indices(
            small_grid_ds, baby_grid_ds, update_land_indices=False
        )
        ds_with_updated_indices = map_child_boundaries_onto_parent_grid_indices(
            small_grid_ds, baby_grid_ds, update_land_indices=True
        )

        xr.testing.assert_allclose(ds_without_updated_indices, ds_with_updated_indices)

    @pytest.mark.parametrize(
        "big_grid_fixture, small_grid_fixture",
        [
            ("big_grid", "small_grid"),
            ("big_grid_that_straddles0", "small_grid_that_straddles0"),
            ("big_grid_that_straddles180", "small_grid_that_straddles180"),
            ("coastal_parent_grid", "coastal_child_grid"),
        ],
    )
    def test_updated_indices_map_to_wet_points(
        self, big_grid_fixture, small_grid_fixture, request
    ):
        """Check updated indices map to wet points on the parent grid."""
        big_grid = request.getfixturevalue(big_grid_fixture)
        small_grid = request.getfixturevalue(small_grid_fixture)

        big_grid_ds = wrap_longitudes(big_grid.ds.copy(), straddle=big_grid.straddle)
        small_grid_ds = wrap_longitudes(
            small_grid.ds.copy(), straddle=big_grid.straddle
        )

        # As in make_nesting_info, skip child boundaries that are all land.
        boundaries = check_and_set_boundaries(None, small_grid.ds.mask_rho)
        ds = map_child_boundaries_onto_parent_grid_indices(
            big_grid_ds, small_grid_ds, boundaries
        )
        for direction in [d for d, mapped in boundaries.items() if mapped]:
            for grid_location, suffix, dim in [
                ("rho", "r", "two"),
                ("u", "u", "three"),
                ("v", "v", "three"),
            ]:
                indices = ds[f"child_{direction}_{suffix}"]
                sums = _ucla_roms_stencil_sums(
                    big_grid.ds,
                    grid_location,
                    indices.isel({dim: 0}),
                    indices.isel({dim: 1}),
                )
                for name, weight_sum in sums.items():
                    assert (weight_sum > 0).all(), (direction, grid_location, name)

    @pytest.mark.parametrize(
        "grid_location, direction, land, i_xi, i_eta, expected_i_xi, expected_i_eta, remap_stencil",
        [
            # Western boundary u-points: at the third and fourth points the rho
            # stencil west of the u-point (coef_w, for the vertical remap) is all
            # land, which left NaN u in a nested run's child boundary file.
            (
                "u",
                "west",
                (slice(4, 6), slice(3, 5)),
                [4.3] * 5,
                [2.8, 3.3, 3.8, 4.3, 4.8],
                [4.3] * 5,
                [2.8, 3.3, 3.3, 4.8, 4.8],
                "coef_w",
            ),
            # The same case on southern boundary v-points, where the rho stencil
            # south of the v-point (coef_s) is all land.
            (
                "v",
                "south",
                (slice(3, 5), slice(4, 6)),
                [2.8, 3.3, 3.8, 4.3, 4.8],
                [4.3] * 5,
                [2.8, 3.3, 3.3, 4.8, 4.8],
                [4.3] * 5,
                "coef_s",
            ),
        ],
    )
    def test_points_with_all_land_remap_stencil_are_moved(
        self,
        grid_location,
        direction,
        land,
        i_xi,
        i_eta,
        expected_i_xi,
        expected_i_eta,
        remap_stencil,
    ):
        """Points whose vertical remap stencil is all parent land are moved."""
        parent_grid_ds = _parent_with_land(*land)
        i_xi = xr.DataArray(i_xi, dims="point")
        i_eta = xr.DataArray(i_eta, dims="point")

        sums = _ucla_roms_stencil_sums(parent_grid_ds, grid_location, i_xi, i_eta)
        # The u- and v-point stencils, the only ones checked before, have a wet cell
        # at every point, but the remap stencil is all land at the middle points.
        assert (sums["cfu"] > 0).all()
        assert (sums["cfv"] > 0).all()
        np.testing.assert_array_equal(
            sums[remap_stencil] > 0, [True, True, False, False, True]
        )

        new_i_eta, new_i_xi = update_indices_if_on_parent_land(
            i_eta.copy(), i_xi.copy(), grid_location, parent_grid_ds, direction
        )

        np.testing.assert_allclose(new_i_xi, expected_i_xi)
        np.testing.assert_allclose(new_i_eta, expected_i_eta)
        sums = _ucla_roms_stencil_sums(
            parent_grid_ds, grid_location, new_i_xi, new_i_eta
        )
        for name, weight_sum in sums.items():
            assert (weight_sum > 0).all(), name

    def test_point_with_only_zero_weight_wet_cells_is_moved(self):
        """A wet cell that ucla-roms weights by zero does not keep a point in place.

        The last point lies exactly on parent rho column 4, so ucla-roms gives
        column 5 zero weight, and column 4 is land at rows 2 and 3.
        """
        parent_grid_ds = _parent_with_land(slice(2, 4), slice(4, 5))
        i_xi = xr.DataArray([3.5, 3.5, 3.5], dims="point")
        i_eta = xr.DataArray([0.5, 1.0, 2.0], dims="point")
        assert parent_grid_ds.mask_rho[2:4, 4:6].sum() > 0
        sums = _ucla_roms_stencil_sums(parent_grid_ds, "rho", i_xi, i_eta)
        np.testing.assert_array_equal(sums["coef"] > 0, [True, True, False])

        new_i_eta, new_i_xi = update_indices_if_on_parent_land(
            i_eta.copy(), i_xi.copy(), "rho", parent_grid_ds, "west"
        )

        np.testing.assert_allclose(new_i_xi, [3.5, 3.5, 3.5])
        np.testing.assert_allclose(new_i_eta, [0.5, 1.0, 1.0])

    def test_stencil_cells_beyond_parent_edge_count_as_land(self):
        """A stencil reaching past the parent's western edge reads land there.

        At absolute xi 0.2, the coef_w stencil of a u-point covers rho columns -1
        and 0. Column 0 is land at rows 3 and 4, so the last point has no wet cell
        unless the stencil wraps around to the wet eastern edge.
        """
        parent_grid_ds = _parent_with_land(slice(3, 5), slice(0, 1))
        i_xi = xr.DataArray([0.2, 0.2, 0.2], dims="point")
        i_eta = xr.DataArray([1.0, 2.0, 3.0], dims="point")

        new_i_eta, new_i_xi = update_indices_if_on_parent_land(
            i_eta.copy(), i_xi.copy(), "u", parent_grid_ds, "west"
        )

        np.testing.assert_allclose(new_i_xi, [0.2, 0.2, 0.2])
        np.testing.assert_allclose(new_i_eta, [1.0, 2.0, 2.0])

    def test_error_if_every_point_maps_onto_parent_land(self):
        """A boundary with no valid point raises an error that names the boundary."""
        parent_grid_ds = _parent_with_land(slice(4, 6), slice(3, 5))
        i_xi = xr.DataArray([4.3, 4.3, 4.3], dims="point")
        i_eta = xr.DataArray([3.6, 3.9, 4.2], dims="point")

        with pytest.raises(ValueError, match="western boundary"):
            update_indices_if_on_parent_land(i_eta, i_xi, "u", parent_grid_ds, "west")

    @pytest.mark.parametrize(
        "big_grid_fixture, small_grid_fixture",
        [
            ("big_grid", "small_grid"),
            ("big_grid_that_straddles0", "small_grid_that_straddles0"),
            ("big_grid_that_straddles180", "small_grid_that_straddles180"),
        ],
    )
    def test_indices_are_monotonically_increasing(
        self, big_grid_fixture, small_grid_fixture, request
    ):
        """Test that child boundary indices are monotonically increasing or decreasing
        in both the xi and eta directions, for all boundaries and locations.
        """
        big_grid = request.getfixturevalue(big_grid_fixture)
        small_grid = request.getfixturevalue(small_grid_fixture)

        big_grid_ds = wrap_longitudes(big_grid.ds.copy(), straddle=big_grid.straddle)
        small_grid_ds = wrap_longitudes(
            small_grid.ds.copy(), straddle=big_grid.straddle
        )

        for update_land_indices in [False, True]:
            ds = map_child_boundaries_onto_parent_grid_indices(
                big_grid_ds, small_grid_ds, update_land_indices=update_land_indices
            )

            for direction in ["south", "east", "north", "west"]:
                for location in ["rho", "u", "v"]:
                    if location == "rho":
                        dim = "two"
                        location = "r"
                    else:
                        dim = "three"

                    for coord in [0, 1]:  # 0 for xi, 1 for eta
                        index_values = ds[f"child_{direction}_{location}"].isel(
                            {dim: coord}
                        )
                        assert np.all(np.diff(index_values) >= 0) or np.all(
                            np.diff(index_values) <= 0
                        )


# The ROMS convention used everywhere else in roms-tools (see `get_boundary_coords`):
# south/north are the first/last eta_rho rows, west/east the first/last xi_rho columns.
ROMS_EDGES = {
    "south": {"eta_rho": 0},
    "north": {"eta_rho": -1},
    "west": {"xi_rho": 0},
    "east": {"xi_rho": -1},
}


class TestBoundaryDistance:
    @pytest.mark.parametrize(
        "grid_fixture",
        [
            "small_grid",
            "baby_grid",
        ],
    )
    def test_boundary_distance_for_grid_without_land_along_boundary(
        self, grid_fixture, request
    ):
        """Ensure boundary distance is zero for grids without land along boundaries."""
        grid = request.getfixturevalue(grid_fixture)
        alpha = compute_boundary_distance(grid.ds.mask_rho)

        # check that all boundaries are zero
        assert (alpha.isel(eta_rho=0) == 0).all()
        assert (alpha.isel(eta_rho=-1) == 0).all()
        assert (alpha.isel(xi_rho=0) == 0).all()
        assert (alpha.isel(xi_rho=-1) == 0).all()

        # check that inner values are 1
        assert (
            alpha.isel(
                eta_rho=alpha.sizes["eta_rho"] // 2, xi_rho=alpha.sizes["xi_rho"] // 2
            )
            == 1
        )

    def test_boundary_distance_for_grid_with_land_along_boundary(self, big_grid):
        """Test that there are 1s along the boundary of alpha if the grid has land along
        the boundary.
        """
        alpha = compute_boundary_distance(big_grid.ds.mask_rho)
        assert (alpha.isel(eta_rho=0) == 1).any()
        assert (alpha.isel(eta_rho=-1) == 1).any()
        assert (alpha.isel(xi_rho=0) == 1).any()
        assert (alpha.isel(xi_rho=-1) == 1).any()

    @pytest.mark.parametrize("land_edge", ["south", "east", "north", "west"])
    def test_open_edges_are_blended_when_one_edge_is_land(self, land_edge):
        """Regression test for #703.

        When one child edge is entirely land, `check_and_set_boundaries` infers it as
        closed. Every *other* edge is open and must have alpha == 0 along it. Before
        the fix, `compute_boundary_distance` labelled the edges in a rotated
        convention, so closing one boundary silently skipped blending on a different,
        open edge.
        """
        # Non-square so that eta/xi confusion is detectable.
        mask = xr.DataArray(
            np.ones((40, 20), dtype="int32"), dims=("eta_rho", "xi_rho")
        )
        mask[ROMS_EDGES[land_edge]] = 0

        boundaries = check_and_set_boundaries(None, mask)
        assert boundaries == {
            d: (d != land_edge) for d in ["south", "east", "north", "west"]
        }

        alpha = compute_boundary_distance(mask, boundaries)

        # Transition width in cells: 5% of the longer dimension.
        width = int(np.ceil(0.05 * max(mask.shape)))

        for direction in ["south", "east", "north", "west"]:
            edge = alpha.isel(**ROMS_EDGES[direction])
            (other_dim,) = edge.dims
            if direction == land_edge:
                # Land points are never blended. Away from the corners the
                # neighbouring open edges' transition bands do not reach.
                inner = edge.isel({other_dim: slice(width, -width)})
                assert (inner == 1).all(), f"{direction} edge (land) should be 1"
            else:
                inner = edge.isel({other_dim: slice(1, -1)})
                assert (inner == 0).all(), f"{direction} edge (open) should be 0"

        # Interior is untouched.
        assert alpha.isel(eta_rho=20, xi_rho=10) == 1

    @pytest.mark.parametrize("closed_edge", ["south", "east", "north", "west"])
    def test_user_closed_boundary_is_not_blended(self, closed_edge):
        """A user-supplied `boundaries` dict closing one edge of an all-ocean grid must
        leave that edge unblended (alpha == 1 away from the corners) and blend the
        other three (alpha == 0).
        """
        mask = xr.DataArray(
            np.ones((40, 20), dtype="int32"), dims=("eta_rho", "xi_rho")
        )
        boundaries = {d: (d != closed_edge) for d in ["south", "east", "north", "west"]}

        alpha = compute_boundary_distance(mask, boundaries)

        # Transition width in cells: 5% of the longer dimension.
        width = int(np.ceil(0.05 * max(mask.shape)))

        for direction in ["south", "east", "north", "west"]:
            edge = alpha.isel(**ROMS_EDGES[direction])
            (other_dim,) = edge.dims
            if direction == closed_edge:
                # Away from the corners the neighbouring open edges' bands do not reach.
                inner = edge.isel({other_dim: slice(width, -width)})
                assert (inner == 1).all(), f"{direction} edge (closed) should be 1"
            else:
                inner = edge.isel({other_dim: slice(1, -1)})
                assert (inner == 0).all(), f"{direction} edge (open) should be 0"


class TestModifyChid:
    def test_mask_is_not_modified_if_no_parent_land_along_boundaries(
        self, small_grid, baby_grid
    ):
        """Confirm child mask remains unchanged if no parent land is at boundaries."""
        mask_original = baby_grid.ds.mask_rho.copy()
        modified_baby_grid_ds = modify_child_mask(small_grid.ds, baby_grid.ds)
        xr.testing.assert_allclose(modified_baby_grid_ds.mask_rho, mask_original)

    @pytest.mark.parametrize(
        "grid_fixture",
        [
            "big_grid",
            "small_grid",
            "baby_grid",
        ],
    )
    def test_no_modification_if_parent_and_child_coincide(self, grid_fixture, request):
        """Ensure no changes occur when parent and child grids coincide."""
        grid = request.getfixturevalue(grid_fixture)

        h_original = grid.ds.h.copy()
        mask_original = grid.ds.mask_rho.copy()
        modified_grid_ds = modify_child_mask(grid.ds, grid.ds)
        modified_grid_ds = modify_child_topography(grid.ds, modified_grid_ds)

        xr.testing.assert_allclose(modified_grid_ds.h, h_original)
        xr.testing.assert_allclose(modified_grid_ds.mask_rho, mask_original)

    def test_no_wet_edge_point_with_land_inside(self):
        """Edge points that only the parent mask makes wet stay land."""
        lon, lat = np.meshgrid(np.arange(100.0), np.arange(100.0))
        dims = ("eta_rho", "xi_rho")
        child_ds = xr.Dataset(
            {"mask_rho": (dims, (lon < 50).astype("int32"))},
            coords={"lon_rho": (dims, lon), "lat_rho": (dims, lat)},
        )
        parent_ds = child_ds.copy(deep=True)
        parent_ds["mask_rho"][-1] = 1

        mask = modify_child_mask(parent_ds, child_ds).mask_rho

        np.testing.assert_array_equal(mask[-1], mask[-2])

    def test_modification_only_along_boundaries(self, big_grid, small_grid):
        """Test that modifications to the child grid's topography and mask occur only
        along the boundaries, leaving the interior unchanged.
        """
        # Make copies of original data for comparison
        h_original = small_grid.ds.h.copy()
        mask_original = small_grid.ds.mask_rho.copy()

        # Apply the modification function
        modified_ds = modify_child_mask(big_grid.ds, small_grid.ds)
        modified_ds = modify_child_topography(big_grid.ds, modified_ds)

        # Calculate the center indices for the grid
        eta_center = h_original.sizes["eta_rho"] // 2
        xi_center = h_original.sizes["xi_rho"] // 2

        # Assert that the center values remain the same
        assert mask_original.isel(
            eta_rho=eta_center, xi_rho=xi_center
        ) == modified_ds.mask_rho.isel(eta_rho=eta_center, xi_rho=xi_center), (
            "Mask at the grid center was modified."
        )

        assert h_original.isel(
            eta_rho=eta_center, xi_rho=xi_center
        ) == modified_ds.h.isel(eta_rho=eta_center, xi_rho=xi_center), (
            "Topography at the grid center was modified."
        )


class TestNesting:
    @pytest.mark.parametrize(
        "include_bgc, include_pressure_fluxes, expected_r_vars, expected_u_vars, expected_v_vars",
        [
            (
                True,
                False,
                "zeta, temp, salt, bgc",
                "ubar, u",
                "vbar, v",
            ),
            (
                False,
                False,
                "zeta, temp, salt",
                "ubar, u",
                "vbar, v",
            ),
            (
                False,
                True,
                "zeta, temp, salt",
                "ubar, u, up",
                "vbar, v, vp",
            ),
            (
                True,
                True,
                "zeta, temp, salt, bgc",
                "ubar, u, up",
                "vbar, v, vp",
            ),
        ],
    )
    def test_make_nesting_info_options(
        self,
        big_grid,
        small_grid,
        include_bgc,
        include_pressure_fluxes,
        expected_r_vars,
        expected_u_vars,
        expected_v_vars,
    ):
        child_grid = small_grid
        parent_grid = big_grid

        ds_nesting = make_nesting_info(
            parent_grid,
            child_grid,
            include_bgc=include_bgc,
            include_pressure_fluxes=include_pressure_fluxes,
        )

        # Basic metadata + structure checks
        assert isinstance(child_grid.ds, xr.Dataset)
        assert isinstance(ds_nesting, xr.Dataset)

        # Nesting dataset checks
        ds = ds_nesting
        for direction in ["south", "east", "north", "west"]:
            for location in ["r", "u", "v"]:
                varname = f"child_{direction}_{location}"
                assert varname in ds.data_vars
                assert ds[varname].attrs["output_period"] == 3600.0

                if location == "r":
                    assert ds[varname].attrs["output_vars"] == expected_r_vars
                elif location == "u":
                    assert ds[varname].attrs["output_vars"] == expected_u_vars
                elif location == "v":
                    assert ds[varname].attrs["output_vars"] == expected_v_vars

    @pytest.mark.parametrize(
        "big_grid_fixture, small_grid_fixture",
        [
            ("big_grid", "small_grid_that_straddles0"),
            ("big_grid_that_straddles0", "small_grid"),
        ],
    )
    def test_error_if_child_grid_beyond_parent_grid(
        self, big_grid_fixture, small_grid_fixture, request
    ):
        big_grid = request.getfixturevalue(big_grid_fixture)
        small_grid = request.getfixturevalue(small_grid_fixture)

        with pytest.raises(
            ValueError, match="boundary of the child grid lie outside the parent grid"
        ):
            align_grids(big_grid, small_grid)

    def test_error_if_child_grid_does_not_overlap_parent_grid(self):
        # Open ocean, ~3800 km apart, so no parent points survive the crop around
        # the child; the error must still name the offending boundary.
        parent_grid = Grid(
            nx=10, ny=10, size_x=1000, size_y=1000, center_lon=-30, center_lat=45
        )
        child_grid = Grid(
            nx=10, ny=10, size_x=400, size_y=400, center_lon=-30, center_lat=10
        )

        with pytest.raises(
            ValueError, match="boundary of the child grid lie outside the parent grid"
        ):
            align_grids(parent_grid, child_grid)

    def test_no_error_if_land_child_points_beyond_parent_grid(self, caplog):
        # coarse resolution Pacific domain
        parent_grid = Grid(
            nx=50,
            ny=50,
            size_x=23000,
            size_y=12000,
            center_lon=-161,
            center_lat=14.4,
            rot=-3,
        )

        # California Current System domain, where some land points extend beyond Pacific domain
        child_grid = Grid(
            nx=50,
            ny=50,
            size_x=2688,
            size_y=5280,
            center_lat=39.6,
            center_lon=-134.5,
            rot=33.3,
        )
        h_child = child_grid.ds["h"].copy()

        parent_grid_ds, child_grid_ds = _prepare_grid_datasets(parent_grid, child_grid)
        outside = (
            _interpolate_parent(parent_grid_ds["h"], child_grid_ds["h"]).isnull().values
        )
        assert outside.any(), "test domain must reach beyond the parent grid"
        assert (child_grid.ds["mask_rho"].values[outside] == 0).all()

        with caplog.at_level(logging.WARNING):
            child_grid = align_grids(
                parent_grid,
                child_grid,
                boundaries={"north": True, "west": True, "south": True, "east": False},
            )
        assert (
            f"{outside.sum()} land points of the child grid lie outside the parent grid"
            in caplog.text
        )

        # Regression: points outside the parent used to get NaN depths, which
        # ucla-roms turns into a blowup at the first diagnostics step.
        for name, var in child_grid.ds.data_vars.items():
            if np.issubdtype(var.dtype, np.floating):
                assert not var.isnull().any(), f"{name} has NaNs"

        # Points outside the parent keep the child's own depth and stay land.
        np.testing.assert_allclose(
            child_grid.ds["h"].values[outside], h_child.values[outside]
        )
        assert (child_grid.ds["mask_rho"].values[outside] == 0).all()

    def test_error_if_ocean_child_points_beyond_parent_grid_behind_closed_boundary(
        self,
    ):
        # Open-ocean parent; the child reaches ~90 km past the parent's east edge.
        parent_grid = Grid(
            nx=10, ny=10, size_x=1000, size_y=1000, center_lon=-30, center_lat=45
        )
        child_grid = Grid(
            nx=10, ny=10, size_x=400, size_y=400, center_lon=-25, center_lat=45
        )

        # Only the west boundary (inside the parent) is open, so no open boundary
        # is to blame and the error must locate the wet points behind the east one.
        with pytest.raises(
            ValueError,
            match="wet points of the child grid lie outside the parent grid, at eta_rho",
        ):
            align_grids(
                parent_grid,
                child_grid,
                boundaries={
                    "west": True,
                    "south": False,
                    "east": False,
                    "north": False,
                },
            )

    def test_no_error_if_child_boundary_entirely_on_land(self):
        parent_grid = Grid(
            nx=7,
            ny=7,
            size_x=240,
            size_y=240,
            center_lon=-4.1,
            center_lat=52.36,
            rot=0,
        )

        child_grid = Grid(
            nx=5,
            ny=5,
            size_x=100,
            size_y=100,
            center_lon=-4.1,
            center_lat=52.36,
        )

        child_grid = align_grids(
            parent_grid,
            child_grid,
            boundaries={
                "south": True,
                "east": True,
                "north": True,
                "west": True,
            },
        )
        ds_nesting = make_nesting_info(parent_grid, child_grid)

        assert isinstance(child_grid.ds, xr.Dataset)
        assert isinstance(ds_nesting, xr.Dataset)

    def test_open_boundaries_match_parent_when_one_edge_is_land(self):
        """Regression test for #703 through the full `align_grids` chain.

        The child's east edge lies over Oregon and is entirely land, so `align_grids`
        infers that boundary as closed. Along every open edge, the aligned child's wet
        points must carry the parent's (interpolated) topography. Before the fix the
        north edge was left unblended whenever the east boundary was closed.
        """
        parent_grid = Grid(
            nx=25, ny=25, center_lon=-127, center_lat=45, rot=0, size_x=900, size_y=900
        )
        child_grid = Grid(
            nx=20,
            ny=20,
            center_lon=-125.5,
            center_lat=44.5,
            rot=0,
            size_x=500,
            size_y=300,
        )
        boundaries = check_and_set_boundaries(None, child_grid.ds.mask_rho)
        assert boundaries == {"south": True, "east": False, "north": True, "west": True}

        h_parent = clip_depth(
            _interpolate_parent(parent_grid.ds["h"], child_grid.ds["h"]),
            child_grid.hmin,
        )
        aligned = align_grids(parent_grid, child_grid)

        for direction, sel in ROMS_EDGES.items():
            if not boundaries[direction]:
                continue
            edge_h = aligned.ds["h"].isel(**sel)
            (along,) = edge_h.dims
            interior = {along: slice(1, -1)}
            wet = aligned.ds["mask_rho"].isel(**sel).isel(interior) == 1
            assert wet.any(), f"{direction} edge has no wet points"
            np.testing.assert_allclose(
                edge_h.isel(interior).where(wet).values,
                h_parent.isel(**sel).isel(interior).where(wet).values,
                err_msg=f"{direction} edge was not blended into the parent",
            )

    def test_velocity_masks_follow_the_aligned_mask(self, coastal_child_grid):
        """`align_grids` re-derives `mask_u` and `mask_v` from the blended `mask_rho`.

        The blend changes `mask_rho` near the open edges of this pair. Stale velocity
        masks would be saved with the child grid and read by the child's own forcing.
        """
        expected = add_velocity_masks(coastal_child_grid.ds.copy())
        for name in ("mask_u", "mask_v"):
            xr.testing.assert_equal(coastal_child_grid.ds[name], expected[name])

    @pytest.mark.parametrize(
        "child_grid_fixture, parent_grid_fixture",
        [
            (
                "small_grid",
                "big_grid",
            ),
            ("small_grid_that_straddles0", "big_grid_that_straddles0"),
        ],
    )
    def test_plot(self, child_grid_fixture, parent_grid_fixture, request):
        """Test plot method."""
        child_grid = request.getfixturevalue(child_grid_fixture)
        parent_grid = request.getfixturevalue(parent_grid_fixture)

        child_grid.plot()
        with patch("matplotlib.pyplot.show"):
            plot_nesting(parent_grid, child_grid)
            plot_nesting(parent_grid, child_grid, with_dim_names=True)

    def test_save(self, child_grid_with_bgc, big_grid, tmp_path):
        """Test save methods."""
        for file_str in ["test_grid", "test_grid.nc"]:
            # Create a temporary filepath using the tmp_path fixture
            for filepath in [tmp_path / file_str, str(tmp_path / file_str)]:
                saved_filenames = child_grid_with_bgc.save(filepath)
                # Check if the .nc file was created
                filepath = Path(filepath).with_suffix(".nc")
                assert saved_filenames == [filepath]
                assert filepath.exists()
                # Clean up the .nc file
                filepath.unlink()

        for file_str in ["test_nesting", "test_nesting.nc"]:
            # Create a temporary filepath using the tmp_path fixture
            for filepath in [tmp_path / file_str, str(tmp_path / file_str)]:
                make_nesting_info(big_grid, child_grid_with_bgc, filepath)
                # saved_filenames = child_grid_with_bgc.save_nesting(filepath)
                # Check if the .nc file was created
                filepath = Path(filepath).with_suffix(".nc")
                # assert saved_filenames == [filepath]
                assert filepath.exists()
                # Clean up the .nc file
                filepath.unlink()

    def test_roundtrip_yaml(self, child_grid_with_bgc, tmp_path):
        """Test that creating a child Grid object, saving its parameters to yaml file,
        and re-opening yaml file creates the same object.
        """
        # Create a temporary filepath using the tmp_path fixture
        file_str = "test_yaml"
        for filepath in [
            tmp_path / file_str,
            str(tmp_path / file_str),
        ]:  # test for Path object and str
            child_grid_with_bgc.to_yaml(filepath)

            child_grid_from_file = Grid.from_yaml(filepath)

            assert child_grid_with_bgc == child_grid_from_file

            filepath = Path(filepath)
            filepath.unlink()

    ### NEED TO FINISH BUT TO_YAML FROM_YAML DOESN'T WORK FOR CHILD GRIDS (altered boundaries)
    def test_files_have_same_hash(self, child_grid_with_bgc, tmp_path):
        yaml_filepath = tmp_path / "test_yaml.yaml"
        grid_filepath1 = tmp_path / "grid_test1.nc"
        grid_filepath2 = tmp_path / "grid_test2.nc"

        child_grid_with_bgc.to_yaml(yaml_filepath)
        child_grid_with_bgc.save(grid_filepath1)

        child_grid_from_file = Grid.from_yaml(yaml_filepath)
        child_grid_from_file.save(grid_filepath2)

        hash1 = calculate_file_hash(grid_filepath1)
        hash2 = calculate_file_hash(grid_filepath2)
        assert hash1 == hash2, f"Hashes do not match: {hash1} != {hash2}"

        yaml_filepath.unlink()
        grid_filepath1.unlink()
        grid_filepath2.unlink()
