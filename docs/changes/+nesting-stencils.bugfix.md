Regenerate the nesting file of any nested run whose child boundary file holds NaN: roms-tools 2.6.0.1 through 5.4.0 could map child boundary points where ucla-roms has only parent land to interpolate from.
* Such points, mostly u- and v-points when the parent and child vertical grids differ, now take the parent indices of the nearest valid point on the same boundary.
* If no point on a child boundary is valid, `make_nesting_info` now raises an error naming the boundary.
