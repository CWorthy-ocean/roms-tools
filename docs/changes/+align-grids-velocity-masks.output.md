`align_grids` now updates the child grid's `mask_u` and `mask_v` to match its blended `mask_rho`, so the saved child grid and the velocities in forcing made for it can change near the open boundaries.
* A child grid saved by an earlier version keeps its old velocity masks when read with `Grid(filename=...)`; rebuild it with `align_grids` or `Grid.from_yaml`.
