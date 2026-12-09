`Grid` can take its topography from your own CSV or NetCDF file with `topography_source={"name": "custom", "path": ...}`.
* A CSV needs a header row naming `lat`, `lon`, and `z`, and a NetCDF file variables with those names; `z` is negative below sea level and `lon` entirely in [-180, 180] or entirely in [0, 360].
* A complete regular lat/lon grid is processed like the named sources; other point sets are interpolated linearly, with warnings that this may be slow and inaccurate where points are sparse.
* A missing (NaN) `z`, such as land marked as missing, is filled from the surrounding cells in gridded data, with a warning that counts the water points depending on filled cells, and dropped from scattered points with a warning.
