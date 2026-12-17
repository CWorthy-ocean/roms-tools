`Grid` can take its topography from your own CSV or NetCDF file of `lat`, `lon`, and `z` with `topography_source={"name": "custom", "path": ...}`; the `Grid` docstring lists the file rules.
* `Grid.plot_compare()` plots your data beside the grid's bathymetry, on the same map extent and color scale.
