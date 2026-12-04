Write inputs for myroms (the ROMS at https://www.myroms.org, often called Rutgers ROMS) with `convention="myroms"` in `Grid.save`, `InitialConditions`, `BoundaryForcing`, `SurfaceForcing`, `TidalForcing` and `RiverForcing`.
* Grids made for myroms load with `Grid(filename=...)`, including its vertical coordinate options `vtransform` (1 or 2) and `vstretching` (1 to 5).
* `Grid.save(..., convention="myroms")` adds the classic grid variables (`xl`, `el`, `dndx`, `dmde` and the psi-point variables) that myroms requires.
* Rivers are written as `LwSrc` sources by default, or as `LuvSrc` sources with `myroms_point_source="LuvSrc"`.
