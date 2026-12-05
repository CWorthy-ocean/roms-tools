from typing import Literal

R_EARTH = 6371315.0  # Earth radius in meters
MAXIMUM_GRID_SIZE = 25000  # in km
UPPER_BOUND_THETA_S = 10  # upper bound for surface vertical stretching parameter
UPPER_BOUND_THETA_B = 10  # upper bound for bottom vertical stretching parameter
NUM_TRACERS = 34  # Number of tracers (temperature, salinity, BGC tracers)
MAX_DISTINCT_COLORS = 20  # Based on tab20 colormap
UCLA_VTRANSFORM = 2  # UCLA-ROMS's only Vtransform (the default)
UCLA_VSTRETCHING = 4  # UCLA-ROMS's only Vstretching (the default)

Convention = Literal["ucla", "myroms"]
CONVENTIONS = ("ucla", "myroms")


def validate_convention(convention: str) -> None:
    """Raise if `convention` is not a supported ROMS convention."""
    if convention not in CONVENTIONS:
        raise ValueError("`convention` must be 'ucla' or 'myroms'.")
