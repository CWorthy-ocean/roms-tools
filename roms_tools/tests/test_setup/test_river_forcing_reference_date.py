"""Tests that RiverForcing records its model reference date as a global attribute."""

from datetime import datetime
from pathlib import Path
from typing import Literal

import pytest
import xarray as xr

from roms_tools import Grid, RiverForcing

MODEL_REFERENCE_DATE = datetime(1995, 6, 15, 12)


@pytest.fixture(scope="module")
def grid() -> Grid:
    return Grid(
        nx=18, ny=18, size_x=800, size_y=800, center_lon=-18, center_lat=65, rot=20, N=3
    )


@pytest.mark.parametrize(
    ("convert_to_climatology", "convention", "indices"),
    [
        ("always", "ucla", None),
        ("never", "ucla", None),
        (
            "never",
            "myroms",
            {"Lagarfljot": [(9, 13), (10, 13)], "Svarta": [(12, 8), (12, 9)]},
        ),
    ],
)
def test_model_reference_date_attr(
    grid: Grid,
    tmp_path: Path,
    convert_to_climatology: str,
    convention: Literal["ucla", "myroms"],
    indices: dict | None,
) -> None:
    """The attribute survives construction, save() and the YAML round trip."""
    river_forcing = RiverForcing(
        grid=grid,
        start_time=datetime(1998, 1, 1),
        end_time=datetime(1998, 3, 1),
        model_reference_date=MODEL_REFERENCE_DATE,
        convert_to_climatology=convert_to_climatology,
        convention=convention,
        indices=indices,
    )
    expected = str(MODEL_REFERENCE_DATE)
    assert expected == "1995-06-15 12:00:00"
    assert river_forcing.climatology == (convert_to_climatology == "always")
    assert river_forcing.ds.attrs["model_reference_date"] == expected

    river_forcing.save(tmp_path / "rivers.nc")
    with xr.open_dataset(tmp_path / "rivers.nc", decode_times=False) as ds_saved:
        assert ds_saved.attrs["model_reference_date"] == expected

    yaml_path = tmp_path / "rivers.yaml"
    river_forcing.to_yaml(yaml_path)
    river_forcing_from_yaml = RiverForcing.from_yaml(yaml_path)
    assert river_forcing_from_yaml.ds.attrs["model_reference_date"] == expected
