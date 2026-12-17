import logging
import re

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from roms_tools.datasets.custom_topography import (
    N_DUPLICATE_EXAMPLES,
    NODATA_MARKER,
    NODATA_MAX_POINTS,
    Z_MAX,
    Z_MIN,
    CustomTopographyDataset,
    ScatteredTopography,
    load_custom_topography,
)


def _write(tmp_path, df, name="topo.csv"):
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def _grid_df(lats, lons, shuffle=False):
    lon2d, lat2d = np.meshgrid(lons, lats)
    df = pd.DataFrame(
        {
            "lat": lat2d.ravel(),
            "lon": lon2d.ravel(),
            "z": -100.0 - lat2d.ravel() - 2 * lon2d.ravel() % 7,
        }
    )
    if shuffle:
        df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)
    return df


def _choose_whole_domain(data, buffer_points=1):
    """Choose the subdomain of gridded data that holds every cell."""
    lat, lon = data.ds["lat"].values, data.ds["lon"].values
    lon2d, lat2d = np.meshgrid(lon, lat)
    dims = ("eta_rho", "xi_rho")
    data.choose_subdomain(
        {
            "lat": xr.DataArray(lat2d, dims=dims),
            "lon": xr.DataArray(lon2d, dims=dims),
            "straddle": bool(lon.min() < 0),
        },
        buffer_points=buffer_points,
    )


def test_missing_column(tmp_path):
    df = pd.DataFrame({"lat": [0.0], "lon": [0.0], "depth": [-1.0]})
    with pytest.raises(ValueError, match=r"missing: \['z'\]"):
        load_custom_topography(_write(tmp_path, df))


def test_extra_columns_ignored(tmp_path, caplog):
    df = _grid_df([0.0, 1.0], [0.0, 1.0])
    with_extra = df.assign(uncertainty=5.0, source="survey")[
        ["uncertainty", "z", "lat", "source", "lon"]
    ]
    with caplog.at_level(logging.INFO):
        data = load_custom_topography(_write(tmp_path, with_extra, "extra.csv"))
    assert "ignoring all other columns: ['uncertainty', 'source']" in caplog.text
    expected = load_custom_topography(_write(tmp_path, df))
    xr.testing.assert_identical(data.ds, expected.ds)


def test_non_numeric(tmp_path):
    df = pd.DataFrame({"lat": [0.0, 1.0], "lon": [0.0, 1.0], "z": [-1.0, "deep"]})
    with pytest.raises(ValueError, match="'z' has 1 non-numeric values"):
        load_custom_topography(_write(tmp_path, df))


def test_nan_lat_dropped_then_nan_z_dropped_from_scattered(tmp_path, caplog):
    df = _grid_df([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    df.loc[0, "z"] = np.nan
    df.loc[4, "lat"] = np.nan  # written as a blank cell
    with caplog.at_level(logging.WARNING):
        data = load_custom_topography(_write(tmp_path, df))
    assert "Dropping 1 of 9 points" in caplog.text  # missing lat
    assert "Dropping 1 of 8 points" in caplog.text  # missing z, scattered
    assert isinstance(data, ScatteredTopography)
    assert data.z.size == 7


def test_nan_z_in_gridded_data_is_masked_for_filling(tmp_path, caplog):
    df = _grid_df([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    df.loc[4, "z"] = np.nan  # e.g. land marked as missing
    data = load_custom_topography(_write(tmp_path, df))
    assert isinstance(data, CustomTopographyDataset)
    with caplog.at_level(logging.WARNING):
        _choose_whole_domain(data)
    assert "1 of 9 cells" in caplog.text
    assert data.needs_lateral_fill
    assert int(data.ds["mask"].sum()) == 8
    assert int(data.ds["mask"].sel(lat=1.0, lon=1.0)) == 0


def test_complete_gridded_data_needs_no_fill(tmp_path):
    data = load_custom_topography(_write(tmp_path, _grid_df([0.0, 1.0], [0.0, 1.0])))
    _choose_whole_domain(data)
    assert not data.needs_lateral_fill
    assert "mask" not in data.ds


def test_all_nan(tmp_path):
    df = pd.DataFrame({"lat": [0.0, 1.0], "lon": [0.0, 1.0], "z": [np.nan, np.nan]})
    with pytest.raises(ValueError, match="no valid data points"):
        load_custom_topography(_write(tmp_path, df))


def test_infinite_value(tmp_path):
    df = _grid_df([0.0, 1.0], [0.0, 1.0])
    df.loc[0, "z"] = -np.inf
    with pytest.raises(ValueError, match="'z' has 1 infinite values"):
        load_custom_topography(_write(tmp_path, df))


def test_lat_out_of_range(tmp_path):
    df = pd.DataFrame({"lat": [0.0, 91.0], "lon": [0.0, 1.0], "z": [-1.0, -2.0]})
    with pytest.raises(ValueError, match="'lat' must be within"):
        load_custom_topography(_write(tmp_path, df))


def test_lon_out_of_range(tmp_path):
    df = pd.DataFrame({"lat": [0.0, 1.0], "lon": [0.0, 361.0], "z": [-1.0, -2.0]})
    with pytest.raises(ValueError, match="entirely in"):
        load_custom_topography(_write(tmp_path, df))


def test_lon_mixed_conventions(tmp_path):
    df = pd.DataFrame({"lat": [0.0, 1.0], "lon": [-10.0, 350.0], "z": [-1.0, -2.0]})
    with pytest.raises(ValueError, match="not a mix"):
        load_custom_topography(_write(tmp_path, df))


def test_z_no_negatives(tmp_path):
    df = pd.DataFrame({"lat": [0.0, 1.0], "lon": [0.0, 1.0], "z": [10.0, 2.0]})
    with pytest.raises(ValueError, match="no negative values"):
        load_custom_topography(_write(tmp_path, df))


def test_z_below_min(tmp_path):
    df = pd.DataFrame({"lat": [0.0, 1.0], "lon": [0.0, 1.0], "z": [Z_MIN - 1, 2.0]})
    with pytest.raises(ValueError, match="must be within"):
        load_custom_topography(_write(tmp_path, df))


def test_z_above_max(tmp_path):
    df = pd.DataFrame({"lat": [0.0, 1.0], "lon": [0.0, 1.0], "z": [-1.0, Z_MAX + 1]})
    with pytest.raises(ValueError, match="must be within"):
        load_custom_topography(_write(tmp_path, df))


@pytest.mark.parametrize("n_marker", [NODATA_MAX_POINTS + 1, 50])
def test_nodata_marker_rejected(tmp_path, n_marker):
    df = _grid_df(np.arange(10.0), np.arange(10.0))
    df.loc[: n_marker - 1, "z"] = NODATA_MARKER
    with pytest.raises(
        ValueError, match=rf"exactly -9999 at {n_marker} points.*different value"
    ):
        load_custom_topography(_write(tmp_path, df))


def test_few_nodata_marker_values_accepted(tmp_path):
    # A handful of real -9999 m depths (e.g. in a trench) is not a no-data marker.
    df = _grid_df(np.arange(10.0), np.arange(10.0))
    df.loc[: NODATA_MAX_POINTS - 1, "z"] = NODATA_MARKER
    data = load_custom_topography(_write(tmp_path, df))
    assert int((data.ds["z"] == NODATA_MARKER).sum()) == NODATA_MAX_POINTS


def test_gridded_repeated_pair_rejected_and_named(tmp_path):
    df = _grid_df([0.0, 1.0], [0.0, 1.0])
    df = pd.concat([df, df.iloc[[2]].assign(z=-50.0)], ignore_index=True)
    with pytest.raises(
        ValueError,
        match=r"1 \(lat, lon\) pairs appear more than once: "
        r"\(1\.0, 0\.0\) and \(1\.0, 0\.0\)\. Gridded data",
    ):
        load_custom_topography(_write(tmp_path, df))


def _write_as(tmp_path, lats, lons, fmt):
    """Write gridded data from ``_grid_df`` as a CSV or a NetCDF file."""
    if fmt == "csv":
        return _write(tmp_path, _grid_df(lats, lons))
    return _gridded_nc(tmp_path, np.asarray(lats), np.asarray(lons))


@pytest.mark.parametrize("fmt", ["csv", "nc"])
@pytest.mark.parametrize(
    ("lons", "seam"),
    [
        (np.arange(-180.0, 180.1, 30.0), r"\(0\.0, -180\.0\) and \(0\.0, 180\.0\)"),
        (np.arange(0.0, 360.1, 30.0), r"\(0\.0, 0\.0\) and \(0\.0, 360\.0\)"),
    ],
)
def test_global_both_seam_meridians_names_points(tmp_path, lons, seam, fmt):
    # A gridline-registered global file includes both seam meridians; the error
    # names the points as written in the file, before any convention switch.
    with pytest.raises(ValueError, match=rf"2 \(lat, lon\) pairs.*{seam}"):
        load_custom_topography(_write_as(tmp_path, [0.0, 1.0], lons, fmt))


@pytest.mark.parametrize("fmt", ["csv", "nc"])
def test_global_seam_error_lists_few_examples(tmp_path, fmt):
    lats = np.arange(10.0)
    path = _write_as(tmp_path, lats, np.arange(-180.0, 180.1, 30.0), fmt)
    with pytest.raises(ValueError, match=r"10 \(lat, lon\) pairs") as e:
        load_custom_topography(path)
    assert len(re.findall(r"\) and \(", str(e.value))) == N_DUPLICATE_EXAMPLES
    assert f"and {10 - N_DUPLICATE_EXAMPLES} more" in str(e.value)


def test_scattered_repeated_positions_averaged(tmp_path, caplog):
    # The point with a missing z comes first, so the repeated positions are matched
    # only if the ids stay aligned with the points after it is dropped.
    df = pd.DataFrame(
        {
            "lat": [3.0, 0.0, 0.0, 1.0, 2.0, 0.5],
            "lon": [3.0, 0.0, 0.0, 1.0, 0.0, 2.0],
            "z": [np.nan, -10.0, -20.0, -30.0, -40.0, -50.0],
        }
    )
    with caplog.at_level(logging.INFO):
        data = load_custom_topography(_write(tmp_path, df))
    assert isinstance(data, ScatteredTopography)
    assert "1 of 5 points" in caplog.text
    assert data.z.size == 4
    at_origin = (data.lat == 0.0) & (data.lon == 0.0)
    assert data.z[at_origin].tolist() == [-15.0]
    np.testing.assert_array_equal(np.sort(data.z), [-50.0, -40.0, -30.0, -15.0])


def test_list_path(tmp_path):
    path = _write(tmp_path, _grid_df([0.0, 1.0], [0.0, 1.0]))
    with pytest.raises(ValueError, match="single file"):
        load_custom_topography([path])


def test_gridded_shuffled(tmp_path):
    lats = np.array([10.0, 11.0, 12.5])
    lons = np.array([-5.0, -4.0, -3.0, -1.0])
    df = _grid_df(lats, lons, shuffle=True)
    data = load_custom_topography(_write(tmp_path, df))
    assert isinstance(data, CustomTopographyDataset)
    ds = data.ds
    np.testing.assert_array_equal(ds["lat"], lats)
    np.testing.assert_array_equal(ds["lon"], lons)
    row = df.iloc[3]
    assert (
        ds["z"].sel(lat=row["lat"], lon=row["lon"], method="nearest").item() == row["z"]
    )
    expected = _grid_df(lats, lons)["z"].to_numpy().reshape(3, 4)
    np.testing.assert_array_equal(ds["z"].values, expected)


def test_scattered_warns(tmp_path, caplog):
    df = _grid_df([0.0, 1.0, 2.0], [0.0, 1.0, 2.0]).iloc[:-1]
    with caplog.at_level(logging.WARNING):
        data = load_custom_topography(_write(tmp_path, df))
    assert isinstance(data, ScatteredTopography)
    assert data.lat.size == 8
    assert data.z.dtype == np.float64
    assert "do not form a complete regular lat/lon grid" in caplog.text


@pytest.mark.parametrize("fmt", ["csv", "nc"])
@pytest.mark.parametrize(
    ("lons", "expected"),
    [
        ([350.0, 355.0, 5.0, 10.0], [-10.0, -5.0, 5.0, 10.0]),
        ([170.0, 175.0, -175.0, -170.0], [170.0, 175.0, 185.0, 190.0]),
        ([0.0, 5.0, 10.0, 350.0, 355.0], [-10.0, -5.0, 0.0, 5.0, 10.0]),
        (np.arange(0.0, 360.0, 30.0), np.arange(0.0, 360.0, 30.0)),  # global
    ],
)
def test_seam_switch(tmp_path, lons, expected, fmt):
    data = load_custom_topography(_write_as(tmp_path, [0.0, 1.0], lons, fmt))
    np.testing.assert_array_equal(data.ds["lon"], expected)
    # Each column of z moves with its longitude.
    file_lons = np.asarray(lons, dtype=float)
    z_file = _grid_df([0.0, 1.0], file_lons)["z"].to_numpy().reshape(2, -1)
    cols = [np.flatnonzero(file_lons % 360 == e % 360)[0] for e in expected]
    np.testing.assert_array_equal(data.ds["z"].values, z_file[:, cols])


def test_single_latitude_rejected(tmp_path):
    df = pd.DataFrame({"lat": [60.0] * 5, "lon": np.arange(5.0), "z": [-10.0] * 5})
    with pytest.raises(ValueError, match="at least 2 of each"):
        load_custom_topography(_write(tmp_path, df))


def test_bom_and_trailing_delimiters(tmp_path):
    df = _grid_df(np.arange(60.0, 63.0), np.arange(-20.0, -17.0))
    lines = ["lat,lon,z"] + [f"{r.lat},{r.lon},{r.z}," for r in df.itertuples()]
    path = tmp_path / "excel.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    data = load_custom_topography(path)
    assert isinstance(data, CustomTopographyDataset)
    assert data.ds["z"].shape == (3, 3)


# --- NetCDF input ---


def _write_nc(tmp_path, ds, name="topo.nc"):
    path = tmp_path / name
    ds.to_netcdf(path)
    return path


def _gridded_nc(tmp_path, lats, lons, name="topo.nc"):
    z = _grid_df(lats, lons)["z"].to_numpy().reshape(len(lats), len(lons))
    ds = xr.Dataset({"z": (("lat", "lon"), z)}, coords={"lat": lats, "lon": lons})
    return _write_nc(tmp_path, ds, name)


LATS = np.array([10.0, 11.0, 12.5])
LONS = np.array([-5.0, -4.0, -3.0, -1.0])


def test_netcdf_gridded_matches_csv(tmp_path):
    from_nc = load_custom_topography(_gridded_nc(tmp_path, LATS, LONS))
    from_csv = load_custom_topography(_write(tmp_path, _grid_df(LATS, LONS)))
    assert isinstance(from_nc, CustomTopographyDataset)
    xr.testing.assert_equal(from_nc.ds, from_csv.ds)


def test_netcdf_descending_lat_and_transposed(tmp_path):
    z = _grid_df(LATS, LONS)["z"].to_numpy().reshape(3, 4)
    ds = xr.Dataset(
        {"z": (("lon", "lat"), z[::-1].T)},
        coords={"lat": LATS[::-1], "lon": LONS},
    )
    data = load_custom_topography(_write_nc(tmp_path, ds))
    expected = load_custom_topography(_write(tmp_path, _grid_df(LATS, LONS)))
    assert isinstance(data, CustomTopographyDataset)
    xr.testing.assert_equal(data.ds, expected.ds)


def test_netcdf_2d_lat_lon_is_gridded(tmp_path):
    lon2d, lat2d = np.meshgrid(LONS, LATS)
    z = _grid_df(LATS, LONS)["z"].to_numpy().reshape(3, 4)
    ds = xr.Dataset(
        {
            "z": (("y", "x"), z),
            "lat": (("y", "x"), lat2d),
            "lon": (("y", "x"), lon2d),
        }
    )
    data = load_custom_topography(_write_nc(tmp_path, ds))
    expected = load_custom_topography(_write(tmp_path, _grid_df(LATS, LONS)))
    assert isinstance(data, CustomTopographyDataset)
    xr.testing.assert_equal(data.ds, expected.ds)


def test_netcdf_points_scattered_warns(tmp_path, caplog):
    df = _grid_df([0.0, 1.0, 2.0], [0.0, 1.0, 2.0]).iloc[:-1]
    ds = xr.Dataset(
        {"z": ("point", df["z"].to_numpy())},
        coords={
            "lat": ("point", df["lat"].to_numpy()),
            "lon": ("point", df["lon"].to_numpy()),
        },
    )
    with caplog.at_level(logging.WARNING):
        data = load_custom_topography(_write_nc(tmp_path, ds))
    assert isinstance(data, ScatteredTopography)
    assert data.z.size == 8
    assert "do not form a complete regular lat/lon grid" in caplog.text


def test_netcdf_extra_variables_ignored(tmp_path):
    z = _grid_df(LATS, LONS)["z"].to_numpy().reshape(3, 4)
    ds = xr.Dataset(
        {
            "z": (("lat", "lon"), z),
            "crs": ((), 0, {"grid_mapping_name": "latitude_longitude"}),
            "other": (("lat", "lon"), np.full((3, 4), np.nan)),
        },
        coords={"lat": LATS, "lon": LONS},
    )
    data = load_custom_topography(_write_nc(tmp_path, ds))
    assert isinstance(data, CustomTopographyDataset)
    assert data.ds["z"].shape == (3, 4)


def test_netcdf_missing_variable(tmp_path):
    ds = xr.Dataset(
        {"depth": (("lat", "lon"), np.full((2, 2), -1.0))},
        coords={"lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    with pytest.raises(ValueError, match="has no variable"):
        load_custom_topography(_write_nc(tmp_path, ds))


def test_netcdf_extra_dimension(tmp_path):
    ds = xr.Dataset(
        {"z": (("time", "lat", "lon"), np.full((2, 2, 2), -1.0))},
        coords={"time": [0, 1], "lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    with pytest.raises(ValueError, match="must have exactly the dimensions"):
        load_custom_topography(_write_nc(tmp_path, ds))


def test_netcdf_non_numeric(tmp_path):
    ds = xr.Dataset(
        {"z": (("lat", "lon"), np.array([["a", "b"], ["c", "d"]]))},
        coords={"lat": [0.0, 1.0], "lon": [0.0, 1.0]},
    )
    with pytest.raises(ValueError, match="must be numeric"):
        load_custom_topography(_write_nc(tmp_path, ds))


@pytest.mark.parametrize("fill_value", [True, False])
def test_netcdf_nan_in_z_masked_for_filling(tmp_path, fill_value, caplog):
    z = np.full((2, 2), -5.0)
    z[0, 1] = np.nan
    ds = xr.Dataset(
        {"z": (("lat", "lon"), z)}, coords={"lat": [0.0, 1.0], "lon": [0.0, 1.0]}
    )
    encoding = {"z": {"_FillValue": -9999.0}} if fill_value else None
    path = tmp_path / "nan.nc"
    ds.to_netcdf(path, encoding=encoding)
    data = load_custom_topography(path)
    assert isinstance(data, CustomTopographyDataset)
    with caplog.at_level(logging.WARNING):
        _choose_whole_domain(data)
    assert "1 of 4 cells" in caplog.text
    assert data.needs_lateral_fill
    assert int(data.ds["mask"].sum()) == 3


def test_netcdf_lon_mixed_conventions(tmp_path):
    ds = xr.Dataset(
        {"z": (("lat", "lon"), np.full((2, 2), -5.0))},
        coords={"lat": [0.0, 1.0], "lon": [-10.0, 350.0]},
    )
    with pytest.raises(ValueError, match="not a mix"):
        load_custom_topography(_write_nc(tmp_path, ds))


def test_unsupported_extension(tmp_path):
    path = tmp_path / "topo.txt"
    _grid_df([0.0, 1.0], [0.0, 1.0]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="has extension '.txt'"):
        load_custom_topography(path)


def test_uppercase_extensions(tmp_path):
    csv = _write(tmp_path, _grid_df(LATS, LONS), "TOPO.CSV")
    nc = _gridded_nc(tmp_path, LATS, LONS, "TOPO.NC")
    for path in (csv, nc):
        assert isinstance(load_custom_topography(path), CustomTopographyDataset)


@pytest.mark.parametrize("content", ["", "lat,lon,z\n"])
def test_empty_csv(tmp_path, content):
    path = tmp_path / "empty.csv"
    path.write_text(content)
    with pytest.raises(ValueError, match="is empty|contains no valid data points"):
        load_custom_topography(path)


def test_netcdf_gridded_read_lazily(tmp_path):
    """Only the coordinates are read at load; z is read in the chosen subdomain."""
    lats, lons = np.arange(0.0, 20.0), np.arange(0.0, 30.0)
    data = load_custom_topography(_gridded_nc(tmp_path, lats, lons))
    assert isinstance(data, CustomTopographyDataset)
    assert not data.ds["z"].variable._in_memory
    lon2d, lat2d = np.meshgrid([10.0, 12.0], [5.0, 7.0])
    dims = ("eta_rho", "xi_rho")
    data.choose_subdomain(
        {
            "lat": xr.DataArray(lat2d, dims=dims),
            "lon": xr.DataArray(lon2d, dims=dims),
            "straddle": False,
        },
        buffer_points=1,
    )
    assert data.ds["z"].variable._in_memory
    assert data.ds["z"].shape == (5, 5)
    expected = _grid_df(lats, lons)["z"].to_numpy().reshape(20, 30)[4:9, 9:14]
    np.testing.assert_array_equal(data.ds["z"].values, expected)


def test_netcdf_gridded_other_dimension_names(tmp_path):
    z = _grid_df(LATS, LONS)["z"].to_numpy().reshape(3, 4)
    ds = xr.Dataset(
        {"z": (("y", "x"), z), "lat": ("y", LATS), "lon": ("x", LONS)},
    )
    data = load_custom_topography(_write_nc(tmp_path, ds))
    expected = load_custom_topography(_write(tmp_path, _grid_df(LATS, LONS)))
    xr.testing.assert_equal(data.ds, expected.ds)


@pytest.mark.parametrize(
    ("lats", "lons"),
    [
        ([0.0, 1.0, 1.0], [0.0, 1.0]),  # a repeated latitude row
        ([0.0, 1.0], [0.0, 1.0, 0.0, 2.0]),  # a repeated longitude column
        ([0.0, 0.0, 1.0], np.arange(-180.0, 180.1, 90.0)),  # both, and the seam
    ],
)
def test_netcdf_repeated_coordinates_error_matches_points(tmp_path, lats, lons):
    """The error for repeated 1-D coordinates names the points that CSV input does."""
    nc = _gridded_nc(tmp_path, np.asarray(lats), np.asarray(lons))
    csv = _write(tmp_path, _grid_df(lats, lons))
    with pytest.raises(ValueError, match="appear more than once") as from_nc:
        load_custom_topography(nc)
    with pytest.raises(ValueError, match="appear more than once") as from_csv:
        load_custom_topography(csv)
    assert str(from_nc.value).replace(str(nc), "FILE") == str(from_csv.value).replace(
        str(csv), "FILE"
    )


def test_netcdf_missing_coordinate_read_as_points(tmp_path, caplog):
    z = np.full((3, 2), -5.0)
    ds = xr.Dataset(
        {"z": (("lat", "lon"), z)},
        coords={"lat": [0.0, np.nan, 2.0], "lon": [0.0, 1.0]},
    )
    with caplog.at_level(logging.WARNING):
        data = load_custom_topography(_write_nc(tmp_path, ds))
    assert "Dropping 2 of 6 points" in caplog.text
    assert isinstance(data, CustomTopographyDataset)
    assert data.ds["z"].shape == (2, 2)


def test_netcdf_gridded_z_checked_in_subdomain(tmp_path):
    lats, lons = np.arange(10.0), np.arange(10.0)
    # A copy: pandas 3 returns a read-only view
    z = _grid_df(lats, lons)["z"].to_numpy(copy=True).reshape(10, 10)
    z[:3, :3] = NODATA_MARKER
    ds = xr.Dataset({"z": (("lat", "lon"), z)}, coords={"lat": lats, "lon": lons})
    data = load_custom_topography(_write_nc(tmp_path, ds))
    with pytest.raises(
        ValueError, match=r"exactly -9999 at 9 points in or around the grid domain"
    ):
        _choose_whole_domain(data)
