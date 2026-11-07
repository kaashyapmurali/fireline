"""Tests for the GRIDMET source on synthetic data (no network)."""

from __future__ import annotations

import io
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from scipy.io import netcdf_file

from fireline.data.sources import gridmet
from fireline.data.sources.gridmet import CHANNELS, GridField

CRS = "EPSG:32610"
H, W = 6, 5
META = {"crs": CRS, "transform": [375.0, 0.0, 600000.0, 0.0, -375.0, 4400000.0]}


def _linear_field(days: list[date], descending_lat: bool = True) -> GridField:
    """Field value = 100 * (lat - 39) + 10 * (lon + 123) + day offset, on a 1/24 degree grid around the fire."""
    lat = np.arange(40.5, 38.5, -1 / 24) if descending_lat else np.arange(38.5, 40.5, 1 / 24)
    lon = np.arange(-124.0, -121.0, 1 / 24)
    base = 100 * (lat[:, None] - 39) + 10 * (lon[None, :] + 123)
    data = np.stack([base + i for i in range(len(days))]).astype(np.float32)
    return GridField(days=tuple(days), lat=lat, lon=lon, data=data)


@pytest.mark.parametrize("descending", [True, False])
def test_regrid_projects_known_points(descending: bool) -> None:
    lon, lat = gridmet.fire_lonlat(CRS, META["transform"], H, W)
    field = _linear_field([date(2020, 8, 1), date(2020, 8, 2)], descending)
    out = gridmet.regrid(field, lon, lat)
    expected = 100 * (lat - 39) + 10 * (lon + 123)
    # bilinear interpolation reproduces a linear field exactly; day i adds i.
    np.testing.assert_allclose(out[0], expected, atol=2e-3)
    np.testing.assert_allclose(out[1], expected + 1, atol=2e-3)


def test_fire_lonlat_known_point() -> None:
    # Centre of UTM zone 10 at easting 500000 is lon -123.
    lon, _ = gridmet.fire_lonlat(CRS, [375.0, 0.0, 499812.5, 0.0, -375.0, 4400000.0], 2, 1)
    np.testing.assert_allclose(lon, -123.0, atol=1e-4)


def test_outside_grid_is_nan() -> None:
    lon, lat = gridmet.fire_lonlat(CRS, META["transform"], H, W)
    field = _linear_field([date(2020, 8, 1)])
    shifted = GridField(field.days, field.lat + 20.0, field.lon, field.data)  # grid far north of the fire
    assert np.isnan(gridmet.regrid(shifted, lon, lat)).all()


def test_missing_cell_propagates_nan_only_locally() -> None:
    lon, lat = gridmet.fire_lonlat(CRS, META["transform"], H, W)
    field = _linear_field([date(2020, 8, 1)])
    field.data[0, :, :] = np.nan
    assert np.isnan(gridmet.regrid(field, lon, lat)).all()


def _fake_fetch(requests: list[tuple[str, date, date]], drop: set[date] | None = None) -> gridmet.Fetcher:
    def fetch(channel: str, box: tuple[float, float, float, float], first: date, last: date) -> GridField:
        requests.append((channel, first, last))
        n = (last - first).days + 1
        days = [first + timedelta(days=i) for i in range(n) if first + timedelta(days=i) not in (drop or set())]
        field = _linear_field(days)
        # encode the calendar day into the value so the time rule can be checked: value += 1000 * c + day ordinal
        offset = np.array([d.toordinal() % 1000 for d in days], dtype=np.float32)[:, None, None]
        return GridField(field.days, field.lat, field.lon, field.data * 0 + offset)

    return fetch


def test_time_rule_day_t_uses_only_date_t() -> None:
    requests: list[tuple[str, date, date]] = []
    dates = ["2020-08-01", "2020-08-02", "2020-08-03"]
    values, coverage, _ = gridmet.extract_fire(META, dates, (H, W), _fake_fetch(requests))
    assert values.shape == (3, len(CHANNELS), H, W)
    for i, d in enumerate(dates):
        np.testing.assert_allclose(values[i], date.fromisoformat(d).toordinal() % 1000)
    # nothing after the last input day (no t+1 look-ahead) and nothing before the first
    assert all(first == date(2020, 8, 1) and last == date(2020, 8, 3) for _, first, last in requests)
    assert {c for c, _, _ in requests} == set(CHANNELS)
    np.testing.assert_array_equal(coverage, 1.0)


def test_missing_day_is_nan_with_zero_coverage() -> None:
    dates = ["2020-08-01", "2020-08-02", "2020-08-03"]
    values, coverage, _ = gridmet.extract_fire(META, dates, (H, W), _fake_fetch([], drop={date(2020, 8, 2)}))
    assert np.isnan(values[1]).all()
    assert coverage.tolist() == [1.0, 0.0, 1.0]


def test_refuses_years_outside_range() -> None:
    with pytest.raises(ValueError):
        gridmet.extract_fire(META, ["2022-01-05"], (H, W), _fake_fetch([]))
    calls: list[object] = []

    def never(*args: object) -> None:
        calls.append(args)
        raise AssertionError("nothing may be fetched for context days before 2018")

    values, coverage, _ = gridmet.extract_fire(META, ["2017-12-30", "2017-12-31"], (H, W), never)
    assert np.isnan(values).all() and not coverage.any() and calls == []  # late-2017 context days stay NaN
    with pytest.raises(SystemExit):
        gridmet.run(Path("."), [2022], Path("."), None, _fake_fetch([]))


def test_decode_ncss_handles_unsigned_fill_and_scale() -> None:
    buffer = io.BytesIO()
    nc = netcdf_file(buffer, "w")
    nc.createDimension("day", 2)
    nc.createDimension("lat", 2)
    nc.createDimension("lon", 3)
    day = nc.createVariable("day", "d", ("day",))
    day[:] = [44042.0, 44043.0]  # 2020-08-01, 2020-08-02
    lat = nc.createVariable("lat", "d", ("lat",))
    lat[:] = [40.0, 39.9]
    lon = nc.createVariable("lon", "d", ("lon",))
    lon[:] = [-121.0, -120.9, -120.8]
    var = nc.createVariable("daily_mean_vapor_pressure_deficit", "h", ("day", "lat", "lon"))
    raw = np.full((2, 2, 3), 150, dtype=np.int16)
    raw[0, 0, 0] = np.int16(-32768 + 5)  # unsigned 32773 -> 327.73 kPa style large value
    raw[1, 1, 2] = 32767  # fill
    var[:] = raw
    var.scale_factor = 0.01
    var.add_offset = 0.0
    nc.flush()
    payload = buffer.getvalue()
    nc.close()
    field = gridmet._decode_ncss(payload, "daily_mean_vapor_pressure_deficit")
    assert field.days == (date(2020, 8, 1), date(2020, 8, 2))
    assert np.isnan(field.data[1, 1, 2])
    assert field.data[0, 0, 1] == pytest.approx(1.5)
    assert field.data[0, 0, 0] == pytest.approx(327.73, rel=1e-4)


def test_run_writes_resumes_and_never_overwrites(tmp_path: Path) -> None:
    src = tmp_path / "wsts" / "2020"
    src.mkdir(parents=True)
    fire_hour = np.full((2, H, W), 255, dtype=np.uint8)
    np.savez(
        src / "fire_1.npz", meta=json.dumps(META), dates=np.array(["2020-08-01", "2020-08-02"]), fire_hour=fire_hour
    )
    out = tmp_path / "out"
    requests: list[tuple[str, date, date]] = []
    assert gridmet.run(tmp_path / "wsts", [2020], out, None, _fake_fetch(requests)) == ["fire_1"]
    n_requests = len(requests)
    assert gridmet.run(tmp_path / "wsts", [2020], out, None, _fake_fetch(requests)) == []  # resumable
    assert len(requests) == n_requests
    with np.load(out / "2020" / "fire_1.npz") as z:
        assert z["values"].dtype == np.float16
        assert tuple(z["channels"]) == CHANNELS
        assert z["coverage"].tolist() == [1.0, 1.0]
    with pytest.raises(FileExistsError):
        gridmet.write_fire(out / "2020" / "fire_1.npz", np.zeros((1, 4, 1, 1)), np.ones(1), ["2020-08-01"], {})


def test_decode_ncss_masks_float_packed_fill_values() -> None:
    buffer = io.BytesIO()
    nc = netcdf_file(buffer, "w")
    nc.createDimension("day", 1)
    nc.createDimension("lat", 1)
    nc.createDimension("lon", 3)
    day = nc.createVariable("day", "d", ("day",))
    day[:] = [44042.0]
    lat = nc.createVariable("lat", "d", ("lat",))
    lat[:] = [39.0]
    lon = nc.createVariable("lon", "d", ("lon",))
    lon[:] = [-122.0, -121.9, -121.8]
    fm = nc.createVariable("dead_fuel_moisture_100hr", "f", ("day", "lat", "lon"))
    fm[:] = [[[150.0, 32767.0, 183.0]]]  # as served: float32 storage, packed scale 0.1, fill 32767 (e.g. over ocean)
    fm._attributes.update(_FillValue=np.int16(32767), missing_value=np.int16(32767), scale_factor=0.1, add_offset=0.0)
    nc.flush()
    field = gridmet._decode_ncss(buffer.getvalue(), "dead_fuel_moisture_100hr")
    np.testing.assert_allclose(field.data[0, 0, [0, 2]], [15.0, 18.3], rtol=1e-6)
    assert np.isnan(field.data[0, 0, 1])  # not 3,276.7 %
