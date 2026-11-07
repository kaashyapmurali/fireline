"""Synthetic HRRR grid, leakage, completeness and exclusive-output tests (no network)."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from fireline.data.sources.hrrr import (
    CHANNELS,
    Accumulator,
    Archive,
    Grid,
    Hour,
    Request,
    aligned_hour,
    bilinear,
    checked_day,
    crop_union,
    earth_wind,
    existing_matches,
    extract_aligned,
    fire_metadata,
    parse_index,
    publish,
    requests_for_day,
    run,
    target_centres,
    validate_time,
)

DAY = date(2020, 9, 7)
META = {"crs": "EPSG:32610", "transform": [375., 0., 500000., 0., -375., 5000000.]}


def hour(h: int, forecast: bool = False, **fields: float) -> Hour:
    start = datetime(2020, 9, 7, tzinfo=UTC)
    initialized = start + timedelta(hours=18 if forecast else h)
    valid = start + timedelta(days=int(forecast), hours=h)
    return Hour(initialized, valid, {k: np.full((2, 2), v, np.float32) for k, v in fields.items()})


def test_utc_request_windows_and_no_forbidden_year() -> None:
    analysis, forecast = requests_for_day(DAY, False), requests_for_day(DAY, True)
    assert len(analysis) == len(forecast) == 24
    assert analysis[-1].valid == datetime(2020, 9, 7, 23, tzinfo=UTC)
    assert forecast[0].lead == 6 and forecast[-1].lead == 29
    assert {r.initialized.hour for r in forecast} == {18}
    for flag, requests in ((False, analysis), (True, forecast)):
        for request in requests:
            validate_time(DAY, flag, request.initialized, request.valid)
    assert requests_for_day(date(2021, 12, 31), True) == []  # its valid times would fall in 2022
    assert len(requests_for_day(date(2020, 12, 31), True)) == 24  # 2021 (test year) is allowed for extraction
    with pytest.raises(ValueError):
        requests_for_day(date(2022, 1, 1), False)
    with pytest.raises(ValueError):
        checked_day("2017-12-31")
    with pytest.raises(ValueError):
        _ = Request(datetime(2021, 12, 31, 18, tzinfo=UTC), 6).url


@pytest.mark.parametrize("forecast,initialized,valid", [
    (False, datetime(2020, 9, 8, tzinfo=UTC), datetime(2020, 9, 8, tzinfo=UTC)),
    (True, datetime(2020, 9, 7, 19, tzinfo=UTC), datetime(2020, 9, 8, 1, tzinfo=UTC)),
    (True, datetime(2020, 9, 8, tzinfo=UTC), datetime(2020, 9, 8, 1, tzinfo=UTC)),
    (False, datetime(2020, 9, 7, 1), datetime(2020, 9, 7, 1)),
    (False, datetime(2020, 9, 7, tzinfo=UTC), datetime(2020, 9, 7, 1, tzinfo=UTC)),
])
def test_rejects_time_leak(forecast: bool, initialized: datetime, valid: datetime) -> None:
    with pytest.raises(ValueError):
        validate_time(DAY, forecast, initialized, valid)


def test_pixel_centres_and_known_projection() -> None:
    pyproj = pytest.importorskip("pyproj")
    x, y = target_centres(META, (2, 3))
    assert x[0, 0] == 500187.5 and y[0, 0] == 4999812.5
    # Central meridian -123 degrees at the equator is UTM zone10 (500000, 0).
    meta = {"crs": "EPSG:4326", "transform": [.01, 0., -123.005, 0., -.01, .005]}
    grid = Grid("EPSG:32610", 497000., -3000., 3000., 3000., (3, 3), False)
    row, col = grid.coordinates(meta, (1, 1))
    np.testing.assert_allclose(row, 1., atol=1e-8)
    np.testing.assert_allclose(col, 1., atol=1e-8)
    np.testing.assert_allclose(grid.sample(np.arange(9).reshape(3, 3), meta, (1, 1)), [[4.]], atol=1e-6)
    assert pyproj.CRS.from_epsg(32610).is_projected


def test_bilinear_linear_field_missing_and_outside() -> None:
    values = np.array([[0, 2, 4], [3, 5, 7], [6, 8, 10]], np.float32)
    result = bilinear(values, np.array([.5, 1., 2., -1.]), np.array([.5, 1., 2., 0.]))
    np.testing.assert_allclose(result[:3], [2.5, 5., 10.])
    assert np.isnan(result[3])
    values[0, 0] = np.nan
    assert np.isnan(bilinear(values, np.array([.5]), np.array([.5]))[0])
    assert bilinear(values, np.array([1.]), np.array([1.]))[0] == 5


def test_rotates_grid_winds_to_true_east_north() -> None:
    east, north = earth_wind(np.array([1., 1.]), np.array([0., 0.]), np.array([0., 90.]))
    np.testing.assert_allclose(east, [1., 0.], atol=1e-7)
    np.testing.assert_allclose(north, [0., -1.], atol=1e-7)


def test_regrids_and_crops_north_up_fire_without_row_flip() -> None:
    pytest.importorskip("pyproj")
    grid = Grid("EPSG:32610", 499000., 4998000., 1000., 1000., (6, 6), False)
    row, col = np.indices(grid.shape)
    values = (row*3+col*2).astype(np.float32)
    cropped, subgrid = crop_union(values, grid, [{"meta": META, "shape": (2, 2)}])
    request = requests_for_day(DAY, False)[0]
    result = aligned_hour(request, subgrid, {"gust": cropped}, META, (2, 2))
    np.testing.assert_allclose(result.fields["gust"], grid.sample(values, META, (2, 2)))
    assert result.fields["gust"][0, 0] > result.fields["gust"][1, 0]


def test_aggregates_paired_max_speed_and_late_afternoon_only() -> None:
    acc = Accumulator((2, 2))
    for h in range(24):
        acc.add(hour(h, u=h, v=-h, gust=1+h, rh=80-h, temperature=10+h), DAY, False)
    result = acc.result()
    np.testing.assert_allclose(result[:, 0, 0], [21., -21., np.hypot(23., 23.), 23., -23., 24., 57., 33.], rtol=1e-6)
    with pytest.raises(ValueError, match="Duplicate"):
        acc.add(hour(23), DAY, False)


def test_partial_hours_do_not_become_daily_extrema() -> None:
    acc = Accumulator((2, 2))
    for h in range(19, 24):
        acc.add(hour(h, u=3, v=4, gust=8, rh=25, temperature=30), DAY, False)
    result = acc.result()
    assert np.isfinite(result[:2]).all()
    assert np.isnan(result[2:]).all()
    missing = Accumulator((2, 2)).result()
    assert np.isnan(missing).all()


def test_per_pixel_missing_wind_does_not_change_other_fields() -> None:
    def run(missing: set[int]) -> np.ndarray:
        acc = Accumulator((2, 2))
        for h in range(24):
            item = hour(h, u=3, v=4, gust=8, rh=25, temperature=30)
            if h in missing:
                item.fields["u"][0, 0] = np.nan
            acc.add(item, DAY, False)
        return acc.result()

    tolerated = run({20})  # one missing hour: afternoon mean of 4 hours and 23-hour extrema
    assert np.isfinite(tolerated[:, 0, 0]).all()
    np.testing.assert_allclose(tolerated[:5, 0, 0], [3, 4, 5, 3, 4])
    too_many = run({19, 20, 21})  # afternoon has 2 of 5 (< 4) and the day 21 of 24 (< 22) wind hours
    assert np.isnan(too_many[:5, 0, 0]).all()
    assert np.isfinite(too_many[5:, 0, 0]).all() and np.isfinite(too_many[:, 1, 1]).all()


def test_extract_shape_dtype_and_coverage() -> None:
    def provider(day: date, forecast: bool) -> list[Hour]:
        assert day == DAY
        return [] if forecast else [hour(h, u=3, v=4, gust=8, rh=25, temperature=30) for h in range(24)]
    values, coverage = extract_aligned(META, [DAY.isoformat()], (2, 2), provider)
    assert values.shape == (1, len(CHANNELS), 2, 2)
    assert values.dtype == coverage.dtype == np.float32
    np.testing.assert_array_equal(coverage, [.5])
    assert np.isnan(values[:, 8:]).all()


def test_index_exact_levels_and_range_ends() -> None:
    text = ("1:0:d=2020090718:UGRD:80 m above ground:anl:\n"
            "2:100:d=2020090718:UGRD:10 m above ground:anl:\n"
            "3:300:d=2020090718:VGRD:10 m above ground:anl:\n"
            "4:500:d=2020090718:OTHER:surface:anl:\n")
    index = parse_index(text)
    assert index["u"].start == 100 and index["u"].end == 299
    assert index["v"].end == 499 and "gust" not in index


def test_metadata_exclusive_publish_and_resume(tmp_path: Path) -> None:
    path = tmp_path / "fire_a.npz"
    np.savez_compressed(path, meta=np.array(json.dumps(META)), dates=np.array(["2020-09-07"]),
                        fire_hour=np.full((1, 2, 2), 255, np.uint8))
    target = fire_metadata(path)
    assert target["shape"] == (2, 2)
    values = np.ones((1, len(CHANNELS), 2, 2), np.float32)
    out = tmp_path / "extra.npz"
    publish(out, values, target, [])
    assert existing_matches(out, target)
    with pytest.raises(FileExistsError):
        publish(out, values, target, [])
    target["dates"] = ["2020-09-08"]
    with pytest.raises(ValueError, match="identity"):
        existing_matches(out, target)
    assert not list(tmp_path.glob("*.tmp"))


def test_network_byte_and_work_caps_prevent_requests() -> None:
    import time
    with pytest.raises(TimeoutError):
        Archive(1000, time.monotonic()-1).fetch("https://invalid.invalid")
    with pytest.raises(RuntimeError, match="byte budget"):
        Archive(1, time.monotonic()+1).fetch("https://invalid.invalid")


def test_cli_forbidden_year_rejected_before_io(tmp_path: Path) -> None:
    args = argparse.Namespace(years=[2022], data=tmp_path)
    with pytest.raises(ValueError):
        run(args)


def test_archive_hours_ordered_threaded_and_missing_hours_are_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    import fireline.data.sources.hrrr as module

    requested: list[str] = []
    index = ("1:0:d=2020090700:UGRD:10 m above ground:anl:\n2:10:d=2020090700:VGRD:10 m above ground:anl:\n"
             "3:20:d=2020090700:END:surface:anl:\n")

    def fake_fetch(self: Archive, url: str, entry: object = None) -> bytes | None:
        requested.append(url)
        if "t05z" in url:
            return None  # missing index: that hour is absent, never replaced by another time
        return index.encode() if entry is None else b"x" * 10

    grid = Grid("EPSG:32610", 499000., 4998000., 1000., 1000., (6, 6), False)

    def fake_decode(payload: bytes, request: Request) -> tuple[np.ndarray, Grid]:
        return np.full((6, 6), request.valid.hour, np.float32), grid

    monkeypatch.setattr(Archive, "fetch", fake_fetch)
    monkeypatch.setattr(module, "decode", fake_decode)
    archive = Archive(10**9, time.monotonic() + 60, workers=4)
    seen = list(archive.hours(DAY, False, [{"meta": META, "shape": (2, 2)}]))
    assert [r.valid.hour for r, _, _ in seen] == list(range(24))
    assert seen[5][1] is None and seen[5][2] == {}
    assert all(u.startswith("https://noaa-hrrr-bdp-pds") and "20200907" in u for u in requested)
    assert archive.provenance[5]["status"] == "index-404"
    acc = Accumulator((2, 2))
    for request, g, fields in seen:
        acc.add(aligned_hour(request, g, fields, META, (2, 2)) if g else Hour(request.initialized, request.valid, {}),
                DAY, False)
    result = acc.result()
    assert np.isfinite(result[:2]).all()  # the afternoon window is complete
    assert np.isfinite(result[2:5]).all()  # one missing hour is tolerated (24 h wind extrema need 22 of 24 hours)
    assert np.isnan(result[5:]).all()  # gust, RH and temperature are not in this fake index at all


def test_mislabelled_message_is_skipped_and_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    import fireline.data.sources.hrrr as module

    index = ("1:0:d=2020090700:UGRD:10 m above ground:anl:\n2:10:d=2020090700:VGRD:10 m above ground:anl:\n"
             "3:20:d=2020090700:END:surface:anl:\n")
    monkeypatch.setattr(Archive, "fetch", lambda self, url, entry=None: index.encode() if entry is None else b"x" * 10)
    grid = Grid("EPSG:32610", 499000., 4998000., 1000., 1000., (6, 6), False)

    def fake_decode(payload: bytes, request: Request) -> tuple[np.ndarray, Grid]:
        if request.valid.hour == 3:  # like the 2018-03-11 03 UTC file, which holds the 02 UTC analysis
            raise module.TimestampMismatch("file holds the previous hour")
        return np.full((6, 6), request.valid.hour, np.float32), grid

    monkeypatch.setattr(module, "decode", fake_decode)
    archive = Archive(10**9, time.monotonic() + 60, workers=2)
    seen = list(archive.hours(DAY, False, [{"meta": META, "shape": (2, 2)}]))
    assert seen[3][2] == {} and archive.mismatches == 2  # u and v of that hour skipped, never used as hour 3
    assert archive.provenance[3]["fields"]["u"]["status"] == "timestamp-mismatch"
    assert all(fields for i, (_, _, fields) in enumerate(seen) if i != 3)


def test_coordinates_are_cached_and_identical() -> None:
    import fireline.data.sources.hrrr as module

    module._COORDINATES.clear()
    grid = Grid("EPSG:32610", 499000., 4998000., 1000., 1000., (6, 6), False)
    first = grid.coordinates(META, (2, 2))
    again = grid.coordinates(META, (2, 2))
    assert again is first and len(module._COORDINATES) == 1  # computed once per fire and grid
    other = Grid("EPSG:32610", 500000., 4998000., 1000., 1000., (6, 6), False).coordinates(META, (2, 2))
    assert not np.allclose(other[1], first[1]) and len(module._COORDINATES) == 2  # different crop, new entry


def test_bilinear_plan_matches_bilinear_including_missing_values() -> None:
    from fireline.data.sources.hrrr import bilinear, bilinear_apply, bilinear_plan

    rng = np.random.default_rng(3)
    values = rng.normal(size=(7, 9)).astype(np.float32)
    values[2, 3] = np.nan
    row = rng.uniform(-1, 7.5, size=(20, 15))
    col = rng.uniform(-1, 9.5, size=(20, 15))
    row[0, 0] = np.nan
    row[1, :3] = [6.0, 2.0, 2.5]  # exact last centre and points touching the missing value
    col[1, :3] = [8.0, 3.0, 3.0]
    plan = bilinear_plan(values.shape, row, col)
    np.testing.assert_array_equal(bilinear_apply(values, plan), bilinear(values, row, col))
    np.testing.assert_array_equal(bilinear_apply(values[:1], bilinear_plan((1, 9), row, col)),
                                  bilinear(values[:1], row, col))
