"""Synthetic GLM checks: projection, UTC boundaries, censoring, gaps and packed CF data."""

from __future__ import annotations

from pathlib import Path

import h5netcdf
import numpy as np
import pytest
from pyproj import Transformer

from fireline.data.sources.glm import (
    CHANNELS,
    Budget,
    DayFlashes,
    _exclusive_npz,
    check_day,
    crop_conus,
    extract_features,
    load_day,
    observed_counts,
    read_lcfa,
    save_day,
)

META = {"crs": "EPSG:32610", "transform": [375, 0, 500000, 0, -375, 4200000]}
SHAPE = (5, 7)


def flashes(day: str, offsets: list[float], *, complete: bool = True, lon_offset: float = 0) -> DayFlashes:
    lon, lat = Transformer.from_crs(32610, 4326, always_xy=True).transform(500187.5, 4199812.5)
    start = np.datetime64(day, "ns")
    times = start + (np.array(offsets) * 1e9).astype("timedelta64[ns]")
    end = start + np.timedelta64(1, "D") if complete else start + np.timedelta64(1, "h")
    return DayFlashes(day, np.full(len(times), lon + lon_offset), np.full(len(times), lat), times,
                      [(str(start), str(end))], {"satellite": 17})


def test_known_pixel_and_halo_projection() -> None:
    day = flashes("2020-08-16", [3600])
    # Widely separated centres make the 4 km boundary unambiguous. The known flash is at pixel (0,0).
    shape = (5, 40)
    counts = observed_counts(META, shape, day)
    assert counts.dtype == np.float32
    assert counts[0, 0, 0] == 1
    assert counts[0, 0, 10] == 1  # 3.75 km
    assert counts[0, 0, 11] == 0  # 4.125 km
    assert counts[1, 0, 26] == 1  # 9.75 km
    assert counts[1, 0, 27] == 0
    # Flash outside the fire box still counts within the neighbourhood halo.
    shifted = {**META, "transform": [375, 0, 504000, 0, -375, 4200000]}
    assert observed_counts(shifted, (1, 1), day)[1, 0, 0] == 1


def test_utc_half_open_and_no_future_history() -> None:
    day = flashes("2020-08-16", [-1, 0, 86399.9, 86400, 86401])
    values, coverage = extract_features(META, [day.day], SHAPE, [day, flashes("2020-08-17", [1])])
    np.testing.assert_array_equal(values[0, 0], 2)
    np.testing.assert_array_equal(values[0, 2], 0)
    np.testing.assert_array_equal(coverage, 1)
    assert values.shape == (1, len(CHANNELS), *SHAPE)
    assert values.dtype == np.float32


def test_missing_not_zero_and_partial_not_extrapolated() -> None:
    source = flashes("2020-08-16", [3600], complete=False)
    values, coverage = extract_features(META, ["2020-08-16", "2020-08-17"], SHAPE, [source])
    assert np.isnan(values).all()
    assert coverage[0] == pytest.approx(1 / 24)
    assert coverage[1] == 0
    assert observed_counts(META, SHAPE, source)[0].max() == 1
    empty = flashes("2020-08-16", [])
    result, _ = extract_features(META, [empty.day], SHAPE, [empty])
    np.testing.assert_array_equal(result[0, :2], 0)
    assert np.isnan(result[0, 2]).all()  # No prehistory; absence is not a known age of 30.


def test_history_capped_and_missing_day_invalidates() -> None:
    dates = ["2020-08-16", "2020-08-17", "2020-08-18", "2020-08-19", "2020-08-20"]
    sources = [flashes(d, [1] if i == 0 else []) for i, d in enumerate(dates)]
    result, _ = extract_features(META, dates, SHAPE, sources, cap_days=2)
    np.testing.assert_array_equal(result[:, 2, 0, 0], [0, 1, 2, 2, 2])
    result, _ = extract_features(META, dates, SHAPE, [sources[0], sources[2], sources[3]])
    assert np.isnan(result[2:, 2]).all()
    sources[1] = flashes(dates[1], [], complete=False)
    result, _ = extract_features(META, dates, SHAPE, sources)
    assert np.isnan(result[1:, 2]).all()


def test_fully_observed_history_can_establish_cap() -> None:
    sources = [flashes("2020-08-16", []), flashes("2020-08-17", [])]
    result, _ = extract_features(META, ["2020-08-17"], SHAPE, sources, cap_days=2)
    np.testing.assert_array_equal(result[0, 2], 2)


def test_subsecond_granule_gaps_bridged_but_missing_granule_not() -> None:
    day = flashes("2020-08-16", [], complete=False)
    day.intervals = [("2020-08-16T00:00:00.0", "2020-08-16T12:00:00.0"), ("2020-08-16T12:00:01.0", "2020-08-17T00:00:00.0")]
    assert day.coverage == pytest.approx(1 - 0 / 86400, abs=2e-5)
    day.intervals = [("2020-08-16T00:00:00.0", "2020-08-16T12:00:00.0"), ("2020-08-16T12:00:20.0", "2020-08-17T00:00:00.0")]
    assert day.coverage < 0.9999


def test_overlap_intervals_do_not_fake_complete_day() -> None:
    source = flashes("2020-08-16", [], complete=False)
    source.intervals *= 24
    assert source.coverage == pytest.approx(1 / 24)


@pytest.mark.parametrize("day", ["2016-12-31", "2021-01-01", "2022-08-16"])
def test_forbid_out_of_scope_year(day: str) -> None:
    with pytest.raises(ValueError, match="Only 2018-2020"):
        check_day(day)
    with pytest.raises(ValueError):
        extract_features(META, [day], SHAPE, [])


def test_invalid_grid_order_and_memory_guard() -> None:
    with pytest.raises(ValueError, match="metre-based"):
        extract_features({**META, "crs": "EPSG:4326"}, ["2020-08-16"], SHAPE, [])
    with pytest.raises(ValueError, match="ascending"):
        extract_features(META, ["2020-08-16"], SHAPE,
                         [flashes("2020-08-16", []), flashes("2020-08-16", [])])
    with pytest.raises(MemoryError):
        extract_features(META, ["2020-08-16"], (10000, 10000), [])


def test_cache_roundtrip_and_no_overwrite(tmp_path: Path) -> None:
    original = flashes("2020-08-16", [0, 123])
    path = tmp_path / "day.npz"
    save_day(original, path)
    loaded = load_day(path)
    assert loaded.coverage == 1
    np.testing.assert_array_equal(original.times, loaded.times)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_day(original, path)
    assert path.read_bytes() == before
    with pytest.raises(FileExistsError):
        _exclusive_npz(path, changed=np.ones(1))


def test_crop_keeps_conus_only() -> None:
    day = flashes("2020-08-16", [0, 1])
    day.lon = np.array([-122.0, 10.0])
    day.energy_j = np.array([1.0, 2.0])
    cropped = crop_conus(day)
    assert len(cropped.lon) == 1 and cropped.energy_j is not None and cropped.times.shape == (1,)


def test_late_2017_dates_are_missing_not_errors() -> None:
    values, coverage = extract_features(META, ["2017-12-31", "2018-01-01"], SHAPE, [])
    assert np.isnan(values).all() and coverage.sum() == 0


def test_budget() -> None:
    budget = Budget(max_bytes=100)
    budget.check(100)
    with pytest.raises(RuntimeError, match="byte budget"):
        budget.check(1)
    with pytest.raises(TimeoutError):
        Budget(work_seconds=0).check()


def test_cf_unsigned_time_decode_quality_and_last_event(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.nc"
    with h5netcdf.File(path, "w") as f:
        f.dimensions = {"flash": 3}
        f.attrs.update(time_coverage_start="2020-08-16T00:00:00Z",
                       time_coverage_end="2020-08-16T00:00:20Z", platform_ID="G17")
        for name, data in (("flash_lat", [37, 37, 37]), ("flash_lon", [-122, -122, -122]),
                           ("flash_energy", [1, 2, 3]), ("flash_quality_flag", [0, 1, 0])):
            var = f.create_variable(name, ("flash",), dtype="f4")
            var[:] = data
        var = f.create_variable("flash_time_offset_of_last_event", ("flash",), dtype="i2")
        var.attrs.update(_Unsigned="true", scale_factor=0.001, add_offset=-5,
                         units="seconds since 2020-08-16 00:00:00.000")
        var[:] = np.array([40000, 10000, 5000], dtype=np.uint16).view(np.int16)
    source = read_lcfa(path.read_bytes())
    assert len(source.lon) == 2  # degraded flag excluded
    assert source.times[0] == np.datetime64("2020-08-16T00:00:35", "ns")
    assert source.times[1] == np.datetime64("2020-08-16T00:00:00", "ns")
    assert source.coverage == pytest.approx(20 / 86400)
