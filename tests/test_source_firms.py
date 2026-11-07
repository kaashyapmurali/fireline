"""Synthetic FIRMS grid, UTC cutoff, aggregation, archive availability and immutable-output checks."""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
from pyproj import Transformer

from fireline.data.sources.firms import (
    CHANNELS,
    Detection,
    archive_url,
    build_index,
    extract,
    parse_detection,
    point_pixels,
    query_points,
    save_result,
)

META = {"crs": "EPSG:32610", "transform": [375, 0, 500000, 0, -375, 4400000], "year": 2020}
DAY = "2020-09-01"


def detection(hhmm: str, *, row: int = 0, col: int = 0, sat: str = "snpp", frp: float = 10,
              day: str = DAY, confidence: str = "n") -> Detection:
    lon, lat = Transformer.from_crs(META["crs"], "EPSG:4326", always_xy=True).transform(
        500000 + (col + 0.5) * 375, 4400000 - (row + 0.5) * 375,
    )
    return Detection(lat, lon, datetime.fromisoformat(f"{day}T{hhmm}:00+00:00"), sat, frp, confidence)


def test_known_projected_points_containing_pixels() -> None:
    points = [detection("10:00", row=0, col=1), detection("10:00", row=1, col=0)]
    assert np.array_equal(point_pixels(META, [p.longitude for p in points], [p.latitude for p in points]),
                          [[0, 1], [1, 0]])
    out, _ = extract(META, [DAY], (2, 2), points, {DAY})
    assert np.array_equal(out[0, 2], [[0, 1], [1, 0]])
    assert out.dtype == np.float32


def test_aggregation_low_confidence_satellites_and_pass_grouping() -> None:
    points = [detection("09:00", frp=10), detection("09:01", frp=20),
              detection("09:50", sat="noaa20", frp=5), detection("21:00", frp=7),
              detection("23:00", frp=10000, confidence="l"), detection("10:00", col=3)]
    out, coverage = extract(META, [DAY], (2, 2), points + [points[0]], {DAY})
    assert out[0, 0, 0, 0] == pytest.approx(np.log1p(20))
    assert out[0, 1, 0, 0] == pytest.approx(np.log1p(42))
    assert out[0, 2, 0, 0] == 4  # exact repeated record removed
    assert out[0, 3, 0, 0] == 1
    assert out[0, 4, 0, 0] == 3  # adjacent minutes of one S-NPP pass count only once
    assert out[0, 5, 0, 0] == 21
    assert coverage.tolist() == [1]


def test_midnight_cutoff_and_no_lookahead() -> None:
    days = [DAY, "2020-09-02"]
    points = [detection("23:59", frp=1), detection("00:00", day=days[1], frp=999),
              detection("23:59", day="2020-08-31", frp=9999)]
    out, _ = extract(META, days, (1, 1), points, set(days))
    assert out[:, 2, 0, 0].tolist() == [1, 1]
    assert out[0, 0, 0, 0] == pytest.approx(np.log1p(1))
    assert out[0, 5, 0, 0] == pytest.approx(23 + 59 / 60)
    assert out[1, 5, 0, 0] == 0
    before, _ = extract(META, [DAY], (1, 1), points[:1], {DAY})
    assert np.array_equal(before, out[:1], equal_nan=True)


def test_missing_source_not_confused_with_zero_detections() -> None:
    days = [DAY, "2020-09-02"]
    out, coverage = extract(META, days, (2, 2), [], {DAY})
    assert np.all(out[0, :5] == 0)
    assert np.isnan(out[0, 5]).all()
    assert np.isnan(out[1]).all()
    assert coverage.tolist() == [1, 0]
    out, coverage = extract(META, ["2018-03-31"], (1, 1), [], {"2018-03-31"})
    assert np.isnan(out).all() and coverage[0] == 0
    out, coverage = extract(META, ["2017-12-29"], (1, 1), [], set())
    assert np.isnan(out).all() and coverage[0] == 0  # 2018 WSTS context; no earlier-year source fetch


def test_missing_frp_preserves_detection_and_time() -> None:
    out, _ = extract(META, [DAY], (1, 1), [detection("00:00", frp=float("nan"))], {DAY})
    assert np.isnan(out[0, :2]).all()
    assert out[0, 2, 0, 0] == 1
    assert out[0, 5, 0, 0] == 0


def test_reject_future_years_non_utc_bad_time_and_memory() -> None:
    with pytest.raises(ValueError, match="Only 2018"):
        extract(META, ["2022-01-01"], (1, 1), [], set())
    with pytest.raises(ValueError):
        archive_url(2022, "snpp")
    with pytest.raises(ValueError, match="timezone"):
        Detection(40, -120, datetime(2020, 1, 1), "snpp", 1)
    with pytest.raises(MemoryError):
        extract(META, [DAY], (2, 2), [], {DAY}, max_output_bytes=1)
    row = {"satellite": "N", "acq_date": DAY, "acq_time": "2400", "latitude": "40", "longitude": "-120",
           "frp": "1", "confidence": "n", "daynight": "D"}
    with pytest.raises(ValueError):
        parse_detection(row, "snpp")
    row["acq_time"] = "0015"
    assert parse_detection(row, "snpp").acquired == datetime(2020, 9, 1, 0, 15, tzinfo=UTC)
    with pytest.raises(ValueError, match="satellite"):
        parse_detection(row, "noaa20")


def test_disk_index_provenance_and_no_overwrite(tmp_path: Path) -> None:
    files = {}
    for satellite, code in [("snpp", "N"), ("noaa20", "N20")]:
        p = detection("09:00", sat=satellite)
        path = tmp_path / f"{satellite}.csv"
        path.write_text("latitude,longitude,acq_date,acq_time,satellite,confidence,version,frp,daynight\n"
                        f"{p.latitude},{p.longitude},{DAY},0900,{code},n,2,10,D\n")
        files[satellite] = path
    index = tmp_path / "points.sqlite"
    build_index(files, 2020, index)
    points, available, provenance = query_points(index, META, [DAY], (2, 2))
    assert len(points) == 2 and available == {DAY}
    assert len(provenance["sources"]) == 2
    assert all(len(s["sha256"]) == 64 and s["versions"] == ["2"] for s in provenance["sources"])
    with pytest.raises(FileExistsError):
        build_index(files, 2020, index)
    out, coverage = extract(META, [DAY], (2, 2), points, available)
    destination = tmp_path / "result.npz"
    save_result(destination, out, coverage, [DAY], META, provenance)
    before = destination.read_bytes()
    with pytest.raises(FileExistsError):
        save_result(destination, out, coverage, [DAY], META, provenance)
    assert destination.read_bytes() == before
    with np.load(destination) as data:
        assert data["channels"].dtype == np.float32
        assert tuple(data["channel_names"]) == CHANNELS


def test_only_one_satellite_has_no_two_source_coverage(tmp_path: Path) -> None:
    path = tmp_path / "snpp.csv"
    path.write_text("latitude,longitude,acq_date,acq_time,satellite,confidence,version,frp,daynight\n")
    index = tmp_path / "points.sqlite"
    build_index({"snpp": path}, 2020, index)
    _, available, _ = query_points(index, META, [DAY], (2, 2))
    assert available == set()
