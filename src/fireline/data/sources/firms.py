"""FIRMS VIIRS 375 m detections, S-NPP + NOAA-20, on WSTS grids (2018–2021; 2021 = test year).

Run with ``uv run --group source-firms python -m fireline.data.sources.firms
--data datasets/processed/wsts --years 2020 --out datasets/extra/firms --fire fire_24332939``.
Public US country-year CSVs need no key. Downloaded science-quality archives are retrospective:
acquisition time obeys the UTC cutoff, but archive publication/latency is NOT operational availability.

CHANNELS, in order (no standardisation):
- log1p_max_frp: log(1 + maximum reported FRP / MW) across both satellites, per pixel/day.
- log1p_sum_frp: log(1 + sum reported FRP / MW); repeated views are NOT independent energy measurements.
- detection_count: number of unique point records, nominal/high confidence only.
- noaa20_fire_mask: 0/1, at least one nominal/high-confidence NOAA-20 point.
- detected_overpass_count: distinct detected passes per pixel, NOT number of clear-sky observations.
- latest_detection_hour: fractional UTC hours [0,24), NaN at pixels without detections.

No swath/cloud masks exist in these point files. ``coverage`` is per-day source-archive availability
(1 iff BOTH archives cover that date, else 0), NOT spatial clear-sky coverage. On unavailable days all
channels are NaN; on available days no detection gives zero except latest hour (NaN). A valid detection
with unknown/negative FRP makes its pixel's FRP channels NaN, without discarding its count/mask/time.
NOAA-20 starts 2018-04-01; before that we deliberately do not export incomplete two-satellite totals.
Some 2018 WSTS fires include late-2017 context dates: these remain NaN/coverage=0, without querying
or downloading earlier-year points. Any input date from 2022 onward is rejected (2021 is the test year: extract it only for
the final, once-only test evaluation).

A pass is inferred per satellite/day from sorted acquisition times: a gap >20 minutes starts another
pass. This is a local heuristic, not a granule/orbit identifier; grouping spans all points in the fire
bounding box, not each pixel separately. Rasterisation uses the containing pixel of the POINT CENTRE,
not the 187.5 m buffered rectangles used in WSTS creation. Thus exact WSTS mask equality is not expected.
Low confidence ('l') is dropped, matching FirePred.py's confidence != 'l' rule; only known 'n'/'h'
values are accepted (unknown codes fail). No fire-type filter: WSTS did not apply one either.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import signal
import sqlite3
import tempfile
import time
import urllib.request
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import FrameType
from typing import Any

import numpy as np
from affine import Affine
from pyproj import Transformer
from rasterio.warp import transform_bounds

from fireline.data.sources import publish_new

CHANNELS: tuple[str, ...] = (
    "log1p_max_frp", "log1p_sum_frp", "detection_count", "noaa20_fire_mask",
    "detected_overpass_count", "latest_detection_hour",
)
SATELLITES = ("snpp", "noaa20")
COUNTRY_BASE = "https://firms.modaps.eosdis.nasa.gov/data/country/"
FORMAT_VERSION = 1
MAX_OUTPUT_BYTES = 512 * 1024**2
ATTRIBUTION = {
    "provider": "NASA FIRMS / LANCE / Earthdata, VIIRS 375 m active fire, standard science-quality country archives",
    "products": ["VNP14IMG (S-NPP)", "VJ114IMG (NOAA-20 / JPSS-1)"],
    "citation": "Data provided by NASA FIRMS (https://earthdata.nasa.gov/firms). Record CSV version per file.",
    "terms": "https://www.earthdata.nasa.gov/data/tools/firms",
    "data_policy": "https://www.earthdata.nasa.gov/engage/open-data-services-software-policies/data-information-guidance",
    "disclaimer": "https://www.earthdata.nasa.gov/data/projects/lance/disclaimer",
    "limitations": "Not for protection of life/property; hotspots are detections, not burned area or cloud-free views.",
    "confidence_reference": (
        "https://github.com/SebastianGer/WildfireSpreadTSCreateDataset/"
        "blob/master/DataPreparation/satellites/FirePred.py"
    ),
}


def check_year(year: int) -> None:
    if year not in (2018, 2019, 2020, 2021):
        raise ValueError(f"Only 2018–2021 are allowed, got {year}.")


def archive_url(year: int, satellite: str) -> str:
    check_year(year)
    prefix = {"snpp": "viirs-snpp", "noaa20": "viirs-jpss1"}[satellite]
    return f"{COUNTRY_BASE}{prefix}_{year}_United_States.csv"


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class Detection:
    latitude: float
    longitude: float
    acquired: datetime  # timezone-aware, UTC
    satellite: str
    frp: float
    confidence: str = "n"
    daynight: str = "D"

    def __post_init__(self) -> None:
        check_year(self.acquired.year)
        if self.acquired.tzinfo is None or self.acquired.utcoffset() != timedelta(0):
            raise ValueError("Acquisition timestamps must be timezone-aware UTC.")
        if self.satellite not in SATELLITES or self.confidence not in ("l", "n", "h"):
            raise ValueError("Unknown satellite/confidence code.")
        if not (-90 <= self.latitude <= 90 and -180 <= self.longitude <= 180):
            raise ValueError("Invalid latitude/longitude.")
        if self.daynight not in ("D", "N"):
            raise ValueError("Unknown day/night code.")


def parse_detection(row: dict[str, str], expected_satellite: str) -> Detection:
    """Strict VIIRS CSV parsing; reject malformed times rather than rolling into another day."""
    satellite = {"N": "snpp", "SNPP": "snpp", "S-NPP": "snpp", "1": "noaa20", "N20": "noaa20", "NOAA-20": "noaa20"}.get(
        row["satellite"].upper()
    )
    if satellite != expected_satellite:
        raise ValueError("CSV satellite does not match the requested archive.")
    hhmm = row["acq_time"].strip()
    if not hhmm.isdigit() or len(hhmm) > 4:
        raise ValueError(f"Invalid acquisition HHMM: {hhmm}.")
    hour, minute = divmod(int(hhmm), 100)
    acquired = datetime.combine(date.fromisoformat(row["acq_date"]), datetime.min.time(), UTC)
    acquired = acquired.replace(hour=hour, minute=minute)
    return Detection(
        float(row["latitude"]), float(row["longitude"]), acquired, satellite,
        float(row["frp"]) if row["frp"].strip() else float("nan"),
        row["confidence"].lower(), row["daynight"].upper(),
    )


def read_grid(path: Path) -> tuple[dict[str, Any], list[str], tuple[int, int]]:
    """Read only metadata, dates and the small fire mask, never dynamic/static weather stacks."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        dates = [str(d) for d in data["dates"]]
        shape = tuple(data["fire_hour"].shape[-2:])
    check_year(int(meta["year"]))
    for value in dates:
        if date.fromisoformat(value).year > 2021:
            raise ValueError("Input dates from 2022 onward are forbidden.")
    return meta, dates, shape


def point_pixels(meta: dict[str, Any], longitude: Sequence[float], latitude: Sequence[float]) -> np.ndarray:
    """Return integer (row, column), flooring inverse AFFINE [a,b,c,d,e,f], not GDAL order."""
    transformer = Transformer.from_crs("EPSG:4326", meta["crs"], always_xy=True)
    x, y = transformer.transform(longitude, latitude)
    inverse = ~Affine(*meta["transform"])
    col = inverse.a * np.asarray(x) + inverse.b * np.asarray(y) + inverse.c
    row = inverse.d * np.asarray(x) + inverse.e * np.asarray(y) + inverse.f
    return np.stack([np.floor(row), np.floor(col)], axis=-1).astype(np.int64)


def extract(
    meta: dict[str, Any], dates: Sequence[str], shape: tuple[int, int], detections: Iterable[Detection],
    available_days: set[str], *, max_output_bytes: int = MAX_OUTPUT_BYTES,
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 (days, channels, H, W), archive-availability coverage (days,).

    ``available_days`` must be established by the caller from BOTH complete source archives; an empty
    list of points alone cannot establish availability. Only the exact UTC calendar day contributes.
    Caller can stream detections; retained records are restricted to requested dates and this grid.
    """
    if len(set(dates)) != len(dates) or min(shape) < 1:
        raise ValueError("Dates must be unique and shape positive.")
    for day in dates:
        if date.fromisoformat(day).year > 2021:
            raise ValueError("Only 2018–2021 source data are allowed; 2022 onward is forbidden.")
    if len(dates) * len(CHANNELS) * math.prod(shape) * 4 > max_output_bytes:
        raise MemoryError("Requested output exceeds memory cap; split the fire into date blocks.")
    out = np.full((len(dates), len(CHANNELS), *shape), np.nan, dtype=np.float32)
    coverage = np.zeros(len(dates), dtype=np.float32)
    grouped: dict[str, set[Detection]] = {d: set() for d in dates}
    for point in detections:
        day = point.acquired.date().isoformat()
        if day in grouped and point.confidence != "l":
            grouped[day].add(point)
    for index, day in enumerate(dates):
        if day not in available_days or day < "2018-04-01":
            continue
        coverage[index] = 1
        out[index, :5] = 0
        points = sorted(grouped[day], key=lambda p: (p.satellite, p.acquired, p.latitude, p.longitude))
        if not points:
            continue
        pixels = point_pixels(meta, [p.longitude for p in points], [p.latitude for p in points])
        height, width = shape
        valid = (pixels[:, 0] >= 0) & (pixels[:, 0] < height) & (pixels[:, 1] >= 0) & (pixels[:, 1] < width)
        passes: set[tuple[int, int, int]] = set()
        last_satellite, last_time, pass_id = None, None, -1
        invalid_frp: set[tuple[int, int]] = set()
        for p, (row, col), inside in zip(points, pixels, valid, strict=True):
            if not inside:
                continue
            if p.satellite != last_satellite or last_time is None or (p.acquired - last_time).total_seconds() > 1200:
                pass_id += 1
            last_satellite, last_time = p.satellite, p.acquired
            out[index, 2, row, col] += 1
            if p.satellite == "noaa20":
                out[index, 3, row, col] = 1
            passes.add((pass_id, int(row), int(col)))
            hour = p.acquired.hour + p.acquired.minute / 60 + p.acquired.second / 3600
            old = out[index, 5, row, col]
            out[index, 5, row, col] = hour if np.isnan(old) else max(old, hour)
            if math.isfinite(p.frp) and p.frp >= 0:
                out[index, 0, row, col] = max(out[index, 0, row, col], p.frp)
                out[index, 1, row, col] += p.frp
            else:
                invalid_frp.add((int(row), int(col)))
        for _, row, col in passes:
            out[index, 4, row, col] += 1
        np.log1p(out[index, :2], out=out[index, :2])
        for row, col in invalid_frp:
            out[index, :2, row, col] = np.nan
    return out, coverage


def download_archive(year: int, satellite: str, cache: Path, *, max_bytes: int = 150_000_000) -> Path:
    """One attempt, streaming and byte-capped; preserve complete files, never reuse partial downloads."""
    url = archive_url(year, satellite)
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / url.rsplit("/", 1)[-1]
    receipt = destination.with_suffix(".json")
    if destination.exists():
        if not receipt.exists() or json.loads(receipt.read_text())["sha256"] != sha256(destination):
            raise ValueError(f"Unverified existing archive {destination}; refusing overwrite.")
        return destination
    fd, temporary = tempfile.mkstemp(dir=cache, prefix=".firms-download-")
    try:
        count = 0
        with os.fdopen(fd, "wb") as handle, urllib.request.urlopen(url, timeout=60) as response:
            headers = dict(response.headers)
            while block := response.read(1024 * 1024):
                count += len(block)
                if count > max_bytes:
                    raise RuntimeError("Archive exceeds download byte cap.")
                handle.write(block)
        digest = sha256(Path(temporary))
        publish_new(temporary, destination)  # exclusive publication, never overwrites
        with receipt.open("x") as handle:
            json.dump({"url": url, "bytes": count, "sha256": digest, "headers": headers,
                       "retrieved_utc": datetime.now(UTC).isoformat()}, handle, indent=2)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return destination


def build_index(paths: dict[str, Path], year: int, destination: Path) -> None:
    """Stream country CSVs into a disk index, CONUS only, 5,000 rows per transaction batch.

    A completed index is immutable. Its metadata records content hashes, versions, observed time range,
    day/night counts and confidence counts (before filtering); SQLite stores only nominal/high points.
    """
    check_year(year)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=destination.parent, prefix=".firms-index-")
    os.close(fd)
    try:
        with sqlite3.connect(temporary) as connection:
            connection.execute("PRAGMA cache_size=-8192")
            connection.execute("CREATE TABLE points (day TEXT, lat REAL, lon REAL, utc TEXT, sat TEXT, frp REAL, dn TEXT)")
            provenance: list[dict[str, Any]] = []
            for satellite, path in paths.items():
                if satellite not in SATELLITES:
                    raise ValueError(satellite)
                info: dict[str, Any] = {
                    "file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size,
                    "url": archive_url(year, satellite), "satellite": satellite, "versions": [],
                    "min_acquired": None, "max_acquired": None, "confidence_counts": {}, "daynight_counts": {},
                }
                batch: list[tuple[Any, ...]] = []
                with path.open(newline="", encoding="utf-8-sig") as handle:
                    reader = csv.DictReader(handle)
                    required = {"latitude", "longitude", "acq_date", "acq_time", "satellite", "confidence",
                                "version", "frp", "daynight"}
                    if not required.issubset(reader.fieldnames or []):
                        raise ValueError(f"Not a FIRMS CSV: {path}.")
                    for row in reader:
                        point = parse_detection(row, satellite)
                        if point.acquired.year != year:
                            raise ValueError("Archive contains an unexpected year.")
                        utc = point.acquired.isoformat()
                        info["min_acquired"] = min(info["min_acquired"] or utc, utc)
                        info["max_acquired"] = max(info["max_acquired"] or utc, utc)
                        if row["version"] not in info["versions"]:
                            info["versions"].append(row["version"])
                        for key, value in [("confidence_counts", point.confidence), ("daynight_counts", point.daynight)]:
                            info[key][value] = info[key].get(value, 0) + 1
                        if point.confidence == "l" or not (24 <= point.latitude <= 50 and -125 <= point.longitude <= -66):
                            continue
                        batch.append((point.acquired.date().isoformat(), point.latitude, point.longitude,
                                      utc, satellite, point.frp, point.daynight))
                        if len(batch) == 5000:
                            connection.executemany("INSERT INTO points VALUES (?,?,?,?,?,?,?)", batch)
                            batch.clear()
                    connection.executemany("INSERT INTO points VALUES (?,?,?,?,?,?,?)", batch)
                provenance.append(info)
            connection.execute("CREATE INDEX day_location ON points (day, lat, lon)")
            connection.execute("CREATE TABLE metadata (json TEXT)")
            connection.execute("INSERT INTO metadata VALUES (?)", (json.dumps({
                "format_version": FORMAT_VERSION, "year": year, "sources": provenance,
                "availability": "Complete country-year files, not a sensor coverage guarantee",
            }),))
        publish_new(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


def query_points(
    index: Path, meta: dict[str, Any], dates: Sequence[str], shape: tuple[int, int],
) -> tuple[list[Detection], set[str], dict[str, Any]]:
    """Query one fire at a time; bbox is densified when converting projected bounds to WGS84."""
    affine = Affine(*meta["transform"])
    height, width = shape
    corners = [affine @ p for p in [(0, 0), (width, 0), (0, height), (width, height)]]
    x, y = zip(*corners, strict=True)
    west, south, east, north = transform_bounds(meta["crs"], "EPSG:4326", min(x), min(y), max(x), max(y), densify_pts=21)
    if not (west >= -125 and east <= -66 and south >= 24 and north <= 50):
        raise ValueError("Fire grid extends beyond supported CONUS bounds; coverage would be incomplete.")
    points: list[Detection] = []
    with sqlite3.connect(f"file:{index.resolve()}?mode=ro", uri=True) as connection:
        provenance = json.loads(connection.execute("SELECT json FROM metadata").fetchone()[0])
        if provenance["format_version"] != FORMAT_VERSION:
            raise ValueError("Incompatible source index version.")
        for day in dates:
            if date.fromisoformat(day).year < 2018:
                continue  # preserve WSTS context positions as missing, never query earlier-year points
            check_year(date.fromisoformat(day).year)
            if date.fromisoformat(day).year != provenance["year"]:
                raise ValueError("Index and fire dates have different years.")
            rows = connection.execute(
                "SELECT lat,lon,utc,sat,frp,dn FROM points WHERE day=? AND lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?",
                (day, south, north, west, east),
            )
            points.extend(Detection(lat, lon, datetime.fromisoformat(utc), sat,
                                    float(frp) if frp is not None else float("nan"), daynight=dn)
                          for lat, lon, utc, sat, frp, dn in rows)
    satellites = {s["satellite"] for s in provenance["sources"]}
    available = {d for d in dates if d >= "2018-04-01"} if satellites == set(SATELLITES) else set()
    return points, available, provenance


def save_result(
    path: Path, channels: np.ndarray, coverage: np.ndarray, dates: Sequence[str], meta: dict[str, Any],
    provenance: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".npz", prefix=".firms-result-")
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, channels=channels, coverage=coverage, dates=np.asarray(dates),
                                channel_names=np.asarray(CHANNELS), meta=np.array(json.dumps(meta)),
                                provenance=np.array(json.dumps(provenance)))
        publish_new(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _budget_exhausted(signum: int, frame: FrameType | None) -> None:
    raise TimeoutError("Shared extraction work budget exhausted (including downloads/indexing).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--years", nargs="+", type=int, choices=(2018, 2019, 2020, 2021), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fire", nargs="+")
    parser.add_argument("--cache", type=Path, help="Default: OUT/.cache; source archives + immutable SQLite indices.")
    parser.add_argument("--work-seconds", type=float, default=3600)
    args = parser.parse_args()
    if args.work_seconds <= 0:
        parser.error("--work-seconds must be positive")
    start = time.monotonic()
    signal.signal(signal.SIGALRM, _budget_exhausted)
    signal.setitimer(signal.ITIMER_REAL, args.work_seconds)
    cache = args.cache or args.out / ".cache"
    for year in args.years:
        paths = sorted((args.data / str(year)).glob("*.npz"))
        if args.fire:
            paths = [p for p in paths if p.stem in args.fire]
            missing = set(args.fire) - {p.stem for p in paths}
            if missing:
                parser.error(f"Requested fires not present in {year}: {sorted(missing)}")
        if not paths:
            parser.error(f"No fires for {year}")
        index = cache / f"firms-{year}-v{FORMAT_VERSION}.sqlite"
        if not index.exists():
            archives = {sat: download_archive(year, sat, cache) for sat in SATELLITES}
            build_index(archives, year, index)
        for path in paths:
            if time.monotonic() - start > args.work_seconds:
                raise TimeoutError("Shared extraction work budget exhausted.")
            meta, dates, shape = read_grid(path)
            points, available, provenance = query_points(index, meta, dates, shape)
            provenance.update({"attribution": ATTRIBUTION, "time_rule": "UTC acquisition day t only; no future points",
                               "coverage_semantics": "Both country-year archives available, NOT clear-sky pixel coverage",
                               "rasterisation": "point-centre containing pixel (no WSTS buffer)",
                               "passes": "per-satellite local acquisition gaps >20 min", "confidence": "n/h only",
                               "input_sha256": sha256(path)})
            destination = args.out / str(year) / path.name
            if destination.exists():
                with np.load(destination, allow_pickle=False) as old:
                    if (json.loads(str(old["provenance"])) != provenance or list(old["dates"]) != dates
                            or tuple(old["channel_names"]) != CHANNELS
                            or old["channels"].shape != (len(dates), len(CHANNELS), *shape)
                            or old["coverage"].shape != (len(dates),)):
                        raise FileExistsError(f"Existing output differs; refusing overwrite: {destination}")
                print(f"Verified existing: {destination}", flush=True)
                continue
            channels, coverage = extract(meta, dates, shape, points, available)
            save_result(destination, channels, coverage, dates, meta, provenance)
            print(f"Saved {destination}: {len(points)} points, {coverage.sum():g}/{len(dates)} archive-days", flush=True)
            del channels, points
    signal.setitimer(signal.ITIMER_REAL, 0)


if __name__ == "__main__":
    main()
