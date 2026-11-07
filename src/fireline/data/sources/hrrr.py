"""NOAA HRRR 3 km hourly weather, aligned to WSTS pixel centres (2018–2021; 2021 = test year).

Install with ``uv sync --group source-hrrr``. ecCodes + explicit eccodeslib supply
native macOS arm64 wheels; no Homebrew/system GRIB installation is needed.

Each input day has eight analysis channels and eight next-day forecast channels.
Afternoon means use 19:00–23:00 UTC, inclusive (12–16 PDT / 15–19 EDT), deliberately
truncated at the UTC date boundary. Other aggregates use all 24 hourly valid times.
Forecasts use ONLY the input day's 18 UTC cycle, leads 6–29. Pre-HRRRv3 cycles
(July 2018 and earlier) often stop at 18 h: unavailable hours remain missing, never
substituted with a later issue. Every aggregate requires all its prescribed hours;
partial days do not silently produce biased extrema or means. Coverage is the
fraction of finite channel-pixels, not the fraction of source hours downloaded.

Winds are rotated from HRRR grid-relative to true east/north BEFORE bilinear
interpolation; extrema are calculated AFTER interpolation. Values retain physical
units, no normalization: u/v/speed/gust m/s, RH percent, temperature degrees C.
NaNs denote absent hours, absent fields, missing grid values, or outside-domain
pixels. Interpolation does not turn 3 km weather into 375 m observations. Analyses
are retrospective f00 products, not a reconstruction of actual release latency.

CLI is day-major: one range fetch per (cycle, lead, field), shared by all active
fires, decoded one message at a time and cropped to the union of their boxes.
Outputs are disk-backed until finalized; no full WSTS dynamic arrays are loaded.
Only HTTP 404 is treated as absent. Transient network errors get at most 3 attempts per request, each
printed and counted; anything else aborts. Exclusive publication and identity checks support safe resume.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from fireline.data.sources import publish_new

BASE_URL = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
STORED_DTYPE = np.dtype(np.float16)  # stored values; extraction computes in float32
VERSION = "hrrr-utc-v1"
AGGREGATES = (
    "afternoon_u", "afternoon_v", "max_speed", "max_speed_u", "max_speed_v",
    "max_gust", "min_rh", "max_temperature",
)
# Eight aggregates per source: max-speed u/v are paired at the SAME hour, earliest tie wins.
CHANNELS: tuple[str, ...] = tuple(f"{source}_{name}" for source in ("analysis", "forecast") for name in AGGREGATES)
UNITS: tuple[str, ...] = ("m/s", "m/s", "m/s", "m/s", "m/s", "m/s", "%", "degC") * 2
FIELDS: dict[str, tuple[str, str]] = {
    "u": ("UGRD", "10 m above ground"), "v": ("VGRD", "10 m above ground"),
    "gust": ("GUST", "surface"), "temperature": ("TMP", "2 m above ground"),
    "rh": ("RH", "2 m above ground"),
}
AFTERNOON = tuple(range(19, 24))
MAX_ARRAY_BYTES = 900_000_000
MAX_ATTEMPTS = 3  # per request; transient network errors only, each retry printed and counted


FIRST_DAY = date(2018, 1, 1)  # WSTS 2018 fires start a few context days in late 2017: those days stay NaN


def in_period(value: str | date) -> bool:
    """False for context days before 2018 (left NaN, nothing downloaded); raises for days after 2021."""
    day = date.fromisoformat(value) if isinstance(value, str) else value
    if day.year > 2021:
        raise ValueError(f"Only 2018–2021 are allowed: {day}")
    return day >= FIRST_DAY


def checked_day(value: str | date) -> date:
    day = date.fromisoformat(value) if isinstance(value, str) else value
    if not 2018 <= day.year <= 2021:  # 2021 = the test year, extracted only for the final once-only evaluation
        raise ValueError(f"Only 2018–2021 are allowed: {day}")
    return day


@dataclass(frozen=True)
class Request:
    initialized: datetime
    lead: int

    @property
    def valid(self) -> datetime:
        return self.initialized + timedelta(hours=self.lead)

    @property
    def url(self) -> str:
        checked_day(self.initialized.date())
        checked_day(self.valid.date())
        return (f"{BASE_URL}/hrrr.{self.initialized:%Y%m%d}/conus/"
                f"hrrr.t{self.initialized:%H}z.wrfsfcf{self.lead:02d}.grib2")


def requests_for_day(day: date, forecast: bool) -> list[Request]:
    checked_day(day)
    start = datetime.combine(day, datetime.min.time(), UTC)
    if forecast:
        # Do not even query a URL with a valid time after 2021.
        if (day + timedelta(days=1)).year > 2021:
            return []
        return [Request(start + timedelta(hours=18), h) for h in range(6, 30)]
    return [Request(start + timedelta(hours=h), 0) for h in range(24)]


def validate_time(day: date, forecast: bool, initialized: datetime, valid: datetime) -> None:
    """Reject wrong issue/valid times, including midnight analysis look-ahead."""
    checked_day(day)
    checked_day(initialized.date())
    checked_day(valid.date())
    if initialized.tzinfo != UTC or valid.tzinfo != UTC:
        raise ValueError("HRRR timestamps must be explicit UTC")
    start = datetime.combine(day, datetime.min.time(), UTC)
    target = start + timedelta(days=int(forecast))
    if not target <= valid < target + timedelta(days=1):
        raise ValueError("Valid time is outside the permitted UTC day")
    if valid.minute or valid.second or valid.microsecond or initialized > valid:
        raise ValueError("Expected an hourly valid time and nonnegative lead")
    if forecast:
        if initialized > start + timedelta(hours=18):
            raise ValueError("Forecast initialized after input day 18 UTC")
    elif initialized != valid:
        raise ValueError("Analysis requires f00 at its valid time")


@dataclass(frozen=True)
class IndexEntry:
    start: int
    end: int
    description: str


def parse_index(text: str) -> dict[str, IndexEntry]:
    """Use the NEXT record's offset, not a fixed message size, for inclusive ranges."""
    rows = [line.split(":") for line in text.splitlines() if line.strip()]
    result = {}
    for i, row in enumerate(rows[:-1]):
        for name, (element, level) in FIELDS.items():
            if row[3:5] == [element, level]:
                start, end = int(row[1]), int(rows[i + 1][1]) - 1
                if start < 0 or end < start or name in result:
                    raise ValueError("Malformed or ambiguous HRRR index")
                result[name] = IndexEntry(start, end, ":".join(row[2:]))
    return result


def target_centres(meta: dict[str, Any], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Affine [a,b,c,d,e,f], not GDAL's alternate [c,a,b,f,d,e] convention."""
    a, b, c, d, e, f = meta["transform"]
    row, col = np.indices(shape, dtype=np.float64)
    return a * (col + .5) + b * (row + .5) + c, d * (col + .5) + e * (row + .5) + f


_COORDINATES: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
_COORDINATE_CACHE_SIZE = 256


@dataclass
class Grid:
    crs: str
    x0: float  # centre of first pixel, x increases with column
    y0: float  # centre of first pixel, y increases with row
    dx: float
    dy: float
    shape: tuple[int, int]
    grid_winds: bool = True

    def coordinates(self, meta: dict[str, Any], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """Fractional HRRR (row, col) of every target pixel centre; cached, since a fire's grid and the day's union
        crop do not change between hours (recomputing it per fire and hour dominated run time on busy days)."""
        key = (self.crs, self.x0, self.y0, self.dx, self.dy, tuple(self.shape), meta["crs"],
               tuple(meta["transform"]), tuple(shape))  # fmt: skip
        cached = _COORDINATES.get(key)
        if cached is None:
            from pyproj import Transformer
            x, y = target_centres(meta, shape)
            x, y = Transformer.from_crs(meta["crs"], self.crs, always_xy=True).transform(x, y)
            cached = ((np.asarray(y) - self.y0) / self.dy, (np.asarray(x) - self.x0) / self.dx)
            if len(_COORDINATES) >= _COORDINATE_CACHE_SIZE:
                _COORDINATES.clear()  # bounded memory: busy dates have about 100 fires
            _COORDINATES[key] = cached
        return cached

    def plan(self, meta: dict[str, Any], shape: tuple[int, int]) -> tuple:
        """Cached ``bilinear_plan`` for this grid (source shape ``self.shape``) and a fire's target grid."""
        key = ("plan", self.crs, self.x0, self.y0, self.dx, self.dy, tuple(self.shape), meta["crs"],
               tuple(meta["transform"]), tuple(shape))  # fmt: skip
        cached = _COORDINATES.get(key)
        if cached is None:
            cached = bilinear_plan(tuple(self.shape), *self.coordinates(meta, shape))
            if len(_COORDINATES) >= _COORDINATE_CACHE_SIZE:
                _COORDINATES.clear()
            _COORDINATES[key] = cached
        return cached

    def sample(self, values: np.ndarray, meta: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
        return bilinear(values, *self.coordinates(meta, shape))


def bilinear(values: np.ndarray, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    """Strict missing-data propagation; no extrapolation outside source pixel centres."""
    h, w = values.shape
    if h < 2 or w < 2:
        return np.full(row.shape, np.nan, np.float32)
    valid = np.isfinite(row) & np.isfinite(col) & (row >= 0) & (col >= 0) & (row <= h - 1) & (col <= w - 1)
    r = np.clip(np.floor(np.nan_to_num(row)), 0, h - 2).astype(int)
    c = np.clip(np.floor(np.nan_to_num(col)), 0, w - 2).astype(int)
    dr, dc = row - r, col - c
    out = np.zeros(row.shape, np.float32)
    for rr, cc, weight in ((r, c, (1-dr)*(1-dc)), (r+1, c, dr*(1-dc)),
                           (r, c+1, (1-dr)*dc), (r+1, c+1, dr*dc)):
        value = values[rr, cc]
        # A zero-weight neighbour is irrelevant, including at the grid's last centre.
        valid &= np.isfinite(value) | (weight == 0)
        out += np.where(weight == 0, 0, value * weight).astype(np.float32)
    return np.where(valid, out, np.nan).astype(np.float32)


def bilinear_plan(source_shape: tuple[int, int], row: np.ndarray, col: np.ndarray) -> tuple:
    """Precomputed neighbour indices and weights for ``bilinear`` (same validity rules), reusable for every hour."""
    h, w = source_shape
    if h < 2 or w < 2:
        return (np.zeros(row.shape, bool), [])
    valid = np.isfinite(row) & np.isfinite(col) & (row >= 0) & (col >= 0) & (row <= h - 1) & (col <= w - 1)
    r = np.clip(np.floor(np.nan_to_num(row)), 0, h - 2).astype(int)
    c = np.clip(np.floor(np.nan_to_num(col)), 0, w - 2).astype(int)
    dr, dc = row - r, col - c
    corners = [(np.ravel_multi_index((rr, cc), (h, w)), weight) for rr, cc, weight in (
        (r, c, (1-dr)*(1-dc)), (r+1, c, dr*(1-dc)), (r, c+1, (1-dr)*dc), (r+1, c+1, dr*dc))]
    return valid, corners


def bilinear_apply(values: np.ndarray, plan: tuple) -> np.ndarray:
    """``bilinear`` with a ``bilinear_plan``: identical results, without recomputing indices every hour."""
    valid, corners = plan
    if not corners:
        return np.full(valid.shape, np.nan, np.float32)
    flat = values.ravel()
    valid = valid.copy()
    out = np.zeros(valid.shape, np.float32)
    for index, weight in corners:
        value = flat[index]
        valid &= np.isfinite(value) | (weight == 0)
        out += np.where(weight == 0, 0, value * weight).astype(np.float32)
    return np.where(valid, out, np.nan).astype(np.float32)


def earth_wind(u: np.ndarray, v: np.ndarray, convergence_degrees: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    angle = np.deg2rad(convergence_degrees)
    return ((u * np.cos(angle) + v * np.sin(angle)).astype(np.float32),
            (-u * np.sin(angle) + v * np.cos(angle)).astype(np.float32))


class TimestampMismatch(ValueError):
    """A GRIB message whose embedded issue/valid time differs from the requested file (archive mislabel)."""


MIN_DAY_HOURS = 22  # 24 h max/min aggregates need at least this many of the 24 hours
MIN_AFTERNOON_HOURS = 4  # afternoon means need at least this many of the 5 afternoon hours (mean of those present)


def decode(data: bytes, request: Request) -> tuple[np.ndarray, Grid]:
    """Decode only ONE GRIB message; verify embedded cycle AND valid timestamps."""
    import eccodes as ec
    from pyproj import CRS, Transformer
    handle = ec.codes_new_from_message(data)
    try:
        def get(key: str) -> Any:
            return ec.codes_get(handle, key)
        initialized = datetime.strptime(f"{get('dataDate')}{get('dataTime'):04d}", "%Y%m%d%H%M").replace(tzinfo=UTC)
        valid = datetime.strptime(f"{get('validityDate')}{get('validityTime'):04d}", "%Y%m%d%H%M").replace(tzinfo=UTC)
        if initialized != request.initialized or valid != request.valid:
            raise TimestampMismatch(f"Embedded GRIB times {initialized}/{valid} disagree with the requested "
                                    f"{request.initialized}/{request.valid}")
        if get("gridType") != "lambert" or get("jPointsAreConsecutive") or get("alternativeRowScanning"):
            raise ValueError("Unsupported HRRR grid/scanning mode")
        if get("shapeOfTheEarth") != 6:
            raise ValueError("Expected HRRR spherical earth (GRIB shape 6)")
        crs = CRS.from_proj4(f"+proj=lcc +lat_1={get('Latin1InDegrees')} +lat_2={get('Latin2InDegrees')} "
                            f"+lat_0={get('LaDInDegrees')} +lon_0={get('LoVInDegrees')} "
                            f"+R={get('radius')} +units=m")
        x0, y0 = Transformer.from_crs(crs.geodetic_crs, crs, always_xy=True).transform(
            get("longitudeOfFirstGridPointInDegrees"), get("latitudeOfFirstGridPointInDegrees"))
        dx = get("DxInMetres") * (-1 if get("iScansNegatively") else 1)
        dy = get("DyInMetres") * (1 if get("jScansPositively") else -1)
        values = ec.codes_get_values(handle).reshape(get("Ny"), get("Nx")).astype(np.float32)
        missing = get("missingValue")
        values[(values == missing) | ~np.isfinite(values)] = np.nan
        if dx < 0:
            values = values[:, ::-1].copy()
            x0 += dx * (values.shape[1] - 1)
        if dy < 0:
            values = values[::-1].copy()
            y0 += dy * (values.shape[0] - 1)
        return values, Grid(crs.to_wkt(), x0, y0, abs(dx), abs(dy), values.shape, bool(get("uvRelativeToGrid")))
    finally:
        ec.codes_release(handle)


@dataclass
class Hour:
    initialized: datetime
    valid: datetime
    fields: dict[str, np.ndarray]  # already aligned to target, east/north wind and deg C


class Accumulator:
    """Streaming per-pixel counts/extrema; sixteen full-day stacks are never held."""
    def __init__(self, shape: tuple[int, int]) -> None:
        self.values = np.full((len(AGGREGATES), *shape), np.nan, np.float32)
        self.sums = np.zeros((2, *shape), np.float32)
        self.counts = np.zeros((6, *shape), np.uint8)
        self.seen: set[int] = set()

    def add(self, hour: Hour, day: date, forecast: bool) -> None:
        validate_time(day, forecast, hour.initialized, hour.valid)
        h = hour.valid.hour
        if h in self.seen:
            raise ValueError("Duplicate hourly valid time")
        self.seen.add(h)
        f = hour.fields
        u, v = f.get("u"), f.get("v")
        if u is not None and v is not None:
            good = np.isfinite(u) & np.isfinite(v)
            self.counts[2] += good
            speed = np.hypot(u, v)
            better = good & (~np.isfinite(self.values[2]) | (speed > self.values[2]))
            for i, a in enumerate((speed, u, v), 2):
                self.values[i][better] = a[better]
            if h in AFTERNOON:
                for i, a in enumerate((u, v)):
                    self.sums[i] += np.where(good, a, 0)
                    self.counts[i] += good
        for i, name, maximum in ((5, "gust", True), (6, "rh", False), (7, "temperature", True)):
            a = f.get(name)
            if a is not None:
                good = np.isfinite(a)
                self.counts[i-2] += good
                update = good & (~np.isfinite(self.values[i]) | (a > self.values[i] if maximum else a < self.values[i]))
                self.values[i][update] = a[update]

    def result(self) -> np.ndarray:
        result = self.values.copy()
        for i in range(2):
            enough = self.counts[i] >= MIN_AFTERNOON_HOURS
            result[i] = np.where(enough, self.sums[i] / np.maximum(self.counts[i], 1), np.nan)
        for i in range(2, 8):
            count_index = 2 if i <= 4 else i-2
            result[i][self.counts[count_index] < MIN_DAY_HOURS] = np.nan
        return result


def extract_aligned(meta: dict[str, Any], dates: list[str], shape: tuple[int, int],
                    hours: Callable[[date, bool], Iterable[Hour]]) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 (days, channels, H, W) and per-day finite coverage.

    The injectable provider must return aligned Hour objects; use Archive.hours
    plus aligned_hour for real data. Input dates are validated before any provider
    call. CLI uses the same accumulator but disk-backed output for large fires.
    """
    del meta  # provider alignment is explicit; retained in API to match other sources
    days = [date.fromisoformat(d) for d in dates]
    for day in days:
        in_period(day)
    if len(days) * len(CHANNELS) * np.prod(shape) * 4 > MAX_ARRAY_BYTES:
        raise MemoryError("Use the disk-backed CLI for this fire")
    values = np.full((len(days), len(CHANNELS), *shape), np.nan, np.float32)
    for i, day in enumerate(days):
        if not in_period(day):
            continue  # context day before 2018: NaN
        for forecast in (False, True):
            acc = Accumulator(shape)
            for hour in hours(day, forecast):
                acc.add(hour, day, forecast)
            offset = int(forecast) * len(AGGREGATES)
            values[i, offset:offset+len(AGGREGATES)] = acc.result()
    return values, np.isfinite(values).mean(axis=(1, 2, 3)).astype(np.float32)


def crop_union(values: np.ndarray, grid: Grid, targets: list[dict[str, Any]]) -> tuple[np.ndarray, Grid]:
    bounds = []
    for target in targets:
        row, col = grid.coordinates(target["meta"], target["shape"])
        bounds.append((np.nanmin(row), np.nanmax(row), np.nanmin(col), np.nanmax(col)))
    r0 = max(0, min(grid.shape[0]-2, int(np.floor(min(b[0] for b in bounds))) - 1))
    r1 = max(r0+2, min(grid.shape[0], int(np.ceil(max(b[1] for b in bounds))) + 2))
    c0 = max(0, min(grid.shape[1]-2, int(np.floor(min(b[2] for b in bounds))) - 1))
    c1 = max(c0+2, min(grid.shape[1], int(np.ceil(max(b[3] for b in bounds))) + 2))
    cropped = values[r0:r1, c0:c1].copy()
    return cropped, Grid(grid.crs, grid.x0+c0*grid.dx, grid.y0+r0*grid.dy,
                         grid.dx, grid.dy, cropped.shape, grid.grid_winds)


def aligned_hour(request: Request, grid: Grid, fields: dict[str, np.ndarray],
                 meta: dict[str, Any], shape: tuple[int, int]) -> Hour:
    from pyproj import Proj, Transformer
    fields = fields.copy()
    if "u" in fields and "v" in fields and grid.grid_winds:
        row, col = np.indices(grid.shape)
        lon, lat = Transformer.from_crs(grid.crs, 4326, always_xy=True).transform(
            grid.x0 + col*grid.dx, grid.y0 + row*grid.dy)
        convergence = np.asarray(Proj(grid.crs).get_factors(lon, lat).meridian_convergence)
        fields["u"], fields["v"] = earth_wind(fields["u"], fields["v"], convergence)
    plan = grid.plan(meta, shape)
    return Hour(request.initialized, request.valid, {k: bilinear_apply(v, plan) for k, v in fields.items()})


class Archive:
    """Bounded network IO, no full GRIB downloads, no retries or silent failures."""
    def __init__(self, max_bytes: int, deadline: float, workers: int = 8) -> None:
        self.mismatches = 0  # fields skipped because their embedded time disagreed with the file
        self.workers = workers
        self.retries = 0
        self.lock = threading.Lock()
        self.max_bytes = max_bytes
        self.deadline = deadline
        self.bytes = 0
        self.provenance: list[dict[str, Any]] = []

    def check_budget(self) -> None:
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Shared HRRR work budget exhausted")

    def fetch(self, url: str, entry: IndexEntry | None = None) -> bytes | None:
        self.check_budget()
        headers = {} if entry is None else {"Range": f"bytes={entry.start}-{entry.end}"}
        limit = 100_000 if entry is None else entry.end-entry.start+1
        with self.lock:
            if self.bytes + limit > self.max_bytes:
                raise RuntimeError("HRRR download byte budget exhausted")
            self.bytes += limit  # reserve first so concurrent workers cannot overshoot the cap
        for attempt in range(MAX_ATTEMPTS):
            try:
                return self._get(url, headers, entry, limit)
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return None
                if error.code < 500 or attempt == MAX_ATTEMPTS - 1:
                    raise
            except OSError as error:  # URLError, SSL EOF, timeouts: transient, retried loudly (counted)
                if attempt == MAX_ATTEMPTS - 1:
                    raise
                with self.lock:
                    self.retries += 1
                print(f"retry {attempt + 1} for {url}: {error!r}", file=sys.stderr, flush=True)
                time.sleep(2 ** attempt)
        raise AssertionError("unreachable")

    def _get(self, url: str, headers: dict[str, str], entry: IndexEntry | None, limit: int) -> bytes:
        timeout = max(.01, min(30., self.deadline - time.monotonic()))
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as response:
            if entry is not None and (response.status != 206 or
                    response.headers.get("Content-Range", "").split("/")[0] != f"bytes {entry.start}-{entry.end}"):
                raise ValueError("Server ignored or changed the requested byte range")
            payload = response.read(limit + 1)
            with self.lock:
                self.bytes += len(payload) - limit
            if len(payload) > limit or (entry is not None and len(payload) != limit):
                raise ValueError("Unexpected HTTP payload length")
            return payload

    def fetch_hour(self, request: Request) -> tuple[dict[str, Any], dict[str, bytes]]:
        """Network part of one hour; thread-safe (byte counter locked) and decode-free."""
        text = self.fetch(request.url + ".idx")
        item: dict[str, Any] = {"url": request.url, "initialized": request.initialized.isoformat(),
                                "valid": request.valid.isoformat(), "lead_hours": request.lead, "fields": {}}
        payloads: dict[str, bytes] = {}
        if text is None:
            item["status"] = "index-404"
            return item, payloads
        item["index_sha256"] = hashlib.sha256(text).hexdigest()
        index = parse_index(text.decode())
        for name in FIELDS:
            entry = index.get(name)
            if entry is None:
                item["fields"][name] = {"status": "not-in-index"}
                continue
            payload = self.fetch(request.url, entry)
            if payload is None:
                item["fields"][name] = {"status": "range-404"}
                continue
            payloads[name] = payload
            item["fields"][name] = {"range": [entry.start, entry.end], "bytes": len(payload),
                                    "sha256": hashlib.sha256(payload).hexdigest(), "description": entry.description}
        return item, payloads

    def hours(self, day: date, forecast: bool, targets: list[dict[str, Any]]) -> Iterator[tuple[Request, Grid | None,
                                                                                          dict[str, np.ndarray]]]:
        requests = requests_for_day(day, forecast)
        for request in requests:
            validate_time(day, forecast, request.initialized, request.valid)
        with ThreadPoolExecutor(max_workers=self.workers) as pool:  # <= one day's hours in flight (~100 MB)
            for request, (item, payloads) in zip(requests, pool.map(self.fetch_hour, requests), strict=True):
                self.provenance.append(item)
                fields: dict[str, np.ndarray] = {}
                grid = None
                for name, payload in payloads.items():
                    try:
                        values, native_grid = decode(payload, request)
                    except TimestampMismatch as error:  # e.g. the 2018-03-11 03 UTC file holds the 02 UTC analysis
                        item["fields"][name]["status"] = "timestamp-mismatch"  # never used as the requested hour
                        self.mismatches += 1
                        print(f"skipped (missing): {name} {request.url}: {error}", flush=True)
                        continue
                    values, cropped_grid = crop_union(values, native_grid, targets)
                    if grid is not None and cropped_grid != grid:
                        raise ValueError("Hourly fields have different grids")
                    grid = cropped_grid
                    if name == "temperature":
                        values -= 273.15  # ecCodes returns raw Kelvin, unlike GDAL normalization
                    fields[name] = values
                rotate_once(grid, fields)
                yield request, grid, fields


def rotate_once(grid: Grid | None, fields: dict[str, np.ndarray]) -> None:
    """Grid-relative -> true east/north, once per hour for the union crop, in 32-row blocks."""
    if grid is None or not grid.grid_winds or "u" not in fields or "v" not in fields:
        return
    from pyproj import Proj, Transformer
    transformer = Transformer.from_crs(grid.crs, 4326, always_xy=True)
    projection = Proj(grid.crs)
    for first in range(0, grid.shape[0], 32):
        stop = min(first + 32, grid.shape[0])
        rows, cols = np.indices((stop - first, grid.shape[1]))
        lon, lat = transformer.transform(grid.x0 + cols * grid.dx, grid.y0 + (rows + first) * grid.dy)
        angle = np.asarray(projection.get_factors(lon, lat).meridian_convergence)
        fields["u"][first:stop], fields["v"][first:stop] = earth_wind(
            fields["u"][first:stop], fields["v"][first:stop], angle)
    grid.grid_winds = False


def fire_metadata(path: Path) -> dict[str, Any]:
    """Read only metadata, dates and the fire_hour NPY HEADER (not dynamic tensors)."""
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        dates = [str(d) for d in data["dates"]]
    for d in dates:
        in_period(d)  # raises for days after 2021; earlier context days are allowed and left NaN
    with zipfile.ZipFile(path) as archive, archive.open("fire_hour.npy") as stream:
        version = np.lib.format.read_magic(stream)
        if version != (1, 0):
            raise ValueError("Expected NPY v1 fire_hour header")
        shape, _, _ = np.lib.format.read_array_header_1_0(stream)
    return {"path": str(path), "id": path.stem, "meta": meta, "dates": dates, "shape": tuple(shape[-2:])}


def publish(path: Path, values: np.ndarray, target: dict[str, Any], provenance: list[dict[str, Any]]) -> None:
    """Exclusive final link: never overwrite even if another extraction finishes first."""
    channel_coverage = np.empty((len(target["dates"]), len(CHANNELS)), np.float32)
    for i in range(len(target["dates"])):
        channel_coverage[i] = np.isfinite(values[i]).mean(axis=(1, 2))
        if isinstance(values, np.memmap):
            values._mmap.madvise(mmap.MADV_DONTNEED)
    payload = {"version": VERSION, "source": "NOAA HRRR AWS noaa-hrrr-bdp-pds", "fire_id": target["id"],
               "crs": target["meta"]["crs"], "transform": target["meta"]["transform"],
               "afternoon_utc_hours": AFTERNOON, "forecast_cycle_utc": 18, "forecast_leads": [6, 29],
               "complete_hour_requirement": True, "wind_basis": "true east/north", "units": UNITS,
               "model_version_note": "operational archive; HRRRv3 transition July 2018, v4 December 2020",
               "files": provenance}
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(values, np.memmap):
        values._mmap.madvise(mmap.MADV_DONTNEED)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            arrays = {"values": values, "channels": np.array(CHANNELS), "dates": np.array(target["dates"]),
                      "coverage": channel_coverage.mean(axis=1), "channel_coverage": channel_coverage,
                      "provenance": np.array(json.dumps(payload))}
            # Write bounded chunks and evict mmap pages; np.savez alone retains touched
            # pages from multi-GB fires until OS memory pressure forces their eviction.
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
                for name, array in arrays.items():
                    with zipped.open(f"{name}.npy", "w", force_zip64=True) as member:
                        if name != "values":
                            np.lib.format.write_array(member, array, allow_pickle=False)
                            continue
                        header = {"descr": np.lib.format.dtype_to_descr(STORED_DTYPE), "fortran_order": False,
                                  "shape": array.shape}  # fmt: skip
                        np.lib.format.write_array_header_1_0(member, header)
                        flat = array.reshape(-1)
                        for first in range(0, flat.size, 1_000_000):  # stored as float16 (max relative error ~5e-4)
                            member.write(flat[first:first+1_000_000].astype(STORED_DTYPE).tobytes())
                            if isinstance(values, np.memmap):
                                values._mmap.madvise(mmap.MADV_DONTNEED)
            stream.flush()
            os.fsync(stream.fileno())
            publish_new(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def existing_matches(path: Path, target: dict[str, Any]) -> bool:
    with np.load(path, allow_pickle=False) as data:
        provenance = json.loads(str(data["provenance"]))
        same = (provenance["version"] == VERSION and provenance["fire_id"] == target["id"] and
                provenance["crs"] == target["meta"]["crs"] and
                provenance["transform"] == target["meta"]["transform"] and
                list(data["dates"]) == target["dates"] and tuple(data["channels"]) == CHANNELS)
    with zipfile.ZipFile(path) as archive, archive.open("values.npy") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError(f"Unexpected output NPY header: {path}")
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
        same = same and shape == (len(target["dates"]), len(CHANNELS), *target["shape"])
        same = same and dtype == STORED_DTYPE and not fortran_order
    if not same:
        raise ValueError(f"Existing output identity mismatch: {path}")
    return True


def run(args: argparse.Namespace) -> None:
    for year in args.years:
        checked_day(date(year, 1, 1))
    targets = []
    for year in args.years:
        for path in sorted((args.data / str(year)).glob("*.npz")):
            if args.fire and path.stem not in args.fire:
                continue
            target = fire_metadata(path)
            target["dates"] = [d for d in target["dates"] if
                               (args.start is None or d >= args.start) and (args.end is None or d <= args.end)]
            if not target["dates"]:
                continue
            target["out"] = args.out / str(year) / path.name
            if target["out"].exists() and existing_matches(target["out"], target):
                print(f"Identity-matched existing (not overwritten): {target['out']}", flush=True)
                continue
            targets.append(target)
    if not targets:
        print("No pending fires")
        return
    archive = Archive(args.max_download_bytes, time.monotonic() + args.work_seconds, workers=args.workers)
    args.scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="extract-", dir=args.scratch) as temporary:
        for i, target in enumerate(targets):
            target["array"] = np.lib.format.open_memmap(Path(temporary) / f"{i}.npy", mode="w+", dtype=np.float32,
                shape=(len(target["dates"]), len(CHANNELS), *target["shape"]))
            target["files"] = []
        for day_string in sorted({d for t in targets for d in t["dates"]}):
            active = [t for t in targets if day_string in t["dates"]]
            if not in_period(day_string):  # context day before 2018: NaN, nothing downloaded
                for target in active:
                    target["array"][target["dates"].index(day_string)] = np.nan
                    target["array"].flush()
                continue
            day = checked_day(day_string)
            # Accumulators + interpolation scratch, not all fire-days, determine RSS.
            if sum(np.prod(t["shape"]) * 100 for t in active) > MAX_ARRAY_BYTES:
                raise MemoryError("Too many concurrent fire pixels; partition spatially before this extraction")
            for forecast in (False, True):
                accumulators = [Accumulator(t["shape"]) for t in active]
                offset = len(archive.provenance)
                for request, grid, fields in archive.hours(day, forecast, active):
                    for target, acc in zip(active, accumulators, strict=True):
                        hour = (aligned_hour(request, grid, fields, target["meta"], target["shape"]) if grid else
                                Hour(request.initialized, request.valid, {}))
                        acc.add(hour, day, forecast)
                for target, acc in zip(active, accumulators, strict=True):
                    i = target["dates"].index(day_string)
                    first = int(forecast) * len(AGGREGATES)
                    target["array"][i, first:first+len(AGGREGATES)] = acc.result()
                    target["array"].flush()
                    target["array"]._mmap.madvise(mmap.MADV_DONTNEED)
                    target["files"].extend(archive.provenance[offset:])
                del accumulators
            print(f"{day}: {len(active)} fires, {archive.bytes:,} bytes downloaded", flush=True)
            for target in active:
                if day_string != target["dates"][-1]:
                    continue
                archive.check_budget()
                target["array"].flush()
                publish(target["out"], target["array"], target, target["files"])
                scratch_path = Path(target["array"].filename)
                target["array"]._mmap.close()
                del target["array"]
                target["files"] = []
                scratch_path.unlink()
                print(f"Wrote {target['out']}", flush=True)
    print(json.dumps({"downloaded_bytes": archive.bytes, "retries": archive.retries, "timestamp_mismatches":
                      archive.mismatches, "version": VERSION}), flush=True)  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", default=[2020])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fire", nargs="+")
    parser.add_argument("--start", help="Optional inclusive input-day bound")
    parser.add_argument("--end", help="Optional inclusive input-day bound")
    parser.add_argument("--scratch", type=Path, default=Path("/tmp/fl-v3/hrrr"))
    parser.add_argument("--work-seconds", type=int, default=3600)
    parser.add_argument("--max-download-bytes", type=int, default=1_900_000_000)
    parser.add_argument("--workers", type=int, default=8,
                        help="Concurrent range requests (one day's hours in flight; requests are small and latency-bound)")
    args = parser.parse_args()
    for bound in (args.start, args.end):
        if bound is not None:
            checked_day(bound)
    if args.work_seconds <= 0 or args.max_download_bytes <= 0:
        parser.error("Budgets must be positive")
    run(args)


if __name__ == "__main__":
    main()
