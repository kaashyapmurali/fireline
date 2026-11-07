"""PARKED (not registered in fireline.data.sources.loader; not extracted): ~1.5 TB for 2018-2020, GOES-17 (west)
only from Feb 2019, and the sample showed only a regional storm signal. Kept for a later round.

GOES GLM LCFA flash-centroid neighbourhood features, without future observations.

CHANNELS are *unscaled* good-quality optical total-lightning flash counts within 4/10 km
of each pixel centre, and UTC calendar days since a flash within 5 km (0 today, capped
at 30). These are not ground strikes, ignition probabilities, or 375 m observations:
GLM footprints are ~8 km at nadir and larger off nadir. Cloud-top parallax, viewing
angle, daylight/background, clouds, and variable detection efficiency matter. There
is no parallax correction here. Flashes split at LCFA granule boundaries may be counted
more than once. Do not combine G16/G17 counts: their observations overlap.

Use G16 for 2018 and G17 for western 2019/2020 fires; G16 western coverage is weaker.
The caller selects ONE satellite consistently. A file's presence is temporal archive
coverage, not a spatial detection-efficiency/valid-observation mask. Missing/incomplete
days are NaN, never zero. History is left-censored until a known flash or 30 consecutive
complete days; a missing day invalidates history until another observed flash.

CLI defaults to offline cached data; --download explicitly enables public AWS GETs.
A day is downloaded once per satellite and reused across fire boxes; full files are
read one at a time (up to --workers concurrently), then discarded. No imagery after
2020 is accepted. Budgets stop work rather than retrying. Downloads are resumable at
day boundaries, outputs at fire boundaries; incomplete caches are never reused as full.

Example (offline):
  python -m fireline.data.sources.glm --data datasets/processed/wsts --years 2020 \\
    --out outputs/glm --fire fire_24332746 --cache outputs/glm-cache

Optional dependencies: uv sync --group source-glm. NOAA NODD access/use policy:
https://registry.opendata.aws/noaa-goes/ (open use, attribution requested; no endorsement).
LCFA legacy file 'license' attributes can contradict that current dissemination policy;
retain those attributes in provenance rather than silently discarding them.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from pyproj import CRS, Transformer
from scipy.spatial import cKDTree

CHANNELS: tuple[str, ...] = ("flash_count_4km", "flash_count_10km", "days_since_flash_5km")
VERSION = "glm-lcfa-centroids-v1"
ALLOWED_YEARS = (2018, 2019, 2020)  # fire years accepted by the CLI
DATE_YEARS = (2017, 2018, 2019, 2020)  # some 2018 fires start in late Dec 2017; 2021+ is never accepted
CROP_LON_LAT = (-130.0, -60.0, 20.0, 55.0)  # lon_min, lon_max, lat_min, lat_max kept in cached day files
COMPLETE_DAY = 1 - 2e-5  # coverage fraction: <= 1.7 s of slack, but never a missing 20 s granule
GAP_TOLERANCE_NS = 2_000_000_000  # consecutive 20 s granules may have <= 2 s timestamp gaps


def check_day(day: str) -> date:
    parsed = date.fromisoformat(day)
    if parsed.year not in DATE_YEARS:
        raise ValueError(f"Only 2018-2020 allowed (2017 only for Dec lookback), got {day}")
    return parsed


def day_start(day: str) -> np.datetime64:
    check_day(day)
    return np.datetime64(day, "ns")


@dataclass
class DayFlashes:
    """One UTC day's points; time is last-event time (latest observation needed).

    intervals are validated granule coverage, clipped/merged at feature extraction.
    Arrays may include boundary flashes: the feature builder applies the UTC rule.
    """

    day: str
    lon: np.ndarray
    lat: np.ndarray
    times: np.ndarray
    intervals: list[tuple[str, str]]
    provenance: dict[str, Any] = field(default_factory=dict)
    energy_j: np.ndarray | None = None

    @property
    def coverage(self) -> float:
        lo = day_start(self.day)
        hi = lo + np.timedelta64(1, "D")
        intervals = sorted((max(lo, np.datetime64(a, "ns")), min(hi, np.datetime64(b, "ns")))
                           for a, b in self.intervals)
        end = lo
        seconds = 0.0
        for a, b in intervals:
            if b > max(a, end):
                # File attributes have 0.1 s precision, so consecutive granules show sub-second gaps; a missing
                # 20 s granule is far larger than the tolerance and is never bridged.
                start = end if 0 <= (a - end) / np.timedelta64(1, "ns") <= GAP_TOLERANCE_NS else max(a, end)
                seconds += float((b - start) / np.timedelta64(1, "s"))
                end = b
        return seconds / 86400


def _grid(meta: dict[str, Any], shape: tuple[int, int]) -> np.ndarray:
    crs = CRS.from_user_input(meta["crs"])
    if not crs.is_projected or any(axis.unit_name != "metre" for axis in crs.axis_info):
        raise ValueError("GLM neighbourhood distances require a metre-based projected fire CRS")
    a, b, x0, d, e, y0 = meta["transform"]  # rasterio Affine order, NOT GDAL geotransform order
    rows, cols = np.indices(shape, dtype=np.float64)
    x = x0 + a * (cols + 0.5) + b * (rows + 0.5)
    y = y0 + d * (cols + 0.5) + e * (rows + 0.5)
    return np.column_stack((x.ravel(), y.ravel()))


def observed_counts(meta: dict[str, Any], shape: tuple[int, int], flashes: DayFlashes) -> np.ndarray:
    """Counts in the *observed intervals* only; not a valid full-day input if coverage < 1."""
    start = day_start(flashes.day)
    t = np.asarray(flashes.times, dtype="datetime64[ns]")
    good = (t >= start) & (t < start + np.timedelta64(1, "D"))
    good &= np.isfinite(flashes.lon) & np.isfinite(flashes.lat)
    transformer = Transformer.from_crs(4326, meta["crs"], always_xy=True)
    x, y = transformer.transform(flashes.lon[good], flashes.lat[good])
    points = np.column_stack((x, y))
    centres = _grid(meta, shape)
    # Exclude distant flashes before constructing a tree, retaining the entire 10 km halo.
    if len(points):
        inside = ((points >= centres.min(0) - 10000) & (points <= centres.max(0) + 10000)).all(1)
        points = points[inside]
    result = np.zeros((3, *shape), dtype=np.float32)
    if len(points):
        tree = cKDTree(points)
        for i, radius in enumerate((4000, 10000, 5000)):
            result[i] = tree.query_ball_point(centres, radius, return_length=True).reshape(shape)
    return result


def extract_features(
    meta: dict[str, Any], dates: list[str], shape: tuple[int, int], days: Iterable[DayFlashes],
    *, cap_days: int = 30, max_output_bytes: int = 500_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return float32 (days, 3, H, W), plus temporal coverage fraction per day.

    Only complete days produce counts. Partial-day coverage is not scaled/extrapolated.
    All intermediate calendar dates must be supplied for history; gaps reset history.
    The output guard keeps per-fire allocations bounded on the shared 8 GB machine.
    """
    if cap_days < 1 or not dates or dates != sorted(set(dates)):
        raise ValueError("Need positive cap and unique ascending dates")
    for value in dates:
        check_day(value)
    if len(dates) * 3 * int(np.prod(shape)) * 4 > max_output_bytes:
        raise MemoryError("Per-fire feature tensor exceeds configured memory guard")
    _grid(meta, shape)
    out = np.full((len(dates), 3, *shape), np.nan, np.float32)
    coverage = np.zeros(len(dates), np.float32)
    indices = {value: i for i, value in enumerate(dates)}
    age = np.full(shape, np.nan, np.float32)
    streak = 0
    previous: date | None = None
    for flashes in days:
        current = check_day(flashes.day)
        if previous is not None and current <= previous:
            raise ValueError("Source days must be unique and ascending")
        if flashes.day > dates[-1]:
            break  # no future history can change an earlier input
        if previous is not None and current != previous + timedelta(days=1):
            age.fill(np.nan)
            streak = 0
        previous = current
        fraction = flashes.coverage
        index = indices.get(flashes.day)
        if index is not None:
            coverage[index] = fraction
        if fraction < COMPLETE_DAY:
            age.fill(np.nan)
            streak = 0
            continue
        counts = observed_counts(meta, shape, flashes)
        streak += 1
        age = np.minimum(age + 1, cap_days)
        if streak >= cap_days:
            age = np.where(np.isnan(age), cap_days, age).astype(np.float32)
        age[counts[2] > 0] = 0
        if index is not None:
            out[index, :2] = counts[:2]
            out[index, 2] = age
    return out, coverage


def _decode(variable: Any) -> np.ndarray:
    """Decode packed CF data, including signed storage with _Unsigned=true."""
    raw = np.asarray(variable[:])
    fill = variable.attrs.get("_FillValue")
    missing = raw == fill if fill is not None else np.zeros(raw.shape, bool)
    unsigned = str(variable.attrs.get("_Unsigned", "")).lower() == "true"
    if unsigned and raw.dtype.kind == "i":
        raw = raw.view(np.dtype(f"u{raw.dtype.itemsize}"))
    result = raw.astype(np.float64)
    result = result * float(variable.attrs.get("scale_factor", 1)) + float(variable.attrs.get("add_offset", 0))
    result[missing] = np.nan
    return result


def read_lcfa(content: bytes) -> DayFlashes:
    """Decode only flash-level coordinates, quality, energy and availability time."""
    import h5netcdf

    with h5netcdf.File(io.BytesIO(content), "r") as source:
        attrs = {k: str(v) for k, v in source.attrs.items()}
        start = attrs["time_coverage_start"].removesuffix("Z")
        end = attrs["time_coverage_end"].removesuffix("Z")
        day = start[:10]
        check_day(day)
        var = source.variables["flash_time_offset_of_last_event"]
        units = str(var.attrs["units"])
        if not units.startswith("seconds since "):
            raise ValueError(f"Unexpected flash time units: {units}")
        epoch = np.datetime64(units.removeprefix("seconds since ").replace(" ", "T").removesuffix("Z"), "ns")
        offsets = _decode(var)
        good = (_decode(source.variables["flash_quality_flag"]) == 0) & np.isfinite(offsets)
        times = epoch + np.rint(offsets[good] * 1e9).astype("timedelta64[ns]")
        lon = _decode(source.variables["flash_lon"])[good]
        lat = _decode(source.variables["flash_lat"])[good]
        energy = _decode(source.variables["flash_energy"])[good]
        return DayFlashes(day, lon, lat, times, [(start, end)], attrs, energy)


def list_day(day: str, satellite: int) -> list[dict[str, Any]]:
    """Public S3 ListObjectsV2, paginated, with sizes/ETags (no imagery download)."""
    parsed = check_day(day)
    if satellite not in (16, 17):
        raise ValueError("Use GOES 16 or 17")
    base = f"https://noaa-goes{satellite}.s3.amazonaws.com/"
    query = {"list-type": "2", "prefix": f"GLM-L2-LCFA/{parsed.year}/{parsed.timetuple().tm_yday:03d}/"}
    objects = []
    while True:
        with urllib.request.urlopen(base + "?" + urllib.parse.urlencode(query), timeout=30) as response:
            root = ET.fromstring(response.read())
        for obj in root.findall("{*}Contents"):
            objects.append({"key": obj.findtext("{*}Key"), "size": int(obj.findtext("{*}Size", "0")),
                            "etag": obj.findtext("{*}ETag", "").strip('"')})
        if root.findtext("{*}IsTruncated") != "true":
            break
        query["continuation-token"] = str(root.findtext("{*}NextContinuationToken"))
    return objects


@dataclass
class Budget:
    max_bytes: int = 2_000_000_000
    work_seconds: float = 1800
    started: float = field(default_factory=time.monotonic)
    reserved_bytes: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def check(self, size: int = 0) -> None:
        with self.lock:
            if time.monotonic() - self.started >= self.work_seconds:
                raise TimeoutError("GLM shared work budget exhausted")
            if self.reserved_bytes + size > self.max_bytes:
                raise RuntimeError("GLM shared byte budget exhausted")
            self.reserved_bytes += size


def _exclusive_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    # Publish atomically without replacing a concurrent writer; clean up only our own temp.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial.npz") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.link(stream.name, path)


def save_day(day: DayFlashes, path: Path) -> None:
    _exclusive_npz(path, lon=day.lon, lat=day.lat, times=day.times,
                   energy_j=day.energy_j if day.energy_j is not None else np.full(len(day.lon), np.nan),
                   meta=np.array(json.dumps({"day": day.day, "intervals": day.intervals,
                                            "provenance": day.provenance, "version": VERSION})))


def load_day(path: Path) -> DayFlashes:
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        if meta["version"] != VERSION:
            raise ValueError(f"Cache version mismatch: {path}")
        check_day(meta["day"])
        return DayFlashes(meta["day"], data["lon"], data["lat"], data["times"],
                          meta["intervals"], meta["provenance"], data["energy_j"])


def _fetch_file(base: str, obj: dict[str, Any], day: str, satellite: int, budget: Budget) -> DayFlashes:
    """One granule with at most two local retries for transient network errors (Modal plans use none)."""
    for attempt in range(3):
        budget.check()
        try:
            with urllib.request.urlopen(base + obj["key"], timeout=60) as response:
                content = response.read(obj["size"] + 1)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    if len(content) != obj["size"]:
        raise OSError("S3 size mismatch")
    result = read_lcfa(content)
    if result.day != day or result.provenance.get("platform_ID") != f"G{satellite}":
        raise ValueError("Wrong day or satellite in LCFA file")
    obj["sha256"] = hashlib.sha256(content).hexdigest()
    return crop_conus(result)


def crop_conus(flashes: DayFlashes) -> DayFlashes:
    """Drop flashes outside ``CROP_LON_LAT`` (all fires are in the contiguous US) to shrink cached day files ~3x."""
    lon0, lon1, lat0, lat1 = CROP_LON_LAT
    keep = (flashes.lon >= lon0) & (flashes.lon <= lon1) & (flashes.lat >= lat0) & (flashes.lat <= lat1)
    energy = None if flashes.energy_j is None else flashes.energy_j[keep]
    return DayFlashes(flashes.day, flashes.lon[keep], flashes.lat[keep], flashes.times[keep], flashes.intervals,
                      flashes.provenance, energy)


def _concat(day: str, chunks: list[DayFlashes], provenance: dict[str, Any]) -> DayFlashes:
    if not chunks:
        return DayFlashes(day, np.array([]), np.array([]), np.array([], dtype="datetime64[ns]"), [], provenance)
    return DayFlashes(day, np.concatenate([c.lon for c in chunks]), np.concatenate([c.lat for c in chunks]),
                      np.concatenate([c.times for c in chunks]), [i for c in chunks for i in c.intervals],
                      provenance, np.concatenate([c.energy_j for c in chunks]))


def download_day(
    day: str, satellite: int, budget: Budget, *, workers: int = 2,
    hours: tuple[int, ...] | None = None, hour_cache: Path | None = None,
) -> DayFlashes:
    """Download one UTC day hour by hour (resumable through ``hour_cache``), keeping only compact flash arrays.

    ``hours`` is only for explicitly incomplete development checks, not daily model inputs. The raw transfer
    budget is checked against the listing before each hour's GETs; the S3 listing XML is additional.
    """
    budget.check()
    objects = list_day(day, satellite)
    if hours is not None:
        objects = [o for o in objects if int(o["key"].split("/")[3]) in hours]
    if not 1 <= workers <= 4:
        raise ValueError("workers must be 1..4")
    base = f"https://noaa-goes{satellite}.s3.amazonaws.com/"
    by_hour: dict[int, list[dict[str, Any]]] = {}
    for obj in objects:
        by_hour.setdefault(int(obj["key"].split("/")[3]), []).append(obj)
    chunks: list[DayFlashes] = []
    files: list[dict[str, Any]] = []
    total = 0
    for hour in sorted(by_hour):
        part = None if hour_cache is None else hour_cache / f"G{satellite}-{day}-{hour:02d}.npz"
        if part is not None and part.exists():
            record = load_day(part)
            chunks.append(record)
            files.extend(record.provenance["files"])
            total += record.provenance["raw_bytes"]
            continue
        size = sum(o["size"] for o in by_hour[hour])
        budget.check(size)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(lambda o: _fetch_file(base, o, day, satellite, budget), by_hour[hour]))
        hour_provenance = {"files": by_hour[hour], "raw_bytes": size, "satellite": satellite,
                           "source_attributes": parts[0].provenance}
        record = _concat(day, parts, hour_provenance)
        if part is not None:
            save_day(record, part)
        chunks.append(record)
        files.extend(by_hour[hour])
        total += size
    provenance = {"version": VERSION, "satellite": satellite, "source": base, "files": files,
                  "raw_bytes": total, "quality": "flash_quality_flag == 0", "partial_hours": hours,
                  "source_attributes": chunks[0].provenance.get("source_attributes", {}) if chunks else {},
                  "time_assignment": "last constituent event; UTC half-open daily window"}
    return _concat(day, chunks, provenance)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--years", nargs="+", type=int, choices=ALLOWED_YEARS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fire", nargs="+")
    parser.add_argument("--cache", type=Path, default=Path("outputs/glm-cache"))
    parser.add_argument("--satellite", type=int, choices=(16, 17), default=17)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--days", nargs="+", help="Download only these dates (others remain missing)")
    parser.add_argument("--hours", nargs="+", type=int, choices=range(24), help="PARTIAL sample only")
    parser.add_argument("--history-days", type=int, default=30, choices=range(31))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-download-bytes", type=int, default=2_000_000_000)
    parser.add_argument("--work-seconds", type=float, default=1800)
    args = parser.parse_args()
    if args.days:
        for value in args.days:
            check_day(value)
    if args.satellite == 17 and 2018 in args.years:
        parser.error("Use G16 for 2018; G17 was not operational GOES-West then")
    budget = Budget(args.max_download_bytes, args.work_seconds)
    selected = 0
    for year in args.years:
        for path in sorted((args.data / str(year)).glob("*.npz")):
            if args.fire and path.stem not in args.fire:
                continue
            selected += 1
            target = args.out / str(year) / path.name
            if target.exists():
                with np.load(target, allow_pickle=False) as existing:
                    m = json.loads(str(existing["provenance"]))
                    if m["version"] != VERSION or m["satellite"] != args.satellite:
                        raise ValueError(f"Refusing incompatible existing output: {target}")
                print(f"skip {target}", flush=True)
                continue
            # Do not inflate dynamic/static arrays just to inspect georeferencing and fire shape.
            with np.load(path, allow_pickle=False) as fire:
                meta = json.loads(str(fire["meta"]))
                dates = list(map(str, fire["dates"]))
                shape = fire["fire_hour"].shape[-2:]
            for value in dates:
                check_day(value)
            corners = Transformer.from_crs(meta["crs"], 4326, always_xy=True).transform(
                [meta["transform"][2], meta["transform"][2] + 375 * shape[1]],
                [meta["transform"][5], meta["transform"][5] - 375 * shape[0]])
            if not (CROP_LON_LAT[0] + 1 < min(corners[0]) and max(corners[0]) < CROP_LON_LAT[1] - 1
                    and CROP_LON_LAT[2] + 1 < min(corners[1]) and max(corners[1]) < CROP_LON_LAT[3] - 1):
                raise ValueError(f"{path.stem} lies outside the cached CONUS crop {CROP_LON_LAT}")
            first = check_day(dates[0]) - timedelta(days=args.history_days)
            last = check_day(dates[-1])
            source_provenance = []

            def source_days(
                first_day: date = first, last_day: date = last,
                provenance_list: list[dict[str, Any]] = source_provenance,
            ) -> Iterable[DayFlashes]:
                current = first_day
                while current <= last_day:
                    budget.check()
                    day = current.isoformat()
                    # No data outside the allowed years, including lookback across New Year.
                    if current.year not in DATE_YEARS:
                        current += timedelta(days=1)
                        continue
                    suffix = "" if args.hours is None else "-h" + "_".join(map(str, args.hours))
                    cached = args.cache / f"G{args.satellite}" / f"{day}{suffix}.npz"
                    if not cached.exists() and args.download and (not args.days or day in args.days):
                        print(f"download G{args.satellite} {day}", flush=True)
                        record = download_day(day, args.satellite, budget, workers=args.workers,
                                              hours=None if args.hours is None else tuple(args.hours),
                                              hour_cache=args.cache / f"G{args.satellite}" / "hours")
                        save_day(record, cached)
                    if cached.exists():
                        record = load_day(cached)
                        if record.day != day or record.provenance["satellite"] != args.satellite:
                            raise ValueError(f"Cache identity mismatch: {cached}")
                        provenance_list.append({"cache": str(cached), "coverage": record.coverage,
                                                **record.provenance})
                        yield record
                    current += timedelta(days=1)

            values, coverage = extract_features(meta, dates, shape, source_days())
            provenance = {"version": VERSION, "satellite": args.satellite, "fire": path.stem,
                          "crs": meta["crs"], "transform": meta["transform"], "sources": source_provenance,
                          "units": ["flashes/day within 4km", "flashes/day within 10km", "calendar days (cap 30)"],
                          "history_days_requested": args.history_days, "strict_complete_days": True}
            _exclusive_npz(target, channels=values, channel_names=np.array(CHANNELS), coverage=coverage,
                           dates=np.array(dates), provenance=np.array(json.dumps(provenance)))
            print(f"saved {target}; complete days={int((coverage >= COMPLETE_DAY).sum())}/{len(dates)}", flush=True)
    if not selected:
        parser.error("No selected fires found")


if __name__ == "__main__":
    main()
