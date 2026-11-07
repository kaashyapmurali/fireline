"""Extra GRIDMET fire-weather channels on a fire's 375 m grid.

GRIDMET (Abatzoglou 2013, University of Idaho / climatologylab, public domain) is a daily ~4 km (1/24 degree) CONUS
product. WSTS already carries GRIDMET precipitation, wind, temperature, humidity, ERC and PDSI; this module adds the
fuel-moisture and dryness variables it lacks. Data come from the THREDDS NetCDF Subset Service (NCSS) of the aggregated
datasets, one small request per fire and variable (the fire's bounding box and date range only).

Channels (``values[:, c]``, float32 in memory, float16 on disk; all dense, NaN only outside the CONUS grid):

- ``fm100``  : 100-hour dead fuel moisture, percent (typically 3-30).
- ``fm1000`` : 1000-hour dead fuel moisture, percent (typically 3-30).
- ``vpd``    : mean vapour-pressure deficit, kPa (typically 0-6).

Time rule: output day ``t`` holds the GRIDMET value labelled with date ``t`` and nothing else, so it is built only from
data of that day (GRIDMET days are UTC calendar days aggregated from hourly NLDAS-2 / PRISM-based inputs; the UTC
window is the documented convention, see the report for the residual uncertainty). Nothing from day ``t+1`` is read:
requests span ``[first date, last date]`` of the fire only. Values are final (not preliminary) for 2018-2021.

Regridding: bilinear interpolation of the regular lat/lon grid at the lon/lat of each fire pixel centre, NaN when the
centre lies outside the grid's cell centres or any of the four surrounding cells is missing.
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from rasterio.warp import transform as warp_transform
from scipy.io import netcdf_file
from scipy.ndimage import map_coordinates

CHANNELS: tuple[str, ...] = ("fm100", "fm1000", "vpd")  # burning index dropped: largely ERC (in WSTS) + daily wind
NCSS_VARIABLES: dict[str, tuple[str, str]] = {
    # channel -> (aggregated dataset id, variable name inside it)
    "fm100": ("fm100", "dead_fuel_moisture_100hr"),
    "fm1000": ("fm1000", "dead_fuel_moisture_1000hr"),
    "vpd": ("vpd", "daily_mean_vapor_pressure_deficit"),
}
BASE_URL = "http://thredds.northwestknowledge.net:8080/thredds/ncss/agg_met_{dataset}_1979_CurrentYear_CONUS.nc"
MAX_YEAR = 2021
MIN_YEAR = 2018
MARGIN_DEG = 0.15  # about 4 GRIDMET cells of slack around the fire box so bilinear stencils stay inside
_EPOCH = date(1900, 1, 1)
_FILL = 32767


@dataclass(frozen=True)
class GridField:
    """One variable on a regular lat/lon grid: ``data`` is ``(days, lat, lon)`` float32 with NaN for missing."""

    days: tuple[date, ...]
    lat: np.ndarray
    lon: np.ndarray
    data: np.ndarray


Fetcher = Callable[[str, tuple[float, float, float, float], date, date], GridField]
"""``fetch(channel, (south, north, west, east), first_day, last_day)`` -> field covering those days."""


def fire_lonlat(crs: str, transform: Sequence[float], height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Lon and lat (degrees, ``(H, W)``) of the pixel centres of a north-up GDAL-style geotransform."""
    xs = transform[2] + transform[0] * (np.arange(width) + 0.5)
    ys = transform[5] + transform[4] * (np.arange(height) + 0.5)
    gx, gy = np.meshgrid(xs, ys)
    lon, lat = warp_transform(crs, "EPSG:4326", gx.ravel().tolist(), gy.ravel().tolist())
    return np.asarray(lon).reshape(height, width), np.asarray(lat).reshape(height, width)


def bounding_box(lon: np.ndarray, lat: np.ndarray, margin: float = MARGIN_DEG) -> tuple[float, float, float, float]:
    """``(south, north, west, east)`` of the pixel centres plus ``margin`` degrees."""
    return (
        float(lat.min() - margin),
        float(lat.max() + margin),
        float(lon.min() - margin),
        float(lon.max() + margin),
    )


def _axis_index(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Fractional index of ``values`` along a monotonic axis; NaN outside ``[axis[0], axis[-1]]`` range."""
    order = np.argsort(axis)
    return np.interp(values, axis[order], order.astype(np.float64), left=np.nan, right=np.nan)


def regrid(field: GridField, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Bilinear sample ``field`` at the pixel-centre ``lon``/``lat``; float32 ``(days, H, W)``, NaN where undefined."""
    row = _axis_index(field.lat, lat)
    col = _axis_index(field.lon, lon)
    outside = ~np.isfinite(row) | ~np.isfinite(col)
    coords = np.stack([np.where(outside, 0.0, row), np.where(outside, 0.0, col)])
    out = np.empty((len(field.days), *lat.shape), dtype=np.float32)
    for i in range(len(field.days)):
        # order=1 propagates NaN from any neighbouring missing cell, which is the stated behaviour.
        sampled = map_coordinates(field.data[i], coords, order=1, mode="nearest")
        out[i] = np.where(outside, np.nan, sampled)
    return out


def _decode_ncss(payload: bytes, variable: str) -> GridField:
    """Parse a NetCDF-3 NCSS response (packed int16, unsigned, 32767 = missing) into a ``GridField``."""
    with netcdf_file(io.BytesIO(payload), mmap=False) as nc:
        var = nc.variables[variable]
        raw = np.array(var[:])
        scale = float(var._attributes.get("scale_factor", 1.0))
        offset = float(var._attributes.get("add_offset", 0.0))
        # Missing codes apply to the stored (raw) values whatever their type: fm100/fm1000 arrive as float32 with
        # _FillValue 32767 (would otherwise become 3,276.7 %), vpd as int16. Interpolation then propagates NaN.
        codes = {float(_FILL)} | {float(np.asarray(var._attributes[key]).ravel()[0])
                                  for key in ("_FillValue", "missing_value") if key in var._attributes}
        if raw.dtype.kind in "iu":
            unsigned = raw.astype(raw.dtype.newbyteorder("=")).view(np.uint16 if raw.dtype.itemsize == 2 else raw.dtype)
            stored = unsigned.astype(np.float64)
        else:
            stored = raw.astype(np.float64)
        missing = ~np.isfinite(stored) | (stored >= 1e30) | np.isin(stored, list(codes))
        data = np.where(missing, np.nan, stored * scale + offset).astype(np.float32)
        days = np.array(nc.variables["day"][:], dtype=np.float64)
        lat = np.array(nc.variables["lat"][:], dtype=np.float64)
        lon = np.array(nc.variables["lon"][:], dtype=np.float64)
    when = tuple(_EPOCH + timedelta(days=round(d)) for d in days)
    return GridField(days=when, lat=lat, lon=lon, data=data.astype(np.float32))


def ncss_fetcher(retries: int = 3, timeout: float = 120.0) -> Fetcher:
    """Fetcher backed by the NCSS of the aggregated GRIDMET datasets (network)."""

    def fetch(channel: str, box: tuple[float, float, float, float], first: date, last: date) -> GridField:
        if last.year > MAX_YEAR or first.year < MIN_YEAR:
            raise ValueError(f"Dates {first}..{last} outside {MIN_YEAR}-{MAX_YEAR}.")
        dataset, variable = NCSS_VARIABLES[channel]
        south, north, west, east = box
        query = urllib.parse.urlencode(
            {
                "var": variable,
                "south": f"{south:.4f}",
                "north": f"{north:.4f}",
                "west": f"{west:.4f}",
                "east": f"{east:.4f}",
                "time_start": f"{first.isoformat()}T00:00:00Z",
                "time_end": f"{last.isoformat()}T00:00:00Z",
                "accept": "netcdf",
            }
        )
        url = f"{BASE_URL.format(dataset=dataset)}?{query}"
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(url, timeout=timeout) as response:
                    return _decode_ncss(response.read(), variable)
            except OSError:
                if attempt == retries - 1:
                    raise
                time.sleep(2.0 * (attempt + 1))
        raise RuntimeError("unreachable")

    return fetch


def extract_fire(
    meta: dict[str, Any],
    dates: Sequence[str],
    shape: tuple[int, int],
    fetch: Fetcher,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """GRIDMET channels for one fire: ``values`` float32 ``(days, C, H, W)``, ``coverage`` ``(days,)``, provenance.

    ``dates`` are the fire's ISO UTC dates; day ``i`` only uses GRIDMET date ``dates[i]``.
    """
    days = [date.fromisoformat(d) for d in dates]
    if days[-1].year > MAX_YEAR:
        raise ValueError(f"Refusing dates after {MAX_YEAR}: {dates[0]}..{dates[-1]}.")
    # WSTS 2018 fires start with a few late-2017 context days: those stay NaN (coverage 0), nothing is fetched for them
    in_period = [d for d in days if d.year >= MIN_YEAR]
    height, width = shape
    lon, lat = fire_lonlat(meta["crs"], meta["transform"], height, width)
    box = bounding_box(lon, lat)
    values = np.full((len(days), len(CHANNELS), height, width), np.nan, dtype=np.float32)
    provenance: dict[str, Any] = {"bbox_south_north_west_east": box, "datasets": {}}
    for c, channel in enumerate(CHANNELS):
        if not in_period:
            break
        field = fetch(channel, box, in_period[0], in_period[-1])
        provenance["datasets"][channel] = BASE_URL.format(dataset=NCSS_VARIABLES[channel][0])
        by_date = {d: i for i, d in enumerate(field.days)}
        needed = [d for d in days if d in by_date]
        if not needed:
            continue
        sub = GridField(
            days=tuple(needed),
            lat=field.lat,
            lon=field.lon,
            data=field.data[[by_date[d] for d in needed]],
        )
        sampled = regrid(sub, lon, lat)
        for i, d in enumerate(needed):
            values[days.index(d), c] = sampled[i]
    coverage = np.isfinite(values).mean(axis=(1, 2, 3)).astype(np.float32)
    return values, coverage, provenance


def write_fire(
    path: Path, values: np.ndarray, coverage: np.ndarray, dates: Sequence[str], provenance: dict[str, Any]
) -> None:
    """Write one fire's npz atomically; never overwrites."""
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            values=values.astype(np.float16),
            coverage=coverage,
            dates=np.array(list(dates)),
            channels=np.array(CHANNELS),
            provenance=json.dumps(provenance),
        )
    tmp.rename(path)


def run(data: Path, years: Sequence[int], out: Path, fires: Sequence[str] | None, fetch: Fetcher) -> list[str]:
    """Extract every fire of ``years`` (or only ``fires``) that has no output yet; returns written fire ids."""
    written: list[str] = []
    for year in years:
        if not MIN_YEAR <= year <= MAX_YEAR:
            raise SystemExit(f"Year {year} not allowed ({MIN_YEAR}-{MAX_YEAR}).")
        for src in sorted((data / str(year)).glob("*.npz")):
            fire_id = src.stem
            if fires and fire_id not in fires and fire_id.removeprefix("fire_") not in fires:
                continue
            dest = out / str(year) / f"{fire_id}.npz"
            if dest.exists():
                continue
            with np.load(src) as z:
                meta = json.loads(str(z["meta"]))
                dates = [str(d) for d in z["dates"]]
                shape = (int(z["fire_hour"].shape[1]), int(z["fire_hour"].shape[2]))
            values, coverage, provenance = extract_fire(meta, dates, shape, fetch)
            stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            provenance.update(fire_id=fire_id, source_file=str(src), retrieved_utc=stamp)
            write_fire(dest, values, coverage, dates, provenance)
            written.append(fire_id)
            print(f"{year}/{fire_id}: {len(dates)} days, coverage min {coverage.min():.2f}", flush=True)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fire", nargs="*", default=None)
    args = parser.parse_args()
    run(args.data, args.years, args.out, args.fire, ncss_fetcher())


if __name__ == "__main__":
    main()
