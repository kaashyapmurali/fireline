"""Extra per-day input channels, built from a fire's record (and cached source files) and appended after the standard
dynamic features. One registry serves training crops (``SpreadDataset``) and full-fire evaluation (``fire_batches``),
so both paths compute identical values.

Each extra is computed for days ``0 .. stop - 1`` of the fire inside a spatial window and the caller keeps the last
``history`` days, so causal extras (which may look at earlier days) see exactly what they would at inference. Values are
raw (not standardised) and finite.

- ``history``: ``fireline.data.history_features`` (burned before, days since fire).
- ``missing``: missing-data flags per day: the fire map is unobserved (``fireline.data.gaps.unobserved_days``,
  causal), vegetation composite missing (NDVI NaN), reflectance missing (any of M11/I2/I1 NaN), weather missing
  (any GRIDMET channel NaN). Missing values themselves are still filled with the training mean by standardisation;
  the flags let the model tell "missing" from "average" and "unobserved" from "no fire".
- ``vegetation``: leak-free vegetation from the daily VIIRS reflectance already in WSTS: daily NDVI from day d's red
  (I1) and near-infrared (I2), the maximum daily NDVI over the trailing ``VEG_WINDOW`` days (d - 15 .. d; past only,
  unlike the WSTS 16-day composites, whose window reaches 8-15 days past d), days since the last valid daily value
  (scaled to 0..1) and a flag for no valid value in the window. Values are NDVI (-1..1); missing -> 0 plus the flag.
- ``firms``, ``hrrr``: extracted external sources with their own missing-data flags (``fireline.data.sources.loader``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from fireline.data.convert import FireRecord
from fireline.data.gaps import daily_counts, unobserved_days
from fireline.data.history_features import HISTORY_FEATURES, fire_history
from fireline.data.inputs import FULL, Window
from fireline.data.schema import DYNAMIC_CHANNELS, NO_FIRE
from fireline.data.sources.loader import build_source, source_channels

REFLECTANCE = ("viirs_m11", "viirs_i2", "viirs_i1")
WEATHER = ("precipitation", "wind_speed", "wind_direction", "temperature_min", "temperature_max",
           "energy_release_component", "specific_humidity")  # fmt: skip
MISSING_FEATURES = ("fire_unobserved", "vegetation_missing", "reflectance_missing", "weather_missing")


def _history(record: FireRecord, stop: int, window: Window) -> np.ndarray:
    past = np.asarray(record.fire_hour[:stop][(slice(None), *window)]) != NO_FIRE
    return fire_history(past)


_COUNTS: dict[tuple, np.ndarray] = {}


def fire_counts(record: FireRecord) -> np.ndarray:
    """Daily fire-pixel counts over the whole image, cached per fire (crops would otherwise re-read every day)."""
    key = (record.fire_id, record.year, tuple(record.fire_hour.shape))
    if key not in _COUNTS:
        _COUNTS[key] = daily_counts(np.asarray(record.fire_hour) != NO_FIRE)
    return _COUNTS[key]


def _missing(record: FireRecord, stop: int, window: Window) -> np.ndarray:
    unobserved = unobserved_days(fire_counts(record)[:stop])  # causal: day d uses days before d only
    dynamic = np.asarray(record.dynamic[:stop][..., window[0], window[1]], dtype=np.float32)
    nan = np.isnan(dynamic)
    pick = lambda names: nan[:, [DYNAMIC_CHANNELS.index(n) for n in names]].any(1)
    out = np.empty((stop, len(MISSING_FEATURES), *dynamic.shape[-2:]), dtype=np.float32)
    out[:, 0] = unobserved[:, None, None]
    out[:, 1] = nan[:, DYNAMIC_CHANNELS.index("ndvi")]
    out[:, 2] = pick(REFLECTANCE)
    out[:, 3] = pick(WEATHER)
    return out


VEG_WINDOW = 16
VEGETATION_FEATURES = ("ndvi_daily", "ndvi_trailing_max", "ndvi_days_since_valid", "ndvi_trailing_missing")


def _vegetation(record: FireRecord, stop: int, window: Window) -> np.ndarray:
    def band(name: str) -> np.ndarray:
        return np.asarray(record.dynamic[:stop, DYNAMIC_CHANNELS.index(name)][..., window[0], window[1]], np.float64)

    red, nir = band("viirs_i1"), band("viirs_i2")
    total = red + nir
    with np.errstate(invalid="ignore", divide="ignore"):
        daily = np.where(np.isfinite(total) & (total > 0), (nir - red) / total, np.nan)
    daily = np.where((daily >= -1) & (daily <= 1), daily, np.nan)
    out = np.zeros((stop, len(VEGETATION_FEATURES), *daily.shape[-2:]), dtype=np.float32)
    last_valid = np.full(daily.shape[-2:], -10**6)
    for d in range(stop):
        trailing = daily[max(0, d - VEG_WINDOW + 1) : d + 1]
        valid = np.isfinite(trailing).any(0)
        best = np.where(valid, np.nanmax(np.where(np.isfinite(trailing), trailing, -np.inf), axis=0), np.nan)
        last_valid = np.where(np.isfinite(daily[d]), d, last_valid)
        out[d, 0] = np.nan_to_num(daily[d], nan=0.0)
        out[d, 1] = np.nan_to_num(best, nan=0.0)
        out[d, 2] = np.minimum(d - last_valid, VEG_WINDOW) / VEG_WINDOW
        out[d, 3] = ~valid
    return out


@dataclass(frozen=True)
class Extra:
    channels: tuple[str, ...]
    build: Callable[[FireRecord, int, Window], np.ndarray]  # (record, stop, window) -> (stop, C, h, w) float32


EXTRAS: dict[str, Extra] = {
    "history": Extra(HISTORY_FEATURES, _history),
    "missing": Extra(MISSING_FEATURES, _missing),
    "vegetation": Extra(VEGETATION_FEATURES, _vegetation),
    # extracted external sources (fireline.data.sources.loader): standardised channels + missing-data flags
    "firms": Extra(source_channels("firms"), lambda record, stop, window: build_source("firms", record, stop, window)),
    "hrrr": Extra(source_channels("hrrr"), lambda record, stop, window: build_source("hrrr", record, stop, window)),
    "gridmet": Extra(source_channels("gridmet"),
                     lambda record, stop, window: build_source("gridmet", record, stop, window)),
}


def extra_channels(names: tuple[str, ...] | list[str]) -> list[str]:
    for name in names:
        if name not in EXTRAS:
            raise ValueError(f"Unknown extra {name!r}; known: {sorted(EXTRAS)}")
    return [c for name in names for c in EXTRAS[name].channels]


def build_extras(names: tuple[str, ...] | list[str], record: FireRecord, stop: int, window: Window = FULL) -> np.ndarray:
    """(stop, C, h, w) float32: the named extras for days 0 .. stop - 1 inside ``window``, in the given order."""
    extra_channels(names)
    if not names:
        h = len(range(*window[0].indices(record.fire_hour.shape[1])))
        w = len(range(*window[1].indices(record.fire_hour.shape[2])))
        return np.zeros((stop, 0, h, w), dtype=np.float32)
    return np.concatenate([EXTRAS[name].build(record, stop, window) for name in names], axis=1).astype(np.float32)
