"""Extra per-day input channels, built from a fire's record (and cached source files) and appended after the standard
dynamic features. One registry serves training crops (``SpreadDataset``) and full-fire evaluation (``fire_batches``),
so both paths compute identical values.

Each extra is computed for days ``start .. stop - 1`` of the fire inside a spatial window. Every extra is causal: day
d's values depend only on days 0..d, so a training crop (``start = t - history + 1``) gets exactly the values that the
full-fire evaluation (``start = 0``) computes for the same days. Builders read only what they need: per-day extras read
days start..stop - 1, the trailing vegetation window reads ``VEG_WINDOW - 1`` days more, and the fire history reads
the fire masks from day 0. Values are raw (not standardised) and finite.

- ``history``: ``fireline.data.history_features`` (burned before, days since fire).
- ``missing``: missing-data flags per day: the fire map is unobserved (``fireline.data.gaps.unobserved_days``,
  causal), vegetation composite missing (NDVI NaN), reflectance missing (any of M11/I2/I1 NaN), weather missing
  (any GRIDMET channel NaN). Missing values themselves are still filled with the training mean by standardisation;
  the flags let the model tell "missing" from "average" and "unobserved" from "no fire".
- ``vegetation``: leak-free vegetation from the daily VIIRS reflectance already in WSTS: daily NDVI from day d's red
  (I1) and near-infrared (I2), the maximum daily NDVI over the trailing ``VEG_WINDOW`` days (d - 15 .. d; past only,
  unlike the WSTS 16-day composites, whose window reaches 8-15 days past d), days since the last valid daily value
  (scaled to 0..1) and a flag for no valid value in the window. Values are NDVI (-1..1); missing -> 0 plus the flag.
- ``obs_masked``: one all-zero channel, the "observation masked" flag of masked JEPA pretraining
  (``fireline.models.masked_jepa``). Real inputs are never masked, so it is 0 in supervised training and evaluation;
  it keeps the encoder's input layout identical between pretraining and fine-tuning.
- ``firms``, ``hrrr``: extracted external sources with their own missing-data flags (``fireline.data.sources.loader``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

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


def _history(record: FireRecord, start: int, stop: int, window: Window) -> np.ndarray:
    past = np.asarray(record.fire_hour[:stop][(slice(None), *window)]) != NO_FIRE  # needs every earlier day
    return fire_history(past)[start:]


_COUNTS: dict[tuple, np.ndarray] = {}


def fire_counts(record: FireRecord) -> np.ndarray:
    """Daily fire-pixel counts over the whole image, cached per fire (crops would otherwise re-read every day)."""
    key = (record.fire_id, record.year, tuple(record.fire_hour.shape))
    if key not in _COUNTS:
        _COUNTS[key] = daily_counts(np.asarray(record.fire_hour) != NO_FIRE)
    return _COUNTS[key]


def _missing(record: FireRecord, start: int, stop: int, window: Window) -> np.ndarray:
    unobserved = unobserved_days(fire_counts(record)[:stop])[start:]  # causal: day d uses days before d only
    nan = np.isnan(np.asarray(record.dynamic[start:stop][..., window[0], window[1]]))
    pick = lambda names: nan[:, [DYNAMIC_CHANNELS.index(n) for n in names]].any(1)
    out = np.empty((stop - start, len(MISSING_FEATURES), *nan.shape[-2:]), dtype=np.float32)
    out[:, 0] = unobserved[:, None, None]
    out[:, 1] = nan[:, DYNAMIC_CHANNELS.index("ndvi")]
    out[:, 2] = pick(REFLECTANCE)
    out[:, 3] = pick(WEATHER)
    return out


VEG_WINDOW = 16
VEGETATION_FEATURES = ("ndvi_daily", "ndvi_trailing_max", "ndvi_days_since_valid", "ndvi_trailing_missing")


def _vegetation(record: FireRecord, start: int, stop: int, window: Window) -> np.ndarray:
    # Days lo .. stop - 1 suffice: the trailing window of day d >= start starts at d - VEG_WINDOW + 1 >= lo, and a last
    # valid day before lo is more than VEG_WINDOW - 1 days back, where "days since valid" is capped anyway.
    lo = max(0, start - VEG_WINDOW + 1)

    def band(name: str) -> np.ndarray:
        return np.asarray(record.dynamic[lo:stop, DYNAMIC_CHANNELS.index(name)][..., window[0], window[1]], np.float64)

    red, nir = band("viirs_i1"), band("viirs_i2")
    total = red + nir
    with np.errstate(invalid="ignore", divide="ignore"):
        daily = np.where(np.isfinite(total) & (total > 0), (nir - red) / total, np.nan)
    daily = np.where((daily >= -1) & (daily <= 1), daily, np.nan)
    out = np.zeros((stop - start, len(VEGETATION_FEATURES), *daily.shape[-2:]), dtype=np.float32)
    last_valid = np.full(daily.shape[-2:], -10**6)
    for d in range(lo, stop):  # absolute day d is row d - lo of daily, row d - start of out
        last_valid = np.where(np.isfinite(daily[d - lo]), d, last_valid)
        if d < start:
            continue
        trailing = daily[max(lo, d - VEG_WINDOW + 1) - lo : d + 1 - lo]
        valid = np.isfinite(trailing).any(0)
        best = np.where(valid, np.nanmax(np.where(np.isfinite(trailing), trailing, -np.inf), axis=0), np.nan)
        out[d - start, 0] = np.nan_to_num(daily[d - lo], nan=0.0)
        out[d - start, 1] = np.nan_to_num(best, nan=0.0)
        out[d - start, 2] = np.minimum(d - last_valid, VEG_WINDOW) / VEG_WINDOW
        out[d - start, 3] = ~valid
    return out


def _obs_masked(record: FireRecord, start: int, stop: int, window: Window) -> np.ndarray:
    h = len(range(*window[0].indices(record.fire_hour.shape[1])))
    w = len(range(*window[1].indices(record.fire_hour.shape[2])))
    return np.zeros((stop - start, 1, h, w), dtype=np.float32)


@dataclass(frozen=True)
class Extra:
    channels: tuple[str, ...]
    build: Callable[[FireRecord, int, int, Window], np.ndarray]  # (record, start, stop, window) -> (stop-start, C, h, w)


EXTRAS: dict[str, Extra] = {
    "history": Extra(HISTORY_FEATURES, _history),
    "missing": Extra(MISSING_FEATURES, _missing),
    "vegetation": Extra(VEGETATION_FEATURES, _vegetation),
    "obs_masked": Extra(("obs_masked",), _obs_masked),
    # extracted external sources (fireline.data.sources.loader): standardised channels + missing-data flags
    **{source: Extra(source_channels(source), partial(build_source, source)) for source in ("firms", "hrrr", "gridmet")},
}


def extra_channels(names: tuple[str, ...] | list[str]) -> list[str]:
    for name in names:
        if name not in EXTRAS:
            raise ValueError(f"Unknown extra {name!r}; known: {sorted(EXTRAS)}")
    return [c for name in names for c in EXTRAS[name].channels]


def build_extras(names: tuple[str, ...] | list[str], record: FireRecord, stop: int, window: Window = FULL,
                 start: int = 0) -> np.ndarray:  # fmt: skip
    """(stop - start, C, h, w) float32: the named extras for days start .. stop - 1 inside ``window``, in order."""
    extra_channels(names)
    if not 0 <= start <= stop:
        raise ValueError(f"Need 0 <= start <= stop, got {start}, {stop}")
    if not names:
        h = len(range(*window[0].indices(record.fire_hour.shape[1])))
        w = len(range(*window[1].indices(record.fire_hour.shape[2])))
        return np.zeros((stop - start, 0, h, w), dtype=np.float32)
    parts = [EXTRAS[name].build(record, start, stop, window) for name in names]
    return np.concatenate(parts, axis=1).astype(np.float32)
