"""Load extracted external sources (``datasets/extra/<source>/<year>/<fire>.npz``) as extra input channels.

Used through ``fireline.data.extras`` (names ``firms`` and ``hrrr``), so training crops and full-fire evaluation get
identical values. Each source contributes its channels, standardised with training-year statistics
(``fireline.data.sources.stats``) and NaN -> 0 afterwards, plus missing-data flags so "no data" is never confused with
"average":

- firms: 6 channels + ``firms_missing`` (the day has no archive coverage, e.g. before NOAA-20 data in April 2018).
  ``latest_detection_hour`` is NaN where nothing was detected; ``detection_count`` (0) carries that information.
- gridmet: fm100, fm1000 (dead fuel moisture, %), vpd (kPa) + ``gridmet_missing`` (any NaN at the pixel).
- hrrr: 16 channels + ``hrrr_analysis_missing`` and ``hrrr_forecast_missing`` (any NaN in that group at the pixel,
  e.g. 18 UTC forecasts that did not reach day t+1 before HRRRv3 in mid-2018).

Configuration comes from environment variables (inherited by data-loader workers), set by the training and evaluation
CLIs: ``FIRELINE_EXTRA_ROOT`` (source files), ``FIRELINE_SOURCE_STATS`` (directory with ``<source>.json``) and
``FIRELINE_EXTRA_CACHE`` (where each fire's compressed file is unpacked once into float16 ``.npy`` for memory-mapped
reads). This module does not import the extraction code, so training images need no GRIB/projection libraries.
"""

from __future__ import annotations

import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fireline.data.convert import FireRecord

SOURCES: dict[str, dict] = {
    "firms": {
        "array": "channels",
        "channels": ("log1p_max_frp", "log1p_sum_frp", "detection_count", "noaa20_fire_mask",
                     "detected_overpass_count", "latest_detection_hour"),
        "flags": ("firms_missing",),
        # zero almost everywhere: keep 0 as 0 and scale by the RMS of the non-zero values (z-scores would put detected
        # pixels at 30-80 SD); latest_detection_hour is defined only where detected, so it is standardised normally
        "sparse": ("log1p_max_frp", "log1p_sum_frp", "detection_count", "noaa20_fire_mask", "detected_overpass_count"),
    },
    "gridmet": {
        "array": "values",
        "channels": ("fm100", "fm1000", "vpd"),
        "flags": ("gridmet_missing",),
    },
    "hrrr": {
        "array": "values",
        "channels": tuple(f"{kind}_{name}" for kind in ("analysis", "forecast") for name in (
            "afternoon_u", "afternoon_v", "max_speed", "max_speed_u", "max_speed_v", "max_gust", "min_rh",
            "max_temperature")),
        "flags": ("hrrr_analysis_missing", "hrrr_forecast_missing"),
    },
}
ENV_ROOT, ENV_STATS, ENV_CACHE = "FIRELINE_EXTRA_ROOT", "FIRELINE_SOURCE_STATS", "FIRELINE_EXTRA_CACHE"


def source_channels(source: str) -> tuple[str, ...]:
    spec = SOURCES[source]
    return (*spec["channels"], *spec["flags"])


def configure(extra_root: Path | str | None, stats_dir: Path | str | None, cache_dir: Path | str | None) -> None:
    """Set the environment for this process and its data-loader workers (None leaves a setting unchanged)."""
    for key, value in ((ENV_ROOT, extra_root), (ENV_STATS, stats_dir), (ENV_CACHE, cache_dir)):
        if value is not None:
            os.environ[key] = str(value)


def _setting(key: str) -> Path:
    if key not in os.environ:
        raise RuntimeError(f"{key} is not set; pass --extra-root/--source-stats/--extra-cache.")
    return Path(os.environ[key])


_STATS: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}


def load_stats(source: str) -> tuple[np.ndarray, np.ndarray]:
    path = _setting(ENV_STATS) / f"{source}.json"
    key = (source, str(path))
    if key not in _STATS:
        payload = json.loads(path.read_text())
        if tuple(payload["channels"]) != SOURCES[source]["channels"]:
            raise ValueError(f"{path}: channel names do not match the {source} loader")
        if any(year > 2019 for year in payload["years"]):
            raise ValueError(f"{path}: statistics must come from training years only, got {payload['years']}")
        std = np.asarray(payload["std"], dtype=np.float32)
        _STATS[key] = (np.asarray(payload["mean"], dtype=np.float32), np.where(std > 0, std, 1.0).astype(np.float32))
    return _STATS[key]


def _cached(source: str, record: FireRecord) -> tuple[np.ndarray, np.ndarray]:
    """(days, C, H, W) float16 memmap of the source values and (days,) coverage, unpacked once per fire."""
    cache = _setting(ENV_CACHE) / source / str(record.year)
    values_path, coverage_path = cache / f"{record.fire_id}.npy", cache / f"{record.fire_id}.coverage.npy"
    if not values_path.exists():
        source_path = _setting(ENV_ROOT) / source / str(record.year) / f"{record.fire_id}.npz"
        with np.load(source_path, allow_pickle=False) as data:
            dates = [str(d) for d in data["dates"]]
            if dates != list(record.dates):
                raise ValueError(f"{source_path}: dates differ from the converted fire")
            values = data[SOURCES[source]["array"]]
            expected = (len(dates), len(SOURCES[source]["channels"]), *record.fire_hour.shape[1:])
            if values.shape != expected:
                raise ValueError(f"{source_path}: shape {values.shape}, expected {expected}")
            coverage = np.asarray(data["coverage"], dtype=np.float32)
            cache.mkdir(parents=True, exist_ok=True)
            for path, array in ((coverage_path, coverage), (values_path, values.astype(np.float16))):
                with tempfile.NamedTemporaryFile(dir=cache, suffix=".npy", delete=False) as handle:
                    np.save(handle, array)
                os.replace(handle.name, path)  # concurrent workers write identical content; last one wins
    return np.load(values_path, mmap_mode="r"), np.load(coverage_path)


def warm_cache(sources: tuple[str, ...] | list[str], fire_dirs: list[Path], workers: int = 4) -> int:
    """Unpack every fire's source files into the local cache before training, so data-loader workers only read
    memory-mapped arrays (no decompression from the volume during the first epoch). Returns the number of files."""
    jobs = [(source, fire) for source in sources if source in SOURCES for fire in fire_dirs]
    with ProcessPoolExecutor(max_workers=max(workers, 1)) as pool:  # decompression is CPU-bound: processes
        list(pool.map(_warm_one, jobs, chunksize=4))
    return len(jobs)


def _warm_one(job: tuple[str, Path]) -> None:
    from fireline.data.cache import open_cached

    _cached(job[0], open_cached(job[1]))


def build_source(source: str, record: FireRecord, start: int, stop: int, window: tuple[slice, slice]) -> np.ndarray:
    """(stop - start, channels + flags, h, w) float32 for days start .. stop - 1 inside ``window`` (per-day values)."""
    values, coverage = _cached(source, record)
    raw = np.asarray(values[start:stop][..., window[0], window[1]], dtype=np.float32)
    nan = np.isnan(raw)
    mean, std = load_stats(source)
    scaled = np.nan_to_num((raw - mean[None, :, None, None]) / std[None, :, None, None], nan=0.0)
    if source == "firms":
        flags = np.broadcast_to((coverage[start:stop] == 0)[:, None, None, None], (stop - start, 1, *raw.shape[-2:]))
    elif source == "gridmet":
        flags = nan.any(1, keepdims=True)
    else:
        half = len(SOURCES["hrrr"]["channels"]) // 2
        flags = np.stack([nan[:, :half].any(1), nan[:, half:].any(1)], axis=1)
    return np.concatenate([scaled, flags.astype(np.float32)], axis=1)
