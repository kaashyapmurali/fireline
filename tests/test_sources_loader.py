"""Extracted sources as extra channels: standardisation, missing flags, train/eval parity, statistics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from test_model_dataset import _cached_fire

from fireline.data.cache import open_cached
from fireline.data.extras import build_extras, extra_channels
from fireline.data.inputs import DYNAMIC_FEATURES, StatsAccumulator
from fireline.data.sources import loader
from fireline.data.sources.loader import SOURCES, configure, source_channels
from fireline.data.sources.stats import channel_stats
from fireline.eval.fire_batches import build_fire
from fireline.train.dataset import SpreadDataset, index_samples


def _write_source(root: Path, source: str, record, values: np.ndarray, coverage: np.ndarray) -> Path:
    path = root / source / str(record.year) / f"{record.fire_id}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{SOURCES[source]["array"]: values, "coverage": coverage, "dates": np.asarray(record.dates)})
    return path


def _setup(tmp_path: Path, monkeypatch, source: str = "firms", days: int = 9):
    for key in (loader.ENV_ROOT, loader.ENV_STATS, loader.ENV_CACHE):
        monkeypatch.delenv(key, raising=False)
    loader._STATS.clear()
    fire = _cached_fire(tmp_path, days=days, h=40, w=36)
    record = open_cached(fire)
    rng = np.random.default_rng(0)
    n = len(SOURCES[source]["channels"])
    values = rng.normal(2.0, 3.0, size=(days, n, 40, 36)).astype(np.float32)
    values[1, 0, :5, :5] = np.nan  # one pixel block missing in channel 0 on day 1
    coverage = np.ones(days, dtype=np.float32)
    coverage[0] = 0.0
    values[0] = np.nan  # a day without archive coverage
    _write_source(tmp_path / "extra", source, record, values, coverage)
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir()
    (stats_dir / f"{source}.json").write_text(json.dumps({"channels": list(SOURCES[source]["channels"]),
        "mean": [2.0] * n, "std": [3.0] * n, "years": [2018, 2019]}))  # fmt: skip
    configure(tmp_path / "extra", stats_dir, tmp_path / "unpacked")
    return fire, record, values


def test_firms_channels_are_standardised_with_flags(tmp_path: Path, monkeypatch) -> None:
    _, record, values = _setup(tmp_path, monkeypatch)
    out = build_extras(("firms",), record, 9)
    assert out.shape == (9, len(source_channels("firms")), 40, 36) and np.isfinite(out).all()
    expected = np.nan_to_num((values - 2.0) / 3.0, nan=0.0)
    np.testing.assert_allclose(out[:, :6], expected, rtol=1e-3, atol=2e-3)  # stored as float16
    np.testing.assert_array_equal(out[:, 6, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0])  # firms_missing = no coverage
    assert (out[1, 0, :5, :5] == 0).all()
    window = (slice(3, 20), slice(5, 30))
    np.testing.assert_array_equal(build_extras(("firms",), record, 7, window), out[:7, :, 3:20, 5:30])


def test_hrrr_group_flags(tmp_path: Path, monkeypatch) -> None:
    _, record, _ = _setup(tmp_path, monkeypatch, "hrrr")
    out = build_extras(("hrrr",), record, 9)
    assert out.shape[1] == 16 + 2
    assert out[1, 16, 0, 0] == 1 and out[1, 17, 0, 0] == 0  # NaN only in an analysis channel at that pixel
    assert out[1, 16, 20, 20] == 0 and (out[0, 16:] == 1).all()


def test_sources_train_and_eval_paths_match(tmp_path: Path, monkeypatch) -> None:
    fire, record, _ = _setup(tmp_path, monkeypatch)
    accumulator = StatsAccumulator()
    accumulator.add(record)
    stats = accumulator.result((2019,))
    extras = ("missing", "firms")
    refs = index_samples([fire], history=5)
    dataset = SpreadDataset(refs, stats, history=5, crop=None, extras=extras)
    tensors = build_fire(fire, stats, 5, extras=extras)
    assert tensors.dynamic.shape[1] == len(DYNAMIC_FEATURES) + len(extra_channels(extras))
    for i, ref in enumerate(refs):
        torch.testing.assert_close(dataset[i]["dynamic"], tensors.dynamic[ref.t - 4 : ref.t + 1], rtol=1e-6, atol=1e-6)


def test_input_day_extras_equal_the_full_history_slice(tmp_path: Path, monkeypatch) -> None:
    """Training crops build extras for the input days only (start > 0); every extra is causal, so the values must
    equal the rows start..stop-1 of the full computation from day 0, including the 16-day vegetation lookback."""
    _, record, _ = _setup(tmp_path, monkeypatch, days=30)
    names = ("missing", "history", "vegetation", "firms")
    window = (slice(3, 31), slice(2, 29))
    for stop in (5, 12, 17, 20, 30):
        full = build_extras(names, record, stop, window)
        for start in (0, 1, stop - 5, stop - 1):
            np.testing.assert_array_equal(build_extras(names, record, stop, window, start=start), full[start:])
    with pytest.raises(ValueError):
        build_extras(names, record, 5, window, start=6)


def test_warm_cache_unpacks_source_files_once(tmp_path: Path, monkeypatch) -> None:
    fire, record, _ = _setup(tmp_path, monkeypatch)
    assert loader.warm_cache(("missing", "firms"), [fire], workers=2) == 1  # only sources, not derived extras
    cached = tmp_path / "unpacked" / "firms" / str(record.year) / f"{record.fire_id}.npy"
    assert cached.exists()
    before = cached.stat().st_mtime_ns
    out = build_extras(("firms",), record, 9)  # reads the cache, does not unpack again
    assert cached.stat().st_mtime_ns == before and np.isfinite(out).all()


def test_loader_rejects_mismatches(tmp_path: Path, monkeypatch) -> None:
    _, record, _ = _setup(tmp_path, monkeypatch)
    stats_file = Path(loader.os.environ[loader.ENV_STATS]) / "firms.json"
    payload = json.loads(stats_file.read_text())
    stats_file.write_text(json.dumps({**payload, "years": [2018, 2020]}))
    loader._STATS.clear()
    with pytest.raises(ValueError):  # statistics must come from training years only
        build_extras(("firms",), record, 9)
    monkeypatch.delenv(loader.ENV_ROOT)
    with pytest.raises(RuntimeError):
        loader._setting(loader.ENV_ROOT)


def test_channel_stats_ignore_nans(tmp_path: Path, monkeypatch) -> None:
    _, record, values = _setup(tmp_path, monkeypatch)
    path = tmp_path / "extra" / "firms" / str(record.year) / f"{record.fire_id}.npz"
    result = channel_stats([path], "firms")
    hour = values[:, 5][np.isfinite(values[:, 5])].astype(np.float64)  # dense: ordinary mean and SD
    assert result["mean"][5] == pytest.approx(float(hour.mean()), rel=1e-6)
    assert result["std"][5] == pytest.approx(float(hour.std()), rel=1e-5)
    sparse = values[:, 0][np.isfinite(values[:, 0])].astype(np.float64)  # sparse: centred at 0, RMS of non-zeros
    assert result["mean"][0] == 0.0
    assert result["std"][0] == pytest.approx(float(np.sqrt((sparse[sparse != 0] ** 2).mean())), rel=1e-5)
    assert result["finite_share"][1] == pytest.approx(8 / 9)


def test_augmentation_rotates_hrrr_wind_vectors(tmp_path: Path, monkeypatch) -> None:
    """Every (east, north) pair, including HRRR's extra wind channels, turns with the image (bug found after v3-all)."""
    from fireline.data.inputs import DYNAMIC_FEATURES
    from fireline.data.samples import Sample, transform, wind_vector_indices

    channels = [*DYNAMIC_FEATURES, *extra_channels(("hrrr",))]
    pairs = wind_vector_indices(channels)
    named = {(channels[e], channels[n]) for e, n in pairs}
    assert ("wind_u", "wind_v") in named and len(pairs) == 5
    for kind in ("analysis", "forecast"):
        for name in ("afternoon", "max_speed"):
            assert (f"{kind}_{name}_u", f"{kind}_{name}_v") in named
    fire, record, _ = _setup(tmp_path, monkeypatch, "hrrr")
    accumulator = StatsAccumulator()
    accumulator.add(record)
    dataset = SpreadDataset(index_samples([fire], 5), accumulator.result((2019,)), 5, crop=32, extras=("hrrr",))
    assert dataset.vectors == pairs
    dynamic = np.zeros((1, len(channels), 4, 4), np.float32)
    e, n = channels.index("forecast_afternoon_u"), channels.index("forecast_afternoon_v")
    dynamic[:, e] = 1.0  # wind blowing east
    out = transform(Sample(dynamic, np.zeros((21, 4, 4), np.float32), np.zeros((4, 4), np.float32)), False, False, 1,
                    pairs)  # fmt: skip
    assert np.allclose(out.dynamic[:, e], 0.0) and np.allclose(out.dynamic[:, n], 1.0)  # 90 deg CCW: east -> north
