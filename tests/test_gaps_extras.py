"""Data v3, phase A: detection gaps (labels and causal input flags) and the extra-channel registry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from test_model_dataset import _cached_fire

from fireline.data.cache import open_cached
from fireline.data.extras import EXTRAS, MISSING_FEATURES, build_extras, extra_channels
from fireline.data.gaps import MIN_ACTIVE, daily_counts, gap_targets, unobserved_days
from fireline.data.inputs import DYNAMIC_FEATURES, StatsAccumulator
from fireline.data.schema import DYNAMIC_CHANNELS
from fireline.eval.fire_batches import build_fire
from fireline.train.dataset import SpreadDataset, gap_target_flags, index_samples


def test_gap_targets_need_activity_on_both_sides() -> None:
    a = MIN_ACTIVE * 4
    counts = np.array([a, a, 0, a, a, a, 0, 0, 0, 0, a, a])
    gaps = gap_targets(counts)
    assert gaps.tolist()[2] is True  # Dixie-like: empty day between two active days
    assert not gaps[6] and not gaps[7]  # fire stops: nothing after within the window -> not a gap
    assert not gaps[0] and not gaps[-1]  # edges cannot be judged
    assert not gap_targets(np.array([10, 10, 0, 10, 10])).any()  # too little activity around


def test_unobserved_days_are_causal() -> None:
    rng = np.random.default_rng(0)
    counts = rng.integers(0, 400, size=30)
    counts[[7, 15]] = 0
    full = unobserved_days(counts)
    for stop in range(1, 31):  # truncating the future never changes earlier flags
        np.testing.assert_array_equal(unobserved_days(counts[:stop]), full[:stop])
    assert full[7] == (max(counts[5:7]) >= MIN_ACTIVE)


def test_daily_counts() -> None:
    mask = np.zeros((3, 4, 4), dtype=bool)
    mask[1, :2, :2] = True
    np.testing.assert_array_equal(daily_counts(mask), [0, 4, 0])


def _stats(fire: Path):
    accumulator = StatsAccumulator()
    accumulator.add(open_cached(fire))
    return accumulator.result((2019,))


def test_missing_flags_follow_nans(tmp_path: Path) -> None:
    record = open_cached(_cached_fire(tmp_path, days=9, h=40, w=36))
    out = build_extras(("missing",), record, 9)
    assert out.shape == (9, len(MISSING_FEATURES), 40, 36) and np.isfinite(out).all()
    ndvi = np.isnan(np.asarray(record.dynamic[:, DYNAMIC_CHANNELS.index("ndvi")]))
    np.testing.assert_array_equal(out[:, 1] > 0.5, ndvi)
    assert set(np.unique(out)) <= {0.0, 1.0}


def test_extras_registry_order_and_unknown(tmp_path: Path) -> None:
    assert extra_channels(("history", "missing")) == [*EXTRAS["history"].channels, *MISSING_FEATURES]
    with pytest.raises(ValueError):
        extra_channels(("nope",))
    record = open_cached(_cached_fire(tmp_path, days=9, h=40, w=36))
    window = (slice(5, 21), slice(3, 30))
    both = build_extras(("history", "missing"), record, 7, window)
    np.testing.assert_array_equal(both[:, :2], build_extras(("history",), record, 7, window))
    np.testing.assert_array_equal(both, build_extras(("history", "missing"), record, 7)[..., 5:21, 3:30])


def test_extras_train_and_eval_paths_match(tmp_path: Path) -> None:
    fire = _cached_fire(tmp_path, days=10, h=40, w=36)
    stats = _stats(fire)
    refs = index_samples([fire], history=5)
    extras = ("history", "missing")
    dataset = SpreadDataset(refs, stats, history=5, crop=None, extras=extras)
    tensors = build_fire(fire, stats, 5, extras=extras)
    assert tensors.dynamic.shape[1] == len(DYNAMIC_FEATURES) + len(extra_channels(extras))
    for i, ref in enumerate(refs):
        torch.testing.assert_close(dataset[i]["dynamic"], tensors.dynamic[ref.t - 4 : ref.t + 1], rtol=1e-6, atol=1e-6)
    legacy = SpreadDataset(refs, stats, history=5, crop=None, history_channels=True)
    assert legacy.extras == ("history",)


def test_gap_target_flags_match_gap_targets(tmp_path: Path) -> None:
    fire = _cached_fire(tmp_path, days=10, h=40, w=36)
    refs = index_samples([fire], history=5)
    masks = np.load(fire / "fire_hour.npy") != 255
    expected = gap_targets(daily_counts(masks))
    np.testing.assert_array_equal(gap_target_flags(refs), [expected[r.t + 1] for r in refs])


def test_ring_evaluation_reports_gap_free_results(tmp_path: Path) -> None:
    from fireline.eval.rings import evaluate

    fire = _cached_fire(tmp_path, days=10, h=40, w=36)
    result = evaluate({}, [fire], _stats(fire), torch.device("cpu"), workers=0, cells=(8,))
    assert result["samples"] > 0 and 0 <= result["gap_target_samples"] <= result["samples"]
    assert set(result["results_no_gaps"]) == set(result["results"]) == {"persistence", "neighbourhood"}
    assert set(result["cells_no_gaps"]) == {"8 px"}
    if result["gap_target_samples"] == 0:  # nothing excluded: both versions must agree exactly
        assert result["results_no_gaps"] == result["results"]


def test_vegetation_is_causal_and_matches_daily_ndvi(tmp_path: Path) -> None:
    from fireline.data.extras import VEG_WINDOW, VEGETATION_FEATURES

    record = open_cached(_cached_fire(tmp_path, days=9, h=40, w=36))
    out = build_extras(("vegetation",), record, 9)
    assert out.shape == (9, len(VEGETATION_FEATURES), 40, 36) and np.isfinite(out).all()
    for stop in (3, 6):  # the trailing composite never looks ahead
        np.testing.assert_array_equal(build_extras(("vegetation",), record, stop), out[:stop])
    red = np.asarray(record.dynamic[:, DYNAMIC_CHANNELS.index("viirs_i1")], np.float64)
    nir = np.asarray(record.dynamic[:, DYNAMIC_CHANNELS.index("viirs_i2")], np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        daily = (nir - red) / (nir + red)
    ok = np.isfinite(daily) & (np.abs(daily) <= 1)
    np.testing.assert_allclose(out[:, 0][ok], daily[ok], rtol=1e-5, atol=1e-6)
    assert out[:, 1].max() <= 1 and out[:, 2].max() <= 1 and VEG_WINDOW == 16
    trailing = np.where(ok, daily, -np.inf)[: 5].max(0)  # day 4 sees days 0..4
    np.testing.assert_allclose(out[4, 1][np.isfinite(trailing)], trailing[np.isfinite(trailing)], rtol=1e-5)


def test_dropped_features_do_not_affect_the_model() -> None:
    from fireline.models.spread import SpreadModel, drop_feature_channels

    zero = drop_feature_channels(["ndvi", "evi2"])
    model = SpreadModel(history=5, zero_channels=zero).eval()
    dynamic = torch.randn(1, 5, len(DYNAMIC_FEATURES), 32, 32)
    static = torch.randn(1, 21, 32, 32)
    changed = dynamic.clone()
    changed[:, :, list(zero)] += 5.0
    with torch.no_grad():
        torch.testing.assert_close(model(dynamic, static), model(changed, static))
    plain = SpreadModel(history=5)
    plain.load_state_dict(model.state_dict())  # the mask is not part of saved weights
    with pytest.raises(ValueError):
        drop_feature_channels(["active_fire"])
