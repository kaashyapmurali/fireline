from __future__ import annotations

from pathlib import Path

import torch
from test_model_dataset import _cached_fire

from fireline.data.cache import open_cached
from fireline.data.inputs import DYNAMIC_FEATURES, STATIC_FEATURES, StatsAccumulator
from fireline.eval.fire_batches import build_fire
from fireline.jepa.model import (
    FLAG_CHANNEL,
    OBSERVATION_CHANNELS,
    MaskedJEPA,
    apply_mask,
    block_mask,
)
from fireline.jepa.pretrain import EXTRAS, check_statistics, gate_failures
from fireline.models.spread import FIRE_CHANNEL, SpreadModel
from fireline.train.dataset import SpreadDataset, index_samples

CHANNELS = len(DYNAMIC_FEATURES) + 1  # dynamic + obs_masked flag


def _batch(b: int = 3, h: int = 64, w: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    dynamic = torch.randn(b, 6, CHANNELS, h, w)
    dynamic[:, :, FIRE_CHANNEL] = 0
    dynamic[:, :, FLAG_CHANNEL] = 0
    dynamic[:, -3:, FIRE_CHANNEL, 20:30, 20:30] = 1
    return dynamic, torch.randn(b, len(STATIC_FEATURES), h, w)


def test_block_mask_reaches_ratio_prefers_fire_and_is_reproducible() -> None:
    fire = torch.zeros(4, 128, 128, dtype=torch.bool)
    fire[:, 60:68, 60:68] = True  # cell (7, 7)
    first = block_mask(fire, (0.3, 0.3), fire_bias=1.0, generator=torch.Generator().manual_seed(0))
    again = block_mask(fire, (0.3, 0.3), fire_bias=1.0, generator=torch.Generator().manual_seed(0))
    assert first.shape == (4, 16, 16) and torch.equal(first, again)
    assert (first.float().mean((1, 2)) >= 0.3).all() and first[:, 7, 7].all()  # every sample hides its fire cell
    none = block_mask(torch.zeros(2, 64, 64, dtype=torch.bool), (0.25, 0.5), generator=torch.Generator().manual_seed(1))
    assert (none.float().mean((1, 2)) >= 0.25).all()  # no fire: blocks placed uniformly


def test_apply_mask_hides_only_observations_on_hidden_cells() -> None:
    day = torch.randn(2, CHANNELS, 32, 40)
    day[:, FLAG_CHANNEL] = 0
    cells = torch.zeros(2, 4, 5, dtype=torch.bool)
    cells[0, 1, 2] = True
    out = apply_mask(day, cells)
    block = (0, slice(None), slice(8, 16), slice(16, 24))
    assert (out[0, list(OBSERVATION_CHANNELS), 8:16, 16:24] == 0).all() and (out[0, FLAG_CHANNEL, 8:16, 16:24] == 1).all()
    other = [c for c in range(CHANNELS) if c not in OBSERVATION_CHANNELS and c != FLAG_CHANNEL]
    torch.testing.assert_close(out[block[0], other][:, 8:16, 16:24], day[block[0], other][:, 8:16, 16:24])
    outside = torch.ones(2, 32, 40, dtype=torch.bool)
    outside[0, 8:16, 16:24] = False
    torch.testing.assert_close(out.movedim(1, -1)[outside], day.movedim(1, -1)[outside])


def test_loss_starts_at_baseline_and_trains_online_parts_only() -> None:
    torch.manual_seed(0)
    model = MaskedJEPA(history=5, mask_prob=1.0)
    dynamic, static = _batch()
    loss, stats = model.loss(dynamic, static, torch.Generator().manual_seed(0))
    assert abs(stats["spatial"] - 1.0) < 1e-4 and abs(stats["temporal"] - 1.0) < 1e-4  # zero change at init
    assert stats["hidden_fraction"] > 0.2 and stats["hidden_near_fire_cells"] > 0
    loss.backward()
    assert all(p.grad is None for p in model.target_encoder.parameters())
    for part in (model.encoder, model.spatial, model.temporal):
        assert all(p.grad is not None for p in part.parameters())


def test_unmasked_samples_give_a_zero_spatial_term() -> None:
    model = MaskedJEPA(history=5, mask_prob=0.0)
    loss, stats = model.loss(*_batch(), torch.Generator().manual_seed(0))
    assert stats["spatial"] == 0.0 and stats["hidden_fraction"] == 0.0 and torch.isfinite(loss)


def test_pretrained_encoder_loads_into_the_spread_model_for_fine_tuning() -> None:
    jepa = MaskedJEPA(history=5)
    spread = SpreadModel(history=5, extra_channels=1)
    spread.encoder.load_state_dict(jepa.encoder.state_dict())
    dynamic, static = _batch(b=1)
    assert spread(dynamic[:, :5], static).shape == (1, 64, 64)
    assert all(p.requires_grad for p in spread.parameters())  # fine-tuning trains everything


def test_dataset_and_checks_on_a_fire(tmp_path: Path) -> None:
    fire_dir = _cached_fire(tmp_path, days=10, h=40, w=36)
    accumulator = StatsAccumulator()
    accumulator.add(open_cached(fire_dir))
    stats = accumulator.result((2019,))
    item = SpreadDataset(index_samples([fire_dir], 5), stats, 5, crop=32, next_day=True, extras=EXTRAS)[0]
    assert item["dynamic"].shape[:2] == (6, CHANNELS) and (item["dynamic"][:, FLAG_CHANNEL] == 0).all()
    model = MaskedJEPA(history=5)
    checks = check_statistics(model, [build_fire(fire_dir, stats, 5, extras=EXTRAS)], torch.device("cpu"), amp=False)
    assert 1 <= checks["effective_rank"] <= checks["latent_dim"] == 128
    assert checks["hidden_fraction"] > 0
    assert abs(checks["temporal_over_copy_all"] - 1.0) < 1e-4  # untrained: prediction equals the baseline
    if checks["hidden_near_fire_cells"]:
        assert abs(checks["spatial_over_baseline_near_fire"] - 1.0) < 1e-4
        assert checks["spatial_over_yesterday_near_fire"] > 0


def test_gate_rules() -> None:
    good = {"effective_rank": 100.0, "min_channel_std": 0.2, "spatial_over_baseline_near_fire": 0.7,
            "temporal_over_copy_near_fire": 0.66}  # fmt: skip
    assert gate_failures(good, 32, 0.9, 0.9) == []
    assert len(gate_failures({**good, "effective_rank": 10.0, "spatial_over_baseline_near_fire": 0.95}, 32, 0.9, 0.9)) == 2
    assert gate_failures({**good, "temporal_over_copy_near_fire": float("nan")}, 32, 0.9, 0.9)  # NaN fails


def test_fire_subset_is_fixed_by_its_own_seed() -> None:
    import pytest

    from fireline.train.supervised import fire_subset

    paths = [Path(f"fire_{i}.npz") for i in range(250)]
    a, b = fire_subset(paths, 0.1, 0), fire_subset(paths, 0.1, 0)
    assert a == b and len(a) == 25 and a == sorted(a, key=paths.index)
    assert fire_subset(paths, 0.1, 1) != a and fire_subset(paths, 1.0, 0) == paths
    with pytest.raises(ValueError):
        fire_subset(paths, 0.0, 0)


def test_helpers_collapse_measures_near_fire_and_schedule() -> None:
    from fireline.jepa.model import effective_rank, momentum_schedule, near_fire_cells, variance_covariance

    collapsed = torch.ones(500, 16) + 1e-3 * torch.randn(500, 16)
    healthy = torch.randn(500, 16)
    assert effective_rank(healthy) > 12 and variance_covariance(collapsed)[0] > 0.9
    assert variance_covariance(healthy)[0] < 0.1
    today = torch.zeros(1, 64, 64, dtype=torch.bool)
    today[0, 0, 0] = True
    assert near_fire_cells(today, torch.zeros_like(today), radius=1).sum() == 4
    assert momentum_schedule(0, 100) == 0.996 and momentum_schedule(100, 100) == 1.0
