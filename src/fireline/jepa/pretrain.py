"""Masked JEPA pretraining (``fireline.jepa.model``) on the training years, with checks on validation fires.

    python -m fireline.jepa.pretrain --data DIR --stats STATS.json --cache-dir CACHE --output RUN_DIR [--gate] [options]

Writes ``config.json``, ``metrics.jsonl`` (per epoch: losses; every ``--eval-every`` epochs: checks), ``jepa.pt``
and ``encoder.pt`` (context encoder, for ``train.supervised --init-encoder ... --extras obs_masked``). Refuses an
existing ``--output``. No supervised loss; fire detections set the near-fire loss weights, the mask placement and the
crop sampling. No checkpoint is selected on validation.

Checks on full validation images (padded cells excluded), with masks drawn from a fixed seed (same masks every time):
- collapse: effective rank and the smallest per-channel std of today's context latents (masked inputs).
- spatial: on hidden cells, error of the prediction / error of "today as seen" (no prediction), near fire and overall,
  and / error of yesterday's clean latent (persistence, the stronger baseline).
- temporal: error of the prediction of tomorrow / error of "tomorrow = today as seen", near fire and overall.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from fireline.baselines.persistence import fire_paths
from fireline.data.cache import materialize_all
from fireline.data.inputs import Stats
from fireline.eval.fire_batches import FireTensors, iterate_fires
from fireline.jepa.model import (
    FORECAST_CHANNELS,
    STRIDE,
    MaskedJEPA,
    apply_mask,
    block_mask,
    channel_layer_norm,
    effective_rank,
    momentum_schedule,
)
from fireline.jepa.model import near_fire_cells as near_cells
from fireline.train.dataset import SpreadDataset, index_samples, worker_init
from fireline.train.supervised import check_cache_disk, pick_device, to_device

EXTRAS = ("obs_masked",)


class _Sums:
    def __init__(self) -> None:
        self.values: dict[str, float] = {}

    def add(self, key: str, error: torch.Tensor, mask: torch.Tensor) -> None:
        self.values[key] = self.values.get(key, 0.0) + float(error[mask].sum())
        self.values[key + "_n"] = self.values.get(key + "_n", 0.0) + float(mask.sum())

    def mean(self, key: str) -> float:
        return self.values.get(key, 0.0) / max(self.values.get(key + "_n", 0.0), 1.0)

    def ratio(self, key: str, base: str) -> float:
        return self.values.get(key, 0.0) / max(self.values.get(base, 0.0), 1e-12)


@torch.no_grad()
def check_statistics(model: MaskedJEPA, fires, device: torch.device, amp: bool, max_rank_cells: int = 20_000,
                     seed: int = 0) -> dict:  # fmt: skip
    model.eval()
    history = model.history
    generator = torch.Generator().manual_seed(seed)
    sums = _Sums()
    cells: list[torch.Tensor] = []
    hidden_cells = 0
    total_cells = 0
    for fire in fires:
        fire: FireTensors
        if not fire.targets:
            continue
        dynamic, static = fire.dynamic.to(device), fire.static.to(device)
        first, last = min(fire.targets) - history + 1, max(fire.targets) + 1
        days = torch.cat([dynamic[first : last + 1], static.expand(last + 1 - first, -1, -1, -1)], dim=1)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            context = torch.cat([model.encoder(chunk)[-1] for chunk in days.split(8)]).float()
            clean = channel_layer_norm(torch.cat([model.target_encoder(chunk)[-1] for chunk in days.split(8)]).float())
        valid = F.avg_pool2d(fire.valid.float().to(device)[None, None], STRIDE, STRIDE)[0, 0] == 1
        fire_mask = fire.fire_mask.to(device)
        for t in fire.targets:
            i = t - first
            hidden = block_mask(fire_mask[t][None], model.mask_ratio, fire_bias=model.fire_bias, generator=generator)
            hidden = hidden.to(device)
            seen = apply_mask(dynamic[t][None], hidden)
            seen_input = torch.cat([seen, static[None]], dim=1)
            forecast = F.avg_pool2d(dynamic[t + 1, list(FORECAST_CHANNELS)][None], STRIDE, STRIDE)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                today = model.encoder(seen_input)[-1].float()
                as_seen = channel_layer_norm(model.target_encoder(seen_input)[-1].float())
                ctx = torch.cat([context[i - history + 1 : i], today])[None]
                spatial = (as_seen + model.spatial(ctx, hidden[:, None].to(ctx.dtype)).float())[0]
                temporal = (as_seen + model.temporal(ctx, forecast).float())[0]
            as_seen = as_seen[0]
            near = near_cells(fire_mask[t][None], fire_mask[t + 1][None])[0] & valid
            h = hidden[0] & valid
            sq = lambda a, b: ((a - b) ** 2).mean(0)
            for key, mask in (("all", h), ("near", h & near)):
                sums.add(f"spatial_{key}", sq(spatial, clean[i]), mask)
                sums.add(f"spatial_base_{key}", sq(as_seen, clean[i]), mask)
                sums.add(f"spatial_yesterday_{key}", sq(clean[i - 1], clean[i]), mask)
            for key, mask in (("all", valid), ("near", near)):
                sums.add(f"temporal_{key}", sq(temporal, clean[i + 1]), mask)
                sums.add(f"temporal_base_{key}", sq(as_seen, clean[i + 1]), mask)
            hidden_cells += int(h.sum())
            total_cells += int(valid.sum())
            cells.append(today[0].movedim(0, -1)[valid].cpu())
    sample = torch.cat(cells)
    sample = sample[torch.randperm(len(sample), generator=torch.Generator().manual_seed(seed))[:max_rank_cells]]
    return {
        "effective_rank": effective_rank(sample),
        "latent_dim": int(sample.shape[1]),
        "min_channel_std": float(sample.std(0).min()),
        "spatial_over_baseline_near_fire": sums.ratio("spatial_near", "spatial_base_near"),
        "spatial_over_baseline_all": sums.ratio("spatial_all", "spatial_base_all"),
        "spatial_baseline_error_near_fire": sums.mean("spatial_base_near"),
        "spatial_over_yesterday_near_fire": sums.ratio("spatial_near", "spatial_yesterday_near"),
        "temporal_over_copy_near_fire": sums.ratio("temporal_near", "temporal_base_near"),
        "temporal_over_copy_all": sums.ratio("temporal_all", "temporal_base_all"),
        "temporal_copy_error_near_fire": sums.mean("temporal_base_near"),
        "hidden_fraction": hidden_cells / max(total_cells, 1),
        "hidden_near_fire_cells": int(sums.values.get("spatial_near_n", 0)),
    }


def gate_failures(checks: dict, min_rank: float, max_spatial: float, max_temporal: float,
                  min_std: float = 0.01) -> list[str]:  # fmt: skip
    """Names of the failed checks (empty list = pass)."""
    failed = []
    if not (checks["effective_rank"] > min_rank and checks["min_channel_std"] > min_std):
        failed.append(f"collapse: rank {checks['effective_rank']:.1f} (> {min_rank}), "
                      f"min std {checks['min_channel_std']:.4f} (> {min_std})")  # fmt: skip
    if not checks["spatial_over_baseline_near_fire"] <= max_spatial:
        failed.append(f"spatial: {checks['spatial_over_baseline_near_fire']:.3f} (<= {max_spatial})")
    if not checks["temporal_over_copy_near_fire"] <= max_temporal:
        failed.append(f"temporal: {checks['temporal_over_copy_near_fire']:.3f} (<= {max_temporal})")
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-years", type=int, nargs="+", default=[2018, 2019])
    parser.add_argument("--val-years", type=int, nargs="+", default=[2020])
    parser.add_argument("--history", type=int, default=5)
    parser.add_argument("--crop", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-epochs", type=float, default=2.0)
    parser.add_argument("--near-fire-weight", type=float, default=10.0)
    parser.add_argument("--variance-weight", type=float, default=1.0)
    parser.add_argument("--covariance-weight", type=float, default=0.04)
    parser.add_argument("--spatial-weight", type=float, default=1.0)
    parser.add_argument("--temporal-weight", type=float, default=1.0)
    parser.add_argument("--mask-prob", type=float, default=0.75)
    parser.add_argument("--mask-ratio", type=float, nargs=2, default=[0.25, 0.5])
    parser.add_argument("--fire-bias", type=float, default=0.7)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-train-fires", type=int, default=0, help="Development only.")
    parser.add_argument("--max-val-fires", type=int, default=0, help="Development only.")
    parser.add_argument("--max-steps", type=int, default=0, help="Development only: stop each epoch after N steps.")
    parser.add_argument("--gate", action="store_true",
                        help="Exit with status 1 if the final checks fail (stops a pipeline before fine-tuning).")
    parser.add_argument("--min-rank", type=float, default=32.0)
    parser.add_argument("--max-spatial", type=float, default=0.9)
    parser.add_argument("--max-temporal", type=float, default=0.9)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; refusing to overwrite.")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    stats = Stats.from_json(args.stats)
    if set(stats.years) != set(args.train_years):
        raise ValueError(f"Statistics are from {stats.years}, training years are {args.train_years}.")
    train_npz = fire_paths(args.data, args.train_years)[: args.max_train_fires or None]
    val_npz = fire_paths(args.data, args.val_years)[: args.max_val_fires or None]
    check_cache_disk(train_npz + val_npz, args.cache_dir)
    start = time.perf_counter()
    train_dirs = materialize_all(train_npz, args.cache_dir, workers=args.cache_workers)
    val_dirs = materialize_all(val_npz, args.cache_dir, workers=args.cache_workers)
    print(f"cache ready: {len(train_dirs)} train / {len(val_dirs)} val fires in {time.perf_counter() - start:.1f}s",
          flush=True)  # fmt: skip
    train = SpreadDataset(index_samples(train_dirs, args.history), stats, args.history, crop=args.crop, seed=args.seed,
                          next_day=True, extras=EXTRAS)  # fmt: skip
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        worker_init_fn=worker_init, pin_memory=device.type == "cuda", drop_last=True,
                        persistent_workers=args.workers > 0)  # fmt: skip

    model = MaskedJEPA(args.history, near_fire_weight=args.near_fire_weight, variance_weight=args.variance_weight,
                       covariance_weight=args.covariance_weight, spatial_weight=args.spatial_weight,
                       temporal_weight=args.temporal_weight, mask_prob=args.mask_prob,
                       mask_ratio=tuple(args.mask_ratio), fire_bias=args.fire_bias).to(device)  # fmt: skip
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = min(len(loader), args.max_steps or len(loader))
    total, warmup = args.epochs * steps_per_epoch, int(args.warmup_epochs * steps_per_epoch)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / max(warmup, 1) if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total - warmup, 1))))  # fmt: skip
    amp = args.amp and device.type == "cuda"
    mask_generator = torch.Generator().manual_seed(args.seed + 1)

    args.output.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(train_samples=len(train), device=str(device), extras=list(EXTRAS),
                  gpu_name=torch.cuda.get_device_name() if device.type == "cuda" else None,
                  trainable_parameters=sum(p.numel() for p in trainable),
                  encoder_parameters=sum(p.numel() for p in model.encoder.parameters()))  # fmt: skip
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"{len(train)} training samples; trainable parameters {config['trainable_parameters']:,}", flush=True)

    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, sums, n = time.perf_counter(), {}, 0
        for batch in loader:
            if args.max_steps and n >= args.max_steps:
                break
            batch = to_device(batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss, stats_step = model.loss(batch["dynamic"], batch["static"], mask_generator)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            model.update_target(momentum_schedule(step, total))
            for k, v in {"loss": loss.item(), **stats_step}.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
        record = {"epoch": epoch, **{k: v / max(n, 1) for k, v in sums.items()}, "lr": schedule.get_last_lr()[0],
                  "momentum": momentum_schedule(step, total), "train_seconds": round(time.perf_counter() - start, 2)}  # fmt: skip
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            eval_start = time.perf_counter()
            record["checks"] = check_statistics(
                model, iterate_fires(val_dirs, stats, args.history, args.workers, extras=EXTRAS), device, amp
            )
            record["eval_seconds"] = round(time.perf_counter() - eval_start, 2)
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": config}, args.output / "jepa.pt")
            torch.save(model.encoder.state_dict(), args.output / "encoder.pt")
        with (args.output / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in record.items()}), flush=True)
    if args.gate:
        failed = gate_failures(record["checks"], args.min_rank, args.max_spatial, args.max_temporal)
        print(json.dumps({"gate": "fail" if failed else "pass", "failed": failed}), flush=True)
        if failed:
            sys.exit(1)


if __name__ == "__main__":
    main()
