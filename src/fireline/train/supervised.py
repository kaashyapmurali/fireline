"""Train the supervised spread model (encoder + fusion + decoder from scratch) and evaluate on validation fires.

    python -m fireline.train.supervised --data DIR --stats STATS.json --cache-dir CACHE --output RUN_DIR [options]
    python -m fireline.train.supervised ... --overfit-batches 1 --epochs 200   # local sanity check

Writes ``config.json``, ``metrics.jsonl`` (one line per epoch), ``best.pt`` (highest validation AP) and ``last.pt``
into a new ``--output`` directory; refuses to reuse an existing one. Validation uses full images (padded to a
multiple of 32, padded pixels excluded) and the shared evaluation targets (at least 5 earlier days).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from fireline.baselines.persistence import fire_paths
from fireline.data.cache import materialize_all
from fireline.data.extras import EXTRAS, extra_channels
from fireline.data.gaps import daily_counts, gap_targets
from fireline.data.inputs import Stats
from fireline.data.sources.loader import SOURCES, warm_cache
from fireline.data.sources.loader import configure as configure_sources
from fireline.data.wind_features import WIND_FEATURES
from fireline.eval.fire_batches import iterate_fires, predict_fire
from fireline.eval.metrics import PixelMetrics
from fireline.models.spread import FIRE_CHANNEL, SpreadModel, drop_feature_channels, far_mask, spread_loss
from fireline.train.dataset import SpreadDataset, far_fire_pixels, gap_target_flags, index_samples, worker_init


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model: SpreadModel, loader, device: torch.device, amp: bool) -> dict:
    """Pooled pixel metrics plus a timing breakdown: waiting for data, model forward, metric updates (seconds)."""
    model.eval()
    metrics = PixelMetrics()
    timing = {"data_wait": 0.0, "model": 0.0, "metrics": 0.0}
    tick = time.perf_counter()
    for batch in loader:
        timing["data_wait"] += time.perf_counter() - tick
        tick = time.perf_counter()
        batch = to_device(batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(batch["dynamic"], batch["static"])
        prob = torch.sigmoid(logits.float()).cpu().numpy()  # synchronises the device
        timing["model"] += time.perf_counter() - tick
        tick = time.perf_counter()
        metrics.update(prob, batch["target"].cpu().numpy(), batch["valid"].cpu().numpy())
        timing["metrics"] += time.perf_counter() - tick
        tick = time.perf_counter()
    return {**metrics.compute(), "timing_seconds": {k: round(v, 2) for k, v in timing.items()}}


CACHE_EXPANSION = 7.0  # uncompressed cache / compressed npz, measured 6.0 on the development sample, plus margin


def check_cache_disk(npzs: list[Path], cache_dir: Path) -> None:
    """Fail before caching if the cache disk cannot hold the uncompressed fires."""
    import shutil

    cache_dir.mkdir(parents=True, exist_ok=True)
    needed = CACHE_EXPANSION * sum(p.stat().st_size for p in npzs)
    free = shutil.disk_usage(cache_dir).free
    if free > 1e15:  # some container overlay filesystems report a meaningless huge value (seen on Modal)
        print(f"cache disk: free space not reported reliably; about {needed / 1e9:.1f} GB needed", flush=True)
        return
    print(f"cache disk: {free / 1e9:.1f} GB free, about {needed / 1e9:.1f} GB needed", flush=True)
    if free < needed:
        raise OSError(f"Not enough disk for the fire cache: {free / 1e9:.1f} GB free, {needed / 1e9:.1f} GB needed.")


def evaluate_fires(model: SpreadModel, fires, device: torch.device, amp: bool, batch_size: int,
                   exclude_gap_targets: bool = False) -> dict:  # fmt: skip
    """Pooled pixel metrics over full images; every day of a fire is encoded once (see ``predict_fire``).

    ``exclude_gap_targets``: skip target days that are detection gaps (``fireline.data.gaps``)."""
    model.eval()
    metrics = PixelMetrics()
    skipped = 0
    timing = {"data_wait": 0.0, "model": 0.0, "metrics": 0.0}
    tick = time.perf_counter()
    for fire in fires:
        timing["data_wait"] += time.perf_counter() - tick
        tick = time.perf_counter()
        valid = fire.valid.numpy()
        gaps = gap_targets(daily_counts(fire.fire_mask.numpy())) if exclude_gap_targets else None
        for ts, prob in predict_fire(model, fire, device, amp, batch_size):
            prob = prob.cpu().numpy()  # synchronises the device
            timing["model"] += time.perf_counter() - tick
            tick = time.perf_counter()
            keep = [i for i, t in enumerate(ts) if gaps is None or not gaps[t + 1]]
            skipped += len(ts) - len(keep)
            target = fire.fire_mask[[ts[i] + 1 for i in keep]].numpy()
            if keep:
                metrics.update(prob[keep], target, np.broadcast_to(valid, target.shape))
            timing["metrics"] += time.perf_counter() - tick
            tick = time.perf_counter()
    return {**metrics.compute(), "gap_targets_skipped": skipped,
            "timing_seconds": {k: round(v, 2) for k, v in timing.items()}}  # fmt: skip


def extras_of(args: argparse.Namespace) -> tuple[str, ...]:
    """Extra channel names; ``--history-channels`` is the older spelling of ``--extras history``."""
    extras = tuple(args.extras)
    if args.history_channels and "history" not in extras:
        extras = ("history", *extras)
    return extras


def fire_subset(paths: list[Path], fraction: float, subset_seed: int) -> list[Path]:
    """A fixed random subset of the training fires (label-efficiency runs): ``round(fraction * n)`` fires (at least 1),
    chosen with ``subset_seed`` only, so every arm and every training seed sees the same fires; order preserved."""
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction == 1:
        return list(paths)
    k = max(1, round(fraction * len(paths)))
    chosen = set(np.random.default_rng(subset_seed).choice(len(paths), size=k, replace=False).tolist())
    return [p for i, p in enumerate(paths) if i in chosen]


def build_datasets(args: argparse.Namespace) -> tuple[SpreadDataset, list[Path], Stats]:
    stats = Stats.from_json(args.stats)
    if set(stats.years) != set(args.train_years):
        raise ValueError(f"Statistics are from {stats.years}, training years are {args.train_years}.")
    train_npz = fire_paths(args.data, args.train_years)[: args.max_train_fires or None]
    train_npz = fire_subset(train_npz, args.train_fraction, args.subset_seed)
    if args.train_fraction < 1:
        print(f"label-efficiency subset: {len(train_npz)} training fires (fraction {args.train_fraction}, "
              f"subset seed {args.subset_seed}): {[p.stem for p in train_npz]}", flush=True)  # fmt: skip
    val_npz = fire_paths(args.data, args.val_years)[: args.max_val_fires or None]
    check_cache_disk(train_npz + val_npz, args.cache_dir)
    start = time.perf_counter()
    train_dirs = materialize_all(train_npz, args.cache_dir, workers=args.cache_workers)
    val_dirs = materialize_all(val_npz, args.cache_dir, workers=args.cache_workers)
    print(f"cache ready: {len(train_dirs)} train / {len(val_dirs)} val fires in {time.perf_counter() - start:.1f}s",
          flush=True)  # fmt: skip
    extras = extras_of(args)
    if any(name in SOURCES for name in extras):
        start = time.perf_counter()
        files = warm_cache(extras, train_dirs + val_dirs, workers=args.cache_workers)
        print(f"source cache ready: {files} files in {time.perf_counter() - start:.1f}s", flush=True)
    refs = index_samples(train_dirs, args.history)
    if args.exclude_gap_targets:
        gaps = gap_target_flags(refs)
        refs = [r for r, gap in zip(refs, gaps, strict=True) if not gap]
        print(f"gap targets excluded from training: {int(gaps.sum())} samples", flush=True)
    train = SpreadDataset(refs, stats, args.history, crop=args.crop, seed=args.seed,
                          wind=args.wind_features, extras=extras,
                          far_crop_prob=args.far_crop_prob)  # fmt: skip
    return train, val_dirs, stats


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
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-workers", type=int, default=None,
                        help="Workers building whole validation fires (default: --workers). Each holds up to 2 fires "
                             "with every channel in memory, so many-channel runs need fewer.")  # fmt: skip
    parser.add_argument("--cache-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true", help="bfloat16 autocast (CUDA).")
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--max-train-fires", type=int, default=0, help="Development only.")
    parser.add_argument("--train-fraction", type=float, default=1.0,
                        help="Label efficiency: train on a fixed random fraction of the training fires.")
    parser.add_argument("--subset-seed", type=int, default=0, help="Seed of the --train-fraction fire subset.")
    parser.add_argument("--max-val-fires", type=int, default=0, help="Development only.")
    parser.add_argument("--val-batch-size", type=int, default=4)
    parser.add_argument("--wind-features", action="store_true", help="Append fireline.data.wind_features per day.")
    parser.add_argument("--history-channels", action="store_true",
                        help="Append fireline.data.history_features per day.")  # fmt: skip
    parser.add_argument("--far-weight", type=float, default=1.0,
                        help="Cross-entropy weight of tomorrow's far fire pixels (> 5 px from today's fire).")  # fmt: skip
    parser.add_argument("--far-crop-prob", type=float, default=0.0,
                        help="Probability of choosing the crop around tomorrow's far fire, when there is any.")  # fmt: skip
    parser.add_argument("--far-oversample", type=float, default=1.0,
                        help="Sampling weight of training days with at least --far-min-pixels far fire pixels.")  # fmt: skip
    parser.add_argument("--far-min-pixels", type=int, default=10)
    parser.add_argument("--extras", nargs="*", default=[], choices=sorted(EXTRAS),
                        help="Extra per-day channels (fireline.data.extras), appended in this order.")  # fmt: skip
    parser.add_argument("--extra-root", type=Path, help="Extracted sources (datasets/extra) for --extras firms/hrrr.")
    parser.add_argument("--source-stats", type=Path, help="Directory with <source>.json training-year statistics.")
    parser.add_argument("--extra-cache", type=Path, help="Unpack cache for source files (default CACHE_DIR/extra).")
    parser.add_argument("--drop-features", nargs="*", default=[],
                        help="Dynamic features to drop (set to the training mean), e.g. ndvi evi2.")
    parser.add_argument("--exclude-gap-targets", action="store_true",
                        help="Drop detection-gap target days from training and from validation (checkpoint choice).")
    parser.add_argument("--overfit-batches", type=int, default=0, help="Sanity check: train on N fixed batches.")
    parser.add_argument("--init-encoder", type=Path, help="Encoder state dict to start from (e.g. JEPA encoder.pt).")
    parser.add_argument(
        "--freeze-encoder",
        action="store_true",
        help="Train only fusion and decoder (needs --init-encoder or --random-encoder).",
    )
    parser.add_argument(
        "--random-encoder",
        action="store_true",
        help="Control: keep the randomly initialised (seeded) encoder and freeze it.",
    )
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; refusing to overwrite.")
    configure_sources(args.extra_root, args.source_stats, args.extra_cache or args.cache_dir / "extra")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device(args.device)
    train, val_dirs, stats = build_datasets(args)
    n_val = len(index_samples(val_dirs, args.history))
    print(f"device {device}; {len(train)} training samples, {n_val} validation samples", flush=True)

    if args.overfit_batches:
        fixed = [train[i] for i in range(args.overfit_batches * args.batch_size)]  # fixed crops, fixed augmentation
        batches = [{k: torch.stack([s[k] for s in fixed[i : i + args.batch_size]]) for k in fixed[0]}
                   for i in range(0, len(fixed), args.batch_size)]  # fmt: skip
        train_loader: list | DataLoader = batches
    else:
        sampler = None
        if args.far_oversample != 1.0:  # same number of samples per epoch, drawn with replacement
            far_days = far_fire_pixels(train.refs) >= args.far_min_pixels
            weights = np.where(far_days, args.far_oversample, 1.0)
            sampler = WeightedRandomSampler(weights.tolist(), num_samples=len(train), replacement=True,
                                            generator=torch.Generator().manual_seed(args.seed))  # fmt: skip
            print(f"far oversampling: {int(far_days.sum())} of {len(train)} training days weighted "
                  f"{args.far_oversample}", flush=True)  # fmt: skip
        train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
                                  num_workers=args.workers, worker_init_fn=worker_init,
                                  pin_memory=device.type == "cuda", drop_last=True,
                                  persistent_workers=args.workers > 0)  # fmt: skip

    def val_fires():  # features built once per fire in background workers
        workers = args.workers if args.val_workers is None else args.val_workers
        return iterate_fires(val_dirs, stats, args.history, workers, wind=args.wind_features,
                             extras=extras_of(args))  # fmt: skip

    extra = len(WIND_FEATURES) if args.wind_features else len(extra_channels(extras_of(args)))
    model = SpreadModel(history=args.history, extra_channels=extra,
                        zero_channels=drop_feature_channels(args.drop_features))  # fmt: skip
    if args.freeze_encoder and (args.init_encoder is None) == (not args.random_encoder):
        raise ValueError("--freeze-encoder needs exactly one of --init-encoder and --random-encoder.")
    if args.random_encoder and not args.freeze_encoder:
        raise ValueError("--random-encoder is only meaningful with --freeze-encoder.")
    if args.init_encoder is not None:
        model.encoder.load_state_dict(torch.load(args.init_encoder, map_location="cpu"))
    if args.freeze_encoder:
        model.encoder.requires_grad_(False)  # GroupNorm has no running statistics, so train/eval mode is irrelevant
    model = model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    total, warmup = args.epochs * steps_per_epoch, int(args.warmup_epochs * steps_per_epoch)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / max(warmup, 1) if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total - warmup, 1))))  # fmt: skip

    args.output.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(trainable_parameters=sum(p.numel() for p in trainable), parameters=n_params, train_samples=len(train), val_samples=n_val, device=str(device), gpu_name=torch.cuda.get_device_name() if device.type == "cuda" else None,
                  validation_padding="reflect")  # fmt: skip
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"model parameters: {n_params:,}", flush=True)

    best_ap, amp = -1.0, args.amp and device.type == "cuda"
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, data_time, losses, seen = time.perf_counter(), 0.0, [], 0
        tick = time.perf_counter()
        for batch in train_loader:
            data_time += time.perf_counter() - tick
            batch = to_device(batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(batch["dynamic"], batch["static"])
            weight = None
            if args.far_weight != 1.0:
                far = far_mask(batch["dynamic"][:, -1, FIRE_CHANNEL] > 0.5) & (batch["target"] > 0.5)
                weight = 1.0 + (args.far_weight - 1.0) * far.float()
            loss = spread_loss(logits.float(), batch["target"], batch["valid"], pixel_weight=weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
            seen += batch["target"].shape[0]
            tick = time.perf_counter()
        train_seconds = time.perf_counter() - start
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "lr": schedule.get_last_lr()[0],
                  "train_seconds": round(train_seconds, 2), "data_wait_seconds": round(data_time, 2),
                  "samples_per_second": round(seen / train_seconds, 1)}  # fmt: skip
        if args.overfit_batches:
            record["overfit_batch"] = evaluate(model, [batches[0]], device, amp)  # type: ignore[arg-type]
        elif epoch % args.val_every == 0 or epoch == args.epochs:
            val_start = time.perf_counter()
            record["validation"] = evaluate_fires(model, val_fires(), device, amp, args.val_batch_size,
                                                  exclude_gap_targets=args.exclude_gap_targets)
            record["val_seconds"] = round(time.perf_counter() - val_start, 2)
        checkpoint = {"model": model.state_dict(), "epoch": epoch, "config": config}
        torch.save(checkpoint, args.output / "last.pt")
        ap = record.get("validation", record.get("overfit_batch", {})).get("ap")
        if ap is not None and ap > best_ap:
            best_ap = ap
            torch.save(checkpoint, args.output / "best.pt")
            record["best"] = True
        with (args.output / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        summary = {k: v for k, v in record.items() if k not in ("validation", "overfit_batch")}
        result = record.get("validation") or record.get("overfit_batch")
        if result:
            summary.update(ap=result["ap"], f1=result["f1"], flagged_over_observed=result["flagged_over_observed"])
        print(json.dumps(summary), flush=True)
    print(f"best AP {best_ap:.4f}", flush=True)


if __name__ == "__main__":
    main()
