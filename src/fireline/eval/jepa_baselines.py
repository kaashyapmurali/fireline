"""Stronger baselines for a pretrained masked JEPA (evaluation only, validation years).

    python -m fireline.eval.jepa_baselines --data DIR --stats STATS.json --cache-dir CACHE \
        --checkpoint RUN/jepa.pt --report REPORT.json [--device cuda --amp]

The pretraining checks compare against "today as seen" (the target latent of the masked input), which is weak: zeroed
observations shift the latent in a predictable way. Here the same predictions (same fixed-seed masks as the checks) are
also compared with baselines that already know the scene:
- spatial (hidden cells of today): "as seen", and **yesterday's clean latent** on the same cells (persistence);
  reported on all hidden cells, hidden cells near fire, and hidden cells with fire today.
- temporal with today masked: against "today as seen" and against **today's clean latent** (an oracle copy that sees
  what was hidden).
- temporal with nothing masked: prediction from clean inputs against "tomorrow = today (clean)" (the jepa-02b check).
Ratios below 1 mean the prediction beats that baseline (errors summed over cells, then divided).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from fireline.baselines.persistence import fire_paths
from fireline.data.cache import materialize_all
from fireline.data.inputs import Stats
from fireline.eval.fire_batches import FireTensors, iterate_fires
from fireline.models.jepa import FORECAST_CHANNELS, STRIDE, channel_layer_norm
from fireline.models.jepa import near_fire_cells as near_cells
from fireline.models.masked_jepa import MaskedJEPA, apply_mask, block_mask
from fireline.train.masked_jepa import EXTRAS, _Sums
from fireline.train.supervised import pick_device


def load_model(path: Path) -> MaskedJEPA:
    checkpoint = torch.load(path, map_location="cpu")
    config = checkpoint["config"]
    model = MaskedJEPA(config["history"], near_fire_weight=config["near_fire_weight"],
                       mask_prob=config["mask_prob"], mask_ratio=tuple(config["mask_ratio"]),
                       fire_bias=config["fire_bias"])  # fmt: skip
    model.load_state_dict(checkpoint["model"])
    return model


@torch.no_grad()
def baseline_statistics(model: MaskedJEPA, fires, device: torch.device, amp: bool, seed: int = 0) -> dict:
    model.eval()
    history = model.history
    generator = torch.Generator().manual_seed(seed)  # same masks as fireline.train.masked_jepa.check_statistics
    sums = _Sums()
    samples = 0
    sq = lambda a, b: ((a - b) ** 2).mean(0)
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
            seen_input = torch.cat([apply_mask(dynamic[t][None], hidden), static[None]], dim=1)
            forecast = F.avg_pool2d(dynamic[t + 1, list(FORECAST_CHANNELS)][None], STRIDE, STRIDE)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                today = model.encoder(seen_input)[-1].float()
                as_seen = channel_layer_norm(model.target_encoder(seen_input)[-1].float())
                masked_ctx = torch.cat([context[i - history + 1 : i], today])[None]
                clean_ctx = context[i - history + 1 : i + 1][None]
                spatial = (as_seen + model.spatial(masked_ctx, hidden[:, None].to(masked_ctx.dtype)).float())[0]
                temporal_masked = (as_seen + model.temporal(masked_ctx, forecast).float())[0]
                temporal_clean = (clean[i][None] + model.temporal(clean_ctx, forecast).float())[0]
            as_seen = as_seen[0]
            near = near_cells(fire_mask[t][None], fire_mask[t + 1][None])[0] & valid
            fire_today = (F.max_pool2d(fire_mask[t].float()[None, None], STRIDE, STRIDE)[0, 0] > 0) & valid
            h = hidden[0] & valid
            for key, mask in (("all", h), ("near", h & near), ("fire", h & fire_today)):
                sums.add(f"spatial_pred_{key}", sq(spatial, clean[i]), mask)
                sums.add(f"spatial_seen_{key}", sq(as_seen, clean[i]), mask)
                sums.add(f"spatial_yesterday_{key}", sq(clean[i - 1], clean[i]), mask)
            for key, mask in (("all", valid), ("near", near)):
                sums.add(f"tmask_pred_{key}", sq(temporal_masked, clean[i + 1]), mask)
                sums.add(f"tmask_seen_{key}", sq(as_seen, clean[i + 1]), mask)
                sums.add(f"tmask_clean_{key}", sq(clean[i], clean[i + 1]), mask)
                sums.add(f"tclean_pred_{key}", sq(temporal_clean, clean[i + 1]), mask)
                sums.add(f"tclean_copy_{key}", sq(clean[i], clean[i + 1]), mask)
            samples += 1
    report: dict = {"samples": samples, "cells": {k[:-2]: int(v) for k, v in sums.values.items() if k.endswith("_n")}}
    for key in ("all", "near", "fire"):
        report[f"spatial_{key}"] = {
            "over_as_seen": sums.ratio(f"spatial_pred_{key}", f"spatial_seen_{key}"),
            "over_yesterday": sums.ratio(f"spatial_pred_{key}", f"spatial_yesterday_{key}"),
            "yesterday_over_as_seen": sums.ratio(f"spatial_yesterday_{key}", f"spatial_seen_{key}"),
        }
    for key in ("all", "near"):
        report[f"temporal_masked_{key}"] = {
            "over_as_seen": sums.ratio(f"tmask_pred_{key}", f"tmask_seen_{key}"),
            "over_clean_today": sums.ratio(f"tmask_pred_{key}", f"tmask_clean_{key}"),
        }
        report[f"temporal_unmasked_{key}"] = {"over_copy": sums.ratio(f"tclean_pred_{key}", f"tclean_copy_{key}")}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", default=[2020])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--max-fires", type=int, default=0, help="Development only.")
    args = parser.parse_args()
    if 2021 in args.years:
        raise ValueError("2021 is the test year; JEPA diagnostics use validation years only.")
    if args.report.exists():
        raise FileExistsError(f"{args.report} exists; refusing to overwrite.")
    device = pick_device(args.device)
    model = load_model(args.checkpoint).to(device)
    stats = Stats.from_json(args.stats)
    start = time.perf_counter()
    dirs = materialize_all(fire_paths(args.data, args.years)[: args.max_fires or None], args.cache_dir,
                           workers=args.workers)  # fmt: skip
    fires = iterate_fires(dirs, stats, model.history, args.workers, extras=EXTRAS)
    report = baseline_statistics(model, fires, device, args.amp and device.type == "cuda")
    report.update(checkpoint=str(args.checkpoint), years=args.years, seconds=round(time.perf_counter() - start, 1))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
