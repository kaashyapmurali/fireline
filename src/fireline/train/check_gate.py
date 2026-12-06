"""Stop a pipeline unless masked-JEPA pretraining passed its pre-registered checks (exit status 1 if not).

    python -m fireline.train.check_gate --metrics RUN/metrics.jsonl [--min-rank 32] [--max-spatial 0.9] [--max-temporal 0.9]

Reads the last record with ``checks`` (the final epoch). Used between pretraining and fine-tuning so a failed
pretraining does not spend GPU time on a fine-tuning run whose result could not be attributed to JEPA.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def evaluate(checks: dict, min_rank: float, max_spatial: float, max_temporal: float,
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
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--min-rank", type=float, default=32.0)
    parser.add_argument("--max-spatial", type=float, default=0.9)
    parser.add_argument("--max-temporal", type=float, default=0.9)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.metrics.read_text().splitlines() if line.strip()]
    checked = [r for r in records if "checks" in r]
    if not checked:
        print("check gate: no checks recorded", flush=True)
        sys.exit(1)
    last = checked[-1]
    failed = evaluate(last["checks"], args.min_rank, args.max_spatial, args.max_temporal)
    print(json.dumps({"check_gate": "fail" if failed else "pass", "epoch": last["epoch"], "failed": failed,
                      "checks": last["checks"]}), flush=True)  # fmt: skip
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
