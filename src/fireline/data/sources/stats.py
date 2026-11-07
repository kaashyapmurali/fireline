"""Per-channel normalisation statistics for an extracted source, from training years only.

    python -m fireline.data.sources.stats --extra-root datasets/extra --source firms --years 2018 2019 \
        --out STATS_DIR/firms.json

Mean and standard deviation of every channel over all finite values of all fires of the given years (float64
accumulators, one day at a time, so memory stays at one fire-day). Sparse channels (``SOURCES[source]["sparse"]``, zero
almost everywhere) get mean 0 and the root mean square of their non-zero values as scale, so zeros stay zero and
detections land near 1 instead of tens of standard deviations. Validation and test years are refused, so their
values never shape the inputs. Also records the share of finite values per channel.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fireline.data.sources.loader import SOURCES


def channel_stats(paths: list[Path], source: str) -> dict:
    spec = SOURCES[source]
    channels = len(spec["channels"])
    total = np.zeros(channels)
    total_sq = np.zeros(channels)
    finite = np.zeros(channels, dtype=np.int64)
    nonzero_sq = np.zeros(channels)
    nonzero = np.zeros(channels, dtype=np.int64)
    values_seen = 0
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            values = data[spec["array"]]
            if values.shape[1] != channels:
                raise ValueError(f"{path}: {values.shape[1]} channels, expected {channels}")
            for day in values:
                day = day.astype(np.float64).reshape(channels, -1)
                good = np.isfinite(day)
                total += np.where(good, day, 0).sum(1)
                total_sq += np.where(good, day * day, 0).sum(1)
                finite += good.sum(1)
                hit = good & (day != 0)
                nonzero_sq += np.where(hit, day * day, 0).sum(1)
                nonzero += hit.sum(1)
                values_seen += day.shape[1]
    count = np.maximum(finite, 1)
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean**2, 0))
    sparse = [spec["channels"].index(name) for name in spec.get("sparse", ())]
    mean[sparse] = 0.0
    std[sparse] = np.sqrt(nonzero_sq[sparse] / np.maximum(nonzero[sparse], 1))
    return {"source": source, "channels": list(spec["channels"]), "mean": mean.tolist(), "std": std.tolist(),
            "sparse_channels": list(spec.get("sparse", ())), "nonzero_values": nonzero.tolist(),
            "finite_values": finite.tolist(), "finite_share": (finite / max(values_seen, 1)).tolist(),
            "fires": len(paths)}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extra-root", type=Path, required=True)
    parser.add_argument("--source", choices=sorted(SOURCES), required=True)
    parser.add_argument("--years", type=int, nargs="+", default=[2018, 2019])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if any(year > 2019 for year in args.years):
        raise ValueError("Statistics must come from training years (2018-2019) only.")
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; refusing to overwrite.")
    paths = sorted(p for year in args.years for p in (args.extra_root / args.source / str(year)).glob("fire_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No {args.source} files for {args.years} under {args.extra_root}")
    result = {**channel_stats(paths, args.source), "years": args.years}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("source", "fires", "mean", "std", "finite_share")}), flush=True)


if __name__ == "__main__":
    main()
