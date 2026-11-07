"""Detection gaps: days on which an active fire has (almost) no VIIRS detections although it burned around them.

WSTS merges each UTC day's overpasses into one fire map. When a day's passes miss the fire (cloud, smoke, view
geometry), the map is empty although the fire kept burning (the 2021 Dixie Fire on 4 August: 919 fire pixels on the
3rd, 0 on the 4th, 4,550 on the 5th). Treating such a day as "no fire" teaches the model that fires vanish overnight
and scores sensible predictions as false alarms.

Two uses, with different information:

- ``gap_targets`` (training and evaluation only; may look at later days): a day is a gap if its detection count is at
  most ``GAP_FRACTION`` of the fire's activity around it, where activity = min(max count over the ``WINDOW`` days
  before, max count over the ``WINDOW`` days after) and must be at least ``MIN_ACTIVE`` pixels. Such target days are
  excluded from the loss and reported separately in evaluation. Days without ``WINDOW`` days on both sides are never
  gaps (they cannot be judged).
- ``unobserved_days`` (causal, an input flag usable at inference): the same test using only the days before, so the
  model can tell "today's map is empty although the fire was active" from an ordinary quiet day.

Thresholds were fixed before looking at any model result (EXPERIMENTS.md, data v3).
"""

from __future__ import annotations

import numpy as np

MIN_ACTIVE = 50  # fire pixels: the fire must be clearly active around the day
GAP_FRACTION = 0.05  # a gap day has at most 5% of that activity
WINDOW = 2  # days on each side


def daily_counts(fire_mask: np.ndarray) -> np.ndarray:
    """(D, H, W) binary fire masks -> (D,) number of fire pixels per day."""
    return np.asarray(fire_mask).reshape(len(fire_mask), -1).sum(1).astype(np.int64)


def _is_gap(count: int, activity: int) -> bool:
    return activity >= MIN_ACTIVE and count <= GAP_FRACTION * activity


def gap_targets(counts: np.ndarray) -> np.ndarray:
    """(D,) bool: day d is a detection gap, judged from the ``WINDOW`` days before and after it."""
    counts = np.asarray(counts)
    out = np.zeros(len(counts), dtype=bool)
    for d in range(WINDOW, len(counts) - WINDOW):
        before, after = counts[d - WINDOW : d].max(), counts[d + 1 : d + 1 + WINDOW].max()
        out[d] = _is_gap(int(counts[d]), int(min(before, after)))
    return out


def unobserved_days(counts: np.ndarray) -> np.ndarray:
    """(D,) bool: day d's map is (almost) empty although the fire was active on the ``WINDOW`` days before (causal)."""
    counts = np.asarray(counts)
    out = np.zeros(len(counts), dtype=bool)
    for d in range(1, len(counts)):
        out[d] = _is_gap(int(counts[d]), int(counts[max(0, d - WINDOW) : d].max()))
    return out
