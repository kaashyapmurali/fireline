"""The report's model: load the checkpoint with the input channels it was trained on, and build a fire's inputs.

The model is the U-Net trained on the WildfireSpreadTS channels plus extra channels (missing-data flags and FIRMS
detections; ``fireline.data.extras``), as recorded in the checkpoint's config. FIRMS inputs are read from
``datasets/extra/firms/<year>/<fire>.npz`` with the training-year statistics in ``outputs/modal/source-stats-01``.
"""

from __future__ import annotations

from pathlib import Path

import torch

from fireline.data.cache import materialize
from fireline.data.extras import extra_channels
from fireline.data.inputs import Stats
from fireline.data.sources.loader import SOURCES
from fireline.data.sources.loader import configure as configure_sources
from fireline.eval.fire_batches import FireTensors, build_fire
from fireline.eval.rings import checkpoint_extras
from fireline.models.spread import SpreadModel

EXTRA_ROOT = Path("datasets/extra")
SOURCE_STATS = Path("outputs/modal/source-stats-01")


def load_model(checkpoint: Path) -> tuple[SpreadModel, tuple[str, ...]]:
    """The model in eval mode and the names of its extra channels."""
    state = torch.load(checkpoint, map_location="cpu")
    extras = checkpoint_extras(state["config"])
    model = SpreadModel(history=state["config"]["history"], extra_channels=len(extra_channels(extras)))
    model.load_state_dict(state["model"])
    return model.eval(), extras


def fire_tensors(npz: Path, stats: Stats, cache: Path, extras: tuple[str, ...], history: int = 5) -> FireTensors:
    """Standardised inputs of every day of a fire, with the model's extra channels (same code as evaluation)."""
    if any(name in SOURCES for name in extras):
        configure_sources(EXTRA_ROOT, SOURCE_STATS, cache / "extra")
    return build_fire(materialize(npz, cache), stats, history=history, extras=extras)
