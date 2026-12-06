"""Masked JEPA for wildfire spread (an experiment that did not beat supervised training; see the README).

The encoder is the spread model's per-day ``DayEncoder``. It learns without labels by predicting, in latent space:
- spatial: today's latent on tiles whose satellite observations were hidden (VIIRS M11/I2/I1 and the active-fire mask
  set to 0, an ``obs_masked`` flag set to 1; weather, terrain and fuel stay visible), and
- temporal: tomorrow's latent, as today's ("as seen") latent plus a learned change conditioned on tomorrow's forecast.
Targets come from an EMA copy of the encoder (no gradients); both losses are relative to the no-prediction baseline and
weighted towards cells near fire; VICReg-style variance/covariance terms guard against collapse. With masking off
(``mask_prob=0``) the temporal term is the earlier "predict the change" variant (JEPA-change).

Inputs: the dynamic features plus one ``obs_masked`` channel (extra ``obs_masked``; 0 in real data), then the static
features, so the pretrained encoder loads into a ``SpreadModel`` trained with ``--extras obs_masked``.
Earlier variants (next-day latent, change weighting, frozen-encoder probes) are in the git tag ``experiments-archive``.
"""

from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from fireline.data.inputs import DYNAMIC_FEATURES, STATIC_FEATURES
from fireline.models.spread import FIRE_CHANNEL, ConvBlock, DayEncoder, encode_days

FORECAST_CHANNELS = tuple(
    DYNAMIC_FEATURES.index(n)
    for n in ("forecast_precipitation", "forecast_wind_speed", "forecast_temperature", "forecast_specific_humidity")
)
STRIDE = 8


def channel_layer_norm(x: torch.Tensor) -> torch.Tensor:
    """Layer norm over the channel dimension of (B, C, h, w) maps, without learned parameters."""
    return F.layer_norm(x.movedim(1, -1), x.shape[1:2]).movedim(-1, 1)


def near_fire_cells(fire_today: torch.Tensor, fire_tomorrow: torch.Tensor, radius: int = 2) -> torch.Tensor:
    """(B, H, W) masks -> (B, h, w) bool: cells within ``radius`` cells of fire on either day (at stride 8)."""
    fire = torch.maximum(fire_today, fire_tomorrow).float()[:, None]
    cells = F.max_pool2d(fire, STRIDE, STRIDE)
    return F.max_pool2d(cells, 2 * radius + 1, 1, radius)[:, 0] > 0


def variance_covariance(z: torch.Tensor, eps: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    """VICReg terms on latents (N, C): hinge on per-channel std below 1, and mean squared off-diagonal covariance."""
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + eps)
    variance = F.relu(1 - std).mean()
    cov = (z.T @ z) / max(z.shape[0] - 1, 1)
    off_diagonal = cov - torch.diag(torch.diag(cov))
    return variance, (off_diagonal**2).sum() / z.shape[1]


def effective_rank(z: torch.Tensor) -> float:
    """exp(entropy) of the normalised singular values of centred latents (N, C); between 1 and C."""
    s = torch.linalg.svdvals(z - z.mean(0))
    p = s / s.sum().clamp(min=1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))


def momentum_schedule(step: int, total: int, start: float = 0.996, end: float = 1.0) -> float:
    """Cosine increase of the EMA momentum from ``start`` to ``end`` over training (as in BYOL / I-JEPA)."""
    return end - (end - start) * (math.cos(math.pi * min(step, total) / max(total, 1)) + 1) / 2


OBSERVATION_FEATURES = ("viirs_m11", "viirs_i2", "viirs_i1", "active_fire")
OBSERVATION_CHANNELS = tuple(DYNAMIC_FEATURES.index(n) for n in OBSERVATION_FEATURES)
FLAG_CHANNEL = len(DYNAMIC_FEATURES)  # the first (and only) extra channel: ``obs_masked``
IN_CHANNELS = len(DYNAMIC_FEATURES) + 1 + len(STATIC_FEATURES)


def block_mask(fire_today: torch.Tensor, ratio: tuple[float, float] = (0.25, 0.5), block: tuple[int, int] = (2, 4),
               fire_bias: float = 0.7, generator: torch.Generator | None = None) -> torch.Tensor:  # fmt: skip
    """(B, H, W) fire masks -> (B, H // 8, W // 8) bool hidden cells.

    Per sample: a target fraction drawn from ``ratio``; square blocks of ``block`` cells (side drawn per block) are added
    until the fraction is reached. With probability ``fire_bias`` (when the sample has fire today) a block is placed at a
    random fire cell: the first exactly on it, later ones shifted by up to one block side (otherwise blocks on a small
    fire would overlap and never reach the fraction); otherwise, or when a block adds no new cells, uniformly at random.
    Runs on the CPU generator for reproducibility.
    """
    b, height, width = fire_today.shape
    h, w = height // STRIDE, width // STRIDE
    fire_cells = F.max_pool2d(fire_today.float()[:, None].cpu(), STRIDE, STRIDE)[:, 0] > 0
    out = torch.zeros(b, h, w, dtype=torch.bool)
    rand = lambda: float(torch.rand(1, generator=generator))
    randint = lambda low, high: int(torch.randint(low, high, (1,), generator=generator))
    for i in range(b):
        goal = ratio[0] + (ratio[1] - ratio[0]) * rand()
        fire = fire_cells[i].nonzero()
        first, stuck = True, False
        for _ in range(256):  # bounded; reaches the goal in a few blocks
            if out[i].float().mean() >= goal:
                break
            side = randint(block[0], block[1] + 1)
            if len(fire) and not stuck and rand() < fire_bias:
                cy, cx = fire[randint(0, len(fire))].tolist()
                if not first:
                    cy, cx = cy + randint(-side, side + 1), cx + randint(-side, side + 1)
                first = False
            else:
                cy, cx = randint(0, h), randint(0, w)
            y0, x0 = max(0, min(cy - side // 2, h - side)), max(0, min(cx - side // 2, w - side))
            before = int(out[i].sum())
            out[i, y0 : y0 + side, x0 : x0 + side] = True
            stuck = int(out[i].sum()) == before
    return out.to(fire_today.device)


def apply_mask(day: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """Hide observations of one day ``day`` (B, C, H, W) on ``cells`` (B, H // 8, W // 8): observation channels -> 0,
    flag -> 1. Returns a new tensor; other channels are unchanged."""
    pixels = cells[:, None].float().repeat_interleave(STRIDE, 2).repeat_interleave(STRIDE, 3)
    pixels = F.pad(pixels, (0, day.shape[-1] - pixels.shape[-1], 0, day.shape[-2] - pixels.shape[-2]))
    out = day.clone()
    keep = 1 - pixels.to(day.dtype)
    out[:, list(OBSERVATION_CHANNELS)] = day[:, list(OBSERVATION_CHANNELS)] * keep
    out[:, FLAG_CHANNEL : FLAG_CHANNEL + 1] = torch.maximum(day[:, FLAG_CHANNEL : FLAG_CHANNEL + 1], pixels.to(day.dtype))
    return out


class ChangePredictor(nn.Module):
    """Learned change of the stride-8 latent from the stacked context latents and ``extra`` conditioning channels;
    zero at initialisation, so the starting prediction is the no-prediction baseline."""

    def __init__(self, history: int, extra: int, latent: int = 128, width: int = 256, depth: int = 4) -> None:
        super().__init__()
        self.inp = nn.Sequential(nn.Conv2d(history * latent + extra, width, 1), nn.GELU())
        self.blocks = nn.Sequential(*[ConvBlock(width, width) for _ in range(depth)])
        self.out = nn.Conv2d(width, latent, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, context: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """``context`` (B, T, C, h, w), ``condition`` (B, extra, h, w) -> change (B, C, h, w)."""
        return self.out(self.blocks(self.inp(torch.cat([context.flatten(1, 2), condition], dim=1))))


def _weighted_mean(error: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return (weight * error).sum() / weight.sum().clamp(min=1e-6)


class MaskedJEPA(nn.Module):
    def __init__(self, history: int = 5, widths: tuple[int, int, int, int] = (32, 64, 128, 128),
                 near_fire_weight: float = 10.0, variance_weight: float = 1.0, covariance_weight: float = 0.04,
                 spatial_weight: float = 1.0, temporal_weight: float = 1.0, mask_prob: float = 0.75,
                 mask_ratio: tuple[float, float] = (0.25, 0.5), fire_bias: float = 0.7) -> None:  # fmt: skip
        super().__init__()
        self.history = history
        self.encoder = DayEncoder(in_channels=IN_CHANNELS, widths=widths)
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        latent = widths[-1]
        self.spatial = ChangePredictor(history, 1, latent)  # conditioned on the hidden-cell map
        self.temporal = ChangePredictor(history, len(FORECAST_CHANNELS), latent)  # conditioned on tomorrow's forecast
        self.near_fire_weight, self.variance_weight, self.covariance_weight = (
            near_fire_weight, variance_weight, covariance_weight)  # fmt: skip
        self.spatial_weight, self.temporal_weight = spatial_weight, temporal_weight
        self.mask_prob, self.mask_ratio, self.fire_bias = mask_prob, mask_ratio, fire_bias

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        for target, online in zip(self.target_encoder.parameters(), self.encoder.parameters(), strict=True):
            target.mul_(momentum).add_(online.detach(), alpha=1 - momentum)

    def draw_mask(self, fire_today: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """Hidden cells per sample; a sample stays unmasked with probability 1 - ``mask_prob``."""
        cells = block_mask(fire_today, self.mask_ratio, fire_bias=self.fire_bias, generator=generator)
        keep = torch.rand(cells.shape[0], generator=generator) < self.mask_prob
        return cells & keep.to(cells.device)[:, None, None]

    def forward_parts(self, dynamic: torch.Tensor, static: torch.Tensor, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        """``dynamic`` (B, T + 1, C, H, W): ``history`` input days then tomorrow; ``hidden`` (B, h, w) cells of today.
        Returns context latents, both predictions and the target-encoder latents (layer-normalised)."""
        seen_today = apply_mask(dynamic[:, -2], hidden)
        seen = torch.cat([dynamic[:, :-2], seen_today[:, None]], dim=1)
        context = encode_days(self.encoder, seen, static)[-1]  # (B, T, C, h, w)
        with torch.no_grad():
            days = torch.stack([seen_today, dynamic[:, -2], dynamic[:, -1]], dim=1)
            target = encode_days(self.target_encoder, days, static)[-1]
            as_seen, clean, tomorrow = (channel_layer_norm(target[:, i]) for i in range(3))
        forecast = F.avg_pool2d(dynamic[:, -1, list(FORECAST_CHANNELS)], STRIDE, STRIDE)
        spatial = as_seen + self.spatial(context, hidden[:, None].to(context.dtype))
        temporal = as_seen + self.temporal(context, forecast)
        return {"context": context, "spatial": spatial, "temporal": temporal, "as_seen": as_seen, "clean": clean,
                "tomorrow": tomorrow}  # fmt: skip

    def loss(self, dynamic: torch.Tensor, static: torch.Tensor,
             generator: torch.Generator | None = None) -> tuple[torch.Tensor, dict[str, float]]:  # fmt: skip
        fire_today = dynamic[:, -2, FIRE_CHANNEL] > 0.5
        fire_tomorrow = dynamic[:, -1, FIRE_CHANNEL] > 0.5
        hidden = self.draw_mask(fire_today, generator)
        z = self.forward_parts(dynamic, static, hidden)
        near = near_fire_cells(fire_today, fire_tomorrow)
        weight = 1 + (self.near_fire_weight - 1) * near.float()
        sq = lambda a, b: ((a.float() - b.float()) ** 2).mean(1)
        # spatial: hidden cells only
        spatial_weight = weight * hidden.float()
        spatial_error, spatial_base = sq(z["spatial"], z["clean"]), sq(z["as_seen"], z["clean"])
        if hidden.any():
            spatial_loss = _weighted_mean(spatial_error, spatial_weight) / _weighted_mean(spatial_base, spatial_weight
                                                                                       ).clamp(min=1e-6)  # fmt: skip
        else:
            spatial_loss = spatial_error.sum() * 0.0
        temporal_error, temporal_base = sq(z["temporal"], z["tomorrow"]), sq(z["as_seen"], z["tomorrow"])
        temporal_loss = _weighted_mean(temporal_error, weight) / _weighted_mean(temporal_base, weight).clamp(min=1e-6)
        cells = z["context"][:, -1].movedim(1, -1).flatten(0, 2).float()
        variance, covariance = variance_covariance(cells)
        total = (self.spatial_weight * spatial_loss + self.temporal_weight * temporal_loss
                 + self.variance_weight * variance + self.covariance_weight * covariance)  # fmt: skip
        with torch.no_grad():
            hidden_near = hidden & near
            stats = {"spatial": spatial_loss.item(), "temporal": temporal_loss.item(), "variance": variance.item(),
                     "covariance": covariance.item(), "hidden_fraction": hidden.float().mean().item(),
                     "hidden_near_fire_cells": int(hidden_near.sum())}  # fmt: skip
        return total, stats
