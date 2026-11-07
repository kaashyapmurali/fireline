"""Shared source behaviour: exclusive publication (also where hard links are refused) and pre-2018 context days."""

from __future__ import annotations

import errno
import os
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from fireline.data.sources import publish_new


def test_publish_new_links_and_never_overwrites(tmp_path: Path) -> None:
    first, target = tmp_path / "a.tmp", tmp_path / "out.npz"
    first.write_text("one")
    publish_new(first, target)
    assert target.read_text() == "one"
    second = tmp_path / "b.tmp"
    second.write_text("two")
    with pytest.raises(FileExistsError):
        publish_new(second, target)
    assert target.read_text() == "one"


def test_publish_new_falls_back_to_rename_without_hard_links(tmp_path: Path, monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise OSError(errno.EPERM, "Operation not permitted")  # what a Modal volume returns

    monkeypatch.setattr(os, "link", refuse)
    first, target = tmp_path / "a.tmp", tmp_path / "out.npz"
    first.write_text("one")
    publish_new(first, target)
    assert target.read_text() == "one" and not first.exists()
    second = tmp_path / "b.tmp"
    second.write_text("two")
    with pytest.raises(FileExistsError):
        publish_new(second, target)
    assert target.read_text() == "one"


def test_hrrr_context_days_before_2018_are_nan_without_requests() -> None:
    from fireline.data.sources.hrrr import CHANNELS, extract_aligned, in_period

    calls: list[date] = []

    def provider(day: date, forecast: bool):
        calls.append(day)
        return []

    values, coverage = extract_aligned({}, ["2017-12-30", "2017-12-31"], (2, 3), provider)
    assert values.shape == (2, len(CHANNELS), 2, 3) and np.isnan(values).all() and not coverage.any()
    assert calls == []  # nothing requested for context days
    assert not in_period("2017-12-31") and in_period("2018-01-01") and in_period("2021-12-31")
    with pytest.raises(ValueError):
        in_period("2022-01-01")
