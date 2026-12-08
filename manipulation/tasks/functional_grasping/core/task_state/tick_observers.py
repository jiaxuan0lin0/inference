"""Observers run after the stage tick, before advancing the sampled-step counter.

Observers may mutate only their own records; tracker, lifecycle, safety and simulation state are read-only.
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .tracker import TaskStateTracker, TickSample


class TickObserver(Protocol):
    def __call__(
        self, tracker: TaskStateTracker, sample: TickSample, step: int
    ) -> None:
        raise NotImplementedError


__all__ = ["TickObserver"]
