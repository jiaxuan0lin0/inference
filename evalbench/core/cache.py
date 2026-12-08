"""A bounded per-object cache. A lane keeps the models of the objects it is running (compiled physics model, render
model and renderer), not of every object it has visited: unbounded per-object caches grew each runner lane from ~4 to
~10 GB in 40 minutes (R1, 11-30: ~0.5 GB per object, almost all of it the render model and its renderer)."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any


class BoundedCache:
    """A least-recently-used map of at most ``capacity`` entries; an evicted value is passed to ``evict`` (a renderer's
    ``close``, say)."""

    def __init__(self, capacity: int, evict: Callable[[Any], None] | None = None) -> None:
        if capacity < 1:
            raise ValueError(f"A cache holds at least one entry, not {capacity}.")
        self.capacity = int(capacity)
        self.evict = evict
        self._items: OrderedDict = OrderedDict()

    def get(self, key: Hashable, build: Callable[[], Any]) -> Any:
        """The entry of ``key``, built by ``build()`` when absent (the least recently used entries beyond the capacity
        evicted)."""
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        value = build()
        self._items[key] = value
        while len(self._items) > self.capacity:
            _, old = self._items.popitem(last=False)
            if self.evict is not None:
                self.evict(old)
        return value

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._items


__all__ = ["BoundedCache"]
