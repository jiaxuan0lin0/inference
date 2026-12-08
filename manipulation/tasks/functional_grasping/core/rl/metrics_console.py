from __future__ import annotations

import math
import re
import unicodedata

_TARGET = re.compile(r"^Metrics/target/(\d+)/(.+)$")


def _number(value: float | None, *, percent: bool = False, precision: int = 2) -> str:
    if value is None:
        return "--"
    if not math.isfinite(value):
        return "NaN" if math.isnan(value) else ("+Inf" if value > 0 else "-Inf")
    if percent:
        return f"{value * 100:.1f}%"
    return f"{value:.{precision}f}"


def _width(value: str) -> int:
    # No ASCII character is East Asian wide or full-width: an ASCII cell is one column per character.
    if value.isascii():
        return len(value)
    return sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in value)

