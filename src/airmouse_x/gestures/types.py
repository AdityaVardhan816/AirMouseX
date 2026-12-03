from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GestureEvent:
    name: str  # e.g. 'click', 'double_click', 'pinch_start', 'pinch_end'
    t: float
