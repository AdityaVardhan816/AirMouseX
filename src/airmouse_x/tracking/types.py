from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MotionEstimate:
    dx: float
    dy: float
    n_tracked: int
