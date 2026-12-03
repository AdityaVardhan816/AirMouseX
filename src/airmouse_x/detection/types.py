from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Landmark:
    """Normalized landmark in [0,1] coordinates."""

    x: float
    y: float


@dataclass(frozen=True)
class HandDetection:
    landmarks: tuple[Landmark, ...]
    roi_bbox_xyxy: tuple[int, int, int, int]  # (x1,y1,x2,y2) pixel coords
    handedness: str | None = None  # 'left' | 'right' if available


class HandDetector(Protocol):
    def detect_all(self, frame_bgr) -> list[HandDetection]: ...
    def detect(self, frame_bgr) -> HandDetection | None: ...
