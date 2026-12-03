from __future__ import annotations

from airmouse_x.detection.types import HandDetection, HandDetector


class NullHandDetector(HandDetector):
    def detect_all(self, frame_bgr) -> list[HandDetection]:
        return []

    def detect(self, frame_bgr) -> HandDetection | None:
        return None
