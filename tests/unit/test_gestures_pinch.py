from __future__ import annotations

from airmouse_x.detection.types import HandDetection, Landmark
from airmouse_x.gestures.pinch import PinchGestureEngine


def _det(metric: float) -> HandDetection:
    # Build landmarks with thumb tip at (0,0) and index tip at (metric,0) (normalized).
    lms = [Landmark(0.0, 0.0) for _ in range(21)]
    lms[4] = Landmark(0.10, 0.10)
    lms[8] = Landmark(0.10 + metric, 0.10)
    return HandDetection(landmarks=tuple(lms), roi_bbox_xyxy=(0, 0, 200, 200))


def test_pinch_click_and_double_click() -> None:
    eng = PinchGestureEngine(on_threshold=0.18, off_threshold=0.25, min_hold_s=0.01, double_click_window_s=0.4)

    # Not pinched
    assert eng.update(_det(metric=0.5), frame_width=200, frame_height=200, t=0.0) == []

    # Pinch starts
    ev = eng.update(_det(metric=0.05), frame_width=200, frame_height=200, t=0.1)
    assert [e.name for e in ev] == ["pinch_start"]

    # Release -> click
    ev = eng.update(_det(metric=0.6), frame_width=200, frame_height=200, t=0.2)
    assert [e.name for e in ev] == ["pinch_end", "click"]

    # Second pinch-release quickly -> double click
    ev = eng.update(_det(metric=0.05), frame_width=200, frame_height=200, t=0.3)
    assert [e.name for e in ev] == ["pinch_start"]
    ev = eng.update(_det(metric=0.6), frame_width=200, frame_height=200, t=0.35)
    assert [e.name for e in ev] == ["pinch_end", "double_click"]
