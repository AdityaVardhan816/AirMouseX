from __future__ import annotations

from airmouse_x.gestures.pinch import PinchGestureEngine


def create_gesture_engine(*, enabled: bool, on_threshold: float, off_threshold: float, min_hold_s: float, double_click_window_s: float):
    if not enabled:
        return None
    return PinchGestureEngine(
        on_threshold=on_threshold,
        off_threshold=off_threshold,
        min_hold_s=min_hold_s,
        double_click_window_s=double_click_window_s,
    )
