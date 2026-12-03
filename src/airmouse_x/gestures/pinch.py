from __future__ import annotations

import math
from dataclasses import dataclass

from airmouse_x.detection.types import HandDetection, Landmark
from airmouse_x.gestures.types import GestureEvent

# MediaPipe landmark indices
_THUMB_TIP = 4
_INDEX_TIP = 8


def _dist(a: Landmark, b: Landmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def pinch_metric(det: HandDetection, *, frame_width: int, frame_height: int) -> float | None:
    """Returns (thumb-index pixel distance) / max(roi_w, roi_h).

    Lower means more 'pinched'. Values are roughly scale-invariant.
    """

    lms = det.landmarks
    if len(lms) <= max(_THUMB_TIP, _INDEX_TIP):
        return None

    x1, y1, x2, y2 = det.roi_bbox_xyxy
    roi_w = max(1, (x2 - x1))
    roi_h = max(1, (y2 - y1))

    a = lms[_THUMB_TIP]
    b = lms[_INDEX_TIP]
    ax = float(a.x) * float(frame_width)
    ay = float(a.y) * float(frame_height)
    bx = float(b.x) * float(frame_width)
    by = float(b.y) * float(frame_height)
    d_px = math.hypot(ax - bx, ay - by)

    scale = float(max(roi_w, roi_h))
    return float(d_px / scale)


@dataclass
class PinchState:
    pinched: bool = False
    last_metric: float | None = None


class PinchGestureEngine:
    """Pinch → click/double-click events using hysteresis + hold time.

    Emits:
      - pinch_start, pinch_end
      - click (on pinch release)
      - double_click (two clicks within window)
    """

    def __init__(
        self,
        *,
        on_threshold: float = 0.18,
        off_threshold: float = 0.25,
        min_hold_s: float = 0.05,
        double_click_window_s: float = 0.35,
    ) -> None:
        if off_threshold < on_threshold:
            raise ValueError("off_threshold must be >= on_threshold")

        self._on = float(on_threshold)
        self._off = float(off_threshold)
        self._min_hold_s = float(min_hold_s)
        self._double_window = float(double_click_window_s)

        self._state = PinchState()
        self._pinch_start_t: float | None = None
        self._last_click_t: float | None = None

    def reset(self) -> None:
        self._state = PinchState()
        self._pinch_start_t = None
        self._last_click_t = None

    def state(self) -> PinchState:
        return self._state

    def update(
        self,
        det: HandDetection,
        *,
        frame_width: int,
        frame_height: int,
        t: float,
    ) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        m = pinch_metric(det, frame_width=frame_width, frame_height=frame_height)
        self._state.last_metric = m
        if m is None:
            return events

        was = self._state.pinched
        now: bool
        if was:
            now = m <= self._off
        else:
            now = m <= self._on

        if now and not was:
            self._state.pinched = True
            self._pinch_start_t = t
            events.append(GestureEvent(name="pinch_start", t=t))
            return events

        if (not now) and was:
            self._state.pinched = False
            events.append(GestureEvent(name="pinch_end", t=t))

            if self._pinch_start_t is not None and (t - self._pinch_start_t) >= self._min_hold_s:
                # click on release
                if self._last_click_t is not None and (t - self._last_click_t) <= self._double_window:
                    events.append(GestureEvent(name="double_click", t=t))
                    self._last_click_t = None
                else:
                    events.append(GestureEvent(name="click", t=t))
                    self._last_click_t = t

            self._pinch_start_t = None

        return events
