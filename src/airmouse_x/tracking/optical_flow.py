from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from airmouse_x.tracking.types import MotionEstimate


@dataclass(frozen=True)
class LKParams:
    win_size: int = 21
    max_level: int = 3
    criteria_iters: int = 20
    criteria_eps: float = 0.03


class OpticalFlowMotionEstimator:
    """Estimate frame-to-frame motion via LK optical flow on tracked points.

    Usage pattern:
      - Call update(gray, points_xy) every frame.
      - First call initializes state and returns None.
      - Subsequent calls return a robust median dx/dy from tracked points.

    Points are expected in full-frame pixel coordinates.
    """

    def __init__(
        self,
        *,
        lk: LKParams = LKParams(),
        min_tracked_points: int = 15,
        max_points: int = 300,
    ) -> None:
        self._lk = lk
        self._min_tracked_points = int(min_tracked_points)
        self._max_points = int(max_points)

        self._prev_gray: np.ndarray | None = None
        self._prev_pts: np.ndarray | None = None  # shape (N,2) float32

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_pts = None

    def update(self, gray: np.ndarray, points_xy: np.ndarray) -> MotionEstimate | None:
        gray_u8 = gray
        if gray_u8.dtype != np.uint8:
            gray_u8 = np.clip(gray_u8, 0, 255).astype(np.uint8)

        pts = points_xy.astype(np.float32, copy=False)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("points_xy must have shape (N,2)")

        if pts.shape[0] > self._max_points:
            pts = pts[: self._max_points]

        if self._prev_gray is None or self._prev_pts is None or self._prev_pts.shape[0] == 0:
            self._prev_gray = gray_u8
            self._prev_pts = pts
            return None

        prev_pts = self._prev_pts.reshape(-1, 1, 2)
        next_pts, status, _err = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray_u8,
            prev_pts,
            None,
            winSize=(int(self._lk.win_size), int(self._lk.win_size)),
            maxLevel=int(self._lk.max_level),
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                int(self._lk.criteria_iters),
                float(self._lk.criteria_eps),
            ),
        )

        self._prev_gray = gray_u8
        self._prev_pts = pts

        if next_pts is None or status is None:
            return None

        status = status.reshape(-1).astype(bool)
        if not np.any(status):
            return None

        prev_good = prev_pts.reshape(-1, 2)[status]
        next_good = next_pts.reshape(-1, 2)[status]
        disp = next_good - prev_good

        if disp.shape[0] < self._min_tracked_points:
            return None

        dx = float(np.median(disp[:, 0]))
        dy = float(np.median(disp[:, 1]))
        return MotionEstimate(dx=dx, dy=dy, n_tracked=int(disp.shape[0]))
