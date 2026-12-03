from __future__ import annotations

import numpy as np
import cv2

from airmouse_x.tracking.optical_flow import LKParams, OpticalFlowMotionEstimator


def test_optical_flow_estimates_translation() -> None:
    h, w = 200, 240
    prev = np.zeros((h, w), dtype=np.uint8)

    rng = np.random.default_rng(0)
    pts = []
    for _ in range(80):
        x = int(rng.integers(30, w - 30))
        y = int(rng.integers(30, h - 30))
        pts.append((x, y))
        cv2.circle(prev, (x, y), 2, 255, -1)

    dx_true, dy_true = 7.0, -4.0
    M = np.array([[1.0, 0.0, dx_true], [0.0, 1.0, dy_true]], dtype=np.float32)
    curr = cv2.warpAffine(prev, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)

    points_xy = np.array(pts, dtype=np.float32)

    est = OpticalFlowMotionEstimator(
        lk=LKParams(win_size=31, max_level=3, criteria_iters=30, criteria_eps=0.01),
        min_tracked_points=20,
        max_points=300,
    )

    assert est.update(prev, points_xy) is None
    motion = est.update(curr, points_xy)
    assert motion is not None

    assert abs(motion.dx - dx_true) < 1.5
    assert abs(motion.dy - dy_true) < 1.5
    assert motion.n_tracked >= 20
