from __future__ import annotations

import cv2
import numpy as np

from airmouse_x.descriptors.types import FeatureSet


class FastThenORBExtractor:
    """Detect FAST keypoints and compute ORB descriptors for them."""

    def __init__(
        self,
        *,
        max_features: int = 300,
        fast_threshold: int = 20,
        nonmax_suppression: bool = True,
    ) -> None:
        self._max_features = int(max_features)
        self._fast = cv2.FastFeatureDetector_create(
            threshold=int(fast_threshold),
            nonmaxSuppression=bool(nonmax_suppression),
        )
        self._orb = cv2.ORB_create(nfeatures=self._max_features)

    def extract(
        self,
        gray_image: np.ndarray,
        *,
        offset_xy: tuple[int, int] = (0, 0),
    ) -> FeatureSet:
        keypoints = self._fast.detect(gray_image, None)
        if not keypoints:
            return FeatureSet(points_xy=np.zeros((0, 2), dtype=np.float32), descriptors=None)

        # Keep strongest points for stable downstream descriptor computation.
        keypoints = sorted(keypoints, key=lambda kp: float(getattr(kp, "response", 0.0)), reverse=True)
        if len(keypoints) > self._max_features:
            keypoints = keypoints[: self._max_features]

        keypoints, desc = self._orb.compute(gray_image, keypoints)
        if not keypoints:
            return FeatureSet(points_xy=np.zeros((0, 2), dtype=np.float32), descriptors=None)

        pts = np.array([kp.pt for kp in keypoints], dtype=np.float32)
        ox, oy = offset_xy
        pts[:, 0] += float(ox)
        pts[:, 1] += float(oy)

        return FeatureSet(points_xy=pts, descriptors=desc)
