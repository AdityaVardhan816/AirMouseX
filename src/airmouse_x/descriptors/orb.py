from __future__ import annotations

import cv2
import numpy as np

from airmouse_x.descriptors.types import FeatureSet


class ORBExtractor:
    def __init__(
        self,
        *,
        max_features: int = 300,
        scale_factor: float = 1.2,
        n_levels: int = 8,
        fast_threshold: int = 20,
    ) -> None:
        self._orb = cv2.ORB_create(
            nfeatures=int(max_features),
            scaleFactor=float(scale_factor),
            nlevels=int(n_levels),
            fastThreshold=int(fast_threshold),
        )

    def extract(
        self,
        gray_image: np.ndarray,
        *,
        offset_xy: tuple[int, int] = (0, 0),
    ) -> FeatureSet:
        keypoints, desc = self._orb.detectAndCompute(gray_image, None)
        if not keypoints:
            return FeatureSet(points_xy=np.zeros((0, 2), dtype=np.float32), descriptors=None)

        pts = np.array([kp.pt for kp in keypoints], dtype=np.float32)
        ox, oy = offset_xy
        pts[:, 0] += float(ox)
        pts[:, 1] += float(oy)

        return FeatureSet(points_xy=pts, descriptors=desc)
