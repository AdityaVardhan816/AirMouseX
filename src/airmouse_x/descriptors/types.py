from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FeatureSet:
    """Extracted features in full-frame pixel coordinates."""

    points_xy: np.ndarray  # shape (N,2), float32
    descriptors: np.ndarray | None  # ORB: uint8 array shape (N,32)
