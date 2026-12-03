from __future__ import annotations

from pathlib import Path

import numpy as np

from airmouse_x.detection.types import Landmark
from airmouse_x.gestures.hagrid_landmark_classifier import (
    HagridLandmarkSoftmaxClassifier,
    landmarks_to_feature_wrist_centered_scaled,
)


def _dummy_landmarks() -> tuple[Landmark, ...]:
    # Simple increasing pattern; wrist at (0.1, 0.1)
    pts: list[Landmark] = []
    for i in range(21):
        pts.append(Landmark(x=0.1 + 0.01 * i, y=0.1 + 0.005 * i))
    return tuple(pts)


def test_landmarks_to_feature_shape_and_nonzero() -> None:
    x = landmarks_to_feature_wrist_centered_scaled(_dummy_landmarks())
    assert x is not None
    assert x.shape == (42,)
    assert float(np.linalg.norm(x)) > 0


def test_classifier_loads_and_predicts(tmp_path: Path) -> None:
    classes = ["a", "b"]
    W = np.zeros((2, 42), dtype=np.float32)
    b = np.zeros((2,), dtype=np.float32)

    # Make class 'b' always win by bias.
    b[1] = 1.0

    out = tmp_path / "m.npz"
    np.savez(out, W=W, b=b, classes=np.asarray(classes), feature="wrist_centered_scaled_flat42")

    clf = HagridLandmarkSoftmaxClassifier.from_npz(out)
    pred = clf.predict(_dummy_landmarks())
    assert pred is not None
    assert pred.label == "b"
    assert 0.0 <= pred.confidence <= 1.0
