from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from airmouse_x.detection.types import Landmark


@dataclass(frozen=True)
class GesturePrediction:
    label: str
    confidence: float


def landmarks_to_feature_wrist_centered_scaled(
    landmarks: tuple[Landmark, ...],
    *,
    handedness: str | None = None,
    canonicalize_handedness: bool = False,
) -> np.ndarray | None:
    """Convert 21 normalized landmarks into a 42D feature.

    Matches the training feature in `scripts/train_hagrid_landmark_classifier.py`:
    - translate by wrist (index 0)
    - scale by max point distance
    - flatten to (42,)
    """

    if len(landmarks) != 21:
        return None

    pts = np.empty((21, 2), dtype=np.float32)
    for i, lm in enumerate(landmarks):
        pts[i, 0] = float(lm.x)
        pts[i, 1] = float(lm.y)

    wrist = pts[0].copy()
    pts = pts - wrist

    if canonicalize_handedness and handedness is not None:
        h = str(handedness).strip().lower()
        if h.startswith("l"):
            pts[:, 0] = -pts[:, 0]

    d = np.linalg.norm(pts, axis=1)
    scale = float(np.max(d))
    if not math.isfinite(scale) or scale <= 1e-6:
        return None

    pts = pts / scale
    return pts.reshape(-1)


def landmarks_to_feature_rotated_plus_dists57_handedness_canonical_v2(
    landmarks: tuple[Landmark, ...],
    *,
    handedness: str | None,
) -> np.ndarray | None:
    """Enhanced 57D feature.

    Steps:
    - wrist-center
    - canonicalize handedness (mirror left in x)
    - scale by max point distance
    - rotate so wrist->middle_mcp (idx 9) points up
    - concatenate flattened coords (42) + wrist->fingertip dists (5) + fingertip pairwise dists (10)
    """

    x = landmarks_to_feature_wrist_centered_scaled(
        landmarks,
        handedness=handedness,
        canonicalize_handedness=True,
    )
    if x is None:
        return None

    pts = x.reshape(21, 2).copy()

    # Rotation: align wrist->middle_mcp (landmark 9) to +Y axis.
    v = pts[9]
    ang = math.atan2(float(v[1]), float(v[0]))
    # Rotate by (pi/2 - ang)
    c = math.cos(math.pi * 0.5 - ang)
    s = math.sin(math.pi * 0.5 - ang)
    R = np.asarray([[c, -s], [s, c]], dtype=np.float32)
    pts = (pts @ R.T).astype(np.float32)

    # Distances
    fingertips = [4, 8, 12, 16, 20]
    tip_pts = pts[fingertips]
    wrist = pts[0]
    wrist_to_tip = np.linalg.norm(tip_pts - wrist, axis=1)  # (5,)

    pairwise: list[float] = []
    for i in range(len(fingertips)):
        for j in range(i + 1, len(fingertips)):
            pairwise.append(float(np.linalg.norm(tip_pts[i] - tip_pts[j])))

    feat = np.concatenate(
        [pts.reshape(-1), wrist_to_tip.astype(np.float32), np.asarray(pairwise, dtype=np.float32)],
        axis=0,
    )
    if feat.shape != (57,):
        return None
    return feat


def landmarks_to_feature(
    feature: str,
    landmarks: tuple[Landmark, ...],
    *,
    handedness: str | None,
) -> np.ndarray | None:
    feature = str(feature)
    if feature == "wrist_centered_scaled_flat42":
        return landmarks_to_feature_wrist_centered_scaled(landmarks)
    if feature == "wrist_centered_scaled_flat42_handedness_canonical_v1":
        return landmarks_to_feature_wrist_centered_scaled(
            landmarks,
            handedness=handedness,
            canonicalize_handedness=True,
        )
    if feature == "rotated_plus_dists57_handedness_canonical_v2":
        return landmarks_to_feature_rotated_plus_dists57_handedness_canonical_v2(
            landmarks,
            handedness=handedness,
        )
    raise ValueError(f"unsupported feature: {feature}")


class HagridLandmarkSoftmaxClassifier:
    """Landmark gesture classifier.

    Backwards-compatible loader for the original linear softmax model and newer
    enhanced models (e.g. small MLP) stored as `.npz`.
    """

    def __init__(
        self,
        *,
        classes: list[str],
        feature: str,
        model_type: str,
        W: np.ndarray | None = None,
        b: np.ndarray | None = None,
        W1: np.ndarray | None = None,
        b1: np.ndarray | None = None,
        W2: np.ndarray | None = None,
        b2: np.ndarray | None = None,
    ) -> None:
        self._classes = list(classes)
        self._feature = str(feature)
        self._model_type = str(model_type).strip().lower()

        self._expected_dim = {
            "wrist_centered_scaled_flat42": 42,
            "wrist_centered_scaled_flat42_handedness_canonical_v1": 42,
            "rotated_plus_dists57_handedness_canonical_v2": 57,
        }.get(self._feature)
        if self._expected_dim is None:
            raise ValueError(f"unsupported feature: {self._feature}")
        if not self._classes:
            raise ValueError("classes must be non-empty")

        self._W: np.ndarray | None = None
        self._b: np.ndarray | None = None
        self._W1: np.ndarray | None = None
        self._b1: np.ndarray | None = None
        self._W2: np.ndarray | None = None
        self._b2: np.ndarray | None = None

        if self._model_type in ("softmax", "linear"):
            if W is None or b is None:
                raise ValueError("softmax model requires W and b")
            self._W = np.asarray(W, dtype=np.float32)
            self._b = np.asarray(b, dtype=np.float32)
            if self._W.ndim != 2:
                raise ValueError("W must be 2D")
            if self._W.shape[1] != int(self._expected_dim):
                raise ValueError(f"expected {self._expected_dim}D feature")
            if self._b.shape != (self._W.shape[0],):
                raise ValueError("b shape must match W rows")
            if len(self._classes) != self._W.shape[0]:
                raise ValueError("classes length must match W rows")

        elif self._model_type == "mlp":
            if W1 is None or b1 is None or W2 is None or b2 is None:
                raise ValueError("mlp model requires W1,b1,W2,b2")
            self._W1 = np.asarray(W1, dtype=np.float32)
            self._b1 = np.asarray(b1, dtype=np.float32)
            self._W2 = np.asarray(W2, dtype=np.float32)
            self._b2 = np.asarray(b2, dtype=np.float32)

            if self._W1.ndim != 2 or self._W2.ndim != 2:
                raise ValueError("W1/W2 must be 2D")
            if self._W1.shape[1] != int(self._expected_dim):
                raise ValueError(f"expected {self._expected_dim}D feature")
            if self._b1.shape != (self._W1.shape[0],):
                raise ValueError("b1 shape must match W1 rows")
            if self._b2.shape != (self._W2.shape[0],):
                raise ValueError("b2 shape must match W2 rows")
            if self._W2.shape[1] != self._W1.shape[0]:
                raise ValueError("W2 cols must match W1 rows")
            if len(self._classes) != self._W2.shape[0]:
                raise ValueError("classes length must match W2 rows")
        else:
            raise ValueError(f"unsupported model_type: {self._model_type}")

    @classmethod
    def from_npz(cls, path: str | Path) -> "HagridLandmarkSoftmaxClassifier":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(str(p))

        data = np.load(p, allow_pickle=False)
        classes = [str(x) for x in data["classes"].tolist()]
        feature = (
            str(data["feature"].item()) if hasattr(data["feature"], "item") else str(data["feature"])
        )

        model_type = "softmax"
        if "model_type" in data.files:
            model_type = (
                str(data["model_type"].item())
                if hasattr(data["model_type"], "item")
                else str(data["model_type"])
            )

        model_type_norm = str(model_type).strip().lower()
        if model_type_norm in ("softmax", "linear"):
            W = data["W"]
            b = data["b"]
            return cls(classes=classes, feature=feature, model_type="softmax", W=W, b=b)

        if model_type_norm == "mlp":
            W1 = data["W1"]
            b1 = data["b1"]
            W2 = data["W2"]
            b2 = data["b2"]
            return cls(classes=classes, feature=feature, model_type="mlp", W1=W1, b1=b1, W2=W2, b2=b2)

        raise ValueError(f"unsupported model_type in npz: {model_type}")

    @property
    def classes(self) -> list[str]:
        return list(self._classes)

    def predict_feature(self, x: np.ndarray) -> GesturePrediction:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if x.shape != (int(self._expected_dim),):
            raise ValueError(f"expected feature shape ({self._expected_dim},)")

        if self._model_type in ("softmax", "linear"):
            assert self._W is not None and self._b is not None
            logits = self._W @ x + self._b
        else:
            assert self._W1 is not None and self._b1 is not None and self._W2 is not None and self._b2 is not None
            h = self._W1 @ x + self._b1
            h = np.maximum(h, 0.0)  # ReLU
            logits = self._W2 @ h + self._b2

        logits = logits - float(np.max(logits))
        exp = np.exp(logits)
        probs = exp / float(np.sum(exp))

        idx = int(np.argmax(probs))
        return GesturePrediction(label=self._classes[idx], confidence=float(probs[idx]))

    def predict(self, landmarks: tuple[Landmark, ...], *, handedness: str | None = None) -> GesturePrediction | None:
        x = landmarks_to_feature(self._feature, landmarks, handedness=handedness)
        if x is None:
            return None
        return self.predict_feature(x)
