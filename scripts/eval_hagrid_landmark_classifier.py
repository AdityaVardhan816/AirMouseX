"""Evaluate a HaGRID landmark softmax classifier on HaGRID annotation JSONs.

This computes:
- overall accuracy
- per-class precision/recall
- confusion matrix (top confusions)
- accuracy/coverage tradeoff for confidence thresholds

Example:
  ./.venv/bin/python scripts/eval_hagrid_landmark_classifier.py \
    --ann-dir data/raw/hagrid/ann_test \
    --model models/hagrid_landmark_softmax_subsample.npz \
    --max-samples-per-class 5000

"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from airmouse_x.detection.types import Landmark
from airmouse_x.gestures.hagrid_landmark_classifier import (
    HagridLandmarkSoftmaxClassifier,
    landmarks_to_feature,
)


@dataclass(frozen=True)
class EvalCfg:
    ann_dir: Path
    model_path: Path
    max_samples_per_class: int | None


def _to_landmarks(lm: list[list[float]]) -> tuple[Landmark, ...] | None:
    if not isinstance(lm, list) or len(lm) != 21:
        return None
    out: list[Landmark] = []
    for p in lm:
        if not isinstance(p, list) or len(p) != 2:
            return None
        x, y = p
        if not (isinstance(x, (int, float)) and isinstance(y, (int, float))):
            return None
        if not (math.isfinite(float(x)) and math.isfinite(float(y))):
            return None
        out.append(Landmark(x=float(x), y=float(y)))
    return tuple(out)


def _iter_true_samples(path: Path, class_name: str, max_samples: int | None, *, feature: str):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return

    n = 0
    for _img_id, rec in data.items():
        if not isinstance(rec, dict):
            continue
        labels = rec.get("labels")
        landmarks = rec.get("landmarks")
        leading_hand = rec.get("leading_hand")
        if not isinstance(labels, list) or not isinstance(landmarks, list):
            continue
        m = min(len(labels), len(landmarks))
        for i in range(m):
            if labels[i] != class_name:
                continue
            lms = _to_landmarks(landmarks[i])
            if lms is None:
                continue
            handed = str(leading_hand).strip().lower() if isinstance(leading_hand, str) else None
            feat = landmarks_to_feature(feature, lms, handedness=handed)
            if feat is None:
                continue
            yield feat
            n += 1
            if max_samples is not None and n >= max_samples:
                return


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b != 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-dir", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--max-samples-per-class", type=int, default=None)

    args = ap.parse_args()
    cfg = EvalCfg(
        ann_dir=args.ann_dir,
        model_path=args.model,
        max_samples_per_class=(int(args.max_samples_per_class) if args.max_samples_per_class is not None else None),
    )

    clf = HagridLandmarkSoftmaxClassifier.from_npz(cfg.model_path)
    classes = clf.classes
    k = len(classes)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    ann_files = sorted([p for p in cfg.ann_dir.glob("*.json") if p.is_file()])
    if not ann_files:
        raise SystemExit(f"No .json files found in {cfg.ann_dir}")

    confusion = np.zeros((k, k), dtype=np.int64)  # [true, pred]
    true_counts = np.zeros((k,), dtype=np.int64)
    pred_counts = np.zeros((k,), dtype=np.int64)

    # Track confidence thresholds: accepted correct / accepted total
    thresholds = [0.0, 0.5, 0.7, 0.9]
    acc_ok = {t: 0 for t in thresholds}
    acc_n = {t: 0 for t in thresholds}

    total = 0
    correct = 0

    try:
        feature = str(getattr(clf, "_feature", "wrist_centered_scaled_flat42"))
    except Exception:
        feature = "wrist_centered_scaled_flat42"

    def predict_proba(x: np.ndarray) -> tuple[int, float]:
        pred = clf.predict_feature(x)
        return class_to_idx[pred.label], pred.confidence

    for path in ann_files:
        true_label = path.stem
        if true_label not in class_to_idx:
            continue
        yi = class_to_idx[true_label]

        for x in _iter_true_samples(
            path,
            class_name=true_label,
            max_samples=cfg.max_samples_per_class,
            feature=feature,
        ):
            total += 1
            true_counts[yi] += 1

            pi, conf = predict_proba(x)
            pred_counts[pi] += 1
            confusion[yi, pi] += 1

            ok = pi == yi
            if ok:
                correct += 1

            for t in thresholds:
                if conf >= t:
                    acc_n[t] += 1
                    if ok:
                        acc_ok[t] += 1

    overall_acc = _safe_div(correct, total)
    print(f"Model: {cfg.model_path}")
    print(f"Eval : {cfg.ann_dir}")
    print(f"Samples: {total}")
    print(f"Overall accuracy: {overall_acc:.4f}")

    print("\nAccuracy vs confidence threshold:")
    for t in thresholds:
        cov = _safe_div(acc_n[t], total)
        acc = _safe_div(acc_ok[t], acc_n[t])
        print(f"  thr>={t:.1f}: coverage={cov:.3f} acc={acc:.4f} (n={acc_n[t]})")

    print("\nPer-class metrics:")
    rows = []
    for i, c in enumerate(classes):
        tp = int(confusion[i, i])
        fp = int(np.sum(confusion[:, i]) - tp)
        fn = int(np.sum(confusion[i, :]) - tp)
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        rows.append((c, int(true_counts[i]), prec, rec))

    # show the worst recall classes first
    rows.sort(key=lambda r: r[3])
    for c, n, prec, rec in rows:
        print(f"  {c:16s} n={n:6d} prec={prec:.3f} rec={rec:.3f}")

    print("\nTop confusions (true -> pred):")
    confusions: list[tuple[int, int, int]] = []
    for ti in range(k):
        for pi in range(k):
            if ti == pi:
                continue
            v = int(confusion[ti, pi])
            if v > 0:
                confusions.append((v, ti, pi))
    confusions.sort(reverse=True)
    for v, ti, pi in confusions[:15]:
        print(f"  {classes[ti]} -> {classes[pi]} : {v}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
