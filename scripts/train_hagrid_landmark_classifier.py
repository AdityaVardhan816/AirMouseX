"""Train a lightweight gesture classifier from HaGRID *landmark* annotations.

This works with the Kaggle HaGRID dataset that contains only annotation JSONs
(e.g. data/raw/hagrid/ann_train_val/*.json).

Format expectation (per gesture file, e.g. like.json):
- Top-level: dict[image_id] -> record
- record has:
  - labels: list[str]
  - landmarks: list[list[[x,y], ...]]  # each entry has 21 (x,y) points in [0,1]

We treat each gesture file name as a class label and extract samples where
record.labels[i] == class_name.

Model:
- Multiclass softmax regression (linear classifier) trained with SGD.
- Features: 42D (flattened 21 (x,y) points), normalized per-sample by
  translating wrist to origin and scaling by max distance.

Outputs:
- <out_path>.npz containing weights + metadata.

Example (quick sanity train on subsample):
  ./.venv/bin/python scripts/train_hagrid_landmark_classifier.py \
    --ann-dir data/raw/hagrid/ann_subsample \
    --out-path models/hagrid_landmark_softmax_subsample.npz \
    --epochs 3 \
    --max-samples-per-class 2000

Full train (train_val):
  ./.venv/bin/python scripts/train_hagrid_landmark_classifier.py \
    --ann-dir data/raw/hagrid/ann_train_val \
    --out-path models/hagrid_landmark_softmax_trainval.npz \
    --epochs 1

"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class TrainCfg:
    ann_dir: Path
    out_path: Path
    epochs: int
    lr: float
    weight_decay: float
    batch_size: int
    val_split: float
    seed: int
    max_samples_per_class: int | None
    feature: str
    mixed_batches: bool


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - np.max(logits)
    e = np.exp(logits)
    return e / np.sum(e)


def _feat_from_landmarks(
    lm: list[list[float]],
    *,
    feature: str,
    leading_hand: str | None,
) -> np.ndarray | None:
    if not isinstance(lm, list) or len(lm) != 21:
        return None

    pts = np.asarray(lm, dtype=np.float32)
    if pts.shape != (21, 2):
        return None

    wrist = pts[0]
    pts = pts - wrist

    if leading_hand is not None and str(leading_hand).strip().lower().startswith("l"):
        pts[:, 0] = -pts[:, 0]
    scale = float(np.max(np.linalg.norm(pts, axis=1)))
    if not math.isfinite(scale) or scale <= 1e-6:
        return None

    pts = pts / scale

    if feature == "wrist_centered_scaled_flat42_handedness_canonical_v1":
        return pts.reshape(-1)

    if feature == "rotated_plus_dists57_handedness_canonical_v2":
        # Align wrist->middle_mcp (idx 9) to +Y.
        v = pts[9]
        ang = float(np.arctan2(v[1], v[0]))
        c = float(np.cos(np.pi * 0.5 - ang))
        s = float(np.sin(np.pi * 0.5 - ang))
        R = np.asarray([[c, -s], [s, c]], dtype=np.float32)
        pts_r = (pts @ R.T).astype(np.float32)

        fingertips = [4, 8, 12, 16, 20]
        tip_pts = pts_r[fingertips]
        wrist_r = pts_r[0]
        wrist_to_tip = np.linalg.norm(tip_pts - wrist_r, axis=1).astype(np.float32)  # (5,)

        pairwise = []
        for i in range(len(fingertips)):
            for j in range(i + 1, len(fingertips)):
                pairwise.append(float(np.linalg.norm(tip_pts[i] - tip_pts[j])))

        feat = np.concatenate(
            [pts_r.reshape(-1), wrist_to_tip, np.asarray(pairwise, dtype=np.float32)], axis=0
        )
        if feat.shape != (57,):
            return None
        return feat

    raise ValueError(f"unsupported feature: {feature}")


def _iter_samples_for_class(path: Path, class_name: str, *, feature: str) -> Iterable[np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return

    for _img_id, rec in data.items():
        if not isinstance(rec, dict):
            continue
        labels = rec.get("labels")
        landmarks = rec.get("landmarks")
        leading_hand = rec.get("leading_hand")
        if not isinstance(labels, list) or not isinstance(landmarks, list):
            continue
        n = min(len(labels), len(landmarks))
        for i in range(n):
            if labels[i] != class_name:
                continue
            hand = str(leading_hand) if isinstance(leading_hand, str) else None
            feat = _feat_from_landmarks(landmarks[i], feature=feature, leading_hand=hand)
            if feat is None:
                continue
            yield feat


def _list_classes(ann_dir: Path) -> list[str]:
    classes = sorted([p.stem for p in ann_dir.glob("*.json") if p.is_file()])
    if not classes:
        raise SystemExit(f"No .json files found in {ann_dir}")
    return classes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-dir", type=Path, required=True, help="HaGRID annotation dir (ann_subsample / ann_train_val)")
    ap.add_argument("--out-path", type=Path, required=True, help="Output .npz path")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--val-split", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max-samples-per-class", type=int, default=None)
    ap.add_argument(
        "--mixed-batches",
        action="store_true",
        help="Opt-in: train using mixed-class minibatches (requires --max-samples-per-class).",
    )
    ap.add_argument(
        "--feature",
        type=str,
        default="rotated_plus_dists57_handedness_canonical_v2",
        choices=[
            "wrist_centered_scaled_flat42_handedness_canonical_v1",
            "rotated_plus_dists57_handedness_canonical_v2",
        ],
    )

    args = ap.parse_args()

    cfg = TrainCfg(
        ann_dir=args.ann_dir,
        out_path=args.out_path,
        epochs=int(args.epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        batch_size=int(args.batch_size),
        val_split=float(args.val_split),
        seed=int(args.seed),
        max_samples_per_class=(int(args.max_samples_per_class) if args.max_samples_per_class is not None else None),
        feature=str(args.feature),
        mixed_batches=bool(args.mixed_batches),
    )

    rng = np.random.default_rng(cfg.seed)

    classes = _list_classes(cfg.ann_dir)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    d = 42 if cfg.feature == "wrist_centered_scaled_flat42_handedness_canonical_v1" else 57
    k = len(classes)

    W = rng.normal(scale=0.01, size=(k, d)).astype(np.float32)
    b = np.zeros((k,), dtype=np.float32)

    def update_batch(X: np.ndarray, y: np.ndarray, lr: float) -> tuple[float, float]:
        # X: (B, d), y: (B,) int
        logits = X @ W.T + b  # (B, k)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / np.sum(exp, axis=1, keepdims=True)

        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == y))

        # loss
        B = X.shape[0]
        eps = 1e-8
        loss = -np.mean(np.log(probs[np.arange(B), y] + eps))

        # gradients
        grad = probs.copy()
        grad[np.arange(B), y] -= 1.0
        grad /= B

        dW = grad.T @ X + cfg.weight_decay * W
        db = np.sum(grad, axis=0)

        W[:] = W - lr * dW
        b[:] = b - lr * db

        return float(loss), acc

    def eval_one(x: np.ndarray, yi: int) -> bool:
        probs = _softmax(W @ x + b)
        return int(np.argmax(probs)) == yi

    def eval_batch(X: np.ndarray, y: np.ndarray) -> float:
        if X.size == 0:
            return 0.0
        logits = X @ W.T + b
        preds = np.argmax(logits, axis=1)
        return float(np.mean(preds == y))

    def load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load a balanced (optionally capped) dataset into memory.

        This mode is enabled whenever --max-samples-per-class is set.
        It allows mixed-class minibatches (better optimization/accuracy).
        """

        X_train: list[np.ndarray] = []
        y_train: list[int] = []
        X_val: list[np.ndarray] = []
        y_val: list[int] = []

        for class_name in classes:
            path = cfg.ann_dir / f"{class_name}.json"
            yi = class_to_idx[class_name]

            n_class = 0
            for x in _iter_samples_for_class(path, class_name=class_name, feature=cfg.feature):
                n_class += 1
                if cfg.max_samples_per_class is not None and n_class > cfg.max_samples_per_class:
                    break

                if rng.random() < cfg.val_split:
                    X_val.append(x)
                    y_val.append(yi)
                else:
                    X_train.append(x)
                    y_train.append(yi)

        if not X_train:
            raise SystemExit("No training samples loaded. Check --ann-dir and annotations.")

        Xtr = np.stack(X_train, axis=0).astype(np.float32)
        ytr = np.asarray(y_train, dtype=np.int64)
        Xva = np.stack(X_val, axis=0).astype(np.float32) if X_val else np.zeros((0, d), dtype=np.float32)
        yva = np.asarray(y_val, dtype=np.int64) if y_val else np.zeros((0,), dtype=np.int64)
        return Xtr, ytr, Xva, yva

    global_step = 0

    if cfg.mixed_batches and cfg.max_samples_per_class is not None:
        Xtr, ytr, Xva, yva = load_dataset()
        n_train = int(Xtr.shape[0])
        for epoch in range(1, cfg.epochs + 1):
            order = rng.permutation(n_train)
            train_loss_sum = 0.0
            train_acc_sum = 0.0
            train_batches = 0

            for i0 in range(0, n_train, cfg.batch_size):
                idx = order[i0 : i0 + cfg.batch_size]
                X = Xtr[idx]
                y = ytr[idx]
                lr = cfg.lr / (1.0 + 1e-5 * global_step)
                loss, acc = update_batch(X, y, lr=lr)
                train_loss_sum += loss
                train_acc_sum += acc
                train_batches += 1
                global_step += 1

            train_loss = train_loss_sum / max(1, train_batches)
            train_acc = train_acc_sum / max(1, train_batches)
            val_acc = eval_batch(Xva, yva)
            print(
                f"epoch {epoch}/{cfg.epochs} train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}"
            )
    else:
        for epoch in range(1, cfg.epochs + 1):
            train_loss_sum = 0.0
            train_acc_sum = 0.0
            train_batches = 0

            val_n = 0
            val_ok = 0

            for class_name in classes:
                path = cfg.ann_dir / f"{class_name}.json"
                yi = class_to_idx[class_name]

                X_buf: list[np.ndarray] = []
                y_buf: list[int] = []

                n_class = 0
                for x in _iter_samples_for_class(path, class_name=class_name, feature=cfg.feature):
                    n_class += 1

                    # Streaming train/val split
                    if rng.random() < cfg.val_split:
                        val_n += 1
                        val_ok += 1 if eval_one(x, yi) else 0
                        continue

                    X_buf.append(x)
                    y_buf.append(yi)

                    if len(X_buf) >= cfg.batch_size:
                        X = np.stack(X_buf, axis=0)
                        y = np.asarray(y_buf, dtype=np.int64)

                        # Simple decay to keep stable across long runs
                        lr = cfg.lr / (1.0 + 1e-5 * global_step)
                        loss, acc = update_batch(X, y, lr=lr)
                        train_loss_sum += loss
                        train_acc_sum += acc
                        train_batches += 1
                        global_step += 1

                        X_buf.clear()
                        y_buf.clear()

                # flush
                if X_buf:
                    X = np.stack(X_buf, axis=0)
                    y = np.asarray(y_buf, dtype=np.int64)
                    lr = cfg.lr / (1.0 + 1e-5 * global_step)
                    loss, acc = update_batch(X, y, lr=lr)
                    train_loss_sum += loss
                    train_acc_sum += acc
                    train_batches += 1
                    global_step += 1

            train_loss = train_loss_sum / max(1, train_batches)
            train_acc = train_acc_sum / max(1, train_batches)
            val_acc = (val_ok / val_n) if val_n > 0 else 0.0

            print(f"epoch {epoch}/{cfg.epochs} train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cfg.out_path,
        W=W,
        b=b,
        classes=np.asarray(classes),
        feature=str(cfg.feature),
        model_type=np.asarray("softmax"),
    )

    print(f"Saved model: {cfg.out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
