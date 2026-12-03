"""Train an enhanced HaGRID landmark classifier (small MLP) from annotation JSONs.

This is a stronger drop-in replacement for the baseline linear softmax model.

Outputs `.npz` that the runtime loader in
`src/airmouse_x/gestures/hagrid_landmark_classifier.py` can load.

Example (recommended):
  ./.venv/bin/python scripts/train_hagrid_landmark_mlp_classifier.py \
    --ann-dir data/raw/hagrid/ann_train_val \
    --out-path models/hagrid_landmark_mlp_trainval.npz \
    --epochs 5 \
    --hidden 128

Quick sanity:
  ./.venv/bin/python scripts/train_hagrid_landmark_mlp_classifier.py \
    --ann-dir data/raw/hagrid/ann_subsample \
    --out-path models/hagrid_landmark_mlp_subsample.npz \
    --epochs 3 \
    --hidden 128 \
    --max-samples-per-class 3000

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
    hidden: int


def _feat_from_landmarks(lm: list[list[float]], *, leading_hand: str | None) -> np.ndarray | None:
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
    return pts.reshape(-1)


def _iter_samples_for_class(path: Path, class_name: str) -> Iterable[np.ndarray]:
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
            feat = _feat_from_landmarks(landmarks[i], leading_hand=hand)
            if feat is None:
                continue
            yield feat


def _list_classes(ann_dir: Path) -> list[str]:
    classes = sorted([p.stem for p in ann_dir.glob("*.json") if p.is_file()])
    if not classes:
        raise SystemExit(f"No .json files found in {ann_dir}")
    return classes


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-dir", type=Path, required=True)
    ap.add_argument("--out-path", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--val-split", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--max-samples-per-class", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=128)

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
        hidden=int(args.hidden),
    )

    rng = np.random.default_rng(cfg.seed)

    classes = _list_classes(cfg.ann_dir)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    d = 42
    k = len(classes)
    h = int(cfg.hidden)

    # He init for ReLU
    W1 = (rng.normal(size=(h, d)).astype(np.float32) * np.sqrt(2.0 / d)).astype(np.float32)
    b1 = np.zeros((h,), dtype=np.float32)
    W2 = (rng.normal(size=(k, h)).astype(np.float32) * np.sqrt(2.0 / h)).astype(np.float32)
    b2 = np.zeros((k,), dtype=np.float32)

    global_step = 0

    def forward(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Z1 = X @ W1.T + b1  # (B,h)
        A1 = _relu(Z1)
        logits = A1 @ W2.T + b2  # (B,k)
        return A1, logits

    def update_batch(X: np.ndarray, y: np.ndarray, lr: float) -> tuple[float, float]:
        nonlocal global_step

        A1, logits = forward(X)
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / np.sum(exp, axis=1, keepdims=True)

        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == y))

        B = X.shape[0]
        eps = 1e-8
        loss = -np.mean(np.log(probs[np.arange(B), y] + eps))

        grad_logits = probs
        grad_logits[np.arange(B), y] -= 1.0
        grad_logits /= B

        dW2 = grad_logits.T @ A1 + cfg.weight_decay * W2
        db2 = np.sum(grad_logits, axis=0)

        dA1 = grad_logits @ W2
        dZ1 = dA1
        dZ1[A1 <= 0.0] = 0.0

        dW1 = dZ1.T @ X + cfg.weight_decay * W1
        db1 = np.sum(dZ1, axis=0)

        W2[:] = W2 - lr * dW2
        b2[:] = b2 - lr * db2
        W1[:] = W1 - lr * dW1
        b1[:] = b1 - lr * db1

        global_step += 1
        return float(loss), acc

    # Build a mixed-class dataset (capped per class), then train with shuffled minibatches.
    X_list: list[np.ndarray] = []
    y_list: list[int] = []

    for class_name in classes:
        path = cfg.ann_dir / f"{class_name}.json"
        yi = class_to_idx[class_name]
        n_class = 0
        for x in _iter_samples_for_class(path, class_name=class_name):
            X_list.append(x)
            y_list.append(yi)
            n_class += 1
            if cfg.max_samples_per_class is not None and n_class >= cfg.max_samples_per_class:
                break

    if not X_list:
        raise SystemExit("No training samples found.")

    X_all = np.stack(X_list, axis=0).astype(np.float32)
    y_all = np.asarray(y_list, dtype=np.int64)

    n_total = int(X_all.shape[0])
    idx = rng.permutation(n_total)
    X_all = X_all[idx]
    y_all = y_all[idx]

    n_val = int(round(cfg.val_split * n_total))
    n_val = max(1, min(n_total - 1, n_val))

    X_val = X_all[:n_val]
    y_val = y_all[:n_val]
    X_tr = X_all[n_val:]
    y_tr = y_all[n_val:]

    def eval_accuracy(X: np.ndarray, y: np.ndarray, max_batches: int | None = None) -> float:
        if X.size == 0:
            return 0.0
        ok = 0
        n = 0
        bs = int(cfg.batch_size)
        batches = 0
        for i in range(0, X.shape[0], bs):
            if max_batches is not None and batches >= max_batches:
                break
            xb = X[i : i + bs]
            yb = y[i : i + bs]
            _, logits = forward(xb)
            preds = np.argmax(logits, axis=1)
            ok += int(np.sum(preds == yb))
            n += int(yb.shape[0])
            batches += 1
        return float(ok) / float(max(1, n))

    for epoch in range(1, cfg.epochs + 1):
        order = rng.permutation(X_tr.shape[0])
        X_tr = X_tr[order]
        y_tr = y_tr[order]

        train_loss_sum = 0.0
        train_acc_sum = 0.0
        train_batches = 0

        bs = int(cfg.batch_size)
        for i in range(0, X_tr.shape[0], bs):
            xb = X_tr[i : i + bs]
            yb = y_tr[i : i + bs]
            lr = cfg.lr / (1.0 + 5e-5 * global_step)
            loss, acc = update_batch(xb, yb, lr=lr)
            train_loss_sum += loss
            train_acc_sum += acc
            train_batches += 1

        train_loss = train_loss_sum / max(1, train_batches)
        train_acc = train_acc_sum / max(1, train_batches)
        val_acc = eval_accuracy(X_val, y_val)

        print(f"epoch {epoch}/{cfg.epochs} train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cfg.out_path,
        model_type=np.asarray("mlp"),
        W1=W1,
        b1=b1,
        W2=W2,
        b2=b2,
        classes=np.asarray(classes),
        feature="wrist_centered_scaled_flat42_handedness_canonical_v1",
        hidden=np.asarray(h),
        activation=np.asarray("relu"),
    )

    print(f"Saved model: {cfg.out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
