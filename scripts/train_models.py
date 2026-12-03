"""Train and export models required by AirMouse-X.

This is the Phase 8 entrypoint: it trains and writes model artifacts into `models/`.

Currently supported (always available):
- HaGRID landmark softmax classifier (.npz) from Kaggle annotation JSONs

Optional (requires image dataset + torch/torchvision):
- Image-based classifier (see scripts/train_gesture_classifier.py)

Examples:
  # Quick sanity run (subsample)
  ./.venv/bin/python scripts/train_models.py --preset quick

  # Train on train_val annotations (can be slow)
  ./.venv/bin/python scripts/train_models.py --preset train_val --epochs 1
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--preset",
        type=str,
        default="quick",
        choices=["quick", "train_val"],
        help="quick=subsample, train_val=full ann_train_val",
    )
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-samples-per-class", type=int, default=None)
    ap.add_argument(
        "--landmark-model",
        type=str,
        default="softmax",
        choices=["softmax", "mlp"],
        help="Landmark model type: softmax (baseline) or mlp (enhanced)",
    )
    ap.add_argument("--hidden", type=int, default=128, help="MLP hidden size (if --landmark-model=mlp)")
    ap.add_argument(
        "--feature",
        type=str,
        default="rotated_plus_dists57_handedness_canonical_v2",
        help="Landmark feature id for softmax trainer",
    )

    args = ap.parse_args()

    root = Path("data/raw/hagrid")
    if args.preset == "quick":
        ann_dir = root / "ann_subsample"
        out = (
            Path("models/hagrid_landmark_softmax_subsample.npz")
            if args.landmark_model == "softmax"
            else Path("models/hagrid_landmark_mlp_subsample.npz")
        )
        max_per = args.max_samples_per_class or 2000
    else:
        ann_dir = root / "ann_train_val"
        out = (
            Path("models/hagrid_landmark_softmax_trainval.npz")
            if args.landmark_model == "softmax"
            else Path("models/hagrid_landmark_mlp_trainval.npz")
        )
        max_per = args.max_samples_per_class

    if not ann_dir.exists():
        raise SystemExit(f"Missing HaGRID annotations at {ann_dir}. Download/unzip first.")

    trainer = (
        "scripts/train_hagrid_landmark_classifier.py"
        if args.landmark_model == "softmax"
        else "scripts/train_hagrid_landmark_mlp_classifier.py"
    )

    cmd = ["./.venv/bin/python", trainer, "--ann-dir", str(ann_dir), "--out-path", str(out), "--epochs", str(int(args.epochs))]

    if max_per is not None:
        cmd += ["--max-samples-per-class", str(int(max_per))]

    if args.landmark_model == "mlp":
        cmd += ["--hidden", str(int(args.hidden))]
    else:
        cmd += ["--feature", str(args.feature)]
        # For large annotation sets, mixed-class minibatches significantly
        # improve generalization (avoid sequential-class "forgetting").
        if args.preset == "train_val" and max_per is not None:
            cmd += ["--mixed-batches"]

    _run(cmd)

    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
