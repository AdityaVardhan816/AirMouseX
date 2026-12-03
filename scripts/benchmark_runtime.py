"""Runtime benchmark for webcam inference (detection + optional classification).

This does not open any UI window; it just runs the pipeline and prints timing.

Example:
  ./.venv/bin/python scripts/benchmark_runtime.py \
    --config configs/demo.yaml \
    --seconds 5

"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from airmouse_x.capture.camera import CameraCapture
from airmouse_x.config import load_config
from airmouse_x.detection.factory import create_hand_detector
from airmouse_x.gestures.hagrid_landmark_classifier import HagridLandmarkSoftmaxClassifier


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    a = np.asarray(values, dtype=np.float64)
    return float(np.percentile(a, p))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/demo.yaml"))
    ap.add_argument("--seconds", type=float, default=5.0)

    args = ap.parse_args()

    cfg = load_config(args.config)

    cam = CameraCapture(cfg.camera)
    detector = create_hand_detector(
        enabled=cfg.detection.enabled,
        backend=cfg.detection.backend,
        model_path=cfg.detection.model_path,
        max_num_hands=cfg.detection.max_num_hands,
        min_detection_confidence=cfg.detection.min_detection_confidence,
        min_tracking_confidence=cfg.detection.min_tracking_confidence,
        roi_padding_px=cfg.detection.roi_padding_px,
        roi_min_size_px=cfg.detection.roi_min_size_px,
    )

    clf = None
    if cfg.gestures.classifier_enabled and cfg.gestures.classifier_model_path.strip():
        clf = HagridLandmarkSoftmaxClassifier.from_npz(cfg.gestures.classifier_model_path)

    cam.start()
    try:
        t_end = time.perf_counter() + float(args.seconds)
        n_frames = 0
        n_detections = 0

        detect_ms: list[float] = []
        classify_ms: list[float] = []
        total_ms: list[float] = []

        while time.perf_counter() < t_end:
            pkt = cam.read_latest()
            if pkt is None:
                time.sleep(0.001)
                continue

            frame = pkt.frame_bgr

            t0 = time.perf_counter()
            d0 = time.perf_counter()
            det = detector.detect(frame)
            d1 = time.perf_counter()

            if det is not None:
                n_detections += 1

            c0 = time.perf_counter()
            if det is not None and clf is not None:
                _ = clf.predict(det.landmarks, handedness=det.handedness)
            c1 = time.perf_counter()
            t1 = time.perf_counter()

            n_frames += 1
            detect_ms.append(1000.0 * (d1 - d0))
            classify_ms.append(1000.0 * (c1 - c0))
            total_ms.append(1000.0 * (t1 - t0))

        elapsed = float(args.seconds)
        fps = n_frames / max(1e-9, elapsed)
        det_rate = n_detections / max(1, n_frames)

        print(f"Config: {args.config}")
        print(f"Frames: {n_frames}  seconds: {elapsed:.1f}  fps: {fps:.1f}")
        print(f"Detection rate: {det_rate:.3f}")
        print("Timings (ms):")
        print(f"  detect   p50={_pct(detect_ms, 50):.2f} p95={_pct(detect_ms, 95):.2f}")
        print(f"  classify p50={_pct(classify_ms, 50):.2f} p95={_pct(classify_ms, 95):.2f}")
        print(f"  total    p50={_pct(total_ms, 50):.2f} p95={_pct(total_ms, 95):.2f}")

        return 0
    finally:
        cam.stop()


if __name__ == "__main__":
    raise SystemExit(main())
