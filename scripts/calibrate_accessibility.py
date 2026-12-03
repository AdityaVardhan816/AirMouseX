"""Minimal accessibility calibration wizard (Phase 9).

Writes a calibrated YAML snippet you can merge into your config.

What it calibrates (simple, pragmatic defaults):
- motion smoothing deadzone (based on wrist jitter while holding still)
- virtual cursor sensitivity (based on wrist motion while moving)
- pinch thresholds (based on pinch_metric during open vs pinched)

Usage:
  ./.venv/bin/python scripts/calibrate_accessibility.py \
    --config configs/default.yaml \
    --out configs/calibrated.yaml

Notes:
- Requires hand detection landmarks at runtime (MediaPipe HandLandmarker .task).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import yaml

from airmouse_x.capture.camera import CameraCapture
from airmouse_x.config import load_config
from airmouse_x.detection.factory import create_hand_detector
from airmouse_x.gestures.pinch import pinch_metric


def _put(frame, text: str, y: int) -> None:
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)


def _collect_for_seconds(cam: CameraCapture, detector, seconds: float) -> list[tuple[float, float, float]]:
    """Return list of (t, wrist_x_px, wrist_y_px) for frames with a detection."""
    out: list[tuple[float, float, float]] = []
    t_end = time.perf_counter() + float(seconds)

    while time.perf_counter() < t_end:
        pkt = cam.read_latest()
        if pkt is None:
            cv2.waitKey(1)
            continue

        frame = pkt.frame_bgr
        det = detector.detect(frame)
        if det is not None and len(det.landmarks) >= 1:
            w = det.landmarks[0]
            out.append((time.perf_counter(), float(w.x) * frame.shape[1], float(w.y) * frame.shape[0]))

        cv2.waitKey(1)

    return out


def _median_abs_step(points: list[tuple[float, float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    steps: list[float] = []
    for (_, x0, y0), (_, x1, y1) in zip(points[:-1], points[1:]):
        dx = x1 - x0
        dy = y1 - y0
        steps.append((dx * dx + dy * dy) ** 0.5)
    steps.sort()
    return float(steps[len(steps) // 2])


def _collect_pinch_metrics(cam: CameraCapture, detector, seconds: float) -> list[float]:
    vals: list[float] = []
    t_end = time.perf_counter() + float(seconds)
    while time.perf_counter() < t_end:
        pkt = cam.read_latest()
        if pkt is None:
            cv2.waitKey(1)
            continue
        frame = pkt.frame_bgr
        det = detector.detect(frame)
        if det is not None:
            m = pinch_metric(det, frame_width=frame.shape[1], frame_height=frame.shape[0])
            if m is not None:
                vals.append(float(m))
        cv2.waitKey(1)
    return vals


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    ap.add_argument("--out", type=Path, default=Path("configs/calibrated.yaml"))
    ap.add_argument("--still-seconds", type=float, default=3.0)
    ap.add_argument("--move-seconds", type=float, default=4.0)
    ap.add_argument("--pinch-seconds", type=float, default=2.0)

    args = ap.parse_args()

    cfg = load_config(args.config)

    # Force detector on for calibration.
    if not cfg.detection.model_path.strip():
        raise SystemExit(
            "Calibration requires detection.model_path to point to a MediaPipe HandLandmarker .task file."
        )

    detector = create_hand_detector(
        enabled=True,
        backend=cfg.detection.backend,
        model_path=cfg.detection.model_path,
        max_num_hands=1,
        min_detection_confidence=cfg.detection.min_detection_confidence,
        min_tracking_confidence=cfg.detection.min_tracking_confidence,
        roi_padding_px=cfg.detection.roi_padding_px,
        roi_min_size_px=cfg.detection.roi_min_size_px,
    )

    cam = CameraCapture(cfg.camera)
    cam.start()
    try:
        cv2.namedWindow("calibrate", cv2.WINDOW_NORMAL)

        # Step 1: stillness jitter
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.0:
            pkt = cam.read_latest()
            if pkt is None:
                cv2.waitKey(1)
                continue
            frame = pkt.frame_bgr.copy()
            _put(frame, "Calibration: hold your hand STILL", 40)
            _put(frame, f"Collecting for {args.still_seconds:.1f}s...", 70)
            cv2.imshow("calibrate", frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                return 1

        still_pts = _collect_for_seconds(cam, detector, args.still_seconds)
        jitter_med = _median_abs_step(still_pts)
        deadzone_px = max(0.0, 2.5 * jitter_med)

        # Step 2: motion scale
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.0:
            pkt = cam.read_latest()
            if pkt is None:
                cv2.waitKey(1)
                continue
            frame = pkt.frame_bgr.copy()
            _put(frame, "Now MOVE your hand around", 40)
            _put(frame, f"Collecting for {args.move_seconds:.1f}s...", 70)
            cv2.imshow("calibrate", frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                return 1

        move_pts = _collect_for_seconds(cam, detector, args.move_seconds)
        move_med = _median_abs_step(move_pts)

        # Heuristic: map typical per-frame wrist step to ~8 pixels cursor step.
        target_px = 8.0
        sensitivity = target_px / max(1e-3, move_med)
        sensitivity = float(max(0.1, min(10.0, sensitivity)))

        # Step 3: pinch thresholds
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.0:
            pkt = cam.read_latest()
            if pkt is None:
                cv2.waitKey(1)
                continue
            frame = pkt.frame_bgr.copy()
            _put(frame, "Open hand (NOT pinched)", 40)
            _put(frame, f"Collecting for {args.pinch_seconds:.1f}s...", 70)
            cv2.imshow("calibrate", frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                return 1

        open_vals = _collect_pinch_metrics(cam, detector, args.pinch_seconds)

        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.0:
            pkt = cam.read_latest()
            if pkt is None:
                cv2.waitKey(1)
                continue
            frame = pkt.frame_bgr.copy()
            _put(frame, "Now PINCH and hold", 40)
            _put(frame, f"Collecting for {args.pinch_seconds:.1f}s...", 70)
            cv2.imshow("calibrate", frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                return 1

        pinch_vals = _collect_pinch_metrics(cam, detector, args.pinch_seconds)

        if open_vals and pinch_vals:
            open_med = sorted(open_vals)[len(open_vals) // 2]
            pinch_med = sorted(pinch_vals)[len(pinch_vals) // 2]
            mid = 0.5 * (open_med + pinch_med)
            # Hysteresis margin
            on_th = float(min(mid, pinch_med) + 0.05)
            off_th = float(max(mid, open_med) - 0.05)
            if off_th < on_th:
                on_th, off_th = float(min(pinch_med, open_med)), float(max(pinch_med, open_med))
        else:
            on_th = cfg.gestures.pinch_on_threshold
            off_th = cfg.gestures.pinch_off_threshold

        out_yaml = {
            "control": {
                "virtual_cursor": {
                    "enabled": True,
                    "sensitivity": float(sensitivity),
                    "invert_y": bool(cfg.virtual_cursor.invert_y),
                    "smoothing_alpha": float(cfg.virtual_cursor.smoothing_alpha),
                }
            },
            "smoothing": {
                "motion": {
                    "enabled": True,
                    "deadzone_px": float(deadzone_px),
                    "max_step_px": float(cfg.motion_smoothing.max_step_px or 0.0),
                    "ema_alpha": float(cfg.motion_smoothing.ema_alpha or 0.0),
                }
            },
            "gestures": {
                "enabled": True,
                "overlay": True,
                "pinch": {
                    "on_threshold": float(on_th),
                    "off_threshold": float(off_th),
                    "min_hold_s": float(cfg.gestures.pinch_min_hold_s),
                    "double_click_window_s": float(cfg.gestures.double_click_window_s),
                },
            },
        }

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(yaml.safe_dump(out_yaml, sort_keys=False), encoding="utf-8")

        print(f"Wrote calibration profile: {args.out}")
        print(f"  sensitivity={sensitivity:.3f}")
        print(f"  deadzone_px={deadzone_px:.3f}")
        print(f"  pinch_on={on_th:.3f} pinch_off={off_th:.3f}")

        return 0
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
