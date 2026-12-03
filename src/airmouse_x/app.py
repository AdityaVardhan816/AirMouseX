from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2

from airmouse_x.control.cursor_mapper import CursorMapper
from airmouse_x.control.draw import draw_bbox_xyxy, draw_crosshair, draw_hand_landmarks
from airmouse_x.descriptors.factory import create_extractor
from airmouse_x.gestures.factory import create_gesture_engine
from airmouse_x.gestures.hagrid_landmark_classifier import HagridLandmarkSoftmaxClassifier
from airmouse_x.smoothing.motion import MotionSmoother
from airmouse_x.tracking.optical_flow import LKParams, OpticalFlowMotionEstimator
from airmouse_x.ui.dashboard import DashboardState, draw_dashboard, now, update_dashboard_metrics

from airmouse_x.capture.camera import CameraCapture
from airmouse_x.config import AppConfig, load_config, load_config_merged
from airmouse_x.detection.factory import create_hand_detector
from airmouse_x.detection.types import HandDetection
from airmouse_x.logging_setup import setup_logging
from airmouse_x.utils.fps import FPSCounter

logger = logging.getLogger(__name__)


def _maybe_flip_handedness(handedness: str | None, *, flip: bool) -> str | None:
    if not flip or handedness is None:
        return handedness
    h = str(handedness).strip().lower()
    if h.startswith("l"):
        return "right"
    if h.startswith("r"):
        return "left"
    return handedness


def _select_primary_detection(detections: list[HandDetection]) -> HandDetection | None:
    if not detections:
        return None
    def area(det: HandDetection) -> int:
        x1, y1, x2, y2 = det.roi_bbox_xyxy
        return max(0, x2 - x1) * max(0, y2 - y1)
    return max(detections, key=area)


def run_with_config(cfg: AppConfig) -> int:
    setup_logging()

    cam = CameraCapture(cfg.camera)
    fps = FPSCounter(ema_alpha=0.2)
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

    extractor = create_extractor(
        enabled=cfg.descriptors.enabled,
        method=cfg.descriptors.method,
        max_features=cfg.descriptors.max_features,
        fast_threshold=cfg.descriptors.fast_threshold,
    )

    tracker: OpticalFlowMotionEstimator | None = None
    if cfg.tracking.enabled and cfg.tracking.method.strip().lower() == "optical_flow":
        tracker = OpticalFlowMotionEstimator(
            lk=LKParams(
                win_size=cfg.tracking.lk_win_size,
                max_level=cfg.tracking.lk_max_level,
                criteria_iters=cfg.tracking.lk_criteria_iters,
                criteria_eps=cfg.tracking.lk_criteria_eps,
            ),
            min_tracked_points=cfg.tracking.min_tracked_points,
            max_points=cfg.tracking.max_points,
        )

    cursor_mapper: CursorMapper | None = None
    if cfg.virtual_cursor.enabled:
        cursor_mapper = CursorMapper(
            sensitivity=cfg.virtual_cursor.sensitivity,
            invert_y=cfg.virtual_cursor.invert_y,
            smoothing_alpha=cfg.virtual_cursor.smoothing_alpha,
        )

    pinch_engine = create_gesture_engine(
        enabled=cfg.gestures.enabled,
        on_threshold=cfg.gestures.pinch_on_threshold,
        off_threshold=cfg.gestures.pinch_off_threshold,
        min_hold_s=cfg.gestures.pinch_min_hold_s,
        double_click_window_s=cfg.gestures.double_click_window_s,
    )

    gesture_classifier: HagridLandmarkSoftmaxClassifier | None = None
    if cfg.gestures.classifier_enabled and cfg.gestures.classifier_model_path.strip():
        try:
            gesture_classifier = HagridLandmarkSoftmaxClassifier.from_npz(cfg.gestures.classifier_model_path)
            logger.info("Loaded gesture classifier: %s", cfg.gestures.classifier_model_path)
        except Exception as e:
            logger.warning("Failed to load gesture classifier: %s", e)
            gesture_classifier = None

    motion_smoother: MotionSmoother | None = None
    if cfg.motion_smoothing.enabled:
        motion_smoother = MotionSmoother(
            deadzone_px=cfg.motion_smoothing.deadzone_px,
            max_step_px=cfg.motion_smoothing.max_step_px,
            ema_alpha=cfg.motion_smoothing.ema_alpha,
        )

    dash = DashboardState()

    cam.start()
    try:
        cv2.namedWindow(cfg.ui.window_name, cv2.WINDOW_NORMAL)

        last_evt_label: str | None = None
        last_evt_t: float | None = None
        last_gesture_label: str | None = None
        last_gesture_t: float | None = None

        while True:
            pkt = cam.read_latest()
            if pkt is None:
                cv2.waitKey(1)
                continue

            frame = pkt.frame_bgr
            cur_fps = fps.tick()

            t_now = now()

            full_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            detections = [] if dash.paused else detector.detect_all(frame)
            det = _select_primary_detection(detections)
            roi = None
            roi_offset = (0, 0)
            pinch_text: str | None = None
            gesture_label: str | None = None
            gesture_conf: float | None = None
            if detections:
                flip_h = cfg.gestures.flip_handedness or cfg.camera.flip_horizontal
                for det_i in detections:
                    x1, y1, x2, y2 = det_i.roi_bbox_xyxy
                    draw_bbox_xyxy(frame, det_i.roi_bbox_xyxy, color=(255, 0, 0), thickness=2)
                    draw_hand_landmarks(frame, det_i.landmarks, color=(0, 255, 0), radius=2, thickness=2)

                    if gesture_classifier is not None:
                        handed = _maybe_flip_handedness(det_i.handedness, flip=flip_h)
                        pred = gesture_classifier.predict(det_i.landmarks, handedness=handed)
                        if pred is not None and pred.confidence >= cfg.gestures.classifier_min_confidence:
                            cv2.putText(
                                frame,
                                f"{pred.label} ({pred.confidence:.2f})",
                                (x1, max(12, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (0, 255, 0),
                                2,
                                cv2.LINE_AA,
                            )
                            if last_gesture_label != pred.label:
                                last_gesture_label = pred.label
                                last_gesture_t = t_now
                            if det is det_i:
                                gesture_label = pred.label
                                gesture_conf = pred.confidence

                if det is not None:
                    x1, y1, x2, y2 = det.roi_bbox_xyxy
                    roi = frame[y1:y2, x1:x2]
                    roi_offset = (x1, y1)

                    if pinch_engine is not None:
                        events = pinch_engine.update(
                            det,
                            frame_width=frame.shape[1],
                            frame_height=frame.shape[0],
                            t=t_now,
                        )
                        if cfg.gestures.overlay:
                            if pinch_engine.state().pinched:
                                cv2.putText(
                                    frame,
                                    "PINCH",
                                    (12, 110),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.8,
                                    (0, 0, 255),
                                    2,
                                    cv2.LINE_AA,
                                )
                                pinch_text = "PINCH"
                            if events:
                                last = events[-1].name
                                last_evt_label = last
                                last_evt_t = t_now
                                cv2.putText(
                                    frame,
                                    f"gesture: {last}",
                                    (12, 138),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    (0, 0, 255),
                                    2,
                                    cv2.LINE_AA,
                                )
                                pinch_text = f"pinch_evt: {last}"

            if cfg.gestures.overlay:
                if last_evt_label is not None and last_evt_t is not None and (t_now - last_evt_t) <= 0.6:
                    cv2.putText(
                        frame,
                        f"EVENT: {last_evt_label}",
                        (12, 196),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 140, 255),
                        2,
                        cv2.LINE_AA,
                    )
                if (
                    last_gesture_label is not None
                    and last_gesture_t is not None
                    and (t_now - last_gesture_t) <= 0.6
                ):
                    cv2.putText(
                        frame,
                        f"GESTURE: {last_gesture_label}",
                        (12, 224),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

            tracking_conf: float | None = None
            motion_dx: float | None = None
            motion_dy: float | None = None

            if (not dash.paused) and extractor is not None and roi is not None and roi.size > 0:
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                feats = extractor.extract(gray, offset_xy=roi_offset)
                if feats.points_xy.shape[0] > 0:
                    for (x, y) in feats.points_xy.astype(int):
                        cv2.circle(frame, (int(x), int(y)), 1, (0, 0, 255), -1)

                    if tracker is not None:
                        motion = tracker.update(full_gray, feats.points_xy)
                        if motion is not None:
                            dx = motion.dx
                            dy = motion.dy
                            if motion_smoother is not None:
                                v = motion_smoother.apply(dx, dy)
                                dx, dy = v.dx, v.dy

                            motion_dx, motion_dy = dx, dy
                            tracking_conf = float(motion.n_tracked) / float(max(1, cfg.tracking.max_points))

                            # Draw a small arrow indicating dx/dy.
                            base = (40, 80)
                            scale = 5.0
                            tip = (int(base[0] + dx * scale), int(base[1] + dy * scale))
                            cv2.arrowedLine(frame, base, tip, (0, 255, 255), 2, tipLength=0.3)
                            cv2.putText(
                                frame,
                                f"d=({dx:+.2f},{dy:+.2f}) n={motion.n_tracked}",
                                (12, 58),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 255),
                                2,
                                cv2.LINE_AA,
                            )

                            if cursor_mapper is not None:
                                st = cursor_mapper.update(
                                    frame_width=frame.shape[1],
                                    frame_height=frame.shape[0],
                                    dx=dx,
                                    dy=dy,
                                )
                                draw_crosshair(frame, x=int(st.x), y=int(st.y), size=10)
                else:
                    if tracker is not None:
                        tracker.reset()
                    if cursor_mapper is not None:
                        cursor_mapper.reset()
                    if motion_smoother is not None:
                        motion_smoother.reset()
            else:
                if tracker is not None:
                    tracker.reset()
                if cursor_mapper is not None:
                    cursor_mapper.reset()
                if pinch_engine is not None:
                    pinch_engine.reset()
                if motion_smoother is not None:
                    motion_smoother.reset()

            update_dashboard_metrics(dash, t=t_now, motion_dx=motion_dx, motion_dy=motion_dy)

            if cfg.ui.show_dashboard:
                draw_dashboard(
                    frame,
                    st=dash,
                    fps=cur_fps if cfg.ui.show_fps else None,
                    tracking_conf=tracking_conf,
                    gesture_label=gesture_label,
                    gesture_conf=gesture_conf,
                    pinch_text=pinch_text,
                    sensitivity=(cursor_mapper.sensitivity() if cursor_mapper is not None else None),
                    motion_deadzone=(motion_smoother.deadzone_px() if motion_smoother is not None else None),
                )

            if cfg.ui.show_fps and cur_fps > 0:
                cv2.putText(
                    frame,
                    f"FPS: {cur_fps:5.1f}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(cfg.ui.window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                dash.paused = not dash.paused
                if dash.paused:
                    if tracker is not None:
                        tracker.reset()
                    if cursor_mapper is not None:
                        cursor_mapper.reset()
                    if pinch_engine is not None:
                        pinch_engine.reset()
                    if motion_smoother is not None:
                        motion_smoother.reset()

            # Simple live calibration controls (Phase 9/10 support)
            if key in (ord("["), ord("]")) and cursor_mapper is not None:
                s = cursor_mapper.sensitivity()
                if key == ord("]"):
                    s *= 1.1
                else:
                    s /= 1.1
                cursor_mapper.set_sensitivity(max(0.05, min(20.0, s)))

            if key in (ord("-"), ord("=")) and motion_smoother is not None:
                dz = motion_smoother.deadzone_px()
                if key == ord("="):
                    dz += 0.1
                else:
                    dz = max(0.0, dz - 0.1)
                motion_smoother.reconfigure(deadzone_px=dz)

        return 0
    finally:
        cam.stop()
        cv2.destroyAllWindows()


def run(config_path: str | Path = "configs/default.yaml") -> int:
    cfg = load_config(config_path)
    return run_with_config(cfg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AirMouse-X webcam demo")
    ap.add_argument("--config", default="configs/default.yaml", help="Base YAML config")
    ap.add_argument(
        "--overlay",
        action="append",
        default=[],
        help="Overlay YAML config(s) (can be repeated); merged on top of --config",
    )
    args = ap.parse_args(argv)

    cfg = load_config_merged([args.config, *args.overlay])
    return run_with_config(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
