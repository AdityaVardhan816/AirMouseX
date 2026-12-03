from __future__ import annotations

import logging

import cv2

from airmouse_x.detection.roi import landmarks_to_bbox_xyxy
from airmouse_x.detection.types import HandDetection, HandDetector, Landmark

logger = logging.getLogger(__name__)


class MediaPipeHandsDetector(HandDetector):
    def __init__(
        self,
        *,
        model_path: str = "",
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        roi_padding_px: int = 20,
        roi_min_size_px: int = 40,
    ) -> None:
        try:
            import mediapipe as mp  # type: ignore
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "MediaPipe is not installed/available for this Python environment. "
                "Install it with `pip install mediapipe` (if supported), or disable detection in config."
            ) from e

        self._mp = mp
        self._roi_padding_px = int(roi_padding_px)
        self._roi_min_size_px = int(roi_min_size_px)

        self._mode: str
        self._hands = None
        self._landmarker = None

        # Older MediaPipe builds expose mp.solutions.hands; some newer/limited builds
        # (e.g., on bleeding-edge Python versions) expose only the Tasks API.
        if hasattr(mp, "solutions"):
            self._mode = "solutions"
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=int(max_num_hands),
                min_detection_confidence=float(min_detection_confidence),
                min_tracking_confidence=float(min_tracking_confidence),
                model_complexity=0,
            )
        else:
            self._mode = "tasks"
            if not str(model_path).strip():
                raise ImportError(
                    "This MediaPipe build does not provide `mp.solutions`. "
                    "To enable hand detection, set `detection.model_path` to a HandLandmarker model (.task)."
                )

            from mediapipe import tasks  # type: ignore

            options = tasks.vision.HandLandmarkerOptions(
                base_options=tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=tasks.vision.RunningMode.IMAGE,
                num_hands=int(max_num_hands),
                min_hand_detection_confidence=float(min_detection_confidence),
                min_hand_presence_confidence=float(min_detection_confidence),
                min_tracking_confidence=float(min_tracking_confidence),
            )
            self._landmarker = tasks.vision.HandLandmarker.create_from_options(options)

    def detect_all(self, frame_bgr) -> list[HandDetection]:
        # MediaPipe expects RGB
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        detections: list[HandDetection] = []

        if self._mode == "solutions":
            assert self._hands is not None
            result = self._hands.process(frame_rgb)
            hand_list = result.multi_hand_landmarks or []
            handed_list = getattr(result, "multi_handedness", None) or []

            for i, hand_lms in enumerate(hand_list):
                landmarks = tuple(Landmark(x=float(lm.x), y=float(lm.y)) for lm in hand_lms.landmark)
                handedness: str | None = None
                try:
                    if i < len(handed_list):
                        label = handed_list[i].classification[0].label
                        handedness = str(label).strip().lower()
                except Exception:
                    handedness = None

                h, w = frame_bgr.shape[:2]
                bbox = landmarks_to_bbox_xyxy(
                    landmarks,
                    frame_width=w,
                    frame_height=h,
                    padding_px=self._roi_padding_px,
                    min_size_px=self._roi_min_size_px,
                )
                if bbox is None:
                    continue
                detections.append(
                    HandDetection(landmarks=landmarks, roi_bbox_xyxy=bbox, handedness=handedness)
                )
        else:
            assert self._landmarker is not None
            mp = self._mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            result = self._landmarker.detect(mp_image)
            hand_list = getattr(result, "hand_landmarks", None) or []
            cand = getattr(result, "handedness", None) or getattr(result, "handednesses", None) or []

            for i, hand_lms in enumerate(hand_list):
                landmarks = tuple(Landmark(x=float(lm.x), y=float(lm.y)) for lm in hand_lms)
                handedness = None
                try:
                    if i < len(cand):
                        cls0 = getattr(cand[i], "classification", None)
                        if cls0 and len(cls0) > 0:
                            handedness = str(cls0[0].label).strip().lower()
                except Exception:
                    handedness = None

                h, w = frame_bgr.shape[:2]
                bbox = landmarks_to_bbox_xyxy(
                    landmarks,
                    frame_width=w,
                    frame_height=h,
                    padding_px=self._roi_padding_px,
                    min_size_px=self._roi_min_size_px,
                )
                if bbox is None:
                    continue
                detections.append(
                    HandDetection(landmarks=landmarks, roi_bbox_xyxy=bbox, handedness=handedness)
                )

        return detections

    def detect(self, frame_bgr) -> HandDetection | None:
        detections = self.detect_all(frame_bgr)
        return detections[0] if detections else None
