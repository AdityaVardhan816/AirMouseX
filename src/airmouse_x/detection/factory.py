from __future__ import annotations

import logging

from airmouse_x.detection.mediapipe_hands import MediaPipeHandsDetector
from airmouse_x.detection.null_detector import NullHandDetector
from airmouse_x.detection.types import HandDetector

logger = logging.getLogger(__name__)


def create_hand_detector(
    *,
    enabled: bool,
    backend: str,
    model_path: str,
    max_num_hands: int,
    min_detection_confidence: float,
    min_tracking_confidence: float,
    roi_padding_px: int,
    roi_min_size_px: int,
) -> HandDetector:
    if not enabled:
        return NullHandDetector()

    backend_norm = backend.strip().lower()
    if backend_norm in ("mediapipe", "mp"):
        try:
            return MediaPipeHandsDetector(
                model_path=model_path,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
                roi_padding_px=roi_padding_px,
                roi_min_size_px=roi_min_size_px,
            )
        except Exception as e:
            logger.warning("Hand detection disabled: %s", e)
            return NullHandDetector()

    logger.warning("Unknown hand detection backend '%s'; disabling.", backend)
    return NullHandDetector()
