from __future__ import annotations

from airmouse_x.detection.roi import landmarks_to_bbox_xyxy
from airmouse_x.detection.types import Landmark


def test_landmarks_to_bbox_xyxy_padding_and_clamp() -> None:
    landmarks = (
        Landmark(0.10, 0.20),
        Landmark(0.20, 0.25),
        Landmark(0.15, 0.30),
    )

    bbox = landmarks_to_bbox_xyxy(
        landmarks,
        frame_width=100,
        frame_height=200,
        padding_px=10,
        min_size_px=1,
    )
    assert bbox is not None
    x1, y1, x2, y2 = bbox
    assert x1 <= 10 and y1 <= 30
    assert x2 >= 30 and y2 >= 70


def test_landmarks_to_bbox_xyxy_rejects_too_small() -> None:
    landmarks = (Landmark(0.50, 0.50), Landmark(0.505, 0.505))
    bbox = landmarks_to_bbox_xyxy(
        landmarks,
        frame_width=1000,
        frame_height=1000,
        padding_px=0,
        min_size_px=50,
    )
    assert bbox is None
