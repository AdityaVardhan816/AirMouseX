from __future__ import annotations

import cv2

from airmouse_x.detection.types import Landmark


def draw_crosshair(frame_bgr, *, x: int, y: int, size: int = 10) -> None:
    h, w = frame_bgr.shape[:2]
    x = max(0, min(w - 1, int(x)))
    y = max(0, min(h - 1, int(y)))

    cv2.line(frame_bgr, (x - size, y), (x + size, y), (0, 255, 0), 2)
    cv2.line(frame_bgr, (x, y - size), (x, y + size), (0, 255, 0), 2)
    cv2.circle(frame_bgr, (x, y), 3, (0, 255, 0), -1)


_HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)


def draw_bbox_xyxy(frame_bgr, bbox_xyxy: tuple[int, int, int, int], *, color=(255, 0, 0), thickness: int = 2) -> None:
    x1, y1, x2, y2 = bbox_xyxy
    cv2.rectangle(frame_bgr, (int(x1), int(y1)), (int(x2), int(y2)), color, int(thickness))


def draw_hand_landmarks(
    frame_bgr,
    landmarks: tuple[Landmark, ...],
    *,
    color=(0, 255, 0),
    radius: int = 2,
    thickness: int = 2,
) -> None:
    if not landmarks:
        return

    h, w = frame_bgr.shape[:2]
    pts: list[tuple[int, int]] = []
    for lm in landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))
        pts.append((x, y))

    for a, b in _HAND_CONNECTIONS:
        if a < len(pts) and b < len(pts):
            cv2.line(frame_bgr, pts[a], pts[b], color, int(thickness), cv2.LINE_AA)

    for x, y in pts:
        cv2.circle(frame_bgr, (x, y), int(radius), color, -1, cv2.LINE_AA)
