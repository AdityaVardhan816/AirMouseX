from __future__ import annotations

from airmouse_x.detection.types import Landmark


def landmarks_to_bbox_xyxy(
    landmarks: tuple[Landmark, ...],
    frame_width: int,
    frame_height: int,
    padding_px: int = 20,
    min_size_px: int = 40,
) -> tuple[int, int, int, int] | None:
    """Convert normalized landmarks to a padded/clamped pixel bbox.

    Returns bbox as (x1,y1,x2,y2) with x2/y2 exclusive (slice-friendly).
    """

    if not landmarks:
        return None

    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]

    x1 = int(min(xs) * frame_width)
    x2 = int(max(xs) * frame_width)
    y1 = int(min(ys) * frame_height)
    y2 = int(max(ys) * frame_height)

    x1 -= padding_px
    y1 -= padding_px
    x2 += padding_px
    y2 += padding_px

    x1 = max(0, min(frame_width - 1, x1))
    y1 = max(0, min(frame_height - 1, y1))
    x2 = max(0, min(frame_width, x2))
    y2 = max(0, min(frame_height, y2))

    if x2 <= x1 or y2 <= y1:
        return None

    if (x2 - x1) < min_size_px or (y2 - y1) < min_size_px:
        return None

    return (x1, y1, x2, y2)
