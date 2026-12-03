from __future__ import annotations

from airmouse_x.control.cursor_mapper import CursorMapper


def test_cursor_mapper_initializes_center() -> None:
    m = CursorMapper(sensitivity=1.0)
    st = m.update(frame_width=100, frame_height=80, dx=0.0, dy=0.0)
    assert abs(st.x - 50.0) < 1e-6
    assert abs(st.y - 40.0) < 1e-6


def test_cursor_mapper_applies_motion_and_clamps() -> None:
    m = CursorMapper(sensitivity=2.0)
    m.update(frame_width=100, frame_height=80, dx=0.0, dy=0.0)
    st = m.update(frame_width=100, frame_height=80, dx=30.0, dy=-50.0)
    # 2x sensitivity makes dx=60, dy=-100 from center
    assert st.x == 99.0
    assert st.y == 0.0


def test_cursor_mapper_invert_y() -> None:
    m = CursorMapper(sensitivity=1.0, invert_y=True)
    m.update(frame_width=100, frame_height=80, dx=0.0, dy=0.0)
    st = m.update(frame_width=100, frame_height=80, dx=0.0, dy=10.0)
    assert st.y < 40.0
