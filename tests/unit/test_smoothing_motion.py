from __future__ import annotations

from airmouse_x.smoothing.motion import MotionSmoother


def test_deadzone_suppresses_small_motion() -> None:
    s = MotionSmoother(deadzone_px=2.0, max_step_px=0.0, ema_alpha=0.0)
    v = s.apply(1.0, 1.0)
    assert v.dx == 0.0 and v.dy == 0.0


def test_clamp_limits_step_magnitude() -> None:
    s = MotionSmoother(deadzone_px=0.0, max_step_px=5.0, ema_alpha=0.0)
    v = s.apply(10.0, 0.0)
    assert abs(v.dx - 5.0) < 1e-6
    assert abs(v.dy - 0.0) < 1e-6


def test_ema_smooths_changes() -> None:
    s = MotionSmoother(deadzone_px=0.0, max_step_px=0.0, ema_alpha=0.5)
    v1 = s.apply(10.0, 0.0)
    v2 = s.apply(0.0, 0.0)
    # First update initializes to 10
    assert abs(v1.dx - 10.0) < 1e-6
    # Second update should decay toward 0: 0.5*0 + 0.5*10 = 5
    assert abs(v2.dx - 5.0) < 1e-6
