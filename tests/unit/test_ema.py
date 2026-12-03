from __future__ import annotations

from airmouse_x.smoothing.ema import EMA


def test_ema_basic() -> None:
    e = EMA(alpha=0.5)
    assert e.update(10.0) == 10.0
    assert e.update(0.0) == 5.0
    assert e.update(0.0) == 2.5
