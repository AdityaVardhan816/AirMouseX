from __future__ import annotations

import math
from dataclasses import dataclass

from airmouse_x.smoothing.ema import EMA


@dataclass(frozen=True)
class MotionVector:
    dx: float
    dy: float


class MotionSmoother:
    """Stability filter for motion vectors.

    Pipeline:
      1) deadzone: suppress small jitter
      2) clamp: limit max step per frame
      3) optional EMA smoothing
    """

    def __init__(
        self,
        *,
        deadzone_px: float = 0.0,
        max_step_px: float = 0.0,
        ema_alpha: float = 0.0,
    ) -> None:
        self._deadzone = float(deadzone_px)
        self._max_step = float(max_step_px)

        self._ema_dx: EMA | None = None
        self._ema_dy: EMA | None = None
        if float(ema_alpha) > 0.0:
            a = float(ema_alpha)
            self._ema_dx = EMA(alpha=a)
            self._ema_dy = EMA(alpha=a)

    def deadzone_px(self) -> float:
        return float(self._deadzone)

    def max_step_px(self) -> float:
        return float(self._max_step)

    def ema_alpha(self) -> float:
        if self._ema_dx is None:
            return 0.0
        return float(self._ema_dx.alpha)

    def reconfigure(
        self,
        *,
        deadzone_px: float | None = None,
        max_step_px: float | None = None,
        ema_alpha: float | None = None,
    ) -> None:
        if deadzone_px is not None:
            self._deadzone = float(deadzone_px)
        if max_step_px is not None:
            self._max_step = float(max_step_px)

        if ema_alpha is not None:
            a = float(ema_alpha)
            if a > 0.0:
                self._ema_dx = EMA(alpha=a)
                self._ema_dy = EMA(alpha=a)
            else:
                self._ema_dx = None
                self._ema_dy = None

        self.reset()

    def reset(self) -> None:
        if self._ema_dx is not None:
            self._ema_dx.reset()
        if self._ema_dy is not None:
            self._ema_dy.reset()

    def apply(self, dx: float, dy: float) -> MotionVector:
        dx_f = float(dx)
        dy_f = float(dy)

        # deadzone
        if self._deadzone > 0.0:
            mag = math.hypot(dx_f, dy_f)
            if mag < self._deadzone:
                dx_f = 0.0
                dy_f = 0.0
                # Reset EMA to avoid residual drift when idle
                if self._ema_dx is not None and self._ema_dy is not None:
                    self._ema_dx.reset()
                    self._ema_dy.reset()
                return MotionVector(dx=dx_f, dy=dy_f)

        # clamp
        if self._max_step > 0.0:
            mag = math.hypot(dx_f, dy_f)
            if mag > self._max_step and mag > 0.0:
                s = self._max_step / mag
                dx_f *= s
                dy_f *= s

        # EMA
        if self._ema_dx is not None and self._ema_dy is not None:
            dx_f = self._ema_dx.update(dx_f)
            dy_f = self._ema_dy.update(dy_f)

        return MotionVector(dx=dx_f, dy=dy_f)
