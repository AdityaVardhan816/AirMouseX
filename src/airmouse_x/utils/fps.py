from __future__ import annotations

import time


class FPSCounter:
    def __init__(self, ema_alpha: float = 0.2) -> None:
        self._ema_alpha = float(ema_alpha)
        self._last_t: float | None = None
        self._fps_ema: float = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last_t is None:
            self._last_t = now
            return 0.0

        dt = now - self._last_t
        self._last_t = now
        if dt <= 0:
            return self._fps_ema

        fps = 1.0 / dt
        if self._fps_ema == 0.0:
            self._fps_ema = fps
        else:
            a = self._ema_alpha
            self._fps_ema = a * fps + (1.0 - a) * self._fps_ema
        return self._fps_ema
