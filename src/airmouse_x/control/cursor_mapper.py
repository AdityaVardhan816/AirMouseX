from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CursorState:
    x: float
    y: float


class CursorMapper:
    """Maps motion deltas (dx/dy in pixels) into a bounded cursor position.

    This is a virtual cursor in frame coordinates for validation. OS cursor control
    can be layered on later.
    """

    def __init__(
        self,
        *,
        sensitivity: float = 1.0,
        invert_y: bool = False,
        smoothing_alpha: float = 0.0,
    ) -> None:
        self._sensitivity = float(sensitivity)
        self._invert_y = bool(invert_y)
        self._alpha = float(smoothing_alpha)

        self._state: CursorState | None = None

    def reset(self) -> None:
        self._state = None

    def sensitivity(self) -> float:
        return float(self._sensitivity)

    def set_sensitivity(self, sensitivity: float) -> None:
        self._sensitivity = float(sensitivity)

    def state(self) -> CursorState | None:
        return self._state

    def update(self, *, frame_width: int, frame_height: int, dx: float, dy: float) -> CursorState:
        if self._state is None:
            self._state = CursorState(x=frame_width / 2.0, y=frame_height / 2.0)

        sx = dx * self._sensitivity
        sy = dy * self._sensitivity
        if self._invert_y:
            sy = -sy

        new_x = self._state.x + sx
        new_y = self._state.y + sy

        # Clamp to frame bounds
        new_x = max(0.0, min(float(frame_width - 1), new_x))
        new_y = max(0.0, min(float(frame_height - 1), new_y))

        if self._alpha > 0.0:
            a = self._alpha
            new_x = a * new_x + (1.0 - a) * self._state.x
            new_y = a * new_y + (1.0 - a) * self._state.y

        self._state = CursorState(x=new_x, y=new_y)
        return self._state
