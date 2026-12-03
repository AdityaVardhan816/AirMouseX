from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EMA:
    """Simple exponential moving average (EMA) filter."""

    alpha: float
    value: float | None = None

    def reset(self) -> None:
        self.value = None

    def update(self, x: float) -> float:
        a = float(self.alpha)
        if self.value is None:
            self.value = float(x)
        else:
            self.value = a * float(x) + (1.0 - a) * float(self.value)
        return float(self.value)
