from __future__ import annotations

from typing import Protocol

import numpy as np

from airmouse_x.descriptors.types import FeatureSet


class Extractor(Protocol):
    def extract(self, gray_image: np.ndarray, *, offset_xy: tuple[int, int] = (0, 0)) -> FeatureSet: ...
