from __future__ import annotations

import numpy as np

from airmouse_x.descriptors.fast_orb import FastThenORBExtractor
from airmouse_x.descriptors.orb import ORBExtractor


def _synthetic_checkerboard(w: int = 320, h: int = 240, block: int = 16) -> np.ndarray:
    y, x = np.indices((h, w))
    img = ((x // block + y // block) % 2) * 255
    return img.astype(np.uint8)


def test_orb_extracts_some_features() -> None:
    img = _synthetic_checkerboard()
    orb = ORBExtractor(max_features=500)
    feats = orb.extract(img)
    assert feats.points_xy.shape[1] == 2
    assert feats.points_xy.shape[0] >= 10


def test_fast_orb_extracts_some_features_and_descriptors() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(240, 320), dtype=np.uint8)
    ext = FastThenORBExtractor(max_features=500, fast_threshold=10)
    feats = ext.extract(img)
    assert feats.points_xy.shape[1] == 2
    assert feats.points_xy.shape[0] >= 10
    assert feats.descriptors is None or feats.descriptors.shape[0] == feats.points_xy.shape[0]


def test_offset_is_applied() -> None:
    img = _synthetic_checkerboard()
    orb = ORBExtractor(max_features=200)
    feats0 = orb.extract(img, offset_xy=(0, 0))
    feats1 = orb.extract(img, offset_xy=(10, 20))
    if feats0.points_xy.shape[0] == 0:
        return
    # Compare first point only (order can vary, but should shift if non-empty).
    assert np.allclose(feats1.points_xy[0], feats0.points_xy[0] + np.array([10, 20], dtype=np.float32), atol=1e-3)
