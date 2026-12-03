from __future__ import annotations

import logging

from airmouse_x.descriptors.fast_orb import FastThenORBExtractor
from airmouse_x.descriptors.orb import ORBExtractor

logger = logging.getLogger(__name__)


def create_extractor(
    *,
    enabled: bool,
    method: str,
    max_features: int,
    fast_threshold: int,
) -> object | None:
    if not enabled:
        return None

    m = method.strip().lower()
    if m == "orb":
        return ORBExtractor(max_features=max_features, fast_threshold=fast_threshold)
    if m in ("fast_orb", "fast+orb", "fast-orb"):
        return FastThenORBExtractor(max_features=max_features, fast_threshold=fast_threshold)

    logger.warning("Unknown descriptor method '%s'; disabling.", method)
    return None
