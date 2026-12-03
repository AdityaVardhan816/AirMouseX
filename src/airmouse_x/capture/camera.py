from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from airmouse_x.config import CameraConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FramePacket:
    frame_bgr: np.ndarray
    t_capture: float


class CameraCapture:
    """Threaded 'latest-frame' capture to minimize latency (drops old frames)."""

    def __init__(self, cfg: CameraConfig) -> None:
        self._cfg = cfg
        self._cap: Optional[cv2.VideoCapture] = None

        self._lock = threading.Lock()
        self._latest: Optional[FramePacket] = None

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None:
            return

        self._open()
        self._thread = threading.Thread(target=self._run, name="camera-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None

        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def read_latest(self) -> Optional[FramePacket]:
        with self._lock:
            return self._latest

    def _open(self) -> None:
        self._cap = cv2.VideoCapture(self._cfg.index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open camera index={self._cfg.index}")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._cfg.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._cfg.height)
        self._cap.set(cv2.CAP_PROP_FPS, self._cfg.target_fps)

        # Not honored by all backends, but cheap to attempt.
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, self._cfg.buffer_size)

        logger.info(
            "Camera opened index=%s %sx%s target_fps=%s buffer=%s",
            self._cfg.index,
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(self._cap.get(cv2.CAP_PROP_FPS)),
            self._cfg.buffer_size,
        )

    def _run(self) -> None:
        assert self._cap is not None
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            if self._cfg.flip_horizontal:
                frame = cv2.flip(frame, 1)

            pkt = FramePacket(frame_bgr=frame, t_capture=time.perf_counter())
            with self._lock:
                self._latest = pkt
