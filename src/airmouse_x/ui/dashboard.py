from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import psutil


@dataclass
class DashboardState:
    paused: bool = False
    last_cpu_sample_t: float = 0.0
    cpu_percent: float = 0.0
    last_motion_dx: float = 0.0
    last_motion_dy: float = 0.0
    # simple jitter proxy: EMA of |delta motion|
    jitter_ema: float = 0.0


def update_dashboard_metrics(
    st: DashboardState,
    *,
    t: float,
    motion_dx: float | None,
    motion_dy: float | None,
    cpu_sample_period_s: float = 0.5,
    jitter_ema_alpha: float = 0.2,
) -> None:
    if (t - st.last_cpu_sample_t) >= cpu_sample_period_s:
        st.cpu_percent = float(psutil.cpu_percent(interval=None))
        st.last_cpu_sample_t = t

    if motion_dx is not None and motion_dy is not None:
        ddx = float(motion_dx - st.last_motion_dx)
        ddy = float(motion_dy - st.last_motion_dy)
        delta = (ddx * ddx + ddy * ddy) ** 0.5
        st.jitter_ema = (1.0 - jitter_ema_alpha) * st.jitter_ema + jitter_ema_alpha * float(delta)
        st.last_motion_dx = float(motion_dx)
        st.last_motion_dy = float(motion_dy)


def draw_dashboard(
    frame_bgr,
    *,
    st: DashboardState,
    fps: float | None,
    tracking_conf: float | None,
    gesture_label: str | None,
    gesture_conf: float | None,
    pinch_text: str | None,
    sensitivity: float | None = None,
    motion_deadzone: float | None = None,
) -> None:
    x0, y0 = 12, 170
    dy = 22

    lines: list[str] = []
    if st.paused:
        lines.append("PAUSED (press 'p' to resume)")

    if fps is not None and fps > 0:
        lines.append(f"FPS: {fps:5.1f}")

    lines.append(f"CPU: {st.cpu_percent:4.0f}%")
    lines.append(f"jitter: {st.jitter_ema:6.3f}")

    if tracking_conf is not None:
        lines.append(f"tracking: {tracking_conf:4.2f}")

    if sensitivity is not None:
        lines.append(f"sens: {sensitivity:0.2f}  ([/]=adjust)")
    if motion_deadzone is not None:
        lines.append(f"deadzone: {motion_deadzone:0.2f}  (-/=adjust)")

    if gesture_label is not None and gesture_conf is not None:
        lines.append(f"gesture: {gesture_label} ({gesture_conf:0.2f})")

    if pinch_text:
        lines.append(pinch_text)

    lines.append("keys: p=pause  q=quit")

    for i, s in enumerate(lines):
        cv2.putText(
            frame_bgr,
            s,
            (x0, y0 + i * dy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame_bgr,
            s,
            (x0, y0 + i * dy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )


def now() -> float:
    return time.perf_counter()
