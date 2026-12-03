from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import platform

import yaml


@dataclass(frozen=True)
class CameraConfig:
    index: int = 0
    width: int = 1280
    height: int = 720
    target_fps: int = 60
    buffer_size: int = 1
    flip_horizontal: bool = True


@dataclass(frozen=True)
class UIConfig:
    window_name: str = "AirMouse-X"
    show_fps: bool = True
    show_dashboard: bool = True


@dataclass(frozen=True)
class HandDetectionConfig:
    enabled: bool = False
    backend: str = "mediapipe"
    model_path: str = ""
    max_num_hands: int = 1
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    roi_padding_px: int = 20
    roi_min_size_px: int = 40


@dataclass(frozen=True)
class DescriptorConfig:
    enabled: bool = False
    method: str = "orb"  # orb | fast_orb
    max_features: int = 300
    fast_threshold: int = 20


@dataclass(frozen=True)
class TrackingConfig:
    enabled: bool = False
    method: str = "optical_flow"
    lk_win_size: int = 21
    lk_max_level: int = 3
    lk_criteria_iters: int = 20
    lk_criteria_eps: float = 0.03
    min_tracked_points: int = 15
    max_points: int = 300


@dataclass(frozen=True)
class VirtualCursorConfig:
    enabled: bool = False
    sensitivity: float = 1.0
    invert_y: bool = False
    smoothing_alpha: float = 0.0


@dataclass(frozen=True)
class OSCursorConfig:
    enabled: bool = False
    sensitivity: float = 1.0
    invert_y: bool = False
    accel_enabled: bool = True
    accel_strength: float = 1.0
    accel_ref_px: float = 3.0


@dataclass(frozen=True)
class GestureConfig:
    enabled: bool = False
    overlay: bool = True
    classifier_enabled: bool = False
    classifier_model_path: str = ""
    classifier_min_confidence: float = 0.5
    flip_handedness: bool = False
    pinch_on_threshold: float = 0.18
    pinch_off_threshold: float = 0.25
    pinch_min_hold_s: float = 0.05
    double_click_window_s: float = 0.35


@dataclass(frozen=True)
class MotionSmoothingConfig:
    enabled: bool = False
    deadzone_px: float = 0.0
    max_step_px: float = 0.0
    ema_alpha: float = 0.0


@dataclass(frozen=True)
class ClutchConfig:
    enabled: bool = False
    gestures: tuple[str, ...] = ("mute",)


@dataclass(frozen=True)
class ScrollConfig:
    enabled: bool = False
    gestures: tuple[str, ...] = ("two",)
    sensitivity: float = 25.0
    invert: bool = False
    allow_click_while_scrolling: bool = False


@dataclass(frozen=True)
class WorkspaceSwipeConfig:
    enabled: bool = False
    gestures: tuple[str, ...] = ("palm",)
    velocity_threshold_px_s: float = 1200.0
    cooldown_s: float = 0.9
    modifiers: tuple[str, ...] = ("ctrl",)


@dataclass(frozen=True)
class ZoomConfig:
    enabled: bool = False
    gestures: tuple[str, ...] = ("palm",)
    step_px: float = 35.0
    cooldown_s: float = 0.08
    modifiers: tuple[str, ...] = ("cmd",)
    zoom_in_key: str = "="
    zoom_out_key: str = "-"


@dataclass(frozen=True)
class DwellClickConfig:
    enabled: bool = False
    dwell_s: float = 1.2
    speed_threshold_px_s: float = 70.0
    cooldown_s: float = 1.0


@dataclass(frozen=True)
class MediaConfig:
    enabled: bool = False
    cooldown_s: float = 0.6
    play_pause_gesture: str = "fist"
    volume_up_gesture: str = "like"
    volume_down_gesture: str = "dislike"
    mute_gesture: str = "ok"


@dataclass(frozen=True)
class InteractionsConfig:
    clutch: ClutchConfig = ClutchConfig()
    scroll: ScrollConfig = ScrollConfig()
    workspace_swipe: WorkspaceSwipeConfig = WorkspaceSwipeConfig()
    zoom: ZoomConfig = ZoomConfig()
    dwell_click: DwellClickConfig = DwellClickConfig()
    media: MediaConfig = MediaConfig()


@dataclass(frozen=True)
class HUDConfig:
    enabled: bool = False
    size_px: int = 28
    alpha: float = 0.65
    offset_x: int = 18
    offset_y: int = 18
    show_dwell: bool = True


@dataclass(frozen=True)
class AudioConfig:
    enabled: bool = False
    click_sound: str = "/System/Library/Sounds/Pop.aiff"
    double_click_sound: str = "/System/Library/Sounds/Glass.aiff"
    swipe_sound: str = "/System/Library/Sounds/Tink.aiff"
    zoom_sound: str = "/System/Library/Sounds/Purr.aiff"
    media_sound: str = "/System/Library/Sounds/Pop.aiff"


@dataclass(frozen=True)
class FeedbackConfig:
    hud: HUDConfig = HUDConfig()
    audio: AudioConfig = AudioConfig()


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig = CameraConfig()
    ui: UIConfig = UIConfig()
    detection: HandDetectionConfig = HandDetectionConfig()
    descriptors: DescriptorConfig = DescriptorConfig()
    tracking: TrackingConfig = TrackingConfig()
    virtual_cursor: VirtualCursorConfig = VirtualCursorConfig()
    os_cursor: OSCursorConfig = OSCursorConfig()
    gestures: GestureConfig = GestureConfig()
    motion_smoothing: MotionSmoothingConfig = MotionSmoothingConfig()
    interactions: InteractionsConfig = InteractionsConfig()
    feedback: FeedbackConfig = FeedbackConfig()


def _deep_get(d: dict[str, Any], path: list[str], default: Any) -> Any:
    cur: Any = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge overlay into base and return a new dict."""
    out: dict[str, Any] = dict(base)
    for k, v in overlay.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _as_str_tuple(v: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(v, (list, tuple)):
        out: list[str] = []
        for x in v:
            s = str(x).strip()
            if s:
                out.append(s)
        return tuple(out) if out else default
    if isinstance(v, str):
        s = v.strip()
        return (s,) if s else default
    return default


def _default_zoom_modifiers() -> tuple[str, ...]:
    return ("cmd",) if platform.system().lower() == "darwin" else ("ctrl",)


def _parse_raw_config(raw: dict[str, Any]) -> AppConfig:
    # Keep all parsing logic in one place so we can support config overlays.


    cam = CameraConfig(
        index=int(_deep_get(raw, ["camera", "index"], CameraConfig.index)),
        width=int(_deep_get(raw, ["camera", "width"], CameraConfig.width)),
        height=int(_deep_get(raw, ["camera", "height"], CameraConfig.height)),
        target_fps=int(_deep_get(raw, ["camera", "target_fps"], CameraConfig.target_fps)),
        buffer_size=int(_deep_get(raw, ["camera", "buffer_size"], CameraConfig.buffer_size)),
        flip_horizontal=bool(
            _deep_get(raw, ["camera", "flip_horizontal"], CameraConfig.flip_horizontal)
        ),
    )

    ui = UIConfig(
        window_name=str(_deep_get(raw, ["ui", "window_name"], UIConfig.window_name)),
        show_fps=bool(_deep_get(raw, ["ui", "show_fps"], UIConfig.show_fps)),
        show_dashboard=bool(_deep_get(raw, ["ui", "show_dashboard"], UIConfig.show_dashboard)),
    )

    det = HandDetectionConfig(
        enabled=bool(_deep_get(raw, ["detection", "enabled"], HandDetectionConfig.enabled)),
        backend=str(_deep_get(raw, ["detection", "backend"], HandDetectionConfig.backend)),
        model_path=str(_deep_get(raw, ["detection", "model_path"], HandDetectionConfig.model_path)),
        max_num_hands=int(
            _deep_get(raw, ["detection", "max_num_hands"], HandDetectionConfig.max_num_hands)
        ),
        min_detection_confidence=float(
            _deep_get(
                raw,
                ["detection", "min_detection_confidence"],
                HandDetectionConfig.min_detection_confidence,
            )
        ),
        min_tracking_confidence=float(
            _deep_get(
                raw,
                ["detection", "min_tracking_confidence"],
                HandDetectionConfig.min_tracking_confidence,
            )
        ),
        roi_padding_px=int(
            _deep_get(raw, ["detection", "roi_padding_px"], HandDetectionConfig.roi_padding_px)
        ),
        roi_min_size_px=int(
            _deep_get(raw, ["detection", "roi_min_size_px"], HandDetectionConfig.roi_min_size_px)
        ),
    )

    desc = DescriptorConfig(
        enabled=bool(_deep_get(raw, ["descriptors", "enabled"], DescriptorConfig.enabled)),
        method=str(_deep_get(raw, ["descriptors", "method"], DescriptorConfig.method)),
        max_features=int(
            _deep_get(raw, ["descriptors", "max_features"], DescriptorConfig.max_features)
        ),
        fast_threshold=int(
            _deep_get(raw, ["descriptors", "fast_threshold"], DescriptorConfig.fast_threshold)
        ),
    )

    trk = TrackingConfig(
        enabled=bool(_deep_get(raw, ["tracking", "enabled"], TrackingConfig.enabled)),
        method=str(_deep_get(raw, ["tracking", "method"], TrackingConfig.method)),
        lk_win_size=int(_deep_get(raw, ["tracking", "lk_win_size"], TrackingConfig.lk_win_size)),
        lk_max_level=int(
            _deep_get(raw, ["tracking", "lk_max_level"], TrackingConfig.lk_max_level)
        ),
        lk_criteria_iters=int(
            _deep_get(raw, ["tracking", "lk_criteria_iters"], TrackingConfig.lk_criteria_iters)
        ),
        lk_criteria_eps=float(
            _deep_get(raw, ["tracking", "lk_criteria_eps"], TrackingConfig.lk_criteria_eps)
        ),
        min_tracked_points=int(
            _deep_get(
                raw,
                ["tracking", "min_tracked_points"],
                TrackingConfig.min_tracked_points,
            )
        ),
        max_points=int(_deep_get(raw, ["tracking", "max_points"], TrackingConfig.max_points)),
    )

    vcur = VirtualCursorConfig(
        enabled=bool(_deep_get(raw, ["control", "virtual_cursor", "enabled"], VirtualCursorConfig.enabled)),
        sensitivity=float(
            _deep_get(
                raw,
                ["control", "virtual_cursor", "sensitivity"],
                VirtualCursorConfig.sensitivity,
            )
        ),
        invert_y=bool(
            _deep_get(
                raw,
                ["control", "virtual_cursor", "invert_y"],
                VirtualCursorConfig.invert_y,
            )
        ),
        smoothing_alpha=float(
            _deep_get(
                raw,
                ["control", "virtual_cursor", "smoothing_alpha"],
                VirtualCursorConfig.smoothing_alpha,
            )
        ),
    )

    oscur = OSCursorConfig(
        enabled=bool(_deep_get(raw, ["control", "os_cursor", "enabled"], OSCursorConfig.enabled)),
        sensitivity=float(
            _deep_get(raw, ["control", "os_cursor", "sensitivity"], OSCursorConfig.sensitivity)
        ),
        invert_y=bool(_deep_get(raw, ["control", "os_cursor", "invert_y"], OSCursorConfig.invert_y)),
        accel_enabled=bool(
            _deep_get(raw, ["control", "os_cursor", "acceleration", "enabled"], OSCursorConfig.accel_enabled)
        ),
        accel_strength=float(
            _deep_get(
                raw,
                ["control", "os_cursor", "acceleration", "strength"],
                OSCursorConfig.accel_strength,
            )
        ),
        accel_ref_px=float(
            _deep_get(
                raw,
                ["control", "os_cursor", "acceleration", "ref_px"],
                OSCursorConfig.accel_ref_px,
            )
        ),
    )

    gest = GestureConfig(
        enabled=bool(_deep_get(raw, ["gestures", "enabled"], GestureConfig.enabled)),
        overlay=bool(_deep_get(raw, ["gestures", "overlay"], GestureConfig.overlay)),
        classifier_enabled=bool(
            _deep_get(raw, ["gestures", "classifier", "enabled"], GestureConfig.classifier_enabled)
        ),
        classifier_model_path=str(
            _deep_get(
                raw,
                ["gestures", "classifier", "model_path"],
                GestureConfig.classifier_model_path,
            )
        ),
        classifier_min_confidence=float(
            _deep_get(
                raw,
                ["gestures", "classifier", "min_confidence"],
                GestureConfig.classifier_min_confidence,
            )
        ),
        flip_handedness=bool(
            _deep_get(raw, ["gestures", "flip_handedness"], GestureConfig.flip_handedness)
        ),
        pinch_on_threshold=float(
            _deep_get(raw, ["gestures", "pinch", "on_threshold"], GestureConfig.pinch_on_threshold)
        ),
        pinch_off_threshold=float(
            _deep_get(raw, ["gestures", "pinch", "off_threshold"], GestureConfig.pinch_off_threshold)
        ),
        pinch_min_hold_s=float(
            _deep_get(raw, ["gestures", "pinch", "min_hold_s"], GestureConfig.pinch_min_hold_s)
        ),
        double_click_window_s=float(
            _deep_get(
                raw,
                ["gestures", "pinch", "double_click_window_s"],
                GestureConfig.double_click_window_s,
            )
        ),
    )

    ms = MotionSmoothingConfig(
        enabled=bool(_deep_get(raw, ["smoothing", "motion", "enabled"], MotionSmoothingConfig.enabled)),
        deadzone_px=float(
            _deep_get(raw, ["smoothing", "motion", "deadzone_px"], MotionSmoothingConfig.deadzone_px)
        ),
        max_step_px=float(
            _deep_get(raw, ["smoothing", "motion", "max_step_px"], MotionSmoothingConfig.max_step_px)
        ),
        ema_alpha=float(
            _deep_get(raw, ["smoothing", "motion", "ema_alpha"], MotionSmoothingConfig.ema_alpha)
        ),
    )

    clutch = ClutchConfig(
        enabled=bool(_deep_get(raw, ["interactions", "clutch", "enabled"], ClutchConfig.enabled)),
        gestures=_as_str_tuple(
            _deep_get(raw, ["interactions", "clutch", "gestures"], list(ClutchConfig.gestures)),
            ClutchConfig.gestures,
        ),
    )

    scroll = ScrollConfig(
        enabled=bool(_deep_get(raw, ["interactions", "scroll", "enabled"], ScrollConfig.enabled)),
        gestures=_as_str_tuple(
            _deep_get(raw, ["interactions", "scroll", "gestures"], list(ScrollConfig.gestures)),
            ScrollConfig.gestures,
        ),
        sensitivity=float(
            _deep_get(raw, ["interactions", "scroll", "sensitivity"], ScrollConfig.sensitivity)
        ),
        invert=bool(_deep_get(raw, ["interactions", "scroll", "invert"], ScrollConfig.invert)),
        allow_click_while_scrolling=bool(
            _deep_get(
                raw,
                ["interactions", "scroll", "allow_click_while_scrolling"],
                ScrollConfig.allow_click_while_scrolling,
            )
        ),
    )

    swipe = WorkspaceSwipeConfig(
        enabled=bool(
            _deep_get(raw, ["interactions", "workspace_swipe", "enabled"], WorkspaceSwipeConfig.enabled)
        ),
        gestures=_as_str_tuple(
            _deep_get(
                raw,
                ["interactions", "workspace_swipe", "gestures"],
                list(WorkspaceSwipeConfig.gestures),
            ),
            WorkspaceSwipeConfig.gestures,
        ),
        velocity_threshold_px_s=float(
            _deep_get(
                raw,
                ["interactions", "workspace_swipe", "velocity_threshold_px_s"],
                WorkspaceSwipeConfig.velocity_threshold_px_s,
            )
        ),
        cooldown_s=float(
            _deep_get(raw, ["interactions", "workspace_swipe", "cooldown_s"], WorkspaceSwipeConfig.cooldown_s)
        ),
        modifiers=_as_str_tuple(
            _deep_get(
                raw,
                ["interactions", "workspace_swipe", "modifiers"],
                list(WorkspaceSwipeConfig.modifiers),
            ),
            WorkspaceSwipeConfig.modifiers,
        ),
    )

    zoom = ZoomConfig(
        enabled=bool(_deep_get(raw, ["interactions", "zoom", "enabled"], ZoomConfig.enabled)),
        gestures=_as_str_tuple(
            _deep_get(raw, ["interactions", "zoom", "gestures"], list(ZoomConfig.gestures)),
            ZoomConfig.gestures,
        ),
        step_px=float(_deep_get(raw, ["interactions", "zoom", "step_px"], ZoomConfig.step_px)),
        cooldown_s=float(
            _deep_get(raw, ["interactions", "zoom", "cooldown_s"], ZoomConfig.cooldown_s)
        ),
        modifiers=_as_str_tuple(
            _deep_get(
                raw,
                ["interactions", "zoom", "modifiers"],
                list(_default_zoom_modifiers()),
            ),
            _default_zoom_modifiers(),
        ),
        zoom_in_key=str(_deep_get(raw, ["interactions", "zoom", "zoom_in_key"], ZoomConfig.zoom_in_key)),
        zoom_out_key=str(
            _deep_get(raw, ["interactions", "zoom", "zoom_out_key"], ZoomConfig.zoom_out_key)
        ),
    )

    dwell = DwellClickConfig(
        enabled=bool(_deep_get(raw, ["interactions", "dwell_click", "enabled"], DwellClickConfig.enabled)),
        dwell_s=float(_deep_get(raw, ["interactions", "dwell_click", "dwell_s"], DwellClickConfig.dwell_s)),
        speed_threshold_px_s=float(
            _deep_get(
                raw,
                ["interactions", "dwell_click", "speed_threshold_px_s"],
                DwellClickConfig.speed_threshold_px_s,
            )
        ),
        cooldown_s=float(
            _deep_get(raw, ["interactions", "dwell_click", "cooldown_s"], DwellClickConfig.cooldown_s)
        ),
    )

    media = MediaConfig(
        enabled=bool(_deep_get(raw, ["interactions", "media", "enabled"], MediaConfig.enabled)),
        cooldown_s=float(_deep_get(raw, ["interactions", "media", "cooldown_s"], MediaConfig.cooldown_s)),
        play_pause_gesture=str(
            _deep_get(raw, ["interactions", "media", "play_pause_gesture"], MediaConfig.play_pause_gesture)
        ),
        volume_up_gesture=str(
            _deep_get(raw, ["interactions", "media", "volume_up_gesture"], MediaConfig.volume_up_gesture)
        ),
        volume_down_gesture=str(
            _deep_get(raw, ["interactions", "media", "volume_down_gesture"], MediaConfig.volume_down_gesture)
        ),
        mute_gesture=str(
            _deep_get(raw, ["interactions", "media", "mute_gesture"], MediaConfig.mute_gesture)
        ),
    )

    interactions = InteractionsConfig(
        clutch=clutch,
        scroll=scroll,
        workspace_swipe=swipe,
        zoom=zoom,
        dwell_click=dwell,
        media=media,
    )

    hud = HUDConfig(
        enabled=bool(_deep_get(raw, ["feedback", "hud", "enabled"], HUDConfig.enabled)),
        size_px=int(_deep_get(raw, ["feedback", "hud", "size_px"], HUDConfig.size_px)),
        alpha=float(_deep_get(raw, ["feedback", "hud", "alpha"], HUDConfig.alpha)),
        offset_x=int(_deep_get(raw, ["feedback", "hud", "offset_x"], HUDConfig.offset_x)),
        offset_y=int(_deep_get(raw, ["feedback", "hud", "offset_y"], HUDConfig.offset_y)),
        show_dwell=bool(_deep_get(raw, ["feedback", "hud", "show_dwell"], HUDConfig.show_dwell)),
    )

    audio = AudioConfig(
        enabled=bool(_deep_get(raw, ["feedback", "audio", "enabled"], AudioConfig.enabled)),
        click_sound=str(_deep_get(raw, ["feedback", "audio", "click_sound"], AudioConfig.click_sound)),
        double_click_sound=str(
            _deep_get(raw, ["feedback", "audio", "double_click_sound"], AudioConfig.double_click_sound)
        ),
        swipe_sound=str(_deep_get(raw, ["feedback", "audio", "swipe_sound"], AudioConfig.swipe_sound)),
        zoom_sound=str(_deep_get(raw, ["feedback", "audio", "zoom_sound"], AudioConfig.zoom_sound)),
        media_sound=str(_deep_get(raw, ["feedback", "audio", "media_sound"], AudioConfig.media_sound)),
    )

    feedback = FeedbackConfig(hud=hud, audio=audio)

    return AppConfig(
        camera=cam,
        ui=ui,
        detection=det,
        descriptors=desc,
        tracking=trk,
        virtual_cursor=vcur,
        os_cursor=oscur,
        gestures=gest,
        motion_smoothing=ms,
        interactions=interactions,
        feedback=feedback,
    )


def load_config(path: str | Path) -> AppConfig:
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raw = {}
    return _parse_raw_config(raw)


def load_config_merged(paths: list[str | Path]) -> AppConfig:
    if not paths:
        raise ValueError("paths must contain at least one config file")

    raw_merged: dict[str, Any] = {}
    for path in paths:
        p = Path(path)
        raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raw = {}
        raw_merged = _deep_merge(raw_merged, raw)
    return _parse_raw_config(raw_merged)
