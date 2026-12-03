# AirMouse‑X — Interactions Build Plan (v1)

This plan implements the interaction ideas discussed:

- Two‑finger scrolling
- Swipe to switch workspaces
- Media controls
- Two‑hand zoom
- Audio cues
- On‑screen HUD following the OS cursor
- Dynamic mouse acceleration
- Dwell clicking
- Clutch/pause gesture

Scope note: implementation targets **OS mouse/keyboard control** (not just the in‑frame virtual crosshair), using the existing `pynput` dependency. On macOS, the app will require Accessibility permissions for controlling input.

---

## 1) Inputs we already have

Per frame (main loop):

- Motion estimate: `(dx, dy)` from optical flow (pixels/frame) + timestamp `t`
- Pinch engine state + events: `pinched`, `click`, `double_click`
- Gesture classifier label + confidence per detected hand (when enabled)
- Multi‑hand list from detector (`max_num_hands >= 2`)

---

## 2) Interaction state machine

We introduce a single “active mode” decision per frame. **Priority order**:

1. **Paused** (`dash.paused`)
   - No motion / no actions.

2. **Clutch / Pause gesture**
   - If primary hand gesture is in `clutch.gestures` (default: `["mute"]`):
     - Freeze cursor movement.
     - Disable dwell/scroll/swipe/zoom/media.

3. **Two‑hand zoom**
   - If 2 hands present and both hands’ gestures are in `zoom.gestures` (default: `["palm"]`):
     - Freeze cursor movement.
     - Track inter‑hand distance baseline.
     - When distance changes by `zoom.step_px`, send a zoom key combo.

4. **Scroll mode**
   - If primary hand gesture in `scroll.gestures` (default: `["two"]`):
     - Freeze cursor movement.
     - Convert vertical hand motion into OS scroll events.

5. **Normal pointer mode**
   - Apply acceleration curve to `(dx, dy)` and move the OS cursor relatively.

Independent actions (gated by mode):

- **Pinch click/double‑click**: handled in normal pointer mode (and optionally in scroll mode, configurable).
- **Dwell click**: only in normal pointer mode, only when not pinched.
- **Workspace swipe**: only when gesture is in `workspace_swipe.gestures` (default: `["palm"]`) and not in zoom mode.
- **Media controls**: only when gesture transitions into the mapped gesture label (with cooldown).

---

## 3) Mappings and default gestures

These are defaults; everything is configurable in YAML:

- **Clutch (pause movement)**: `mute`
- **Scroll mode**: `two` (or any label the classifier supports)
- **Workspace swipe**: `palm` + high horizontal velocity
- **Play/Pause**: `fist`
- **Volume Up**: `like`
- **Volume Down**: `dislike`
- **Mute toggle**: `ok`
- **Zoom (two‑hand)**: both hands = `palm`

---

## 4) OS input implementation

Use `pynput`:

- Mouse: move relative, scroll, click
- Keyboard: press key combos (workspace switch, zoom)
- Media keys: try `pynput` media keys first; if unavailable (platform limitations), use macOS fallbacks.

macOS fallbacks:

- **Audio feedback**: `afplay /System/Library/Sounds/*.aiff`
- **Volume**: AppleScript `osascript` to set output volume up/down
- **Play/pause**: best‑effort media key via `pynput`; if not supported, optional AppleScript for Music (can be enabled later)

---

## 5) Dynamic acceleration

- Compute speed $s = \sqrt{dx^2 + dy^2}$.
- Gain curve (configurable):
  - $g = base\_sens \cdot (1 + strength \cdot \frac{s}{s + ref})$
- Apply to `(dx, dy)` before calling OS cursor move.

---

## 6) Dwell click

- Track cursor stillness via speed threshold (pixels/sec).
- If speed stays below threshold for `dwell.dwell_s`, emit a single click.
- Enforce `dwell.cooldown_s` after each dwell click.

---

## 7) HUD overlay (on OS screen)

Minimal HUD using standard‑library `tkinter`:

- Borderless always‑on‑top small window.
- Draw a circle that follows OS cursor position.
- Color indicates mode:
  - Normal: white
  - Scroll: blue
  - Zoom: purple
  - Clutch: yellow
  - Click flash: green
  - Double‑click flash: cyan
- Optional dwell progress ring/bar.

Implementation detail: call `root.update()` from the OpenCV loop (single thread) to avoid tkinter threading pitfalls on macOS.

---

## 8) Audio cues

When enabled, play short system sounds for:

- click
- double_click
- workspace swipe
- zoom step
- media events

Use non‑blocking subprocess invocation.

---

## 9) Configuration additions

Add new YAML sections:

- `control.os_cursor`: enable + sensitivity + invert_y + acceleration
- `interactions`: clutch, scroll, workspace_swipe, zoom, dwell, media
- `feedback`: hud, audio

Default config keeps everything disabled; `configs/demo.yaml` enables the interactive features.

---

## 10) Tests

- Config parsing test coverage for new sections.
- Pure logic tests for:
  - acceleration curve math
  - swipe trigger cooldown
  - dwell timer logic

No GUI tests.
