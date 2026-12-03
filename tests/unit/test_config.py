from __future__ import annotations

from pathlib import Path

from airmouse_x.config import load_config


def test_load_config(tmp_path: Path) -> None:
    p = tmp_path / "cfg.yaml"
    p.write_text(
        """
camera:
  index: 1
  width: 640
  height: 480
  target_fps: 30
  buffer_size: 1
  flip_horizontal: false
ui:
  window_name: "Test"
  show_fps: true
""".lstrip(),
        encoding="utf-8",
    )

    cfg = load_config(p)
    assert cfg.camera.index == 1
    assert cfg.camera.width == 640
    assert cfg.ui.window_name == "Test"
