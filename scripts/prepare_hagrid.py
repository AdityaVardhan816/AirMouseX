"""Prepare HaGRID into an ImageFolder-style classification dataset.

Why this exists:
- HaGRID releases often include images + annotations (commonly COCO-like JSON).
- TorchVision's ImageFolder expects: <root>/<split>/<class_name>/*.jpg

This script supports:
1) Passthrough if you already have ImageFolder layout.
2) COCO-style JSON -> cropped hand images per gesture class.

Example:
  ./.venv/bin/python scripts/prepare_hagrid.py \
    --hagrid-root /path/to/HaGRID \
    --annotations /path/to/annotations.json \
    --images-root /path/to/images \
    --out data/hagrid_imagefolder \
    --split train

Then train with:
  ./.venv/bin/python scripts/train_gesture_classifier.py \
    --data-dir data/hagrid_imagefolder
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image


@dataclass(frozen=True)
class CocoIndex:
    image_id_to_filename: dict[int, str]
    category_id_to_name: dict[int, str]


def _find_default_coco_json(hagrid_root: Path) -> Path | None:
    candidates: list[Path] = []
    for pat in ("*.json", "**/*.json"):
        candidates.extend(hagrid_root.glob(pat))
    # Prefer names that look like annotations
    preferred = [p for p in candidates if "annot" in p.name.lower() or "coco" in p.name.lower()]
    for p in preferred:
        if p.is_file():
            return p
    for p in candidates:
        if p.is_file():
            return p
    return None


def _looks_like_imagefolder(root: Path) -> bool:
    if not root.exists() or not root.is_dir():
        return False

    # Accept either <root>/<class> or <root>/<split>/<class>
    direct_classes = [p for p in root.iterdir() if p.is_dir()]
    if any((p / "_SUCCESS").exists() for p in direct_classes):
        return True

    def has_images_under(dir_path: Path) -> bool:
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            if any(dir_path.rglob(ext)):
                return True
        return False

    # direct class folders
    if direct_classes and any(has_images_under(p) for p in direct_classes):
        return True

    # split folders
    split_dirs = [p for p in direct_classes if p.name.lower() in {"train", "val", "valid", "validation", "test"}]
    for split in split_dirs:
        class_dirs = [p for p in split.iterdir() if p.is_dir()]
        if class_dirs and any(has_images_under(p) for p in class_dirs):
            return True

    return False


def _load_coco(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _build_coco_index(coco: dict[str, Any]) -> CocoIndex:
    images = coco.get("images")
    annotations = coco.get("annotations")
    categories = coco.get("categories")
    if not isinstance(images, list) or not isinstance(annotations, list) or not isinstance(categories, list):
        raise ValueError("COCO JSON must contain lists: images, annotations, categories")

    image_id_to_filename: dict[int, str] = {}
    for im in images:
        if not isinstance(im, dict):
            continue
        if "id" in im and "file_name" in im:
            try:
                image_id_to_filename[int(im["id"])] = str(im["file_name"])
            except Exception:
                continue

    category_id_to_name: dict[int, str] = {}
    for cat in categories:
        if not isinstance(cat, dict):
            continue
        if "id" in cat and "name" in cat:
            try:
                category_id_to_name[int(cat["id"])] = str(cat["name"])
            except Exception:
                continue

    if not image_id_to_filename:
        raise ValueError("Could not index any images from COCO JSON")
    if not category_id_to_name:
        raise ValueError("Could not index any categories from COCO JSON")

    return CocoIndex(image_id_to_filename=image_id_to_filename, category_id_to_name=category_id_to_name)


def _clamp_bbox_xyxy(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[int, int, int, int] | None:
    x1i = int(math.floor(x1))
    y1i = int(math.floor(y1))
    x2i = int(math.ceil(x2))
    y2i = int(math.ceil(y2))

    x1i = max(0, min(x1i, w - 1))
    y1i = max(0, min(y1i, h - 1))
    x2i = max(1, min(x2i, w))
    y2i = max(1, min(y2i, h))

    if x2i <= x1i or y2i <= y1i:
        return None
    return x1i, y1i, x2i, y2i


def _safe_class_name(name: str) -> str:
    # Keep filesystem-friendly names
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in name.strip())


def prepare_from_coco(
    *,
    coco_path: Path,
    images_root: Path,
    out_root: Path,
    split: str,
    pad_px: int,
    max_per_class: int | None,
    seed: int,
) -> None:
    coco = _load_coco(coco_path)
    index = _build_coco_index(coco)
    anns = coco.get("annotations")
    assert isinstance(anns, list)

    rng = random.Random(seed)

    # Shuffle so max_per_class produces a random subset.
    rng.shuffle(anns)

    out_split = out_root / split
    out_split.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    written = 0

    for ann in anns:
        if not isinstance(ann, dict):
            continue
        if "image_id" not in ann or "category_id" not in ann or "bbox" not in ann:
            continue

        try:
            image_id = int(ann["image_id"])
            category_id = int(ann["category_id"])
        except Exception:
            continue

        bbox = ann.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4):
            continue

        try:
            x, y, bw, bh = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        except Exception:
            continue

        filename = index.image_id_to_filename.get(image_id)
        cat_name = index.category_id_to_name.get(category_id)
        if filename is None or cat_name is None:
            continue

        class_name = _safe_class_name(cat_name)
        if max_per_class is not None and counts.get(class_name, 0) >= max_per_class:
            continue

        src_img_path = images_root / filename
        if not src_img_path.exists():
            # Some COCO files store relative paths.
            alt = images_root / Path(filename).name
            if alt.exists():
                src_img_path = alt
            else:
                continue

        try:
            with Image.open(src_img_path) as im:
                im = im.convert("RGB")
                w, h = im.size
                x1 = x - pad_px
                y1 = y - pad_px
                x2 = x + bw + pad_px
                y2 = y + bh + pad_px
                clamped = _clamp_bbox_xyxy(x1, y1, x2, y2, w=w, h=h)
                if clamped is None:
                    continue
                x1i, y1i, x2i, y2i = clamped
                crop = im.crop((x1i, y1i, x2i, y2i))

                out_dir = out_split / class_name
                out_dir.mkdir(parents=True, exist_ok=True)

                ann_id = ann.get("id")
                suffix = str(ann_id) if ann_id is not None else str(written)
                out_name = f"{image_id}_{suffix}.jpg"
                crop.save(out_dir / out_name, quality=95)

                counts[class_name] = counts.get(class_name, 0) + 1
                written += 1
        except Exception:
            continue

    (out_root / "_SUCCESS").write_text(
        f"prepared_from_coco={coco_path}\nimages_root={images_root}\nsplit={split}\nwritten={written}\n",
        encoding="utf-8",
    )


def passthrough_imagefolder(*, src: Path, out: Path, copy: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)

    if copy:
        if out.exists() and any(out.iterdir()):
            raise RuntimeError(f"Output directory not empty: {out}")
        shutil.copytree(src, out, dirs_exist_ok=True)
    else:
        # Symlink for speed; falls back to copy if symlink fails.
        try:
            if out.exists() and any(out.iterdir()):
                raise RuntimeError(f"Output directory not empty: {out}")
            os.symlink(src, out, target_is_directory=True)
        except Exception:
            shutil.copytree(src, out, dirs_exist_ok=True)

    (out / "_SUCCESS").write_text(f"passthrough_from={src}\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hagrid-root", type=Path, required=True, help="Root directory of HaGRID download")
    ap.add_argument("--out", type=Path, required=True, help="Output directory (ImageFolder-style)")

    ap.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="COCO-style annotations JSON. If omitted, tries to auto-detect under --hagrid-root.",
    )
    ap.add_argument(
        "--images-root",
        type=Path,
        default=None,
        help="Images directory. If omitted, uses --hagrid-root.",
    )
    ap.add_argument("--split", type=str, default="train", help="Split name to write under out/<split>/...")
    ap.add_argument("--pad-px", type=int, default=20, help="Padding around bbox before cropping")
    ap.add_argument("--max-per-class", type=int, default=None, help="Optional cap per class (for quick experiments)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--copy", action="store_true", help="Copy files instead of symlinking (passthrough mode)")

    args = ap.parse_args()

    hagrid_root: Path = args.hagrid_root
    out: Path = args.out

    if _looks_like_imagefolder(hagrid_root):
        passthrough_imagefolder(src=hagrid_root, out=out, copy=bool(args.copy))
        print(f"Detected ImageFolder layout; prepared dataset at: {out}")
        return 0

    coco_path = args.annotations or _find_default_coco_json(hagrid_root)
    if coco_path is None:
        raise SystemExit(
            "Could not find a COCO-style annotations JSON. Provide --annotations explicitly, or organize HaGRID as ImageFolder."
        )

    images_root = args.images_root or hagrid_root

    prepare_from_coco(
        coco_path=coco_path,
        images_root=images_root,
        out_root=out,
        split=str(args.split),
        pad_px=int(args.pad_px),
        max_per_class=args.max_per_class,
        seed=int(args.seed),
    )

    print(f"Prepared dataset at: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
