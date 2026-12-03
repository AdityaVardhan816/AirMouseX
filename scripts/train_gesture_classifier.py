"""Train a simple gesture classifier (for HaGRID or ImageFolder datasets).

Input layout (preferred):
  data_dir/
    train/
      <classA>/*.jpg
      <classB>/*.jpg
    val/
      <classA>/*.jpg
      <classB>/*.jpg

Alternative layout:
  data_dir/
    <classA>/*.jpg
    <classB>/*.jpg

In the alternative layout, this script will do a random train/val split.

Outputs:
- <out_dir>/best.pt (state_dict + metadata)

Install training deps:
  ./.venv/bin/python -m pip install -r requirements-train.txt

Run:
  ./.venv/bin/python scripts/train_gesture_classifier.py \
    --data-dir data/hagrid_imagefolder \
    --out-dir models/gesture_classifier \
    --model resnet18 \
    --epochs 5
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainConfig:
    data_dir: str
    out_dir: str
    model: str
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    img_size: int
    val_split: float
    seed: int
    num_workers: int


def _set_seed(torch_mod: Any, seed: int) -> None:
    random.seed(seed)
    torch_mod.manual_seed(seed)
    torch_mod.cuda.manual_seed_all(seed)


def _device(torch_mod: Any, prefer_mps: bool = True) -> Any:
    if torch_mod.cuda.is_available():
        return torch_mod.device("cuda")
    if prefer_mps and getattr(torch_mod.backends, "mps", None) is not None and torch_mod.backends.mps.is_available():
        return torch_mod.device("mps")
    return torch_mod.device("cpu")


def _build_model(*, nn_mod: Any, models_mod: Any, name: str, num_classes: int) -> Any:
    name = name.lower().strip()

    if name == "resnet18":
        m = models_mod.resnet18(weights=models_mod.ResNet18_Weights.DEFAULT)
        m.fc = nn_mod.Linear(m.fc.in_features, num_classes)
        return m

    if name in {"mobilenet_v3_small", "mobilenetv3small"}:
        m = models_mod.mobilenet_v3_small(weights=models_mod.MobileNet_V3_Small_Weights.DEFAULT)
        m.classifier[-1] = nn_mod.Linear(m.classifier[-1].in_features, num_classes)
        return m

    raise ValueError(f"Unsupported model: {name}. Try resnet18 or mobilenet_v3_small.")


def _find_split_dirs(data_dir: Path) -> tuple[Path | None, Path | None]:
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    if train_dir.is_dir() and val_dir.is_dir():
        return train_dir, val_dir

    valid_dir = data_dir / "valid"
    validation_dir = data_dir / "validation"
    if train_dir.is_dir() and valid_dir.is_dir():
        return train_dir, valid_dir
    if train_dir.is_dir() and validation_dir.is_dir():
        return train_dir, validation_dir

    return None, None


def _accuracy(torch_mod: Any, logits: Any, y: Any) -> float:
    preds = torch_mod.argmax(logits, dim=1)
    return float((preds == y).float().mean().item())


def evaluate(*, torch_mod: Any, nn_mod: Any, model: Any, loader: Any, device: Any) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    n = 0
    loss_fn = nn_mod.CrossEntropyLoss()

    with torch_mod.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            b = x.shape[0]
            total_loss += float(loss.item()) * b
            total_acc += _accuracy(torch_mod, logits, y) * b
            n += b

    if n == 0:
        return 0.0, 0.0
    return total_loss / n, total_acc / n


def main() -> int:
    try:
        torch_mod = importlib.import_module("torch")
        nn_mod = importlib.import_module("torch.nn")
        optim_mod = importlib.import_module("torch.optim")
        torch_utils_data = importlib.import_module("torch.utils.data")
        datasets_mod = importlib.import_module("torchvision.datasets")
        models_mod = importlib.import_module("torchvision.models")
        transforms_mod = importlib.import_module("torchvision.transforms")
    except ModuleNotFoundError:
        raise SystemExit(
            "Missing training dependencies. Install with:\n"
            "  ./.venv/bin/python -m pip install -r requirements-train.txt\n"
        )

    DataLoader = getattr(torch_utils_data, "DataLoader")
    Dataset = getattr(torch_utils_data, "Dataset")
    random_split = getattr(torch_utils_data, "random_split")

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", type=str, default="resnet18")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--no-mps", action="store_true", help="Disable Apple MPS even if available")

    args = ap.parse_args()

    cfg = TrainConfig(
        data_dir=str(args.data_dir),
        out_dir=str(args.out_dir),
        model=str(args.model),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        img_size=int(args.img_size),
        val_split=float(args.val_split),
        seed=int(args.seed),
        num_workers=int(args.num_workers),
    )

    _set_seed(torch_mod, cfg.seed)
    device = _device(torch_mod, prefer_mps=not bool(args.no_mps))
    print(f"Device: {device}")

    data_dir = Path(cfg.data_dir)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_tf = transforms_mod.Compose(
        [
            transforms_mod.RandomResizedCrop(cfg.img_size, scale=(0.7, 1.0)),
            transforms_mod.RandomHorizontalFlip(p=0.5),
            transforms_mod.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms_mod.ToTensor(),
            transforms_mod.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    eval_tf = transforms_mod.Compose(
        [
            transforms_mod.Resize(cfg.img_size + 32),
            transforms_mod.CenterCrop(cfg.img_size),
            transforms_mod.ToTensor(),
            transforms_mod.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    train_dir, val_dir = _find_split_dirs(data_dir)

    if train_dir is not None and val_dir is not None:
        train_ds = datasets_mod.ImageFolder(train_dir, transform=train_tf)
        val_ds = datasets_mod.ImageFolder(val_dir, transform=eval_tf)
    else:
        full_ds = datasets_mod.ImageFolder(data_dir, transform=train_tf)
        n_total = len(full_ds)
        n_val = max(1, int(n_total * cfg.val_split))
        n_train = max(1, n_total - n_val)
        train_ds, val_ds = random_split(
            full_ds,
            lengths=[n_train, n_val],
            generator=torch_mod.Generator().manual_seed(cfg.seed),
        )
        # Ensure eval uses deterministic transforms
        assert isinstance(val_ds, Dataset)
        val_ds.dataset.transform = eval_tf  # type: ignore[attr-defined]

    if hasattr(train_ds, "dataset") and hasattr(train_ds.dataset, "classes"):
        classes = list(train_ds.dataset.classes)  # type: ignore[attr-defined]
        class_to_idx = dict(train_ds.dataset.class_to_idx)  # type: ignore[attr-defined]
    else:
        # If random_split, underlying dataset is ImageFolder
        base = train_ds.dataset  # type: ignore[attr-defined]
        classes = list(base.classes)
        class_to_idx = dict(base.class_to_idx)

    num_classes = len(classes)
    if num_classes < 2:
        raise SystemExit(f"Need at least 2 classes. Found: {num_classes}")

    model = _build_model(nn_mod=nn_mod, models_mod=models_mod, name=cfg.model, num_classes=num_classes).to(device)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    opt = optim_mod.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn_mod.CrossEntropyLoss()

    use_amp = device.type in {"cuda"}
    scaler = torch_mod.cuda.amp.GradScaler(enabled=use_amp)

    best_val_acc = -1.0
    best_path = out_dir / "best.pt"

    # Save metadata early so we can reproduce.
    (out_dir / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (out_dir / "classes.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        n = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            if use_amp:
                with torch_mod.cuda.amp.autocast():
                    logits = model(x)
                    loss = loss_fn(logits, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                logits = model(x)
                loss = loss_fn(logits, y)
                loss.backward()
                opt.step()

            b = x.shape[0]
            running_loss += float(loss.item()) * b
            running_acc += _accuracy(torch_mod, logits, y) * b
            n += b

        train_loss = running_loss / max(1, n)
        train_acc = running_acc / max(1, n)
        val_loss, val_acc = evaluate(torch_mod=torch_mod, nn_mod=nn_mod, model=model, loader=val_loader, device=device)

        print(
            f"epoch {epoch:03d}/{cfg.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            payload: dict[str, Any] = {
                "state_dict": model.state_dict(),
                "classes": classes,
                "class_to_idx": class_to_idx,
                "model": cfg.model,
                "img_size": cfg.img_size,
            }
            torch_mod.save(payload, best_path)

    print(f"Best val_acc={best_val_acc:.4f}")
    print(f"Saved: {best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
