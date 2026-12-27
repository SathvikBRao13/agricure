"""Train Agri-Cure crop-condition classifier (transfer learning, CUDA-ready).

Dataset layout (ImageFolder):
  data/datasets/cls/
    train/
      arecanut__mahali/
      arecanut__healthy/
      ...
    val/
      arecanut__mahali/
      ...

Folder/class names may be:
  - seed condition IDs with '__' instead of ':' (recommended on Windows), e.g. arecanut__mahali
  - '<crop>__healthy'
  - or already ':'-style names (arecanut:mahali) if your FS allows

Saves:
  weights/agri_cls.pt          (checkpoint: arch, class_names, state_dict, meta)
  weights/class_names.json     (index-ordered class names = condition IDs)
  weights/val_report.json      (accuracy + confusion summary)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "datasets" / "cls"
DEFAULT_OUT = ROOT / "weights"


def normalize_class_name(name: str) -> str:
    """Normalize folder name to condition ID format used by seed_data (crop:condition)."""
    n = name.strip().replace("\\", "/").split("/")[-1]
    if "__" in n:
        crop, rest = n.split("__", 1)
        return f"{crop}:{rest}"
    # already colon form or plain
    return n


def build_model(arch: str, num_classes: int) -> nn.Module:
    arch = arch.lower().strip()
    if arch == "efficientnet_v2_s":
        weights = models.EfficientNet_V2_S_Weights.DEFAULT
        model = models.efficientnet_v2_s(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model
    if arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"Unsupported arch '{arch}'. Use efficientnet_v2_s or mobilenet_v3_large.")


def get_transforms(train: bool, img_size: int) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def make_loaders(data_dir: Path, img_size: int, batch_size: int, num_workers: int) -> Tuple[DataLoader, DataLoader, List[str]]:
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"Expected ImageFolder layout: {data_dir}/train/<class>/ and {data_dir}/val/<class>/"
        )
    train_ds = datasets.ImageFolder(str(train_dir), transform=get_transforms(True, img_size))
    val_ds = datasets.ImageFolder(str(val_dir), transform=get_transforms(False, img_size))

    # Ensure val uses same class_to_idx mapping as train (by class name)
    train_classes = [normalize_class_name(c) for c in train_ds.classes]
    val_classes = [normalize_class_name(c) for c in val_ds.classes]
    if set(train_classes) != set(val_classes):
        missing_in_val = sorted(set(train_classes) - set(val_classes))
        missing_in_train = sorted(set(val_classes) - set(train_classes))
        raise ValueError(
            "Train/val class mismatch. "
            f"Missing in val: {missing_in_val[:8]}{'...' if len(missing_in_val)>8 else ''}; "
            f"Missing in train: {missing_in_train[:8]}{'...' if len(missing_in_train)>8 else ''}"
        )

    # Remap val targets to train class indices by normalized class name
    train_name_to_idx = {normalize_class_name(name): idx for name, idx in train_ds.class_to_idx.items()}
    val_name_by_old_idx = {idx: normalize_class_name(name) for name, idx in val_ds.class_to_idx.items()}
    val_ds.samples = [(p, train_name_to_idx[val_name_by_old_idx[y]]) for p, y in val_ds.samples]
    val_ds.targets = [y for _, y in val_ds.samples]
    val_ds.class_to_idx = dict(train_name_to_idx)
    val_ds.classes = list(train_ds.classes)

    # Persist normalized class names in train index order
    idx_to_name = {idx: normalize_class_name(name) for name, idx in train_ds.class_to_idx.items()}
    class_names = [idx_to_name[i] for i in range(len(idx_to_name))]

    use_cuda = torch.cuda.is_available()
    loader_kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=use_cuda)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **loader_kwargs)
    return train_loader, val_loader, class_names


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, criterion: nn.Module) -> Tuple[float, float, List[int], List[int]]:
    model.eval()
    total = 0
    correct = 0
    running_loss = 0.0
    y_true: List[int] = []
    y_pred: List[int] = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        running_loss += float(loss.item()) * x.size(0)
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.size(0))
        y_true.extend(y.detach().cpu().tolist())
        y_pred.extend(pred.detach().cpu().tolist())
    acc = correct / total if total else 0.0
    avg_loss = running_loss / total if total else 0.0
    return acc, avg_loss, y_true, y_pred


def confusion_matrix(num_classes: int, y_true: List[int], y_pred: List[int]) -> List[List[int]]:
    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t][p] += 1
    return cm


def train(args: argparse.Namespace) -> Dict[str, object]:
    data_dir = Path(args.data).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[agri-train] device={device} arch={args.arch} data={data_dir}")
    if device.type == "cuda":
        print(f"[agri-train] gpu={torch.cuda.get_device_name(0)} vram_allocated=0MB (start)")

    train_loader, val_loader, class_names = make_loaders(data_dir, args.img_size, args.batch_size, args.num_workers)
    num_classes = len(class_names)
    print(f"[agri-train] classes={num_classes} train_batches={len(train_loader)} val_batches={len(val_loader)}")

    model = build_model(args.arch, num_classes).to(device)

    # Freeze backbone for first few epochs if requested
    if args.freeze_epochs > 0:
        for name, param in model.named_parameters():
            param.requires_grad = False
        # unfreeze classifier head
        head = model.classifier if hasattr(model, "classifier") else None
        if head is None:
            raise RuntimeError("Unexpected model structure: no classifier head")
        for p in head.parameters():
            p.requires_grad = True
        print(f"[agri-train] froze backbone for first {args.freeze_epochs} epoch(s)")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_acc = -1.0
    best_epoch = -1
    best_state = None
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        # unfreeze after freeze_epochs
        if args.freeze_epochs > 0 and epoch == args.freeze_epochs + 1:
            for p in model.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.3, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - epoch + 1))
            print("[agri-train] unfroze backbone (fine-tune)")

        running = 0.0
        seen = 0
        correct = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += float(loss.item()) * x.size(0)
            seen += int(y.size(0))
            correct += int((logits.argmax(1) == y).sum().item())

        train_loss = running / max(1, seen)
        train_acc = correct / max(1, seen)
        val_acc, val_loss, y_true, y_pred = evaluate(model, val_loader, device, criterion)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
        }
        history.append(row)
        print(f"[agri-train] epoch {epoch}/{args.epochs} train_acc={train_acc:.4f} val_acc={val_acc:.4f} val_loss={val_loss:.4f}")

        if val_acc >= best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            ckpt = {
                "arch": args.arch,
                "class_names": class_names,
                "state_dict": best_state,
                "img_size": args.img_size,
                "val_acc": best_acc,
                "epoch": best_epoch,
                "meta": {
                    "framework": "torchvision-transfer-learning",
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "normalize": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
                },
            }
            torch.save(ckpt, out_dir / "agri_cls.pt")
            (out_dir / "class_names.json").write_text(json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8")
            # confusion summary
            cm = confusion_matrix(num_classes, y_true, y_pred)
            report = {
                "best_epoch": best_epoch,
                "best_val_acc": round(best_acc, 6),
                "num_classes": num_classes,
                "class_names": class_names,
                "confusion_matrix": cm,
                "history": history,
                "arch": args.arch,
                "img_size": args.img_size,
            }
            (out_dir / "val_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[agri-train] saved best checkpoint val_acc={best_acc:.4f} -> {out_dir / 'agri_cls.pt'}")

    elapsed = round(time.time() - t0, 2)
    print(f"[agri-train] done best_val_acc={best_acc:.4f} best_epoch={best_epoch} elapsed_s={elapsed}")
    return {"best_val_acc": best_acc, "best_epoch": best_epoch, "elapsed_s": elapsed, "classes": class_names}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Agri-Cure classifier (transfer learning).")
    p.add_argument("--data", default=str(DEFAULT_DATA), help="Dataset root with train/ and val/ ImageFolder dirs")
    p.add_argument("--out", default=str(DEFAULT_OUT), help="Output weights dir")
    p.add_argument("--arch", default="mobilenet_v3_large", choices=["efficientnet_v2_s", "mobilenet_v3_large"])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--freeze-epochs", type=int, default=2, help="Freeze backbone for N epochs then fine-tune")
    p.add_argument("--cpu", action="store_true", help="Force CPU")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
