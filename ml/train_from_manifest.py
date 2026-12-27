"""Zero-copy GPU trainer reading directly from kagglehub cache paths.

Trains a MobileNetV3-Large (or EfficientNetV2-S) classifier on Black Pepper,
Banana, and Coconut disease images (15 real classes, ~10,562 images) WITHOUT
duplicating the dataset on disk. Saves weights/agri_cls.pt matching ml/predict_dl.py.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
PATHS_JSON = ROOT / "data" / "raw" / "disease_paths.json"
OUT_DIR = ROOT / "weights"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Map exact Kaggle folder names -> canonical crop:condition IDs
LABEL_MAP = {
    "black_pepper": {
        "Footrot": "black_pepper:quick_wilt",
        "Pollu_Disease": "black_pepper:pollu_disease",
        "Slow-Decline": "black_pepper:slow_decline",
    },
    "banana": {
        "Banana Black Sigatoka Disease": "banana:sigatoka",
        "Augmented Banana Black Sigatoka Disease": "banana:sigatoka",
        "Banana Yellow Sigatoka Disease": "banana:yellow_sigatoka",
        "Augmented Banana Yellow Sigatoka Disease": "banana:yellow_sigatoka",
        "Banana Bract Mosaic Virus Disease": "banana:bract_mosaic",
        "Augmented Banana Bract Mosaic Virus Disease": "banana:bract_mosaic",
        "Banana Healthy Leaf": "banana:healthy",
        "Augmented Banana Healthy Leaf": "banana:healthy",
        "Banana Insect Pest Disease": "banana:insect_pest",
        "Augmented Banana Insect Pest Disease": "banana:insect_pest",
        "Banana Moko Disease": "banana:moko_wilt",
        "Augmented Banana Moko Disease": "banana:moko_wilt",
        "Banana Panama Disease": "banana:panama_wilt",
        "Augmented Banana Panama Disease": "banana:panama_wilt",
    },
    "coconut": {
        "Bud Root Dropping": "coconut:bud_root_dropping",
        "Bud Rot": "coconut:bud_rot",
        "Gray Leaf Spot": "coconut:leaf_blight",
        "Leaf Rot": "coconut:leaf_rot",
        "Stem Bleeding": "coconut:stem_bleeding",
    },
}


class ManifestDataset(Dataset):
    def __init__(self, items: List[Tuple[str, int]], transform) -> None:
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            return self.transform(img), label


def collect_items(max_per_class: int, val_ratio: float, seed: int):
    paths = json.loads(PATHS_JSON.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    by_class: dict[str, List[str]] = {}
    val_only_by_class: dict[str, List[str]] = {}

    for crop, mapping in LABEL_MAP.items():
        root = Path(paths[crop])
        for f in root.rglob("*"):
            if not (f.is_file() and f.suffix.lower() in IMG_EXTS):
                continue
            folder = f.parent.name
            cid = mapping.get(folder)
            if not cid:
                continue
            # Keep original non-augmented banana photos separate when available
            if crop == "banana" and not folder.startswith("Augmented "):
                val_only_by_class.setdefault(cid, []).append(str(f))
            else:
                by_class.setdefault(cid, []).append(str(f))

    class_names = sorted(set(by_class) | set(val_only_by_class))
    cls_to_idx = {c: i for i, c in enumerate(class_names)}

    train_items: List[Tuple[str, int]] = []
    val_items: List[Tuple[str, int]] = []

    for c in class_names:
        idx = cls_to_idx[c]
        pool = list(by_class.get(c, []))
        orig = list(val_only_by_class.get(c, []))
        rng.shuffle(pool)
        rng.shuffle(orig)

        if orig:
            # Split originals so both train/val stay realistic and leak-free from augmented copies
            n_val = max(1, int(len(orig) * 0.35))
            val_items.extend((p, idx) for p in orig[:n_val])
            train_pool = orig[n_val:] + pool
        else:
            if max_per_class > 0 and len(pool) > max_per_class:
                pool = pool[:max_per_class]
            n_val = max(1, int(len(pool) * val_ratio))
            val_items.extend((p, idx) for p in pool[:n_val])
            train_pool = pool[n_val:]

        if max_per_class > 0 and len(train_pool) > max_per_class:
            train_pool = train_pool[:max_per_class]
        train_items.extend((p, idx) for p in train_pool)

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return class_names, train_items, val_items


def build_model(arch: str, num_classes: int):
    if arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)
        return model
    if arch == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported arch: {arch}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenet_v3_large", choices=["mobilenet_v3_large", "efficientnet_v2_s"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--max-per-class", type=int, default=450)
    ap.add_argument("--val-ratio", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DEVICE: {device} | ARCH: {args.arch}", flush=True)

    class_names, train_items, val_items = collect_items(args.max_per_class, args.val_ratio, args.seed)
    print(f"CLASSES ({len(class_names)}): {class_names}", flush=True)
    print(f"TRAIN: {len(train_items)} | VAL: {len(val_items)}", flush=True)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(int(args.img_size * 1.15)),
        transforms.CenterCrop(args.img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_dl = DataLoader(ManifestDataset(train_items, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_dl = DataLoader(ManifestDataset(val_items, val_tf), batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = build_model(args.arch, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_acc = 0.0
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_ok = 0
        tr_n = 0
        for x, y in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += loss.item() * y.size(0)
            tr_ok += (logits.argmax(1) == y).sum().item()
            tr_n += y.size(0)
        scheduler.step()

        model.eval()
        va_ok = 0
        va_n = 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(x)
                va_ok += (logits.argmax(1) == y).sum().item()
                va_n += y.size(0)

        tr_acc = tr_ok / max(tr_n, 1)
        va_acc = va_ok / max(va_n, 1)
        elapsed = time.time() - t0
        rec = {"epoch": epoch, "train_loss": round(tr_loss / max(tr_n, 1), 4), "train_acc": round(tr_acc, 4), "val_acc": round(va_acc, 4), "elapsed_s": round(elapsed, 1)}
        history.append(rec)
        print(f"EPOCH {epoch}/{args.epochs} | loss={rec['train_loss']:.4f} | tr_acc={tr_acc:.4f} | val_acc={va_acc:.4f} | {elapsed:.1f}s", flush=True)

        if va_acc >= best_acc:
            best_acc = va_acc
            ckpt = {
                "arch": args.arch,
                "class_names": class_names,
                "img_size": args.img_size,
                "val_acc": round(best_acc, 4),
                "state_dict": model.state_dict(),
            }
            torch.save(ckpt, OUT_DIR / "agri_cls.pt")

    (OUT_DIR / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    report = {
        "arch": args.arch,
        "num_classes": len(class_names),
        "class_names": class_names,
        "train_count": len(train_items),
        "val_count": len(val_items),
        "best_val_acc": round(best_acc, 4),
        "epochs": history,
        "note": "Trained on Black Pepper, Banana, and Coconut (Arecanut skipped until 0-8 numeric labels are verified).",
    }
    (OUT_DIR / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE! best_val_acc={best_acc:.4f} -> {OUT_DIR / 'agri_cls.pt'}", flush=True)


if __name__ == "__main__":
    main()
