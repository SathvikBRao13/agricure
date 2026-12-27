"""Zero-copy, leak-free v3 GPU trainer covering ALL 4 Phase 1 crops (32 classes).

Includes:
  - Arecanut (9 verified classes: bud_borer, healthy_foot, healthy_leaf,
    healthy_nut, healthy_trunk, mahali, stem_cracking, stem_bleeding, yellow_leaf_disease)
  - Coconut (9 classes incl. healthy_leaf, stem_bleeding, bud_rot, wclwd, caterpillar)
  - Black Pepper (6 classes incl. healthy, quick_wilt, pollu, slow_decline, blight, ymv)
  - Banana (7 classes incl. healthy, sigatoka, panama, moko, bract_mosaic, insect_pest)
  - Out-of-scope Kerala tree leaves (other:non_target_tree)

Saves weights/agri_cls_v3.pt (compatible with ml/predict_dl.py) + eval_report_v3.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
PATHS_JSON = ROOT / "data" / "raw" / "disease_paths.json"
KERALA_DIR = ROOT / "data" / "raw" / "kerala_tree_leaves"
OUT_DIR = ROOT / "weights"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Visually verified mapping for sumanthsadiga/arecanut-plant-disease-dataset
ARECANUT_MAP = {
    "0": "arecanut:bud_borer",
    "1": "arecanut:healthy_foot",
    "2": "arecanut:healthy_leaf",
    "3": "arecanut:healthy_nut",
    "4": "arecanut:healthy_trunk",
    "5": "arecanut:mahali",
    "6": "arecanut:stem_cracking",
    "7": "arecanut:stem_bleeding",
    "8": "arecanut:yellow_leaf_disease",
}

FOLDER_MAPS: Dict[str, Dict[str, str]] = {
    "arecanut": ARECANUT_MAP,
    "black_pepper": {
        "Footrot": "black_pepper:quick_wilt",
        "Pollu_Disease": "black_pepper:pollu_disease",
        "Slow-Decline": "black_pepper:slow_decline",
    },
    "black_pepper_extra": {
        "black_pepper_healthy": "black_pepper:healthy",
        "black_pepper_leaf_blight": "black_pepper:leaf_blight",
        "black_pepper_yellow_mottle_virus": "black_pepper:yellow_mottle_virus",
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
    "coconut_healthy_extra": {
        "CCI_Caterpillars": "coconut:caterpillar_pest",
        "Healthy Leaves": "coconut:healthy_leaf",
        "WCLWD_Flaccidity": "coconut:wclwd_flaccidity",
        "WCLWD_Yellowing": "coconut:wclwd_yellowing",
    },
}


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


def collect_splits(max_per_class: int, seed: int):
    paths = json.loads(PATHS_JSON.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    seen_hash = set()
    dups = 0

    train_pool: Dict[str, List[str]] = {}
    orig_pool: Dict[str, List[str]] = {}

    for key, fmap in FOLDER_MAPS.items():
        if key not in paths:
            continue
        root = Path(paths[key])
        if not root.exists():
            continue
        for f in root.rglob("*"):
            if not (f.is_file() and f.suffix.lower() in IMG_EXTS):
                continue
            cid = fmap.get(f.parent.name)
            if not cid:
                continue
            h = md5_file(f)
            if h in seen_hash:
                dups += 1
                continue
            seen_hash.add(h)
            if key == "banana" and not f.parent.name.startswith("Augmented "):
                orig_pool.setdefault(cid, []).append(str(f))
            else:
                train_pool.setdefault(cid, []).append(str(f))

    # Optional Kerala healthy non-target tree leaves
    if KERALA_DIR.exists():
        for f in KERALA_DIR.rglob("*"):
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                h = md5_file(f)
                if h in seen_hash:
                    dups += 1
                    continue
                seen_hash.add(h)
                train_pool.setdefault("other:non_target_tree", []).append(str(f))

    class_names = sorted(set(train_pool) | set(orig_pool))
    cls_to_idx = {c: i for i, c in enumerate(class_names)}

    train_items: List[Tuple[str, int]] = []
    val_items: List[Tuple[str, int]] = []
    test_items: List[Tuple[str, int]] = []

    for cid in class_names:
        idx = cls_to_idx[cid]
        pool = list(train_pool.get(cid, []))
        orig = list(orig_pool.get(cid, []))
        rng.shuffle(pool)
        rng.shuffle(orig)

        if orig:
            n_val = max(1, len(orig) // 2)
            val_items.extend((p, idx) for p in orig[:n_val])
            test_items.extend((p, idx) for p in orig[n_val:])
            tr = pool[:max_per_class] if max_per_class > 0 else pool
            train_items.extend((p, idx) for p in tr)
        else:
            if max_per_class > 0 and len(pool) > max_per_class + 80:
                pool = pool[: max_per_class + 80]
            n = len(pool)
            n_val = max(1, int(n * 0.15))
            n_test = max(1, int(n * 0.15)) if n >= 10 else 0
            val_items.extend((p, idx) for p in pool[:n_val])
            test_items.extend((p, idx) for p in pool[n_val : n_val + n_test])
            tr = pool[n_val + n_test :]
            train_items.extend((p, idx) for p in tr)

    rng.shuffle(train_items)
    rng.shuffle(val_items)
    rng.shuffle(test_items)
    return class_names, train_items, val_items, test_items, dups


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
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--freeze-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--max-per-class", type=int, default=350)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names, train_items, val_items, test_items, dups = collect_splits(args.max_per_class, args.seed)
    print(f"DEVICE: {device} | ARCH: {args.arch} | DUPS_REMOVED: {dups}", flush=True)
    print(f"CLASSES ({len(class_names)}): {class_names}", flush=True)
    print(f"SPLIT: train={len(train_items)} | val={len(val_items)} | test={len(test_items)}", flush=True)

    counts = Counter(y for _, y in train_items)
    total = sum(counts.values())
    weights = torch.tensor(
        [min(5.0, max(0.35, total / (len(class_names) * max(1, counts.get(i, 1))))) for i in range(len(class_names))],
        dtype=torch.float32,
        device=device,
    )

    if args.dry_run:
        return

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.55, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.15),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.25, hue=0.04),
        transforms.RandomGrayscale(p=0.04),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(args.img_size * 1.15)),
        transforms.CenterCrop(args.img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_dl = DataLoader(ManifestDataset(train_items, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_dl = DataLoader(ManifestDataset(val_items, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_dl = DataLoader(ManifestDataset(test_items, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = build_model(args.arch, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    def set_backbone_trainable(flag: bool):
        for name, p in model.named_parameters():
            if "classifier" not in name:
                p.requires_grad = flag

    def evaluate(dl):
        model.eval()
        ys, ps = [], []
        loss_sum, n = 0.0, 0
        with torch.no_grad():
            for x, y in dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = model(x)
                    loss = criterion(logits, y)
                loss_sum += loss.item() * y.size(0)
                n += y.size(0)
                ys.extend(y.cpu().tolist())
                ps.extend(logits.argmax(1).cpu().tolist())
        acc = sum(int(a == b) for a, b in zip(ys, ps)) / max(1, n)
        f1 = float(f1_score(ys, ps, average="macro", zero_division=0)) if ys else 0.0
        return acc, f1, loss_sum / max(1, n)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    best_val_acc = 0.0
    best_tr_acc = 0.0
    history = []
    t0 = time.time()

    set_backbone_trainable(False)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr * 3.0, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    for epoch in range(1, args.epochs + 1):
        if epoch == args.freeze_epochs + 1:
            set_backbone_trainable(True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - args.freeze_epochs))
            print(f"UNFROZE BACKBONE at epoch {epoch}", flush=True)

        model.train()
        tr_loss, tr_ok, tr_n = 0.0, 0, 0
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

        tr_acc = tr_ok / max(1, tr_n)
        va_acc, va_f1, va_loss = evaluate(val_dl)
        elapsed = time.time() - t0
        rec = {
            "epoch": epoch,
            "train_acc": round(tr_acc, 4),
            "val_acc": round(va_acc, 4),
            "val_macro_f1": round(va_f1, 4),
            "val_loss": round(va_loss, 4),
            "elapsed_s": round(elapsed, 1),
        }
        history.append(rec)
        print(f"EP {epoch}/{args.epochs} | tr={tr_acc:.4f} | va={va_acc:.4f} | f1={va_f1:.4f} | gap={tr_acc-va_acc:+.4f} | {elapsed:.1f}s", flush=True)

        if va_f1 >= best_f1:
            best_f1 = va_f1
            best_val_acc = va_acc
            best_tr_acc = tr_acc
            torch.save(
                {
                    "arch": args.arch,
                    "class_names": class_names,
                    "img_size": args.img_size,
                    "val_acc": round(best_val_acc, 4),
                    "macro_f1": round(best_f1, 4),
                    "state_dict": model.state_dict(),
                },
                OUT_DIR / "agri_cls_v3.pt",
            )

    # Evaluate best checkpoint on strictly held-out test set
    best_ckpt = torch.load(OUT_DIR / "agri_cls_v3.pt", map_location=device)
    model.load_state_dict(best_ckpt["state_dict"])
    te_acc, te_f1, te_loss = evaluate(test_dl)

    (OUT_DIR / "class_names_v3.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    report = {
        "arch": args.arch,
        "num_classes": len(class_names),
        "class_names": class_names,
        "dups_removed": dups,
        "train_count": len(train_items),
        "val_count": len(val_items),
        "test_count": len(test_items),
        "best_val_acc": round(best_val_acc, 4),
        "best_macro_f1": round(best_f1, 4),
        "test_acc": round(te_acc, 4),
        "test_macro_f1": round(te_f1, 4),
        "generalization_gap": round(best_tr_acc - best_val_acc, 4),
        "epochs": history,
    }
    (OUT_DIR / "eval_report_v3.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"DONE v3! val_acc={best_val_acc:.4f} | val_f1={best_f1:.4f} | test_acc={te_acc:.4f} | test_f1={te_f1:.4f}", flush=True)


if __name__ == "__main__":
    main()
