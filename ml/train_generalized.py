"""Leak-free, anti-overfit, 3-way trainer for Agri-Cure (RTX 3050 4GB friendly).

- Zero-copy: reads images directly from data/raw/disease_paths.json cache paths.
- Leak-free: MD5 dedup across train/val/test; Banana originals ONLY in val/test.
- Anti-overfit: strong farm augments, class-weighted CE+label smoothing, 2-phase
  transfer learning, Mixup, early stopping (best macro-F1), AdamW+Cosine LR.
- Optional OOD class: --include-other-trees -> other:non_target_tree.
Saves weights/agri_cls_v2.pt (predict_dl.py-compatible). Does NOT overwrite v1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
PATHS_JSON = ROOT / "data" / "raw" / "disease_paths.json"
OUT_DIR = ROOT / "weights"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Canonical label map. Arecanut intentionally excluded (numeric 0-8 labels unverified).
LABEL_MAP: Dict[str, Dict[str, str]] = {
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
SKIP_CROPS = {"arecanut": "numeric 0-8 folders unverified; excluded until labels are confirmed"}


class ImgDataset(Dataset):
    def __init__(self, items: List[Tuple[str, int]], transform):
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label = self.items[idx]
        with Image.open(path) as img:
            return self.transform(img.convert("RGB")), label


def md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 256), b""):
            h.update(chunk)
    return h.hexdigest()


def is_banana_original(crop: str, folder: str) -> bool:
    # Banana originals are non-augmented photos; keep them for eval only.
    return crop == "banana" and not folder.lower().startswith("augmented ")


def collect_records(include_other_trees: bool) -> List[dict]:
    paths = json.loads(PATHS_JSON.read_text(encoding="utf-8"))
    recs: List[dict] = []
    for crop, reason in SKIP_CROPS.items():
        if crop in paths:
            print(f"WARNING: skipping '{crop}' ({reason}). path={paths[crop]}", flush=True)
    for crop, mapping in LABEL_MAP.items():
        root = Path(paths[crop])
        if not root.exists():
            print(f"WARNING: missing dataset root for {crop}: {root}", flush=True)
            continue
        for f in root.rglob("*"):
            if not (f.is_file() and f.suffix.lower() in IMG_EXTS):
                continue
            cid = mapping.get(f.parent.name)
            if not cid:
                continue
            recs.append({
                "path": str(f),
                "label": cid,
                "crop": crop,
                "banana_original": is_banana_original(crop, f.parent.name),
            })
    if include_other_trees:
        ood_root = ROOT / "data" / "raw" / "kerala_tree_leaves"
        n = 0
        if ood_root.exists():
            for f in ood_root.rglob("*"):
                if f.is_file() and f.suffix.lower() in IMG_EXTS:
                    recs.append({"path": str(f), "label": "other:non_target_tree", "crop": "other", "banana_original": False})
                    n += 1
        print(f"INCLUDE_OTHER_TREES: {n} images from {ood_root}", flush=True)
    return recs


def dedup_records(recs: List[dict]) -> Tuple[List[dict], dict]:
    # Exact MD5 dedup. Prefer keeping banana_original when duplicates collide.
    by_hash: Dict[str, dict] = {}
    dups = 0
    for r in recs:
        h = md5_file(r["path"])
        r["md5"] = h
        prev = by_hash.get(h)
        if prev is None:
            by_hash[h] = r
        else:
            dups += 1
            # prefer original eval sample over augmented/other duplicate
            if r["banana_original"] and not prev["banana_original"]:
                by_hash[h] = r
    out = list(by_hash.values())
    stats = {"input": len(recs), "unique_md5": len(out), "duplicates_removed": dups}
    return out, stats


def stratified_split(indices: List[int], labels: List[str], ratios: Tuple[float, float, float], seed: int):
    # ratios = (train, val, test)
    rng = random.Random(seed)
    by_cls: Dict[str, List[int]] = defaultdict(list)
    for i in indices:
        by_cls[labels[i]].append(i)
    tr, va, te = [], [], []
    for c in sorted(by_cls):
        pool = by_cls[c][:]
        rng.shuffle(pool)
        n = len(pool)
        n_tr = max(1, int(round(n * ratios[0]))) if n >= 3 else max(1, n - min(2, n - 1))
        n_va = max(1, int(round(n * ratios[1]))) if n >= 3 else (1 if n >= 2 else 0)
        # adjust to fit
        if n_tr + n_va >= n:
            n_tr = max(1, n - 2) if n >= 3 else 1
            n_va = 1 if n >= 3 else (n - n_tr)
        n_te = n - n_tr - n_va
        if n_te <= 0 and n >= 3:
            n_te = 1
            if n_tr > 1:
                n_tr -= 1
            elif n_va > 1:
                n_va -= 1
        tr.extend(pool[:n_tr])
        va.extend(pool[n_tr:n_tr + n_va])
        te.extend(pool[n_tr + n_va:])
    rng.shuffle(tr); rng.shuffle(va); rng.shuffle(te)
    return tr, va, te


def split_records(recs: List[dict], seed: int, val_ratio: float, test_ratio: float, max_per_class: int):
    # Banana originals -> ONLY val/test. Augmented banana -> train only (capped).
    # Other classes -> stratified 3-way split.
    rng = random.Random(seed)
    by_label: Dict[str, List[dict]] = defaultdict(list)
    for r in recs:
        by_label[r["label"]].append(r)

    train: List[dict] = []
    val: List[dict] = []
    test: List[dict] = []

    for label in sorted(by_label):
        items = by_label[label]
        originals = [r for r in items if r["banana_original"]]
        others = [r for r in items if not r["banana_original"]]
        if originals:
            # Strict: originals only in val/test; augmented/others only in train.
            rng.shuffle(originals)
            rng.shuffle(others)
            n_val = max(1, int(round(len(originals) * 0.5))) if len(originals) > 1 else 1
            va = originals[:n_val]
            te = originals[n_val:]
            if not te and len(va) > 1:  # ensure test exists when possible
                te = [va.pop()]
            tr_pool = others
            if max_per_class > 0 and len(tr_pool) > max_per_class:
                tr_pool = tr_pool[:max_per_class]
            train.extend(tr_pool)
            val.extend(va)
            test.extend(te)
        else:
            # Stratified 3-way split
            idxs = list(range(len(items)))
            labels = [label] * len(items)
            # split by ratios
            tr_idx, va_idx, te_idx = stratified_split(idxs, labels, (1.0 - val_ratio - test_ratio, val_ratio, test_ratio), seed)
            tr_pool = [items[i] for i in tr_idx]
            if max_per_class > 0 and len(tr_pool) > max_per_class:
                rng.shuffle(tr_pool)
                tr_pool = tr_pool[:max_per_class]
            train.extend(tr_pool)
            val.extend([items[i] for i in va_idx])
            test.extend([items[i] for i in te_idx])

    # Final safety: no MD5 leakage across splits
    tr_h = {r["md5"] for r in train}
    va_h = {r["md5"] for r in val}
    te_h = {r["md5"] for r in test}
    leak_tv = tr_h & va_h
    leak_tt = tr_h & te_h
    leak_vt = va_h & te_h
    # Remove leaks defensively (should not happen after global dedup + logic)
    if leak_tv or leak_tt or leak_vt:
        print(f"WARNING: removing leaked hashes tv={len(leak_tv)} tt={len(leak_tt)} vt={len(leak_vt)}", flush=True)
        bad = leak_tv | leak_tt | leak_vt
        train = [r for r in train if r["md5"] not in bad or (r["md5"] in tr_h and r["md5"] not in va_h and r["md5"] not in te_h)]
        # simpler: rebuild by priority test>val>train
        seen = set()
        n_test, n_val, n_train = [], [], []
        for r in test:
            if r["md5"] not in seen: seen.add(r["md5"]); n_test.append(r)
        for r in val:
            if r["md5"] not in seen: seen.add(r["md5"]); n_val.append(r)
        for r in train:
            if r["md5"] not in seen: seen.add(r["md5"]); n_train.append(r)
        train, val, test = n_train, n_val, n_test

    rng.shuffle(train); rng.shuffle(val); rng.shuffle(test)
    return train, val, test


def make_transforms(img_size: int):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(0.35, 0.35, 0.3, 0.05),
        transforms.RandomGrayscale(0.05),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.25),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def build_model(arch: str, num_classes: int):
    if arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
        return m
    if arch == "efficientnet_v2_s":
        m = models.efficientnet_v2_s(weights=models.EfficientNet_V2_S_Weights.DEFAULT)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError(f"Unsupported arch: {arch}")


def set_trainable(model: nn.Module, phase: int, arch: str):
    # Phase 1: head only. Phase 2: unfreeze top layers (differential LR handled by optimizer groups).
    for p in model.parameters():
        p.requires_grad = False
    if arch == "mobilenet_v3_large":
        head = model.classifier
        top_blocks = list(model.features[-4:])  # last 4 blocks
    else:
        head = model.classifier
        top_blocks = list(model.features[-3:])
    for p in head.parameters():
        p.requires_grad = True
    if phase >= 2:
        for b in top_blocks:
            for p in b.parameters():
                p.requires_grad = True
    return head, top_blocks


def make_optimizer(model: nn.Module, phase: int, arch: str, lr_head: float, lr_backbone: float, wd: float):
    head, top_blocks = set_trainable(model, phase, arch)
    groups = [{"params": [p for p in head.parameters() if p.requires_grad], "lr": lr_head}]
    if phase >= 2:
        bb_params = [p for b in top_blocks for p in b.parameters() if p.requires_grad]
        if bb_params:
            groups.append({"params": bb_params, "lr": lr_backbone})
    return torch.optim.AdamW(groups, weight_decay=wd)


def mixup(x, y, alpha: float, device):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = random.betavariate(alpha, alpha)
    idx = torch.randperm(x.size(0), device=device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def run_epoch(model, loader, criterion, device, scaler, optimizer=None, mixup_alpha=0.0):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    all_y, all_pred = [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if train:
            x, ya, yb, lam = mixup(x, y, mixup_alpha, device)
            optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
            if train and lam < 1.0:
                loss = lam * criterion(logits, ya) + (1 - lam) * criterion(logits, yb)
            else:
                loss = criterion(logits, y)
        if train:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        bs = y.size(0)
        total_loss += loss.item() * bs
        pred = logits.argmax(1)
        # for mixup batches, accuracy vs original y is approximate but useful
        correct += (pred == y).sum().item()
        n += bs
        all_y.extend(y.detach().cpu().tolist())
        all_pred.extend(pred.detach().cpu().tolist())
    acc = correct / max(n, 1)
    macro = f1_score(all_y, all_pred, average="macro", zero_division=0) if n else 0.0
    return {"loss": total_loss / max(n, 1), "acc": acc, "macro_f1": macro, "y": all_y, "pred": all_pred}


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    return run_epoch(model, loader, criterion, device, scaler=torch.amp.GradScaler("cuda", enabled=False), optimizer=None, mixup_alpha=0.0)


def class_weights(labels: List[int], n_classes: int, device):
    counts = Counter(labels)
    weights = []
    total = sum(counts.values())
    for i in range(n_classes):
        c = counts.get(i, 1)
        weights.append(total / (n_classes * max(c, 1)))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def print_split_stats(name: str, items: List[dict], class_names: List[str], cls_to_idx: Dict[str, int]):
    counts = Counter(r["label"] for r in items)
    print(f"{name}: {len(items)}", flush=True)
    for c in class_names:
        if counts.get(c):
            print(f"  - {c}: {counts[c]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenet_v3_large", choices=["mobilenet_v3_large", "efficientnet_v2_s"])
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs-head", type=int, default=4)
    ap.add_argument("--epochs-finetune", type=int, default=10)
    ap.add_argument("--lr-head", type=float, default=8e-4)
    ap.add_argument("--lr-head-ft", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--mixup-alpha", type=float, default=0.2)
    ap.add_argument("--max-per-class", type=int, default=500, help="cap train samples per class to limit oversampling")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--test-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--include-other-trees", action="store_true", help="add kerala_tree_leaves as other:non_target_tree OOD class")
    ap.add_argument("--dry-run", action="store_true", help="print split/weights/stats only; no training")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"DEVICE={device} ARCH={args.arch} AMP={'on' if device.type=='cuda' else 'off'}", flush=True)

    recs = collect_records(include_other_trees=args.include_other_trees)
    recs, dedup_stats = dedup_records(recs)
    print(f"MD5_DEDUP input={dedup_stats['input']} unique={dedup_stats['unique_md5']} removed={dedup_stats['duplicates_removed']}", flush=True)

    train_r, val_r, test_r = split_records(recs, args.seed, args.val_ratio, args.test_ratio, args.max_per_class)

    # Safety assert: no hash overlap
    tr_h, va_h, te_h = {r['md5'] for r in train_r}, {r['md5'] for r in val_r}, {r['md5'] for r in test_r}
    assert not (tr_h & va_h), "LEAK: train/val overlap"
    assert not (tr_h & te_h), "LEAK: train/test overlap"
    assert not (va_h & te_h), "LEAK: val/test overlap"
    print("LEAK_CHECK=PASS (no MD5 overlap across train/val/test)", flush=True)

    class_names = sorted({r["label"] for r in recs})
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    train_items = [(r["path"], cls_to_idx[r["label"]]) for r in train_r]
    val_items = [(r["path"], cls_to_idx[r["label"]]) for r in val_r]
    test_items = [(r["path"], cls_to_idx[r["label"]]) for r in test_r]

    print(f"CLASSES({len(class_names)})={class_names}", flush=True)
    print_split_stats("TRAIN", train_r, class_names, cls_to_idx)
    print_split_stats("VAL", val_r, class_names, cls_to_idx)
    print_split_stats("TEST", test_r, class_names, cls_to_idx)

    # class weights from train
    train_labels = [cls_to_idx[r["label"]] for r in train_r]
    counts = Counter(train_labels)
    total = sum(counts.values())
    cw = []
    for i in range(len(class_names)):
        c = counts.get(i, 1)
        cw.append(total / (len(class_names) * max(c, 1)))
    print("CLASS_WEIGHTS=" + json.dumps({class_names[i]: round(cw[i], 4) for i in range(len(class_names))}), flush=True)

    # banana original-eval note
    bo_val = sum(1 for r in val_r if r["label"].startswith("banana:"))
    bo_test = sum(1 for r in test_r if r["label"].startswith("banana:"))
    bo_train = sum(1 for r in train_r if r["label"].startswith("banana:"))
    print(f"BANANA_SPLIT train={bo_train} val={bo_val} test={bo_test} (val/test are original non-augmented only)", flush=True)

    if args.dry_run:
        print("DRY_RUN=1 (no training, no model download)", flush=True)
        return

    train_tf, eval_tf = make_transforms(args.img_size)
    train_ds = ImgDataset(train_items, train_tf)
    val_ds = ImgDataset(val_items, eval_tf)
    test_ds = ImgDataset(test_items, eval_tf)
    pin = device.type == "cuda"
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    model = build_model(args.arch, len(class_names)).to(device)
    weight_t = torch.tensor(cw, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_t, label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    best = {"macro_f1": -1.0, "epoch": 0, "val_acc": 0.0, "val_loss": 9e9, "state": None}
    history = []
    bad_epochs = 0
    t0 = time.time()

    def do_phase(phase: int, epochs: int, lr_head: float):
        nonlocal bad_epochs
        opt = make_optimizer(model, phase, args.arch, lr_head, args.lr_backbone, args.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        for ep in range(1, epochs + 1):
            tr = run_epoch(model, train_dl, criterion, device, scaler, optimizer=opt, mixup_alpha=args.mixup_alpha)
            va = evaluate(model, val_dl, criterion, device)
            sched.step()
            gap = tr["acc"] - va["acc"]
            rec = {"phase": phase, "epoch": ep, "train_loss": round(tr["loss"], 5), "train_acc": round(tr["acc"], 5),
                   "val_loss": round(va["loss"], 5), "val_acc": round(va["acc"], 5), "val_macro_f1": round(va["macro_f1"], 5),
                   "gap_train_minus_val": round(gap, 5), "lr_head": opt.param_groups[0]["lr"], "elapsed_s": round(time.time() - t0, 1)}
            history.append(rec)
            star = ""
            # Best by macro-F1 (tie-breaker: lower val loss)
            if (va["macro_f1"] > best["macro_f1"]) or (va["macro_f1"] == best["macro_f1"] and va["loss"] < best["val_loss"]):
                best.update({"macro_f1": va["macro_f1"], "epoch": len(history), "val_acc": va["acc"], "val_loss": va["loss"],
                             "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}})
                bad_epochs = 0
                star = " *BEST"
                torch.save({
                    "arch": args.arch,
                    "class_names": class_names,
                    "img_size": args.img_size,
                    "val_acc": round(best["val_acc"], 5),
                    "macro_f1": round(best["macro_f1"], 5),
                    "state_dict": best["state"],
                }, OUT_DIR / "agri_cls_v2.pt")
            else:
                bad_epochs += 1
            print(f"P{phase} E{ep}/{epochs} loss={tr['loss']:.4f} tr_acc={tr['acc']:.4f} val_loss={va['loss']:.4f} val_acc={va['acc']:.4f} val_F1={va['macro_f1']:.4f} gap={gap:+.4f}{star}", flush=True)
            if bad_epochs >= args.patience:
                print(f"EARLY_STOP patience={args.patience} at global_epoch={len(history)}", flush=True)
                return True
        return False

    print("PHASE1: freeze backbone, train head", flush=True)
    stopped = do_phase(1, args.epochs_head, args.lr_head)
    if not stopped:
        print("PHASE2: unfreeze top layers, differential LR + cosine", flush=True)
        # load best before fine-tuning for stability
        if best["state"] is not None:
            model.load_state_dict(best["state"])
        do_phase(2, args.epochs_finetune, args.lr_head_ft)

    # Final eval on best checkpoint
    if best["state"] is None:
        raise RuntimeError("No checkpoint saved")
    model.load_state_dict(best["state"])
    model.eval()
    val_eval = evaluate(model, val_dl, criterion, device)
    test_eval = evaluate(model, test_dl, criterion, device)
    # also compute train acc on eval transform for honest gap
    train_eval_dl = DataLoader(ImgDataset(train_items, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    train_eval = evaluate(model, train_eval_dl, criterion, device)

    def report_split(name, ev):
        y, p = ev["y"], ev["pred"]
        cm = confusion_matrix(y, p, labels=list(range(len(class_names)))).tolist()
        rep = classification_report(y, p, target_names=class_names, output_dict=True, zero_division=0)
        per_class = {c: {"precision": round(rep[c]["precision"], 5), "recall": round(rep[c]["recall"], 5), "f1": round(rep[c]["f1-score"], 5), "support": int(rep[c]["support"])} for c in class_names}
        return {"acc": round(ev["acc"], 5), "loss": round(ev["loss"], 5), "macro_f1": round(ev["macro_f1"], 5), "per_class": per_class, "confusion_matrix": cm}

    val_rep = report_split("val", val_eval)
    test_rep = report_split("test", test_eval)
    train_rep = report_split("train", train_eval)
    gap = round(train_rep["acc"] - val_rep["acc"], 5)

    report = {
        "arch": args.arch, "img_size": args.img_size, "class_names": class_names, "num_classes": len(class_names),
        "split": {"train": len(train_items), "val": len(val_items), "test": len(test_items)},
        "md5_dedup": dedup_stats,
        "leak_check": "PASS_no_md5_overlap_train_val_test",
        "banana_eval_policy": "original_non_augmented_only_in_val_test;_augmented_capped_in_train",
        "train_acc": train_rep["acc"], "val_acc": val_rep["acc"], "test_acc": test_rep["acc"],
        "val_loss": val_rep["loss"], "macro_f1": val_rep["macro_f1"],
        "test_macro_f1": test_rep["macro_f1"],
        "generalization_gap_train_minus_val": gap,
        "per_class_precision_recall_f1": val_rep["per_class"],
        "confusion_matrix_val": val_rep["confusion_matrix"],
        "test_per_class": test_rep["per_class"],
        "test_confusion_matrix": test_rep["confusion_matrix"],
        "class_weights": {class_names[i]: round(cw[i], 5) for i in range(len(class_names))},
        "history": history,
        "best": {"epoch": best["epoch"], "val_acc": round(best["val_acc"], 5), "val_macro_f1": round(best["macro_f1"], 5), "val_loss": round(best["val_loss"], 5)},
        "notes": [
            "Arecanut skipped: numeric 0-8 folders unverified.",
            "Banana originals used only in val/test to prevent augmented-copy leakage.",
            "Best checkpoint selected by macro-F1 (not train acc).",
        ],
    }
    (OUT_DIR / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    # also save class names
    (OUT_DIR / "class_names_v2.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    print(f"TRAIN_ACC={train_rep['acc']:.4f} VAL_ACC={val_rep['acc']:.4f} TEST_ACC={test_rep['acc']:.4f} VAL_LOSS={val_rep['loss']:.4f} MACRO_F1={val_rep['macro_f1']:.4f} GAP={gap:+.4f}", flush=True)
    print(f"CONFUSION_MATRIX_VAL={json.dumps(val_rep['confusion_matrix'])}", flush=True)
    print("PER_CLASS(val):")
    for c, m in val_rep["per_class"].items():
        print(f"  {c}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} N={m['support']}", flush=True)
    print(f"SAVED: {OUT_DIR / 'agri_cls_v2.pt'}", flush=True)
    print(f"REPORT: {OUT_DIR / 'eval_report.json'}", flush=True)


if __name__ == "__main__":
    main()
