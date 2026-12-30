"""AgriCure v4 trainer (Colab T4 / CUDA) — field-robust, calibrated, resume-safe.

- Same 32-class MobileNetV3-Large default + class mapping/FOLDER_MAPS/MD5 dedup/split as v3 (compatible).
- Stronger field-robust augmentations; deterministic eval.
- AMP fp16 with safe fallback; AdamW + warmup/freeze + cosine schedule.
- Full Drive checkpoint resume (model/opt/sched/scaler/epoch/best/rng/history/config).
- Post-hoc temperature scaling fit on VAL logits only (no test leakage) -> calibrated probs/metrics.
- Metrics (uncalibrated + calibrated): top1 acc, macro_f1, NLL, multiclass Brier, ECE (15 bins).
- Saves best deploy checkpoint to weights/agri_cls_v4.pt (NOT v3) with predict_dl.py-compatible keys
  plus extra safe keys: temperature, calibration.

No secrets. No v3 overwrite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
DEFAULT_PATHS_JSON = ROOT / "data" / "raw" / "disease_paths.json"
DEFAULT_KERALA_DIR = ROOT / "data" / "raw" / "kerala_tree_leaves"
DEFAULT_OUT_DIR = ROOT / "weights"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Visually verified mapping for sumanthsadiga/arecanut-plant-disease-dataset (same as v3)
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


def resolve_paths(args) -> Dict[str, str]:
    """Resolve dataset source paths. Priority: --data-root discovery > --paths-json."""
    paths: Dict[str, str] = {}
    if args.paths_json and Path(args.paths_json).exists():
        paths = json.loads(Path(args.paths_json).read_text(encoding="utf-8"))
    # data-root can override/supply folder locations (useful for Colab Drive layout)
    if args.data_root:
        root = Path(args.data_root)
        candidates = [root, root / "dataset", root / "data" / "raw"]
        for key in FOLDER_MAPS.keys():
            if key in paths and Path(paths[key]).exists():
                continue
            for base in candidates:
                p = base / key
                if p.exists():
                    paths[key] = str(p)
                    break
        # also accept disease_paths.json inside data-root
        for base in candidates:
            pj = base / "disease_paths.json"
            if pj.exists() and not args.paths_json:
                file_paths = json.loads(pj.read_text(encoding="utf-8"))
                for k, v in file_paths.items():
                    paths.setdefault(k, v)
    return paths


def resolve_kerala_dir(args) -> Path:
    if args.kerala_dir:
        p = Path(args.kerala_dir)
        if p.exists():
            return p
    if args.data_root:
        root = Path(args.data_root)
        for cand in [root / "kerala_tree_leaves", root / "dataset" / "kerala_tree_leaves", root / "data" / "raw" / "kerala_tree_leaves"]:
            if cand.exists():
                return cand
    return Path(args.kerala_dir) if args.kerala_dir else DEFAULT_KERALA_DIR


def collect_splits(paths: Dict[str, str], kerala_dir: Path, max_per_class: int, seed: int):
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
            print(f"WARN: missing path for {key}: {root}", flush=True)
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
            # Banana: original (non-Augmented) folders used as val/test; augmented -> train pool (same as v3)
            if key == "banana" and not f.parent.name.startswith("Augmented "):
                orig_pool.setdefault(cid, []).append(str(f))
            else:
                train_pool.setdefault(cid, []).append(str(f))

    # Optional Kerala healthy non-target tree leaves
    if kerala_dir.exists():
        for f in kerala_dir.rglob("*"):
            if f.is_file() and f.suffix.lower() in IMG_EXTS:
                h = md5_file(f)
                if h in seen_hash:
                    dups += 1
                    continue
                seen_hash.add(h)
                train_pool.setdefault("other:non_target_tree", []).append(str(f))
    else:
        print(f"WARN: kerala_dir not found (continuing without other:non_target_tree): {kerala_dir}", flush=True)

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


def _torch_load(path, map_location="cpu"):
    """Compatibility loader (PyTorch 2.6+ defaults weights_only=True for trusted local checkpoints)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


# --- AMP safe fallback (torch.amp preferred, torch.cuda.amp fallback) ---
def _make_amp(device_type: str):
    use = device_type == "cuda"
    try:
        from torch.amp import autocast as _autocast_new, GradScaler as _GradScalerNew

        def autocast():
            return _autocast_new("cuda", enabled=use)

        scaler = _GradScalerNew("cuda", enabled=use)
        return autocast, scaler
    except Exception:
        from torch.cuda.amp import autocast as _autocast_old, GradScaler as _GradScalerOld

        def autocast():
            return _autocast_old(enabled=use)

        scaler = _GradScalerOld(enabled=use)
        return autocast, scaler


def make_train_tf(img_size: int):
    # Field-robust but safe augs (phone/camera/lighting/angle/blur variability)
    return transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.45, 1.0), ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.15),
        transforms.RandomRotation(30),
        transforms.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.92, 1.08), shear=8),
        transforms.RandomPerspective(distortion_scale=0.15, p=0.2),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.3, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.15),
        transforms.RandomGrayscale(p=0.03),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.25, scale=(0.01, 0.08), ratio=(0.3, 3.3)),
    ])


def make_eval_tf(img_size: int):
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def collect_logits(model, dl, device, autocast_fn):
    model.eval()
    logits_all, labels_all = [], []
    for x, y in dl:
        x = x.to(device, non_blocking=True)
        with autocast_fn():
            logits = model(x)
        logits_all.append(logits.float().cpu())
        labels_all.append(y.clone().cpu())
    return torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0)


def softmax_np_logits(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    t = max(float(temperature), 1e-3)
    return torch.softmax(logits / t, dim=1)


def compute_metrics(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0, n_bins: int = 15) -> Dict:
    probs = softmax_np_logits(logits, temperature=temperature)
    labels = labels.long()
    preds = probs.argmax(dim=1)
    n = labels.numel()
    acc = float((preds == labels).float().mean().item()) if n else 0.0
    macro_f1 = float(f1_score(labels.tolist(), preds.tolist(), average="macro", zero_division=0)) if n else 0.0

    # NLL (mean negative log-likelihood of true class)
    eps = 1e-9
    true_p = probs[torch.arange(n), labels].clamp_min(eps)
    nll = float((-true_p.log()).mean().item()) if n else 0.0

    # Multiclass Brier: mean over samples of sum_k (p_k - y_k)^2
    y_onehot = torch.zeros_like(probs).scatter_(1, labels.view(-1, 1), 1.0)
    brier = float(((probs - y_onehot) ** 2).sum(dim=1).mean().item()) if n else 0.0

    # ECE (top-label confidence bins)
    conf, pred = probs.max(dim=1)
    correct = pred.eq(labels)
    ece = 0.0
    bin_rows = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (conf > lo) & (conf <= hi) if b > 0 else (conf >= lo) & (conf <= hi)
        count = int(mask.sum().item())
        if count == 0:
            bin_rows.append({"bin": b, "lo": round(lo, 4), "hi": round(hi, 4), "count": 0, "acc": None, "conf": None})
            continue
        acc_b = float(correct[mask].float().mean().item())
        conf_b = float(conf[mask].mean().item())
        ece += (count / n) * abs(acc_b - conf_b)
        bin_rows.append({"bin": b, "lo": round(lo, 4), "hi": round(hi, 4), "count": count, "acc": round(acc_b, 6), "conf": round(conf_b, 6)})

    return {
        "top1_acc": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "nll": round(nll, 6),
        "brier_multiclass": round(brier, 6),
        "ece_15bins": round(float(ece), 6),
        "n": int(n),
        "ece_bins": bin_rows,
    }


def fit_temperature(val_logits: torch.Tensor, val_labels: torch.Tensor) -> Dict:
    """Fit scalar temperature T on VAL logits by minimizing NLL (no test leakage)."""
    logits = val_logits.float()
    labels = val_labels.long()
    # init T=1.5 if model looks overconfident (common with CE); optimizer will move anyway
    log_t = torch.tensor([math.log(1.5)], dtype=torch.float32, requires_grad=True)
    nll = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad(set_to_none=True)
        t = log_t.exp().clamp(0.05, 20.0)
        loss = nll(logits / t, labels)
        loss.backward()
        return loss

    prev = float("inf")
    for _ in range(30):
        loss = optimizer.step(closure)
        loss_v = float(loss.detach().item()) if loss is not None else prev
        if abs(prev - loss_v) < 1e-7:
            break
        prev = loss_v

    t_final = float(log_t.exp().clamp(0.05, 20.0).detach().item())
    # quick sanity: ensure calibrated NLL not worse than absurdly bad fit
    nll_before = float(nll(logits, labels).item())
    nll_after = float(nll(logits / t_final, labels).item())
    if not math.isfinite(t_final) or nll_after > nll_before + 1e-6:
        t_final = 1.0
        nll_after = nll_before
    return {"temperature": round(t_final, 6), "val_nll_before": round(nll_before, 6), "val_nll_after": round(nll_after, 6)}


def set_backbone_trainable(model, flag: bool):
    for name, p in model.named_parameters():
        if "classifier" not in name:
            p.requires_grad = flag


def train_one_epoch(model, dl, optimizer, criterion, device, autocast_fn, scaler):
    model.train()
    tr_loss, tr_ok, tr_n = 0.0, 0, 0
    for x, y in dl:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_fn():
            logits = model(x)
            loss = criterion(logits, y)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        tr_loss += loss.item() * y.size(0)
        tr_ok += (logits.argmax(1) == y).sum().item()
        tr_n += y.size(0)
    return (tr_ok / max(1, tr_n)), (tr_loss / max(1, tr_n))


@torch.no_grad()
def evaluate_simple(model, dl, criterion, device, autocast_fn):
    model.eval()
    ys, ps = [], []
    loss_sum, n = 0.0, 0
    for x, y in dl:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast_fn():
            logits = model(x)
            loss = criterion(logits, y)
        loss_sum += loss.item() * y.size(0)
        n += y.size(0)
        ys.extend(y.cpu().tolist())
        ps.extend(logits.argmax(1).cpu().tolist())
    acc = sum(int(a == b) for a, b in zip(ys, ps)) / max(1, n)
    f1 = float(f1_score(ys, ps, average="macro", zero_division=0)) if ys else 0.0
    return acc, f1, loss_sum / max(1, n)


def save_deploy_checkpoint(path: Path, *, arch: str, class_names: List[str], img_size: int, val_acc: float, macro_f1: float, state_dict: dict, temperature: float, calibration: dict):
    """Save predict_dl.py-compatible checkpoint (extra keys are safe)."""
    torch.save(
        {
            # required by predict_dl.py
            "arch": arch,
            "class_names": class_names,
            "img_size": img_size,
            "val_acc": round(float(val_acc), 6),
            "macro_f1": round(float(macro_f1), 6),
            "state_dict": state_dict,
            # v4 extras (predict_dl.py ignores unknown keys)
            "temperature": float(temperature),
            "calibration": calibration,
            "version": "v4",
        },
        path,
    )


def parse_args():
    ap = argparse.ArgumentParser(description="AgriCure v4 Colab/T4 trainer (calibrated, resume-safe)")
    ap.add_argument("--arch", default="mobilenet_v3_large", choices=["mobilenet_v3_large", "efficientnet_v2_s"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--freeze-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--max-per-class", type=int, default=350)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--label-smoothing", type=float, default=0.02, help="Default 0.02 (lower than v3) for better calibration; post-hoc temperature scaling also applied")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--data-root", default=None, help="Optional dataset root (Drive). Used to auto-discover key folders / disease_paths.json")
    ap.add_argument("--paths-json", default=str(DEFAULT_PATHS_JSON), help="JSON mapping dataset keys to source dirs")
    ap.add_argument("--kerala-dir", default=str(DEFAULT_KERALA_DIR), help="Kerala non-target leaves dir")
    ap.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR), help="Where to save checkpoints/reports (use Drive path on Colab)")
    ap.add_argument("--resume", default=None, help="Resume checkpoint path (default: <output-dir>/agri_cls_v4_ckpt.pt if exists)")
    ap.add_argument("--save-name", default="agri_cls_v4.pt", help="Deploy checkpoint filename (saved inside output-dir)")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = Path(args.resume) if args.resume else (out_dir / "agri_cls_v4_ckpt.pt")
    deploy_path = out_dir / args.save_name
    report_path = out_dir / "eval_report_v4.json"
    class_names_path = out_dir / "class_names_v4.json"

    # Guard: never overwrite v3 weights
    v3_path = (ROOT / "weights" / "agri_cls_v3.pt").resolve()
    if deploy_path.resolve() == v3_path:
        raise SystemExit("Refusing to overwrite weights/agri_cls_v3.pt. Use --save-name agri_cls_v4.pt")

    paths = resolve_paths(args)
    kerala_dir = resolve_kerala_dir(args)
    class_names, train_items, val_items, test_items, dups = collect_splits(paths, kerala_dir, args.max_per_class, args.seed)
    print(f"DEVICE: {device} | ARCH: {args.arch} | DUPS_REMOVED: {dups}", flush=True)
    print(f"CLASSES ({len(class_names)}): {class_names}", flush=True)
    print(f"SPLIT: train={len(train_items)} | val={len(val_items)} | test={len(test_items)}", flush=True)
    print(f"OUT_DIR: {out_dir} | RESUME: {resume_path} ({'found' if resume_path.exists() else 'none'})", flush=True)

    if len(class_names) == 0:
        raise SystemExit("No classes found. Check --paths-json / --data-root / --kerala-dir.")
    if args.dry_run:
        print("DRY RUN OK (no training).", flush=True)
        return

    counts = Counter(y for _, y in train_items)
    total = sum(counts.values())
    weights = torch.tensor(
        [min(5.0, max(0.35, total / (len(class_names) * max(1, counts.get(i, 1))))) for i in range(len(class_names))],
        dtype=torch.float32,
        device=device,
    )

    train_tf = make_train_tf(args.img_size)
    eval_tf = make_eval_tf(args.img_size)

    pin = device.type == "cuda"
    num_workers = max(0, int(args.workers))
    train_dl = DataLoader(ManifestDataset(train_items, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_dl = DataLoader(ManifestDataset(val_items, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_dl = DataLoader(ManifestDataset(test_items, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    model = build_model(args.arch, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(args.label_smoothing))
    autocast_fn, scaler = _make_amp(device.type)

    start_epoch = 1
    best_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    history: List[Dict] = []
    resumed = False

    # Resume full training state if present
    ckpt_resume = None
    if resume_path.exists():
        ckpt_resume = _torch_load(resume_path, map_location="cpu")
        ckpt_arch = ckpt_resume.get("arch")
        ckpt_classes = ckpt_resume.get("class_names")
        if ckpt_arch == args.arch and ckpt_classes == class_names and "model_state_dict" in ckpt_resume:
            model.load_state_dict(ckpt_resume["model_state_dict"], strict=True)
            start_epoch = int(ckpt_resume.get("epoch", 0)) + 1
            best_f1 = float(ckpt_resume.get("best_macro_f1", -1.0))
            best_val_acc = float(ckpt_resume.get("best_val_acc", 0.0))
            best_epoch = int(ckpt_resume.get("best_epoch", 0))
            history = list(ckpt_resume.get("history", []))
            resumed = True
            print(f"RESUMED from {resume_path} @ epoch {start_epoch-1} (best_f1={best_f1:.4f})", flush=True)
        else:
            print(f"WARN: resume checkpoint incompatible (arch/classes/keys mismatch). Starting fresh. ({resume_path})", flush=True)
            ckpt_resume = None

    # Build optimizer/scheduler for current phase
    def make_opt_sched(current_epoch: int):
        if current_epoch <= args.freeze_epochs:
            set_backbone_trainable(model, False)
            opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr * 3.0, weight_decay=5e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))
            phase = "frozen"
        else:
            set_backbone_trainable(model, True)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs - args.freeze_epochs))
            phase = "unfrozen"
        return opt, sch, phase

    optimizer, scheduler, phase = make_opt_sched(start_epoch)

    # Restore optimizer/scheduler/scaler/rng if resuming
    if resumed and ckpt_resume is not None:
        try:
            if "optimizer_state_dict" in ckpt_resume:
                optimizer.load_state_dict(ckpt_resume["optimizer_state_dict"])
            if "scheduler_state_dict" in ckpt_resume:
                scheduler.load_state_dict(ckpt_resume["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt_resume:
                scaler.load_state_dict(ckpt_resume["scaler_state_dict"])
            if "rng_state" in ckpt_resume:
                torch.set_rng_state(ckpt_resume["rng_state"])
            if torch.cuda.is_available() and ckpt_resume.get("cuda_rng_state_all") is not None:
                torch.cuda.set_rng_state_all(ckpt_resume["cuda_rng_state_all"])
            print("Restored optimizer/scheduler/scaler/RNG state.", flush=True)
        except Exception as e:
            print(f"WARN: could not fully restore optimizer/scheduler/scaler/RNG ({e}); continuing with model weights.", flush=True)

    t0 = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        # phase transition at freeze_epochs+1 (skip re-init when resuming exactly at this epoch with restored state)
        if epoch == args.freeze_epochs + 1:
            if resumed and start_epoch == epoch and ckpt_resume is not None and "optimizer_state_dict" in ckpt_resume:
                set_backbone_trainable(model, True)
                phase = "unfrozen"
                print(f"RESUMED unfrozen phase at epoch {epoch} (kept restored optimizer/scheduler)", flush=True)
            else:
                set_backbone_trainable(model, True)
                optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - args.freeze_epochs))
                phase = "unfrozen"
                print(f"UNFROZE BACKBONE at epoch {epoch}", flush=True)
        elif epoch <= args.freeze_epochs:
            set_backbone_trainable(model, False)
            phase = "frozen"
        else:
            phase = "unfrozen"

        tr_acc, tr_loss = train_one_epoch(model, train_dl, optimizer, criterion, device, autocast_fn, scaler)
        va_acc, va_f1, va_loss = evaluate_simple(model, val_dl, criterion, device, autocast_fn)
        scheduler.step()

        elapsed = time.time() - t0
        rec = {
            "epoch": epoch,
            "phase": phase,
            "train_acc": round(tr_acc, 6),
            "train_loss": round(tr_loss, 6),
            "val_acc": round(va_acc, 6),
            "val_macro_f1": round(va_f1, 6),
            "val_loss": round(va_loss, 6),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "elapsed_s": round(elapsed, 1),
        }
        history.append(rec)
        print(f"EP {epoch}/{args.epochs} [{phase}] | tr={tr_acc:.4f} loss={tr_loss:.4f} | va={va_acc:.4f} f1={va_f1:.4f} vloss={va_loss:.4f} | {elapsed:.1f}s", flush=True)

        # Save best deploy checkpoint by macro F1 (same selection as v3)
        if va_f1 >= best_f1:
            best_f1 = va_f1
            best_val_acc = va_acc
            best_epoch = epoch
            save_deploy_checkpoint(
                deploy_path,
                arch=args.arch,
                class_names=class_names,
                img_size=args.img_size,
                val_acc=best_val_acc,
                macro_f1=best_f1,
                state_dict=model.state_dict(),
                temperature=1.0,  # temp fitted after training on final best model
                calibration={"status": "pending_posthoc_fit"},
            )
            print(f"  saved best deploy checkpoint -> {deploy_path} (f1={best_f1:.4f})", flush=True)

        # Save full resume checkpoint every epoch (safe for Colab preemption)
        full_ckpt = {
            "version": "v4",
            "arch": args.arch,
            "class_names": class_names,
            "img_size": args.img_size,
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "best_macro_f1": best_f1,
            "history": history,
            "config": vars(args),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(full_ckpt, resume_path)

    # --- Post-hoc temperature scaling on VAL (no test leakage) ---
    print("Fitting temperature on VAL logits (no test leakage)...", flush=True)
    best = _torch_load(deploy_path, map_location=device)
    model.load_state_dict(best["state_dict"], strict=True)
    val_logits, val_labels = collect_logits(model, val_dl, device, autocast_fn)
    calib = fit_temperature(val_logits, val_labels)
    T = float(calib["temperature"])
    print(f"Temperature fitted: T={T:.4f} (val_nll_before={calib['val_nll_before']:.6f} -> after={calib['val_nll_after']:.6f})", flush=True)

    # Re-save deploy checkpoint with fitted temperature (predict_dl-compatible keys preserved)
    save_deploy_checkpoint(
        deploy_path,
        arch=args.arch,
        class_names=class_names,
        img_size=args.img_size,
        val_acc=best_val_acc,
        macro_f1=best_f1,
        state_dict=best["state_dict"],
        temperature=T,
        calibration=calib,
    )

    # --- Metrics (uncalibrated + calibrated) ---
    test_logits, test_labels = collect_logits(model, test_dl, device, autocast_fn)
    val_metrics_uncal = compute_metrics(val_logits, val_labels, temperature=1.0, n_bins=15)
    val_metrics_cal = compute_metrics(val_logits, val_labels, temperature=T, n_bins=15)
    test_metrics_uncal = compute_metrics(test_logits, test_labels, temperature=1.0, n_bins=15)
    test_metrics_cal = compute_metrics(test_logits, test_labels, temperature=T, n_bins=15)

    # Also keep simple eval() numbers for continuity
    va_acc_s, va_f1_s, va_loss_s = evaluate_simple(model, val_dl, criterion, device, autocast_fn)
    te_acc_s, te_f1_s, te_loss_s = evaluate_simple(model, test_dl, criterion, device, autocast_fn)

    class_names_path.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    report = {
        "version": "v4",
        "arch": args.arch,
        "num_classes": len(class_names),
        "class_names": class_names,
        "dups_removed": dups,
        "train_count": len(train_items),
        "val_count": len(val_items),
        "test_count": len(test_items),
        "label_smoothing": float(args.label_smoothing),
        "best_epoch": best_epoch,
        "best_val_acc_macroF1_select": round(best_val_acc, 6),
        "best_val_macro_f1_select": round(best_f1, 6),
        "val_loss_weighted_ce": round(float(va_loss_s), 6),
        "test_loss_weighted_ce": round(float(te_loss_s), 6),
        "calibration": calib,
        "metrics": {
            "val_uncalibrated_T1": val_metrics_uncal,
            "val_calibrated": val_metrics_cal,
            "test_uncalibrated_T1": test_metrics_uncal,
            "test_calibrated": test_metrics_cal,
        },
        "history": history,
        "notes": [
            "Best checkpoint selected by val macro_f1 (same as v3).",
            "Temperature fitted on VAL logits only; test used only for final reporting.",
            "val/test loss is weighted CE (label_smoothing applied) and can remain high while accuracy is high.",
            "Use calibrated metrics/confidence (temperature) for field decisions; still show verification_needed in app.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def _p(m):
        return f"acc={m['top1_acc']:.4f} f1={m['macro_f1']:.4f} nll={m['nll']:.4f} brier={m['brier_multiclass']:.4f} ece={m['ece_15bins']:.4f}"

    print("=== V4 RESULTS ===", flush=True)
    print(f"BEST (by val macro_f1): epoch={best_epoch} val_acc={best_val_acc:.4f} val_f1={best_f1:.4f}", flush=True)
    print(f"VAL  uncal : {_p(val_metrics_uncal)}", flush=True)
    print(f"VAL  calib : {_p(val_metrics_cal)} (T={T:.4f})", flush=True)
    print(f"TEST uncal : {_p(test_metrics_uncal)}", flush=True)
    print(f"TEST calib : {_p(test_metrics_cal)} (T={T:.4f})", flush=True)
    print(f"SAVED: {deploy_path}", flush=True)
    print(f"SAVED: {report_path}", flush=True)
    print(f"SAVED: {class_names_path}", flush=True)
    print(f"RESUME CKPT: {resume_path}", flush=True)


if __name__ == "__main__":
    main()
