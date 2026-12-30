"""Real DL classifier inference for Agri-Cure.

Loads a trained torchvision checkpoint produced by ml/train_classifier.py.
- Uses AGRI_CLS_WEIGHTS env var if set
- Else prefers v4 > v3 > v2 > v1 under <repo>/weights/
- Runs on CUDA if available, else CPU
- Returns top-k probabilities mapped to condition IDs (crop:condition)
- Graceful when weights are missing: available() -> False

No fake accuracy: if unavailable, caller must fall back to heuristic mode.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import torch
    from torch import nn
    from torchvision import models, transforms
    from PIL import Image
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    models = None  # type: ignore
    transforms = None  # type: ignore
    Image = None  # type: ignore


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS_V4 = ROOT / "weights" / "agri_cls_v4.pt"
DEFAULT_WEIGHTS_V3 = ROOT / "weights" / "agri_cls_v3.pt"
DEFAULT_WEIGHTS_V2 = ROOT / "weights" / "agri_cls_v2.pt"
DEFAULT_WEIGHTS_V1 = ROOT / "weights" / "agri_cls.pt"
DEFAULT_WEIGHTS = DEFAULT_WEIGHTS_V4  # backward-compat name; actual default is resolved in __init__


def _normalize_class_name(name: str) -> str:
    n = str(name).strip().replace("\\", "/").split("/")[-1]
    if "__" in n:
        crop, rest = n.split("__", 1)
        return f"{crop}:{rest}"
    return n


def _build_model(arch: str, num_classes: int):
    arch = (arch or "").lower().strip()
    if arch == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model
    if arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model
    raise ValueError(f"Unsupported arch in checkpoint: {arch}")


class DLClassifier:
    def __init__(self, weights_path: Optional[str] = None):
        env = os.environ.get("AGRI_CLS_WEIGHTS")
        if weights_path:
            resolved = Path(weights_path)
        elif env:
            resolved = Path(env)
        elif DEFAULT_WEIGHTS_V4.exists():
            resolved = DEFAULT_WEIGHTS_V4
        elif DEFAULT_WEIGHTS_V3.exists():
            resolved = DEFAULT_WEIGHTS_V3
        elif DEFAULT_WEIGHTS_V2.exists():
            resolved = DEFAULT_WEIGHTS_V2
        elif DEFAULT_WEIGHTS_V1.exists():
            resolved = DEFAULT_WEIGHTS_V1
        else:
            resolved = DEFAULT_WEIGHTS_V4
        self.weights_path = resolved
        self.device = None
        self.model = None
        self.class_names: List[str] = []
        self.arch: Optional[str] = None
        self.img_size: int = 224
        self.temperature: float = 1.0
        self.calibrated: bool = False
        self.error: Optional[str] = None
        self._loaded = False
        self._load()

    @property
    def model_version(self) -> str:
        if self._loaded:
            return f"dl-cls:{self.arch}:{self.weights_path.name}"
        return "dl-cls:unavailable"

    def available(self) -> bool:
        return bool(self._loaded and self.model is not None and self.class_names)

    def _load(self) -> None:
        if torch is None or models is None or Image is None:
            self.error = "torch/torchvision/PIL not available"
            print(f"[AGRI_CLS_UNAVAILABLE] {self.error} (attempted={self.weights_path})", flush=True)
            return
        if not self.weights_path.exists():
            self.error = f"weights not found: {self.weights_path}"
            print(f"[AGRI_CLS_UNAVAILABLE] {self.error}", flush=True)
            return
        try:
            ckpt = torch.load(str(self.weights_path), map_location="cpu")
            arch = str(ckpt.get("arch") or "").strip().lower()
            class_names = ckpt.get("class_names") or []
            if not arch or not class_names:
                raise ValueError("checkpoint missing arch/class_names")
            class_names = [_normalize_class_name(c) for c in class_names]
            model = _build_model(arch, len(class_names))
            state = ckpt.get("state_dict") or ckpt
            model.load_state_dict(state, strict=True)
            model.eval()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            # Optional post-hoc temperature scaling (v4+). Backward compatible: default 1.0.
            temp_raw = ckpt.get("temperature", 1.0)
            try:
                temp = float(temp_raw)
            except Exception:
                temp = 1.0
            if not (temp > 0.0) or temp != temp:  # invalid, non-positive, or NaN
                temp = 1.0
            self.model = model
            self.device = device
            self.class_names = class_names
            self.arch = arch
            self.img_size = int(ckpt.get("img_size") or 224)
            self.temperature = temp
            self.calibrated = bool("temperature" in ckpt and temp > 0.0)
            self._loaded = True
            self.error = None
            print(
                f"[AGRI_CLS_LOADED] weights={self.weights_path.name} path={self.weights_path} "
                f"arch={self.arch} classes={len(self.class_names)} img_size={self.img_size} "
                f"temperature={self.temperature:.4f} calibrated={self.calibrated} device={self.device}",
                flush=True,
            )
        except Exception as e:
            self.model = None
            self.class_names = []
            self._loaded = False
            self.error = f"failed to load weights: {e}"
            print(f"[AGRI_CLS_UNAVAILABLE] {self.error} (attempted={self.weights_path})", flush=True)

    def _transform(self):
        return transforms.Compose([
            transforms.Resize(int(self.img_size * 1.15)),
            transforms.CenterCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def predict(self, image_path: str, crop_hint: Optional[str] = None, top_k: int = 3) -> Dict[str, Any]:
        """Return top-k predictions. Raises if unavailable."""
        if not self.available():
            raise RuntimeError(self.error or "DL classifier unavailable")
        if torch is None:
            raise RuntimeError(self.error or "torch not available")
        img = Image.open(image_path).convert("RGB")
        x = self._transform()(img).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(x)
            temp = float(self.temperature) if float(self.temperature) > 0.0 else 1.0
            probs = torch.softmax(logits / temp, dim=1)[0]
            k = max(1, min(int(top_k), probs.numel()))
            vals, idxs = torch.topk(probs, k=k)
        preds: List[Dict[str, Any]] = []
        for p, i in zip(vals.detach().cpu().tolist(), idxs.detach().cpu().tolist()):
            cid = self.class_names[int(i)]
            preds.append({
                "condition_id": cid,
                "condition_name": cid.split(":", 1)[1].replace("_", " ") if ":" in cid else cid.replace("_", " "),
                "confidence": round(float(p), 6),
            })

        # Optional crop filter/rerank hint: search ALL class probabilities (not just global top-k)
        # so phone-camera domain bias toward one crop never hides valid predictions for another crop.
        hint = (crop_hint or "").strip().lower()
        all_for_hint: List[Dict[str, Any]] = []
        if hint:
            hint_idxs = [i for i, name in enumerate(self.class_names) if name.lower().startswith(hint + ":")]
            if hint_idxs:
                sub_probs = probs[hint_idxs]
                sub_probs = sub_probs / sub_probs.sum().clamp_min(1e-8)
                sub_k = max(1, min(int(top_k), sub_probs.numel()))
                s_vals, s_pos = torch.topk(sub_probs, k=sub_k)
                for p, pos in zip(s_vals.detach().cpu().tolist(), s_pos.detach().cpu().tolist()):
                    cid = self.class_names[hint_idxs[int(pos)]]
                    all_for_hint.append({
                        "condition_id": cid,
                        "condition_name": cid.split(":", 1)[1].replace("_", " ") if ":" in cid else cid.replace("_", " "),
                        "confidence": round(float(p), 6),
                    })
        filtered = all_for_hint
        top = filtered[0] if filtered else (preds[0] if preds else None)
        return {
            "available": True,
            "model_version": self.model_version,
            "arch": self.arch,
            "device": str(self.device),
            "weights_path": str(self.weights_path),
            "temperature": float(self.temperature),
            "calibrated": bool(self.calibrated),
            "top_predictions": preds,
            "top_for_crop_hint": filtered[:top_k],
            "selected": top,
        }
