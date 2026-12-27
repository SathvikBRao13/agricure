"""Stage 1: focal crop + plant-part detection/segmentation.

Uses YOLO/Ultralytics when weights are available; otherwise returns a safe
fallback so the API and app remain usable in pilot/demo mode.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

try:
    from ultralytics import YOLO  # type: ignore
except Exception:  # pragma: no cover
    YOLO = None

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None
    np = None


CROP_LABELS = ["arecanut", "coconut", "black_pepper", "banana"]
PART_LABELS = [
    "leaf", "frond", "nut", "bunch", "crown", "spindle", "trunk", "stem",
    "base", "root", "inflorescence", "vine", "berry", "spike", "node",
    "shoot", "pseudostem", "fruit", "rhizome", "leaflet",
]


@dataclass
class DetectionResult:
    crop: str
    crop_conf: float
    part: str
    part_conf: float
    box: List[int]  # x,y,w,h in pixels
    mask_available: bool
    model_version: str
    notes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "crop": self.crop,
            "crop_conf": round(self.crop_conf, 4),
            "part": self.part,
            "part_conf": round(self.part_conf, 4),
            "box": self.box,
            "mask_available": self.mask_available,
            "model_version": self.model_version,
            "notes": self.notes,
        }


class CropPartDetector:
    def __init__(self, weights_path: Optional[str] = None):
        self.weights_path = weights_path
        self.model = None
        self.model_version = "fallback-rules-v1"
        if weights_path and YOLO is not None:
            try:
                self.model = YOLO(weights_path)
                self.model_version = f"yolo:{weights_path}"
            except Exception:
                self.model = None
                self.model_version = "fallback-rules-v1"

    def detect(self, image_path: str, crop_hint: Optional[str] = None, part_hint: Optional[str] = None) -> DetectionResult:
        if self.model is not None:
            return self._detect_yolo(image_path, crop_hint, part_hint)
        return self._detect_fallback(image_path, crop_hint, part_hint)

    def _detect_yolo(self, image_path: str, crop_hint: Optional[str], part_hint: Optional[str]) -> DetectionResult:
        # MVP: generic YOLO inference hook; real deployment needs crop/part-trained weights.
        try:
            results = self.model(image_path, verbose=False)
            r = results[0]
            names = getattr(r, "names", {}) or {}
            if getattr(r, "boxes", None) is not None and len(r.boxes) > 0:
                # pick highest-conf box
                confs = r.boxes.conf.tolist()
                idx = max(range(len(confs)), key=lambda i: confs[i])
                xyxy = r.boxes.xyxy[idx].tolist()
                x1, y1, x2, y2 = [int(v) for v in xyxy]
                cls = int(r.boxes.cls[idx].item())
                label = str(names.get(cls, crop_hint or "unknown")).lower()
                hint = (crop_hint or "").lower().strip() or None
                crop = label if label in CROP_LABELS else (hint if hint in CROP_LABELS else "unknown")
                return DetectionResult(
                    crop=crop,
                    crop_conf=float(confs[idx]),
                    part=part_hint or "leaf",
                    part_conf=0.5,
                    box=[x1, y1, max(1, x2 - x1), max(1, y2 - y1)],
                    mask_available=getattr(r, "masks", None) is not None,
                    model_version=self.model_version,
                    notes=["YOLO inference used; label mapping requires trained crop/part weights."],
                )
        except Exception as e:
            return self._detect_fallback(image_path, crop_hint, part_hint, extra_note=f"YOLO error fallback: {e}")
        return self._detect_fallback(image_path, crop_hint, part_hint, extra_note="YOLO returned no boxes.")

    def _detect_fallback(self, image_path: str, crop_hint: Optional[str], part_hint: Optional[str], extra_note: Optional[str] = None) -> DetectionResult:
        hint = (crop_hint or "").lower().strip()
        if hint:
            crop = hint if hint in CROP_LABELS else "unknown"
            crop_conf = 0.55 if crop in CROP_LABELS else 0.0
        else:
            crop = "unknown"
            crop_conf = 0.0
        p_hint = (part_hint or "").lower().strip()
        if p_hint:
            part = p_hint if p_hint in PART_LABELS else "leaf"
            part_conf = 0.55 if part in PART_LABELS else 0.0
        else:
            part = "leaf"
            part_conf = 0.0
        box = [0, 0, 0, 0]
        notes = ["Fallback mode: no trained detector weights. Using user hint/center-focus assumption."]
        if not hint:
            notes.append("No crop hint provided; crop left unknown (no arecanut default).")
        if extra_note:
            notes.append(extra_note)
        if cv2 is not None:
            img = cv2.imread(image_path)
            if img is not None:
                h, w = img.shape[:2]
                # center focus box (60%)
                bw, bh = int(w * 0.6), int(h * 0.6)
                x, y = int((w - bw) / 2), int((h - bh) / 2)
                box = [x, y, bw, bh]
                notes.append("Center focus box generated from image size.")
        return DetectionResult(
            crop=crop,
            crop_conf=crop_conf,
            part=part,
            part_conf=part_conf,
            box=box,
            mask_available=False,
            model_version=self.model_version,
            notes=notes,
        )