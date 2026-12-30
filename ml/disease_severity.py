"""Stage 2: disease/pest/nutrient classification + severity/texture estimation.

MVP uses OpenCV/NumPy heuristics for severity + knowledge-graph candidate ranking.
Model hook points are ready for trained classifiers/segmenters.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import math

try:
    import cv2  # type: ignore
    import numpy as np  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None
    np = None


@dataclass
class SeverityResult:
    condition_id: str
    condition_name: str
    confidence: float
    severity: str
    affected_area_pct: float
    yellowing_pct: float
    lesion_pct: float
    texture_notes: List[str]
    alternatives: List[Dict[str, Any]]
    model_version: str
    top_candidates: List[Dict[str, Any]] = field(default_factory=list)
    model_mode: str = "heuristic-cv-no-weights"
    visual_evidence: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "condition_name": self.condition_name,
            "confidence": round(self.confidence, 4),
            "severity": self.severity,
            "affected_area_pct": round(self.affected_area_pct, 2),
            "yellowing_pct": round(self.yellowing_pct, 2),
            "lesion_pct": round(self.lesion_pct, 2),
            "texture_notes": self.texture_notes,
            "alternatives": self.alternatives,
            "model_version": self.model_version,
            "top_candidates": self.top_candidates,
            "model_mode": self.model_mode,
            "visual_evidence": self.visual_evidence,
        }


def _severity_from_pct(pct: float) -> str:
    if pct < 1.0:
        return "healthy_or_unclear"
    if pct < 10.0:
        return "mild"
    if pct < 30.0:
        return "moderate"
    return "severe"


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def check_is_plant(image_path: str, box: Optional[List[int]] = None) -> Dict[str, Any]:
    """Strict plant-presence gate. Rejects screenshots/documents/objects before disease diagnosis."""
    result = {
        "is_plant": False,
        "plant_color_ratio": 0.0,
        "neutral_bg_ratio": 0.0,
        "reason": "OpenCV/NumPy unavailable; cannot verify plant presence.",
        "model_mode": "heuristic-cv-no-weights",
    }
    if cv2 is None or np is None:
        return result
    img = cv2.imread(image_path)
    if img is None:
        result["reason"] = "Image unreadable; cannot verify plant presence."
        return result

    h, w = img.shape[:2]
    if box and len(box) == 4 and box[2] > 10 and box[3] > 10:
        x, y, bw, bh = [int(v) for v in box]
        x = max(0, min(x, w - 1)); y = max(0, min(y, h - 1))
        bw = max(1, min(bw, w - x)); bh = max(1, min(bh, h - y))
        roi = img[y:y+bh, x:x+bw]
    else:
        bw, bh = int(w * 0.6), int(h * 0.6)
        x, y = max(0, int((w - bw) / 2)), max(0, int((h - bh) / 2))
        roi = img[y:y+bh, x:x+bw]
    if roi.size == 0:
        roi = img

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total = float(roi.shape[0] * roi.shape[1]) or 1.0
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    hch = hsv[:, :, 0]

    # Organic plant pixels: green/yellow-green/yellow/olive/earthy-brown (handles shade/indoor camera)
    sat_ok = s >= 20
    green = ((hch >= 25) & (hch <= 98) & sat_ok & (v >= 15) & (v <= 255))
    yellow_olive = ((hch >= 12) & (hch < 35) & sat_ok & (v >= 15) & (v <= 255))
    # Brown bark/nut/stem/soil-on-root: include low-sat warm browns common in phone photos.
    earthy_brown = (((hch >= 0) & (hch < 28)) | (hch >= 150)) & (s >= 14) & (v >= 10) & (v <= 235)
    # some dark-green plant tissue
    dark_green = ((hch >= 25) & (hch <= 100) & (s >= 10) & (s < 22) & (v >= 12) & (v <= 185))
    plant_mask = green | yellow_olive | earthy_brown | dark_green
    plant_color_ratio = float(np.count_nonzero(plant_mask)) / total

    # Neutral background: light low-saturation white/grey (screenshots, paper, walls, text bg).
    # Dark low-sat pixels are ambiguous (dark bark/shadows) and are NOT counted as neutral bg.
    # Very dark pixels (V < 35) are never counted as neutral background.
    neutral_bg = (s < 28) & (v >= 45)
    neutral_bg_ratio = float(np.count_nonzero(neutral_bg)) / total
    dark_ambiguous_ratio = float(np.count_nonzero((s < 28) & (v < 45))) / total

    # Plant-like hue presence includes greens/yellows AND brown/earthy hues.
    plant_hue_presence = float(np.count_nonzero((((hch >= 8) & (hch <= 110)) | (hch >= 150) | (hch <= 28)) & (s >= 14) & (v >= 10))) / total

    is_plant = True
    reason = "Plant-like colors detected."
    # Reject screenshots/documents/plain walls where light neutral background dominates AND plant evidence is weak.
    if neutral_bg_ratio > 0.85 and plant_color_ratio < 0.08 and plant_hue_presence < 0.10:
        is_plant = False
        reason = (
            f"Mostly neutral/white/grey background (neutral_bg_ratio={neutral_bg_ratio:.3f} > 0.85, "
            f"plant_color_ratio={plant_color_ratio:.3f} < 0.08, plant_hue_presence={plant_hue_presence:.3f} < 0.10); likely screenshot/document/object."
        )
    # Reject when both plant colors and hue presence are very low with dominant light-neutral background.
    elif plant_color_ratio < 0.04 and plant_hue_presence < 0.06 and neutral_bg_ratio > 0.85:
        is_plant = False
        reason = (
            f"No plant foliage/fruit/bark detected (plant_color_ratio={plant_color_ratio:.3f} < 0.04, "
            f"plant_hue_presence={plant_hue_presence:.3f} < 0.06, neutral_bg_ratio={neutral_bg_ratio:.3f} > 0.85, dark_ambiguous_ratio={dark_ambiguous_ratio:.3f})."
        )

    result.update({
        "is_plant": is_plant,
        "plant_color_ratio": round(plant_color_ratio, 4),
        "neutral_bg_ratio": round(neutral_bg_ratio, 4),
        "dark_ambiguous_ratio": round(dark_ambiguous_ratio, 4),
        "plant_hue_presence": round(plant_hue_presence, 4),
        "reason": reason,
        "model_mode": "heuristic-cv-no-weights",
    })
    print(
        f"[PLANT_GATE] gate=hsv is_plant={is_plant} plant_color_ratio={plant_color_ratio:.4f} "
        f"neutral_bg_ratio={neutral_bg_ratio:.4f} dark_ambiguous_ratio={dark_ambiguous_ratio:.4f} "
        f"plant_hue_presence={plant_hue_presence:.4f} reason={reason}",
        flush=True,
    )
    return result


def extract_visual_features(image_path: str, box: Optional[List[int]] = None) -> Dict[str, Any]:
    """Compute HSV/texture symptom features on the cropped focus region."""
    base = {
        "healthy_green_ratio": 0.0,
        "yellow_chlorosis_ratio": 0.0,
        "brown_necrosis_ratio": 0.0,
        "dark_rot_ratio": 0.0,
        "white_fungal_ratio": 0.0,
        "rust_orange_ratio": 0.0,
        "lesion_count": 0,
        "mean_spot_area": 0.0,
        "edge_roughness": 0.0,
        "affected_area_pct": 0.0,
        "yellowing_pct": 0.0,
        "lesion_pct": 0.0,
        "texture_notes": [],
        "model_version": "cv-heuristic-v2",
        "model_mode": "heuristic-cv-no-weights",
    }
    if cv2 is None or np is None:
        base["texture_notes"] = ["OpenCV/NumPy unavailable; heuristic CV disabled."]
        base["model_version"] = "fallback-no-cv"
        return base
    img = cv2.imread(image_path)
    if img is None:
        base["texture_notes"] = ["Image unreadable; heuristic CV disabled."]
        base["model_version"] = "fallback-unreadable"
        return base

    h, w = img.shape[:2]
    if box and len(box) == 4 and box[2] > 10 and box[3] > 10:
        x, y, bw, bh = [int(v) for v in box]
        x = max(0, min(x, w - 1)); y = max(0, min(y, h - 1))
        bw = max(1, min(bw, w - x)); bh = max(1, min(bh, h - y))
        roi = img[y:y+bh, x:x+bw]
    else:
        bw, bh = int(w * 0.6), int(h * 0.6)
        x, y = max(0, int((w - bw) / 2)), max(0, int((h - bh) / 2))
        roi = img[y:y+bh, x:x+bw]
    if roi.size == 0:
        roi = img

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total = float(roi.shape[0] * roi.shape[1]) or 1.0

    # Color masks (HSV: H 0-180, S 0-255, V 0-255)
    healthy_green = cv2.inRange(hsv, (30, 25, 25), (95, 255, 255))
    yellow = cv2.inRange(hsv, (14, 30, 40), (38, 255, 255))
    # brown/necrotic (tan to dark brown)
    brown = cv2.inRange(hsv, (5, 25, 15), (25, 255, 200))
    # dark rot / water-soaked / severe necrosis (very low value)
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, 55))
    # white fungal/mycelial/powdery patches
    white = cv2.inRange(hsv, (0, 0, 170), (180, 55, 255))
    # rust/orange mite stippling / rust pustules
    rust = cv2.inRange(hsv, (3, 50, 50), (18, 255, 255))

    # Remove very-dark pixels from brown to avoid double counting; keep dark as rot signal
    brown_only = cv2.bitwise_and(brown, cv2.bitwise_not(dark))
    rust_only = cv2.bitwise_and(rust, cv2.bitwise_not(dark))
    # yellow should not count greenish-yellow overlap excessively
    yellow_only = cv2.bitwise_and(yellow, cv2.bitwise_not(healthy_green))

    healthy_green_ratio = _safe_div(np.count_nonzero(healthy_green), total)
    yellow_chlorosis_ratio = _safe_div(np.count_nonzero(yellow_only), total)
    brown_necrosis_ratio = _safe_div(np.count_nonzero(brown_only), total)
    dark_rot_ratio = _safe_div(np.count_nonzero(dark), total)
    white_fungal_ratio = _safe_div(np.count_nonzero(white), total)
    rust_orange_ratio = _safe_div(np.count_nonzero(rust_only), total)

    # Lesion mask: diseased spots/necrosis/rot clusters (exclude diffuse yellow-only)
    lesion_mask = cv2.bitwise_or(brown_only, dark)
    lesion_mask = cv2.bitwise_or(lesion_mask, rust_only)
    lesion_mask = cv2.bitwise_or(lesion_mask, white)
    # clean noise
    kernel = np.ones((3, 3), np.uint8)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    lesion_mask = cv2.morphologyEx(lesion_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((lesion_mask > 0).astype(np.uint8), connectivity=8)
    # ignore background label 0
    spot_areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels) if int(stats[i, cv2.CC_STAT_AREA]) >= 20]
    lesion_count = len(spot_areas)
    mean_spot_area = float(sum(spot_areas) / len(spot_areas)) if spot_areas else 0.0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    edge_roughness = float(lap.var())

    lesion_pct = _safe_div(np.count_nonzero(lesion_mask), total) * 100.0
    yellow_pct = yellow_chlorosis_ratio * 100.0
    affected_area_pct = min(100.0, yellow_pct * 0.55 + lesion_pct * 0.95 + white_fungal_ratio * 100.0 * 0.4)

    notes: List[str] = []
    if healthy_green_ratio >= 0.45:
        notes.append(f"healthy green tissue dominant ({healthy_green_ratio*100:.1f}%)")
    if yellow_chlorosis_ratio >= 0.08:
        notes.append(f"yellowing/chlorosis signal ({yellow_chlorosis_ratio*100:.1f}%)")
    if dark_rot_ratio >= 0.05:
        notes.append(f"dark/water-soaked rot signal ({dark_rot_ratio*100:.1f}%)")
    if brown_necrosis_ratio >= 0.05:
        notes.append(f"brown necrotic spotting ({brown_necrosis_ratio*100:.1f}%)")
    if white_fungal_ratio >= 0.02:
        notes.append(f"white fungal/mycelial-like patches ({white_fungal_ratio*100:.1f}%)")
    if rust_orange_ratio >= 0.03:
        notes.append(f"rust/orange stippling ({rust_orange_ratio*100:.1f}%)")
    if lesion_count > 0:
        notes.append(f"lesion clusters: {lesion_count} (mean area {mean_spot_area:.0f}px)")
    notes.append(f"edge roughness (Laplacian var): {edge_roughness:.1f}")
    if not notes:
        notes.append("no strong visual symptom signal in focus area")

    return {
        "healthy_green_ratio": healthy_green_ratio,
        "yellow_chlorosis_ratio": yellow_chlorosis_ratio,
        "brown_necrosis_ratio": brown_necrosis_ratio,
        "dark_rot_ratio": dark_rot_ratio,
        "white_fungal_ratio": white_fungal_ratio,
        "rust_orange_ratio": rust_orange_ratio,
        "lesion_count": lesion_count,
        "mean_spot_area": mean_spot_area,
        "edge_roughness": edge_roughness,
        "affected_area_pct": affected_area_pct,
        "yellowing_pct": yellow_pct,
        "lesion_pct": lesion_pct,
        "texture_notes": notes,
        "model_version": "cv-heuristic-v2",
        "model_mode": "heuristic-cv-no-weights",
    }


# Backward-compat name used by recovery_compare
def estimate_symptom_metrics(image_path: str, box: Optional[List[int]] = None) -> Dict[str, Any]:
    f = extract_visual_features(image_path, box)
    # keep legacy keys expected by old callers
    return {
        "affected_area_pct": f["affected_area_pct"],
        "yellowing_pct": f["yellowing_pct"],
        "lesion_pct": f["lesion_pct"],
        "texture_notes": f["texture_notes"],
        "model_version": f["model_version"],
        "features": f,
    }


def _text_blob(condition: Dict[str, Any]) -> str:
    parts = [
        str(condition.get("id", "")),
        str(condition.get("name", "")),
        str(condition.get("type", "")),
        str(condition.get("causal_group", "")),
        str(condition.get("pathogen", "")),
        " ".join(condition.get("symptoms", []) or []),
        " ".join(condition.get("affected_parts", []) or []),
    ]
    return " ".join(parts).lower()


def _has_any(blob: str, *words: str) -> bool:
    return any(w in blob for w in words)


def _is_healthy(features: Dict[str, Any]) -> Tuple[bool, List[str]]:
    hg = features["healthy_green_ratio"]
    y = features["yellow_chlorosis_ratio"]
    b = features["brown_necrosis_ratio"]
    d = features["dark_rot_ratio"]
    w = features["white_fungal_ratio"]
    r = features["rust_orange_ratio"]
    lesions = features["lesion_count"]
    reasons = []
    healthy = (
        hg >= 0.45 and
        y <= 0.12 and
        b <= 0.08 and
        d <= 0.08 and
        w <= 0.03 and
        r <= 0.05 and
        lesions <= 3
    )
    # also catch very green image with minimal symptoms
    if not healthy and hg >= 0.60 and (y + b + d + r) <= 0.15 and lesions <= 4:
        healthy = True
    if healthy:
        reasons.append(f"dominant healthy green ({hg*100:.1f}%)")
        reasons.append(f"low disease signals (yellow {y*100:.1f}%, brown {b*100:.1f}%, dark {d*100:.1f}%, lesions {lesions})")
    return healthy, reasons


def _score_condition(condition: Dict[str, Any], features: Dict[str, Any]) -> Tuple[float, List[str]]:
    blob = _text_blob(condition)
    cg = str(condition.get("causal_group") or condition.get("type") or "").lower()
    hg = features["healthy_green_ratio"]
    y = features["yellow_chlorosis_ratio"]
    b = features["brown_necrosis_ratio"]
    d = features["dark_rot_ratio"]
    wf = features["white_fungal_ratio"]
    rust = features["rust_orange_ratio"]
    lesions = float(features["lesion_count"])
    spot_area = float(features["mean_spot_area"])
    edge = float(features["edge_roughness"])

    score = 0.05  # tiny floor
    reasons: List[str] = []

    # --- Dark rot / water-soaked fungal diseases (Phytophthora, bud/fruit rot, quick wilt) ---
    is_rot = _has_any(blob, "water-soaked", "water soaked", "bud rot", "fruit rot", "foot rot", "root rot", "crown rot", "collar rot", "stem rot", "basal stem rot", "quick wilt", "mahali", "koleroga", "anabe", "wilt", "rot ")
    if is_rot or cg in ("fungal", "oomycete"):
        rot_signal = d * 2.6 + b * 1.0 + wf * 1.2
        if is_rot:
            rot_signal += d * 1.8 + max(0.0, b - 0.03) * 0.6
        if _has_any(blob, "water-soaked", "water soaked", "quick wilt", "mahali", "fruit rot", "bud rot", "moko", "bacterial wilt"):
            rot_signal += max(0.0, d - 0.03) * 3.8
        if _has_any(blob, "white mycel", "fungal growth"):
            rot_signal += wf * 2.0
        if rot_signal > 0.05:
            score += rot_signal
            if d >= 0.05 or b >= 0.05:
                reasons.append(f"dark/brown rot/water-soaked signal ({d*100:.1f}% dark, {b*100:.1f}% brown)")

    # --- Yellowing / chlorosis / phytoplasma / viral / nutrient deficiency ---
    is_yellow = _has_any(blob, "yellow", "chlorosis", "yld", "mosaic", "stunt", "bunchy", "nutrient", "deficiency", "nitrogen", "potassium", "magnesium", "boron", "iron")
    if is_yellow or cg in ("phytoplasma", "viral", "nutrient", "deficiency"):
        yellow_signal = y * 3.2 + max(0.0, hg) * 0.1
        # uniform yellowing (high yellow, low lesions) favors nutrient deficiency / systemic yellowing
        uniformity = max(0.0, y - (b + d + rust) * 0.8)
        if _has_any(blob, "nutrient", "deficiency", "nitrogen", "potassium", "magnesium", "boron", "iron"):
            yellow_signal += uniformity * 2.2
            if lesions <= 3:
                yellow_signal += 0.25
            if y >= 0.10:
                reasons.append(f"uniform yellow/chlorosis matches deficiency ({y*100:.1f}% yellow, {int(lesions)} lesions)")
        if _has_any(blob, "yellow leaf disease", "phytoplasma", "yld", "mosaic", "bunchy", "stunt", "virus"):
            yellow_signal += y * 1.4 + uniformity * 0.6
            if y >= 0.10:
                reasons.append(f"yellowing pattern matches systemic disease ({y*100:.1f}% yellow)")
        if yellow_signal > 0.05:
            score += yellow_signal
            if not reasons and y >= 0.08:
                reasons.append(f"yellowing signal ({y*100:.1f}%)")

    # --- Leaf spots / blotch / anthracnose / sigatoka / cercospora ---
    is_spot = _has_any(blob, "spot", "blotch", "sigatoka", "anthracnose", "cercospora", "leaf spot", "speck", "blast", "blight")
    if is_spot:
        spot_signal = b * 2.4 + d * 0.6 + min(lesions, 60.0) * 0.01 + min(spot_area, 2000.0) / 4000.0
        if lesions >= 3:
            spot_signal += 0.35
        if 3 <= lesions <= 120 and b >= 0.04:
            spot_signal += 0.35
            reasons.append(f"spotted/necrotic pattern ({int(lesions)} lesions, {b*100:.1f}% brown)")
        if _has_any(blob, "sigatoka", "streak") and y >= 0.05 and b >= 0.03:
            spot_signal += 0.2
        score += spot_signal

    # --- Rust / mite / orange stippling ---
    is_rust_mite = _has_any(blob, "rust", "mite", "stippl", "bronzing", "orange")
    if is_rust_mite:
        mite_signal = rust * 4.0 + min(lesions, 120.0) * 0.006
        if rust >= 0.03:
            mite_signal += 0.3
            reasons.append(f"rust/orange stippling matches ({rust*100:.1f}%)")
        score += mite_signal

    # --- White fungal / powdery / mealybug cottony ---
    is_white = _has_any(blob, "powdery", "mildew", "mealy", "white", "cottony")
    if is_white:
        white_signal = wf * 4.5
        if wf >= 0.02:
            white_signal += 0.25
            reasons.append(f"white patch signal ({wf*100:.1f}%)")
        score += white_signal

    # --- Pest/cut/chewing (weak visual heuristic; use edge roughness as minor cue) ---
    is_pest = _has_any(blob, "beetle", "borer", "caterpillar", "chew", "hole", "cut", "insect", "pest", "mite", "thrips")
    if is_pest:
        score += min(edge, 3000.0) / 12000.0 * 0.15
        if rust >= 0.03 and _has_any(blob, "mite", "thrips"):
            score += 0.15

    # Penalize mismatches
    if (cg in ("nutrient", "deficiency") or _has_any(blob, "deficiency")) and (d > 0.20 or (b > 0.18 and lesions > 20)):
        score *= 0.45
    if is_rot and y > 0.30 and d < 0.06 and b < 0.06:
        score *= 0.35
    if is_yellow and d > 0.25 and y < 0.10:
        score *= 0.35
    if is_spot and lesions < 2 and b < 0.04 and d < 0.04:
        score *= 0.55
    # if image is very healthy, suppress all disease scores
    if hg >= 0.60 and (y + b + d + rust + wf) < 0.12:
        score *= 0.2

    return max(0.0, float(score)), reasons

def diagnose_from_candidates(candidates: List[Dict[str, Any]], image_path: str, box: Optional[List[int]] = None,
                             vision_priors: Optional[Dict[str, float]] = None) -> SeverityResult:
    """Score ALL candidates using real CV features; return top candidates + honest confidence.

    When no trained model weights are present, this uses calibrated heuristic CV only.
    It explicitly detects Healthy when green tissue dominates and symptom signals are minimal.
    """
    features = extract_visual_features(image_path, box)
    notes = list(features.get("texture_notes") or [])
    model_version = str(features.get("model_version") or "cv-heuristic-v2")
    model_mode = str(features.get("model_mode") or "heuristic-cv-no-weights")

    # No candidates: still report healthy/diseased signal honestly
    healthy, healthy_reasons = _is_healthy(features)
    safe_area = float(features["affected_area_pct"])
    if model_mode != "trained-dl":
        safe_area = min(safe_area, 95.0)
    if not candidates:
        if healthy:
            return SeverityResult(
                condition_id="healthy",
                condition_name="Healthy / no obvious disease",
                confidence=0.72,
                severity="healthy",
                affected_area_pct=safe_area,
                yellowing_pct=features["yellowing_pct"],
                lesion_pct=features["lesion_pct"],
                texture_notes=notes + ["No crop/part candidates matched knowledge graph."],
                alternatives=[],
                model_version=model_version,
                top_candidates=[{"condition_id": "healthy", "condition_name": "Healthy / no obvious disease", "confidence": 0.72, "reasons": healthy_reasons}],
                model_mode=model_mode,
                visual_evidence=healthy_reasons,
            )
        return SeverityResult(
            condition_id="unknown",
            condition_name="Unknown / needs review",
            confidence=0.0,
            severity=_severity_from_pct(safe_area),
            affected_area_pct=safe_area,
            yellowing_pct=features["yellowing_pct"],
            lesion_pct=features["lesion_pct"],
            texture_notes=notes + ["No crop/part candidates matched knowledge graph."],
            alternatives=[],
            model_version=model_version,
            top_candidates=[],
            model_mode=model_mode,
            visual_evidence=[],
        )

    scored: List[Dict[str, Any]] = []
    for c in candidates:
        raw_score, reasons = _score_condition(c, features)
        prior = float((vision_priors or {}).get(c.get("id"), 0.0))
        # vision_priors are treated as soft priors (e.g. context fusion) not absolute truth
        combined = raw_score + (prior * 0.35)
        scored.append({
            "condition_id": c.get("id"),
            "condition_name": c.get("name"),
            "raw_score": raw_score,
            "prior": prior,
            "score": combined,
            "reasons": reasons,
            "causal_group": c.get("causal_group") or c.get("type"),
        })

    # Sort by score desc, then deterministic id
    scored.sort(key=lambda x: (-x["score"], str(x["condition_id"])))

    # Healthy override / injection
    if healthy:
        healthy_entry = {
            "condition_id": f"{candidates[0].get('id','crop').split(':')[0]}:healthy" if candidates else "healthy",
            "condition_name": "Healthy / no obvious disease",
            "raw_score": 1.5,
            "prior": 0.0,
            "score": 1.5 + max(0.0, features["healthy_green_ratio"] - 0.4),
            "reasons": healthy_reasons,
            "causal_group": "healthy",
        }
        # If healthy is clearly better than top disease, put it on top
        top_disease_score = scored[0]["score"] if scored else 0.0
        if healthy_entry["score"] >= top_disease_score * 0.85:
            scored.insert(0, healthy_entry)
        else:
            scored.append(healthy_entry)
            scored.sort(key=lambda x: (-x["score"], str(x["condition_id"])))

    # Normalize to probabilities (softmax-like but stable)
    max_s = max((s["score"] for s in scored), default=1.0)
    exps = [math.exp(min(8.0, max(-8.0, (s["score"] - max_s) * 2.2))) for s in scored]
    total = sum(exps) or 1.0
    top_candidates: List[Dict[str, Any]] = []
    for s, e in zip(scored, exps):
        conf = float(e / total)
        top_candidates.append({
            "condition_id": s["condition_id"],
            "condition_name": s["condition_name"],
            "confidence": round(conf, 4),
            "raw_score": round(float(s["score"]), 4),
            "reasons": s.get("reasons", [])[:4],
        })

    # Keep distinct top 3
    top3 = top_candidates[:3]
    top = top3[0]
    second_conf = top3[1]["confidence"] if len(top3) > 1 else 0.0
    margin = top["confidence"] - second_conf

    # Honest confidence calibration for heuristic mode
    confidence = float(top["confidence"])
    if model_mode != "trained-dl":
        # cap overconfident heuristic/fallback claims; keep uncertainty visible
        confidence = min(confidence, 0.78)
        if margin < 0.10:
            confidence = min(confidence, 0.55)
        elif margin < 0.20:
            confidence = min(confidence, 0.68)
        # but don't force fake low when evidence is clear and healthy
        if top["condition_id"].endswith(":healthy") or top["condition_id"] == "healthy":
            confidence = max(0.45, min(confidence, 0.82))
        confidence = max(0.20, confidence)
        # never present fake certainty on untrained fallback
        confidence = min(confidence, 0.60) if model_mode == "heuristic-fallback-untrained" else confidence

    # Rebuild alternatives excluding top
    alternatives = [{"condition_id": t["condition_id"], "condition_name": t["condition_name"], "conf": t["confidence"]} for t in top3[1:]]

    # Evidence for top pick
    visual_evidence = list(top.get("reasons") or [])
    if not visual_evidence:
        # give generic evidence from features
        visual_evidence = [
            f"healthy_green={features['healthy_green_ratio']*100:.1f}%",
            f"yellow={features['yellow_chlorosis_ratio']*100:.1f}%",
            f"brown={features['brown_necrosis_ratio']*100:.1f}%",
            f"dark_rot={features['dark_rot_ratio']*100:.1f}%",
            f"lesions={features['lesion_count']}",
        ]
    visual_evidence.append(f"model_mode={model_mode} (no trained weights; heuristic CV only)")
    if margin < 0.15:
        visual_evidence.append("close top candidates: use context/photo angles to disambiguate")

    is_top_healthy = top["condition_id"].endswith(":healthy") or top["condition_id"] == "healthy"
    affected_area_pct = float(features["affected_area_pct"])
    if model_mode != "trained-dl":
        # Safety: never emit fake 100%/high-certainty on heuristic/fallback outputs
        affected_area_pct = min(affected_area_pct, 95.0)
        if not is_top_healthy:
            confidence = min(confidence, 0.65)
    severity = "healthy" if is_top_healthy else _severity_from_pct(affected_area_pct)

    return SeverityResult(
        condition_id=top["condition_id"],
        condition_name=top["condition_name"],
        confidence=confidence,
        severity=severity,
        affected_area_pct=affected_area_pct,
        yellowing_pct=features["yellowing_pct"],
        lesion_pct=features["lesion_pct"],
        texture_notes=notes,
        alternatives=alternatives,
        model_version=model_version,
        top_candidates=top3,
        model_mode=model_mode,
        visual_evidence=visual_evidence,
    )
