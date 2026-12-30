"""Agri-Cure FastAPI MVP backend."""
from __future__ import annotations

import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.knowledge_graph import AgriKnowledgeGraph  # noqa: E402
from backend.db import DB_PATH, _now, fetch_one, get_conn, init_db, insert, list_by  # noqa: E402
from ml.context_fusion import fuse_with_graph, select_questions, should_ask_questions  # noqa: E402
from ml.detector_segmenter import CropPartDetector  # noqa: E402
from ml.disease_severity import check_is_plant, diagnose_from_candidates  # noqa: E402
from ml.predict_dl import DLClassifier  # noqa: E402
from ml.recovery_compare import compare_recovery  # noqa: E402
from ml.zero_shot_clip import ZeroShotCLIP  # noqa: E402
from ml.gemini_vision import GeminiVisionAnalyzer  # noqa: E402

APP_VERSION = "0.1.0-mvp"
UPLOAD_DIR = ROOT / "backend" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
SEED_PATH = ROOT / "data" / "seed_data.json"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10MB
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_CT_PREFIX = "image/"

app = FastAPI(title="Agri-Cure API", version=APP_VERSION)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

graph = AgriKnowledgeGraph()
detector = CropPartDetector(weights_path=os.environ.get("AGRI_DETECTOR_WEIGHTS"))
cls_model = DLClassifier(weights_path=os.environ.get("AGRI_CLS_WEIGHTS"))
clip_model = ZeroShotCLIP()
gemini_model = GeminiVisionAnalyzer()
SEED: Dict[str, Any] = {"conditions": [], "context_questions": [], "crops": []}
print(
    f"[AGRI_STARTUP] cls_loaded={cls_model.available()} cls_weights={cls_model.weights_path} "
    f"arch={getattr(cls_model, 'arch', None)} classes={len(getattr(cls_model, 'class_names', []) or [])} "
    f"temp={getattr(cls_model, 'temperature', None)} calibrated={getattr(cls_model, 'calibrated', None)} "
    f"model_version={cls_model.model_version} err={cls_model.error}",
    flush=True,
)


def load_seed() -> Dict[str, Any]:
    if SEED_PATH.exists():
        return json.loads(SEED_PATH.read_text(encoding="utf-8"))
    return {"conditions": [], "context_questions": [], "crops": []}


def ensure_ready() -> None:
    """Lazy init for tests/direct calls."""
    global SEED
    init_db(DB_PATH)
    if not SEED.get("conditions"):
        SEED = load_seed()


@app.on_event("startup")
def _startup() -> None:
    ensure_ready()

# ensure ready on import for direct/script usage
ensure_ready()


def _sniff_image_ext(content: bytes, fallback_name: str) -> str:
    # lightweight magic-byte sniff; fallback to filename ext
    if content.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return ".webp"
    ext = Path(fallback_name or "scan.jpg").suffix.lower() or ".jpg"
    return ext if ext in ALLOWED_IMAGE_EXTS else ".jpg"


def _save_upload(file: UploadFile) -> str:
    if file is None:
        raise HTTPException(status_code=400, detail={"code": "bad_upload", "message": "Image file is required."})
    filename = file.filename or "scan.jpg"
    ext = Path(filename).suffix.lower()
    ct = (file.content_type or "").lower().strip()
    # Read with size limit (+1 to detect oversize)
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail={"code": "bad_upload", "message": "Uploaded image is empty."})
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"code": "upload_too_large", "message": f"Image too large. Max {MAX_UPLOAD_BYTES // (1024*1024)}MB."})
    sniff_ext = _sniff_image_ext(content, filename)
    # Allow missing/opaque content types from mobile clients; trust magic bytes + decode check.
    if ct == "image/jpg":
        ct = "image/jpeg"
    allowed_cts = {"", "application/octet-stream", "image/jpeg", "image/png", "image/webp"}
    if ct not in allowed_cts:
        raise HTTPException(status_code=400, detail={"code": "bad_upload", "message": f"Unsupported content type '{ct}'. Upload a JPG/PNG/WEBP image."})
    magic_ok = (
        content.startswith(b"\xff\xd8\xff")
        or content.startswith(b"\x89PNG\r\n\x1a\n")
        or (len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WEBP")
    )
    if not magic_ok:
        raise HTTPException(status_code=400, detail={"code": "bad_upload", "message": "Unsupported image format. Use JPG/PNG/WEBP."})
    if sniff_ext not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(status_code=400, detail={"code": "bad_upload", "message": "Unsupported image format. Use JPG/PNG/WEBP."})
    # basic decodability check when cv2 is available
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
        arr = np.frombuffer(content, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail={"code": "bad_upload", "message": "Could not decode image. Please retake/upload a clear JPG/PNG photo."})
    except HTTPException:
        raise
    except Exception:
        # If cv2/numpy unavailable, allow magic-byte validated uploads.
        pass
    safe_ext = sniff_ext if sniff_ext in ALLOWED_IMAGE_EXTS else ".jpg"
    name = f"{uuid.uuid4().hex}{safe_ext}"
    path = UPLOAD_DIR / name
    path.write_bytes(content)
    return str(path)


def _clamp_focus_box(
    focus_x: Optional[float],
    focus_y: Optional[float],
    focus_w: Optional[float],
    focus_h: Optional[float],
    min_frac: float = 0.18,
) -> Optional[Dict[str, float]]:
    """Return clamped normalized focus box or None if invalid/missing."""
    vals = [focus_x, focus_y, focus_w, focus_h]
    if any(v is None for v in vals):
        return None
    try:
        x = float(focus_x)  # type: ignore[arg-type]
        y = float(focus_y)  # type: ignore[arg-type]
        w = float(focus_w)  # type: ignore[arg-type]
        h = float(focus_h)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not all(v == v and abs(v) != float("inf") for v in (x, y, w, h)):  # NaN/inf guard
        return None
    # Clamp size first, then position.
    w = max(min_frac, min(1.0, w))
    h = max(min_frac, min(1.0, h))
    x = max(0.0, min(x, 1.0 - w))
    y = max(0.0, min(y, 1.0 - h))
    # Final safety
    if w <= 0 or h <= 0:
        return None
    return {"x": x, "y": y, "w": w, "h": h}


def _crop_image_to_focus(image_path: str, focus: Dict[str, float]) -> str:
    """Crop image file to normalized focus box. Returns original path on any failure."""
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        img = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if img is None:
            return image_path
        ih, iw = img.shape[:2]
        if iw < 10 or ih < 10:
            return image_path
        # Add small padding so tight focus boxes don't cut off plant edges.
        pad = 0.08
        fx = max(0.0, float(focus["x"]) - pad * float(focus["w"]))
        fy = max(0.0, float(focus["y"]) - pad * float(focus["h"]))
        fw = min(1.0 - fx, float(focus["w"]) * (1.0 + 2 * pad))
        fh = min(1.0 - fy, float(focus["h"]) * (1.0 + 2 * pad))
        x = int(round(fx * iw))
        y = int(round(fy * ih))
        w = int(round(fw * iw))
        h = int(round(fh * ih))
        # Clamp to pixel bounds.
        x = max(0, min(x, iw - 1))
        y = max(0, min(y, ih - 1))
        w = max(1, min(w, iw - x))
        h = max(1, min(h, ih - y))
        # If crop is essentially full image, skip.
        if x == 0 and y == 0 and w >= iw - 1 and h >= ih - 1:
            return image_path
        cropped = img[y : y + h, x : x + w]
        if cropped.size == 0:
            return image_path
        ok = cv2.imwrite(image_path, cropped)
        print(f"[FOCUS_CROP] applied focus={focus} padded_box=x:{x} y:{y} w:{w} h:{h} img={iw}x{ih}", flush=True)
        return image_path if ok else image_path
    except Exception:
        # Fallback: keep full image if cropping fails.
        return image_path


def _seed_condition(condition_id: str) -> Optional[Dict[str, Any]]:
    for c in SEED.get("conditions", []):
        if c.get("id") == condition_id:
            return c
    return None


def _healthy_treatment_response(crop: str, condition_id: str) -> Dict[str, Any]:
    return {
        "crop": crop,
        "condition_id": condition_id,
        "condition_name": "Healthy / no obvious disease",
        "verification_needed": False,
        "source_orgs": [],
        "steps": [
            {
                "id": "h1",
                "category": "cultural",
                "action": "No chemical treatment needed. Maintain good field hygiene, balanced nutrition, and regular scouting.",
                "dosage_note": "No pesticide/fungicide dosage. Do not apply chemicals to a healthy plant.",
                "safety_note": "Avoid unnecessary chemical use.",
                "waiting_period_days": 0,
                "source": "General IPM guidance",
                "verification_needed": False,
            }
        ],
        "escalation": "If symptoms appear later (spots, yellowing, wilting), rescan with a clear close-up and consult local KVK/agronomist.",
        "disclaimer": "Decision support only. Healthy appearance detected; confirm in field if unsure. Never apply unverified doses.",
    }


def _non_target_treatment_response(condition_id: str) -> Dict[str, Any]:
    return {
        "crop": "other",
        "condition_id": condition_id,
        "condition_name": "Not a target crop/plant",
        "verification_needed": True,
        "source_orgs": [],
        "steps": [],
        "escalation": "This image looks like a non-target plant/tree (outside supported banana/coconut/black pepper disease classes). Scan a supported crop part, or consult local KVK/agronomist.",
        "disclaimer": "Decision support only. No disease diagnosis or chemical treatment for non-target plants. Never apply unverified doses.",
    }


def _condition_to_treatment_response(cond: Dict[str, Any]) -> Dict[str, Any]:
    steps = cond.get("treatments", [])
    source_orgs = sorted({s.get("source", "") for s in steps if s.get("source")})
    return {
        "crop": cond.get("crop_id"),
        "condition_id": cond.get("id"),
        "condition_name": cond.get("name"),
        "verification_needed": any(bool(s.get("verification_needed")) for s in steps) or bool(cond.get("verification_needed")),
        "source_orgs": source_orgs,
        "steps": steps,
        "escalation": cond.get("escalation"),
        "disclaimer": "Decision support only. Follow local agriculture officer/KVK guidance. Dosage notes marked verification_needed must be verified before use. Never apply unverified doses.",
    }


def _treatment_for_condition(condition_id: str, crop: Optional[str] = None) -> Dict[str, Any]:
    cid = (condition_id or "").strip()
    if not cid or cid == "unknown":
        return {
            "crop": crop,
            "condition_id": cid or "unknown",
            "condition_name": "Unknown / needs review",
            "verification_needed": True,
            "source_orgs": [],
            "steps": [],
            "escalation": "Could not confidently identify condition from image. Send clear close-up photos to local KVK/agronomist before any chemical use.",
            "disclaimer": "Decision support only. No treatment recommended without verified diagnosis. Never apply unverified doses.",
        }
    if cid.startswith("other:") or cid == "non_target_tree":
        return _non_target_treatment_response(cid)
    if cid.endswith(":healthy") or cid == "healthy":
        return _healthy_treatment_response(crop or (cid.split(":")[0] if ":" in cid else "unknown"), cid)
    cond = _seed_condition(cid)
    if cond:
        return _condition_to_treatment_response(cond)
    return {
        "crop": crop,
        "condition_id": cid,
        "condition_name": cid,
        "verification_needed": True,
        "source_orgs": [],
        "steps": [],
        "escalation": "Condition not found in verified DB. Escalate to KVK/agronomist.",
        "disclaimer": "Decision support only. No unverified treatment. Never apply unverified doses.",
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "agri-cure-api",
        "version": APP_VERSION,
        "cls_model_loaded": bool(cls_model.available()),
        "gemini_vision_enabled": bool(gemini_model.available()),
        "models": {
            "stage1": detector.model_version,
            "stage2_classifier": cls_model.model_version if cls_model.available() else "untrained-heuristic-fallback",
            "gemini_model": gemini_model.model_id if gemini_model.available() else None,
            "cls_weights_path": str(cls_model.weights_path),
            "cls_error": cls_model.error,
        },
    }


@app.get("/treatment/{crop}/{issue}")
def get_treatment(crop: str, issue: str) -> Dict[str, Any]:
    cid = issue if ":" in issue else f"{crop}:{issue}"
    cond = _seed_condition(cid)
    if not cond:
        # try by name/slug loose match
        for c in SEED.get("conditions", []):
            if c.get("crop_id") == crop and (c.get("id", "").endswith(":" + issue) or c.get("name", "").lower().startswith(issue.lower())):
                cond = c
                break
    if not cond:
        raise HTTPException(status_code=404, detail={"code": "not_found", "message": "Condition not found in verified DB. Escalate to KVK/agronomist."})
    return _condition_to_treatment_response(cond)


@app.post("/detect")
def detect(image: UploadFile = File(...), crop_hint: Optional[str] = Form(None), part_hint: Optional[str] = Form(None),
           gps_lat: Optional[float] = Form(None), gps_lng: Optional[float] = Form(None),
           consent_pilot: bool = Form(False), device_id: Optional[str] = Form(None),
           focus_x: Optional[float] = Form(None), focus_y: Optional[float] = Form(None),
           focus_w: Optional[float] = Form(None), focus_h: Optional[float] = Form(None),
           x_device_id: Optional[str] = Header(None)) -> Dict[str, Any]:
    device = x_device_id or device_id or "anonymous"
    scan_id = str(uuid.uuid4())
    diag_id = str(uuid.uuid4())
    image_path = _save_upload(image)
    focus = _clamp_focus_box(focus_x, focus_y, focus_w, focus_h)
    if focus is not None:
        image_path = _crop_image_to_focus(image_path, focus)
    det = detector.detect(image_path, crop_hint=crop_hint, part_hint=part_hint)
    # Use verified seed_data conditions (full DB) matching crop+part.
    known_crops = {str(c.get("crop_id", "")).lower() for c in SEED.get("conditions", [])}
    det_crop_l = (det.crop or "").lower()
    if det_crop_l and det_crop_l != "unknown" and det_crop_l in known_crops:
        all_crop = [c for c in SEED.get("conditions", []) if str(c.get("crop_id", "")).lower() == det_crop_l]
        part_l = (det.part or "").lower()
        candidates = [c for c in all_crop if part_l in [str(p).lower() for p in (c.get("affected_parts") or [])]]
        if not candidates:
            candidates = all_crop
    else:
        # No trusted crop lock (e.g. fallback/no hint): allow all verified conditions to avoid arecanut collapse.
        all_crop = list(SEED.get("conditions", []))
        candidates = list(all_crop)

    # Optional Hybrid Gemini Vision fast-path (env-gated by GEMINI_API_KEY).
    # Gemini ONLY sees/classifies; treatments ALWAYS come from verified seed_data.json.
    gem_error = None
    gem_not_plant = False
    gem_not_plant_reason = ""
    if gemini_model.available():
        allowed_ids = [str(c.get("id")) for c in SEED.get("conditions", []) if c.get("id")]
        gem = gemini_model.analyze(image_path, allowed_ids, crop_hint=crop_hint, part_hint=part_hint)
        if not gem.get("available"):
            gem_error = gem.get("error")
            print(f"[GEMINI_FALLBACK] {gem.get('error')}", flush=True)
        if gem.get("available"):
            gem_is_plant = bool(gem.get("is_plant", True))
            gem_conf = max(0.0, min(1.0, float(gem.get("confidence") or 0.0)))
            g_gate_conf = gem_conf
            gem_reason = "; ".join(str(x) for x in (gem.get("visual_evidence") or [])) or "Gemini marked image as not_a_plant"
            print(
                f"[PLANT_GATE] gate=gemini is_plant={gem_is_plant} confidence={gem_conf:.4f} "
                f"crop={gem.get('crop')} part={gem.get('part')} reason={gem_reason}",
                flush=True,
            )
            if not gem_is_plant and g_gate_conf >= 0.70:
                print(f"[PLANT_GATE] gate=gemini is_plant=False score={g_gate_conf:.3f} reason=gemini_reject", flush=True)
                conn = get_conn(DB_PATH)
                try:
                    insert(conn, "scans", {
                        "id": scan_id, "device_id": device, "image_path": image_path, "captured_at": _now(),
                        "gps_lat": gps_lat, "gps_lng": gps_lng, "crop_hint": crop_hint, "part_hint": part_hint,
                        "consent_pilot": 1 if consent_pilot else 0, "status": "not_a_plant",
                        "model_versions": json.dumps({"stage1": det.model_version, "stage2": "plant-gate-v1", "model_mode": "gemini-gate", "cls_model_loaded": cls_model.available()}),
                    })
                finally:
                    conn.close()
                return {
                    "scan_id": scan_id, "diagnosis_id": None, "status": "not_a_plant", "is_plant": False,
                    "message": "No plant detected in the focus box. Please point the camera at a leaf, nut, stem, or fruit.",
                    "reason": gem_reason, "plant_gate": {"is_plant": False, "gate": "gemini", "confidence": g_gate_conf, "reason": gem_reason},
                    "stage1": {**det.to_dict(), "crop": "unknown", "part": "unknown"}, "stage2": None,
                    "top_candidates": [], "diagnosis": None, "treatment": None, "severity": None, "confidence": 0.0,
                    "model_mode": "gemini-gate", "model_notice": "Gemini plant gate rejected image before diagnosis.",
                    "warning": "No plant detected. Diagnosis was not run.", "context_questions": [], "needs_review": False,
                    "confirm_prompt": {"en": "No plant detected. Please scan a leaf, nut, stem, or fruit.", "kn": "ಸಸ್ಯ ಕಂಡುಬಂದಿಲ್ಲ. ದಯವಿಟ್ಟು ಎಲೆ/ಕಾಯಿ/ಕಾಂಡ/ಹಣ್ಣು ಸ್ಕ್ಯಾನ್ ಮಾಡಿ.", "ml": "ചെടി കണ്ടെത്തിയില്ല. ദയവായി ഇല/കായ്/തണ്ട്/പഴം സ്കാൻ ചെയ്യുക."},
                }
            if not gem_is_plant and g_gate_conf < 0.70:
                # Low-confidence Gemini not-plant: fall through to CLIP/HSV second opinion.
                gem_not_plant = True
                gem_not_plant_reason = gem_reason
                print(f"[PLANT_GATE] gate=gemini is_plant=False score={g_gate_conf:.3f} reason=low_confidence_fallthrough", flush=True)
            else:
                g_cid = str(gem.get("condition_id") or "unknown")
                g_conf = max(0.0, min(1.0, float(gem.get("confidence") or 0.0)))
                g_crop = str(gem.get("crop") or det.crop)
                g_part = str(gem.get("part") or det.part)
                is_non_target = g_cid.startswith("other:") or g_crop == "other"
                if is_non_target and g_cid == "unknown":
                    g_cid = "other:non_target_tree"
                g_cond = _seed_condition(g_cid)
                g_name = g_cond.get("name") if g_cond else ("Not a target crop/plant" if is_non_target else g_cid)
                det.crop, det.part = g_crop, g_part
                det.crop_conf, det.part_conf = g_conf, g_conf
                det.model_version = f"gemini:{gem.get('model_id')}"
                g_alts = [
                    {"condition_id": str(a.get("condition_id")), "condition_name": (_seed_condition(str(a.get("condition_id"))) or {}).get("name", str(a.get("condition_id"))), "conf": round(float(a.get("confidence") or 0.0), 4)}
                    for a in (gem.get("alternatives") or [])[:2]
                ]
                g_top = [{"condition_id": g_cid, "condition_name": g_name, "confidence": round(g_conf, 4), "reasons": ["Gemini Vision"]}] + [
                    {"condition_id": a["condition_id"], "condition_name": a["condition_name"], "confidence": a["conf"], "reasons": ["Gemini Vision alt"]} for a in g_alts
                ]
                g_treatment = _treatment_for_condition(g_cid, crop=g_crop)
                g_low = (not is_non_target) and g_conf < 0.45
                g_status = "non_target" if is_non_target else ("low_confidence" if g_low else "done")
                g_evidence = [str(x) for x in (gem.get("visual_evidence") or [])]
                g_sev = str(gem.get("severity") or "unknown")
                g_area = round(float(gem.get("affected_area_pct") or 0.0), 2)
                g_stage2 = {
                    "condition_id": g_cid, "condition_name": g_name, "confidence": round(g_conf, 4),
                    "severity": g_sev, "affected_area_pct": g_area, "yellowing_pct": 0.0, "lesion_pct": 0.0,
                    "texture_notes": g_evidence, "alternatives": g_alts, "model_version": f"gemini:{gem.get('model_id')}",
                    "top_candidates": g_top, "model_mode": "gemini-vision+verified-db", "visual_evidence": g_evidence,
                }
                conn = get_conn(DB_PATH)
                try:
                    insert(conn, "scans", {
                        "id": scan_id, "device_id": device, "image_path": image_path, "captured_at": _now(),
                        "gps_lat": gps_lat, "gps_lng": gps_lng, "crop_hint": crop_hint, "part_hint": part_hint,
                        "consent_pilot": 1 if consent_pilot else 0, "status": g_status,
                        "model_versions": json.dumps({"stage1": det.model_version, "stage2": g_stage2["model_version"], "model_mode": "gemini-vision+verified-db"}),
                    })
                    insert(conn, "diagnoses", {
                        "id": diag_id, "scan_id": scan_id, "tree_id": None,
                        "crop_pred": det.crop, "crop_conf": det.crop_conf, "part_pred": det.part, "part_conf": det.part_conf,
                        "condition_id": g_cid, "condition_name": g_name, "condition_conf": g_conf,
                        "severity": g_sev, "affected_area_pct": g_area, "yellowing_pct": 0.0, "lesion_pct": 0.0,
                        "texture_notes": json.dumps(g_evidence), "alternatives": json.dumps(g_alts),
                        "context_answers": json.dumps({}), "needs_review": 1 if g_low else 0,
                        "review_reason": "low_confidence" if g_low else None, "created_at": _now(),
                        "top_candidates": json.dumps(g_top), "model_mode": "gemini-vision+verified-db",
                        "visual_evidence": json.dumps(g_evidence),
                    })
                finally:
                    conn.close()
                return {
                    "scan_id": scan_id, "diagnosis_id": diag_id, "status": g_status, "low_confidence": g_low,
                    "is_plant": True, "is_target_crop": not is_non_target, "stage1": det.to_dict(), "stage2": g_stage2,
                    "top_candidates": g_top, "model_mode": "gemini-vision+verified-db",
                    "model_notice": f"Diagnosed by Gemini Vision ({gem.get('model_id')}); treatments strictly from verified ICAR/CPCRI/IISR/NRCB DB.",
                    "warning": (f"Low confidence ({int(round(g_conf*100))}%). Verify visually or with KVK." if g_low else ("Non-target plant/tree detected." if is_non_target else None)),
                    "treatment": g_treatment, "context_questions": [], "needs_review": g_low,
                    "confirm_prompt": {"en": f"Detected: {det.crop} / {det.part} — {g_name}", "kn": f"ಪತ್ತೆ: {det.crop} / {det.part}", "ml": f"കണ്ടെത്തിയത്: {det.crop} / {det.part}"},
                }

    # Plant-presence gate: prefer Zero-Shot CLIP semantic check, fallback to HSV check.
    clip_res = clip_model.analyze(image_path)
    clip_available = bool(clip_res.get("available"))
    clip_crop = str(clip_res.get("crop") or "").lower().strip() if clip_available else None
    clip_crop_conf = float(clip_res.get("crop_conf") or 0.0) if clip_available else 0.0
    clip_part = str(clip_res.get("part") or "").lower().strip() if clip_available else None
    clip_part_conf = float(clip_res.get("part_conf") or 0.0) if clip_available else 0.0
    clip_conflict_note: Optional[str] = None
    if clip_available:
        plant_gate = {
            "is_plant": bool(clip_res.get("is_plant")),
            "plant_prob": clip_res.get("plant_prob"),
            "clip_crop": clip_res.get("crop"),
            "clip_crop_conf": clip_res.get("crop_conf"),
            "clip_part": clip_res.get("part"),
            "clip_part_conf": clip_res.get("part_conf"),
            "model_mode": "zero-shot-clip",
            "reason": (
                f"CLIP plant_prob={clip_res.get('plant_prob')} "
                f"(crop={clip_res.get('crop')}, part={clip_res.get('part')})"
            ),
        }
        if plant_gate["is_plant"]:
            if not (crop_hint or "").strip():
                det.crop = str(clip_res.get("crop") or det.crop)
                det.crop_conf = float(clip_res.get("crop_conf") or det.crop_conf)
            if not (part_hint or "").strip():
                det.part = str(clip_res.get("part") or det.part)
                det.part_conf = float(clip_res.get("part_conf") or det.part_conf)
            det.model_version = "zero-shot-clip"
            # Rebuild candidates after CLIP crop/part update (no user hint) so downstream is not locked to fallback crop.
            if not (crop_hint or "").strip():
                clip_crop_l = (det.crop or "").lower().strip()
                known_crops = {str(c.get("crop_id", "")).lower() for c in SEED.get("conditions", [])}
                if clip_crop_l in known_crops:
                    all_crop = [c for c in SEED.get("conditions", []) if str(c.get("crop_id", "")).lower() == clip_crop_l]
                    part_l = (det.part or "").lower()
                    candidates = [c for c in all_crop if part_l in [str(p).lower() for p in (c.get("affected_parts") or [])]] or all_crop
                else:
                    # clip crop unknown/other/non-target: do not lock to a single crop
                    all_crop = list(SEED.get("conditions", []))
                    candidates = list(all_crop)
    else:
        plant_gate = check_is_plant(image_path, box=det.box)
    if not plant_gate.get("is_plant", False):
        reason = str(plant_gate.get("reason") or "Plant gate rejected image")
        if gem_not_plant:
            reason = f"{reason} | Gemini second opinion also flagged non-plant: {gem_not_plant_reason}"
        gate_name = "clip" if clip_available else "hsv"
        gate_score = plant_gate.get("plant_prob", plant_gate.get("plant_color_ratio", 0.0))
        print(
            f"[PLANT_GATE] gate={gate_name} is_plant=False score={gate_score} reason={reason}",
            flush=True,
        )
        conn = get_conn(DB_PATH)
        insert(conn, "scans", {
            "id": scan_id, "device_id": device, "image_path": image_path, "captured_at": _now(),
            "gps_lat": gps_lat, "gps_lng": gps_lng, "crop_hint": crop_hint, "part_hint": part_hint,
            "consent_pilot": 1 if consent_pilot else 0, "status": "not_a_plant",
            "model_versions": json.dumps({"stage1": det.model_version, "stage2": "plant-gate-v1", "model_mode": "plant-gate", "cls_model_loaded": cls_model.available()})
        })
        conn.close()
        return {
            "scan_id": scan_id,
            "diagnosis_id": None,
            "status": "not_a_plant",
            "is_plant": False,
            "message": "No plant detected in the focus box. Please point the camera at a leaf, nut, stem, or fruit.",
            "reason": reason,
            "plant_gate": plant_gate,
            "stage1": {**det.to_dict(), "crop": "unknown", "part": "unknown"},
            "stage2": None,
            "top_candidates": [],
            "diagnosis": None,
            "treatment": None,
            "severity": None,
            "confidence": 0.0,
            "model_mode": "plant-gate",
            "model_notice": "Plant-presence gate rejected image before diagnosis.",
            "warning": "No plant detected. Diagnosis was not run.",
            "context_questions": [],
            "needs_review": False,
            "confirm_prompt": {"en": "No plant detected. Please scan a leaf, nut, stem, or fruit.", "kn": "ಸಸ್ಯ ಪತ್ತೆಯಾಗಿಲ್ಲ. ದಯವಿಟ್ಟು ಎಲೆ/ಕಾಯಿ/ಕಾಂಡ/ಹಣ್ಣು ಸ್ಕ್ಯಾನ್ ಮಾಡಿ.", "ml": "സസ്യം കണ്ടെത്താനായില്ല. ദയവായി ഇല/കായ്/തണ്ട്/പഴം സ്കാൻ ചെയ്യുക."}
        }

    # Gemini said not_plant but CLIP/HSV second opinion says plant -> continue with diagnosis.
    if gem_not_plant and plant_gate.get("is_plant", False):
        print(
            f"[PLANT_GATE] OVERRIDE gemini_not_plant but gate={plant_gate.get('model_mode')} "
            f"is_plant=True score={plant_gate.get('plant_prob', plant_gate.get('plant_color_ratio', 'n/a'))} "
            f"reason={plant_gate.get('reason')}",
            flush=True,
        )

    # Infer true crop/part from DL condition ID when model predicts (avoid hardcoded arecanut/leaf fallback)
    def _part_for_condition(cid: str, fallback_part: str) -> str:
        # Strip crop prefix so 'arecanut:stem_bleeding' never matches substring 'nut' in 'arecanut'!
        c = (cid.split(":", 1)[1] if ":" in cid else cid).lower()
        if "nut" in c or "mahali" in c:
            return "nut"
        if "trunk" in c or "stem" in c:
            return "stem"
        if "foot" in c or "root" in c:
            return "root"
        if "bud" in c or "crown" in c:
            return "crown"
        if "pollu" in c or "berry" in c:
            return "berry"
        if "non_target" in c or cid.lower().startswith("other:"):
            return "tree"
        if "healthy" in c or "leaf" in c or "sigatoka" in c or "moko" in c or "panama" in c or "wilt" in c or "mosaic" in c or "decline" in c or "wclwd" in c or "caterpillar" in c:
            return "leaf"
        return fallback_part

    user_crop_hint = (crop_hint or "").strip().lower() or None
    user_part_hint = (part_hint or "").strip().lower() or None

    model_mode = "heuristic-fallback-untrained"
    model_notice = (
        "WARNING: NO TRAINED DL WEIGHTS LOADED. This result uses untrained heuristic color/texture fallback and is NOT reliable. "
        "Train real model (see docs/TRAIN_REAL_MODELS.md) to enable model_mode=trained-dl."
    )
    if gem_error:
        model_notice += f" Gemini Vision unavailable: {gem_error}"
    known_crops_all = {str(c.get("crop_id", "")).lower() for c in SEED.get("conditions", [])}
    if (det.crop or "").lower() not in known_crops_all:
        all_crop = list(SEED.get("conditions", []))
        candidates = list(all_crop)
    if cls_model.available():
        try:
            # Use user's explicit crop_hint, or Zero-Shot CLIP's high-conf crop (>= 0.60) to defeat
            # phone-camera domain bias toward Arecanut in agri_cls_v3.pt.
            clip_crop = str(clip_res.get("crop") or "").strip().lower() if clip_res.get("available") else ""
            clip_crop_conf = float(clip_res.get("crop_conf") or 0.0) if clip_res.get("available") else 0.0
            effective_crop_hint = user_crop_hint or (clip_crop if (clip_crop and clip_crop != "other" and clip_crop_conf >= 0.60) else None)
            dl = cls_model.predict(image_path, crop_hint=effective_crop_hint, top_k=3)
            preds = (dl.get("top_for_crop_hint") if effective_crop_hint else None) or dl.get("top_predictions") or []
            by_id = {str(c.get("id")): c for c in SEED.get("conditions", [])}
            mapped: List[Dict[str, Any]] = []
            for p in preds:
                cid = str(p.get("condition_id"))
                c = by_id.get(cid)
                if c:
                    mapped.append({"condition_id": cid, "condition_name": c.get("name", p.get("condition_name", cid)), "confidence": float(p.get("confidence", 0.0)), "reasons": ["real DL softmax probability"]})
                elif ":healthy" in cid or cid == "healthy":
                    crop_name = cid.split(":")[0] if ":" in cid else det.crop
                    part_label = cid.split(":", 1)[1].replace("_", " ") if ":" in cid else "healthy"
                    mapped.append({"condition_id": cid, "condition_name": f"Healthy ({crop_name} — {part_label})", "confidence": float(p.get("confidence", 0.0)), "reasons": ["real DL softmax probability"]})
                elif cid.startswith("other:") or cid == "non_target_tree":
                    mapped.append({"condition_id": cid, "condition_name": "Not a target crop/plant", "confidence": float(p.get("confidence", 0.0)), "reasons": ["real DL softmax probability (non-target class)"]})
                else:
                    mapped.append({"condition_id": cid, "condition_name": str(p.get("condition_name", cid)), "confidence": float(p.get("confidence", 0.0)), "reasons": ["real DL softmax probability (class not in seed DB)"]})
            # Prefer user_crop_hint ONLY when explicitly supplied by the user; otherwise trust true DL top-1!
            crop_mapped = [m for m in mapped if str(m["condition_id"]).lower().startswith(user_crop_hint + ":")] if user_crop_hint else []
            # Also consider DL's own hint-filtered top predictions (may exist beyond global top_k)
            hint_mapped: List[Dict[str, Any]] = []
            if user_crop_hint and not crop_mapped:
                for p in (dl.get("top_for_crop_hint") or []):
                    cid = str(p.get("condition_id"))
                    c = by_id.get(cid)
                    if c:
                        hint_mapped.append({"condition_id": cid, "condition_name": c.get("name", p.get("condition_name", cid)), "confidence": float(p.get("confidence", 0.0)), "reasons": ["real DL softmax probability (hint-filtered)"]})
                    else:
                        hint_mapped.append({"condition_id": cid, "condition_name": str(p.get("condition_name", cid)), "confidence": float(p.get("confidence", 0.0)), "reasons": ["real DL softmax probability (hint-filtered, class not in seed DB)"]})
                hint_mapped = [m for m in hint_mapped if str(m["condition_id"]).lower().startswith(user_crop_hint + ":")]
            hint_crop_mismatch = False
            clip_target_guarded = False
            clip_non_target_guarded = False
            if user_crop_hint and mapped and not crop_mapped and hint_mapped:
                # Use DL hint-filtered prediction (same crop) instead of cross-crop global top1.
                top = hint_mapped[0]
                mapped = hint_mapped + [m for m in mapped if str(m.get("condition_id")) != str(top.get("condition_id"))]
            elif user_crop_hint and mapped and not crop_mapped:
                # User selected a crop but DL has NO prediction for that crop at all.
                # Never fall back to a different crop (prevents wrong arecanut/cross-crop diagnosis).
                top_other = mapped[0]
                top_other_crop = str(top_other.get("condition_id", "")).split(":", 1)[0]
                top = {
                    "condition_id": f"{user_crop_hint}:unknown",
                    "condition_name": "Unknown / needs review",
                    "confidence": 0.0,
                    "reasons": [f"DL predicted {top_other.get('condition_id')} (p={float(top_other.get('confidence', 0.0)):.3f}) but no {user_crop_hint} match; not falling back to other crop."],
                }
                mapped = [top]
                hint_crop_mismatch = True
                # Keep stage1/DB crop+part aligned with the resolved (user-selected) crop; never stale detector default.
                det.crop = user_crop_hint
                det.crop_conf = 0.0
                det.part = user_part_hint or det.part
                det.part_conf = 0.0
                model_notice = (
                    f"DL model did not produce a {user_crop_hint} prediction (top global was {top_other_crop}). "
                    f"Showing safe unknown for selected crop '{user_crop_hint}' (no cross-crop fallback). Retake clear close-up or verify with KVK."
                )
            else:
                top = crop_mapped[0] if crop_mapped else (mapped[0] if mapped else None)
                # CLIP-vs-DL guard: never let DL non-target/other or low-conf cross-crop override a confident CLIP target crop.
                if top and (not user_crop_hint):
                    top1_conf = float(top.get("confidence") or 0.0)
                    clip_crop = str((clip_res or {}).get("crop") or "").lower().strip()
                    clip_conf = float((clip_res or {}).get("crop_conf") or 0.0)
                    clip_ok = bool((clip_res or {}).get("available")) and clip_conf >= 0.55
                    dl_top_cid = str(top.get("condition_id", ""))
                    dl_top_crop = dl_top_cid.split(":", 1)[0].lower()
                    dl_is_non_target = dl_top_crop == "other" or dl_top_cid.startswith("other:") or dl_top_cid == "non_target_tree"
                    clip_target_ok = clip_ok and clip_crop not in ("", "other", "unknown")
                    if clip_target_ok and dl_is_non_target:
                        # CLIP confidently indicates a supported target crop; DL "other/non_target_tree" must not mislabel it.
                        clip_conflict_note = (
                            f"CLIP target crop={clip_crop} (conf={clip_conf:.3f}) kept; "
                            f"ignored DL non-target top1 {dl_top_cid} (p={top1_conf:.3f})."
                        )
                        det.crop = clip_crop
                        det.crop_conf = clip_conf
                        det.part = str((clip_res or {}).get("part") or det.part)
                        if (clip_res or {}).get("part_conf") is not None:
                            try:
                                det.part_conf = float((clip_res or {}).get("part_conf") or det.part_conf)
                            except Exception:
                                pass
                        det.model_version = f"{dl.get('model_version', 'dl-cls')}+clip-target-guard"
                        all_crop = [c for c in SEED.get("conditions", []) if str(c.get("crop_id", "")).lower() == clip_crop] or list(SEED.get("conditions", []))
                        candidates = [c for c in all_crop if (det.part or "").lower() in [str(p).lower() for p in (c.get("affected_parts") or [])]] or all_crop
                        top = {
                            "condition_id": f"{clip_crop}:unknown",
                            "condition_name": "Unknown / needs review",
                            "confidence": 0.0,
                            "reasons": [f"DL predicted non-target ({dl_top_cid}, p={top1_conf:.3f}) but CLIP target crop '{clip_crop}' was confident; returning honest unknown (no non-target override)."],
                        }
                        mapped = [top]
                        clip_target_guarded = True
                        model_mode = "clip-target-guard-non-target-dl"
                        model_notice = (
                            f"CLIP confident target crop '{clip_crop}' kept. DL non-target prediction ({dl_top_cid}, p={top1_conf:.3f}) "
                            f"was not allowed to override crop/part. Honest low-confidence unknown returned; verify with KVK."
                        )
                    elif top1_conf < 0.45 and clip_ok and clip_crop and dl_top_crop != clip_crop:
                        clip_mapped = [m for m in mapped if str(m.get("condition_id", "")).lower().startswith(clip_crop + ":")]
                        if clip_mapped:
                            top = clip_mapped[0]
                        else:
                            # No DL class for CLIP crop.
                            if clip_crop in ("", "other", "unknown") or clip_crop not in known_crops_all:
                                # Non-target/unknown crop: do NOT fall back to all-crop heuristic (causes cross-crop bogus diagnosis).
                                det.crop = "other"
                                det.crop_conf = clip_conf
                                det.part = str((clip_res or {}).get("part") or det.part)
                                if (clip_res or {}).get("part_conf") is not None:
                                    try:
                                        det.part_conf = float((clip_res or {}).get("part_conf") or det.part_conf)
                                    except Exception:
                                        pass
                                det.model_version = f"{dl.get('model_version', 'dl-cls')}+clip-non-target-guard"
                                top = {
                                    "condition_id": "other:non_target_tree",
                                    "condition_name": "Non-target plant / uncertain tree",
                                    "confidence": float(clip_conf),
                                    "reasons": [f"CLIP indicated non-target/other crop (conf={float(clip_conf):.3f}); DL weights loaded but image did not match supported crop diseases. No cross-crop heuristic fallback."],
                                }
                                mapped = [top]
                                model_mode = "clip-non-target-guard"
                                model_notice = "Non-target plant or uncertain tree - DL weights are loaded but image did not match supported crop diseases."
                                clip_non_target_guarded = True
                                # top stays set (do NOT call diagnose_from_candidates over all crops)
                            else:
                                # Supported crop but no DL class for it: fall back to CLIP-crop heuristic (not cross-crop DL guess)
                                det.crop = clip_crop
                                det.crop_conf = clip_conf
                                det.part = user_part_hint or det.part
                                det.model_version = f"{dl.get('model_version', 'dl-cls')}+clip-crop-guard"
                                all_crop = [c for c in SEED.get("conditions", []) if str(c.get("crop_id", "")).lower() == clip_crop] or list(SEED.get("conditions", []))
                                candidates = [c for c in all_crop if (det.part or "").lower() in [str(p).lower() for p in (c.get("affected_parts") or [])]] or all_crop
                                model_mode = "heuristic-clip-crop-fallback"
                                model_notice = f"WARNING: Low-confidence DL ({top1_conf:.2f}) disagreed with confident CLIP crop '{clip_crop}'. Used CLIP-crop heuristic fallback."
                                top = None
            if top:
                cid_top = str(top["condition_id"])
                top_conf = float(top["confidence"])
                should_update_crop = (user_crop_hint is None) or (bool(user_crop_hint) and cid_top.lower().startswith(user_crop_hint + ":")) or (cid_top.startswith("other:") or cid_top == "non_target_tree")
                if should_update_crop and (":" in cid_top or cid_top == "non_target_tree"):
                    dl_crop = cid_top.split(":", 1)[0].strip().lower() if ":" in cid_top else "other"
                    det.crop = dl_crop
                    det.crop_conf = top_conf
                    det.part = user_part_hint or _part_for_condition(cid_top, det.part)
                    det.part_conf = top_conf
                    det.model_version = f"{dl.get('model_version', 'dl-cls')}+crop-part"
                    if dl_crop == "other" or dl_crop not in known_crops_all:
                        all_crop = list(SEED.get("conditions", []))
                        candidates = list(all_crop)
                    else:
                        all_crop = [c for c in SEED.get("conditions", []) if str(c.get("crop_id", "")).lower() == dl_crop]
                        candidates = [c for c in all_crop if det.part.lower() in [str(p).lower() for p in (c.get("affected_parts") or [])]] or all_crop
                # severity/area still computed by CV heuristic (symptom area), but classification is real DL
                sev = diagnose_from_candidates(candidates, image_path, box=det.box)
                class _Diag:
                    def __init__(self, **kw): self.__dict__.update(kw)
                    def to_dict(self): return {
                        "condition_id": self.condition_id, "condition_name": self.condition_name,
                        "confidence": round(float(self.confidence), 4), "severity": self.severity,
                        "affected_area_pct": round(float(self.affected_area_pct), 2),
                        "yellowing_pct": round(float(self.yellowing_pct), 2),
                        "lesion_pct": round(float(self.lesion_pct), 2),
                        "texture_notes": self.texture_notes, "alternatives": self.alternatives,
                        "model_version": self.model_version, "top_candidates": self.top_candidates,
                        "model_mode": self.model_mode, "visual_evidence": self.visual_evidence,
                    }
                cid_top = str(top["condition_id"])
                is_non_target = cid_top.startswith("other:") or cid_top == "non_target_tree"
                diag = _Diag(
                    condition_id=cid_top,
                    condition_name=top["condition_name"],
                    confidence=float(top["confidence"]),
                    severity="not_target" if is_non_target else (sev.severity if not cid_top.endswith(":healthy") else "healthy"),
                    affected_area_pct=0.0 if is_non_target else sev.affected_area_pct,
                    yellowing_pct=0.0 if is_non_target else sev.yellowing_pct,
                    lesion_pct=0.0 if is_non_target else sev.lesion_pct,
                    texture_notes=([] if is_non_target else (sev.texture_notes or [])) + [f"DL classifier: {dl.get('model_version')} on {dl.get('device')}"] + (["Non-target class: no disease/severity computed."] if is_non_target else []),
                    alternatives=[{"condition_id": m["condition_id"], "condition_name": m["condition_name"], "conf": m["confidence"]} for m in mapped[1:3]],
                    model_version=dl.get("model_version", "dl-cls"),
                    top_candidates=mapped[:3],
                    model_mode="trained-dl",
                    visual_evidence=[f"Real DL prediction ({dl.get('arch')})", f"top1={cid_top} p={top['confidence']:.4f}"] + (["Rejected as non-target crop/plant class."] if is_non_target else []),
                )
                model_mode = "trained-dl"
                if clip_non_target_guarded:
                    model_mode = "clip-non-target-guard"
                    diag.model_mode = "clip-non-target-guard"
                    diag.condition_id = "other:non_target_tree"
                    diag.condition_name = "Non-target plant / uncertain tree"
                    diag.confidence = float((top or {}).get("confidence") or 0.0)
                    diag.severity = "not_target"
                    diag.affected_area_pct = 0.0
                    diag.yellowing_pct = 0.0
                    diag.lesion_pct = 0.0
                    diag.alternatives = []
                    diag.top_candidates = list(mapped[:3]) if mapped else [{"condition_id": "other:non_target_tree", "condition_name": "Non-target plant / uncertain tree", "confidence": diag.confidence}]
                    diag.visual_evidence = [f"CLIP non-target/uncertain guard (crop={det.crop}, conf={float((clip_res or {}).get('crop_conf') or 0.0):.3f}); no cross-crop heuristic fallback."] + list(getattr(diag, "visual_evidence", []) or [])
                    model_notice = "Non-target plant or uncertain tree - DL weights are loaded but image did not match supported crop diseases."
                elif clip_target_guarded:
                    diag.model_mode = "clip-target-guard-non-target-dl"
                    diag.visual_evidence = [f"CLIP target crop guard applied (kept {det.crop}/{det.part}); DL non-target top1 ignored."] + list(getattr(diag, "visual_evidence", []) or [])
                    # model_notice already set by guard above
                elif hint_crop_mismatch:
                    model_notice = (
                        f"DL model did not produce a {user_crop_hint} prediction (cross-crop top was ignored). "
                        f"Safe unknown returned for '{user_crop_hint}'. Retake clear close-up or verify with KVK."
                    )
                else:
                    model_notice = f"Trained DL classifier used ({dl.get('model_version')}). Probabilities are real model softmax outputs."
            else:
                diag = diagnose_from_candidates(candidates, image_path, box=det.box)
                if model_mode not in ("heuristic-crop-hint-fallback", "heuristic-clip-crop-fallback"):
                    model_mode = "heuristic-fallback-error"
                    model_notice = "WARNING: DL model loaded but returned no predictions; fell back to heuristic."
            # CLIP-vs-DL conflict reconciliation (only when no user crop/part hints).
            if (not user_crop_hint) and (not user_part_hint) and clip_available and clip_crop and clip_crop_conf >= 0.45:
                if clip_non_target_guarded or clip_target_guarded:
                    pass  # already guarded; do not override
                else:
                    known_or_other = (clip_crop in known_crops_all) or (clip_crop == "other")
                    if known_or_other:
                        dl_top1 = top if (top is not None and isinstance(top, dict)) else None
                        if dl_top1 is None and mapped:
                            dl_top1 = mapped[0]
                        dl_top1_cid = str((dl_top1 or {}).get("condition_id") or "")
                        dl_top1_conf = float((dl_top1 or {}).get("confidence") or 0.0)
                        dl_top_crop = dl_top1_cid.split(":", 1)[0].strip().lower() if ":" in dl_top1_cid else ""
                        dl_top_part = _part_for_condition(dl_top1_cid, det.part) if dl_top1_cid else det.part
                        differs = (dl_top_crop != clip_crop) or (str(dl_top_part or "").lower() != str(clip_part or "").lower())
                        low_conf = dl_top1_conf < 0.45
                        if differs and (low_conf or dl_top_crop != clip_crop):
                            clip_conflict_note = (
                                f"CLIP crop={clip_crop} (conf={clip_crop_conf:.3f}) vs DL top1 {dl_top1_cid or 'none'} (p={dl_top1_conf:.3f}): kept CLIP crop/part."
                            )
                            det.crop = clip_crop
                            det.crop_conf = clip_crop_conf
                            if clip_part:
                                det.part = clip_part
                                det.part_conf = clip_part_conf
                            det.model_version = f"{det.model_version}+clip-reconciled"
                            # Bug B fix: keep stage2 consistent with reconciled crop (no cross-crop label).
                            if 'diag' in locals() and diag is not None:
                                if clip_crop == "other":
                                    diag.condition_id = "other:non_target_tree"
                                    diag.condition_name = "Non-target plant / uncertain tree"
                                    diag.confidence = float(clip_crop_conf)
                                    diag.severity = "not_target"
                                    diag.affected_area_pct = 0.0
                                    diag.yellowing_pct = 0.0
                                    diag.lesion_pct = 0.0
                                    diag.alternatives = []
                                    diag.top_candidates = list((mapped or [])[:3])
                                    diag.model_mode = "clip-reconciled-non-target"
                                    model_mode = "clip-reconciled-non-target"
                                    model_notice = f"CLIP/DL crop conflict: kept CLIP crop 'other' (conf={clip_crop_conf:.3f}); DL top1 was {dl_top1_cid} (p={dl_top1_conf:.3f}). Returned non-target (no cross-crop label)."
                                else:
                                    # Supported crop conflict: return honest unknown for CLIP crop; preserve evidence.
                                    preserved_alts = [{"condition_id": str((m or {}).get("condition_id")), "condition_name": str((m or {}).get("condition_name")), "conf": float((m or {}).get("confidence") or 0.0)} for m in (mapped or [])[1:4] if isinstance(m, dict)]
                                    preserved_top = list((mapped or [])[:3])
                                    diag.condition_id = f"{clip_crop}:unknown"
                                    diag.condition_name = "Unknown / needs review (CLIP/DL crop conflict)"
                                    diag.confidence = 0.0
                                    diag.severity = "unknown"
                                    diag.affected_area_pct = 0.0
                                    diag.yellowing_pct = 0.0
                                    diag.lesion_pct = 0.0
                                    diag.alternatives = preserved_alts
                                    diag.top_candidates = preserved_top
                                    diag.model_mode = "clip-reconciled-unknown"
                                    diag.visual_evidence = list(getattr(diag, "visual_evidence", []) or []) + [clip_conflict_note]
                                    model_mode = "clip-reconciled-unknown"
                                    model_notice = f"CLIP/DL crop conflict: kept CLIP crop '{clip_crop}' but DL top1 was {dl_top1_cid} (p={dl_top1_conf:.3f}). Returning honest unknown for '{clip_crop}' (no cross-crop label)."
        except Exception as e:
            diag = diagnose_from_candidates(candidates, image_path, box=det.box)
            model_mode = "heuristic-fallback-error"
            model_notice = f"WARNING: DL inference failed ({e}); using heuristic fallback (NOT reliable)."
    else:
        diag = diagnose_from_candidates(candidates, image_path, box=det.box)
        # force honest mode when untrained
        diag.model_mode = "heuristic-fallback-untrained"
        diag.visual_evidence = list(getattr(diag, "visual_evidence", []) or []) + ["WARNING: no trained DL weights loaded; heuristic fallback only."]

    treatment = _treatment_for_condition(diag.condition_id, crop=det.crop)
    is_non_target = str(diag.condition_id).startswith("other:") or str(diag.condition_id) == "non_target_tree"
    # build context questions if needed
    ask = (not is_non_target) and should_ask_questions(diag.alternatives, diag.confidence)
    questions = select_questions(candidates, SEED.get("context_questions", []), max_q=3) if ask else []
    low_confidence = (not is_non_target) and (getattr(diag, "model_mode", model_mode) == "trained-dl") and (float(diag.confidence) < 0.45)
    needs_review = (not is_non_target) and (diag.condition_id == "unknown" or (diag.confidence < 0.55) or (diag.model_mode != "trained-dl" and diag.confidence < 0.85) or low_confidence)
    if low_confidence:
        warning = (
            f"Low confidence ({float(diag.confidence) * 100:.1f}%). Do NOT treat as confirmed diagnosis — "
            "move closer to the affected leaf/stem/nut, improve lighting, or verify with KVK."
        )
    elif is_non_target:
        warning = "Non-target plant/tree detected. No disease diagnosis/treatment."
    elif diag.model_mode == "trained-dl":
        warning = None
    elif cls_model.available():
        warning = "Heuristic fallback used (DL weights are loaded but this result used a fallback/guard path); verify with KVK."
    else:
        warning = "UNTRAINED_FALLBACK: predictions are not reliable until real DL weights are trained and loaded."
    if clip_conflict_note:
        warning = f"{warning} | {clip_conflict_note}" if warning else clip_conflict_note
        if isinstance(locals().get("model_notice"), str):
            model_notice = f"{model_notice} | {clip_conflict_note}"
    result_status = "non_target" if is_non_target else ("low_confidence" if low_confidence else "done")

    conn = get_conn(DB_PATH)
    try:
        insert(conn, "scans", {
            "id": scan_id, "device_id": device, "image_path": image_path, "captured_at": _now(),
            "gps_lat": gps_lat, "gps_lng": gps_lng, "crop_hint": crop_hint, "part_hint": part_hint,
            "consent_pilot": 1 if consent_pilot else 0, "status": result_status,
            "model_versions": json.dumps({"stage1": det.model_version, "stage2": diag.model_version, "model_mode": diag.model_mode, "cls_model_loaded": cls_model.available()})
        })
        insert(conn, "diagnoses", {
            "id": diag_id, "scan_id": scan_id, "tree_id": None,
            "crop_pred": det.crop, "crop_conf": det.crop_conf, "part_pred": det.part, "part_conf": det.part_conf,
            "condition_id": diag.condition_id, "condition_name": diag.condition_name, "condition_conf": diag.confidence,
            "severity": diag.severity, "affected_area_pct": diag.affected_area_pct,
            "yellowing_pct": diag.yellowing_pct, "lesion_pct": diag.lesion_pct,
            "texture_notes": json.dumps(diag.texture_notes), "alternatives": json.dumps(diag.alternatives),
            "context_answers": json.dumps({}), "needs_review": 1 if needs_review else 0,
            "review_reason": "low_confidence_or_unknown" if needs_review else None, "created_at": _now(),
            "top_candidates": json.dumps(getattr(diag, "top_candidates", []) or []),
            "model_mode": getattr(diag, "model_mode", "heuristic-cv-no-weights"),
            "visual_evidence": json.dumps(getattr(diag, "visual_evidence", []) or []),
        })
        if consent_pilot:
            insert(conn, "review_queue", {
                "id": str(uuid.uuid4()), "scan_id": scan_id, "diagnosis_id": diag_id,
                "reason": "pilot_consent" + (";needs_review" if needs_review else ""), "consent_pilot": 1,
                "status": "pending", "created_at": _now()
            })
    finally:
        conn.close()
    if gem_error and "Gemini Vision unavailable" not in model_notice:
        model_notice += f" Gemini Vision unavailable: {gem_error}"
    return {
        "scan_id": scan_id, "diagnosis_id": diag_id, "status": result_status,
        "is_plant": True,
        "is_target_crop": not is_non_target,
        "low_confidence": low_confidence,
        "stage1": det.to_dict(),
        "stage2": diag.to_dict(),
        "top_candidates": diag.top_candidates,
        "model_mode": diag.model_mode,
        "model_notice": model_notice,
        "warning": warning,
        "treatment": treatment,
        "context_questions": questions,
        "needs_review": needs_review,
        "confirm_prompt": {"en": f"Detected: {det.crop} / {det.part} — Analyze this?", "kn": f"ಪತ್ತೆ: {det.crop} / {det.part} — ಇದನ್ನು ವಿಶ್ಲೇಷಿಸಬೇಕೆ?", "ml": f"കണ്ടെത്തിയത്: {det.crop} / {det.part} — ഇത് വിശകലനം ചെയ്യണോ?"}
    }


@app.post("/diagnosis/{diagnosis_id}/context")
def apply_context(diagnosis_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    conn = get_conn(DB_PATH)
    row = fetch_one(conn, "diagnoses", diagnosis_id)
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Diagnosis not found")
    answers = payload.get("answers") or {}
    # Build priors from stored top_candidates (preferred) or top+alternatives.
    priors: Dict[str, float] = {}
    top_candidates_raw = row.get("top_candidates")
    try:
        stored_top = json.loads(top_candidates_raw) if isinstance(top_candidates_raw, str) else (top_candidates_raw or [])
    except Exception:
        stored_top = []
    if isinstance(stored_top, list) and stored_top:
        for c in stored_top:
            cid = c.get("condition_id")
            if cid:
                priors[cid] = float(c.get("confidence") or c.get("conf") or 0.1)
    # always include current top/alternatives as fallback signal
    if row.get("condition_id"):
        priors.setdefault(row["condition_id"], float(row.get("condition_conf") or 0.5))
    try:
        alts_stored = json.loads(row.get("alternatives") or "[]")
    except Exception:
        alts_stored = []
    for alt in alts_stored:
        cid = alt.get("condition_id")
        if cid:
            priors.setdefault(cid, float(alt.get("conf", 0.1)))

    # Filter out healthy pseudo-condition from graph fusion (graph has no healthy node)
    graph_priors = {k: v for k, v in priors.items() if not (k.endswith(":healthy") or k == "healthy")}
    fused = fuse_with_graph(graph, graph_priors, {k: bool(v) for k, v in answers.items()})

    # If healthy was top and no strong disease evidence, keep healthy unless context strongly indicates disease
    top_is_healthy = str(row.get("condition_id", "")).endswith(":healthy") or row.get("condition_id") == "healthy"
    fused_out = []
    for x in fused[:5]:
        fused_out.append({"condition_id": x["condition_id"], "condition_name": x["condition_name"], "confidence": x["confidence"]})
    if top_is_healthy and fused:
        # only override healthy if fused top is clearly boosted by context
        if float(fused[0]["confidence"]) < 0.60:
            fused_out.insert(0, {"condition_id": row.get("condition_id"), "condition_name": row.get("condition_name"), "confidence": max(0.45, float(row.get("condition_conf") or 0.45))})
    if not fused_out and top_is_healthy:
        fused_out = [{"condition_id": row.get("condition_id"), "condition_name": row.get("condition_name"), "confidence": float(row.get("condition_conf") or 0.5)}]

    if fused_out:
        top = fused_out[0]
        alts = [{"condition_id": x["condition_id"], "condition_name": x["condition_name"], "conf": x["confidence"]} for x in fused_out[1:4]]
        conn.execute(
            "UPDATE diagnoses SET condition_id=?, condition_name=?, condition_conf=?, alternatives=?, context_answers=?, top_candidates=? WHERE id=?",
            (top["condition_id"], top["condition_name"], float(top["confidence"]), json.dumps(alts), json.dumps(answers), json.dumps(fused_out[:3]), diagnosis_id)
        )
        conn.commit()
        row = fetch_one(conn, "diagnoses", diagnosis_id)

    conn.close()
    # parse json fields for response
    if row:
        for k in ("texture_notes", "alternatives", "context_answers", "top_candidates", "visual_evidence"):
            if isinstance(row.get(k), str):
                try: row[k] = json.loads(row[k])
                except Exception: pass
    treatment = _treatment_for_condition((row or {}).get("condition_id", ""), crop=(row or {}).get("crop_pred"))
    mode = (row or {}).get("model_mode") or "heuristic-fallback-untrained"
    if mode == "trained-dl":
        notice = "Context re-ranked candidates using trained DL priors."
        warning = None
    elif cls_model.available():
        notice = "Context re-ranked candidates. Result is not a confirmed trained-dl diagnosis (fallback/guard path used); verify with KVK."
        warning = "Heuristic/guard fallback used (DL weights loaded) but result is not a confirmed trained-dl diagnosis; verify with KVK."
    else:
        notice = "Context re-ranked candidates. WARNING: untrained heuristic fallback (no real DL weights); NOT reliable."
        warning = "UNTRAINED_FALLBACK: predictions are not reliable until real DL weights are trained and loaded."
    return {
        "diagnosis_id": diagnosis_id,
        "updated": True,
        "diagnosis": row,
        "top_candidates": (row or {}).get("top_candidates") or fused_out[:3],
        "treatment": treatment,
        "model_mode": mode,
        "model_notice": notice,
        "warning": warning,
        "fused": fused_out[:3],
    }


@app.get("/diagnosis/{diagnosis_id}")
def get_diagnosis(diagnosis_id: str) -> Dict[str, Any]:
    conn = get_conn(DB_PATH)
    row = fetch_one(conn, "diagnoses", diagnosis_id)
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Diagnosis not found")
    scan = fetch_one(conn, "scans", row["scan_id"]) if row.get("scan_id") else None
    conn.close()
    # parse json fields
    for k in ("texture_notes", "alternatives", "context_answers", "top_candidates", "visual_evidence"):
        if isinstance(row.get(k), str):
            try: row[k] = json.loads(row[k])
            except Exception: pass
    treatment = _treatment_for_condition(row.get("condition_id") or "", crop=row.get("crop_pred"))
    mode = row.get("model_mode") or "heuristic-fallback-untrained"
    if mode == "trained-dl":
        notice = "Trained DL classifier result."
        warning = None
    elif cls_model.available():
        notice = "Result is not a confirmed trained-dl diagnosis (fallback/guard path used); verify with KVK."
        warning = "Heuristic/guard fallback used (DL weights loaded) but result is not a confirmed trained-dl diagnosis; verify with KVK."
    else:
        notice = "WARNING: untrained heuristic fallback (no real DL weights). NOT reliable."
        warning = "UNTRAINED_FALLBACK: predictions are not reliable until real DL weights are trained and loaded."
    return {
        "diagnosis": row,
        "scan": scan,
        "treatment": treatment,
        "top_candidates": row.get("top_candidates") or [],
        "model_mode": mode,
        "model_notice": notice,
        "warning": warning,
    }


@app.post("/followup/compare")
def followup_compare(tree_id: str = Form(...), baseline_diagnosis_id: str = Form(...),
                     followup_image: UploadFile = File(...), use_same_angle: bool = Form(True),
                     device_id: Optional[str] = Form(None), x_device_id: Optional[str] = Header(None)) -> Dict[str, Any]:
    conn = get_conn(DB_PATH)
    base = fetch_one(conn, "diagnoses", baseline_diagnosis_id)
    if not base:
        conn.close()
        raise HTTPException(status_code=404, detail="Baseline diagnosis not found")
    base_scan = fetch_one(conn, "scans", base["scan_id"]) if base.get("scan_id") else None
    if not base_scan:
        conn.close()
        raise HTTPException(status_code=404, detail="Baseline scan not found")
    followup_scan_id = str(uuid.uuid4())
    followup_diag_id = str(uuid.uuid4())
    followup_path = _save_upload(followup_image)
    cmp = compare_recovery(base_scan["image_path"], followup_path)
    # store followup scan/diagnosis minimal
    device = x_device_id or device_id or "anonymous"
    insert(conn, "scans", {"id": followup_scan_id, "device_id": device, "image_path": followup_path, "captured_at": _now(),
                           "gps_lat": None, "gps_lng": None, "crop_hint": base.get("crop_pred"), "part_hint": base.get("part_pred"),
                           "consent_pilot": 0, "status": "done", "model_versions": json.dumps({"compare": "cv-heuristic-v1"})})
    insert(conn, "diagnoses", {"id": followup_diag_id, "scan_id": followup_scan_id, "tree_id": tree_id,
                               "crop_pred": base.get("crop_pred"), "crop_conf": base.get("crop_conf"),
                               "part_pred": base.get("part_pred"), "part_conf": base.get("part_conf"),
                               "condition_id": base.get("condition_id"), "condition_name": base.get("condition_name"),
                               "condition_conf": base.get("condition_conf"), "severity": "moderate" if cmp.followup_metrics.get("affected_area_pct",0)>=10 else "mild",
                               "affected_area_pct": cmp.followup_metrics.get("affected_area_pct"), "yellowing_pct": cmp.followup_metrics.get("yellowing_pct"),
                               "lesion_pct": cmp.followup_metrics.get("lesion_pct"), "texture_notes": json.dumps(cmp.followup_metrics.get("texture_notes",[])),
                               "alternatives": json.dumps([]), "context_answers": json.dumps({}), "needs_review": 0, "review_reason": None, "created_at": _now()})
    followup_id = str(uuid.uuid4())
    insert(conn, "followups", {"id": followup_id, "tree_id": tree_id, "baseline_diagnosis_id": baseline_diagnosis_id,
                               "followup_diagnosis_id": followup_diag_id, "baseline_scan_id": base_scan["id"], "followup_scan_id": followup_scan_id,
                               "baseline_severity": base.get("severity"), "followup_severity": "moderate" if cmp.followup_metrics.get("affected_area_pct",0)>=10 else "mild",
                               "baseline_affected_area_pct": base.get("affected_area_pct"), "followup_affected_area_pct": cmp.followup_metrics.get("affected_area_pct"),
                               "severity_delta": cmp.severity_delta, "yellowing_delta": cmp.yellowing_delta, "lesion_delta": cmp.lesion_delta,
                               "outcome": cmp.outcome, "notes": json.dumps(cmp.notes), "created_at": _now()})
    conn.close()
    return {"followup_id": followup_id, "outcome": cmp.outcome, "severity_delta": cmp.severity_delta,
            "baseline_affected_area_pct": base.get("affected_area_pct"), "followup_affected_area_pct": cmp.followup_metrics.get("affected_area_pct"),
            "affected_area_delta": cmp.affected_area_delta, "yellowing_delta": cmp.yellowing_delta, "lesion_delta": cmp.lesion_delta,
            "notes": cmp.notes, "use_same_angle": use_same_angle}


@app.post("/trees")
def create_tree(payload: Dict[str, Any]) -> Dict[str, Any]:
    tree = {"id": str(uuid.uuid4()), "device_id": payload.get("device_id","anonymous"), "label": payload.get("label","Tree-1"),
            "crop": payload.get("crop","arecanut"), "gps_lat": payload.get("gps_lat"), "gps_lng": payload.get("gps_lng"),
            "notes": payload.get("notes"), "created_at": _now()}
    conn = get_conn(DB_PATH); insert(conn, "trees", tree); conn.close()
    return tree


@app.get("/trees/{tree_id}/history")
def tree_history(tree_id: str) -> Dict[str, Any]:
    conn = get_conn(DB_PATH)
    tree = fetch_one(conn, "trees", tree_id)
    diags = list_by(conn, "diagnoses", "tree_id=?", [tree_id])
    follows = list_by(conn, "followups", "tree_id=?", [tree_id])
    conn.close()
    return {"tree": tree, "diagnoses": diags, "followups": follows}


@app.post("/casecard")
def create_casecard(payload: Dict[str, Any]) -> Dict[str, Any]:
    diag_id = payload.get("diagnosis_id")
    if not diag_id:
        raise HTTPException(status_code=400, detail="diagnosis_id required")
    conn = get_conn(DB_PATH)
    diag = fetch_one(conn, "diagnoses", diag_id)
    if not diag:
        conn.close(); raise HTTPException(status_code=404, detail="Diagnosis not found")
    scan = fetch_one(conn, "scans", diag["scan_id"]) if diag.get("scan_id") else None
    cond = _seed_condition(diag.get("condition_id") or "")
    lang = payload.get("language", "en")
    summary = f"Crop:{diag.get('crop_pred')} Part:{diag.get('part_pred')} Issue:{diag.get('condition_name')} Severity:{diag.get('severity')} ({diag.get('affected_area_pct')}% affected)."
    if cond:
        summary += f" Sources:{','.join(sorted({s.get('source','') for s in cond.get('treatments',[])}))}."
    share_text = summary + " Shared via Agri-Cure pilot for KVK/agronomist advice. Decision support only."
    card = {"id": str(uuid.uuid4()), "diagnosis_id": diag_id, "tree_id": diag.get("tree_id"), "followup_id": payload.get("followup_id"),
            "language": lang, "summary": summary, "image_refs": json.dumps([scan.get("image_path")] if scan else []),
            "treatment_step_ids": json.dumps([t.get("id") for t in (cond.get("treatments",[]) if cond else [])]),
            "share_text": share_text, "created_at": _now()}
    insert(conn, "casecards", card); conn.close()
    return card


@app.get("/casecard/{casecard_id}")
def get_casecard(casecard_id: str) -> Dict[str, Any]:
    conn = get_conn(DB_PATH); card = fetch_one(conn, "casecards", casecard_id); conn.close()
    if not card: raise HTTPException(status_code=404, detail="Case card not found")
    for k in ("image_refs","treatment_step_ids"):
        if isinstance(card.get(k), str):
            try: card[k]=json.loads(card[k])
            except Exception: pass
    return card
