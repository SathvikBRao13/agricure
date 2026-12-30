"""Hybrid Gemini Vision analyzer (optional, env-gated by GEMINI_API_KEY/GOOGLE_API_KEY).

Sees real-world phone photos accurately (any angle, lighting, distance) and outputs
structured JSON strictly mapped to verified seed_data.json condition IDs:
  - is_plant: bool (rejects screenshots, documents, walls, faces, random objects)
  - crop: coconut | arecanut | black_pepper | banana | other
  - part: leaf | stem | nut | berry | crown | root | tree
  - condition_id: exact ID from verified seed_data.json (or other:non_target_tree / unknown)
  - confidence: 0.0..1.0
  - severity: healthy | mild | moderate | severe | not_target
  - visual_evidence: list[str] describing visible color/texture/lesion cues
  - alternatives: top 2 alternative condition IDs + conf

SAFETY: Gemini NEVER provides chemical dosages or pesticide prescriptions.
All treatments come strictly from backend verified seed_data.json records.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from google import genai
    from google.genai import types
    from PIL import Image
except Exception:  # pragma: no cover
    genai = None  # type: ignore
    types = None  # type: ignore
    Image = None  # type: ignore

DEFAULT_MODEL = os.environ.get("AGRI_GEMINI_MODEL", "gemini-3.5-flash-lite")


def _redact_secrets(text: str) -> str:
    """Remove key-like values from error strings before logging/returning."""
    s = str(text or "")
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name, "")
        if val and len(val) >= 8:
            s = s.replace(val, "[REDACTED]")
    s = re.sub(r"AIza[0-9A-Za-z_\-]{8,}", "AIza[REDACTED]", s)
    return s


def _get_api_key() -> str:
    # Prefer explicit GEMINI_API_KEY; fall back to GOOGLE_API_KEY (common SDK name).
    return (os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")).strip()


class GeminiVisionAnalyzer:
    def __init__(self) -> None:
        self.model_id = DEFAULT_MODEL
        self.error: Optional[str] = None

    def available(self) -> bool:
        return bool(_get_api_key() and genai is not None and Image is not None)

    def analyze(
        self,
        image_path: str,
        allowed_condition_ids: List[str],
        crop_hint: Optional[str] = None,
        part_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        api_key = _get_api_key()
        if not api_key:
            return {"available": False, "error": "GEMINI_API_KEY/GOOGLE_API_KEY not set"}
        if genai is None or Image is None:
            return {"available": False, "error": "google-genai/Pillow not installed"}

        ids_list = "\n".join(f"- {cid}" for cid in sorted(allowed_condition_ids))
        hint_line = ""
        if crop_hint or part_hint:
            hint_line = f"\nUser hint (verify visually, ignore if clearly wrong): crop={crop_hint or 'none'}, part={part_hint or 'none'}."

        prompt = f"""You are an agricultural vision assistant for South India (Karnataka/Kerala).
Inspect the image carefully and return ONLY valid JSON with these exact keys:
{{
  "is_plant": true or false,
  "crop": "coconut" | "arecanut" | "black_pepper" | "banana" | "other",
  "part": "leaf" | "stem" | "nut" | "berry" | "crown" | "root" | "tree" | "unknown",
  "condition_id": "<exact ID from list below, or other:non_target_tree, or unknown>",
  "confidence": 0.0 to 1.0,
  "severity": "healthy" | "mild" | "moderate" | "severe" | "not_target" | "unknown",
  "affected_area_pct": 0 to 100,
  "visual_evidence": ["short observation 1", "short observation 2", "short observation 3"],
  "alternatives": [{{"condition_id": "<id>", "confidence": 0.0 to 1.0}}]
}}

Strict rules:
- If the image is NOT a plant/tree/leaf/stem/nut/fruit (e.g. screenshot, document, wall, person, object), set is_plant=false, crop="other", part="unknown", condition_id="unknown", confidence=0.0, severity="unknown".
- Do NOT invent pesticide or chemical dosages.
- Pick condition_id ONLY from this exact verified list (or "other:non_target_tree" / "unknown"):
{ids_list}
- Be honest with confidence: if blurry, far away, or ambiguous, lower confidence (< 0.5).{hint_line}"""

        try:
            client = genai.Client(api_key=api_key)
            img = Image.open(image_path).convert("RGB")
            resp = client.models.generate_content(
                model=self.model_id,
                contents=[img, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            raw = (resp.text or "").strip()
            parsed = json.loads(raw)
            parsed["available"] = True
            parsed["model_id"] = self.model_id
            return parsed
        except Exception as e:
            self.error = _redact_secrets(e)
            return {"available": False, "error": f"Gemini Vision failed: {_redact_secrets(e)}"}
