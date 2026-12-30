"""Zero-shot CLIP (openai/clip-vit-base-patch32) + Few-shot prototype matcher.

Provides:
  1. Zero-shot plant vs. non-plant gate (rejects screenshots, documents, walls,
     faces, objects while accepting dark/brown palm stems, nuts, roots & leaves).
  2. Zero-shot crop & plant-part identification (coconut/arecanut/black_pepper/banana
     and leaf/stem/nut/berry/crown/root).
  3. Few-shot prototype enrollment & cosine similarity matching (5-10 real phone
     photos -> instant recognition with ZERO retraining).

Runs fast (~25ms) on RTX 3050 CUDA GPU; falls back gracefully if unavailable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    Image = None  # type: ignore
    CLIPModel = None  # type: ignore
    CLIPProcessor = None  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
PROTO_PATH = ROOT / "weights" / "few_shot_prototypes.json"
DEFAULT_CLIP_ID = "openai/clip-vit-base-patch32"

PLANT_PROMPTS = [
    "a close-up photo of a green plant leaf",
    "a photo of a coconut palm tree trunk or stem bark",
    "a photo of an arecanut palm tree trunk or betel nut",
    "a photo of a coconut fruit or nut on a tree or ground",
    "a photo of a banana plant leaf or fruit bunch",
    "a photo of a black pepper vine leaf or berries",
    "a photo of a diseased or yellowing plant leaf or rotting stem",
    "a photo of plant roots or palm tree base",
    "a close-up photo of brown tree bark, wood texture, or palm stem",
    "a close-up photo of a dry brown arecanut or coconut nut",
    "a shaded close-up photo of a dark palm trunk or tree bark in low light",
    "a dark close-up photo of a plant part taken on a phone camera",
    "a close-up photo of a shaded palm tree trunk or bark",
    "a close-up photo of exposed tree roots at a palm base (close-up)",
    "a close-up photo of a dry arecanut or coconut nut on the ground",
]
NON_PLANT_PROMPTS = [
    "a screenshot of a webpage, app screen, or text table",
    "a photo of a printed document, paper, or book page",
    "a photo of an indoor room wall, floor, or furniture",
    "a photo of a human face or person selfie",
    "a photo of a car, electronics, laptop, or household object",
    "a photo of food on a plate or empty blank background",
]

CROP_PROMPTS: List[Tuple[str, str]] = [
    ("coconut", "a photo of a coconut palm tree, coconut leaf, coconut trunk, or coconut nut"),
    ("arecanut", "a photo of an arecanut betel nut palm tree, areca nut, or areca trunk"),
    ("black_pepper", "a photo of a black pepper vine, pepper leaves, or pepper berry spike"),
    ("banana", "a photo of a banana plant, broad banana leaf, or banana bunch"),
    ("other", "a photo of some other tree, flower, grass, or unrelated plant"),
]

PART_PROMPTS: List[Tuple[str, str]] = [
    ("leaf", "a close-up photo of a plant leaf or palm frond"),
    ("stem", "a close-up photo of a tree trunk, bark, or woody stem"),
    ("nut", "a close-up photo of a coconut or arecanut fruit nut"),
    ("berry", "a close-up photo of small black pepper berries or fruit spike"),
    ("crown", "a photo of the top crown or central bud of a palm tree"),
    ("root", "a photo of the base of a tree trunk meeting soil and roots"),
]


class ZeroShotCLIP:
    def __init__(self, model_id: str = DEFAULT_CLIP_ID) -> None:
        self.model_id = model_id
        self.model = None
        self.processor = None
        self.device = None
        self.error: Optional[str] = None
        self._loaded = False
        self._text_cache: Dict[Tuple[str, ...], Any] = {}
        self._prototypes: Dict[str, List[float]] = {}
        self._load_prototypes()

    def available(self) -> bool:
        return self._loaded and self.model is not None and self.processor is not None

    def ensure_loaded(self) -> bool:
        if self._loaded:
            return True
        if torch is None or CLIPModel is None or CLIPProcessor is None or Image is None:
            self.error = "transformers/torch/PIL not installed"
            return False
        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.processor = CLIPProcessor.from_pretrained(self.model_id)
            self.model = CLIPModel.from_pretrained(self.model_id).to(self.device)
            self.model.eval()
            self._loaded = True
            self.error = None
            return True
        except Exception as e:
            self.error = f"CLIP load failed: {e}"
            return False

    def _load_prototypes(self) -> None:
        if PROTO_PATH.exists():
            try:
                data = json.loads(PROTO_PATH.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._prototypes = data
            except Exception:
                self._prototypes = {}

    @torch.no_grad()
    def _encode_image(self, image_path: str):
        img = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        feats = self.model.get_image_features(**inputs)
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output
        return feats / feats.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def _encode_texts(self, texts: List[str]):
        key = tuple(texts)
        if key not in self._text_cache:
            inputs = self.processor(text=texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
            feats = self.model.get_text_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output
            self._text_cache[key] = feats / feats.norm(dim=-1, keepdim=True)
        return self._text_cache[key]

    @torch.no_grad()
    def _score_prompts(self, img_feat, prompts: List[str]) -> List[float]:
        txt_feat = self._encode_texts(prompts)
        logits = (img_feat @ txt_feat.T) * 100.0
        probs = torch.softmax(logits, dim=-1)[0]
        return probs.detach().cpu().tolist()

    def analyze(self, image_path: str) -> Dict[str, Any]:
        """Run zero-shot plant gate + crop + part + optional few-shot match."""
        if not self.ensure_loaded():
            return {"available": False, "error": self.error}
        img_feat = self._encode_image(image_path)

        # 1) Plant vs. non-plant probability
        all_gate = PLANT_PROMPTS + NON_PLANT_PROMPTS
        gate_probs = self._score_prompts(img_feat, all_gate)
        plant_prob = float(sum(gate_probs[: len(PLANT_PROMPTS)]))
        plant_threshold = 0.25  # only hard-reject if plant_prob < 0.25
        is_plant = plant_prob >= plant_threshold

        # 2) Crop zero-shot
        crop_labels = [k for k, _ in CROP_PROMPTS]
        crop_probs = self._score_prompts(img_feat, [p for _, p in CROP_PROMPTS])
        best_crop_i = max(range(len(crop_probs)), key=lambda i: crop_probs[i])
        crop_pred = crop_labels[best_crop_i]
        crop_conf = float(crop_probs[best_crop_i])

        # 3) Part zero-shot
        part_labels = [k for k, _ in PART_PROMPTS]
        part_probs = self._score_prompts(img_feat, [p for _, p in PART_PROMPTS])
        best_part_i = max(range(len(part_probs)), key=lambda i: part_probs[i])
        part_pred = part_labels[best_part_i]
        part_conf = float(part_probs[best_part_i])

        # 4) Few-shot cosine match (if user enrolled prototypes)
        few_shot_match = None
        if self._prototypes:
            vec = img_feat[0].detach().cpu()
            best_cid, best_sim = None, -1.0
            for cid, proto in self._prototypes.items():
                pt = torch.tensor(proto, dtype=vec.dtype)
                sim = float(torch.dot(vec, pt).item())
                if sim > best_sim:
                    best_cid, best_sim = cid, sim
            if best_cid is not None:
                few_shot_match = {"condition_id": best_cid, "cosine_sim": round(best_sim, 4)}

        result = {
            "available": True,
            "model_id": self.model_id,
            "device": str(self.device),
            "is_plant": is_plant,
            "plant_prob": round(plant_prob, 4),
            "plant_threshold": plant_threshold,
            "crop": crop_pred,
            "crop_conf": round(crop_conf, 4),
            "part": part_pred,
            "part_conf": round(part_conf, 4),
            "few_shot": few_shot_match,
        }
        reason = (
            f"plant_prob={plant_prob:.4f} {'>=' if is_plant else '<'} threshold={plant_threshold:.2f}; "
            f"top_crop={crop_pred}({crop_conf:.3f}) top_part={part_pred}({part_conf:.3f})"
        )
        print(
            f"[PLANT_GATE] gate=clip is_plant={is_plant} plant_prob={plant_prob:.4f} "
            f"threshold={plant_threshold:.2f} crop={crop_pred} crop_conf={crop_conf:.4f} "
            f"part={part_pred} part_conf={part_conf:.4f} reason={reason}",
            flush=True,
        )
        return result

    def enroll_few_shot(self, condition_id: str, image_paths: List[str]) -> Dict[str, Any]:
        """Enroll 1-10 real phone photos for instant zero-retrain recognition."""
        if not self.ensure_loaded():
            raise RuntimeError(self.error or "CLIP unavailable")
        vecs = [self._encode_image(p)[0].detach().cpu() for p in image_paths]
        mean_vec = torch.stack(vecs, dim=0).mean(dim=0)
        mean_vec = mean_vec / mean_vec.norm()
        self._prototypes[condition_id] = [round(float(x), 6) for x in mean_vec.tolist()]
        PROTO_PATH.parent.mkdir(parents=True, exist_ok=True)
        PROTO_PATH.write_text(json.dumps(self._prototypes, indent=2), encoding="utf-8")
        return {"condition_id": condition_id, "num_examples": len(vecs), "saved_to": str(PROTO_PATH)}
