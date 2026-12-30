# Agri-Cure 🌱

[![Status: Work in Progress](https://img.shields.io/badge/status-work%20in%20progress-amber)](#project-status)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Phase 1: MVP Prototype](https://img.shields.io/badge/stage-early%20MVP%20prototype-blue)](#project-status)

**Open-source AI crop & plant health assistant for South Indian plantations** — Android-first (**Flutter**), online-first (**FastAPI + PyTorch + Zero-Shot CLIP + optional Gemini Vision**), grounded strictly in **verified ICAR / CPCRI / IISR / NRCB treatment guidelines**.

> **Project status — Early Prototype (Not Production-Ready):** Agri-Cure is currently under active development as a **Phase 1 MVP prototype**. Core architecture, backend APIs, local training pipelines, and Flutter UI are working, but **real-world field validation, model calibration, dosage verification, and production hardening are still in progress**. Contributions and field testing feedback are welcome!

> **Safety notice:** Agri-Cure is **decision-support software**, not a prescription. It **never invents chemical dosages** — treatments come exclusively from structured verified records in `data/seed_data.json` with explicit `source` and `verification_needed` flags.

---

## Project Status

| Area | Status | Notes |
|---|---|---|
| **FastAPI backend + SQLite (WAL)** | Working MVP | `/health`, `/detect`, `/diagnosis`, `/treatment`, `/followup/compare`, `/trees`, `/casecard` |
| **Flutter Android app (`EN / KN / ML`)** | Early Prototype | Adjustable 3×3 focus grid, live camera/gallery upload, low-confidence warnings |
| **Local DL model (`MobileNetV3-Large v4`)** | Prototype | Calibrated (`T=0.6103`, Colab T4): `99.74%` val / `99.65%` test acc, **Test ECE `0.0373 → 0.0024` (−93.7%)** across 31 classes *(add `kerala_tree_leaves/` for 32-class OOD rerun)* |
| **Zero-Shot CLIP + Few-Shot matcher** | Prototype | Softened plant gate (`0.25`) + bark/dry-nut prompts; rejects non-plants (screenshots/documents) & assists crop/part detection |
| **Hybrid Gemini Vision (`gemini-3.5-flash-lite`)** | Wired (Optional) | Requires your own `GEMINI_API_KEY` from Google AI Studio |
| **Verified ICAR/CPCRI treatment DB** | Partial / Needs Review | 52 records structured; entries marked `verification_needed: true` require official label/KVK review |
| **Field pilot & before/after cure dataset** | Not Started | Real farm images & recovery pairs still to be collected |
| **Auth (Phone OTP / Google) & Cloud sync** | Planned | Currently anonymous local MVP |

---

## Phase 1 Scope (Multi-Tier Intercrop Cluster)
- **Crops:** **Arecanut** • **Coconut** • **Black Pepper** • **Banana** *(modular design to add more Indian commercial & food crops later)*
- **Region & Languages:** Karnataka / Kerala — **English**, **Kannada (ಕನ್ನಡ)**, **Malayalam (മലയാളം)**
- **Zero-training UX:** Point camera → drag/resize the **3×3 adjustable focus grid** to isolate one plant part → 1-tap confirm → diagnosis + verified treatment + follow-up cure tracking

---

## Key Features
- **Interactive Adjustable Focus Grid:** Drag to move, resize via 4 corner handles, tap to recenter, `BoxFit.contain` pixel-exact cropping sent to the backend.
- **Multi-Layer Hybrid Vision Pipeline:**
  1. **Optional Gemini Vision (`gemini-2.5-flash`)** — env-gated by `GEMINI_API_KEY`, sees real-world phone photos in any lighting/angle/distance; strictly mapped to verified `seed_data.json` IDs.
  2. **Zero-Shot `CLIP` (`openai/clip-vit-base-patch32`)** — semantic plant vs. non-plant gate (rejects screenshots, documents, walls), crop/part identification, and **Few-Shot prototype matcher** (`enroll_few_shot()`).
  3. **Trained Local Classifier (`MobileNetV3-Large`, 32 classes)** — trained on leak-free, MD5-deduplicated datasets across all 4 Phase 1 crops + healthy states (`arecanut`, `coconut`, `black_pepper`, `banana`) + out-of-scope Kerala tree leaves (`other:non_target_tree`).
  4. **Honest Low-Confidence Gate (`< 45%`)** — flags uncertain scans transparently instead of displaying fake confident diagnoses.
- **Verified Knowledge Graph (`ai/knowledge_graph.py`):** Models **Crop ↔ Part ↔ Condition ↔ Context Clues ↔ Verified Treatment ↔ Intercrop Shared-Pathogen Risk** (e.g., *Phytophthora* risk across arecanut, coconut, and black pepper).
- **Follow-Up Cure Verification & KVK Case Card:** Ghost-overlay re-scan, severity delta (`Cured / Improving / No Change / Worsening`), and 1-tap shareable Case Card for agronomists / Krishi Vigyan Kendra (KVK).
- **Consented Pilot Data Flywheel:** Optional `consent_pilot` checkbox queues scans into SQLite `review_queue` for expert labeling (no forced login for instant scans).

---

## Architecture
```text
agri-cure-ai/
├── app/                     # Flutter Android-first mobile app (EN / KN / ML)
│   └── lib/
│       ├── l10n/            # English, Kannada, Malayalam strings
│       ├── screens/         # Scan, Result & Treatment, Timeline, Case Card
│       ├── services/        # Multipart FastAPI client
│       └── widgets/         # Interactive 3x3 adjustable FocusFrame + GhostOverlay
├── backend/                 # FastAPI + SQLite (WAL) API server
│   ├── main.py              # /health, /detect, /diagnosis, /followup/compare, /treatment, /casecard
│   └── db.py                # Local SQLite schema + consented review_queue
├── ml/                      # Modular AI & deep learning pipeline
│   ├── gemini_vision.py     # Optional hybrid Gemini Vision analyzer
│   ├── zero_shot_clip.py    # Zero-Shot CLIP gate/crop/part + Few-Shot matcher
│   ├── predict_dl.py        # MobileNetV3-Large / EfficientNetV2-S loader
│   ├── detector_segmenter.py# Stage-1 focal detector hook (safe unknown fallback)
│   ├── disease_severity.py  # OpenCV severity/texture + HSV fallback plant gate
│   ├── recovery_compare.py  # Before/after severity delta scoring
│   ├── context_fusion.py    # Multimodal context question re-ranking
│   └── train_v3_all4crops.py# Zero-copy, leak-free 32-class GPU trainer
├── ai/
│   └── knowledge_graph.py   # Crop-part-disease-treatment-intercrop graph
├── data/
│   ├── schema.json          # Verified DB JSON schema
│   └── seed_data.json       # 52 verified-source condition records (4 crops)
├── weights/                 # Class lists & evaluation reports (*.pt gitignored)
└── docs/
    ├── ARCHITECTURE.md
    ├── TAXONOMY_AND_DATASETS.md
    └── DATASET_CATALOG_LOCAL.md
```

---

## Model Evaluation Summary (`v3`, `MobileNetV3-Large`)
From `weights/eval_report_v3.json` (zero-copy MD5-deduplicated split; `332` duplicates removed):
- **Classes:** `32` *(Arecanut `9`, Coconut `9`, Black Pepper `6`, Banana `7`, Non-target tree `1`)*
- **Split:** `train = 6,815` • `val = 1,172` • `test = 1,176`
- **Validation Accuracy / Macro-F1:** `99.66%` / `99.75%`
- **Held-Out Test Accuracy / Macro-F1:** `99.91%` / `98.92%`
- **Generalization Gap (`train - val`):** `-0.0008`

> *Note:* High Kaggle validation accuracy does **not** guarantee identical accuracy on arbitrary phone photos due to real-world camera domain shift. For best real-phone accuracy, enable **Gemini Vision** via `GEMINI_API_KEY` and/or enroll real phone examples with `ZeroShotCLIP.enroll_few_shot()`.

---

## Quick Start (Windows PowerShell)

### 1. Backend Setup
```powershell
git clone https://github.com/SathvikBRao13/agricure.git
cd agricure
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: enable live Gemini Vision (get a free key at https://aistudio.google.com/apikey)
# $env:GEMINI_API_KEY="AIza_YOUR_KEY"

python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```
- Health check: `http://localhost:8000/health`
- Interactive API docs: `http://localhost:8000/docs`

### 2. Flutter Android App
```powershell
cd app
flutter pub get
flutter doctor

# For a real Android phone over USB (maps phone port 8000 -> PC localhost:8000):
adb reverse tcp:8000 tcp:8000
flutter run
```
*(For Android Emulator, update `kDefaultApiBaseUrl` in `app/lib/services/api_service.dart` to `http://10.0.2.2:8000`.)*

---

## API Endpoints
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Server health, loaded DL model & Gemini status |
| `POST` | `/detect` | Multipart image + optional `focus_x/y/w/h`, `crop_hint`, `part_hint`, `consent_pilot` |
| `POST` | `/diagnosis/{id}/context` | Re-rank top candidates using 2–3 context answers |
| `GET` | `/diagnosis/{id}` | Retrieve diagnosis + verified treatment |
| `GET` | `/treatment/{crop}/{issue}` | Direct verified treatment lookup |
| `POST` | `/followup/compare` | Compare follow-up image against baseline diagnosis |
| `POST` / `GET` | `/trees`, `/trees/{id}/history` | Track individual tree/plot scan timelines |
| `POST` / `GET` | `/casecard`, `/casecard/{id}` | Generate shareable KVK/agronomist escalation summary |

---

## Datasets & Attribution
Training data is **not** bundled in this repository (gitignored in `data/raw/`). Referenced public Kaggle datasets:
- **Arecanut:** `sumanthsadiga/arecanut-plant-disease-dataset` (CC BY-NC-SA 4.0)
- **Coconut:** `nagabushan/coconut-tree-disease-dataset` & `lakshanx/infected-and-healthy-coconut-leaves-dataset`
- **Black Pepper:** `adithyantg/black-pepper-leaf-disease-mini-dataset` & `udi17live/black-pepper-leaf-blight-and-yellow-mottle-virus`
- **Banana:** `sujaykapadnis/banana-disease-recognition-dataset`
- **Out-of-scope trees:** Kerala Tree Leaf Image Dataset (healthy species-ID reference)
- **Verified treatment sources:** ICAR–CPCRI, ICAR–IISR, ICAR–NRCB, KAU, UAS, CIBRC

See `docs/TAXONOMY_AND_DATASETS.md` and `docs/DATASET_CATALOG_LOCAL.md` for details.

---

## Roadmap
- Collect real South Indian field photos & before/after recovery pairs during pilot.
- Upgrade recovery comparison to a dedicated **Siamese / change-detection** network.
- Expand beyond Phase 1 crops (coffee, rubber, cashew, cardamom, rice, tomato, chilli).
- Add optional Firebase Phone OTP / Google Sign-In for cloud-synced timelines & reminders.
- Add native Kannada & Malayalam TTS read-aloud for accessibility.

---

## License
Released under the [MIT License](LICENSE).
