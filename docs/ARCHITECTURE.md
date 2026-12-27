# Agri-Cure MVP Architecture

## 1. Scope (MVP)
- Android-first Flutter app + FastAPI backend + ML inference service. Online-first.
- Phase-1 crops (4): `arecanut`, `coconut`, `black_pepper`, `banana`.
- Languages: EN + KN + ML. No forced login (optional local profile/phone OTP placeholder only for saved timeline/reminders).
- Capture UX: center-focus frame + tap-to-select + 1-tap confirm ("Detected: <crop/part> — Analyze this?"). Ignore background mixed plants.
- Reachable-part guidance: leaves, trunk/stem, fallen nuts/berries, base/root, optional zoomed crown (no drone).
- 2-stage vision: (1) detect/segment focal crop+part (2) disease/pest/nutrient/texture + severity.
- Low/mid confidence: ask 2-3 optional context questions, then re-rank.
- Treatments: verified DB only (ICAR/CPCRI/IISR/NRCB/KAU/UAS/CIBRC). `verification_needed` flag; never invent dosages.
- Cure tracking: tree/plot label + GPS, baseline, ghost-overlay rescan, severity delta -> `Cured|Improving|No Change|Worsening`.
- Not cured/worsening -> next verified step + 1-tap shareable Case Card for KVK/agronomist.
- Case card share. Consented pilot scans -> review queue.

## 2. Module Boundaries
| Module | Path | Responsibility |
|---|---|---|
| Mobile app | `app/` (Flutter) | Capture/UX, local cache, API client, scan history, tree labels, ghost-overlay rescan, case-card share, i18n (en/kn/ml). No ML weights required for MVP. |
| Backend API | `backend/` | Authless device/session flow, scan/diagnosis/followup APIs, treatment lookup, case-card, consent + review queue, orchestration. |
| ML | `ml/` | Stage-1 detector/segmenter (crop+part), Stage-2 classifier (condition+severity+texture), confidence calibration, recovery compare. Graceful fallback when weights missing. |
| Data | `data/` | Verified seed records (source-controlled), schema, taxonomy-aligned condition/treatment data. No secrets. |
| AI/Knowledge | `ai/` | `AgriKnowledgeGraph` (ConditionNode/TreatmentStep) for symptom/context reasoning, question selection, treatment retrieval/ranking, safety gating. |

Dependency rule: `app -> backend API`; `backend -> ml + ai + data`; `ai` reads verified data; `ml` outputs evidence only (no treatment text generation, no dosage invention).

## 3. Folder Layout
```text
agri-cure-ai/
  app/                         # Flutter app (Android-first)
    lib/{screens,widgets,services,models,l10n}/
  backend/
    main.py db.py models.py routes/ services/
  ml/
    detector_segmenter.py disease_severity.py recovery_compare.py context_fusion.py
  ai/
    knowledge_graph.py         # existing AgriKnowledgeGraph
  data/
    schema.json seed_data.json
  docs/
    TAXONOMY_AND_DATASETS.md
    ARCHITECTURE.md
  README.md
```

## 4. Core Data Models (align with `ai/knowledge_graph.py`)

### 4.1 Knowledge Graph (source of truth)
**ConditionNode** (existing concept)
- `id: str` (slug, e.g. `arecanut:mahali`)
- `crop: enum[arecanut,coconut,black_pepper,banana]`
- `name: str`
- `causal_group/pathogen_family/type`
- `affected_parts: str[]`
- `symptoms: str[]`
- `context_likelihood: {clue: multiplier}`
- `recheck_days: int`
- `treatments: TreatmentStep[]`
- `escalation_step: str`
- `sources: []`, `verification_needed: bool`

**TreatmentStep**
- `id/category/action/dosage_note/safety_note/waiting_period_days/source/verification_needed`
- **Rule:** dosage_note must be verified against source before field use when `verification_needed=true`. Never invent dosages.

### 4.2 Operational Models
**Scan**
- `id, device_id, image_path, captured_at, gps_lat?, gps_lng?, crop_hint?, part_hint?, consent_pilot(bool, default false), status[uploaded|processing|done|failed|queued_review], model_versions{}`

**Tree**
- `id, device_id, label, crop, gps_lat?, gps_lng?, notes?, created_at`

**Diagnosis**
- `id, scan_id, tree_id?, crop_pred, crop_conf, part_pred, part_conf, condition_id?, condition_name?, condition_conf, severity[unknown|mild|moderate|severe], affected_area_pct?, texture_notes[], alternatives[{condition_id,conf}], context_answers{}, needs_review, review_reason?, created_at`

**Treatment** (resolved plan)
- `id, diagnosis_id, condition_id, crop, steps[TreatmentStep snapshot], verification_needed, source_orgs[], disclaimer, created_at`

**FollowUp**
- `id, tree_id, baseline_diagnosis_id, followup_diagnosis_id, baseline_scan_id, followup_scan_id, baseline_severity, followup_severity, baseline_affected_area_pct, followup_affected_area_pct, severity_delta, yellowing_delta, lesion_delta, outcome[Cured|Improving|No Change|Worsening|Inconclusive], notes, created_at`

**CaseCard**
- `id, diagnosis_id, tree_id?, followup_id?, language[en|kn|ml], summary, image_refs[], treatment_step_ids[], share_text, created_at`

## 5. API Contracts (FastAPI, JSON)
Base: `/`. Auth: none for MVP; `X-Device-Id` header (opaque UUID) for ownership/rate-limit. Errors: `{"error":{"code","message","details?"}}`.

### `GET /health`
- `200`: `{"status":"ok","service":"agri-cure-api","version":"0.1.0","models":{"stage1":"fallback|<ver>","stage2":"fallback|<ver>"}}`

### `POST /detect`
Multipart: `image` (file, required), `crop_hint?`, `part_hint?`, `gps_lat?`, `gps_lng?`, `consent_pilot?` (bool), `device_id?`.
- `200`:
```json
{"scan_id":"uuid","diagnosis_id":"uuid","status":"done",
 "stage1":{"crop":"arecanut","crop_conf":0.93,"part":"nut","part_conf":0.88,"box":[x,y,w,h]},
 "stage2":{"condition_id":"arecanut:mahali","condition_name":"Mahali / Koleroga (Fruit Rot)","confidence":0.74,"severity":"moderate","affected_area_pct":18.5,"texture_notes":["water-soaked lesion"],"alternatives":[{"condition_id":"arecanut:yellow_leaf_disease","conf":0.11}]},
 "context_questions":[{"id":"heavy_monsoon_rain","question":{"en":"...","kn":"...","ml":"..."}, "type":"bool"}],
 "needs_review":false}
```
- Low/mid confidence (<0.75) or close top-2 => returns 2-3 context_questions, may set `needs_review`.

### `POST /diagnosis/{id}/context` (optional context re-rank)
Req: `{"answers":{"heavy_monsoon_rain":true,"spreading_nearby":false}}`
- `200`: updated diagnosis payload (same stage2 shape + `diagnosis_id`).

### `GET /diagnosis/{id}`
- `200`: full Diagnosis + Scan summary + treatment refs.

### `POST /followup/compare`
Req: `{"tree_id":"uuid","baseline_diagnosis_id":"uuid","followup_image":"(multipart or scan_id)","use_same_angle":true}`
- `200`: `{"followup_id":"uuid","outcome":"Improving","severity_delta":-1,"baseline_affected_area_pct":18.5,"followup_affected_area_pct":9.2,"yellowing_delta":-0.12,"lesion_delta":-0.08,"notes":"..."}`

### `GET /treatment/{crop}/{issue}`
`issue` = condition slug/id.
- `200`: `{"crop":"arecanut","condition_id":"arecanut:mahali","verification_needed":false,"source_orgs":["ICAR-CPCRI"],"steps":[{"category":"cultural","action":"...","dosage_note":"...","safety_note":"...","waiting_period_days":0,"source":"ICAR-CPCRI","verification_needed":false}],"disclaimer":"Follow label and local agriculture officer/KVK guidance. Dosage notes marked verification_needed must be verified before use."}`
- Behavior: verified records only; missing/unverified dosage => `dosage_note` instructs verification, `verification_needed:true`. No generated dosages.

### `GET /casecard/{id}`
- `200`: case card summary + images + treatment steps + share_text.

### Supporting
- `POST /trees` create tree/plot label (`label,crop,gps?`) -> Tree.
- `GET /trees/{id}/history` -> scans/diagnoses/followups.
- `POST /casecard` create from diagnosis/followup.

## 6. MVP Milestones
| M | Milestone | Exit criteria |
|---|---|---|
| M0 | Foundations | Repo layout, FastAPI `/health`, Flutter shell, i18n keys (EN/KN/ML), local run. |
| M1 | Data + KG | Taxonomy finalized for 4 crops; seed JSON aligned to KG; verification_needed workflow; no-dose-invention rule. |
| M2 | Capture + Detect | Flutter center-focus/tap-select/1-tap confirm; `/detect` stage-1 crop/part (fallback ok). |
| M3 | Diagnose + Context | Stage-2 condition/severity/texture; 2-3 context questions on low/mid confidence. |
| M4 | Treatment + Safety | `/treatment/{crop}/{issue}` serves verified steps only; source+verification display; referral/safety fallback. |
| M5 | Tracking + Case Card | Tree/GPS baseline, ghost-overlay rescan, `/followup/compare` outcome; case card share. |
| M6 | Pilot Review Loop | Consent gate, pilot scans to review queue, review labels feed dataset backlog. |

## 7. Safety / Verification Rules
- **Never invent dosages, concentrations, mixes, or intervals.** Only display dosage text from verified source records.
- Every treatment step carries `source` and `verification_needed`; UI shows source org and "Verify locally" when needed.
- Allowed primary source orgs: ICAR, CPCRI, IISR, NRCB, KAU, UAS, CIBRC.
- If no verified treatment/dose: show cultural/verified steps + KVK/agronomist referral; do not guess.
- Diagnosis is decision support, not a final prescription. Show confidence and alternatives.
- Low/mid confidence -> ask 2-3 context questions; still low -> `needs_review=true`, no strong treatment claim.
- Pesticide/safety: include PPE/waiting period only when present in verified source; otherwise omit and advise local officer.
- Review queue for consented pilot scans; human review before promoting new treatment data to verified.

## 8. Offline / Online Notes
- **Online-first (MVP):** inference, diagnosis, treatment lookup, followup compare via API.
- **On-device:** capture UI, tree labels, recent scan/case-card cache, queued upload when online (consent-gated).
- **Cached read-only:** last-fetched verified treatment cards per crop/issue + disclaimer; marked with fetch date.
- **Not offline in MVP:** model inference, new treatment publication, review-queue processing.
- **Privacy/consent:** GPS and pilot upload opt-in; no forced login; random device id; user can delete local history.
