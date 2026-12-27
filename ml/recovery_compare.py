"""Cure tracking: compare baseline vs follow-up scan.

MVP uses classical CV deltas (affected/yellowing/lesion area) and returns
Cured/Improving/No Change/Worsening/Inconclusive. Ghost-overlay alignment is
a UI feature; backend compares metrics from the two images.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .disease_severity import estimate_symptom_metrics


@dataclass
class RecoveryResult:
    baseline_metrics: Dict[str, Any]
    followup_metrics: Dict[str, Any]
    severity_delta: int
    affected_area_delta: float
    yellowing_delta: float
    lesion_delta: float
    outcome: str
    notes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline": self.baseline_metrics,
            "followup": self.followup_metrics,
            "severity_delta": self.severity_delta,
            "affected_area_delta": round(self.affected_area_delta, 2),
            "yellowing_delta": round(self.yellowing_delta, 2),
            "lesion_delta": round(self.lesion_delta, 2),
            "outcome": self.outcome,
            "notes": self.notes,
        }


_SEV_RANK = {"healthy_or_unclear": 0, "mild": 1, "moderate": 2, "severe": 3, "unknown": 1}


def _rank_from_pct(pct: float) -> int:
    if pct < 1.0: return 0
    if pct < 10.0: return 1
    if pct < 30.0: return 2
    return 3


def compare_recovery(baseline_image: str, followup_image: str,
                     baseline_box: Optional[List[int]] = None,
                     followup_box: Optional[List[int]] = None) -> RecoveryResult:
    b = estimate_symptom_metrics(baseline_image, baseline_box)
    f = estimate_symptom_metrics(followup_image, followup_box)
    b_rank = _rank_from_pct(b["affected_area_pct"])
    f_rank = _rank_from_pct(f["affected_area_pct"])
    sev_delta = f_rank - b_rank  # negative is better
    a_delta = f["affected_area_pct"] - b["affected_area_pct"]
    y_delta = f["yellowing_pct"] - b["yellowing_pct"]
    l_delta = f["lesion_pct"] - b["lesion_pct"]

    notes: List[str] = []
    # inconclusive if images unreadable or metrics missing
    if b.get("model_version") == "fallback-unreadable" or f.get("model_version") == "fallback-unreadable":
        outcome = "Inconclusive"
        notes.append("One or both images unreadable; retake with clear focus.")
    else:
        # weighted delta score
        score = (a_delta * 0.5) + (y_delta * 0.2) + (l_delta * 0.3)
        if f_rank == 0 and b_rank == 0:
            outcome = "No Change"
            notes.append("No strong symptoms detected in either scan.")
        elif score <= -3.0 or sev_delta < 0:
            outcome = "Cured" if f_rank == 0 else "Improving"
            notes.append("Affected area/lesion signals reduced.")
        elif score >= 3.0 or sev_delta > 0:
            outcome = "Worsening"
            notes.append("Affected area/lesion signals increased.")
        else:
            outcome = "No Change"
            notes.append("No significant change detected; continue monitoring.")
    # guidance
    if outcome in ("Worsening", "No Change"):
        notes.append("If not improving, follow next verified step and consider sharing Case Card with KVK/agronomist.")
    return RecoveryResult(
        baseline_metrics=b, followup_metrics=f, severity_delta=sev_delta,
        affected_area_delta=a_delta, yellowing_delta=y_delta, lesion_delta=l_delta,
        outcome=outcome, notes=notes,
    )