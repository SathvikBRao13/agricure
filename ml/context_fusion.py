"""Fuse image priors with farmer context answers.

Wraps ai.knowledge_graph.AgriKnowledgeGraph.fuse_multimodal_probs and also
selects 2-3 clarifying questions when confidence is low/mid or top-2 are close.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


CONFIDENCE_ASK_THRESHOLD = 0.75
CLOSE_MARGIN = 0.15


def should_ask_questions(alternatives: List[Dict[str, Any]], top_confidence: float) -> bool:
    if top_confidence < CONFIDENCE_ASK_THRESHOLD:
        return True
    if len(alternatives) >= 1:
        second = float(alternatives[0].get("conf", 0.0))
        if (top_confidence - second) <= CLOSE_MARGIN:
            return True
    return False


def select_questions(condition_candidates: List[Dict[str, Any]], seed_questions: List[Dict[str, Any]], max_q: int = 3) -> List[Dict[str, Any]]:
    """Pick up to 3 questions most relevant to candidate context_likelihood keys."""
    keys: Dict[str, int] = {}
    for c in condition_candidates:
        for k in (c.get("context_likelihood") or {}).keys():
            keys[k] = keys.get(k, 0) + 1
    ranked_keys = sorted(keys.keys(), key=lambda k: keys[k], reverse=True)
    selected: List[Dict[str, Any]] = []
    q_by_id = {q["id"]: q for q in seed_questions}
    for k in ranked_keys:
        if k in q_by_id:
            selected.append(q_by_id[k])
        if len(selected) >= max_q:
            break
    # fill with defaults if needed
    for q in seed_questions:
        if len(selected) >= max_q:
            break
        if q["id"] not in {s["id"] for s in selected}:
            selected.append(q)
    return selected[:max_q]


def fuse_with_graph(graph: Any, vision_probs: Dict[str, float], context_answers: Dict[str, bool]) -> List[Dict[str, Any]]:
    ranked = graph.fuse_multimodal_probs(vision_probs, context_answers)
    out = []
    for node, prob in ranked:
        out.append({
            "condition_id": node.id,
            "condition_name": node.name,
            "crop": node.crop,
            "confidence": round(float(prob), 4),
            "causal_group": node.causal_group,
            "affected_parts": list(node.affected_parts),
            "symptoms": list(node.symptoms),
        })
    return out