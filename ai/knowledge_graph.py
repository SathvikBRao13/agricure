"""Crop-Disease-Context-Treatment Knowledge Graph & Intercrop Relationship Engine.

Models the real agricultural relationships between:
  Crop <-> PlantPart <-> Condition <-> CausalGroup (fungal/viral/pest/nutrient)
  Condition <-> ContextClue (weather, age, spread, moisture)
  Condition <-> VerifiedTreatment (organic, fertilizer, chemical, source, safety)
  Intercrop shared-pathogen risk (e.g., Phytophthora across arecanut, coconut, pepper)

Uses only Python stdlib so it runs anywhere as a v1 prototype and maps cleanly
onto Neo4j / PyTorch Geometric GNNs in v2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class TreatmentStep:
    category: str  # "organic", "fertilizer", "chemical", "cultural"
    action: str
    dosage_note: str
    safety_note: str
    waiting_period_days: int
    source: str  # e.g., "ICAR-CPCRI", "ICAR-IISR", "ICAR-NRCB"


@dataclass(frozen=True)
class ConditionNode:
    id: str
    crop: str
    name: str
    causal_group: str  # "fungal", "phytoplasma", "viral", "bacterial", "pest", "nutrient"
    pathogen_family: str  # used to link shared risks across intercrops
    affected_parts: Tuple[str, ...]
    symptoms: Tuple[str, ...]
    # Maps context clue key -> likelihood multiplier when clue is True
    context_likelihood: Dict[str, float]
    recheck_days: int
    treatments: Tuple[TreatmentStep, ...]
    escalation_step: str


@dataclass
class IntercropRisk:
    source_crop: str
    source_condition: str
    nearby_crop: str
    nearby_condition: str
    shared_pathogen_family: str
    reason: str


class AgriKnowledgeGraph:
    """In-memory graph connecting crops, parts, diseases, context clues & treatments."""

    def __init__(self) -> None:
        self.conditions: Dict[str, ConditionNode] = {}
        self.crop_index: Dict[str, List[str]] = {}
        self._seed_phase1_graph()

    def add_condition(self, node: ConditionNode) -> None:
        self.conditions[node.id] = node
        self.crop_index.setdefault(node.crop.lower(), []).append(node.id)

    def _seed_phase1_graph(self) -> None:
        nodes = [
            # --- ARECANUT ---
            ConditionNode(
                id="arecanut:mahali",
                crop="arecanut",
                name="Mahali / Koleroga (Fruit Rot)",
                causal_group="fungal",
                pathogen_family="phytophthora",
                affected_parts=("nut", "bunch", "crown"),
                symptoms=("dark water-soaked nut lesions", "nut drop", "white mycelial growth"),
                context_likelihood={"heavy_monsoon_rain": 2.4, "high_humidity": 1.8, "spreading_nearby": 1.6},
                recheck_days=14,
                treatments=(
                    TreatmentStep(
                        category="cultural",
                        action="Collect and destroy fallen infected nuts; keep crown clean before monsoon.",
                        dosage_note="Sanitation only",
                        safety_note="Wear gloves when handling rotting bunches.",
                        waiting_period_days=0,
                        source="ICAR-CPCRI",
                    ),
                    TreatmentStep(
                        category="chemical",
                        action="Prophylactic Bordeaux mixture spray on bunches before/during monsoon.",
                        dosage_note="Verify exact dilution (typically 1%) against local CPCRI advisory before spraying.",
                        safety_note="Use eye protection, mask, and avoid spraying in high wind.",
                        waiting_period_days=15,
                        source="ICAR-CPCRI",
                    ),
                ),
                escalation_step="Send bunch & fallen nut photos to nearest KVK / CPCRI advisory if nut drop continues.",
            ),
            ConditionNode(
                id="arecanut:yellow_leaf_disease",
                crop="arecanut",
                name="Yellow Leaf Disease (YLD)",
                causal_group="phytoplasma",
                pathogen_family="phytoplasma",
                affected_parts=("leaf", "frond", "crown"),
                symptoms=("yellowing from leaf tips", "necrotic patches", "reduced nut size"),
                context_likelihood={"gradual_over_months": 2.2, "mature_tree": 1.4, "heavy_monsoon_rain": 0.9},
                recheck_days=30,
                treatments=(
                    TreatmentStep(
                        category="fertilizer",
                        action="Balanced NPK + organic manure + micronutrients (Mg/Zn/B) based on soil test.",
                        dosage_note="Follow soil-test card & state university Package of Practices.",
                        safety_note="Apply in moist root basin away from trunk collar.",
                        waiting_period_days=0,
                        source="ICAR-CPCRI",
                    ),
                    TreatmentStep(
                        category="cultural",
                        action="Improve drainage and manage insect vectors; avoid waterlogging.",
                        dosage_note="Drainage trenching",
                        safety_note="Standard farm safety.",
                        waiting_period_days=0,
                        source="ICAR-CPCRI",
                    ),
                ),
                escalation_step="No chemical cure for phytoplasma; escalate for soil test and KVK palm inspection.",
            ),
            ConditionNode(
                id="arecanut:n_deficiency",
                crop="arecanut",
                name="Nitrogen / Nutrient Deficiency",
                causal_group="nutrient",
                pathogen_family="nutrient_deficiency",
                affected_parts=("leaf", "frond"),
                symptoms=("uniform pale yellowing on older fronds", "slow growth"),
                context_likelihood={"gradual_over_months": 1.6, "heavy_monsoon_rain": 0.7, "spreading_nearby": 0.8},
                recheck_days=30,
                treatments=(
                    TreatmentStep(
                        category="fertilizer",
                        action="Split application of farmyard manure / compost + recommended nitrogen source.",
                        dosage_note="Follow state agricultural university dosage by palm age & soil test.",
                        safety_note="Do not over-apply during dry spells or heavy runoff.",
                        waiting_period_days=0,
                        source="UAS Dharwad / KAU",
                    ),
                ),
                escalation_step="If yellowing persists after balanced feeding, schedule a soil & leaf nutrient test.",
            ),
            # --- COCONUT ---
            ConditionNode(
                id="coconut:bud_rot",
                crop="coconut",
                name="Bud Rot",
                causal_group="fungal",
                pathogen_family="phytophthora",
                affected_parts=("crown", "spindle", "leaf"),
                symptoms=("yellowing drooping spindle leaf", "foul-smelling soft rot at bud"),
                context_likelihood={"heavy_monsoon_rain": 2.5, "young_tree": 1.5, "high_humidity": 1.8},
                recheck_days=14,
                treatments=(
                    TreatmentStep(
                        category="cultural",
                        action="Remove and safely destroy rotting spindle tissue early to save the palm.",
                        dosage_note="Surgical sanitation",
                        safety_note="Use trained climber with safety harness and clean tools.",
                        waiting_period_days=0,
                        source="ICAR-CPCRI",
                    ),
                    TreatmentStep(
                        category="chemical",
                        action="Apply recommended copper-based paste/protectant as advised by CPCRI.",
                        dosage_note="Verify exact CPCRI dilution before application.",
                        safety_note="Gloves, mask, and eye protection required.",
                        waiting_period_days=21,
                        source="ICAR-CPCRI",
                    ),
                ),
                escalation_step="Urgent KVK escalation if heartwood rot has progressed downward.",
            ),
            ConditionNode(
                id="coconut:rhinoceros_beetle",
                crop="coconut",
                name="Rhinoceros Beetle Damage",
                causal_group="pest",
                pathogen_family="beetle_pest",
                affected_parts=("leaf", "frond", "crown"),
                symptoms=("V-shaped geometric cuts on fronds", "bored unopened spindle"),
                context_likelihood={"organic_debris_nearby": 2.0, "spreading_nearby": 1.5},
                recheck_days=21,
                treatments=(
                    TreatmentStep(
                        category="organic",
                        action="Clean breeding sites (decaying logs/manure pits); use pheromone traps & Metarhizium.",
                        dosage_note="Follow trap/biocontrol manufacturer & CPCRI guidelines.",
                        safety_note="Standard handling gloves for biocontrol agents.",
                        waiting_period_days=0,
                        source="ICAR-CPCRI",
                    ),
                ),
                escalation_step="Inspect nearby palms for red palm weevil secondary entry and alert KVK.",
            ),
            # --- BLACK PEPPER ---
            ConditionNode(
                id="black_pepper:quick_wilt",
                crop="black_pepper",
                name="Quick Wilt / Foot Rot",
                causal_group="fungal",
                pathogen_family="phytophthora",
                affected_parts=("leaf", "vine", "collar", "root"),
                symptoms=("water-soaked black leaf lesions", "rapid yellowing and defoliation", "collar rot"),
                context_likelihood={"heavy_monsoon_rain": 2.6, "waterlogging": 2.2, "spreading_nearby": 1.9},
                recheck_days=10,
                treatments=(
                    TreatmentStep(
                        category="cultural",
                        action="Improve drainage, avoid root injury, prune lower touching runner shoots.",
                        dosage_note="Cultural prevention",
                        safety_note="Disinfect pruning tools between vines.",
                        waiting_period_days=0,
                        source="ICAR-IISR",
                    ),
                    TreatmentStep(
                        category="organic",
                        action="Apply Trichoderma-enriched organic manure around the root basin.",
                        dosage_note="Verify IISR recommended rate per vine.",
                        safety_note="Keep soil moist for biocontrol survival.",
                        waiting_period_days=0,
                        source="ICAR-IISR",
                    ),
                ),
                escalation_step="Isolate severely wilted vines and send collar/root photos to IISR / KVK.",
            ),
            # --- BANANA ---
            ConditionNode(
                id="banana:sigatoka",
                crop="banana",
                name="Sigatoka Leaf Spot",
                causal_group="fungal",
                pathogen_family="pseudocercospora",
                affected_parts=("leaf",),
                symptoms=("yellow/brown streaks", "necrotic oval spots with yellow halo"),
                context_likelihood={"high_humidity": 2.0, "heavy_monsoon_rain": 1.9, "spreading_nearby": 1.7},
                recheck_days=14,
                treatments=(
                    TreatmentStep(
                        category="cultural",
                        action="Prune and safely remove severely infected lower leaves to reduce spore load.",
                        dosage_note="Sanitation + improved airflow",
                        safety_note="Disinfect blade between plants.",
                        waiting_period_days=0,
                        source="ICAR-NRCB",
                    ),
                    TreatmentStep(
                        category="chemical",
                        action="Rotate recommended fungicide sprays per NRCB schedule when severity rises.",
                        dosage_note="Verify exact NRCB / CIBRC approved dosage & rotation.",
                        safety_note="Mask, gloves, and respect pre-harvest waiting period.",
                        waiting_period_days=14,
                        source="ICAR-NRCB",
                    ),
                ),
                escalation_step="Share leaf-spread timeline with local horticulture officer if spots reach upper 4 leaves.",
            ),
            ConditionNode(
                id="banana:panama_wilt",
                crop="banana",
                name="Panama Wilt (Fusarium)",
                causal_group="fungal",
                pathogen_family="fusarium",
                affected_parts=("leaf", "pseudostem"),
                symptoms=("bright yellowing of oldest leaves", "skirt-like leaf collapse"),
                context_likelihood={"gradual_over_months": 1.7, "waterlogging": 1.6, "spreading_nearby": 1.8},
                recheck_days=14,
                treatments=(
                    TreatmentStep(
                        category="cultural",
                        action="Do not reuse suckers or tools from infected mats; improve soil drainage.",
                        dosage_note="Quarantine & sanitation",
                        safety_note="Sanitize shoes/tools to avoid spreading soil-borne spores.",
                        waiting_period_days=0,
                        source="ICAR-NRCB",
                    ),
                ),
                escalation_step="Escalate to KVK / NRCB for cultivar resistance advice and soil management.",
            ),
        ]
        for node in nodes:
            self.add_condition(node)

    def candidates_for_crop_and_part(self, crop: str, part: str) -> List[ConditionNode]:
        """Return all valid conditions for a detected crop + plant part."""
        ids = self.crop_index.get(crop.lower(), [])
        part_l = part.lower()
        return [
            self.conditions[cid]
            for cid in ids
            if part_l in self.conditions[cid].affected_parts
        ]

    def fuse_multimodal_probs(
        self,
        vision_probs: Dict[str, float],
        context_answers: Dict[str, bool],
    ) -> List[Tuple[ConditionNode, float]]:
        """Combine visual probabilities with non-visual context clues (Bayesian update)."""
        posterior: Dict[str, float] = {}
        for cond_id, prior in vision_probs.items():
            node = self.conditions.get(cond_id)
            if node is None:
                continue
            score = max(prior, 0.0)
            for clue, is_present in context_answers.items():
                if is_present and clue in node.context_likelihood:
                    score *= node.context_likelihood[clue]
            posterior[cond_id] = score

        total = sum(posterior.values())
        if total <= 0:
            return []
        ranked = sorted(
            ((self.conditions[cid], val / total) for cid, val in posterior.items()),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked

    def find_intercrop_risks(
        self,
        condition_id: str,
        nearby_crops: List[str],
    ) -> List[IntercropRisk]:
        """Find cross-crop spread risks in mixed South Indian plantations."""
        src = self.conditions.get(condition_id)
        if src is None or src.pathogen_family in ("nutrient_deficiency",):
            return []

        risks: List[IntercropRisk] = []
        nearby_set = {c.lower() for c in nearby_crops} - {src.crop.lower()}
        for other in self.conditions.values():
            if other.crop.lower() in nearby_set and other.pathogen_family == src.pathogen_family:
                risks.append(
                    IntercropRisk(
                        source_crop=src.crop,
                        source_condition=src.name,
                        nearby_crop=other.crop,
                        nearby_condition=other.name,
                        shared_pathogen_family=src.pathogen_family,
                        reason=(
                            f"Shared pathogen family '{src.pathogen_family}' can affect nearby "
                            f"{other.crop} ({other.name}) under similar wet/humid conditions."
                        ),
                    )
                )
        return risks
