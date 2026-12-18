"""
# ==============================================================================
# Module: src/reasoning/evidence_panel.py
# ==============================================================================
# Purpose: Generate clinician-facing evidence for diagnosis candidates.
#
# Evidence is computed AFTER scoring and never influences the ranking. The
# scoring is done in pipeline.py, by the served task model's own score. This
# module's job is to answer the question "WHY is this candidate ranked
# here?" in a form a doctor can read and trust.
#
#   The evidence itself is found once for the rows a result returns
#   (`candidate_evidence.EvidenceFinder`, BACKLOG 118): every direct
#   annotation, the allowed two-step relations and the bounded search's
#   longer paths. This module only packages one candidate's: no search of its
#   own runs beside it.
#
#   Mode A — Direct Path Evidence
#     When the knowledge graph holds paths from the patient's phenotypes to
#     the candidate, the package lists them with each step's relation and
#     direction, says how many were found and how far the check went.
#
#   INSUFFICIENT
#     When no path was found, the package says so: no evidence is
#     assembled from anything else.
#
# An evidence label is attached to every evidence package so clinicians can
# see at a glance how strong the evidence for a candidate is. It grades the
# evidence, never a confidence in the diagnosis (`evidence_label`, Spec 1 §2.1).
#
# Dependencies:
#   - Internal: src.core.types, src.kg, src.reasoning.path_reasoning,
#               src.reasoning.candidate_evidence
# ==============================================================================
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from src.core.types import (
    Candidate,
    EdgeType,
    NodeID,
    NodeType,
    PatientPhenotypes,
)
from src.reasoning.candidate_evidence import (
    EXACT,
    CandidateEvidence,
    EvidenceFinder,
    path_kind,
    path_record,
)
from src.reasoning.path_reasoning import PathReasoner, ReasoningPath

if TYPE_CHECKING:
    from src.kg.graph import KnowledgeGraph

logger = logging.getLogger(__name__)


# ==============================================================================
# Evidence types and confidence labels
# ==============================================================================
class EvidenceMode(str, Enum):
    """How the evidence was generated."""
    DIRECT_PATH = "direct_path"
    INSUFFICIENT = "insufficient"


class ConfidenceLabel(str, Enum):
    """
    Plain-language label for clinicians, derived from evidence quality: the
    candidate's `evidence_label` (the class keeps its older name).

    Triage hierarchy:
        STRONG_PATH    → direct path of length ≤2 hops
        WEAK_PATH      → direct path of length 3-4 hops
        INSUFFICIENT   → no usable evidence found
    """
    STRONG_PATH = "Strong path support"
    WEAK_PATH = "Weak path support"
    INSUFFICIENT = "Insufficient evidence"


@dataclass
class EvidencePackage:
    """
    Full evidence bundle attached to a single candidate, projected from its
    `CandidateEvidence` (the one assembly, `candidate_evidence.py`).

    `direct_paths` are the first five of the candidate's paths in the stable
    order (the shape every reader of version 3 knows: node lists), `paths`
    the paths it lists with each step's relation and direction and the
    path's kind (every exact annotation, and others up to
    `max_paths_listed`), `paths_found` how many were found (a lower bound
    unless `paths_found_complete`), and `coverage` how deep every allowed
    relation was checked, how far the longer search looked and which limit
    it reached.
    """
    mode: EvidenceMode
    evidence_label: ConfidenceLabel
    summary: str  # one-line plain-language description for the UI

    # Mode A payload
    direct_paths: List[ReasoningPath] = field(default_factory=list)
    min_path_length: Optional[int] = None
    paths: List[ReasoningPath] = field(default_factory=list)
    paths_found: int = 0
    paths_found_complete: bool = False
    coverage: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode.value,
            "evidence_label": self.evidence_label.value,
            "summary": self.summary,
            "min_path_length": self.min_path_length,
            "direct_paths": [
                [str(n) for n in p.nodes] for p in self.direct_paths[:5]
            ],
            "paths": [path_record(p) for p in self.paths],
            "paths_found": self.paths_found,
            "paths_found_complete": self.paths_found_complete,
            "coverage": dict(self.coverage),
        }


# ==============================================================================
# Evidence Panel
# ==============================================================================
@dataclass
class EvidencePanelConfig:
    """Configuration for EvidencePanel."""

    # Mode A: direct path thresholds
    strong_path_max_hops: int = 2  # ≤2 hops → STRONG_PATH
    weak_path_max_hops: int = 4    # 3-4 hops → WEAK_PATH

    # Cross-cutting
    max_direct_paths_displayed: int = 5
    #: The paths a package lists besides its exact annotations, all of which
    #: it lists (the pipeline's `max_paths_per_candidate`).
    max_paths_listed: int = 10


class EvidencePanel:
    """
    Generates clinician-facing evidence packages for diagnosis candidates.

    DOES NOT score. Scoring is the pipeline's job (the served task model).
    This module only answers "why does this candidate make sense?"
    """

    def __init__(
        self,
        kg: "KnowledgeGraph",
        path_reasoner: Optional[PathReasoner] = None,
        config: Optional[EvidencePanelConfig] = None,
    ):
        self.kg = kg
        self.path_reasoner = path_reasoner or PathReasoner()
        self.config = config or EvidencePanelConfig()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def build_evidence(
        self,
        candidate: Candidate,
        patient_input: PatientPhenotypes,
        evidence: Optional[CandidateEvidence] = None,
    ) -> EvidencePackage:
        """
        The evidence package of a single candidate.

        Args:
            candidate: The ranked candidate (already scored)
            patient_input: Patient phenotype bundle (the phenotypes as used)
            evidence: The candidate's evidence as the pipeline found it for the
                whole result (`EvidenceFinder.gather`). Without it, the same
                assembly is run for this candidate alone: there is no other
                search.

        Returns:
            EvidencePackage with mode + label + payload
        """
        if evidence is None:
            evidence = EvidenceFinder(self.kg, self.path_reasoner).gather(
                [candidate.disease_id], patient_input.phenotypes)[str(candidate.disease_id)]

        package = (self._build_mode_a(list(evidence.paths)) if evidence.paths else
                   EvidencePackage(
                       mode=EvidenceMode.INSUFFICIENT,
                       evidence_label=ConfidenceLabel.INSUFFICIENT,
                       summary=(
                           "No knowledge-graph evidence could be assembled for this "
                           "candidate. Consider this result with caution and validate "
                           "via clinical judgment."
                       ),
                   ))
        # Every exact annotation, and the others up to the listing's size.
        others = [id(p) for p in evidence.paths if path_kind(p) != EXACT]
        listed = set(others[: self.config.max_paths_listed])
        package.paths = [p for p in evidence.paths
                         if path_kind(p) == EXACT or id(p) in listed]
        package.paths_found = len(evidence.paths)
        package.paths_found_complete = evidence.paths_complete
        package.coverage = {
            "complete_depth": evidence.complete_depth,
            "search_depth": evidence.search_depth,
            "limits": list(evidence.limits),
            "failed": evidence.failed,
            "paths_per_input": self.path_reasoner.config.max_paths_per_source,
            "total_paths": self.path_reasoner.config.max_total_paths,
        }
        return package

    # ------------------------------------------------------------------
    # Mode A: Direct path
    # ------------------------------------------------------------------
    def _build_mode_a(self, paths: List[ReasoningPath]) -> EvidencePackage:
        """Construct a Mode A evidence package from the candidate's paths, in
        their stable order (exact annotations first)."""
        sorted_paths = list(paths)
        min_len = min((p.length for p in paths), default=None)

        if min_len is not None and min_len <= self.config.strong_path_max_hops:
            label = ConfidenceLabel.STRONG_PATH
            summary = (
                f"Direct knowledge-graph evidence found "
                f"(shortest path = {min_len} hop{'s' if min_len != 1 else ''})."
            )
        elif min_len is not None and min_len <= self.config.weak_path_max_hops:
            label = ConfidenceLabel.WEAK_PATH
            summary = (
                f"Indirect knowledge-graph path exists but is somewhat distant "
                f"(shortest path = {min_len} hops). Verify with clinical context."
            )
        else:
            # Should not happen because the search is bounded by weak_max,
            # but defend against caller-supplied paths.
            label = ConfidenceLabel.WEAK_PATH
            summary = (
                f"Distant path support (≥{min_len} hops). Treat as weak signal."
            )

        return EvidencePackage(
            mode=EvidenceMode.DIRECT_PATH,
            evidence_label=label,
            summary=summary,
            direct_paths=sorted_paths[: self.config.max_direct_paths_displayed],
            min_path_length=min_len,
        )


def create_evidence_panel(
    kg: "KnowledgeGraph",
    path_reasoner: Optional[PathReasoner] = None,
    config: Optional[EvidencePanelConfig] = None,
) -> EvidencePanel:
    """Factory function for EvidencePanel."""
    return EvidencePanel(kg=kg, path_reasoner=path_reasoner, config=config)
