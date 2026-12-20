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
# **The evidence is described, never graded** (BACKLOG 118, D2a): the
# package's `status` and `evidence_label` say what kind of relation was found
# and how much was checked, in the words of `src/core/evidence_words.py`
# ("Direct annotation 2/3", "Via gene, direct 0/2", "Search limited, nothing
# found yet"), never a strength or a confidence in the diagnosis
# (`evidence_label`, Spec 1 §2.1). The earlier rule, a grouping by the
# shortest path's length ("Strong path support", ...), is gone; its records
# are read by it (`evidence_words.LEGACY_LABELS`).
#
# A direct match whose edge records no observed frequency (0.0 for 0/n and
# 0%, or the 0.005 Excluded shares with 0.5% and 1/200; K00 items 2 and 12)
# is counted and listed as before, and named: in the words ("Direct annotation
# 1/1 · 1 not observed"), the summary (what was recorded, and what the graph
# cannot tell), `qualified_matches` and its exact path's `recorded`.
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

from src.core import evidence_words as words
from src.core.types import (
    Candidate,
    PatientPhenotypes,
)
from src.reasoning.candidate_evidence import (
    EXACT_UNREAD,
    CandidateEvidence,
    EvidenceFinder,
    path_record,
)
from src.reasoning.path_reasoning import PathReasoner, ReasoningPath

if TYPE_CHECKING:
    from src.kg.graph import KnowledgeGraph

logger = logging.getLogger(__name__)


# ==============================================================================
# Evidence types and states
# ==============================================================================
class EvidenceMode(str, Enum):
    """Whether the package lists a path (`mode`; the CSV's `evidence_mode`):
    the earlier rule's field, kept with its meaning, as a field with a
    contract is (Codex's handoff of 2026-12-17, 02_DESIGN). `DIRECT_PATH`
    when at least one path of any kind or length is listed (the earlier
    rule's "Mode A", never a direct annotation alone); `INSUFFICIENT` when
    none is, whatever the reason: the package's `status` says whether
    nothing was found within the checked scope, the search was cut short or
    the row could not be fully checked."""
    DIRECT_PATH = "direct_path"
    INSUFFICIENT = "insufficient"


@dataclass
class EvidencePackage:
    """
    Full evidence bundle attached to a single candidate, projected from its
    `CandidateEvidence` (the one assembly, `candidate_evidence.py`).

    `status` is the row's state (`evidence_words.EVIDENCE_STATUSES`) and
    `evidence_label` its words, with the exact matches `exact_matches` of
    `inputs_used` phenotypes used (None, unknown, where the direct
    annotations could not be read: `coverage.failed`, R08); `support` the
    kinds of path found, `notes` what the reader is told beside the state
    (`SEARCH_LIMITED`, `MORE_NOT_SHOWN`). `direct_paths` are five of the candidate's paths in
    the stable order (the shape every reader of version 3 knows: node lists,
    each node sequence once: `CandidateEvidence.listed_by_nodes`), `paths`
    the paths it lists with each step's relation and direction and the
    path's kind (every exact annotation, and others up to
    `max_paths_listed`), both cut by one rule (`evidence_words.listed`: the
    exact ones first, then the first of each other kind found, then the
    rest); `paths_found` how many were found (a lower bound unless
    `paths_found_complete`; None, unknown, where the direct annotations
    could not be read), `paths_by_kind` how many of each kind were found,
    counted over every path and not over those listed, each with whether that
    count is all of them (`complete`), and `coverage` how deep every allowed
    relation was checked, how far the longer search looked and which limit
    it reached.
    """
    mode: EvidenceMode
    status: str
    evidence_label: str
    summary: str
    exact_matches: int | None = 0
    inputs_used: int = 0
    support: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    # Mode A payload
    direct_paths: List[ReasoningPath] = field(default_factory=list)
    min_path_length: Optional[int] = None
    paths: List[ReasoningPath] = field(default_factory=list)
    paths_found: int | None = 0
    paths_found_complete: bool = False
    paths_by_kind: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    coverage: Dict[str, Any] = field(default_factory=dict)
    #: The direct matches whose edge records no observed frequency (K00 items
    #: 2 and 12): {"phenotype", "weight", "recorded"} each, in match order;
    #: each one's exact path carries its `recorded` too.
    qualified_matches: list[dict[str, Any]] = field(default_factory=list)

    def _path(self, path: ReasoningPath) -> dict[str, Any]:
        """A listed path's record; a direct annotation's with what its edge
        recorded, where that is no observed frequency."""
        record = path_record(path)
        if record["kind"] != words.EXACT_PATH:
            return record
        kind = next((m["recorded"] for m in self.qualified_matches
                     if m["phenotype"] == path.nodes[0].local_id), None)
        return {**record, "recorded": kind} if kind else record

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_rule": words.EVIDENCE_RULE,
            "status": self.status,
            "mode": self.mode.value,
            "evidence_label": self.evidence_label,
            "summary": self.summary,
            "exact_matches": self.exact_matches,
            "inputs_used": self.inputs_used,
            "support": list(self.support),
            "notes": list(self.notes),
            "min_path_length": self.min_path_length,
            "direct_paths": [
                [str(n) for n in p.nodes] for p in self.direct_paths[:5]
            ],
            "paths": [self._path(p) for p in self.paths],
            "paths_found": self.paths_found,
            "paths_found_complete": self.paths_found_complete,
            "paths_by_kind": {kind: dict(count) for kind, count in self.paths_by_kind.items()},
            "coverage": dict(self.coverage),
            "qualified_matches": [dict(match) for match in self.qualified_matches],
        }


# ==============================================================================
# Evidence Panel
# ==============================================================================
@dataclass
class EvidencePanelConfig:
    """Configuration for EvidencePanel."""

    max_direct_paths_displayed: int = 5
    #: The paths a package lists besides its exact annotations, all of which
    #: it lists (the pipeline's `max_paths_per_candidate`).
    max_paths_listed: int = 10


def _status(evidence: CandidateEvidence) -> str:
    """The row's state, decided in the design's order."""
    kinds = evidence.kinds
    if evidence.failed:
        return words.INCOMPLETE
    if evidence.matching:
        return words.DIRECT
    if words.GENE_PATH in kinds or words.HIERARCHY_PATH in kinds:
        return words.INDIRECT
    if evidence.paths:
        return words.EXTENDED
    if evidence.limits:
        return words.LIMITED
    return words.NONE_IN_SCOPE


def _are(count: int) -> str:
    return "is" if count == 1 else "are"


def _recorded_sentences(evidence: CandidateEvidence) -> str:
    """What the row's direct matches recorded at no observed frequency (K00
    items 2 and 12) and its limit, after the count of them (" 1 of them has
    frequency 0 recorded …"), or ""."""
    said = words.recorded_sentences(evidence.recorded_counts)
    return f" {said}" if said else ""


def _lead(status: str, evidence: CandidateEvidence) -> str:
    """The summary's first sentence: what was found."""
    x, y = len(evidence.matching), len(evidence.inputs)
    if evidence.failed == EXACT_UNREAD:
        return (f"{words.UNREAD_SAID[0].upper()}{words.UNREAD_SAID[1:]}, so this row was not "
                "checked: no phenotype is said to match or not, and no path is listed.")
    if status == words.INCOMPLETE:
        return (f"The graph's two-step relations could not be read, so this row was not "
                f"fully checked; {x} of the {y} phenotypes used {_are(x)} annotated directly "
                "to this disease." + _recorded_sentences(evidence))
    if status == words.DIRECT:
        apart = [k for k in evidence.kinds if k != words.EXACT_PATH]
        return (f"{x} of the {y} phenotypes used {_are(x)} annotated directly to this disease."
                + _recorded_sentences(evidence)
                + (" Indirect relations are listed apart and not counted." if apart else ""))
    if status == words.INDIRECT:
        via = " and ".join(w for k, w in ((words.GENE_PATH, "a gene"),
                                          (words.HIERARCHY_PATH, "the hierarchy"))
                           if k in evidence.kinds)
        return (f"None of the {y} phenotypes used is annotated directly to this disease; "
                f"they are related to it via {via}.")
    if status == words.EXTENDED:
        return (f"None of the {y} phenotypes used is annotated directly to this disease or "
                f"related to it via a gene or the hierarchy; the shortest relation found is "
                f"{evidence.shortest} steps.")
    if status == words.LIMITED:
        return "No relation to this disease was found, but the search was cut short."
    return "No relation to this disease was found within the checked scope."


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
            EvidencePackage with its state, words and payload
        """
        if evidence is None:
            evidence = EvidenceFinder(self.kg, self.path_reasoner).gather(
                [candidate.disease_id], patient_input.phenotypes)[str(candidate.disease_id)]

        # Every exact annotation, and the others up to the listing's size, the
        # first of each kind among them (one rule for every list cut to a size).
        listed = evidence.listed(self.config.max_paths_listed, every_exact=True)
        coverage = {
            "complete_depth": evidence.complete_depth,
            "search_depth": evidence.search_depth,
            "limits": list(evidence.limits),
            "failed": evidence.failed,
            "paths_per_input": self.path_reasoner.config.max_paths_per_source,
            "total_paths": self.path_reasoner.config.max_total_paths,
        }
        status = _status(evidence)
        notes = []
        # A row not checked at all lists nothing of the search (R08).
        if evidence.limits and status != words.LIMITED and evidence.complete_depth:
            notes.append(words.SEARCH_LIMITED)
        if len(evidence.paths) > len(listed):
            notes.append(words.MORE_NOT_SHOWN)
        found = words.paths_count(len(evidence.paths), evidence.paths_complete)
        # Unknown, never 0, where the direct annotations could not be read (R08).
        exact_matches = None if evidence.failed == EXACT_UNREAD else len(evidence.matching)
        summary = " ".join(part for part in (
            _lead(status, evidence),
            words.checked_sentence(coverage),
            words.longer_sentence(coverage),
            f"Paths found: {found}; {len(listed)} listed." if evidence.paths else "",
        ) if part)
        return EvidencePackage(
            mode=EvidenceMode.DIRECT_PATH if evidence.paths else EvidenceMode.INSUFFICIENT,
            status=status,
            evidence_label=words.evidence_label(
                status, matched=exact_matches, used=len(evidence.inputs),
                kinds=evidence.kinds, shortest=evidence.shortest,
                recorded=evidence.recorded_counts),
            summary=summary,
            exact_matches=exact_matches,
            inputs_used=len(evidence.inputs),
            support=evidence.kinds,
            notes=notes,
            direct_paths=evidence.listed_by_nodes(self.config.max_direct_paths_displayed),
            min_path_length=evidence.shortest,
            paths=listed,
            # Unknown, never 0, where the direct annotations could not be read
            # (R08; F2, fix round 1), as `exact_matches`.
            paths_found=None if evidence.failed == EXACT_UNREAD else len(evidence.paths),
            paths_found_complete=evidence.paths_complete,
            paths_by_kind={kind: {"found": count, "complete": evidence.kind_complete(kind)}
                           for kind, count in evidence.found_by_kind.items()},
            coverage=coverage,
            qualified_matches=[{"phenotype": term, "weight": weight, "recorded": kind}
                               for term, kind, weight in evidence.recorded],
        )


def create_evidence_panel(
    kg: "KnowledgeGraph",
    path_reasoner: Optional[PathReasoner] = None,
    config: Optional[EvidencePanelConfig] = None,
) -> EvidencePanel:
    """Factory function for EvidencePanel."""
    return EvidencePanel(kg=kg, path_reasoner=path_reasoner, config=config)
