"""
SHEPHERD-Advanced Diagnosis API Routes
======================================
REST endpoints for disease diagnosis.

Module: src/api/routes/diagnose.py
Absolute Path: /home/user/SHEPHERD-Advanced/src/api/routes/diagnose.py

Purpose:
    Provide diagnosis API endpoints:
    - POST /diagnose: Run diagnosis on patient phenotypes
    - GET /diagnose/{session_id}: Get diagnosis result by session

Dependencies:
    - fastapi: Router, request/response models
    - pydantic: Request validation
    - src.inference.pipeline: DiagnosisPipeline
    - src.core.types: PatientPhenotypes, InferenceResult

Input:
    - DiagnoseRequest: patient_id, phenotypes (HPO IDs), options

Output:
    - DiagnoseResponse: one kind of the result union (Spec 1 §2.1), discriminated
      by `result_kind` (`disease_task/v1`, `gene_task/v1`,
      `patients_like_me/v1`), each with its own candidate fields and no other
      kind's. Every answer comes from a model: with no pipeline served the
      request is refused (503, with the reason)

Version: 1.0.0
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union

from fastapi import APIRouter, HTTPException, status, Depends
from pydantic import BaseModel, Field, RootModel, field_validator, model_validator

from src.api.services.response_models import SHA256_PATTERN as _SHA256
from src.api.services.response_models import StrictModel as _Strict
from src.api.services.response_models import UNEXPECTED_IN_LOG

logger = logging.getLogger(__name__)

router = APIRouter()


# =============================================================================
# Request/Response Models
# =============================================================================
#: Route-local request-safety bound on `candidate_genes`, **not** a semantic
#: selection limit for the gene task.
#:
#: Deliberately not `phenotypes`' 100: the reference paper's variant-filtered
#: candidate-gene lists average **244.3 genes with SD 244.0**
#: (`docs/SP_SCORE_GUIDE.md` §3), so a 100-item cap would reject ordinary real
#: lists. Whatever the gene scorer eventually accepts is its own decision, taken
#: with that interface's design.
CANDIDATE_GENES_MAX = 1000

#: Emitted whenever `candidate_genes` is supplied and the served model does not
#: rank genes: the caller who sent it learns nothing unless the response says so.
CANDIDATE_GENES_IGNORED_WARNING = (
    "candidate_genes was supplied but is not used: only a gene task model ranks "
    "candidate genes."
)


class DiagnoseRequest(BaseModel):
    """Diagnosis request model"""

    patient_id: Optional[str] = Field(
        default=None,
        description="Patient identifier (auto-generated if not provided)",
    )
    phenotypes: List[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of HPO term IDs (e.g., ['HP:0001250', 'HP:0002311'])",
    )
    phenotype_confidences: Optional[List[float]] = Field(
        default=None,
        description="Confidence scores for each phenotype (0.0-1.0)",
    )
    candidate_genes: Optional[List[str]] = Field(
        default=None,
        max_length=CANDIDATE_GENES_MAX,
        description=(
            "The patient's candidate genes, ranked by a gene task model (gene_task/v1): "
            "a gene node id or a symbol only one gene carries; one that maps to no gene "
            "is left out and counted. Any other model ignores it and says so in a "
            "warning."
        ),
    )
    reference_cohort: Optional[str] = Field(
        default=None,
        min_length=1,
        description=(
            "A patients-like-me model only: the label of the registered reference cohort "
            "version (SHEPHERD_REGISTRY) whose patients are ranked. Required by such a "
            "model, refused by any other."
        ),
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of top diagnoses to return",
    )
    include_explanations: bool = Field(
        default=True,
        description="Include human-readable explanations",
    )
    include_paths: bool = Field(
        default=True,
        description="Include reasoning paths",
    )

    @field_validator("phenotypes")
    @classmethod
    def validate_phenotypes(cls, v: List[str]) -> List[str]:
        """Validate HPO term format"""
        for term in v:
            if not term.startswith("HP:") or len(term) != 10:
                # Relaxed validation - warn but allow
                logger.warning(f"Non-standard HPO format: {term}")
        return v

    @field_validator("candidate_genes")
    @classmethod
    def validate_candidate_genes(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        """Strip entries and reject blanks. **No identifier ontology.**

        Which gene identifier namespace this field accepts belongs to the
        interface's real design, not to a reservation. This checks only that a
        caller sent something rather than whitespace.
        """
        if v is None:
            return v
        stripped = [item.strip() for item in v]
        if any(not item for item in stripped):
            raise ValueError("candidate_genes entries must not be blank")
        return stripped

    @field_validator("phenotype_confidences")
    @classmethod
    def validate_confidences(cls, v: Optional[List[float]]) -> Optional[List[float]]:
        """Validate confidence scores"""
        if v is not None:
            for conf in v:
                if not 0.0 <= conf <= 1.0:
                    raise ValueError(f"Confidence must be 0.0-1.0, got {conf}")
        return v

    @model_validator(mode="after")
    def confidences_match_phenotypes(self) -> DiagnoseRequest:
        """One confidence per phenotype, or none at all.

        **Checked here, before anything is dropped.** The pipeline removes
        unknown ids and repeats, and reduces this list to the positions that
        survive. A list of another length cannot be reduced: indexing it would
        fail into a 500, and zipping it would shorten it silently. `None` means
        not supplied; an empty list for a non-empty request is a mismatch like
        any other. The pipeline checks the same for a direct caller.
        """
        confidences = self.phenotype_confidences
        if confidences is not None and len(confidences) != len(self.phenotypes):
            raise ValueError(
                f"phenotype_confidences has {len(confidences)} entries for "
                f"{len(self.phenotypes)} phenotypes; it needs one per phenotype, "
                "or none at all"
            )
        return self

    model_config = {"json_schema_extra": {
        "example": {
            "patient_id": "patient_001",
            "phenotypes": ["HP:0001250", "HP:0002311", "HP:0001263"],
            "top_k": 10,
            "include_explanations": True,
        }
    }}


# -----------------------------------------------------------------------------
# The served identity (contract M3c, R8)
# -----------------------------------------------------------------------------
# The response's form of `src.core.types.ServedIdentity`, defined here rather
# than imported, so the response schema is this module's own, and
# `tests/unit/test_served_identity.py` pins the two to one shape and one set of
# states. Every key is required, and its value may be null where the
# state says there is nothing to identify; an unknown key is refused, so the two
# definitions cannot drift apart unnoticed. Its base (`_Strict`) and digest
# pattern (`_SHA256`) are the service layer's (`src.api.services.response_models`),
# which the one reader of recorded results builds on too.


class ServedCheckpoint(_Strict):
    """The model's checkpoint."""

    state: Literal["verified"] = Field(
        ..., description="verified: built from one read of a checkpoint trained on "
        "the served graph")
    sha256: str = Field(
        ..., pattern=_SHA256, description="SHA-256 of the checkpoint bytes read")


class ServedGraph(_Strict):
    """The graph served, and the workspace manifest it was verified against."""

    state: Literal["verified"] = Field(
        ..., description="verified: kg.json checked against the workspace's "
        "split_manifest.json")
    kg_sha256: str = Field(
        ..., pattern=_SHA256, description="SHA-256 of the kg.json bytes read")
    split_manifest_sha256: str = Field(
        ..., pattern=_SHA256, description="SHA-256 of the split_manifest.json bytes read")


class ServedShortestPaths(_Strict):
    """The shortest-path term, or the stated absence of one."""

    state: Literal["computed", "absent"] = Field(
        ..., description="computed: a gene task model's exact hop distances, computed "
        "from its graph view; absent: no shortest-path term contributes to the score")


class ServedDatasetRecord(_Strict):
    """The served workspace's dataset record."""

    state: Literal["verified"] = Field(
        ..., description="verified: the record the workspace manifest binds, naming "
        "the served graph")
    origin: Literal["files", "synthetic"] = Field(
        ..., description="files: built from identified source files; synthetic: a "
        "generated stand-in, not a clinical knowledge graph")
    sha256: str = Field(
        ..., pattern=_SHA256, description="SHA-256 of the kg.provenance.json bytes read")


class ServedSettings(_Strict):
    """The serving settings that change scores, as in effect."""

    device: str = Field(
        ..., description="Where the model ran (torch's name, e.g. cuda:0, cpu)")
    device_requested: str = Field(
        ..., description="What was asked for: auto (CUDA, refused without it), cuda, "
        "cuda:N or cpu")
    eta: Optional[float] = Field(
        ..., description="The gene task model's own eta (EMBSIM against SPLSIM); null for "
        "the disease and patients-like-me tasks, which mix nothing")
    max_path_length: int
    path_length_penalty: float
    max_paths_per_candidate: int
    use_direct_path_optimization: bool
    phenotype_normalisation_version: int


class ServedIdentity(_Strict):
    """What produced a result, part by part (contract M3c)."""

    scoring_mode: Literal["disease_task", "gene_task", "patients_like_me"]
    checkpoint: ServedCheckpoint
    graph: ServedGraph
    shortest_paths: ServedShortestPaths
    dataset_record: ServedDatasetRecord
    settings: ServedSettings


# -----------------------------------------------------------------------------
# The result union (Spec 1 §2.1, Batch 4)
# -----------------------------------------------------------------------------
# The response's form of `src.core.types`' result union, defined here for the
# same reason as the identity above: the response schema is this module's own.
# `tests/unit/test_served_identity.py` pins each mirror to its core type (field
# names, the kinds). **Every kind refuses another kind's fields** (`_Strict`),
# so a removed field cannot come back unnoticed, and a number is never written
# where its kind has none.
RESULT_KINDS = ("disease_task/v1", "gene_task/v1", "patients_like_me/v1")
DISEASE_TASK_TIE_POLICY = "score-desc-then-view-id-asc/v1"
GENE_TASK_TIE_POLICY = DISEASE_TASK_TIE_POLICY
PATIENTS_LIKE_ME_TIE_POLICY = "similarity-desc-then-case-id-asc/v1"

#: A number that is a number: NaN and infinity are refused at the schema, so a
#: non-finite value can never reach a caller as a score.
_Finite = Annotated[float, Field(allow_inf_nan=False)]

_MATCHING_PHENOTYPES_DESCRIPTION = (
    "The request's phenotypes as used (known to the graph, repeats "
    "removed, in the request's spelling) that the knowledge graph "
    "annotates directly to this disease by a phenotype_of_disease edge "
    "on the exact term; not ontology ancestors or descendants, not "
    "gene-mediated. An empty list does not mean no clinical overlap. "
    "Filled whether or not explanations are requested. An annotation whose "
    "recorded frequency is 0 (0/n, 0%) or the 0.005 Excluded shares with 0.5% "
    "and 1/200 is a match too; the evidence package names it "
    "(qualified_matches), and with explanations off evidence_label says how "
    "many ('Not requested · 1 not observed'). In a row whose evidence package "
    "says its direct annotations could not be read (coverage.failed exact_unread) it is empty "
    "and unknown, not 'none matched'; with explanations off, a result with "
    "such a row is refused (EVIDENCE_UNREAD) rather than answered."
)


class PhenotypeInput(_Strict):
    """What happened to the request's phenotype list before it was scored
    (`src.core.types.PhenotypeInputAccount`)."""

    received: int = Field(..., ge=0, description="Entries the request carried")
    unknown: List[str] = Field(..., description="Ids the served model has no node for (none "
                               "in the graph, or outside a model bundle's graph view), dropped")
    repeats_removed: int = Field(..., ge=0)
    used: List[str] = Field(..., description="The phenotypes scored, in first-occurrence "
                            "order; empty when the request was refused")


class _Candidate(_Strict):
    """What a candidate of every kind carries."""

    rank: int = Field(..., ge=1, description="Ranking position (1-based)")
    disease_id: str = Field(..., description="Disease identifier (MONDO/OMIM)")
    disease_name: str = Field(..., description="Disease name")
    matching_phenotypes: List[str] = Field(
        default_factory=list, description=_MATCHING_PHENOTYPES_DESCRIPTION)


class _ServedCandidate(_Candidate):
    """The evidence a disease row carries from the discovery paths."""

    supporting_genes: List[str] = Field(
        default_factory=list, description="Genes on this disease's discovery paths")
    explanation: Optional[str] = Field(None, description="Human-readable explanation")
    reasoning_paths: Optional[List[List[str]]] = Field(
        None, description="Reasoning paths through KG: up to five as node lists, each node "
        "sequence once (paths that differ only by a relation are one list)")
    evidence_package: Optional[Dict[str, Any]] = Field(
        None, description="Step C evidence, null when explanations were not requested: "
        "its rule (evidence_rule) and state (status), its words (evidence_label, summary), "
        "mode as before (direct_path when a path of any kind or length is listed, "
        "insufficient when none is, whatever the reason the status gives), "
        "the exact matches of the phenotypes used (exact_matches of inputs_used), the kinds "
        "of path found (support) and notes, the paths listed with each step's relation and "
        "direction (paths; direct_paths, five as node lists, each node sequence once; each "
        "list cut with the exact ones first, then the first path of each other kind found), "
        "how many were found "
        "(paths_found, a lower bound unless paths_found_complete, null where the direct "
        "annotations could not be read; paths_by_kind, per kind, "
        "counted over every path found) and how far the check went (coverage); "
        "qualified_matches, the direct matches whose edge records no observed frequency "
        "(phenotype, weight, recorded: not_observed for 0, from 0/n or 0%; excluded_or_rare "
        "for 0.005, which Excluded, 0.5% and 1/200 share), each still counted and listed, "
        "its exact path carrying the same recorded. Where the row's direct annotations could "
        "not be read, status is incomplete, coverage.failed exact_unread, complete_depth 0, "
        "exact_matches and paths_found null and nothing is listed")
    evidence_label: Optional[str] = Field(
        None, description="Describes the evidence, never a strength or a confidence in the "
        "diagnosis: 'Direct annotation x/y', 'Via gene, direct 0/y', 'Extended relation, "
        "shortest n steps', 'Search limited, nothing found yet', 'Nothing found within the "
        "checked scope', 'Could not be fully checked, direct x/y' (the two-step relations "
        "could not be read) or 'Could not be fully checked, direct not read' (the direct "
        "annotations could not be read); null when explanations were not requested, unless "
        "a match the row lists records no observed frequency: 'Not requested · 1 not "
        "observed'. Direct matches whose edge records no observed frequency are "
        "named after a ' · ': 'Direct annotation 2/3 · 1 not observed', '… · 1 Excluded or "
        "0.5%'. Explanations on or off, 'not observed' is frequency 0 recorded (0 of n, "
        "or 0%), and this graph keeps no count, so a small series is not told apart. "
        "'Excluded or 0.5%' is 0.005 recorded, shared by Excluded, 0.5% and 1/200, and this "
        "graph cannot tell which. A record of the earlier rule reads 'Strong path support', 'Weak "
        "path support' or 'Insufficient evidence': a grouping by the shortest path's length")


class DiseaseTaskCandidate(_ServedCandidate):
    """A disease of the model's graph view, ranked by the finetuned disease
    head; the evidence fields explain the row and change nothing."""

    score: _Finite = Field(..., le=0.0, description="The disease head's score, "
                           "-||z_d - z_P||^2 on normalised vectors, in [-4, 0]; a ranking "
                           "value, uncalibrated, never a probability")


class GeneTaskCandidate(_Strict):
    """One of the request's candidate genes, ranked by the finetuned gene head."""

    rank: int = Field(..., ge=1)
    gene_id: str = Field(..., description="The gene's node id")
    gene_name: str
    score: _Finite = Field(..., description="eta * embsim + (1 - eta) * sp_similarity; "
                           "uncalibrated, never a probability")
    embsim: _Finite = Field(..., ge=-1.0, le=1.0, description="The gene head's similarity")
    sp_similarity: _Finite = Field(..., description="1 - 2(mean_distance - lower)/(upper - "
                                   "lower), fixed bounds, not clipped")
    mean_distance: _Finite = Field(..., ge=0.0, description="Mean exact hop distance from "
                                   "the gene to the patient's phenotypes on the model's graph")


class PatientCandidate(_Strict):
    """A patient of the reference cohort version, by research id; no name or
    contact field exists."""

    rank: int = Field(..., ge=1)
    case_id: str = Field(..., description="The patient's research id in the cohort")
    similarity: _Finite = Field(..., le=0.0, description="-||z_q - z_r||^2 of the patient "
                                "tower's normalised vectors, in [-4, 0]; uncalibrated")
    phenotypes: List[str] = Field(..., description="The HPO terms the cohort recorded")
    disease_id: Optional[str] = None
    disease_name: Optional[str] = None
    causal_genes: List[str] = Field(default_factory=list, description="Recorded causal "
                                    "genes: reference context, never an input of the query")


class ReferenceCohortBlock(_Strict):
    """The reference cohort version a patients-like-me result ranked."""

    label: str
    version_sha256: str
    samples_sha256: str
    patients: int = Field(..., ge=0)


class _Response(_Strict):
    """What a response of every kind carries."""

    session_id: str = Field(..., description="Unique session identifier")
    patient_id: str = Field(..., description="Patient identifier")
    timestamp: str = Field(..., description="ISO timestamp")
    summary: Optional[str] = Field(None, description="Summary explanation")
    inference_time_ms: float = Field(..., description="Processing time in milliseconds")
    warnings: List[str] = Field(default_factory=list, description="Any warnings")
    # `src.core.types.RESULT_SCHEMA_VERSION`, written as a literal because a
    # type checker refuses a constant inside `Literal[...]`; pinned equal to it
    # in `tests/unit/test_served_identity.py`.
    result_schema_version: Literal[3]
    phenotype_input: Optional[PhenotypeInput] = Field(
        ..., description="The phenotype list as received and as used; null when the "
        "request was refused before its phenotypes were mapped")


def _ranked(candidates: List[Any], score: str) -> None:
    ranks = [c.rank for c in candidates]
    if ranks != list(range(1, len(ranks) + 1)):
        raise ValueError(f"ranks must be exactly 1..{len(ranks)}")
    if score:
        values = [getattr(c, score) for c in candidates]
        if any(later > earlier for earlier, later in zip(values, values[1:])):
            raise ValueError(f"candidates are not in non-increasing order of {score}")


_IDENTITY_DESCRIPTION = (
    "What produced this result: the checkpoint, graph, workspace manifest, "
    "shortest-path term and dataset record by digest or identifier, the scoring "
    "mode and the settings in effect, each part stating its state (contract M3c). "
    "Taken from the result this response answers with."
)


class DiseaseTaskResponse(_Response):
    """`disease_task/v1`: a finetuned model bundle's disease task, every
    disease of its graph view ranked by the disease head."""

    result_kind: Literal["disease_task/v1"]
    served_identity: ServedIdentity = Field(..., description=_IDENTITY_DESCRIPTION)
    candidates: List[DiseaseTaskCandidate]
    tie_policy: Literal["score-desc-then-view-id-asc/v1"]

    @model_validator(mode="after")
    def _a_disease_task(self) -> "DiseaseTaskResponse":
        _ranked(self.candidates, "score")
        if self.served_identity.scoring_mode != "disease_task":
            raise ValueError("a disease_task result is served only by a disease task model")
        return self


class GeneTaskResponse(_Response):
    """`gene_task/v1`: the request's candidate genes ranked by a gene task model."""

    result_kind: Literal["gene_task/v1"]
    served_identity: ServedIdentity = Field(..., description=_IDENTITY_DESCRIPTION)
    candidates: List[GeneTaskCandidate]
    tie_policy: Literal["score-desc-then-view-id-asc/v1"]
    sp_bounds: Tuple[_Finite, _Finite] = Field(
        ..., description="The SP similarity's fixed bounds [lower, upper], the model's own; "
        "eta is the served identity's settings.eta")

    @model_validator(mode="after")
    def _a_gene_task(self) -> "GeneTaskResponse":
        _ranked(self.candidates, "score")
        if self.served_identity.scoring_mode != "gene_task":
            raise ValueError("a gene_task result is served only by a gene task model")
        return self


class PatientsLikeMeResponse(_Response):
    """`patients_like_me/v1`: a reference cohort version's patients ranked by
    a patients-like-me model."""

    result_kind: Literal["patients_like_me/v1"]
    served_identity: ServedIdentity = Field(..., description=_IDENTITY_DESCRIPTION)
    candidates: List[PatientCandidate]
    tie_policy: Literal["similarity-desc-then-case-id-asc/v1"]
    reference_cohort: ReferenceCohortBlock

    @model_validator(mode="after")
    def _patients_like_me(self) -> "PatientsLikeMeResponse":
        _ranked(self.candidates, "similarity")
        if self.served_identity.scoring_mode != "patients_like_me":
            raise ValueError("a patients_like_me result is served only by a patients-like-me "
                             "model")
        return self


class DiagnoseResponse(RootModel[Annotated[
        Union[DiseaseTaskResponse, GeneTaskResponse, PatientsLikeMeResponse],
        Field(discriminator="result_kind")]]):
    """Diagnosis response: one kind of the result union, chosen by `result_kind`."""

    model_config = {"json_schema_extra": {
        "example": {
            "result_kind": "disease_task/v1",
            "result_schema_version": 3,
            "session_id": "sess_a1b2c3d4e5f6",
            "patient_id": "patient_001",
            "timestamp": "2026-04-28T10:30:00Z",
            "tie_policy": "score-desc-then-view-id-asc/v1",
            "phenotype_input": {"received": 2, "unknown": [], "repeats_removed": 0,
                                "used": ["HP:0001250", "HP:0001263"]},
            "candidates": [
                {
                    "rank": 1,
                    "disease_id": "mondo:MONDO:0011073",
                    "disease_name": "Dravet syndrome",
                    "score": -0.42,
                    "evidence_label": "Direct annotation 1/2",
                    "explanation": "Direct KG path: Seizure → SCN1A → Dravet syndrome",
                }
            ],
            "inference_time_ms": 2.5,
            "served_identity": {
                "scoring_mode": "disease_task",
                "checkpoint": {"state": "verified", "sha256": "4f80" + "0" * 60},
                "graph": {"state": "verified", "kg_sha256": "9a1c" + "0" * 60,
                          "split_manifest_sha256": "131c" + "0" * 60},
                "shortest_paths": {"state": "absent"},
                "dataset_record": {"state": "verified", "origin": "files",
                                   "sha256": "2c7a" + "0" * 60},
                "settings": {"device": "cuda:0", "device_requested": "auto",
                             "eta": None, "max_path_length": 4,
                             "path_length_penalty": 0.9,
                             "max_paths_per_candidate": 10,
                             "use_direct_path_optimization": True,
                             "phenotype_normalisation_version": 1},
            },
        }
    }}


def _candidate_body(candidate: Any, include_explanations: bool,
                    include_paths: bool) -> Dict[str, Any]:
    """A pipeline candidate as its kind's response candidate: the kind's own
    fields copied, nothing coerced."""
    from src.core.types import GeneTaskCandidate as CoreGeneCandidate
    from src.core.types import PatientCandidate as CorePatientCandidate

    if isinstance(candidate, CoreGeneCandidate):
        return {"rank": candidate.rank, "gene_id": str(candidate.gene_id),
                "gene_name": candidate.gene_name, "score": candidate.score,
                "embsim": candidate.embsim, "sp_similarity": candidate.sp_similarity,
                "mean_distance": candidate.mean_distance}
    if isinstance(candidate, CorePatientCandidate):
        return {"rank": candidate.rank, "case_id": candidate.case_id,
                "similarity": candidate.similarity, "phenotypes": list(candidate.phenotypes),
                "disease_id": str(candidate.disease_id) if candidate.disease_id else None,
                "disease_name": candidate.disease_name,
                "causal_genes": list(candidate.causal_genes)}
    body: Dict[str, Any] = {
        "rank": candidate.rank,
        "disease_id": str(candidate.disease_id),
        "disease_name": candidate.disease_name,
        "matching_phenotypes": list(candidate.matching_phenotypes),
        "supporting_genes": list(candidate.supporting_genes),
        "explanation": candidate.explanation if include_explanations else None,
        "reasoning_paths": (
            [[str(n) for n in path] for path in candidate.reasoning_paths]
            if include_paths and candidate.reasoning_paths else None
        ),
        "evidence_package": candidate.evidence_package if include_explanations else None,
        # With explanations off the run sets it only to name a match recorded
        # at no observed frequency ("Not requested · 1 not observed").
        "evidence_label": candidate.evidence_label,
        "score": candidate.score,
    }
    return body


#: Reference cohort samples read, by (file, the digest the version binds): a
#: read is verified against that digest, so the bytes kept are the version's
#: and an unchanged version is not read again per request. A few kept.
_REFERENCE_SAMPLES: Dict[Any, Any] = {}
_REFERENCE_SAMPLES_KEPT = 4


def clear_reference_samples() -> None:
    """Forget the reference cohort samples read: a stop of inference does,
    with the model and its graph (`AppState.stop_serving`)."""
    _REFERENCE_SAMPLES.clear()


def _reference_cohort(label: Optional[str], served_mode: str, pipeline: Any) -> Any:
    """The registered reference cohort version a patients-like-me request names,
    resolved in `SHEPHERD_REGISTRY`, its samples read against the digest the
    version binds, and its graph checked against the served one (M4 decision
    7). A request to another model naming one, or to such a model naming none,
    is refused as a request error."""
    from src.config.server_settings import cohort_registry
    from src.evaluation.cohort_registry import (
        CohortVersionRefused,
        RegistryRefused,
        not_a_supplied_cohort,
        resolve_version,
        verify_cohort_binding,
    )
    from src.inference.pipeline import ReferenceCohort
    from src.kg.storage.file_storage import SamplesDigestMismatch, read_samples_file

    def refuse(detail: str) -> HTTPException:
        return HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=detail)

    if served_mode != "patients_like_me":
        raise refuse("reference_cohort applies to a patients-like-me model; the served model "
                     "is not one")
    if label is None:
        raise refuse("a patients-like-me model ranks a registered reference cohort version; "
                     "name one (reference_cohort)")
    registry = cohort_registry()
    if registry.value is None:
        # The server's configuration, not the request: a service condition.
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=f"no reference cohort version can be read: "
                                   f"{registry.problem}")
    registry = registry.value
    try:
        version = resolve_version(registry, label)
        other = not_a_supplied_cohort(version.kind, version.manifest["role"])
        if other is not None:
            # A KG edge set holds no patients to rank, and a generated split is
            # the workspace generator's, never a supplied cohort; listed and
            # readable, neither is a reference cohort (research comparison §5
            # Stage 4).
            raise CohortVersionRefused(
                f"it is {other}: a patients-like-me model ranks a reference cohort's patients")
        bound = version.manifest["samples"]["sha256"]
        key = (str(version.samples_path), bound)
        samples = _REFERENCE_SAMPLES.get(key)
        if samples is None:
            samples = read_samples_file(version.samples_path, gene_fields=True,
                                        expected_sha256=bound)
            _REFERENCE_SAMPLES[key] = samples
            while len(_REFERENCE_SAMPLES) > _REFERENCE_SAMPLES_KEPT:
                _REFERENCE_SAMPLES.pop(next(iter(_REFERENCE_SAMPLES)))
        inputs = pipeline.bound_inputs()
        verify_cohort_binding(version.manifest, inputs.graph,
                              inputs.dataset_record.identity.sha256)
    except (CohortVersionRefused, RegistryRefused, SamplesDigestMismatch, ValueError) as exc:
        raise refuse(f"reference cohort {label!r}: {exc}") from None
    identity = {"label": label, "version_sha256": version.identity.sha256,
                "samples_sha256": samples.identity.sha256, "patients": len(samples.samples)}
    return ReferenceCohort(identity, samples.samples)


#: What a result's rows are, by kind, for the summary.
_ROW_NOUNS = {"gene_task/v1": "candidate genes", "patients_like_me/v1": "similar patients"}


def _summary(n_candidates: int, n_received: int, phenotype_input: Any,
             result_kind: Optional[str] = None) -> str:
    """The response's one-line summary, counting what was scored.

    **The count comes from the result, not the request.** The pipeline drops
    unknown ids and removes repeats, so the request's length counted entries that
    were never scored: `[A, A, B]` read "for 3 phenotypes" after the pipeline had
    scored two. The received count is shown only when it differs, and labelled as
    received. A request refused before its phenotypes were mapped has no
    account, so its count is labelled as received.
    """
    noun = _ROW_NOUNS.get(result_kind, "candidate diagnoses")
    if phenotype_input is None:
        return (
            f"Found {n_candidates} {noun} for {n_received} "
            "phenotypes received"
        )
    used = len(phenotype_input.used)
    summary = f"Found {n_candidates} {noun} for {used} phenotypes"
    if phenotype_input.received != used:
        summary += f" ({phenotype_input.received} received)"
    return summary


# =============================================================================
# Endpoints
# =============================================================================
#: An unexpected failure of a diagnosis as the caller reads it: no exception text (logged).
DIAGNOSIS_FAILED = f"Diagnosis failed: {UNEXPECTED_IN_LOG}."


@router.post("/diagnose", response_model=DiagnoseResponse)
def diagnose(request: DiagnoseRequest) -> DiagnoseResponse:
    """
    Run diagnosis on patient phenotypes

    Analyzes the provided HPO phenotypes and returns ranked disease candidates
    with explanations and supporting evidence.

    **A plain ``def``** (BACKLOG 28; checkpoint A's verification of I4): its
    work, the lease and the pipeline's run, is done in a worker thread, never
    on the event loop, so a stop arriving meanwhile closes admission at once
    and the status and the health check are answered. Diagnoses still run
    one at a time: each runs its pipeline under the one run lock, taken
    inside its lease (`AppState.running`), so a request waiting for it is
    accepted and a stop waits for it.
    """
    import time
    start_time = time.time()

    # Generate session ID
    session_id = f"sess_{uuid.uuid4().hex[:12]}"
    patient_id = request.patient_id or f"patient_{uuid.uuid4().hex[:8]}"

    logger.info(f"Diagnosis request: session={session_id}, phenotypes={len(request.phenotypes)}")

    from dataclasses import asdict

    from src.core.types import ResultRefused

    warnings = []
    # **Everything kind-specific comes from the result** (`result_kind`, the
    # identity), never from shared state a reload could swap.
    account = None

    # `candidate_genes` is used by a gene task model only; every other answer
    # says it was not. `is not None`, not truthiness: an explicitly supplied
    # `[]` was supplied.
    genes_ignored = request.candidate_genes is not None

    from src.api.main import NotServing, app_state

    try:
        # **No pipeline admitted, no answer** (K7, DEMO1; I4, I9). Nothing
        # loaded, a stop letting the accepted requests finish, a stopped model,
        # a load or start-up refused: every answer comes from a model, so the
        # request is refused with the reason (`NotServing`, below), never
        # answered with illustrative candidates, and **a diagnosis never loads
        # a model** (loading is an operator's: start-up's configuration or a
        # reload). `/ready` reads the same definition
        # (`AppState.not_serving_reason`). **The lease is held until the answer
        # is built**: a stop waits for it, and the pipeline is read once, so a
        # reload published meanwhile cannot mix two models in one answer. **The
        # run lock inside it** (`AppState.running`): one diagnosis runs its
        # pipeline at a time, in this worker thread.
        with app_state.lease() as pipeline:
            try:
                with app_state.running():
                    from src.core.types import PatientPhenotypes

                    patient_input = PatientPhenotypes(
                        patient_id=patient_id,
                        phenotypes=request.phenotypes,
                        phenotype_confidences=request.phenotype_confidences,
                        candidate_genes=request.candidate_genes,
                    )

                    served_mode = pipeline.served_identity().scoring_mode
                    reference = None
                    if served_mode == "patients_like_me" or request.reference_cohort is not None:
                        reference = _reference_cohort(request.reference_cohort, served_mode,
                                                      pipeline)
                    result = pipeline.run(
                        patient_input=patient_input,
                        top_k=request.top_k,
                        include_explanations=request.include_explanations,
                        reference_cohort=reference,
                    )
                    genes_ignored = genes_ignored and result.result_kind != "gene_task/v1"

                    if result.warnings:
                        warnings.extend(result.warnings)
                    account = result.phenotype_input
                    body = {
                        "result_kind": result.result_kind,
                        "served_identity": result.served_identity.to_dict(),
                        "phenotype_input": (asdict(result.phenotype_input)
                                            if result.phenotype_input is not None else None),
                        "candidates": [
                            _candidate_body(c, request.include_explanations, request.include_paths)
                            for c in result.candidates
                        ],
                    }
                    if result.result_kind == "disease_task/v1":
                        body.update(tie_policy=result.tie_policy)
                    elif result.result_kind == "gene_task/v1":
                        body.update(tie_policy=result.tie_policy, sp_bounds=list(result.sp_bounds))
                    elif result.result_kind == "patients_like_me/v1":
                        body.update(tie_policy=result.tie_policy,
                                    reference_cohort=result.reference_cohort)

                    if genes_ignored:
                        warnings.insert(0, CANDIDATE_GENES_IGNORED_WARNING)

                    body.update(
                        result_schema_version=result.result_schema_version,
                        session_id=session_id,
                        patient_id=patient_id,
                        timestamp=datetime.now().isoformat(),
                        summary=_summary(len(body["candidates"]), len(request.phenotypes), account,
                                         body["result_kind"]),
                        inference_time_ms=(time.time() - start_time) * 1000,
                        warnings=warnings,
                    )
                    # Validated here, inside the handler, so a response that breaks the
                    # union's rules is refused with its reason, never sent.
                    response = DiagnoseResponse.model_validate(body)
            finally:
                # **The model is not referenced past its lease** (`AppState.lease`):
                # the stop this request's end may wake frees the device memory
                # then, so the binding goes before the lease ends.
                del pipeline

    except HTTPException:
        # **Deliberate statuses pass through.** `HTTPException` is an
        # `Exception`, so the handler below would relabel a considered 503 as an
        # unexpected 500 — which reads to a caller as a bug in the service rather
        # than as the service declining to answer.
        raise
    except NotServing as refused:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=refused.reason)
    except ResultRefused as e:
        # **The pipeline refused to write a number it does not have** (Spec 1
        # §2.1): a model term it cannot compute, a row outside its table, a
        # score that is not finite. A state of the served model and graph, not
        # of the request, so a server status; the detail starts with the code.
        logger.error(f"Diagnosis refused: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )
    except Exception:
        # **An unexpected failure's text stays in the service log** (the WebUI skill's §9b; the
        # review of LR2b, R0-RV-SE-3): it may name a server path, a device or a model file, and
        # this answer reaches every caller, the page included. The caller is told what is known.
        logger.exception("Diagnosis failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=DIAGNOSIS_FAILED,
        )

    return response


@router.get("/diagnose/{session_id}")
async def get_diagnosis_result(session_id: str) -> Dict[str, Any]:
    """
    Get diagnosis result by session ID

    Retrieves a previously computed diagnosis result.
    (Placeholder for session caching)
    """
    # TODO: Implement session storage and retrieval
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Session retrieval not yet implemented",
    )
