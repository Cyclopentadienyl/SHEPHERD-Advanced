"""
# ==============================================================================
# Module: src/reasoning/__init__.py
# ==============================================================================
# Purpose: Reasoning module for medical diagnosis inference
#
# Dependencies:
#   - External: numpy
#   - Internal: src.core.types, src.kg
#
# Exports:
#   - PathReasoner: Multi-hop path reasoning
#   - PathReasoningConfig: Configuration for path reasoning
#   - ReasoningPath: Path data structure
#   - DirectPathFinder: Optimized direct path finding
#   - ExplanationGenerator: Human-readable explanation generation
#   - EvidenceFinder / CandidateEvidence: the returned rows' evidence, found
#     once per request (exact annotations, two-step relations, longer paths)
#   - create_path_reasoner: Factory function
#   - create_explanation_generator: Factory function
#
# Usage:
#   from src.reasoning import PathReasoner, ExplanationGenerator
#
#   # Path reasoning: the evidence paths that explain a disease row
#   reasoner = create_path_reasoner()
#   paths = reasoner.find_paths(patient_phenotypes, NodeType.DISEASE, knowledge_graph)
#   scored_paths = reasoner.score_paths(paths, knowledge_graph)
#
#   # Generate explanations
#   generator = ExplanationGenerator()
#   explanation = generator.generate_explanation(candidate, phenotypes, kg)
#
# Design Notes:
#   - Path reasoning: Phenotype → Gene → Disease
#   - Supports pathway-mediated and ortholog paths (P1 feature)
#   - Scoring based on edge weights and path length
#   - Interpretable: Returns paths and human-readable explanations
# ==============================================================================
"""

from src.reasoning.path_reasoning import (
    PathReasoner,
    PathReasoningConfig,
    ReasoningPath,
    DirectPathFinder,
    create_path_reasoner,
)
from src.reasoning.explanation_generator import (
    ExplanationGenerator,
    SCORE_MEANING,
    create_explanation_generator,
    find_matching_phenotypes,
)
from src.reasoning.candidate_evidence import (
    CandidateEvidence,
    EvidenceFinder,
    path_kind,
)
from src.reasoning.evidence_panel import (
    EvidencePanel,
    EvidencePanelConfig,
    EvidencePackage,
    EvidenceMode,
    ConfidenceLabel,
    create_evidence_panel,
)

__all__ = [
    # Path reasoning
    "PathReasoner",
    "PathReasoningConfig",
    "ReasoningPath",
    "DirectPathFinder",
    "create_path_reasoner",
    # Explanation generation
    "ExplanationGenerator",
    "SCORE_MEANING",
    "create_explanation_generator",
    "find_matching_phenotypes",
    # The returned rows' evidence, found once (BACKLOG 118)
    "CandidateEvidence",
    "EvidenceFinder",
    "path_kind",
    # Evidence panel (Step C)
    "EvidencePanel",
    "EvidencePanelConfig",
    "EvidencePackage",
    "EvidenceMode",
    "ConfidenceLabel",
    "create_evidence_panel",
]
