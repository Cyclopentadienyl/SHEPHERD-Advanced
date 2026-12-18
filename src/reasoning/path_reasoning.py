"""
# ==============================================================================
# Module: src/reasoning/path_reasoning.py
# ==============================================================================
# Purpose: Multi-hop path reasoning for disease diagnosis (DR.KNOWS style)
#
# Dependencies:
#   - External: numpy
#   - Internal: src.core.types, src.kg (KnowledgeGraph)
#
# Input:
#   - Source nodes: Patient phenotypes (HPO terms)
#   - Target type: Disease nodes
#   - Knowledge Graph with phenotype-gene-disease relationships
#
# Output:
#   - Scored paths from phenotypes to diseases: the evidence a served disease
#     row is explained by. Paths never rank a disease themselves.
#
# Design Notes:
#   - Uses BFS for path enumeration (efficient for bounded lengths)
#   - Path scoring considers edge weights and path length
#   - Ortholog paths handled separately for interpretability
#
# Key Paths for Rare Disease Diagnosis:
#   1. Phenotype → Gene → Disease (direct association)
#   2. Phenotype → Gene → Pathway → Gene → Disease (pathway-mediated)
#   3. Phenotype → Gene → Ortholog → Disease (cross-species, P1 feature)
#
# References:
#   - DR.KNOWS: Path-based reasoning for rare disease
#   - SHEPHERD: Heterogeneous graph reasoning for diagnosis
# ==============================================================================
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, TYPE_CHECKING

import numpy as np

from src.core.evidence_words import PATH_KINDS
from src.core.types import (
    EdgeType,
    EvidenceSource,
    Node,
    NodeID,
    NodeType,
)

if TYPE_CHECKING:
    from src.kg.graph import KnowledgeGraph

logger = logging.getLogger(__name__)


# ==============================================================================
# Path Data Structures
# ==============================================================================
@dataclass
class ReasoningPath:
    """
    A reasoning path from source to target.

    Attributes:
        nodes: List of NodeIDs in the path
        edges: List of EdgeTypes connecting nodes
        score: Path score (higher = more relevant)
        evidence: Supporting evidence for this path
        directions: How each step walks its edge: "forward" from the edge's
            source to its target, "reverse" against it (a gene's
            `gene_has_phenotype` edge walked from the phenotype to the gene).
            Empty for a path built without them.
    """
    nodes: List[NodeID]
    edges: List[EdgeType]
    score: float = 0.0
    evidence: List[EvidenceSource] = field(default_factory=list)
    directions: list[str] = field(default_factory=list)

    @property
    def length(self) -> int:
        """Path length (number of edges)"""
        return len(self.edges)

    @property
    def source(self) -> NodeID:
        """Source node"""
        return self.nodes[0]

    @property
    def target(self) -> NodeID:
        """Target node"""
        return self.nodes[-1]

    def __repr__(self) -> str:
        path_str = " → ".join(str(n) for n in self.nodes)
        return f"ReasoningPath({path_str}, score={self.score:.4f})"


#: The step directions a path records (`ReasoningPath.directions`).
FORWARD, REVERSE = "forward", "reverse"
#: A path's kind (`path_kind`), in the order a candidate's paths are listed:
#: a direct annotation, a two-step relation via a gene or via the ontology
#: hierarchy, and any other relation (`evidence_words.PATH_KINDS`, the words
#: every output says them with).
EXACT, VIA_GENE, VIA_HIERARCHY, EXTENDED = PATH_KINDS
_GENE_TO_DISEASE = (EdgeType.GENE_ASSOCIATED_WITH_DISEASE, EdgeType.GENE_CAUSES_DISEASE)


def path_kind(path: ReasoningPath) -> str:
    """What a path from a phenotype to a disease is, by its steps' relations
    and directions alone: `EXACT`, one `phenotype_of_disease` step along its
    edge; `VIA_GENE`, a gene's `gene_has_phenotype` edge walked back, then its
    `gene_associated_with_disease` or `gene_causes_disease` edge; `VIA_HIERARCHY`,
    one `is_a` step either way and one `phenotype_of_disease` step along its
    edge; `EXTENDED`, anything else (a path without directions included)."""
    if len(path.directions) != len(path.edges):
        return EXTENDED
    steps = list(zip(path.edges, path.directions, strict=True))
    if steps == [(EdgeType.PHENOTYPE_OF_DISEASE, FORWARD)]:
        return EXACT
    if len(steps) == 2:
        (first, way1), (second, way2) = steps
        if (first, way1) == (EdgeType.GENE_HAS_PHENOTYPE, REVERSE) \
                and second in _GENE_TO_DISEASE and way2 == FORWARD:
            return VIA_GENE
        if {first, second} == {EdgeType.IS_A, EdgeType.PHENOTYPE_OF_DISEASE} and \
                dict(steps)[EdgeType.PHENOTYPE_OF_DISEASE] == FORWARD:
            return VIA_HIERARCHY
    return EXTENDED


#: The limits a bounded search can reach (`PathSearch.limits`): a source's
#: `max_paths_per_source`, the request's `max_total_paths`.
PATHS_PER_INPUT, TOTAL_PATHS = "paths_per_input", "total_paths"


@dataclass(frozen=True)
class PathSearch:
    """What one bounded search found, and whether it was cut short.

    `limits` names each budget the search reached while work remained
    (`PATHS_PER_INPUT`, `TOTAL_PATHS`): with none, every node within the
    length was reached, so a target it did not reach has no path that short.
    It keeps one path per node and length, so the paths it found to a target
    are never all of them."""

    paths: list[ReasoningPath]
    limits: tuple[str, ...] = ()


@dataclass
class PathReasoningConfig:
    """Configuration for path reasoning."""

    # Path search parameters
    max_path_length: int = 4
    max_paths_per_source: int = 100
    max_total_paths: int = 10000

    # Scoring parameters
    length_penalty: float = 0.9  # Multiply score by this for each hop
    edge_weight_power: float = 1.0  # Power to raise edge weights

    # Edge type preferences (higher = preferred)
    edge_type_weights: Dict[str, float] = field(default_factory=lambda: {
        # Direct associations (strongest)
        EdgeType.GENE_ASSOCIATED_WITH_DISEASE.value: 1.0,
        EdgeType.GENE_CAUSES_DISEASE.value: 1.2,
        EdgeType.PHENOTYPE_OF_DISEASE.value: 1.0,
        EdgeType.GENE_HAS_PHENOTYPE.value: 0.9,
        # Hierarchy
        EdgeType.IS_A.value: 0.7,
        # Pathway
        EdgeType.GENE_IN_PATHWAY.value: 0.6,
        EdgeType.PATHWAY_INVOLVES_GENE.value: 0.6,
        # Ortholog (P1 feature)
        EdgeType.ORTHOLOG_OF.value: 0.5,
        EdgeType.HUMAN_MOUSE_ORTHOLOG.value: 0.5,
        EdgeType.MOUSE_GENE_HAS_PHENOTYPE.value: 0.4,
    })


# ==============================================================================
# Path Reasoner
# ==============================================================================
class PathReasoner:
    """
    Multi-hop path reasoning for disease diagnosis.

    Finds and scores paths from patient phenotypes to candidate diseases
    through the knowledge graph: the evidence a disease row is explained by.
    A path score orders a disease's evidence paths; it ranks no disease.

    Usage:
        reasoner = PathReasoner(config)
        paths = reasoner.find_paths(phenotype_ids, NodeType.DISEASE, kg)
        scored_paths = reasoner.score_paths(paths, kg)
    """

    def __init__(self, config: Optional[PathReasoningConfig] = None):
        """
        Args:
            config: Reasoning configuration
        """
        self.config = config or PathReasoningConfig()

    def find_paths(
        self,
        source_ids: List[NodeID],
        target_type: NodeType,
        kg: "KnowledgeGraph",
        max_length: Optional[int] = None,
        top_k: Optional[int] = None,
    ) -> List[ReasoningPath]:
        """
        Find paths from source nodes to target type.

        Uses BFS to enumerate all paths up to max_length.

        Args:
            source_ids: Source nodes (e.g., patient phenotypes)
            target_type: Target node type (e.g., DISEASE)
            kg: Knowledge graph
            max_length: Override max path length
            top_k: Override max paths per source

        Returns:
            List of ReasoningPath objects
        """
        return self.search(source_ids, target_type, kg, max_length, top_k).paths

    def search(
        self,
        source_ids: list[NodeID],
        target_type: NodeType,
        kg: KnowledgeGraph,
        max_length: int | None = None,
        top_k: int | None = None,
    ) -> PathSearch:
        """`find_paths`, with the limits it reached (`PathSearch.limits`).

        The bounded search: up to `max_paths_per_source` paths from each
        source (or `top_k`), sources searched in order until
        `max_total_paths` paths in all, one path kept per node and length.
        """
        max_len = max_length or self.config.max_path_length
        max_paths = top_k or self.config.max_paths_per_source

        all_paths: list[ReasoningPath] = []
        limits: list[str] = []

        for position, source_id in enumerate(source_ids):
            if not kg.has_node(source_id):
                logger.warning(f"Source node {source_id} not in graph, skipping")
                continue

            paths, cut = self._bfs_find_paths(
                source_id=source_id,
                target_type=target_type,
                kg=kg,
                max_length=max_len,
                max_paths=max_paths,
            )
            all_paths.extend(paths)
            if cut and PATHS_PER_INPUT not in limits:
                limits.append(PATHS_PER_INPUT)

            if len(all_paths) >= self.config.max_total_paths:
                logger.info(f"Reached max total paths ({self.config.max_total_paths})")
                if position + 1 < len(source_ids):
                    limits.append(TOTAL_PATHS)
                break

        logger.info(f"Found {len(all_paths)} paths from {len(source_ids)} sources")
        return PathSearch(paths=all_paths, limits=tuple(limits))

    def _bfs_find_paths(
        self,
        source_id: NodeID,
        target_type: NodeType,
        kg: "KnowledgeGraph",
        max_length: int,
        max_paths: int,
    ) -> tuple[list[ReasoningPath], bool]:
        """
        BFS path enumeration from single source.

        Args:
            source_id: Starting node
            target_type: Target node type to reach
            kg: Knowledge graph
            max_length: Maximum path length
            max_paths: Maximum paths to return

        Returns:
            The paths to target type nodes, each step's direction recorded,
            and whether the budget `max_paths` stopped the search while work
            remained (a node not yet expanded or a neighbour not yet read).
        """
        paths: List[ReasoningPath] = []

        # BFS state: (current_node, path_nodes, path_edges, path_directions)
        queue: list[tuple[NodeID, list[NodeID], list[EdgeType], list[str]]] = [
            (source_id, [source_id], [], [])
        ]
        if max_paths <= 0:
            return paths, True

        visited_states: Set[Tuple[str, int]] = set()  # (node_id, path_length)
        cut = False

        while queue and len(paths) < max_paths:
            current_id, path_nodes, path_edges, path_dirs = queue.pop(0)
            current_len = len(path_edges)

            if current_len >= max_length:
                continue

            # Neighbours in the graph's order (its outgoing edges, then its
            # incoming ones), each with the way its edge is walked.
            neighbors = [(n, e, FORWARD) for n, e in kg.get_neighbors(current_id, direction="out")]
            neighbors += [(n, e, REVERSE) for n, e in kg.get_neighbors(current_id, direction="in")]

            for index, (neighbor_id, edge_type, way) in enumerate(neighbors):
                # Avoid cycles
                if neighbor_id in path_nodes:
                    continue

                # State for cycle detection
                state = (str(neighbor_id), current_len + 1)
                if state in visited_states:
                    continue
                visited_states.add(state)

                # Build new path
                new_nodes = path_nodes + [neighbor_id]
                new_edges = path_edges + [edge_type]
                new_dirs = path_dirs + [way]

                # Check if reached target type
                neighbor_node = kg.get_node(neighbor_id)
                if neighbor_node and neighbor_node.node_type == target_type:
                    paths.append(ReasoningPath(
                        nodes=new_nodes,
                        edges=new_edges,
                        directions=new_dirs,
                    ))

                    if len(paths) >= max_paths:
                        cut = (bool(queue) or index + 1 < len(neighbors)
                               or len(new_edges) < max_length)
                        break

                # Continue BFS if not at max length
                if len(new_edges) < max_length:
                    queue.append((neighbor_id, new_nodes, new_edges, new_dirs))

        return paths, cut

    def score_paths(
        self,
        paths: List[ReasoningPath],
        kg: "KnowledgeGraph",
    ) -> List[ReasoningPath]:
        """
        Score each path based on edge weights and path length.

        Scoring formula:
            score = Π(edge_weight * edge_type_weight) * length_penalty^length

        Args:
            paths: Paths to score
            kg: Knowledge graph (for edge weights)

        Returns:
            Paths with updated scores (sorted by score descending)
        """
        for path in paths:
            score = 1.0

            for i, edge_type in enumerate(path.edges):
                # Get edge weight from KG
                if i < len(path.nodes) - 1:
                    edge = kg.get_edge(path.nodes[i], path.nodes[i + 1], edge_type)
                    if edge is None:
                        # Try reverse direction
                        edge = kg.get_edge(path.nodes[i + 1], path.nodes[i], edge_type)

                    edge_weight = edge.weight if edge else 0.5

                    # Apply edge type weight
                    type_weight = self.config.edge_type_weights.get(
                        edge_type.value, 0.5
                    )

                    # Combine weights
                    score *= (edge_weight ** self.config.edge_weight_power) * type_weight

            # Apply length penalty
            score *= self.config.length_penalty ** path.length

            path.score = score

        # Sort by score (descending)
        paths.sort(key=lambda p: p.score, reverse=True)

        return paths


# ==============================================================================
# Specialized Path Finders
# ==============================================================================
class DirectPathFinder:
    """
    Find direct paths: Phenotype → Gene → Disease.

    Optimized for the most common diagnostic reasoning pattern.
    """

    def __init__(self, kg: "KnowledgeGraph"):
        self.kg = kg

    def find_phenotype_gene_disease_paths(
        self,
        phenotype_ids: List[NodeID],
        max_genes: int = 100,
    ) -> List[ReasoningPath]:
        """
        Find Phenotype → Gene → Disease paths.

        Args:
            phenotype_ids: Patient phenotypes
            max_genes: Max intermediate genes to consider

        Returns:
            List of direct paths
        """
        paths: List[ReasoningPath] = []

        for pheno_id in phenotype_ids:
            # Step 1: Phenotype → Gene
            gene_edges = [
                EdgeType.GENE_HAS_PHENOTYPE,  # Reverse direction
            ]

            # Get genes associated with this phenotype
            neighbors = self.kg.get_neighbors(
                pheno_id,
                edge_types=gene_edges,
                direction="in"  # Genes point to phenotypes
            )

            genes = [(n, et) for n, et in neighbors
                     if self.kg.get_node(n) and
                     self.kg.get_node(n).node_type == NodeType.GENE][:max_genes]

            for gene_id, pheno_gene_edge in genes:
                # Step 2: Gene → Disease
                disease_edges = [
                    EdgeType.GENE_ASSOCIATED_WITH_DISEASE,
                    EdgeType.GENE_CAUSES_DISEASE,
                ]

                disease_neighbors = self.kg.get_neighbors(
                    gene_id,
                    edge_types=disease_edges,
                    direction="out"
                )

                for disease_id, gene_disease_edge in disease_neighbors:
                    disease_node = self.kg.get_node(disease_id)
                    if disease_node and disease_node.node_type == NodeType.DISEASE:
                        paths.append(ReasoningPath(
                            nodes=[pheno_id, gene_id, disease_id],
                            edges=[pheno_gene_edge, gene_disease_edge],
                            directions=[REVERSE, FORWARD],
                        ))

        return paths


# ==============================================================================
# Factory Function
# ==============================================================================
def create_path_reasoner(
    config: Optional[PathReasoningConfig] = None,
) -> PathReasoner:
    """
    Factory function to create PathReasoner.

    Args:
        config: Optional configuration

    Returns:
        Configured PathReasoner instance
    """
    return PathReasoner(config=config)
