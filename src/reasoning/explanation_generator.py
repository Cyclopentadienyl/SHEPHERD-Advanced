"""
# ==============================================================================
# Module: src/reasoning/explanation_generator.py
# ==============================================================================
# Purpose: Generate human-readable explanations for diagnosis results
#
# Dependencies:
#   - External: None (pure Python)
#   - Internal: src.core.types, src.kg, src.reasoning.path_reasoning
#
# Input:
#   - A candidate of the result union (its score and the kind's label)
#   - Patient phenotypes
#   - Knowledge Graph for context lookup
#
# Output:
#   - Human-readable explanation string
#
# Design Notes:
#   - Focuses on interpretability for clinical use
#   - Separates direct evidence from inferred evidence
#   - Supports ortholog evidence chains (P1 feature)
#   - Multilingual-ready (currently English)
#
# Key Principles:
#   1. Transparency: Show WHY a diagnosis is suggested
#   2. Evidence-based: Cite specific paths and data sources
#   3. Honest scores: name a score for what it is, never a confidence
#   4. Actionable: Highlight key phenotype-gene-disease connections
# ==============================================================================
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, TYPE_CHECKING

from src.core.types import (
    Candidate,
    DataSource,
    EdgeType,
    EvidenceSource,
    Node,
    NodeID,
    NodeType,
    PatientPhenotypes,
    candidate_score,
)
from src.core.evidence_words import (
    EXACT_PATH,
    EXTENDED_PATH,
    GENE_PATH,
    PATH_KIND_WORDS,
    PATH_KINDS,
    QUALIFIER_SEP,
    RECORDED_KINDS,
    RECORDED_WORDS,
    UNREAD_SAID,
    recorded_line,
)
from src.reasoning.path_reasoning import ReasoningPath, path_kind

if TYPE_CHECKING:
    from src.kg.graph import KnowledgeGraph

logger = logging.getLogger(__name__)

#: What a candidate's score is, wherever the pipeline writes it for a reader
#: (each candidate's explanation, the run's summary): the value its result
#: kind ranks by (`score`, Spec 1 §2.1). It is not a
#: calibrated probability, so the text names no confidence band.
SCORE_MEANING = "a ranking score, not a calibrated disease probability"


# ==============================================================================
# Matching Phenotypes
# ==============================================================================
def find_matching_phenotypes(
    disease_id: NodeID,
    phenotypes: Sequence[str],
    kg: "KnowledgeGraph",
) -> List[str]:
    """The phenotypes the knowledge graph annotates directly to this disease.

    **One definition for the candidate field and the explanation.** The pipeline
    fills each candidate's `matching_phenotypes` with this, and the
    explanation's "Matching Phenotypes" section lists the first ten of the same
    ids, in the same order, then how many more the field holds: the section is
    cut for reading, never silently.

    A phenotype matches when the graph has a `phenotype_of_disease` edge from
    that exact term to the disease. An ontology ancestor or descendant of an
    annotated term does not match, and neither does a phenotype linked to the
    disease only through a gene, however short that path. An empty list
    therefore does not mean the case and the disease share no clinical features.

    `phenotypes` are HPO ids, kept in their order and spelling. The pipeline
    passes the request's phenotypes as used — known to the graph, repeats
    removed, in the request's spelling (`DiagnosisPipeline.validate_input`) —
    so what comes back is a subset of the request. Repeats are not removed
    here; that is the phenotype rule's job, applied before scoring.

    Cost: one scan of the disease's incoming edges.
    """
    annotated = {
        str(pheno_id)
        for pheno_id, _ in kg.get_neighbors(
            disease_id,
            edge_types=[EdgeType.PHENOTYPE_OF_DISEASE],
            direction="in",
        )
    }
    return [
        hpo_id
        for hpo_id in phenotypes
        if str(NodeID(source=DataSource.HPO, local_id=hpo_id)) in annotated
    ]


# ==============================================================================
# Explanation Generator
# ==============================================================================
class ExplanationGenerator:
    """
    Generate human-readable explanations for diagnosis results.

    Provides a narrative explanation for clinical review, which names the
    candidate's score with its result kind's label.

    Usage:
        generator = ExplanationGenerator()
        explanation = generator.generate_explanation(
            candidate=candidate,
            phenotypes=patient_phenotypes,
            kg=knowledge_graph,
            score_label=result.label,
        )
    """

    # Matching phenotypes listed by name in the explanation; the candidate's
    # `matching_phenotypes` carries all of them.
    MATCHING_PHENOTYPES_LISTED = 10
    #: Paths listed of each kind; the evidence package lists them all.
    PATHS_LISTED_PER_KIND = 3
    #: Genes listed by name; the candidate's `supporting_genes` names them all.
    GENES_LISTED = 5
    #: The kinds of path that can pass through a gene: a gene's count is whole
    #: only when each of them was counted whole (fix round 3 of BACKLOG 118, G1).
    GENE_PATH_KINDS = (GENE_PATH, EXTENDED_PATH)

    def __init__(
        self,
        include_ortholog_evidence: bool = True,
        include_literature_evidence: bool = True,
        max_paths_per_type: int = 5,
    ):
        """
        Args:
            include_ortholog_evidence: Include cross-species evidence (P1 feature)
            include_literature_evidence: Include PubMed citations
            max_paths_per_type: Maximum paths to include per evidence type
        """
        self.include_ortholog_evidence = include_ortholog_evidence
        self.include_literature_evidence = include_literature_evidence
        self.max_paths_per_type = max_paths_per_type

    def generate_explanation(
        self,
        candidate: Candidate,
        phenotypes: PatientPhenotypes,
        kg: "KnowledgeGraph",
        paths: Optional[List[ReasoningPath]] = None,
        score_label: Optional[str] = None,
        found_by_kind: Mapping[str, Mapping[str, Any]] | None = None,
        every_path: Sequence[ReasoningPath] | None = None,
        recorded: Mapping[str, str] | None = None,
        matching: Sequence[str] | None = None,
        direct_unread: bool = False,
    ) -> str:
        """
        Generate a human-readable explanation for a diagnosis candidate.

        Args:
            candidate: A candidate of the result union, with its kind's score
            phenotypes: Patient's phenotypes
            kg: Knowledge graph for context
            paths: Supporting paths (optional): the paths listed
            score_label: The result kind's label (`InferenceResult.label`), so
                the score line says what the number is
            found_by_kind: How many paths of each kind were found, counted over
                every path and not over `paths` (the evidence package's
                `paths_by_kind`: kind -> {"found", "complete"}), so each
                kind's "…and n more" counts what was found, "at least" where
                that count is not all of them; without it, `paths` are counted
            every_path: Every path found for the candidate (the one result's,
                `CandidateEvidence.paths`), over which the genes are counted;
                without it, `paths`
            recorded: The direct matches whose edge records no observed
                frequency, by id, with what it records
                (`evidence_words.NOT_OBSERVED`, `EXCLUDED_OR_RARE`): each is
                listed with those words, and what the graph recorded and
                cannot tell is said once under the list (K00 items 2 and 12)
            matching: The direct matches as the one assembly found them
                (`CandidateEvidence.matching`): listed as they are, the graph
                not read again; without it, read (`find_matching_phenotypes`)
            direct_unread: The direct annotations could not be read (R08):
                the section says the row was not checked, never a match or
                its absence

        Returns:
            Human-readable explanation string
        """
        # Get disease name
        disease_node = kg.get_node(candidate.disease_id)
        disease_name = disease_node.name if disease_node else str(candidate.disease_id)

        # Build explanation sections
        sections = []

        # Header
        sections.append(
            f"## Diagnosis Candidate: {disease_name}\n"
            f"Score: {candidate_score(candidate):.3f} ({SCORE_MEANING})\n"
            # A paragraph of its own: one newline joins the lines in Markdown.
            + (f"\nRanking: {score_label}\n" if score_label else "")
        )

        # Matching phenotypes: as the one assembly found them, never read again
        # (R08: a read that failed there would fail here, out of the request).
        if direct_unread:
            sections += ["### Matching Phenotypes", f"- Not checked: {UNREAD_SAID}.", ""]
        matching = [] if direct_unread else self._find_matching_phenotypes(
            candidate.disease_id, phenotypes, kg, matching)
        recorded = recorded or {}
        if matching:
            sections.append("### Matching Phenotypes")
            for pheno_id, pheno_name in matching[: self.MATCHING_PHENOTYPES_LISTED]:
                sections.append(f"- {pheno_name} ({pheno_id})" + self._recorded(
                    recorded.get(pheno_id)))
            # A cut list must say it was cut: the field, and the WebUI's CSV
            # from it, carry every match.
            unlisted = len(matching) - self.MATCHING_PHENOTYPES_LISTED
            if unlisted > 0:
                sections.append(f"- …and {unlisted} more")
            sections.append("")
            # What a match recorded at no observed frequency stands for, once
            # each, its own paragraph (K00 items 2 and 12).
            said = [kind for kind in RECORDED_KINDS if kind in recorded.values()]
            if said:
                sections += [recorded_line(kind) for kind in said] + [""]

        # The genes on the paths found (fix round 2 of BACKLOG 118): each
        # gene's paths counted over every path found, never over those listed,
        # the genes with the most first; a count that is not every such path
        # says "at least", and a cut list says how many genes it leaves out.
        # A neutral heading (fix round 3, G2): a gene on a path is no grade of
        # support (the design's D2: no unqualified strong label for a relation
        # through a gene).
        genes = self._find_connecting_genes(
            phenotypes, candidate.disease_id, kg,
            every_path if every_path is not None else paths, found_by_kind,
        )
        if genes:
            sections.append("### Genes on the paths found")
            for gene_name, evidence_count, whole in genes[: self.GENES_LISTED]:
                noun = "evidence path" if evidence_count == 1 else "evidence paths"
                sections.append(f"- {gene_name} ({'' if whole else 'at least '}"
                                f"{evidence_count} {noun})")
            unlisted = len(genes) - self.GENES_LISTED
            if unlisted > 0:
                whole = all(gene_whole for *_, gene_whole in genes)
                sections.append(f"- …and {'' if whole else 'at least '}{unlisted} more")
            sections.append("")

        # Evidence paths, by kind (BACKLOG 118, D2a): a direct annotation is
        # never listed with a relation through a gene or the hierarchy, and
        # each kind says how many of its paths found it left out (fix round
        # 1: of every path found, not of those listed).
        if paths:
            sections.append("### Evidence Paths")
            for kind in PATH_KINDS:
                of_kind = [p for p in paths if path_kind(p) == kind and (
                    self.include_ortholog_evidence or not self._is_ortholog_path(p))]
                if not of_kind:
                    continue
                sections.append(f"**{PATH_KIND_WORDS[kind]}:**")
                for path in of_kind[: self.PATHS_LISTED_PER_KIND]:
                    sections.append(f"- {self._format_path(path, kg)}" + self._recorded(
                        recorded.get(path.nodes[0].local_id) if kind == EXACT_PATH else None))
                count = (found_by_kind or {}).get(kind) or {}
                shown = len(of_kind[: self.PATHS_LISTED_PER_KIND])
                unlisted = int(count.get("found") or len(of_kind)) - shown
                if unlisted > 0:
                    whole = not count or bool(count.get("complete"))
                    sections.append(f"- …and {'' if whole else 'at least '}{unlisted} more")
                sections.append("")

        # No disclaimer of its own (NEW-diagnosis-1): the explanation is one
        # candidate's, shown beside its result, and the result's surfaces say
        # the device statement once each (the WebUI's results footer, the
        # report's identity section: `renderers.NOT_A_MEDICAL_DEVICE`); a note
        # in every candidate's text was a third wording, repeated per row.
        return "\n".join(sections)

    @staticmethod
    def _recorded(kind: str | None) -> str:
        """A direct match's qualifier, where its edge records no observed
        frequency: " · not observed", " · Excluded or 0.5%"; else ""."""
        return f"{QUALIFIER_SEP}{RECORDED_WORDS[kind]}" if kind else ""

    def _find_matching_phenotypes(
        self,
        disease_id: NodeID,
        phenotypes: PatientPhenotypes,
        kg: "KnowledgeGraph",
        found: Sequence[str] | None = None,
    ) -> List[Tuple[str, str]]:
        """
        Find patient phenotypes that match the disease, as
        `find_matching_phenotypes` defines a match, with their names: the
        matches `found` by the one assembly when given, else read.

        Returns:
            List of (phenotype_id, phenotype_name)
        """
        matching = []
        if found is None:
            found = find_matching_phenotypes(disease_id, phenotypes.phenotypes, kg)
        for hpo_id in found:
            pheno_node = kg.get_node(NodeID(source=DataSource.HPO, local_id=hpo_id))
            pheno_name = pheno_node.name if pheno_node else hpo_id
            matching.append((hpo_id, pheno_name))
        return matching

    def _find_connecting_genes(
        self,
        phenotypes: PatientPhenotypes,
        disease_id: NodeID,
        kg: "KnowledgeGraph",
        paths: Optional[Sequence[ReasoningPath]],
        found_by_kind: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> List[Tuple[str, int, bool]]:
        """
        Find genes that connect phenotypes to the disease: each gene on
        `paths` with how many of them pass through it and whether that count
        is whole, i.e. `found_by_kind` counts every kind that can pass through
        a gene whole (`GENE_PATH_KINDS`). A kind it does not count is not known
        whole, and the longer kind never is once a path was found
        (`CandidateEvidence.kind_complete`): the search keeps one path per node
        and length, so a gene's longer paths may be missing whatever kinds
        were found through it (fix round 3 of BACKLOG 118, G1: it judged by
        those kinds, and the same graph read "1 evidence path" in one edge
        order and "at least 2" in the other). Without `found_by_kind`, `paths`
        are taken as they are.

        Returns:
            List of (gene_name, evidence_count, whole), the most paths first,
            ties in the order of `paths`
        """
        genes: Dict[str, List[Any]] = {}
        whole = not found_by_kind or all(
            bool((found_by_kind.get(kind) or {}).get("complete"))
            for kind in self.GENE_PATH_KINDS)

        for path in paths or []:
            if path.target != disease_id:
                continue
            # Find genes in path
            for node_id in path.nodes:
                node = kg.get_node(node_id)
                if node and node.node_type == NodeType.GENE:
                    gene = genes.setdefault(str(node_id), [node.name, 0, whole])
                    gene[1] += 1

        # The most paths first; a stable sort keeps ties in the paths' order.
        return sorted((tuple(gene) for gene in genes.values()),
                      key=lambda gene: gene[1], reverse=True)

    def _is_ortholog_path(self, path: ReasoningPath) -> bool:
        """Check if path involves orthologs (P1 feature)."""
        edge_values = {e.value for e in path.edges}
        ortholog_edges = {
            EdgeType.ORTHOLOG_OF.value,
            EdgeType.HUMAN_MOUSE_ORTHOLOG.value,
            EdgeType.HUMAN_ZEBRAFISH_ORTHOLOG.value,
            EdgeType.MOUSE_GENE_HAS_PHENOTYPE.value,
        }
        return bool(edge_values & ortholog_edges)

    def _format_path(
        self,
        path: ReasoningPath,
        kg: "KnowledgeGraph",
    ) -> str:
        """Format a path as human-readable string: each step's relation drawn
        the way its edge points, so a step walked against its edge (a gene's
        phenotype read from the phenotype) reads "<--[...]--". No path score
        (fix round 3 of BACKLOG 118, G2): it is the search's weighting of edge
        types, which ordered a path through a gene above a direct annotation,
        and the design's D2 shows no weighted score; the package carries none."""
        parts = []

        for i, node_id in enumerate(path.nodes):
            node = kg.get_node(node_id)
            node_name = node.name if node else str(node_id)

            parts.append(node_name)

            if i < len(path.edges):
                edge_type = path.edges[i].value.replace("_", " ")
                against = i < len(path.directions) and path.directions[i] == "reverse"
                parts.append(f" <--[{edge_type}]-- " if against else f" --[{edge_type}]--> ")

        return "".join(parts)

# ==============================================================================
# Factory Function
# ==============================================================================
def create_explanation_generator(
    include_ortholog_evidence: bool = True,
    include_literature_evidence: bool = True,
) -> ExplanationGenerator:
    """
    Factory function to create ExplanationGenerator.

    Args:
        include_ortholog_evidence: Include cross-species evidence (P1 feature)
        include_literature_evidence: Include PubMed citations

    Returns:
        Configured ExplanationGenerator instance
    """
    return ExplanationGenerator(
        include_ortholog_evidence=include_ortholog_evidence,
        include_literature_evidence=include_literature_evidence,
    )
