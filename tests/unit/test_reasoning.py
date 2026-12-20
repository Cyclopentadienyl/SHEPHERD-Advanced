"""
Unit Tests for Reasoning Module
================================
Tests for PathReasoner and related components
"""
import re

import pytest
from typing import List

from src.core.types import (
    DataSource,
    Edge,
    EdgeType,
    Node,
    NodeID,
    NodeType,
)
from src.kg import KnowledgeGraph
from src.reasoning import (
    PathReasoner,
    PathReasoningConfig,
    ReasoningPath,
    DirectPathFinder,
    create_path_reasoner,
    ExplanationGenerator,
    create_explanation_generator,
)
from src.core.types import DiseaseTaskCandidate, PatientPhenotypes


# =============================================================================
# Helper Functions
# =============================================================================
def make_node_id(source: DataSource, local_id: str) -> NodeID:
    """Create a NodeID"""
    return NodeID(source=source, local_id=local_id)


def make_node(source: DataSource, local_id: str, node_type: NodeType, name: str) -> Node:
    """Create a Node"""
    return Node(
        id=make_node_id(source, local_id),
        node_type=node_type,
        name=name,
        data_sources={source},
    )


def make_edge(
    src_source: DataSource, src_id: str,
    tgt_source: DataSource, tgt_id: str,
    edge_type: EdgeType,
    weight: float = 1.0,
) -> Edge:
    """Create an Edge"""
    return Edge(
        source_id=make_node_id(src_source, src_id),
        target_id=make_node_id(tgt_source, tgt_id),
        edge_type=edge_type,
        weight=weight,
    )


# =============================================================================
# Fixtures
# =============================================================================
@pytest.fixture
def simple_kg():
    """
    Create a simple KG for testing path reasoning.

    Structure:
        Phenotype1 (HP:0001) <-- Gene1 (BRCA1) --> Disease1 (MONDO:001)
        Phenotype2 (HP:0002) <-- Gene2 (TP53)  --> Disease1 (MONDO:001)
                                 Gene2 (TP53)  --> Disease2 (MONDO:002)
    """
    kg = KnowledgeGraph()

    # Add phenotypes
    kg.add_node(make_node(DataSource.HPO, "HP:0001", NodeType.PHENOTYPE, "Seizure"))
    kg.add_node(make_node(DataSource.HPO, "HP:0002", NodeType.PHENOTYPE, "Ataxia"))

    # Add genes
    kg.add_node(make_node(DataSource.DISGENET, "BRCA1", NodeType.GENE, "BRCA1"))
    kg.add_node(make_node(DataSource.DISGENET, "TP53", NodeType.GENE, "TP53"))

    # Add diseases
    kg.add_node(make_node(DataSource.MONDO, "MONDO:001", NodeType.DISEASE, "Disease A"))
    kg.add_node(make_node(DataSource.MONDO, "MONDO:002", NodeType.DISEASE, "Disease B"))

    # Gene -> Phenotype edges
    kg.add_edge(make_edge(
        DataSource.DISGENET, "BRCA1",
        DataSource.HPO, "HP:0001",
        EdgeType.GENE_HAS_PHENOTYPE,
        weight=0.9,
    ))
    kg.add_edge(make_edge(
        DataSource.DISGENET, "TP53",
        DataSource.HPO, "HP:0002",
        EdgeType.GENE_HAS_PHENOTYPE,
        weight=0.8,
    ))

    # Gene -> Disease edges
    kg.add_edge(make_edge(
        DataSource.DISGENET, "BRCA1",
        DataSource.MONDO, "MONDO:001",
        EdgeType.GENE_ASSOCIATED_WITH_DISEASE,
        weight=0.95,
    ))
    kg.add_edge(make_edge(
        DataSource.DISGENET, "TP53",
        DataSource.MONDO, "MONDO:001",
        EdgeType.GENE_ASSOCIATED_WITH_DISEASE,
        weight=0.85,
    ))
    kg.add_edge(make_edge(
        DataSource.DISGENET, "TP53",
        DataSource.MONDO, "MONDO:002",
        EdgeType.GENE_ASSOCIATED_WITH_DISEASE,
        weight=0.7,
    ))

    return kg


@pytest.fixture
def patient_phenotypes():
    """Sample patient phenotypes"""
    return [
        make_node_id(DataSource.HPO, "HP:0001"),
        make_node_id(DataSource.HPO, "HP:0002"),
    ]


# =============================================================================
# Test ReasoningPath
# =============================================================================
class TestReasoningPath:
    """Test ReasoningPath data structure"""

    def test_path_creation(self):
        """Test creating a reasoning path"""
        nodes = [
            make_node_id(DataSource.HPO, "HP:0001"),
            make_node_id(DataSource.DISGENET, "BRCA1"),
            make_node_id(DataSource.MONDO, "MONDO:001"),
        ]
        edges = [
            EdgeType.GENE_HAS_PHENOTYPE,
            EdgeType.GENE_ASSOCIATED_WITH_DISEASE,
        ]

        path = ReasoningPath(nodes=nodes, edges=edges, score=0.5)

        assert path.length == 2
        assert path.source == nodes[0]
        assert path.target == nodes[-1]
        assert path.score == 0.5

    def test_path_repr(self):
        """Test path string representation"""
        nodes = [
            make_node_id(DataSource.HPO, "HP:0001"),
            make_node_id(DataSource.MONDO, "MONDO:001"),
        ]
        edges = [EdgeType.PHENOTYPE_OF_DISEASE]

        path = ReasoningPath(nodes=nodes, edges=edges, score=0.75)
        repr_str = repr(path)

        assert "ReasoningPath" in repr_str
        assert "0.75" in repr_str


# =============================================================================
# Test PathReasoningConfig
# =============================================================================
class TestPathReasoningConfig:
    """Test PathReasoningConfig"""

    def test_default_config(self):
        """Test default configuration"""
        config = PathReasoningConfig()

        assert config.max_path_length == 4
        assert config.length_penalty == 0.9

    def test_custom_config(self):
        """Test custom configuration"""
        config = PathReasoningConfig(
            max_path_length=3,
            length_penalty=0.8,
        )

        assert config.max_path_length == 3
        assert config.length_penalty == 0.8


# =============================================================================
# Test PathReasoner
# =============================================================================
class TestPathReasoner:
    """Test PathReasoner"""

    def test_create_reasoner(self):
        """Test creating a path reasoner"""
        reasoner = PathReasoner()
        assert reasoner.config is not None

    def test_create_reasoner_with_config(self):
        """Test creating reasoner with custom config"""
        config = PathReasoningConfig(max_path_length=3)
        reasoner = PathReasoner(config=config)
        assert reasoner.config.max_path_length == 3

    def test_find_paths(self, simple_kg, patient_phenotypes):
        """Test finding paths from phenotypes to diseases"""
        reasoner = PathReasoner()
        paths = reasoner.find_paths(
            source_ids=patient_phenotypes,
            target_type=NodeType.DISEASE,
            kg=simple_kg,
            max_length=3,
        )

        # Should find paths to both diseases
        assert len(paths) > 0

        # Check path structure
        for path in paths:
            assert path.source in patient_phenotypes
            # Target should be a disease node
            target_node = simple_kg.get_node(path.target)
            assert target_node.node_type == NodeType.DISEASE

    def test_find_paths_missing_source(self, simple_kg):
        """Test finding paths with missing source node"""
        reasoner = PathReasoner()
        missing_id = make_node_id(DataSource.HPO, "HP:9999")

        paths = reasoner.find_paths(
            source_ids=[missing_id],
            target_type=NodeType.DISEASE,
            kg=simple_kg,
        )

        assert len(paths) == 0

    def test_score_paths(self, simple_kg, patient_phenotypes):
        """Test scoring paths"""
        reasoner = PathReasoner()
        paths = reasoner.find_paths(
            source_ids=patient_phenotypes,
            target_type=NodeType.DISEASE,
            kg=simple_kg,
        )

        scored_paths = reasoner.score_paths(paths, simple_kg)

        # Paths should be scored
        assert all(p.score > 0 for p in scored_paths)

        # Should be sorted by score (descending)
        scores = [p.score for p in scored_paths]
        assert scores == sorted(scores, reverse=True)

    def test_paths_rank_no_disease(self):
        """K7 (PATH2): a path score orders a disease's evidence paths; nothing
        aggregates path scores into a ranking of diseases."""
        for retired in ("aggregate_path_scores", "get_top_candidates", "_get_path_type_weight"):
            assert not hasattr(PathReasoner, retired)


# =============================================================================
# Test DirectPathFinder
# =============================================================================
class TestDirectPathFinder:
    """Test DirectPathFinder"""

    def test_find_direct_paths(self, simple_kg, patient_phenotypes):
        """Test finding direct phenotype-gene-disease paths"""
        finder = DirectPathFinder(simple_kg)
        paths = finder.find_phenotype_gene_disease_paths(patient_phenotypes)

        # Should find direct paths
        assert len(paths) > 0

        # All paths should be length 2 (phenotype -> gene -> disease)
        for path in paths:
            assert path.length == 2


# =============================================================================
# Test Factory Function
# =============================================================================
class TestFactoryFunction:
    """Test factory function"""

    def test_create_path_reasoner(self):
        """Test factory function"""
        reasoner = create_path_reasoner()
        assert isinstance(reasoner, PathReasoner)

    def test_create_path_reasoner_with_config(self):
        """Test factory with config"""
        config = PathReasoningConfig(max_path_length=5)
        reasoner = create_path_reasoner(config=config)
        assert reasoner.config.max_path_length == 5


# =============================================================================
# Test ExplanationGenerator
# =============================================================================
class TestExplanationGenerator:
    """Test ExplanationGenerator"""

    @pytest.fixture
    def patient_phenos(self):
        """Create PatientPhenotypes for testing"""
        return PatientPhenotypes(
            patient_id="test_patient_001",
            phenotypes=["HP:0001", "HP:0002"],
        )

    @pytest.fixture
    def diagnosis_candidate(self):
        """Create a candidate (disease_task/v1) for testing"""
        return DiseaseTaskCandidate(
            rank=1,
            disease_id=make_node_id(DataSource.MONDO, "MONDO:001"),
            disease_name="Disease A",
            score=-0.85,
        )

    def test_create_generator(self):
        """Test creating explanation generator"""
        generator = ExplanationGenerator()
        assert generator is not None
        assert generator.include_ortholog_evidence is True

    def test_create_generator_no_ortholog(self):
        """Test creating generator without ortholog evidence"""
        generator = ExplanationGenerator(include_ortholog_evidence=False)
        assert generator.include_ortholog_evidence is False

    def test_generate_explanation(
        self, simple_kg, diagnosis_candidate, patient_phenos
    ):
        """Test generating explanation"""
        generator = ExplanationGenerator()

        # Convert string HPO IDs to NodeIDs for path finding
        source_ids = [
            make_node_id(DataSource.HPO, hpo_id)
            for hpo_id in patient_phenos.phenotypes
        ]

        # Get paths for explanation
        reasoner = PathReasoner()
        paths = reasoner.find_paths(
            source_ids=source_ids,
            target_type=NodeType.DISEASE,
            kg=simple_kg,
        )
        scored_paths = reasoner.score_paths(paths, simple_kg)

        # Filter paths to this disease
        disease_paths = [
            p for p in scored_paths
            if str(p.target) == str(diagnosis_candidate.disease_id)
        ]

        explanation = generator.generate_explanation(
            candidate=diagnosis_candidate,
            phenotypes=patient_phenos,
            kg=simple_kg,
            paths=disease_paths,
        )

        # Should produce explanation text
        assert isinstance(explanation, str)
        assert len(explanation) > 0
        assert "Disease A" in explanation or "MONDO:001" in explanation
        # The score line prints the candidate's own score, and the kind's label
        # when the pipeline passes it.
        assert "Score: -0.850 (" in explanation
        labelled = generator.generate_explanation(
            candidate=diagnosis_candidate, phenotypes=patient_phenos, kg=simple_kg,
            paths=disease_paths, score_label="Disease task model: every disease ranked",
        )
        assert "Ranking: Disease task model: every disease ranked" in labelled
        # A paragraph of its own: Markdown joins lines one newline apart.
        assert ")\n\nRanking: Disease task model" in labelled
        # NEW-diagnosis-1: no device notice of its own; the result's surfaces
        # say the device statement once each (the page's footer, the report).
        for text in (explanation, labelled):
            assert "computational prediction" not in text
            assert "healthcare professionals" not in text and "\n---" not in text

# =============================================================================
# Test Explanation Factory Function
# =============================================================================
class TestExplanationFactoryFunction:
    """Test explanation generator factory"""

    def test_create_explanation_generator(self):
        """Test factory function"""
        generator = create_explanation_generator()
        assert isinstance(generator, ExplanationGenerator)

    def test_create_with_options(self):
        """Test factory with options"""
        generator = create_explanation_generator(
            include_ortholog_evidence=False,
            include_literature_evidence=False,
        )
        assert generator.include_ortholog_evidence is False
        assert generator.include_literature_evidence is False


# =============================================================================
# The evidence for the returned candidates (BACKLOG 118, D1)
# =============================================================================
# Codex's handoff of 2026-12-17 (Diagnosis, `03_REGRESSION_zh.md` §1): sixteen
# small graphs, each a query's phenotypes (P), genes (G) and diseases (D) with
# the edges in the order they are inserted, a target disease and what must be
# found for it. Ported here as data. Each graph is served by the pipeline's own
# `run`, its ranking fixed (the evidence is built after the model's order and
# never changes it), in the order listed and reversed, with the gene shortcut
# on and off: 52 variants of the thirteen path graphs.
#
# At 768e217f, 13 variants lost a required path (A101 and A2 in the order
# listed, B2 always, B3 but reversed with the shortcut, B4 without the
# shortcut) and 2 listed one path twice (B4 with the shortcut): the general
# search keeps 100 paths per phenotype, its shortcut 100 genes, its states one
# path per node and depth, and the evidence panel searched again, bounded the
# same way, only when the pipeline had found nothing for the disease.
POD, GHP, GAWD, IS_A = ("phenotype_of_disease", "gene_has_phenotype",
                        "gene_associated_with_disease", "is_a")


def _run_of(source, relation, first, last, prefix="D"):
    return [(source, relation, f"{prefix}{i}") for i in range(first, last + 1)]


#: id: (used, edges, the target's exact matches, the node sequences that must be
#: found with each step's relation and direction, the support it shows).
EVIDENCE_GRAPHS = {
    "A100": (["P1"], _run_of("P1", POD, 2, 100) + [("P1", POD, "D1"), ("P1", POD, "D101")],
             ["P1"], [(["P1", "D1"], [(POD, "forward")])], "exact"),
    "A101": (["P1"], _run_of("P1", POD, 2, 101) + [("P1", POD, "D1")],
             ["P1"], [(["P1", "D1"], [(POD, "forward")])], "exact"),
    "A2": (["P1", "P2"], _run_of("P1", POD, 2, 101) + [("P1", POD, "D1"), ("P2", POD, "D1")],
           ["P1", "P2"], [(["P1", "D1"], [(POD, "forward")]), (["P2", "D1"], [(POD, "forward")])],
           "exact"),
    "B1": (["P1"], [("G1", GHP, "P1"), ("G1", GAWD, "D1")],
           [], [(["P1", "G1", "D1"], [(GHP, "reverse"), (GAWD, "forward")])], "gene"),
    "B2": (["P1"], _run_of("P1", POD, 2, 106) + [("P3", IS_A, "P1"), ("P3", POD, "D1")],
           [], [(["P1", "P3", "D1"], [(IS_A, "reverse"), (POD, "forward")])], "hierarchy"),
    "B3": (["P1"], _run_of("P1", POD, 2, 103)
           + [(f"G{i}", GHP, "P1") for i in range(2, 102)]
           + [("G1", GHP, "P1"), ("G1", GAWD, "D1")],
           [], [(["P1", "G1", "D1"], [(GHP, "reverse"), (GAWD, "forward")])], "gene"),
    "B4": (["P1"], [("G1", GHP, "P1"), ("G1", GAWD, "D1"), ("G2", GHP, "P1"), ("G2", GAWD, "D1"),
                    ("G1", GAWD, "D1")],
           [], [(["P1", "G1", "D1"], [(GHP, "reverse"), (GAWD, "forward")]),
                (["P1", "G2", "D1"], [(GHP, "reverse"), (GAWD, "forward")])], "gene"),
    "B5": (["P1"], [("P1", POD, "D2"), ("D1", IS_A, "D2")],
           [], [(["P1", "D2", "D1"], [(POD, "forward"), (IS_A, "reverse")])], "hierarchy"),
    "C1": (["P1"], [("P1", POD, "D2"), ("P2", POD, "D1")], [], [], "none_in_scope"),
    "C3": (["P1", "P2"], [("P1", POD, "D1"), ("P2", IS_A, "P1"), ("P2", POD, "D1")],
           ["P1", "P2"], [(["P1", "D1"], [(POD, "forward")]), (["P2", "D1"], [(POD, "forward")])],
           "exact"),
    "C4": ([f"P{i}" for i in range(1, 8)], [(f"P{i}", POD, "D1") for i in range(1, 8)],
           [f"P{i}" for i in range(1, 8)],
           [([f"P{i}", "D1"], [(POD, "forward")]) for i in range(1, 8)], "exact"),
    "C5": (["P1"], [("P1", POD, "D1"), ("P1", POD, "D1")],
           ["P1"], [(["P1", "D1"], [(POD, "forward")])], "exact"),
    "C8": (["P1"], [("P3", IS_A, "P1"), ("G1", GHP, "P3"), ("G1", GAWD, "D1")],
           [], [(["P1", "P3", "G1", "D1"], [(IS_A, "reverse"), (GHP, "reverse"),
                                            (GAWD, "forward")])], "extended"),
}
#: The handoff's three graphs specified for the product only (C2: C1 with the
#: longer search's budget used up; C6: explanations off; C7: a contrary source
#: record kept outside the graph), as (used, edges).
SPEC_GRAPHS = {"C2": (["P1"], [("P1", POD, "D2"), ("P2", POD, "D1")]),
               "C6": (["P1"], [("P1", POD, "D1")]),
               "C7": (["P1"], [("P1", POD, "D1")])}
#: The graphs whose required paths fit the five paths a candidate lists in
#: `reasoning_paths` and its evidence package's `direct_paths`; C4's seven are
#: read from the complete list (`test_seven_exact_matches_show_five_and_say_two_more`).
_PATH_GRAPHS = [name for name in EVIDENCE_GRAPHS if name != "C4"]
#: The handoff's frozen observations at 232fa6be (`regression/baseline_probes.json`),
#: unchanged at 768e217f: (graph, reversed, shortcut) -> what went wrong.
_FAILED_BEFORE = {("A101", False, True): "missing", ("A101", False, False): "missing",
                  ("A2", False, True): "missing", ("A2", False, False): "missing",
                  **{("B2", rev, cut): "missing" for rev in (False, True) for cut in (True, False)},
                  ("B3", False, True): "missing", ("B3", False, False): "missing",
                  ("B3", True, False): "missing", ("B4", False, False): "missing",
                  ("B4", True, False): "missing", ("B4", False, True): "repeated",
                  ("B4", True, True): "repeated"}


def _token_id(token: str) -> NodeID:
    kind, number = token[0], int(token[1:])
    source, local = {"P": (DataSource.HPO, f"HP:{number:07d}"),
                     "D": (DataSource.MONDO, f"MONDO:{number:07d}"),
                     "G": (DataSource.DISGENET, f"GENE{number:07d}")}[kind]
    return NodeID(source=source, local_id=local)


def _token_graph(edges) -> KnowledgeGraph:
    """The graph of `edges` ((from, relation, to) tokens, or (from, relation,
    to, weight) for an edge whose weight is not 1.0), its edges inserted in the
    order given."""
    kg = KnowledgeGraph()
    kinds = {"P": NodeType.PHENOTYPE, "D": NodeType.DISEASE, "G": NodeType.GENE}
    for token in sorted({t for left, _, right, *_ in edges for t in (left, right)}):
        node_id = _token_id(token)
        kg.add_node(Node(id=node_id, node_type=kinds[token[0]], name=token,
                         data_sources={node_id.source}))
    for left, relation, right, *weight in edges:
        kg.add_edge(Edge(source_id=_token_id(left), target_id=_token_id(right),
                         edge_type=EdgeType(relation), weight=weight[0] if weight else 1.0))
    return kg


def stub_ranked_pipeline(kg, targets, *, shortcut=True, search=None, **config):
    """The real `DiagnosisPipeline` over `kg`, its ranking fixed to `targets` in
    that order (scores -0.1, -0.2, ...): everything `run` builds after the
    model's order is the pipeline's own code, which never changes that order.
    `search` overrides the path search's budget (`PathReasoningConfig`)."""
    from dataclasses import replace
    from types import SimpleNamespace

    from src.inference.pipeline import DiagnosisPipeline, PipelineConfig, ServedRanking

    pipeline = object.__new__(DiagnosisPipeline)
    pipeline.kg = kg
    pipeline.config = PipelineConfig(use_direct_path_optimization=shortcut, **config)
    pipeline.model = SimpleNamespace(task="disease")
    pipeline._init_reasoning_components()
    if search:
        pipeline.path_reasoner.config = replace(pipeline.path_reasoner.config, **search)
    pipeline._init_explanation_generator()

    def rank(patient_input, include_ortholog_evidence=None, reference_cohort=None):
        used = list(dict.fromkeys(t for t in patient_input.phenotypes
                                  if kg.has_node(NodeID(source=DataSource.HPO, local_id=t))))
        candidates = [DiseaseTaskCandidate(rank=i, disease_id=target,
                                           disease_name=kg.get_node(target).name,
                                           score=-0.1 * i)
                      for i, target in enumerate(targets, start=1)]
        return ServedRanking(outcome="ranked", warnings=[],
                             patient_input=PatientPhenotypes(patient_id=patient_input.patient_id,
                                                             phenotypes=used),
                             candidates=candidates,
                             source_ids=[NodeID(source=DataSource.HPO, local_id=t) for t in used])

    pipeline.rank = rank
    pipeline.served_identity = lambda: SimpleNamespace(scoring_mode="disease_task")
    pipeline._result_label = lambda: "Disease task model: every disease ranked"
    return pipeline


def _explained(name, reverse=False, shortcut=True, explanations=True, phenotypes=None,
               search=None):
    """Graph `name`'s target as the pipeline returns it."""
    used, edges, *_ = EVIDENCE_GRAPHS[name] if name in EVIDENCE_GRAPHS else SPEC_GRAPHS[name]
    kg = _token_graph(edges[::-1] if reverse else edges)
    pipeline = stub_ranked_pipeline(kg, [_token_id("D1")], shortcut=shortcut, search=search)
    terms = [_token_id(t).local_id for t in (phenotypes or used)]
    result = pipeline.run(PatientPhenotypes(patient_id="graph", phenotypes=terms), top_k=1,
                          include_explanations=explanations)
    return result.candidates[0]


_TOKENS = {str(_token_id(f"{k}{i}")): f"{k}{i}" for k in "PDG" for i in range(0, 120)}


def _carried_paths(candidate):
    """Every path the candidate carries, as token sequences: its
    `reasoning_paths`, its evidence package's `direct_paths` and, where the
    package lists them all, its `paths`."""
    package = candidate.evidence_package or {}
    lists = {"reasoning_paths": [[str(n) for n in p] for p in candidate.reasoning_paths],
             "direct_paths": package.get("direct_paths") or [],
             "paths": [p["nodes"] for p in package.get("paths") or []]}
    return {key: [[_TOKENS[n] for n in path] for path in paths] for key, paths in lists.items()}


@pytest.mark.parametrize("shortcut", [True, False], ids=["shortcut", "no-shortcut"])
@pytest.mark.parametrize("reverse", [False, True], ids=["as-listed", "reversed"])
@pytest.mark.parametrize("name", _PATH_GRAPHS)
def test_each_required_path_is_carried_once_whatever_the_order_and_shortcut(
        name, reverse, shortcut):
    """The handoff's 52 variants less C4's four (below): the target's exact
    matches are its `matching_phenotypes`, every required node sequence is
    among the paths it carries, and no list carries a path twice."""
    _, _, exact, required, _ = EVIDENCE_GRAPHS[name]
    candidate = _explained(name, reverse, shortcut)
    carried = _carried_paths(candidate)
    found = [path for paths in carried.values() for path in paths]
    missing = [nodes for nodes, _ in required if nodes not in found]
    repeated = [key for key, paths in carried.items()
                if len({tuple(p) for p in paths}) != len(paths)]
    assert [_TOKENS[str(NodeID(DataSource.HPO, t))] for t in candidate.matching_phenotypes] == exact
    assert (missing, repeated) == ([], []), _FAILED_BEFORE.get((name, reverse, shortcut))


@pytest.mark.parametrize("shortcut", [True, False], ids=["shortcut", "no-shortcut"])
@pytest.mark.parametrize("reverse", [False, True], ids=["as-listed", "reversed"])
def test_seven_exact_matches_show_five_and_say_two_more(reverse, shortcut):
    """C4: seven exact annotations. The five-path lists keep their length (the
    API's `reasoning_paths`, the package's `direct_paths`), exact first; the
    package lists all seven with their relation, and says how many it found:
    at least seven, since the longer search keeps one path per node and
    length and so never proves a total it found paths for."""
    candidate = _explained("C4", reverse, shortcut)
    carried = _carried_paths(candidate)
    seven = [[f"P{i}", "D1"] for i in range(1, 8)]
    assert carried["direct_paths"] == carried["reasoning_paths"] == seven[:5]
    assert carried["paths"] == seven
    package = candidate.evidence_package
    assert (package["paths_found"], package["paths_found_complete"]) == (7, False)
    assert candidate.matching_phenotypes == [_token_id(f"P{i}").local_id for i in range(1, 8)]


def _listed(candidate):
    """The paths the evidence package lists: (tokens, [(relation, direction)], kind)."""
    return [([_TOKENS[n] for n in p["nodes"]],
             list(zip(p["relations"], p["directions"], strict=True)),
             p["kind"]) for p in (candidate.evidence_package or {}).get("paths") or []]


@pytest.mark.parametrize("name", list(EVIDENCE_GRAPHS))
def test_each_path_keeps_its_relations_directions_and_kind(name):
    """Every required path is listed with the relation and the direction each
    step walks its edge (forward along it, reverse against it), and its kind:
    an exact annotation, via a gene, via the hierarchy or extended. Only an
    exact annotation is a match; the exact ones come first."""
    _, _, exact, required, support = EVIDENCE_GRAPHS[name]
    candidate = _explained(name)
    listed = _listed(candidate)
    for nodes, steps in required:
        kinds = [kind for path, walked, kind in listed if path == nodes and walked == steps]
        assert len(kinds) == 1, (nodes, listed)
    kinds = [kind for _, _, kind in listed]
    assert kinds == sorted(kinds, key=["exact", "gene", "hierarchy", "extended"].index)
    assert [path[0] for path, _, kind in listed if kind == "exact"] == exact
    if support in ("gene", "hierarchy", "extended"):
        assert support in kinds and "exact" not in kinds
        assert candidate.matching_phenotypes == []


@pytest.mark.parametrize("name", list(EVIDENCE_GRAPHS))
def test_the_evidence_is_the_same_whatever_the_edge_order_or_the_shortcut(name):
    """One assembly, one stable order: the listed paths, their relations and
    the counts do not depend on the order the graph's edges were inserted in or
    on the gene shortcut (exact one-step first, then the allowed two-step
    relations, ties by full id and relation)."""
    seen = {(rev, cut): (_listed(c), _carried_paths(c), c.evidence_package.get("paths_found"),
                         c.matching_phenotypes, c.supporting_genes)
            for rev in (False, True) for cut in (True, False)
            for c in [_explained(name, rev, cut)]}
    assert len({repr(v) for v in seen.values()}) == 1, seen


@pytest.mark.parametrize("name", ["B1", "B2", "B3", "B4", "B5"])
def test_two_step_relations_are_found_whatever_the_search_budget(name):
    """The two-step check is per target, from the neighbour index: a search
    budget of one path per phenotype still finds every required two-step
    relation, and says the longer search was limited."""
    _, _, _, required, _ = EVIDENCE_GRAPHS[name]
    candidate = _explained(name, search={"max_paths_per_source": 1})
    listed = [path for path, _, _ in _listed(candidate)]
    assert all(nodes in listed for nodes, _ in required), listed
    assert candidate.evidence_package["coverage"]["complete_depth"] == 2


def test_a_search_cut_short_is_said_and_a_whole_search_is_not():
    """C1 and C2: the same two unconnected parts. Searched whole, nothing was
    found and nothing was cut; with the longer search's budget used up (one
    path per phenotype), the coverage names the limit it reached."""
    whole = _explained("C1")
    assert whole.evidence_package["coverage"]["limits"] == []
    assert whole.evidence_package["paths_found"] == 0
    assert whole.evidence_package["paths_found_complete"] is True
    cut = _explained("C1", search={"max_paths_per_source": 1})
    coverage = cut.evidence_package["coverage"]
    assert coverage["limits"] == ["paths_per_input"]
    assert (coverage["complete_depth"], coverage["search_depth"]) == (2, 4)
    assert cut.evidence_package["paths_found_complete"] is False


def test_a_relation_that_cannot_be_read_leaves_the_row_not_fully_checked(monkeypatch, caplog):
    """A read of the graph that fails during the two-step check is not taken
    for an absence: the direct annotations stay checked, the coverage says the
    two-step relations were not, and the failure's text goes to the log only."""
    used, edges, *_ = EVIDENCE_GRAPHS["B1"]
    kg = _token_graph(edges + [("P1", POD, "D1")])
    real = kg.get_neighbors

    def failing(node_id, edge_types=None, direction="both"):
        if edge_types and EdgeType.GENE_HAS_PHENOTYPE in edge_types:
            raise OSError("/srv/secret/kg.json: read failed")
        return real(node_id, edge_types, direction)

    monkeypatch.setattr(kg, "get_neighbors", failing)
    pipeline = stub_ranked_pipeline(kg, [_token_id("D1")], shortcut=False)
    candidate = pipeline.run(PatientPhenotypes(patient_id="f", phenotypes=[
        _token_id("P1").local_id]), top_k=1).candidates[0]
    package = candidate.evidence_package
    assert candidate.matching_phenotypes == [_token_id("P1").local_id]
    assert package["coverage"]["complete_depth"] == 1
    assert package["coverage"]["failed"] == "two_step_unread"
    assert "/srv/secret" not in repr(package) and "read failed" not in repr(package)
    assert "read failed" in caplog.text
    # The direct annotations are counted whole; the gene relation the longer
    # search found is not all of them (fix round 1, F1).
    assert package["paths_by_kind"] == {"exact": {"found": 1, "complete": True},
                                        "gene": {"found": 1, "complete": False}}


def test_the_returned_rows_keep_their_order_and_scores_with_explanations_on_or_off():
    """R06 on a small graph: the evidence changes no score, rank or row; the
    exact matches are carried with explanations off too."""
    used, edges, *_ = EVIDENCE_GRAPHS["C3"]
    kg = _token_graph(edges + [("P1", POD, "D2"), ("G1", GHP, "P1"), ("G1", GAWD, "D3")])
    targets = [_token_id(d) for d in ("D3", "D1", "D2")]
    terms = [_token_id(t).local_id for t in used]
    rows = {}
    for explanations in (True, False):
        result = stub_ranked_pipeline(kg, targets).run(
            PatientPhenotypes(patient_id="r6", phenotypes=terms), top_k=3,
            include_explanations=explanations)
        rows[explanations] = [(c.rank, str(c.disease_id), c.score, c.matching_phenotypes)
                              for c in result.candidates]
    assert rows[True] == rows[False]
    assert [(rank, disease) for rank, disease, *_ in rows[True]] == [
        (i, str(target)) for i, target in enumerate(targets, start=1)]


def test_the_written_explanation_draws_each_step_the_way_its_edge_points():
    """The written explanation lists the paths of the one assembly, and a step
    walked against its edge (the gene's `gene_has_phenotype` read from the
    phenotype) points back: at 768e217f every step was drawn "-->"."""
    explanation = _explained("B1").explanation
    assert ("P1 <--[gene has phenotype]-- G1 --[gene associated with disease]--> D1"
            in explanation)


# =============================================================================
# The words that describe it (BACKLOG 118, D2a)
# =============================================================================
#: Each small graph's state and words (`src/core/evidence_words.py`): what was
#: found and how much was checked, never a strength. At 768e217f (and at D1)
#: every one of them read a shortest-distance label instead ("Strong path
#: support" for two steps or fewer, "Weak path support" for C8's three,
#: "Insufficient evidence" for C1).
_DESCRIBED = {
    "A100": ("direct", "Direct annotation 1/1"), "A101": ("direct", "Direct annotation 1/1"),
    "A2": ("direct", "Direct annotation 2/2"), "B1": ("indirect", "Via gene, direct 0/1"),
    "B2": ("indirect", "Via hierarchy, direct 0/1"), "B3": ("indirect", "Via gene, direct 0/1"),
    "B4": ("indirect", "Via gene, direct 0/1"), "B5": ("indirect", "Via hierarchy, direct 0/1"),
    "C1": ("none_in_scope", "Nothing found within the checked scope"),
    "C3": ("direct", "Direct annotation 2/2"), "C4": ("direct", "Direct annotation 7/7"),
    "C5": ("direct", "Direct annotation 1/1"),
    "C8": ("extended", "Extended relation, shortest 3 steps"),
}
#: Words no description holds: no grade, no strength, no confidence (D2b's).
_GRADE = re.compile(r"\b(strong|weak|high|medium|low|confiden\w*|probab\w*)\b", re.I)


@pytest.mark.parametrize("name", list(_DESCRIBED))
def test_each_graph_reads_what_was_found_never_a_grade(name):
    candidate = _explained(name)
    package = candidate.evidence_package
    status, label = _DESCRIBED[name]
    assert (package.get("status"), candidate.evidence_label) == (status, label)
    assert package["evidence_label"] == label and package["evidence_rule"] == (
        "evidence-description/v1")
    # The explanation's score line says what the score is not (`SCORE_MEANING`).
    from src.reasoning import SCORE_MEANING

    for text in (label, package["summary"], candidate.explanation.replace(SCORE_MEANING, "")):
        assert not _GRADE.search(text), text


@pytest.mark.parametrize("name", ["A101", "B2", "B4", "C3", "C8"])
def test_a_larger_search_budget_changes_no_description(name):
    """R08: raising the search budget never turns the first short path into a
    stronger word; the description is the kind of relation, the budget only
    whether the search was cut short."""
    small = _explained(name, search={"max_paths_per_source": 1})
    large = _explained(name, search={"max_paths_per_source": 10_000})
    assert small.evidence_label == large.evidence_label == _DESCRIBED[name][1]
    assert "search_limited" in small.evidence_package["notes"]
    assert "search_limited" not in large.evidence_package["notes"]


def test_indirect_relations_are_listed_apart_and_never_counted():
    """C3: a parent and its child term, both annotated: two direct matches of
    two, the hierarchy paths between them listed after them and never added
    to x, and no word that makes two related terms two independent sources."""
    candidate = _explained("C3")
    package = candidate.evidence_package
    assert (package["exact_matches"], package["inputs_used"]) == (2, 2)
    assert package["support"] == ["exact", "hierarchy"]
    assert package["summary"].startswith(
        "2 of the 2 phenotypes used are annotated directly to this disease. Indirect "
        "relations are listed apart and not counted.")
    explanation = candidate.explanation
    assert "**Direct annotation:**" in explanation and "**Via the hierarchy:**" in explanation
    assert "Direct Evidence" not in explanation
    assert explanation.index("**Direct annotation:**") < explanation.index(
        "**Via the hierarchy:**")


def test_a_cut_search_a_failed_read_no_match_and_explanations_off_read_apart(monkeypatch):
    """R08: nothing found in a search cut short, a graph that could not be
    read, nothing found in a search run whole, and no evidence asked for are
    four states, each with its own words; none reads "insufficient"."""
    limited = _explained("C2", search={"max_paths_per_source": 1})
    whole = _explained("C1")
    off = _explained("C6", explanations=False)
    used, edges, *_ = EVIDENCE_GRAPHS["A2"]
    kg = _token_graph(edges)
    real = kg.get_neighbors

    def failing(node_id, edge_types=None, direction="both"):
        if edge_types and EdgeType.IS_A in edge_types:
            raise OSError("/srv/secret/kg.json: read failed")
        return real(node_id, edge_types, direction)

    monkeypatch.setattr(kg, "get_neighbors", failing)
    unread = stub_ranked_pipeline(kg, [_token_id("D1")]).run(PatientPhenotypes(
        patient_id="f", phenotypes=[_token_id(t).local_id for t in used]), top_k=1).candidates[0]
    states = {
        "limited": (limited.evidence_package["status"], limited.evidence_label),
        "unread": (unread.evidence_package["status"], unread.evidence_label),
        "whole": (whole.evidence_package["status"], whole.evidence_label),
        "off": (off.evidence_package, off.evidence_label),
    }
    assert states == {
        "limited": ("limited", "Search limited, nothing found yet"),
        "unread": ("incomplete", "Could not be fully checked, direct 2/2"),
        "whole": ("none_in_scope", "Nothing found within the checked scope"),
        "off": (None, None),
    }
    assert "the limit of 1 path per phenotype was reached" in limited.evidence_package["summary"]
    assert "two-step relations could not be read" in unread.evidence_package["summary"]
    assert "read failed" not in unread.evidence_package["summary"]
    assert off.matching_phenotypes == [_token_id("P1").local_id]
    assert whole.matching_phenotypes == []


def test_a_contrary_source_record_outside_the_graph_invents_no_conflict():
    """C7: a source's NOT record kept outside the graph (no edge of this
    build carries a qualifier) leaves the graph's annotation as it is: direct
    1/1, with no conflict note, since nothing the graph holds says one."""
    candidate = _explained("C7")
    package = candidate.evidence_package
    assert candidate.evidence_label == "Direct annotation 1/1"
    assert not {"conflict", "conflict_to_review"} & set(package["notes"])
    assert "conflict" not in repr(package).lower()


def test_the_total_budget_is_its_own_limit_and_takes_no_exact_or_two_step_relation():
    """R09: the request's total path budget, apart from a phenotype's. With
    50 paths in all, the search stops after P1's 100 and never searches from
    P2; the coverage names both limits, and the exact annotations of both
    phenotypes are still checked (2/2), outside any budget."""
    candidate = _explained("A2", search={"max_total_paths": 50})
    package = candidate.evidence_package
    assert package["coverage"]["limits"] == ["paths_per_input", "total_paths"]
    assert candidate.evidence_label == "Direct annotation 2/2"
    assert [path for path, _, kind in _listed(candidate) if kind == "exact"] == [
        ["P1", "D1"], ["P2", "D1"]]
    assert "search_limited" in package["notes"]
    assert "the limit of 50 paths in all was reached" in package["summary"]


# =============================================================================
# Fix round 1 (2026-12-18): more relations than a list holds (probe-1's F1, F2)
# =============================================================================
GCD = "gene_causes_disease"
#: Sixteen gene relations from P1 to D1: G1..G15 associated with it, G1 also
#: causing it. Ten are listed besides the exact ones.
_MANY_GENES = ([(f"G{i}", GHP, "P1") for i in range(1, 16)]
               + [(f"G{i}", GAWD, "D1") for i in range(1, 16)] + [("G1", GCD, "D1")])
#: Eleven gene relations, then P9, a narrower term of P1 annotated to D1: in the
#: stable order the genes' ids ("disgenet:") come before the term's ("hpo:").
_GENES_THEN_HIERARCHY = ([(f"G{i}", GHP, "P1") for i in range(1, 12)]
                         + [(f"G{i}", GAWD, "D1") for i in range(1, 12)]
                         + [("P9", IS_A, "P1"), ("P9", POD, "D1")])


def _served(edges, used=("P1",)):
    """D1 as the pipeline returns it over `edges`, explanations on."""
    pipeline = stub_ranked_pipeline(_token_graph(edges), [_token_id("D1")])
    return pipeline.run(PatientPhenotypes(patient_id="many", phenotypes=[
        _token_id(t).local_id for t in used]), top_k=1).candidates[0]


def test_each_kind_is_counted_over_every_path_found_not_over_those_listed():
    """F1: sixteen gene relations found (the two-step check is whole), ten
    listed. Kinds were counted in the list only, so the page said "10 via a
    gene" and the written explanation "…and 7 more". The package says how
    many of each kind were found and whether that is all of them, and the
    explanation counts what it leaves out from that."""
    candidate = _served(_MANY_GENES)
    package = candidate.evidence_package
    assert package["paths_by_kind"] == {"gene": {"found": 16, "complete": True}}
    assert (package["paths_found"], len(package["paths"]), package["notes"]) == (
        16, 10, ["more_not_shown"])
    section = candidate.explanation.split("**Via a gene:**\n")[1].split("\n\n")[0]
    assert section.splitlines()[3:] == ["- …and 13 more"]


def test_a_kind_found_is_listed_whatever_comes_before_it():
    """F2: P9's hierarchy step came after eleven gene relations, so the ten
    paths listed, the five-path lists and the written explanation were all
    genes while the row read "Via gene and hierarchy". Every list cut to a
    size keeps the first path of each kind found, in the stable order, and a
    shorter list is part of a longer one."""
    candidate = _served(_GENES_THEN_HIERARCHY)
    hierarchy = (["P1", "P9", "D1"], [(IS_A, "reverse"), (POD, "forward")], "hierarchy")
    assert candidate.evidence_label == "Via gene and hierarchy, direct 0/1"
    assert [kind for *_, kind in _listed(candidate)] == ["gene"] * 9 + ["hierarchy"]
    assert _listed(candidate)[-1] == hierarchy
    carried = _carried_paths(candidate)
    assert carried["reasoning_paths"] == carried["direct_paths"]
    assert carried["direct_paths"][-1] == ["P1", "P9", "D1"] and len(carried["direct_paths"]) == 5
    assert all(path in carried["paths"] for path in carried["direct_paths"])
    assert candidate.evidence_package["paths_by_kind"] == {
        "gene": {"found": 11, "complete": True}, "hierarchy": {"found": 1, "complete": True}}
    assert ("**Via the hierarchy:**\n- P1 <--[is a]-- P9 --[phenotype of disease]--> D1"
            in candidate.explanation)


def test_a_budget_of_one_is_said_in_the_singular():
    """F4: a budget of one read "the limit of 1 paths per phenotype"."""
    per_input = _explained("C2", search={"max_paths_per_source": 1}).evidence_package
    in_all = _explained("A2", search={"max_total_paths": 1}).evidence_package
    assert "the limit of 1 path per phenotype was reached" in per_input["summary"]
    assert "the limit of 1 path in all was reached" in in_all["summary"]


# Fix round 2 (the adversarial probe of `5196450f`). G12 is the one gene of
# twelve with two relations to D1 (associated with it and causing it), and
# the last by id.
GCD = "gene_causes_disease"
_TWELVE_GENES = ([(f"G{i}", GHP, "P1") for i in range(1, 13)]
                 + [(f"G{i}", GAWD, "D1") for i in range(1, 13)] + [("G12", GCD, "D1")])


def _key_genes(candidate):
    """The written explanation's "Genes on the paths found" lines."""
    return candidate.explanation.split("### Genes on the paths found\n")[1].split("\n\n")[0] \
        .splitlines()


def test_the_written_explanations_genes_are_counted_over_every_path_found():
    """N1: the written explanation counted each gene's paths among the ten
    listed, so G12, the gene with the most relations, was not named, five
    genes read "(1 evidence paths)" as if that were all, and nothing said
    seven more were found. Each gene's paths are counted over every path
    found, as the package counts its kinds; the genes with the most come
    first; a cut list says how many genes it leaves out. Fix round 3 (G1): a
    count is whole only when every kind that can pass through a gene was
    counted whole, and the longer kind never is once a path was found, so
    each count and the genes left out say "at least"."""
    candidate = _served(_TWELVE_GENES)
    assert candidate.evidence_package["paths_by_kind"] == {"gene": {"found": 13, "complete": True}}
    assert len(candidate.supporting_genes) == 12
    assert _key_genes(candidate) == ["- G12 (at least 2 evidence paths)"] + [
        f"- G{i} (at least 1 evidence path)" for i in range(1, 5)] + ["- …and at least 7 more"]
    # C8: P1 ← P3 ← G1 → D1, three steps; such a count is a lower bound.
    longer = _explained("C8")
    assert longer.evidence_package["paths_by_kind"] == {"extended": {"found": 1,
                                                                     "complete": False}}
    assert _key_genes(longer) == ["- G1 (at least 1 evidence path)"]


#: The probe of `9efc66a2`, G1: P1 ← P4 ← G2 → D1 and P1 ← P3 ← G1 → D1, with
#: P1 ← G1 → D1. The search keeps one path per node and length, so whether
#: G1's three-step path is kept depends on the order its edges are read.
_GRAPH_Y = [("G1", GHP, "P1"), ("G1", GAWD, "D1"), ("P4", IS_A, "P1"), ("G2", GHP, "P4"),
            ("G2", GAWD, "D1"), ("P3", IS_A, "P1"), ("G1", GHP, "P3")]


@pytest.mark.parametrize("reverse", [False, True], ids=["listed", "reversed"])
def test_a_genes_count_is_whole_only_when_every_kind_through_a_gene_was(reverse):
    """G1 (fix round 3): a gene's count was judged whole by the kinds of the
    paths found through it, so G1 read "(1 evidence path)" with its edges in
    one order, its three-step path dropped by the search, and "(at least 2
    evidence paths)" in the other. A longer path is never counted whole once
    any path was found, so no gene's count reads whole. G2 (fix round 3):
    a neutral heading, never "Key Associated Genes", and no path score,
    the search's edge-type weighting, which ranked a path through a gene
    above a direct annotation."""
    candidate = _served(_GRAPH_Y[::-1] if reverse else _GRAPH_Y)
    genes = _key_genes(candidate)
    assert genes and all("(at least " in line for line in genes), genes
    assert "Key Associated Genes" not in candidate.explanation
    assert "(score:" not in candidate.explanation


def test_paths_that_differ_only_by_a_relation_are_one_node_list():
    """N2: G1 is associated with D1 and causes it, two paths the package
    keeps apart by their relations. The node lists (the API's
    `reasoning_paths`, the package's `direct_paths`) carried the same list
    twice, which reads as one path counted twice. Each node sequence is
    listed once there, with explanations on or off, and the five are still
    filled when more sequences were found."""
    edges = [("G1", GHP, "P1"), ("G1", GAWD, "D1"), ("G1", GCD, "D1")]
    six = edges + [(f"G{i}", rel, end) for i in range(2, 7)
                   for rel, end in ((GHP, "P1"), (GAWD, "D1"))]
    for explanations in (True, False):
        for graph, lists in ((edges, [["P1", "G1", "D1"]]),
                             (six, [["P1", f"G{i}", "D1"] for i in range(1, 6)])):
            pipeline = stub_ranked_pipeline(_token_graph(graph), [_token_id("D1")])
            candidate = pipeline.run(PatientPhenotypes(patient_id="two", phenotypes=[
                _token_id("P1").local_id]), top_k=1,
                include_explanations=explanations).candidates[0]
            carried = _carried_paths(candidate)
            assert carried["reasoning_paths"] == lists
            if explanations:
                assert carried["direct_paths"] == lists
    package = _served(edges).evidence_package
    assert [p["relations"] for p in package["paths"]] == [[GHP, GAWD], [GHP, GCD]]
    assert (package["paths_found"], package["paths_by_kind"]) == (
        2, {"gene": {"found": 2, "complete": True}})


# =============================================================================
# What an old graph recorded for a direct annotation (BACKLOG 118, K00 items 2
# and 12; Codex's R9 review, 2026-12-20)
# =============================================================================
# Every kg.json keeps one number per `phenotype_of_disease` pair, the edge's
# weight (`HPOAnnotationParser.parse_frequency`): 0/n and 0% give 0.0;
# Excluded (HP:0040285), 0.5% and 1/200 all give 0.005; a missing or
# unparsable frequency, Obligate, 100% and 12/12 give 1.0. At 945d0d0a each
# such edge was a direct annotation like any other: "Direct annotation 1/1",
# its path listed as direct, for a phenotype the source records in none of
# its patients (Codex's evidence-observed.json, seven one-edge graphs). The
# edge is kept and counted (x/y keeps its meaning: annotated directly), and
# every place the row's evidence is said names what was recorded and its
# limit. These are the old-graph hint's cases, apart from R08's read failures.
def _parsed(frequency):
    """The weight the graph records for an HPOA frequency, by the real parser."""
    from src.data_sources.hpo_annotations import HPOAnnotationParser

    return HPOAnnotationParser.parse_frequency(frequency)


def _recorded(edges, used=("P1",), targets=("D1",), explanations=True):
    """`targets` as the pipeline returns them over `edges`."""
    pipeline = stub_ranked_pipeline(_token_graph(edges), [_token_id(t) for t in targets])
    return pipeline.run(PatientPhenotypes(patient_id="k00", phenotypes=[
        _token_id(t).local_id for t in used]), top_k=len(targets),
        include_explanations=explanations).candidates


_P1 = str(_token_id("P1").local_id)
#: The limit each recorded value is said with.
_NOT_OBSERVED_SAID = ("frequency 0 recorded (0 of n, or 0%), and this graph keeps no count, so a "
                      "small series is not told apart")
_EXCLUDED_SAID = ("0.005 recorded, shared by Excluded, 0.5% and 1/200, and this graph cannot tell "
                  "which")


def test_a_pair_recorded_as_observed_in_none_is_never_unqualified_support():
    """K00 item 2: 0/7 is recorded as weight 0.0, and the row read "Direct
    annotation 1/1" with its path listed as direct, as for a phenotype seen
    in every patient. The edge stays (matched, counted, listed), and the row,
    its path, its summary and the written explanation say it was not observed
    and what the graph cannot tell."""
    assert _parsed("0/7") == _parsed("0%") == 0.0
    candidate, = _recorded([("P1", POD, "D1", _parsed("0/7"))])
    package = candidate.evidence_package
    assert candidate.matching_phenotypes == [_P1]
    assert (package["status"], package["exact_matches"], package["inputs_used"]) == (
        "direct", 1, 1)
    assert candidate.evidence_label == "Direct annotation 1/1 · 1 not observed"
    assert package["qualified_matches"] == [
        {"phenotype": _P1, "weight": 0.0, "recorded": "not_observed"}]
    exact, = package["paths"]
    assert (exact["kind"], exact["recorded"]) == ("exact", "not_observed")
    assert package["paths_by_kind"] == {"exact": {"found": 1, "complete": True}}
    assert f"1 of them has {_NOT_OBSERVED_SAID}." in package["summary"]
    explanation = candidate.explanation
    assert f"- P1 ({_P1}) · not observed" in explanation
    assert f"Not observed: {_NOT_OBSERVED_SAID}." in explanation
    assert "- P1 --[phenotype of disease]--> D1 · not observed" in explanation


@pytest.mark.parametrize("frequency", ["HP:0040285", "0.5%", "1/200"],
                         ids=["excluded", "half-percent", "one-in-200"])
def test_excluded_and_the_frequencies_it_shares_a_weight_with_are_said_as_such(frequency):
    """K00 item 2: Excluded (HP:0040285), 0.5% and 1/200 are all recorded as
    0.005, so the graph cannot tell an exclusion from a rare finding; each
    read "Direct annotation 1/1". The row names the value recorded and that
    limit, never one of the three, and the edge is not hidden."""
    assert _parsed(frequency) == 0.005
    candidate, = _recorded([("P1", POD, "D1", _parsed(frequency))])
    package = candidate.evidence_package
    assert candidate.matching_phenotypes == [_P1]
    assert candidate.evidence_label == "Direct annotation 1/1 · 1 Excluded or 0.5%"
    assert package["qualified_matches"] == [
        {"phenotype": _P1, "weight": 0.005, "recorded": "excluded_or_rare"}]
    assert package["paths"][0]["recorded"] == "excluded_or_rare"
    assert f"1 of them has {_EXCLUDED_SAID}." in package["summary"]
    assert f"- P1 ({_P1}) · Excluded or 0.5%" in candidate.explanation
    assert f"Excluded or 0.5%: {_EXCLUDED_SAID}." in candidate.explanation


@pytest.mark.parametrize("frequency, weight", [
    ("HP:0040284", 0.02), ("1/50", 0.02), ("", 1.0), ("12/12", 1.0), ("HP:0040281", 0.9)],
    ids=["very-rare", "one-in-50", "missing", "twelve-of-twelve", "very-frequent"])
def test_a_low_positive_a_missing_and_a_true_100_percent_read_as_before(frequency, weight):
    """Controls: a low positive (Very rare, 1/50: 0.02), a missing frequency
    and a true 100% (both 1.0: the graph cannot tell them apart either, and
    neither says the phenotype is absent) read as at 945d0d0a, with no
    qualifier anywhere."""
    assert _parsed(frequency) == weight
    candidate, = _recorded([("P1", POD, "D1", weight)])
    package = candidate.evidence_package
    assert candidate.evidence_label == "Direct annotation 1/1"
    assert package.get("qualified_matches", []) == []
    assert "recorded" not in package["paths"][0]
    assert package["summary"].startswith(
        "1 of the 1 phenotypes used is annotated directly to this disease. Checked completely")
    assert f"- P1 ({_P1})\n" in candidate.explanation


def test_a_row_mixing_positive_and_zero_matches_counts_both_and_names_the_zero():
    """A row with P1 recorded at 0.9 and P2 at 0/7, P3 used and not annotated:
    x/y keeps its meaning (2/3 annotated directly), and the zero is named,
    in the order the phenotypes were used, whatever the edge order."""
    edges = [("P1", POD, "D1", 0.9), ("P2", POD, "D1", 0.0), ("P3", POD, "D2")]
    for order in (edges, edges[::-1]):
        candidate, = _recorded(order, used=("P1", "P2", "P3"))
        package = candidate.evidence_package
        assert candidate.matching_phenotypes == [_P1, _token_id("P2").local_id]
        assert candidate.evidence_label == "Direct annotation 2/3 · 1 not observed"
        assert [m["phenotype"] for m in package["qualified_matches"]] == [
            _token_id("P2").local_id]
        assert [p.get("recorded") for p in package["paths"]] == [None, "not_observed"]


def test_both_recorded_values_in_one_row_are_each_named():
    candidate, = _recorded([("P1", POD, "D1", 0.005), ("P2", POD, "D1", 0.0)],
                           used=("P1", "P2"))
    assert candidate.evidence_label == "Direct annotation 2/2 · 1 not observed, 1 Excluded or 0.5%"


def test_a_row_with_no_exact_edge_reads_as_before_beside_a_zero_elsewhere():
    """Control: D1 is reached only through a gene; P1's 0/7 annotation is to
    D2. D1 reads "Via gene, direct 0/1" as before, D2 names its zero."""
    edges = [("G1", GHP, "P1"), ("G1", GAWD, "D1"), ("P1", POD, "D2", 0.0)]
    via_gene, zero = _recorded(edges, targets=("D1", "D2"))
    assert via_gene.evidence_label == "Via gene, direct 0/1"
    assert via_gene.evidence_package.get("qualified_matches", []) == []
    assert zero.evidence_label == "Direct annotation 1/1 · 1 not observed"


def test_explanations_off_carry_the_match_and_name_what_it_recorded():
    """F1 (fix round 1): with explanations off a row carries its matches and
    no package, and its label was None, so a match recorded at 0/7 or as
    Excluded read as plainly as one at 0.9 wherever it was listed. Such a
    row's label now names what was recorded ("Not requested · 1 not
    observed"), a row whose matches record support keeps none (None, as
    before), and no match is dropped."""
    p2 = _token_id("P2").local_id
    edges = [("P1", POD, "D1", 0.0), ("P1", POD, "D2", 0.005), ("P1", POD, "D3", 0.9),
             ("P1", POD, "D4", 0.9), ("P2", POD, "D4", 0.0), ("P1", POD, "D5", 0.005),
             ("P2", POD, "D5", 0.0)]
    rows = _recorded(edges, used=("P1", "P2"), targets=("D1", "D2", "D3", "D4", "D5"),
                     explanations=False)
    assert [c.evidence_package for c in rows] == [None] * 5
    assert [c.evidence_label for c in rows] == [
        "Not requested · 1 not observed", "Not requested · 1 Excluded or 0.5%", None,
        "Not requested · 1 not observed", "Not requested · 1 not observed, 1 Excluded or 0.5%"]
    assert [c.matching_phenotypes for c in rows] == [[_P1]] * 3 + [[_P1, p2]] * 2


def test_the_recorded_values_change_no_rank_or_score_with_explanations_on_or_off():
    """R06 on a small graph with the recorded values above: the same rows,
    ranks and unrounded scores with explanations on and off."""
    edges = [("P1", POD, "D1", 0.0), ("P1", POD, "D2", 0.005), ("P1", POD, "D3", 0.02),
             ("P2", POD, "D3", 1.0)]
    rows = {}
    for explanations in (True, False):
        rows[explanations] = [(c.rank, str(c.disease_id), c.score, c.matching_phenotypes)
                              for c in _recorded(edges, used=("P1", "P2"),
                                                 targets=("D2", "D3", "D1"),
                                                 explanations=explanations)]
    assert rows[True] == rows[False]
    assert [score for *_, score, _ in rows[True]] == [-0.1, -0.2, -0.30000000000000004]


# =============================================================================
# R08: a read of the exact check that fails (Codex's R8 review, CHECKS 2)
# =============================================================================
# The exact check (the candidate's incoming `phenotype_of_disease`) sat outside
# the two-step check's error handling, so a read failure there raised out of
# `DiagnosisPipeline.run` and no row came back (Codex's faults.json:
# `exact_read`, OSError, row_returned false). A read failure, an unknown state,
# kept apart from the recorded values above (Codex: never one test for both).
_MARKER = "R8_EXACT_MARKER"


def _exact_read_fails(monkeypatch, kg, target="D1"):
    """`kg` with the read of `target`'s incoming `phenotype_of_disease` edges
    failing, as Codex's probe injected it (`fault_probes.py`)."""
    import errno

    real = kg.get_neighbors

    def failing(node_id, edge_types=None, direction="both"):
        if (direction == "in" and edge_types == [EdgeType.PHENOTYPE_OF_DISEASE]
                and node_id == _token_id(target)):
            raise OSError(errno.EIO, f"/srv/secret/kg.json: {_MARKER}")
        return real(node_id, edge_types, direction)

    monkeypatch.setattr(kg, "get_neighbors", failing)
    return kg


def _logged_once(caplog):
    return [r for r in caplog.records if r.exc_info and _MARKER in str(r.exc_info[1])]


def test_a_failed_read_of_the_direct_annotations_leaves_that_row_not_checked(
        monkeypatch, caplog):
    """R08: D1's direct annotations cannot be read. The request is answered:
    D1 and D2 keep their ranks and scores; D1 says it could not be checked
    and what was not read, lists no match, path or gene (no 0/N, no "nothing
    found", no "checked"), and its written explanation says the same; D2
    reads as it would. The exception goes to the log once, where caught, and
    into no word a reader sees."""
    edges = [("P1", POD, "D1"), ("P1", POD, "D2"), ("G1", GHP, "P1"), ("G1", GAWD, "D1")]
    kg = _exact_read_fails(monkeypatch, _token_graph(edges))
    result = stub_ranked_pipeline(kg, [_token_id("D1"), _token_id("D2")]).run(
        PatientPhenotypes(patient_id="r08", phenotypes=[_P1]), top_k=2)
    unread, other = result.candidates
    assert [(c.rank, str(c.disease_id), c.score) for c in result.candidates] == [
        (1, str(_token_id("D1")), -0.1), (2, str(_token_id("D2")), -0.2)]
    package = unread.evidence_package
    assert (package["status"], package["exact_matches"], package["inputs_used"]) == (
        "incomplete", None, 1)
    assert (package["coverage"]["failed"], package["coverage"]["complete_depth"]) == (
        "exact_unread", 0)
    assert unread.evidence_label == "Could not be fully checked, direct not read"
    assert (unread.matching_phenotypes, unread.reasoning_paths, unread.supporting_genes) == (
        [], [], [])
    # Unknown, never 0 (F2, fix round 1).
    assert (package["paths"], package["paths_found"], package["paths_by_kind"]) == (
        [], None, {})
    assert package["paths_found_complete"] is False
    assert package["summary"] == (
        "The graph's direct annotations of this disease could not be read, so this row was "
        "not checked: no phenotype is said to match or not, and no path is listed.")
    assert ("### Matching Phenotypes\n- Not checked: the graph's direct annotations of this "
            "disease could not be read.\n") in unread.explanation
    for text in (unread.evidence_label, package["summary"], unread.explanation):
        assert not re.search(r"\b0/1\b|[Nn]othing found|[Cc]hecked completely", text), text
    for text in (repr(package), unread.explanation):
        assert _MARKER not in text and "/srv/secret" not in text
    assert len(_logged_once(caplog)) == 1
    assert other.evidence_label == "Direct annotation 1/1"
    assert other.matching_phenotypes == [_P1]


def test_with_explanations_off_a_failed_direct_read_refuses_the_result(monkeypatch, caplog):
    """R08 with explanations off: no package or label is returned, so a row
    whose direct annotations could not be read could not say so, and its
    empty `matching_phenotypes` would read 0/N. Consistent output cannot be
    guaranteed, so the result is refused, with a reason that names no
    exception text; the exception is logged once."""
    from src.core.types import ResultRefused

    kg = _exact_read_fails(monkeypatch, _token_graph([("P1", POD, "D1"), ("P1", POD, "D2")]))
    with pytest.raises(ResultRefused) as refused:
        stub_ranked_pipeline(kg, [_token_id("D1"), _token_id("D2")]).run(
            PatientPhenotypes(patient_id="r08", phenotypes=[_P1]), top_k=2,
            include_explanations=False)
    assert refused.value.code == "EVIDENCE_UNREAD"
    assert str(refused.value) == (
        "EVIDENCE_UNREAD: the direct annotations of a returned disease could not be read "
        "from the graph, so its matching phenotypes are not known, and with explanations off "
        "its row cannot say so. The cause is in the service log; with explanations on, that "
        "row is marked as not checked and the others are shown.")
    assert _MARKER not in str(refused.value)
    assert len(_logged_once(caplog)) == 1


def _r08_states(monkeypatch):
    """The five states R08 keeps apart, each a returned row over P1: the
    direct annotations unread, the two-step relations unread (one direct
    match), nothing found in a search cut short, nothing found in a search
    run whole, and explanations off (one direct match)."""
    used = (_P1,)
    exact = _exact_read_fails(monkeypatch, _token_graph([("P1", POD, "D1")]))
    two_step = _token_graph([("G1", GHP, "P1"), ("G1", GAWD, "D1"), ("P1", POD, "D1")])
    real = two_step.get_neighbors

    def gene_read_fails(node_id, edge_types=None, direction="both"):
        if edge_types and EdgeType.GENE_HAS_PHENOTYPE in edge_types:
            raise OSError("/srv/secret/kg.json: read failed")
        return real(node_id, edge_types, direction)

    monkeypatch.setattr(two_step, "get_neighbors", gene_read_fails)

    def run(kg, explanations=True, **search):
        return stub_ranked_pipeline(kg, [_token_id("D1")], search=search).run(
            PatientPhenotypes(patient_id="r08", phenotypes=list(used)), top_k=1,
            include_explanations=explanations).candidates[0]

    return {"exact_unread": run(exact), "two_step_unread": run(two_step),
            "limited": run(_token_graph(SPEC_GRAPHS["C2"][1]), max_paths_per_source=1),
            "none_in_scope": run(_token_graph(EVIDENCE_GRAPHS["C1"][1])),
            "off": run(_token_graph(SPEC_GRAPHS["C6"][1]), explanations=False)}


def test_the_five_states_r08_keeps_apart_each_read_their_own(monkeypatch):
    """Codex's R8 review, CHECKS 2: the direct annotations unread, the
    two-step relations unread, a search cut short, nothing found in the
    checked scope and explanations off are told apart by the package's
    state, its words, what failed and the exact matches (unknown is None,
    never 0)."""
    def said(c):
        pkg = c.evidence_package
        if pkg is None:
            return (None, c.evidence_label, None, len(c.matching_phenotypes))
        return (pkg["status"], c.evidence_label, pkg["coverage"]["failed"], pkg["exact_matches"])

    states = {name: said(c) for name, c in _r08_states(monkeypatch).items()}
    assert states == {
        "exact_unread": ("incomplete", "Could not be fully checked, direct not read",
                         "exact_unread", None),
        "two_step_unread": ("incomplete", "Could not be fully checked, direct 1/1",
                            "two_step_unread", 1),
        "limited": ("limited", "Search limited, nothing found yet", None, 0),
        "none_in_scope": ("none_in_scope", "Nothing found within the checked scope", None, 0),
        "off": (None, None, None, 1),
    }
