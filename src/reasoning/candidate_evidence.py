"""
# ==============================================================================
# Module: src/reasoning/candidate_evidence.py
# ==============================================================================
# Purpose: The evidence for the disease candidates a result returns, found once
#          per request and read by every output (BACKLOG 118, D1).
#
# Dependencies:
#   - Internal: src.core.types, src.reasoning.path_reasoning,
#               src.reasoning.explanation_generator (the exact-match definition)
#
# **One assembly** (Codex's handoff of 2026-12-17, Diagnosis): after the model
# has ranked and the result has been cut at Top-K, each returned disease is
# checked against every phenotype used (deduplicated):
#
#   1. its direct annotations: the disease's incoming `phenotype_of_disease`
#      edges from the exact term (`find_matching_phenotypes`), always, whatever
#      else was found;
#   2. the allowed two-step relations, per target from the graph's neighbour
#      index: via a gene (`gene_has_phenotype`, then `gene_associated_with_disease`
#      or `gene_causes_disease`) and via the hierarchy (one `is_a` step, either
#      way, on the phenotype's side or the disease's, with one
#      `phenotype_of_disease` step). Each distinct intermediate and relation is
#      its own path; the same path read twice is one;
#   3. longer paths, from the bounded search the pipeline has always run
#      (`PathReasoner.search`, with the gene shortcut when it is on), its budget
#      unchanged, and what limit it reached.
#
# The paths are kept in one stable order (exact one-step first in the order of
# the inputs, then the allowed two-step relations, then the others; ties by
# length, input, full node ids, relation and direction), and every output (the
# candidate's matches, supporting genes and paths, the evidence package, the
# written explanation, the API, the page and its exports) is projected from
# this one result: nothing searches again.
#
# **Counted whole, listed by one rule** (fix round 1, 2026-12-18): how many
# paths of each kind were found, and whether that count is all of them, is
# read from every path found (`found_by_kind`, `kind_complete`), never from a
# list cut for display; and every list cut to a size (the package's paths, the
# five-path lists, the paths the page shows before "More paths") is cut by
# one rule (`evidence_words.listed`), which keeps the first path of each kind
# found, so a cut never hides a kind the row's words name.
#
# **A list without relations lists each node sequence once** (fix round 2):
# the five-path lists are node lists, so paths that differ only by a relation
# are one entry there (`listed_by_nodes`), while the package's paths keep them
# apart; and the written explanation's genes are counted over every path found.
#
# **What a direct annotation recorded** (2026-12-20, K00 items 2 and 12): the
# exact check also reads each match's edge weight, the one number a graph
# keeps of its annotation's frequency. A match recorded at 0.0 (0/n, 0%) or
# at the 0.005 Excluded shares with 0.5% and 1/200 stays a match, counted and
# listed (no edge is dropped by its weight), and is named in `recorded`, so
# every output says what was recorded beside it (`evidence_words`).
#
# **A read that fails is the row's, never the request's** (R08, 2026-12-20):
# a failed read of the two-step relations leaves the row checked to depth 1;
# a failed read of its direct annotations leaves it checked to depth 0, its
# matches unknown and nothing listed (`EXACT_UNREAD`). Either is logged once,
# here, and the other rows and the ranking are kept.
# ==============================================================================
"""
from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.core import evidence_words as words
from src.core.types import DataSource, EdgeType, NodeID, NodeType
from src.reasoning.explanation_generator import find_matching_phenotypes
from src.reasoning.path_reasoning import (
    EXACT,
    EXTENDED,
    FORWARD,
    PATH_KINDS,
    REVERSE,
    VIA_GENE,
    VIA_HIERARCHY,
    DirectPathFinder,
    PathReasoner,
    ReasoningPath,
    path_kind,
)

if TYPE_CHECKING:
    from src.kg.graph import KnowledgeGraph

logger = logging.getLogger(__name__)

#: The depth the direct and two-step checks cover completely.
CHECKED_DEPTH = 2
#: `CandidateEvidence.failed`: the two-step relations could not be read.
TWO_STEP_UNREAD = "two_step_unread"
#: `CandidateEvidence.failed`: the direct annotations could not be read (R08),
#: so nothing of the row was checked (`complete_depth` 0).
EXACT_UNREAD = words.EXACT_UNREAD
#: A limit of the longer search: it stopped on an error (logged, never shown).
SEARCH_FAILED = "search_failed"

_POD = EdgeType.PHENOTYPE_OF_DISEASE
_GHP = EdgeType.GENE_HAS_PHENOTYPE
_GENE_TO_DISEASE = (EdgeType.GENE_ASSOCIATED_WITH_DISEASE, EdgeType.GENE_CAUSES_DISEASE)
__all__ = ["EXACT", "VIA_GENE", "VIA_HIERARCHY", "EXTENDED", "PATH_KINDS", "CandidateEvidence",
           "EXACT_UNREAD", "EvidenceFinder", "path_kind", "path_key", "path_record"]


def path_key(path: ReasoningPath) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """A path's identity: its nodes, relations and directions. Two reads of one
    path have one key; a different intermediate or relation is another path."""
    return (tuple(str(n) for n in path.nodes), tuple(e.value for e in path.edges),
            tuple(path.directions))


def path_record(path: ReasoningPath) -> dict[str, object]:
    """A path as the evidence package lists it."""
    return {"nodes": [str(n) for n in path.nodes],
            "relations": [e.value for e in path.edges],
            "directions": list(path.directions),
            "kind": path_kind(path)}


@dataclass(frozen=True)
class CandidateEvidence:
    """One returned disease's evidence, as found once for the request.

    `inputs` are the phenotypes used, each once, in the request's order;
    `matching` those annotated directly to the disease (the candidate's
    `matching_phenotypes`); `paths` every path found, in the stable order.
    `complete_depth` is how deep every allowed relation was checked (2; 1
    when the two-step relations could not be read, 0 when the direct
    annotations could not be read and nothing is known: `failed`); `search_depth`
    how long a path the bounded search looked for, and `limits` the budgets
    it reached. The search keeps one path per node and length, so the paths
    found are all of them only when the disease has none (`paths_complete`).
    `recorded` holds each match whose edge records no observed frequency
    (`evidence_words.recorded_kind`: 0.0, or the 0.005 Excluded shares), by
    its id: (that kind, the weight recorded), in the order of `matching`;
    the match itself is kept (K00 items 2 and 12)."""

    target: NodeID
    inputs: tuple[str, ...]
    matching: tuple[str, ...]
    paths: tuple[ReasoningPath, ...]
    complete_depth: int
    search_depth: int
    limits: tuple[str, ...] = ()
    failed: str | None = None
    recorded: tuple[tuple[str, str, float], ...] = ()

    @property
    def kinds(self) -> list[str]:
        """The kinds of path found, in listing order, each once."""
        found = {path_kind(p) for p in self.paths}
        return [kind for kind in PATH_KINDS if kind in found]

    @property
    def shortest(self) -> int | None:
        return min((p.length for p in self.paths), default=None)

    @property
    def recorded_counts(self) -> dict[str, int]:
        """How many of the matches record each kind of no observed frequency
        (`recorded`), in `evidence_words.RECORDED_KINDS` order: what the
        row's words say beside them, explanations on or off."""
        return words.recorded_counts([{"recorded": kind} for _, kind, _ in self.recorded])

    @property
    def found_by_kind(self) -> dict[str, int]:
        """How many paths of each kind were found, for the kinds found, in
        listing order: counted over every path, never a list cut for display."""
        counts = Counter(path_kind(p) for p in self.paths)
        return {kind: counts[kind] for kind in PATH_KINDS if counts[kind]}

    def kind_complete(self, kind: str) -> bool:
        """Whether the count of `kind` is every such path: the direct
        annotations always (every phenotype used is checked), the two-step
        relations once they were read (`complete_depth`), longer paths only
        when none was found at all (`paths_complete`)."""
        if kind == EXACT:
            return self.complete_depth >= 1
        if kind in (VIA_GENE, VIA_HIERARCHY):
            return self.complete_depth >= CHECKED_DEPTH
        return self.paths_complete

    def listed(self, room: int, *, every_exact: bool = False) -> list[ReasoningPath]:
        """The paths a list of `room` shows, by the one rule for every list
        cut to a size (`evidence_words.listed`)."""
        return words.listed(self.paths, room, path_kind, every_exact=every_exact)

    def listed_by_nodes(self, room: int) -> list[ReasoningPath]:
        """The paths a list of `room` node sequences shows (the API's
        `reasoning_paths`, the package's `direct_paths`: nodes without
        relations). Two paths that differ only by a step's relation (a gene
        associated with the disease and causing it) are one sequence there,
        so each sequence is listed once, by its first path in the stable
        order, and the list is cut by the one rule (fix round 2, N2)."""
        firsts: dict[tuple[str, ...], ReasoningPath] = {}
        for path in self.paths:
            firsts.setdefault(tuple(str(n) for n in path.nodes), path)
        return words.listed(list(firsts.values()), room, path_kind)

    @property
    def paths_complete(self) -> bool:
        """Whether `paths` are provably every path within `search_depth`. Only
        when none was found, every relation was read and no limit was reached:
        a search that reached every node within its length and not the
        target proves the target has no path that short. Where paths were
        found, the search kept one per node and length, so their count is a
        lower bound ("at least N")."""
        return not (self.failed or self.limits or self.paths)


class EvidenceFinder:
    """Finds the evidence of the candidates a result returns (`gather`)."""

    def __init__(
        self,
        kg: KnowledgeGraph,
        path_reasoner: PathReasoner,
        direct_finder: DirectPathFinder | None = None,
        max_path_length: int | None = None,
    ):
        self.kg = kg
        self.path_reasoner = path_reasoner
        self.direct_finder = direct_finder
        self.max_path_length = max_path_length

    def gather(self, targets: Sequence[NodeID],
               phenotypes: Sequence[str]) -> dict[str, CandidateEvidence]:
        """Each target's evidence, by its id's string, from the phenotypes
        used (HPO ids; repeats and ids the graph does not hold are dropped)."""
        kg = self.kg
        inputs = tuple(dict.fromkeys(
            t for t in phenotypes if kg.has_node(NodeID(source=DataSource.HPO, local_id=t))))
        sources = [NodeID(source=DataSource.HPO, local_id=t) for t in inputs]
        position = {str(s): i for i, s in enumerate(sources)}
        depth = self.max_path_length or self.path_reasoner.config.max_path_length
        wanted = {str(t) for t in targets}

        searched: dict[str, list[ReasoningPath]] = {key: [] for key in wanted}
        limits: tuple[str, ...] = ()
        try:
            search = self.path_reasoner.search(sources, NodeType.DISEASE, kg, max_length=depth)
            limits = search.limits
            found = list(search.paths)
            if self.direct_finder is not None:
                found += self.direct_finder.find_phenotype_gene_disease_paths(sources)
            for path in found:
                if str(path.target) in searched:
                    searched[str(path.target)].append(path)
        except Exception:  # noqa: BLE001 - a search that fails is a limit, never an absence
            logger.exception("The bounded path search failed; longer paths are not checked")
            searched = {key: [] for key in wanted}
            limits = (SEARCH_FAILED,)

        neighbours = _Neighbours(kg)
        evidence: dict[str, CandidateEvidence] = {}
        for target in targets:
            key = str(target)
            if key in evidence:
                continue
            try:
                matching = tuple(find_matching_phenotypes(target, inputs, kg))
                recorded = _recorded(kg, target, matching)
            except Exception:  # noqa: BLE001 - logged; the row says it was not checked
                # R08 (Codex's R8 review, CHECKS 2): one row's read failing is
                # that row's state, never the request's failure, and never an
                # absence. Its matches are unknown, so nothing is listed for
                # it: not the two-step relations (they read the same
                # annotations), not a path of the longer search (it could be
                # a direct one, which the row cannot count).
                logger.exception("The direct annotations of %s could not be read", key)
                evidence[key] = CandidateEvidence(
                    target=target, inputs=inputs, matching=(), paths=(), complete_depth=0,
                    search_depth=depth, limits=limits, failed=EXACT_UNREAD)
                continue
            paths = [ReasoningPath(nodes=[NodeID(source=DataSource.HPO, local_id=t), target],
                                   edges=[_POD], directions=[FORWARD]) for t in matching]
            complete_depth, failed = CHECKED_DEPTH, None
            try:
                paths += neighbours.two_step(sources, target)
            except Exception:  # noqa: BLE001 - logged; the row says it was not fully checked
                logger.exception("The two-step relations of %s could not be read", key)
                complete_depth, failed = 1, TWO_STEP_UNREAD
            paths += searched.get(key, [])
            evidence[key] = CandidateEvidence(
                target=target, inputs=inputs, matching=matching,
                paths=tuple(self._ordered(paths, position)),
                complete_depth=complete_depth, search_depth=depth, limits=limits,
                failed=failed, recorded=recorded)
        return evidence

    def _ordered(self, paths: list[ReasoningPath],
                 position: dict[str, int]) -> list[ReasoningPath]:
        """`paths` once each, scored, in the stable order."""
        unique: dict[tuple, ReasoningPath] = {}
        for path in paths:
            unique.setdefault(path_key(path), path)
        kept = self.path_reasoner.score_paths(list(unique.values()), self.kg)

        def order(path: ReasoningPath) -> tuple:
            kind = path_kind(path)
            group = 0 if kind == EXACT else 1 if kind in (VIA_GENE, VIA_HIERARCHY) else 2
            return (group, path.length, position.get(str(path.source), len(position)),
                    path_key(path))

        return sorted(kept, key=order)


def _recorded(kg: KnowledgeGraph, target: NodeID,
              matching: Sequence[str]) -> tuple[tuple[str, str, float], ...]:
    """The matches of `target` whose `phenotype_of_disease` edge records no
    observed frequency (`evidence_words.recorded_kind`), each as (its id, that
    kind, the lowest such weight), in the order of `matching`: one read of
    the disease's incoming annotations, the edges the match was read from.
    Part of the exact check (K00 items 2 and 12)."""
    if not matching:
        return ()
    weights: dict[str, list[float]] = {}
    for edge in kg.get_edges(target_id=target, edge_type=_POD):
        weights.setdefault(str(edge.source_id), []).append(edge.weight)
    recorded = []
    for term in matching:
        found = weights.get(str(NodeID(source=DataSource.HPO, local_id=term)), [])
        kind = words.recorded_kind(found)
        if kind is not None:
            weight = (words.NOT_OBSERVED_WEIGHT if kind == words.NOT_OBSERVED
                      else words.EXCLUDED_WEIGHT)
            recorded.append((term, kind, weight))
    return tuple(recorded)


class _Neighbours:
    """The neighbour index reads one request needs, each read once."""

    def __init__(self, kg: KnowledgeGraph):
        self.kg = kg
        self._cache: dict[tuple, list] = {}

    def _read(self, node: NodeID, relations: tuple[EdgeType, ...], direction: str) -> list:
        key = (str(node), relations, direction)
        if key not in self._cache:
            self._cache[key] = self.kg.get_neighbors(node, list(relations), direction)
        return self._cache[key]

    def _both(self, node: NodeID, relation: EdgeType) -> list[tuple[NodeID, str]]:
        """`node`'s neighbours by `relation`, with the way node → neighbour walks
        the edge."""
        return ([(n, FORWARD) for n, _ in self._read(node, (relation,), "out")]
                + [(n, REVERSE) for n, _ in self._read(node, (relation,), "in")])

    def two_step(self, sources: Sequence[NodeID], target: NodeID) -> list[ReasoningPath]:
        """Every allowed two-step path from a source to `target`."""
        paths: list[ReasoningPath] = []
        # The target's side: the genes it is linked from, the terms annotated
        # to it, and its hierarchy neighbours.
        genes_in: dict[str, list[tuple[NodeID, EdgeType]]] = {}
        for gene, relation in self._read(target, _GENE_TO_DISEASE, "in"):
            genes_in.setdefault(str(gene), []).append((gene, relation))
        annotated = {str(n) for n, _ in self._read(target, (_POD,), "in")}
        target_isa = self._both(target, EdgeType.IS_A)
        for source in sources:
            # Via a gene: the gene → phenotype edge walked against it, then the
            # gene → disease edge along it.
            for gene, _ in self._read(source, (_GHP,), "in"):
                for linked, relation in genes_in.get(str(gene), []):
                    paths.append(ReasoningPath(nodes=[source, linked, target],
                                               edges=[_GHP, relation],
                                               directions=[REVERSE, FORWARD]))
            # Via the hierarchy, on the phenotype's side: a broader or narrower
            # term annotated to the disease.
            for term, way in self._both(source, EdgeType.IS_A):
                if str(term) in annotated and term != source:
                    paths.append(ReasoningPath(nodes=[source, term, target],
                                               edges=[EdgeType.IS_A, _POD],
                                               directions=[way, FORWARD]))
            # On the disease's side: the phenotype annotated to a broader or
            # narrower disease of the target.
            if target_isa:
                annotated_to = {str(d) for d, _ in self._read(source, (_POD,), "out")}
                for disease, way in target_isa:
                    if str(disease) in annotated_to and disease != target:
                        # target → disease walked `way`, so disease → target
                        # walks the other way.
                        back = REVERSE if way == FORWARD else FORWARD
                        paths.append(ReasoningPath(nodes=[source, disease, target],
                                                   edges=[_POD, EdgeType.IS_A],
                                                   directions=[FORWARD, back]))
        return paths
