"""
`matching_phenotypes`: what the graph annotates directly to each candidate.
==========================================================================
BACKLOG item 17, F6. The API declared the field and the real path never filled
it, while each candidate's explanation listed its matches under "Matching
Phenotypes"; the retired demo answer filled it with the first request
phenotypes. These tests pin the definition the field now states:

  - **exact direct annotation only**: a `phenotype_of_disease` edge from the
    very term to the disease. A phenotype linked only through a gene does not
    match, nor does an ancestor or descendant of an annotated term;
  - **the list as used**: unknown ids dropped, repeats removed, the request's
    spelling and order kept;
  - filled whether or not explanations are asked for, by the helper the
    explanation's section uses: the section lists the first ten of the field,
    in its order, and says how many more there are;
  - carried by the API and the WebUI's CSV.

The definition is pinned on a small graph with an ontology (the helper); what
the pipeline, the API and the CSV carry is pinned on a disease child trained
for real over the demo graph (`tests/fixtures/trained_children`): since K7 no
pipeline is served without a model.

Module: tests/unit/test_matching_phenotypes.py
"""
from __future__ import annotations

import csv
import io
import itertools
import re

import pytest

from src.core.types import (
    DataSource,
    Edge,
    EdgeType,
    Node,
    NodeID,
    NodeType,
    PatientPhenotypes,
)
from src.reasoning import find_matching_phenotypes

SEIZURE = "HP:0001250"
ATAXIA = "HP:0001251"
DELAY = "HP:0001263"
#: A descendant of SEIZURE (epileptic spasm).
SPASM = "HP:0011097"
#: An ancestor of SEIZURE (abnormality of the nervous system).
NERVOUS = "HP:0000707"
#: Well formed, and not a node of this graph.
UNKNOWN = "HP:9999999"

#: Annotated with SEIZURE and ATAXIA, and linked to DELAY through a gene.
D1 = NodeID(source=DataSource.MONDO, local_id="MONDO:0000001")
#: Annotated with ATAXIA, and linked to DELAY through the same gene.
D2 = NodeID(source=DataSource.MONDO, local_id="MONDO:0000002")
#: Linked to DELAY through the gene, and annotated with nothing.
D3 = NodeID(source=DataSource.MONDO, local_id="MONDO:0000003")


def _build_kg():
    from src.kg import KnowledgeGraph

    kg = KnowledgeGraph()
    names = {
        SEIZURE: "Seizure", ATAXIA: "Ataxia", DELAY: "Global developmental delay",
        SPASM: "Epileptic spasm", NERVOUS: "Abnormality of the nervous system",
    }
    for hpo_id, name in names.items():
        kg.add_node(Node(
            id=NodeID(source=DataSource.HPO, local_id=hpo_id),
            node_type=NodeType.PHENOTYPE, name=name, data_sources={DataSource.HPO},
        ))
    gene = NodeID(source=DataSource.DISGENET, local_id="SCN1A")
    kg.add_node(Node(id=gene, node_type=NodeType.GENE, name="SCN1A",
                     data_sources={DataSource.DISGENET}))
    for disease in (D1, D2, D3):
        kg.add_node(Node(id=disease, node_type=NodeType.DISEASE, name=disease.local_id,
                         data_sources={DataSource.MONDO}))

    def edge(source, target, edge_type):
        if isinstance(source, str):
            source = NodeID(source=DataSource.HPO, local_id=source)
        if isinstance(target, str):
            target = NodeID(source=DataSource.HPO, local_id=target)
        kg.add_edge(Edge(source_id=source, target_id=target, edge_type=edge_type, weight=0.9))

    edge(SEIZURE, D1, EdgeType.PHENOTYPE_OF_DISEASE)
    edge(ATAXIA, D1, EdgeType.PHENOTYPE_OF_DISEASE)
    edge(ATAXIA, D2, EdgeType.PHENOTYPE_OF_DISEASE)
    edge(gene, DELAY, EdgeType.GENE_HAS_PHENOTYPE)
    for disease in (D1, D2, D3):
        edge(gene, disease, EdgeType.GENE_ASSOCIATED_WITH_DISEASE)
    edge(SPASM, SEIZURE, EdgeType.IS_A)
    edge(SEIZURE, NERVOUS, EdgeType.IS_A)
    return kg


@pytest.fixture
def kg():
    return _build_kg()


@pytest.fixture
def pipeline(disease_pipeline):
    return disease_pipeline


def _run(pipeline, phenotypes, include_explanations):
    return pipeline.run(
        patient_input=PatientPhenotypes(patient_id="f6", phenotypes=list(phenotypes)),
        top_k=10,
        include_explanations=include_explanations,
    )


def _matches(result):
    return {str(c.disease_id): c.matching_phenotypes for c in result.candidates}


_ENTRY = re.compile(r"- .+ \((HP:\d{7})\)")


def _matching_section(explanation):
    """The ids under the explanation's "### Matching Phenotypes" heading, which
    lists them one per line as "- <name> (<id>)" until a blank line, and the
    last line when it is not an entry (the count of the rest), else None."""
    lines = explanation.splitlines()
    if "### Matching Phenotypes" not in lines:
        return [], None
    section = list(itertools.takewhile(
        bool, lines[lines.index("### Matching Phenotypes") + 1:]
    ))
    more = section.pop() if section and not _ENTRY.fullmatch(section[-1]) else None
    return [_ENTRY.fullmatch(line).group(1) for line in section], more


#: The demo graph's diseases, by the phenotypes annotated to them directly:
#: seizure to Dravet, developmental delay to Rett and CDKL5 deficiency, none to
#: tuberous sclerosis or achondroplasia (reached through genes only).
DRAVET, RETT, CDKL5, TSC, ACHONDROPLASIA = (
    f"mondo:MONDO:{n}" for n in ("0011073", "0010582", "0012091", "0010730", "0007037"))
#: What a request for SEIZURE and DELAY matches, by disease.
_EXPECTED = {DRAVET: [SEIZURE], RETT: [DELAY], CDKL5: [DELAY], TSC: [], ACHONDROPLASIA: []}


# ------------------------------------------------------------------ the definition
def test_only_a_direct_annotation_of_the_exact_term_matches(kg):
    assert find_matching_phenotypes(
        D1, [SEIZURE, ATAXIA, DELAY, SPASM, NERVOUS, UNKNOWN], kg
    ) == [SEIZURE, ATAXIA]
    assert find_matching_phenotypes(D3, [SEIZURE, ATAXIA, DELAY], kg) == []


def test_an_ancestor_or_descendant_of_an_annotated_term_does_not_match(kg):
    """D1 is annotated with SEIZURE. A case listing a descendant (epileptic
    spasm) and an ancestor of it matches nothing there; neither does DELAY,
    linked to D2 only through a gene."""
    assert find_matching_phenotypes(D1, [SPASM, NERVOUS], kg) == []
    assert find_matching_phenotypes(D2, [DELAY], kg) == []


@pytest.mark.parametrize("include_explanations", [False, True])
def test_every_candidate_carries_its_direct_matches(pipeline, include_explanations):
    """Every disease of the model's view is a row; the two reached only through
    genes carry no match at all."""
    result = _run(pipeline, [SEIZURE, DELAY], include_explanations)

    assert _matches(result) == _EXPECTED
    assert all((c.explanation is not None) is include_explanations
               for c in result.candidates)


def test_the_matches_come_from_the_list_as_used(pipeline):
    """Unknown ids dropped, repeats removed, in the request's order and spelling:
    HPO ids as sent, not the graph's `hpo:` node ids."""
    result = _run(
        pipeline, [UNKNOWN, DELAY, SEIZURE, DELAY, SEIZURE], include_explanations=False
    )

    assert result.phenotype_input.used == (DELAY, SEIZURE)
    assert _matches(result) == _EXPECTED


def test_the_explanation_lists_all_of_a_field_of_ten_or_fewer(pipeline):
    result = _run(pipeline, [DELAY, SEIZURE, DELAY], include_explanations=True)

    assert result.candidates
    for candidate in result.candidates:
        assert _matching_section(candidate.explanation) == (
            candidate.matching_phenotypes, None
        ), candidate.disease_id
    assert _matches(result)[DRAVET] == [SEIZURE]


#: A disease annotated directly with every phenotype it is built with.
D_MANY = NodeID(source=DataSource.MONDO, local_id="MONDO:0000004")


def _kg_annotating(phenotypes):
    from src.kg import KnowledgeGraph

    kg = KnowledgeGraph()
    kg.add_node(Node(id=D_MANY, node_type=NodeType.DISEASE, name="many",
                     data_sources={DataSource.MONDO}))
    for hpo_id in phenotypes:
        node_id = NodeID(source=DataSource.HPO, local_id=hpo_id)
        kg.add_node(Node(id=node_id, node_type=NodeType.PHENOTYPE, name=f"Term {hpo_id}",
                         data_sources={DataSource.HPO}))
        kg.add_edge(Edge(source_id=node_id, target_id=D_MANY,
                         edge_type=EdgeType.PHENOTYPE_OF_DISEASE, weight=0.9))
    return kg


#: Twelve terms, requested in an order that is not the ids' own.
_TWELVE = [f"HP:{n:07d}" for n in range(3012, 3000, -1)]


@pytest.mark.parametrize("count, more", [
    (10, None), (11, "- …and 1 more"), (12, "- …and 2 more"),
])
def test_the_explanation_lists_the_first_ten_of_the_field_and_how_many_more(count, more):
    """A request carries up to 100 phenotypes and the field every match; the
    section lists the first ten in the field's order, then says how many it
    left out, rather than cutting the list without a word. Shown with the
    explanation generator the pipeline calls, on a disease annotated with every
    term (the demo graph annotates no disease with more than one)."""
    from src.core.types import DiseaseTaskCandidate
    from src.reasoning import ExplanationGenerator

    requested = _TWELVE[:count]
    kg = _kg_annotating(requested)
    candidate = DiseaseTaskCandidate(rank=1, disease_id=D_MANY, disease_name="many",
                                     score=-0.5)
    explanation = ExplanationGenerator().generate_explanation(
        candidate=candidate, kg=kg, paths=[],
        phenotypes=PatientPhenotypes(patient_id="f6", phenotypes=list(requested)))

    assert find_matching_phenotypes(D_MANY, requested, kg) == requested
    assert _matching_section(explanation) == (requested[:10], more)


# ------------------------------------------------------------------ the API
@pytest.fixture
def client(monkeypatch, pipeline):
    """The real app, serving a disease child trained for real."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.api import main as api_main

    monkeypatch.setattr(api_main.app_state, "pipeline", pipeline, raising=False)
    return TestClient(api_main.app)


def _post(client, **payload):
    response = client.post("/api/v1/diagnose", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize("include_explanations", [False, True])
def test_the_api_carries_the_matches(client, include_explanations):
    body = _post(
        client,
        phenotypes=[SEIZURE, UNKNOWN, DELAY, SEIZURE],
        include_explanations=include_explanations,
    )

    assert {c["disease_id"]: c["matching_phenotypes"] for c in body["candidates"]} == (
        _EXPECTED
    )


@pytest.mark.parametrize("explanations, paths", [(True, True), (True, False),
                                                  (False, True), (False, False)])
def test_each_switch_keeps_its_own_fields_and_the_matches_stay(client, explanations, paths):
    """R07 and C6 (BACKLOG 118): `include_explanations` and `include_paths`
    each hide only their own fields. The matches and the supporting genes are
    read from the one evidence assembly whatever the switches; the paths a row
    carries are the first of its evidence package's, in the same order."""
    body = _post(client, phenotypes=[SEIZURE, DELAY], include_explanations=explanations,
                 include_paths=paths)
    every = _post(client, phenotypes=[SEIZURE, DELAY])
    genes = {c["disease_id"]: c["supporting_genes"] for c in every["candidates"]}
    for c in body["candidates"]:
        assert c["matching_phenotypes"] == _EXPECTED[c["disease_id"]]
        assert c["supporting_genes"] == genes[c["disease_id"]]
        for field in ("explanation", "evidence_package", "evidence_label"):
            assert (c[field] is not None) is explanations, field
        if not paths:
            assert c["reasoning_paths"] is None
        elif explanations and c["reasoning_paths"]:
            assert c["reasoning_paths"] == c["evidence_package"]["direct_paths"]


def test_the_field_states_its_definition():
    pytest.importorskip("fastapi")
    from src.api.routes.diagnose import DiseaseTaskCandidate

    description = DiseaseTaskCandidate.model_fields["matching_phenotypes"].description
    assert "directly" in description and "exact term" in description
    assert "not ontology ancestors or descendants, not gene-mediated" in description
    assert "An empty list does not mean no clinical overlap." in description
    assert "demo" not in description


# ------------------------------------------------------------------ the CSV
def test_the_csv_column_carries_the_matches(client):
    pytest.importorskip("gradio")
    from src.webui.components import diagnosis_panel as dp

    body = _post(client, phenotypes=[SEIZURE, DELAY], include_explanations=False)
    rows = list(csv.DictReader(io.StringIO(dp._build_results_csv(body))))

    assert {row["disease_id"]: row["matching_phenotypes"] for row in rows} == {
        disease.split(":", 1)[1]: "; ".join(matches) for disease, matches in _EXPECTED.items()
    }


# ------------------------------------------------------------------ the score's words
def test_the_written_explanation_names_a_ranking_score_not_a_confidence_band(client, pipeline):
    """The M5 UI recheck at `f9202b6` (2026-10-25): the table and the details
    header said "Score" while the Explanation segment and the report's Full
    explanation, the pipeline's own text, still read "Confidence: HIGH (score:
    0.806)". The real generator's text, as the API serves it and the WebUI shows
    and exports it, and the pipeline's summary, name the score for what it is."""
    pytest.importorskip("gradio")
    from src.reasoning import SCORE_MEANING
    from src.webui.components import diagnosis_panel as dp

    body = _post(client, phenotypes=[SEIZURE, DELAY], include_explanations=True)
    assert body["candidates"]
    for candidate in body["candidates"]:
        explanation = candidate["explanation"]
        assert f"Score: {candidate['score']:.3f} ({SCORE_MEANING})" in explanation
        assert f"Ranking: {dp.kind_label(body)}" in explanation
        shown = dp.select_candidate(body, "explanation", str(candidate["rank"]))
        assert shown["details_md"]["value"] == explanation
    report = dp._build_results_report_md(body)
    assert "Full explanation" in report and SCORE_MEANING in report
    summary = _run(pipeline, [SEIZURE, DELAY], True).summary_explanation
    assert "(Score: " in summary and SCORE_MEANING in summary
    for text in (report, summary):
        assert "Confidence" not in text and not re.search(r"\b(HIGH|MEDIUM|LOW)\b", text)


# ------------------------------------------------------------------ the recorded values
def _set_weight(monkeypatch, pipeline, term, disease, weight):
    """The served graph's `phenotype_of_disease` edge from `term` to `disease`
    set to `weight` for one test (the edge object the graph holds)."""
    edge, = pipeline.kg.get_edges(source_id=NodeID(source=DataSource.HPO, local_id=term),
                                  target_id=NodeID(source=DataSource.MONDO,
                                                   local_id=disease.split(":", 1)[1]),
                                  edge_type=EdgeType.PHENOTYPE_OF_DISEASE)
    monkeypatch.setattr(edge, "weight", weight)


def _rows(body):
    return [(c["rank"], c["disease_id"], c["score"], c["matching_phenotypes"])
            for c in body["candidates"]]


def test_the_api_names_a_direct_annotation_recorded_at_zero_or_as_excluded(
        client, pipeline, monkeypatch):
    """BACKLOG 118, K00 items 2 and 12 (Codex's R9 review): on the trained
    demo child, Seizure → Dravet recorded at 0/7 (0.0) and delay → Rett at
    Excluded (0.005) read "Direct annotation 1/2", as delay → CDKL5 at 0.7
    does. The API's evidence names what was recorded (`evidence_label`, the
    package's `qualified_matches`, the exact path's `recorded`; with
    explanations off, `evidence_label` alone), the matches and every row's
    rank and unrounded score stay as they were, explanations on and off (R06
    on the trained child)."""
    before = _post(client, phenotypes=[SEIZURE, DELAY])
    _set_weight(monkeypatch, pipeline, SEIZURE, DRAVET, 0.0)
    _set_weight(monkeypatch, pipeline, DELAY, RETT, 0.005)
    body = _post(client, phenotypes=[SEIZURE, DELAY])
    off = _post(client, phenotypes=[SEIZURE, DELAY], include_explanations=False)
    assert _rows(body) == _rows(off) == _rows(before)
    rows = {c["disease_id"]: c for c in body["candidates"]}
    assert rows[DRAVET]["evidence_label"] == "Direct annotation 1/2 · 1 not observed"
    assert rows[RETT]["evidence_label"] == "Direct annotation 1/2 · 1 Excluded or 0.5%"
    assert rows[CDKL5]["evidence_label"] == "Direct annotation 1/2"
    assert rows[DRAVET]["evidence_package"]["qualified_matches"] == [
        {"phenotype": SEIZURE, "weight": 0.0, "recorded": "not_observed"}]
    assert rows[CDKL5]["evidence_package"]["qualified_matches"] == []
    exact = [p for p in rows[RETT]["evidence_package"]["paths"] if p["kind"] == "exact"]
    assert [p.get("recorded") for p in exact] == ["excluded_or_rare"]
    # F1 (fix round 1): with explanations off the label was None for every
    # row, so Dravet's and Rett's matches read as plainly as CDKL5's.
    labels = {c["disease_id"]: c["evidence_label"] for c in off["candidates"]}
    assert (labels.pop(DRAVET), labels.pop(RETT)) == (
        "Not requested · 1 not observed", "Not requested · 1 Excluded or 0.5%")
    assert set(labels.values()) == {None}
    assert all(c["evidence_package"] is None for c in off["candidates"])


def test_the_api_says_what_each_recorded_kind_cannot_tell():
    """N3 (fix round 2): with explanations off, `evidence_label` is all a row
    carries of a match recorded at 0 or 0.005 ("Not requested · 1 not
    observed"), and the field's description named the words but not their
    limit. It now says what each records and what the graph cannot tell, in
    the words the page uses; the response's shape is unchanged."""
    from src.api.routes.diagnose import DiseaseTaskCandidate
    from src.core import evidence_words as ev

    described = " ".join(DiseaseTaskCandidate.model_json_schema()["properties"]
                         ["evidence_label"]["description"].split())
    for kind in ev.RECORDED_KINDS:
        assert f"'{ev.RECORDED_WORDS[kind]}' is {ev.recorded_said(kind)}" in described


# ------------------------------------------------------------------ R08
def _dravet_unread(monkeypatch, pipeline):
    """The served graph's read of Dravet's incoming `phenotype_of_disease`
    edges failing (Codex's fault, on the trained child)."""
    import errno

    kg = pipeline.kg
    real = kg.get_neighbors
    dravet = NodeID(source=DataSource.MONDO, local_id=DRAVET.split(":", 1)[1])

    def failing(node_id, edge_types=None, direction="both"):
        if (direction == "in" and edge_types == [EdgeType.PHENOTYPE_OF_DISEASE]
                and node_id == dravet):
            raise OSError(errno.EIO, "/srv/secret/kg.json: R8_EXACT_MARKER")
        return real(node_id, edge_types, direction)

    monkeypatch.setattr(kg, "get_neighbors", failing)


def test_the_api_answers_a_failed_direct_read_with_that_row_not_checked(
        client, pipeline, monkeypatch, caplog):
    """R08 (Codex's R8 review, CHECKS 2) through the API on the trained demo
    child: Dravet's direct annotations cannot be read. With explanations on,
    every row comes back in its rank with its unrounded score; Dravet's says
    it was not checked (no matches, `exact_matches` null), the others keep
    their matches. With explanations off, the result is refused with the
    pipeline's reason (`EVIDENCE_UNREAD`), never an empty list read as 0/N.
    No answer carries the exception's text; the log has it once a request."""
    before = _post(client, phenotypes=[SEIZURE, DELAY])
    _dravet_unread(monkeypatch, pipeline)
    body = _post(client, phenotypes=[SEIZURE, DELAY])
    assert [(c["rank"], c["disease_id"], c["score"]) for c in body["candidates"]] == [
        (c["rank"], c["disease_id"], c["score"]) for c in before["candidates"]]
    rows = {c["disease_id"]: c for c in body["candidates"]}
    unread = rows.pop(DRAVET)
    assert unread["evidence_label"] == "Could not be fully checked, direct not read"
    assert unread["matching_phenotypes"] == []
    assert unread["evidence_package"]["exact_matches"] is None
    assert unread["evidence_package"]["coverage"]["failed"] == "exact_unread"
    assert {d: c["matching_phenotypes"] for d, c in rows.items()} == {
        d: m for d, m in _EXPECTED.items() if d != DRAVET}
    refused = client.post("/api/v1/diagnose", json={"phenotypes": [SEIZURE, DELAY],
                                                    "include_explanations": False})
    assert refused.status_code == 500
    assert refused.json()["error"].startswith("EVIDENCE_UNREAD: ")
    for text in (str(body), refused.text):
        assert "R8_EXACT_MARKER" not in text and "/srv/secret" not in text
    logged = [r for r in caplog.records
              if r.exc_info and "R8_EXACT_MARKER" in str(r.exc_info[1])]
    assert len(logged) == 2  # once for each of the two requests, where it was caught
