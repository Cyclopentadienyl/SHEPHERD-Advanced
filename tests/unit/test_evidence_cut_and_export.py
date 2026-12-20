"""
BACKLOG 118 follow-ups (2026-12-20): the evidence of the returned rows on one
fixed query with its target cut at K + 1, and the Diagnosis CSV kept as it was.

Codex's System Blindspots supplement of 2026-12-20 (``01_findings_zh.md`` §5;
``02_review_zh.md``, its first table's fifth row and the second row of "如何放進原
排程"), on synthetic data only.

**One fixed query** (`_SOURCE_ROWS`, `_run`). The query uses P1 to P4; top_k =
K = 1. The model's order is fixed (`test_reasoning.stub_ranked_pipeline`): D1,
then D2, then D3. D1 is the one row returned. D2, the target, ranks K + 1 and is
cut, though the graph annotates all four phenotypes to it. D1's annotations come
from synthetic source rows read by the real parser
(`HPOAnnotationParser.parse_phenotype_hpoa`) and written by the real builder
(`KnowledgeGraphBuilder.add_phenotype_disease_annotations`):

- P1 at 5/7: the normal positive control;
- P2 at 0/7: the zero-observation control (weight 0.0);
- P3 with a NOT row beside a 5/7 row of the same pair: the source-conflict control;
- P4: not annotated to D1.

Three questions, asked apart, a test each:

- (a) is the target listed, and what tells a reader of each surface, the CSV
  included, that the list was cut at K rather than the target having no evidence;
- (b) on what source a match is called positive: the recorded weight. The old
  graph keeps no raw qualifier, so a NOT row beside a positive row of one pair
  reads exactly as a positive at this layer. That is pinned as today's limit; K03
  (a raw evidence file with NOT records and conflicts) is what would change it;
- (c) whether an unknown is ever shown as zero (not read, a failed read, not
  requested): never 0/N or none.

**The CSV kept** (`_PIN_ON`, `_PIN_OFF`). Its header bytes and each column's
meaning are pinned against 945d0d0a for a fixed set of rows. Rows of the
earlier rule and of the current rule read as they did there. R08's states and
the old-graph hint use the columns that were already there. Then the export's
counterexamples, each a strict xfail (`_PENDING`): from the exported file
alone, a reader cannot tell (i) which evidence rule produced it, (ii) that
`num_direct_paths` counts listed paths and not direct matches, or (iii) the
ranking range and the cut. And (iv), Codex's compatibility probe of the status
function: a package that names an unknown rule but reuses the earlier rule's
words gets that rule's ● OK.
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import asdict

import pytest

# diagnosis_panel imports gradio at module load.
pytest.importorskip("gradio")

from src.api.routes.diagnose import (  # noqa: E402
    DiagnoseResponse,
    DiseaseTaskResponse,
    _candidate_body,
    _summary,
)
from src.core import evidence_words as ev  # noqa: E402
from src.core.types import (  # noqa: E402
    Node,
    NodeType,
    PatientPhenotypes,
    PhenotypeInputAccount,
    ResultRefused,
)
from src.webui.components import diagnosis_panel as dp  # noqa: E402
from tests.unit import test_diagnosis_panel as tp  # noqa: E402
from tests.unit import test_reasoning as t  # noqa: E402

#: The reason of every export counterexample below.
_PENDING = ("a versioned export or machine-readable attachment: proposed, pending the owner's "
            "confirmation (Codex, System Blindspots, 2026-12-20)")

# ------------------------------------------------------------------ the fixed query
#: top_k: one row is returned.
_K = 1
_PHENOTYPES = ("P1", "P2", "P3", "P4")
_USED = [t._token_id(p).local_id for p in _PHENOTYPES]
_P1, _P2, _P3, _P4 = _USED
#: The row returned, the target cut at K + 1, and one more scored below it.
_D1, _TARGET, _D3 = (str(t._token_id(d)) for d in ("D1", "D2", "D3"))
_TARGET_ID = t._token_id("D2").local_id
_ORDER = ("D1", "D2", "D3")

_HPOA_HEADER = ("database_id\tdisease_name\tqualifier\thpo_id\treference\tevidence\tonset\t"
                "frequency\tsex\tmodifier\taspect\tbiocuration")
#: (disease, qualifier, phenotype, reference, frequency): the synthetic source rows.
_SOURCE_ROWS = [
    ("D1", "", "P1", "PMID:1", "5/7"),      # the normal positive control
    ("D1", "", "P2", "PMID:2", "0/7"),      # the zero-observation control (weight 0.0)
    ("D1", "NOT", "P3", "PMID:3", ""),      # the source-conflict control: a NOT row ...
    ("D1", "", "P3", "PMID:4", "5/7"),      # ... beside a positive row of the same pair
    ("D2", "", "P1", "PMID:5", "HP:0040281"),
    ("D2", "", "P2", "PMID:6", "HP:0040281"),
    ("D2", "", "P3", "PMID:7", "HP:0040281"),
    ("D2", "", "P4", "PMID:8", "HP:0040281"),
]


def _graph(tmp_path, rows=_SOURCE_ROWS):
    """The graph the real parser and builder make of `rows`, and the parser's
    annotations: one `phenotype_of_disease` edge per pair, its weight the
    row's frequency."""
    from src.data_sources.hpo_annotations import HPOAnnotationParser
    from src.kg.builder import KnowledgeGraphBuilder

    tmp_path.mkdir(parents=True, exist_ok=True)
    source = tmp_path / "phenotype.hpoa"
    lines = ["#description: synthetic, BACKLOG 118 follow-ups", _HPOA_HEADER] + [
        "\t".join([t._token_id(d).local_id, d, q, t._token_id(p).local_id, ref, "PCS", "", freq,
                   "", "", "P", "HPO:synthetic[2026-12-20]"])
        for d, q, p, ref, freq in rows]
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    annotations = HPOAnnotationParser().parse_phenotype_hpoa(source)
    builder = KnowledgeGraphBuilder()
    for token in (*_PHENOTYPES, *_ORDER):
        node_id = t._token_id(token)
        kind = NodeType.PHENOTYPE if token[0] == "P" else NodeType.DISEASE
        key = "hpo_id" if token[0] == "P" else "mondo_id"
        builder.graph.add_node(Node(id=node_id, node_type=kind, name=token,
                                    data_sources={node_id.source},
                                    attributes={key: node_id.local_id, "name": token}))
    builder.add_phenotype_disease_annotations(annotations)
    return builder.build(), annotations


def _run(kg, *, top_k=_K, order=_ORDER, explanations=True):
    """The pipeline's own run over `kg`, the model's order fixed to `order`."""
    return t.stub_ranked_pipeline(kg, [t._token_id(d) for d in order]).run(
        PatientPhenotypes(patient_id="k_plus_1", phenotypes=list(_USED)), top_k=top_k,
        include_explanations=explanations)


def _result(kg, *, explanations=True, **run):
    """The response the API builds of the run (`_candidate_body`, `_summary`,
    validated by its own model), and the page's copy of it."""
    account = PhenotypeInputAccount(received=len(_USED), unknown=(), repeats_removed=0,
                                    used=tuple(_USED))
    found = _run(kg, explanations=explanations, **run)
    body = {k: v for k, v in tp._sample_result().items() if not k.startswith("_")}
    body.update(phenotype_input=asdict(account), warnings=[],
                candidates=[_candidate_body(c, explanations, True) for c in found.candidates])
    body["summary"] = _summary(len(body["candidates"]), len(_USED), account, body["result_kind"])
    DiagnoseResponse.model_validate(body)
    return {**body, "_query_phenotypes": list(_USED), "_explanations": explanations}


def _table(result):
    """The page's table, each row's visible cells."""
    html = dp.results_body_html(result, 1)
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html.split("<tbody", 1)[1], flags=re.S)
    return [[tp._visible(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)]
            for row in rows]


def _views(result):
    """The selected row's views, each as the page holds it (closed folds included)."""
    candidate = result["candidates"][0]
    explanations = result["_explanations"]
    return {"evidence": dp.evidence_html(candidate, explanations),
            "explanation": dp.explanation_html(candidate, result, explanations),
            "phenotypes": dp.phenotypes_html(candidate, result),
            "paths": dp.paths_html(candidate, result),
            "segments": repr(dp.segment_choices(candidate))}


def _surfaces(result):
    """Every surface of a result, as text: the API body, the page's results and
    views, the CSV and the report."""
    api = {k: v for k, v in result.items() if not k.startswith("_")}
    return {"api": json.dumps(api, sort_keys=True), "header": dp.results_header_html(result),
            "results": dp.results_body_html(result, 1), **_views(result),
            "csv": dp._build_results_csv(result), "report": dp._build_results_report_md(result)}


def _csv_rows(result):
    return list(csv.DictReader(io.StringIO(dp._build_results_csv(result))))


# --------------------------------------------------------------- (a) the target at K + 1
def test_a_the_target_cut_at_k_plus_1_is_no_row_and_only_the_kind_line_says_why(tmp_path):
    """(a) The target has evidence: with one more row it reads "Direct
    annotation 4/4". At top_k = K it is no row of any surface, explanations
    on or off. Its id appears only as a step of D1's extended relation
    (P4 → D2 ← P1 → D1), with no rank and nothing that says it was cut.

    What tells a reader that the list was cut at K, not that the target had
    no evidence, surface by surface, today:

    - **Page and report:** the kind line, "every disease of the model's graph
      ranked by its Score (uncalibrated); paths only explain the rows shown",
      and the row count ("1 candidate", "Candidates: 1"). Neither says K nor
      how many diseases were scored.
    - **API:** `result_kind` (its schema says every disease of the graph view
      is ranked) and the summary "Found 1 candidate diagnoses for 4
      phenotypes". No field holds top_k or a count scored.
    - **CSV:** `result_kind` and the ranks 1..K only. No column says K, a cut
      or a count scored: counterexample (iii), a strict xfail below."""
    kg, _ = _graph(tmp_path)
    wider = _run(kg, top_k=_K + 1)
    assert [(c.rank, str(c.disease_id), c.evidence_label) for c in wider.candidates] == [
        (1, _D1, "Direct annotation 3/4 · 1 not observed"), (2, _TARGET, "Direct annotation 4/4")]
    assert wider.candidates[1].matching_phenotypes == _USED
    kind_line = ("Disease task model: every disease of the model's graph ranked by its Score "
                 "(uncalibrated); paths only explain the rows shown")
    for explanations in (True, False):
        result = _result(kg, explanations=explanations)
        surfaces = _surfaces(result)
        # No row for the target on any surface.
        assert [c["disease_id"] for c in result["candidates"]] == [_D1]
        assert [row[:2] for row in _table(result)] == [["1", "D1"]]
        assert [(r["rank"], r["disease_id"]) for r in _csv_rows(result)] == [
            ("1", t._token_id("D1").local_id)]
        assert _TARGET_ID not in surfaces["csv"]
        table = surfaces["report"].split("## Ranked candidates")[1].split("## Per-candidate")[0]
        assert re.findall(r"^\| (\d+) \| \*\*(\w+)\*\*", table, flags=re.M) == [("1", "D1")]
        assert "### #2" not in surfaces["report"]
        # What says the list was cut, today.
        assert dp.kind_label(result) == kind_line
        assert kind_line in tp._visible(surfaces["results"])
        assert f"*{kind_line}.*" in surfaces["report"]
        assert tp._visible(surfaces["header"]).startswith("Diagnosis results 1 candidate")
        assert "- **Candidates**: 1\n" in surfaces["report"]
        assert result["summary"] == "Found 1 candidate diagnoses for 4 phenotypes"
        header = surfaces["csv"].split("\r\n")[0].split(",")
        assert not [c for c in header if re.search(r"top_k|scored|cut|candidates|range", c)]
        assert {r["result_kind"] for r in _csv_rows(result)} == {"disease_task/v1"}
    # The API's own fields: none holds top_k or how many were scored.
    assert sorted(DiseaseTaskResponse.model_fields) == [
        "candidates", "inference_time_ms", "patient_id", "phenotype_input", "result_kind",
        "result_schema_version", "served_identity", "session_id", "summary", "tie_policy",
        "timestamp", "warnings"]
    # Where the target's id is seen: a step of D1's extended relation, never a row.
    on = _surfaces(_result(kg))
    assert ("4. Extended relation: HP:0000004 —phenotype of→ MONDO:0000002 ←phenotype of— "
            "HP:0000001 —phenotype of→ MONDO:0000001") in on["report"]
    assert on["report"].count(_TARGET_ID) == 1
    assert "P4 --[phenotype of disease]--> D2 <--[phenotype of disease]-- P1" in on["report"]
    assert _TARGET_ID in on["paths"] and _TARGET_ID not in tp._visible(on["paths"])


# ------------------------------------------------- (b) on what source a match is positive
def test_b_a_match_is_positive_on_its_recorded_weight_and_not_beside_positive_reads_as_one(
        tmp_path):
    """(b) A match is said with a qualifier on one source only: the weight
    its edge records. P2's 0/7 is recorded as 0.0 and named "not observed"
    wherever the row is said (`qualified_matches` carries the weight). P1
    and P3 carry none: they are called positive.

    **Today's limit, pinned.** The graph keeps no raw qualifier. The parser
    skips a NOT row and keeps the pair's positive row
    (`hpo_annotations.py`, "Skip negated annotations"), and the builder writes
    one edge whose weight is that row's frequency and nothing else of it. So
    P3, recorded NOT by one source and 5/7 by another, reads exactly as a
    positive at this layer. Every surface, explanations on and off, is byte
    for byte the one of a source that never recorded the NOT. No surface says
    a conflict, and none is inferred. K03 (a raw evidence file with NOT records
    and conflicts) is what would change this; its API is not this test's."""
    kg, annotations = _graph(tmp_path)
    recorded = {a["phenotype_id"]: a["frequency"] for a in annotations
                if a["disease_id"] == t._token_id("D1").local_id}
    assert recorded == {_P1: 5 / 7, _P2: 0.0, _P3: 5 / 7}
    edges = {e.source_id.local_id: e for e in kg.get_edges(target_id=t._token_id("D1"))}
    assert sorted(edges) == [_P1, _P2, _P3]
    kept = [(e.edge_type, e.weight, e.confidence, e.evidence_sources, e.publication_count,
             e.data_source, e.attributes) for e in (edges[_P1], edges[_P3])]
    assert kept[0] == kept[1]
    assert edges[_P2].weight == ev.NOT_OBSERVED_WEIGHT

    on = _result(kg)
    package = on["candidates"][0]["evidence_package"]
    assert package["qualified_matches"] == [
        {"phenotype": _P2, "weight": 0.0, "recorded": ev.NOT_OBSERVED}]
    assert [(p["nodes"][0], p.get("recorded")) for p in package["paths"]
            if p["kind"] == ev.EXACT_PATH] == [
        (f"hpo:{_P1}", None), (f"hpo:{_P2}", ev.NOT_OBSERVED), (f"hpo:{_P3}", None)]
    surfaces = _surfaces(on)
    assert tp._visible(surfaces["phenotypes"]).startswith(
        f"Annotated to this disease (3) {_P1} {_P2} · not observed {_P3} Not observed: ")
    assert (f"**Phenotypes annotated to this disease** (3 of 4 used): {_P1}, {_P2} · not "
            f"observed, {_P3}\n") in surfaces["report"]
    assert f"- P1 ({_P1})\n- P2 ({_P2}) · not observed\n- P3 ({_P3})\n" in surfaces["report"]
    assert [r["evidence_label"] for r in _csv_rows(on)] == [
        "Direct annotation 3/4 · 1 not observed"]

    # The NOT beside a positive reads as a positive, on every surface.
    plain, _ = _graph(tmp_path / "plain", rows=[r for r in _SOURCE_ROWS if r[1] != "NOT"])
    for explanations in (True, False):
        conflict = _surfaces(_result(kg, explanations=explanations))
        assert conflict == _surfaces(_result(plain, explanations=explanations))
        for name, text in conflict.items():
            assert "conflict" not in text.lower(), name
            assert not re.search(r"\bNOT\b|negat", text), name


# ------------------------------------------------- (c) an unknown is never shown as zero
#: A count of none, as a surface would say it of the fixed query's four
#: phenotypes (the views' spaces folded by `_visible`).
_ZERO_READINGS = re.compile(r"\b0\s*(?:/| of )\s*4\b|\bnone\b|Paths 0|Matching phenotypes 0|"
                            r"Not annotated \(4\)", re.I)


def _row_said(surfaces):
    """What a result's surfaces say of its rows: the CSV without the served
    columns (whose eta reads "none"), the report from its ranked candidates
    on (its identity table says "none" of a value that does not apply)."""
    said = dict(surfaces)
    said["csv"] = "\n".join(",".join(v for k, v in row.items() if k not in _SERVED)
                            for row in csv.DictReader(io.StringIO(surfaces["csv"])))
    said["report"] = surfaces["report"].split("## Ranked candidates")[1]
    return {name: tp._visible(text) for name, text in said.items()}


def test_c_an_unknown_is_never_shown_as_zero(tmp_path, monkeypatch):
    """(c) Three unknowns on the fixed query, none shown as 0/N or none:

    - **Not read:** the target cut at K + 1. Its evidence is never read, and no
      surface gives it a row or a count (test a).
    - **Not requested** (explanations off): the matches are still read (k/N
      3 / 4, a real count). The evidence package is not asked for, so its
      counts are absent and never 0: API `evidence_package` null; CSV
      `evidence_mode`, `min_path_length` and `num_direct_paths` empty; the
      Evidence view says it was not asked for. The report's "Full explanation"
      reads "*No explanation available.*" under "Explanations were off for this
      run", today's words.
    - **A failed read** (R08): D1's direct annotations cannot be read. With
      explanations on, D1 reads "not checked" and "Could not be fully
      checked, direct not read". `exact_matches` and `paths_found` are null,
      there are no segment counts, and the CSV has empty `matching_phenotypes`
      and `num_direct_paths`. Its `evidence_mode` is "insufficient", the
      pinned column's "no path listed", said beside "direct not read". With
      explanations off the result is refused (EVIDENCE_UNREAD), and no row is
      shown."""
    kg, _ = _graph(tmp_path)
    for explanations in (True, False):
        for name, text in _row_said(_surfaces(_result(kg, explanations=explanations))).items():
            assert not _ZERO_READINGS.search(text), (explanations, name, text)

    off = _result(kg, explanations=False)
    candidate = off["candidates"][0]
    assert candidate["evidence_package"] is None
    assert candidate["evidence_label"] == "Not requested · 1 not observed"
    assert candidate["matching_phenotypes"] == [_P1, _P2, _P3]
    assert _table(off) == [["1", "D1", "-0.100", "3 / 4", "▲ Not requested · 1 not observed"]]
    (row,) = _csv_rows(off)
    assert (row["evidence_mode"], row["min_path_length"], row["num_direct_paths"]) == ("", "", "")
    views = _views(off)
    assert tp._visible(views["evidence"]).startswith(
        "▲ Not requested · 1 not observed Explanations were off for this run (Options), so no "
        "evidence package was asked for.")
    assert tp._visible(views["explanation"]) == "Explanations were off for this run (Options)."
    report = dp._build_results_report_md(off)
    assert ("### ▲ Not requested · 1 not observed\n\n*Explanations were off for this run, so no "
            "evidence package was asked for (`include_explanations=true` asks for it).*\n\n"
            "**Full explanation**\n\n*No explanation available.*") in report

    t._exact_read_fails(monkeypatch, kg, "D1")
    unread = _result(kg)
    candidate = unread["candidates"][0]
    package = candidate["evidence_package"]
    assert candidate["evidence_label"] == "Could not be fully checked, direct not read"
    assert (package["exact_matches"], package["paths_found"], candidate["matching_phenotypes"]) \
        == (None, None, [])
    assert _table(unread) == [["1", "D1", "-0.100", "not checked", "▲ Could not be fully checked"]]
    assert dp.segment_choices(candidate)[2:] == [("Matching phenotypes", "phenotypes"),
                                                 ("Paths", "paths")]
    (row,) = _csv_rows(unread)
    assert (row["matching_phenotypes"], row["num_direct_paths"], row["min_path_length"],
            row["evidence_mode"]) == ("", "", "", "insufficient")
    assert row["evidence_label"] == "Could not be fully checked, direct not read"
    report = dp._build_results_report_md(unread)
    assert "| 1 | **D1** | -0.100 | not checked | ▲ Could not be fully checked |" in report
    for name, text in _row_said(_surfaces(unread)).items():
        assert not _ZERO_READINGS.search(text), (name, text)
    with pytest.raises(ResultRefused) as refused:
        _run(kg, explanations=False)
    assert refused.value.code == "EVIDENCE_UNREAD"


def test_the_fixed_query_ranks_and_scores_alike_with_explanations_on_and_off(tmp_path):
    """The evidence changes no rank or score: the rows returned, their order
    and unrounded scores are the model's, explanations on or off, at K and at
    K + 1."""
    kg, _ = _graph(tmp_path)
    for top_k in (_K, _K + 1, 3):
        runs = [_run(kg, top_k=top_k, explanations=e).candidates for e in (True, False)]
        said = [[(c.rank, str(c.disease_id), repr(c.score)) for c in run] for run in runs]
        assert said[0] == said[1] == [(i, str(t._token_id(d)), repr(-0.1 * i))
                                      for i, d in enumerate(_ORDER[:top_k], start=1)]


# ------------------------------------------------------------------ the CSV kept
_SERVED = dict(zip(dp._SERVED_CSV_COLUMNS, (
    "disease_task", "verified",
    "sha256:03c2fd30bec547f159db24c456737c4ae5071aaa782456dc261ee67f936198dd", "verified",
    "sha256:d212180a6c91941f5cc8910065d1d327fb1ef13811ab4d2244ceaf2f3b390924",
    "sha256:9931fd20797aec4b03c925d71008b7e2ecb9d3f9681d2893bb125158e68ea409", "absent",
    "verified", "synthetic",
    "sha256:ae4d5acf16845fdc4f14ada5a6f0dec6d170a1c99b2afd052097b07d1a497ef8", "cuda:0", "auto",
    "none", "4", "0.9", "10", "true", "1"), strict=True))
#: The header's bytes at 945d0d0a (and in `tests/fixtures/diagnosis_csv_pin.json`).
_HEADER = (b"result_kind,rank,disease_id,disease_name,score,evidence_label,evidence_mode,"
           b"evidence_summary,min_path_length,num_direct_paths,supporting_genes,"
           b"matching_phenotypes,phenotypes_used,phenotypes_not_used,served_scoring_mode,"
           b"served_checkpoint_state,served_checkpoint_sha256,served_kg_state,served_kg_sha256,"
           b"served_split_manifest_sha256,served_sp_state,served_dataset_record_state,"
           b"served_dataset_origin,served_dataset_record_sha256,served_device,"
           b"served_device_requested,served_eta,served_max_path_length,"
           b"served_path_length_penalty,served_max_paths_per_candidate,"
           b"served_direct_path_optimization,served_phenotype_normalisation_version\r\n")


def _package(status, label, mode, summary, shortest, paths, *, failed=None, found=None,
             exact=None, **more):
    """An evidence package of the current rule, as the API sends it."""
    return {"evidence_rule": ev.EVIDENCE_RULE, "status": status, "mode": mode,
            "evidence_label": label, "summary": summary, "exact_matches": exact,
            "inputs_used": 4, "min_path_length": shortest, "direct_paths": paths,
            "paths_found": len(paths) if found is None else found,
            "coverage": {"complete_depth": {None: 2, "two_step_unread": 1}.get(failed, 0),
                         "search_depth": 4, "limits": [], "failed": failed}, **more}


def _p(n):
    return f"hpo:HP:000000{n}"


def _d(n):
    return f"mondo:MONDO:000000{n}"


_G1 = "disgenet:GENE0000001"
_ALL = "HP:0000001; HP:0000002; HP:0000003; HP:0000004"
#: The fixed rows with explanations on: (name, label, package, matches, genes).
_PIN_ON = [
    ("direct", "Direct annotation 2/4", _package(
        "direct", "Direct annotation 2/4", "direct_path",
        "2 of the 4 phenotypes used are annotated directly to this disease.\nChecked "
        "completely: direct annotations and two-step relations via a gene or the hierarchy.",
        1, [[_p(1), _d(1)], [_p(2), _d(1)]], exact=2), ["HP:0000001", "HP:0000002"], []),
    ("via_gene", "Via gene, direct 0/4", _package(
        "indirect", "Via gene, direct 0/4", "direct_path",
        "None of the 4 phenotypes used is annotated directly to this disease. Found 1 relation "
        "via a gene.", 2, [[_p(1), _G1, _d(2)]], exact=0, support=["gene"]), [],
        ["GENE0000001"]),
    ("not_observed", "Direct annotation 3/4 · 1 not observed", _package(
        "direct", "Direct annotation 3/4 · 1 not observed", "direct_path",
        "3 of the 4 phenotypes used are annotated directly to this disease. 1 of them has "
        "frequency 0 recorded (0 of n, or 0%), and this graph keeps no count, so a small "
        "series is not told apart.", 1, [[_p(1), _d(3)], [_p(2), _d(3)], [_p(3), _d(3)]],
        exact=3, qualified_matches=[{"phenotype": "HP:0000002", "weight": 0.0,
                                     "recorded": "not_observed"}]),
     ["HP:0000001", "HP:0000002", "HP:0000003"], []),
    ("two_step_unread", "Could not be fully checked, direct 1/4", _package(
        "incomplete", "Could not be fully checked, direct 1/4", "direct_path",
        "1 of the 4 phenotypes used is annotated directly to this disease. Checked: direct "
        "annotations only; the two-step relations could not be read.", 1, [[_p(1), _d(4)]],
        failed="two_step_unread", exact=1), ["HP:0000001"], []),
    ("exact_unread", "Could not be fully checked, direct not read", _package(
        "incomplete", "Could not be fully checked, direct not read", "insufficient",
        "The graph's direct annotations of this disease could not be read, so this row was not "
        "checked: no phenotype is said to match or not, and no path is listed.", None, [],
        failed="exact_unread", found=None), [], []),
    ("limited", "Search limited, nothing found yet", _package(
        "limited", "Search limited, nothing found yet", "insufficient",
        "Nothing was found, and the longer search was cut short.", None, [], exact=0), [], []),
    ("none_in_scope", "Nothing found within the checked scope", _package(
        "none_in_scope", "Nothing found within the checked scope", "insufficient",
        "No relation to this disease was found within the checked scope.", None, [], exact=0),
     [], []),
    ("earlier_rule", "Strong path support", {
        "mode": "direct_path", "evidence_label": "Strong path support",
        "summary": "Direct 2-hop path", "min_path_length": 2,
        "direct_paths": [[_p(1), _G1, _d(8)]]}, [], ["GENE0000001"]),
]
#: The fixed rows with explanations off: no package.
_PIN_OFF = [("off_plain", None, None, ["HP:0000001"], []),
            ("off_not_observed", "Not requested · 1 not observed", None,
             ["HP:0000001", "HP:0000002"], [])]

#: Each row's candidate columns as 945d0d0a writes them, the served ones after.
_AT_945D0D0A = {
    "direct": "disease_task/v1,1,MONDO:0000001,direct,-0.1000,Direct annotation 2/4,direct_path,"
              "2 of the 4 phenotypes used are annotated directly to this disease. Checked "
              "completely: direct annotations and two-step relations via a gene or the "
              f"hierarchy.,1,2,,HP:0000001; HP:0000002,{_ALL},",
    "via_gene": "disease_task/v1,2,MONDO:0000002,via_gene,-0.2000,\"Via gene, direct 0/4\","
                "direct_path,None of the 4 phenotypes used is annotated directly to this "
                f"disease. Found 1 relation via a gene.,2,1,GENE0000001,,{_ALL},",
    "not_observed": "disease_task/v1,3,MONDO:0000003,not_observed,-0.3000,Direct annotation "
                    "3/4 · 1 not observed,direct_path,\"3 of the 4 phenotypes used are annotated "
                    "directly to this disease. 1 of them has frequency 0 recorded (0 of n, or "
                    "0%), and this graph keeps no count, so a small series is not told apart.\","
                    f"1,3,,HP:0000001; HP:0000002; HP:0000003,{_ALL},",
    "two_step_unread": "disease_task/v1,4,MONDO:0000004,two_step_unread,-0.4000,\"Could not be "
                       "fully checked, direct 1/4\",direct_path,1 of the 4 phenotypes used is "
                       "annotated directly to this disease. Checked: direct annotations only; "
                       f"the two-step relations could not be read.,1,1,,HP:0000001,{_ALL},",
    "exact_unread": "disease_task/v1,5,MONDO:0000005,exact_unread,-0.5000,\"Could not be fully "
                    "checked, direct not read\",insufficient,\"The graph's direct annotations of "
                    "this disease could not be read, so this row was not checked: no phenotype "
                    "is said to match or not, and no path is listed.\",,0,,,"
                    f"{_ALL},",
    "limited": "disease_task/v1,6,MONDO:0000006,limited,-0.6000,\"Search limited, nothing found "
               "yet\",insufficient,\"Nothing was found, and the longer search was cut short.\","
               f",0,,,{_ALL},",
    "none_in_scope": "disease_task/v1,7,MONDO:0000007,none_in_scope,-0.7000,Nothing found within "
                     "the checked scope,insufficient,No relation to this disease was found "
                     f"within the checked scope.,,0,,,{_ALL},",
    "earlier_rule": "disease_task/v1,8,MONDO:0000008,earlier_rule,-0.8000,Strong path support,"
                    f"direct_path,Direct 2-hop path,2,1,GENE0000001,,{_ALL},",
    "off_plain": f"disease_task/v1,1,MONDO:0000001,off_plain,-0.1000,Not requested,,,,,,"
                 f"HP:0000001,{_ALL},",
    "off_not_observed": "disease_task/v1,2,MONDO:0000002,off_not_observed,-0.2000,Not requested "
                        f"· 1 not observed,,,,,,HP:0000001; HP:0000002,{_ALL},",
}
#: With explanations off, what a listed match recorded at 0 stands for (N3).
_UNNAMED_SAID = ("1 not observed: frequency 0 recorded (0 of n, or 0%), and this graph keeps no "
                 "count, so a small series is not told apart. Explanations were off for this "
                 "run, so which phenotype is not named.")
#: The cells R08 and the old-graph hint changed since 945d0d0a, in the
#: columns already there: (column, at 945d0d0a, now).
_CHANGED = {
    # F2 (fix round 1): an unread row's listed paths are unknown, never 0.
    "exact_unread": ("num_direct_paths", "0", ""),
    # N3 (fix round 2): with no package, what such a match stands for.
    "off_not_observed": ("evidence_summary", "", _UNNAMED_SAID),
}


def _pin_result(rows, explanations):
    """A response holding `rows` (ranks 1.., scores -0.1 apart), as the page keeps it."""
    result = tp._sample_result()
    result.update(phenotype_input={"received": 4, "unknown": [], "repeats_removed": 0,
                                   "used": _USED}, _query_phenotypes=list(_USED),
                  _explanations=explanations, warnings=[], candidates=[
                      {"rank": i, "disease_id": _d(i), "disease_name": name,
                       "score": round(-0.1 * i, 1), "evidence_label": label,
                       "evidence_package": package, "matching_phenotypes": matches,
                       "supporting_genes": genes,
                       "reasoning_paths": (package or {}).get("direct_paths")}
                      for i, (name, label, package, matches, genes) in enumerate(rows, start=1)])
    return result


def _pin_results():
    return _pin_result(_PIN_ON, True), _pin_result(_PIN_OFF, False)


def test_the_csv_header_bytes_are_945d0d0a_s_in_the_file_the_page_writes(tmp_path, monkeypatch):
    """The exported file's first bytes are the header 945d0d0a wrote: no
    byte-order mark, the same columns in the same order, CRLF. The fixture
    pinned before the cell rules moved holds the same header."""
    from pathlib import Path

    monkeypatch.setattr(dp, "export_dir", lambda: tmp_path)
    for result in _pin_results():
        csv_path, _md = dp._write_exports(result)
        data = Path(csv_path).read_bytes()
        assert data.startswith(_HEADER) and data.count(b"\r\n") == len(result["candidates"]) + 1
    pinned = json.loads((Path(__file__).resolve().parents[1] / "fixtures"
                         / "diagnosis_csv_pin.json").read_text(encoding="utf-8"))
    assert pinned["disease_synthetic"].encode("utf-8").startswith(_HEADER)


def test_the_csv_rows_read_as_at_945d0d0a_r08_and_the_hint_in_the_columns_already_there():
    """Each fixed row, byte for byte: as 945d0d0a wrote it, but for the two
    cells R08 and the old-graph hint changed in columns already there
    (`_CHANGED`). Those are an unread row's `num_direct_paths` and, with
    explanations off, a not-observed match's `evidence_summary`. The rows
    of the earlier rule, the current rule's states, the qualified label and
    explanations off with a plain match read as before."""
    on, off = _pin_results()
    lines = (dp._build_results_csv(on) + dp._build_results_csv(off)).split("\r\n")
    rows = [line for line in lines if line and line.encode("utf-8") + b"\r\n" != _HEADER]
    served = ",".join(_SERVED.values())
    names = [name for name, *_ in _PIN_ON + _PIN_OFF]
    assert len(rows) == len(names)
    for name, line in zip(names, rows, strict=True):
        expected = _AT_945D0D0A[name] + "," + served
        if name in _CHANGED:
            column, before, now = _CHANGED[name]
            (old,) = csv.DictReader(io.StringIO(_HEADER.decode() + expected + "\r\n"))
            assert old[column] == before, name
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=list(old), lineterminator="\r\n")
            writer.writerow({**old, column: now})
            expected = buf.getvalue()[:-2]
        assert line == expected, name


#: Each column's meaning: the cell a row's source gives it (`_meant`).
_MEANING = {
    "result_kind": "the response's kind, on every row",
    "rank": "the row's rank, 1 to the rows returned (top_k at most)",
    "disease_id": "the disease's id, its lowercase source tag dropped",
    "disease_name": "the disease's name",
    "score": "the disease head's score to four places",
    "evidence_label": "the row's evidence words (the API's `evidence_label`); with no package "
                      "and no label, Not requested",
    "evidence_mode": "the package's `mode`: direct_path when a path of any kind or length is "
                     "listed, insufficient when none is; empty with no package",
    "evidence_summary": "the package's summary on one line; with no package, what a listed "
                        "match recorded at 0 or 0.005 stands for, else empty",
    "min_path_length": "the shortest path listed, in steps; empty when none is",
    "num_direct_paths": "how many paths the package lists in its five-path list, of any kind; "
                        "empty with no package or for a row whose direct annotations were "
                        "not read",
    "supporting_genes": "the genes on the paths found",
    "matching_phenotypes": "the phenotypes used annotated directly to the disease",
    "phenotypes_used": "the query's phenotypes as used, on every row",
    "phenotypes_not_used": "each phenotype not used, with its reason, on every row",
    **dict.fromkeys(_SERVED, "what produced the result (M3c), on every row"),
}


def _meant(column, candidate, result):
    pkg = candidate.get("evidence_package") or {}
    joined = "; ".join
    return {
        "result_kind": result["result_kind"], "rank": str(candidate["rank"]),
        "disease_id": candidate["disease_id"].split(":", 1)[1],
        "disease_name": candidate["disease_name"], "score": f"{candidate['score']:.4f}",
        "evidence_label": candidate["evidence_label"] or ("" if pkg else "Not requested"),
        "evidence_mode": pkg.get("mode", ""),
        "evidence_summary": (pkg.get("summary") or "").replace("\n", " ") if pkg
        else {"Not requested · 1 not observed": _UNNAMED_SAID}.get(candidate["evidence_label"], ""),
        "min_path_length": str(pkg.get("min_path_length") or ""),
        "num_direct_paths": (str(len(pkg["direct_paths"])) if pkg and (
            pkg.get("coverage") or {}).get("failed") != "exact_unread" else ""),
        "supporting_genes": joined(candidate["supporting_genes"]),
        "matching_phenotypes": joined(candidate["matching_phenotypes"]),
        "phenotypes_used": joined(_USED), "phenotypes_not_used": "",
        **_SERVED,
    }[column]


def test_each_csv_column_holds_what_it_meant_at_945d0d0a():
    """Each column of each fixed row holds what `_MEANING` says, from the
    row's own source. `num_direct_paths` counts the listed paths of any kind
    (the via-gene row's 1 is a gene relation), and `evidence_mode` keeps the
    earlier rule's meaning ("a path listed, or none"), as 945d0d0a's did."""
    on, off = _pin_results()
    header = _HEADER.decode().rstrip("\r\n").split(",")
    assert list(_MEANING) == header
    for result in (on, off):
        for row, candidate in zip(_csv_rows(result), result["candidates"], strict=True):
            for column in header:
                assert row[column] == _meant(column, candidate, result), (
                    candidate["disease_name"], column, _MEANING[column])


# --------------------------------------------- the export's counterexamples (strict xfail)
def _t002_2(*, rule=ev.EVIDENCE_RULE, found=None, label="Via gene, direct 0/2"):
    """Codex's T002 #2 shape as the pipeline builds it: two phenotypes used,
    none annotated to D1, one relation via a gene listed ("Via gene, direct
    0/2"), with its package's rule, `paths_found` and words set as asked."""
    kg = t._token_graph([("G1", t.GHP, "P1"), ("G1", t.GAWD, "D1"), ("P2", t.POD, "D9")])
    return _two_used(kg, rule=rule, found=found, label=label)


def _two_used(kg, *, rule=ev.EVIDENCE_RULE, found=None, label=None):
    used = [t._token_id(p).local_id for p in ("P1", "P2")]
    run = t.stub_ranked_pipeline(kg, [t._token_id("D1")]).run(
        PatientPhenotypes(patient_id="t002", phenotypes=used), top_k=1, include_explanations=True)
    candidate = _candidate_body(run.candidates[0], True, True)
    package = candidate["evidence_package"]
    package["evidence_rule"] = rule
    if found is not None:
        package["paths_found"] = found
    if label is not None:
        package["evidence_label"] = candidate["evidence_label"] = label
    result = tp._sample_result()
    result.update(phenotype_input={"received": 2, "unknown": [], "repeats_removed": 0,
                                   "used": used}, _query_phenotypes=used, _explanations=True,
                  candidates=[candidate])
    return result


def test_the_t002_2_shape_reads_direct_path_and_1_beside_no_direct_match():
    """The counterexamples' shape, as the pinned columns hold it today: no
    direct match, one relation via a gene listed, `evidence_mode`
    direct_path and `num_direct_paths` 1 (`min_path_length` 2)."""
    (row,) = _csv_rows(_t002_2())
    assert (row["evidence_label"], row["matching_phenotypes"], row["evidence_mode"],
            row["num_direct_paths"], row["min_path_length"]) == (
        "Via gene, direct 0/2", "", "direct_path", "1", "2")


@pytest.mark.xfail(strict=True, reason=_PENDING)
@pytest.mark.parametrize("change", ["evidence_rule", "paths_found"])
def test_i_from_the_export_alone_a_reader_can_tell_which_rule_produced_it(change):
    """(i) Two exports whose package names another evidence rule, or whose
    package found 12 paths instead of 1 (one listed either way), are byte for
    byte the same CSV today: the file names no rule and no count found.
    Flipped by the owner's decision on a versioned export or a
    machine-readable attachment."""
    other = (_t002_2(rule="evidence-description/v2") if change == "evidence_rule"
             else _t002_2(found=12))
    assert dp._build_results_csv(other) != dp._build_results_csv(_t002_2())


@pytest.mark.xfail(strict=True, reason=_PENDING)
def test_ii_from_the_export_alone_num_direct_paths_reads_as_listed_paths_not_a_direct_match():
    """(ii) A row with no direct match and one relation via a gene listed
    ("Via gene, direct 0/2") and a row with one direct match and that one
    path listed ("Direct annotation 1/2") read the same in every column
    that speaks of a direct match by its name or value, the words apart:
    `evidence_mode` direct_path, `num_direct_paths` 1. That those two count
    paths listed, of any kind, is said in the guides, not in the file.
    Flipped when the export names the direct matches apart from the paths
    listed."""
    gene = _csv_rows(_t002_2())[0]
    kg = t._token_graph([("P1", t.POD, "D1"), ("P2", t.POD, "D9")])
    direct = _csv_rows(_two_used(kg))[0]
    assert (direct["evidence_label"], direct["num_direct_paths"]) == ("Direct annotation 1/2", "1")
    words = {"evidence_label", "evidence_summary"}

    def said(row):
        return {k: v for k, v in row.items() if k not in words and k not in _SERVED
                and re.search(r"direct|exact", f"{k} {v}", flags=re.I)}

    assert said(gene) != said(direct)


@pytest.mark.xfail(strict=True, reason=_PENDING)
@pytest.mark.parametrize("change", ["scored", "top_k"])
def test_iii_from_the_export_alone_a_reader_can_tell_the_ranking_range_and_the_cut(
        tmp_path, change):
    """(iii) The fixed query's CSV, the target cut at K + 1 of three scored,
    is byte for byte the CSV of D1 scored alone (nothing cut), and the CSV of
    top_k 5 with D1 alone is the CSV of top_k 1: the file says neither top_k
    nor how many candidates were scored. Flipped by the owner's decision on a
    versioned export or a machine-readable attachment."""
    kg, _ = _graph(tmp_path)
    if change == "scored":
        pair = (_result(kg), _result(kg, order=("D1",)))
    else:
        pair = (_result(kg, order=("D1",)), _result(kg, order=("D1",), top_k=5))
    assert dp._build_results_csv(pair[0]) != dp._build_results_csv(pair[1])


def test_iv_a_record_of_the_earlier_rule_keeps_its_mark_and_the_service_names_its_rule(
        tmp_path):
    """(iv)'s controls. A record of the earlier rule (no `evidence_rule`)
    keeps its own mark, ● OK for "Strong path support", read with the note
    that it was a shortest-distance grouping (R-1c). Every package the
    service writes names the current rule, and the page renders only its
    own process's answers (`_api_url`), so in today's flow no package of an
    unknown rule reaches the status function."""
    record = {"evidence_label": "Strong path support", "evidence_package": {
        "mode": "direct_path", "evidence_label": "Strong path support", "min_path_length": 2,
        "direct_paths": [[_p(1), _G1, _d(1)]]}}
    assert dp._evidence_state(record) == ("ok", "Strong path support", True)
    assert ev.LEGACY_NOTE in dp.evidence_html(record)
    kg, _ = _graph(tmp_path)
    for top_k in (_K, 3):
        assert {c["evidence_package"]["evidence_rule"]
                for c in _result(kg, top_k=top_k)["candidates"]} == {ev.EVIDENCE_RULE}


@pytest.mark.xfail(strict=True, reason=_PENDING)
def test_iv_a_package_of_an_unknown_rule_reusing_the_earlier_words_never_reads_ok():
    """(iv) Codex's compatibility probe: a package that names an unknown rule
    but reuses the earlier rule's "Strong path support" is read by the
    status function (`_evidence_state`) as a record of the earlier rule:
    ("ok", "Strong path support", True), ● OK. It must not get that mark:
    an unknown rule is told apart from the earlier one. It cannot arise in
    today's flow (the controls above); it would once a newer rule's package
    is read by this code."""
    result = _t002_2(rule="hypothetical-rule/999", label="Strong path support")
    mark, words, _ = dp._evidence_state(result["candidates"][0])
    assert (mark, words) != ("ok", "Strong path support")
    assert mark != "ok"
