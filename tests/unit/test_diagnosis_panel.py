"""
Unit tests for the Diagnosis page: tolerant HPO parsing, result export, the
handlers (Run Diagnosis, the phenotypes, the table and the details), the
results badge, Run Diagnosis' states, Change model…'s D8 check, the identity
drawer, and the page as built in the shell.
"""
import json
import os
import re

import pytest

# diagnosis_panel imports gradio at module load.
pytest.importorskip("gradio")
import gradio as gr  # noqa: E402

from src.webui.components import diagnosis_panel as dp  # noqa: E402
from src.webui.components import renderers as r  # noqa: E402
from tests.fixtures.clock_zone import utc_clock  # noqa: E402,F401


# ------------------------------------------------------------------- HPO parsing
def test_parse_strict_one_per_line():
    assert dp._parse_hpo_ids("HP:0001250 — Seizure\nHP:0001263 — Delay") == [
        "HP:0001250",
        "HP:0001263",
    ]


def test_parse_comma_and_space_separated():
    assert dp._parse_hpo_ids("HP:0001250, HP:0001263  HP:0002376") == [
        "HP:0001250",
        "HP:0001263",
        "HP:0002376",
    ]


def test_parse_tolerates_case_missing_colon_and_junk():
    text = "  hp:0001250 ;; HP_0001263 , seizure(HP:0002376)!!  hp 0004322"
    assert dp._parse_hpo_ids(text) == [
        "HP:0001250",
        "HP:0001263",
        "HP:0002376",
        "HP:0004322",
    ]


def test_parse_keeps_order_and_repeats():
    """Repeats are the service's to remove, by graph node, and to count
    (docs/working/PLAN_PHENOTYPE_NORMALISATION.md, decision W)."""
    assert dp._parse_hpo_ids("HP:0001263\nHP:0001250\nHP:0001263") == [
        "HP:0001263",
        "HP:0001250",
        "HP:0001263",
    ]


def test_parse_does_not_grab_prefix_of_longer_number():
    # An 8+ digit run must not yield a bogus 7-digit id.
    assert dp._parse_hpo_ids("HP:00012501234 HP:0009999") == ["HP:0009999"]


def test_parse_no_ids_returns_empty():
    assert dp._parse_hpo_ids("patient has seizures and developmental delay") == []
    assert dp._parse_hpo_ids("") == []


# ------------------------------------------------------------------- export
def _digest(name):
    import hashlib

    return hashlib.sha256(name.encode()).hexdigest()


CHECKPOINT_SHA = _digest("checkpoint.pt")
KG_SHA = _digest("kg.json")
MANIFEST_SHA = _digest("split_manifest.json")
RECORD_SHA = _digest("kg.provenance.json")


def _settings(**overrides):
    settings = {
        "device": "cuda:0", "device_requested": "auto", "eta": None,
        "max_path_length": 4, "path_length_penalty": 0.9,
        "max_paths_per_candidate": 10,
        "use_direct_path_optimization": True, "phenotype_normalisation_version": 1,
    }
    settings.update(overrides)
    return settings


def _served_identity(origin="synthetic"):
    """What the API sends for a disease task model served over a verified
    workspace (contract M3c), from a synthetic workspace by default: no
    shortest-path term, no mixing weight."""
    return {
        "scoring_mode": "disease_task",
        "checkpoint": {"state": "verified", "sha256": CHECKPOINT_SHA},
        "graph": {"state": "verified", "kg_sha256": KG_SHA,
                  "split_manifest_sha256": MANIFEST_SHA},
        "shortest_paths": {"state": "absent"},
        "dataset_record": {"state": "verified", "origin": origin, "sha256": RECORD_SHA},
        "settings": _settings(),
    }


def _parts_left_out():
    """A served identity whose response left out every part a record checks
    (the checkpoint, graph, table and dataset record): no part is marked ✓.
    Since K7 every result comes from a model read from its checkpoint, so only
    a malformed reply has nothing marked."""
    return {"scoring_mode": "disease_task", "settings": _settings()}


def _candidates():
    """Two candidates of `disease_task/v1` (Spec 1 §2.1), ranked by the disease
    head's score: the first with a direct path, the second with no usable
    evidence."""
    first = {"rank": 1, "disease_id": "mondo:MONDO:0011073", "disease_name": "Dravet syndrome",
             "matching_phenotypes": ["HP:0001250"], "score": -0.28}
    second = {"rank": 2, "disease_id": "omim:OMIM:123", "disease_name": "Other disease",
              "matching_phenotypes": [], "score": -0.56}
    first.update(supporting_genes=["SCN1A"], explanation="Because ...",
                 evidence_label="Strong path support",
                 evidence_package={"mode": "direct_path", "summary": "Direct 2-hop path",
                                   "evidence_label": "Strong path support",
                                   "min_path_length": 2,
                                   "direct_paths": [["hp:HP:0001250", "mondo:MONDO:0011073"]]})
    second.update(supporting_genes=[], explanation=None,
                  evidence_label="Insufficient evidence",
                  evidence_package={"mode": "insufficient", "summary": "No usable evidence",
                                    "evidence_label": "Insufficient evidence"})
    return [first, second]


def _sample_result():
    """A `disease_task/v1` result of a disease task model."""
    return {
        "result_kind": "disease_task/v1",
        "result_schema_version": 3,
        "session_id": "sess_abc",
        "patient_id": "pt_01",
        "timestamp": "2026-07-07T16:00:00Z",
        "served_identity": _served_identity(),
        "phenotype_input": {"received": 2, "unknown": [], "repeats_removed": 0,
                            "used": ["HP:0001250", "HP:0001263"]},
        "tie_policy": "score-desc-then-view-id-asc/v1",
        "inference_time_ms": 123.4,
        "warnings": ["low phenotype count"],
        "_query_phenotypes": ["HP:0001250", "HP:0001263"],
        "candidates": _candidates(),
    }


def test_csv_has_row_per_candidate_with_cleaned_ids():
    csv_text = dp._build_results_csv(_sample_result())
    lines = csv_text.strip().splitlines()
    assert lines[0].startswith("result_kind,rank,disease_id,disease_name,score")
    assert len(lines) - 1 == 2  # header + 2 candidates
    assert "Dravet syndrome" in csv_text
    assert "MONDO:0011073" in csv_text and "mondo:MONDO" not in csv_text  # cleaned id
    assert "SCN1A" in csv_text


def test_report_includes_meta_and_all_candidates_with_cleaned_ids():
    md = dp._build_results_report_md(_sample_result())
    assert "# SHEPHERD-Advanced Diagnosis Report" in md
    assert "pt_01" in md  # patient id
    assert "HP:0001250" in md  # query phenotypes
    assert "Dravet syndrome" in md and "Other disease" in md  # every candidate
    assert "Full explanation" in md
    assert "`MONDO:0011073`" in md and "mondo:MONDO" not in md  # cleaned id


def test_the_report_names_the_format_its_response_says_it_has():
    """The report is the kept copy of a response, so it names the response's
    format version (K8-4r, review P3-2: K8-4 changed the served identity's
    shape, and the version now marks it). The value is read as given, by no
    version rule: a response of the format before still reads, and says so. A
    response that names no format, or names it with something that is not a
    number, gets no format line. Catches a report that cannot tell which shape
    the response it keeps had."""
    line = "- **Result format**: result_schema_version {}"
    md = dp._build_results_report_md(_sample_result())
    assert line.format(3) in md
    assert md.index("- **Result kind**") < md.index(line.format(3)) < md.index(
        "- **Candidates**")
    assert line.format(2) in dp._build_results_report_md(
        {**_sample_result(), "result_schema_version": 2})
    for unnamed in (None, True, "3"):
        assert "Result format" not in dp._build_results_report_md(
            {**_sample_result(), "result_schema_version": unnamed}), unnamed
    result = _sample_result()
    del result["result_schema_version"]
    assert "Result format" not in dp._build_results_report_md(result)


def test_the_score_is_named_for_what_it_is_and_the_csv_names_the_kinds_fields():
    """The disease head's score is a ranking score, not a calibrated
    probability: the page and the report say "Score" and say so; the CSV names
    each kind's own fields (Spec 1 §2.1), never the removed confidence_score
    or the retired mixture's terms."""
    result = _sample_result()
    md = dp._build_results_report_md(result)
    table = md.split("## Ranked candidates")[1].split("## Per-candidate detail")[0]
    assert "| Rank | Disease | Score | Phenotypes | Evidence |" in table
    assert dp.SCORE_NOTE in table and "not a calibrated disease probability" in dp.SCORE_NOTE
    assert "· score -0.280" in md and "· confidence" not in md
    page = dp.results_body_html(result, 1) + dp.details_header_html(
        result["candidates"][0], "disease_task/v1")
    assert "Confidence" not in page and page.count("-0.280") == 1   # its row's, once (R-1b)
    assert 'data-help="dx-score"' in page and "dx-score" in dp.TOPIC_HELP
    header = dp._build_results_csv(result).splitlines()[0]
    assert header.startswith("result_kind,rank,disease_id,disease_name,score,evidence_label")
    assert "confidence" not in header and "gnn_score" not in header
    assert "served_score" not in header and "sp_term" not in header

def test_write_exports_reuses_single_dir():
    p1, _ = dp._write_exports(_sample_result())
    p2, _ = dp._write_exports(_sample_result())
    assert os.path.dirname(p1) == os.path.dirname(p2)


def test_download_files_live_one_lifetime_then_are_deleted(monkeypatch, tmp_path):
    """B56: the download directory was never cleaned ("periodic cleanup is
    future work"), so a result's CSV and report, a patient's terms in them,
    stayed in the system's temporary directory for good, and so did Gradio's
    copies of them. Now each file lives `exports.LIFETIME_SECONDS` after it
    was written: older ones go before every write, a directory an earlier
    process left (a crash, an exec) loses its expired files and goes once
    empty, and the process's own directory goes at exit. Gradio keeps no
    copy of them since OPS-C-R4 (each is served by an id from this directory,
    `test_dashboard_downloads.py`), so no sweep of Gradio's cache is needed."""
    import atexit
    import time
    from pathlib import Path

    from src.webui import exports

    monkeypatch.setattr(exports.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(exports, "_EXPORT_DIR", None)
    registered = []
    monkeypatch.setattr(atexit, "register", lambda fn, *a, **k: registered.append((fn, a, k)))
    # An earlier process's directory: one expired file, one still in its life.
    left = tmp_path / f"{exports.PREFIX}earlier"
    left.mkdir()
    old_time = time.time() - exports.LIFETIME_SECONDS - 60
    (left / "expired.csv").write_text("x")
    os.utime(left / "expired.csv", (old_time, old_time))
    gone = tmp_path / f"{exports.PREFIX}gone"
    gone.mkdir()
    (gone / "expired.md").write_text("x")
    os.utime(gone / "expired.md", (old_time, old_time))
    (left / "recent.csv").write_text("x")

    csv_path, md_path = dp._write_exports(_sample_result())
    mine = Path(csv_path).parent
    assert mine.parent == tmp_path and mine.name.startswith(exports.PREFIX)
    assert not (left / "expired.csv").exists() and (left / "recent.csv").exists()
    assert not gone.exists()
    # The process's own directory goes at exit.
    (fn, args, kwargs), = registered
    assert args == (mine,) and kwargs == {"ignore_errors": True}
    # A file past its lifetime is deleted before the next write; a fresh one stays.
    os.utime(csv_path, (old_time, old_time))
    later = exports.write_new("results_x", "csv", "a,b\n")
    assert not Path(csv_path).exists() and Path(md_path).exists() and later.exists()
    assert exports.prune(mine, now=time.time() + exports.LIFETIME_SECONDS + 1) == 2
    fn(*args, **kwargs)
    assert not mine.exists()


def test_export_basename_falls_back_when_ids_missing():
    base = dp._export_basename({"candidates": []})
    assert base == "diagnosis_webui_patient_run"


# ------------------------------------------------------------------- the page's handlers
#: The lifecycle's fields as the status route answers them
#: (`PipelineStatusResponse`, `AppState.snapshot`): a model serving, and
#: nothing loaded with the service's reason.
_SERVING = {"serving": "serving", "loading": False, "in_flight": 0, "holds_gpu_lock": False,
            "not_serving_reason": None}
_NOT_LOADED = {"serving": "not_loaded", "loading": False, "in_flight": 0, "holds_gpu_lock": False,
               "not_serving_reason": "No model is loaded, so no diagnosis can be produced."}


def _no_model_status():
    return {"initialized": False, **_NOT_LOADED}


def _loaded_status(**extra):
    """A status serving `_served_identity()` (the records tests use it too)."""
    status = {
        "initialized": True, "gnn_ready": True,
        "scoring_mode": "disease_task", "kg_nodes": 10, "kg_edges": 20,
        "served_identity": _served_identity(), **_SERVING,
    }
    status.update(extra)
    return status


def _status_serving(identity, **extra):
    status = {"initialized": True, "gnn_ready": True, "served_identity": identity,
              "checkpoint_meta": {"epoch": 5}, **_SERVING}
    status.update(extra)
    return status


# The local stamps these tests write are in UTC, the zone the page shows.
pytestmark = pytest.mark.usefixtures("utc_clock")


@pytest.fixture
def status_read(monkeypatch):
    """The card's status read, answered by the test (a list, popped in order;
    the last answer stays); returns the list of reads made."""
    from src.webui.components import diagnosis_card as card

    answers = [(_no_model_status(), None)]
    reads = []

    def read(seconds=card.STATUS_TIMEOUT_SECONDS, reader=None):
        reads.append(seconds)
        return answers.pop(0) if len(answers) > 1 else answers[0]

    monkeypatch.setattr(card, "read_status_within", read)
    monkeypatch.setattr(card, "served_facts", lambda status, **kw: {
        "key": dp.card.served_key(status), "operator": kw.get("operator"), "workspaces": [],
        "serving": None, "item": None, "item_problem": None, "recorded": None, "trained": None})
    return {"answers": answers, "reads": reads}


def _run(text, patient="", top_k=10, explanations=True, state=None, phase="idle", view=None,
         request=None):
    """Run Diagnosis as the page does; the outputs by name."""
    return dp.diagnose(text, patient, top_k, explanations, state, phase, view or {}, request)


def test_phenotype_change_noops_without_results():
    assert dp.phenotypes_changed(None, None) == {}


def _no_file(update, visible):
    """An export's update with no file to download (`exports.download_update`):
    the empty link, which Gradio applies (``link=None`` it drops), disabled,
    shown as `visible`; a new update, never a shared one (OPS-FIX-R1)."""
    from src.webui import exports

    assert update == {"__type__": "update", "link": exports.NO_LINK, "interactive": False,
                      "visible": visible}, update
    return update


def test_phenotype_change_clears_after_a_run():
    out = dp.phenotypes_changed(_sample_result(), None)
    assert "Inputs changed" in out["results_body"]
    assert out["results_state"] is None and out["selected"] is None and out["badge"] == ""
    _no_file(out["export_csv"], "hidden")
    _no_file(out["export_report"], "hidden")
    assert out["export_csv"] is not out["export_report"]
    assert dp.phenotypes_changed(_sample_result(), None)["export_csv"] is not out["export_csv"]


#: The audit's query (UI-15, R-5): an id with its name, an id, a name on its
#: own, an id the graph does not hold, a repeat.
AUDIT_QUERY = "HP:0001250 Seizure, HP:0001263, Hypotonia, HP:9999999, HP:0001250"


def test_the_hpo_box_says_live_what_it_reads_and_what_it_does_not_send():
    """UI-15 (R-5, NEW-diagnosis-5): nothing under the box said which ids it
    read, and a name typed on its own was dropped without a word. The line
    under it counts the ids read and names each entry with no id (an id's
    name in its own entry is the id's), as the shared ▲ mark with its words;
    nothing while the box is empty, and every entry is escaped."""
    assert dp.not_ids(AUDIT_QUERY) == ["Hypotonia"]
    line = dp.hpo_echo_html(AUDIT_QUERY)
    assert line.startswith('<p class="shep-dx-echo">4 HPO ids read. ')
    assert "▲" in line and "Not an id, so not sent: “Hypotonia”" in line
    assert dp.hpo_echo_html("") == "" and dp.hpo_echo_html(" ;; , ") == ""
    assert dp.hpo_echo_html("HP:0001250") == '<p class="shep-dx-echo">1 HPO id read.</p>'
    assert "No HPO id read. " in dp.hpo_echo_html("<b>Hypotonia</b>")
    assert "&lt;b&gt;Hypotonia&lt;/b&gt;" in dp.hpo_echo_html("<b>Hypotonia</b>")
    many = dp.hpo_echo_html(", ".join(f"name {i}" for i in range(8)))
    assert "“name 4”" in many and "“name 5”" not in many and "and 3 more" in many


def _audit_result():
    """The audit's query, run: the server's account of the list it was sent
    (the unknown id and the repeat dropped), and what the page sent."""
    return {**_sample_result(),
            "phenotype_input": {"received": 4, "unknown": ["HP:9999999"], "repeats_removed": 1,
                                "used": ["HP:0001250", "HP:0001263"]},
            "_query_phenotypes": dp._parse_hpo_ids(AUDIT_QUERY),
            "_query_not_ids": dp.not_ids(AUDIT_QUERY)}


def test_a_result_says_which_phenotypes_it_used_and_why_the_rest_were_not():
    """UI-15 (R-5, NEW-diagnosis-5): after a run the only echo was the
    server's warnings line, and the report's "Query phenotypes" listed the
    repeat and the unknown id as if they were used. The result shows "Used"
    from the server's account and "Not used" with each entry's reason, and
    the report says the same; an account whose repeats do not add up names
    no entry a repeat and says the count."""
    result = _audit_result()
    assert dp.phenotype_account(result) == (
        ["HP:0001250", "HP:0001263"],
        [("Hypotonia", dp.NOT_AN_ID), ("HP:9999999", dp.NOT_IN_GRAPH),
         ("HP:0001250", dp.REPEAT)])
    body = dp.results_body_html(result, 1)
    assert "Used (2)</dt>" in body and "Not used (3)</dt>" in body
    assert "Hypotonia <span" in body and "(not in the model&#x27;s graph)" in body
    md = dp._build_results_report_md(result)
    assert "- **Phenotypes used**: HP:0001250, HP:0001263" in md
    assert ("- **Phenotypes not used**: Hypotonia (not an HPO id, not sent); HP:9999999 "
            "(not in the model's graph); HP:0001250 (a repeat, scored once)") in md
    assert "Query phenotypes" not in md
    odd = {**result, "phenotype_input": {**result["phenotype_input"], "repeats_removed": 2}}
    assert dp.phenotype_account(odd)[1][-1] == ("2 repeated entries", dp.REPEAT)
    assert dp.phenotype_account({**result, "phenotype_input": None}) is None
    assert "Used (" not in dp.results_body_html({**result, "phenotype_input": None}, 1)


def test_the_run_keeps_the_entries_it_did_not_send(monkeypatch, status_read):
    """The query's entries with no id are kept with the result as the page
    sent it (``_query_not_ids``), beside the ids (``_query_phenotypes``)."""
    sent = {}
    monkeypatch.setattr(dp, "_call_diagnose", lambda **kw: sent.update(kw) or _sample_result())
    out = _run(AUDIT_QUERY)
    assert sent["phenotypes"] == ["HP:0001250", "HP:0001263", "HP:9999999", "HP:0001250"]
    assert out["results_state"]["_query_not_ids"] == ["Hypotonia"]


def test_the_fields_must_know_rules_are_visible_lines(monkeypatch):
    """UI-15 (R-6): the rule that only HP:####### ids are read was only in a
    placeholder and a bubble, and the placeholder ("HP:0001250 — Seizure")
    implied names are read; Patient ID said what a blank does only in its
    placeholder. Each rule is the field's visible info line, the HPO
    placeholder is ids only, and the box's change draws the live line."""
    demo, _ctx = _build_tab(monkeypatch)
    blocks = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    hpo, patient = blocks["dx_hpo_terms"], blocks["dx_patient_id"]
    assert hpo.info == "Only HP:####### ids are read. Names and punctuation are ignored."
    assert hpo.placeholder == "HP:0001250, HP:0001263"
    assert patient.info == dp.FIELD_INFO["dx_patient_id"] and not patient.placeholder
    # The box's change listener on the server (the page also counts the edit
    # in the browser, in its own event: `INPUTS_HEAD`).
    (typed,) = [fn for fn in demo.fns.values()
                if (hpo._id, "change") in fn.targets and fn.fn is not None]
    assert blocks["shep-dx-hpo-echo"] in typed.outputs and hpo in typed.inputs


def test_on_diagnose_no_hpo_disables_downloads(status_read):
    out = _run("no ids here")
    assert "No valid HPO terms found" in out["results_body"]
    assert out["results_state"] is None
    _no_file(out["export_csv"], "hidden")
    _no_file(out["export_report"], "hidden")
    assert status_read["reads"] == []   # nothing was asked of the server


def test_on_diagnose_success_sets_download_values(monkeypatch, status_read):
    monkeypatch.setattr(dp, "_call_diagnose", lambda **kw: _sample_result())
    out = _run("HP:0001250")
    assert out["results_state"] is not None and out["results_state"].get("candidates")
    assert out["export_csv"]["link"] != "" and out["export_report"]["link"] != ""
    # A result shows the exports, which no result had shown (M5-3), each by
    # its link (an opaque id, never the file's path: OPS-C-R4).
    assert out["export_csv"]["visible"] is True and out["export_csv"]["interactive"] is True
    assert out["export_report"]["visible"] is True and out["export_report"]["interactive"] is True
    assert out["export_csv"]["link"].startswith("download/")
    assert out["export_report"]["link"].startswith("download/")
    assert out["selected"] == 1 and "Dravet syndrome" in out["details_hd"]


def test_on_diagnose_export_failure_still_shows_results(monkeypatch, status_read):
    monkeypatch.setattr(dp, "_call_diagnose", lambda **kw: _sample_result())

    def boom(_result):
        raise OSError("disk full")

    monkeypatch.setattr(dp, "_write_exports", boom)
    out = _run("HP:0001250")
    assert "Dravet syndrome" in out["results_body"]
    assert "could not be written" in out["results_body"]
    assert out["results_state"] is not None and out["results_state"].get("candidates")
    # A result exists: its exports are shown, disabled, beside the reason.
    _no_file(out["export_csv"], True)
    _no_file(out["export_report"], True)


def test_no_export_buttons_are_shown_before_a_result():
    """M5-3: the first screen showed two disabled Export buttons; the mockup
    shows none until a result exists. They are built hidden (kept mounted),
    no result keeps them hidden, and their ⓘ is hidden with them."""
    from src.webui import shell

    pages = {page: (lambda ctx: None) for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)}
    with gr.Blocks() as blocks:
        shell.build_shell(blocks, {**pages, shell.CLINICAL: dp.create_diagnosis_tab})
    buttons = {c.elem_id: c for c in blocks.blocks.values()
               if getattr(c, "elem_id", None) in ("shep-dx-export-csv", "shep-dx-export-md")}
    assert set(buttons) == {"shep-dx-export-csv", "shep-dx-export-md"}
    assert all(b.visible == "hidden" for b in buttons.values())
    _no_file(dp._no_result_outputs(None)["export_csv"], "hidden")
    assert "#shep-dx-results-ft:has(#shep-dx-export-csv.hidden) #shep-dx-exports-help" in dp.PAGE_CSS


def test_a_blank_patient_id_is_sent_as_none(monkeypatch):
    sent = []

    class _Ok:
        def raise_for_status(self):
            return None

        def json(self):
            return {"candidates": []}

    monkeypatch.setattr(dp, "_self_request",
                        lambda method, path, **kw: sent.append(kw["json"]) or _Ok())
    dp._call_diagnose(["HP:0001250"], patient_id="   ")
    dp._call_diagnose(["HP:0001250"], patient_id="")
    dp._call_diagnose(["HP:0001250"], patient_id=" pt_7 ")
    assert [payload["patient_id"] for payload in sent] == [None, None, "pt_7"]


def test_the_status_is_read_again_after_each_diagnosis(monkeypatch, status_read):
    """The badge compares the result with a read made after it: one read per
    diagnosis, within the 5 s limit, after the API answered."""
    order = []
    monkeypatch.setattr(dp, "_call_diagnose", lambda **kw: order.append("api") or _sample_result())
    status_read["answers"][:] = [(_status_serving(_served_identity()), None)]
    real = dp.card.read_status_within

    def read(*a, **k):
        order.append("status")
        return real(*a, **k)

    monkeypatch.setattr(dp.card, "read_status_within", read)
    out = _run("HP:0001250")
    assert order == ["api", "status"]
    assert "shep-dx-badge-ok" in out["badge"]


# ------------------------------------------------------------ the page as built
def _build_tab(monkeypatch):
    """Build the page in the real shell and fail if the build made any call to
    the API or read the status: the app is built before the server serves, so a
    read then would be stale on arrival."""
    from src.webui import shell
    from src.webui.components import diagnosis_card as card

    calls = []

    def watched_request(method, path, **kwargs):
        calls.append(f"{method} {path}")
        raise AssertionError("no API call is expected while the app is built")

    def watched_session_request(session, method, url, **kwargs):
        calls.append(f"requests {method} {url}")
        raise AssertionError("no HTTP request is expected while the app is built")

    monkeypatch.setattr(dp, "_self_request", watched_request)
    monkeypatch.setattr(dp.requests.Session, "request", watched_session_request)
    monkeypatch.setattr(card, "read_status_within",
                        lambda *a, **k: calls.append("status") or (None, "x"))
    with gr.Blocks() as demo:
        # Every page needs a builder (a missing one is a KeyError): the others
        # build nothing here.
        ctx = shell.build_shell(demo, {**{page: (lambda ctx: None)
                                          for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                       shell.CLINICAL: dp.create_diagnosis_tab})
    assert calls == [], f"the page called the API while the app was being built: {calls}"
    return demo, ctx


def _named(demo, name):
    found = [fn for fn in demo.fns.values() if fn.name == name]
    assert found, name
    return found


def test_the_model_in_use_is_not_read_while_the_app_is_built(monkeypatch):
    """`_build_tab` fails on any read during the build; the card says it is
    checking until the first page load reads the real status."""
    demo, _ctx = _build_tab(monkeypatch)
    bodies = [b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "shep-dx-card-body"]
    assert len(bodies) == 1 and "Checking the model in use" in bodies[0].value
    # The poll draws the card again: its not-serving reason's Details stays as
    # the reader left it (the shared keeper first, then the card's own script).
    from src.webui.components.model_list import MODEL_LIST_JS
    from src.webui.components.renderers import KEEP_OPEN_JS

    assert bodies[0].js_on_load == KEEP_OPEN_JS + MODEL_LIST_JS


def test_the_cards_title_help_explains_the_card_and_its_reread_is_a_full_target(monkeypatch):
    """R-10 and R-29: the 'Model in use' ⓘ sits in the card's title, and its
    pinned bubble covered 55% of the card and 39% of Run Diagnosis (320 x 551
    px at 181,401, the card at 17,534 to 385,685): the card is a help region
    (`help.REGION_CLASS`), so the shared bubble keeps the whole card
    uncovered (measured 0 px² at 1850 x 960 and 960 x 1080; the browser test
    of the region is `test_webui_help.py`'s). The card's ↻ measured 23.3 x 16
    px; it is the skill's 24 x 24 target, its negative margin keeping the
    title row's height."""
    from src.webui.components.help import HIT_TARGET, REGION_CLASS

    demo, _ctx = _build_tab(monkeypatch)
    card_box = next(b for b in demo.blocks.values()
                    if getattr(b, "elem_id", None) == "shep-dx-card")
    assert REGION_CLASS in card_box.elem_classes
    title = next(b for b in demo.blocks.values()
                 if getattr(b, "elem_id", None) == "shep-dx-card-title")
    assert 'data-help="dx-card"' in title.value
    css = " ".join(dp.PAGE_CSS.split())
    rule = css[css.index(f"{dp._TAB} button.shep-dx-reread {{"):]
    rule = rule[:rule.index("}")]
    assert HIT_TARGET >= 24 and "padding: 0 4px" not in rule
    assert f"min-width: {HIT_TARGET}px; min-height: {HIT_TARGET}px; margin: -4px 0;" in rule


def test_after_a_stop_the_card_points_back_to_research(monkeypatch):
    """B4 (2): after a stop the card's "Back to research ›" (its state
    Stopped, from the backend) opens Research › Training, as the header's
    Research switch would; a click on the card for anything else navigates
    nowhere."""
    demo, ctx = _build_tab(monkeypatch)
    body = next(b for b in demo.blocks.values()
                if getattr(b, "elem_id", None) == "shep-dx-card-body")
    (handler,) = _named(demo, "_to_research")
    assert [t[0] for t in handler.targets] == [body._id]
    assert list(handler.outputs) == list(ctx.nav_outputs)

    class Event:
        def __init__(self, key):
            self._data = {"key": key}

    nav, research_nav, page = handler.fn(Event("research"))
    assert (nav.selected, research_nav.selected, page) == ("research", "training", "training")
    assert handler.fn(Event("refresh")) == ctx.no_nav()


def test_the_load_drawer_says_the_chosen_workspace_once_by_the_shared_line(monkeypatch):
    """B4 (b): the drawer's workspace select has the identity line Training,
    Fine-tune, Models and Test show, the shared list's one line
    (`model_list.workspace_line_html`), following the listing whichever
    event read it."""
    from src.webui.components import model_list as ml

    demo, _ctx = _build_tab(monkeypatch)
    line = next(b for b in demo.blocks.values()
                if getattr(b, "elem_id", None) == "shep-dx-change-ws")
    (follows,) = [fn for fn in demo.fns.values()
                  if fn.fn is ml.workspace_line_html and line in fn.outputs]
    assert [t[1] for t in follows.targets] == ["change"]
    title = next(b for b in demo.blocks.values()
                 if getattr(b, "elem_id", None) == "shep-dx-change-title")
    assert "<h2>Load for inference</h2>" in title.value


def test_the_load_drawers_list_and_details_are_two_regions_that_fit_side_by_side():
    """UI-07 (RC-C): the Load for inference drawer's list and its chosen
    model's details shared one scroll region (``.shep-model-body``), so
    reading the details moved the list (216 px at 1850 x 960, ba6e85e). Side
    by side (the shell's one layout decision, `style.SIDE`) each is a region
    of its own, its own minimum width (``--shep-panel-min``) and its own
    scroll, the body around them none; stacked (`style.STACK`) they flow one
    under the other with the page, no region of their own. No media query
    decides it. Side by side the drawer covers the candidates and the
    details panels, so the page is side by side only where the drawer holds
    both regions whole: those two panels' minimums and their gap are at least
    the tree's narrowest in the dashboard's type, the details' minimum, their
    gap and the drawer body's padding (what the browser draws is
    `test_webui_model_list.py::
    test_the_drawers_list_and_details_each_scroll_on_their_own_in_a_browser`).
    The list's region has no fixed minimum (OPS-FIX-R2: 616 px, fitted to
    this host's text, held a 620 px tree on the reviewer's): it takes the
    tree's own narrowest, the tree's box never wider than the body less the
    details' minimum and the gap."""
    from tests.unit.test_webui_shell import blocks, side, stack

    css = " ".join(dp.PAGE_CSS.split())

    def px(selector, prop):
        # In px at the browser's default text size (16 px): the panels' minimums are in rem since
        # LR4d (DR-2), the tree's narrowest below is measured in that type too.
        found = re.findall(re.escape(selector) + r" \{[^}]*?" + re.escape(prop)
                           + r": (\d+(?:\.\d+)?)(px|rem)", css)
        assert len(found) == 1, (selector, prop, found)
        value, unit = found[0]
        return float(value) * (16 if unit == "rem" else 1)

    body = f"{dp._TAB} #shep-dx-change .shep-model-body"
    rows, facts = f"{body} > .shep-model-rows", f"{body} > .shep-model-facts"
    panels = (px(f"{dp._TAB} #shep-dx-results", "--shep-panel-min")
              + px(f"{dp._TAB} #shep-dx-details", "--shep-panel-min")
              + px(f"{dp._TAB} #shep-dx", "gap"))
    (pad,) = re.findall(re.escape(f"{dp._TAB} #shep-dx-change-bd") + r" \{ padding: \d+px (\d+)px",
                        css)
    # The tree's narrowest with a model of every task, in the dashboard's type
    # (599.2 px, measured by the browser test).
    tree = 600
    regions = (tree + px(facts, "--shep-panel-min") + px(body, "gap") + 2 * int(pad))
    assert regions + 2 <= panels, (regions, panels)            # and the drawer's border
    assert "--shep-panel-min" not in css[css.index(f"{rows} {{"):].split("}", 1)[0]
    assert px(facts, "--shep-panel-min") == dp.DRAWER_FACTS_MIN and px(body, "gap") == dp.DRAWER_GAP
    wide = side(css)
    assert (f"{body} {{ flex: 1 1 0 !important; min-height: 120px; overflow: hidden; "
            "align-items: stretch !important; container-type: inline-size; }") in wide
    assert (f"{rows}, {facts} {{ min-height: 0; max-height: 100%; overflow: auto !important; "
            "overscroll-behavior: contain; }") in wide
    assert f"{rows} {{ min-width: min-content !important; }}" in wide
    assert f"{facts} {{ min-width: var(--shep-panel-min) !important; }}" in wide
    assert (f"{dp._TAB} #shep-dx-change .shep-model-rows .shep-tbl-wrap {{ overflow: visible; "
            f"max-width: calc(100cqw - {dp.DRAWER_FACTS_MIN + dp.DRAWER_GAP}px); }}") in wide
    narrow = stack(css)
    assert f"{body} {{ flex-direction: column !important; }}" in narrow
    assert "overflow" not in narrow[narrow.index(body):]
    queries = {css[at:css.index("{", at)].strip() for at in
               (m.start() for m in re.finditer("@media", css))}
    assert "shep-model-body" not in "".join(blocks(css, q) for q in queries)  # no media query


def test_the_card_is_read_on_load_when_shown_after_a_load_and_on_the_timer(monkeypatch):
    demo, ctx = _build_tab(monkeypatch)
    refreshes = _named(demo, "_card_refresh")
    targets = {t for fn in refreshes for t in fn.targets}
    assert (demo._id, "load") in targets
    assert (ctx.tabs["clinical"]._id, "select") in targets
    assert (ctx.served_model_changed._id, "change") in targets
    assert all(fn.queue is not False for fn in refreshes)   # may open the checkpoint list
    (poll,) = _named(demo, "_card_poll")
    assert poll.targets == [(ctx.timer_slow._id, "tick")]
    assert poll.queue is False and poll.inputs[0] is ctx.location


def test_change_model_asks_d8_then_reads_the_list_then_the_chips(monkeypatch):
    from src.webui.components.chips import read_chips

    demo, ctx = _build_tab(monkeypatch)
    (opened,) = [fn for fn in demo.fns.values() if fn.fn is dp._on_change_model]
    listing = next(fn for fn in demo.fns.values() if fn.trigger_after == opened._id)
    assert listing.name == "_refresh" and listing.fn.__qualname__.startswith("create_model_list")
    chips = next(fn for fn in demo.fns.values() if fn.trigger_after == listing._id)
    assert chips.fn is read_chips


def test_while_a_diagnosis_runs_only_the_results_body_shows_it(monkeypatch):
    """BACKLOG 88 (the R12 review of ``83090f9``, T88-R2, 2026-12-01): Run Diagnosis showed
    Gradio's full progress on all of its 28 outputs, the card's among them: each dimmed
    under a timer of its own. Up to ``88bbccd`` the card's 5 s poll (hidden, sharing 16 of
    those outputs) wrote over their loading status at its first tick, which ended the
    dimming there by accident; once the poll named no progress target (``83090f9``), the card
    and the results stayed dimmed under the timers for the whole run. The run's progress is
    shown where its answer is drawn, the results body alone (the skill's §6: running is a
    spinner, there only): Gradio's spinner and elapsed time, the card and the rest of the
    page as they were until the answer writes them."""
    demo, _ctx = _build_tab(monkeypatch)
    blocks = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    (run,) = _named(demo, "_run_diagnosis")
    assert run.show_progress == "full"
    assert run.show_progress_on == [blocks["shep-dx-results-body"]]
    # The card, which the run writes too, shows none of it.
    card = {blocks[i] for i in ("shep-dx-card-body", "shep-dx-card-time", "shep-dx-badge",
                                "shep-dx-change-why", "shep-dx-run-cover", "shep-dx-run-why")}
    assert card <= set(run.outputs) and not card & set(run.show_progress_on)
    # The card's poll shows nothing and names nothing (the shell's last step), so the
    # results body stays as the run's progress draws it until the answer.
    (poll,) = _named(demo, "_card_poll")
    assert poll.show_progress == "hidden" and poll.show_progress_on == []


def test_run_diagnosis_is_off_while_a_model_change_is_open(monkeypatch):
    demo, _ctx = _build_tab(monkeypatch)
    (changed,) = _named(demo, "_phase_changed")
    assert changed.targets[0][1] == "change"
    run = [b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "shep-dx-run-btn"][0]
    assert run in changed.outputs


def test_the_page_css_is_registered_and_scoped_to_the_page():
    from src.webui import app, shell

    assert dp.PAGE_CSS in app.PAGE_CSS
    assert dp._TAB == "#" + shell.tab_elem_id(shell.CLINICAL)
    assert dp.CLINICAL == shell.CLINICAL
    from src.webui.style import SIDE, SIDE_SHORT, STACK

    rules = [line for line in dp.PAGE_CSS.splitlines()
             if "{" in line and not line.startswith(("@", "}", SIDE, SIDE_SHORT, STACK))]
    assert all(line.lstrip().startswith(dp._TAB) for line in rules), [
        line for line in rules if not line.lstrip().startswith(dp._TAB)]


def test_the_input_column_follows_the_row_and_no_window_media_query_decides_it():
    """B-14 (the UI sweep of 2026-11-22): the input column was 300, 320 or
    370 px by the window's width (two ``@media (min-width)`` queries), the
    fields one or two columns by a third (``max-width: 760px``); the Load and
    identity drawers were placed from that width. Now the column's width is
    a share of the page's row between a floor and a cap (`DX_IN_W`, on the
    row: the column's flex container and the drawers' containing block, so
    one width places all three); stacked (no wider than tall) the fields take
    the page's two columns. No window media query is left
    on the page. Top-K's box takes the shared number width (R-WIDTH's ``shep-w-num``: ten
    widths of "0" in its own type, `ch`, with its padding), the page's own box rule gone
    (LR4d: its fixed ``11ch + 16px`` ran past the window at 462 and 320 CSS px), and goes under
    its key where the options' line cannot hold both, by the options' own width (a container
    query, in rem: the reader's text size); its block (drawn as no box) clips nothing."""
    css = " ".join(dp.PAGE_CSS.split())
    assert "@media" not in css
    assert dp.DX_IN_W.startswith("clamp(") and "%" in dp.DX_IN_W
    assert f"{dp._TAB} #shep-dx {{ --dx-in-w: {dp.DX_IN_W}; position: relative; gap: 16px;" in css
    assert f"{dp._TAB} #shep-dx-input {{ flex: 0 0 var(--dx-in-w) !important;" in css
    assert "calc(var(--dx-in-w) + 16px)" in css and "100% - var(--dx-in-w)" in css
    # The fields' one-column query on the column's own width served stacked windows under the
    # display floor only (stacked at or above it the column is 1248 px or wider): retired. The
    # container queries are the options' own (LR4d) and the stacked fields' (LR4: one column where
    # two cannot each hold the options' line), each on a container's own width.
    assert css.count("@container") == 2 and not hasattr(dp, "DX_FIELDS_ONE_COLUMN")
    assert f"@container dx-fields (width < {dp.FIELDS_TWO_COLUMNS})" in css
    assert dp.OPTIONS_ONE_LINE.endswith("rem")
    assert (f"@container dx-options (width < {dp.OPTIONS_ONE_LINE}) {{ {dp._TAB} #dx_top_k label > input "
            "{ grid-column: 1 / -1; grid-row: 2; } }") in css
    assert f"{dp._TAB} .shep-dx-options {{ container: dx-options / inline-size; }}" in css
    assert "#dx_top_k input[type=number]" not in css and dp.W_NUM == "shep-w-num"
    # Its block draws no box, so it clips nothing (the shared walk's clipped rule reads it so:
    # the page set no overflow of its own for the checker's sake).
    assert re.search(re.escape(f"{dp._TAB} .shep-dx-options #dx_top_k,") + r"[^{]*\{ display: contents !important; \}", css)
    assert "#dx_top_k { overflow" not in css


def test_the_load_drawers_note_is_a_row_under_load_and_its_task_segment_stays_whole(monkeypatch):
    """P2 and the walk's drawer stops (the sweep's integration; the lanes' L4 d): in the Load
    drawer's foot, what Load does (`CHANGE_NOTE`, two sentences) stood beside Load (the layout
    rules' "beside" at 1850 x 960, 1366 x 768 and 960 x 1080); it is a row of its own under Load
    and Cancel, at the measure, as Models says it. The drawer's Task segment kept its labels
    whole by wrapping them, and at 390 x 844 left one alone on a line (3 + 1, "orphan"): it is
    a segment whose labels stay whole (`style.SEG_WHOLE`), one row or one label a line, by the
    layout pass's mark. The drawer is walked open at zero findings in every state
    (`test_webui_shell.py::test_every_page_of_every_state_has_no_layout_finding`)."""
    from src.webui.style import SEG_WHOLE, SHELL_CSS

    css = " ".join(dp.PAGE_CSS.split())
    # The note is the shared list's own (`task_view`'s ``note``, since PKUX-R2 of 2026-12-01), the
    # third line of the foot's grid, under Load's reason.
    assert (f"{dp._TAB} #shep-dx-change .shep-model-foot > #shep-models-clinical-note "
            "{ grid-area: 3 / 1 / 4 / -1; min-width: 0 !important; width: auto !important; }") in css
    assert f"{dp._TAB} #shep-models-clinical-note .shep-note {{ display: block; max-width: var(--shep-measure);" in css
    assert "#shep-dx-change-task .wrap { display: inline-flex !important; flex-wrap: wrap; }" not in css
    demo, _ctx = _build_tab(monkeypatch)
    (task,) = [b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "shep-dx-change-task"]
    assert {"shep-seg", SEG_WHOLE} <= set(task.elem_classes), task.elem_classes
    assert (".shep-seg[data-shep-narrow] .wrap { display: inline-flex !important; "
            "flex-direction: column !important;") in SHELL_CSS


def test_the_load_drawers_note_is_the_lists_view_note_and_no_block_of_its_own(monkeypatch):
    """PKUX-R2 (the review of wt/pk-ux, 2026-12-01): the drawer's note (`CHANGE_NOTE`) was a
    block of the drawer's foot (``#shep-dx-change-note``), drawn whatever the list said, so on
    a server with no usable GPU it still explained a Load dimmed beside "No usable GPU here".
    It is the shared list's view note now, as Models' is: the list's first view and every
    view the Task control sets carry it (`task_view`), and the list draws it by its one rule
    (`model_list.note_html`; drawn, `test_webui_model_list.py::
    test_the_drawers_note_is_the_lists_view_note_never_under_a_refused_load`). Fails on
    5a66600: the block of its own, a first view of None and views with no note."""
    demo, _ctx = _build_tab(monkeypatch)
    ids = [getattr(b, "elem_id", None) for b in demo.blocks.values()]
    assert "shep-dx-change-note" not in ids and "shep-models-clinical-note" in ids
    rows = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "shep-models-clinical-rows")
    (draw,) = [fn for fn in demo.fns.values() if fn.name == "_draw" and rows in fn.outputs]
    view = draw.inputs[3]
    assert isinstance(view, gr.State) and view.value == {"task": "all", "note": dp.CHANGE_NOTE}
    for _label, value in dp.TASK_VIEWS:
        assert dp.task_view(value) == {"task": value, "note": dp.CHANGE_NOTE}


def test_the_empty_results_say_what_to_do_without_a_place_the_layout_moves():
    """The empty results panel said "check the model in use on the left";
    below the side-by-side width the input column stands above the results,
    so a place word is wrong at some width. What to do names the control,
    not where it is drawn."""
    text = re.sub(r"<[^>]+>", " ", dp.empty_results_html())
    assert "check the model in use, then Run Diagnosis" in text
    assert not re.search(r"\b(left|right|above|below)\b", text)


def test_an_empty_regions_words_start_on_the_panels_edge_at_the_measure():
    """The independent check of the UI sweep (C5): the results' and the
    candidate details' empty states were centred line by line, so at every
    size their wrapped lines ("…check the model in use, then / Run
    Diagnosis.") stood at ragged centres. Their lines start on one edge, the
    panel's content edge under its heading (the skill's §2, the text brief's
    §4: empty text starts at the column's one x), at the measure: neither
    centred lines nor a centred box (a box centred in the region, its first
    fix, stood 28-35 px off the heading at 1280-1366 and 8 px off at 390, the
    layout walks' edge findings, which hold it at zero)."""
    rule = re.search(r"\.shep-dx-empty \{\{?([^}]*)\}", dp.PAGE_CSS).group(1)
    assert "text-align: start" in rule and "center" not in rule
    assert "margin" not in rule and "fit-content" not in rule
    assert re.search(r"padding: \S+ 0;", rule), rule
    assert "var(--shep-measure)" in rule
    for html in (dp.empty_results_html(), dp.details_empty_html()):
        assert html.startswith('<div class="shep-dx-empty">')


#: B-14 at each stop of the walk: the input column, the panel beside it and
#: its minimum, Top-K's box in widths of its own "0", the fields region and
#: Run, the fields' grid columns, and the Load drawer when it is open.
_COLUMN_JS = r"""() => {
  const q = (s) => document.querySelector(s);
  const box = (e) => (e && e.getClientRects().length ? e.getBoundingClientRect() : null);
  const k = q('#dx_top_k input'), ks = getComputedStyle(k);
  const c = document.createElement('canvas').getContext('2d');
  c.font = `${ks.fontWeight} ${ks.fontSize} ${ks.fontFamily}`;
  const input = box(q('#shep-dx-input')), change = box(q('#shep-dx-change')), run = box(q('#shep-dx-run-btn'));
  const fields = q('#shep-dx-fields');
  return { layout: document.documentElement.getAttribute('data-shep-layout'),
           input: input && [input.left, input.right, input.width],
           min: parseFloat(getComputedStyle(q('#shep-dx-input')).getPropertyValue('--shep-panel-min')) || 0,
           gap: parseFloat(getComputedStyle(q('#shep-dx')).columnGap) || 0,
           results: box(q('#shep-dx-results')) && box(q('#shep-dx-results')).left,
           change: change && change.left,
           zeros: (k.getBoundingClientRect().width - parseFloat(ks.paddingLeft) - parseFloat(ks.paddingRight))
             / c.measureText('0').width,
           fields: { h: fields.clientHeight, content: fields.scrollHeight },
           run: run && run.top >= 0 && run.bottom <= innerHeight,
           columns: getComputedStyle(q('.shep-dx-fields')).gridTemplateColumns.split(' ').filter(Boolean).length };
}"""


def test_in_a_browser_the_input_column_follows_the_row_and_top_k_holds_its_value(monkeypatch,
                                                                                tmp_path):
    """B-14 and the first-use walk's findings (the UI sweep of 2026-11-22) as
    the dashboard draws them, nothing served, an operator: at every walked
    window Top-K holds at least ten widths of its own "0" and no control of
    the page is cut, overlapped or squeezed (the layout rules' gate; a control
    centred in a tall row, beside, orphan and edge are visual review since
    LR1a, reported and never failed); side by side the input column is never under its panel
    minimum, grows with the row (wider at 1550 than at 1366 than at 1280,
    which a window media query held at one width), Run Diagnosis is in view
    and the fields region holds the rest (the one scroll region); the Load
    drawer starts where the column's row gap ends; stacked, the fields take
    two columns in a wide column and one in a narrow one. Fails on 8e4c7b6
    (Top-K 6.2 "0", cut by its block; the column 300 px at 1280 to 1550).
    The sweep's L7 check (D2, D7): at the owner's windows the fields, the
    page's task before a result, are whole (Explanations was under the
    region's edge at 1550 x 830 while the two panels beside held one sentence
    each): the column takes about a third of the row."""
    from src.utils.version_checker import NOTICE
    from src.webui import app, shell
    from src.webui.app import mount_options
    from tests.fixtures.browser import layout_problems, node_with_playwright, walk_ui
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    monkeypatch.setattr(app, "probe_runtime", lambda: {"status": NOTICE, "issues": []})
    monkeypatch.setattr(app, "format_runtime_line", lambda report=None: "Python 3.12 · torch 2.10.0")
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (
        {"initialized": False, **_NOT_LOADED, "not_serving": {
            "state": "not_loaded", "lead": "Nothing has been loaded since the service started",
            "at": None, "model_sha12": None}}, None))
    with gr.Blocks(analytics_enabled=False, fill_width=True) as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
        shell.plain_html(app._runtime_footer(), elem_id="runtime_footer")
    load = {"click": "#shep-dx-change-btn", "shown": "#shep-dx-change",
            "close": "#shep-dx-change-close button"}
    sizes = ([1850, 960], [1550, 830], [1366, 768], [1280, 720], [1280, 1280])
    stops = [{"size": size, "page": "clinical", "focus": False} for size in sizes]
    stops += [{"size": [1366, 768], "page": "clinical", "focus": False, "open": load}]
    with served(demo, **mount_options()) as base:
        seen = walk_ui(base[:-len("gradio_api")], tmp_path, stops, extra_js=_COLUMN_JS)
    rules = ("beside", "narrow-box", "overlap", "orphan", "centred", "clipped", "edge")
    assert layout_problems([s for s in seen if not s.get("open")], rules=rules) == []
    at = {s["size"]: s["extra"] for s in seen if not s.get("open")}
    for size, got in at.items():
        assert got["zeros"] >= 10, (size, got)
    side = {size: got for size, got in at.items() if got["layout"] == "side"}
    assert {"1850x960", "1550x830", "1366x768", "1280x720"} <= set(side), at
    for size, got in side.items():
        assert got["input"][2] >= got["min"] - 0.5, (size, got)
        assert got["run"], (size, got)
        assert got["fields"]["h"] > 0, (size, got)
        assert abs(got["results"] - (got["input"][1] + got["gap"])) <= 1, (size, got)
    for size in ("1850x960", "1550x830"):
        assert side[size]["fields"]["content"] <= side[size]["fields"]["h"] + 1, (size, side[size])
    widths = [side[size]["input"][2] for size in ("1280x720", "1366x768", "1550x830")]
    assert widths == sorted(widths) and widths[0] < widths[-1], widths
    opened = next(s["extra"] for s in seen if s.get("open"))
    assert abs(opened["change"] - (opened["input"][1] + opened["gap"])) <= 1, opened
    assert at["1280x1280"]["layout"] == "stack" and at["1280x1280"]["columns"] == 2, at["1280x1280"]


#: **What the input column holds, read at a stop** (LR4d): how far each of its boxes' content runs
#: past its own width (the column's body, the fields region, the Model-in-use card; 0 or less where
#: it fits), and whether Run Diagnosis, brought into view, lies inside the window and inside every
#: box that clips or scrolls it (its geometry: a stand-in cover is drawn over it while it is dimmed,
#: so the browser's hit test finds the cover).
_INPUTS_JS = r"""() => {
  const q = (s) => document.querySelector(s);
  const over = (s) => { const e = q(s); return e && e.getClientRects().length ? e.scrollWidth - e.clientWidth : null; };
  const run = q('#shep-dx-run-btn');
  let reached = false;
  if (run) {
    run.scrollIntoView({ block: 'nearest' });
    const r = run.getBoundingClientRect();
    reached = r.width > 0 && r.top >= 0 && r.bottom <= innerHeight && r.left >= 0 && r.right <= innerWidth;
    for (let a = run.parentElement; a && a !== document.body; a = a.parentElement) {
      const s = getComputedStyle(a);
      if (s.overflowX === 'visible' && s.overflowY === 'visible') { continue; }
      const b = a.getBoundingClientRect();
      if (r.top < b.top - 1 || r.bottom > b.bottom + 1 || r.left < b.left - 1 || r.right > b.right + 1) { reached = false; }
    }
  }
  return { layout: document.documentElement.getAttribute('data-shep-layout'),
           root: getComputedStyle(document.documentElement).fontSize,
           over: { body: over('#shep-dx-input-bd'), fields: over('#shep-dx-fields'), card: over('#shep-dx-card') },
           reached };
}"""


def test_under_200_percent_text_the_inputs_keep_their_width_and_run_diagnosis_is_reached(tmp_path):
    """**DR-2** (the design review of LR2, 2026-12-08; WCAG 1.4.4; LR4d). Under the browser's
    doubled text at 1280 x 720 Diagnosis stayed side by side in three columns: its panel minimums
    were px, so the shell's side-by-side test (`sideFits`) never saw them grow with the text; the
    Patient phenotypes column held its fields as a sliver with its words run past its edge, the
    model line cut at the column's right and a second region scrolling inside the first. In a real
    browser at first use (`browser.walk_state`), the browser's own text setting doubled
    (`conditions`' ``text-200``, read back as applied): no box of the input column holds content
    wider than itself, Run Diagnosis brought into view lies in the window and in every box around
    it, and nothing of the page is cut, squeezed under its floor, out of reach or drawn over
    another control, with one scroll region an area (the gate's rules). Relations only: no
    arrangement, column count or width is asserted."""
    from tests.fixtures import conditions as cf
    from tests.fixtures.browser import (
        layout_problems,
        node_with_playwright,
        ui_findings,
        walk_state,
    )

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    cond = cf.BY_NAME["text-200"]
    stops = cf.stops(cond, "clinical", windows=((1280, 720),), focus=False, toggles=False)
    seen = walk_state("first_use", tmp_path, stops, condition=cf.walk_options(cond),
                      footer=cond.footer, extra_js=_INPUTS_JS)
    assert cf.condition_problems(seen) == []
    got = seen[0]["extra"]
    assert all(v is not None and v <= 0 for v in got["over"].values()), got
    assert got["reached"], got
    found = [f["line"] for f in ui_findings(seen, rules=("page-sideways", "region-nested", "regions-per-area"))]
    found += layout_problems(seen, rules=("in-view", "clipped", "narrow-box", "overlap", "reach"))
    assert found == [], "\n".join(found)


def test_top_k_keeps_its_box_whole_in_view_at_the_reflow_and_phone_widths(tmp_path):
    """**Diagnosis' Top-K** (lane G's review of LR2g; LR4d). Its own field box, a fixed
    ``11ch + 16px`` beside its key in the options' grid, ran past the window at 462 and 320 CSS
    px (20 and 91 px), the page scrolling sideways to it. On the shared number width (R-WIDTH's
    ``shep-w-num``), its box going under its key where the options' line cannot hold both. In a
    real browser at first use: a phone (320 x 568) and the reflow's two windows (400 % of 1850 x
    960 and of 1280 x 720, 462 x 240 and 320 x 180, an equivalent window): the page never scrolls
    sideways, nothing is out of view where no scroll reaches or cut by a box, and no text box
    holds fewer than ten of its own "0" (the gate's rules: never squeezed instead)."""
    from tests.fixtures import conditions as cf
    from tests.fixtures.browser import (
        layout_problems,
        node_with_playwright,
        ui_findings,
        walk_state,
    )

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    seen = []
    for name, windows in (("baseline", ((320, 568),)), ("reflow-320", ((1850, 960), (1280, 720)))):
        cond = cf.BY_NAME[name]
        stops = cf.stops(cond, "clinical", windows=windows, focus=False, relations=False, toggles=False)
        seen += walk_state("first_use", tmp_path / name, stops, condition=cf.walk_options(cond),
                           footer=cond.footer)
    assert cf.condition_problems(seen) == []
    found = [f["line"] for f in ui_findings(seen, rules=("page-sideways",))]
    found += layout_problems(seen, rules=("in-view", "clipped", "narrow-box"))
    assert found == [], "\n".join(found)


def test_the_cards_details_and_the_notices_link_are_each_a_whole_pointer_target(tmp_path):
    """**T4, Diagnosis' part** (LR1's findings; LR4d). At first use the Model-in-use card says
    why nothing is loaded with the shared notice: its next step, a link ("Choose one in Settings ›
    Data locations"), and the "Details ›" that closes it. Where "Details ›" stood on a line of its
    own its box was 51 x 18 px and its 24 px circle met the link above it (WCAG 2.5.8): the
    shared notice drew both inline at the words' line height. Both now keep the shared pointer
    target (a line of 1.5rem, never under 24 px), as a disclosure's summary and a phrase do. In a
    real browser at first use, at the display floor and the short window: no pointer target of
    the page under 24 x 24 px meets another (the gate's ``target-size``)."""
    from tests.fixtures import conditions as cf
    from tests.fixtures.browser import layout_problems, node_with_playwright, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    cond = cf.BASELINE
    stops = cf.stops(cond, "clinical", windows=((1280, 720), (1280, 640)), focus=False, toggles=False)
    seen = walk_state("first_use", tmp_path, stops, condition=cf.walk_options(cond), footer=cond.footer)
    assert cf.condition_problems(seen) == []
    assert layout_problems(seen, rules=("target-size",)) == []


def test_the_page_css_hides_a_view_by_its_class_and_keeps_the_confirmation_in_view():
    """The views are hidden by `VIEW_OFF` (never ``visible``), so the page's
    stylesheet must hide that class. Seen in review: the Load confirmation's
    from → to rows and its warning sentence scrolled out of view at 1707x870,
    1440x900 and 1536x760 (checked in a browser at the wide sizes); while the
    confirmation box is mounted the list's footer is hidden and the list gives
    up its height to it (all of it in a short window, `style.SIDE_SHORT`,
    under 900 px: decided there, not at the 820 px it had before the one
    layout decision, as from 820 to 899 px the rows' share held no whole
    row: 68, 108 and 128 px with the demo's rows at 1600 x 820, 1600 x 860
    and 1850 x 880)."""
    from src.webui.style import SIDE_SHORT
    from tests.unit.test_webui_shell import blocks, side

    css = " ".join(dp.PAGE_CSS.split())
    assert f"{dp._TAB} .{dp.VIEW_OFF} {{ display: none !important; }}" in css
    confirming = f"{dp._TAB} #shep-dx-change .shep-model-list:has(.shep-model-confirm-box)"
    assert f"{confirming} > .shep-model-foot {{ display: none !important; }}" in css
    assert f"{confirming} > .shep-model-body {{ min-height: 0 !important; }}" in side(css)
    assert f"{confirming} > .shep-model-body {{ display: none !important; }}" in blocks(css, SIDE_SHORT)


def test_the_stop_questions_buttons_keep_their_words_width():
    """B4 browser check at 1850x960: Gradio gives a scale-0 button a 0% flex
    basis, so the stop question's two buttons were 12 px wide, "Keep serving"
    drawn over "Stop inference now", and a click on one hit the other. Each
    keeps its words' width."""
    css = " ".join(dp.PAGE_CSS.split())
    assert (f"{dp._TAB} .shep-dx-stop-row > button "
            "{ flex: 0 0 auto !important; width: auto !important; }") in css


def test_the_fields_scroll_above_the_card_and_run_row_whose_foot_never_covers_them():
    """R-25 (and the K6 closing smoke before it, 1536x760): the Model-in-use
    card and Run were sticky at the bottom of the input column's scroll
    region, so once the HPO box held 6 lines or more its caret line was under
    them, scroll padding or not (the browser brings the caret into view, then
    Gradio grows the box a line under it). Side by side the fields are the
    column's one scroll region and the card and Run its foot, in flow under
    them, nothing sticky; every scroll region keeps a line's room under what
    it brings into view (`style.py`). The sticky block's room script is gone
    with the sticky block. R-24: every label and control starts at the
    panel's one inner edge (no side padding on the fields), and Options is a
    key/ⓘ/control grid with no box of its own. What the browser draws is
    `test_the_hpo_caret_stays_in_view_and_the_input_column_has_one_left_edge`.
    OPS-FIX-N1: the region names a floor (`FIELDS_FLOOR`, the HPO field
    whole, in `style.FOLD_FLOOR`) and is the region the card folds for
    (`style.FOLD_ROOM`); in a short window the card folds first
    (`test_a_short_window_folds_the_cards_identity_and_keeps_every_input_usable`).
    The floor is not a CSS minimum: its minimum height stays 0, so where the
    card has nothing more to fold the region takes what is left and stays the
    one scroll region
    (`test_a_card_with_nothing_more_to_fold_leaves_one_scroll_region_and_run_in_view`)."""
    from src.webui import style
    from tests.unit.test_webui_shell import side

    css = " ".join(dp.PAGE_CSS.split())
    assert (f"{dp._TAB} #shep-dx-input-bd > #shep-dx-fields {{ flex: 0 1 auto !important; "
            f"min-height: 0; {style.FOLD_FLOOR}: {dp.FIELDS_FLOOR}px; overflow: auto;") in side(css)
    assert "position: sticky" not in css and "--shep-dx-sticky-h" not in css
    assert not hasattr(dp, "STICKY_JS") and not hasattr(style, "sticky_room_js")
    # Every scroll region, a page's own tab region side by side included
    # (Settings at 1366 x 620, commit 7bdffd1).
    assert ("html, .shep-panel *, #shep-nav > .tabitem, #shep-research-nav > .tabitem { "
            "scroll-padding-bottom: var(--shep-caret-room); }") in " ".join(style.SHELL_CSS.split())
    assert f"{dp._TAB} #shep-dx-fields .block.padded {{ padding: 6px 0 !important; }}" in css
    options = css[css.index(f"{dp._TAB} .shep-dx-options {{"):]
    options = options[:options.index("}")]
    assert "display: grid !important" in options and "border" not in options and "background" not in options


#: R-25 and R-24 in a browser at 1536 x 760, a disease model served (a
#: stand-in status: its card as tall as the real one): twelve lines typed into
#: the HPO box, what `elementsFromPoint` finds on the caret's line after each;
#: then the input column's left edges and the Options grid's columns.
_CARET_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1536, height: 760 } })).newPage();
  await page.goto(process.argv[2], { waitUntil: 'load' });
  const box = '#dx_hpo_terms textarea';
  await page.waitForSelector(box, { state: 'visible', timeout: 30000 });
  await page.waitForFunction(() => /Disease task model/.test(document.querySelector('#shep-dx-card').textContent),
                             null, { timeout: 30000 });
  await page.click(box);
  const lines = [];
  for (let i = 1; i <= 12; i++) {
    await page.keyboard.type(`HP:00012${String(i).padStart(2, '0')}`);
    if (i < 12) { await page.keyboard.press('Enter'); }
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    lines.push(await page.evaluate((s) => {
      const ta = document.querySelector(s), st = getComputedStyle(ta), r = ta.getBoundingClientRect();
      const y = r.bottom - parseFloat(st.paddingBottom) - (parseFloat(st.lineHeight) || 21) / 2
        - (ta.scrollHeight - ta.clientHeight - ta.scrollTop);
      const top = document.elementsFromPoint(r.left + 20, y)[0];
      return top === ta ? 'box' : ((top.closest('[id]') || top).id || top.tagName);
    }, box));
  }
  const edges = await page.evaluate(() => {
    const x = (s) => Math.round(document.querySelector(s).getBoundingClientRect().left);
    const o = getComputedStyle(document.querySelector('.shep-dx-options'));
    return { hpo: [x('#dx_hpo_terms [data-testid="block-info"]'), x('#dx_hpo_terms textarea')],
             patient: [x('#dx_patient_id [data-testid="block-info"]'), x('#dx_patient_id input')],
             options: x('.shep-dx-opt'), topk: [x('#dx_top_k [data-testid="block-info"]'), x('#dx_top_k input')],
             expl: [x('#dx_explanations label > span'), x('#dx_explanations input')],
             card: x('.shep-dx-card-title'), run: x('#shep-dx-run-btn'),
             box: { background: o.backgroundColor, border: o.borderTopWidth } };
  });
  console.log(JSON.stringify({ lines, edges }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_hpo_caret_stays_in_view_and_the_input_column_has_one_left_edge(monkeypatch, tmp_path):
    """R-25 and R-24 as drawn (Node and Playwright, skipped without): at
    1536 x 760 with a disease model served, the caret's line is the HPO box's
    own after every one of twelve typed lines (it was the card's from the
    sixth on); every label and control of the input column starts at one
    left edge, Options draws no box, and Top-K's and Explanations' keys and
    controls share two columns."""
    from src.webui import shell
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    status = _status_serving(_task_identity("disease_task"))
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (status, None))
    monkeypatch.setattr(dp.card, "served_facts", lambda s, **k: {
        "key": dp.card.served_key(s), "operator": True, "workspaces": [], "serving": None,
        "item": None, "item_problem": None, "recorded": None, "trained": None,
        "cohorts": None})
    with gr.Blocks() as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
    from src.webui.app import mount_options

    with served(demo, **mount_options()) as base:
        seen = run_node(_CARET_JS, tmp_path, base[:-len("gradio_api")])
    assert seen["lines"] == ["box"] * 12, seen["lines"]
    edges = seen["edges"]
    edge = edges["hpo"][0]
    assert {edges["hpo"][1], *edges["patient"], edges["options"], edges["topk"][0],
            edges["expl"][0], edges["card"], edges["run"]} == {edge}, edges
    assert edges["topk"][1] == edges["expl"][1] > edge, edges
    assert edges["box"] == {"background": "rgba(0, 0, 0, 0)", "border": "0px"}, edges


#: OPS-FIX-N1 at each stop of the shared walk (`browser.walk_ui`'s ``extra``):
#: the input column's room (its content box; its height and its content's,
#: to see that it holds them), the fields region (its height,
#: its content and its floor, `style.FOLD_FLOOR`), the room the HPO
#: field takes from the region's top (its label, info line and box: the first
#: input whole), the foot under
#: the fields (the card and Run) as drawn and with the card whole (the card's
#: fold, `style.FOLDED_ATTR`, taken off for the measure alone and put back), what
#: the card shows, each action at its centre (`elementsFromPoint`), the
#: footer's warning lines; then each of the served task's inputs focused in
#: turn, its centre's topmost element; and the identity drawer's words when
#: it is open.
_SHORT_JS = r"""async () => {
  const q = (s) => document.querySelector(s);
  const drawn = (e) => !!e && e.getClientRects().length > 0;
  const at = (s) => {
    const e = q(s);
    if (!drawn(e)) { return null; }
    const b = e.getBoundingClientRect(), t = document.elementsFromPoint(b.left + b.width / 2, b.top + b.height / 2)[0];
    return { inView: b.top >= 0 && b.bottom <= innerHeight && b.left >= 0 && b.right <= innerWidth,
             hit: !!t && (t === e || e.contains(t)), on: t ? ((t.closest('[id]') || t).id || t.tagName) : null };
  };
  const lines = (e) => {
    if (!drawn(e)) { return 0; }
    const range = document.createRange();
    range.selectNodeContents(e);
    return new Set([...range.getClientRects()].filter((r) => r.width > 0).map((r) => Math.round(r.top))).size;
  };
  const column = q('#shep-dx-input-bd'), fields = q('#shep-dx-fields'), card = q('#shep-dx-card');
  const foot = q('#shep-dx-sticky'), cs = getComputedStyle(column);
  const folded = card.hasAttribute('data-shep-folded');
  if (folded) { card.removeAttribute('data-shep-folded'); }
  const whole = foot.getBoundingClientRect().height;
  if (folded) { card.setAttribute('data-shep-folded', ''); }
  const shown = (s) => [...card.querySelectorAll(s)].some(drawn);
  const out = {
    layout: document.documentElement.getAttribute('data-shep-layout'),
    space: column.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom),
    column: { h: column.clientHeight, content: column.scrollHeight },
    fields: { h: fields.clientHeight, content: fields.scrollHeight,
              floor: parseFloat(getComputedStyle(fields).getPropertyValue('__FOLD_FLOOR__')) || 0 },
    hpo: q('#dx_hpo_terms textarea').getBoundingClientRect().bottom - fields.getBoundingClientRect().top
      + fields.scrollTop, foot: foot.getBoundingClientRect().height, whole, folded,
    card: { h: card.getBoundingClientRect().height, name: shown('.shep-dx-name'),
            serving: shown('.shep-dx-serving'), sub: shown('.shep-dx-sub'),
            subLines: lines(card.querySelector('.shep-dx-sub')),
            fingerprint: shown('code.shep-fpv'), trained: shown('.shep-trained'),
            recorded: shown('.shep-dx-tests'), synthetic: card.innerText.includes('synthetic data') },
    actions: { run: at('#shep-dx-run-btn'), details: at('#shep-dx-details-btn'),
               change: at('#shep-dx-change-btn'), stop: at('#shep-dx-stop-btn') },
    footer: lines(q('.shep-rt')),
    inputs: {},
    identity: drawn(q('#shep-dx-identity')) ? q('#shep-dx-identity').innerText : null,
  };
  if (!out.identity) {
    for (const s of ['#dx_hpo_terms textarea', '#dx_candidate_genes textarea', '#dx_reference_cohort input',
                     '#dx_patient_id input', '#dx_top_k input']) {
      const e = q(s);
      if (!drawn(e)) { continue; }
      e.focus();
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const b = e.getBoundingClientRect(), t = document.elementsFromPoint(b.left + b.width / 2, b.top + b.height / 2)[0];
      out.inputs[s] = t === e || e.contains(t) ? 'itself' : ((t && (t.closest('[id]') || t).id) || 'nothing');
      e.blur();
    }
    fields.scrollTop = 0;
  }
  return out;
}""".replace("__FOLD_FLOOR__", dp.FOLD_FLOOR)

#: The windows of the walk: the owner's, then shrunk to the short laptops and
#: enlarged again through 1536 x 760 back to the owner's.
_SHORT_SIZES = ((1850, 960), (1280, 720), (1366, 768), (1536, 760), (1850, 960))

def _two_warnings() -> dict:
    """Two environment warnings in the footer, the recheck's CPU run's (CUDA and cuVS), as the
    probe reports them since LR2e (`version_checker.probe_runtime`: ``issue_parts``, ``issues``
    built from them): no CUDA device limits GPU training, so its consequence keeps a line; cuVS
    without cupy limits nothing here and is the summary line, its words under Details ›. Two
    lines, as the footer draws them (the recheck of the LR2 roots lane, NEW-1: the walks read a
    ``.shep-st-w`` that LR2e's footer no longer draws, and stood the probe in with the shape
    before it)."""
    from src.utils.version_checker import NOTICE, UNAVAILABLE, Issue

    issues = [
        Issue("cuda", UNAVAILABLE, True, "GPU training",
              "No CUDA device visible: GPU training is unavailable.",
              "torch is built for CUDA 13.0.", "Check the driver and CUDA libraries."),
        Issue("cupy", UNAVAILABLE, False, "the GPU vector backend",
              "The GPU vector backend cannot be constructed: cuVS is installed but cupy is "
              "missing.", "Voyager on the CPU is unaffected.")]
    return {"status": NOTICE, "issues": [i.said() for i in issues],
            "issue_parts": [{**i._asdict(), "details": list(i.details)} for i in issues]}


def test_a_short_window_folds_the_cards_identity_and_keeps_every_input_usable(monkeypatch,
                                                                             tmp_path):
    """OPS-FIX-N1 (the recheck of d4209c4, option b): at 1280 x 600 with a
    model loaded and two environment warning lines, the fields region was
    8 px of its 423 px (28 at 1366 x 620): the card (327 px) and Run never gave way,
    the region had no floor, and with two warning lines the focused HPO box's
    centre was under the card's header. In a real browser (Node and
    Playwright, skipped without), the page served whole with a model of each
    task loaded (a stand-in status with the card's every line: its run, the
    trained-on dataset, the recorded results, the synthetic chip) and the
    footer's two warning lines, through 1850 x 960, the display floor's
    1280 x 720, 1366 x 768, 1536 x 760 and back to 1850 x 960 (it was found at
    1280 x 600, below the floor, which is drawn as at it):

    - the fields region keeps at least the HPO field whole (its label, info
      line and box), or all its fields when they need less, and its floor
      holds that field; where they need more it is the one region that
      scrolls (the shared check: one scroll region per area);
    - the card folds its long identity (the fingerprint, the trained-on data,
      the recorded results) exactly where the whole card would leave the
      fields under their floor, measured, and keeps the task's model name,
      its run (its count of lines reported for visual review, never failed:
      LR-S2's test rule, 2026-12-08), the serving state, the synthetic chip, Details,
      Change model… and Stop inference; Run Diagnosis and every action are in
      view with nothing over them; over the walk the card is drawn whole and
      folded, and back at 1850 x 960 it is as it was;
    - every input of the served task (disease: HPO; gene: HPO and genes;
      patients-like-me: HPO and the reference cohort; Patient ID and Top-K),
      focused, is the topmost element at its centre, and the shared check's
      keyboard walk finds no control covered;
    - the warnings stay on screen (two lines), and Details opens the
      identity drawer with the whole identity: the fingerprint and the data.
    Fails on d4209c4 (the fields region 8 px at 1280 x 600, the HPO box under
    the card's header)."""
    from src.webui import app, shell
    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, ui_problems, walk_ui
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    monkeypatch.setattr(app, "probe_runtime", _two_warnings)
    monkeypatch.setattr(app, "format_runtime_line", lambda report=None: "Python 3.12 · torch 2.10.0")
    identities = {"disease": _served_identity(), "gene": _task_identity("gene_task"),
                  "patients_like_me": _task_identity("patients_like_me")}
    shown = {"task": "disease"}
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (
        {**_status_serving(identities[shown["task"]]),
         "checkpoint_meta": {"epoch": 0, "completed_epochs": 1}}, None))
    trained = _digest("dataset")
    monkeypatch.setattr(dp.card, "served_facts", lambda s, **k: {
        "key": dp.card.served_key(s), "operator": True, "serving": "demo",
        "workspaces": [{"name": "demo", "dataset_fingerprint": trained}],
        "item": {"architecture": "gatv2", "run": f"20261002-000000_{shown['task']}_bbbbbb",
                 "completed_epochs": 1, "sha256": CHECKPOINT_SHA},
        "item_problem": None, "recorded": {"state": "none"},
        "trained": {"state": "read", "fingerprint": trained, "problem": None},
        "cohorts": _cohorts(_version("cohort-a"))})
    # Built as the dashboard is (`app.create_gradio_app`): the full width, the runtime footer.
    with gr.Blocks(analytics_enabled=False, fill_width=True) as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
        shell.plain_html(app._runtime_footer(), elem_id="runtime_footer")
    details = {"click": "#shep-dx-details-btn", "shown": "#shep-dx-identity",
               "close": "#shep-dx-identity-close button"}
    walks = {}
    with served(demo, **mount_options()) as base:
        for task, sizes in (("disease", _SHORT_SIZES), ("gene", _SHORT_SIZES[:3]),
                            ("patients_like_me", _SHORT_SIZES[:3])):
            shown["task"] = task
            stops = [{"size": list(size), "page": "clinical"} for size in sizes]
            if task == "disease":
                stops.append({"size": [1280, 720], "page": "clinical", "open": details})
            (tmp_path / task / "shots").mkdir(parents=True)
            walks[task] = walk_ui(base[:-len("gradio_api")], tmp_path / task, stops,
                                  extra_js=_SHORT_JS, shots=tmp_path / task / "shots")
    inputs = {"disease": {"#dx_hpo_terms textarea"},
              "gene": {"#dx_hpo_terms textarea", "#dx_candidate_genes textarea"},
              "patients_like_me": {"#dx_hpo_terms textarea", "#dx_reference_cohort input"}}
    forms = set()
    for task, seen in walks.items():
        assert ui_problems(seen) == [], (task, ui_problems(seen))
        for stop in (s for s in seen if not s.get("open")):
            where, got = (task, stop["size"]), stop["extra"]
            # The warnings on screen: two lines at the short laptops' widths, as on the reviewer's.
            assert got["layout"] == "side", (where, got)
            assert got["footer"] >= (2 if stop["size"] in ("1280x720", "1366x768") else 1), (where, got)
            fields = got["fields"]
            # A usable height: the HPO field whole, or every field when they need less.
            assert fields["h"] + 0.5 >= min(got["hpo"], fields["content"]), (where, got)
            assert fields["floor"] + 0.5 >= got["hpo"], (where, got)
            # Folded exactly where the whole card leaves the fields under their floor.
            need = got["whole"] + min(fields["floor"], fields["content"])
            assert got["folded"] == (need > got["space"] + 0.5), (where, got)
            forms.add(got["folded"])
            card = got["card"]
            assert card["name"] and card["serving"] and card["sub"], (where, card)
            assert card["synthetic"] == (task == "disease"), (where, card)
            identity = not got["folded"]
            assert card["fingerprint"] == card["trained"] == card["recorded"] == identity, (where, card)
            if got["folded"] and card["subLines"] != 1:
                # The folded card's line count is its look (LR-S2's test rule): reported for visual
                # review, never failed; the inputs' room above is what the fold protects.
                from tests.fixtures.review import visual_review

                visual_review("shape-pin", f"Diagnosis' folded card at {where}",
                              [f"its sub line takes {card['subLines']} lines"])
            for name, action in got["actions"].items():
                assert action and action["inView"] and action["hit"], (where, name, action)
            assert inputs[task] <= set(got["inputs"]), (where, got["inputs"])
            assert set(got["inputs"].values()) == {"itself"}, (where, got["inputs"])
    assert forms == {True, False}, forms
    disease = walks["disease"]
    first, last = disease[0]["extra"], disease[len(_SHORT_SIZES) - 1]["extra"]
    assert first == last, (first, last)
    identity = disease[-1]["extra"]["identity"]
    # The whole identity one click away: the full fingerprint and the trained-on data.
    assert identity and CHECKPOINT_SHA in identity and trained in identity, identity


#: A frozen backbone's weight transfer (the served item's and the status's):
#: the card's run line names it, a taller card than a full child's.
_FROZEN = {"parts": {"input": "frozen", "encoder": "frozen", "lp_head": "frozen",
                     "task_head": "trainable"}}


def test_a_card_with_nothing_more_to_fold_leaves_one_scroll_region_and_run_in_view(monkeypatch,
                                                                                   tmp_path):
    """The review of OPS-FIX-N1's first version (90c375e): the fields'
    floor was a CSS minimum height, kept even where the card had nothing
    (more) to fold, so with the footer's two warning lines the input column
    overflowed: a second scroll region around the fields, and Run Diagnosis
    and its reason line out of view. With no model loaded (an operator, and
    a read-only viewer) at the display floor's 1280 x 720 and at 1366 x 768
    (the short windows it was found at, 1280 x 600 and 1366 x 620, are below
    the floor and drawn as at it), and for a read-only
    viewer with a patients-like-me child on a frozen backbone loaded (its
    reason line and its run line keep even the folded card tall), the floor
    is the fold's measure only (`style.FOLD_FLOOR`): in a real browser (Node
    and Playwright, skipped without) the input column holds what it holds,
    the fields take what is left and are its one scroll region (the shared
    check), Run Diagnosis is in view (with a model loaded, the topmost
    element at its centre), and every input focused is the topmost element
    at its centre. Fails on 90c375e (with no model at 1280 x 600 the card and
    Run took 296 px and the fields' floor 166 px of a 385 px column: the
    fields in a second scroll region)."""
    from src.webui import app, shell
    from src.webui.app import mount_options
    from tests.fixtures.browser import READ_ONLY_HEADERS, node_with_playwright, ui_problems, walk_ui
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    monkeypatch.setattr(app, "probe_runtime", _two_warnings)
    monkeypatch.setattr(app, "format_runtime_line", lambda report=None: "Python 3.12 · torch 2.10.0")
    state = {"loaded": False, "operator": True}
    identity = _task_identity("patients_like_me")

    def status(*a, **k):
        if not state["loaded"]:
            return {"initialized": False, **_NOT_LOADED, "not_serving": {
                "state": "not_loaded", "lead": "Nothing has been loaded since the service started",
                "at": None, "model_sha12": None}}, None
        return {**_status_serving(identity), "weight_transfer": _FROZEN,
                "checkpoint_meta": {"epoch": 0, "completed_epochs": 1}}, None

    monkeypatch.setattr(dp.card, "read_status_within", status)
    trained = _digest("dataset")
    monkeypatch.setattr(dp.card, "served_facts", lambda s, **k: {
        "key": dp.card.served_key(s), "operator": state["operator"], "serving": "demo",
        "workspaces": [{"name": "demo", "dataset_fingerprint": trained}],
        "item": {"architecture": "gatv2", "run": "20261002-000000_patients_like_me_bbbbbb",
                 "completed_epochs": 1, "sha256": CHECKPOINT_SHA, "weight_transfer": _FROZEN},
        "item_problem": None, "recorded": {"state": "none"},
        "trained": {"state": "read", "fingerprint": trained, "problem": None},
        "cohorts": _cohorts(_version("cohort-a"))})
    with gr.Blocks(analytics_enabled=False, fill_width=True) as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
        shell.plain_html(app._runtime_footer(), elem_id="runtime_footer")
    stops = [{"size": [1280, 720], "page": "clinical"}, {"size": [1366, 768], "page": "clinical"}]
    walks = {}
    with served(demo, **mount_options()) as base:
        for name, loaded, operator in (("no model", False, True), ("no model, read-only", False, False),
                                       ("frozen, read-only", True, False)):
            state.update(loaded=loaded, operator=operator)
            (tmp_path / name).mkdir()
            walks[name] = walk_ui(base[:-len("gradio_api")], tmp_path / name, stops,
                                  extra_js=_SHORT_JS, headers=None if operator else READ_ONLY_HEADERS)
    for name, seen in walks.items():
        assert ui_problems(seen) == [], (name, ui_problems(seen))
        for stop in seen:
            where, got = (name, stop["size"]), stop["extra"]
            assert got["layout"] == "side" and got["footer"] >= 2, (where, got)
            # The column holds what it holds: the fields take what is left, Run in its foot.
            assert got["column"]["content"] <= got["column"]["h"] + 0.5, (where, got["column"])
            assert 0 < got["fields"]["h"] < got["fields"]["content"], (where, got["fields"])
            run = got["actions"]["run"]
            assert run and run["inView"], (where, run)
            if name.startswith("frozen"):
                assert run["hit"], (where, run)
                assert got["folded"] and got["card"]["name"], (where, got)
            assert set(got["inputs"].values()) == {"itself"}, (where, got["inputs"])


#: OPS-RECHECK-N1S at each stop of the shared walk with Stop inference's
#: question open (`browser.walk_ui`'s ``open``: ■ Stop inference opens it,
#: ■ Stop inference now shows it, Keep serving closes it): the layout
#: decision, the input column (its height and its content's), the fields
#: region, whether the card is folded (`style.FOLDED_ATTR`) and whether its
#: actions row is drawn, the question's words, the question and both its
#: buttons and Run Diagnosis at their centres (`elementsFromPoint`), the
#: footer's warning lines; then each of the served task's inputs focused in
#: turn from the fields region's top, its centre's topmost element.
_STOP_QUESTION_JS = r"""async () => {
  const q = (s) => document.querySelector(s);
  const drawn = (e) => !!e && e.getClientRects().length > 0;
  const frame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  const at = (s) => {
    const e = q(s);
    if (!drawn(e)) { return null; }
    const b = e.getBoundingClientRect(), t = document.elementsFromPoint(b.left + b.width / 2, b.top + b.height / 2)[0];
    return { inView: b.top >= 0 && b.bottom <= innerHeight && b.left >= 0 && b.right <= innerWidth,
             hit: !!t && (t === e || e.contains(t)), on: t ? ((t.closest('[id]') || t).id || t.tagName) : null };
  };
  const lines = (e) => {
    if (!drawn(e)) { return 0; }
    const range = document.createRange();
    range.selectNodeContents(e);
    return new Set([...range.getClientRects()].filter((r) => r.width > 0).map((r) => Math.round(r.top))).size;
  };
  const column = q('#shep-dx-input-bd'), fields = q('#shep-dx-fields'), card = q('#shep-dx-card');
  const out = {
    layout: document.documentElement.getAttribute('data-shep-layout'),
    column: { h: column.clientHeight, content: column.scrollHeight }, fields: fields.clientHeight,
    folded: card.hasAttribute('__FOLDED__'), actions: drawn(q('#shep-dx-card-actions')),
    words: drawn(q('#shep-dx-stop-text')) ? q('#shep-dx-stop-text').innerText : '',
    question: at('#shep-dx-stop-text .shep-dx-stop-q'), now: at('#shep-dx-stop-now'),
    keep: at('#shep-dx-stop-keep'), run: at('#shep-dx-run-btn'),
    footer: lines(q('.shep-rt')), inputs: {},
  };
  for (const s of ['#dx_hpo_terms textarea', '#dx_candidate_genes textarea', '#dx_reference_cohort input',
                   '#dx_patient_id input', '#dx_top_k input']) {
    const e = q(s);
    if (!drawn(e)) { continue; }
    fields.scrollTop = 0;
    await frame();
    e.focus();
    await frame();
    const b = e.getBoundingClientRect(), t = document.elementsFromPoint(b.left + b.width / 2, b.top + b.height / 2)[0];
    out.inputs[s] = t === e || e.contains(t) ? 'itself' : ((t && (t.closest('[id]') || t).id) || 'nothing');
    e.blur();
  }
  fields.scrollTop = 0;
  return out;
}""".replace("__FOLDED__", dp.FOLDED_ATTR)

#: OPS-RECHECK-N1S typed (Node and Playwright): at each window, a diagnosis
#: run on the inputs as they are and its results drawn; what is read (the
#: card folded or not, its height and its three actions at their centres,
#: the HPO text, the results' own words) before Stop inference's question opens, with it
#: open and after Keep serving; then the question opened again, the HPO box
#: focused from the fields region's top (its centre's topmost element, and
#: how much of it is shown), twelve lines typed into it with what `elementsFromPoint`
#: finds on the caret's line after each (`_CARET_JS`'s method; an edit clears
#: the results, `phenotypes_changed`), the same read, Keep serving, and the
#: same read after.
_STOP_TYPED_JS = r"""
const { chromium } = require('playwright');
const fs = require('fs');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const plan = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: plan.sizes[0][0], height: plan.sizes[0][1] } })).newPage();
  await page.addInitScript(QUEUE_JS);
  const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.idle(), null, { timeout: 60000 });
  const frames = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const settle = () => page.evaluate(async () => {
    const sign = () => ['#shep-dx-fields', '#shep-dx-card', '#shep-dx-input-bd'].map((s) => {
      const e = document.querySelector(s), r = e.getBoundingClientRect();
      return [r.top, r.height, e.hasAttribute('__FOLDED__')].join(','); }).join('|');
    let last = null;
    for (let i = 0; i < 60; i++) {
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const now = sign();
      if (now === last) { return i; }
      last = now;
    }
    return -1;
  });
  const read = () => page.evaluate(() => {
    const q = (s) => document.querySelector(s), card = q('#shep-dx-card');
    const at = (s) => {
      const e = q(s);
      if (!e || !e.getClientRects().length) { return null; }
      const b = e.getBoundingClientRect(), t = document.elementsFromPoint(b.left + b.width / 2, b.top + b.height / 2)[0];
      return b.top >= 0 && b.bottom <= innerHeight && !!t && (t === e || e.contains(t));
    };
    // The results' own words: their innerText without a Gradio status
    // tracker that is not drawn. The card's 5 s timer read writes the badge
    // and the results body; while it is in flight each holds a tracker that
    // is not drawn (class `hide`, opacity 0, 0 px high) and whose timer
    // ("0.1s") innerText still reads (V-24, `browser.words`). Those trackers
    // are left out for this read only; a drawn one is read as drawn.
    const own = (e) => {
      const off = [...e.querySelectorAll('[data-testid="status-tracker"]')].filter((t) => {
        const b = t.getBoundingClientRect();
        return t.classList.contains('hide') || +getComputedStyle(t).opacity === 0 || b.width < 1 || b.height < 1;
      });
      const was = off.map((t) => [t.style.getPropertyValue('display'), t.style.getPropertyPriority('display')]);
      off.forEach((t) => t.style.setProperty('display', 'none', 'important'));
      const text = e.innerText;
      off.forEach((t, i) => (was[i][0] ? t.style.setProperty('display', ...was[i]) : t.style.removeProperty('display')));
      return text;
    };
    return { folded: card.hasAttribute('__FOLDED__'), h: Math.round(card.getBoundingClientRect().height * 2) / 2,
             actions: [at('#shep-dx-details-btn'), at('#shep-dx-change-btn'), at('#shep-dx-stop-btn')],
             hpo: q('#dx_hpo_terms textarea').value, results: own(q('#shep-dx-results')),
             rows: document.querySelectorAll('#shep-dx-results-body tbody tr[data-key]').length };
  });
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await idle();
  await page.click('#shep-tab-clinical-button', { force: true });
  await page.waitForSelector('#shep-tab-clinical-button[aria-selected="true"]');
  await idle();
  if (plan.genes) { await page.fill('#dx_candidate_genes textarea', plan.genes); }
  const box = '#dx_hpo_terms textarea';
  const ask = async () => {
    await page.click('#shep-dx-stop-btn');
    await page.waitForSelector('#shep-dx-stop-now', { state: 'visible' });
    await idle();
    await settle();
  };
  const keep = async () => {
    await page.click('#shep-dx-stop-keep');
    await page.waitForSelector('#shep-dx-stop-now', { state: 'hidden' });
    await idle();
    await settle();
  };
  const out = [];
  for (const [w, h] of plan.sizes) {
    await page.setViewportSize({ width: w, height: h });
    await page.evaluate(() => window.scrollTo(0, 0));
    await settle();
    // A diagnosis on one term, its results drawn; the question opened over
    // them and closed.
    await page.fill(box, 'HP:0001250');
    await idle();
    await page.waitForSelector('#shep-dx-run-btn:not([disabled])', { timeout: 60000 });
    await page.click('#shep-dx-run-btn');
    await page.waitForFunction(() => document.querySelectorAll('#shep-dx-results-body tbody tr[data-key]').length > 0,
                               null, { timeout: 120000 });
    await idle();
    await settle();
    const before = await read();
    await ask();
    const asked = await read();
    await keep();
    const kept = await read();
    // The question opened again and twelve lines typed into the HPO box.
    await ask();
    await page.evaluate(() => { for (const s of ['#shep-dx-fields', '#shep-dx-input-bd']) { document.querySelector(s).scrollTop = 0; } });
    await settle();
    await page.focus(box);
    await frames();
    const focus = await page.evaluate((s) => {
      const ta = document.querySelector(s), r = ta.getBoundingClientRect(), f = document.querySelector('#shep-dx-fields');
      const top = f.getBoundingClientRect().top + f.clientTop, t = document.elementsFromPoint(r.left + r.width / 2, r.top + r.height / 2)[0];
      return { centre: t === ta ? 'box' : (t ? ((t.closest('[id]') || t).id || t.tagName) : 'nothing'),
               shown: Math.round(Math.max(0, Math.min(r.bottom, top + f.clientHeight) - Math.max(r.top, top))) };
    }, box);
    await page.keyboard.press('ControlOrMeta+A');
    await page.keyboard.press('Delete');
    const lines = [], typed = [];
    for (let i = 1; i <= 12; i++) {
      typed.push(`HP:00012${String(i).padStart(2, '0')}`);
      await page.keyboard.type(typed[i - 1]);
      if (i < 12) { await page.keyboard.press('Enter'); }
      await frames();
      lines.push(await page.evaluate((s) => {
        const ta = document.querySelector(s), st = getComputedStyle(ta), r = ta.getBoundingClientRect();
        const y = r.bottom - parseFloat(st.paddingBottom) - (parseFloat(st.lineHeight) || 21) / 2
          - (ta.scrollHeight - ta.clientHeight - ta.scrollTop);
        if (y < 0 || y > innerHeight) { return 'offscreen'; }
        const top = document.elementsFromPoint(r.left + 20, y)[0];
        return top === ta ? 'box' : (top ? ((top.closest('[id]') || top).id || top.tagName) : 'nothing');
      }, box));
    }
    await page.evaluate(() => document.activeElement && document.activeElement.blur());
    await idle();
    await settle();
    const typing = await read();
    await keep();
    const after = await read();
    if (plan.shots) { await page.screenshot({ path: `${plan.shots}/kept_${w}x${h}.png` }); }
    out.push({ size: `${w}x${h}`, before, asked, kept, focus, lines, typed: typed.join('\n'), typing, after });
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
""".replace("__FOLDED__", dp.FOLDED_ATTR)


def test_the_stop_question_takes_the_card_actions_place_and_leaves_the_inputs_usable(monkeypatch,
                                                                                      tmp_path):
    """OPS-RECHECK-N1S (the verification of 5412cc4): an operator with a model
    loaded and the footer's two warning lines opens Stop inference's
    question. It was drawn under the card's actions (Details ›, Change
    model…, ■ Stop inference), a box inside the card's padding, so even the
    folded card was 333 px and the card and Run took 384 px of the input
    column's 385: at 1280 x 600 the fields were 8 px, the column overflowed
    (a second scroll region) and the focused HPO box showed 8 of its 83 px
    under the card's head; at 1366 x 620 the fields were 21 px. In a real
    browser (Node and Playwright, skipped without), the page served whole
    with a disease and then a gene task model loaded, at 1850 x 960, the
    display floor's 1280 x 720 and 1366 x 768 (it was found at 1280 x 600 and
    1366 x 620, below the floor), the question open:

    - it takes the place of the card's actions (their row is not drawn) and
      says every fact it said: the model it stops by its fingerprint, that
      the diagnoses already accepted finish, that new ones are refused until
      a model is loaded and that nothing reloads one by itself;
    - the input column has one scroll region (the shared check) and holds
      what it holds; the question, ■ Stop inference now, Keep serving and Run
      Diagnosis are in view, each the topmost element at its centre;
    - every input of the served task, focused from the fields region's top,
      is the topmost element at its centre; twelve lines typed into the box,
      the caret's line is the box's own after each. The region's height is
      not checked: it scrolls, and how much of the box shows before it does
      depends on the host's text (63-68 of 83 px here, the region 120-145 px;
      the region 79 px on the reviewer's host, 2026-11-21);
    - Keep serving gives the card back as it was (folded or not, its height,
      Details ›, Change model… and ■ Stop inference at their centres) and
      leaves the inputs and the results (a diagnosis run first) as they
      were, and after the twelve lines the typed text as typed.
    Fails on 490587c (at 1280 x 600 two scroll regions in the input column,
    the fields 8 px and the HPO box's centre under the card's head; the
    actions drawn above the question)."""
    from src.webui import app, shell
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node, ui_problems, walk_ui
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    monkeypatch.setattr(app, "probe_runtime", _two_warnings)
    monkeypatch.setattr(app, "format_runtime_line", lambda report=None: "Python 3.12 · torch 2.10.0")
    identities = {"disease": _served_identity(), "gene": _task_identity("gene_task")}
    results = {"disease": _sample_result, "gene": _gene_result}
    shown = {"task": "disease"}
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (
        {**_status_serving(identities[shown["task"]]),
         "checkpoint_meta": {"epoch": 0, "completed_epochs": 1}}, None))
    monkeypatch.setattr(dp, "_call_diagnose", lambda *a, **k: results[shown["task"]]())
    trained = _digest("dataset")
    monkeypatch.setattr(dp.card, "served_facts", lambda s, **k: {
        "key": dp.card.served_key(s), "operator": True, "serving": "demo",
        "workspaces": [{"name": "demo", "dataset_fingerprint": trained}],
        "item": {"architecture": "gatv2", "run": f"20261002-000000_{shown['task']}_bbbbbb",
                 "completed_epochs": 1, "sha256": CHECKPOINT_SHA},
        "item_problem": None, "recorded": {"state": "none"},
        "trained": {"state": "read", "fingerprint": trained, "problem": None},
        "cohorts": None})
    with gr.Blocks(analytics_enabled=False, fill_width=True) as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
        shell.plain_html(app._runtime_footer(), elem_id="runtime_footer")
    sizes = ([1850, 960], [1280, 720], [1366, 768])
    question = {"click": "#shep-dx-stop-btn", "shown": "#shep-dx-stop-now",
                "close": "#shep-dx-stop-keep"}
    script = _STOP_TYPED_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
    walks, typed = {}, {}
    with served(demo, **mount_options()) as base:
        for task, genes in (("disease", None), ("gene", "SCN1A")):
            shown["task"] = task
            (tmp_path / task / "shots").mkdir(parents=True)
            walks[task] = walk_ui(base[:-len("gradio_api")], tmp_path / task,
                                  [{"size": size, "page": "clinical", "open": question}
                                   for size in sizes],
                                  extra_js=_STOP_QUESTION_JS, shots=tmp_path / task / "shots")
            plan = tmp_path / task / "typed.json"
            plan.write_text(json.dumps({"sizes": sizes, "genes": genes,
                                        "shots": str(tmp_path / task / "shots")}))
            typed[task] = run_node(script, tmp_path / task, base[:-len("gradio_api")], str(plan),
                                   timeout=600)
    inputs = {"disease": {"#dx_hpo_terms textarea", "#dx_patient_id input", "#dx_top_k input"},
              "gene": {"#dx_hpo_terms textarea", "#dx_candidate_genes textarea",
                       "#dx_patient_id input", "#dx_top_k input"}}
    for task, seen in walks.items():
        assert ui_problems(seen) == [], (task, ui_problems(seen))
        for stop in seen:
            where, got = (task, stop["size"]), stop["extra"]
            assert got["layout"] == "side", (where, got)
            assert got["footer"] >= (1 if stop["size"] == "1850x960" else 2), (where, got)
            # In the actions' place, with every fact it says.
            assert not got["actions"], (where, got)
            words = " ".join(got["words"].split())
            assert f"Stop inference of model {CHECKPOINT_SHA[:12]}?" in words, (where, words)
            for fact in ("Diagnoses already accepted finish.",
                         "New ones are refused until a model is loaded.",
                         "Nothing reloads one by itself."):
                assert fact in words, (where, fact, words)
            assert got["column"]["content"] <= got["column"]["h"] + 0.5, (where, got["column"])
            for name in ("question", "now", "keep", "run"):
                assert got[name] and got[name]["inView"] and got[name]["hit"], (where, name, got[name])
            assert set(got["inputs"]) == inputs[task], (where, got["inputs"])
            assert set(got["inputs"].values()) == {"itself"}, (where, got["inputs"])
    card = ("folded", "h", "actions")
    for task, stops in typed.items():
        for stop in stops:
            where = (task, stop["size"])
            before, asked, kept = stop["before"], stop["asked"], stop["kept"]
            assert before["rows"] > 0 and all(before["actions"]), (where, before)
            assert asked["actions"] == [None] * 3, (where, asked)
            # Keep serving: the card as it was, the inputs and the results untouched.
            assert {k: kept[k] for k in card} == {k: before[k] for k in card}, (where, before, kept)
            assert ({k: kept[k] for k in ("hpo", "results", "rows")}
                    == {k: asked[k] for k in ("hpo", "results", "rows")}
                    == {k: before[k] for k in ("hpo", "results", "rows")}), (where, before, asked, kept)
            assert stop["focus"]["centre"] == "box", (where, stop["focus"])
            assert stop["lines"] == ["box"] * 12, (where, stop["lines"])
            typing, after = stop["typing"], stop["after"]
            assert typing["actions"] == [None] * 3, (where, typing)
            assert after["folded"] == before["folded"] and all(after["actions"]), (where, after)
            assert after["hpo"] == typing["hpo"] == stop["typed"], (where, typing["hpo"], after["hpo"])
            assert after["results"] == typing["results"], (where, typing, after)


# ------------------------------------------------- the phenotype list and the API
# docs/working/PLAN_PHENOTYPE_NORMALISATION.md, N1 and decision W: the panel sends
# what it parsed, repeats included; the service removes repeats and enforces the
# list's limit; the panel says in words why a request was refused. These tests
# drive the real handler against the real application, with `_self_request`
# routed into a TestClient instead of a socket.
from tests.fixtures.phenotype_kg import (  # noqa: E402
    DELAY,
    SEIZURE,
    UNKNOWN,
)

_TOO_MANY = "HPO phenotype entries (repeats included)"


def _as_requests_response(response):
    """A TestClient (httpx) response as the `requests.Response` the panel expects,
    so `raise_for_status` raises `requests.HTTPError` as it does in production."""
    import requests

    converted = requests.Response()
    converted.status_code = response.status_code
    converted._content = response.content
    converted.headers.update(response.headers)
    converted.url = str(response.url)
    converted.encoding = "utf-8"
    return converted


@pytest.fixture
def served(monkeypatch, status_read, disease_pipeline):
    """The panel's API calls reach the real app, which serves a disease child
    trained for real (since K7 nothing is served without a model). Returns the
    payloads sent and the pipeline runs."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.api import main as api_main

    pipeline = disease_pipeline
    record = {"payloads": [], "runs": 0}
    original_run = pipeline.run

    def counted_run(**kwargs):
        record["runs"] += 1
        return original_run(**kwargs)

    monkeypatch.setattr(pipeline, "run", counted_run)
    monkeypatch.setattr(api_main.app_state, "pipeline", pipeline, raising=False)
    client = TestClient(api_main.app)

    def self_request(method, path, **kwargs):
        kwargs.pop("timeout", None)
        record["payloads"].append(kwargs.get("json"))
        return _as_requests_response(client.request(method, path, **kwargs))

    monkeypatch.setattr(dp, "_self_request", self_request)
    return record


def _assert_refused_without_results(out):
    assert "After a diagnosis" in out["details_html"]["value"]
    assert dp.VIEW_OFF not in out["details_html"]["elem_classes"]
    assert out["results_state"] is None  # no earlier result passes as this one
    _no_file(out["export_csv"], "hidden")
    _no_file(out["export_report"], "hidden")


def test_one_hundred_repeats_then_another_is_refused_with_both_numbers(served):
    """Several ids to a line: the message counts entries, not lines."""
    text = "\n".join(" ".join([SEIZURE] * 10) for _ in range(10)) + f"\n{DELAY}"

    out = _run(text)

    assert served["payloads"][0]["phenotypes"] == [SEIZURE] * 100 + [DELAY]
    assert "Recognised 101 " + _TOO_MANY in out["results_body"]
    assert "at most 100" in out["results_body"]
    assert "was not shortened" in out["results_body"]
    assert served["runs"] == 0  # the pipeline is never reached
    _assert_refused_without_results(out)


def test_one_hundred_and_one_distinct_ids_get_the_same_refusal(served):
    text = ", ".join(f"HP:{n:07d}" for n in range(1, 102))

    out = _run(text)

    assert "Recognised 101 " + _TOO_MANY in out["results_body"]
    assert served["runs"] == 0
    _assert_refused_without_results(out)


def test_repeats_within_the_limit_are_sent_and_removed_by_the_service(served):
    out = _run(f"{SEIZURE} {SEIZURE} {DELAY}")

    assert served["payloads"][0]["phenotypes"] == [SEIZURE, SEIZURE, DELAY]
    assert served["runs"] == 1
    assert out["results_state"]["summary"].endswith("for 2 phenotypes (3 received)")
    assert "Removed 1 repeated phenotype entry" in out["results_body"]


def test_a_corrected_list_shows_its_own_result_and_no_stale_error(served):
    refused = _run(" ".join([SEIZURE] * 101))
    assert _TOO_MANY in refused["results_body"]

    out = _run(f"{SEIZURE}\n{DELAY}")

    assert _TOO_MANY not in out["results_body"] and "Error" not in out["results_body"]
    assert out["results_state"] is not None and out["results_state"].get("candidates")
    assert out["results_state"]["summary"].endswith("for 2 phenotypes")


def test_the_input_box_is_never_an_output(monkeypatch):
    """A refusal leaves the user's text where it was: the handler cannot write
    to the box it reads from."""
    demo, _ctx = _build_tab(monkeypatch)
    (handler,) = _named(demo, "_run_diagnosis")

    phenotype_box = handler.inputs[0]
    assert isinstance(phenotype_box, gr.Textbox)
    assert phenotype_box not in handler.outputs


# ------------------------------------------------ reading a refusal, never failing
def _response(status, body=None, text=None):
    import json as _json

    import requests

    response = requests.Response()
    response.status_code = status
    response._content = (text if text is not None else _json.dumps(body)).encode()
    response.encoding = "utf-8"
    return response


def _too_long_entry(**ctx):
    return {"type": "too_long", "loc": ["body", "phenotypes"],
            "msg": "List should have at most 100 items after validation, not 101",
            "input": [SEIZURE] * 101, "ctx": ctx}


def test_the_limit_message_takes_both_numbers_from_the_server():
    message = dp._describe_refused_request(
        _response(422, {"detail": [_too_long_entry(max_length=7, actual_length=9)]})
    )

    assert message.startswith("Recognised 9 " + _TOO_MANY)
    assert "at most 7" in message
    assert SEIZURE not in message  # the echoed input is never shown


@pytest.mark.parametrize("ctx", [
    {},
    {"max_length": 100},
    {"actual_length": 101},
    {"max_length": "100", "actual_length": 101},
    {"max_length": 100, "actual_length": True},
])
def test_without_both_numbers_no_limit_is_guessed(ctx):
    message = dp._describe_refused_request(_response(422, {"detail": [_too_long_entry(**ctx)]}))

    assert _TOO_MANY not in message
    assert "100" not in message.replace("at most 100 items", "")
    assert message == (
        "Request refused — phenotypes: List should have at most 100 items after "
        "validation, not 101"
    )


def test_a_too_long_entry_without_ctx_at_all_falls_back_too():
    entry = _too_long_entry()
    del entry["ctx"]

    message = dp._describe_refused_request(_response(422, {"detail": [entry]}))

    assert message.startswith("Request refused — phenotypes:")


@pytest.mark.parametrize("response", [
    _response(422, text="<html>gateway</html>"),
    _response(422, {"error": 5}),
    _response(422, {"error": "   "}),
    _response(422, {"detail": "a string, not a list"}),
    _response(422, {"detail": []}),
    _response(422, {"detail": ["not an entry", 3, None]}),
    _response(422, {"detail": [{"loc": ["body"], "msg": ""}]}),
    _response(422, ["a", "list", "body"]),
])
def test_an_unreadable_refusal_gets_the_general_line(response):
    assert dp._describe_refused_request(response) == dp._UNREADABLE_REFUSAL


def test_a_confidence_refusal_is_not_presented_as_too_many_phenotypes():
    """The UI sends no confidences, so the real API's refusal is taken from the
    route itself and read by the panel."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.api.main import app

    api_response = TestClient(app).post(
        "/api/v1/diagnose",
        json={"phenotypes": [SEIZURE, DELAY], "phenotype_confidences": [0.5]},
    )
    assert api_response.status_code == 422

    message = dp._describe_refused_request(_as_requests_response(api_response))

    assert _TOO_MANY not in message
    assert message == (
        "Request refused — request: phenotype_confidences has 1 entries for 2 "
        "phenotypes; it needs one per phenotype, or none at all"
    )


def test_a_connection_failure_is_reported_without_raising(monkeypatch, status_read):
    import requests

    def unreachable(method, path, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(dp, "_self_request", unreachable)

    out = _run(SEIZURE)

    assert "API server not reachable" in out["results_body"]
    _assert_refused_without_results(out)


def test_other_http_errors_keep_their_message(monkeypatch):
    monkeypatch.setattr(
        dp, "_self_request",
        lambda method, path, **kwargs: _response(500, text="Internal Server Error"),
    )

    result = dp._call_diagnose(phenotypes=[SEIZURE])

    assert result == {"error": "API error: 500 — Internal Server Error"}


#: An unexpected exception's text that must reach no reader: a server path, markup and the
#: service's own address.
_LEAK = "model read failed at /srv/models/gb10/model.pt <b>x</b> 127.0.0.1:8264"


def test_an_unexpected_failure_reaches_the_page_in_safe_words_and_the_log_whole(monkeypatch,
                                                                               caplog):
    """**The regression** (the review of LR2b, R0-RV-SE-3 and R1-TL-5; fails on eff7330, which
    drew ``Unexpected error: {e}``, the client's timeout with the service's host and port, and a
    body the page could not read as it came). An exception on the way to the API: the shared
    lead and what is known, its text in the service log with its traceback; a timeout: how long
    the page waited, no result; a server's answer the page cannot read: its status in the
    standard words, never the body (any server's page: a path, markup)."""
    import logging

    import requests

    def broken(method, path, **kwargs):
        raise RuntimeError(_LEAK)

    monkeypatch.setattr(dp, "_self_request", broken)
    with caplog.at_level(logging.ERROR, logger=dp.__name__):
        said = dp._call_diagnose(phenotypes=[SEIZURE])["error"]
    assert said == ("Unexpected error while processing. No diagnosis result came back. The "
                    "error is written to the service log.")
    assert _LEAK in caplog.text and "Traceback" in caplog.text

    def slow(method, path, **kwargs):
        raise requests.ReadTimeout("HTTPConnectionPool(host='127.0.0.1', port=8264): Read timed out.")

    monkeypatch.setattr(dp, "_self_request", slow)
    assert dp._call_diagnose(phenotypes=[SEIZURE])["error"] == (
        "The API server did not answer within 30 seconds. No result is shown.")
    monkeypatch.setattr(dp, "_self_request", lambda method, path, **kw: _response(
        502, text=f"<html><body>{_LEAK}</body></html>"))
    assert dp._call_diagnose(phenotypes=[SEIZURE])["error"] == "API error: 502 — Bad Gateway"


def test_the_api_answers_an_unexpected_failure_without_its_text(monkeypatch, caplog):
    """**The regression** (the same review: the route's catch-all sent ``Diagnosis failed:
    {e}`` to every caller, the page among them). The route's own unexpected failure: its fixed
    words, the exception in the service log; the page says them as the API's error."""
    import logging

    from fastapi.testclient import TestClient

    from src.api import main as api_main
    from src.api.routes import diagnose as route

    class Broken:
        def served_identity(self):
            raise RuntimeError(_LEAK)

    monkeypatch.setattr(api_main.app_state, "pipeline", Broken(), raising=False)
    monkeypatch.setattr(api_main.app_state, "not_serving", None, raising=False)
    with caplog.at_level(logging.ERROR):
        response = TestClient(api_main.app).post("/api/v1/diagnose",
                                                 json={"phenotypes": [SEIZURE], "top_k": 3})
    assert response.status_code == 500, response.text
    assert response.json()["error"] == route.DIAGNOSIS_FAILED
    assert "/srv" not in response.text and "<b>" not in response.text
    assert _LEAK in caplog.text
    monkeypatch.setattr(dp, "_self_request", lambda method, path, **kw: _response(
        500, response.json()))
    assert dp._call_diagnose(phenotypes=[SEIZURE])["error"] == (
        "API error: 500 — Diagnosis failed: an unexpected error, written to the service log.")


def test_an_unknown_id_is_reported_and_not_counted(served):
    out = _run(f"{SEIZURE} {UNKNOWN} {DELAY}")

    assert f"Unknown phenotype: {UNKNOWN}" in out["results_body"]
    assert out["results_state"]["summary"].endswith("for 2 phenotypes (3 received)")


# -------------------------------------------- what produced the result (M3c)
# Contract M3c: the report, the CSV, the tab and the model status say what
# produced a result, part by part, from the `served_identity` the API copied
# from that result. Every part states its state; nothing is blank or "unknown".
import csv as _csv  # noqa: E402
import io as _io  # noqa: E402
import re as _re  # noqa: E402

#: The candidate columns of each kind (Spec 1 §2.1), in order; the identity is
#: appended after them.
_KIND_CSV_COLUMNS = {
    "disease_task/v1": [
        "result_kind", "rank", "disease_id", "disease_name", "score",
        "evidence_label", "evidence_mode", "evidence_summary", "min_path_length",
        "num_direct_paths", "supporting_genes", "matching_phenotypes"],
    # A task kind's own columns, then what the result carries for every row (K6).
    "gene_task/v1": [
        "result_kind", "rank", "gene_id", "gene_name", "score", "embsim", "sp_similarity",
        "mean_distance", "sp_bounds_lower", "sp_bounds_upper"],
    "patients_like_me/v1": [
        "result_kind", "rank", "case_id", "similarity", "disease_id", "disease_name",
        "causal_genes", "phenotypes", "reference_cohort_label",
        "reference_cohort_version_sha256", "reference_cohort_samples_sha256",
        "reference_cohort_patients"],
}
#: The query's phenotypes as used, on every row, before the served columns (R-5).
_QUERY_COLUMNS = ["phenotypes_used", "phenotypes_not_used"]
_SERVED_COLUMNS = [
    "served_scoring_mode", "served_checkpoint_state", "served_checkpoint_sha256",
    "served_kg_state", "served_kg_sha256", "served_split_manifest_sha256",
    "served_sp_state",
    "served_dataset_record_state", "served_dataset_origin",
    "served_dataset_record_sha256", "served_device", "served_device_requested",
    "served_eta", "served_max_path_length", "served_path_length_penalty",
    "served_max_paths_per_candidate",
    "served_direct_path_optimization", "served_phenotype_normalisation_version",
]
_DIGEST_COLUMNS = [
    "served_checkpoint_sha256", "served_kg_sha256", "served_split_manifest_sha256",
    "served_dataset_record_sha256",
]
_CLAIM_BOUNDARY = (
    "Checked: these files are the ones their records name, and the records agree "
    "on the relations marked ✓. Not checked: who changed them, or anything a "
    "person able to edit both files and records could alter."
)
_NOT_A_DEVICE = "Not a certified medical device; decision support for a qualified clinician."
#: The qualifier under the boundary when nothing is marked ✓.
_NOTHING_CHECKED = (
    "No relation is marked ✓ for this result: nothing in it was checked against a record."
)
#: The same said of the loaded pipeline, under the model status.
_NOTHING_CHECKED_LOADED = (
    "No relation is marked ✓ for the loaded pipeline: nothing it serves was "
    "checked against a record."
)
_CHECKS_NOT_REPORTED = "The response did not say what produced it or what was checked."


def _on_page(sentence: str) -> str:
    """A boundary sentence as the identity drawer shows it: the report's words,
    its ✓ drawn as the page's verified mark (the mark the drawer shows)."""
    return dp._e(sentence).replace("✓", r.status_mark("ok", "verified"))


_IDENTITIES = {
    "verified_synthetic": _served_identity,
    "verified_files": lambda: _served_identity(origin="files"),
    "gene_task": lambda: _task_identity("gene_task"),
}


def _result_with(identity):
    """A result served with `identity`, of the kind its scoring mode names
    (`result_kind_for`): a gene task model's genes, a disease result otherwise."""
    result = _gene_result() if identity.get("scoring_mode") == "gene_task" else _sample_result()
    result["served_identity"] = identity
    return result


def _report_section(md):
    return md[md.index("## What produced this result"):md.index("## Ranked candidates")]


def _table_rows(text):
    """The identity table's body rows as cell lists, split on unescaped pipes."""
    rows = []
    for line in text.splitlines():
        if line.startswith("| ") and not line.startswith("| Part |"):
            rows.append([cell.strip() for cell in _re.split(r"(?<!\\)\|", line)[1:-1]])
    return rows


def _csv_records(text):
    rows = list(_csv.reader(_io.StringIO(text)))
    return rows[0], [dict(zip(rows[0], row, strict=True)) for row in rows[1:]], rows


# ------------------------------------------------------------------ the report
def test_report_says_what_produced_the_result_before_the_candidates():
    md = dp._build_results_report_md(_sample_result())

    assert md.index("## What produced this result") < md.index("## Ranked candidates")
    section = _report_section(md)
    for digest in (CHECKPOINT_SHA, KG_SHA, MANIFEST_SHA, RECORD_SHA):
        assert f"`sha256:{digest}`" in section  # in full, never shortened
    assert "absent — no table is served; a disease task model scores without one" in section
    assert "`cuda:0` in effect; requested: `auto`" in section
    assert dp.IDENTITY_CLAIM_BOUNDARY == _CLAIM_BOUNDARY  # the plan's line, verbatim
    assert _CLAIM_BOUNDARY in section and _NOT_A_DEVICE in section
    assert "Model version" not in md and "1.0.0" not in md
    assert "unknown" not in md.lower()


@pytest.mark.parametrize("name", sorted(_IDENTITIES))
def test_every_identity_row_is_filled_and_never_unknown(name):
    section = _report_section(dp._build_results_report_md(_result_with(_IDENTITIES[name]())))
    rows = _table_rows(section)

    assert [row[0] for row in rows] == list(dp._IDENTITY_PARTS)
    for row in rows:
        assert len(row) == 3 and all(cell for cell in row), row
    assert "unknown" not in section.lower()


@pytest.mark.parametrize("name, banner", [
    ("verified_synthetic", "Synthetic workspace: not a clinical result."),
])
def test_report_banners_state_each_non_normal_state_in_words(name, banner):
    section = _report_section(dp._build_results_report_md(_result_with(_IDENTITIES[name]())))

    assert f"> **{banner}**" in section
    assert section.index(banner) < section.index("| Part |")


def test_a_normal_result_has_no_banner():
    section = _report_section(dp._build_results_report_md(_result_with(_served_identity("files"))))

    assert not [line for line in section.splitlines() if line.startswith(">")]


def test_a_response_without_an_identity_is_not_called_a_demo():
    result = _sample_result()
    del result["served_identity"]

    section = _report_section(dp._build_results_report_md(result))

    assert "> **What produced this result was not reported.**" in section
    assert "DEMO" not in section
    assert all(row[1] == "not\\_reported" for row in _table_rows(section))


def test_an_absent_table_is_written_as_its_state_and_reason():
    """A disease task model uses no shortest-path term and mixes nothing: the
    rows say so and why, and every other part is the model's, marked ✓ (K7: no
    absent checkpoint and no unverified graph is served)."""
    rows = {row[0]: row for row in _table_rows(dp._build_results_report_md(
        _result_with(_served_identity("files"))))}

    table = rows["Shortest-path table"]
    assert table[1] == "absent"
    assert table[2] == "absent — no table is served; a disease task model scores without one"
    assert rows["Checkpoint"][1] == "✓ verified"
    assert rows["Knowledge graph (`kg.json`)"][1] == "✓ verified"
    assert rows["Mixing weight eta"][1:] == [
        "none", "none — a disease task model has no terms to mix"]


def test_verified_states_carry_the_mark_the_claim_boundary_refers_to():
    rows = _table_rows(dp._build_results_report_md(_sample_result()))
    states = {row[0]: row[1] for row in rows}

    assert states["Checkpoint"] == "✓ verified"
    assert states["Shortest-path table"] == "absent"
    # Never "verified" alone for a synthetic record (contract M3b).
    assert states["Dataset record (`kg.provenance.json`)"] == "✓ verified · synthetic"
    assert dp.IDENTITY_NOTHING_CHECKED not in dp._build_results_report_md(_sample_result())


def test_with_nothing_marked_the_report_says_nothing_was_checked():
    section = _report_section(dp._build_results_report_md(_result_with(_parts_left_out())))

    assert "✓" not in "".join(row[1] for row in _table_rows(section))
    assert dp.IDENTITY_NOTHING_CHECKED in section


def _without_an_identity(how):
    result = _sample_result()
    if how == "missing":
        del result["served_identity"]
    else:
        result["served_identity"] = "not an object"
    return result


@pytest.mark.parametrize("how", ["missing", "not_an_object"])
def test_a_response_without_an_identity_does_not_say_nothing_was_checked(how):
    """Catches the report's qualifier asserting a negative the panel cannot
    know: a response that carried no served identity (a server from before
    contract M3c may well have checked its inputs) is reported as one that did
    not say what was checked, never as one in which nothing was."""
    section = _report_section(dp._build_results_report_md(_without_an_identity(how)))

    assert "nothing in it was checked" not in section
    assert dp.IDENTITY_CHECKS_NOT_REPORTED == _CHECKS_NOT_REPORTED
    assert section.index(_CLAIM_BOUNDARY) < section.index(_CHECKS_NOT_REPORTED)
    assert section.index(_CHECKS_NOT_REPORTED) < section.index(_NOT_A_DEVICE)


def test_values_from_the_api_cannot_break_the_table():
    identity = _served_identity()
    identity["scoring_mode"] = "a|b`c*d<script>"
    identity["settings"]["device_requested"] = "x|y\nz"

    rows = _table_rows(_report_section(dp._build_results_report_md(_result_with(identity))))

    assert len(rows) == len(dp._IDENTITY_PARTS)
    assert all(len(row) == 3 for row in rows)
    assert "``a\\|b`c*d<script>``" in rows[5][2]
    # The drawer's "This result" (B4: a summary list from the same cells)
    # draws the value as text in its code, never as markup.
    shown = dp.result_identity_html(_result_with(identity), dp.card.new_state())
    assert "<code>a|b`c*d&lt;script&gt;</code>" in shown and "<script>" not in shown
    assert "<code>x|y z</code>" in shown


def test_the_report_and_the_drawer_draw_the_same_identity_pieces_each_in_its_own_form():
    """B4 review: the identity drawer reads no Markdown back. The one builder
    (`_identity_rows`) gives each value as pieces (words, code, a digest) and
    the report and the drawer draw them, each in its own form; so a value
    from the API in a text cell with backticks or escapes reads as written
    on the page (gr.Markdown did so before B4), and the report keeps its
    escapes."""
    identity = _served_identity()
    identity["settings"]["eta"] = "a`b`c\\_*"
    identity["dataset_record"]["origin"] = "s`y|n<t>"
    identity["settings"]["phenotype_normalisation_version"] = "v[1]#!"
    rows = {part: (state, value) for part, state, value in dp._identity_rows("served", identity)}
    eta = rows["Mixing weight eta"][1]
    assert eta == (dp._Piece("text", "a`b`c\\_*"),)
    assert dp._value_md(eta) == "a\\`b\\`c\\\\\\_\\*"
    assert dp._value_html(eta) == "a`b`c\\_*"
    record = dp._value_html(rows["Dataset record (`kg.provenance.json`)"][1])
    assert record.endswith(" — origin s`y|n&lt;t&gt;: not described by this page")
    assert f'title="{RECORD_SHA}">{RECORD_SHA[:12]}</code>' in record
    assert dp._value_html(rows["Phenotype normalisation rule"][1]) == "version v[1]#!"
    shown = dp.result_identity_html(_result_with(identity), dp.card.new_state())
    assert "a`b`c\\_*" in shown and "<code>b" not in shown and "&lt;t&gt;" in shown
    # The report's table cells are the same pieces in Markdown.
    table = _table_rows(_report_section(dp._build_results_report_md(_result_with(identity))))
    assert table[7][2] == "a\\`b\\`c\\\\\\_\\*"
    assert table[4][2].endswith("— origin s\\`y\\|n\\<t\\>: not described by this page")
    # Nothing on the page parses a Markdown cell any more.
    assert not hasattr(dp, "_md_cell_html")


# ------------------------------------------------------------------- the CSV
def test_csv_keeps_one_header_and_appends_the_identity_after_the_candidates():
    header, records, rows = _csv_records(dp._build_results_csv(_sample_result()))

    width = len(_KIND_CSV_COLUMNS["disease_task/v1"])
    assert header[:width] == _KIND_CSV_COLUMNS["disease_task/v1"]
    assert header[width:] == _QUERY_COLUMNS + _SERVED_COLUMNS
    assert len(records) == 2 and all(len(row) == len(header) for row in rows)
    assert header not in rows[1:]  # exactly one header row, no preamble
    # The identity block by its own names: `score` is a candidate column.
    served = [{k: r[k] for k in _SERVED_COLUMNS} for r in records]
    assert served[0] == served[1]  # the same identity on every row
    assert served[0] == {
        "served_scoring_mode": "disease_task",
        "served_checkpoint_state": "verified",
        "served_checkpoint_sha256": f"sha256:{CHECKPOINT_SHA}",
        "served_kg_state": "verified",
        "served_kg_sha256": f"sha256:{KG_SHA}",
        "served_split_manifest_sha256": f"sha256:{MANIFEST_SHA}",
        "served_sp_state": "absent",
        "served_dataset_record_state": "verified",
        "served_dataset_origin": "synthetic",
        "served_dataset_record_sha256": f"sha256:{RECORD_SHA}",
        "served_device": "cuda:0",
        "served_device_requested": "auto",
        "served_eta": "none",
        "served_max_path_length": "4",
        "served_path_length_penalty": "0.9",
        "served_max_paths_per_candidate": "10",
        "served_direct_path_optimization": "true",
        "served_phenotype_normalisation_version": "1",
    }


@pytest.mark.parametrize("name", sorted(_IDENTITIES))
def test_no_identity_cell_is_empty(name):
    _, records, _ = _csv_records(dp._build_results_csv(_result_with(_IDENTITIES[name]())))

    for record in records:
        for column in _SERVED_COLUMNS:
            assert record[column], f"{name}: {column} is empty"
        for column in _DIGEST_COLUMNS:
            value = record[column]
            assert _re.fullmatch(r"sha256:[0-9a-f]{64}", value), f"{name}: {column} = {value!r}"
        assert "unknown" not in ",".join(record.values()).lower()


@pytest.mark.parametrize("how", ["missing", "null"])
def test_a_response_without_an_identity_says_not_reported_in_every_column(how):
    """A null identity is not a demo answer (K7, DEMO1: there is none): it is
    a response that did not say what produced it."""
    result = _sample_result()
    if how == "missing":
        del result["served_identity"]
    else:
        result["served_identity"] = None

    _, records, _ = _csv_records(dp._build_results_csv(result))

    assert {record[c] for record in records for c in _SERVED_COLUMNS} == {"not_reported"}


def test_absent_and_inapplicable_values_are_words():
    _, (disease, _), _ = _csv_records(dp._build_results_csv(
        _result_with(_served_identity("files"))))
    assert disease["served_sp_state"] == "absent"
    assert disease["served_eta"] == "none"
    assert disease["served_checkpoint_sha256"] == f"sha256:{CHECKPOINT_SHA}"


def test_a_text_cell_a_spreadsheet_would_run_is_defused():
    result = _sample_result()
    result["candidates"][0]["disease_name"] = '=HYPERLINK("http://x")'
    result["candidates"][0]["score"] = -0.25
    result["served_identity"]["settings"]["device_requested"] = "@sum"

    _, (first, _), _ = _csv_records(dp._build_results_csv(result))

    assert first["disease_name"] == '\'=HYPERLINK("http://x")'
    assert first["served_device_requested"] == "'@sum"
    assert first["score"] == "-0.2500"  # numbers are not text cells


def test_export_names_carry_synthetic():
    assert dp._export_basename(_sample_result()) == "diagnosis_SYNTHETIC_pt_01_sess_abc"
    assert dp._export_basename(_result_with(_served_identity("files"))) == (
        "diagnosis_pt_01_sess_abc")
    assert dp._export_basename(_without_an_identity("missing")) == "diagnosis_pt_01_sess_abc"


# ------------------------------------------------------------------- the page
def test_the_page_shows_what_produced_the_result(monkeypatch, status_read):
    monkeypatch.setattr(dp, "_call_diagnose", lambda **kw: _sample_result())

    out = _run("HP:0001250")

    body = out["results_body"]
    # The banner, above the table; its detail behind the shared ⓘ.
    assert body.index("Synthetic workspace: not a clinical result.") < body.index("<table")
    assert 'aria-describedby="shep-help-text-dx-banner-synthetic"' in body
    # "This result" (the identity drawer): the result's own rows, as the
    # report reads them, one summary list (B4: B0c's details), a part a row,
    # a verified part by the shared mark, a digest by its 12 hex (the whole
    # in its title; "This result in full" has its Copy).
    shown = dp.result_identity_html(out["results_state"], out["card_state"])
    for part, state, value in dp._identity_rows("served", _served_identity()):
        assert (f'<dt class="shep-k">{dp._e(dp._part_key(part))}</dt>'
                f'<dd class="shep-v">{dp._part_html(state, value)}</dd>') in shown
    assert f'title="{CHECKPOINT_SHA}">{CHECKPOINT_SHA[:12]}</code>' in shown
    # No ✓ anywhere on the page: the boundary names the mark the drawer shows.
    assert r.status_mark("ok", "verified") in shown and "✓" not in shown
    # The device line is the results footer's, in view beside the drawer (R-26).
    assert _on_page(_CLAIM_BOUNDARY) in shown and _NOT_A_DEVICE not in shown
    # This fixture's status serves nothing: compared with nothing, never as
    # ten parts that differ (B4), the result keeping its own identity.
    assert "<b>Not compared:</b> Nothing is served now" in shown and "<table" not in shown
    digests = dp.result_digests_html(out["results_state"])
    for digest in (CHECKPOINT_SHA, KG_SHA, MANIFEST_SHA, RECORD_SHA):
        assert f'data-copy="{digest}"' in digests
    assert digests.count('<dt class="shep-k shep-kv-wide">') == 4
    # Each Copy is named for its row once (review of B4: "the full the full").
    labels = re.findall(r'aria-label="([^"]*)"', digests)
    assert "Copy the full Checkpoint · model fingerprint" in labels
    assert "Copy the full Knowledge graph (kg.json)" in labels
    assert not any("the full the full" in label for label in labels)


def test_the_page_does_not_say_nothing_was_checked_without_an_identity(monkeypatch, status_read):
    """Like the report, "This result" says the response did not say, under the
    same claim boundary."""
    monkeypatch.setattr(dp, "_call_diagnose", lambda **kw: _without_an_identity("missing"))

    out = _run("HP:0001250")
    shown = dp.result_identity_html(out["results_state"], out["card_state"])

    assert "nothing in it was checked" not in shown
    assert shown.index(_on_page(_CLAIM_BOUNDARY)) < shown.index(_CHECKS_NOT_REPORTED)
    assert "did not say what produced it" in out["badge"]


def test_a_result_with_nothing_marked_says_nothing_was_checked(monkeypatch, status_read):
    monkeypatch.setattr(dp, "_call_diagnose", lambda **kw: _result_with(_parts_left_out()))

    report = _report_section(dp._build_results_report_md(_result_with(_parts_left_out())))
    out = _run("HP:0001250")
    shown = dp.result_identity_html(out["results_state"], out["card_state"])

    assert dp.IDENTITY_NOTHING_CHECKED == _NOTHING_CHECKED
    for text, said in ((report, str), (shown, _on_page)):
        assert text.index(said(_CLAIM_BOUNDARY)) < text.index(said(_NOTHING_CHECKED))
        assert _CHECKS_NOT_REPORTED not in text


def test_the_page_shows_the_served_pipelines_own_identity(served):
    """End to end through the real route: a disease child read from its
    checkpoint says so beside its result, and in its export, part by part."""
    out = _run(f"{SEIZURE}\n{DELAY}")

    result = out["results_state"]
    identity = result["served_identity"]
    assert result["result_kind"] == "disease_task/v1"
    assert identity["scoring_mode"] == "disease_task"
    assert identity["checkpoint"]["state"] == "verified"
    shown = dp.result_identity_html(result, out["card_state"])
    assert f">{identity['checkpoint']['sha256'][:12]}</code>" in shown
    assert "a model finetuned for the disease task" in shown
    _, records, _ = _csv_records(dp._build_results_csv(result))
    assert {r["served_checkpoint_state"] for r in records} == {"verified"}
    assert {r["served_kg_state"] for r in records} == {"verified"}
    assert {r["served_checkpoint_sha256"] for r in records} == {
        f"sha256:{identity['checkpoint']['sha256']}"}


# -------------------------------------------------- the badge: the result against what is served
_NOW = "2026-07-07T16:00:00"


def _card(status=None, problem=None, *, at=_NOW, state=None, operator=True):
    from datetime import datetime

    return dp.card.advance(state, status, problem, now=datetime.fromisoformat(at),
                           operator=operator, d8_short=None if operator else "request not local",
                           open_checkpoints=False, facts=lambda s, **k: {
                               "key": dp.card.served_key(s), "operator": operator,
                               "workspaces": [], "serving": None, "item": None,
                               "item_problem": None, "recorded": None, "trained": None})


def _produced(at="2026-07-07T15:59:59"):
    result = _sample_result()
    result["timestamp"] = at
    return result


def test_the_badge_says_equal_only_for_the_whole_identity_read_after_the_result():
    state = _card(_status_serving(_served_identity()))
    assert dp.compare_with_served(_produced(), state)["state"] == "equal"
    assert "shep-dx-badge-ok" in dp.badge_html(_produced(), state)
    # Parts of the served identity differ (another task's model): never equal.
    other = _served_identity()
    other["shortest_paths"] = {"state": "computed"}
    other["scoring_mode"] = "gene_task"
    other["settings"] = _settings(eta=0.5)
    compared = dp.compare_with_served(_produced(), _card(_status_serving(other)))
    assert compared["state"] == "differs"
    assert compared["differ"] == ["Shortest-path table", "Scoring mode", "Mixing weight eta",
                                  "Path settings"]
    badge = dp.badge_html(_produced(), _card(_status_serving(other)))
    assert "Produced by an earlier model or pipeline" in badge and "4 parts differ" in badge


def test_a_stale_or_unreadable_status_never_leaves_equal_showing():
    good = _card(_status_serving(_served_identity()))
    stale = dp.compare_with_served(_produced("2026-07-07T16:00:30"), good)
    assert stale["state"] == "unknown"
    assert ("last read at 16:00:00 UTC, before this result was produced (16:00:30 UTC)"
            in stale["reason"])
    failed = _card(None, "timed out (5 s)", state=good)
    unknown = dp.compare_with_served(_produced(), failed)
    # The mockup's words, one level of parentheses (seen in review: "failed
    # (timed out (5 s))").
    assert unknown["state"] == "unknown"
    assert unknown["reason"].startswith("The status read failed (timed out after 5 s), so ")
    from src.webui.components.served_status import STATUS_NOT_READ

    unreadable = dp.compare_with_served(_produced(), _card(None, STATUS_NOT_READ, state=good))
    assert f"The status read failed ({STATUS_NOT_READ}), so " in unreadable["reason"]
    for state, result in ((good, _produced("2026-07-07T16:00:30")), (failed, _produced())):
        badge = dp.badge_html(result, state)
        assert "Cannot check against the model in use yet" in badge
        assert "shep-dx-badge-ok" not in badge and "shep-dx-badge-grey" in badge
        assert "keeps its own identity" in badge


def test_the_badge_says_its_state_by_the_shared_mark():
    """B5 review (leftover f): the badge drew its own marks, a check SVG for
    "Produced by the model in use", ⇄ and ?, the last page glyphs beside the
    shared status mark. Each state is now `renderers.status_mark`: ● equal,
    ▲ differs, ○ not compared or not checkable yet."""
    other = _served_identity()
    other["checkpoint"] = {"state": "verified", "sha256": "b" * 64}
    stale = _card(_status_serving(_served_identity()))
    cases = {
        "ok": dp.badge_html(_produced(), _card(_status_serving(_served_identity()))),
        "warn": dp.badge_html(_produced(), _card(_status_serving(other), state=stale,
                                                 at="2026-07-07T16:31:12")),
        "neutral": dp.badge_html(_produced("2026-07-07T16:00:30"), stale),
    }
    for kind, shown in cases.items():
        badge = shown.split("</button>", 1)[0]  # the badge; the ⓘ after it is the help's
        assert f"shep-st shep-st-{kind}" in badge, kind
        shape = r.STATUS_MARKS[kind][0]
        assert f'<span class="shep-st-shape" aria-hidden="true">{shape}</span>' in badge, kind
        assert "<svg" not in badge and "⇄" not in badge and "✓" not in badge, kind
        assert '<span aria-hidden="true">?</span>' not in badge, kind
    assert r.status_mark("ok", "Produced by the model in use") in cases["ok"]
    assert "1 part differs ›</span>" in cases["warn"]


def test_a_result_older_than_a_load_says_how_many_parts_differ():
    load = _card(_status_serving(_served_identity()))
    other = _served_identity()
    other["checkpoint"] = {"state": "verified", "sha256": "b" * 64}
    later = _card(_status_serving(other), state=load, at="2026-07-07T16:31:12")
    assert dp.compare_with_served(_produced(), later)["differ"] == ["Checkpoint"]
    assert "1 part differs" in dp.badge_html(_produced(), later)
    shown = dp.result_identity_html(_produced(), later)
    assert "1 of 10 parts differs" in shown and "status read 16:31:12" in shown
    # B4: the result's own identity, the model it used, never relabelled by
    # the load; each value said once (the skill's §1.2, review of B4): the
    # part that differs carries what is in use now under its own value, and
    # no table repeats the result's value.
    assert "<table" not in shown
    own = shown[shown.index("What produced this result"):]
    assert own.count(f'>{CHECKPOINT_SHA[:12]}</code>') == 1
    assert shown.count(f'>{CHECKPOINT_SHA[:12]}</code>') == 1
    assert own.count('<span class="shep-dx-now-k">In use now:</span>') == 1
    checkpoint = own[own.index('<dt class="shep-k">Checkpoint</dt>'):]
    checkpoint = checkpoint[:checkpoint.index("</dd>")]
    assert checkpoint.index(f'>{CHECKPOINT_SHA[:12]}</code>') < checkpoint.index("In use now:")
    assert checkpoint.index("In use now:") < checkpoint.index(">bbbbbbbbbbbb</code>")
    assert shown.count(">bbbbbbbbbbbb</code>") == 1


# -------------------------------------------------- Run Diagnosis
def test_run_is_greyed_with_a_bubble_and_a_reason_when_no_model_is_loaded():
    from src.webui.components.help import text_id

    run = dp.run_controls(_card(_no_model_status()), "idle")
    assert run["run_btn"]["interactive"] is False
    assert f'aria-describedby="{text_id("dx-run-no-model")}"' in run["run_cover"]
    assert 'class="shep-i shep-i-cover"' in run["run_cover"]
    assert dp.RUN_DISABLED_NO_MODEL in run["run_reason"]
    # B4: one reason, whoever reads it: the card says why, and who can load
    # one (its gated action). L7 SW-LK8: in the shared form every page says a
    # dimmed control's local cause in (`renderers.need_words`, the neutral mark in a
    # column of its own), never a ⊖ and words of this page's own.
    assert dp.RUN_DISABLED_NO_MODEL == r.need_words("load a model first")
    assert run["run_reason"] == r.marked_line("neutral", dp.RUN_DISABLED_NO_MODEL, control=dp.RUN_BTN)
    assert "⊖" not in run["run_reason"] and 'class="shep-reason"' in run["run_reason"]
    read_only = dp.run_controls(_card(_no_model_status(), operator=False), "idle")
    assert dp.RUN_DISABLED_NO_MODEL in read_only["run_reason"]
    assert "dx-run-no-model" in dp.TOPIC_HELP


def test_run_stays_on_for_a_served_model_and_an_unreadable_status_but_not_a_model_change():
    served = _status_serving(_served_identity())
    assert dp.run_controls(_card(served), "idle")["run_btn"]["interactive"] is True
    assert dp.run_controls(_card(None, "timed out (5 s)"), "idle")["run_cover"] == ""
    change = dp.run_controls(_card(_status_serving(_served_identity())), "confirming")
    assert change["run_btn"]["interactive"] is False
    assert dp.RUN_DISABLED_CHANGE in change["run_reason"] and "dx-run-change" in change["run_cover"]
    # While this page's Load reloads, the reason is the load's (the mockup's state 3).
    loading = dp.run_controls(_card(_status_serving(_served_identity())), "loading")
    assert loading["run_btn"]["interactive"] is False
    assert dp.RUN_DISABLED_LOADING in loading["run_reason"]
    assert "dx-run-loading" in loading["run_cover"] and "dx-run-loading" in dp.TOPIC_HELP


# -------------------------------------------------- the card's outputs and the timer
def test_the_card_sends_only_what_changed():
    state = _card(_status_serving(_served_identity()))
    first = dp.card_outputs(state, None, "idle")
    assert {"card_body", "badge", "run_btn", "change_btn"} <= set(first)
    again = dp.card_outputs(first["card_state"], None, "idle")
    assert set(again) == {"card_state"}


def test_the_timer_reads_only_while_diagnosis_is_shown_and_opens_no_checkpoint(monkeypatch):
    seen = []

    def read_card(state, request, *, open_checkpoints, reread=False, now=None):
        seen.append(open_checkpoints)
        return _card(_no_model_status())

    monkeypatch.setattr(dp, "read_card", read_card)
    assert dp.poll_card("datasets", None, None, "idle", {}, None) == {}
    out = dp.poll_card("clinical", None, None, "idle", {}, None)
    assert seen == [False] and "Not loaded" in out["card_body"]


# -------------------------------------------------- Change model…
def test_change_model_is_refused_with_the_reason_and_opens_nothing(monkeypatch):
    from tests.fixtures.operator_access import gradio_request, operator_request

    refused = dp.open_change(gradio_request())
    assert "Refused: " in refused["change_reason"]
    assert refused["change_drawer"]["visible"] is False
    allowed = dp.open_change(operator_request(monkeypatch))
    assert allowed["change_drawer"]["visible"] is True
    assert allowed["identity_drawer"]["visible"] is False
    outputs = dp._on_change_model(operator_request(monkeypatch))
    assert len(outputs) == len(dp.CHANGE_OUTPUTS)


def test_closing_the_change_drawer_drops_an_open_confirmation():
    closed = dp.close_change("confirming")
    assert closed["plan"] is None and closed["phase"] == "idle"
    assert closed["change_drawer"]["visible"] is False and closed["change_closed"] is True
    # Nothing inside the drawer is updated in the response that hides it (seen
    # in review: +738 detached elements per open and Cancel); the second step
    # resets the confirmation inside the hidden drawer.
    assert set(closed) == {"change_drawer", "plan", "phase", "change_closed"}
    reset = dp.reset_change(closed["change_closed"])
    assert reset["confirm"]["visible"] is False and reset["confirm_html"] == ""
    assert reset["list_reason"] == "" and reset["change_closed"] is False
    assert dp.reset_change(False) == {}


def test_a_running_reload_keeps_the_change_drawer_open():
    """The reload cannot be stopped and its outcome must be seen: a close that
    still finds the phase "loading" (one the page did not hold until the
    answer, `CLOSE_WHILE_LOADING`) keeps the drawer, the plan and the phase."""
    kept = dp.close_change("loading")
    assert kept == {"change_drawer": kept["change_drawer"], "change_closed": False}
    assert kept["change_drawer"]["visible"] is True
    assert dp.reset_change(kept["change_closed"]) == {}


@pytest.mark.parametrize("phase", ["confirming", "loading"])
def test_details_never_hide_a_model_change_in_progress(phase):
    """Seen in review: Details ›, Recorded tests › or the badge during a Load
    confirmation hid the change drawer and kept the phase, so Run Diagnosis
    stayed disabled ("finish or cancel the model change first") with no
    model change on screen."""
    state = _card(_status_serving(_served_identity()))
    for seg, section in (("model", "identity"), ("model", "evidence"), ("result", "identity")):
        out = dp.open_identity(state, _sample_result(), seg, section, phase)
        assert out == {"change_drawer": out["change_drawer"]}
        assert out["change_drawer"]["visible"] is True
    opened = dp.open_identity(state, _sample_result(), "model", "identity", "idle")
    assert opened["identity_view"]["open"] is True and opened["change_drawer"]["visible"] is False


def test_the_page_passes_the_model_change_phase_to_the_identity_drawer(monkeypatch):
    demo, _ctx = _build_tab(monkeypatch)
    phases = {fn.name: fn for fn in demo.fns.values()
              if fn.name in ("_open_details", "_open_result", "_card_link")}
    assert set(phases) == {"_open_details", "_open_result", "_card_link"}
    phase_states = [b for b in demo.blocks.values()
                    if isinstance(b, gr.State) and b.value == "idle"]
    for name, fn in phases.items():
        assert any(i in phase_states for i in fn.inputs), name


def test_this_pages_load_is_said_by_the_server_and_run_waits_for_its_answer(monkeypatch):
    """B4 (README §6, the note from A3b's review): the page's own "Loading
    <12 hex> for every session…" line folds into the server's Loading state,
    said once (`diagnosis_card.serving_state`, `loading_too`): the page draws
    no line of its own. Run Diagnosis is off with the load's reason in the
    step before the reload, and taken back after its answer, whatever it
    was."""
    plan = {"to": {"sha256": "e" * 64}}
    state = _card(_status_serving(_served_identity()))
    run_btn, cover, reason = dp.card_loading_outputs(plan, state)
    assert run_btn["interactive"] is False
    assert "dx-run-loading" in cover and dp.RUN_DISABLED_LOADING in reason
    assert dp.card_loading_outputs(None, state) == (gr.update(),) * 3
    # Review of B4 (finding 4): no help says diagnoses wait while a pipeline
    # reloads; the model in use keeps answering every session until the new
    # one is published (I5). Run here waits for this page's own answer.
    assert "Diagnoses wait" not in dp.TOPIC_HELP["dx-run-change"][1]
    run_btn, cover, reason = dp.card_loaded_outputs(state, "idle")
    assert run_btn["interactive"] is True and cover == "" and reason == ""
    assert not hasattr(dp, "loading_line_html")
    # The page as built: no line of its own; Run rides on the list's step
    # before the reload and is taken back by a step after its answer.
    demo, _ctx = _build_tab(monkeypatch)
    assert not any(getattr(b, "elem_id", None) == "shep-dx-card-loading"
                   for b in demo.blocks.values())
    run_button = next(b for b in demo.blocks.values()
                      if getattr(b, "elem_id", None) == "shep-dx-run-btn")
    (loading,) = _named(demo, "_loading")
    assert run_button in loading.outputs
    (confirm,) = _named(demo, "_confirm")
    after = [fn for fn in demo.fns.values() if fn.trigger_after == confirm._id]
    answered = [fn for fn in after if fn.name == "_reload_answered"]
    assert len(answered) == 1 and run_button in answered[0].outputs
    # The server's load is the card's, beside Serving while a model serves.
    reloading = dp.card_outputs(_card({**_status_serving(_served_identity()), "loading": True}),
                                None, "loading")
    assert reloading["card_body"].count("Loading") == 1
    assert "for every session" not in reloading["card_body"]


def _page_steps(demo, request):
    """Call the page's events as the page does: each with the values its
    inputs hold now (a State's as last written, else as built), and the
    request last when it takes one; what each writes is kept for the next."""
    import inspect

    values = {b._id: getattr(b, "value", None) for b in demo.blocks.values()}

    def run(fn):
        args = [values[b._id] for b in fn.inputs]
        if "request" in inspect.signature(fn.fn).parameters:
            args.append(request)
        out = fn.fn(*args)
        pairs = list(out.items()) if isinstance(out, dict) else list(zip(fn.outputs, out,
                                                                         strict=True))
        for block, value in pairs:
            if not (isinstance(value, dict) and value.get("__type__") == "update"):
                values[block._id] = value
        return {block._id: value for block, value in pairs}

    return values, run


def test_a_refused_reload_leaves_the_card_on_this_page_saying_the_refusal(monkeypatch):
    """Load › Reload refused (the flow at 14e035d: the service on device auto,
    no CUDA): the drawer said "Not reloaded; the model in use is unchanged.
    …" while the card on the same page still read "○ Not loaded Nothing has
    been loaded since the service started"; a page opened afterwards read
    "✕ Load refused at …". The card shows the status's last load outcome,
    which a refusal changes without changing what is served: the card is
    read again after every answer of this page's Reload, while the shared
    "served model changed" trigger is left as it was (it means what is
    served changed) and no change notice is raised. The steps run as the
    page chains them: the page's read, the step before the reload, the
    confirmed Load (a stand-in reload that refuses), then every step chained
    on its answer and, had it changed, the trigger's listeners."""
    from src.webui.components import diagnosis_card as card
    from src.webui.components import model_list as ml
    from tests.fixtures.operator_access import operator_request

    demo, ctx = _build_tab(monkeypatch)
    lead = ("Serving device 'auto' requires CUDA, which is not available here. On a "
            "development host, start the service with the CPU device (Settings › Stop service)")
    reads = [{"initialized": False, **_NOT_LOADED, "not_serving": {
        "state": "not_loaded", "lead": "Nothing has been loaded since the service started",
        "at": None, "model_sha12": None}}]
    asked = []
    monkeypatch.setattr(card, "read_status_within",
                        lambda *a, **k: asked.append(1) or (reads[-1], None))
    monkeypatch.setattr(card, "served_facts", lambda status, **kw: {
        "key": card.served_key(status), "operator": kw.get("operator"), "workspaces": [],
        "serving": None, "item": None, "item_problem": None, "recorded": None, "trained": None})

    def refused_reload(plan, request):
        reads.append({"initialized": False, **_NOT_LOADED,
                      "not_serving_reason": f"No model is loaded: the last load of model "
                                            f"1e20694dcae4 was refused: {lead}",
                      "not_serving": {"state": "load_refused", "lead": lead,
                                      "at": "2026-07-07T16:00:00+00:00",
                                      "model_sha12": "1e20694dcae4"}})
        return ml.LoadStep(None, ml._outcome("grey", "Not reloaded. The model in use is "
                                             "unchanged.", lead), "", None, False)

    monkeypatch.setattr(ml, "finish_load", refused_reload)
    by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    body, run_why = by_id["shep-dx-card-body"]._id, by_id["shep-dx-run-why"]._id
    request = operator_request(monkeypatch)
    values, run = _page_steps(demo, request)
    (opened,) = [fn for fn in _named(demo, "_card_refresh") if (demo._id, "load") in fn.targets]
    assert "Nothing has been loaded since the service started" in run(opened)[body]
    (loading,) = _named(demo, "_loading")
    values[loading.inputs[0]._id] = {"to": {"sha256": "1e20694dcae4" + "0" * 52}, "from": {}}
    run(loading)
    (confirm,) = _named(demo, "_confirm")
    answered = run(confirm)
    assert "Not reloaded. The model in use is unchanged." in answered[confirm.outputs[2]._id]
    assert answered[ctx.served_model_changed._id] == gr.update(), "nothing served changed"
    drawn = {}
    for fn in [fn for fn in demo.fns.values() if fn.trigger_after == confirm._id and fn.fn]:
        drawn.update(run(fn))
    assert body in drawn, "the card is read again after the refused reload's answer"
    assert "Load refused" in drawn[body] and "Nothing has been loaded" not in drawn[body]
    assert "requires CUDA" in drawn[body]
    assert dp.RUN_DISABLED_NO_MODEL in drawn[run_why]
    card_state = opened.inputs[0]
    assert values[card_state._id]["change"] is None, "no change notice: the same is served"
    # A Load that changed what is served sets the trigger, whose listener
    # reads the card: read once, not again by the answer's own step.
    def reloaded(plan, request):
        reads.append(_status_serving(_served_identity()))
        return ml.LoadStep(None, ml._outcome("ok", "Reloaded."), "", "e" * 64, True)

    monkeypatch.setattr(ml, "finish_load", reloaded)
    run(loading)
    token = run(confirm)[ctx.served_model_changed._id]
    assert isinstance(token, str) and token.startswith("e" * 64 + "@")
    asked.clear()
    drawn = {}
    for fn in [fn for fn in demo.fns.values() if fn.fn and (
            fn.trigger_after == confirm._id
            or (ctx.served_model_changed._id, "change") in fn.targets)]:
        drawn.update(run(fn))
    assert len(asked) == 1 and "Serving" in drawn[body]


def test_the_compare_link_keeps_each_arrow_with_its_word(monkeypatch):
    """M5-3: at 1440 x 900 "Compare in Research › Models ›" left its last "›"
    alone on a line; each is held to the word before it."""
    assert dp.COMPARE_LINK == "Compare in Research\u00a0› Models\u00a0›"
    demo, _ctx = _build_tab(monkeypatch)
    link = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "shep-dx-compare")
    assert dp.COMPARE_LINK in link.value and "Models ›" not in link.value


def test_closing_the_change_drawer_resets_it_in_a_second_step(monkeypatch):
    demo, _ctx = _build_tab(monkeypatch)
    drawer = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "shep-dx-change")
    inside = {b for b in demo.blocks.values()
              if getattr(b, "elem_id", None) in ("shep-models-clinical-confirm",
                                                 "shep-models-clinical-reason")}
    assert len(inside) == 2
    for name in ("_close_change_drawer", "_cancel_change"):
        (closing,) = _named(demo, name)
        assert drawer in closing.outputs and not inside & set(closing.outputs), name
        reset = next(fn for fn in demo.fns.values() if fn.trigger_after == closing._id)
        assert reset.name == "_reset_change" and inside <= set(reset.outputs)


def test_while_a_reload_runs_the_drawer_closes_at_once_and_its_close_follows_the_answer(
        monkeypatch):
    """M5-3 review: Close and × did nothing while the reload held the server,
    then closed the drawer after it in no fixed order with its answer. Close,
    × and Cancel now hide the whole drawer at once in the page (the card keeps
    its "Loading …" line); × is clicked for the server after the answer;
    "Change model…" shows the drawer again meanwhile; and each close ends
    with the list's page step that drops the page's own hiding."""
    from src.webui.components import model_list as ml
    from src.webui.components.help import as_json_for_script

    demo, _ctx = _build_tab(monkeypatch)
    guard = ml.load_guard("shep-models-clinical", dp.CLOSE_WHILE_LOADING)
    assert guard["hide"] == "#shep-dx-change" and guard["then"] == "#shep-dx-change-close button"
    assert guard["closers"] == ["#shep-models-clinical-keep", "#shep-dx-change-close button",
                                "#shep-dx-change-cancel"]
    assert guard["openers"] == ["#shep-dx-change-btn"]
    (loading,) = _named(demo, "_loading")
    assert as_json_for_script(guard) in loading.js
    blocks = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    assert {"shep-dx-change", "shep-dx-change-cancel", "shep-dx-change-btn",
            "shep-models-clinical-keep"} <= set(blocks)
    assert '<button type="button" class="shep-dx-close" data-key="close"' in \
        blocks["shep-dx-change-close"].value
    for name in ("_close_change_drawer", "_cancel_change"):
        (closing,) = _named(demo, name)
        reset = next(fn for fn in demo.fns.values() if fn.trigger_after == closing._id)
        done = next(fn for fn in demo.fns.values() if fn.trigger_after == reset._id)
        assert done.fn is None and done.js == ml.load_closed_js("shep-models-clinical"), name


# -------------------------------------------------- the candidates and the details
def test_values_from_the_api_are_escaped_in_the_table_and_the_details():
    result = _sample_result()
    evil = "<img src=x onerror=alert(1)>"
    result["candidates"][0].update(disease_name=evil, supporting_genes=[evil],
                                   matching_phenotypes=[evil])
    result["candidates"][0]["evidence_package"].update(summary=evil, direct_paths=[[evil, "b"]])
    html = (dp.results_body_html(result, 1)
            + dp.details_header_html(result["candidates"][0], "disease_task/v1")
            + dp.evidence_html(result["candidates"][0]) + dp.paths_html(result["candidates"][0])
            + dp.phenotypes_html(result["candidates"][0]))
    assert "<img" not in html and "&lt;img src=x onerror=alert(1)&gt;" in html


def test_a_response_that_does_not_name_its_kind_shows_no_candidates(monkeypatch, status_read):
    result = _sample_result()
    del result["result_kind"]
    assert dp.KIND_NOT_REPORTED in dp.results_body_html(result, 1)
    assert "<table" not in dp.results_body_html(result, 1)
    _, records, _ = _csv_records(dp._build_results_csv(result))
    assert records == []
    report = dp._build_results_report_md(result)
    assert report.count(dp.KIND_NOT_REPORTED) == 1 and ".." not in report
    # The page selects nothing and exports nothing for the candidates it hides.
    monkeypatch.setattr(dp, "_call_diagnose", lambda **kw: dict(result))
    out = _run("HP:0001250")
    assert out["selected"] is None
    _no_file(out["export_csv"], True)
    _no_file(out["export_report"], True)


@pytest.mark.parametrize("kind", ["gnn_ranking/v1", "path_reasoning/v1", "demo/v1"])
def test_a_kind_the_page_does_not_know_shows_no_candidates(kind):
    """A kind this page does not know (a newer API, or one retired in K7 that
    an old server may still send) is treated like an absent kind on every
    surface: the notice, no table, no CSV row; the report keeps the raw value
    it was given."""
    result = _sample_result()
    result["result_kind"] = kind
    body = dp.results_body_html(result, 1)
    assert dp.KIND_NOT_REPORTED in body and "<table" not in body
    assert dp.kind_label(result) == dp.KIND_NOT_REPORTED
    _, records, _ = _csv_records(dp._build_results_csv(result))
    assert records == []
    report = dp._build_results_report_md(result)
    assert report.count(dp.KIND_NOT_REPORTED) == 1 and "### #1" not in report
    assert f"`{result['result_kind']}` (not readable here)" in report


def test_the_score_help_stays_within_its_budget():
    """The skill's §7 budget (about 60-80 words) and §5's sentence limit, a
    list item (a line of the bubble's grammar, L7 FX-3) one sentence."""
    text = dp.TOPIC_HELP["dx-score"][1]
    assert len(text.split()) <= 80
    assert max(len(s.split()) for s in re.split(r"(?<=[.!?])\s+|\n", text)) <= 25


def test_a_missing_count_or_time_is_never_written_as_zero():
    """No evidence package (explanations off): the CSV's path counts are empty,
    not 0; a missing inference time is left out of the report, not 0.0."""
    result = _sample_result()
    for candidate in result["candidates"]:
        candidate["evidence_package"] = None
    del result["inference_time_ms"]
    _, records, _ = _csv_records(dp._build_results_csv(result))
    assert {r["num_direct_paths"] for r in records} == {""}
    assert "Inference time" not in dp._build_results_report_md(result)

def test_a_selected_row_shows_its_details_with_its_counts():
    out = dp.select_candidate(_sample_result(), "evidence", "2")
    assert out["selected"] == 2 and "Other disease" in out["details_hd"]
    choices = dp.segment_choices(_sample_result()["candidates"][0])
    assert choices == [("Evidence", "evidence"), ("Explanation", "explanation"),
                       ("Matching phenotypes 1", "phenotypes"), ("Paths 1", "paths")]
    assert dp.select_candidate(_sample_result(), "evidence", "99") == {}
    paths = dp.details_outputs(_sample_result(), 1, "paths")
    assert "MONDO:0011073" in paths["details_html"]["value"]
    # The Explanation view: its lead from the result (the HTML view), the
    # written explanation whole under its fold (the Markdown view, R-1b).
    explanation = dp.details_outputs(_sample_result(), 1, "explanation")
    assert dp.VIEW_OFF not in explanation["details_md"]["elem_classes"]
    assert explanation["details_md"]["value"] == "Because ..."
    assert dp.VIEW_OFF not in explanation["details_html"]["elem_classes"]
    assert dp.EXPLANATION_FOLD in explanation["details_html"]["value"]


#: What may still be shown or hidden with ``visible``: the two drawers (whole
#: columns) and Details › (which changes only with what is served).
_VISIBLE_ALLOWED = {"identity_drawer", "change_drawer", "details_btn"}


def _shown(update):
    return dp.VIEW_OFF not in update["elem_classes"]


def _assert_views_switch_by_class(out):
    """Seen in review: switching ``visible`` on single components (+77 and +114
    detached elements per switch) and updating a component in the response
    that hides its column (+738) leave detached page elements in Gradio 6.30.
    The views are shown and hidden by a class instead, which keeps them
    mounted, and a hidden view is not rendered."""
    for name, value in out.items():
        if not isinstance(value, dict):
            continue
        if "visible" in value:
            assert name in _VISIBLE_ALLOWED, name
        if "elem_classes" in value:
            assert value["elem_classes"], name          # never empty (ignored by Gradio)
            if not _shown(value):
                assert set(value) == {"__type__", "elem_classes"}, (name, value)


def test_the_details_switch_views_by_class():
    result = _sample_result()
    for rank in (None, 1, 2):
        for segment in ("evidence", "explanation", "phenotypes", "paths"):
            out = dp.details_outputs(result, rank, segment)
            _assert_views_switch_by_class(out)
            assert _shown(out["details_seg"]) is (rank is not None)
            # The HTML view always; the Markdown view is the Explanation
            # view's written explanation, under its fold (R-1b).
            written = (rank is not None and segment == "explanation"
                       and bool(result["candidates"][rank - 1].get("explanation")))
            assert _shown(out["details_html"]) and _shown(out["details_md"]) is written
            assert "shep-html" in out["details_html"]["elem_classes"]
    _assert_views_switch_by_class(dp.select_candidate(result, "explanation", "1"))


def test_the_identity_drawer_switches_views_by_class():
    state = _card(_status_serving(_served_identity()))
    result = _produced()
    for seg in ("model", "result"):
        view = {"open": True, "seg": seg, "section": "identity"}
        out = dp.identity_outputs(view, state, result)
        _assert_views_switch_by_class(out)
        assert _shown(out["id_model"]) is (seg == "model")
        assert _shown(out["id_result_html"]) is (seg == "result")
        assert "id_result_md" not in out
        _assert_views_switch_by_class(dp.card_outputs(state, result, "idle", view))
    _assert_views_switch_by_class(dp.open_identity(state, result, "result"))


def test_the_views_start_as_their_first_update_leaves_them(monkeypatch):
    """The built components' classes are the ones `view_update` sends for the
    first screen (no result): the segmented control and the explanation
    hidden, the identity drawer on "Model in use"."""
    demo, _ctx = _build_tab(monkeypatch)
    by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    first = dp.details_outputs(None, None)
    for elem_id, name in (("shep-dx-seg", "details_seg"), ("shep-dx-details-body", "details_html"),
                          ("shep-dx-explanation", "details_md")):
        assert list(by_id[elem_id].elem_classes) == first[name]["elem_classes"], elem_id
    model = dp.identity_outputs({"open": True, "seg": "model"},
                                _card(_status_serving(_served_identity())), None)
    for elem_id, name in (("shep-dx-id-model", "id_model"),
                          ("shep-dx-id-result", "id_result_html")):
        assert list(by_id[elem_id].elem_classes) == model[name]["elem_classes"], elem_id
    for block in demo.blocks.values():
        if getattr(block, "elem_id", "") in ("shep-dx-seg", "shep-dx-details-body",
                                              "shep-dx-explanation", "shep-dx-id-model",
                                              "shep-dx-id-result"):
            assert block.visible is True


# -------------------------------------------------- the model in use (identity drawer)
def test_the_model_in_use_shows_the_boundary_for_what_is_loaded():
    html = dp.model_identity_html(_card(_status_serving(_served_identity())))
    assert _on_page(_CLAIM_BOUNDARY) in html and _NOT_A_DEVICE not in html
    assert _on_page(_NOTHING_CHECKED_LOADED) not in html
    assert "Synthetic workspace: not a clinical result." in html
    # The sentence names the mark the served facts show a verified part by.
    assert "✓" not in html and r.status_mark("ok", "verified") in html.split("shep-dx-boundary")[0]


def test_a_model_in_use_with_nothing_marked_says_nothing_was_checked():
    html = dp.model_identity_html(_card(_status_serving(_parts_left_out())))
    assert html.index(_on_page(_CLAIM_BOUNDARY)) < html.index(_on_page(_NOTHING_CHECKED_LOADED))
    assert _on_page(_NOTHING_CHECKED) not in html and _CHECKS_NOT_REPORTED not in html


_STATUS_IDENTITIES = {**_IDENTITIES, "parts_left_out": _parts_left_out}


@pytest.mark.parametrize("name", sorted(_STATUS_IDENTITIES))
def test_the_model_in_use_and_the_report_agree_on_whether_anything_was_checked(name):
    """The drawer adds the qualifier exactly when the report's identity table
    does, for every served identity (one rule, `_claim_boundary_lines`)."""
    make = _STATUS_IDENTITIES[name]
    html = dp.model_identity_html(_card(_status_serving(make())))
    section = _report_section(dp._build_results_report_md(_result_with(make())))
    nothing_marked = "✓" not in "".join(row[1] for row in _table_rows(section))

    assert (_NOTHING_CHECKED in section) is nothing_marked
    assert (_on_page(_NOTHING_CHECKED_LOADED) in html) is nothing_marked
    assert _on_page(_CLAIM_BOUNDARY) in html and _CLAIM_BOUNDARY in section


def test_a_status_without_an_identity_says_so():
    status = _status_serving(_served_identity())
    del status["served_identity"]
    state = _card(status)
    assert "The status did not say what is served." in dp.card.body_html(state)
    assert _CHECKS_NOT_REPORTED in dp.model_identity_html(state)


def test_the_panel_no_longer_reads_a_model_version():
    from pathlib import Path

    assert "model_version" not in Path(dp.__file__).read_text(encoding="utf-8")



def test_a_code_chip_in_this_result_is_text_in_its_line():
    """M5-3: Gradio draws a Markdown code chip as an inline flex box, before
    which a line may break, and the rule broke anywhere inside it: "Knowledge
    graph (" / "kg.json)". The chip is inline text, breaking only where it
    must."""
    start = dp.PAGE_CSS.index("#shep-dx-id-result code {")
    rule = dp.PAGE_CSS[start:dp.PAGE_CSS.index("}", start)]
    assert "display: inline;" in rule and "word-break: normal" in rule
    assert "break-all" not in rule


# -------------------------------------------------- Diagnosis by task (K6 decision 15)
# A gene task model ranks the request's candidate genes; a patients-like-me
# model ranks a registered reference cohort version's patients. The page offers
# the served task's input, sends it only to its task, and draws both kinds'
# rows, details and exports escaped (README §8, "In scope for the UI").
VERSION_SHA = _digest("cohort.json")
SAMPLES_SHA = _digest("reference_samples.json")
_EVIL = "<img src=x onerror=alert(1)>"
_EVIL_SHOWN = "&lt;img src=x onerror=alert(1)&gt;"


def _task_identity(mode):
    """What the API sends for a finetuned bundle of `mode`: no table (the gene
    model's distances computed from its view), the gene model's own η."""
    identity = _served_identity(origin="files")
    identity["scoring_mode"] = mode
    identity["shortest_paths"] = {"state": "computed" if mode == "gene_task" else "absent"}
    identity["settings"] = _settings(eta=0.5 if mode == "gene_task" else None)
    return identity


def _version(label, binding="bound", problem=None):
    """A reference cohort version as the card lists it
    (`diagnosis_card.reference_cohorts`)."""
    words = {"bound": "bound to this graph",
             "another": "mapped against another graph (node_features differ)",
             "changed": "not bound: its files changed after the import",
             "unknown": "the version cannot be read"}
    return {"label": label, "manifest_sha256": None if problem else VERSION_SHA,
            "problem": problem, "binding": "unknown" if problem else binding,
            "binding_words": words["unknown" if problem else binding]}


def _cohorts(*versions, problem=None):
    return {"versions": list(versions), "problem": problem}


def _task_card(mode, cohorts=None, *, operator=True):
    """The card's state serving a task model of `mode`, its facts holding
    `cohorts` (the reference cohort versions, for patients-like-me)."""
    from datetime import datetime

    return dp.card.advance(None, _status_serving(_task_identity(mode)), None,
                           now=datetime.fromisoformat(_NOW), operator=operator, d8_short=None,
                           open_checkpoints=False, facts=lambda s, **k: {
                               "key": dp.card.served_key(s), "operator": operator,
                               "workspaces": [], "serving": None, "item": None,
                               "item_problem": None, "recorded": None, "trained": None,
                               "cohorts": cohorts})


def _gene_result():
    """A `gene_task/v1` result as the API sends it (`GeneTaskResponse`)."""
    return {
        "result_kind": "gene_task/v1", "result_schema_version": 3, "session_id": "sess_g",
        "patient_id": "pt_g", "timestamp": "2026-07-07T16:00:00Z",
        "served_identity": _task_identity("gene_task"),
        "phenotype_input": {"received": 1, "unknown": [], "repeats_removed": 0,
                            "used": ["HP:0001250"]},
        "tie_policy": "score-desc-then-view-id-asc/v1", "sp_bounds": [1.0, 6.84],
        "inference_time_ms": 12.0, "summary": "Found 2 candidate genes",
        "warnings": ["2 of 3 candidate genes scored; 1 map to no gene"],
        "_query_phenotypes": ["HP:0001250"],
        "_query_candidate_genes": ["SCN1A", "disgenet:PTEN", "NOT_A_GENE"],
        "candidates": [
            {"rank": 1, "gene_id": "disgenet:SCN1A", "gene_name": "SCN1A", "score": 0.61,
             "embsim": 0.4, "sp_similarity": 0.82, "mean_distance": 1.5},
            {"rank": 2, "gene_id": "disgenet:PTEN", "gene_name": "PTEN", "score": -0.2,
             "embsim": -0.3, "sp_similarity": -0.1, "mean_distance": 4.0}],
    }


def _patients_result():
    """A `patients_like_me/v1` result (`PatientsLikeMeResponse`): a patient
    with a recorded diagnosis and causal gene, and one with neither."""
    return {
        "result_kind": "patients_like_me/v1", "result_schema_version": 3, "session_id": "sess_p",
        "patient_id": "pt_p", "timestamp": "2026-07-07T16:00:00Z",
        "served_identity": _task_identity("patients_like_me"),
        "phenotype_input": {"received": 1, "unknown": [], "repeats_removed": 0,
                            "used": ["HP:0001250"]},
        "tie_policy": "similarity-desc-then-case-id-asc/v1",
        "reference_cohort": {"label": "reference-1", "version_sha256": VERSION_SHA,
                             "samples_sha256": SAMPLES_SHA, "patients": 12},
        "inference_time_ms": 9.0, "summary": "Found 2 similar patients", "warnings": [],
        "_query_phenotypes": ["HP:0001250"],
        "candidates": [
            {"rank": 1, "case_id": "case-07", "similarity": -0.12,
             "phenotypes": ["HP:0001250", "HP:0001263"], "disease_id": "mondo:MONDO:0011073",
             "disease_name": "Dravet syndrome", "causal_genes": ["SCN1A"]},
            {"rank": 2, "case_id": "case-02", "similarity": -0.5, "phenotypes": ["HP:0002376"],
             "disease_id": None, "disease_name": None, "causal_genes": []}],
    }


@pytest.mark.parametrize("mode, genes, cohort, explanations", [
    ("gene_task", True, False, False), ("patients_like_me", False, True, False),
    ("disease_task", False, False, True)])
def test_the_inputs_follow_the_served_task(mode, genes, cohort, explanations):
    """1: Candidate genes for a gene task model, Reference cohort for a
    patients-like-me model, neither otherwise; Explanations for a disease
    task model only (B4 (3): each task asks only for its own inputs: a gene's
    or a reference patient's rows carry no explanation); each shown by its
    container's class (`view_update`), never `visible`."""
    state = _task_card(mode, _cohorts(_version("reference-1")))
    out = dp.card_outputs(state, None, "idle")
    assert _shown(out["genes_box"]) is genes and _shown(out["cohort_box"]) is cohort
    assert _shown(out["explanations_box"]) is explanations
    _assert_views_switch_by_class(out)
    assert ("cohort" in out) is cohort
    for state in (_card(_no_model_status()), _card(None, "timed out (5 s)")):
        out = dp.card_outputs(state, None, "idle")
        assert not _shown(out["genes_box"]) and not _shown(out["cohort_box"])
        assert _shown(out["explanations_box"])


def _sent(monkeypatch, result):
    """`_self_request` answered with `result`; returns the payloads sent."""
    sent = []

    class _Ok:
        def raise_for_status(self):
            return None

        def json(self):
            return dict(result)

    monkeypatch.setattr(dp, "_self_request",
                        lambda method, path, **kw: sent.append(kw["json"]) or _Ok())
    return sent


def test_each_task_gets_only_its_own_input(monkeypatch, status_read):
    """2: the gene list goes to a gene task model, split on whitespace, commas
    and semicolons with order, repeats and case kept; the reference cohort
    label to a patients-like-me model; neither to any other model."""
    genes = "SCN1A\ndisgenet:PTEN, ;scn1a  "
    sent = _sent(monkeypatch, _gene_result())
    out = dp.diagnose("HP:0001250", "", 10, True, _task_card("gene_task"), "idle", {}, None,
                      genes_text=genes, cohort="reference-1")
    assert sent[-1]["candidate_genes"] == ["SCN1A", "disgenet:PTEN", "scn1a"]
    assert "reference_cohort" not in sent[-1]
    # Explanations is a disease task model's own option (B4): never asked
    # of a gene task model, whatever the hidden box holds.
    assert sent[-1]["include_explanations"] is False
    assert out["results_state"]["_query_candidate_genes"] == ["SCN1A", "disgenet:PTEN", "scn1a"]
    sent = _sent(monkeypatch, _patients_result())
    dp.diagnose("HP:0001250", "", 10, True,
                _task_card("patients_like_me", _cohorts(_version("reference-1"))), "idle", {},
                None, genes_text=genes, cohort="reference-1")
    assert sent[-1]["reference_cohort"] == "reference-1" and "candidate_genes" not in sent[-1]
    assert sent[-1]["include_explanations"] is False
    for state in (_task_card("disease_task"), _card(_status_serving(_served_identity()))):
        sent = _sent(monkeypatch, _sample_result())
        dp.diagnose("HP:0001250", "", 10, True, state, "idle", {}, None, genes_text=genes,
                    cohort="reference-1")
        assert "candidate_genes" not in sent[-1] and "reference_cohort" not in sent[-1]
        assert sent[-1]["include_explanations"] is True


def test_an_empty_gene_list_is_said_at_the_click_and_nothing_is_asked(monkeypatch, status_read):
    """3: a gene task model with no candidate genes: a notice, no API call."""
    monkeypatch.setattr(dp, "_call_diagnose", lambda **kw: pytest.fail("the API was called"))
    out = dp.diagnose("HP:0001250", "", 10, True, _task_card("gene_task"), "idle", {}, None,
                      genes_text=" ,; \n")
    assert dp.NO_CANDIDATE_GENES in out["results_body"] and out["results_state"] is None
    _no_file(out["export_csv"], "hidden")
    assert status_read["reads"] == []


def test_run_waits_for_a_readable_reference_cohort_version():
    """4: a patients-like-me model with a registry problem, no version or no
    readable version: Run off, with the reason visible in its own words per
    cause, saying who can act (skill §9), and its registered topic; the
    registry setting's own words (its name, a command's flag) are an
    operator's and never reach the reason, read-only or not (skill §5). A
    readable version turns Run on."""
    from src.config.server_settings import cohort_registry
    from src.webui.components.help import text_id

    unset = cohort_registry(environ={}).problem
    assert "SHEPHERD_REGISTRY" in unset and "--registry" in unset
    for cohorts, words in ((_cohorts(problem=unset), dp.NO_COHORT_REGISTRY),
                           (_cohorts(problem="the cohort registry could not be listed"),
                            dp.NO_COHORT_REGISTRY),
                           (_cohorts(), dp.NO_COHORT_VERSION),
                           (_cohorts(_version("torn-1", problem="<registry>/versions/torn-1 has "
                                                                 "no cohort.json")),
                            dp.NO_READABLE_VERSION),
                           (None, dp.NO_COHORT_VERSION)):
        for operator in (True, False):
            run = dp.run_controls(_task_card("patients_like_me", cohorts, operator=operator),
                                  "idle")
            assert run["run_btn"]["interactive"] is False
            assert run["run_reason"] == r.marked_line(
                "neutral", f"{dp.RUN_DISABLED_NO_COHORT} {words}", control=dp.RUN_BTN)
            assert "operator" in words and "SHEPHERD_" not in run["run_reason"]
            assert "--registry" not in run["run_reason"] and "<registry>" not in run["run_reason"]
            assert f'aria-describedby="{text_id("dx-run-no-cohort")}"' in run["run_cover"]
    assert "dx-run-no-cohort" in dp.TOPIC_HELP
    # The cover's bubble explains this reason to whoever reads it (a clinician
    # too): the registry setting's own words stay off it (K6 closing review).
    help_text = " ".join(dp.TOPIC_HELP["dx-run-no-cohort"])
    assert "SHEPHERD_" not in help_text and "--registry" not in help_text
    assert "the server's cohort registry setting" in help_text
    # The empty select says what it holds, not that the user should pick.
    assert dp.cohort_info(_cohorts(problem=unset), None) == "No version is listed."
    ready = _task_card("patients_like_me", _cohorts(_version("other-1", "another"),
                                                    _version("reference-1")))
    assert dp.run_controls(ready, "idle")["run_btn"]["interactive"] is True
    # Another model is never gated on cohorts.
    assert dp.run_controls(_task_card("gene_task"), "idle")["run_btn"]["interactive"] is True
    assert dp.run_controls(_task_card("patients_like_me", _cohorts()), "confirming")[
        "run_reason"].count(dp.RUN_DISABLED_CHANGE) == 1


def _assert_options_tell_versions_apart(options):
    """Every option telling its version from every other listed one (the gate's: options told
    apart): read as a pattern (the mark dropped, each "…" standing for hidden characters) it
    fits its own label and no other; so the texts are unique too. Its length of at most 40
    characters and its one separator are copy review, reported (LR-S O1)."""
    from tests.fixtures.review import review_options

    labels = [value for _text, value in options]
    review_options("reference cohort options", [text for text, _label in options], r.OPTION_CHARS)
    for text, label in options:
        shown = text.split(" · ")[0]
        pattern = ".*".join(re.escape(piece) for piece in shown.split("…"))
        assert [other for other in labels if re.fullmatch(pattern, other)] == [label], text


def test_long_reference_cohort_labels_show_the_part_that_tells_them_apart():
    """5 (options): labels over 40 characters that share their start and end
    show where they differ (the date, the version token), bound or marked;
    a label told apart by its middle cut keeps it."""
    v1 = "hospital_a_rare_disease_reference_v1_cohort_2026_10_import"
    v2 = v1.replace("_v1_", "_v2_")
    first, second = (f"cohort_2026_10_{day}_hospital_a_rare_disease_reference_import"
                     for day in ("01", "15"))
    options, _chosen = dp.cohort_choices(_cohorts(_version(v1), _version(v2), _version(first),
                                                  _version(second, "another")), None)
    _assert_options_tell_versions_apart(options)
    texts = [text for text, _value in options]
    assert texts[:2] == ["…v1_cohort_2026_10_import", "…v2_cohort_2026_10_import"]
    assert texts[2] == "cohort_2026_10_01_ho…se_reference_import"
    assert texts[3] == "…15_hospital_a_rare_dis… · another graph"


def test_a_cohort_option_never_cuts_inside_a_character_drawn_from_several_code_points():
    """B72-N4 on the Reference cohort options, which try every middle cut
    (`renderers.cut_at`, the shared cut) and a cut led by where two labels
    differ: a ZWJ family emoji (five code points, one character) stays whole
    beside a "…" or is left out whole. Before, the options' own cut sliced by
    code point: the middle cut kept a lone MAN ("cohort-aaaaaaaaaaaa👨…") and
    the cut led by "v1" ended on MAN and a joiner."""
    family = "\U0001F468‍\U0001F469‍\U0001F467"
    alone = "cohort-" + "a" * 12 + family + "b" * 30
    told = ["a" * 25 + f"-v{i}-" + "b" * 33 + family + "c" * 20 for i in (1, 2)]
    expected = {alone: "cohort-" + "a" * 12 + "…" + "b" * 20,
                told[0]: "…v1-" + "b" * 33 + "…", told[1]: "…v2-" + "b" * 33 + "…"}
    for labels in ([alone], told):
        options, _chosen = dp.cohort_choices(_cohorts(*(_version(label) for label in labels)),
                                             None)
        _assert_options_tell_versions_apart(options)
        for text, label in options:
            assert family in text or not set(family) & set(text), text
            assert text == expected[label], text


def test_the_reference_cohort_options_are_short_unique_and_keep_the_full_label():
    """5: every option at most 40 characters, unique, with at most one
    separator; the values are the full labels; "another graph" and "cannot
    be read" marked; the default the first bound version, a current value
    kept while listed."""
    long_a = "a" * 30 + "-left-" + "z" * 28
    long_b = "a" * 30 + "-rght-" + "z" * 28
    assert len(long_a) == len(long_b) == 64
    cohorts = _cohorts(_version(long_a, "another"), _version(long_b, "another"),
                       _version("torn-1", problem="x"), _version("reference-1"),
                       _version("reference-2"))
    options, chosen = dp.cohort_choices(cohorts, None)
    texts, values = [t for t, _v in options], [v for _t, v in options]
    assert values == [long_a, long_b, "torn-1", "reference-1", "reference-2"]
    _assert_options_tell_versions_apart(options)
    assert texts[0].endswith(" · another graph") and "…" in texts[0]
    # Two long labels that differ only inside the middle cut: each option leads
    # with the token where it differs (skill §8: the distinguishing token first).
    assert texts[0] == "…left-" + "z" * 17 + "… · another graph"
    assert texts[1] == "…rght-" + "z" * 17 + "… · another graph"
    assert texts[2] == "torn-1 · cannot be read" and texts[3] == "reference-1"
    assert chosen == "reference-1"
    assert dp.cohort_choices(cohorts, "reference-2")[1] == "reference-2"
    assert dp.cohort_choices(cohorts, "gone")[1] == "reference-1"
    assert dp.cohort_choices(_cohorts(_version("other-1", "another")), None)[1] == "other-1"
    assert dp.cohort_choices(_cohorts(_version("torn-1", problem="x")), None)[1] is None
    info = dp.cohort_info(cohorts, "reference-1")
    assert info == f"reference-1: version {VERSION_SHA[:12]}, bound to this graph"
    assert dp.cohort_info(cohorts, "torn-1") == "torn-1: cannot be read: x"
    # A version whose kept files changed after its import (UI-12) is marked,
    # never bound or chosen by default, its words under the select.
    changed = _cohorts(_version("edited-1", "changed"), _version("reference-1"))
    options, chosen = dp.cohort_choices(changed, None)
    assert options[0] == ("edited-1 · files changed", "edited-1") and chosen == "reference-1"
    assert dp.cohort_info(changed, "edited-1") == (
        f"edited-1: version {VERSION_SHA[:12]}, not bound: its files changed after the import")


def test_the_timer_never_redraws_the_reference_cohort_select_for_nothing():
    """5 (timer): a read with the same options sends no select update, and a
    user's pick (its `.input`) is not sent back by the next read."""
    cohorts = _cohorts(_version("reference-1"), _version("reference-2"))
    state = _task_card("patients_like_me", cohorts)
    first = dp.card_outputs(state, None, "idle", cohort=None)
    update = first["cohort"]
    assert update["value"] == "reference-1"
    assert update["choices"] == [("reference-1", "reference-1"), ("reference-2", "reference-2")]
    assert update["info"].startswith("reference-1: version ")
    again = dp.card_outputs(first["card_state"], None, "idle", cohort="reference-1")
    assert "cohort" not in again
    picked = dp.cohort_picked(None, again["card_state"], "reference-2")
    assert picked["cohort"]["info"].startswith("reference-2: version ")
    assert "value" not in picked["cohort"] and "results_state" not in picked
    # The pick writes no card state back over a read running beside it.
    assert "card_state" not in picked
    ticked = dp.card_outputs(again["card_state"], None, "idle", cohort="reference-2")
    assert "cohort" not in ticked and "genes_box" not in ticked
    # A pick after a result clears it, as edited phenotypes do.
    cleared = dp.cohort_picked(_patients_result(), again["card_state"], "reference-2")
    assert "Inputs changed" in cleared["results_body"] and cleared["results_state"] is None


def test_a_timer_read_racing_a_pick_never_redraws_the_reference_cohort_select():
    """5 (timer, a race): the slow timer runs outside the queue, so a read
    that started before a pick can write the card's state after the pick's
    event, and a read sent just after the pick can still get the state from
    before it. The select's cache holds the server's facts, never the user's
    pick: neither read sends the select again. Facts that change still do."""
    cohorts = _cohorts(_version("reference-1"), _version("reference-2"))
    before = dp.card_outputs(_task_card("patients_like_me", cohorts), None, "idle")["card_state"]
    dp.cohort_picked(None, before, "reference-2")
    late = dp.card_outputs(before, None, "idle", cohort="reference-1")
    assert "cohort" not in late
    assert "cohort" not in dp.card_outputs(late["card_state"], None, "idle", cohort="reference-2")
    assert "cohort" not in dp.card_outputs(before, None, "idle", cohort="reference-2")
    # The chosen version's facts change (now mapped against another graph).
    moved = _task_card("patients_like_me", _cohorts(_version("reference-1"),
                                                    _version("reference-2", "another")))
    update = dp.card_outputs({**moved, "rendered": late["card_state"]["rendered"]}, None, "idle",
                             cohort="reference-2")["cohort"]
    assert update["info"].startswith("reference-2: version ") and "another graph" in update["info"]
    assert "value" not in update


def test_the_task_inputs_are_never_run_outputs_and_clear_on_every_edit(monkeypatch):
    """6: the genes box and the select are inputs of Run Diagnosis, never its
    outputs; the card's reads show and fill them; every edit of the genes box
    (its `.change`: no handler writes the box, UI-15) and a pick of the select
    (`shell.picked`, never its `.change`, which a card update fires) clear the
    result; Clear empties the genes box too."""
    demo, _ctx = _build_tab(monkeypatch)
    blocks = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    genes, cohort = blocks["dx_candidate_genes"], blocks["dx_reference_cohort"]
    genes_box, cohort_box = blocks["shep-dx-genes-box"], blocks["shep-dx-cohort-box"]
    assert genes.label == "Candidate genes" and cohort.label == "Reference cohort"
    assert cohort.info is None and dp.VIEW_OFF in genes_box.elem_classes
    (run,) = _named(demo, "_run_diagnosis")
    assert genes in run.inputs and cohort in run.inputs
    assert not {genes, cohort, genes_box, cohort_box} & set(run.outputs)
    for name in ("_card_refresh", "_card_poll", "_card_reread", "_card_link"):
        for fn in _named(demo, name):
            assert {genes_box, cohort_box, cohort} <= set(fn.outputs), name
            assert genes not in fn.outputs, name
    triggers = {(fn.name, t) for fn in demo.fns.values() for t in fn.targets}
    assert ("_phenotypes_edited", (genes._id, "change")) in triggers
    assert not {t for _n, t in triggers if t == (genes._id, "input")}
    # The cohort's pick (`shell.picked`: once per option chosen, never on a
    # card's write of the select, never on a focus that chose nothing: G2).
    from src.webui import shell

    assert ("_cohort_picked", (shell.picked(cohort).__self__._id, "change")) in triggers
    assert not {t for _n, t in triggers if t == (cohort._id, "change")}
    clear = blocks["shep-dx-clear"]
    assert any(genes in fn.outputs for fn in demo.fns.values()
               if (clear._id, "click") in fn.targets)


def test_a_result_stays_only_while_the_inputs_are_the_ones_it_answered(monkeypatch,
                                                                       status_read):
    """UI-15 (B73): a run keeps the page's inputs generation as its request
    carried it (the count of the edits of the HPO box, the genes box and the
    cohort's pick, `INPUTS_HEAD`, `INPUTS_GEN_JS`); once its answer is
    written, the check run after it (`answered_inputs`, chained after Run
    Diagnosis with the generation as it is then) clears it as an edit does
    (`phenotypes_changed`) when an edit was made since, and changes nothing
    when none was, so the result keeps its model's identity. On fcc3dea
    there was no check: an edit made while the run was in flight left the
    answer, to the older query, under the edited box. (The page draws no
    such answer in the meantime: `tests/unit/test_diagnosis_stale_answer.py`,
    OPS-C-R3.)"""
    _sent(monkeypatch, _gene_result())
    out = dp.diagnose("HP:0001250", "", 10, True, _task_card("gene_task"), "idle", {}, None,
                      genes_text="SCN1A, PTEN", cohort=None, gen=3)
    result, state = out["results_state"], out["card_state"]
    assert result["_inputs_gen"] == 3
    assert dp.answered_inputs(result, state, 3) == {}
    # A generation that is not a count is none, which no answer is kept under.
    assert [dp.inputs_generation_of(v) for v in (None, "3", True, -1, 2.0, 4)] == [None] * 5 + [4]
    for edited in (4, 9, None):
        cleared = dp.answered_inputs(result, state, edited)
        assert cleared == dp.phenotypes_changed(result, state), edited
        assert cleared["results_state"] is None and "Inputs changed" in cleared["results_body"]
        _no_file(cleared["export_csv"], "hidden")
    assert dp.answered_inputs(None, state, 4) == {}
    # The wiring: chained after Run Diagnosis, outside the queue, the
    # generation read as it is then, the edit's outputs written.
    demo, _ctx = _build_tab(monkeypatch)
    blocks = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    (run,) = _named(demo, "_run_diagnosis")
    (check,) = _named(demo, "_answered_inputs")
    (edit,) = _named(demo, "_phenotypes_edited")
    assert check.trigger_after == run._id and check.queue is False
    assert check.inputs[2:] == [blocks["shep-dx-inputs-gen"]]
    assert check.outputs == edit.outputs


#: UI-15 (B73) in a browser: a result is shown, then the genes box is edited
#: four ways; each says whether the result was cleared ("Inputs changed") and
#: what the box held after the edit.
_GENES_EDIT_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const base = process.argv[2];
  const browser = await chromium.launch();
  const page = await (await browser.newContext()).newPage();
  // The shell's timers keep the network busy: wait for the box, not for idle.
  await page.goto(base, { waitUntil: 'load' });
  const genes = '#dx_candidate_genes textarea', body = '#shep-dx-results-body';
  await page.waitForSelector(genes, { state: 'visible', timeout: 30000 });
  await page.fill('#dx_hpo_terms textarea', 'HP:0001250');
  const text = () => page.evaluate((s) => document.querySelector(s).textContent, body);
  const edits = {
    select_all_delete: async () => { await page.keyboard.press('ControlOrMeta+A');
                                     await page.keyboard.press('Delete'); },
    cut: async () => { await page.keyboard.press('ControlOrMeta+A');
                       await page.keyboard.press('ControlOrMeta+X'); },
    // An input method's text or a paste: an input event and no keypress.
    insert_text: async () => { await page.keyboard.press('ControlOrMeta+A');
                               await page.keyboard.insertText('MECP2'); },
    typed: async () => { await page.keyboard.press('End'); await page.keyboard.type(' X'); },
  };
  const out = {};
  for (const [name, edit] of Object.entries(edits)) {
    await page.fill(genes, 'SCN1A, PTEN');
    await page.click('#shep-dx-run-btn');
    await page.waitForFunction((s) => { const t = document.querySelector(s).textContent;
                                        return t.includes('PTEN') && !t.includes('Inputs changed'); },
                               body, { timeout: 30000 });
    await page.click(genes);
    await edit();
    const cleared = await page.waitForFunction(
      (s) => document.querySelector(s).textContent.includes('Inputs changed'), body,
      { timeout: 8000 }).then(() => true, () => false);
    out[name] = { cleared, value: await page.inputValue(genes) };
  }
  out.last = (await text()).slice(0, 80);
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_every_edit_of_the_genes_box_clears_the_result_shown(monkeypatch, tmp_path):
    """UI-15 (B73), in Gradio 6.30's own page (Node and Playwright, skipped
    without): the genes box cleared the shown result on ``.input`` only, which
    its Textbox dispatches from a keypress alone, so select all then Delete,
    a cut, and a paste or an input method's text changed the genes and kept
    the result of the old ones. Each of them, and typing, clears it now. A
    gene task model's status, its result and the card's facts are stand-ins;
    the panel, its wiring and the shell are the real ones."""
    import copy

    from src.webui import shell
    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    status = _status_serving(_task_identity("gene_task"))
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (status, None))
    monkeypatch.setattr(dp.card, "served_facts", lambda s, **k: {
        "key": dp.card.served_key(s), "operator": False, "workspaces": [], "serving": None,
        "item": None, "item_problem": None, "recorded": None, "trained": None,
        "cohorts": None})
    monkeypatch.setattr(dp, "_call_diagnose", lambda **kw: copy.deepcopy(_gene_result()))
    with gr.Blocks() as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
    # The page as the dashboard serves it, its head too: the page counts its
    # inputs' edits there (`dp.INPUTS_HEAD`).
    with served(demo, **mount_options()) as base:
        seen = run_node(_GENES_EDIT_JS, tmp_path, base[:-len("gradio_api")])
    assert seen["select_all_delete"] == {"cleared": True, "value": ""}, seen
    assert seen["cut"] == {"cleared": True, "value": ""}, seen
    assert seen["insert_text"] == {"cleared": True, "value": "MECP2"}, seen
    assert seen["typed"] == {"cleared": True, "value": "SCN1A, PTEN X"}, seen


#: UI-15 (A30) in a browser, a gene task model's stand-ins served and the
#: run's answer held on the server until the test opens `gate`: (a) a result
#: shown, then an input method's composition (Chromium's own, over CDP:
#: ``Input.imeSetComposition`` per step, ``Input.insertText`` to commit; no
#: key event) in the HPO box, then in the genes box: whether the result was
#: cleared ("Inputs changed") and what the box holds; (b) a result shown,
#: Run Diagnosis again with its answer held, the HPO box or the genes box
#: edited while it is held (the edit clears the result shown before it), then
#: the answer let go: what the results body drew from then on (``result``,
#: ``changed``), whether it ends cleared, and the box; (c) the same with no
#: edit: the answer's result stays. The run's own check, where the page has
#: one (`check` is its listener, -1 for none), is waited for by its request.
_DX_EDITS_JS = r"""
const { chromium } = require('playwright');
const fs = require('fs');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const [base, gate, asked] = process.argv.slice(2, 5);
  const [runFn, checkFn] = [Number(process.argv[5]), Number(process.argv[6])];
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 }, deviceScaleFactor: 1 })).newPage();
  await page.addInitScript(QUEUE_JS);
  // The shell's timers keep the network busy: wait for the box, not for idle.
  await page.goto(base, { waitUntil: 'load' });
  const hpo = '#dx_hpo_terms textarea', genes = '#dx_candidate_genes textarea', body = '#shep-dx-results-body';
  await page.waitForSelector(genes, { state: 'visible', timeout: 30000 });
  const cdp = await page.context().newCDPSession(page);
  let checked = 0;
  page.on('requestfinished', (r) => {
    if (!r.url().includes('/run/predict')) { return; }
    try { if (JSON.parse(r.postData()).fn_index === checkFn) { checked += 1; } } catch (e) { /* not JSON */ }
  });
  // What the results body draws, in order: the result (its genes), the notice that the inputs changed, or other.
  await page.evaluate((s) => {
    const el = document.querySelector(s);
    window.__drawn = [];
    const note = () => {
      const t = el.textContent;
      const now = t.includes('Inputs changed') ? 'changed' : t.includes('PTEN') ? 'result' : 'other';
      if (window.__drawn[window.__drawn.length - 1] !== now) { window.__drawn.push(now); }
    };
    new MutationObserver(note).observe(el, { childList: true, subtree: true, characterData: true });
  }, body);
  const drawn = () => page.evaluate(() => window.__drawn.slice());
  const calls = () => (fs.existsSync(asked) ? Number(fs.readFileSync(asked, 'utf8') || 0) : 0);
  const until = async (check) => { for (let i = 0; i < 1500 && !check(); i++) { await new Promise((r) => setTimeout(r, 20)); } };
  const changed = () => page.waitForFunction((s) => document.querySelector(s).textContent.includes('Inputs changed'),
                                             body, { timeout: 8000 }).then(() => true, () => false);
  const answered = (n) => page.waitForFunction(([fn, k]) => window.__shepQueue.answered(fn) > k, [runFn, n], { timeout: 30000 });
  const runs = () => page.evaluate((fn) => window.__shepQueue.answered(fn), runFn);
  // The query typed, the boxes' edits answered, then Run Diagnosis answered at once: its result shown.
  const result = async () => {
    await page.fill(hpo, 'HP:0001250');
    await page.fill(genes, 'SCN1A, PTEN');
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 30000 });
    fs.writeFileSync(gate, '');
    const n = await runs(), checks = checked;
    await page.click('#shep-dx-run-btn');
    await answered(n);
    if (checkFn >= 0) { await until(() => checked > checks); }
    await page.waitForFunction((s) => { const t = document.querySelector(s).textContent;
                                        return t.includes('PTEN') && !t.includes('Inputs changed'); },
                               body, { timeout: 30000 });
  };
  const compose = async (sel, steps, commit) => {
    await page.click(sel);
    await page.keyboard.press('ControlOrMeta+A');
    for (const t of steps) { await cdp.send('Input.imeSetComposition', { text: t, selectionStart: t.length, selectionEnd: t.length }); }
    await cdp.send('Input.insertText', { text: commit });
  };
  // A result shown, Run Diagnosis again with its answer held, `edit` (or none) while it is held, then the answer.
  const held = async (sel, edit) => {
    await result();
    fs.unlinkSync(gate);
    const n = await runs(), asks = calls(), checks = checked;
    await page.click('#shep-dx-run-btn');
    await until(() => calls() > asks);
    const seen = { held: calls() > asks && (await runs()) === n };
    if (edit) {
      await page.click(sel);
      await edit();
      seen.before = await changed();
    }
    await page.evaluate(() => { window.__drawn = []; });
    fs.writeFileSync(gate, '');
    await answered(n);
    // The answer's check answered, where the page has one; else the answer drawn after the edit's notice.
    if (checkFn >= 0) {
      await until(() => checked > checks);
    } else if (edit) {
      await page.waitForFunction(() => window.__drawn.includes('result'), null, { timeout: 30000 });
    }
    seen.cleared = edit ? await changed() : null;
    const text = await page.evaluate((s) => document.querySelector(s).textContent, body);
    return Object.assign(seen, { drawn: await drawn(), value: await page.inputValue(sel), text: text.trim().slice(0, 60),
                                 shows: text.includes('Inputs changed') ? 'changed' : text.includes('PTEN') ? 'result' : 'other' });
  };
  const out = {};
  await result();
  await compose(hpo, ['h', 'hp'], 'HP:0001263');
  out.ime_hpo = { cleared: await changed(), value: await page.inputValue(hpo) };
  await result();
  await compose(genes, ['m', 'me'], 'MECP2');
  out.ime_genes = { cleared: await changed(), value: await page.inputValue(genes) };
  out.held_hpo = await held(hpo, async () => { await page.keyboard.press('ControlOrMeta+A');
                                                await page.keyboard.type('HP:0001263'); });
  out.held_genes = await held(genes, async () => { await page.keyboard.press('End');
                                                    await page.keyboard.type(' X'); });
  out.held_none = await held(hpo, null);
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_an_input_methods_text_and_an_edit_during_a_run_clear_the_result_shown(
        monkeypatch, tmp_path):
    """UI-15 (A30, B73), in Gradio 6.30's own page with the real panel and
    shell (a gene task model's status, its result and the card's facts are
    stand-ins; Node and Playwright, skipped without). (a) An input method's
    composition committed in the HPO box and in the genes box clears the
    result shown, as a typed edit does. (b) An edit of either box made while
    Run Diagnosis is in flight clears the result shown before it; the answer,
    to the query as it was when Run was pressed, is then never left under the
    edited box: the page ends with "Inputs changed" and the box as edited (on
    fcc3dea the older query's result stayed). (c) With no edit, the answer's
    result stays."""
    import copy
    import json
    import time

    from src.webui import shell
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    status = _status_serving(_task_identity("gene_task"))
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (status, None))
    monkeypatch.setattr(dp.card, "served_facts", lambda s, **k: {
        "key": dp.card.served_key(s), "operator": False, "workspaces": [], "serving": None,
        "item": None, "item_problem": None, "recorded": None, "trained": None,
        "cohorts": None})
    gate, asked, calls = tmp_path / "gate", tmp_path / "asked", []

    def held_diagnose(**kwargs):
        calls.append(kwargs)
        asked.write_text(str(len(calls)))
        for _ in range(3000):
            if gate.exists():
                break
            time.sleep(0.01)
        return copy.deepcopy(_gene_result())

    monkeypatch.setattr(dp, "_call_diagnose", held_diagnose)
    gate.write_text("")
    with gr.Blocks() as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
    run = next(fn._id for fn in demo.fns.values() if fn.name == "_run_diagnosis")
    check = next((fn._id for fn in demo.fns.values() if fn.name == "_answered_inputs"), -1)
    # The page as the dashboard serves it, its head too (`dp.INPUTS_HEAD`).
    with served(demo, **mount_options()) as base:
        seen = run_node(_DX_EDITS_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], str(gate), str(asked), str(run), str(check))
    # (a) An input method's text clears the result shown, in either box.
    assert seen["ime_hpo"] == {"cleared": True, "value": "HP:0001263"}, seen
    assert seen["ime_genes"] == {"cleared": True, "value": "MECP2"}, seen
    # (b) The edit cleared the result shown before it, and the held answer,
    # to the query as Run was pressed, does not stay under the edited box.
    for case, value in (("held_hpo", "HP:0001263"), ("held_genes", "SCN1A, PTEN X")):
        held = seen[case]
        assert held["held"] and held["before"], (case, held)
        assert held["cleared"] and held["shows"] == "changed", (case, held)
        assert held["value"] == value and held["text"].startswith("Inputs changed"), (case, held)
    # (c) No edit: the answer's result stays.
    assert seen["held_none"]["held"] and seen["held_none"]["shows"] == "result", seen
    assert "changed" not in seen["held_none"]["drawn"], seen
    # The held runs were asked the query as it was when Run was pressed.
    assert [(c["phenotypes"], c["candidate_genes"]) for c in calls] == [
        (["HP:0001250"], ["SCN1A", "PTEN"])] * len(calls), calls


def test_a_gene_result_shows_its_genes_and_their_values():
    """7: the kind's label, its columns and formatted numbers; no disease or
    evidence column; no segment; the details add the mean hop distance and the
    model's SP bounds."""
    result = _gene_result()
    body = dp.results_body_html(result, 1)
    assert "Gene task model: your candidate genes" in body
    for head in (">Gene</th>", ">Model similarity</th>", ">SP similarity</th>"):
        assert head in body
    assert 'data-help="dx-gene-score"' in body and ">0.610</td>" in body and ">0.820</td>" in body
    assert "Disease" not in body and "Evidence" not in body and "0.000" not in body
    assert "2 of 3 candidate genes scored" in body
    out = dp.details_outputs(result, 1)
    assert dp.VIEW_OFF in out["details_seg"]["elem_classes"]
    details = out["details_html"]["value"]
    assert "Mean hop distance" in details and ">1.500<" in details
    assert "1.000 to 6.840" in details
    assert f'#1</span> <span class="shep-dx-det-name">{r.whole_words("SCN1A")}</span></h2>' in out["details_hd"]
    # The header is #rank, name and id only; the scores are the row's (R-1b).
    assert '<p class="shep-dx-det-sub"><code>disgenet:SCN1A</code></p>' in out["details_hd"]
    assert "0.610" not in out["details_hd"] + details and "0.400" not in details
    assert "Model similarity" not in details and "SP similarity" not in details
    _assert_views_switch_by_class(out)
    assert dp.select_candidate(result, "evidence", "2")["selected"] == 2


def test_a_patients_like_me_result_shows_reference_patients_and_its_version():
    """8: research id, rank, similarity, recorded diagnosis and causal genes,
    "not recorded" where nothing was; the reference cohort label and 12-hex
    over the table, never the full digest there; the details list the recorded
    HPO terms as context; the full digests to copy in "This result in full"."""
    result = _patients_result()
    body = dp.results_body_html(result, 1)
    for head in (">Research ID</th>", ">Diagnosis</th>", ">Causal genes</th>"):
        assert head in body
    assert 'data-help="dx-similarity"' in body and ">-0.120</td>" in body
    assert "Dravet syndrome" in body and ">SCN1A</td>" in body
    assert body.count("not recorded") == 2
    # The version by the one digest value (B72-N3), its whole value the title.
    assert (f'Reference cohort <b>reference-1</b>{r.SEP}version <code class="shep-fpv" '
            f'title="{VERSION_SHA}">{VERSION_SHA[:12]}</code>' in body)
    # Only the version's title holds its whole digest; the samples' is the
    # identity drawer's.
    assert body.count(VERSION_SHA) == 1 and SAMPLES_SHA not in body
    out = dp.details_outputs(result, 1)
    details = out["details_html"]["value"]
    assert "<code>HP:0001250</code>, <code>HP:0001263</code>" in details
    assert "Recorded HPO terms (2)" in details and dp.REFERENCE_CONTEXT_NOTE in details
    assert "<code>MONDO:0011073</code>" in details
    assert f'<span class="shep-dx-det-name">{r.whole_words("case-07")}</span></h2>' in out["details_hd"]
    assert "-0.120" not in out["details_hd"]
    assert '<p class="shep-dx-det-sub">Reference patient</p>' in out["details_hd"]
    second = dp.details_outputs(result, 2)["details_html"]["value"]
    assert second.count("not recorded") == 2
    digests = dp.result_digests_html(result)
    for digest in (VERSION_SHA, SAMPLES_SHA):
        assert f'<code class="shep-full" title="{digest}">{digest}</code>' in digests
        assert f'data-copy="{digest}"' in digests
    assert "Reference cohort reference-1 · version (cohort.json)" in digests


def test_the_task_tables_mark_the_selected_row_without_aria_selected():
    """7, 8: a plain table's rows take no `aria-selected` (skill §8): the
    selected gene or reference patient is `shep-on` and `aria-current`."""
    for result in (_gene_result(), _patients_result()):
        body = dp.results_body_html(result, 2)
        rows = re.findall(r"<tr data-key[^>]*>", body)
        assert len(rows) == 2 and "aria-selected" not in body
        assert rows == ['<tr data-key="1" tabindex="0">',
                        '<tr data-key="2" tabindex="0" class="shep-on" aria-current="true">']


def _escaped_results():
    gene = _gene_result()
    gene["candidates"][0].update(gene_name=_EVIL, gene_id=_EVIL)
    patients = _patients_result()
    patients["candidates"][0].update(case_id=_EVIL, disease_name=_EVIL, phenotypes=[_EVIL],
                                     causal_genes=[_EVIL])
    patients["candidates"][1].update(disease_id=_EVIL)
    patients["reference_cohort"]["label"] = _EVIL
    return gene, patients


def test_values_of_both_task_kinds_are_escaped_on_every_surface():
    """9: markup in a gene's name or id, a reference patient's research id,
    diagnosis, HPO terms or causal genes, or the reference label is never
    drawn as markup: not in the table, details, header or digests; the report
    escapes it or keeps it in a code span; the CSV defuses a formula."""
    for result in _escaped_results():
        kind = result["result_kind"]
        html = (dp.results_body_html(result, 1) + dp.result_digests_html(result)
                + dp.result_identity_html(result, dp.card.new_state()))
        for rank in (1, 2):
            out = dp.details_outputs(result, rank)
            html += out["details_hd"] + out["details_html"]["value"]
            html += dp.details_header_html(result["candidates"][rank - 1], kind)
        assert "<img" not in html and _EVIL_SHOWN in html, kind
        # Markdown: escaped (``\<img``), or literal inside a code span.
        report = _re.sub(r"(`+)[^`]*?\1", "", dp._build_results_report_md(result))
        assert not _re.search(r"(?<!\\)<img", report) and "\\<img" in report, kind
    _, patients = _escaped_results()
    patients["candidates"][0]["case_id"] = "=HYPERLINK(\"http://x\")"
    _, (first, _second), _ = _csv_records(dp._build_results_csv(patients))
    assert first["case_id"] == "'=HYPERLINK(\"http://x\")"
    assert first["reference_cohort_label"] == _EVIL


def test_each_task_kinds_csv_holds_its_own_columns_before_the_served_ones():
    """10: the kind's columns, then what the result carries for every row, then
    the unchanged served columns; numbers to four places, digests sha256:."""
    header, (first, second), rows = _csv_records(dp._build_results_csv(_gene_result()))
    assert header == _KIND_CSV_COLUMNS["gene_task/v1"] + _QUERY_COLUMNS + _SERVED_COLUMNS
    assert (first["gene_id"], first["score"], first["embsim"]) == ("disgenet:SCN1A", "0.6100",
                                                                   "0.4000")
    assert (first["sp_bounds_lower"], first["sp_bounds_upper"]) == ("1.0000", "6.8400")
    assert second["sp_bounds_upper"] == "6.8400" and second["score"] == "-0.2000"
    assert first["served_scoring_mode"] == "gene_task" and first["served_eta"] == "0.5"
    header, (first, second), _ = _csv_records(dp._build_results_csv(_patients_result()))
    assert header == _KIND_CSV_COLUMNS["patients_like_me/v1"] + _QUERY_COLUMNS + _SERVED_COLUMNS
    assert first["reference_cohort_version_sha256"] == f"sha256:{VERSION_SHA}"
    assert first["reference_cohort_samples_sha256"] == f"sha256:{SAMPLES_SHA}"
    assert (first["reference_cohort_label"], first["reference_cohort_patients"]) == (
        "reference-1", "12")
    assert (first["phenotypes"], first["causal_genes"]) == ("HP:0001250; HP:0001263", "SCN1A")
    assert (first["disease_id"], first["similarity"]) == ("MONDO:0011073", "-0.1200")
    assert (second["disease_name"], second["causal_genes"]) == ("", "")


def test_each_task_kinds_report_says_what_its_numbers_are_and_what_it_ranked():
    """11: the kind's own note (never "disease probability"), the submitted
    genes and the SP bounds, or the reference cohort version; no evidence or
    explanation for either kind."""
    gene = dp._build_results_report_md(_gene_result())
    assert dp.GENE_SCORE_NOTE in gene and "disease probability" not in gene
    assert "- **Candidate genes submitted**: SCN1A, disgenet:PTEN, NOT\\_A\\_GENE" in gene
    assert "- **SP similarity bounds** (the model's own): 1.000 to 6.840" in gene
    assert "| 1 | **SCN1A** | `disgenet:SCN1A` | 0.610 | 0.400 | 0.820 | 1.500 |" in gene
    assert "## Per-candidate detail" not in gene and "**Evidence**" not in gene
    patients = dp._build_results_report_md(_patients_result())
    assert dp.SIMILARITY_NOTE in patients and "disease probability" not in patients
    assert "- **Reference cohort**: `reference-1`" in patients
    assert f"- **Reference cohort version** (cohort.json): `sha256:{VERSION_SHA}`" in patients
    assert f"- **Reference cohort samples**: `sha256:{SAMPLES_SHA}`" in patients
    assert "- **Reference cohort patients**: 12" in patients
    assert "| 2 | `case-02` | -0.500 | not recorded | not recorded |" in patients
    assert "**Recorded HPO terms**: HP:0001250; HP:0001263" in patients
    assert dp.REFERENCE_CONTEXT_NOTE in patients and "**Evidence**" not in patients
    assert "| Path settings | not applicable |" in patients


def test_a_refusal_the_route_raises_is_shown_in_words_without_a_path(monkeypatch, tmp_path):
    """12: every reference cohort refusal reaches the page as
    ``{"error": "<detail>"}``; its words are shown, the registry's paths
    named ``<registry>/…`` and any other server path hidden."""
    registry = tmp_path / "registry"
    registry.mkdir()
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))
    detail = (f"reference cohort 'x': {registry}/versions/x was mapped against another graph "
              "(node_features differ); see /srv/private/notes.txt")
    said = dp._describe_refused_request(_response(422, {"error": detail, "status_code": 422}))
    assert said == ("Request refused — reference cohort 'x': <registry>/versions/x was mapped "
                    "against another graph (node_features differ); see a server path")
    monkeypatch.setattr(dp, "_self_request",
                        lambda method, path, **kw: _response(422, {"error": detail}))
    assert dp._call_diagnose(["HP:0001250"], reference_cohort="x")["error"] == said
    # The server's own condition (503, no registry) is said in its words too.
    monkeypatch.setattr(dp, "_self_request", lambda method, path, **kw: _response(
        503, {"error": f"no reference cohort version can be read: {registry} is refused"}))
    assert dp._call_diagnose(["HP:0001250"])["error"] == (
        "API error: 503 — no reference cohort version can be read: <registry> is refused")


def test_path_settings_are_not_applicable_where_no_path_is_discovered():
    """13: a gene task or patients-like-me model discovers no paths."""
    def cells(identity):
        state, value = dp._path_settings_cells(identity)
        return state, dp._value_md(value)

    assert cells(_task_identity("gene_task")) == (
        "not applicable", "not applicable — a gene task model discovers no paths")
    assert cells(_task_identity("patients_like_me")) == (
        "not applicable", "not applicable — a patients-like-me model discovers no paths")
    for identity in (_task_identity("disease_task"), _served_identity()):
        state, value = cells(identity)
        assert state == "in effect" and "`max_path_length` 4" in value
    # In the drawer the settings are facts apart by the shared separator, never a literal " · ".
    from src.webui.components import renderers as r
    drawer = dp._value_html(dp._path_settings_cells(_served_identity())[1])
    assert r.SEP in drawer and " · " not in drawer.replace(r.SEP, "")


def test_the_task_help_texts_answer_first_within_their_budget():
    """Skill §5/§7: each new text leads with its answer (about 90 characters),
    about 80 words, sentences of 25 words at most; each field's title is its
    label (`test_webui_help.py` pins that against the built app). The UI
    sweep of 2026-11-22 (the text brief's §11): every help text of this page,
    the card's included, meets the text layout's budget (`help.TEXT_BUDGET`:
    a lead of two bubble lines, none or 2-4 items of one form, each of two
    lines at most, no semicolon); 14 of them ran over it (items of 80 to 167
    characters, semicolons, term rows mixed with sentences)."""
    from src.webui.components import diagnosis_card as card
    from src.webui.components import help as h
    from tests.fixtures.review import copy_review

    texts = {**dp.FIELD_HELP, **dp.TOPIC_HELP}
    assert texts["dx-card"] == card.CARD_HELP
    # The budget is copy review (LR-S O1): what runs over it is reported, never failing.
    for key, (_title, text) in texts.items():
        copy_review("help-budget", f"help text {key}", h.budget_problems(text, h.TEXT_BUDGET))
    for key in ("dx_candidate_genes", "dx_reference_cohort", "dx-gene-score", "dx-similarity",
                "dx-run-no-cohort"):
        title, text = texts[key]
        lead = h.help_lines(text)[0].text
        copy_review("lengths", f"help text {key}",
                    [f"a lead of {len(lead)} characters (at most 90)"] if len(lead) > 90 else [])
    assert [dp.FIELD_HELP[k][0] for k in ("dx_candidate_genes", "dx_reference_cohort")] == [
        "Candidate genes", "Reference cohort"]


def test_the_change_drawer_filters_its_list_by_task(monkeypatch):
    """The drawer's Task control (K6 decision 14, map_models §D): All tasks,
    Disease, Gene, Patients-like-me, All tasks first; its `.input` sets the
    shared list's view (``{"task": …}``), which the list redraws on; the
    compare link stays beside it."""
    demo, _ctx = _build_tab(monkeypatch)
    blocks = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    control = blocks["shep-dx-change-task"]
    assert isinstance(control, gr.Radio) and control.value == "all"
    labels = [label for label, _value in control.choices]
    assert labels == ["All tasks", "Disease", "Gene", "Patients-like-me"]
    assert [value for _label, value in control.choices] == [
        "all", "disease", "gene", "patients_like_me"]
    assert len(set(labels)) == len(labels)
    from tests.fixtures.review import review_options

    review_options("Diagnosis' Task control", labels, r.OPTION_CHARS)  # copy review (LR1f)
    (fn,) = [f for f in demo.fns.values() if f.fn is dp.task_view]
    assert fn.targets == [(control._id, "input")]
    (view,) = fn.outputs
    assert any(f.name == "_draw" and (view._id, "change") in f.targets
               for f in demo.fns.values())
    assert dp.task_view("gene") == {"task": "gene", "note": dp.CHANGE_NOTE}
    assert dp.task_view("history") == {"task": "all", "note": dp.CHANGE_NOTE}
    assert "shep-dx-compare" in blocks


# --------------------------------------------------------------------------- Stop inference (A3b)
_SERVED_SHA = "b" * 64


def _serving_card(sha=_SERVED_SHA, serving="serving"):
    from src.webui.components import diagnosis_card as card

    status = {"initialized": True, "serving": serving, "loading": False, "in_flight": 1,
              "served_identity": {"scoring_mode": "disease_task",
                                  "checkpoint": {"state": "verified", "sha256": sha}}}
    return {**card.new_state(), "ok": True, "status": status, "operator": True}


def _no_stop(*args, **kwargs):
    raise AssertionError("the stop ran")


def test_stop_inference_asks_first_naming_and_binding_the_model_shown():
    from src.utils.operator_access import ENABLED

    asked = dp.ask_stop_inference(ENABLED, _serving_card())
    assert (f'<code class="shep-fpv" title="{_SERVED_SHA}">{_SERVED_SHA[:12]}</code>'
            in asked["stop_text"])
    # What the stop does, each fact said (OPS-RECHECK-N1S tightened the words, not the facts).
    for fact in ("Diagnoses already accepted finish.", "New ones are refused until a model is loaded.",
                 "Nothing reloads one by itself."):
        assert fact in asked["stop_text"], fact
    assert asked["stop_asked"]["sha256"] == _SERVED_SHA
    assert _shown(asked["stop_now_btn"]) and _shown(asked["stop_keep_btn"])
    nothing = dp.ask_stop_inference(ENABLED, _serving_card(serving="stopping"))
    assert "sha256" not in nothing["stop_asked"] and "Nothing to stop" in nothing["stop_text"]
    assert not _shown(nothing["stop_now_btn"])


def test_a_read_only_request_is_refused_and_nothing_is_asked_or_stopped():
    from src.utils.operator_access import OperatorAccess

    refused = OperatorAccess(False, "not_loopback", "This request did not arrive on loopback.")
    asked = dp.ask_stop_inference(refused, _serving_card())
    assert "sha256" not in asked["stop_asked"] and "Refused: " in asked["stop_text"]
    assert not _shown(asked["stop_now_btn"])
    done = dp.confirm_stop_inference(refused, {"sha256": _SERVED_SHA}, stop=_no_stop)
    assert "Refused: " in done["stop_notice"] and "Nothing was done." in done["stop_notice"]


def test_the_confirmed_stop_is_the_one_stop_bound_to_the_model_shown():
    from src.api.routes.pipeline import PipelineStopResponse, PipelineStatusResponse
    from src.utils.operator_access import ENABLED

    seen = []

    def stop(request):
        seen.append(request.expected_checkpoint_sha256)
        return PipelineStopResponse(
            success=True, released=True,
            message="Inference stopped: 1 accepted request(s) finished first <b>x</b>.",
            status=PipelineStatusResponse(initialized=False))

    resources = {"gpu": {"available": False}, "ram": {"total_gb": 128.0, "used_gb": 20.5},
                 "unified_memory": False}
    done = dp.confirm_stop_inference(ENABLED, {"sha256": _SERVED_SHA}, stop=stop,
                                     resources=resources)
    assert seen == [_SERVED_SHA]
    assert "1 accepted request(s) finished first &lt;b&gt;x&lt;/b&gt;." in done["stop_notice"]
    assert "<b>x</b>" not in done["stop_notice"]
    assert "not a promise that memory was returned" in done["stop_notice"]
    assert "memory 20.5 / 128.0 GB" in done["stop_notice"]
    # Bound to what the stop left served (nothing), never confirmable again.
    assert done["stop_asked"]["notice_for"] is None and "sha256" not in done["stop_asked"]
    assert not _shown(done["stop_now_btn"])

    def not_released(request):
        return PipelineStopResponse(success=False, released=False,
                                    message="Not stopped: the model in use is aaaaaaaaaaaa.",
                                    status=PipelineStatusResponse(initialized=True))

    kept = dp.confirm_stop_inference(ENABLED, {"sha256": _SERVED_SHA}, stop=not_released,
                                     resources=resources)
    assert "Not stopped" in kept["stop_notice"] and "Read after the stop" not in kept[
        "stop_notice"]


def test_a_confirmation_never_asked_stops_nothing():
    from src.utils.operator_access import ENABLED

    for asked in (None, {}, {"sha256": "not a digest"}):
        done = dp.confirm_stop_inference(ENABLED, asked, stop=_no_stop)
        assert "Nothing was stopped" in done["stop_notice"]


def test_the_stop_handler_calls_run_stop_after_d8_on_its_own_request(monkeypatch):
    """`_on_stop_inference` reads D8 on the event's own request, then calls the
    one stop in process (`run_stop`) bound to the asked model; refused, it
    never reaches it."""
    from src.api.routes import pipeline
    from src.api.routes.pipeline import PipelineStopResponse, PipelineStatusResponse
    from tests.fixtures.operator_access import gradio_request, operator_mode

    seen = []

    def stop(request):
        seen.append(request.expected_checkpoint_sha256)
        return PipelineStopResponse(success=False, released=False, message="Nothing to stop.",
                                    status=PipelineStatusResponse(initialized=False))

    monkeypatch.setattr(pipeline, "run_stop", stop)
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)
    refused = dict(zip(dp.STOP_OUTPUTS, dp._on_stop_inference(gradio_request(),
                                                               {"sha256": _SERVED_SHA})))
    assert seen == [] and "Refused: " in refused["stop_notice"]
    operator_mode(monkeypatch)
    allowed = dict(zip(dp.STOP_OUTPUTS, dp._on_stop_inference(gradio_request(),
                                                               {"sha256": _SERVED_SHA})))
    assert seen == [_SERVED_SHA] and "Nothing to stop." in allowed["stop_notice"]


def _stop_released(request):
    from src.api.routes.pipeline import PipelineStatusResponse, PipelineStopResponse

    return PipelineStopResponse(
        success=True, released=True,
        message="Inference stopped: 0 accepted request(s) finished first, then model "
                "bbbbbbbbbbbb and its graph were released. New diagnoses are refused until a "
                "model is loaded.",
        status=PipelineStatusResponse(initialized=False))


_RESOURCES = {"gpu": {"available": False}, "ram": {}, "unified_memory": False}
_NOTHING_SERVED = {"initialized": False, "serving": "not_loaded", "loading": False,
                   "in_flight": 0, "not_serving_reason": "Inference was stopped by an operator."}


def _read(card_state, stop, status=None):
    """A card read (`card_outputs`, as the reads call it) of `status` (or the
    card's own), after `card_state`'s reads, with this session's binding."""
    state = dict(card_state) if status is None else {**card_state, "status": status}
    return dp.card_outputs(state, None, "idle", stop=stop)


def test_a_stopped_notice_lasts_while_nothing_serves_and_goes_once_a_model_is_loaded():
    """Review of A3b (P2): what a confirmed stop said is the page's, and a read
    of the server's status owns it: kept while nothing is served (the read
    right after the stop included), cleared once a model serves again (this
    session's Load, another browser's, a Restart that loads one), once, and
    again after the next stop."""
    from src.utils.operator_access import ENABLED

    before = _read(_serving_card(), None)["card_state"]
    done = dp.confirm_stop_inference(ENABLED, {"sha256": _SERVED_SHA}, stop=_stop_released,
                                     resources=_RESOURCES)
    assert "New diagnoses are refused until a model is loaded" in done["stop_notice"]
    after = _read(before, done["stop_asked"], _NOTHING_SERVED)
    assert not set(dp.STOP_VIEWS) & set(after), "the read after the stop closed its notice"
    again = _read(after["card_state"], done["stop_asked"], _NOTHING_SERVED)
    assert not set(dp.STOP_VIEWS) & set(again)
    for served in (_SERVED_SHA, "c" * 64):           # the same model, or another
        loaded = _read(again["card_state"], done["stop_asked"], _serving_card(served)["status"])
        assert loaded["stop_notice"] == "", "the notice outlived the stop's state"
        assert "stop_text" not in loaded, "a notice closes only the notice"
        assert loaded["card_state"]["rendered"]["stop_closed"] == done["stop_asked"]
        assert "stop_notice" not in _read(loaded["card_state"], done["stop_asked"])
    second = dp.confirm_stop_inference(ENABLED, {"sha256": _SERVED_SHA}, stop=_stop_released,
                                       resources=_RESOURCES)
    assert second["stop_asked"] != done["stop_asked"], "two stops are two bindings"
    reloaded = _read(loaded["card_state"], second["stop_asked"])
    assert reloaded["stop_notice"] == ""


def test_a_refused_stop_says_so_while_the_model_it_found_serves():
    """A stop refused because another model serves says so for as long as
    the card offers that model (the read right after it included), and goes
    once that one is no longer served."""
    from types import SimpleNamespace

    from src.utils.operator_access import ENABLED

    other = _serving_card("c" * 64)

    def another_serves(request):
        # The stop's answer, its status standing in for the route's model.
        return SimpleNamespace(
            success=False, released=False,
            message="Not stopped: the model in use is cccccccccccc, not bbbbbbbbbbbb.",
            status=SimpleNamespace(model_dump=lambda: dict(other["status"])))

    done = dp.confirm_stop_inference(ENABLED, {"sha256": _SERVED_SHA}, stop=another_serves)
    assert done["stop_asked"]["notice_for"] == "c" * 64
    kept = _read(other, done["stop_asked"])
    assert "stop_notice" not in kept
    gone = _read(kept["card_state"], done["stop_asked"], _NOTHING_SERVED)
    assert gone["stop_notice"] == ""


def test_an_open_question_closes_once_the_card_no_longer_offers_its_model():
    """Stop inference's question is bound to the model shown: it stays while
    the card offers that model, and closes (its line, both buttons) once a
    read finds it stopped elsewhere or another model served; the binding is
    left as the handler wrote it."""
    from src.utils.operator_access import ENABLED

    asked = dp.ask_stop_inference(ENABLED, _serving_card())
    still = _read(_serving_card(), asked["stop_asked"])
    assert not set(dp.STOP_VIEWS) & set(still)
    for status in (_NOTHING_SERVED, _serving_card("c" * 64)["status"],
                   _serving_card(serving="stopping")["status"]):
        closed = _read(still["card_state"], asked["stop_asked"], status)
        assert closed["stop_text"] == "" and not _shown(closed["stop_now_btn"])
        assert not _shown(closed["stop_keep_btn"]) and "stop_notice" not in closed
        assert "stop_asked" not in closed, "a read wrote the binding"
    nothing = dp.ask_stop_inference(ENABLED, {**_serving_card(), "status": _NOTHING_SERVED})
    loaded = _read(_serving_card(), nothing["stop_asked"])
    assert loaded["stop_text"] == "", "'Nothing to stop' outlived the state it described"


def test_run_diagnosis_never_writes_the_stop_views():
    """Run Diagnosis's card update passes no binding: the stop views are the
    card's reads' alone."""
    out = dp.card_outputs(_serving_card(), None, "idle")
    assert not set(dp.STOP_VIEWS) & set(out)


def test_after_a_stop_run_is_off_with_the_backends_reason_and_the_result_keeps_its_model():
    """B4: after a stop, Run Diagnosis is off ("Run Diagnosis disabled: load
    a model first."), the card says the backend's state and lead (Stopped, who and
    when, the whole reason one click away), and the result produced before
    it keeps the model and data it used: its table is not redrawn, the badge
    names its own model and compares it with nothing (never "10 parts
    differ"), and "This result" lists its own identity."""
    served = _card(_status_serving(_served_identity()))
    result = _produced()
    assert dp.compare_with_served(result, served)["state"] == "equal"
    stopped = _card({"initialized": False, "serving": "not_loaded", "loading": False,
                     "in_flight": 0, "holds_gpu_lock": False,
                     "not_serving_reason": "Inference was stopped by an operator at "
                                           "2026-07-07T16:00:30+00:00: model "
                                           f"{CHECKPOINT_SHA[:12]} is no longer loaded.",
                     "not_serving": {"state": "stopped", "lead": "By an operator",
                                     "at": "2026-07-07T16:00:30+00:00",
                                     "model_sha12": CHECKPOINT_SHA[:12]}},
                    state=served, at="2026-07-07T16:00:40")
    out = dp.card_outputs(stopped, result, "idle")
    assert out["run_btn"]["interactive"] is False
    assert dp.RUN_DISABLED_NO_MODEL in out["run_reason"]
    # The chip's word (in its one run of text, `renderers.status_mark`), then when.
    assert f'Stopped</span></span></span> <span class="shep-dx-when">{r.bound_html("at 16:00:30 UTC")}</span>' in \
        out["card_body"]
    assert '<p class="shep-dx-line shep-dx-reason">By an operator</p>' in out["card_body"]
    assert "Inference was stopped by an operator" in out["card_body"]   # under Details ›
    assert "results_body" not in out, "a result is never redrawn by a card read"
    compared = dp.compare_with_served(result, stopped)
    assert compared["state"] == "nothing" and compared["differ"] == []
    badge = out["badge"]
    assert f"Produced by model {CHECKPOINT_SHA[:12]}, not compared" in badge
    assert "parts differ" not in badge and "the model in use" not in badge.split("dx-badge")[1]
    shown = dp.result_identity_html(result, stopped)
    assert "<b>Not compared:</b>" in shown and "<table" not in shown
    own = shown[shown.index("What produced this result"):]
    assert f'title="{CHECKPOINT_SHA}">{CHECKPOINT_SHA[:12]}</code>' in own
    assert "no_model" not in shown and "no model is loaded" not in shown


def test_run_diagnosis_is_off_while_inference_stops():
    run = dp.run_controls(_serving_card(serving="stopping"), "idle")
    assert run["run_btn"]["interactive"] is False
    # The reason refers to the card's state (B4); the bubble is the stop's.
    assert dp.RUN_DISABLED_NO_MODEL in run["run_reason"]
    assert 'data-help="dx-run-stopping"' in run["run_cover"]
    assert dp.run_controls(_serving_card(), "idle")["run_btn"]["interactive"] is True


def test_the_card_shows_stop_inference_by_class_while_a_model_serves():
    out = dp.card_outputs(_serving_card(), None, "idle")
    assert _shown(out["stop_btn"]) and out["stop_btn"]["value"] == "■ Stop inference"
    assert "visible" not in out["stop_btn"]
    hidden = dp.card_outputs({**_serving_card(), "status": {"initialized": False}}, None, "idle")
    assert not _shown(hidden["stop_btn"])


#: OPS-RECHECK-N1S's review, F3, and its recheck (Node and Playwright): where
#: focus is after each Stop inference step, read once the step's requests are
#: answered (`QUEUE_JS`) and two frames drawn: the focused element's id (or
#: its tag), whether it is drawn, whether it matches ``:focus-visible`` and
#: its outline style, whether it is in view (wholly in the window and the
#: topmost element at its centre), its top, the page's scroll and whether the
#: question is open. ``plan.model`` is the stand-in's file of the served
#: model's generation: one more is a model changed elsewhere, which the
#: card's next read (the shell's 5 s timer) finds, closing a question bound
#: to the model before (``closeMs``: from the change to the question closed).
#: ``plan.access``: the stand-in's file of D8's answer ("0": refused, the
#: card's controls drawn locked). ``plan.stacked``: at a phone's window (the
#: stacked layout) the reader swipes the page to the top while the question
#: is open (a touch press, then the scroll), and the read closes it.
#: ``plan.readonly``: the read-only viewer's
#: ■ Stop inference (drawn, disabled), focused and Enter pressed.
_STOP_FOCUS_TEST_JS = r"""
const { chromium } = require('playwright');
const fs = require('fs');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const plan = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: plan.w || 1850, height: plan.h || 960 },
                                                 ...(plan.headers ? { extraHTTPHeaders: plan.headers } : {}) })).newPage();
  await page.addInitScript(QUEUE_JS);
  const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.idle(), null, { timeout: 60000 });
  const asked = (open) => page.waitForSelector('#shep-dx-stop-now', { state: open ? 'visible' : 'hidden' });
  const focus = async () => {
    await idle();
    await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
    return page.evaluate(() => {
      const a = document.activeElement, on = !!a && a !== document.body;
      const box = on && a.getClientRects().length > 0 ? a.getBoundingClientRect() : null;
      const hit = box && document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2);
      return { on: on ? (a.id || a.tagName) : null, drawn: on && a.getClientRects().length > 0,
               visible: on && a.matches(':focus-visible'), outline: on ? getComputedStyle(a).outlineStyle : null,
               inView: !!box && box.top >= 0 && box.left >= 0 && box.bottom <= innerHeight
                 && box.right <= innerWidth && !!hit && a.contains(hit),
               top: box ? Math.round(box.top) : null, y: Math.round(scrollY),
               question: !!document.querySelector('#shep-dx-stop-text .shep-dx-stop-q') };
    });
  };
  const write = (file, text) => { fs.writeFileSync(file + '.new', text); fs.renameSync(file + '.new', file); };
  // A model changed elsewhere; the card's next read closes the open question.
  const changedElsewhere = async () => {
    const t0 = Date.now();
    write(plan.model, String(Number(fs.readFileSync(plan.model, 'utf8')) + 1));
    await asked(false);
    return Date.now() - t0;
  };
  // ■ Stop inference drawn, locked (D8 refused) or not.
  const stopLocked = (locked) => page.waitForFunction((locked) => {
    const b = document.getElementById('shep-dx-stop-btn');
    return !!b && b.getClientRects().length > 0 && b.disabled === locked;
  }, locked, { timeout: 30000 });
  // A mouse click on the page's text (the input column's heading).
  const clickText = async () => {
    const at = await page.$eval('#shep-dx-input-hd h2', (h) => {
      const r = h.getBoundingClientRect();
      return { x: r.left + 6, y: r.top + r.height / 2 };
    });
    await page.mouse.click(at.x, at.y);
  };
  const enterOnStop = async () => {
    await page.focus('#shep-dx-stop-btn');
    await page.keyboard.press('Enter');
    await asked(true);
  };
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await idle();
  await page.click('#shep-tab-clinical-button', { force: true });
  await page.waitForSelector('#shep-tab-clinical-button[aria-selected="true"]');
  const out = {};
  if (plan.readonly) {
    out.button = await page.$eval('#shep-dx-stop-btn', (b) => ({ drawn: b.getClientRects().length > 0, disabled: b.disabled }));
    out.before = await focus();
    await page.focus('#shep-dx-stop-btn');
    await page.keyboard.press('Enter');
    out.after = await focus();
  } else if (plan.stacked) {
    // Enter on ■ Stop inference; the reader swipes the page to the top (a
    // touch press on its text, which moves no focus, then the scroll: the
    // card goes out of view, focus stays on Keep serving); the card's read
    // closes the question: focus goes to ■ Stop inference, and the page stays
    // where the reader left it.
    await enterOnStop();
    out.stackedAsked = await focus();
    await page.$eval('#shep-dx-input-hd h2', (h) => ['pointerdown', 'pointercancel'].forEach((type) =>
      h.dispatchEvent(new PointerEvent(type, { bubbles: true, composed: true, pointerType: 'touch',
                                               isPrimary: true }))));
    await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
    await page.waitForFunction(() => window.scrollY === 0);
    out.stackedAway = await focus();
    out.stackedCloseMs = await changedElsewhere();
    out.stackedClosed = await focus();
  } else {
    // The HPO box holds focus, and is typed in, while the question opens and
    // closes by each of its ways (each button's click() moves no focus): Keep
    // serving, ■ Stop inference now (the stand-in releases nothing) and the
    // card's read finding a model changed elsewhere.
    const hpo = '#dx_hpo_terms textarea';
    await page.focus(hpo);
    await page.keyboard.type('HP:0001250');
    await page.$eval('#shep-dx-stop-btn', (b) => b.click());
    await asked(true);
    await page.keyboard.type(' HP:0001263');
    out.typingAsked = await focus();
    await page.$eval('#shep-dx-stop-keep', (b) => b.click());
    await asked(false);
    out.typingKept = await focus();
    await page.$eval('#shep-dx-stop-btn', (b) => b.click());
    await asked(true);
    await page.$eval('#shep-dx-stop-now', (b) => b.click());
    await asked(false);
    out.typingStopped = await focus();
    await page.$eval('#shep-dx-stop-btn', (b) => b.click());
    await asked(true);
    out.typingCloseMs = await changedElsewhere();
    out.typingClosed = await focus();
    out.typed = await page.$eval(hpo, (t) => t.value);
    // The keyboard alone: Enter on ■ Stop inference, then on Keep serving
    // (the next Enter goes where the first left focus: read and stop here
    // when that is not Keep serving).
    await enterOnStop();
    out.asked = await focus();
    if (out.asked.on !== 'shep-dx-stop-keep') { console.log(JSON.stringify(out)); await browser.close(); return; }
    await page.keyboard.press('Enter');
    await asked(false);
    out.kept = await focus();
    // Keep serving focused, then the card's read closes the question.
    await enterOnStop();
    out.timerAsked = await focus();
    out.timerCloseMs = await changedElsewhere();
    out.timer = await focus();
    // Keep serving focused, then the reader clicks on the page's text: focus
    // is on the body while Keep serving is still drawn, and the read that
    // then closes the question gives it none.
    await enterOnStop();
    await clickText();
    out.clicked = await focus();
    out.clickedCloseMs = await changedElsewhere();
    out.clickedRead = await focus();
    // Keep serving focused, then D8 refuses and a model changed elsewhere, in
    // one read: the question closes and the card's other controls are drawn
    // locked, so focus is on the body with nothing to place it on. The reader
    // clicks on the page's text (the body has focus already: no focus event),
    // access comes back, and the read that unlocks ■ Stop inference gives it
    // no focus.
    await enterOnStop();
    write(plan.access, '0');
    out.lockedCloseMs = await changedElsewhere();
    await stopLocked(true);
    out.locked = await focus();
    await clickText();
    out.lockedClicked = await focus();
    write(plan.access, '1');
    await stopLocked(false);
    out.unlocked = await focus();
    // Enter on ■ Stop inference now, three times: the stop's stand-in
    // releases nothing, then nothing with the card read after it failing (a
    // failed step in Stop now's chain), then the model.
    for (const name of ['stillServed', 'failedStep', 'released']) {
      await enterOnStop();
      await page.focus('#shep-dx-stop-now');
      await page.keyboard.press('Enter');
      await asked(false);
      out[name] = await focus();
    }
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_focus_the_stop_question_hides_goes_to_the_next_card_control(monkeypatch, tmp_path):
    """OPS-RECHECK-N1S's review, F3, and its recheck: the question takes the
    place of the card's actions, so a drawing that swaps them hid the focused
    control and focus fell to the page's body: Enter on ■ Stop inference (at
    490587c it stayed on the button), Keep serving and ■ Stop inference now
    hiding themselves, and the card's read closing a question a model changed
    elsewhere left stale (at b10355a, whose step was chained to the swapping
    events only).
    One keeper for the card (`dp.STOP_FOCUS_HEAD`, in the page's head)
    remembers the swapped control focus is on and, when a drawing leaves it
    not drawn with focus on nothing, focuses the first drawn and enabled of
    Keep serving, ■ Stop inference and Change model…, whichever event drew.
    In a real browser (Node and Playwright, skipped without), an operator
    with a model loaded, at the owner's window:

    - Enter on ■ Stop inference: Keep serving is focused, its focus drawn;
    - Enter on Keep serving: ■ Stop inference is focused, its focus drawn;
    - Keep serving focused and a model changed elsewhere: the card's next read
      closes the question and ■ Stop inference is focused, its focus drawn;
    - Enter on ■ Stop inference now: ■ Stop inference is focused while the
      model still serves (the stop's stand-in released nothing), also when the
      card read after the stop fails (a failed step of its chain), and Change
      model… once nothing does (it released the model);
    - each control the keyboard paths focus is in view;
    - focus elsewhere is not taken: the HPO box being typed in keeps it, and
      its text, while the question opens, Keep serving and ■ Stop inference
      now close it and the card's read does; a reader who clicked on the
      page's text (focus on the body, Keep serving still drawn) is given no
      focus by the read that then closes the question, nor one who clicked on
      text while the body already had focus (D8 refused and a model changed
      elsewhere in one read closed the question and drew the other controls
      locked) by the read that unlocks ■ Stop inference;
    - stacked (1280 x 1280: the display floor's width, no wider than tall),
      Enter on ■ Stop inference, the
      page swiped to the top (a touch press, which moves no focus, then the
      scroll), the card's read closing the question: focus on ■ Stop
      inference and the page's scroll where the reader left it;
    - the read-only viewer's ■ Stop inference is drawn and disabled: it takes
      no focus and Enter opens nothing.
    Fails on 44d29b6 (the focus on the body after Enter on ■ Stop inference),
    on b10355a (the focus on the body after the card's read and after a
    failed step of Stop now's chain) and on 6d77a80 (the page scrolled from 0
    to the placed control, and ■ Stop inference focused after the click on
    text)."""
    from types import SimpleNamespace

    from src.api.routes import pipeline
    from src.webui import shell
    from src.webui.app import mount_options
    from tests.fixtures.browser import QUEUE_JS, READ_ONLY_HEADERS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    page = {"serving": True, "operator": True, "stops": 0, "fail": False}
    # The served model's generation (the browser script writes one more):
    # 0 is the model the stand-ins describe, each next one another checkpoint.
    model = tmp_path / "model.txt"
    model.write_text("0")
    # D8's answer (the browser script writes "0" for a refusal: D8's own,
    # a request without a scope, on every event of the panel).
    access = tmp_path / "access.txt"
    access.write_text("1")
    real_access = dp.operator_access

    def operator_access(request):
        return real_access(request if access.read_text() == "1" else None)

    def status(*args, **kwargs):
        if not page["serving"]:
            return dict(_NOTHING_SERVED), None
        identity, generation = _served_identity(), int(model.read_text())
        if generation:
            identity["checkpoint"] = {"state": "verified",
                                      "sha256": _digest(f"elsewhere-{generation}")}
        return {**_status_serving(identity),
                "checkpoint_meta": {"epoch": 0, "completed_epochs": 1}}, None

    def stop(request):
        page["stops"] += 1
        page["serving"] = page["stops"] < 4
        page["fail"] = page["stops"] == 3
        return SimpleNamespace(success=not page["serving"], released=not page["serving"],
                               message="Stop inference (the test's stand-in).",
                               status=SimpleNamespace(model_dump=lambda: status()[0]))

    real_refresh = dp.refresh_card

    def refresh(*args, **kwargs):
        if page["fail"]:
            page["fail"] = False
            raise RuntimeError("The card's read failed (the test's stand-in).")
        return real_refresh(*args, **kwargs)

    monkeypatch.setattr(dp.card, "read_status_within", status)
    monkeypatch.setattr(pipeline, "run_stop", stop)
    monkeypatch.setattr(dp, "refresh_card", refresh)
    monkeypatch.setattr(dp, "operator_access", operator_access)
    monkeypatch.setattr(dp, "memory_after_stop_html", lambda resources=None: "")
    trained = _digest("dataset")
    monkeypatch.setattr(dp.card, "served_facts", lambda s, **k: {
        "key": dp.card.served_key(s), "operator": page["operator"], "serving": "demo",
        "workspaces": [{"name": "demo", "dataset_fingerprint": trained}],
        "item": {"architecture": "gatv2", "run": "20261002-000000_disease_bbbbbb",
                 "completed_epochs": 1, "sha256": CHECKPOINT_SHA},
        "item_problem": None, "recorded": {"state": "none"},
        "trained": {"state": "read", "fingerprint": trained, "problem": None},
        "cohorts": None})
    with gr.Blocks(analytics_enabled=False, fill_width=True) as demo:
        shell.build_shell(demo, {**{name: (lambda ctx: None)
                                    for name in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
    script = _STOP_FOCUS_TEST_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
    seen = {}
    with served(demo, **mount_options()) as base:
        for viewer, headers, window in (("operator", None, {}),
                                        ("stacked", None, {"w": 1280, "h": 1280}),
                                        ("readonly", READ_ONLY_HEADERS, {})):
            page["operator"] = headers is None
            plan = tmp_path / f"{viewer}.json"
            plan.write_text(json.dumps({"readonly": headers is not None, "headers": headers,
                                        "stacked": viewer == "stacked", "model": str(model),
                                        "access": str(access), **window}))
            seen[viewer] = run_node(script, tmp_path, base[:-len("gradio_api")], str(plan),
                                    timeout=300)
            page["serving"] = True
    got, stacked = seen["operator"], seen["stacked"]
    # Where focus is after each step (the control, the question open, its
    # focus drawn), all at once, so a failure shows every path; with the
    # page's scroll at the phone's window before and after the read's close.
    where = {step: (at["on"], at["question"], bool(at["drawn"] and at["visible"]
                                                   and at["outline"] != "none"))
             for step, at in {**got, **stacked}.items() if isinstance(at, dict)}
    expected = {
        "typingAsked": ("TEXTAREA", True), "typingKept": ("TEXTAREA", False),
        "typingStopped": ("TEXTAREA", False), "typingClosed": ("TEXTAREA", False),
        "asked": ("shep-dx-stop-keep", True), "kept": ("shep-dx-stop-btn", False),
        "timerAsked": ("shep-dx-stop-keep", True), "timer": ("shep-dx-stop-btn", False),
        "clicked": (None, True), "clickedRead": (None, False),
        "locked": (None, False), "lockedClicked": (None, False), "unlocked": (None, False),
        "stillServed": ("shep-dx-stop-btn", False), "failedStep": ("shep-dx-stop-btn", False),
        "released": ("shep-dx-change-btn", False),
        "stackedAsked": ("shep-dx-stop-keep", True), "stackedAway": ("shep-dx-stop-keep", True),
        "stackedClosed": ("shep-dx-stop-btn", False)}
    found = {step: where.get(step, (None, None, None))[:2] for step in expected}
    found["scrollY"] = tuple(stacked.get(step, {}).get("y") for step in ("stackedAway",
                                                                         "stackedClosed"))
    assert found == {**expected, "scrollY": (0, 0)}, (got, stacked)
    # After the keyboard, each focus placed is drawn as focused, and in view.
    for step in ("asked", "kept", "timerAsked", "timer", "stillServed", "failedStep", "released"):
        assert where[step][2] and got[step]["inView"], (step, got[step])
    assert got["typed"] == "HP:0001250 HP:0001263", got
    assert page["stops"] == 4 and model.read_text() == "5"
    readonly = seen["readonly"]
    assert readonly["button"] == {"drawn": True, "disabled": True}, readonly
    # Enter went to whatever held focus before (the page's tab): nothing opened.
    assert readonly["after"]["on"] == readonly["before"]["on"] != "shep-dx-stop-btn", readonly
    assert not readonly["after"]["question"], readonly
    # The keeper is the page head's, once.
    assert mount_options()["head"].count(dp.STOP_FOCUS_HEAD) == 1


# --------------------------------------------------------------------------- status marks (R-1c, B72-N7)
_RAW_HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")
_COLOUR_EMOJI = ("🟢", "🟡", "⚪", "🔴", "⚠")


def test_evidence_marks_are_the_shared_status_marks_in_the_page_and_the_report():
    """R-1c: the Evidence column, the details' label and the report drew one
    raw-hex dot (#d69e00 at 2.4:1) or a colour emoji for every state. Each
    label is now its status mark: strong ● OK, weak ▲ to watch, insufficient
    ○ neutral, by `renderers.status_mark` (the status tokens), its word kept;
    the report uses the same shapes."""
    from src.webui.components.renderers import status_mark

    result = _sample_result()
    result["candidates"][1]["evidence_label"] = "Weak path support"
    table = dp.candidates_table_html(result["candidates"], 1, dp.DISEASE_TASK)
    assert status_mark("ok", "Strong path support") in table
    assert status_mark("warn", "Weak path support") in table
    details = dp.evidence_html(_sample_result()["candidates"][0])
    assert status_mark("ok", "<b>Strong path support</b>", words_html=True) in details
    css = dp.PAGE_CSS
    assert "shep-dx-dot" not in table + details + css
    md = dp._build_results_report_md(result)
    assert "● Strong path support" in md and "▲ Weak path support" in md
    for glyph in _COLOUR_EMOJI:
        assert glyph not in table + details + md, glyph
    # A label the API has not listed keeps its word and draws no mark.
    assert dp._evidence_mark("Something new") == "Something new"


def test_the_results_banners_and_warnings_draw_the_shared_marks_not_their_own():
    """B72-N7: the identity banners drew their own ⚠ before each headline and
    the warnings line read "⚠ Warnings: …"; both use the shared mark (▲ to
    watch, ✕ for the not-reported error), and no rendered result HTML holds a
    ⚠."""
    from src.webui.components.renderers import status_mark

    result = _result_with(_served_identity())
    body = dp.results_body_html(result, 1) + dp.banners_html(result)
    assert "⚠" not in body
    assert status_mark("warn", "low phenotype count") in body
    assert 'class="shep-st shep-st-warn"><span class="shep-st-shape" aria-hidden="true">▲' in (
        dp.banners_html(result))
    assert not _RAW_HEX.search(dp.banners_html(result))


# ----------------------------------------- T06-D: the results and details, each fact once
def _visible(html):
    """An HTML fragment's visible words: closed disclosures and tags dropped,
    spaces folded (what a reader sees before opening anything)."""
    text = re.sub(r"<details.*?</details>", " ", html, flags=re.S)
    return " ".join(re.sub(r"<[^>]+>", " ", text).replace("&#x27;", "'").split())


def _paths_result():
    """The disease row of `_sample_result` with five direct paths of 1 to 4
    hops, as the API sends them (shortest first by the evidence panel), and
    the graph's names read for its terms."""
    result = _sample_result()
    first = result["candidates"][0]
    first["evidence_package"] = {
        "mode": "direct_path", "evidence_label": "Strong path support", "min_path_length": 1,
        "summary": "Direct knowledge-graph evidence found (shortest path = 1 hop).",
        "direct_paths": [
            ["hpo:HP:0001263", "mondo:MONDO:0011073"],
            ["hpo:HP:0001250", "disgenet:SCN1A", "mondo:MONDO:0011073"],
            ["hpo:HP:0001263", "disgenet:SCN1A", "mondo:MONDO:0011073"],
            ["hpo:HP:0001250", "disgenet:SCN1A", "hpo:HP:0001263", "mondo:MONDO:0011073"],
            ["hpo:HP:0001263", "disgenet:SCN1A", "hpo:HP:0001250", "disgenet:CDKL5",
             "mondo:MONDO:0011073"]]}
    first["matching_phenotypes"] = ["HP:0001263"]
    first["supporting_genes"] = ["SCN1A", "CDKL5"]
    result["_names"] = {"HP:0001250": "Seizure", "HP:0001263": "Global developmental delay",
                        "hpo:HP:0001250": "Seizure", "hpo:HP:0001263": "Global developmental delay",
                        "mondo:MONDO:0011073": "Dravet syndrome", "disgenet:SCN1A": "SCN1A",
                        "disgenet:CDKL5": "CDKL5"}
    return result


def test_the_table_counts_each_candidates_phenotypes_k_of_n():
    """R-1d: the table was Rank, Disease, Score, Evidence: how many of the
    query's phenotypes a disease is annotated with was only in the selected
    row's details. A Phenotypes column says k/N, computed here from the
    query as used and the row's matching phenotypes (no API change), with
    its words in the cell's title and its ⓘ; the report's table the same."""
    result = _sample_result()
    assert dp.phenotype_match(result, result["candidates"][0]) == (1, 2)
    assert dp.phenotype_match(result, result["candidates"][1]) == (0, 2)
    # No account of the query: the distinct ids sent; neither: not reported.
    older = {**result, "phenotype_input": None, "_query_phenotypes": ["HP:0001250"] * 2}
    assert dp.phenotype_match(older, result["candidates"][0]) == (1, 1)
    bare = {k: v for k, v in result.items() if k not in ("phenotype_input", "_query_phenotypes")}
    assert dp.phenotype_match(bare, result["candidates"][0]) is None
    body = dp.results_body_html(result, 1)
    heads = re.findall(r'<th scope="col"[^>]*>([^<]+)', body)
    assert heads == ["Rank", "Disease", "Score", "Phenotypes", "Evidence"]
    assert 'data-help="dx-phenotypes"' in body and "dx-phenotypes" in dp.TOPIC_HELP
    cells = re.findall(r'<td class="shep-num" title="([^"]+)">([^<]+)</td>', body)
    assert cells == [("1 of the 2 phenotypes used are annotated to this disease", "1 / 2"),
                     ("0 of the 2 phenotypes used are annotated to this disease", "0 / 2")]
    assert "not reported" in dp.results_body_html(bare, 1)
    table = dp._build_results_report_md(result).split("## Ranked candidates")[1]
    assert "| 1 | **Dravet syndrome** | -0.280 | 1 / 2 |" in table


def test_the_details_header_is_rank_name_and_id_and_each_score_is_said_once():
    """R-1b: the details header repeated the selected row's score beside it
    ("MONDO:0012091 Score -2.844"), and a gene's details its model and SP
    similarities. The header is #rank, name and id only, for every kind; each
    score string of the selected row is on the page once outside the
    identity drawer and the exports (the table, the header and every details
    view the page draws)."""
    result = _paths_result()
    # The pipeline's written explanation opens with the candidate and its
    # score, as the API writes it (R-1b: shown as the Explanation view, the
    # row's score was on screen twice).
    written = ("## Diagnosis Candidate: Dravet syndrome\n"
               "Score: -0.280 (a ranking score, not a calibrated disease probability)\n\n"
               "### Matching Phenotypes\n- Global developmental delay (HP:0001263)\n")
    result["candidates"][0]["explanation"] = written
    for segment in ("evidence", "explanation", "phenotypes", "paths"):
        out = dp.details_outputs(result, 1, segment)
        page = _visible(dp.results_body_html(result, 1) + out["details_hd"]
                        + out["details_html"]["value"])
        assert page.count("-0.280") == 1, segment
    # The Explanation view as first shown: what the explanation sets out, from
    # the result, the score referred to by the table; the explanation itself
    # whole and unchanged in the Markdown view, drawn only while its fold is
    # open (closed until the reader opens it).
    out = dp.details_outputs(result, 1, "explanation")
    assert _visible(out["details_html"]["value"]) == (
        "Score " + dp.EXPLANATION_SCORE + " Matching phenotypes listed under Matching "
        "phenotypes › Supporting genes SCN1A CDKL5 Direct paths 5 · listed under Paths ›")
    assert out["details_html"]["value"].endswith(
        '<details class="shep-more shep-dx-written"><summary>Written explanation ›</summary>'
        '</details></div>')
    assert out["details_md"]["value"] == written
    assert ("#shep-tab-clinical #shep-dx-details-bd:has(details.shep-dx-written:not([open])) "
            "#shep-dx-explanation { display: none !important; }") in dp.PAGE_CSS
    hd = dp.details_header_html(result["candidates"][0], "disease_task/v1")
    assert _visible(hd) == "#1 Dravet syndrome MONDO:0011073"
    gene = _gene_result()
    out = dp.details_outputs(gene, 1)
    page = _visible(dp.results_body_html(gene, 1) + out["details_hd"]
                    + out["details_html"]["value"])
    for value in ("0.610", "0.400", "0.820"):        # score, model and SP similarity
        assert page.count(value) == 1, value
    assert _visible(out["details_hd"]) == "#1 SCN1A disgenet:SCN1A"
    patients = _patients_result()
    out = dp.details_outputs(patients, 1)
    page = _visible(dp.results_body_html(patients, 1) + out["details_hd"]
                    + out["details_html"]["value"])
    assert page.count("-0.120") == 1
    # The name drawn by the shared text roles (one unit, "case-07" never broken after its hyphen).
    assert out["details_hd"].count(r.whole_words("case-07")) == 1
    assert _visible(out["details_hd"]).endswith("Reference patient")


def test_evidence_is_an_answer_then_facts_with_the_narrative_folded():
    """R-3 and NEW-diagnosis-2: the Evidence view quoted the summary
    ("shortest path = 1 hop"), then "Mode A — Direct path evidence" (a
    retired pipeline's mode) and "Shortest: 1 hop · 5 direct paths": the
    shortest path twice. Now the label answers, the facts are one summary
    list (Shortest path, Direct paths, Supporting genes), the server's
    narrative is folded under "Written summary ›", and the shortest path's
    length is said once on the view as shown. Evidence with no path keeps
    its narrative as the answer's sentence, once."""
    result = _paths_result()
    html = dp.evidence_html(result["candidates"][0])
    assert "Mode" not in html and "<blockquote" not in html
    # A record of the earlier rule (BACKLOG 118): its label read by that rule,
    # with what it was, a shortest-distance grouping and not a confidence.
    assert _visible(html) == ("● Strong path support " + dp._ev.LEGACY_NOTE + " Shortest path "
                              "1 hop Direct paths 5 · listed under Paths › Supporting genes "
                              "SCN1A CDKL5")
    assert re.findall(r'<dt class="shep-k">([^<]+)</dt>', html) == [
        "Shortest path", "Direct paths", "Supporting genes"]
    assert ('<details class="shep-more shep-dx-ev-more"><summary>Written summary ›</summary>'
            '<p>Direct knowledge-graph evidence found (shortest path = 1 hop).</p></details>') in html
    assert _visible(html).count("1 hop") == 1
    none = dp.evidence_html(result["candidates"][1])
    assert _visible(none) == ("○ Insufficient evidence " + dp._ev.LEGACY_NOTE
                              + " No usable evidence")
    assert "validated via independent clinical judgment" not in none
    md = dp._format_evidence_detail(result["candidates"][0], result["_names"])
    assert "Mode A" not in md and "- **Shortest path**: 1 hop" in md
    assert "1. Global developmental delay (HP:0001263) → Dravet syndrome (MONDO:0011073)" in md


def test_matching_phenotypes_are_split_annotated_or_not_name_first():
    """R-3: the Matching phenotypes view listed bare ids ("HP:0001263"). It
    splits the query's phenotypes as used by whether the graph annotates each
    directly to this disease, with the counts, each name first and its id
    muted; an id the graph gave no name stays an id."""
    result = _paths_result()
    html = dp.phenotypes_html(result["candidates"][0], result)
    assert _visible(html).startswith(
        "Annotated to this disease (1) Global developmental delay HP:0001263 "
        "Not annotated (1) Seizure HP:0001250 ")
    assert ('Global developmental delay <span class="shep-dx-id shep-mono">HP:0001263</span>') in html
    assert dp._e(dp.MATCHING_NOTE) in html
    nameless = {**result, "_names": {}}
    assert "<li><code>HP:0001263</code></li>" in dp.phenotypes_html(
        result["candidates"][0], nameless)
    second = dp.phenotypes_html(result["candidates"][1], result)
    assert "None of the query" in second and "Not annotated (2)" in second
    hostile = {**result, "_names": {"HP:0001263": "<img src=x onerror=alert(1)>"}}
    assert "<img" not in dp.phenotypes_html(result["candidates"][0], hostile)


def test_paths_show_the_three_shortest_named_and_the_rest_behind_more():
    """R-3: the Paths view listed every path by bare ids
    ("HP:0001250 → CDKL5 → MONDO:0012091"). The three shortest are chips of
    named steps, shortest first; the other two are under "More paths (2) ›";
    a gene, whose name is its symbol, says it once."""
    result = _paths_result()
    html = dp.paths_html(result["candidates"][0], result)
    shown = html.split("<details")[0]
    assert shown.count('<li class="shep-dx-path">') == 3
    assert ('<span class="shep-dx-step">Global developmental delay <span class="shep-dx-id shep-mono">'
            'HP:0001263</span></span>') in shown
    assert '<span class="shep-dx-step"><code>SCN1A</code></span>' in shown
    assert "More paths (2) ›</summary>" in html and 'start="4"' in html
    assert _visible(html).count("→") == 1 + 2 + 2
    # Drawn shortest first even when the response lists them otherwise.
    shuffled = _paths_result()
    pkg = shuffled["candidates"][0]["evidence_package"]
    pkg["direct_paths"] = pkg["direct_paths"][::-1]
    again = dp.paths_html(shuffled["candidates"][0], shuffled).split("<details")[0]
    steps = [item.count('class="shep-dx-step"') for item in again.split("</li>")[:-1]]
    assert steps == [2, 3, 3]


def test_a_run_names_its_terms_from_its_own_graph_only(served):
    """R-5 and R-3: names came only with explanations, in their text. A run
    reads the served graph's names of the terms its result names
    (`served_status.node_names`), only while the graph served is the
    result's own by its digest: the "Used" row says each name first, its id
    muted; another digest reads no name, and the page shows ids."""
    from src.webui.components import served_status

    out = _run(f"{SEIZURE}, {DELAY}, Hypotonia")
    result = out["results_state"]
    names = result["_names"]
    digest = result["served_identity"]["graph"]["kg_sha256"]
    assert names == served_status.node_names(digest, dp._wanted_names(result))
    assert set(names) >= {SEIZURE, DELAY}
    used = out["results_body"].split("Used (2)</dt>")[1].split("</dd>")[0]
    assert (f'{dp._e(names[SEIZURE])} <span class="shep-dx-id shep-mono">{SEIZURE}</span>') in used
    assert served_status.node_names("0" * 64, [SEIZURE]) == {}
    assert served_status.node_names(None, [SEIZURE]) == {}


def test_the_csv_and_report_carry_the_used_and_not_used_split():
    """R-5: the CSV had no used / not-used split, and the report listed ids
    alone. The CSV's two query columns hold the ids used and each entry not
    used with its reason, on every row; the report names each used term."""
    result = {**_audit_result(), "_names": {"HP:0001250": "Seizure"}}
    _header, records, _rows = _csv_records(dp._build_results_csv(result))
    assert {(r["phenotypes_used"], r["phenotypes_not_used"]) for r in records} == {(
        "HP:0001250; HP:0001263",
        "Hypotonia (not an HPO id, not sent); HP:9999999 (not in the model's graph); "
        "HP:0001250 (a repeat, scored once)")}
    none = _csv_records(dp._build_results_csv({**result, "phenotype_input": None}))[1]
    assert none[0]["phenotypes_used"] == none[0]["phenotypes_not_used"] == "not_reported"
    md = dp._build_results_report_md(result)
    assert "- **Phenotypes used**: Seizure (HP:0001250), HP:0001263" in md
    assert ("**Phenotypes annotated to this disease** (1 of 2 used): Seizure (HP:0001250)"
            in md)


def test_the_results_header_says_no_milliseconds_and_the_report_keeps_them():
    """R-23: the header read "5 candidates · 63.1 ms · produced 09:50:54 UTC"
    (two " · "). The time taken is not the clinician's: the header says the
    count and when, one " · "; the report keeps "Inference time (ms)"."""
    hd = dp.results_header_html({**_sample_result(), "timestamp": "2026-07-07T16:00:00"})
    assert " ms" not in hd and "123.4" not in hd
    assert _visible(hd) == "Diagnosis results 2 candidates · produced 16:00:00 UTC"
    # The two facts by the shared chain (one separator, each fact a unit), no literal " · ".
    assert hd.count(r.SEP) == 1 and " · " not in hd.replace(r.SEP, "")
    assert "- **Inference time (ms)**: 123.4" in dp._build_results_report_md(_sample_result())


def test_the_card_time_reads_the_same_on_every_poll():
    """R-23: the card read "checked 09:48:12 UTC", then "checked 09:48:27
    UTC" 12 s later: its visible text changed on every 5 s read. Current, it
    reads "current", the read's time in its title only."""
    first = _card(_status_serving(_served_identity()), at="2026-07-07T16:00:00")
    later = _card(_status_serving(_served_identity()), at="2026-07-07T16:00:05", state=first)
    a, b = dp.card.time_html(first), dp.card.time_html(later)
    assert a != b and _visible(a) == _visible(b) == "current"
    assert 'title="Status read at 16:00:05 UTC. Read again every 5 s."' in b


def test_the_card_drops_its_synthetic_chip_while_the_results_banner_says_it():
    """R-26: "synthetic" was said by the card's chip, the results banner and
    the drawer at once. While a result's synthetic banner from the identity
    the card shows is on screen, the card leaves its chip out; a result from
    another model (or none) keeps it, as it speaks of what is served now."""
    state = _card(_status_serving(_served_identity()))
    result = _sample_result()
    assert dp.compare_with_served(result, state)["state"] == "equal"
    assert dp.synthetic_banner_shown(result, state)
    shown = dp.card_outputs(state, result, "idle")["card_body"]
    assert "synthetic data" not in shown
    assert "synthetic data" in dp.card_outputs(state, None, "idle")["card_body"]
    other = _result_with(_served_identity(origin="files"))
    assert not dp.synthetic_banner_shown(other, state)
    assert "synthetic data" in dp.card_outputs(state, other, "idle")["card_body"]


def test_the_identity_drawer_leaves_the_device_line_to_the_footer():
    """R-26 and NEW-diagnosis-1: with the identity drawer open, the device line
    was on screen twice or three times (the results footer, Model Facts'
    Uses, the drawer's boundary). The drawer's two views say it nowhere: the
    footer, always in view beside them, says it once; the report keeps its
    own; Model in use has no Uses section, its sections all open."""
    state = _card(_status_serving(_served_identity()))
    result = _sample_result()
    drawer = dp.identity_outputs({"open": True, "seg": "model"}, state, result)["id_model"]
    assert dp.NOT_A_MEDICAL_DEVICE not in drawer["value"]
    assert "<details" not in drawer["value"] and 'data-sec="uses"' not in drawer["value"]
    this = dp.identity_outputs({"open": True, "seg": "result"}, state, result)["id_result_html"]
    assert dp.NOT_A_MEDICAL_DEVICE not in this["value"]
    assert _NOT_A_DEVICE in dp._build_results_report_md(result)
    focused = dp.open_identity(state, result, "model", "evidence")["id_model"]["value"]
    assert 'data-sec="evidence" data-shep-focus="true"' in focused
    assert "data-shep-focus" not in dp.open_identity(state, result)["id_model"]["value"]


def test_each_opening_of_model_in_use_is_a_request_of_its_own():
    """R-28: Details › and "Recorded results ›" each draw Model in use with a
    token of their own (``data-shep-open``), so its view scrolls on every
    request, the drawer already open or not, and the card's redraws of the
    same opening (its reads, a diagnosis) carry the same token and move
    nothing."""
    state = _card(_status_serving(_served_identity()))
    result = _sample_result()
    token = re.compile(r'^<div data-shep-open="(\d+)">')
    first = dp.open_identity(state, result, "model", "evidence")
    again = dp.open_identity(state, result, "model", "evidence")
    details = dp.open_identity(state, result)
    tokens = [token.match(out["id_model"]["value"]).group(1) for out in (first, again, details)]
    assert len(set(tokens)) == 3, tokens
    assert first["identity_view"]["opened"] == int(tokens[0])
    redrawn = dp.identity_outputs(first["identity_view"], state, result)["id_model"]["value"]
    assert redrawn == first["id_model"]["value"]
    untold = dp.identity_outputs({"open": True, "seg": "model"}, state, result)["id_model"]
    assert untold["value"].startswith('<div data-shep-open="">')


#: R-28's two openers in a browser (1440 x 900, a stand-in disease model
#: served), each read once what is drawn holds still: Details ›, then
#: "Recorded results ›" with the drawer open, then again after the reader
#: scrolled back up; the drawer closed, "Recorded results ›", then Details ›.
#: The drawer's scroll region (top, room) and where Evidence and the first
#: section are against it, after each.
_OPENERS_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1440, height: 900 } })).newPage();
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForFunction(() => /Disease task model/.test((document.querySelector('#shep-dx-card') || {}).textContent || ''),
                             null, { timeout: 30000 });
  const read = () => page.evaluate(() => {
    const bd = document.querySelector('#shep-dx-identity-bd'), box = bd.getBoundingClientRect();
    const at = (s) => (s ? Math.round(s.getBoundingClientRect().top - box.top) : null);
    return { top: Math.round(bd.scrollTop), room: bd.scrollHeight - bd.clientHeight, view: bd.clientHeight,
             evidence: at(document.querySelector('#shep-dx-id-model [data-sec="evidence"]')),
             first: at(document.querySelector('#shep-dx-id-model [data-sec]')) };
  });
  // Until the drawer's region and its content hold still for two frames.
  const still = () => page.evaluate(async () => {
    let last = null;
    for (let i = 0; i < 60; i++) {
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const bd = document.querySelector('#shep-dx-identity-bd');
      const now = [bd.scrollTop, bd.scrollHeight, document.querySelector('#shep-dx-id-model').innerHTML].join('|');
      if (now === last) { return i; }
      last = now;
    }
    return -1;
  });
  const opened = async (click, focus) => {
    const token = await page.evaluate(() => {
      const t = document.querySelector('#shep-dx-id-model [data-shep-open]');
      return t ? t.getAttribute('data-shep-open') : null; });
    await page.click(click);
    await page.waitForFunction(([before, focus]) => {
      const view = document.querySelector('#shep-dx-id-model');
      const t = view && view.offsetParent && view.querySelector('[data-shep-open]');
      const drawn = t ? t.getAttribute('data-shep-open') !== before
                      : view && view.offsetParent && view.querySelector('[data-sec]');
      return drawn && !!view.querySelector('[data-sec="evidence"][data-shep-focus]') === focus;
    }, [token, focus], { timeout: 20000 });
    await still();
    return read();
  };
  const details = () => opened('#shep-dx-details-btn', false);
  const recorded = () => opened('#shep-dx-card-body button[data-key="evidence"]', true);
  const seen = {};
  seen.details = await details();
  seen.then_recorded = await recorded();
  await page.evaluate(() => { document.querySelector('#shep-dx-identity-bd').scrollTop = 0; });
  await still();
  seen.recorded_again = await recorded();
  await page.click('#shep-dx-identity-close button[data-key="close"]');
  await page.waitForSelector('#shep-dx-identity', { state: 'hidden' });
  seen.recorded_closed = await recorded();
  seen.then_details = await details();
  // The reader scrolls to the drawer's end; the card's next status read
  // (its time's markup changes with each read) moves nothing.
  await page.evaluate(() => { const bd = document.querySelector('#shep-dx-identity-bd'); bd.scrollTop = bd.scrollHeight; });
  await still();
  seen.at_the_end = await read();
  const time = await page.evaluate(() => document.querySelector('#shep-dx-card-time .shep-dx-checked').outerHTML);
  await page.waitForFunction((h) => { const el = document.querySelector('#shep-dx-card-time .shep-dx-checked');
                                      return el && el.outerHTML !== h; }, time, { timeout: 30000 });
  await still();
  seen.after_a_read = await read();
  console.log(JSON.stringify(seen));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_details_opens_model_in_use_at_its_top_and_recorded_results_at_evidence(monkeypatch,
                                                                              tmp_path):
    """R-28 as drawn (Node and Playwright, skipped without), with the drawer's
    region taller than its view: Details › shows Model in use from its top
    (Warnings first) and "Recorded results ›" scrolls Evidence to the top of
    the drawer's view, whichever was asked first and with the drawer open or
    closed, and again after the reader scrolled; the card's status read after
    the reader scrolled moves nothing (a redraw is no new opening). Before,
    only a drawer opened from closed scrolled (on its mount): Details › then
    Recorded results ›
    left Evidence below the fold, and Recorded results › then Details › left
    the drawer scrolled at Evidence, Warnings above its top."""
    from src.webui import shell
    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    status = _status_serving(_task_identity("disease_task"))
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (status, None))
    monkeypatch.setattr(dp.card, "served_facts", lambda s, **k: {
        "key": dp.card.served_key(s), "operator": True, "workspaces": [], "serving": None,
        "item": None, "item_problem": None, "recorded": None, "trained": None,
        "cohorts": None})
    with gr.Blocks() as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
    with served(demo, **mount_options()) as base:
        seen = run_node(_OPENERS_JS, tmp_path, base[:-len("gradio_api")])
    room = seen["details"]["room"]
    assert room > 0, seen                 # the drawer has more than its view holds
    for step in ("details", "then_details"):
        assert seen[step]["top"] == 0 and seen[step]["first"] <= 16, (step, seen)
    for step in ("then_recorded", "recorded_again", "recorded_closed"):
        drawn = seen[step]
        assert drawn["top"] > 0, (step, seen)
        assert abs(drawn["evidence"]) <= 2 or drawn["top"] == drawn["room"], (step, seen)
    # A redraw is no new opening: the region stays at the end the reader scrolled to. Its room is
    # read there, not at its top state: scrolled, the region takes back the room of H01's band
    # (the skill's §2 R-CUE), so it is taller, and its room smaller, than at its top (the
    # integration of LR2c/d/g, 2026-12-08: 60 px of room at the top, 51 at the end).
    end = seen["at_the_end"]
    assert end["top"] == end["room"] > 0, seen
    assert seen["after_a_read"]["top"] == end["top"] and seen["after_a_read"]["room"] == end["room"], seen
#: fixture: the real application and pipeline, explanations on): a query run;
#: then what one screen says, view by view, with the counts a reader sees
#: (`innerText`, so a closed disclosure's words are not counted).
_ONCE_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 } })).newPage();
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForSelector('#dx_hpo_terms textarea', { state: 'visible', timeout: 30000 });
  await page.waitForFunction(() => /Disease task model/.test(document.querySelector('#shep-dx-card').textContent),
                             null, { timeout: 30000 });
  await page.fill('#dx_hpo_terms textarea', process.argv[3]);
  await page.click('#shep-dx-run-btn');
  await page.waitForFunction(() => /#1/.test(document.querySelector('#shep-dx-details-hd').textContent),
                             null, { timeout: 60000 });
  const body = () => page.evaluate(() => document.body.innerText);
  const count = (text, s) => text.split(s).length - 1;
  const seen = {};
  let text = await body();
  const score = (await page.innerText('#shep-dx-results-body tbody tr:first-child td:nth-child(3)')).trim();
  seen.evidence = { score: count(text, score), mode: count(text, 'Mode A'),
                    shortest: count(text, 'shortest path =') + count(text, 'Shortest path'),
                    device: count(text, 'Not a certified medical device'),
                    ms: /\d ms\b/.test(await page.innerText('#shep-dx-results-hd')),
                    kn: await page.innerText('#shep-dx-results-body tbody tr:first-child td:nth-child(4)'),
                    head: await page.innerText('#shep-dx-details-hd') };
  const seg = async (name) => {
    await page.click(`#shep-dx-seg label:has-text("${name}")`);
    await page.waitForFunction((n) => {
      const r = document.querySelector('#shep-dx-seg input:checked');
      return r && r.closest('label').textContent.includes(n);
    }, name, { timeout: 20000 });
  };
  await seg('Explanation');
  // As first shown: the view's lead, the written explanation under its fold.
  await page.waitForFunction(() => /Written explanation/.test(document.querySelector('#shep-dx-details-body').innerText),
                             null, { timeout: 20000 });
  text = await body();
  // (A hidden element's innerText is its whole text: what is drawn is its boxes.)
  const drawn = () => page.evaluate(() => document.querySelector('#shep-dx-explanation').getClientRects().length);
  seen.explanation = { score: count(text, score), written: await drawn() };
  // The fold opened: the written explanation, whole, right under it.
  await page.click('#shep-dx-details-body details.shep-dx-written > summary');
  await page.waitForFunction(() => document.querySelector('#shep-dx-explanation').getClientRects().length > 0
                             && document.querySelector('#shep-dx-explanation').innerText.trim().length > 0,
                             null, { timeout: 20000 });
  text = await body();
  Object.assign(seen.explanation, { device: count(text, 'Not a certified medical device'),
                                    note: count(text, 'computational prediction'),
                                    opened: count(text, score) });
  // The identity drawer at Model in use, then This result.
  await page.click('#shep-dx-details-btn');
  await page.waitForFunction(() => document.querySelector('#shep-dx-id-model [data-sec="identity"]'),
                             null, { timeout: 20000 });
  text = await body();
  seen.model = { device: count(text, 'Not a certified medical device'),
                 caps: count(text, 'SYNTHETIC WORKSPACE'),
                 details: await page.evaluate(() => document.querySelectorAll('#shep-dx-id-model details').length),
                 order: await page.evaluate(() => [...document.querySelectorAll('#shep-dx-id-model [data-sec]')].map((d) => d.dataset.sec)),
                 chip: count(await page.innerText('#shep-dx-card'), 'synthetic data') };
  await page.click('#shep-dx-identity-seg label:has-text("This result")');
  await page.waitForFunction(() => !document.querySelector('#shep-dx-id-result').classList.contains('shep-dx-off'),
                             null, { timeout: 20000 });
  text = await body();
  seen.result = { device: count(text, 'Not a certified medical device') };
  // The card's time across one 5 s read (its markup changes with the read's
  // time): the words a reader sees stay the same.
  const time = '#shep-dx-card-time .shep-dx-checked';
  const read = (s) => { const el = document.querySelector(s); return [el.outerHTML, el.innerText.trim()]; };
  const before = await page.evaluate(read, time);
  await page.waitForFunction(([s, h]) => { const el = document.querySelector(s); return el && el.outerHTML !== h; },
                             [time, before[0]], { timeout: 30000 });
  const after = await page.evaluate(read, time);
  seen.time = { before, after };
  console.log(JSON.stringify(seen));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_in_a_browser_each_notice_score_and_path_length_is_said_once(served, monkeypatch,
                                                                      tmp_path):
    """T06-D as drawn (Node and Playwright, skipped without), on the real
    application serving a disease child: the row's score is on screen once
    (R-1b), with the Explanation view as first shown too (its written
    explanation, which opens with the score, folded; the review of 6a2d52e);
    no "Mode A" and the shortest path's length once (R-3,
    NEW-diagnosis-2); the device line once, the results footer's, with the
    Explanation view open (NEW-diagnosis-1) and with the identity drawer open
    at either view (R-26); no capitals in a banner and no "synthetic data"
    chip beside the result's own synthetic banner (R-26); Model Facts' sections
    all open, Warnings first (R-28); a k/N cell (R-1d); no milliseconds in the
    header, and the card's words the same across a status read (R-23). On the
    code before T06-D each count was 2 or more, or the cell absent."""
    from src.webui import shell
    from src.webui.app import mount_options
    from src.webui.components import served_status
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served as served_page

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    # The card reads what the real application serves (the `served` fixture's
    # pipeline), not the stand-in status `status_read` answers with.
    monkeypatch.setattr(dp.card, "read_status_within",
                        lambda *a, **k: served_status.read_status())
    with gr.Blocks() as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
    with served_page(demo, **mount_options()) as base:
        seen = run_node(_ONCE_JS, tmp_path, base[:-len("gradio_api")], f"{SEIZURE}, {DELAY}")
    evidence = seen["evidence"]
    assert evidence["score"] == 1 and evidence["mode"] == 0, seen
    assert evidence["shortest"] <= 1 and evidence["device"] == 1 and not evidence["ms"], seen
    assert re.fullmatch(r"\d+ / 2", evidence["kn"].strip()), seen
    assert evidence["score"] == 1 and "Score" not in evidence["head"], seen
    # R-1b: with the Explanation view as first shown the row's score is on
    # screen once (the table's), the written explanation folded; opened, the
    # explanation is the API's whole text, its own score line included.
    assert seen["explanation"]["score"] == 1 and seen["explanation"]["written"] == 0, seen
    assert seen["explanation"]["opened"] == 2, seen
    assert {k: seen["explanation"][k] for k in ("device", "note")} == {"device": 1, "note": 0}, seen
    model = seen["model"]
    assert model["device"] == 1 and model["caps"] == 0 and model["details"] == 0, seen
    assert model["order"][0] == "warnings" and "uses" not in model["order"], seen
    assert model["chip"] == 0, seen
    assert seen["result"]["device"] == 1, seen
    (html1, words1), (html2, words2) = seen["time"]["before"], seen["time"]["after"]
    assert html1 != html2 and words1 == words2 == "current", seen


#: The input column's boxes at a stop: how much wider than itself each holds content (its
#: ``scrollWidth`` past its ``clientWidth``), the HPO terms box and Patient ID's box as drawn.
_FIELDS_ROOM_JS = r"""() => {
  const q = (s) => document.querySelector(s);
  const over = (s) => { const e = q(s); return e && e.getClientRects().length ? e.scrollWidth - e.clientWidth : null; };
  return { layout: document.documentElement.getAttribute('data-shep-layout'),
           over: { fields: over('#shep-dx-fields'), side: over('#shep-dx-side'), options: over('#shep-dx-options') } };
}"""


def test_at_phone_and_reflow_widths_the_fields_hold_their_content_and_run_is_tied_to_its_reason(
        tmp_path):
    """**LR2G-CUT-1, Diagnosis' part** (LR4, 2026-12-09) and **Run Diagnosis' reason** (checkpoint
    A, the owner's answer 1 (b): the reader sees which control a phrase explains). Stacked, the
    fields stood in two columns at any width: at 320 CSS px HPO terms and Patient ID were about
    115 px each and the options' rows ran 29 px past their column (the fields' box 27 px), drawn
    past its edge. They are one column now where two cannot each hold the options' line. And
    Run Diagnosis, dimmed at first use, had its reason drawn under it tied to nothing (the walk's
    ``adjacency``: "dimmed with no aria-describedby", at every window, 9106553). In a real
    browser at first use: a phone (320 x 568), the reflow's 320 x 180 (1280 x 720 at 400 %, an
    equivalent window) and the display floor: no box of the input column holds content wider
    than itself, the page never scrolls sideways, and Run Diagnosis has its words tied and seen
    with it."""
    from tests.fixtures import conditions as cf
    from tests.fixtures.browser import layout_problems, node_with_playwright, ui_findings, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    seen = []
    for name, windows in (("baseline", ((320, 568), (1280, 720))), ("reflow-320", ((1280, 720),))):
        cond = cf.BY_NAME[name]
        stops = cf.stops(cond, "clinical", windows=windows, focus=False, toggles=False)
        seen += walk_state("first_use", tmp_path / name, stops, condition=cf.walk_options(cond),
                           footer=cond.footer, extra_js=_FIELDS_ROOM_JS)
    assert cf.condition_problems(seen) == []
    wider = {s["window"]: s["extra"]["over"] for s in seen if s["extra"]["layout"] != "side"
             and any((v or 0) > 1 for v in s["extra"]["over"].values())}
    assert wider == {}, wider
    found = [f["line"] for f in ui_findings(seen, rules=("page-sideways",))]
    found += [line for line in layout_problems(seen, rules=("adjacency", "in-view", "clipped"))
              if "shep-dx-run-btn" in line or "adjacency" not in line]
    assert found == [], "\n".join(found)


#: The folded card's run line: whether the card is folded, and how much of the line's words its
#: box hides (``scrollWidth`` past ``clientWidth``), with its words as drawn.
_RUN_LINE_JS = r"""() => {
  const card = document.querySelector('#shep-dx-card'), sub = card && card.querySelector('.shep-dx-sub');
  return { folded: !!card && card.hasAttribute('__FOLDED__'),
           hidden: sub ? sub.scrollWidth - sub.clientWidth : null, words: sub ? sub.innerText : null };
}""".replace("__FOLDED__", dp.FOLDED_ATTR)


def test_the_folded_card_keeps_its_runs_words_whole(monkeypatch, tmp_path):
    """**The folded Diagnosis card's undoing of the unit** (LR4, 2026-12-09; PLAN §7's list:
    diagnosis_panel.py's folded card). Folded (OPS-FIX-N1), the card kept its run's facts on one
    line beside the model's name, the run's name cut with an ellipsis and its facts' units undone
    (``display: inline``), the whole words only in a title. Now the facts wrap as the shared units
    they are and nothing of the line is hidden. In a real browser, a model served whose run has a
    long name (the walk's long-names stand-in, about 1.4 times as long) and the footer's two
    warning lines, at 1280 x 720 and 1366 x 768, where the card folds: the run line hides none
    of its words."""
    from src.webui import app, shell
    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, walk_ui
    from tests.fixtures.conditions import stretch
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    monkeypatch.setattr(app, "probe_runtime", _two_warnings)
    monkeypatch.setattr(app, "format_runtime_line", lambda report=None: "Python 3.12 · torch 2.10.0")
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (
        {**_status_serving(_served_identity()), "checkpoint_meta": {"epoch": 0, "completed_epochs": 1}},
        None))
    trained = _digest("dataset")
    run = stretch("20261002-000000_disease-task-baseline_bbbbbb")
    monkeypatch.setattr(dp.card, "served_facts", lambda s, **k: {
        "key": dp.card.served_key(s), "operator": True, "serving": "demo",
        "workspaces": [{"name": "demo", "dataset_fingerprint": trained}],
        "item": {"architecture": "gatv2", "run": run, "completed_epochs": 1, "sha256": CHECKPOINT_SHA},
        "item_problem": None, "recorded": {"state": "none"},
        "trained": {"state": "read", "fingerprint": trained, "problem": None},
        "cohorts": _cohorts(_version("cohort-a"))})
    with gr.Blocks(analytics_enabled=False, fill_width=True) as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
        shell.plain_html(app._runtime_footer(), elem_id="runtime_footer")
    stops = [{"size": [w, h], "page": "clinical", "focus": False} for w, h in ((1280, 720), (1366, 768))]
    with served(demo, **mount_options()) as base:
        seen = walk_ui(base[:-len("gradio_api")], tmp_path, stops, extra_js=_RUN_LINE_JS)
    facts = [s["extra"] for s in seen]
    assert any(f["folded"] for f in facts), facts            # the condition: the card folds
    assert all(f["hidden"] is not None and f["hidden"] <= 1 for f in facts), facts


# ----------------------------------------- BACKLOG 118: the evidence described, never graded
def _described_result(explanations=True):
    """A disease result as the API sends it, its rows' evidence built by the
    pipeline's own code (`tests/unit/test_reasoning.stub_ranked_pipeline`, the
    ranking fixed) over a small graph, so every word the page and the exports
    draw comes from a real evidence package of the current rule: P1 and its
    narrower term P2 used; D1 annotated with P2 (direct 1/2, and the hierarchy
    step P1 ← P2 listed apart), D2 linked to P2 through gene G1 (via gene), D3
    annotated with P3, a narrower term of P1 (via hierarchy), D6 three steps
    away (extended), D4 unconnected (nothing in the checked scope)."""
    from src.api.routes.diagnose import _candidate_body
    from src.core.types import PatientPhenotypes
    from tests.unit import test_reasoning as t

    edges = [("P2", t.IS_A, "P1"), ("P2", t.POD, "D1"), ("G1", t.GHP, "P2"),
             ("G1", t.GAWD, "D2"), ("P3", t.IS_A, "P1"), ("P3", t.POD, "D3"),
             ("P4", t.IS_A, "P2"), ("G2", t.GHP, "P4"), ("G2", t.GAWD, "D6"),
             ("P5", t.POD, "D4")]
    targets = [t._token_id(d) for d in ("D1", "D2", "D3", "D6", "D4")]
    used = [t._token_id(p).local_id for p in ("P1", "P2")]
    run = t.stub_ranked_pipeline(t._token_graph(edges), targets).run(
        PatientPhenotypes(patient_id="pt_118", phenotypes=used), top_k=5,
        include_explanations=explanations)
    result = _sample_result()
    result.update(phenotype_input={"received": 2, "unknown": [], "repeats_removed": 0,
                                   "used": used}, _query_phenotypes=used,
                  _explanations=explanations,
                  candidates=[_candidate_body(c, explanations, True) for c in run.candidates])
    return result


def test_the_table_says_each_rows_evidence_in_words_with_its_counts_beside_it():
    """D2a: the Evidence column read a shortest-distance grouping ("Strong
    path support" for a gene two steps away as for a direct annotation). Each
    row now says what was found, its counts left to the Phenotypes column
    beside it, with a mark that grades nothing: ○ for a relation found or not,
    ▲ only where an absence is not proven. Its ⓘ says what the words mean."""
    from src.webui.components.renderers import status_mark

    result = _described_result()
    body = dp.results_body_html(result, 1)
    cells = re.findall(r'<td class="shep-dx-evcell">(.*?)</td>', body)
    assert cells == [status_mark("neutral", words) for words in (
        "Direct annotation", "Via gene", "Via hierarchy", "Extended relation",
        "Nothing found within the checked scope")]
    assert re.findall(r'<td class="shep-num" title="[^"]+">([^<]+)</td>', body)[:2] == [
        "1\u2009/\u20092", "0\u2009/\u20092"]
    assert 'data-help="dx-evidence"' in body and "dx-evidence" in dp.TOPIC_HELP
    assert dp._ev.LEGACY_NOTE not in body
    old = dp.results_body_html(_sample_result(), 1)
    assert status_mark("ok", "Strong path support") in old
    assert dp._e(dp._ev.LEGACY_NOTE) in old


def test_the_evidence_view_answers_with_the_words_then_the_facts_checked():
    """D2a: the answer is the row's words with its counts (Direct annotation
    1/2: the indirect step listed apart, never added), then the facts: what
    was checked completely, how far the longer search went, how many paths
    were found; the summary folded."""
    result = _described_result()
    first = dp.evidence_html(result["candidates"][0])
    assert _visible(first).startswith("○ Direct annotation 1/2 Direct annotation 1 of 2 "
                                      "phenotypes used Indirect 1 via the hierarchy, never "
                                      "counted as matches Paths ")
    assert re.findall(r'<dt class="shep-k">([^<]+)</dt>', first) == [
        "Direct annotation", "Indirect", "Paths", "Checked", "Longer paths"]
    assert "direct annotations and two-step relations, completely" in first
    assert "up to 4 steps, no limit reached" in first
    assert '<summary>Written summary ›</summary>' in first
    gene = _visible(dp.evidence_html(result["candidates"][1]))
    assert gene.startswith("○ Via gene, direct 0/2 Direct annotation 0 of 2 phenotypes used "
                           "Indirect 1 via a gene")
    assert "Supporting genes G1" in gene
    nothing = _visible(dp.evidence_html(result["candidates"][4]))
    assert nothing.startswith("○ Nothing found within the checked scope Direct annotation 0 "
                              "of 2 phenotypes used Checked direct annotations and two-step "
                              "relations, completely Longer paths up to 4 steps, no limit "
                              "reached")


def test_a_search_cut_short_is_marked_where_it_is_said():
    """The note "search limited" is never hidden behind a path found: the
    Longer paths row carries the ▲ mark and the limit it reached."""
    from src.webui.components.renderers import status_mark

    result = _described_result()
    pkg = result["candidates"][0]["evidence_package"]
    pkg["coverage"]["limits"] = ["paths_per_input"]
    pkg["notes"] = ["search_limited"]
    html = dp.evidence_html(result["candidates"][0])
    assert status_mark("warn", "Search limited") + dp._e(
        ", up to 4 steps: the limit of 100 paths per phenotype was reached") in html


def test_paths_say_each_steps_relation_the_way_its_edge_points():
    """D1 and D2a: a path read node to node said "→" between every step,
    a gene's phenotype edge walked back included. Each listed path leads with
    its kind, and each step says its relation, "←" where the step walks its
    edge back."""
    result = _described_result()
    gene = dp.paths_html(result["candidates"][1], result)
    assert _visible(gene) == (
        "Via a gene HP:0000002 ← has phenotype GENE0000001 associated with → MONDO:0000002 "
        "Extended relation HP:0000001 ← is a HP:0000002 ← has phenotype GENE0000001 "
        "associated with → MONDO:0000002 Found: at least 2 paths; 2 listed here.")
    assert 'aria-label="has phenotype, read back"' in gene
    first = _visible(dp.paths_html(result["candidates"][0], result))
    assert first.startswith("Direct annotation HP:0000002 phenotype of → MONDO:0000001 "
                            "Via the hierarchy HP:0000001 ← is a HP:0000002 phenotype of → "
                            "MONDO:0000001")


def test_seven_exact_annotations_show_three_and_the_rest_one_click_away():
    """C4: seven direct annotations: the view shows three and "More paths (4)",
    every one of the seven listed, the package's five-path list kept."""
    from src.api.routes.diagnose import _candidate_body
    from src.core.types import PatientPhenotypes
    from tests.unit import test_reasoning as t

    used, edges, *_ = t.EVIDENCE_GRAPHS["C4"]
    run = t.stub_ranked_pipeline(t._token_graph(edges), [t._token_id("D1")]).run(
        PatientPhenotypes(patient_id="c4", phenotypes=[t._token_id(p).local_id for p in used]),
        top_k=1)
    candidate = _candidate_body(run.candidates[0], True, True)
    html = dp.paths_html(candidate, {})
    assert html.split("<details")[0].count('<li class="shep-dx-path">') == 3
    assert "More paths (4) ›</summary>" in html and html.count('<li class="shep-dx-path">') == 7
    assert len(candidate["evidence_package"]["direct_paths"]) == 5
    assert dp.segment_choices(candidate)[-1] == ("Paths 7", "paths")
    assert candidate["evidence_label"] == "Direct annotation 7/7"


def test_explanations_off_reads_not_requested_never_no_evidence():
    """C6: with explanations off, the table drew "—" and Paths "No path is
    listed for this candidate", which read as no evidence. Each says the
    evidence was not asked for; the matches are still carried. Fix round 1
    (F3): Paths said "no path was asked for" beside a response carrying
    paths (`reasoning_paths`); it lists them, saying what they leave out, and
    a row with none says what was checked is not described."""
    from src.webui.components.renderers import status_mark

    result = _described_result(explanations=False)
    assert [c["matching_phenotypes"] for c in result["candidates"]][:2] == [["HP:0000002"], []]
    body = dp.results_body_html(result, 1)
    assert re.findall(r'<td class="shep-dx-evcell">(.*?)</td>', body) == [
        status_mark("neutral", "Not requested")] * 5
    first = result["candidates"][0]
    evidence = _visible(dp.evidence_html(first, explanations=False))
    assert evidence == ("○ Not requested Explanations were off for this run (Options), so no "
                        "evidence package was asked for.")
    paths = _visible(dp.paths_html(first, result))
    assert first["reasoning_paths"] == [["hpo:HP:0000002", "mondo:MONDO:0000001"],
                                        ["hpo:HP:0000001", "hpo:HP:0000002", "mondo:MONDO:0000001"]]
    assert paths == ("HP:0000002 → MONDO:0000001 HP:0000001 → HP:0000002 → MONDO:0000001 "
                     "Listed without relations, kinds or a total: explanations were off for "
                     "this run (Options).")
    assert dp.segment_choices(first)[-1] == ("Paths 2", "paths")
    for text in (body, evidence, paths):
        assert "No path is listed" not in text and "—" not in _visible(text)
        assert "no path was asked for" not in text
    nothing = result["candidates"][4]
    assert nothing["reasoning_paths"] is None
    assert _visible(dp.paths_html(nothing, result)) == (
        "No path is listed for this candidate. Explanations were off for this run (Options), "
        "so what was checked is not described.")


def test_a_path_drawn_without_relations_is_drawn_once():
    """N2 (fix round 2): G1 is associated with D1 and causes it, two paths
    told apart only by their relations. With explanations off, Paths draws
    the response's node lists, which carried the same list twice: two
    identical rows under "Listed without relations", and "Paths 2". Each
    node sequence is drawn once, for a new response as for a record written
    before (read as it is, never rewritten)."""
    from src.api.routes.diagnose import _candidate_body
    from src.core.types import PatientPhenotypes
    from tests.unit import test_reasoning as t

    edges = [("G1", t.GHP, "P1"), ("G1", t.GAWD, "D1"), ("G1", t.GCD, "D1")]
    run = t.stub_ranked_pipeline(t._token_graph(edges), [t._token_id("D1")]).run(
        PatientPhenotypes(patient_id="pt_n2", phenotypes=["HP:0000001"]), top_k=1,
        include_explanations=False)
    result = _sample_result()
    result.update(_explanations=False, candidates=[_candidate_body(run.candidates[0], False, True)])
    new = result["candidates"][0]
    path = ["hpo:HP:0000001", "disgenet:GENE0000001", "mondo:MONDO:0000001"]
    old = {**new, "reasoning_paths": [list(path), list(path)]}
    assert new["reasoning_paths"] == [path]
    for candidate in (new, old):
        assert _visible(dp.paths_html(candidate, result)) == (
            "HP:0000001 → GENE0000001 → MONDO:0000001 Listed without relations, kinds or a "
            "total: explanations were off for this run (Options).")
        assert dp.segment_choices(candidate)[-1] == ("Paths 1", "paths")
    assert old["reasoning_paths"] == [path, path]


def test_the_report_carries_the_words_the_facts_and_each_steps_relation():
    """D2a in the report: the table's Evidence cell is the row's mark and
    words; each candidate's evidence its words, summary, facts and listed
    paths with each step's relation; a record of the earlier rule is read by
    it, with the note that it was a shortest-distance grouping."""
    result = _described_result()
    md = dp._build_results_report_md(result)
    table = md.split("## Ranked candidates")[1]
    assert "| 1 | **D1** | -0.100 | 1 / 2 | ○ Direct annotation |" in table
    assert "| 4 | **D6** | -0.400 | 0 / 2 | ○ Extended relation |" in table
    assert dp._ev.LEGACY_NOTE not in md
    detail = dp._format_evidence_detail(result["candidates"][1], {})
    assert detail.startswith("### ○ Via gene, direct 0/2\n\n> None of the 2 phenotypes used is "
                             "annotated directly to this disease; they are related to it via "
                             "a gene.")
    assert "- **Direct annotation**: 0 of 2 phenotypes used" in detail
    assert ("1. Via a gene: HP:0000002 ←has phenotype— GENE0000001 —associated with→ "
            "MONDO:0000002") in detail
    old = dp._build_results_report_md(_sample_result())
    assert old.count(dp._ev.LEGACY_NOTE) == 3  # under the table, and each row's evidence
    off = dp._format_evidence_detail(_described_result(explanations=False)["candidates"][0])
    assert off.startswith("### ○ Not requested\n\n")


def test_the_described_evidence_is_escaped_wherever_it_is_drawn():
    """Every word of a package of the current rule comes from the server and
    is drawn escaped: its label, summary, a relation and a node id."""
    evil = "<img src=x onerror=alert(1)>"
    result = _described_result()
    first = result["candidates"][0]
    pkg = first["evidence_package"]
    first["evidence_label"] = pkg["evidence_label"] = evil
    pkg["summary"] = evil
    pkg["paths"][0]["relations"] = [evil]
    pkg["paths"][0]["nodes"][0] = evil
    pages = (dp.evidence_html(first, explanations=True), dp.paths_html(first, result),
             dp.results_body_html(result, 1))
    for html in pages:
        assert "<img" not in html
    # The report escapes Markdown's way: a backslash before each angle bracket.
    md = dp._format_evidence_detail(first, {})
    assert "\\<img" in md and not re.search(r"(?<!\\)<img", md)


# Fix round 1 (2026-12-18), probe-1's F1, F2 and F4: more relations than a list
# holds, and the Evidence ⓘ.
def _served_result(edges, used=("P1",)):
    """D1 over `edges` as the API sends it (explanations on), its evidence
    built by the pipeline's own code (`test_reasoning._served`)."""
    from src.api.routes.diagnose import _candidate_body
    from tests.unit import test_reasoning as t

    terms = [t._token_id(p).local_id for p in used]
    result = _sample_result()
    result.update(phenotype_input={"received": len(terms), "unknown": [], "repeats_removed": 0,
                                   "used": terms}, _query_phenotypes=terms, _explanations=True,
                  candidates=[_candidate_body(t._served(edges, used), True, True)])
    return result


def test_each_kind_is_counted_over_every_path_found_in_the_view_and_the_report():
    """F1: sixteen gene relations found, the two-step check whole, ten
    listed. Evidence and the report said "Indirect: 10 via a gene" beside
    "at least 16 found, 6 more not shown", the written explanation "…and 7
    more". Each kind is counted over every path found; what is not listed is
    said as not shown."""
    from tests.unit import test_reasoning as t

    result = _served_result(t._MANY_GENES)
    candidate = result["candidates"][0]
    view = _visible(dp.evidence_html(candidate))
    assert "Indirect 16 via a gene, never counted as matches" in view
    assert "Paths at least 16 found, 6 more not shown" in view
    detail = dp._format_evidence_detail(candidate, {})
    assert "- **Indirect**: 16 via a gene, never counted as matches" in detail
    assert "- **Paths**: at least 16 found, 6 more not shown" in detail
    assert "- …and 13 more" in dp._build_results_report_md(result)


def test_a_kind_the_row_names_is_listed_and_shown_under_paths():
    """F2: the row read "Via gene and hierarchy" while every path listed was a
    gene's (eleven gene relations came first in the stable order). The
    hierarchy step is listed with its relation, direction and intermediate,
    among the paths shown before "More paths", and counted in Evidence."""
    from tests.unit import test_reasoning as t

    result = _served_result(t._GENES_THEN_HIERARCHY)
    candidate = result["candidates"][0]
    shown = _visible(dp.paths_html(candidate, result))
    assert shown.count("Via a gene") == 2
    assert ("Via the hierarchy HP:0000001 ← is a HP:0000009 phenotype of → MONDO:0000001"
            in shown)
    assert "Indirect 11 via a gene, 1 via the hierarchy, never counted as matches" in _visible(
        dp.evidence_html(candidate))
    assert ("Via the hierarchy: HP:0000001 ←is a— HP:0000009 —phenotype of→ MONDO:0000001"
            in dp._format_evidence_detail(candidate, {}))


def test_the_evidence_help_names_every_state_the_column_shows():
    """F4: the Evidence ⓘ named four states; the column shows seven. It names
    each, within the help text's budget."""
    from src.webui.components import help as h

    _title, text = dp.TOPIC_HELP["dx-evidence"]
    for status in dp._ev.EVIDENCE_STATUSES:
        for support in (["gene"], ["hierarchy"]):
            words = dp._ev.short_label({"status": status, "support": support}).split(",")[0]
            assert words.lower() in text.lower(), words
    assert h.budget_problems(text, h.TEXT_BUDGET) == ()


def _long_named_result(tmp_path):
    """Diagnosis' largest Top-K (20) over the acceptance walk's graph
    (`registered_cohort.write_long_named_workspace`) for its terms (HP:0001250
    and HP:0001263), as the API sends it: four of the demo's diseases, then
    sixteen long-named ones (the walk's model ranks 16 long names in 20), the
    rows' evidence built by the pipeline's own code
    (`tests/unit/test_reasoning.stub_ranked_pipeline`, the ranking fixed)."""
    from src.api.routes.diagnose import _candidate_body
    from src.core.types import NodeType, PatientPhenotypes
    from src.kg.graph import KnowledgeGraph
    from tests.fixtures.registered_cohort import write_long_named_workspace
    from tests.unit import test_reasoning as t

    kg = KnowledgeGraph.read_json(write_long_named_workspace(tmp_path / "long") / "kg.json").kg
    diseases = sorted(kg.iter_nodes(NodeType.DISEASE), key=lambda n: str(n.id))
    long = [n.id for n in diseases if ", type " in n.name]
    short = [n.id for n in diseases if ", type " not in n.name]
    used = ["HP:0001250", "HP:0001263"]
    run = t.stub_ranked_pipeline(kg, short[:4] + long[:16]).run(
        PatientPhenotypes(patient_id="pt_walk", phenotypes=used), top_k=20,
        include_explanations=True)
    result = _sample_result()
    result.update(phenotype_input={"received": 2, "unknown": [], "repeats_removed": 0,
                                   "used": used}, _query_phenotypes=used, warnings=[],
                  candidates=[_candidate_body(c, True, True) for c in run.candidates])
    return result


def _every_evidence_state(monkeypatch, result):
    """`result`'s rows (rank, disease and score kept) each given the evidence of
    one state the Evidence column draws, in turn: the five the pipeline
    describes (`_described_result`), a direct annotation recorded at 0 and at
    Excluded (`_recorded_result`), R08's four with explanations on (its unread
    row "not checked" in Phenotypes) and its row with explanations off
    (`_r08_result`), and a match recorded at 0 with explanations off."""
    on, off = _r08_result(monkeypatch)
    states = [*_described_result()["candidates"],
              *_recorded_result(_RECORDED, targets=("D1", "D2"))["candidates"],
              *on["candidates"], *off["candidates"],
              *_recorded_result(_RECORDED, targets=("D1",), explanations=False)["candidates"]]
    keep = ("rank", "disease_id", "disease_name", "score")
    rows = [{**states[i % len(states)], **{k: c[k] for k in keep}}
            for i, c in enumerate(result["candidates"])]
    return {**result, "candidates": rows}


#: Diagnosis' results table as drawn, by the acceptance walk's measure
#: (`test_webui_shell._ACCEPTANCE_FACTS_JS`: the table's ``scrollWidth``
#: against its box's ``clientWidth``), and what its narrowest form needs: the
#: table at its min-content (a copy at ``width: min-content`` off screen), the
#: page's sideways scroll, whether each header holds its ⓘ on its word's line,
#: how many Evidence cells run past their own edge, and the words they draw
#: (their text: a separator a line break hides, ``.shep-sep[data-shep-end]``,
#: is no word missing).
_TABLE_FIT_JS = r"""() => {
  const table = document.querySelector('#shep-dx-results-body table');
  const layout = document.documentElement.getAttribute('data-shep-layout');
  if (!table) { return { layout, rows: 0 }; }
  const box = table.parentElement;
  const copy = table.cloneNode(true);
  copy.setAttribute('style', 'position:absolute !important;visibility:hidden !important;'
                    + 'width:min-content !important;');
  box.appendChild(copy);
  const least = copy.getBoundingClientRect().width;
  copy.remove();
  const oneLine = (th) => {
    const i = th.querySelector('button.shep-i');
    if (!i) { return true; }
    const range = document.createRange();
    range.selectNodeContents(th.firstChild);
    const word = range.getBoundingClientRect(), mark = i.getBoundingClientRect();
    const middle = mark.top + mark.height / 2;
    return middle >= word.top && middle <= word.bottom;
  };
  const cells = [...table.querySelectorAll('td.shep-dx-evcell')];
  return { layout, rows: table.querySelectorAll('tbody tr[data-key]').length,
           table: [table.scrollWidth, box.clientWidth], least,
           sideways: document.scrollingElement.scrollWidth - document.scrollingElement.clientWidth,
           heads: [...table.querySelectorAll('thead th')].map((th) => [th.innerText, oneLine(th)]),
           cut: cells.filter((td) => td.scrollWidth > td.clientWidth + 1).length,
           words: [...new Set(cells.map((td) => td.textContent.replace(/\s+/g, ' ').trim()))] };
}"""


def test_twenty_long_named_results_fit_their_box_side_by_side_in_every_evidence_state(
        monkeypatch, tmp_path):
    """F8 (the R11 cross-layer step, 2026-12-20): with Diagnosis answered by
    20 long-named results, side by side the results table was 505 px in a
    496 px box at 1440 x 900, 1366 x 768 and 1280 x 720, where the results
    panel is at its minimum (`RESULTS_MIN`), and it scrolled sideways in its
    box: the acceptance walk's "table wider than its box", for an operator and
    for a read-only viewer. 47e9a641 (BACKLOG 118, D2a) gave the Evidence
    column its ⓘ on the header's one line, "Evidence ⓘ", 9.5 px past the
    column's 6.5em floor its narrowest form had kept (495.3 px at 768e217f).
    Served as the dashboard serves the tab, in a real browser (Node and
    Playwright, skipped without), at the owner's window, those three sizes
    and back: the table is no wider than its box, its narrowest form fits
    the box too, the page never scrolls sideways, each header keeps its ⓘ on
    its word's line and no Evidence cell runs past its edge; the same with
    the rows in every state the Evidence column draws; back at 1850 x 960 as
    the first time. The table measured 505 px in its 496 px box at 47e9a641,
    945d0d0a and 10584f33, 496 px at 8cd704b1 and 768e217f."""
    from src.utils.version_checker import NOTICE
    from src.webui import app, shell
    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, walk_ui
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    monkeypatch.setattr(app, "probe_runtime", lambda: {"status": NOTICE, "issues": []})
    monkeypatch.setattr(app, "format_runtime_line", lambda report=None: "Python 3.12 · torch 2.10.0")
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (
        {**_status_serving(_served_identity()),
         "checkpoint_meta": {"epoch": 0, "completed_epochs": 1}}, None))
    walk = _long_named_result(tmp_path)
    answers = {"walk": walk, "states": _every_evidence_state(monkeypatch, walk)}
    shown = {"answer": "walk"}
    monkeypatch.setattr(dp, "_call_diagnose", lambda *a, **k: {
        key: value for key, value in answers[shown["answer"]].items() if not key.startswith("_")})
    with gr.Blocks(analytics_enabled=False, fill_width=True) as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
        shell.plain_html(app._runtime_footer(), elem_id="runtime_footer")
    asked = {"hpo": "HP:0001250\nHP:0001263", "top_k": 20, "rows": 20}
    sizes = {"walk": ([1850, 960], [1440, 900], [1366, 768], [1280, 720], [1850, 960]),
             "states": ([1280, 720], [1850, 960])}
    walks = {}
    with served(demo, **mount_options()) as base:
        for answer, at in sizes.items():
            shown["answer"] = answer
            stops = [{"size": list(size), "page": "clinical", "check": False, "focus": False}
                     for size in at]
            stops[0]["diagnose"] = asked
            (tmp_path / answer).mkdir()
            walks[answer] = walk_ui(base[:-len("gradio_api")], tmp_path / answer, stops,
                                    extra_js=_TABLE_FIT_JS)
    for answer, seen in walks.items():
        for stop in seen:
            where, got = (answer, stop["size"]), stop["extra"]
            assert got["layout"] == "side" and got["rows"] == 20, (where, got)
            width, box = got["table"]
            assert width <= box + 1 and got["least"] <= box + 0.5, (where, got)
            assert got["sideways"] <= 0, (where, got)
            assert [one for _words, one in got["heads"]] == [True] * 5, (where, got["heads"])
            assert got["cut"] == 0, (where, got)
    narrow = {stop["extra"]["table"][1] for stop in walks["walk"][1:4]}
    # The three narrow sizes draw the results panel at its minimum: one box width, under the wide one's.
    assert len(narrow) == 1 and narrow.pop() < walks["walk"][0]["extra"]["table"][1], walks["walk"]
    assert walks["walk"][0]["extra"] == walks["walk"][-1]["extra"]
    assert {"○ Direct annotation", "○ Via gene", "○ Extended relation"} <= set(
        walks["walk"][0]["extra"]["words"])
    assert {"○ Via hierarchy", "○ Nothing found within the checked scope",
            "▲ Direct annotation · 1 not observed", "▲ Direct annotation · 1 Excluded or 0.5%",
            "▲ Could not be fully checked", "▲ Search limited, nothing found yet",
            "○ Not requested", "▲ Not requested · 1 not observed"} <= set(
        walks["states"][0]["extra"]["words"])


#: **Shift+Tab up Diagnosis' results** (`test_a_row_shift_tab_brings_into_view_clears_the_sticky_header`):
#: the tab answered with ``argv[3]``'s terms and Top-K, then at each size of ``argv[4]`` the last row
#: focused and the real Shift+Tab pressed until the focus leaves the rows. At each row it reaches:
#: what `document.elementsFromPoint` finds at the row's top (2 px in, 10 px from each side, and 1 px
#: in at its middle) and at its centre, the row's top against its header's foot, and whether the
#: press scrolled the row's region. With ``argv[5]``, a screenshot of each size where a press
#: scrolled the region (deviceScaleFactor 1).
_BACK_TAB_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const [url, asked, sizes, shots] = [process.argv[2], JSON.parse(process.argv[3]), JSON.parse(process.argv[4]),
                                      process.argv[5] || null];
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: sizes[0][0], height: sizes[0][1] },
                                                 deviceScaleFactor: 1 })).newPage();
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await page.waitForSelector('#dx_hpo_terms textarea', { state: 'visible', timeout: 60000 });
  await page.fill('#dx_hpo_terms textarea', asked.hpo);
  await page.fill('#dx_top_k input', String(asked.top_k));
  await page.waitForSelector('#shep-dx-run-btn:not([disabled])', { timeout: 60000 });
  await page.click('#shep-dx-run-btn', { force: true });
  await page.waitForFunction((n) => document.querySelectorAll('#shep-dx-results-body tbody tr[data-key]').length >= n,
                             asked.rows, { timeout: 120000 });
  // Until the rows and the header, as drawn, hold still for three frames.
  const still = () => page.evaluate(async () => {
    let last = null, same = 0;
    for (let i = 0; i < 120 && same < 3; i++) {
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const t = document.querySelector('#shep-dx-results-body table');
      const rows = t ? [...t.querySelectorAll('thead th, tbody tr[data-key]')] : [];
      const now = JSON.stringify(rows.map((r) => { const b = r.getBoundingClientRect();
        return [Math.round(b.top), Math.round(b.width)]; }));
      same = now === last ? same + 1 : 0;
      last = now;
    }
  });
  const read = () => page.evaluate(() => {
    const row = document.activeElement, t = document.querySelector('#shep-dx-results-body table');
    if (!row || !t || !row.matches('tbody tr[data-key]') || !t.contains(row)) { return null; }
    let region = row.parentElement;
    while (region && !(/(auto|scroll)/.test(getComputedStyle(region).overflowY)
                       && region.scrollHeight > region.clientHeight + 1)) { region = region.parentElement; }
    const r = row.getBoundingClientRect(), head = t.querySelector('thead th').getBoundingClientRect();
    const at = { 'top left': [r.left + 10, r.top + 2], 'top middle': [r.left + r.width / 2, r.top + 1],
                 'top right': [r.right - 10, r.top + 2], centre: [r.left + r.width / 2, r.top + r.height / 2] };
    const over = [];
    for (const [where, [x, y]] of Object.entries(at)) {
      const hit = document.elementsFromPoint(x, y)[0];
      if (!hit || !row.contains(hit)) {
        over.push(`${where}: ${hit ? hit.tagName.toLowerCase() + ' ' + (hit.textContent || '').trim().slice(0, 16) : 'nothing'}`);
      }
    }
    return { key: row.getAttribute('data-key'), top: Math.round(r.top * 10) / 10,
             head: Math.round(head.bottom * 10) / 10, scrolled: region ? region.scrollTop : 0, over };
  });
  const out = [];
  for (const [w, h] of sizes) {
    await page.setViewportSize({ width: w, height: h });
    await still();
    await page.mouse.move(1, 1);
    await page.evaluate(() => { const rows = document.querySelectorAll('#shep-dx-results-body tbody tr[data-key]');
      rows[rows.length - 1].focus(); });
    await still();
    const first = await read(), stops = [];
    let was = first ? first.scrolled : 0, shot = false;
    for (let i = 0; i < 40; i++) {
      await page.keyboard.press('Shift+Tab');
      await still();
      const seen = await read();
      if (!seen) { break; }
      stops.push({ ...seen, moved: seen.scrolled !== was });
      if (shots && !shot && seen.scrolled !== was) {
        shot = true;
        await page.screenshot({ path: `${shots}/shift_tab_${w}x${h}_row${seen.key}.png` });
      }
      was = seen.scrolled;
    }
    out.push({ size: `${w}x${h}`, first: first && first.key, stops });
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_row_shift_tab_brings_into_view_clears_the_sticky_header(monkeypatch, tmp_path):
    """Finding A of the R12 probe of BACKLOG 118 (2026-12-20): with Diagnosis
    answered by 20 long-named results, a row the real Shift+Tab brought into
    view from above lay 14 px under the table's sticky header, at 1850 x 960,
    1440 x 900, 1366 x 768 and 1280 x 720 (`document.elementsFromPoint` at
    its top found the header's cells and its ⓘ). The header sticks at its
    region's padding edge, 14 px under the region's top (`.shep-dx-scroll`),
    while the row's scroll margin, the header's room (`--shep-tbl-head-h`,
    the shell's `tables`), was the header's height alone, measured from the
    region's top. The shared focus walk Tabs forwards, so rows came into view
    at the region's foot and nothing found it. Served as the dashboard serves
    the tab, in a real browser (Node and Playwright, skipped without): at
    each size and back at the first, from the last row up to the first, every
    row the focus reaches is the element at its top and its centre and starts
    at or under the header's foot, and at each size a press scrolled the
    region (a row was brought into view from above)."""
    from src.utils.version_checker import NOTICE
    from src.webui import app, shell
    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    monkeypatch.setattr(app, "probe_runtime", lambda: {"status": NOTICE, "issues": []})
    monkeypatch.setattr(app, "format_runtime_line", lambda report=None: "Python 3.12 · torch 2.10.0")
    monkeypatch.setattr(dp.card, "read_status_within", lambda *a, **k: (
        {**_status_serving(_served_identity()),
         "checkpoint_meta": {"epoch": 0, "completed_epochs": 1}}, None))
    walk = _long_named_result(tmp_path)
    monkeypatch.setattr(dp, "_call_diagnose", lambda *a, **k: {
        key: value for key, value in walk.items() if not key.startswith("_")})
    with gr.Blocks(analytics_enabled=False, fill_width=True) as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.SETTINGS)},
                                 shell.CLINICAL: dp.create_diagnosis_tab})
        shell.plain_html(app._runtime_footer(), elem_id="runtime_footer")
    asked = {"hpo": "HP:0001250\nHP:0001263", "top_k": 20, "rows": 20}
    sizes = [[1850, 960], [1440, 900], [1366, 768], [1280, 720], [1850, 960]]
    shots = tmp_path / "shots"
    shots.mkdir()
    with served(demo, **mount_options()) as base:
        seen = run_node(_BACK_TAB_JS, tmp_path, base[:-len("gradio_api")], json.dumps(asked),
                        json.dumps(sizes), str(shots), timeout=600)
    assert [s["size"] for s in seen] == [f"{w}x{h}" for w, h in sizes]
    lines = []
    for size in seen:
        stops = size["stops"]
        if len(stops) != 19 or not any(s["moved"] for s in stops):
            lines.append(f"{size['size']}: {len(stops)} rows reached from row {size['first']}, "
                         f"{sum(s['moved'] for s in stops)} brought into view")
        lines += [f"{size['size']} row {s['key']}: {', '.join(s['over'])}; its top {s['top']}, "
                  f"the header's foot {s['head']}" for s in stops if s["over"] or s["top"] < s["head"] - 0.5]
    assert not lines, "\n".join(lines)


# What an old graph recorded for a direct annotation (BACKLOG 118, K00 items 2
# and 12; Codex's R9 review, 2026-12-20): a weight of 0.0 (0/n, 0%) or the
# 0.005 Excluded shares with 0.5% and 1/200 read "○ Direct annotation" in every
# view, as for a phenotype seen in every patient.
def _recorded_result(edges, used=("P1",), targets=("D1",), explanations=True):
    """`targets` over `edges` as the API sends them, the evidence built by the
    pipeline's own code (`test_reasoning.stub_ranked_pipeline`)."""
    from src.api.routes.diagnose import _candidate_body
    from tests.unit import test_reasoning as t

    terms = [t._token_id(p).local_id for p in used]
    rows = t._recorded(edges, used=used, targets=targets, explanations=explanations)
    result = _sample_result()
    result.update(phenotype_input={"received": len(terms), "unknown": [], "repeats_removed": 0,
                                   "used": terms}, _query_phenotypes=terms,
                  _explanations=explanations,
                  candidates=[_candidate_body(c, explanations, True) for c in rows])
    return result


#: D1 recorded at 0/7, D2 at Excluded (0.005), D3 at 0.9: one phenotype used.
_RECORDED = [("P1", "phenotype_of_disease", "D1", 0.0),
             ("P1", "phenotype_of_disease", "D2", 0.005),
             ("P1", "phenotype_of_disease", "D3", 0.9)]
_ZERO_SAID = ("frequency 0 recorded (0 of n, or 0%), and this graph keeps no count, so a small "
              "series is not told apart")
_EXCLUDED_SAID = ("0.005 recorded, shared by Excluded, 0.5% and 1/200, and this graph cannot tell "
                  "which")


def test_the_table_marks_a_direct_annotation_recorded_at_zero_or_as_excluded():
    """The Evidence column read "○ Direct annotation" for each of the three.
    A zero or the value Excluded shares is named beside it, marked ▲ to
    watch; a positive one reads as before. Phenotypes k/N keeps its meaning."""
    result = _recorded_result(_RECORDED, targets=("D1", "D2", "D3"))
    body = dp.results_body_html(result, 1)
    cells = [_visible(c) for c in re.findall(r'<td class="shep-dx-evcell">(.*?)</td>', body)]
    assert cells == ["▲ Direct annotation · 1 not observed",
                     "▲ Direct annotation · 1 Excluded or 0.5%", "○ Direct annotation"]
    assert re.findall(r'<td class="shep-num" title="[^"]+">([^<]+)</td>', body) == [
        "1\u2009/\u20091"] * 3


def test_the_evidence_view_says_what_was_recorded_and_its_limit():
    result = _recorded_result(_RECORDED, targets=("D1", "D2", "D3"))
    zero, excluded, positive = (dp.evidence_html(c) for c in result["candidates"])
    assert _visible(zero).startswith(
        "▲ Direct annotation 1/1 · 1 not observed Direct annotation 1 of 1 phenotypes used "
        f"Not observed 1 of 1: {_ZERO_SAID} Paths ")
    assert _visible(excluded).startswith(
        "▲ Direct annotation 1/1 · 1 Excluded or 0.5% Direct annotation 1 of 1 phenotypes used "
        f"Excluded or 0.5% 1 of 1: {_EXCLUDED_SAID} Paths ")
    assert _visible(positive).startswith(
        "○ Direct annotation 1/1 Direct annotation 1 of 1 phenotypes used Paths ")
    assert "recorded" not in _visible(positive)
    # The page's own sentences hold no semicolon (the copy review's rule).
    assert ";" not in _visible(zero) + _visible(excluded)
    assert ";" not in _visible(dp.phenotypes_html(result["candidates"][0], result)).replace(
        dp.MATCHING_NOTE, "")


def test_matching_phenotypes_and_paths_name_the_recorded_value_of_each_match():
    """The match is listed and its path drawn (no edge is hidden by its
    weight), each with what was recorded; the view says the limit once."""
    result = _recorded_result([("P1", "phenotype_of_disease", "D1", 0.9),
                               ("P2", "phenotype_of_disease", "D1", 0.0)], used=("P1", "P2"))
    candidate = result["candidates"][0]
    phenotypes = _visible(dp.phenotypes_html(candidate, result))
    assert phenotypes.startswith("Annotated to this disease (2) HP:0000001 HP:0000002 · "
                                 f"not observed Not observed: {_ZERO_SAID}.")
    paths = _visible(dp.paths_html(candidate, result))
    assert paths.startswith("Direct annotation HP:0000001 phenotype of → MONDO:0000001 "
                            "Direct annotation · not observed HP:0000002 phenotype of → "
                            "MONDO:0000001")
    assert dp.segment_choices(candidate)[2] == ("Matching phenotypes 2", "phenotypes")


def test_the_report_names_the_recorded_value_wherever_the_row_is_said():
    result = _recorded_result(_RECORDED, targets=("D1", "D2", "D3"))
    md = dp._build_results_report_md(result)
    table = md.split("## Ranked candidates")[1]
    assert "| 1 | **D1** | -0.100 | 1 / 1 | ▲ Direct annotation · 1 not observed |" in table
    assert "| 2 | **D2** | -0.200 | 1 / 1 | ▲ Direct annotation · 1 Excluded or 0.5% |" in table
    assert "| 3 | **D3** | -0.300 | 1 / 1 | ○ Direct annotation |" in table
    assert ("**Phenotypes annotated to this disease** (1 of 1 used): HP:0000001 · not observed"
            in md)
    detail = dp._format_evidence_detail(result["candidates"][0], {})
    assert detail.startswith("### ▲ Direct annotation 1/1 · 1 not observed\n")
    assert f"- **Not observed**: 1 of 1: {_ZERO_SAID}" in detail
    assert ("1. Direct annotation · not observed: HP:0000001 —phenotype of→ MONDO:0000001"
            in detail)
    positive = dp._format_evidence_detail(result["candidates"][2], {})
    assert positive.startswith("### ○ Direct annotation 1/1\n") and "recorded" not in positive


#: With explanations off, what the page says in place of naming the phenotype.
_UNNAMED = "Explanations were off for this run (Options), so which phenotype is not named."


def test_explanations_off_never_list_a_match_recorded_at_no_observed_frequency_as_plain():
    """F1 (fix round 1): with explanations off, D1 at 0/7 and D2 at Excluded
    read "○ Not requested", and Matching phenotypes, the report and the
    table's k/N listed their match as plainly as D3's at 0.9. Each now says
    what was recorded, ▲ to watch, in the table, the Evidence and Matching
    phenotypes views and the report, with its limit, and that explanations
    on name the phenotype. The match stays listed and counted; D3 reads as
    before."""
    result = _recorded_result(_RECORDED, targets=("D1", "D2", "D3"), explanations=False)
    body = dp.results_body_html(result, 1)
    assert [_visible(c) for c in re.findall(r'<td class="shep-dx-evcell">(.*?)</td>', body)] == [
        "▲ Not requested · 1 not observed", "▲ Not requested · 1 Excluded or 0.5%",
        "○ Not requested"]
    assert re.findall(r'<td class="shep-num" title="[^"]+">([^<]+)</td>', body) == [
        "1\u2009/\u20091"] * 3
    zero, excluded, positive = result["candidates"]
    assert [c["matching_phenotypes"] for c in result["candidates"]] == [["HP:0000001"]] * 3
    assert _visible(dp.phenotypes_html(zero, result)).startswith(
        f"Annotated to this disease (1) HP:0000001 1 not observed: {_ZERO_SAID}. {_UNNAMED}")
    assert _visible(dp.phenotypes_html(excluded, result)).startswith(
        f"Annotated to this disease (1) HP:0000001 1 Excluded or 0.5%: {_EXCLUDED_SAID}. "
        f"{_UNNAMED}")
    assert _visible(dp.phenotypes_html(positive, result)) == (
        f"Annotated to this disease (1) HP:0000001 {dp.MATCHING_NOTE}")
    assert _visible(dp.evidence_html(zero, False)) == (
        "▲ Not requested · 1 not observed Explanations were off for this run (Options), so no "
        f"evidence package was asked for. 1 not observed: {_ZERO_SAID}.")
    assert _visible(dp.evidence_html(positive, False)) == (
        "○ Not requested Explanations were off for this run (Options), so no evidence package "
        "was asked for.")
    md = dp._build_results_report_md(result)
    table = md.split("## Ranked candidates")[1]
    assert "| 1 | **D1** | -0.100 | 1 / 1 | ▲ Not requested · 1 not observed |" in table
    assert "| 3 | **D3** | -0.300 | 1 / 1 | ○ Not requested |" in table
    assert ("**Phenotypes annotated to this disease** (1 of 1 used): HP:0000001\n\n"
            f"*1 not observed: {_ZERO_SAID}. Explanations were off for this run, so which "
            "phenotype is not named.*") in md
    assert dp._format_evidence_detail(zero, {}).startswith("### ▲ Not requested · 1 not observed")
    assert "recorded" not in md.split("### #3")[1]
    assert ";" not in "".join(_visible(dp.phenotypes_html(c, result)).replace(
        dp.MATCHING_NOTE, "") + _visible(dp.evidence_html(c, False))
        for c in result["candidates"])


#: Explanations off, under paths with a match recorded at 0 or 0.005.
_PATHS_UNNAMED = ("Listed without relations, kinds or a total, so which phenotype is not named: "
                  "explanations were off for this run (Options).")


def test_explanations_off_paths_never_list_a_match_recorded_at_no_observed_frequency_as_plain():
    """N1 (fix round 2): with explanations off, Paths listed D1's 0/7 pair,
    D2's Excluded one and the recorded half of D4 (0.9 and 0/7) and D5 (both
    kinds) as plain paths, under only "Listed without relations, kinds or a
    total", while the same row's table, Evidence and Matching phenotypes said
    what was recorded. Paths now says it too: how many of each kind, with its
    limit, and that which phenotype is not named. Every path stays listed and
    counted; D3 at 0.9 reads as before."""
    result = _recorded_result(_RECORDED, targets=("D1", "D2", "D3"), explanations=False)
    zero, excluded, positive = result["candidates"]
    assert _visible(dp.paths_html(zero, result)) == (
        f"HP:0000001 → MONDO:0000001 1 not observed: {_ZERO_SAID}. {_PATHS_UNNAMED}")
    assert _visible(dp.paths_html(excluded, result)) == (
        f"HP:0000001 → MONDO:0000002 1 Excluded or 0.5%: {_EXCLUDED_SAID}. {_PATHS_UNNAMED}")
    # A match recorded as support reads as before.
    assert _visible(dp.paths_html(positive, result)) == (
        f"HP:0000001 → MONDO:0000003 {dp.PATHS_UNEXPLAINED}")
    # D4 mixes 0.9 and 0/7; D5 holds both kinds (each alone, so no longer
    # path runs through the other).
    pod = "phenotype_of_disease"
    mixed = _recorded_result([("P1", pod, "D4", 0.9), ("P2", pod, "D4", 0.0)],
                             used=("P1", "P2"), targets=("D4",), explanations=False)
    both = _recorded_result([("P1", pod, "D5", 0.005), ("P2", pod, "D5", 0.0)],
                            used=("P1", "P2"), targets=("D5",), explanations=False)
    assert _visible(dp.paths_html(mixed["candidates"][0], mixed)) == (
        "HP:0000001 → MONDO:0000004 HP:0000002 → MONDO:0000004 "
        f"1 not observed: {_ZERO_SAID}. {_PATHS_UNNAMED}")
    assert _visible(dp.paths_html(both["candidates"][0], both)) == (
        "HP:0000001 → MONDO:0000005 HP:0000002 → MONDO:0000005 "
        f"1 not observed: {_ZERO_SAID}. 1 Excluded or 0.5%: {_EXCLUDED_SAID}. {_PATHS_UNNAMED}")
    rows = [zero, excluded, positive, mixed["candidates"][0], both["candidates"][0]]
    assert [dp.segment_choices(c)[-1] for c in rows] == [
        ("Paths 1", "paths")] * 3 + [("Paths 2", "paths")] * 2
    assert ";" not in "".join(_visible(dp.paths_html(c, r)) for c, r in zip(
        rows, [result] * 3 + [mixed, both], strict=True))


#: The Explanations help (BACKLOG 118 follow-ups, 2026-12-20; H1 the same day).
_EXPLANATIONS_HELP = (
    "Ask for each candidate's evidence and written explanation.\n\n"
    "Off, the ranking and the phenotypes each row matches stay the same. Evidence reads Not "
    "requested, no explanation is written, and Paths lists paths without relations, kinds or a "
    "total.\n\n"
    "A match recorded as not observed, or Excluded or 0.5%, is still marked ▲ in Evidence. "
    "Evidence, Matching phenotypes and Paths then count such matches and say what the graph "
    "cannot tell, without naming the phenotype.")


def _listed_terms(html):
    """The terms Matching phenotypes lists (its ``shep-dx-list``), in order."""
    return [re.sub(r"<[^>]+>", "", m) for m in re.findall(
        r"<li><code>(.*?)</code>", re.search(r'<ul class="shep-dx-list">(.*?)</ul>', html).group(1))]


def test_the_explanations_help_says_what_each_view_shows_with_explanations_off():
    """N2 (probe-3 of BACKLOG 118): the Explanations help said "Evidence,
    Explanation and Paths stay empty" with explanations off. Evidence reads
    Not requested, and Paths lists the response's paths, saying what they
    leave out (fix round 1) and what a listed match recorded (fix round 2).
    Its "recorded as not observed or Excluded" also named a value the graph
    cannot tell from 0.5% and 1/200. The help now says what each view shows,
    each claim checked here against the view itself, in the row's own words,
    within the copy review's budget.

    H1 (probe 1 of the follow-ups, 2026-12-20): it then said "the ranking and
    Matching phenotypes stay the same" and named Evidence alone for a match
    recorded at 0.0 or 0.005. On those rows Matching phenotypes drops the
    match's own "· not observed" for a count and its limit, and Paths says the
    same; this test had read the API field, not the view, and Paths on the
    plain row alone. Each sentence is checked against the views of the rows it
    is about: the row at 0.0, the row at 0.005 and the plain row."""
    from src.webui.components import help as h
    from tests.fixtures.review import copy_review

    title, text = dp.FIELD_HELP["dx_explanations"]
    on = _recorded_result(_RECORDED, targets=("D1", "D2", "D3"))
    off = _recorded_result(_RECORDED, targets=("D1", "D2", "D3"), explanations=False)
    views = {"Evidence": lambda c, r: dp.evidence_html(c, r["_explanations"]),
             "Explanation": lambda c, r: dp.explanation_html(c, r, r["_explanations"]),
             "Matching phenotypes": dp.phenotypes_html, "Paths": dp.paths_html}

    def seen(result):
        return [{name: _visible(view(c, result)) for name, view in views.items()}
                for c in result["candidates"]]

    was, now = seen(on), seen(off)
    # A view the help says stays the same reads the same on every row, on and off.
    for name in views:
        if re.search(rf"\b{name} stays? the same", text):
            assert [v[name] for v in now] == [v[name] for v in was], (name, now, was)
    assert (title, text) == ("Explanations", _EXPLANATIONS_HELP)
    qualified = (("not observed", _ZERO_SAID), ("Excluded or 0.5%", _EXCLUDED_SAID), None)
    rows = zip(on["candidates"], off["candidates"], was, now, qualified, strict=True)
    for i, (c_on, c_off, view_on, view_off, recorded) in enumerate(rows, start=1):
        # "the ranking and the phenotypes each row matches stay the same"
        assert (c_off["rank"], c_off["score"]) == (c_on["rank"], c_on["score"])
        assert [_listed_terms(dp.phenotypes_html(c, r)) for c, r in ((c_on, on), (c_off, off))] == [
            ["HP:0000001"]] * 2
        # "Evidence reads Not requested"
        assert re.match(r"[○▲] Not requested\b", view_off["Evidence"]), view_off
        # "no explanation is written"
        assert c_off["explanation"] is None
        assert view_off["Explanation"] == "Explanations were off for this run (Options)."
        # "Paths lists paths without relations, kinds or a total"
        assert view_off["Paths"].startswith(f"HP:0000001 → MONDO:000000{i} "), view_off
        assert "Listed without relations, kinds or a total" in view_off["Paths"]
        for told in ("Direct annotation", "phenotype of", "Found:"):
            assert told in view_on["Paths"] and told not in view_off["Paths"], (told, view_off)
        if recorded is None:
            # The plain row: no count, no limit, no ▲ in any view.
            assert not any(words in view_off[name] for name in views
                           for words in dp._ev.RECORDED_WORDS.values()), view_off
            assert view_off["Evidence"].startswith("○ Not requested")
            assert view_off["Matching phenotypes"] == view_on["Matching phenotypes"]
            assert view_off["Paths"] == f"HP:0000001 → MONDO:0000003 {dp.PATHS_UNEXPLAINED}"
            continue
        words, said = recorded
        # "A match recorded as not observed, or Excluded or 0.5%, is still marked ▲ in Evidence"
        assert view_off["Evidence"].startswith(f"▲ Not requested · 1 {words} "), view_off
        # "Evidence, Matching phenotypes and Paths then count such matches and say what the
        # graph cannot tell, without naming the phenotype"
        for name in ("Evidence", "Matching phenotypes", "Paths"):
            assert f"1 {words}: {said}." in view_off[name], (name, view_off)
            assert f"· {words}" not in view_off[name], (name, view_off)
        assert "HP:0000001" not in view_off["Evidence"]
        for name in ("Matching phenotypes", "Paths"):
            assert f"· {words}" in view_on[name], (name, view_on)
            assert "which phenotype is not named" in view_off[name], (name, view_off)
    body = dp.results_body_html(off, 1)
    assert [_visible(c) for c in re.findall(r'<td class="shep-dx-evcell">(.*?)</td>', body)] == [
        "▲ Not requested · 1 not observed", "▲ Not requested · 1 Excluded or 0.5%",
        "○ Not requested"]
    for words in dp._ev.RECORDED_WORDS.values():
        assert words in text
    assert "stay empty" not in text and ";" not in text
    copy_review("help-budget", "help text dx_explanations",
                h.budget_problems(text, h.TEXT_BUDGET))


# R08 (Codex's R8 review, CHECKS 2): a row whose direct annotations could not
# be read, and the states it must be told apart from, in every view.
def _r08_result(monkeypatch):
    """The four states with explanations on (`test_reasoning._r08_states`),
    ranked 1 to 4 in one result over P1, as the API sends them: the direct
    annotations unread, the two-step relations unread, a search cut short,
    nothing found in the checked scope; and the explanations-off row alone."""
    from dataclasses import replace

    from src.api.routes.diagnose import _candidate_body
    from tests.unit import test_reasoning as t

    states = t._r08_states(monkeypatch)
    terms = [t._P1]

    def result(rows, explanations):
        out = _sample_result()
        out.update(phenotype_input={"received": 1, "unknown": [], "repeats_removed": 0,
                                    "used": terms}, _query_phenotypes=terms,
                   _explanations=explanations,
                   candidates=[_candidate_body(replace(c, rank=i), explanations, True)
                               for i, c in enumerate(rows, start=1)])
        return out

    on = result([states[k] for k in ("exact_unread", "two_step_unread", "limited",
                                     "none_in_scope")], True)
    return on, result([states["off"]], False)


#: Unread in the page's and the report's words.
_UNREAD_SAID = "the graph's direct annotations of this disease could not be read"


def test_the_table_tells_the_five_r08_states_apart_and_never_reads_0_of_n(monkeypatch):
    on, off = _r08_result(monkeypatch)
    rows = []
    for result in (on, off):
        body = dp.results_body_html(result, 1)
        counts = [_visible(c) for c in re.findall(
            r'<td class="shep-num"(?: title="[^"]*")?>(.*?)</td>', body)][2::3]
        cells = [_visible(c) for c in re.findall(r'<td class="shep-dx-evcell">(.*?)</td>', body)]
        rows += list(zip(counts, cells, strict=True))
    assert rows == [("not checked", "▲ Could not be fully checked"),
                    ("1 / 1", "▲ Could not be fully checked"),
                    ("0 / 1", "▲ Search limited, nothing found yet"),
                    ("0 / 1", "○ Nothing found within the checked scope"),
                    ("1 / 1", "○ Not requested")]
    assert f'title="{dp._e(_UNREAD_SAID[0].upper() + _UNREAD_SAID[1:])}."' in \
        dp.results_body_html(on, 1)


def test_an_unread_row_says_so_in_each_view_and_lists_nothing_as_found(monkeypatch):
    on, _ = _r08_result(monkeypatch)
    unread = on["candidates"][0]
    assert _visible(dp.evidence_html(unread)).startswith(
        "▲ Could not be fully checked, direct not read Direct annotation not read, of 1 "
        "phenotypes used Checked nothing: the direct annotations could not be read")
    assert "Longer paths" not in _visible(dp.evidence_html(unread))
    phenotypes = _visible(dp.phenotypes_html(unread, on))
    assert phenotypes.startswith(f"Not checked: {_UNREAD_SAID}.")
    assert "Not annotated" not in phenotypes and "None of the query" not in phenotypes
    assert dp.segment_choices(unread)[2] == ("Matching phenotypes", "phenotypes")
    assert _visible(dp.paths_html(unread, on)) == f"No path is listed: {_UNREAD_SAID}."
    two_step = on["candidates"][1]
    assert _visible(dp.evidence_html(two_step)).startswith(
        "▲ Could not be fully checked, direct 1/1 Direct annotation 1 of 1 phenotypes used")


def test_an_unread_row_counts_no_path_anywhere(monkeypatch):
    """F2 (fix round 1): a row whose direct annotations could not be read
    read "Paths 0" on its segment control, as a row with no path does; the
    CSV's num_direct_paths "0" and the package's paths_found 0 the same. Its
    paths are unknown: no count anywhere. A row that was checked keeps its."""
    on, _ = _r08_result(monkeypatch)
    unread, two_step, limited = on["candidates"][:3]
    assert dp.segment_choices(unread) == [
        ("Evidence", "evidence"), ("Explanation", "explanation"),
        ("Matching phenotypes", "phenotypes"), ("Paths", "paths")]
    assert dp.segment_choices(two_step)[2:] == [("Matching phenotypes 1", "phenotypes"),
                                                ("Paths 1", "paths")]
    assert dp.segment_choices(limited)[3] == ("Paths 0", "paths")
    assert unread["evidence_package"]["paths_found"] is None
    assert limited["evidence_package"]["paths_found"] == 0
    rows = list(_csv.DictReader(_io.StringIO(dp._build_results_csv(on))))
    assert [r["num_direct_paths"] for r in rows] == ["", "1", "0", "0"]


def test_the_report_says_an_unread_row_was_not_checked(monkeypatch):
    on, _ = _r08_result(monkeypatch)
    md = dp._build_results_report_md(on)
    table = md.split("## Ranked candidates")[1]
    assert "| 1 | **D1** | -0.100 | not checked | ▲ Could not be fully checked |" in table
    assert "| 2 | **D1** | -0.100 | 1 / 1 | ▲ Could not be fully checked |" in table
    assert f"**Phenotypes annotated to this disease**: not checked ({_UNREAD_SAID})" in md
    detail = dp._format_evidence_detail(on["candidates"][0], {})
    assert detail.startswith("### ▲ Could not be fully checked, direct not read\n")
    assert "- **Direct annotation**: not read, of 1 phenotypes used" in detail
    assert "0 of 1" not in detail.split("**Supporting genes**")[0]


def test_a_refused_result_with_explanations_off_says_why_and_that_no_row_is_shown():
    """With explanations off, a row whose direct annotations could not be
    read is refused as a whole result (`EVIDENCE_UNREAD`, the pipeline's own
    words): the page says the service refused it and that no row is shown,
    never that nothing was ranked."""
    from types import SimpleNamespace

    detail = ("EVIDENCE_UNREAD: the direct annotations of a returned disease could not be "
              "read from the graph")
    said = dp._describe_refused_result(SimpleNamespace(json=lambda: {"error": detail}))
    assert said == (f"The service refused to produce a result, rather than show a number it "
                    f"does not have — {detail}. No row is shown.")
