"""
Datasets › Evaluation data: the one import flow for every kind (the Datasets round's T05).
=========================================================================================
`src/webui/components/evaluation_import.py` (INTERFACE_SPEC §2.9, §5.5). What is pinned here,
with real files, a real registry and the session's really trained base and disease child:

- **A15**: a supplied cohort (from the import folder), a generated split and a KG edge set taken
  from the trained base, each through the flow's own entry (`preview_version`, then
  `import_version`), land in the registry and are read by Test, Models and the shared listing
  with one identity (the manifest digest); a supplied import's version is byte for byte what the
  command line's flow (`prepare_import`, `commit_import`) writes for the same inputs;
- **A16**: after a preview, a change of the workspace, the source, the role, the source's content
  **or the results registry** makes Import refuse and write nothing (G2: the registry was in
  neither layer of the old binding, so a commit went to the registry set at commit time); a
  committed version is unchanged by a later import of other bytes under the same file name;
- the refusals name no case id (D7), and a read-only request is refused before anything is read;
- the Test hand-offs (A19): Test → "Import a version…" asks Datasets for Evaluation data on its
  workspace with a return; "Back to Test ›" hands the version only, so Test keeps the checkpoint
  it had; a version that changed since it was chosen is said, never chosen.

Module: tests/unit/test_evaluation_import.py
"""
from __future__ import annotations

import functools
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

gr = pytest.importorskip("gradio")
pytest.importorskip("torch")

from src.webui.components import evaluation_import as ev  # noqa: E402
from src.webui.components import renderers as r  # noqa: E402
from tests.fixtures.operator_access import gradio_request, operator_request  # noqa: E402
from tests.fixtures.trained_children import CHILD_RUNS  # noqa: E402

BASE_RUN = "20261001-000000_base_aaaaaa"


def _tree(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None)
            for p in sorted(root.rglob("*"))}


@pytest.fixture(scope="module")
def built(trained_disease_child, tmp_path_factory):
    """A workspaces root with the demo workspace holding the session's trained base and disease
    child as listed runs, and an import folder with one case file mapped to its graph."""
    from tests.fixtures.registered_cohort import graph_source_cases, write_source

    base = tmp_path_factory.mktemp("evalimport")
    demo = base / "ws" / "demo"
    shutil.copytree(trained_disease_child["data_dir"], demo)
    for run, source in ((BASE_RUN, trained_disease_child["base"]),
                        (CHILD_RUNS["disease"], trained_disease_child["disease"])):
        target = demo / "runs" / "gatv2" / run / "checkpoints" / "last.pt"
        target.parent.mkdir(parents=True)
        shutil.copy2(source, target)
    (base / "intake").mkdir()
    write_source(base / "intake" / "cases.json", graph_source_cases(demo))
    return base


@pytest.fixture
def site(built, tmp_path, monkeypatch):
    """A copy of the built tree, an empty registry, and the server settings naming them."""
    from src.webui.components import served_status

    root = tmp_path / "site"
    shutil.copytree(built, root, symlinks=True)
    registry = root / "registry"
    registry.mkdir()
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root / "ws"))
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))
    monkeypatch.setenv("SHEPHERD_INTAKE_DIR", str(root / "intake"))
    monkeypatch.setenv("SHEPHERD_DEVICE", "cpu")
    monkeypatch.setattr(served_status, "read_status", lambda: (None, "not read"))
    return SimpleNamespace(root=root, ws=root / "ws", demo=root / "ws" / "demo",
                           registry=registry, intake=root / "intake",
                           base_key=f"gatv2/{BASE_RUN}/last.pt")


def _readonly():
    return gradio_request(server=("192.0.2.10", 8264))


def _models(name="demo"):
    from dataclasses import asdict

    from src.api.services.server_lists import list_checkpoints

    listing = list_checkpoints(name)
    return {"items": [asdict(i) for i in listing.items], "problem": listing.problem}


def _supplied(label="v1", role="demo", source="cases.json", workspace="demo", policy="keep"):
    return ev.ImportForm(ev.SUPPLIED, workspace, source=source, role=role, policy=policy,
                         label=label)


def _import(form, monkeypatch, models=None):
    request = operator_request(monkeypatch)
    preview, refusal = ev.preview_version(form, models, request)
    assert refusal is None, refusal
    done, said, label = ev.import_version(preview, form, models, request)
    assert done, said
    return preview, said, label


# --------------------------------------------------------------------------- A15
def test_every_kind_lands_in_the_registry_and_is_read_with_one_identity(site, monkeypatch):
    """A15: the three kinds through the flow's own entry, each listed by the registry's one
    listing, read by Test's and Models' readers and by Datasets' with the same manifest digest,
    each named by its kind and role."""
    from src.api.services.server_lists import list_cohort_versions
    from src.webui.components import datasets_page as dsp
    from src.webui.components import models_page as mp
    from src.webui.components import test_page as tp

    _import(_supplied("sup-1"), monkeypatch)
    _import(ev.ImportForm(ev.GENERATED, "demo", role="val", label="gen-val"), monkeypatch)
    models = _models()
    _import(ev.ImportForm(ev.KG_EDGES, "demo", checkpoint=site.base_key, role="test",
                          label="kg-test"), monkeypatch, models)
    listed = {item.label: item for item in list_cohort_versions().items}
    assert {label: item.kind for label, item in listed.items()} == {
        "sup-1": "supplied", "gen-val": "generated", "kg-test": "kg_edges"}
    page = tp.read_page(operator_request(monkeypatch))
    data = dsp.read_datasets()
    models_versions = mp.read_versions()
    for label, item in listed.items():
        digest = item.manifest_sha256
        assert r.is_digest(digest) and item.problem is None, label
        assert tp.find(page["versions"], "label", label)["manifest_sha256"] == digest
        assert next(v for v in data["versions"] if v["label"] == label)["manifest_sha256"] == digest
        assert digest in json.dumps(models_versions), label
    # Each mapped against demo's graph, so Evaluation data lists it under demo, by kind.
    table = ev.versions_table_html(data, "demo", None)
    assert [re.sub(r"<[^>]+>", "", k) for k in re.findall(r'data-key="([^"]+)"', table)] == [
        "sup-1", "kg-test", "gen-val"]
    assert "Supplied cohort version" in table and "KG edge set" in table


def test_a_supplied_import_writes_byte_for_byte_what_the_command_lines_flow_writes(
        site, monkeypatch, tmp_path):
    """A15: the flow adds no rule of its own: for the same inputs, its version's files are the
    bytes `prepare_import` and `commit_import` write (the command line's flow), and its kept
    source is the same file."""
    from src.evaluation import cohort_registry as cr
    from tests.fixtures.registered_cohort import IMPORTED_AT

    monkeypatch.setattr(cr, "commit_import", functools.partial(cr.commit_import, now=IMPORTED_AT))
    _import(_supplied("same"), monkeypatch)
    other = tmp_path / "other-registry"
    other.mkdir()
    plan = cr.prepare_import(other, site.demo, site.intake / "cases.json", "same", "demo", "keep")
    cr.commit_import(plan, other, plan.preview_id)
    assert _tree(site.registry / "versions" / "same") == _tree(other / "versions" / "same")
    assert _tree(site.registry / "sources") == _tree(other / "sources")


def test_a_preview_keeps_aggregates_and_says_them_by_kind_never_a_case_id(site, monkeypatch):
    """D7: a supplied preview keeps counts and terms, never an exclusion by case; its rendering
    says the counts with their denominators and the binding, and writes nothing."""
    request = operator_request(monkeypatch)
    preview, refusal = ev.preview_version(_supplied("v2"), None, request)
    assert refusal is None and re.fullmatch(r"[0-9a-f]{16}", preview["preview_id"])
    flat = json.dumps(preview)
    assert "exclusions" not in flat and "case-" not in flat
    html = ev.preview_html(preview)
    assert "case-" not in html and "13 read, 10 kept" in html
    assert "3: ground truth absent 2, phenotype unmappable 1" in html
    assert "HP:9999999</code> in 2 cases" in html and "Synthetic workspace" in html
    assert _tree(site.registry) == {}
    generated, _ = ev.preview_version(ev.ImportForm(ev.GENERATED, "demo", role="val", label="g"),
                                      None, request)
    said = re.sub(r"<[^>]+>", " ", ev.preview_html(generated))
    assert "generated patients of" in said and "Split manifest" in said


# --------------------------------------------------------------------------- A16
@pytest.mark.parametrize("change", ["workspace", "source", "role", "content", "registry"])
def test_import_refuses_what_changed_since_the_preview_and_writes_nothing(site, monkeypatch,
                                                                          tmp_path, change):
    """A16: Import binds again from fresh reads. A change of the workspace, the case file, the
    role, the file's content or the results registry since the preview is refused, and nothing
    is written in either registry (G2: before this round a registry changed between Preview
    and Commit received the version)."""
    request = operator_request(monkeypatch)
    form = _supplied("v3")
    preview, _ = ev.preview_version(form, None, request)
    elsewhere = tmp_path / "elsewhere-registry"
    elsewhere.mkdir()
    if change == "workspace":
        shutil.copytree(site.demo, site.ws / "demo-copy")
        form = form._replace(workspace="demo-copy")
    elif change == "source":
        shutil.copy2(site.intake / "cases.json", site.intake / "other.json")
        form = form._replace(source="other.json")
    elif change == "role":
        form = form._replace(role="mygene2")
    elif change == "content":
        cases = json.loads((site.intake / "cases.json").read_text())
        cases["cases"] = cases["cases"][:-1]
        (site.intake / "cases.json").write_text(json.dumps(cases))
    else:
        monkeypatch.setenv("SHEPHERD_REGISTRY", str(elsewhere))
    done, said, label = ev.import_version(preview, form, None, request)
    assert done is False and label is None, said
    assert said.startswith("Refused: ") and said.count("Nothing was written.") == 1, said
    if change == "content":
        assert "the inputs changed since the preview" in said
    else:
        assert "changed since the preview" in said
    assert _tree(site.registry) == {} and _tree(elsewhere) == {}


def test_a_committed_version_is_unchanged_by_a_later_import_of_other_bytes_of_one_name(
        site, monkeypatch):
    """A16: a version keeps the bytes it was imported from. Another file placed under the same
    name and imported as a new version leaves the first one's files and digest as they were."""
    from src.api.services.server_lists import list_cohort_versions

    _import(_supplied("first"), monkeypatch)
    before = _tree(site.registry / "versions" / "first")
    digest = {i.label: i.manifest_sha256 for i in list_cohort_versions().items}["first"]
    cases = json.loads((site.intake / "cases.json").read_text())
    cases["cases"] = cases["cases"][:-2]
    (site.intake / "cases.json").write_text(json.dumps(cases))
    _import(_supplied("second"), monkeypatch)
    assert _tree(site.registry / "versions" / "first") == before
    listed = {i.label: i.manifest_sha256 for i in list_cohort_versions().items}
    assert listed["first"] == digest and listed["second"] != digest


def test_a_read_only_request_is_refused_before_anything_is_read(site, monkeypatch):
    from src.api.services import server_lists
    from src.evaluation import cohort_registry

    monkeypatch.setattr(cohort_registry, "prepare_version",
                        lambda *a, **k: pytest.fail("a read-only request prepared"))
    monkeypatch.setattr(server_lists, "list_intake_files",
                        lambda **k: pytest.fail("a read-only request listed the import folder"))
    preview, refusal = ev.preview_version(_supplied(), None, _readonly())
    assert preview is None and refusal.startswith("Refused: ")
    done, said, label = ev.import_version({"preview_id": "0" * 16, "binding": {}}, _supplied(),
                                          None, _readonly())
    assert done is False and said.startswith("Refused: ") and label is None
    opened = ev._on_import_open({}, "demo", _readonly())
    assert opened[0] == gr.update() and "Operator controls only" in opened[-1]
    assert _tree(site.registry) == {}


def test_only_a_listed_case_file_and_a_listed_checkpoint_are_read(site, monkeypatch):
    request = operator_request(monkeypatch)
    for name in ("../intake/cases.json", str(site.intake / "cases.json"), "missing.json"):
        preview, refusal = ev.preview_version(_supplied(source=name), None, request)
        assert preview is None and "is not an import source the server lists" in refusal
        assert refusal.endswith("Nothing was written.")
    forged = ev.ImportForm(ev.KG_EDGES, "demo", checkpoint="../../etc/x.pt", role="test",
                           label="k")
    preview, refusal = ev.preview_version(forged, _models(), request)
    assert preview is None and "Choose a checkpoint of this workspace." in refusal


def _source(site, name, edit):
    source = json.loads((site.intake / "cases.json").read_text())
    edit(source["cases"])
    (site.intake / name).write_text(json.dumps(source))
    return source["cases"]


def test_a_malformed_source_is_refused_naming_no_case(site, monkeypatch):
    """D7 (moved from Test's drawer): the importer lists a malformed source's problems by case
    index and case id; the flow says them by index only and says where the ids are."""
    def edit(cases):
        repeated = cases[2]["case_id"]
        cases[0] = {k: v for k, v in cases[0].items() if k != "phenotypes"}
        cases[0]["case_id"] = "MRN-0012345"
        cases[1] = dict(cases[1], case_id="MRN-7654321", disease=12)
        cases.append(dict(cases[3], case_id=repeated))
        cases.append(dict(cases[4], case_id="MRN\x07bell"))

    cases = _source(site, "bad.json", edit)
    preview, refusal = ev.preview_version(_supplied(source="bad.json"), None,
                                          operator_request(monkeypatch))
    assert preview is None
    for case_id in ("MRN-0012345", "MRN-7654321", cases[2]["case_id"], "bell", "case_id '"):
        assert case_id not in refusal, case_id
    assert "(4 problems)" in refusal and "cases[0]: missing ['phenotypes']" in refusal
    assert "cases[1]: disease is a number" in refusal
    assert f"cases[{len(cases) - 2}]: case_id repeats cases[2]" in refusal
    assert f"cases[{len(cases) - 1}]: case_id is not printable text" in refusal
    assert "scripts/import_cohort.py" in refusal and refusal.endswith("Nothing was written.")


def test_a_long_list_of_problems_is_cut_and_counted(site, monkeypatch):
    def edit(cases):
        for index in range(12):
            cases[index] = {k: v for k, v in cases[index].items() if k != "phenotypes"}

    _source(site, "many.json", edit)
    _preview, refusal = ev.preview_version(_supplied(source="many.json"), None,
                                           operator_request(monkeypatch))
    assert "(12 problems)" in refusal and "cases[9]: missing" in refusal
    assert "cases[10]" not in refusal and "… 2 more" in refusal


def test_an_import_meeting_a_malformed_source_names_no_case(site, monkeypatch):
    request = operator_request(monkeypatch)
    preview, _ = ev.preview_version(_supplied("v5"), None, request)
    _source(site, "cases.json", lambda cases: cases.__setitem__(
        1, dict(cases[1], case_id="MRN-7654321", disease=12)))
    done, said, label = ev.import_version(preview, _supplied("v5"), None, request)
    assert done is False and label is None
    assert "MRN-7654321" not in said and "cases[1]: disease is a number" in said
    assert _tree(site.registry) == {}


def test_a_refusal_worded_outside_the_known_forms_still_names_no_case_id():
    """M5-3 review ARCH-10 (b), moved with the flow: an unknown wording that names a case id is
    replaced by the problem's case index (D7)."""
    from src.evaluation.cohort_registry import MalformedSource

    problem = "cases[2]: duplicate of case_id 'PAT-9'"
    assert ev.case_free(problem) == problem
    said = ev.import_refusal(MalformedSource("intake.json", [problem, "cases[0]: no terms"]))
    assert "PAT-9" not in said and "cases[2]: a problem that names its case id" in said
    unplaced = ev.import_refusal(MalformedSource("intake.json", ["duplicate case_id \"Q-1\""]))
    assert "Q-1" not in unplaced and "a case: a problem that names its case id" in unplaced
    assert ev.case_free("cases[3] (case_id 'x y'): missing disease") == "cases[3]: missing disease"


def test_a_refusal_after_the_source_copy_was_kept_says_so(site, monkeypatch):
    """The registry's refusal from the commit itself is said as it is: one raised after the
    source copy was written says what was written, never "Nothing was written."."""
    from src.evaluation import cohort_registry

    request = operator_request(monkeypatch)
    preview, _ = ev.preview_version(_supplied("v6"), None, request)

    def taken(*_a, **_k):
        raise cohort_registry.CohortVersionRefused(
            "the label 'v6' is taken. Only the source copy was written (under the registry's "
            "sources, named by its digest, which is harmless to keep).")

    monkeypatch.setattr(cohort_registry, "commit_import", taken)
    done, said, _ = ev.import_version(preview, _supplied("v6"), None, request)
    assert done is False and "Only the source copy was written" in said
    assert "Nothing was written" not in said


def test_the_case_files_are_the_import_folders_and_say_what_is_not_offered(site, monkeypatch):
    """The import folder's listing by name and size (decimal units), a file it does not offer
    said without its path; with no folder set, its one notice (its link to Settings › Data
    locations), never the setting's whole sentence."""
    from src.config import server_settings as ss
    from src.webui.components.workspaces import path_roots

    outside = site.root / "elsewhere.json"
    outside.write_text("{}")
    (site.intake / "leaves.json").symlink_to(outside)
    listing = ev.read_intake()
    choices = ev.intake_choices(listing)
    assert [name for _label, name in choices] == ["cases.json"]
    assert choices[0][0].startswith("cases.json · ") and choices[0][0].endswith(("kB", "bytes"))
    note = ev.intake_note_html(listing, path_roots())
    assert "leaves.json resolves to a server path" in note and str(site.root) not in note
    unset = ev.read_intake(environ={})
    said = ev.intake_note_html(unset)
    assert said.count('data-notice="intake_dir"') == 1 and ss.INTAKE_DIR_NOT_SET not in said
    assert "import folder" in ev.CASE_FILE_INFO


def test_the_roles_offered_are_the_versions_own_then_the_usual_ones():
    """A supplied cohort's role choices: the listed supplied versions' own roles, then mygene2
    and institutional_acceptance, each once; another kind's role (a part of a split) is not
    offered."""
    data = {"versions": [{"role": "research_selection", "kind": "supplied"},
                         {"role": "mygene2", "kind": "supplied"}, {"role": None, "kind": None},
                         {"role": "train", "kind": "kg_edges"},
                         {"role": "exploration", "kind": "supplied"}, {}]}
    assert ev.supplied_roles(data) == ["research_selection", "mygene2", "exploration",
                                       "institutional_acceptance"]
    assert ev.supplied_roles({}) == ["mygene2", "institutional_acceptance"]


def test_the_preview_shows_the_gene_counts_when_the_source_lists_genes():
    """README §8, moved with the flow: before Import the operator sees how many gene
    identifiers map; a source without genes shows no gene row."""
    genes = {"identifiers_listed": 5, "identifiers_unmappable": 2, "identifiers_repeated": 1,
             "cases_with_causal_genes": 3, "cases_with_unmapped_causal_genes": 1,
             "cases_with_candidate_genes": 2}
    preview = {"kind": "supplied", "binding": {}, "counts": {"source_cases": 3, "genes": genes}}
    html = ev.preview_html(preview)
    assert "Gene identifiers" in html and "2 name no gene of the graph" in html
    assert "1 with some unmapped" in html
    assert "Gene identifiers" not in ev.preview_html({**preview, "counts": {"source_cases": 3}})


def test_nothing_to_import_is_the_registrys_one_rule(site, monkeypatch):
    """G10: a preview that would import nothing says so with the registry's words, and Import
    is dimmed for it."""
    from src.evaluation.cohort_registry import nothing_to_commit
    from tests.fixtures.registered_cohort import UNKNOWN_HPO, UNKNOWN_MONDO, write_source

    write_source(site.intake / "lost.json", [
        {"case_id": "c1", "phenotypes": [UNKNOWN_HPO], "disease": UNKNOWN_MONDO}])
    preview, _ = ev.preview_version(_supplied(source="lost.json"), None,
                                    operator_request(monkeypatch))
    assert preview["nothing"] and "nothing to commit" in preview["nothing"]
    update, note = ev.import_state(preview, ())
    assert update == {"interactive": False} and "Nothing to import" in ev.preview_html(preview)
    assert nothing_to_commit.__module__ == "src.evaluation.cohort_registry"
    done, said, _ = ev.import_version(preview, _supplied(source="lost.json"), None,
                                      operator_request(monkeypatch))
    assert done is False and "nothing to commit" in said and _tree(site.registry) == {}


def test_a_form_changed_after_its_preview_says_so_and_dims_import(site, monkeypatch):
    """E5: the preview stays, the change is said above it (▲), and Import waits for a new one;
    the reader's form changes are compared, the server's facts are Import's to check."""
    preview, _ = ev.preview_version(_supplied("v4"), None, operator_request(monkeypatch))
    same = ev._on_form_change(preview, ev.SUPPLIED, "demo", "cases.json", None, "demo", None,
                              "keep", "v4")
    assert "no longer matches" not in same[0] and same[1]["interactive"] is True
    html, update, note = ev._on_form_change(preview, ev.SUPPLIED, "other", "cases.json", None,
                                            "demo", None, "keep", "v4")
    assert "This preview no longer matches the form: the workspace changed" in html
    assert update["interactive"] is False and r.need_words("preview again first") in note


def test_generated_roles_are_offered_by_the_registrys_rule(site):
    """G8: a generated split's roles are the workspace's generated splits, never test."""
    roles, why = ev.generated_role_choices("demo")
    assert roles == ["train", "val"] and why is None


# --------------------------------------------------------------------------- the view
def test_the_versions_and_details_are_drawn_from_one_read(site, monkeypatch):
    from src.webui.components import datasets_page as dsp

    _import(_supplied("sup-1"), monkeypatch)
    data = dsp.read_datasets()
    header = ev.list_header_html(data, "demo")
    assert 'Data versions <span class="shep-muted">(1)</span>' in header
    details = ev.details_html(data, "demo", "sup-1", done="08:03 UTC")
    assert "Imported at 08:03 UTC." in details and "Version fingerprint" in details
    assert "10 kept of 13 read" in details and "The selected workspace’s" in details
    update, note = ev.test_state(data, "demo", "sup-1", None)
    assert update == {"value": ev.OPEN_IN_TEST, "interactive": True}
    assert ev.OPEN_IN_TEST_NOTE in note
    back, note = ev.test_state(data, "demo", "sup-1", "test")
    assert back["value"] == ev.BACK_TO_TEST and ev.BACK_TO_TEST_NOTE in note
    none, why = ev.test_state(data, "demo", None, None)
    assert none["interactive"] is False and r.need_words("choose a version in the list first") in why


def test_import_version_is_gated_and_dimmed_by_its_causes(site, monkeypatch):
    from src.webui.components import datasets_page as dsp

    data = dsp.read_datasets()
    allowed, why = ev.open_state(data, "demo", {"allowed": True})
    assert allowed == {"value": ev.IMPORT_OPEN, "interactive": True} and why == ""
    locked, why = ev.open_state(data, "demo", {"allowed": False})
    assert locked["interactive"] is False and locked["value"].endswith(ev.IMPORT_OPEN)
    assert "Operator controls only" in why
    monkeypatch.delenv("SHEPHERD_REGISTRY")
    unset = dsp.read_datasets()
    dimmed, why = ev.open_state(unset, "demo", {"allowed": True})
    assert dimmed["interactive"] is False and "Needs a results registry" in why
    assert 'data-notice="registry"' in ev.workspace_line_html(unset, "demo")


# --------------------------------------------------------------------------- the hand-offs
def test_test_and_datasets_hand_the_version_over_and_test_keeps_its_checkpoint(site, monkeypatch):
    """A19: Test's "Import a version…" asks Datasets for Evaluation data on Test's workspace,
    returning to Test; Datasets takes the request as it opens; "Back to Test ›" hands the
    version only; Test then chooses it (label and digest) and keeps the checkpoint it had."""
    from src.webui.components import datasets_page as dsp
    from src.webui.components import test_page as tp
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        tp.create_test_page(ctx)
        dsp.create_datasets_page(ctx)
    fns = {fn.name: fn for fn in demo.fns.values()}
    asked, *nav = fns["_to_import"].fn("demo")
    assert asked == {"view": dsp.EVALUATION, "workspace": "demo", "return_to": "test"}
    assert nav[1].selected == "datasets"
    request = operator_request(monkeypatch)
    refresh = next(fn for fn in demo.fns.values()
                   if fn.name == "_refresh" and "create_datasets_page" in fn.fn.__qualname__)
    answer = refresh.fn("other", None, dsp.WORKSPACES, None, None, asked, False, request)
    data, chosen, _allowed, back, cleared, shown = answer[:6]
    assert (chosen, back, cleared, shown) == ("demo", "test", None, dsp.EVALUATION)
    _import(_supplied("sup-1"), monkeypatch)
    data = dsp.read_datasets()
    handed, back, *_nav = fns["_to_test"].fn(data, "demo", "sup-1", "test")
    digest = next(v for v in data["versions"] if v["label"] == "sup-1")["manifest_sha256"]
    assert handed == {"version": "sup-1", "manifest_sha256": digest} and back is None
    page = tp.read_page(request)
    assert tp.handed_version(page, handed) == ("sup-1", "")
    # Test's own refresh: the version chosen, the checkpoint it had kept (no "key" handed).
    test_refresh = next(fn for fn in demo.fns.values()
                        if fn.name == "_refresh" and "create_test_page" in fn.fn.__qualname__)
    key = f"gatv2/{CHILD_RUNS['disease']}/last.pt"
    out = test_refresh.fn("demo", None, key, None, {"workspace": None, "items": []}, None,
                          handed, request)
    states = out[:5]
    assert states[0]["versions"] and out[5] is None                 # the hand-off is cleared
    version_update = out[6 + 3]
    assert version_update["value"] == "sup-1"
    # A version listed with another digest than the one chosen is said, never chosen.
    stale = {**handed, "manifest_sha256": "0" * 64}
    assert tp.handed_version(page, stale)[0] is None
    assert tp.VERSION_CHANGED in tp.handed_version(page, stale)[1]


def test_open_in_test_hands_the_workspace_too():
    data = {"rows": [{"name": "demo", "versions": {"bound": ["v"]}}],
            "versions": [{"label": "v", "manifest_sha256": "a" * 64, "kind": "supplied"}]}
    assert ev.test_hand_off(data, "demo", "v", None) == {
        "version": "v", "manifest_sha256": "a" * 64, "workspace": "demo"}
    assert ev.test_hand_off(data, "demo", "v", "test") == {"version": "v",
                                                           "manifest_sha256": "a" * 64}
    assert ev.test_hand_off(data, "demo", "gone", None) is None
