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


def test_a_generated_preview_says_one_disease_and_a_missing_fixture_in_the_page_s_words():
    """A20 (T08, 2026-11-30): the generated split's preview read "50 generated patients of 1
    diseases" and its Gene fixture row the import's note verbatim, a server path and a
    command line ("derive one with scripts/derive_task_fixture.py --data-dir /srv/…"),
    which a page reader cannot act on. It says the count's noun by its number, and why no
    fixture is kept by the fixture's state in Fine-tune's words."""
    from src.api.services.server_lists import READINESS_WORDS

    preview = {"kind": ev.GENERATED, "preview_id": "0" * 16, "label": "g", "role": "val",
               "counts": {"samples": 50, "diseases": 1}, "split_manifest": "a" * 64,
               "fixture": None, "fixture_state": "absent"}
    said = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", ev.preview_html(preview)))
    assert "50 generated patients of 1 disease " in said and "1 diseases" not in said, said
    assert f"none kept: {READINESS_WORDS['absent']}" in said, said
    assert "derive_task_fixture" not in said and "/srv" not in said
    two = re.sub(r"<[^>]+>", " ", ev.preview_html({**preview, "counts": {"samples": 50,
                                                                        "diseases": 2}}))
    assert "of 2 diseases" in two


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
    opened = ev._on_import_open({}, "demo", None, _readonly())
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


def test_the_inputs_come_from_one_reading_of_the_settings(site, monkeypatch):
    """DS-R2's audit (the review of `88bbccd`, 2026-12-01): the flow read the workspaces
    folder for the workspace, then again for a KG edge set's checkpoint; an Apply of the
    folder between the two (from another thread, as a second request's) gave a workspace from
    one folder and its checkpoint from the other. Both now come from one reading."""
    import threading

    from src.api.services import data_locations, server_lists
    from src.config.deployment_settings import KEY_WORKSPACES_ROOT

    other = site.root / "ws-b"
    shutil.copytree(site.ws, other, symlinks=True)
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT")
    assert data_locations.save_and_apply({KEY_WORKSPACES_ROOT: str(site.ws)}).apply.applied
    models = _models()
    answers = []
    real = server_lists.resolve_checkpoint

    def resolving(*args, **kwargs):
        if not answers:
            thread = threading.Thread(target=lambda: answers.append(
                data_locations.save_and_apply({KEY_WORKSPACES_ROOT: str(other)})))
            thread.start()
            thread.join(60)
        return real(*args, **kwargs)

    monkeypatch.setattr(server_lists, "resolve_checkpoint", resolving)
    form = ev.ImportForm(ev.KG_EDGES, "demo", checkpoint=site.base_key, role="test", label="k")
    inputs = ev.resolved_inputs(form, models)

    (answer,) = answers
    assert answer.apply.applied, answer
    assert inputs["data_dir"] == site.demo.resolve()
    assert Path(inputs["checkpoint"]).resolve().is_relative_to(inputs["data_dir"])


def _versions(registry: Path):
    versions = registry / "versions"
    return sorted(p.name for p in versions.iterdir()) if versions.is_dir() else []


def _apply_from_another_request(values):
    """`data_locations.save_and_apply(values)` from another thread, as a second request's Apply
    is made, waited for; its answer."""
    import threading

    from src.api.services import data_locations

    answers = []
    thread = threading.Thread(target=lambda: answers.append(data_locations.save_and_apply(values)))
    thread.start()
    thread.join(60)
    (answer,) = answers
    return answer


def test_an_apply_of_the_registry_waits_while_an_import_writes_into_it(site, monkeypatch):
    """The review of `88bbccd` (JS-1, 2026-12-01): an Apply of the results registry that landed
    while an Import wrote was answered "applied", and the version landed in the registry that
    Apply had replaced, missing from the one in effect. The Import is now registered as writing
    into the registry while it prepares and commits (`registry_imports.importing`; the browser
    receiver's until 2026-12-02), so the registry's Apply waits for it (its ``"imports"`` gate),
    in words, and applies once the Import has ended."""
    from src.api.services import data_locations, registry_imports
    from src.config import server_settings
    from src.config.deployment_settings import KEY_REGISTRY
    from src.evaluation import cohort_registry

    other = site.root / "registry-b"
    other.mkdir()
    monkeypatch.delenv("SHEPHERD_REGISTRY")
    assert data_locations.save_and_apply({KEY_REGISTRY: str(site.registry)}).apply.applied
    request = operator_request(monkeypatch)
    form = _supplied("vx")
    preview, refusal = ev.preview_version(form, None, request)
    assert refusal is None, refusal
    answers = []
    real = cohort_registry.commit_import

    def committing(*args, **kwargs):
        answers.append(_apply_from_another_request({KEY_REGISTRY: str(other)}))
        return real(*args, **kwargs)

    monkeypatch.setattr(cohort_registry, "commit_import", committing)
    done, said, label = ev.import_version(preview, form, None, request)

    assert done and label == "vx", said
    (answer,) = answers
    assert not answer.apply.applied and answer.apply.pending, answer
    assert "a version is being imported into the results registry" in answer.apply.message
    assert Path(server_settings.cohort_registry().value) == site.registry
    assert _versions(site.registry) == ["vx"] and _versions(other) == []
    assert registry_imports.import_reason(site.registry) is None
    assert data_locations.apply_saved(keys=[KEY_REGISTRY]).applied
    assert Path(server_settings.cohort_registry().value) == other


def test_an_apply_of_the_source_files_folder_never_waits_for_an_import_into_the_registry(
        site, monkeypatch):
    """**The import hold is the registry's only** (2026-12-02). Until then it was the browser
    receiver's ``"uploads"`` gate, which named no folder: an Apply of the source files folder
    that landed while an Import wrote into the registry waited for it ("a version is being
    imported into the results registry"), though an import writes nothing there. It now applies
    at once (the source files folder waits for a data job only), while the Import goes on into
    the registry it was bound to."""
    from src.api.services import registry_imports
    from src.config import server_settings
    from src.config.deployment_settings import KEY_SOURCES_DIR
    from src.evaluation import cohort_registry

    sources = site.root / "sources-b"
    sources.mkdir()
    request = operator_request(monkeypatch)
    form = _supplied("vx")
    preview, refusal = ev.preview_version(form, None, request)
    assert refusal is None, refusal
    answers, held = [], []
    real = cohort_registry.commit_import

    def committing(*args, **kwargs):
        held.append(registry_imports.import_reason(site.registry))
        answers.append(_apply_from_another_request({KEY_SOURCES_DIR: str(sources)}))
        return real(*args, **kwargs)

    monkeypatch.setattr(cohort_registry, "commit_import", committing)
    done, said, label = ev.import_version(preview, form, None, request)

    assert done and label == "vx", said
    assert held == ["a version is being imported into the results registry"], held
    (answer,) = answers
    assert answer.apply.applied and not answer.apply.pending, answer
    assert Path(server_settings.sources_directory().value) == sources
    assert _versions(site.registry) == ["vx"]


def test_an_import_bound_before_an_apply_of_the_registry_is_bound_again(site, monkeypatch):
    """JS-1's other order: the Apply lands after the Import read its inputs and before it holds
    the registry's Apply off. The Apply is answered "applied", so the Import must not write into
    the registry it replaced: the runner finds the Import's reading replaced
    (`TrainingManager.reading_refusal`), the Import is bound again from a new reading, and the
    changed registry is refused as a changed preview's. Nothing is written anywhere."""
    from src.api.services import data_locations
    from src.config.deployment_settings import KEY_REGISTRY

    other = site.root / "registry-b"
    other.mkdir()
    monkeypatch.delenv("SHEPHERD_REGISTRY")
    assert data_locations.save_and_apply({KEY_REGISTRY: str(site.registry)}).apply.applied
    request = operator_request(monkeypatch)
    form = _supplied("vx")
    preview, refusal = ev.preview_version(form, None, request)
    assert refusal is None, refusal
    answers = []
    real = ev._dataset_fingerprint

    def fingerprint(data_dir):
        if not answers:
            answers.append(_apply_from_another_request({KEY_REGISTRY: str(other)}))
        return real(data_dir)

    monkeypatch.setattr(ev, "_dataset_fingerprint", fingerprint)
    done, said, label = ev.import_version(preview, form, None, request)

    (answer,) = answers
    assert answer.apply.applied, answer
    assert not done and label is None
    assert said == ("Refused: the results registry changed since the preview. Preview again. "
                    "Nothing was written."), said
    assert _versions(site.registry) == [] and _versions(other) == []


def test_an_import_whose_every_reading_an_apply_replaced_is_refused_in_its_own_words(
        site, monkeypatch):
    """JS-1's last case (pinned by the R12 recheck's N1, 2026-12-01): every reading of the saved
    settings the Import is bound from is replaced by an Apply before it holds the registry's Apply
    off, here one that changes none of its inputs (a source URL). It is bound again from a new
    reading each time, `READING_ATTEMPTS` in all, and after the last it is refused in its own words
    (`IMPORT_APPLIED_MEANWHILE`): nothing is written, and nothing is left registered as writing
    into the registry (`registry_imports`), so the registry's next Apply waits for nothing. An unrelated Apply on one reading
    only refuses nothing: the next reading imports."""
    from src.api.services import registry_imports
    from src.api.services.training_manager import READING_ATTEMPTS
    from src.config.deployment_settings import KEY_SOURCE_URLS

    request = operator_request(monkeypatch)
    form = _supplied("vx")
    preview, refusal = ev.preview_version(form, None, request)
    assert refusal is None, refusal
    answers = []
    real = ev._dataset_fingerprint

    def apply_a_source_url():
        url = f"https://mirror-{len(answers)}.example/hp.obo"
        answers.append(_apply_from_another_request({KEY_SOURCE_URLS: {"hpo": [url]}}))

    def every_reading(data_dir):
        apply_a_source_url()
        return real(data_dir)

    monkeypatch.setattr(ev, "_dataset_fingerprint", every_reading)
    done, said, label = ev.import_version(preview, form, None, request)

    assert len(answers) == READING_ATTEMPTS and all(a.apply.applied for a in answers), answers
    assert not done and label is None
    assert said == ev.IMPORT_APPLIED_MEANWHILE == (
        "Refused: settings were applied while this import was being prepared. Import again. "
        "Nothing was written."), said
    assert _versions(site.registry) == []
    assert registry_imports.import_reason(site.registry) is None

    answers.clear()

    def first_reading(data_dir):
        if not answers:
            apply_a_source_url()
        return real(data_dir)

    monkeypatch.setattr(ev, "_dataset_fingerprint", first_reading)
    done, said, label = ev.import_version(preview, form, None, request)

    assert len(answers) == 1 and answers[0].apply.applied, answers
    assert done and label == "vx", said
    assert _versions(site.registry) == ["vx"]
    assert registry_imports.import_reason(site.registry) is None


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
    same = ev._on_form_change(preview, ev.SUPPLIED, "demo", ev.INTAKE, "cases.json", None, None,
                              "demo", None, "keep", "v4")
    assert "no longer matches" not in same[0] and same[1]["interactive"] is True
    html, update, note = ev._on_form_change(preview, ev.SUPPLIED, "other", ev.INTAKE,
                                            "cases.json", None, None, "demo", None, "keep", "v4")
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
    answer = refresh.fn("other", None, dsp.WORKSPACES, None, asked, False, request)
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
    model_state = test_refresh.inputs[2]                            # the checkpoint chosen
    checkpoint = next(b for b in test_refresh.outputs
                      if getattr(b, "elem_id", None) == "shep-test-model")

    def kept(out):
        """The checkpoint Test draws and keeps after a hand-off, its select's and its state's."""
        return (out[test_refresh.outputs.index(checkpoint)]["value"],
                out[test_refresh.outputs.index(model_state)])

    out = test_refresh.fn("demo", None, key, None, {"workspace": None, "items": []}, None,
                          handed, request)
    states = out[:5]
    assert states[0]["versions"] and out[5] is None                 # the hand-off is cleared
    version_update = out[6 + 3]
    assert version_update["value"] == "sup-1"
    # IE-2: the checkpoint it had is the one it keeps, drawn in its select and kept as chosen
    # (of the demo's two checkpoints Test never picks one itself: a hand-off that took the
    # key away would leave both empty).
    assert kept(out) == (key, key)
    # "Open in Test ›" hands the workspace too, and no key: on Test's own workspace the
    # checkpoint stays as well.
    opened = ev.test_hand_off(data, "demo", "sup-1", None)
    assert "key" not in opened and opened["workspace"] == "demo"
    again = test_refresh.fn("demo", None, key, None, {"workspace": None, "items": []}, None,
                            opened, request)
    assert kept(again) == (key, key) and again[6 + 3]["value"] == "sup-1"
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


# --------------------------------------------------------------------------- the form's wiring
def _view():
    """The Datasets page built alone (its Evaluation data view's form wired as the page wires
    it), its listeners by name."""
    from src.webui.components import datasets_page as dsp
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        dsp.create_datasets_page(ctx)
    return demo, {fn.name: fn for fn in demo.fns.values()}


def _block(demo, elem_id):
    return next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == elem_id)


def test_the_form_follows_the_workspace_chosen_while_it_is_open(site, monkeypatch):
    """IE-1: with the form open, another workspace chosen (the Workspace select, a row of
    Workspaces, a hand-off: every writer of the shared selection) left the form's
    workspace-dependent choices as they were. A KG edge set kept the old workspace's Run and
    Checkpoint listing, enabled, and its "Train a base first" line unsaid; Preview then
    resolved that listing's (arch, run, file) under the new workspace; the filled label
    stayed the old workspace's. The selection's change now draws the form for the new
    workspace as a kind's choice does (`_on_form_workspace`): its own listing (none here:
    the Checkpoint field and Preview dimmed, each with its need line, E6), its own label;
    a label the reader typed stays, and nothing is read while the form is closed."""
    from src.api.services import server_lists
    from src.webui.components import datasets_page as dsp

    shutil.copytree(site.demo, site.ws / "plain", ignore=shutil.ignore_patterns("runs"))
    request = operator_request(monkeypatch)
    data = dsp.read_datasets()
    models, *fields, label, filled = ev._on_kind(data, "demo", ev.KG_EDGES, ev.INTAKE, {}, None,
                                                 "", None, request)
    checkpoint, why, preview, preview_why = fields[5], fields[6], fields[10], fields[11]
    assert models["items"] and checkpoint["choices"] and checkpoint["interactive"] is True
    assert why["value"] == "" and preview["interactive"] is True and preview_why["value"] == ""
    assert label["value"] == filled == "demo-test"
    # Another workspace chosen with the form open: its listing, its need lines, its label.
    models, *fields, label, filled = ev._on_form_workspace(
        data, "plain", ev.KG_EDGES, ev.INTAKE, {}, "test", filled, filled, True, request)
    checkpoint, why, preview, preview_why = fields[5], fields[6], fields[10], fields[11]
    assert models == {"items": [], "problem": None}
    assert checkpoint["choices"] == [] and checkpoint["interactive"] is False
    assert ev.NO_CHECKPOINT in why["value"]
    assert preview["interactive"] is False and ev.NO_CHECKPOINT_TO_PREVIEW in preview_why["value"]
    assert label["value"] == filled == "plain-test"
    # So Preview resolves this workspace's listing: demo's checkpoint key is not in it.
    form = ev.ImportForm(ev.KG_EDGES, "plain", checkpoint=site.base_key, role="test",
                         label=filled)
    preview_, refusal = ev.preview_version(form, models, request)
    assert preview_ is None and "Choose a checkpoint of this workspace." in refusal
    # A label the reader typed stays; back on demo its checkpoints are listed again.
    models, *fields, label, kept = ev._on_form_workspace(
        data, "demo", ev.KG_EDGES, ev.INTAKE, {}, "test", "mine", filled, True, request)
    assert models["items"] and fields[5]["interactive"] is True
    assert label == gr.update() and kept == filled
    # A generated split's roles are the workspace's own (`generated_roles`).
    _models, *fields, label, filled = ev._on_form_workspace(
        data, "plain", ev.GENERATED, ev.INTAKE, {}, None, "", None, True, request)
    assert fields[8]["choices"] == ["train", "val"] and label["value"] == "plain-val"
    # Closed, the form reads nothing and draws nothing.
    monkeypatch.setattr(server_lists, "list_checkpoints",
                        lambda *a, **k: pytest.fail("a closed form listed checkpoints"))
    closed = ev._on_form_workspace(data, "plain", ev.KG_EDGES, ev.INTAKE, {}, "test", "", None,
                                   False, request)
    assert closed == [gr.update()] * len(closed) and len(closed) == ev._KIND_FIELDS
    # Wired to the shared selection itself, so every writer of it is followed.
    demo, fns = _view()
    follow = fns["_on_form_workspace"]
    selected = follow.inputs[1]
    assert (selected._id, "change") in follow.targets
    assert _block(demo, ev.CHECKPOINT_ID) in follow.outputs
    assert _block(demo, "shep-ds-ev-label") in follow.outputs
    assert {fns["_select"].outputs[0], fns["_pick_workspace"].outputs[0],
            fns["_refresh"].outputs[1]} == {selected}
    # A preview is compared with the form after that redraw, never beside it: beside it, the
    # form's old checkpoint was sent against the new workspace's listing and refused by the
    # select ("not in the list of choices", seen in the real app).
    assert [fn.name for fn in demo.fns.values() if fn.trigger_after == follow._id] == [
        "_on_form_change"]
    assert [fn.name for fn in demo.fns.values() if (selected._id, "change") in fn.targets
            and _block(demo, ev.CHECKPOINT_ID) in fn.inputs] == []


def test_a_field_edited_while_preview_runs_is_said_against_the_preview(site, monkeypatch):
    """IE-3: Preview's answer drew its preview as current and Import enabled, though a field
    was edited while it ran (G9 keeps a KG edge set's preview inside the request); Import
    then refused on the server, against E5. Once drawn, the preview is compared with the
    form as it is then (`_on_form_change`, a step after Preview's), so the edit is said by
    ▲ and Import waits for a new preview."""
    demo, fns = _view()
    preview_fn = fns["_on_preview"]
    after = [fn for fn in demo.fns.values() if fn.trigger_after == preview_fn._id]
    assert [fn.name for fn in after] == ["_on_form_change"], [fn.name for fn in after]
    (compare,) = after
    assert compare.inputs[0] in preview_fn.outputs                 # the preview just drawn
    assert compare.inputs[1:] == preview_fn.inputs[1:]             # the form as it is now
    assert compare.outputs == preview_fn.outputs[1:]               # its ▲, Import and its line
    # What that step draws for a label edited while the preview ran.
    preview, _ = ev.preview_version(_supplied("v5"), None, operator_request(monkeypatch))
    html, update, note = compare.fn(preview, ev.SUPPLIED, "demo", ev.INTAKE, "cases.json", None,
                                    None, "demo", None, "keep", "v5-edited")
    assert "This preview no longer matches the form: the version label changed" in html
    assert update["interactive"] is False and ev.PREVIEW_AGAIN in note


def test_without_a_version_to_choose_no_control_waits_for_one(site, monkeypatch):
    """IE-6 (E1, R-WHY): with no results registry, Open in Test › stood dimmed with "Choose
    a version in the list first.", a need the reader cannot meet (its cause is the registry
    setting, whose notice the list says), and an empty, dimmed Workspace select stood with
    nothing beside it. As the CP0 mockup E1 draws it: the notice alone, and Import version…
    dimmed with its phrase; the details' footer stands while the list holds a version to
    choose, the Workspace select while no setting empties the list."""
    from src.webui.components import datasets_page as dsp

    demo, fns = _view()
    refresh = fns["_refresh"]
    ws_row = refresh.outputs[refresh.outputs.index(_block(demo, "shep-ds-ev-workspace")) - 1]
    test_ft = refresh.outputs[refresh.outputs.index(_block(demo, ev.TEST_ID)) - 1]
    assert ws_row.elem_classes == ["shep-ds-evws"] and test_ft.elem_classes == ["shep-panel-ft"]
    request = operator_request(monkeypatch)

    def drawn():
        out = refresh.fn(None, None, dsp.EVALUATION, None, None, False, request)
        return (out[refresh.outputs.index(ws_row)]["visible"],
                out[refresh.outputs.index(test_ft)]["visible"], out)

    # A registry with no version mapped against demo's graph yet: the select, no footer.
    assert drawn()[:2] == (True, False)
    _import(_supplied("sup-1"), monkeypatch)
    assert drawn()[:2] == (True, True)                              # a version to choose
    monkeypatch.delenv("SHEPHERD_REGISTRY")
    ws_shown, test_shown, out = drawn()
    assert (ws_shown, test_shown) == (False, False)
    why = out[refresh.outputs.index(_block(demo, "shep-ds-ev-open-why"))]
    assert "Needs a results registry" in why
    line = out[refresh.outputs.index(_block(demo, "shep-ds-ev-line"))]
    assert line.count('data-notice="registry"') == 1
    assert ev.view_controls({"rows": [], "notice": {"key": "workspaces_root"}}, None) == {
        "workspace": False, "test": False}


def test_a_kg_edge_set_with_no_checkpoint_dims_preview_with_its_need(site, monkeypatch):
    """IE-7 (E6: only the Checkpoint field and Preview are dimmed): with no trained base in
    the workspace, a KG edge set dimmed only the Run and Checkpoint selects; Preview stayed
    usable and refused when pressed ("Choose a checkpoint of this workspace."). Now Preview
    is dimmed too, its need line under it (R-WHY), and the other kinds never are."""
    from src.webui.components import datasets_page as dsp

    shutil.copytree(site.demo, site.ws / "plain", ignore=shutil.ignore_patterns("runs"))
    request = operator_request(monkeypatch)
    data = dsp.read_datasets()
    _models, *fields, _label, _filled = ev._on_kind(data, "plain", ev.KG_EDGES, ev.INTAKE, {},
                                                    None, "", None, request)
    preview, why = fields[10], fields[11]
    assert preview["interactive"] is False
    assert why["value"] == r.marked_line("neutral", ev.NO_CHECKPOINT_TO_PREVIEW)
    assert ev.NO_CHECKPOINT_TO_PREVIEW == "No checkpoint to take the edges from."
    for kind in (ev.SUPPLIED, ev.GENERATED):
        _models, *fields, _label, _filled = ev._on_kind(data, "plain", kind, ev.INTAKE, {}, None,
                                                        "", None, request)
        assert fields[10]["interactive"] is True and fields[11]["value"] == "", kind
    # Drawn under Preview, in the form's column: the walk's ``disabled-reason`` reads it there.
    demo, _fns = _view()
    column = _block(demo, "shep-ds-ev-fields")
    kids = [b.elem_id for b in column.children if getattr(b, "elem_id", None)]
    assert kids.index("shep-ds-ev-preview-why") == kids.index("shep-ds-ev-preview") + 1


def test_the_pieces_test_and_evaluation_data_share_have_one_source():
    """IE-10: `said` was copied verbatim into this module from Test's, `_access` was defined
    here and never called, and the style of the shared version rendering
    (`renderers.version_counts_html`) was copied into both pages' sheets. Each now has one
    source: Test takes `said` from here (as it takes `case_free`), the dead helper is gone,
    and both sheets draw the units' style from its renderer (`renderers.version_units_css`)."""
    from src.webui.components import test_page as tp

    assert tp.said is ev.said and not hasattr(ev, "_access")
    for sheet, scope in ((tp.PAGE_CSS, tp._PAGE), (ev.PAGE_CSS, ev._PAGE)):
        assert r.version_units_css(scope) in sheet
        assert sheet.count(".shep-version-units {") == 1
    assert "selection, preview and" not in (tp.__doc__ or "")


# --------------------------------------------------------------------------- a case file sent from this computer
def _sent(data: bytes, name: str = "cases.json"):
    """`data` sent as a case file through the real receiver (`tests.fixtures.uploads`)."""
    from tests.fixtures.uploads import send

    return send("cases", name, data)


def _from_computer(staged, label="sent-1", role="demo", workspace="demo"):
    return ev.ImportForm(ev.SUPPLIED, workspace, source=staged.upload_id, role=role,
                         policy="keep", label=label, origin=ev.UPLOAD)


def test_a_case_file_sent_from_this_computer_imports_as_the_command_line_would(
        site, monkeypatch, tmp_path):
    """A15, the browser file: a case file sent through the receiver, then the flow's own
    Preview and Import, lands in the registry byte for byte as the command line's flow
    writes the same bytes under the same file name (G3: the receiver keeps the user's file
    name as the source's), is read by Test with its one identity, and the sent file is
    removed once the registry holds its own copy. Fails at f5f7f28: there is no receiver
    and no browser path for a supplied cohort."""
    from src.evaluation import cohort_registry as cr
    from src.webui.components import test_page as tp
    from tests.fixtures.registered_cohort import IMPORTED_AT

    monkeypatch.setattr(cr, "commit_import", functools.partial(cr.commit_import, now=IMPORTED_AT))
    data = (site.intake / "cases.json").read_bytes()
    staged = _sent(data)
    preview, _said, label = _import(_from_computer(staged), monkeypatch)
    assert preview["binding"]["source"] == f"sent {staged.upload_id}"
    assert preview["source"]["filename"] == "cases.json"
    other = tmp_path / "other-registry"
    other.mkdir()
    plan = cr.prepare_import(other, site.demo, site.intake / "cases.json", "sent-1", "demo",
                             "keep")
    cr.commit_import(plan, other, plan.preview_id)
    assert _tree(site.registry / "versions" / "sent-1") == _tree(other / "versions" / "sent-1")
    assert _tree(site.registry / "sources") == _tree(other / "sources")
    assert not staged.path.exists() and list((site.registry / ".incoming").iterdir()) == []
    page = tp.read_page(operator_request(monkeypatch))
    assert r.is_digest(tp.find(page["versions"], "label", label)["manifest_sha256"])


def test_a_version_is_unchanged_by_a_later_upload_of_other_bytes_of_one_name(site, monkeypatch):
    """A16: a version imported from a sent file keeps its files and its manifest digest after
    another file of the same name, with other bytes, is sent and imported."""
    from src.api.services.server_lists import list_cohort_versions

    cases = json.loads((site.intake / "cases.json").read_text())
    _import(_from_computer(_sent(json.dumps(cases).encode()), label="first"), monkeypatch)
    before = _tree(site.registry / "versions" / "first")
    digest = {i.label: i.manifest_sha256 for i in list_cohort_versions().items}["first"]
    cases["cases"] = cases["cases"][:-2]
    _import(_from_computer(_sent(json.dumps(cases).encode()), label="second"), monkeypatch)
    assert _tree(site.registry / "versions" / "first") == before
    listed = {i.label: i.manifest_sha256 for i in list_cohort_versions().items}
    assert listed["first"] == digest and listed["second"] != digest


@pytest.mark.parametrize("change", ["registry", "another file"])
def test_import_refuses_a_sent_file_whose_registry_or_identity_changed(site, monkeypatch,
                                                                       tmp_path, change):
    """A16 (G2) for a sent file: its upload id is in the preview's binding, and the receiver
    binds the id to the registry it was sent into. Another file sent after the preview is
    another source, refused as one; a registry changed after the preview refuses the
    Import with the receiver's words, discards the sent file, and writes nothing in
    either registry."""
    request = operator_request(monkeypatch)
    staged = _sent((site.intake / "cases.json").read_bytes())
    form = _from_computer(staged)
    preview, refusal = ev.preview_version(form, None, request)
    assert refusal is None, refusal
    elsewhere = tmp_path / "elsewhere-registry"
    elsewhere.mkdir()
    if change == "registry":
        monkeypatch.setenv("SHEPHERD_REGISTRY", str(elsewhere))
        done, said, _ = ev.import_version(preview, form, None, request)
        assert said == ("Refused: The results registry changed after this file was sent. Send "
                        "it again. Nothing was written.")
        assert not staged.path.exists()
    else:
        again = _sent((site.intake / "cases.json").read_bytes())
        done, said, _ = ev.import_version(preview, _from_computer(again), None, request)
        assert said.startswith("Refused: the case file changed since the preview.")
    assert done is False
    assert {k: v for k, v in _tree(site.registry).items() if ".incoming" not in k} == {}
    assert _tree(elsewhere) == {}


def test_the_form_takes_the_sent_file_from_its_receiver_and_removes_it_when_done(site,
                                                                                 monkeypatch):
    """The control's answer is only an upload id (`file_intake.sent_id`): D8 is asked again,
    and the name and size the form shows are the receiver's for that id. A second file
    takes the first one's place, which is removed; the form's Close removes the last. A
    read-only request is refused and nothing is taken or removed."""
    from types import SimpleNamespace

    def click(upload_id):
        return SimpleNamespace(_data={"sent": {"upload_id": upload_id, "name": "forged.json",
                                               "size_bytes": 1}})

    first = _sent(b'{"format": "shepherd-cases/1", "cases": []}', name="mine.json")
    refused = ev._on_sent(None, click(first.upload_id), _readonly())
    assert refused[0] == gr.update() and "Operator controls only" not in refused[1]["value"]
    assert "Refused" in refused[1]["value"] and first.path.exists()
    request = operator_request(monkeypatch)
    held, view = ev._on_sent(None, click(first.upload_id), request)
    assert held == {"upload_id": first.upload_id, "name": "mine.json",
                    "size_bytes": first.size_bytes}
    assert f"mine.json sent, {first.size_bytes} bytes." in view["value"]
    assert "forged" not in view["value"]
    second = _sent(b'{"format": "shepherd-cases/1", "cases": [1]}', name="other.json")
    held, view = ev._on_sent(held, click(second.upload_id), request)
    assert held["upload_id"] == second.upload_id and not first.path.exists()
    assert ev._on_sent(held, click("up-" + "0" * 32), request)[0] is None
    assert not second.path.exists(), "a refused answer leaves the form with no sent file"
    third = _sent(b"{}", name="third.json")
    held, _view = ev._on_sent(None, click(third.upload_id), request)
    closed = ev._on_close(held, request)
    assert closed[0] is False and closed[-1] is None and not third.path.exists()


def test_the_case_files_limit_is_said_before_a_file_is_chosen(site, monkeypatch):
    """T02.3: "Case file from" offers the import folder and this computer; this computer's
    control says how large a case file may be ("Up to 64 MB.", the receiver's limit in the
    page's size words) before a file is chosen, and the form's opening draws it afresh."""
    from src.api.services.uploads import UPLOAD_LIMITS

    assert UPLOAD_LIMITS["cases"] == 64 * 10 ** 6
    demo, fns = _view()
    view = _block(demo, ev.SEND_ID)
    assert "Up to 64 MB." in view.value and "sent" not in r.e(view.value).lower().split("up to")[0]
    assert _block(demo, ev.SEND_CHOOSE_ID).value == "Choose a file…"
    origin = _block(demo, "shep-ds-ev-origin")
    assert [c[1] for c in origin.choices] == [ev.INTAKE, ev.UPLOAD]
    assert [c[0] for c in origin.choices] == ["Import folder", "This computer"]
    opened = ev._on_import_open({"rows": []}, "demo", None, operator_request(monkeypatch))
    assert len(opened) == ev._OPEN_OUTPUTS
    assert "Up to 64 MB." in opened[-2]["value"] and opened[-3] is None


def test_case_file_from_shows_one_source_at_a_time(site):
    """The import folder's select and its note, or this computer's control: never both, and
    neither for a kind that takes no case file."""
    select, note, sent = ev._on_origin(ev.SUPPLIED, ev.UPLOAD, {})
    assert (select["visible"], note["visible"], sent["visible"]) == (False, False, True)
    select, note, sent = ev._on_origin(ev.SUPPLIED, ev.INTAKE, {"items": []})
    assert (select["visible"], note["visible"], sent["visible"]) == (True, True, False)
    for kind in (ev.GENERATED, ev.KG_EDGES):
        assert [u["visible"] for u in ev._on_origin(kind, ev.UPLOAD, {})] == [False] * 3


def test_a_file_reaches_the_server_only_through_the_receiver():
    """Only the controlled receiver, never Gradio's upload (N01, §2.3): the Datasets page
    holds no Gradio file control, and the one control that sends a file posts to the
    receiver's route, relative to the dashboard's mount. Its script draws a file's name as
    text, never as HTML."""
    from src.api.main import DASHBOARD_PATH
    from src.webui.components import file_intake as fi

    demo, _fns = _view()
    kinds = {type(b).__name__ for b in demo.blocks.values()}
    assert not kinds & {"File", "UploadButton", "Files"}
    assert 'data-url="../api/v1/uploads/cases"' in fi.view_html("cases")
    assert DASHBOARD_PATH.count("/") == 1, "the route is one segment above the mount"
    assert "innerHTML" not in fi._VIEW_JS and "insertAdjacentHTML" not in fi._VIEW_JS


def test_the_controls_size_words_are_the_pages(tmp_path):
    """The script says a file's size by the page's one rule (`renderers.size_words`): the
    same words for the same sizes."""
    import re as re_
    import shutil as sh
    import subprocess

    from src.webui.components import file_intake as fi

    node = sh.which("node") or "/opt/node22/bin/node"
    if not Path(node).exists():
        pytest.skip("Node is not installed")
    words = re_.search(r"function words\(n\) \{.*?\n  \}\n", fi._VIEW_JS, re_.S).group(0)
    sizes = [0, 1, 2, 999, 1000, 1499, 1500, 2250, 99949, 99950, 99999, 100000, 100500, 999999,
             1000000, 1250000, 1750000, 3450000, 44000000, 64000000, 99950000, 250000000,
             999999999, 10 ** 9, 1234567890]
    script = tmp_path / "words.js"
    script.write_text(words + f"console.log(JSON.stringify({sizes}.map(words)));")
    said = json.loads(subprocess.run([node, str(script)], capture_output=True, text=True,
                                     check=True, timeout=60).stdout)
    assert said == [r.size_words(n) for n in sizes]


#: The control's view and script (`file_intake`) on a page of their own in a real browser, with
#: a stand-in for the browser's ``XMLHttpRequest`` that reports progress every 50 ms (as Chromium
#: does) and answers as `window.answer` says: never (null), a status with a JSON body, or a
#: connection that ends. `empty.html` holds no file; `held.html` holds cohort-A.json (the server's
#: line, `view_html(sent=…)`). It reports, for a pointer press held 150 ms on Cancel sending, for
#: the keyboard, for the live region while bytes flow, and for each way a second file can fail
#: beside the held one, what the page then says.
_INTAKE_JS = r"""
const { chromium } = require('playwright');
const fs = require('fs');
const [dir] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1280, height: 720 } })).newPage();
  const big = dir + '/big.json', dotted = dir + '/.cohort-B.json', empty = dir + '/empty.json';
  fs.writeFileSync(big, Buffer.alloc(2 * 1000 * 1000, 0x61));
  fs.writeFileSync(dotted, '{"x": 1}');
  fs.writeFileSync(empty, '');
  // The control's text as read: a line per line drawn, a mark's no-break space as a space.
  const text = () => document.querySelector('.shep-intake').innerText.replace(/\n+/g, '\n').replace(/\u00a0/g, ' ').trim();
  const state = () => page.evaluate(text);
  async function start(which, file, answer) {
    await page.goto('file://' + dir + '/' + which + '.html');
    await page.evaluate((a) => { window.answer = a; }, answer);
    await page.setInputFiles('.shep-intake-input', file);
  }
  async function sending(which) {
    await start(which, big, null);
    await page.waitForSelector('[data-act="cancel"]');
    await page.waitForTimeout(300);
  }
  const out = {};
  // A press held 150 ms on Cancel sending (three progress events while it is down).
  await sending('empty');
  await page.evaluate(() => { window.first = document.querySelector('[data-act="cancel"]'); });
  const box = await page.locator('[data-act="cancel"]').boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down(); await page.waitForTimeout(150);
  const same = await page.evaluate(() => window.first === document.querySelector('[data-act="cancel"]'));
  await page.mouse.up(); await page.waitForTimeout(100);
  out.press = { aborted: await page.evaluate(() => window.aborted), same, said: await state() };
  // The keyboard: Cancel sending focused, six progress events, then Enter.
  await sending('empty');
  await page.locator('[data-act="cancel"]').focus();
  await page.waitForTimeout(300);
  const kept = await page.evaluate(() => document.activeElement === document.querySelector('[data-act="cancel"]'));
  await page.keyboard.press('Enter'); await page.waitForTimeout(100);
  out.keys = { kept, aborted: await page.evaluate(() => window.aborted),
               focus: await page.evaluate(() => document.activeElement.id || document.activeElement.tagName) };
  // The live region while bytes flow: what changes in it, against what the bar says.
  await sending('empty');
  out.live = await page.evaluate(() => new Promise((resolve) => {
    const live = document.querySelector('[aria-live]'), bar = document.querySelector('[role="progressbar"]');
    const text = () => document.querySelector('.shep-intake').innerText.replace(/\n+/g, '\n').replace(/\u00a0/g, ' ').trim();
    const before = bar.getAttribute('aria-valuenow'), said = text();
    let changes = 0;
    new MutationObserver((m) => { changes += m.length; }).observe(live, { subtree: true, childList: true, characterData: true });
    setTimeout(() => resolve({ changes, bar: [before, document.querySelector('[role="progressbar"]').getAttribute('aria-valuenow')],
                               figures: [said, text()] }), 500);
  }));
  // A second file that fails, each way, beside the file the form holds.
  const refusal = "'.cohort-B.json' is not a plain file name: it starts with a dot. Nothing was written.";
  out.held = {};
  await start('held', dotted, { after: 2, status: 400, body: { error: refusal } });
  await page.waitForFunction(() => /✕/.test(document.querySelector('.shep-intake').innerText));
  out.held.refused = await state();
  await start('held', dotted, { after: 2, error: true });
  await page.waitForFunction(() => /✕/.test(document.querySelector('.shep-intake').innerText));
  out.held.ended = await state();
  await sending('held');
  out.held.sending = await state();
  await page.locator('[data-act="cancel"]').click(); await page.waitForTimeout(100);
  out.held.cancelled = await state();
  await start('held', empty, null);
  out.held.empty = await state();
  await page.goto('file://' + dir + '/held.html');
  await page.evaluate(() => document.querySelector('.shep-intake').setAttribute('data-limit', '1000'));
  await page.setInputFiles('.shep-intake-input', big);
  out.held.over = await state();
  out.triggered = await page.evaluate(() => window.triggered.length);
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""

#: The stand-in for the browser's request (`_INTAKE_JS`).
_STAND_IN_XHR = r"""
window.aborted = 0; window.triggered = []; window.answer = null;
var element = document.getElementById('host');
function trigger(name, data) { window.triggered.push([name, data]); }
function StandIn() { this.upload = {}; this.status = 0; this.responseText = ''; }
StandIn.prototype.open = function () {};
StandIn.prototype.setRequestHeader = function () {};
StandIn.prototype.send = function (file) {
  var self = this, done = 0, ticks = 0;
  self.timer = setInterval(function () {
    ticks += 1; done = Math.min(file.size, done + Math.ceil(file.size / 2000));
    self.upload.onprogress({loaded: done, total: file.size});
    var a = window.answer;
    if (a && ticks >= a.after) {
      clearInterval(self.timer);
      if (a.error) { self.onerror.call(self); return; }
      self.status = a.status; self.responseText = JSON.stringify(a.body); self.onload.call(self);
    }
  }, 50);
};
StandIn.prototype.abort = function () {
  clearInterval(this.timer); window.aborted += 1; if (this.onabort) { this.onabort.call(this); }
};
window.XMLHttpRequest = StandIn;
"""


def test_cancel_sending_works_while_bytes_flow_and_a_failed_send_keeps_the_held_file(tmp_path):
    """The control in a real browser (skipped without Node and Playwright), progress every
    50 ms: **Cancel sending** answers a press held 150 ms and the keyboard, its node kept
    while bytes flow (the phase B review's B-R1); the live region says "Sending <name>" once
    and never the changing figures, which the bar says; the focus a send's end takes from
    Cancel sending goes to Choose a file…. **A second file that fails** (the receiver's
    refusal, a connection that ends, Cancel sending, an empty file, one over the limit)
    leaves the file the form holds said beside it, never hidden (B-R2). Fails before: every
    progress event drew the line afresh, so a press or the focus met a new node and nothing
    was cancelled, and the live region changed with each event; any failure cleared the
    held file's line, though the form went on using that file."""
    from src.webui.components import file_intake as fi
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    held = {"name": "cohort-A.json", "size_bytes": 1_200_000}
    for name, view in (("empty", fi.view_html("cases", choose="ch")),
                       ("held", fi.view_html("cases", sent=held, choose="ch"))):
        (tmp_path / f"{name}.html").write_text(
            f'<!doctype html><html><head><meta charset="utf-8"><style>{fi.CSS}</style></head>'
            f'<body><div class="gradio-container"><button id="ch">{fi.CHOOSE}</button>'
            f'<div id="host">{view}</div></div><script>{_STAND_IN_XHR}{fi._VIEW_JS}</script>'
            '</body></html>', encoding="utf-8")
    seen = run_node(_INTAKE_JS, tmp_path, str(tmp_path))
    assert seen["press"]["same"] and seen["press"]["aborted"] == 1, seen["press"]
    assert "Sending big.json was cancelled. Nothing was kept." in seen["press"]["said"]
    assert seen["keys"] == {"kept": True, "aborted": 1, "focus": "ch"}, seen["keys"]
    live = seen["live"]
    assert live["changes"] == 0, live
    assert live["bar"][0] != live["bar"][1] and live["figures"][0] != live["figures"][1], live
    assert "Sending big.json\n" in live["figures"][0] and " of 2 MB" in live["figures"][0], live
    said = seen["held"]
    for how, words in (("refused", "it starts with a dot. Nothing was written."),
                       ("ended", "The connection to the server ended while .cohort-B.json was sent."),
                       ("sending", "Sending big.json"),
                       ("cancelled", "Sending big.json was cancelled. Nothing was kept."),
                       ("empty", "empty.json is empty. Nothing was sent."),
                       ("over", "big.json is 2 MB, over the 64 MB a file of this kind may be.")):
        assert said[how].startswith("Up to 64 MB.\n● cohort-A.json sent, 1.2 MB.\n"), (how, said)
        assert words in said[how], (how, said)
    assert seen["triggered"] == 0


def test_a_refusal_is_said_under_the_file_the_form_holds():
    """B-R2 on the server's side: the control's view says the file the form holds and, under
    it, a refusal (`file_intake.view_html`), and the form's handler refused by D8 keeps the
    held file said, since the form keeps using it. Fails before: a refusal took the held
    file's place in the view, though the form's state still held that file."""
    from src.webui.components import file_intake as fi

    held = {"upload_id": "up-" + "a" * 32, "name": "cohort-A.json", "size_bytes": 1_200_000}
    view = fi.view_html("cases", sent=held, refused="Refused: the folder changed.")
    assert 0 <= view.index("cohort-A.json sent, 1.2 MB.") < view.index("Refused: the folder changed.")
    assert view.count("shep-intake-held") == 1
    click = SimpleNamespace(_data={"sent": {"upload_id": "up-" + "b" * 32}})
    kept, view = ev._on_sent(held, click, _readonly())
    assert kept == gr.update()
    assert 0 <= view["value"].index("cohort-A.json sent, 1.2 MB.") < view["value"].index("Refused: ")
