"""
Research › Prepare › Fine-tune (K6 decisions 2, 9, 11).
======================================================
`src/webui/components/finetune_page.py`. What these pin:

- **the parents are listed bases only**: never a task model, a file without a
  model spec or a refused record; listing is an operator control;
- **the checkpoint and task options follow the skill §8** (unique, at most
  40 characters, one separator), the tasks' carrying their readiness, why not
  under them; the Run options are the identity label the Training page's
  Continue drawer shares (`renderers.run_words`: the name or start time
  first, then the architecture and time, one separator), unique;
- **Start** sends the base's listed digest, the dataset fingerprint shown, the
  tasks in `TASKS` order and the settings the operator touched, whatever their
  value (decision S2), through the server's lists (never a client path); a
  refusal is the runner's sentence, beside Start with the shared mark of a
  refusal, escaped;
- **the settings** (ops-wiring round, B2): what every chosen task's run takes
  (`run_plan.new_run_settings`), the base's split seed and model never a field
  but facts of its summary; a task's own settings only with one task, from its
  reference; the hop list for any task set, its note the start's own check
  against the base's encoder;
- **the job card**: each child's status as colour (the ``--shep-status-*``
  tokens), shape and word; everything escaped; products for an operator only,
  once the child ended, the best save by the selection its files record (the
  recorded monitor in its recorded direction, named under it; never a file
  name), ties shared; its own words once the Fine-tune status is cleared;
- **Start and Stop** are decided as the Training run bar's are (D8, a job
  running or stopping, the GPU slot);
- **the page contract**: its own Dataset select (starting from Training's,
  never writing it), the slow timer without the queue doing nothing on
  another page, ``ft_*`` ids, help titles equal to labels.

Module: tests/unit/test_webui_finetune_page.py
"""
from __future__ import annotations

import json
import re
import shutil

import pytest

gr = pytest.importorskip("gradio")

from src.webui import shell  # noqa: E402
from src.webui.components import finetune_page as fp  # noqa: E402
from src.webui.components import model_list as ml  # noqa: E402
from src.webui.components import renderers as r  # noqa: E402
from src.webui.components import training_console as tc  # noqa: E402


def _words_of(markup: str) -> str:
    """A line's words as escaped HTML, its units' markup aside (`renderers.bound_html`
    keeps a count and its unit, or a short parenthesis, one piece)."""
    return re.sub(r'<span class="shep-unit">([^<]*)</span>', r"\1", markup)
from tests.fixtures.operator_access import gradio_request, operator_mode  # noqa: E402

TAG = "<img src=x onerror=alert(1)>"
BASE_RUN = "20261001-000000_base_aaaaaa"
OLD_BASE_RUN = "20260901-000000_old_bbbbbb"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from tests.fixtures.registered_cohort import write_demo_workspace

    return write_demo_workspace(tmp_path_factory.mktemp("finetune") / "demo")


@pytest.fixture
def root(built, tmp_path, monkeypatch):
    """A workspaces root listing ``demo``, whose runs hold two bases, a task
    model, a file without a model spec and a refused file."""
    from tests.unit.test_task_first_selection import GNN_PAYLOAD, _put, _record_payload

    root = tmp_path / "root"
    shutil.copytree(built, root / "demo")
    ws = root / "demo"
    _put(ws, "gatv2", BASE_RUN, _record_payload(logs={"val_lp_accuracy": 0.81}), 300)
    _put(ws, "gatv2", BASE_RUN, _record_payload(logs={"val_lp_accuracy": 0.83}), 290,
         name="model-03-0.8300.pt")
    _put(ws, "gatv2", OLD_BASE_RUN, _record_payload(), 100)
    _put(ws, "gatv2", "20261002-000000_disease_cccccc", _record_payload("disease"), 400)
    _put(ws, "hgt", "20261003-000000_hist_dddddd", GNN_PAYLOAD, 500)
    torn = ws / "runs" / "gatv2" / "20261004-000000_torn_eeeeee" / "checkpoints" / "last.pt"
    torn.parent.mkdir(parents=True)
    torn.write_text("not a checkpoint")
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    return root


@pytest.fixture
def operator(monkeypatch):
    operator_mode(monkeypatch)
    return gradio_request()


READ_ONLY = gradio_request()  # without mode M1, D8 refuses every request


def _page():
    with gr.Blocks() as demo:
        ctx = shell.standalone_context(demo)
        fp.create_finetune_page(ctx)
    return demo, ctx, {getattr(b, "elem_id", None): b for b in demo.blocks.values()}


def _option_rules(labels):
    """Options unique (the gate's); their length and separators copy review (LR-S O1, LR1f)."""
    from tests.fixtures.review import review_options

    assert len(set(labels)) == len(labels), labels
    review_options("test_webui_finetune_page._option_rules", labels, r.OPTION_CHARS)


# --------------------------------------------------------------------------- the parents
def test_only_listed_bases_are_offered_as_parents(root, operator):
    parents, runs, checkpoints, note, refresh = fp._on_finetune_bases(operator, {"name": "demo"},
                                                                      None)
    assert refresh == gr.update(value="Refresh", interactive=True)      # no lock while allowed
    assert set(parents) == {f"gatv2/{BASE_RUN}/last.pt", f"gatv2/{BASE_RUN}/model-03-0.8300.pt",
                            f"gatv2/{OLD_BASE_RUN}/last.pt"}
    assert all(item["learning_stage"] == "base" for item in parents.values())
    assert runs["value"] == f"gatv2/{BASE_RUN}" and checkpoints["value"] == (
        f"gatv2/{BASE_RUN}/last.pt")
    # A list that holds bases says nothing of its own under the selects: its count is a fact of
    # the chosen base's Details (D3/D8, `listed_words`), never a line to read past.
    assert note == "" and fp.listed_words(parents) == "3 base checkpoints in 2 runs, latest first"
    # Each select checked on its own: the Run options are the identity label
    # (`renderers.run_words`, shared with the Continue drawer), unique; the
    # checkpoint options follow §8; each value is the listing's key.
    run_labels = [label for label, _key in runs["choices"]]
    assert run_labels == ["base · GATv2 2026-10-01 00:00", "old · GATv2 2026-09-01 00:00"]
    _option_rules(run_labels)
    assert [key for _label, key in runs["choices"]] == [f"gatv2/{BASE_RUN}",
                                                       f"gatv2/{OLD_BASE_RUN}"]
    _option_rules([label for label, _key in checkpoints["choices"]])
    assert [key for _label, key in checkpoints["choices"]] == [
        f"gatv2/{BASE_RUN}/last.pt", f"gatv2/{BASE_RUN}/model-03-0.8300.pt"]
    # A choice kept by key stays chosen.
    kept = fp._on_finetune_bases(operator, {"name": "demo"}, f"gatv2/{OLD_BASE_RUN}/last.pt")
    assert kept[1]["value"] == f"gatv2/{OLD_BASE_RUN}" and kept[2]["value"] == (
        f"gatv2/{OLD_BASE_RUN}/last.pt")


def test_listing_the_bases_is_an_operator_control(root, monkeypatch):
    from src.api.services import server_lists

    monkeypatch.setattr(server_lists, "list_checkpoints",
                        lambda *a, **k: pytest.fail("a refused request listed checkpoints"))
    parents, runs, checkpoints, note, refresh = fp._on_finetune_bases(READ_ONLY, {"name": "demo"},
                                                                      None)
    assert parents == {} and runs == checkpoints == gr.update(choices=[], value=None)
    # The one gated-button rule (the closing browser check: Refresh stayed
    # enabled, with no lock, for a read-only request): disabled, the lock, and
    # "Operator controls only" (R-WHY's d8 phrase) beside it, as Start's reason line says it.
    from src.webui.components.chips import LOCK, operator_only
    from src.webui.operator_access import operator_access

    assert refresh == gr.update(value=f"{LOCK} Refresh", interactive=False)
    # Said once after Run, Checkpoint and Refresh, naming the three (the owner's answer 1 (b)).
    assert operator_only(operator_access(READ_ONLY).condition, control=fp.PARENT_IDS) in note
    assert "listing the bases opens them" in note


def test_an_empty_list_says_why(root, operator):
    # A listed dataset not chosen: the line asks for one. None listed: the identity line says
    # why, and this line says nothing (each cause once on a screen). No workspaces folder: the
    # setup notice says it once, above, and the empty Run and Checkpoint say their relation to it
    # (the sweep's L7 check, C7: two empty boxes that said nothing, as Test's did before SW-LK10),
    # never the notice again.
    listed = {"choices": [["demo", "demo"]]}
    assert "Select a dataset first." in fp._on_finetune_bases(operator, listed, None)[3]
    assert fp._on_finetune_bases(operator, {}, None)[3] == ""
    from src.config.server_settings import ENV_WORKSPACES_ROOT
    from src.webui.components.workspaces import NOTICES, notice_view

    notice = notice_view(NOTICES[ENV_WORKSPACES_ROOT])
    why = fp._on_finetune_bases(operator, {**listed, "notice": notice}, None)[3]
    assert why == r.phrase_line(notice, control=fp.PARENT_IDS)
    assert "Needs a workspaces folder" in _words_of(why)
    assert 'data-notice-rel="workspaces_root"' in why and "data-notice=" not in why
    assert "train one on Research › Training" in fp.bases_note_html({}, None)
    assert "&lt;img" in fp.bases_note_html({}, TAG) and "<img" not in fp.bases_note_html({}, TAG)


def _outside_and_inside(html):
    """The summary's markup outside its one "Details ›" and inside it."""
    start = html.index('<details class="shep-more"')
    end = html.rindex("</details>") + len("</details>")
    return html[:start] + html[end:], html[start:end]


def test_the_chosen_bases_summary_says_what_start_sends_escaped(root, operator):
    parents = fp._on_finetune_bases(operator, {"name": "demo"}, None)[0]
    item = parents[f"gatv2/{BASE_RUN}/model-03-0.8300.pt"]
    html = fp._on_base_chosen(f"gatv2/{BASE_RUN}/model-03-0.8300.pt", parents)
    outside, inside = _outside_and_inside(html)
    # On the line: the model fingerprint Start sends, copyable, and how its dataset stands.
    for words in ("model fingerprint", item["sha256"][:12], f'data-copy="{item["sha256"]}"',
                  r.status_mark(*fp.TRAINED_ON_TAGS[None])):
        assert words in outside, words
    # Behind its one Details: what the selects above do not say, and the list's count.
    for words in ("Run", r.token_html(f"gatv2/{BASE_RUN}"), r.token_html("model-03-0.8300.pt"),
                  "Configuration", r.model_spec_rows(item["spec"], "Configuration")[0][0][1],
                  "Holds", "Validation", "LP accuracy (Trainer)", "0.8300", "Selection",
                  "Split seed", "Server list", fp.listed_words(parents)):
        assert words in inside, words
    # The run is named by its directory, a fact the Run select above does not
    # give; never its option's words again (the WebUI skill §1.2).
    assert r.run_words("gatv2", BASE_RUN) not in html
    assert fp._on_base_chosen(None, parents) == ""
    odd = fp.base_summary_html({**item, "filename": TAG, "trained_on_this_dataset": False})
    assert "<img" not in odd and "&lt;img" in odd and "another dataset" in odd
    same = fp.base_summary_html({**item, "trained_on_this_dataset": True})
    # Each state by the shared status mark (colour, shape and word; B2's
    # leftover: no ✓ of the page's own), a self-naming tag.
    assert r.status_mark("ok", "same dataset") in same
    assert r.status_mark("warn", "another dataset: Start refuses it if its graph differs") in odd
    assert r.status_mark("neutral", "dataset not recorded") in html


def test_the_parents_visible_facts_are_the_declared_stage_facts(root, operator):
    """D3, D8 and R2 (the owner's decisions of 2026-11-24: one glance tells whether the chosen
    parent is right; the rest, about nine rows, behind the existing Details): the facts the
    base's summary draws outside its one "Details ›" are exactly the declared stage facts
    (`PARENT_STAGE_FACTS`, by their ``data-fact`` keys, in that order), the name and the save
    left to the Run and Checkpoint selects over the line; every other fact (run, file,
    configuration, holds, validation, selection, split seed, the list's count) is inside the
    one Details, with no disclosure inside it (the skill's §1.5); a parent of another dataset,
    or of none recorded, and a record or spec this build cannot read, say their warning outside
    it. Fails on 9adb3c4: nine rows drawn, the configuration's own nested Details, the list's
    line under the selects."""
    parents = fp._on_finetune_bases(operator, {"name": "demo"}, None)[0]
    item = parents[f"gatv2/{BASE_RUN}/last.pt"]

    def facts(markup):
        return re.findall(r'data-fact="([^"]+)"', markup)

    for case in ({}, {"trained_on_this_dataset": True}, {"trained_on_this_dataset": False},
                 {"record": "refused"}, {"spec": {"encoder": TAG}}):
        shown = {**item, **case}
        html = fp.base_summary_html(shown, parents)
        outside, inside = _outside_and_inside(html)
        drawn = facts(outside)
        assert drawn == [key for key in fp.PARENT_STAGE_FACTS if key in drawn], (case, drawn)
        assert drawn[:2] == ["fingerprint", "trained_on"], (case, drawn)
        # Outside the Details, no other fact: no key-value row, no list line.
        assert "<dl" not in outside and "<dt" not in outside, case
        assert "Server list" not in outside and "Split seed" not in outside, case
        # Inside it, every other fact, as one summary list, and no second disclosure: the
        # configuration in its rows form (`renderers.model_spec_rows`), one row per field the
        # spec differs in, right under its "Configuration" row.
        keys = re.findall(r'<dt class="shep-k[^"]*"[^>]*>([^<]+)', inside)
        spec_keys = [label for label, _value in r.model_spec_rows(shown.get("spec"),
                                                                   "Configuration")[0]]
        assert spec_keys[0] == "Configuration", (case, spec_keys)
        assert keys == ["Run", "File", *spec_keys, "Holds", "Validation", "Selection",
                        "Split seed", "Server list"], (case, keys)
        assert inside.count("<details") == 1 and inside.count("<summary>") == 1, case
        assert html.count("<details") == 1, case
        # A warning that changes the choice is outside the Details.
        warnings = fp.parent_warnings(shown)
        assert ("warnings" in drawn) == bool(warnings), (case, warnings)
        for words in warnings:
            assert r.status_mark("warn", words) in outside, (case, words)
    assert fp.parent_warnings({**item, "record": "refused"}) == ["record not readable"]
    assert fp.parent_warnings({**item, "spec": {"encoder": TAG}}) == ["model spec not readable"]
    assert fp.parent_warnings(item) == []
    # Another dataset, or none recorded, says its relation outside the Details too.
    for trained in (False, None):
        outside, _inside = _outside_and_inside(
            fp.base_summary_html({**item, "trained_on_this_dataset": trained}, parents))
        assert r.status_mark(*fp.TRAINED_ON_TAGS[trained]) in outside, trained
    # The list's line says only what is to act on (an empty list, a list not read).
    assert fp.bases_note_html(parents, None) == ""


def test_every_field_the_parents_spec_differs_in_is_reachable_in_its_details():
    """The L8 close (f-result's "Needs from shared" 1): the parent's one Details could hold only
    the spec's words (`renderers.model_spec_html`), which name four differences and count the
    rest ("and 1 more"), and a disclosure inside it would be a second level: a base differing in
    five fields lost one. Its configuration is now the shared renderer's rows form
    (`renderers.model_spec_rows`): a base differing in more fields than the words name shows every
    one, each with the reference's value, and the summary keeps its one Details."""
    from src.models.bundle.spec import reference_spec

    spec = reference_spec("base", None).to_dict()
    spec["encoder"].update(layers=2, hidden=64, heads=2, output=32)
    spec["input"]["dim"] = 8
    assert r.model_spec_html(spec)[0].endswith(" and 1 more")       # the words name four
    html = fp.base_summary_html({"key": "gatv2/x/last.pt", "sha256": "a" * 64, "spec": spec})
    assert html.count("<details") == 1
    for path in ("encoder.layers", "encoder.hidden", "encoder.heads", "encoder.output", "input.dim"):
        assert f'title="{path}"' in html, path
    assert ('<dt class="shep-k">Configuration</dt><dd class="shep-v">Differs from the reference '
            'GATv2 spec in 5 fields</dd>') in html
    assert '<dd class="shep-v">8 (reference 2048)</dd>' in html


def test_the_bases_split_seed_and_model_are_facts_of_its_summary_never_fields(root, operator):
    """B2 (decision S4): a finetune trains on its base's split and keeps its
    base's graph side, so the split seed and the model spec are never fields
    (`BASE_FACTS`); the summary says the split seed its record names
    (`listed_record`'s `split_seed`, from ``data_roles["split"]``) and its
    configuration. A record naming no split seed says so, never a number."""
    parents = fp._on_finetune_bases(operator, {"name": "demo"}, None)[0]
    item = parents[f"gatv2/{BASE_RUN}/last.pt"]
    # The fixture's record names its split by a digest alone: no seed.
    assert item["split_seed"] is None
    assert "<dt class=\"shep-k\">Split seed</dt><dd class=\"shep-v\">not recorded</dd>" in (
        fp.base_summary_html(item))
    seeded = fp.base_summary_html({**item, "split_seed": 7})
    assert "7 (every child trains on this split)" in seeded
    assert seeded.count("Split seed") == 1 and "Configuration" in seeded
    # Its model: the one renderer of a recorded spec in its rows form, read
    # from the list's spec (`record.listed_spec`, without the recipe's notes),
    # each field that differs a row with the reference's value, the encoder's
    # layers the hop list must fit among them (review of B2), every one in the
    # summary's one Details with no disclosure inside it (D3/D8, the skill's
    # §1.5; the L8 close: the words named four and counted the rest away).
    rows, _titles = r.model_spec_rows(item["spec"], "Configuration")
    head = rows[0][1]
    assert "Unknown" not in head and len(rows) > 1
    assert (f'<dt class="shep-k">Configuration</dt><dd class="shep-v">{head}</dd>') in seeded
    assert ('<dt class="shep-k" title="encoder.layers">Encoder › Layers</dt>'
            '<dd class="shep-v">1 (reference 3)</dd>') in seeded
    assert seeded.count("<details") == 1
    for tasks in ([], ["disease"], ["gene"], ["disease", "gene", "patients_like_me"]):
        assert not set(fp.offered_settings(tasks)) & {"split_seed", "model_spec"}
    assert not set(fp.FINETUNE_FIELDS) & fp.BASE_FACTS


# --------------------------------------------------------------------------- the tasks
@pytest.mark.parametrize("readiness", [
    {},
    {"disease": None, "gene": "no functional fixture", "patients_like_me": "no functional fixture"},
    {"disease": "not a listed workspace", "gene": "fixture from another build",
     "patients_like_me": "fixture from another build"},
    {"disease": None, "gene": None, "patients_like_me": None},
])
def test_the_task_options_carry_readiness_and_follow_the_skill(readiness):
    choices = fp.task_choices(readiness)
    assert [value for _label, value in choices] == ["disease", "gene", "patients_like_me"]
    _option_rules([label for label, _value in choices])
    for (label, task) in choices:
        assert label.endswith(" · ready") == (readiness.get(task, "x") is None)


def test_why_a_task_is_not_ready_is_said_under_the_group():
    note = fp.tasks_note_html({"disease": None, "gene": "no functional fixture",
                               "patients_like_me": "no functional fixture"})
    # One sentence per reason, one colon, no semicolon (the text brief's §2).
    assert "Gene and Patients-like-me are not ready: no functional fixture." in note
    assert fp.tasks_note_html({"disease": None, "gene": None, "patients_like_me": None}) == ""
    mixed = fp.tasks_note_html({"disease": TAG, "gene": "x", "patients_like_me": "x"})
    assert "<img" not in mixed and "Disease is not ready: &lt;img" in mixed
    assert "Gene and Patients-like-me are not ready: x." in mixed
    from tests.fixtures.review import copy_review

    copy_review("semicolons", "Fine-tune's tasks note", [note] if ";" in note else [])  # copy review (LR1f)


def test_the_page_opens_on_its_own_dataset_starting_from_trainings(root):
    state, dataset, identity, tasks, note = fp._open({}, "demo", ["gene", "nope"])
    assert state["name"] == "demo" and dataset["value"] == "demo"
    assert state["row"]["dataset_fingerprint"][:12] in identity
    assert tasks["value"] == ["gene"]
    assert [value for _label, value in tasks["choices"]] == ["disease", "gene", "patients_like_me"]
    # Its own choice wins over Training's afterwards.
    assert fp._open({"name": "demo"}, "elsewhere", [])[0]["name"] == "demo"


def test_the_page_never_writes_the_training_workspace():
    demo, ctx, _by_id = _page()
    for fn in demo.fns.values():
        assert ctx.training_workspace not in fn.outputs, fn.name


# --------------------------------------------------------------------------- Start
@pytest.fixture
def started(monkeypatch):
    calls = []

    def start(inputs, **kwargs):
        calls.append((inputs, kwargs))
        return {"success": True}

    monkeypatch.setattr(fp.training_manager, "start_finetune", start)
    return calls


def _values(**changed):
    """The page's field values in `FINETUNE_FIELDS` order, each as its field
    holds it when the page is built (`built_values`, `form_value`), those in
    `changed` replaced."""
    built = fp.built_values()
    return [changed.get(name, tc.form_value(built[name])) for name in fp.FINETUNE_FIELDS]


def gr_update(**kwargs):
    import gradio as gr

    return gr.update(**kwargs)


def _shown(ws, parents, key):
    """The Dataset and Run selects as a settled page shows them (Start's own
    request carries them, OPS-C-R2): the workspace read and the chosen
    base's run."""
    item = (parents or {}).get(key) if key else None
    return (ws or {}).get("name"), (ml.item_run_key(item) if item else None)


def _start_with(operator, ws, parents, key, tasks, touched, device="cpu", run_name="",
                **changed):
    return fp._on_finetune_start(operator, *_shown(ws, parents, key), ws, parents, key, tasks,
                                 device, run_name, touched, *_values(**changed))


def test_start_sends_the_listed_digest_the_fingerprint_shown_and_what_was_touched(
        root, operator, started):
    from src.api.services.server_lists import resolve_checkpoint, resolve_workspace

    ws = tc.workspace_state("demo")
    parents = fp._on_finetune_bases(operator, ws, None)[0]
    key = f"gatv2/{BASE_RUN}/last.pt"
    said, stop_notice, beside = _start_with(operator, ws, parents, key,
                                            ["patients_like_me", "disease"], ["seed"],
                                            run_name="  ft  ", seed=7.0)
    assert (said, stop_notice, beside) == ("", "", gr_update())
    inputs, kwargs = started[-1]
    assert inputs.tasks == ("disease", "patients_like_me")           # TASKS order
    assert inputs.settings == {"seed": 7} and type(inputs.settings["seed"]) is int
    assert inputs.expected_parent_sha256 == parents[key]["sha256"]
    assert inputs.finetune_from == str(resolve_checkpoint("demo", "gatv2", BASE_RUN, "last.pt"))
    assert inputs.data_dir == str(resolve_workspace("demo"))
    assert (inputs.device, inputs.run_name) == ("cpu", "ft")
    assert kwargs == {"expected_dataset_fingerprint": ws["row"]["dataset_fingerprint"]}
    # Untouched, nothing is sent, whatever the fields hold (decision S2) ...
    _start_with(operator, ws, parents, key, ["gene"], [], device="auto", num_epochs=5, seed=7,
                batch_size=8, learning_rate=0.5)
    assert started[-1][0].settings == {}
    # ... and touched, the recipe's own values are sent: equal to the
    # reference is never read as "not set".
    _start_with(operator, ws, parents, key, ["gene"], ["num_epochs", "seed", "batch_size"],
                device="auto")
    assert started[-1][0].settings == {"num_epochs": 100, "seed": 33, "batch_size": 64}


def test_start_takes_its_workspace_and_base_from_one_reading(root, operator, started,
                                                             monkeypatch):
    """DS-R2's audit (the review of `88bbccd`, 2026-12-01): Start read the workspaces
    folder for the workspace, then again for the base; an Apply of the folder between the
    two (from another thread, as a second request's) gave the children a workspace from one
    folder and a base from the other. Both now come from one reading of the saved settings
    (`training_manager.start_from_one_reading`). *2026-12-01 (JS-4):* the runner's start is a
    stand-in here (`started`), which holds no check of the reading, so this pins the page's
    one reading only; with the real runner the reading the Apply replaced is refused and Start
    resolved again from the folder then applied, as the Test page's test with a real runner
    pins (`test_webui_test_page.py::test_start_takes_its_workspace_and_checkpoint_from_one_reading`)."""
    import threading
    from pathlib import Path

    from src.api.services import data_locations, server_lists
    from src.config.deployment_settings import KEY_WORKSPACES_ROOT

    other = root.parent / "root-b"
    shutil.copytree(root, other, symlinks=True)
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT")
    assert data_locations.save_and_apply({KEY_WORKSPACES_ROOT: str(root)}).apply.applied
    ws = tc.workspace_state("demo")
    parents = fp._on_finetune_bases(operator, ws, None)[0]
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
    said, _stop, _beside = _start_with(operator, ws, parents, f"gatv2/{BASE_RUN}/last.pt",
                                       ["disease"], [])

    assert said == "", said
    (answer,) = answers
    assert answer.apply.applied, answer
    inputs, _kwargs = started[-1]
    assert inputs.data_dir == str((root / "demo").resolve())
    assert Path(inputs.finetune_from).resolve().is_relative_to(inputs.data_dir)


def test_a_frozen_graph_backbone_reaches_the_start_and_the_note_says_what_trains(
        root, operator, started):
    """Ops-wiring round, decision F1: the freeze is a field of the page's
    common settings; Frozen reaches the runner's start as the start's
    settings (`FinetuneInputs.settings`, which the runner alone checks), for
    every chosen task; untouched, nothing is sent. While Frozen is
    chosen a visible note says what then trains (skill §7: not only a
    bubble)."""
    ws = tc.workspace_state("demo")
    parents = fp._on_finetune_bases(operator, ws, None)[0]
    key = f"gatv2/{BASE_RUN}/last.pt"
    assert _start_with(operator, ws, parents, key, ["disease", "gene"], ["frozen_parts"],
                       frozen_parts="graph_side") == ("", "", gr_update())
    assert started[-1][0].settings == {"frozen_parts": "graph_side"}
    assert started[-1][0].tasks == ("disease", "gene")
    _start_with(operator, ws, parents, key, ["disease"], ["num_epochs"], num_epochs=5,
                frozen_parts="graph_side")
    assert started[-1][0].settings == {"num_epochs": 5}
    assert fp.freeze_note_html("none") == ""
    # Which values leave parts untrained is the recipe's rule, read from it
    # (`recipe.FROZEN_PARTS`; review of A2: no value of the page's own).
    from src.config.recipe import FROZEN_PARTS

    assert [value for value in FROZEN_PARTS if fp.freeze_note_html(value)] == [
        value for value, parts in FROZEN_PARTS.items() if parts] == ["graph_side"]
    assert fp.freeze_note_html(None) == fp.freeze_note_html("all") == ""
    note = fp.freeze_note_html("graph_side")
    assert note == (f'<p class="shep-ft-why">{fp.FROZEN_NOTE}</p>')
    assert "only the patient encoder and the task head train" in note
    assert "The LP term trains nothing" in note
    from tests.fixtures.review import copy_review

    copy_review("semicolons", "Fine-tune's LP note", [note] if ";" in note else [])  # copy review (LR1f)


@pytest.mark.parametrize("change, words", [
    ({"tasks": []}, "choose at least one task"),
    ({"key": None}, "choose a base checkpoint"),
    ({"num_epochs": 0}, "Epochs must be between 1 and 10000, not 0."),
    ({"seed": None}, "Seed must be set"),
    ({"frozen_parts": "all"}, "Graph backbone must be one of [&#x27;none&#x27;, "
                              "&#x27;graph_side&#x27;], not &#x27;all&#x27;."),
    ({"num_neighbors": "15, x"}, "Neighbours per hop must be whole numbers separated by "
                                 "commas"),
    ({"ws": {"name": None, "row": None}}, "select a dataset"),
])
def test_start_refuses_what_it_cannot_send_and_starts_nothing(root, operator, started, change,
                                                              words):
    ws = tc.workspace_state("demo")
    parents = fp._on_finetune_bases(operator, ws, None)[0]
    args = {"ws": ws, "parents": parents, "key": f"gatv2/{BASE_RUN}/last.pt",
            "tasks": ["disease"]}
    fields = {name: value for name, value in change.items() if name in fp.FINETUNE_FIELDS}
    args.update({name: value for name, value in change.items() if name not in fields})
    said, _stop, beside = _start_with(operator, args["ws"], args["parents"], args["key"],
                                      args["tasks"], list(fp.FINETUNE_FIELDS), **fields)
    assert started == []
    # Beside Start, with the shared mark of a refusal (the skill's §6, §9),
    # once: a refusal of the form's own values is the line that said what
    # Start would refuse, now Start's ✕, with no notice beside it (the T06
    # review: "▲ Start would refuse: …" and "✕ Not started: …" in one row);
    # any other refusal is the notice, the line left as it is.
    if fields:
        assert said == "" and words in beside and "Not started" in beside
        assert beside.startswith('<span class="shep-ft-refused"><span class="shep-st shep-st-error">')
        assert "Start would refuse" not in beside
    else:
        assert beside == gr_update() and words in said and "Not started" in said
        assert "shep-nb-error" in said and 'role="alert"' in said      # the shared notice (LR3a)


@pytest.mark.parametrize("name", ["task_loss_weight", "lp_loss_weight", "candidate_sample_size",
                                  "sparse_sample_size"])
@pytest.mark.parametrize("emptied", [None, ""])
def test_an_emptied_task_number_is_refused_before_start_and_never_said_to_be_the_reference(
        root, operator, started, name, emptied):
    """OPS-R2 (the external review of 46a5c2b): a Disease setting the
    operator emptied (a number box sends None, a text box "") was sent as a
    null, which every check passed and the child failed on with a TypeError,
    while the line said "Task loss weight the task's reference (reference
    0.1)". Its field spec takes no null, so the form's check refuses it in
    the shared words (`setting_problem`), the line never says the reference
    is taken for it, and Start starts nothing; untouched, the task's
    reference fills it and nothing is sent; a number typed is sent.
    NEW-training-finetune-6: the shared words say "must be set." (they said
    "…, not null.", a programming word on the page), and what Start would
    refuse is said beside Start too (`refused_html`), by the field's input."""
    from src.config.training_fields import by_name

    label = r.SETTING_LABELS[name]
    sentence = f"{label} must be set."
    values = dict(zip(fp.FINETUNE_FIELDS, _fields(["disease"], **{name: emptied}), strict=True))
    assert fp.sent_settings(["disease"], values, [name]) == ({}, [sentence])
    line = fp.set_by_html(["disease"], values, [name])
    assert f"Set by you: nothing valid.</p><p class=\"shep-amber-t\">Not valid: {sentence}" in line
    assert "reference" not in line and f"{label} (" not in line
    said_line, beside_start = fp._on_field_input(["disease"], [name],
                                                 *_fields(["disease"], **{name: emptied}))
    assert said_line == line
    assert beside_start == ('<span class="shep-ft-refused">' + r.status_mark(
        "warn", f"Start would refuse: {sentence}") + "</span>")
    assert "null" not in line + beside_start
    assert fp._on_field_input(["disease"], [], *_fields(["disease"], **{name: emptied}))[1] == ""
    ws = tc.workspace_state("demo")
    parents = fp._on_finetune_bases(operator, ws, None)[0]
    key = f"gatv2/{BASE_RUN}/last.pt"
    said, _stop, beside = fp._on_finetune_start(operator, *_shown(ws, parents, key), ws, parents,
                                                key, ["disease"], "cpu", "", [name],
                                                *_fields(["disease"], **{name: emptied}))
    assert started == [] and said == ""
    assert beside == ('<span class="shep-ft-refused">' + r.status_mark(
        "error", f"Not started: {sentence}") + "</span>")
    # Untouched, nothing is sent: each child takes its task's reference.
    assert fp.sent_settings(["disease"], values, []) == ({}, [])
    typed = 0.5 if by_name(name).kind == "float" else 7
    assert fp.sent_settings(["disease"], {**values, name: typed}, [name]) == ({name: typed}, [])


def test_a_parent_listed_for_another_workspace_is_not_started(root, operator, started):
    ws = tc.workspace_state("demo")
    parents = fp._on_finetune_bases(operator, ws, None)[0]
    key = f"gatv2/{BASE_RUN}/last.pt"
    parents = {key: {**parents[key], "workspace": "other"}}
    said, _stop, _beside = _start_with(operator, ws, parents, key, ["disease"], [])
    assert started == [] and "the list shows other’s bases, not demo’s" in said


def test_a_refused_start_shows_the_runners_sentence_escaped(root, operator, monkeypatch):
    monkeypatch.setattr(fp.training_manager, "start_finetune",
                        lambda inputs, **k: {"success": False,
                                             "error": f"The parent {TAG} was trained on another "
                                                      "knowledge graph. Nothing was started."})
    ws = tc.workspace_state("demo")
    parents = fp._on_finetune_bases(operator, ws, None)[0]
    key = f"gatv2/{BASE_RUN}/last.pt"
    said, _stop, _beside = _start_with(operator, ws, parents, key, ["disease"], [])
    assert "<img" not in said and "&lt;img" in said and "another knowledge graph" in said
    # The runner's sentence already says nothing was started: not said twice
    # (K6 closing review: "Not started: … Nothing was started.").
    assert "Not started" not in said and said.count("Nothing was started.") == 1
    assert "shep-nb-error" in said and "✕" in said   # a refusal, by the shared notice (LR3a)
    # A refusal that does not say it keeps the page's lead.
    monkeypatch.setattr(fp.training_manager, "start_finetune",
                        lambda inputs, **k: {"success": False, "error": "The slot is busy."})
    said, _stop, _beside = _start_with(operator, ws, parents, key, ["disease"], [])
    assert said == tc.notice_html("Not started: The slot is busy.", mark="error")


def test_the_runners_refusal_of_the_settings_is_said_beside_start_in_its_words(
        root, operator, monkeypatch):
    """B2 (decisions S4, F3): the start's invalid settings (422 on the API)
    and its checks against the base are said beside Start in the runner's
    words, a sentence that names a setting first named by the field's label
    (`training_console.labelled_problem`, as the Training page's Branch says
    them); its other words, a hop list's among them, as the runner wrote
    them."""
    from types import SimpleNamespace

    from src.api.services.training_manager import _finetune_base_problem
    from src.models.bundle.record import listed_spec

    ws = tc.workspace_state("demo")
    parents = fp._on_finetune_bases(operator, ws, None)[0]
    key = f"gatv2/{BASE_RUN}/last.pt"
    # The runner's own check against the base (the fixture's base has one
    # encoder layer): the reference hop list cannot run on it.
    base = SimpleNamespace(model_spec=listed_spec(parents[key]["spec"])[0], data_roles={})
    why = _finetune_base_problem({}, ("disease",), base)
    assert why and "does not fit its base's encoder: num_neighbors needs 1 numbers" in why
    # The setting leads the clause after the colon: named by its label, as
    # the hop note beside the field names it (review of B2: one fact, one
    # name on the screen), on the Branch page alike (`labelled_problem`).
    labelled = why.replace(": num_neighbors needs", ": Neighbours per hop needs")
    assert tc.labelled_problem(why) == labelled
    for refusal, words in (
            ({"error": f"{why} Nothing was started."},
             r.e(f"{labelled} Nothing was started.")),
            ({"error": "min_lr_ratio must be more than 0 when scheduler_type is onecycle. "
                       "Nothing was started."},
             "Final learning-rate ratio must be more than 0 when scheduler_type is onecycle.")):
        monkeypatch.setattr(fp.training_manager, "start_finetune",
                            lambda inputs, refusal=refusal, **k: {
                                "success": False, "invalid_settings": True, **refusal})
        said, _stop, _beside = _start_with(operator, ws, parents, key, ["disease"], [])
        assert _words(words) in _words(said), said
        assert said.count("Nothing was started.") == 1 and "shep-st-error" in said
        assert "num_neighbors" not in said and "min_lr_ratio" not in said


def test_start_is_refused_for_a_read_only_request(root, started):
    said, _stop, beside = fp._on_finetune_start(READ_ONLY, "demo", None,
                                                tc.workspace_state("demo"), {}, None,
                                                ["disease"], "cpu", "", [], *_values())
    assert "Refused" in said and started == [] and "shep-st-error" in said
    assert beside == gr_update()                   # what Start would refuse, left as it is


# --------------------------------------------------------------------------- the settings (B2)
def _subsets():
    from itertools import combinations

    from src.models.bundle.spec import TASKS

    return [list(c) for n in (1, 2, 3) for c in combinations(TASKS, n)]


def test_the_fields_are_what_every_chosen_tasks_run_takes():
    """B2 (decision S1): the page offers what every chosen task's run takes,
    the intersection of `run_plan.new_run_settings` over the tasks (the job
    runner's own rule of a Fine-tune start), but the base's facts; with one
    task, everything its run takes; with several, a task's own setting only
    where any task set takes it (the hop list). The page builds a field for
    each, once (`FINETUNE_FIELDS`): common first, the rest one click away."""
    from src.config.recipe import FINETUNE_TASKS
    from src.utils.run_plan import new_run_settings

    assert fp.COMMON_SHOWN == ("num_epochs", "seed", "frozen_parts")
    assert len(set(fp.FINETUNE_FIELDS)) == len(fp.FINETUNE_FIELDS)
    assert fp.TASK_OWN == frozenset().union(*FINETUNE_TASKS.values())
    assert fp.ANY_TASKS == ("num_neighbors",) and fp.TASK_FIELDS[0] == "num_neighbors"
    for tasks in _subsets():
        every = frozenset.intersection(*(new_run_settings("finetune", t) for t in tasks))
        offered = set(fp.offered_settings(tasks))
        if len(tasks) == 1:
            assert offered == every - fp.BASE_FACTS, tasks
        else:
            assert offered == every - fp.BASE_FACTS - (fp.TASK_OWN - {"num_neighbors"}), tasks
            assert offered & fp.TASK_OWN == {"num_neighbors"}, tasks
        assert offered <= set(fp.FINETUNE_FIELDS)
        assert set(fp.COMMON_SHOWN + fp.MORE_FIELDS) <= offered, tasks
    assert fp.offered_settings([]) == ()
    assert set(fp.MORE_FIELDS) & fp.TASK_OWN == set()


def test_task_settings_show_with_one_task_from_its_reference_and_not_with_two(
        root, operator, started):
    """B2: a task's own settings (learning rate, sample sizes, loss weights,
    candidate size) show only when exactly one task is chosen, starting from
    that task's reference; with two, a visible line says each child takes its
    own task's reference, and a value left in a hidden field is never sent."""
    from src.utils.run_plan import new_run_values

    item = fp._on_finetune_bases(operator, {"name": "demo"}, None)[0][
        f"gatv2/{BASE_RUN}/last.pt"]
    one = fp.task_settings_view(["patients_like_me"], item)
    shown = {name for name, update in zip(fp.TASK_FIELDS, one[2:-3], strict=True)
             if update["visible"]}
    assert shown == {"num_neighbors", "learning_rate", "sparse_sample_size", "task_loss_weight",
                     "lp_loss_weight", "candidate_upsample_size"}
    assert one[0]["visible"] is True and one[0]["label"] == "Patients-like-me settings"
    assert one[1]["visible"] is True                                 # the hop row
    assert one[-2] == ""                                             # no several-task line
    reference = new_run_values("finetune", "patients_like_me", {})
    assert fp.task_starts(["patients_like_me"]) == {
        name: tc.form_value(reference[name]) for name in shown}
    assert fp.task_starts(["patients_like_me"])["learning_rate"] == 5e-05
    two = fp.task_settings_view(["disease", "gene"], item)
    assert {name for name, update in zip(fp.TASK_FIELDS, two[2:-3], strict=True)
            if update["visible"]} == {"num_neighbors"}
    # With several, no section of a task's own: the hop row alone, in view.
    assert two[0]["visible"] is False and two[1]["visible"] is True
    line = two[-2]
    assert "Each child takes its own task’s reference for these: Learning rate" in line
    assert "Candidate sample size" in line and "Candidate upsample size" in line
    assert [update["visible"] for update in fp.task_settings_view([], item)[:2]] == [False] * 2
    # Start: a task setting the operator touched is sent with one task ...
    ws = tc.workspace_state("demo")
    parents = {f"gatv2/{BASE_RUN}/last.pt": item}
    key = f"gatv2/{BASE_RUN}/last.pt"
    _start_with(operator, ws, parents, key, ["disease"], ["learning_rate", "num_neighbors"],
                learning_rate=0.002, num_neighbors="4")
    assert started[-1][0].settings == {"learning_rate": 0.002, "num_neighbors": [4]}
    # ... never with two, whatever its field still holds; the hop list is.
    _start_with(operator, ws, parents, key, ["disease", "gene"],
                ["learning_rate", "candidate_sample_size", "num_neighbors"],
                learning_rate=0.002, num_neighbors="4")
    assert started[-1][0].settings == {"num_neighbors": [4]}


def _fields(tasks=(), **changed):
    """The page's field values in `FINETUNE_FIELDS` order where they start
    for `tasks` (`start_values`), those in `changed` replaced."""
    return [changed.get(name, value)
            for name, value in zip(fp.FINETUNE_FIELDS, fp.start_values(tasks), strict=True)]


def test_a_change_of_tasks_starts_each_task_setting_again():
    """The operator's own change of the tasks (`_on_tasks_input`): each of a
    task's own settings starts again at the new tasks' reference, having left
    the form's record (in the browser, `record_drops`; the handler reads the
    record without them all the same), so a value set for one task is never
    sent for another; a hop list the operator set stays, theirs for every
    child. With several tasks whose references differ, the hop list starts
    empty: untouched, each child takes its own (the note beside it says
    which). The handler never writes the record (review of B2): it returns
    the task fields and the line on what the operator set, from the record
    without a task's own settings."""
    *updates, line, refused = fp._on_tasks_input(["gene"], ["seed", "learning_rate", "batch_size"],
                                                 *_fields(["disease"], seed=3, learning_rate=0.5))
    assert refused == ""
    by_name = dict(zip(fp.TASK_FIELDS, updates, strict=True))
    assert by_name["learning_rate"]["value"] == 1e-05
    assert by_name["candidate_upsample_size"]["value"] == 2
    assert by_name["num_neighbors"]["value"] == "-1, 10, 5"
    assert "value" not in by_name["candidate_sample_size"]          # not Gene's: kept, hidden
    assert line == fp.set_by_html(["gene"], dict(zip(fp.FINETUNE_FIELDS, _fields(
        ["gene"], seed=3), strict=True)), ["batch_size", "seed"])
    assert "Seed 3 (reference 33)" in line and "Learning rate" not in line
    *updates, line, _refused = fp._on_tasks_input(["disease", "gene"],
                                                  ["num_neighbors", "sparse_sample_size"],
                                                  *_fields(["disease"], num_neighbors="4"))
    assert all("value" not in update for update in updates)          # the hop list is theirs
    assert "Neighbours per hop 4 (each task’s own reference)" in line
    *updates, line, _refused = fp._on_tasks_input(["disease", "gene"], [], *_fields())
    assert dict(zip(fp.TASK_FIELDS, updates, strict=True))["num_neighbors"]["value"] == ""
    assert "Set by you: nothing" in line
    *updates, _line, _refused = fp._on_tasks_input(["disease", "patients_like_me"], [],
                                                   *_fields())
    assert dict(zip(fp.TASK_FIELDS, updates, strict=True))["num_neighbors"]["value"] == (
        "15, 10, 5")
    # Each child's reference as a term row under the lead, no semicolon.
    note = fp.hops_note_html(["disease", "gene"], None)
    assert fp.HOPS_EACH_LEAD in note
    from tests.fixtures.review import copy_review

    copy_review("semicolons", "Fine-tune's hops note", [note] if ";" in note else [])  # copy review (LR1f)
    assert '<dt class="shep-k">Disease</dt><dd class="shep-v">15, 10, 5</dd>' in note
    assert '<dt class="shep-k">Gene</dt><dd class="shep-v">all neighbours, 10, 5</dd>' in note
    assert fp.hops_note_html(["disease", "patients_like_me"], None) == ""
    # The record leaves the browser's keys as they are but those dropped.
    assert fp.TASK_OWN_FIELDS == tuple(n for n in fp.TASK_FIELDS if n not in fp.ANY_TASKS)
    assert tc.touched_without(["num_neighbors", "learning_rate", "seed", 3],
                              fp.TASK_OWN_FIELDS) == ["num_neighbors", "seed"]


def test_the_drop_script_leaves_the_record_in_the_browser():
    """`DROP_JS` (the tasks' input, run in the browser before any answer of
    the server): the record's keys but those dropped, in order, returned as
    the listener's one output; a record that is not a list starts empty. A
    key touched while the server answers is never undone (review of B2)."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = tc.DROP_JS.replace("{keys}", json.dumps(sorted(fp.TASK_OWN_FIELDS)))
    program = (f"const f = {script};"
               "console.log(JSON.stringify([f(['learning_rate', 'num_neighbors', 'seed']),"
               " f([]), f(null), f('x')]));")
    result = subprocess.run([node, "-e", program], capture_output=True, text=True, timeout=30,
                            check=True)
    assert json.loads(result.stdout) == [[["num_neighbors", "seed"]], [[]], [[]], [[]]]


def test_the_line_says_what_start_sends_and_reset_brings_back_each_tasks_reference(
        root, operator, started):
    """Decision S2 on the Fine-tune page (review of B2): the base form's one
    line on what the operator set (`training_console.set_by_line_html`),
    said by each field's input, names what Start sends, with what the
    children take without it; a value typed back to its reference is still
    the operator's. Reset to reference (`training_console.reset_outputs`)
    empties the record and puts every field where it starts for the tasks:
    with two tasks whose hop references differ, a hop list typed and then
    cleared is refused at Start, and after Reset Start sends no hop list, so
    each child takes its own task's reference again."""
    ws = tc.workspace_state("demo")
    parents = fp._on_finetune_bases(operator, ws, None)[0]
    key = f"gatv2/{BASE_RUN}/last.pt"
    tasks = ["disease", "gene"]
    line, refused = fp._on_field_input(tasks, ["batch_size", "num_epochs"],
                                       *_fields(tasks, num_epochs=5, batch_size=64))
    assert refused == ""
    assert line == fp.set_by_html(tasks, dict(zip(fp.FINETUNE_FIELDS, _fields(
        tasks, num_epochs=5, batch_size=64), strict=True)), ["batch_size", "num_epochs"])
    assert ("<p>Set by you: Epochs 5 (reference 100), Batch size 64 (reference 64)</p>"
            in line)
    # Typed, then cleared: still touched, so empty is sent and refused.
    cleared = _fields(tasks, num_neighbors="")
    hops_line, refused = fp._on_field_input(tasks, ["num_neighbors"], *cleared)
    assert "Not valid: Neighbours per hop needs at least 1 item(s)." in hops_line
    assert "Start would refuse: Neighbours per hop needs at least 1 item(s)." in refused
    said, _stop, beside = fp._on_finetune_start(operator, *_shown(ws, parents, key), ws, parents,
                                                key, tasks, "cpu", "", ["num_neighbors"],
                                                *cleared)
    assert said == "" and started == []
    assert "Not started: Neighbours per hop needs at least 1 item(s)" in beside
    # Reset to reference: the record empty, every field where it starts.
    record, reset_line, refused, *updates = fp._on_finetune_reset(tasks)
    assert record == [] and refused == "" and [u["value"] for u in updates] == fp.start_values(tasks)
    assert dict(zip(fp.FINETUNE_FIELDS, (u["value"] for u in updates)))["num_neighbors"] == ""
    assert reset_line == tc.set_by_line_html(
        [], [], "Each child takes its task’s reference values and this build’s defaults.")
    assert "Untouched, each child takes its task’s reference" in fp.hops_note_html(
        tasks, None, record, "")
    said, _stop, _beside = fp._on_finetune_start(operator, *_shown(ws, parents, key), ws,
                                                 parents, key, tasks, "cpu", "", record,
                                                 *(u["value"] for u in updates))
    assert said == "" and "num_neighbors" not in started[-1][0].settings
    assert started[-1][0].settings == {}
    # One task: Reset puts its own settings at its reference.
    _record, _line, _refused, *updates = fp._on_finetune_reset(["gene"])
    values = dict(zip(fp.FINETUNE_FIELDS, (u["value"] for u in updates)))
    assert (values["learning_rate"], values["num_neighbors"]) == (1e-05, "-1, 10, 5")
    # The base form's line and Reset are the same functions (one mechanism).
    assert tc._on_base_reset()[0] == [] and tc._on_base_reset()[1] == tc.set_by_you_html(
        dict(zip(tc.base_form_keys(), tc.base_form_defaults(), strict=True)), [])


def test_the_hop_list_against_the_bases_encoder_is_the_starts_own_check(root, operator):
    """B2 (2b; decision S4): the hop list must fit its base's encoder (the
    start's check of each child, `spec.hops_problem`). On a base whose
    encoder layers differ from a task's reference hop list (the fixture's
    one-layer base), that sentence is beside the field, by its label, for
    one task or several, in the row under the common settings (no accordion
    to open), and beside Start a pointer to the field, in view at the
    deployment window (review of B2); a list typed is checked the same way,
    and one that fits says nothing. A base whose encoder the reference fits
    says nothing either."""
    from dataclasses import replace

    from src.models.bundle.spec import hops_problem, reference_spec

    item = fp._on_finetune_bases(operator, {"name": "demo"}, None)[0][
        f"gatv2/{BASE_RUN}/last.pt"]
    encoder = item["spec"]["encoder"]
    assert encoder["layers"] == 1
    sentence = hops_problem([15, 10, 5], replace(reference_spec("base").encoder, layers=1))
    assert sentence.startswith("num_neighbors needs 1 numbers")
    labelled = sentence.replace("num_neighbors", "Neighbours per hop", 1)
    for tasks in (["disease"], ["disease", "gene", "patients_like_me"]):
        view = fp.task_settings_view(tasks, item)
        # The hop row under the common settings, the field and its sentence
        # in view without opening anything (review of B2: "up front").
        assert view[1]["visible"] is True and view[2]["visible"] is True, tasks
        assert "open" not in view[0]
        note = view[-3]
        assert r.status_mark("warn", f"{fp.HOPS_REFERENCE_LEAD}. {labelled}") in note, note
        # Beside Start: where the field is, the sentence said once (beside it).
        assert view[-1] == ('<span class="shep-ft-hops-warn">' + r.status_mark(
            "warn", "Neighbours per hop does not fit this base: see the field under Epochs.")
            + "</span>")
        assert labelled not in view[-1]
    # A list typed that fits: no note, no pointer.
    fits = fp.task_settings_view(["disease"], item, ["num_neighbors"], "15")
    assert fits[-3] == "" and fits[-1] == ""
    key = f"gatv2/{BASE_RUN}/last.pt"
    # The hop field's input, chained after its touch listener: the record holds its key.
    line, _refused, note, pointer = fp._on_hops_input(
        ["disease"], key, {key: item}, ["num_neighbors"], *_fields(["disease"], num_neighbors="15"))
    assert (note, pointer) == ("", "")
    assert "Set by you: Neighbours per hop 15 (reference 15, 10, 5)" in line
    line, _refused, typed, pointer = fp._on_hops_input(
        ["disease"], key, {key: item}, ["num_neighbors"],
        *_fields(["disease"], num_neighbors="15, 10"))
    assert "Neighbours per hop needs 1 numbers" in typed and fp.HOPS_REFERENCE_LEAD not in typed
    assert "see the field under Epochs" in pointer and "Neighbours per hop 15, 10" in line
    # The reference base's encoder takes the reference hop lists.
    reference = {**item, "spec": {k: v for k, v in reference_spec("base").to_dict().items()
                                  if k != "sources"}}
    view = fp.task_settings_view(["disease", "gene"], reference)
    assert "shep-st-warn" not in view[-3] and view[-1] == ""
    # The page asks the start's own fill of each child's hop list
    # (`run_plan.new_run_hops`, as `_finetune_base_problem` does): stated, the
    # list typed for every child; else each task's reference.
    from src.utils.run_plan import new_run_hops

    assert [new_run_hops("finetune", t, {}) for t in ("disease", "gene")] == [
        [15, 10, 5], [-1, 10, 5]]
    assert new_run_hops("finetune", "gene", {"num_neighbors": [4]}) == [4]
    # A value Start would refuse is said once, by the line, never the note.
    assert fp.hops_problems(["disease"], item, ["num_neighbors"], "") == []
    # No base chosen, or a spec not read: nothing said (the start says it).
    assert fp.hops_problems(["disease"], None) == []
    assert fp.hops_problems(["disease"], {"spec": {"encoder": "?"}}) == []


def test_a_setting_a_rule_reads_only_under_its_guard_is_shown_while_read():
    """The common settings' guards are answered by the base form's one rule
    (`training_console.guard_updates`): Warmup steps with the cosine scheduler
    only, the final learning-rate ratio with a scheduler, the mixed precision
    dtype with mixed precision on."""
    dependent, guards = tc.rule_fields(fp.FINETUNE_FIELDS)
    assert set(dependent) == {"warmup_steps", "min_lr_ratio", "amp_dtype"}
    assert set(guards) == {"scheduler_type", "use_amp"} and set(dependent + guards) <= set(
        fp.MORE_FIELDS)
    values = {"scheduler_type": "none", "use_amp": False}
    shown = dict(zip(dependent, (u["visible"] for u in fp._on_guards(
        *(values[name] for name in guards))), strict=True))
    assert shown == {"warmup_steps": False, "min_lr_ratio": False, "amp_dtype": False}
    values = {"scheduler_type": "cosine", "use_amp": True}
    shown = dict(zip(dependent, (u["visible"] for u in fp._on_guards(
        *(values[name] for name in guards))), strict=True))
    assert shown == {"warmup_steps": True, "min_lr_ratio": True, "amp_dtype": True}


# --------------------------------------------------------------------------- the job card
def _status(*children, status="running", parent=None, settings=None):
    return {"status": status, "job_id": "j2",
            "finetune": {"parent": parent or f"/w/demo/runs/gatv2/{BASE_RUN}/checkpoints/last.pt",
                         "parent_sha256": "b" * 64, "settings": dict(settings or {}),
                         "tasks": [c["task"] for c in children],
                         "cancelled": False, "children": list(children)}}


def _child(task, status, run=None, error=None):
    """A child as `_Finetune.describe` gives it: a running one is the job
    running (`_status`'s ``j2``)."""
    return {"task": task, "status": status,
            "job_id": "j2" if status in ("running", "stopping") else None,
            "run_dir": f"/w/demo/runs/gatv2/{run}" if run else None, "error": error}


@pytest.mark.parametrize("status, shape, token, word", [
    ("queued", "○", "neutral", "Queued"),
    ("running", None, "info", "Running"),
    ("stopping", "■", "info", "Stopping"),
    ("completed", "●", "ok", "Completed"),
    ("failed", "✕", "error", "Failed"),
    ("refused", "✕", "error", "Refused"),
    ("stopped", "○", "neutral", "Stopped"),
    ("cancelled", "○", "neutral", "Cancelled"),
])
def test_each_status_is_colour_shape_and_word(status, shape, token, word):
    """Each child's status through the shared status mark
    (`renderers.status_mark`, the WebUI skill §6): its colour token, its shape
    and its word, the word always shown."""
    from src.webui import style

    html = tc.job_status_html(status)
    assert f"shep-st shep-st-{token}" in html and f'<span class="shep-st-w">{word}</span>' in html
    assert ("shep-spinner" in html) if shape is None else (f">{shape}</span>" in html)
    # The spinner is Running's alone (the WebUI skill §6).
    assert ("shep-spinner" in html) == (status == "running")
    assert f".shep-st-{token} {{ color: var(--shep-status-{token}); }}" in style.SHELL_CSS
    # Never green for a child that did not complete.
    assert (token == "ok") == (status == "completed")
    assert tc.PILL_KIND[status] in tc.STATUS_MARK_OF_KIND
    assert html in fp.child_row_html(_child("disease", status), operator=True, products={})


def test_the_card_draws_one_row_per_child_escaped_without_a_path(root):
    status = _status(_child("disease", "completed", "20261028-1_ft-disease_a"),
                     _child("gene", "failed", "20261028-2_ft-gene_b", error=f"{TAG}\nTraceback"),
                     _child("patients_like_me", "queued"))
    html = fp.job_card_html(status, operator=False)
    assert "<img" not in html and "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "/w/demo" not in html and "Traceback" not in html        # the first line only
    rows = re.findall(r"<tr>(.*?)</tr>", html)
    assert len(rows) == 4                                          # the header and three children
    assert "Disease" in rows[1] and "Gene" in rows[2] and "Patients-like-me" in rows[3]
    assert "gatv2/20261028-1_ft-disease_a" in rows[1] and "not started yet" in rows[3]
    assert "after it ends" in rows[3]
    assert "base · GATv2 2026-10-01 00:00" in html and "bbbbbbbbbbbb" in html
    # The shared lock line (`renderers.phrase_line`): the lock, "Not shown:" and D8's phrase.
    assert "Not shown: " in rows[1] and 'data-why="d8"' in rows[1] and r.LOCK in rows[1]
    assert "Validation (Trainer)" in rows[0] and "Best save" in rows[0]
    cancelled = fp.job_card_html(_status(_child("gene", "cancelled")), operator=True)
    assert "never started" in cancelled and "no run" in cancelled


def test_the_card_says_the_starts_graph_backbone_in_the_fields_words_escaped():
    """Ops-wiring round, decision F1: the card names the freeze the start
    sent to every child (the runner's own record, `_Finetune.describe`), in
    the field's words, so the frozen control's children read as such while
    they run and after; a start that sent none is the recipe's, said so."""
    child = _child("disease", "running", "20261028-1_ft-disease_a")
    frozen = fp.job_card_html(_status(child, settings={"frozen_parts": "graph_side"}),
                              operator=False)
    line = ('<p class="shep-ft-from"><span class="shep-ft-k">Graph backbone</span> '
            'Frozen</p>')
    assert line in frozen and frozen.count("Graph backbone") == 1
    reference = fp.job_card_html(_status(child, settings={"num_epochs": 5}), operator=False)
    assert ('<span class="shep-ft-k">Graph backbone</span> Trained (reference)</p>'
            in reference)
    stated = fp.job_card_html(_status(child, settings={"frozen_parts": "none"}), operator=False)
    assert '<span class="shep-ft-k">Graph backbone</span> Trained</p>' in stated
    # A status without the settings (nothing sent) reads as the reference.
    bare = _status(child)
    del bare["finetune"]["settings"]
    assert "Trained (reference)" in fp.job_card_html(bare, operator=False)
    # Whatever the status holds is escaped.
    odd = fp.job_card_html(_status(child, settings={"frozen_parts": TAG}), operator=False)
    assert "<img" not in odd and "&lt;img src=x onerror=alert(1)&gt;" in odd


def test_the_cards_run_is_its_name_part_with_the_whole_id_in_its_title():
    """K6 closing smoke: the Run cell cut the id at 22ch ("gatv2/20261028-14001…"),
    hiding the run's name, which only a hover showed. The cell shows the name
    part (between the start time and the 6-hex id), the whole id in its title;
    a name (at most 40 characters, `slugify_run_name`) is shown whole: since
    T08-flow-6 it wraps where the card is narrow (its 40ch cap had kept it on
    one line, wider than the card), and since LR2a as the shared identifier
    does (`renderers.ident_html`: before its own separators, a token wider
    than its share inside a piece as the last resort), never cut to an
    ellipsis (the fit test below measures it)."""
    run = "20261028-140013_smoke-ft-patients-like-me_0e8106"
    row = fp.child_row_html(_child("patients_like_me", "completed", run), operator=False,
                            products={})
    # The shared identifier alone in its cell (LR4: no page grid or floor of its own).
    assert (f'<td><span class="shep-unit"><code class="shep-tok '
            f'shep-ident" title="gatv2/{run}"><span>smoke</span>') in row
    assert re.sub(r"<[^>]+>", "", re.findall(r"<td>(.*?)</td>", row)[2]) == (
        "smoke-ft-patients-like-me")
    assert "max-width: 22ch" not in fp.PAGE_CSS and "code.shep-ident" not in fp.PAGE_CSS
    # A directory not named by its start time is its whole id.
    odd = fp.child_row_html(_child("disease", "completed", "odd-run"), operator=False, products={})
    assert re.sub(r"<[^>]+>", "", re.findall(r"<td>(.*?)</td>", odd)[2]) == "gatv2/odd-run"


def test_the_best_save_is_the_runs_recorded_selection_never_a_file_name(root, monkeypatch):
    """The products of an ended child, for an operator: its run's best saves
    by the selection its files record (a task model's validation pooled MRR,
    higher is better), ties shared, read from the list's metadata (the file
    names here say otherwise), named by that metric with its direction
    under them; a min-mode monitor's lowest; an older run that records no
    selection says so, never a best."""
    from src.api.services import server_lists

    def item(filename, value, epochs, *, mode="max", selection=True, top=True):
        return server_lists.CheckpointItem(
            workspace="demo", architecture="gatv2", run="20261028-1_ft-disease_a",
            filename=filename, sha256="c" * 64, size_bytes=1, checkpoint_kind="training_state",
            epoch=epochs - 1, validation={"metric": "val_pooled_mrr", "value": value},
            dataset_fingerprint=None, trained_on_this_dataset=None, problem=None,
            completed_epochs=epochs, record="model", learning_stage="finetune", task="disease",
            selection={"monitor": "val_pooled_mrr", "mode": mode} if selection else None,
            in_best_k=top if selection else None)

    def listed(**kwargs):
        return server_lists.Listing((item("last.pt", 0.40, 5, top=False, **kwargs),
                                     item("model-04-0.9000.pt", 0.40, 4, **kwargs),
                                     item("model-02-0.9500.pt", 0.25, 2, **kwargs)))

    seen = []
    listing = [listed()]
    monkeypatch.setattr(server_lists, "list_checkpoints",
                        lambda *a, **k: seen.append((a, k)) or listing[0])
    monkeypatch.setattr(tc, "workspace_of_run", lambda run_dir: "demo")
    child = _child("disease", "completed", "20261028-1_ft-disease_a")
    products = fp.products_of(_status(child)["finetune"], {})
    assert seen == [(("demo", "gatv2"), {"task": "disease", "run": "20261028-1_ft-disease_a"})]
    (found,) = products.values()
    assert [entry["words"] for entry in found["best"]] == ["Latest save · 5 epochs completed",
                                                           "Best pooled MRR · 4 epochs completed"]
    html = fp.job_card_html(_status(child), operator=True, products=products)
    assert "Latest save · 5 epochs completed" in html and "Best pooled MRR · 4 epochs" in html
    assert ("Selection by validation pooled MRR (Trainer), higher is better" in html)
    assert "0.4000" in html and "Validation pooled MRR (Trainer)" in html
    assert "LP" not in re.sub(r"<[^>]+>", "", html), "a task model's figure is never LP's"
    assert "test" not in re.sub(r"<[^>]+>", "", html).lower().replace("latest", "")
    # Read once per child ending: the session's record is taken next time.
    assert fp.products_of(_status(child)["finetune"], products) == products and len(seen) == 1
    # A running child's products are not read.
    fp.products_of(_status(_child("disease", "running", "r"))["finetune"], {})
    assert len(seen) == 1
    # A min-mode monitor: the lowest is best, whatever the names say.
    listing[0] = listed(mode="min")
    (low,) = fp.products_of(_status(child)["finetune"], {}).values()
    assert [entry["words"] for entry in low["best"]] == ["Best pooled MRR · 2 epochs completed"]
    assert low["best"][0]["selection"].endswith("lower is better")
    # An older run whose files record no selection: no best, said so.
    listing[0] = listed(selection=False)
    older = fp.products_of(_status(child)["finetune"], {})
    (none,) = older.values()
    assert none["best"] == [] and none["recorded"] is False
    html = fp.job_card_html(_status(child), operator=True, products=older)
    assert "selection not recorded in its saved files" in html


def test_the_card_says_why_there_is_no_fine_tune_job():
    idle = fp.job_card_html({"status": "idle", "finetune": None}, operator=True)
    assert "No Fine-tune job since the server started" in idle
    cleared = fp.job_card_html({"status": "completed", "finetune": None}, operator=True)
    assert "the latest training job is a base or continued run" in cleared


# --------------------------------------------------------------------------- Start and Stop
class _Access:
    def __init__(self, allowed, condition="enabled"):
        self.allowed, self.condition = allowed, condition


def test_start_and_stop_follow_the_training_run_bars_states():
    child = _child("disease", "running", "r")
    idle = fp.actions_view({"status": "idle"}, access=_Access(True), gpu=None, confirming=False)
    # No reason beside an enabled Start (K6 closing smoke: the line beside it
    # spoke of Stop, which is in the job panel; the card says no job runs).
    assert (idle["start"], idle["stop"]) == (True, False) and idle["reason"] == ""
    # NEW-training-finetune-7: with no Fine-tune job, Stop is not drawn (the
    # run bar's rule, R-39); it was a visible, disabled Stop with no reason.
    assert idle["stop_reason"] == "" and idle["stop_shown"] is False
    refused = fp.actions_view({"status": "idle"}, access=_Access(False, "deployment_mode"),
                              gpu=None, confirming=False)
    assert (refused["start"], refused["stop"]) == (False, False)
    # The shared lock line (`renderers.phrase_line`), tied to Start (its ``data-for``).
    assert "Operator controls only" in refused["reason"] and r.LOCK in refused["reason"]
    assert 'data-for="ft_start"' in refused["reason"]
    assert refused["stop_shown"] is False and refused["stop_reason"] == ""
    # Stop is in the job panel, apart from Start: drawn and refused, it has
    # the reason beside it too (the lock is never without it, skill §3).
    refused_running = fp.actions_view(_status(child), access=_Access(False, "deployment_mode"),
                                      gpu=None, confirming=False)
    assert refused_running["stop_shown"] is True
    assert "Operator controls only</button>" in refused_running["stop_reason"]
    assert 'data-for="ft_stop"' in refused_running["stop_reason"]
    running = fp.actions_view(_status(child), access=_Access(True), gpu=None, confirming=False)
    assert (running["start"], running["stop"]) == (False, True) and running["stop_reason"] == ""
    assert running["stop_shown"] is True
    asking = fp.actions_view(_status(child), access=_Access(True), gpu=None, confirming=True)
    assert asking["stop"] is False and asking["stop_shown"] is True
    other = fp.actions_view({"status": "running"}, access=_Access(True), gpu=None,
                            confirming=False)
    assert (other["start"], other["stop"], other["stop_shown"]) == (False, False, False)
    assert r.need_words("a training job is running: Research › Training shows it") in (
        other["reason"])
    stopping = fp.actions_view({"status": "stopping"}, access=_Access(True), gpu=None,
                               confirming=False)
    assert r.need_words("a training job is stopping") in stopping["reason"]
    assert not stopping["start"] and stopping["stop_shown"] is False
    child_stopping = fp.actions_view({**_status(child), "status": "stopping"},
                                     access=_Access(True), gpu=None, confirming=False)
    assert child_stopping["stop_shown"] is True and child_stopping["stop"] is False
    assert r.need_words("this Fine-tune job is stopping") in child_stopping["stop_reason"]
    held = fp.actions_view({"status": "idle"}, access=_Access(True),
                           gpu={"text": f"GPU job: test run {TAG}"}, confirming=False)
    assert held["start"] is False and "<img" not in held["reason"]


def _words(html):
    """What a reader reads of `html`: its text, spaces collapsed."""
    return " ".join(re.sub(r"<[^>]+>", " ", html).split())


def test_starts_reason_is_its_causes_phrase_or_one_need_line():
    """R-WHY and SW-C11 (the owner's D6 of 2026-11-24, the lead's amendment 2): in every state
    that dims Start, the reason beside it is either its cause's keyed phrase (D8, the GPU lock's
    notice, the GPU held elsewhere: `renderers.reason_phrase`, naming Start in ``data-for``, so
    its ``aria-describedby`` points at it; the setup notice it locates is not in Start's bar) or
    one line in the page's words led by the need (`renderers.need_words`: a sentence, no
    control's name, never "disabled", no pointer and no parenthesis); with a dimmed Stop drawn,
    its reason the same. Fails on 9adb3c4: stopping said "Stopping: the job is ending. Start
    waits for it." (Start named, not led by the need), and another page's running job "(Research
    › Training)" in a parenthesis."""
    from src.webui.components.workspaces import lock_notice

    child = _child("disease", "running", "r")
    unset = {"text": "the GPU lock cannot be used", "test": False, "unset": True,
             "notice": lock_notice({"problem": "x", "unset": True})}
    broken = {"text": "the GPU lock cannot be used", "test": False, "unset": False,
              "notice": lock_notice({"problem": "x is a directory"}, operator=True)}
    idle = {"status": "idle"}
    states = {
        "read-only": (idle, _Access(False, "deployment_mode"), None, "d8"),
        "no workspaces folder": (idle, _Access(True), unset, "workspaces_root"),
        "GPU lock not usable": (idle, _Access(True), broken, "gpu_problem"),
        "GPU held elsewhere": (idle, _Access(True), {"text": "GPU job: test run"}, "gpu_busy"),
        "this start's child running": (_status(child), _Access(True), None, None),
        "another page's job running": ({"status": "running"}, _Access(True), None, None),
        "a job stopping": ({"status": "stopping"}, _Access(True), None, None),
        "this start's child stopping": ({**_status(child), "status": "stopping"}, _Access(True),
                                        None, None),
    }
    for name, (status, access, gpu, key) in states.items():
        view = fp.actions_view(status, access=access, gpu=gpu, confirming=False)
        assert view["start"] is False, name
        lines = [("Start", view["reason"], fp.START_ID)]
        if view["stop_shown"] and not view["stop"]:
            lines.append(("Stop", view["stop_reason"], fp.STOP_ID))
        for control, html, control_id in lines:
            words = _words(html).lstrip("○🔒 ").strip()
            phrase = re.search(r'<button type="button" class="shep-why" data-why="([^"]+)"[^>]*'
                               r'data-for="([^"]+)"', html)
            if phrase:
                # The cause's keyed phrase, naming its control, and nothing else beside it.
                assert phrase.group(1) == key and phrase.group(2) == control_id, (name, control)
                assert words == r.REASON_PHRASES[key], (name, control, words)
            else:
                assert key is None, (name, control, html)
                assert words == r.need_words(words), (name, control, words)
                assert not re.search(r"\bStart\b|\bStop\b|disabled|\bsee\b|[()]", words), (
                    name, control, words)


def test_at_first_use_the_form_says_the_missing_folder_once(monkeypatch, operator):
    """First use (the UI sweep of 2026-11-22: GB10-UI-02, B-10, R2): with no
    workspaces folder, the form's setup notice says it once, at the top of the
    form it empties: its state, what it means for Start, its next step a link
    to Settings › Data locations and the rest under "Details ›", the GPU
    lock's notice merged into it (it follows from the folder's). The
    identity, base and task lines say nothing of it, and Start's reason is a
    one-line relation to it. It drew the whole server sentence under Dataset
    (296 characters) and the GPU refusal beside Start (389), and the cause
    said three times."""
    from src.config.server_settings import (GPU_LOCK_NOT_CONFIGURED, GPU_LOCK_NOTICE,
                                            WORKSPACES_ROOT_NOT_SET, WORKSPACES_ROOT_NOTICE)

    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
    ws, _dataset, identity, _tasks, tasks_note = fp._open({}, None, [])
    assert ws["notice"]["key"] == "workspaces_root"
    bases_note = fp._on_finetune_bases(operator, ws, None)[3]
    card, _start, _stop, reason, stop_reason, _ask, setup, _cache = fp._card_view(
        {}, {}, operator, ws)
    screen = "".join((setup, identity, tasks_note, bases_note, reason, stop_reason, card))
    # Said once: one notice, its key once, its summary once; the GPU lock's
    # merged into it, never drawn apart.
    assert screen.count("data-notice=") == 1 and 'data-notice="workspaces_root"' in setup
    assert 'data-notice-also="gpu_lock"' in setup
    assert _words(screen).count(WORKSPACES_ROOT_NOTICE.summary) == 1
    assert GPU_LOCK_NOTICE.summary not in _words(screen)
    assert identity == tasks_note == ""
    # The empty Run and Checkpoint say their relation to it (the sweep's L7 check, C7: two
    # empty boxes that said nothing), never the notice again.
    assert 'data-notice-rel="workspaces_root"' in bases_note and "data-notice=" not in bases_note
    assert "Needs a workspaces folder" in _words(bases_note)
    # The notice: the state, the link, the why one click away. What it means
    # for Start is said once, by Start's relation (it said "Start is disabled
    # until one is chosen." too, the relation beside Start a line under it).
    assert 'data-shep-go="settings"' in setup and "disabled" not in _words(setup).lower()
    assert "Details ›" in setup
    # No long server sentence anywhere on the form.
    assert WORKSPACES_ROOT_NOT_SET not in screen and GPU_LOCK_NOT_CONFIGURED not in screen
    # Start's reason: the notice's phrase (R-WHY), on one line beside Start.
    assert 'data-why="workspaces_root"' in reason and "Details" not in reason
    assert _words(reason).endswith("Needs a workspaces folder")
    assert len(_words(reason)) < 100 and "disabled" not in _words(screen).lower()
    # A usable folder holding no workspace: no notice; the identity line says
    # what to do in its own words.
    assert fp.setup_html(None, None) == "" and fp.identity_html({"choices": []}) == (
        f'<p class="shep-muted">{r.e(fp.NO_WORKSPACE_YET)}</p>')


def test_starts_gpu_reason_is_one_line_relation_never_the_notice_again():
    """B-10, the text brief's §12: Start's GPU reason was "Start disabled —
    the GPU lock cannot be used (" and the whole refusal (389 characters)
    beside Start. Now: with the lock's notice said by the setup notice
    (`said_above`), the relation's one line ("(see above)", no Details); not
    said there, its own short words with the notice's why under "Details ›"
    (an operator's own for a lock set and not usable); a GPU job of the
    runner's own keeps the lock line's words. Escaped."""
    from src.webui.components.workspaces import lock_notice

    unset = {"text": "the GPU lock cannot be used", "test": False, "unset": True,
             "notice": lock_notice({"problem": "x", "unset": True})}
    above = fp.actions_view({"status": "idle"}, access=_Access(True), gpu=unset,
                            confirming=False, said_above=True)
    assert above["start"] is False and 'data-why="workspaces_root"' in above["reason"]
    assert _words(above["reason"]).endswith("Needs a workspaces folder")
    assert "<details" not in above["reason"] and "see above" not in above["reason"]
    # Said elsewhere or not: the same phrase (R-WHY: it brings the notice into view, or opens
    # its place in Settings when the screen does not draw it), never the notice again.
    apart = fp.actions_view({"status": "idle"}, access=_Access(True), gpu=unset,
                            confirming=False)
    assert apart["reason"] == above["reason"]
    broken = {"text": "the GPU lock cannot be used", "test": False, "unset": False,
              "notice": lock_notice({"problem": f"{TAG} is a directory"}, operator=True)}
    said = fp.actions_view({"status": "idle"}, access=_Access(True), gpu=broken,
                           confirming=False)
    # Set and not usable: its own cause, the GPU chip's reason (an operator reads the
    # problem there), never the problem's words beside Start.
    assert 'data-why="gpu_problem"' in said["reason"]
    assert _words(said["reason"]).endswith("GPU lock not usable")
    assert "<img" not in said["reason"] and "&lt;img" not in said["reason"]
    # The setup notice merges the lock's only while it follows from the folder's.
    folder = {"key": "workspaces_root", "kind": "neutral", "summary": "No workspaces folder.",
              "short": "no folder", "action": "", "target": "", "details": (), "ref": ()}
    assert 'data-notice-also="gpu_lock"' in fp.setup_html(folder, unset)
    assert "data-notice-also" not in fp.setup_html(folder, broken)
    assert fp.setup_html(None, unset) == ""


def test_start_and_stop_are_labelled_by_the_one_gated_rule(monkeypatch):
    """`_card_view` labels Start and Stop by `chips.gated` from this
    request's D8 answer: no lock while allowed; refused, disabled with the
    lock and D8's short reason beside each (Start's under the form, Stop's
    in the job panel)."""
    status = _status(_child("disease", "running", "r"))
    monkeypatch.setattr(fp.training_manager, "get_status", lambda: status)
    operator_mode(monkeypatch)
    card, start, stop, reason, stop_reason, confirm, _setup, _cache = fp._card_view(
        {}, {}, gradio_request())
    assert start["value"] == fp.START_LABEL and "🔒" not in start["value"]
    assert stop["value"] == fp.STOP_LABEL and stop["interactive"] is True
    assert "Operator controls only" not in reason + stop_reason
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE")
    card, start, stop, reason, stop_reason, confirm, _setup, _cache = fp._card_view(
        {}, {}, gradio_request())
    assert (start["value"], start["interactive"]) == (f"🔒 {fp.START_LABEL}", False)
    assert (stop["value"], stop["interactive"]) == (f"🔒 {fp.STOP_LABEL}", False)
    for line in (reason, stop_reason):
        assert "Operator controls only</button>" in line, line


def test_a_failed_childs_printed_line_names_no_server_path_for_any_request(monkeypatch,
                                                                          tmp_path):
    """The round's §8 (no error shows a server's path), as the Diagnosis
    drawer and Test's job card redact for every request: the card's failure
    line goes through the one redaction of a printed line
    (`training_console.printed_scrub`) for an operator too (the closing
    check found Training's banner showing an operator the absolute path)."""
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path))
    failed = _child("gene", "failed", "r",
                    error=f"train_model: refused: {tmp_path}/demo/node_features.pt could not "
                          "be parsed\nTraceback")
    monkeypatch.setattr(fp.training_manager, "get_status", lambda: _status(failed))
    operator_mode(monkeypatch)
    card = fp._card_view({}, {}, gradio_request())[0]
    assert str(tmp_path) not in card and "demo/node_features.pt" in card


def test_the_card_redacts_a_printed_line_whoever_draws_it(monkeypatch, tmp_path):
    """The closing review: the card's builders kept an unredacted default
    (``scrub=str``) beside the one redaction of a printed line, so a caller
    that left it out showed the absolute path; they redact themselves."""
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path))
    failed = _child("gene", "failed", "r",
                    error=f"train_model: refused: {tmp_path}/demo/node_features.pt could not "
                          "be parsed\nTraceback")
    for html in (fp.job_card_html(_status(failed), operator=True),
                 fp.child_row_html(failed, operator=False, products={})):
        assert str(tmp_path) not in html and "demo/node_features.pt" in html


def test_stop_asks_with_the_training_pages_stop_logic(monkeypatch):
    """One stop logic: the card's Stop and its confirmation are thin handlers
    of their own (D8 on each request; the deployment probe finds the run bar's
    Stop registered once), over the Training page's question and stop; Keep is
    the Training page's own."""
    import inspect

    demo, _ctx, by_id = _page()
    wired = {}
    for fn in demo.fns.values():
        for block, event in fn.targets:
            elem = next((b.elem_id for b in demo.blocks.values() if b._id == block), None)
            if elem in ("ft_stop", "ft_stop_confirm", "ft_stop_keep") and event == "click":
                wired[elem] = fn.fn
    assert wired == {"ft_stop": fp._on_finetune_stop_request, "ft_stop_confirm": fp._on_finetune_stop,
                     "ft_stop_keep": tc.close_stop_question}
    assert "tc.ask_stop(operator_access(request)" in inspect.getsource(fp._on_finetune_stop_request)
    assert "tc.confirm_stop(operator_access(request)" in inspect.getsource(fp._on_finetune_stop)
    status = _status(_child("disease", "running", "r"), _child("gene", "queued"))
    monkeypatch.setattr(tc.training_manager, "get_status", lambda: status)
    operator_mode(monkeypatch)
    text, mode = fp._on_finetune_stop_request(gradio_request(), {})
    assert mode["confirm"] == "j2" and "The queued Fine-tune children (Gene) will not start." in text
    monkeypatch.setattr(tc.training_manager, "stop_training", lambda job_id=None: {
        "success": True, "outcome": None, "cancelled_children": ["gene"]})
    notice, mode = fp._on_finetune_stop(gradio_request(), mode)
    assert "(Gene) were cancelled" in notice and mode["confirm"] is None


def test_the_cards_stop_never_reaches_another_pages_job(monkeypatch):
    """The card's Stop reaches a running Fine-tune child only. A base run
    started on Research › Training (it clears the Fine-tune status) is not
    asked about, and a confirmation, left from an earlier question or sent
    directly, never stops it."""
    operator_mode(monkeypatch)
    base = {"status": "running", "job_id": "base-job-9", "finetune": None}
    monkeypatch.setattr(tc.training_manager, "get_status", lambda: base)
    monkeypatch.setattr(tc.training_manager, "stop_training",
                        lambda job_id=None: pytest.fail("the card's Stop stopped another page's job"))
    text, mode = fp._on_finetune_stop_request(gradio_request(), {})
    assert mode["confirm"] is None and "Nothing to stop: no Fine-tune child is running." in text
    assert not tc.confirming(base, mode)
    for asked in ({"confirm": "j2"}, {"confirm": "base-job-9"}, {}):
        notice, mode = fp._on_finetune_stop(gradio_request(), asked)
        assert "Not stopped" in notice and mode["confirm"] is None, asked
    assert fp.running_child(base) is None
    assert fp.running_child(_status(_child("disease", "running", "r"))) == "j2"
    # A child the status still lists while another job runs is not reached.
    stale = {**_status(_child("disease", "running", "r")), "job_id": "base-job-9"}
    assert fp.running_child(stale) is None
    assert fp.actions_view(stale, access=_Access(True), gpu=None, confirming=False)["stop"] is False


# --------------------------------------------------------------------------- the page contract
def test_the_page_polls_on_the_slow_timer_without_the_queue_only_when_shown(monkeypatch):
    demo, ctx, by_id = _page()
    ticks = [fn for fn in demo.fns.values() if any(t[1] == "tick" for t in fn.targets)]
    assert [fn.fn for fn in ticks] == [fp._poll]
    (tick,) = ticks
    assert tick.targets == [(ctx.timer_slow._id, "tick")] and tick.queue is False
    assert tick.inputs[0] is ctx.location and tick.show_progress == "hidden"
    monkeypatch.setattr(fp.training_manager, "get_status",
                        lambda: pytest.fail("a tick on another page read the status"))
    quiet = fp._poll("training", {}, {}, gradio_request())
    assert quiet[:-1] == (gr.update(),) * fp.CARD_OUTPUTS
    assert fp.notify.read_marks(quiet[-1]) is not None     # the Fine-tune jobs' marks, every page
    assert not [b for b in demo.blocks.values() if isinstance(b, gr.Timer)
                and b not in (ctx.timer_fast, ctx.timer_slow)]


def test_opening_the_page_answers_starts_gate_before_reading_the_bases():
    """Verification of fcc3dea (V-RB2-2): for a read-only viewer, Start
    showed "▸ Start" with no lock and no reason for 3.3-3.6 s after the
    page opened (1.5-1.8 s after its requests were answered and its drawing
    still): its gated label came only from the card, the fifth step of the
    opening chain, after the bases, the chosen base and the task settings.
    The card (Start's lock and reason, D8's answer for the request, which
    needs no base) is now the step right after the page's own. Fails on
    fcc3dea."""
    demo, ctx, _by_id = _page()
    fns = list(demo.fns.values())
    (opened,) = [fn for fn in fns if fn.fn is fp._open]
    chain, step = [], opened
    while True:
        after = [fn for fn in fns if fn.trigger_after == step._id]
        if not after:
            break
        (step,) = after
        chain.append(step.fn.__name__ if step.fn is not None else None)
    assert chain[0] == "_refresh_card", chain
    assert chain[1:4] == ["_on_finetune_bases", "_on_base_chosen", "_on_task_view"], chain


def test_run_name_takes_the_name_role_and_the_numbers_theirs():
    """R-WIDTH (the owner's D12 of 2026-11-24): a field's width comes from its role, never the
    page's share of a row. Run name is a name (the shared ``shep-w-name``: its box at most a
    name's token wide, white space beside it in a wide cell); Epochs and Seed are numbers
    (``shep-w-num``, given by `training_console.setting_field`). Fails on 9adb3c4: Run name
    had no role and took the whole of its cell (305 px at 1850 x 960 against the role's
    274)."""
    _demo, _ctx, by_id = _page()
    assert "shep-w-name" in (by_id["ft_run_name"].elem_classes or []), by_id["ft_run_name"]
    for name in ("num_epochs", "seed"):
        assert tc.NUMBER_ROLE in (by_id[f"ft_{name}"].elem_classes or []), name


def test_the_page_follows_the_contract():
    from src.webui.app import PAGE_CSS, PAGES, mount_options

    demo, _ctx, by_id = _page()
    assert fp.PAGE == shell.FINETUNE and PAGES[shell.FINETUNE] is fp.create_finetune_page
    assert fp._PAGE == "#" + shell.page_elem_id(shell.FINETUNE)
    assert fp.PAGE_CSS in PAGE_CSS and fp.PAGE_CSS in mount_options()["head"]
    for value in re.findall(r"font-size:\s*([0-9.]+)px", fp.PAGE_CSS):
        assert float(value) >= 14, value
    assert not re.search(r"#[0-9a-fA-F]{3,6}\b(?!-)", fp.PAGE_CSS.replace("#fff", "")), (
        "a status colour outside the tokens")
    ids = [b.elem_id for b in demo.blocks.values() if getattr(b, "elem_id", None)]
    own = [i for i in ids if not i.startswith("shep-")]
    assert own and all(i.startswith("ft_") for i in own), own
    for elem_id, (title, text) in fp.FIELD_HELP.items():
        assert by_id[elem_id].label == title, elem_id
        assert len(text.split("\n", 1)[0]) <= 180, elem_id
    assert set(fp.FIELD_HELP) >= {"ft_dataset", "ft_run", "ft_checkpoint", "ft_tasks",
                                  "ft_num_epochs", "ft_seed", "ft_frozen_parts", "ft_device",
                                  "ft_run_name"}
    # Every field the page offers, each the one field of its setting at the
    # value the run takes without it (`built_values`: the recipe's finetune
    # values, else this build's defaults); the freeze's options the field
    # spec's values, shown by their words.
    from src.config.recipe import FINETUNE
    from src.config.training_fields import by_name

    assert fp.FINETUNE_FIELDS == fp.COMMON_SHOWN + fp.MORE_FIELDS + fp.TASK_FIELDS
    assert {f"ft_{name}" for name in fp.FINETUNE_FIELDS} <= set(by_id)
    assert {f"ft_{name}" for name in fp.FINETUNE_FIELDS} <= set(fp.FIELD_HELP)
    assert (by_id["ft_num_epochs"].value, by_id["ft_seed"].value) == (
        FINETUNE["num_epochs"], FINETUNE["seed"])
    assert by_id["ft_num_epochs"].precision == 0 and by_id["ft_seed"].precision == 0
    assert by_id["ft_early_stopping_patience"].value == "off"
    assert by_id["ft_num_neighbors"].value == "15, 10, 5"
    frozen = by_id["ft_frozen_parts"]
    assert isinstance(frozen, gr.Radio) and frozen.value == FINETUNE["frozen_parts"] == "none"
    assert frozen.choices == [(r.setting_words("frozen_parts", value), value)
                              for value in by_name("frozen_parts").choices]
    assert [words for words, _ in frozen.choices] == ["Trained", "Frozen"]
    # The common settings in view without opening anything, the hop list in
    # the row under them beside its note (offered for any task set); the rest
    # under "More settings"; a task's own settings in their own section,
    # hidden until one task is chosen; nothing of the base's.
    def parents_of(block):
        out, seen = [], block
        while getattr(seen, "parent", None) is not None:
            seen = seen.parent
            out.append(seen)
        return out

    def accordion(name):
        found = [b for b in parents_of(by_id[f"ft_{name}"]) if isinstance(b, gr.Accordion)]
        return found[0].elem_id if found else None

    assert [accordion(name) for name in fp.COMMON_SHOWN] == [None] * 3
    assert {accordion(name) for name in fp.MORE_FIELDS} == {"ft_more"}
    assert {accordion(name) for name in fp.TASK_OWN_FIELDS} == {"ft_task_more"}
    assert [accordion(name) for name in fp.ANY_TASKS] == [None]
    assert by_id["ft_more"].label == "More settings" and by_id["ft_more"].open is False
    assert by_id["ft_task_more"].visible is False
    def row(elem_id):
        return next(b for b in parents_of(by_id[elem_id]) if isinstance(b, gr.Row))

    assert row("ft_hops_note") is row("ft_num_neighbors") is by_id["ft_hops_row"]
    assert by_id["ft_hops_row"].visible is False                     # until a task is chosen
    # Its row directly under the common settings' (and the freeze note).
    form = list(row("ft_num_epochs").parent.children)
    assert form.index(by_id["ft_hops_row"]) == form.index(row("ft_num_epochs")) + 2
    assert form[form.index(row("ft_num_epochs")) + 1] is by_id["ft_freeze_note"]
    # The base form's one line on what the operator set, beside Reset.
    assert row("ft_setby") is row("ft_reset")
    assert by_id["ft_setby"].value == fp.set_by_html(
        (), dict(zip(fp.FINETUNE_FIELDS, fp.start_values(()), strict=True)), [])
    assert by_id["ft_reset"].value == "Reset to reference"
    for gone in ("ft_split_seed", "ft_model_spec"):
        assert gone not in by_id
    # The dataset with its identity beside it, and Run → Checkpoint side by
    # side with the list's Refresh, so the common settings come into view at
    # the deployment window (each row wraps on a narrow form).
    assert row("ft_identity") is row("ft_dataset")
    assert row("ft_run") is row("ft_checkpoint") is row("ft_refresh")
    # Start and why it is off, one bar (B-10, the skill's §2): Start at the
    # bar's top, its reasons (one-line relations: the GPU lock's, the hop
    # note's pointer) a column beside it that goes under it when the row is
    # narrow; what Start would refuse and a refusal (sentences) notes the
    # bar's width under it, never a column beside the button. Stop the same.
    bar = row("ft_start")
    assert bar is row("ft_notice") is row("ft_reason") is row("ft_refused")
    assert "shep-bar" in bar.elem_classes and by_id["ft_start"].parent is bar
    why = by_id["ft_reason"].parent
    assert isinstance(why, gr.Column) and "shep-ft-start-why" in why.elem_classes
    assert why.parent is bar and by_id["ft_hops_warn"].parent is why
    for note in ("ft_refused", "ft_notice"):
        assert by_id[note].parent is bar and "shep-bar-note" in by_id[note].elem_classes, note
    assert row("ft_stop_notice") is row("ft_stop") and "shep-bar" in row("ft_stop").elem_classes
    assert "shep-bar-note" in by_id["ft_stop_notice"].elem_classes
    starts = re.search(r"\.shep-ft-start-row, [^{]*\{\{?([^}]*)\}", fp.PAGE_CSS).group(1)
    assert "align-items: baseline" in starts and "center" not in starts
    # The setup notice first in the form's body (a stack), over both columns.
    body = by_id["ft_form_bd"]
    assert body.children[0] is by_id["ft_setup"] and "shep-stack" in body.elem_classes
    assert f"{fp._PAGE} #ft_setup:not(:has(.shep-nb))" in fp.PAGE_CSS
    # Panels sized by what they hold (M4: a basis, a share, a minimum, in
    # rem; no `scale=`), the form's columns by what each holds on a line.
    for panel in ("shep-ft-form", "shep-ft-job"):
        assert "shep-sized" in by_id[panel].elem_classes, panel
        sized = re.search(rf"#{panel} \{{\{{?([^}}]*)\}}", fp.PAGE_CSS).group(1)
        for prop in ("--shep-panel-basis", "--shep-panel-grow", "--shep-panel-min"):
            assert prop in sized, (panel, prop)
        assert "px" not in sized, sized
    # Field rows wrap whole fields; a choice group in one is whole or one
    # option per line (the shared rule).
    for name in ("num_epochs", "device"):
        assert "shep-fields" in row(f"ft_{name}").elem_classes, name
    # The note starts empty (Trained) and is hidden while empty; the field's
    # change redraws it; Start takes the fields in `FINETUNE_FIELDS` order.
    assert by_id["ft_freeze_note"].value == ""
    assert f"{fp._PAGE} #ft_freeze_note:not(:has(p))" in fp.PAGE_CSS
    fns = list(demo.fns.values())
    (note,) = [fn for fn in fns if fn.fn is fp.freeze_note_html]
    assert note.targets == [(frozen._id, "change")]
    assert note.inputs == [frozen] and note.outputs == [by_id["ft_freeze_note"]]
    (start,) = [fn for fn in fns if fn.fn is fp._on_finetune_start]
    assert start.inputs[-len(fp.FINETUNE_FIELDS):] == [
        by_id[f"ft_{name}"] for name in fp.FINETUNE_FIELDS]
    assert start.outputs == [by_id["ft_notice"], by_id["ft_stop_notice"], by_id["ft_refused"]]
    # Explicit is what the operator touched (decision S2): each field's input
    # (never its change) adds it to the form's record in the browser (the
    # shared `record_touches`, the input's one listener; the rest is chained
    # after it), which Start's own request carries.
    touched = start.inputs[-len(fp.FINETUNE_FIELDS) - 1]
    assert touched is by_id["ft_touched"] and isinstance(touched, gr.JSON)
    assert touched.visible is False and touched.value == []
    fields = [by_id[f"ft_{name}"] for name in fp.FINETUNE_FIELDS]
    setby, refused = by_id["ft_setby"], by_id["ft_refused"]
    # Start carries the Dataset and Run selects as the reader sees them
    # (OPS-C-R2), then the session's workspace and parent list.
    assert start.inputs[:2] == [by_id["ft_dataset"], by_id["ft_run"]]
    parents_state = start.inputs[3]
    for name in fp.FINETUNE_FIELDS:
        field = by_id[f"ft_{name}"]
        (first,) = [fn for fn in fns if (field._id, "input") in fn.targets]
        # The record first, then one listener chained after it: two that each
        # send the last value ("always_last") retrigger each other in the
        # browser.
        (line,) = [fn for fn in fns if fn.trigger_after == first._id and fn.fn is not None]
        assert first.fn is None and first.inputs == [touched] == first.outputs
        assert first.js == tc.TOUCH_JS.replace("{key}", json.dumps(name))
        assert first.queue is False
        assert line.queue is False and line.trigger_mode == "always_last"
        if name in fp.ANY_TASKS:
            # The hop list's: the line, its note and the note's pointer.
            assert line.fn is fp._on_hops_input
            assert line.inputs == [by_id["ft_tasks"], by_id["ft_checkpoint"], parents_state,
                                   touched, *fields]
            assert line.outputs == [setby, refused, by_id["ft_hops_note"], by_id["ft_hops_warn"]]
            continue
        # Then the line and what Start would refuse beside it, as the base
        # form's fields say their line.
        assert line.outputs == [setby, refused]
        assert line.inputs == [by_id["ft_tasks"], touched, *fields]
        # Said from the record as it is (it holds the key by then).
        assert line.fn is fp._on_field_input
        assert line.fn(["gene"], ["x", name], *fp.start_values(["gene"]))[0] == fp.set_by_html(
            ["gene"], dict(zip(fp.FINETUNE_FIELDS, fp.start_values(["gene"]), strict=True)),
            ["x", name])
    # No record on the server: nothing a field's or the tasks' input answers
    # writes it, and no State either.
    tasks_id = by_id["ft_tasks"]._id
    writers = [fn for fn in fns if any(t[1] == "input" and t[0] in {f._id for f in fields}
                                       | {tasks_id} for t in fn.targets)]
    inputs = [*writers, *(fn for fn in fns if fn.trigger_after in {w._id for w in writers})]
    assert not [fn for fn in inputs if fn.fn is not None and (
        touched in fn.outputs or any(isinstance(b, gr.State) for b in fn.outputs))]
    # The tasks: the operator's change first drops a task's own settings
    # from the record, in the browser (`record_drops`, the input's one
    # listener), then (chained after it) starts them again and says the line;
    # any change redraws the section.
    (drop,) = [fn for fn in fns if (tasks_id, "input") in fn.targets]
    (restart,) = [fn for fn in fns if fn.trigger_after == drop._id]
    assert drop.fn is None and drop.inputs == [touched] == drop.outputs
    assert drop.js == tc.DROP_JS.replace("{keys}", json.dumps(sorted(fp.TASK_OWN_FIELDS)))
    assert drop.queue is False and drop.trigger_mode == "multiple"
    assert restart.fn is fp._on_tasks_input
    assert restart.inputs == [by_id["ft_tasks"], touched, *fields]
    assert restart.outputs == [*(by_id[f"ft_{name}"] for name in fp.TASK_FIELDS), setby, refused]
    views = [fn for fn in fns if fn.fn is fp._on_task_view]
    assert any((tasks_id, "change") in fn.targets for fn in views)
    assert all(fn.outputs[:2] == [by_id["ft_task_more"], by_id["ft_hops_row"]]
               for fn in views)
    # The hop note's pointer beside Start, said with the note (review of B2).
    assert row("ft_hops_warn") is row("ft_start")
    assert all(fn.outputs[-1] is by_id["ft_hops_warn"] for fn in views)
    (hop_input,) = [fn for fn in fns if fn.fn is fp._on_hops_input]
    assert hop_input.outputs[1:] == [refused, by_id["ft_hops_note"], by_id["ft_hops_warn"]]
    # What Start would refuse, beside Start (NEW-training-finetune-6).
    assert row("ft_refused") is row("ft_start")
    # Reset to reference: the record, the line and every field, then the
    # hop note again for the tasks.
    (reset,) = [fn for fn in fns if fn.fn is fp._on_finetune_reset]
    assert reset.targets == [(by_id["ft_reset"]._id, "click")]
    assert reset.inputs == [by_id["ft_tasks"]] and reset.queue is False
    assert reset.outputs == [touched, setby, refused, *fields]
    assert any(fn.fn is fp._on_task_view and (by_id["ft_reset"]._id, "click") not in fn.targets
               and fn.trigger_after == reset._id for fn in fns)
    (guards,) = [fn for fn in fns if fn.fn is fp._on_guards]
    assert {block.elem_id for block in guards.outputs} == {
        "ft_warmup_steps", "ft_min_lr_ratio", "ft_amp_dtype"}


#: The first-use walk's windows for this page (B-10; the L0 report's §7): the
#: owner's, a short laptop where Start stood centred against its refusal, and
#: a phone, where the reason goes under Start.
FIRST_USE_SIZES = ((1850, 960), (1280, 720), (1440, 1600))

#: What the first-use walk reads of Start's bar at each stop: Start, its bar,
#: the first line of its reason's words (a range over them, as drawn) and the
#: notices drawn on the page.
_START_ROW_JS = r"""() => {
  const box = (e) => { const b = e.getBoundingClientRect();
                       return { top: b.top, bottom: b.bottom, left: b.left, right: b.right }; };
  const drawn = (e) => !!e && e.getClientRects().length > 0;
  const start = document.querySelector('#ft_start');
  const words = document.querySelector('#ft_reason .shep-nb-rel .shep-nb-text');
  let first = null;
  if (drawn(words)) {
    const range = document.createRange();
    range.selectNodeContents(words);
    const rects = [...range.getClientRects()].filter((r) => r.width > 0);
    first = rects.length ? { top: rects[0].top, bottom: rects[0].bottom, left: rects[0].left } : null;
  }
  return { start: box(start), bar: box(start.closest('.shep-ft-start-row')), first,
           notices: [...document.querySelectorAll('#shep-page-finetune [data-notice]')]
             .filter(drawn).map((e) => e.getAttribute('data-notice')) };
}"""


def test_at_first_use_start_stands_on_its_bar_and_the_notice_is_said_once(tmp_path):
    """B-10 and the L0 report's §7 (the UI sweep of 2026-11-22), in a browser
    (Node and Playwright, skipped without), the service at first use (no
    workspaces folder, no registry: `browser.walk_state`), at the owner's
    window, a short laptop and a phone: the setup notice drawn, and the shared layout rules'
    gate (`browser.layout_problems`, every rule asked: the review of LR1 found only the four
    shape rules asked, all visual review, so the assertion could never fail, and 1440 x 1600,
    in no shared walk, had no gate at all). Their shapes are visual review since LR1a and LR1f (the
    PLAN's §5.2; reported with the stop's screenshot, never failed, recorded before the gate is
    asserted so a gate failure skips no entry): no text of 100 characters
    or more beside a field or button, no control centred in a row much taller than itself, no
    choice group leaving one option alone, each notice once (``beside``, ``centred``,
    ``orphan``, ``notice-repeat``), and Start at its bar's top with its reason's first line
    beside it on its line, or under it (``shape-pin``, ``reason-place``). Was a failure on
    8e4c7b6: the dataset sentence beside the fields, the 389-character refusal beside Start,
    Start centred in its 105 px row at 1280."""
    from tests.fixtures.browser import (layout_problems, layout_stops, node_with_playwright,
                                        walk_state)

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    seen = walk_state("first_use", tmp_path, layout_stops(("finetune",), FIRST_USE_SIZES),
                      extra_js=_START_ROW_JS)
    assert [stop["size"] for stop in seen] == [f"{w}x{h}" for w, h in FIRST_USE_SIZES]
    from tests.fixtures.review import finding, record

    # Where Start and its reason stand is a shape (LR1f): reported, never failed.
    shapes = []
    for stop in seen:
        at, facts = stop["size"], stop["extra"]
        start, bar, first = facts["start"], facts["bar"], facts["first"]
        if first is None:
            continue
        if abs(start["top"] - bar["top"]) > 1:
            shapes.append(finding("shape-pin", f"Start {start['top'] - bar['top']:.1f} px under its bar's top",
                                  where=f"finetune {at}", stop=stop))
        middle = (first["top"] + first["bottom"]) / 2
        beside = first["left"] >= start["right"] and start["top"] <= middle <= start["bottom"]
        on_line = first["top"] < start["bottom"]
        if (on_line and not beside) or (not on_line and first["left"] >= start["right"]):
            shapes.append(finding("reason-place", "Start's reason is neither beside it on its line nor under it",
                                  where=f"finetune {at}", stop=stop))
    record(shapes)
    found = layout_problems(seen, pages=("finetune",))
    for stop in seen:
        at, facts = stop["size"], stop["extra"]
        assert facts["notices"] == ["workspaces_root"], (at, facts)
        assert facts["first"] is not None, (at, facts)
    assert found == [], found


#: **The main flow's windows** (D3/D8/R2, the owner's decisions of 2026-11-24): the owner's two
#: windows, a laptop and the display floor.
MAIN_FLOW_SIZES = ((1850, 960), (1550, 830), (1366, 768), (1280, 720))

#: What the main-flow walk reads at each stop: the form's scroll region (its box clipped by the
#: window, its scroll, and the fade its cue draws over its foot while more lies under it), each
#: Tasks option's box, and each parent select's chosen option (its whole text, and whether the
#: box shows it whole: the shell's titled-ellipsis measure).
_MAIN_FLOW_JS = r"""() => {
  const body = document.querySelector('#ft_form_bd');
  const b = body.getBoundingClientRect();
  const masked = body.hasAttribute('data-shep-more') && !body.hasAttribute('data-shep-more-edge');
  const fade = masked ? parseFloat(getComputedStyle(body).getPropertyValue('--shep-more-fade')) || 0 : 0;
  const view = { top: Math.max(b.top, 0), bottom: Math.min(b.bottom, innerHeight) - fade,
                 left: Math.max(b.left, 0), right: Math.min(b.right, innerWidth) };
  const tasks = [...document.querySelectorAll('#ft_tasks input[type=checkbox]')].map((input) => {
    const r = (input.closest('label') || input).getBoundingClientRect();
    return { top: r.top, bottom: r.bottom, left: r.left, right: r.right,
             text: (input.closest('label') || input).innerText.trim() };
  });
  const select = (id) => {
    const input = document.querySelector(`#${id} input[role="combobox"]`);
    return input ? { value: input.value, whole: input.scrollWidth <= input.clientWidth + 1 } : null;
  };
  return { scrollTop: body.scrollTop, view, tasks, run: select('ft_run'),
           checkpoint: select('ft_checkpoint'),
           facts: [...document.querySelectorAll('#ft_base [data-fact]')].map((e) => e.getAttribute('data-fact')) };
}"""


def test_tasks_are_in_view_with_a_parent_chosen_at_the_owner_windows_and_the_floor(root, tmp_path):
    """**The main flow** (D3, D8 and R2, the owner's decisions of 2026-11-24: choose the data and
    the parent, a compact parent summary, then Tasks, then the settings; the owner asked for a
    check that Tasks can be found, not a blank-space rule). The service itself, configured on the
    demo workspace with its listed bases, an operator, the page opened with its default parent
    chosen, at 1850 x 960, 1550 x 830, 1366 x 768 and 1280 x 720: the parent's stage facts are
    drawn, and every Tasks option lies inside the form's scroll region as it is shown, its
    scroll at the top (inside its box clipped by the window, above the fade its cue draws while
    more lies under it). Fails on 9adb3c4 at 1366 x 768 and 1280 x 720, where the parent's nine
    rows and the list's line put the Tasks under the region's edge. **One glance** (the lead's
    amendment 5): the Run and Checkpoint selects each show their whole chosen option at those
    windows, since the summary's line leaves the name and the save to them."""
    from tests.fixtures.browser import (layout_stops, node_with_playwright, state_settings,
                                        walk_ui)
    from tests.fixtures.served_page import served_service

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    settings = {**state_settings("first_use", tmp_path / "data"),
                "SHEPHERD_WORKSPACES_ROOT": str(root)}
    with served_service(tmp_path / "service", settings) as page:
        seen = walk_ui(page, tmp_path, layout_stops(("finetune",), MAIN_FLOW_SIZES),
                       extra_js=_MAIN_FLOW_JS)
    assert [stop["size"] for stop in seen] == [f"{w}x{h}" for w, h in MAIN_FLOW_SIZES]
    # Every Tasks option in view, at every window (each one out of view named).
    out = [(stop["size"], box["text"], box, stop["extra"]["view"])
           for stop in seen for box in stop["extra"]["tasks"]
           if not (stop["extra"]["view"]["top"] <= box["top"]
                   and box["bottom"] <= stop["extra"]["view"]["bottom"]
                   and stop["extra"]["view"]["left"] <= box["left"]
                   and box["right"] <= stop["extra"]["view"]["right"])]
    assert out == [], out
    for stop in seen:
        at, facts = stop["size"], stop["extra"]
        assert len(facts["tasks"]) == len(fp.TASKS) and facts["scrollTop"] == 0, (at, facts)
        # The default parent is chosen and its stage facts are drawn.
        assert facts["run"]["value"] and facts["checkpoint"]["value"], (at, facts)
        assert facts["facts"][:2] == ["fingerprint", "trained_on"], (at, facts)
    # One glance (the lead's amendment 5): the line leaves the parent's name and its save to the
    # Run and Checkpoint selects over it, so each shows its whole chosen option at every window
    # (never cut to the shell's titled ellipsis).
    cut = [(stop["size"], name, stop["extra"][name]) for stop in seen
           for name in ("run", "checkpoint") if not stop["extra"][name]["whole"]]
    assert cut == [], cut


#: The Fine-tune page served whole (the shell's layout and style sheets), the
#: job card drawn by the page's own poll from the runner's status: at each
#: window, once the card names `WORD` (the state the test serves), the form
#: the card draws (its table, or each child's summary list) and every piece
#: of it (a cell; a list's title, key and value) measured where the browser
#: draws it; each child as the table holds it and as its list holds it,
#: whichever is drawn; and how many lines each figure takes.
_CARD_FIT_JS = r"""
const { chromium } = require('playwright');
const SIZES = [[1850, 960], [1536, 760], [1440, 1600], [1280, 900], [1280, 720]];
(async () => {
  const [url, word] = [process.argv[2], process.argv[3]];
  const browser = await chromium.launch();
  const out = {};
  for (const [w, h] of SIZES) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h },
                                                   deviceScaleFactor: 1 })).newPage();
    await page.goto(url);
    await page.click('#shep-tab-research-button', { force: true });
    await page.waitForSelector('#shep-tab-research-button[aria-selected="true"]');
    await page.click('#shep-page-finetune-button', { force: true });
    await page.waitForSelector('#shep-page-finetune-button[aria-selected="true"]');
    await page.waitForFunction((word) => {
      const t = document.querySelector('#ft_card .shep-ft-card');
      return !!t && t.innerText.includes(word);
    }, word, { timeout: 60000 });
    // Another host's text metrics, standing in (argv 5): the card's words a little wider.
    if (process.argv[5]) await page.addStyleTag({ content: process.argv[5] });
    // Drawn and still: the card's box the same over two frames.
    await page.evaluate(async () => {
      const box = () => JSON.stringify(document.querySelector('#ft_card').getBoundingClientRect());
      let last = null;
      for (let i = 0; i < 60; i++) {
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const now = box();
        if (now === last) return;
        last = now;
      }
    });
    if (process.argv[4]) await page.screenshot({ path: `${process.argv[4]}-${w}x${h}.png` });
    out[`${w}x${h}`] = await page.evaluate(() => {
      const rect = (el) => { const b = el.getBoundingClientRect();
                             return { left: b.left, right: b.right, width: b.width }; };
      const drawn = (el) => el.getClientRects().length > 0;
      const words = (el) => el.textContent.replace(/\s+/g, ' ').trim();
      // A head's or a key's own words, without its ⓘ.
      const own = (el) => [...el.childNodes].filter((n) => n.nodeType === 3)
        .map((n) => n.textContent).join('').replace(/\s+/g, ' ').trim();
      const card = document.querySelector('#ft_card .shep-ft-card');
      const table = card.querySelector('.shep-ft-table');
      // The table's own narrowest (its min-content width), whichever form is drawn.
      const style = table.getAttribute('style');
      table.setAttribute('style', 'position:absolute !important;visibility:hidden !important;'
        + 'display:table !important;width:min-content !important;');
      const narrowest = table.getBoundingClientRect().width;
      if (style === null) table.removeAttribute('style'); else table.setAttribute('style', style);
      const lists = [...card.querySelectorAll('.shep-ft-child')];
      const form = drawn(table) ? 'table' : (lists.length && lists.every(drawn) ? 'list' : 'none');
      const shown = form === 'table' ? [table] : lists;
      const pieces = form === 'table' ? [...table.querySelectorAll('th, td')]
        : lists.flatMap((list) => [...list.querySelectorAll('h3, dt, dd')]);
      const body = document.querySelector('#ft_job_bd');
      const cells = pieces.map((cell) => {
        const b = cell.getBoundingClientRect();
        // Anything in the piece that shows less than it holds (an ellipsis,
        // a clipped box): its text is cut.
        const cut = [...cell.querySelectorAll('*')].filter((el) =>
          getComputedStyle(el).overflowX !== 'visible' && el.scrollWidth > el.clientWidth + 1)
          .map((el) => ({ what: el.tagName + ' ' + el.textContent.trim(), title: el.title }));
        return { text: cell.innerText.replace(/\s+/g, ' ').trim(), left: b.left, right: b.right, cut };
      });
      // Each figure drawn (0.8400) and the lines it takes.
      const numbers = [];
      const walk = document.createTreeWalker(card, NodeFilter.SHOW_TEXT);
      for (let n = walk.nextNode(); n; n = walk.nextNode()) {
        if (!drawn(n.parentElement)) continue;
        for (const m of n.textContent.matchAll(/\d+\.\d+/g)) {
          const range = document.createRange();
          range.setStart(n, m.index);
          range.setEnd(n, m.index + m[0].length);
          numbers.push({ figure: m[0], lines: new Set([...range.getClientRects()]
            .map((r) => Math.round(r.top))).size });
        }
      }
      return { form, narrowest, card: rect(card), shown: shown.map(rect),
               heads: [...table.querySelectorAll('th')].map(own),
               rows: [...table.tBodies[0].rows].map((tr) => [...tr.cells].map(words)),
               lists: lists.map((list) => ({ title: words(list.querySelector('h3')),
                                             keys: [...list.querySelectorAll('dt')].map(own),
                                             values: [...list.querySelectorAll('dd')].map(words) })),
               panel: rect(document.querySelector('#shep-ft-job')),
               body: { sw: body.scrollWidth, cw: body.clientWidth },
               page: { sw: document.scrollingElement.scrollWidth, vw: innerWidth }, cells, numbers };
    });
    await page.close();
  }
  await browser.close();
  console.log(JSON.stringify(out));
})();
"""


#: Another host's text metrics, standing in: the job card's words a little
#: wider than this host draws them (OPS-FIX-R2; the reviewer's host drew the
#: ended children's table 412 px where this one draws it 396.8 px, in the same
#: monospace for the run names, so the stand-in widens the card's proportional
#: text and leaves the run names' monospace as drawn).
WIDER_TEXT = ("#ft_card .shep-ft-card { letter-spacing: 0.04em; } "
              "#ft_card .shep-ft-card code { letter-spacing: normal; }")


def test_the_job_cards_table_fits_its_card_with_every_cell_whole(root, monkeypatch, tmp_path):
    """T08-flow-6 (the WebUI skill §2, §5): at 1850 x 960 the job card's table
    was wider than its card (659 px in 515, its right edge at 1961 px against
    the panel's 1834), "Validation (Trainer)" and its value cut at the
    panel's edge, no scroll bar: its heads were kept on one line and its run
    name never wrapped. In a real browser (skipped without Node and
    Playwright), the page served whole and its card drawn by its own poll
    from the runner's status, while the child runs and once it is done (its
    best saves, their selection and the Trainer's figure), at 1850 x 960,
    1536 x 760 and 1440 x 1600: the table sits inside its card, every cell
    inside the panel, nothing in a cell cut (no ellipsis), no sideways page
    or panel scroll. Fails on e0e4237. A run name with no hyphen to wrap at
    (one word of 40 characters, the longest a name may be; its child ended,
    with its best saves) and the whole id of a directory not named by its
    start time made the table wider than its card again (the review of
    a6aae90; here 716 px in 420): with them the table still fits, and only
    those two are cut, each with its whole id in its title (the shared
    identifier rule). Fails on 4b5cee6.

    UI ledger V-20 (the review of 6a2d52e, OPS-C-R6), also at 1280 x 900 and
    390 x 844, in the dashboard's type: the card draws its table where the
    table's own narrowest fits it, inside the card itself (at 1280 x 900
    the ended Disease and Patients-like-me children's table was 412.8 px in
    the 406 px card, 6.8 px into the panel's padding, and the latter's run
    cut to "patien…" at the Run column's floor), and below it each child as
    its summary list, inside the card (at 390 x 844 the table was 343.6 px
    running and 412.8 px ended in the 324 px card, the Validation (Trainer)
    column past the panel's edge and not drawn): the child's task as its
    title, Status, Run, Best save and Validation (Trainer) as its rows (one
    row named by both for a line said for both), the same words as its table
    row; at every window each figure on one line. Fails on 6a2d52e.

    OPS-FIX-R2 (the recheck of d7ebfc3): the switch was a fixed card width
    fitted to this host's text (404 px against a narrowest of 396.8 px), and
    on the reviewer's host the same table was 412 px in the 406 px card. The
    card now draws its table exactly while the table's own narrowest fits it
    (the shell's measure), so with the card's words a little wider
    (`WIDER_TEXT`, a stand-in for another host's metrics) every window still
    shows a form that fits: at 1280 x 900 the list. Fails on d7ebfc3 (the
    table, 419 px in 406).

    OPS-RECHECK-T1 (the recheck of d4209c4): the test itself still pinned a
    form to a window (the table at 1280 x 900 in every pass but the wider one,
    the list at 390 x 844), so on the reviewer's host, where the ended
    children's table needed 412 px in the 406 px card and the card rightly
    drew the list, it failed. The form is judged by the measured content
    alone, at every window and in every pass: the table where the card holds
    its own narrowest, else the list; over the run both forms are drawn, so
    each form's checks are met. With a stand-in at the reviewer's figure
    (the ended pass's words 0.027 em wider, 411.8 px in 406) the old pin
    fails on d4209c4 and this check passes."""
    from src.webui.app import mount_options
    from tests.fixtures.browser import node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    running = _status(_child("disease", "running",
                             "20261117-073706_b-probe-card-frozen-disease_91e37d"),
                      settings={"frozen_parts": "graph_side"})
    child = _child("disease", "completed", "20261117-071255_b-ft-full-disease_263055")
    # Beside it an ended Patients-like-me child, its run named after its task as
    # the runner names it: the Task column's and the Run column's widest words.
    plm = _child("patients_like_me", "completed",
                 "20261117-074410_b-ft-full-patients-like-me_8c1d2e")
    done = _status(child, plm, status="completed")
    # A name with no hyphen (40 characters, `slugify_run_name`'s longest), ended
    # with its best saves (the other columns at their widest), and a directory
    # not named by its start time, shown as its whole id.
    word, odd = f"20261117-073706_{'finetunediseasefrozenbackbonelr3e4seed42'}_91e37d", \
        "legacy_experiment_run_with_underscores_v2"
    word_child = _child("gene", "completed", word)
    tokens = _status(word_child, _child("disease", "running", odd))
    whole = (f"gatv2/{word}", f"gatv2/{odd}")
    figure = {"metric": "val_pooled_mrr", "value": 0.84}
    selection = "Selection by validation pooled MRR (Trainer), higher is better"
    ended = {"best": [{"words": "Best pooled MRR · 2 epochs completed", "validation": figure,
                       "selection": selection},
                      {"words": "Best pooled MRR · 1 epoch completed", "validation": figure,
                       "selection": selection}],
             "recorded": True, "problem": None}
    products = {f"{child['run_dir']}|completed": ended, f"{plm['run_dir']}|completed": ended,
                f"{word_child['run_dir']}|completed": ended}
    shown = {"status": running}
    monkeypatch.setattr(fp.training_manager, "get_status", lambda: shown["status"])
    monkeypatch.setattr(fp, "products_of", lambda finetune, held: products)
    with gr.Blocks(analytics_enabled=False) as demo:
        shell.build_shell(demo, {**{page: (lambda ctx: None)
                                    for page in (*shell.RESEARCH_PAGES, shell.CLINICAL,
                                                 shell.SETTINGS) if page != shell.FINETUNE},
                                 shell.FINETUNE: fp.create_finetune_page})
    seen = {}
    with served(demo, **mount_options()) as base:
        url = base[:-len("gradio_api")]
        seen["running"] = run_node(_CARD_FIT_JS, tmp_path, url, "after it ends")
        shown["status"] = done
        seen["done"] = run_node(_CARD_FIT_JS, tmp_path, url, "Best pooled MRR")
        shown["status"] = tokens
        seen["tokens"] = run_node(_CARD_FIT_JS, tmp_path, url, "legacy_")
        shown["status"] = done
        seen["wider"] = run_node(_CARD_FIT_JS, tmp_path, url, "Best pooled MRR", "", WIDER_TEXT)
    for state, sizes in seen.items():
        for size, got in sizes.items():
            where = (state, size)
            for box in got["shown"]:
                assert box["left"] >= got["card"]["left"] - 0.5, (where, box, got["card"])
                assert box["right"] <= got["card"]["right"] + 0.5, (where, box, got["card"])
            for cell in got["cells"]:
                assert cell["right"] <= got["card"]["right"] + 0.5, (where, cell, got["card"])
                # Only a token too wide for its column is cut, its whole id in its title.
                assert all(cut["title"] in whole for cut in cell["cut"]), (where, cell)
                assert not cell["cut"] or state == "tokens", (where, cell)
            assert got["body"]["sw"] <= got["body"]["cw"], (where, got["body"])
            assert got["page"]["sw"] <= got["page"]["vw"], (where, got["page"])
            assert all(number["lines"] == 1 for number in got["numbers"]), (where, got["numbers"])
    one, both = ["Status", "Run", "Best save", "Validation (Trainer)"], \
        ["Status", "Run", "Best save, Validation (Trainer)"]
    for state, sizes in seen.items():
        for size, got in sizes.items():
            where = (state, size)
            # The table where the card holds the table's own narrowest, else each child's
            # list (V-20; OPS-FIX-R2: by the content, never a fixed width). The card draws no
            # border or padding, so its width is its room, in fractions of a pixel as the
            # shell's fit judges it (no slack: UI-SW-ER3 B).
            assert got["form"] == ("table" if got["narrowest"] <= got["card"]["width"]
                                   else "list"), (where, got["form"], got["narrowest"], got["card"])
            # Both forms say the same of each child: its list's title and values are its row.
            assert got["heads"] == ["Task", "Status", "Run", "Best save", "Validation (Trainer)"], \
                where
            assert [[child["title"], *child["values"]] for child in got["lists"]] == got["rows"], \
                (where, got["lists"], got["rows"])
            assert all(child["keys"] in (one, both) for child in got["lists"]), (where, got["lists"])
            assert all((child["keys"] == one) == (len(row) == 5)
                       for child, row in zip(got["lists"], got["rows"])), where
    # No window is pinned to a form (OPS-RECHECK-T1): over the run each form is drawn
    # somewhere, so the checks above have met both.
    assert {got["form"] for sizes in seen.values() for got in sizes.values()} == {"table", "list"}, \
        {state: {size: got["form"] for size, got in sizes.items()} for state, sizes in seen.items()}
    for size in ("1850x960", "1280x720"):
        texts = " ".join(cell["text"] for cell in seen["done"][size]["cells"])
        assert "Validation (Trainer)" in texts and "0.8400" in texts, size
        assert "b-ft-full-disease" in texts.replace("- ", "-").replace(" -", "-"), size


#: The dataset line in a box of each width, under the shell's style sheet: whether anything in
#: it is drawn past the box (its content wider than the box), and whether the fingerprint's
#: value reads on one line with its Copy.
_DATASET_LINE_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  await page.goto(process.argv[2]);
  const out = await page.evaluate(() => {
    const box = document.querySelector('#box'), res = [];
    for (let w = 240; w <= 480; w += 8) {
      box.style.width = w + 'px';
      const code = box.querySelector('.shep-fpv'), copy = box.querySelector('.shep-fpv ~ button');
      const c = code.getClientRects(), b = copy.getBoundingClientRect();
      res.push({ w, past: box.scrollWidth > box.clientWidth, valueLines: c.length,
                 copyBeside: Math.abs(b.top + b.height / 2 - (c[0].top + c[0].height / 2)) < c[0].height });
    }
    return res;
  });
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_dataset_line_stays_inside_its_box_at_the_narrowest_page(tmp_path):
    """LR2G-CUT-1's Fine-tune part (PLAN §7, LR4): at 320 CSS px the page scrolled sideways by
    8 px, its dataset line kept on one line: the shared fingerprint (`renderers.fingerprint_html`)
    was ``nowrap`` from its label to its ⓘ, a label among them (the skill's §8: a label wraps at
    the measure; an identifier is one unit that moves whole). The line as Fine-tune draws it, in a
    box from 240 to 480 px wide: nothing in it is drawn past the box, and the fingerprint's value
    reads on one line with its Copy beside it."""
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    row = {"name": "demo", "build": {"state": "recorded", "built_at": "2026-12-01T10:20:00Z"},
           "dataset_fingerprint": "ab" * 32, "trainable": True}
    line = r.dataset_identity_html(row, name=False)
    page = tmp_path / "line.html"
    page.write_text(f'<!doctype html><html><head><meta charset="utf-8"><style>{SHELL_CSS}'
                    f'#box {{ overflow: auto; }}</style></head><body><div class="gradio-container">'
                    f'<div id="box">{line}</div></div></body></html>', encoding="utf-8")
    seen = run_node(_DATASET_LINE_JS, tmp_path, page.as_uri())
    assert [s["w"] for s in seen if s["past"]] == [], seen
    assert all(s["valueLines"] == 1 and s["copyBeside"] for s in seen), seen


def test_a_fine_tune_child_that_ends_elsewhere_is_a_toast_and_its_stop_is_one(monkeypatch):
    """PLAN §6 (LR4), TOAST-FT-1's other half: Training's poll no longer marks a Fine-tune
    start's children, and Fine-tune's poll read only while Fine-tune was shown, so a child that
    ended while the reader was elsewhere was told nowhere. Fine-tune's poll now writes its
    children's marks on every page (`job_marks`): a child read running and then ended, on
    Diagnosis, is one toast that says so and to open Fine-tune; none for a run Training
    started (Training's own), none on Fine-tune itself. Its plain Stop done is a toast naming
    the Fine-tune job, the card's state showing the stop."""
    from datetime import datetime

    import src.api.services.training_manager as tm

    manager = tm.TrainingManager()
    monkeypatch.setattr(fp, "training_manager", manager)
    describe = fp.notify.job_event(lambda _job: fp.JOB_SUBJECT, "Fine-tune")
    for child, here, said in (
            (tm._Child("disease"), "clinical",
             ["The Fine-tune job finished. Open Fine-tune to see the result."]),
            (tm._Child("disease"), fp.PAGE, []), (None, "clinical", [])):
        job = tm._Job(kind=tm.JOB_TYPES["training"], job_id="TRAIN-1", started=datetime.now(),
                      status="running", child=child)
        manager._last["training"] = job
        seen, found = None, []
        for status in ("running", "running", "completed"):
            job.status = status
            marks = fp._poll(here, {}, {}, gradio_request())[-1] if here != fp.PAGE \
                else fp.job_marks()
            seen, events = fp.notify.changes(marks, seen, here, page=fp.PAGE, describe=describe)
            found += [fp.notify.words(event) for event in events]
        assert found == said, (child, here, found)

    announced = []
    monkeypatch.setattr(tc.notify, "announce", lambda event: announced.append(event))
    from types import SimpleNamespace

    monkeypatch.setattr(tc, "training_manager", SimpleNamespace(
        get_status=lambda: {"status": "running", "job_id": "TRAIN-1"},
        stop_training=lambda job_id=None: {"success": True, "status": "stopped"}))
    said, _mode = tc.confirm_stop(SimpleNamespace(allowed=True), {"confirm": "TRAIN-1"},
                                  reaches=lambda _s: "TRAIN-1", what="Fine-tune child",
                                  toast_done=True, subject=fp.JOB_SUBJECT)
    assert said == "" and [fp.notify.words(e) for e in announced] == ["The Fine-tune job stopped."]
