"""
Research › Prepare › Training (M5-2, UI-C): the run bar, the run view, the drawer.
==================================================================================
`src/webui/components/training_console.py`. What these pin:

- **the page under the contract**: built from the page context alone; its
  timers are the shell's (outside ``gr.Tabs``), read without the queue and
  doing nothing while another page is shown; its style sheet registered and
  never under 14 px; no module-level UI state; the old Data Paths, Epoch
  Window, native plots and the Datasets bridge are gone;
- **the run bar**: the select over the server's list with the shared labels;
  the chip and its Details popover (escaped, no absolute path, "All
  datasets ›"); the status pill (never green for a failed or stopped run);
  one reason line, D8's short words for a read-only request, the GPU job
  holding the slot; a running job's dataset shown and the select disabled;
  Datasets' "Use for training" selects the workspace, a hand choice writes the
  session's workspace;
- **the run view**: which run is shown, its used dataset fingerprint for an
  operator only, the snapshot sentence without a path for a read-only request;
  the chart token (rows counted again only when the log changed) and the
  server functions (a run the server lists, never a path);
- **one writer of the run bar and the run view**: a fast tick writes only the
  status pill (and the chips) and hands every other change to a queued
  render, which sends what changed (everything every few hand-offs), and
  neither draws an older read of the GPU lock or the run list than the last
  render drew (P2-NEW-1's verification, F1); every
  writer of the run bar's workspace and of what is drawn from it (Datasets'
  "Use for training" included) is in one queued group, so a late tick or
  render never writes back the workspace it started from, nor shows or starts
  its dataset (the pages served by Gradio, one read held; the reviewer's
  reproduction is `tests/unit/test_training_poll_display.py`);
- **the banner**: escaped, red for a failure, amber for PyG, dismissed per
  session; no absolute path for a read-only request (each text redacted
  before it is escaped); the last error line the run printed under the
  headline, and where its log is only when it has one.

Module: tests/unit/test_training_page.py
"""
from __future__ import annotations

import json
import re
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

gr = pytest.importorskip("gradio")

from src.webui import shell  # noqa: E402
from src.webui.components import model_list as ml  # noqa: E402
from src.webui.components import renderers as r  # noqa: E402
from src.webui.components.help import HIT_TARGET  # noqa: E402
from src.webui.components import display  # noqa: E402
from src.webui.components import training_console as tc  # noqa: E402
from tests.fixtures.logged_run import TABLE, LoggedRun, end_as  # noqa: E402
from tests.fixtures.operator_access import gradio_request, operator_mode  # noqa: E402
from tests.fixtures.served_page import ServedSession, served  # noqa: E402

ODD = "<b>odd&name"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from tests.fixtures.registered_cohort import write_demo_workspace

    base = tmp_path_factory.mktemp("trainpage")
    return (write_demo_workspace(base / "demo"),
            write_demo_workspace(base / "resampled", sample_seed=7))


def _metrics(n):
    """A task model's log as a finetune writes it: a training loss, and pooled
    MRR and top-k on validation (no validation loss)."""
    return {"train": [{"epoch": e, "train_loss": 1.0 / (e + 1),
                       "learning_rate": 1e-4 if e % 3 else 0.0} for e in range(n)],
            "validation": [{"epoch": e, "val_pooled_mrr": 0.1 * e, "val_pooled_top1": 0.05,
                            "val_pooled_top3": 0.1, "val_pooled_top10": 0.2}
                           for e in range(n)]}


@pytest.fixture
def root(built, tmp_path, monkeypatch):
    demo, resampled = built
    root = tmp_path / "root"
    root.mkdir()
    shutil.copytree(demo, root / "demo")
    shutil.copytree(resampled, root / "resampled")
    shutil.copytree(demo, root / ODD)
    (root / "scratch_ws").mkdir()
    run = root / "demo" / "runs" / "gatv2" / "20261018-142000_run_d41f8b"
    (run / "logs").mkdir(parents=True)
    (run / "checkpoints").mkdir()
    (run / "logs" / "train_20261018_142000.json").write_text(json.dumps(_metrics(6)))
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
        tc.create_training_tab(ctx)
    return demo, ctx, {getattr(b, "elem_id", None): b for b in demo.blocks.values()}


class _Access:
    def __init__(self, allowed, condition="enabled"):
        self.allowed, self.condition = allowed, condition


# --------------------------------------------------------------------------- the page
def test_the_page_is_the_run_bar_the_parameters_the_drawer_and_the_run_view():
    _demo, _ctx, by_id = _page()
    for elem_id in ("shep-train-runbar", "shep-train-dataset", "shep-train-chip",
                    "shep-train-pill", "run_name", "shep-train-why", "shep-train-start",
                    "shep-train-continue", "shep-train-stop", "shep-train-resume",
                    "shep-train-drawer-close", "shep-train-stop-confirm", "shep-train-stop-keep",
                    "shep-train-banner", "shep-train-params", "shep-train-drawer",
                    "shep-train-runview", "shep-train-run-head", "shep-train-view-run",
                    "shep-train-charts", "resource_display"):
        assert elem_id in by_id, elem_id
    # What M5-2 retired: the Data Paths section, the Epoch Window, the native plots.
    # R-49: the drawer's second closer (its footer's Cancel) and the run bar's
    # "Run a new one…" line while it is open.
    for gone in ("data_dir", "epoch_window", "loss_plot", "mrr_plot", "hits_plot", "lr_plot",
                 "export_csv_file", "status_display", "error_banner", "shep-train-cancel",
                 "shep-train-continues",
                 # L8 §2: the bar's note and the setup notice before it; the facts slot and
                 # the phrase beside the actions say what they said, once.
                 "shep-train-reason", "shep-train-setup"):
        assert gone not in by_id, gone
    assert not [b for b in by_id.values() if isinstance(b, gr.LinePlot)]
    for name in ("_from_datasets", "_keep_or_clear_workspace", "_load_training_config",
                 "_reset_training_config", "_export_metrics_csv", "_poll_status"):
        assert not hasattr(tc, name), name


def test_the_run_name_and_the_typed_path_take_their_roles_width():
    """R-WIDTH (the owner's D12 of 2026-11-24; L8 §4 D12): a field's width comes
    from its role, never from a page: the run's name is a name (at most
    ``--shep-w-name``), the Continue drawer's typed checkpoint path a path,
    which grows with its row from its floor; so it stands in the row the
    parent's source shows (the run list's Run and Refresh), where the role's
    width is the row's axis (in the drawer's column a path's basis would be
    its height). The Run name group keeps no width cap of its own."""
    _demo, _ctx, by_id = _page()
    assert tc.NAME_ROLE in by_id["run_name"].elem_classes
    path = by_id["manual_checkpoint"]
    assert tc.PATH_ROLE in path.elem_classes

    def row_of(block):
        while block is not None and not isinstance(block, gr.Row):
            block = getattr(block, "parent", None)
        return block

    row = row_of(path)
    assert row is not None and "shep-train-parent-row" in row.elem_classes
    assert row_of(by_id["continue_run"]) is row
    assert not [sel for sel, b in _rules(tc.PAGE_CSS, ".shep-rb-name") if "max-width" in b]


def test_the_common_settings_are_a_grid_of_number_fields_as_narrow_as_one():
    """The owner's D4 and D12 of 2026-11-24 (L8 §4 D4): the parameters' grid
    took columns of at least 240 px, so at the display floor (a 338 px body)
    the five common settings, each a number of a number's width (R-WIDTH),
    stood one per line with the space beside them empty, and the body's
    scroll edge fell under Device's label with its radios under it (E1's
    edge-heading at 1280 x 720 in every state). The common settings' grid now
    takes columns of a number field's width (its role's token, never a page's
    px figure), so they share lines wherever the panel has the room; the
    other grids (More training settings, Model, Branch) keep their floor.
    A column is never narrower than a label line either: the box's width alone
    put Learning rate's ⓘ under its label at 1080 x 1920, its box 22 px under
    its row's (E1's row-control-top); the floor is the wider of the two, the
    label line the grid's longest label (in ``ch``, as the role is) and its ⓘ."""
    _demo, _ctx, by_id = _page()
    grid = by_id["num_epochs"].parent
    while grid is not None and tc.NUMBER_GRID not in (getattr(grid, "elem_classes", None) or []):
        grid = getattr(grid, "parent", None)
    # The shared grid of fields (LR3a: `.shep-field-grid`, no grid of the page's own), its floor
    # a number field's, its box or its label line with its ⓘ, the wider.
    assert grid is not None and "shep-field-grid" in grid.elem_classes
    for name in tc.BASE_FIELDS[:tc.BASE_SHOWN]:
        assert tc.NUMBER_ROLE in by_id[name].elem_classes, name
    (rule,) = [b for sel, b in _rules(tc.PAGE_CSS, f".{tc.NUMBER_GRID}")]
    floor = re.search(r"--shep-field-min: (.*);", rule).group(1)
    assert "var(--shep-w-num)" in floor and "240px" not in floor, rule
    assert floor.startswith("max(") and f"{HIT_TARGET}px" in floor, rule


def test_the_form_is_what_a_new_base_takes_common_settings_first():
    """Ops-wiring round, decisions S1, S3, S5: the Parameters are what a new
    base takes (`run_plan.new_run_settings("base")`), each starting at the
    value the run takes without it; Epochs, Learning rate, Batch size, Seed,
    Split seed and Device shown; the rest under one closed "More training
    settings", a setting a rule reads only under its guard hidden while it
    does not apply; the model spec's fields under a sibling closed "Model";
    integer settings take whole numbers only. The ShepherdGNN form stays
    gone."""
    from src.utils.run_plan import new_run_settings

    demo, _ctx, by_id = _page()
    assert set(tc.BASE_FIELDS) | {"model_spec"} == new_run_settings("base")
    references, _sources = tc.base_references()
    for name in tc.BASE_FIELDS:
        field = by_id[name]
        assert field.label == r.SETTING_LABELS[name]
        assert field.value == tc.form_value(references[name]), name
        if isinstance(field, gr.Number):
            assert field.precision == (0 if isinstance(references[name], int) else None), name
    assert by_id["num_neighbors"].value == "15, 10, 5" and by_id["use_amp"].value is False
    # Early stopping off: a text box reading "off", which the browser keeps (a
    # number box showed None as 0 once mounted, K6 closing smoke).
    assert isinstance(by_id["early_stopping_patience"], gr.Textbox)
    assert by_id["early_stopping_patience"].value == "off"
    assert by_id["scheduler_type"].choices == [(c, c) for c in ("cosine", "onecycle", "linear",
                                                                "none")]
    # Read only under a guard the reference does not hold: hidden.
    hidden = {name for name in tc.BASE_FIELDS if by_id[name].visible is False}
    assert hidden == {"warmup_steps", "min_lr_ratio", "amp_dtype"}
    accordions = {b.label: b.open for b in demo.blocks.values() if isinstance(b, gr.Accordion)}
    assert accordions == {"More training settings": False, "Model": False}
    more, model = by_id["shep-train-more"], by_id["shep-train-model"]

    def inside(block, parent):
        while block is not None:
            if block is parent:
                return True
            block = getattr(block, "parent", None)
        return False

    common = [*tc.BASE_FIELDS[:tc.BASE_SHOWN], "device"]
    assert not any(inside(by_id[name], more) or inside(by_id[name], model) for name in common)
    assert all(inside(by_id[name], more) for name in tc.BASE_FIELDS[tc.BASE_SHOWN:])
    spec_fields = [field for field in tc.spec_form_fields() if field.editable]
    assert spec_fields and all(inside(by_id[field.elem_id], model) for field in spec_fields)
    assert by_id["spec-encoder-relation_edge_dim"].value == "off"
    assert by_id["spec-encoder-layers"].precision == 0
    assert "spec-encoder-kind" not in by_id          # one architecture: a fact
    assert "GATv2" in by_id["shep-train-spec-facts"].value
    for gone in ("conv_type", "hidden_dim", "num_layers", "num_heads",
                 "diagnosis_weight", "link_prediction_weight", "contrastive_weight",
                 "ortholog_weight", "use_ortholog_gate", "amp_mode", "randomize_seed",
                 "temperature", "label_smoothing", "margin", "num_neighbors_str",
                 "max_subgraph_nodes", "shep-train-differs"):
        assert gone not in by_id, gone
    for name in ("_collect_config", "ConfigValidationError", "SEED_PARAM_INDEX", "_random_seed",
                 "_seed_field_lock", "AMP_HGT_REFUSAL", "_on_conv_type_change", "_MAX_SEED",
                 "recipe_differences", "differs_html", "_on_base_changed"):
        assert not hasattr(tc, name), name
    # One visible line on what the operator set (decision S2), beside Reset.
    assert "Set by you: nothing" in by_id["shep-train-setby"].value
    assert by_id["shep-train-reset"].value == "Reset to reference"


def test_each_fields_input_records_it_and_reset_and_the_guards_are_wired():
    """Decision S2: each field's ``.input`` (never ``.change``, which a page's
    own write fires too) adds it to the form's record in the browser
    (`record_touches`: no request, the input's one listener), then, chained
    after it, says the line, its last input always said ("always_last"); the
    record is a hidden JSON that Start's own
    request carries with every field, so what Start sends is read from the
    click's payload alone. Reset writes the record, the line and every
    field; the guards' change shows what depends on them. None of these
    waits for the queue."""
    import json

    demo, _ctx, by_id = _page()
    keys = tc.base_form_keys()
    fields = [by_id[key] if key in by_id else by_id[f"spec-{key.replace('.', '-')}"]
              for key in keys]
    fns = list(demo.fns.values())
    setby = by_id["shep-train-setby"]
    touched = by_id["shep-train-touched"]
    assert isinstance(touched, gr.JSON) and touched.visible is False and touched.value == []
    for key, field in zip(keys, fields, strict=True):
        (record,) = [fn for fn in fns if (field._id, "input") in fn.targets]
        (line,) = [fn for fn in fns if fn.trigger_after == record._id and fn.fn is not None]
        assert record.fn is None and record.inputs == [touched] == record.outputs
        assert record.js == tc.TOUCH_JS.replace("{key}", json.dumps(key))
        assert record.queue is False and record.trigger_mode == "multiple"
        assert line.outputs == [setby] and line.inputs == [touched, *fields]
        assert line.queue is False and line.trigger_mode == "always_last"
        # The line said from the record as it is (it holds the key by then).
        assert line.fn is tc._on_base_input
    assert tc._on_base_input(["x", keys[0]], *tc.base_form_defaults()) == tc.set_by_you_html(
        dict(zip(keys, tc.base_form_defaults(), strict=True)), ["x", keys[0]])
    assert not [fn for fn in fns if any(target[1] == "change" and target[0] in
                                        {f._id for f in fields} for target in fn.targets)
                and fn.fn is not tc._on_base_guards]
    (reset,) = [fn for fn in fns if fn.fn is tc._on_base_reset]
    assert reset.targets == [(by_id["shep-train-reset"]._id, "click")]
    assert reset.outputs == [touched, setby, *fields] and reset.queue is False
    (guards,) = [fn for fn in fns if fn.fn is tc._on_base_guards]
    assert guards.inputs == [by_id["scheduler_type"], by_id["use_amp"]]
    assert guards.outputs == [by_id["warmup_steps"], by_id["min_lr_ratio"], by_id["amp_dtype"]]
    assert {target[1] for target in guards.targets} == {"change"}
    (start,) = [fn for fn in fns if fn.fn is tc._on_start]
    # Start carries the run bar's Dataset as the reader sees it (OPS-C-R2),
    # then the session's workspace, the run name, the device, the record.
    assert start.inputs[0] is by_id["shep-train-dataset"]
    assert start.inputs[4] is touched and start.inputs[5:] == fields
    # No record on the server: no State is written by a field's input.
    assert not [fn for fn in fns if any(isinstance(block, gr.State) for block in fn.outputs)
                and any((f._id, "input") in fn.targets for f in fields)]


def test_the_page_uses_the_shells_timers_without_the_queue_and_none_of_its_own():
    demo, ctx, _by_id = _page()
    assert not [b for b in demo.blocks.values() if isinstance(b, gr.Timer)
                and b not in (ctx.timer_fast, ctx.timer_slow)]
    ticks = {fn.fn.__name__: fn for fn in demo.fns.values()
             if any(t[1] == "tick" for t in fn.targets)}
    assert set(ticks) == {"_poll", "_poll_resources"}
    for fn in ticks.values():
        assert fn.queue is False and fn.show_progress == "hidden"
        assert fn.inputs[0] is ctx.location            # does nothing on another page
    assert ticks["_poll"].targets == [(ctx.timer_fast._id, "tick")]
    assert ticks["_poll_resources"].targets == [(ctx.timer_slow._id, "tick")]


def test_no_listener_of_the_continue_drawers_controls_shows_a_progress_timer():
    """R-59: the drawer's listeners answer at once; Gradio's progress timer
    ("processing | 0.1/0.1s") flashed over the run select, the parent's
    details and the check when the source, the listed or typed checkpoint or
    the drawer's Device changed. Every listener of those controls (and of the
    run select and the operation) shows none."""
    demo, _ctx, by_id = _page()
    controls = {by_id[name]._id: name for name in (
        "continue_source", "continue_run", "checkpoint_dropdown", "manual_checkpoint",
        "continue_device", "continue_operation")}
    shown = sorted({(controls[block], event, fn.name) for fn in demo.fns.values()
                    for block, event in fn.targets
                    if block in controls and fn.show_progress != "hidden"})
    assert shown == []
    assert {name for fn in demo.fns.values() for block, _event in fn.targets
            if block in controls for name in [controls[block]]} == set(controls.values())


def test_a_tick_while_another_page_is_shown_reads_nothing(monkeypatch):
    monkeypatch.setattr(tc.training_manager, "get_status",
                        lambda: pytest.fail("a tick on another page read the status"))
    monkeypatch.setattr(tc.training_manager, "get_system_resources",
                        lambda: pytest.fail("a tick on another page read the resources"))
    monkeypatch.setattr(tc.training_manager, "job_state", lambda kind: ("job-1", "failed", False))
    handoff, chips, marks, own = tc._poll("clinical", {}, {}, {}, [], {}, {}, gradio_request())
    assert all(u == gr.update() for u in (handoff, chips, own))
    # The training job's marks only (the runner's state under its lock, no file read): what the
    # notices for a job that changed while the reader was elsewhere compare (LR3a).
    assert tc.notify.read_marks(marks) == {"job-1": "failed"}
    assert tc._poll_resources("datasets") == gr.update()


def test_a_fine_tune_childs_change_is_no_notice_of_trainings(monkeypatch):
    """TOAST-FT-1 (the review of LR3a): Fine-tune's children run in the training slot as
    training jobs, but they are Fine-tune's: its page shows each child's state and its own
    notices are LR4's (PLAN §6: nothing is announced on the job's own page). Training's poll
    wrote every training job's marks, so a reader on Fine-tune was told "The training job
    finished. Open Training…" for each child. Training's marks are the jobs Training starts; a
    base run's end, read while the reader is on Fine-tune, is still announced."""
    from datetime import datetime

    import src.api.services.training_manager as tm

    manager = tm.TrainingManager()
    monkeypatch.setattr(tc, "training_manager", manager)
    describe = tc.notify.job_event(lambda _job: tc.JOB_SUBJECT, "Training")
    for child, said in ((tm._Child("disease"), []), (None, [tc.notify.FINISHED])):
        job = tm._Job(kind=tm.JOB_TYPES["training"], job_id="TRAIN-1", started=datetime.now(),
                      status="running", child=child)
        manager._last["training"] = job
        seen = None
        found = []
        for status in ("running", "running", "completed"):
            job.status = status
            marks = tc._poll("finetune", {}, {}, {}, [], {}, {}, gradio_request())[2]
            seen, events = tc.notify.changes(marks, seen, "finetune", page=tc.TRAINING,
                                             describe=describe)
            found += [event.kind for event in events]
        assert found == said, (child, found)


def test_the_page_keeps_no_session_state_in_the_module():
    for name in ("_poll_cache_key", "_dismissed_banner_keys", "_current_banner_key",
                 "_pyg_warning_cache"):
        assert not hasattr(tc, name), name


def test_the_page_id_and_style_sheet_follow_the_contract():
    from src.webui.app import PAGE_CSS, mount_options

    assert tc.TRAINING == shell.TRAINING
    assert tc._PAGE == "#" + shell.page_elem_id(shell.TRAINING)
    assert tc.PAGE_CSS in PAGE_CSS and tc.PAGE_CSS in mount_options()["head"]
    for value in re.findall(r"font-size:\s*([0-9.]+)px", tc.PAGE_CSS):
        assert float(value) >= 14, value
    from src.webui.components.renderers import resources_html

    assert "font-size" not in resources_html({"gpu": {}, "ram": {}})


def test_every_gated_act_checks_d8_and_reads_the_chips_after():
    demo, _ctx, _by_id = _page()
    gated = ("_on_start", "_on_stop", "_on_stop_request", "_on_continue_open",
             "_on_check_continue", "_on_resume", "_refresh_checkpoints")
    import inspect

    for name in gated:
        assert "operator_access(request)" in inspect.getsource(getattr(tc, name)), name
    fns = list(demo.fns.values())
    after = {fn.trigger_after: fn for fn in fns if fn.trigger_after is not None}

    def reads_chips(fn):
        current = fn
        for _ in range(4):
            current = after.get(current._id)
            if current is None:
                return False
            # A step may be the browser's alone (fn None: SHOW_CHECK_JS).
            if getattr(current.fn, "__name__", None) == "read_chips":
                return True
        return False

    acts = [fn for fn in fns if fn.fn is not None and fn.fn.__name__ in gated]
    assert {fn.fn.__name__ for fn in acts} == set(gated)
    for fn in acts:
        assert reads_chips(fn), fn.fn.__name__


# --------------------------------------------------------------------------- the run bar's workspace
def test_the_select_names_the_servers_workspaces_and_leaves_their_identity_to_the_chip(root):
    """The server's list, in the shared order, with every page's options
    (`renderers.workspace_choices`, no option rule of the run bar's own): a
    trainable workspace's option is its name, its identity (fingerprint,
    synthetic) the chip's beside it (the GB10 WebUI recheck: said twice side
    by side); one that cannot be trained keeps its reason in its option, read
    before choosing."""
    from src.webui.components import renderers as r
    from src.webui.components.workspaces import read_workspaces

    state = tc.workspace_state("demo")
    rows = read_workspaces()["rows"]
    trainable = {x["name"] for x in rows if r.is_digest(x.get("dataset_fingerprint"))}
    assert [tuple(c) for c in state["choices"]] == r.workspace_choices(rows)
    assert all(label == name for label, name in state["choices"] if name in trainable)
    assert ("demo", "demo") in [tuple(c) for c in state["choices"]]
    assert any(label != name for label, name in state["choices"])      # a reason kept
    assert "dataset fingerprint" in tc.chip_html(state)
    assert state["name"] == "demo" and r.is_digest(state["row"]["dataset_fingerprint"])
    assert state["runs"] == ["gatv2/20261018-142000_run_d41f8b"]
    assert tc.workspace_state("not-listed")["row"] is None


def test_the_chip_shows_the_dataset_and_its_details_escaped_without_a_path(root):
    state = tc.workspace_state(ODD)
    html = tc.chip_html(state)
    fingerprint = state["row"]["dataset_fingerprint"]
    assert "<b>odd" not in html and "&lt;b&gt;odd&amp;name" in html
    assert fingerprint[:12] in html and 'data-copy="' + fingerprint + '"' in html
    assert "record verified" in html and "synthetic" in html
    assert 'data-act="details"' in html and 'data-act="datasets"' in html
    assert "Manifest contents (7 files)" in html and "Allocation seed" in html
    assert "Built (UTC)" in html and "workspace root" not in html
    assert str(root) not in html
    # Running: the select is the job's, and says so.
    assert "in use by the running job" in tc.chip_html(state, in_use=True)
    # None chosen is no fact of a dataset: the facts slot says nothing, the actions' need is
    # said after them (`run_bar_view`'s phrase).
    assert tc.chip_html({"choices": [["a", "a"]]}) == ""


def test_page_open_keeps_datasets_choice_then_the_sessions_then_the_first_trainable(root):
    state, dropdown, chip, chosen, cache, _res = tc._open({}, "resampled")
    assert chosen == "resampled" == state["name"] and dropdown["value"] == "resampled"
    assert cache == {}
    state, _d, _c, chosen, _cache, _r = tc._open({"name": "demo"}, None)
    assert chosen == "demo"
    # Datasets' "Use for training" wins over the session's earlier choice.
    state, _d, _c, chosen, _cache, _r = tc._open({"name": "demo"}, "resampled")
    assert chosen == "resampled" == state["name"]
    state, _d, _c, chosen, _cache, _r = tc._open({}, None)
    trainable = [row for row in __import__("src.webui.components.workspaces", fromlist=["x"])
                 .read_workspaces()["rows"] if row.get("trainable")]
    assert chosen == trainable[0]["name"]


def test_a_hand_choice_writes_the_sessions_workspace_and_datasets_selects_it(root, operator):
    state, chip, written, mode, notice = tc._on_dataset("resampled", {"parent": {"x": 1}},
                                                        operator)
    assert written == "resampled" == state["name"] and mode["parent"] == {} and notice == ""
    ws, dropdown, chip, mode = tc._on_training_workspace("demo", state, {})
    assert ws["name"] == "demo" and dropdown["value"] == "demo"
    # Already the run bar's, or not listed: nothing changes.
    assert tc._on_training_workspace("demo", ws, {}) == (gr.update(),) * 4
    assert tc._on_training_workspace("gone", ws, {}) == (gr.update(),) * 4


def test_datasets_use_for_training_reaches_the_run_bar():
    demo, ctx, by_id = _page()
    listeners = [fn for fn in demo.fns.values()
                 if (ctx.training_workspace._id, "change") in fn.targets]
    assert [fn.fn.__name__ for fn in listeners] == ["_on_training_workspace"]
    assert by_id["shep-train-dataset"] in listeners[0].outputs
    # The operator's pick (`shell.picked`: one request per option chosen).
    hand = [fn for fn in demo.fns.values()
            if (shell.picked(by_id["shep-train-dataset"]).__self__._id, "change") in fn.targets]
    assert [fn.fn.__name__ for fn in hand] == ["_on_dataset"]
    assert ctx.training_workspace in hand[0].outputs


# --------------------------------------------------------------------------- the pill and the reason line
@pytest.mark.parametrize("status, kind, words, details", [
    ({"status": "idle"}, "idle", "Idle · no training job since the server started", None),
    ({"status": "running", "phase": "initializing", "elapsed_seconds": 4}, "accent",
     "Starting · loading data and the model", "00:00:04 elapsed"),
    ({"status": "running", "current_epoch": 12, "total_epochs": 100, "batch": 340,
      "total_batches": 812, "elapsed_seconds": 872}, "running",
     "RUNNING · epoch 12/100", "batch 340/812, 00:14:32 elapsed"),
    ({"status": "stopping", "current_epoch": 3, "total_epochs": 10}, "accent",
     "Stopping · epoch 3 of 10", None),
    ({"status": "completed", "current_epoch": 60, "total_epochs": 60,
      "start_time": "2026-10-18T14:20:00", "end_time": "2026-10-18T15:01:07"}, "ok",
     "Completed · epoch 60 of 60", "00:41:07 elapsed"),
    # Once a run ended stopped or failed, the epochs it completed (BACKLOG 117: "epoch 7"
    # read as the epoch it ended in, which was the eighth).
    ({"status": "stopped", "current_epoch": 7, "total_epochs": 60}, "grey",
     "Stopped · 7 of 60 epochs completed", None),
    ({"status": "failed", "current_epoch": 7, "total_epochs": 60,
      "start_time": "2026-10-19T08:15:00", "end_time": "2026-10-19T08:24:12"}, "red",
     "FAILED · 7 of 60 epochs completed", "00:09:12 elapsed"),
    ({"status": "failed", "current_epoch": 0, "total_epochs": 1}, "red",
     "FAILED · 0 of 1 epoch completed", None),
])
def test_the_status_pill(status, kind, words, details):
    """The state and how far it got, with at most one " · " (the WebUI skill
    §5: it read "RUNNING · epoch 12/100 · batch 340/812 · 00:14:32", three);
    the batch and the time are the pill's details, after its words with no
    second separator. The pill is a role="status" region, read as one text:
    its words and details never run together ("epoch 12/100batch …"). Its
    mark is the shared status rule's (`renderers.status_mark`, through
    `job_status_html`): the shape and the word with the colour, a grey ○
    while idle or stopped, the blue spinner only while it runs, a red ✕ only
    for a failure; no page glyph of its own."""
    state, said = tc.pill_state(status)
    assert said == words and tc.PILL_KIND[state] == kind
    assert tc.pill_details(status) == details
    from tests.fixtures.review import review_separators

    review_separators("Training's job state", [said])  # copy review (LR1f)
    html = tc.pill_html(status)
    assert f"shep-pill-{kind}" in html
    assert tc.job_status_html(state, words) in html
    # What a screen reader reads: the words, the shape hidden (and the space after it).
    read = re.sub(r'<span class="shep-st-shape" aria-hidden="true">[^<]*</span>'
                  + re.escape(r.MARK_SPACE), "", html)
    text = re.sub(r"<[^>]+>", "", read)
    assert text == (f"{words}, {details}" if details else words), text
    review_separators("Training's job state, read", [text])  # copy review (LR1f)
    if not details:
        assert "shep-pill-sub" not in html
    marks = {"idle": "○", "grey": "○", "ok": "●", "red": "✕", "accent": "■"}
    if kind == "running":
        assert '<span class="shep-spinner" aria-hidden="true"></span>' in html
    else:
        assert f'<span class="shep-st-shape" aria-hidden="true">{marks[kind]}</span>' in html
        assert "shep-spinner" not in html
    assert "shep-dot" not in html


def test_a_failed_or_stopped_run_is_never_green():
    for status in ("failed", "stopped"):
        html = tc.pill_html({"status": status})
        assert "shep-pill-ok" not in html


# --------------------------------------------------------------------------- the epoch in progress
def _caption(status, run_dir):
    """The Viewing caption of the job's own run, as a read-only request reads it."""
    html = tc.run_snapshot_html({"job": True, "path": str(run_dir)}, status, operator=False,
                                snapshot=None)
    return re.sub(r"<[^>]+>", "", html)


def _logged(tmp_path, **kwargs):
    from src.api.services.training_manager import TrainingManager

    manager = TrainingManager()
    return manager, LoggedRun(manager, tmp_path / "run", job_id="j", **kwargs)


@pytest.mark.parametrize("name, mode, start, ordinal, total, batches, batch", TABLE,
                         ids=[row[0] for row in TABLE])
def test_the_pill_the_caption_and_the_bar_read_the_epoch_in_progress(
        tmp_path, name, mode, start, ordinal, total, batches, batch):
    """The GB10 report (2026-12-17): the pill, the Viewing caption and the run
    bar said the last completed epoch while the next one ran ("RUNNING · epoch
    2/100" in the third). From the real logger's files through the service:
    the epoch in progress; the bar counts completed work, the epoch in progress
    by its batches, so a one-epoch job at batch 0 is 0 %, never full; the
    charts keep the completed epochs."""
    manager, run = _logged(tmp_path, total=total, batches=batches, mode=mode)
    run.reach(start, ordinal, batch, batches)
    status = manager.get_status()
    assert tc.pill_state(status) == ("running", f"RUNNING · epoch {ordinal}/{total}")
    assert tc.pill_details(status).startswith(f"batch {batch}/{batches}, ")
    assert _caption(status, run.run_dir) == f"Running · epoch {ordinal} of {total}"
    progress = _view(status)["progress"]
    assert progress == pytest.approx((ordinal - 1 + batch / batches) / total) and progress < 1
    charted = tc._by_epoch(manager.get_metrics_history()["train"], "train_loss")
    assert list(charted) == list(range(start + 1, ordinal))


def test_a_completed_epoch_counts_whole_and_a_missing_reading_is_not_a_restart(tmp_path):
    """At an epoch's end the bar counts it whole (the history has it) while the
    pill still names the epoch the reading is in; a progress file missing or
    read half-written keeps the job's last reading: never "Starting · the
    process is starting", never an epoch back."""
    manager, run = _logged(tmp_path, total=3, batches=8)
    run.reach(0, 3, 5, 8)
    assert _view(manager.get_status())["progress"] == pytest.approx((2 + 5 / 8) / 3)
    run.finish()
    ended = manager.get_status()
    assert tc.pill_state(ended)[1] == "RUNNING · epoch 3/3"
    assert _view(ended)["progress"] == 1.0
    run.begin(2, 5)
    for damage in ("{", None):
        if damage is None:
            run.progress_file.unlink()
        else:
            run.progress_file.write_text(damage)
        status = manager.get_status()
        assert tc.pill_state(status) == ("running", "RUNNING · epoch 3/3")
        assert tc.pill_details(status).startswith("batch 5/8, ")
        assert _caption(status, run.run_dir) == "Running · epoch 3 of 3"


@pytest.mark.parametrize("how, pill, caption", [
    ("finished", "Completed · epoch 3 of 3", "Completed · epoch 3 of 3."),
    ("stopped early", "Completed · epoch 3 of 100", "Completed · epoch 3 of 100."),
    ("stopped in epoch 3", "Stopped · 2 of 100 epochs completed",
     "Stopped · 2 of 100 epochs completed."),
    ("failed in epoch 3", "FAILED · 2 of 100 epochs completed",
     "Failed · 2 of 100 epochs completed."),
    ("failed in epoch 1", "FAILED", "Failed."),
    ("stopped in epoch 1", "Stopped", "Stopped."),
], ids=["finished", "stopped early", "stopped in epoch 3", "failed in epoch 3",
        "failed in epoch 1", "stopped in epoch 1"])
def test_an_ended_run_says_the_epochs_it_completed_never_the_one_it_ended_in(
        tmp_path, how, pill, caption):
    """D3 of BACKLOG 117: a run that failed during its third epoch read "Training
    failed at epoch 2 of 100", and its pill "FAILED · epoch 2 of 100". Once the
    process ended the words are the job's status and the epochs the run's
    record completed; with none recorded, no count. Fix round 2, N3: with none,
    the read-only caption lost its state word too ("checkpoint details are an
    operator control"); it keeps the pill's ("Failed. Checkpoint …")."""
    total = 3 if how == "finished" else 100
    manager, run = _logged(tmp_path, total=total,
                           batches=8 if how in ("finished", "stopped early") else 625)
    end_as(run, how)
    status = manager.get_status()
    assert tc.pill_state(status)[1] == pill
    assert "batch" not in (tc.pill_details(status) or "")
    assert _caption(status, run.run_dir) == (
        f"{caption + ' ' if caption else ''}{'Checkpoint' if caption else 'checkpoint'} details "
        "are an operator control")
    banner, _key = tc._build_error_banner_payload(status if status["status"] == "failed" else {},
                                                  None)
    if status["status"] != "failed":
        assert banner is None
    else:
        count = " (2 of 100 epochs completed)" if how == "failed in epoch 3" else ""
        assert _lead(banner) == f"Training failed{count}: synthetic failure"
        assert "at epoch" not in banner


@pytest.mark.parametrize("ended, pill", [("failed", "FAILED"), ("stopped", "Stopped"),
                                         ("completed", "Completed")])
def test_an_earlier_save_is_named_by_its_file_never_as_the_jobs_count(tmp_path, ended, pill):
    """Codex's review of 768e217f, S7-R1: a job that completed 4 epochs, its
    history gone and only a `best.pt` saved at epoch 2 left, read "FAILED · 2 of
    100 epochs completed" in the pill, the read-only caption and the banner. With
    no count the job has none ("FAILED", "Failed. Checkpoint …"); the operator's
    caption names the file it read and that file's own epoch, as before."""
    from src.utils.checkpoint_io import write_checkpoint

    manager, run = _logged(tmp_path, total=100, batches=8)
    if ended == "completed":
        run.reach(0, 4, 8, 8)
        run.finish()
        run.end("completed")
    else:
        run.reach(0, 5, 3, 8)
        run.end(ended, "synthetic failure" if ended == "failed" else None)
    (run.run_dir / "checkpoints").mkdir()
    write_checkpoint({"epoch": 1, "checkpoint_kind": "training_state",
                      "progress": {"completed_epochs": 2, "end": None,
                                   "stage": {"start_epoch": 0, "target_epochs": 100}}},
                     run.run_dir / "checkpoints" / "best.pt")
    run.history_file.unlink()
    status = manager.get_status()
    assert tc.pill_state(status)[1] == pill
    assert _caption(status, run.run_dir) == (
        f"{pill.capitalize()}. Checkpoint details are an operator control")
    operator = tc.run_snapshot_html({"job": True, "path": str(run.run_dir)}, status,
                                    operator=True, snapshot=status["outcome"])
    assert re.sub(r"<[^>]+>", "", operator) == (
        "best.pt: 2 of 100 epochs completed · can be continued")
    banner, _key = tc._build_error_banner_payload(status, None)
    if ended == "failed":
        assert _lead(banner) == "Training failed: synthetic failure"
    else:
        assert banner is None


@pytest.mark.parametrize("total, batches", [(3, 8), (1, 8), (2, 1)],
                         ids=["the last of three", "a one-epoch job", "one-batch epochs"])
def test_a_written_last_batch_is_not_the_epoch_done(tmp_path, total, batches):
    """Fix round 1, F2: the logger writes the last batch (b = B) when it falls 5 s
    after the previous write, and always for a one-batch epoch; validation and the
    epoch's end come after it. The bar read the last epoch whole then: 100 % while
    the history still lacked it (a stop now loses that epoch). It counts whole
    once the history records it."""
    manager, run = _logged(tmp_path, total=total, batches=batches)
    run.reach(0, total, batches, batches)
    run.validate()
    status = manager.get_status()
    assert (status["batch"], status["total_batches"]) == (batches, batches)
    assert tc.pill_state(status)[1] == f"RUNNING · epoch {total}/{total}"
    progress = _view(status)["progress"]
    assert progress == pytest.approx((total - 1 + (batches - 1) / batches) / total)
    assert progress < 1
    run.finish()
    assert _view(manager.get_status())["progress"] == 1.0


def test_a_reading_behind_the_history_moves_the_bar_with_the_pill(tmp_path):
    """Fix round 1, F6: with the progress file's writes failing (the logger
    swallows the error) and the history written to epoch 5, the pill said the
    reading's "epoch 3/10" while the bar said the history's 50 %: one reading
    for both."""
    manager, run = _logged(tmp_path, total=10, batches=8)
    run.reach(0, 3, 4, 8)
    stale = run.progress_file.read_text()
    run.finish()
    run.reach(3, 6, 0, 8)
    run.progress_file.write_text(stale)
    status = manager.get_status()
    assert status["completed_epochs"] == 5
    assert tc.pill_state(status)[1] == "RUNNING · epoch 3/10"
    assert tc.pill_details(status).startswith("batch 4/8, ")
    assert _view(status)["progress"] == pytest.approx((2 + 4 / 8) / 10)


@pytest.mark.parametrize("ordinal, total, batches, batch, percent", [
    (1, 1, 8, 0, "0"),
    (3, 100, 625, 202, "2.3"),
    (3, 4, 8, 0, "50"),
    # Fix round 1, F1: 99.96 % was rounded to "100" before the last epoch was done.
    (100, 100, 625, 600, "99.9"),
])
def test_the_bars_width_and_its_read_value_are_one_number(root, monkeypatch, ordinal, total,
                                                          batches, batch, percent):
    """The rendered bar: its visual width and its aria-valuenow are the same
    number, the completed work's (they were 100 and 100.0 at batch 0 of a
    one-epoch job, 3 and 3.0 for 2.3 %), and "100" only once the work is all
    done."""
    from src.api.services.training_manager import TrainingManager

    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    manager = TrainingManager()
    run = LoggedRun(manager, root / "demo" / "runs" / "gatv2" / "20261217-090000_run_e3e3e3",
                    job_id="j", total=total, batches=batches)
    run.reach(0, ordinal, batch, batches)
    monkeypatch.setattr(tc.training_manager, "get_status", manager.get_status)
    monkeypatch.setattr(tc.training_manager, "run_dir", run.run_dir)
    pieces = tc.render(tc.workspace_state("demo"), {}, {}, [], READ_ONLY)["pieces"]
    now = re.search(r'role="progressbar"[^>]* aria-valuenow="([^"]+)"', pieces["pill"]).group(1)
    width = re.search(r'<i style="width:([^"%]+)%"', pieces["pill"]).group(1)
    assert now == width == percent
    assert f"RUNNING · epoch {ordinal}/{total}" in re.sub(r"<[^>]+>", "", pieces["pill"])
    assert f"Running · epoch {ordinal} of {total}" in re.sub(r"<[^>]+>", "", pieces["head"])


def test_the_run_viewed_is_the_run_of_the_job_its_status_names(root, monkeypatch):
    """Fix round 1, F4: a Fine-tune child's handoff that landed between the
    render's status and its run paired the first job's status with the next
    job's run: the next run's folder captioned "Running · epoch 3 of 5", the
    first job's epoch and target."""
    from src.api.services.training_manager import TrainingManager

    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    manager = TrainingManager()
    runs = root / "demo" / "runs" / "gatv2"
    later = LoggedRun(manager, runs / "20261217-100000_run_bbbbbb", job_id="job-B", total=9,
                      batches=8)
    first = LoggedRun(manager, runs / "20261217-090000_run_aaaaaa", job_id="job-A", total=5,
                      batches=8)
    first.reach(0, 3, 0, 8)
    read = manager.get_status

    def status_then_handoff():
        status = read()
        later.take()  # the next job takes the runner, under its lock, once the status is read
        return status

    monkeypatch.setattr(manager, "get_status", status_then_handoff)
    monkeypatch.setattr(tc, "training_manager", manager)
    pieces = tc.render(tc.workspace_state("demo"), {}, {}, [], READ_ONLY)["pieces"]
    assert pieces["view"][1] == "demo/gatv2/20261217-090000_run_aaaaaa"
    head = re.sub(r"<[^>]+>", "", pieces["head"])
    assert "Running · epoch 3 of 5" in head
    assert "20261217-090000_run_aaaaaa" in head and "20261217-100000_run_bbbbbb" not in head


def test_the_idle_fact_is_said_once_as_plain_muted_text_and_stop_is_not_drawn(root, operator,
                                                                               monkeypatch):
    """R-39: while idle the page said it three times: the header chip ("GPU
    jobs: none", the shell's), the status pill as a bordered, fully rounded
    lozenge beside the 40 px buttons, and the reason line "Stop disabled: no
    training is running." beside a visible, disabled ■ Stop. Now the pill is
    the run bar's one idle fact, plain muted text with its grey ○, and Stop
    is not drawn while no training job runs or stops (nor its reason)."""
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    monkeypatch.setattr(tc.training_manager, "get_status", lambda: {"status": "idle"})
    pieces = tc.render(tc.workspace_state("demo"), {}, {}, [], operator)["pieces"]
    assert "shep-rb-nojob" in pieces["runbar"]
    assert pieces["why"] == "" and "no training" not in pieces["chip"]
    assert pieces["pill"].count("no training job since the server started") == 1
    assert 'class="shep-pill shep-pill-idle"' in pieces["pill"]
    css = tc.PAGE_CSS
    assert (f"{tc._PAGE} .shep-rb-nojob #shep-train-stop {{ display: none !important; }}") in css
    idle = css.split(f"{tc._PAGE} #shep-train-pill .shep-pill-idle {{", 1)[1].split("}", 1)[0]
    for rule in ("border-color: transparent;", "background: none;", "padding-left: 0;",
                 "font-weight: 400;", "color: var(--shep-muted);"):
        assert rule in idle, rule
    # A running job draws Stop again, with no "nojob" class.
    for status in ({"status": "running", "job_id": "j", "current_epoch": 1, "total_epochs": 2},
                   {"status": "stopping", "job_id": "j"}):
        assert _view(status)["stop_shown"] is True, status
    for status in ({"status": "completed"}, {"status": "failed"}, {"status": "stopped"}):
        assert _view(status)["stop_shown"] is False, status


def _view(status=None, ws=None, mode=None, access=None, active=None, gpu=None):
    ws = ws if ws is not None else {"row": {"name": "demo", "trainable": True,
                                            "dataset_fingerprint": "a" * 64}}
    return tc.run_bar_view(status or {"status": "idle"}, ws, mode or {},
                           access=access or _Access(True), active=active, gpu=gpu)


def test_the_run_bars_actions_and_their_one_reason():
    """L8 §2.3 (R-WHY, SW-LK5): beside the actions only a cause of their own,
    a phrase keyed to the one place its whole reason is said (D8's chip, the
    GPU chip); a dataset-level cause is the facts slot's, under Dataset; a
    running job dims Start and Continue… with no words of their own, its
    state the cause. The one-line form only while the facts are the
    identity and no phrase is drawn."""
    idle = _view()
    assert (idle["start"], idle["cont"], idle["stop"]) == (True, True, False)
    # R-39: with no job, Stop is not drawn, so nothing says it is dimmed.
    assert idle["phrase"] == "" and idle["stop_shown"] is False and idle["one_line"] is True
    assert "dataset fingerprint" in idle["facts"]

    running = _view({"status": "running", "current_epoch": 3, "total_epochs": 12})
    assert (running["start"], running["cont"], running["stop"]) == (False, False, True)
    assert running["phrase"] == "" and "in use by the running job" in running["facts"]
    # The bar counts completed work (BACKLOG 117): epoch 3 in progress, its batch unknown.
    assert running["progress"] == pytest.approx(2 / 12) and running["one_line"] is True
    confirming = _view({"status": "running", "job_id": "j1"}, mode={"confirm": "j1"})
    assert confirming["stop"] is False
    # A confirmation asked for an earlier job is not this job's.
    earlier = _view({"status": "running", "job_id": "j2"}, mode={"confirm": "j1"})
    assert earlier["stop"] is True

    read_only = _view(access=_Access(False, "not_loopback"))
    assert not any(read_only[k] for k in ("start", "cont", "stop", "resume"))
    # R-WHY: who can act, a phrase that opens the D8 chip's whole reason (said there, once).
    assert "Operator controls only</button>" in read_only["phrase"]
    assert 'data-why="d8"' in read_only["phrase"] and "request not local" not in read_only["phrase"]
    assert f'data-for="{tc.RUN_BAR_ACTIONS}"' in read_only["phrase"]
    assert read_only["one_line"] is False                 # a phrase forbids the one-line form

    # A GPU holder: the GPU chip's phrase (the chip says the holder, once), then the run
    # bar's link to a test run.
    test_run = _view(gpu={"text": "GPU job: test run (mygene2-2026-09 · 00:01:42)", "test": True})
    assert test_run["start"] is False and test_run["cont"] is False
    assert 'data-why="gpu_busy"' in test_run["phrase"] and "GPU in use" in test_run["phrase"]
    assert "mygene2-2026-09" not in test_run["phrase"]
    assert 'data-act="open-test"' in test_run["phrase"]
    cli = _view(gpu={"text": "GPU job: train_model.py (pid 41822, since 09:58 UTC)",
                     "test": False})
    assert 'data-why="gpu_busy"' in cli["phrase"] and "open-test" not in cli["phrase"]

    # No dataset chosen: the need after the actions, naming both, said once (checkpoint A's
    # question 1, the owner's (b) of 2026-12-09: the facts slot's notice, before them in the bar,
    # was not next to them); the facts slot names no action.
    none = _view(ws={"row": None, "choices": [["demo", "demo"]]})
    assert none["start"] is False and none["one_line"] is False
    assert tc.NONE_CHOSEN in none["phrase"] and f'data-for="{tc.RUN_BAR_ACTIONS}"' in none["phrase"]
    assert none["facts"] == ""
    # None listed yet (a usable, empty workspaces folder): the facts slot says the state and where
    # a dataset comes from, as Research › Datasets says it (built on the server, its commands
    # there); the actions say their need after them.
    unlisted = _view(ws={"row": None, "choices": []})
    assert unlisted["start"] is False and tc.NONE_LISTED in unlisted["phrase"]
    assert f'data-for="{tc.RUN_BAR_ACTIONS}"' in unlisted["phrase"]
    facts = re.sub(r"<[^>]+>", "", unlisted["facts"])
    assert tc.NOTHING_LISTED["summary"] in facts and "on the server" in facts
    assert 'data-shep-go="datasets"' in unlisted["facts"] and "choose" not in facts.lower()
    assert "data-for" not in unlisted["facts"]
    untrainable = _view(ws={"row": {"name": "scratch_ws", "trainable": False,
                                    "not_trainable": "x", "manifest": "absent"}})
    assert untrainable["start"] is False and untrainable["phrase"] == ""
    assert "not trainable: no split manifest" in untrainable["facts"]
    assert r.need_words("not trainable: no split manifest") in untrainable["drawer_reason"]


def test_with_the_drawer_open_continue_training_follows_the_chosen_parent():
    """The drawer's start (Continue Training, or Start branch for Branch)
    follows the chosen parent, and its reason is beside it, in the drawer's
    footer, in its own words (ops-wiring round B1c; the skill's §9). The run
    bar draws none of its actions while the drawer is open, so it says no
    reason (R-49: "Start disabled: close Continue… to start a new run.")."""
    ws = {"row": {"name": "demo", "trainable": True, "dataset_fingerprint": "a" * 64}}
    nothing = _view(ws=ws, mode={"drawer": True, "parent": {}})
    assert nothing["start"] is False and nothing["resume"] is False
    assert nothing["phrase"] == "" and nothing["one_line"] is True
    assert r.need_words("choose a checkpoint first") in nothing["drawer_reason"]
    same = _view(ws=ws, mode={"drawer": True, "parent": {"chosen": True, "fingerprint": "a" * 64}})
    assert same["resume"] is True and same["drawer_reason"] == ""
    differs = _view(ws=ws, mode={"drawer": True,
                                 "parent": {"chosen": True, "fingerprint": "e" * 64}})
    assert differs["resume"] is False
    assert "the parent’s dataset" not in differs["phrase"] + differs["facts"]  # not in the bar
    assert r.need_words("the parent’s dataset is not this workspace’s current "
                        "one") in differs["drawer_reason"]
    assert "run bar above" not in differs["drawer_reason"]
    # A refused check, by what it refused and what to do (the B1c review: one
    # sentence blamed the checkpoint for every refusal).
    refused = _view(ws=ws, mode={"drawer": True,
                                 "parent": {"chosen": True, "refused": tc.REFUSED_PARENT}})
    assert refused["resume"] is False
    assert "cannot be continued" in refused["drawer_reason"]
    branch = _view(ws=ws, mode={"drawer": True, "operation": "branch",
                                "parent": {"chosen": True, "refused": tc.REFUSED_PARENT}})
    assert (r.need_words("the check says this checkpoint cannot be branched")
            in branch["drawer_reason"])
    edited = _view(ws=ws, mode={"drawer": True, "operation": "branch",
                                "parent": {"chosen": True, "refused": tc.REFUSED_SETTINGS}})
    assert edited["resume"] is False
    assert r.need_words("the check refuses a setting you edited. Change it, then "
                        "check again.") in edited["drawer_reason"]
    for source, action in ((tc.CONTINUE_FROM_LIST, "Refresh the list, then check it again."),
                           (tc.CONTINUE_FROM_PATH,
                            "Click Check checkpoint to read the file there now.")):
        changed = _view(ws=ws, mode={"drawer": True, "parent": {
            "chosen": True, "source": source, "refused": tc.REFUSED_CHANGED}})
        assert changed["resume"] is False
        assert r.need_words(f"the checkpoint changed since it was chosen. "
                            f"{action}") in changed["drawer_reason"]
    # A cause before the drawer's own names the drawer's start too.
    busy = _view({"status": "running"}, ws=ws, mode={"drawer": True, "operation": "branch"})
    assert r.need_words("a training job is running") in busy["drawer_reason"]
    assert busy["phrase"] == ""
    # Closed, the run bar's state says it (the state slot), no words beside the actions.
    closed = _view({"status": "running"}, ws=ws, mode={})
    assert closed["phrase"] == ""
    assert r.need_words("a training job is running") not in closed["facts"]


def test_the_gpu_line_comes_from_the_runner_and_the_lock_holder():
    test = tc._gpu_line({"job_type": "test", "start_time": "2026-10-20T10:00:00",
                         "status": "running"}, None,
                        {"inputs": {"version_label": "mygene2-2026-09"}}, operator=True)
    assert test["test"] is True and test["text"].startswith("GPU job: test run (mygene2-2026-09 · ")
    held = {"configured": True, "problem": None, "holder_alive": True,
            "holder": {"command": "train_model.py", "pid": 41822,
                       "started_at": "2026-10-20T09:58:00+00:00"},
            "held_by": "train_model.py (pid 41822)"}
    cli = tc._gpu_line(None, held, None, operator=False)
    assert cli == {"text": "GPU job: train_model.py (pid 41822, since 09:58 UTC)",
                   "test": False, "unset": False, "notice": None}
    assert tc._gpu_line(None, {"configured": True, "held_by": None}, None,
                        operator=True) is None
    problem = tc._gpu_line(None, {"configured": True, "problem": "/srv/lock is a directory"},
                           None, operator=False)
    assert problem["text"] == "the GPU lock cannot be used"            # no path to read-only
    # The contract the page's notice reads (the UI sweep's shim, `workspaces.lock_notice`):
    # the lock's notice and whether no workspaces folder is the cause; no path to read-only.
    assert problem["unset"] is False and problem["notice"]["kind"] == "error"
    assert "/srv/lock" not in repr(problem["notice"])
    unset = tc._gpu_line(None, {"configured": False, "unset": True, "problem": "x"}, None,
                         operator=True)
    assert unset["unset"] is True and unset["notice"]["key"] == "gpu_lock"
    assert unset["notice"]["cause"] == "workspaces_root"
    assert test["unset"] is False and test["notice"] is None


def test_first_use_says_the_cause_once_in_the_bar_and_start_points_to_it(monkeypatch):
    """The owner's C of 2026-11-24 (L8 §2.3, R-WHY's same-bar rule): at first
    use the run bar said one cause in three places, the notice on its first
    line, "Needs a workspaces folder" beside Start and Continue…, and the run
    view's "No run to show: no workspaces folder is set (see above).", a
    pointer to a reason that may have scrolled away. Now the facts slot under
    Dataset holds the one notice (the workspaces folder's, the GPU lock's
    merged into its Details: it follows from the folder), with the page's
    consequence and its next step as a link; and the run view says what will
    appear, never the cause or a pointer. Checkpoint A's question 1, the
    owner's (b) of 2026-12-09 (LR1's A6): the notice named Start and Continue…
    from before them in the bar (R-WHY's same-bar rule), which is not next to
    them; their reason is now the notice's phrase after them, once for both,
    naming both and keyed to the notice drawn. The notice is chosen by the readers' ``unset`` flags
    (`workspaces.setting_notice`, `lock_notice`), never by their words. A
    read-only request sees the same notice (it names no server path), and
    D8's phrase beside the actions: two causes, two statements."""
    from src.config.server_settings import (
        GPU_LOCK_NOT_CONFIGURED,
        WORKSPACES_ROOT_NOT_SET,
        WORKSPACES_ROOT_NOTICE,
    )
    from src.webui.components.workspaces import lock_notice, notice_view

    ws = {**tc.empty_workspace(), "problem": WORKSPACES_ROOT_NOT_SET,
          "notice": notice_view(WORKSPACES_ROOT_NOTICE)}
    unset = {"configured": False, "unset": True, "problem": GPU_LOCK_NOT_CONFIGURED}
    gpu = tc._gpu_line(None, unset, None, operator=True)
    view = _view(ws=ws, gpu=gpu)
    assert (view["start"], view["cont"]) == (False, False)
    facts = view["facts"]
    assert facts.count('data-notice="workspaces_root"') == 1
    assert 'data-notice-also="gpu_lock"' in facts
    assert "data-for" not in facts
    words = re.sub(r"<[^>]+>", "", facts)
    assert words.count("No workspaces folder is set.") == 1 and tc.NEEDS_FOLDER in words
    assert 'data-shep-go="settings"' in facts and "Details ›" in facts
    # After Start and Continue…, grouped with them: the notice's phrase, once, naming both and
    # keyed to the notice drawn (activated, it brings the notice into view with the focus on its
    # link), never the notice's words again; the one-line form is not taken.
    assert view["one_line"] is False
    short = r.REASON_PHRASES["workspaces_root"]
    assert view["phrase"].count(f">{short}<") == 1
    assert f'data-for="{tc.RUN_BAR_ACTIONS}"' in view["phrase"]
    assert 'data-why-notice="gpu_lock workspaces_root"' in view["phrase"]
    assert "No workspaces folder is set." not in view["phrase"]
    for whole in (WORKSPACES_ROOT_NOT_SET, GPU_LOCK_NOT_CONFIGURED):
        assert whole not in facts and r.e(whole) not in facts
    # The run view says what will appear: neither the cause's words nor a pointer to them.
    line = tc.no_run_words(ws, operator=True)
    assert line == tc.NO_RUN_TO_SHOW
    for said in ("workspaces folder", ws["notice"]["short"], short.lower(), "see above",
                 "see below", "(see"):
        assert said.lower() not in line.lower(), said
    # The drawer's start, away from the bar, says its phrase, which focuses the bar's notice.
    assert view["drawer_reason"] == r.phrase_line(gpu["notice"], control=tc.DRAWER_START)
    assert ">Needs a workspaces folder<" in view["drawer_reason"]
    assert 'data-why-notice="gpu_lock workspaces_root"' in view["drawer_reason"]
    # The drawer open: the run bar draws no action, so no phrase; the facts stay, the
    # screen's one word on its dataset.
    opened = _view(ws=ws, gpu=gpu, mode={"drawer": True})
    assert opened["phrase"] == "" and opened["facts"] == facts
    # A read-only request: D8's phrase beside the actions, and the same notice in the facts.
    refused = _view(ws=ws, gpu=tc._gpu_line(None, unset, None, operator=False),
                    access=_Access(False, "not_loopback"))
    assert "Operator controls only" in refused["phrase"]
    assert 'data-notice="workspaces_root"' in refused["facts"] and "data-notice" not in refused["phrase"]
    # A lock that cannot be used for another reason, the folder set and a dataset chosen: the
    # facts are the identity, and beside the actions the GPU chip's phrase, which opens the
    # chip's whole reason (its problem said there for an operator only, never in the phrase).
    problem = {"configured": True, "problem": "/srv/workspaces/.shepherd-gpu.lock is a directory"}
    for operator in (True, False):
        seen = _view(gpu=tc._gpu_line(None, problem, None, operator=operator))
        assert 'data-why="gpu_problem"' in seen["phrase"] and "disabled" not in seen["phrase"]
        assert "/srv" not in seen["phrase"] and "dataset fingerprint" in seen["facts"]
        assert "data-notice" not in seen["facts"] + seen["phrase"]
    # Nothing to say: the identity alone, and nothing beside the actions.
    assert _view()["phrase"] == "" and "data-notice" not in _view()["facts"]
    assert lock_notice({"configured": True, "problem": None}) is None


def test_the_run_view_says_what_will_appear_never_the_bars_cause():
    """The skill's §9 and L8 §2.3: the run view's empty sentence says what will
    appear; with no dataset chosen, whatever the cause (no workspaces folder,
    none listed, none chosen), the run bar's facts slot says the cause once,
    so the run view does not restate it; with one chosen, no run yet (by who
    can start one)."""
    for ws in ({"choices": [], "notice": None}, {"choices": [["demo", "demo"]]}, {}):
        assert tc.no_run_words(ws, operator=True) == tc.NO_RUN_TO_SHOW
    chosen = {"row": {"name": "demo"}}
    assert tc.no_run_words(chosen, operator=True) == tc.NO_RUN_YET
    assert tc.no_run_words(chosen, operator=False) == tc.NO_RUN_YET_READ_ONLY
    assert tc._chart_token(None, {}, operator=True, ws={"choices": []}) == {
        "run": None, "rev": 0, "empty": tc.NO_RUN_TO_SHOW}
    assert tc.NO_RUN_TO_SHOW.startswith("No run to show yet: ")
    from tests.fixtures.review import copy_review

    copy_review("semicolons", 'training_console.NO_RUN_TO_SHOW', [tc.NO_RUN_TO_SHOW] if ";" in tc.NO_RUN_TO_SHOW else [])  # copy review (LR1f)


def test_the_run_shown_is_the_runners_else_the_workspaces_latest(root, monkeypatch):
    ws = tc.workspace_state("demo")
    cache = {}
    run = tc._current_run({"status": "idle"}, ws, cache)
    assert run["id"] == "demo/gatv2/20261018-142000_run_d41f8b" and run["latest"] is True
    job_run = root / "resampled" / "runs" / "sage" / "20261020-090000_run_aaaaaa"
    job_run.mkdir(parents=True)
    run = tc._current_run({"status": "running", "job_id": "j1", "run_dir": str(job_run)}, ws,
                          cache)
    assert run["id"] == "resampled/sage/20261020-090000_run_aaaaaa" and run["latest"] is False
    assert run["workspace"] == "resampled"
    # A workspace the server does not list: the job names the run.
    outside = Path(str(root) + "-elsewhere") / "runs" / "gatv2" / "r"
    assert tc._current_run({"status": "running", "job_id": "j2", "run_dir": str(outside)}, ws,
                           {})["id"] == "job:j2"


@pytest.mark.parametrize("run_id", [
    "demo/gatv2/../../../etc", "demo/gatv2/20261018-142000_run_d41f8b/../x", "../demo/gatv2/x",
    "demo/gatv2", "demo/xyz/20261018-142000_run_d41f8b", "nope/gatv2/20261018-142000_run_d41f8b",
    "/abs/path", "job:none", None, 3, "demo/gatv2/" + "x" * 500,
])
def test_the_server_functions_answer_only_for_a_run_the_server_lists(root, run_id):
    assert tc.resolve_run(run_id) is None
    payload = tc.training_chart_series({"run": run_id, "rev": 1})
    assert payload["run"] is None and payload["charts"] == []
    assert tc.training_chart_csv({"run": run_id})["csv"] == ""


def test_a_run_entry_leaving_its_workspace_or_not_a_directory_is_not_read(root, tmp_path):
    """A run directory is found by listing ``runs/<arch>/``; an entry that is a
    link to a directory outside the workspace (another workspace's run, or any
    directory with a metrics log) or a plain file is not a run the server
    lists, so neither server function reads it."""
    outside = tmp_path / "elsewhere" / "run"
    (outside / "logs").mkdir(parents=True)
    (outside / "logs" / "train_1.json").write_text(json.dumps(_metrics(3)))
    arch = root / "demo" / "runs" / "gatv2"
    (arch / "20261019-000000_run_link").symlink_to(outside, target_is_directory=True)
    (arch / "20261019-000000_run_file").write_text("not a run")
    for run_id in ("demo/gatv2/20261019-000000_run_link", "demo/gatv2/20261019-000000_run_file"):
        assert tc.resolve_run(run_id) is None
        assert tc.training_chart_series({"run": run_id, "rev": 1})["charts"] == []
        assert tc.training_chart_csv({"run": run_id})["csv"] == ""
    # The listed run beside them still answers.
    assert tc.resolve_run("demo/gatv2/20261018-142000_run_d41f8b") is not None


def test_an_architecture_that_is_not_one_never_lists_another_directory(root):
    """M5-3 review ARCH-10 (d), C1: the run id's directory is matched against
    the names the workspace's runs/ lists, never joined onto a path.
    ``demo/../runs`` would otherwise list the workspace's own directory
    (``runs/..``) and find ``runs`` there, inside the workspace, as a "run"."""
    assert (root / "demo" / "runs").is_dir()
    for run_id in ("demo/../runs", "demo/./gatv2", "demo/GAT/20261018-142000_run_d41f8b",
                   "demo/GATV2/20261018-142000_run_d41f8b"):
        assert tc.resolve_run(run_id) is None, run_id
        assert tc.training_chart_series({"run": run_id, "rev": 1})["charts"] == []


#: A base run's log (`lp_task.validate`, the Trainer's ``val_`` prefix) and a
#: Fine-tune child's (`finetune_task`'s pooled report).
BASE_LOG = {"train": [{"epoch": e, "train_loss": 1.0 / (e + 1), "learning_rate": 1e-4}
                      for e in range(3)],
            "validation": [{"epoch": e, "val_lp_accuracy": 0.5 + 0.1 * e, "val_lp_roc_auc": 0.6,
                            "val_lp_average_precision": 0.55, "val_lp_loss": 1.0 - 0.1 * e,
                            "val_lp_positives": 34} for e in range(3)]}
CHILD_LOG = {"train": [{"epoch": e, "train_loss": 2.0 / (e + 1), "learning_rate": 1e-5}
                       for e in range(2)],
             "validation": [{"epoch": e, "val_pooled_mrr": 0.2 + 0.05 * e, "val_pooled_top1": 0.1,
                             "val_pooled_top10": 0.4, "val_pooled_top3": 0.2,
                             "val_macro_recall@10": 0.3, "val_coverage": 1.0}
                            for e in range(2)]}


def test_a_bundle_run_is_listed_and_charted(root):
    """G2: a model bundle's run (``runs/gatv2/``) is a run the server lists,
    so its charts and CSV answer; before, only a ShepherdGNN conv type was."""
    run = root / "demo" / "runs" / "gatv2" / "20261028-100000_base_abcdef"
    (run / "logs").mkdir(parents=True)
    (run / "logs" / "train_20261028_100000.json").write_text(json.dumps(BASE_LOG))
    run_id = "demo/gatv2/20261028-100000_base_abcdef"
    assert tc.resolve_run(run_id) == run
    payload = tc.training_chart_series({"run": run_id, "rev": 6})
    assert payload["run"] == run_id and [c["id"] for c in payload["charts"]] == [
        "loss", "mrr", "hits", "lr"]
    assert tc.training_chart_csv({"run": run_id})["csv"].startswith("epoch,split,")


def test_the_charts_draw_what_a_base_and_a_task_model_log_and_no_empty_chart():
    """G3: the middle two charts follow the run's kind, by the keys its log
    holds: a base's LP accuracy, then its ROC-AUC and AP (and its LP loss as
    the validation loss); a task model's pooled MRR, then its pooled top-k by
    cut-off (no validation loss: train only). Every chart has a series."""
    base = {c["id"]: c for c in tc.training_charts(BASE_LOG)}
    assert base["mrr"]["title"] == "LP accuracy (validation, Trainer)"
    assert [s["label"] for s in base["mrr"]["series"]] == ["LP accuracy"]
    assert base["mrr"]["series"][0]["values"] == [0.5, 0.6, 0.7]
    assert base["hits"]["title"] == "ROC-AUC and AP (validation, Trainer)"
    assert [s["label"] for s in base["hits"]["series"]] == ["ROC-AUC", "AP"]
    assert [s["label"] for s in base["loss"]["series"]] == ["train", "validation"]
    child = {c["id"]: c for c in tc.training_charts(CHILD_LOG)}
    assert child["mrr"]["title"] == "Pooled MRR (validation, Trainer)"
    assert [s["label"] for s in child["mrr"]["series"]] == ["pooled MRR"]
    assert child["hits"]["title"] == "Pooled top-k (validation, Trainer)"
    assert [s["label"] for s in child["hits"]["series"]] == ["top-1", "top-3", "top-10"]
    assert [s["label"] for s in child["loss"]["series"]] == ["train"]
    for charts in (base, child):
        assert all(chart["series"] for chart in charts.values()), charts
    assert tc.validation_kind(BASE_LOG["validation"]) == "base"
    assert tc.validation_kind(CHILD_LOG["validation"]) == "finetune"
    assert tc.validation_kind([{"epoch": 0, "val_mrr": 0.1, "val_hits@1": 0.05,
                                "val_hits@10": 0.2}]) == "other"
    # Before the first validation the two charts wait, titled for any run.
    waiting = {c["id"]: c for c in tc.training_charts({"train": BASE_LOG["train"],
                                                       "validation": []})}
    assert waiting["mrr"]["title"] == "Validation figure (Trainer)"
    assert waiting["mrr"]["series"] == [] and waiting["loss"]["series"]


def test_a_plain_val_loss_log_draws_both_loss_series_and_its_values_unchanged(root):
    """R1 (the reviewer's K8 closeout review, adopted by the owner): a plain log
    with epoch, train_loss, learning_rate and val_loss (no model spec, no
    stage's selection figure, no MRR or Hits@K) still draws the Loss chart with
    its train and validation series, its values and its CSV as logged; nothing
    reads it as a run without validation. B69-T1: its middle two charts say the
    run logs only its loss (they read the generic "No other figure charted:
    Export CSV has every logged figure" and "No further figure charted")."""
    log = {"train": [{"epoch": 0, "train_loss": 1.0, "learning_rate": 0.001}],
           "validation": [{"epoch": 0, "val_loss": 0.8}]}
    charts = {c["id"]: c for c in tc.training_charts(log)}
    assert [s["label"] for s in charts["loss"]["series"]] == ["train", "validation"]
    assert charts["loss"]["x"] == [1]
    assert [s["values"] for s in charts["loss"]["series"]] == [[1.0], [0.8]]
    assert charts["lr"]["series"][0]["values"] == [0.001]
    assert tc.validation_kind(log["validation"]) == "loss"
    assert charts["mrr"]["series"] == [] and charts["hits"]["series"] == []
    assert charts["mrr"]["title"] == "Validation figure (Trainer)"
    assert charts["hits"]["title"] == "More validation figures (Trainer)"
    assert charts["mrr"]["empty"] == tc.LOSS_ONLY_LOGGED == (
        "This run logs only its loss: the Loss chart draws it.")
    assert charts["hits"]["empty"] == tc.NOT_IN_THE_LOG
    assert not [c["title"] for c in charts.values() if "charted" in c["title"]]
    # A base's LP loss alone, beside its epoch and time, is its loss alone too.
    assert tc.validation_kind([{"epoch": 0, "timestamp": "t", "val_lp_loss": 0.7}]) == "loss"
    assert tc._metrics_csv_text(log).splitlines() == [
        "epoch,split,learning_rate,train_loss,val_loss",
        "1,train,0.001,1.0,", "1,validation,,,0.8"]

    run = root / "demo" / "runs" / "gat" / "20261001-000000_plain_aaaaaa"
    (run / "logs").mkdir(parents=True)
    (run / "logs" / "train_20261001_000000.json").write_text(json.dumps(log))
    run_id = "demo/gat/20261001-000000_plain_aaaaaa"
    assert tc.resolve_run(run_id) == run, "a run under any directory of runs/ is listed"
    served = {c["id"]: c for c in tc.training_chart_series({"run": run_id, "rev": 2})["charts"]}
    assert [s["values"] for s in served["loss"]["series"]] == [[1.0], [0.8]]
    assert tc.training_chart_csv({"run": run_id})["csv"] == tc._metrics_csv_text(log)


def test_a_log_with_figures_this_build_does_not_chart_gets_the_generic_state():
    """N8 (TM28): the history-only MRR and Hits@K charts retired. A log whose
    validation entries hold only such figures gets one generic state: the
    middle two charts say no figure is charted and draw no series; its Loss
    chart and learning rate are as for any run, and the CSV still holds every
    key it logged."""
    log = {"train": [{"epoch": e, "train_loss": 1.0 - 0.1 * e, "learning_rate": 1e-3}
                     for e in range(2)],
           "validation": [{"epoch": e, "val_mrr": 0.1 * e, "val_hits@1": 0.05,
                           "val_hits@10": 0.2, "val_loss": 0.9 - 0.1 * e}
                          for e in range(2)]}
    assert tc.validation_kind(log["validation"]) == "other"
    charts = {c["id"]: c for c in tc.training_charts(log)}
    for chart_id in ("mrr", "hits"):
        assert charts[chart_id]["series"] == [] and charts[chart_id]["x"] == []
        assert "No" in charts[chart_id]["title"] and "charted" in charts[chart_id]["title"]
    assert [s["label"] for s in charts["loss"]["series"]] == ["train", "validation"]
    assert charts["lr"]["series"]
    header = tc._metrics_csv_text(log).splitlines()[0].split(",")
    assert {"val_mrr", "val_hits@1", "val_hits@10", "val_loss", "train_loss",
            "learning_rate"} <= set(header)


def test_the_series_function_returns_the_four_charts_of_a_listed_run(root):
    run_id = "demo/gatv2/20261018-142000_run_d41f8b"
    assert tc.resolve_run(run_id) == root / "demo" / "runs" / "gatv2" / "20261018-142000_run_d41f8b"
    payload = tc.training_chart_series([{"run": run_id, "rev": 12}])
    assert payload["run"] == run_id and payload["rev"] == 12
    by_id = {c["id"]: c for c in payload["charts"]}
    assert list(by_id) == ["loss", "mrr", "hits", "lr"]
    # A finetune logs no validation loss, so its Loss chart draws training
    # only, and says so in its title: a chart of one series draws no legend
    # key (R-54; the T06 review: its key "train" was the one left).
    assert [s["label"] for s in by_id["loss"]["series"]] == ["train"]
    assert by_id["loss"]["title"] == "Loss (train)"
    assert by_id["mrr"]["title"] == "Pooled MRR (validation, Trainer)"
    assert [s["label"] for s in by_id["hits"]["series"]] == ["top-1", "top-3", "top-10"]
    assert by_id["lr"]["yScale"] == "log" and by_id["loss"]["yScale"] == "linear"
    assert by_id["loss"]["x"] == [1, 2, 3, 4, 5, 6]
    assert by_id["lr"]["series"][0]["values"][0] == 0.0     # the browser draws it as a gap
    # R-54: the learning rate says its scale; the shared epoch axis is labelled
    # once, by the figure, not under each bottom chart.
    assert by_id["lr"]["title"] == "Learning rate (log scale)"
    assert payload["xLabel"] == tc.SHARED_AXIS == "Epoch (shared axis)"
    assert not [c for c in payload["charts"] if "xLabel" in c]
    json.dumps(payload)


def test_every_chart_of_one_series_is_titled_by_it():
    """R-54: a chart of one series draws no legend key (the charts module's
    `keyed`), so its title is what names the series: the Trainer's figure and
    the learning rate by their own titles; the Loss chart of a log with only
    the training loss "Loss (train)" (it kept a key "train" under "Loss", the
    T06 review), with both losses "Loss" and a key each; companions with one
    of theirs logged, that one ("ROC-AUC", "Pooled top-10")."""
    base = {"train": [{"epoch": 0, "total": 0.9, "learning_rate": 1e-3}],
            "validation": [{"epoch": 0, "val_lp_accuracy": 0.6, "val_lp_roc_auc": 0.7,
                            "val_lp_loss": 0.8}]}
    task = {"train": [{"epoch": 0, "train_loss": 0.9, "learning_rate": 1e-3}],
            "validation": [{"epoch": 0, "val_pooled_mrr": 0.2, "val_pooled_top10": 0.4}]}
    seen = {}
    for name, history in (("base", base), ("task", task)):
        for chart in tc.training_charts(history):
            seen[name, chart["id"]] = chart["title"]
            labels = [s["label"] for s in chart["series"]]
            if len(labels) == 1:
                assert labels[0].lower() in chart["title"].lower(), (name, chart)
    assert seen == {
        ("base", "loss"): "Loss", ("base", "mrr"): "LP accuracy (validation, Trainer)",
        ("base", "hits"): "ROC-AUC (validation, Trainer)", ("base", "lr"): "Learning rate (log scale)",
        ("task", "loss"): "Loss (train)", ("task", "mrr"): "Pooled MRR (validation, Trainer)",
        ("task", "hits"): "Pooled top-10 (validation, Trainer)",
        ("task", "lr"): "Learning rate (log scale)"}
    # Both companions logged: the chart's own title, a key each.
    both = {**base, "validation": [{**base["validation"][0], "val_lp_average_precision": 0.5}]}
    assert tc.training_charts(both)[2]["title"] == "ROC-AUC and AP (validation, Trainer)"


def test_a_top_k_that_appears_later_joins_its_chart():
    history = {"train": [], "validation": [{"epoch": 0, "val_pooled_mrr": 0.2,
                                            "val_pooled_top1": 0.1, "val_pooled_top10": 0.2},
                                           {"epoch": 1, "val_pooled_mrr": 0.2,
                                            "val_pooled_top1": 0.1, "val_pooled_top3": 0.15,
                                            "val_pooled_top10": 0.2}]}
    hits = tc.training_charts(history)[2]
    assert [s["label"] for s in hits["series"]] == ["top-1", "top-3", "top-10"]
    assert hits["series"][1]["values"] == [None, 0.15]


def test_export_csv_is_the_whole_log_as_text(root):
    out = tc.training_chart_csv({"run": "demo/gatv2/20261018-142000_run_d41f8b"})
    lines = out["csv"].splitlines()
    assert lines[0] == ("epoch,split,learning_rate,train_loss,val_pooled_mrr,"
                        "val_pooled_top1,val_pooled_top10,val_pooled_top3")
    assert len(lines) == 1 + 12 and lines[1].startswith("1,train,0.0,")
    assert out["filename"] == "training_metrics_gatv2_20261018-142000_run_d41f8b.csv"


def test_the_chart_token_counts_rows_again_only_when_the_log_changed(root, monkeypatch):
    ws = tc.workspace_state("demo")
    cache = {}
    run = tc._current_run({"status": "idle"}, ws, cache)
    reads = []
    original = tc.training_manager.get_metrics_history

    def counted(run_dir=None):
        reads.append(run_dir)
        return original(run_dir)

    monkeypatch.setattr(tc.training_manager, "get_metrics_history", counted)
    assert tc._chart_token(run, cache, operator=True) == {"run": run["id"], "rev": 12}
    assert tc._chart_token(run, cache, operator=False) == {"run": run["id"], "rev": 12}
    assert len(reads) == 1
    log = run["path"] / "logs" / "train_20261018_142000.json"
    log.write_text(json.dumps(_metrics(7)))
    assert tc._chart_token(run, cache, operator=True)["rev"] == 14 and len(reads) == 2
    assert tc._chart_token(None, cache, operator=True) == {"run": None, "rev": 0,
                                                           "empty": tc.NO_RUN_YET}


def test_the_used_dataset_fingerprint_is_an_operators_and_compared_in_full():
    ws = {"row": {"dataset_fingerprint": "a" * 64}, "digits": 12}
    run = tc.RunRef(id="demo/gatv2/r", label="gatv2/r", path=Path("/x"), workspace="demo",
                    latest=True)
    same = tc.run_head_html(run, ws, operator=True,
                            snapshot={"readable": True, "dataset_fingerprint": "a" * 64})
    # The tag; Details says the relation, not the run bar's fingerprint again (R-41).
    assert "same dataset as the run bar" in same and "a" * 12 not in same
    assert "<dt class=\"shep-k\">Dataset used</dt><dd class=\"shep-v\">same as the run bar</dd>" in same
    # By the shared OK mark, never a check glyph of the page's own (B5), and
    # quiet: a normal state is the mark and its word, never a tag (R-57).
    assert r.status_mark("ok", "same dataset as the run bar") in same
    assert "shep-tag" not in same
    other = tc.run_head_html(run, ws, operator=True,
                             snapshot={"readable": True, "dataset_fingerprint": "a" * 12 + "b" * 52})
    # 12 equal digits are not equal: a condition to watch, by the one mark (▲, amber).
    assert tc.r.warn_chip("not the selected dataset") in other
    assert r.fingerprint_value("a" * 12 + "b" * 52, what="dataset fingerprint") in other
    unreadable = tc.run_head_html(run, ws, operator=True, snapshot={"readable": False})
    assert tc.r.warn_chip("checkpoint cannot be read") in unreadable
    assert "recorded at the first checkpoint" in tc.run_head_html(run, ws, operator=True,
                                                                  snapshot=None, live=True)
    # "dataset not recorded" only when the run recorded none (the WebUI skill
    # §6); a run that recorded one beside a run-bar dataset with no
    # fingerprint cannot be compared, which is another state.
    unrecorded = tc.run_head_html(run, ws, operator=True,
                                  snapshot={"readable": True, "dataset_fingerprint": None})
    assert "dataset not recorded" in unrecorded
    bare = tc.run_head_html(run, {"row": {}, "digits": 12}, operator=True,
                            snapshot={"readable": True, "dataset_fingerprint": "a" * 64})
    assert "dataset not recorded" not in bare
    assert "dataset cannot be verified: the run bar&#x27;s dataset has no fingerprint" in bare
    read_only = tc.run_head_html(run, ws, operator=False,
                                 snapshot={"readable": True, "dataset_fingerprint": "a" * 64})
    assert "dataset not shown · operator control" in read_only
    assert "not shown: reading the checkpoint is an operator control" in read_only
    assert "a" * 12 not in read_only


def test_the_snapshot_sentence_names_no_path_to_a_read_only_request(root):
    run = tc.RunRef(id="demo/gatv2/r", label="gatv2/r", path=root / "demo" / "runs" / "gatv2" / "r",
                    workspace="demo", job=True, latest=False)
    (run["path"] / "checkpoints").mkdir(parents=True)       # a run that saved its last.pt
    snapshot = {"checkpoint": str(run["path"] / "checkpoints" / "last.pt"), "readable": True,
                "completed_epochs": 60, "target_epochs": 60, "end": "finished"}
    status = {"status": "completed", "current_epoch": 60, "total_epochs": 60}
    operator = tc.run_snapshot_html(run, status, operator=True, snapshot=snapshot)
    assert "Finished · 60 of 60 epochs completed. To train further, use Continue…" in operator
    assert str(root) not in operator and "last.pt" not in operator     # the path: Details
    ws = {"row": {"dataset_fingerprint": "a" * 64}, "digits": 12}
    head = tc.run_head_html(run, ws, operator=True, snapshot=snapshot)
    assert "<code>demo/runs/gatv2/r</code>" in head and str(root) not in head
    assert "<code>checkpoints/last.pt</code>" in head
    read_only = tc.run_snapshot_html(run, status, operator=False, snapshot=None)
    assert "Completed · epoch 60 of 60. Checkpoint details are an operator control" in read_only
    early = {**snapshot, "end": "stopped_early", "completed_epochs": 40, "target_epochs": 60}
    assert "Stopped early · 40 of 60 epochs completed. It cannot be continued." in tc.run_snapshot_html(
        run, status, operator=True, snapshot=early)
    assert "Stopped early (patience) · " in tc.run_snapshot_html(
        run, status, operator=True, snapshot={**early, "stop_reason": "patience"})
    assert "last.pt" not in read_only
    assert "last.pt" not in tc.run_head_html(run, ws, operator=False, snapshot=None)


def test_the_state_line_has_one_separator_and_no_continue_hint_with_the_drawer_open(root):
    """B72-RV1 and NEW-training-finetune-3: the finished and stopped-early lines
    carried two " · " ("Finished · 1 of 1 epochs completed · to train further,
    use Continue…") and said "use Continue…" while the Continue drawer was
    open and its button hidden. NEW-training-finetune-4: "1 of 1 epochs"."""
    run = tc.RunRef(id="demo/gatv2/r", label="gatv2/r", path=root / "demo" / "runs" / "gatv2" / "r",
                    workspace="demo", job=False, latest=True)
    run["path"].mkdir(parents=True)
    status = {"status": "idle"}
    one = {"readable": True, "completed_epochs": 1, "target_epochs": 1, "end": "finished"}
    lines = {
        "finished": tc.run_snapshot_html(run, status, operator=True, snapshot=one),
        "finished, drawer open": tc.run_snapshot_html(run, status, operator=True, snapshot=one,
                                                      drawer=True),
        "stopped early": tc.run_snapshot_html(run, status, operator=True, snapshot={
            **one, "end": "stopped_early", "completed_epochs": 40, "target_epochs": 60,
            "stop_reason": "patience"}),
        "paused": tc.run_snapshot_html(run, status, operator=True, snapshot={
            **one, "end": "paused", "completed_epochs": 3, "target_epochs": 60, "resumable": True}),
        "read-only": tc.run_snapshot_html({**run, "job": True}, {
            "status": "completed", "current_epoch": 1, "total_epochs": 1}, operator=False,
            snapshot=None),
    }
    for name, line in lines.items():
        from tests.fixtures.review import review_separators

        review_separators(f"the run view's {name} line", [line])  # copy review (LR1f)
    assert lines["finished"] == ('<span class="shep-rv-snap">Finished · 1 of 1 epoch completed. '
                                 'To train further, use Continue…</span>')
    assert lines["finished, drawer open"] == ('<span class="shep-rv-snap">Finished · 1 of 1 epoch '
                                              'completed</span>')
    assert "Continue…" not in lines["finished, drawer open"]
    assert "Stopped early (patience) · 40 of 60 epochs completed. It cannot be continued." in \
        lines["stopped early"]
    assert "3 of 60 epochs completed · can be continued" in lines["paused"]


def test_epochs_done_says_one_epoch_and_more_epochs():
    """NEW-training-finetune-4: '1 of 1 epochs completed'; the unit's number
    follows the total, and with no total the one epoch words of every page."""
    done = tc._epochs_done
    assert done({"completed_epochs": 1, "target_epochs": 1}) == "1 of 1 epoch completed"
    assert done({"completed_epochs": 1, "target_epochs": 60}) == "1 of 60 epochs completed"
    assert done({"completed_epochs": 3, "target_epochs": 3}) == "3 of 3 epochs completed"
    assert done({"completed_epochs": 1, "target_epochs": None}) == "1 epoch completed"
    assert done({"completed_epochs": 5}) == "5 epochs completed"
    assert done({"completed_epochs": None, "target_epochs": None}) == "epochs not recorded"


def test_a_run_that_kept_only_best_pt_names_its_dataset_and_its_state(root):
    """B69-T2: the run view read ``last.pt`` alone, so a run that kept only a
    ``best.pt`` (which its Continue drawer lists) read "dataset not recorded
    (no checkpoint)" and "No checkpoint saved, so nothing can be continued".
    The snapshot is the run's latest saved file (`checkpoint_paths.latest_saved`:
    its ``last.pt``, else its newest file), read once per change of it."""
    from src.utils.checkpoint_io import write_checkpoint

    run = tc.RunRef(id="demo/gatv2/b", label="gatv2/b", path=root / "demo" / "runs" / "gatv2" / "b",
                    workspace="demo", job=False, latest=True)
    best = run["path"] / "checkpoints" / "best.pt"
    write_checkpoint({"checkpoint_kind": "training_state", "epoch": 3,
                      "training_input_digests": {"split_manifest": "d" * 64},
                      "progress": {"completed_epochs": 4, "end": "finished",
                                   "stage": {"start_epoch": 0, "target_epochs": 4}}}, best)
    cache = {}
    snapshot = tc._snapshot_for(run, cache)
    assert snapshot["checkpoint"] == str(best) and snapshot["dataset_fingerprint"] == "d" * 64
    ws = {"row": {"dataset_fingerprint": "d" * 64}, "digits": 12}
    head = tc.run_head_html(run, ws, operator=True, snapshot=snapshot)
    assert "same dataset as the run bar" in head and "no checkpoint" not in head
    line = tc.run_snapshot_html(run, {"status": "idle"}, operator=True, snapshot=snapshot)
    assert "Finished · 4 of 4 epochs completed" in line and "No checkpoint" not in line
    assert not tc._snapshot_sentence(snapshot).startswith("No checkpoint")
    # A last.pt written since is the one read.
    last = best.with_name("last.pt")
    write_checkpoint({"checkpoint_kind": "training_state", "epoch": 4,
                      "training_input_digests": {"split_manifest": "e" * 64},
                      "progress": {"completed_epochs": 5, "end": "paused",
                                   "stage": {"start_epoch": 0, "target_epochs": 6}}}, last)
    again = tc._snapshot_for(run, cache)
    assert again["checkpoint"] == str(last) and again["dataset_fingerprint"] == "e" * 64
    # No file at all is still "no checkpoint".
    empty = tc.RunRef(run, id="demo/gatv2/e", path=root / "demo" / "runs" / "gatv2" / "e")
    (empty["path"] / "checkpoints").mkdir(parents=True)
    assert tc._snapshot_for(empty, {}) is None


def test_a_best_pt_saved_mid_run_is_said_as_that_files_state_not_the_runs(root):
    """The T06 review of B69-T2: a run that trained 4 epochs and kept only a
    ``best.pt`` saved at epoch 2 (a real best or top-k file records no end
    mid-run) read "2 of 4 epochs completed · can be continued", as if the run
    had stopped at epoch 2, while its charts showed 4. The state line names
    the file it read first; a run's own ``last.pt`` is said as before."""
    from src.utils.checkpoint_io import write_checkpoint

    run = tc.RunRef(id="demo/gatv2/m", label="gatv2/m", path=root / "demo" / "runs" / "gatv2" / "m",
                    workspace="demo", job=False, latest=True)
    best = run["path"] / "checkpoints" / "best.pt"
    write_checkpoint({"checkpoint_kind": "training_state", "epoch": 1,
                      "training_input_digests": {"split_manifest": "d" * 64},
                      "progress": {"completed_epochs": 2, "end": None,
                                   "stage": {"start_epoch": 0, "target_epochs": 4}}}, best)
    snapshot = tc._snapshot_for(run, {})
    assert snapshot["checkpoint"] == str(best) and snapshot["end"] is None
    line = tc.run_snapshot_html(run, {"status": "idle"}, operator=True, snapshot=snapshot)
    assert "best.pt: 2 of 4 epochs completed · can be continued" in line, line
    from tests.fixtures.review import review_separators

    review_separators("the run view's best.pt line", [line], exact=True)  # copy review (LR1f)
    # The run's own last save names no file: its state is the run's.
    last = best.with_name("last.pt")
    write_checkpoint({"checkpoint_kind": "training_state", "epoch": 3,
                      "training_input_digests": {"split_manifest": "d" * 64},
                      "progress": {"completed_epochs": 4, "end": "finished",
                                   "stage": {"start_epoch": 0, "target_epochs": 4}}}, last)
    own = tc.run_snapshot_html(run, {"status": "idle"}, operator=True,
                               snapshot=tc._snapshot_for(run, {}))
    assert "Finished · 4 of 4 epochs completed" in own and ".pt" not in own, own


def test_the_run_details_name_the_folder_once_the_model_and_the_log_with_no_bubble(root):
    """R-41: the Run details popover named the run's folder twice (Run, and
    inside Checkpoint's path), said Logs as a sentence ("the run directory's
    logs/"), repeated the run bar's dataset fingerprint with Copy beside a
    header that already says "same dataset as the run bar", carried an ⓘ
    (a bubble inside a popover) and had no model fingerprint. Now: the folder
    once, the checkpoint and the log by their place in it, the model's 12 hex
    digits with Copy (the snapshot's own read), the dataset "same as the run
    bar" (or its fingerprint where it is not), and no help bubble."""
    from src.utils.checkpoint_io import write_checkpoint

    run = tc.RunRef(id="demo/gatv2/d", label="gatv2/d", path=root / "demo" / "runs" / "gatv2" / "d",
                    workspace="demo", job=False, latest=True)
    digest = write_checkpoint({"checkpoint_kind": "training_state", "epoch": 0,
                               "training_input_digests": {"split_manifest": "a" * 64},
                               "progress": {"completed_epochs": 1, "end": "finished",
                                            "stage": {"start_epoch": 0, "target_epochs": 1}}},
                              run["path"] / "checkpoints" / "last.pt")
    (run["path"] / "logs").mkdir()
    (run["path"] / "logs" / "train_20261116_204731.json").write_text(json.dumps(_metrics(1)))
    snapshot = tc._snapshot_for(run, {})
    assert snapshot["sha256"] == digest
    ws = {"name": "demo", "row": {"dataset_fingerprint": "a" * 64}, "digits": 12}
    head = tc.run_head_html(run, ws, operator=True, snapshot=snapshot)
    details = head.split('id="shep-train-run-details"', 1)[1]
    rows = dict(re.findall(r'<dt class="shep-k">([^<]+)</dt><dd class="shep-v">(.*?)</dd>', details))
    assert list(rows) == ["Run folder", "Checkpoint", "Model fingerprint", "Logs", "Dataset used"]
    assert rows["Run folder"] == "<code>demo/runs/gatv2/d</code>"
    assert details.count("demo/runs/gatv2/d") == 1
    assert rows["Checkpoint"] == "<code>checkpoints/last.pt</code>"
    assert rows["Model fingerprint"] == r.fingerprint_value(digest, what="model fingerprint")
    assert digest[:12] in rows["Model fingerprint"] and "data-copy" in rows["Model fingerprint"]
    assert rows["Logs"] == "<code>logs/train_20261116_204731.json</code>"
    assert rows["Dataset used"] == "same as the run bar" and "a" * 12 not in details
    assert "data-help" not in details and "shep-help" not in head
    assert "training-used-dataset" not in tc.TOPIC_HELP
    # Another dataset: its fingerprint, once, with Copy.
    other = tc.run_head_html(run, {**ws, "row": {"dataset_fingerprint": "b" * 64}}, operator=True,
                             snapshot=snapshot)
    assert other.count(f'<code class="shep-fpv" title="{"a" * 64}">') == 1
    assert f'data-copy="{"a" * 64}"' in other
    # No log yet: said, not left blank.
    (run["path"] / "logs" / "train_20261116_204731.json").unlink()
    assert '<span class="shep-muted">none written</span>' in tc.run_head_html(
        run, ws, operator=True, snapshot=snapshot)


def test_the_runs_checkpoint_is_read_again_only_when_it_changed(root, monkeypatch):
    run = tc.RunRef(id="demo/gatv2/r", label="gatv2/r", path=root / "demo" / "runs" / "gatv2" / "r",
                    workspace="demo", latest=True)
    (run["path"] / "checkpoints").mkdir(parents=True)
    last = run["path"] / "checkpoints" / "last.pt"
    reads = []
    monkeypatch.setattr(tc.training_manager, "latest_snapshot",
                        lambda run_dir=None: reads.append(run_dir) or {"readable": True})
    cache = {}
    assert tc._snapshot_for(run, cache) is None and reads == []      # no last.pt yet
    last.write_bytes(b"x")
    tc._snapshot_for(run, cache)
    tc._snapshot_for(run, cache)
    assert len(reads) == 1
    last.write_bytes(b"xy")
    tc._snapshot_for(run, cache)
    assert len(reads) == 2


# --------------------------------------------------------------------------- what a tick sends
def _action(key, interactive, allowed=True):
    """A run-bar action's piece as the render gives it (`chips.gated`)."""
    from src.webui.components.chips import gated

    return gated(tc.ACTION_LABELS[key], allowed, interactive=interactive)


def _rendered(**pieces):
    base = {key: f"<{key}>" for key in tc.VIEW_KEYS}
    base.update(dataset=((("a", "a"),), "a", True), start=_action("start", True),
                cont=_action("cont", True), stop=_action("stop", False),
                resume=_action("resume", False), runbar=("shep-runbar",), page=("shep-page",),
                run_name=True, view=((("r", "a/gatv2/r"),), "a/gatv2/r"),
                charts={"run": None, "rev": 0}, ws={"name": "a"}, training_workspace="a")
    base.update(pieces)
    return {"pieces": base, "cache": {}, "ws_changed": False}


def test_a_tick_sends_only_what_changed_and_everything_every_few_ticks():
    first = tc.view_updates(_rendered(), {})
    cache = first[-1]
    again = tc.view_updates(_rendered(), cache)
    assert all(u == gr.update() for u in again[:-1])
    changed = tc.view_updates(_rendered(pill="<other>", start=_action("start", False)), cache)
    by_key = dict(zip(tc.VIEW_KEYS, changed[:-1]))
    assert by_key["pill"] == "<other>"
    assert by_key["start"] == gr.update(value="▸ Start", interactive=False)
    assert by_key["chip"] == gr.update()
    full = tc.view_updates(_rendered(), cache, full=True)
    by_key = dict(zip(tc.VIEW_KEYS, full[:-1]))
    assert by_key["chip"] == "<chip>" and by_key["page"] == gr.update(elem_classes=["shep-page"])


def test_a_tick_never_writes_the_sessions_selection_unless_it_changed_it():
    out = dict(zip(tc.VIEW_KEYS, tc.view_updates(_rendered(), {}, full=True)[:-1]))
    assert out["ws"] == gr.update() and out["training_workspace"] == gr.update()
    forced = _rendered()
    forced["ws_changed"] = True
    out = dict(zip(tc.VIEW_KEYS, tc.view_updates(forced, {})[:-1]))
    assert out["ws"] == {"name": "a"} and out["training_workspace"] == "a"


def test_a_tick_writes_no_piece_and_hands_every_change_over(
        root, monkeypatch, operator):
    """P2-NEW-1 and B46-races: the fast tick writes the chips and its own
    record, never a piece (the status pill included: a tick that crossed a
    render brought back the pill it read before) and never the cache. It
    hands a change over only when what it renders now is not what the
    session was last sent: nothing after a render; new epochs of the run
    shown, yes."""
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    demo, _ctx, by_id = _page()
    poll = next(fn for fn in demo.fns.values() if fn.name == "_poll")
    assert poll.outputs[0] is by_id[tc.CHANGED_ID] and "pill" in tc.HANDED_KEYS
    cache_state = poll.inputs[3]                               # the renders' record
    assert isinstance(cache_state, gr.State) and cache_state not in poll.outputs
    assert not {by_id[k] for k in ("shep-train-dataset", "shep-train-chip", "shep-train-start",
                                   "shep-train-charts", "shep-train-run-head",
                                   "shep-train-pill")} & set(poll.outputs)
    ws = tc.workspace_state("demo")
    cache = tc._render_view(ws, {}, {}, [], {}, operator)[-1]
    handoff, _chips, _marks, polled = tc._poll(shell.TRAINING, ws, {}, cache, [], {}, {}, operator)
    assert handoff == gr.update()
    again = tc._poll(shell.TRAINING, ws, {}, cache, [], {}, polled, operator)
    assert again[0] == gr.update()
    log = root / "demo" / "runs" / "gatv2" / "20261018-142000_run_d41f8b" / "logs" / "train_20261018_142000.json"
    log.write_text(json.dumps(_metrics(7)))                    # a new epoch, nobody acted
    handoff, _chips, _marks, _polled = tc._poll(shell.TRAINING, ws, {}, cache, [], {}, polled, operator)
    assert handoff["changed"] == ["charts"]


def test_the_handed_over_render_sends_what_changed_and_everything_every_few(
        root, monkeypatch, operator):
    """The render a tick hands a change over to sends only what changed, and
    everything every `FULL_SEND_TICKS` hand-offs; the render after an action
    sends everything and starts the count again."""
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    ws = tc.workspace_state("demo")
    cache = tc._render_view(ws, {}, {}, [], {}, operator)[-1]
    sent_whole = []
    for _ in range(tc.FULL_SEND_TICKS * 2):
        out = tc._render_changed(ws, {}, cache, [], {}, {}, operator)
        cache = out[-1]
        sent_whole.append(dict(zip(tc.VIEW_KEYS, out[:-1], strict=True))["chip"] != gr.update())
    assert [i + 1 for i, whole in enumerate(sent_whole) if whole] == [
        tc.FULL_SEND_TICKS, tc.FULL_SEND_TICKS * 2]
    cache = tc._render_view(ws, {}, cache, [], {}, operator)[-1]
    assert cache["handed"] == 0


def test_the_header_chips_follow_the_gpu_slot_on_the_tick_that_sees_it_change(
        root, monkeypatch, operator):
    """M5-3: the chip read "GPU jobs: none" while the run bar showed a test
    run (the chips on the slow timer, the run bar on the fast one). The fast
    tick that sees the GPU slot change reads the chips again for its request;
    a tick that sees no change sends nothing (no timer, no request of its own)."""
    from src.webui.components import chips

    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    monkeypatch.setattr(tc, "lock_state", lambda: {"configured": True, "held_by": None})
    read = []
    monkeypatch.setattr(chips, "read_chips", lambda request: read.append(1) or "<chips>")
    status = {"status": "idle"}
    monkeypatch.setattr(tc.training_manager, "get_status", lambda: dict(status))
    monkeypatch.setattr(tc.training_manager, "get_test_status",
                        lambda: {"status": "running", "inputs": {"version_label": "v"}})
    demo, ctx, _by_id = _page()
    poll_fn = next(fn for fn in demo.fns.values() if fn.fn is tc._poll)
    assert poll_fn.outputs[1] is ctx.chips
    ws = tc.workspace_state("demo")
    first = tc._poll(shell.TRAINING, ws, {}, {}, [], {}, {}, operator)
    assert first[1] == "<chips>" and len(read) == 1         # nothing seen before: read
    same = tc._poll(shell.TRAINING, ws, {}, {}, [], {}, first[-1], operator)
    assert same[1] == gr.update() and len(read) == 1         # unchanged: nothing sent
    status["gpu"] = {"job": {"job_type": "test", "status": "running",
                             "start_time": "2026-10-21T18:25:13"}}
    started = tc._poll(shell.TRAINING, ws, {}, {}, [], {}, same[-1], operator)
    assert started[1] == "<chips>" and len(read) == 2        # a test run took the slot
    later = tc._poll(shell.TRAINING, ws, {}, {}, [], {}, started[-1], operator)
    assert later[1] == gr.update() and len(read) == 2        # its elapsed time is no change


def test_a_running_jobs_dataset_is_shown_and_the_select_disabled(root, monkeypatch, operator):
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    job_run = root / "resampled" / "runs" / "gatv2" / "20261020-090000_run_bbbbbb"
    job_run.mkdir(parents=True)
    monkeypatch.setattr(tc.training_manager, "get_status",
                        lambda: {"status": "running", "job_id": "j", "current_epoch": 1,
                                 "total_epochs": 4, "run_dir": str(job_run),
                                 "gpu": {"job": {"job_type": "training"}}})
    rendered = tc.render(tc.workspace_state("demo"), {}, {}, [], operator)
    assert rendered["ws_changed"] is True and rendered["pieces"]["ws"]["name"] == "resampled"
    assert rendered["pieces"]["dataset"][1:] == ("resampled", False)
    assert "in use by the running job" in rendered["pieces"]["chip"]
    assert rendered["pieces"]["stop"] == {"value": "■ Stop", "interactive": True}
    assert rendered["pieces"]["start"] == {"value": "▸ Start", "interactive": False}


# --------------------------------------------------------------------------- the run bar's workspace, in order
RUNNING = {"status": "running", "job_id": "j", "current_epoch": 1, "total_epochs": 4,
           "gpu": {"job": {"job_type": "training", "status": "running"}}}
ENDED = {"status": "completed", "job_id": "j", "current_epoch": 4, "total_epochs": 4}


def _job_in_resampled(root, monkeypatch):
    """The job runner as the page reads it, its training job's run in
    ``resampled``: ``job.status`` is what it says (idle at first), and while
    ``job.hold`` is set the next read is held right after it was taken (the
    read a tick's or a render's view is computed from) until ``job.release``.
    Nothing is served."""
    from src.webui.components import datasets_page, served_status

    monkeypatch.setattr(served_status, "read_status", lambda: (None, "not read"))
    monkeypatch.setattr(datasets_page, "read_status", lambda: (None, "not read"))
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    monkeypatch.setattr(tc, "lock_state", lambda: {"configured": True, "held_by": None})
    job_run = root / "resampled" / "runs" / "gatv2" / "20261020-090000_run_bbbbbb"
    job_run.mkdir(parents=True)
    monkeypatch.setattr(tc.training_manager, "run_dir", job_run)
    job = SimpleNamespace(status={"status": "idle"}, hold=threading.Event(),
                          entered=threading.Event(), release=threading.Event())

    def get_status():
        now = json.loads(json.dumps(job.status))
        if (now.get("status") or "idle") != "idle":
            now.setdefault("run_dir", str(job_run))  # the job's own run, as the service says
        if job.hold.is_set():
            job.hold.clear()
            job.entered.set()
            assert job.release.wait(30), "never released"
        return now

    monkeypatch.setattr(tc.training_manager, "get_status", get_status)
    return job


def _datasets_and_training():
    """Datasets and Training in one Blocks, as the app builds them: both write
    the session's run-bar workspace (``ctx.training_workspace``).

    `named` holds the two pages' own listeners by name. Another view's listener
    of the same name is not one of them (the Sources view's ``_poll`` on the
    Datasets page, since 2026-11-29), and a name the two pages register more
    than once is left out, so a lookup of it fails instead of guessing."""
    from src.webui.components import datasets_page

    with gr.Blocks() as demo:
        ctx = shell.standalone_context(demo)
        datasets_page.create_datasets_page(ctx)
        tc.create_training_tab(ctx)
    own = (tc.__name__, datasets_page.__name__)
    found = {}
    for fn in demo.fns.values():
        if getattr(fn.fn, "__module__", None) in own:
            found.setdefault(fn.name, []).append(fn)
    named = {name: fns[0] for name, fns in found.items() if len(fns) == 1}
    by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    return demo, ctx, named, by_id


def _shown(answers, shown=None):
    """What the browser shows after it applied `answers` in order, each
    ``(listener, its output values)``: ``{elem_id: {"value": …, "interactive":
    …}}``. An update leaves the keys it does not carry as they were, and a
    component that is not one of a listener's outputs is not touched."""
    shown = {} if shown is None else shown
    for fn, data in answers:
        for block, value in zip(fn.outputs, data, strict=True):
            elem_id = getattr(block, "elem_id", None)
            if elem_id is None or isinstance(block, gr.State):
                continue
            now = shown.setdefault(elem_id, {})
            if isinstance(value, dict) and value.get("__type__") == "update":
                now.update({k: v for k, v in value.items() if k != "__type__"})
            else:
                now["value"] = value
    return shown


def _answered(browser, fn, event):
    """A queued event's answer, as `_shown` takes it."""
    return fn, browser.done[event]["output"]["data"]


def _after(demo, fn, name):
    """The step chained after `fn` (``.then``) whose function is `name`."""
    current = fn
    while current is not None:
        current = next((d for d in demo.fns.values() if d.trigger_after == current._id), None)
        if current is not None and current.name == name:
            return current
    raise AssertionError(f"no {name} after {fn.name}")


def _as_asked(fn):
    """What the browser sends for `fn`'s inputs, one value per input, when the page asks
    it with no control changed: a State's is the session's (sent as null), any other
    input's its value as built. Datasets' opening and a row's pick read eight inputs since
    2026-11-29 (the view among them); asked with the two values of their earlier inputs,
    Gradio refused them before they ran ("_refresh didn't receive enough input values
    (needed: 8, got: 2)"), and the two tests that drive Datasets failed there
    (2026-12-01)."""
    return [None if isinstance(block, gr.State) else block.value for block in fn.inputs]


def test_every_write_of_the_run_bars_workspace_is_in_one_queued_group_of_one():
    """F7 and P2-NEW-1: the session's run-bar workspace (Training's ``ws`` and
    ``ctx.training_workspace``), every piece drawn from it (the select's
    value, the chip, Start, Continue…, Stop and their reason, the run shown,
    its header, snapshot sentence and chart token, the drawer's line) and the
    session's record of what it was sent (the cache) are written only by
    queued listeners of `shell.TRAINING_SELECTION_CONCURRENCY`, one at a
    time: Datasets' "Use for training ›", the page open, the select, the
    change of ``training_workspace``, every render after an action and the
    render a tick hands a change over to. The fast poll writes none of them:
    the pill, the chips, its own record and the hand-off, a hidden component
    (not a State, whose change a ``queue=False`` answer never dispatches)
    whose change runs the queued render. The operator's choices join every
    time they are asked; the page open's render is chained after it, not a
    second listener on the opening (the two ran in either order)."""
    demo, ctx, named, by_id = _datasets_and_training()
    poll = named["_poll"]
    selection = (poll.inputs[1], ctx.training_workspace)
    writers = [fn for fn in demo.fns.values() if set(selection) & set(fn.outputs)]
    assert {fn.name for fn in writers} == {"_use", "_open", "_on_dataset",
                                           "_on_training_workspace", "_render_view",
                                           "_render_changed"}
    drawn = {by_id[elem_id] for elem_id in (
        "shep-train-dataset", "shep-train-chip", "shep-train-why",
        "shep-train-start", "shep-train-continue", "shep-train-stop", "shep-train-resume",
        "shep-train-runbar",
        "shep-train-page", "shep-train-run-head", "shep-train-view-run", "shep-train-charts",
        "shep-train-drawer-why")}
    cache = poll.inputs[3]
    projection = [fn for fn in demo.fns.values() if (drawn | {cache}) & set(fn.outputs)]
    assert {fn.name for fn in projection} == {"_open", "_on_dataset", "_on_training_workspace",
                                              "_render_view", "_render_changed"}
    for fn in writers + projection:
        assert fn.queue is not False, fn.name
        assert (fn.concurrency_id, fn.concurrency_limit) == (
            shell.TRAINING_SELECTION_CONCURRENCY, 1), fn.name
    for name in ("_on_dataset", "_on_training_workspace"):
        assert named[name].trigger_mode == "multiple", name
    changed = by_id[tc.CHANGED_ID]
    polled = poll.inputs[-1]
    assert poll.queue is False
    # The training job's marks (`notify.away_notices`, LR3a): a hidden box, not a State.
    marks = by_id["shep-train-job-marks"]
    assert poll.outputs == [changed, ctx.chips, marks, polled]
    assert not isinstance(marks, gr.State)
    assert not isinstance(changed, gr.State)
    assert [fn.name for fn in demo.fns.values() if polled in fn.outputs] == ["_poll"]
    handed = [fn for fn in demo.fns.values() if (changed._id, "change") in fn.targets]
    assert [fn.name for fn in handed] == ["_render_changed"]
    opening = [fn for fn in demo.fns.values()
               if (ctx.page_tokens[shell.TRAINING]._id, "change") in fn.targets]
    assert [fn.name for fn in opening] == ["_open"]
    assert _after(demo, opening[0], "_render_view").trigger_after == opening[0]._id


def test_the_poll_hands_a_running_jobs_workspace_over_and_writes_no_selection(
        root, monkeypatch, operator):
    """F7: a tick that finds a training job running in another workspace
    than the session's writes no selection (it writes no piece at all)
    and gives the hand-off token a new value each time, naming the change;
    the queued render follows the job. With the job no longer running and
    the page as the session was sent it, a tick hands nothing over and a
    render writes no selection."""
    job = _job_in_resampled(root, monkeypatch)
    ws = tc.workspace_state("demo")
    cache = tc._render_view(ws, {}, {}, [], {}, operator)[-1]
    job.status = dict(RUNNING)
    out = tc._poll(shell.TRAINING, ws, {}, cache, [], {}, {}, operator)
    assert len(out) == 4   # the hand-off, the chips, the job's marks, the poll's own record
    handoff = out[0]
    assert "ws" in handoff["changed"] and "dataset" in handoff["changed"]
    again = tc._poll(shell.TRAINING, ws, {}, cache, [], {}, out[-1], operator)
    assert again[0]["at"] != handoff["at"], "each hand-off is a new value"
    view = dict(zip(tc.VIEW_KEYS, tc._render_changed(ws, {}, cache, [], {}, out[-1], operator)[:-1],
                    strict=True))
    assert view["ws"]["name"] == "resampled" == view["training_workspace"]
    job.status = dict(ENDED)
    rendered = tc._render_view(ws, {}, {}, [], {}, operator)
    view = dict(zip(tc.VIEW_KEYS, rendered[:-1], strict=True))
    assert view["ws"] == gr.update() and view["training_workspace"] == gr.update()
    assert tc._poll(shell.TRAINING, ws, {}, rendered[-1], [], {}, {}, operator)[0] == gr.update()


def test_a_late_tick_never_writes_back_the_workspace_it_started_from(root, monkeypatch):
    """F7, through the pages served by Gradio, one session: the fast tick's
    read of the job runner is held (the job running in ``resampled``, the
    session on ``demo``); meanwhile the job ends and Datasets' "Use for
    training ›" chooses ``other``. Released, the tick hands its view over
    and the queued render it runs, reading the job ended, leaves the choice.
    When the tick wrote the session's workspace itself, it wrote back the
    job's over the choice. Positive control: a job running in another
    workspace still moves the session's workspace on the next tick, through
    the hand-off and not the tick's own answer."""
    shutil.copytree(root / "demo", root / "other")
    job = _job_in_resampled(root, monkeypatch)
    demo, ctx, named, by_id = _datasets_and_training()
    poll, opened, choose, use, select = (named[n] for n in (
        "_poll", "_open", "_on_dataset", "_use", "_select"))
    ws = poll.inputs[1]
    changed = by_id[tc.CHANGED_ID]
    hand_over = next(fn for fn in demo.fns.values() if (changed._id, "change") in fn.targets)
    from_datasets = named["_on_training_workspace"]
    datasets_open = next(fn for fn in demo.fns.values()
                         if (ctx.page_tokens[shell.DATASETS]._id, "change") in fn.targets)

    with served(demo) as base:
        browser = ServedSession(base, demo)
        assert browser.wait(browser.join(opened, [None, None]))
        assert browser.wait(browser.join(_after(demo, opened, "_render_view"), [None] * 5))
        assert browser.wait(browser.join(choose, ["demo", None]))
        assert browser.state(ws)["name"] == "demo"
        browser.set_state(ctx.location, shell.TRAINING)

        def tick(answers):
            answers.append(browser.predict(poll, [None] * len(poll.inputs)))

        job.status = dict(RUNNING)
        job.hold.set()
        answers = []
        ticking = threading.Thread(target=tick, args=(answers,), daemon=True)
        ticking.start()
        assert job.entered.wait(30), "the tick's read did not start"
        job.status = dict(ENDED)
        # Datasets: the page read, the row chosen, "Use for training ›", and
        # the change of the session's workspace that its answer makes.
        browser.set_state(ctx.location, shell.DATASETS)
        assert browser.wait(browser.join(datasets_open, _as_asked(datasets_open)))
        assert browser.wait(browser.join(select, _as_asked(select), {"key": "other"}))
        assert browser.wait(browser.join(use, [None, None]))
        assert browser.state(ctx.training_workspace) == "other"
        assert browser.wait(browser.join(from_datasets, [None, None, None]))
        assert browser.wait(browser.join(_after(demo, from_datasets, "_render_view"), [None] * 5))
        assert browser.state(ws)["name"] == "other"
        job.release.set()
        ticking.join(30)
        (answer,) = answers
        token = answer[poll.outputs.index(changed)]
        if isinstance(token, dict) and token.get("__type__") != "update":
            assert browser.wait(browser.join(hand_over, [None] * len(hand_over.inputs)))
        assert browser.state(ws)["name"] == "other", \
            "the tick wrote back the job's workspace over the one chosen"
        assert browser.state(ctx.training_workspace) == "other"

        # Positive control: a job running in another workspace moves it.
        browser.set_state(ctx.location, shell.TRAINING)
        job.status = dict(RUNNING)
        answer = browser.predict(poll, [None] * len(poll.inputs))
        token = answer[poll.outputs.index(changed)]
        assert "ws" in token["changed"]
        assert browser.state(ws)["name"] == "other", "the tick wrote the selection itself"
        assert browser.wait(browser.join(hand_over, [None] * len(hand_over.inputs)))
        assert browser.state(ws)["name"] == "resampled"
        assert browser.state(ctx.training_workspace) == "resampled"
        browser.close()


#: The Training page's session state and every piece drawn from it, by
#: elem_id where it has one (B46-races): the run bar and the run view (the
#: pill and a failed job's banner included) and the Continue drawer's list,
#: choice and check.
DRAWN_FROM_THE_SELECTION = (
    "shep-train-dataset", "shep-train-chip", "shep-train-pill",
    "shep-train-why", "shep-train-start", "shep-train-continue", "shep-train-stop",
    "shep-train-resume",
    "shep-train-runbar", "shep-train-page", "shep-train-banner", "shep-train-run-head",
    "shep-train-view-run", "shep-train-charts", "shep-train-drawer-why",
    "shep-train-parents-note", "continue_run", "checkpoint_dropdown", "manual_checkpoint",
    "shep-train-parent-details", "shep-train-compare", "continue_preview", "extend_epochs",
    "extend_lr", "shep-train-drawer-notice", "shep-train-branch", "continue_operation")


def test_every_writer_of_the_selection_or_a_piece_drawn_from_it_is_in_the_group():
    """B46-races, the contract: the session's selection (``ws``, ``mode``,
    the run viewed's choice, the banners dismissed, what it was sent) and
    every piece drawn from it, the status pill, a failed job's banner and the
    Continue drawer's list, choice and check included, have one kind of
    writer: a queued listener of `shell.TRAINING_SELECTION_CONCURRENCY`, one
    at a time, first asked first run. So no answer drawn from an older
    selection or an older read of the job is applied after a newer one. The
    fast poll writes none of them (only the chips, its own record and the
    hand-off). On the old wiring the poll wrote the pill, Dismiss the banner,
    and the drawer's listing, its Refresh and its check ran each in its own
    group."""
    demo, ctx, named, by_id = _datasets_and_training()
    poll = named["_poll"]
    ws, mode, cache, dismissed, viewing = poll.inputs[1:6]
    session = {ws, ctx.training_workspace, mode, cache, dismissed, viewing}
    drawn = {by_id[elem_id] for elem_id in DRAWN_FROM_THE_SELECTION}
    writers = [fn for fn in demo.fns.values() if (session | drawn) & set(fn.outputs)]
    outside = sorted({fn.name for fn in writers
                      if (fn.concurrency_id, fn.concurrency_limit)
                      != (shell.TRAINING_SELECTION_CONCURRENCY, 1) or fn.queue is False})
    assert outside == [], outside
    assert not (session | drawn) & set(poll.outputs)


def _waiting_in_group(demo, event_id) -> bool:
    """Whether the queued event `event_id` waits in the run bar's group."""
    group = demo._queue.event_queue_per_concurrency_id.get(shell.TRAINING_SELECTION_CONCURRENCY)
    return group is not None and any(event._id == event_id for event in list(group.queue))


def test_a_tick_that_crosses_a_render_never_brings_back_an_older_pill(root, monkeypatch):
    """B46-races, through the page served by Gradio, one session: the fast
    tick's read of the job runner is held (the job running); meanwhile the
    job ends and a render draws the page (its pill "Completed"); released,
    the tick answers. The browser applies the answers as they come: on the
    old wiring the tick's own pill ("Running", read before the render's) was
    applied last and stayed until the next tick. Now the tick writes no
    pill; a change it finds is handed over, and the render it runs draws the
    job as it is then."""
    job = _job_in_resampled(root, monkeypatch)
    demo, ctx, named, by_id = _datasets_and_training()
    poll, opened = named["_poll"], named["_open"]
    render = _after(demo, opened, "_render_view")
    changed = by_id[tc.CHANGED_ID]
    hand_over = next(fn for fn in demo.fns.values() if (changed._id, "change") in fn.targets)
    with served(demo) as base:
        browser = ServedSession(base, demo)
        assert browser.wait(browser.join(opened, [None, None]))
        browser.set_state(ctx.location, shell.TRAINING)
        job.status = dict(RUNNING)
        first = browser.join(render, [None] * len(render.inputs))
        assert browser.wait(first)
        job.hold.set()
        answers = []
        ticking = threading.Thread(
            target=lambda: answers.append(browser.predict(poll, [None] * len(poll.inputs))),
            daemon=True)
        ticking.start()
        assert job.entered.wait(30), "the tick's read did not start"
        job.status = dict(ENDED)
        later = browser.join(render, [None] * len(render.inputs))
        assert browser.wait(later)
        job.release.set()
        ticking.join(30)
        (tick,) = answers
        shown = _shown([_answered(browser, render, first), _answered(browser, render, later),
                        (poll, tick)])
        assert 'data-state="completed"' in shown["shep-train-pill"]["value"], \
            "the tick brought back the pill it read before the render's"
        # Its hand-off, if any, runs a render that reads the job at its turn.
        token = tick[poll.outputs.index(changed)]
        if isinstance(token, dict) and token.get("__type__") != "update":
            handed = browser.join(hand_over, [None] * len(hand_over.inputs))
            assert browser.wait(handed)
            shown = _shown([_answered(browser, hand_over, handed)], shown)
        assert 'data-state="completed"' in shown["shep-train-pill"]["value"]
        browser.close()


def test_a_workspace_chosen_while_the_drawer_lists_never_shows_the_previous_list(
        root, monkeypatch):
    """B46-races, through the pages served by Gradio, one session: Continue…
    is opened on ``demo`` and its listing is held; meanwhile ``resampled``
    is chosen in the run bar, and the change of the session's workspace and
    the drawer's relisting follow (asked as the browser asks them). On the old
    wiring the listing ran in a group of its own: the relisting ran first
    (the drawer not yet open, it listed nothing) and the held listing, let go,
    was applied last, so the drawer listed ``demo``'s runs under a run bar on
    ``resampled``. In the run bar's group every one of them runs in the order
    asked: the drawer lists ``resampled``."""
    job = _job_in_resampled(root, monkeypatch)
    operator_mode(monkeypatch)
    held, entered = threading.Event(), threading.Event()

    def listing(ws):
        name = (ws or {}).get("name")
        if name == "demo":
            entered.set()
            assert held.wait(30), "never let go"
        return {}, f"listed {name}"

    monkeypatch.setattr(tc, "_list_parents", listing)
    demo, ctx, named, by_id = _datasets_and_training()
    opened, choose, follow = named["_open"], named["_on_dataset"], named["_on_training_workspace"]
    cont = named["_on_continue_open"]
    relist = _after(demo, follow, "_relist_parents")
    del job
    with served(demo) as base:
        browser = ServedSession(base, demo)
        assert browser.wait(browser.join(opened, [None, None]))
        assert browser.wait(browser.join(choose, ["demo", None]))
        opening = browser.join(cont, [None] * len(cont.inputs))
        assert entered.wait(30), "the listing did not start"
        asked = [(choose, browser.join(choose, ["resampled", None])),
                 (follow, browser.join(follow, [None] * len(follow.inputs))),
                 (relist, browser.join(relist, [None] * len(relist.inputs)))]
        last = asked[-1][1]
        # The listing is let go once the relisting has run (each in a group of
        # its own) or waits behind it in the run bar's group.
        for _ in range(3000):
            if last in browser.done or _waiting_in_group(demo, last):
                break
            threading.Event().wait(0.01)
        held.set()
        assert browser.wait(opening, *(event for _fn, event in asked))
        fns = {opening: cont, **{event: fn for fn, event in asked}}
        shown = _shown([_answered(browser, fns[event], event) for event in browser.order
                        if event in fns])
        assert browser.state(named["_poll"].inputs[1])["name"] == "resampled"
        assert "listed resampled" in shown["shep-train-parents-note"]["value"], \
            "the drawer listed the previous workspace's runs"
        browser.close()


def test_a_workspace_chosen_while_a_render_waits_is_applied_after_it(root, monkeypatch):
    """F7, through the pages served by Gradio, one session: the render the
    poll handed a running job's workspace to is held in its read of the job
    runner (the job running in ``resampled``); meanwhile the job ends and
    Datasets' "Use for training ›" chooses ``other``. In the group the choice
    waits for the render and is applied after it, so the session ends on
    ``other``. With each listener its own group, the choice was applied
    first and the held render, ending last, wrote back the job's workspace."""
    shutil.copytree(root / "demo", root / "other")
    job = _job_in_resampled(root, monkeypatch)
    demo, ctx, named, by_id = _datasets_and_training()
    opened, choose, use, select = (named[n] for n in ("_open", "_on_dataset", "_use",
                                                       "_select"))
    ws = named["_poll"].inputs[1]
    changed = by_id[tc.CHANGED_ID]
    hand_over = next(fn for fn in demo.fns.values() if (changed._id, "change") in fn.targets)
    from_datasets = named["_on_training_workspace"]
    datasets_open = next(fn for fn in demo.fns.values()
                         if (ctx.page_tokens[shell.DATASETS]._id, "change") in fn.targets)

    with served(demo) as base:
        browser = ServedSession(base, demo)
        assert browser.wait(browser.join(opened, [None, None]))
        assert browser.wait(browser.join(choose, ["demo", None]))
        assert browser.wait(browser.join(datasets_open, _as_asked(datasets_open)))
        assert browser.wait(browser.join(select, _as_asked(select), {"key": "other"}))
        assert browser.state(ws)["name"] == "demo"

        job.status = dict(RUNNING)
        job.hold.set()
        render = browser.join(hand_over, [None] * len(hand_over.inputs))
        assert job.entered.wait(30), "the render's read did not start"
        job.status = dict(ENDED)
        chosen = browser.join(use, [None, None])
        browser.wait(chosen, timeout=1.5)
        job.release.set()
        assert browser.wait(render, chosen)
        # The change of the session's workspace that the choice's answer makes.
        assert browser.wait(browser.join(from_datasets, [None, None, None]))
        assert browser.wait(browser.join(_after(demo, from_datasets, "_render_view"), [None] * 5))
        browser.close()
        assert browser.state(ctx.training_workspace) == "other"
        assert browser.state(ws)["name"] == "other", \
            "a render that read the job running wrote back its workspace over the choice"


class _TrainingSession:
    """One session on the pages served by Gradio, Training shown, as a browser
    drives it: a choice in the select and the render after it, a fast tick,
    and the queued render a tick's hand-off runs (the hidden component's
    change, which the browser dispatches on the tick's answer). Every answer
    is kept in the order the browser applied it (`shown`)."""

    def __init__(self, browser, demo, ctx, named, by_id):
        self.browser, self.ctx, self.by_id = browser, ctx, by_id
        self.poll, self.choose = named["_poll"], named["_on_dataset"]
        self.opened = named["_open"]
        self.after_choice = _after(demo, self.choose, "_render_view")
        self.after_open = _after(demo, self.opened, "_render_view")
        self.token = by_id[tc.CHANGED_ID]
        self.hand_over = next(fn for fn in demo.fns.values()
                              if (self.token._id, "change") in fn.targets)
        self.ws = self.poll.inputs[1]
        self.answers = []

    def _run(self, fn, data):
        event = self.browser.join(fn, data)
        assert self.browser.wait(event)
        self.answers.append(_answered(self.browser, fn, event))

    def open(self):
        self._run(self.opened, [None, None])
        self._run(self.after_open, [None] * len(self.after_open.inputs))
        self.browser.set_state(self.ctx.location, shell.TRAINING)

    def pick(self, name):
        self._run(self.choose, [name, None])
        self._run(self.after_choice, [None] * len(self.after_choice.inputs))

    def tick(self):
        """A fast tick; its hand-off, if it gave one, run. Returns what it
        named as changed (``[]`` for no hand-off)."""
        answer = self.browser.predict(self.poll, [None] * len(self.poll.inputs))
        self.answers.append((self.poll, answer))
        token = answer[self.poll.outputs.index(self.token)]
        if isinstance(token, dict) and token.get("__type__") == "update":
            return []
        self._run(self.hand_over, [None] * len(self.hand_over.inputs))
        return token["changed"]

    def shown(self, elem_id, key="value"):
        return _shown(self.answers).get(elem_id, {}).get(key)


@pytest.fixture
def training_page(root, monkeypatch, operator):
    """The job runner as `_job_in_resampled` gives it (idle at first), and one
    operator's session on Datasets and Training served by Gradio, the page
    opened."""
    job = _job_in_resampled(root, monkeypatch)
    demo, ctx, named, by_id = _datasets_and_training()
    with served(demo) as base:
        browser = ServedSession(base, demo)
        page = _TrainingSession(browser, demo, ctx, named, by_id)
        page.open()
        try:
            yield job, page
        finally:
            browser.close()


def test_a_choice_while_idle_is_drawn_whole_and_a_tick_hands_nothing_over(training_page):
    """The normal path, served: with no job, each choice is drawn by its
    render (the select, the chip, the run shown and Start), and a tick after
    it finds the page as it was sent: it writes the pill and hands nothing
    over."""
    _job, page = training_page
    page.pick("demo")
    page.pick("resampled")
    assert page.tick() == []
    resampled = page.browser.state(page.ws)
    assert resampled["name"] == "resampled"
    assert page.shown("shep-train-dataset") == "resampled"
    assert page.shown("shep-train-dataset", "interactive") is True
    assert resampled["row"]["dataset_fingerprint"][:12] in page.shown("shep-train-chip")
    assert page.shown("shep-train-charts")["run"] == "resampled/gatv2/20261020-090000_run_bbbbbb"
    assert page.shown("shep-train-start", "interactive") is True
    assert "Idle" in page.shown("shep-train-pill")


def test_a_choice_while_a_job_runs_elsewhere_follows_the_job_only_while_it_runs(training_page):
    """Served: while a training job runs in ``resampled``, the render after a
    choice of ``demo`` shows the job's dataset, the select disabled, "in use
    by the running job" (as before); a tick then hands nothing over. The end
    is handed over once: the select and Start come back, on the job's
    dataset; a choice after it stays."""
    job, page = training_page
    page.pick("demo")
    job.status = dict(RUNNING)
    page.pick("demo")
    assert page.browser.state(page.ws)["name"] == "resampled"
    assert page.shown("shep-train-dataset") == "resampled"
    assert page.shown("shep-train-dataset", "interactive") is False
    assert "in use by the running job" in page.shown("shep-train-chip")
    assert page.shown("shep-train-start", "interactive") is False
    assert page.shown("shep-train-stop", "interactive") is True
    assert page.tick() == []
    job.status = dict(ENDED)
    changed = page.tick()
    assert {"start", "stop", "dataset", "chip", "pill"} <= set(changed)
    assert page.shown("shep-train-dataset") == "resampled"
    assert page.shown("shep-train-dataset", "interactive") is True
    assert "in use by the running job" not in page.shown("shep-train-chip")
    assert page.shown("shep-train-start", "interactive") is True
    assert page.shown("shep-train-stop", "interactive") is False
    assert "Completed" in page.shown("shep-train-pill")
    assert page.tick() == []
    page.pick("demo")
    assert page.tick() == []
    assert page.browser.state(page.ws)["name"] == "demo" == page.shown("shep-train-dataset")


def test_new_epochs_reach_the_charts_and_the_run_head_while_nobody_acts(
        training_page, root, monkeypatch):
    """Served: while the job runs, nobody acting, each new epoch (its log's
    rows, the epoch the runner reports) is handed over and drawn: the chart
    token's rows, the progress beside the status pill; the run's first saved
    state puts the used dataset fingerprint in the run head. A tick that
    finds nothing new hands nothing over."""
    job, page = training_page
    job_run = root / "resampled" / "runs" / "gatv2" / "20261020-090000_run_bbbbbb"
    (job_run / "logs").mkdir()
    log = job_run / "logs" / "train_20261020_090000.json"
    log.write_text(json.dumps(_metrics(1)))
    fingerprint = tc.workspace_state("resampled")["row"]["dataset_fingerprint"]
    monkeypatch.setattr(tc.training_manager, "latest_snapshot", lambda run_dir=None: {
        "readable": True, "dataset_fingerprint": fingerprint, "completed_epochs": 1,
        "checkpoint": str(job_run / "checkpoints" / "last.pt")})
    job.status = dict(RUNNING)
    page.pick("resampled")
    assert page.tick() == []
    rows = page.shown("shep-train-charts")["rev"]
    assert "recorded at the first checkpoint" in page.shown("shep-train-run-head")
    log.write_text(json.dumps(_metrics(2)))
    # Two epochs logged, the third in progress: the bar counts the two completed (BACKLOG 117).
    job.status = {**RUNNING, "current_epoch": 3}
    changed = page.tick()
    assert {"charts", "pill"} <= set(changed)
    assert page.shown("shep-train-charts")["rev"] > rows
    assert 'aria-valuenow="50"' in page.shown("shep-train-pill")
    (job_run / "checkpoints").mkdir()
    (job_run / "checkpoints" / "last.pt").write_bytes(b"saved state")
    assert "head" in page.tick()
    head = page.shown("shep-train-run-head")
    assert "same as the run bar</dd>" in head and "same dataset as the run bar" in head
    assert page.tick() == []


def _clock(monkeypatch):
    """The page's clock, moved on by hand (``ahead``, seconds): the reads a
    render and a tick keep by time (`tc.POLL_READS`) measure their age by
    ``datetime.now()``."""
    from datetime import datetime, timedelta

    class Clock(datetime):
        ahead = 0.0

        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) + timedelta(seconds=cls.ahead)

    monkeypatch.setattr(tc, "datetime", Clock)
    return Clock


HELD_LOCK = {"configured": True,
             "held_by": "a training job (train_model.py, pid 4242 on host, since 2026-10-23T06:00:00)"}


def test_a_tick_never_draws_an_older_lock_read_than_the_render_after_a_choice(
        training_page, monkeypatch):
    """Served (P2-NEW-1's verification, F1): a tick keeps its own read of the
    GPU lock for `LOCK_READ_SECONDS`, the renders theirs. A CLI takes the GPU
    after the tick read the lock free; a dataset chosen then is drawn by a
    render whose own read is too old, so it reads the lock held: Start
    disabled, the GPU job in the reason line. The next tick's own read is
    still young, and older: the tick draws the render's, finds the page as it
    was sent and hands nothing over. When it drew its own, it handed a free
    lock over and its render enabled Start again without the GPU line while
    the lock was held. The tick's own read, when it is the newer, is still
    handed over (the CLI ends while nobody acts)."""
    _job, page = training_page
    lock = {"now": {"configured": True, "held_by": None}}
    monkeypatch.setattr(tc, "lock_state", lambda: lock["now"])
    clock = _clock(monkeypatch)
    page.pick("demo")                                    # the render reads the lock: free
    assert page.shown("shep-train-start", "interactive") is True
    clock.ahead += tc.LOCK_READ_SECONDS + 0.5
    assert page.tick() == []                             # the tick reads it again: free
    clock.ahead += 1
    lock["now"] = HELD_LOCK                              # a CLI takes the GPU
    page.pick("resampled")                               # its render reads it again: held
    assert page.shown("shep-train-start", "interactive") is False
    assert "GPU in use" in page.shown("shep-train-why")
    handed = page.tick()
    assert page.shown("shep-train-start", "interactive") is False, \
        "the tick's hand-off drew Start enabled from an older read of the lock"
    assert "GPU in use" in page.shown("shep-train-why")
    assert handed == []
    # Positive control: the CLI ends while nobody acts; the tick's own read,
    # newer than the render's once it is read again, is handed over.
    lock["now"] = {"configured": True, "held_by": None}
    clock.ahead += tc.LOCK_READ_SECONDS + 0.5
    assert "start" in page.tick()
    assert page.shown("shep-train-start", "interactive") is True
    assert "GPU in use" not in page.shown("shep-train-why")
    assert page.tick() == []


def test_a_tick_never_draws_an_older_run_list_than_the_render_after_a_choice(
        training_page, root, monkeypatch):
    """Served (F1, the run list): a tick keeps its own listing of the
    workspace's runs for `LATEST_READ_SECONDS`, the renders theirs. A run
    written elsewhere (the CLI) after the tick listed them is drawn by the
    render after a choice, whose own listing is too old; the next tick draws
    the render's listing and hands nothing over. When it drew its own, its
    hand-off drew the previous run back. The tick's own listing, when it is
    the newer, is still handed over (a run written while nobody acts)."""
    _job, page = training_page
    clock = _clock(monkeypatch)
    page.pick("demo")                                    # the selection's latest run
    assert page.shown("shep-train-charts")["run"] == "demo/gatv2/20261018-142000_run_d41f8b"
    clock.ahead += tc.LATEST_READ_SECONDS + 0.5
    assert page.tick() == []                             # the tick lists the runs again
    clock.ahead += 1
    new = root / "demo" / "runs" / "gatv2" / "20261023-120000_run_cccccc"
    (new / "checkpoints").mkdir(parents=True)
    (new / "checkpoints" / "model-1-0.0100.pt").write_bytes(b"x")
    (new / "logs").mkdir()
    (new / "logs" / "train_20261023_120000.json").write_text(json.dumps(_metrics(1)))
    page.pick("demo")                                    # its render lists them again
    assert page.shown("shep-train-charts")["run"] == "demo/gatv2/20261023-120000_run_cccccc"
    handed = page.tick()
    assert page.shown("shep-train-charts")["run"] == "demo/gatv2/20261023-120000_run_cccccc", \
        "the tick's hand-off drew the previous run from an older listing"
    assert handed == []
    # Positive control: another run written while nobody acts; the tick's own
    # listing, newer than the render's once it lists again, is handed over.
    newest = root / "demo" / "runs" / "gatv2" / "20261023-130000_run_eeeeee"
    (newest / "checkpoints").mkdir(parents=True)
    (newest / "checkpoints" / "model-1-0.0100.pt").write_bytes(b"x")
    clock.ahead += tc.LATEST_READ_SECONDS + 0.5
    assert "charts" in page.tick()
    assert page.shown("shep-train-charts")["run"] == "demo/gatv2/20261023-130000_run_eeeeee"
    assert page.tick() == []


def test_a_read_only_request_sees_every_action_disabled_and_no_checkpoint(root, monkeypatch):
    # The run shown has a saved state, which an operator's render reads.
    run = root / "demo" / "runs" / "gatv2" / "20261018-142000_run_d41f8b"
    (run / "checkpoints" / "last.pt").write_bytes(b"saved state")
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    reads = []
    monkeypatch.setattr(tc.training_manager, "latest_snapshot",
                        lambda *a, **k: reads.append(a) or {"readable": True})
    operator_mode(monkeypatch)
    tc.render(tc.workspace_state("demo"), {}, {}, [], gradio_request())
    assert len(reads) == 1
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)
    monkeypatch.setattr(tc.training_manager, "latest_snapshot",
                        lambda *a, **k: pytest.fail("a read-only request read the checkpoint"))
    pieces = tc.render(tc.workspace_state("demo"), {}, {}, [], READ_ONLY)["pieces"]
    assert not pieces["run_name"]
    # Refused: every gated action disabled, with the lock, beside D8's reason
    # (the one gated-button rule, the WebUI skill §3).
    for key, label in tc.ACTION_LABELS.items():
        assert pieces[key] == {"value": f"🔒 {label}", "interactive": False}, key
    assert "Operator controls only</button>" in pieces["why"]
    assert "dataset not shown · operator control" in pieces["head"]
    # The run's folder is a listing's fact (R-41: named once, in Details); its
    # checkpoint and model fingerprint are an operator's.
    assert "checkpoints/" not in pieces["head"] and "Model fingerprint" not in pieces["head"]
    assert "last.pt" not in pieces["head"]


# --------------------------------------------------------------------------- the banner
def test_the_banner_is_dismissed_for_this_session_until_its_content_changes(root, monkeypatch,
                                                                            operator):
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    monkeypatch.setattr(tc.training_manager, "get_status",
                        lambda: {"status": "failed", "error_message": "Process exited with code 1",
                                 "gpu": {"job": None}})
    rendered = tc.render(tc.workspace_state("demo"), {}, {}, [], operator)
    assert "Process exited with code 1" in rendered["pieces"]["banner"]
    key = rendered["cache"]["banner_key"]

    class Evt:
        _data = {"act": "dismiss"}

    dismissed = tc._on_banner_click([], rendered["cache"], Evt())
    assert dismissed == [key]
    # The render after the click, the banner's one writer, hides it.
    again = tc.render(tc.workspace_state("demo"), {}, {}, dismissed, operator)
    assert again["pieces"]["banner"] == ""
    other_session = tc.render(tc.workspace_state("demo"), {}, {}, [], operator)
    assert other_session["pieces"]["banner"]               # another session still sees it


def test_the_banner_names_no_absolute_path_to_a_read_only_request(root, monkeypatch):
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    message = ("Process exited with code 1\n\n--- Last output ---\n"
               "FileNotFoundError: /srv/secret/place/kg.json")
    monkeypatch.setattr(tc.training_manager, "get_status",
                        lambda: {"status": "failed", "error_message": message,
                                 "gpu": {"job": None}})
    banner = tc.render(tc.workspace_state("demo"), {}, {}, [], READ_ONLY)["pieces"]["banner"]
    assert "/srv/secret" not in banner and "a path outside the workspaces root" in banner


#: A run refused at its top, as train_model.py prints it (logging, then the traceback).
_REFUSED_TAIL = (
    "Process exited with code 1\n\n--- Last output ---\n"
    "2026-10-21 22:01:22,684 - __main__ - INFO - Configuration: {'run_dir': '/srv/secret/r'}\n"
    "2026-10-21 22:01:22,690 - __main__ - ERROR - Training failed: --device auto requires CUDA\n"
    "Traceback (most recent call last):\n"
    '  File "/srv/secret/scripts/train_model.py", line 917, in resolve_training_device\n'
    "    raise TrainingDeviceUnavailable(\n"
    "TrainingDeviceUnavailable: --device auto requires CUDA, which is not available here. "
    "Pass --device cpu explicitly.")


def test_the_last_error_line_is_the_last_error_the_run_printed():
    lines = _REFUSED_TAIL.partition("--- Last output ---\n")[2].splitlines()
    assert tc.last_error_line(lines) == (
        "TrainingDeviceUnavailable: --device auto requires CUDA, which is not available here. "
        "Pass --device cpu explicitly.")
    # A logging line at ERROR or CRITICAL gives its message; a later INFO line
    # does not replace it; nothing is guessed from other lines.
    logged = ["2026-10-21 10:00:00,001 - __main__ - ERROR - Training data not found in w",
              "2026-10-21 10:00:00,002 - __main__ - INFO - done"]
    assert tc.last_error_line(logged) == "Training data not found in w"
    assert tc.last_error_line(["CRITICAL:root:out of disk"]) == "out of disk"
    assert tc.last_error_line(["epoch 1: loss 0.5", "Note: nothing here", ""]) is None
    # A traceback whose header fell out of the tail still ends in its exception.
    assert tc.last_error_line(["    loss.backward()",
                               "torch.OutOfMemoryError: CUDA out of memory."]) == \
        "torch.OutOfMemoryError: CUDA out of memory."
    # The one line a traceback became in the tail (LR2b) is the error it printed, after the
    # logged "Training failed" the traceback followed, which only repeats the notice's headline
    # (LAST-ERR-1, the review of LR3a).
    from src.api.services.training_manager import unexpected_output_line

    one = unexpected_output_line("TRAIN-1", "RuntimeError")
    assert tc.last_error_line(["2026-10-21 10:00:00,001 - __main__ - ERROR - Training failed",
                               one]) == one


def test_a_failed_runs_banner_says_its_cause_and_where_its_log_is_only_when_it_exists(tmp_path):
    """M5-3: the headline said only "Process exited with code 1", the cause
    was in the tail under a scroll, and "full log in its logs/" was said of a
    run directory that was never created."""
    missing = tmp_path / "runs" / "gatv2" / "never_made"
    html = tc._render_error_block(_REFUSED_TAIL, run="gatv2/never_made", run_dir=missing)
    # LR3a (LR-D7): the shared notice, an error at body size, its lead and next step on its
    # line, the technical part (the cause printed, the run, its log) under its one Details.
    lead, details = html[:html.index("<details")], html[html.index("<details"):]
    assert "shep-nb-error" in lead and 'role="alert"' in lead and tc.FAILED_NEXT in lead
    assert "Last error printed" in details and \
        "TrainingDeviceUnavailable: --device auto requires CUDA" in details
    assert "no run directory, so no log" in details and "full log" not in html
    run = tmp_path / "runs" / "gatv2" / "made"
    (run / "logs").mkdir(parents=True)
    assert "no log in its logs/" in tc._render_error_block(
        _REFUSED_TAIL, run="gatv2/made", run_dir=run)
    (run / "logs" / "train_20261021_220122.json").write_text("{}")
    assert "logs/train_20261021_220122.json" in tc._render_error_block(
        _REFUSED_TAIL, run="gatv2/made", run_dir=run)
    # Without a cause line there is no cause row.
    assert "Last error printed" not in tc._render_error_block("Process exited with code 1")


def test_the_cause_is_redacted_for_a_read_only_request_as_the_tail_is(root, monkeypatch):
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    message = ("Process exited with code 1\n\n--- Last output ---\n"
               "Traceback (most recent call last):\n"
               '  File "/srv/secret/x.py", line 1, in <module>\n'
               "FileNotFoundError: /srv/secret/place/kg.json")
    monkeypatch.setattr(tc.training_manager, "get_status",
                        lambda: {"status": "failed", "error_message": message,
                                 "gpu": {"job": None}})
    banner = tc.render(tc.workspace_state("demo"), {}, {}, [], READ_ONLY)["pieces"]["banner"]
    details = banner[banner.index("<details"):]
    assert "FileNotFoundError:" in details and "/srv/secret" not in banner
    assert "a path outside the workspaces root" in details
    # The markup stays whole: each text is redacted before it is escaped (the
    # built markup redacted whole lost its closing tags as "paths").
    assert banner.count("</span>") == banner.count("<span") and "</details>" in banner
    assert "<a path" not in banner and "Dismiss</button>" in banner


def test_a_run_with_no_run_directory_is_not_called_no_longer_listed(root):
    """M5-3: the run view said "This run is no longer listed" of a run that
    never made its directory (refused before it made its run directory)."""
    run = tc.RunRef(id="demo/gatv2/never", label="gatv2/never",
                    path=root / "demo" / "runs" / "gatv2" / "never", workspace="demo", job=True,
                    latest=False)
    ended = tc._chart_token(run, {}, operator=True, live=False)
    assert ended == {"run": None, "rev": 0, "empty": tc.NO_RUN_DIR_ENDED}
    assert "no longer listed" not in tc.NO_RUN_DIR_ENDED and "no run directory" in tc.NO_RUN_DIR_ENDED
    assert tc._chart_token(run, {}, operator=True, live=True) == {
        "run": None, "rev": 0, "empty": tc.WAITING_FOR_EPOCH}
    failed = {"status": "failed"}
    for operator in (True, False):
        snap = tc.run_snapshot_html(run, failed, operator=operator, snapshot=None)
        assert "Failed. No run directory exists for this run, so it has no checkpoint and no log." in snap
        assert "logs/" not in snap
    # Running before the run made its directory: no logs pointed to yet, and
    # the header's Details says no checkpoint is written yet.
    live = tc.run_snapshot_html(run, {"status": "running"}, operator=True, snapshot=None)
    assert live == '<span class="shep-rv-snap">Running</span>'
    head = tc.run_head_html(run, {}, operator=True, snapshot=None, live=True)
    assert "Newest checkpoint" in head and "none written yet" in head


def test_an_ended_run_with_no_checkpoint_is_headed_as_its_snapshot_says(root, monkeypatch,
                                                                       operator):
    """M5-3 review: a run that ended with no checkpoint (Device auto refused on
    a host without CUDA) was headed "used dataset fingerprint: recorded at the
    first checkpoint" over "… so it has no checkpoint and no log." (no run
    directory) or "No checkpoint was saved…" (a directory, no last.pt)."""
    ws = {"row": {"dataset_fingerprint": "a" * 64}, "digits": 12}
    run = tc.RunRef(id="demo/gatv2/r", label="gatv2/r", path=root / "demo" / "runs" / "gatv2" / "r",
                    workspace="demo", job=True, latest=False)
    ended = tc.run_head_html(run, ws, operator=True, snapshot=None)
    assert "dataset not recorded (no checkpoint)" in ended
    assert "first checkpoint" not in ended
    assert "recorded at the first checkpoint" in tc.run_head_html(run, ws, operator=True,
                                                                  snapshot=None, live=True)
    # "dataset not recorded" only when the run recorded none (the WebUI skill
    # §6); a run that recorded one beside a run-bar dataset with no
    # fingerprint cannot be compared, which is another state.
    unrecorded = tc.run_head_html(run, ws, operator=True,
                                  snapshot={"readable": True, "dataset_fingerprint": None})
    assert "dataset not recorded" in unrecorded
    bare = tc.run_head_html(run, {"row": {}, "digits": 12}, operator=True,
                            snapshot={"readable": True, "dataset_fingerprint": "a" * 64})
    assert "dataset not recorded" not in bare
    assert "dataset cannot be verified: the run bar&#x27;s dataset has no fingerprint" in bare
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    for made in (False, True):
        job_run = root / "demo" / "runs" / "gatv2" / f"20261022-011234_auto_{int(made)}"
        if made:
            (job_run / "logs").mkdir(parents=True)
        for status, live in (("failed", False), ("running", True)):
            monkeypatch.setattr(tc.training_manager, "get_status", lambda status=status,
                                job_run=job_run: {
                "status": status, "job_id": "j", "error_message": _REFUSED_TAIL,
                "run_dir": str(job_run), "gpu": {"job": None}})
            pieces = tc.render(tc.workspace_state("demo"), {}, {}, [], operator)["pieces"]
            if live:
                assert "recorded at the first checkpoint" in pieces["head"]
                assert "none written yet" in pieces["head"]          # its Details
            else:
                assert "dataset not recorded (no checkpoint)" in pieces["head"]
                assert ("it has no checkpoint" in pieces["head"] if not made
                        else "No checkpoint saved, so nothing can be continued" in pieces["head"])


@pytest.mark.parametrize("role", ["read-only", "operator"])
def test_a_banner_redacts_paths_and_keeps_the_tails_indentation(root, monkeypatch, role):
    """M5-3 review: the read-only redaction joined each line's whitespace, so
    the traceback's lines lost their indent and its ``^^^`` markers no longer
    sat under the code; and the tail was drawn in the page's proportional
    font (the app's "* { font-family … !important }" won over its own). The
    round's closing check: an operator's banner showed the server's absolute
    path (the round's §8: no error shows a server's path), where the
    Diagnosis drawer, the Load step and Test's job card redact for every
    request; one redaction for every request (`printed_scrub`)."""
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)
    request = READ_ONLY
    if role == "operator":
        operator_mode(monkeypatch)
        request = gradio_request()
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    message = ("Process exited with code 1\n\n--- Last output ---\n"
               "Traceback (most recent call last):\n"
               '  File "/srv/secret/train.py", line 949, in train\n'
               "    device = resolve(config.device)\n"
               "             ^^^^^^^^^^^^^^^^^^^^^^\n"
               "TrainingDeviceUnavailable: --device auto requires CUDA")
    monkeypatch.setattr(tc.training_manager, "get_status",
                        lambda: {"status": "failed", "error_message": message,
                                 "gpu": {"job": None}})
    banner = tc.render(tc.workspace_state("demo"), {}, {}, [], request)["pieces"]["banner"]
    tail = banner[banner.index('<pre class="shep-train-tail">'):banner.index("</pre>")]
    assert "/srv/secret" not in banner
    assert '\n  File &quot;a path outside the workspaces root&quot;, line 949' in tail
    assert "\n    device = resolve(config.device)\n             ^^^^" in tail
    scrub = tc.printed_scrub(None)
    assert scrub("\t  x = /srv/a/b.py  y") == "\t  x = a path outside the workspaces root y"
    assert scrub("   ") == "   " and scrub("") == ""
    tail_css = tc.PAGE_CSS[tc.PAGE_CSS.index(".shep-train-tail {"):]
    assert tail_css[:tail_css.index("}")].count("font-family: var(--shep-mono) !important") == 1


def test_every_banner_block_redacts_what_it_prints_whoever_calls_it(monkeypatch, tmp_path):
    """The closing review: the redaction of a printed line became one rule
    for every request, but the banner's blocks kept an unredacted default
    (``_as_is``) beside it, so a caller that left the redaction out showed an
    absolute server path again. The blocks redact themselves; no caller
    chooses whether."""
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path))
    inside = f"{tmp_path}/demo/node_features.pt"
    message = (f"train_model: refused: {inside} could not be parsed\n\n--- Last output ---\n"
               "Traceback (most recent call last):\n"
               '  File "/srv/secret/train.py", line 9, in train\n'
               f"ValueError: {inside} could not be parsed")
    warning = "PyG native extensions missing: /srv/secret/torch_scatter.so"
    html, _key = tc._build_error_banner_payload({"error_message": message}, warning)
    for shown in (html, tc._render_error_block(message), tc._render_warning_block(warning)):
        assert str(tmp_path) not in shown and "/srv/secret" not in shown
    assert "demo/node_features.pt" in html and "a path outside the workspaces root" in html
    assert not hasattr(tc, "_as_is")


def test_the_banner_escapes_the_output():
    html, _key = tc._build_error_banner_payload(
        {"error_message": "Process exited\n\n--- Last output ---\n<script>alert(1)</script>"},
        "<img src=x>")
    assert "<script>" not in html and "&lt;script&gt;" in html and "<img" not in html


def test_the_banners_lead_with_their_condition_by_the_shared_mark():
    """The skill's §6: a failure is an error's ✕ in red and an advisory a
    condition to watch's ▲ in amber, each with its words (the condition
    first: no "Warning:" before it), by `renderers.status_mark`, never a page
    glyph (it read "⚠ Training failed …" and "⚠ Warning: …")."""
    warning = "PyG native extensions missing: torch_scatter. Training and inference still run"
    html, _key = tc._build_error_banner_payload(
        {"error_message": "Process exited with code 1", "current_epoch": 7, "total_epochs": 60},
        warning)
    # Each the shared notice (`renderers.notice_block`, LR3a), its kind kept: the failure an error
    # (✕, announced), its lead the condition; the fallback a warning (▲) whose lead says what it
    # means for this training, the probe's own words under its Details.
    failed, slower = html.split('<div class="shep-train-said">')[1:]
    assert 'class="shep-nb shep-nb-error"' in failed and 'role="alert"' in failed and "✕" in failed
    assert _lead(failed) == "Training failed (7 of 60 epochs completed): Process exited with code 1"
    assert 'class="shep-nb shep-nb-warn"' in slower and "▲" in slower and "✕" not in slower
    assert _lead(slower) == tc.SLOWER_LEAD
    assert r.e(warning) in slower[slower.index("<details"):]
    assert "⚠" not in html and "Warning:" not in html


def _lead(html):
    """A notice's lead, its first words as drawn (`renderers.notice_block`'s state span)."""
    return re.search(r'<span class="shep-st-w shep-st-\w+">([^<]*)</span>', html).group(1)


# --------------------------------------------------------------------------- M5-2 review fixes
#: Markup a workspace or run name can hold; never sent to the browser as a tag.
TAG = "<img src=x onerror=window.__xss=1>"
#: Start's inputs after the workspace: the run name, the device, the fields
#: the operator touched (none) and the base form.
_FORM = ["", "cpu", [], *tc.base_form_defaults()]


def _no_tag(html):
    return "<img" not in html and "<b>odd" not in html


def test_each_notice_is_drawn_by_its_kind_a_refusal_with_its_mark_a_state_plain(
        monkeypatch, operator):
    """B5 (leftover e): the run bar's and Fine-tune's notices said refusals
    and states alike in amber with no mark. Each caller now gives its
    message's kind (`notice_html`'s `mark`, required): a refusal reads with the
    ✕ of a refusal, a plain state ("Stopped. …", nothing to stop, a job that
    had already ended) as plain text, with no mark or colour of its own."""
    import inspect

    from src.webui.components import finetune_page as fp

    assert inspect.signature(tc.notice_html).parameters["mark"].default is \
        inspect.Parameter.empty, "every caller says its notice's kind"
    assert "amber" not in next(line for line in tc.PAGE_CSS.splitlines()
                               if "#shep-train-notice {" in line)
    monkeypatch.setattr(tc.training_manager, "get_status", lambda: {"status": "idle"})
    nothing, _mode = tc.ask_stop(operator_access_allowed(), {})
    assert nothing == tc.notice_html("Nothing to stop: no training job is running.", mark=None)
    assert "shep-nb-neutral" in nothing and 'role="status"' in nothing      # a quiet state
    monkeypatch.setattr(tc.training_manager, "get_status",
                        lambda: {"status": "running", "job_id": "j1"})
    monkeypatch.setattr(tc.training_manager, "stop_training",
                        lambda job_id=None: {"success": True, "outcome": None})
    stopped, _mode = tc.confirm_stop(operator_access_allowed(), {"confirm": "j1"})
    assert "Stopped." in stopped and "shep-nb-neutral" in stopped and 'role="status"' in stopped
    # Where the job state shows the stop (the run bar, LR3a), the stop done is a toast only.
    said = []
    monkeypatch.setattr(tc.notify, "announce", said.append)
    monkeypatch.setattr(tc.training_manager, "stop_training",
                        lambda job_id=None: {"success": True, "status": "stopped", "outcome": None})
    line, _mode = tc.confirm_stop(operator_access_allowed(), {"confirm": "j1"}, toast_done=True)
    assert line == "" and [(e.kind, e.subject) for e in said] == [(tc.notify.STOPPED, tc.JOB_SUBJECT)]
    monkeypatch.setattr(tc.training_manager, "stop_training",
                        lambda job_id=None: {"success": False, "error": "<b>busy</b>"})
    failed, _mode = tc.confirm_stop(operator_access_allowed(), {"confirm": "j1"})
    assert failed == tc.notice_html("Not stopped: <b>busy</b>", mark="error")
    assert "✕" in failed and "shep-st-error" in failed and "<b>busy" not in failed
    refused, _mode = tc.ask_stop(operator_access_refused(), {})
    assert "shep-st-error" in refused and "Refused: " in refused
    # Fine-tune's Stop is the same two steps, so its notice by the same kinds.
    assert "tc.ask_stop" in inspect.getsource(fp._on_finetune_stop_request)
    assert "tc.confirm_stop" in inspect.getsource(fp._on_finetune_stop)


def test_start_after_an_apply_starts_on_the_folder_then_applied(root, operator, monkeypatch):
    """The review of `88bbccd` (JS-4, 2026-12-01): Training's Start, with the real job
    runner. An Apply of the workspaces folder after Start resolved its workspace and before
    the runner's start (from another thread, as a second request's) is answered "applied";
    the runner refuses the reading it replaced under its lock (`SETTINGS_APPLIED_MEANWHILE`),
    Start is resolved again from the folder then applied
    (`training_manager.start_from_one_reading`), and the one process started trains there.
    Only the process is a stand-in (`FakeProcess`)."""
    from unittest.mock import patch

    import src.api.services.training_manager as tm
    from src.api.services import data_locations, server_lists
    from src.config.deployment_settings import KEY_WORKSPACES_ROOT
    from tests.fixtures.job_processes import FakeProcess

    other = root.parent / "root-b"
    shutil.copytree(root, other, symlinks=True)
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT")
    manager = tm.TrainingManager()
    monkeypatch.setattr(tc, "training_manager", manager)
    monkeypatch.setattr(data_locations, "training_manager", manager)
    assert data_locations.save_and_apply({KEY_WORKSPACES_ROOT: str(root)}).apply.applied
    ws = tc.workspace_state("demo")
    answers, starts = [], []
    real = server_lists.resolve_workspace

    def resolving(*args, **kwargs):
        found = real(*args, **kwargs)
        if not answers:
            thread = threading.Thread(target=lambda: answers.append(
                data_locations.save_and_apply({KEY_WORKSPACES_ROOT: str(other)})))
            thread.start()
            thread.join(60)
        return found

    real_start = manager.start_training

    def start_training(config, **kwargs):
        answer = real_start(config, **kwargs)
        starts.append((config["data_dir"], answer))
        return answer

    process = FakeProcess(pid=9)
    monkeypatch.setattr(server_lists, "resolve_workspace", resolving)
    monkeypatch.setattr(manager, "start_training", start_training)
    with patch("subprocess.Popen", return_value=process) as popen:
        try:
            notice = tc._on_start(operator, "demo", ws, *_FORM)
        finally:
            process.finish(1)
    assert manager._last["training"].done.wait(30)

    assert notice == "", notice
    (answer,) = answers
    assert answer.apply.applied, answer
    (first, refused), (second, started) = starts
    assert refused["success"] is False and refused["error"] == tm.SETTINGS_APPLIED_MEANWHILE
    assert Path(first) == (root / "demo").resolve()
    assert started["success"] is True, started
    assert Path(second) == (other / "demo").resolve()
    assert Path(started["run_dir"]).is_relative_to(Path(second))
    assert popen.call_count == 1


def operator_access_allowed():
    class Allowed:
        allowed, condition, refusal = True, None, None
    return Allowed()


def operator_access_refused():
    """D8's refusal as the check gives it (an `OperatorAccess` refused: deployment mode
    not set), its parts included (LR2b)."""
    from src.utils.operator_access import check_operator_access

    return check_operator_access(None, environ={})


def test_a_refusal_is_said_in_the_notices_parts_its_ref_inline_and_nothing_folded():
    """LR3a (PLAN §7: handler refusals with the Ref inline): a handler's refusal is the shared
    notice in parts (`notice_html`): its first sentence the lead, whole, with the runner's
    trailing reference kept inline in it as the runner wrote it, and the rest its consequence
    on the same line, announced as a refusal; nothing cut and nothing under a Details."""
    said = tc.notice_html("Not started: the file cannot be read as a checkpoint; Ref: "
                          "UnpicklingError. Nothing was started.", mark="error")
    assert _lead(said) == ("Not started: the file cannot be read as a checkpoint; "
                           "Ref: UnpicklingError.")
    assert re.search(r'<span class="shep-nb-then">([^<]*)</span>', said).group(1) == \
        "Nothing was started."
    assert "shep-nb-error" in said and 'role="alert"' in said and "<details" not in said


def test_the_notice_escapes_the_server_text_it_carries(root, monkeypatch, operator):
    """The run bar's notice is HTML: a workspace name, a path or the runner's
    error in it is escaped (`notice_html`), for Start, Stop and Continue
    Training alike."""
    assert tc.notice_html("", mark=None) == "" and tc.notice_html(None, mark="error") == ""
    plain = tc.notice_html(TAG, mark=None)
    assert _no_tag(plain) and tc.r.e(TAG) in plain and 'role="status"' in plain
    # Start: the runner's refusal, and a workspace that is not trainable.
    monkeypatch.setattr(tc.training_manager, "start_training",
                        lambda config, **k: {"success": False, "error": f"{TAG} refused"})
    notice = tc._on_start(operator, "demo", tc.workspace_state("demo"), *_FORM)
    assert _no_tag(notice) and "&lt;img src=x" in notice and "refused" in notice
    odd = tc.workspace_state(ODD)
    odd["row"] = {**odd["row"], "trainable": False, "not_trainable": "x", "manifest": "read"}
    notice = tc._on_start(operator, ODD, odd, *_FORM)
    assert _no_tag(notice) and "&lt;b&gt;odd&amp;name is not trainable" in notice
    # Stop: the snapshot sentence names the checkpoint inside the workspace.
    last = root / ODD / "runs" / "gatv2" / "r" / "checkpoints" / "last.pt"
    monkeypatch.setattr(tc.training_manager, "stop_training", lambda job_id=None: {
        "success": True, "outcome": {"checkpoint": str(last), "readable": True,
                                     "completed_epochs": 3, "target_epochs": 10, "end": None}})
    notice, _mode = tc._on_stop(operator, {})
    assert _no_tag(notice) and "&lt;b&gt;odd&amp;name/runs/gatv2/r/checkpoints/last.pt" in notice
    # Continue Training: a listed parent the server no longer lists, in that
    # workspace, said by the check the start runs first (no notice says it
    # again, B1c review), escaped alike.
    fp = odd["row"]["dataset_fingerprint"]
    parents = {"gatv2/r/last.pt": {"workspace": ODD, "architecture": "gatv2", "run": "r",
                                 "filename": "last.pt", "sha256": "c" * 64,
                                 "dataset_fingerprint": fp}}
    notice, text, *_rest = tc._on_resume(
        operator, ODD, tc._model_list().item_run_key(parents["gatv2/r/last.pt"]), tc.CONTINUE,
        tc.workspace_state(ODD), "", "cpu", tc.CONTINUE_FROM_LIST, "gatv2/r/last.pt", "", None,
        None, parents, {}, [])
    assert notice == ""
    assert "no longer listed" in text and "&lt;b&gt;odd&amp;name" in text and _no_tag(text)


def test_the_run_view_and_drawer_builders_escape_names_and_paths(root):
    """The run header (workspace, run label), the drawer's note, the dataset
    comparison and the check's checkpoint path, each with markup in a name."""
    run = tc.RunRef(id=f"{ODD}/gatv2/{TAG}", label=f"gatv2/{TAG}",
                    path=root / ODD / "runs" / "gatv2" / TAG, workspace=ODD, latest=True)
    ws = {"name": ODD, "row": {"name": ODD, "dataset_fingerprint": "a" * 64}, "digits": 12,
          "listed": [{"name": ODD, "dataset_fingerprint": "a" * 64}]}
    head = tc.run_head_html(run, ws, operator=True, snapshot={"readable": True,
                                                               "dataset_fingerprint": "a" * 64})
    assert _no_tag(head) and "&lt;img src=x" in head
    # The run's workspace is named in Details when it is not the run bar's.
    elsewhere = tc.run_head_html(run, {**ws, "name": "demo"}, operator=True,
                                 snapshot={"readable": True, "dataset_fingerprint": "a" * 64})
    assert _no_tag(elsewhere) and "Workspace" in elsewhere and "&lt;b&gt;odd&amp;name" in elsewhere
    assert "Workspace" not in head
    note = tc._parents_note(ws, {"k": {"architecture": "gatv2", "run": TAG}}, None)
    assert _no_tag(note) and "1 run, 1 checkpoint" in note
    for fingerprint in ("a" * 64, "e" * 64):          # the same dataset, and another
        compare = tc.compare_html({"chosen": True, "fingerprint": fingerprint,
                                   "source": tc.CONTINUE_FROM_LIST}, ws)
        assert _no_tag(compare), fingerprint
    assert "&lt;b&gt;odd&amp;name" in tc.compare_html(
        {"chosen": True, "fingerprint": "e" * 64, "source": tc.CONTINUE_FROM_LIST}, ws)
    preview = {"parent": str(root / ODD / "runs" / "gatv2" / TAG / "last.pt"), "ok": False,
               "reason": f"refused: {TAG}", "sha256": "c" * 64}
    check = tc._check_html(preview, tc.CONTINUE_FROM_LIST)
    assert _no_tag(check) and "&lt;b&gt;odd&amp;name/runs/gatv2/&lt;img" in check
    listed = tc._check_html(preview, tc.CONTINUE_FROM_LIST, listed=f"gatv2/{TAG}/last.pt")
    assert _no_tag(listed) and "<code>gatv2/&lt;img" in listed


def _rendered_for(status, mode, operator, monkeypatch, ws):
    monkeypatch.setattr(tc.training_manager, "get_status", lambda: status)
    return tc.render(ws, mode, {}, [], operator)["pieces"]


def test_a_stop_confirmation_belongs_to_the_job_it_was_asked_for(root, monkeypatch, operator):
    """Asked for job a1 and left unanswered when a1 completes: when b2 runs,
    the run bar shows no confirmation and Stop is enabled; a "Stop training"
    sent for a1 stops nothing while b2 runs."""
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    monkeypatch.setattr(tc.training_manager, "run_dir", None)
    ws = tc.workspace_state("demo")
    monkeypatch.setattr(tc.training_manager, "get_status",
                        lambda: {"status": "running", "job_id": "a1"})
    monkeypatch.setattr(tc.training_manager, "latest_snapshot", lambda *a: None)
    _text, mode = tc._on_stop_request(operator, {})
    assert mode["confirm"] == "a1"
    asked = _rendered_for({"status": "running", "job_id": "a1"}, mode, operator, monkeypatch, ws)
    assert "shep-rb-confirming" in asked["runbar"]
    assert asked["stop"] == {"value": "■ Stop", "interactive": False}
    done = _rendered_for({"status": "completed", "job_id": "a1"}, mode, operator, monkeypatch, ws)
    assert "shep-rb-confirming" not in done["runbar"]
    other = _rendered_for({"status": "running", "job_id": "b2"}, mode, operator, monkeypatch, ws)
    assert "shep-rb-confirming" not in other["runbar"]
    assert other["stop"] == {"value": "■ Stop", "interactive": True}       # no lock: allowed
    stops = []
    monkeypatch.setattr(tc.training_manager, "stop_training",
                        lambda job_id=None: stops.append(1) or {"success": True, "outcome": None})
    notice, closed = tc._on_stop(operator, mode)                       # b2 runs now
    assert stops == [] and "Not stopped" in notice and closed["confirm"] is None
    tc._on_stop(operator, {"confirm": "b2"})                          # asked for b2
    tc._on_stop(operator, {})                                         # a direct call
    assert stops == [1, 1]


def test_keep_training_only_closes_the_question():
    """Keep training runs `close_stop_question` and then redraws the view; no
    step of its chain is the Stop."""
    demo, _ctx, by_id = _page()
    keep = next(fn for fn in demo.fns.values()
                if (by_id["shep-train-stop-keep"]._id, "click") in fn.targets)
    assert keep.fn is tc.close_stop_question
    chain, step = [], keep
    while (step := next((fn for fn in demo.fns.values() if fn.trigger_after == step._id),
                        None)) is not None:
        chain.append(step.fn)
    assert chain and tc._on_stop not in chain and tc._on_stop_request not in chain


def test_start_and_continue_close_a_confirmation_left_from_an_earlier_job():
    demo, _ctx, by_id = _page()
    start = next(fn for fn in demo.fns.values()
                 if (by_id["shep-train-start"]._id, "click") in fn.targets)
    after = next(fn for fn in demo.fns.values() if fn.trigger_after == start._id)
    assert after.fn is tc.close_stop_question
    assert tc.close_stop_question({"confirm": "a1", "drawer": True}) == {"confirm": None,
                                                                      "drawer": True}


def _listing(items, problem=None):
    from src.api.services import server_lists

    return server_lists.Listing(tuple(items), problem)


def _item(workspace, run="r", filename="last.pt", kind="training_state", epoch=3, *,
          record="model", stage="base", task=None):
    """A listed checkpoint: by default a base's model record, as the Continue
    drawer offers (K6 decision 1: model records only)."""
    from src.api.services.server_lists import CheckpointItem

    return CheckpointItem(workspace=workspace, architecture="gatv2", run=run, filename=filename,
                          sha256="c" * 64, size_bytes=1, checkpoint_kind=kind, epoch=epoch,
                          validation=None, dataset_fingerprint=None,
                          trained_on_this_dataset=None, problem=None, record=record,
                          learning_stage=stage if record == "model" else None,
                          task=task if record == "model" else None,
                          encoder="gatv2" if record == "model" else None)


def test_the_parent_list_follows_the_run_bars_workspace_while_the_drawer_is_open(
        root, monkeypatch, operator):
    """After the run bar's workspace changed with Continue… open, the list is
    the new workspace's runs (D8 first; nothing listed with the drawer
    closed), and the old check, comparison and Extra epochs are cleared."""
    from src.api.services import server_lists

    listed = []
    monkeypatch.setattr(server_lists, "list_checkpoints",
                        lambda name: listed.append(name) or _listing(
                            [_item(name), _item(name, run="h", record="refused"),
                             _item(name, run="x", record=None)]))
    ws = tc.workspace_state("resampled")
    assert tc._relist_parents(operator, ws, {"drawer": False}) == (gr.update(),) * 11
    assert listed == []
    parents, runs, select, note, compare, *cleared = tc._relist_parents(
        operator, ws, {"drawer": True})
    extend, rate, preview, notice, touched, branch = cleared
    # Only the model record is offered (K6 decision 1): a refused record (a
    # file without a model spec among them) and one not read are never
    # continued from here.
    assert listed == ["resampled"] and list(parents) == ["gatv2/r/last.pt"]
    assert parents["gatv2/r/last.pt"]["workspace"] == "resampled"
    assert runs["value"] == "gatv2/r" and select["value"] == "gatv2/r/last.pt"
    assert "1 run, 1 checkpoint" in note
    assert compare == "" and tc._CONTINUE_PROMPT in preview
    assert extend == rate == gr.update(visible=False, value=None)
    assert notice == "" and touched == [] and branch == gr.update(visible=False)
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)    # read-only from here
    refused = tc._relist_parents(READ_ONLY, ws, {"drawer": True})
    assert refused[0] == {} and refused[1] == refused[2] == gr.update(choices=[], value=None)
    assert "Refused" in refused[3] and listed == ["resampled"]


def test_a_parent_listed_for_another_workspace_is_never_continued_on_this_one(root):
    """A list read for demo, the run bar now on resampled (a running job's
    dataset, or a change the list did not follow): the reason says so, and
    nothing is resolved in resampled under demo's names."""
    item = {**_item("demo").__dict__}
    parents = {"gatv2/r/last.pt": item}
    ws = tc.workspace_state("resampled")
    chosen = tc._chosen(tc.CONTINUE_FROM_LIST, "gatv2/r/last.pt", "", parents, ws)
    assert chosen["workspace"] == "demo"
    why = tc.continue_refusal(chosen, ws)
    assert why.startswith("the run list shows demo’s runs, not resampled’s. Refresh the list")
    path, why, _item_ = tc._parent_path(tc.CONTINUE_FROM_LIST, "gatv2/r/last.pt", "", ws,
                                        parents)
    assert path is None and "the run list shows demo’s runs" in why
    assert tc.continue_refusal(chosen, tc.workspace_state("demo")) is None


def test_a_workspace_change_relists_through_the_gated_path_then_reads_the_chips():
    demo, ctx, _by_id = _page()
    fns = list(demo.fns.values())
    after = {fn.trigger_after: fn for fn in fns if fn.trigger_after is not None}
    first = next(fn for fn in fns if (ctx.training_workspace._id, "change") in fn.targets)
    chain, current = [], first
    while current is not None:
        chain.append(current.fn.__name__)
        current = after.get(current._id)
    assert chain == ["_on_training_workspace", "_relist_parents", "_on_parent_chosen",
                     "_render_view", "read_chips"]
    import inspect

    assert "operator_access(request)" in inspect.getsource(tc._relist_parents)


def test_the_run_view_lists_the_workspaces_runs_again_while_the_page_stays_open(
        root, monkeypatch):
    """A run started elsewhere (the CLI) is shown once it writes a checkpoint:
    the latest run is listed again every `LATEST_READ_SECONDS`, not on every
    tick, and not only when the page is opened."""
    import os
    import time

    ws = tc.workspace_state("demo")
    cache = {}
    old = tc._current_run({"status": "idle"}, ws, cache)
    assert old["id"] == "demo/gatv2/20261018-142000_run_d41f8b"
    new = root / "demo" / "runs" / "gatv2" / "20261021-150000_run_dddddd"
    (new / "checkpoints").mkdir(parents=True)
    (new / "checkpoints" / "model-1-0.0100.pt").write_bytes(b"x")
    later = time.time() + 5
    os.utime(new / "checkpoints" / "model-1-0.0100.pt", (later, later))
    listings = []
    original = tc._listed_runs
    monkeypatch.setattr(tc, "_listed_runs", lambda d: listings.append(d) or original(d))
    assert tc._current_run({"status": "idle"}, ws, cache)["id"] == old["id"]   # within the interval
    assert listings == []
    cache["runs"][1] -= tc.LATEST_READ_SECONDS                                 # the interval passed
    run = tc._current_run({"status": "idle"}, ws, cache)
    assert run["id"] == "demo/gatv2/20261021-150000_run_dddddd" and run["latest"] is True
    assert len(listings) == 1


def test_a_live_run_reads_its_checkpoint_once_for_the_fingerprint(root, monkeypatch, operator):
    """While the job runner's run is live, ``last.pt`` (rewritten each epoch,
    read whole) is read once per run and session for the recorded dataset
    fingerprint, which stays shown; after the run ends the snapshot is read."""
    monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
    job_run = root / "demo" / "runs" / "gatv2" / "20261020-090000_run_live01"
    (job_run / "checkpoints").mkdir(parents=True)
    last = job_run / "checkpoints" / "last.pt"
    last.write_bytes(b"epoch 1")
    monkeypatch.setattr(tc.training_manager, "run_dir", job_run)
    ws = tc.workspace_state("demo")
    fp = ws["row"]["dataset_fingerprint"]
    reads = []
    monkeypatch.setattr(tc.training_manager, "latest_snapshot", lambda run_dir=None: reads.append(
        run_dir) or {"readable": True, "dataset_fingerprint": fp, "completed_epochs": len(reads),
                     "checkpoint": str(last)})
    status = {"status": "running", "job_id": "j", "current_epoch": 2, "total_epochs": 9,
              "run_dir": str(job_run)}
    monkeypatch.setattr(tc.training_manager, "get_status", lambda: status)
    cache = {}
    for epoch in range(2, 6):
        last.write_bytes(b"epoch %d" % epoch * epoch)                  # a new size each epoch
        rendered = tc.render(ws, {}, cache, [], operator)
        cache = rendered["cache"]
        assert "same as the run bar</dd>" in rendered["pieces"]["head"]
        assert "same dataset as the run bar" in rendered["pieces"]["head"]
    assert len(reads) == 1
    status = {"status": "completed", "job_id": "j", "current_epoch": 9, "total_epochs": 9,
              "run_dir": str(job_run)}
    tc.render(ws, {}, cache, [], operator)
    assert len(reads) == 2


def test_the_reason_lines_sentence_ends_once():
    test_run = _view(gpu={"text": "GPU job: test run (mygene2-2026-09 · 00:00:25)", "test": True})
    text = re.sub(r"<[^>]+>", "", test_run["phrase"])
    assert text.endswith("GPU in useOpen Test ›") and "." not in text    # the link its own unit
    cli = _view(gpu={"text": "GPU job: train_model.py (pid 41822, since 09:58 UTC)",
                     "test": False})
    assert re.sub(r"<[^>]+>", "", cli["phrase"]).endswith("GPU in use")


def _option_rules(labels, choices=None, values=None):
    """The WebUI skill §8: options unique (the gate's); given the select's `choices`, each value
    is the full key; at most 40 characters and one separator, copy review (LR-S O1, LR1f)."""
    from tests.fixtures.review import review_options

    assert len(set(labels)) == len(labels), labels
    review_options("test_training_page._option_rules", labels, r.OPTION_CHARS)
    if choices is not None:
        assert [value for _label, value in choices] == list(values)


def test_the_run_checkpoint_helpers_have_one_home():
    """Training's Continue… and Fine-tune's parent choose through one Run →
    Checkpoint pair (`model_list`'s): no page keeps a copy of its own."""
    from src.webui.components import finetune_page as ft

    for name in ("run_words", "checkpoint_words", "run_choices", "checkpoint_choices",
                 "parents_update", "on_run_chosen", "runs_of", "OPTION_CHARS", "_fit",
                 "_choices", "_progress_words", "validation_words", "_TOP_K_FILE"):
        assert not hasattr(tc, name) and not hasattr(ft, name), name
    for name in ("checkpoint_words", "run_choices", "checkpoint_choices",
                 "parents_update", "on_run_chosen", "chosen_in_run", "runs_of"):
        assert callable(getattr(ml, name)), name
    # A run's words are the shared renderers' (every page names a run by
    # them, a file's title too: `renderers.model_name_line`), not a page's.
    from src.webui.components import renderers as r

    assert callable(r.run_words) and not hasattr(ml, "run_words")


def test_a_checkpoints_option_says_what_it_is_and_how_far_it_trained():
    """In a few words, from the file's own record (the WebUI skill §8: at most
    40 characters, one separator): the latest save, a best save of its run by
    the selection its record names, a top-k save by its run's recorded best-k
    (never by its name), and the epochs its progress record says it completed
    (never epoch + 1 for a file without one). How its stage ended and its
    Trainer validation figure are the chosen file's details, not its option
    (the option read "Top-k save · 21 epochs completed · stopped early, cannot
    continue · Validation LP accuracy (Trainer) 0.8123", 107 characters and
    three separators)."""
    item = {**_item("demo").__dict__, "completed_epochs": 195, "end": "paused",
            "validation": {"metric": "val_lp_accuracy", "value": 0.8123},
            "selection": {"monitor": "val_lp_accuracy", "mode": "max"}}
    assert ml.checkpoint_words(item) == "Latest save · 195 epochs completed"
    assert ml.checkpoint_words(item, best=True) == "Latest save · 195 epochs completed"
    top = {**item, "filename": "model-20-0.8123.pt", "completed_epochs": 21,
           "end": "stopped_early", "in_best_k": True}
    assert ml.checkpoint_words(top) == "Top-k save · 21 epochs completed"
    assert ml.checkpoint_words(top, best=True) == "Best LP accuracy · 21 epochs completed"
    task = {**top, "selection": {"monitor": "val_pooled_mrr", "mode": "max"}}
    assert ml.checkpoint_words(task, best=True) == "Best pooled MRR · 21 epochs completed"
    # A top-k file's name is not what makes it one: its run's records are.
    named_alike = {**top, "in_best_k": False}
    assert ml.checkpoint_words(named_alike) == "model-20-0.8123.pt · 21 epochs completed"
    assert ml.checkpoint_words({**top, "in_best_k": None}) == (
        "model-20-0.8123.pt · 21 epochs completed")
    assert ml.checkpoint_words({**item, "end": "finished"}) == "Latest save · 195 epochs completed"
    weights = {**_item("demo", filename="model-03-0.2.pt", kind="weights").__dict__,
               "in_best_k": True}
    assert ml.checkpoint_words(weights) == "Top-k save · weights only"
    older = {**_item("demo", epoch=194).__dict__}                     # no progress record
    assert ml.checkpoint_words(older) == "Latest save · recorded epoch 194"
    assert ml.checkpoint_words({**older, "problem": "ValueError: x"}) == "last.pt · cannot be read"
    other = {**item, "filename": "best.pt", "completed_epochs": 1}
    assert ml.checkpoint_words(other) == "best.pt · 1 epoch completed"
    # A long file name is shortened to fit, its progress kept.
    long = ml.checkpoint_words({**item, "filename": "a-very-long-checkpoint-name-x.pt"})
    assert long.endswith(" · 195 epochs completed") and "…" in long
    _option_rules([ml.checkpoint_words(i) for i in (item, top, weights, older, other)]
                  + [long, ml.checkpoint_words(top, best=True)])


def test_a_run_reads_as_its_name_architecture_and_start_time():
    """The distinguishing token first (the WebUI skill §8): a run's name, then
    its architecture and start time; an unnamed run's start time, never the
    "GATv2 · " every run shares; one separator (`renderers.run_words`, every
    page's)."""
    from src.webui.components import renderers as r

    assert r.run_words("gat", "20261024-173909_ui-live-stop-02_c1d9cf") == \
        "ui-live-stop-02 · GAT 2026-10-24 17:39"
    assert r.run_words("gat", "20261024-163856_run_559817") == "2026-10-24 16:38 · GAT"
    assert r.run_words("hgt", "my-old-run") == "my-old-run · HGT"
    # A model bundle's run reads as Models reads it (`renderers.architecture_label`).
    assert r.run_words("gatv2", "20261028-100000_run_abcdef") == "2026-10-28 10:00 · GATv2"
    long = r.run_words("gatv2", "20261028-100000_smoke-ft-patients_like_me_abcdef")
    assert long.endswith(" · GATv2 2026-10-28 10:00") and long.startswith("smoke") and "…" in long
    # A layout directory is listed whatever its name (K8-7b): its label, the
    # part every run of it shares, is what gets shortened; the name and the
    # start time that tell its runs apart stay, never made longer.
    layout = "experiments_from_october"
    assert r.run_words(layout, "20261024-173909_a_c1d9cf") == "a · EXP…OBER 2026-10-24 17:39"
    assert r.run_words(layout, "20261024-173909_run_c1d9cf") == "2026-10-24 17:39 · EXP…OBER"
    named = r.run_words(layout, "20261024-173909_a_very_long_run_name_for_october_c1d9cf")
    assert named.startswith("a_ver") and named.endswith(" · EXP…OBER 2026-10-24 17:39"), named
    twins = {f"{layout}_v2/20261024-173909_a_c1d9c{i}/last.pt":
             {**_item("demo", run=f"20261024-173909_a_c1d9c{i}").__dict__,
              "architecture": f"{layout}_v2", "run_key": f"{layout}_v2/20261024-173909_a_c1d9c{i}"}
             for i in range(2)}
    chosen = ml.run_choices(twins)
    assert [label for label, _key in chosen] == [
        "a · EXP…R_V2 2026-10-24 17:39:09 c1d9c0", "a · EXP…R_V2 2026-10-24 17:39:09 c1d9c1"]
    _option_rules([long, named, *(r.run_words(layout, run) for run in (
        "20261024-173909_a_c1d9cf", "20261024-173909_run_c1d9cf", "my-very-long-old-run-dir-x"))],
        chosen, [item["run_key"] for item in twins.values()])
    # A run a record names by its directory alone (a parent's, a family's
    # root run: ops-wiring round B0c, where Models said "run 2026-10-01
    # 00:00" and dropped the name): the same words, with no layout said.
    assert r.run_words(None, "20261024-173909_ui-live-stop-02_c1d9cf") == \
        "ui-live-stop-02 · 2026-10-24 17:39"
    assert r.run_words(None, "20261024-163856_run_559817") == "2026-10-24 16:38"
    assert r.run_words(None, "my-old-run") == "my-old-run"
    # The same parts whole where the details name a run (`fit` False: the
    # review of B0c), the architecture too; the option keeps its cut.
    assert r.run_words(layout, "20261024-173909_a_very_long_run_name_for_october_c1d9cf",
                        fit=False) == f"a_very_long_run_name_for_october · {layout.upper()} " \
                                      "2026-10-24 17:39"
    assert r.run_words(None, "my-very-long-old-run-directory-name-past-forty",
                        fit=False) == "my-very-long-old-run-directory-name-past-forty"
    from src.webui.components import models_page

    assert not hasattr(models_page, "run_words")     # its own words retired into these


def test_the_drawer_lists_runs_then_the_chosen_runs_checkpoints():
    """Two steps over the same server list (the same keys, digests and check):
    the runs, latest first; the chosen run's files, newest first. Choosing
    another run offers its files with its latest save chosen; a checkpoint
    kept by key stays chosen; two runs that would read alike are told apart
    by their start time to the second, then their own id, and two files by
    their names. Each value is the listing's key, whatever the words."""
    def item(run, filename, completed, figure=None, top=False):
        return {**_item("demo", run=run, filename=filename).__dict__,
                "completed_epochs": completed, "in_best_k": top or None,
                "validation": {"metric": "val_lp_accuracy", "value": figure} if figure else None}
    new, old = "20261024-173909_a_c1d9cf", "20261024-163856_run_559817"
    parents = {f"gatv2/{new}/last.pt": item(new, "last.pt", 195),
               f"gatv2/{new}/model-20-0.2867.pt": item(new, "model-20-0.2867.pt", 21, 0.2867,
                                                       True),
               f"gatv2/{old}/last.pt": item(old, "last.pt", 3),
               f"gatv2/{old}/model-02-0.2160.pt": item(old, "model-02-0.2160.pt", 3, 0.216, True),
               f"gatv2/{old}/model-01-0.2160.pt": item(old, "model-01-0.2160.pt", 2, 0.216, True)}
    runs, files = ml.parents_update(parents)
    assert runs["choices"] == [("a · GATv2 2026-10-24 17:39", f"gatv2/{new}"),
                               ("2026-10-24 16:38 · GATv2", f"gatv2/{old}")]
    assert runs["value"] == f"gatv2/{new}" and files["value"] == f"gatv2/{new}/last.pt"
    assert [label for label, _key in files["choices"]] == [
        "Latest save · 195 epochs completed", "Top-k save · 21 epochs completed"]
    others = ml.on_run_chosen(f"gatv2/{old}", parents, f"gatv2/{new}/last.pt")
    assert others["value"] == f"gatv2/{old}/last.pt"                     # its latest save
    assert [key for _label, key in others["choices"]] == [k for k in parents if old in k]
    labels = [label for label, _key in others["choices"]]
    # The latest save and a top-k save at the same epochs are told apart by
    # what they are; still unique, short and with one separator.
    assert labels == ["Latest save · 3 epochs completed", "Top-k save · 3 epochs completed",
                      "Top-k save · 2 epochs completed"]
    twins = {f"gatv2/{old}/model-03-0.1.pt": item(old, "model-03-0.1.pt", 3, top=True),
             f"gatv2/{old}/model-03-0.2.pt": item(old, "model-03-0.2.pt", 3, top=True)}
    told = [label for label, _key in ml.checkpoint_choices(twins, list(twins))]
    assert told == ["model-03-0.1.pt · 3 epochs completed", "model-03-0.2.pt · 3 epochs completed"]
    _option_rules(labels, others["choices"], [k for k in parents if old in k])
    _option_rules(told)
    # Long names alike at their start keep the end that tells them apart (a
    # copy, a versioned top-k file); names alike at both ends keep their start
    # through where they differ (`renderers.fit_apart`: the closing check of
    # the ops round, where they were numbered "(1)", "(2)", "(3)", which says
    # nothing of which file is which). Never two options alike.
    for names, epochs in ((("base_model_before_change_epoch10_copy_a.pt",
                            "base_model_before_change_epoch10_copy_b.pt"), 10),
                          (("model-195-0.2867.pt", "model-195-0.2867-v1.pt"), 195),
                          (("checkpoint_run1_of_the_final.pt", "checkpoint_run2_of_the_final.pt",
                            "checkpoint_run3_of_the_final.pt"), 3)):
        files = {f"gatv2/{old}/{name}": item(old, name, epochs) for name in names}
        chosen = ml.checkpoint_choices(files, list(files))
        told = [label for label, _key in chosen]
        _option_rules(told, chosen, list(files))
        assert all(label.endswith(f" · {epochs} epochs completed") for label in told), told
    assert told == ["checkpoint_run1_…pt · 3 epochs completed",
                    "checkpoint_run2_…pt · 3 epochs completed",
                    "checkpoint_run3_…pt · 3 epochs completed"]
    copies = {f"gatv2/{old}/base_model_before_change_epoch10_copy_{x}.pt":
              item(old, f"base_model_before_change_epoch10_copy_{x}.pt", 10) for x in "ab"}
    assert [label for label, _key in ml.checkpoint_choices(copies, list(copies))] == [
        "base_mod…copy_a.pt · 10 epochs completed", "base_mod…copy_b.pt · 10 epochs completed"]
    kept = ml.on_run_chosen(f"gatv2/{old}", parents, f"gatv2/{old}/model-01-0.2160.pt")
    assert kept["value"] == f"gatv2/{old}/model-01-0.2160.pt"
    assert ml.parents_update(parents, f"gatv2/{old}/model-02-0.2160.pt")[0]["value"] == \
        f"gatv2/{old}"
    # The Test page's use of the one pair (review of B3: its own copy
    # retired): nothing chosen until the operator picks a run, a listed
    # choice kept with its run, and each select interactive for an operator
    # while it has options; no flag given leaves interactivity as it is.
    runs, files = ml.parents_update(parents, None, first=False, interactive=True)
    assert (runs["value"], files["value"], files["choices"]) == (None, None, [])
    assert (runs["interactive"], files["interactive"]) == (True, False)
    assert runs["choices"] == ml.parents_update(parents)[0]["choices"]
    runs, files = ml.parents_update(parents, f"gatv2/{old}/last.pt", first=False,
                                    interactive=False)
    assert (runs["value"], files["value"]) == (f"gatv2/{old}", f"gatv2/{old}/last.pt")
    assert (runs["interactive"], files["interactive"]) == (False, False)
    assert "interactive" not in ml.parents_update(parents)[0]
    # Runs alike to the minute: their time to the second; alike to the second
    # (two layouts' runs, or one second's two ids): their own id too.
    twin_runs = {
        "gatv2/20261024-163856_run_111111/last.pt": item("20261024-163856_run_111111", "last.pt", 1),
        "gatv2/20261024-163801_run_222222/last.pt": item("20261024-163801_run_222222", "last.pt", 1),
        "gatv2/20261024-163801_run_333333/last.pt": item("20261024-163801_run_333333", "last.pt", 1)}
    chosen = ml.run_choices(twin_runs)
    assert [label for label, _key in chosen] == [
        "2026-10-24 16:38:56 · GATv2", "2026-10-24 16:38:01 · GATv2 222222",
        "2026-10-24 16:38:01 · GATv2 333333"]
    _option_rules([label for label, _key in chosen], chosen,
                  [f"gatv2/{key.split('/')[1]}" for key in twin_runs])
    assert ml.on_run_chosen(None, {}, None) == gr.update(choices=[], value=None)


def test_a_runs_best_save_is_its_recorded_selections_best_never_a_file_name():
    """The skill's §8: "best" is the best value of the run's own recorded
    selection metric, in its recorded direction, among this run's saved files,
    named by that metric: a base by validation LP accuracy, higher is better;
    a min-mode monitor, the lowest; ties share it; an older file that records
    no selection is never best. A label never changes the value."""
    def item(run, filename, figure, epochs=4, *, metric="val_lp_accuracy", mode="max",
             top=True):
        return {**_item("demo", run=run, filename=filename).__dict__,
                "completed_epochs": epochs, "in_best_k": top,
                "validation": {"metric": metric, "value": figure},
                "selection": {"monitor": metric, "mode": mode}}
    run = "20261024-173909_a_c1d9cf"
    keys = [f"gatv2/{run}/{name}" for name in ("last.pt", "model-03-0.7000.pt",
                                               "model-02-0.9000.pt", "model-01-0.9000.pt")]
    base = dict(zip(keys, (item(run, "last.pt", 0.7, top=False),
                           item(run, "model-03-0.7000.pt", 0.7),
                           item(run, "model-02-0.9000.pt", 0.9, 3),
                           item(run, "model-01-0.9000.pt", 0.9, 2))))
    assert r.best_saves(base) == set(keys[2:])                          # a tie shares it
    chosen = ml.checkpoint_choices(base, keys)
    assert [label for label, _key in chosen] == [
        "Latest save · 4 epochs completed", "Top-k save · 4 epochs completed",
        "Best LP accuracy · 3 epochs completed", "Best LP accuracy · 2 epochs completed"]
    _option_rules([label for label, _key in chosen], chosen, keys)
    # A task model's: named by validation pooled MRR, never an LP figure's name.
    task = {key: {**value, "validation": {**value["validation"], "metric": "val_pooled_mrr"},
                  "selection": {"monitor": "val_pooled_mrr", "mode": "max"}}
            for key, value in base.items()}
    assert [label for label, _key in ml.checkpoint_choices(task, keys)][2:] == [
        "Best pooled MRR · 3 epochs completed", "Best pooled MRR · 2 epochs completed"]
    # A min-mode monitor: the lowest is best, whatever the file names say.
    low = {key: {**value, "selection": {"monitor": "val_lp_accuracy", "mode": "min"}}
           for key, value in base.items()}
    assert r.best_saves(low) == set(keys[:2])
    # An older file without the record, or a figure of another metric, is none.
    older = {key: {**value, "selection": None} for key, value in base.items()}
    assert r.best_saves(older) == set()
    other = {keys[2]: {**base[keys[2]], "validation": {"metric": "val_pooled_mrr",
                                                       "value": 0.99}},
             keys[3]: base[keys[3]]}
    assert r.best_saves(other) == {keys[3]}
    # Two runs are each their own: one best per run.
    second = "20261023-000000_b_aaaaaa"
    both = {**base, f"gatv2/{second}/last.pt": item(second, "last.pt", 0.1)}
    assert r.best_saves(both) == {*keys[2:], f"gatv2/{second}/last.pt"}


def test_the_chosen_checkpoints_details_say_what_its_option_does_not():
    """A summary list: the file, its stage, what it holds, what continuing does when
    its stage ended, its Trainer validation figure (named as the Trainer's),
    its model fingerprint (copyable) and its run's directory; its progress is
    its option's, not repeated. What its run's saves were ranked by is its
    record's selection, named with its direction, or not recorded."""
    item = {**_item("demo", run="20261024-163856_run_559817").__dict__, "completed_epochs": 11,
            "end": "finished", "validation": {"metric": "val_lp_accuracy", "value": 0.8123}}
    assert "Selection</dt><dd class=\"shep-v\">not recorded<" in tc.parent_details_html(item)
    item["selection"] = {"monitor": "val_lp_accuracy", "mode": "max"}
    html = tc.parent_details_html(item)
    assert ("Selection</dt><dd class=\"shep-v\">by validation LP accuracy (Trainer), "
            "higher is better<") in html
    for words in ("File", "last.pt", "Kind", "Base", "Holds", "training state", "Continuing",
                  "extends it by the Extra epochs you enter", "Validation",
                  "LP accuracy (Trainer) 0.8123", "Model fingerprint", "cccccccccccc",
                  'data-copy="' + "c" * 64, r.token_html("gatv2/20261024-163856_run_559817")):
        assert words in html, words
    # Never a test result: the figure says it is the Trainer's selection
    # metric on val, as every details list's Validation row does (B0c).
    assert "LP accuracy (Trainer) 0.8123 — selection metric on val, not an independent test" \
        in html
    assert "epochs completed" not in html
    assert "test" not in html.lower().replace("not an independent test", "")
    stopped = tc.parent_details_html({**item, "end": "stopped_early"})
    assert "not possible: it stopped early" in stopped
    child = tc.parent_details_html({**item, "learning_stage": "finetune", "task": "gene",
                                    "validation": None})
    assert "<dt class=\"shep-k\">Kind</dt><dd class=\"shep-v\">Gene<" in child
    assert "not recorded in this checkpoint" in child
    # A frozen-backbone child is named so (decision F1: `model_kind_text`),
    # never by its stage words alone.
    from tests.unit.test_webui_renderers import GRAPH_SIDE_FROZEN

    frozen = tc.parent_details_html({**item, "learning_stage": "finetune", "task": "disease",
                                     "weight_transfer": GRAPH_SIDE_FROZEN})
    assert ("<dt class=\"shep-k\">Kind</dt><dd class=\"shep-v\">Disease · frozen graph "
            "backbone<") in frozen
    weights = tc.parent_details_html(_item("demo", kind="weights").__dict__)
    assert ("weights only (cannot be continued or branched)" in weights
            and "Continuing" not in weights)
    # A branch is a new run whatever its parent's end: no "Continuing" row.
    assert "Continuing" not in tc.parent_details_html({**item, "end": "stopped_early"},
                                                      tc.BRANCH)
    unread = tc.parent_details_html({**_item("demo").__dict__, "problem": "ValueError: <b>x"})
    assert "Cannot be read" in unread and "&lt;b&gt;x" in unread
    assert '<span class="shep-st shep-st-warn">' in unread    # ▲ and its words, no amber box
    assert tc.parent_details_html(None) == ""


def test_the_device_help_says_auto_needs_cuda_as_the_trainer_does():
    """train_model.py refuses --device auto without CUDA (contract M3a-1a); the
    help said it fell back to the CPU, so the default could start a run the
    trainer refuses without the page saying why (the WebUI audit, 2026-10-25)."""
    for key in ("device", "continue_device"):
        text = tc.FIELD_HELP[key][1]
        assert "CUDA" in text and "refused" in text, key
        assert "otherwise CPU" not in text and "otherwise the CPU" not in text, key


def test_the_chart_help_leads_with_the_gestures_in_paragraphs():
    title, text = tc.TOPIC_HELP["training-charts"]
    assert text.startswith(tc.charts.GESTURES + "\n\n") and "\n- Wheel: the epoch axis" in text
    for key in ("manual_checkpoint", "checkpoint_dropdown", "continue_device", "run_name",
                "continue_run"):
        help_text = {**tc.FIELD_HELP, **tc.TOPIC_HELP}[key][1]
        assert "\n\n" in help_text, key                      # a lead, then the rest


def test_continue_has_its_own_device_which_its_check_and_start_use():
    demo, _ctx, by_id = _page()
    device, own = by_id["device"], by_id["continue_device"]
    for name in ("_on_check_continue", "_on_resume"):
        fn = next(f for f in demo.fns.values() if f.fn is getattr(tc, name))
        assert own in fn.inputs and device not in fn.inputs, name
    opened = next(f for f in demo.fns.values()
                  if (by_id["shep-train-continue"]._id, "click") in f.targets)
    copy = next(f for f in demo.fns.values() if f.trigger_after == opened._id)
    assert copy.fn is tc._continue_device and copy.inputs == [device] and copy.outputs == [own]
    assert [tc._continue_device(v) for v in ("cpu", "cuda", "auto", None)] == [
        "cpu", "cuda", "auto", "auto"]
    assert "continue_device" in tc.FIELD_HELP


def test_every_device_field_is_the_one_field_with_the_hosts_note(monkeypatch):
    """R-32 and NEW-training-finetune-1: Device defaulted to auto on Training,
    in the Continue drawer and on Fine-tune, and nothing at the field said
    that auto (and cuda) would be refused on a host with no CUDA device. Every
    Device field is now the one field (`device_field`), its info line the one
    note (`DEVICE_NOTE`) on such a host and none where CUDA is visible."""
    import torch

    from src.webui.components import finetune_page as fp

    def fields():
        with gr.Blocks() as demo:
            ctx = shell.standalone_context(demo)
            tc.create_training_tab(ctx)
            fp.create_finetune_page(ctx)
        by_id = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
        return [by_id[key] for key in ("device", "continue_device", "ft_device")]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert tc.DEVICE_NOTE == "No CUDA device here: auto and cuda are refused. Choose cpu."
    from tests.fixtures.review import copy_review

    copy_review("semicolons", "training_console.DEVICE_NOTE",  # the text brief's §2; copy review (LR1f)
                [tc.DEVICE_NOTE] if ";" in tc.DEVICE_NOTE else [])
    for field in fields():
        assert isinstance(field, gr.Radio) and field.label == "Device"
        assert [c[1] for c in field.choices] == ["auto", "cuda", "cpu"] and field.value == "auto"
        assert field.info == tc.DEVICE_NOTE, field.elem_id
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert all(not field.info for field in fields())
    # One note in the page's words: no command line flag.
    assert "--device" not in tc.DEVICE_NOTE


def test_the_drawer_says_the_check_is_optional_beside_a_normal_check_button():
    """R-48: the drawer said "Select a checkpoint, then click Check
    checkpoint." while a checkpoint was chosen and the start enabled (the
    start checks first), with Check checkpoint a small button that read as a
    chip, and the parent's dataset a filled green box. The prompt says the
    check is optional, beside the button in step 3's row (so they are in view
    together, NEW-training-finetune-2); the button is a normal secondary one;
    the dataset relation is one line of text."""
    _demo, _ctx, by_id = _page()
    check = by_id["shep-train-check"]
    assert check.size != "sm" and check.variant == "secondary"
    prompt = by_id["shep-train-check-prompt"]
    # DR-11: the step's prompt is the check row's full-width note, under the group of its
    # button (the shared bar rules), never a two-line column beside it.
    row = prompt.parent
    assert "shep-train-check-row" in row.elem_classes and "shep-bar" in row.elem_classes
    assert "shep-bar-note" in prompt.elem_classes and check.parent.parent is row
    said = tc.CHECK_PROMPTS[tc.CONTINUE]
    assert prompt.value == tc.check_prompt_html(tc.CONTINUE) and said in prompt.value
    assert said.startswith("Optional") and "The start checks first" in said
    assert "Select a checkpoint" not in "".join(tc.CHECK_PROMPTS.values()) + tc._CONTINUE_PROMPT
    # Branch: the check is how a setting is changed (its fields are shown by
    # a check only), so its prompt never says "Optional" (the T06 review).
    branch = tc.CHECK_PROMPTS[tc.BRANCH]
    assert "Optional" not in branch and "change a setting" in branch
    assert "keeps the parent’s settings" in branch
    mode, shown, *_cleared = tc._on_operation(tc.BRANCH, {})
    assert mode["operation"] == tc.BRANCH and shown == tc.check_prompt_html(tc.BRANCH)
    assert tc._on_operation(tc.CONTINUE, mode)[1] == tc.check_prompt_html(tc.CONTINUE)
    assert tc.check_prompt_html("<b>") == tc.check_prompt_html(tc.CONTINUE)
    ws = {"name": "demo", "row": {"name": "demo", "dataset_fingerprint": "a" * 64}, "listed": []}
    same = tc.compare_html({"chosen": True, "fingerprint": "a" * 64}, ws)
    assert same == ('<p class="shep-cmp-line">'
                    + r.status_mark("ok", "Same dataset as the run bar") + "</p>")
    unknown = tc.compare_html({"chosen": True, "fingerprint": None}, ws)
    assert unknown.startswith('<p class="shep-cmp-line"><span class="shep-st shep-st-neutral">')
    assert not _rules(tc.PAGE_CSS, "shep-cmp-ok") and not _rules(tc.PAGE_CSS, "shep-cmp-grey")


def test_with_the_drawer_open_the_run_bar_draws_no_action_and_the_drawer_one_closer():
    """R-49: while Continue… was open the run bar kept a disabled Start with
    "Start disabled: close Continue… to start a new run." and the line "Run a
    new one, continued from the checkpoint chosen in …", the drawer had two
    closers (its × and its footer's Cancel), and the rarely used "Manual
    path" took a radio row near its top. Now the run bar draws none of its
    actions and says no reason; the × is the one closer; the typed path is
    behind a link beside the list's note, which switches the source."""
    demo, _ctx, by_id = _page()
    hidden = [sel for sel, body in _rules(tc.PAGE_CSS, ".shep-rb-drawer")
              if "display: none" in body]
    assert any("#shep-train-start" in sel for sel in hidden)
    assert any("#shep-train-continue" in sel for sel in hidden)
    assert any("#shep-train-stop" in sel for sel in hidden)
    ws = {"row": {"name": "demo", "trainable": True, "dataset_fingerprint": "a" * 64}}
    assert _view(ws=ws, mode={"drawer": True, "parent": {}})["phrase"] == ""
    # One closer, its word drawn (it was a "×" over a 0 px wide button whose
    # word was drawn at 0 px).
    closers = [f for f in demo.fns.values() if f.fn is tc._on_continue_close]
    assert [f.targets for f in closers] == [[(by_id["shep-train-drawer-close"]._id, "click")]]
    assert by_id["shep-train-drawer-close"].value == "Close"
    (rule,) = [body for sel, body in _rules(tc.PAGE_CSS, ".shep-x-btn") if sel.endswith(".shep-x-btn")]
    assert "font-size: var(--shep-body-size)" in rule and "flex: none !important" in rule
    assert not _rules(tc.PAGE_CSS, ".shep-x-btn::before")
    # The source: a radio kept out of view, set by the link beside the note.
    source, link = by_id["continue_source"], by_id["shep-train-source-link"]
    assert source.visible == "hidden"
    assert link.parent is by_id["shep-train-parents-note"].parent
    assert link.value == tc.source_link_html(tc.CONTINUE_FROM_LIST)
    assert "Type a path instead ›" in link.value and 'data-act="source"' in link.value
    (wired,) = [f for f in demo.fns.values() if f.fn is tc._on_source_link]
    assert wired.inputs == [source] and wired.outputs == [source, link]
    assert wired.targets == [(link._id, "click")]

    class _Evt:
        def __init__(self, act):
            self._data = {"act": act}

    assert tc._on_source_link(tc.CONTINUE_FROM_LIST, _Evt("source")) == (
        tc.CONTINUE_FROM_PATH, tc.source_link_html(tc.CONTINUE_FROM_PATH))
    assert tc._on_source_link(tc.CONTINUE_FROM_PATH, _Evt("source"))[0] == tc.CONTINUE_FROM_LIST
    assert "Choose from the list instead ›" in tc.source_link_html(tc.CONTINUE_FROM_PATH)
    assert tc._on_source_link(tc.CONTINUE_FROM_LIST, _Evt("other")) == (gr.update(), gr.update())
    # Its text is the typed path's own help (the radio's went with it).
    assert "continue_source" not in tc.FIELD_HELP
    assert "only a checkpoint that list has" in tc.FIELD_HELP["manual_checkpoint"][1]


def test_a_failed_runs_output_tail_is_under_its_notices_one_details():
    """LR3a (LR-D7): a failed run's output tail is the technical part of its notice, its last
    lines under the notice's one "Details ›", kept as the reader left it while the notice names
    the same failed job (`renderers.keep_as`); no default of the page's own by the window."""
    html = tc._render_error_block("exit 1\n\n--- Last output ---\n" + "\n".join(
        f"line {i}" for i in range(20)), run="gatv2/r")
    details = html[html.index("<details"):]
    assert "line 19" in details and "line 7" not in html and "<details open" not in html
    assert "<pre" not in tc._render_error_block("exit 1")
    # With nothing under Details, the next step needs none (FAILED-NEXT-1, the review of LR3a).
    bare = tc._render_error_block("Process exited with code 1")
    assert "<details" not in bare and tc.FAILED_NEXT not in bare and tc.FAILED_AGAIN in bare
    assert tc.FAILED_NEXT in tc._render_error_block("exit 1. It printed more.", run="gatv2/r")
    # A message with its own next step and nothing of the run's to read (a process that
    # could not start, Codex's review of 768e217f, S7-R2): the step follows the lead in the
    # line; it was under a "Details ›" the line said held the run's output.
    own = tc._render_error_block("It did not start. Ask the administrator, then try again.")
    assert "<details" not in own and tc.FAILED_NEXT not in own and tc.FAILED_AGAIN not in own
    assert ('<span class="shep-nb-then">Ask the administrator, then try again.</span>'
            in own), own
    assert tc._BANNER_JS == r.TRIGGER_JS
    # Each failure's tail is its own disclosure: the notice names its failed job.
    assert 'data-keep="TRAIN-1"' in tc._render_error_block(
        "exit 1\n\n--- Last output ---\nonly", run="gatv2/r", job="TRAIN-1")


def _rules(css, needle):
    """The CSS rules whose selector names `needle`, as (selector, body)."""
    return [(sel.strip(), body) for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)
            if needle in sel]


def test_the_page_styles_hold_the_reviewed_layout():
    from src.webui.style import FIT, NARROW_ATTR, SHELL_CSS

    css = tc.PAGE_CSS
    # R-38: the run bar is one row at 1850 x 960 only without the build time beside the
    # fingerprint: it is the Details popover's (one click away, `details_html`), never cut.
    built = [(sel, b) for sel, b in _rules(css, "shep-ds-built") if "display: none" in b]
    assert built and all(".shep-rb-chip " in sel for sel, _b in built), built
    popover = tc.details_html({"row": {"name": "demo", "build": {
        "state": "recorded", "built_at": "2026-10-15T09:41:00Z"}}, "facts": None})
    assert "Built (UTC)" in popover and "2026-10-15 09:41" in popover
    # The selects: the shared field border (R-8: never a page's own, which was
    # #cdd2da at 1.52:1), the text clear of the chevron, grey while disabled.
    assert not any("border:" in b for _s, b in _rules(css, "#shep-train-dataset .wrap:has"))
    assert "body .gradio-container .wrap:has(> .wrap-inner)" in SHELL_CSS
    assert any("padding-right: 30px" in b for _s, b in _rules(css, "#checkpoint_dropdown input"))
    assert any("padding-right: 30px" in b for _s, b in _rules(css, "#continue_run input"))
    assert any("grey" in b for _s, b in _rules(css, "input:disabled"))
    # Disabled actions: neutral grey, full opacity.
    disabled = [b for _s, b in _rules(css, ".shep-rb-act, .shep-train-ft-start) > button:disabled")]
    assert disabled and "opacity: 1" in disabled[0] and "--shep-grey-50" in disabled[0]
    # The reason line's mark or tag keeps a column of its own beside its words, which start on
    # one edge and at the measure (the UI sweep: right-aligned and as wide as a column once).
    why = [b for s, b in _rules(css, ".shep-rb-why") if s == f"{tc._PAGE} .shep-rb-why"]
    assert any("display: grid" in b and "grid-template-columns: auto minmax(0, max-content)" in b
               and "text-align: start" in b and "var(--shep-measure)" in b for b in why), why
    assert "text-align: right" not in css and "justify-content: flex-end" not in css
    # No group of the run bar is flattened into another while it says a message (B-01: two
    # rows' items were the bar's own, `display: contents`, so messages became columns among
    # the controls): only the one-line form gives the groups' boxes way, and the render gives
    # the bar that form's class only while the facts are the identity and no phrase is drawn
    # (L8 §2.2).
    flat = [sel for sel, b in _rules(css, "") if "display: contents !important" in b]
    one_line = f"{tc._PAGE} #shep-train-runbar.{FIT}:not([{NARROW_ATTR}]) "
    assert flat and all(sel.startswith(one_line) for sel in flat), flat
    for view in (_view(), _view(access=_Access(False, "not_loopback")),
                 _view(ws={"row": None, "choices": []}),
                 _view(gpu={"text": "GPU job: x", "test": False})):
        assert view["one_line"] == (not view["phrase"] and "data-notice" not in view["facts"]
                                    and "shep-rb-cause" not in view["facts"]), view
    # A failed run's tail is under its notice's Details, never a region of its own (LR3a).
    from tests.unit.test_webui_shell import side

    assert not [b for _s, b in _rules(css, ".shep-train-tail") if "max-height" in b or "overflow:" in b]
    wide = side(css)
    assert "#shep-train-runview > #shep-train-charts { flex: 1 1 0 !important; min-height: 0 !important; overflow: hidden !important;" in wide
    # A failed run's banner takes height: the plots keep their minimum then too
    # (M5-3: one minimum per plot box replaced the charts' 240/370 px).
    assert "min-height: 370px" not in wide and "min-height: 240px" not in wide
    assert f".shep-chart-plot {{ min-height: {tc.PLOT_MIN_HEIGHT + tc.PLOT_AXIS_ROOM}px; }}" in wide



def test_the_continue_drawer_fits_and_says_the_plan_once():
    """M5-3: at 1920 x 1080 the drawer scrolled (821 px in 684) with Extra
    epochs off screen: an empty footer took room, the fields were looser than
    the parameters', and the check's headline repeated the plan line. (B1c:
    the footer holds the start beside its reason; an empty reason or notice
    takes no room in it.)"""
    assert ("#shep-train-drawer-why:not(:has(.shep-drawer-why)), "
            f"{tc._PAGE} #shep-train-drawer-notice:not(:has(.shep-nb, .html-container.pending)) "
            "{ display: none !important; }") in tc.PAGE_CSS
    # Its blocks as dense as its field row's measure says (D03: one token for
    # both), by the shared dense form (`style.py`'s `shep-form-dense`, the
    # parameters' and Fine-tune's form's too).
    from src.webui.style import SHELL_CSS

    _demo, _ctx, by_id = _page()
    for body in ("shep-train-drawer-bd", "shep-train-params-bd"):
        assert "shep-form-dense" in by_id[body].elem_classes, body
    assert ".shep-form-dense { --shep-field-pad-b: 4px; }" in SHELL_CSS
    assert (".shep-form-dense .block.padded { padding-top: var(--shep-field-pad-b) !important; "
            "padding-bottom: var(--shep-field-pad-b) !important; }") in SHELL_CSS
    assert "#shep-train-drawer-bd .block.padded" not in tc.PAGE_CSS     # no copy of its own
    assert "#shep-train-params-bd .form > .block" not in tc.PAGE_CSS
    preview = {"parent": "/w/demo/runs/gatv2/r/checkpoints/last.pt", "ok": True,
               "action": "Extend training by 30 epochs at a fixed rate of 1e-05 (epochs 151-180, "
                         "new target 180)", "sha256": "c" * 64, "inherited": {}}
    check = tc._check_html(preview, tc.CONTINUE_FROM_LIST)
    assert check.count("Extend training by 30 epochs") == 1
    assert r.status_mark("ok", "Checkpoint read: it can continue on this workspace.") in check


def test_the_drawers_refusals_lead_with_the_shared_status_mark():
    """Ops-wiring round B1c (B0c's leftover): the check's and the dataset
    comparison's heads drew a page glyph, "⚠", for what refuses the start.
    Each is the shared mark's ✕ of a refusal (`renderers.status_mark`, the
    skill's §6), its words beside it, tinted red; none is a page glyph."""
    import inspect

    refused = tc._check_html({"ok": False, "parent": "/w/x.pt", "reason": "no"},
                             tc.CONTINUE_FROM_PATH)
    assert r.status_mark("error", "Cannot continue.") in refused
    assert "shep-check-red" in refused
    branch = tc._check_html({"ok": False, "parent": "/w/x.pt", "reason": "no"},
                            tc.CONTINUE_FROM_PATH, operation=tc.BRANCH)
    assert r.status_mark("error", "Cannot branch.") in branch
    preview = {"parent": "/w/demo/runs/gatv2/r/checkpoints/last.pt", "ok": True,
               "action": "Resume the original training (1/2 done, 1 left)", "sha256": "c" * 64,
               "inherited": {}}
    differs = tc._check_html(preview, tc.CONTINUE_FROM_LIST, differs=True)
    assert r.status_mark("error", "Checkpoint read: it cannot continue on the current dataset.") \
        in differs
    ws = {"name": "demo", "row": {"name": "demo", "dataset_fingerprint": "a" * 64}, "listed": []}
    compare = tc.compare_html({"chosen": True, "fingerprint": "e" * 64}, ws)
    assert r.status_mark("error", "The parent’s dataset is not this workspace’s current one") \
        in compare and "shep-cmp-red" in compare
    assert "⚠" not in inspect.getsource(tc)
    assert "shep-cmp-amber" not in tc.PAGE_CSS and "shep-check-amber" not in tc.PAGE_CSS


def test_the_drawers_notice_is_a_refusal_with_the_shared_mark():
    """The B1c review: the drawer's footer notice, which says only refusals
    (the job runner's "The checkpoint changed since it was chosen…", "Not
    started: …", D8's), was amber text with no mark, the colour of a
    condition that does not block. It is the shared mark's ✕ of a refusal
    (`renderers.status_mark`, the skill's §6), its words beside it, red; no
    amber is drawn for it."""
    said = "Not started: the job runner refused it."
    notice = tc.notice_html(said, mark="error")
    # The shared notice's parts (LR3a): the refusal's ✕, its words red, announced.
    assert "shep-nb-error" in notice and "✕" in notice and 'role="alert"' in notice
    assert "shep-st-error" in notice and said in notice
    assert tc.notice_html("", mark="error") == ""
    rule = [b for sel, b in _rules(tc.PAGE_CSS, "#shep-train-drawer-notice")
            if sel == f"{tc._PAGE} #shep-train-drawer-notice"]
    assert rule and not any("amber" in body for body in rule)
    # D8's refusal of the start, should one reach it, is the same mark's.
    notice, *_rest = tc._on_resume(READ_ONLY, None, None, tc.BRANCH, {}, "", "cpu",
                                   tc.CONTINUE_FROM_LIST, None, "", None, None, {}, {}, [],
                                   *(None,) * len(tc.BRANCH_FIELDS))
    # In the shared notice's parts (LR2b), as every handler draws D8's refusal.
    assert notice == tc.refusal_html(tc.operator_access(READ_ONLY))


def test_extra_epochs_sits_above_every_check_result():
    """M5-3: on the first Check of a finished parent and when the parent's
    dataset differs, Extra epochs fell below the fold at 1920 x 1080 (under the
    result). It is beside Check checkpoint now, before the comparison and the
    result, and the drawer is denser (fits at 1920 x 1080 and 1920 x 940 in
    every result, measured in a browser)."""
    _demo, _ctx, by_id = _page()

    def row_of(block):
        while block is not None and "shep-train-check-row" not in (block.elem_classes or []):
            block = block.parent
        return block

    row = row_of(by_id["extend_epochs"])
    assert row is not None and row_of(by_id["shep-train-check"]) is row
    # The parent's dataset under its details (R-48), then step 3's row, then
    # the check's answer.
    body = by_id["shep-train-drawer-bd"].children
    assert body.index(by_id["shep-train-parent-details"]) < body.index(
        by_id["shep-train-compare"]) < body.index(row) < body.index(by_id["continue_preview"])
    from tests.unit.test_webui_shell import side

    wide = side(tc.PAGE_CSS).replace(f"{tc._PAGE} ", "")
    assert ("#continue_operation, #continue_device { display: flex "
            "!important;") in wide
    assert "#checkpoint_dropdown .container { display: flex;" not in wide   # labels above
    assert "#shep-train-drawer-ft { padding: 8px 16px !important; }" in wide
    # When the datasets differ, the comparison says the start refuses; the
    # check does not add its general line, and a rate is never split.
    preview = {"parent": "/w/demo/runs/gatv2/r/checkpoints/last.pt", "ok": True,
               "action": "Extend training by 10 epochs at a fixed rate of 3e-05 (epochs 9-18, "
                         "new target 18)", "sha256": "c" * 64, "inherited": {}}
    differs = tc._check_html(preview, tc.CONTINUE_FROM_LIST, differs=True)
    assert "The start checks again" not in differs
    assert '<span class="shep-nowrap">3e-05</span>' in differs
    assert "The start checks again" in tc._check_html(preview, tc.CONTINUE_FROM_LIST)


def test_the_details_popover_holds_the_manifest_digests():
    """M5-3: at 460 px the second column's digests ended 2 px past the card's
    inner edge (1920 and 1536, both modes)."""
    assert tc.DETAILS_POPOVER_WIDTH >= 480
    assert f"width: min({tc.DETAILS_POPOVER_WIDTH}px, calc(100vw - 48px));" in tc.PAGE_CSS


def test_the_details_popover_is_drawn_over_the_parameter_labels():
    """M5-3 review: at 1280 x 720 and 1080 x 1920 the labels "Learning Rate",
    "Batch Size", "Device" and "Seed" (Gradio's z-index 40) were drawn on the
    popover, which sits in the chip (z-index 20). The chip is never narrower
    than its widest part (D08: stacked at 960 and 1440 px wide its box shrank
    to 242 px under the 292 px fingerprint line, whose Copy and ⓘ ran past it,
    so the ⓘ's bubble, placed beside the box, covered the ⓘ). L8 §2: the chip
    is the run bar's facts slot, under the inputs as wide as they are (in the
    one-line form its own width); that every part of the identity stays
    inside it is measured where it is drawn, in the run bar's browser test
    (`test_the_run_bar_is_inputs_and_actions_over_facts_and_state_at_the_owner_windows_and_the_floor`)."""
    assert tc.CHIP_Z_INDEX > 40
    assert f"#shep-train-chip {{ position: relative; z-index: {tc.CHIP_Z_INDEX}; }}" in tc.PAGE_CSS


def test_the_drawers_start_sits_in_its_footer_beside_its_reason():
    """Ops-wiring round B1c (the skill's §9: a refusal beside what it
    disables): Continue Training, or Start branch, and Cancel sat in the run
    bar above the drawer, the drawer saying "Continue Training, in the run
    bar above, is disabled: …", and the run bar's reason said two sentences
    (M5-3 broke them between their word groups). Now they are the drawer's
    footer, under its body, with the start's reason and its last notice; the
    run bar says one sentence, why its own Start waits."""
    _demo, _ctx, by_id = _page()
    footer = by_id["shep-train-drawer-ft"]
    # R-49: one closer, the × in the drawer's header; no Cancel beside the start. The
    # footer is a bar (the UI sweep): the step and the start, one group, then the start's
    # reason and its notice, each a row of its own under them, never beside the button.
    group, *notes = footer.children
    assert "shep-grp" in group.elem_classes and "shep-bar" in footer.elem_classes
    assert [child.elem_id for child in group.children] == ["shep-train-step-start",
                                                           "shep-train-resume"]
    assert [child.elem_id for child in notes] == ["shep-train-drawer-why",
                                                  "shep-train-drawer-notice"]
    assert all("shep-bar-note" in child.elem_classes for child in notes)
    drawer = by_id["shep-train-drawer"]
    assert drawer.children.index(by_id["shep-train-drawer-bd"]) < drawer.children.index(footer)
    runbar = by_id["shep-train-runbar"]

    def inside(block, parent):
        while block is not None:
            if block is parent:
                return True
            block = getattr(block, "parent", None)
        return False

    assert not inside(by_id["shep-train-resume"], runbar)
    assert "shep-train-cancel" not in by_id
    assert "shep-drawer-only" not in tc.PAGE_CSS
    ws = {"row": {"name": "demo", "trainable": True, "dataset_fingerprint": "a" * 64}}
    refused = _view(ws=ws, mode={"drawer": True, "parent": {"chosen": True, "refused": True}})
    assert refused["phrase"] == ""
    assert (f"<span>{r.need_words('the check says this checkpoint cannot be continued')}"
            "</span>") in refused["drawer_reason"]


def test_the_plots_keep_a_usable_minimum_and_the_resources_line_its_own_row():
    """M5-3: at 1536 x 760 the plots were 70 to 100 px tall; each plot box keeps
    room for a plot area of PLOT_MIN_HEIGHT px. The GB10 WebUI recheck: the
    resources line, kept over the scrolling plots (sticky), hid the last axis
    and its label. The run view is now three rows, and only the plots' body
    scrolls when their minimum does not fit: the header and the resources
    line are rows of their own, the chart toolbar a row of its own above the
    body (B1b: it was sticky over the top row's titles and plots once
    scrolled), nothing is drawn over an axis, and no drawn chart's axis label
    is hidden to make room (an empty chart's goes with its plot: BACKLOG 69).
    The floor was raised from 140 with the room B1b took back (measured in a
    browser: all four plots and their axes in view at 1850 x 960). A run view
    too short for one row of plots (`RUN_VIEW_ONE_ROW`, a container query on
    the page row's own height: 288 px at 1280 x 600, where the body was 106 px
    and a focused plot's centre sat under the resources line) scrolls as a
    whole instead, its plots and the resources line in flow, nothing sticky."""
    assert tc.PLOT_MIN_HEIGHT >= 170
    from tests.unit.test_webui_shell import side

    css = tc.PAGE_CSS
    wide = side(css)
    plot_box = tc.PLOT_MIN_HEIGHT + tc.PLOT_AXIS_ROOM
    assert f"#shep-train-charts .shep-chart-plot {{ min-height: {plot_box}px; }}" in wide
    assert "#shep-train-charts .shep-charts-grid { grid-auto-rows: minmax(min-content, 1fr); }" in wide
    # Only !important beats the inline "overflow: visible" Gradio writes on the block.
    assert ("#shep-train-runview > #shep-train-charts { flex: 1 1 0 !important; min-height: 0 "
            "!important; overflow: hidden !important;") in wide
    assert "#shep-train-runview > #resource_display { flex: none !important; }" in wide
    assert "position: sticky; bottom" not in css and "#shep-train-runview { overflow-y" not in wide
    assert "#shep-train-page { container: shep-train-page / size; }" in wide
    short = css.split(f"@container shep-train-page (max-height: {tc.RUN_VIEW_ONE_ROW}px) {{", 1)[1].split("\n}", 1)[0]
    assert "#shep-train-runview { overflow-y: auto !important; }" in short
    assert "#shep-train-runview > #shep-train-charts { flex: 1 0 auto !important; }" in short
    assert "#shep-train-charts .shep-charts-body { flex: none; overflow-y: visible; }" in short
    assert "sticky" not in short and tc.RUN_VIEW_ONE_ROW >= tc.PLOT_MIN_HEIGHT + tc.PLOT_AXIS_ROOM
    assert "#shep-train-charts .shep-charts-bar { flex: none; min-height: 34px; padding-bottom: 4px; }" in wide
    assert ("#shep-train-charts .shep-charts-body { flex: 1 1 0; min-height: 0; overflow-y: auto; }"
            in wide)
    assert not [b for _s, b in _rules(css, "shep-charts-bar") if "sticky" in b]
    # The boxes inside the row take its height, the cards keep their content's minimum, and
    # the grid its rows' (so the epoch label under it is never under a row: R-54).
    assert "#shep-train-charts .shep-charts { min-height: 0; }" in wide
    assert "#shep-train-charts .shep-charts-grid { min-height: min-content; }" in wide
    assert "#shep-train-charts .shep-chart { min-height: auto; }" in wide
    hidden = [sel for sel, b in _rules(css, "shep-chart-empty") if "display: none" in b]
    assert hidden == [".shep-chart-empty .shep-chart-plot"], hidden
    _demo, _ctx, by_id = _page()
    # Drawn again by each render: kept as the reader left them (T08-flow-2),
    # by the keeper every dashboard HTML runs first (`shell.plain_html`).
    assert by_id["shep-train-run-head"].js_on_load == r.KEEP_OPEN_JS + tc._POPOVER_JS
    assert by_id["shep-train-chip"].js_on_load == r.KEEP_OPEN_JS + tc._POPOVER_JS
    assert r.KEEP_OPEN_JS not in tc._POPOVER_JS
    assert "--shep-rv-top-h" not in css


#: The run view header's and the chip's "Details ›" popovers across the
#: redraws a running job makes (the test below): a popover opened with a
#: click, the server's next drawing pushed with no
#: pointer or key of the reader's (an element's `click()`, which sends no
#: pointer event, as the poll's render sends none), read after each drawing.
_POPOVER_REDRAW_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const base = process.argv[2];
  const browser = await chromium.launch();
  const out = {};
  for (const [w, h] of [[1850, 960], [1440, 1600]]) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h },
                                                   deviceScaleFactor: 1 })).newPage();
    // The page's State keeps its heartbeat stream open: wait for what is drawn.
    await page.goto(base, { waitUntil: 'load' });
    await page.waitForSelector('#shep-train-run-head [data-act="details"]');
    await page.waitForSelector('#shep-train-chip [data-act="details"]');
    const read = (id) => page.evaluate((id) => {
      const el = document.querySelector('#' + id);
      const button = el.querySelector('[data-act="details"]');
      const pop = button && el.querySelector('#' + button.getAttribute('aria-controls'));
      const f = document.activeElement;
      return { open: !!pop && !pop.hidden && button.getAttribute('aria-expanded') === 'true',
               shown: !!pop && pop.checkVisibility(),
               focus: f && f !== document.body
                 ? (f.closest('[id]') || f).id + ' ' + (f.getAttribute('data-act') || f.className)
                 : 'body',
               sameFocus: !!window.__focus && f === window.__focus,
               text: el.innerText.replace(/\s+/g, ' ').slice(0, 160) };
    }, id);
    const mark = () => page.evaluate(() => { window.__focus = document.activeElement; });
    // The server's next drawing of both: its step number in the header moves.
    const stepNow = () => page.evaluate(() =>
      document.querySelector('#shep-train-run-head').textContent.match(/step (\d+)/)[1]);
    const push = async (button = '#step') => {
      const before = await stepNow();
      await page.evaluate((b) => document.querySelector(b).click(), button);
      await page.waitForFunction((n) => document.querySelector('#shep-train-run-head')
        .textContent.match(/step (\d+)/)[1] !== n, before, { timeout: 20000 });
    };
    const size = {};
    for (const id of ['shep-train-run-head', 'shep-train-chip']) {
      const seen = {};
      const details = '#' + id + ' [data-act="details"]';
      await page.click(details);
      await page.waitForFunction((d) => document.querySelector(d)
        .getAttribute('aria-expanded') === 'true', details);
      await mark();
      seen.opened = await read(id);
      await push(); seen.redrawn = await read(id);
      await push(); seen.again = await read(id);
      await page.keyboard.press('Escape');
      seen.escaped = await read(id);
      await mark(); await push(); seen.afterEscape = await read(id);
      // Opened, then closed by a click outside it; a drawing leaves it closed.
      await page.click(details);
      await page.mouse.click(Math.floor(w / 2), h - 8);
      seen.outside = await read(id);
      await push(); seen.afterOutside = await read(id);
      // Closed with Escape (focus on its button), then a click on the page
      // itself, nothing focusable: focus is the page's, and the drawings
      // that follow (the chip's lead coming and going) leave it there, so
      // Space opens nothing.
      await page.click(details);
      await page.keyboard.press('Escape');
      await page.mouse.click(Math.floor(w / 2), h - 8);
      seen.leftForPage = await read(id);
      seen.pageRedrawn = [];
      for (let i = 0; i < 2; i++) { await push(); seen.pageRedrawn.push(await read(id)); }
      await page.keyboard.press('Space');
      seen.space = await read(id);
      size[id] = seen;
    }
    // Another run viewed and another dataset: the popover is drawn closed.
    await page.click('#shep-train-run-head [data-act="details"]');
    await push('#other');
    size.otherRun = await read('shep-train-run-head');
    out[w + 'x' + h] = size;
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_details_popovers_stay_as_the_reader_left_them_across_redraws(tmp_path):
    """T08-flow-2: the run view header's "Run details" closed by itself 0.5-1.5 s
    after it was opened while a job ran, when the header was drawn again
    ("dataset recorded at the first checkpoint" became "same dataset as the
    run bar"), and the chip's dataset details closed in the drawing that said
    "Completed": Gradio 6.30 draws ``gr.HTML`` again in place and sets each
    element's attributes to the new HTML's, which draws each popover closed,
    and the popover's open state was kept in those attributes only. In a real
    browser (skipped without Node and Playwright), at 1850 x 960 and
    1440 x 1600, both with the page's own ``js_on_load`` and drawn by their
    own renderers, the server pushing each next drawing as a running job's
    render does (the header's relation and state words, the chip's "in use
    by the running job" coming and going): a popover the reader opened stays
    open through each drawing with the focus where it was (its × , where its
    open put it); closed with Escape or a click outside it, it stays closed
    through the next; and a header drawn for another run draws it closed.
    Fails on e0e4237, whose popovers were closed by the first drawing. Focus
    on a popover's button that a drawing replaces stays on it; focus the
    reader gave the page (Escape, then a click on nothing focusable) stays
    the page's through the next drawings, so Space opens nothing (the review
    of 8b75d85: the keeper put focus back on the chip's button, kept from
    before the click)."""
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    _demo, _ctx, by_id = _page()
    fingerprint = "ab12" * 16
    ws = {"name": "demo", "digits": 12, "facts": None,
          "row": {"name": "demo", "dataset_fingerprint": fingerprint, "trainable": True}}
    other_ws = {**ws, "name": "other", "row": {**ws["row"], "name": "other"}}
    run = {"label": "probe-run", "path": "/nowhere/runs/probe-run"}
    first = {"step": 0, "run": run, "ws": ws}

    def drawn(shown):
        # Even steps: the job running, its dataset first not yet recorded;
        # odd ones: the job ended, its dataset the run bar's.
        n = shown["step"]
        running = n % 2 == 0
        snapshot = None if n == 0 else {"dataset_fingerprint": fingerprint}
        words = (f"Running · epoch {n + 1} of 40 · step {n}" if running
                 else f"Finished · {n + 1} of 40 epochs completed · step {n}")
        head = tc.run_head_html(shown["run"], shown["ws"], operator=True, snapshot=snapshot,
                                live=running, state=tc._state(words),
                                relation="the running job" if running else "the last job")
        return tc.chip_html(shown["ws"], in_use=running), head

    def step(shown):
        shown = {**shown, "step": shown["step"] + 1}
        return (*drawn(shown), shown)

    def other(shown):
        return step({**shown, "ws": other_ws,
                     "run": {"label": "another-run", "path": "/nowhere/runs/another-run"}})

    with gr.Blocks() as page:
        shown = gr.State(first)
        chip = shell.plain_html(drawn(first)[0], elem_id="shep-train-chip",
                                js_on_load=tc._POPOVER_JS)
        head = shell.plain_html(drawn(first)[1], elem_id="shep-train-run-head",
                                js_on_load=tc._POPOVER_JS)
        gr.Button("Step", elem_id="step").click(step, inputs=[shown], outputs=[chip, head, shown])
        gr.Button("Other", elem_id="other").click(other, inputs=[shown],
                                                  outputs=[chip, head, shown])
    with served(page) as base:
        seen = run_node(_POPOVER_REDRAW_JS, tmp_path, base[:-len("gradio_api")])
    for size, popovers in seen.items():
        for name in ("shep-train-run-head", "shep-train-chip"):
            got = popovers[name]
            opened = got["opened"]
            assert opened["open"] and opened["shown"] and opened["focus"].endswith(" close"), \
                (size, name, got)
            for after in ("redrawn", "again"):
                assert got[after]["open"] and got[after]["shown"], (size, name, after, got)
                assert got[after]["focus"] == opened["focus"], (size, name, after, got)
            assert got["opened"]["text"] != got["redrawn"]["text"], (size, name, got)
            assert not got["escaped"]["open"] and got["escaped"]["focus"].endswith(" details")
            # Its button drawn again under the reader's focus keeps that focus:
            # the chip's is drawn anew there (its lead went), so the keeper
            # put focus back on the new one.
            assert got["afterEscape"]["focus"] == got["escaped"]["focus"], (size, name, got)
            if name == "shep-train-chip":
                assert not got["afterEscape"]["sameFocus"], (size, name, got)
            for closed in ("afterEscape", "outside", "afterOutside"):
                assert not got[closed]["open"] and not got[closed]["shown"], \
                    (size, name, closed, got)
            # Focus the reader gave the page stays the page's through the
            # drawings (review of 8b75d85: the keeper put it back on the
            # chip's button, and Space then opened its popover).
            assert got["leftForPage"]["focus"] == "body", (size, name, got)
            for after in (*got["pageRedrawn"], got["space"]):
                assert after["focus"] == "body" and not after["open"], (size, name, got)
        assert not popovers["otherRun"]["open"], (size, popovers["otherRun"])


#: The Training page as the service mounts it: four settings typed, so the
#: "Set by you" line names three and counts one, with its "Details ›"; the
#: Details opened by the reader; a fifth setting typed (the reader's own act
#: draws the line again); then the Details closed by the reader and one more
#: edit. What the line says and whether its Details is open after each.
_SETBY_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 }, deviceScaleFactor: 1 })).newPage();
  await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
  await page.click('#shep-tab-research-button', { timeout: 60000 });
  await page.waitForSelector('#num_epochs input', { state: 'visible', timeout: 60000 });
  const line = '#shep-train-setby';
  const says = (words) => page.waitForFunction(([s, w]) => document.querySelector(s).innerText.includes(w),
                                               [line, words], { timeout: 30000 });
  const type = async (id, value) => {
    await page.locator(`#${id} input`).click();
    await page.keyboard.press('Control+A');
    await page.keyboard.type(value);
  };
  const read = async () => page.evaluate((s) => {
    const d = document.querySelector(`${s} details`);
    return { open: d ? d.open : null, text: document.querySelector(s).innerText.split('\n')[0] };
  }, line);
  const out = {};
  await type('num_epochs', '5');
  await type('learning_rate', '0.001');
  await type('batch_size', '256');
  await type('seed', '3');
  await says('and 1 more');
  await page.click(`${line} details > summary`);
  out.opened = await read();
  await type('split_seed', '4');
  await says('and 2 more');
  out.redrawn = await read();
  await page.click(`${line} details > summary`);
  out.closed = await read();
  await type('num_epochs', '7');
  await says('Epochs 7');
  out.again = await read();
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_details_the_reader_opened_stays_open_when_their_own_edit_draws_it_again(tmp_path):
    """The verification of fcc3dea: the disclosure keeper (T08-flow-2) was
    wired only to regions a poll or a render draws again, so a region the
    reader's own act draws again closed what the reader had opened: the
    "Set by you" line's Details, opened, closed under the next field the
    operator set. Every dashboard HTML now runs the one keeper
    (`shell.plain_html`): opened, it stays open across that edit; closed by
    the reader, it stays closed across the next."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_SETBY_JS, tmp_path, base[:-len("gradio_api")])
    assert seen["opened"]["open"] is True, seen
    assert seen["redrawn"]["text"].endswith("and 2 more"), seen
    assert seen["redrawn"]["open"] is True, seen
    assert seen["closed"]["open"] is False, seen
    assert "Epochs 7" in seen["again"]["text"] and seen["again"]["open"] is False, seen


#: The Training page for an operator: at each window, once the page shows
#: what the second argument's selector names and the page's requests are
#: answered and its boxes hold still, the run bar's content box, its controls
#: (the Dataset select's box, Run name's box, Start and Continue…), the facts
#: slot, the job's state and the actions' group, a cause's notice (its lead's
#: line boxes and its "Details ›"), every text of the run bar beside a
#: control, the phrase beside the actions, the charts' empty sentence (its
#: box and the part of it its clipping ancestors leave drawn), the notices
#: drawn, the page's scroll width, and what `document.elementFromPoint` finds
#: at the centre of each run bar control (a screenshot of each window where a
#: third argument names its path's start).
_RUNBAR_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await chromium.launch();
  const out = {};
  for (const [w, h] of [[1850, 960], [1550, 830], [1366, 768], [1280, 720], [1080, 1920]]) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1 })).newPage();
    await page.addInitScript(QUEUE_JS);
    await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
    await page.click('#shep-tab-research-button', { timeout: 60000 });
    await page.waitForFunction((sel) => {
      const msg = document.querySelector('#shep-train-charts .shep-charts-msg');
      return document.querySelector(sel) && msg && !/loading/i.test(msg.textContent) && window.__shepQueue.idle();
    }, process.argv[3], { timeout: 60000 });
    await page.evaluate(async () => {
      let last = null;
      for (let i = 0; i < 60; i++) {
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        const now = JSON.stringify(document.querySelector('#shep-train-runbar').getBoundingClientRect());
        if (now === last) { return; }
        last = now;
      }
    });
    if (process.argv[4]) { await page.screenshot({ path: `${process.argv[4]}_${w}x${h}.png` }); }
    out[`${w}x${h}`] = await page.evaluate(() => {
      const box = (r) => [Math.round(r.left), Math.round(r.top), Math.round(r.right), Math.round(r.bottom)];
      const shown = (el) => { const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0 && getComputedStyle(el).visibility !== 'hidden'; };
      const at = (sel) => { const e = document.querySelector(sel); return e && shown(e) ? box(e.getBoundingClientRect()) : null; };
      const bar = document.querySelector('#shep-train-runbar'), cs = getComputedStyle(bar), b = bar.getBoundingClientRect();
      const inner = [Math.round(b.left + parseFloat(cs.borderLeftWidth) + parseFloat(cs.paddingLeft)), Math.round(b.top),
                     Math.round(b.right - parseFloat(cs.borderRightWidth) - parseFloat(cs.paddingRight)), Math.round(b.bottom)];
      // A control: a button, a text box, a select's box (its input is the box's); not a ⓘ, a
      // Copy or a link in a sentence.
      const controlsOf = (root) => [...root.querySelectorAll('button, input:not([type=hidden]), .wrap:has(> .wrap-inner)')]
        .filter((c) => shown(c) && !c.matches('.shep-i, .shep-copy, .shep-link, .shep-why, .shep-nb-go') && !(c.matches('input') && c.closest('.wrap:has(> .wrap-inner)')));
      const groups = [...bar.querySelectorAll('.shep-rb-data, .shep-rb-name, .shep-rb-act')].filter(shown).map((g) => controlsOf(g).map((c) => box(c.getBoundingClientRect())));
      const actions = [...document.querySelectorAll('.shep-rb-act > button')].filter(shown).map((c) => box(c.getBoundingClientRect()));
      // The notice's lead, line by line, and its "Details ›".
      const lead = document.querySelector('#shep-train-chip .shep-nb-line .shep-nb-text');
      let leadLines = [];
      if (lead && shown(lead)) {
        const range = document.createRange(); range.selectNodeContents(lead);
        const rows = {};
        for (const q of [...range.getClientRects()].filter((x) => x.width > 0.5 && x.height > 0.5)) {
          const key = Math.round((q.top + q.bottom) / 2 / 4);
          const r = rows[key] || (rows[key] = [q.left, q.top, q.right, q.bottom]);
          r[0] = Math.min(r[0], q.left); r[1] = Math.min(r[1], q.top); r[2] = Math.max(r[2], q.right); r[3] = Math.max(r[3], q.bottom);
        }
        leadLines = Object.values(rows).sort((p, q) => p[1] - q[1]).map((r) => r.map(Math.round));
      }
      // Every text of 30 or more characters in the run bar beside one of its controls (over
      // half the control's height level with it, left or right of it), but the dataset's
      // identity, the phrase beside the actions and the job's state, which belong beside them.
      const controls = controlsOf(bar);
      const beside = [];
      const walker = document.createTreeWalker(bar, NodeFilter.SHOW_TEXT);
      for (let n = walker.nextNode(); n; n = walker.nextNode()) {
        const el = n.parentElement;
        if (n.textContent.trim().length < 30 || !el || !shown(el) || el.closest('#shep-train-chip, #shep-train-why, #shep-train-pill')) { continue; }
        const range = document.createRange(); range.selectNodeContents(n);
        for (const r of [...range.getClientRects()].filter((q) => q.width > 0.5)) {
          for (const c of controls) {
            const q = c.getBoundingClientRect(), over = Math.min(q.bottom, r.bottom) - Math.max(q.top, r.top);
            if (over > 0.5 * q.height && (q.right <= r.left + 2 || q.left >= r.right - 2)) {
              beside.push(`${n.textContent.trim().slice(0, 50)} beside ${c.id || c.className.toString().slice(0, 30)}`);
            }
          }
        }
      }
      const msg = document.querySelector('#shep-train-charts .shep-charts-msg');
      let seen = null, whole = null;
      if (msg && shown(msg)) {
        const r = msg.getBoundingClientRect();
        let L = r.left, T = r.top, R = r.right, B = r.bottom;
        for (let a = msg.parentElement; a && a !== document.body; a = a.parentElement) {
          const s = getComputedStyle(a);
          if (s.overflowX !== 'visible' || s.overflowY !== 'visible') {
            const q = a.getBoundingClientRect();
            L = Math.max(L, q.left); T = Math.max(T, q.top); R = Math.min(R, q.right); B = Math.min(B, q.bottom);
          }
        }
        whole = box(r); seen = [Math.round(L), Math.round(T), Math.round(R), Math.round(B)];
      }
      const hit = controls.map((el) => {
        el.scrollIntoView({ block: 'center' });
        const r = el.getBoundingClientRect(), at2 = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
        return { el: el.id || el.className.toString().slice(0, 30), hit: el === at2 || el.contains(at2) };
      });
      window.scrollTo(0, 0);
      // The identity's parts past the facts slot's box (D08: the fingerprint's Copy and ⓘ ran
      // past a box narrower than their line): each text line and button drawn in it.
      const chip = document.querySelector('#shep-train-chip');
      const partsOut = [];
      if (chip && shown(chip)) {
        const c = chip.getBoundingClientRect();
        const parts = [...chip.querySelectorAll('button')].filter(shown).map((e) => e.getBoundingClientRect());
        const texts = document.createTreeWalker(chip, NodeFilter.SHOW_TEXT);
        for (let n = texts.nextNode(); n; n = texts.nextNode()) {
          if (!n.textContent.trim() || !n.parentElement || !shown(n.parentElement)) { continue; }
          const range = document.createRange(); range.selectNodeContents(n);
          parts.push(...[...range.getClientRects()].filter((q) => q.width > 0.5));
        }
        partsOut.push(...parts.filter((q) => q.left < c.left - 1 || q.right > c.right + 1).map(box));
      }
      const why = document.querySelector('#shep-train-why');
      // The bar of the two groups: its content box and the gap between its groups.
      const rb = document.querySelector('.shep-rb-bar'), rs = getComputedStyle(rb), rr = rb.getBoundingClientRect();
      const room = rr.width - parseFloat(rs.paddingLeft) - parseFloat(rs.paddingRight);
      return { bar: inner, groups, actions, act: at('.shep-rb-act'), partsOut, set: at('.shep-rb-set'),
        room, between: parseFloat(rs.columnGap) || 0,
        dataset: at('#shep-train-dataset .wrap:has(> .wrap-inner)'), name: at('#run_name input'),
        nameLabel: at('#run_name span[id^="shep-lbl-"]'), nameHelp: at('#run_name .shep-i'),
        start: at('#shep-train-start'), cont: at('#shep-train-continue'), facts: at('#shep-train-chip'),
        state: at('#shep-train-pill .shep-pill'), details: at('#shep-train-chip .shep-nb-more > summary'), leadLines,
        why: why && shown(why) ? why.innerText.trim() : null, beside,
        msg: msg && shown(msg) ? { text: msg.textContent.trim(), whole, seen } : null,
        notices: [...document.querySelectorAll('[data-notice]')].filter(shown).map((e) => e.getAttribute('data-notice')),
        also: [...document.querySelectorAll('[data-notice-also]')].filter(shown).map((e) => e.getAttribute('data-notice-also')),
        startBy: (document.querySelector('#shep-train-start') || {}).getAttribute('aria-describedby'),
        covered: hit.filter((c) => !c.hit), scroll: document.documentElement.scrollWidth, width: window.innerWidth,
        layout: document.documentElement.getAttribute('data-shep-layout') };
    });
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""

#: A workspace's name as an operator may give one: a single word wider than
#: a phone's run bar (the review of 5033d29 on fd313af).
LONG_NAME = "hospital_a_rare_disease_cohort_2026_11_16_reimport_v3"

#: What each case waits for (`_RUNBAR_JS`'s second argument): the cause's
#: notice in the facts slot at first use, the dataset's identity with a
#: dataset chosen, the identity's own "not trainable" fact for a workspace
#: that cannot be trained.
_RUNBAR_SHOWN = {"first_use": '#shep-train-chip [data-notice="workspaces_root"]',
                 "configured": "#shep-train-chip .shep-fpv",
                 "long_name": "#shep-train-chip .shep-ds-marks"}


def _band(*boxes):
    """Whether one horizontal band crosses every box (the lowest top above the
    highest bottom): the boxes stand on one line, whatever their heights."""
    return max(b[1] for b in boxes) < min(b[3] for b in boxes)


@pytest.mark.parametrize("case", ["first_use", "configured", "long_name"])
def test_the_run_bar_is_inputs_and_actions_over_facts_and_state_at_the_owner_windows_and_the_floor(
        case, built, monkeypatch, tmp_path):
    """The owner's C and SW-LK5 of 2026-11-24 (L8 §2.6). At first use the run
    bar drew one cause in three places (the notice on its first line with its
    "Details ›" alone on a second, "Needs a workspaces folder" beside Start,
    the job's state on a third line under the fields); with a dataset chosen
    at 1550 x 830 the job's state stood alone at the bar's left on a line of
    its own, and at 1280 x 720 Run name sat 388 px from the actions. Now the
    bar is two groups: the inputs over the facts slot (the identity or the
    one cause), the actions over the job's state.

    For an operator at first use (no workspaces folder), with a dataset and
    no run yet, and with a workspace of a long name that cannot be trained,
    at the owner's 1850 x 960, 1550 x 830, 1366 x 768, the display floor's
    1280 x 720 and a portrait 1080 x 1920 (stacked), measured relative to
    what is drawn: with a dataset chosen at 1850 x 960 the bar is one line
    (R-38: every control, the identity and the state on one band); at first
    use and at the narrower landscape windows it is two lines, the controls
    on the first and the facts and the state on the second, under them; the
    job's state starts on the actions' edge, under them; the actions stand
    on the inputs' line wherever the inputs, the gap and the actions fit it
    (the run group moves whole under the set group only where they do not:
    RB-WRAP-1, the review of LR3a); the facts start on the
    bar's edge, under Dataset; at first use the cause is the one notice in
    the facts slot (the GPU lock's merged into it), its "Details ›" in its
    lead's last line box, and Start described by its phrase after the actions
    (checkpoint A's answers, 2026-12-09); every group holds its controls on one line, every control
    inside the bar's padding and the first thing at its centre; every part of
    the facts (each text line and button) inside the slot's box; no long text
    of the bar beside a control but the identity, the phrase and the state;
    the charts' empty sentence drawn whole, in its own words; and the page
    never scrolls sideways."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    if case == "first_use":
        monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
        sentence = tc.NO_RUN_TO_SHOW
    elif case == "configured":
        shutil.copytree(built[0], tmp_path / "root" / "demo")
        monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "root"))
        sentence = tc.NO_RUN_YET
    else:
        (tmp_path / "root" / LONG_NAME).mkdir(parents=True)
        monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "root"))
        sentence = tc.NO_RUN_YET
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_RUNBAR_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], _RUNBAR_SHOWN[case])
    assert set(seen) == {"1850x960", "1550x830", "1366x768", "1280x720", "1080x1920"}, seen
    for size, drawn in seen.items():
        left, _top, right, _bottom = drawn["bar"]
        where = (case, size, drawn)
        for parts in drawn["groups"]:
            assert not parts or _band(*parts), (parts, where)
        controls = [p for parts in drawn["groups"] for p in parts]
        assert all(c[0] >= left - 1 and c[2] <= right + 1 for c in controls), where
        actions, act, state, facts = drawn["actions"], drawn["act"], drawn["state"], drawn["facts"]
        label, helps, name, dataset = (drawn["nameLabel"], drawn["nameHelp"], drawn["name"],
                                       drawn["dataset"])
        if label and helps and _band(dataset, label) and label[0] >= dataset[2]:
            # Run name's label and ⓘ beside the Dataset select stand nearer their own box than that
            # select (proximity: else the label reads as the field's before it; LR3a, the groups'
            # shared gaps).
            assert label[0] - dataset[2] > name[0] - helps[2], where
        assert len(actions) >= 2 and _band(*actions), where
        fields = drawn["set"]
        if fields and (fields[2] - fields[0]) + drawn["between"] + (
                actions[-1][2] - actions[0][0]) <= drawn["room"]:
            # Where the inputs, the gap and the actions' own width fit the bar's line, the actions
            # stand on the inputs' line: a note under them never takes the line's room
            # (RB-WRAP-1, the review of LR3a: at 1280 x 720 the state note's one line, 510 px
            # for 197 px of buttons, moved Start and Continue… to a third row).
            assert _band(dataset, drawn["start"]), where
        row = [drawn["dataset"], drawn["name"], drawn["start"], drawn["cont"]]
        one_line = _band(*row, facts, state)
        # How many lines the bar takes, and whether the facts and the state share one, are
        # visual review (LR3a; R-38's one-line form, the owner's screenshots): the relations hold
        # in every arrangement.
        if not one_line:
            # The job's state on the actions' edge, under them; the facts slot under Dataset,
            # from the bar's edge.
            assert abs(state[0] - act[0]) <= 1 and state[1] >= max(a[3] for a in actions) - 1, where
            assert abs(facts[0] - left) <= 1 and facts[1] >= drawn["dataset"][3] - 1, where
        if case == "first_use":
            assert drawn["notices"] == ["workspaces_root"] and drawn["also"] == ["gpu_lock"], where
            last = drawn["leadLines"][-1]
            details = drawn["details"]
            assert details and min(last[3], details[3]) - max(last[1], details[1]) \
                > 0.5 * (details[3] - details[1]) and details[0] >= last[0], where
            # After the actions, once for both, the notice's phrase (checkpoint A's question 1, the
            # owner's (b) of 2026-12-09: the notice before them in the bar was not next to them).
            assert drawn["why"] and "Needs a workspaces folder" in drawn["why"], where
            assert "shep-why-shep-train-start" in (drawn["startBy"] or ""), where
        else:
            assert drawn["why"] is None and drawn["notices"] == [], where
        assert drawn["beside"] == [] and drawn["partsOut"] == [], where
        msg = drawn["msg"]
        assert msg is not None and msg["text"] == sentence, where
        assert msg["whole"][3] > msg["whole"][1] and msg["seen"] == msg["whole"], where
        assert drawn["covered"] == [], where
        assert drawn["scroll"] <= drawn["width"], where


#: A reader's earlier choice of how the Parameters start (⚙ Settings › Display, `display`),
#: put in a test's browser as their earlier visit left it: saved in ``localStorage`` by an init
#: script before the page loads (``save(page, choice)``: nothing saved for an empty choice).
_SAVE_JS = r"""
const save = (page, choice) => (choice ? page.addInitScript(([key, value]) => {
  try { window.localStorage.setItem(key, value); } catch (e) { /* storage blocked */ }
}, [__KEY__, choice]) : Promise.resolve());
""".replace("__KEY__", json.dumps(display.PARAMS_KEY))


#: Training for an operator, opened afresh at each window (``[w, h]``), with the
#: Parameters choice of ``process.argv[4]`` saved (none: the default), once every
#: face of the page's fonts is loaded (as a reader who opens Training after the
#: dashboard has loaded has them; ``process.argv[5]``: the font files answered that
#: many ms late, a slow host): from the
#: click on Research (Training is its default page) each frame that draws
#: Training's panels is read after its rendering (in a task posted from the
#: frame's callback: what the frame painted, not a state that a callback later
#: in the same frame, the shell's layout pass among them, changes before the
#: paint), and kept where it differs from the reading before (``frames``: each
#: with its time in ms after the first): the arrangement, the parameters' fold
#: button (its ``aria-expanded`` and words, or ``none`` where it is not drawn),
#: whether the body is drawn, the run view's top below the page's panels' top
#: less the "Set by you" line's row (its own line or beside Reset, the shell's
#: layout pass's mark), and, for the record, the run view's top in the document,
#: the panels' top (under the run bar) and that row's height; then whether the
#: run view is visible. Read until the page's requests are answered, its
#: boxes hold still for 30 frames (``settled``: false if they never did, within
#: 10 s) and 1.5 s more with no input; ``charts``: the run view's plot cards
#: drawn then.
_SHOWN_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
__SAVE_JS__
(async () => {
  const browser = await chromium.launch();
  const out = {};
  for (const [w, h] of JSON.parse(process.argv[3])) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1 })).newPage();
    await page.addInitScript(QUEUE_JS);
    await save(page, process.argv[4] || '');
    const late = Number(process.argv[5] || 0);
    if (late) {
      await page.route('**/static/fonts/**', async (route) => {
        await new Promise((r) => setTimeout(r, late));
        try { await route.continue(); } catch (e) { /* the page has gone */ }
      });
    }
    await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('#shep-tab-research-button', { timeout: 60000 });
    // A face that arrives after Training's first frame redraws its text from the fallback
    // (`font-display: swap`), a line box a pixel taller or shorter: IBM Plex Sans 600 under
    // the fields' labels moved the run view 2 px at 1100 x 1050, which is not a fold.
    await page.evaluate(() => Promise.allSettled([...document.fonts].map((face) => face.load())));
    await page.evaluate(() => {
      const frames = window.__trainFrames = [], after = new MessageChannel();
      after.port1.onmessage = () => {
        const panels = document.getElementById('shep-train-page');
        if (!panels || !panels.getClientRects().length) { return; }
        const b = document.querySelector('.shep-train-fold'), body = document.getElementById('shep-train-params-bd');
        const top = (el) => Math.round(el.getBoundingClientRect().top + scrollY);
        const view = document.getElementById('shep-train-runview');
        const line = document.querySelector('#shep-train-params-bd .shep-train-setby-row');
        const lineHeight = line ? Math.round(line.getBoundingClientRect().height) : 0;
        const now = [document.documentElement.getAttribute('data-shep-layout'),
                     b && b.getClientRects().length ? `${b.getAttribute('aria-expanded')} ${b.textContent.trim()}` : 'none',
                     body.getClientRects().length > 0, top(view) - top(panels) - lineHeight, top(view),
                     top(panels), lineHeight, getComputedStyle(view).visibility].join('|');
        const t = performance.now();
        if (!frames.length) { window.__trainFirst = t; }
        if (!frames.length || frames[frames.length - 1][0] !== now) {
          frames.push([now, Math.round(t - window.__trainFirst)]);
        }
      };
      const tick = () => {
        after.port2.postMessage(0);
        if (!window.__trainDone) { requestAnimationFrame(tick); }
      };
      requestAnimationFrame(tick);
    });
    // A click with no pointer moved: nothing is hovered while the page is read.
    await page.$eval('#shep-tab-research-button', (el) => el.click());
    await page.waitForFunction(() => {
      const msg = document.querySelector('#shep-train-charts .shep-charts-msg, #shep-train-charts .shep-chart');
      return msg && window.__shepQueue.idle() && document.fonts.status === 'loaded';
    }, null, { timeout: 60000 });
    const settled = await page.evaluate(async () => {
      const sign = () => [document.scrollingElement.scrollHeight,
                          Math.round(document.getElementById('shep-train-page').getBoundingClientRect().bottom),
                          document.querySelector('.shep-train-fold').getAttribute('aria-expanded'),
                          getComputedStyle(document.getElementById('shep-train-runview')).visibility].join(':');
      let last = null, still = 0;
      const t0 = performance.now();
      while (performance.now() - t0 < 10000) {
        await new Promise((r) => requestAnimationFrame(r));
        const now = sign();
        still = now === last ? still + 1 : 0;
        last = now;
        if (still >= 30) { return true; }
      }
      return false;
    });
    await page.waitForTimeout(1500);
    out[`${w}x${h}`] = await page.evaluate((settled) => {
      window.__trainDone = true;
      return { settled, frames: window.__trainFrames,
               charts: document.querySelectorAll('#shep-train-runview .shep-chart').length };
    }, settled);
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
""".replace("__SAVE_JS__", _SAVE_JS)

#: The stacked windows of the owner's D9 (2026-11-25): portrait, the D11 examples, a small one
#: and the owner's 1850 x 960 at 150 % (1233 x 640); and a side-by-side one, the owner's window.
_STACKED = [[1080, 1920], [1100, 1050], [1050, 1100], [900, 950], [1233, 640]]
_SIDE = [[1850, 960]]


def _with_a_run(built, tmp_path, monkeypatch):
    """The demo workspace under a workspaces folder, with one base run whose log draws
    the run view's charts (the configured service as the reader has it day to day)."""
    shutil.copytree(built[0], tmp_path / "root" / "demo")
    run = tmp_path / "root" / "demo" / "runs" / "gatv2" / "20261018-142000_run_d41f8b"
    (run / "logs").mkdir(parents=True)
    (run / "checkpoints").mkdir()
    (run / "logs" / "train_20261018_142000.json").write_text(json.dumps(_metrics(6)))
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "root"))


def _first_frames(case, built, monkeypatch, tmp_path, choice="", sizes=None, late_fonts=0):
    """`_SHOWN_JS` at every stacked window and the owner's side-by-side one (or `sizes`), for an
    operator at first use or with a run's charts, the Parameters choice `choice` saved (none:
    the default), the font files answered `late_fonts` ms late (none: as served); each
    window's reading by ``"<w>x<h>"``, each frame split into its fields."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    if case == "first_use":
        monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
    else:
        _with_a_run(built, tmp_path, monkeypatch)
    sizes = sizes or [*_STACKED, *_SIDE]
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_SHOWN_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], json.dumps(sizes), choice, str(late_fonts),
                        timeout=600)
    assert set(seen) == {f"{w}x{h}" for w, h in sizes}, seen
    for drawn in seen.values():
        drawn["states"] = [now.split("|") for now, _ms in drawn["frames"]]
    return seen


@pytest.mark.parametrize("case", ["first_use", "configured"])
def test_stacked_the_parameters_are_shown_from_trainings_first_frame_and_never_fold_by_themselves(
        case, built, monkeypatch, tmp_path):
    """The owner's D9 of 2026-11-25: in every stacked window (portrait, or
    landscape too narrow for Training's two panels side by side) the
    Parameters body is shown by default and the page never folds or opens it
    by itself; the page scrolls. It replaced the fold by the room (the D9 of
    2026-11-24: shown unless folding brought more of the run view's charts
    into the first screen, `FOLD_JS`), which at c14e5b8 drew the body folded
    on Training's first frames and opened it 0.6 to 2.4 s later, the run view
    jumping 416 px (the final check's F2, the fold review's R1), at first use
    at each of these windows and with a run's charts at 1080 x 1920, and kept
    it folded with a run's charts at 1100 x 1050, 1050 x 1100, 900 x 950 and
    1233 x 640. Now, at first use and with a run's charts, from Training's
    first painted frame until the page has held still for 1.5 s: the body is
    drawn, the button reads "Hide" (``aria-expanded="true"``), and the run
    view's place in the page's panels never moves; side by side (the owner's
    1850 x 960) no fold button is drawn and the body is shown, as before.
    Since the owner's revision of the same day this is the Shown choice of
    ⚙ Settings › Display, the default: here nothing is saved in the browser,
    and the run view is visible in every frame."""
    seen = _first_frames(case, built, monkeypatch, tmp_path)
    for w, h in [*_STACKED, *_SIDE]:
        drawn = seen[f"{w}x{h}"]
        where = (case, w, h, drawn)
        assert drawn["settled"], where
        assert (drawn["charts"] > 0) is (case == "configured"), where
        states = drawn["states"]
        assert states and drawn["frames"][0][1] == 0, where
        arrangement = "stack" if [w, h] in _STACKED else "side"
        # Every frame from Training's first: the arrangement, the button (stacked "Hide",
        # side by side none) and the body drawn.
        assert {tuple(s[:3]) for s in states} == {
            (arrangement, "true Hide" if arrangement == "stack" else "none", "true")}, where
        # The run view's place in the page's panels never moves: nothing above it opens or
        # folds. (The "Set by you" line's own-line mark and the run bar above the panels are
        # the shell's layout pass's, which can mark a page a frame or more after it is first
        # painted; they move the run view as they did before D9, and are read apart.)
        assert len({s[3] for s in states}) == 1, where
        assert {s[7] for s in states} == {"visible"}, where


def test_stacked_a_font_that_arrives_late_is_not_read_as_a_move_of_the_run_view(
        built, monkeypatch, tmp_path):
    """The first-frame readings (`_SHOWN_JS`) start once the page's fonts are in. At 4b76af9
    the Shown test above failed now and then at first use at 1100 x 1050 on a loaded
    machine (in the full suite, and in a file run beside two other browser runs): the run
    view's place moved 2 px (405 to 407) about 115 ms after Training's first frame. Not a
    fold: IBM Plex Sans 600 had not arrived when Training was first painted, so the fields'
    labels were drawn in the fallback (``font-display: swap``), and when the face came each
    of the two rows of fields above the run view was a pixel taller. Here the font files
    are answered 3 s late (a slow host), which at 4b76af9 moved the run view 2 px in every
    run; now Training is opened once every face is loaded, and from its first frame the
    body is shown and the run view's place holds."""
    seen = _first_frames("first_use", built, monkeypatch, tmp_path, sizes=[[1100, 1050]],
                         late_fonts=3000)
    drawn = seen["1100x1050"]
    states = drawn["states"]
    assert drawn["settled"] and states and drawn["frames"][0][1] == 0, drawn
    assert {(*s[:3], s[7]) for s in states} == {("stack", "true Hide", "true", "visible")}, drawn
    assert len({s[3] for s in states}) == 1, drawn


@pytest.mark.parametrize("case", ["first_use", "configured"])
def test_stacked_a_saved_folded_choice_draws_the_parameters_folded_from_trainings_first_frame(
        case, built, monkeypatch, tmp_path):
    """The owner's revision of D9 (2026-11-25): each reader chooses in ⚙ Settings › Display
    how the Parameters start. **Folded**: built folded, never opened by the page. With
    Folded saved in the browser, at first use and with a run's charts, at every stacked
    window from Training's first painted frame until the page has held still for 1.5 s:
    the button reads "Show" (``aria-expanded="false"``), the body is not drawn, the run view
    is visible and its place in the page's panels never moves; side by side no fold button
    is drawn and the body is shown. At bb258d1 (no choice: shown) every stacked frame drew
    the body and "Hide"."""
    seen = _first_frames(case, built, monkeypatch, tmp_path, display.FOLDED)
    for w, h in [*_STACKED, *_SIDE]:
        drawn = seen[f"{w}x{h}"]
        where = (case, w, h, drawn)
        assert drawn["settled"], where
        assert (drawn["charts"] > 0) is (case == "configured"), where
        states = drawn["states"]
        assert states and drawn["frames"][0][1] == 0, where
        want = (("stack", "false Show", "false", "visible") if [w, h] in _STACKED
                else ("side", "none", "true", "visible"))
        assert {(*s[:3], s[7]) for s in states} == {want}, where
        assert len({s[3] for s in states}) == 1, where


@pytest.mark.parametrize("case", ["first_use", "configured"])
def test_stacked_the_automatic_choice_holds_the_run_view_in_its_place_until_the_fold_decides(
        case, built, monkeypatch, tmp_path):
    """The owner's revision of D9 (2026-11-25): **Automatic** is c14e5b8's fold by the room
    (shown unless folding brings more of the run view's charts into the first screen,
    decided after the page's first answers), with the owner's F2 choice (c): until it has
    decided, the run view is kept invisible in its place, then shown in its final place, so
    nothing jumps (at c14e5b8 the body opened 0.6 to 2.4 s after Training appeared, the run
    view moving 416 px down where it was already seen). With Automatic saved, at first use
    and with a run's charts, at every stacked window: Training's first painted frame draws
    the body folded ("Show") and the run view invisible; the run view stays invisible until
    the fold has decided (before `training_console.HOLD_MOST_MS`), and from its first
    visible frame on nothing changes: the button, the body and the run view's place in the
    page's panels. The decision is c14e5b8's: shown at first use (no chart to bring up),
    with a run's charts shown at 1080 x 1920 and folded at 1100 x 1050, 1050 x 1100,
    900 x 950 and 1233 x 640. Side by side nothing is held: no fold button, the body and the
    run view shown in every frame. At bb258d1 (no choice) the first frame drew the body
    shown and the run view visible."""
    seen = _first_frames(case, built, monkeypatch, tmp_path, display.AUTO)
    for w, h in [*_STACKED, *_SIDE]:
        drawn = seen[f"{w}x{h}"]
        where = (case, w, h, drawn)
        assert drawn["settled"], where
        assert (drawn["charts"] > 0) is (case == "configured"), where
        states, frames = drawn["states"], drawn["frames"]
        assert states and frames[0][1] == 0, where
        if [w, h] in _SIDE:
            assert {(*s[:3], s[7]) for s in states} == {("side", "none", "true", "visible")}, where
            assert len({s[3] for s in states}) == 1, where
            continue
        assert (*states[0][:3], states[0][7]) == ("stack", "false Show", "false", "hidden"), where
        seen_at = next(i for i, s in enumerate(states) if s[7] == "visible")
        assert frames[seen_at][1] < tc.HOLD_MOST_MS, where
        # Once seen, the run view stays where it is, and so do the button and the body.
        assert len({(s[1], s[2], s[3], s[7]) for s in states[seen_at:]}) == 1, where
        opened = case == "first_use" or [w, h] == [1080, 1920]
        assert states[-1][1:3] == (["true Hide", "true"] if opened else ["false Show", "false"]), where


#: Training stacked, for an operator, under the Automatic choice (saved in the browser): at
#: each window, the parameters' fold (``aria-expanded``) at every frame from the click on
#: Research until the page holds still (``loaded``: the states it went through, in order),
#: then, once the page's requests are answered and its boxes hold still (``settled``: false
#: if they never did), the fold (the button's ``aria-expanded`` and words, the body drawn or
#: not), the page's end, the window's height, the run view's plot cards and how much of them
#: (their union's height) lies in the first screen with the body drawn folded and with it
#: drawn shown and laid out by the shell's layout pass (``ShepShell.layOut``; for the
#: measure alone, put back at once). Then, at the first window, the reader opens "More
#: training settings" and "Model" in the body, folds the body ("Hide"), the shell's timers
#: run for 12 s, the reader opens Datasets and Training again, and the fold is read again.
#: With a fifth argument, a list of window heights: a fresh page opened at the first
#: window's width and the first height, then made each height after it with the width kept
#: (the window's height alone), read at each. (c14e5b8's test of the fold by the room, its
#: choice now saved.)
_ROOM_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
__SAVE_JS__
(async () => {
  const browser = await chromium.launch();
  const out = {};
  const read = (page) => page.evaluate(() => {
    const b = document.querySelector('.shep-train-fold'), body = document.getElementById('shep-train-params-bd');
    const se = document.scrollingElement, was = b.getAttribute('aria-expanded');
    const lay = () => { if (window.ShepShell && window.ShepShell.layOut) { window.ShepShell.layOut(); } };
    const cards = () => document.querySelectorAll('#shep-train-runview .shep-chart');
    const seen = () => {
      let top = Infinity, bottom = -Infinity;
      for (const c of cards()) {
        const r = c.getBoundingClientRect();
        if (r.height > 0) { top = Math.min(top, r.top + scrollY); bottom = Math.max(bottom, r.bottom + scrollY); }
      }
      return bottom > top ? Math.round(Math.max(0, Math.min(bottom, innerHeight) - Math.max(top, 0))) : 0;
    };
    b.setAttribute('aria-expanded', 'false');
    const chartsFolded = seen();
    b.setAttribute('aria-expanded', 'true');
    lay();
    const chartsShown = seen();
    b.setAttribute('aria-expanded', was);
    lay();
    return { layout: document.documentElement.getAttribute('data-shep-layout'), expanded: b.getAttribute('aria-expanded'),
             words: b.textContent.trim(), shown: body.getClientRects().length > 0, end: se.scrollHeight,
             height: innerHeight, charts: cards().length, chartsFolded, chartsShown,
             visible: getComputedStyle(document.getElementById('shep-train-runview')).visibility === 'visible',
             more: !!document.querySelector('#shep-train-more > button.label-wrap.open, #shep-train-model > button.label-wrap.open') };
  });
  // Held still: the page's end, its panels' end and the fold the same over 30 frames in a row
  // (a page's load chain can grow it a moment after its requests are answered, and the fold
  // follows), within 10 s.
  const settle = (page) => page.evaluate(async () => {
    const sign = () => [document.scrollingElement.scrollHeight,
                        Math.round(document.getElementById('shep-train-page').getBoundingClientRect().bottom),
                        document.querySelector('.shep-train-fold').getAttribute('aria-expanded')].join(':');
    let last = null, still = 0;
    const t0 = performance.now();
    while (performance.now() - t0 < 10000) {
      await new Promise((r) => requestAnimationFrame(r));
      const now = sign();
      still = now === last ? still + 1 : 0;
      last = now;
      if (still >= 30) { return true; }
    }
    return false;
  });
  // Opens the dashboard at w x h and Training, its fold read at every frame from the click until
  // it holds still.
  const open = async (w, h) => {
    const page = await (await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1 })).newPage();
    await page.addInitScript(QUEUE_JS);
    await save(page, process.argv[4]);
    await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('#shep-tab-research-button', { timeout: 60000 });
    await page.evaluate(() => {
      window.__foldSeen = [];
      const tick = () => {
        const b = document.querySelector('.shep-train-fold'), seen = window.__foldSeen;
        const now = b && b.getClientRects().length ? b.getAttribute('aria-expanded') : null;
        if (now !== null && seen[seen.length - 1] !== now) { seen.push(now); }
        if (!window.__foldDone) { requestAnimationFrame(tick); }
      };
      requestAnimationFrame(tick);
    });
    await page.click('#shep-tab-research-button', { timeout: 60000 });
    await page.waitForFunction(() => {
      const msg = document.querySelector('#shep-train-charts .shep-charts-msg, #shep-train-charts .shep-chart');
      return msg && window.__shepQueue.idle() && document.fonts.status === 'loaded';
    }, null, { timeout: 60000 });
    const settled = await settle(page);
    const loaded = await page.evaluate(() => { window.__foldDone = true; return window.__foldSeen; });
    return { page, settled, loaded };
  };
  const sizes = JSON.parse(process.argv[3]);
  for (const [w, h] of sizes) {
    const { page, settled, loaded } = await open(w, h);
    out[`${w}x${h}`] = { ...(await read(page)), settled, loaded };
    if (w === sizes[0][0] && h === sizes[0][1]) {
      await page.click('#shep-train-more > button.label-wrap');
      await page.click('#shep-train-model > button.label-wrap');
      await settle(page);
      out.opened = await read(page);
      await page.click('.shep-train-fold');
      out.folded = await read(page);
      await page.waitForTimeout(12000);
      await page.click('#shep-page-datasets-button');
      await page.waitForTimeout(1500);
      await page.click('#shep-page-training-button');
      await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
      await settle(page);
      out.after = await read(page);
    }
    await page.close();
  }
  if (process.argv[5]) {
    const heights = JSON.parse(process.argv[5]), w = sizes[0][0];
    const { page } = await open(w, heights[0]);
    out.heights = [];
    for (const h of heights) {
      await page.setViewportSize({ width: w, height: h });
      const settled = await settle(page);
      out.heights.push({ ...(await read(page)), settled });
    }
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
""".replace("__SAVE_JS__", _SAVE_JS)


@pytest.mark.parametrize("case", ["first_use", "configured", "with_run"])
def test_stacked_the_automatic_choice_shows_unless_folding_brings_more_charts_and_a_users_fold_holds(
        case, built, monkeypatch, tmp_path):
    """c14e5b8's test of the fold by the room (the owner's D9 of 2026-11-24, L8 §4 D9),
    kept for the Automatic choice of ⚙ Settings › Display (the owner's revision of D9,
    2026-11-25: the automatic fold kept, each reader choosing their default), saved here in
    the browser. Stacked, the body started folded at every window, so a portrait 1080 x 1920
    showed its run bar and title and 1222 px (first use) or 705 px (configured) of nothing
    under the page. Under Automatic, while the reader has not used "Show" / "Hide", the body
    is shown unless folding it brings more of the run view's charts (its plot cards) into the
    first screen than showing it leaves there (measured with the body drawn folded and drawn
    shown and laid out, `FOLD_JS`), never by a window size; only the main parameters ("More
    training settings" and "Model" stay closed). The L8 LOOK5's L8-3 and its review (R2): at
    first use the body was folded at 1100 x 1050 with a third of the window blank under the
    page, and, once the measure read the page's panels, again at 1100 x 1040: with no chart
    to bring up, folding gains nothing, so the body is shown at first use and with a dataset
    that has no run, at any height; with a run's charts it is shown at 1080 x 1920 (they fit
    under it) and folded at 900 x 950 and both of the owner's D11 examples. The review's R1:
    configured, the body was shown on the page as first drawn (no chart yet) and folded
    1.2 s later when the charts came, the run view jumping 416 px: the fold waits for the
    page's first answers, and from the click on Research until the page holds still it never
    goes from shown to folded (with a run at the D11 examples it is never drawn shown). The
    review's R3: a window made taller or shorter without a change of width kept the decision
    of the height before; with a run, the window's height alone folds and shows it again. A
    fold the reader made holds through the shell's timers and a page switch (no timer, poll
    or redraw reopens it), and so does the body the reader works in: opening "More training
    settings" in it at 1080 x 1920 grew the page past the window, and the measure folded the
    body under the reader (the help test's Tab walk lost Mixed precision). Each decision is
    read with the run view visible (F2's hold over). At bb258d1 (no automatic fold) the body
    was shown at 900 x 950 and both D11 examples with a run's charts, and at 1080 x 1000 by
    a change of height."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    d11 = [[1100, 1050], [1050, 1100]]
    heights = None
    if case == "first_use":
        monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
        sizes = [[1080, 1920], *d11, [1100, 1040]]
    else:
        shutil.copytree(built[0], tmp_path / "root" / "demo")
        monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "root"))
        sizes = [[1080, 1920], [900, 950]]
    if case == "with_run":
        run = tmp_path / "root" / "demo" / "runs" / "gatv2" / "20261018-142000_run_d41f8b"
        (run / "logs").mkdir(parents=True)
        (run / "checkpoints").mkdir()
        (run / "logs" / "train_20261018_142000.json").write_text(json.dumps(_metrics(6)))
        sizes = [*sizes, *d11]
        heights = [1920, 1000, 1920]
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_ROOM_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], json.dumps(sizes), display.AUTO,
                        *([json.dumps(heights)] if heights else []), timeout=600)
    for w, h in sizes:
        drawn = seen[f"{w}x{h}"]
        where = (case, w, h, drawn)
        assert drawn["settled"] and drawn["visible"], where
        assert drawn["layout"] == "stack" and drawn["more"] is False, where
        # Shown unless folding brings more of the charts into the first screen.
        assert drawn["shown"] == (drawn["chartsFolded"] <= drawn["chartsShown"]), where
        assert drawn["shown"] == (drawn["expanded"] == "true"), where
        assert drawn["words"] == ("Hide" if drawn["shown"] else "Show"), where
        # R1: on the way in, never shown and then folded with no input.
        assert "true,false" not in ",".join(drawn["loaded"]), where
    portrait = seen["1080x1920"]
    assert portrait["shown"] and portrait["end"] <= portrait["height"], portrait
    if case == "with_run":
        assert all(seen[f"{w}x{h}"]["charts"] > 0 for w, h in sizes), seen
        for w, h in [[900, 950], *d11]:
            drawn = seen[f"{w}x{h}"]
            assert not drawn["shown"] and drawn["loaded"] == ["false"], (w, h, drawn)
        # R3: the window's height alone decides it again.
        assert [(x["settled"], x["shown"]) for x in seen["heights"]] == [
            (True, True), (True, False), (True, True)], seen["heights"]
    else:
        # R2: no chart to bring up, so the body is shown at every height (L8-3 at first use).
        assert all(seen[f"{w}x{h}"]["charts"] == 0 and seen[f"{w}x{h}"]["shown"]
                   for w, h in sizes), seen
    # The reader works in the body: it stays shown, though the page now ends past the window.
    opened = seen["opened"]
    assert opened["more"] and opened["end"] > opened["height"], opened
    assert opened["shown"] and opened["expanded"] == "true" and opened["words"] == "Hide", opened
    # The reader's fold holds through 12 s of the shell's timers and a page switch.
    assert seen["folded"]["shown"] is False and seen["folded"]["words"] == "Show", seen
    assert seen["after"]["shown"] is False and seen["after"]["expanded"] == "false", seen


#: Training for an operator at ``process.argv[3]`` (``[w, h]``) under the Automatic choice
#: (saved), its page's first answers never coming: once the dashboard is loaded and idle,
#: no event the page sends to the queue is ever answered (``queue/join``: the opening's own
#: requests among them). From the click on Research, each painted frame of Training's
#: panels (as `_SHOWN_JS` reads them): the button, the body drawn, the run view's
#: visibility and its place in the page's panels, with their times; read for
#: ``process.argv[5]`` ms and 3 s more; then whether the page's panels were ever marked as
#: answered. With ``process.argv[6]``, the answers come late instead: each event the page
#: sends to the queue then is answered that many ms after it was sent (a slow host), and the
#: frames are read until the page is marked as answered, its charts drawn, and 3 s more.
_UNANSWERED_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
__SAVE_JS__
(async () => {
  const browser = await chromium.launch();
  const [w, h] = JSON.parse(process.argv[3]);
  const page = await (await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1 })).newPage();
  await page.addInitScript(QUEUE_JS);
  await save(page, process.argv[4]);
  await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#shep-tab-research-button', { timeout: 60000 });
  await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
  const late = process.argv[6] ? Number(process.argv[6]) : null;
  if (late === null) {
    // Never answered (a refused request reads as a lost connection, and Gradio loads the page again).
    await page.route('**/queue/join**', () => { /* the page waits */ });
  } else {
    await page.route('**/queue/join**', async (route) => {
      await new Promise((r) => setTimeout(r, late));
      try { await route.continue(); } catch (e) { /* the page has gone */ }
    });
  }
  await page.evaluate(() => {
    const frames = window.__trainFrames = [], after = new MessageChannel();
    after.port1.onmessage = () => {
      const panels = document.getElementById('shep-train-page');
      if (!panels || !panels.getClientRects().length) { return; }
      const b = document.querySelector('.shep-train-fold'), body = document.getElementById('shep-train-params-bd');
      const view = document.getElementById('shep-train-runview');
      const now = [b && b.getClientRects().length ? `${b.getAttribute('aria-expanded')} ${b.textContent.trim()}` : 'none',
                   body.getClientRects().length > 0, getComputedStyle(view).visibility,
                   Math.round(view.getBoundingClientRect().top - panels.getBoundingClientRect().top)].join('|');
      const t = performance.now();
      if (!frames.length) { window.__trainFirst = t; }
      if (!frames.length || frames[frames.length - 1][0] !== now) {
        frames.push([now, Math.round(t - window.__trainFirst)]);
      }
    };
    const tick = () => { after.port2.postMessage(0); if (!window.__trainDone) { requestAnimationFrame(tick); } };
    requestAnimationFrame(tick);
  });
  await page.$eval('#shep-tab-research-button', (el) => el.click());
  if (late === null) {
    await page.waitForTimeout(Number(process.argv[5]) + 3000);
  } else {
    await page.waitForFunction(() => document.getElementById('shep-train-page').hasAttribute('data-shep-answered')
                               && document.querySelector('#shep-train-charts .shep-chart'), null, { timeout: 90000 });
    await page.waitForTimeout(3000);
  }
  const out = await page.evaluate(() => {
    window.__trainDone = true;
    return { frames: window.__trainFrames,
             answered: document.getElementById('shep-train-page').hasAttribute('data-shep-answered') };
  });
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
""".replace("__SAVE_JS__", _SAVE_JS)


def test_the_automatic_choice_shows_the_run_view_anyway_when_the_first_answers_never_come(
        built, monkeypatch, tmp_path):
    """The owner's F2 choice (c), for the Automatic choice (2026-11-25): the run view is kept
    invisible in its place until the fold has decided, with a fallback: if the decision has
    not come within a few seconds (the page's first answers never arrive, or an error), the
    run view is shown anyway (`training_console.HOLD_MOST_MS`; the mockup of (c) held it for
    good). With a run's charts at 1100 x 1050 and no event of the page answered once it is
    loaded: Training's first painted frame draws the body folded and the run view invisible;
    no answer ever marks the page and nothing opens the body; the run view is shown at
    `HOLD_MOST_MS` after Training appears (within 1.5 s more), the body still folded. At
    bb258d1 (no choice, no hold) the body was drawn shown and the run view visible from the
    first frame."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    _with_a_run(built, tmp_path, monkeypatch)
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_UNANSWERED_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], json.dumps([1100, 1050]), display.AUTO,
                        str(tc.HOLD_MOST_MS))
    frames = seen["frames"]
    assert not seen["answered"], seen
    states = [now.split("|") for now, _ms in frames]
    assert frames and frames[0][1] == 0 and states[0][:3] == ["false Show", "false", "hidden"], seen
    assert [state[:3] for state in states] == [["false Show", "false", "hidden"],
                                               ["false Show", "false", "visible"]], seen
    assert len({state[3] for state in states}) == 1, seen            # held in its place
    assert tc.HOLD_MOST_MS - 100 <= frames[1][1] <= tc.HOLD_MOST_MS + 1500, seen


def test_the_automatic_choice_keeps_the_run_view_still_when_the_first_answers_come_after_the_hold(
        built, monkeypatch, tmp_path):
    """The review of 36c0592 (P2): under Automatic the fallback could still make F2's jump that
    option (c) exists to prevent. Where the page's first answers came late rather than never
    (a slow host, a large workspace, a reconnect), the run view was shown at
    `training_console.HOLD_MOST_MS` with the body folded, and when the answers came the fold
    still made its first decision: at 1080 x 1920 with a run's charts, every queue event
    answered 3.5 s late, the body opened at 11.8 s and the run view, visible since 5.0 s, moved
    416 px down. The fallback is the page session's first decision: answers that come after it
    change nothing (only a later change of the window, or the reader, may). Here: Training's
    first painted frame draws the body folded and the run view invisible; the run view is
    shown at the hold's end, folded; the answers then come (the page marked as answered, its
    charts drawn), and from the run view's first visible frame on nothing changes: the
    button, the body and the run view's place in the page's panels. Fails on 36c0592 (the
    body opened under the visible run view)."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    _with_a_run(built, tmp_path, monkeypatch)
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_UNANSWERED_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], json.dumps([1080, 1920]), display.AUTO,
                        str(tc.HOLD_MOST_MS), "3500", timeout=300)
    frames = seen["frames"]
    assert seen["answered"], seen
    states = [now.split("|") for now, _ms in frames]
    assert frames[0][1] == 0 and states[0][:3] == ["false Show", "false", "hidden"], seen
    seen_at = next(i for i, state in enumerate(states) if state[2] == "visible")
    assert tc.HOLD_MOST_MS - 100 <= frames[seen_at][1] <= tc.HOLD_MOST_MS + 1500, seen
    assert all(state[2] == "hidden" for state in states[:seen_at]), seen
    # Once seen, the run view stays where it is, and so do the button and the body.
    assert {tuple(state) for state in states[seen_at:]} == {tuple(states[seen_at])}, seen
    assert states[seen_at][:2] == ["false Show", "false"], seen


#: Training for an operator at ``process.argv[3]`` (``[w, h]``) with the Parameters choice of
#: ``process.argv[4]`` saved, a workspace with two runs: opened, its page answered and still,
#: then the reader picks the other run in the run view's "Viewing" select. From just before
#: the pick, each painted frame of Training's panels: the button, the body drawn, the run
#: view's visibility, its place in the page's panels, and the select's top in the window;
#: read until the page's requests are answered, it holds still, and 1.5 s more. Also the
#: options listed, the run viewed before and after, and the run view's plot cards drawn
#: (with a height) before and after.
_VIEW_PICK_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
__SAVE_JS__
(async () => {
  const browser = await chromium.launch();
  const [w, h] = JSON.parse(process.argv[3]);
  const page = await (await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1 })).newPage();
  await page.addInitScript(QUEUE_JS);
  await save(page, process.argv[4] || '');
  await page.addInitScript(() => {
    const frames = window.__pickFrames = [], after = new MessageChannel();
    after.port1.onmessage = () => {
      const panels = document.getElementById('shep-train-page');
      if (!window.__pickOn || !panels || !panels.getClientRects().length) { return; }
      const b = document.querySelector('.shep-train-fold'), body = document.getElementById('shep-train-params-bd');
      const view = document.getElementById('shep-train-runview'), pick = document.getElementById('shep-train-view-run');
      const now = [`${b.getAttribute('aria-expanded')} ${b.textContent.trim()}`, body.getClientRects().length > 0,
                   getComputedStyle(view).visibility,
                   Math.round(view.getBoundingClientRect().top - panels.getBoundingClientRect().top),
                   Math.round(pick.getBoundingClientRect().top)].join('|');
      if (!frames.length || frames[frames.length - 1] !== now) { frames.push(now); }
    };
    const tick = () => { after.port2.postMessage(0); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  });
  const still = () => page.evaluate(async () => {
    const sign = () => [document.scrollingElement.scrollHeight,
                        Math.round(document.getElementById('shep-train-page').getBoundingClientRect().bottom),
                        document.querySelector('.shep-train-fold').getAttribute('aria-expanded')].join(':');
    let last = null, n = 0;
    const t0 = performance.now();
    while (performance.now() - t0 < 10000) {
      await new Promise((r) => requestAnimationFrame(r));
      const now = sign();
      n = now === last ? n + 1 : 0;
      last = now;
      if (n >= 30) { return true; }
    }
    return false;
  });
  const viewed = () => page.evaluate(() => ({
    run: (document.querySelector('#shep-train-view-run input') || {}).value || null,
    charts: [...document.querySelectorAll('#shep-train-runview .shep-chart')]
      .filter((c) => c.getBoundingClientRect().height > 0).length }));
  await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#shep-tab-research-button', { timeout: 60000 });
  await page.$eval('#shep-tab-research-button', (el) => el.click());
  await page.waitForSelector('#shep-train-charts .shep-chart', { timeout: 60000 });
  await page.waitForFunction(() => window.__shepQueue.idle() && document.fonts.status === 'loaded', null, { timeout: 60000 });
  const settled = await still();
  await page.waitForTimeout(1500);
  const before = await viewed();
  await page.evaluate(() => { window.__pickOn = true; });
  await page.click('#shep-train-view-run input');
  await page.waitForSelector('ul[role="listbox"] li', { timeout: 10000 });
  const options = await page.$$eval('ul[role="listbox"] li', (els) => els.map((e) => e.textContent.trim()));
  const items = await page.$$('ul[role="listbox"] li');
  await items[items.length - 1].click();
  await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
  const after = { settled: await still() };
  await page.waitForTimeout(1500);
  Object.assign(after, await viewed());
  console.log(JSON.stringify({ settled, before, after, options, frames: await page.evaluate(() => window.__pickFrames.slice()) }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
""".replace("__SAVE_JS__", _SAVE_JS)


def test_the_automatic_choice_never_decides_again_on_the_readers_pick_of_a_run(
        built, monkeypatch, tmp_path):
    """The review of 36c0592 (P2): after its first decision, Automatic decided again on any
    change of the page's content or answers, not only on a change of the window, so the
    reader's own work in the run view moved the run view under them. At 900 x 950, Automatic
    saved, a workspace with two runs, the older one with no curves: Training decided folded
    (the newer run's charts come into the first screen folded); the reader picked the older
    run in "Viewing", and about 0.6 s later, with no input on the fold, the body opened and
    the run view, the select just used among it, moved from y 412 to y 828. After the first
    decision only a change of the window (its size or the arrangement) decides again. Here,
    from just before the pick until the page holds still after it: the run viewed changes and
    its charts go (none drawn with a height after it), and every painted frame has the body
    folded ("Show"), the run view visible in one place and the select at one height. Fails on
    36c0592 (the body opened after the pick)."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    _with_a_run(built, tmp_path, monkeypatch)
    older = tmp_path / "root" / "demo" / "runs" / "gatv2" / "20261017-090000_run_a11c0e"
    (older / "logs").mkdir(parents=True)
    (older / "checkpoints").mkdir()
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_VIEW_PICK_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], json.dumps([900, 950]), display.AUTO, timeout=300)
    before, after, frames = seen["before"], seen["after"], seen["frames"]
    assert seen["settled"] and after["settled"] and len(seen["options"]) == 2, seen
    assert before["run"] != after["run"] and before["charts"] > 0 and after["charts"] == 0, seen
    assert len(frames) == 1, seen                       # nothing moved, from the pick on
    assert frames[0].split("|")[:3] == ["false Show", "false", "visible"], seen


#: Training for an operator, opened at the first window of ``process.argv[3]`` with the
#: Parameters choice of ``process.argv[4]`` saved (none: the default): the parameters' fold
#: read (``start``: the arrangement, the button drawn or not, its ``aria-expanded`` and
#: words, the body drawn) once the page's requests are answered and it holds still; then the
#: reader's steps, each read the same way once the page holds still again: ``["click"]`` the
#: fold button, ``["key", name]`` that key on it (focused), ``["size", w, h]`` the window made
#: that size, ``["wait", ms]`` the shell's timers left to run, ``["away"]`` Datasets opened
#: and then Training again.
_HELD_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
__SAVE_JS__
(async () => {
  const browser = await chromium.launch();
  const [[w, h], ...steps] = JSON.parse(process.argv[3]);
  const page = await (await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1 })).newPage();
  await page.addInitScript(QUEUE_JS);
  await save(page, process.argv[4] || '');
  await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
  await page.waitForSelector('#shep-tab-research-button', { timeout: 60000 });
  await page.click('#shep-tab-research-button', { timeout: 60000 });
  const read = async () => {
    await page.waitForFunction(() => window.__shepQueue.idle() && document.fonts.status === 'loaded',
                               null, { timeout: 60000 });
    const settled = await page.evaluate(async () => {
      const sign = () => [document.scrollingElement.scrollHeight,
                          Math.round(document.getElementById('shep-train-page').getBoundingClientRect().bottom),
                          document.querySelector('.shep-train-fold').getAttribute('aria-expanded')].join(':');
      let last = null, still = 0;
      const t0 = performance.now();
      while (performance.now() - t0 < 10000) {
        await new Promise((r) => requestAnimationFrame(r));
        const now = sign();
        still = now === last ? still + 1 : 0;
        last = now;
        if (still >= 30) { return true; }
      }
      return false;
    });
    return page.evaluate((settled) => {
      const b = document.querySelector('.shep-train-fold'), body = document.getElementById('shep-train-params-bd');
      return { settled, layout: document.documentElement.getAttribute('data-shep-layout'),
               button: b.getClientRects().length > 0, expanded: b.getAttribute('aria-expanded'),
               words: b.textContent.trim(), shown: body.getClientRects().length > 0,
               visible: getComputedStyle(document.getElementById('shep-train-runview')).visibility === 'visible' };
    }, settled);
  };
  await page.waitForSelector('#shep-train-charts .shep-chart, #shep-train-charts .shep-charts-msg', { timeout: 60000 });
  const out = { start: await read(), steps: [] };
  for (const step of steps) {
    if (step[0] === 'click') { await page.click('.shep-train-fold'); }
    if (step[0] === 'key') { await page.focus('.shep-train-fold'); await page.keyboard.press(step[1]); }
    if (step[0] === 'size') { await page.setViewportSize({ width: step[1], height: step[2] }); }
    if (step[0] === 'wait') { await page.waitForTimeout(step[1]); }
    if (step[0] === 'away') {
      await page.click('#shep-page-datasets-button');
      await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
      await page.click('#shep-page-training-button');
    }
    out.steps.push({ step: step.join(' '), ...(await read()) });
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
""".replace("__SAVE_JS__", _SAVE_JS)


@pytest.mark.parametrize("choice", ["", display.FOLDED, display.AUTO], ids=["shown", "folded", "auto"])
def test_stacked_a_readers_hide_and_show_hold_across_resizes_and_side_by_side_draws_no_fold(
        choice, built, monkeypatch, tmp_path):
    """The owner's D9 of 2026-11-25: folding is the reader's choice, and it
    holds. With a run's charts at 1100 x 1050 (where the fold by the room
    folded the body by itself until 1cea46e) the body starts shown ("Hide");
    the reader's Hide folds it and it stays folded through other stacked
    windows (portrait among them, where the room rule showed it), a
    side-by-side one, 12 s of the shell's timers and a page switch; their
    Show, by keyboard (Enter), opens it and it stays shown through the
    stacked windows where the room rule folded it and a side-by-side one;
    Space folds it again. Side by side (1850 x 960) no fold button is drawn
    and the body is shown whatever the reader chose stacked.
    The owner's revision of the same day: whatever the reader chose in ⚙ Settings › Display,
    their own Hide or Show wins for the page session. Shown (nothing saved) starts shown;
    Folded starts folded; Automatic starts as its rule decides at 1100 x 1050 with a run's
    charts, folded, the run view shown. Then each press toggles the body, and nothing opens
    or folds it again: not the windows where Automatic would decide otherwise (1080 x 1920
    shows, 900 x 950 folds), not a side-by-side window, the timers or a page switch. The
    folded and auto cases fail at bb258d1 (no choice: shown at the start)."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    _with_a_run(built, tmp_path, monkeypatch)
    steps = [[1100, 1050], ["click"], ["size", 1080, 1920], ["size", 1850, 960], ["size", 1050, 1100],
             ["wait", 12000], ["away"], ["key", "Enter"], ["size", 900, 950], ["size", 1850, 960],
             ["size", 1233, 640], ["size", 1100, 1050], ["key", "Space"]]
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_HELD_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], json.dumps(steps), choice)
    chosen = not choice                     # Shown starts shown; Folded and Automatic here folded
    start = seen["start"]
    assert start == {"settled": True, "layout": "stack", "button": True,
                     "expanded": "true" if chosen else "false", "words": "Hide" if chosen else "Show",
                     "shown": chosen, "visible": True}, seen
    for got in seen["steps"]:
        if got["step"] in ("click", "key Enter", "key Space"):
            chosen = not chosen             # the reader's press: the body toggles
        side = got["step"] == "size 1850 960"
        where = (got, seen)
        assert got["settled"] and got["visible"] and got["layout"] == ("side" if side else "stack"), where
        assert got["expanded"] == ("true" if chosen else "false"), where
        if side:
            assert not got["button"] and got["shown"], where
        else:
            assert got["button"] and got["shown"] is chosen, where
            assert got["words"] == ("Hide" if chosen else "Show"), where
    assert seen["steps"][-1]["step"] == "key Space" and chosen is bool(choice), seen


#: A read-only viewer at 1080 x 1920 with nothing saved: Training and ⚙ Settings opened in turn,
#: the Parameters choice changed in Settings' Display panel while Training's page is open
#: (``process.argv[3]``: the steps). ``["training"]`` opens Research (Training) and records
#: each painted frame of Training's panels from the click (the button, the body drawn, the run
#: view's visibility and its place in the panels less the "Set by you" line's row) until the
#: page holds still; ``["settings"]`` opens Settings and reads its radio (the option checked,
#: whether it can be used); ``["pick", value]`` picks that option there and reads what the
#: browser keeps (``localStorage``) and the root element's mark; ``["fold"]`` presses
#: Training's Hide or Show; ``["reload"]`` loads the dashboard again in the same tab (the shell
#: brings back the page shown); ``["size", w, h]`` makes the window that size. Each
#: ``["training"]`` also returns ``marks``: the order in which Training's panels were first
#: marked placed and answered (`training_console.PLACED_ATTR`, `ANSWERED_ATTR`) in this page
#: load, as a MutationObserver sees each set (a mark already there when the panels are first
#: found reads "already <mark>": no order). ``process.argv[4]`` (JSON), on a reload: Training's
#: first answers held, the queue joins of its page open's chain (the listeners up to the one
#: that marks its panels answered, as the page's Gradio config lists them):
#: ``{"answers": "late", "ms": n}`` each held n ms, the reader staying on Training until its
#: panels are marked answered (a slow host); ``{"answers": "left", "ms": n}`` held until the
#: reader, leaving for Settings as soon as Training has asked for them, has been there n ms.
#: Either way the step ends with the panels marked answered and the page idle.
_CHOICE_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1080, height: 1920 }, deviceScaleFactor: 1 })).newPage();
  await page.addInitScript(QUEUE_JS);
  await page.addInitScript(() => {
    const frames = window.__trainFrames = [], after = new MessageChannel();
    after.port1.onmessage = () => {
      const panels = document.getElementById('shep-train-page');
      if (!window.__trainOn || !panels || !panels.getClientRects().length) { return; }
      const b = document.querySelector('.shep-train-fold'), body = document.getElementById('shep-train-params-bd');
      const view = document.getElementById('shep-train-runview');
      const line = document.querySelector('#shep-train-params-bd .shep-train-setby-row');
      const lineHeight = line ? Math.round(line.getBoundingClientRect().height) : 0;
      const now = [`${b.getAttribute('aria-expanded')} ${b.textContent.trim()}`, body.getClientRects().length > 0,
                   getComputedStyle(view).visibility,
                   Math.round(view.getBoundingClientRect().top - panels.getBoundingClientRect().top) - lineHeight].join('|');
      if (!frames.length || frames[frames.length - 1] !== now) { frames.push(now); }
    };
    const tick = () => { after.port2.postMessage(0); requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  });
  await page.addInitScript(() => {
    const marks = window.__trainMarks = [], names = [__PLACED__, __ANSWERED__];
    const watch = (p) => {
      for (const name of names) { if (p.hasAttribute(name)) { marks.push('already ' + name); } }
      new MutationObserver((records) => {
        for (const r of records) {
          if (r.oldValue === null && !marks.includes(r.attributeName)) { marks.push(r.attributeName); }
        }
      }).observe(p, { attributes: true, attributeOldValue: true, attributeFilter: names });
    };
    const found = new MutationObserver(() => {
      const p = document.getElementById('shep-train-page');
      if (p) { found.disconnect(); watch(p); }
    });
    found.observe(document, { childList: true, subtree: true });
  });
  const KEY = __KEY__, ATTR = __ATTR__, ANSWERED = __ANSWERED__;
  const lever = process.argv[4] ? JSON.parse(process.argv[4]) : null;
  const load = async () => {
    await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('#shep-tab-research-button', { timeout: 60000 });
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
  };
  const still = () => page.evaluate(async () => {
    let last = null, n = 0;
    const t0 = performance.now();
    while (performance.now() - t0 < 10000) {
      await new Promise((r) => requestAnimationFrame(r));
      const now = (window.__trainFrames || []).length + ':' + document.scrollingElement.scrollHeight;
      n = now === last ? n + 1 : 0;
      last = now;
      if (n >= 30) { return true; }
    }
    return false;
  });
  await load();
  const out = [];
  for (const step of JSON.parse(process.argv[3])) {
    if (step[0] === 'training') {
      await page.evaluate(() => { window.__trainFrames.length = 0; window.__trainOn = true; });
      await page.$eval('#shep-tab-research-button', (el) => el.click());
      await page.waitForSelector('#shep-train-charts .shep-chart', { timeout: 60000 });
      await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
      const settled = await still();
      out.push({ step: step[0], settled, frames: await page.evaluate(() => window.__trainFrames.slice()),
                 marks: await page.evaluate(() => window.__trainMarks.slice()) });
    }
    if (step[0] === 'settings') {
      await page.evaluate(() => { window.__trainOn = false; });
      await page.$eval('#shep-tab-settings-button', (el) => el.click());
      await page.waitForSelector('#shep-display-params label', { state: 'visible', timeout: 60000 });
      await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
      out.push({ step: step[0], ...(await page.evaluate(() => {
        const on = document.querySelector('#shep-display-params input[type=radio]:checked');
        return { checked: on ? on.value : null,
                 usable: [...document.querySelectorAll('#shep-display-params input[type=radio]')].every((i) => !i.disabled) };
      })) });
    }
    if (step[0] === 'pick') {
      await page.click(`#shep-display-params label:has(input[value="${step[1]}"])`);
      await page.waitForFunction((v) => document.documentElement.getAttribute(__ATTR__) === v, step[1], { timeout: 10000 });
      out.push({ step: step.join(' '), ...(await page.evaluate(([k, a]) => ({
        kept: window.localStorage.getItem(k), mark: document.documentElement.getAttribute(a),
        checked: (document.querySelector('#shep-display-params input[type=radio]:checked') || {}).value || null }), [KEY, ATTR])) });
    }
    if (step[0] === 'fold') {
      await page.click('.shep-train-fold');
      await still();
      out.push({ step: step[0], frames: await page.evaluate(() => window.__trainFrames.slice(-1)) });
    }
    if (step[0] === 'reload' && !lever) {
      await page.evaluate(() => { window.__trainOn = false; });
      await load();
      out.push({ step: step[0] });
    }
    if (step[0] === 'reload' && lever) {
      await page.evaluate(() => { window.__trainOn = false; });
      const chain = await page.evaluate((mark) => {
        const deps = window.gradio_config.dependencies, byId = new Map(deps.map((d) => [d.id, d]));
        const ends = deps.filter((d) => typeof d.js === 'string' && d.js.includes(mark)), ids = [];
        for (let d = ends.length === 1 ? ends[0] : null; d; d = byId.get(d.trigger_after)) { ids.push(d.id); }
        return ids;
      }, ANSWERED);
      if (chain.length < 2) { throw new Error(`no page open chain ends in ${ANSWERED}: ${JSON.stringify(chain)}`); }
      let asked, release, timer;
      const first = new Promise((r) => { asked = r; }), released = new Promise((r) => { release = r; });
      const hold = async (route) => {
        let fn = null;
        try { fn = route.request().postDataJSON().fn_index; } catch (e) { fn = null; }
        if (chain.includes(fn)) {
          asked();
          await (lever.answers === 'late' ? new Promise((r) => setTimeout(r, lever.ms)) : released);
        }
        try { await route.continue(); } catch (e) { /* the page has gone */ }
      };
      await page.route('**/queue/join**', hold);
      await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
      await Promise.race([first, new Promise((_, no) => {
        timer = setTimeout(() => no(new Error('Training never asked for its answers')), 60000); })]);
      clearTimeout(timer);
      if (lever.answers === 'left') {
        await page.$eval('#shep-tab-settings-button', (el) => el.click());
        await page.waitForSelector('#shep-display-params label', { state: 'visible', timeout: 60000 });
        await page.waitForTimeout(lever.ms);
        release();
      }
      await page.waitForFunction((mark) => document.getElementById('shep-train-page').hasAttribute(mark)
                                 && window.__shepQueue.idle(), ANSWERED, { timeout: 120000 });
      await page.unroute('**/queue/join**', hold);
      out.push({ step: step[0] });
    }
    if (step[0] === 'size') {
      await page.setViewportSize({ width: Number(step[1]), height: Number(step[2]) });
      await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
      out.push({ step: step.join(' ') });
    }
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
""".replace("__KEY__", json.dumps(display.PARAMS_KEY)).replace("__ATTR__", json.dumps(display.PARAMS_ATTR)) \
    .replace("__PLACED__", json.dumps(tc.PLACED_ATTR)) \
    .replace("__ANSWERED__", json.dumps(tc.ANSWERED_ATTR))

#: Training's panels at 1080 x 1920 as `_CHOICE_JS` reads them, the run view's place aside: the
#: body shown ("Hide"), and folded ("Show"), the run view visible.
_CHOICE_SHOWN, _CHOICE_FOLDED = "true Hide|true|visible", "false Show|false|visible"


def _held_then_shown(seen, i, final):
    """Automatic's promise, read in `_CHOICE_JS`' reading `i`: never the run view in a wrong
    place or the body in a wrong state before the fold decides. Every frame read before the
    run view is first seen is the start state (folded, "Show", the run view invisible: held);
    from that frame on, one state, `final`, that never changes (the run view stays where it is
    first seen). Zero held frames read is the promise kept when the first frame read is already
    final: the fold decided before it, or the one held frame's reading came after the decision
    (a page loaded again may also have decided before the reader left)."""
    assert seen[i]["step"] == "training", seen[i]
    got = seen[i]["frames"]
    first = next(k for k, f in enumerate(got) if f.split("|")[2] == "visible")
    assert all(f.startswith("false Show|false|hidden|") for f in got[:first]), got
    assert len(set(got[first:])) == 1 and got[first].startswith(final), got


def _reloaded_final(seen, i):
    """What Training comes back as on a page loaded again under Automatic at 1080 x 1920 (where
    the fold by the room shows the body), told by the order in which its panels were first
    marked in that page load (`_CHOICE_JS`' ``marks`` of reading `i`). Answered first: the fold
    decided by the room once the answers were in (before the reader left, or on the way back),
    so shown. Placed first: `training_console.HOLD_MOST_MS` ran out with the reader still on
    Training before its first answers came, the page session's first decision, so the body as
    it stood then, folded, the run view shown; answers that come later change nothing."""
    marks = seen[i]["marks"]
    assert sorted(marks) == sorted([tc.ANSWERED_ATTR, tc.PLACED_ATTR]), seen[i]
    return _CHOICE_SHOWN if marks[0] == tc.ANSWERED_ATTR else _CHOICE_FOLDED


def test_a_choice_made_in_settings_applies_to_the_open_training_page_unless_its_reader_used_the_fold(
        built, monkeypatch, tmp_path):
    """The owner's revision of D9 (2026-11-25): a change of the Parameters choice in ⚙
    Settings › Display applies at once to the Training page already open, unless its reader
    used the fold there, and to every later page open in that browser; it changes only the
    viewer's own page, so a read-only viewer may change it too. A read-only viewer (no
    operator lock on it) at 1080 x 1920 with a run's charts, nothing saved: Training starts
    shown; Settings offers Shown, checked and usable; Folded picked there is kept in the
    browser and marked on the page, and Training, opened again, draws the body folded from
    its first frame on; Automatic picked, Training's run view is invisible until the fold has
    decided and then stays where it is first seen, the body shown (1080 x 1920 holds the
    charts under it); Shown picked, shown. The reader then folds the body (Hide), and a pick
    of Automatic (which would show it here) leaves it folded and the run view shown. Loaded
    again (the shell brings Training back) and left for Settings as soon as the page is idle,
    Settings shows Automatic, and Training, opened again, is held and then shown, never seen
    folded first (or, where the fold decided before the reader left, shown where it was): its
    first version shown the run view anyway when Training's first answers came after the
    reader had left it (`HOLD_MOST_MS` ran out on Settings), so it jumped when the fold decided
    on the way back. Where the hold ran out instead with the reader still on Training, before
    its first answers came (a slow host: once in ten runs under load at e32f2ed), that was the
    page session's first decision, and Training comes back folded where it stood, the run view
    shown: the order in which the page's panels were first marked placed and answered in that
    page load tells which path the page took (`_reloaded_final`; each path is made sure of in
    `test_a_reloaded_training_page_comes_back_as_its_first_decision_left_it`). Automatic's
    promise on the way back, a choice picked while Training was
    hidden: the reader never sees the run view in a wrong place or the body in a wrong state
    before the fold decides. Every frame read before the run view is first seen is the held
    start state (folded, "Show", the run view invisible); from that frame on, one final state
    that never changes. No held frame need be read: the hold here lasts one frame (the page's
    answers came when it was first opened, so the fold decides in the next animation frame),
    and a frame's reading can come after that next frame's callbacks, so the first frame read
    may already be final (requiring a held frame read failed now and then, on c78b9fd and on
    0cf1273). The review of 36c0592 (P3): picked after Shown, Automatic
    left the button as it was, so Training came back with the body shown and the run view
    hidden for about 105 ms, then folded (1100 x 1050 with a run's charts, where Automatic
    folds): Shown picked, the window made 1100 x 1050, Training shown; then Automatic picked,
    Training is held folded (or already decided) and then shown folded, in one place. At
    bb258d1 there was no Display panel."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)     # read-only: D8 refuses
    _with_a_run(built, tmp_path, monkeypatch)
    steps = [["training"], ["settings"], ["pick", display.FOLDED], ["training"],
             ["settings"], ["pick", display.AUTO], ["training"],
             ["settings"], ["pick", display.SHOWN], ["training"], ["fold"],
             ["settings"], ["pick", display.AUTO], ["training"],
             ["reload"], ["settings"], ["training"],
             ["settings"], ["pick", display.SHOWN], ["size", "1100", "1050"], ["training"],
             ["settings"], ["pick", display.AUTO], ["training"]]
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_CHOICE_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], json.dumps(steps), timeout=600)
    assert [s["step"] for s in seen] == [" ".join(step) for step in steps], seen
    shown, folded = _CHOICE_SHOWN, _CHOICE_FOLDED

    def frames(i):
        assert seen[i]["step"] == "training", seen[i]
        return [f.rsplit("|", 1)[0] for f in seen[i]["frames"]]

    assert set(frames(0)) == {shown}, seen[0]
    assert seen[1] == {"step": "settings", "checked": display.SHOWN, "usable": True}, seen
    assert seen[2] == {"step": f"pick {display.FOLDED}", "kept": display.FOLDED, "mark": display.FOLDED,
                       "checked": display.FOLDED}, seen
    assert set(frames(3)) == {folded}, seen[3]
    assert seen[5]["kept"] == seen[5]["mark"] == display.AUTO, seen
    _held_then_shown(seen, 6, shown)
    assert seen[8]["kept"] == display.SHOWN and set(frames(9)) == {shown}, seen
    assert seen[10]["frames"][-1].rsplit("|", 1)[0] == folded, seen        # the reader's Hide
    assert seen[12]["kept"] == display.AUTO and set(frames(13)) == {folded}, seen
    assert seen[15] == {"step": "settings", "checked": display.AUTO, "usable": True}, seen
    _held_then_shown(seen, 16, _reloaded_final(seen, 16))
    assert seen[18]["kept"] == display.SHOWN and seen[19] == {"step": "size 1100 1050"}, seen
    assert set(frames(20)) == {shown}, seen[20]
    assert seen[22]["kept"] == display.AUTO, seen
    _held_then_shown(seen, 23, folded)


@pytest.mark.parametrize("answers", ["late", "left"])
def test_a_reloaded_training_page_comes_back_as_its_first_decision_left_it(
        built, monkeypatch, tmp_path, answers):
    """Automatic's hold on a page loaded again, each of its two paths made sure of by holding
    Training's first answers (its page open's chain, `_CHOICE_JS`' ``process.argv[4]``). A
    read-only viewer at 1080 x 1920 with a run's charts opens Training (shown), picks
    Automatic in ⚙ Settings › Display, comes back (held, then shown), and loads the dashboard
    again (the shell brings Training back). ``late``: each first answer comes
    2 x `training_console.HOLD_MOST_MS` late while the reader stays on Training until they come
    (a slow host), so the hold runs out first and is the page session's first decision: the
    panels are marked placed before answered, and Training, left for Settings and opened again,
    comes back folded where it stood, the run view shown, never moving (at e32f2ed the Settings
    choice test asked shown there, and failed so under load once in ten runs). ``left``: the
    reader leaves for Settings as soon as Training has asked for its answers, which come only
    after 2 x `HOLD_MOST_MS` there (the hold runs out on Settings, and places nothing): marked
    answered before placed, and Training comes back held, then shown, the fold decided by the
    room."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)     # read-only: D8 refuses
    _with_a_run(built, tmp_path, monkeypatch)
    steps = [["training"], ["settings"], ["pick", display.AUTO], ["training"],
             ["reload"], ["settings"], ["training"]]
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_CHOICE_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], json.dumps(steps),
                        json.dumps({"answers": answers, "ms": 2 * tc.HOLD_MOST_MS}), timeout=600)
    assert [s["step"] for s in seen] == [" ".join(step) for step in steps], seen
    assert seen[2]["kept"] == seen[2]["mark"] == display.AUTO, seen
    _held_then_shown(seen, 3, _CHOICE_SHOWN)
    assert seen[5] == {"step": "settings", "checked": display.AUTO, "usable": True}, seen
    late = answers == "late"
    assert seen[6]["marks"] == ([tc.PLACED_ATTR, tc.ANSWERED_ATTR] if late
                                else [tc.ANSWERED_ATTR, tc.PLACED_ATTR]), seen[6]
    _held_then_shown(seen, 6, _CHOICE_FOLDED if late else _CHOICE_SHOWN)


#: Training at first use, stacked, for an operator, as the reader arrives, with the Parameters
#: choice of ``process.argv[4]`` saved (none: the default): each
#: route (``[name, sizes]``) opens the dashboard at its first window and then
#: Training, steps through the rest of its windows (its requests answered at
#: each), lets it hold still (30 frames, at most 5 s), and then, with no input,
#: reads at every frame for
#: 2.5 s the parameters' fold (``aria-expanded``, the body drawn or not), the
#: "Set by you" line's own-line mark and the page's layout (the document's
#: size, the parameters' and the run view's boxes): the readings that differ
#: from the frame before, with how many frames and milliseconds were read.
_FOLD_STILL_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
__SAVE_JS__
(async () => {
  const browser = await chromium.launch();
  const out = {};
  const ready = (page) => page.waitForFunction(() => {
    const msg = document.querySelector('#shep-train-charts .shep-charts-msg, #shep-train-charts .shep-chart');
    return msg && window.__shepQueue.idle() && document.fonts.status === 'loaded';
  }, null, { timeout: 60000 });
  for (const [name, sizes] of JSON.parse(process.argv[3])) {
    const page = await (await browser.newContext({ viewport: { width: sizes[0][0], height: sizes[0][1] },
                                                   deviceScaleFactor: 1 })).newPage();
    await page.addInitScript(QUEUE_JS);
    await save(page, process.argv[4] || '');
    await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
    await page.waitForSelector('#shep-tab-research-button', { timeout: 60000 });
    // A click with no pointer moved: nothing is hovered while the page is read.
    await page.$eval('#shep-tab-research-button', (el) => el.click());
    await ready(page);
    for (const [w, h] of sizes.slice(1)) {
      await page.setViewportSize({ width: w, height: h });
      await page.waitForTimeout(500);
      await ready(page);
    }
    // A moment for the page's load chain: 30 frames in a row with the fold and the page's end
    // the same, or 5 s (a page that never holds still is then read as it is).
    await page.evaluate(async () => {
      const sign = () => document.scrollingElement.scrollHeight + ':'
        + document.querySelector('.shep-train-fold').getAttribute('aria-expanded');
      let last = null, still = 0;
      const t0 = performance.now();
      while (still < 30 && performance.now() - t0 < 5000) {
        await new Promise((r) => requestAnimationFrame(r));
        const now = sign();
        still = now === last ? still + 1 : 0;
        last = now;
      }
    });
    out[name] = await page.evaluate(async () => {
      const box = (id) => { const el = document.getElementById(id), r = el && el.getBoundingClientRect();
        return r ? [Math.round(r.top), Math.round(r.height)].join(',') : '-'; };
      const sign = () => {
        const b = document.querySelector('.shep-train-fold'), se = document.scrollingElement;
        return [document.documentElement.getAttribute('data-shep-layout'), b.getAttribute('aria-expanded'),
                document.getElementById('shep-train-params-bd').getClientRects().length > 0,
                document.getElementById('shep-train-setby').hasAttribute('data-shep-own-line'),
                se.scrollWidth, se.scrollHeight, box('shep-train-params'), box('shep-train-runview')].join('|');
      };
      const first = sign(), changes = [], t0 = performance.now();
      let last = first, frames = 0;
      while (performance.now() - t0 < 2500) {
        await new Promise((r) => requestAnimationFrame(r));
        frames += 1;
        const now = sign();
        if (now !== last) { changes.push(now); last = now; }
      }
      return { first, changes: changes.length, some: changes.slice(0, 4), frames,
               ms: Math.round(performance.now() - t0) };
    });
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
""".replace("__SAVE_JS__", _SAVE_JS)


@pytest.mark.parametrize("choice", ["", display.AUTO], ids=["shown", "auto"])
def test_stacked_the_parameters_fold_holds_still_with_no_input(choice, monkeypatch, tmp_path):
    """The L8 LOOK5's L8-1 (severe): at first use, Training at 1050 x 1100 opened and closed its
    Parameters body about 24 times a second with no input (the button's ``aria-expanded`` and
    words, the "Set by you" line's own-line mark and a Gradio wrap's style flipping together,
    the run view jumping about 400 px), opened at that window or arrived at by resizing. The
    fold's room measure drew the body shown but read the layout pass's marks as set with it
    folded: the "Set by you" line beside Reset (the page's end 1100 px, within the window), so
    the body opened; laid out shown, the line took its own line (1127 px, past it), so the body
    folded, and the mark went with it. The measure then laid the shown body out first
    (`shell.py`'s ``ShepShell.layOut``), so deciding never changed what it decided from. At
    1050 x 1100 and 1100 x 1050, opened there or arrived at through four other windows, the
    fold, the mark and the page's layout hold for 2.5 s of frames with no input.
    Since the owner's D9 of 2026-11-25 the body is shown by default and only the reader folds
    it; the owner's revision of the same day keeps the room measure as the Automatic choice
    of ⚙ Settings › Display (``ShepShell.layOut`` with it). Both are read here: Shown (nothing
    saved) and Automatic, each shown at the end of each route (no chart at first use), the
    "Set by you" line's mark and the layout holding still."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
    routes = [["opened 1050x1100", [[1050, 1100]]],
              ["resized to 1050x1100", [[1850, 960], [1100, 1050], [1080, 1920], [1050, 1100]]],
              ["opened 1100x1050", [[1100, 1050]]],
              ["resized to 1100x1050", [[1850, 960], [1050, 1100], [1100, 1050]]]]
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_FOLD_STILL_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], json.dumps(routes), choice)
    for name, _sizes in routes:
        still = seen[name]
        assert still["first"].startswith("stack|true|true|"), (name, still)
        assert still["ms"] >= 2000 and still["frames"] >= 30, (name, still)
        assert still["changes"] == 0, (name, still)


#: **LR3a's narrow, short and enlarged stops** (DR-5; LR-S2's narrow and short scenarios): a phone
#: (320 x 568) and the short side-by-side window (1280 x 640) as drawn, the display floor at 200 %
#: zoom (640 x 360, the review's DR-5 stop) and under the browser's doubled text (1280 x 720).
_LR3A_STOPS = (("baseline", ((320, 568), (1280, 640))), ("zoom-200", ((1280, 720),)),
               ("text-200", ((1280, 720),)))


def test_at_first_use_training_holds_its_content_in_its_panels_narrow_short_and_enlarged(tmp_path):
    """**DR-5 and LR-S2 on Training** (LR3a). At first use, in a real browser, at `_LR3A_STOPS`:
    the page never scrolls sideways (the gate's ``page-sideways``: at `df0c96d` Training's run
    bar ran past its panel by 17 px at 640 x 360, its Dataset select and Run name kept on one row
    by the run bar's own grid and minimum), and nothing of the page is cut by a box of its own,
    out of view where no scroll reaches, squeezed under its floor or drawn over another control
    (``clipped``, ``in-view``, ``narrow-box``, ``overlap``): the run bar's groups wrap whole and
    stack by the shared bar rules, every control keeping its own size."""
    from tests.fixtures import conditions as cf
    from tests.fixtures.browser import layout_problems, node_with_playwright, ui_findings, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    seen = []
    for name, windows in _LR3A_STOPS:
        cond = cf.BY_NAME[name]
        stops = cf.stops(cond, "training", windows=windows, focus=False, relations=False,
                         toggles=False)
        seen += walk_state("first_use", tmp_path / name, stops, condition=cf.walk_options(cond),
                           footer=cond.footer)
    assert cf.condition_problems(seen) == []
    found = [f["line"] for f in ui_findings(seen, rules=("page-sideways",))]
    found += layout_problems(seen, rules=("in-view", "clipped", "narrow-box", "overlap"))
    assert found == [], "\n".join(found)


#: **What a state hides, read by the browser's own hit test** (RC-GATE-2): Training opened at
#: each window (``process.argv[3]``, JSON), each control of ``process.argv[4]`` (JSON
#: selectors) scrolled into view where it has a box, and read as drawn only where
#: `document.elementFromPoint` at its centre finds it or a part of it (never a mark the page
#: sets). With ``process.argv[5]`` (a listener's fn index, G2): the real Tab passed through the
#: Dataset select with nothing chosen, then an option picked by the pointer, and that
#: listener's joins counted after each (`QUEUE_JS`).
_DRAWN_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await chromium.launch();
  const out = {};
  const sels = JSON.parse(process.argv[4]);
  const pick = process.argv[5] ? Number(process.argv[5]) : null;
  for (const [w, h] of JSON.parse(process.argv[3])) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h }, deviceScaleFactor: 1 })).newPage();
    await page.addInitScript(QUEUE_JS);
    await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });
    // Research's tab worked with no pointer, as the compact navigation's item works it where the
    // header's rows fold into it (the shell's LR2i: at 320 x 568 the tab is laid out but hidden).
    await page.waitForSelector('#shep-tab-research-button', { state: 'attached', timeout: 60000 });
    await page.$eval('#shep-tab-research-button', (el) => el.click());
    await page.waitForFunction(() => {
      const msg = document.querySelector('#shep-train-charts .shep-charts-msg');
      return msg && !/loading/i.test(msg.textContent) && window.__shepQueue.idle();
    }, null, { timeout: 60000 });
    await page.waitForTimeout(800);
    const drawn = {};
    for (const sel of sels) {
      drawn[sel] = await page.evaluate((s) => {
        const el = document.querySelector(s);
        if (!el || !el.getClientRects().length) { return false; }
        el.scrollIntoView({ block: 'center' });
        return [...el.getClientRects()].some((r) => {
          if (r.width < 1 || r.height < 1) { return false; }
          const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
          return !!hit && (hit === el || el.contains(hit));
        });
      }, sel);
    }
    const seen = { drawn };
    if (pick !== null) {
      await page.evaluate(() => window.scrollTo(0, 0));
      await page.focus('#shep-train-dataset input');
      await page.keyboard.press('Tab');
      await page.waitForTimeout(1500);
      seen.afterTab = await page.evaluate((f) => window.__shepQueue.count(f), pick);
      await page.click('#shep-train-dataset input');
      await page.waitForSelector('ul[role="listbox"] li', { timeout: 10000 });
      await page.click('ul[role="listbox"] li >> nth=0');
      await page.waitForTimeout(2500);
      seen.afterPick = await page.evaluate((f) => window.__shepQueue.count(f), pick);
    }
    out[`${w}x${h}`] = seen;
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""

#: The controls a state hides on Training at first use (no workspaces folder, no job): Stop and
#: Stop's question's pair (no run to stop), the Continue drawer's start and Close (the drawer
#: is closed); and Start, which the state draws (dimmed), the reading's own positive.
HIDDEN_AT_FIRST_USE = ("#shep-train-stop", "#shep-train-stop-confirm", "#shep-train-stop-keep",
                       "#shep-train-resume", "#shep-train-drawer-close")


def test_at_first_use_the_controls_its_state_hides_are_not_drawn_and_a_blur_sends_nothing(
        built, monkeypatch, tmp_path):
    """**RC-GATE-2 and G2 on Training** (LR3a). At first use, at the owner's window and a
    phone's, the browser's own hit test finds none of the controls the state hides
    (`HIDDEN_AT_FIRST_USE`: LR2f's L2 variant drew "Stop training / Keep training" there and no
    walk line said so) and finds Start. With a dataset to choose (the demo workspace), the real
    Tab passing through the Dataset select with nothing chosen sends its listener nothing, and a
    pick by the pointer sends it once (`shell.picked`: Gradio's blur re-ran the choice and dimmed
    the Continue drawer's start, LR1's G2)."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    script = _DRAWN_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
    sels = json.dumps([*HIDDEN_AT_FIRST_USE, "#shep-train-start"])
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")],
                        json.dumps([[1850, 960], [320, 568]]), sels)
    for size, stop in seen.items():
        assert stop["drawn"] == {**dict.fromkeys(HIDDEN_AT_FIRST_USE, False),
                                 "#shep-train-start": True}, (size, stop)
    shutil.copytree(built[0], tmp_path / "root" / "demo")
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "root"))
    demo = create_gradio_app()
    (pick,) = [fn._id for fn in demo.fns.values()
             if getattr(fn.fn, "__wrapped__", fn.fn) is tc._on_dataset]
    with served(demo, **mount_options()) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")], json.dumps([[1850, 960]]),
                        json.dumps(["#shep-train-start"]), str(pick))
    assert seen["1850x960"]["afterTab"] == 0 and seen["1850x960"]["afterPick"] == 1, seen
