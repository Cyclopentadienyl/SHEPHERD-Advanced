"""
Diagnosis: the "Model in use" card and its Details (M5-2, UI-B).
================================================================
`src/webui/components/diagnosis_card.py`. What these pin:

- **one status read with a 5 s limit**, through the dashboard's one reader; a
  read that does not answer in time is "timed out (5 s)", one that fails says
  why; nothing raises;
- **what is served**, as the card names it: no model loaded, or a model read
  from its checkpoint (K7: nothing else is served). The served status is the
  one a disease child gives (`_status`: scoring mode ``disease_task``, its run
  under ``runs/gatv2``, no SP table, eta None); every served model is a
  finetuned task's (K8-4);
- **the served checkpoint's place** in the serving workspace's runs, from the
  status's served paths, found again in the server's list, **no file opened**;
- **trained on: the checkpoint's own record**, never the served workspace's
  manifest, read from the served file alone (never the other checkpoints of
  its runs) only for a request D8 allows and only on a queued refresh, and
  only when the bytes read are the served ones, compared on that read before
  torch is handed them (another model, or none, is said so); a read-only
  request is told it is not shown, and nothing is opened;
- **the session's state**: a failed read keeps the last known status (grey,
  never current); another served identity than this session's last read sets
  the change notice; what the served checkpoint records is kept while the
  served identity is the same (the file is opened once), read again on ↻; the
  recorded tests and the listed workspaces are read again on every queued
  refresh, never kept under a fresh "checked" time; the timer reads the status
  alone;
- **the card's states** (current, cannot check, stale, no model, no trained
  model) in words, the mode chips only when true, the recorded tests a state;
  a failed read's reason in the card's few words, so its row fits the column;
  Run Diagnosis off only for a read that found no model;
- **Details**: the shared Model Facts with what a served model adds (the
  served graph's and record's digests, the structural fingerprint and GNN
  line, the link to the full records), the trained-on dataset said "not shown"
  to a read-only request and "not read yet" before it is read, never "not
  recorded", in every section; the structural warnings' list inside its box;
- **escaped**: a workspace name with markup.

Module: tests/unit/test_diagnosis_card.py
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

pytest.importorskip("gradio")

from src.utils.fingerprint import file_sha256  # noqa: E402
from src.webui.components import diagnosis_card as card  # noqa: E402
from src.webui.components import renderers as r  # noqa: E402
from tests.fixtures.clock_zone import local_zone, utc_clock  # noqa: E402,F401

RUN = "20261017-091500_run_3fa9c1"
NEWER = "20261018-091200_run_8c2e7a"
NOW = datetime(2026, 10, 20, 10, 14, 5)


# The local stamps below are written in UTC, the zone the card shows.
pytestmark = pytest.mark.usefixtures("utc_clock")


def _sub_facts(body: str) -> list:
    """The facts the card's run line draws, as the reader reads them (each fact's unit, its
    words without markup)."""
    import html as html_lib

    line = re.search(r'<p class="shep-dx-line shep-dx-sub">(.*?)</p>', body, re.S).group(1)
    return [" ".join(html_lib.unescape(re.sub(r"<[^>]+>", "", fact)).split())
            for fact in re.findall(r'<span class="shep-fact">(.*?)</span>(?:<span class="shep-sep"|$)', line, re.S)]


def _sub(line: str) -> str:
    """The card's run line as drawn: each fact of its " · " chain one unit
    (`renderers.chain_html`, L7 SW-LK7), no title (LR4: nothing of it is cut,
    folded too)."""
    import html as html_lib

    facts = html_lib.unescape(line).split(" · ")
    return f'<p class="shep-dx-line shep-dx-sub">{r.chain_html(*facts)}</p>'


@pytest.fixture(scope="module")
def demo_workspace(tmp_path_factory):
    from tests.fixtures.registered_cohort import write_demo_workspace

    return write_demo_workspace(tmp_path_factory.mktemp("cardbuild") / "demo")


@pytest.fixture
def root(demo_workspace, tmp_path, monkeypatch):
    """A workspaces root: ``demo`` with two disease child runs, filed under
    ``gatv2`` as training files them; the older run's checkpoint records a
    dataset fingerprint that is NOT the workspace's (an in-place rebuild
    since), so the two can be told apart."""
    from src.utils.checkpoint_io import write_checkpoint

    root = tmp_path / "root"
    workspace = shutil.copytree(demo_workspace, root / "demo")
    fingerprint = file_sha256(workspace / "split_manifest.json")
    recorded = "9" * 64
    shas = {}
    now = time.time()
    for index, (run, name, epoch, fp) in enumerate([(NEWER, "model-12.pt", 12, fingerprint),
                                                     (RUN, "model-05.pt", 5, recorded)]):
        directory = workspace / "runs" / "gatv2" / run / "checkpoints"
        directory.mkdir(parents=True)
        shas[name] = write_checkpoint({"checkpoint_kind": "weights", "epoch": epoch,
                                       "logs": {"val_pooled_mrr": 0.24},
                                       "training_input_digests": {"split_manifest": fp}},
                                      directory / name)
        os.utime(directory / name, (now - index * 3600, now - index * 3600))
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    monkeypatch.delenv("SHEPHERD_REGISTRY", raising=False)
    return {"root": root, "workspace": workspace, "fingerprint": fingerprint,
            "recorded": recorded, "shas": shas}


def _status(root, served="model-05.pt", run=RUN, **extra):
    """The status a disease child's pipeline gives (`get_pipeline_config`), in
    the parts the card reads: scoring mode ``disease_task``, no SP table, eta
    None."""
    sha = root["shas"].get(served)
    kg = json.loads((root["workspace"] / "split_manifest.json").read_text())["artifacts"]["kg"]
    status = {
        "initialized": True, "gnn_ready": True,
        "current_data_dir": str(root["workspace"]),
        "current_checkpoint_path": str(root["workspace"] / "runs" / "gatv2" / run / "checkpoints"
                                       / served),
        "checkpoint_meta": {"epoch": 5, "params": 6569, "val_pooled_mrr": 0.241},
        "served_identity": {
            "scoring_mode": "disease_task",
            "checkpoint": {"state": "verified", "sha256": sha},
            "graph": {"state": "verified", "kg_sha256": kg,
                      "split_manifest_sha256": root["fingerprint"]},
            "shortest_paths": {"state": "absent"},
            "dataset_record": {"state": "verified", "origin": "synthetic", "sha256": "e" * 64},
            "settings": {"device": "cpu", "device_requested": "cpu", "eta": None,
                         "max_path_length": 4, "path_length_penalty": 0.5,
                         "max_paths_per_candidate": 10,
                         "use_direct_path_optimization": True,
                         "phenotype_normalisation_version": 1},
        },
        # The lifecycle's fields, which the status route always carries
        # (`PipelineStatusResponse`): a model serving.
        "serving": "serving", "loading": False, "in_flight": 0, "holds_gpu_lock": False,
        "not_serving_reason": None,
    }
    status.update(extra)
    return status


@pytest.fixture
def no_checkpoint_opened(monkeypatch):
    """Fails the test if any checkpoint file is opened."""
    from src.api.services import server_lists
    from src.utils import checkpoint_io, checkpoint_paths

    def refuse(*args, **kwargs):
        raise AssertionError("a checkpoint was opened")

    monkeypatch.setattr(server_lists, "list_checkpoints", refuse)
    monkeypatch.setattr(checkpoint_paths, "read_run_checkpoints", refuse)
    monkeypatch.setattr(checkpoint_io, "read_checkpoint", refuse)


def _state(root, *, status=None, operator=True, open_checkpoints=True, state=None, now=NOW):
    return card.advance(state, status if status is not None else _status(root), None, now=now,
                        operator=operator, d8_short=None if operator else "request not local",
                        open_checkpoints=open_checkpoints)


# --------------------------------------------------------------------------- the read
def test_a_read_within_its_limit_is_the_readers_answer():
    assert card.read_status_within(1, reader=lambda: ({"initialized": False}, None)) == (
        {"initialized": False}, None)
    assert card.read_status_within(1, reader=lambda: (None, "the pipeline status could not be "
                                                            "read")) == (
        None, "the pipeline status could not be read")


def test_a_read_that_does_not_answer_in_time_is_said_to_have_timed_out():
    def slow():
        time.sleep(1.0)
        return {"initialized": True}, None

    assert card.read_status_within(0.1, reader=slow) == (None, "timed out (0.1 s)")
    assert card.STATUS_TIMEOUT_SECONDS == 5.0


def test_a_reader_that_raises_is_a_failed_read_never_an_exception():
    def broken():
        raise RuntimeError("boom")

    status, problem = card.read_status_within(1, reader=broken)
    assert status is None and "boom" not in problem and problem


# --------------------------------------------------------------------------- what is served
def test_what_is_served_is_named_by_its_kind(root):
    assert card.served_kind({"initialized": False}) == "no_model"
    assert card.served_kind(None) == "unknown"
    assert card.served_kind(_status(root)) == "model"
    # K7: a served pipeline is always a model read from its checkpoint; a
    # status naming a retired state is not read as any kind of model.
    for retired in ("absent", "supplied_in_memory"):
        status = _status(root)
        status["served_identity"]["checkpoint"] = {"state": retired, "sha256": None}
        assert card.served_kind(status) == "unknown"


def test_the_served_checkpoint_is_found_in_the_runs_without_opening_it(root, no_checkpoint_opened):
    item, why = card.served_item(_status(root), "demo")
    assert why is None
    assert (item["architecture"], item["run"], item["filename"]) == ("gatv2", RUN, "model-05.pt")
    assert item["sha256"] == root["shas"]["model-05.pt"] and item["epoch"] == 5
    assert item["validation"] == {"metric": "val_pooled_mrr", "value": 0.241}


def test_a_checkpoint_outside_the_runs_or_unlisted_is_said_to_be(root, tmp_path):
    outside = _status(root, current_checkpoint_path=str(tmp_path / "elsewhere.pt"))
    assert card.served_item(outside, "demo") == (
        None, "the checkpoint in use is not in the serving workspace's runs")
    missing = _status(root, current_checkpoint_path=str(
        root["workspace"] / "runs" / "gatv2" / RUN / "checkpoints" / "gone.pt"))
    assert card.served_item(missing, "demo")[1] == (
        "the checkpoint in use is not in the serving workspace's list")
    assert card.served_item(_status(root), None)[1] == (
        "the serving workspace is not a listed workspace")


# --------------------------------------------------------------------------- trained on
def test_trained_on_is_the_checkpoints_own_record_not_the_served_manifest(root):
    state = _state(root)
    trained = state["facts"]["trained"]
    assert trained["state"] == "read" and trained["fingerprint"] == root["recorded"]
    assert trained["fingerprint"] != root["fingerprint"]
    body = card.body_html(state)
    assert "matches no listed workspace" in body
    assert root["recorded"][:12] in body
    assert f'title="{root["fingerprint"]}"' not in body


def test_only_the_served_checkpoint_is_opened(root, monkeypatch):
    """The other checkpoints of the workspace's runs stay closed: a workspace
    with hundreds of them costs the card one read, not one per file."""
    from src.api.services import server_lists
    from src.utils import checkpoint_io, checkpoint_paths

    opened = []
    real = checkpoint_io.read_checkpoint

    def counting(path, *args, **kwargs):
        opened.append(Path(path).name)
        return real(path, *args, **kwargs)

    def refuse(*args, **kwargs):
        raise AssertionError("the whole checkpoint list was read")

    monkeypatch.setattr(checkpoint_io, "read_checkpoint", counting)
    monkeypatch.setattr(server_lists, "list_checkpoints", refuse)
    monkeypatch.setattr(checkpoint_paths, "read_run_checkpoints", refuse)

    state = _state(root)

    assert opened == ["model-05.pt"]
    assert state["facts"]["trained"] == {"state": "read", "fingerprint": root["recorded"],
                                         "problem": None}
    assert state["facts"]["item"]["dataset_fingerprint"] == root["recorded"]


def test_a_read_only_request_opens_no_checkpoint_and_is_told_why(root, no_checkpoint_opened):
    state = _state(root, operator=False)
    assert state["facts"]["trained"]["state"] == "not_shown"
    body = card.body_html(state)
    # Its two facts, each one unit of a chain (the sweep's L7 check, C5: the second broke
    # inside itself, "reading the checkpoint is an / operator control").
    assert r.chain_html(*card.TRAINED_NOT_SHOWN_PARTS) in body
    assert card.TRAINED_NOT_SHOWN == " · ".join(card.TRAINED_NOT_SHOWN_PARTS)
    assert "not recorded" not in body
    # B4 (the skill's §3): a lock marks a refused control with its reason
    # beside it, the card's buttons; the fact not read here says why in its
    # own words, with no lock of its own.
    assert "🔒" not in body
    assert card.change_button(state)["interactive"] is False
    assert card.change_button(state)["value"].startswith("🔒 ")
    # The shared lock line (`renderers.phrase_line`, LR4: no line built by the card): the lock
    # in a column of its own, then R-WHY's d8 phrase for the controls it dims (the D8 chip says
    # the condition, once).
    assert card.change_reason_html(state) == r.phrase_line("d8", control=card.CHANGE_CONTROLS,
                                                           lock=True)
    assert "Operator controls only" in card.change_reason_html(state)
    assert "request not local" not in card.change_reason_html(state)


def test_the_timer_never_opens_a_checkpoint(root, no_checkpoint_opened):
    state = _state(root, open_checkpoints=False)
    assert state["facts"]["trained"]["state"] == "pending"
    assert card.TRAINED_NOT_READ_YET in card.body_html(state)


def test_a_file_rewritten_since_it_was_loaded_is_not_read_as_the_models(root):
    from src.utils.checkpoint_io import write_checkpoint

    path = root["workspace"] / "runs" / "gatv2" / RUN / "checkpoints" / "model-05.pt"
    status = _status(root)
    write_checkpoint({"checkpoint_kind": "weights", "epoch": 6,
                      "training_input_digests": {"split_manifest": root["fingerprint"]}}, path)
    trained = _state(root, status=status)["facts"]["trained"]
    assert trained["state"] == "not_read" and trained["fingerprint"] is None
    assert "not the one loaded" in trained["problem"]


@pytest.mark.parametrize("bytes_now", ["another checkpoint", "torn", "not a dict", "gone"])
def test_other_bytes_at_the_served_file_are_said_not_the_model_loaded_before_torch_sees_them(
    root, monkeypatch, bytes_now
):
    """Round 3 of the review fixes (INT-R1's class, its verification's A-2): the
    card's one read of the served file is bound to the served digest
    (`read_checkpoint(expected_sha256=)`), so whatever is there when it reads
    -- another valid checkpoint, torn bytes, a pickle that is not a checkpoint,
    or nothing -- is "not read" as another model than the one loaded, or as
    gone, compared before torch is handed the bytes: never torch's error, never
    "could not be read". The control: the same served file unchanged is read."""
    import io

    import torch

    from src.utils import checkpoint_io
    from tests.fixtures.replacement import hook_read_once, replace_file

    status = _status(root)
    control = _state(root, status=status)["facts"]["trained"]
    assert control == {"state": "read", "fingerprint": root["recorded"], "problem": None}

    path = root["workspace"] / "runs" / "gatv2" / RUN / "checkpoints" / "model-05.pt"
    data = path.read_bytes()
    if bytes_now == "another checkpoint":
        buffer = io.BytesIO()
        torch.save({"checkpoint_kind": "weights", "epoch": 6,
                    "training_input_digests": {"split_manifest": root["fingerprint"]}}, buffer)
        data = buffer.getvalue()
    elif bytes_now == "torn":
        data = data[:len(data) // 2]
    elif bytes_now == "not a dict":
        buffer = io.BytesIO()
        torch.save([1, 2, 3], buffer)
        data = buffer.getvalue()
    fired = []

    def on_entry(read_path):
        # Right before the card's read of the served file, after the server's
        # list found it: the window between the list and the read.
        if fired or read_path.resolve() != path.resolve():
            return
        fired.append(read_path)
        if bytes_now == "gone":
            path.unlink()
        else:
            replace_file(path, data, "rename")

    hook_read_once(monkeypatch, on_entry=on_entry)
    monkeypatch.setattr(checkpoint_io, "BytesIO",
                        lambda *a, **k: pytest.fail("torch was handed the file's bytes"))

    trained = _state(root, status=status)["facts"]["trained"]

    assert fired, "the card never read the served file"
    problem = ("the file the model was loaded from is gone" if bytes_now == "gone" else
               f"the file now holds model {file_sha256(path)[:12]}, not the one loaded")
    assert trained == {"state": "not_read", "fingerprint": None, "problem": problem}


# --------------------------------------------------------------------------- the session's state
def test_a_failed_read_keeps_the_last_known_status_grey_and_never_current(root):
    good = _state(root)
    failed = card.advance(good, None, "timed out (5 s)", now=NOW + timedelta(seconds=5),
                          operator=True, d8_short=None, open_checkpoints=False)
    assert failed["status"] == good["status"] and failed["good_at"] == good["good_at"]
    assert card.card_mode(failed) == "cannot_check"
    body = card.body_html(failed)
    assert "cannot check" in body and "timed out (5 s)" in body
    assert 'title="timed out after 5 s"' in body
    assert "last known 10:14:05 UTC · not current" in body
    assert "verified</span>" not in body          # no ✓ on a last known identity
    assert "Recorded results: not read" in body
    assert card.time_html(failed) == ""
    assert not card.run_blocked(failed)


def test_a_failed_read_says_its_reason_in_few_words_on_the_card(root):
    """Seen in review: the real reason ("the pipeline status could not be
    read") wrapped the first grey row to three lines in the 300-320 px column
    and scrolled the input body at 1707x870. The card says it short; the full
    reason is in the row's title (and the badge's line and Details)."""
    from src.webui.components.served_status import STATUS_NOT_READ

    failed = card.advance(_state(root), None, STATUS_NOT_READ, now=NOW, operator=True,
                          d8_short=None, open_checkpoints=False)
    body = card.body_html(failed)
    assert ">status not read</span>" in body and f'title="{STATUS_NOT_READ}"' in body
    assert f">{STATUS_NOT_READ}<" not in body
    first_row = body[body.index('class="shep-dx-state"'):body.index("</div>")]
    assert "cannot check" in first_row and "↻ Retry" in first_row
    never = card.advance(None, None, STATUS_NOT_READ, now=NOW, operator=True, d8_short=None,
                         open_checkpoints=False)
    assert ">status not read</span>" in card.body_html(never)
    assert f"not current: {STATUS_NOT_READ}." in card.served_facts_html(failed)
    assert card.card_problem("timed out (5 s)") == "timed out (5 s)"
    assert card.problem_sentence("timed out (5 s)") == "timed out after 5 s"
    assert card.problem_sentence(STATUS_NOT_READ) == STATUS_NOT_READ


def test_a_read_older_than_the_result_is_stale(root):
    state = _state(root)
    produced = (NOW + timedelta(seconds=30)).isoformat()
    assert card.card_mode(state, produced) == "stale"
    body = card.body_html(state, produced)
    assert "read 10:14:05" in body and "older than this result" in body
    assert card.card_mode(state, (NOW - timedelta(seconds=30)).isoformat()) == "current"
    assert "10:14:05" in card.time_html(state)
    # Stale, the title row says nothing: the body's "read …" is the read's time, once.
    assert card.time_html(state, produced) == ""


def test_a_read_later_in_the_same_second_as_the_result_is_current(root):
    """Seen in the browser: the status re-read after a diagnosis came 0.4 s
    after the result's timestamp, in the same second, and showed stale."""
    state = _state(root, now=NOW.replace(microsecond=700_000))
    produced = NOW.replace(microsecond=300_000).isoformat()
    assert card.card_mode(state, produced) == "current"
    assert "10:14:05 UTC" in card.time_html(state, produced)


def test_another_served_identity_sets_the_change_notice(root):
    first = _state(root)
    assert first["change"] is None
    later = card.advance(first, _status(root, "model-12.pt", NEWER), None,
                         now=datetime(2026, 10, 20, 10, 31, 12), operator=True, d8_short=None,
                         open_checkpoints=True)
    old, new = root["shas"]["model-05.pt"][:12], root["shas"]["model-12.pt"][:12]
    assert later["change"] == {"at": "10:31 UTC", "was": old, "now": new, "same_model": False}
    assert f"Model changed at 10:31 UTC</b> — was {old}, now {new}" in card.body_html(later)
    assert card.dismiss_change(later)["change"] is None
    # Another part of what is served (the device it runs on), same model: said so.
    moved = _status(root)
    moved["served_identity"]["settings"].update(device="cuda", device_requested="cuda")
    other = card.advance(first, moved, None, now=NOW, operator=True, d8_short=None,
                         open_checkpoints=False)
    assert other["change"]["same_model"] is True
    assert "same model" in card.body_html(other)


def test_what_the_checkpoint_records_is_kept_while_the_same_thing_is_served(root):
    calls = []

    def facts(status, **kwargs):
        calls.append(kwargs)
        return {**card.served_facts(status, **kwargs)}

    first = card.advance(None, _status(root), None, now=NOW, operator=True, d8_short=None,
                         open_checkpoints=True, facts=facts)
    assert calls[-1]["trained"] is None
    # A queued refresh reads the rest again, with what the checkpoint records
    # carried (the file is not opened again).
    again = card.advance(first, _status(root), None, now=NOW, operator=True, d8_short=None,
                         open_checkpoints=True, facts=facts)
    assert len(calls) == 2 and calls[-1]["trained"] == first["facts"]["trained"]
    assert again["facts"] == first["facts"]
    # The timer's read keeps it all: no listing, no ledger, no file.
    ticked = card.advance(again, _status(root), None, now=NOW, operator=True, d8_short=None,
                          open_checkpoints=False, facts=facts)
    assert len(calls) == 2 and ticked["facts"] == first["facts"]
    # ↻ reads the checkpoint again too.
    card.advance(again, _status(root), None, now=NOW, operator=True, d8_short=None,
                 open_checkpoints=True, reread=True, facts=facts)
    assert len(calls) == 3 and calls[-1]["trained"] is None
    # Another D8 answer reads everything again.
    card.advance(again, _status(root), None, now=NOW, operator=False, d8_short="x",
                 open_checkpoints=True, facts=facts)
    assert len(calls) == 4 and calls[-1]["trained"] is None
    # A pending trained-on dataset is read when a queued refresh may open files.
    pending = card.advance(None, _status(root), None, now=NOW, operator=True, d8_short=None,
                           open_checkpoints=False, facts=facts)
    filled = card.advance(pending, _status(root), None, now=NOW, operator=True, d8_short=None,
                          open_checkpoints=True, facts=facts)
    assert filled["facts"]["trained"]["state"] == "read"


def test_a_queued_refresh_reads_the_recorded_tests_again_without_opening_the_checkpoint(
        root, monkeypatch):
    """Seen in review: a test recorded after the first read (Research › Test)
    stayed "no ledger" under a fresh "checked HH:MM:SS" when Diagnosis was
    shown again, after a diagnosis and on the timer, until ↻."""
    from src.utils import checkpoint_io

    first = _state(root)
    assert "Recorded results: none kept" in card.body_html(first)
    ledger = root["workspace"] / "runs" / "gatv2" / RUN / "checkpoints" / "evaluations.json"
    ledger.write_text("{not json")

    def refuse(*args, **kwargs):
        raise AssertionError("the checkpoint was opened again")

    monkeypatch.setattr(checkpoint_io, "read_checkpoint", refuse)
    later = NOW + timedelta(hours=3)
    # The timer reads the status alone: its answer is the first read's.
    ticked = card.advance(first, _status(root), None, now=later, operator=True, d8_short=None,
                          open_checkpoints=False)
    assert "Recorded results: none kept" in card.body_html(ticked)
    # Diagnosis shown again (a queued refresh, not ↻): the ledger is read again.
    shown = card.advance(ticked, _status(root), None, now=later, operator=True, d8_short=None,
                         open_checkpoints=True)
    body = card.body_html(shown)
    assert "Recorded results: ledger not readable" in body and "no ledger" not in body
    assert "13:14:05" in card.time_html(shown)
    # What the checkpoint records is kept (it was not opened again).
    assert shown["facts"]["trained"] == first["facts"]["trained"]
    assert shown["facts"]["item"]["dataset_fingerprint"] == root["recorded"]
    assert f">{root['recorded'][:12]}</code>" in body


# --------------------------------------------------------------------------- the card's states
def test_the_normal_card_names_the_model_its_fingerprint_and_its_states(root):
    body = card.body_html(_state(root))
    # The run under its task, its whole words in its title (one line when the card folds).
    run = "2026-10-17 09:15 · GATv2, recorded epoch 5"
    assert f'<p class="shep-dx-name">Disease task model</p>{_sub(run)}' in body
    assert f'>{root["shas"]["model-05.pt"][:12]}</code>' in body and "verified</span>" in body
    # A disease model uses no SP table, so it is not missing one.
    assert "synthetic data" in body and "no SP table" not in body
    assert "no trained model" not in body and "unverified" not in body
    assert "Recorded results: none kept" in body


def test_a_served_frozen_backbone_child_is_named_as_such_on_the_card_and_in_the_drawer(root):
    """B4 (decision F1, wherever a model is described): the served weight
    transfer the status carries (its ``weight_transfer``, read once at the
    load; no checkpoint is opened here) names a task model whose graph backbone
    kept its base's weights, on the card and in the identity drawer's Task
    row (`renderers.model_kind_text`); a full fine-tune reads as its task."""
    frozen = {"parts": {"input": "frozen", "encoder": "frozen", "lp_head": "frozen",
                        "patient_encoder": "trainable", "task_head": "trainable"}}
    full = {"parts": dict.fromkeys(frozen["parts"], "trainable")}
    for transfer, name, kind in ((frozen, "Disease task model · frozen graph backbone",
                                  "Disease · frozen graph backbone"),
                                 (full, "Disease task model", "Disease"),
                                 (None, "Disease task model", "Disease")):
        status = _status(root, weight_transfer=transfer)
        state = _state(root, status=status)
        assert f'<p class="shep-dx-name">{name}</p>' in card.body_html(state)
        assert card.served_kind_words(status) == kind
        assert (f'<dt class="shep-k">Task</dt><dd class="shep-v">{kind}</dd>'
                in card.served_facts_html(state))
        assert state["facts"]["item"]["weight_transfer"] == transfer
    assert card.served_kind_words({"initialized": False}) is None


def test_the_cards_verified_marks_are_the_shared_status_mark(root):
    """B4 (BACKLOG 72, B3's record): the card's model fingerprint and what
    serving reads say verified by the shared mark (`renderers.status_mark`),
    never a ✓ drawn by the card."""
    state = _state(root)
    body = card.body_html(state)
    assert r.status_mark("ok", "verified") in body
    data = _section(card.served_facts_html(state), "data")
    assert ('<dt class="shep-k">Graph</dt><dd class="shep-v">'
            f'{r.status_mark("ok", "verified")}</dd>') in data
    assert "✓" not in data


def test_mode_chips_appear_only_when_true(root):
    # A dataset of origin "files" gets no chip.
    task = _status(root)
    task["served_identity"]["dataset_record"]["origin"] = "files"
    assert "synthetic data" not in card.body_html(_state(root, status=task))


def test_no_model_loaded_turns_run_off_and_offers_a_load(root):
    state = _state(root, status={"initialized": False})
    assert card.run_blocked(state)
    assert "Not loaded" in card.body_html(state)
    button = card.change_button(state)
    assert button["value"] == "Load a model…" and button["variant"] == "primary"   # no lock
    # L7 SW-LK8: the next step is the column's large action (it was small in
    # the grey card under a large disabled Run Diagnosis); Change model… is not.
    assert button["size"] == "lg"
    assert card.change_button(_state(root))["size"] == "sm"
    assert not card.details_visible(state)


def test_first_use_says_the_workspaces_notice_once_on_the_card_and_a_relation_in_the_drawer(root):
    """L7 SW-LK8: at first use no line on Diagnosis pointed to Settings › Data
    locations, though the Load drawer, the card's first action, lists nothing
    without the workspaces folder (its notice was one click away, in the
    drawer's empty list). The card says the folder's one notice with its go
    link; the drawer's empty list says a relation to it
    (``data-notice-rel``), never the notice again; Models' list, whose page
    shows no card, still says the notice itself."""
    from src.config.server_settings import ENV_WORKSPACES_ROOT
    from src.webui.components import model_list as ml
    from src.webui.components.workspaces import NOTICES, notice_view

    notice = notice_view(NOTICES[ENV_WORKSPACES_ROOT])
    state = {**_state(root, status={"initialized": False}), "workspaces_notice": notice}
    body = card.body_html(state)
    assert body.count('data-notice="workspaces_root"') == 1 and "data-shep-go" in body
    assert "data-notice" not in card.body_html(_state(root, status={"initialized": False}))
    # The sweep's L7 check, C1: the card said the state, the backend's lead and its Details ›,
    # then the notice and a second Details › (252 px at 1550 x 830), and the inputs above it lost
    # Options, Top-K and Explanations. The notice is the state's cause; the lead, the whole
    # reason and the folder's rows are under the card's one Details ›.
    never = {**_state(root, status=_nothing_served(
        _not_serving("not_loaded", "Nothing has been loaded since the service started"),
        NEVER_LOADED)), "workspaces_notice": notice}
    body = card.body_html(never)
    assert body.count("<summary>") == 1 and body.count('data-notice="workspaces_root"') == 1
    shown, more = body.split("<summary>")
    assert "Nothing has been loaded" not in shown and "Nothing has been loaded" in more
    assert r.e(NEVER_LOADED) in more and "Ref: " in more
    # The state leads the notice's line (one absence, one line: the next test).
    assert shown.index('data-notice="workspaces_root"') < shown.index("Not loaded: no workspaces")
    listing = {"notice": notice, "items": []}
    drawer = ml._no_items_html(listing, None, ml.PRESETS["clinical"])
    assert 'data-notice-rel="workspaces_root"' in drawer and "data-notice=" not in drawer
    assert "(see " not in drawer and r.REASON_PHRASES["workspaces_root"] in drawer
    assert 'data-notice="workspaces_root"' in ml._no_items_html(listing, None,
                                                               ml.PRESETS["research"])


def test_first_use_says_one_absence_on_one_line_with_one_mark_and_its_details_on_it(root):
    """The owner (2026-11-25: "Not loaded" and "No workspaces folder" overlap): at first use the
    card drew a grey "○ Not loaded" tag, then the workspaces folder's notice with a second ○,
    then its "Details ›" alone on a line of its own at the mark's x (R-DETAILS, LOOK5): two
    marks for one absence. The state word now leads the notice's line, the notice's cause after
    it in the notice's own short words, then its next step and "Details ›" closing that line;
    the Details hold the backend's lead, its whole reason and the folder's rows. The notice keeps
    its key, its link and its rows. A state that is no absence, or a cause that is no absence
    (a folder set and refused), keeps its own mark and line."""
    from types import SimpleNamespace

    from src.config.server_settings import ENV_WORKSPACES_ROOT
    from src.webui.components.workspaces import NOTICES, notice_view, setting_notice

    notice = notice_view(NOTICES[ENV_WORKSPACES_ROOT])
    lead = "Nothing has been loaded since the service started"
    first = {**_state(root, status=_nothing_served(_not_serving("not_loaded", lead),
                                                   NEVER_LOADED)), "workspaces_notice": notice}
    body = card.body_html(first)
    # One mark, the state's word once, one notice, one disclosure.
    assert body.count("○") == 1 and body.count(r.NOT_LOADED) == 1, body
    assert body.count('data-notice="workspaces_root"') == 1 and body.count("<summary>") == 1
    assert 'data-state="not_loaded"' in body and "shep-tag" not in body
    # The state, its cause and the step are the words of one line...
    line = re.search(r'<div class="shep-nb-line">(.*?)<details', body, re.S)
    assert line, body
    words = " ".join(re.sub(r"<[^>]+>", "", line.group(1)).replace(" ", " ").split())
    assert words == ("○ Not loaded: no workspaces folder is set. "
                     "Choose one in Settings › Data locations"), words
    # ... and "Details ›" closes it: nothing is drawn after the disclosure.
    assert re.search(r"</details>(?:</span>|</div>)+$", body), body
    shown, more = body.split("<summary>")
    assert "data-shep-go" in shown and lead not in shown
    standalone = r.notice_block(notice)
    rows = standalone.split("</summary>")[1].split("</details>")[0]
    assert lead in more and r.e(NEVER_LOADED) in more and rows in more
    assert r.keep_as("not_loaded") in body
    # Stopped is its own state: its tag stays, and the notice's Details › closes the notice's line.
    stopped = {**_state(root, status=_nothing_served(_not_serving(
        "stopped", "By an operator", "2026-10-20T10:15:00+00:00"), "Inference was stopped.")),
        "workspaces_notice": notice}
    body = card.body_html(stopped)
    assert r.status_mark("neutral", "Stopped", as_chip=True) in body
    assert r.e(notice["summary"]) in body and body.count("<summary>") == 1
    assert re.search(r"</details></span></div></div>", body), body
    # A folder set and refused is an error, not this absence: its own mark and words.
    refused = setting_notice(SimpleNamespace(variable=ENV_WORKSPACES_ROOT, available=False,
                                             unset=False, problem="x"))
    body = card.body_html({**first, "workspaces_notice": refused})
    assert r.status_mark("neutral", r.NOT_LOADED, as_chip=True) in body
    assert r.e(refused["summary"]) in body and "✕" in body


def test_a_status_naming_no_trained_model_is_not_shown_as_one(root):
    """K7 (PATH1): no graph is served without a model, so the card has no
    "no trained model" state. A status from a server that still names one says
    only that it did not say what is served; Run stays on, and the service
    answers or refuses with its reason."""
    status = _status(root)
    status["served_identity"]["checkpoint"] = {"state": "absent", "sha256": None}
    status["gnn_ready"] = False
    state = _state(root, status=status)
    assert not card.run_blocked(state)
    body = card.body_html(state)
    assert "The status did not say what is served." in body
    assert "No trained model" not in body and "path reasoning" not in body
    assert "no trained model" not in body


def test_names_are_escaped(root, tmp_path, monkeypatch):
    odd = root["root"] / "<b>odd&name"
    shutil.copytree(root["workspace"], odd, ignore=shutil.ignore_patterns("runs"))
    status = _status(root, "model-12.pt", NEWER)
    body = card.body_html(_state(root, status=status))
    assert "&lt;b&gt;odd&amp;name" in body and "<b>odd" not in body


# --------------------------------------------------------------------------- Details
def test_details_add_what_a_served_model_has_to_model_facts(root):
    html = card.served_facts_html(_state(root))
    identity = _section(html, "identity")
    for text in ("Knowledge graph served (kg.json)", "Dataset record served (kg.provenance.json)",
                 "origin synthetic", "6,569 params", root["recorded"]):
        assert text in identity
    assert ('<dt class="shep-k">Validation' in html
            and "pooled MRR (Trainer) 0.2410 — selection metric on val" in html)
    # The card reads no model record: no row claims one is unreadable, and
    # no Configuration row; the Task row is what the status says it serves,
    # in every page's words (B4: `served_kind_words`).
    assert "Record not" not in html
    assert '<dt class="shep-k">Task</dt><dd class="shep-v">Disease</dd>' in identity
    assert 'class="shep-k">Configuration<' not in identity
    # The link to the full records is Model Facts' own slot under Evidence's
    # rows (`ModelFacts.evidence_more`), never spliced into its markup.
    evidence = _section(html, "evidence")
    assert 'data-key="models">Full records: Research › Models ›' in evidence
    assert evidence.index("</dl>") < evidence.index('data-key="models"')
    # The structural fingerprint is compared by nothing at load (K8-4): no line.
    assert "structural fingerprint" not in html
    warnings = html[html.index('data-sec="warnings"'):]
    # A disease model uses no SP table: no warning that it lacks one.
    assert "Synthetic workspace: not a clinical result." in warnings
    assert "shortest-path table" not in warnings.lower()
    assert ('<dt class="shep-k">Shortest paths</dt><dd class="shep-v">not used by this task</dd>'
            in _section(html, "data"))
    assert r.TRAINED_ON_UNLISTED in warnings
    # R-28, R-26: every section is open, Warnings first; no Uses section (the
    # results footer says the device line; the synthetic banner, testing only).
    assert "<details" not in html and 'data-sec="uses"' not in html
    assert r.NOT_A_MEDICAL_DEVICE not in html and r.SYNTHETIC_FOR_TESTING not in html
    assert html.index('data-sec="warnings"') < html.index('data-sec="identity"')


def _section(html, key):
    start = html.index(f'data-sec="{key}"')
    return html[start:html.index("</section>", start)]


def test_details_for_a_read_only_request_say_not_shown_never_not_recorded(root,
                                                                          no_checkpoint_opened):
    html = card.served_facts_html(_state(root, operator=False))
    assert card.TRAINED_NOT_SHOWN in html
    assert r.DATASET_NOT_RECORDED not in html
    assert "Trained on not recorded" not in html
    # Seen in review: the Data section kept "dataset fingerprint not recorded".
    for key in ("identity", "data"):
        assert "not recorded" not in _section(html, key), key
    data = _section(html, "data")
    assert (f'<dt class="shep-k">Trained on</dt><dd class="shep-v">'
            f'{r.e(card.TRAINED_NOT_SHOWN)}</dd>') in data
    assert ('<dt class="shep-k">Dataset fingerprint</dt><dd class="shep-v">'
            '<span class="shep-muted">not shown</span></dd>') in data
    # Identity's full fingerprint row says the same, in its long words.
    assert f'<span class="shep-muted">{r.e(card.TRAINED_NOT_SHOWN)}</span>' in _section(
        html, "identity")


def test_details_before_the_checkpoint_is_read_say_not_read_yet(root, no_checkpoint_opened):
    html = card.served_facts_html(_state(root, open_checkpoints=False))
    for key in ("identity", "data"):
        assert "not recorded" not in _section(html, key), key
    data = _section(html, "data")
    assert (f'<dt class="shep-k">Trained on</dt><dd class="shep-v">'
            f'{r.e(card.TRAINED_NOT_READ_YET)}</dd>') in data
    assert ('<dt class="shep-k">Dataset fingerprint</dt><dd class="shep-v">'
            '<span class="shep-muted">not read yet</span></dd>') in data
    assert r.DATASET_NOT_RECORDED not in html


def test_details_say_not_recorded_when_the_checkpoint_records_no_dataset(root):
    """"not recorded" stays where it is true: the checkpoint was read and
    records no dataset fingerprint."""
    from src.utils.checkpoint_io import write_checkpoint

    run = "20261019-080000_run_0d0d0d"
    directory = root["workspace"] / "runs" / "gatv2" / run / "checkpoints"
    directory.mkdir(parents=True)
    root["shas"]["model-01.pt"] = write_checkpoint({"checkpoint_kind": "weights", "epoch": 1},
                                                   directory / "model-01.pt")
    state = _state(root, status=_status(root, "model-01.pt", run))
    assert state["facts"]["trained"] == {"state": "read", "fingerprint": None, "problem": None}
    html = card.served_facts_html(state)
    assert "not recorded" in _section(html, "identity") and "not recorded" in _section(html, "data")
    assert r.DATASET_NOT_RECORDED in html


def test_details_open_at_the_section_asked_for(root):
    """R-28: every section is open, so "Recorded results ›" (at Evidence)
    marks the section the page scrolls into view; Details › marks none."""
    html = card.served_facts_html(_state(root), focus="evidence")
    assert '<section class="shep-facts-sec" data-sec="evidence" data-shep-focus="true">' in html
    assert html.count("data-shep-focus") == 1 and "<details" not in html
    assert "data-shep-focus" not in card.served_facts_html(_state(root))


def test_details_of_a_failed_read_say_what_is_last_known(root):
    failed = card.advance(_state(root), None, "timed out (5 s)", now=NOW, operator=True,
                          d8_short=None, open_checkpoints=False)
    assert "Last known at 10:14:05 UTC, not current: timed out (5 s)." in (
        card.served_facts_html(failed))
    assert "could not be read: timed out (5 s)" in card.served_facts_html(
        card.advance(None, None, "timed out (5 s)", now=NOW, operator=True, d8_short=None,
                     open_checkpoints=False))


def test_the_cards_times_are_utc_and_say_so_on_a_server_in_another_zone(root):
    """M5-3 review UI-5: on a server whose zone is not UTC (the homelab),
    Diagnosis showed its local time unlabeled ("checked 23:50:35") beside the
    chip's "since 15:50 UTC" and the Test job's UTC times."""
    with local_zone("Asia/Taipei"):
        state = _state(root, now=datetime(2026, 10, 21, 23, 50, 35))
        assert "Status read at 15:50:35 UTC" in card.time_html(state)
        assert card.hhmmss("2026-10-21T23:50:30") == "15:50:30 UTC"
        later = card.advance(state, _status(root, "model-12.pt", NEWER), None,
                             now=datetime(2026, 10, 21, 23, 52, 0), operator=True,
                             d8_short=None, open_checkpoints=True)
        assert later["change"]["at"] == "15:52 UTC"
        assert "Model changed at 15:52 UTC</b>" in card.body_html(later)


# --------------------------------------------------------------------------- the task (K6)
#: A model bundle's run, filed under its encoder kind as training files it.
BUNDLE_RUN = "20261021-090000_run_bundle"


def _bundle_status(root, mode, *, served=True):
    """A finetuned bundle served from ``runs/gatv2`` (K6 decision 4: the card
    names its task), in the scoring mode of its task; no table, the gene
    model's distances computed from its view."""
    from src.utils.checkpoint_io import write_checkpoint

    directory = root["workspace"] / "runs" / "gatv2" / BUNDLE_RUN / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    sha = write_checkpoint({"checkpoint_kind": "weights", "epoch": 3}, directory / "last.pt")
    status = _status(root)
    status["current_checkpoint_path"] = str(directory / "last.pt") if served else "/x/last.pt"
    identity = status["served_identity"]
    identity["scoring_mode"] = mode
    identity["checkpoint"]["sha256"] = sha
    identity["shortest_paths"] = {"state": "computed" if mode == "gene_task" else "absent"}
    identity["settings"]["eta"] = 0.5 if mode == "gene_task" else None
    return status


@pytest.mark.parametrize("mode, name", [("disease_task", "Disease task model"),
                                        ("gene_task", "Gene task model"),
                                        ("patients_like_me", "Patients-like-me task model")])
def test_a_task_model_is_named_by_its_task_once(root, mode, name):
    """Decision 4: the name line says the task (from the served scoring mode,
    the one table), the run under it reads "GATv2", and no "Task:" line."""
    from src.core.types import SCORING_MODE_TASKS

    status = _bundle_status(root, mode)
    assert card.served_task(status) == SCORING_MODE_TASKS[mode]
    assert card.served_task({"initialized": False}) is None
    body = card.body_html(_state(root, status=status))
    run = "run_bundle · GATv2 2026-10-21 09:00, recorded epoch 5"
    assert f'<p class="shep-dx-name">{name}</p>{_sub(run)}' in body
    assert body.count("task model") == 1 and "Task:" not in body and "GATV2" not in body
    # Not in the served runs: the task still names it, the reason under it.
    lost = card.body_html(_state(root, status=_bundle_status(root, mode, served=False)))
    why = ("Checkpoint · recorded epoch 5 · the checkpoint in use is not in the serving "
           "workspace&#x27;s runs")
    assert f'<p class="shep-dx-name">{name}</p>{_sub(why)}' in lost


def test_one_file_reads_the_same_completed_epochs_on_every_page(root):
    """B0b: how far one checkpoint trained is said in one wording wherever it
    is named (`renderers.epoch_words`): the epochs its progress record says it
    completed, the served status carrying them as the lists do. The card's
    line, Models' row and detail header, Training's, Fine-tune's and Test's
    checkpoint options read alike; an older file without the record says the
    epoch index it records on each of them, never a count made from it."""
    from src.webui.components import model_list as ml
    from src.webui.components import renderers as r
    from src.webui.components import test_page as tp

    for meta, words in (({"epoch": 5, "completed_epochs": 6}, "6 epochs completed"),
                        ({"epoch": 5}, "recorded epoch 5")):
        status = _bundle_status(root, "disease_task")
        status["checkpoint_meta"] = {**status["checkpoint_meta"], **meta}
        body = card.body_html(_state(root, status=status))
        line = f"run_bundle · GATv2 2026-10-21 09:00, {words}"
        assert _sub(line) in body
        lost = _bundle_status(root, "disease_task", served=False)
        lost["checkpoint_meta"] = {**lost["checkpoint_meta"], **meta}
        lost_body = card.body_html(_state(root, status=lost))
        assert r.chain_html("Checkpoint", words) in r.chain_html(*_sub_facts(lost_body))
        # The same file as the lists give it to the other pages.
        item = {"workspace": "demo", "architecture": "gatv2", "run": BUNDLE_RUN,
                "filename": "last.pt", "sha256": "c" * 64, "checkpoint_kind": "training_state",
                "validation": None, "dataset_fingerprint": None, "problem": None,
                "record": "model", "learning_stage": "finetune", "task": "disease", **meta}
        assert r.model_name_line(item) == line                       # Models' detail header
        assert ml.checkpoint_words(item) == f"Latest save · {words}"  # Training, Fine-tune
        _run, checkpoint = ml.parents_update(tp.model_parents({"items": [item]}),  # Test
                                             tp.item_key(item), first=False)
        assert checkpoint["choices"] == [(f"Latest save · {words}", tp.item_key(item))]


@pytest.mark.parametrize("mode", ["disease_task", "gene_task", "patients_like_me"])
def test_a_task_model_misses_no_sp_table(root, mode):
    """A task model is not missing a table it never uses: no "no SP table" chip
    or warning; the serving note says what it uses."""
    state = _state(root, status=_bundle_status(root, mode))
    body = card.body_html(state)
    details = card.served_facts_html(state)
    assert "no SP table" not in body and "NO SHORTEST-PATH TABLE" not in details
    note = "from the graph view" if mode == "gene_task" else "not used by this task"
    # What serving reads, a row each of Data (the review of B0c: a chain of
    # up to four " · "), its words kept.
    data = details[details.index('data-sec="data"'):details.index('data-sec="evidence"')]
    assert (f'<dt class="shep-k">Shortest paths</dt><dd class="shep-v">{note}</dd>' in data
            and "no SP table" not in details)
    rows = re.findall(r'<dd class="shep-v">([^<]*)</dd>', data)
    assert '<dt class="shep-k">Graph</dt>' in data and not [v for v in rows if " · " in v]
    assert "Shows: task, architecture, run, epoch" in card.CARD_HELP[1]


@pytest.fixture(scope="module")
def registry_root(demo_workspace, tmp_path_factory):
    """A registry with three versions: one imported against the demo
    workspace (the card's served one: bound), one against the same graph
    exported with other node features (another graph: `verify_cohort_binding`
    compares all four graph digests), and an interrupted import (cannot be
    read)."""
    from tests.fixtures.registered_cohort import (
        graph_source_cases,
        import_version,
        write_demo_workspace,
        write_source,
    )

    root = tmp_path_factory.mktemp("cardregistry")
    registry = root / "registry"
    registry.mkdir()
    source = write_source(root / "cases.json", graph_source_cases(demo_workspace))
    import_version(registry, demo_workspace, source, label="bound-1")
    other = write_demo_workspace(root / "other", feature_seed=7)
    import_version(registry, other, source, label="other-1")
    (registry / "versions" / "torn-1").mkdir()
    return registry


def test_a_patients_like_me_model_lists_the_reference_cohorts_on_a_queued_refresh(
        root, registry_root, monkeypatch):
    """The versions the Reference cohort select offers: every registry version,
    each with whether it was mapped against the serving workspace's graph (the
    registry's one comparison), a problem without a server path; listed on a
    queued refresh and kept on the timer; none for another model."""
    from src.api.services import server_lists

    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry_root))
    status = _bundle_status(root, "patients_like_me")
    first = _state(root, status=status)
    cohorts = first["facts"]["cohorts"]
    assert cohorts["problem"] is None
    by_label = {v["label"]: v for v in cohorts["versions"]}
    assert list(by_label) == ["bound-1", "other-1", "torn-1"]
    assert by_label["bound-1"]["binding"] == "bound"
    assert by_label["bound-1"]["manifest_sha256"] and not by_label["bound-1"]["problem"]
    assert by_label["other-1"]["binding"] == "another"
    assert "node_features" in by_label["other-1"]["binding_words"]
    assert by_label["torn-1"]["problem"].startswith("<registry>/versions/torn-1 has no")
    assert str(registry_root) not in str(cohorts)
    # The timer keeps them: the registry is not listed again.
    monkeypatch.setattr(server_lists, "list_cohort_versions",
                        lambda **kw: pytest.fail("the timer listed the registry"))
    kept = card.advance(first, status, None, now=NOW, operator=True, d8_short=None,
                        open_checkpoints=False)
    assert kept["facts"]["cohorts"] == cohorts
    # Another model lists none.
    assert _state(root, status=_bundle_status(root, "disease_task"))["facts"]["cohorts"] is None


def test_no_registry_is_said_without_a_path(root, tmp_path, monkeypatch):
    monkeypatch.delenv("SHEPHERD_REGISTRY", raising=False)
    cohorts = card.reference_cohorts("demo", [], {})
    assert cohorts["versions"] == [] and "No results registry is set" in cohorts["problem"]
    registry = tmp_path / "reg"
    registry.mkdir()
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))
    said = card.redacted(f"the registry {registry} holds no version 'x' (no "
                         f"{registry}/versions/x); see /etc/shepherd/notes.txt")
    assert said == ("the registry <registry> holds no version 'x' (no "
                    "<registry>/versions/x); see a server path")


def test_a_refusal_names_a_server_directory_as_every_page_does(tmp_path, monkeypatch):
    """Verification of fcc3dea (V-AUD-5): Diagnosis redacted with the cohort
    registry as its only named root, so a workspace, import or evidence path
    in a reference cohort's refusal read "a server path" here and
    "<workspaces>/…" on the Test page and in the notes. It reads by the one
    pair now (`workspaces.redact_server`, `workspaces.path_roots`). Fails on
    fcc3dea."""
    from src.webui.components import workspaces

    registry, root = tmp_path / "reg", tmp_path / "ws"
    registry.mkdir(), root.mkdir()
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    text = (f"{root}/demo/samples.jsonl cannot be read; {registry}/versions/x is not a "
            "cohort; see /etc/shepherd/notes.txt")
    said = card.redacted(text)
    assert said == ("<workspaces>/demo/samples.jsonl cannot be read; <registry>/versions/x "
                    "is not a cohort; see a server path")
    assert said == workspaces.redact_server(text, workspaces.path_roots())


# --------------------------------------------------------------------------- serving states (A3b)
@pytest.mark.parametrize("lifecycle, state, words", [
    ({"serving": "serving", "loading": False, "in_flight": 0}, "serving", "Serving"),
    ({"serving": "serving", "loading": True, "in_flight": 1}, "serving", "Serving"),
    ({"serving": "stopping", "loading": False, "in_flight": 3}, "stopping",
     "Stopping · 3 in flight"),
    ({"serving": "not_loaded", "loading": True, "in_flight": 0}, "loading", "Loading"),
    ({"serving": "not_loaded", "loading": False, "in_flight": 0}, "not_loaded", "Not loaded"),
])
def test_the_serving_state_is_the_status_s_in_its_own_words(lifecycle, state, words):
    """The ops round's A3b: the card's state is read from the status's
    lifecycle fields (the backend's), never a page flag, and from nothing
    else: `initialized` alone says no state (the status route always carries
    the lifecycle's fields, so nothing reads a shape it never answers)."""
    assert card.serving_state({"initialized": True, **lifecycle}) == (state, words)
    assert card.serving_state({**lifecycle, "initialized": False}) == (state, words)
    # The shared missing-state words (renderers, the skill's §6).
    assert card.serving_state(None) == ("unknown", "Unknown")


def _not_serving(state, lead, at=None, sha12=None):
    """A status's ``not_serving`` as the status route gives it
    (`AppState.not_serving_words`)."""
    return {"state": state, "lead": lead, "at": at, "model_sha12": sha12}


def _nothing_served(not_serving, reason, **lifecycle):
    return {"initialized": False, "serving": "not_loaded", "loading": False, "in_flight": 0,
            "not_serving_reason": reason, "not_serving": not_serving, **lifecycle}


#: The whole reason of nothing loaded, as the backend says it (about 50
#: words, naming the start-up settings and a route): one click away.
NEVER_LOADED = ("No model is loaded, so no diagnosis can be produced. An operator loads one "
                "with “Load a model…” on the Diagnosis page or POST /api/v1/pipeline/reload, "
                "or starts the service with SHEPHERD_KG_PATH, SHEPHERD_DATA_DIR and "
                "SHEPHERD_CHECKPOINT_PATH naming a workspace and a model trained on it.")


def test_each_state_shows_its_words_and_the_backend_s_lead_escaped(root):
    """B4 (README §6, the note from A3b's review): the state in its own word
    and the backend's lead visible (who stopped it and when, why a load was
    refused and its holder), the whole reason one click away under "Details
    ›"; every word escaped."""
    never = _state(root, status=_nothing_served(
        _not_serving("not_loaded", "Nothing has been loaded since the service started"),
        NEVER_LOADED))
    body = card.body_html(never)
    assert r.status_mark("neutral", "Not loaded", as_chip=True) in body
    assert ('<p class="shep-dx-line shep-dx-reason">Nothing has been loaded since the service '
            "started</p>") in body
    # Named by its state, so the poll's next drawing keeps it as the reader left it
    # (`renderers.KEEP_OPEN_JS`, T08-flow-2).
    assert (f'<details class="shep-more shep-dx-why-more"{r.keep_as("not_loaded")}>'
            '<summary>Details ›</summary>'
            f'<p class="shep-dx-line">{r.e(NEVER_LOADED)}</p></details>') in body
    # The whole reason is one click away, never the visible lead.
    assert body.index("<summary>") < body.index("SHEPHERD_KG_PATH")
    assert card.run_blocked(never) and not card.stop_offered(never)
    assert card.BACK_TO_RESEARCH not in body

    stopped = _state(root, status=_nothing_served(
        _not_serving("stopped", "By <img src=x onerror=alert(1)>", "2026-10-20T10:15:00+00:00",
                     "3fa9c1a2b3c4"),
        "Inference was stopped by an operator at 2026-10-20T10:15:00+00:00: <b>x</b>."))
    body = card.body_html(stopped)
    # When, beside the state word, in the dashboard's one clock form; the
    # backend's lead under it as it is (review of B4, finding 2).
    assert (r.status_mark("neutral", "Stopped", as_chip=True)
            + f' <span class="shep-dx-when">{r.bound_html("at 10:15:00 UTC")}</span></p>') in body
    assert ('<p class="shep-dx-line shep-dx-reason">By &lt;img src=x onerror=alert(1)&gt;</p>'
            in body)
    assert "&lt;b&gt;x&lt;/b&gt;" in body and "<img" not in body and "<b>x" not in body
    # After a stop, the way back to research (Research › Training).
    assert f'data-key="research" aria-label="Back to research: open Research › Training">' \
           f'{r.e(card.BACK_TO_RESEARCH)}</button>' in body
    assert card.serving_state(stopped["status"]) == ("stopped", "Stopped")

    holder = ("CUDA inference is refused: the GPU is in use by a training job (train_model.py, "
              "pid 4321, since 10:12 UTC). Load again once it has ended")
    refused = _state(root, status=_nothing_served(
        _not_serving("load_refused", holder, "2026-10-20T10:16:00+00:00"),
        f"No model is loaded: the last load was refused at 2026-10-20T10:16:00+00:00: {holder}. "
        "An operator loads one …"))
    body = card.body_html(refused)
    # The time is the refusal's, beside its state: never after the backend's
    # sentence, where it read as when to load again.
    assert (r.status_mark("error", "Load refused", as_chip=True)
            + f' <span class="shep-dx-when">{r.bound_html("at 10:16:00 UTC")}</span></p>') in body
    assert f'<p class="shep-dx-line shep-dx-reason">{r.e(holder)}</p>' in body
    visible = re.sub(r"<details.*?</details>", "", body, flags=re.S)
    assert "ended (10:16:00 UTC)" not in body and visible.count("10:16:00") == 1
    assert card.BACK_TO_RESEARCH not in body
    startup = _nothing_served(_not_serving("startup_refused", "At start-up: it could not be "
                                           "initialized"), "A pipeline is configured …")
    assert card.serving_state(startup) == ("refused", "Load refused")

    loading = _state(root, status=_nothing_served(
        _not_serving("loading", "No diagnosis can be produced until the load publishes a model"),
        "No model is loaded yet: a load is in progress.", loading=True))
    body = card.body_html(loading)
    assert "Loading" in body and "shep-spinner" in body
    assert "until the load publishes a model</p>" in body

    serving = _state(root, status=_status(root, serving="serving", loading=False, in_flight=0,
                                          not_serving_reason=None))
    body = card.body_html(serving)
    assert r.status_mark("ok", "Serving") in body
    assert "shep-dx-reason" not in body and "Details ›" not in body
    assert not card.run_blocked(serving) and card.stop_offered(serving)
    # A load while a model serves is the server's Loading beside Serving:
    # said once, by the server, never by a line of the page's own.
    reloading = _state(root, status=_status(root, loading=True))
    body = card.body_html(reloading)
    assert f'{r.status_mark("ok", "Serving")} {r.status_mark("running", "Loading")}' in body
    assert card.loading_too(reloading["status"]) and not card.loading_too(never["status"])

    stopping = _state(root, status=_status(
        root, serving="stopping", loading=False, in_flight=2,
        not_serving_reason="Inference is stopping: the diagnoses already accepted finish.",
        not_serving=_not_serving("stopping", "The diagnoses already accepted finish; new ones "
                                             "are refused")))
    body = card.body_html(stopping)
    assert "Stopping · 2 in flight" in body and "shep-tag-amber" in body
    assert "The diagnoses already accepted finish; new ones are refused</p>" in body
    # Its model still has the card's own Details ›: no second one here.
    assert "shep-dx-why-more" not in body
    assert card.run_blocked(stopping) and card.stopping(stopping)
    assert not card.stop_offered(stopping)


def test_no_model_loaded_is_said_once_on_the_card_with_its_one_action(root):
    """B4 (1): nothing served is said once, by the card's state, with its one
    action (Load a model…); Run Diagnosis' reason refers to it, the results
    panel says "No result yet" once and the identity drawer says the card
    says why, never "no model loaded" again."""
    from src.webui.components import diagnosis_panel as dp

    state = _state(root, status=_nothing_served(
        _not_serving("not_loaded", "Nothing has been loaded since the service started"),
        NEVER_LOADED))
    out = dp.card_outputs(state, None, "idle")
    page = " ".join(str(v) for k, v in out.items() if k != "card_state")
    visible = re.sub(r"<details.*?</details>|<[^>]+>", " ", page, flags=re.S)
    assert len(re.findall(r"(?i)no model (is )?loaded", visible)) == 0
    assert visible.count("Not loaded") == 1
    assert out["change_btn"]["value"] == "Load a model…"
    assert dp.RUN_DISABLED_NO_MODEL == r.need_words("load a model first")
    assert dp.RUN_DISABLED_NO_MODEL in out["run_reason"]
    assert out["results_body"].count("No result yet") == 1
    assert "No result yet" not in dp.results_header_html(None)
    assert "no model" not in card.served_facts_html(state).lower()


def test_a_stop_after_a_serving_read_is_said_by_the_state_never_by_a_change_notice(root):
    """Review of B4 (finding 1): the path every stop takes, a serving read
    then a stopped one through `advance`, says the stop once on the card:
    its state with the backend's who and when; no "Model changed … now
    none" notice repeats it, and one raised by an earlier load goes, since
    its "now" is no longer served. The stop's own answer (its notice) and
    Run's one reason stay the stop's and Run's."""
    from types import SimpleNamespace

    from src.api.routes.pipeline import PipelineStatusResponse, PipelineStopResponse
    from src.webui.components import diagnosis_panel as dp

    serving = _state(root, open_checkpoints=False)
    sha = card.served_checkpoint_sha(serving["status"])
    stopped_status = _nothing_served(
        _not_serving("stopped", "By an operator", "2026-10-20T10:15:30+00:00", sha[:12]),
        "Inference was stopped by an operator at 2026-10-20T10:15:30+00:00: model "
        f"{sha[:12]} is no longer loaded, so no diagnosis can be produced. An operator loads "
        "one with “Load a model…”.")
    later = datetime(2026, 10, 20, 10, 15, 40)
    stopped = card.advance(serving, stopped_status, None, now=later, operator=True,
                           d8_short=None, open_checkpoints=False)
    assert stopped["change"] is None

    def stop(request):
        return PipelineStopResponse(
            success=True, released=True,
            message=f"Inference stopped: 0 accepted request(s) finished first, then model "
                    f"{sha[:12]} and its graph were released. New diagnoses are refused until "
                    "a model is loaded.",
            status=PipelineStatusResponse(initialized=False))

    done = dp.confirm_stop_inference(SimpleNamespace(allowed=True), {"sha256": sha}, stop=stop,
                                     resources={"gpu": {"available": False}, "ram": {},
                                                "unified_memory": False})
    out = dp.card_outputs(stopped, None, "idle", stop=done["stop_asked"])
    shown = " ".join(str(out[k]) for k in ("card_body", "run_reason")) + done["stop_notice"]
    visible = " ".join(re.sub(r"<details.*?</details>|<[^>]+>", " ", shown, flags=re.S).split())
    assert "Model changed" not in visible and "now none" not in visible
    assert visible.count("Stopped") == 1 and visible.count("10:15:30 UTC") == 1
    assert visible.count("Inference stopped:") == 1
    assert visible.count(dp.RUN_DISABLED_NO_MODEL) == 1
    assert not re.search(r"(?i)no model (is )?loaded", visible)

    # A notice an earlier load raised goes with the stop: its "now" model is
    # no longer served, and the state says what is.
    loaded = card.advance(serving, _status(root, "model-12.pt", NEWER), None, now=later,
                          operator=True, d8_short=None, open_checkpoints=False)
    assert loaded["change"]["now"] == root["shas"]["model-12.pt"][:12]
    after = card.advance(loaded, stopped_status, None, now=later, operator=True,
                         d8_short=None, open_checkpoints=False)
    assert after["change"] is None and "Model changed" not in card.body_html(after)
    # A model loaded after nothing was served is a change, "was none".
    again = card.advance(after, _status(root), None, now=later, operator=True, d8_short=None,
                         open_checkpoints=False)
    assert again["change"]["was"] == "none" and again["change"]["now"] == sha[:12]


def test_stop_inference_is_offered_while_a_model_serves_and_locked_for_a_read_only_request(
        root):
    serving = _status(root, serving="serving", loading=False, in_flight=0)
    operator = card.stop_button(_state(root, status=serving))
    assert operator == {"value": "■ Stop inference", "visible": True, "interactive": True}
    read_only = card.stop_button(_state(root, status=serving, operator=False))
    assert read_only == {"value": "🔒 ■ Stop inference", "visible": True, "interactive": False}
    nothing = card.stop_button(_state(root, status={"initialized": False}))
    assert nothing["visible"] is False
    failed = card.advance(_state(root, status=serving), None, "timed out (5 s)", now=NOW,
                          operator=True, d8_short=None, open_checkpoints=False)
    assert card.stop_button(failed)["visible"] is False, "a read that failed offers no stop"
