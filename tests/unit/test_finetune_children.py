"""Several finetune children from one base, in sequence, through the one job
runner (README §1, "Children never chain"; contract §9.3 hazard 6).

`start_finetune` checks the parent once (a base with weights, the digest the
caller showed) and every task, setting name and setting value before anything
starts, then runs one training job per task, in order, each its own run with
its own record, status, failure and cancellation; the runner holds no second
queue or lock. Between children the slot's rules decide: when the GPU lock is
held elsewhere or the backend is stopping, the remaining children are refused
and say why. A failed child does not stop its siblings, and what fails in
starting one never stops the monitor; a stop ends the running child (shown
"stopping" meanwhile) and cancels the queued ones, also when the child had
just ended on its own; either way the stop names the cancelled children. Each
child is bound to the parent's digest and given only the settings asked for,
so the task's recipe fills the rest. A parent trained on another graph than
the workspace's, and a gene or patients-like-me task whose functional fixture
is absent or derived from another build, are refused before any child starts
(decision 3). A new base run through `start_training` is checked by the same
settings helper and filed under its spec's encoder kind, never the ShepherdGNN
default (G1, G6). A bundle parent is previewed for resume by its own record
version and filed under its encoder, and the job started for it trains.

Module: tests/unit/test_finetune_children.py
"""
from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

import pytest
import yaml

pytest.importorskip("fastapi")
torch = pytest.importorskip("torch")

import src.api.services.training_manager as tm  # noqa: E402
from src.api.services.training_manager import FinetuneInputs, TrainingManager  # noqa: E402
from src.utils.fingerprint import file_sha256  # noqa: E402
from tests.fixtures.job_processes import FakeProcess  # noqa: E402
from tests.unit.test_job_runner import Popens  # noqa: E402
from tests.unit.test_task_first_selection import BASE_RUN, _put, _record_payload  # noqa: E402


@pytest.fixture(autouse=True)
def _no_device_setting(monkeypatch):
    monkeypatch.delenv("SHEPHERD_DEVICE", raising=False)


@pytest.fixture
def popen(monkeypatch):
    holder = {}

    def install(*processes):
        holder["popen"] = Popens(*processes)
        monkeypatch.setattr("subprocess.Popen", holder["popen"])
        return holder["popen"]

    yield install
    for process in holder.get("popen", Popens()).queue:
        process.finish(0)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One generated workspace, its manifest binding its graph, built once."""
    from tests.fixtures.generated_workspace import write_generated_workspace

    root, _manifest = write_generated_workspace(tmp_path_factory.mktemp("built") / "ws",
                                                train_ids=[1, 2], val_ids=[3])
    return root


def _trained_on(workspace, payload):
    """`payload` recording the workspace's graph as the one it trained on."""
    from src.kg.artifacts import read_split_manifest

    kg = read_split_manifest(workspace).manifest["artifacts"]["kg"]
    return {**payload, "data_roles": {**payload["data_roles"], "kg": kg}}


def _derive_fixture(workspace, manifest_sha256=None):
    """A functional fixture record bound to this build of the workspace, or to
    the build `manifest_sha256` names, through the fixture's own publisher."""
    from src.kg.artifacts import read_split_manifest
    from src.kg.task_fixture import publish_gene_fixture

    sha = manifest_sha256 or read_split_manifest(workspace).identity.sha256
    publish_gene_fixture(workspace, {"train": [], "val": []},
                         {"workspace": {"split_manifest": sha}}, replace=True)


@pytest.fixture
def base(tmp_path, built):
    """A workspace with a functional fixture derived for it, holding one base
    checkpoint trained on its graph and one disease child."""
    workspace = tmp_path / "ws"
    shutil.copytree(built, workspace)
    _derive_fixture(workspace)
    path = _put(workspace, "gatv2", BASE_RUN, _trained_on(workspace, _record_payload()), 100)
    child = _put(workspace, "gatv2", "20261002-000000_disease_bbbbbb",
                 _trained_on(workspace, _record_payload(
                     "disease", parent={"sha256": file_sha256(path), "run": BASE_RUN})), 200)
    return workspace, path, child


#: The base here has one encoder layer (`_base_spec`), so each child samples
#: one hop, as its process requires and the start checks before any child
#: starts (`hops_problem`, decision S4); the tasks' reference lists have three.
ONE_HOP = {"num_neighbors": [3]}


def _inputs(base, *tasks, **kw):
    workspace, path, _ = base
    fields = dict(data_dir=str(workspace), finetune_from=str(path), tasks=tasks, device="cpu")
    fields.update(kw)
    fields["settings"] = {**ONE_HOP, **kw.get("settings", {})}
    return FinetuneInputs(**fields)


def _wait(predicate, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.01)


def _children(manager):
    return [(c["task"], c["status"]) for c in manager.get_status()["finetune"]["children"]]


def _config(argv):
    return yaml.safe_load(Path(argv[argv.index("--config") + 1]).read_text())


def test_children_run_in_order_and_a_failure_does_not_stop_its_siblings(base, popen):
    first, second, third = FakeProcess(pid=1), FakeProcess(pid=2), FakeProcess(pid=3)
    calls = popen(first, second, third)
    manager = TrainingManager()
    started = manager.start_finetune(_inputs(base, "disease", "gene", "patients_like_me",
                                             settings={"num_epochs": 2}))
    assert started["success"], started
    assert _children(manager) == [("disease", "running"), ("gene", "queued"),
                                  ("patients_like_me", "queued")]
    sha = file_sha256(base[1])
    argv = calls.calls[0]
    assert argv[argv.index("--expect-parent-sha256") + 1] == sha
    config = _config(argv)
    assert config == {"data_dir": str(base[0]), "learning_stage": "finetune", "task": "disease",
                      "finetune_from": str(base[1]), "device": "cpu", "num_epochs": 2,
                      **ONE_HOP, "run_dir": config["run_dir"]}, (
        "only what was asked: the recipe fills the rest")
    assert "/runs/gatv2/" in config["run_dir"], "filed under the parent's encoder"

    first.finish(1)  # the disease child fails ...
    _wait(lambda: len(calls.calls) == 2)
    assert _children(manager)[:2] == [("disease", "failed"), ("gene", "running")]
    assert _config(calls.calls[1])["task"] == "gene"
    second.finish(0)  # ... and its siblings still run
    _wait(lambda: len(calls.calls) == 3)
    third.finish(0)
    _wait(lambda: manager.active_job() is None)
    status = manager.get_status()["finetune"]
    assert [(c["task"], c["status"]) for c in status["children"]] == [
        ("disease", "failed"), ("gene", "completed"), ("patients_like_me", "completed")]
    assert status["parent_sha256"] == sha and status["cancelled"] is False
    runs = {c["run_dir"] for c in status["children"]}
    assert len(runs) == 3, "each child is its own run"
    # The status carries the settings the start gave every child, as sent.
    assert status["settings"] == {"num_epochs": 2, **ONE_HOP}


def test_the_status_carries_the_starts_freeze_and_every_child_is_given_it(base, popen):
    """Ops-wiring round, decision F1: the frozen-backbone control is an
    ordinary Fine-tune start whose settings hold the freeze; every child's
    configuration has it, and the runner's status shows it (the Fine-tune
    card's "Graph backbone"), its own record of the start, never a second
    store. The status is a copy: changing it changes nothing held."""
    first, second = FakeProcess(pid=1), FakeProcess(pid=2)
    calls = popen(first, second)
    manager = TrainingManager()
    started = manager.start_finetune(_inputs(base, "disease", "gene",
                                             settings={"frozen_parts": "graph_side"}))
    assert started["success"], started
    assert started["finetune"]["settings"] == {"frozen_parts": "graph_side", **ONE_HOP}
    assert _config(calls.calls[0])["frozen_parts"] == "graph_side"
    status = manager.get_status()["finetune"]
    status["settings"]["frozen_parts"] = "none"
    assert manager.get_status()["finetune"]["settings"]["frozen_parts"] == "graph_side"
    first.finish(0)
    _wait(lambda: len(calls.calls) == 2)
    assert _config(calls.calls[1])["frozen_parts"] == "graph_side"
    second.finish(0)
    _wait(lambda: manager.active_job() is None)


def test_a_stop_ends_the_running_child_and_cancels_the_queued_ones(base, popen):
    first = FakeProcess(pid=1)
    calls = popen(first, FakeProcess(pid=2))
    manager = TrainingManager()
    assert manager.start_finetune(_inputs(base, "disease", "gene"))["success"]
    stopped = manager.stop_training()
    assert stopped["success"] and stopped["status"] == "stopped"
    assert stopped["cancelled_children"] == ["gene"], "a normal stop names them too (G7)"
    _wait(lambda: manager.active_job() is None)
    assert _children(manager) == [("disease", "stopped"), ("gene", "cancelled")]
    assert manager.get_status()["finetune"]["cancelled"] is True
    assert len(calls.calls) == 1, "no queued child starts after a stop"


def test_the_gpu_lock_taken_between_children_refuses_the_rest(base, popen, monkeypatch):
    first = FakeProcess(pid=1)
    calls = popen(first, FakeProcess(pid=2))
    manager = TrainingManager()
    assert manager.start_finetune(_inputs(base, "disease", "gene"))["success"]
    monkeypatch.setattr(tm, "lock_state", lambda: {"problem": None, "path": "/x/gpu.lock",
                                                   "held_by": "pid 999 (a CLI run)",
                                                   "holder": None})
    first.finish(0)
    _wait(lambda: manager.active_job() is None)
    children = manager.get_status()["finetune"]["children"]
    assert [(c["task"], c["status"]) for c in children] == [("disease", "completed"),
                                                           ("gene", "refused")]
    assert "pid 999 (a CLI run)" in children[1]["error"]
    assert len(calls.calls) == 1


def test_the_backend_stopping_between_children_refuses_the_rest(base, popen):
    first = FakeProcess(pid=1)
    calls = popen(first, FakeProcess(pid=2))
    manager = TrainingManager()
    assert manager.start_finetune(_inputs(base, "disease", "gene"))["success"]
    manager.close()
    first.finish(0)
    _wait(lambda: manager.active_job() is None)
    children = manager.get_status()["finetune"]["children"]
    assert [(c["task"], c["status"]) for c in children] == [("disease", "completed"),
                                                           ("gene", "refused")]
    assert children[1]["error"] == TrainingManager.STOPPING and len(calls.calls) == 1


def test_a_stop_after_the_child_ended_on_its_own_still_cancels_the_queue(base, popen):
    """The stop arrives while the monitor is still reading the ended child: it
    stopped nothing, but cancelled the queued children, and says both."""
    import threading

    first = FakeProcess(pid=1)
    calls = popen(first, FakeProcess(pid=2), FakeProcess(pid=3))
    manager = TrainingManager()
    assert manager.start_finetune(_inputs(base, "disease", "gene", "patients_like_me"))["success"]
    gate = threading.Event()
    manager._end_group = lambda job: gate.wait(10)
    first.finish(0)
    answer = {}
    stopper = threading.Thread(target=lambda: answer.update(manager.stop_training()))
    stopper.start()
    _wait(lambda: manager.get_status()["finetune"]["cancelled"])
    gate.set()
    stopper.join(10)
    assert answer["success"] is True and answer["status"] == "completed"
    assert answer["cancelled_children"] == ["gene", "patients_like_me"]
    assert "had already ended on its own" in answer["message"]
    assert answer["message"].endswith(
        "The queued children (gene, patients_like_me) were cancelled.")
    _wait(lambda: manager.active_job() is None)
    assert _children(manager) == [("disease", "completed"), ("gene", "cancelled"),
                                  ("patients_like_me", "cancelled")]
    assert len(calls.calls) == 1


def test_a_child_being_stopped_shows_stopping(base, popen):
    first = FakeProcess(pid=1)
    popen(first, FakeProcess(pid=2))
    manager = TrainingManager()
    assert manager.start_finetune(_inputs(base, "disease", "gene"))["success"]
    seen = []

    def end_process(job, process):
        seen.append(_children(manager))
        process.finish(-2)

    manager._end_process = end_process
    assert manager.stop_training()["success"]
    assert seen == [[("disease", "stopping"), ("gene", "cancelled")]]
    assert _children(manager) == [("disease", "stopped"), ("gene", "cancelled")]


def test_what_fails_in_starting_a_child_never_stops_the_monitor(base, popen, monkeypatch):
    """A configuration that cannot be written fails that child, and the next
    still starts; an error raised while starting one refuses the rest. Either
    way the job ends and frees the slot."""
    first, third = FakeProcess(pid=1), FakeProcess(pid=3)
    calls = popen(first, third)
    manager = TrainingManager()
    assert manager.start_finetune(_inputs(base, "disease", "gene", "patients_like_me"))["success"]
    real, made = tm.tempfile.mkstemp, []

    def mkstemp(*args, **kwargs):
        made.append(1)
        if len(made) == 1:
            raise OSError(28, "No space left on device")
        return real(*args, **kwargs)

    monkeypatch.setattr(tm.tempfile, "mkstemp", mkstemp)
    first.finish(0)
    _wait(lambda: len(calls.calls) == 2)
    children = manager.get_status()["finetune"]["children"]
    assert [(c["task"], c["status"]) for c in children] == [
        ("disease", "completed"), ("gene", "failed"), ("patients_like_me", "running")]
    # The words of a process that could not be started (S7-R2, fix round 1, F1); it read
    # "Its configuration could not be written ([Errno 28] No space left on device)."
    assert children[1]["error"] == NOT_STARTED
    third.finish(0)
    _wait(lambda: manager.active_job() is None)

    broken = FakeProcess(pid=4)
    calls = popen(broken)
    manager = TrainingManager()
    assert manager.start_finetune(_inputs(base, "disease", "gene"))["success"]

    def launch(sequence, child):
        raise RuntimeError("the run directory vanished")

    manager._launch_child_locked = launch
    broken.finish(0)
    _wait(lambda: manager.active_job() is None)
    children = manager.get_status()["finetune"]["children"]
    assert [(c["task"], c["status"]) for c in children] == [("disease", "completed"),
                                                           ("gene", "refused")]
    # Said in the shared words, its text in the service log (the WebUI skill's §9b; NEW-2).
    assert f"could not be started ({tm.UNEXPECTED_IN_LOG})" in children[1]["error"]
    assert "the run directory vanished" not in children[1]["error"]
    assert manager.get_status()["status"] == "completed"


#: What a training job whose process could not be started says, by the cause's class
#: (Codex's review of 768e217f, S7-R2): the system's own text is in the service log only.
OPEN_FILES = ("The server has too many open files, so training did not start. Ask the "
              "administrator to check the open-file limit, then try again.")
NOT_STARTED = ("The server could not start the process for training. Ask the administrator "
               "to check the service log for the cause, then try again.")


@pytest.mark.parametrize("before", ["a completed child", "a completed training"])
def test_a_job_whose_process_cannot_start_shows_no_run_and_no_epoch_of_the_job_before(
        base, popen, monkeypatch, before):
    """BACKLOG 117 (fix round 1, F3): a training job whose process the system
    refused (`Popen` raised: too many open files) has no run directory and
    completed no epoch. Its status read the run started before it, a
    Fine-tune's previous child or a plain training, with that run's epochs and
    request: "FAILED · 3 of 3 epochs completed", "Training failed (3 of 3
    epochs completed): The training process could not be started: …"."""
    from src.webui.components import training_console as tc
    from tests.fixtures.logged_run import log_epochs
    from tests.unit.test_training_api import _http_status

    def refused(argv, **kwargs):
        raise OSError(24, "Too many open files")

    first = FakeProcess(pid=1)
    popen(first)
    manager = TrainingManager()
    if before == "a completed child":
        assert manager.start_finetune(_inputs(base, "disease", "gene",
                                              settings={"num_epochs": 3}))["success"]
    else:
        assert manager.start_training({"data_dir": str(base[0]), "learning_stage": "base",
                                       "device": "cpu", "num_epochs": 3})["success"]
    earlier = manager.get_status()
    log_epochs(Path(earlier["run_dir"]), total=3, batches=8, completed=3)
    if before == "a completed child":
        monkeypatch.setattr("subprocess.Popen", refused)
        first.finish(0)  # the next child is started as this one ends
        _wait(lambda: _children(manager) == [("disease", "completed"), ("gene", "failed")])
    else:
        first.finish(0)
        _wait(lambda: manager.active_job() is None)
        assert manager.get_status()["current_epoch"] == 3
        monkeypatch.setattr("subprocess.Popen", refused)
        assert not manager.start_finetune(_inputs(base, "gene"))["success"]
    status = manager.get_status()
    assert status["status"] == "failed" and status["job_id"] != earlier["job_id"]
    assert (status["run_dir"], status.get("current_epoch")) == (None, None)
    assert status["config"]["task"] == "gene", "its own request"
    http = _http_status(manager, monkeypatch)
    assert (http["run_dir"], http["current_epoch"], http["config"]["task"]) == (None, None, "gene")
    assert tc.pill_state(status) == ("failed", "FAILED")
    banner, _key = tc._build_error_banner_payload(status, None)
    lead = re.search(r'<span class="shep-st-w shep-st-\w+">([^<]*)</span>', banner).group(1)
    # Its cause in our words (S7-R2); it read "… could not be started: [Errno 24] Too many
    # open files", the system's text.
    assert lead == f"Training failed: {OPEN_FILES.split('. ')[0]}."
    assert "Errno" not in banner


@pytest.mark.parametrize("tasks, refused_by", [
    (("patients_like_me",), "the system"),
    (("gene", "patients_like_me"), "the system"),
    (("patients_like_me",), "its run directory"),
], ids=["one task", "two tasks", "no run directory"])
def test_a_finetune_start_whose_first_child_cannot_start_shows_its_own_children(
        base, popen, monkeypatch, tasks, refused_by):
    """BACKLOG 117, fix round 2, N1: Fine-tune #1 (disease, gene) completed; the
    system refused the process of Fine-tune #2's first child. The status, the
    route and the Fine-tune card paired the new failed job with Fine-tune #1's
    children ("Disease ● Completed", "Gene ● Completed"), and the job read as no
    Fine-tune child, until the next start. They show the failed start's own
    children; the ones queued behind the first are cancelled. A child that
    failed before its job existed leaves the job shown, with its own start."""
    from src.webui.components import finetune_page as fp
    from tests.fixtures.logged_run import log_epochs
    from tests.unit.test_training_api import _http_status

    first, second = FakeProcess(pid=1), FakeProcess(pid=2)
    calls = popen(first, second)
    manager = TrainingManager()
    assert manager.start_finetune(_inputs(base, "disease", "gene",
                                          settings={"num_epochs": 3}))["success"]
    log_epochs(Path(manager.get_status()["run_dir"]), total=3, batches=8, completed=3)
    first.finish(0)
    _wait(lambda: len(calls.calls) == 2)
    log_epochs(Path(manager.get_status()["run_dir"]), total=3, batches=8, completed=3)
    second.finish(0)
    _wait(lambda: manager.active_job() is None)
    earlier = manager.get_status()
    earlier_children = [(c["task"], c["status"], c["job_id"])
                        for c in earlier["finetune"]["children"]]
    assert [child[:2] for child in earlier_children] == [("disease", "completed"),
                                                         ("gene", "completed")]

    def refused(*args, **kwargs):
        raise OSError(24, "Too many open files")

    monkeypatch.setattr("subprocess.Popen" if refused_by == "the system"
                        else "src.utils.checkpoint_paths.propose_run_dir", refused)
    answer = manager.start_finetune(_inputs(base, *tasks))
    assert (answer["success"], answer["status"]) == (False, "failed")
    status = manager.get_status()
    http = _http_status(manager, monkeypatch)
    children = [(c["task"], c["status"], c["job_id"]) for c in status["finetune"]["children"]]
    card = re.sub(r"<[^>]+>", " ", fp.job_card_html(status, operator=True))
    if refused_by == "its run directory":
        # No job of the new start exists: the job shown, and its start, stay #1's.
        assert (status["job_id"], status["status"]) == (earlier["job_id"], "completed")
        assert children == earlier_children
        assert manager.job_state("training") == (earlier["job_id"], "completed", True)
        assert http["finetune"] == status["finetune"]
        return
    assert status["status"] == "failed" and status["run_dir"] is None
    assert status["job_id"] not in {job for _task, _status, job in earlier_children}
    assert children == [(tasks[0], "failed", None)] + [
        (task, "cancelled", None) for task in tasks[1:]], "the failed start's own children"
    assert status["finetune"]["children"][0]["error"] == OPEN_FILES
    assert http["finetune"] == status["finetune"] and http["job_id"] == status["job_id"]
    assert manager.job_state("training") == (status["job_id"], "failed", True)
    assert "Completed" not in card and "Disease" not in card
    assert "Patients-like-me" in card and "Failed" in card


#: A text only the system's exception holds (S7-R2): no answer or page may say it.
MARKER = "S7R2_SYNTHETIC_REASON_5e1d"


@pytest.mark.parametrize("cause, said", [
    ("too many open files", OPEN_FILES),
    ("another OSError", NOT_STARTED),
    ("a ValueError", NOT_STARTED),
], ids=["EMFILE", "another OSError", "ValueError"])
@pytest.mark.parametrize("where", ["the first child", "a middle child", "a plain training"])
def test_a_process_that_cannot_start_says_its_cause_in_our_words_and_logs_the_systems(
        base, monkeypatch, caplog, where, cause, said):
    """Codex's review of 768e217f, S7-R2: the start branch every job shares said
    "The training process could not be started: <the exception's text>" in the
    start's reply, the job, the filtered status, both Fine-tune cards and the
    failure banner, so whatever the system's text held (a path, a limit, an
    argument) reached every reader. Each now says its cause's class in our words,
    the next step and where the details are; the exception's text is in the
    service log only. The rest is as it was: the first child Failed and the rest
    Cancelled with no run directory of the job before, a middle child Failed and
    the next one started, a plain training Failed with its own request; the
    banner says the message's next step in its line, never "Read its output under
    Details" of a job that printed nothing."""
    import errno
    import json
    import logging

    from src.webui.components import finetune_page as fp
    from src.webui.components import training_console as tc
    from tests.unit.test_training_api import _http_status

    raised = {"too many open files": OSError(errno.EMFILE, MARKER),
              "another OSError": OSError(errno.EACCES, MARKER),
              "a ValueError": ValueError(MARKER)}[cause]
    manager = TrainingManager()
    later = FakeProcess(pid=3)
    calls = []

    def refused(argv, **kwargs):
        calls.append(argv)
        if where == "a middle child" and len(calls) != 2:
            return first if len(calls) == 1 else later
        raise raised

    first = FakeProcess(pid=1)
    monkeypatch.setattr("subprocess.Popen", refused)
    try:
        with caplog.at_level(logging.ERROR):
            if where == "a plain training":
                reply = manager.start_training({"data_dir": str(base[0]),
                                                "learning_stage": "base", "device": "cpu",
                                                "num_epochs": 3})
            elif where == "the first child":
                reply = manager.start_finetune(_inputs(base, "disease", "gene"))
            else:
                reply = manager.start_finetune(_inputs(base, "disease", "gene",
                                                       "patients_like_me"))
                assert reply["success"], reply
                first.finish(0)  # the next child is started as this one ends
                _wait(lambda: len(calls) == 3)
        status = manager.get_status()
        if where == "a middle child":
            # The failed child's words; the one after it was still started.
            assert _children(manager) == [("disease", "completed"), ("gene", "failed"),
                                          ("patients_like_me", "running")]
            assert status["finetune"]["children"][1]["error"] == said
            assert status["status"] == "running" and not status.get("error_message")
        else:
            assert (reply["success"], reply["status"], reply["error"]) == (False, "failed", said)
            assert (status["status"], status["run_dir"], status["error_message"]) == (
                "failed", None, said)
            assert manager.job_state("training") == (status["job_id"], "failed",
                                                     where == "the first child")
        if where == "the first child":
            assert [(c["task"], c["status"], c["job_id"])
                    for c in status["finetune"]["children"]] == [
                ("disease", "failed", None), ("gene", "cancelled", None)]
            assert status["finetune"]["children"][0]["error"] == said
        if where == "a plain training":
            assert status["finetune"] is None and status["config"]["num_epochs"] == 3
        cards = {access: fp.job_card_html(status, operator=access == "operator")
                 for access in ("read-only", "operator")}
        banner, _key = tc._build_error_banner_payload(status, None)
        shown = {"reply": json.dumps(reply), "status": json.dumps(status, default=str),
                 "operator's status": json.dumps(_http_status(manager, monkeypatch)),
                 "read-only status": json.dumps(_http_status(manager, monkeypatch,
                                                             operator=False)),
                 **{f"{access} card": card for access, card in cards.items()},
                 "banner": banner or ""}
        assert [place for place, text in shown.items() if MARKER in text] == []
        assert MARKER in caplog.text, "the system's text is in the service log"
        if where != "a plain training":
            for card in cards.values():
                assert said in " ".join(re.sub(r"<[^>]+>", " ", card).split())
        if where == "a middle child":
            assert banner is None  # the job shown is the child started after it
        else:
            lead, step = said.split(". ", 1)
            assert re.search(r'<span class="shep-st-w shep-st-\w+">([^<]*)</span>',
                             banner).group(1) == f"Training failed: {lead}."
            assert f'<span class="shep-nb-then">{step}</span>' in banner
            assert "<details" not in banner and tc.FAILED_NEXT not in banner
    finally:
        later.finish(0)
        _wait(lambda: manager.active_job() is None)


@pytest.mark.parametrize("refused, cause, said", [
    *[(refused, cause, said)
      for refused in ("its configuration file", "its configuration's write", "its run directory")
      for cause, said in (("too many open files", OPEN_FILES), ("another OSError", NOT_STARTED))],
    # Not the system's: a fault of the write itself, in the same words (R2 fix round 2, N2).
    ("its configuration's write", "a fault", NOT_STARTED),
], ids=lambda value: {OPEN_FILES: "open-files words", NOT_STARTED: "not-started words"}.get(
    value, value))
@pytest.mark.parametrize("where", ["the first child", "a middle child"])
def test_a_child_the_system_refuses_before_its_process_says_its_cause_in_our_words(
        base, monkeypatch, caplog, where, refused, cause, said):
    """S7-R2, fix round 1 (F1 of the probe of `b7e3df87`): a Fine-tune child whose
    configuration file the system could not open (`tempfile.mkstemp`), or whose
    run directory it could not name (`propose_run_dir` raised an OSError), said
    "Its configuration could not be written ([Errno 24] Too many open files:
    '/tmp/…/train_config_x.yaml')." or the exception's text alone: in the
    start's 409 answer for the first child, in both Fine-tune cards for a middle
    one, and nothing in the service log. It says the words of a process that
    could not be started, by the cause's class; the exception's text is in the
    service log only. R2 fix round 2 (N2 of the probe of `3816d3be`): the same
    cause at the same file's write (`yaml.dump`) said "Its configuration could not
    be written (an unexpected error, written to the service log).", with no next
    step; it says the same words as at its opening, and a fault of the write
    itself the words of any other cause. Kept: a first child that failed before
    its job existed leaves the job and the start shown as they were (fix round 2,
    N1); a middle child Failed and the one after it started."""
    import errno
    import json
    import logging

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api.routes.training import router
    from src.webui.components import finetune_page as fp
    from src.webui.components import training_console as tc
    from tests.fixtures.operator_access import OPERATOR_BASE_URL, operator_mode
    from tests.unit.test_training_api import _http_status

    raised = {"too many open files": OSError(errno.EMFILE, "Too many open files",
                                             f"/tmp/{MARKER}/train_config_x.yaml"),
              "another OSError": OSError(errno.EACCES, MARKER),
              "a fault": yaml.representer.RepresenterError(MARKER)}[cause]
    refused_on = 1 if where == "the first child" else 2
    seen = {"run directory": 0, "configuration file": 0, "configuration's write": 0}
    real_mkstemp, real_dump = tm.tempfile.mkstemp, tm.yaml.dump
    from src.utils import checkpoint_paths

    real_propose = checkpoint_paths.propose_run_dir

    def mkstemp(*args, **kwargs):
        if kwargs.get("prefix") == "train_config_":
            seen["configuration file"] += 1
            if refused == "its configuration file" and seen["configuration file"] == refused_on:
                raise raised
        return real_mkstemp(*args, **kwargs)

    def dump(data, *args, **kwargs):
        if isinstance(data, dict) and data.get("learning_stage") == "finetune":
            seen["configuration's write"] += 1
            if refused == "its configuration's write" \
                    and seen["configuration's write"] == refused_on:
                raise raised
        return real_dump(data, *args, **kwargs)

    def propose_run_dir(*args, **kwargs):
        seen["run directory"] += 1
        if refused == "its run directory" and seen["run directory"] == refused_on:
            raise raised
        return real_propose(*args, **kwargs)

    monkeypatch.setattr(tm.tempfile, "mkstemp", mkstemp)
    monkeypatch.setattr(tm.yaml, "dump", dump)
    monkeypatch.setattr(checkpoint_paths, "propose_run_dir", propose_run_dir)
    first, later = FakeProcess(pid=1), FakeProcess(pid=3)
    calls = Popens(first, later)
    monkeypatch.setattr("subprocess.Popen", calls)
    manager = TrainingManager()
    try:
        with caplog.at_level(logging.ERROR):
            if where == "the first child":
                # Through the route, as the Fine-tune page's Start reaches it.
                monkeypatch.setattr("src.api.routes.training.training_manager", manager)
                operator_mode(monkeypatch)
                app = FastAPI()
                app.include_router(router, prefix="/api/v1")
                answer = TestClient(app, base_url=OPERATOR_BASE_URL).post(
                    "/api/v1/training/finetune",
                    json={"data_dir": str(base[0]), "finetune_from": str(base[1]),
                          "tasks": ["disease", "gene"], "device": "cpu",
                          "settings": ONE_HOP})
                reply = answer.json()
                assert answer.status_code == 409 and said in json.dumps(reply), reply
                assert calls.calls == [], "no process was started"
            else:
                reply = manager.start_finetune(_inputs(base, "disease", "gene",
                                                       "patients_like_me"))
                assert reply["success"], reply
                first.finish(0)  # the next child is started as this one ends
                _wait(lambda: len(calls.calls) == 2)
        status = manager.get_status()
        if where == "a middle child":
            assert _children(manager) == [("disease", "completed"), ("gene", "failed"),
                                          ("patients_like_me", "running")]
            assert status["finetune"]["children"][1]["error"] == said
            assert status["status"] == "running" and not status.get("error_message")
        else:
            # No job of this start exists: the job and the start shown stay as they were.
            assert (status["status"], status["job_id"], status["finetune"]) == ("idle", None, None)
        cards = {access: fp.job_card_html(status, operator=access == "operator")
                 for access in ("read-only", "operator")}
        banner, _key = tc._build_error_banner_payload(status, None)
        shown = {"reply": json.dumps(reply), "status": json.dumps(status, default=str),
                 "operator's status": json.dumps(_http_status(manager, monkeypatch)),
                 "read-only status": json.dumps(_http_status(manager, monkeypatch,
                                                             operator=False)),
                 **{f"{access} card": card for access, card in cards.items()},
                 "banner": banner or ""}
        assert [place for place, text in shown.items()
                if MARKER in text or "Errno" in text or "Too many open files" in text] == []
        assert MARKER in caplog.text, "the system's text is in the service log"
        if where == "a middle child":
            for card in cards.values():
                assert said in " ".join(re.sub(r"<[^>]+>", " ", card).split())
            assert banner is None  # the job shown is the child started after it
    finally:
        later.finish(0)
        _wait(lambda: manager.active_job() is None)


@pytest.mark.parametrize("cause, said", [
    ("too many open files", OPEN_FILES),
    # No process was tried: another cause says the lock was not checked (the probe of
    # `db264a3a`, O2).
    ("another OSError", "The server could not check the GPU lock, so training did not "
                        "start. Ask the administrator to check the service log for the "
                        "cause, then try again."),
], ids=["EMFILE", "another OSError"])
@pytest.mark.parametrize("where", ["the first child", "a middle child"])
def test_a_child_refused_at_the_gpu_locks_check_by_the_system_says_its_cause_in_our_words(
        base, monkeypatch, caplog, where, cause, said):
    """BACKLOG 117, R2 fix round 2 (N1 of the probe of `3816d3be`): with no descriptor
    free, the first step of a Fine-tune start, and of the next child's, that fails is the
    GPU lock's own check (`gpu_lock._held` opens the lock file), never the configuration
    file or the process. Its refusal said "The GPU lock cannot be used: the GPU lock <path>
    cannot be checked ([Errno 24] Too many open files: '<path>') Nothing was started."
    in the first child's 409 answer and its "Not started: ", and for a middle child on
    every child after it, "Refused" in both Fine-tune cards and the status, read-only and
    operator, while the service log had nothing. Each says the words of a start the server
    could not make, by the cause's class, as a refused process does; the status's lock
    says its class and the next step; the system's text is in the service log only. Kept:
    the slot's refusal refuses every child after it, and no process is started; a first
    child refused leaves the job and the start shown as they were."""
    import errno
    import json
    import logging
    import os

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api.routes.training import router
    from src.utils import gpu_lock
    from src.webui.components import finetune_page as fp
    from src.webui.components import training_console as tc
    from tests.fixtures.operator_access import (
        OPERATOR_BASE_URL,
        gradio_request,
        operator_mode,
    )
    from tests.unit.test_training_api import _http_status

    code = errno.EMFILE if cause == "too many open files" else errno.EACCES
    real_held, armed = gpu_lock._held, {"on": False}

    def held(path):
        if armed["on"]:
            raise OSError(code, os.strerror(code), f"/srv/{MARKER}/{gpu_lock.LOCK_FILE_NAME}")
        return real_held(path)

    monkeypatch.setattr(gpu_lock, "_held", held)
    first = FakeProcess(pid=1)
    calls = Popens(first)
    monkeypatch.setattr("subprocess.Popen", calls)
    manager = TrainingManager()
    try:
        with caplog.at_level(logging.WARNING):
            if where == "the first child":
                # Through the route, as the Fine-tune page's Start reaches it.
                armed["on"] = True
                monkeypatch.setattr("src.api.routes.training.training_manager", manager)
                operator_mode(monkeypatch)
                app = FastAPI()
                app.include_router(router, prefix="/api/v1")
                answer = TestClient(app, base_url=OPERATOR_BASE_URL).post(
                    "/api/v1/training/finetune",
                    json={"data_dir": str(base[0]), "finetune_from": str(base[1]),
                          "tasks": ["disease", "gene"], "device": "cpu",
                          "settings": ONE_HOP})
                reply = answer.json()
                assert (answer.status_code, reply) == (409, {"detail": said})
                assert tc.not_started(reply["detail"]) == f"Not started: {said}"
                assert calls.calls == [], "no process was started"
            else:
                reply = manager.start_finetune(_inputs(base, "disease", "gene",
                                                       "patients_like_me"))
                assert reply["success"], reply
                armed["on"] = True  # the system refuses it from here on
                first.finish(0)  # the next child is started, or refused, as this one ends
                _wait(lambda: manager.get_status()["finetune"]["children"][1]["status"]
                      != "queued")
            status = manager.get_status()
            shown = {"reply": json.dumps(reply), "status": json.dumps(status, default=str),
                     "operator's status": json.dumps(_http_status(manager, monkeypatch)),
                     "read-only status": json.dumps(_http_status(manager, monkeypatch,
                                                                 operator=False))}
            cards = {access: fp.job_card_html(status, operator=access == "operator")
                     for access in ("read-only", "operator")}
            banner, _key = tc._build_error_banner_payload(status, None)
            shown.update({f"{access} card": card for access, card in cards.items()},
                         banner=banner or "")
            monkeypatch.setattr(tc, "training_manager", manager)
            monkeypatch.setattr(tc, "_get_pyg_warning", lambda: None)
            for access in ("read-only", "operator"):
                if access == "read-only":
                    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)
                else:
                    operator_mode(monkeypatch)
                request = gradio_request()
                assert tc.operator_access(request).allowed is (access == "operator")
                shown[f"{access} run bar"] = json.dumps(
                    tc.render(None, {}, {}, [], request)["pieces"], default=str)
        if where == "a middle child":
            assert _children(manager) == [("disease", "completed"), ("gene", "refused"),
                                          ("patients_like_me", "refused")]
            assert [c["error"] for c in status["finetune"]["children"][1:]] == [said, said]
            assert (status["status"], status["job_id"]) == ("completed",
                                                            manager._last["training"].job_id)
            assert len(calls.calls) == 1, "no child after it was started"
            for card in cards.values():
                assert said in " ".join(re.sub(r"<[^>]+>", " ", card).split())
            assert banner is None  # the job shown is the child that completed
        else:
            # No job of this start exists: the job and the start shown stay as they were.
            assert (status["status"], status["job_id"], status["finetune"]) == ("idle", None, None)
        assert [place for place, text in shown.items()
                if MARKER in text or "Errno" in text or os.strerror(code) in text] == []
        assert MARKER in caplog.text, "the system's text is in the service log"
        assert status["gpu"]["lock"]["refused_by_system"] == (
            "too_many_open_files" if code == errno.EMFILE else "other")
    finally:
        armed["on"] = False
        first.finish(0)
        _wait(lambda: manager.active_job() is None)


@pytest.mark.parametrize("errno_name", ["EMFILE", "EIO", "EACCES"])
def test_the_children_after_one_whose_saved_settings_the_system_refuses_say_its_class(
        base, tmp_path, monkeypatch, caplog, errno_name):
    """BACKLOG 120 (the probe of `db264a3a`, N4; Codex's review of 2026-12-19): with the
    workspaces folder saved in Settings, a middle child's start reads the saved settings
    file for the GPU lock's location; a read the system refused there made every child after
    it "Refused" with "The GPU lock cannot be used: The saved settings file <path> cannot be
    read (OSError: <the system's text>): … Fix it in Settings › Data locations. …" in the
    status and both Fine-tune cards, read-only and operator, logging nothing, and the next
    Fine-tune start was refused the same way from the cache. They say the class's words and
    next step, the system's text is in the service log only, and the next start, the cause
    gone, starts its first child."""
    import errno
    import json
    import logging
    import os

    from src.config import deployment_settings as ds
    from src.webui.components import finetune_page as fp
    from tests.fixtures.refused_reads import RefusedReads, rewrite
    from tests.unit.test_training_api import _http_status

    marker = f"S120_SYNTHETIC_CHILD_{errno_name}"
    code = getattr(errno, errno_name)
    root = base[0].parent
    settings = Path(os.environ[ds.ENV_SETTINGS_FILE])
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"format": ds.FORMAT, "applied": {"workspaces_root": str(root)},
                                    "saved": {"workspaces_root": str(root)}}))
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
    said = {
        "EMFILE": OPEN_FILES,
        "EIO": ("The server could not check the GPU lock, so training did not start. Ask the "
                "administrator to check the service log for the cause, then try again."),
        "EACCES": (f"The GPU lock cannot be checked: The saved settings file {settings} cannot "
                   "be read (permission to read it is denied): the workspaces folder is not known. "
                   "Ask the administrator to check the file's permissions, then try again. The "
                   "GPU lock under it cannot be checked either, so every managed GPU job is "
                   "refused until the file can be read. Nothing was started."),
    }[errno_name]
    first, later = FakeProcess(pid=1), FakeProcess(pid=2)
    calls = Popens(first, later)
    monkeypatch.setattr("subprocess.Popen", calls)
    manager = TrainingManager()
    refused = RefusedReads(monkeypatch, settings, code, marker, armed=False)
    try:
        with caplog.at_level(logging.WARNING):
            reply = manager.start_finetune(_inputs(base, "disease", "gene", "patients_like_me"))
            assert reply["success"], reply
            rewrite(settings)                         # Settings' write: a cold cache
            refused.armed = True
            first.finish(0)                           # the next child is started, or refused
            _wait(lambda: manager.get_status()["finetune"]["children"][1]["status"] != "queued")
        status = manager.get_status()
        shown = {"status": json.dumps(status, default=str),
                 "operator's status": json.dumps(_http_status(manager, monkeypatch)),
                 "read-only status": json.dumps(_http_status(manager, monkeypatch,
                                                             operator=False)),
                 **{f"{access} card": fp.job_card_html(status, operator=access == "operator")
                    for access in ("read-only", "operator")}}
        assert [place for place, text in shown.items()
                if marker in text or "Errno" in text or "OSError" in text
                or os.strerror(code) in text] == []
        assert _children(manager) == [("disease", "completed"), ("gene", "refused"),
                                      ("patients_like_me", "refused")]
        assert [c["error"] for c in status["finetune"]["children"][1:]] == [said, said]
        assert len(calls.calls) == 1, "no child after it was started"
        assert marker in caplog.text, "the system's text is in the service log"
        refused.armed = False
        again = manager.start_finetune(_inputs(base, "disease", "gene"))
        assert again["success"], again
        assert len(calls.calls) == 2, "the next start's first child was started"
    finally:
        refused.armed = False
        first.finish(0)
        later.finish(0)
        _wait(lambda: manager.active_job() is None)


#: Imported by `site` as a job's interpreter starts (on its PYTHONPATH): in that
#: process only, every read of one file (the saved settings file) is refused as
#: the system refuses it, with a marker standing where the system's text would be.
_OWN_READ_REFUSED = '''
import json, os, pathlib
_asked = os.environ.get("SHEPHERD_TEST_REFUSED_READ")
if _asked:
    _path, _code, _marker = json.loads(_asked)
    _real = pathlib.Path.read_bytes

    def _read_bytes(self):
        if str(self) == _path:
            raise OSError(_code, _marker, _path)
        return _real(self)

    pathlib.Path.read_bytes = _read_bytes
'''


@pytest.mark.parametrize("errno_name, words, step", [
    ("EIO", "the system could not read it", "check the service log for the cause"),
    ("ENFILE", "the server has too many open files", "check the open-file limit"),
    ("EACCES", "permission to read it is denied", "check the file's permissions"),
])
def test_a_job_whose_own_read_of_the_saved_settings_the_system_refuses_shows_none_of_its_text(
        base, tmp_path, monkeypatch, caplog, errno_name, words, step):
    """BACKLOG 120, fix round 2, G1 (the probe of wt/s120's f1f2057d): a GPU job's process
    reads the saved settings file itself (`train_model.py`'s write rule and GPU lock). When
    the system refused that read in the job's process only, its refusal was in the class's
    words, but the line the settings module logged there, "The saved settings file … cannot
    be read (OSError, errno 5): [Errno 5] <the system's text>: '<path>'", is the job's
    output, so the system's text reached the job's error message, the status for an
    operator and a read-only viewer, and the error banner's "Last error printed" (at
    `15176dfd`, the refusal line itself carried it). The line says the class; the
    exception goes under it as a logged traceback, which the job's tail says in one line
    and the service log keeps whole; the job fails with its refusal, in the class's words
    and step, as its last error."""
    import errno
    import json
    import logging
    import os

    from src.config import deployment_settings as ds
    from src.webui.components import training_console as tc
    from tests.unit.test_training_api import _http_status

    marker = f"S120_SYNTHETIC_OWN_READ_{errno_name}"
    code = getattr(errno, errno_name)
    root = base[0].parent
    settings = Path(os.environ[ds.ENV_SETTINGS_FILE])
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"format": ds.FORMAT, "applied": {"workspaces_root": str(root)},
                                    "saved": {"workspaces_root": str(root)}}))
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
    inject = tmp_path / "inject"
    inject.mkdir()
    (inject / "sitecustomize.py").write_text(_OWN_READ_REFUSED)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        part for part in (str(inject), os.environ.get("PYTHONPATH")) if part))
    monkeypatch.setenv("SHEPHERD_TEST_REFUSED_READ", json.dumps([str(settings), code, marker]))
    manager = TrainingManager()
    try:
        with caplog.at_level(logging.INFO):
            reply = manager.start_training({"data_dir": str(base[0]), "learning_stage": "base",
                                            "device": "cpu", "num_epochs": 1})
            assert reply["success"], reply                # the service's own read works
            _wait(lambda: manager.active_job() is None, 240)
        status = manager.get_status()
        banner, _key = tc._build_error_banner_payload(status, None)
        shown = {"status": json.dumps(status, default=str),
                 "operator's status": json.dumps(_http_status(manager, monkeypatch)),
                 "read-only status": json.dumps(_http_status(manager, monkeypatch,
                                                             operator=False)),
                 "banner": banner or ""}
        assert status["status"] == "failed", status
        assert [place for place, text in shown.items()
                if marker in text or "Errno" in text or os.strerror(code) in text] == []
        tail = status["error_message"].partition(tm.LAST_OUTPUT)[2].splitlines()
        last = tc.last_error_line(tail)
        assert last is not None and last.startswith("train_model: refused: "), tail
        assert f"({words})" in last and f"Ask the administrator to {step}, then try again." in (
            last), last
        assert marker in caplog.text, "the system's text is in the service log"
    finally:
        if manager.active_job() is not None:               # a test that failed: no orphan
            manager.stop_training()


@pytest.mark.parametrize("change, fragment", [
    (dict(tasks=()), "one to three tasks"),
    (dict(tasks=("disease", "disease")), "more than once"),
    (dict(tasks=("disease", "genes")), "'genes' is not a task"),
    (dict(settings={"candidate_sample_size": 8}, tasks=("disease", "gene")),
     "candidate_sample_size is not a setting every finetune of disease and gene reads, so it "
     "would not take effect (all of them read "),
    (dict(settings={"hidden_dim": 8}),
     "hidden_dim is not a setting a finetune for disease reads"),
    (dict(settings={"save_top_k": 0}), "save_top_k must be 1 or more, not 0."),
    (dict(settings={"warmup_steps": 5}), "warmup_steps is read only when scheduler_type is "
                                         "'cosine'"),
    (dict(settings={"num_neighbors": [3, 3]}), "The Disease child's hop list [3, 3] (stated) "
                                               "does not fit its base's encoder: num_neighbors "
                                               "needs 1 numbers"),
    (dict(settings={"num_epochs": 0}), "num_epochs must be between 1 and 10000, not 0."),
    (dict(settings={"learning_rate": "fast"}), "learning_rate must be a number, not 'fast'"),
    (dict(settings={"use_amp": "false"}), "use_amp must be true or false, not 'false'"),
    (dict(settings={"num_neighbors": [3, 0]}), "num_neighbors items must be 1 or more"),
    (dict(expected_parent_sha256="0" * 64), "changed since it was chosen"),
])
def test_a_finetune_is_refused_before_anything_starts(base, popen, change, fragment):
    calls = popen(FakeProcess(pid=1))
    manager = TrainingManager()
    fields = {"tasks": ("disease",), **change}
    refused = manager.start_finetune(_inputs(base, *fields.pop("tasks"), **fields))
    assert refused["success"] is False and fragment in refused["error"]
    assert "Nothing was started" in refused["error"]
    assert refused.get("invalid_settings", False) == ("settings" in change)
    assert calls.calls == [] and manager.get_status()["finetune"] is None


@pytest.mark.parametrize("fixture, fragment", [
    ("absent", "No gene task fixture"),
    ("another build", "derived from another build of this workspace"),
])
def test_a_fixture_task_is_refused_without_its_fixture_and_disease_alone_starts(
        base, popen, fixture, fragment):
    """Decision 3 (G5): a gene or patients-like-me child would fail in its own
    process while its siblings ran; the start refuses it before any child."""
    from src.kg.task_fixture import fixture_dir

    workspace = base[0]
    if fixture == "absent":
        shutil.rmtree(fixture_dir(workspace))
    else:
        _derive_fixture(workspace, "0" * 64)
    job = FakeProcess(pid=1)
    calls = popen(job)
    manager = TrainingManager()
    # The tasks named as every page names them (`caveats.TASK_NAMES`), never
    # by their ids (K6 closing review: "gene and patients_like_me train on …").
    for tasks, lead in ((("gene",), "Gene trains"),
                        (("disease", "patients_like_me"), "Patients-like-me trains"),
                        (("gene", "patients_like_me"), "Gene and Patients-like-me train")):
        refused = manager.start_finetune(_inputs(base, *tasks))
        assert refused["success"] is False and fragment in refused["error"]
        assert refused["error"].startswith(f"{lead} on the gene task's functional fixture: ")
        assert "patients_like_me" not in refused["error"] and "gene train" not in refused["error"]
        assert refused["error"].endswith("Nothing was started.")
    assert calls.calls == [] and manager.get_status()["finetune"] is None
    started = manager.start_finetune(_inputs(base, "disease"))
    assert started["success"], started
    assert _children(manager) == [("disease", "running")]
    job.finish(0)


def test_a_parent_trained_on_another_graph_is_refused_before_any_child_starts(base, popen):
    """Critic (a)1, README §8 refusal 7: the graph is compared at the start,
    not by each child's process one after another."""
    other = _put(base[0], "gatv2", "20261003-000000_base_cccccc", _record_payload(), 300)
    calls = popen(FakeProcess(pid=1))
    manager = TrainingManager()
    refused = manager.start_finetune(_inputs(base, "disease", "gene", finetune_from=str(other)))
    assert refused["success"] is False
    assert "was trained on another knowledge graph" in refused["error"]
    assert "Nothing was started" in refused["error"]
    assert calls.calls == [] and manager.get_status()["finetune"] is None


def test_a_new_base_run_is_filed_under_its_spec_encoder_with_only_what_was_sent(
        base, popen, monkeypatch):
    """G1: a base run named no conv type, so it was filed under the ShepherdGNN
    default ``runs/gat`` while its record said gatv2. Its configuration holds
    what was sent and nothing more, so the recipe fills the rest. A spec's own
    encoder kind is its layout key (a test-only declared double, two hops);
    a kind this build cannot build (`sage`) is refused before anything is
    spawned, in the builder's sentence (research comparison §4 invariant 2)."""
    import dataclasses

    from src.models.bundle import reference_spec
    from src.models.bundle.spec import encoder_not_built
    from tests.fixtures.capabilities import DoubleDeclaration, declare_encoder

    jobs = [FakeProcess(pid=1), FakeProcess(pid=2)]
    calls = popen(*jobs)
    manager = TrainingManager()
    sent = {"data_dir": str(base[0]), "learning_stage": "base", "device": "cpu",
            "num_epochs": 5, "run_name": "short"}
    started = manager.start_training(sent)
    assert started["success"], started
    assert "/runs/gatv2/" in started["run_dir"]
    config = _config(calls.calls[0])
    assert config == {**sent, "run_dir": started["run_dir"]}
    jobs[0].finish(0)
    _wait(lambda: manager.active_job() is None)

    spec = reference_spec("base")
    sage = dataclasses.replace(spec, encoder=dataclasses.replace(spec.encoder, kind="sage"))
    refused = manager.start_training({"data_dir": str(base[0]), "learning_stage": "base",
                                      "device": "cpu", "model_spec": sage.to_dict()})
    assert refused["success"] is False and refused["invalid_settings"] is True
    assert refused["error"] == f"{encoder_not_built('sage')}. Nothing was started."
    assert len(calls.calls) == 1 and not (base[0] / "runs" / "sage").exists()

    import src.utils.checkpoint_paths as checkpoint_paths
    from src.models.bundle import spec as spec_module

    # The run layout keys are the spec's encoder kinds, taken at import.
    declare_encoder(monkeypatch, DoubleDeclaration())
    monkeypatch.setattr(checkpoint_paths, "RUN_LAYOUT_KEYS", spec_module.ENCODER_KINDS)
    double = dataclasses.replace(spec, encoder=dataclasses.replace(spec.encoder, kind="double"))
    started = manager.start_training({"data_dir": str(base[0]), "learning_stage": "base",
                                      "device": "cpu", "model_spec": double.to_dict(),
                                      "num_neighbors": [15, 10]})
    assert started["success"], started
    assert "/runs/double/" in started["run_dir"], "the spec's own encoder kind"
    jobs[1].finish(0)
    _wait(lambda: manager.active_job() is None)


@pytest.mark.parametrize("config", [
    {}, {"conv_type": "gat", "hidden_dim": 8}, {"learning_stage": None, "learning_rate": 1e-3},
], ids=["nothing", "the-retired-shepherdgnn-start", "a-null-stage"])
def test_a_new_run_without_a_stage_is_refused_before_anything_starts(base, popen, config):
    """TM12: every new run is a model bundle stage. A start without one (the
    retired stage-less path's request among them) is refused as invalid
    settings naming `learning_stage` "base", nothing spawned, named or written;
    never filed under a default layout key."""
    calls = popen(FakeProcess(pid=1))
    manager = TrainingManager()
    refused = manager.start_training({"data_dir": str(base[0]), "device": "cpu", **config})
    assert refused["success"] is False and refused["invalid_settings"] is True
    assert 'learning_stage "base"' in refused["error"]
    assert refused["error"].endswith("Nothing was started.")
    assert calls.calls == [] and manager.run_dir is None
    assert not (base[0] / "runs" / "gat").exists()


@pytest.mark.parametrize("change, fragment", [
    (dict(hidden_dim=8), "hidden_dim is not a setting a base run reads"),
    (dict(task_loss_weight=0.5), "task_loss_weight is not a setting a base run reads"),
    (dict(conv_type="gat"), "conv_type is not a setting a base run reads"),
    # A task names a run, and a base has none: the one identity check's
    # sentence (`run_plan.new_run_identity_problem`), the training process's.
    (dict(task="disease"), "A base run has no task and no finetune parent."),
    (dict(num_epochs=0), "num_epochs must be between 1 and 10000, not 0."),
    (dict(learning_rate="fast"), "learning_rate must be a number, not 'fast'"),
    (dict(early_stopping_patience=None, seed=None), "seed must be set."),
    # One hop per layer of the spec's encoder (the reference recipe's three):
    # refused by the start, not by the process after a run directory exists.
    (dict(num_neighbors=[15, 10]), "num_neighbors needs 3 numbers, one hop per encoder layer, "
                                   "not 2"),
    (dict(learning_stage="finetune"), "A finetune is started as a Fine-tune start"),
    (dict(learning_stage="pretrain"), "'pretrain' is not a learning stage a new run starts"),
    (dict(model_spec={"spec_version": 0}), "The model_spec cannot be read"),
])
def test_a_new_base_run_is_refused_whole_before_anything_starts(base, popen, change, fragment):
    """G6, BACKLOG 54: every YAML key counts as the operator's, so a key outside
    the recipe and the run keys, or a value its field spec refuses, is refused
    by the start (the helper `start_finetune` shares), not passed on."""
    calls = popen(FakeProcess(pid=1))
    manager = TrainingManager()
    refused = manager.start_training({"data_dir": str(base[0]), "learning_stage": "base",
                                      "device": "cpu", **change})
    assert refused["success"] is False and refused["invalid_settings"] is True
    assert fragment in refused["error"] and refused["error"].endswith("Nothing was started.")
    assert calls.calls == [] and manager.run_dir is None
    assert not (base[0] / "runs" / "gat").exists()


def test_a_parent_that_is_not_a_base_is_refused(base, popen, tmp_path):
    calls = popen(FakeProcess(pid=1))
    manager = TrainingManager()
    refused = manager.start_finetune(_inputs(base, "gene", finetune_from=str(base[2])))
    assert refused["success"] is False and "children never chain" in refused["error"]
    weightless = tmp_path / "weightless.pt"
    torch.save({**torch.load(base[1], map_location="cpu", weights_only=True),
                "state_dict": None}, weightless)
    refused = manager.start_finetune(_inputs(base, "gene", finetune_from=str(weightless)))
    assert refused["success"] is False
    assert "The parent weightless.pt holds no model weights." in refused["error"]
    assert calls.calls == []


#: A loader's text holding what no reader may see: a device, a host and port, markup, a path.
LEAKY = ("cannot use device cuda:0 at 10.0.0.7:8264 <img src=x onerror=alert(1)> "
         "/srv/models/gb10/best.pt")


@pytest.mark.parametrize("raised", ["two lines", "one line", "gone"])
def test_a_parent_read_refused_says_no_loader_text_and_no_server_path(
        base, popen, monkeypatch, caplog, tmp_path, raised):
    """**Fine-tune's start says a refused parent read by its kind, and a parent gone by its
    name** (the owner's supplement, LR-S 三; the integration recheck's R-INT1-3 and R-INT1-6):
    a loader exception holding a device, a host and port, markup and a path, on two lines and
    on one, is said as the plain words and ``Ref: <its kind>``, its whole text in the service
    log; a parent that is not there is "gone", never the system's text with the server's
    path. Nothing is started. Test's model line and Continue's parent check:
    `tests/unit/test_webui_model_list.py`."""
    import logging
    import pickle

    import src.utils.checkpoint_io as checkpoint_io

    calls = popen(FakeProcess(pid=1))
    error = (RuntimeError(f"{LEAKY}\nretry via 10.0.0.8:8265") if raised == "two lines"
             else pickle.UnpicklingError(LEAKY))
    real = checkpoint_io.read_checkpoint
    parent = Path(base[1])

    def unreadable(path, **kwargs):
        if Path(path) == parent:
            raise error
        return real(path, **kwargs)

    if raised == "gone":
        parent = tmp_path / "elsewhere" / "gone.pt"
        said = "The parent gone.pt is gone."
    else:
        monkeypatch.setattr(checkpoint_io, "read_checkpoint", unreadable)
        said = (f"The parent {parent.name}: the file cannot be read as a checkpoint; "
                f"Ref: {type(error).__name__}.")
    with caplog.at_level(logging.WARNING):
        refused = TrainingManager().start_finetune(
            _inputs(base, "disease", finetune_from=str(parent)))
    assert refused["success"] is False and said in refused["error"], refused
    for leak in ("cuda:0", "10.0.0.7", "10.0.0.8", "8264", "onerror", "<img", "/srv/models",
                 "gb10", str(tmp_path), "Errno"):
        assert leak not in refused["error"], (leak, refused)
    if raised != "gone":
        assert str(error) in caplog.text
    assert calls.calls == []


#: N3 (BACKLOG 122): each errno a test injects, by its class, as the refusal says it:
#: the class's words for a read and the next step for the administrator.
N3_READ_WORDS = {
    "EMFILE": ("the server has too many open files", "check the open-file limit"),
    "ENFILE": ("the server has too many open files", "check the open-file limit"),
    "EIO": ("the system could not read it", "check the service log for the cause"),
    "EACCES": ("permission to read it is denied", "check the file's permissions"),
    "EPERM": ("permission to read it is denied", "check the file's permissions"),
}


@pytest.mark.parametrize("errno_name", sorted(N3_READ_WORDS))
@pytest.mark.parametrize("shown", [False, True], ids=["no fingerprint", "the fingerprint shown"])
def test_a_finetune_start_whose_manifest_read_the_system_refuses_says_its_class_then_goes(
        base, popen, monkeypatch, caplog, errno_name, shown):
    """**N3, a manifest read** (BACKLOG 122; Codex's R9 review of 2026-12-20; the probe of
    wt/s7, N3, probe2_first.json): a Fine-tune start whose read of the workspace's
    split_manifest.json the system refused said "The dataset's split_manifest.json cannot be
    read now ([Errno 24] Too many open files: '<the server's path>'). Nothing was started."
    in its answer, its 409 and the page's "Not started: ", logging nothing; with the dataset
    fingerprint shown, its check (`dataset_refusal`) said only "(OSError)". Both say the
    class in our words with the next step for the administrator, never the system's text or
    the path; the service log has the file and the exception; once the cause is gone the
    next start goes ahead, with no change to the file and no restart."""
    import errno
    import hashlib
    import json
    import logging

    from src.webui.components import training_console as tc

    marker = f"N3_SYNTHETIC_MANIFEST_{errno_name}"
    code = getattr(errno, errno_name)
    workspace = Path(base[0])
    manifest = workspace / "split_manifest.json"
    before = manifest.read_bytes()
    fingerprint = hashlib.sha256(before).hexdigest() if shown else None
    real = Path.open
    armed = {"on": True}

    def refused_open(path, *args, **kwargs):
        if armed["on"] and Path(path) == manifest:
            raise OSError(code, marker, str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", refused_open)
    process = FakeProcess(pid=1)
    calls = popen(process)
    manager = TrainingManager()
    with caplog.at_level(logging.WARNING):
        reply = manager.start_finetune(_inputs(base, "disease"),
                                       expected_dataset_fingerprint=fingerprint)
    page = tc.not_started(reply.get("error"))
    said = json.dumps({"reply": reply, "page": page, "status": manager.get_status()},
                      default=str)
    assert [text for text in (marker, "Errno", "OSError") if text in said] == []
    assert str(workspace) not in json.dumps({"reply": reply, "page": page})
    words, step = N3_READ_WORDS[errno_name]
    assert (reply["success"], reply["error"]) == (False, (
        f"The dataset's split_manifest.json cannot be read now ({words}). Ask the "
        f"administrator to {step}, then try again. Nothing was started."))
    assert calls.calls == [] and manager.get_status()["status"] == "idle"
    assert marker in caplog.text and str(manifest) in caplog.text, "the service log has it"
    assert len([record for record in caplog.records if record.exc_info
                and marker in str(record.exc_info[1])]) == 1, "logged once, where it is caught"
    armed["on"] = False
    again = manager.start_finetune(_inputs(base, "disease"),
                                   expected_dataset_fingerprint=fingerprint)
    assert again["success"] is True, again
    assert len(calls.calls) == 1 and manifest.read_bytes() == before
    process.finish(0)
    _wait(lambda: manager.get_status()["status"] != "running")


def test_a_finetune_start_whose_manifest_is_not_json_keeps_the_content_words(base, popen):
    """N3 keeps a content error's own words (BACKLOG 122; K00's §7 item 8, `artifacts.py`'s
    "is not UTF-8 JSON (<JSON's own message>)"): a manifest that is not JSON reaches the
    Fine-tune start's answer, its 409 and "Not started: " as the reader's refusal, the
    parser's problem and place (no system text), and only a read the system refuses is
    said by its class."""
    workspace = Path(base[0])
    (workspace / "split_manifest.json").write_bytes(b"{not json")
    calls = popen(FakeProcess(pid=1))
    reply = TrainingManager().start_finetune(_inputs(base, "disease"))
    assert reply["success"] is False and calls.calls == []
    assert reply["error"].startswith("The dataset's split_manifest.json cannot be read now (")
    assert ("split_manifest.json is not UTF-8 JSON (Expecting property name enclosed in double "
            "quotes: line 1 column 2 (char 1)). Rebuild it with") in reply["error"]
    assert reply["error"].endswith("Nothing was started.") and "Errno" not in reply["error"]


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="RLIMIT_NOFILE, /proc/self/fd")
def test_a_finetune_start_with_no_descriptor_free_says_the_open_file_words_then_goes(
        base, popen, caplog):
    """N3, a manifest read, by real exhaustion (BACKLOG 122; the probe of wt/s7, N3, k=0): with
    no descriptor free a Fine-tune start failed first at reading split_manifest.json and said
    "… cannot be read now ([Errno 24] Too many open files: '<path>') …", logging nothing. It
    says the open-file words and the next step, the service log has the cause, and once
    descriptors are free again the next start goes ahead."""
    import errno
    import json
    import logging
    import os

    from tests.fixtures.refused_reads import NoFreeDescriptors

    manifest = Path(base[0]) / "split_manifest.json"
    before = manifest.read_bytes()
    process = FakeProcess(pid=1)
    calls = popen(process)
    manager = TrainingManager()
    assert manager.start_finetune(_inputs(base))["success"] is False   # its imports, warm
    reply = None
    with caplog.at_level(logging.WARNING):
        with NoFreeDescriptors():
            reply = manager.start_finetune(_inputs(base, "disease"))
    assert [text for text in ("Errno", "OSError", os.strerror(errno.EMFILE))
            if text in json.dumps(reply)] == []
    assert (reply["success"], reply["error"]) == (False, (
        "The dataset's split_manifest.json cannot be read now (the server has too many open "
        "files). Ask the administrator to check the open-file limit, then try again. Nothing "
        "was started."))
    assert os.strerror(errno.EMFILE) in caplog.text and str(manifest) in caplog.text
    assert calls.calls == []
    again = manager.start_finetune(_inputs(base, "disease"))
    assert again["success"] is True, again
    assert len(calls.calls) == 1 and manifest.read_bytes() == before
    process.finish(0)
    _wait(lambda: manager.get_status()["status"] != "running")


def test_a_finetune_waits_for_no_one_while_the_slot_is_busy(base, popen, tmp_path):
    running = FakeProcess(pid=1)
    calls = popen(running)
    manager = TrainingManager()
    assert manager.start_training({"data_dir": str(tmp_path / "ws"),
                                   "learning_stage": "base", "device": "cpu"})["success"]
    refused = manager.start_finetune(_inputs(base, "disease"))
    assert refused["success"] is False and "already running" in refused["error"]
    assert len(calls.calls) == 1
    running.finish(0)


def test_a_bundle_parent_is_previewed_by_its_own_record(base, tmp_path):
    """A paused bundle run resumes through the runner's preview, filed under
    its encoder kind, never under the ShepherdGNN default. The paused file
    records every setting it was requested with, as a base run of this build
    does (`config.requested`: the run's TrainConfig less its locations)."""
    import dataclasses
    import sys

    from src.utils.checkpoint_io import TRAINING_RULES_VERSION

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import train_model

    workspace, path, _ = base
    requested = {name: value for name, value in dataclasses.asdict(
        train_model.TrainConfig(learning_stage="base", learning_rate=1e-4)).items()
        if name not in train_model.LOCATION_FIELDS}
    paused = {**torch.load(path, map_location="cpu", weights_only=True),
              "checkpoint_kind": "training_state",
              "progress": {"end": "paused", "completed_epochs": 1,
                           "stage": {"kind": "original", "start_epoch": 0, "target_epochs": 2,
                                     "schedule": {"type": "constant"}}},
              "config": {"requested": requested}, "training_rules": TRAINING_RULES_VERSION}
    target = tmp_path / "paused.pt"
    torch.save(paused, target)
    preview = TrainingManager().preview_continuation(str(target), device="cpu",
                                                     requested={})
    assert preview["ok"] is True, preview.get("reason")
    assert (preview["mode"], preview["architecture"]) == ("resume", "gatv2")


def test_a_paused_bundle_run_resumed_through_the_runner_trains(tmp_path, popen, monkeypatch):
    """The runner's job for a bundle resume names the parent's stage, so the
    training process it starts runs the bundle path and resumes the run (its
    configuration and arguments, run here in process)."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import train_model
    from src.models.bundle.record import load_bundle
    from tests.fixtures.base_workspace import write_base_workspace
    from tests.unit.test_train_base_stage import _config as base_config

    workspace = write_base_workspace(tmp_path / "ws")
    train_model.train(*base_config(workspace, tmp_path / "paused", pause_after_epoch=1))
    paused = tmp_path / "paused" / "checkpoints" / "last.pt"
    import subprocess

    real_popen = subprocess.Popen
    job = FakeProcess(pid=1)
    calls = popen(job)
    manager = TrainingManager()
    started = manager.start_training({"data_dir": str(workspace), "resume_from": str(paused),
                                      "device": "cpu"})
    assert started["success"], started
    argv = calls.calls[0]
    config = _config(argv)
    assert (config["learning_stage"], "task" in config) == ("base", False)
    monkeypatch.setattr(subprocess, "Popen", real_popen)  # the run's own tools
    monkeypatch.setattr(sys, "argv", ["train_model.py", *argv[2:]])
    assert train_model._train_main(train_model.parse_args()) == 0
    resumed = torch.load(Path(config["run_dir"]) / "checkpoints" / "last.pt",
                         map_location="cpu", weights_only=True)
    _, record = load_bundle(resumed, learning_stage="base")
    assert record.operation == "resume" and resumed["progress"]["completed_epochs"] == 2
    job.finish(0)


def test_the_api_is_strict_and_gated(base, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api.main import app
    from src.api.services import training_manager as service
    from tests.fixtures.operator_access import OPERATOR_BASE_URL, operator_mode

    seen, based = [], []
    monkeypatch.setattr(service.training_manager, "start_finetune",
                        lambda inputs, **kw: seen.append(inputs) or {"success": True})
    monkeypatch.setattr(service.training_manager, "start_training",
                        lambda config, **kw: based.append(config) or {"success": True})
    body = {"data_dir": str(base[0]), "finetune_from": str(base[1]), "tasks": ["disease"]}
    assert TestClient(app, base_url="http://192.0.2.10").post(
        "/api/v1/training/finetune", json=body).status_code == 403
    operator_mode(monkeypatch)
    client = TestClient(app, base_url=OPERATOR_BASE_URL)
    assert client.post("/api/v1/training/finetune", json=body).status_code == 200
    assert seen[0].tasks == ("disease",) and seen[0].finetune_from == str(base[1])
    for extra in ({"task": "disease"}, {"learning_stage": "finetune"}):
        assert client.post("/api/v1/training/finetune",
                           json={**body, **extra}).status_code == 422
    # The runner's refusals (decision F3): invalid settings answer 422, as a
    # base start's do, any other refusal 409, each with the runner's sentence.
    for refusal, code in (({"invalid_settings": True, "error": "Bad setting."}, 422),
                          ({"error": "The slot is busy."}, 409),
                          ({"parent_changed": True, "error": "The parent changed."}, 409)):
        monkeypatch.setattr(service.training_manager, "start_finetune",
                            lambda inputs, refusal=refusal, **kw: {"success": False, **refusal})
        answer = client.post("/api/v1/training/finetune", json=body)
        assert (answer.status_code, answer.json()["error"]) == (code, refusal["error"])
    monkeypatch.setattr(service.training_manager, "start_finetune",
                        lambda inputs, **kw: seen.append(inputs) or {"success": True})
    # The training start is a base start (K7, TM11): a finetune there is
    # refused by the request; a base reaches the runner as the WebUI's does.
    assert client.post("/api/v1/training/start",
                       json={"data_dir": "x", "learning_stage": "finetune",
                             "finetune_from": str(base[1])}).status_code == 422
    assert client.post("/api/v1/training/start",
                       json={"data_dir": "x", "learning_stage": "base"}).status_code == 200
    assert based == [{"data_dir": "x", "learning_stage": "base"}]
    assert len(seen) == 1
    # It reads the whole base: FastAPI runs a plain def in its threadpool.
    import inspect

    from src.api.routes import training

    assert not inspect.iscoroutinefunction(training.start_finetune)


@pytest.mark.parametrize("settings, fragment", [
    ({"frozen_parts": "all"}, "frozen_parts must be one of ['none', 'graph_side'], not 'all'."),
    ({"frozen_parts": "graph_side", "num_epochs": 0},
     "num_epochs must be between 1 and 10000, not 0."),
])
def test_the_api_answers_invalid_finetune_settings_with_422_through_the_real_runner(
        base, popen, monkeypatch, settings, fragment):
    """Decision F3: through the job runner's own check (the freeze by
    `frozen_parts_problem` among the start's), invalid settings answer 422
    with the runner's sentence, as POST /training/start does; nothing is
    started. A refusal of the parent answers 409."""
    from fastapi.testclient import TestClient

    from src.api.main import app
    from src.api.services import training_manager as service
    from tests.fixtures.operator_access import OPERATOR_BASE_URL, operator_mode

    calls = popen(FakeProcess(pid=1))
    monkeypatch.setattr(service, "training_manager", TrainingManager())
    from src.api.routes import training

    monkeypatch.setattr(training, "training_manager", service.training_manager)
    operator_mode(monkeypatch)
    client = TestClient(app, base_url=OPERATOR_BASE_URL)
    body = {"data_dir": str(base[0]), "finetune_from": str(base[1]), "tasks": ["disease"],
            "device": "cpu", "settings": {**ONE_HOP, **settings}}
    answer = client.post("/api/v1/training/finetune", json=body)
    assert answer.status_code == 422 and fragment in answer.json()["error"]
    assert "Nothing was started" in answer.json()["error"] and calls.calls == []
    changed = client.post("/api/v1/training/finetune", json={
        **body, "settings": {**ONE_HOP, "frozen_parts": "graph_side"}},
        params={"expected_parent_sha256": "0" * 64})
    assert changed.status_code == 409 and "changed since it was chosen" in changed.json()[
        "error"]
    assert calls.calls == []
