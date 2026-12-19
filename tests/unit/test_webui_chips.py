"""
The header's chips (M5-2, UI-A): operator controls and GPU jobs.
================================================================
`src/webui/components/chips.py`. What these pin:

- **D8's chip says D8's answer for the request that asked**: on, or grey
  "Read-only: <the failed condition in short words>" for every condition D8
  can report; its ⓘ lists every operator control (no exception) and how to
  reach them, and, when refused, the check's own reason, never a header value;
- **the GPU chip** from the job runner and the lock's holder record: none,
  training or test run (job runner), a CLI holder with pid and start time, a
  holder that exited, a lock not configured, a lock that cannot be used, and
  grey "could not be read" when anything fails (R-STATE: four states that are
  no holder, each its own kind and words). Never "free"; no exception text; a
  server path only for a request D8 allows; a holder record's text escaped;
- **wired as the page contract says**: read on load, on the shell's slow
  timer and after a gated act, each with no queue, for the triggering request.

Module: tests/unit/test_webui_chips.py
"""
from __future__ import annotations

import os
import re
import socket
from datetime import datetime, timezone

import pytest

gr = pytest.importorskip("gradio")

from src.utils.operator_access import CONDITIONS, ENABLED, OperatorAccess  # noqa: E402
from src.webui.components import chips as c  # noqa: E402
from tests.fixtures.operator_access import gradio_request, operator_mode  # noqa: E402

CANARY = "canary-header-value-7f3a"


# --------------------------------------------------------------------------- D8
def test_on_says_this_machine_and_lists_every_control():
    chip = c.d8_chip(ENABLED)
    assert (chip.kind, chip.text) == ("on", "Operator controls: on (this machine)")
    for control in ("import", "test start and cancel", "registration", "model load",
                    "stopping inference", "checkpoint list", "training start and stop",
                    "pipeline reload", "saving settings", "restart"):
        assert control in chip.detail, control
    assert "SSH forward" in chip.detail and "forwarding header" in chip.detail
    assert "except" not in chip.detail.lower()


@pytest.mark.parametrize("condition", [x for x in CONDITIONS if x != "enabled"])
def test_every_refused_condition_reads_read_only_in_short_words(condition):
    access = OperatorAccess(False, condition, f"The reason for {condition}.")
    chip = c.d8_chip(access)
    assert chip.kind == "readonly"
    assert chip.text == f"Read-only: {c.D8_SHORT[condition]}"
    assert f"For this request: The reason for {condition}." in chip.detail
    assert c.D8_SCOPE in chip.detail


def test_the_short_words_cover_every_condition():
    assert set(c.D8_SHORT) == set(CONDITIONS) - {"enabled"}
    assert c.D8_SHORT["not_loopback"] == "request not local"
    assert c.D8_SHORT["deployment_mode"] == "deployment mode not set to M1"


def test_the_chip_for_a_real_request_never_repeats_a_header_value(monkeypatch):
    operator_mode(monkeypatch)
    html = c.read_chips(gradio_request(headers=[("X-Forwarded-For", CANARY)]))
    assert "Read-only: forwarded by a proxy" in html
    assert CANARY not in html


def test_without_mode_m1_the_chip_says_so(monkeypatch):
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)
    html = c.read_chips(gradio_request())
    assert "Read-only: deployment mode not set to M1" in html


def test_without_a_request_it_fails_closed(monkeypatch):
    operator_mode(monkeypatch)
    assert "Read-only: request not readable" in c.read_chips(None)


# --------------------------------------------------------------------------- GPU jobs
LOCK_FREE = {"configured": True, "path": "/srv/ws/.shepherd-gpu.lock", "held_by": None,
             "holder": None, "holder_alive": None, "problem": None, "unset": False}


@pytest.mark.parametrize("job_type, status, text", [
    ("training", "running", "GPU job: training (job runner)"),
    ("test", "running", "GPU job: test run (job runner)"),
    ("training", "stopping", "GPU job: training (job runner) · stopping"),
])
def test_a_runner_job_is_named_by_its_type(job_type, status, text):
    chip = c.gpu_chip_from({"job_type": job_type, "status": status, "pid": 9}, LOCK_FREE,
                           operator=True)
    assert (chip.kind, chip.text) == ("busy", text)
    assert c.GPU_SCOPE in chip.detail


def test_nothing_running_is_none_never_free():
    """Never "free": the lock is cooperative. Since the ops round's A3a CUDA
    inference holds it, so the ⓘ says that and that the CPU takes none; it no
    longer says inference is outside the lock."""
    chip = c.gpu_chip_from(None, LOCK_FREE, operator=True)
    assert (chip.kind, chip.text) == ("none", "GPU jobs: none")
    assert "This service's inference, while a model is loaded on CUDA" in chip.detail
    assert "Inference on the CPU takes no lock" in chip.detail
    assert "outside the lock" not in chip.detail and chip.remedy == ""


def _inference_holder(pid):
    from src.utils.gpu_lock import SERVING_COMMAND, SERVING_JOB_TYPE

    holder = {"job_type": SERVING_JOB_TYPE, "command": SERVING_COMMAND, "pid": pid,
              "host": "server-host-name", "started_at": "2026-11-12T09:58:12+00:00"}
    return {**LOCK_FREE, "holder": holder, "holder_alive": True,
            "held_by": f"an inference job ({SERVING_COMMAND}, pid {pid} on server-host-name, "
                       "as it described itself)"}


def test_this_services_inference_is_named_as_such_with_where_to_stop_it():
    """The ops round's A3b: a holder whose job type is inference and whose pid
    is this process's is this service's CUDA inference, "GPU: inference (this
    service)"; its ⓘ says where to stop it and names no host; the research
    start lines repeat the words with the pointer (`busy_words`)."""
    chip = c.gpu_chip_from(None, _inference_holder(os.getpid()), operator=False)
    assert (chip.kind, chip.text) == ("busy", "GPU: inference (this service)")
    assert chip.remedy == c.STOP_INFERENCE_STEP
    assert "Stop inference on Diagnosis" in chip.detail and "POST /api/v1/pipeline/stop" in chip.detail
    assert "server-host-name" not in chip.detail and c.GPU_SCOPE in chip.detail
    assert c.busy_words(chip) == ("GPU: inference (this service). Stop it with Stop inference "
                                  "on Diagnosis")
    html = c.chip_html(chip, which="gpu")
    assert "GPU: inference (this service)" in html and "server-host-name" not in html


def test_another_processs_inference_is_inference_with_its_pid_never_this_service():
    chip = c.gpu_chip_from(None, _inference_holder(os.getpid() + 1), operator=True)
    assert chip.text == f"GPU: inference (pid {os.getpid() + 1}, since 09:58 UTC)"
    assert chip.remedy == "" and c.busy_words(chip) == chip.text
    assert "this service" not in chip.text


def test_a_runner_job_needs_no_pointer():
    chip = c.gpu_chip_from({"job_type": "training", "status": "running"}, LOCK_FREE,
                           operator=True)
    assert c.busy_words(chip) == "GPU job: training (job runner)"


def test_the_chip_and_the_research_starts_read_this_services_real_holding(monkeypatch,
                                                                          tmp_path):
    """This process holding the lock as its CUDA inference does
    (`take_gpu_lock(SERVING_JOB_TYPE, SERVING_COMMAND)`): the chip, the
    Training run bar's GPU line and the Test page's start reason name it and
    point to Stop inference."""
    from src.utils.gpu_lock import SERVING_COMMAND, SERVING_JOB_TYPE, lock_state, take_gpu_lock
    from src.webui.components import test_page as tp
    from src.webui.components import training_console as tc

    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path))

    class Idle:
        def active_job(self):
            return None

    held = take_gpu_lock(SERVING_JOB_TYPE, SERVING_COMMAND)
    try:
        assert c.read_gpu_chip(Idle(), operator=False).text == c.GPU_INFERENCE
        line = tc._gpu_line(None, lock_state(), None, operator=True)
        assert line == {"text": f"{c.GPU_INFERENCE}. {c.STOP_INFERENCE_STEP}", "test": False,
                        "unset": False, "notice": None}
        kind, words = tp.gpu_line(manager=Idle(), operator=True)
        assert (kind, words) == ("busy", f"{c.GPU_INFERENCE}. {c.STOP_INFERENCE_STEP}")
    finally:
        held.release()
    assert c.read_gpu_chip(Idle(), operator=True).text == "GPU jobs: none"


def test_a_holder_outside_this_runner_is_named_by_what_its_record_says():
    """Its command, pid and start time, from the holder record. Not "CLI": a
    formal CLI run and another server's job runner on the same lock write the
    same record, so the record does not say which it is (M5-3)."""
    holder = {"job_type": "training", "command": "train_model.py", "pid": 41822,
              "started_at": "2026-10-20T09:58:12+00:00"}
    lock = {**LOCK_FREE, "holder": holder, "holder_alive": True,
            "held_by": "a training job (train_model.py, pid 41822, as it described itself)"}
    chip = c.gpu_chip_from(None, lock, operator=False)
    assert chip.text == "GPU job: train_model.py (pid 41822, since 09:58 UTC)"
    assert "CLI" not in chip.text
    assert chip.detail.startswith("Held by a training job")
    bare = c.gpu_chip_from(None, {**lock, "holder": {"command": "measure_scorer.py"}},
                           operator=False)
    assert bare.text == "GPU job: measure_scorer.py"


def test_a_holder_that_exited_is_not_named_as_the_holder():
    holder = {"command": "train_model.py", "pid": 41822, "started_at": "2026-10-20T09:58:12Z"}
    lock = {**LOCK_FREE, "holder": holder, "holder_alive": False,
            "held_by": "a process other than the one its description names"}
    chip = c.gpu_chip_from(None, lock, operator=True)
    assert chip.text == "GPU job: lock held, holder not described"
    lock = {**LOCK_FREE, "holder": None, "held_by": "a process that has not described itself"}
    assert c.gpu_chip_from(None, lock, operator=True).text == (
        "GPU job: lock held, holder not described")


def test_a_lock_not_configured_says_so_and_that_jobs_are_refused(monkeypatch):
    """Review of 8242b47, P2-4: with no workspaces root set every job is
    refused, and the chip says so to every request (no path in it); it used to
    read "none in the job runner", as if jobs ran unlocked. The UI sweep of
    2026-11-22: the chip says the missing setting in short words ("GPU jobs:
    not set up"; "refused, no workspaces folder" wrapped the header at 1280),
    and its ⓘ is the GPU notice's own parts (`server_settings.GPU_LOCK_NOTICE`,
    the one source the pages read): the refusal first, the next step, where
    the lock is and who takes it, its references in the Ref line."""
    from src.config.server_settings import GPU_LOCK_NOTICE
    from src.utils.gpu_lock import lock_state

    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
    lock = lock_state()
    assert lock["unset"] is True and lock["configured"] is False and lock["problem"]
    for operator in (True, False):
        chip = c.gpu_chip_from(None, lock, operator=operator)
        assert (chip.kind, chip.text) == ("unset", "GPU jobs: not set up")
        # Plain words that point to where a clinician sets it (UI-06, item 9);
        # the variable only as a trailing "Ref:" for the command line.
        assert chip.detail.startswith(f"{GPU_LOCK_NOTICE.summary}\n{GPU_LOCK_NOTICE.action}.\n")
        assert "GPU jobs are refused until a workspaces folder is set." in chip.detail
        assert "Choose one in Settings › Data locations." in chip.detail
        assert "GPU lock: .shepherd-gpu.lock in the workspaces folder" in chip.detail
        assert "Ref: SHEPHERD_WORKSPACES_ROOT, deployment guide §4.11" in chip.detail
        assert read_gpu_chip_now(operator) == chip


def read_gpu_chip_now(operator: bool) -> c.Chip:
    """The chip as the header reads it, through the lock's one status reader."""
    class Idle:
        def active_job(self):
            return None

    return c.read_gpu_chip(Idle(), operator=operator)


def test_the_chip_reads_the_lock_s_one_status_reader(monkeypatch, tmp_path):
    """Root-cause review, P24-S3: the chip turns no location or probe outcome
    into a state of its own; it reads `lock_state`, so a state the lock rule
    gives (here a workspaces root that is set but refused) reaches the chip
    as the runner sees it."""
    from src.utils import gpu_lock

    assert c.read_gpu_chip.__kwdefaults__["lock_reader"] is gpu_lock.lock_state
    assert not hasattr(c, "read_lock"), "a second reader of the lock's state"
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "missing"))
    for operator in (True, False):
        chip = read_gpu_chip_now(operator)
        assert (chip.kind, chip.text) == ("blocked", "GPU jobs: lock not usable")
        assert ("The GPU lock under it cannot be used either" in chip.detail) is operator


def test_a_lock_that_cannot_be_used_names_its_path_only_to_an_operator():
    lock = {**LOCK_FREE, "configured": False,
            "problem": "SHEPHERD_WORKSPACES_ROOT='/srv/secret/x' is not usable"}
    for operator in (True, False):
        chip = c.gpu_chip_from(None, lock, operator=operator)
        assert (chip.kind, chip.text) == ("blocked", "GPU jobs: lock not usable")
        assert ("/srv/secret/x" in chip.detail) is operator
        # T06: the request that may not read the problem is told where an
        # operator reads it, Settings › Data locations, never the variable.
        assert ("An operator sees why in Settings › Data locations." in chip.detail) is (
            not operator)
        assert "SHEPHERD_" not in chip.detail.split("\n\n")[0] or operator


def test_the_lock_path_goes_only_to_a_request_d8_allows(monkeypatch):
    """`read_chips` tells the GPU chip whether the request that asked may see a
    server path: D8's own answer for that request, nothing else."""
    from tests.fixtures.operator_access import operator_request

    seen = []
    monkeypatch.setattr(c, "read_gpu_chip", lambda manager, *, operator: (
        seen.append(operator) or c.Chip("none", c.GPU_NONE, c.GPU_SCOPE)))
    c.read_chips(operator_request(monkeypatch))
    c.read_chips(gradio_request(server=("192.0.2.10", 8264)))
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)
    c.read_chips(gradio_request())
    assert seen == [True, False, False]


def test_a_runner_that_raises_reads_could_not_be_read_with_no_exception_text():
    class Broken:
        def active_job(self):
            raise RuntimeError("boom: /srv/secret")

    chip = c.read_gpu_chip(Broken(), operator=True, lock_reader=lambda: LOCK_FREE)
    assert (chip.kind, chip.text) == ("unreadable", "GPU jobs: could not be read")
    assert "boom" not in chip.detail and "RuntimeError" not in chip.detail


def test_each_unread_like_state_has_its_own_kind_and_words():
    """R-STATE (the owner's "unread" of 2026-11-24): "not set up" (no
    workspaces folder), "not read yet" (before the first read), "could not be
    read" (the read raised) and "lock not usable" (a lock problem) are four
    states. They shared the kind ``unread`` (class ``shep-chip-unread``,
    ``data-state``) and two of them the words "not read". Each now has its
    own kind, its own state words and its own look in the status tokens (no
    new hex): a missing setting and a read that failed grey with the hollow
    mark, the placeholder grey with no mark, the lock problem red with the
    cross (it refuses every managed job, the skill's §6)."""
    from src.webui import style
    from src.webui.components.renderers import STATUS_MARKS

    class Broken:
        def active_job(self):
            raise RuntimeError("boom")

    placeholder = dict(re.findall(r'class="shep-chip shep-chip-(d8|gpu) shep-chip-[a-z]+" '
                                  r'data-state="([a-z]+)"', c.CHIPS_PLACEHOLDER))
    words = dict(re.findall(r'class="shep-chip shep-chip-(d8|gpu) .*?'
                            r'<span class="shep-chip-text" title="([^"]*)"', c.CHIPS_PLACEHOLDER))
    states = {
        "unset": c.gpu_chip_from(None, {**LOCK_FREE, "configured": False, "unset": True,
                                        "path": None, "problem": "x"}, operator=True),
        "pending": c.Chip(placeholder["gpu"], words["gpu"], ""),
        "unreadable": c.read_gpu_chip(Broken(), operator=True, lock_reader=lambda: LOCK_FREE),
        "blocked": c.gpu_chip_from(None, {**LOCK_FREE, "problem": "the folder is read-only"},
                                   operator=True),
    }
    assert {name: chip.kind for name, chip in states.items()} == {
        name: name for name in states}, states
    assert placeholder == {"d8": "pending", "gpu": "pending"}
    # Each state's own words after "GPU jobs: ": four, none a part of another.
    said = {name: chip.text.split(": ", 1)[1] for name, chip in states.items()}
    assert said == {"unset": "not set up", "pending": "not read yet",
                    "unreadable": "could not be read", "blocked": "lock not usable"}
    assert all(a == b or a not in b for a in said.values() for b in said.values()), said
    assert words["d8"] == "Operator controls: not read yet"
    # No chip draws the merged kind; each kind has its own look in the status tokens.
    drawn = [c.chip_html(chip, which="gpu") for chip in states.values()] + [c.CHIPS_PLACEHOLDER]
    merged = re.compile(r"shep-chip-unread(?![\w-])")
    assert not any(merged.search(html_) for html_ in drawn)
    assert not merged.search(style.SHELL_CSS)
    rules = {kind: " ".join(re.findall(rf"\.shep-chip-{kind}\b[^{{]*\{{([^}}]*)\}}", style.SHELL_CSS))
             for kind in states}
    for kind, body in rules.items():
        assert body and "var(--shep-" in body, kind
        assert not re.search(r"#[0-9a-fA-F]{3,6}\b", body), (kind, body)
    assert "var(--shep-status-error)" in rules["blocked"]
    assert "var(--shep-status-neutral)" in rules["unset"] + rules["unreadable"]
    # The marks: hollow for the missing setting and the failed read, none before the read,
    # the error cross for the lock problem (the status table's own shape).
    gpu = {name: c.chip_html(chip, which="gpu") for name, chip in states.items()}
    assert 'class="shep-dot"' in gpu["unset"] and 'class="shep-dot"' in gpu["unreadable"]
    assert 'class="shep-dot"' not in gpu["pending"] and 'class="shep-dot"' not in gpu["blocked"]
    assert f'aria-hidden="true">{STATUS_MARKS["error"][0]}</span>' in gpu["blocked"]
    assert 'data-reason="gpu_problem"' in gpu["blocked"]
    # A start refused by the lock reads each refusing state by kind, never by its words.
    assert set(c.LOCK_UNUSABLE) == {"unset", "unreadable", "blocked"}


def test_a_holder_records_text_is_escaped_in_the_chip():
    holder = {"command": "<img src=x onerror=alert(1)>", "pid": 1, "started_at": None}
    lock = {**LOCK_FREE, "holder": holder, "holder_alive": None, "held_by": "<b>x</b>"}
    html = c.chip_html(c.gpu_chip_from(None, lock, operator=True), which="gpu")
    assert "<img" not in html and "&lt;img src=x" in html and "<b>x</b>" not in html


def test_the_chip_reads_a_real_lock_held_elsewhere(monkeypatch, tmp_path):
    """The lock file under the workspaces root, held through another open file
    (as a CLI's would be): the chip names the holder from its record."""
    from src.utils.gpu_lock import GpuLock

    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path))

    class Idle:
        def active_job(self):
            return None

    assert c.read_gpu_chip(Idle(), operator=True).text == "GPU jobs: none"
    lock = GpuLock(tmp_path / ".shepherd-gpu.lock", job_type="training",
                   command="train_model.py").acquire()
    try:
        chip = c.read_gpu_chip(Idle(), operator=True)
        since = datetime.now(timezone.utc).strftime("%H:")
        assert chip.text.startswith(f"GPU job: train_model.py (pid {os.getpid()}, since {since}")
        assert socket.gethostname() in chip.detail
    finally:
        lock.release()
    assert c.read_gpu_chip(Idle(), operator=True).text == "GPU jobs: none"


def test_both_chips_render_with_their_i_and_its_hidden_text():
    html = c.chips_html(c.d8_chip(ENABLED), c.gpu_chip_from(None, LOCK_FREE, operator=True))
    assert html.count('class="shep-i shep-i-chip"') == 2
    assert 'aria-describedby="shep-chip-d8-text"' in html
    assert '<span id="shep-chip-d8-text" hidden>' in html
    assert '<span id="shep-chip-d8-why" hidden>' in html          # what its phrase opens
    assert 'role="status"' in html
    assert "free" not in html.lower()


@pytest.mark.parametrize("condition", sorted(c.D8_SHORT))
def test_only_a_read_only_d8_chip_leads_with_the_lock(condition):
    """A lock means refused (the WebUI skill's §3): the D8 chip leads with it
    only while D8 refuses the request; on, it leads with the dot, as the GPU
    chip always does."""
    on = c.chip_html(c.d8_chip(ENABLED), which="d8")
    assert c._LOCK_SVG not in on and '<span class="shep-dot" aria-hidden="true">' in on
    refused = c.chip_html(c.d8_chip(OperatorAccess(False, condition, "why")), which="d8")
    assert c._LOCK_SVG in refused and "shep-dot" not in refused
    gpu = c.chip_html(c.gpu_chip_from(None, LOCK_FREE, operator=True), which="gpu")
    assert c._LOCK_SVG not in gpu and "shep-dot" in gpu


# --------------------------------------------------------------------------- wiring
def test_the_chips_are_read_on_load_on_the_slow_timer_and_with_no_queue():
    from src.webui import shell
    from src.webui.app import PAGES

    with gr.Blocks() as demo:
        ctx = shell.build_shell(demo, PAGES)
    reads = [fn for fn in demo.fns.values() if fn.fn is c.read_chips]
    triggers = {t for fn in reads for t in fn.targets}
    assert (demo._id, "load") in triggers
    assert (ctx.timer_slow._id, "tick") in triggers
    assert all(fn.queue is False and fn.outputs == [ctx.chips] for fn in reads)
    # and after the gated acts already on the pages (training, reload, settings)
    followers = [fn for fn in reads if fn.trigger_after is not None]
    assert len(followers) >= 5


# --------------------------------------------------------------------------- the gated-button rule
@pytest.mark.parametrize("condition", sorted(c.D8_SHORT))
def test_a_gated_button_shows_no_lock_while_allowed_and_the_lock_and_reason_when_refused(
        condition):
    """The one gated-button rule (the WebUI skill §3, a lock means refused):
    while D8 allows the request, the button's words as they are, with no
    lock, usable when the page's own condition holds; while D8 refuses it,
    disabled whatever the page's condition, with the lock before its words,
    and beside it R-WHY's ``d8`` phrase, "Operator controls only", whatever
    the condition (the D8 chip it opens says the condition, once)."""
    for interactive in (True, False):
        assert c.gated("▸ Start", True, interactive=interactive) == {
            "value": "▸ Start", "interactive": interactive}
        assert c.gated("▸ Start", False, interactive=interactive) == {
            "value": "🔒 ▸ Start", "interactive": False}
    from src.webui.components import renderers as r

    assert c.operator_only(condition) == c.operator_only(None) == r.reason_phrase("d8")
    assert re.sub(r"<[^>]+>", "", c.operator_only(condition)) == "Operator controls only"
    assert c.D8_SHORT[condition] not in c.operator_only(condition, control="b")
    assert 'data-for="b"' in c.operator_only(condition, control="b")


def test_every_gated_page_labels_its_buttons_by_the_one_rule():
    """Each page's gated buttons read the rule's words: Training's run bar,
    Fine-tune's Start and Stop, the Test page's, the Diagnosis card's Load or
    Change model… and Stop inference, the shared list's Load, Settings' Apply
    and Restart. No page keeps a lock in a label it draws for an operator."""
    from src.webui.components import diagnosis_card as card
    from src.webui.components import finetune_page as fp
    from src.webui.components import model_list as ml
    from src.webui.components import runtime_settings as rs
    from src.webui.components import test_page as tp
    from src.webui.components import training_console as tc

    labels = [*tc.ACTION_LABELS.values(), fp.START_LABEL, fp.STOP_LABEL,
              *tp.GATED_LABELS.values(), ml.LOAD_LABEL, rs.APPLY_LABEL, rs.RESTART_LABEL]
    assert all("🔒" not in label for label in labels)
    for operator in (True, False):
        state = {"ok": True, "status": {"initialized": False}, "operator": operator,
                 "d8_short": None if operator else "request not local"}
        load = card.change_button(state)
        assert load["value"] == ("Load a model…" if operator else "🔒 Load a model…")
        reason = card.change_reason_html(state)
        assert ("Operator controls only<" in reason) is not operator
        listing = {"refused": not operator, "condition": "not_loopback", "items": []}
        assert ml.load_button(listing, None)["value"] == (
            "Load this model" if operator else "🔒 Load this model")
        beside = ml.load_reason_html(None, listing)
        said = re.sub(r"<[^>]+>", "", beside)
        assert ("🔒 Operator controls only" in said) is not operator


def _every_chip() -> list:
    """Every chip state `d8_chip`, `gpu_chip_from`, `read_gpu_chip` and the
    placeholder can show, by name. A read-only chip carries D8's own refusal
    for each condition (both deployment-mode reasons included,
    `test_operator_access.every_refusal`); a holder's description is the
    holder record's words, stood in for by words of no budget weight."""
    from tests.unit.test_operator_access import every_refusal

    import html
    import re

    from src.utils.gpu_lock import SERVING_COMMAND, SERVING_JOB_TYPE

    class Broken:
        def active_job(self):
            raise RuntimeError("boom")

    holder = {"job_type": "training", "command": "a training", "pid": 41822,
              "started_at": "2026-10-20T09:58:12+00:00"}
    other = {"job_type": SERVING_JOB_TYPE, "command": SERVING_COMMAND, "pid": os.getpid() + 1}
    states = {
        "on": c.d8_chip(ENABLED),
        **{f"read-only {name}": c.d8_chip(decision) for name, decision in every_refusal().items()},
        **{f"runner {job} {status}": c.gpu_chip_from({"job_type": job, "status": status},
                                                     LOCK_FREE, operator=True)
           for job in ("training", "test") for status in ("running", "stopping")},
        "none": c.gpu_chip_from(None, LOCK_FREE, operator=True),
        "unset": c.gpu_chip_from(None, {**LOCK_FREE, "configured": False, "unset": True,
                                        "path": None, "problem": "x"}, operator=True),
        **{f"problem operator={who}": c.gpu_chip_from(
            None, {**LOCK_FREE, "problem": "the folder is read-only"}, operator=who)
           for who in (True, False)},
        "inference here": c.gpu_chip_from(None, _inference_holder(os.getpid()), operator=False),
        "inference elsewhere": c.gpu_chip_from(None, {**LOCK_FREE, "holder": other,
                                                      "holder_alive": True,
                                                      "held_by": "an inference job"},
                                               operator=True),
        "holder": c.gpu_chip_from(None, {**LOCK_FREE, "holder": holder, "holder_alive": True,
                                         "held_by": "a training job"}, operator=True),
        "holder exited": c.gpu_chip_from(None, {**LOCK_FREE, "holder": holder,
                                                "holder_alive": False,
                                                "held_by": "another process"}, operator=True),
        "not read": c.read_gpu_chip(Broken(), operator=True, lock_reader=lambda: LOCK_FREE),
    }
    for which, text in re.findall(r'<span id="shep-chip-(d8|gpu)-text" hidden>(.*?)</span>',
                                  c.CHIPS_PLACEHOLDER, re.S):
        states[f"placeholder {which}"] = c.Chip("pending", "", html.unescape(text))
    return list(states.items())


@pytest.mark.parametrize("state, chip", _every_chip(), ids=[n for n, _ in _every_chip()])
def test_every_chip_bubble_is_within_the_help_budget(state, chip):
    """T06 review (R-9): the chips' ⓘ texts go through the one bubble but
    are composed per request, so the registry's budget test never read them:
    the D8 one was 90 words with "M1" in its body, the GPU ones named
    train_model.py in their body, and with no workspaces folder (every first
    start) the GPU bubble showed its muted Ref line mid-bubble, the scope's
    list after it. Each state is now within the skill's §7 budget
    (`help.budget_problems`: a lead of 100 characters at most, 80 words at
    most without the Ref line, no sentence over 25 words, codes only in one
    trailing Ref line). A read-only chip's reason is D8's own refusal, also
    the API's, read here for each condition (R-9's residual: with them the
    bubble was 99-134 words, sentences up to 49, "D8" and "M1" in its body,
    the mode's Ref line mid-bubble)."""
    from src.webui.components import help as h
    from tests.fixtures.review import copy_review

    # The budgets are copy review (LR-S O1): what runs over them is reported, never failing.
    copy_review("help-budget", f"chip {state}", h.budget_problems(chip.detail))
    assert h.help_lines(chip.detail)[-1].kind == "ref", state
    # The text layout's budget (the UI sweep of 2026-11-22): two-line items of one form, plain
    # words. A read-only chip's reason is D8's own refusal, the API's words, which may not.
    if not state.startswith("read-only"):
        copy_review("help-budget", f"chip {state}", h.budget_problems(chip.detail, h.TEXT_BUDGET))


#: The rows a bubble draws after its lead (the WebUI skill's §7: "none or 2-4 items or term
#: rows of one form"): its list items and its term rows, each a row of the bubble.
def _rows(text: str) -> int:
    from src.webui.components import help as h

    return sum(line.kind == "item" or (line.kind == "para" and line.term is not None)
               for line in h.help_lines(text))


@pytest.mark.parametrize("state, chip", [(n, ch) for n, ch in _every_chip() if ch.reason],
                         ids=[n for n, ch in _every_chip() if ch.reason])
def test_what_a_chips_phrase_opens_answers_it_within_the_bubbles_budget(state, chip):
    """C9 / R-74 (R-HELP, the owner's C9 of 2026-11-24; the L8 close): a dimmed control's phrase
    ("Operator controls only", "GPU in use", …) opens its chip's reason in the one bubble, read
    from the chip's HTML by the id `renderers.REASONS` names. The D8 phrase opened the chip's
    whole ⓘ: its lead, the four rows of every operator control and the request's reason, five
    term rows, a bubble of 320 x 507 px that covered controls wherever it could open at 1280 x 720
    and 1850 x 960 (17 of 28 phrases in the read-only probe). What a phrase opens is now within
    the bubble's budget (a lead, at most four rows, `help.TEXT_BUDGET`), leads with the state,
    keeps the request's own reason word for word and ends in the chip's Ref line, so the full
    reference stays reachable; the list of controls stays in the chip's ⓘ."""
    import html
    import re

    from src.webui.components import help as h
    from src.webui.components import renderers as r

    reason = r.REASONS[chip.reason]
    which = "d8" if chip.reason == "d8" else "gpu"
    drawn = re.search(rf'<span id="{re.escape(reason.ref)}" hidden>(.*?)</span>',
                      c.chip_html(chip, which=which), re.S)
    assert drawn, (state, reason.ref)
    opened = html.unescape(drawn.group(1))
    from tests.fixtures.review import copy_review

    copy_review("help-budget", f"chip {state}'s phrase", h.budget_problems(opened, h.TEXT_BUDGET))
    assert _rows(opened) <= h.TEXT_BUDGET.items, (state, _rows(opened), opened)
    lines = h.help_lines(opened)
    assert lines[-1].kind == "ref" and lines[-1].text == h.help_lines(chip.detail)[-1].text, state
    if chip.reason == "d8":
        from src.utils.operator_access import reason_parts

        assert lines[0].text == "This request may not use the operator controls.", lines[0]
        said = reason_parts(chip.detail.split("For this request: ", 1)[1].split("\nRef:")[0])[0]
        assert said in opened, (state, said)


def test_the_gpu_chips_ref_line_names_the_states_and_the_scopes_references():
    """R-HELP (the owner's C9 of 2026-11-24: the full reference stays
    reachable): every GPU chip state's bubble ends in one Ref line that names
    the references its words lean on, the state's own (the workspaces folder's
    variable and guide section, inference's stop route) and the scope's (the
    formal scripts `GPU_SCOPE` names in words). L7's C9 kept only the state's
    own where it had them, to hold the line to two bubble lines: with no
    workspaces folder (every first start) the scripts were named nowhere."""
    from src.webui.components import help as h

    own = {"unset": c.GPU_NOT_CONFIGURED_REF, "inference here": "POST /api/v1/pipeline/stop"}
    gpu = [(name, chip) for name, chip in _every_chip()
           if not name.startswith(("on", "read-only", "placeholder d8"))]
    assert len(gpu) >= 12, [name for name, _ in gpu]
    for name, chip in gpu:
        ref = h.help_lines(chip.detail)[-1]
        assert ref.kind == "ref" and ref.term == h.REF_PREFIX[:-1], name
        named = [part.strip() for part in ref.text.split(",")]
        assert all(script in named for script in c.GPU_SCOPE_REF.split(", ")), (name, ref.text)
        if name in own:
            assert ref.text.startswith(own[name]), (name, ref.text)
        assert len(named) == len(set(named)), (name, ref.text)


def test_every_chip_bubble_leads_with_a_short_line_then_its_lists():
    """R-9: the chips' ⓘ texts go through the one bubble, whose first line is
    its bold lead (`help.help_lines`): each chip state leads with a short
    line (about 90 characters), says the controls and the conditions as
    "- " items (never a typed '•'), and keeps every fact the bubble said."""
    from src.webui.components import help as h

    lock_broken = {**LOCK_FREE, "problem": "the folder is read-only"}
    for state, chip in _every_chip():
        lines = h.help_lines(chip.detail)
        assert len(lines[0].text) <= 100, lines[0].text
        assert all(not line.text.startswith("•") for line in lines), state
    on = h.help_lines(c.d8_chip(ENABLED).detail)
    assert [line.kind for line in on] == ["lead", "para", "para", "para", "para", "para", "item",
                                          "item", "ref"]
    assert [line.term for line in on[1:5]] == ["Data and tests", "Models", "Training", "Service"]
    assert on[0].text == c.D8_ON_LEAD and "ssh -L 8264:localhost:8264" in on[-1].text
    assert "M1" in on[-1].text and "SHEPHERD_DEPLOYMENT_MODE" in on[-1].text
    unset = c.gpu_chip_from(None, {**LOCK_FREE, "unset": True}, operator=True).detail
    assert unset.splitlines()[-1] == (
        f"Ref: SHEPHERD_WORKSPACES_ROOT, deployment guide §4.11, {c.GPU_SCOPE_REF}")
    refused = c.d8_chip(OperatorAccess(False, "not_loopback", "why")).detail
    assert refused.startswith(f"{c.D8_READONLY_LEAD}\n{c.D8_SCOPE}\n\nFor this request: why")
    assert c.gpu_chip_from(None, lock_broken, operator=True).detail.startswith(
        "The GPU lock cannot be used: managed jobs are refused until it is fixed.\n"
        "the folder is read-only")



@pytest.mark.parametrize("errno_name", ["EMFILE", "EIO", "EACCES"])
def test_the_gpu_chip_and_the_read_only_view_say_a_refused_read_in_one_set_of_words(
        monkeypatch, tmp_path, errno_name):
    """BACKLOG 120, fix round 1, F4 (the probe of wt/s120, 2026-12-19): with the workspaces
    folder saved in Settings and the read of the settings file refused, the read-only chip
    said "The GPU lock cannot be used: managed jobs are refused until it is fixed." and the
    read-only deployment view "The GPU lock cannot be checked, so every managed GPU job is
    refused until the settings file can be read: …", and the operator's chip led with
    "cannot be used" before a problem saying "cannot be checked". One rule gives both the
    lead (`server_settings.gpu_lock_lead`): a shortage of open files or another cause is a
    lock not checked; a permission refusal of the file, which the lock's state says in its
    own words, a lock not usable."""
    import errno
    import json

    from src.config import deployment_settings as ds
    from src.utils.deployment_view import as_dict, deployment_view
    from src.utils.gpu_lock import WORKSPACES_ROOT_ENV, lock_state
    from tests.fixtures.refused_reads import RefusedReads, rewrite

    root = tmp_path / "gpu-root"
    root.mkdir()
    settings = tmp_path / "settings" / "deployment.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"format": ds.FORMAT,
                                    "applied": {"workspaces_root": str(root)},
                                    "saved": {"workspaces_root": str(root)}}))
    monkeypatch.setenv(ds.ENV_SETTINGS_FILE, str(settings))
    monkeypatch.delenv(WORKSPACES_ROOT_ENV, raising=False)
    rewrite(settings)
    RefusedReads(monkeypatch, settings, getattr(errno, errno_name), "S120_SYNTHETIC_CHIP")
    lock = lock_state()
    hidden = c.gpu_chip_from(None, lock, operator=False).detail.splitlines()
    shown = c.gpu_chip_from(None, lock, operator=True).detail.splitlines()
    view = as_dict(deployment_view(), paths_shown=False)["gpu_lock"]["problem"]
    # A lock not checked for every class (fix round 2, G5: a permission refusal of the file
    # led "The GPU lock cannot be used: managed jobs are refused until it is fixed.").
    lead = ("The GPU lock cannot be checked: managed jobs are refused until the server can "
            "check it.")
    assert hidden[:2] == [lead, c.GPU_LOCK_WHY_HIDDEN]
    assert shown[0] == lead and shown[1] == lock["problem"]
    assert view == f"{hidden[0]} {hidden[1]}"


@pytest.mark.parametrize("errno_name", ["EACCES", "EPERM"])
def test_a_permission_refusal_of_the_settings_file_leads_the_gpu_lock_as_not_checked(
        monkeypatch, tmp_path, errno_name):
    """BACKLOG 120, fix round 2, G5 (the probe of wt/s120's f1f2057d): with the workspaces
    folder saved in Settings and the read of the settings file refused for permission,
    the operator's GPU chip led "The GPU lock cannot be used: managed jobs are refused
    until it is fixed." over a problem saying "The GPU lock under it cannot be checked
    either, so every managed GPU job is refused until the file can be read.", the
    read-only chip and view said "cannot be used", and CUDA inference "the GPU lock cannot
    be checked": `lock_state` dropped the permission class, so the lead could not tell
    it. A lock not known because the system refused the file's read, for any class, is a
    lock not checked, for every viewer and in the lock's own words; the class stays the
    status's (`refused_by_system`), and only a shortage of open files or another cause is
    said as a start the server could not make."""
    import errno
    import json

    from src.config import deployment_settings as ds
    from src.config.server_settings import GPU_LOCK_NOT_CHECKED
    from src.utils.deployment_view import as_dict, deployment_view
    from src.utils.gpu_lock import WORKSPACES_ROOT_ENV, lock_state
    from tests.fixtures.refused_reads import RefusedReads, rewrite

    root = tmp_path / "gpu-root"
    root.mkdir()
    settings = tmp_path / "settings" / "deployment.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"format": ds.FORMAT,
                                    "applied": {"workspaces_root": str(root)},
                                    "saved": {"workspaces_root": str(root)}}))
    monkeypatch.setenv(ds.ENV_SETTINGS_FILE, str(settings))
    monkeypatch.delenv(WORKSPACES_ROOT_ENV, raising=False)
    rewrite(settings)
    RefusedReads(monkeypatch, settings, getattr(errno, errno_name), "S120_SYNTHETIC_CHIP_PERM")
    lock = lock_state()
    shown = c.gpu_chip_from(None, lock, operator=True).detail.splitlines()
    hidden = c.gpu_chip_from(None, lock, operator=False).detail.splitlines()
    view = as_dict(deployment_view(), paths_shown=False)["gpu_lock"]["problem"]
    assert shown[0] == hidden[0] == GPU_LOCK_NOT_CHECKED
    assert shown[1] == lock["problem"] and lock["problem"].endswith(
        "The GPU lock under it cannot be checked either, so every managed GPU job is refused "
        "until the file can be read.")
    assert "check the file's permissions" in lock["problem"]
    assert view == f"{hidden[0]} {hidden[1]}"
    assert lock["refused_by_system"] == "permission"


#: The header's two chips in a real browser, through the one bubble: each
#: chip's ⓘ clicked, its pinned bubble's body parts read as the bubble built
#: them. Waits for what each click shows, never for a fixed time.
_CHIP_BUBBLES_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const out = {};
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 } });
  await page.goto('file://' + process.argv[2]);
  for (const which of ['d8', 'gpu']) {
    await page.click(`.shep-chip-${which} button.shep-i`);
    await page.waitForFunction(() => {
      const b = document.getElementById('shep-help-bubble');
      return !!b && !b.hidden && b.getAttribute('role') === 'dialog';
    });
    out[which] = await page.evaluate(() => Array.from(
      document.querySelector('#shep-help-bubble .shep-bubble-bd').children).map((el) => (
        { tag: el.tagName.toLowerCase(), cls: el.className, text: el.textContent })));
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => document.getElementById('shep-help-bubble').hidden);
  }
  await browser.close();
  console.log(JSON.stringify(out));
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_each_chip_bubble_ends_with_its_one_ref_line_in_a_browser(tmp_path):
    """T06 review (R-9): with no workspaces folder set, the default of every
    first start, the GPU chip's bubble drew its muted "Ref:
    SHEPHERD_WORKSPACES_ROOT" line third, then the scope's paragraphs and
    list. In a real browser, each chip's pinned bubble now holds one Ref line
    (`p.shep-bubble-ref`), its last part, and its lead first."""
    from src.webui.components import help as h
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    unset = c.gpu_chip_from(None, {**LOCK_FREE, "configured": False, "unset": True,
                                   "path": None}, operator=True)
    page = tmp_path / "chips.html"
    page.write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<style>body {{ margin: 0; font: 15px sans-serif; }} .shep-chips {{ display: flex; gap: 8px;
justify-content: flex-end; padding: 12px; }} {h.HELP_CSS}</style>{h.HELP_HEAD}</head><body>
{c.chips_html(c.d8_chip(ENABLED), unset)}</body></html>""", encoding="utf-8")
    seen = run_node(_CHIP_BUBBLES_JS, tmp_path, str(page))
    for which, parts in seen.items():
        classes = [part["cls"] for part in parts]
        assert classes[0] == "shep-bubble-lead", (which, parts)
        assert classes.count("shep-bubble-ref") == 1 and classes[-1] == "shep-bubble-ref", (
            which, classes)
    assert seen["gpu"][0]["text"] == "GPU jobs are refused until a workspaces folder is set."
    assert seen["gpu"][-1]["text"].startswith("Ref: SHEPHERD_WORKSPACES_ROOT")
    # The state's own references, then the scope's (R-HELP, the owner's C9 of 2026-11-24: the
    # full reference stays reachable; L7's C9 had kept the state's alone); a script's name is
    # never in the body.
    assert seen["gpu"][-1]["text"] == f"Ref: {c.GPU_NOT_CONFIGURED_REF}, {c.GPU_SCOPE_REF}"
    assert not any("train_model.py" in part["text"] for part in seen["gpu"][:-1])
    assert not any("M1" in part["text"] for part in seen["d8"][:-1])
