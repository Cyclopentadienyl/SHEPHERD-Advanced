"""
Toasts: the one entry point over Gradio's own (LR2b).
=====================================================
The WebUI skill's §9a and §11; docs/working/layout-robustness/PLAN.md §6 ("How
the mechanism is built"). Gradio 6.30's ``gr.Success``, ``gr.Info``,
``gr.Warning`` and ``gr.Error`` are reached only through here: no page calls
them itself (`tests/unit/test_webui_notify.py` reads every module of
``src/webui`` for a call). This module owns:

- **the classification.** A toast is event feedback only, for an event that
  has happened. A caller names *what happened*, one of the kinds below
  (`FINISHED`, `SAVED`, `STARTED`, `SENT`, `STOPPED`, `ENDED_EARLY`,
  `FAILED`), never a level: the kind sets the level and the words, so "request
  sent", "job started" and "job done" can never stand for one another. A
  lasting state, a reason, a refusal or guidance has no kind here: it stays in
  the page (§9a's three presentations).
- **the words**: the message shape's first two layers, at most two short
  sentences: the subject and what happened ("Training run gat-7 did not
  finish."), then where to look ("Open Training to see why."). No code, path,
  version or exception text; the lead is in the text, because the toast's
  header shows only the level's word.
- **the escaping**: every value the caller gives (the subject, the place) is
  drawn as text: escaped, and no server path left (`workspaces.redact_server`,
  the dashboard's one redaction), so ``<img src=x onerror=…>`` reads literally.
- **the times**: Success and Info close after `TIMED_SECONDS` (10 s, the
  project's shared default, a project choice rather than a rule or an
  accessibility guarantee); Warning and Error stay until closed
  (``duration=None``, never 0, which closes at once). Gradio's timer closes a
  level's whole group, so the level sets the time and a level never holds a
  timed and an untimed message together (`DURATIONS`).

What Gradio does with a toast (read in the installed package and run in
Chromium, PLAN §6): it reaches only the session whose **queued** event raised
it (a ``queue=False`` event, every timer poll, raises none); every box is
``role=status aria-live=polite``, focus is never moved, its Close button is a
``<button aria-label="Close">``; they stack in Gradio's one ``.toast-wrap``,
which the shell places (`shell.py`'s toast rule and ``TOAST_CSS`` in
`style.py`).

An Error is sent through Gradio's own message channel, the one ``gr.Info``,
``gr.Warning`` and ``gr.Success`` call (``gradio.helpers.log_message``, whose
wire message takes ``"error"``), rather than by raising ``gr.Error``: a raised
error drops every output of its event, and the entry point's Error comes with
the page's own state of the same event (`ERROR_CHANNEL`; its test pins the
wire message). The guard below raises ``gr.Error`` itself only for a listener
with no line of its own, whose outputs all stay as they were anyway.

Two mechanisms rest on it (the skill's §9b; PLAN §6):

- **Unexpected errors** (`guard_listeners`, run by `app.mount_dashboard`): an
  exception a listener does not catch goes to the service log with its
  traceback; a listener that declares its own line (`shell.progress_on(line)`)
  answers with what the page knows there (`unexpected_html`), and a queued one
  raises an Error toast; any other listener answers as Gradio answers an error
  (`gr.Error` in the safe words: its Error toast from a queued event, its
  "Error" mark on the listener's progress target where it has one). The guard
  never guesses a line from a listener's outputs (the review of LR2b: the
  header's chips, a table and the resource panel were taken for lines).
- **Jobs that change while the reader is elsewhere** (`away_notices`): one
  queued listener on a hidden job-marks box that an existing poll writes, run
  only on a change, announcing each change of a job's state once.

Module: src/webui/components/notify.py
"""
from __future__ import annotations

import functools
import html
import inspect
import json
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional

import gradio as gr

from src.webui.components import workspaces

#: The levels, Gradio's own words for them.
SUCCESS, INFO, WARNING, ERROR = "success", "info", "warning", "error"
LEVELS = (SUCCESS, INFO, WARNING, ERROR)

#: Success and Info close after this many seconds (the project's shared default).
TIMED_SECONDS = 10.0

#: **How long each level stays** (§9a): one time per level, so Gradio's timer, which closes a
#: level's whole group, never closes an untimed message with a timed one. None: until closed.
DURATIONS: Dict[str, Optional[float]] = {SUCCESS: TIMED_SECONDS, INFO: TIMED_SECONDS,
                                         WARNING: None, ERROR: None}

#: The header word Gradio draws for each level (its ``title``; 6.30 draws the level's own).
TITLES = {SUCCESS: "Success", INFO: "Info", WARNING: "Warning", ERROR: "Error"}


@dataclass(frozen=True)
class Kind:
    """**What happened**, the one thing a caller chooses: its level and its words. `says`
    follows the subject ("finished"); `look` is what the place shows ("why")."""

    name: str
    level: str
    says: str
    look: str


#: A job or an act finished as asked (the record says so).
FINISHED = Kind("finished", SUCCESS, "finished", "the result")
#: A setting or a record was written (the page shows the saved value).
SAVED = Kind("saved", SUCCESS, "saved", "it")
#: A job started: its record says it runs (never only that it was asked for).
STARTED = Kind("started", INFO, "started", "its progress")
#: A request was accepted; its outcome comes later (a stop asked for, not yet done).
SENT = Kind("sent", INFO, "sent", "its state")
#: A job stopped as a stop asked: its record says so (training's ``stopped``, the other jobs'
#: ``cancelled``, `training_manager`'s ``stopped_status``): an operator's act, no problem.
STOPPED = Kind("stopped", INFO, "stopped", "its state")
#: A job ended before it finished with no stop asked (``interrupted``: the service went away
#: while it ran): it needs attention.
ENDED_EARLY = Kind("ended_early", WARNING, "stopped before it finished", "why")
#: A job ended without finishing: its record says it failed.
FAILED = Kind("failed", ERROR, "did not finish", "why")

KINDS = (FINISHED, SAVED, STARTED, SENT, STOPPED, ENDED_EARLY, FAILED)


@dataclass(frozen=True)
class Event:
    """One event that has happened: its `kind`, its `subject` (who, in the page's words, a
    name or a state word that tells the job apart: "Training run gat-7") and the GUI `place`
    to look ("Training", "Research › Datasets"; none where the reader is already there)."""

    kind: Kind
    subject: str
    place: str = ""


def value_text(value: Any) -> str:
    """A caller's value drawn as text in a toast: no server path left (the dashboard's one
    redaction), its runs of whitespace one space, then escaped, so markup reads literally."""
    return html.escape(workspaces.redact_server(" ".join(str(value or "").split()), ()),
                       quote=False)


def words(event: Event) -> str:
    """**The toast's words** (§9a): the subject and what happened, then where to look; at
    most two short sentences, every value escaped (`value_text`)."""
    said = f"{value_text(event.subject)} {event.kind.says}."
    said = said[:1].upper() + said[1:]
    if event.place:
        said += f" Open {value_text(event.place)} to see {event.kind.look}."
    return said


#: **The Error level's channel** (module docstring): Gradio's own message function, the one
#: ``gr.Info``, ``gr.Warning`` and ``gr.Success`` call, with Gradio's ``"error"`` level.
def _error_channel(message: str, duration: Optional[float]) -> None:
    from gradio.helpers import log_message

    log_message(message, title=TITLES[ERROR], level=ERROR, duration=duration)  # type: ignore[arg-type]


ERROR_CHANNEL: Callable[[str, Optional[float]], None] = _error_channel


def toast(level: str, message: str) -> None:
    """Show `message` (words this module built, escaped) at `level`, for the time the level
    sets. Never raises: a toast is an aid, never what an event's outcome depends on."""
    duration = DURATIONS[level]
    try:
        if level == SUCCESS:
            gr.Success(message, duration=duration)
        elif level == INFO:
            gr.Info(message, duration=duration)
        elif level == WARNING:
            gr.Warning(message, duration=duration)
        else:
            ERROR_CHANNEL(message, duration)
    except Exception:  # noqa: BLE001 - the page's state stands without its toast
        logging.getLogger(__name__).exception("A toast could not be shown")


def announce(event: Event) -> str:
    """**Announce `event`** (the one entry point): its words at its kind's level, for the
    level's time; returns the words (escaped HTML text). Call it only once the event has
    happened (the job record says so), and from a queued event: a ``queue=False`` event raises
    no toast in Gradio 6.30."""
    said = words(event)
    toast(event.kind.level, said)
    return said


# ---------------------------------------------------------------------------
# Unexpected errors (the WebUI skill's §9b; PLAN §6, "Unexpected errors")
# ---------------------------------------------------------------------------
#: **What the page says where an unexpected error left the outcome unknown** (the owner's words
#: of 2026-12-07, in the author's English): the state it knows, how to check, no retry and no
#: unconditional "try again", and never "Nothing changed" (an exception is no rollback).
UNEXPECTED_LEAD = "Unexpected error while processing."
UNEXPECTED_STEP = "Check the job state or refresh the page to confirm the result"
#: The Error toast's words where the page draws that line beside the act (the event, where to
#: look); where the page has no line for it, the toast says the line's own words.
UNEXPECTED_SEE_PAGE = "The page shows what is known."

#: Marks a listener's function the guard has wrapped (`guard_listeners` wraps each once).
GUARDED = "__shep_guarded__"


def unexpected_notice() -> Dict[str, Any]:
    """**An unexpected error as the shared notice draws it** (`renderers.notice_block`): the red
    ✕ of an error, its lead and how to check, "Error: written to the service log" under
    "Details ›", and the live role of the reader's own act failed (``alert``)."""
    from src.utils.version_checker import IN_LOG

    return {"key": "unexpected", "kind": "error", "summary": UNEXPECTED_LEAD,
            "short": UNEXPECTED_LEAD.rstrip(".").lower(), "action": UNEXPECTED_STEP,
            "target": "", "details": (IN_LOG,), "ref": (), "live": "alert"}


def unexpected_html() -> str:
    """The unexpected-error notice drawn (`unexpected_notice`); what a listener's own line
    shows when its listener raised (`guard_listeners`)."""
    from src.webui.components import renderers

    return renderers.notice_block(unexpected_notice(), go=False)


def unexpected_words(*, page_line: bool) -> str:
    """The Error toast's words for an unexpected error: the event, then where to look (the
    page's line beside the act where it draws one, else how to check)."""
    return f"{UNEXPECTED_LEAD} {UNEXPECTED_SEE_PAGE if page_line else UNEXPECTED_STEP + '.'}"


def _line_of(block_fn: Any) -> Optional[int]:
    """**The listener's own line, as the listener declares it**, where the page draws the state
    it knows at the act: the one ``gr.HTML`` it shows its progress on with `shell.progress_on`
    (``show_progress="minimal"``; the page contract: the act's own line, beside or under the
    control that starts it, never a region's content), when it is among its outputs. None for
    every other listener, the guard never guessing a line from its outputs: a region it fills
    (``"full"``: an act that runs for seconds), the region a read or a poll fills (the header's
    chips, a table, the resource panel), several HTML outputs or none (the review of LR2b:
    "its one ``gr.HTML`` output" took the chips of every page, read on every tick, for a line)."""
    outputs = list(block_fn.outputs or [])
    shown = list(getattr(block_fn, "show_progress_on", None) or [])
    if getattr(block_fn, "show_progress", "hidden") != "minimal" or len(shown) != 1 \
            or not isinstance(shown[0], gr.HTML):
        return None
    return next((index for index, output in enumerate(outputs) if output is shown[0]), None)


def _kept(outputs: int, line: int) -> Any:
    """What a listener with its own line answers when it raised: every output as it was
    (``gr.skip()``), its line the unexpected-error notice; one value for one output, as Gradio
    reads a listener's answer."""
    values: list = [gr.skip() for _ in range(outputs)]
    values[line] = unexpected_html()
    return values[0] if outputs == 1 else values


def _failed(name: str, queued: bool, outputs: int, line: Optional[int]) -> Any:
    """An unexpected exception of listener `name` (the one being handled), written to the
    service log with its traceback; never its text, anywhere. With its own line (`_line_of`)
    the line draws the notice and every other output stays, and a queued event adds the Error
    toast. Without one, the guard answers as Gradio answers an error, in the safe words
    (``gr.Error``, untimed, its text not printed): from a queued event Gradio's Error toast, and
    Gradio's own "Error" on the listener's progress target where it names one (a region it
    fills, a select it reloads). A listener that shows no progress has none
    (`shell.no_hidden_progress_targets`): its error is then the toast's alone, or, from a
    ``queue=False`` event, which raises no toast, the service log's (PLAN §6: each page
    declares its acts' lines as it moves, LR3 and LR4)."""
    logging.getLogger(__name__).exception("Unexpected error in the listener %s", name)
    if line is None:
        raise gr.Error(unexpected_words(page_line=False), duration=None,
                       print_exception=False) from None
    if queued:
        toast(ERROR, unexpected_words(page_line=True))
    return _kept(outputs, line)


def guarded(block_fn: Any) -> Callable[..., Any]:
    """**Listener `block_fn`'s function, guarded** (§9b): an exception it raises, other than a
    ``gr.Error`` (an error Gradio shows by design), is an unexpected error (`_failed`), so its
    raw text reaches no toast, footer or Details, and the event answers with what the page
    knows: its own line where it declares one, else Gradio's error in the safe words. The wrapper keeps the function's kind (plain, async, generator), its
    name and its signature (``functools.wraps``), which Gradio reads for its special arguments
    (a ``gr.Request``)."""
    fn = block_fn.fn
    name = getattr(fn, "__qualname__", getattr(fn, "__name__", "listener"))
    queued, outputs, line = bool(block_fn.queue), len(block_fn.outputs or []), _line_of(block_fn)

    if inspect.isasyncgenfunction(fn):
        @functools.wraps(fn)
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            try:
                async for value in fn(*args, **kwargs):
                    yield value
            except gr.Error:
                raise
            except Exception:  # noqa: BLE001 - the unexpected error, said and logged
                yield _failed(name, queued, outputs, line)
    elif inspect.isgeneratorfunction(fn):
        @functools.wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            try:
                yield from fn(*args, **kwargs)
            except gr.Error:
                raise
            except Exception:  # noqa: BLE001
                yield _failed(name, queued, outputs, line)
    elif inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            try:
                return await fn(*args, **kwargs)
            except gr.Error:
                raise
            except Exception:  # noqa: BLE001
                return _failed(name, queued, outputs, line)
    else:
        @functools.wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            try:
                return fn(*args, **kwargs)
            except gr.Error:
                raise
            except Exception:  # noqa: BLE001
                return _failed(name, queued, outputs, line)
    setattr(wrapped, GUARDED, True)
    return wrapped


def guard_listeners(blocks: Any) -> int:
    """**Every listener of `blocks` guarded** (§9b; `app.mount_dashboard`, the one place the
    dashboard is mounted, after every page has registered its listeners): each Python function
    a listener runs is wrapped once (`guarded`) in the place Gradio keeps it, as Gradio's own
    Spaces wrapper does; Gradio's code is not changed. Returns how many it wrapped."""
    count = 0
    for block_fn in blocks.fns.values():
        fn = block_fn.fn
        if fn is None or getattr(fn, GUARDED, False) or getattr(block_fn, "batch", False):
            continue
        block_fn.fn = guarded(block_fn)
        count += 1
    return count


# ---------------------------------------------------------------------------
# Jobs that change while the reader is elsewhere (PLAN §6; the skill's §9a)
# ---------------------------------------------------------------------------
#: A job record's states (its ``status``, `training_manager`) read as an event that has happened:
#: finished, failed, stopped as a stop asked (training's ``stopped``, the other jobs'
#: ``cancelled``: an operator's act, Info) and ended with no stop asked (``interrupted``, a data
#: job the service left behind: Warning). Any other state (queued, starting, running, stopping:
#: a stop asked for, not done) is no event.
EVENT_OF_STATE = {"completed": FINISHED, "failed": FAILED, "stopped": STOPPED,
                  "cancelled": STOPPED, "interrupted": ENDED_EARLY}


def job_marks(states: Mapping[Any, Any]) -> str:
    """**The marks a poll writes beside what it draws** (`away_notices`): each job's key and its
    record's state as the poll read it, in one string that changes only when a state does (so the
    hidden component it fills dispatches its change then, and never on a tick that read the same)."""
    return json.dumps({str(key): str(state) for key, state in states.items() if key is not None},
                      sort_keys=True, separators=(",", ":"))


def read_marks(text: Any) -> Optional[Dict[str, str]]:
    """The marks back (`job_marks`), or None when there are none to read: the string a poll
    wrote in the hidden component, parsed in memory (no file is read). A string that is not
    marks, however nested, or another type, is None, never an error (KI-PROVENANCE-PIN)."""
    try:
        found = json.loads(text) if text else None
    except (TypeError, ValueError, RecursionError):
        return None
    return {str(k): str(v) for k, v in found.items()} if isinstance(found, dict) else None


def job_event(subject: Callable[[str], str], place: str) -> Callable[[str, Optional[str], str],
                                                                       Optional[Event]]:
    """**What a job's change of state says** (`away_notices`' `describe`): an event only for a
    state the record reached (`EVENT_OF_STATE`), named by the page's words for the job
    (`subject(key)`: "Training run gat-7") and the place to look ("Training")."""
    def describe(key: str, before: Optional[str], after: str) -> Optional[Event]:
        kind = EVENT_OF_STATE.get(after)
        return Event(kind, subject(key), place) if kind is not None else None

    return describe


def changes(text: Any, seen: Any, here: Any, *, page: str,
            describe: Callable[[str, Optional[str], str], Optional[Event]]):
    """**This session's reading of the marks** (`away_notices`): the marks it has now seen, and
    the events to announce. Nothing on the first reading (a page load or a refresh: the jobs
    that exist are no event), nothing for a job this session reads for the first time, whatever
    its state (a record already ended when a poll first lists it, as when the poll's list widens
    to another workspace's runs, is a first reading too: the review of LR2b), nothing while the
    reader is on the job's own page (the page shows the change itself), and each change of a
    job's state once (the marks seen move on with it). The marks seen keep every job read in
    this session, so a job that drops out of a reading and comes back is still known. A job that
    starts and ends between two readings is never read live: its own page shows it. A reading
    that holds no marks keeps the ones seen."""
    now = read_marks(text)
    if now is None:
        return seen, []
    if not isinstance(seen, dict):
        return now, []
    known = {**seen, **now}
    if here == page:
        return known, []
    found = []
    for key in sorted(now):
        before = seen.get(key)
        if before is None or now[key] == before:
            continue
        event = describe(key, before, now[key])
        if event is not None:
            found.append(event)
    return known, found


def away_notices(*, page: str, location: Any,
                 describe: Callable[[str, Optional[str], str], Optional[Event]],
                 elem_id: Optional[str] = None) -> Any:
    """**The notices for jobs that change while the reader is elsewhere** (PLAN §6; Training's
    job is wired in LR3a, the others in LR4). Returns a hidden ``gr.Textbox``, the job marks,
    which a poll that already reads the job records adds to its outputs, writing
    `job_marks` of what it read on every tick::

        marks = notify.away_notices(page="training", location=ctx.location,
                                    describe=notify.job_event(run_words, "Training"))
        timer.tick(poll, inputs=[...], outputs=[..., marks], queue=False)   # the existing poll
        # in the poll: return (..., notify.job_marks({job_id: record["status"]}))

    Gradio 6.30 dispatches a hidden component's change from a ``queue=False`` answer (a State's
    it does not), and only when its value changed: so the one queued listener added here runs
    only on a change of a job's state, never on a tick that read the same, and no poll is made
    queued. It compares the marks with the ones this session last saw (a ``gr.State``: no store;
    a refresh starts a session whose first reading announces nothing) and announces each change
    the record shows as having happened (`describe`, `job_event`) while the reader is not on
    `page`, once. The poll that writes the marks must run whichever page is shown (the shell's
    timers do; a page's own poll that skips its work while another page is shown reads no change
    then); nothing waits on the toast, and the page's job state is the poll's, as before."""
    marks = gr.Textbox(visible=False, elem_id=elem_id, elem_classes=["shep-job-marks"])
    seen = gr.State(None)

    def _announce(text: Any, last: Any, here: Any) -> Any:
        now, events = changes(text, last, here, page=page, describe=describe)
        for event in events:
            announce(event)
        return now

    marks.change(_announce, inputs=[marks, seen, location], outputs=[seen], queue=True,
                 show_progress="hidden", show_progress_on=[], trigger_mode="always_last",
                 concurrency_limit=None)
    return marks


__all__ = ["DURATIONS", "ENDED_EARLY", "ERROR", "ERROR_CHANNEL", "EVENT_OF_STATE", "FAILED",
           "FINISHED", "GUARDED", "INFO", "KINDS", "LEVELS", "SAVED", "SENT", "STARTED", "STOPPED",
           "SUCCESS", "TIMED_SECONDS", "TITLES", "UNEXPECTED_LEAD", "UNEXPECTED_SEE_PAGE",
           "UNEXPECTED_STEP", "WARNING", "Event", "Kind", "announce", "away_notices", "changes",
           "guard_listeners", "guarded", "job_event", "job_marks", "read_marks", "toast",
           "unexpected_html", "unexpected_notice", "unexpected_words", "value_text", "words"]
