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
wire message).

Module: src/webui/components/notify.py
"""
from __future__ import annotations

import html
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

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
#: A job stopped as the reader asked: its record says it stopped.
STOPPED = Kind("stopped", INFO, "stopped", "its state")
#: A job stopped before it finished, read after the reader was elsewhere: it needs attention.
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


__all__ = ["DURATIONS", "ENDED_EARLY", "ERROR", "ERROR_CHANNEL", "FAILED", "FINISHED", "INFO",
           "KINDS", "LEVELS", "SAVED", "SENT", "STARTED", "STOPPED", "SUCCESS", "TIMED_SECONDS",
           "TITLES", "WARNING", "Event", "Kind", "announce", "toast", "value_text", "words"]
