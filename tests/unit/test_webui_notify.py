"""
Toasts through one entry point, and an unexpected exception said safely (LR2b)
==============================================================================
The WebUI skill's §9a, §9b and §11; docs/working/layout-robustness/PLAN.md §6
("How the mechanism is built", "Unexpected errors", "Checks").

- `src/webui/components/notify.py` is the one entry point over Gradio's toasts: no
  page calls ``gr.Info``, ``gr.Warning``, ``gr.Success`` or ``gr.Error`` itself; a
  caller names what happened and the entry point chooses the level, the words, the
  escaping and the time (Success and Info 10 s, Warning and Error until closed).
- An unexpected exception in a listener (`notify.guard_listeners`, at the mount) goes
  to the service log with its traceback; the event still answers with what the page
  knows (its line, where it has one), and a queued event raises an Error toast in the
  page's words; ``show_error`` is off, so Gradio shows no exception text of its own.
- Gradio's ``.toast-wrap`` sits under the header and moves off the control in use.

Module: tests/unit/test_webui_notify.py
"""
from __future__ import annotations

import ast
import inspect
import logging
from pathlib import Path

import gradio as gr
import pytest

from src.webui.components import notify

ROOT = Path(__file__).resolve().parents[2]
WEBUI = ROOT / "src" / "webui"
#: An exception's text that must reach no reader: a server path and markup.
SECRET = "/home/secret/path/libvoyager.so: <img src=x onerror=alert(1)>"


# ---------------------------------------------------------------------------
# The entry point (part 1)
# ---------------------------------------------------------------------------
_TOASTS = {"Info", "Warning", "Success", "Error"}


def _toast_calls(path: Path) -> list[str]:
    """Each use of Gradio's toasts in `path`: ``gr.Info(…)`` and the like (a call, a raise or a
    name taken), an import of one of them from gradio, and Gradio's message function."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _TOASTS | {"log_message"} \
                and isinstance(node.value, ast.Name) and node.value.id in {"gr", "gradio", "helpers"}:
            found.append(f"{path.relative_to(ROOT)}:{node.lineno} {node.value.id}.{node.attr}")
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("gradio"):
            for alias in node.names:
                if alias.name in _TOASTS | {"log_message"}:
                    found.append(f"{path.relative_to(ROOT)}:{node.lineno} import {alias.name}")
    return found


def test_no_page_calls_gradios_toasts_itself():
    """Every toast goes through `notify` (the skill's §9a): a page that called ``gr.Info``
    itself would choose its own level, words and time."""
    own = WEBUI / "components" / "notify.py"
    found = [hit for path in sorted(WEBUI.rglob("*.py")) if path != own for hit in _toast_calls(path)]
    assert found == []
    assert _toast_calls(own), "the entry point reaches Gradio's toasts"


def test_each_level_has_one_time_and_none_is_zero():
    """Success and Info close after the shared default (10 s); Warning and Error stay until
    closed (None, never 0, which Gradio closes at once). One time per level, so Gradio's timer,
    which closes a level's whole group, never closes an untimed toast with a timed one."""
    assert notify.DURATIONS == {notify.SUCCESS: 10.0, notify.INFO: 10.0,
                                notify.WARNING: None, notify.ERROR: None}
    assert notify.TIMED_SECONDS == 10.0
    assert 0 not in notify.DURATIONS.values()
    assert {kind.level for kind in notify.KINDS} == set(notify.LEVELS)


def test_what_happened_sets_the_level_and_the_words():
    """A caller names what happened, never a level: "request sent", "started" and "finished"
    are three kinds with three sets of words; at most two sentences, the place's in the second."""
    said = {kind.name: notify.words(notify.Event(kind, "training run gat-7", "Training"))
            for kind in notify.KINDS}
    assert said["finished"] == "Training run gat-7 finished. Open Training to see the result."
    assert said["failed"] == "Training run gat-7 did not finish. Open Training to see why."
    assert said["started"].startswith("Training run gat-7 started.")
    assert said["sent"].startswith("Training run gat-7 sent.")
    assert said["ended_early"].startswith("Training run gat-7 stopped before it finished.")
    assert len(set(said.values())) == len(said)
    for text in said.values():
        assert text.count(". ") <= 1 and text.endswith(".")
    assert notify.words(notify.Event(notify.SAVED, "the data locations")) \
        == "The data locations saved."
    levels = {kind.name: kind.level for kind in notify.KINDS}
    assert levels == {"finished": "success", "saved": "success", "started": "info",
                      "sent": "info", "stopped": "info", "ended_early": "warning",
                      "failed": "error"}


def test_every_value_in_a_toast_is_escaped_and_names_no_server_path():
    """``<img src=x onerror=…>`` comes out literal (escaped), and a server path in a caller's
    value is redacted as every page redacts it."""
    said = notify.words(notify.Event(notify.FAILED, f"run {SECRET}", "Training <b>x"))
    assert "<img" not in said and "&lt;img src=x onerror=alert(1)&gt;" in said
    assert "/home/secret" not in said and "a server path" in said
    assert "<b>" not in said and "Open Training &lt;b&gt;x to see why." in said


def test_announce_reaches_gradio_at_its_levels_time(monkeypatch):
    """Each level reaches its own Gradio function with its level's time; the Error level its
    message channel (no raise: the event's outputs are drawn with it)."""
    seen = []
    for name in ("Success", "Info", "Warning"):
        monkeypatch.setattr(gr, name, lambda message, duration=10, _n=name, **_: seen.append(
            (_n, message, duration)))
    monkeypatch.setattr(notify, "ERROR_CHANNEL", lambda message, duration: seen.append(
        ("Error", message, duration)))
    for kind in (notify.FINISHED, notify.STARTED, notify.ENDED_EARLY, notify.FAILED):
        notify.announce(notify.Event(kind, "run a"))
    assert [(n, d) for n, _m, d in seen] == [("Success", 10.0), ("Info", 10.0),
                                            ("Warning", None), ("Error", None)]


def test_a_toast_that_cannot_be_shown_breaks_nothing(monkeypatch, caplog):
    def broken(*_a, **_k):
        raise RuntimeError("no queue")

    monkeypatch.setattr(gr, "Success", broken)
    with caplog.at_level(logging.ERROR, logger=notify.__name__):
        assert notify.announce(notify.Event(notify.FINISHED, "run a")) == "Run a finished."
    assert "A toast could not be shown" in caplog.text


def test_gradios_error_channel_takes_the_error_level():
    """The Error level goes through Gradio's own message function with ``"error"`` (what
    ``gr.Warning`` calls with ``"warning"``): this Gradio's wire message takes it, and its
    browser client draws an error toast for it (the browser test below)."""
    from gradio.helpers import log_message
    from gradio.server_messages import LogMessage

    assert LogMessage(log="x", level="error", title="Error", duration=None).level == "error"
    assert {"message", "title", "level", "duration"} <= set(inspect.signature(log_message).parameters)
    assert notify.ERROR_CHANNEL is notify._error_channel


def test_gradios_toast_wrap_is_in_the_inventory_and_placed_by_the_shell():
    """``.toast-wrap`` is a Gradio-internal class the shell styles (the skill's §11 inventory):
    this Gradio still draws it, each toast as a ``role=status`` box with a Close button, and
    the shell's style sheet places it under the header and, marked, over the footer's top."""
    from src.webui import shell, style

    assets = Path(gr.__file__).parent / "templates" / "frontend" / "assets"
    css = "".join(p.read_text(encoding="utf-8") for p in assets.glob("statustracker-*.css"))
    js = "".join(p.read_text(encoding="utf-8") for p in assets.glob("statustracker-*.js"))
    assert ".toast-wrap" in css and "position:fixed" in css
    assert 'role="status" aria-live="polite" data-testid="toast-body"' in js
    assert '<button type="button" aria-label="Close" data-testid="toast-close"' in js
    assert ".toast-wrap {\n  top: calc(var(--shep-toast-top, 0px)" in style.SHELL_CSS
    assert 'html[data-shep-toasts="low"] .toast-wrap {' in style.SHELL_CSS
    assert "'data-shep-toasts'" in shell.SHELL_HEAD and "'--shep-toast-top'" in shell.SHELL_HEAD
    assert "#shep-help-bubble, .toast-wrap'" in shell.SHELL_HEAD    # a toast lays nothing out
