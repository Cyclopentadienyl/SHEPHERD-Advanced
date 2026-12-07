"""
The walk's verdicts are its own (LR1b)
======================================
LR-E2 (the WebUI skill's §12, "verified independently"): the shared walk may share the
components' marks and the browser's basic primitives, but no gate verdict takes the product's
own "no overflow" or "not covered" as evidence: it never calls the layout pass (``window.ShepShell``,
``cutOf``, ``fadeAt``, ``fadeOf``) and never reads the marks the pass sets (``data-shep-more-edge``,
the cue, fold, narrow, roomy and fit marks, the fade's length). This reads the walk's own source
(`browser.LOOK_JS`, `QUEUE_JS`, `UI_WALK_JS`, `SCROLL_WALK_JS`, and LR1e's `CONDITION_JS`, which applies a
standard test condition and reads back what the browser did), its comments aside, and allows only the marks and
parts it names (`browser.WALK_MARKS`, `browser.WALK_PARTS`).

Module: tests/unit/test_webui_walk_independence.py
"""
from __future__ import annotations

import re
from pathlib import Path

from tests.fixtures import browser

ROOT = Path(__file__).resolve().parents[2]

#: The layout pass's functions (src/webui/shell.py), none of which the walk may call.
_PASS = ("ShepShell", "cutOf", "fadeAt", "fadeOf", "recut", "boxTop", "lastLine", "besides")


def _code(js: str) -> str:
    """A script without its comments (``/* … */`` and a ``//`` after a space or at a line's start)."""
    js = re.sub(r"/\*.*?\*/", "", js, flags=re.S)
    return "\n".join(re.sub(r"(^|\s)//.*$", r"\1", line) for line in js.splitlines())


def _walk() -> str:
    return "\n".join(_code(js) for js in (browser.LOOK_JS, browser.QUEUE_JS, browser.UI_WALK_JS,
                                           browser.SCROLL_WALK_JS, browser.CONDITION_JS))


def _pass_marks() -> set[str]:
    """Every mark the layout pass sets or styles: the ``data-shep-*`` names its script and style
    sheet hold, and its classes and custom properties (`src.webui.style`)."""
    from src.webui import style

    text = (ROOT / "src/webui/shell.py").read_text(encoding="utf-8") + style.SHELL_CSS
    marks = set(re.findall(r"data-shep-[a-z-]+", text))
    marks |= {style.FADE_VAR, style.FOLD_FLOOR, style.FIT_LEAST, style.FIT_WANT, style.FLOOR_VAR,
              style.FOLDED_ATTR, style.NARROW_ATTR, style.ROOMY_ATTR, style.SHORT_ATTR}
    marks |= {style.FIT, style.FIT_WIDE, style.FOLD, style.FOLD_ROOM, style.FOLD_PART, style.SEG_WHOLE,
              style.COL_OPT, style.COL_TWIN, style.CELL_WHOLE, style.CELL_ROOMY, style.RUNNING_MARK,
              style.RUNNING_LINE, "shep-scroll-cue"}
    return marks - {style.LAYOUT_ATTR}


def test_the_walk_reads_only_the_marks_and_parts_it_names():
    """Every ``data-*`` attribute the walk's code reads is one `browser.WALK_MARKS` names with
    what it is read for, and every component class or id one `browser.WALK_PARTS` names; each
    named one is read (no stale name)."""
    code = _walk()
    marks = set(re.findall(r"data-[a-z][a-z-]*", code))
    assert marks == set(browser.WALK_MARKS), (marks - set(browser.WALK_MARKS), set(browser.WALK_MARKS) - marks)
    parts = set(re.findall(r"(?<![\w-])shep-[a-z0-9-]*", code))
    named = {p for group in browser.WALK_PARTS.values() for p in group}
    assert parts == named, (parts - named, named - parts)


def test_no_verdict_calls_the_layout_pass_or_reads_a_mark_it_sets():
    """No call of the layout pass and no mark it sets (its cue, fold, narrow, roomy and fit
    marks, the fade's length) is in the walk's code: the pass's arrangement (`style.LAYOUT_ATTR`)
    is the one it reads, a claim held, never a pass (`browser.WALK_MARKS`)."""
    from src.webui.style import LAYOUT_ATTR

    code = _walk()
    called = [name for name in _PASS if re.search(rf"\b{name}\b", code)]
    assert called == [], called
    marks = _pass_marks()
    assert "data-shep-more-edge" in marks and "data-shep-folded" in marks and "--shep-more-fade" in marks
    read = sorted(m for m in marks if re.search(rf"(?<![\w-]){re.escape(m)}(?![\w-])", code))
    assert read == [], read
    assert "claims" in browser.WALK_MARKS[LAYOUT_ATTR]


def test_the_source_test_finds_a_mark_or_a_call_slipped_in():
    """The broken variants: the walk's code with the old edge-cue reading (``data-shep-more-edge``)
    or a call of the layout pass put back is found; the same words in a comment are not."""
    code = _walk()
    edge = code + "\nconst edgeCue = (e) => e.hasAttribute('data-shep-more-edge');"
    assert "data-shep-more-edge" in set(re.findall(r"data-[a-z][a-z-]*", edge)) - set(browser.WALK_MARKS)
    called = code + "\nconst cut = window.ShepShell.cutOf(e);"
    assert [n for n in _PASS if re.search(rf"\b{n}\b", called)] == ["ShepShell", "cutOf"]
    commented = _code("/* reads data-shep-more-edge */\nconst a = 1; // calls cutOf\n")
    assert "data-shep-more-edge" not in commented and "cutOf" not in commented
