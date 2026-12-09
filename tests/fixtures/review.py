"""
The two classes of finding and the review report (LR1a)
=======================================================
The WebUI skill's §12 (LR-D4, with the owner's supplement LR-S, O1 and O2; the layout-robustness
PLAN's §5.2) splits what the tests find in two:

- **gate** (`GATE`): text or a control covered or clipped, data that cannot be reached or is not
  whole, an operation that goes wrong, focus lost, a hint on the wrong target, a required
  accessibility value missed, unsafe output. A gate finding fails its test, as every finding did;
- **visual review** (`VISUAL`), and its class for words, **copy review** (`COPY`): preferences of
  shape (how many lines or columns, side by side, edges flush, gaps) and of wording (lengths,
  separator counts, the help budget, the banned words and semicolons, the type scale). A review
  finding never fails a test and is never dropped: it is written to the review report, one JSON
  line each, for the owner to accept or not.

`RULES` names every rule of the shared walk (`browser.LAYOUT_RULES`, `browser.UI_RULES`,
`browser.repeat_problems`) and every wording test, each in exactly one class, with where §5.2
puts it. A walk's rules return their findings as entries (`finding`); `gate_lines` writes the
review ones to the report (`record`) and gives back the gate's as the lines a test asserts empty.
A wording test reports its review findings with `copy_review`.

**A report entry** says where it was found (``stop``: page, state, size, condition, and the
walk's tag and drawer; none for a wording test, which names its text in ``where``), the rule
and its class, the finding's words (``text``), the walk's screenshot of that stop (``shot``),
and the base revision's screenshot of it (``base``): with a folder of the base's screenshots
(`BASE_ENV`), each under its stop's state and condition by the walk's name
(``<state>/<condition>/<page>…_<w>x<h>.png``, `base_shot`), the base's shot, the share of pixels
that differ and a diff image; without one, `NO_BASE` (a stop's shot is never compared with another
state's or condition's of the same name). The test that found it is ``test``.

**Where entries go:** the report a walk keeps in its own folder (`browser.walk_ui` names it in
each stop's ``report``; `walk_review` reads one walk's back), and the run's report
(`REPORT_ENV`: ``tests/conftest.py`` names a file in the run's temporary folder unless the
caller named one, e.g. a delivery's evidence folder, and the run's summary counts its entries
and names it). `read` reads a report, each entry once.

Module: tests/fixtures/review.py
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

GATE, VISUAL, COPY = "gate", "visual-review", "copy-review"
CLASSES = (GATE, VISUAL, COPY)

#: The run's report (a JSON-lines file every review entry of the run is appended to).
REPORT_ENV = "SHEP_REVIEW_REPORT"
#: A folder of the base revision's screenshots, each under its stop's state and condition by the
#: walk's name (``<state>/<condition>/<page>…_<w>x<h>.png``; a stop with no state, ``none``): the
#: folder a base run's walk was given for its shots (`browser.walk_ui`'s ``shots``), as it is.
BASE_ENV = "SHEP_REVIEW_BASE"
#: What an entry says when no screenshot of the base revision's is at hand.
NO_BASE = "no base shot"

#: **Every rule and wording test, by class** (the skill's §12; the PLAN's §5.2, its file:line
#: references at ``c52db25``): rule -> (class, where it is and why it is in that class).
RULES: dict[str, tuple[str, str]] = {
    # The layout rules (`browser.layout_problems`, LOOK_JS' ``layout``).
    "narrow-box": (GATE, "an operation: a box too narrow to hold its value (browser.py:446, 751-756)"),
    "overlap": (GATE, "covered: two controls over each other (446-449, 757-774), or words drawn over a control, "
                      "the shell's header included (the review of LR1)"),
    "clipped": (GATE, "covered or clipped: a control or a text line cut by a box (465-466, 775-790, 1195-1221)"),
    "empty-region": (GATE, "data unreachable: a panel with nothing under its header (869)"),
    "help-on-page": (GATE, "a hint on the wrong target: a help text drawn on the page (875)"),
    "pointer-words": (GATE, "a hint on the wrong target: words that point at a reason drawn elsewhere (882-906)"),
    "dimmed-words": (GATE, "a hint on the wrong target: a dimmed control's words name its state (882-906)"),
    "adjacency": (GATE, "a hint on the wrong target: a dimmed control's aria-describedby missing, not drawn, not "
                        "worded, not next in reading order, or not seen with it when either is brought into view "
                        "(LR1c; it replaces disabled-reason's verdict, which read a reason by its place, "
                        "959-963, 1252-1293)"),
    "reach": (GATE, "data unreachable: a folded fact more than one activation away, or its toggle not drawn (LR1c)"),
    "next-step": (GATE, "data unreachable: a primary action and its line not seen together when either is brought "
                        "into view (LR1c; the skill's §2, When room runs out)"),
    "scroll-relation": (GATE, "the scroll relation: a region the keyboard or the wheel does not scroll, focus "
                              "trapped in it, or a sideways frame in another (LR1c; real keys, wheel and Tab)"),
    "in-view": (GATE, "data unreachable: drawn past the window where neither the document nor a region in view "
                      "scrolls to it, at every window (937-941, 1068-1090; the review of LR1: no longer dropped below "
                      "the floor's constants)"),
    "scroll-cue": (GATE, "covered: a region with more and no cue, a line under the edge with none (942-950, 1091-1137)"),
    "token-break": (GATE, "data not whole: a token broken against its text role (964, 1294-1333)"),
    "chain-break": (GATE, "data not whole: a chip or a fact of a chain broken (966-969, 1367-1418)"),
    "sideways-scroll": (GATE, "data unreachable: the skill's §2 sideways frame, restated by LR1c: a table whose "
                              "rows lose their identity at the frame's far end (was: any region scrolling sideways "
                              "with no cue in words, 1180-1194; the cue is scroll-cue's, the keys scroll-relation's)"),
    "tab-groups": (GATE, "an operation: the research tabs out of order, or anything but a tab in the tablist "
                         "(470-471, 912-930, 2292-2294, 2302-2303)"),
    "floor": (GATE, "data unreachable: at or above the floor the page scrolls sideways, or side by side the "
                    "frame scrolls (2252-2260); its below-the-floor and stacked branches are retired (LR-S O3, O5; "
                    "their replacement is LR2g's)"),
    "settle": (GATE, "an operation: a stop that never holds still (2224-2227, 2278-2281)"),
    "beside": (VISUAL, "shape: a two-line text beside a control (440-445, 722-750)"),
    "orphan": (VISUAL, "shape: a choice group leaving one option alone (450-451, 823-835)"),
    "centred": (VISUAL, "shape: a control centred in a tall row (452-455, 791-822)"),
    "split-group": (VISUAL, "shape: a group's controls on two lines (456-457, 836-844)"),
    "edge": (VISUAL, "shape: a text off its panel heading's edge (458-464, 845-868)"),
    "wrap-end": (VISUAL, "shape: a bar's later line not on its start edge (957-958, 1222-1251)"),
    "row-top": (VISUAL, "shape: labels of one row off one line (970-975, 1419-1462)"),
    "row-control-top": (VISUAL, "shape: first controls of one row off one line (970-975, 1419-1462)"),
    "row-height": (VISUAL, "shape: a row's height set by a cell out of view (976-978, 1465-1482)"),
    "tab-lines": (VISUAL, "shape: the research tabs on more than one line, a separator at a line's start "
                          "(2295-2301)"),
    "fade-cover": (GATE, "covered: at a region's top state its fade over a control or a field's label or note "
                         "(LR-S2 §3; checkpoint A's question 10, (b), 2026-12-09: it replaces edge-heading, a region "
                         "ending at a lone heading, D4 withdrawn for titles)"),
    "notice-repeat": (VISUAL, "shape: a notice drawn twice on a screen (2286-2289); a gate finding only where it "
                              "misleads (LR-S O2)"),
    "reason-repeat": (VISUAL, "shape: a cause's whole reason said twice on a screen (2282-2285); a gate finding "
                              "only where it misleads (LR-S O2)"),
    "sliver": (GATE, "covered or clipped: a sliver of a line at a region's edge, under the fade or the edge cue "
                     "alike (LR1d; BACKLOG 101; the edge cue's exemption at browser.py:1101-1102 removed)"),
    "punct-split": (GATE, "data misread: a number parted at its own punctuation, a digit each side (LR1d; the "
                          "line led by closing punctuation where it misleads, LR-S O2)"),
    "target-size": (GATE, "accessibility: a pointer target under 24 x 24 CSS px with none of WCAG 2.5.8's "
                          "exceptions (spacing, an equivalent control, inline, the browser's own) (LR1d)"),
    "hint-order": (GATE, "a hint on the wrong target: a control's drawn hint not next to it in reading order (LR1d)"),
    "unsafe-output": (GATE, "unsafe output: an unexpected exception's text or a server path shown, in a toast, the "
                            "footer, Details or anywhere else (LR1d; the skill's §9b)"),
    "toggle-keeps": (GATE, "an operation: a fold or Details toggle that changes input or a selection or loses focus "
                           "(LR1d)"),
    "reflow-keeps": (GATE, "an operation: a reflow (the window's change) that changes input or a selection or loses "
                           "focus (LR1d)"),
    "focus-sticky": (GATE, "focus lost: anything sticky or fixed over a focused control (LR1d)"),
    "reflow-2d": (GATE, "data unreachable, WCAG 1.4.10: at the reflow's width (320 CSS px or less) anything but a "
                        "table or a picture scrolls sideways (the skill's §2: forms and prose reflow; the review of "
                        "LR1: sideways-region was visual review at every width)"),
    "cue-contrast": (VISUAL, "shape: a sideways frame's shade under 3:1 against the frame at its darkest (BACKLOG 100 "
                             "(b)'s question, whether the shade is enough; the cue's presence is scroll-cue's gate)"),
    "tab-reach": (GATE, "focus lost: an enabled control the real Tab from the page's start never reaches once the "
                        "focus went round the page (the review of LR1; the skill's §12), or a walk that could not "
                        "measure it, said as not measured"),
    "left-open": (GATE, "covered: a select's option list the real Tab opened stays drawn after the focus left the "
                        "select, over what lies under it (the recheck of LR1, R2-TAB-1; Gradio 6.30's lists)"),
    "sideways-region": (VISUAL, "shape: a region of anything but a table or a picture scrolls sideways (the skill's "
                                "§2: forms and prose reflow instead; its cue is scroll-cue's and its keys and wheel "
                                "scroll-relation's, both the gate's; the old sideways-scroll failed on it, "
                                "browser.py:1180-1194; LR1's pass condition)"),
    "lead-punct": (VISUAL, "shape: a line led by closing punctuation, named with its shared root (BACKLOG 99, LR2a; "
                           "the mirror of sep-end; LR-S O2: the gate's only where it misleads, punct-split)"),
    "reason-place": (VISUAL, "shape: a dimmed control's reason not on its line or within its height under it "
                             "(disabled-reason's reading by place, LR1c: a reason moved under its button is usable, "
                             "UI-SW-ER3 C)"),
    "shape-pin": (VISUAL, "shape: a page test's pinned arrangement (a same top, an unchanged box, one line, an "
                          "end within 1 px, a gap of so many px, a box so tall), reported where its shape differs "
                          "(LR1c: the drawer, Codex's 36c4f4d item 3; the toolbar's Order, _TOOLBAR_JS; LR1f: the "
                          "header on one line, Training's resources line at its run view's foot, Back to the list's "
                          "32 px, the Models export form's box gaps; the PLAN's §5.2 and LR1_PINS.md)"),
    "sep-end": (VISUAL, "shape: a separator ending a line (965, 1352-1365); every fact stays whole and in view "
                        "(LR-S O2, the PLAN's §5.2)"),
    # The shared UI measurement check (`browser.ui_problems`).
    "page-sideways": (GATE, "data unreachable: the page scrolls sideways (2039-2040)"),
    "region-nested": (GATE, "the scroll relation: a scroll region inside another (2042-2045)"),
    "regions-per-area": (GATE, "the scroll relation: two scroll regions in one area (2046-2048)"),
    "focus-covered": (GATE, "focus lost: a focused control out of view or covered (2049-2050)"),
    "focus-cue": (GATE, "focus lost: a focus cue under 3:1 (2051-2052, 1568-1569)"),
    "text-floor": (GATE, "accessibility: text under the floor, 0.875 of the reader's default size (14 px by "
                         "default; 2053-2055; the review of LR1: a fixed 14 px passed text that ignores the setting)"),
    "field-border": (GATE, "accessibility: an enabled field's border under 3:1 (2062-2064)"),
    "label-cut": (GATE, "covered: a field label cut by its field (2068-2070)"),
    "stage-hint": (GATE, "a hint on the wrong target: no stage hint, or one in other words, cut, over a tab, in "
                         "the tablist, under 14 px or like a control (2071-2079)"),
    "type-scale": (COPY, "the three sizes and two weights (2056-2059)"),
    "upper-case": (COPY, "label styles: text drawn upper case (2060-2061)"),
    "label-styles": (COPY, "label styles: field labels in more than one style (2065-2067)"),
    "option-separators": (COPY, "a choice or an option with more than one ' · ' (2080-2082)"),
    "separators": (COPY, "a line's or a table cell's ' · ' count, pinned by a page test (LR1f; LR-S O1: a separator "
                         "count is a writing preference, the facts it joins kept whole is the gate's)"),
    # The repeat count (`browser.repeat_problems`).
    "fingerprint-repeat": (VISUAL, "a fingerprint, run id or name repeated, with its reason (repeat_problems)"),
    # The wording tests.
    "help-budget": (COPY, "budget_problems: lead, item, word and sentence lengths, item forms, codes outside the "
                          "Ref line (test_webui_help.py and the pages' budget tests)"),
    "semicolons": (COPY, "the WebUI's own sentences and function texts hold no semicolon (test_webui_help.py)"),
    "banned-words": (COPY, "words a message never says, help.NOT_SAID (test_webui_package_panel.py)"),
    "lengths": (COPY, "lead, sentence, phrase and label lengths outside the help budget (the 20-word lead, "
                      "the five-word phrase, a lead of 90 characters: the pages' wording tests)"),
    "option-length": (COPY, "an option at most its length (test_webui_models_page.py, test_diagnosis_panel.py)"),
    "option-unique": (GATE, "data: options that cannot be told apart (test_webui_models_page.py, "
                            "test_diagnosis_panel.py)"),
    "verbatim-source": (GATE, "data: a governed note or an API-worded lead keeps its words (test_webui_help.py)"),
    "literal-escape": (GATE, "unsafe output: a value drawn unescaped (the literal-text escape tests, e.g. "
                             "test_webui_renderers.py's notice and summary-list tests)"),
}


def cls(rule: str) -> str:
    """The class of `rule` (`RULES`); a rule not listed is an error, never a silent gate."""
    return RULES[rule][0]


def finding(rule: str, text: str, *, where: str, line: str | None = None,
            stop: dict[str, Any] | None = None) -> dict[str, Any]:
    """One finding of `rule`, as an entry (its class from `RULES`): `where` it was found, its
    words, the line a gate test prints (``"<where>: <rule>: <text>"`` unless given), and the
    walk's `stop` it was found at (its page, state, size, condition, tag and drawer, its
    screenshot and its walk's report)."""
    stop = stop or {}
    return {"class": cls(rule), "rule": rule, "where": where, "text": text,
            "line": line if line is not None else f"{where}: {rule}: {text}",
            "stop": {k: stop.get(k) for k in ("page", "state", "size", "tag", "open", "engine")}
            | {"condition": stop.get("condition") or ("baseline" if stop else None)},
            "shot": stop.get("shot"), "report": stop.get("report")}


_DIFFS: dict[tuple[str, str], Any] = {}


def stop_folder(root: str | Path, state: str | None, condition: str | None) -> Path:
    """**The one layout of a walk's screenshots** (``<state>/<condition>/`` under `root`; a stop with
    no state, ``none``; the baseline, ``baseline``): where `browser.walk_ui` writes a stop's shot and
    where `base_shot` looks the base's up, so a base run's shots folder is a base folder as it is
    (the recheck of LR1, R2-DOC-2: the lookup had this layout and the walk wrote its shots flat)."""
    return Path(root) / (state or "none") / (condition or "baseline")


def base_shot(folder: str | Path, shot: str, stop: dict[str, Any] | None) -> Path:
    """Where the base revision's screenshot of a stop's `shot` lies in `folder` (`BASE_ENV`): under
    the stop's state and condition (`stop_folder`; the review of LR1: by its name alone, a DejaVu
    Sans stop was compared with the baseline's shot and an empty state's with a configured one's)."""
    stop = stop or {}
    return stop_folder(folder, stop.get("state"), stop.get("condition")) / Path(shot).name


def _base(shot: str | None, report: Path | None, stop: dict[str, Any] | None = None) -> Any:
    """The base revision's screenshot of `shot` at its `stop` and how it differs (`BASE_ENV`,
    `base_shot`), else `NO_BASE`: the base's path, the share of pixels that differ, and a diff
    image beside `report` (the pixels that differ, kept bright)."""
    folder = os.environ.get(BASE_ENV)
    if not shot or not folder or not base_shot(folder, shot, stop).is_file():
        return NO_BASE
    base = base_shot(folder, shot, stop)
    key = (str(base), shot)
    if key not in _DIFFS:
        from PIL import Image, ImageChops

        with Image.open(base) as a, Image.open(shot) as b:
            a, b = a.convert("RGB"), b.convert("RGB")
            if a.size != b.size:
                _DIFFS[key] = {"shot": str(base), "changed": 1.0, "sizes": [list(a.size), list(b.size)]}
            else:
                diff = ImageChops.difference(a, b).convert("L").point(lambda v: 255 if v > 16 else 0)
                changed = sum(diff.histogram()[255:]) / (a.size[0] * a.size[1])
                out = None
                if changed and report is not None:
                    out = report.parent / "review-diffs" / base.relative_to(folder)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    diff.save(out)
                _DIFFS[key] = {"shot": str(base), "changed": round(changed, 5),
                               "diff": str(out) if out else None}
    return _DIFFS[key]


def record(found: Iterable[dict[str, Any]], report: str | Path | None = None) -> list[dict[str, Any]]:
    """**Write every review finding of `found` to the report** (never a gate finding, which its
    test fails on), one JSON line each: to `report` alone when given (a self-test's own file,
    so made-up findings never reach the run's report), else to the walk's own report its stop
    names and to the run's (`REPORT_ENV`). Returns the entries written."""
    run = os.environ.get(REPORT_ENV)
    test = os.environ.get("PYTEST_CURRENT_TEST")
    written = []
    for f in found:
        if f["class"] == GATE:
            continue
        if report:
            targets = [Path(report)]
        else:
            targets = sorted({Path(p) for p in (f.get("report"), run) if p}, key=str)
        entry = {k: v for k, v in f.items() if k not in ("line", "report")}
        # A diff image beside the walk's own report (its folder holds the walk's shots too).
        place = report or f.get("report") or run
        entry["base"] = _base(f.get("shot"), Path(place) if place else None, f.get("stop"))
        entry["test"] = test
        for path in targets:
            path.parent.mkdir(parents=True, exist_ok=True)
            # A lone half of a surrogate pair (words a browser cut by code units) is written as its
            # escape, never refused: a review finding never fails its test (the review of LR1).
            with path.open("a", encoding="utf-8", errors="backslashreplace") as out:
                out.write(json.dumps(entry, ensure_ascii=False) + "\n")
        written.append(entry)
    return written


def gate_lines(found: Iterable[dict[str, Any]], report: str | Path | None = None) -> list[str]:
    """The gate's findings of `found`, one line each (what a test asserts empty), the review
    findings written to the report (`record`) on the way."""
    found = list(found)
    record(found, report)
    return [f["line"] for f in found if f["class"] == GATE]


def review_lines(found: Iterable[dict[str, Any]]) -> list[str]:
    """The review findings of `found` (visual and copy review), one line each, nothing written:
    what a rule's own self-test reads."""
    return [f["line"] for f in found if f["class"] != GATE]


def visual_review(rule: str, where: str, texts: Iterable[str],
                  report: str | Path | None = None) -> list[dict[str, Any]]:
    """**A page test's shape findings, visual review** (`rule` a visual-review rule of `RULES`, e.g.
    ``shape-pin``): each written to the report as `copy_review` writes words; never fails."""
    if cls(rule) != VISUAL:
        raise ValueError(f"{rule} is not a visual-review rule")
    return record([finding(rule, text, where=where) for text in texts], report)


def copy_review(rule: str, where: str, texts: Iterable[str],
                report: str | Path | None = None) -> list[dict[str, Any]]:
    """**A wording test's review findings** (`rule` a copy- or visual-review rule of `RULES`):
    each text found about `where` (a help key, a constant's name) written to the report
    (`record`); never fails. Returns the entries written."""
    if cls(rule) == GATE:
        raise ValueError(f"{rule} is a gate rule: its test asserts it, it is never only reported")
    return record([finding(rule, text, where=where) for text in texts], report)


def review_options(where: str, texts: Iterable[str], chars: int,
                   report: str | Path | None = None) -> list[dict[str, Any]]:
    """**Options' length and separators, copy review** (LR-S O1): each option of `texts` longer
    than `chars` (``option-length``) or holding more than one " · " (``option-separators``)
    written to the report; never fails. That options are told apart (``option-unique``) is the
    gate's, which the caller asserts."""
    texts = list(texts)
    return (copy_review("option-length", where, [f"an option of {len(t)} characters (at most {chars}): {t!r}"
                                                 for t in texts if len(t) > chars], report)
            + copy_review("option-separators", where, [f"more than one ' · ' in {t!r}"
                                                       for t in texts if t.count(" · ") > 1], report))


def review_separators(where: str, texts: Iterable[str], most: int = 1, *, exact: bool = False,
                      report: str | Path | None = None) -> list[dict[str, Any]]:
    """**A line's or a cell's separator count, copy review** (LR1f; LR-S O1): each text of `texts`
    holding more than `most` " · " (or, `exact`, any other number) written to the report as
    ``separators``; never fails. The facts a separator joins, each kept whole, are the gate's,
    which the caller asserts by the words themselves."""
    texts = list(texts)
    off = [t for t in texts if (t.count(" · ") != most if exact else t.count(" · ") > most)]
    return copy_review("separators", where, [f"{t.count(' · ')} ' · ' (the test's {most}) in {t!r}" for t in off],
                       report)


def read(path: str | Path) -> list[dict[str, Any]]:
    """A report's entries, each once (an entry recorded twice, by two reads of one walk, is one;
    entries of stops in two states or conditions are two, though their words and place agree)."""
    path = Path(path)
    if not path.is_file():
        return []
    seen, out = set(), []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        stop = entry.get("stop") or {}
        key = (entry["rule"], entry["where"], entry["text"], entry.get("shot"), stop.get("state"),
               stop.get("condition"))
        if key not in seen:
            seen.add(key)
            out.append(entry)
    return out


def walk_review(seen: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The review entries recorded for a walk's stops (`browser.walk_ui`'s `seen`), from the
    report each stop names."""
    reports = {s["report"] for s in seen if s.get("report")}
    return [e for path in sorted(reports) for e in read(path)]


__all__ = ["BASE_ENV", "CLASSES", "COPY", "GATE", "NO_BASE", "REPORT_ENV", "RULES", "VISUAL", "base_shot", "cls",
           "stop_folder",
           "copy_review", "finding", "gate_lines", "read", "record", "review_lines", "review_options",
           "review_separators", "visual_review", "walk_review"]
