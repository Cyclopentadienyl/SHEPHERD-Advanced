"""
The two classes of finding and the review report (LR1a)
=======================================================
The WebUI skill's §12 (LR-D4, the owner's supplement LR-S O1 and O2, the layout-robustness
PLAN's §5.2): every rule of the shared walk and every wording test is in exactly one of the
gate and the visual review (copy review included); a gate finding fails its test as before,
and a review finding is written to the review report with its stop, rule, words, screenshot and
the base revision's screenshot diff, never failing and never dropped (`tests.fixtures.review`).

Module: tests/unit/test_webui_review_report.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.fixtures import review
from tests.fixtures.browser import (
    LAYOUT_RULES,
    UI_RULES,
    layout_findings,
    layout_problems,
    repeat_problems,
    ui_problems,
)

ROOT = Path(__file__).resolve().parents[2]

#: The PLAN's §5.2, restated here apart from `review.RULES` so that a rule moved from one class
#: to the other is a change of both (the skill's §12 lists the same).
_GATE = {"narrow-box", "overlap", "clipped", "empty-region", "help-on-page", "pointer-words",
         "dimmed-words", "in-view", "scroll-cue", "token-break", "chain-break",
         "sideways-scroll", "tab-groups", "floor", "settle", "page-sideways", "region-nested",
         "regions-per-area", "focus-covered", "focus-cue", "text-floor", "field-border", "label-cut",
         "stage-hint", "option-unique", "verbatim-source", "literal-escape",
         # LR1c's relations (the PLAN's §7): adjacency replaces disabled-reason's verdict.
         "adjacency", "reach", "next-step", "scroll-relation",
         # LR1d's new gate rules.
         "sliver", "punct-split", "target-size", "hint-order", "unsafe-output", "toggle-keeps",
         "reflow-keeps", "focus-sticky"}
_VISUAL = {"beside", "orphan", "centred", "split-group", "edge", "wrap-end", "row-top",
           "row-control-top", "row-height", "tab-lines", "edge-heading", "notice-repeat",
           "reason-repeat", "sep-end", "fingerprint-repeat",
           # LR1c: disabled-reason's reading by place, and the page tests' pinned shapes.
           "reason-place", "shape-pin",
           # LR1d: a line led by closing punctuation (BACKLOG 99), the gate's where it misleads.
           "lead-punct",
           # LR1's pass condition: anything but a table or a picture scrolled sideways (the skill's
           # §2: forms and prose reflow instead), the part of the old sideways-scroll LR1c left out.
           "sideways-region"}
_COPY = {"type-scale", "upper-case", "label-styles", "option-separators", "help-budget", "semicolons",
         "banned-words", "lengths", "option-length",
         # LR1f: a page test's pinned separator count on a line or a cell.
         "separators"}


def test_every_walk_rule_and_wording_test_is_in_exactly_one_class():
    """Every rule the shared walk can find (`browser.LAYOUT_RULES`, `browser.UI_RULES`, the
    repeat count) and every wording test's rule is in `review.RULES` with one class, the gate's
    or visual review's (copy review included), as the PLAN's §5.2 puts it; none is in two and
    none is left out. The floor rule is the gate's in its at-floor branch alone."""
    assert set(review.RULES) == _GATE | _VISUAL | _COPY
    assert not (_GATE & _VISUAL) and not (_GATE & _COPY) and not (_VISUAL & _COPY)
    for rule, (cls, note) in review.RULES.items():
        want = review.GATE if rule in _GATE else review.VISUAL if rule in _VISUAL else review.COPY
        assert cls == want and note, (rule, cls)
    assert set(LAYOUT_RULES) | set(UI_RULES) | {"fingerprint-repeat"} <= set(review.RULES)
    assert "retired" in review.RULES["floor"][1]
    with pytest.raises(KeyError):
        review.cls("a rule nobody listed")


def _stop(tmp_path, size="1850x960", page="training", layout=None, **more):
    """A walk's stop as `walk_ui` records it: its window, page, layout findings, its screenshot
    and its walk's report."""
    shot = tmp_path / "shots" / f"{page}_{size}.png"
    return {"size": size, "page": page, "state": "first_use", "condition": "baseline",
            "shot": str(shot), "report": str(tmp_path / "walk" / "review.jsonl"),
            "check": {"layout": layout or {}}, **more}


def _png(path, colour, size=(40, 20)):
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path)


def test_a_review_finding_is_written_to_the_report_and_a_gate_finding_fails(tmp_path, monkeypatch):
    """A walk's stop with a visual-review finding (``beside``) and a gate finding (``overlap``):
    `layout_problems`, what a test asserts empty, gives the gate's line alone, so its test fails
    on it; the review finding is written to the walk's report and the run's, with the stop
    (page, state, size, condition), the rule, its words, the stop's screenshot and "no base shot"
    where no base revision's screenshot is at hand. Asked again, the walk's entries are each read
    once (`review.walk_review`)."""
    run = tmp_path / "run.jsonl"
    monkeypatch.setenv(review.REPORT_ENV, str(run))
    monkeypatch.delenv(review.BASE_ENV, raising=False)
    stop = _stop(tmp_path, layout={"beside": ['#p "Words on two lines" beside #b'],
                                   "overlap": ["#a and #b by 10 x 10 px"]})
    _png(Path(stop["shot"]), "white")
    gate = layout_problems([stop])
    assert gate == ["1850x960 training: overlap: #a and #b by 10 x 10 px"]
    with pytest.raises(AssertionError):
        assert layout_problems([stop]) == []                   # a gate finding fails its test
    beside = [e for e in review.walk_review([stop]) if e["rule"] == "beside"]
    assert len(beside) == 1, beside
    entry = beside[0]
    assert entry["class"] == review.VISUAL and entry["text"] == '#p "Words on two lines" beside #b'
    assert entry["stop"] == {"page": "training", "state": "first_use", "size": "1850x960",
                             "tag": None, "open": None, "condition": "baseline"}
    assert entry["shot"] == stop["shot"] and entry["base"] == review.NO_BASE
    assert entry["test"] and "test_a_review_finding_is_written" in entry["test"]
    assert [e["rule"] for e in review.read(run)] == ["beside"]
    assert all(e["rule"] != "overlap" for e in review.walk_review([stop]))   # never a gate's


def test_a_review_entry_carries_the_base_revisions_shot_and_its_diff(tmp_path, monkeypatch):
    """With a folder of the base revision's screenshots (`review.BASE_ENV`), an entry names the
    base's shot of its stop, the share of its pixels that differ, and a diff image beside the
    report; a stop the base has no shot of says "no base shot"."""
    base = tmp_path / "base"
    monkeypatch.setenv(review.BASE_ENV, str(base))
    monkeypatch.setenv(review.REPORT_ENV, str(tmp_path / "run.jsonl"))
    changed = _stop(tmp_path, layout={"edge": ["#x +3 px off #h"]})
    same = _stop(tmp_path, size="1280x720", layout={"orphan": ["#g: 3 + 1 options a line"]})
    new = _stop(tmp_path, size="2560x1440", layout={"centred": ["#b in #row (120 px tall)"]})
    _png(Path(changed["shot"]), "white")
    _png(base / Path(changed["shot"]).name, "black")
    _png(Path(same["shot"]), "white")
    _png(base / Path(same["shot"]).name, "white")
    _png(Path(new["shot"]), "white")
    assert layout_problems([changed, same, new]) == []
    entries = {e["rule"]: e for e in review.walk_review([changed])}
    assert entries["edge"]["base"]["changed"] == 1.0 and Path(entries["edge"]["base"]["diff"]).is_file()
    assert entries["orphan"]["base"]["changed"] == 0 and entries["orphan"]["base"]["diff"] is None
    assert entries["centred"]["base"] == review.NO_BASE


def test_the_ui_checks_and_the_repeat_count_report_their_review_findings(tmp_path, monkeypatch):
    """The shared UI check's copy review (a size outside the type scale, an option with two
    separators) is reported and its gate (text under 14 px) fails; the repeat count is visual
    review only: `repeat_problems` returns no line and reports each repeat."""
    monkeypatch.setenv(review.REPORT_ENV, str(tmp_path / "run.jsonl"))
    check = {"overX": 0, "regions": [], "type": {"small": ["13px Tiny"], "upper": [],
                                                 "pairs": {"17/400": {"n": 1, "ex": ["Odd"]}}},
             "fields": [], "labels": [], "stage": None, "choices": ["a · b · c"]}
    stop = {**_stop(tmp_path, page="settings"), "check": check, "focus": {"covered": [], "cues": []},
            "repeats": {"3f563f74bb04": 3}}
    assert ui_problems([stop]) == ["1850x960 settings: text under 14 px: 13px Tiny"]
    assert repeat_problems([stop]) == []
    rules = {e["rule"]: e["class"] for e in review.walk_review([stop])}
    assert rules == {"type-scale": review.COPY, "option-separators": review.COPY,
                     "fingerprint-repeat": review.VISUAL}, rules


def test_a_wording_tests_review_is_reported_and_a_gate_rule_is_never_only_reported(tmp_path):
    """A wording test reports what runs over a budget (`review.copy_review`, `review_options`);
    asked to report a gate rule's finding (options told apart), it refuses: a gate rule is
    asserted by its test."""
    report = tmp_path / "words.jsonl"
    review.copy_review("help-budget", "help text x", ["lead of 91 characters (at most 90)"], report)
    review.review_options("x's options", ["short", "a" * 41, "a · b · c"], 40, report)
    assert [(e["rule"], e["where"]) for e in review.read(report)] == [
        ("help-budget", "help text x"), ("option-length", "x's options"), ("option-separators", "x's options")]
    with pytest.raises(ValueError):
        review.copy_review("option-unique", "x's options", ["two the same"], report)


def test_the_tab_groups_check_splits_its_gate_from_its_shape():
    """``tab-groups`` (the gate's: order and the tablist's content) and ``tab-lines`` (visual
    review: the tabs on more than one line, a separator at a line's start) are found by the one
    check, each in its class."""
    tabs = {"lines": [["datasets", "training"], ["finetune", "test", "models"]],
            "seps": [{"tab": "finetune", "lineStart": True}], "others": ["#x div"], "focusable": []}
    found = layout_findings([{"size": "1850x960", "page": "settings", "check": {"layout": {"tabs": tabs}}}],
                            rules=("tab-groups",))
    assert sorted((f["rule"], f["class"]) for f in found) == [
        ("tab-groups", review.GATE), ("tab-lines", review.VISUAL), ("tab-lines", review.VISUAL)], found


_INNER_TEST = '''
from tests.fixtures.browser import layout_problems

def _stop(rule, what):
    return [{"size": "1850x960", "page": "training", "check": {"layout": {rule: [what]}}}]

def test_shape_only():
    assert layout_problems(_stop("beside", '#p "two lines" beside #b')) == []

def test_a_gate_finding():
    assert layout_problems(_stop("overlap", "#a and #b by 9 x 9 px")) == []
'''


def test_in_a_real_run_a_review_finding_passes_and_is_summed_up_and_a_gate_finding_fails(tmp_path):
    """End to end, in a pytest run of its own with the suite's conftest (`tests/conftest.py`):
    a test whose only finding is visual review passes, its entry is in the run's report and the
    run's summary counts it; a test with a gate finding fails."""
    inner = tmp_path / "test_inner_review.py"
    inner.write_text(_INNER_TEST, encoding="utf-8")
    report = tmp_path / "run-report.jsonl"
    env = {**os.environ, review.REPORT_ENV: str(report)}
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "tests.conftest",
                           "--rootdir", str(tmp_path), str(inner)], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=300)
    said = done.stdout + done.stderr
    assert "1 failed, 1 passed" in said, said
    assert "test_a_gate_finding" in said and "overlap: #a and #b by 9 x 9 px" in said, said
    assert "review report: 1 entries, not failing" in said and "visual-review beside: 1" in said, said
    entries = [json.loads(line) for line in report.read_text(encoding="utf-8").splitlines()]
    assert [(e["rule"], e["class"]) for e in entries] == [("beside", review.VISUAL)], entries
    assert "test_shape_only" in entries[0]["test"]
