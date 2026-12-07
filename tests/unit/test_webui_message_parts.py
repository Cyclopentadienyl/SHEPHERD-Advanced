"""
Messages in their parts, never cut by a count (LR2b, the notices part)
======================================================================
The WebUI skill's §2 (message shape) and the layout-robustness plan's LR2b: every
producer of a message returns its parts (what happened and what it means, what the
reader can do, the technical layer) and one renderer draws them
(`renderers.notice_block`); no message is cut mid-sentence by a character count; a
notice carries its live role (WCAG 4.1.3: ``status``, ``alert`` for the reader's own
act refused).

Before LR2b, D8's refusal reached Training, Fine-tune and Diagnosis as one joined
sentence (``OperatorAccess.refusal``: "Refused: … Nothing was done. Ref: …", its codes in
the line), the workspaces listing's problem reached Training's notice as a plain sentence
(`renderers.need_words`), and 15 calls of `renderers.short_reason` cut reasons at 40 to
240 characters ("…").

Module: tests/unit/test_webui_message_parts.py
"""
from __future__ import annotations

import ast
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

pytest.importorskip("gradio")

from src.utils.operator_access import REF_MARK, reason_parts  # noqa: E402
from src.webui.components import renderers as r  # noqa: E402
from tests.fixtures.operator_access import gradio_request  # noqa: E402
from tests.unit.test_operator_access import every_refusal  # noqa: E402

WEBUI = Path(__file__).resolve().parents[2] / "src" / "webui"
READ_ONLY = gradio_request()  # without mode M1, D8 refuses every request


class _Parts(HTMLParser):
    """The notice as a reader meets it: the text of its lead (``shep-st-w``), of its step
    (``shep-nb-act`` or its link), inside its "Details ›" and anywhere else; its roles."""

    def __init__(self) -> None:
        super().__init__()
        self.stack: list = []
        self.text = {"lead": "", "step": "", "details": "", "other": ""}
        self.roles: list = []
        self.notices: list = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = (attrs.get("class") or "").split()
        if "role" in attrs:
            self.roles.append(attrs["role"])
        if "data-notice" in attrs:
            self.notices.append(attrs["data-notice"])
        where = ("details" if tag == "details" else "lead" if "shep-st-w" in classes
                 else "step" if {"shep-nb-act", "shep-nb-go"} & set(classes) else None)
        self.stack.append((tag, where))

    def handle_endtag(self, tag):
        while self.stack:
            if self.stack.pop()[0] == tag:
                break

    def handle_data(self, data):
        where = next((w for _t, w in reversed(self.stack) if w), "other")
        self.text[where] += data


def _parts(html: str) -> _Parts:
    parser = _Parts()
    parser.feed(html)
    return parser


# ---------------------------------------------------------------------------
# No character cut
# ---------------------------------------------------------------------------
#: **The short forms LR-D1 keeps** (the skill's §2 text roles: a short name or fingerprint
#: in a list, an option or a chip, its whole value one activation away), and texts that are
#: no message: by file, the functions where a slice meets an ellipsis.
_KEPT_SHORT_FORMS = {
    ("renderers.py", "cut_at"),                # an option's middle cut (`fit_option`)
    ("diagnosis_panel.py", "_led_by_difference"),  # a cohort option led by its difference
    ("sources_view.py", "_shortened"),         # a fallback address after the first, whole
    ("test_page.py", "name"),                  # a run's distinguishing tail, its id the key
    ("test_page.py", "beside"),                # a 12-hex fingerprint's short form
    ("evaluation_import.py", "import_refusal"),  # a list's first few, then "… N more"
    ("help.py", "budget_problems"),            # the copy review's report, never drawn
}


def _cuts():
    """Each (file, function, line) of src/webui where a slice and an ellipsis meet."""
    found = []
    for path in sorted(WEBUI.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        owners = {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for line in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                    owners.setdefault(line, []).append(node.name)
        for number, line in enumerate(source.splitlines(), 1):
            code = line.split("#", 1)[0]
            if re.search(r"\[[^\[\]]*:[^\[\]]*\]", code) and ("…" in code or "\\u2026" in code):
                names = owners.get(number) or ["<module>"]
                found.append((path.name, min(names, key=len) if len(names) == 1 else names[-1],
                              number))
    return found


def test_no_message_in_the_webui_is_cut_by_a_character_count():
    """LR2b: the 15 per-call cuts (`renderers.short_reason` at 40 to 240 characters, the
    package and build leads' "first sentence cut at 100") are gone; a reason leads with its
    first sentence whole (`renderers.first_sentence`) and keeps the rest under its
    "Details ›", or reads whole and wraps. What remains of a slice beside an ellipsis is
    only a short form LR-D1 keeps, its whole value one activation away."""
    assert not hasattr(r, "short_reason") and "short_reason" not in r.__all__
    callers = [f"{p.name}:{n}" for p in sorted(WEBUI.rglob("*.py"))
               for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
               if re.search(r"\bshort_reason\(|_first_sentence\(|PARENT_REASON_CHARS"
                            r"|_COMMAND_LIMIT", line)]
    assert callers == [], callers
    left = {(name, owner) for name, owner, _n in _cuts()}
    assert left <= _KEPT_SHORT_FORMS, sorted(left - _KEPT_SHORT_FORMS)


def test_a_reason_leads_with_its_first_sentence_whole_and_keeps_the_rest():
    long_reason = ("The file split_manifest.json binds 0.5 MB more than the workspace holds, "
                   + "and " * 60 + "so it is refused. Its graph was built by another release.")
    lead, rest = r.first_sentence(long_reason)
    assert lead.endswith("so it is refused.") and "split_manifest.json" in lead and "…" not in lead
    assert rest == "Its graph was built by another release."
    assert r.first_sentence("one sentence only") == ("one sentence only", "")
    # A tag's reason is said whole beside the tag, never cut in it (Training's run bar,
    # Datasets' In use column).
    row = {"dataset_fingerprint": "a" * 64, "not_trainable": long_reason}
    chip = r.not_trainable_chip(row)
    assert r.e(" ".join(long_reason.split())) in chip and "…" not in chip
    assert '<span class="shep-tag shep-tag-grey">not trainable</span>' in chip


# ---------------------------------------------------------------------------
# D8's refusal in its parts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name, decision", every_refusal().items(), ids=list(every_refusal()))
def test_a_refusal_is_drawn_in_its_parts(name, decision):
    """The refusal's parts (`OperatorAccess.refusal_parts`), drawn by the shared notice:
    what happened and what it means first ("Refused: <state> Nothing was done."), the step
    after it, its codes only under "Details ›", one ✕, and the live role of an act refused
    (``alert``). The whole sentence the API and the chip keep (`reason`, `refusal`) is
    unchanged and built from the same parts."""
    from src.webui.operator_access import refusal_html, refusal_notice

    text, ref = reason_parts(decision.reason)
    parts = decision.refusal_parts
    assert decision.refusal == f"Refused: {text} Nothing was done.{REF_MARK}{ref}"
    assert parts.summary.startswith("Refused: ") and parts.summary.endswith("Nothing was done.")
    assert parts.ref == (ref,) and REF_MARK.strip() not in parts.summary + parts.action
    notice = refusal_notice(decision)
    assert notice["kind"] == "error" and notice["live"] == "alert"
    drawn = _parts(refusal_html(decision))
    assert drawn.roles == ["alert"] and drawn.notices == ["operator_access"]
    assert " ".join(drawn.text["lead"].split()) == parts.summary
    assert " ".join(drawn.text["step"].split()) == (f"{parts.action}." if parts.action else "")
    assert " ".join(drawn.text["details"].split()) == f"{r.DETAILS_WORD}Ref: {ref}"
    assert ref not in " ".join((drawn.text["lead"] + drawn.text["step"] + drawn.text["other"]).split())
    assert refusal_html(decision._replace(allowed=True)) == ""


def test_training_fine_tune_and_diagnosis_draw_the_refusal_in_its_parts():
    """The three pages the plan names draw D8's refusal through the one form
    (`operator_access.refusal_html`), never the joined sentence of their own."""
    from src.webui.components import diagnosis_panel as dp
    from src.webui.components import finetune_page as ft
    from src.webui.components import training_console as tc
    from src.webui.operator_access import operator_access, refusal_html

    said = refusal_html(operator_access(READ_ONLY))
    assert said and 'role="alert"' in said
    notice, *_rest = tc._on_resume(READ_ONLY, None, None, tc.BRANCH, {}, "", "cpu",
                                   tc.CONTINUE_FROM_LIST, None, "", None, None, {}, {}, [],
                                   *(None,) * len(tc.BRANCH_FIELDS))
    assert notice == said
    assert dp.open_change(READ_ONLY)["change_reason"] == said
    for module in (tc, ft, dp):
        source = Path(module.__file__).read_text(encoding="utf-8")
        drawn = re.findall(r"(?:notice_html|_e|r\.e)\(access\.refusal", source)
        assert drawn == [], (module.__name__, drawn)


# ---------------------------------------------------------------------------
# The workspaces listing's problem in its parts
# ---------------------------------------------------------------------------
def test_the_listing_problem_reaches_training_in_its_parts():
    """Training's run bar said the listing's problem as one plain sentence
    (`need_words(problem)`: "The workspaces root <workspaces folder> cannot be listed
    (PermissionError: …).", no Details, no step); it is the listing's notice now
    (`workspaces.listing_notice`): what is so, where to check, the listing's own words
    under "Details ›"."""
    from src.webui.components import training_console as tc
    from src.webui.components import workspaces as w

    problem = ("the workspaces root <workspaces folder> cannot be listed "
               "(PermissionError: [Errno 13] Permission denied)")
    cause = tc.dataset_cause({"problem": problem})
    assert cause == w.listing_notice(problem) and cause["details"] == (f"Why: {problem}",)
    drawn = _parts(tc.chip_html({"problem": problem}))
    assert drawn.notices == [w.LISTING_KEY] and drawn.roles == ["status"]
    assert " ".join(drawn.text["lead"].split()) == w.LISTING_FAILED
    assert "PermissionError" in drawn.text["details"]
    assert "PermissionError" not in drawn.text["lead"] + drawn.text["step"]


def test_the_registry_listing_problem_reaches_each_page_in_its_parts(monkeypatch):
    """**The regression** (the review of LR2b, R2-TR-5; fails on eff7330): with the results
    registry set and usable and its listing failed, Datasets said "No registry is listed:
    <its words>", Evaluation data import "✕ No version is listed: <its words>" and Test the
    words as a reason line, each a plain sentence. Each draws the registry listing's notice
    now (`workspaces.registry_listing_notice`, the one `listing_notice` shape): what is so,
    where to check, the listing's own words under "Details ›", none of them in the lead."""
    from types import SimpleNamespace

    from src.api.services import server_lists
    from src.config import server_settings
    from src.webui.components import datasets_page as dsp
    from src.webui.components import evaluation_import as ev
    from src.webui.components import test_page as tp
    from src.webui.components import workspaces as w

    problem = "the registry <registry> cannot be listed (PermissionError: denied)"
    monkeypatch.setattr(server_lists, "list_cohort_versions",
                        lambda *a, **k: SimpleNamespace(items=[], problem=problem))
    monkeypatch.setattr(server_settings, "cohort_registry",
                        lambda: SimpleNamespace(available=True, unset=False, missing=False,
                                                variable="SHEPHERD_REGISTRY"))
    versions, said, notice = dsp._read_versions(None)
    assert versions == [] and said == problem and notice == w.registry_listing_notice(problem)
    data = {"registry_problem": said, "registry_notice": notice, "versions": [], "rows": [],
            "notice": None}
    drawn = {"datasets": dsp.versions_html(data, {"versions": {}}),
             "import": ev.workspace_line_html(data, None),
             "test": tp.version_html({"versions": [], "versions_problem": problem, "roots": []},
                                     None, None)}
    for page, html in drawn.items():
        parts = _parts(html)
        assert parts.notices == [w.REGISTRY_LISTING_KEY], (page, html)
        assert " ".join(parts.text["lead"].split()) == w.REGISTRY_LISTING_FAILED, page
        assert "PermissionError" in parts.text["details"], page
        assert "PermissionError" not in parts.text["lead"] + parts.text["step"], page
        assert "No registry is listed" not in html and "No version is listed" not in html


# ---------------------------------------------------------------------------
# Live roles
# ---------------------------------------------------------------------------
def test_every_notice_carries_its_live_role():
    """WCAG 4.1.3: a notice is a status message (``role="status"``, polite, focus never
    moved), a setting refused included; only a notice its producer marks as the reader's
    own act refused is an ``alert``. ``notices_block`` takes the alert of any of its
    notices."""
    from src.config.server_settings import REGISTRY_NOTICE, WORKSPACES_ROOT_NOTICE
    from src.webui.components.workspaces import notice_view
    from src.webui.operator_access import refusal_notice

    setting = r.notice_block(notice_view(WORKSPACES_ROOT_NOTICE))
    refused = r.notice_block(notice_view(REGISTRY_NOTICE, "error"))
    plain = r.notice_block("Choose a dataset to start.")
    for html in (setting, refused, plain):
        assert _parts(html).roles == ["status"], html
    block = r.notices_block([notice_view(REGISTRY_NOTICE), notice_view(WORKSPACES_ROOT_NOTICE)])
    assert _parts(block).roles == ["status"]
    alert = refusal_notice(every_refusal()["not_loopback"])
    assert _parts(r.notices_block([notice_view(REGISTRY_NOTICE), alert])).roles == ["alert"]


def test_a_handlers_own_notice_carries_the_same_live_role(monkeypatch):
    """**The regression** (the review of LR2b, R2-TR-4; fails on eff7330): in the slot where
    D8's refusal is an ``alert``, the handler's own outcome (`training_console.notice_html`:
    Training's Start and Stop, the drawer's Start, Fine-tune's Start) had no role at all, so a
    refusal was announced for one cause and silent for another. A refusal or failure of the
    reader's act is an ``alert``, a plain state a ``status``."""
    from src.webui.components import training_console as tc

    class Allowed:
        allowed, condition, refusal = True, None, None

    def role(html):
        return re.findall(r'role="(\w+)"', html)

    # Start refused before anything runs, as `_on_start` draws it (and Fine-tune's Start).
    assert role(tc.notice_html(tc._start({}, "", "cpu", [], []), mark="error")) == ["alert"]
    monkeypatch.setattr(tc.training_manager, "get_status",
                        lambda: {"status": "running", "job_id": "j1"})
    monkeypatch.setattr(tc.training_manager, "stop_training",
                        lambda job_id=None: {"success": True, "outcome": None})
    stopped, _mode = tc.confirm_stop(Allowed(), {"confirm": "j1"})
    assert role(stopped) == ["status"] and "Stopped." in stopped
    monkeypatch.setattr(tc.training_manager, "stop_training",
                        lambda job_id=None: {"success": False, "error": "busy"})
    failed, _mode = tc.confirm_stop(Allowed(), {"confirm": "j1"})
    assert role(failed) == ["alert"]
    wrong, _mode = tc.confirm_stop(Allowed(), {"confirm": "another"})
    assert role(wrong) == ["alert"]
    assert role(tc.notice_html("Nothing to stop: no training job is running.", mark=None)) \
        == ["status"]
