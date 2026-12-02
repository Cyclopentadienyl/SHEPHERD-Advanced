"""
Datasets › Evaluation data: the registry's versions of a workspace, and the one import flow (T05).
==================================================================================================
The Datasets round's shared evaluation import flow (`docs/working/datasets-pipeline/
INTERFACE_SPEC.md` §2.9, §2.10). A non-page module (G6): the Datasets page builds it as its
Evaluation data view (`create_evaluation_view`), and the Test page imports its `case_free`
for its job card. It retires Test's import drawer (N01): the drawer's form, preview and
commit live here, for all three kinds, through the registry's one entry
(`cohort_registry.prepare_version`, then `commit_import`).

**The view** (the CP0 mockups E1-E8), a list and its details, as every Datasets view:

- **Data versions (N)**, "in the results registry": the **Workspace** select, which is the
  Datasets selection (the three views share it), its dataset fingerprint under it, and the
  registry's versions mapped against that workspace's graph (the one comparison Test uses,
  `workspaces.binding_state`, read once per refresh by `datasets_page.read_datasets`), a row
  each: version, kind, role, size and import date. Its footer holds **Import version…**
  (gated, D8; dimmed with its cause's phrase while the registry or the workspaces folder
  is missing, R-WHY).
- **Selected version**: its kind, role, counts in their own units, version fingerprint
  with Copy, the graph it is mapped against by its relation ("the selected workspace's"),
  when it was imported and the measurements its data admits
  (`renderers.measurements_html`). Its footer's primary is **Open in Test ›** (the
  workspace and the version handed to Test, `ctx.test_model`), or **Back to Test ›** after
  Test's "Import a version…" opened this view (`ctx.datasets_view`'s ``return_to``, for
  that visit while Test's workspace stays chosen): the version only, so Test keeps the
  checkpoint it had. The footer stands while the list holds a version to choose, and the
  Workspace select while no setting empties the list (`view_controls`, E1).

**The form** takes the details' place (no drawer over the list): **Kind** (the three
kinds by the one wording of a kind, `renderers.kind_label`), the case file (a supplied
cohort): **Case file from** the server's import folder (its listing,
`server_lists.list_intake_files(kind="cases")`) or **This computer** (sent to the one
receiver by the shared control, `file_intake`, before Preview: the limit said before a
file is chosen, the file staged under an upload id, `uploads`), the checkpoint as the
shared Run → Checkpoint pair
(a KG edge set; operator only, listing opens every checkpoint; dimmed with its need line
when the workspace has none, Preview dimmed with it, never blocking the other kinds; the
form's choices follow the workspace chosen while it is open, `_on_form_workspace`), the
role (a supplied cohort's purpose, typed or chosen; a KG edge set's part; a generated
split's split, from `cohort_registry.generated_roles`, so ``test`` is never offered as
generated),
**Lost terms** (a supplied cohort's partial policy) and the **Version label**; then
**Preview**, then **Import**.

**A preview is bound to its inputs** (A16, G2, G3): `form_binding` names the kind, the
results registry as it resolves now, the workspace and its dataset fingerprint, the
source (the import folder's file name, or the upload id of a file sent from this
computer, which the receiver binds to its name and to the registry it was sent into:
`uploads.resolve_upload`), the checkpoint's listing key, the role, the policy and the
label. The registry is in it (G2: a registry changed between Preview and
Import would otherwise receive the version). Import binds again from fresh reads and
refuses, writing nothing, when any of them differs; then prepares again and commits
under the preview id shown (`commit_import` recomputes it, so changed content is
refused too). **A sent case file lives as long as its use**: removed by the receiver
after its Import (the registry keeps its own copy), when another file is sent in its
place, when the form opens again or closes, else after a day (`uploads.sweep_uploads`).
Preview and Import run in one server-wide group of one
(`IMPORT_CONCURRENCY`); the read after an Import runs in the Datasets selection group.
A form changed after its preview says so above the preview (▲) and dims Import with
"Preview again first." (E5), a field edited while Preview ran included (the preview is
compared with the form once it is drawn). No case id reaches the browser (D7): the preview keeps
aggregates only, and a refused source is listed by case index (`import_refusal`).

**D8.** Every handler that acts or opens checkpoints (`_on_import_open`, `_on_kind`,
`_on_form_workspace`, `_on_run`, `_on_sent`, `_on_preview`, `_on_import`, `_on_close`) asks
D8 on its own request first
(`operator_access`); the form opens only for an operator. A read-only viewer sees the
versions and their details, never a checkpoint list.

Module: src/webui/components/evaluation_import.py
"""
from __future__ import annotations

import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import gradio as gr

from src.api.services.server_lists import CASES
from src.webui.components import file_intake
from src.webui.components import model_list as ml
from src.webui.components import renderers as r
from src.webui.components.chips import gated
from src.webui.components.help import help_button
from src.webui.components.workspaces import path_roots, redact_server, setting_notice
from src.webui.operator_access import operator_access
from src.webui.shell import page_elem_id, picked, plain_html, progress_on

e = r.e

#: The one server-wide group of one that every Preview and Import runs in (renamed from
#: the Test drawer's ``shep-test-import``, G15): two sessions' imports wait for each other.
IMPORT_CONCURRENCY = "shep-eval-import"
#: The view's value in the Datasets page's switch (`datasets_page.VIEWS`).
VIEW = "evaluation"

#: The kinds the form offers, in the spec's order, each by the one wording of a data kind
#: (`renderers.kind_label`, `caveats.DATA_KIND_WORDS`), its value the registry's kind.
SUPPLIED, GENERATED, KG_EDGES = "supplied", "generated", "kg_edges"
KIND_ORDER = (SUPPLIED, GENERATED, KG_EDGES)

#: Unmappable terms the preview lists by name (the CLI preview's ten).
TERMS_SHOWN = 10
#: Problems of a refused source the page lists (the CLI preview lists all).
PROBLEMS_SHOWN = 10

#: The lost-terms policy, as the select names it.
POLICY_CHOICES = [("keep case", "keep"), ("exclude case", "exclude")]
#: A KG edge set's role: the part of the split it takes.
KG_EDGES_ROLES = ("train", "val", "test")
#: Where a supplied cohort's case file comes from: the server's import folder, or this
#: computer (sent to the receiver, `uploads`, as the kind ``cases``).
INTAKE, UPLOAD = "intake", "upload"
ORIGIN_CHOICES = [("Import folder", INTAKE), ("This computer", UPLOAD)]


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------
LIST_TITLE = "Data versions"
LIST_SIDE = "in the results registry"
#: Under the Workspace select, after its fingerprint: what the list is.
LIST_INTRO = "The versions mapped against its graph: Test measures a model on one of them."
#: The list with no version mapped against the chosen workspace's graph.
NO_VERSION_YET = ("No version is mapped against this workspace’s graph yet. Import one with "
                  "Import version…")
DETAILS_TITLE = "Selected version"
DETAILS_NONE = "A version’s details show here once the list holds one."
DETAILS_CHOOSE = "Choose a version in the list to see its details."
FORM_TITLE = "Import a version"
FORM_SIDE = "into the results registry"
#: The labels of the view's buttons.
IMPORT_OPEN = "Import version…"
OPEN_IN_TEST = "Open in Test ›"
BACK_TO_TEST = "Back to Test ›"
OPEN_IN_TEST_NOTE = "Opens Test with this workspace and version chosen."
BACK_TO_TEST_NOTE = "Returns to Test with this version chosen."
#: Field labels and the notes under them.
CASE_FILE_LABEL = "Case file"
CASE_FILE_INFO = "The import folder is on the server, set in Settings › Data locations."
LABEL_INFO = "A new label. The registry never replaces one."
SUPPLIED_ROLE_INFO = "Its declared purpose, for example mygene2 or research_selection."
KG_ROLE_INFO = "The part of the checkpoint’s edge split the set takes."
GENERATED_ROLE_INFO = ("The workspace’s own samples. A test split is not generated: supply "
                       "one, or take a KG edge set.")
#: The notes that stay visible under the form's fields as it is built (``info=``, the WebUI
#: skill's §7: where the list comes from, what to type, the label's one rule), by elem_id; a
#: role's note follows the kind (`_on_kind`).
FIELD_INFO = {"shep-ds-ev-source": CASE_FILE_INFO, "shep-ds-ev-role": SUPPLIED_ROLE_INFO,
              "shep-ds-ev-label": LABEL_INFO}
#: Why Import is dimmed, beside it (R-WHY: the page's own words led by the need).
PREVIEW_FIRST = r.need_words("preview first")
PREVIEW_AGAIN = r.need_words("preview again first")
CHOOSE_A_VERSION = r.need_words("choose a version in the list first")
#: A KG edge set's checkpoint field, dimmed with no checkpoint in the workspace.
NO_CHECKPOINT = r.need_words("train a base on Research › Training first")
#: Preview, dimmed with it (E6: only the Checkpoint field and Preview are dimmed), its need
#: beside it (R-WHY).
NO_CHECKPOINT_TO_PREVIEW = r.need_words("no checkpoint to take the edges from")
CHOOSE_A_WORKSPACE = r.need_words("choose a workspace first")
NO_WORKSPACE = r.need_words("no workspace is listed yet")
#: The field names a changed binding is said by (`binding_changes`).
BINDING_WORDS = {"kind": "kind", "registry": "results registry", "workspace": "workspace",
                 "fingerprint": "workspace’s dataset", "source": "case file",
                 "checkpoint": "checkpoint", "role": "role", "policy": "lost-terms policy",
                 "label": "version label"}
BINDING_FIELDS = tuple(BINDING_WORDS)
#: The fields a reader changes in the form, of `BINDING_FIELDS`: the registry and the
#: dataset fingerprint are the server's, checked again only by Import.
FORM_FIELDS = ("kind", "workspace", "source", "checkpoint", "role", "policy", "label")
#: **Import refused because settings were applied while it was bound**, every reading
#: it was bound from replaced by an Apply before it could hold the registry's Apply off
#: (`import_version`; the review of `88bbccd`, JS-1, 2026-12-01). A changed registry is
#: refused as a changed preview is, by the binding, on the next reading.
IMPORT_APPLIED_MEANWHILE = ("Refused: settings were applied while this import was being "
                            "prepared. Import again. Nothing was written.")

#: Help a rendered ⓘ names.
TOPIC_HELP = {
    "eval-preview-id": (
        "Preview id",
        "The first 16 hex digits of the SHA-256 of the would-be version manifest.\n\n"
        "- Covers: what the version holds and binds, its label and role\n"
        "- Supplied: the source's bytes and file name, the policy and every count\n"
        "- Import: prepares again from fresh reads, refused unless the id matches\n"
        "- So: what is imported is what was previewed",
    ),
}
#: Field help (each title is its component's label).
FIELD_HELP = {
    "shep-ds-ev-label": (
        "Version label",
        "The version's name in the registry: lowercase letters, digits, '-' and '_'.",
    ),
    "shep-ds-ev-policy": (
        "Lost terms",
        "What a case becomes when some, not all, of its terms fail to map.\n\n"
        "- Ranked on the terms that map, or excluded.\n"
        "- Recorded in the version.",
    ),
}

# ---------------------------------------------------------------------------
# Refusals without a case id (D7)
# ---------------------------------------------------------------------------
#: A string literal as Python's ``repr``/``ascii`` writes one: quoted, its escapes kept,
#: never a raw newline.
_PY_STR = r"""(?:'(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*")"""
#: Where the importer's refusals name a case: ``cases[3] (case_id 'x'): …`` and
#: ``case_id 'x' is not printable`` (`cohort_registry.parse_source`).
_CASE_IDS = (
    (re.compile(r" \(case_id " + _PY_STR + r"\)"), ""),
    (re.compile(r"\bcase_id " + _PY_STR + r"(?= is not printable)"), "case_id"),
)


def case_free(text: Any) -> str:
    """`text` with the case ids the importer's refusals name taken out (D7: the per-case
    detail stays on the machine): ``cases[3] (case_id 'x'): missing …`` reads ``cases[3]:
    missing …``. Nothing else of an importer refusal names a case: it describes a term or a
    disease by its type, never its value. The Test page's job card takes it too (G13)."""
    flat = str(text if text is not None else "")
    for pattern, replacement in _CASE_IDS:
        flat = pattern.sub(replacement, flat)
    return flat


def said(text: Any, tail: str) -> str:
    """`text` as a sentence, then `tail` ("Nothing was written.")."""
    body = " ".join(str(text or "").split()).rstrip()
    if body and not body.endswith((".", "!", "?")):
        body += "."
    return f"{body} {tail}".strip()


def import_refusal(exc: BaseException) -> str:
    """What the view says of a refused preview or import, with no case id: a source that
    does not fit the format lists its problems by case index only (at most
    `PROBLEMS_SHOWN`), and says where the case ids are listed."""
    from src.evaluation.cohort_registry import SOURCE_FORMAT, MalformedSource

    if not isinstance(exc, MalformedSource):
        return "Refused: " + said(case_free(exc), "Nothing was written.")
    problems = []
    for problem in exc.problems:
        text = case_free(problem)
        if re.search(r"\bcase_id ['\"]", text):  # a wording this filter does not know
            where = re.match(r"cases\[\d+\]", text)
            text = f"{where.group(0) if where else 'a case'}: a problem that names its case id"
        problems.append(text)
    count = len(problems)
    more = count - PROBLEMS_SHOWN
    listed = r.sentences([*problems[:PROBLEMS_SHOWN], *([f"… {more} more"] if more > 0 else [])])
    return "Refused: " + said(
        f"The file is not a {SOURCE_FORMAT} source ({count} problem{'s' if count != 1 else ''}). "
        f"The import is refused as a whole: {listed} The problems are listed by case index: "
        "case ids are not sent to the browser, and the command-line preview on the machine "
        "(scripts/import_cohort.py) lists each one with its case id",
        "Nothing was written.")


# ---------------------------------------------------------------------------
# The list and its details (drawn from `datasets_page.read_datasets`' data)
# ---------------------------------------------------------------------------
def _row(data: Mapping[str, Any], name: Any) -> Optional[Mapping[str, Any]]:
    return next((x for x in data.get("rows") or [] if x.get("name") == name), None)


def bound_versions(data: Mapping[str, Any], name: Any) -> List[Mapping[str, Any]]:
    """The registry's versions mapped against `name`'s graph, as the Datasets read found
    them (its row's ``versions``), in the order a version list shows the kinds
    (`renderers.versions_by_kind`)."""
    row = _row(data, name)
    labels = set(((row or {}).get("versions") or {}).get("bound") or [])
    return r.versions_by_kind([v for v in data.get("versions") or []
                               if str(v.get("label")) in labels])


def default_version(data: Mapping[str, Any], name: Any, current: Any) -> Optional[str]:
    """The version chosen: `current` while the workspace's list holds it, else none (the
    reader chooses; a version is never chosen for them)."""
    labels = [str(v.get("label")) for v in bound_versions(data, name)]
    return current if current in labels else None


def setting_cause(data: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """**The setting this view waits for**, as its notice: the results registry first (a
    version is listed from it and written into it), then the workspaces folder (a version
    is mapped against one of its workspaces); None while both can be used."""
    return data.get("registry_notice") or data.get("notice") or None


def list_header_html(data: Mapping[str, Any], name: Any) -> str:
    """The list's title by its content and count, and where the versions are."""
    count = len(bound_versions(data, name))
    return (f'<div class="shep-panel-hd"><h2>{LIST_TITLE} <span class="shep-muted">({count})'
            f'</span></h2><span class="shep-panel-right">{LIST_SIDE}</span></div>')


def workspace_line_html(data: Mapping[str, Any], name: Any) -> str:
    """Under the Workspace select: its dataset fingerprint and what the list is; or why no
    version can be listed (the setting's notice, said once on the screen, here; a
    registry that could not be listed; the workspace's own reason)."""
    cause = setting_cause(data)
    if cause:
        return r.notice_block(cause)
    if data.get("registry_problem"):
        return r.marked_line("error", f"No version is listed: {data['registry_problem']}")
    row = _row(data, name)
    if row is None:
        return (f'<p class="shep-ds-what">{e(NO_WORKSPACE if not data.get("rows") else CHOOSE_A_WORKSPACE)}'
                "</p>")
    fingerprint = row.get("dataset_fingerprint")
    ident = ("dataset fingerprint " + r.fingerprint_value(fingerprint, what="dataset fingerprint",
                                                          copy=False) + ". "
             if r.is_digest(fingerprint) else "")
    return f'<p class="shep-ds-what shep-ds-evintro">{ident}{e(LIST_INTRO)}</p>'


def _imported(version: Mapping[str, Any]) -> str:
    stamp = str(version.get("imported_at") or "")
    return stamp[:10] if len(stamp) >= 10 else r.NOT_RECORDED.lower()


def versions_table_html(data: Mapping[str, Any], name: Any, label: Any) -> str:
    """The versions mapped against `name`'s graph, a row each (version, kind, role, size,
    import date), the chosen one marked (`aria-current`, the skill's §8); each row selects
    its details. With none, its own words, then the versions mapped against another
    graph or not checked, by count."""
    if setting_cause(data) or data.get("registry_problem") or _row(data, name) is None:
        return ""
    versions = bound_versions(data, name)
    mine = (_row(data, name) or {}).get("versions") or {}
    others = []
    for key, words in (("another", "mapped against another graph"),
                       ("changed", "whose files changed after the import"),
                       ("unknown", "that cannot be read or checked now")):
        n = mine.get(key) or 0
        if n:
            others.append(f"{n} {words}")
    tail = (f'<p class="shep-sub">Not listed here: {e(", ".join(others))}.</p>' if others else "")
    if mine.get("problem"):
        return (r.marked_line("neutral", f"Not checked against the registry: {mine['problem']}.")
                + tail)
    if not versions:
        return f'<div class="shep-empty"><p>{e(NO_VERSION_YET)}</p></div>{tail}'
    body = []
    for version in versions:
        key = str(version.get("label"))
        on = key == label
        body.append(
            f'<tr class="{"shep-on" if on else ""}" data-key="{e(key)}" tabindex="0"'
            f'{" aria-current=\"true\"" if on else ""}>'
            f'<td class="shep-w600">{r.whole_words(key)}</td>'
            f"<td>{r.kind_label(version.get('kind'))}</td>"
            f"<td>{r.ident_html(version.get('role'))}</td>"
            f'<td class="shep-num shep-nowrap">{e(r.version_size_text(version))}</td>'
            f'<td class="shep-nowrap">{e(_imported(version))}</td></tr>')
    return ('<div class="shep-tbl-wrap"><table class="shep-tbl shep-ds-evtbl" '
            'aria-label="Data versions"><thead><tr><th scope="col">Version</th>'
            '<th scope="col">Kind</th><th scope="col">Role</th>'
            '<th scope="col" class="shep-num">Size</th><th scope="col">Imported (UTC)</th>'
            f'</tr></thead><tbody>{"".join(body)}</tbody></table></div>{tail}')


def _cases_text(counts: Mapping[str, Any]) -> str:
    return (f"{r.count_text(counts.get('ranked_eligible'))} kept of "
            f"{r.count_text(counts.get('source_cases'))} read")


def _excluded_text(counts: Mapping[str, Any]) -> Optional[str]:
    excluded = counts.get("excluded") if isinstance(counts.get("excluded"), Mapping) else {}
    if not counts.get("n_excluded"):
        return None
    reasons = ", ".join(f"{str(k).replace('_', ' ')} {r.count_text(v)}"
                        for k, v in excluded.items() if v)
    return f"{r.count_text(counts.get('n_excluded'))}" + (f": {reasons}" if reasons else "")


def details_html(data: Mapping[str, Any], name: Any, label: Any, *,
                 done: Optional[str] = None) -> str:
    """The chosen version's details, titled by their relation ("Selected version"): its
    kind, role, what it holds in its own units, its fingerprint with Copy, the graph it is
    mapped against by its relation, when it was imported, its source's format and the
    measurements its data admits. `done`: the time this session imported it, said first
    ("● Imported at 08:03 UTC.")."""
    head = f'<div class="shep-panel-hd"><h2>{DETAILS_TITLE}</h2></div>'
    version = next((v for v in bound_versions(data, name) if str(v.get("label")) == label),
                   None)
    if version is None:
        said_ = DETAILS_CHOOSE if bound_versions(data, name) else DETAILS_NONE
        return f'{head}<div class="shep-panel-bd shep-ds-bd"><p class="shep-empty">{said_}</p></div>'
    counts = version.get("counts") if isinstance(version.get("counts"), Mapping) else {}
    rows: List[Tuple[str, str]] = [("Kind", r.kind_label(version.get("kind"))),
                                   ("Role", r.ident_html(version.get("role")))]
    if r.version_kind_words(version):
        rows.append(("Holds", r.version_counts_html(version)))
    else:
        rows.append(("Cases", e(_cases_text(counts))))
        excluded = _excluded_text(counts)
        if excluded:
            rows.append(("Excluded", e(excluded)))
    rows.append(("Version fingerprint", r.fingerprint_value(version.get("manifest_sha256"),
                                                            what="version fingerprint")))
    # Listed here only when mapped against the chosen workspace's graph, its files checked
    # (`workspaces.binding_state`'s "bound", the Datasets read).
    checked = (version.get("contents") or {}).get("checked_at")
    graph = r.status_mark("ok", "The selected workspace’s")
    if isinstance(checked, str) and checked:
        graph += (' <span class="shep-sub">' + r.word_groups(
            "files checked", checked.replace("T", " ").replace("Z", " UTC")) + "</span>")
    rows.append(("Graph", graph))
    stamp = str(version.get("imported_at") or "").replace("T", " ").replace("Z", " UTC")
    rows.append(("Imported", e(stamp) if stamp else
                 f'<span class="shep-muted">{e(r.NOT_RECORDED.lower())}</span>'))
    if version.get("source_format"):
        rows.append(("Format", e(version["source_format"])))
    rows.append(("Measures", r.measurements_html(version)))
    lead = (f'<p class="shep-ds-done">{r.status_mark("ok", f"Imported at {done}.")}</p>'
            if done else "")
    return (f'{head}<div class="shep-panel-bd shep-ds-bd"{r.keep_as(label)}>{lead}'
            f"{r.summary_list(rows)}</div>")


#: The id of the view's gated button and of its Test button (R-WHY's ``data-for``).
OPEN_ID = "shep-ds-ev-open"
TEST_ID = "shep-ds-ev-test"
IMPORT_ID = "shep-ds-ev-import"
CHECKPOINT_ID = "shep-ds-ev-checkpoint"
#: The case file's "This computer" control (`file_intake`): its view, and its button.
SEND_ID = "shep-ds-ev-send"
SEND_CHOOSE_ID = f"{SEND_ID}-choose"


def open_state(data: Mapping[str, Any], name: Any, access: Mapping[str, Any]
               ) -> Tuple[Dict[str, Any], str]:
    """**Import version…**: the one gated-button rule (`chips.gated`, its lock and D8's
    phrase for a read-only request), usable while the registry and a workspace are; beside
    it, dimmed, its cause's phrase (a setting, R-WHY) or the need in the page's words."""
    allowed = bool(access.get("allowed"))
    cause = setting_cause(data)
    can = allowed and not cause and not data.get("registry_problem") and _row(data, name) is not None
    update = gated(IMPORT_OPEN, allowed, interactive=can)
    if not allowed:
        return update, r.phrase_line("d8", control=OPEN_ID, lock=True)
    if cause:
        return update, r.phrase_line(cause, control=OPEN_ID)
    if data.get("registry_problem"):
        return update, r.marked_line("neutral", r.need_words("a usable results registry"))
    if _row(data, name) is None:
        return update, r.marked_line("neutral", NO_WORKSPACE if not data.get("rows")
                                     else CHOOSE_A_WORKSPACE)
    return update, ""


def test_state(data: Mapping[str, Any], name: Any, label: Any, return_to: Any
               ) -> Tuple[Dict[str, Any], str]:
    """**Open in Test ›** or, after Test's "Import a version…" opened this view, **Back
    to Test ›**: usable with a version chosen; beside it what it does, or the need."""
    back = return_to == "test"
    words = BACK_TO_TEST if back else OPEN_IN_TEST
    chosen = any(str(v.get("label")) == label for v in bound_versions(data, name))
    if not chosen:
        return ({"value": words, "interactive": False},
                r.marked_line("neutral", CHOOSE_A_VERSION))
    note = BACK_TO_TEST_NOTE if back else OPEN_IN_TEST_NOTE
    return {"value": words, "interactive": True}, f'<span class="shep-note">{e(note)}</span>'


def view_controls(data: Mapping[str, Any], name: Any) -> Dict[str, bool]:
    """**Which of the view's controls are drawn** (`draw`): the Workspace select while no
    setting empties the list (the setting's notice then stands alone, as the CP0 mockup E1
    draws it), and the details' footer, Open in Test › or Back to Test ›, while the list
    holds a version to choose. Neither stands dimmed with a need the reader cannot meet in
    this view (R-WHY: a setting's cause is its notice's, never "Choose a version")."""
    return {"workspace": not setting_cause(data), "test": bool(bound_versions(data, name))}


def test_hand_off(data: Mapping[str, Any], name: Any, label: Any, return_to: Any
                  ) -> Optional[Dict[str, Any]]:
    """What **Open in Test ›** or **Back to Test ›** hands Test (`ctx.test_model`, the
    shell's contract): the version's label and the digest it was chosen with; the
    workspace too unless Test opened this view (then Test keeps its own workspace and
    checkpoint); None with no version chosen. No model key: no model changes."""
    version = next((v for v in bound_versions(data, name) if str(v.get("label")) == label),
                   None)
    if version is None:
        return None
    handed = {"version": str(version.get("label")),
              "manifest_sha256": version.get("manifest_sha256")}
    if return_to != "test":
        handed["workspace"] = name
    return handed


# ---------------------------------------------------------------------------
# The form: its inputs, their binding, the preview and the import
# ---------------------------------------------------------------------------
class ImportForm(NamedTuple):
    """The form as the reader filled it: the kind, the workspace (the Datasets selection),
    the case file (`source`: an import-folder name, or with `origin` `UPLOAD` the upload id
    of a file sent from this computer), the checkpoint (its listing key), the role, the
    lost-terms policy and the label. Each kind's fields only (`for_kind`)."""

    kind: Any
    workspace: Any
    source: Any = None
    checkpoint: Any = None
    role: Any = None
    policy: Any = None
    label: Any = None
    origin: Any = INTAKE

    def for_kind(self) -> "ImportForm":
        """The form with every other kind's field cleared, and the text stripped."""
        def text(value: Any) -> Any:
            return value.strip() if isinstance(value, str) else value
        kind = self.kind
        supplied = kind == SUPPLIED
        return ImportForm(kind=kind, workspace=self.workspace,
                          source=self.source if supplied else None,
                          checkpoint=self.checkpoint if kind == KG_EDGES else None,
                          role=text(self.role), policy=self.policy if supplied else None,
                          label=text(self.label),
                          origin=(UPLOAD if self.origin == UPLOAD else INTAKE) if supplied else None)


def source_key(form: ImportForm) -> Any:
    """**The case file a form names, as its binding says it**: the import folder's file
    name, or ``sent <upload id>`` for a file sent from this computer (the receiver binds
    the id to its name and its registry); None for a kind without one."""
    form = form.for_kind()
    if form.kind != SUPPLIED or not form.source:
        return None
    return f"sent {form.source}" if form.origin == UPLOAD else form.source


def kind_choices() -> List[Tuple[str, str]]:
    """The Kind control's options: each kind by the one wording of a kind."""
    from src.evaluation.caveats import DATA_KIND_WORDS, label_words

    return [(label_words(DATA_KIND_WORDS[kind]), kind) for kind in KIND_ORDER]


def _registry(environ: Optional[Mapping[str, str]]) -> Path:
    from src.config import server_settings

    registry = server_settings.cohort_registry(environ)
    if not registry.available:
        raise ValueError(registry.problem or "no results registry is set")
    return Path(registry.value).resolve()


def _dataset_fingerprint(data_dir: Path) -> str:
    """The workspace's dataset fingerprint as its one split-manifest reader reads it now."""
    from src.kg.artifacts import read_split_manifest

    return read_split_manifest(data_dir).identity.sha256


def resolved_inputs(form: ImportForm, models: Optional[Mapping[str, Any]], *,
                    environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """**The server's inputs for `form`, from fresh reads**: the results registry as it
    resolves now, the workspace's directory found in the server's list and its dataset
    fingerprint, the case file found in the import folder's listing, the checkpoint found
    in the workspace's checkpoint listing, a sent case file found by the receiver under its
    upload id (`uploads.resolve_upload`: in the registry resolved now, else refused and
    discarded); never a client path. **All of them from one reading of the saved settings**
    (`deployment_settings.one_reading`; the review of `88bbccd`, DS-R2's audit,
    2026-12-01): each of these readers reads the file again, and an Apply landing between
    two of them gave a workspace from one workspaces folder and its checkpoint from
    another. Raises the lists' refusals (`ServerListRefused`, a `ValueError`), the
    receiver's (as a `ValueError`) and the reader's."""
    from src.config import deployment_settings

    with deployment_settings.one_reading(environ):
        return _resolved_inputs(form, models, environ)


def _resolved_inputs(form: ImportForm, models: Optional[Mapping[str, Any]],
                     environ: Optional[Mapping[str, str]]) -> Dict[str, Any]:
    """`resolved_inputs` from the one reading it holds."""
    from src.api.services.server_lists import (
        resolve_checkpoint,
        resolve_intake_file,
        resolve_workspace,
    )

    form = form.for_kind()
    registry = _registry(environ)
    if not form.workspace:
        raise ValueError("Choose a workspace first.")
    data_dir = resolve_workspace(form.workspace, environ=environ)
    source = checkpoint = None
    if form.kind == SUPPLIED and form.origin == UPLOAD:
        from src.api.services import uploads

        if not form.source:
            raise ValueError("Send a case file from this computer first.")
        try:
            source = uploads.resolve_upload(CASES, form.source, environ).path
        except uploads.UploadRefused as exc:
            raise ValueError(exc.words) from None
    elif form.kind == SUPPLIED:
        if not form.source:
            raise ValueError("Choose a case file from the import folder.")
        source = resolve_intake_file(form.source, environ=environ, kind=CASES)
    if form.kind == KG_EDGES:
        parents = {ml.item_key(i): i for i in (models or {}).get("items") or []}
        item = parents.get(form.checkpoint) if isinstance(form.checkpoint, str) else None
        if item is None:
            raise ValueError("Choose a checkpoint of this workspace.")
        checkpoint = resolve_checkpoint(form.workspace, item.get("architecture"), item.get("run"),
                                        item.get("filename"), environ=environ)
    return {"registry": registry, "data_dir": data_dir,
            "fingerprint": _dataset_fingerprint(data_dir), "source": source,
            "checkpoint": checkpoint}


def form_binding(form: ImportForm, inputs: Mapping[str, Any]) -> Dict[str, Any]:
    """**What a preview is bound to** (`BINDING_FIELDS`): the form's fields for its kind,
    the results registry as it resolved (G2) and the workspace's dataset fingerprint. The
    case file is said by `source_key` (a sent file by its upload id)."""
    form = form.for_kind()
    return {"kind": form.kind, "registry": str(inputs.get("registry")),
            "workspace": form.workspace, "fingerprint": inputs.get("fingerprint"),
            "source": source_key(form), "checkpoint": form.checkpoint, "role": form.role,
            "policy": form.policy, "label": form.label}


def binding_changes(bound: Optional[Mapping[str, Any]], now: Mapping[str, Any],
                    fields: Sequence[str] = BINDING_FIELDS) -> List[str]:
    """The fields of `fields` whose value differs between the preview's binding and
    `now`, in order."""
    bound = bound or {}
    return [name for name in fields if bound.get(name) != now.get(name)]


def changes_words(changed: Sequence[str]) -> str:
    """The changed fields in words: "the workspace and the role"."""
    words = [f"the {BINDING_WORDS[name]}" for name in changed]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _prepare(form: ImportForm, inputs: Mapping[str, Any]) -> Any:
    """The registry's one entry (`cohort_registry.prepare_version`), on server-resolved
    inputs; it writes nothing."""
    from src.evaluation.cohort_registry import prepare_version

    form = form.for_kind()
    return prepare_version(form.kind, registry=inputs["registry"], data_dir=inputs["data_dir"],
                           label=form.label or "", role=form.role or "",
                           source_path=inputs.get("source"),
                           partial_policy=form.policy if form.kind == SUPPLIED else None,
                           checkpoint=inputs.get("checkpoint"))


def preview_summary(plan: Any, binding: Mapping[str, Any]) -> Dict[str, Any]:
    """**What the session keeps of a preview**: its binding and id, and the manifest's
    aggregates by kind. Never an exclusion by case (D7: case ids stay on the machine)."""
    from src.evaluation.cohort_registry import nothing_to_commit

    manifest = plan.manifest
    record = manifest.get("dataset_record") or {}
    summary: Dict[str, Any] = {
        "preview_id": plan.preview_id, "binding": dict(binding), "kind": plan.kind,
        "label": plan.label, "role": plan.role, "counts": dict(manifest.get("counts") or {}),
        "origin": record.get("origin"), "nothing": nothing_to_commit(plan),
    }
    if plan.kind == SUPPLIED:
        summary["source"] = {k: manifest["source"].get(k)
                             for k in ("filename", "format", "sha256", "n_cases")}
        summary["unmappable_terms"] = dict(manifest.get("unmappable_terms") or {})
        summary["policy"] = (manifest.get("mapping") or {}).get("partial_phenotypes")
    elif plan.kind == KG_EDGES:
        split = manifest.get("split") or {}
        summary["taken_from"] = (manifest.get("taken_from") or {}).get("checkpoint_sha256")
        summary["split"] = {"rule": split.get("rule"), "seed": split.get("seed")}
    else:
        fixture = manifest.get("task_fixture")
        summary["split_manifest"] = (manifest.get("split_manifest") or {}).get("sha256")
        summary["fixture"] = (None if fixture is None
                              else (fixture.get("record") or {}).get("sha256"))
        summary["fixture_state"] = plan.task_fixture_state
    return summary


def _gene_rows(genes: Any) -> List[Tuple[str, str]]:
    """A supplied preview's gene counts, when the source lists genes (README §8): the
    operator's check, before Import, that the identifiers map."""
    if not isinstance(genes, Mapping):
        return []
    return [
        ("Gene identifiers", e(f"{r.count_text(genes.get('identifiers_listed'))} listed: "
                               f"{r.count_text(genes.get('identifiers_unmappable'))} name no gene "
                               f"of the graph, {r.count_text(genes.get('identifiers_repeated'))} "
                               "repeat an earlier one")),
        ("Cases with genes", e(f"{r.count_text(genes.get('cases_with_causal_genes'))} with causal "
                               f"genes ({r.count_text(genes.get('cases_with_unmapped_causal_genes'))} "
                               f"with some unmapped), "
                               f"{r.count_text(genes.get('cases_with_candidate_genes'))} with "
                               "candidate genes")),
    ]


def _size_words(preview: Mapping[str, Any]) -> str:
    """What a preview's version would hold, in one count and its unit."""
    return r.version_size_text({"kind": preview.get("kind"), "counts": preview.get("counts")})


def preview_html(preview: Optional[Mapping[str, Any]], changed: Sequence[str] = ()) -> str:
    """**The preview**, under the form: what the version would hold and bind, by kind, in
    one summary list; its id with its ⓘ; why nothing would be imported, when so. A form
    changed since (`changed`) is said first, ▲, with the preview kept under it (E5)."""
    if not preview:
        return ""
    binding = preview.get("binding") or {}
    counts = preview.get("counts") or {}
    kind = preview.get("kind")
    rows: List[Tuple[str, str]] = [
        ("Workspace", e(binding.get("workspace")) + " "
         + r.fingerprint_value(binding.get("fingerprint"), what="dataset fingerprint",
                               copy=False)),
        ("Kind and role", f"{r.kind_label(kind)}, {r.ident_html(preview.get('role'))}"),
    ]
    if kind == SUPPLIED:
        source = preview.get("source") or {}
        rows.append(("Source", r.ident_html(source.get("filename")) + " "
                     + r.fingerprint_value(source.get("sha256"), what="source digest",
                                           copy=False)))
        rows.append(("Cases", e(f"{r.count_text(counts.get('source_cases'))} read, "
                                f"{r.count_text(counts.get('ranked_eligible'))} kept")))
        excluded = _excluded_text(counts)
        if excluded:
            rows.append(("Excluded", e(excluded) + '<p class="shep-sub">Case ids stay on the '
                         "server: the command-line preview lists them, and the version records "
                         "them.</p>"))
        rows.extend(_gene_rows(counts.get("genes")))
        terms = preview.get("unmappable_terms") or {}
        if terms:
            top = sorted(terms.items(), key=lambda item: (-item[1], item[0]))[:TERMS_SHOWN]
            listed = "".join(f"<p><code>{e(t)}</code> in {e(r.count_text(c))} "
                             f"case{'' if c == 1 else 's'}</p>" for t, c in top)
            if len(terms) > len(top):
                listed += f"<p>… {len(terms) - len(top)} more, every one recorded in the version</p>"
            lost = ("kept as lost terms" if preview.get("policy") == "keep"
                    else "their cases excluded")
            rows.append(("Unmapped terms",
                         e(f"{r.count_text(counts.get('terms_unmappable'))} distinct, {lost}")
                         + f'<details class="shep-more"><summary>Which ›</summary>{listed}'
                         "</details>"))
    elif kind == KG_EDGES:
        rows.append(("Taken from", "checkpoint " + r.fingerprint_value(
            preview.get("taken_from"), what="checkpoint digest", copy=False)))
        rows.append(("Pairs", e(f"{r.count_text(counts.get('pairs'))} of "
                                f"{r.count_text(counts.get('positive_edges'))} positive edges")))
        rows.append(("No negative", e(f"{r.count_text(counts.get('edges_without_negative'))} "
                                      "edges left out, counted")))
        split = preview.get("split") or {}
        rows.append(("Edge split", e(f"{split.get('rule')}, seed {split.get('seed')}")))
    else:
        diseases = counts.get("diseases")
        rows.append(("Samples", e(f"{r.count_text(counts.get('samples'))} generated patients of "
                                  f"{r.count_text(diseases)} "
                                  f"disease{'' if diseases == 1 else 's'}")))
        rows.append(("Split manifest", r.fingerprint_value(preview.get("split_manifest"),
                                                           what="split manifest digest",
                                                           copy=False)))
        rows.append(("Gene fixture", ("kept, " + r.fingerprint_value(
            preview.get("fixture"), what="gene fixture digest", copy=False))
            if preview.get("fixture") else e(f"none kept: {_fixture_words(preview)}")))
    rows.append(("Preview id", f'<code>{e(preview.get("preview_id"))}</code>'
                 + help_button("eval-preview-id", "Preview id")))
    stale = (f'<p class="shep-ds-stale">{r.status_mark("warn", "This preview no longer matches the form: " + changes_words(changed) + " changed after it was made.")}</p>'
             if changed else "")
    synthetic = (f'<p>{r.status_mark("warn", "Synthetic workspace: this graph was not built from real files.")}</p>'
                 if preview.get("origin") == "synthetic" else "")
    nothing = (f'<p>{r.status_mark("error", "Nothing to import: " + str(preview["nothing"]))}</p>'
               if preview.get("nothing") else "")
    return (f'<div class="shep-ds-preview"><h3 class="shep-ds-vt">Preview</h3>{stale}'
            f"{r.summary_list(rows)}{synthetic}{nothing}</div>")


def _fixture_words(preview: Mapping[str, Any]) -> str:
    """Why a generated split keeps no gene fixture, in the words Fine-tune says a
    fixture's state in (`server_lists.READINESS_WORDS`, by the plan's
    ``task_fixture_state``): never the import's note, which names a server path and a
    command for the CLI (A20, T08 2026-11-30)."""
    from src.api.services.server_lists import READINESS_WORDS

    return READINESS_WORDS.get(str(preview.get("fixture_state")), READINESS_WORDS["unreadable"])


def import_state(preview: Optional[Mapping[str, Any]], changed: Sequence[str]
                 ) -> Tuple[Dict[str, Any], str]:
    """**Import**: usable for a preview that still matches the form and would import
    something; beside it what it writes, or why it waits (the page's own words)."""
    if not preview:
        return {"interactive": False}, r.marked_line("neutral", PREVIEW_FIRST)
    if changed:
        return {"interactive": False}, r.marked_line("neutral", PREVIEW_AGAIN)
    if preview.get("nothing"):
        return {"interactive": False}, r.marked_line("neutral", r.need_words(
            "a preview that holds something to import"))
    words = (f"Writes this preview’s {_size_words(preview)} as {preview.get('label')}. "
             "Nothing is written before.")
    return {"interactive": True}, f'<span class="shep-note">{e(words)}</span>'


def preview_version(form: ImportForm, models: Optional[Mapping[str, Any]], request: Any, *,
                    environ: Optional[Mapping[str, str]] = None
                    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """**Preview**: D8 on this request; the server's inputs from fresh reads
    (`resolved_inputs`), the registry's one entry on them (it writes nothing); the session
    keeps the binding and the aggregates only (`preview_summary`). Returns (preview,
    refusal)."""
    access = operator_access(request)
    if not access.allowed:
        return None, access.refusal
    try:
        inputs = resolved_inputs(form, models, environ=environ)
        plan = _prepare(form, inputs)
    except (OSError, ValueError) as exc:  # ServerListRefused, RegistryRefused, MalformedSource, …
        return None, import_refusal(exc)
    return preview_summary(plan, form_binding(form, inputs)), None


def import_version(preview: Optional[Mapping[str, Any]], form: ImportForm,
                   models: Optional[Mapping[str, Any]], request: Any, *,
                   environ: Optional[Mapping[str, str]] = None
                   ) -> Tuple[bool, str, Optional[str]]:
    """**Import**: D8 on this request; a preview first; the form and the server's inputs
    bound again from fresh reads, refused when any differs from the preview's binding
    (the registry included, G2), writing nothing; then the registry prepares again and
    commits only under the preview id shown (`commit_import` recomputes it, so changed
    content is refused). A case file sent from this computer is then removed by its
    receiver. Returns (done, words, the label imported).

    **The registry it writes into is the one in effect while it writes** (the review of
    `88bbccd`, JS-1, 2026-12-01). It is bound from one reading of the saved settings
    (`training_manager.start_from_one_reading`, as a job's start is), and registered as
    writing into the registry while it prepares and commits (`registry_imports.importing`),
    so an Apply of the registry waits for it, saying so; once registered, it asks the job
    runner, under the
    lock every Apply writes under, whether that reading is still in effect
    (`TrainingManager.reading_refusal`). An Apply that came first has it bound again from a
    new reading, which refuses a changed registry as a changed preview is refused. Before,
    an Apply landing while it wrote was answered "applied", and the version landed in the
    registry that Apply had replaced."""
    from src.api.services.training_manager import start_from_one_reading

    access = operator_access(request)
    if not access.allowed:
        return False, access.refusal, None
    if not preview:
        return False, "Preview first: Import writes only what a preview showed. Nothing was written.", None
    return start_from_one_reading(lambda: _import_now(preview, form, models, environ), environ)


def _import_now(preview: Mapping[str, Any], form: ImportForm,
                models: Optional[Mapping[str, Any]], environ: Optional[Mapping[str, str]]
                ) -> Tuple[bool, str, Optional[str]]:
    """`import_version` from the one reading it holds: bound, then prepared and committed
    while the registry's Apply waits for it (`registry_imports.importing`), once the runner
    has found the reading still in effect."""
    from src.api.services import registry_imports, uploads
    from src.api.services.training_manager import training_manager
    from src.evaluation.cohort_registry import commit_import, nothing_to_commit

    try:
        inputs = resolved_inputs(form, models, environ=environ)
    except (OSError, ValueError) as exc:
        return False, import_refusal(exc), None
    changed = binding_changes(preview.get("binding"), form_binding(form, inputs))
    if changed:
        return False, (f"Refused: {changes_words(changed)} changed since the preview. Preview "
                       "again. Nothing was written."), None
    with registry_imports.importing(environ):
        if training_manager.reading_refusal():
            return False, IMPORT_APPLIED_MEANWHILE, None
        try:
            plan = _prepare(form, inputs)
        except (OSError, ValueError) as exc:
            return False, import_refusal(exc), None
        why = nothing_to_commit(plan)
        if why:
            return False, "Refused: " + said(why, "Nothing was written."), None
        try:
            version = commit_import(plan, inputs["registry"], preview.get("preview_id"))
        except OSError as exc:
            return False, (f"Failed while writing: {exc}. The version was not imported "
                           "(cohort.json is written last). A version directory left without it "
                           "is an interrupted import, refused by every reader. Remove it before "
                           "reusing the label."), None
        except ValueError as exc:
            # As the registry says it: a refusal after the source copy was kept says so, so
            # "Nothing was written." is not added here.
            return False, f"Refused: {exc}", None
    sent = form.for_kind()
    if sent.kind == SUPPLIED and sent.origin == UPLOAD:
        # The registry keeps its own copy of the source (`_keep_source`); the sent file
        # has done its work.
        uploads.discard_upload(CASES, sent.source)
    return True, (f"Imported {version.manifest.get('label')}: "
                  f"{_size_words({'kind': version.kind, 'counts': version.manifest.get('counts')})}, "
                  f"version {version.identity.sha256[:12]}."), str(version.manifest.get("label"))


# ---------------------------------------------------------------------------
# The form's choices
# ---------------------------------------------------------------------------
def intake_choices(listing: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """The import folder's case files, each by its name and size (one separator), its
    value the name the server finds again."""
    entries = []
    for item in listing.get("items") or []:
        if item.get("problem"):
            continue
        size = item.get("size_bytes")
        entries.append((str(item["name"]), r.size_words(size), item["name"]))
    return r.fit_options(entries)


def intake_note_html(listing: Mapping[str, Any],
                     roots: Optional[Sequence[Tuple[str, str]]] = None) -> str:
    """Under the case file: the import folder's notice when it is unset or refused, else
    the listing's own problem, else why a file in it is not offered, or that it holds
    none; a server path said under its root's name, any other as "a server path"
    (`workspaces.redact_server`)."""
    if listing.get("notice"):
        return r.notice_block(listing["notice"])
    roots = path_roots() if roots is None else roots
    if listing.get("problem"):
        return r.marked_line("error", redact_server(listing["problem"], roots))
    notes = [r.marked_line("warn", redact_server(item["problem"], roots))
             for item in listing.get("items") or [] if item.get("problem")]
    if not any(not item.get("problem") for item in listing.get("items") or []):
        notes.append(r.marked_line("neutral", r.need_words(
            "place a shepherd-cases/1 file in the import folder on the server first")))
    return "".join(notes)


def read_intake(*, environ: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The import folder's listing as plain data, with its notice when it cannot be used
    (`workspaces.setting_notice`, chosen by the setting, never by words)."""
    from src.api.services.server_lists import list_intake_files
    from src.config import server_settings

    listing = list_intake_files(environ=environ, kind=CASES)
    notice = (setting_notice(server_settings.intake_directory(environ)) if listing.problem
              else None)
    return {"items": [asdict(i) for i in listing.items], "problem": listing.problem,
            "notice": notice}


def supplied_roles(data: Mapping[str, Any]) -> List[str]:
    """A supplied cohort's role choices: the listed supplied cohorts' own roles, then
    mygene2 and institutional_acceptance, each once (a role may also be typed). ``train``
    and ``val`` are refused for a supplied cohort, so neither is offered."""
    roles: List[str] = []
    supplied = (v.get("role") for v in data.get("versions") or [] if v.get("kind") == SUPPLIED)
    for role in [*supplied, "mygene2", "institutional_acceptance"]:
        if isinstance(role, str) and role and role not in roles:
            roles.append(role)
    return roles


def generated_role_choices(name: Any, *, environ: Optional[Mapping[str, str]] = None
                           ) -> Tuple[List[str], Optional[str]]:
    """The generated splits the workspace offers (`cohort_registry.generated_roles`, the
    one rule the preview refuses by, G8), or none and why."""
    from src.api.services.server_lists import resolve_workspace
    from src.evaluation.cohort_registry import generated_roles

    if not name:
        return [], CHOOSE_A_WORKSPACE
    try:
        return list(generated_roles(resolve_workspace(name, environ=environ))), None
    except (OSError, ValueError) as exc:
        return [], said(f"No split can be offered: {exc}", "")


def default_label(data: Mapping[str, Any], name: Any, kind: Any, role: Any) -> str:
    """A label the registry does not hold yet, from the workspace, the kind's role and a
    counter ("demo-val-2"); the reader may type another."""
    taken = {str(v.get("label")) for v in data.get("versions") or []}
    base = re.sub(r"[^a-z0-9_-]+", "-", f"{name or 'version'}-{role or kind}".lower()).strip("-_")
    base = base or "version"
    if base not in taken:
        return base
    n = 2
    while f"{base}-{n}" in taken:
        n += 1
    return f"{base}-{n}"


# ---------------------------------------------------------------------------
# The view's components and handlers
# ---------------------------------------------------------------------------
class EvaluationHost(NamedTuple):
    """What the Datasets page gives the view (`create_evaluation_view`): its read data
    (`gr.State`), its shared workspace selection (`gr.State`), D8's answer for the session
    (`gr.State`), where the view returns to (`gr.State`, ``"test"`` or None), the
    keyword arguments of its one selection group, its reader (``read()``: the Datasets
    data, read again) and the view switch (its value says whether this view is shown)."""

    data: Any
    workspace: Any
    access: Any
    return_to: Any
    selection: Dict[str, Any]
    read: Callable[[], Dict[str, Any]]
    view: Any


class EvaluationView(NamedTuple):
    """The view as the Datasets page draws it: its two panels and the form panel, the
    version chosen (`gr.State`), whether the form is open (`gr.State`), its Test button
    (the page wires the hand-off), the components every selection writer redraws
    (`outputs`, in `draw`'s order) and `draw` itself."""

    main: Any
    side: Any
    form: Any
    workspace_select: Any
    version: Any
    form_open: Any
    test_button: Any
    outputs: List[Any]
    draw: Callable[..., List[Any]]


#: Row clicks (and Enter on a focused row) become the table's click event.
_ROWS_JS = r"""
element.addEventListener('click', function (e) {
  if (e.target.closest && e.target.closest('button, a, summary')) { return; }
  var row = e.target.closest ? e.target.closest('tr[data-key]') : null;
  if (row) { trigger('click', {key: row.getAttribute('data-key')}); }
});
element.addEventListener('keydown', function (e) {
  var row = e.target.closest ? e.target.closest('tr[data-key]') : null;
  if (row && e.target === row && (e.key === 'Enter' || e.key === ' ')) {
    e.preventDefault(); trigger('click', {key: row.getAttribute('data-key')});
  }
});
"""


def _source_fields(kind: Any, origin: Any, intake: Mapping[str, Any]) -> List[Any]:
    """A supplied cohort's case file by where it comes from (`ORIGIN_CHOICES`): the import
    folder's select and its note, or this computer's control (`file_intake`); neither for
    another kind."""
    from_intake = kind == SUPPLIED and origin != UPLOAD
    return [gr.update(visible=from_intake),
            gr.update(value=intake_note_html(intake or {}) if from_intake else "",
                      visible=from_intake),
            gr.update(visible=kind == SUPPLIED and origin == UPLOAD)]


def _form_updates(kind: Any, data: Mapping[str, Any], name: Any, intake: Mapping[str, Any],
                  models: Mapping[str, Any], role: Any, *, origin: Any = INTAKE,
                  reset: bool = False,
                  environ: Optional[Mapping[str, str]] = None) -> List[Any]:
    """The form's fields for `kind` (`kind_outputs`' order): each kind's own shown, the
    others hidden; a supplied cohort's case file by its `origin` (`_source_fields`); the
    role's choices by kind; the checkpoint pair from the session's listing, dimmed with its
    need line when the workspace has none, and Preview dimmed with its own (a KG edge set
    only: it never blocks the other kinds, E6). The reader's values stay, unless `reset`
    (the form opened: the case file from the import folder)."""
    origin = INTAKE if reset else origin
    supplied, edges, generated = kind == SUPPLIED, kind == KG_EDGES, kind == GENERATED
    parents = {ml.item_key(i): i for i in (models or {}).get("items") or []}
    run_update, checkpoint_update = ml.parents_update(parents, None, first=True, interactive=True)
    checkpoint_why = ""
    if edges and (models or {}).get("problem"):
        checkpoint_why = r.marked_line("error", models["problem"])
    elif edges and not parents:
        checkpoint_why = r.marked_line("neutral", NO_CHECKPOINT)
    no_checkpoint = edges and not parents
    if generated:
        roles, why = generated_role_choices(name, environ=environ)
        pick = gr.update(visible=True, choices=roles,
                         value=role if role in roles else (roles[-1] if roles else None),
                         info=why or GENERATED_ROLE_INFO, interactive=bool(roles))
    elif edges:
        pick = gr.update(visible=True, choices=list(KG_EDGES_ROLES),
                         value=role if role in KG_EDGES_ROLES else "test", info=KG_ROLE_INFO,
                         interactive=True)
    else:
        pick = gr.update(visible=False)
    kept = {} if not reset else {"value": None}
    select, note, sent = _source_fields(kind, origin, intake)
    return [
        gr.update(visible=supplied, **({"value": INTAKE} if reset else {})),
        gr.update(**select, choices=intake_choices(intake), **kept),
        note,
        sent,
        gr.update(visible=edges, **(run_update if edges else {})),
        gr.update(visible=edges, **(checkpoint_update if edges else {})),
        gr.update(value=checkpoint_why, visible=edges),
        gr.update(visible=supplied, choices=supplied_roles(data), **kept),
        pick,
        gr.update(visible=supplied, **({"value": "keep"} if reset else {})),
        gr.update(interactive=not no_checkpoint),
        gr.update(value=r.marked_line("neutral", NO_CHECKPOINT_TO_PREVIEW) if no_checkpoint
                  else ""),
    ]


#: How many components the form's opening writes (`_on_import_open`), and a kind's or a
#: workspace's choice (`_kind_fields`: the listing, the kind's fields, the label and the
#: label filled); where the role's radio is among the kind's fields.
_OPEN_OUTPUTS = 25
_KIND_FIELDS = 15
_ROLE_PICK = 8


def _discard(sent: Any) -> None:
    """The case file this form sent from this computer, removed by its receiver
    (`file_intake.discard`, the step Sources' Add a file shares)."""
    file_intake.discard(CASES, sent)


def _send_view(sent: Any = None, refused: Optional[str] = None) -> Dict[str, Any]:
    return gr.update(value=file_intake.view_html(CASES, sent=sent, refused=refused,
                                                 choose=SEND_CHOOSE_ID))


def _on_import_open(data: Mapping[str, Any], name: Any, sent: Any,
                    request: gr.Request) -> List[Any]:
    """**Import version…**: D8 on this request (the import folder holds patient-level
    data), then the form for a supplied cohort over the import folder's listing; the
    form takes the details' place (`_panels`, the step after it, in the Datasets
    selection group). A case file this form sent before is removed."""
    decision = operator_access(request)
    if not decision.allowed:
        return [gr.update()] * (_OPEN_OUTPUTS - 1) + [r.phrase_line("d8", control=OPEN_ID,
                                                                    lock=True)]
    _discard(sent)
    intake = read_intake()
    update, note = import_state(None, ())
    return [True, gr.update(value=SUPPLIED), intake, {"items": [], "problem": None},
            *_form_updates(SUPPLIED, data, name, intake, {}, None, reset=True),
            gr.update(value=""), None, None, "", gr.update(**update), note, None, _send_view(),
            ""]


def _kind_fields(decision: Any, data: Mapping[str, Any], name: Any, kind: Any, origin: Any,
                 intake: Mapping[str, Any], role: Any, label: Any, filled: Any) -> List[Any]:
    """**The form's fields for `kind` on the workspace `name`** (`_form_updates`), with a
    KG edge set's checkpoints listed now, for an operator only (`decision`: D8 on the
    request; listing opens every checkpoint), and the label the form fills itself: an
    empty label, or the one it filled before (`filled`), takes one the registry does not
    hold for this workspace and kind (`default_label`; a supplied cohort's has none); a
    label the reader typed stays. Returns the listing, the fields (`kind_outputs`), the
    label and the label filled, in the order `_on_kind` and `_on_form_workspace` write
    them."""
    from src.api.services.server_lists import list_checkpoints

    models: Dict[str, Any] = {"items": [], "problem": None}
    if kind == KG_EDGES:
        if not decision.allowed:
            models["problem"] = decision.refusal
        elif name:
            listing = list_checkpoints(name)
            models = {"items": [asdict(i) for i in listing.items], "problem": listing.problem}
    fields = _form_updates(kind, data, name, intake or {}, models, role, origin=origin)
    typed = label.strip() if isinstance(label, str) else ""
    if typed and typed != filled:
        return [models, *fields, gr.update(), filled]
    pick = fields[_ROLE_PICK]
    picked_role = pick.get("value") if isinstance(pick, dict) else None
    fill = default_label(data, name, kind, picked_role) if kind != SUPPLIED else ""
    return [models, *fields, gr.update(value=fill), fill or None]


def _on_kind(data: Mapping[str, Any], name: Any, kind: Any, origin: Any,
             intake: Mapping[str, Any], role: Any, label: Any, filled: Any,
             request: gr.Request) -> List[Any]:
    """A kind chosen: its fields (`_kind_fields`, after D8 on this request)."""
    decision = operator_access(request)
    return _kind_fields(decision, data, name, kind, origin, intake, role, label, filled)


def _on_origin(kind: Any, origin: Any, intake: Mapping[str, Any]) -> List[Any]:
    """**Case file from** chosen: the import folder's select, or this computer's control
    (`_source_fields`). Reads nothing; a file sent before stays the form's until another
    is sent or the form closes."""
    return _source_fields(kind, origin, intake)


def _on_form_workspace(data: Mapping[str, Any], name: Any, kind: Any, origin: Any,
                       intake: Mapping[str, Any], role: Any, label: Any, filled: Any,
                       opened: Any, request: gr.Request) -> List[Any]:
    """**Another workspace chosen while the form is open** (the Workspace select, a row of
    Workspaces, a hand-off; E5): what the form offers for it, as a kind's choice draws it
    (`_kind_fields`, after D8 on this request): a KG edge set's checkpoints are the new
    workspace's, so Preview never resolves another workspace's listing under this one; a
    generated split's roles are its; the label the form filled is its. The reader's other
    values stay, and a preview made before is kept with ▲ (`_on_form_change`). Nothing
    while the form is closed: opening it reads afresh."""
    if not opened:
        return [gr.update()] * _KIND_FIELDS
    decision = operator_access(request)
    return _kind_fields(decision, data, name, kind, origin, intake, role, label, filled)


def _on_run(run: Any, models: Mapping[str, Any], current: Any, request: gr.Request) -> Any:
    """A run chosen: its checkpoints, the latest save first (the shared pair's rule)."""
    if not operator_access(request).allowed:
        return gr.update()
    parents = {ml.item_key(i): i for i in (models or {}).get("items") or []}
    return ml.on_run_chosen(run, parents, current)


def _form(kind, workspace, origin, source, sent, checkpoint, role_text, role_pick, policy,
          label) -> ImportForm:
    """The form's fields as one `ImportForm`: the case file is the import folder's pick, or
    the upload id of the file this form sent (`sent`), by where it comes from."""
    role = role_text if kind == SUPPLIED else role_pick
    if origin == UPLOAD:
        source = sent.get("upload_id") if isinstance(sent, Mapping) else None
    return ImportForm(kind, workspace, source, checkpoint, role, policy, label, origin)


def _on_sent(sent: Any, evt: gr.EventData, request: gr.Request) -> List[Any]:
    """**A case file sent from this computer** (the control's answer, `file_intake.sent_id`):
    D8 on this request, then the file as its receiver holds it for that id, in the registry
    in effect now (`uploads.resolve_upload`); its name and size are the server's. It takes
    the place of a file this form sent before, which is removed. Refused by the receiver,
    the refusal is said in the control and the form holds no sent file; refused by D8, the
    form keeps the file it held, said above the refusal (`file_intake.view_html`). The
    answer is taken by the step Sources' Add a file shares (`file_intake.take_sent`)."""
    decision = operator_access(request)
    if not decision.allowed:
        return [gr.update(), _send_view(sent, refused=decision.refusal)]
    taken = file_intake.take_sent(CASES, sent, evt)
    if taken is None:
        return [gr.update(), gr.update()]
    return [taken.held, _send_view(taken.held, refused=taken.refused)]


def _on_close(sent: Any, request: gr.Request) -> List[Any]:
    """**Close**: the form gives the details their place back (`_panels`, the step after
    it); a case file it sent from this computer is removed (for an operator, D8 on this
    request)."""
    if operator_access(request).allowed:
        _discard(sent)
    update, note = import_state(None, ())
    return [False, None, "", gr.update(**update), note, None]


def _panels(view: Any, opened: Any) -> List[Any]:
    """**The view's details and its form as the view shows them now**: the form while it is
    open, else the details; nothing while another view is shown (the switch drew that
    view's panels, and draws these when this view is chosen again,
    `datasets_page.view_updates`). The one writer of the two panels after an act that opens
    or closes the form (Import version…, Close, an Import), in the Datasets selection
    group, with the view as the browser asked it: the acts wrote them themselves, outside
    the group and blind to the view, so an answer that came after another view was chosen
    showed this form or these details in that view (the fix stage's F1, 2026-11-29)."""
    if view != VIEW:
        return [gr.update(), gr.update()]
    return [gr.update(visible=not opened), gr.update(visible=bool(opened))]


def _on_preview(models, kind, workspace, origin, source, sent, checkpoint, role_text, role_pick,
                policy, label, request: gr.Request) -> List[Any]:
    """**Preview**: D8 on this request, then the registry's one entry on the server's
    inputs (`preview_version`, which asks D8 again on the same request)."""
    decision = operator_access(request)
    if not decision.allowed:
        update, note = import_state(None, ())
        return [None, r.marked_line("error", decision.refusal), gr.update(**update), note]
    form = _form(kind, workspace, origin, source, sent, checkpoint, role_text, role_pick, policy,
                 label)
    preview, refusal = preview_version(form, models, request)
    if preview is None:
        update, note = import_state(None, ())
        return [None, r.marked_line("error", refusal or "Nothing was written."),
                gr.update(**update), note]
    update, note = import_state(preview, ())
    return [preview, preview_html(preview), gr.update(**update), note]


def _on_form_change(preview, kind, workspace, origin, source, sent, checkpoint, role_text,
                    role_pick, policy, label) -> List[Any]:
    """The form edited after its preview: the preview stays, ▲ said above it, and Import
    dims with "Preview again first." until a new one (E5). Reads nothing."""
    if not preview:
        return [gr.update(), gr.update(), gr.update()]
    form = _form(kind, workspace, origin, source, sent, checkpoint, role_text, role_pick, policy,
                 label).for_kind()
    now = {name: getattr(form, name) for name in FORM_FIELDS}
    now["source"] = source_key(form)
    changed = binding_changes(preview.get("binding"), now, FORM_FIELDS)
    update, note = import_state(preview, changed)
    return [preview_html(preview, changed), gr.update(**update), note]


def _on_import(preview, models, kind, workspace, origin, source, sent, checkpoint, role_text,
               role_pick, policy, label, request: gr.Request) -> List[Any]:
    """**Import** (`import_version`). Done: the form closes (a case file it sent is
    removed by then), the new version is chosen and its details say when it was imported
    (the read after it, in the Datasets selection group)."""
    decision = operator_access(request)
    if not decision.allowed:
        return [gr.update(), r.marked_line("error", decision.refusal), None, gr.update(),
                gr.update()]
    form = _form(kind, workspace, origin, source, sent, checkpoint, role_text, role_pick, policy,
                 label)
    done, words, imported = import_version(preview, form, models, request)
    if not done:
        return [gr.update(), r.marked_line("error", words), None, gr.update(), gr.update()]
    _discard(sent)  # the form closes: a file it sent is no longer wanted
    stamp = datetime.now(timezone.utc).strftime("%H:%M UTC")
    return [None, "", {"label": imported, "at": stamp}, False, None]


def create_evaluation_view(ctx: Any, page: EvaluationHost) -> EvaluationView:
    """Build Datasets › Evaluation data inside the Datasets page's row (`page`: the page's
    shared states, `EvaluationHost`), and wire its form. Returns what the page draws and
    switches (`EvaluationView`)."""
    ctx.help.topics(TOPIC_HELP)
    ctx.help.fields(FIELD_HELP)
    version = gr.State(None)
    form_open = gr.State(False)
    intake_state = gr.State({})
    models_state = gr.State({"items": [], "problem": None})
    preview_state = gr.State(None)
    imported = gr.State(None)
    # The case file this form sent from this computer, as its receiver holds it (`_on_sent`).
    sent_state = gr.State(None)
    # The label the form filled itself (`_kind_fields`), so a kind's or a workspace's choice
    # fills it again while the reader has not typed another.
    filled = gr.State(None)

    with gr.Column(visible=False, elem_classes=["shep-panel", "shep-sized", "shep-ds-main",
                                                "shep-ds-ev-main"],
                   elem_id="shep-ds-ev-main") as main:
        header = plain_html(list_header_html({}, None), elem_id="shep-ds-ev-header")
        with gr.Column(elem_classes=["shep-ds-scroll", "shep-ds-evbody"], elem_id="shep-ds-ev-body"):
            with gr.Row(elem_classes=["shep-ds-evws"]) as ws_row:
                workspace_select = gr.Dropdown(label="Workspace", choices=[], value=None,
                                               interactive=True, elem_id="shep-ds-ev-workspace",
                                               elem_classes=["shep-w-name"])
            line = plain_html("", elem_id="shep-ds-ev-line")
            table = plain_html("", elem_id="shep-ds-ev-table", js_on_load=_ROWS_JS)
        with gr.Row(elem_classes=["shep-panel-ft"]):
            open_btn = gr.Button(IMPORT_OPEN, variant="secondary", interactive=False,
                                 elem_id=OPEN_ID, scale=0)
            open_why = plain_html("", elem_id="shep-ds-ev-open-why",
                                  elem_classes=["shep-ds-ftnote"])
    with gr.Column(visible=False, elem_classes=["shep-panel", "shep-sized", "shep-ds-details-panel"],
                   elem_id="shep-ds-ev-side") as side:
        details = plain_html(details_html({}, None, None), elem_id="shep-ds-ev-details",
                             elem_classes=["shep-ds-scroll"])
        with gr.Row(elem_classes=["shep-panel-ft"]) as test_ft:
            test_btn = gr.Button(OPEN_IN_TEST, variant="primary", interactive=False,
                                 elem_id=TEST_ID, scale=0)
            test_note = plain_html("", elem_id="shep-ds-ev-test-note",
                                   elem_classes=["shep-ds-ftnote"])
    with gr.Column(visible=False, elem_classes=["shep-panel", "shep-sized", "shep-ds-details-panel"],
                   elem_id="shep-ds-ev-form") as form:
        plain_html(f'<div class="shep-panel-hd"><h2>{FORM_TITLE}</h2><span class="shep-panel-right">'
                   f"{FORM_SIDE}</span></div>", elem_id="shep-ds-ev-form-hd")
        with gr.Column(elem_classes=["shep-ds-scroll", "shep-ds-form"], elem_id="shep-ds-ev-fields"):
            kind = gr.Radio(choices=kind_choices(), value=SUPPLIED, label="Kind",
                            elem_id="shep-ds-ev-kind", elem_classes=["shep-seg", "shep-seg-whole"])
            # "Case file from" on a line of its own, as Kind is: a segmented control draws its
            # label beside its segments where the line has room, so beside another field its
            # label would sit lower than that field's (the walk's row-top, 1080x1920).
            origin = gr.Radio(choices=ORIGIN_CHOICES, value=INTAKE, label="Case file from",
                              elem_id="shep-ds-ev-origin", elem_classes=["shep-seg", "shep-seg-whole"])
            with gr.Row(elem_classes=["shep-ds-row"]):
                source = gr.Dropdown(label=CASE_FILE_LABEL, choices=[], value=None,
                                     info=FIELD_INFO["shep-ds-ev-source"],
                                     elem_id="shep-ds-ev-source", elem_classes=["shep-w-name"])
            source_note = plain_html("", elem_id="shep-ds-ev-source-note")
            send = file_intake.create_file_intake(CASES, elem_id=SEND_ID, visible=False)
            with gr.Row(elem_classes=["shep-ds-picks"]):
                run = gr.Dropdown(label="Run", choices=[], value=None, visible=False,
                                  elem_id="shep-ds-ev-run")
                checkpoint = gr.Dropdown(label="Checkpoint", choices=[], value=None, visible=False,
                                         elem_id=CHECKPOINT_ID)
            checkpoint_why = plain_html("", elem_id="shep-ds-ev-checkpoint-why", visible=False)
            with gr.Row(elem_classes=["shep-ds-row"]):
                role_text = gr.Dropdown(label="Role", choices=[], value=None, allow_custom_value=True,
                                        info=FIELD_INFO["shep-ds-ev-role"], elem_id="shep-ds-ev-role",
                                        elem_classes=["shep-w-name"])
                policy = gr.Dropdown(label="Lost terms", choices=POLICY_CHOICES, value="keep",
                                     elem_id="shep-ds-ev-policy", elem_classes=["shep-w-num2"])
            role_pick = gr.Radio(label="Role", choices=[], value=None, visible=False,
                                 elem_id="shep-ds-ev-role-pick")
            label = gr.Textbox(label="Version label", max_lines=1, info=FIELD_INFO["shep-ds-ev-label"],
                               elem_id="shep-ds-ev-label", elem_classes=["shep-w-name"])
            preview_btn = gr.Button("Preview", variant="secondary", elem_id="shep-ds-ev-preview",
                                    scale=0)
            preview_why = plain_html("", elem_id="shep-ds-ev-preview-why")
            preview_out = plain_html("", elem_id="shep-ds-ev-preview-out")
        with gr.Row(elem_classes=["shep-panel-ft"]):
            import_btn = gr.Button("Import", variant="primary", interactive=False,
                                   elem_id=IMPORT_ID, scale=0)
            close_btn = gr.Button("Close", variant="secondary", elem_id="shep-ds-ev-close", scale=0)
            import_note = plain_html(r.marked_line("neutral", PREVIEW_FIRST),
                                     elem_id="shep-ds-ev-import-note", elem_classes=["shep-ds-ftnote"])

    def draw(data: Mapping[str, Any], name: Any, label_: Any, access: Mapping[str, Any],
             return_to: Any, done: Optional[Mapping[str, Any]] = None) -> List[Any]:
        """Every component a selection writer redraws, in `outputs`' order: the Workspace
        select only while a setting does not empty the list (E1: the notice alone), and the
        details' footer only while the list holds a version to choose (`shown`), so no
        control waits for a need the reader cannot meet there."""
        chosen = default_version(data, name, label_)
        open_update, why = open_state(data, name, access or {})
        test_update, note = test_state(data, name, chosen, return_to)
        at = (done or {}).get("at") if (done or {}).get("label") == chosen else None
        names = [x["name"] for x in data.get("rows") or []]
        shown = view_controls(data, name)
        return [chosen, list_header_html(data, name), gr.update(visible=shown["workspace"]),
                gr.update(choices=r.workspace_choices(data.get("rows") or []),
                          value=name if name in names else None,
                          interactive=bool(names) and not setting_cause(data)),
                workspace_line_html(data, name), versions_table_html(data, name, chosen),
                gr.update(**open_update), why, details_html(data, name, chosen, done=at),
                gr.update(visible=shown["test"]), gr.update(**test_update), note]

    outputs = [version, header, ws_row, workspace_select, line, table, open_btn, open_why,
               details, test_ft, test_btn, test_note]

    # ---------------------------------------------------------------- the list
    def _pick_version(data, name, access, return_to, done, evt: gr.EventData):
        raw = getattr(evt, "_data", None)
        key = raw.get("key") if isinstance(raw, Mapping) else None
        return draw(data, name, key, access, return_to, done)

    table.click(_pick_version, inputs=[page.data, page.workspace, page.access, page.return_to,
                                       imported],
                outputs=outputs, show_progress="hidden", trigger_mode="multiple", **page.selection)

    # ---------------------------------------------------------------- the form
    form_fields = [kind, page.workspace, origin, source, sent_state, checkpoint, role_text,
                   role_pick, policy, label]
    kind_outputs = [origin, source, source_note, send.row, run, checkpoint, checkpoint_why,
                    role_text, role_pick, policy, preview_btn, preview_why]
    open_outputs = [form_open, kind, intake_state, models_state, *kind_outputs,
                    label, filled, preview_state, preview_out, import_btn, import_note,
                    sent_state, send.view, open_why]
    field_outputs = [models_state, *kind_outputs, label, filled]
    assert len(open_outputs) == _OPEN_OUTPUTS and len(field_outputs) == _KIND_FIELDS
    assert kind_outputs[_ROLE_PICK] is role_pick
    # The form's panels after an act that opens or closes it: in the selection group, with
    # the view as asked then (`_panels`).
    panels = {"fn": _panels, "inputs": [page.view, form_open], "outputs": [side, form],
              "show_progress": "hidden", **page.selection}
    # Each act shows its progress on its own line, in view whenever the reader acts (the
    # shell's page contract; the R12 recheck's R4-N1, 2026-12-01): opening, beside its button,
    # where a refusal is said (the form is shown after it); a kind, the line under the case
    # file that says where it is read from; Preview and Import, the note beside Import, which
    # says what may be imported.
    open_btn.click(_on_import_open, inputs=[page.data, page.workspace, sent_state],
                   outputs=open_outputs, **progress_on(open_why)) \
        .then(**panels).then(**ctx.chip_refresh)
    close_btn.click(_on_close, inputs=[sent_state],
                    outputs=[form_open, preview_state, preview_out, import_btn,
                             import_note, sent_state], show_progress="hidden") \
        .then(**panels)
    kind.input(_on_kind, inputs=[page.data, page.workspace, kind, origin, intake_state, role_pick,
                                 label, filled],
               outputs=field_outputs, **progress_on(source_note)) \
        .then(**ctx.chip_refresh)
    origin.input(_on_origin, inputs=[kind, origin, intake_state],
                 outputs=[source, source_note, send.row], show_progress="hidden")
    # The receiver's answer, from the control's script: the file as the server holds it, then
    # a preview made before is compared with the form (its case file changed).
    send.view.click(_on_sent, inputs=[sent_state], outputs=[sent_state, send.view],
                    show_progress="hidden") \
        .then(_on_form_change, inputs=[preview_state, *form_fields],
              outputs=[preview_out, import_btn, import_note], show_progress="hidden")
    # Every writer of the shared selection (the Workspace select, a row of Workspaces, a
    # hand-off, the page's opening) changes the workspace the form imports into: what the
    # form offers follows it (IE-1), and a preview is then compared with the form as it is
    # (a step after it: compared beside it, the form's old checkpoint met the new listing).
    page.workspace.change(_on_form_workspace,
                          inputs=[page.data, page.workspace, kind, origin, intake_state, role_pick,
                                  label, filled, form_open],
                          outputs=field_outputs, show_progress="hidden",
                          trigger_mode="always_last") \
        .then(_on_form_change, inputs=[preview_state, *form_fields],
              outputs=[preview_out, import_btn, import_note], show_progress="hidden")
    picked(run)(_on_run, inputs=[run, models_state, checkpoint], outputs=[checkpoint],
                show_progress="hidden")
    preview_btn.click(_on_preview, inputs=[models_state, *form_fields],
                      outputs=[preview_state, preview_out, import_btn, import_note],
                      **progress_on(import_note),
                      concurrency_id=IMPORT_CONCURRENCY,
                      concurrency_limit=1) \
        .then(_on_form_change, inputs=[preview_state, *form_fields],
              outputs=[preview_out, import_btn, import_note], show_progress="hidden") \
        .then(**ctx.chip_refresh)
    # A preview is compared with the form as it is once it is drawn (the step above: a field
    # edited while Preview ran is said by ▲, E5), and again at each edit after it.
    gr.on([kind.change, origin.change, source.change, checkpoint.change, role_text.change,
           role_pick.change, policy.change, label.change],
          _on_form_change, inputs=[preview_state, *form_fields],
          outputs=[preview_out, import_btn, import_note], show_progress="hidden",
          trigger_mode="always_last")

    def _after_import(data, name, access, return_to, done, opened):
        """The read after an Import, in the Datasets selection group: the data read again,
        the new version chosen and its details drawn; the form closed (`_panels`, next)."""
        if not done:
            return [gr.update(), *[gr.update()] * len(outputs)]
        fresh = page.read()
        return [fresh, *draw(fresh, name, done.get("label"), access, return_to, done)]

    import_btn.click(_on_import, inputs=[preview_state, models_state, *form_fields],
                     outputs=[preview_state, import_note, imported, form_open, sent_state],
                     **progress_on(import_note),
                     concurrency_id=IMPORT_CONCURRENCY,
                     concurrency_limit=1) \
        .then(_after_import, inputs=[page.data, page.workspace, page.access, page.return_to,
                                     imported, form_open],
              outputs=[page.data, *outputs], show_progress="hidden",
              **page.selection) \
        .then(**panels).then(**ctx.chip_refresh)

    return EvaluationView(main=main, side=side, form=form, workspace_select=workspace_select,
                          version=version, form_open=form_open, test_button=test_btn,
                          outputs=outputs, draw=draw)


_PAGE = "#" + page_elem_id("datasets")

#: The view's style sheet (`src/webui/app.py`'s ``PAGE_CSS``), scoped to the Datasets page.
PAGE_CSS = f"""
{_PAGE} .shep-ds-evws {{ padding: var(--shep-space-2) var(--shep-inset) 0 !important; flex: none !important; justify-content: flex-start !important; }}
{_PAGE} .shep-ds-evws > .form {{ flex: 0 1 24rem !important; min-width: min(15rem, 100%) !important; }}
{_PAGE} .shep-ds-evws .block {{ padding-inline: 0 !important; margin-inline: 0 !important; }}
{_PAGE} #shep-ds-ev-line, {_PAGE} #shep-ds-ev-table {{ padding: 0 var(--shep-inset); }}
{_PAGE} #shep-ds-ev-line .shep-nb {{ padding-top: var(--shep-space-2); }}
{_PAGE} .shep-ds-evintro {{ margin: var(--shep-space-1) 0 0; max-width: var(--shep-measure); }}
{_PAGE} #shep-ds-ev-table .shep-tbl-wrap {{ margin: var(--shep-space-3) 0; }}
{_PAGE} #shep-ds-ev-table .shep-empty {{ margin: var(--shep-space-3) 0; }}
{_PAGE} .shep-ds-evtbl td {{ padding-top: 7px; padding-bottom: 7px; }}
{_PAGE} .shep-ds-done {{ margin: 0 0 var(--shep-space-2); }}
{r.version_units_css(_PAGE)}
{_PAGE} .shep-ds-preview {{ display: flex; flex-direction: column; gap: var(--shep-space-2); }}
{_PAGE} .shep-ds-preview .shep-kv {{ grid-template-columns: 11em minmax(0, 1fr); }}
{_PAGE} .shep-ds-preview p {{ margin: 0; }}
{_PAGE} .shep-ds-preview .shep-more p {{ margin: 4px 0 0; font-size: 14px; color: var(--shep-text-2); }}
{_PAGE} .shep-ds-stale {{ margin: 0; max-width: var(--shep-measure); }}
"""


__all__ = [
    "BACK_TO_TEST",
    "BINDING_FIELDS",
    "EvaluationHost",
    "EvaluationView",
    "FIELD_INFO",
    "IMPORT_APPLIED_MEANWHILE",
    "IMPORT_CONCURRENCY",
    "ImportForm",
    "OPEN_IN_TEST",
    "PAGE_CSS",
    "VIEW",
    "binding_changes",
    "bound_versions",
    "case_free",
    "create_evaluation_view",
    "details_html",
    "form_binding",
    "import_refusal",
    "import_state",
    "import_version",
    "open_state",
    "preview_html",
    "preview_summary",
    "preview_version",
    "resolved_inputs",
    "said",
    "test_hand_off",
    "test_state",
    "versions_table_html",
    "view_controls",
]
