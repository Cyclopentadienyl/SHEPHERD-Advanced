"""
Research › Prepare › Datasets › Workspaces: New workspace…, and the build it starts
==================================================================================
The Datasets round (`docs/working/datasets-pipeline/INTERFACE_SPEC.md` §2.8, §2.10,
§4.4, §5.6; the CP0 mockups B1-B5). Build is no fourth view: it is the Workspaces
view's **New workspace…**, in its list's footer, which opens the build form in the
details' place (no third panel, no drawer over the list), and the build it starts is
drawn there too, as its stages. What the details' place shows is the view's one
``place``: the selected workspace (``details``), the form (``form``), or the latest
build (``job``).

**The form** (B1, B2) names the new workspace; a ready file of each of the four source
roles, one select a role, each option the file's declared version and its 12-hex digest
("2026-11-03 · 4f1c2e9a07bd", its value the full digest), the one ready file of a role
chosen for the reader and none of several ("2 files are ready: choose one. A build never
picks for you."); and the samples, under one line saying the shared rules check them.
**One function decides every problem known before the build starts**
(`workspace_builds.check_build_form`, A14): its words stand under the field they are
about once the reader has changed that field, and the first problem's need stands
beside the dimmed **Build workspace** ("Choose a MONDO file first."). A field the reader
has not touched yet says no problem in red: a fresh form is not a page of errors.

**Build workspace** submits the form exactly as drawn: the chosen digests, by role, the
name and the numbers (`workspace_builds.start_build`, which checks the same way again,
resolves each digest in the source store and starts the runner's data job). A refusal's
words stand beside the button, and every field's problem under its field.

**The build, drawn where it runs** (B3): the build lane's progress stages (`STAGES`,
from the child's progress file: checked, loaded, read, built, written, checked,
published), done ●, the current one's spinner, the rest plain; that it runs on the
server; and what it was started from (the job's own record: name, time, each role's
version and digest, the samples). **Cancel build** names what it removes and carries
the exact id of the job drawn (`TrainingManager.cancel_job`). Every opening of the
page, switch of view and tick reads the runner's latest build again
(`TrainingManager.last_job`): a refresh, another page and back or a restart reattach
to the same job id (A08). While the view is shown the shell's fast timer asks whether
the data slot or the build moved (`sources_view.data_job_poll`) and hands a change to
one redraw in the Datasets selection group. A redraw draws the build's panel only while its
place is the form or the build; which panel the details' place shows, and the line beside
New workspace…, the page draws in one step from the latest place
(`datasets_page.column_updates`; the checkpoint B review's B1, 2026-12-15).

**How a build ends:**

- **failed** (B4): "✕ Not built: <the reason's first sentence>", then that nothing was
  published and that the form keeps its values, the long reason, the stage it reached
  and the job behind "Details ›" (`renderers.job_state_html`); the form refilled from
  the job's record (`BuildForm.from_inputs`) once, and **Build again**;
- **cancelled**, and **interrupted** before its publish: the same, with a grey lead;
- **done**, and interrupted after its publish (complete, §4.4): this tab's own build,
  or one this tab was watching, selects its new workspace in the list, whose details
  open with "● New: your build published it." (`NEW_LINE`, B5); the primary stays
  "Use for training ›", which selects it in this tab's run bar only: nothing on the
  server, served model included, changes (A19).

An ended build that did not publish comes back in the details' place when the page
opens on the day it ended, until the reader closes it (**Close**); a running build
always does. A workspace chosen in the list while a build runs shows its details, and
the line beside the dimmed New workspace… then offers "Show it ›".

**While a data job runs, only what waits on the data slot dims** (A09): New
workspace… and Build workspace, each beside its need ("A source download is
running."); the list, the details and Close stay usable. A folder that is not set dims
New workspace… beside its phrase ("Needs a workspaces folder", "Needs a source files
folder"; spec §2.10: a build needs both).

**D8.** Every handler that acts calls `operator_access(request)` first: New
workspace…, a field's check, Build and Cancel build. A read-only viewer sees a running
or ended build, every control locked with "Operator controls only" beside it, and no
form to fill. No server path is shown to anyone: the job's words name a folder by its
name (`workspaces.server_words`), and the record's paths are never drawn.

Module: src/webui/components/build_form.py
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import gradio as gr

from src.api.services import packages, workspace_builds
from src.api.services.training_manager import (
    INPUTS_WORKSPACES_ROOT,
    LAST_OUTPUT,
    is_unexpected_output_line,
    training_manager,
)
from src.config import server_settings, system_refusals
from src.config.kg_sources import SOURCE_ROLES
from src.webui.components import renderers as r
from src.webui.components import sources_view as sv
from src.webui.components.chips import gated
from src.webui.components.workspaces import path_roots, server_words, setting_notice
from src.webui.operator_access import operator_access
from src.webui.shell import page_elem_id, picked, plain_html
from src.webui.style import SAYS_NOTHING

#: The Workspaces view's value in the Datasets page's switch (`datasets_page.VIEWS`).
VIEW = "workspaces"
#: The runner's job type a Build starts (`workspace_builds.JOB_KIND`).
JOB_KIND = workspace_builds.JOB_KIND
#: What the Workspaces view's details' place shows: the selected workspace, the form, or
#: the latest build.
DETAILS, FORM, JOB = "details", "form", "job"
#: **The package panel's places** (`datasets_packages`, SPEC E.0: the details' one place): the
#: export form, the import form, and the latest package job. The build leaves them as they are
#: (`settle`); only a build running on an opening takes the place from them.
EXPORT_FORM, IMPORT_FORM, PACKAGE_JOB = "export", "import", "package"
PACKAGE_PLACES = (EXPORT_FORM, IMPORT_FORM, PACKAGE_JOB)
#: The runner's package job types, which hold the same data slot (A09).
PACKAGE_KINDS = (packages.EXPORT_KIND, packages.IMPORT_KIND)
#: The statuses of a build that holds the data slot, and of one that ended unpublished.
_BUSY = ("starting", "running", "stopping")
_UNBUILT = ("failed", "cancelled", "interrupted")

# ---------------------------------------------------------------------------
# Words (INTERFACE_SPEC §4.4; the CP0 mockups B1-B5)
# ---------------------------------------------------------------------------
NEW = "New workspace…"
FORM_TITLE = "New workspace"
FORM_SIDE = "from four source files"
JOB_TITLE = "Workspace build"
JOB_SIDE = "the latest build"
BUILD = "Build workspace"
BUILD_AGAIN = "Build again"
CANCEL_BUILD = "Cancel build"
CLOSE = "Close"
SHOW_BUILD = "Show it ›"
NAME_LABEL = "Name"
#: Under the name, on one line: its format (the service's rule, `workspace_builds.NAME_RULE`,
#: in short; a name it refuses is answered in its whole words) and what a build never does.
NAME_NOTE = "Lowercase letters, digits, “-”, “_” and “.”. Nothing is replaced."
SOURCES_TITLE = "Source files"
SAMPLES_TITLE = "Samples"
SAMPLES_NOTE = ("Checked by the same rules as the command line. How many the graph can hold "
                "is known once it is built.")
RUNNING_NOTE = ("It runs on the server: leaving or refreshing this page does not stop it. "
                "Nothing is listed until it is checked and published.")
CANCEL_NOTE = "Removes its unfinished files. Nothing is published."
BUILT_FROM = "Built from"
NOTHING_PUBLISHED = "Nothing was published."
KEEPS_VALUES = "The form keeps its values: change what the reason names, then build again."
KEEPS_VALUES_SHORT = "The form keeps its values."
#: The selected workspace's first line when this tab's build published it (B5).
NEW_LINE = "New: your build published it."
#: The need lines beside a dimmed New workspace… or Build (`renderers.need_words`).
BUILD_RUNNING = r.need_words("a workspace build is running")

#: **Releases in the form** (KG K01 commit 6, BACKLOG 123, 2026-12-21; the K01-K03 design,
#: revision 3, D1.8, D1.9, D1.12). Under a chosen file's select, its product, how its release
#: is known and how it was got (`chosen_facts_html`), the release itself being the option's
#: words: each basis in Sources' short words (`sources_view.SHORT_BASIS`).
BASIS_FACTS = {"declared": "release declared", "requested": "release asked",
               "read_now": "release read now", "none": "release not known",
               "refused": "release not known", "not_recorded": "release not recorded",
               "not_readable": "release not readable"}
#: **The HPO trio line** under the selects (D1.9): one release, an annotation file of another
#: release (a warning: a mixed trio is said, never refused), a part whose release is not known.
ONE_RELEASE = "One HPO release: {release}"
MADE_WITH = "The {part} were made with HPO {release}; the ontology is {ontology}"
NOT_KNOWN = "{name}: release not known"
#: A trio part whose receipts record two releases (K01 part 2, fix round 2, F5): a warning, as
#: under its select, never "release not known" (§6: summarising never demotes a warning).
DISAGREE = "{name}: receipts disagree, {releases}"
#: The trio's two annotation parts, as the warning names them.
TRIO_PARTS = (("phenotype_hpoa", "disease annotations"), ("genes_to_phenotype", "gene annotations"))
#: **Match the HPO release** (D1.9; operator only): each annotation select takes the one ready
#: file of the ontology's release; where there is none or several, how many, and no pick.
MATCH = "Match the HPO release"
MATCH_ID = "shep-ds-build-match"
MATCH_ACT = "match"
TRIO_ID = "shep-ds-build-trio"
MATCH_NONE = "No {name} file of HPO {release} is ready."
MATCH_MANY = "{n} {name} files of HPO {release} are ready: choose one."
#: A role with a ready file whose release read now the system refused (K01 part 2, fix round 1,
#: PI-5): no pick, and why (`_match_unread`).
MATCH_UNREAD = "No {name} file is picked: {what}."
#: **Build from these sources…** (D1.10; operator only), in a workspace's details: New
#: workspace with the four digests its dataset record names, while each is kept and ready to
#: build here; otherwise which are not, and why.
BUILD_FROM = "Build from these sources…"
BUILD_FROM_ID = "shep-ds-build-from"
BUILD_FROM_ACT = "build-from"
NOT_KEPT_FILES = "Not kept here: {files}. Get {it} again, or import its package."
NOT_READY_FILES = "Not ready to build here: {files}. Sources says why."
UNREAD_FILES = r.FOLDER_UNREAD + ": {files}."

#: **The build's stages, as the build lane reports them** (`workspace_build.build_workspace`
#: through its job's progress file): ``(stage, role, words)``, a stage with a role matched
#: by both. The two annotation files are one stage here, "Read the annotations".
STAGES: Tuple[Tuple[str, Optional[str], str], ...] = (
    ("checking", None, "Check the form"),
    ("loading", "mondo", "Load MONDO"),
    ("loading", "hpo", "Load HPO"),
    ("parsing", None, "Read the annotations"),
    ("building", None, "Build the graph"),
    ("writing", None, "Write the files"),
    ("verifying", None, "Check the workspace"),
    ("publishing", None, "Publish"),
)
#: The stage after the last (`job_progress.PUBLISHED`): every stage done.
PUBLISHED = "published"

#: The samples' fields: ``(BuildForm field, label, Gradio Number precision)``.
NUMBERS: Tuple[Tuple[str, str, Optional[int]], ...] = (
    ("num_train", "Train samples", 0),
    ("num_val", "Val samples", 0),
    ("val_disease_fraction", "Val fraction", None),
    ("sample_seed", "Sample seed", 0),
    ("feature_dim", "Feature size", 0),
)
#: The form's defaults: the service's own (`BuildForm`'s fields; the budgets have none).
DEFAULTS = workspace_builds.BuildForm(name="")
#: Every field of the form, in its order on the screen and in which a problem is named first.
FIELDS: Tuple[str, ...] = ("name", *SOURCE_ROLES, *(key for key, _label, _p in NUMBERS))
#: Each field's label, as a sentence names it.
LABELS: Dict[str, str] = {"name": NAME_LABEL, **r.SOURCE_ROLE_NAMES,
                          **{key: label for key, label, _p in NUMBERS}}
#: **How the build's words name each number here**: by its label, never the request's
#: parameter (`workspace_build.check_values`' names; a failed build's numbers are named
#: from its progress, `ended_html`). *T08 (2026-11-30, DS-9/D3): "Train samples: num_train
#: must be >= 0" under the field, and "✕ Not built: num_train=2400 cannot cover …".*
NUMBER_NAMES: Dict[str, str] = {key: label for key, label, _p in NUMBERS}

#: The element ids of the view's controls (R-WHY's ``data-for``).
NEW_ID = "shep-ds-new"
#: The list footer's other opener, **Import package…** (`datasets_packages`, SPEC E.1): a cause
#: dimming both is one line naming both (`new_state`).
IMPORT_ID = "shep-ds-import"
#: **The line a cause both openers share** (the owner's answer 1 (b), 2026-12-09): said once,
#: under both, in the list's footer; each opener's own line stands right after it (LR1's A7).
BOTH_NOTE_ID = "shep-ds-both-note"
BUILD_ID = "shep-ds-build"
CANCEL_ID = "shep-ds-build-cancel"
#: The hidden component the page's tick hands a change of the latest build over through, whose
#: ``.change`` runs the redraw: a component, not a ``gr.State``, since the answer to a
#: ``queue=False`` request dispatches no State's ``.change`` (`sources_view.HANDOFF_ID`).
HANDOFF_ID = "shep-ds-build-handoff"
CLOSE_ID = "shep-ds-build-close"
NAME_ID = "shep-ds-build-name"


def pick_id(role: str) -> str:
    return f"shep-ds-pick-{role}"


def number_id(key: str) -> str:
    return f"shep-ds-build-{key.replace('_', '-')}"


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def _roots(job: Optional[Mapping[str, Any]]) -> List[Tuple[str, str]]:
    """The server folders a build's words may name: the dashboard's, and the two its record
    names (the workspaces root it was started against and the source files folder)."""
    roots = list(path_roots())
    inputs = (job or {}).get("inputs") or {}
    for key, token in ((INPUTS_WORKSPACES_ROOT, "<workspaces>"), ("sources_dir", "<sources>")):
        if isinstance(inputs.get(key), str) and inputs[key]:
            roots.append((inputs[key], token))
    return sorted(roots, key=lambda pair: -len(pair[0]))


def read_job() -> Optional[Dict[str, Any]]:
    """**The runner's latest build** (`TrainingManager.last_job`: memory, else its newest
    record), its words without a server path; None before any. Read again at every
    drawing, so the browser holds no job (A08)."""
    job = training_manager.last_job(JOB_KIND)
    if job is None:
        return None
    job = dict(job)
    job["roots"] = _roots(job)
    return job


def read_source_files() -> tuple[list[dict[str, Any]], Any, dict[str, str]]:
    """**The source store's files**, as plain data (`server_lists.list_sources`: stats and
    receipts, nothing hashed), the source files folder's notice (None while it is
    usable: `workspaces.setting_notice`), and **each role whose files are not known**, with
    why, in the service's words without a server path (`workspaces.server_words`, the root
    as "<sources>", as Datasets › Sources says it): a role whose folder the system refused
    to list or check (`Listing.unread`), or every role while the store cannot be listed (its
    problem). The form's choices, and the details' Sources joined by digest
    (`datasets_page.read_datasets`). A file's problem is not shown on this view (its words
    are the Sources view's), so none is kept here, but for **a file whose own read the
    system refused** (`SourceItem.refused`: its receipt's read, its digest folder's
    listing or check, its file's check): its words as the store says them, without a server
    path, in its ``unread`` (None otherwise; N3 fix round 3, 2026-12-20: it read as a file
    not ready, "No … file is ready. Get one in Sources.", and "○ Unknown"). **Read again
    wherever the form is drawn from a fresh read** (`fresh_files`): a file kept while
    Datasets stays open is offered at once. *N3 fix round 2, N2 (2026-12-20):* the roles not
    known were dropped, so such a role read "No … file is ready. Get one in Sources." and
    its kept files "Not kept here"."""
    from src.api.services.server_lists import list_sources

    setting = server_settings.sources_directory()
    if not setting.available:
        return [], setting_notice(setting), {}
    listing = list_sources()
    # The folder as read here (`form_roots` reads the setting again).
    roots = sorted([*path_roots(), (str(setting.value), "<sources>")],
                   key=lambda pair: -len(pair[0]))
    files = []
    for item in listing.items:
        found = asdict(item)
        found["problem"] = bool(found.get("problem"))
        found["unread"] = server_words(item.problem, roots) if item.refused else None
        # Its facts apart from its steps (``steps``, the store's field; N3 fix round 7), for
        # a role whose several files say their steps once (`unread_words`).
        found["unread_facts"] = (server_words(system_refusals.facts_of(
            str(item.problem), item.steps), roots) if item.refused else None)
        files.append(found)
    unread = {role: server_words(words, roots) for role, words, _steps in listing.unread}
    if listing.problem and not listing.items:
        unread = {role: server_words(listing.problem, roots) for role in SOURCE_ROLES}
    return files, None, unread


def fresh_files(data: Mapping[str, Any]) -> Dict[str, Any]:
    """The page's data with the source store read again (`read_source_files`): what the
    build's drawing from a fresh read (an opening, a view chosen, a tick's hand-off, New
    workspace…) offers and writes back to the page. Read only at the page's opening (G2),
    files got while Datasets stayed open were offered by no select ("No MONDO file is
    ready.") until a reload (the fix stage's F5, 2026-11-29)."""
    files, notice, unread = read_source_files()
    for item in files:
        # A disease annotations file whose receipts record no release (every receipt from
        # before K01): its release read now from its head, once a fresh read (KG K01 commit 6,
        # D1.12: only where the trio is shown, never written; `file_facts`).
        if (item.get("role") == "phenotype_hpoa" and item.get("buildable")
                and not item.get("problem")
                and sv.file_release("phenotype_hpoa", item)["basis"] == "not_recorded"):
            item["read_now"] = read_now("phenotype_hpoa", item)
    return {**dict(data or {}), "source_files": files, "sources_notice": notice,
            "sources_unread": unread}


def read_now(role: str, item: Mapping[str, Any]) -> dict[str, Any]:
    """**A kept file's release read now** (`server_lists.source_release_now`: one bounded
    head read of a stored phenotype.hpoa; KG K01 commit 6, BACKLOG 123, 2026-12-21; D1.12),
    as plain data: ``release``, ``basis``, and for a read the system refused its class's
    words and step (``said``, ``step``); a file the store no longer resolves, the store's
    words without a server path (``words``)."""
    from src.api.services.server_lists import ServerListRefused, source_release_now

    try:
        return asdict(source_release_now(role, item.get("sha256")))
    except ServerListRefused as exc:
        return {"release": None, "basis": "not_readable", "refused": None, "said": None,
                "step": None, "words": server_words(exc.sentences(), form_roots())}


def file_facts(role: str, item: Mapping[str, Any]) -> dict[str, Any]:
    """**A ready file's release, as the form says it** (KG K01 commit 6; D1.8, D1.9, D1.12):
    Sources' reading of its receipts (`sources_view.file_release`: recorded, else read now
    from an older receipt's declared version, never written), and for a disease annotations
    file whose receipts record none its head read now (`read_now`, kept by the fresh read,
    `fresh_files`): basis ``read_now``, ``unreadable`` or ``none``, or ``refused`` (a read the
    system refused: "Not known", by its class's words, ``said`` and ``step``)."""
    facts = dict(sv.file_release(role, item))
    if role == "phenotype_hpoa" and facts["basis"] == "not_recorded":
        now = item.get("read_now")
        now = dict(now) if isinstance(now, Mapping) else read_now(role, item)
        basis = now.get("basis")
        facts.update(release=now.get("release"),
                     basis="refused" if basis == "not_readable" else basis,
                     said=now.get("said"), step=now.get("step"), words=now.get("words"))
    return facts


def form_roots() -> List[Tuple[str, str]]:
    """The server folders the service's words on a form may name: the dashboard's and the
    source files folder (a chosen file's refusal names it)."""
    roots = list(path_roots())
    setting = server_settings.sources_directory()
    if setting.available:
        roots.append((str(setting.value), "<sources>"))
    return sorted(roots, key=lambda pair: -len(pair[0]))


def ready_files(data: Mapping[str, Any], role: str) -> List[Dict[str, Any]]:
    """The store's files of `role` a build may use (checked as buildable, no problem),
    newest acquired first (`server_lists.list_sources`, read once per refresh)."""
    files = [f for f in data.get("source_files") or []
             if f.get("role") == role and f.get("buildable") and not f.get("problem")]

    def newest(item: Mapping[str, Any]) -> str:
        receipts = item.get("receipts") or ()
        return str(receipts[-1].get("acquired_at") or "") if receipts else ""
    return sorted(files, key=newest, reverse=True)


def unread_words(data: Mapping[str, Any], role: str) -> str | None:
    """**Why `role`'s files are not known now**, in the store's words without a server path,
    or None: its folder the system refused (`read_source_files`' roles; N3 fix round 2,
    N2), else the files of it whose own read the system refused (their ``unread``; N3 fix
    round 3, 2026-12-20), each said once, and each class's next step once after them all
    (`system_refusals.NEXT_STEP`). A role with a ready file is offered as ever: this is
    said where none is. **Each file's facts and steps are the store's** (its
    ``unread_facts`` and ``steps``, `SourceItem.steps`; N3 fix round 7, 2026-12-21): a
    file's last step had been found by the end of its words, so a file whose two receipts
    were refused by two classes kept its other step inside its facts, and the next file's
    step came again."""
    folder = (data.get("sources_unread") or {}).get(role)
    if folder:
        return str(folder)
    files = [f for f in data.get("source_files") or []
             if f.get("role") == role and f.get("unread")]
    if not files:
        return None
    if len(files) == 1:
        return str(files[0]["unread"])
    known = set(system_refusals.NEXT_STEP.values())
    said = list(dict.fromkeys(str(f.get("unread_facts") or f["unread"]) for f in files))
    after = list(dict.fromkeys(step for f in files for step in f.get("steps") or ()
                               if step in known))
    return " ".join(said + after)


def option_words(role: str, item: Mapping[str, Any]) -> str:
    """**A ready file's words in its role's select** (KG K01 commit 6, D1.8): its release
    when known (`file_facts`: recorded, or read now), "Receipts disagree" for two recorded
    releases, "Not known" for a release read now whose read the system refused (D1.12; K01
    part 2, fix round 1, PI-5: it read the version the file declares, another date), else as
    before, the version it declares (`renderers.release_words`) or "Not declared". How the
    release is known is said under the select once it is chosen
    (`chosen_facts_html`), never in the option, whose 12-hex must stay in view (the mockup:
    "2026-11-03 (read now) · 15e5afbbe9…" was cut in the select at the owner's window)."""
    facts = file_facts(role, item)
    if facts["basis"] == "disagree":
        return sv.RECEIPTS_DISAGREE
    if facts["release"]:
        return str(facts["release"])
    if facts["basis"] == "refused":
        # Its release read now, and the system refused the read: not known (D1.12), never the
        # version it declares, a date its release is not (K01 part 2, fix round 1, PI-5).
        return sv.NOT_KNOWN
    return r.release_words(item.get("declared_version")) or r.NOT_DECLARED


def pick_choices(data: Mapping[str, Any], role: str) -> List[Tuple[str, str]]:
    """A role's select: each ready file by its release (`option_words`; as before, by its
    declared version, where no release is known) and its 12-hex digest (one separator,
    `renderers.fit_options`), its value the full digest (a label never changes what is
    chosen)."""
    return r.fit_options([(option_words(role, f), r.short_hex(f.get("sha256")),
                           str(f.get("sha256"))) for f in ready_files(data, role)])


def chosen_file(data: Mapping[str, Any], values: Mapping[str, Any],
                role: str) -> dict[str, Any] | None:
    """The ready file of `role` the form has chosen, or None."""
    return next((f for f in ready_files(data, role) if f.get("sha256") == values.get(role)), None)


def chosen_facts_html(role: str, item: Mapping[str, Any]) -> str:
    """**The chosen file's facts, under its select** (KG K01 commit 6, D1.8; the skill's §8:
    a choice's details beside it, never in its option): the product its newest receipt
    recorded (none for a receipt from before K01), how its release is known (`BASIS_FACTS`;
    a declaration the rule cannot read as it is written; "▲ Receipts disagree" with their
    releases) and how it was got (`renderers.acquired_words`), one line of facts."""
    facts = file_facts(role, item)
    products = list(facts.get("products") or ())
    product = products[-1] if products else ""
    got = r.acquired_words(item.get("receipts")) or ""
    if facts["basis"] == "disagree":
        words, _kind = sv.release_words(facts)
        return (r.marked_line("warn", words)
                + f'<p class="shep-ds-sub2 shep-ds-pickfacts">{r.chain_html(product, got)}</p>')
    if facts["basis"] == "unreadable":
        basis = sv.NOT_A_RELEASE.format(declared=facts.get("declared") or "a version")
        basis = basis[:1].lower() + basis[1:]
    else:
        basis = BASIS_FACTS.get(str(facts["basis"]), BASIS_FACTS["none"])
    if not product:
        basis = basis[:1].upper() + basis[1:]
    return f'<p class="shep-ds-sub2 shep-ds-pickfacts">{r.chain_html(product, basis, got)}</p>'


def _release_tail(facts: Mapping[str, Any]) -> str:
    """A release with how it is known, where it is weaker than declared: "2026-09-01 (read
    now)", "2026-09-01 (asked)" (`sources_view.SHORT_BASIS`)."""
    tail = sv.SHORT_BASIS.get(str(facts.get("basis")), "")
    return f"{facts['release']} {tail}".strip()


def _not_known_line(name: str, facts: Mapping[str, Any], control: str | None = None) -> str:
    """A trio part whose release is not known, neutral; for a read the system refused, by its
    class's words and its step (N3's classes, D1.12), never the system's text. `control`: the
    dimmed Match the HPO release it says the cause of (the ontology's line). **A part whose
    receipts disagree** is a warning naming the two releases (`DISAGREE`), as the line under its
    select says it (K01 part 2, fix round 2, F5: it read "○ … release not known")."""
    if facts.get("basis") == "disagree":
        return r.marked_line("warn", DISAGREE.format(name=name, releases=" and ".join(
            f"release {x}" for x in facts.get("releases") or ())), control=control)
    words = NOT_KNOWN.format(name=name)
    if facts.get("said"):
        words += f" ({facts['said']}). {facts.get('step') or ''}".rstrip()
    elif facts.get("words"):
        words += f". {facts['words']}"
    return r.marked_line("neutral", words, control=control)


def trio_html(values: Mapping[str, Any], data: Mapping[str, Any], *,
              tie: str | None = None) -> str:
    """**The HPO trio line** under the selects (KG K01 commit 6, BACKLOG 123; the K01-K03
    design, D1.9), once the HPO file and an annotation file are chosen, from the releases
    the form knows (`file_facts`) and the verdict the build records
    (`artifacts.hpo_trio_verdict`, the one definition): "● One HPO release: 2026-09-01"; "▲
    The disease annotations were made with HPO 2026-08-01 (read now); the ontology is
    2026-09-01" for each part of another release (a mixed trio is said, never refused);
    "○ Gene annotations: release not known" for each part whose release is not known, a read
    the system refused said by its class; "▲ Gene annotations: receipts disagree, release
    2026-06-01 and release 2026-08-01" for a part whose receipts record two (K01 part 2, fix
    round 2, F5). A value read now says so, "(read now)". `tie`: the
    control the ontology's "release not known" line is the cause of (Match the HPO release,
    dimmed by it: said once, `match_html`)."""
    from src.kg.artifacts import hpo_trio_verdict

    ontology = chosen_file(data, values, "hpo")
    parts = [(role, words, item) for role, words in TRIO_PARTS
             if (item := chosen_file(data, values, role)) is not None]
    if ontology is None or not parts:
        return ""
    known = file_facts("hpo", ontology)
    if not known["release"]:
        return (f'<div class="shep-ds-trio">'
                f'{_not_known_line(r.SOURCE_ROLE_NAMES["hpo"], known, tie)}</div>')
    facts = {role: file_facts(role, item) for role, _words, item in parts}
    warn, plain = [], []
    for role, words, _item in parts:
        mine = facts[role]
        if not mine["release"]:
            (warn if mine.get("basis") == "disagree" else plain).append(
                _not_known_line(r.SOURCE_ROLE_NAMES[role], mine))
        elif mine["release"] != known["release"]:
            warn.append(r.marked_line("warn", MADE_WITH.format(
                part=words, release=_release_tail(mine), ontology=_release_tail(known))))
    verdict = hpo_trio_verdict(known["release"],
                               (facts.get("phenotype_hpoa") or {}).get("release"),
                               (facts.get("genes_to_phenotype") or {}).get("release"))
    ok = []
    if verdict == "same":
        read = any(f.get("basis") == "read_now" for f in (known, *facts.values()) if f["release"])
        ok.append(r.marked_line("ok", ONE_RELEASE.format(release=known["release"])
                                + (f" {sv.SHORT_BASIS['read_now']}" if read else "")))
    return f'<div class="shep-ds-trio">{"".join(warn + ok + plain)}</div>'


def match_values(values: Mapping[str, Any], data: Mapping[str, Any]
                 ) -> tuple[dict[str, Any], list[str], str]:
    """**Match the HPO release** (KG K01 commit 6; D1.9): each annotation select takes the
    one ready file of the chosen ontology's release (`file_facts`, a release read now among
    them); where there is none or several, the select is left as it is and the words say how
    many (no silent pick). Returns the values, the roles filled and the words ("" for
    none)."""
    out = dict(values)
    ontology = chosen_file(data, values, "hpo")
    release = file_facts("hpo", ontology)["release"] if ontology is not None else None
    if not release:
        return out, [], ""
    filled, said = [], []
    for role, _words in TRIO_PARTS:
        name = r.SOURCE_ROLE_NAMES[role]
        facts = [(f, file_facts(role, f)) for f in ready_files(data, role)]
        same = [f for f, known in facts if known["release"] == release]
        # A file whose release read the system refused may be of this release: no pick, and
        # why, by its class and step (K01 part 2, fix round 1, PI-5: the other was picked).
        unread = [(f, known) for f, known in facts if known["basis"] == "refused"]
        if unread:
            said.append(_match_unread(name, unread))
        elif len(same) == 1:
            out[role] = same[0]["sha256"]
            filled.append(role)
        elif not same:
            said.append(MATCH_NONE.format(name=name, release=release))
        else:
            said.append(MATCH_MANY.format(n=len(same), name=name, release=release))
    return out, filled, " ".join(said)


def _match_unread(name: str,
                  unread: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> str:
    """**Why Match picks no file of a role**: the ready files whose release read now the system
    refused (`file_facts`' ``refused``), each by its 12-hex with its class's words, then each
    class's next step once (N3's classes; K01 part 2, fix round 1, PI-5): "No Disease
    annotations file is picked: the release of f2bf58b7d587 is not known (permission to read it
    is denied). Ask the administrator to check the file's permissions, then try again."; for a
    file the store no longer resolves, the store's words."""
    groups: dict[str, list[str]] = {}
    for item, facts in unread:
        cause = f"({facts['said']})" if facts.get("said") else ""
        groups.setdefault(cause, []).append(r.short_hex(item.get("sha256")))

    def joined(names: Sequence[str]) -> str:
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

    many = len(unread) > 1
    if len(groups) == 1:
        [(cause, hexes)] = groups.items()
        what = (f"the release{'s' if many else ''} of {joined(hexes)} "
                f"{'are' if many else 'is'} not known{' ' + cause if cause else ''}")
    else:
        each = [f"{joined(hexes)} {cause}".strip() for cause, hexes in groups.items()]
        what = f"the releases of {joined(each)} are not known"
    after = list(dict.fromkeys(str(x) for _item, facts in unread
                               for x in (facts.get("step"), facts.get("words")) if x))
    return " ".join([MATCH_UNREAD.format(name=name, what=what), *after])


def match_html(values: Mapping[str, Any], data: Mapping[str, Any], access: Mapping[str, Any],
               matched: str | None) -> str:
    """**Match the HPO release, a line under the trio's** (KG K01 commit 6, D1.9; operator
    only), a link-styled button (``data-act="match"``, the trio's click event, `SHOW_JS`): for
    a request D8 refuses, locked with D8's phrase beside it; dimmed with its need under it
    while no HPO file of a known release is chosen; else usable, with what the last Match
    left unpicked under it (`match_values`' words). A line, not a bar of its own: the form
    keeps to its body at the owner's window (the first look at the change: a button's row
    ran its last line under the edge)."""
    def button(usable: bool, *, lock: bool = False) -> str:
        words = gated(MATCH, not lock)["value"]
        return (f'<button type="button" class="shep-link" data-act="{MATCH_ACT}" id="{MATCH_ID}"'
                f'{"" if usable else " disabled"}>{r.e(words)}</button>')

    if not access.get("allowed"):
        return (f'<p class="shep-ds-matchline">{button(False, lock=True)} '
                f'{r.reason_phrase("d8", control=MATCH_ID)}</p>')
    ontology = chosen_file(data, values, "hpo")
    if ontology is None:
        need = r.need_words("choose an HPO file first")
    elif not file_facts("hpo", ontology)["release"]:
        if any(chosen_file(data, values, role) is not None for role, _words in TRIO_PARTS):
            # The trio's "HPO: release not known" says it, tied to this (`trio_html`'s `tie`).
            return f'<p class="shep-ds-matchline">{button(False)}</p>'
        need = r.need_words("the HPO file's release is not known")
    else:
        return (f'<p class="shep-ds-matchline">{button(True)}</p>'
                + (r.marked_line("neutral", matched) if matched else ""))
    return (f'<p class="shep-ds-matchline">{button(False)}</p>'
            + r.marked_line("neutral", need, control=MATCH_ID))


def record_digests(row: Mapping[str, Any]) -> dict[str, str]:
    """The source files a workspace's dataset record names, by role (`workspaces
    .record_sources`, as the details' Sources group joins them); {} for a synthetic build
    or a record not verified."""
    entries = ((row or {}).get("facts") or {}).get("sources") or []
    return {str(x.get("role")): str(x.get("digest")) for x in entries
            if isinstance(x, Mapping) and x.get("role") in SOURCE_ROLES and r.is_digest(x.get("digest"))}


def build_from_html(data: Mapping[str, Any], row: Mapping[str, Any], *, allowed: bool) -> str:
    """**Build from these sources…** in a workspace's details (KG K01 commit 6, BACKLOG 123;
    the K01-K03 design, D1.10; operator only): New workspace with the four digests its
    dataset record names (`record_digests`), usable while each is a ready file here. For a
    request D8 refuses, locked with D8's phrase beside it; with no source files folder, its
    phrase; otherwise, dimmed, which files are not ready and why, each by its role and
    12-hex: not kept ("Not kept here: Gene annotations 64a4eda1bc53. Get it again, or
    import its package."), kept but not ready to build, or not readable (N3's "Cannot be
    read", whose class and step the group says after its table). "" for a workspace whose
    record names no four files."""
    digests = record_digests(row)
    if set(digests) != set(SOURCE_ROLES):
        return ""

    def button(usable: bool, *, lock: bool = False) -> str:
        words = gated(BUILD_FROM, not lock)["value"]
        return (f'<button type="button" class="shep-link" data-act="{BUILD_FROM_ACT}" '
                f'id="{BUILD_FROM_ID}"{"" if usable else " disabled"}>{r.e(words)}</button>')

    if not allowed:
        return (f'<p class="shep-ds-buildfrom">{button(False, lock=True)} '
                f'{r.reason_phrase("d8", control=BUILD_FROM_ID)}</p>')
    if data.get("sources_notice"):
        return (f'<p class="shep-ds-buildfrom">{button(False)}</p>'
                + r.phrase_line(data["sources_notice"], control=BUILD_FROM_ID))
    listed = {(f.get("role"), f.get("sha256")): f for f in data.get("source_files") or []}
    unread_roles = data.get("sources_unread") or {}
    causes: dict[str, list[str]] = {"unread": [], "kept": [], "ready": []}
    for role in SOURCE_ROLES:
        digest = digests[role]
        if any(f.get("sha256") == digest for f in ready_files(data, role)):
            continue
        name = r.SOURCE_ROLE_NAMES[role]
        named = f'{r.e(name)} {r.fingerprint_value(digest, what=f"{name} digest", copy=False)}'
        kept = listed.get((role, digest))
        if (kept is None and role in unread_roles) or (kept is not None and kept.get("unread")):
            causes["unread"].append(named)
        elif kept is None:
            causes["kept"].append(named)
        else:
            causes["ready"].append(named)
    if not any(causes.values()):
        return f'<p class="shep-ds-buildfrom">{button(True)}</p>'
    said = []
    if causes["unread"]:
        said.append(r.e(UNREAD_FILES).replace("{files}", ", ".join(causes["unread"])))
    if causes["kept"]:
        it = "it" if len(causes["kept"]) == 1 else "them"
        said.append(r.e(NOT_KEPT_FILES.replace("{it}", it)).replace(
            "{files}", ", ".join(causes["kept"])))
    if causes["ready"]:
        said.append(r.e(NOT_READY_FILES).replace("{files}", ", ".join(causes["ready"])))
    kind = "error" if causes["unread"] else "neutral"
    return (f'<p class="shep-ds-buildfrom">{button(False)}</p>'
            + r.marked_line(kind, " ".join(said), words_html=True, control=BUILD_FROM_ID))


def build_from_values(data: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:
    """**The form Build from these sources… opens** (D1.10: no new service, `BuildForm`
    takes the digests): no name, the service's defaults (`fresh_values`), and each role the
    digest the workspace's dataset record names while it is a ready file here (a file gone
    since the details were drawn is left unchosen: its select and Build's need say so)."""
    values = fresh_values(data)
    digests = record_digests(row)
    for role in SOURCE_ROLES:
        wanted = digests.get(role)
        ready = {f.get("sha256") for f in ready_files(data, role)}
        values[role] = wanted if wanted in ready else None
    return values


def fresh_values(data: Mapping[str, Any]) -> Dict[str, Any]:
    """A new form: no name, each role's one ready file chosen (none of several: a build
    never picks for the reader, §4.4), and the service's defaults (`DEFAULTS`)."""
    values: Dict[str, Any] = {"name": ""}
    for role in SOURCE_ROLES:
        ready = ready_files(data, role)
        values[role] = ready[0]["sha256"] if len(ready) == 1 else None
    values.update({key: getattr(DEFAULTS, key) for key, _label, _p in NUMBERS})
    return values


def recorded_values(job: Mapping[str, Any]) -> Dict[str, Any]:
    """The form a build job recorded (`BuildForm.from_inputs`: Build again after a refresh)."""
    form = workspace_builds.BuildForm.from_inputs((job or {}).get("inputs") or {})
    values: Dict[str, Any] = {"name": form.name}
    values.update({role: (form.sources or {}).get(role) for role in SOURCE_ROLES})
    values.update({key: getattr(form, key) for key, _label, _p in NUMBERS})
    return values


def _whole(value: Any) -> Any:
    """A Number field's value as the form keeps it: a whole float as its int (Gradio sends
    floats), anything else as given (the service's check names what is wrong)."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def form_of(values: Mapping[str, Any]) -> workspace_builds.BuildForm:
    """**The form as drawn**, as the service takes it: the name as typed, each chosen digest
    by its role (a role not chosen is left out), and the numbers."""
    numbers = {key: (float(values.get(key)) if precision is None and values.get(key) is not None
                     and not isinstance(values.get(key), bool)
                     else _whole(values.get(key)))
               for key, _label, precision in NUMBERS}
    sources = {role: str(values[role]) for role in SOURCE_ROLES if values.get(role)}
    return workspace_builds.BuildForm(name=str(values.get("name") or ""), sources=sources,
                                      **numbers)


def values_of(fields: Sequence[Any]) -> Dict[str, Any]:
    """The form's components' values, by field (`FIELDS`' order)."""
    return dict(zip(FIELDS, fields))


def problems_of(values: Mapping[str, Any], roots: Sequence[Tuple[str, str]]) -> Dict[str, str]:
    """**Every problem known before the build starts** (`check_build_form`, the one
    function, A14), each in the service's words without a server path, one message a
    sentence (`workspaces.server_words`)."""
    found = workspace_builds.check_build_form(form_of(values), names=NUMBER_NAMES)
    return {key: server_words(words, roots) for key, words in found.items()}


# ---------------------------------------------------------------------------
# The form's words
# ---------------------------------------------------------------------------
def _listed(data: Mapping[str, Any]) -> List[str]:
    return [str(row.get("name")) for row in data.get("rows") or []]


def name_note_html(values: Mapping[str, Any], problems: Mapping[str, str],
                   touched: Sequence[str], data: Mapping[str, Any]) -> str:
    """Under Name: its rule (`NAME_NOTE`), or once the reader typed a name the service
    refuses, why: a name the list beside it shows in the page's words (B2, "A workspace
    named demo exists. Choose a new name."), any other in the service's."""
    if "name" in problems and "name" in touched:
        name = str(values.get("name") or "")
        if name in _listed(data):
            return r.marked_line("error", f"A workspace named {name} exists. Choose a new name.")
        return r.marked_line("error", problems["name"])
    return f'<p class="shep-ds-sub2">{r.e(NAME_NOTE)}</p>'


def pick_note_html(role: str, values: Mapping[str, Any], problems: Mapping[str, str],
                   touched: Sequence[str], data: Mapping[str, Any]) -> str:
    """Under a role's select: that no file of it is ready (and where to get one), that
    several are and the reader chooses, or, once chosen, why the service refuses it. **A
    role whose files are not known** (`read_source_files`: its folder the system refused;
    N3 fix round 2, N2, 2026-12-20) says why with the administrator's step, never "No …
    file is ready. Get one in Sources.", where a Get of it is refused too. **The chosen file's
    facts** close it (`chosen_facts_html`: its product, how its release is known and how it
    was got; KG K01 commit 6, D1.8)."""
    name = r.SOURCE_ROLE_NAMES[role]
    ready = ready_files(data, role)
    # Its folder, or its files' own reads, the system refused (N2; fix round 3).
    unread = unread_words(data, role)
    if not ready and unread:
        return r.marked_line("error", unread)
    if not ready:
        return r.marked_line("neutral", f"No {name} file is ready. Get one in Sources.")
    # The chosen file's facts under its select (KG K01 commit 6, D1.8), after any problem.
    chosen = chosen_file(data, values, role)
    facts = chosen_facts_html(role, chosen) if chosen is not None else ""
    if role in problems and role in touched and values.get(role):
        return r.marked_line("error", problems[role]) + facts
    if len(ready) > 1 and not values.get(role):
        return (f'<p class="shep-ds-sub2">{len(ready)} files are ready: choose one. A build never '
                "picks for you.</p>")
    return facts


def samples_note_html(problems: Mapping[str, str], touched: Sequence[str]) -> str:
    """Under the samples: the one line on the shared rules, then each touched number's
    problem, which names it by its label (`NUMBER_NAMES`)."""
    lines = [r.marked_line("error", problems[key])
             for key, _label, _p in NUMBERS if key in problems and key in touched]
    return "".join(lines) + f'<p class="shep-ds-sub2">{r.e(SAMPLES_NOTE)}</p>'


def _need(key: str, values: Mapping[str, Any], data: Mapping[str, Any]) -> str:
    """The need of the first problem (`FIELDS`' order), led by what to do."""
    value = values.get(key)
    if key == "name":
        if not value:
            return r.need_words("name the workspace first")
        return r.need_words("choose a new name" if str(value) in _listed(data)
                            else "correct the name first")
    if key in SOURCE_ROLES:
        name = r.SOURCE_ROLE_NAMES[key]
        if ready_files(data, key):
            return r.need_words(f"choose a {name} file first")
        # Its files not known (N3 fix round 2, N2; fix round 3, a file's own read): its
        # note says why and who can act.
        if unread_words(data, key):
            return r.need_words(f"the {name} files cannot be read now")
        return r.need_words(f"get a {name} file in Sources first")
    if key in LABELS:
        what = LABELS[key].lower()
        return r.need_words(f"set the {what} first" if value is None
                            else f"correct the {what} first")
    return r.need_words("correct the form first")


def _slot_need(slot: Optional[Mapping[str, Any]]) -> str:
    """Why a build waits on the data slot (A09): the job that holds it, or the service
    stopping."""
    if slot.get("status") == "closed":
        return sv.SLOTS_CLOSED
    if slot.get("kind") == JOB_KIND:
        return BUILD_RUNNING
    return r.need_words(f"{slot.get('noun') or 'a data job'} is running")


def build_state(values: Mapping[str, Any], problems: Mapping[str, str],
                slot: Optional[Mapping[str, Any]], data: Mapping[str, Any],
                access: Mapping[str, Any]) -> Tuple[bool, str]:
    """**Whether Build can be pressed, and the line beside it**: D8's lock and phrase; a
    folder's phrase (R-WHY); the data slot's need (A09); the first problem's need; else
    usable, with nothing beside it."""
    if not access.get("allowed"):
        return False, r.phrase_line("d8", control=BUILD_ID, lock=True)
    for key, notice in ((workspace_builds.WORKSPACES_ROOT, data.get("notice")),
                        (workspace_builds.SOURCES_DIR, data.get("sources_notice"))):
        if key in problems and notice:
            return False, r.phrase_line(notice, control=BUILD_ID)
    if slot:
        return False, r.marked_line("neutral", _slot_need(slot), control=BUILD_ID)
    first = next((key for key in FIELDS if key in problems), None)
    if first is None:
        first = next((key for key in problems), None)
    if first is not None:
        return False, r.marked_line("neutral", _need(first, values, data), control=BUILD_ID)
    return True, ""


# ---------------------------------------------------------------------------
# The build, as its place draws it
# ---------------------------------------------------------------------------
def _stage_index(progress: Mapping[str, Any]) -> int:
    """Where the build is in `STAGES` (the stage after the last once published)."""
    stage, role = progress.get("stage"), progress.get("role")
    if stage == PUBLISHED:
        return len(STAGES)
    for index, (name, wanted, _words) in enumerate(STAGES):
        if stage == name and (wanted is None or wanted == role):
            return index
    return 0


def _progress(job: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    progress = (job or {}).get("progress")
    return progress if isinstance(progress, Mapping) else {}


def stage_words(job: Optional[Mapping[str, Any]]) -> str:
    """The stage a build reached, in `STAGES`' words."""
    index = _stage_index(_progress(job))
    return "Published" if index >= len(STAGES) else STAGES[index][2]


def stages_html(job: Mapping[str, Any]) -> str:
    """**The running build's stages** (B3), drawn by the data jobs' one stage list
    (`renderers.stage_list_html`, the package jobs' too): each done ●, the current one's
    spinner (or the stop square while it is cancelled), the rest plain on the marks' word
    edge."""
    index = _stage_index(_progress(job))
    current = "stopping" if job.get("status") == "stopping" else "running"
    return r.stage_list_html(
        [(words, "done" if place < index else current if place == index else "waiting")
         for place, (_stage, _role, words) in enumerate(STAGES)], label="Build stages")


def _started(stamp: Any) -> str:
    text = str(stamp or "")
    return text[:16].replace("T", " ") if len(text) >= 16 else r.NOT_RECORDED.lower()


def built_from_html(job: Mapping[str, Any], data: Mapping[str, Any]) -> str:
    """**What the build was started from** (the job's record, never the form as it is now):
    the name, when, each role's declared version and 12-hex digest (from the source
    store's receipt, by digest), and the samples."""
    values = recorded_values(job)
    store = {(f.get("role"), f.get("sha256")): f for f in data.get("source_files") or []}
    rows = [(NAME_LABEL, r.e(values["name"])), ("Started (UTC)", r.e(_started(job.get("started"))))]
    for role in SOURCE_ROLES:
        digest = values.get(role)
        kept = store.get((role, digest))
        version = r.source_version_html((kept or {}).get("declared_version"),
                                        known=bool((kept or {}).get("receipts")))
        rows.append((r.SOURCE_ROLE_NAMES[role],
                     f'{version} {r.fingerprint_value(digest, what=f"{role} digest", copy=False)}'))
    rows.append(("Samples (train / val)",
                 r.e(r.pair_text(values.get("num_train"), values.get("num_val")))))
    return (f'<h3 class="shep-ds-vt shep-ds-src-gt shep-ds-gt">{BUILT_FROM}</h3>'
            + r.summary_list(rows))


def running_html(job: Mapping[str, Any], data: Mapping[str, Any]) -> str:
    """The running build's place (B3): its stages, that it runs on the server, and what it
    was started from; a cancel under way said first."""
    stopping = (r.job_state_html("stopping", "Cancelling the build.")
                if job.get("status") == "stopping" else "")
    return (stopping + stages_html(job) + f'<p class="shep-ds-sub2">{r.e(RUNNING_NOTE)}</p>'
            + built_from_html(job, data))


#: A logging line the build's child prints (`logging.basicConfig`'s format).
_LOG_LINE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:,\d+)? - ")


def build_reason(message: Any) -> str:
    """**Why a build failed, in the build's own words**: the runner keeps the child's last
    output (`TrainingManager._failure_text`), and the build's last words there are its
    refusal (`BuildRefused`, the ontology selection's), after its log lines; else the runner's
    own first line ("Process exited with code 1"). **A traceback in that output** is one line
    in the tail (`training_manager.OutputTail`: the shared words, the job's id, the
    exception's type): a refusal the child printed after it is the reason alone, and with
    nothing after it that one line is (the planner, 2026-12-08: the tail's rule had made this
    the one line joined with the refusal). A record an older service kept is read by the same
    rule where the runner reads it back (`training_manager.stored_output`; until the recheck
    of the integration of LR2, RC-LEAK-2, this took a traceback's last line, its exception's
    text, as the reason)."""
    first, _sep, tail = str(message or "").partition(LAST_OUTPUT)
    block: List[str] = []
    for line in reversed(tail.splitlines()):
        text = line.strip()
        if not text or _LOG_LINE.match(text):
            if block:
                break
            continue
        block.append(text)
    block.reverse()
    said = [at for at, line in enumerate(block) if is_unexpected_output_line(line)]
    if said:
        block = block[said[-1] + 1:] or block[said[-1]:]
    return " ".join(block) or first.strip()


def _refused_reason(job: Mapping[str, Any]) -> Optional[str]:
    """**A build refused for its numbers, in this page's words**: the fields its refusal
    is about, which its child reports in its progress (``refused``: each with the words
    after its name), each named by its label (`NUMBER_NAMES`,
    `workspace_build.field_words`), then that nothing was written; None when the refusal
    was about no number (the child's own words are then the reason, `build_reason`)."""
    from src.kg.workspace_build import field_words

    refused = _progress(job).get("refused")
    if not isinstance(refused, Mapping) or not refused:
        return None
    fields = {str(key): str(words) for key, words in refused.items() if key in NUMBER_NAMES}
    if not fields:
        return None
    return " ".join(field_words(fields, NUMBER_NAMES).values()) + " Nothing was written."


def ended_html(job: Mapping[str, Any]) -> str:
    """**A build that ended without publishing** (B4; cancelled and interrupted as B4 with a
    grey lead): its state's lead, that nothing was published and that the form keeps its
    values, and, for a failure, its long reason, the stage it reached and its job behind
    "Details ›" (`renderers.job_state_html`)."""
    status = job.get("status")
    when = r.job_time(job.get("ended"))
    at = f" at {when}" if when else ""
    if status == "cancelled":
        return r.job_state_html(status, f"Cancelled{at}.",
                                then=f"{NOTHING_PUBLISHED} {KEEPS_VALUES_SHORT}")
    if status == "interrupted":
        return r.job_state_html(status, "Interrupted when the service stopped.",
                                then=f"{NOTHING_PUBLISHED} {KEEPS_VALUES_SHORT}")
    reason = _refused_reason(job) or server_words(build_reason(job.get("error_message")),
                                                 job.get("roots") or [])
    lead = f"Not built: {r.first_sentence(reason)[0].rstrip('.')}." if reason else "Not built."
    rows = [("Stage", r.e(stage_words(job))), ("Why", r.e(reason or r.UNKNOWN)),
            ("Job", r.token_html(job.get("job_id")))]
    return r.job_state_html("failed", lead, then=f"{NOTHING_PUBLISHED} {KEEPS_VALUES}",
                            rows=rows, keep=str(job.get("job_id") or ""))


def _busy(job: Optional[Mapping[str, Any]]) -> bool:
    return bool(job) and job.get("status") in _BUSY


def _published(job: Optional[Mapping[str, Any]]) -> bool:
    """Done: completed, or interrupted after its publish (complete, §4.4)."""
    return bool(job) and (job.get("status") == "completed"
                          or (job.get("status") == "interrupted" and bool(job.get("after_publish"))))


def _unbuilt(job: Optional[Mapping[str, Any]]) -> bool:
    return bool(job) and job.get("status") in _UNBUILT and not _published(job)


def settle(place: Any, job: Optional[Mapping[str, Any]], mine: Any, closed: Any, *,
           opening: bool) -> Tuple[str, Optional[str]]:
    """**What the details' place shows now, and a workspace this tab's build published**
    (its name, to select; None): a build that published while this tab started it or
    watched it gives way to its new workspace (B5); a running build is shown on an opening
    (A08) and kept while shown; one that ended unpublished stays while shown, and comes
    back on an opening the day it ended (or when this tab started it) until closed; the
    place shows the selected workspace otherwise. `opening`: the page opened or its view
    was chosen."""
    place = place if place in (DETAILS, FORM, JOB, *PACKAGE_PLACES) else DETAILS
    if place in PACKAGE_PLACES:
        # The package panel's place is its own (`datasets_packages.settle`): only a build
        # running when the page opens takes it (a data job holds the one slot, A09).
        return (JOB if opening and _busy(job) else place), None
    if job is None:
        return (DETAILS if place == JOB else place), None
    job_id = job.get("job_id")
    if _published(job) and job_id != closed and (place == JOB or job_id == mine):
        return DETAILS, recorded_values(job)["name"] or None
    if _busy(job):
        return (JOB if opening or place == JOB else place), None
    if _unbuilt(job) and job_id != closed:
        if place == JOB or (opening and place != FORM and (job_id == mine or r.ended_today(job))):
            return JOB, None
    return (DETAILS if place == JOB else place), None


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def head_html(title: str, side: str) -> str:
    return (f'<div class="shep-panel-hd"><h2>{r.e(title)}</h2><span class="shep-panel-right">'
            f"{r.e(side)}</span></div>")


def new_state(data: Mapping[str, Any], job: Optional[Mapping[str, Any]],
              slot: Optional[Mapping[str, Any]], place: str,
              access: Mapping[str, Any]) -> Tuple[Dict[str, Any], str]:
    """New workspace… and its line (`new_lines` says where the line stands)."""
    update, line, _shared = new_lines(data, job, slot, place, access)
    return update, line


def new_lines(data: Mapping[str, Any], job: Optional[Mapping[str, Any]],
              slot: Optional[Mapping[str, Any]], place: str,
              access: Mapping[str, Any]) -> Tuple[Dict[str, Any], str, bool]:
    """**New workspace…** in the list's footer (the gated-button rule) and the line beside
    it: D8's lock and phrase; a folder's phrase (a build needs both, §2.10); the data
    slot's need (A09), with "Show it ›" while a build or a package job runs and its place
    shows something else; nothing while it can be pressed. **A cause Import package… shares
    is one line naming both** (SPEC E.1, `IMPORT_ID`): D8 and the workspaces folder always,
    the data slot while no transfer folder's notice (`data["transfer_notice"]`) dims Import
    package… first; that line is this one, and Import package…'s own says nothing then
    (`datasets_packages.import_state`). The third value: whether the line names both, so it
    stands under both (`BOTH_NOTE_ID`), not right after New workspace…."""
    allowed = bool(access.get("allowed"))
    both = f"{NEW_ID} {IMPORT_ID}"
    if not allowed:
        return gated(NEW, False), r.phrase_line("d8", control=both, lock=True), True
    if data.get("notice"):
        return (gated(NEW, True, interactive=False), r.phrase_line(data["notice"], control=both),
                True)
    if data.get("sources_notice"):
        return (gated(NEW, True, interactive=False),
                r.phrase_line(data["sources_notice"], control=NEW_ID), False)
    if slot:
        own = bool(data.get("transfer_notice"))
        return gated(NEW, True, interactive=False), slot_line(
            slot, job, place, control=NEW_ID if own else both), not own
    return gated(NEW, True), "", False


def slot_line(slot: Mapping[str, Any], job: Optional[Mapping[str, Any]], place: Any, *,
              control: Optional[str] = None) -> str:
    """**The data slot's need line** (A09: "A package import is running."), closed by "Show
    it ›" where the job holding the slot is drawn in the details' place and that place shows
    something else: a build (``data-act="show"``) or a package job (``"show-package"``,
    `datasets_packages`). Marked ``shep-slot-line``: the empty list's next step gives way to
    it (`datasets_page.BUILD_NEXT`). `control`: the dimmed controls it says the need of, which
    it names (`renderers.marked_line`'s ``data-for``)."""
    show = ""
    if slot.get("kind") == JOB_KIND and _busy(job) and place != JOB:
        show = f'<button type="button" class="shep-link" data-act="show">{SHOW_BUILD}</button>'
    elif slot.get("kind") in PACKAGE_KINDS and place != PACKAGE_JOB:
        show = (f'<button type="button" class="shep-link" data-act="show-package">'
                f"{SHOW_BUILD}</button>")
    line = r.marked_line("neutral", _slot_need(slot), after=show, control=control)
    return f'<div class="shep-slot-line">{line}</div>'


class Drawn(NamedTuple):
    """What `draw` decided, kept for the acts that follow (`gr.State`): the job drawn
    (Cancel carries its id), whether Build may be pressed now, and the form's values as
    drawn (a field the reader changed since is touched)."""

    job_id: Optional[str]
    build: bool
    values: Dict[str, Any]


def draw(view: Any, data: Mapping[str, Any], job: Optional[Mapping[str, Any]],
         slot: Optional[Mapping[str, Any]], place: str, values: Mapping[str, Any],
         touched: Sequence[str], access: Mapping[str, Any], said: Optional[Mapping[str, Any]],
         *, fill: bool, matched: str | None = None) -> List[Any]:
    """**What the build's panel holds**, in `DRAWN`'s order, from the data read: its header
    and lead, the form (its fields written only when `fill`: a fresh form or a record's;
    otherwise only their choices and whether they can change), each field's note, the HPO
    trio line and Match the HPO release with its line (`trio_html`, `match_html`; `matched`:
    what the last Match left unpicked; KG K01 commit 6), Build, Cancel build, Close and the footer's line, and what was drawn (`Drawn`). Written only
    while the Workspaces view is shown and its place is the form or the build: an answer for
    another place leaves the panel as it is (an answer that arrives after the place changed
    must not clear what a newer one drew, the checkpoint B review's B1). Which panel shows
    and the list's footer (New workspace… and its lines, `new_lines`) are not this answer's:
    the page draws them in one step from the latest place (`datasets_page.column_updates`)."""
    data = data or {}
    access = access or {}
    allowed = bool(access.get("allowed"))
    running = place == JOB and _busy(job)
    ended = place == JOB and _unbuilt(job)
    form_shown = place == FORM or ended
    problems = problems_of(values, form_roots()) if form_shown else {}
    if running:
        head, lead = head_html(JOB_TITLE, JOB_SIDE), running_html(job, data)
    elif ended:
        head, lead = head_html(JOB_TITLE, JOB_SIDE), ended_html(job)
    else:
        head, lead = head_html(FORM_TITLE, FORM_SIDE), ""
    fields: List[Any] = []
    editable = allowed and form_shown
    for key in FIELDS:
        update: Dict[str, Any] = {"interactive": editable}
        if key in SOURCE_ROLES:
            update["choices"] = pick_choices(data, key)
        if fill:
            update["value"] = values.get(key)
        fields.append(gr.update(**update))
    usable, line = build_state(values, problems, slot, data, access)
    if said and said.get("words"):
        line = r.marked_line(said.get("kind") or "error", said["words"])
    if running:
        cancellable = job.get("status") in ("starting", "running")
        foot = (r.phrase_line("d8", control=CANCEL_ID, lock=True) if not allowed
                else (f'<span class="shep-note">{r.e(CANCEL_NOTE)}</span>' if cancellable else ""))
        if said and said.get("words"):
            foot = r.marked_line(said.get("kind") or "error", said["words"])
        cancel = {"visible": True, **gated(CANCEL_BUILD, allowed, interactive=cancellable)}
    else:
        foot = line if form_shown else ""
        cancel = {"visible": False}
    build_update = {"visible": form_shown,
                    **gated(BUILD_AGAIN if ended else BUILD, allowed, interactive=usable)}
    drawn = Drawn(job_id=(job or {}).get("job_id") if place == JOB else None,
                  build=bool(usable and form_shown), values=dict(values))
    if view != VIEW or place not in (FORM, JOB):
        return [gr.update()] * (DRAWN - 1) + [drawn._asdict()]
    return [
        head,
        lead,
        gr.update(visible=form_shown),
        *fields,
        name_note_html(values, problems, touched, data) if form_shown else "",
        *[pick_note_html(role, values, problems, touched, data) if form_shown else ""
          for role in SOURCE_ROLES],
        (trio_html(values, data, tie=MATCH_ID if allowed else None)
         + match_html(values, data, access, matched)) if form_shown else "",
        samples_note_html(problems, touched) if form_shown else "",
        gr.update(**build_update),
        gr.update(**cancel),
        gr.update(visible=form_shown),
        foot,
        drawn._asdict(),
    ]


#: How many components `draw` writes.
DRAWN = 3 + len(FIELDS) + 1 + len(SOURCE_ROLES) + 1 + 1 + 4 + 1


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------
def _event_data(evt: Any) -> Dict[str, Any]:
    raw = getattr(evt, "_data", None)
    return dict(raw) if isinstance(raw, Mapping) else {}


def _touched(drawn: Mapping[str, Any], values: Mapping[str, Any],
             touched: Sequence[str]) -> List[str]:
    """The fields the reader changed: those already touched, and each whose value differs
    from the one drawn."""
    before = (drawn or {}).get("values") or {}
    changed = [key for key in FIELDS if key in before and values.get(key) != before.get(key)]
    return sorted(set(touched or ()) | set(changed), key=FIELDS.index)


def _on_new(view: Any, data: Mapping[str, Any], access: Mapping[str, Any],
            request: gr.Request) -> List[Any]:
    """**New workspace…** (D8 first): a fresh form in the details' place (`fresh_values`)
    over the source store read now (`fresh_files`, written back to the page's data),
    nothing touched. Starts nothing."""
    decision = operator_access(request)
    if not decision.allowed:
        return [gr.update()] * (5 + DRAWN)
    data = fresh_files(data)
    values = fresh_values(data)
    return [FORM, [], None, None, *draw(view, data, read_job(), sv.data_slot(), FORM, values, [],
                                        access, None, fill=True), data]


def _on_build_from(view: Any, data: Mapping[str, Any], selected: Any, access: Mapping[str, Any],
                   evt: gr.EventData, request: gr.Request) -> list[Any]:
    """**Build from these sources…** in a workspace's details (KG K01 commit 6, BACKLOG 123;
    the K01-K03 design, D1.10; D8 first): New workspace over the source store read now
    (`fresh_files`), each role chosen as the selected workspace's dataset record names it
    (`build_from_values`), nothing touched. No new service: Build submits the form as any
    other (`BuildForm` takes the digests). Starts nothing; any other act of the details'
    clicks is not this one's."""
    if _event_data(evt).get("act") != BUILD_FROM_ACT:
        return [gr.update()] * (5 + DRAWN)
    decision = operator_access(request)
    if not decision.allowed:
        return [gr.update()] * (5 + DRAWN)
    data = fresh_files(data)
    row = next((x for x in data.get("rows") or [] if x.get("name") == selected), None)
    if row is None or not record_digests(row):
        return [gr.update()] * (5 + DRAWN)
    values = build_from_values(data, row)
    return [FORM, [], None, None, *draw(view, data, read_job(), sv.data_slot(), FORM, values, [],
                                        access, None, fill=True), data]


def _on_field(view: Any, data: Mapping[str, Any], place: Any, touched: Sequence[str],
              drawn: Mapping[str, Any], access: Mapping[str, Any], name: Any, mondo: Any,
              hpo: Any, phenotype_hpoa: Any, genes_to_phenotype: Any, num_train: Any,
              num_val: Any, val_disease_fraction: Any, sample_seed: Any, feature_dim: Any,
              request: gr.Request) -> List[Any]:
    """**A field changed** (D8 first): it is touched, and every field's note, Build and the
    line beside it are drawn again from the service's one check (A14). Reads only; starts
    nothing. The form's values come in `FIELDS`' order."""
    decision = operator_access(request)
    if not decision.allowed or place not in (FORM, JOB):
        return [gr.update()] * (3 + DRAWN)
    values = values_of([name, mondo, hpo, phenotype_hpoa, genes_to_phenotype, num_train,
                        num_val, val_disease_fraction, sample_seed, feature_dim])
    touched = _touched(drawn, values, touched)
    return [touched, None, None, *draw(view, data, read_job(), sv.data_slot(), place, values,
                                       touched, access, None, fill=False)]


def _on_match(view: Any, data: Mapping[str, Any], place: Any, touched: Sequence[str],
              access: Mapping[str, Any], name: Any, mondo: Any, hpo: Any, phenotype_hpoa: Any,
              genes_to_phenotype: Any, num_train: Any, num_val: Any, val_disease_fraction: Any,
              sample_seed: Any, feature_dim: Any, evt: gr.EventData,
              request: gr.Request) -> list[Any]:
    """**Match the HPO release** (KG K01 commit 6, D1.9; D8 first): the two annotation
    selects take the one ready file each of the chosen ontology's release, where there is
    exactly one (`match_values`); the words beside it say how many where not, the trio line
    and every note drawn again (the selects written: the page's own write is no pick, so this
    draws). Reads only; starts nothing. Any other act of the trio's clicks is not this one's."""
    if _event_data(evt).get("act") != MATCH_ACT:
        return [gr.update()] * (2 + DRAWN)
    decision = operator_access(request)
    if not decision.allowed or place not in (FORM, JOB):
        return [gr.update()] * (2 + DRAWN)
    values = values_of([name, mondo, hpo, phenotype_hpoa, genes_to_phenotype, num_train,
                        num_val, val_disease_fraction, sample_seed, feature_dim])
    values, filled, words = match_values(values, data)
    touched = sorted(set(touched or ()) | set(filled), key=FIELDS.index)
    return [touched, words or None,
            *draw(view, data, read_job(), sv.data_slot(), place, values, touched, access, None,
                  fill=True, matched=words or None)]


def _on_build(drawn: Mapping[str, Any], name: Any, mondo: Any, hpo: Any, phenotype_hpoa: Any,
              genes_to_phenotype: Any, num_train: Any, num_val: Any, val_disease_fraction: Any,
              sample_seed: Any, feature_dim: Any, request: gr.Request) -> List[Any]:
    """**Build workspace** or **Build again** (D8 first): the form exactly as the screen
    holds it (`form_of`: the chosen digests by role, the name, the numbers; in `FIELDS`'
    order) to `workspace_builds.start_build`. Started, this tab owns the job (``mine``)
    and the place shows it; refused, the service's words beside Build and every field's
    problem under it."""
    fields = [name, mondo, hpo, phenotype_hpoa, genes_to_phenotype, num_train, num_val,
              val_disease_fraction, sample_seed, feature_dim]
    decision = operator_access(request)
    if not decision.allowed:
        return [gr.update(), gr.update(), gr.update(), {"kind": "error", "words": decision.refusal}]
    if not (drawn or {}).get("build"):
        return [gr.update(), gr.update(), gr.update(), None]
    result = workspace_builds.start_build(form_of(values_of(fields)), names=NUMBER_NAMES)
    if not result.get("success"):
        words = server_words(result.get("error") or "Nothing was started.", form_roots())
        return [gr.update(), gr.update(), list(FIELDS), {"kind": "error", "words": words}]
    return [JOB, result.get("job_id"), [], None]


def _cancelling(drawn: Mapping[str, Any]) -> Any:
    """Cancel pressed: dimmed at once while the stop runs (reads nothing)."""
    return gr.update(interactive=False)


def _on_cancel(drawn: Mapping[str, Any], request: gr.Request) -> Any:
    """**Cancel build** (D8 first): exactly the job the screen drew (`Drawn.job_id`, A08),
    never "whatever runs now" (`TrainingManager.cancel_job`, which waits for its end);
    refused, the runner's words beside it."""
    decision = operator_access(request)
    if not decision.allowed:
        return {"kind": "error", "words": decision.refusal}
    job_id = (drawn or {}).get("job_id")
    if not job_id:
        return None
    result = training_manager.cancel_job(job_id)
    if result.get("success"):
        return None
    return {"kind": "error", "words": server_words(result.get("error") or "Nothing was cancelled.",
                                                  path_roots())}


def _on_close(drawn: Mapping[str, Any], closed: Any) -> List[Any]:
    """**Close**: the selected workspace's details again; a build that ended unpublished is
    closed for this tab (an opening does not bring it back). Navigation only."""
    return [DETAILS, (drawn or {}).get("job_id") or closed, None]


def _on_show(evt: gr.EventData) -> Any:
    """**Show it ›** beside the dimmed New workspace… while a build runs: the build in the
    details' place again. Navigation only."""
    return JOB if _event_data(evt).get("act") == "show" else gr.update()


# ---------------------------------------------------------------------------
# The view's components
# ---------------------------------------------------------------------------
class BuildHost(NamedTuple):
    """What the Datasets page gives the build: D8's answer for the session, the view switch,
    the page's data (`datasets_page.read_datasets`), the keyword arguments of the page's
    one selection group, and New workspace…, its own line and the line of a cause it shares
    with Import package… in the list's footer (the page draws them and which panel shows,
    `datasets_page.column_updates`; the build opens its form and offers its job from them), and
    the details' Build from these sources… (KG K01 commit 6) with the workspace selected."""

    access: Any
    view: Any
    data: Any
    selection: Dict[str, Any]
    new_button: Any
    new_note: Any
    both_note: Any
    #: The details' HTML, whose Build from these sources… opens the form (KG K01 commit 6), and
    #: the workspace it shows (the page's selection).
    details: Any = None
    selected: Any = None


class BuildView(NamedTuple):
    """The build as the Datasets page shows it: its panel, the place (`gr.State`), the
    workspace a build of this tab published (`gr.State`: ``{"name", "at"}``, which the page
    selects), and the events that draw it from a fresh read (`refresh` on an opening or a
    view chosen, `redraw` otherwise: keyword arguments for ``.then``)."""

    panel: Any
    place: Any
    built: Any
    refresh: Dict[str, Any]
    redraw: Dict[str, Any]
    seen: Any
    handoff: Any


def create_build_view(ctx: Any, host: BuildHost) -> BuildView:
    """Build the build's panel inside the Datasets page's row, after the details panel whose
    place it takes, wire its events, and return what the page switches (`BuildView`)."""
    place = gr.State(DETAILS)
    mine = gr.State(None)
    closed = gr.State(None)
    touched = gr.State([])
    said = gr.State(None)
    drawn = gr.State({})
    seen = gr.State(None)
    built = gr.State(None)
    # What the last Match the HPO release left unpicked (KG K01 commit 6), until a field changes.
    matched = gr.State(None)

    with gr.Column(visible=False, elem_classes=["shep-panel", "shep-sized", "shep-ds-details-panel"],
                   elem_id="shep-ds-build-panel") as panel:
        # The tick's hand-off (`HANDOFF_ID`): a hidden component, never drawn.
        handoff = gr.JSON(value=None, visible=False, elem_id=HANDOFF_ID)
        head = plain_html(head_html(FORM_TITLE, FORM_SIDE), elem_id="shep-ds-build-hd")
        with gr.Column(elem_classes=["shep-ds-scroll", "shep-ds-form"], elem_id="shep-ds-build-body"):
            lead = plain_html("", elem_id="shep-ds-build-lead")
            with gr.Column(elem_classes=["shep-ds-buildform"], elem_id="shep-ds-build-fields") as box:
                name = gr.Textbox(label=NAME_LABEL, max_lines=1, elem_id=NAME_ID,
                                  elem_classes=["shep-w-name"])
                name_note = plain_html("", elem_id="shep-ds-build-name-note")
                plain_html(f'<h3 class="shep-ds-vt shep-ds-src-gt shep-ds-gt">{SOURCES_TITLE}</h3>',
                           elem_id="shep-ds-build-sources-title", elem_classes=[sv.GROUP_TITLE])
                picks, pick_notes = [], []
                with gr.Row(elem_classes=["shep-ds-picks"]):
                    for role in SOURCE_ROLES:
                        with gr.Column(min_width=0, elem_classes=["shep-ds-pick"]):
                            picks.append(gr.Dropdown(label=r.SOURCE_ROLE_NAMES[role], choices=[],
                                                     value=None, elem_id=pick_id(role)))
                            pick_notes.append(plain_html("", elem_id=f"{pick_id(role)}-note"))
                # The HPO trio line, and Match the HPO release under it (KG K01 commit 6,
                # D1.9): its click is this block's click event (`SHOW_JS`).
                trio_note = plain_html("", elem_id=TRIO_ID, js_on_load=SHOW_JS)
                plain_html(f'<h3 class="shep-ds-vt shep-ds-src-gt shep-ds-gt">{SAMPLES_TITLE}</h3>',
                           elem_id="shep-ds-build-samples-title", elem_classes=[sv.GROUP_TITLE])
                numbers = []
                with gr.Row(elem_classes=["shep-ds-nums"]):
                    for key, label, precision in NUMBERS:
                        numbers.append(gr.Number(label=label, value=getattr(DEFAULTS, key),
                                                 precision=precision, elem_id=number_id(key),
                                                 elem_classes=["shep-w-num"]))
                samples_note = plain_html("", elem_id="shep-ds-build-samples-note")
        # The shared action foot (PLAN's DR-8): Build or Cancel and its words one group, Close,
        # navigation only, a group of its own after it.
        with gr.Row(elem_classes=["shep-panel-ft", "shep-bar"]):
            with gr.Row(elem_classes=["shep-grp"]):
                build = gr.Button(BUILD, variant="primary", interactive=False, elem_id=BUILD_ID,
                                  scale=0)
                cancel = gr.Button(CANCEL_BUILD, variant="secondary", visible=False,
                                   elem_id=CANCEL_ID, scale=0)
                foot = plain_html("", elem_id="shep-ds-build-note", elem_classes=["shep-beside"])
            with gr.Row(elem_classes=["shep-grp"]):
                close = gr.Button(CLOSE, variant="secondary", elem_id=CLOSE_ID, scale=0)

    fields = [name, *picks, *numbers]
    drawn_outputs = [head, lead, box, *fields, name_note, *pick_notes, trio_note, samples_note,
                     build, cancel, close, foot, drawn]
    assert len(drawn_outputs) == DRAWN

    def _redraw(view, data, place_, mine_, closed_, touched_, access, said_, drawn_, matched_,
                *values, opening=False):
        """The view drawn from a fresh read of the latest build and the data slot (an opening,
        a switch to it, a tick's hand-off, the read after an act), in the Datasets selection
        group; nothing while another view is shown. A build that published gives way to its
        workspace (`built`); a build that ended unpublished, shown for the first time, fills
        the form from its record once."""
        if view != VIEW:
            return [gr.update()] * (6 + DRAWN)
        data = fresh_files(data)
        job = read_job()
        slot = sv.data_slot()
        new_place, published = settle(place_, job, mine_, closed_, opening=opening)
        current = values_of(values)
        fill = False
        if new_place == JOB and _unbuilt(job) and (drawn_ or {}).get("job_id") != job.get("job_id"):
            current, fill, touched_ = recorded_values(job), True, list(FIELDS)
        done = ({"name": published, "at": time.monotonic_ns()} if published else gr.update())
        closed_ = job.get("job_id") if published else closed_
        return [new_place, closed_, touched_, signature(job, slot), done,
                *draw(view, data, job, slot, new_place, current, touched_, access, said_,
                      fill=fill, matched=None if fill else matched_), data]

    def _opening(*args):
        return _redraw(*args, opening=True)

    redraw_inputs = [host.view, host.data, place, mine, closed, touched, host.access, said, drawn,
                     matched, *fields]
    # The page's data last: the source store as this drawing read it (`fresh_files`).
    redraw_outputs = [place, closed, touched, seen, built, *drawn_outputs, host.data]
    refresh = {"fn": _opening, "inputs": redraw_inputs, "outputs": redraw_outputs,
               "show_progress": "hidden", **host.selection}
    redraw = {"fn": _redraw, "inputs": redraw_inputs, "outputs": redraw_outputs,
              "show_progress": "hidden", **host.selection}

    host.new_button.click(_on_new, inputs=[host.view, host.data, host.access],
                          outputs=[place, touched, said, matched, *drawn_outputs, host.data],
                          show_progress="hidden",
                          **host.selection).then(**ctx.chip_refresh)
    if host.details is not None:
        # Build from these sources… in the details (KG K01 commit 6, D1.10): its click is the
        # details' click event (`SHOW_JS`), each act answered by its own listener; the focus,
        # whose button the form's place takes, goes to the form's first field.
        host.details.click(_on_build_from, inputs=[host.view, host.data, host.selected,
                                                   host.access],
                           outputs=[place, touched, said, matched, *drawn_outputs, host.data],
                           show_progress="hidden", **host.selection) \
            .then(None, js=FOCUS_FORM_JS, queue=False).then(**ctx.chip_refresh)
    trio_note.click(_on_match, inputs=[host.view, host.data, place, touched, host.access, *fields],
                    outputs=[touched, matched, *drawn_outputs], show_progress="hidden",
                    **host.selection).then(None, js=FOCUS_MATCH_JS, queue=False)
    field_inputs = [host.view, host.data, place, touched, drawn, host.access, *fields]
    field_outputs = [touched, said, matched, *drawn_outputs]
    for field in fields:
        listen = (picked(field) if isinstance(field, gr.Dropdown) else field.input)
        listen(_on_field, inputs=field_inputs, outputs=field_outputs, show_progress="hidden",
               trigger_mode="always_last", **host.selection)
    # Build and its Cancel write States only: their progress is drawn on no component
    # (``show_progress_on=[]``, the shell's page contract); the job line shows the job.
    build.click(_on_build, inputs=[drawn, *fields], outputs=[place, mine, touched, said],
                show_progress="minimal", show_progress_on=[],
                concurrency_id=sv.ACT_CONCURRENCY, concurrency_limit=1) \
        .then(**redraw).then(**ctx.chip_refresh)
    cancel.click(_cancelling, inputs=[drawn], outputs=[cancel], show_progress="hidden",
                 queue=False) \
        .then(_on_cancel, inputs=[drawn], outputs=[said], show_progress="minimal",
              show_progress_on=[], concurrency_id=sv.ACT_CONCURRENCY, concurrency_limit=1) \
        .then(**redraw).then(**ctx.chip_refresh)
    close.click(_on_close, inputs=[drawn, closed], outputs=[place, closed, said],
                show_progress="hidden", **host.selection).then(**redraw)
    for note in (host.new_note, host.both_note):
        note.click(_on_show, outputs=[place], show_progress="hidden",
                   **host.selection).then(**redraw)
    # The tick is the page's one for its data views (`sources_view.data_job_poll`): it
    # writes `seen` and `handoff`.
    handoff.change(**redraw)
    return BuildView(panel=panel, place=place, built=built, refresh=refresh, redraw=redraw,
                     seen=seen, handoff=handoff)


#: The poll's comparison (`sources_view.signature`: the slot, the job's id, status and stage).
signature = sv.signature

#: After Build from these sources… opened the form (its button gone with the details): the focus,
#: left on nothing, goes to the form's Name field.
FOCUS_FORM_JS = r"""() => {
  // The panel is shown by the page's one step for the place (`datasets_page.column_updates`),
  // which may answer after this event: wait for it, a few seconds at most.
  let tries = 0;
  const go = () => {
    const name = document.querySelector('#shep-ds-build-name input');
    const panel = document.getElementById('shep-ds-build-panel');
    if (name && panel && panel.getClientRects().length) {
      if (!document.activeElement || document.activeElement === document.body) { name.focus(); }
      return;
    }
    if (++tries < 60) { setTimeout(go, 50); }
  };
  go();
}"""

#: After Match the HPO release drew the trio's lines again (its button drawn anew): the focus, left
#: on nothing, goes back to it.
FOCUS_MATCH_JS = r"""() => {
  const match = document.getElementById('shep-ds-build-match');
  if (match && match.getClientRects().length && (!document.activeElement
      || document.activeElement === document.body)) { match.focus(); }
}"""

#: "Show it ›" in the line beside New workspace… becomes that line's click event.
SHOW_JS = r"""
element.addEventListener('click', function (e) {
  var b = e.target.closest ? e.target.closest('button[data-act]') : null;
  if (b && !b.disabled) { trigger('click', {act: b.getAttribute('data-act')}); }
});
"""


_PAGE = "#" + page_elem_id("datasets")

#: The build's style sheet (`datasets_page.PAGE_CSS` appends it): the CP0 mockups' proposed
#: sheet (`docs/working/datasets-pipeline/mockups/src/mockup.css`), the build's part. Tokens
#: only, no new colour.
PAGE_CSS = f"""
/* The build's stages (`renderers.stage_list_html`, the shared sheet's ``.shep-ds-stages``), then
   that it runs on the server, a group apart. */
{_PAGE} #shep-ds-build-lead .shep-ds-stages + .shep-ds-sub2 {{ margin-top: var(--shep-space-2); }}
{_PAGE} #shep-ds-build-lead .shep-ds-job {{ margin: 0 0 var(--shep-space-2); }}
/* The form's fields: a column of blocks on the panel's one content edge, the pick and the
   number rows wrapping whole fields (R-WIDTH), each field's note under its control. */
{_PAGE} .shep-ds-buildform {{ gap: var(--shep-space-2) !important; }}
{_PAGE} .shep-ds-buildform > * {{ flex: none !important; }}
{_PAGE} .shep-ds-buildform .block {{ margin-inline: 0 !important; }}
{_PAGE} .shep-ds-buildform .block.padded {{ padding-inline: 0 !important; }}
{_PAGE} .shep-ds-buildform > .block.shep-w-name {{ max-width: 20rem; }}
{_PAGE} .shep-ds-buildform > .row {{
  gap: var(--shep-space-2) var(--shep-space-4) !important; flex-wrap: wrap !important;
  justify-content: flex-start !important;
}}
{_PAGE} .shep-ds-picks > .column.shep-ds-pick {{
  flex: 1 1 15rem !important; min-width: min(15rem, 100%) !important; gap: var(--shep-space-1) !important;
}}
{_PAGE} .shep-ds-nums > .form {{
  flex: 1 1 100% !important; flex-wrap: wrap !important; gap: var(--shep-space-2) !important;
}}
/* A number's width (R-WIDTH: `--shep-w-num`) with room for its one-line label: the five sit on one
   line at the owner's window (the details' 628 px there: a 12 px gap put Feature size on a
   second line and the form past its body) and wrap whole below it. */
{_PAGE} .shep-ds-nums > .form > .block {{
  flex: 0 0 auto !important; width: calc(var(--shep-w-num) + 3ch) !important; min-width: 0 !important;
}}
/* A note with nothing to say takes no gap (`style.SAYS_NOTHING`: one an act runs on shows its mark). */
{_PAGE} .shep-ds-buildform .block.shep-html{SAYS_NOTHING} {{ display: none !important; }}
{_PAGE} .shep-ds-buildform .shep-reason {{ margin: 0; }}
{_PAGE} .shep-ds-buildform .shep-ds-gt {{ margin-top: var(--shep-space-3); }}
{_PAGE} #shep-ds-ws-main .shep-link, {_PAGE} #shep-ds-details .shep-ds-buildfrom .shep-link,
{_PAGE} .shep-ds-buildform .shep-ds-matchline .shep-link {{
  border: 0; background: none; padding: 0; min-height: 24px; color: var(--shep-accent-text); font: inherit;
  cursor: pointer; white-space: nowrap;
}}
{_PAGE} #shep-ds-ws-main .shep-link:hover, {_PAGE} #shep-ds-details .shep-ds-buildfrom .shep-link:hover,
{_PAGE} .shep-ds-buildform .shep-ds-matchline .shep-link:hover {{
  text-decoration: underline;
}}
/* Build from these sources… (KG K01 commit 6): under the workspace's Sources table, dimmed with its
   words under it while a file it needs is not ready here. */
{_PAGE} #shep-ds-details .shep-ds-buildfrom {{ margin: 0; }}
{_PAGE} #shep-ds-details .shep-ds-buildfrom .shep-link:disabled,
{_PAGE} .shep-ds-buildform .shep-ds-matchline .shep-link:disabled {{
  color: var(--shep-disabled-text); cursor: default; text-decoration: none;
}}
/* The chosen file's facts under its select, and the HPO trio's lines under the selects (KG K01
   commit 6): each a line of its own, no gap of their own beyond the form's. */
/* Each a line or two of facts (the skill's text layout: 1.3 for one or two lines), so the form
   keeps to its body at the owner's window with every line of the change. */
{_PAGE} .shep-ds-buildform .shep-ds-pickfacts {{ margin: 0; line-height: var(--shep-lh-compact); }}
{_PAGE} .shep-ds-buildform .shep-ds-trio {{ display: flex; flex-direction: column; gap: var(--shep-space-1); }}
{_PAGE} .shep-ds-buildform .shep-ds-trio .shep-reason {{ margin: 0; line-height: var(--shep-lh-compact); }}
{_PAGE} .shep-ds-buildform .shep-ds-matchline {{ margin: 0; }}
"""


__all__ = [
    "BOTH_NOTE_ID",
    "BuildHost",
    "BuildView",
    "DETAILS",
    "FORM",
    "EXPORT_FORM",
    "HANDOFF_ID",
    "IMPORT_FORM",
    "IMPORT_ID",
    "JOB",
    "NEW",
    "NEW_ID",
    "NEW_LINE",
    "PACKAGE_JOB",
    "PACKAGE_KINDS",
    "PACKAGE_PLACES",
    "PAGE_CSS",
    "SHOW_JS",
    "VIEW",
    "build_from_html",
    "create_build_view",
    "fresh_files",
    "new_lines",
    "read_source_files",
    "slot_line",
]
