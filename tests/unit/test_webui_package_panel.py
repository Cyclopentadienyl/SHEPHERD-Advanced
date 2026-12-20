"""
The package panel's shared pieces (lane P5-0; SPEC E, I.6, I.12)
================================================================
`src/webui/components/package_panel.py` and the shared renderers and styles it
adds: what both Datasets › Workspaces and Models draw for a package export or
import, before either page is wired. What these pin:

- **every word constant** of E.12, I.6.6 and I.12, as written, within the text
  budgets (a lead of 20 words, no semicolon, no "please" or "invalid"), and the
  six help topics within `help.TEXT_BUDGET`, registered once by the shell;
- **the jobs**: the stages that apply, in the order the jobs run them, the
  current one's bytes and bar; Cancel's note by what was added; each end's lead,
  consequence and next step chosen by the refusal's recorded reason (never its
  words), its Stage, Why and Job; the retry's rank; what an import added;
- **the export form**: what always goes, Size after the boxes, each box's info,
  ▲ lines and dimmed phrase, the transfer folder by its names (never a path),
  the name's note and the footer's first need;
- **the shared renderers**: one stage list, one bar, run words whose time never
  breaks, one builder of where a result was measured, the recorded results'
  counts, a package's source file "From a package";
- **the shared styles**: the grey generation's own dotted look over 4.5:1, the
  roomy cell drawing no ``<wbr>``, the package pieces unscoped (a browser check
  under the lanes' slot);
- **a refused job records its reason** (`package_transfer.record_refusal`, both
  scripts);
- **everything escaped**: a package, workspace or folder name may hold markup.

Module: tests/unit/test_webui_package_panel.py
"""
from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.api.services import packages
from src.webui.components import help as h
from src.webui.components import package_panel as pp
from src.webui.components import renderers as r

HOSTILE = '<img src=x onerror="alert(1)">'
BASE = ("gatv2", "20261128-101500_base_ab12cd")
TUNED = ("gatv2", "20261130-142000_disease-tuned_ef56ab")


def _plain(html: str) -> str:
    """The words a page draws: a block's tags a space, an inline one nothing (a name's pieces
    read whole), entities read, runs of space one."""
    import html as html_lib

    blocks = re.sub(r"</?(?:li|p|div|dt|dd|h\d|ol|ul|dl|summary|details|tr|td|th)\b[^>]*>", " ",
                    html)
    return " ".join(html_lib.unescape(re.sub(r"<[^>]+>", "", blocks)).split())


def _plan(**over):
    facts = packages.FolderFacts(device=1, free_bytes=31_200_000_000, writable=True,
                                 own_disk=False, drive_name="STICK", folder_name="shepherd")
    found = {"runs": (BASE, TUNED), "run_files": 5, "log_files": 2, "base_elsewhere": None,
             "workspace_bytes": 262_000_000, "run_bytes": 320_000_000, "fixture": False,
             "sources": {"mondo": "a" * 64, "hpo": "b" * 64}, "sources_bytes": 412_000_000,
             "sources_cause": None, "default_name": "demo-20261202", "taken": frozenset(),
             "folder": facts, "folder_cause": None, "live_run": False, "record_cause": None,
             "ancestor_runs": (BASE,), "ancestor_files": 3, "ancestor_bytes": 140_000_000}
    found.update(over)
    return packages.ExportPlan(**found)


def _job(kind="package_export", status="running", **over):
    job = {"job_id": f"{kind}-20261202-074000-ab12cd", "kind": kind, "status": status,
           "started": "2026-12-02T07:40:00Z", "ended": None, "error_message": None,
           "inputs": {}, "progress": {"stage": None, "items": {}}, "after_publish": False,
           "roots": []}
    job.update(over)
    return job


# =============================================================================
# Words
# =============================================================================
#: Every word constant, as E.12, I.6.6 and I.12 settle it.
WORDS = {
    "IMPORT": "Import package…", "EXPORT": "Export…", "EXPORT_MODEL": "Export with its workspace…",
    "IMPORT_TITLE": "Import package", "IMPORT_SIDE": "from the transfer folder",
    "EXPORT_TITLE": "Export workspace", "EXPORT_SIDE": "the selected one",
    "EXPORT_MODEL_TITLE": "Export with its workspace", "EXPORT_MODEL_SIDE": "the selected model",
    "IMPORT_JOB_TITLE": "Package import", "IMPORT_JOB_SIDE": "the latest import",
    "EXPORT_JOB_TITLE": "Package export", "EXPORT_JOB_SIDE": "the latest export",
    "IMPORT_GO": "Import package", "EXPORT_GO": "Export package", "IMPORT_AGAIN": "Import again",
    "EXPORT_AGAIN": "Export again", "CANCEL_IMPORT": "Cancel import",
    "CANCEL_EXPORT": "Cancel export", "CLOSE": "Close", "LOOK_AGAIN": "Look again",
    "CHOOSE_ANOTHER": "Choose another", "SHOW_IN_MODELS": "Show it in Models ›",
    "SHOW_THEM_IN_MODELS": "Show them in Models ›",
    "SOURCES_LABEL": "Include the source files", "NAME_LABEL": "Package name",
    "TARGET_LABEL": "Workspace name", "ADDS_HERE": "What it adds here",
    "PACKAGES_TITLE": "Packages", "CHOSEN": "Chosen package", "EXPORTING": "Exporting",
    "IMPORTING": "Importing", "ANCESTORS_LABEL": "Include the runs it was trained from",
    "RESULTS_LABEL": "Include its test results and test data",
    "IMPORT_RESULTS_LABEL": "Add its test results and test data",
    "NAME_NOTE": "Lowercase letters, digits, “-”, “_” and “.”. Nothing is replaced.",
    "EXPORT_NOTE": "Each file is copied, read back and checked. No evaluation data or patient "
                   "data goes in.",
    "IMPORT_NOTE": "Every file is checked again on this server before anything is added.",
    "IMPORT_NOTE_CHOSEN": "Nothing is copied until you import. Every file is checked again on "
                          "this server before anything is added.",
    "LIST_LINE": "Choose one to see what it adds here. Nothing is copied until you import.",
    "IMPORT_RUNNING": "It runs on the server: leaving or refreshing this page does not stop it. "
                      "Keep the drive plugged in until it ends.",
    "EXPORT_RUNNING": "It runs on the server: leaving or refreshing this page does not stop it. "
                      "The package appears in the folder only once it is whole.",
    "CANCEL_EXPORT_NOTE": "Removes its unfinished files. No package is written.",
    "CANCEL_IMPORT_NOTE": "Removes its unfinished files. Nothing has been added yet.",
    "EJECT": "Eject the drive on the server's desktop before unplugging it.",
    "OWN_DISK_DONE": "It is on this server's own disk.",
    "NEXT_SERVER": "Then, on the other server: Datasets › Import package…",
    "NO_PACKAGE_WRITTEN": "No package was written.", "NOTHING_ADDED": "Nothing was added.",
    "DAMAGED_NEXT": "Export it again onto the drive on the server it came from.",
    "RESULTS_NEXT": "Import it again with its test results left out, or update this server.",
    "LEFT_ON_DRIVE": "A hidden unfinished folder, removed at the next export.",
    # BACKLOG 98 (Codex's recheck of 36c4f4d, item 4): Export again's form names its model; the
    # review of 0b1ce7c (RV-1, RV-2): what the button does, and what cannot be verified.
    "RETRYING": "Export again retries the previous export",
    "RETRY_UNVERIFIED": "Its whole run cannot be verified here now",
    "OWN_DISK_EXPORT": "Not on a drive: the package stays on this server's own disk.",
    "OWN_DISK_IMPORT": "Not on a drive: the transfer folder is on this server's own disk.",
    "EMPTY_DRIVE": "No package is in this drive's transfer folder.",
    "EMPTY_DRIVE_NEXT": "On the other server, export into its transfer folder on this drive.",
    "EMPTY_OWN_DISK": "No package is in the transfer folder.",
    "EMPTY_OWN_DISK_NEXT": "Plug in the drive the package is on.",
    "NOT_PACKAGES_NEXT": "A package may be inside it: set the transfer folder to that folder in "
                         "Settings › Data locations.",
    "ANCESTORS_LEFT_OUT": "Left out: the other server cannot fine-tune, continue or branch from "
                          "them.",
    "BEST_WEIGHTS_LEFT_OUT": "Continuing this model will be refused there: its best weights, "
                             "{file} in {run}, stay here.",
    "BEST_WEIGHTS_CONTINUE": "Refused there: never run from other weights",
    "BEST_WEIGHTS_OWN": "Not affected: it starts from the model's own weights",
    "BEST_WEIGHTS_HERE": "Continuing this model will be refused here: its best weights, {file} in "
                         "{run}, are not here.",
    "BASE_ELSEWHERE": "Its base is in workspace {workspace}: the other server cannot fine-tune, "
                      "continue or branch from it.",
    "BASE_MODEL": "Nothing: it is a base model",
    "RESULTS_DUTY": "Its processed test data may hold case-level information. Keeping it safe "
                    "is the hospital's and your responsibility.",
    "RESULTS_DUTY_HERE": "Its processed test data may hold case-level information. Keeping it "
                         "safe here is the hospital's and your responsibility.",
    "RESULTS_OFF": "They stay on this server.",
    "RESULTS_LEFT_OUT": "Left out: the model is imported without them.",
    "NO_RESULTS_HERE": "No test results are kept here for the models it carries.",
    "NOT_HERE": "Not on this server", "CHECKED_CARRIED": "When it was imported",
    "CHECKED_RECORDED": "Not checked: as the package recorded it", "BASE_TASK": "Base model",
    "NO_TASK": "Task not recorded", "NOT_READ": "Not read",
}


def test_every_word_constant_reads_as_settled():
    for name, words in WORDS.items():
        assert getattr(pp, name) == words, name
    assert pp.STATE_WORDS == {"complete": ("ok", "Complete"), "incomplete": ("error", "Incomplete"),
                              "unreadable": ("error", "Not readable"),
                              "newer": ("error", "Newer format")}
    assert pp.STAYING_WORDS == {"not_kept": "it has no kept report",
                                "unchecked": "it does not pass its checks"}
    assert pp.SHOW_FOLDER_NAMES is True          # owner question PKM-07's default
    # The renderers' shared words (I.6.6).
    assert (r.MEASURED_ELSEWHERE, r.WHERE_UNVERIFIED, r.FROM_A_PACKAGE) == (
        "Measured on another server", "Where measured: cannot be verified", "From a package")


def test_no_word_constant_holds_a_mark_a_semicolon_or_a_word_a_message_never_says():
    """E.12's budgets: every lead of 20 words at most, every phrase of 5 at most (the buttons and
    labels); no semicolon, "please" or "invalid"; a status mark is drawn by the renderer, never
    written into the words (I.12)."""
    texts = {name: getattr(pp, name) for name in pp.__all__
             if isinstance(getattr(pp, name), str) and name.isupper()}
    texts.update({f"STAGE {key}": words for key, words in
                  (*pp.EXPORT_STAGE_WORDS, *pp.IMPORT_STAGE_WORDS)})
    texts.update({f"NEXT {key}": words for key, words in
                  (*pp.EXPORT_NEXT.items(), *pp.IMPORT_NEXT.items())})
    from tests.fixtures.review import copy_review

    assert len(texts) > 80
    for name, text in texts.items():
        # A semicolon, a word a message never says and a length are copy review (LR-S O1):
        # reported, never failing. A status mark written into the words is the renderer's to
        # draw (the gate's: status by its mark, I.12).
        copy_review("semicolons", name, [f"a semicolon: {text}"] if ";" in text else [])
        said = h.NOT_SAID.search(text)
        copy_review("banned-words", name, [f"{said.group(0)!r} in {text!r}"] if said else [])
        assert not re.search("[●○▲✕]", text), name
        copy_review("lengths", name, [f"a sentence of {len(sentence.split())} words (at most 20): {sentence}"
                                      for sentence in re.split(r"(?<=[.!?])\s+", text)
                                      if len(sentence.split()) > 20])
    for name in ("IMPORT", "EXPORT", "EXPORT_MODEL", "IMPORT_GO", "EXPORT_GO", "IMPORT_AGAIN",
                 "EXPORT_AGAIN", "CANCEL_IMPORT", "CANCEL_EXPORT", "CLOSE", "LOOK_AGAIN",
                 "CHOOSE_ANOTHER", "SHOW_IN_MODELS", "SHOW_THEM_IN_MODELS"):
        words = len(getattr(pp, name).split())
        copy_review("lengths", name, [f"a phrase of {words} words (at most 5)"] if words > 5 else [])


def test_the_words_built_from_counts_say_one_and_many():
    assert pp.not_packages_words(1) == "1 folder in it is not a package:"
    assert pp.not_packages_words(3) == "3 folders in it are not packages:"
    # Review UX-10: the singular's pronoun is its own.
    assert pp.not_in_it_words(1) == "1 earlier run is not in it: it cannot be trained from here."
    assert pp.not_in_it_words(2) == ("2 earlier runs are not in it: they cannot be trained from "
                                     "here.")
    assert pp.task_words("base", None) == "Base model"
    assert pp.task_words("finetune", "disease") == "Disease model"
    assert pp.task_words("finetune", "patients_like_me") == "Patients-like-me model"
    assert pp.task_words(None, None) == "Task not recorded"
    assert pp.task_words("finetune", "an unknown task") == "Task not recorded"


# =============================================================================
# Help
# =============================================================================
TOPICS = ("datasets-package", "datasets-package-state", "datasets-import-results",
          "models-export-ancestors", "models-export-results", "models-not-here")


def test_the_six_topics_are_within_the_text_budget_and_say_what_i12_settles():
    assert tuple(pp.TOPIC_HELP) == TOPICS
    from tests.fixtures.review import copy_review

    for key, (title, text) in pp.TOPIC_HELP.items():
        assert title, key
        copy_review("help-budget", f"help text {key}", h.budget_problems(text, h.TEXT_BUDGET))
    package = pp.TOPIC_HELP["datasets-package"][1]
    # I.12 item 14: read on Models' aside, the item no longer points at itself.
    assert "- Test results go only from Models, when their box is ticked." in package
    assert "ticked on Models" not in package
    # I.12 item 30.
    assert ("- Continuing this model is refused there if its best weights are in one."
            in pp.TOPIC_HELP["models-export-ancestors"][1])


def test_the_package_help_says_where_an_operator_reads_the_transfer_folders_full_path():
    """The owner's D2 of 2026-12-06: the forms keep naming the transfer folder by its drive's
    and its own names (`folder_words`, never a path), and the package's ⓘ, on Datasets' panel
    and Models' aside alike, says where its full path is read: Settings › Data locations, the
    one setting of it (no second one). There an operator reads the path in effect and a
    read-only viewer "Set (path hidden)" under D8
    (`test_webui_data_locations.py::test_a_transfer_folder_not_there_now_reads_neutral_with_its_next_step`).
    Fails before D2 (the help named no place)."""
    package = pp.TOPIC_HELP["datasets-package"][1]
    assert "- Settings › Data locations shows the transfer folder's full path." in package
    from tests.fixtures.review import copy_review

    copy_review("help-budget", "help text datasets-package", h.budget_problems(package, h.TEXT_BUDGET))
    facts = SimpleNamespace(drive_name="STICK", folder_name="shepherd", free_bytes=31_200 * 10**6)
    assert _plain(pp.folder_words(facts)) == "Drive STICK, folder shepherd · 31.2 GB free"


#: Words that would call what a package carries anonymised (the owner's D4 of 2026-12-06).
_ANONYMISED = re.compile(r"anonymi|de-?identif|pseudonymi", re.IGNORECASE)


def test_the_test_data_is_said_to_hold_case_level_information_never_anonymised():
    """The owner's D4 of 2026-12-06: a supplied version's case source never goes, but that is
    not anonymisation: the processed test data that goes can still hold case-level
    information. The duty lines (export and import) and the two results topics say so, and no
    word of the package panel or its help calls the data anonymised or de-identified. Fails
    before D4 (they said "patient-level cases" and never "processed")."""
    for line in (pp.RESULTS_DUTY, pp.RESULTS_DUTY_HERE):
        assert line.startswith("Its processed test data may hold case-level information. ")
    assert "processed test data that may hold case-level information" in \
        pp.TOPIC_HELP["models-export-results"][1]
    assert "- Its processed test data may hold case-level information." in \
        pp.TOPIC_HELP["datasets-import-results"][1]
    words = [value for value in vars(pp).values() if isinstance(value, str)]
    words += [text for _title, text in pp.TOPIC_HELP.values()]
    assert not [word for word in words if _ANONYMISED.search(word)]


def test_the_shell_registers_the_topics_once_for_both_pages(monkeypatch):
    from tests.unit.test_webui_help import _dashboard_help

    texts = _dashboard_help(monkeypatch)
    for key in TOPICS:
        assert texts[key] == pp.TOPIC_HELP[key][1], key


# =============================================================================
# The jobs: reading and stages
# =============================================================================
def test_the_latest_job_is_the_newer_of_either_kind_and_names_its_folders_by_token(monkeypatch):
    from src.api.services.training_manager import training_manager

    export = _job("package_export", "completed", started="2026-12-02T07:40:00Z",
                  inputs={"transfer_dir": "/media/op/STICK/shepherd"})
    imported = _job("package_import", "running", started="2026-12-02T08:04:00Z",
                    inputs={"transfer_dir": "/media/op/STICK/shepherd"})
    jobs = {"package_export": export, "package_import": imported}
    monkeypatch.setattr(training_manager, "last_job", lambda kind: jobs.get(kind))
    assert pp.read_job()["kind"] == "package_import"
    assert pp.read_export_job()["kind"] == "package_export"
    assert ("/media/op/STICK/shepherd", "<transfer>") in pp.read_job()["roots"]
    jobs["package_import"] = None
    assert pp.read_job()["kind"] == "package_export"
    jobs.clear()
    assert pp.read_job() is None and pp.read_export_job() is None


def test_an_exports_four_stages_go_done_current_waiting():
    job = _job(progress={"stage": "copying", "items": {}})
    assert pp.stage_words(job) == [
        ("Check what is exported", "done"), ("Copy the files", "running"),
        ("Read them back", "waiting"), ("Finish the package", "waiting")]
    assert pp.stage_words({**job, "status": "stopping"})[1] == ("Copy the files", "stopping")
    done = pp.stage_words(_job(progress={"stage": "published"}))
    assert {state for _w, state in done} == {"done"}
    assert pp.stage_name(_job(progress={"stage": "verifying"})) == "Read them back"
    assert pp.stage_name(_job(progress={})) == "Check what is exported"


def test_an_imports_stages_are_those_that_apply_in_the_order_it_runs_them():
    """I.12 item 8: as built (P3, Q3): the source files after the models and test results;
    only those that apply; into a workspace here, "Check the workspace"."""
    full = {"workspace": {"action": "new", "name": "lab-a"},
            "runs": [{"layout": "gatv2", "name": "r", "state": "new"}],
            "sources": [{"role": "mondo", "state": "to_add"}], "sources_dir": "/srv/sources",
            "registry": "/srv/registry"}
    job = _job("package_import", inputs=full, progress={"stage": "receiving", "items": {}})
    assert pp.stage_words(job) == [
        ("Read the package", "done"), ("Copy and check the workspace", "done"),
        ("Copy and check the models", "done"), ("Check the test results", "done"),
        ("Add the source files", "running"), ("Publish", "waiting")]
    bare = {"workspace": {"action": "reuse", "name": "demo"},
            "runs": [{"layout": "gatv2", "name": "r", "state": "already_here"}],
            "sources": [{"role": "mondo", "state": "already_kept"}], "sources_dir": "/srv/s",
            "registry": None}
    words = [w for w, _s in pp.stage_words(_job("package_import", inputs=bare,
                                                progress={"stage": "workspace"}))]
    assert words == ["Read the package", "Check the workspace", "Publish"]
    # A stage the job reached is drawn though its inputs did not say it would apply.
    words = [w for w, _s in pp.stage_words(_job("package_import", inputs=bare,
                                                progress={"stage": "models"}))]
    assert "Copy and check the models" in words


def test_a_running_job_shows_its_stages_bytes_note_and_rows_escaped():
    inputs = {"package": f"demo-{HOSTILE}", "contents": "workspace", "include_sources": True}
    job = _job(inputs=inputs, progress={"stage": "copying", "done": 312_000_000,
                                        "total": 674_000_000, "unit": "bytes", "items": {}})
    html = pp.running_html(job)
    # Escaped (a name's pieces may part "&lt;" from "img" in markup, never in its text).
    assert HOSTILE not in html and "<img" not in html and "&lt;" in html
    words = _plain(html)
    assert "Copy the files 312 MB of 674 MB" in words and 'class="shep-ds-prog"' in html
    assert pp.EXPORT_RUNNING in words and "Exporting" in words
    assert "Holds The workspace and its source files" in words
    assert "Started (UTC) 2026-12-02 07:40" in words and html.startswith('<div class="shep-pk">')
    stopping = pp.running_html({**job, "status": "stopping"})
    assert _plain(stopping).startswith("■ Cancelling the export. ● Check what is exported ■ Copy")
    imported = pp.running_html(_job("package_import", inputs={
        "package": "lab-a-disease-20261202", "workspace": {"action": "new", "name": "lab-a"}},
        progress={"stage": "reading", "items": {}}))
    assert "Into A new workspace, lab-a" in _plain(imported)
    assert pp.IMPORT_RUNNING in _plain(imported)
    # No bytes under a stage that counts none.
    assert "shep-pk-prog" not in pp.running_html(_job(progress={"stage": "checking"}))


def test_what_an_export_holds_is_said_in_prose_from_its_inputs():
    assert pp.export_holds({"contents": "workspace"}) == "The workspace"
    model = {"contents": "model", "runs": ["gatv2/a", "gatv2/b"], "include_ancestors": True,
             "include_results": True, "include_sources": True}
    assert pp.export_holds(model) == ("A model, the runs it was trained from, its workspace, "
                                      "test results and source files")
    assert pp.export_holds({**model, "include_ancestors": False, "include_results": False,
                            "include_sources": False}) == "A model and its workspace"
    assert pp.import_into({"workspace": {"action": "reuse", "name": "demo"}}) == \
        "demo, the same dataset"


def test_cancels_note_says_what_the_import_has_added_so_far():
    """I.12 item 28: the source files an import's acquisition kept (``buildable``) stay."""
    assert pp.cancel_words(_job()) == pp.CANCEL_EXPORT_NOTE
    assert pp.cancel_words(_job("package_import")) == pp.CANCEL_IMPORT_NOTE
    one = _job("package_import", progress={"items": {"mondo": {"level": "buildable"},
                                                     "hpo": {"level": "received"}}})
    assert pp.cancel_words(one) == ("Removes its unfinished files. The 1 source file already "
                                    "added stays.")
    three = _job("package_import", progress={"items": {
        role: {"level": "buildable"} for role in ("mondo", "hpo", "phenotype_hpoa")}})
    assert pp.cancel_words(three).endswith("The 3 source files already added stay.")


def test_a_retry_is_primary_only_for_a_passing_cause():
    assert pp.retry_primary(_job(status="cancelled"))
    assert pp.retry_primary(_job(status="interrupted"))
    assert not pp.retry_primary(_job(status="failed")) and not pp.retry_primary(None)
    assert pp.busy(_job()) and pp.published(_job(status="completed"))
    assert pp.published(_job(status="interrupted", after_publish=True))
    assert pp.unfinished(_job(status="interrupted")) and not pp.unfinished(_job(status="completed"))


# =============================================================================
# The ends
# =============================================================================
def _failed(kind, cause, words, stage="copying", **over):
    items = ({pp.REFUSAL_ITEM: {"level": "refused", "reason": words, "cause": cause}}
             if cause else {})
    return _job(kind, "failed", ended="2026-12-02T07:45:00Z",
                progress={"stage": stage, "items": items}, **over)


@pytest.mark.parametrize("cause, step", sorted(pp.EXPORT_NEXT.items()))
def test_an_export_failures_next_step_is_chosen_by_its_recorded_reason(cause, step):
    html = pp.export_ended_html(_failed("package_export", cause, "the drive did not keep kg.json "
                                                                 "as written."))
    words = _plain(html)
    assert words.startswith("✕ Not exported: the drive did not keep kg.json as written. "
                            "No package was written. " + step)
    assert "Details › Stage Copy the files Why The drive did not keep kg.json as written." in words
    assert ("Left on the drive" in words) == (cause == "drive_gone")


def test_an_export_failure_never_reads_its_next_step_from_its_words():
    """A job that recorded no reason (an older one, an I/O error) says the consequence alone,
    whatever its words: a next step is chosen by the reason's code, never by a search."""
    job = _failed("package_export", None, "", error_message=(
        "Process exited with code 1\n\n--- Last output ---\nNot exported: the drive did not keep "
        "kg.json as written."))
    words = _plain(pp.export_ended_html(job))
    assert "Not exported: the drive did not keep kg.json as written. No package was written. " \
           "Details ›" in words
    assert not any(step in words for step in pp.EXPORT_NEXT.values())
    unknown = _plain(pp.export_ended_html(_failed("package_export", "usage", "a request.")))
    assert "No package was written. Details ›" in unknown


def test_an_end_names_no_server_path_and_escapes_its_words():
    words = f"the folder /media/op/STICK/shepherd/.incoming/x cannot be written {HOSTILE}."
    job = _failed("package_export", "not_writable", words,
                  inputs={"transfer_dir": "/media/op/STICK/shepherd"})
    job["roots"] = pp.job_roots(job)
    html = pp.export_ended_html(job)
    assert "/media/op" not in html and "&lt;transfer&gt;/.incoming/x" in html
    assert HOSTILE not in html and "Settings › Data locations.</span>" in html


def test_an_export_cancelled_or_interrupted_says_no_package_was_written(fixture_day):
    assert _plain(pp.export_ended_html(_job(status="cancelled", ended="2026-12-02T07:45:00Z")))\
        .startswith("○ Cancelled at 07:45 UTC")
    words = _plain(pp.export_ended_html(_job(status="interrupted")))
    assert words == "○ Interrupted when the service stopped. No package was written."


def test_an_exports_done_says_what_was_checked_the_eject_step_and_the_other_servers(
        fixture_day):
    job = _job(status="completed", ended="2026-12-02T07:44:00Z",
               inputs={"package": "demo-20261202"})
    html = pp.export_done_html(job, size_bytes=674_000_000)
    # Review UX-13: a lead of its facts, then the two steps the operator takes, numbered.
    assert _plain(html) == (
        "● Exported at 07:44 UTC as demo-20261202 (674 MB, checked). Eject the drive on the "
        "server's desktop before unplugging it. On the other server: "
        "Datasets › Import package…")
    assert len(re.sub(r"<[^>]+>", " ", html.split('<ol class="shep-nb-steps">')[0]).split()) <= 20
    steps = re.findall(r"<li>(.*?)</li>", html.split('<ol class="shep-nb-steps">')[1])
    assert [_plain(step) for step in steps] == [pp.EJECT, pp.NEXT_SERVER_STEP]
    # Review RC-N3: a number and its unit never part, the size ("(2.9" / "MB, checked)." in the
    # Models aside) and the time (`renderers.bound_html`).
    assert '<span class="shep-unit">(674 MB, checked).</span>' in html
    assert '<span class="shep-unit">07:44 UTC</span>' in html
    assert r.name_pieces_html("demo-20261202") in html
    assert '<span class="shep-unit">Datasets › Import package…</span>' in html
    unknown = _plain(pp.export_done_html(job))
    assert unknown.startswith("● Exported at 07:44 UTC as demo-20261202 (checked). Eject")
    own_html = pp.export_done_html(job, own_disk=True)
    own = _plain(own_html)
    assert "(checked). It is on this server's own disk. Then, on the other server: " in own
    assert pp.EJECT not in own and "shep-nb-steps" not in own_html
    late = _plain(pp.export_done_html({**job, "status": "interrupted", "after_publish": True}))
    assert late.startswith("● Interrupted after the package was written: it is complete. Eject")
    hostile = pp.export_done_html({**job, "inputs": {"package": HOSTILE}})
    assert HOSTILE not in hostile and "&lt;img" in hostile


def test_a_model_exports_done_says_the_duty_and_each_result_that_stayed():
    """I.12 item 31 (PKM-21)."""
    job = _job(status="completed", ended="2026-12-02T07:44:00Z", inputs={"package": "p"},
               progress={"stage": "published", "items": {"results": {
                   "level": "carried", "counts": {"reports": 4, "versions": 2, "not_kept": 1,
                                                  "unchecked": 2}}}})
    words = _plain(pp.export_done_html(job, size_bytes=420_000_000))
    assert f"▲ {pp.RESULTS_DUTY}" in words
    assert "▲ 1 test result stayed here: it has no kept report." in words
    assert "▲ 2 test results stayed here: it does not pass its checks." in words
    none = _job(status="completed", inputs={"package": "p"}, progress={"items": {"results": {
        "level": "none", "counts": {"reports": 0}}}})
    assert pp.RESULTS_DUTY not in _plain(pp.export_done_html(none))


def test_an_import_that_published_says_what_it_added_in_one_rule():
    """I.12 items 9 and 25: the counts not 0, joined; Show it in Models › when a model went."""
    items = {"run:gatv2/r1": {"level": "added"}, "run:gatv2/r0": {"level": "already_here"},
             **{role: {"level": "buildable"} for role in ("mondo", "hpo", "phenotype_hpoa")},
             "results:demo-cohort": {"level": "added", "counts": {"added": 3, "not_added": 0,
                                                                  "not_registered": 0}}}
    job = _job("package_import", "completed", inputs={
        "package": "demo-disease-20261201", "workspace": {"action": "reuse", "name": "demo"}},
        progress={"stage": "published", "items": items})
    html = pp.import_done_html(job)
    words = _plain(html)
    assert words.startswith("● Imported from demo-disease-20261201: 1 model, 3 source files and "
                            "3 test results added. Show it in Models ›")
    assert 'data-act="show-models"' in html and f"▲ {pp.RESULTS_DUTY_HERE}" in words
    new = _plain(pp.import_done_html({**job, "inputs": {
        "package": "lab-a", "workspace": {"action": "new", "name": "lab-a"}},
        "progress": {"items": {"run:gatv2/a": {"level": "added"},
                               "run:gatv2/b": {"level": "added"}}}}))
    assert new.startswith("● New: imported from lab-a, with 2 models. Show them in Models ›")
    bare = _plain(pp.import_done_html({**job, "progress": {"items": {}}}))
    assert bare == "● Imported from demo-disease-20261201."


def test_an_imports_done_says_each_thing_not_added_behind_its_details():
    items = {"mondo": {"level": "none", "reason": f"The file could not be kept {HOSTILE}."},
             "results:demo-cohort": {"level": "not_added", "reason": "a; b",
                                     "counts": {"added": 0, "not_added": 2, "not_registered": 0}},
             "results:lab-a": {"level": "added", "reason": "kept, not registered: x",
                               "counts": {"added": 1, "not_added": 0, "not_registered": 1}}}
    job = _job("package_import", "completed", inputs={
        "package": "p", "workspace": {"action": "reuse", "name": "demo"}},
        progress={"items": items})
    html = pp.import_done_html(job)
    words = _plain(html)
    assert "▲ 1 source file was not kept. Details › MONDO The file could not be kept" in words
    assert "▲ 2 test results were not added. Details › demo-cohort A. B." in words
    assert "▲ 1 test result was kept, not registered." in words
    assert HOSTILE not in html and ";" not in words
    left = _plain(pp.import_done_html({**job, "inputs": {
        **job["inputs"], "results_cause": packages.RESULTS_LEFT_OUT}}))
    assert "not added" not in left            # the operator's own choice, said on the form


@pytest.mark.parametrize("refused", ["too_many_open_files", "permission", "other"])
def test_an_imports_done_says_a_kept_source_whose_read_is_refused_never_not_kept(
        tmp_path, monkeypatch, refused):
    """**N3 fix round 4, P4-5** (BACKLOG 122; the probe of wt/n3's head 893de11f,
    2026-12-20): a source kept here whose read the system refused is not added by the
    import, its item the store's words with the read's class as its cause
    (`source_store.READ_REFUSED`, `package_transfer._import_sources`). The import's end
    said it as "▲ 1 source file was not kept." Now it is a refusal (✕), by its role, in the
    store's words with the source files folder as "<sources>", as the import's preview says
    it (`datasets_packages.sources_words`), and a source not kept for another reason keeps
    its own line."""
    from src.config import system_refusals
    from src.kg.source_store import READ_REFUSED

    sources = tmp_path / "sources"
    sources.mkdir()
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(sources))
    digest = "ab" * 32
    said = (f"({system_refusals.words(refused, 'check')}); "
            f"{system_refusals.next_step(refused)}")
    items = {"hpo": {"level": "none", "reason": f"{sources}/hpo/{digest} cannot be checked {said}",
                     "sha256": digest, "size_bytes": None, "cause": READ_REFUSED[refused]},
             "mondo": {"level": "buildable"},
             "phenotype_hpoa": {"level": "none", "reason": "The file could not be kept."}}
    job = _job("package_import", "completed", inputs={
        "package": "p", "workspace": {"action": "reuse", "name": "demo"}},
        progress={"items": items})
    html = pp.import_done_html(job)
    words = _plain(html)
    assert (f"✕ HPO: <sources>/hpo/{digest} cannot be checked "
            f"({system_refusals.words(refused, 'check')}). {system_refusals.next_step(refused)}"
            in words), words
    assert "▲ 1 source file was not kept. Details › Disease annotations The file could not " \
           "be kept." in words, words
    assert "HPO The" not in words and str(sources) not in html


def test_an_import_failure_says_a_damaged_member_in_plain_words_and_its_one_next_step():
    """I.12 item 27, I.3.7: the member named, the check under Why; one step for a copy that is
    damaged, cut short or not readable; the results' own step."""
    damaged = _failed("package_import", "differs", "workspace/kg.json does not match the "
                      "package: its checksum (SHA-256) differs.", stage="reading")
    words = _plain(pp.import_ended_html(damaged))
    assert words.startswith("✕ Not imported: workspace/kg.json was damaged on the way. Nothing was "
                            "added. " + pp.DAMAGED_NEXT)
    assert ("Why Workspace/kg.json does not match the package: its checksum (SHA-256) differs."
            in words) or ("Why workspace/kg.json does not match" in words)
    short = _failed("package_import", "differs", "runs/a/last.pt does not match the package: it "
                    "is smaller than listed.", stage="reading")
    assert "runs/a/last.pt was cut short on the way." in _plain(pp.import_ended_html(short))
    large = _failed("package_import", "differs", "x/y.pt does not match the package: it is "
                    "larger than listed.", stage="reading")
    assert "x/y.pt was damaged on the way." in _plain(pp.import_ended_html(large))
    results = _plain(pp.import_ended_html(_failed("package_import", "results", "the package's test "
                                                  "results do not pass their own checks: r.",
                                                  stage="results")))
    assert pp.RESULTS_NEXT in results and "Stage Check the test results" in results
    other = _plain(pp.import_ended_html(_failed("package_import", "run_conflict", "another run of "
                                                "this name is here.", stage="models")))
    assert "Nothing was added. Details ›" in other
    for step in pp.IMPORT_NEXT.values():
        assert step not in other


def test_an_import_failure_counts_what_it_added_once(fixture_day):
    added = _job("package_import", "failed", progress={"stage": "publishing", "items": {
        pp.REFUSAL_ITEM: {"level": "refused", "reason": "x.", "cause": "drive_gone"},
        "mondo": {"level": "buildable"}, "hpo": {"level": "buildable"}}})
    assert "Added before it stopped: 2 source files." in _plain(pp.import_ended_html(added))
    # The child's own words count them (a received source of other bytes): said once.
    child = _failed("package_import", "differs", "sources/hp.obo does not match the package: its "
                    "checksum (SHA-256) differs. Added before it stopped: 1 source file.",
                    stage="checking")
    child["progress"]["items"]["mondo"] = {"level": "buildable"}
    words = _plain(pp.import_ended_html(child))
    assert words.count("Added before it stopped") == 1
    cancelled = _plain(pp.import_ended_html(_job("package_import", "cancelled",
                                                 ended="2026-12-02T07:53:00Z")))
    assert cancelled == "○ Cancelled at 07:53 UTC. Nothing was added."


# =============================================================================
# The export form
# =============================================================================
def test_what_always_goes_is_said_by_each_form():
    assert _plain(pp.what_goes_html(_plan(), "demo", model=False)) == "Holds The workspace"
    assert _plain(pp.what_goes_html(_plan(fixture=True), "demo", model=False)) == \
        "Holds The workspace, with its gene fixture"
    words = _plain(pp.what_goes_html(_plan(), f"demo{HOSTILE}", model=True))
    assert words.startswith("Model Its whole run: 2 saved files and its training logs "
                            "Workspace demo")
    assert words.endswith(", always included")
    assert HOSTILE not in pp.what_goes_html(_plan(), f"demo{HOSTILE}", model=True)


def test_size_follows_the_boxes_as_they_are():
    """The size the boxes as they are hold, the size and its unit one unit (DR-6, LR3c)."""
    for kw, words in (({"sources": False}, "582 MB"), ({"sources": True}, "994 MB, with the source files"),
                      ({"sources": False, "ancestors": False}, "442 MB")):
        key, value = pp.size_row(_plan(), **kw)
        assert (key, _plain(value)) == ("Size", words)
        assert any(unit.startswith(words.split(",")[0]) for unit in _units(value)), value


def test_the_source_files_box_says_its_files_or_why_it_cannot_be_ticked(monkeypatch):
    box = pp.sources_box(_plan(), control="shep-ds-pkg-sources")
    assert box.shown and box.interactive
    assert _plain(box.html) == "The 2 files it was built from, as kept here: 412 MB."
    none = pp.sources_box(_plan(sources={}, sources_cause="It names no source files."),
                          control="c")
    assert not none.interactive and _plain(none.html) == "○ It names no source files."
    monkeypatch.delenv("SHEPHERD_SOURCES_DIR", raising=False)
    from src.config import server_settings

    monkeypatch.setattr(server_settings, "sources_directory",
                        lambda environ=None: server_settings.Setting(
                            variable="SHEPHERD_SOURCES_DIR", value=None, unset=True,
                            problem="not set"))
    folder = pp.sources_box(_plan(sources_cause="not set"), control="shep-ds-pkg-sources")
    assert not folder.interactive and 'data-why="sources_dir"' in folder.html
    assert 'data-for="shep-ds-pkg-sources"' in folder.html


def test_the_ancestors_box_says_their_cost_and_what_leaving_them_out_does():
    ticked = pp.ancestors_box(_plan(), ticked=True)
    assert ticked.shown and ticked.interactive
    assert _plain(ticked.html) == "Its base run: 3 saved files, 140 MB"
    unticked = _plain(pp.ancestors_box(_plan(), ticked=False).html)
    assert unticked == f"Its base run: 3 saved files, 140 MB ▲ {pp.ANCESTORS_LEFT_OUT}"
    two = _plan(runs=(BASE, ("gatv2", "20261129-091000_disease_cd34ef"), TUNED),
                ancestor_runs=(BASE, ("gatv2", "20261129-091000_disease_cd34ef")),
                ancestor_files=5, ancestor_bytes=180_000_000)
    assert _plain(pp.ancestors_box(two, ticked=True).html) == \
        "2 earlier runs: 5 saved files, 180 MB"


def test_the_best_weights_line_shows_only_while_their_run_does_not_go():
    """The owner's default (I.10 Q1), as the owner settled it on 2026-12-06 (D3): allowed, said
    with the file (a token) and its run (its time one unit) and that Continue of the model will
    be refused there, the lead closed by "Details ›" (the review of ce5406a, RV-4: the message
    shape); under it each continuation of the other server: Continue refused, never run from
    other weights; Branch, and Fine-tune only for a base (RV-1: a fine-tuned model is no
    Fine-tune's parent on any server), not affected. Each name escaped, filled in once."""
    plan = _plan(best_weights_in=BASE, best_weights_file="model-03.pt", stage="finetune")
    assert "best weights" not in pp.ancestors_box(plan, ticked=True).html
    html = pp.ancestors_box(plan, ticked=False).html
    lead = ("▲ Continuing this model will be refused there: its best weights, model-03.pt in base "
            "· GATv2 2026-11-28 10:15, stay here.")
    assert (f"{lead} Details › Continue {pp.BEST_WEIGHTS_CONTINUE} "
            f"Branch {pp.BEST_WEIGHTS_OWN}") in _plain(html)
    assert "Fine-tune " + pp.BEST_WEIGHTS_OWN not in _plain(html)
    # The lead within the skill's 20 words (the run's words count as written).
    assert len(_plain(lead).split()) <= 20
    # A base (an extended base) can be fine-tuned from: its rows name Fine-tune too.
    base = pp.ancestors_box(_plan(best_weights_in=BASE, best_weights_file="model-03.pt",
                                  stage="base"), ticked=False).html
    assert _plain(base).endswith(f"Branch {pp.BEST_WEIGHTS_OWN} Fine-tune {pp.BEST_WEIGHTS_OWN}")
    # Its stage not recorded: Fine-tune is not named.
    assert "Fine-tune " + pp.BEST_WEIGHTS_OWN not in _plain(
        pp.best_weights_line(BASE, "model-03.pt"))
    # The file one unit: moved to the next line whole, never "model" / "-03.pt" (the walk's
    # token-break).
    assert str(r.ident_html("model-03.pt")) in html
    # The run's date and time one unit that parts only between them (LR-D1, LR2a).
    assert ('<span class="shep-unit"><span class="shep-nowrap">2026-11-28</span> '
            '<span class="shep-nowrap">10:15,</span></span>') in html
    elsewhere = _plan(runs=(TUNED,), ancestor_runs=(), ancestor_files=0, ancestor_bytes=0,
                      best_weights_in=("gatv2", "20261101-000000_other_aaaaaa"),
                      best_weights_file="last.pt")
    assert "last.pt in other · GATv2" in _plain(pp.ancestors_box(elsewhere, ticked=True).html)
    # A file name is literal text, and a name that reads as a placeholder is never filled in.
    odd = pp.best_weights_line(BASE, f"{{run}}{HOSTILE}.pt")
    assert HOSTILE not in odd and "{run}" in _plain(odd)
    assert _plain(odd).count("base · GATv2") == 1


def test_without_runs_to_carry_there_is_no_box_and_the_row_says_why():
    base = _plan(runs=(TUNED,), ancestor_runs=(), ancestor_files=0, ancestor_bytes=0)
    box = pp.ancestors_box(base, ticked=True)
    assert not box.shown and _plain(box.html) == pp.BASE_MODEL
    other = pp.ancestors_box(_plan(runs=(TUNED,), ancestor_runs=(), ancestor_files=0,
                                   ancestor_bytes=0, base_elsewhere=f"other{HOSTILE}"),
                             ticked=True)
    assert _plain(other.html).startswith("▲ Its base is in workspace other")
    assert HOSTILE not in other.html
    from src.kg.package_format import Generation

    grey = Generation(layout="gatv2", run="r", task=None, stage="base", operation="new",
                      family_id=None, dataset_fingerprint=None, parent_run=None,
                      parent_sha256=None, files=2, checkpoints=())
    recorded = pp.ancestors_box(_plan(runs=(TUNED,), ancestor_runs=(), ancestor_files=0,
                                      ancestor_bytes=0, beyond=((None, grey), (None, grey))),
                                ticked=True)
    assert _plain(recorded.html) == "2 earlier runs not on this server: recorded, not carried."
    chain = pp.ancestors_box(_plan(beyond=(("other-ws", grey),)), ticked=True)
    assert _plain(chain.html).endswith("And 1 earlier run in workspace other-ws: recorded, not "
                                       "carried.")


def _registry(monkeypatch, *, unset: bool):
    from src.config import server_settings

    monkeypatch.setattr(server_settings, "cohort_registry",
                        lambda environ=None: server_settings.Setting(
                            variable="SHEPHERD_REGISTRY", value=None if unset else "/r",
                            unset=unset, problem="refused"))


def test_the_results_box_is_dimmed_with_the_registrys_phrase_without_one(monkeypatch):
    _registry(monkeypatch, unset=True)
    box = pp.results_box(_plan(results_cause=packages.NEEDS_REGISTRY), ancestors=True,
                         ticked=False, control="shep-mp-export-results")
    assert not box.interactive and _plain(box.html) == "○ Needs a results registry"
    assert 'data-for="shep-mp-export-results"' in box.html
    _registry(monkeypatch, unset=False)
    box = pp.results_box(_plan(results_cause="Refused."), ancestors=True, ticked=False,
                         control="c")
    assert not box.interactive and _plain(box.html) == "○ Results registry not usable"


def test_the_results_box_says_what_goes_what_stays_and_the_duty_line(monkeypatch):
    from src.config import server_settings

    monkeypatch.setattr(server_settings, "cohort_registry",
                        lambda environ=None: server_settings.Setting(
                            variable="SHEPHERD_REGISTRY", value="/r", unset=False, problem=None))
    carried = packages.CarriedResults(reports=4, versions=2, size_bytes=18_000_000, files=9,
                                      staying={"not_kept": 1})
    plan = _plan(results={True: carried})
    off = pp.results_box(plan, ancestors=True, ticked=False, control="c")
    assert off.interactive and _plain(off.html) == pp.RESULTS_OFF
    on = _plain(pp.results_box(plan, ancestors=True, ticked=True, control="c").html)
    assert on == ("4 test results, measured on 2 data versions: 18 MB 1 more has no kept report "
                  f"and stays here. ▲ {pp.RESULTS_DUTY}")
    nothing = packages.CarriedResults(0, 0, 0, 0, {"unchecked": 2})
    words = _plain(pp.results_box(_plan(results={True: nothing}), ancestors=True, ticked=True,
                                  control="c").html)
    assert words == (f"{pp.NO_RESULTS_HERE} 2 more do not pass their checks here and stay.")
    cause = pp.results_box(_plan(results_cause="The report is larger than a package takes."),
                           ancestors=True, ticked=True, control="c")
    assert cause.interactive and _plain(cause.html).startswith("✕ The report is larger")


def test_the_transfer_folder_is_shown_by_its_names_never_its_path(monkeypatch):
    facts = packages.FolderFacts(1, 31_200_000_000, True, False, f"ST{HOSTILE}", "shepherd")
    html = pp.folder_words(facts)
    assert _plain(html).startswith("Drive ST") and _plain(html).endswith(
        ", folder shepherd · 31.2 GB free") and HOSTILE not in html
    assert _plain(pp.folder_words(replace(facts, drive_name="STICK", folder_name="STICK"))) == \
        "Drive STICK · 31.2 GB free"
    assert _plain(pp.folder_words(replace(facts, drive_name=None, own_disk=True))) == \
        "Folder shepherd · 31.2 GB free"
    monkeypatch.setattr(pp, "SHOW_FOLDER_NAMES", False)          # the one-line change
    assert _plain(pp.folder_words(facts)) == "31.2 GB free"


def _units(html: str) -> list:
    """The words of each outermost unit a line never breaks inside (``shep-unit``), in order."""
    out, depth, at = [], 0, None
    for found in re.finditer(r"<(/?)span\b([^>]*)>", html):
        closing, attrs = found.group(1), found.group(2)
        if not closing:
            depth += 1
            if at is None and 'class="shep-unit' in attrs:
                at = (depth, found.end())
        else:
            if at is not None and depth == at[0]:
                out.append(_plain(html[at[1]:found.start()]))
                at = None
            depth -= 1
    return out


def test_the_free_space_and_a_next_steps_place_are_each_one_unit():
    """LR3c (the design review of LR2, DR-6, the package panel's part): at 320 CSS px the folder's
    free space broke between its number and its unit ("transfer · 6.2" / "GB free"), drawn as
    plain words; it is one unit now (`renderers.bound_html`). A next step's GUI place is one unit
    given by the step's own data (`package_panel.NEXT_PLACES`, `renderers.place_unit`), closed by
    the stop after it, never found in the words by a search (`_place` and Datasets' `_gui`)."""
    facts = packages.FolderFacts(1, 6_200_000_000, True, False, "STICK", "shepherd")
    assert any(unit.startswith("6.2 GB") for unit in _units(pp.folder_words(facts))), \
        _units(pp.folder_words(facts))
    failed = pp.export_ended_html(_failed("package_export", "not_writable", "the folder cannot "
                                                                            "be written."))
    assert "Settings › Data locations." in _units(failed), _units(failed)
    assert "Datasets › Sources," in _units(pp.export_ended_html(
        _failed("package_export", "kept_source", "a source is not kept.")))


def test_a_failures_lead_says_its_plain_words_and_its_reference_only_under_details():
    """LR3c (the skill's §5: plain words first, a code only in a trailing Ref, consistent with
    Models' rows, `renderers.reason_lead`): an import or export that failed on a checkpoint it
    cannot read led with the whole first sentence, "Not imported: …: the file cannot be read as
    a checkpoint; Ref: UnpicklingError."; the lead now ends with the plain words, and the
    reference is a Ref row of its own under Details, never the loader's text."""
    words = ("the run gatv2 2026-12-01 08:00, best.pt: the file cannot be read as a checkpoint; "
             "Ref: UnpicklingError.")
    for kind, ended, verb in (("package_import", pp.import_ended_html, "Not imported"),
                              ("package_export", pp.export_ended_html, "Not exported")):
        said = _plain(ended(_failed(kind, "unreadable", words)))
        lead = said.split(" Details ›")[0]
        assert lead.startswith(f"✕ {verb}: the run gatv2 2026-12-01 08:00, best.pt: the file "
                               "cannot be read as a checkpoint. "), said
        assert "Ref" not in lead and "UnpicklingError" not in lead and ";" not in lead, said
        assert "Why The run gatv2 2026-12-01 08:00, best.pt: the file cannot be read as a " \
               "checkpoint. Ref UnpicklingError Job" in said, said


def test_the_transfer_folder_row_warns_on_the_servers_own_disk_and_never_refuses():
    own = _plan(folder=packages.FolderFacts(1, 31_200_000_000, True, True, None, "transfer"))
    key, value = pp.transfer_row(own)
    assert key == "Transfer folder"
    assert _plain(value) == f"Folder transfer · 31.2 GB free ▲ {pp.OWN_DISK_EXPORT}"
    stuck = _plan(folder=packages.FolderFacts(1, 9, False, False, "STICK", "shepherd"))
    assert _plain(pp.transfer_row(stuck)[1]).endswith("✕ The service cannot write to it.")


def test_a_transfer_folder_not_there_now_says_its_step_then_look_again(monkeypatch):
    from src.config import server_settings

    monkeypatch.setattr(server_settings, "transfer_directory",
                        lambda environ=None: server_settings.Setting(
                            variable="SHEPHERD_TRANSFER_DIR", value="/media/x", unset=False,
                            problem=server_settings.TRANSFER_DIR_NOT_THERE,
                            missing=True))
    _key, value = pp.transfer_row(_plan(folder=None,
                                        folder_cause=server_settings.TRANSFER_DIR_NOT_THERE))
    assert _plain(value) == ("○ Not there now. Plug in its drive on the server, or choose another "
                             "folder in Settings › Data locations. Look again")
    assert 'data-act="look"' in value and "/media/x" not in value


def test_the_names_note_is_its_rule_until_the_reader_changes_a_name_it_refuses():
    assert _plain(pp.name_note_html({}, False)) == pp.NAME_NOTE
    problems = {packages.NAME: f"A package named a{HOSTILE} is in the transfer folder. Choose a "
                               "new name."}
    assert _plain(pp.name_note_html(problems, False)) == pp.NAME_NOTE
    touched = pp.name_note_html(problems, True)
    assert _plain(touched).startswith("✕ A package named a") and HOSTILE not in touched


def test_the_footers_line_is_its_first_cause_in_e5s_order(monkeypatch):
    allowed = {"allowed": True}
    usable, line = pp.export_need({}, access=allowed, slot=None, control="shep-ds-pkg-go")
    assert usable and line == ""
    usable, line = pp.export_need({packages.TRANSFER: "not set", packages.NAME: "x"},
                                  access={"allowed": False}, slot=None, control="b")
    assert not usable and "Operator controls only" in _plain(line) and "🔒" in line
    taken = {packages.NAME: "A package named demo-1 is in the transfer folder. Choose a new name.",
             packages.SPACE: "Needs 674 MB free there, 512 MB is free."}
    assert _plain(pp.export_need(taken, access=allowed, slot=None, control="b",
                                 name="demo-1")[1]) == "○ Choose a new name first."
    assert _plain(pp.export_need({packages.NAME: "x"}, access=allowed, slot=None, control="b",
                                 name="")[1]) == "○ Name the package first."
    assert _plain(pp.export_need({packages.NAME: "x"}, access=allowed, slot=None, control="b",
                                 name="Bad Name")[1]) == "○ Correct the name first."
    assert _plain(pp.export_need({packages.SPACE: taken[packages.SPACE]}, access=allowed,
                                 slot=None, control="b")[1]) == \
        "○ Needs 674 MB free there, 512 MB is free."
    assert _plain(pp.export_need({packages.TRANSFER: packages.NOT_WRITABLE}, access=allowed,
                                 slot=None, control="b")[1]) == f"○ {packages.NOT_WRITABLE}"
    slot = {"kind": "package_import", "noun": "A package import", "status": "running"}
    assert _plain(pp.export_need({}, access=allowed, slot=slot, control="b")[1]) == \
        "○ A package import is running."
    from src.config import server_settings

    monkeypatch.setattr(server_settings, "transfer_directory",
                        lambda environ=None: server_settings.Setting(
                            variable="SHEPHERD_TRANSFER_DIR", value=None, unset=True,
                            problem="not set"))
    usable, line = pp.export_need({packages.TRANSFER: "not set", **taken}, access=allowed,
                                  slot=slot, control="shep-ds-pkg-go")
    assert not usable and _plain(line) == "○ Needs a transfer folder"


# =============================================================================
# The shared renderers
# =============================================================================
def test_one_stage_list_for_every_data_job():
    html = r.stage_list_html([("A", "done"), (f"B{HOSTILE}", "running"), ("C", "waiting"),
                              ("D", "an unknown state")], label="Stages", under="<i>u</i>")
    assert html.startswith('<ol class="shep-ds-stages" aria-label="Stages">')
    assert r.status_mark("ok", "A") in html and HOSTILE not in html
    assert r.status_mark("running", f"B{HOSTILE}") + "<i>u</i>" in html
    assert '<span class="shep-ds-wait">C</span>' in html and \
        '<span class="shep-ds-wait">D</span>' in html
    assert r.status_mark("stopping", "B") in r.stage_list_html([("B", "stopping")])


def test_the_builds_stages_are_drawn_by_the_shared_list():
    from src.webui.components import build_form as bf

    html = bf.stages_html({"status": "running", "progress": {"stage": "parsing"}})
    assert html.startswith('<ol class="shep-ds-stages" aria-label="Build stages">')
    assert html.count('class="shep-ds-wait"') == 4


def test_one_bar_drawn_only_for_a_declared_total():
    assert r.progress_bar_html(1, 4) == ('<span class="shep-ds-prog" role="presentation">'
                                         '<span style="width: 25.0%"></span></span>')
    for done, total in ((1, None), (1, 0), (None, 4), (True, 4), (1, True)):
        assert r.progress_bar_html(done, total) == "", (done, total)
    assert 'width: 100.0%' in r.progress_bar_html(9, 4)


def test_a_runs_words_keep_its_date_and_time_one_unit():
    html = r.run_words_html("gatv2", "20261129-091000_disease_cd34ef")
    # The fact after the separator one unit too, the separator the shared one (lane P5-D, the
    # walk's chain-break and sep-end).
    # LR2a: each fact a unit (`renderers.chain_html`), the date and time one unit inside it
    # that parts only between them, never a `nowrap` bar drawn past its box.
    assert html == (f'<span class="shep-fact">disease</span>{r.SEP}<span class="shep-fact">GATv2 '
                    '<span class="shep-unit"><span class="shep-nowrap">2026-11-29</span> '
                    '<span class="shep-nowrap">09:10</span></span></span>')
    assert HOSTILE not in r.run_words_html("gatv2", f"20261129-091000_{HOSTILE}")


@pytest.mark.parametrize("measured, line, row", [
    ({"where": "here"}, "", "On this server"),
    ({"where": "another_server", "package": "demo-disease-20261202",
      "imported_at": "2026-12-02T08:10:00Z"}, "Measured on another server",
     "On another server: package demo-disease-20261202, imported 2026-12-02 08:10 UTC"),
    ({"where": "cannot_be_verified"}, "○ Where measured: cannot be verified",
     "○ Cannot be verified"),
    (None, "○ Where measured: cannot be verified", "○ Cannot be verified"),
    ({"where": "a state no reader gives"}, "○ Where measured: cannot be verified",
     "○ Cannot be verified"),
])
def test_one_builder_says_where_a_result_was_measured(measured, line, row):
    assert _plain(r.measured_html(measured)) == line
    assert _plain(r.measured_html(measured, row=True)) == row


def test_the_builder_reads_record_measured_as_every_surface_gets_it():
    """Item 4 of lane P5-0: the one read of one record (`record_states.record_measured`) drawn
    by the one builder: a record naming no run was measured here (quiet), a run its group does
    not hold cannot be verified, a mark's answer names its package."""
    from src.api.services.record_states import record_measured

    group = {"measured": {"r1": {"where": "another_server", "package": "p-1",
                                 "imported_at": "2026-12-02T08:10:00Z", "revision": None}}}
    assert r.measured_html(record_measured(group, None)) == ""
    assert _plain(r.measured_html(record_measured(group, "r2"))) == \
        "○ Where measured: cannot be verified"
    assert _plain(r.measured_html(record_measured(None, "r1"))) == \
        "○ Where measured: cannot be verified"
    assert _plain(r.measured_html(record_measured(group, "r1"), package=True)) == \
        "Measured on another server · package p-1"


def test_where_measured_names_the_package_in_its_pieces_and_escapes_it():
    measured = {"where": "another_server", "package": f"p{HOSTILE}", "imported_at": "bad"}
    line = r.measured_html(measured, package=True)
    assert _plain(line).startswith("Measured on another server · package p") and HOSTILE not in line
    # The sentence wraps at its spaces (checkpoint A's answers, EXEMPT-1 (b): in Results' name
    # cell it never widens the column); the package after one separator, a unit of its own.
    assert line.startswith(f'<p class="shep-measured">{r.MEASURED_ELSEWHERE}{r.SEP}')
    assert "shep-nowrap" not in line
    assert _plain(r.measured_html(measured, row=True)).startswith("On another server: package p")
    assert "imported" not in _plain(r.measured_html(measured, row=True))
    assert _plain(r.measured_html(measured)) == "Measured on another server"


def test_the_recorded_results_count_where_they_were_measured():
    text = r.recorded_tests_text(r.RecordedTests("records", 3, contested=0, imported=2,
                                                 where_unknown=1))
    assert text == ("Recorded results: 3 · 2 measured on another server, where 1 was measured "
                    "cannot be verified")
    assert r.recorded_tests_text(r.RecordedTests("records", 3, contested=0, where_unknown=2))\
        .endswith("where 2 were measured cannot be verified")
    assert r.recorded_tests_text(r.RecordedTests("records", 3, contested=0)) == \
        "Recorded results: 3"


def test_a_source_file_a_package_added_reads_from_a_package():
    assert r.acquired_words([{"method": "server_file", "locator": "demo-1/sources/mondo.owl"}]) \
        == "From a package"
    assert r.acquired_words([{"method": "server_file", "locator": "mondo.owl"}]) == \
        "From the import folder"
    assert r.acquired_words([{"method": "server_file", "locator": "p/sources/x"},
                             {"method": "download"}]) == "Downloaded"


def test_a_marked_lines_rows_close_its_line_behind_details():
    html = r.marked_line("warn", f"1 file{HOSTILE}", rows=[("MONDO", r.e(HOSTILE))], keep="j")
    assert HOSTILE not in html and 'data-keep="j"' in html
    assert _plain(html).startswith("▲ 1 file") and "Details › MONDO" in _plain(html)
    assert r.marked_line("warn", "<b>x</b>", words_html=True).count("<b>x</b>") == 1


# =============================================================================
# The shared styles
# =============================================================================
def _css(text: str):
    """A sheet's rules as ``(selector, body)``, its comments dropped."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return [(sel.strip(), body) for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", text)]


def _css_rules(selector_part: str):
    from src.webui.style import SHELL_CSS

    return [(sel, body) for sel, body in _css(SHELL_CSS) if selector_part in sel]


def test_the_grey_generation_has_a_dotted_look_no_other_node_has_over_its_contrast():
    """I.4 (PK2-UX-2): a dotted border no other class draws, the panel's grey ground, the
    secondary text at 4.5:1 or more, the border at 3:1 or more there and on the panel, no hover
    fill and no pointer."""
    from src.webui.style import SHELL_CSS
    from tests.unit.test_webui_button_contrast import _resolve, _tokens, contrast

    rules = _css_rules("shep-fam-gone")
    gone = next(body for sel, body in rules if ".shep-fam-node.shep-fam-gone:hover" in sel)
    decls = {k.strip(): v.strip() for k, _, v in (d.partition(":") for d in gone.split(";"))
             if k.strip()}
    tokens = _tokens()
    border = _resolve(decls["border"].split()[-1], tokens)
    ground = _resolve(decls["background"], tokens)
    text = _resolve(decls["color"], tokens)
    assert "dotted" in decls["border"] and decls["cursor"] == "default"
    assert contrast(text, ground) >= 4.5
    assert contrast(border, ground) >= 3.0 and contrast(border, _resolve("var(--shep-panel)",
                                                                         tokens)) >= 3.0
    dotted = [sel for sel, body in _css(SHELL_CSS) if "dotted" in body]
    assert dotted == [next(sel for sel, _b in rules if ":hover" in sel)], dotted


def test_the_roomy_cell_draws_no_name_break_and_the_package_pieces_are_unscoped():
    from src.webui.style import CELL_ROOMY, FIT, ROOMY_ATTR, SHELL_CSS

    assert f".{FIT}[{ROOMY_ATTR}] .shep-tbl :is(td, th) .{CELL_ROOMY} wbr {{ display: none; }}" \
        in SHELL_CSS
    for selector in (".shep-ds-stages {", ".shep-ds-prog {", ".shep-pk-prog {", ".shep-measured {",
                     "button.shep-pk-link {"):
        assert selector in SHELL_CSS, selector
    from src.webui.components import build_form as bf
    from src.webui.components import sources_view as sv

    assert ".shep-ds-stages {" not in bf.PAGE_CSS and ".shep-ds-prog {" not in sv.PAGE_CSS


_STYLE_JS = r"""
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  await page.goto(process.argv[2]);
  const out = await page.evaluate(() => {
    const lines = (sel) => {
      const el = document.querySelector(sel); const r = document.createRange();
      r.selectNodeContents(el);
      const tops = new Set([...r.getClientRects()].filter((q) => q.width > 0)
        .map((q) => Math.round(q.top)));
      return tops.size; };
    const gone = getComputedStyle(document.querySelector('.shep-fam-gone'));
    return { roomy: lines('#roomy .shep-cell-roomy'), narrow: lines('#narrow .shep-cell-roomy'),
             when: lines('#when .shep-nowrap'), border: gone.borderTopStyle, cursor: gone.cursor,
             ground: gone.backgroundColor };
  });
  await page.hover('.shep-fam-gone');
  out.hovered = await page.evaluate(
    () => getComputedStyle(document.querySelector('.shep-fam-gone')).backgroundColor);
  console.log(JSON.stringify(out));
  await browser.close();
})();
"""


def test_the_shared_styles_hold_in_the_browser(tmp_path):
    """Under the shell's sheet: a package name in a roomy cell is one line while its table has
    the room and breaks before its own separators in the same cell without it; a run's time stays
    one unit in a box too narrow for the words; the grey generation is dotted, takes no pointer
    and no hover fill."""
    from src.webui.style import SHELL_CSS
    from tests.fixtures.browser import node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    name = r.name_pieces_html("lab-a-disease-model-20261202-from-the-other-hospital")
    cell = (f'<table class="shep-tbl"><tr><td><span class="shep-cell-roomy">{name}</span></td>'
            f"</tr></table>")
    node = (f'<div class="shep-fam"><div class="shep-fam-node shep-fam-gone">'
            f'<span class="shep-fam-ln">{r.status_mark("neutral", pp.NOT_HERE)}</span></div></div>')
    page = tmp_path / "styles.html"
    page.write_text(
        f'<!doctype html><html><head><meta charset="utf-8"><style>{SHELL_CSS}</style></head><body>'
        f'<div class="shep-fit" data-shep-roomy id="roomy" style="width: 140px">{cell}</div>'
        f'<div class="shep-fit" id="narrow" style="width: 140px">{cell}</div>'
        f'<div id="when" style="width: 90px">{r.run_words_html(*BASE)}</div>{node}'
        f"</body></html>", encoding="utf-8")
    seen = run_node(_STYLE_JS, tmp_path, page.as_uri())
    assert seen["roomy"] == 1 and seen["narrow"] > 1, seen
    assert seen["when"] == 1, seen
    assert seen["border"] == "dotted" and seen["cursor"] == "default", seen
    assert seen["hovered"] == seen["ground"], seen


# =============================================================================
# A refused job records its reason (`package_transfer.record_refusal`)
# =============================================================================
def test_a_refusal_is_recorded_with_its_reason_as_the_jobs_cause(tmp_path):
    from src.evaluation.package_transfer import REFUSAL_ITEM, TransferRefused, record_refusal
    from src.utils.job_progress import JobOrphaned, JobProgress, read_progress

    path = tmp_path / "package_export-20261202-074000-ab12cd.progress.json"
    progress = JobProgress(path)
    record_refusal(progress, TransferRefused("the drive is full.", reason="no_space",
                                             stage="copying"))
    item = read_progress(path)["items"][REFUSAL_ITEM]
    assert (item["level"], item["reason"], item["cause"]) == ("refused", "the drive is full.",
                                                              "no_space")
    record_refusal(None, TransferRefused("x.", reason="usage", stage="checking"))   # by hand

    class Orphaned:
        def item(self, *args, **kwargs):
            raise JobOrphaned("gone")

    record_refusal(Orphaned(), TransferRefused("x.", reason="usage", stage="checking"))


@pytest.mark.parametrize("script, verb", [("export_package", "export_package"),
                                          ("import_package", "import_package")])
def test_both_scripts_record_the_refusal_they_print(script, verb, tmp_path, monkeypatch):
    import importlib.util

    from src.evaluation import package_transfer
    from src.utils.job_progress import read_progress

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(f"_{script}", root / "scripts" / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def refuse(request, progress=None):
        raise package_transfer.TransferRefused("the drive was removed or replaced.",
                                               reason="drive_gone", stage="copying")

    monkeypatch.setattr(package_transfer, verb, refuse)
    monkeypatch.setattr(module, "_request", lambda args: type("R", (), {
        "name": "p", "transfer_dir": tmp_path, "job_id": "j", "package_dir": tmp_path,
        "registry": None})())
    progress = tmp_path / "package_export-20261202-074000-ab12cd.progress.json"
    argv = (["--transfer-dir", str(tmp_path), "--device", "1", "--name", "p", "--contents",
             "workspace", "--workspace-dir", str(tmp_path), "--workspace-name", "w",
             "--fingerprint", "a" * 64] if script == "export_package" else
            ["--package-dir", str(tmp_path), "--manifest-sha256", "a" * 64, "--workspaces-root",
             str(tmp_path), "--name", "w"])
    assert module.main([*argv, "--progress-file", str(progress)]) == module.EXIT_REFUSED
    item = read_progress(progress)["items"][package_transfer.REFUSAL_ITEM]
    assert item["cause"] == "drive_gone"


# =============================================================================
# The review fixes of 2026-12-02 (lane P5-fix)
# =============================================================================
def test_a_close_names_the_job_and_its_phase_and_dismisses_only_that():
    """Review UX-7, P5-R3: one key for what a Close dismissed, on either page: the job's run
    while it runs, its end once it ended; nothing for no job."""
    running = _job(status="running")
    stopping = _job(status="stopping")
    done = _job(status="completed")
    failed = _job(status="failed")
    assert pp.shown_key(None) is None and pp.shown_key({"status": "running"}) is None
    key = running["job_id"]
    assert pp.shown_key(running) == pp.shown_key(stopping) == f"{key}:running"
    assert pp.shown_key(done) == pp.shown_key(failed) == f"{key}:ended"
    ran, ended = pp.closing(None, f"{key}:running"), pp.closing(None, f"{key}:ended")
    assert pp.dismissed(running, ran) and not pp.dismissed(done, ran)
    assert pp.dismissed(done, ended) and not pp.dismissed(running, ended)
    assert not pp.dismissed(done, {key: key}) and not pp.dismissed(done, None)
    assert not pp.dismissed({**done, "job_id": "other"}, ended)
    # The record is the one `closing` writes: a bare key is no record.
    assert not pp.dismissed(done, f"{key}:ended")


def test_the_close_record_keeps_each_jobs_close_apart():
    """Review RC-N1: what Close put away is kept per job (its id → the phase shown), so a Close
    or a publish of one job never undoes another's: Datasets settles the latest package job of
    either kind, Models the latest export, and one slot shared by both lost the other page's
    Close. A later phase of a job replaces only that job's entry; something that is no job's
    display leaves the record as it is; the record given is never changed in place."""
    export = _job(status="completed")
    imported = _job(kind="package_import", status="completed")
    record = pp.closing(None, pp.shown_key(export))
    after = pp.closing(record, pp.shown_key(imported))
    assert record == {export["job_id"]: pp.shown_key(export)}
    assert pp.dismissed(export, after) and pp.dismissed(imported, after)
    # The import's run closed, then its end: the end replaces the run, the export's stays.
    running = {**imported, "status": "running"}
    later = pp.closing(pp.closing(record, pp.shown_key(running)), pp.shown_key(imported))
    assert later == {export["job_id"]: pp.shown_key(export),
                     imported["job_id"]: pp.shown_key(imported)}
    assert not pp.dismissed(running, later) and pp.dismissed(export, later)
    for nothing in (None, "", "no-phase", 7):
        assert pp.closing(after, nothing) == after
    assert pp.closing("j:ended", None) == {} and pp.closing(["x"], "j:ended") == {"j": "j:ended"}


def test_the_running_jobs_one_footer_on_both_pages():
    """Review UX-12: Cancel (gated; dimmed while a cancel is under way) and what a cancel
    removes (its words, the shared action foot's), or D8's phrase keyed to Cancel for a
    request it refuses."""
    cancel, line = pp.job_foot(_job(status="running"), allowed=True, control="c")
    assert cancel == {"visible": True, "value": pp.CANCEL_EXPORT, "interactive": True}
    assert line == f'<p class="shep-note">{r.e(pp.CANCEL_EXPORT_NOTE)}</p>'
    cancel, line = pp.job_foot(_job(kind="package_import", status="running"), allowed=True,
                               control="c")
    assert cancel["value"] == pp.CANCEL_IMPORT and pp.CANCEL_IMPORT_NOTE in line
    cancel, line = pp.job_foot(_job(status="stopping"), allowed=True, control="c")
    assert cancel["interactive"] is False and line == ""
    cancel, line = pp.job_foot(_job(status="running"), allowed=False, control="c")
    assert cancel["interactive"] is False and cancel["value"].startswith("🔒")
    assert 'data-for="c"' in line and "Operator controls only" in _plain(line)


def test_done_facts_read_no_package_list_for_a_request_d8_refuses(monkeypatch, tmp_path):
    """Review P5-R2 (E.8): the done state's size is the transfer folder's listing, read only
    for a request D8 allows; whether the folder it wrote in is the server's own disk is its
    stat (no package read), for any viewer."""
    from types import SimpleNamespace

    from src.api.services import server_lists

    listed = []
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(tmp_path))
    monkeypatch.setattr(server_lists, "list_packages", lambda **k: listed.append(1) or
                        SimpleNamespace(items=[SimpleNamespace(name="p", size_bytes=7)]))
    monkeypatch.setattr(packages, "folder_facts",
                        lambda folder, environ=None: SimpleNamespace(own_disk=True))
    job = _job(status="completed", inputs={"package": "p", "transfer_dir": str(tmp_path)})
    assert pp.done_facts(job, listed=False) == {"size_bytes": None, "own_disk": True}
    assert listed == []
    assert pp.done_facts(job) == {"size_bytes": 7, "own_disk": True} and listed == [1]
    assert pp.done_facts(_job(status="completed", inputs={"package": "q"}), listed=False) == {
        "size_bytes": None, "own_disk": False}


def test_one_transfer_folder_rule_dims_both_openers(monkeypatch, tmp_path):
    """Review P5-R4: unset, or set and not usable, its notice; usable or only unplugged (not
    there now), none: the opener stays usable and the form says it."""
    monkeypatch.delenv("SHEPHERD_TRANSFER_DIR", raising=False)
    assert pp.transfer_notice()["key"] == "transfer_dir"
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(tmp_path / "gone" / "shepherd"))
    assert pp.transfer_notice() is None
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(tmp_path))
    assert pp.transfer_notice() is None
    from src.webui.components import datasets_packages as dp

    assert dp.transfer_notice is pp.transfer_notice


def test_an_imports_added_runs_in_their_records_order():
    """Review UX-2: what "Show it in Models ›" hands over, the runs an import added."""
    job = _job(kind="package_import", status="completed", progress={"items": {
        "run:gatv2/b": {"level": "added"}, "run:gatv2/a": {"level": "already_here"},
        "run:gatv2/c": {"level": "added"}, "results": {"level": "added"}}})
    assert pp.added_runs(job) == ["gatv2/b", "gatv2/c"]
    assert pp.added_runs(None) == [] and pp.added_runs(_job(progress={})) == []


def test_the_import_header_names_the_drive_and_folder_never_a_path(monkeypatch):
    """Review UX-4 (PKM-07's default): the import form's header says which drive and folder
    it read, each name in its own pieces and escaped; the folder's own name from its setting
    where it cannot be read; "from the transfer folder" with neither, or with the switch
    off."""
    drive = packages.FolderFacts(device=1, free_bytes=10, writable=True, own_disk=False,
                                 drive_name="STICK", folder_name="shepherd")
    own = replace(drive, own_disk=True, drive_name=None)
    assert _plain(pp.import_side(drive)) == "Drive STICK, folder shepherd"
    assert _plain(pp.import_side(own)) == "Folder shepherd"
    assert _plain(pp.import_side(None, "shepherd")) == "Folder shepherd"
    assert _plain(pp.import_side()) == pp.IMPORT_SIDE
    assert "/" not in _plain(pp.import_side(None, "shepherd"))
    hostile = pp.import_side(replace(drive, drive_name=HOSTILE))
    assert HOSTILE not in hostile and "&lt;img" in hostile
    assert _plain(pp.folder_words(drive)) == "Drive STICK, folder shepherd · 10 bytes free"
    monkeypatch.setattr(pp, "SHOW_FOLDER_NAMES", False)
    assert _plain(pp.import_side(drive)) == pp.IMPORT_SIDE
    assert _plain(pp.folder_words(drive)) == "10 bytes free"


def test_a_jobs_steps_are_numbered_under_its_lead_and_escaped():
    """Review UX-13: the shared job state's steps (`renderers.job_state_html`), the notice's
    numbered list on the words' edge; escaped unless built by the renderers."""
    html = r.job_state_html("completed", "Done.", steps=(HOSTILE, "Second."))
    assert html.startswith('<div class="shep-nb shep-nb-ok">')
    assert '<ol class="shep-nb-steps"><li>&lt;img' in html and HOSTILE not in html
    assert r.job_state_html("completed", "Done.") == (
        '<p class="shep-reason shep-ds-job">' + r.status_mark("ok", "Done.") + "</p>")


@pytest.mark.parametrize("refused", ["too_many_open_files", "permission", "other"])
def test_a_package_job_refused_by_the_system_says_its_class_step_alone_and_redacts_once(
        tmp_path, refused):
    """**N3 fix round 5, P5-1 and P5-2** (BACKLOG 122; the probe of wt/n3's head b1b5ab66): a
    package job's step the system refused (a kept source's read at its check, a server file's
    open at the copy, a failure the job's words do not name) is recorded with the class's
    code the store's readers use (`source_store.READ_REFUSED`). The end card's next step is
    that class's step for the administrator, the only one (an export had added "Get that
    source again in Datasets › Sources, then export again." beside the store's own), and
    Details' Why says the words the card redacted once: they read "<sources>a server path
    cannot be listed", redacted a second time with no roots."""
    from src.config import system_refusals
    from src.kg.source_store import READ_REFUSED

    sources = tmp_path / "sources"
    digest = "ab" * 32
    said = system_refusals.words(refused, "list")
    words = f"the kept HPO file cannot be used: {sources}/hpo/{digest} cannot be listed ({said})."
    step = system_refusals.next_step(refused)
    job = _failed("package_export", READ_REFUSED[refused], words, stage="checking",
                  inputs={"sources_dir": str(sources)})
    card = _plain(pp.export_ended_html(pp._with_roots(job)))
    assert card.startswith(f"✕ Not exported: the kept HPO file cannot be used: <sources>/hpo/"
                           f"{digest} cannot be listed ({said}). No package was written. "
                           f"{step}"), card
    assert card.count(step) == 1, card
    assert f"Why The kept HPO file cannot be used: <sources>/hpo/{digest} cannot be listed " \
           f"({said})." in card, card
    assert [text for text in ("a server path", str(sources), *pp.EXPORT_NEXT.values())
            if text in card] == [], card
    imported = _plain(pp.import_ended_html(pp._with_roots(_failed(
        "package_import", READ_REFUSED[refused],
        f"a file of this import could not be read or written "
        f"({system_refusals.words(refused, 'read or write')}).", stage="workspace"))))
    assert f"Nothing was added. {step}" in imported and imported.count(step) == 1, imported
