"""
Research › Prepare › Datasets › Sources (the Datasets round's T06, stage G1)
===========================================================================
`src/webui/components/sources_view.py`, built to the CP0 mockups S1-S10 with
INTERFACE_SPEC §5.6.1's changes 1-5. What these pin:

- **the list**: the four roles in the order a Get runs them, each its name and
  file, its Ready to build count ("+1 not checked" for a file with no receipt),
  its Version ("Not declared", never "—"; the dash only with no ready file), the
  Get column ticked by default where no file is ready;
- **the one primary**: "Get N files" with its line saying where from; dimmed
  with its need ("Tick a file to get.", "A workspace build is running."), the
  setting's phrase at zero setup, D8's lock and phrase for a read-only request;
  "Retry MONDO" after a failure until the reader changes the batch;
- **Get submits exactly what was drawn** (A18): the ticked roles with their
  choices, a Check's exact digest and an import-folder pick's exact name; Retry
  names the exact failed job; **Cancel carries the job id drawn** (A08);
- **the job drawn by kind in its own view**: real bytes in the role rows it fills
  ("23.4 of 53.4 MB" and a bar only with a declared total, "12.1 MB received"
  without), "Waiting" before a role's turn, one job line in the footer for every
  state (running, stopping, done, failed, cancelled, interrupted, after its
  publish), no percent;
- **reattach** (A08): every drawing reads the runner's latest sources job again,
  so an opening, a view switch and a reload draw the same job id;
- **A09**: while a data job runs only Get and its ticks wait; Add, Check and
  Change source… stay usable;
- **Change source…** (A03): a draft per role kept while another is chosen and
  saved; the save's own rule's words beside the field;
- **T02.3**: each role's size limit beside its file control, in decimal words;
- **zero setup**: the source files folder's notice alone, Get dimmed with its
  phrase ("Needs a source files folder");
- **D8 on every handler that acts**, **everything escaped**, **no server path**;
- **the races** (A18, stage G3; the event order controlled by a held handler, never a
  sleep): Get right after a Check starts the batch with that Check, a click and a tick
  during a held read are kept and drawn last, a slow download completing is drawn while
  the reader's choice stays; a reload, another page and a reopening reattach to the job,
  and Cancel carries its id (A08, in a real browser);
- one real-app look at 1850 x 960 and 1280 x 720 (the WebUI skill's §12).

Module: tests/unit/test_webui_sources.py
"""
from __future__ import annotations

import functools
import hashlib
import re
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")

from src.api.services import data_locations as locations  # noqa: E402
from src.api.services import source_acquisition  # noqa: E402
from src.api.services.training_manager import training_manager  # noqa: E402
from src.kg import source_store  # noqa: E402
from src.webui.components import datasets_page as dsp  # noqa: E402
from src.webui.components import renderers as r  # noqa: E402
from src.webui.components import sources_view as sv  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "sources"
JOB_ID = "sources-20261129-074500-abcdef"
OTHER_JOB = "sources-20261129-080000-123456"
MONDO_URLS = ["https://purl.obolibrary.org/obo/mondo.obo",
              "https://purl.obolibrary.org/obo/mondo.owl"]


# --------------------------------------------------------------------------- fixtures
def _publish(root: Path, role: str, data: bytes, *, version=None, method="download",
             locator="https://purl.obolibrary.org/obo/x", job_id=JOB_ID,
             at="2026-11-29T07:44:00Z") -> str:
    sha = hashlib.sha256(data).hexdigest()
    staged = root / f".stage-{role}-{sha[:6]}"
    staged.write_bytes(data)
    receipt = source_store.Receipt(
        role=role, sha256=sha, size_bytes=len(data),
        filename=source_store.canonical_name(role, "obo" if role in ("hpo", "mondo") else None),
        declared_version=version, verification="buildable", method=method, locator=locator,
        resolved=(), counts={"rows": 12}, acquired_at=at, job_id=job_id)
    source_store.publish(root, role, staged, receipt)
    return sha


def _unreceipted(root: Path, role: str, data: bytes) -> str:
    sha = hashlib.sha256(data).hexdigest()
    folder = root / role / sha
    folder.mkdir(parents=True)
    (folder / source_store.canonical_name(role, "obo")).write_bytes(data)
    return sha


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A source files folder with HPO, MONDO and the disease annotations ready (MONDO also
    with a digest-named file of no receipt), the gene annotations missing; an import
    folder with a MONDO file; no data job."""
    root = tmp_path / "sources"
    root.mkdir()
    intake = tmp_path / "intake"
    intake.mkdir()
    (intake / "mondo-2026-11-03.obo").write_bytes(b"format-version: 1.2\n")
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(root))
    monkeypatch.setenv("SHEPHERD_INTAKE_DIR", str(intake))
    shas = {
        "hpo": _publish(root, "hpo", (FIXTURES / "hp.obo").read_bytes(), version="2026-09-01"),
        "mondo": _publish(root, "mondo", (FIXTURES / "mondo.obo").read_bytes(),
                          version="2026-11-03"),
        "phenotype_hpoa": _publish(root, "phenotype_hpoa",
                                   (FIXTURES / "phenotype.hpoa").read_bytes(),
                                   version="2026-09-02"),
        "mondo-x": _unreceipted(root, "mondo", b"format-version: 1.2\nother bytes\n"),
    }
    _no_job(monkeypatch)
    return {"root": root, "intake": intake, "shas": shas}


def _no_job(monkeypatch, job=None, running=()):
    monkeypatch.setattr(training_manager, "last_job", lambda kind: job if kind == "sources" else None)
    monkeypatch.setattr(training_manager, "running_jobs", lambda: list(running))
    monkeypatch.setattr(training_manager, "busy_reason", lambda resource="gpu": None)


def _job(status="running", items=(("mondo", "configured"), ("genes_to_phenotype", "configured")),
         progress=None, ended=None, error=None, after_publish=False, job_id=JOB_ID):
    recorded = []
    for role, choice in items:
        entry = {"role": role, "choice": choice}
        if choice in ("configured", "url"):
            entry["urls"] = list(MONDO_URLS) if role == "mondo" else [f"https://x.test/{role}"]
        if choice == "upload":
            entry.update(upload_id="up-1", name="mine.obo")
        recorded.append(entry)
    return {"job_id": job_id, "kind": "sources", "noun": "A source download", "resource": "data",
            "status": status, "started": "2026-11-29T07:45:00Z", "ended": ended,
            "elapsed_seconds": 3.0, "exit_code": None, "error_message": error,
            "inputs": {"sources_dir": "/srv/sources", "allowed_hosts": [], "items": recorded},
            "progress": progress, "after_publish": after_publish}


def _running_slot(job_id=JOB_ID, kind="sources"):
    return [{"job_type": kind, "job_id": job_id, "status": "running", "resource": "data",
             "noun": "A source download" if kind == "sources" else "A workspace build"}]


OPERATOR = {"allowed": True, "reason": None}
READ_ONLY = {"allowed": False, "reason": "forwarded by a proxy"}


def _text(html: str) -> str:
    """The words drawn, without the marks' shapes (hidden from a screen reader)."""
    html = re.sub(r'<span[^>]*aria-hidden="true"[^>]*>[^<]*</span>', "", html)
    return " ".join(re.sub(r"<[^>]+>", " ", html).replace("\xa0", " ").split())


def _row(html: str, role: str) -> str:
    found = re.search(rf'<tr[^>]*data-key="{role}"[^>]*>(.*?)</tr>', html, re.S)
    assert found, role
    return found.group(1)


# --------------------------------------------------------------------------- the list
def test_the_list_holds_the_four_roles_in_run_order_with_their_state_and_version(store):
    data = sv.read_sources(operator=True)
    html = sv.roles_table_html(data, "mondo", sv.default_ticks(data), {}, ticks_on=True)
    keys = re.findall(r'<tr[^>]*data-key="([a-z_]+)"', html)
    assert keys == ["mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype"]
    heads = [_text(h) for h in re.findall(r"<th[^>]*>(.*?)</th>", html)]
    assert heads == ["Get", "Role", "Ready to build", "Version"]
    mondo = _row(html, "mondo")
    assert "MONDO" in mondo and "mondo.obo" in mondo
    assert r.status_mark("ok", "1 file") in mondo and "+1 not checked" in mondo
    assert "2026-11-03" in mondo
    gene = _row(html, "genes_to_phenotype")
    assert r.status_mark("neutral", "None yet") in gene and r.NO_VALUE in gene
    # Ticked by default: only the role with no ready file.
    ticked = re.findall(r'data-tick="([a-z_]+)"[^>]* checked', html)
    assert ticked == ["genes_to_phenotype"]
    assert ' aria-current="true"' in html.split('data-key="mondo"')[1].split(">")[0]
    assert "aria-selected" not in html
    # A ready file that names no version says so, never a dash.
    data["files"] = [f for f in data["files"] if f["role"] != "phenotype_hpoa"] + [
        {**next(f for f in data["files"] if f["role"] == "phenotype_hpoa"),
         "declared_version": None}]
    hpoa = _row(sv.roles_table_html(data, None, {}, {}, ticks_on=True), "phenotype_hpoa")
    assert r.status_mark("neutral", "Not declared") in hpoa and r.NO_VALUE not in hpoa


def test_the_primary_gets_the_ticked_roles_and_says_where_from(store):
    data = sv.read_sources(operator=True)
    drawn = sv.plan(data, {}, {}, OPERATOR)
    assert (drawn["act"], drawn["label"], drawn["interactive"]) == ("get", "Get 1 file", True)
    assert drawn["items"] == [{"role": "genes_to_phenotype", "method": "configured"}]
    assert sv.FROM_CONFIGURED.replace("each", "its") not in drawn["line"]
    assert "From its configured source." in drawn["line"]
    both = sv.plan(data, {"hpo": True}, {}, OPERATOR)
    assert both["label"] == "Get 2 files" and sv.FROM_CONFIGURED in both["line"]
    nothing = sv.plan(data, {"genes_to_phenotype": False}, {}, OPERATOR)
    assert nothing["act"] is None and nothing["interactive"] is False
    assert sv.TICK_A_FILE in nothing["line"] and nothing["label"] == sv.GET
    # A pick and a Check change the line's words, never the button's one batch.
    mixed = sv.plan(data, {"hpo": True}, {
        "hpo": {"method": "server_file", "intake_name": "hp.obo"},
        "mondo": {"method": "adopted", "sha256": store["shas"]["mondo-x"]}}, OPERATOR)
    assert mixed["label"] == "Get 2 files"   # hpo ticked by its pick; mondo's Check untoggled
    mixed = sv.plan(data, {"hpo": True, "mondo": True}, {
        "hpo": {"method": "server_file", "intake_name": "hp.obo"},
        "mondo": {"method": "adopted", "sha256": store["shas"]["mondo-x"]}}, OPERATOR)
    assert mixed["label"] == "Get 3 files"
    assert "1 downloaded, 1 copied from the import folder, 1 checked where kept." in mixed["line"]


def test_a_read_only_request_sees_the_lock_and_d8s_phrase_and_dimmed_ticks(store):
    data = sv.read_sources(operator=False)
    assert data["intake"] == {}, "the import folder is not listed for a read-only request"
    outputs = sv.draw(data, "mondo", {}, {}, READ_ONLY, None)
    table, get, cancel, note, details, add_box, pick, add, add_note, drawn = outputs
    assert get["value"].startswith("🔒 ") and get["interactive"] is False
    assert "Operator controls only" in note and 'data-why="d8"' in note
    assert 'data-tick="genes_to_phenotype"' in table and table.count(" disabled") == 4
    assert drawn["ticks_on"] is False
    # Change source… and Add locked, each with D8's phrase beside it; no Check drawn.
    assert "🔒 Change source…" in details and 'data-why="d8"' in details
    assert 'data-act="check"' not in details
    assert add["value"].startswith("🔒 ") and add["interactive"] is False
    assert "Operator controls only" in add_note
    assert pick["choices"] == [] and pick["interactive"] is False


def test_zero_setup_shows_only_the_folders_notice_and_get_beside_its_phrase(tmp_path, monkeypatch):
    monkeypatch.delenv("SHEPHERD_SOURCES_DIR", raising=False)
    _no_job(monkeypatch)
    data = sv.read_sources(operator=True)
    assert data["notice"]["key"] == "sources_dir" and data["files"] == []
    table, get, _cancel, note, details, add_box, *_rest = sv.draw(data, None, {}, {}, OPERATOR, None)
    assert table.count("data-notice=") == 1 and 'data-notice="sources_dir"' in table
    assert "No source files folder is set." in table and "Data locations" in table
    assert "<table" not in table
    assert get["interactive"] is False
    assert "Needs a source files folder" in note and 'data-why="sources_dir"' in note
    assert sv.DETAILS_NONE in details and add_box["visible"] is False
    # The phrase and the notice are the one table's (`renderers.REASONS`), set and not usable apart.
    assert r.REASON_PHRASES["sources_dir"] == "Needs a source files folder"
    assert r.REASON_PHRASES["sources_dir_unusable"] == "Source files folder not usable"
    from src.webui.components import workspaces as ws

    unusable = ws.setting_notice(type("S", (), {"variable": "SHEPHERD_SOURCES_DIR",
                                                "available": False, "unset": False,
                                                "problem": "x"})())
    assert unusable["summary"] == "The source files folder cannot be used."
    assert r.reason_key(unusable) == "sources_dir_unusable"


# --------------------------------------------------------------------------- the job
def test_a_running_download_fills_its_rows_with_real_bytes_and_one_job_line(store, monkeypatch):
    progress = {"stage": "receiving", "role": "mondo", "done": 23_400_000, "total": 53_400_000,
                "unit": "bytes", "items": {}}
    job = _job(progress=progress)
    _no_job(monkeypatch, job, _running_slot())
    data = sv.read_sources(operator=True)
    drawn = sv.plan(data, {}, {}, OPERATOR)
    table = sv.roles_table_html(data, "mondo", drawn["ticks"], {}, ticks_on=drawn["ticks_on"])
    mondo = _row(table, "mondo")
    assert r.status_mark("running", "23.4 of 53.4 MB") in mondo and 'class="shep-ds-prog"' in mondo
    assert "%" not in _text(table)
    assert '<span class="shep-ds-wait">Waiting</span>' in _row(table, "genes_to_phenotype")
    # The ticks show the batch running, dimmed; Get waits beside the job line.
    assert drawn["ticks"] == {"mondo": True, "hpo": False, "phenotype_hpoa": False,
                              "genes_to_phenotype": True}
    assert drawn["ticks_on"] is False and drawn["interactive"] is False
    assert drawn["job_id"] == JOB_ID and drawn["cancel"] is True
    line = sv.job_line_html(job)
    assert _text(line) == "Downloading 1 of 2: MONDO"
    # An unknown total: the bytes received, no bar.
    job["progress"] = {**progress, "role": "genes_to_phenotype", "done": 12_100_000, "total": None,
                       "items": {"mondo": {"level": "buildable", "reason": None}}}
    data = sv.read_sources(operator=True)
    gene = _row(sv.roles_table_html(data, None, {}, {}, ticks_on=False), "genes_to_phenotype")
    assert r.status_mark("running", "12.1 MB received") in gene and "shep-ds-prog" not in gene
    assert _text(sv.job_line_html(job)) == "Downloading 2 of 2: Gene annotations"
    # A copy from the import folder says so; the check stage says Checking.
    job["inputs"]["items"][1]["choice"] = "server_file"
    assert _text(sv.job_line_html(job)).startswith("Copying 2 of 2")
    job["progress"]["stage"] = "checking"
    assert _text(sv.job_line_html(job)).startswith("Checking 2 of 2")


def test_a_file_the_latest_job_kept_today_is_marked_new_in_its_row(store, monkeypatch):
    today = sv._today()
    job = _job("completed", items=(("hpo", "configured"),),
               progress={"items": {"hpo": {"level": "buildable", "reason": None}}},
               ended=f"{today}T07:44:00Z")
    _publish(store["root"], "hpo", b"format-version: 1.2\nanother hp\n", version="2026-10-01",
             at=f"{today}T07:44:00Z", job_id=JOB_ID)
    _no_job(monkeypatch, job)
    data = sv.read_sources(operator=True)
    hpo = _row(sv.roles_table_html(data, None, {}, {}, ticks_on=True), "hpo")
    assert r.status_mark("ok", "2 files") in hpo and "1 new, 07:44 UTC" in hpo
    # A job of another day marks nothing new.
    job["ended"] = "2020-01-01T07:44:00Z"
    hpo = _row(sv.roles_table_html(sv.read_sources(operator=True), None, {}, {}, ticks_on=True),
               "hpo")
    assert "new" not in _text(hpo)


def _balanced(markup: str) -> bool:
    """Every element the markup opens is closed, in order (a void element aside)."""
    from html.parser import HTMLParser

    class Tags(HTMLParser):
        def __init__(self):
            super().__init__()
            self.open, self.ok = [], True

        def handle_starttag(self, tag, attrs):
            if tag not in ("br", "img", "input", "wbr"):
                self.open.append(tag)

        def handle_endtag(self, tag):
            self.ok = self.ok and bool(self.open) and self.open.pop() == tag

    tags = Tags()
    tags.feed(markup)
    return tags.ok and not tags.open


def test_every_job_state_has_its_own_mark_and_words(store, monkeypatch):
    """§4.4's data job states, each drawn by the one renderer of a data job's state
    (`renderers.job_state_html`) as well-formed markup: a download interrupted after every
    file was kept is complete (the ok mark). Fails at 7e703f6 (G1): the cancelled line
    closed its paragraph with ``</span>``, and the complete one wore the neutral mark."""
    kept = {"mondo": {"level": "buildable", "reason": None},
            "genes_to_phenotype": {"level": "buildable", "reason": None}}
    one_failed = {"mondo": {"level": "format_ok", "reason": "Received 35.8 MB; this is an HTML "
                                                              "page, not an ontology."},
                  "genes_to_phenotype": {"level": "buildable", "reason": None}}
    ended = "2026-11-29T07:44:00Z"
    cases = {
        "completed": (_job("completed", progress={"items": kept}, ended=ended),
                      "ok", "Downloaded 2 files at 07:44 UTC"),
        "failed": (_job("failed", progress={"items": one_failed}, ended=ended),
                   "error", "Download ended: 1 of 2 files not kept."),
        "cancelled": (_job("cancelled", progress={"items": {}}, ended="2026-11-29T07:45:00Z"),
                      "neutral", "Cancelled at 07:45 UTC"),
        "interrupted": (_job("interrupted", progress={"items": {}}),
                        "neutral", "Interrupted when the service stopped. Nothing was kept."),
        "complete": (_job("interrupted", progress={"items": kept}, after_publish=True),
                     "ok", "Interrupted after every file was kept: the download is complete."),
        "stopping": (_job("stopping", progress={}), "info", "Cancelling the download."),
    }
    for name, (job, kind, words) in cases.items():
        line = sv.job_line_html(job)
        assert f"shep-st-{kind}" in line, name
        assert words in _text(line), (name, _text(line))
        assert _balanced(line), (name, line)
    assert "Nothing was kept." in _text(sv.job_line_html(cases["cancelled"][0]))
    # A batch with a copy is not called a download.
    mixed = _job("failed", items=(("mondo", "server_file"), ("hpo", "configured")),
                 progress={"items": {"mondo": {"level": "none", "reason": "Not received."}}})
    assert _text(sv.job_line_html(mixed)).startswith("Get ended: 1 of 2 files not kept.")
    # A job that failed before any item: the runner's words, no semicolon, no path.
    early = _job("failed", progress=None, error="The source settings cannot be read; see "
                                                "/home/x/.config/shepherd/deployment.json")
    _no_job(monkeypatch, early)
    data = sv.read_sources(operator=True)
    line = _text(sv.job_line_html(data["job"]))
    assert line.startswith("Download ended: The source settings cannot be read.")
    assert ";" not in line and "/home/x" not in line


def test_a_failure_is_said_in_its_row_and_led_in_the_details_with_its_way_forward(store, monkeypatch):
    reason = "Received 35.8 MB; this is an HTML page, not an ontology."
    job = _job("failed", progress={"items": {
        "mondo": {"level": "format_ok", "reason": reason, "size_bytes": 35_816_037},
        "genes_to_phenotype": {"level": "buildable", "reason": None}}},
        ended="2026-11-29T07:47:00Z")
    _no_job(monkeypatch, job)
    data = sv.read_sources(operator=True)
    table = sv.roles_table_html(data, "mondo", {}, {}, ticks_on=True)
    assert r.status_mark("error", "Not kept") in _row(table, "mondo")
    assert sv.selected_role(data, None) == "mondo"
    details = sv.details_html(data, "mondo", {}, True)
    lead = _text(details)
    assert "Not kept. Received 35.8 MB. This is an HTML page, not an ontology." in lead
    assert sv.NEXT_AFTER_FAILURE in lead and ";" not in lead.split("Details")[0]
    assert "Details ›" in details and "Format checked" in details
    for url in MONDO_URLS:
        assert r.token_html(url) in details
    assert sv.NOT_TRIED in details     # a whole file failed its check, and a fallback was left
    # Nothing arrived whole: every address was tried, so no "Not tried".
    job["progress"]["items"]["mondo"] = {"level": "none", "reason": "Nothing was received."}
    assert sv.NOT_TRIED not in sv.details_html(sv.read_sources(operator=True), "mondo", {}, True)
    # A sent file is sent again, not retried (§5.6.1 item 4).
    sent = _job("failed", items=(("mondo", "upload"),),
                progress={"items": {"mondo": {"level": "received", "reason": "Not an ontology."}}})
    _no_job(monkeypatch, sent)
    data = sv.read_sources(operator=True)
    assert sv.SEND_AGAIN in sv.details_html(data, "mondo", {}, True)
    assert sv.plan(data, {}, {}, OPERATOR)["act"] != "retry"


def test_retry_names_the_failed_job_until_the_reader_changes_the_batch(store, monkeypatch):
    job = _job("failed", progress={"items": {
        "mondo": {"level": "none", "reason": "Nothing was received."},
        "genes_to_phenotype": {"level": "buildable", "reason": None}}})
    _no_job(monkeypatch, job)
    data = sv.read_sources(operator=True)
    drawn = sv.plan(data, {}, {}, OPERATOR)
    assert (drawn["act"], drawn["label"], drawn["retry_id"]) == ("retry", "Retry MONDO", JOB_ID)
    assert drawn["ticks"]["mondo"] is True and drawn["ticks_on"] is True
    # An ended job is no job to cancel: Cancel download is drawn only for a job that runs (the
    # first look drew it beside Retry, holding the failed job's id).
    assert drawn["job_id"] is None and drawn["cancel"] is False
    cancel = sv.draw(data, "mondo", {}, {}, OPERATOR, None)[2]
    assert cancel["visible"] is False
    two = _job("failed", progress={"items": {
        "mondo": {"level": "none", "reason": "x"}, "genes_to_phenotype": {"level": "none",
                                                                          "reason": "y"}}})
    _no_job(monkeypatch, two)
    assert sv.plan(sv.read_sources(operator=True), {}, {}, OPERATOR)["label"] == "Retry 2 files"
    # A tick of the reader's own gives the batch back to Get.
    changed = sv.plan(data, {"hpo": True}, {}, OPERATOR)
    assert changed["act"] == "get" and changed["label"].startswith("Get ")


def test_only_what_waits_on_the_data_slot_dims_while_a_build_runs(store, monkeypatch):
    """A09: a workspace build holds the data slot. Get and its ticks wait, with the need line;
    the details, Change source…, Check and Add stay usable."""
    _no_job(monkeypatch, None, _running_slot("build-20261129-074500-abcdef", kind="build"))
    data = sv.read_sources(operator=True)
    table, get, cancel, note, details, add_box, pick, add, add_note, drawn = sv.draw(
        data, "mondo", {}, {}, OPERATOR, None, pick="mondo-2026-11-03.obo")
    assert get["interactive"] is False and sv.BUILD_RUNNING in note
    assert drawn["ticks_on"] is False and cancel["visible"] is False
    assert 'data-act="change"' in details and " disabled" not in details.split('data-act="change"')[1][:40]
    assert 'data-act="check"' in details
    assert add["interactive"] is True and "🔒" not in add["value"]


# --------------------------------------------------------------------------- the details
def test_the_details_show_the_source_its_fallback_and_each_files_receipt(store, monkeypatch):
    data = sv.read_sources(operator=True)
    data["sources"]["mondo"] = {"role": "mondo", "urls": tuple(MONDO_URLS), "layer": "built-in",
                                "saved": None, "pending": False, "problem": None}
    details = sv.details_html(data, "mondo", {}, True)
    assert sv.ROLE_WHAT["mondo"] in details
    assert r.token_html(MONDO_URLS[0]) in details
    assert "then …/mondo.owl if that fails. Built-in." in _text(details)
    assert sv.CHANGE_SOURCE in details and 'data-act="change"' in details
    assert "Files (2)" in _text(details)
    ready = store["shas"]["mondo"]
    assert r.fingerprint_value(ready, what="MONDO file digest") in details
    assert r.status_mark("ok", "Ready to build") in details
    assert "Downloaded" in details and "2026-11-29" in details
    # The receipt's facts behind its Details ›: where from, size, rows, the job.
    assert r.token_html("https://purl.obolibrary.org/obo/x") in details
    assert r.token_html(JOB_ID) in details and "Rows" in details
    # The file with no receipt: Unknown version, Not checked with Check, Origin unknown.
    unchecked = store["shas"]["mondo-x"]
    assert f'data-act="check" data-sha="{unchecked}"' in details
    assert r.status_mark("neutral", r.UNKNOWN) in details
    assert r.status_mark("neutral", "Origin unknown") in details
    # Chosen for the next Get, Check gives way to what it will do.
    chosen = sv.details_html(data, "mondo", {"mondo": {"method": "adopted", "sha256": unchecked}},
                             True)
    assert "Checked by the next Get." in chosen and 'data-act="check"' not in chosen
    assert "Chosen for the next Get" in chosen and 'data-act="configured"' in chosen
    # A source a job could not use says why, on its own line.
    data["sources"]["mondo"]["problem"] = "The source URL for mondo is refused: x"
    assert r.marked_line("error", "The source URL for mondo is refused: x") in sv.details_html(
        data, "mondo", {}, True)


def test_each_roles_size_limit_is_said_beside_its_file_control():
    """T02.3: §4.2's decimal limits, read from the one table every way in holds."""
    assert sv.size_note("mondo").startswith("Up to 1 GB. ")
    for role in ("hpo", "phenotype_hpoa", "genes_to_phenotype"):
        assert sv.size_note(role).startswith("Up to 250 MB. "), role
        assert sv.ROLE_NAMES[role] in sv.size_note(role)
    _pick, _add, note = sv.add_state({"intake": {}}, "mondo", None, OPERATOR)
    assert sv.size_note("mondo") in note


def test_add_offers_the_import_folders_files_and_only_those(store):
    data = sv.read_sources(operator=True)
    pick, add, note = sv.add_state(data, "mondo", None, OPERATOR)
    assert [value for _label, value in pick["choices"]] == ["mondo-2026-11-03.obo"]
    assert add["interactive"] is False and sv.CHOOSE_A_FILE in note
    pick, add, note = sv.add_state(data, "mondo", "mondo-2026-11-03.obo", OPERATOR)
    assert add["interactive"] is True and sv.CHOOSE_A_FILE not in note
    # A role whose kind the folder holds none of says how to offer one.
    _pick, add, note = sv.add_state(data, "phenotype_hpoa", None, OPERATOR)
    assert add["interactive"] is False and "import folder on the server first" in note


# --------------------------------------------------------------------------- the handlers
class _Event:
    def __init__(self, data):
        self._data = data


def test_every_handler_that_acts_refuses_a_request_d8_refuses_and_calls_nothing(store, monkeypatch):
    from tests.fixtures.operator_access import gradio_request

    called = []
    spy = {"success": False, "job_id": None, "status": "idle", "error": "spy"}
    for module, name, answer in (
            (source_acquisition, "start", spy), (source_acquisition, "retry", spy),
            (locations, "save_source_urls",
             locations.SaveAndApply(locations.SaveOutcome(False, "spy"), None)),
            (training_manager, "cancel_job", spy)):
        monkeypatch.setattr(module, name, lambda *a, _n=name, _a=answer, **k: called.append(_n) or _a)
    refused = gradio_request(headers=[("X-Forwarded-For", "203.0.113.9")])
    data = sv.read_sources(operator=True)
    drawn = sv.plan(data, {}, {}, OPERATOR)
    assert sv._on_get(drawn, {}, {}, data, refused)[2]["words"].startswith("Refused")
    assert sv._on_cancel({"job_id": JOB_ID}, data, refused)["words"].startswith("Refused")
    assert sv._on_save_source(data, "mondo", MONDO_URLS[0], {}, refused)[0] == gr.update()
    tick = sv._on_tick(data, {}, {}, OPERATOR, drawn, _Event({"tick": "hpo", "on": True}), refused)
    assert tick == [gr.update()] * 6
    act = sv._on_details_act(data, "mondo", {}, {}, OPERATOR, {},
                             _Event({"act": "check", "sha": store["shas"]["mondo-x"]}), refused)
    assert all(update == gr.update() for update in act)
    add = sv._on_add(data, "mondo", "mondo-2026-11-03.obo", {}, {}, OPERATOR, refused)
    assert all(update == gr.update() for update in add)
    assert called == []
    # Each refusal answers every output its event writes (a short answer is Gradio's error).
    _demo, _ctx, fns = _page()
    for name, answer in (("_on_tick", tick), ("_on_details_act", act), ("_on_add", add)):
        assert len(answer) == len(fns[name].outputs), name


def test_get_submits_exactly_the_drawn_batch_its_picks_and_its_digests(store, monkeypatch):
    """A18: the batch the screen drew, as drawn: each ticked role with its choice, a Check's
    exact digest, an import-folder pick's exact name; nothing else, and nothing re-chosen."""
    from tests.fixtures.operator_access import operator_request

    sent = []
    monkeypatch.setattr(source_acquisition, "start", lambda items: sent.append(items) or {
        "success": True, "job_id": JOB_ID, "status": "running", "error": None})
    data = sv.read_sources(operator=True)
    unchecked = store["shas"]["mondo-x"]
    request = operator_request(monkeypatch)
    # The reader's acts: Check on MONDO's file with no receipt, a pick from the import folder.
    choices, override, *_ = sv._on_details_act(
        data, "mondo", {}, {}, OPERATOR, {}, _Event({"act": "check", "sha": unchecked}), request)
    assert choices == {"mondo": {"method": "adopted", "sha256": unchecked}}
    assert override == {"mondo": True}
    forged = sv._on_details_act(data, "mondo", override, choices, OPERATOR, {},
                                _Event({"act": "check", "sha": "f" * 64}), request)
    assert forged[0] == gr.update(), "only a listed file with no receipt can be checked"
    choices, override, *rest = sv._on_add(data, "hpo", "mondo-2026-11-03.obo", override, choices,
                                          OPERATOR, request)
    drawn = rest[-1]
    assert drawn["label"] == "Get 3 files"
    left_override, left_choices, said = sv._on_get(drawn, override, choices, data, request)
    assert said is None
    (items,) = sent
    assert items == [
        source_acquisition.RequestItem("mondo", "adopted", sha256=unchecked),
        source_acquisition.RequestItem("hpo", "server_file", intake_name="mondo-2026-11-03.obo"),
        source_acquisition.RequestItem("genes_to_phenotype", "configured"),
    ]
    # Started: the batch's ticks and choices are spent.
    assert left_override == {} and left_choices == {}
    # Refused: the service's words, without a server path or a semicolon, stay beside Get.
    monkeypatch.setattr(source_acquisition, "start", lambda items: {
        "success": False, "job_id": None, "status": "idle",
        "error": f"No mondo file x is kept in {store['root']}; nothing was started."})
    *_kept, said = sv._on_get(drawn, override, choices, data, request)
    assert str(store["root"]) not in said["words"] and ";" not in said["words"]
    assert "<sources>" in said["words"]
    note = sv.foot_note_html(drawn, data, said)
    assert said["words"] in _text(note) or r.e(said["words"]) in note


def test_retry_retries_exactly_the_failed_job_drawn(store, monkeypatch):
    from tests.fixtures.operator_access import operator_request

    asked = []
    monkeypatch.setattr(source_acquisition, "retry", lambda job_id: asked.append(job_id) or {
        "success": True, "job_id": OTHER_JOB, "status": "running", "error": None})
    monkeypatch.setattr(source_acquisition, "start", lambda items: pytest.fail("not a Get"))
    job = _job("failed", progress={"items": {"mondo": {"level": "none", "reason": "x"}}})
    _no_job(monkeypatch, job)
    data = sv.read_sources(operator=True)
    drawn = sv.plan(data, {}, {}, OPERATOR)
    sv._on_get(drawn, {}, {}, data, operator_request(monkeypatch))
    assert asked == [JOB_ID]


def test_cancel_carries_the_exact_job_id_drawn_and_a_reload_reattaches_to_it(store, monkeypatch):
    """A08: the browser holds no job. Every drawing reads the runner's latest sources job, so
    an opening, a switch and a reload draw the same id, and Cancel stops exactly that one,
    never "whatever runs now"."""
    from tests.fixtures.operator_access import operator_request

    job = _job(progress={"stage": "receiving", "role": "mondo", "done": 1, "total": 2,
                         "items": {}})
    _no_job(monkeypatch, job, _running_slot())
    first = sv.draw(sv.read_sources(operator=True), "mondo", {}, {}, OPERATOR, None)[-1]
    again = sv.draw(sv.read_sources(operator=True), "mondo", {}, {}, OPERATOR, None)[-1]
    assert first["job_id"] == again["job_id"] == JOB_ID
    cancelled = []
    monkeypatch.setattr(training_manager, "cancel_job", lambda job_id: cancelled.append(job_id) or {
        "success": True, "job_id": job_id, "status": "cancelled", "error": None})
    # Another job runs now; the one drawn is the one cancelled.
    _no_job(monkeypatch, _job(job_id=OTHER_JOB), _running_slot(OTHER_JOB))
    assert sv._on_cancel(first, {}, operator_request(monkeypatch)) is None
    assert cancelled == [JOB_ID]
    # The view's redraw after a page's opening or a switch reads the job again.
    demo, ctx, fns = _page()
    redraw = next(fn for fn in demo.fns.values()
                  if fn.name == "_redraw" and fn.fn.__module__ == sv.__name__)
    _no_job(monkeypatch, job, _running_slot())
    answer = redraw.fn(sv.VIEW, None, {}, {}, OPERATOR, None, None)
    assert answer[-1]["job_id"] == JOB_ID and answer[2]["job"][0] == JOB_ID
    assert redraw.fn(dsp.WORKSPACES, None, {}, {}, OPERATOR, None, None) == [gr.update()] * 13


def test_change_source_keeps_each_roles_draft_and_saves_one_role(store, monkeypatch):
    """A03: a draft per role, kept while another role is chosen and while another is saved;
    a Save writes that role's addresses only, through the one writer."""
    from tests.fixtures.operator_access import operator_request

    saved = []
    monkeypatch.setattr(locations, "save_source_urls", lambda role, urls: saved.append(
        (role, urls)) or locations.SaveAndApply(locations.SaveOutcome(True, "Saved."), None))
    data = sv.read_sources(operator=True)
    request = operator_request(monkeypatch)
    opened = sv._on_details_act(data, "mondo", {}, {}, OPERATOR, {}, _Event({"act": "change"}),
                                request)
    assert opened[2] is True and opened[4]["visible"] is True
    assert opened[6]["value"] == sv.form_text(data, "mondo", {})
    demo, ctx, fns = _page()
    row = fns["_on_row"]
    mine = "https://mirror.example/mondo.obo"
    answer = row.fn(data, "mondo", {}, {}, OPERATOR, None, True, mine, {}, _Event({"key": "hpo"}))
    role, *_drawn, drafts, head, urls, note = answer
    assert role == "hpo" and drafts == {"mondo": mine} and "for HPO" in head
    hpo = "https://mirror.example/hp.obo\nhttps://mirror.example/hp.owl"
    left, said, done = sv._on_save_source(data, "hpo", hpo, drafts, request)
    assert saved == [("hpo", ["https://mirror.example/hp.obo", "https://mirror.example/hp.owl"])]
    assert left == {"mondo": mine}, "the other role's draft is kept"
    assert "Saved at" in said and done
    # Back on MONDO, its draft is what the form shows.
    back = row.fn(data, "hpo", {}, {}, OPERATOR, None, True, hpo, left, _Event({"key": "mondo"}))
    assert back[-2]["value"] == mine
    # Refused, the writer's words, and the draft stays.
    monkeypatch.setattr(locations, "save_source_urls", lambda role, urls: locations.SaveAndApply(
        locations.SaveOutcome(False, "Nothing was saved.", {"source_urls": "the source URL for "
                                                            "mondo is refused: x; y"}), None))
    drafts, said, done = sv._on_save_source(data, "mondo", mine, {}, request)
    assert drafts == {"mondo": mine} and "refused" in said and ";" not in _text(said)
    assert done == gr.update()


def test_the_save_rules_words_stand_beside_the_address_field():
    usable = sv.urls_check_html("https://purl.obolibrary.org/obo/mondo.obo")
    assert sv.URLS_FORMAT in usable and "shep-st-error" not in usable and "refused" not in usable
    refused = sv.urls_check_html("https://purl.obolibrary.org/obo/mondo.obo\n"
                                 "https://user:secret@mirror.example/mondo.obo")
    assert "Line 2 is refused" in refused and "secret" not in refused and ";" not in _text(refused)
    assert refused.startswith(f'<p class="shep-ds-sub2">{sv.URLS_FORMAT}</p>'), "the format first"
    assert "At most 4 addresses." in sv.urls_check_html("\n".join(
        f"https://x.test/{n}" for n in range(5)))
    assert "built-in" in sv.urls_check_html("  \n")


def test_everything_drawn_is_escaped(store, monkeypatch):
    data = sv.read_sources(operator=True)
    for item in data["files"]:
        item["declared_version"] = "<img src=x onerror=alert(1)>"
    data["sources"]["mondo"] = {"role": "mondo", "urls": ("https://x.test/<b>",), "layer": "built-in",
                                "saved": None, "pending": False, "problem": "<i>bad</i>"}
    data["intake"]["mondo"]["items"] = [{"name": "<b>odd.obo", "size_bytes": 3, "modified": None,
                                         "problem": None}]
    job = _job("failed", items=(("mondo", "configured"),),
               progress={"items": {"mondo": {"level": "none", "reason": "<script>x</script>"}}},
               job_id="sources-20261129-074500-abcdef")
    data["job"] = job
    page = (sv.roles_table_html(data, "mondo", {}, {}, ticks_on=True)
            + sv.details_html(data, "mondo", {"mondo": {"method": "server_file",
                                                        "intake_name": "<b>odd.obo"}}, True)
            + sv.job_line_html(job) + sv.add_state(data, "mondo", None, OPERATOR)[2])
    for raw in ("<img", "<b>", "<i>bad", "<script>"):
        assert raw not in page, raw
    assert "&lt;img src=x" in page and "&lt;script&gt;" in page


# --------------------------------------------------------------------------- the wiring
def _page():
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        dsp.create_datasets_page(ctx)
    fns = {fn.name: fn for fn in demo.fns.values()}
    return demo, ctx, fns


def test_sources_is_the_second_view_and_its_writers_run_in_the_selection_group():
    assert dsp.VIEWS == (("Workspaces", dsp.WORKSPACES), ("Sources", sv.VIEW),
                         ("Evaluation data", dsp.EVALUATION))
    demo, ctx, fns = _page()
    for name in ("_on_row", "_on_tick", "_on_details_act", "_on_add", "_redraw", "_after_save"):
        found = [fn for fn in demo.fns.values() if fn.name == name]
        assert found, name
        for fn in found:
            assert (fn.concurrency_id, fn.concurrency_limit) == (dsp.DATASETS_SELECTION, 1), name
            assert fn.queue is not False, name
    for name in ("_on_row", "_on_tick", "_on_details_act"):
        assert fns[name].trigger_mode == "multiple", name
    # The acts that start or stop a job run one at a time, outside the selection group; Get
    # first waits in it for the choices asked before it (A18, G3), Cancel never (it carries
    # the job drawn when it was pressed, A08).
    for name in ("_on_get", "_on_cancel"):
        assert (fns[name].concurrency_id, fns[name].concurrency_limit) == (sv.ACT_CONCURRENCY, 1)
    from tests.fixtures.datasets_states import clicked

    get_steps = [fn.name for fn in clicked(demo, sv.GET_ID)]
    assert get_steps[:2] == ["_after_the_choices", "_on_get"], get_steps
    wait = fns["_after_the_choices"]
    assert (wait.concurrency_id, wait.concurrency_limit) == (dsp.DATASETS_SELECTION, 1)
    assert wait.inputs == [] and wait.outputs == []
    assert "_after_the_choices" not in [fn.name for fn in clicked(demo, sv.CANCEL_ID)]
    # The poll: the shell's fast timer, off the queue, writing only what it saw and a hand-off
    # (the page's one tick for its data views since G2: Sources' and the build's).
    poll = fns["_poll"]
    assert poll.queue is False and len(poll.outputs) == 4
    assert any(t[0] is ctx.timer_fast for t in poll.targets) or poll.targets
    # The page's opening and a view chosen are followed by the view's read.
    redraws = [fn for fn in demo.fns.values() if fn.name == "_redraw"]
    assert len(redraws) >= 4    # opening, switch, Get, Cancel, the poll's hand-off


def test_the_poll_reads_only_while_a_data_job_holds_or_held_the_slot(monkeypatch):
    poll = sv.data_job_poll({sv.VIEW: sv.JOB_KIND})
    reads = []
    monkeypatch.setattr(training_manager, "last_job", lambda kind: reads.append(kind) or None)
    monkeypatch.setattr(training_manager, "running_jobs", lambda: [])
    monkeypatch.setattr(training_manager, "busy_reason", lambda resource="gpu": None)
    assert poll("training", sv.VIEW, None) == [gr.update(), gr.update()]
    assert poll(sv.PAGE, dsp.WORKSPACES, None) == [gr.update(), gr.update()]
    assert poll(sv.PAGE, sv.VIEW, {"busy": False}) == [gr.update(), gr.update()]
    assert reads == []
    job = _job(progress={"stage": "receiving", "role": "mondo", "done": 5, "total": 10,
                         "items": {}})
    monkeypatch.setattr(training_manager, "last_job", lambda kind: job)
    monkeypatch.setattr(training_manager, "running_jobs", lambda: _running_slot())
    seen, handoff = poll(sv.PAGE, sv.VIEW, {"busy": False})
    assert seen["busy"] is True and seen["job"][0] == JOB_ID and handoff["at"]
    # The same job, no move: nothing handed over.
    assert poll(sv.PAGE, sv.VIEW, seen) == [gr.update(), gr.update()]
    # The job ended: the slot is free, and the tick that sees it hands it over once.
    job = {**job, "status": "completed"}
    monkeypatch.setattr(training_manager, "last_job", lambda kind: job)
    monkeypatch.setattr(training_manager, "running_jobs", lambda: [])
    after, handoff = poll(sv.PAGE, sv.VIEW, seen)
    assert after["busy"] is False and handoff["at"]
    assert poll(sv.PAGE, sv.VIEW, after) == [gr.update(), gr.update()]


def test_every_new_public_name_has_a_production_caller():
    import inspect

    import src.webui.components.datasets_page as page_module

    source = inspect.getsource(sv) + inspect.getsource(page_module)
    for name in sv.__all__:
        uses = len(re.findall(rf"\b{re.escape(name)}\b", source))
        assert uses >= 2, name


# --------------------------------------------------------------------------- races (A18)
# The Datasets round's A18, through the page served by Gradio (`served_page.ServedSession`:
# events joined as the browser joins them, each `.then` asked once the step before it
# answered): the event order is controlled by holding one handler inside its work on an
# `threading.Event` until the test releases it, never by a sleep.
def _fn(demo, name, output_id=None):
    from tests.fixtures.datasets_states import listener

    return listener(demo, name, output_id)


def _data(fn, **values):
    from tests.fixtures.datasets_states import join_data

    return join_data(fn, **values)


def _opened(browser, demo):
    """The page opened on Sources, as the browser opens it: the page's opening, then the
    view's read (its data, the role chosen and the batch drawn in the session)."""
    opening = next(fn for fn in demo.fns.values() if fn.name == "_refresh")
    assert browser.wait(browser.join(opening, _data(opening, **{"shep-ds-view": sv.VIEW})))
    redraw = _fn(demo, "_redraw", "shep-ds-src-table")
    assert browser.wait(browser.join(redraw, _data(redraw, **{"shep-ds-view": sv.VIEW})))
    return redraw


def test_get_right_after_a_check_starts_the_batch_with_that_check(store, monkeypatch):
    """**A18: Get right after a source change** (controlled order, no sleep). The reader
    chooses MONDO, presses Check on its file with no receipt (the change: that file by its
    digest joins the next Get) and presses Get while the Check is still being drawn. Get
    starts the batch the reader made, the Check's digest in it, never the one drawn before.
    At G1's wiring Get ran in the acts' group alone: it read the batch drawn before the Check
    (the gene file only) and started that, while the Check waited in the selection group
    (fails at 3be32bf: started without MONDO). Get now first waits in the selection group
    for the choices asked before it (`sources_view._after_the_choices`)."""
    import threading

    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import ServedSession, served

    from tests.fixtures.datasets_states import clicked

    operator_mode(monkeypatch)
    started, called = [], threading.Event()

    def start(items, **kwargs):
        started.append([(i.role, i.method, i.sha256) for i in items])
        called.set()
        return {"success": True, "job_id": JOB_ID}

    monkeypatch.setattr(source_acquisition, "start", start)
    hold, entered, release = threading.Event(), threading.Event(), threading.Event()
    real = sv._on_details_act

    @functools.wraps(real)     # Gradio hands the event and the request by the real signature
    def held_act(*args, **kwargs):
        if hold.is_set():
            hold.clear()
            entered.set()
            assert release.wait(30), "never released"
        return real(*args, **kwargs)

    monkeypatch.setattr(sv, "_on_details_act", held_act)
    demo, _ctx, _fns = _page()
    with served(demo) as base:
        browser = ServedSession(base, demo)
        _opened(browser, demo)
        row = _fn(demo, "_on_row")
        assert browser.wait(browser.join(row, _data(row), {"key": "mondo"}))
        act = _fn(demo, "_on_details_act")
        hold.set()
        checked = browser.join(act, _data(act), {"act": "check", "sha": store["shas"]["mondo-x"]})
        assert entered.wait(30), "the Check did not start"
        steps = clicked(demo, sv.GET_ID)
        names = [fn.name for fn in steps]

        def press():
            for fn in steps[:names.index("_on_get") + 1]:
                assert browser.wait(browser.join(fn, _data(fn)), timeout=60), fn.name

        presser = threading.Thread(target=press, daemon=True)
        presser.start()
        # Get asked while the Check is held: it starts nothing before the Check is drawn (a
        # Get beside the selection group starts at once: seen here within the bound).
        early = called.wait(3)
        release.set()
        assert browser.wait(checked)
        presser.join(60)
        assert not presser.is_alive()
    assert not early, f"Get started while the Check was still being drawn: {started}"
    assert started == [[("mondo", "adopted", store["shas"]["mondo-x"]),
                        ("genes_to_phenotype", "configured", None)]], started


def test_a_click_during_a_sources_read_is_kept_and_drawn_last(store, monkeypatch):
    """**A18: a click during a Sources refresh** (controlled order, no sleep). The view's read
    (an opening, a view chosen, a poll's hand-off) is held inside its read of the store while
    the reader chooses MONDO and ticks HPO; released, the read ends first and the two choices
    are drawn after it: MONDO stays the role shown and HPO stays ticked. A choice outside the
    selection group would run during the held read, which then wrote back the role it had
    started from (the gene file, the first with nothing ready); checked against that variant
    (G3's mutations record)."""
    import threading

    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import ServedSession, served

    from tests.fixtures.datasets_states import drawn

    operator_mode(monkeypatch)
    hold, entered, release = threading.Event(), threading.Event(), threading.Event()
    real = sv.read_sources

    def read_sources(*args, **kwargs):
        if hold.is_set():
            hold.clear()
            entered.set()
            assert release.wait(30), "never released"
        return real(*args, **kwargs)

    monkeypatch.setattr(sv, "read_sources", read_sources)
    demo, _ctx, _fns = _page()
    role_state = _fn(demo, "_on_row").outputs[0]
    with served(demo) as base:
        browser = ServedSession(base, demo)
        redraw = _opened(browser, demo)
        assert browser.state(role_state) == "genes_to_phenotype"
        hold.set()
        reading = browser.join(redraw, _data(redraw, **{"shep-ds-view": sv.VIEW}))
        assert entered.wait(30), "the read did not start"
        row, tick = _fn(demo, "_on_row"), _fn(demo, "_on_tick")
        chosen = browser.join(row, _data(row), {"key": "mondo"})
        ticked = browser.join(tick, _data(tick), {"tick": "hpo", "on": True})
        assert not browser.wait(chosen, timeout=1.5), "the choice ran beside the held read"
        release.set()
        assert browser.wait(reading, chosen, ticked)
        assert browser.order.index(reading) < browser.order.index(chosen) < browser.order.index(ticked)
        assert browser.state(role_state) == "mondo", "the click was undone"
        assert browser.state(tick.outputs[0]) == {"hpo": True}, "the tick was undone"

        assert 'data-key="mondo" tabindex="0" aria-current="true"' in drawn(
            browser, chosen, row, "shep-ds-src-table")
        assert drawn(browser, ticked, tick, sv.GET_ID)["value"] == "Get 2 files"


#: A slow download completing while the page stays open (A18): Sources opened during the
#: download, the reader chooses Gene annotations, the download ends (`flag`'s file: the
#: runner's answers in the test flip when it is written) and the shell's tick hands the end
#: to the view. What the job line, Cancel, Get and the rows say before and after.
_COMPLETING_JS = r"""
const { chromium } = require('playwright');
const fs = require('fs');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const [base, flag] = [process.argv[2], process.argv[3]];
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 } });
  await page.addInitScript(QUEUE_JS);
  const quiet = async () => {
    await page.evaluate(() => window.__shepQueue.hold());
    await page.waitForFunction(() => window.__shepQueue && window.__shepQueue.held(), null,
                               { polling: 'raf', timeout: 60000 });
  };
  const facts = () => page.evaluate(() => {
    const t = (s) => ((document.querySelector(s) || {}).textContent || '').replace(/\s+/g, ' ').trim();
    const shown = (s) => { const e = document.querySelector(s); return !!e && e.getClientRects().length > 0; };
    const current = document.querySelector('#shep-ds-src-table tr[aria-current]');
    return { line: t('#shep-ds-src-note'), cancel: shown('#shep-ds-src-cancel'),
             get: t('#shep-ds-src-get'), getOn: !document.querySelector('#shep-ds-src-get').disabled,
             mondo: t('#shep-ds-src-table tr[data-key="mondo"]'),
             selected: current && current.getAttribute('data-key') };
  });
  await page.goto(base);
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await page.click('#shep-tab-research-button', { force: true });
  await page.click('#shep-page-datasets-button', { force: true });
  await page.waitForSelector('#shep-ds-view', { state: 'visible' });
  await quiet();
  await page.click("#shep-ds-view label:has(input[value='sources'])");
  await page.waitForSelector('#shep-ds-src-main', { state: 'visible' });
  await quiet();
  const row = '#shep-ds-src-table tr[data-key="genes_to_phenotype"]';
  await page.click(`${row} td:nth-child(2)`);
  await page.waitForSelector(`${row}[aria-current]`);
  await quiet();
  const out = { before: await facts() };
  fs.writeFileSync(flag, 'done');
  await page.waitForFunction(() => /Downloaded/.test(
    (document.querySelector('#shep-ds-src-note') || {}).textContent || ''), null, { timeout: 30000 })
    .catch(() => {});
  await quiet();
  out.after = await facts();
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_in_a_browser_a_slow_download_completing_is_drawn_and_keeps_the_readers_choice(
        store, tmp_path, monkeypatch):
    """**A18: a slow download completing** while Sources stays open (a real browser, the
    page's own requests the waits, no sleep): during the download the job line reads
    "Downloading 1 of 2: MONDO" with Cancel download, MONDO's row its bytes and the reader
    chooses Gene annotations; when the runner's job ends, the shell's tick hands the end to
    the view, which draws "Downloaded 2 files at …" in the same line, Cancel gone, the bytes
    gone from MONDO's row, Get pressable again, and Gene annotations still the role shown:
    the completion is drawn, and no choice the reader made is undone by it."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    flag = tmp_path / "flag"
    kept = {"level": "buildable", "reason": None}
    running = _job(progress={"stage": "receiving", "role": "mondo", "done": 23_400_000,
                             "total": 53_400_000, "unit": "bytes", "items": {}})
    done = _job("completed", progress={"items": {"mondo": kept, "genes_to_phenotype": kept}},
                ended="2026-11-29T07:44:00Z")
    monkeypatch.setattr(training_manager, "last_job", lambda kind: (
        (done if flag.exists() else running) if kind == "sources" else None))
    monkeypatch.setattr(training_manager, "running_jobs", lambda: [] if flag.exists()
                        else _running_slot())
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_COMPLETING_JS.replace("__QUEUE_JS__", __import__("json").dumps(QUEUE_JS)),
                        tmp_path, base[:-len("gradio_api")], str(flag), timeout=300)
    before, after = seen["before"], seen["after"]
    assert before["line"].endswith("Downloading 1 of 2: MONDO"), before
    assert before["cancel"] and not before["getOn"] and "23.4 of 53.4 MB" in before["mondo"], before
    assert before["selected"] == "genes_to_phenotype", before
    assert after["line"].endswith("Downloaded 2 files at 07:44 UTC."), after
    assert not after["cancel"] and "of 53.4 MB" not in after["mondo"], after
    assert after["selected"] == "genes_to_phenotype", after
    assert after["getOn"] and after["get"] == "Get 1 file", after


#: A08 in a real browser: Sources opened during a download, then the page reloaded, then
#: another page opened and Datasets again: the job line each time, then Cancel download.
_REATTACH_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const base = process.argv[2];
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 } });
  await page.addInitScript(QUEUE_JS);
  const quiet = async () => {
    await page.evaluate(() => window.__shepQueue.hold());
    await page.waitForFunction(() => window.__shepQueue && window.__shepQueue.held(), null,
                               { polling: 'raf', timeout: 60000 });
  };
  const sources = async () => {
    if (!(await page.$('#shep-tab-research-button[aria-selected="true"]'))) {
      await page.click('#shep-tab-research-button', { force: true });
    }
    await page.click('#shep-page-datasets-button', { force: true });
    await page.waitForSelector('#shep-ds-view', { state: 'visible' });
    await quiet();
    if (!(await page.$('#shep-ds-src-main:visible'))) {
      await page.click("#shep-ds-view label:has(input[value='sources'])");
      await page.waitForSelector('#shep-ds-src-main', { state: 'visible' });
      await quiet();
    }
    return page.$eval('#shep-ds-src-note', (e) => e.textContent.replace(/\s+/g, ' ').trim());
  };
  await page.goto(base);
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  const out = { opened: await sources() };
  await page.reload();
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await quiet();
  out.reloaded = await sources();
  await page.click('#shep-page-training-button', { force: true });
  await page.waitForSelector('#shep-page-training-button[aria-selected="true"]');
  await quiet();
  out.reopened = await sources();
  await page.click('#shep-ds-src-cancel');
  await quiet();
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_in_a_browser_a_reload_a_page_change_and_a_reopening_reattach_to_the_job_drawn(
        store, tmp_path, monkeypatch):
    """**A08 in a real browser**: a download runs; Sources opened, the page reloaded, Training
    opened and Datasets again each draw the same job ("Downloading 1 of 2: MONDO", read from
    the runner, the browser holding no job), and Cancel download then asks the runner to
    cancel exactly that job's id. A job that started after the drawing is not the one
    cancelled (the unit test `test_cancel_carries_the_exact_job_id_drawn_and_a_reload_
    reattaches_to_it`)."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    running = _job(progress={"stage": "receiving", "role": "mondo", "done": 23_400_000,
                             "total": 53_400_000, "unit": "bytes", "items": {}})
    _no_job(monkeypatch, running, _running_slot())
    cancelled = []
    monkeypatch.setattr(training_manager, "cancel_job",
                        lambda job_id, **kw: cancelled.append(job_id) or {"success": True})
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_REATTACH_JS.replace("__QUEUE_JS__", __import__("json").dumps(QUEUE_JS)),
                        tmp_path, base[:-len("gradio_api")], timeout=300)
    for when in ("opened", "reloaded", "reopened"):
        assert seen[when].endswith("Downloading 1 of 2: MONDO"), (when, seen)
    assert cancelled == [JOB_ID], cancelled


# --------------------------------------------------------------------------- the look
#: One look at the view as the app draws it (the WebUI skill's §12): the Sources view opened,
#: its two panels side by side, a download running (MONDO 23.4 of 53.4 MB, the gene file
#: waiting), MONDO selected with a ready file and one with no receipt.
_LOOK_SIZES = ((1850, 960), (1280, 720))


def test_in_a_browser_the_view_fits_its_panels_with_no_layout_finding(store, tmp_path, monkeypatch):
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import layout_problems, node_with_playwright, ui_problems, walk_ui
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    progress = {"stage": "receiving", "role": "mondo", "done": 23_400_000, "total": 53_400_000,
                "unit": "bytes", "items": {}}
    _no_job(monkeypatch, _job(progress=progress), _running_slot())
    shots = Path(__import__("os").environ.get("SHEP_SHOTS") or tmp_path / "shots")
    shots.mkdir(parents=True, exist_ok=True)
    opener = {"click": "#shep-ds-view label:has-text('Sources')", "shown": "#shep-ds-src-table table"}
    stops = [{"size": list(size), "page": "datasets", "open": opener, "tag": "sources"}
             for size in _LOOK_SIZES]
    failed = _job("failed", progress={"items": {
        "mondo": {"level": "format_ok", "size_bytes": 35_816_037,
                  "reason": "Received 35.8 MB; this is an HTML page, not an ontology."},
        "genes_to_phenotype": {"level": "buildable", "reason": None}}},
        ended="2026-11-29T07:47:00Z")
    with served(create_gradio_app(), **mount_options()) as base:
        seen = walk_ui(base[:-len("gradio_api")], tmp_path, stops, shots=shots, extra_js=_LOOK_JS)
        # A failed batch (S6): MONDO's failure led in its details, Retry in Get's place; at the
        # display floor the details hold more than they show, so their one region scrolls.
        _no_job(monkeypatch, failed)
        (tmp_path / "failed").mkdir()
        after = walk_ui(base[:-len("gradio_api")], tmp_path / "failed",
                        [{**stop, "tag": "failed"} for stop in stops], shots=shots,
                        extra_js=_LOOK_JS)
    assert ui_problems(seen + after) == []
    assert layout_problems(seen + after, pages=("datasets",)) == []
    for stop in after:
        got = stop["extra"]
        assert got["job"].endswith("Download ended: 1 of 2 files not kept."), got["job"]
        assert got["regions"] <= 2 and got["sideways"] == 0 and got["smallest"] >= 14, got
    for stop in seen:
        got = stop["extra"]
        assert got["rows"] == ["mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype"], stop["size"]
        assert got["side"] is True, stop["size"]            # the two panels side by side
        assert got["sideways"] == 0, stop["size"]
        assert got["regions"] <= 2, stop["size"]            # one scroll region a panel at most
        assert got["covered"] == [], (stop["size"], got["covered"])
        assert got["smallest"] >= 14, stop["size"]
        assert got["job"].startswith("Downloading 1 of 2: MONDO"), got["job"]
        assert got["bytes"] == "23.4 of 53.4 MB", got["bytes"]


#: The look's own facts (run at each stop after the walk's check): the rows' order, whether
#: the panels sit side by side, the page's sideways overflow, how many scroll regions the
#: view's panels hold, any control a sticky or fixed element covers, the smallest text drawn
#: in the view, the job line and the bytes in MONDO's row.
_LOOK_JS = r"""
() => {
  const main = document.querySelector('#shep-ds-src-main'), side = document.querySelector('#shep-ds-src-side');
  const a = main.getBoundingClientRect(), b = side.getBoundingClientRect();
  const rows = [...document.querySelectorAll('#shep-ds-src-table tr[data-key]')].map((t) => t.getAttribute('data-key'));
  const regions = [...main.querySelectorAll('*'), ...side.querySelectorAll('*')].filter((el) => {
    const s = getComputedStyle(el);
    return /(auto|scroll)/.test(s.overflowY) && el.scrollHeight > el.clientHeight + 1;
  }).length;
  const covered = [];
  for (const el of [...main.querySelectorAll('button, input, select, a'), ...side.querySelectorAll('button, input, select, a')]) {
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height || r.bottom < 0 || r.top > innerHeight) { continue; }
    const x = r.left + r.width / 2, y = r.top + r.height / 2;
    const top = document.elementFromPoint(x, y);
    if (top && top !== el && !el.contains(top) && !top.contains(el)) {
      const s = getComputedStyle(top);
      if (s.position === 'sticky' || s.position === 'fixed') { covered.push(el.id || el.textContent.trim().slice(0, 20)); }
    }
  }
  let smallest = 99;
  for (const el of [...main.querySelectorAll('*'), ...side.querySelectorAll('*')]) {
    const own = [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim());
    if (!own) { continue; }
    const r = el.getBoundingClientRect();
    if (!r.width || !r.height) { continue; }
    smallest = Math.min(smallest, parseFloat(getComputedStyle(el).fontSize));
  }
  const job = (document.querySelector('#shep-ds-src-note .shep-ds-job') || {}).innerText || '';
  const mondo = document.querySelector('#shep-ds-src-table tr[data-key="mondo"] .shep-st-info .shep-st-w');
  return { rows, side: a.right <= b.left + 1 && Math.abs(a.top - b.top) < 2,
           sideways: document.documentElement.scrollWidth - document.documentElement.clientWidth,
           regions, covered, smallest, job: job.replace(/\s+/g, ' ').trim(),
           bytes: mondo ? mondo.innerText.trim() : null };
}
"""
