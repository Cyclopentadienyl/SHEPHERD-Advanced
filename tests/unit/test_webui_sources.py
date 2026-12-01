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

import copy
import dataclasses
import functools
import hashlib
import re
from datetime import datetime, timezone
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


#: What `sources_view.draw` writes, by name, in its order (`sources_view.DRAWN`).
DRAWN_NAMES = ("table", "get", "cancel", "note", "details", "add_box", "origin", "pick", "add",
               "add_note", *(f"choose_{role}" for role in sv.SOURCE_ROLES),
               *(f"why_{role}" for role in sv.SOURCE_ROLES), "drawn")


def _named(outputs) -> dict:
    assert len(outputs) == len(DRAWN_NAMES) == sv.DRAWN
    return dict(zip(DRAWN_NAMES, outputs))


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
    outputs = _named(sv.draw(data, "mondo", {}, {}, READ_ONLY, None))
    table, get, note, details, pick, add, add_note, drawn = (
        outputs[k] for k in ("table", "get", "note", "details", "pick", "add", "add_note", "drawn"))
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


def test_text_a_file_holds_that_no_answer_can_carry_never_takes_the_view_down(store):
    """Review fix DS-R1, the reviewer's case and its neighbours: MONDO's receipt
    holding a lone surrogate in its declared version (JSON's ``\\ud800``), and
    an import-folder file whose name is not UTF-8. The view's answer is encoded
    as Gradio encodes every answer (`ORJSONResponse`, which refused it, and the
    whole view with the three other files went); now MONDO's file is not ready
    and says so by the field, the other roles are drawn as before, the import
    folder's odd name is listed escaped and never offered, and the build form's
    choices (the same store's list) are an answer too. Valid text of every
    script stays as it was written."""
    import json
    import os

    from gradio.routes import ORJSONResponse

    from src.webui.components import build_form as bf

    root, intake, shas = store["root"], store["intake"], store["shas"]
    receipt = next((root / "mondo" / shas["mondo"]).glob("receipt-*.json"))
    doc = json.loads(receipt.read_text())
    doc["declared_version"] = "bad\ud800text"
    receipt.write_text(json.dumps(doc))
    hpo = next((root / "hpo" / shas["hpo"]).glob("receipt-*.json"))
    doc = json.loads(hpo.read_text())
    doc["declared_version"] = "2026-09 版本 🧬"
    hpo.write_text(json.dumps(doc))
    with open(os.fsencode(str(intake)) + b"/mondo\xff.obo", "wb") as handle:
        handle.write(b"format-version: 1.2\n")

    data = sv.read_sources(operator=True)
    for role in (None, *sv.SOURCE_ROLES):
        ORJSONResponse({"data": sv.draw(data, role, {}, {}, OPERATOR, None)})
    files = {(f["role"], f["sha256"]): f for f in data["files"]}
    mondo = files[("mondo", shas["mondo"])]
    assert not mondo["buildable"] and "declared_version is not text" in mondo["problem"]
    assert files[("hpo", shas["hpo"])]["buildable"]
    assert files[("phenotype_hpoa", shas["phenotype_hpoa"])]["buildable"]
    assert "2026-09 版本 🧬" in _row(sv.roles_table_html(data, None, {}, {}, ticks_on=True), "hpo")
    odd = [i for i in data["intake"]["mondo"]["items"] if i["problem"]]
    assert [i["name"] for i in odd] == ["mondo\\xff.obo"]
    assert [v for _label, v in sv.intake_choices(data, "mondo")] == ["mondo-2026-11-03.obo"]

    form = bf.fresh_files({})
    ORJSONResponse({"data": [form, bf.pick_choices(form, "mondo"), bf.pick_choices(form, "hpo")]})
    assert [v for _label, v in bf.pick_choices(form, "mondo")] == []
    assert [v for _label, v in bf.pick_choices(form, "hpo")] == [shas["hpo"]]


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
    # A batch with a copy is not called a download. HPO, never reached, was not kept either
    # (the service's rule, which a Retry follows: the fix stage's F4).
    mixed = _job("failed", items=(("mondo", "server_file"), ("hpo", "configured")),
                 progress={"items": {"mondo": {"level": "none", "reason": "Not received."}}})
    assert _text(sv.job_line_html(mixed)).startswith("Get ended: 2 of 2 files not kept.")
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


def test_a_kept_copy_that_changed_is_said_whole_in_the_failures_lead(store, monkeypatch):
    """Review fix DS-R3 as the page says it: the store's own refusal of a kept copy that
    no longer matches its digest (a real publish, not a made-up reason), in MONDO's row and
    the details' one-line lead, whole (a lead past its length is cut mid-word with "…").
    **The store states the fact, the page the way forward** (review fix R12S-4, 2026-12-01):
    the store's words once ended in their own advice ("…and retry") and the page appended
    its generic one ("Retry, change the source, …"), doubling it and inviting a Retry that
    is refused again until the copy is removed. Now the item's cause chooses the one way
    forward; a copy that could not be looked at (no cause) keeps the generic ones, and a
    sent file is sent again, not retried."""
    root, sha = store["root"], store["shas"]["mondo"]
    kept = next((root / "mondo" / sha).glob("mondo.obo"))
    right = kept.read_bytes()
    kept.chmod(0o644)
    kept.write_bytes(right.replace(b"name:", b"nAme:", 1))
    staged = root / ".stage-again"
    staged.write_bytes(right)
    [receipt] = next(e for e in source_store.list_store(root) if e.sha256 == sha).receipts
    again = dataclasses.replace(receipt, job_id=OTHER_JOB, acquired_at="2026-11-29T08:00:00Z")
    with pytest.raises(source_store.SourceRefused) as refused:
        source_store.publish(root, "mondo", staged, again)
    assert refused.value.cause == source_store.KEPT_COPY_DIFFERS
    assert "retry" not in refused.value.reason.lower() and "remove" not in refused.value.reason

    def lead_of(choice, cause, reason=refused.value.reason):
        job = _job("failed", items=((("mondo", choice)),), progress={"items": {"mondo": {
            "level": "buildable", "reason": reason, "size_bytes": len(right),
            **({"cause": cause} if cause else {})}}}, ended="2026-11-29T08:00:05Z")
        _no_job(monkeypatch, job)
        data = sv.read_sources(operator=True)
        assert r.status_mark("error", "Not kept") in _row(
            sv.roles_table_html(data, "mondo", {}, {}, ticks_on=True), "mondo")
        return _text(sv.details_html(data, "mondo", {}, True)).split("Details ›")[0].strip()

    lead = lead_of("server_file", refused.value.cause)
    assert (f"Not kept. The copy kept as {sha[:12]} does not match its digest. Nothing was "
            "replaced. Remove that copy from the source files folder, then retry.") in lead
    assert "…" not in lead.split("Not kept.", 1)[1], "the lead was cut"
    assert sv.NEXT_AFTER_FAILURE not in lead and lead.lower().count("retry") == 1
    sent = lead_of("upload", refused.value.cause)
    assert sent.endswith("Remove that copy from the source files folder, then send the file "
                         "again from this computer.")
    unread = lead_of("server_file", None,
                     f"the copy kept as {sha[:12]} cannot be read (Permission denied); "
                     "nothing was replaced")
    assert "Remove" not in unread and unread.endswith(sv.NEXT_AFTER_FAILURE)


def test_a_receipt_that_cannot_be_read_is_named_as_what_to_remove(store, monkeypatch):
    """Review fix R12S-3, the reviewer's state through the page: MONDO's only receipt holds
    a lone surrogate, so its file is listed not usable and the view offers Get. Getting the
    same file again said it was kept and buildable, added a receipt, and the store went on
    listing it not usable. Now the job's own progress (written by the real acquisition) says
    it was not kept, with the store's reason naming the receipt, the way forward is to
    remove that receipt, and the store is as it was; once it is removed, the same Get keeps
    the file.

    **The lead is the state and its consequence, whole** (review fix R12S-R3, 2026-12-01):
    the store's reason put the receipt's own why first, so the shared 140-character cut
    landed inside it, left a parenthesis open, and filled the lead with a field code and the
    receipt's 60-character file name, the consequence never reaching it. Now the reason
    states the fact and its consequence first (`source_store.RECEIPT_IN_THE_WAY`), the lead
    is those words alone, and the receipt's name and its own why are under Details › Why."""
    import json

    from src.kg.acquire import AcquireItem, acquire
    from src.ontology.download import DestinationPolicy
    from src.utils.job_progress import JobProgress, read_progress

    root, sha = store["root"], store["shas"]["mondo"]
    [bad] = (root / "mondo" / sha).glob("receipt-*.json")
    doc = json.loads(bad.read_text())
    doc["declared_version"] = "bad\ud800text"
    bad.write_text(json.dumps(doc))
    listed = {e.sha256: e for e in source_store.list_store(root)}
    assert not listed[sha].buildable
    path = store["intake"] / "right.obo"
    path.write_bytes((FIXTURES / "mondo.obo").read_bytes())
    progress = store["root"].parent / f"{OTHER_JOB}.progress.json"
    item = AcquireItem("mondo", "server_file", path=path, locator="right.obo")
    [again] = acquire(root, [item], job_id=OTHER_JOB, policy=DestinationPolicy(),
                      progress=JobProgress(progress))
    assert (again.kept, again.level, again.cause) == (
        False, "buildable", source_store.KEPT_RECEIPT_UNUSABLE)
    assert bad.name in again.reason and "no receipt was added" in again.reason
    assert [p.name for p in (root / "mondo" / sha).glob("receipt-*.json")] == [bad.name]

    job = _job("failed", items=(("mondo", "server_file"),), job_id=OTHER_JOB,
               progress=read_progress(progress), ended="2026-11-29T08:00:05Z")
    _no_job(monkeypatch, job)
    data = sv.read_sources(operator=True)
    text = _text(sv.details_html(data, "mondo", {}, True))
    lead = text.split("Details ›")[0].strip()
    said = (f"Not kept. The copy kept as {sha[:12]} is not usable while a receipt beside it "
            "cannot be used.")
    assert lead.endswith(f"{said} Remove that receipt from the source files folder, then "
                         "retry."), lead
    shown = lead.split("Not kept.", 1)[1]
    assert "…" not in shown, "the lead was cut"
    assert len(said.split()) <= 20, "the skill's message shape: a lead of 20 words or fewer"
    assert bad.name not in shown and "declared_version" not in shown and "(" not in shown
    assert sv.NEXT_AFTER_FAILURE not in lead
    why = text.split("Details ›", 1)[1]
    assert f"The receipt {bad.name} cannot be read (declared_version is not text" in why

    bad.unlink()  # the operator removes the receipt that cannot be read
    [third] = acquire(root, [item], job_id="sources-20261129-090000-abcdef",
                      policy=DestinationPolicy())
    assert third.kept and third.stored.buildable


def test_a_source_url_in_the_settings_file_that_is_not_text_never_takes_the_view_down(
        store, tmp_path, monkeypatch):
    """Review fix R12S-2, the reviewer's probe through the Sources view's answer: the saved
    settings file (`SHEPHERD_SETTINGS_FILE`) holding MONDO's source URL with a lone
    surrogate (JSON's escape, as a hand edit leaves it). It was read as fine, its URL
    checks passed, and the view's answer failed for every role. Now the file reads as one
    that cannot be read, with its existing words naming the place and never the value;
    every role's answer encodes as Gradio encodes every answer."""
    import json

    from gradio.routes import ORJSONResponse

    url = "https://purl.obolibrary.org/obo/mondo\ud800.obo"
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"format": "shepherd-deployment-settings/1",
                                    "applied": {"source_urls": {"mondo": [url]}},
                                    "saved": {"source_urls": {"mondo": [url]}}}))
    monkeypatch.setenv("SHEPHERD_SETTINGS_FILE", str(settings))
    data = sv.read_sources(operator=True)
    for role in (None, *sv.SOURCE_ROLES):
        ORJSONResponse({"data": sv.draw(data, role, {}, {}, OPERATOR, None)})
    problem = data["sources"]["mondo"]["problem"]
    assert "cannot be read" in problem and "applied.source_urls.mondo[0] is not text" in problem
    assert "\ud800" not in json.dumps(data["sources"], ensure_ascii=False)


def test_a_source_url_in_the_legacy_yaml_that_is_not_text_never_takes_the_view_down(
        store, tmp_path, monkeypatch):
    """Review fix R12S-R1, the reviewer's probe through the Sources view's answer: the legacy
    deployment YAML (`load_ontology_settings`, the layer "deployment.yaml") holding MONDO's
    source URL with a lone surrogate, YAML's double-quoted escape as a hand edit leaves it.
    R12S-2 held the settings file to the plain-data rule; this layer, the view's other
    configured-URL reader, was read as fine, its scheme check passed, and the view's answer
    failed for every role. Now its reader refuses the file with its own refusal, naming the
    place and never the value, and every role's answer encodes as Gradio encodes every
    answer."""
    import json

    from gradio.routes import ORJSONResponse

    from src.ontology import settings as settings_module

    legacy = tmp_path / "deployment.yaml"
    legacy.write_text('ontology:\n  sources:\n    mondo:\n'
                      '      - "https://purl.obolibrary.org/obo/mondo\\ud800.obo"\n',
                      encoding="utf-8")
    monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", legacy)
    data = sv.read_sources(operator=True)
    for role in (None, *sv.SOURCE_ROLES):
        ORJSONResponse({"data": sv.draw(data, role, {}, {}, OPERATOR, None)})
    for role in sv.SOURCE_ROLES:
        problem = data["sources"][role]["problem"]
        assert "holds a value that is not plain data" in problem, problem
        assert "ontology.sources.mondo[0] is not text" in problem, problem
    assert "\ud800" not in json.dumps(data["sources"], ensure_ascii=False)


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
    outputs = _named(sv.draw(data, "mondo", {}, {}, OPERATOR, None, pick="mondo-2026-11-03.obo"))
    get, cancel, note, details, add, drawn = (
        outputs[k] for k in ("get", "cancel", "note", "details", "add", "drawn"))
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


def _not_text(receipt: Path) -> None:
    """`receipt` holding a lone surrogate in its declared version, as a hand edit leaves it
    (JSON's ``\\ud800``): the reviewer's DS-R1 state, which the store lists not usable."""
    import json

    doc = json.loads(receipt.read_text())
    doc["declared_version"] = "bad\ud800text"
    receipt.write_text(json.dumps(doc))


def test_a_files_details_open_under_its_row_across_the_whole_table(store):
    """Review fix R12S-7 (the owner's look): a file's receipt facts behind "Details ›" were a
    summary list inside the narrow Acquired cell, where its key column left the values a few
    pixels at the display floor (values cut, or a character a line: "98 / 8 / by / te / s").
    Now each file with facts has a row of its own under its row, spanning every column, its
    one "Details ›" on the row's edge; the Acquired cell says how the file was acquired."""
    root, sha = store["root"], store["shas"]["mondo"]
    [bad] = (root / "mondo" / sha).glob("receipt-*.json")
    _not_text(bad)
    data = sv.read_sources(operator=True)
    for role in ("mondo", "hpo"):
        html = sv.details_html(data, role, {}, True)
        body = re.search(r'<table class="shep-tbl shep-ds-files"[^>]*>.*?<tbody>(.*?)</tbody>',
                         html, re.S).group(1)
        rows = re.findall(r"<tr[^>]*>.*?</tr>", body, re.S)
        files = [row for row in rows if "shep-ds-morerow" not in row]
        assert files and all("<details" not in row for row in files), role
        for row, after in zip(rows, rows[1:] + [""]):
            if 'class="shep-ds-joined"' in row:
                assert after.startswith('<tr class="shep-ds-morerow"><td colspan="4">'
                                        '<details class="shep-more shep-ds-rcpt"><summary>'
                                        f"{r.DETAILS_WORD}</summary>"), (role, after[:120])
        assert body.count("shep-ds-morerow") == body.count("shep-ds-joined") >= 1, role
    why = _text(sv.details_html(data, "mondo", {}, True))
    # The unreadable receipt is named once, by its file name: its folder is the digest's.
    assert why.count("receipt-") == 1 and "<sources>" not in why and str(root) not in why


def test_in_a_browser_a_files_details_never_squeeze_a_value(store, tmp_path, monkeypatch):
    """R12S-7 measured where it was seen: at the owner's window and at the display floor
    (1280 × 720), each file's "Details ›" opened, for MONDO (a receipt that cannot be read:
    Size and a long Why) and HPO (From, Size, Rows, Job). Every value is at least as wide as
    the widest key beside it (at the floor the values were a few pixels wide in the Acquired
    cell), the list spans the table, and the page never scrolls sideways."""
    import json

    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    root, sha = store["root"], store["shas"]["mondo"]
    [bad] = (root / "mondo" / sha).glob("receipt-*.json")
    _not_text(bad)
    script = _DETAILS_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")])
    assert set(seen) == {"1850x960", "1280x720"}, seen
    for size, roles in seen.items():
        for role, got in roles.items():
            assert got["lists"] >= 1, (size, role, got)
            assert got["value_min"] >= got["key_max"] > 0, (size, role, got)
            assert got["list_w"] >= 0.9 * got["table_w"], (size, role, got)
            assert got["sideways"] == 0, (size, role, got)


#: Opens Sources, then for each size and role every file's "Details ›" in the details panel,
#: and measures the opened summary lists (`test_in_a_browser_a_files_details_never_squeeze_a_value`).
_DETAILS_JS = r"""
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
                               { polling: 'raf', timeout: 30000 });
  };
  await page.goto(base);
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await page.click('#shep-tab-research-button', { force: true });
  await page.click('#shep-page-datasets-button', { force: true });
  await page.waitForSelector('#shep-ds-view', { state: 'visible' });
  await quiet();
  await page.click("#shep-ds-view label:has(input[value='sources'])");
  await page.waitForSelector('#shep-ds-src-main', { state: 'visible' });
  await quiet();
  const out = {};
  for (const [w, h] of [[1850, 960], [1280, 720]]) {
    await page.setViewportSize({ width: w, height: h });
    await quiet();
    const at = out[`${w}x${h}`] = {};
    for (const role of ['mondo', 'hpo']) {
      await page.click(`#shep-ds-src-table tr[data-key="${role}"] td:nth-child(2)`);
      await quiet();
      await page.waitForSelector('#shep-ds-src-details .shep-ds-files');
      await page.$$eval('#shep-ds-src-details details.shep-ds-rcpt', (all) => all.forEach((d) => { d.open = true; }));
      await page.waitForTimeout(200);
      at[role] = await page.evaluate(() => {
        const lists = [...document.querySelectorAll('#shep-ds-src-details details.shep-ds-rcpt[open] .shep-kv')];
        const width = (el) => el.getBoundingClientRect().width;
        const keys = lists.flatMap((l) => [...l.querySelectorAll(':scope > dt')].map(width));
        const values = lists.flatMap((l) => [...l.querySelectorAll(':scope > dd')].map(width));
        const table = document.querySelector('#shep-ds-src-details table.shep-ds-files');
        return { lists: lists.length, key_max: Math.max(0, ...keys), value_min: Math.min(...values),
                 list_w: Math.min(...lists.map(width)), table_w: table ? table.clientWidth - 24 : 0,
                 sideways: document.documentElement.scrollWidth - document.documentElement.clientWidth };
      });
    }
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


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
    assert sv._on_get(drawn, data, refused)[1]["words"].startswith("Refused")
    assert sv._on_cancel({"job_id": JOB_ID}, data, refused)["words"].startswith("Refused")
    assert sv._on_save_source(data, "mondo", MONDO_URLS[0], {}, refused)[0] == gr.update()
    tick = sv._on_tick(data, {}, {}, OPERATOR, drawn, _Event({"tick": "hpo", "on": True}), refused)
    assert tick == [gr.update()] * 6
    act = sv._on_details_act(sv.VIEW, data, "mondo", {}, {}, OPERATOR, {}, None,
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
        sv.VIEW, data, "mondo", {}, {}, OPERATOR, {}, None, _Event({"act": "check", "sha": unchecked}),
        request)
    assert choices == {"mondo": {"method": "adopted", "sha256": unchecked}}
    assert override == {"mondo": True}
    forged = sv._on_details_act(sv.VIEW, data, "mondo", override, choices, OPERATOR, {}, None,
                                _Event({"act": "check", "sha": "f" * 64}), request)
    assert forged[0] == gr.update(), "only a listed file with no receipt can be checked"
    choices, override, *rest = sv._on_add(data, "hpo", "mondo-2026-11-03.obo", override, choices,
                                          OPERATOR, request)
    drawn = _named(rest[:sv.DRAWN])["drawn"]
    assert drawn["label"] == "Get 3 files"
    spent, said = sv._on_get(drawn, data, request)
    assert said is None
    left_override, left_choices, *_views, cleared = sv._spend(spent, override, choices)
    (items,) = sent
    assert items == [
        source_acquisition.RequestItem("mondo", "adopted", sha256=unchecked),
        source_acquisition.RequestItem("hpo", "server_file", intake_name="mondo-2026-11-03.obo"),
        source_acquisition.RequestItem("genes_to_phenotype", "configured"),
    ]
    # Started: the batch's ticks and choices are spent (in the selection group, `_spend`).
    assert left_override == {} and left_choices == {} and cleared is None
    # Refused: the service's words, without a server path or a semicolon, stay beside Get.
    monkeypatch.setattr(source_acquisition, "start", lambda items: {
        "success": False, "job_id": None, "status": "idle",
        "error": f"No mondo file x is kept in {store['root']}; nothing was started."})
    spent, said = sv._on_get(drawn, data, request)
    assert spent is None, "nothing started, nothing spent"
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
    spent, _said = sv._on_get(drawn, data, operator_request(monkeypatch))
    assert asked == [JOB_ID] and spent == [], "a Retry submits none of the reader's choices"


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
    answer = redraw.fn(sv.VIEW, None, {}, {}, OPERATOR, None, None, None)
    assert answer[-1]["job_id"] == JOB_ID and answer[2]["job"][0] == JOB_ID
    assert redraw.fn(dsp.WORKSPACES, None, {}, {}, OPERATOR, None, None, None) == \
        [gr.update()] * (3 + sv.DRAWN)


def test_change_source_keeps_each_roles_draft_and_saves_one_role(store, monkeypatch):
    """A03: a draft per role, kept while another role is chosen and while another is saved;
    a Save writes that role's addresses only, through the one writer."""
    from tests.fixtures.operator_access import operator_request

    saved = []
    monkeypatch.setattr(locations, "save_source_urls", lambda role, urls: saved.append(
        (role, urls)) or locations.SaveAndApply(locations.SaveOutcome(True, "Saved."), None))
    data = sv.read_sources(operator=True)
    request = operator_request(monkeypatch)
    opened = sv._on_details_act(sv.VIEW, data, "mondo", {}, {}, OPERATOR, {}, None, _Event({"act": "change"}),
                                request)
    assert opened[2] is True and opened[4]["visible"] is True
    assert opened[6]["value"] == sv.form_text(data, "mondo", {})
    demo, ctx, fns = _page()
    row = fns["_on_row"]
    mine = "https://mirror.example/mondo.obo"
    answer = row.fn(data, "mondo", {}, {}, OPERATOR, None, True, mine, {}, None,
                    _Event({"key": "hpo"}))
    role, *_drawn, drafts, head, urls, note = answer
    assert role == "hpo" and drafts == {"mondo": mine} and "for HPO" in head
    hpo = "https://mirror.example/hp.obo\nhttps://mirror.example/hp.owl"
    left, said, done = sv._on_save_source(data, "hpo", hpo, drafts, request)
    assert saved == [("hpo", ["https://mirror.example/hp.obo", "https://mirror.example/hp.owl"])]
    assert left == {"mondo": mine}, "the other role's draft is kept"
    assert "Saved at" in said and done
    # Back on MONDO, its draft is what the form shows.
    back = row.fn(data, "hpo", {}, {}, OPERATOR, None, True, hpo, left, None,
                  _Event({"key": "mondo"}))
    assert back[-2]["value"] == mine
    # Refused, the writer's words, and the draft stays.
    monkeypatch.setattr(locations, "save_source_urls", lambda role, urls: locations.SaveAndApply(
        locations.SaveOutcome(False, "Nothing was saved.", {"source_urls": "the source URL for "
                                                            "mondo is refused: x; y"}), None))
    drafts, said, done = sv._on_save_source(data, "mondo", mine, {}, request)
    assert drafts == {"mondo": mine} and "refused" in said and ";" not in _text(said)
    assert done == gr.update()


@pytest.mark.parametrize("allowed", [False, True])
def test_save_stores_an_address_the_server_will_not_fetch_and_warns_beside_it_and_on_its_row(
        store, monkeypatch, tmp_path, allowed):
    """BACKLOG 83 (the owner's decision of 2026-12-01; A20-F1): Change source… saved A20's
    fixture route on 127.0.0.1 with no warning, and the next Get ended "4 of 4 files not
    kept". No GUI control admits such a host (only the server's configuration does,
    ``ontology.allowed_hosts``); Save still stores the address, and where the download's own
    destination rule (judged with no lookup) will refuse it, the note beside Save and the
    role's row say in one sentence that the server will not fetch it and why, the setting
    only in the trailing Ref. A name is never looked up at Save: the note says the Get checks
    it when it fetches it. An allowed host is fetched, so nothing warns. Fails on f219a9e:
    "Saved at … The next Get takes them." alone, and no warning on the row."""
    import html as html_lib
    import socket

    from src.ontology import settings as settings_module
    from tests.fixtures.operator_access import operator_request

    def refuse(*args, **kwargs):
        raise AssertionError(f"a lookup was made: {args}")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    config = tmp_path / "deployment.yaml"
    config.write_text("ontology:\n  allowed_hosts:\n    - 127.0.0.1\n" if allowed else "{}\n")
    monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", config)
    data = sv.read_sources(operator=True)
    fixture = "http://127.0.0.1:18931/mondo.obo"
    text = f"{fixture}\nhttps://mirror.example/mondo.owl"
    drafts, said, done = sv._on_save_source(data, "mondo", text, {},
                                            operator_request(monkeypatch))
    assert done and drafts == {}
    # Stored whatever the rule finds: the next Get takes it.
    assert locations.source_settings_view()["mondo"].urls == (
        fixture, "https://mirror.example/mondo.owl")
    def words(html):
        return [" ".join(html_lib.unescape(re.sub(r"<[^>]+>", "", line)).split())
                for line in re.findall(r"<p[^>]*>(.*?)</p>", html)]

    note = words(said)
    assert note[0].startswith("● Saved at ") and note[0].split(" UTC. ", 1)[1] == (
        "The next Get takes them, and checks a name's address when it fetches it.")
    warning = ("▲ Will not be fetched: 127.0.0.1 is not a public address, and the server's "
               "configuration does not allow it. Ref: ontology.allowed_hosts (deployment "
               "configuration)")
    row = words(sv.roles_table_html(sv.read_sources(operator=True), "mondo", {}, {},
                                    ticks_on=True))
    if allowed:
        assert note[1:] == [] and not any("Will not be fetched" in line for line in row), row
    else:
        assert note[1:] == [warning], note
        assert row == [warning], "said once, on MONDO's row"
        assert 'shep-st-warn' in said and '<code class="shep-tok">' in said


def test_saves_note_is_placed_by_the_shared_beside_rule_with_no_class_of_its_own():
    """PKUX-R1 (the review of wt/pk-ux, 2026-12-01): to draw Save's note with a warning under
    Save and Close, the lane wrapped it in ``shep-ds-wide`` and gave that a rule of the page's
    sheet. That class was retired at debb7ea (a table cell's wide form, switched by a window
    query that no longer exists), and `test_webui_datasets.py::
    test_a_row_is_one_line_and_in_use_is_no_input_box` holds the sheet free of it. The note
    is drawn as the page draws its notes now: its parts as the foot's lines
    (``shep-ds-ftline``, as beside Get), placed by the shared rule for words beside a control
    (``shep-beside`` in a ``shep-beside-row``: beside Save and Close while it is one line,
    else a line of its own under them, as the layout pass measures it), never by a class set
    from a guess at its length. Fails on 5a66600: the wrapper class, and the note a
    ``shep-ds-ftnote``. In a browser:
    `test_in_a_browser_saves_note_stands_beside_save_only_while_it_is_one_line`."""
    saved = sv.save_outcome_html("07:44 UTC", {"unfetched": ("http://127.0.0.1:1/x.obo",)})
    lines = re.findall(r'<div class="shep-ds-ftline">(<p class="shep-reason">.*?</p>)</div>',
                       saved)
    assert len(lines) == 2 and "".join(f'<div class="shep-ds-ftline">{line}</div>'
                                       for line in lines) == saved
    assert "Saved at 07:44 UTC." in lines[0] and "Will not be fetched" in lines[1]
    short = sv.save_outcome_html("07:44 UTC", {})
    assert re.fullmatch(r'<div class="shep-ds-ftline"><p class="shep-reason">.*</p></div>', short)
    assert "shep-ds-wide" not in sv.PAGE_CSS and "shep-ds-wide" not in dsp.PAGE_CSS
    demo, _ctx, _fns = _page()
    (note,) = [b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "shep-ds-src-save-note"]
    assert "shep-beside" in note.elem_classes and "shep-ds-ftnote" not in note.elem_classes
    foot = next(b for b in demo.blocks.values()
                if isinstance(b, gr.Row) and note in getattr(b, "children", []))
    assert {"shep-panel-ft", "shep-beside-row"} <= set(foot.elem_classes), foot.elem_classes
    assert [getattr(b, "elem_id", None) for b in foot.children] == [
        sv.SAVE_ID, "shep-ds-src-close", "shep-ds-src-save-note"]


def test_in_a_browser_saves_note_stands_beside_save_only_while_it_is_one_line(
        store, tmp_path, monkeypatch):
    """PKUX-R1 measured at the owner's window and at the display floor (1280 × 720): Save's
    note with a warning (an address the server will not fetch, BACKLOG 83) is more than a
    line, so it stands on a line of its own under Save and Close, from the foot's edge; the
    one-line note of a public address stands beside Close (the shared ``shep-beside``
    rule, as the layout pass measures it). The page never scrolls sideways."""
    import json

    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    script = _SAVE_NOTE_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")])
    assert set(seen) == {"long", "short"}, seen
    for kind, sizes in seen.items():
        assert set(sizes) == {"1850x960", "1280x720"}, (kind, sizes)
        for size, got in sizes.items():
            save, close, note = got["save"], got["close"], got["note"]
            assert got["sideways"] == 0, (kind, size, got)
            assert note["right"] <= got["foot"]["right"] + 1, (kind, size, got)
            if kind == "long":
                assert "Will not be fetched" in got["words"] and got["lines"] >= 2, (kind, size, got)
                assert note["top"] >= max(save["bottom"], close["bottom"]) - 1, (kind, size, got)
                assert abs(note["left"] - save["left"]) <= 1, (kind, size, got)
            else:
                assert "Will not be fetched" not in got["words"] and got["lines"] == 1, (
                    kind, size, got)
                assert note["left"] >= close["right"], (kind, size, got)
                assert note["top"] < save["bottom"] and note["bottom"] > save["top"], (
                    kind, size, got)


#: Opens Sources › MONDO › Change source…, saves an address the server will not fetch, then a
#: public one, and measures Save's note against Save and Close at each size
#: (`test_in_a_browser_saves_note_stands_beside_save_only_while_it_is_one_line`).
_SAVE_NOTE_JS = r"""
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
                               { polling: 'raf', timeout: 30000 });
  };
  // The note's box held still for five frames in a row: the layout pass has placed it.
  const settled = () => page.waitForFunction(() => {
    const n = document.querySelector('#shep-ds-src-save-note');
    const r = n.getBoundingClientRect(), key = [r.left, r.top, r.right, r.bottom].join();
    const s = window.__noteSettle = window.__noteSettle || { key: '', n: 0 };
    s.n = s.key === key ? s.n + 1 : 0;
    s.key = key;
    return s.n >= 5;
  }, null, { polling: 'raf', timeout: 30000 });
  await page.goto(base);
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await page.click('#shep-tab-research-button', { force: true });
  await page.click('#shep-page-datasets-button', { force: true });
  await page.waitForSelector('#shep-ds-view', { state: 'visible' });
  await quiet();
  await page.click("#shep-ds-view label:has(input[value='sources'])");
  await page.waitForSelector('#shep-ds-src-main', { state: 'visible' });
  await quiet();
  await page.click('#shep-ds-src-table tr[data-key="mondo"] td:nth-child(2)');
  await quiet();
  await page.click('#shep-ds-src-change');
  await page.waitForSelector('#shep-ds-src-urls textarea', { state: 'visible' });
  const out = {};
  for (const [kind, address] of [['long', 'http://127.0.0.1:18931/mondo.obo'],
                                 ['short', 'https://93.184.216.34/mondo.obo']]) {
    await page.setViewportSize({ width: 1850, height: 960 });
    await page.fill('#shep-ds-src-urls textarea', address);
    await quiet();
    await page.click('#shep-ds-src-save');
    await page.waitForFunction((long) => {
      const t = (document.querySelector('#shep-ds-src-save-note') || {}).textContent || '';
      return /Saved at/.test(t) && /Will not be fetched/.test(t) === long;
    }, kind === 'long', { polling: 'raf', timeout: 30000 });
    await quiet();
    const at = out[kind] = {};
    for (const [w, h] of [[1850, 960], [1280, 720]]) {
      await page.setViewportSize({ width: w, height: h });
      await quiet();
      await settled();
      at[`${w}x${h}`] = await page.evaluate(() => {
        const box = (s) => { const r = document.querySelector(s).getBoundingClientRect();
          return { left: r.left, top: r.top, right: r.right, bottom: r.bottom }; };
        const note = document.querySelector('#shep-ds-src-save-note');
        // The lines its words are drawn on, as the shell's layout pass counts them.
        const rects = [];
        const walk = document.createTreeWalker(note, NodeFilter.SHOW_TEXT);
        for (let t = walk.nextNode(); t; t = walk.nextNode()) {
          if (!t.data.trim()) { continue; }
          const range = document.createRange();
          range.selectNodeContents(t);
          for (const r of range.getClientRects()) { if (r.width > 0.5 && r.height > 0.5) { rects.push(r); } }
        }
        rects.sort((a, b) => a.top - b.top);
        let lines = 0, bottom = -Infinity;
        for (const q of rects) {
          if (q.top > bottom - q.height / 2) { lines += 1; bottom = q.bottom; } else { bottom = Math.max(bottom, q.bottom); }
        }
        const foot = note.parentElement.getBoundingClientRect();
        return { save: box('#shep-ds-src-save'), close: box('#shep-ds-src-close'),
                 note: box('#shep-ds-src-save-note'), foot: { left: foot.left, right: foot.right },
                 lines, words: note.textContent.replace(/\s+/g, ' ').trim(),
                 sideways: document.documentElement.scrollWidth - document.documentElement.clientWidth };
      });
    }
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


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
    # Ended today (UTC): a job of another day names its date ("… on 2026-11-29").
    today = datetime.now(timezone.utc)
    done = _job("completed", progress={"items": {"mondo": kept, "genes_to_phenotype": kept}},
                ended=today.strftime("%Y-%m-%dT07:44:00Z"))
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


# --------------------------------------------------------------------------- the fix stage (2026-11-29)
def test_retry_gets_again_exactly_what_the_service_retries(store, monkeypatch):
    """**Retry starts what it shows** (the fix stage's F4). A failed batch whose child ended
    before reaching every role (MONDO refused, the child gone while checking HPO: HPO and the
    two annotation files have no progress item). The service retries every item not kept
    (`source_acquisition.retry`), so Retry's label, its ticks and the job line name all four,
    and the press starts those four. At 2447217 the page counted only the items with a
    reason: "Retry MONDO", MONDO alone ticked and "1 of 4 files not kept", over a press that
    started all four."""
    from tests.fixtures.operator_access import operator_request

    roles = ("mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype")
    job = _job("failed", items=tuple((role, "configured") for role in roles),
               progress={"stage": "checking", "role": "hpo",
                         "items": {"mondo": {"level": "none", "reason": "Not received: 404."}}},
               ended="2026-11-29T07:50:00Z", error="Process exited with code 1")
    _no_job(monkeypatch, job)
    monkeypatch.setattr(training_manager, "job_status",
                        lambda job_id: dict(job) if job_id == JOB_ID else None)
    started = []
    monkeypatch.setattr(source_acquisition, "start", lambda items, **kwargs: started.append(
        [i.role for i in items]) or {"success": True, "job_id": OTHER_JOB, "status": "running",
                                     "error": None})
    data = sv.read_sources(operator=True)
    drawn = sv.plan(data, {}, {}, OPERATOR)
    shown = [role for role, on in drawn["ticks"].items() if on]
    assert (drawn["act"], drawn["label"]) == ("retry", "Retry 4 files"), drawn["label"]
    assert _text(sv.job_line_html(data["job"])) == "Download ended: 4 of 4 files not kept."
    spent, said = sv._on_get(drawn, data, operator_request(monkeypatch))   # the real retry
    assert started == [shown] == [list(roles)], (shown, started)
    # A batch that kept one file and failed one: the count is of the files not kept.
    one = _job("failed", progress={"items": {
        "mondo": {"level": "none", "reason": "x"},
        "genes_to_phenotype": {"level": "buildable", "reason": None}}}, ended="2026-11-29T07:50:00Z")
    _no_job(monkeypatch, one)
    assert _text(sv.job_line_html(sv.read_sources(operator=True)["job"])) == \
        "Download ended: 1 of 2 files not kept."


def test_the_ticks_sight_of_a_job_is_the_redraws_so_one_change_redraws_once(store, monkeypatch):
    """**The tick and the redraw see the job alike** (the fix stage's F6). After a download that
    failed with kg.acquire's own words ("Received 1.2 MB; this is an HTML page, …", the common
    sign-in page), while a build holds the data slot: the tick hands the change over once, and
    the redraw it runs leaves a sight the next ticks match, so nothing is redrawn again until
    something changes. At 2447217 the redraw kept the sight of the job's words made the page's
    ("; " a full stop, a path its folder's name), which the tick never matched: every 1.5 s
    the store, the source settings and four import-folder listings were read again in the
    selection group, for as long as the build ran."""
    reason = "Received 1.2 MB; this is an HTML page, not an ontology file."
    failed = _job("failed", items=(("mondo", "configured"),),
                  progress={"stage": "checking", "role": "mondo", "items": {"mondo": {
                      "level": "received", "size_bytes": 1_200_000, "reason": reason}}},
                  ended="2026-11-29T07:47:00Z")
    # The runner answers a copy of its job each time (`TrainingManager.last_job`), as here.
    monkeypatch.setattr(training_manager, "last_job",
                        lambda kind: copy.deepcopy(failed) if kind == "sources" else None)
    slot = _running_slot("build-20261129-075200-ab12cd", kind="build")
    monkeypatch.setattr(training_manager, "running_jobs", lambda: list(slot))
    monkeypatch.setattr(training_manager, "busy_reason", lambda resource="gpu": None)
    demo, _ctx, _fns = _page()
    redraw = _fn(demo, "_redraw", "shep-ds-src-table")
    poll = sv.data_job_poll({sv.VIEW: sv.JOB_KIND, "workspaces": "build"})
    first = poll(sv.PAGE, sv.VIEW, None, None)
    assert first[1] != gr.update(), "the first tick hands the job over"
    data, _role, seen, *_drawn = redraw.fn(sv.VIEW, None, {}, {}, OPERATOR, None, None, None)
    assert "Received 1.2 MB. This is an HTML page" in _text(sv.failure_html(data, "mondo"))
    for _tick in range(3):
        assert poll(sv.PAGE, sv.VIEW, seen, None) == [gr.update()] * 4, "nothing changed"
    # A real change (the build ends: the slot frees) is still handed over.
    slot.clear()
    assert poll(sv.PAGE, sv.VIEW, seen, None)[1] != gr.update()


def test_get_spends_from_the_selection_only_what_it_submitted():
    """`_spend`, the step after Get's (the fix stage's F3): each submitted role's tick and its
    choice go where they are still what was submitted; a role's choice or untick made after
    Get was pressed stays (here a file sent for MONDO, in the batch by its configured source,
    while the job was started, and HPO unticked meanwhile); a file Get gave its job leaves its
    control, never removed; nothing started, nothing changes."""
    sent = {"method": "upload", "upload_id": "up-" + "b" * 32, "name": "new.obo", "size_bytes": 3}
    given = {"method": "upload", "upload_id": "up-" + "c" * 32, "name": "old.obo", "size_bytes": 2}
    spent = [{"role": "mondo", "method": "configured"}, {"role": "hpo", "method": "configured"},
             {"role": "phenotype_hpoa", **given}]
    override = {"mondo": True, "hpo": False, "phenotype_hpoa": True, "genes_to_phenotype": True}
    choices = {"mondo": sent, "phenotype_hpoa": given}
    left_override, left_choices, *views, cleared = sv._spend(spent, override, choices)
    assert left_choices == {"mondo": sent}, "a choice made after Get is the reader's"
    assert left_override == {"hpo": False, "genes_to_phenotype": True}
    assert cleared is None and len(views) == len(sv.SOURCE_ROLES)
    hpoa = views[sv.SOURCE_ROLES.index("phenotype_hpoa")]["value"]
    assert hpoa == sv.send_view("phenotype_hpoa"), "the file given to the job leaves its control"
    assert views[sv.SOURCE_ROLES.index("mondo")] == gr.update()
    assert sv._spend(None, override, choices)[:2] == [gr.update(), gr.update()]


@pytest.mark.parametrize("arrives", ["sent", "tick"])
def test_a_choice_drawn_while_get_starts_its_job_is_kept(store, monkeypatch, arrives):
    """**Get spends only what it started** (the fix stage's F3; controlled order through
    Gradio's own queue, no sleep). Get is pressed for the gene file; while the service starts
    the job (held), MONDO's control hands its answer over (a file the real receiver staged),
    or the reader ticks HPO, each drawn at once in the selection group. Once Get answers,
    the gene file's tick is spent and MONDO keeps its sent file (its file is not removed),
    or HPO stays ticked. At 2447217 Get's own step, outside the selection group, wrote back
    the choices it had read as it started: MONDO silently lost its file (left to the 24 h
    sweep while its control still said it was sent), or the tick was undone."""
    import threading

    from tests.fixtures.datasets_states import clicked
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import ServedSession, served

    operator_mode(monkeypatch)
    entered, release, started = threading.Event(), threading.Event(), []

    def start(items, **kwargs):
        started.append([(i.role, i.method, i.upload_id) for i in items])
        entered.set()
        assert release.wait(30), "never released"
        return {"success": True, "job_id": JOB_ID}

    monkeypatch.setattr(source_acquisition, "start", start)
    staged = _sent("mondo", "mondo-2026-11-03.obo")
    demo, _ctx, _fns = _page()
    choices_state, override_state = _fn(demo, "_on_add").outputs[:2]
    with served(demo) as base:
        browser = ServedSession(base, demo)
        _opened(browser, demo)
        row = _fn(demo, "_on_row")
        assert browser.wait(browser.join(row, _data(row), {"key": "mondo"}))
        steps = clicked(demo, sv.GET_ID)
        names = [fn.name for fn in steps]
        assert names[:2] == ["_after_the_choices", "_on_get"], names
        assert browser.wait(browser.join(steps[0], _data(steps[0])))
        getting = browser.join(steps[1], _data(steps[1]))
        assert entered.wait(30), "Get did not start its job"
        if arrives == "sent":
            fn = _fn(demo, "_on_sent", sv.send_id("mondo"))
            asked = browser.join(fn, _data(fn), {"sent": {"upload_id": staged.upload_id}})
        else:
            fn = _fn(demo, "_on_tick")
            asked = browser.join(fn, _data(fn), {"tick": "hpo", "on": True})
        assert browser.wait(asked, timeout=10), "the choice waited for Get"
        release.set()
        assert browser.wait(getting)
        # The browser asks each step after Get's once the one before it answered, up to the
        # view's read.
        for fn in steps[2:names.index("_redraw")]:
            assert browser.wait(browser.join(fn, _data(fn))), fn.name
        choices, override = browser.state(choices_state), browser.state(override_state)
    assert started == [[("genes_to_phenotype", "configured", None)]], started
    assert "genes_to_phenotype" not in override, "the batch Get started is spent"
    if arrives == "sent":
        assert (choices.get("mondo") or {}).get("upload_id") == staged.upload_id, choices
        assert override.get("mondo") is True and staged.path.exists()
    else:
        assert override.get("hpo") is True, override


# --------------------------------------------------------------------------- This computer (G4)
def _sent(role: str, name: str, data: bytes = b"format-version: 1.2\n"):
    """`data` sent as `role`'s file through the real receiver (`tests.fixtures.uploads`)."""
    from tests.fixtures.uploads import send

    return send(role, name, data)


def _answer(upload_id: str, **forged):
    """The control's click carrying the receiver's answer (what its script hands over)."""
    return _Event({"sent": {"upload_id": upload_id, **forged}})


def _incoming(root: Path) -> list:
    """The receiver's own entries in the source files folder (`.incoming/up-*`)."""
    folder = root / ".incoming"
    return sorted(p.name for p in folder.iterdir() if p.name.startswith("up-")) if folder.exists() else []


def test_this_computer_is_one_control_a_role_of_its_kind_with_its_limit_beside_it(store):
    """T02.3 and the seam (`_add_group`): Add a file's From offers the import folder, then this
    computer; each role has the one "This computer" control (`file_intake`), of its own kind,
    posting to the receiver's route for that kind, its limit said under Choose a file…
    ("Up to 1 GB. Checked as MONDO before it is kept."; 250 MB for the others). The page
    shows the selected role's alone and one way at a time, by class (`add_classes`), never
    `visible`: a hidden control keeps its send."""
    from src.api.services.uploads import UPLOAD_LIMITS

    demo, _ctx, _fns = _page()
    blocks = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    origin = blocks[sv.FROM_ID]
    assert [c for c in origin.choices] == [("Import folder", sv.FROM_INTAKE),
                                          ("This computer", sv.FROM_UPLOAD)]
    for role in sv.SOURCE_ROLES:
        view = blocks[sv.send_id(role)].value
        assert f'data-kind="{role}"' in view and f'data-url="../api/v1/uploads/{role}"' in view
        limit = "1 GB" if role == "mondo" else "250 MB"
        assert UPLOAD_LIMITS[role] == (10 ** 9 if role == "mondo" else 250 * 10 ** 6)
        assert f"Up to {limit}. Checked as {sv.ROLE_NAMES[role]} before it is kept." in view
        assert blocks[sv.choose_id(role)].value == "Choose a file…"
    kinds = [type(b).__name__ for b in demo.blocks.values()]
    assert "File" not in kinds and "UploadButton" not in kinds, "no second upload control"
    # Drawn for MONDO from this computer: the box's classes name both; the page's style shows
    # MONDO's control alone, and the import folder's bar only for the import folder.
    data = sv.read_sources(operator=True)
    box = _named(sv.draw(data, "mondo", {}, {}, OPERATOR, None, None, sv.FROM_UPLOAD))
    assert box["add_box"]["elem_classes"] == sv.add_classes("mondo", sv.FROM_UPLOAD)
    assert {"shep-ds-from-upload", "shep-ds-for-mondo"} <= set(box["add_box"]["elem_classes"])
    assert box["origin"]["value"] == sv.FROM_UPLOAD
    assert all(box[f"why_{role}"] == "" for role in sv.SOURCE_ROLES)
    assert all(box[f"choose_{role}"]["interactive"] for role in sv.SOURCE_ROLES)
    for role in sv.SOURCE_ROLES:
        assert f":not(.shep-ds-for-{role}) .shep-ds-send-{role}" in sv.PAGE_CSS, role
    assert ".shep-ds-from-intake .shep-ds-src-send" in sv.PAGE_CSS
    assert ".shep-ds-from-upload :is(.shep-ds-addbar" in sv.PAGE_CSS
    # Where Add a file opens for a role: where its choice was made, else where it was left.
    upload = {"mondo": {"method": "upload", "upload_id": "up-" + "a" * 32}}
    assert sv.origin_for(upload, "mondo", sv.FROM_INTAKE) == sv.FROM_UPLOAD
    assert sv.origin_for({"hpo": {"method": "server_file"}}, "hpo", sv.FROM_UPLOAD) == sv.FROM_INTAKE
    assert sv.origin_for(upload, "hpo", sv.FROM_UPLOAD) == sv.FROM_UPLOAD


def test_a_read_only_viewer_sees_choose_a_file_locked_with_d8s_phrase(store):
    data = sv.read_sources(operator=False)
    drawn = _named(sv.draw(data, "hpo", {}, {}, READ_ONLY, None, None, sv.FROM_UPLOAD))
    for role in sv.SOURCE_ROLES:
        assert drawn[f"choose_{role}"]["value"] == "🔒 Choose a file…", role
        assert drawn[f"choose_{role}"]["interactive"] is False, role
    for role in sv.SOURCE_ROLES:     # each beside its own Choose a file… (the control's `why`)
        why = drawn[f"why_{role}"]
        assert "Operator controls only" in why and 'data-why="d8"' in why, role
        assert f'data-for="{sv.choose_id(role)}"' in why, role


def test_a_sent_file_is_the_servers_and_becomes_the_roles_choice(store, monkeypatch):
    """**A sent id resolved by the server** (`_on_sent` through `file_intake.take_sent`): D8
    asked on this request first (a read-only request takes nothing and removes nothing, and the
    file the role holds stays said above D8's refusal); the name and size drawn are the
    receiver's for that id, never what the click claims; the file becomes MONDO's part of the
    next Get, ticked (§5.6.1 item 2), its row saying "Sent, not checked yet". A forged id, one
    the receiver gave for another role and one of a case file are each refused in the
    receiver's words, under the control, and the role then holds no sent file."""
    from tests.fixtures.operator_access import gradio_request, operator_request

    data = sv.read_sources(operator=True)
    mine = _sent("mondo", "mondo-2026-11-03.obo", b"format-version: 1.2\nmine\n")
    refused = gradio_request(headers=[("X-Forwarded-For", "203.0.113.9")])
    answer = sv._on_sent("mondo", data, "mondo", {}, {}, OPERATOR, None, sv.FROM_UPLOAD,
                         _answer(mine.upload_id), refused)
    assert answer[:2] == [gr.update(), gr.update()] and mine.path.exists()
    assert "Refused" in answer[-1]["value"]
    request = operator_request(monkeypatch)
    choices, override, *drawn, view = sv._on_sent(
        "mondo", data, "mondo", {}, {}, OPERATOR, None, sv.FROM_UPLOAD,
        _answer(mine.upload_id, name="forged.obo", size_bytes=1), request)
    assert choices == {"mondo": {"method": "upload", "upload_id": mine.upload_id,
                                 "name": "mondo-2026-11-03.obo", "size_bytes": mine.size_bytes}}
    assert override == {"mondo": True}
    words = _text(view["value"])
    assert f"mondo-2026-11-03.obo sent, {mine.size_bytes} bytes." in words and "forged" not in words
    drawn = _named(drawn)
    assert sv.SENT_NOT_CHECKED in _row(drawn["table"], "mondo")
    assert sv.CHOSEN_SENT in _text(drawn["details"])
    assert drawn["drawn"]["items"][0] == {"role": "mondo", **choices["mondo"]}
    assert "1 sent from this computer" in drawn["note"]
    # D8 refuses a later answer: the file the role holds stays said, above the refusal.
    kept = sv._on_sent("mondo", data, "mondo", override, choices, OPERATOR, None, sv.FROM_UPLOAD,
                       _answer(mine.upload_id), refused)[-1]["value"]
    assert kept.index("mondo-2026-11-03.obo sent") < kept.index("Refused")
    # Refused by the receiver: a forged id, another role's, a case file's; each in its words.
    hpo = _sent("hpo", "hp.obo")
    for bad in ("up-" + "0" * 32, hpo.upload_id):
        held = dict(choices)
        left, _o, *_d, view = sv._on_sent("mondo", data, "mondo", override, held, OPERATOR, None,
                                          sv.FROM_UPLOAD, _answer(bad), request)
        assert "mondo" not in left, bad
        assert "No sent file waits under that id" in _text(view["value"]), bad
        choices = {"mondo": dict(choices["mondo"])}
    assert hpo.path.exists(), "a refused answer never removes another role's file"
    assert not mine.path.exists(), "the file MONDO held is removed with the refused answer"
    # An answer that carries no id of the receiver's shape changes nothing.
    nothing = sv._on_sent("mondo", data, "mondo", {}, {}, OPERATOR, None, sv.FROM_UPLOAD,
                          _Event({"sent": {"upload_id": "../etc/passwd"}}), request)
    assert all(update == gr.update() for update in nothing)


def test_get_submits_exactly_the_upload_id_the_screen_drew(store, monkeypatch):
    """A18's Get for a sent file: the batch drawn after the answer holds MONDO's file by the
    receiver's upload id, and Get hands `source_acquisition.start` exactly that id
    (`RequestItem(role, "upload", upload_id=…)`, nothing else of it); started, the choice is
    spent and the control no longer says it holds the file, which its job owns now (not
    removed by the page); refused, it stays."""
    from tests.fixtures.operator_access import operator_request

    started = []
    monkeypatch.setattr(source_acquisition, "start", lambda items: started.append(items) or {
        "success": True, "job_id": JOB_ID, "status": "running", "error": None})
    data = sv.read_sources(operator=True)
    request = operator_request(monkeypatch)
    mine = _sent("mondo", "mondo-2026-11-03.obo")
    choices, override, *drawn, _view = sv._on_sent(
        "mondo", data, "mondo", {}, {}, OPERATOR, None, sv.FROM_UPLOAD, _answer(mine.upload_id),
        request)
    drawn = _named(drawn)["drawn"]
    assert drawn["label"] == "Get 2 files"
    spent, said = sv._on_get(drawn, data, request)
    left_override, left_choices, *views, _cleared = sv._spend(spent, override, choices)
    assert started == [[source_acquisition.RequestItem("mondo", "upload", upload_id=mine.upload_id),
                        source_acquisition.RequestItem("genes_to_phenotype", "configured")]]
    assert said is None and left_choices == {} and left_override == {}
    assert len(views) == len(sv.SOURCE_ROLES)
    mondo = views[sv.SOURCE_ROLES.index("mondo")]["value"]
    assert "sent," not in _text(mondo) and "Up to 1 GB." in mondo
    assert all(v == gr.update() for r_, v in zip(sv.SOURCE_ROLES, views) if r_ != "mondo")
    assert mine.path.exists(), "Get gives the file to its job: the page removes nothing"
    # Refused, every choice stays and no control changes.
    monkeypatch.setattr(source_acquisition, "start", lambda items: {
        "success": False, "job_id": None, "status": "idle", "error": "Nothing was started."})
    spent, said = sv._on_get(drawn, data, request)
    kept_override, kept_choices, *views, _cleared = sv._spend(spent, override, choices)
    assert kept_choices == gr.update() and said["words"] == "Nothing was started."
    assert all(v == gr.update() for v in views)


def test_a_held_file_stays_the_roles_until_another_choice_takes_its_place(store, monkeypatch):
    """**B-R2 in Sources** (said in the page by `CHOSEN_SENT`): the file a role holds stays its
    choice while another role is chosen (each role holds its own); a later file the receiver
    takes replaces it, and the one replaced is removed; Use the configured source, an
    import-folder pick (Add) or Check takes its place too and removes it, its control then
    holding none. Each act an operator's (D8 asked by its handler)."""
    from tests.fixtures.operator_access import operator_request

    data = sv.read_sources(operator=True)
    request = operator_request(monkeypatch)
    first = _sent("mondo", "first.obo")
    choices, override, *_d, _v = sv._on_sent("mondo", data, "mondo", {}, {}, OPERATOR, None,
                                             sv.FROM_UPLOAD, _answer(first.upload_id), request)
    # Another role chosen: MONDO keeps its file, said in its row; HPO's details say none.
    _demo, _ctx, fns = _page()
    answer = fns["_on_row"].fn(data, "mondo", override, choices, OPERATOR, None, False, "", {},
                               sv.FROM_UPLOAD, _Event({"key": "hpo"}))
    drawn = _named(answer[1:1 + sv.DRAWN])
    assert sv.SENT_NOT_CHECKED in _row(drawn["table"], "mondo")
    assert sv.CHOSEN_SENT not in _text(drawn["details"])
    assert drawn["origin"]["value"] == sv.FROM_UPLOAD, "From stays where the reader left it"
    back = _named(fns["_on_row"].fn(data, "hpo", override, choices, OPERATOR, None, False, "", {},
                                    sv.FROM_INTAKE, _Event({"key": "mondo"}))[1:1 + sv.DRAWN])
    assert back["origin"]["value"] == sv.FROM_UPLOAD and sv.CHOSEN_SENT in _text(back["details"])
    # A second file replaces the first, which is removed.
    second = _sent("mondo", "second.obo")
    choices, override, *_d, view = sv._on_sent("mondo", data, "mondo", override, choices, OPERATOR,
                                               None, sv.FROM_UPLOAD, _answer(second.upload_id),
                                               request)
    assert choices["mondo"]["upload_id"] == second.upload_id and not first.path.exists()
    assert "second.obo sent" in _text(view["value"])
    # Use the configured source: the file is removed and its control says it holds none.
    answer = sv._on_details_act(sv.VIEW, data, "mondo", override, choices, OPERATOR, {}, sv.FROM_UPLOAD,
                                _Event({"act": "configured"}), request)
    left, views = answer[0], answer[-len(sv.SOURCE_ROLES):]
    assert "mondo" not in left and not second.path.exists()
    assert "sent," not in _text(views[0]["value"]) and views[0]["value"] == sv.send_view("mondo")
    # An import-folder pick and a Check each take a sent file's place, and remove it.
    third = _sent("mondo", "third.obo")
    held, override, *_d, _v = sv._on_sent("mondo", data, "mondo", {}, {}, OPERATOR, None,
                                          sv.FROM_UPLOAD, _answer(third.upload_id), request)
    picked, _o, *rest = sv._on_add(data, "mondo", "mondo-2026-11-03.obo", override, held,
                                   OPERATOR, request)
    assert picked["mondo"]["method"] == "server_file" and not third.path.exists()
    assert rest[sv.DRAWN]["value"] == sv.send_view("mondo")
    fourth = _sent("mondo", "fourth.obo")
    held, override, *_d, _v = sv._on_sent("mondo", data, "mondo", {}, {}, OPERATOR, None,
                                          sv.FROM_UPLOAD, _answer(fourth.upload_id), request)
    checked = sv._on_details_act(sv.VIEW, data, "mondo", override, held, OPERATOR, {}, sv.FROM_UPLOAD,
                                 _Event({"act": "check", "sha": store["shas"]["mondo-x"]}), request)
    assert checked[0]["mondo"]["method"] == "adopted" and not fourth.path.exists()
    assert _incoming(store["root"]) == [], "every replaced file was removed"


def test_a_sent_files_name_is_drawn_as_text(store, monkeypatch):
    """A name the receiver takes (a plain name: one component, no slash) may still hold markup;
    the control draws it escaped, and no other place draws it."""
    from tests.fixtures.operator_access import operator_request

    data = sv.read_sources(operator=True)
    name = '<img src=x onerror=alert(1)>.obo'
    staged = _sent("mondo", name)
    choices, override, *drawn, view = sv._on_sent(
        "mondo", data, "mondo", {}, {}, OPERATOR, None, sv.FROM_UPLOAD, _answer(staged.upload_id),
        operator_request(monkeypatch))
    assert "<img" not in view["value"] and "&lt;img src=x onerror=alert(1)&gt;.obo sent" in view["value"]
    page = "".join(str(x) for x in drawn if isinstance(x, str))
    assert "<img" not in page and "onerror" not in page


def test_the_sent_answer_runs_in_the_selection_group_one_listener_a_role():
    """Each role's control's answer is its own listener (`_on_sent` with that role), in the
    Datasets selection group, so a Get pressed after it starts the batch it made (A18), and
    so is From's choice."""
    demo, _ctx, _fns = _page()
    sent = [fn for fn in demo.fns.values()
            if fn.name == "_on_sent" and fn.fn.__module__ == sv.__name__]
    assert len(sent) == len(sv.SOURCE_ROLES)
    kinds = []
    for fn in sent:
        assert (fn.concurrency_id, fn.concurrency_limit) == (dsp.DATASETS_SELECTION, 1)
        assert fn.trigger_mode == "multiple" and fn.queue is not False
        view = fn.outputs[-1]
        kinds.append(view.elem_id.removeprefix(sv.SEND_ID + "-"))
        assert fn.inputs[0].value == kinds[-1], "the answer is its own role's"
    assert kinds == list(sv.SOURCE_ROLES)
    origin = next(fn for fn in demo.fns.values() if fn.name == "_on_from")
    assert (origin.concurrency_id, origin.concurrency_limit) == (dsp.DATASETS_SELECTION, 1)
    # A refusal answers every output its event writes (a short answer is Gradio's error).
    from tests.fixtures.operator_access import gradio_request

    refused = gradio_request(headers=[("X-Forwarded-For", "203.0.113.9")])
    answer = sv._on_sent("mondo", {}, "mondo", {}, {}, READ_ONLY, None, sv.FROM_UPLOAD,
                         _answer("up-" + "a" * 32), refused)
    assert len(answer) == len(sent[0].outputs)


# --------------------------------------------------------------------------- This computer (G4)
def _held(monkeypatch, name: str):
    """`sources_view.<name>` held inside its work once `hold` is set, until `release` is set
    (A18: the event order controlled, never a sleep): (hold, entered, release)."""
    import threading

    hold, entered, release = threading.Event(), threading.Event(), threading.Event()
    real = getattr(sv, name)

    @functools.wraps(real)     # Gradio hands the event and the request by the real signature
    def held(*args, **kwargs):
        if hold.is_set():
            hold.clear()
            entered.set()
            assert release.wait(30), "never released"
        return real(*args, **kwargs)

    monkeypatch.setattr(sv, name, held)
    return hold, entered, release


def test_get_right_after_a_send_starts_the_batch_with_the_sent_file(store, monkeypatch):
    """**A18: Get right after a send** (controlled order, no sleep). MONDO's control hands the
    receiver's answer to the page (its click) and the reader presses Get while that answer is
    still being taken: Get starts only once it is drawn, with MONDO's file by its upload id,
    never the batch drawn before it (MONDO not in it). The answer runs in the Datasets
    selection group, where Get first waits (`_after_the_choices`); outside it, Get started
    the old batch (the mutations record)."""
    import threading

    from tests.fixtures.datasets_states import clicked
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import ServedSession, served

    operator_mode(monkeypatch)
    started, called = [], threading.Event()

    def start(items, **kwargs):
        started.append([(i.role, i.method, i.upload_id) for i in items])
        called.set()
        return {"success": True, "job_id": JOB_ID}

    monkeypatch.setattr(source_acquisition, "start", start)
    hold, entered, release = _held(monkeypatch, "_on_sent")
    staged = _sent("mondo", "mondo-2026-11-03.obo")
    demo, _ctx, _fns = _page()
    with served(demo) as base:
        browser = ServedSession(base, demo)
        _opened(browser, demo)
        row = _fn(demo, "_on_row")
        assert browser.wait(browser.join(row, _data(row), {"key": "mondo"}))
        sent = _fn(demo, "_on_sent", sv.send_id("mondo"))
        hold.set()
        answered = browser.join(sent, _data(sent), {"sent": {"upload_id": staged.upload_id}})
        assert entered.wait(30), "the answer was not taken"
        steps = clicked(demo, sv.GET_ID)
        names = [fn.name for fn in steps]

        def press():
            for fn in steps[:names.index("_on_get") + 1]:
                assert browser.wait(browser.join(fn, _data(fn)), timeout=60), fn.name

        presser = threading.Thread(target=press, daemon=True)
        presser.start()
        early = called.wait(3)
        release.set()
        assert browser.wait(answered)
        presser.join(60)
        assert not presser.is_alive()
    assert not early, f"Get started while the sent file was still being taken: {started}"
    assert started == [[("mondo", "upload", staged.upload_id),
                        ("genes_to_phenotype", "configured", None)]], started


def test_a_role_chosen_while_a_send_is_taken_keeps_both(store, monkeypatch):
    """**A18: a role change while a file is held** (controlled order, no sleep). MONDO's answer
    is being taken when the reader chooses HPO: the choice waits, then HPO is the role shown
    and MONDO holds its file, said in MONDO's row; neither undoes the other. A later answer of
    MONDO's control that lands while HPO is shown is MONDO's file too (its own listener, never
    the role shown), replacing the one MONDO held."""
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import ServedSession, served

    from tests.fixtures.datasets_states import drawn

    operator_mode(monkeypatch)
    hold, entered, release = _held(monkeypatch, "_on_sent")
    staged = _sent("mondo", "mondo-2026-11-03.obo")
    demo, _ctx, _fns = _page()
    role_state = _fn(demo, "_on_row").outputs[0]
    choices_state = _fn(demo, "_on_add").outputs[0]
    with served(demo) as base:
        browser = ServedSession(base, demo)
        _opened(browser, demo)
        row = _fn(demo, "_on_row")
        assert browser.wait(browser.join(row, _data(row), {"key": "mondo"}))
        sent = _fn(demo, "_on_sent", sv.send_id("mondo"))
        hold.set()
        answered = browser.join(sent, _data(sent), {"sent": {"upload_id": staged.upload_id}})
        assert entered.wait(30), "the answer was not taken"
        chosen = browser.join(row, _data(row), {"key": "hpo"})
        assert not browser.wait(chosen, timeout=1.5), "the choice ran beside the held answer"
        release.set()
        assert browser.wait(answered, chosen)
        assert browser.order.index(answered) < browser.order.index(chosen)
        assert browser.state(role_state) == "hpo"
        assert browser.state(choices_state)["mondo"]["upload_id"] == staged.upload_id
        table = drawn(browser, chosen, row, "shep-ds-src-table")
        assert sv.SENT_NOT_CHECKED in _row(table, "mondo")
        assert 'data-key="hpo" tabindex="0" aria-current="true"' in table
        # MONDO's next answer arrives while HPO is shown: it is MONDO's file still, HPO stays
        # the role shown and holds none.
        later = _sent("mondo", "mondo-later.obo")
        landed = browser.join(sent, _data(sent), {"sent": {"upload_id": later.upload_id}})
        assert browser.wait(landed)
        choices = browser.state(choices_state)
        assert choices["mondo"]["upload_id"] == later.upload_id and "hpo" not in choices, choices
        assert browser.state(role_state) == "hpo" and not staged.path.exists()


#: **A18 in a real browser: a send goes on while another role is shown, and Cancel sending
#: keeps the file the role holds.** The page's requests to the receiver are answered or held in
#: the browser (the dashboard served in this process, `served_page.served`, has no receiver: the
#: one the test's file went through is the real one, `tests.fixtures.uploads`); the order is the
#: page's own, each step waiting for what the one before drew.
_CANCEL_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const [base, uploadId] = [process.argv[2], process.argv[3]];
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 } });
  await page.addInitScript(QUEUE_JS);
  const quiet = async () => {
    await page.evaluate(() => window.__shepQueue.hold());
    await page.waitForFunction(() => window.__shepQueue && window.__shepQueue.held(), null,
                               { polling: 'raf', timeout: 60000 });
  };
  const SEND = '#shep-ds-src-send-mondo';
  const text = (s) => page.evaluate((s) => ((document.querySelector(s) || {}).innerText || '')
    .replace(/\s+/g, ' ').trim(), s);
  const shown = (s) => page.evaluate((s) => { const e = document.querySelector(s);
    return !!e && e.getClientRects().length > 0; }, s);
  const file = (name) => ({ name, mimeType: 'application/octet-stream', buffer: Buffer.alloc(4000, 0x61) });
  const role = async (key) => {
    await page.click(`#shep-ds-src-table tr[data-key="${key}"] td:nth-child(2)`);
    await page.waitForSelector(`#shep-ds-src-table tr[data-key="${key}"][aria-current]`);
    await quiet();
  };
  await page.goto(base);
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await page.click('#shep-tab-research-button', { force: true });
  await page.click('#shep-page-datasets-button', { force: true });
  await page.waitForSelector('#shep-ds-view', { state: 'visible' });
  await quiet();
  await page.click("#shep-ds-view label:has(input[value='sources'])");
  await page.waitForSelector('#shep-ds-src-main', { state: 'visible' });
  await quiet();
  await role('mondo');
  await page.click("#shep-ds-src-from label:has(input[value='upload'])");
  await page.waitForSelector(`${SEND}-choose`, { state: 'visible' });
  await quiet();
  // A first file, answered with the id the real receiver gave the test's file.
  await page.route('**/api/v1/uploads/**', (route) => route.fulfill({ status: 201,
    contentType: 'application/json', body: JSON.stringify({ upload_id: uploadId }) }));
  await page.setInputFiles(`${SEND} .shep-intake-input`, file('first-try.obo'));
  await page.waitForSelector(`${SEND} .shep-intake-held`);
  await quiet();
  const out = { held: await text(`${SEND} .shep-intake-state`) };
  // A second file, its request held: being sent.
  await page.unroute('**/api/v1/uploads/**');
  await page.route('**/api/v1/uploads/**', () => {});
  await page.setInputFiles(`${SEND} .shep-intake-input`, file('second.obo'));
  await page.waitForSelector(`${SEND} [data-act="cancel"]`);
  await page.evaluate((s) => { window.cancelNode = document.querySelector(s + ' [data-act="cancel"]'); }, SEND);
  out.sending = await text(SEND);
  // HPO chosen while MONDO's file is being sent: HPO's control, idle; MONDO's hidden, not gone.
  await role('hpo');
  out.away = { mondo: await shown(SEND), hpo: await shown('#shep-ds-src-send-hpo'),
               hpoSaid: await text('#shep-ds-src-send-hpo'),
               kept: await page.evaluate((s) => window.cancelNode === document.querySelector(s + ' [data-act="cancel"]')
                 && document.contains(window.cancelNode), SEND) };
  // Back on MONDO: the same send, then Cancel sending.
  await role('mondo');
  out.back = { said: await text(SEND), same: await page.evaluate((s) =>
    window.cancelNode === document.querySelector(s + ' [data-act="cancel"]'), SEND) };
  await page.click(`${SEND} [data-act="cancel"]`);
  await page.waitForFunction((s) => /cancelled/.test(document.querySelector(s).innerText), SEND);
  await quiet();
  out.cancelled = await text(`${SEND} .shep-intake-state`);
  out.row = await text('#shep-ds-src-table tr[data-key="mondo"]');
  out.line = await text('#shep-ds-src-note');
  out.choose = await page.evaluate((s) => !document.querySelector(s + '-choose').disabled, SEND);
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_in_a_browser_a_send_goes_on_while_another_role_is_shown_and_cancel_keeps_the_held_file(
        store, tmp_path, monkeypatch):
    """**A18: Cancel sending** and a role change during a send, in a real browser. MONDO holds
    a file (the receiver's answer taken by the page: the server's name); a second file is being
    sent when the reader chooses HPO: HPO shows its own control, idle, and MONDO's is hidden,
    not unmounted (its Cancel sending the same node); back on MONDO the same send is drawn,
    and Cancel sending ends it: "Sending second.obo was cancelled. Nothing was kept.", with
    the file MONDO holds still said above it, still its row's and Get's, and no answer
    reaching the page (the page's handler ran once, for the first file)."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    taken = []
    real = sv._on_sent

    @functools.wraps(real)
    def counted(*args, **kwargs):
        taken.append(args[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(sv, "_on_sent", counted)
    staged = _sent("mondo", "mondo-2026-11-03.obo")
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_CANCEL_JS.replace("__QUEUE_JS__", __import__("json").dumps(QUEUE_JS)),
                        tmp_path, base[:-len("gradio_api")], staged.upload_id, timeout=300)
    held = f"mondo-2026-11-03.obo sent, {r.size_words(staged.size_bytes)}."
    assert held in seen["held"] and "first-try" not in seen["held"], seen
    assert "Sending second.obo" in seen["sending"] and "Cancel sending" in seen["sending"], seen
    assert seen["away"]["mondo"] is False and seen["away"]["hpo"] is True, seen
    assert seen["away"]["kept"] is True, "MONDO's control was unmounted while HPO was shown"
    assert "Sending" not in seen["away"]["hpoSaid"] and "Up to 250 MB." in seen["away"]["hpoSaid"]
    assert seen["back"]["same"] and "Sending second.obo" in seen["back"]["said"], seen
    cancelled = seen["cancelled"]
    assert 0 <= cancelled.find(held) < cancelled.find("Sending second.obo was cancelled."), seen
    assert cancelled.endswith("Sending second.obo was cancelled. Nothing was kept."), seen
    assert sv.SENT_NOT_CHECKED in seen["row"] and "1 sent from this computer" in seen["line"], seen
    assert seen["choose"], "Choose a file… is usable again once the send ended"
    assert taken == ["mondo"], taken


#: **A send's figures against a transfer the test holds** (the Codex review of 88bbccd, DS-T2).
#: The page's ``XMLHttpRequest`` is a stand-in that records each send and is given its upload
#: progress, its answer or its abort by the test, so each figure is checked against bytes known
#: here: none of the receiver's timing decides what is read. Gradio's own requests are ``fetch``
#: (`browser.QUEUE_JS`), so only the control's sends go through it.
_XHR_HELD_JS = r"""
(() => {
  const sends = window.__shepSends = [];
  window.XMLHttpRequest = class {
    constructor() { this.upload = {}; this.status = 0; this.responseText = ''; this.headers = {}; sends.push(this); }
    open(method, url) { this.method = method; this.url = url; }
    setRequestHeader(name, value) { this.headers[name] = value; }
    send(body) { this.body = body; }
    abort() { this.aborted = true; if (this.onabort) { this.onabort(); } }
  };
  const last = () => sends[sends.length - 1];
  window.__shepSendProgress = (loaded) => last().upload.onprogress({ loaded, total: last().body.size, lengthComputable: true });
  window.__shepSendAnswer = (status, body) => { const x = last(); x.status = status;
    x.responseText = JSON.stringify(body); x.onload.call(x); };
})();
"""
_PROGRESS_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__, XHR_HELD_JS = __XHR_HELD_JS__;
(async () => {
  const [base, uploadId] = [process.argv[2], process.argv[3]];
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 } });
  await page.addInitScript(QUEUE_JS);
  await page.addInitScript(XHR_HELD_JS);
  const quiet = async () => {
    await page.evaluate(() => window.__shepQueue.hold());
    await page.waitForFunction(() => window.__shepQueue && window.__shepQueue.held(), null,
                               { polling: 'raf', timeout: 60000 });
  };
  const SEND = '#shep-ds-src-send-mondo';
  // What the control says and draws at one moment: its words, the bar's value, its words for a
  // screen reader and its fill, the figures beside it, Choose a file… and Cancel sending.
  const look = () => page.evaluate((s) => {
    const box = document.querySelector(s), bar = box.querySelector('[role="progressbar"]');
    const choose = document.querySelector(s + '-choose');
    return { said: box.innerText.replace(/\s+/g, ' ').trim(),
             bar: bar && bar.isConnected ? { now: bar.getAttribute('aria-valuenow'), text: bar.getAttribute('aria-valuetext'),
                                             fill: bar.querySelector('i').style.width,
                                             figures: box.querySelector('.shep-intake-figures').textContent } : null,
             cancel: !!box.querySelector('[data-act="cancel"]'), chooseOn: !!choose && !choose.disabled,
             sends: window.__shepSends.length };
  }, SEND);
  const file = (name, size) => ({ name, mimeType: 'application/octet-stream', buffer: Buffer.alloc(size, 0x61) });
  await page.goto(base);
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await page.click('#shep-tab-research-button', { force: true });
  await page.click('#shep-page-datasets-button', { force: true });
  await page.waitForSelector('#shep-ds-view', { state: 'visible' });
  await quiet();
  await page.click("#shep-ds-view label:has(input[value='sources'])");
  await page.waitForSelector('#shep-ds-src-main', { state: 'visible' });
  await quiet();
  await page.click('#shep-ds-src-table tr[data-key="mondo"] td:nth-child(2)');
  await page.waitForSelector('#shep-ds-src-table tr[data-key="mondo"][aria-current]');
  await quiet();
  await page.click("#shep-ds-src-from label:has(input[value='upload'])");
  await page.waitForSelector(`${SEND}-choose`, { state: 'visible' });
  await quiet();
  const out = { steps: [] };
  // A 30 MB file sent, its progress given byte counts known here: none yet; 115 kB (0.38 %,
  // the reviewer's look: rounded to 0); 150 kB (0.5 %, the first 1); 9 MB; the whole file.
  await page.setInputFiles(`${SEND} .shep-intake-input`, file('mondo-2026-11-03.obo', 30000000));
  await page.waitForSelector(`${SEND} [role="progressbar"]`);
  out.steps.push({ loaded: 0, ...(await look()) });
  for (const loaded of [115000, 150000, 9000000, 30000000]) {
    await page.evaluate((n) => window.__shepSendProgress(n), loaded);
    out.steps.push({ loaded, ...(await look()) });
  }
  // The receiver's answer: the server's name and size for the file the role now holds.
  await page.evaluate((id) => window.__shepSendAnswer(201, { upload_id: id }), uploadId);
  await page.waitForSelector(`${SEND} .shep-intake-held`);
  await quiet();
  out.done = await look();
  out.request = await page.evaluate(() => { const x = window.__shepSends[0];
    return { method: x.method, url: x.url, type: x.headers['Content-Type'], size: x.body.size }; });
  // A second file, part sent, then Cancel sending.
  await page.setInputFiles(`${SEND} .shep-intake-input`, file('second.obo', 4000));
  await page.waitForSelector(`${SEND} [data-act="cancel"]`);
  await page.evaluate(() => window.__shepSendProgress(1000));
  out.partly = await look();
  await page.click(`${SEND} [data-act="cancel"]`);
  await page.waitForFunction((s) => /cancelled/.test(document.querySelector(s).innerText), SEND);
  await quiet();
  out.cancelled = { ...(await look()), aborted: await page.evaluate(() => window.__shepSends[1].aborted === true) };
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_in_a_browser_a_sends_figures_are_its_bytes_of_the_files_size_at_each_known_step(
        store, tmp_path, monkeypatch):
    """**S9's figures against a transfer held by the test** (the Codex review of 88bbccd, DS-T2:
    the look below read the bar at whatever the receiver had taken, 115 kB of 30 MB on its host,
    and asked for more than 0, which the page rightly rounds to). The page's sends go through a
    stand-in the test gives each byte count (`_XHR_HELD_JS`), so every figure is checked against
    a known state of a 30 MB file: none sent, 0 % and "0 bytes of 30 MB"; 115 kB, still 0 %
    (0.38 % rounds down) and "115 kB of 30 MB"; 150 kB, 1 %; 9 MB, 30 %; the whole file, 100 %;
    the bar's value, its words for a screen reader, its fill and the figures beside it saying
    the same, Choose a file… dimmed and Cancel sending shown throughout. The receiver's answer
    ends it: the bar gone, the server's name and size for the file MONDO holds, Choose a file…
    usable. A second file part sent and cancelled: the stand-in aborted, "Sending second.obo was
    cancelled. Nothing was kept.", the held file still said above it."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    staged = _sent("mondo", "mondo-2026-11-03.obo")
    script = (_PROGRESS_JS.replace("__QUEUE_JS__", __import__("json").dumps(QUEUE_JS))
              .replace("__XHR_HELD_JS__", __import__("json").dumps(_XHR_HELD_JS)))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(script, tmp_path, base[:-len("gradio_api")], staged.upload_id, timeout=300)
    want = {0: ("0", "0 bytes of 30 MB"), 115_000: ("0", "115 kB of 30 MB"),
            150_000: ("1", "150 kB of 30 MB"), 9_000_000: ("30", "9 MB of 30 MB"),
            30_000_000: ("100", "30 MB of 30 MB")}
    assert [step["loaded"] for step in seen["steps"]] == list(want), seen["steps"]
    for step in seen["steps"]:
        now, figures = want[step["loaded"]]
        bar = step["bar"]
        assert bar == {"now": now, "text": figures, "fill": f"{now}%", "figures": figures}, step
        assert "Sending mondo-2026-11-03.obo" in step["said"] and step["cancel"], step
        assert not step["chooseOn"] and step["sends"] == 1, step
    assert seen["request"] == {"method": "POST", "url": seen["request"]["url"],
                               "type": "application/octet-stream", "size": 30_000_000}, seen
    assert "/api/v1/uploads/" in seen["request"]["url"] and "name=mondo-2026-11-03.obo" in seen["request"]["url"]
    held = f"mondo-2026-11-03.obo sent, {r.size_words(staged.size_bytes)}."
    done = seen["done"]
    assert done["bar"] is None and not done["cancel"] and done["chooseOn"], done
    assert held in done["said"] and "Sending" not in done["said"], done
    partly = seen["partly"]
    assert partly["bar"] == {"now": "25", "text": "1 kB of 4 kB", "fill": "25%",
                             "figures": "1 kB of 4 kB"}, partly
    cancelled = seen["cancelled"]
    assert cancelled["aborted"] and cancelled["bar"] is None and cancelled["chooseOn"], cancelled
    assert 0 <= cancelled["said"].find(held) < cancelled["said"].find(
        "Sending second.obo was cancelled. Nothing was kept."), cancelled


#: One look at Add a file › This computer in the real app (the WebUI skill's §12; the service in
#: a process of its own, `served_page.served_service`: its receiver, its D8, its Gradio): MONDO
#: chosen, From set to This computer (`computer`), a file being sent with the page's uploads
#: slowed in the browser so its line holds (`sending`), that send cancelled and a small file
#: sent (`sent`), then a file the receiver refuses (`refused`); and a read-only viewer's
#: (`read-only`), at the owner's window and the display floor.
_SEND_SIZES = ((1850, 960), (1280, 720))
_SEND = "#shep-ds-src-send-mondo"
_SOURCES_STEPS = [{"click": "#shep-ds-view label:has(input[value='sources'])"},
                  {"wait": "#shep-ds-src-main"},
                  {"click": '#shep-ds-src-table tr[data-key="mondo"] td:nth-child(2)'},
                  {"wait": '#shep-ds-src-table tr[data-key="mondo"][aria-current]'},
                  {"click": "#shep-ds-src-from label:has(input[value='upload'])"},
                  {"wait": f"{_SEND}-choose"}]
_SEND_STATES = (
    ("computer", _SOURCES_STEPS),
    ("sending", [{"throttle": 100_000},
                 {"send": f"{_SEND} .shep-intake-input", "name": "mondo-2026-11-03.obo",
                  "bytes": 30_000_000},
                 {"wait": f'{_SEND} [data-act="cancel"]'},
                 # Measured once the bar says some of the file is sent: its value is rounded to a
                 # whole percent, so 115 kB of 30 MB is rightly 0 (the review of 88bbccd, DS-T2;
                 # the R12 recheck's N1, 2026-12-01, read it at "16.4 kB of 30 MB" with the bar at
                 # 0 %). A bar off 0 also means the figures beside it are past their start.
                 {"wait": f'{_SEND} [role="progressbar"]:not([aria-valuenow="0"])'}]),
    ("sent", [{"click": f'{_SEND} [data-act="cancel"]'}, {"throttle": None},
              {"wait": f"{_SEND} .shep-intake-state", "text": "cancelled"},
              {"send": f"{_SEND} .shep-intake-input", "name": "mondo-2026-11-03.obo",
               "bytes": 120_000},
              {"wait": f"{_SEND} .shep-intake-held", "text": "sent, 120 kB"}]),
    ("refused", [{"send": f"{_SEND} .shep-intake-input", "name": ".mondo.obo", "bytes": 2_000},
                 {"wait": f"{_SEND} .shep-intake-state .shep-st-error"}]),
)
#: What each look stop reads (after the walk's own check): the shown control's words, its
#: Choose a file…, the line under it, the role's row, Get and its line, what of the controls
#: is shown, the bar's value, and the page's sideways overflow.
_SEND_JS = r"""
() => {
  const text = (s) => ((document.querySelector(s) || {}).innerText || '').replace(/\s+/g, ' ').trim();
  const shown = (el) => !!el && el.getClientRects().length > 0;
  const sends = [...document.querySelectorAll('#shep-ds-src-addbox .shep-intake')].filter(shown)
    .map((b) => b.getAttribute('data-kind'));
  const choose = document.querySelector('#shep-ds-src-send-mondo-choose');
  const bar = document.querySelector('#shep-ds-src-send-mondo [role="progressbar"]');
  const get = document.querySelector('#shep-ds-src-get');
  const r = get.getBoundingClientRect();
  return { control: text('#shep-ds-src-send-mondo'), choose: choose ? choose.innerText.trim() : null,
           chooseOn: !!choose && !choose.disabled, note: text('#shep-ds-src-send-mondo-why'),
           row: text('#shep-ds-src-table tr[data-key="mondo"]'), get: text('#shep-ds-src-get'),
           getOn: !get.disabled, getIn: r.bottom <= innerHeight && r.right <= innerWidth,
           line: text('#shep-ds-src-note'), sends, pick: shown(document.querySelector('#shep-ds-src-intake')),
           bar: bar ? bar.getAttribute('aria-valuenow') : null,
           barSaid: bar ? [bar.getAttribute('aria-valuetext'), bar.querySelector('i').style.width,
                           text('#shep-ds-src-send-mondo .shep-intake-figures')] : null,
           sideways: document.documentElement.scrollWidth - document.documentElement.clientWidth };
}
"""


def test_in_a_browser_this_computer_sends_a_role_file_through_the_receiver(store, tmp_path):
    """**Add a file › This computer in the real app** (the service in its own process: the
    receiver, D8 and the page as deployed), at the owner's window and the display floor, as an
    operator and as a read-only viewer: the one control drawn for the selected role with its
    limit under it ("Up to 1 GB. Checked as MONDO before it is kept."); a file being sent
    (S9: "Sending <name>", the bar with its figures, "Keep this page open until the file is
    sent." and Cancel sending) while Get stays pressable (a send uses no data slot); that send
    cancelled and a small file sent (the server's name and size, the row's "Sent, not checked
    yet", Get's line "1 sent from this computer."); a file the receiver refuses, its words
    under the file the role holds, which stays. No layout finding and no shared UI problem at
    any stop; a read-only viewer's Choose a file… locked with D8's phrase beside it."""
    import os

    from tests.fixtures.browser import (READ_ONLY_HEADERS, layout_problems, node_with_playwright,
                                        ui_problems, walk_ui)
    from tests.fixtures.served_page import served_service

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    shots = Path(os.environ.get("SHEP_SHOTS") or tmp_path / "shots")
    shots.mkdir(parents=True, exist_ok=True)

    def stops(states):
        """Each state at each size, its regions at their tops, then at the display floor with
        the details scrolled to MONDO's control (where it lies under the region's edge)."""
        out = []
        for tag, steps in states:
            out += [{"size": list(size), "page": "datasets", "tag": tag,
                     "act": [{"top": True}, *steps] if n == 0 else [{"top": True}]}
                    for n, size in enumerate(_SEND_SIZES)]
            out.append({"size": list(_SEND_SIZES[-1]), "page": "datasets", "tag": f"{tag}-shown",
                        "act": [{"reveal": _SEND}]})
        return out

    settings = {"SHEPHERD_SOURCES_DIR": str(store["root"]), "SHEPHERD_INTAKE_DIR": str(store["intake"]),
                "SHEPHERD_DEPLOYMENT_MODE": "M1", "SHEPHERD_DEVICE": "cpu"}
    with served_service(tmp_path / "service", settings) as page:
        (tmp_path / "op").mkdir()
        seen = walk_ui(page, tmp_path / "op", stops(_SEND_STATES), shots=shots / "operator",
                       extra_js=_SEND_JS)
        (tmp_path / "ro").mkdir()
        read_only = walk_ui(page, tmp_path / "ro", stops((("read-only", _SOURCES_STEPS),)),
                            shots=shots / "read_only", extra_js=_SEND_JS, headers=READ_ONLY_HEADERS)
    # The receiver kept the one file sent whole: the send cancelled and the file refused left
    # nothing in the source files folder.
    kept = [(p.name, p.stat().st_size) for p in (store["root"] / ".incoming").iterdir()]
    assert [size for _name, size in kept] == [120_000] and kept[0][0].startswith("up-"), kept
    assert ui_problems(seen + read_only) == []
    assert layout_problems(seen + read_only, pages=("datasets",)) == []
    facts = {(s["tag"].removesuffix("-shown"), s["size"] + ("+" if s["tag"].endswith("-shown") else "")):
             s["extra"] for s in seen + read_only}
    for (tag, size), got in facts.items():
        where = f"{tag} {size}"
        assert got["sideways"] == 0 and got["getIn"], (where, got)
        assert got["sends"] == ["mondo"] and not got["pick"], (where, got)   # one control, MONDO's
        assert got["control"].startswith("Up to 1 GB. Checked as MONDO before it is kept."), (where, got)
    for size in ("1850x960", "1280x720", "1280x720+"):
        computer, sending = facts[("computer", size)], facts[("sending", size)]
        sent, refused, ro = facts[("sent", size)], facts[("refused", size)], facts[("read-only", size)]
        assert computer["choose"] == "Choose a file…" and computer["chooseOn"], computer
        assert computer["getOn"], computer
        assert "Sending mondo-2026-11-03.obo" in sending["control"], sending
        assert "Keep this page open until the file is sent." in sending["control"], sending
        assert "Cancel sending" in sending["control"] and " of 30 MB" in sending["control"], sending
        # Read once the bar said some of the file was sent (the state's last wait): the figures,
        # the bar's words for a screen reader and its fill say the same moment.
        assert sending["bar"] not in (None, "0") and not sending["chooseOn"], sending
        said, fill, figures = sending["barSaid"]
        assert said == figures and figures.endswith(" of 30 MB"), sending
        assert fill == f'{sending["bar"]}%', sending
        assert sending["getOn"], "a send uses no data slot: Get does not wait for it"
        assert "mondo-2026-11-03.obo sent, 120 kB." in sent["control"], sent
        assert sv.SENT_NOT_CHECKED in sent["row"], sent
        assert sent["get"] == "Get 2 files" and "1 sent from this computer" in sent["line"], sent
        assert "mondo-2026-11-03.obo sent, 120 kB." in refused["control"], refused
        assert "Nothing was written." in refused["control"], refused
        assert ro["choose"] == "🔒 Choose a file…" and not ro["chooseOn"], ro
        assert "Operator controls only" in ro["note"], ro
