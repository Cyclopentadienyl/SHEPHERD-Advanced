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
- one real-app look at 1850 x 960 and 1280 x 720 (the WebUI skill's §12);
- **releases** (KG K01 commit 5, BACKLOG 123, 2026-12-21; the K01-K03 design, D1.7, D1.12,
  P2-3, P2-13, P3-11): a role's Version (recorded, read now, else as before; "+1 more"), each
  file's release and basis words, the two marks keyed on (role, product, release), "Receipts
  disagree" only for two recorded releases, Get a release… with its preview and the Get line
  from the address it would use now, operator only, escaped, never "latest"; a store with no
  release facts reads as before.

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
from src.webui.components import evaluation_import as ev  # noqa: E402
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
DRAWN_NAMES = ("table", "get", "cancel", "note", "details", "add_box", "pick", "add", "add_note",
               "rel_box", "rel_open", "rel_open_note", "drawn")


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
    today = r.utc_today()
    job = _job("completed", items=(("hpo", "configured"),),
               progress={"items": {"hpo": {"level": "buildable", "reason": None}}},
               ended=f"{today}T07:44:00Z")
    _publish(store["root"], "hpo", b"format-version: 1.2\nanother hp\n", version="2026-10-01",
             at=f"{today}T07:44:00Z", job_id=JOB_ID)
    _no_job(monkeypatch, job)
    data = sv.read_sources(operator=True)
    hpo = _row(sv.roles_table_html(data, None, {}, {}, ticks_on=True), "hpo")
    assert r.status_mark("ok", "2 files") in hpo and "1 new, 07:44 UTC" in _text(hpo)
    # Its count and its time each a unit of the shared text roles (LR4p3: no ``nowrap`` bar).
    assert r.bound_html("1 new, 07:44 UTC") in hpo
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


def test_every_job_state_has_its_own_mark_and_words(store, monkeypatch, fixture_day):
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
    # The runner's first sentence leads, whole; the rest under its Details › Why (LR2b: the
    # words were cut at 120 characters).
    lead = line.split("Details ›")[0].strip().lstrip("✕\u00a0 ")
    assert lead == "Download ended: The source settings cannot be read."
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
    # An older record's file sent from a browser is not retried (§5.6.1 item 4), and its way
    # forward is the import folder: the browser upload no longer exists (2026-12-02; it said
    # "Send the file again from this computer." until then).
    sent = _job("failed", items=(("mondo", "upload"),),
                progress={"items": {"mondo": {"level": "received", "reason": "Not an ontology."}}})
    _no_job(monkeypatch, sent)
    data = sv.read_sources(operator=True)
    said = _text(sv.details_html(data, "mondo", {}, True))
    assert sv.UPLOAD_RETIRED == ("The browser upload no longer exists. Add the file from the "
                                 "import folder.")
    assert sv.UPLOAD_RETIRED in said and "this computer" not in said.lower()
    assert sv.plan(data, {}, {}, OPERATOR)["act"] != "retry"


def test_a_kept_copy_that_changed_is_said_whole_in_the_failures_lead(store, monkeypatch):
    """Review fix DS-R3 as the page says it: the store's own refusal of a kept copy that
    no longer matches its digest (a real publish, not a made-up reason), in MONDO's row and
    the details' one-line lead, whole (a lead past its length is cut mid-word with "…").
    **The store states the fact, the page the way forward** (review fix R12S-4, 2026-12-01):
    the store's words once ended in their own advice ("…and retry") and the page appended
    its generic one ("Retry, change the source, …"), doubling it and inviting a Retry that
    is refused again until the copy is removed. Now the item's cause chooses the one way
    forward; a copy that could not be looked at (no cause) keeps the generic ones, and an
    older record's file sent from a browser is added from the import folder, not retried."""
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
    assert sent.endswith("Remove that copy from the source files folder, then add the file "
                         "from the import folder.")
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


#: N3 (BACKLOG 122): each errno a test injects, by its class, and its next step.
N3_CLASS = {"EMFILE": "open_files", "ENFILE": "open_files", "EIO": "other",
            "EACCES": "permission", "EPERM": "permission"}
N3_STEP = {"open_files": "Ask the administrator to check the open-file limit, then try again.",
           "other": "Ask the administrator to check the service log for the cause, then try "
                    "again.",
           "permission": "Ask the administrator to check the file's permissions, then try again."}


def _n3_words(errno_name: str, verb: str) -> str:
    return {"open_files": "the server has too many open files",
            "other": f"the system could not {verb} it",
            "permission": f"permission to {verb} it is denied"}[N3_CLASS[errno_name]]


@pytest.mark.parametrize("stage", ["receipt", "listing", "check", "entry", "folder",
                                   "folder_check"])
@pytest.mark.parametrize("errno_name", sorted(N3_CLASS))
def test_a_store_read_the_system_refuses_says_its_stage_and_class_to_both_levels_then_reads(
        store, monkeypatch, caplog, stage, errno_name):
    """**N3, a receipt read** (BACKLOG 122; Codex's R9 review of 2026-12-20, CHECKS "設定與拒絕訊息",
    its sources probe): an EIO on one HPO receipt put the system's text (its ``strerror``) into
    the HPO file's row and its Details › Why, for an operator and a read-only viewer alike,
    by `source_store._digest_entry` → `server_lists.list_sources` → `sources_view`; the
    store's other reads did the same (the digest folder's listing, the file's check, the
    role folder's listing: "(<strerror>)", "(<type>: <strerror>)"). Each says its stage, the
    class in our words and the next step for the administrator, at both levels, the root
    never shown; the file is not usable, the other roles stay usable, the service log has
    the place and the exception, and once the cause is gone the next drawing reads it.

    **A role's folder** (N3 fix round 1, F2, 2026-12-20; the probe of wt/n3's head
    7e7f3435): one role folder the system refused to list or check (``folder``,
    ``folder_check``), or one digest folder in it to check (``entry``), raised out of the
    whole listing, which said "The source files folder cannot be listed (…)" with no file
    of any role, the other three roles gone for both levels, while a build could still read
    them. Now that role's folder is said at its stage in its row and its details
    (`list_sources`' ``unread``), and the other roles stay listed and usable."""
    import errno
    import json
    import logging
    from html import unescape

    def html_text(drawn: str) -> str:
        return unescape(_text(drawn))

    root, sha = store["root"], store["shas"]["hpo"]
    directory = root / "hpo" / sha
    [receipt] = directory.glob("receipt-*.json")
    [kept] = [p for p in directory.iterdir() if not p.name.startswith("receipt-")]
    marker = f"N3_SYNTHETIC_STORE_{stage}_{errno_name}"
    code = getattr(errno, errno_name)
    armed = {"on": True}
    real_open, real_iterdir, real_lstat, real_stat = Path.open, Path.iterdir, Path.lstat, Path.stat

    def refused(path):
        raise OSError(code, marker, str(path))

    def opened(path, *args, **kwargs):
        if armed["on"] and stage == "receipt" and path == receipt:
            refused(path)
        return real_open(path, *args, **kwargs)

    def listed(path):
        if armed["on"] and path == {"listing": directory, "folder": root / "hpo"}.get(stage):
            refused(path)
        return real_iterdir(path)

    def checked(path):
        if armed["on"] and stage == "check" and path == kept:
            refused(path)
        return real_lstat(path)

    def stated(path, *args, **kwargs):
        if armed["on"] and path == {"entry": directory, "folder_check": root / "hpo"}.get(stage):
            refused(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(Path, "iterdir", listed)
    monkeypatch.setattr(Path, "lstat", checked)
    monkeypatch.setattr(Path, "stat", stated)
    verb = {"receipt": "read", "listing": "list", "check": "check", "entry": "check",
            "folder": "list", "folder_check": "check"}[stage]
    words, step = _n3_words(errno_name, verb), N3_STEP[N3_CLASS[errno_name]]
    said = {"receipt": f"The receipt {receipt.name} cannot be read ({words}). {step}",
            "listing": f"cannot be listed ({words}). {step}",
            "check": f"{kept.name} cannot be checked ({words}). {step}",
            # Fix round 5 (F4, 2026-12-21): a digest's folder by its file, never its path.
            "entry": f"The directory for the hpo file {sha[:12]} cannot be checked ({words}). "
                     f"{step}",
            "folder": f"<sources>/hpo cannot be listed ({words}). {step}",
            "folder_check": f"<sources>/hpo cannot be checked ({words}). {step}"}[stage]
    with caplog.at_level(logging.WARNING):
        for operator in (False, True):
            data = sv.read_sources(operator=operator)
            html = (sv.roles_table_html(data, "hpo", {}, {}, ticks_on=operator)
                    + sv.details_html(data, "hpo", {}, operator))
            shown = json.dumps({"files": data["files"], "problem": data["problem"],
                                "unread": data.get("unread")}) + html
            assert [text for text in (marker, "Errno", "OSError", str(root)) if text in shown] == []
            assert data["problem"] is None, (operator, data["problem"])
            row = _row(sv.roles_table_html(data, "hpo", {}, {}, ticks_on=operator), "hpo")
            assert sum(f["buildable"] for f in data["files"] if f["role"] != "hpo") == 2
            assert [role for role in ("mondo", "phenotype_hpoa")
                    if r.status_mark("ok", "1 file") not in _row(
                        sv.roles_table_html(data, role, {}, {}, ticks_on=operator), role)] == []
            if stage in ("folder", "folder_check"):
                assert (sv.role_files(data, "hpo"), data["unread"]) == ([], {"hpo": said})
                assert r.status_mark("error", sv.FOLDER_UNREAD) in row, row
                assert sv.default_ticks(data) == {"hpo": False, "mondo": False,
                                                  "phenotype_hpoa": False,
                                                  "genes_to_phenotype": True}
                assert said in html_text(sv.details_html(data, "hpo", {}, operator))
                continue
            [item] = sv.role_files(data, "hpo")
            assert item["problem"].endswith(said) and not item["buildable"], (operator, item)
            assert said.rsplit(". Ask", 1)[0] in html_text(html)
            assert not data.get("unread")
        if stage in ("receipt", "listing", "check"):
            with pytest.raises(source_store.SourceRefused) as caught:
                source_store.resolve(root, "hpo", sha)
            assert marker not in str(caught.value) and words in str(caught.value)
    assert marker in caplog.text, "the service log has the exception"
    armed["on"] = False
    data = sv.read_sources(operator=False)
    assert data["problem"] is None
    [item] = sv.role_files(data, "hpo")
    assert item["buildable"] and item["problem"] is None
    assert sum(f["buildable"] for f in data["files"]) == 3


@pytest.mark.parametrize("errno_name", sorted(N3_CLASS))
def test_a_get_beside_a_receipt_the_system_refuses_to_read_says_its_class_and_one_step(
        store, monkeypatch, caplog, errno_name):
    """**N3 fix round 1, F1** (BACKLOG 122, 2026-12-20; the probe of wt/n3's head 7e7f3435):
    getting the same MONDO file again while the system refused to read the receipt kept
    beside it was refused as a receipt in the way (`source_store.KEPT_RECEIPT_UNUSABLE`), and
    the page's way forward, for both levels, was "Remove that receipt from the source files
    folder, then retry." beside the Why's "Ask the administrator …": two steps that disagree,
    the first losing a valid receipt's provenance. Now the refusal's cause is the read's
    class (`source_store.READ_REFUSED`): the lead says the read and its class, the one way
    forward is the class's step for the administrator, nothing is removed or added, the
    service log has the receipt and the exception once, and once the cause is gone the same
    Get keeps the file beside that receipt, unchanged."""
    import errno
    import json
    import logging
    from html import unescape

    from src.kg.acquire import AcquireItem, acquire
    from src.ontology.download import DestinationPolicy
    from src.utils.job_progress import JobProgress, read_progress

    root, sha = store["root"], store["shas"]["mondo"]
    [receipt] = (root / "mondo" / sha).glob("receipt-*.json")
    before = receipt.read_bytes()
    marker = f"N3_SYNTHETIC_GET_{errno_name}"
    armed = {"on": True}
    real_open = Path.open

    def opened(path, *args, **kwargs):
        if armed["on"] and path == receipt:
            raise OSError(getattr(errno, errno_name), marker, str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    path = store["intake"] / "right.obo"
    path.write_bytes((FIXTURES / "mondo.obo").read_bytes())
    progress = root.parent / f"{OTHER_JOB}.progress.json"
    item = AcquireItem("mondo", "server_file", path=path, locator="right.obo")
    with caplog.at_level(logging.WARNING):
        [again] = acquire(root, [item], job_id=OTHER_JOB, policy=DestinationPolicy(),
                          progress=JobProgress(progress))
    logged = [rec for rec in caplog.records if marker in str(rec.exc_info and rec.exc_info[1])]
    assert len(logged) == 1 and str(receipt) in logged[0].getMessage()
    words, step = _n3_words(errno_name, "read"), N3_STEP[N3_CLASS[errno_name]]
    assert (again.kept, again.level) == (False, "buildable")
    assert again.cause not in source_store.REMOVE_BY_CAUSE
    assert source_store.way_forward(again.cause) == step
    assert [p.name for p in (root / "mondo" / sha).glob("receipt-*.json")] == [receipt.name]

    job = _job("failed", items=(("mondo", "server_file"),), job_id=OTHER_JOB,
               progress=read_progress(progress), ended="2026-11-29T08:00:05Z")
    _no_job(monkeypatch, job)
    for operator in (False, True):
        data = sv.read_sources(operator=operator)
        html = sv.details_html(data, "mondo", {}, operator)
        text = unescape(_text(html))
        lead = text.split("Details ›")[0].strip()
        assert lead.endswith(f"Not kept. The copy kept as {sha[:12]} is not usable while its "
                             f"folder cannot be read ({words}). {step}"), (operator, lead)
        assert "Remove" not in text and sv.NEXT_AFTER_FAILURE not in text, operator
        assert text.count(step) == 2, "the way forward, and the file's row's Why"
        shown = json.dumps(data["job"]) + html
        assert [t for t in (marker, "Errno", "OSError", str(root)) if t in shown] == []

    armed["on"] = False
    assert receipt.read_bytes() == before
    [kept] = acquire(root, [item], job_id="sources-20261129-090000-abcdef",
                     policy=DestinationPolicy())
    assert kept.kept and kept.stored.buildable
    assert [r.job_id for r in kept.stored.receipts][-1] == "sources-20261129-090000-abcdef"
    assert receipt.name in [p.name for p in (root / "mondo" / sha).glob("receipt-*.json")]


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
    """T02.3: §4.2's decimal limits, read from the one table every way in holds. The line
    under the pick says first where its files come from, as Evaluation data's case file says
    it, then the limit (the retirement's recheck, PD-4, 2026-12-02: the pick's label, "File in
    the import folder", no longer stands under Add a file's title)."""
    assert sv.size_note("mondo").startswith("Up to 1 GB. ")
    for role in ("hpo", "phenotype_hpoa", "genes_to_phenotype"):
        assert sv.size_note(role).startswith("Up to 250 MB. "), role
        assert sv.ROLE_NAMES[role] in sv.size_note(role)
    _pick, _add, note = sv.add_state({"intake": {}}, "mondo", None, OPERATOR)
    assert sv.size_note("mondo") in _text(note)
    assert sv.add_note("mondo") == (
        "The import folder is on the server, set in Settings › Data locations. Up to 1\u00a0GB. "
        "Copied, never moved, and checked as MONDO before it is kept.")
    assert r.e(sv.add_note("mondo")) in note
    assert sv.IMPORT_FOLDER_WHERE == ev.CASE_FILE_INFO == r.IMPORT_FOLDER_WHERE


def test_add_offers_the_import_folders_files_and_only_those(store):
    data = sv.read_sources(operator=True)
    pick, add, note = sv.add_state(data, "mondo", None, OPERATOR)
    assert [value for _label, value in pick["choices"]] == ["mondo-2026-11-03.obo"]
    assert add["interactive"] is False and sv.CHOOSE_A_FILE in note
    pick, add, note = sv.add_state(data, "mondo", "mondo-2026-11-03.obo", OPERATOR)
    assert add["interactive"] is True and sv.CHOOSE_A_FILE not in note
    # A role whose kind the folder holds none of says how to offer one; the line under it
    # says the folder is on the server, so the need does not say it again (each fact once).
    _pick, add, note = sv.add_state(data, "phenotype_hpoa", None, OPERATOR)
    assert add["interactive"] is False and "file in the import folder first." in note
    assert _text(note).count("on the server") == 1, _text(note)


def test_a_dimmed_get_or_add_names_the_line_that_says_why(store):
    """**A dimmed Get or Add is tied to the line that says why** (R-WHY; LR4p3, LR1's
    adjacency: "Get dimmed with no aria-describedby: nothing tied to it says why", on
    Sources' view and the controls' edges walk at 9106553): each need or cause beside it
    names it (``data-for``), so the shell points its ``aria-describedby`` at the words."""
    data = sv.read_sources(operator=True)
    nothing = sv.plan(data, {"genes_to_phenotype": False}, {}, OPERATOR)
    assert nothing["interactive"] is False
    assert f'data-for="{sv.GET_ID}"' in nothing["line"]
    busy = sv.plan({**data, "slot": {"kind": "build"}}, {}, {}, OPERATOR)
    assert busy["interactive"] is False and f'data-for="{sv.GET_ID}"' in busy["line"]
    for role, pick in (("mondo", None), ("phenotype_hpoa", None)):
        _pick, add, note = sv.add_state(data, role, pick, OPERATOR)
        assert add["interactive"] is False and f'data-for="{sv.ADD_ID}"' in note, role
    _pick, add, note = sv.add_state({"intake": {"mondo": {"problem": "unreadable"}}}, "mondo",
                                    None, OPERATOR)
    assert add["interactive"] is False and f'data-for="{sv.ADD_ID}"' in note
    # While its own download runs, Get is dimmed and the job line after Get and Cancel is the
    # cause, said once for both (what Cancel stops), so no control stands between Get and it.
    running = {**data, "job": _job(progress={"stage": "receiving", "role": "mondo"})}
    drawn = sv.plan(running, {}, {}, OPERATOR)
    assert drawn["interactive"] is False
    assert f'data-for="{sv.GET_ID} {sv.CANCEL_ID}"' in sv.foot_note_html(drawn, running, None)
    ended = _job("completed", ended="2026-11-29T07:47:00Z")
    assert "data-for" not in sv.job_line_html(ended, control=sv.GET_ID)   # an ended job dims nothing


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
    act = sv._on_details_act(sv.VIEW, data, "mondo", {}, {}, OPERATOR, {},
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
        sv.VIEW, data, "mondo", {}, {}, OPERATOR, {}, _Event({"act": "check", "sha": unchecked}),
        request)
    assert choices == {"mondo": {"method": "adopted", "sha256": unchecked}}
    assert override == {"mondo": True}
    forged = sv._on_details_act(sv.VIEW, data, "mondo", override, choices, OPERATOR, {},
                                _Event({"act": "check", "sha": "f" * 64}), request)
    assert forged[0] == gr.update(), "only a listed file with no receipt can be checked"
    choices, override, *rest = sv._on_add(data, "hpo", "mondo-2026-11-03.obo", override, choices,
                                          OPERATOR, request)
    drawn = _named(rest[:sv.DRAWN])["drawn"]
    assert drawn["label"] == "Get 3 files"
    spent, said = sv._on_get(drawn, data, request)
    assert said is None
    left_override, left_choices, cleared = sv._spend(spent, override, choices)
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
    answer = redraw.fn(sv.VIEW, None, {}, {}, OPERATOR, None, None)
    assert answer[-1]["job_id"] == JOB_ID and answer[2]["job"][0] == JOB_ID
    assert redraw.fn(dsp.WORKSPACES, None, {}, {}, OPERATOR, None, None) == \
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
    opened = sv._on_details_act(sv.VIEW, data, "mondo", {}, {}, OPERATOR, {}, _Event({"act": "change"}),
                                request)
    assert opened[2] is True and opened[4]["visible"] is True
    assert opened[6]["value"] == sv.form_text(data, "mondo", {})
    demo, ctx, fns = _page()
    row = fns["_on_row"]
    mine = "https://mirror.example/mondo.obo"
    answer = row.fn(data, "mondo", {}, {}, OPERATOR, None, True, mine, {},
                    _Event({"key": "hpo"}))
    role, *_drawn, drafts, head, urls, note = answer
    assert role == "hpo" and drafts == {"mondo": mine} and "for HPO" in head
    hpo = "https://mirror.example/hp.obo\nhttps://mirror.example/hp.owl"
    left, said, done = sv._on_save_source(data, "hpo", hpo, drafts, request)
    assert saved == [("hpo", ["https://mirror.example/hp.obo", "https://mirror.example/hp.owl"])]
    assert left == {"mondo": mine}, "the other role's draft is kept"
    assert "Saved at" in said and done
    # Back on MONDO, its draft is what the form shows.
    back = row.fn(data, "hpo", {}, {}, OPERATOR, None, True, hpo, left,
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
    (``shep-beside``: beside Save while it is one line, else a line of its own under it, as
    the layout pass measures it), never by a class set from a guess at its length. Fails on
    5a66600: the wrapper class, and the note a page class of its own. Since LR3c's finish
    (its review's F2, 2026-12-08) the foot is the shared action foot: Save and its words one
    group, Close a group of its own after them, so no control stands between Save and what it
    was answered. In a browser:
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
    assert "shep-beside" in note.elem_classes
    group = next(b for b in demo.blocks.values()
                 if isinstance(b, gr.Row) and note in getattr(b, "children", []))
    foot = next(b for b in demo.blocks.values()
                if isinstance(b, gr.Row) and group in getattr(b, "children", []))
    assert {"shep-panel-ft", "shep-bar"} <= set(foot.elem_classes), foot.elem_classes
    assert [[getattr(b, "elem_id", None) for b in g.children] for g in foot.children] == [
        [sv.SAVE_ID, "shep-ds-src-save-note"], ["shep-ds-src-close"]]
    assert all("shep-grp" in g.elem_classes for g in foot.children)


def test_in_a_browser_saves_note_stands_beside_save_only_while_it_is_one_line(
        store, tmp_path, monkeypatch):
    """PKUX-R1 measured at the owner's window and at the display floor (1280 × 720): Save's
    note with a warning (an address the server will not fetch, BACKLOG 83) is more than a
    line, so it stands on a line of its own under Save, from the foot's edge; the one-line
    note of a public address stands beside Save (the shared ``shep-beside`` rule, as the
    layout pass measures it). Close, a group of its own, comes after the words, never between
    Save and them (LR3c's finish review, F2). The page never scrolls sideways."""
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
            # Close after the words: on a line under them, or on their line after them.
            assert close["top"] >= note["bottom"] - 1 or (
                close["left"] >= note["right"] and close["top"] < note["bottom"]), (kind, size, got)
            if kind == "long":
                assert "Will not be fetched" in got["words"] and got["lines"] >= 2, (kind, size, got)
                assert note["top"] >= save["bottom"] - 1, (kind, size, got)
                assert abs(note["left"] - save["left"]) <= 1, (kind, size, got)
            else:
                assert "Will not be fetched" not in got["words"] and got["lines"] == 1, (
                    kind, size, got)
                assert note["left"] >= save["right"], (kind, size, got)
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
        const foot = note.closest('.shep-panel-ft').getBoundingClientRect();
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
    # The words as read (K01 part 2, fix round 2, P3-4, 2026-12-21: the line is drawn by the shared
    # renderers now, its address one unit, so its markup holds the words in pieces).
    assert "Line 2 is refused" in _text(refused) and "secret" not in refused and ";" not in _text(refused)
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
    # (the page's one tick for its data views since G2: Sources', the build's and, since lane
    # P5-D, the package jobs', `datasets_packages.watch_poll`).
    poll = fns["_page_tick"]
    # (Its seventh output, since LR4p3: the page's data jobs' marks, `notify.away_notices`.)
    assert poll.queue is False and len(poll.outputs) == 7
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
    data, _role, seen, *_drawn = redraw.fn(sv.VIEW, None, {}, {}, OPERATOR, None, None)
    assert "Received 1.2 MB. This is an HTML page" in _text(sv.failure_html(data, "mondo"))
    for _tick in range(3):
        assert poll(sv.PAGE, sv.VIEW, seen, None) == [gr.update()] * 4, "nothing changed"
    # A real change (the build ends: the slot frees) is still handed over.
    slot.clear()
    assert poll(sv.PAGE, sv.VIEW, seen, None)[1] != gr.update()


def test_get_spends_from_the_selection_only_what_it_submitted():
    """`_spend`, the step after Get's (the fix stage's F3): each submitted role's tick and its
    choice go where they are still what was submitted; a role's choice or untick made after
    Get was pressed stays (here a file picked for MONDO in the import folder, in the batch by
    its configured source, while the job was started, and HPO unticked meanwhile); nothing
    started, nothing changes."""
    picked = {"method": "server_file", "intake_name": "mondo-new.obo"}
    given = {"method": "server_file", "intake_name": "phenotype.hpoa"}
    spent = [{"role": "mondo", "method": "configured"}, {"role": "hpo", "method": "configured"},
             {"role": "phenotype_hpoa", **given}]
    override = {"mondo": True, "hpo": False, "phenotype_hpoa": True, "genes_to_phenotype": True}
    choices = {"mondo": picked, "phenotype_hpoa": given}
    left_override, left_choices, cleared = sv._spend(spent, override, choices)
    assert left_choices == {"mondo": picked}, "a choice made after Get is the reader's"
    assert left_override == {"hpo": False, "genes_to_phenotype": True}
    assert cleared is None
    assert sv._spend(None, override, choices) == [gr.update(), gr.update(), None]


def test_a_choice_drawn_while_get_starts_its_job_is_kept(store, monkeypatch):
    """**Get spends only what it started** (the fix stage's F3; controlled order through
    Gradio's own queue, no sleep). Get is pressed for the gene file; while the service starts
    the job (held), the reader ticks HPO, drawn at once in the selection group. Once Get
    answers, the gene file's tick is spent and HPO stays ticked. At 2447217 Get's own step,
    outside the selection group, wrote back the choices it had read as it started, and the
    tick was undone. (Until 2026-12-02 a file sent from the browser for MONDO was the other
    choice drawn meanwhile; the browser upload is retired.)"""
    import threading

    from tests.fixtures.datasets_states import clicked
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import ServedSession, served

    operator_mode(monkeypatch)
    entered, release, started = threading.Event(), threading.Event(), []

    def start(items, **kwargs):
        started.append([(i.role, i.method) for i in items])
        entered.set()
        assert release.wait(30), "never released"
        return {"success": True, "job_id": JOB_ID}

    monkeypatch.setattr(source_acquisition, "start", start)
    demo, _ctx, _fns = _page()
    _choices_state, override_state = _fn(demo, "_on_add").outputs[:2]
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
        fn = _fn(demo, "_on_tick")
        asked = browser.join(fn, _data(fn), {"tick": "hpo", "on": True})
        assert browser.wait(asked, timeout=10), "the choice waited for Get"
        release.set()
        assert browser.wait(getting)
        # The browser asks each step after Get's once the one before it answered, up to the
        # view's read.
        for fn in steps[2:names.index("_redraw")]:
            assert browser.wait(browser.join(fn, _data(fn))), fn.name
        override = browser.state(override_state)
    assert started == [[("genes_to_phenotype", "configured")]], started
    assert "genes_to_phenotype" not in override, "the batch Get started is spent"
    assert override.get("hpo") is True, override


# --------------------------------------------------------------------------- no browser file
def test_add_a_file_is_the_import_folders_pick_alone_and_no_file_control_is_drawn(store):
    """**No file comes from the browser** (the owner's rule of 2026-12-01; the browser upload
    retired on 2026-12-02). Add a file is its title over the import folder's pick and Add,
    with their note under them: no From choice, no "This computer" control, no Choose a
    file…, and the page holds no Gradio file control, no file input and no script that posts
    to a receiver. At 22c32ac the box held From (Import folder | This computer) and one
    control a role."""
    demo, _ctx, _fns = _page()
    blocks = {getattr(b, "elem_id", None): b for b in demo.blocks.values()}
    assert "shep-ds-src-from" not in blocks
    assert not [key for key in blocks if isinstance(key, str) and "-send" in key]
    kinds = {type(b).__name__ for b in demo.blocks.values()}
    assert not kinds & {"File", "Files", "UploadButton", "Image", "Video", "Audio"}, kinds
    drawn = "".join(str(getattr(b, attr, None) or "") for b in demo.blocks.values()
                    for attr in ("value", "js_on_load")) + dsp.PAGE_CSS
    for retired in ('type="file"', "api/v1/uploads", "Choose a file", "This computer",
                    "Cancel sending", "shep-intake"):
        assert retired not in drawn, retired
    box = blocks["shep-ds-src-addbox"]

    def ids(block):
        """The ids drawn in `block`, in order, through Gradio's own form wrappers and rows."""
        for child in block.children:
            if getattr(child, "elem_id", None) is None:
                yield from ids(child) if getattr(child, "children", None) else ()
            else:
                yield child.elem_id

    assert len(box.children) == 2, "the title, then the pick bar alone"
    assert list(ids(box)) == ["shep-ds-src-add-title", sv.INTAKE_ID, sv.ADD_ID,
                              "shep-ds-src-add-note"], list(ids(box))
    # One title: the pick draws no label under Add a file's, and keeps its name for a screen
    # reader (the retirement's recheck, PD-4, 2026-12-02: two bold titles stood one over the
    # other, "Add a file" and the pick's "File in the import folder").
    pick = blocks[sv.INTAKE_ID]
    assert pick.label == sv.INTAKE_LABEL == "File in the import folder"
    assert pick.show_label is False
    data = sv.read_sources(operator=True)
    drawn = _named(sv.draw(data, "mondo", {}, {}, OPERATOR, None, "mondo-2026-11-03.obo"))
    assert drawn["add_box"] == gr.update(visible=True)
    assert drawn["pick"]["value"] == "mondo-2026-11-03.obo" and drawn["add"]["interactive"]


def test_a_file_an_older_receipt_says_was_sent_from_the_browser_reads_as_before(store):
    """**Old data stays readable** (the retirement, 2026-12-02). A file kept before the
    browser upload was retired keeps its receipt, method ``upload``: the store reads it as
    before (`source_store.METHODS` keeps the method, so the receipt is never "cannot be
    read" and the file never "not usable"), the file is ready to build, and its Acquired
    cell keeps the words it had, "From this computer". Nothing writes such a receipt now."""
    root = store["root"]
    data = (FIXTURES / "genes_to_phenotype.txt").read_bytes()
    sha = _publish(root, "genes_to_phenotype", data, method="upload", locator="my genes.txt")
    [entry] = [e for e in source_store.list_store(root) if e.role == "genes_to_phenotype"]
    assert entry.sha256 == sha and entry.buildable and not entry.problem, entry
    assert [receipt.method for receipt in entry.receipts] == ["upload"]
    data = sv.read_sources(operator=True)
    row = _text(_row(sv.roles_table_html(data, None, {}, {}, ticks_on=True), "genes_to_phenotype"))
    assert row.startswith("Gene annotations") and "1 file" in row and "not usable" not in row
    details = _text(sv.details_html(data, "genes_to_phenotype", {}, True))
    assert "From this computer" in details and "cannot be read" not in details, details


# --------------------------------------------------------------------------- releases (K01 commit 5)
# KG K01 commit 5 (BACKLOG 123, 2026-12-21; the K01-K03 design, D1.7, D1.12, P2-3, P2-13, P3-11).
P_URL = "https://purl.obolibrary.org/obo"


def _keep(root: Path, role: str, data: bytes, *, version=None, at="2026-12-21T07:40:00Z",
          job="sources-20261221-074000-d4d4d4", method="download", locator=None, form=None,
          facts=True, **release) -> str:
    """A kept file and its receipt as K01's acquisition writes one (`facts`: the five release
    facts; False, a receipt written before K01, the 13 fields alone)."""
    sha = hashlib.sha256(data).hexdigest()
    staged = root / f".stage-{role}-{sha[:8]}-{job[-6:]}"
    staged.write_bytes(data)
    written = ({"release": None, "release_basis": None, "release_request": None, "product": None,
                "release_rule": "release-of/1", **release} if facts else {})
    receipt = source_store.Receipt(
        role=role, sha256=sha, size_bytes=len(data),
        filename=source_store.canonical_name(role, form or ("obo" if role in ("hpo", "mondo") else None)),
        declared_version=version, verification="buildable", method=method,
        locator=locator or f"{P_URL}/x", resolved=(), counts={"rows": 3}, acquired_at=at, job_id=job,
        **written)
    source_store.publish(root, role, staged, receipt)
    return sha


@pytest.fixture
def releases(tmp_path, monkeypatch):
    """A store whose files record releases (K01) beside one written before K01: HPO's hp.obo of
    2026-09-01 (downloaded), another hp.obo of 2026-09-01 with other bytes (from the import
    folder), an hp.owl of 2026-09-01 and an hp.obo of 2026-06-01; MONDO kept before K01 (its
    release read now); phenotype.hpoa got before K01 and again by K01 (one file, two receipts);
    the gene file got by two release Gets as two releases (the same bytes: its receipts
    disagree)."""
    root = tmp_path / "sources"
    root.mkdir()
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(root))
    monkeypatch.setenv("SHEPHERD_INTAKE_DIR", str(tmp_path / "intake"))
    (tmp_path / "intake").mkdir()
    hp = (FIXTURES / "hp.obo").read_bytes()
    shas = {
        "june": _keep(root, "hpo", hp.replace(b"2026-09-01", b"2026-06-01"),
                      version="hp/releases/2026-06-01", at="2026-12-10T08:00:00Z",
                      job="sources-20261210-080000-a1a1a1", release="2026-06-01",
                      release_basis="declared", release_request="2026-06-01", product="hp.obo"),
        "owl": _keep(root, "hpo", hp + b"! owl\n", version="hp/releases/2026-09-01", form="owl",
                     at="2026-12-19T08:00:00Z", job="sources-20261219-080000-b2b2b2",
                     release="2026-09-01", release_basis="declared", product="hp.owl"),
        "other": _keep(root, "hpo", hp + b"! other bytes\n", version="hp/releases/2026-09-01",
                       method="server_file", locator="hp.obo", at="2026-12-20T08:00:00Z",
                       job="sources-20261220-080000-c3c3c3", release="2026-09-01",
                       release_basis="declared", product="hp.obo"),
        "hp": _keep(root, "hpo", hp, version="hp/releases/2026-09-01", release="2026-09-01",
                    release_basis="declared", product="hp.obo"),
        "mondo": _keep(root, "mondo", (FIXTURES / "mondo.obo").read_bytes(), facts=False,
                       version=f"{P_URL}/mondo/releases/2026-11-03/mondo.owl"),
    }
    hpoa = (FIXTURES / "phenotype.hpoa").read_bytes()
    shas["hpoa"] = _keep(root, "phenotype_hpoa", hpoa, version="2026-09-02", facts=False,
                         at="2026-11-29T07:45:00Z", job="sources-20261129-074500-f6f6f6")
    _keep(root, "phenotype_hpoa", hpoa, version="2026-09-02", at="2026-12-21T07:41:00Z",
          job="sources-20261221-074100-a7a7a7", release="2026-09-01", release_basis="declared",
          product="phenotype.hpoa")
    genes = (FIXTURES / "genes_to_phenotype.txt").read_bytes()
    shas["genes"] = _keep(root, "genes_to_phenotype", genes, at="2026-12-20T07:42:00Z",
                          job="sources-20261220-074200-b8b8b8", release="2026-06-01",
                          release_basis="requested", release_request="2026-06-01",
                          product="genes_to_phenotype.txt")
    _keep(root, "genes_to_phenotype", genes, at="2026-12-21T07:42:00Z",
          job="sources-20261221-074200-b9b9b9", release="2026-09-01", release_basis="requested",
          release_request="2026-09-01", product="genes_to_phenotype.txt")
    _no_job(monkeypatch)
    return {"root": root, "shas": shas}


def _version(html: str, role: str) -> str:
    return _text(re.findall(r"<td[^>]*>(.*?)</td>", _row(html, role), re.S)[-1])


def _file_rows(details: str) -> dict:
    """Each file's row and the row under it (its marks and its Details ›), by its 12 hex."""
    body = re.search(r'<table class="shep-tbl shep-ds-files"[^>]*>.*?<tbody>(.*?)</tbody>', details,
                     re.S).group(1)
    rows = re.findall(r"<tr[^>]*>.*?</tr>", body, re.S)
    out = {}
    for row, after in zip(rows, rows[1:] + [""], strict=True):
        if "shep-ds-morerow" in row:
            continue
        digest = re.search(r'<code class="shep-fpv"[^>]*>([0-9a-f]{12})</code>', row).group(1)
        out[digest] = (row, after if "shep-ds-morerow" in after else "")
    return out


def _said(html: str) -> str:
    """The words drawn, as a reader reads them (`_text`, with no space left before a stop or a
    comma that closes a code)."""
    import html as markup

    return markup.unescape(re.sub(r" ([,.;])", r"\1", _text(html)))


def _marks(after: str) -> list:
    return [_said(m) for m in re.findall(r'<div class="shep-ds-mark">(.*?)</div>', after, re.S)]


def _release_row(after: str) -> str:
    found = re.search(r'<dt class="shep-k">Release</dt>\s*<dd[^>]*>(.*?)</dd>', after, re.S)
    return _text(found.group(1)) if found else ""


def test_a_roles_version_is_its_newest_ready_files_release_and_one_more_for_another(releases):
    """D1.7, D1.12: the newest ready file's release, recorded, else read now ("(read now)",
    weaker than declared), with "+1 more" while ready files of another release are kept; a
    release a release Get asked of a file that declares nothing says "(asked)"; two receipts
    recording different releases say "▲ Receipts disagree"; never "latest"."""
    data = sv.read_sources(operator=True)
    html = sv.roles_table_html(data, "hpo", sv.default_ticks(data), {}, ticks_on=True)
    assert _version(html, "hpo") == "2026-09-01 +1 more"
    assert _version(html, "mondo") == "2026-11-03 (read now)"
    assert _version(html, "phenotype_hpoa") == "2026-09-01"     # its HPO release, recorded
    assert _version(html, "genes_to_phenotype") == "Receipts disagree"
    assert r.status_mark("warn", sv.RECEIPTS_DISAGREE) in _row(html, "genes_to_phenotype")
    # One more release among the ready files; another file of the same release is no more.
    assert "+1 more" not in _version(sv.roles_table_html(
        {**data, "files": [f for f in data["files"] if f["sha256"] != releases["shas"]["june"]]},
        None, {}, {}, ticks_on=True), "hpo")
    # A file a release Get kept as asked reads "(asked)".
    asked = [f for f in data["files"] if f["role"] != "genes_to_phenotype"] + [
        {**f, "receipts": f["receipts"][-1:]} for f in data["files"]
        if f["role"] == "genes_to_phenotype"]
    assert _version(sv.roles_table_html({**data, "files": asked}, None, {}, {}, ticks_on=True),
                    "genes_to_phenotype") == "2026-09-01 (asked)"
    assert "latest" not in _text(html).lower()


def test_each_file_says_its_release_and_how_it_is_known_in_its_details(releases):
    """D1.7's words, in each file's Details › (its row keeps the short Version): declared,
    asked, read now, a declaration not read as a release and not known; a receipt written
    before K01 beside a K01 one reads "not recorded" (P3-11); facts this version cannot read
    read "Not readable" (D1.5); the product and the declaration as written beside them."""
    data = sv.read_sources(operator=True)
    shas = releases["shas"]
    hpo = _file_rows(sv.details_html(data, "hpo", {}, True))
    assert _release_row(hpo[shas["hp"][:12]][1]) == "2026-09-01 (declared)"
    product = '<dt class="shep-k">Product</dt><dd class="shep-v">' + r.token_html("hp.obo")
    assert product + "</dd>" in hpo[shas["hp"][:12]][1]
    assert product + " (named by its file)</dd>" in hpo[shas["other"][:12]][1]
    assert r.token_html("hp/releases/2026-09-01") in hpo[shas["hp"][:12]][1]
    mondo = _file_rows(sv.details_html(data, "mondo", {}, True))[shas["mondo"][:12]]
    assert _release_row(mondo[1]) == "2026-11-03 (read now)"
    assert "Product" not in _text(mondo[1])         # a receipt written before K01 records none
    hpoa = _file_rows(sv.details_html(data, "phenotype_hpoa", {}, True))[shas["hpoa"][:12]]
    assert _release_row(hpoa[1]) == "2026-09-01 (declared)"
    said = _text(hpoa[1])
    assert "Acquired 2 times, the same bytes" in said
    assert "2026-12-21 Downloaded: release 2026-09-01 (declared)" in said
    assert "2026-11-29 Downloaded: release not recorded" in said
    assert sv.RECEIPTS_DISAGREE not in said
    # The other bases, by what the receipts say.
    hp = next(f for f in data["files"] if f["sha256"] == shas["hp"])
    newest = hp["receipts"][-1]

    def said_of(role, **facts):
        receipt = {**newest, **facts}
        item = {**hp, "role": role, "declared_version": receipt["declared_version"],
                "receipts": [receipt]}
        return sv.release_words(sv.file_release(role, item))[0]

    assert said_of("genes_to_phenotype", release="2026-09-01", release_basis="requested",
                   release_request="2026-09-01") == "2026-09-01 (asked; the file declares nothing)"
    assert said_of("hpo", release=None, release_basis="unreadable", declared_version="v2026-09-01") \
        == "Declares v2026-09-01; not read as a release"
    assert said_of("hpo", release=None, release_basis="none", declared_version=None) == "Not known"
    assert said_of("hpo", release=None, release_basis=None, unreadable=["release", "release_basis"]) \
        == "Not readable"
    # Before K01: HPO and MONDO read now from the declared version (never written); a declaration
    # the rule does not read, as before; phenotype.hpoa's needs its head, which the listing never
    # reads (D1.12); the gene file declares nothing.
    old = {k: v for k, v in newest.items() if k not in (
        "release", "release_basis", "release_request", "product", "release_rule")}
    for role, version, words in (("hpo", "hp/releases/2026-09-01", "2026-09-01 (read now)"),
                                 ("hpo", "2026-09-01", "Declares 2026-09-01; not read as a release"),
                                 ("phenotype_hpoa", "2026-09-02", "Not recorded"),
                                 ("genes_to_phenotype", None, "Not known")):
        item = {**hp, "role": role, "declared_version": version,
                "receipts": [{**old, "declared_version": version}]}
        assert sv.release_words(sv.file_release(role, item))[0] == words, (role, version)
    # The listing reads no data file to say any of it (D1.12): every open under the store is a
    # receipt's.
    import io
    import os

    opened, real_io, real_os = [], io.open, os.open

    def io_open(name, *args, **kwargs):
        opened.append(str(name))
        return real_io(name, *args, **kwargs)

    def os_open(name, *args, **kwargs):
        opened.append(str(name))
        return real_os(name, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(io, "open", io_open)
        patch.setattr(os, "open", os_open)
        listed = sv.read_sources(operator=True)
        for role in ("hpo", "mondo", "phenotype_hpoa", "genes_to_phenotype"):
            sv.details_html(listed, role, {}, True)
            sv.roles_table_html(listed, role, {}, {}, ticks_on=True)
    under = [name for name in opened if name.startswith(str(releases["root"]))]
    assert under and all(Path(name).name.startswith("receipt-") for name in under), under


def test_the_two_marks_are_keyed_on_role_product_and_release(releases):
    """P2-13: another kept file recorded as the same product of the same release is the
    warning (other bytes say the same: KG16:80's anomaly), "(named by its file)" where its
    product is its own name; another product of the release only the neutral mark; another
    release, or a receipt that records no product (written before K01), no mark."""
    data = sv.read_sources(operator=True)
    shas = releases["shas"]
    rows = _file_rows(sv.details_html(data, "hpo", {}, True))
    d = {k: v[:12] for k, v in shas.items()}
    assert _marks(rows[d["hp"]][1]) == [
        f"Another hp.obo file says release 2026-09-01 too: {d['other']} (named by its file)",
        f"Also kept as hp.owl of this release: {d['owl']}"]
    assert r.status_mark("warn", "x").split("x")[0] in rows[d["hp"]][1]
    assert _marks(rows[d["other"]][1]) == [
        f"Another hp.obo file says release 2026-09-01 too: {d['hp']}",
        f"Also kept as hp.owl of this release: {d['owl']}"]
    assert _marks(rows[d["owl"]][1]) == [
        f"Also kept as hp.obo of this release: {d['hp']}, {d['other']} (named by its file)"]
    assert '<span class="shep-st shep-st-neutral">' in rows[d["owl"]][1]
    assert _marks(rows[d["june"]][1]) == []
    # The marks stand before the file's Details ›, in view: a warning is never folded.
    assert rows[d["hp"]][1].index("shep-ds-mark") < rows[d["hp"]][1].index("<details")
    # Before K01 no receipt records a product: no mark, whatever the release read now.
    mondo = _file_rows(sv.details_html(data, "mondo", {}, True))
    assert all(_marks(after) == [] for _row_, after in mondo.values())


def test_receipts_disagree_only_when_two_receipts_record_different_releases(releases):
    """P3-11: the gene file's two receipts record 2026-06-01 and 2026-09-01 (two release Gets
    got the same bytes): "▲ Receipts disagree", each receipt with its own release; a receipt
    with no release beside one that records it (a directory of old and new receipts) is "not
    recorded", never a disagreement, nor are two receipts that record the same release."""
    data = sv.read_sources(operator=True)
    shas = releases["shas"]
    genes = _file_rows(sv.details_html(data, "genes_to_phenotype", {}, True))[shas["genes"][:12]]
    assert _release_row(genes[1]) == "Receipts disagree: release 2026-06-01 and release 2026-09-01"
    assert r.status_mark("warn", sv.RECEIPTS_DISAGREE) in genes[0]
    assert "release 2026-09-01 (asked; the file declares nothing)" in _text(genes[1])
    assert "release 2026-06-01 (asked; the file declares nothing)" in _text(genes[1])
    hpoa = _file_rows(sv.details_html(data, "phenotype_hpoa", {}, True))[shas["hpoa"][:12]]
    assert sv.RECEIPTS_DISAGREE not in hpoa[0] + hpoa[1] and "release not recorded" in _text(hpoa[1])
    item = next(f for f in data["files"] if f["sha256"] == shas["genes"])
    same = {**item, "receipts": [item["receipts"][-1], item["receipts"][-1]]}
    assert sv.file_release("genes_to_phenotype", same)["basis"] == "requested"
    nulls = {**item, "receipts": [{**item["receipts"][0], "release": None, "release_basis": "none",
                                   "release_request": None}, item["receipts"][-1]]}
    assert sv.file_release("genes_to_phenotype", nulls)["release"] == "2026-09-01"


def test_get_a_release_sets_the_roles_choice_and_its_get_line_says_where_from_now(
        releases, monkeypatch):
    """D1.7, P2-3: Get a release… takes a release (and an address only where the configured
    source names no release address), checked by the service's rules, and makes it the role's
    part of the next Get, ticked, as Add and Check do, with "Use the configured source" back;
    the Get line says, with no network read, where it would fetch it now and whether it is
    kept already; Get sends a release item; a source changed to one naming no release address
    dims Get with that fact. Nothing is started."""
    from tests.fixtures.operator_access import operator_request

    request = operator_request(monkeypatch)
    started = []
    monkeypatch.setattr(source_acquisition, "start", lambda items: started.append(items) or
                        {"success": False, "error": "x"})
    data = sv.read_sources(operator=True)
    shas = releases["shas"]
    # The fields as typed: the format at all times; what Choose needs; the preview.
    note, choose = sv.release_state(data, "hpo", "", "", OPERATOR)
    assert sv.RELEASE_FORMAT in _text(note) and "Write the release to get first." in _text(note)
    assert choose["interactive"] is False
    note, choose = sv.release_state(data, "hpo", "2026-9-1", "", OPERATOR)
    assert "This is not a release: write it as YYYY-MM-DD." in _text(note) and not choose["interactive"]
    note, choose = sv.release_state(data, "hpo", "2026-09-01", "", OPERATOR)
    assert choose["interactive"] is True
    assert (f"HPO release 2026-09-01 from purl.obolibrary.org; kept already as {shas['hp'][:12]}."
            in _said(note))
    note, _choose = sv.release_state(data, "hpo", "2026-03-01", "", OPERATOR)
    assert "HPO release 2026-03-01 from purl.obolibrary.org." in _text(note)
    assert "kept already" not in _text(note)
    # Opened: empty, no address field for a built-in source.
    opened = sv._on_release_open(sv.VIEW, data, "hpo", OPERATOR, request)
    assert opened[0]["visible"] is True and opened[2]["visible"] is False
    assert sv._on_release_open(dsp.WORKSPACES, data, "hpo", OPERATOR, request) == [gr.update()] * 5
    # Choose: the role's part of the next Get, ticked; its fields close.
    out = sv._on_release_choose(data, "hpo", "2026-09-01", "", {}, {}, OPERATOR, None, request)
    choices, override, rest = out[0], out[1], out[2:]
    assert choices == {"hpo": {"method": "release", "release": "2026-09-01"}}
    assert override == {"hpo": True} and rest[-1]["visible"] is False
    drawn = _named(rest[:sv.DRAWN])
    assert "Chosen for the next Get: release 2026-09-01." in _text(drawn["details"])
    assert 'data-act="configured"' in drawn["details"]
    assert drawn["drawn"]["items"][0] == {"role": "hpo", "method": "release", "release": "2026-09-01"}
    assert "HPO release 2026-09-01 from purl.obolibrary.org; kept already as" in _text(drawn["note"])
    assert started == []
    assert sv._request_items(drawn["drawn"]) == [source_acquisition.RequestItem(
        role="hpo", method="release", release="2026-09-01")]
    # "Use the configured source" takes it back.

    class Back:
        _data = {"act": "configured"}

    back = sv._on_details_act(sv.VIEW, data, "hpo", override, choices, OPERATOR, {}, Back(), request)
    assert back[0] == {}
    # The configured source changed to a mirror the release table does not know: Get says so,
    # dimmed, computed from the address the Get would use now (P2-3).
    # (K01 part 2, fix round 1, F3: the page reads the service's own release template, which a
    # source the table does not know has none, never the URL it shows.)
    data["sources"]["hpo"] = {**data["sources"]["hpo"], "urls": ("https://mirror.test/hp.obo",),
                              "release_template": None}
    later = sv.plan(data, override, choices, OPERATOR)
    assert later["interactive"] is False
    assert ("Give the address of HPO release 2026-09-01: the configured source names no release "
            "address." in _text(later["line"]))
    # Where it names none, the address field is drawn and asked for, then checked by the URL rule.
    opened = sv._on_release_open(sv.VIEW, data, "hpo", OPERATOR, request)
    assert opened[2]["visible"] is True
    note, choose = sv.release_state(data, "hpo", "2026-09-01", "", OPERATOR)
    assert "Give the release's address" in _said(note) and not choose["interactive"]
    note, choose = sv.release_state(data, "hpo", "2026-09-01", "https://u:p@mirror.test/x", OPERATOR)
    assert "The address is refused" in _text(note) and "u:p" not in note and not choose["interactive"]
    given = "https://mirror.test/releases/2026-09-01/hp.obo"
    out = sv._on_release_choose(data, "hpo", "2026-09-01", given, {}, {}, OPERATOR, None, request)
    assert out[0] == {"hpo": {"method": "release", "release": "2026-09-01", "url": given}}
    drawn = _named(out[2:2 + sv.DRAWN])
    assert "Chosen for the next Get: release 2026-09-01, from the address given." in _text(
        drawn["details"])
    assert "HPO release 2026-09-01 from mirror.test; kept already as" in _text(drawn["note"])
    assert sv._request_items(drawn["drawn"])[0].url == given


def test_get_a_release_is_operator_only_dimmed_with_d8s_phrase_and_refused_in_its_handlers(
        releases):
    """The operator gate: for read-only access Get a release… is dimmed, with the lock and
    D8's visible phrase beside it ("Operator controls only"), and its handlers refuse the
    request before reading anything."""
    from tests.fixtures.operator_access import gradio_request

    data = sv.read_sources(operator=False)
    out = _named(sv.draw(data, "hpo", {}, {}, READ_ONLY, None))
    assert out["rel_box"]["visible"] is True
    assert out["rel_open"]["value"] == f"🔒 {sv.GET_RELEASE}" and out["rel_open"]["interactive"] is False
    assert "Operator controls only" in out["rel_open_note"]
    assert f'data-for="{sv.REL_OPEN_ID}"' in out["rel_open_note"]
    allowed = _named(sv.draw(data, "hpo", {}, {}, OPERATOR, None))
    assert allowed["rel_open"]["value"] == sv.GET_RELEASE and allowed["rel_open_note"] == ""
    refused = gradio_request(headers=[("x-forwarded-for", "203.0.113.7")])
    assert sv._on_release_open(sv.VIEW, data, "hpo", OPERATOR, refused) == [gr.update()] * 5
    out = sv._on_release_choose(data, "hpo", "2026-09-01", "", {}, {}, OPERATOR, None, refused)
    assert all(u == gr.update() for u in out)


def test_release_words_are_escaped_and_release_words_read_todays_forms_as_before(releases):
    """Every value a receipt or the reader gives is escaped (a test feeds <img src=x
    onerror=…> and sees literal text); `renderers.release_words` reads today's forms as
    before."""
    data = sv.read_sources(operator=True)
    bad = "<img src=x onerror=alert(1)>"
    for item in data["files"]:
        for receipt in item["receipts"]:
            if receipt.get("product"):
                receipt["product"] = bad
            receipt["declared_version"] = bad
    item = next(f for f in data["files"] if f["role"] == "hpo")
    item["receipts"][-1].update(release=None, release_basis="unreadable")
    page = "".join(sv.details_html(data, role, {}, True) for role in
                   ("hpo", "mondo", "phenotype_hpoa", "genes_to_phenotype"))
    page += sv.roles_table_html(data, None, {}, {}, ticks_on=True)
    page += sv.release_state(data, "hpo", bad, bad, OPERATOR)[0]
    page += sv.details_html(data, "hpo", {"hpo": {"method": "release", "release": bad}}, True)
    assert "<img" not in page and "&lt;img src=x onerror=alert(1)&gt;" in page
    # Today's forms.
    for version, words in (("hp/releases/2026-09-01", "2026-09-01"), ("releases/2026-11-03", "2026-11-03"),
                           ("2026-09-02", "2026-09-02"), ("v2026-09-01", "v2026-09-01"), (None, "")):
        assert r.release_words(version) == words


def test_a_store_with_no_release_facts_reads_its_versions_as_before(store):
    """The `store` fixture's receipts record no release and declare bare dates, which the
    release rule does not read as releases: the list's Version cells and the files' are
    exactly today's (`renderers.source_version_html`). *K01 part 2, fix round 4 (the fourth
    probe's D; BACKLOG 123, 2026-12-21): such a declaration is said as one, "Declares 2026-09-01"
    (`sources_view.declared_html`, D1.7's row words in their shortest form, whole in its title),
    never as a release under an ⓘ that says the release; no mark and no "(read now)" as before.*"""
    data = sv.read_sources(operator=True)
    html = sv.roles_table_html(data, None, {}, {}, ticks_on=True)
    for role, version in (("hpo", "2026-09-01"), ("mondo", "2026-11-03"),
                          ("phenotype_hpoa", "2026-09-02")):
        cell = re.findall(r"<td[^>]*>(.*?)</td>", _row(html, role), re.S)[-1]
        assert cell == sv.declared_html(version), role
        assert _text(cell) == f"Declares {version}", role
        assert f'title="Declares {version}; not read as a release"' in cell, role
        files = sv.files_table_html(data, role, {}, True)
        assert f'<td class="shep-nowrap">{sv.declared_html(version)}</td>' in files, role
        assert "shep-ds-mark" not in files and "(read now)" not in files
    assert r.NO_VALUE in _row(html, "genes_to_phenotype")


def test_a_failed_release_item_says_its_own_step_once(store, monkeypatch):
    """K probe 2's R4: a release item's reason carries its own next step where its one address
    answered, so its failure adds no generic step ("Retry, change the source, …"): a Retry asks
    the recorded address again, and a changed source would not move it."""
    # The step its reason ends with is held apart too, as `acquire` writes it since K01 part 2's
    # fix round 1 (F4, 2026-12-21; a reason with no step of its own takes the generic ones).
    job = _job("failed", items=(("hpo", "release"),), ended="2026-11-29T07:47:00Z", progress={
        "items": {"hpo": {"level": "none", "reason": "Nothing was received: the address answered "
                          "HTTP 404. Give the address of release 2026-09-01.",
                          "steps": ["Give the address of release 2026-09-01."]}}})
    job["inputs"]["items"][0].update(release="2026-09-01", urls=[f"{P_URL}/hp/releases/2026-09-01/hp.obo"],
                                     address="configured", retry_of=None)
    _no_job(monkeypatch, job)
    data = sv.read_sources(operator=True)
    said = _text(sv.failure_html(data, "hpo"))
    lead = said.split(r.DETAILS_WORD)[0]       # the whole reason is under Details › Why too
    assert lead.count("Give the address of release 2026-09-01.") == 1
    assert sv.NEXT_AFTER_FAILURE not in said
    drawn = sv.plan(data, {}, {}, OPERATOR)
    assert drawn["act"] == "retry" and drawn["label"] == "Retry HPO"
    assert "Download ended: 1 of 1 file not kept." in _text(sv.job_line_html(job))


def test_a_failed_release_item_whose_reason_has_no_step_says_the_generic_ways_forward(
        store, monkeypatch):
    """**K01 part 2, fix round 1 (F4; BACKLOG 123, 2026-12-21)**: a release item's reason ends
    with its own next step only where its one address answered, and then its progress item
    holds that step (``steps``, `acquire`); a release item that is not kept for any other cause
    (nothing listening, a destination refused, a file that is not its role, a store that
    refused the write) says the generic ways forward, as a url item in the same state does: a
    refused state says its next step (the skill's §9). At 50987eb9 a release item added none,
    whatever its reason."""
    refused_host = ("Nothing was received: the address or a redirect is refused: only public "
                    "addresses and hosts an administrator allowed are fetched.")
    for reason in ("Nothing was received: the transfer failed.", refused_host):
        for choice in ("release", "url"):
            job = _job("failed", items=(("mondo", choice),), ended="2026-11-29T07:47:00Z",
                       progress={"items": {"mondo": {"level": "none", "reason": reason}}})
            if choice == "release":
                job["inputs"]["items"][0].update(
                    release="2026-11-03", urls=[f"{P_URL}/mondo/releases/2026-11-03/mondo.obo"],
                    address="configured", retry_of=None)
            _no_job(monkeypatch, job)
            data = sv.read_sources(operator=True)
            lead = _text(sv.failure_html(data, "mondo")).split(r.DETAILS_WORD)[0].strip()
            # K01 part 2, fix round 2 (P3-3, 2026-12-21): a release item's generic ways forward
            # name what changes its next fetch; its Retry asks the recorded address again.
            if choice == "release":
                assert "change the source" not in lead and "Get a release…" in lead, lead
            ways = sv.NEXT_AFTER_RELEASE_FAILURE if choice == "release" else sv.NEXT_AFTER_FAILURE
            assert lead == f"✕ Not kept. {reason} {ways}", (choice, lead)


def test_get_a_release_judges_its_one_address_by_the_downloads_destination_rule(
        store, monkeypatch, tmp_path):
    """**K01 part 2, fix round 1 (F2; BACKLOG 123, 2026-12-21)**: Get a release…'s address is
    judged as every other address the page takes (BACKLOG 83: the download's own destination
    rule, `data_locations.judge_source_urls`, with no lookup and the server's allowed hosts): a
    loopback or private address the configuration does not allow is said in Change source…'s
    words, "Will not be fetched: 127.0.0.1 is not a public address, and the server's
    configuration does not allow it.", with no preview of a fetch, and Choose is dimmed; Get of
    such a release item, chosen while the host was allowed, is dimmed beside the same words. A
    name is never looked up; an allowed host is previewed as before. At 50987eb9 the preview
    read "MONDO release 2026-11-03 from 127.0.0.1; …" and Choose and Get were usable: the
    Get's child then refused the address."""
    import socket

    from src.ontology import settings as settings_module

    def refuse(*args, **kwargs):
        raise AssertionError(f"a lookup was made: {args}")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    config = tmp_path / "deployment.yaml"
    mirror = "ontology:\n  sources:\n    mondo:\n      - https://mirror.example/mondo.obo\n"
    config.write_text(mirror)
    monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", config)
    data = sv.read_sources(operator=True)
    assert sv.needs_address(data, "mondo")
    for given, host in (("http://127.0.0.1:18931/mondo/releases/2026-11-03/mondo.obo", "127.0.0.1"),
                        ("https://10.0.0.5/mondo/releases/2026-11-03/mondo.obo", "10.0.0.5")):
        note, choose = sv.release_state(data, "mondo", "2026-11-03", given, OPERATOR)
        said = _said(note)
        assert (f"✕ Will not be fetched: {host} is not a public address, and the server's "
                "configuration does not allow it.") in said, said
        assert f"from {host}" not in said and "kept already" not in said
        assert choose["interactive"] is False
        assert f'data-for="{sv.REL_CHOOSE_ID}"' in note
    # A name is judged when it is fetched: previewed, never looked up.
    named = "https://mirror.example/mondo/releases/2026-11-03/mondo.obo"
    note, choose = sv.release_state(data, "mondo", "2026-11-03", named, OPERATOR)
    assert "MONDO release 2026-11-03 from mirror.example" in _text(note) and choose["interactive"]
    # Chosen while 127.0.0.1 was allowed, the host no longer allowed at the next drawing: Get is
    # dimmed beside the same words, never a preview of a fetch.
    loop = "http://127.0.0.1:18931/mondo/releases/2026-11-03/mondo.obo"
    config.write_text(mirror + "  allowed_hosts:\n    - 127.0.0.1\n")
    allowed = sv.read_sources(operator=True)
    note, choose = sv.release_state(allowed, "mondo", "2026-11-03", loop, OPERATOR)
    assert "MONDO release 2026-11-03 from 127.0.0.1" in _text(note) and choose["interactive"]
    choices = {"mondo": {"method": "release", "release": "2026-11-03", "url": loop}}
    assert sv.plan(allowed, {"mondo": True}, choices, OPERATOR)["interactive"] is True
    config.write_text(mirror)
    later = sv.plan(sv.read_sources(operator=True), {"mondo": True}, choices, OPERATOR)
    assert later["interactive"] is False
    assert ("Will not be fetched: 127.0.0.1 is not a public address, and the server's "
            "configuration does not allow it.") in _said(later["line"])
    assert f'data-for="{sv.GET_ID}"' in later["line"] and "from 127.0.0.1" not in _text(later["line"])


def test_get_a_release_of_a_role_whose_configured_source_is_refused_says_what_the_service_says(
        store, monkeypatch, tmp_path):
    """**K01 part 2, fix round 1 (F3; BACKLOG 123, 2026-12-21)**: the address a release Get would
    use is the service's own (`source_acquisition._release_item`: the release table on the
    configured URL as the settings hold it), never one templated from the copy the page shows,
    which loses a refused URL's credentials. A configured HPO URL with a user name and password
    (refused) names no release address to the service, so the page asks for the release's
    address too, and Get without one is dimmed with the service's own words; with an address
    given, both take it. Nothing secret is drawn. At 50987eb9 the preview read "HPO release
    2026-09-01 from purl.obolibrary.org; kept already as …" and Get was usable, while the
    service refused "The configured HPO source names no release address. Give the release's
    address."."""
    from src.ontology import settings as settings_module

    config = tmp_path / "deployment.yaml"
    config.write_text("ontology:\n  sources:\n    hpo:\n"
                      "      - https://user:secret@purl.obolibrary.org/obo/hp.obo\n")
    monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", config)
    data = sv.read_sources(operator=True)
    assert data["sources"]["hpo"]["problem"], "the role's problem says its source is refused"
    # The service, as Get would ask it.
    with pytest.raises(source_acquisition.AcquisitionRefused) as caught:
        source_acquisition._plan([source_acquisition.RequestItem("hpo", "release", release="2026-09-01")],
                                 job_id="sources-1")
    assert "names no release address. Give the release's address." in str(caught.value)
    # The page: the same verdict, in the same words.
    assert sv.needs_address(data, "hpo") is True
    note, choose = sv.release_state(data, "hpo", "2026-09-01", "", OPERATOR)
    assert "Give the release's address: the configured source names no release address." in _said(note)
    assert choose["interactive"] is False and "purl.obolibrary.org" not in _text(note)
    chosen = {"hpo": {"method": "release", "release": "2026-09-01"}}
    drawn = sv.plan(data, {"hpo": True}, chosen, OPERATOR)
    assert drawn["interactive"] is False
    assert ("Give the address of HPO release 2026-09-01: the configured source names no release "
            "address.") in _text(drawn["line"])
    # An address given: the page previews it and the service plans it.
    given = "https://mirror.example/hp/releases/2026-09-01/hp.obo"
    note, choose = sv.release_state(data, "hpo", "2026-09-01", given, OPERATOR)
    assert "HPO release 2026-09-01 from mirror.example." in _text(note) and choose["interactive"]
    plan = source_acquisition._plan([source_acquisition.RequestItem(
        "hpo", "release", url=given, release="2026-09-01")], job_id="sources-2")
    assert plan.inputs["items"][0]["urls"] == [given]
    everything = note + drawn["line"] + "".join(map(str, sv.draw(data, "hpo", {"hpo": True}, chosen,
                                                                 OPERATOR, None)))
    assert "secret" not in everything and "user:" not in everything
    # Settings that cannot be read refuse every Get of a source, an address given or not: the
    # service at its plan, and the page dims Get for a release item as for a configured one.
    config.write_text("ontology: [\n")
    unread = sv.read_sources(operator=True)
    with pytest.raises(source_acquisition.AcquisitionRefused) as caught:
        source_acquisition._plan([source_acquisition.RequestItem(
            "hpo", "release", url=given, release="2026-09-01")], job_id="sources-3")
    assert "The source settings cannot be read" in str(caught.value)
    given_choice = {"hpo": {"method": "release", "release": "2026-09-01", "url": given}}
    dimmed = sv.plan(unread, {"hpo": True}, given_choice, OPERATOR)
    assert dimmed["interactive"] is False
    # K01 part 2, fix round 2 (P3-2, 2026-12-21): said by the unread configuration's own line,
    # never "Change the source of HPO first.", which cannot make it readable.
    assert "Change the source" not in _said(dimmed["line"]), dimmed["line"]
    assert _said(dimmed["line"]) == f"○ {sv.SETTINGS_UNREAD} {sv.SETTINGS_UNREAD_WHY}"


# ---------------------------------------------------------------------------
# K01 part 2, fix round 2 (BACKLOG 123, 2026-12-21): F6, F9, P3-2, P3-3, P3-4
# ---------------------------------------------------------------------------
def test_more_releases_counts_a_ready_file_whose_receipts_disagree(releases):
    """**F6**: a role's Version says "+N more" while ready files of another release are kept; a
    ready file whose receipts disagree (two release Gets recorded two releases for its bytes) is
    such a file, one more, whichever of its releases it is. At ba21901c it was left out (its
    release is not one), so the row read "2026-09-01 (asked)" with nothing after it while the
    file of releases 2026-06-01 and 2026-08-01 was ready (the UI probe's F6)."""
    data = sv.read_sources(operator=True)
    [genes] = [f for f in data["files"] if f["role"] == "genes_to_phenotype"]
    asked = {**genes, "sha256": "e" * 64, "receipts": genes["receipts"][-1:]}
    torn = {**genes, "receipts": [{**genes["receipts"][0], "release": "2026-06-01"},
                                  {**genes["receipts"][-1], "acquired_at": "2026-12-01T00:00:00Z",
                                   "release": "2026-08-01", "release_request": "2026-08-01"}]}
    files = [f for f in data["files"] if f["role"] != "genes_to_phenotype"] + [asked, torn]
    html = sv.roles_table_html({**data, "files": files}, None, {}, {}, ticks_on=True)
    assert sv.file_release("genes_to_phenotype", torn)["basis"] == "disagree"
    assert _version(html, "genes_to_phenotype") == "2026-09-01 (asked) +1 more"


def test_a_retry_of_a_release_item_says_it_fetches_from_the_address_its_get_recorded(
        store, monkeypatch):
    """**F9**: a Retry gets a release item again from the address its record holds, never the
    source in effect (D1.6); the service's answer names it (``release_addresses``), and the line
    beside Get now says so, by its host as the Get line does: "MONDO is fetched again from the
    address its Get recorded, on mirror.example, whatever its source is now." At ba21901c the
    page dropped the answer's addresses and said nothing (the UI probe's F9)."""
    from tests.fixtures.operator_access import operator_request

    recorded = "https://mirror.example/mondo/releases/2026-11-03/mondo.obo"
    monkeypatch.setattr(source_acquisition, "retry", lambda job_id: {
        "success": True, "job_id": OTHER_JOB, "status": "running", "error": None,
        "release_addresses": {"mondo": recorded}})
    job = _job("failed", items=(("mondo", "release"),),
               progress={"items": {"mondo": {"level": "none", "reason": "x"}}})
    job["inputs"]["items"][0].update(release="2026-11-03", urls=[recorded], address="configured",
                                     retry_of=None)
    _no_job(monkeypatch, job)
    data = sv.read_sources(operator=True)
    drawn = sv.plan(data, {}, {}, OPERATOR)
    assert drawn["act"] == "retry"
    spent, said = sv._on_get(drawn, data, operator_request(monkeypatch))
    assert spent == [] and said == {"kind": "neutral", "words": (
        "MONDO is fetched again from the address its Get recorded, on mirror.example, whatever "
        "its source is now.")}
    assert _said(sv.foot_note_html(drawn, data, said)).startswith("○ MONDO is fetched again")


def test_get_while_the_configuration_cannot_be_read_says_the_step_that_applies(
        store, monkeypatch, tmp_path):
    """**P3-2**: while the deployment configuration cannot be read, every Get is refused at the
    service's plan, a release item with its own address among them, and the page dims Get beside
    the line that applies: the configuration cannot be read, and the read's class's step for the
    administrator (`system_refusals.NEXT_STEP`), never "Change the source of MONDO first.", which
    cannot make the file readable; a configured item alike. At ba21901c the line said "○ Change
    the source of MONDO first." (the second probe's P3-2)."""
    from src.config import system_refusals
    from src.ontology import settings as settings_module

    config = tmp_path / "deployment.yaml"
    config.write_text("ontology:\n  sources:\n    mondo:\n      - https://mirror.example/mondo.obo\n")
    monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", config)
    real = Path.read_text

    def refused(path, *args, **kwargs):
        if Path(path) == config:
            raise PermissionError(13, "SYSTEM_TEXT_P32", str(path))
        return real(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", refused)
    real_open = Path.open

    def refused_open(path, *args, **kwargs):
        if Path(path) == config:
            raise PermissionError(13, "SYSTEM_TEXT_P32", str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", refused_open)
    data = sv.read_sources(operator=True)
    assert data["sources"]["mondo"]["readable"] is False, data["sources"]["mondo"]
    step = system_refusals.NEXT_STEP[system_refusals.PERMISSION]
    own = {"mondo": {"method": "release", "release": "2026-11-03",
                     "url": "https://mirror.example/mondo/releases/2026-11-03/mondo.obo"}}
    for choices in (own, {}):
        drawn = sv.plan(data, {"mondo": True}, choices, OPERATOR)
        assert drawn["interactive"] is False
        assert "Change the source" not in drawn["line"] and "SYSTEM_TEXT_P32" not in drawn["line"]
        assert _said(drawn["line"]).endswith(step), drawn["line"]
        assert _said(drawn["line"]) == f"○ {sv.SETTINGS_UNREAD} {step}", drawn["line"]
        assert f'data-for="{sv.GET_ID}"' in drawn["line"]


def test_a_refused_address_with_a_long_unbroken_path_is_drawn_as_one_unit_that_wraps(
        store, monkeypatch, tmp_path):
    """**P3-4**: a refused release address is named in its refusal's words; the address there is
    an identifier, drawn as one unit (`renderers.ident_html`: a literal token that wraps at its
    own separators and, as the last resort, anywhere inside its box), closed by the punctuation
    after it, never plain text that runs past the Selected source panel (10,724 px sideways for a
    1,500-character path); Change source…'s line refusals draw the same words the same way, and
    an address too long for the rule (its first 80 characters) too. At ba21901c the words were
    plain text (the second probe's P3-4)."""
    from src.ontology import settings as settings_module

    config = tmp_path / "deployment.yaml"
    config.write_text("ontology:\n  sources:\n    mondo:\n      - https://mirror.example/mondo.obo\n")
    monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", config)
    data = sv.read_sources(operator=True)
    long_path = "https://mirror.example/" + "a" * 1500 + "/mondo.obo"
    note, choose = sv.release_state(data, "mondo", "2026-11-03", long_path + "?x=1", OPERATOR)
    unit = r.ident_html(long_path)
    assert str(unit)[:-len("</span>")] in note, note[:400]
    assert choose["interactive"] is False
    import html as markup

    words = markup.unescape(re.sub(r"<[^>]+>", "", note)).replace("\xa0", " ")
    assert f"✕ The address is refused: {long_path} carries a query." in words, words[:300]
    lines = sv.urls_check_html(long_path + "?x=1\n" + "https://m.example/" + "b" * 2100)
    assert str(unit)[:-len("</span>")] in lines
    assert str(r.ident_html("https://m.example/" + "b" * 62))[:-len("</span>")] in lines
    for html in (note, lines):
        plain = re.sub(r"<code[^>]*>.*?</code>", "", html, flags=re.S)
        assert "a" * 100 not in plain and "b" * 60 not in plain, "no long run outside a token"
