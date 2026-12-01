"""
The browser receiver: POST /api/v1/uploads/{kind} and what uses a sent file.
============================================================================
`src/api/routes/uploads.py` and `src/api/services/uploads.py` (the Datasets round,
INTERFACE_SPEC §2.3, §5.5 A04, A06). What is pinned here:

- **A06, every check before the body**: through the real application in a fresh
  interpreter (the `test_dashboard_mount.py` pattern), a read-only request, a kind
  or a name refused, an over-limit length, a missing length and an unset folder each
  get their status with ``receive()`` never called; the same requests against a
  variant that reads the body first (a receiver that reads, then checks, and the
  route's D8 asked after it) are seen calling it, so the measurement catches it;
- **A06, a stopped transfer**: more bytes than the length said, the browser leaving
  mid-body, a full disk and a stalled sender each remove only that upload's own file;
  another upload's and the user's files stay;
- **A06, two uploads of one name**: two ids, two digests, neither file overwritten;
  the user's file name names nothing on the server but a case file's leaf;
- **A06, an Apply crossing an upload**: an Apply of the source files folder waits
  while a file streams into it, saying so; a folder applied after the bytes arrived
  makes Get refuse the sent file with the receiver's words, and discards it;
- **A04**: one set of bytes sent through the real route, downloaded from the HTTP
  fixture and copied from the server's import folder: one store entry, one digest,
  three receipts;
- **the sweep**: only this receiver's own entries older than a day, never one being
  received, a job's staging or another file; a sent file taken into a job's staging
  by a hard link keeps its bytes when the sweep removes its first name.

Module: tests/unit/test_uploads_route.py
"""
from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from src.api.services import uploads
from src.config import server_settings
from tests.fixtures.uploads import request_for, send

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests" / "fixtures" / "sources"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tree(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.read_bytes() if p.is_file() else None)
            for p in sorted(root.rglob("*"))}


@pytest.fixture(autouse=True)
def _forget_uploads():
    """Each test starts and ends with a receiver that holds nothing."""
    uploads._open.clear()
    uploads._sent.clear()
    yield
    uploads._open.clear()
    uploads._sent.clear()


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """A source files folder and a results registry in effect, each holding a file of
    the user's own."""
    sources, registry = tmp_path / "sources", tmp_path / "registry"
    for folder in (sources, registry):
        folder.mkdir()
        (folder / "mine.txt").write_text("the user's own file")
    monkeypatch.setenv(server_settings.ENV_SOURCES_DIR, str(sources))
    monkeypatch.setenv(server_settings.ENV_REGISTRY, str(registry))
    return {"hpo": sources, "cases": registry}


# --------------------------------------------------------------------------- A06: before the body
PROBE = r'''
import json, os, sys

import src.api.main as main          # the service's own import order
from fastapi.testclient import TestClient
from src.api import operator_access
from src.api.services import uploads

receive_calls = []


async def counted(scope, receive, send):
    """The whole service, with each request's receive() calls counted."""
    calls = [0]

    async def counting_receive():
        calls[0] += 1
        return await receive()

    receive_calls.append(calls)
    await main.app(scope, counting_receive, send)


def body_first():
    """The variant the checks must catch: a receiver that reads the body, then checks,
    and the route's D8 asked after the body too."""
    real = uploads.receive_upload

    async def reads_first(request, kind, name):
        await request.body()
        await operator_access.require_operator_access(request)
        return await real(request, kind, name)

    uploads.receive_upload = reads_first
    for route in main.app.routes:
        if getattr(route, "path", "") == "/api/v1/uploads/{kind}":
            route.dependant.dependencies.clear()


def tree(*roots):
    return sorted(str(p) for r in roots for p in __import__("pathlib").Path(r).rglob("*"))


def run(tag):
    cases = {
        "read_only": ("http://testserver", "cases", "c.json", b"{}", {}),
        "kind": ("http://127.0.0.1", "nope", "c.json", b"{}", {}),
        "name": ("http://127.0.0.1", "cases", "../c.json", b"{}", {}),
        "over_limit": ("http://127.0.0.1", "cases", "c.json", b"{}",
                       {"content-length": str(uploads.UPLOAD_LIMITS["cases"] + 1)}),
        "no_length": ("http://127.0.0.1", "cases", "c.json", iter([b"{", b"}"]), {}),
        "unset_root": ("http://127.0.0.1", "hpo", "hp.obo", b"format-version: 1.2\n", {}),
        "ok": ("http://127.0.0.1", "cases", "c.json", b'{"format": "x"}', {}),
    }
    seen = {}
    for name, (base, kind, filename, body, headers) in cases.items():
        before = tree(os.environ["SHEPHERD_REGISTRY"])
        with TestClient(counted, base_url=base) as client:
            r = client.post(f"/api/v1/uploads/{kind}", params={"name": filename}, content=body,
                            headers={"content-type": "application/octet-stream", **headers})
        seen[name] = {"status": r.status_code, "body": r.json(),
                      "receive_calls": receive_calls[-1][0],
                      "connection": r.headers.get("connection"),
                      "written": sorted(set(tree(os.environ["SHEPHERD_REGISTRY"])) - set(before))}
    return seen


result = {"real": run("real")}
body_first()
result["body_first"] = run("body_first")
print("PROBE_RESULT " + json.dumps(result))
'''


@pytest.fixture(scope="module")
def probed(tmp_path_factory):
    """The real application's answers, then the body-first variant's, in a fresh
    interpreter: an M1 deployment with a registry and no source files folder."""
    root = tmp_path_factory.mktemp("uploads-route")
    registry = root / "registry"
    registry.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("SHEPHERD_")}
    env.update({"PYTHONPATH": str(REPO), "SHEPHERD_DEPLOYMENT_MODE": "M1",
                "SHEPHERD_REGISTRY": str(registry),
                "SHEPHERD_SETTINGS_FILE": str(root / "settings" / "deployment.json")})
    for name in ("TMPDIR", "GRADIO_TEMP_DIR"):
        (root / name).mkdir()
        env[name] = str(root / name)
    done = subprocess.run([sys.executable, "-c", PROBE], cwd=REPO, env=env, capture_output=True,
                          text=True, timeout=600)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("PROBE_RESULT ")]
    assert done.returncode == 0 and lines, done.stderr[-4000:]
    return json.loads(lines[-1][len("PROBE_RESULT "):])


REFUSED = {"read_only": 403, "kind": 400, "name": 400, "over_limit": 413, "no_length": 411,
           "unset_root": 409}


def test_every_check_answers_before_the_body_is_read(probed):
    """A06: D8, the kind, the name, the length and the folder are each refused with their
    status, with ``receive()`` never called and nothing written; a refusal says its reason
    and closes the connection, since its body was not read."""
    real = probed["real"]
    for case, status in REFUSED.items():
        seen = real[case]
        assert seen["status"] == status, (case, seen)
        assert seen["receive_calls"] == 0, (case, seen)
        assert seen["written"] == [], (case, seen)
        assert seen["body"]["status_code"] == status, (case, seen)
        assert isinstance(seen["body"]["error"], str) and seen["body"]["error"], (case, seen)
        # D8's 403 too (B-R3, 2026-11-29: it kept the connection, and the server read on).
        assert seen["connection"] == "close", (case, seen)
    assert real["read_only"]["body"]["error"].startswith("Refused: This request did not arrive "
                                                         "on this machine.")
    assert "not a plain file name" in real["name"]["body"]["error"]
    assert "Content-Length" in real["no_length"]["body"]["error"]
    assert "source files folder" in real["unset_root"]["body"]["error"].lower()
    ok = real["ok"]
    assert ok["status"] == 201 and ok["receive_calls"] > 0, ok
    assert set(ok["body"]) == {"upload_id", "kind", "name", "size_bytes", "sha256"}
    assert ok["body"]["sha256"] == _sha(b'{"format": "x"}') and ok["body"]["name"] == "c.json"
    assert [Path(p).name for p in ok["written"]] == [".incoming", ok["body"]["upload_id"], "c.json"]


def test_the_check_sees_a_variant_that_reads_the_body_first(probed):
    """A06's guard is shown failing against a deliberately broken variant: the same
    requests, with the body read before the checks (and D8 after it), call ``receive()``,
    so `test_every_check_answers_before_the_body_is_read` would fail on it. The refusals
    still come, which is why counting the reads is the check."""
    variant = probed["body_first"]
    for case, status in REFUSED.items():
        assert variant[case]["status"] == status, (case, variant[case])
        assert variant[case]["receive_calls"] > 0, (case, variant[case])


# --------------------------------------------------------------------------- A06: stopped transfers
def _refused(kind, request, name="sent.bin"):
    with pytest.raises(uploads.UploadRefused) as refused:
        asyncio.run(uploads.receive_upload(request, kind, name))
    return refused.value


class _FullDisk(uploads.DigestingFile):
    """A disk that fills on the second chunk."""

    def __init__(self, handle):
        super().__init__(handle)
        self.chunks = 0

    def write(self, data):
        self.chunks += 1
        if self.chunks > 1:
            raise OSError(errno.ENOSPC, "No space left on device")
        return super().write(data)


@pytest.mark.parametrize("kind", ["hpo", "cases"])
@pytest.mark.parametrize("how, status", [("more", 413), ("left", 400), ("full", 507),
                                         ("stalled", 408)])
def test_a_stopped_transfer_removes_only_its_own_file(folders, monkeypatch, kind, how, status):
    """A06: more bytes than the length said, the browser leaving mid-body, a full disk and
    a sender that stalls: each stops that transfer and removes its file (and a case
    file's directory), and leaves an earlier upload's file and the user's own as they
    were. The folder is no longer being sent into."""
    root = folders[kind]
    earlier = send(kind, "earlier.bin", b"kept bytes")
    before = _tree(root)
    if how == "more":
        request = request_for(kind, [b"a" * 10, b"b" * 10], length=15)
    elif how == "left":
        request = request_for(kind, [b"a" * 10], length=20, disconnect=True)
    elif how == "full":
        monkeypatch.setattr(uploads, "DigestingFile", _FullDisk)
        request = request_for(kind, [b"a" * 10, b"b" * 10])
    else:
        monkeypatch.setattr(uploads, "IDLE_SECONDS", 0.2)
        request = request_for(kind, [b"a" * 10], length=20, more_body_at_end=True)
    refused = _refused(kind, request)
    assert refused.status == status, refused.words
    assert "Nothing was kept." in refused.words
    assert _tree(root) == before
    assert earlier.path.read_bytes() == b"kept bytes"
    assert uploads.open_upload_reason(root) is None


def test_two_uploads_of_one_name_keep_two_files(folders):
    """A06: two uploads of one name and other bytes at once: two ids, two digests, and each
    file holds its own bytes."""
    one, two = b"first bytes " * 5000, b"second bytes " * 5000

    async def both():
        return await asyncio.gather(
            uploads.receive_upload(request_for("cases", [one[i:i + 4096] for i in range(0, len(one), 4096)]),
                                   "cases", "cohort.json"),
            uploads.receive_upload(request_for("cases", [two[i:i + 4096] for i in range(0, len(two), 4096)]),
                                   "cases", "cohort.json"))

    a, b = asyncio.run(both())
    assert a.upload_id != b.upload_id and (a.sha256, b.sha256) == (_sha(one), _sha(two))
    assert a.path.read_bytes() == one and b.path.read_bytes() == two
    assert a.path.name == b.path.name == "cohort.json" and a.path.parent != b.path.parent


def test_the_users_file_name_names_nothing_on_the_server_but_a_case_files_leaf(folders,
                                                                               monkeypatch):
    """A06: every path the receiver creates, renames or opens is a name it gave itself; the
    one exception is a case file's leaf in its server-named directory, so the import
    records the user's file name (G3)."""
    made = []
    for name in ("open", "mkdir", "rename"):
        real = getattr(os, name)

        def recorded(path, *args, _real=real, **kwargs):
            made.extend(str(p) for p in (path, *args) if isinstance(p, (str, os.PathLike)))
            return _real(path, *args, **kwargs)

        monkeypatch.setattr(os, name, recorded)
    user = "Patient list (final).json"
    role = send("hpo", user, b"format-version: 1.2\n")
    case = send("cases", user, b'{"format": "shepherd-cases/1"}')
    monkeypatch.undo()
    named = [p for p in made if user in p]
    assert named == [str(case.path)], named
    assert case.path == folders["cases"] / ".incoming" / case.upload_id / user
    assert user not in str(role.path) and role.path.name == role.upload_id
    assert not any(user in str(p) for p in folders["hpo"].rglob("*"))


# --------------------------------------------------------------------------- A06: an Apply crossing
class _Stalled:
    """An upload whose body stops after its first chunk until `go` is set, received in a
    thread of its own (as the service receives one while Settings is used)."""

    def __init__(self, kind, data: bytes):
        self.go = threading.Event()
        self.result, self.error = None, None
        half = len(data) // 2
        sent = [data[:half], data[half:]]
        done = threading.Event()

        async def receive():
            if not sent:
                return {"type": "http.disconnect"}
            chunk = sent.pop(0)
            if not sent:
                await asyncio.to_thread(self.go.wait, 30)
            return {"type": "http.request", "body": chunk, "more_body": bool(sent)}

        request = request_for(kind, [data])
        request._receive = receive

        def run():
            try:
                self.result = asyncio.run(uploads.receive_upload(request, kind, "hp.obo"))
            except BaseException as exc:  # noqa: BLE001 - said by the test
                self.error = exc
            finally:
                done.set()

        self.done = done
        threading.Thread(target=run, daemon=True).start()

    def finish(self):
        self.go.set()
        assert self.done.wait(30)
        assert self.error is None, self.error
        return self.result


def test_an_apply_of_the_folder_waits_while_a_file_is_sent_into_it(tmp_path, monkeypatch):
    """A06, §2.1: the source files folder in use is A; a file streams into A; B is saved.
    The Apply leaves the change pending, saying a file is being sent into the source
    files folder (the ``"uploads"`` gate, answered from the receiver), and the view says
    the same; once the file has arrived, Apply applies B. The file was sent into A, so Get
    then refuses it with the receiver's words and discards it."""
    from src.api.services import data_locations, source_acquisition
    from src.api.services.source_acquisition import RequestItem
    from src.config.deployment_settings import KEY_SOURCES_DIR

    monkeypatch.delenv(server_settings.ENV_SOURCES_DIR, raising=False)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    assert data_locations.save_and_apply({KEY_SOURCES_DIR: str(a)}).apply.applied
    stalled = _Stalled("hpo", (FIXTURE / "hp.obo").read_bytes())
    deadline = time.monotonic() + 30
    while uploads.open_upload_reason(a) is None:
        assert time.monotonic() < deadline, "the upload never opened"
        time.sleep(0.02)

    saved = data_locations.save_and_apply({KEY_SOURCES_DIR: str(b)})
    assert saved.save.saved and not saved.apply.applied
    why = saved.apply.pending_reasons[KEY_SOURCES_DIR]
    assert why.startswith("a file is being sent from a browser into the source files folder"), why
    assert data_locations.view().pending_reasons[KEY_SOURCES_DIR] == why
    assert server_settings.sources_directory().value == a.resolve()

    staged = stalled.finish()
    assert staged.root == a.resolve() and uploads.open_upload_reason(a) is None
    assert data_locations.apply_saved().applied
    assert server_settings.sources_directory().value == b.resolve()

    refused = source_acquisition.start([RequestItem("hpo", "upload", upload_id=staged.upload_id)])
    assert refused["success"] is False
    assert refused["error"] == ("The source files folder changed after this file was sent. "
                                "Send it again.")
    assert not staged.path.exists() and list((a / ".incoming").iterdir()) == []


def test_without_an_upload_the_gate_waits_for_nothing(tmp_path, monkeypatch):
    """The ``"uploads"`` gate is answered by the receiver, never asked of the runner (which
    refuses a resource it has not): with nothing being sent, a change of the folder
    applies at once."""
    from src.api.services import data_locations
    from src.config.deployment_settings import KEY_REGISTRY, KEY_SOURCES_DIR

    monkeypatch.delenv(server_settings.ENV_SOURCES_DIR, raising=False)
    monkeypatch.delenv(server_settings.ENV_REGISTRY, raising=False)
    folders = {key: tmp_path / key for key in (KEY_SOURCES_DIR, KEY_REGISTRY)}
    for folder in folders.values():
        folder.mkdir()
    outcome = data_locations.save_and_apply({k: str(v) for k, v in folders.items()}).apply
    assert outcome.applied and set(outcome.applied_keys) == set(folders), outcome


# --------------------------------------------------------------------------- the sweep
def test_the_sweep_removes_only_this_receivers_unused_files(folders):
    """After a day, this receiver's own entries go: a sent file, a case file's directory
    and a part left by a stopped service. One being received, a job's staging, another
    name and the user's files stay, whatever their age."""
    root = folders["cases"]
    incoming = root / ".incoming"
    old = time.time() - 2 * 86400
    made = {}
    for name, is_dir in (("up-" + "a" * 32, False), ("up-" + "b" * 32, True),
                         ("up-" + "c" * 32 + ".part", False), ("up-" + "d" * 32 + ".part", False),
                         ("sources-20261129-000000-abcdef", True), ("up-notmine", False),
                         ("notes.txt", False), ("up-" + "e" * 32, False)):
        path = incoming / name
        incoming.mkdir(exist_ok=True)
        if is_dir:
            path.mkdir()
            (path / "inside").write_text("x")
        else:
            path.write_text("x")
        made[name] = path
        if name != "up-" + "e" * 32:          # the new one
            os.utime(path, (old, old))
    uploads._open["up-" + "d" * 32] = ("cases", root)       # being received
    os.utime(root / "mine.txt", (old, old))

    assert uploads.sweep_uploads(root) == 3
    left = sorted(p.name for p in incoming.iterdir())
    assert left == sorted(["up-" + "d" * 32 + ".part", "sources-20261129-000000-abcdef",
                           "up-notmine", "notes.txt", "up-" + "e" * 32])
    assert (root / "mine.txt").exists()


@pytest.fixture
def runner(monkeypatch):
    from src.api.services import source_acquisition
    from src.api.services.training_manager import TrainingManager

    manager = TrainingManager()
    monkeypatch.setattr(source_acquisition, "training_manager", manager)
    return manager


def _ended(manager, job_id, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = manager.job_status(job_id)
        if status and status["status"] not in ("starting", "running", "stopping"):
            return status
        time.sleep(0.1)
    raise AssertionError(f"job {job_id} did not end")


def test_a_sent_file_taken_into_a_job_keeps_its_bytes_when_the_sweep_runs(folders, runner,
                                                                          monkeypatch):
    """L-sources' hand-over (§2.6) with this receiver's sweep: Get puts the sent file into
    the job's staging under a second name (a hard link) and removes its first name once
    the job has started. A sweep in between, of a file a day old, never reaches the job's
    staging, which is not this receiver's, and the job keeps the file. *Since 2026-12-01
    (BACKLOG 79 (b)) the sweep leaves the first name too, while the starting Get holds it
    (`uploads.claim_upload`); the Get's release removes it once the job has started. It
    used to remove that name here (``swept`` began with 1).*"""
    pytest.importorskip("pronto")
    from src.api.services import source_acquisition
    from src.api.services.source_acquisition import RequestItem
    from src.kg import source_store

    root = folders["hpo"]
    data = (FIXTURE / "hp.obo").read_bytes()
    staged = send("hpo", "my hp.obo", data)
    old = time.time() - 2 * 86400
    os.utime(staged.path, (old, old))
    swept = []
    real_start = runner.start_data_job

    def start_after_a_sweep(*args, **kwargs):
        swept.append(uploads.sweep_uploads(root))
        staging = root / ".incoming" / kwargs["job_id"]
        swept.append(sorted(p.name for p in staging.iterdir()))
        return real_start(*args, **kwargs)

    monkeypatch.setattr(runner, "start_data_job", start_after_a_sweep)
    started = source_acquisition.start([RequestItem("hpo", "upload", upload_id=staged.upload_id)])
    assert started["success"], started
    assert swept == [0, ["hpo.sent"]]
    assert not staged.path.exists(), "the first name stayed once the job had started"
    assert _ended(runner, started["job_id"])["status"] == "completed"
    [entry] = source_store.list_store(root)
    assert entry.sha256 == _sha(data) and entry.buildable
    assert [(r.method, r.locator) for r in entry.receipts] == [("upload", "my hp.obo")]
    assert list((root / ".incoming").iterdir()) == []


# --------------------------------------------------------------------------- A04
class _Files(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        pass

    def do_GET(self):  # noqa: N802
        body = self.server.files.get(self.path)
        self.send_response(200 if body is not None else 404)
        self.send_header("Content-Length", str(len(body or b"")))
        self.end_headers()
        self.wfile.write(body or b"")


def test_one_file_sent_downloaded_and_copied_is_kept_once_with_three_receipts(folders, runner,
                                                                              tmp_path,
                                                                              monkeypatch):
    """A04: the same bytes through the real route (``POST /api/v1/uploads/hpo``), from the
    HTTP fixture and from the server's import folder, each by its own Get: one store entry,
    one digest, and a receipt for each way it came. Fails at f5f7f28: there is no route."""
    pytest.importorskip("pronto")
    from fastapi.testclient import TestClient

    import src.ontology.settings as settings_module
    from src.api.main import app
    from src.api.services import source_acquisition
    from src.api.services.source_acquisition import RequestItem
    from src.kg import source_store
    from tests.fixtures.operator_access import OPERATOR_BASE_URL, operator_mode

    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    operator_mode(monkeypatch)
    root, data = folders["hpo"], (FIXTURE / "hp.obo").read_bytes()
    intake = tmp_path / "intake"
    intake.mkdir()
    (intake / "hp-copy.obo").write_bytes(data)
    monkeypatch.setenv(server_settings.ENV_INTAKE_DIR, str(intake))
    yaml = tmp_path / "deployment.yaml"
    yaml.write_text('ontology:\n  allowed_hosts: ["127.0.0.1"]\n')
    monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", yaml)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Files)
    server.daemon_threads, server.files = True, {"/hp.obo": data}
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        answer = TestClient(app, base_url=OPERATOR_BASE_URL).post(
            "/api/v1/uploads/hpo", params={"name": "my hp.obo"}, content=data,
            headers={"content-type": "application/octet-stream"})
        assert answer.status_code == 201, answer.text
        assert answer.json()["sha256"] == _sha(data)
        url = f"http://127.0.0.1:{server.server_address[1]}/hp.obo"
        for item in (RequestItem("hpo", "upload", upload_id=answer.json()["upload_id"]),
                     RequestItem("hpo", "url", url=url),
                     RequestItem("hpo", "server_file", intake_name="hp-copy.obo")):
            started = source_acquisition.start([item])
            assert started["success"], started
            assert _ended(runner, started["job_id"])["status"] == "completed", item
    finally:
        server.shutdown()
        server.server_close()
    [entry] = source_store.list_store(root)
    assert entry.sha256 == _sha(data) and entry.buildable
    assert sorted((r.method, r.locator) for r in entry.receipts) == sorted([
        ("upload", "my hp.obo"), ("download", url), ("server_file", "hp-copy.obo")])
