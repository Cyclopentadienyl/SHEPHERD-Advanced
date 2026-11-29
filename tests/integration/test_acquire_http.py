"""
Getting source files over real HTTP, through the one transfer and the real child.
==================================================================================
`scripts/acquire_sources.py` and `src/kg/acquire.py` against a real
`http.server` on 127.0.0.1 (admitted by the destination policy's allowed
hosts, as an in-house mirror would be), serving the synthetic source set in
`tests/fixtures/sources/` (the Datasets round, INTERFACE_SPEC §5.3). No other
host is contacted. What these pin:

- **each role arrives through the official chain's shape** (a PURL, two
  release redirects and an asset URL with a signed query) and is kept once,
  with a receipt naming the requested URL and the hops without their query;
  the same bytes from the import folder are the same file with a second
  receipt (A04, A07);
- **every failure through the real transfer is refused at its level, with
  its reason**, publishes nothing and leaves an earlier stored file untouched
  (A05): a 404 and a 500, a short body, an HTML page for an annotation file
  and for an ontology, a wrong role, unparsable bytes, a redirect to a private
  address, a body over the size limit (declared or not) and a stall past the
  deadline;
- **the URL list's rule** (regression): a policy refusal moves on to the next
  URL; an HTML page delivered for ``mondo.obo`` is refused and ``mondo.owl`` is
  not tried;
- **a cancel** (SIGINT to the real child during a slow body) exits 130,
  leaves no staging, publishes nothing and tries no further URL (A05, A08);
- **no credential or signed query anywhere** the child writes: its output
  (the runner's log tail), the receipt, the refusal words (A06);
- **one batch** of files sent from the browser (already in the job's staging,
  where the service moves them) and a download (A04), and **Check** adopting
  an unreceipted stored file without inventing its history (A07).

Module: tests/integration/test_acquire_http.py
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List

import pytest

pytest.importorskip("pronto")

from src.kg import acquire as acquire_module  # noqa: E402
from src.kg import source_store  # noqa: E402
from src.kg.acquire import NOT_RECEIVED, AcquireItem, acquire  # noqa: E402
from src.ontology.download import DestinationPolicy  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests" / "fixtures" / "sources"
SCRIPT = REPO / "scripts" / "acquire_sources.py"
FILES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
         "genes_to_phenotype": "genes_to_phenotype.txt"}
SIGNED = "X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=CREDsecret&X-Amz-Signature=SIGsecret"
SECRETS = ("CREDsecret", "SIGsecret", "X-Amz")
PRIVATE_HOP = f"http://10.255.255.1/asset/mondo.obo?{SIGNED}"
HTML = b"<!DOCTYPE html>\n<html><head><title>Not here</title></head><body>moved</body></html>\n"
JOB = "sources-20261129-000000-abcdef"


# ---------------------------------------------------------------------------
# A real server on 127.0.0.1, its routes chosen by the test
# ---------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args):  # quiet
        pass

    def do_GET(self):  # noqa: N802
        server = self.server
        server.requests.append(self.path)
        route = server.routes.get(self.path)
        if route is None:
            self.send_response(404)
            self.send_header("Content-Length", "9")
            self.end_headers()
            self.wfile.write(b"not found")
            return
        kind = route[0]
        if kind == "file":
            body = route[1]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif kind == "redirect":
            self.send_response(302)
            self.send_header("Location", route[1])
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif kind == "status":
            self.send_response(route[1])
            self.send_header("Content-Length", "5")
            self.end_headers()
            self.wfile.write(b"error")
        elif kind == "short":
            body, declared = route[1], route[2]
            self.send_response(200)
            self.send_header("Content-Length", str(declared))
            self.end_headers()
            self.wfile.write(body)
        elif kind == "unsized":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(route[1])
        elif kind in ("stall", "slow"):
            body, declared, pause = route[1], route[2], route[3]
            self.send_response(200)
            self.send_header("Content-Length", str(declared))
            self.end_headers()
            try:
                for start in range(0, len(body), 64):
                    self.wfile.write(body[start:start + 64])
                    self.wfile.flush()
                    server.sent += 64
                    time.sleep(pause)
                    if kind == "stall":
                        time.sleep(pause * 20)
                        break
            except OSError:
                pass


@pytest.fixture
def http():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    server.routes, server.requests, server.sent = {}, [], 0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    server.base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def _chain(server, name: str, body: bytes) -> str:
    """The official chain's shape: PURL → latest → tag → signed asset."""
    base = server.base
    asset = f"/assets/{name}?{SIGNED}"
    server.routes[f"/obo/{name}"] = ("redirect", f"{base}/releases/latest/download/{name}")
    server.routes[f"/releases/latest/download/{name}"] = (
        "redirect", f"{base}/releases/download/v2026-09-01/{name}")
    server.routes[f"/releases/download/v2026-09-01/{name}"] = ("redirect", f"{base}{asset}")
    server.routes[asset] = ("file", body)
    return f"{base}/obo/{name}"


@pytest.fixture
def root(tmp_path):
    directory = tmp_path / "sources"
    directory.mkdir()
    return directory


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch):
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)


POLICY = DestinationPolicy(allowed_hosts=("127.0.0.1",), proxies={})


def _child(root: Path, *items: str, job: str = JOB, extra=(), timeout: float = 120):
    env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--sources-dir", str(root), "--job-id", job,
         "--allowed-host", "127.0.0.1", *extra, *items],
        cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout)


def _receipts(root: Path) -> List[Dict]:
    return [json.loads(p.read_text()) for p in sorted(root.glob("*/*/receipt-*.json"))]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
class TestEachRoleArrivesAndIsKeptOnce:

    def test_the_four_roles_from_the_official_chains_shape(self, http, root):
        urls = {role: _chain(http, name, (FIXTURE / name).read_bytes())
                for role, name in FILES.items()}
        done = _child(root, *(f"{role}={url}" for role, url in urls.items()))

        assert done.returncode == 0, done.stdout + done.stderr
        stored = source_store.list_store(root)
        assert sorted(e.role for e in stored) == sorted(FILES)
        for entry in stored:
            data = (FIXTURE / FILES[entry.role]).read_bytes()
            assert entry.sha256 == _sha(data) and entry.buildable
            assert entry.path.name == FILES[entry.role]
            [receipt] = entry.receipts
            name = FILES[entry.role]
            assert receipt.method == "download" and receipt.locator == urls[entry.role]
            assert receipt.resolved == (
                f"{http.base}/releases/latest/download/{name}",
                f"{http.base}/releases/download/v2026-09-01/{name}",
                f"{http.base}/assets/{name}")
        versions = {e.role: e.declared_version for e in stored}
        assert versions == {"mondo": "releases/2026-11-03", "hpo": "hp/releases/2026-09-01",
                            "phenotype_hpoa": "2026-09-02", "genes_to_phenotype": None}
        said = done.stdout + done.stderr + json.dumps(_receipts(root))
        for secret in SECRETS:
            assert secret not in said, secret
        assert not (root / ".incoming" / JOB).exists()

    def test_the_same_bytes_from_the_import_folder_are_the_same_file(self, http, root, tmp_path):
        name = "phenotype.hpoa"
        url = _chain(http, name, (FIXTURE / name).read_bytes())
        assert _child(root, f"phenotype_hpoa={url}").returncode == 0
        intake = tmp_path / "intake"
        intake.mkdir()
        (intake / "my-annotations.hpoa").write_bytes((FIXTURE / name).read_bytes())
        done = _child(root, f"phenotype_hpoa={intake / 'my-annotations.hpoa'}",
                      job="sources-20261129-000001-abcdef")

        assert done.returncode == 0, done.stdout + done.stderr
        [entry] = source_store.list_store(root)
        assert [(r.method, r.locator) for r in entry.receipts] == [
            ("download", url), ("server_file", "my-annotations.hpoa")]
        user_file = intake / "my-annotations.hpoa"
        assert user_file.stat().st_nlink == 1, "the user's file was linked, not copied"
        assert user_file.stat().st_ino != entry.path.stat().st_ino


# ---------------------------------------------------------------------------
def _hpo_owl_like_unparsable() -> bytes:
    return b"format-version: 1.2\nontology: mondo\n\n[Term]\nid: MONDO:1\nis_a: \x00\x01 [[[\n" \
           b"[Typedef\nname\n"


FAILURES = {
    # id: (role, route, level reached, words)
    "404": ("phenotype_hpoa", ("status", 404), NOT_RECEIVED, "HTTP 404"),
    "500": ("genes_to_phenotype", ("status", 500), NOT_RECEIVED, "HTTP 500"),
    "short-body": ("phenotype_hpoa", ("short", b"OMIM:1\tx\t\tHP:1\n", 5000), NOT_RECEIVED,
                   "ended before"),
    "html-annotation": ("phenotype_hpoa", ("file", HTML), "received", "HTML page"),
    "html-ontology": ("mondo", ("file", HTML), "received", "HTML page"),
    "hp-as-mondo": ("mondo", ("file", (FIXTURE / "hp.obo").read_bytes()), "format_ok",
                    "not the MONDO ontology"),
    "genes-as-diseases": ("phenotype_hpoa",
                          ("file", (FIXTURE / "genes_to_phenotype.txt").read_bytes()),
                          "received", "gene annotation file"),
    "unparsable": ("mondo", ("file", _hpo_owl_like_unparsable()), "format_ok",
                   "cannot be read as OBO"),
    "private-redirect": ("mondo", ("redirect", PRIVATE_HOP), NOT_RECEIVED, "is refused"),
    "over-limit-declared": ("hpo", ("file", b"format-version: 1.2\n" + b"!" * 4000), NOT_RECEIVED,
                            "larger than the size limit"),
    "over-limit-unsized": ("hpo", ("unsized", b"format-version: 1.2\n" + b"!" * 4000),
                           NOT_RECEIVED, "larger than the size limit"),
    # A server that stops sending: the socket waits no longer than the deadline.
    "stall": ("genes_to_phenotype", ("stall", b"ncbi_gene_id\tgene_symbol\n" * 10, 5000, 0.2),
              NOT_RECEIVED, "did not arrive in time"),
    # A server that drips: every read returns in time, the whole does not.
    "drip": ("genes_to_phenotype",
             ("slow", (FIXTURE / "genes_to_phenotype.txt").read_bytes()[:1280], 1280, 0.3),
             NOT_RECEIVED, "did not arrive in time"),
}


class TestEachFailureIsRefusedAtItsLevel:

    @pytest.mark.parametrize("case", list(FAILURES))
    def test_through_the_real_transfer(self, http, root, monkeypatch, case):
        role, route, level, words = FAILURES[case]
        monkeypatch.setitem(source_store.SIZE_LIMITS, "hpo", 2000)
        monkeypatch.setattr(acquire_module, "TRANSFER_DEADLINE_SECONDS", 1.0)
        # An earlier, good file of the same role, kept before.
        good = (FIXTURE / FILES[role]).read_bytes()
        if role == "hpo":
            good = b"format-version: 1.2\nontology: hp\n\n[Term]\nid: HP:0000001\nname: All\n"
        http.routes["/good"] = ("file", good)
        [kept] = acquire(root, [AcquireItem(role, "download", urls=(f"{http.base}/good",))],
                         job_id="sources-before", policy=POLICY)
        assert kept.kept, kept.reason
        before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

        http.routes["/bad"] = route
        [result] = acquire(root, [AcquireItem(role, "download", urls=(f"{http.base}/bad",))],
                           job_id="sources-after", policy=POLICY)

        assert not result.kept
        assert result.level == level, result.reason
        assert words in result.reason, result.reason
        for secret in SECRETS:
            assert secret not in result.reason
        after = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        assert after == before, "a refused file changed the store"
        assert not (root / ".incoming" / "sources-after").exists()


# ---------------------------------------------------------------------------
class TestTheUrlListsRule:

    def test_a_policy_refusal_moves_on_to_the_next_url(self, http, root):
        body = (FIXTURE / "mondo.obo").read_bytes()
        http.routes["/mondo.obo"] = ("file", body)
        [result] = acquire(root, [AcquireItem("mondo", "download", urls=(
            "http://10.255.255.1/mondo.obo", f"{http.base}/mondo.obo"))],
            job_id="sources-x", policy=POLICY)
        assert result.kept and result.sha256 == _sha(body)
        [receipt] = source_store.list_store(root)[0].receipts
        assert receipt.locator == f"{http.base}/mondo.obo"

    def test_a_whole_file_that_fails_its_check_is_not_followed_by_the_next_url(self, http, root):
        http.routes["/mondo.obo"] = ("file", HTML)
        http.routes["/mondo.owl"] = ("file", b'<?xml version="1.0"?><rdf:RDF/>')
        [result] = acquire(root, [AcquireItem("mondo", "download", urls=(
            f"{http.base}/mondo.obo", f"{http.base}/mondo.owl"))],
            job_id="sources-x", policy=POLICY)
        assert not result.kept and result.level == "received"
        assert http.requests == ["/mondo.obo"], "the OWL address was tried"
        assert source_store.list_store(root) == []


# ---------------------------------------------------------------------------
class TestACancel:

    def test_sigint_to_the_child_mid_body(self, http, root):
        """A05, A08: the cancel the runner sends, to the real child."""
        body = (FIXTURE / "mondo.obo").read_bytes() * 40
        http.routes["/mondo.obo"] = ("slow", body, len(body), 0.05)
        http.routes["/mondo.owl"] = ("file", b'<?xml version="1.0"?><rdf:RDF/>')
        env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
        child = subprocess.Popen(
            [sys.executable, str(SCRIPT), "--sources-dir", str(root), "--job-id", JOB,
             "--allowed-host", "127.0.0.1",
             f"mondo={http.base}/mondo.obo", f"mondo={http.base}/mondo.owl"],
            cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            deadline = time.monotonic() + 60
            while http.sent < 256 and time.monotonic() < deadline and child.poll() is None:
                time.sleep(0.05)
            assert http.sent >= 256, "the transfer never began"
            assert (root / ".incoming" / JOB).is_dir()
            child.send_signal(signal.SIGINT)
            output, _ = child.communicate(timeout=60)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()

        assert child.returncode == 130, output
        assert "Cancelled" in output
        assert not (root / ".incoming" / JOB).exists(), "the staging was left"
        assert "/mondo.owl" not in http.requests, "the next URL was tried after the cancel"
        assert source_store.list_store(root) == []


# ---------------------------------------------------------------------------
class TestNoCredentialOrSignedQuery:

    def test_a_refused_redirect_carrying_a_signed_query(self, http, root):
        http.routes["/obo/mondo.obo"] = ("redirect", PRIVATE_HOP)
        done = _child(root, f"mondo={http.base}/obo/mondo.obo")

        assert done.returncode == 1, done.stdout + done.stderr
        assert "MONDO: not kept" in done.stdout
        for secret in SECRETS:
            assert secret not in done.stdout + done.stderr, secret

    def test_a_url_with_credentials_is_refused_before_anything(self, http, root):
        done = _child(root, "mondo=http://reader:hunter2@127.0.0.1:1/obo/mondo.obo")
        assert done.returncode == 2
        assert "hunter2" not in done.stdout + done.stderr
        assert "user name or password" in done.stderr
        assert http.requests == [] and not (root / ".incoming").exists()


# ---------------------------------------------------------------------------
class TestOneBatchAndCheck:

    def test_files_sent_from_the_browser_and_a_download_in_one_batch(self, http, root):
        """A04: three roles sent (in the job's staging, where the service
        moves them before the job starts) and one downloaded."""
        staging = root / ".incoming" / JOB
        staging.mkdir(parents=True)
        items, names = [], []
        for role in ("mondo", "phenotype_hpoa", "genes_to_phenotype"):
            path = staging / f"{role}.sent"
            path.write_bytes((FIXTURE / FILES[role]).read_bytes())
            items.append(f"{role}={path}")
            names += ["--name", f"{role}=my {FILES[role]}"]
        url = _chain(http, "hp.obo", (FIXTURE / "hp.obo").read_bytes())
        done = _child(root, *items, f"hpo={url}", extra=names)

        assert done.returncode == 0, done.stdout + done.stderr
        methods = {e.role: (e.receipts[0].method, e.receipts[0].locator)
                   for e in source_store.list_store(root)}
        assert methods == {"mondo": ("upload", "my mondo.obo"),
                           "phenotype_hpoa": ("upload", "my phenotype.hpoa"),
                           "genes_to_phenotype": ("upload", "my genes_to_phenotype.txt"),
                           "hpo": ("download", url)}
        assert not staging.exists(), "the sent files left with the job"

    def test_check_adopts_an_unreceipted_file_without_inventing_history(self, root):
        data = (FIXTURE / "hp.obo").read_bytes()
        directory = root / "hpo" / _sha(data)
        directory.mkdir(parents=True)
        (directory / "hp.obo").write_bytes(data)
        [entry] = source_store.list_store(root)
        assert entry.receipts == () and not entry.buildable  # origin unknown, not checked

        done = _child(root, f"hpo={directory / 'hp.obo'}")

        assert done.returncode == 0, done.stdout + done.stderr
        [entry] = source_store.list_store(root)
        [receipt] = entry.receipts
        assert (receipt.method, receipt.locator, receipt.resolved) == ("adopted", None, ())
        assert entry.buildable and (directory / "hp.obo").read_bytes() == data

    def test_check_refuses_a_file_whose_bytes_are_not_its_digest(self, root):
        data = (FIXTURE / "hp.obo").read_bytes()
        directory = root / "hpo" / ("0" * 64)
        directory.mkdir(parents=True)
        (directory / "hp.obo").write_bytes(data)

        done = _child(root, f"hpo={directory / 'hp.obo'}")

        assert done.returncode == 1
        assert "not the digest" in done.stdout
        assert list(directory.iterdir()) == [directory / "hp.obo"]
