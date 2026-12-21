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
- **one batch** of import-folder files and a download (A04; files sent from
  the browser until the browser upload was retired on 2026-12-02), and
  **Check** adopting an unreceipted stored file without inventing its history
  (A07);
- **through the job runner**, as Datasets › Sources runs it
  (`source_acquisition.start` and `retry` over `TrainingManager`, records
  kept): a Cancel during a slow body and one while the child starts both end
  cancelled, with no staging, nothing published and no further URL tried
  (A05, A08); the progress file says each role's level, reason, digest and
  size, the bytes received of the declared total, and ``published`` only for
  a batch that kept every file; the runner's log line, the record's inputs,
  the progress file, the child's log tail and the status hold no credential
  or signed query (A06); a URL saved while a job runs reaches the next job,
  never the running one (A03);
- **an orphaned job** (its service gone) stops before it publishes anything,
  at its first report or at the check immediately before a publish.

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

from src.api.services import source_acquisition  # noqa: E402
from src.api.services.source_acquisition import RequestItem  # noqa: E402
from src.kg import acquire as acquire_module  # noqa: E402
from src.kg import source_store  # noqa: E402
from src.kg.acquire import NOT_RECEIVED, AcquireItem, acquire  # noqa: E402
from src.ontology.download import DestinationPolicy  # noqa: E402
from src.utils.job_progress import OWNER_ENV, PUBLISHED, JobOrphaned, JobProgress  # noqa: E402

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


#: A release Get's step for a status the network on the way answers, 407 or 511 (2026-12-21, K probe 2's N1).
SIGN_IN = ("Network sign-in needed on the way: ask the administrator to sign this server in to its proxy or "
           "network, then get release 2026-09-01 again.")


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
        elif kind == "drip-head":
            # The status line and the headers a byte at a time: every
            # receive returns well within the socket timeout.
            body, pause = route[1], route[2]
            head = (b"HTTP/1.0 200 OK\r\nX-Pad: " + b"a" * 60
                    + f"\r\nContent-Length: {len(body)}\r\n\r\n".encode())
            try:
                for index in range(len(head)):
                    self.wfile.write(head[index:index + 1])
                    self.wfile.flush()
                    time.sleep(pause)
                self.wfile.write(body)
            except OSError:
                pass
        elif kind in ("stall", "slow"):
            body, declared, pause = route[1], route[2], route[3]
            self.send_response(200)
            if declared is not None:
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

    def test_a_downloads_receipt_records_its_release_and_the_product_asked_for(self, http, root):
        """K01 commit 3 (BACKLOG 123, 2026-12-20; the K01-K03 design, D1.5, P2-13): the release by
        ``release-of/1`` from the bytes kept, and the product as the address asked names it (its last part,
        ``mondo-base.obo`` here), never a redirect hop's or the asset's name; no release asked (a latest Get)."""
        body = (FIXTURE / "mondo.obo").read_bytes()
        http.routes["/obo/mondo-base.obo"] = ("redirect", f"{http.base}/blob/8a1f")
        http.routes["/blob/8a1f"] = ("file", body)
        done = _child(root, f"mondo={http.base}/obo/mondo-base.obo")

        assert done.returncode == 0, done.stdout + done.stderr
        [receipt] = _receipts(root)
        assert {k: receipt[k] for k in ("release", "release_basis", "release_request", "product",
                                        "release_rule")} == {
            "release": "2026-11-03", "release_basis": "declared", "release_request": None,
            "product": "mondo-base.obo", "release_rule": "release-of/1"}
        assert receipt["filename"] == "mondo.obo", "stored under the role's canonical name, as before"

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
    # The same with no declared length: the deadline's cut of the connection
    # ends the body, and that end is never taken for the file's (SRC-R5).
    "drip-unsized": ("genes_to_phenotype",
                     ("slow", (FIXTURE / "genes_to_phenotype.txt").read_bytes()[:1280], None, 0.3),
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
        # K01 fix round 3 (K01-P1-6, 2026-12-21): a release Get's step is never a latest Get's
        # (fix round 4, 2026-12-21: nor are the steps every other HTTP status of a release Get names).
        for step in ("Give the address of release", "Give another address of release", "again later",
                     "Network sign-in"):
            assert step not in result.reason, result.reason
        for secret in SECRETS:
            assert secret not in result.reason
        after = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        assert after == before, "a refused file changed the store"
        assert not (root / ".incoming" / "sources-after").exists()


# ---------------------------------------------------------------------------
class TestTheDeadlineBoundsTheWholeTransfer:
    """SRC-R5. The whole-transfer deadline was checked only between body
    reads, so a server that sent its status line and headers a byte at a time
    (every receive in time) held the transfer, and the data slot, for as long
    as its headers lasted. The deadline bounds the answer's head and every
    redirect hop as well as the body."""

    @pytest.mark.parametrize("first", ["/drip", "/hop"], ids=["the-first-answer", "a-redirect-hop"])
    def test_an_answer_whose_head_arrives_a_byte_at_a_time(self, http, tmp_path, first):
        from src.ontology.download import OntologyDownloadError, download_ontology

        http.routes["/drip"] = ("drip-head", b"format-version: 1.2\n", 0.1)
        http.routes["/hop"] = ("redirect", f"{http.base}/drip")
        started = time.monotonic()
        with pytest.raises(OntologyDownloadError) as caught:
            download_ontology(f"{http.base}{first}", tmp_path / "hp.obo", policy=POLICY,
                              deadline_seconds=1.0)
        elapsed = time.monotonic() - started

        assert caught.value.reason == "timed_out", caught.value
        assert elapsed < 4.0, f"the transfer took {elapsed:.1f} s with a 1 s deadline"
        assert list(tmp_path.iterdir()) == []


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

    @pytest.mark.parametrize("hop,secrets", [
        ("http://USERsecret:PWsecret@127.0.0.1/asset/mondo.obo", ("USERsecret", "PWsecret")),
        (f"gopher://127.0.0.1/asset/mondo.obo?{SIGNED}", SECRETS),
    ], ids=["a-user-name-and-password", "a-scheme-not-fetched"])
    def test_a_hop_the_http_library_would_repeat_is_refused_by_the_gate(self, http, root,
                                                                         hop, secrets):
        """SRC-R1 and SRC-R4 in the child. A hop carrying a user name and a
        password reached `http.client`, which repeats them in its own refusal
        ("nonnumeric port"); a hop to a scheme that is not fetched was refused
        by the standard library itself, its whole target (the signed query
        too) in the words, and reported as "answered HTTP 302". Both reached
        the child's log, which is the job's log tail. The gate refuses both
        first, as any refused redirect."""
        http.routes["/obo/mondo.obo"] = ("redirect", hop)
        done = _child(root, f"mondo={http.base}/obo/mondo.obo")

        said = done.stdout + done.stderr
        assert done.returncode == 1, said
        assert "MONDO: not kept" in done.stdout and "is refused" in done.stdout, said
        assert "HTTP 302" not in said
        for secret in secrets:
            assert secret not in said, secret
        assert source_store.list_store(root) == []

    def test_a_url_with_credentials_is_refused_before_anything(self, http, root):
        done = _child(root, "mondo=http://reader:hunter2@127.0.0.1:1/obo/mondo.obo")
        assert done.returncode == 2
        assert "hunter2" not in done.stdout + done.stderr
        assert "user name or password" in done.stderr
        assert http.requests == [] and not (root / ".incoming").exists()


# ---------------------------------------------------------------------------
class TestOneBatchAndCheck:

    def test_import_folder_files_and_a_download_in_one_batch(self, http, root, tmp_path):
        """A04: three roles copied from the import folder and one downloaded, in one batch,
        each with its own receipt. (Until 2026-12-02 the three were files sent from the
        browser, in the job's staging; the browser upload is retired.)"""
        intake = tmp_path / "intake"
        intake.mkdir()
        items = []
        for role in ("mondo", "phenotype_hpoa", "genes_to_phenotype"):
            path = intake / f"my {FILES[role]}"
            path.write_bytes((FIXTURE / FILES[role]).read_bytes())
            items.append(f"{role}={path}")
        url = _chain(http, "hp.obo", (FIXTURE / "hp.obo").read_bytes())
        done = _child(root, *items, f"hpo={url}")

        assert done.returncode == 0, done.stdout + done.stderr
        methods = {e.role: (e.receipts[0].method, e.receipts[0].locator)
                   for e in source_store.list_store(root)}
        assert methods == {"mondo": ("server_file", "my mondo.obo"),
                           "phenotype_hpoa": ("server_file", "my phenotype.hpoa"),
                           "genes_to_phenotype": ("server_file", "my genes_to_phenotype.txt"),
                           "hpo": ("download", url)}
        assert not (root / ".incoming" / JOB).exists(), "the job's staging left with the job"
        assert all(p.exists() for p in intake.iterdir()), "an import-folder file is copied"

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


# ---------------------------------------------------------------------------
# Through the job runner: Get, Cancel and Retry as the Sources view runs them
# (`source_acquisition.start`/`retry` over `TrainingManager.start_data_job`,
# `job_status` and `cancel_job`), the child the runner starts, and the records
# the service keeps (`open_records`).
# ---------------------------------------------------------------------------
_ENDED = ("completed", "failed", "cancelled", "interrupted")


# ---------------------------------------------------------------------------
def _declaring(role: str, line: str, value) -> bytes:
    """`role`'s fixture file with its declaration line `line` (``data-version:``, ``#hpo-version:``)
    set to `value`, or removed (None)."""
    lines = (FIXTURE / FILES[role]).read_text(encoding="utf-8").split("\n")
    lines = [entry for entry in lines if not entry.startswith(line)]
    if value is not None:
        lines.insert(1, f"{line} {value}")
    return "\n".join(lines).encode("utf-8")


class TestAReleaseGet:
    """**A release Get through the real child** (KG K01 commit 4, BACKLOG 123, 2026-12-20; the K01-K03 design,
    revision 3, D1.6, P2-4, P3-10, §3.6): ``--release ROLE=RELEASE`` with one address, served by the loopback
    server. One request, no fallback and no latest; kept only when the file declares the release asked or
    declares nothing; anything else refused at ``format_ok``, nothing kept and no staging left."""

    PATH = "/obo/hp/releases/2026-09-01/hp.obo"

    def _get(self, http, root, role="hpo", path=PATH, release="2026-09-01", extra_items=()):
        return _child(root, f"{role}={http.base}{path}", *extra_items, extra=("--release", f"{role}={release}"))

    def test_kept_with_its_five_facts_from_one_request(self, http, root):
        http.routes[self.PATH] = ("file", (FIXTURE / "hp.obo").read_bytes())
        done = self._get(http, root)

        assert done.returncode == 0, done.stdout + done.stderr
        assert http.requests == [self.PATH], "one address, one request"
        [receipt] = _receipts(root)
        assert {k: receipt[k] for k in ("release", "release_basis", "release_request", "product",
                                        "release_rule", "locator")} == {
            "release": "2026-09-01", "release_basis": "declared", "release_request": "2026-09-01",
            "product": "hp.obo", "release_rule": "release-of/1", "locator": f"{http.base}{self.PATH}"}
        assert not (root / ".incoming" / JOB).exists()

    def test_a_404_is_refused_nothing_is_kept_and_no_latest_is_fetched(self, http, root):
        http.routes["/obo/hp.obo"] = ("file", (FIXTURE / "hp.obo").read_bytes())
        done = self._get(http, root)

        assert done.returncode == 1, done.stdout + done.stderr
        # K01 fix round 3 (K01-P1-6, 2026-12-21): the refusal of a release Get names its next step.
        assert ("HPO: not kept (none). Nothing was received: the address answered HTTP 404. Give the address "
                "of release 2026-09-01.") in done.stdout
        assert http.requests == [self.PATH], "the latest address was never asked"
        assert source_store.list_store(root) == []
        assert not (root / ".incoming" / JOB).exists()

    @pytest.mark.parametrize("route,status,step", [
        (("status", 410), 410, "Give the address of release 2026-09-01."),
        (("status", 500), 500, "Get release 2026-09-01 again later."),
        (("status", 503), 503, "Get release 2026-09-01 again later."),
        (("status", 429), 429, "Get release 2026-09-01 again later."),
        (("status", 401), 401, "Give another address of release 2026-09-01."),
        (("status", 403), 403, "Give another address of release 2026-09-01."),
        (("status", 400), 400, "Give another address of release 2026-09-01."),
        (("status", 451), 451, "Give another address of release 2026-09-01."),
        (("redirect", "/e500"), 500, "Get release 2026-09-01 again later."),
        # 2026-12-21, after the N3 merge (K probe 2's N1, N2 and R1): the network on the way asking for a
        # sign-in (407, 511) is not the address's answer; 5xx is 500-599, so 600 is "any other"; 408, 502,
        # 504 and another 4xx (418) were not pinned.
        (("status", 407), 407, SIGN_IN),
        (("status", 511), 511, SIGN_IN),
        (("status", 408), 408, "Get release 2026-09-01 again later."),
        (("status", 502), 502, "Get release 2026-09-01 again later."),
        (("status", 504), 504, "Get release 2026-09-01 again later."),
        (("status", 418), 418, "Give another address of release 2026-09-01."),
        (("status", 600), 600, "Give another address of release 2026-09-01."),
    ], ids=["410", "500", "503", "429", "401", "403", "400", "451", "redirect-to-500", "407", "511", "408",
            "502", "504", "418", "600"])
    def test_each_http_status_at_the_release_address_names_its_step(self, http, root, route, status, step):
        """K01 fix round 4 (2026-12-21; the adversarial probe of 1889f985, F2): every HTTP status the release's one
        address answers names one next step, by what the status says: nothing there (404, 410), the server's own
        failure or a wait it asks for (5xx, 408, 429), or the address refused (any other). At 1889f985 only 404 and
        410 named one; BACKLOG 123's fix round 3 line said each refusal did.

        *2026-12-21, after the N3 merge (`0dee47b4`; K probe 2's N1 and N2):* a proxy asking for its own sign-in
        (407) or a network sign-in (511) is the network on the way, not the address, and another address gets the
        same: their step names it (`SIGN_IN`), where they had "Give another address" (407) and "again later"
        (511); a status of 600 or more is "any other", as both documents say (it was "again later")."""
        if route[0] == "redirect":
            http.routes["/e500"] = ("status", 500)
            route = ("redirect", f"{http.base}/e500")
        http.routes[self.PATH] = route
        done = self._get(http, root)

        assert done.returncode == 1, done.stdout + done.stderr
        assert (f"HPO: not kept (none). Nothing was received: the address answered HTTP {status}. "
                f"{step}") in done.stdout, done.stdout
        assert http.requests[0] == self.PATH and "/obo/hp.obo" not in http.requests, "no latest, no fallback"
        assert source_store.list_store(root) == [] and not (root / ".incoming" / JOB).exists()

    @pytest.mark.parametrize("case", ["404", "other-release", "nothing-listening", "refused-host"])
    def test_the_progress_item_holds_the_step_its_reason_ends_with_and_only_then(
            self, http, root, tmp_path, monkeypatch, case):
        """**K01 part 2, fix round 1 (F4; BACKLOG 123, 2026-12-21)**: a release item's reason ends
        with its own next step only where its one address answered (an HTTP status, another
        release, a declaration not read as a release); the progress item then holds that step
        (``steps``), so Sources adds no step of its own and adds its generic one everywhere else
        (an address that did not answer, a destination refused). At 50987eb9 no progress item
        held one, and Sources added none for any release item."""
        import socket

        from src.utils.job_progress import read_progress

        monkeypatch.delenv(OWNER_ENV, raising=False)
        step = "Give the address of release 2026-09-01."
        url = f"{http.base}{self.PATH}"
        policy = POLICY
        if case == "404":
            http.routes[self.PATH] = ("status", 404)
        elif case == "other-release":
            http.routes[self.PATH] = ("file", (FIXTURE / "hp.obo").read_bytes().replace(
                b"2026-09-01", b"2026-06-01"))
        else:
            step = None
            if case == "nothing-listening":
                with socket.socket() as closed:
                    closed.bind(("127.0.0.1", 0))
                    url = f"http://127.0.0.1:{closed.getsockname()[1]}{self.PATH}"
            else:
                policy = DestinationPolicy(allowed_hosts=(), proxies={})
        path = tmp_path / "sources-x.progress.json"
        asked = AcquireItem("hpo", "download", urls=(url,), release="2026-09-01")
        [result] = acquire(root, [asked], job_id="sources-x", policy=policy,
                           progress=JobProgress(path))
        item = read_progress(path)["items"]["hpo"]
        assert not result.kept and item["reason"] == result.reason
        if step is None:
            assert "steps" not in item, item
            assert not item["reason"].endswith("Give the address of release 2026-09-01."), item
        else:
            assert item["reason"].endswith(step) and item["steps"] == [step], item

    def test_another_declared_release_is_refused_at_format_ok(self, http, root):
        http.routes["/obo/hp/releases/2026-06-01/hp.obo"] = ("file", (FIXTURE / "hp.obo").read_bytes())
        done = self._get(http, root, path="/obo/hp/releases/2026-06-01/hp.obo", release="2026-06-01")

        assert done.returncode == 1, done.stdout + done.stderr
        assert "HPO: not kept (format_ok)." in done.stdout
        assert ("it is HPO release 2026-09-01, not 2026-06-01, so it is not kept. Give the address of release "
                "2026-06-01.") in done.stdout
        assert source_store.list_store(root) == [] and not (root / ".incoming" / JOB).exists()

    def test_annotations_made_with_another_hpo_release_are_refused(self, http, root):
        path = "/obo/hp/releases/2026-08-01/phenotype.hpoa"
        http.routes[path] = ("file", (FIXTURE / "phenotype.hpoa").read_bytes())
        done = self._get(http, root, role="phenotype_hpoa", path=path, release="2026-08-01")

        assert done.returncode == 1, done.stdout + done.stderr
        assert ("it was made with HPO release 2026-09-01, not 2026-08-01, so it is not kept. Give the address of "
                "release 2026-08-01.") in done.stdout
        assert source_store.list_store(root) == []

    @pytest.mark.parametrize("role,line,value,said", [
        ("hpo", "data-version:", "v2026-09-01", "it declares v2026-09-01, which is not read as a release here"),
        ("hpo", "data-version:", "2026-09-01", "it declares 2026-09-01, which is not read as a release here"),
        ("phenotype_hpoa", "#hpo-version:", None, "it declares 2026-09-02, which is not read as a release here"),
    ], ids=["v-prefix", "bare-date", "version-without-hpo-version"])
    def test_a_declaration_the_rule_cannot_read_is_refused(self, http, root, role, line, value, said):
        """P2-4: ``unreadable``, refused for a release Get (a latest Get keeps it with no release)."""
        path = f"/obo/hp/releases/2026-09-01/{FILES[role]}"
        http.routes[path] = ("file", _declaring(role, line, value))
        done = self._get(http, root, role=role, path=path)

        assert done.returncode == 1, done.stdout + done.stderr
        assert said in done.stdout and "not kept (format_ok)" in done.stdout
        # K01 fix round 3 (K01-P1-6): kept as a latest Get keeps it, with no release (P2-4).
        assert (f"{said}, so it is not kept as release 2026-09-01. To keep it with no release, get it without "
                "naming one.") in done.stdout
        assert source_store.list_store(root) == [] and not (root / ".incoming" / JOB).exists()

    @pytest.mark.parametrize("variant,said", [
        ("bom", "it was made with HPO release 2026-08-01, not 2026-09-01, so it is not kept"),
        ("rc", "it declares 2026-09-01 (rc), which is not read as a release here"),
    ], ids=["another-release-behind-a-byte-order-mark", "a-version-the-parser-does-not-take"])
    def test_a_declaration_the_parser_does_not_take_is_never_kept_as_requested(self, http, root, variant, said):
        """K01 fix round 1 (K01-P1-2, 2026-12-20; D1.5, D1.6, P2-4): ``requested`` only for a file that declares
        nothing at all. A phenotype.hpoa saved with a UTF-8 byte-order mark whose ``#hpo-version:`` names
        2026-08-01 is that release, and one whose ``#version:`` is ``2026-09-01 (rc)`` with no
        ``#hpo-version:`` is ``unreadable``: each refused at ``format_ok``, nothing kept. At f4e50efa both were
        kept as release 2026-09-01, ``requested``."""
        text = (FIXTURE / "phenotype.hpoa").read_text(encoding="utf-8")
        if variant == "bom":
            data = ("\ufeff" + text.replace("/hp/releases/2026-09-01/hp.json",
                                            "/hp/releases/2026-08-01/hp.json")).encode("utf-8")
        else:
            data = _declaring("phenotype_hpoa", "#hpo-version:", None).replace(
                b"#version: 2026-09-02", b"#version: 2026-09-01 (rc)")
        path = "/obo/hp/releases/2026-09-01/phenotype.hpoa"
        http.routes[path] = ("file", data)
        done = self._get(http, root, role="phenotype_hpoa", path=path)

        assert done.returncode == 1, done.stdout + done.stderr
        assert said in done.stdout and "not kept (format_ok)" in done.stdout
        assert http.requests == [path]
        assert source_store.list_store(root) == [] and not (root / ".incoming" / JOB).exists()

    def test_a_gene_file_declares_nothing_and_is_kept_as_requested(self, http, root):
        path = "/obo/hp/releases/2026-09-01/genes_to_phenotype.txt"
        http.routes[path] = ("file", (FIXTURE / "genes_to_phenotype.txt").read_bytes())
        done = self._get(http, root, role="genes_to_phenotype", path=path)

        assert done.returncode == 0, done.stdout + done.stderr
        [receipt] = _receipts(root)
        assert (receipt["release"], receipt["release_basis"], receipt["release_request"]) == (
            "2026-09-01", "requested", "2026-09-01")
        # K01 fix round 3 (K01-P3-2, 2026-12-21): read as written, the release beside the request it answers.
        [entry] = source_store.list_store(root)
        assert (entry.receipts[0].release, entry.receipts[0].release_basis, entry.receipts[0].unreadable) == (
            "2026-09-01", "requested", ())

    def test_a_second_source_is_refused_and_nothing_is_asked(self, http, root):
        done = self._get(http, root, extra_items=(f"hpo={http.base}/obo/hp.owl",))
        assert done.returncode == 2, done.stdout + done.stderr
        assert "a release is fetched from one address, never a fallback" in done.stderr
        assert http.requests == [] and list(root.iterdir()) == []

    @pytest.mark.parametrize("release", ["2026-9-1", "../x", "2026-09-01/../"])
    def test_a_release_that_is_not_yyyy_mm_dd_is_refused_before_anything(self, http, root, release):
        done = self._get(http, root, release=release)
        assert done.returncode == 2 and "a release is written YYYY-MM-DD" in done.stderr, done.stderr
        assert http.requests == [] and list(root.iterdir()) == []


@pytest.fixture
def service(root, tmp_path, monkeypatch):
    """The service as Datasets › Sources runs it: a source files folder and an
    import folder in the settings, the deployment's allowed hosts admitting the
    test server (``ontology.allowed_hosts`` in its YAML, as for an in-house
    mirror), and a job runner that keeps records."""
    from src.api.services.training_manager import TrainingManager
    from src.config import server_settings
    import src.ontology.settings as settings_module

    intake = tmp_path / "intake"
    intake.mkdir()
    monkeypatch.setenv(server_settings.ENV_SOURCES_DIR, str(root))
    monkeypatch.setenv(server_settings.ENV_INTAKE_DIR, str(intake))
    yaml = tmp_path / "deployment.yaml"
    yaml.write_text("ontology:\n  allowed_hosts: [\"127.0.0.1\"]\n")
    monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", yaml)
    manager = TrainingManager()
    records = tmp_path / "records"
    manager.open_records(records)
    monkeypatch.setattr(source_acquisition, "training_manager", manager)
    try:
        yield {"root": root, "intake": intake, "manager": manager, "records": records}
    finally:
        manager.end_running_jobs()


def _saved(urls: Dict[str, List[str]]) -> None:
    """Source URLs saved and applied through the settings' one writer."""
    from src.config.deployment_settings import KEY_SOURCE_URLS
    from src.utils import settings_store

    assert settings_store.save({KEY_SOURCE_URLS: urls}).saved
    assert KEY_SOURCE_URLS in settings_store.apply_saved(keys=[KEY_SOURCE_URLS]).applied_keys


def _until(what, predicate, timeout: float = 60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError(f"{what} did not happen in {timeout} s")


def _ended(manager, job_id: str) -> Dict:
    return _until(f"job {job_id} ending", lambda: (
        lambda s: s if s and s["status"] in _ENDED else None)(manager.job_status(job_id)),
        timeout=120)


def _receiving(manager, job_id: str, role: str) -> Dict:
    """The job's progress once `role`'s bytes have begun to arrive."""
    def seen():
        progress = (manager.job_status(job_id) or {}).get("progress") or {}
        if progress.get("stage") == "receiving" and progress.get("role") == role \
                and (progress.get("done") or 0) > 0:
            return progress
        return None
    return _until(f"{role} receiving", seen)


class TestThroughTheRunner:

    def test_a_cancel_during_a_slow_body(self, http, service):
        """A05, A08: Cancel on a Get whose MONDO arrives slowly: the job ends
        cancelled (its child's own exit), with no staging, nothing published,
        and the OWL address after it never tried."""
        body = (FIXTURE / "mondo.obo").read_bytes() * 40
        http.routes["/mondo.obo"] = ("slow", body, len(body), 0.05)
        http.routes["/mondo.owl"] = ("file", b'<?xml version="1.0"?><rdf:RDF/>')
        _saved({"mondo": [f"{http.base}/mondo.obo", f"{http.base}/mondo.owl"]})
        manager, root = service["manager"], service["root"]

        started = source_acquisition.start([RequestItem("mondo", "configured")])
        assert started["success"], started
        job_id = started["job_id"]
        _receiving(manager, job_id, "mondo")
        assert (root / ".incoming" / job_id).is_dir()
        cancelled = manager.cancel_job(job_id)

        assert cancelled["success"], cancelled
        status = manager.job_status(job_id)
        assert (status["status"], status["exit_code"]) == ("cancelled", 130), status
        assert not status["after_publish"]
        assert not (root / ".incoming" / job_id).exists(), "the staging was left"
        assert source_store.list_store(root) == []
        assert "/mondo.owl" not in http.requests, "the next URL was tried after the cancel"
        assert "Cancelled" in "\n".join(manager.get_log("sources", job_id)["lines"])

    def test_a_cancel_while_the_child_starts_is_a_cancel(self, http, service):
        """The runner starts the child with SIGINT held; the child builds its
        JobProgress first, so a cancel that lands while it starts ends it with
        its cancelled exit, before it stages or fetches anything."""
        http.routes["/hp.obo"] = ("file", (FIXTURE / "hp.obo").read_bytes())
        manager, root = service["manager"], service["root"]
        started = source_acquisition.start([RequestItem("hpo", "url", url=f"{http.base}/hp.obo")])
        assert started["success"], started
        cancelled = manager.cancel_job(started["job_id"])

        assert cancelled["success"], cancelled
        status = manager.job_status(started["job_id"])
        assert (status["status"], status["exit_code"]) == ("cancelled", 130), status
        assert http.requests == [] and source_store.list_store(root) == []
        assert not (root / ".incoming" / started["job_id"]).exists()

    def test_the_progress_file_says_each_roles_level_and_its_bytes(self, http, service):
        """The child reports through the runner's progress file: while a file
        arrives, its role, the bytes received of the declared total (no total,
        no percentage); at the end, each role's level, reason, digest and
        size, and the stage ``published`` only when every file was kept."""
        hp = (FIXTURE / "hp.obo").read_bytes()
        http.routes["/hp.obo"] = ("slow", hp, len(hp), 0.1)
        http.routes["/phenotype.hpoa"] = ("file", HTML)
        manager, records = service["manager"], service["records"]

        started = source_acquisition.start([
            RequestItem("hpo", "url", url=f"{http.base}/hp.obo"),
            RequestItem("phenotype_hpoa", "url", url=f"{http.base}/phenotype.hpoa")])
        assert started["success"], started
        job_id = started["job_id"]
        during = _receiving(manager, job_id, "hpo")
        status = _ended(manager, job_id)

        assert (during["unit"], during["total"]) == ("bytes", len(hp))
        assert 0 < during["done"] <= len(hp)
        assert (status["status"], status["exit_code"]) == ("failed", 1)
        on_disk = json.loads((records / f"{job_id}.progress.json").read_text())
        assert on_disk == status["progress"]
        assert on_disk["format"] == "shepherd-job-progress/1" and on_disk["job_id"] == job_id
        items = on_disk["items"]
        assert items["hpo"] == {"level": "buildable", "reason": None, "sha256": _sha(hp),
                                "size_bytes": len(hp)}
        assert items["phenotype_hpoa"]["level"] == "received"
        assert "HTML page" in items["phenotype_hpoa"]["reason"]
        assert items["phenotype_hpoa"]["size_bytes"] == len(HTML)
        assert on_disk["stage"] != PUBLISHED and not status["after_publish"]

        http.routes["/phenotype.hpoa"] = ("file", (FIXTURE / "phenotype.hpoa").read_bytes())
        again = source_acquisition.retry(job_id)
        assert again["success"], again
        status = _ended(manager, again["job_id"])
        assert (status["status"], status["exit_code"]) == ("completed", 0), status
        assert status["progress"]["stage"] == PUBLISHED and status["after_publish"]
        assert set(status["progress"]["items"]) == {"phenotype_hpoa"}
        assert [item["role"] for item in status["inputs"]["items"]] == ["phenotype_hpoa"]

    def test_no_credential_or_signed_query_in_anything_the_job_leaves(self, http, service,
                                                                     caplog):
        """A06: one role kept through a chain that ends at an asset URL with a
        signed query, one refused at a redirect to a private address carrying
        one. The runner's log line, the record's inputs, the progress file,
        the child's log tail, the status, the receipts and the refusal words
        hold neither the signature nor the credential."""
        manager, records, root = service["manager"], service["records"], service["root"]
        hpo = _chain(http, "hp.obo", (FIXTURE / "hp.obo").read_bytes())
        http.routes["/obo/mondo.obo"] = ("redirect", PRIVATE_HOP)
        caplog.set_level("INFO", logger="src.api.services.training_manager")

        started = source_acquisition.start([
            RequestItem("hpo", "url", url=hpo),
            RequestItem("mondo", "url", url=f"{http.base}/obo/mondo.obo")])
        assert started["success"], started
        job_id = started["job_id"]
        status = _ended(manager, job_id)

        assert status["status"] == "failed", status
        tail = "\n".join(manager.get_log("sources", job_id)["lines"])
        record = (records / f"{job_id}.json").read_text()
        progress = (records / f"{job_id}.progress.json").read_text()
        receipts = json.dumps(_receipts(root))
        refusal = status["progress"]["items"]["mondo"]["reason"]
        # What each one says, so the checks below are not of empty text.
        assert f"Starting sources job {job_id}" in caplog.text
        recorded = {i["role"]: i for i in json.loads(record)["inputs"]["items"]}
        assert recorded["hpo"]["urls"] == [hpo]
        assert "MONDO: not kept" in tail and "HPO: kept" in tail
        assert "10.255.255.1" in tail, "the refused hop is named, without its query"
        assert "refused" in refusal
        for name, said in {"log line": caplog.text, "record": record, "progress": progress,
                           "log tail": tail, "status": json.dumps(status),
                           "receipts": receipts, "refusal": refusal}.items():
            for secret in SECRETS:
                assert secret not in said, (name, secret)

    def test_a_saved_url_changed_during_a_job_changes_nothing_about_it(self, http, service):
        """A03 with a real job: the URLs saved while a job runs reach the next
        job, never the running one (its command line and record were resolved
        once, at its start)."""
        mondo = (FIXTURE / "mondo.obo").read_bytes()
        hp = (FIXTURE / "hp.obo").read_bytes()
        http.routes["/one/mondo.obo"] = ("slow", mondo, len(mondo), 0.05)
        http.routes["/one/hp.obo"] = ("file", hp)
        http.routes["/two/mondo.obo"] = ("file", mondo)
        http.routes["/two/hp.obo"] = ("file", hp)
        _saved({"mondo": [f"{http.base}/one/mondo.obo"], "hpo": [f"{http.base}/one/hp.obo"]})
        manager, root = service["manager"], service["root"]
        items = [RequestItem("mondo", "configured"), RequestItem("hpo", "configured")]

        first = source_acquisition.start(items)
        assert first["success"], first
        _receiving(manager, first["job_id"], "mondo")
        _saved({"mondo": [f"{http.base}/two/mondo.obo"], "hpo": [f"{http.base}/two/hp.obo"]})
        status = _ended(manager, first["job_id"])

        assert status["status"] == "completed", status
        assert http.requests == ["/one/mondo.obo", "/one/hp.obo"]
        assert [i["urls"] for i in status["inputs"]["items"]] == [
            [f"{http.base}/one/mondo.obo"], [f"{http.base}/one/hp.obo"]]
        locators = {e.role: e.receipts[0].locator for e in source_store.list_store(root)}
        assert locators == {"mondo": f"{http.base}/one/mondo.obo",
                            "hpo": f"{http.base}/one/hp.obo"}

        second = source_acquisition.start(items)
        assert second["success"], second
        status = _ended(manager, second["job_id"])
        assert status["status"] == "completed", status
        assert http.requests[2:] == ["/two/mondo.obo", "/two/hp.obo"]
        assert [i["urls"] for i in status["inputs"]["items"]] == [
            [f"{http.base}/two/mondo.obo"], [f"{http.base}/two/hp.obo"]]


# ---------------------------------------------------------------------------
class TestAnOrphanedJob:
    """A job whose service is gone (`JobOrphaned`) publishes nothing more."""

    def test_the_child_of_a_service_that_is_gone_stops_before_anything(self, http, root):
        http.routes["/hp.obo"] = ("file", (FIXTURE / "hp.obo").read_bytes())
        env = {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}
        # The runner it names is not its parent: the service that started it
        # is gone, and it was adopted.
        env[OWNER_ENV] = "999999999"
        progress = root.parent / f"{JOB}.progress.json"
        done = subprocess.run(
            [sys.executable, str(SCRIPT), "--sources-dir", str(root), "--job-id", JOB,
             "--progress-file", str(progress), "--allowed-host", "127.0.0.1",
             f"hpo={http.base}/hp.obo"],
            cwd=str(REPO), env=env, capture_output=True, text=True, timeout=120)

        assert done.returncode == 130, done.stdout + done.stderr
        assert "is gone" in done.stdout
        assert http.requests == [] and source_store.list_store(root) == []
        assert not (root / ".incoming" / JOB).exists()

    def test_the_parent_is_checked_immediately_before_each_publish(self, root, monkeypatch,
                                                                   tmp_path):
        """The service dies while a file is checked: the check that comes
        right before its publish stops the job, and nothing is published."""
        progress = JobProgress(tmp_path / f"{JOB}.progress.json")
        real = acquire_module.verify_source

        def service_dies_during_the_check(role, path):
            verified = real(role, path)
            monkeypatch.setattr(os, "getppid", lambda: 1)
            return verified

        monkeypatch.setattr(acquire_module, "verify_source", service_dies_during_the_check)
        with pytest.raises(JobOrphaned):
            acquire(root, [AcquireItem("hpo", "server_file", path=FIXTURE / "hp.obo")],
                    job_id=JOB, policy=POLICY, progress=progress)
        assert source_store.list_store(root) == []
        assert not (root / ".incoming" / JOB).exists()


class TestAReleaseRetry:
    """**A release Get and its Retry through the job runner** (KG K01 commit 4, BACKLOG 123, 2026-12-20; the
    K01-K03 design, D1.6, P2-3): the Get's plan takes the configured source's release address and records it;
    after the configured URL changed (either slot may change it), Retry fetches from the recorded address, never
    from the settings in effect, and says it."""

    def test_a_retry_after_the_configured_url_changed_uses_the_recorded_address(self, http, service,
                                                                                 monkeypatch):
        import src.ontology.settings as settings_module

        manager, root = service["manager"], service["root"]
        first_latest, second_latest = f"{http.base}/one/hp.obo", f"{http.base}/two/hp.obo"
        recorded = f"{http.base}/one/hp/releases/2026-09-01/hp.obo"
        monkeypatch.setattr(settings_module, "RELEASE_ADDRESSES", {"hpo": {
            first_latest: f"{http.base}/one/hp/releases/{{release}}/hp.obo",
            second_latest: f"{http.base}/two/hp/releases/{{release}}/hp.obo"}})
        _saved({"hpo": [first_latest]})

        started = source_acquisition.start([RequestItem("hpo", "release", release="2026-09-01")])
        assert started["success"], started
        status = _ended(manager, started["job_id"])
        assert status["status"] == "failed" and http.requests == ["/one/hp/releases/2026-09-01/hp.obo"]
        assert status["inputs"]["items"] == [{"role": "hpo", "choice": "release", "release": "2026-09-01",
                                              "urls": [recorded], "address": "configured", "retry_of": None}]

        _saved({"hpo": [second_latest]})
        http.routes["/one/hp/releases/2026-09-01/hp.obo"] = ("file", (FIXTURE / "hp.obo").read_bytes())
        again = source_acquisition.retry(started["job_id"])
        assert again["success"] and again["release_addresses"] == {"hpo": recorded}, again
        status = _ended(manager, again["job_id"])

        assert status["status"] == "completed", status
        assert http.requests == ["/one/hp/releases/2026-09-01/hp.obo"] * 2, "never the address in effect"
        assert status["inputs"]["items"] == [{"role": "hpo", "choice": "release", "release": "2026-09-01",
                                              "urls": [recorded], "address": "recorded",
                                              "retry_of": started["job_id"]}]
        [receipt] = _receipts(root)
        assert (receipt["release"], receipt["release_request"], receipt["locator"]) == (
            "2026-09-01", "2026-09-01", recorded)
        assert not (root / ".incoming" / again["job_id"]).exists()

