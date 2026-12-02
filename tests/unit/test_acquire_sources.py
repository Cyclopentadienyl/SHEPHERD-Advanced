"""
The acquisition: the checks by level, the batch, the command and the service.
=============================================================================
`src/kg/acquire.py`, `scripts/acquire_sources.py` and
`src/api/services/source_acquisition.py` (the Datasets round, INTERFACE_SPEC
§2.5, §2.6). The real-socket transfers are in
`tests/integration/test_acquire_http.py`; these are the parts around them:

- **`verify_source` by level**: each fixture file reaches ``buildable`` as its
  role (A04); an HTML page, the wrong ontology, imports, unparsable bytes, an
  empty file and one over its limit are refused at the level each reaches;
- **a batch** copies an import-folder file (never moves or links it), keeps a
  sent file only from the job's own staging, removes the staging on every way
  out, and keeps going after one item fails;
- **the command's arguments**: a credential in a URL, a relative path, a role
  given a file and a URL, an unknown role: exit 2 with nothing done, and no
  credential repeated;
- **the service's snapshot** (`_plan`): resolved once, from every layer, each
  URL checked, so a legacy YAML URL carrying credentials is refused for a job
  (A06), a saved URL changed after the plan changes nothing about it and the
  next plan takes it (A03), an import-folder file is found by its role's
  kind, and Check takes only a file with no receipt;
- **through the job runner** (`start` and `retry` over
  `TrainingManager.start_data_job` and `job_status`, the ``sources`` job
  type): a Get is one data job that keeps its files, and Retry is a new job
  from the record's choices; the real-socket runs (a cancel, the progress
  file, A03, A06) are in the integration file.

Module: tests/unit/test_acquire_sources.py
"""
from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("pronto")

from src.api.services import source_acquisition  # noqa: E402
from src.api.services.source_acquisition import AcquisitionRefused, RequestItem  # noqa: E402
from src.config import server_settings  # noqa: E402
from src.kg import source_store  # noqa: E402
from src.kg.acquire import AcquireItem, acquire, verify_source  # noqa: E402
from src.kg.source_store import SourceRefused  # noqa: E402
from src.ontology.download import DestinationPolicy  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests" / "fixtures" / "sources"
SCRIPT = REPO / "scripts" / "acquire_sources.py"
FILES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
         "genes_to_phenotype": "genes_to_phenotype.txt"}
POLICY = DestinationPolicy(allowed_hosts=("127.0.0.1",), proxies={})


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def root(tmp_path):
    directory = tmp_path / "sources"
    directory.mkdir()
    return directory


# ---------------------------------------------------------------------------
class TestVerifySourceByLevel:

    @pytest.mark.parametrize("role", list(FILES))
    def test_each_fixture_file_is_buildable_as_its_role(self, role):
        path = FIXTURE / FILES[role]
        verified = verify_source(role, path)
        assert verified.level == "buildable" and verified.filename == FILES[role]
        assert verified.sha256 == _sha(path) and verified.size_bytes == path.stat().st_size

    def test_what_the_check_counts(self):
        assert verify_source("hpo", FIXTURE / "hp.obo").counts == {"terms": 12}
        # The fixture's 24 annotation rows; its header line names the columns and is not
        # one (A20, T08 2026-11-30: the receipt said "Rows 25").
        assert verify_source("phenotype_hpoa", FIXTURE / "phenotype.hpoa").counts == {
            "rows": 24, "rows_with_hp_id": 24}
        assert verify_source("genes_to_phenotype",
                             FIXTURE / "genes_to_phenotype.txt").counts == {
            "rows": 21, "rows_with_hp_id": 21}

    def test_an_owl_file_is_named_as_owl(self, tmp_path):
        owl = tmp_path / "m.owl"
        owl.write_text(
            '<?xml version="1.0"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"'
            ' xmlns:owl="http://www.w3.org/2002/07/owl#">\n'
            '<owl:Ontology rdf:about="http://purl.obolibrary.org/obo/mondo.owl"/>\n'
            '<owl:Class rdf:about="http://purl.obolibrary.org/obo/MONDO_0000001"/>\n</rdf:RDF>\n')
        verified = verify_source("mondo", owl)
        assert (verified.form, verified.filename) == ("owl", "mondo.owl")

    @pytest.mark.parametrize("role,content,level,words", [
        ("mondo", b"<!DOCTYPE html><html>no</html>", "received", "HTML page"),
        ("hpo", b"just some text\n", "received", "neither an OBO nor an OWL"),
        ("mondo", (FIXTURE / "hp.obo").read_bytes(), "format_ok", "not the MONDO ontology"),
        ("hpo", b"format-version: 1.2\nontology: hp\nimport: http://example.org/x.owl\n\n"
                b"[Term]\nid: HP:0000001\nname: All\n", "format_ok", "declares imports"),
        ("phenotype_hpoa", b"<html>", "received", "HTML page"),
        ("genes_to_phenotype", (FIXTURE / "phenotype.hpoa").read_bytes(), "received",
         "disease annotation file"),
        ("phenotype_hpoa", b"#only a comment\n", "format_ok", "no annotation row"),
        ("hpo", b"", None, "empty"),
    ], ids=["html-ontology", "not-obo", "hp-as-mondo", "imports", "html-annotation",
            "diseases-as-genes", "no-rows", "empty"])
    def test_each_refusal_keeps_the_level_reached(self, tmp_path, role, content, level, words):
        path = tmp_path / "file"
        path.write_bytes(content)
        with pytest.raises(SourceRefused) as caught:
            verify_source(role, path)
        assert caught.value.level_reached == level
        assert words in caught.value.reason
        assert str(path) not in caught.value.reason, "a progress line names no server path"

    def test_a_refusal_after_the_bytes_arrived_says_how_much_arrived(self, tmp_path):
        path = tmp_path / "file"
        path.write_bytes(b"<!DOCTYPE html>" + b" " * 35_800_000)
        with pytest.raises(SourceRefused) as caught:
            verify_source("phenotype_hpoa", path)
        assert caught.value.reason.startswith("Received 35.8 MB; this is an HTML page")

    def test_a_policy_refusal_says_what_the_server_fetches_truly(self):
        """A20 (T08, 2026-11-30): a loopback fixture refused by the destination policy read
        "only public http and https addresses are fetched", untrue where an administrator
        allows a host; the words say both, and name no setting (INTERFACE_SPEC §6 q. 2)."""
        from types import SimpleNamespace

        from src.kg.acquire import _fetch_words

        said = _fetch_words([SimpleNamespace(reason="refused_by_policy", outcome=None,
                                             status=None)])
        assert said == ("Nothing was received: the address or a redirect is refused: only "
                        "public addresses and hosts an administrator allowed are fetched."), said
        # Whole in Sources' lead, which keeps 140 characters (DS-9).
        assert len(f"Not kept. {said}") <= 140
        assert "allowed_hosts" not in said and "yaml" not in said.lower()

    def test_a_limit_is_said_as_the_page_says_it(self, tmp_path, monkeypatch):
        """A22 audit (2026-11-30): a refusal said a limit by its own rule ("250.0 MB") beside
        the page's "Up to 250 MB."; both say sizes by the one rule (`file_modes.size_words`)."""
        from src.utils import file_modes
        from src.webui.components import renderers

        assert renderers.size_words is file_modes.size_words
        monkeypatch.setitem(source_store.SIZE_LIMITS, "hpo", 250 * source_store.MB)
        path = tmp_path / "hp.obo"
        with path.open("wb") as handle:
            handle.truncate(250 * source_store.MB + 1)
        with pytest.raises(SourceRefused) as caught:
            verify_source("hpo", path)
        assert caught.value.reason == ("The file is 250 MB, more than the 250 MB a HPO file "
                                       "may be."), caught.value.reason

    def test_a_file_over_its_limit_is_refused_before_it_is_read(self, tmp_path, monkeypatch):
        monkeypatch.setitem(source_store.SIZE_LIMITS, "hpo", 100)
        path = tmp_path / "hp.obo"
        path.write_bytes((FIXTURE / "hp.obo").read_bytes())
        with pytest.raises(SourceRefused, match="more than the 100 bytes") as caught:
            verify_source("hpo", path)
        assert caught.value.level_reached is None


# ---------------------------------------------------------------------------
class TestABatch:

    def test_import_folder_files_are_copied_and_kept(self, root, tmp_path):
        intake = tmp_path / "intake"
        intake.mkdir()
        items = []
        for role, name in FILES.items():
            (intake / name).write_bytes((FIXTURE / name).read_bytes())
            items.append(AcquireItem(role, "server_file", path=intake / name, locator=name))
        results = acquire(root, items, job_id="sources-1", policy=POLICY)

        assert [r.role for r in results] == ["mondo", "hpo", "phenotype_hpoa",
                                             "genes_to_phenotype"], "role order"
        assert all(r.kept for r in results)
        for name in FILES.values():
            assert (intake / name).stat().st_nlink == 1, "a user's file was linked"
            assert (intake / name).read_bytes() == (FIXTURE / name).read_bytes()
        assert not (root / ".incoming" / "sources-1").exists()

    def test_one_failure_does_not_stop_the_others(self, root, tmp_path):
        bad = tmp_path / "bad.hpoa"
        bad.write_bytes(b"<html>")
        results = acquire(root, [
            AcquireItem("phenotype_hpoa", "server_file", path=bad),
            AcquireItem("hpo", "server_file", path=FIXTURE / "hp.obo"),
        ], job_id="sources-1", policy=POLICY)
        assert [(r.role, r.kept, r.level) for r in results] == [
            ("hpo", True, "buildable"), ("phenotype_hpoa", False, "received")]
        assert [e.role for e in source_store.list_store(root)] == ["hpo"]

    def test_a_sent_file_is_kept_only_from_the_jobs_own_staging(self, root, tmp_path):
        outside = tmp_path / "elsewhere.obo"
        outside.write_bytes((FIXTURE / "hp.obo").read_bytes())
        [result] = acquire(root, [AcquireItem("hpo", "upload", path=outside, locator="hp.obo")],
                           job_id="sources-1", policy=POLICY)
        assert not result.kept and "own staging" in result.reason
        assert outside.exists() and source_store.list_store(root) == []

        staging = root / ".incoming" / "sources-2"
        staging.mkdir(parents=True)
        (staging / "hpo.sent").write_bytes((FIXTURE / "hp.obo").read_bytes())
        [result] = acquire(root, [AcquireItem("hpo", "upload", path=staging / "hpo.sent",
                                              locator="my hp.obo")],
                           job_id="sources-2", policy=POLICY)
        assert result.kept
        [receipt] = source_store.list_store(root)[0].receipts
        assert (receipt.method, receipt.locator) == ("upload", "my hp.obo")
        assert not staging.exists()

    def test_getting_a_file_again_never_vouches_for_a_kept_copy_that_changed(self, root):
        """Review fix DS-R3, the reviewer's case: MONDO kept, then changed in
        place without a change of size ("name:" to "nAme:"). Getting the right
        file again used to say it was kept, add a receipt saying "buildable"
        to the changed copy and drop the right one. Now that item is not kept,
        at the level it reached, with why; no receipt is added and the kept
        file is left as it is. Once the changed copy is moved out, the same
        Get keeps the right bytes."""
        item = AcquireItem("mondo", "server_file", path=FIXTURE / "mondo.obo")
        [first] = acquire(root, [item], job_id="sources-1", policy=POLICY)
        kept, right = first.stored.path, (FIXTURE / "mondo.obo").read_bytes()
        changed = right.replace(b"name:", b"nAme:", 1)
        assert changed != right and len(changed) == len(right)
        kept.chmod(0o644)
        kept.write_bytes(changed)

        [again] = acquire(root, [item], job_id="sources-2", policy=POLICY)
        assert (again.kept, again.level) == (False, "buildable")
        assert "does not match its digest" in again.reason
        assert "nothing was replaced" in again.reason
        [entry] = source_store.list_store(root)
        assert [r.job_id for r in entry.receipts] == ["sources-1"]
        assert kept.read_bytes() == changed, "the kept file was replaced"
        assert not (root / ".incoming" / "sources-2").exists()

        kept.unlink()  # the operator moves the changed copy out
        [third] = acquire(root, [item], job_id="sources-3", policy=POLICY)
        assert third.kept and kept.read_bytes() == right

    def test_getting_a_file_again_beside_a_receipt_that_cannot_be_read_is_not_kept(self, root):
        """Review fix R12S-3, the reviewer's probe: MONDO's only receipt holds a lone
        surrogate, so the store lists the file not usable and the page offers Get. Getting
        it again (or Check) returned kept, buildable and no reason, and added a receipt,
        while the store went on listing the file not usable. Now the item is not kept, at
        the level it reached, with the store's reason (naming that receipt) and its cause;
        nothing is added. Once that receipt is removed, the same Get keeps the file."""
        item = AcquireItem("mondo", "server_file", path=FIXTURE / "mondo.obo")
        [first] = acquire(root, [item], job_id="sources-1", policy=POLICY)
        [bad] = first.stored.path.parent.glob("receipt-*.json")
        doc = json.loads(bad.read_text())
        doc["declared_version"] = "bad\ud800text"
        bad.write_text(json.dumps(doc))
        [before] = source_store.list_store(root)
        assert not before.buildable

        adopt = AcquireItem("mondo", "adopted", path=first.stored.path)
        for again in acquire(root, [item], job_id="sources-2", policy=POLICY) + acquire(
                root, [adopt], job_id="sources-3", policy=POLICY):
            assert (again.kept, again.level, again.cause) == (
                False, "buildable", source_store.KEPT_RECEIPT_UNUSABLE), again
            # The fact and its consequence first, the receipt's own why after them (R12S-R3).
            assert again.reason.startswith(
                f"the copy kept as {first.sha256[:12]} is not usable while a receipt beside it "
                "cannot be used; no receipt was added; ")
            assert again.reason.endswith(f"the receipt {bad.name} cannot be read "
                                         "(declared_version is not text: character 3 is a "
                                         "lone surrogate)")
        [after] = source_store.list_store(root)
        assert after == before

        bad.unlink()  # the operator removes the receipt that cannot be read
        [third] = acquire(root, [item], job_id="sources-4", policy=POLICY)
        assert third.kept and third.stored.buildable

    def test_check_adopts_a_file_of_unknown_origin_where_it_is(self, root):
        """Check (``adopted``) publishes onto the file already there: the one
        way in whose name is always taken, so it always takes the hash of the
        kept file (DS-R3). The file is adopted in place, untouched."""
        data = (FIXTURE / "hp.obo").read_bytes()
        path = root / "hpo" / _sha(FIXTURE / "hp.obo") / "hp.obo"
        path.parent.mkdir(parents=True)
        path.write_bytes(data)
        inode = path.stat().st_ino

        [result] = acquire(root, [AcquireItem("hpo", "adopted", path=path)], job_id="sources-1",
                           policy=POLICY)
        assert result.kept, result.reason
        [entry] = source_store.list_store(root)
        assert entry.buildable and [r.method for r in entry.receipts] == ["adopted"]
        assert path.stat().st_ino == inode and path.read_bytes() == data

    def test_the_staging_is_removed_on_a_cancel_and_nothing_more_is_kept(self, root, monkeypatch):
        from src.kg import acquire as acquire_module

        calls = []
        real = acquire_module.verify_source

        def cancelled_on_the_second(role, path):
            calls.append(role)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return real(role, path)

        monkeypatch.setattr(acquire_module, "verify_source", cancelled_on_the_second)
        with pytest.raises(KeyboardInterrupt):
            acquire(root, [AcquireItem(r, "server_file", path=FIXTURE / n)
                           for r, n in FILES.items()], job_id="sources-1", policy=POLICY)
        assert [e.role for e in source_store.list_store(root)] == ["mondo"]
        assert not (root / ".incoming" / "sources-1").exists()

    # --- A file named by its digest elsewhere (the package round, 2026-12-01) -------------
    def test_bytes_other_than_the_digest_expected_are_refused_at_received(self, root):
        """`AcquireItem.expect_sha256` (a package's source file, by its
        record): other bytes are another file, refused at ``received``
        before any reader parses them; nothing is kept and the staging goes."""
        from src.kg import acquire as acquire_module

        parsed = []
        real = acquire_module.verify_source
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(acquire_module, "verify_source",
                          lambda role, path: parsed.append(role) or real(role, path))
            [refused] = acquire(root, [AcquireItem("hpo", "server_file", path=FIXTURE / "hp.obo",
                                                   expect_sha256="0" * 64)],
                                job_id="sources-1", policy=POLICY)
        assert (refused.kept, refused.level) == (False, "received")
        assert "its bytes are not the digest it was named by, so it is not kept" in refused.reason
        assert parsed == [] and source_store.list_store(root) == []
        assert not (root / ".incoming" / "sources-1").exists()
        [kept] = acquire(root, [AcquireItem("hpo", "server_file", path=FIXTURE / "hp.obo",
                                            expect_sha256=_sha(FIXTURE / "hp.obo"))],
                         job_id="sources-2", policy=POLICY)
        assert kept.kept, kept.reason

    def test_a_fifo_where_a_file_was_named_is_refused_at_once(self, root, tmp_path):
        """The import folder's copy opens without blocking
        (`fingerprint.open_regular`): a FIFO no longer holds the data slot
        waiting for a writer that never comes."""
        import threading

        intake = tmp_path / "intake"
        intake.mkdir()
        os.mkfifo(intake / "hp.obo")
        results = []
        worker = threading.Thread(target=lambda: results.extend(acquire(
            root, [AcquireItem("hpo", "server_file", path=intake / "hp.obo")],
            job_id="sources-1", policy=POLICY)), daemon=True)
        worker.start()
        worker.join(20)
        assert not worker.is_alive(), "the copy blocked on a FIFO"
        [result] = results
        assert (result.kept, result.level) == (False, "none")
        assert result.reason == "Not received: this is not a regular file."

    def test_a_package_file_is_never_read_through_a_link_or_from_outside(self, root, tmp_path):
        package = tmp_path / "package" / "sources"
        package.mkdir(parents=True)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "hp.obo").write_bytes((FIXTURE / "hp.obo").read_bytes())
        (package / "hp.obo").symlink_to(elsewhere / "hp.obo")
        within = (tmp_path / "package").resolve()
        [linked] = acquire(root, [AcquireItem("hpo", "server_file", path=package / "hp.obo",
                                              within=within, follow_links=False)],
                           job_id="sources-1", policy=POLICY)
        assert linked.reason == ("Not received: the name is a link, and a link is not followed "
                                 "here.")
        [outside] = acquire(root, [AcquireItem("hpo", "server_file", path=package / "hp.obo",
                                               within=within)],
                            job_id="sources-2", policy=POLICY)
        assert outside.reason == "Not received: the file lies outside the folder it was named in."
        # The import folder's own links (no `within`, links followed) are read, as before.
        [followed] = acquire(root, [AcquireItem("hpo", "server_file", path=package / "hp.obo")],
                             job_id="sources-3", policy=POLICY)
        assert followed.kept, followed.reason
        assert source_store.list_store(root)[0].receipts[0].locator == "hp.obo"

    def test_a_role_twice_or_an_unknown_role_is_refused_before_anything(self, root):
        with pytest.raises(ValueError, match="twice"):
            acquire(root, [AcquireItem("hpo", "server_file", path=FIXTURE / "hp.obo")] * 2,
                    job_id="sources-1", policy=POLICY)
        with pytest.raises(ValueError, match="not a source role"):
            acquire(root, [AcquireItem("go", "server_file", path=FIXTURE / "hp.obo")],
                    job_id="sources-1", policy=POLICY)
        assert list(root.iterdir()) == []


# ---------------------------------------------------------------------------
def _command(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=str(REPO),
                          capture_output=True, text=True, timeout=120)


class TestTheCommand:

    @pytest.mark.parametrize("items,words", [
        (["mondo=https://reader:hunter2@purl.example/mondo.obo"], "user name or password"),
        (["mondo=https://purl.example/mondo.obo?token=hunter2"], "a query"),
        (["mondo=relative/mondo.obo"], "absolute path"),
        (["mondo=/abs/a.obo", "mondo=https://purl.example/mondo.obo"], "not all URLs"),
        (["go=https://purl.example/go.obo"], "not a source role"),
        (["mondo"], "not a source"),
    ], ids=["credentials", "query", "relative", "mixed", "role", "malformed"])
    def test_an_argument_it_cannot_act_on_is_exit_2_with_nothing_done(self, root, items, words):
        done = _command("--sources-dir", str(root), *items)
        assert done.returncode == 2, done.stdout + done.stderr
        assert words in done.stderr and "Nothing was done" in done.stderr
        assert "hunter2" not in done.stdout + done.stderr
        assert list(root.iterdir()) == []

    def test_kept_is_0_and_not_kept_is_1(self, root, tmp_path):
        done = _command("--sources-dir", str(root), f"hpo={FIXTURE / 'hp.obo'}")
        assert done.returncode == 0, done.stdout + done.stderr
        assert "HPO: kept" in done.stdout
        bad = tmp_path / "bad.hpoa"
        bad.write_bytes(b"<html>")
        done = _command("--sources-dir", str(root), f"phenotype_hpoa={bad}",
                        f"mondo={FIXTURE / 'mondo.obo'}")
        assert done.returncode == 1
        assert "MONDO: kept" in done.stdout and "Disease annotations: not kept" in done.stdout

    def test_a_refusal_by_its_cause_gives_the_pages_way_forward(self, root):
        """Review fix R12S-R4 (2026-12-01): R12S-4 moved the way forward out of the store's
        words and into the Sources page, chosen by the refusal's cause, and this command,
        which an operator runs by hand (the deployment guides' "Getting the files"), went on
        printing the store's fact alone: a kept copy that differs, or a receipt beside it
        that cannot be used, and nothing to do about it. Now it chooses the same way forward
        by `ItemResult.cause`, from the one table the page reads
        (`source_store.REMOVE_BY_CAUSE`, `source_store.way_forward`)."""
        source = FIXTURE / "hp.obo"
        assert _command("--sources-dir", str(root), f"hpo={source}").returncode == 0
        [kept] = (root / "hpo").glob("*/hp.obo")
        right = kept.read_bytes()
        kept.chmod(0o644)
        kept.write_bytes(right.replace(b"name:", b"nAme:", 1))  # damaged, the same size

        def said() -> str:
            done = _command("--sources-dir", str(root), f"hpo={source}")
            assert done.returncode == 1, done.stdout + done.stderr
            [line] = [each for each in done.stdout.splitlines() if each.startswith("HPO: ")]
            return line

        line = said()
        assert line.startswith("HPO: not kept (buildable). the copy kept as ")
        assert line.endswith("; nothing was replaced. Remove that copy from the source files "
                             "folder, then retry."), line
        assert line.endswith(source_store.way_forward(source_store.KEPT_COPY_DIFFERS))

        kept.write_bytes(right)
        [receipt] = kept.parent.glob("receipt-*.json")
        doc = json.loads(receipt.read_text())
        doc["declared_version"] = "bad\ud800text"
        receipt.chmod(0o644)
        receipt.write_text(json.dumps(doc))
        line = said()
        assert f"the receipt {receipt.name} cannot be read" in line
        assert line.endswith(". Remove that receipt from the source files folder, then "
                             "retry."), line
        assert line.endswith(source_store.way_forward(source_store.KEPT_RECEIPT_UNUSABLE))

    def test_a_sources_dir_that_is_not_a_folder_is_exit_2(self, tmp_path):
        done = _command("--sources-dir", str(tmp_path / "missing"), f"hpo={FIXTURE / 'hp.obo'}")
        assert done.returncode == 2

    def test_a_path_in_the_store_is_a_check_and_one_in_the_staging_is_sent(self, root):
        spec = importlib.util.spec_from_file_location("acquire_sources_cli", SCRIPT)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        digest = "a" * 64
        items, defaults = cli.plan([
            f"hpo={root / 'hpo' / digest / 'hp.obo'}",
            f"mondo={root / '.incoming' / 'sources-1' / 'mondo.sent'}",
            f"phenotype_hpoa={FIXTURE / 'phenotype.hpoa'}",
            "genes_to_phenotype=default",
        ], root=root, job_id="sources-1", names={"mondo": "my.obo"})
        assert defaults is True
        assert [(i.role, i.method, i.locator) for i in items] == [
            ("mondo", "upload", "my.obo"), ("hpo", "adopted", None),
            ("phenotype_hpoa", "server_file", None), ("genes_to_phenotype", "download", None)]


# ---------------------------------------------------------------------------
class _Settings:
    """What `load_ontology_settings` gives, for the snapshot tests."""

    def __init__(self, sources, allowed=()):
        self.sources, self.allowed_hosts = dict(sources), tuple(allowed)
        self.url_layers = {role: "deployment.yaml" for role in sources}

    def urls_for(self, role):
        return tuple(self.sources.get(role, ()))


@pytest.fixture
def service(root, tmp_path, monkeypatch):
    """The service's settings: a source files folder and an import folder."""
    intake = tmp_path / "intake"
    intake.mkdir()
    monkeypatch.setenv(server_settings.ENV_SOURCES_DIR, str(root))
    monkeypatch.setenv(server_settings.ENV_INTAKE_DIR, str(intake))
    return {"root": root, "intake": intake}


def _with_settings(monkeypatch, settings):
    import src.ontology.settings as settings_module

    monkeypatch.setattr(settings_module, "load_ontology_settings",
                        lambda config_path=None: settings)


class TestTheSnapshot:

    def test_the_plan_is_the_childs_command_line_and_the_records_inputs(self, service, monkeypatch):
        _with_settings(monkeypatch, _Settings(
            {"mondo": ("https://purl.example/mondo.obo", "https://purl.example/mondo.owl")},
            allowed=("mirror.internal",)))
        (service["intake"] / "hp.obo").write_bytes((FIXTURE / "hp.obo").read_bytes())
        plan = source_acquisition._plan([
            RequestItem("hpo", "server_file", intake_name="hp.obo"),
            RequestItem("mondo", "configured"),
            RequestItem("phenotype_hpoa", "url", url="https://mirror.internal/p.hpoa"),
        ], job_id="sources-20261129-000000-abcdef")

        root = service["root"]
        assert plan.args == [
            "--sources-dir", str(root), "--allowed-host", "mirror.internal",
            "mondo=https://purl.example/mondo.obo", "mondo=https://purl.example/mondo.owl",
            f"hpo={service['intake'] / 'hp.obo'}", "phenotype_hpoa=https://mirror.internal/p.hpoa"]
        assert plan.inputs == {
            "sources_dir": str(root), "allowed_hosts": ["mirror.internal"],
            "items": [
                {"role": "mondo", "choice": "configured", "layer": "deployment.yaml",
                 "urls": ["https://purl.example/mondo.obo", "https://purl.example/mondo.owl"]},
                {"role": "hpo", "choice": "server_file", "intake_name": "hp.obo"},
                {"role": "phenotype_hpoa", "choice": "url",
                 "urls": ["https://mirror.internal/p.hpoa"]},
            ]}
        json.dumps(plan.inputs)  # plain data
        assert plan.staging == root / ".incoming" / "sources-20261129-000000-abcdef"
        assert not plan.staging.exists(), "planning moves or creates nothing"

    def test_a_legacy_yaml_url_with_credentials_is_refused_for_a_job(self, service, monkeypatch):
        """A06: the build's own download still reads the YAML as it did, and a
        job snapshot refuses what the source-URL rule refuses."""
        _with_settings(monkeypatch, _Settings(
            {"mondo": ("https://reader:hunter2@purl.example/mondo.obo",)}))
        with pytest.raises(AcquisitionRefused) as caught:
            source_acquisition._plan([RequestItem("mondo", "configured")], job_id="sources-1")
        assert "user name or password" in str(caught.value)
        assert "hunter2" not in str(caught.value) and "reader" not in str(caught.value)

    def test_a_saved_url_changed_after_the_plan_changes_nothing_about_it(self, service):
        """A03 at the snapshot: the plan holds the URLs it resolved, and the
        next plan takes the one saved since (the real settings file, through
        its one writer; a URL waits for nothing to apply)."""
        from src.config.deployment_settings import KEY_SOURCE_URLS
        from src.utils import settings_store

        def saved(url):
            assert settings_store.save({KEY_SOURCE_URLS: {"hpo": [url]}}).saved
            assert KEY_SOURCE_URLS in settings_store.apply_saved(keys=[KEY_SOURCE_URLS]).applied_keys

        first_url, second_url = "https://one.example/hp.obo", "https://two.example/hp.obo"
        saved(first_url)
        first = source_acquisition._plan([RequestItem("hpo", "configured")], job_id="sources-1")
        before = list(first.args)
        saved(second_url)
        second = source_acquisition._plan([RequestItem("hpo", "configured")], job_id="sources-2")

        assert first.args == before and f"hpo={first_url}" in first.args
        assert f"hpo={second_url}" in second.args and f"hpo={first_url}" not in second.args
        assert first.inputs["items"][0]["layer"] == "settings"

    def test_an_import_folder_file_is_found_by_its_roles_kind(self, service):
        (service["intake"] / "cases.json").write_text("{}")
        (service["intake"] / "notes.txt").write_text("a gene file by its suffix")
        with pytest.raises(AcquisitionRefused, match="not an import source"):
            source_acquisition._plan([RequestItem("hpo", "server_file", intake_name="cases.json")],
                                     job_id="sources-1")
        plan = source_acquisition._plan(
            [RequestItem("genes_to_phenotype", "server_file", intake_name="notes.txt")],
            job_id="sources-1")
        assert plan.args[-1] == f"genes_to_phenotype={service['intake'] / 'notes.txt'}"

    def test_check_takes_only_a_file_with_no_receipt(self, service):
        root = service["root"]
        data = (FIXTURE / "hp.obo").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        (root / "hpo" / digest).mkdir(parents=True)
        (root / "hpo" / digest / "hp.obo").write_bytes(data)
        plan = source_acquisition._plan([RequestItem("hpo", "adopted", sha256=digest)],
                                        job_id="sources-1")
        assert plan.args[-1] == f"hpo={root / 'hpo' / digest / 'hp.obo'}"
        assert plan.inputs["items"] == [{"role": "hpo", "choice": "adopted", "sha256": digest}]

        acquire(root, [AcquireItem("hpo", "adopted", path=root / "hpo" / digest / "hp.obo")],
                job_id="sources-1", policy=POLICY)
        with pytest.raises(AcquisitionRefused, match="already checked"):
            source_acquisition._plan([RequestItem("hpo", "adopted", sha256=digest)],
                                     job_id="sources-2")
        with pytest.raises(AcquisitionRefused, match="No hpo file"):
            source_acquisition._plan([RequestItem("hpo", "adopted", sha256="b" * 64)],
                                     job_id="sources-2")

    @pytest.mark.parametrize("items,words", [
        ([], "No file is chosen"),
        ([RequestItem("hpo", "configured"), RequestItem("hpo", "url", url="https://a.example/x")],
         "chosen twice"),
        ([RequestItem("go", "configured")], "not a source role"),
        ([RequestItem("hpo", "telepathy")], "not a way to get a file"),
        ([RequestItem("hpo", "url", url="ftp://a.example/hp.obo")], "scheme"),
    ])
    def test_a_batch_that_cannot_start(self, service, items, words):
        with pytest.raises(AcquisitionRefused, match=words):
            source_acquisition._plan(items, job_id="sources-1")

    def test_no_source_files_folder_no_plan(self, monkeypatch):
        monkeypatch.delenv(server_settings.ENV_SOURCES_DIR, raising=False)
        with pytest.raises(AcquisitionRefused, match=server_settings.NO_SOURCES_FOLDER):
            source_acquisition._plan([RequestItem("hpo", "configured")], job_id="sources-1")


# ---------------------------------------------------------------------------
# Through the job runner: `TrainingManager.new_job_id`, `start_data_job` and
# `job_status` (INTERFACE_SPEC §2.7), with the runner's ``sources`` job type.
# ---------------------------------------------------------------------------
@pytest.fixture
def runner(monkeypatch):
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


class TestThroughTheRunner:

    def test_a_get_is_one_data_job_that_keeps_its_files(self, service, runner):
        for name in FILES.values():
            (service["intake"] / name).write_bytes((FIXTURE / name).read_bytes())
        started = source_acquisition.start(
            [RequestItem(role, "server_file", intake_name=name) for role, name in FILES.items()])
        assert started["success"], started
        status = _ended(runner, started["job_id"])

        assert status["status"] == "completed" and status["kind"] == "sources"
        assert {role: item["level"] for role, item in status["progress"]["items"].items()} == \
            {role: "buildable" for role in FILES}
        assert len(source_store.list_store(service["root"])) == 4
        assert not (service["root"] / ".incoming" / started["job_id"]).exists()
        said = json.dumps(status)
        assert "hunter2" not in said

    def test_retry_is_a_new_job_from_the_records_choices(self, service, runner, monkeypatch):
        """A08: a configured item takes the URLs configured now, a one-off URL
        is reused, an import-folder file is resolved again by its name, and a
        sent file asks to be sent again."""
        (service["intake"] / "phenotype.hpoa").write_bytes(b"<html>")
        _with_settings(monkeypatch, _Settings({"hpo": ("http://127.0.0.1:9/hp.obo",)},
                                              allowed=("127.0.0.1",)))
        first = source_acquisition.start([
            RequestItem("hpo", "configured"),
            RequestItem("mondo", "url", url="http://127.0.0.1:9/mondo.obo"),
            RequestItem("phenotype_hpoa", "server_file", intake_name="phenotype.hpoa"),
        ])
        assert first["success"], first
        assert _ended(runner, first["job_id"])["status"] == "failed"

        (service["intake"] / "phenotype.hpoa").write_bytes(
            (FIXTURE / "phenotype.hpoa").read_bytes())
        _with_settings(monkeypatch, _Settings({"hpo": ("http://127.0.0.1:10/hp.obo",)},
                                              allowed=("127.0.0.1",)))
        again = source_acquisition.retry(first["job_id"])
        assert again["success"], again
        assert again["job_id"] != first["job_id"]
        status = _ended(runner, again["job_id"])
        items = {item["role"]: item for item in status["inputs"]["items"]}
        assert items["hpo"]["urls"] == ["http://127.0.0.1:10/hp.obo"]
        assert items["mondo"]["urls"] == ["http://127.0.0.1:9/mondo.obo"]
        assert items["phenotype_hpoa"]["intake_name"] == "phenotype.hpoa"
        assert status["progress"]["items"]["phenotype_hpoa"]["level"] == "buildable"

    def test_retry_refuses_a_running_job_and_one_with_nothing_failed(self, service, runner):
        (service["intake"] / "hp.obo").write_bytes((FIXTURE / "hp.obo").read_bytes())
        started = source_acquisition.start([RequestItem("hpo", "server_file", intake_name="hp.obo")])
        _ended(runner, started["job_id"])
        refused = source_acquisition.retry(started["job_id"])
        assert not refused["success"] and "no failed item" in refused["error"]
        assert not source_acquisition.retry("sources-20990101-000000-abcdef")["success"]

    def test_retry_gets_again_a_file_that_was_checked_but_not_kept(self, service, runner):
        """SRC-R2. A file that reached ``buildable`` and then could not be
        kept (here another file is already kept under its digest's name; a
        full disk or a read-only folder refuses it alike) keeps the level it
        reached, with why it was not kept. It is a failed item: Retry gets it
        again, where it used to say the job had no failed item."""
        (service["intake"] / "hp.obo").write_bytes((FIXTURE / "hp.obo").read_bytes())
        clash = service["root"] / "hpo" / _sha(FIXTURE / "hp.obo")
        clash.mkdir(parents=True)
        (clash / "hp.obo").write_bytes(b"not those bytes")
        first = source_acquisition.start([RequestItem("hpo", "server_file", intake_name="hp.obo")])
        assert first["success"], first
        status = _ended(runner, first["job_id"])
        assert status["status"] == "failed"
        item = status["progress"]["items"]["hpo"]
        assert item["level"] == "buildable" and "does not match its digest" in item["reason"], item

        (clash / "hp.obo").unlink()
        clash.rmdir()
        again = source_acquisition.retry(first["job_id"])
        assert again["success"], again
        assert _ended(runner, again["job_id"])["status"] == "completed"
        [entry] = source_store.list_store(service["root"])
        assert entry.buildable and [r.job_id for r in entry.receipts] == [again["job_id"]]


@pytest.fixture
def sent(service):
    """A file sent from the browser into the source files folder: received by
    the real receiver (`src.api.services.uploads`, INTERFACE_SPEC §2.3) under
    its own id, the name of its file in ``.incoming``. (Until the receiver
    merged, a module of the same names stood in for it here; replaced
    2026-11-29 by L-intake-eval, §5.8.)"""
    from tests.fixtures.uploads import send

    staged = send("hpo", "my hp.obo", (FIXTURE / "hp.obo").read_bytes())
    assert staged.path.name == staged.upload_id
    return staged.path


class TestASentFile:
    """SRC-R6. A Get with a file sent from the browser: the job takes the file
    with it once it has started, and a start that fails leaves the file where
    it was sent, for the next Get. The runner removes a job's staging when its
    process cannot be started, and the sent file used to be moved into that
    staging first, so it was removed with it."""

    @pytest.fixture(params=["hard-links", "no-hard-links"])
    def links(self, request, monkeypatch):
        """Where the folder's filesystem has no hard links (``os.link``
        refused), the sent file is copied into the staging instead."""
        if request.param == "no-hard-links":
            def refused(*args, **kwargs):
                raise OSError(errno.EPERM, "Operation not permitted")

            monkeypatch.setattr(source_acquisition.os, "link", refused)
        return request.param

    def test_a_start_that_fails_leaves_the_sent_file_where_it_was_sent(
            self, service, runner, sent, links, monkeypatch):
        from src.api.services import training_manager as runner_module

        data = sent.read_bytes()

        def cannot_start(*args, **kwargs):
            raise OSError(errno.EMFILE, "Too many open files")

        monkeypatch.setattr(runner_module.subprocess, "Popen", cannot_start)
        answer = source_acquisition.start([RequestItem("hpo", "upload", upload_id=sent.name)])

        assert not answer["success"] and "could not be started" in answer["error"], answer
        assert sent.read_bytes() == data, "the sent file is gone"
        assert sorted(p.name for p in sent.parent.iterdir()) == [sent.name]
        assert source_store.list_store(service["root"]) == []

    def test_a_started_job_takes_the_sent_file_with_it(self, service, runner, sent, links):
        started = source_acquisition.start([RequestItem("hpo", "upload", upload_id=sent.name)])
        assert started["success"], started
        assert not sent.exists(), "the sent file stayed behind for a job that started"
        assert _ended(runner, started["job_id"])["status"] == "completed"

        [entry] = source_store.list_store(service["root"])
        assert [(r.method, r.locator) for r in entry.receipts] == [("upload", "my hp.obo")]
        assert entry.sha256 == _sha(FIXTURE / "hp.obo")
        assert list(sent.parent.iterdir()) == []


def _let_go_before_the_link(monkeypatch, sent):
    """The page lets go of the role's sent file (another file sent for the
    role took its place: `file_intake.take_sent` discards the one it held)
    after the Get resolved the file and before it links it into the job's
    staging: the window BACKLOG 79 (b) records, made to happen every time."""
    from src.api.services import uploads

    real = source_acquisition._give_to_job
    let_go = []

    def give(source, destination):
        uploads.discard_upload("hpo", sent.name)
        let_go.append(sent.name)
        return real(source, destination)

    monkeypatch.setattr(source_acquisition, "_give_to_job", give)
    return let_go


class TestASentFileLetGoWhileAGetStarts:
    """BACKLOG 79 (b) (the review of `88bbccd`, 2026-12-01): a second file sent
    for a role already in a Get's batch, taken while that Get starts its job,
    discarded the held file before the job linked it, and the job's start
    failed ("could not be put in the job's staging"). The Get now claims the
    file from the receiver under the receiver's lock (`uploads.claim_upload`),
    so the discard leaves it to the job; the claim ends with the start
    (`uploads.release_upload`)."""

    def test_the_job_still_takes_the_file_it_was_given(self, service, runner, sent, monkeypatch):
        from src.api.services import uploads

        let_go = _let_go_before_the_link(monkeypatch, sent)
        started = source_acquisition.start([RequestItem("hpo", "upload", upload_id=sent.name)])

        assert let_go == [sent.name]
        assert started["success"], started
        assert _ended(runner, started["job_id"])["status"] == "completed"
        [entry] = source_store.list_store(service["root"])
        assert entry.buildable and entry.sha256 == _sha(FIXTURE / "hp.obo")
        assert [(r.method, r.locator) for r in entry.receipts] == [("upload", "my hp.obo")]
        assert list(sent.parent.iterdir()) == [], "the receiver's name stayed behind"
        with pytest.raises(uploads.UploadRefused):
            uploads.resolve_upload("hpo", sent.name)

    def test_a_start_that_fails_removes_a_file_the_page_let_go(self, service, runner, sent,
                                                               monkeypatch):
        """The job's process cannot be started: the file the page let go of
        meanwhile is removed with the claim, never left behind for a day."""
        from src.api.services import training_manager as runner_module
        from src.api.services import uploads

        def cannot_start(*args, **kwargs):
            raise OSError(errno.EMFILE, "Too many open files")

        monkeypatch.setattr(runner_module.subprocess, "Popen", cannot_start)
        _let_go_before_the_link(monkeypatch, sent)
        answer = source_acquisition.start([RequestItem("hpo", "upload", upload_id=sent.name)])

        assert not answer["success"] and "could not be started" in answer["error"], answer
        assert list(sent.parent.iterdir()) == []
        with pytest.raises(uploads.UploadRefused):
            uploads.resolve_upload("hpo", sent.name)

    def test_a_claimed_file_is_neither_swept_nor_claimed_twice(self, service, sent):
        """While a Get holds the file (a day old, say), the sweep leaves it and a
        second Get is refused in words; released unused, the page holds it again."""
        import os

        from src.api.services import uploads

        claimed = uploads.claim_upload("hpo", sent.name)
        try:
            old = time.time() - 2 * uploads.SWEEP_AFTER_SECONDS
            os.utime(sent, (old, old))
            assert uploads.sweep_uploads(service["root"]) == 0 and sent.exists()
            with pytest.raises(uploads.UploadRefused, match="another Get"):
                uploads.claim_upload("hpo", sent.name)
        finally:
            uploads.release_upload(claimed.upload_id, taken=False)
        assert uploads.resolve_upload("hpo", sent.name).path == sent
        assert uploads.sweep_uploads(service["root"]) == 1 and not sent.exists()

    def test_a_file_the_page_let_go_before_the_claim_is_refused_in_its_own_words(
            self, service, runner, sent, tmp_path, monkeypatch):
        """The review of `88bbccd` (JS-3, 2026-12-01): the page reads a Get's batch, and the
        Get then claims the files it names (`sources_view._on_get`, then `_plan`); a role's
        file the page replaced or removed between the two (another file sent for the role,
        `file_intake.take_sent`) is gone by the claim, and that Get was refused in words
        untrue for it ("No sent file waits under that id: it was used, removed after a day,
        or sent before the service restarted. Send the file again."). It is refused in its
        own words now, before anything starts, and its next step is Get again. A file the
        receiver itself removed (its folder changed) keeps the receiver's words."""
        from src.api.services import uploads
        from tests.fixtures.uploads import send

        uploads.discard_upload("hpo", sent.name)
        answer = source_acquisition.start([RequestItem("hpo", "upload", upload_id=sent.name)])

        assert answer["success"] is False and answer["job_id"] is None, answer
        assert answer["error"] == ("The file sent for HPO was replaced or removed on the page "
                                   "after Get read its choices. Press Get again. Nothing was "
                                   "started."), answer
        assert runner.running_jobs() == []

        moved = send("hpo", "other hp.obo", (FIXTURE / "hp.obo").read_bytes())
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.setenv(server_settings.ENV_SOURCES_DIR, str(elsewhere))
        first = source_acquisition.start([RequestItem("hpo", "upload", upload_id=moved.upload_id)])
        again = source_acquisition.start([RequestItem("hpo", "upload", upload_id=moved.upload_id)])
        assert "changed after this file was sent" in first["error"], first
        assert again["error"].startswith("No sent file waits under that id"), again


class TestRetryReadsTheRecord:
    """`retry`'s choices from a job's record (§2.7's `job_status` shape), for
    what needs no start: a sent file is never retried, and a job with nothing
    failed or still running is refused."""

    class _Runner:
        def __init__(self, status):
            self.status = status

        def job_status(self, job_id):
            return self.status

    def _status(self, **changes):
        status = {
            "job_id": "sources-20261129-000000-abcdef", "kind": "sources",
            "noun": "A source download", "status": "failed",
            "inputs": {"sources_dir": "/srv/sources", "allowed_hosts": [], "items": [
                {"role": "hpo", "choice": "upload", "upload_id": "up-1", "name": "hp.obo"},
                {"role": "mondo", "choice": "configured", "urls": ["https://a.example/m.obo"]}]},
            "progress": {"items": {"hpo": {"level": "received", "reason": "HTML"},
                                   "mondo": {"level": "buildable"}}},
        }
        status.update(changes)
        return status

    def test_a_sent_file_asks_to_be_sent_again(self, monkeypatch):
        monkeypatch.setattr(source_acquisition, "training_manager", self._Runner(self._status()))
        answer = source_acquisition.retry("sources-20261129-000000-abcdef")
        assert not answer["success"]
        assert answer["not_retried"] == {"hpo": source_acquisition.SEND_AGAIN}
        assert "Send the file again" in answer["error"]

    @pytest.mark.parametrize("changes,words", [
        ({"status": "running"}, "still running"),
        ({"kind": "build"}, "not a source download"),
        ({"progress": {"items": {"hpo": {"level": "buildable"}, "mondo": {"level": "buildable"}}}},
         "no failed item"),
    ])
    def test_what_is_refused(self, monkeypatch, changes, words):
        monkeypatch.setattr(source_acquisition, "training_manager",
                            self._Runner(self._status(**changes)))
        answer = source_acquisition.retry("sources-20261129-000000-abcdef")
        assert not answer["success"] and words in answer["error"]

    def test_an_unknown_job(self, monkeypatch):
        monkeypatch.setattr(source_acquisition, "training_manager", self._Runner(None))
        assert "No job" in source_acquisition.retry("sources-x")["error"]


class TestAStoreThatCannotBeWritten:

    def test_the_item_is_not_kept_and_the_next_one_runs(self, root, monkeypatch):
        """A full disk or a read-only folder at the publish: that item is not
        kept, with the level it reached, and the batch goes on."""
        from src.kg import acquire as acquire_module

        real = acquire_module.source_store.publish

        def full(store, role, staged, receipt):
            if role == "mondo":
                raise OSError(28, "No space left on device")
            return real(store, role, staged, receipt)

        monkeypatch.setattr(acquire_module.source_store, "publish", full)
        results = acquire(root, [AcquireItem(r, "server_file", path=FIXTURE / FILES[r])
                                 for r in ("mondo", "hpo")], job_id="sources-1", policy=POLICY)
        assert [(r.role, r.kept, r.level) for r in results] == [
            ("mondo", False, "buildable"), ("hpo", True, "buildable")]
        assert "No space left" in results[0].reason
        assert not (root / ".incoming" / "sources-1").exists()

    def test_a_staging_that_cannot_be_made_refuses_each_item_and_raises_nothing(
            self, root, tmp_path, monkeypatch):
        """A folder made read-only (or full) before the job's staging is
        made: each item is not kept, with why, as at the publish, and the
        caller goes on (a package import adds its workspace all the same,
        decision 9; review P3-R5)."""
        from src.kg.acquire import NOT_RECEIVED
        from src.utils.job_progress import OWNER_ENV, JobProgress, read_progress

        real = Path.mkdir

        def read_only(self, *args, **kwargs):
            if root / ".incoming" in (self, *self.parents):
                raise OSError(errno.EROFS, "Read-only file system", str(self))
            return real(self, *args, **kwargs)

        monkeypatch.delenv(OWNER_ENV, raising=False)
        path = tmp_path / "sources-1.progress.json"
        progress = JobProgress(path)
        monkeypatch.setattr(Path, "mkdir", read_only)
        results = acquire(root, [AcquireItem(r, "server_file", path=FIXTURE / FILES[r])
                                 for r in ("mondo", "hpo")], job_id="sources-1", policy=POLICY,
                          progress=progress)
        assert [(r.role, r.kept, r.level) for r in results] == [
            ("mondo", False, NOT_RECEIVED), ("hpo", False, NOT_RECEIVED)]
        assert all("Read-only file system" in r.reason for r in results), results
        items = read_progress(path)["items"]
        assert {role: item["level"] for role, item in items.items()} == {
            "mondo": NOT_RECEIVED, "hpo": NOT_RECEIVED}
        assert all("Read-only file system" in item["reason"] for item in items.values())
        assert os.listdir(root) == []
