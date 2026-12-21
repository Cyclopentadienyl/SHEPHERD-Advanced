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
- **a batch** copies an import-folder file (never moves or links it), takes no
  file sent from the browser (retired 2026-12-02), removes the staging on every
  way out, and keeps going after one item fails;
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
def _declaring(path: Path, role: str, declaration) -> Path:
    """A copy of `role`'s fixture file at `path` whose declaration is `declaration`: an ontology's
    ``data-version`` (None: the line removed), or phenotype.hpoa's head lines (``#version:`` and
    ``#hpo-version:``; a mapping of those keys to a value, None removing the line)."""
    text = (FIXTURE / FILES[role]).read_text(encoding="utf-8")
    lines = text.split("\n")
    if role in ("hpo", "mondo"):
        lines = [line for line in lines if not line.startswith("data-version:")]
        if declaration is not None:
            lines.insert(1, f"data-version: {declaration}")
    else:
        for key, value in declaration.items():
            lines = [line for line in lines if not line.startswith(key)]
            if value is not None:
                lines.insert(1, f"{key} {value}")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


class TestReleaseFactsInReceipts:
    """**K01 commit 3** (BACKLOG 123, 2026-12-20; the K01-K03 design, revision 3, D1.5, §3.6): every receipt an
    acquisition writes now ends with five optional facts, after the 13 an older slot reads: the release by
    ``release-of/1``, how it is known, what a release Get asked for (none here: commit 4), what the file was got
    as, and the rule. A declaration the rule cannot read keeps the file (a latest Get), with no release."""

    def _kept(self, root, items):
        results = acquire(root, items, job_id="sources-20261220-000000-c3c3c3", policy=POLICY)
        assert all(r.kept for r in results), results
        return {r.role: json.loads(next(r.stored.path.parent.glob("receipt-*.json")).read_text())
                for r in results}

    def test_the_four_fixture_files_record_their_releases_after_the_13_fields(self, root, tmp_path):
        intake = tmp_path / "intake"
        intake.mkdir()
        items = []
        for role, name in FILES.items():
            (intake / name).write_bytes((FIXTURE / name).read_bytes())
            items.append(AcquireItem(role, "server_file", path=intake / name, locator=name))
        receipts = self._kept(root, items)

        for role, receipt in receipts.items():
            assert tuple(receipt)[:13] == source_store._RECEIPT_FIELDS, role
            assert tuple(receipt)[13:] == ("release", "release_basis", "release_request", "product",
                                           "release_rule"), role
            assert all(receipt[k] is None or isinstance(receipt[k], str) for k in tuple(receipt)[13:])
        assert {role: (r["release"], r["release_basis"], r["release_request"], r["product"],
                       r["release_rule"]) for role, r in receipts.items()} == {
            "mondo": ("2026-11-03", "declared", None, "mondo.obo", "release-of/1"),
            "hpo": ("2026-09-01", "declared", None, "hp.obo", "release-of/1"),
            # From its ``#hpo-version:``, the HPO release it was made with; ``#version:`` stays its
            # declared version.
            "phenotype_hpoa": ("2026-09-01", "declared", None, "phenotype.hpoa", "release-of/1"),
            "genes_to_phenotype": (None, "none", None, "genes_to_phenotype.txt", "release-of/1")}
        assert receipts["phenotype_hpoa"]["declared_version"] == "2026-09-02"

    def test_an_import_folder_files_product_is_its_own_name(self, root, tmp_path):
        """The product of a file the import folder holds is the name it has there (the method says which of
        the two a product is); a package file's is its own name, never the package's."""
        intake = tmp_path / "intake"
        (intake / "pkg" / "sources").mkdir(parents=True)
        (intake / "my-hp-2026-09.obo").write_bytes((FIXTURE / "hp.obo").read_bytes())
        (intake / "pkg" / "sources" / "mondo.obo").write_bytes((FIXTURE / "mondo.obo").read_bytes())
        receipts = self._kept(root, [
            AcquireItem("hpo", "server_file", path=intake / "my-hp-2026-09.obo", locator="my-hp-2026-09.obo"),
            AcquireItem("mondo", "server_file", path=intake / "pkg" / "sources" / "mondo.obo",
                        locator="pkg/sources/mondo.obo")])
        assert receipts["hpo"]["product"] == "my-hp-2026-09.obo"
        assert receipts["mondo"]["product"] == "mondo.obo"

    @pytest.mark.parametrize("role,declaration,basis", [
        ("hpo", "v2026-09-01", "unreadable"),
        ("hpo", "2026-09-01", "unreadable"),
        ("mondo", "releases/2026-11", "unreadable"),
        ("hpo", None, "none"),
        ("phenotype_hpoa", {"#hpo-version:": None}, "unreadable"),
        ("phenotype_hpoa", {"#hpo-version:": "v2026-09-01"}, "unreadable"),
        ("phenotype_hpoa", {"#hpo-version:": None, "#version:": None}, "none"),
    ], ids=["v-prefix", "bare-date", "no-day", "no-data-version", "version-without-hpo-version",
            "hpo-version-without-segment", "declares-nothing"])
    def test_a_latest_get_of_a_declaration_the_rule_cannot_read_keeps_the_file_with_no_release(
            self, root, tmp_path, role, declaration, basis):
        """P2-4: a declaration present but without a ``releases/YYYY-MM-DD`` segment is ``unreadable``, never
        guessed; a file that declares nothing is ``none``. A latest Get keeps either (a release Get refuses the
        first, commit 4)."""
        path = _declaring(tmp_path / FILES[role], role, declaration)
        receipts = self._kept(root, [AcquireItem(role, "server_file", path=path, locator=path.name)])
        assert (receipts[role]["release"], receipts[role]["release_basis"]) == (None, basis)
        assert receipts[role]["release_rule"] == "release-of/1"

    def test_the_check_reads_the_release_from_the_bytes_it_checked(self, tmp_path):
        verified = verify_source("phenotype_hpoa", _declaring(
            tmp_path / "phenotype.hpoa", "phenotype_hpoa",
            {"#hpo-version:": "http://purl.obolibrary.org/obo/hp/releases/2026-08-01/hp.json"}))
        assert (verified.release, verified.release_basis) == ("2026-08-01", "declared")
        assert verified.declared_version == "2026-09-02"


def _cli():
    spec = importlib.util.spec_from_file_location("acquire_sources_cli", SCRIPT)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


class TestTheReleaseGetsArguments:
    """**K01 commit 4** (BACKLOG 123, 2026-12-20; the K01-K03 design, revision 3, D1.6, P3-10, §3.6): a release
    Get names its release ``YYYY-MM-DD``, checked before it names anything, and fetches it from one address, never
    a fallback. The real transfers are `tests/integration/test_acquire_http.py`'s ``TestAReleaseGet``."""

    def test_the_acquisition_takes_a_release_only_from_one_address(self, root, tmp_path):
        for item in (AcquireItem("hpo", "download", urls=("https://a.example/hp.obo", "https://b.example/hp.obo"),
                                 release="2026-09-01"),
                     AcquireItem("hpo", "download", release="2026-09-01"),
                     AcquireItem("hpo", "server_file", path=FIXTURE / "hp.obo", release="2026-09-01")):
            with pytest.raises(ValueError, match="one address, never a fallback"):
                acquire(root, [item], job_id="sources-1", policy=POLICY)
        assert list(root.iterdir()) == []

    @pytest.mark.parametrize("release", ["2026-9-1", "../x", "2026-09-01/../", "latest", "2026-09-01 "])
    def test_a_release_that_is_not_yyyy_mm_dd_is_refused_before_it_names_anything(self, root, release):
        """P3-10: the text is checked before any templating, here and at the service's plan."""
        cli = _cli()
        with pytest.raises(cli.UsageError, match="a release is written YYYY-MM-DD"):
            cli.releases([f"hpo={release}"])
        done = _command("--sources-dir", str(root), "--release", f"hpo={release}",
                        "hpo=https://purl.example/hp/releases/2026-09-01/hp.obo")
        assert done.returncode == 2 and "Nothing was done" in done.stderr, done.stderr
        assert list(root.iterdir()) == []

    @pytest.mark.parametrize("items,release,words", [
        (["hpo=https://a.example/hp.obo", "hpo=https://b.example/hp.obo"], ["hpo=2026-09-01"],
         "a release is fetched from one address, never a fallback"),
        ([f"hpo={FIXTURE / 'hp.obo'}"], ["hpo=2026-09-01"], "not from a file"),
        (["mondo=https://a.example/mondo.obo"], ["hpo=2026-09-01"], "which no ROLE=SOURCE gets"),
        (["hpo=https://a.example/hp.obo"], ["hpo=2026-09-01", "hpo=2026-08-01"], "names hpo twice"),
    ], ids=["second-source", "a-file", "no-source", "twice"])
    def test_what_the_command_refuses_with_a_release(self, root, items, release, words):
        done = _command("--sources-dir", str(root), *[a for r in release for a in ("--release", r)], *items)
        assert done.returncode == 2, done.stdout + done.stderr
        assert words in done.stderr and "Nothing was done" in done.stderr
        assert list(root.iterdir()) == []

    def test_default_with_a_release_is_the_configured_sources_release_address(self, monkeypatch):
        """``default``: the table's address for the URL a latest Get tries first; one the table does not
        know is refused, never fetched as the latest file."""
        cli = _cli()
        items, defaults = cli.plan(["hpo=default", "mondo=default"], root=Path("/srv/sources"),
                                   release={"hpo": "2026-09-01"})
        assert defaults and [(i.role, i.release) for i in items] == [("mondo", None), ("hpo", "2026-09-01")]
        _with_settings(monkeypatch, _Settings({
            "hpo": ("https://purl.obolibrary.org/obo/hp.obo", "https://purl.obolibrary.org/obo/hp.owl"),
            "mondo": ("https://purl.obolibrary.org/obo/mondo.obo",)}))
        configured, _ = cli._configured(items)
        assert {i.role: i.urls for i in configured} == {
            "mondo": ("https://purl.obolibrary.org/obo/mondo.obo",),
            "hpo": ("https://purl.obolibrary.org/obo/hp/releases/2026-09-01/hp.obo",)}
        _with_settings(monkeypatch, _Settings({"hpo": ("https://mirror.example/hp.obo",)}))
        with pytest.raises(cli.UsageError, match="the configured HPO source names no release address"):
            cli._configured([i for i in items if i.role == "hpo"])


class TestTheReleaseAddresses:
    """`RELEASE_ADDRESSES` (`src.ontology.settings`; K01 commit 4): a ``{release}`` template for each built-in
    latest URL of the four roles; a configured URL matches only by its exact text."""

    def test_each_built_in_latest_url_of_a_role_has_one_template(self):
        from src.config.kg_sources import SOURCE_ROLES
        from src.ontology.settings import DEFAULT_ONTOLOGY_SOURCES, RELEASE_ADDRESSES

        for role in SOURCE_ROLES:
            assert set(RELEASE_ADDRESSES[role]) == set(DEFAULT_ONTOLOGY_SOURCES[role]), role
            for latest, template in RELEASE_ADDRESSES[role].items():
                assert template.count("{release}") == 1, latest
                assert template.rsplit("/", 1)[-1] == latest.rsplit("/", 1)[-1], "the same product"

    def test_the_address_of_a_release(self):
        from src.ontology.settings import release_address

        assert release_address("mondo", "https://purl.obolibrary.org/obo/mondo.owl", "2026-11-03") == \
            "https://purl.obolibrary.org/obo/mondo/releases/2026-11-03/mondo.owl"
        assert release_address("hpo", "https://purl.obolibrary.org/obo/hp.obo/", "2026-09-01") is None
        assert release_address("hpo", "https://mirror.example/hp.obo", "2026-09-01") is None
        assert release_address("hpo", None, "2026-09-01") is None
        for release in ("2026-9-1", "../x", "{release}"):
            with pytest.raises(ValueError, match="YYYY-MM-DD"):
                release_address("hpo", "https://purl.obolibrary.org/obo/hp.obo", release)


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

    def test_a_file_sent_from_the_browser_is_no_way_to_acquire_a_file(self, root):
        """The owner's rule of 2026-12-01 (no file comes from a browser; retired 2026-12-02):
        an item of the method ``upload`` is refused as no way to acquire a file, even one in
        the job's own staging where the service used to put a sent file, and nothing is
        kept; the staging goes as on every way out. At 22c32ac that item was kept with an
        ``upload`` receipt."""
        staging = root / ".incoming" / "sources-2"
        staging.mkdir(parents=True)
        (staging / "hpo.sent").write_bytes((FIXTURE / "hp.obo").read_bytes())
        [result] = acquire(root, [AcquireItem("hpo", "upload", path=staging / "hpo.sent",
                                              locator="my hp.obo")],
                           job_id="sources-2", policy=POLICY)
        assert not result.kept and result.reason == "'upload' is not a way to acquire a file"
        assert source_store.list_store(root) == [] and not staging.exists()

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

    def test_a_receipt_the_system_refuses_to_read_gives_the_administrator_s_step(
            self, root, monkeypatch):
        """N3 fix round 1, F1 (BACKLOG 122, 2026-12-20; the probe of wt/n3's head 7e7f3435):
        the same HPO file got again while the system refused to read the receipt beside it
        printed "… Remove that receipt from the source files folder, then retry.", a removal
        that loses a valid receipt's provenance. The line ends with the read's class and its
        one step for the administrator (`source_store.way_forward` by the class's cause),
        never the system's text; once the cause is gone the same file is kept."""
        source = FIXTURE / "hp.obo"
        assert _command("--sources-dir", str(root), f"hpo={source}").returncode == 0
        [receipt] = (root / "hpo").glob("*/receipt-*.json")
        spec = importlib.util.spec_from_file_location("acquire_sources_cli", SCRIPT)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        marker = "N3_SYNTHETIC_CLI_EMFILE"
        real = Path.open

        def opened(path, *args, **kwargs):
            if path == receipt:
                raise OSError(errno.EMFILE, marker, str(path))
            return real(path, *args, **kwargs)

        item = AcquireItem("hpo", "server_file", path=source, locator="hp.obo")
        monkeypatch.setattr(Path, "open", opened)
        [result] = acquire(root, [item], job_id="sources-2", policy=POLICY)
        line = cli._say(result)
        assert "Remove" not in line and marker not in line and "Errno" not in line, line
        assert line.endswith(f"the receipt {receipt.name} cannot be read (the server has too "
                             "many open files). Ask the administrator to check the open-file "
                             "limit, then try again."), line
        monkeypatch.setattr(Path, "open", real)
        [again] = acquire(root, [item], job_id="sources-3", policy=POLICY)
        assert again.kept and cli._say(again).startswith("HPO: kept ")

    def test_a_sources_dir_that_is_not_a_folder_is_exit_2(self, tmp_path):
        done = _command("--sources-dir", str(tmp_path / "missing"), f"hpo={FIXTURE / 'hp.obo'}")
        assert done.returncode == 2

    def test_a_path_in_the_store_is_a_check_and_one_in_the_staging_is_refused(self, root,
                                                                               tmp_path):
        """A stored file's path is a Check, any other path an import-folder copy. A path in
        the source files folder's own staging (``.incoming``: a job's, or what the retired
        browser receiver left) is refused, nothing done: it is no source (sweep point 3 of
        the retirement's study, 2026-12-02). At 22c32ac a path in the job's staging was read
        as a file sent from the browser, and one in another job's staging or a receiver's
        leftover was silently copied and recorded as an import-folder file. ``--name``, a
        sent file's name, is no argument any more."""
        spec = importlib.util.spec_from_file_location("acquire_sources_cli", SCRIPT)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        digest = "a" * 64
        items, defaults = cli.plan([
            f"hpo={root / 'hpo' / digest / 'hp.obo'}",
            f"phenotype_hpoa={FIXTURE / 'phenotype.hpoa'}",
            "genes_to_phenotype=default",
        ], root=root)
        assert defaults is True
        assert [(i.role, i.method, i.locator) for i in items] == [
            ("hpo", "adopted", None), ("phenotype_hpoa", "server_file", None),
            ("genes_to_phenotype", "download", None)]
        incoming = root / ".incoming"
        (incoming / "sources-1").mkdir(parents=True)
        leftover = incoming / ("up-" + "0" * 32)
        leftover.write_bytes((FIXTURE / "mondo.obo").read_bytes())
        linked = tmp_path / "linked.obo"
        linked.symlink_to(leftover)
        for staged in (incoming / "sources-1" / "mondo.sent", leftover, linked):
            with pytest.raises(cli.UsageError, match="own staging"):
                cli.plan([f"mondo={staged}"], root=root)
        done = _command("--sources-dir", str(root), f"mondo={leftover}")
        assert done.returncode == 2 and "Nothing was done" in done.stderr, done.stderr
        assert [e.name for e in root.iterdir()] == [".incoming"]
        named = _command("--sources-dir", str(root), "--name", "mondo=my.obo",
                         f"mondo={FIXTURE / 'mondo.obo'}")
        assert named.returncode == 2 and "--name" in named.stderr, named.stderr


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

    def test_a_check_in_a_role_folder_the_system_refuses_says_it_and_another_role_goes(
            self, service, monkeypatch, caplog):
        """N3 fix round 1, F2 (BACKLOG 122, 2026-12-20): one role's folder the system refused
        to list raised out of the store's whole listing, so a Check of any role's file ended
        in the system's error. A Check in that role says its folder's stage and class with
        the administrator's step, never the system's text; another role's Check goes ahead."""
        import logging

        root = service["root"]
        digests = {}
        for role, name in (("hpo", "hp.obo"), ("mondo", "mondo.obo")):
            data = (FIXTURE / name).read_bytes()
            digests[role] = hashlib.sha256(data).hexdigest()
            (root / role / digests[role]).mkdir(parents=True)
            (root / role / digests[role] / name).write_bytes(data)
        marker = "N3_SYNTHETIC_ROLE_FOLDER"
        real = Path.iterdir

        def listed(path):
            if path == root / "hpo":
                raise OSError(errno.EIO, marker, str(path))
            return real(path)

        monkeypatch.setattr(Path, "iterdir", listed)
        with caplog.at_level(logging.WARNING):
            with pytest.raises(AcquisitionRefused) as refused:
                source_acquisition._plan([RequestItem("hpo", "adopted", sha256=digests["hpo"])],
                                         job_id="sources-1")
        assert str(refused.value) == (f"{root / 'hpo'} cannot be listed (the system could not "
                                      "list it); Ask the administrator to check the service log "
                                      "for the cause, then try again.")
        assert marker in caplog.text and marker not in str(refused.value)
        plan = source_acquisition._plan([RequestItem("mondo", "adopted",
                                                     sha256=digests["mondo"])], job_id="sources-2")
        assert plan.args[-1] == f"mondo={root / 'mondo' / digests['mondo'] / 'mondo.obo'}"

    @pytest.mark.parametrize("items,words", [
        ([], "No file is chosen"),
        ([RequestItem("hpo", "configured"), RequestItem("hpo", "url", url="https://a.example/x")],
         "chosen twice"),
        ([RequestItem("go", "configured")], "not a source role"),
        ([RequestItem("hpo", "telepathy")], "not a way to get a file"),
        # The browser upload, retired 2026-12-02 (a page open from before still sends it).
        ([RequestItem("hpo", "upload")], "'upload' is not a way to get a file"),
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
        is reused, and an import-folder file is resolved again by its name (an
        older record's file sent from a browser: `TestRetryReadsTheRecord`)."""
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


class TestRetryReadsTheRecord:
    """`retry`'s choices from a job's record (§2.7's `job_status` shape), for
    what needs no start: an older record's file sent from a browser is never
    retried and always said, and a job with nothing failed or still running is
    refused."""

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

    def test_an_older_records_sent_file_is_said_and_never_retried(self, monkeypatch):
        """**An older record's file sent from the browser** (choice ``upload``, written before
        the owner's rule of 2026-12-01 retired the browser upload on 2026-12-02): read as
        before, never retried, and never skipped unsaid. Alone, Retry is refused in words that
        say the browser upload no longer exists and to add the file from the import folder;
        beside a failed item that can be retried, that one starts and the sent one is named
        in ``not_retried``. At 22c32ac the words were "Send the file again"."""
        monkeypatch.setattr(source_acquisition, "training_manager", self._Runner(self._status()))
        answer = source_acquisition.retry("sources-20261129-000000-abcdef")
        assert not answer["success"]
        assert answer["not_retried"] == {"hpo": source_acquisition.UPLOAD_RETIRED}
        assert source_acquisition.UPLOAD_RETIRED == (
            "The browser upload no longer exists. Add the file from the import folder.")
        assert answer["error"] == (
            "The file for hpo was sent from a browser to job sources-20261129-000000-abcdef, so "
            "it is not retried. The browser upload no longer exists. Add the file from the "
            "import folder. Nothing was started.")
        assert "send the file again" not in answer["error"].lower()
        both = self._status(progress={"items": {"hpo": {"level": "received", "reason": "HTML"},
                                                "mondo": {"level": "none", "reason": "404"}}})
        monkeypatch.setattr(source_acquisition, "training_manager", self._Runner(both))
        started = []
        monkeypatch.setattr(source_acquisition, "start", lambda items: started.append(items) or {
            "success": True, "job_id": "sources-20261129-010000-abcdef", "status": "running",
            "error": None})
        answer = source_acquisition.retry("sources-20261129-000000-abcdef")
        assert started == [[RequestItem("mondo", "configured")]]
        assert answer["success"] and answer["not_retried"] == {
            "hpo": source_acquisition.UPLOAD_RETIRED}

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

    @pytest.mark.parametrize("choice", ["a-choice-of-a-later-version"])
    def test_a_choice_this_version_does_not_know_is_skipped_and_nothing_is_fetched(self, monkeypatch,
                                                                                   choice):
        """**What an in-place rollback's Retry does with a job a later version recorded** (KG K01 commit 1,
        BACKLOG 123, 2026-12-20; the K01-K03 design, revision 3, D1.6, §3.5, R4). Job records are per checkout and
        settings file, so only a rollback in place reads one. A failed item of a choice this version does not
        know matches no branch of `retry`: alone, Retry is refused with "no failed item" and nothing starts, so
        no latest file is fetched in a release's place; beside an item it knows, only that one is retried. K01
        commit 4 adds the choice ``release``: from then on this version knows it, the ``release`` case leaves
        this test, and the older versions' Retry of it is checked on their own code (the old-reader check).
        *2026-12-20, K01 commit 4:* the ``release`` case left it (`TestTheReleaseGetsPlanAndRetry`)."""
        status = self._status(inputs={"sources_dir": "/srv/sources", "allowed_hosts": [], "items": [
            {"role": "hpo", "choice": choice, "release": "2026-09-01",
             "urls": ["https://purl.example/hp/releases/2026-09-01/hp.obo"], "address": "configured"}]},
            progress={"items": {"hpo": {"level": "none", "reason": "404"}}})
        monkeypatch.setattr(source_acquisition, "training_manager", self._Runner(status))
        started = []
        monkeypatch.setattr(source_acquisition, "start", lambda items: started.append(items) or {
            "success": True, "job_id": "sources-20261129-010000-abcdef", "status": "running",
            "error": None})
        answer = source_acquisition.retry("sources-20261129-000000-abcdef")
        assert not answer["success"] and started == []
        assert answer["error"] == ("Job sources-20261129-000000-abcdef has no failed item; nothing was "
                                   "started.")

        status["inputs"]["items"].append({"role": "mondo", "choice": "configured",
                                          "urls": ["https://a.example/m.obo"]})
        status["progress"]["items"]["mondo"] = {"level": "none", "reason": "404"}
        answer = source_acquisition.retry("sources-20261129-000000-abcdef")
        assert answer["success"] and started == [[RequestItem("mondo", "configured")]]
        assert "not_retried" not in answer


class TestTheReleaseGetsPlanAndRetry:
    """**The service's release Get** (K01 commit 4, BACKLOG 123, 2026-12-20; the K01-K03 design, revision 3, D1.6,
    P2-3, §3.6): the plan resolves one address, the one given or the configured source's release address, records
    it with how it was chosen, and passes ``--release``; Retry fetches from the recorded address, never through
    the settings in effect, and its answer names it."""

    LATEST = "https://purl.obolibrary.org/obo/hp.obo"
    ADDRESS = "https://purl.obolibrary.org/obo/hp/releases/2026-09-01/hp.obo"

    def test_a_release_of_the_configured_source(self, service, monkeypatch):
        _with_settings(monkeypatch, _Settings({"hpo": (self.LATEST, "https://purl.obolibrary.org/obo/hp.owl")}))
        plan = source_acquisition._plan([RequestItem("hpo", "release", release="2026-09-01")],
                                        job_id="sources-20261220-000000-abcdef")
        assert plan.args == ["--sources-dir", str(service["root"]), "--release", "hpo=2026-09-01",
                             f"hpo={self.ADDRESS}"]
        assert plan.inputs["items"] == [{"role": "hpo", "choice": "release", "release": "2026-09-01",
                                         "urls": [self.ADDRESS], "address": "configured", "retry_of": None}]
        json.dumps(plan.inputs)

    def test_a_release_from_an_address_given(self, service, monkeypatch):
        _with_settings(monkeypatch, _Settings({}))
        given = "https://mirror.example/hp-2026-09-01.obo"
        plan = source_acquisition._plan([RequestItem("hpo", "release", url=given, release="2026-09-01")],
                                        job_id="sources-1")
        assert plan.args[-3:] == ["--release", "hpo=2026-09-01", f"hpo={given}"]
        assert plan.inputs["items"][0]["address"] == "given"

    def test_a_configured_source_the_table_does_not_know_is_refused(self, service, monkeypatch):
        """A mirror, or a URL changed in Settings: no release address; never the latest URL instead."""
        _with_settings(monkeypatch, _Settings({"hpo": ("https://mirror.example/hp.obo",)}))
        with pytest.raises(AcquisitionRefused) as caught:
            source_acquisition._plan([RequestItem("hpo", "release", release="2026-09-01")], job_id="sources-1")
        assert str(caught.value) == ("The configured HPO source names no release address. Give the "
                                     "release's address.")
        assert list(service["root"].iterdir()) == []

    @pytest.mark.parametrize("release", ["2026-9-1", "../x", "2026-09-01/../", None])
    def test_a_release_that_is_not_yyyy_mm_dd_is_refused_before_any_templating(self, service, monkeypatch,
                                                                             release):
        import src.ontology.settings as settings_module

        _with_settings(monkeypatch, _Settings({"hpo": (self.LATEST,)}))
        templated = []
        monkeypatch.setattr(settings_module, "release_address", lambda *a: templated.append(a))
        with pytest.raises(AcquisitionRefused, match="a release is written YYYY-MM-DD"):
            source_acquisition._plan([RequestItem("hpo", "release", release=release)], job_id="sources-1")
        assert templated == []

    def test_a_get_after_the_address_changed_uses_the_address_in_effect_and_records_it(self, service,
                                                                                      monkeypatch):
        """Between the page and the click: the settings are read once, at the plan, and the address chosen
        is recorded with the job."""
        _with_settings(monkeypatch, _Settings({"hpo": (self.LATEST,)}))
        first = source_acquisition._plan([RequestItem("hpo", "release", release="2026-09-01")], job_id="sources-1")
        _with_settings(monkeypatch, _Settings({"hpo": ("https://purl.obolibrary.org/obo/hp.owl",)}))
        second = source_acquisition._plan([RequestItem("hpo", "release", release="2026-09-01")], job_id="sources-2")
        assert first.inputs["items"][0]["urls"] == [self.ADDRESS]
        assert second.inputs["items"][0]["urls"] == [self.ADDRESS[:-3] + "owl"]

    def _failed(self):
        return {"job_id": "sources-20261220-000000-abcdef", "kind": "sources", "noun": "A source download",
                "status": "failed",
                "inputs": {"sources_dir": "/srv/sources", "allowed_hosts": [], "items": [
                    {"role": "hpo", "choice": "release", "release": "2026-09-01", "urls": [self.ADDRESS],
                     "address": "configured", "retry_of": None}]},
                "progress": {"items": {"hpo": {"level": "none", "reason": "404"}}}}

    def test_a_retry_after_the_configured_url_changed_uses_the_recorded_address_and_says_it(
            self, service, monkeypatch):
        monkeypatch.setattr(source_acquisition, "training_manager",
                            TestRetryReadsTheRecord._Runner(self._failed()))
        started = []
        monkeypatch.setattr(source_acquisition, "start", lambda items: started.append(items) or {
            "success": True, "job_id": "sources-20261220-010000-abcdef", "status": "running", "error": None})
        answer = source_acquisition.retry("sources-20261220-000000-abcdef")
        assert started == [[RequestItem("hpo", "release", url=self.ADDRESS, release="2026-09-01",
                                        retry_of="sources-20261220-000000-abcdef")]]
        assert answer["success"] and answer["release_addresses"] == {"hpo": self.ADDRESS}

        # The settings in effect now name another source (either slot changed it): the plan of the retry
        # takes the recorded address all the same.
        _with_settings(monkeypatch, _Settings({"hpo": ("https://mirror.example/hp.obo",)}))
        plan = source_acquisition._plan(started[0], job_id="sources-20261220-010000-abcdef")
        assert plan.args[-3:] == ["--release", "hpo=2026-09-01", f"hpo={self.ADDRESS}"]
        assert plan.inputs["items"] == [{"role": "hpo", "choice": "release", "release": "2026-09-01",
                                         "urls": [self.ADDRESS], "address": "recorded",
                                         "retry_of": "sources-20261220-000000-abcdef"}]

    def test_a_retry_whose_record_holds_no_address_is_refused_never_resolved_again(self, service, monkeypatch):
        status = self._failed()
        status["inputs"]["items"][0]["urls"] = []

        class _Runner(TestRetryReadsTheRecord._Runner):
            def new_job_id(self, kind):
                return "sources-20261220-010000-abcdef"

        monkeypatch.setattr(source_acquisition, "training_manager", _Runner(status))
        _with_settings(monkeypatch, _Settings({"hpo": (self.LATEST,)}))
        monkeypatch.setattr(source_acquisition, "start_from_one_reading", lambda make: make())
        answer = source_acquisition.retry("sources-20261220-000000-abcdef")
        # K01 fix round 3 (K01-P1-6, 2026-12-21): the refusal names its next step, a new Get of the release.
        assert not answer["success"] and answer["error"] == (
            "Job sources-20261220-000000-abcdef recorded no address for the hpo release 2026-09-01, so it is "
            "not retried. Get release 2026-09-01 again. Nothing was started.")
        assert list(service["root"].iterdir()) == []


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

    @pytest.mark.parametrize("err, at", [(errno.EACCES, "open"), (errno.EPERM, "open"),
                                         (errno.EROFS, "open"), (errno.EMFILE, "open"),
                                         (errno.ENOSPC, "replace"), (errno.EIO, "replace")])
    def test_a_receipt_the_store_refuses_adds_none_and_the_same_get_keeps_it_once_restored(
            self, root, monkeypatch, err, at):
        """Integration condition 5 (R14, 2026-12-21; the K01-K03 design's PLAN:38, permission
        denied: a store folder the account cannot write is refused, no receipt, no staging, old
        receipts untouched; and recovery with no cleanup by hand). A receipt the system refuses
        to write, at its staging name's open or at its rename, the commit point: the file is not
        kept and no receipt, whole or half, is added; the job's staging is gone. Restored, the
        same Get keeps the file, its one receipt added beside it (the file placed before the
        refusal is the one kept, by its digest). Refused again, a receipt kept before is left
        byte for byte. Its reason is `src/kg/acquire.py`'s own, which waits on the owner's
        decision on a Get's way forward, so its words are not pinned here."""
        real_open, real_replace = os.open, os.replace

        def refuse_open(path, flags, *args, **kwargs):
            if "receipt-" in os.fspath(path) and flags & os.O_CREAT:
                raise OSError(err, "R14_SYSTEM_TEXT", os.fspath(path))
            return real_open(path, flags, *args, **kwargs)

        def refuse_replace(source, target, *args, **kwargs):
            if "receipt-" in os.fspath(target):
                raise OSError(err, "R14_SYSTEM_TEXT", os.fspath(target))
            return real_replace(source, target, *args, **kwargs)

        def refused(job):
            with monkeypatch.context() as patched:
                if at == "open":
                    patched.setattr(os, "open", refuse_open)
                else:
                    patched.setattr(os, "replace", refuse_replace)
                [result] = acquire(root, [item], job_id=job, policy=POLICY)
            assert not result.kept and result.level == "buildable", result
            assert not (root / ".incoming" / job).exists(), "the job's staging is gone"
            return result

        item = AcquireItem("hpo", "server_file", path=FIXTURE / "hp.obo")
        digest = root / "hpo" / _sha(FIXTURE / "hp.obo")
        refused("sources-20261221-100000-aaaaaa")
        assert [p.name for p in digest.iterdir()] == ["hp.obo"], "no receipt, whole or half"
        [entry] = source_store.list_store(root)
        assert not entry.buildable and entry.receipts == ()

        [again] = acquire(root, [item], job_id="sources-20261221-100100-bbbbbb", policy=POLICY)
        assert again.kept, again
        [entry] = source_store.list_store(root)
        assert entry.buildable and entry.problem is None and len(entry.receipts) == 1
        kept = {p.name: p.read_bytes() for p in digest.glob("receipt-*.json")}

        refused("sources-20261221-100200-cccccc")
        assert sorted(p.name for p in digest.iterdir()) == sorted(["hp.obo", *kept])
        assert {p.name: p.read_bytes() for p in digest.glob("receipt-*.json")} == kept
        [entry] = source_store.list_store(root)
        assert entry.buildable and len(entry.receipts) == 1


class TestTheStagingTheServiceMakes:

    @pytest.mark.parametrize("err", [errno.EACCES, errno.EPERM, errno.EROFS, errno.ENOSPC,
                                     errno.EIO, errno.EMFILE])
    def test_a_staging_the_system_refuses_at_the_start_is_said_by_its_class_and_starts_nothing(
            self, service, runner, monkeypatch, caplog, err):
        """Integration condition 5 (R14, 2026-12-21), claim (a): a Get, a release Get here, whose
        staging, ``<store>/.incoming/<job>``, the system refuses to make at the service's start
        (a store folder the account cannot write) let the OSError out of `_start`: the page said
        the dashboard's guard's "Unexpected error while processing." and no class, no step. Now
        the answer and the words beside Get say its class and the class's step (N3's one
        classification, a folder made); the exception is logged once; nothing is started and
        nothing is left in the store."""
        import logging

        from src.config import system_refusals
        from src.webui.components import sources_view as sv
        from tests.fixtures.operator_access import operator_request

        real = Path.mkdir

        def refuse(self, *args, **kwargs):
            if service["root"] / ".incoming" in (self, *self.parents):
                raise OSError(err, "R14_SYSTEM_TEXT", str(self))
            return real(self, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", refuse)
        _with_settings(monkeypatch, _Settings({}, allowed=("127.0.0.1",)))
        url = "http://127.0.0.1:9/obo/hp/releases/2026-09-01/hp.obo"
        with caplog.at_level(logging.WARNING):
            answer = source_acquisition.start([RequestItem("hpo", "release", url=url,
                                                           release="2026-09-01")])
        words, step = system_refusals.refused_words(OSError(err, "x"), system_refusals.CREATE)
        assert answer == {"success": False, "job_id": None, "status": "idle",
                          "error": f"The source files' staging could not be made ({words}). {step} "
                                   "Nothing was started."}
        assert runner.running_jobs() == [] and runner.last_job("sources") is None
        assert os.listdir(service["root"]) == []
        logged = [r for r in caplog.records if r.exc_info and "R14_SYSTEM_TEXT" in str(r.exc_info[1])]
        assert len(logged) == 1, "logged once, with the exception"
        drawn = {"act": "get", "items": [{"role": "hpo", "method": "release",
                                          "release": "2026-09-01", "url": url}]}
        spent, said = sv._on_get(drawn, {"roots": []}, operator_request(monkeypatch))
        assert spent is None and said["kind"] == "error"
        assert words in said["words"] and step in said["words"]
        assert "R14_SYSTEM_TEXT" not in json.dumps([answer, said])
