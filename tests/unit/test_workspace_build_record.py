"""
`workspace_build.json`: when a workspace was built, descriptive and unbound (M5-1).
==================================================================================
The owner, 2026-10-19: the workspace builder records the build time from now on,
beside the manifest, with the code revision; it is descriptive and **not bound by
the manifest**, so two byte-identical builds keep one dataset fingerprint; a
workspace built before it shows "not recorded", never a modification time.

What these pin:

- `write_workspace` writes it, after the manifest, with `built_at` in UTC (ISO
  8601), the code revision (`code_revision`, training's producer collector) and
  schema version 1; a graph-only write writes none;
- the manifest does not name it, and two builds of the same inputs have
  byte-identical manifests whatever their build times;
- it names the manifest it describes, so the reader never shows a build time
  beside another manifest;
- the reader tolerates its absence and every malformed case as "not
  recorded", with the reason, and reads no modification time.

Module: tests/unit/test_workspace_build_record.py
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone

import pytest

from src.kg.artifacts import (
    WORKSPACE_BUILD_FILENAME,
    encode_workspace_build,
    read_workspace_build,
)
from src.config.server_settings import REPO_ROOT
from src.utils.fingerprint import file_sha256

_UTC = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_REVISION = {"state": "recorded", "revision": "a" * 40, "dirty": False,
             "modified_tracked": 0, "untracked": 0}


def _write(workspace, *, samples=True):
    from scripts.setup_demo import build_demo_kg
    from src.kg.workspace import SampleBudget, write_workspace

    budget = SampleBudget(num_train=20, num_val=5, val_disease_fraction=0.2) if samples else None
    return write_workspace(build_demo_kg(), workspace, feature_dim=8, samples=budget)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("built") / "ws"
    before = datetime.now(timezone.utc).replace(microsecond=0)
    _write(workspace)
    after = datetime.now(timezone.utc)
    return workspace, before, after


class TestTheBuilderWritesIt:

    def test_beside_the_manifest_with_when_and_which_code(self, built):
        from src.utils.run_environment import code_revision

        workspace, before, after = built
        record = json.loads((workspace / WORKSPACE_BUILD_FILENAME).read_text(encoding="utf-8"))
        assert record["schema_version"] == 1
        assert _UTC.fullmatch(record["built_at"])
        built_at = datetime.strptime(record["built_at"], "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc)
        assert before <= built_at <= after
        # Training's producer collector, of this repository's checkout.
        expected = code_revision(REPO_ROOT)
        assert set(record["code_revision"]) == set(expected)
        assert record["code_revision"]["state"] == expected["state"]
        assert record["code_revision"]["revision"] == expected["revision"]
        assert record["split_manifest_sha256"] == file_sha256(workspace / "split_manifest.json")

    def test_the_reader_reads_it_back(self, built):
        workspace, _, _ = built
        read = read_workspace_build(workspace, file_sha256(workspace / "split_manifest.json"))
        assert read.state == "recorded" and read.reason is None
        assert _UTC.fullmatch(read.built_at)
        assert isinstance(read.code_revision, dict)

    def test_a_graph_only_write_writes_none(self, tmp_path):
        _write(tmp_path / "ws", samples=False)
        assert not (tmp_path / "ws" / WORKSPACE_BUILD_FILENAME).exists()


class TestNotBoundByTheManifest:

    def test_the_manifest_does_not_name_it(self, built):
        workspace, _, _ = built
        text = (workspace / "split_manifest.json").read_text(encoding="utf-8")
        assert WORKSPACE_BUILD_FILENAME not in text and "built_at" not in text

    def test_two_builds_of_the_same_inputs_keep_one_fingerprint(self, built, tmp_path,
                                                                monkeypatch):
        """Another build time, the same manifest bytes: the build record is
        outside the dataset's identity."""
        import src.kg.workspace as workspace_module

        first, _, _ = built
        original = workspace_module.write_workspace_build
        later = datetime(2030, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
        monkeypatch.setattr(workspace_module, "write_workspace_build",
                            lambda ws, **kwargs: original(ws, now=later, **kwargs))
        _write(tmp_path / "ws")
        second = tmp_path / "ws"
        assert file_sha256(second / "split_manifest.json") == file_sha256(
            first / "split_manifest.json")
        records = [json.loads((ws / WORKSPACE_BUILD_FILENAME).read_text(encoding="utf-8"))
                   for ws in (first, second)]
        assert records[1]["built_at"] == "2030-01-02T03:04:05Z"
        assert records[0]["built_at"] != records[1]["built_at"]


def test_the_time_is_recorded_in_utc(tmp_path):
    from src.kg.workspace import write_workspace_build

    _write(tmp_path / "ws")
    local = datetime(2026, 10, 20, 10, 30, 0, tzinfo=timezone(timedelta(hours=8)))
    write_workspace_build(tmp_path / "ws", now=local)
    record = json.loads((tmp_path / "ws" / WORKSPACE_BUILD_FILENAME).read_text(encoding="utf-8"))
    assert record["built_at"] == "2026-10-20T02:30:00Z"


class TestTheReaderSaysNotRecorded:

    def _copy(self, built, tmp_path):
        import shutil

        workspace, _, _ = built
        copy = tmp_path / "ws"
        shutil.copytree(workspace, copy)
        return copy, file_sha256(copy / "split_manifest.json")

    def test_absent_beside_a_manifest_names_both_causes(self, built, tmp_path):
        """A revision before M5-1, or a build stopped between its manifest and
        this record: the reader cannot tell which, and says both. Never a
        modification time, whatever the files' times are."""
        workspace, digest = self._copy(built, tmp_path)
        (workspace / WORKSPACE_BUILD_FILENAME).unlink()
        os.utime(workspace / "split_manifest.json", (1_600_000_000, 1_600_000_000))
        read = read_workspace_build(workspace, digest)
        assert read.state == "not_recorded" and read.built_at is None
        assert read.reason == (
            "no workspace_build.json beside this split_manifest.json: it was built by a "
            "revision before M5-1, or its build stopped before writing one")
        assert "2020" not in read.reason

    def test_a_build_stopped_before_its_record_does_not_claim_an_older_revision(
            self, tmp_path, monkeypatch):
        """The first build of a workspace, stopped after its manifest: trainable,
        and its reason is not "built before build times were recorded"."""
        import src.kg.workspace as workspace_module

        def stopped(workspace, **kwargs):
            raise KeyboardInterrupt("stopped")

        monkeypatch.setattr(workspace_module, "write_workspace_build", stopped)
        with pytest.raises(KeyboardInterrupt):
            _write(tmp_path / "ws")
        read = read_workspace_build(tmp_path / "ws",
                                    file_sha256(tmp_path / "ws" / "split_manifest.json"))
        assert read.state == "not_recorded"
        assert "its build stopped before writing one" in read.reason
        assert "built before build times were recorded" not in read.reason

    def test_a_record_of_another_manifest_is_not_this_build(self, built, tmp_path):
        """A rebuild that stopped after its manifest, or one by a revision that
        does not write the record, leaves the old record beside a new manifest."""
        workspace, _ = self._copy(built, tmp_path)
        read = read_workspace_build(workspace, "b" * 64)
        assert read.state == "not_recorded" and read.built_at is None
        assert "describes another split_manifest.json" in read.reason

    def test_without_a_manifest_nothing_is_paired(self, built, tmp_path):
        workspace, _ = self._copy(built, tmp_path)
        read = read_workspace_build(workspace, None)
        assert read.state == "not_recorded" and read.reason == (
            "there is no readable split_manifest.json for a workspace_build.json to describe")

    @pytest.mark.parametrize("record", [None, b"[]", b"{not json"],
                             ids=["absent", "not-an-object", "not-json"])
    def test_without_a_manifest_the_record_is_not_read(self, tmp_path, monkeypatch, record):
        """The missing manifest is the reason, whatever is or is not beside it;
        the record is not even opened."""
        import src.utils.fingerprint as fingerprint

        if record is not None:
            (tmp_path / WORKSPACE_BUILD_FILENAME).write_bytes(record)
        monkeypatch.setattr(fingerprint, "read_once",
                            lambda path: pytest.fail(f"{path} was read"))
        read = read_workspace_build(tmp_path, None)
        assert read.state == "not_recorded"
        assert "no readable split_manifest.json" in read.reason

    def test_a_graph_only_workspace_says_it_has_no_manifest(self, tmp_path):
        """A graph-only build today writes neither file; it was not "built
        before build times were recorded"."""
        _write(tmp_path / "ws", samples=False)
        read = read_workspace_build(tmp_path / "ws", None)
        assert "no readable split_manifest.json" in read.reason
        assert "M5-1" not in read.reason

    @pytest.mark.parametrize("content, fragment", [
        (b"\xff\xfe not utf-8", "not UTF-8 JSON"),
        (b"{not json", "not UTF-8 JSON"),
        (b"[]", "not a JSON object"),
        (json.dumps({"schema_version": 2, "built_at": "2026-10-20T00:00:00Z",
                     "code_revision": {}, "split_manifest_sha256": "c" * 64}).encode(),
         "schema_version is 2"),
        (json.dumps({"schema_version": 1, "built_at": "yesterday",
                     "code_revision": {}, "split_manifest_sha256": "c" * 64}).encode(),
         "built_at is not a UTC time"),
        (json.dumps({"schema_version": 1, "built_at": "2026-10-20T00:00:00Z",
                     "code_revision": "abc", "split_manifest_sha256": "c" * 64}).encode(),
         "code_revision is not an object"),
        (json.dumps({"schema_version": 1, "built_at": "2026-10-20T00:00:00Z",
                     "code_revision": {}}).encode(),
         "split_manifest_sha256 is not a SHA-256"),
    ])
    def test_a_malformed_record_is_not_recorded(self, tmp_path, content, fragment):
        (tmp_path / WORKSPACE_BUILD_FILENAME).write_bytes(content)
        read = read_workspace_build(tmp_path, "c" * 64)
        assert read.state == "not_recorded" and read.built_at is None
        assert fragment in read.reason

    def test_a_well_formed_record_of_this_manifest_is_recorded(self, tmp_path):
        (tmp_path / WORKSPACE_BUILD_FILENAME).write_bytes(encode_workspace_build(
            built_at="2026-10-20T00:00:00Z", code_revision=_REVISION,
            split_manifest_sha256="c" * 64))
        read = read_workspace_build(tmp_path, "c" * 64)
        assert read == ("recorded", "2026-10-20T00:00:00Z", _REVISION, None, None, None)

    def test_a_record_4f634d2_wrote_is_recorded_as_written(self, tmp_path):
        """K00's historical load (2026-12-19): the build record 4f634d2 wrote
        beside its manifest (`tests/fixtures/history/4f634d2`, its README says
        how), on a copy that was not a git checkout, so its code revision is
        unrecorded; read as written, never as an older revision's."""
        workspace = REPO_ROOT / "tests" / "fixtures" / "history" / "4f634d2" / "workspace"
        read = read_workspace_build(workspace, file_sha256(workspace / "split_manifest.json"))
        assert (read.state, read.built_at) == ("recorded", "2026-12-19T09:16:00Z")
        assert read.code_revision["state"] == "unrecorded" and read.code_revision["revision"] is None
        assert (read.sources, read.sources_problem) == (None, None), "built before K01: none"


def test_the_writer_refuses_what_the_reader_would_not_read():
    with pytest.raises(ValueError, match="built_at is not a UTC time"):
        encode_workspace_build(built_at="2026-10-20 00:00", code_revision=_REVISION,
                               split_manifest_sha256="c" * 64)
    with pytest.raises(ValueError, match="split_manifest_sha256"):
        encode_workspace_build(built_at="2026-10-20T00:00:00Z", code_revision=_REVISION,
                               split_manifest_sha256="short")


# ---------------------------------------------------------------------------
# The sources section (KG K01 commit 2, BACKLOG 123, 2026-12-20)
# ---------------------------------------------------------------------------
_SECTION = {"rule": "build-sources/1", "roles": {
    "hpo": {"sha256": "6" * 64, "filename": "hp.obo", "named_by": "store",
            "receipts": [{"name": "receipt-20261221T090000Z-sources-1.json", "method": "download",
                          "acquired_at": "2026-12-21T09:00:00Z",
                          "declared_version": "hp/releases/2026-09-01"}]},
    "genes_to_phenotype": {"sha256": "6" * 64, "filename": "genes_to_phenotype.txt",
                           "named_by": "path", "receipts": None}}}
#: A receipt's release facts as this version writes them, and the trio a build records (K01 commit 3).
_FACTS = {"release": "2026-09-01", "release_basis": "declared", "release_request": "2026-09-01",
          "product": "hp.obo", "release_rule": "release-of/1"}
_TRIO = {"release_rule": "release-of/1", "ontology": {"release": "2026-09-01", "basis": "declared"},
         "phenotype_hpoa": {"release": "2026-09-01", "basis": "declared"},
         "genes_to_phenotype": {"release": None, "basis": "none"}, "verdict": "same"}


#: A fact the receipt file does not hold at all (K01 fix round 3, 2026-12-21).
_ABSENT = object()


def _receipt(section):
    return section["roles"]["hpo"]["receipts"][0]


class TestTheSourcesSection:
    """**How each file was named, in the build record** (the K01-K03 design, revision 3, D1.3, D1.4, §3.3): a
    new top-level ``sources`` section beside the four fields, of the rule ``build-sources/1``, which an older
    version's reader ignores (F5) and the export carries byte for byte (F14). It holds no path: the workspaces
    list answers anyone. A section this version cannot read is said, never read, and never makes the record
    ``not_recorded``."""

    def test_written_and_read_back(self, tmp_path):
        (tmp_path / WORKSPACE_BUILD_FILENAME).write_bytes(encode_workspace_build(
            built_at="2026-10-20T00:00:00Z", code_revision=_REVISION, split_manifest_sha256="c" * 64,
            sources=_SECTION))
        record = json.loads((tmp_path / WORKSPACE_BUILD_FILENAME).read_text(encoding="utf-8"))
        assert sorted(record) == ["built_at", "code_revision", "schema_version", "sources",
                                  "split_manifest_sha256", "what_this_is"]
        read = read_workspace_build(tmp_path, "c" * 64)
        assert (read.state, read.sources, read.sources_problem) == ("recorded", _SECTION, None)

    def test_a_name_that_holds_a_backslash_is_a_file_name(self, tmp_path):
        """K01 fix round 4 (2026-12-21; the adversarial probe of 1889f985, F1): a file's name in the section is
        what the dataset record holds as one, the name `Path` gives (`provenance.source_entry`), so a backslash,
        which a Linux file name may hold, is part of the name; a name with "/" is still a path (``a-path``,
        ``receipt-name-a-path``). K01 commit 2 refused a backslash in the section alone, so a build of a file
        named ``hp\\copy.obo`` refused ("its roles.hpo.filename is not a file name"), where 768e217f built it."""
        section = json.loads(json.dumps(_SECTION))
        section["roles"]["hpo"]["filename"] = "hp\\copy.obo"
        _receipt(section)["name"] = "receipt-20261221T090000Z-sources-1\\copy.json"
        (tmp_path / WORKSPACE_BUILD_FILENAME).write_bytes(encode_workspace_build(
            built_at="2026-10-20T00:00:00Z", code_revision=_REVISION, split_manifest_sha256="c" * 64,
            sources=section))
        read = read_workspace_build(tmp_path, "c" * 64)
        assert (read.state, read.sources, read.sources_problem) == ("recorded", section, None)

    def test_a_write_with_no_section_writes_none(self, built):
        """The demo and every caller that names no files (`write_workspace` without `build_sources`)."""
        workspace, _, _ = built
        assert "sources" not in json.loads((workspace / WORKSPACE_BUILD_FILENAME).read_text(encoding="utf-8"))
        read = read_workspace_build(workspace, file_sha256(workspace / "split_manifest.json"))
        assert (read.state, read.sources, read.sources_problem) == ("recorded", None, None)

    @pytest.mark.parametrize("change, fragment", [
        (lambda s: s.update(rule="build-sources/2"), "written by another version, not read"),
        (lambda s: s.update(roles=[]), "roles is not an object"),
        (lambda s: s["roles"].update(hp={}), "'hp', which is not a source role"),
        (lambda s: s["roles"]["hpo"].update(sha256="short"), "roles.hpo.sha256 is not a SHA-256"),
        (lambda s: s["roles"]["hpo"].update(filename="/srv/sources/hp.obo"), "roles.hpo.filename is not a"),
        (lambda s: s["roles"]["hpo"].update(named_by="guessed"), "roles.hpo.named_by is not one of"),
        (lambda s: s["roles"]["hpo"].update(receipts=[{"method": "download"}]),
         "roles.hpo.receipts is not a list of receipts"),
        (lambda s: s["roles"]["hpo"].update(filename="bad\ud800name"), "not plain data"),
        (lambda s: s.update(hpo_trio={"verdict": "probably"}), "its hpo_trio is not an object whose verdict"),
        (lambda s: s.update(hpo_trio=None), "its hpo_trio is not an object whose verdict"),
        # K01 fix round 1 (K01-P1-1, 2026-12-20): the facts the section carries are held to the rules a
        # receipt's are (I2, §2.2). At f4e50efa each of these was read `recorded` and passed on as written.
        (lambda s: s.update(hpo_trio={**_TRIO, "release_rule": "release-of/2"}),
         "its hpo_trio.release_rule is not release-of/1: written by another version, not read"),
        (lambda s: s.update(hpo_trio={k: v for k, v in _TRIO.items() if k != "release_rule"}),
         "its hpo_trio.release_rule is not release-of/1: written by another version, not read"),
        (lambda s: s.update(hpo_trio={**_TRIO, "ontology": {"release": "latest", "basis": "declared"}}),
         "its hpo_trio.ontology is not a release and how it is known"),
        (lambda s: s.update(hpo_trio={**_TRIO, "ontology": {"release": "2026-09-01", "basis": "vibes"}}),
         "its hpo_trio.ontology is not a release and how it is known"),
        (lambda s: s.update(hpo_trio={**_TRIO, "phenotype_hpoa": {"release": "2026-09-01", "basis": "none"}}),
         "its hpo_trio.phenotype_hpoa is not a release and how it is known"),
        (lambda s: s.update(hpo_trio={**_TRIO, "phenotype_hpoa": {"release": "2026-08-01", "basis": "declared"}}),
         "its hpo_trio.verdict is not the verdict of its releases"),
        (lambda s: _receipt(s).update(_FACTS, release="latest"),
         "its roles.hpo.receipts[0].release is not readable here"),
        (lambda s: _receipt(s).update(_FACTS, release_basis="guessed"),
         "its roles.hpo.receipts[0].release_basis is not readable here"),
        (lambda s: _receipt(s).update(_FACTS, release_request="latest"),
         "its roles.hpo.receipts[0].release_request is not readable here"),
        (lambda s: _receipt(s).update(_FACTS, product=7),
         "its roles.hpo.receipts[0].product is not readable here"),
        (lambda s: _receipt(s).update(_FACTS, release_rule="release-of/9"),
         "its roles.hpo.receipts[0].release_rule is not release-of/1: written by another version, not read"),
        # K01 fix round 2 (K01-P2-1, 2026-12-20): a release whose rule is not text, or that has none, is not
        # release-of/1 either, as the trio's (trio-no-rule); at d5651067 the null and absent rules were read.
        (lambda s: _receipt(s).update(_FACTS, release_rule=2),
         "its roles.hpo.receipts[0].release_rule is not release-of/1: written by another version, not read"),
        (lambda s: _receipt(s).update(_FACTS, release_rule=None),
         "its roles.hpo.receipts[0].release_rule is not release-of/1: written by another version, not read"),
        (lambda s: _receipt(s).update({k: v for k, v in _FACTS.items() if k != "release_rule"}),
         "its roles.hpo.receipts[0].release_rule is not release-of/1: written by another version, not read"),
        (lambda s: _receipt(s).update(_FACTS, release_basis="read_now"),
         "its roles.hpo.receipts[0].release_basis is not readable here"),
        (lambda s: _receipt(s).update(_FACTS, unreadable=["locator"]),
         "its roles.hpo.receipts[0].unreadable is not a list of the release facts it does not hold"),
        (lambda s: _receipt(s).update(_FACTS, unreadable=["release"]),
         "its roles.hpo.receipts[0].unreadable is not a list of the release facts it does not hold"),
        (lambda s: _receipt(s).update(method="teleport"), "its roles.hpo.receipts[0].method is not one of"),
        (lambda s: _receipt(s).update(acquired_at=None), "its roles.hpo.receipts[0].acquired_at is not text"),
        (lambda s: _receipt(s).update(declared_version=7),
         "its roles.hpo.receipts[0].declared_version is not text or null"),
        (lambda s: _receipt(s).update(name="/srv/sources/hpo/receipt.json"),
         "its roles.hpo.receipts[0].name is not a file name"),
        # 2026-12-21 (K probe 2's R1): an empty name is no file name; no test refused it.
        (lambda s: s["roles"]["hpo"].update(filename=""), "roles.hpo.filename is not a"),
        (lambda s: _receipt(s).update(name=""), "its roles.hpo.receipts[0].name is not a file name"),
        # K01 fix round 3 (2026-12-21). K01-P3-1: a basis held alone, with no release and no rule, is not
        # release-of/1's. K01-P3-2: ``requested`` is the release a release Get asked for (D1.5), so beside another
        # request, or none, it is not read; at 714032b4 both requested states were read as recorded.
        (lambda s: _receipt(s).update(release_basis="none"),
         "its roles.hpo.receipts[0].release_rule is not release-of/1: written by another version, not read"),
        (lambda s: _receipt(s).update(_FACTS, release_basis="requested", release_request="2026-06-01"),
         "its roles.hpo.receipts[0].release is not readable here"),
        (lambda s: _receipt(s).update(_FACTS, release_basis="requested", release_request=None),
         "its roles.hpo.receipts[0].release is not readable here"),
    ], ids=["another-rule", "roles-not-an-object", "not-a-role", "digest", "a-path", "named-by",
            "receipt-without-name", "not-text", "trio-verdict", "trio-null", "trio-another-rule",
            "trio-no-rule", "trio-latest", "trio-basis", "trio-basis-without-its-release",
            "trio-verdict-not-its-releases", "fact-latest", "fact-basis", "fact-request-latest",
            "fact-not-text", "fact-another-rule", "fact-rule-a-number", "fact-rule-null", "fact-no-rule",
            "fact-basis-read-now", "fact-unreadable-not-a-fact",
            "fact-unreadable-but-held", "receipt-method", "receipt-acquired-at",
            "receipt-declared-version", "receipt-name-a-path", "empty-file-name", "receipt-name-empty",
            "fact-basis-alone", "fact-requested-not-its-request", "fact-requested-no-request"])
    def test_a_section_this_version_cannot_read_is_said_and_the_record_stays_recorded(
            self, tmp_path, change, fragment):
        record = json.loads(encode_workspace_build(
            built_at="2026-10-20T00:00:00Z", code_revision=_REVISION, split_manifest_sha256="c" * 64))
        section = json.loads(json.dumps(_SECTION))
        change(section)
        record["sources"] = section
        text = json.dumps(record)  # a lone surrogate as JSON's escape, as a hand edit leaves it
        (tmp_path / WORKSPACE_BUILD_FILENAME).write_text(text, encoding="utf-8")
        read = read_workspace_build(tmp_path, "c" * 64)
        assert (read.state, read.built_at, read.sources) == ("recorded", "2026-10-20T00:00:00Z", None)
        assert read.sources_problem.startswith("its sources section is not read: ")
        assert fragment in read.sources_problem
        with pytest.raises(ValueError, match="its sources section"):
            encode_workspace_build(built_at="2026-10-20T00:00:00Z", code_revision=_REVISION,
                                   split_manifest_sha256="c" * 64,
                                   sources=json.loads(text)["sources"])

    def test_the_writer_refuses_a_section_before_anything_is_written(self, tmp_path):
        from scripts.setup_demo import build_demo_kg
        from src.kg.workspace import SampleBudget, WorkspaceRefusal, write_workspace

        with pytest.raises(WorkspaceRefusal, match="the sources section this build would record"):
            write_workspace(build_demo_kg(), tmp_path / "ws", feature_dim=8,
                            samples=SampleBudget(num_train=20, num_val=5, val_disease_fraction=0.2),
                            build_sources={"rule": "build-sources/1", "roles": {"hp": {}}})
        assert not (tmp_path / "ws").exists()

    @pytest.mark.parametrize("refused", ["sources-section", "provenance-not-serialised"])
    def test_the_writer_never_says_what_was_written_its_build_says_it(self, tmp_path, monkeypatch, refused):
        """K01 fix round 3 (K01-P2-2, 2026-12-21): `WorkspaceRefusal` is raised before anything is written, and
        its caller, the build, says "Nothing was written." (the class's contract). Two of its refusals said
        "Nothing has been written." themselves, so the build said it twice: the sources section's (K01) and the
        provenance's that cannot be serialised (from before K01)."""
        from scripts.setup_demo import build_demo_kg
        from src.kg import provenance
        from src.kg.workspace import SampleBudget, WorkspaceRefusal, write_workspace

        given = {"build_sources": {"rule": "build-sources/1", "roles": {"hp": {}}}}
        if refused == "provenance-not-serialised":
            # A record its own rule passes and no encoder takes: the branch the record's rule now guards (R12S-1).
            def unserialisable(record):
                raise TypeError("not serialisable")

            monkeypatch.setattr(provenance, "build_provenance", lambda **kwargs: {})
            monkeypatch.setattr(provenance, "encode_provenance", unserialisable)
            given = {"sources": [], "source_counters": {}}
        with pytest.raises(WorkspaceRefusal) as caught:
            write_workspace(build_demo_kg(), tmp_path / "ws", feature_dim=8,
                            samples=SampleBudget(num_train=20, num_val=5, val_disease_fraction=0.2), **given)
        assert "othing" not in str(caught.value), str(caught.value)
        assert not (tmp_path / "ws").exists()

    def test_a_build_whose_receipts_it_cannot_record_says_nothing_was_written_once_and_the_step(self, tmp_path):
        """K01 fix round 3 (K01-P2-2, 2026-12-21): a stored file's receipts are the one part of the build
        record's ``sources`` section a build reads from outside itself; one it cannot record refuses the build
        with the step that mends it in the store, and "Nothing was written." once. At 714032b4 it said "Nothing
        has been written. Nothing was written." and no step."""
        from src.evaluation.workspace_check import verify_workspace
        from src.kg.workspace import SampleBudget
        from src.kg.workspace_build import (
            BuildRefused,
            SourceInput,
            WorkspaceBuildRequest,
            build_workspace,
        )

        fixture = REPO_ROOT / "tests" / "fixtures" / "sources"
        files = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
                 "genes_to_phenotype": "genes_to_phenotype.txt"}
        receipt = {"name": "receipt-20261221T090000Z-sources-1.json", "method": "teleport",
                   "acquired_at": "2026-12-21T09:00:00Z", "declared_version": "hp/releases/2026-09-01"}
        sources = {role: SourceInput(fixture / name) for role, name in files.items()}
        sources["hpo"] = SourceInput(fixture / "hp.obo", named_by="store", receipts=(receipt,))
        (tmp_path / "workspaces").mkdir()
        target = tmp_path / "workspaces" / "ws"
        with pytest.raises(BuildRefused) as caught:
            build_workspace(WorkspaceBuildRequest(
                target=target, sources=sources, feature_dim=64,
                samples=SampleBudget(num_train=200, num_val=50, val_disease_fraction=0.2, seed=42)),
                verify=verify_workspace)
        said = str(caught.value)
        assert said.startswith("the sources section this build would record is unusable: its "
                               "roles.hpo.receipts[0].method is not one of "), said
        assert said.endswith(". Remove that receipt from the source files folder, then build again. Nothing "
                             "was written."), said
        assert said.count("othing") == 1, said
        assert list((tmp_path / "workspaces").iterdir()) == []

    def test_the_section_reads_a_receipts_facts_as_the_receipt_does(self, tmp_path):
        """K01 fix round 1 (K01-P1-1, 2026-12-20): one reading of a receipt's release facts, `read_receipt`'s.
        A receipt file whose facts this version cannot read is read with them None and named in
        ``unreadable``; the section a build writes from it (`sources_section`) holds them so and reads back
        as written. The same facts as the file holds them are never read from a section (the cases above)."""
        from src.kg import source_store
        from src.kg.workspace_build import SourceInput, WorkspaceBuildRequest, sources_section

        held = {"format": "shepherd-source-receipt/1", "role": "hpo", "sha256": "6" * 64, "size_bytes": 1,
                "filename": "hp.obo", "declared_version": "hp/releases/2026-09-01",
                "verification": "buildable", "method": "download", "locator": "http://127.0.0.1:1/hp.obo",
                "resolved": [], "counts": {"terms": 1}, "acquired_at": "2026-12-21T09:00:00Z",
                "job_id": "sources-1", "release": "latest", "release_basis": "guessed",
                "release_request": "latest", "product": "hp.obo", "release_rule": "release-of/9"}
        path = tmp_path / "receipt-20261221T090000Z-sources-1.json"
        path.write_text(json.dumps(held), encoding="utf-8")
        receipt = source_store.read_receipt(path)
        assert (receipt.release, receipt.release_basis, receipt.release_request) == (None, None, None)
        request = WorkspaceBuildRequest(target=tmp_path / "ws", sources={"hpo": SourceInput(
            path=tmp_path / "hp.obo", expect_sha256="6" * 64, named_by="store",
            receipts=({**receipt.as_json(), "name": path.name},))})
        section = sources_section(request, {"hpo": ("6" * 64, "hp.obo")})
        assert {key: _receipt(section).get(key) for key in (*_FACTS, "unreadable")} == {
            "release": None, "release_basis": None, "release_request": None, "product": "hp.obo",
            "release_rule": "release-of/9", "unreadable": ["release", "release_basis", "release_request"]}
        (tmp_path / WORKSPACE_BUILD_FILENAME).write_bytes(encode_workspace_build(
            built_at="2026-10-20T00:00:00Z", code_revision=_REVISION, split_manifest_sha256="c" * 64,
            sources=section))
        read = read_workspace_build(tmp_path, "c" * 64)
        assert (read.state, read.sources, read.sources_problem) == ("recorded", section, None)

    @pytest.mark.parametrize("held", [
        {"release_rule": 2}, {"release_rule": {"name": "release-of", "version": 2}}, {"release_rule": ""},
        {"release_rule": None}, {}, {"release_rule": "release-of/1", "release_basis": "read_now"},
        # K01 fix round 3 (2026-12-21): a basis held alone (K01-P3-1), and a requested release beside another
        # request or none (K01-P3-2).
        {"release": _ABSENT, "release_basis": "none"},
        {"release_rule": "release-of/1", "release_basis": "requested", "release_request": "2026-06-01"},
        {"release_rule": "release-of/1", "release_basis": "requested", "release_request": _ABSENT},
    ], ids=["rule-a-number", "rule-an-object", "rule-empty", "rule-null", "no-rule", "basis-read-now",
            "basis-alone", "requested-not-its-request", "requested-no-request"])
    def test_a_receipts_release_of_no_rule_it_knows_is_recorded_as_no_release(self, tmp_path, held):
        """K01 fix round 2 (K01-P2-1, 2026-12-20; I2, §2.2): a receipt's release is read only under the rule
        this version knows and with a basis it reads. A rule it cannot read, or none, or a basis it cannot read
        (``read_now`` is never written, D1.12) leaves the receipt with no release, and the section a build
        writes from it records none, as the trio's reader would. At d5651067 `read_receipt` read each as
        release 2026-07-07, and a ``--source`` build recorded it so, read back ``recorded``. *K01 fix round 3
        (2026-12-21):* a basis held alone, with no release and no rule (K01-P3-1: probe 3's MF6 passed every
        param), and a ``requested`` release beside another request or none (K01-P3-2: read as asked at
        714032b4) are read and recorded so too."""
        from src.kg import source_store
        from src.kg.workspace_build import SourceInput, WorkspaceBuildRequest, sources_section

        facts = {"release": "2026-07-07", "release_basis": "declared", "release_request": None,
                 "product": "hp.obo", **held}
        path = tmp_path / "receipt-20261221T090000Z-sources-1.json"
        path.write_text(json.dumps({
            "format": "shepherd-source-receipt/1", "role": "hpo", "sha256": "6" * 64, "size_bytes": 1,
            "filename": "hp.obo", "declared_version": "hp/releases/2026-09-01", "verification": "buildable",
            "method": "server_file", "locator": "hp.obo", "resolved": [], "counts": {"terms": 1},
            "acquired_at": "2026-12-21T09:00:00Z", "job_id": "sources-1",
            **{k: v for k, v in facts.items() if v is not _ABSENT}}), encoding="utf-8")
        receipt = source_store.read_receipt(path)
        assert (receipt.release, receipt.release_basis) == (None, None)
        assert {"release", "release_basis"} <= set(receipt.unreadable)
        request = WorkspaceBuildRequest(target=tmp_path / "ws", sources={"hpo": SourceInput(
            path=tmp_path / "hp.obo", expect_sha256="6" * 64, named_by="store",
            receipts=({**receipt.as_json(), "name": path.name},))})
        section = sources_section(request, {"hpo": ("6" * 64, "hp.obo")})
        assert (_receipt(section)["release"], _receipt(section)["release_basis"]) == (None, None)
        (tmp_path / WORKSPACE_BUILD_FILENAME).write_bytes(encode_workspace_build(
            built_at="2026-10-20T00:00:00Z", code_revision=_REVISION, split_manifest_sha256="c" * 64,
            sources=section))
        read = read_workspace_build(tmp_path, "c" * 64)
        assert (read.state, read.sources, read.sources_problem) == ("recorded", section, None)

    def test_a_stored_files_receipts_keep_their_facts_and_never_a_locator_or_job_id(self, tmp_path):
        """§3.3, D1.4: each receipt of a stored file is kept as its name and the facts of how, when and as which
        release the file was got; its locator, the addresses it was redirected through and its job id are
        left out, since the workspaces list answers anyone. The keys are written out here, never read from
        `artifacts.BUILD_RECEIPT_FACTS` (K01 fix round 1, K01-P1-4, 2026-12-20: a locator added to that
        constant failed no test)."""
        from src.kg.source_store import Receipt
        from src.kg.workspace_build import SourceInput, WorkspaceBuildRequest, sources_section

        asked = "http://127.0.0.1:8000/obo/hp/releases/2026-09-01/hp.obo"
        hop = "http://mirror.invalid/asset/hp.obo"
        receipt = Receipt(role="hpo", sha256="6" * 64, size_bytes=1, filename="hp.obo",
                          declared_version="hp/releases/2026-09-01", verification="buildable",
                          method="download", locator=asked, resolved=(hop,), counts={"terms": 1},
                          acquired_at="2026-12-21T09:00:00Z", job_id="sources-20261221-090000-abcdef",
                          **_FACTS)
        request = WorkspaceBuildRequest(target=tmp_path / "ws", sources={"hpo": SourceInput(
            path=tmp_path / "hp.obo", expect_sha256="6" * 64, named_by="store",
            receipts=({**receipt.as_json(), "name": receipt.file_name()},))})
        section = sources_section(request, {"hpo": ("6" * 64, "hp.obo")})
        assert _receipt(section) == {"name": receipt.file_name(), "method": "download",
                                     "acquired_at": "2026-12-21T09:00:00Z",
                                     "declared_version": "hp/releases/2026-09-01", **_FACTS}
        text = json.dumps(section)
        assert asked not in text and hop not in text and "127.0.0.1" not in text


class TestTheHpoTrio:
    """**The HPO trio as the build parsed it** (KG K01 commit 3, BACKLOG 123, 2026-12-20; the K01-K03 design,
    revision 3, D1.9): the section's ``hpo_trio`` records the release of the HPO ontology, of phenotype.hpoa
    (its ``#hpo-version:``) and of the gene file, each with how it is known by ``release-of/1``, and the
    verdict; a mixed trio is recorded, never refused."""

    @staticmethod
    def _read(declared, hpo_version):
        from src.data_sources.hpo_annotations import AnnotationRead

        # As the parser reads a plain ``#version:`` line: the declared version, the same as written.
        return AnnotationRead("a" * 64, 1, declared, hpo_version, declared)

    @pytest.mark.parametrize("ontology,hpoa,verdict", [
        ("hp/releases/2026-09-01", ("2026-09-02", ".../hp/releases/2026-09-01/hp.json"), "same"),
        ("hp/releases/2026-09-01", ("2026-09-02", ".../hp/releases/2026-08-01/hp.json"), "differs"),
        ("hp/releases/2026-09-01", ("2026-09-02", None), "not_known"),
        (None, ("2026-09-02", ".../hp/releases/2026-09-01/hp.json"), "not_known"),
        ("v2026-09-01", ("2026-09-02", ".../hp/releases/2026-09-01/hp.json"), "not_known"),
    ], ids=["same", "differs", "hpoa-no-hpo-version", "ontology-declares-none", "ontology-unreadable"])
    def test_the_verdict(self, ontology, hpoa, verdict):
        from src.kg.workspace_build import hpo_trio

        trio = hpo_trio(ontology, self._read(*hpoa))
        assert trio["verdict"] == verdict and trio["release_rule"] == "release-of/1"
        assert trio["genes_to_phenotype"] == {"release": None, "basis": "none"}

    def test_each_value_with_its_basis(self):
        from src.kg.workspace_build import hpo_trio

        assert hpo_trio("hp/releases/2026-09-01", self._read("2026-09-02", None)) == {
            "release_rule": "release-of/1",
            "ontology": {"release": "2026-09-01", "basis": "declared"},
            "phenotype_hpoa": {"release": None, "basis": "unreadable"},
            "genes_to_phenotype": {"release": None, "basis": "none"},
            "verdict": "not_known"}

    def test_written_and_read_back_in_the_section(self, tmp_path):
        from src.kg.workspace_build import hpo_trio

        section = {**_SECTION, "hpo_trio": hpo_trio(
            "hp/releases/2026-09-01", self._read("2026-09-02", ".../hp/releases/2026-09-01/hp.json"))}
        (tmp_path / WORKSPACE_BUILD_FILENAME).write_bytes(encode_workspace_build(
            built_at="2026-10-20T00:00:00Z", code_revision=_REVISION, split_manifest_sha256="c" * 64,
            sources=section))
        read = read_workspace_build(tmp_path, "c" * 64)
        assert (read.state, read.sources, read.sources_problem) == ("recorded", section, None)

