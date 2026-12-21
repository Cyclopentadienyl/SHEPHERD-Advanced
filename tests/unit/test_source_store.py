"""
The source store: kept once by content, with receipts, never rewritten.
========================================================================
`src/kg/source_store.py`, `src/utils/file_modes.place_new` and the thin
listers `server_lists.list_sources` / `resolve_source` (the Datasets round,
INTERFACE_SPEC §2.6). What these pin:

- **identical bytes are one file with several receipts** (A07), and different
  bytes are a new directory that leaves the old one untouched;
- **nothing is replaced**: a file of another size already kept under the same
  digest is refused, a receipt is never rewritten, and the placement is the
  no-clobber one (`place_new`), which a plain rename would not be;
- **a receipt is the commit point**: a stored file with no receipt is listed
  as of unknown origin (not usable by a build until Check adopts it), and
  `resolve` needs a receipt saying the file was checked as buildable;
- **reading the store hashes nothing** and touches no network (A07, offline);
- a receipt is 0644, plain data, in `RECEIPT_FORMAT`, and an unreadable or
  foreign one is listed as a problem, never trusted.

Module: tests/unit/test_source_store.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import stat
from pathlib import Path

import pytest

from src.api.services import server_lists
from src.config import server_settings
from src.config.kg_sources import SOURCE_ROLES
from src.kg import source_store
from src.kg.source_store import Receipt, SourceRefused
from src.utils import file_modes

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "sources"
#: The source store 4f634d2 wrote (K00, 2026-12-19; its README says how).
HISTORY_4F634D2 = Path(__file__).resolve().parents[1] / "fixtures" / "history" / "4f634d2"


def _staged(directory: Path, data: bytes, name: str = "staged.part") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_bytes(data)
    return path


def _receipt(data: bytes, *, role: str = "phenotype_hpoa", job_id: str = "sources-1",
             method: str = "download", at: str = "2026-11-29T07:15:05Z",
             verification: str = "buildable") -> Receipt:
    return Receipt(role=role, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data),
                   filename=source_store.canonical_name(role) if role != "hpo"
                   else "hp.obo",
                   declared_version="2026-09-02", verification=verification, method=method,
                   locator="https://purl.example/phenotype.hpoa", resolved=("https://a.example/x",),
                   counts={"rows": 3, "rows_with_hp_id": 2}, acquired_at=at, job_id=job_id)


@pytest.fixture
def root(tmp_path):
    directory = tmp_path / "sources"
    directory.mkdir()
    return directory


class TestPublish:

    def test_one_file_and_one_receipt(self, root):
        data = (FIXTURE / "phenotype.hpoa").read_bytes()
        staged = _staged(root / ".incoming" / "sources-1", data)
        stored = source_store.publish(root, "phenotype_hpoa", staged, _receipt(data))

        digest = hashlib.sha256(data).hexdigest()
        assert stored.path == root / "phenotype_hpoa" / digest / "phenotype.hpoa"
        assert stored.path.read_bytes() == data and stored.size_bytes == len(data)
        assert stored.problem is None and stored.buildable
        assert not staged.exists(), "the staged name is removed"
        [receipt] = stored.receipts
        assert receipt.method == "download" and receipt.declared_version == "2026-09-02"
        receipt_file = stored.path.parent / "receipt-20261129T071505Z-sources-1.json"
        assert json.loads(receipt_file.read_text())["format"] == source_store.RECEIPT_FORMAT
        assert stat.S_IMODE(receipt_file.stat().st_mode) == 0o644

    def test_identical_bytes_are_one_file_with_two_receipts(self, root):
        """A07: the same bytes acquired twice, by two methods."""
        data = (FIXTURE / "genes_to_phenotype.txt").read_bytes()
        role = "genes_to_phenotype"
        first = source_store.publish(root, role, _staged(root / "a", data),
                                     _receipt(data, role=role, job_id="sources-1"))
        inode = first.path.stat().st_ino
        second = source_store.publish(
            root, role, _staged(root / "b", data),
            _receipt(data, role=role, job_id="sources-2", method="server_file",
                     at="2026-11-29T08:00:00Z"))

        assert second.path == first.path and second.path.stat().st_ino == inode
        assert [r.job_id for r in second.receipts] == ["sources-1", "sources-2"]
        assert [r.method for r in second.receipts] == ["download", "server_file"]
        assert len(list(second.path.parent.iterdir())) == 3

    def test_different_bytes_are_a_new_directory_and_the_old_one_is_untouched(self, root):
        old = b"#version: 1\nMONDO:1\tx\t\tHP:0000001\n"
        new = b"#version: 2\nMONDO:1\tx\t\tHP:0000002\n"
        kept = source_store.publish(root, "phenotype_hpoa", _staged(root / "a", old), _receipt(old))
        before = {p.name: p.read_bytes() for p in kept.path.parent.iterdir()}
        source_store.publish(root, "phenotype_hpoa", _staged(root / "b", new),
                             _receipt(new, job_id="sources-2"))

        assert {p.name: p.read_bytes() for p in kept.path.parent.iterdir()} == before
        assert len(source_store.list_store(root)) == 2

    def test_another_file_under_the_same_digest_is_refused_and_nothing_is_replaced(self, root):
        data = b"MONDO:1\tx\t\tHP:0000001\n"
        receipt = _receipt(data)
        directory = root / "phenotype_hpoa" / receipt.sha256
        directory.mkdir(parents=True)
        (directory / "phenotype.hpoa").write_bytes(b"something else entirely")
        staged = _staged(root / "a", data)

        with pytest.raises(SourceRefused, match="nothing was replaced"):
            source_store.publish(root, "phenotype_hpoa", staged, receipt)
        assert (directory / "phenotype.hpoa").read_bytes() == b"something else entirely"
        assert [p.name for p in directory.iterdir()] == ["phenotype.hpoa"]

    def test_a_kept_file_changed_without_a_change_of_size_is_never_reused(self, root):
        """Review fix DS-R3: the file kept under a digest's name is reused only
        when it hashes to that digest. One damaged in place, its size the
        same, used to be taken for the same bytes: getting the right file
        again added a receipt saying "buildable" to the damaged one."""
        data = (FIXTURE / "phenotype.hpoa").read_bytes()
        kept = source_store.publish(root, "phenotype_hpoa", _staged(root / "a", data),
                                    _receipt(data))
        damaged = data.replace(b"HP:", b"HQ:", 1)
        assert damaged != data and len(damaged) == len(data)
        kept.path.chmod(0o644)
        kept.path.write_bytes(damaged)
        before = sorted(p.name for p in kept.path.parent.iterdir())

        staged = _staged(root / "b", data)
        with pytest.raises(SourceRefused) as refused:
            source_store.publish(root, "phenotype_hpoa", staged,
                                 _receipt(data, job_id="sources-2", at="2026-11-29T08:00:00Z"))
        assert refused.value.level_reached == "buildable"
        assert "does not match its digest" in refused.value.reason
        assert "nothing was replaced" in refused.value.reason
        assert kept.path.read_bytes() == damaged, "the kept file was overwritten"
        assert sorted(p.name for p in kept.path.parent.iterdir()) == before, "a receipt was added"
        assert staged.read_bytes() == data, "the staged file is left for the caller"

    def test_a_link_kept_under_the_digest_is_not_followed(self, root, tmp_path):
        data = b"MONDO:1\tx\t\tHP:0000001\n"
        receipt = _receipt(data)
        directory = root / "phenotype_hpoa" / receipt.sha256
        directory.mkdir(parents=True)
        elsewhere = tmp_path / "elsewhere.hpoa"
        elsewhere.write_bytes(data)  # the right bytes, behind a link
        (directory / "phenotype.hpoa").symlink_to(elsewhere)

        with pytest.raises(SourceRefused, match="is not a regular file"):
            source_store.publish(root, "phenotype_hpoa", _staged(root / "a", data), receipt)
        assert [p.name for p in directory.iterdir()] == ["phenotype.hpoa"]

    def test_a_refusal_states_the_fact_and_names_its_cause(self, root, tmp_path, monkeypatch):
        """Review fix R12S-4 (2026-12-01): a refusal of a kept copy says what is in the
        way and that nothing was replaced, never what to do ("…remove it … and retry" was
        doubled by the page's own way forward); its cause tells a page which way forward
        applies. A copy that could not be looked at has none (removing it may not mend it)."""
        data = (FIXTURE / "phenotype.hpoa").read_bytes()
        kept = source_store.publish(root, "phenotype_hpoa", _staged(root / "a", data),
                                    _receipt(data))
        kept.path.chmod(0o644)
        kept.path.write_bytes(data.replace(b"HP:", b"HQ:", 1))
        with pytest.raises(SourceRefused) as refused:
            source_store.publish(root, "phenotype_hpoa", _staged(root / "b", data),
                                 _receipt(data, job_id="sources-2", at="2026-11-29T08:00:00Z"))
        assert refused.value.reason == (f"the copy kept as {kept.sha256[:12]} does not match its "
                                        "digest; nothing was replaced")
        assert refused.value.cause == source_store.KEPT_COPY_DIFFERS

        def unreadable(path):
            raise PermissionError(13, "Permission denied")

        kept.path.write_bytes(data)
        monkeypatch.setattr(source_store, "file_sha256", unreadable)
        with pytest.raises(SourceRefused) as refused:
            source_store.publish(root, "phenotype_hpoa", _staged(root / "c", data),
                                 _receipt(data, job_id="sources-3", at="2026-11-29T09:00:00Z"))
        assert refused.value.reason == (f"the copy kept as {kept.sha256[:12]} cannot be read "
                                        "(Permission denied); nothing was replaced")
        assert refused.value.cause is None

    def test_a_receipt_is_added_only_where_the_store_then_lists_the_file_usable(self, root):
        """Review fix R12S-3 (2026-12-01): the same bytes got again beside a receipt that
        cannot be read used to add a receipt and report the file kept and buildable while
        the store went on listing it not usable. Now `publish` reads the digest's folder as
        the store lists it and refuses with the store's own reason, naming that receipt, its
        cause `KEPT_RECEIPT_UNUSABLE`; no receipt is added. Once that receipt is removed,
        the same publish keeps the file, usable. **The fact and its consequence come first**
        (review fix R12S-R3, 2026-12-01), in the words a page's lead holds whole
        (`RECEIPT_IN_THE_WAY`); the receipt's own why follows them."""
        data = (FIXTURE / "phenotype.hpoa").read_bytes()
        kept = source_store.publish(root, "phenotype_hpoa", _staged(root / "a", data),
                                    _receipt(data))
        [bad] = kept.path.parent.glob("receipt-*.json")
        doc = json.loads(bad.read_text())
        doc["declared_version"] = "bad\ud800text"
        bad.write_text(json.dumps(doc))
        [before] = source_store.list_store(root)
        assert before.problem.startswith(f"the receipt {bad.name} cannot be read") and \
            not before.buildable

        again = _receipt(data, job_id="sources-2", at="2026-11-29T08:00:00Z")
        with pytest.raises(SourceRefused) as refused:
            source_store.publish(root, "phenotype_hpoa", _staged(root / "b", data), again)
        assert refused.value.cause == source_store.KEPT_RECEIPT_UNUSABLE
        assert refused.value.level_reached == "buildable"
        assert refused.value.reason == (
            f"the copy kept as {kept.sha256[:12]} is not usable while a receipt beside it cannot "
            f"be used; no receipt was added; {before.problem}")
        assert refused.value.reason.startswith(
            source_store.RECEIPT_IN_THE_WAY.format(copy=kept.sha256[:12]) + "; ")
        assert [p.name for p in kept.path.parent.glob("receipt-*.json")] == [bad.name]

        bad.unlink()
        stored = source_store.publish(root, "phenotype_hpoa", _staged(root / "c", data), again)
        assert stored.buildable and [r.job_id for r in stored.receipts] == ["sources-2"]

    def test_a_receipt_is_never_rewritten(self, root):
        data = b"MONDO:1\tx\t\tHP:0000001\n"
        source_store.publish(root, "phenotype_hpoa", _staged(root / "a", data), _receipt(data))
        path = next((root / "phenotype_hpoa").glob("*/receipt-*.json"))
        before = path.read_bytes()

        with pytest.raises(SourceRefused, match="never rewritten"):
            source_store.publish(root, "phenotype_hpoa", _staged(root / "b", data),
                                 _receipt(data, method="upload"))
        assert path.read_bytes() == before

    def test_a_receipt_for_another_role_or_name_is_refused(self, root):
        data = b"x"
        with pytest.raises(SourceRefused):
            source_store.publish(root, "hpo", _staged(root / "a", data), _receipt(data))
        bad = Receipt(**{**_receipt(data).__dict__, "filename": "../escape.hpoa"})
        with pytest.raises(SourceRefused, match="not a phenotype_hpoa file name"):
            source_store.publish(root, "phenotype_hpoa", _staged(root / "b", data), bad)
        assert not (root / "escape.hpoa").exists()


class TestPlaceNew:
    """The no-clobber placement the store and `publish_bytes(replace=False)` share."""

    def test_a_free_name_gets_the_file_and_the_staging_name_goes(self, tmp_path):
        staged = _staged(tmp_path, b"new", "s")
        file_modes.place_new(staged, tmp_path / "t")
        assert (tmp_path / "t").read_bytes() == b"new" and not staged.exists()

    @pytest.mark.parametrize("occupant", ["file", "dangling link", "empty directory"])
    def test_a_taken_name_is_never_replaced(self, tmp_path, occupant):
        target = tmp_path / "t"
        if occupant == "file":
            target.write_bytes(b"old")
        elif occupant == "dangling link":
            target.symlink_to(tmp_path / "nowhere")
        else:
            target.mkdir()
        staged = _staged(tmp_path, b"new", "s")

        with pytest.raises(FileExistsError):
            file_modes.place_new(staged, target)
        assert staged.read_bytes() == b"new", "the staged file is left for the caller"
        if occupant == "file":
            assert target.read_bytes() == b"old"
        elif occupant == "dangling link":
            assert target.is_symlink()
        else:
            assert target.is_dir()

    def test_without_hard_links_the_claim_still_refuses_a_taken_name(self, tmp_path, monkeypatch):
        def no_links(*args, **kwargs):
            raise PermissionError(1, "no hard links here")

        monkeypatch.setattr(os, "link", no_links)
        file_modes.place_new(_staged(tmp_path, b"new", "s"), tmp_path / "free")
        assert (tmp_path / "free").read_bytes() == b"new"
        with pytest.raises(FileExistsError):
            file_modes.place_new(_staged(tmp_path, b"newer", "s2"), tmp_path / "free")
        assert (tmp_path / "free").read_bytes() == b"new"


class TestListAndResolve:

    def _kept(self, root, data=b"MONDO:1\tx\t\tHP:0000001\n", **kwargs):
        return source_store.publish(root, "phenotype_hpoa", _staged(root / "s", data),
                                    _receipt(data, **kwargs))

    def test_an_unreceipted_file_is_listed_as_of_unknown_origin(self, root):
        """A publish interrupted between the file and its receipt."""
        data = (FIXTURE / "hp.obo").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        (root / "hpo" / digest).mkdir(parents=True)
        (root / "hpo" / digest / "hp.obo").write_bytes(data)

        [entry] = source_store.list_store(root)
        assert entry.receipts == () and entry.problem is None and not entry.buildable
        assert entry.size_bytes == len(data) and entry.filename == "hp.obo"
        with pytest.raises(SourceRefused, match="Check it first"):
            source_store.resolve(root, "hpo", digest)

    def test_a_kept_file_resolves_to_its_path(self, root):
        kept = self._kept(root)
        assert source_store.resolve(root, "phenotype_hpoa", kept.sha256) == kept.path

    @pytest.mark.parametrize("role,digest,words", [
        ("hpo", "0" * 64, "no hpo file"),
        ("phenotype_hpoa", "not-a-digest", "not a SHA-256"),
        ("other", "0" * 64, "not a source role"),
    ])
    def test_anything_else_is_refused(self, root, role, digest, words):
        self._kept(root)
        with pytest.raises(SourceRefused, match=words):
            source_store.resolve(root, role, digest)

    def test_a_receipt_that_does_not_describe_the_file_is_a_problem(self, root):
        kept = self._kept(root)
        kept.path.chmod(0o644)
        os.truncate(kept.path, 3)  # the file changed after its receipt was written
        [entry] = source_store.list_store(root)
        assert entry.problem and "describes" in entry.problem and not entry.buildable
        with pytest.raises(SourceRefused, match="describes"):
            source_store.resolve(root, "phenotype_hpoa", kept.sha256)

    @pytest.mark.parametrize("content,words", [
        (b"{not json", "cannot be read"),
        (json.dumps({"format": "other/1"}).encode(), "cannot be read"),
    ])
    def test_a_receipt_that_cannot_be_read_is_listed_with_why(self, root, content, words):
        kept = self._kept(root)
        (kept.path.parent / "receipt-20261129T090000Z-sources-9.json").write_bytes(content)
        [entry] = source_store.list_store(root)
        assert words in entry.problem and len(entry.receipts) == 1

    @pytest.mark.parametrize("field,change", [
        ("declared_version", lambda doc: doc.update(declared_version="ECHO\ud800ECHO")),
        ("locator", lambda doc: doc.update(locator="https://ECHO.example/\udcff")),
        ("resolved[0]", lambda doc: doc.update(resolved=["https://ECHO.example/\ud800"])),
        ("counts", lambda doc: doc.update(counts={"ECHO\ud800": 3})),
    ])
    def test_a_receipt_holding_text_that_is_not_text_is_its_files_problem(self, root, field,
                                                                         change):
        """Review fix DS-R1: JSON's escapes let a receipt hold a lone surrogate,
        which no answer can encode. Such a receipt is not read (the one
        plain-data rule, `checkpoint_paths.plain_data`): its file is not
        usable, its problem names the field and never the value, and the
        other files are listed as before."""
        kept = self._kept(root)
        other = source_store.publish(root, "hpo", _staged(root / "o", b"format-version: 1.2\n"),
                                     _receipt(b"format-version: 1.2\n", role="hpo"))
        receipt = next(kept.path.parent.glob("receipt-*.json"))
        doc = json.loads(receipt.read_text())
        change(doc)
        receipt.write_text(json.dumps(doc))  # ASCII escapes, as a hand edit leaves them

        listed = {e.role: e for e in source_store.list_store(root)}
        bad = listed["phenotype_hpoa"]
        assert not bad.buildable and bad.receipts == ()
        assert f"{field} " in bad.problem and "is not text" in bad.problem
        assert "ECHO" not in bad.problem, "the value is never echoed"
        bad.problem.encode("utf-8")
        assert listed["hpo"].buildable and listed["hpo"].problem is None
        with pytest.raises(SourceRefused, match="is not text"):
            source_store.resolve(root, "phenotype_hpoa", kept.sha256)
        assert source_store.resolve(root, "hpo", other.sha256) == other.path

    def test_valid_text_of_every_script_stays_as_it_was_written(self, root):
        kept = self._kept(root)
        receipt = next(kept.path.parent.glob("receipt-*.json"))
        doc = json.loads(receipt.read_text())
        doc.update(declared_version="2026-11 版本 🧬", locator="https://例え.example/表現型.hpoa")
        receipt.write_text(json.dumps(doc))

        [entry] = source_store.list_store(root)
        assert entry.buildable and entry.problem is None
        assert entry.declared_version == "2026-11 版本 🧬"
        assert entry.receipts[0].locator == "https://例え.example/表現型.hpoa"

    def test_a_digest_directory_whose_name_is_not_text_is_listed_escaped(self, root):
        """Review fix DS-R1: a name the file system lists with a byte that is
        not UTF-8 reads as a lone surrogate; it is shown with backslash
        escapes (BACKLOG 66's rule), never carried as it is."""
        kept = self._kept(root)
        os.mkdir(os.fsencode(str(root / "phenotype_hpoa")) + b"/bad\xffname")

        listed = source_store.list_store(root)
        [odd] = [e for e in listed if e.sha256 != kept.sha256]
        assert odd.sha256 == "bad\\xffname" and odd.path is None
        assert odd.problem == "bad\\xffname is not a content digest, so it is not a stored file"
        assert [e.buildable for e in listed if e.sha256 == kept.sha256] == [True]

    def test_staging_and_foreign_entries_are_not_listed(self, root):
        self._kept(root)
        (root / ".incoming" / "sources-x").mkdir(parents=True)
        (root / ".incoming" / "sources-x" / "phenotype.hpoa").write_bytes(b"half")
        (root / "notes.txt").write_text("a user's note")
        (root / "phenotype_hpoa" / ".hidden").mkdir()
        (root / "phenotype_hpoa" / "not-a-digest").mkdir()
        listed = source_store.list_store(root)
        assert [e.sha256 for e in listed if e.problem is None] == [listed[0].sha256]
        assert any("not a content digest" in (e.problem or "") for e in listed)
        assert len(listed) == 2

    def test_reading_the_store_hashes_nothing_and_needs_no_network(self, root, monkeypatch):
        """A07 offline, and the lister's promise: stats and receipts only."""
        kept = self._kept(root)

        def refused(*args, **kwargs):
            raise AssertionError("the store was hashed or the network was used")

        for name in ("sha256", "file_digest", "new"):
            monkeypatch.setattr(hashlib, name, refused)
        for name in ("socket", "create_connection", "getaddrinfo"):
            monkeypatch.setattr(socket, name, refused)
        assert source_store.list_store(root)[0].buildable
        assert source_store.resolve(root, "phenotype_hpoa", kept.sha256) == kept.path

    def test_a_store_4f634d2_wrote_lists_and_resolves_as_it_was_written(self, root):
        """K00's historical load (2026-12-19): the store an older version wrote,
        its files and receipts as 4f634d2 wrote them, the revision the GB10 graph
        was built at. Each file is listed with its one receipt, ready to build,
        and resolves for a build; a change to the receipt or its reader that
        stops an older store from reading fails here."""
        shutil.copytree(HISTORY_4F634D2 / "sources", root, dirs_exist_ok=True)

        entries = source_store.list_store(root)
        assert [(e.role, e.problem, e.buildable) for e in entries] == [
            (role, None, True) for role in SOURCE_ROLES]
        for entry in entries:
            [receipt] = entry.receipts
            assert (receipt.method, receipt.verification) == ("server_file", "buildable")
            assert receipt.sha256 == hashlib.sha256(entry.path.read_bytes()).hexdigest()
            assert source_store.resolve_entry(root, entry.role, entry.sha256).path == entry.path
        assert {e.role: e.declared_version for e in entries} == {
            "mondo": "releases/2026-11-03", "hpo": "hp/releases/2026-09-01",
            "phenotype_hpoa": "2026-09-02", "genes_to_phenotype": None}


#: The store's download receipts 4f634d2 wrote (KG K01 commit 1, 2026-12-20; the fixture's README says how).
HISTORY_4F634D2_DOWNLOAD = HISTORY_4F634D2.parent / "4f634d2-download"
#: The five optional plain fields K01 adds to a new receipt (the K01-K03 design, revision 3, D1.5).
K01_RECEIPT_FIELDS = {"release": "2026-09-01", "release_basis": "declared",
                      "release_request": None, "product": "phenotype.hpoa",
                      "release_rule": "release-of/1"}
#: A fact the receipt file does not hold at all (K01 fix round 2, 2026-12-20).
_ABSENT = object()


class TestOlderSlotsStillRead:
    """**What an older slot reads of a store K01 writes, pinned before K01 changes it** (KG K01 commit 1, BACKLOG
    123, 2026-12-20; the K01-K03 design, revision 3, §2.1, §3.5, F2). The A/B slots and an in-place rollback read
    the same source files folder. Today's reader (`768e217f`'s, and `4f634d2`'s and `232fa6be`'s, which the
    old-reader check reads with) checks the format, the 13 required fields, the role, the method and the level,
    and never an extra key; any receipt it cannot read makes that whole digest folder unusable for it. So K01 keeps
    the format, the methods, the levels, the roles and the 13 fields as they are, and adds only optional plain
    fields, which an older slot ignores. These pins hold before and after K01."""

    def test_the_receipt_contract_is_768e217fs(self):
        from src.config.kg_sources import SOURCE_ROLES as ROLES

        assert source_store.RECEIPT_FORMAT == "shepherd-source-receipt/1"
        assert source_store.METHODS == ("download", "upload", "server_file", "adopted")
        assert source_store.LEVELS == ("received", "format_ok", "buildable")
        assert ROLES == ("mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype")
        assert source_store._RECEIPT_FIELDS == (
            "format", "role", "sha256", "size_bytes", "filename", "declared_version", "verification",
            "method", "locator", "resolved", "counts", "acquired_at", "job_id")

    def _kept(self, root, data: bytes = b"#description: x\nOMIM:1\tx\t\tHP:1\n") -> source_store.StoredSource:
        return source_store.publish(root, "phenotype_hpoa", _staged(root / ".incoming" / "j", data),
                                    _receipt(data))

    def test_a_receipt_with_extra_plain_fields_reads_lists_and_resolves(self, root):
        """K01's five fields, and a field no version knows, beside the 13: the file stays buildable and
        resolves (an older slot ignores what it does not know)."""
        kept = self._kept(root)
        [path] = kept.path.parent.glob("receipt-*.json")
        document = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps({**document, **K01_RECEIPT_FIELDS, "a_later_field": "plain"}),
                        encoding="utf-8")

        [entry] = source_store.list_store(root)
        assert entry.problem is None and entry.buildable
        assert source_store.resolve(root, "phenotype_hpoa", kept.sha256) == kept.path
        assert entry.receipts[0].sha256 == document["sha256"]

    @pytest.mark.parametrize("field,value", [
        ("format", "shepherd-source-receipt/2"),
        ("verification", "release_checked"),
        ("method", "release_download"),
    ])
    def test_another_format_level_or_method_beside_a_valid_receipt_makes_the_file_unbuildable(
            self, root, field, value):
        """Today's rule, which is why K01 adds none: a second receipt of another format, level or method beside
        a valid one is a receipt this reader cannot read, and the whole file is then not usable for it."""
        kept = self._kept(root)
        [path] = kept.path.parent.glob("receipt-*.json")
        document = json.loads(path.read_text(encoding="utf-8"))
        later = kept.path.parent / "receipt-20261221T090000Z-sources-2.json"
        later.write_text(json.dumps({**document, field: value, "job_id": "sources-2",
                                     "acquired_at": "2026-12-21T09:00:00Z"}), encoding="utf-8")

        [entry] = source_store.list_store(root)
        assert not entry.buildable and later.name in entry.problem
        with pytest.raises(SourceRefused):
            source_store.resolve(root, "phenotype_hpoa", kept.sha256)

    def test_a_store_4f634d2_wrote_by_download_lists_and_resolves_as_it_was_written(self, root):
        """`KG_K00_INVENTORY.md` §5.3's gap: a `download` receipt an older version wrote. The store 4f634d2's own
        `acquire_sources.py` wrote over a loopback server (`tests/fixtures/history/4f634d2-download`) lists each
        file with its one receipt, ready to build, and resolves for a build."""
        shutil.copytree(HISTORY_4F634D2_DOWNLOAD / "sources", root, dirs_exist_ok=True)

        entries = source_store.list_store(root)
        assert [(e.role, e.problem, e.buildable) for e in entries] == [
            (role, None, True) for role in SOURCE_ROLES]
        for entry in entries:
            [receipt] = entry.receipts
            assert (receipt.method, receipt.verification) == ("download", "buildable")
            assert receipt.locator == f"http://127.0.0.1:18741/sources/{entry.filename}"
            assert receipt.resolved == () and receipt.job_id == "sources-20261220-212223-18c6c0"
            assert receipt.sha256 == hashlib.sha256(entry.path.read_bytes()).hexdigest()
            assert source_store.resolve_entry(root, entry.role, entry.sha256).path == entry.path
        assert {e.role: e.declared_version for e in entries} == {
            "mondo": "releases/2026-11-03", "hpo": "hp/releases/2026-09-01",
            "phenotype_hpoa": "2026-09-02", "genes_to_phenotype": None}

    # -- K01 commit 3 (2026-12-20): the release facts as this version reads them -----------------------------
    def test_a_receipt_written_before_k01_reads_as_its_file_holds_it(self, root):
        """A receipt with no release fact (every receipt of a store an older version wrote) records none:
        its five facts read None, nothing is "not readable", and it is given back as its file holds it, the
        13 fields alone (never five nulls added, D1.12: a release is read now, never written)."""
        shutil.copytree(HISTORY_4F634D2_DOWNLOAD / "sources", root, dirs_exist_ok=True)
        for entry in source_store.list_store(root):
            [receipt] = entry.receipts
            [path] = entry.path.parent.glob("receipt-*.json")
            assert receipt.as_json() == json.loads(path.read_text(encoding="utf-8"))
            assert (receipt.release, receipt.release_basis, receipt.release_request, receipt.product,
                    receipt.release_rule, receipt.unreadable) == (None, None, None, None, None, ())

    def test_a_receipt_k01_writes_gives_back_its_five_facts_each_text_or_null(self, root):
        """P3-6: a receipt with the release facts is the 13 fields, then the five, each a string or null,
        and reads back as written."""
        kept = source_store.publish(root, "phenotype_hpoa", _staged(root / ".incoming" / "j", b"OMIM:1\tx\t\tHP:1\n"),
                                    Receipt(**{**_receipt(b"OMIM:1\tx\t\tHP:1\n").__dict__, **K01_RECEIPT_FIELDS}))
        [path] = kept.path.parent.glob("receipt-*.json")
        document = json.loads(path.read_text(encoding="utf-8"))
        assert tuple(document) == source_store._RECEIPT_FIELDS + tuple(K01_RECEIPT_FIELDS)
        assert all(document[k] is None or isinstance(document[k], str) for k in K01_RECEIPT_FIELDS)
        [entry] = source_store.list_store(root)
        assert entry.receipts[0].as_json() == document and entry.receipts[0].unreadable == ()

    @pytest.mark.parametrize("facts,unreadable", [
        # A release it cannot read leaves its basis ("declared") with no release: neither is read.
        ({"release": 20260901}, ("release", "release_basis")),
        ({"release": "v2026-09-01"}, ("release", "release_basis")),
        # A basis it cannot read leaves its release with no basis: neither is read (K01 fix round 2,
        # K01-P2-1, 2026-12-20: at d5651067 the release was kept, its basis None).
        ({"release_basis": "guessed"}, ("release", "release_basis")),
        ({"release_request": "../x"}, ("release_request",)),
        ({"product": ""}, ("product",)),
        ({"product": ["hp.obo"]}, ("product",)),
        ({"release_rule": "release-of/2"}, ("release", "release_basis")),
        ({"release": None, "release_basis": "declared"}, ("release", "release_basis")),
        ({"release_basis": "none"}, ("release", "release_basis")),
        # K01 fix round 2 (K01-P2-1, 2026-12-20): a release and its basis are read only under the rule this
        # version knows (I2). A rule it cannot read, or none, is not release-of/1, as the trio's reader
        # already held; at d5651067 each of these was read as a declared release-of/1 release.
        ({"release_rule": 2}, ("release", "release_basis", "release_rule")),
        ({"release_rule": {"name": "release-of", "version": 2}}, ("release", "release_basis", "release_rule")),
        ({"release_rule": ""}, ("release", "release_basis", "release_rule")),
        ({"release_rule": None}, ("release", "release_basis")),
        ({"release_rule": _ABSENT}, ("release", "release_basis")),
        ({"release_basis": "read_now"}, ("release", "release_basis")),
        ({"release_basis": 3}, ("release", "release_basis")),
        ({"release_basis": None}, ("release", "release_basis")),
        # K01 fix round 3 (K01-P3-1, 2026-12-21): a basis held alone, with no release and no rule, is not
        # release-of/1's either (probe 3's MF6, the basis left out of the rule's condition, passed every param).
        ({"release": _ABSENT, "release_rule": _ABSENT, "release_basis": "none"}, ("release", "release_basis")),
        ({"release": _ABSENT, "release_rule": _ABSENT, "release_basis": "unreadable"},
         ("release", "release_basis")),
        # K01 fix round 3 (K01-P3-2, 2026-12-21): ``requested`` is the release a release Get asked for (D1.5),
        # so it is read only beside that request; at 714032b4 another request, or none, was read as asked.
        ({"release_basis": "requested", "release_request": "2026-06-01"}, ("release", "release_basis")),
        ({"release_basis": "requested"}, ("release", "release_basis")),
        ({"release_basis": "requested", "release_request": _ABSENT}, ("release", "release_basis")),
        ({"release_basis": "requested", "release_request": "../x"},
         ("release", "release_basis", "release_request")),
    ], ids=["number", "not-a-date", "unknown-basis", "request-not-a-date", "empty-product", "list-product",
            "another-rule", "declared-without-release", "none-with-release", "rule-a-number",
            "rule-an-object", "rule-empty", "rule-null", "no-rule", "basis-read-now", "basis-a-number",
            "release-without-basis", "basis-none-alone", "basis-unreadable-alone",
            "requested-not-its-request", "requested-request-null", "requested-no-request",
            "requested-request-not-a-date"])
    def test_a_release_fact_it_cannot_read_is_not_readable_and_the_file_stays_buildable(
            self, root, facts, unreadable):
        """D1.5 and R6: a malformed optional fact, or the release of a rule this version does not know
        ("written by another version: not read"), reads None and is named in ``unreadable``; the file stays
        buildable and resolves, the other facts read as written."""
        kept = self._kept(root)
        [path] = kept.path.parent.glob("receipt-*.json")
        document = json.loads(path.read_text(encoding="utf-8"))
        held = {**document, **K01_RECEIPT_FIELDS, **facts}
        path.write_text(json.dumps({k: v for k, v in held.items() if v is not _ABSENT}), encoding="utf-8")

        [entry] = source_store.list_store(root)
        assert entry.problem is None and entry.buildable
        assert source_store.resolve(root, "phenotype_hpoa", kept.sha256) == kept.path
        [receipt] = entry.receipts
        assert receipt.unreadable == unreadable
        assert all(getattr(receipt, name) is None for name in unreadable)
        given = receipt.as_json()
        assert given["unreadable"] == list(unreadable)
        for name, value in K01_RECEIPT_FIELDS.items():
            if name not in unreadable and name not in facts:
                assert given[name] == value, name


class TestTheServerListers:
    """`list_sources` and `resolve_source` over the source files folder."""

    def _environ(self, root):
        return {server_settings.ENV_SOURCES_DIR: str(root)}

    def test_no_folder_no_list_and_why(self):
        listing = server_lists.list_sources(environ={})
        assert listing.items == () and listing.problem
        with pytest.raises(server_lists.ServerListRefused):
            server_lists.resolve_source("hpo", "0" * 64, environ={})

    def test_the_store_by_role_and_digest(self, root):
        data = (FIXTURE / "phenotype.hpoa").read_bytes()
        kept = source_store.publish(root, "phenotype_hpoa", _staged(root / "s", data),
                                    _receipt(data))
        listing = server_lists.list_sources(environ=self._environ(root))

        [item] = listing.items
        assert listing.problem is None
        assert (item.role, item.sha256, item.filename, item.size_bytes) == (
            "phenotype_hpoa", kept.sha256, "phenotype.hpoa", len(data))
        assert item.declared_version == "2026-09-02" and item.buildable
        assert item.receipts[0]["method"] == "download"
        json.dumps(listing.as_dict("sources"))  # plain data, as a route would send it
        assert server_lists.resolve_source("phenotype_hpoa", kept.sha256,
                                           environ=self._environ(root)) == kept.path
        with pytest.raises(server_lists.ServerListRefused, match="no hpo file"):
            server_lists.resolve_source("hpo", kept.sha256, environ=self._environ(root))

    def test_the_list_is_an_answer_every_page_can_send_whatever_a_receipt_holds(self, root):
        """Review fix DS-R1, through the answer itself: a receipt holding a
        lone surrogate and a digest directory whose name is not text, beside
        a usable file. The list is encoded as the WebUI encodes every answer
        (Gradio's `ORJSONResponse`, which refuses a lone surrogate) and as a
        JSON route does; the usable file is in it, usable."""
        routes = pytest.importorskip("gradio.routes")
        data = (FIXTURE / "phenotype.hpoa").read_bytes()
        kept = source_store.publish(root, "phenotype_hpoa", _staged(root / "s", data),
                                    _receipt(data))
        hpo = b"format-version: 1.2\n"
        bad = source_store.publish(root, "hpo", _staged(root / "h", hpo),
                                   _receipt(hpo, role="hpo"))
        receipt = next(bad.path.parent.glob("receipt-*.json"))
        doc = json.loads(receipt.read_text())
        doc["declared_version"] = "bad\ud800text"
        receipt.write_text(json.dumps(doc))
        (root / "mondo").mkdir()
        os.mkdir(os.fsencode(str(root / "mondo")) + b"/x\xff")

        listing = server_lists.list_sources(environ=self._environ(root))
        answer = listing.as_dict("sources")
        routes.ORJSONResponse({"data": [answer]})
        json.dumps(answer, ensure_ascii=False).encode("utf-8")
        items = {(i.role, i.sha256): i for i in listing.items}
        assert items[("phenotype_hpoa", kept.sha256)].buildable
        assert not items[("hpo", bad.sha256)].buildable
        assert "declared_version is not text" in items[("hpo", bad.sha256)].problem
        assert items[("mondo", "x\\xff")].problem
