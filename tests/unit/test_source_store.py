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
import socket
import stat
from pathlib import Path

import pytest

from src.api.services import server_lists
from src.config import server_settings
from src.kg import source_store
from src.kg.source_store import Receipt, SourceRefused
from src.utils import file_modes

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "sources"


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
