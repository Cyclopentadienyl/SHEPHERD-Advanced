"""The transfer folder's list of packages, and one package found again by its name.

`docs/working/packages/SPEC.md` §C.1 and §G.1 (the package round, 2026-12-01;
lane P4). `server_lists.list_packages` lists the transfer folder's packages by
name, each judged by `package_format.scan_package` alone (its record and the
stats of its files; nothing else is hashed), at most `MAX_PACKAGES`; a link
entry is listed unreadable and never opened; a folder without a package record
is skipped and counted; dot entries (an export's ``.incoming``) are never
considered. `resolve_package` lists again and takes only a listed name.

The packages here are small and whole: a workspace package's eight files with
any bytes and a record that lists them, written by the format's own encoder
(the record's reader judges the record, not the bytes, which an import reads).

Module: tests/unit/test_server_lists_packages.py
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from src.api.services import server_lists
from src.config import server_settings
from src.kg import package_format as pf
from tests.fixtures.opens import count_opens

JOB = "package_export-20261201-093000-abcdef"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _package(folder: Path, *, workspace: str = "demo", revision: str | None = None,
             dirty: bool | None = None) -> pf.Manifest:
    """A whole workspace package at `folder`: the eight files the split
    manifest binds, with bytes of their own, and its record (stating the
    exporting server's `revision` and `dirty` flag as given)."""
    files = {path: f"{path} of {folder.name}\n".encode("utf-8", "surrogateescape")
             for path in pf.workspace_paths(build_record=False, fixture=False)}
    manifest = pf.Manifest(
        created_at="2026-12-01T09:30:00Z", contents="workspace", revision=revision, dirty=dirty,
        exporter_job_id=JOB, workspace_name=workspace,
        fingerprint=_sha(files["workspace/split_manifest.json"]), gene_fixture=False,
        built_at=None, model=None, runs=(), sources=(),
        members=tuple(pf.Member(path, len(data), _sha(data))
                      for path, data in sorted(files.items())),
        lineage=(), results=None)
    for path, data in files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(data)
    (folder / pf.MANIFEST_NAME).write_bytes(pf.encode_manifest(manifest))
    return manifest


@pytest.fixture
def transfer(tmp_path, monkeypatch):
    """An empty transfer folder in effect (by its variable, as a service started
    with it reads it)."""
    folder = tmp_path / "drive"
    folder.mkdir()
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(folder))
    return folder


def _states(listing):
    return {item.name: (item.state, item.problem) for item in listing.items}


# ---------------------------------------------------------------------------
def test_each_package_is_listed_by_name_in_its_state(transfer):
    """§C.1's four states: whole; a file missing and one cut short; a record
    its reader refuses, and a member that is a link; a newer format."""
    whole = _package(transfer / "whole", revision="88bbccd4a1b2", dirty=True)
    _package(transfer / "short")
    (transfer / "short" / "workspace" / "kg.json").unlink()
    (transfer / "short" / "workspace" / "num_nodes.json").write_bytes(b"cut")
    _package(transfer / "bad-record")
    (transfer / "bad-record" / pf.MANIFEST_NAME).write_bytes(b'{"format": "shepherd-package/1"')
    _package(transfer / "linked")
    member = transfer / "linked" / "workspace" / "kg.json"
    member.unlink()
    member.symlink_to(transfer / "whole" / "workspace" / "kg.json")
    _package(transfer / "newer")
    record = json.loads((transfer / "newer" / pf.MANIFEST_NAME).read_text())
    record["format"] = "shepherd-package/2"
    (transfer / "newer" / pf.MANIFEST_NAME).write_text(json.dumps(record))

    listing = server_lists.list_packages()

    assert listing.problem is None and (listing.skipped, listing.more) == (0, 0)
    assert [item.name for item in listing.items] == sorted(
        ["whole", "short", "bad-record", "linked", "newer"])
    assert _states(listing) == {
        "whole": ("complete", None),
        "short": ("incomplete", None),
        "bad-record": ("unreadable", "its record is not plain data"),
        "linked": ("unreadable", "workspace/kg.json is a link"),
        "newer": ("newer", "made by a newer version of SHEPHERD"),
    }
    item = next(item for item in listing.items if item.name == "whole")
    assert (item.contents, item.workspace_name, item.fingerprint, item.manifest_sha256) == (
        "workspace", "demo", whole.fingerprint,
        _sha((transfer / "whole" / pf.MANIFEST_NAME).read_bytes()))
    assert (item.size_bytes, item.files, item.runs, item.models, item.sources, item.missing) == (
        whole.size_bytes, len(whole.members), 0, 0, 0, ())
    # Who made it, as its record states (E.2 I4's "Exported by", review
    # Q5-RB-2), and no test results in a workspace package (Q5-RB-1).
    assert (item.revision, item.dirty, item.results) == ("88bbccd4a1b2", True, 0)
    short = next(item for item in listing.items if item.name == "short")
    assert short.missing == ("workspace/kg.json", "workspace/num_nodes.json")
    assert short.files == len(whole.members)
    assert (short.revision, short.dirty) == (None, None)
    newer = next(item for item in listing.items if item.name == "newer")
    assert (newer.revision, newer.dirty, newer.results) == (None, None, 0)


def test_dot_entries_files_and_folders_without_a_record_are_not_packages(transfer):
    """An export's ``.incoming``, any dot entry and a file are never
    considered; a visible folder without a record is skipped and counted
    (`Listing.skipped`), and the list's problem stays None."""
    _package(transfer / "pkg")
    _package(transfer / ".incoming" / "package_export-20261201-000000-a0a0a0")
    _package(transfer / ".hidden")
    (transfer / "photos").mkdir()
    (transfer / "System Volume Information").mkdir()
    (transfer / "notes.txt").write_text("not a package")

    listing = server_lists.list_packages()

    assert [item.name for item in listing.items] == ["pkg"]
    assert (listing.problem, listing.skipped, listing.more) == (None, 2, 0)


def test_a_link_entry_is_listed_unreadable_and_never_opened(transfer, tmp_path):
    """§C.1: an entry that is a link, to a package or anywhere, is listed
    ``unreadable``, "it is a link"; nothing behind it is opened or listed."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    _package(elsewhere / "real")
    (transfer / "alias").symlink_to(elsewhere / "real")
    (transfer / "dangling").symlink_to(tmp_path / "nothing-here")

    with count_opens() as opens:
        listing = server_lists.list_packages()

    assert _states(listing) == {"alias": ("unreadable", "it is a link"),
                                "dangling": ("unreadable", "it is a link")}
    assert opens.opens(elsewhere / "real" / pf.MANIFEST_NAME) == 0
    assert all(not str(path).startswith(str(elsewhere)) for path in opens.counts), opens.counts
    assert opens.listed(elsewhere / "real") == 0
    with pytest.raises(server_lists.ServerListRefused, match="is a link"):
        server_lists.resolve_package("alias")


def test_the_list_judges_at_most_fifty_packages_and_counts_the_rest(transfer):
    """§C.1's cap: the first `MAX_PACKAGES` by name are judged, those past it
    counted (`Listing.more`), never read."""
    for index in range(server_lists.MAX_PACKAGES + 2):
        _package(transfer / f"pkg-{index:03d}")

    with count_opens() as opens:
        listing = server_lists.list_packages()

    assert len(listing.items) == server_lists.MAX_PACKAGES == 50
    assert listing.items[-1].name == "pkg-049" and listing.more == 2
    assert opens.opens(transfer / "pkg-050" / pf.MANIFEST_NAME) == 0
    assert opens.opens(transfer / "pkg-051" / pf.MANIFEST_NAME) == 0


def test_listing_hashes_nothing_but_each_record(transfer, monkeypatch):
    """BACKLOG 88: a list reads each record and the stats of its files; one
    SHA-256 per package (its record's identity), none of a member."""
    for name in ("a", "b", "c"):
        _package(transfer / name)
    made = []
    real = hashlib.sha256

    def counted(*args, **kwargs):
        made.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(pf.hashlib, "sha256", counted)
    with count_opens() as opens:
        listing = server_lists.list_packages()

    assert [item.state for item in listing.items] == ["complete"] * 3
    assert len(made) == 3
    assert sum(opens.counts.values()) == 3, opens.counts


def test_resolve_package_takes_only_a_listed_name_and_lists_again(transfer):
    """§C.1: a request never carries a path. A path, ``..``, a dot name, a
    name the folder does not list and a folder without a record are refused;
    a listed name gives its folder, found by listing again, so a package
    removed since is refused."""
    _package(transfer / "pkg")
    _package(transfer / ".incoming" / "x")
    (transfer / "plain").mkdir()

    assert server_lists.resolve_package("pkg") == transfer / "pkg"
    for name in ("pkg/workspace", str(transfer / "pkg"), "..", ".", ".incoming", "plain",
                 "PKG", "nope", "", None, 3):
        with pytest.raises(server_lists.ServerListRefused, match="not a package the server"):
            server_lists.resolve_package(name)
    os.rename(transfer / "pkg", transfer / "moved")
    with pytest.raises(server_lists.ServerListRefused):
        server_lists.resolve_package("pkg")
    assert server_lists.resolve_package("moved") == transfer / "moved"


def test_no_usable_transfer_folder_lists_nothing_and_says_why(tmp_path, monkeypatch):
    """Unset, and set to a folder that is not there now (a drive unplugged):
    no item, the setting's words; `resolve_package` refuses alike."""
    monkeypatch.delenv("SHEPHERD_TRANSFER_DIR", raising=False)
    unset = server_lists.list_packages()
    assert unset.items == () and "No transfer folder is set" in unset.problem
    monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(tmp_path / "unplugged"))
    gone = server_lists.list_packages()
    # In the setting's neutral words, never a refusal's (review P2R-1).
    assert gone.items == () and gone.problem == server_settings.TRANSFER_DIR_NOT_THERE
    with pytest.raises(server_lists.ServerListRefused):
        server_lists.resolve_package("pkg")


def test_a_folder_name_that_is_not_text_is_listed_unreadable_and_never_resolved(transfer):
    """A name a drive may hold that no answer can encode (a byte that is not
    UTF-8) is listed with backslash escapes, unreadable, and never read."""
    odd = os.fsencode(str(transfer)) + b"/pkg-\xff"
    os.mkdir(odd)
    _package(Path(os.fsdecode(odd)))

    (item,) = server_lists.list_packages().items

    assert item.state == "unreadable" and item.problem == server_lists.PACKAGE_NAME_NOT_TEXT
    json.dumps(item.name)  # an answer can carry it
    with pytest.raises(server_lists.ServerListRefused):
        server_lists.resolve_package(os.fsdecode(b"pkg-\xff"))


def test_a_workspace_names_its_newest_import(tmp_path):
    """F.2: `WorkspaceItem.imported` is the newest import record's time and
    package name, from the records' one reader; an unreadable record is
    skipped; a workspace never imported into says None. (The listing itself
    carries it: `test_packages_service.py`'s import.)"""
    workspace = tmp_path / "workspaces" / "demo"
    workspace.mkdir(parents=True)

    def record(job_id, at, package):
        data = pf.encode_import_record({
            "format": pf.IMPORT_RECORD_FORMAT, "job_id": job_id, "imported_at": at,
            "package": {"name": package, "manifest_sha256": "a" * 64,
                        "created_at": "2026-12-01T07:44:00Z", "revision": None},
            "workspace": "new", "fixture": "none", "runs": [], "sources": [], "lineage": []})
        (workspace / f"{pf.IMPORT_RECORD_PREFIX}{job_id}.json").write_bytes(data)

    assert server_lists._newest_import(workspace) is None
    record("package_import-20261201-075200-aaaaaa", "2026-12-01T07:52:00Z", "demo-20261201")
    record("package_import-20261202-080000-bbbbbb", "2026-12-02T08:00:00Z", "demo-20261202")
    (workspace / f"{pf.IMPORT_RECORD_PREFIX}package_import-20261203-000000-cccccc.json"
     ).write_text("{not json")

    assert server_lists._newest_import(workspace) == {
        "imported_at": "2026-12-02T08:00:00Z", "package": "demo-20261202"}


# ---------------------------------------------------------------------------
# Lane Q5 (2026-12-02): the mockups' service gaps
# ---------------------------------------------------------------------------
def test_the_folders_that_are_not_packages_are_named_capped_and_the_rest_counted(transfer):
    """Mockup change 15 (I2c): a page says which folder in the transfer
    folder is not a package (one may hold a package: set the transfer folder
    to it), by name, at most `MAX_NOT_PACKAGES`; `skipped` stays the count of
    all of them, so the rest are counted. A name that is not text is shown
    with backslash escapes; packages, links, files and dot entries are none
    of them."""
    _package(transfer / "whole")
    names = [f"folder-{number}" for number in range(server_lists.MAX_NOT_PACKAGES + 2)]
    for name in names:
        (transfer / name).mkdir()
    (transfer / "a-file").write_text("not a folder")
    (transfer / ".incoming").mkdir()
    os.symlink(transfer / "folder-0", transfer / "linked")
    odd = os.fsencode(str(transfer)) + b"/\xff-folder"
    os.mkdir(odd)

    listing = server_lists.list_packages()

    assert listing.skipped == len(names) + 1
    assert len(listing.not_packages) == server_lists.MAX_NOT_PACKAGES
    assert set(listing.not_packages) <= {*names, "\\xff-folder"}
    assert "whole" not in listing.not_packages and "linked" not in listing.not_packages
    assert server_lists.list_workspaces().not_packages == ()


def test_a_package_whose_record_is_not_read_says_its_folder_s_size(transfer, monkeypatch):
    """Mockup change 6: a newer-format or unreadable package has no record
    values, so its size is its folder's bytes on the drive, from the stats
    of its regular files (a link inside is not followed or counted, and no
    file but the record the scan read is opened); a whole package's size
    stays its record's."""
    _package(transfer / "whole")
    _package(transfer / "newer")
    record = json.loads((transfer / "newer" / pf.MANIFEST_NAME).read_text())
    record["format"] = "shepherd-package/2"
    (transfer / "newer" / pf.MANIFEST_NAME).write_text(json.dumps(record))
    _package(transfer / "torn")
    (transfer / "torn" / pf.MANIFEST_NAME).write_bytes(b"{")
    os.symlink(transfer / "whole" / "workspace" / "kg.json",
               transfer / "torn" / "workspace" / "extra.json")
    on_disk = {name: sum(path.stat().st_size for path in (transfer / name).rglob("*")
                         if path.is_file() and not path.is_symlink())
               for name in ("newer", "torn")}

    with count_opens() as opens:
        items = {item.name: item for item in server_lists.list_packages().items}

    assert items["newer"].state == "newer" and items["newer"].size_bytes == on_disk["newer"]
    assert items["torn"].state == "unreadable" and items["torn"].size_bytes == on_disk["torn"]
    assert items["whole"].size_bytes == sum(m.size for m in pf.read_manifest(
        transfer / "whole").members)
    files = [Path(path) for path in opens.counts if str(path).startswith(str(transfer))
             and Path(path).is_file()]
    assert {path.name for path in files} <= {pf.MANIFEST_NAME}, files
    # Past the entries it reads (`_FOLDER_ENTRIES_MAX`), the size is not said.
    monkeypatch.setattr(server_lists, "_FOLDER_ENTRIES_MAX", 2)
    items = {item.name: item for item in server_lists.list_packages().items}
    assert (items["newer"].size_bytes, items["torn"].size_bytes) == (None, None)
