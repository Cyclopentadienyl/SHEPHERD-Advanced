"""
The package format: the record, the allow-list, the listing state and one member's copy.
=======================================================================================
`docs/working/packages/SPEC.md` A and G.1 (2026-12-01). A package is a plain folder
on a drive nobody here wrote, so every case below is one a hostile or damaged package
can hold: each is refused with the spec's words before any reader parses a member
(G.2), and a member whose bytes are not the ones listed leaves nothing behind.

The packages here are built from bytes, never from a real workspace: the format reads
no member's content, only its record, its stats and, when copied, its bytes against
the listed digest. The readers that check a member's content are the jobs' (P3).

Module: tests/unit/test_package_format.py
"""
from __future__ import annotations

import ast
import errno
import hashlib
import json
import os
import re
import socket
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from src.kg import package_format as pf
from src.kg.package_format import (
    CheckpointEntry,
    Manifest,
    Member,
    PackageRefused,
    RunEntry,
    SourceEntry,
)
from tests.fixtures.opens import count_opens

NEWER = "made by a newer version of SHEPHERD"
TOO_LARGE = "its record is larger than 1 MB"
NOT_PLAIN = "its record is not plain data"
KEY_TWICE = "its record states a key twice"
CONTRADICTS = "its record contradicts itself"
BAD_NAME = "it lists a name a drive cannot hold"
NOT_TAKEN = "it lists a file this version does not take"
LINK = "it holds a link"
NOT_A_FILE = "it holds something that is not a file"
SHAPE = "its record does not follow its format"

BASE = "20261128-101500_base_ab12cd"
CHILD = "20261129-093000_disease_cd34ef"
SOURCE_NAMES = {"hpo": "hp.obo", "mondo": "mondo.obo", "phenotype_hpoa": "phenotype.hpoa",
                "genes_to_phenotype": "genes_to_phenotype.txt"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _files(*, contents: str, fixture: bool, build: bool, sources: bool) -> dict:
    files = {path: f"the bytes of {path}\n".encode()
             for path in pf.workspace_paths(build_record=build, fixture=fixture)}
    if contents == "model":
        for run, names in ((BASE, ("last.pt",)), (CHILD, ("last.pt", "model-03-0.4120.pt"))):
            for name in names:
                files[f"runs/gatv2/{run}/checkpoints/{name}"] = f"{run} {name}\n".encode()
            files[f"runs/gatv2/{run}/logs/progress.json"] = b'{"epoch": 3}\n'
            files[f"runs/gatv2/{run}/logs/train_20261128_101500.json"] = b'{"train": []}\n'
    if sources:
        for role, name in SOURCE_NAMES.items():
            files[f"sources/{name}"] = f"{role} source\n".encode()
    return files


def _manifest(files: dict, *, contents: str, fixture: bool) -> Manifest:
    def digest(path):
        return _sha(files[path])

    runs, model = (), None
    if contents == "model":
        base = f"runs/gatv2/{BASE}/checkpoints/"
        child = f"runs/gatv2/{CHILD}/checkpoints/"
        runs = (
            RunEntry("gatv2", BASE, "ancestor", (
                CheckpointEntry("last.pt", digest(base + "last.pt"), "base", None, "new",
                                "family-1", None, None),)),
            RunEntry("gatv2", CHILD, "model", (
                CheckpointEntry("last.pt", digest(child + "last.pt"), "finetune", "disease",
                                "branch", "family-2", BASE, digest(base + "last.pt")),
                CheckpointEntry("model-03-0.4120.pt", digest(child + "model-03-0.4120.pt"),
                                "finetune", "disease", "branch", "family-2", BASE,
                                digest(base + "last.pt")))),
        )
        model = ("gatv2", CHILD, "model-03-0.4120.pt", digest(child + "model-03-0.4120.pt"))
    sources = tuple(SourceEntry(role, digest(f"sources/{name}"), name, "2026-11-01",
                                "download", "2026-11-02T08:00:00Z")
                    for role, name in SOURCE_NAMES.items() if f"sources/{name}" in files)
    return Manifest(
        created_at="2026-12-01T09:30:00Z", contents=contents, revision="ab" * 20, dirty=False,
        exporter_job_id="package_export-20261201-093000-ab12", workspace_name="demo",
        fingerprint=digest("workspace/split_manifest.json"), gene_fixture=fixture,
        built_at="2026-11-30T10:00:00Z", model=model, runs=runs, sources=sources,
        members=tuple(Member(path, len(data), _sha(data)) for path, data in sorted(files.items())))


def _package(root: Path, *, contents: str = "model", fixture: bool = True, build: bool = True,
             sources: bool = True):
    """A whole package at `root`: its members' bytes and its record, as an export writes
    them. Returns the manifest and the members' bytes by path."""
    files = _files(contents=contents, fixture=fixture, build=build, sources=sources)
    manifest = _manifest(files, contents=contents, fixture=fixture)
    for path, data in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
    root.mkdir(parents=True, exist_ok=True)
    (root / pf.MANIFEST_NAME).write_bytes(pf.encode_manifest(manifest))
    return manifest, files


@pytest.fixture
def manifest() -> Manifest:
    files = _files(contents="model", fixture=True, build=True, sources=True)
    return _manifest(files, contents="model", fixture=True)


def _record(manifest: Manifest) -> dict:
    return json.loads(pf.encode_manifest(manifest))


def _data(record) -> bytes:
    return json.dumps(record).encode("utf-8")


def _refused(data: bytes) -> PackageRefused:
    with pytest.raises(PackageRefused) as caught:
        pf.parse_manifest(data)
    return caught.value


def _with_member(record: dict, path: str, size: int = 1) -> dict:
    record["files"].append({"path": path, "size": size, "sha256": "0" * 64})
    record["files"].sort(key=lambda member: member["path"])
    return record


def _blocks_not(call, seconds: float = 2.0):
    """`call()`'s result, which must come within `seconds`: a FIFO that a reader opens
    and waits on would hang the job (G.1's 2 s guard)."""
    box = {}

    def run():
        try:
            box["value"] = call()
        except BaseException as exc:  # noqa: BLE001 - handed to the test
            box["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), f"{call} blocked for {seconds} s"
    if "error" in box:
        raise box["error"]
    return box["value"]


#: Far over both bounds (the record's 1 MB, an import record's 64 kB), and sparse, so
#: the file costs no disk: a read that is not bounded would take all of it.
FAR_OVER = 64 * 1024 * 1024


class _CountedReads:
    """The handle `open_regular` returned, counting the bytes each read asks for and
    gets. A read with no bound (no size, or a negative one) fails here before it
    reads, so a file far over its bound is never read whole into the test either."""

    def __init__(self, path, handle) -> None:
        self.path, self.handle, self.asked, self.got = Path(path), handle, [], 0

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.handle.close()

    def close(self) -> None:
        self.handle.close()

    def read(self, size=-1):
        self.asked.append(size)
        if size is None or size < 0:
            raise AssertionError(f"{self.path.name} was read without a bound")
        data = self.handle.read(size)
        self.got += len(data)
        return data


def _count_reads(monkeypatch) -> list:
    """Every handle the format's `open_regular` gives from now on, counted."""
    handles = []
    opener = pf.open_regular

    def counted(path, *args, **kwargs):
        handles.append(_CountedReads(path, opener(path, *args, **kwargs)))
        return handles[-1]

    monkeypatch.setattr(pf, "open_regular", counted)
    return handles


def _bound_socket(path: Path) -> socket.socket:
    """A Unix socket at `path`, bound by its name from its folder: a socket's address is
    at most 108 bytes, and a test's folder is often longer."""
    held = socket.socket(socket.AF_UNIX)
    here = os.getcwd()
    os.chdir(path.parent)
    try:
        held.bind(path.name)
    finally:
        os.chdir(here)
    return held


# =============================================================================
# The record: one canonical form, read back as written
# =============================================================================
def test_a_record_reads_back_as_written_in_one_canonical_form(manifest):
    data = pf.encode_manifest(manifest)

    assert pf.parse_manifest(data) == manifest
    assert data.endswith(b"\n") and data.isascii()
    assert data == (json.dumps(json.loads(data), sort_keys=True, indent=2, ensure_ascii=True,
                               allow_nan=False) + "\n").encode("ascii")
    assert manifest.size_bytes == sum(member.size for member in manifest.members)


def test_a_workspace_package_reads_back_without_runs_fixture_build_record_or_sources():
    files = _files(contents="workspace", fixture=False, build=False, sources=False)
    manifest = _manifest(files, contents="workspace", fixture=False)

    assert pf.parse_manifest(pf.encode_manifest(manifest)) == manifest
    assert [member.path for member in manifest.members] == list(
        pf.workspace_paths(build_record=False, fixture=False))


def test_read_manifest_binds_the_bytes_it_read_and_opens_the_record_once(tmp_path):
    written, files = _package(tmp_path / "demo-20261201")
    record = tmp_path / "demo-20261201" / pf.MANIFEST_NAME

    with count_opens() as opens:
        read = pf.read_manifest(tmp_path / "demo-20261201")

    assert read == replace(written, sha256=_sha(record.read_bytes()))
    assert opens.opens(record) == 1
    assert not any(opens.opens(tmp_path / "demo-20261201" / path) for path in files)


def test_encode_refuses_what_the_reader_would_not_read_back(manifest):
    unsorted = replace(manifest, members=tuple(reversed(manifest.members)))
    with pytest.raises(PackageRefused) as caught:
        pf.encode_manifest(unsorted)
    assert caught.value.words == SHAPE

    as_lists = replace(manifest, runs=list(manifest.runs))
    with pytest.raises(ValueError, match="would not read back"):
        pf.encode_manifest(as_lists)


def test_encode_refuses_a_record_larger_than_the_reader_reads(manifest):
    wordy = CheckpointEntry("last.pt", "0" * 64, "s" * 200, "t" * 200, "o" * 200, "f" * 200,
                            "p" * 200, None)
    big = replace(manifest, runs=(replace(manifest.runs[0], checkpoints=(wordy,) * 1000),))
    with pytest.raises(PackageRefused) as caught:
        pf.encode_manifest(big)
    assert caught.value.words == TOO_LARGE


# =============================================================================
# Format strings
# =============================================================================
@pytest.mark.parametrize("found,state,words", [
    ("shepherd-package/2", "newer", NEWER),
    ("shepherd-package/17", "newer", NEWER),
    ("shepherd-package/1 ", "unreadable", SHAPE),
    ("shepherd-package/0", "unreadable", SHAPE),
    ("shepherd-package/02", "unreadable", SHAPE),
    ("Shepherd-package/1", "unreadable", SHAPE),
    (1, "unreadable", SHAPE),
    (None, "unreadable", SHAPE),
])
def test_the_format_is_compared_exactly(manifest, found, state, words):
    record = _record(manifest)
    record["format"] = found
    refused = _refused(_data(record))
    assert (refused.state, refused.words) == (state, words)


def test_a_newer_format_is_newer_whatever_else_it_holds():
    """A later format may add keys this version does not know: it is "newer", never
    "not readable"."""
    refused = _refused(_data({"format": "shepherd-package/2", "what": "a later key"}))
    assert (refused.state, refused.words) == ("newer", NEWER)


# =============================================================================
# Bounded before it is parsed
# =============================================================================
def test_a_record_of_1_000_000_bytes_is_read_and_one_byte_more_is_never_parsed(
        tmp_path, monkeypatch):
    manifest, _ = _package(tmp_path / "pkg")
    record = tmp_path / "pkg" / pf.MANIFEST_NAME
    data = record.read_bytes()
    record.write_bytes(data[:-1] + b" " * (pf.MANIFEST_MAX_BYTES - len(data)) + b"\n")
    assert record.stat().st_size == 1_000_000
    assert pf.read_manifest(tmp_path / "pkg").sha256 == _sha(record.read_bytes())

    record.write_bytes(data[:-1] + b" " * (pf.MANIFEST_MAX_BYTES + 1 - len(data)) + b"\n")
    assert record.stat().st_size == 1_000_001

    def never(*args, **kwargs):
        raise AssertionError("a record over 1 MB was parsed")

    from src.config import plain_data

    monkeypatch.setattr(plain_data.json, "loads", never)
    with count_opens() as opens, pytest.raises(PackageRefused) as caught:
        pf.read_manifest(tmp_path / "pkg")
    assert (caught.value.state, caught.value.words) == ("unreadable", TOO_LARGE)
    assert opens.opens(record) == 1


def test_a_record_far_over_1_mb_is_read_only_one_byte_past_the_bound(tmp_path, monkeypatch):
    """A.4 step 2, "read it bounded": a record of 64 MiB on a drive nobody here wrote is
    read to 1,000,001 bytes, never whole. 2026-12-01 (review PK-P1-R2): the test above
    pins the length compare, and an unbounded ``handle.read()`` passed it, because its
    record is only one byte over; this one fails on that mutation."""
    _package(tmp_path / "pkg")
    record = tmp_path / "pkg" / pf.MANIFEST_NAME
    os.truncate(record, FAR_OVER)
    reads = _count_reads(monkeypatch)

    with pytest.raises(PackageRefused) as caught:
        pf.read_manifest(tmp_path / "pkg")

    assert (caught.value.state, caught.value.words) == ("unreadable", TOO_LARGE)
    assert [handle.path.name for handle in reads] == [pf.MANIFEST_NAME]
    assert reads[0].got == pf.MANIFEST_MAX_BYTES + 1
    assert pf.scan_package(tmp_path / "pkg").state == "unreadable"
    assert all(handle.got == pf.MANIFEST_MAX_BYTES + 1 for handle in reads)


# =============================================================================
# Parsed strictly: each refused by name, naming the place and never the value
# =============================================================================
def test_bytes_that_are_not_utf_8_are_not_plain_data(manifest):
    data = pf.encode_manifest(manifest).replace(b'"demo"', b'"d\xffmo"')
    assert _refused(data).words == NOT_PLAIN


def test_a_byte_order_mark_is_not_plain_data(manifest):
    assert _refused(b"\xef\xbb\xbf" + pf.encode_manifest(manifest)).words == NOT_PLAIN


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_nan_and_infinity_are_not_plain_data(manifest, constant):
    data = re.sub(rb'"size": [0-9]+', f'"size": {constant}'.encode(), pf.encode_manifest(manifest),
                  count=1)
    assert f'"size": {constant},'.encode() in data or f'"size": {constant}\n'.encode() in data
    refused = _refused(data)
    assert (refused.state, refused.words) == ("unreadable", NOT_PLAIN)


@pytest.mark.parametrize("digits", [4_301, 5_001])
def test_a_size_too_long_to_read_is_not_plain_data_never_a_key_twice(manifest, digits):
    """2026-12-01 (review PK-P1-R1): a whole number past the interpreter's 4,300 digits
    was refused as "its record states a key twice", because every `ValueError` of the
    parse was worded as one. Only the parse's own duplicate-key type is."""
    number = b"1" + b"0" * (digits - 1)
    data = re.sub(rb'"size": [0-9]+', b'"size": ' + number, pf.encode_manifest(manifest),
                  count=1)
    assert b'"size": ' + number + b"\n" in data

    refused = _refused(data)

    assert (refused.state, refused.words) == ("unreadable", NOT_PLAIN)
    assert str(refused.__cause__) == "the package record holds a number too long to read"


@pytest.mark.parametrize("where", ["top", "nested"])
def test_a_key_stated_twice_is_refused_at_the_top_and_nested(manifest, where):
    data = pf.encode_manifest(manifest)
    if where == "top":
        data = data.replace(b'"contents": "model"', b'"contents": "model", "contents": "model"')
    else:
        data = data.replace(b'"name": "demo"', b'"name": "demo", "name": "demo"')
    refused = _refused(data)
    assert (refused.state, refused.words) == ("unreadable", KEY_TWICE)


def test_a_lone_surrogate_is_refused_naming_its_field_never_echoed(manifest):
    record = _record(manifest)
    record["workspace"]["name"] = "de\ud800mo"
    data = _data(record)
    assert b"\\ud800" in data

    refused = _refused(data)

    assert refused.words == NOT_PLAIN
    told = f"{refused} {refused.__cause__}"
    assert "workspace.name" in told and "lone surrogate" in told
    assert "\ud800" not in told and "\\ud800" not in told and "de" + "\\" not in told


@pytest.mark.parametrize("depth", [9, 10_000])
def test_nesting_too_deep_is_refused_and_no_recursion_error_escapes(manifest, depth):
    data = pf.encode_manifest(manifest).replace(
        b'"name": "demo"', b'"name": ' + b"[" * depth + b"]" * depth, 1)
    refused = _refused(data)
    assert (refused.state, refused.words) == ("unreadable", NOT_PLAIN)


@pytest.mark.parametrize("change", [
    "an unknown key at the top", "an unknown key in a member", "a missing key",
    "true as a size", "a size as text", "a negative size", "a size past 4 GiB",
    "a 63-hex digest", "an uppercase digest", "a digest of another kind",
    "text past 200 characters", "an unknown contents", "an unknown source role",
    "a run role that is neither", "a time that is not one", "a revision that is not hex",
    "dirty as text", "files not a list", "files out of order", "a path that is not text",
])
def test_a_record_not_of_its_format_is_refused(manifest, change):
    record = _record(manifest)
    member = record["files"][0]
    if change == "an unknown key at the top":
        record["notes"] = "hello"
    elif change == "an unknown key in a member":
        member["mode"] = 420
    elif change == "a missing key":
        del record["exporter"]["job_id"]
    elif change == "true as a size":
        member["size"] = True
    elif change == "a size as text":
        member["size"] = "12"
    elif change == "a negative size":
        member["size"] = -1
    elif change == "a size past 4 GiB":
        member["size"] = 1 << 32
    elif change == "a 63-hex digest":
        member["sha256"] = member["sha256"][:63]
    elif change == "an uppercase digest":
        member["sha256"] = member["sha256"].upper()
    elif change == "a digest of another kind":
        member["sha256"] = "g" * 64
    elif change == "text past 200 characters":
        record["workspace"]["name"] = "d" * 201
    elif change == "an unknown contents":
        record["contents"] = "everything"
    elif change == "an unknown source role":
        record["sources"][0]["role"] = "orphanet"
    elif change == "a run role that is neither":
        record["runs"][0]["role"] = "sibling"
    elif change == "a time that is not one":
        record["created_at"] = "2026-13-01T09:30:00Z"
    elif change == "a revision that is not hex":
        record["exporter"]["revision"] = "main"
    elif change == "dirty as text":
        record["exporter"]["dirty"] = "no"
    elif change == "files not a list":
        record["files"] = {}
    elif change == "files out of order":
        record["files"][0], record["files"][1] = record["files"][1], record["files"][0]
    elif change == "a path that is not text":
        member["path"] = ["workspace", "kg.json"]
    refused = _refused(_data(record))
    assert (refused.state, refused.words) == ("unreadable", SHAPE)
    assert refused.__cause__ is not None


def test_two_thousand_and_one_members_are_refused(manifest):
    record = _record(manifest)
    record["files"] += [{"path": f"zz/{n:05d}", "size": 0, "sha256": "0" * 64}
                        for n in range(pf.MAX_MEMBERS + 1 - len(record["files"]))]
    assert len(record["files"]) == 2_001
    refused = _refused(_data(record))
    assert refused.words == SHAPE and "2000" in str(refused.__cause__)


# =============================================================================
# Paths: names every drive keeps, from the allow-list only
# =============================================================================
_LONG = "runs/gatv2/" + "r" * (241 - len("runs/gatv2/") - len("/checkpoints/last.pt")) \
    + "/checkpoints/last.pt"

PATHS_REFUSED = [
    ("/workspace/kg.json", BAD_NAME), ("workspace/../kg.json", BAD_NAME),
    ("workspace\\kg.json", BAD_NAME), ("workspace//kg.json", BAD_NAME),
    ("workspace/.kg.json", BAD_NAME), ("workspace/kg.json/", BAD_NAME),
    *[(f"workspace/kg{ch}.json", BAD_NAME) for ch in '"*:<>?|'],
    ("workspace/kg.json.", BAD_NAME), ("workspace/kg.json ", BAD_NAME),
    ("workspace/con", BAD_NAME), ("workspace/con.json", BAD_NAME),
    ("workspace/aux.json", BAD_NAME), ("workspace/LPT1", BAD_NAME),
    ("sources/NUL.txt", BAD_NAME), ("workspace/kg\x00.json", BAD_NAME),
    (_LONG, BAD_NAME),
    ("workspace/a/b/c/d/e.json", NOT_TAKEN), ("registry/x", NOT_TAKEN),
    ("workspace/notes.txt", NOT_TAKEN), ("workspace/runs/x/config.yaml", NOT_TAKEN),
    ("runs/gatv2/r/config.yaml", NOT_TAKEN), ("runs/gatv2/r/graph_split.pt", NOT_TAKEN),
    ("runs/gatv2/r/runtime.json", NOT_TAKEN), ("runs/gatv2/r/final_metrics.json", NOT_TAKEN),
    ("runs/gatv2/r/checkpoints/evaluations.json", NOT_TAKEN),
    ("runs/gatv2/r/checkpoints/evaluations.json.lock", NOT_TAKEN),
    ("runs/gatv2/r/checkpoints/.pt", BAD_NAME),
    ("runs/gatv3/r/checkpoints/last.pt", NOT_TAKEN), ("runs/r/checkpoints/last.pt", NOT_TAKEN),
    ("runs/gatv2/r/logs/notes.json", NOT_TAKEN), ("runs/gatv2/r/logs/train_.json", NOT_TAKEN),
    ("sources/hp.json", NOT_TAKEN), ("sources/hpo/hp.obo", NOT_TAKEN),
    ("workspace/derived/gene_fixture/extra.json", NOT_TAKEN),
    ("workspace/checkpoints/last.pt", NOT_TAKEN), ("workspace/package-import-x.json", NOT_TAKEN),
]


@pytest.mark.parametrize("path,words", PATHS_REFUSED)
def test_a_path_off_the_allow_list_or_not_a_drive_name_is_refused(manifest, path, words):
    assert pf.member_path_problem(path) == words
    refused = _refused(_data(_with_member(_record(manifest), path)))
    assert (refused.state, refused.words) == ("unreadable", words)


def test_a_path_of_240_characters_is_a_name_a_drive_holds():
    path = _LONG.replace("r" * 10, "r" * 9, 1)
    assert len(path) == 240 and len(_LONG) == 241
    assert pf.member_path_problem(path) is None


def test_case_twins_are_one_name_on_a_drive(manifest):
    """Checked before the allow-list: ``workspace/KG.json`` is not on it, and still the
    words say why a drive cannot hold the two."""
    refused = _refused(_data(_with_member(_record(manifest), "workspace/KG.json")))
    assert refused.words == BAD_NAME

    record = _record(manifest)
    for member in list(record["files"]):
        if member["path"].startswith(f"runs/gatv2/{CHILD}/logs/progress"):
            record["files"].append(dict(member, path=member["path"].replace(CHILD, CHILD.upper())))
    record["files"].sort(key=lambda member: member["path"])
    assert _refused(_data(record)).words == BAD_NAME


def test_every_allowed_path_is_one_the_allow_list_takes(manifest):
    assert all(pf.member_path_problem(member.path) is None for member in manifest.members)
    assert pf.member_path_problem("runs/hgt/r/checkpoints/model-01-0.1000.pt") is None
    assert pf.member_path_problem("sources/mondo.owl") is None


# =============================================================================
# Caps by kind
# =============================================================================
@pytest.mark.parametrize("path,limit", [
    ("sources/hp.obo", 250_000_000), ("sources/mondo.obo", 1_000_000_000),
    (f"runs/gatv2/{CHILD}/logs/progress.json", 64_000_000),
])
def test_a_member_past_its_kinds_size_is_a_file_this_version_does_not_take(
        manifest, path, limit):
    record = _record(manifest)
    member = next(member for member in record["files"] if member["path"] == path)
    member["size"] = limit
    assert pf.parse_manifest(_data(record)).size_bytes > limit
    member["size"] = limit + 1
    refused = _refused(_data(record))
    assert (refused.state, refused.words) == ("unreadable", NOT_TAKEN)


def test_a_workspace_member_may_be_up_to_4_gib_less_one_byte(manifest):
    record = _record(manifest)
    member = next(member for member in record["files"] if member["path"] == "workspace/kg.json")
    member["size"] = pf.MEMBER_MAX_BYTES
    manifest = pf.parse_manifest(_data(record))
    assert manifest.size_bytes >= pf.MEMBER_MAX_BYTES


# =============================================================================
# The record against itself
# =============================================================================
def _drop(record: dict, prefix: str) -> dict:
    record["files"] = [member for member in record["files"] if not member["path"].startswith(prefix)]
    return record


@pytest.mark.parametrize("change", [
    "the fingerprint is not the split manifest's digest",
    "a bound workspace file is missing",
    "the fixture flag without its files",
    "fixture files without the flag",
    "one fixture file without the flag",
    "a checkpoint entry without its member",
    "a checkpoint member without its entry",
    "a checkpoint whose digest differs",
    "a log of a run the record does not list",
    "a run listed twice",
    "a checkpoint listed twice",
    "a run without a checkpoint",
    "a source name not its role's",
    "a role twice",
    "a source entry without its file",
    "a source file without its entry",
    "a source whose digest differs",
    "a workspace package with runs",
    "a workspace package with a model",
    "a model package without runs",
    "two runs of role model",
    "no run of role model",
    "a model package without its model",
    "the model in an ancestor run",
    "the model with another digest",
])
def test_a_record_that_contradicts_itself_is_refused(manifest, change):
    record = _record(manifest)
    runs, sources = record["runs"], record["sources"]
    if change == "the fingerprint is not the split manifest's digest":
        record["workspace"]["fingerprint"] = "0" * 64
    elif change == "a bound workspace file is missing":
        _drop(record, "workspace/num_nodes.json")
    elif change == "the fixture flag without its files":
        _drop(record, "workspace/derived/")
    elif change == "fixture files without the flag":
        record["workspace"]["gene_fixture"] = False
    elif change == "one fixture file without the flag":
        record["workspace"]["gene_fixture"] = False
        _drop(record, "workspace/derived/gene_fixture/t")
    elif change == "a checkpoint entry without its member":
        _drop(record, f"runs/gatv2/{CHILD}/checkpoints/last.pt")
    elif change == "a checkpoint member without its entry":
        _with_member(record, f"runs/gatv2/{CHILD}/checkpoints/model-04-0.4000.pt")
    elif change == "a checkpoint whose digest differs":
        runs[0]["checkpoints"][0]["sha256"] = "0" * 64
    elif change == "a log of a run the record does not list":
        _with_member(record, "runs/gatv2/elsewhere/logs/progress.json")
    elif change == "a run listed twice":
        runs.append(json.loads(json.dumps(runs[0])))
    elif change == "a checkpoint listed twice":
        runs[0]["checkpoints"].append(dict(runs[0]["checkpoints"][0]))
    elif change == "a run without a checkpoint":
        runs[0]["checkpoints"] = []
        _drop(record, f"runs/gatv2/{BASE}/checkpoints/")
    elif change == "a source name not its role's":
        sources[0]["filename"] = SOURCE_NAMES[sources[1]["role"]]
    elif change == "a role twice":
        # Each entry alone is whole: a canonical name of its role, a member with its digest.
        owl = {"path": "sources/hp.owl", "size": 9, "sha256": _sha(b"hpo owl\n")}
        _drop(record, f"sources/{sources[1]['filename']}")["files"].append(owl)
        record["files"].sort(key=lambda member: member["path"])
        sources[1].update(role="hpo", filename="hp.owl", sha256=owl["sha256"])
    elif change == "a source entry without its file":
        _drop(record, f"sources/{sources[0]['filename']}")
    elif change == "a source file without its entry":
        del sources[0]
    elif change == "a source whose digest differs":
        sources[0]["sha256"] = "0" * 64
    elif change == "a workspace package with runs":
        record["contents"] = "workspace"
        record["model"] = None
    elif change == "a workspace package with a model":
        record["contents"] = "workspace"
        record["runs"] = []
        _drop(record, "runs/")
    elif change == "a model package without runs":
        record["runs"] = []
        record["model"] = None
        _drop(record, "runs/")
    elif change == "two runs of role model":
        runs[0]["role"] = "model"
    elif change == "no run of role model":
        runs[1]["role"] = "ancestor"
    elif change == "a model package without its model":
        record["model"] = None
    elif change == "the model in an ancestor run":
        record["model"] = {"layout": "gatv2", "run": BASE, "file": "last.pt",
                           "sha256": runs[0]["checkpoints"][0]["sha256"]}
    elif change == "the model with another digest":
        record["model"]["sha256"] = runs[1]["checkpoints"][0]["sha256"]
    refused = _refused(_data(record))
    assert (refused.state, refused.words) == ("unreadable", CONTRADICTS)


# =============================================================================
# The listing state: stats only
# =============================================================================
def test_a_whole_package_is_complete(tmp_path):
    manifest, _ = _package(tmp_path / "pkg")
    scan = pf.scan_package(tmp_path / "pkg")
    assert scan == pf.PackageScan("complete", None, replace(
        manifest, sha256=_sha((tmp_path / "pkg" / pf.MANIFEST_NAME).read_bytes())), (), ())


def test_a_missing_and_a_half_copied_file_make_it_incomplete(tmp_path):
    _package(tmp_path / "pkg")
    (tmp_path / "pkg" / "sources" / "hp.obo").unlink()
    kg = tmp_path / "pkg" / "workspace" / "kg.json"
    kg.write_bytes(kg.read_bytes()[:5])
    big = tmp_path / "pkg" / "workspace" / "num_nodes.json"
    big.write_bytes(big.read_bytes() + b"more")

    scan = pf.scan_package(tmp_path / "pkg")

    assert scan.state == "incomplete" and scan.problem is None
    assert scan.missing == ("sources/hp.obo",)
    assert scan.short == ("workspace/kg.json", "workspace/num_nodes.json")


def test_a_missing_folder_makes_each_file_below_it_missing(tmp_path):
    _package(tmp_path / "pkg")
    for path in sorted((tmp_path / "pkg" / "sources").iterdir()):
        path.unlink()
    (tmp_path / "pkg" / "sources").rmdir()
    (tmp_path / "pkg" / "runs").rename(tmp_path / "elsewhere")
    (tmp_path / "pkg" / "runs").write_bytes(b"a file where a folder is listed")

    scan = pf.scan_package(tmp_path / "pkg")

    assert scan.state == "incomplete"
    assert len(scan.missing) == 4 + 7 and scan.short == ()


@pytest.mark.parametrize("record", ["refused", "newer"])
def test_a_record_refused_is_the_listing_state(tmp_path, record):
    _package(tmp_path / "pkg")
    path = tmp_path / "pkg" / pf.MANIFEST_NAME
    if record == "refused":
        path.write_bytes(b'{"format": "shepherd-package/1", "format": "x"}')
        expected = ("unreadable", KEY_TWICE)
    else:
        path.write_bytes(b'{"format": "shepherd-package/3"}')
        expected = ("newer", NEWER)
    scan = pf.scan_package(tmp_path / "pkg")
    assert (scan.state, scan.problem, scan.manifest) == (*expected, None)


@pytest.mark.parametrize("target", ["/etc/passwd", "registry"])
def test_a_member_that_is_a_link_makes_it_unreadable(tmp_path, target):
    _package(tmp_path / "pkg")
    member = tmp_path / "pkg" / "sources" / "hp.obo"
    data = member.read_bytes()
    member.unlink()
    if target == "registry":
        registry = tmp_path / "registry" / "versions" / "v1"
        registry.mkdir(parents=True)
        (registry / "samples.json").write_bytes(data)
        target = registry / "samples.json"
    member.symlink_to(target)

    scan = pf.scan_package(tmp_path / "pkg")

    assert (scan.state, scan.problem) == ("unreadable", LINK)


def test_a_linked_workspace_folder_makes_it_unreadable(tmp_path):
    _package(tmp_path / "pkg")
    (tmp_path / "pkg" / "workspace").rename(tmp_path / "copied")
    (tmp_path / "pkg" / "workspace").symlink_to(tmp_path / "copied", target_is_directory=True)
    scan = pf.scan_package(tmp_path / "pkg")
    assert (scan.state, scan.problem) == ("unreadable", LINK)


def test_the_record_as_a_link_makes_it_unreadable(tmp_path):
    _package(tmp_path / "pkg")
    record = tmp_path / "pkg" / pf.MANIFEST_NAME
    record.rename(tmp_path / "record.json")
    record.symlink_to(tmp_path / "record.json")
    scan = pf.scan_package(tmp_path / "pkg")
    assert (scan.state, scan.problem) == ("unreadable", LINK)


@pytest.mark.parametrize("kind", ["fifo", "socket", "directory", "device"])
def test_a_member_that_is_not_a_file_makes_it_unreadable_without_blocking(tmp_path, kind):
    _package(tmp_path / "pkg")
    member = tmp_path / "pkg" / "workspace" / "kg.json"
    member.unlink()
    if kind == "fifo":
        os.mkfifo(member)
    elif kind == "socket":
        held = _bound_socket(member)
    elif kind == "directory":
        member.mkdir()
    else:
        try:
            os.mknod(member, 0o600 | 0o020000, os.makedev(1, 3))
        except PermissionError:
            pytest.skip("this account cannot make a device node")

    scan = _blocks_not(lambda: pf.scan_package(tmp_path / "pkg"))

    assert (scan.state, scan.problem) == ("unreadable", NOT_A_FILE)
    if kind == "socket":
        held.close()


@pytest.mark.parametrize("kind", ["fifo", "socket"])
def test_the_record_that_is_not_a_file_makes_it_unreadable_without_blocking(tmp_path, kind):
    (tmp_path / "pkg").mkdir()
    record = tmp_path / "pkg" / pf.MANIFEST_NAME
    held = None
    if kind == "fifo":
        os.mkfifo(record)
    else:
        held = _bound_socket(record)
    scan = _blocks_not(lambda: pf.scan_package(tmp_path / "pkg"))
    assert (scan.state, scan.problem) == ("unreadable", NOT_A_FILE)
    if held is not None:
        held.close()


def test_a_folder_without_a_record_is_not_a_package(tmp_path):
    (tmp_path / "photos").mkdir()
    with pytest.raises(FileNotFoundError):
        pf.scan_package(tmp_path / "photos")


def test_files_the_record_does_not_list_are_never_opened_or_listed(tmp_path):
    _package(tmp_path / "pkg")
    extras = [tmp_path / "pkg" / "workspace" / "._kg.json", tmp_path / "pkg" / ".DS_Store",
              tmp_path / "pkg" / "runs" / "gatv2" / CHILD / "config.yaml",
              tmp_path / "pkg" / "runs" / "gatv2" / CHILD / "checkpoints" / "evaluations.json"]
    for extra in extras:
        extra.write_bytes(b"never read")
    os.mkfifo(tmp_path / "pkg" / "workspace" / "._fifo")

    with count_opens() as opens:
        scan = _blocks_not(lambda: pf.scan_package(tmp_path / "pkg"))

    assert scan.state == "complete"
    assert all(opens.opens(extra) == 0 for extra in extras)
    assert sum(opens.counts.values()) == 1, opens.counts
    assert sum(opens.listings.values()) == 0, opens.listings


def test_a_scan_hashes_nothing_but_the_record(tmp_path, monkeypatch):
    _package(tmp_path / "pkg")
    made = []
    real = hashlib.sha256

    def counted(*args, **kwargs):
        made.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(pf.hashlib, "sha256", counted)
    assert pf.scan_package(tmp_path / "pkg").state == "complete"
    assert len(made) == 1


def test_a_hard_linked_member_is_taken_and_its_copy_decides(tmp_path):
    """G.2: a hard link is a regular file. The scan takes it; the copy reads its bytes
    against the listed digest, so an alias can only bring the bytes the digest names."""
    manifest, files = _package(tmp_path / "pkg")
    member = tmp_path / "pkg" / "workspace" / "kg.json"
    elsewhere = tmp_path / "elsewhere.json"
    member.rename(elsewhere)
    os.link(elsewhere, member)
    assert pf.scan_package(tmp_path / "pkg").state == "complete"
    listed = next(m for m in manifest.members if m.path == "workspace/kg.json")
    pkg = (tmp_path / "pkg").resolve()
    (tmp_path / "out").mkdir()

    assert pf.copy_member(member, tmp_path / "out" / "kg.json", within=pkg, size=listed.size,
                          sha256=listed.sha256) == listed.sha256

    elsewhere.write_bytes(b"X" * listed.size)
    with pytest.raises(PackageRefused) as caught:
        pf.copy_member(member, tmp_path / "out" / "kg2.json", within=pkg, size=listed.size,
                       sha256=listed.sha256)
    assert (caught.value.state, caught.value.words) == (
        "differs", "kg.json is not the file the package lists")
    assert not (tmp_path / "out" / "kg2.json").exists()


# =============================================================================
# One member's copy
# =============================================================================
@pytest.fixture
def member(tmp_path):
    folder = tmp_path / "pkg" / "workspace"
    folder.mkdir(parents=True)
    data = b"the graph, " * 1000
    (folder / "kg.json").write_bytes(data)
    (tmp_path / "out").mkdir()
    return (tmp_path / "pkg").resolve(), folder / "kg.json", data


def test_a_member_is_copied_whole_and_its_digest_returned(member, tmp_path):
    within, source, data = member
    told = []

    digest = pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                            sha256=_sha(data), advance=told.append, chunk=4096)

    assert digest == _sha(data) and (tmp_path / "out" / "kg.json").read_bytes() == data
    assert told == [4096, 4096, len(data) - 8192] and sum(told) == len(data)
    assert sorted(os.listdir(tmp_path / "out")) == ["kg.json"]


def test_a_log_is_copied_and_its_digest_is_the_one_written(member, tmp_path):
    within, source, data = member
    assert pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                          sha256=None) == _sha(data)


@pytest.mark.parametrize("case", ["another digest at the size", "larger than listed",
                                  "smaller than listed", "grows while copied"])
def test_a_member_that_is_not_the_one_listed_leaves_nothing(member, tmp_path, case):
    within, source, data = member
    size, sha256, advance = len(data), _sha(data), None
    if case == "another digest at the size":
        source.write_bytes(b"x" * len(data))
    elif case == "larger than listed":
        size -= 1
    elif case == "smaller than listed":
        size += 1
        sha256 = None

    def grow(_n):
        with open(source, "ab") as handle:
            handle.write(b"more")

    told = []
    if case == "grows while copied":
        advance = grow
    elif case == "larger than listed":
        advance = told.append

    with pytest.raises(PackageRefused) as caught:
        pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=size,
                       sha256=sha256, advance=advance, chunk=1024)

    assert (caught.value.state, caught.value.words) == (
        "differs", "kg.json is not the file the package lists")
    assert os.listdir(tmp_path / "out") == []
    # Refused once it grows past its size: never read (or written) to the end of a file
    # that keeps growing.
    assert sum(told) <= size


def test_a_member_growing_without_end_is_refused_once_past_its_size(member, tmp_path):
    within, source, data = member
    told = []

    def grow(n):
        told.append(n)
        with open(source, "ab") as handle:
            handle.write(b"x" * 4096)

    with pytest.raises(PackageRefused):
        pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                       sha256=None, advance=grow, chunk=1024)
    assert sum(told) <= len(data)
    assert os.listdir(tmp_path / "out") == []


def test_a_cancel_during_the_copy_leaves_nothing(member, tmp_path):
    within, source, data = member

    def cancel(_n):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                       sha256=_sha(data), advance=cancel, chunk=1024)
    assert os.listdir(tmp_path / "out") == []


def test_a_fifo_member_is_refused_without_blocking(member, tmp_path):
    within, source, _ = member
    source.unlink()
    os.mkfifo(source)
    with pytest.raises(PackageRefused) as caught:
        _blocks_not(lambda: pf.copy_member(source, tmp_path / "out" / "kg.json", within=within,
                                           size=1, sha256=None))
    assert (caught.value.state, caught.value.words) == ("unreadable", NOT_A_FILE)
    assert os.listdir(tmp_path / "out") == []


def test_a_member_that_is_a_link_is_refused_even_inside_the_package(member, tmp_path):
    """``O_NOFOLLOW``: a link swapped in after the scan is never followed."""
    within, source, data = member
    (source.parent / "real.json").write_bytes(data)
    source.unlink()
    source.symlink_to(source.parent / "real.json")
    with pytest.raises(PackageRefused) as caught:
        pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                       sha256=_sha(data))
    assert (caught.value.state, caught.value.words) == ("unreadable", LINK)
    assert os.listdir(tmp_path / "out") == []


def test_a_linked_folder_leading_out_of_the_package_is_refused(member, tmp_path):
    within, source, data = member
    outside = tmp_path / "outside"
    source.parent.rename(outside)
    source.parent.symlink_to(outside, target_is_directory=True)
    with pytest.raises(PackageRefused) as caught:
        pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                       sha256=_sha(data))
    assert (caught.value.state, caught.value.words) == ("unreadable", LINK)


def test_a_copy_never_replaces_its_target(member, tmp_path):
    within, source, data = member
    (tmp_path / "out" / "kg.json").write_bytes(b"already here")
    with pytest.raises(FileExistsError):
        pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                       sha256=_sha(data))
    assert (tmp_path / "out" / "kg.json").read_bytes() == b"already here"
    assert os.listdir(tmp_path / "out") == ["kg.json"]


def test_a_missing_member_is_the_os_error_it_is(member, tmp_path):
    within, source, data = member
    source.unlink()
    with pytest.raises(FileNotFoundError):
        pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                       sha256=None)


# =============================================================================
# Names
# =============================================================================
@pytest.mark.parametrize("name,words", [
    ("demo-20261201", None), ("demo-disease-20261201", None), ("a", None), ("a" * 64, None),
    ("demo_v2.final", None), ("0demo", None),
    ("con", "con is a name a drive keeps for a device."),
    ("aux.json", "aux is a name a drive keeps for a device."),
    ("lpt1", "lpt1 is a name a drive keeps for a device."),
    ("com0.tar.gz", "com0 is a name a drive keeps for a device."),
    ("demo.", "It ends in a dot."),
    *[(name, "Use 1 to 64 lowercase letters, digits, “-”, “_” or “.”, "
             "starting with a letter or digit.")
      for name in ("Demo", "a:b", "", "-demo", ".demo", "demo 1", "a" * 65, "démo",
                   "demo/1", "demo?")],
])
def test_a_package_name_is_one_every_drive_keeps(name, words):
    assert pf.package_name_problem(name) == words


def test_the_package_name_rule_is_split_name():
    """`SPLIT_NAME` sits above this layer (`src.evaluation.cohort`); the copy here is
    pinned equal to it, so the two cannot drift."""
    from src.evaluation.cohort import SPLIT_NAME

    assert pf._PACKAGE_NAME.pattern == SPLIT_NAME.pattern


def test_every_name_comes_from_the_code_that_names_it():
    from src.kg.artifacts import GRAPH_ARTIFACTS, MANIFEST_FILENAME, WORKSPACE_BUILD_FILENAME
    from src.kg.provenance import PROVENANCE_FILENAME
    from src.kg.task_fixture import FIXTURE_DIR, FIXTURE_RECORD

    paths = pf.workspace_paths(build_record=True, fixture=True)
    assert set(paths) == {f"workspace/{name}" for name in (
        *GRAPH_ARTIFACTS.values(), MANIFEST_FILENAME, PROVENANCE_FILENAME, "train_samples.json",
        "val_samples.json", WORKSPACE_BUILD_FILENAME,
        *(f"{FIXTURE_DIR.as_posix()}/{name}" for name in (
            FIXTURE_RECORD, "train_samples.json", "val_samples.json")))}
    assert len(pf.workspace_paths(build_record=False, fixture=False)) == 8


def test_the_module_imports_only_what_the_spec_names():
    """F.1: plain_data; file_modes, fingerprint and checkpoint_paths; artifacts, provenance,
    task_fixture and source_store. Never the registry, the report stores, the ledger or
    registration (F.5, which lint-imports also holds; the browser uploads it also named
    were retired on 2026-12-02)."""
    tree = ast.parse(Path(pf.__file__).read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.module.startswith("src")}
    assert imported == {"src.config.plain_data", "src.utils.file_modes", "src.utils.fingerprint",
                        "src.utils.checkpoint_paths", "src.kg.artifacts", "src.kg.provenance",
                        "src.kg.task_fixture", "src.kg.source_store"}


# =============================================================================
# The import record
# =============================================================================
def _import_record(job_id: str = "package_import-20261201-100000-cd34",
                   imported_at: str = "2026-12-01T10:00:00Z") -> dict:
    return {"job_id": job_id, "imported_at": imported_at,
            "package": {"name": "demo-disease-20261201", "manifest_sha256": "a" * 64,
                        "created_at": "2026-12-01T09:30:00Z", "revision": "ab" * 20},
            "workspace": "reused", "fixture": "added",
            "runs": [{"layout": "gatv2", "name": CHILD, "state": "added"},
                     {"layout": "gatv2", "name": BASE, "state": "already_here"}],
            "sources": [{"role": "hpo", "sha256": "b" * 64, "state": "not_kept"}]}


def _write_import_record(workspace: Path, record: dict) -> Path:
    path = workspace / f"{pf.IMPORT_RECORD_PREFIX}{record['job_id']}.json"
    path.write_bytes(pf.encode_import_record(record))
    return path


def test_an_import_record_is_written_and_read_newest_first(tmp_path):
    older = _import_record("package_import-a", "2026-12-01T10:00:00Z")
    newer = _import_record("package_import-b", "2026-12-02T08:00:00Z")
    _write_import_record(tmp_path, newer)
    _write_import_record(tmp_path, older)

    records = pf.read_import_records(tmp_path)

    assert [record["job_id"] for record in records] == ["package_import-b", "package_import-a"]
    assert records[0] == {"format": pf.IMPORT_RECORD_FORMAT, **newer}
    data = pf.encode_import_record(newer)
    assert data == (json.dumps(json.loads(data), sort_keys=True, indent=2) + "\n").encode()


@pytest.mark.parametrize("damage", ["not json", "a key twice", "another format", "a link",
                                    "a fifo", "too large", "another job's name",
                                    "a lone surrogate", "an unknown state"])
def test_an_unreadable_import_record_is_skipped(tmp_path, damage):
    _write_import_record(tmp_path, _import_record("package_import-good"))
    bad = tmp_path / f"{pf.IMPORT_RECORD_PREFIX}package_import-bad.json"
    good = json.loads(pf.encode_import_record(_import_record("package_import-bad")))
    if damage == "not json":
        bad.write_bytes(b"{")
    elif damage == "a key twice":
        bad.write_bytes(b'{"job_id": "x", "job_id": "y"}')
    elif damage == "another format":
        bad.write_bytes(json.dumps(dict(good, format="shepherd-package-import/2")).encode())
    elif damage == "a link":
        (tmp_path / "real.json").write_bytes(json.dumps(good).encode())
        bad.symlink_to(tmp_path / "real.json")
    elif damage == "a fifo":
        os.mkfifo(bad)
    elif damage == "too large":
        bad.write_bytes(json.dumps(good).encode() + b" " * 64_000)  # whole in 64,001
    elif damage == "another job's name":
        bad.write_bytes(json.dumps(dict(good, job_id="package_import-other")).encode())
    elif damage == "a lone surrogate":
        bad.write_bytes(json.dumps(dict(good, package=dict(good["package"],
                                                           name="\ud800"))).encode())
    else:
        good["runs"][0]["state"] = "replaced"
        bad.write_bytes(json.dumps(good).encode())

    records = _blocks_not(lambda: pf.read_import_records(tmp_path))

    assert [record["job_id"] for record in records] == ["package_import-good"]


def test_an_import_record_of_64_000_bytes_is_read_and_one_byte_more_is_skipped(tmp_path):
    """C.6, "bounded to 64 kB": the padding follows the closing brace, so the bytes the
    bounded read takes still parse, and the size alone skips the larger record.
    2026-12-01 (review PK-P1-R2): padded inside the record, the 64,001 bytes read failed
    as JSON whether or not the size was compared, and deleting the compare passed."""
    record = _import_record("package_import-edge")
    path = tmp_path / f"{pf.IMPORT_RECORD_PREFIX}package_import-edge.json"
    data = pf.encode_import_record(record)
    path.write_bytes(data + b" " * (pf._IMPORT_RECORD_MAX_BYTES - len(data)))
    assert path.stat().st_size == 64_000
    assert [read["job_id"] for read in pf.read_import_records(tmp_path)] == [
        "package_import-edge"]

    path.write_bytes(data + b" " * (pf._IMPORT_RECORD_MAX_BYTES + 1 - len(data)))
    assert json.loads(path.read_bytes()[:pf._IMPORT_RECORD_MAX_BYTES + 1])["job_id"] == (
        "package_import-edge")
    assert pf.read_import_records(tmp_path) == []


def test_an_import_record_far_over_64_kb_is_read_only_one_byte_past_the_bound(
        tmp_path, monkeypatch):
    """C.6: a record of 64 MiB (a damaged or hostile file in the workspace) is read to
    64,001 bytes and skipped, never read whole. 2026-12-01 (review PK-P1-R2): an
    unbounded ``handle.read()`` passed every other test; it fails here."""
    _write_import_record(tmp_path, _import_record("package_import-good"))
    bad = _write_import_record(tmp_path, _import_record("package_import-huge"))
    os.truncate(bad, FAR_OVER)
    reads = _count_reads(monkeypatch)

    records = pf.read_import_records(tmp_path)

    assert [record["job_id"] for record in records] == ["package_import-good"]
    got = {handle.path.name: handle.got for handle in reads}
    assert got[bad.name] == pf._IMPORT_RECORD_MAX_BYTES + 1
    assert set(got) == {bad.name, f"{pf.IMPORT_RECORD_PREFIX}package_import-good.json"}


def test_a_workspace_without_import_records_has_none(tmp_path):
    assert pf.read_import_records(tmp_path) == []
    assert pf.read_import_records(tmp_path / "gone") == []


@pytest.mark.parametrize("change", ["an unknown key", "a workspace word", "a digest",
                                    "a job id that cannot name a file", "a lone surrogate"])
def test_an_import_record_the_reader_would_skip_is_never_written(change):
    record = _import_record()
    if change == "an unknown key":
        record["host"] = "lab-server"
    elif change == "a workspace word":
        record["workspace"] = "merged"
    elif change == "a digest":
        record["sources"][0]["sha256"] = "B" * 64
    elif change == "a job id that cannot name a file":
        record["job_id"] = "a/b"
    else:
        record["runs"][0]["name"] = "\udc80"
    with pytest.raises(ValueError, match="would not read back"):
        pf.encode_import_record(record)


def test_refusals_are_value_errors_and_carry_their_state():
    refusal = PackageRefused("differs", "kg.json is not the file the package lists")
    assert isinstance(refusal, ValueError)
    assert (refusal.state, refusal.words, str(refusal)) == (
        "differs", "kg.json is not the file the package lists",
        "kg.json is not the file the package lists")
    assert pf.STATES == ("complete", "incomplete", "unreadable", "newer")
    assert errno.ELOOP  # the platform's link refusal, which `open_regular` gives
