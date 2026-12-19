"""
The package format: the record, the allow-list, the listing state and one member's copy.
=======================================================================================
`docs/working/packages/SPEC.md` A and G.1 (2026-12-01), and I.1 and I.8 (the owner's
decisions of 2026-12-02: the lineage, the test results, one integrity rule for every
member, and refusals that say where). A package is a plain folder on a drive nobody
here wrote, so every case below is one a hostile or damaged package can hold: each is
refused with the spec's words before any reader parses a member (G.2), naming its
place or its package path and never another value, and a member whose bytes are not
the ones listed leaves nothing behind.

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
    Generation,
    Manifest,
    Member,
    PackageRefused,
    ResultReport,
    Results,
    ResultVersion,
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
SHAPE = "its record does not follow its format"


def LINK(path: str) -> str:  # noqa: N802 - the words, as the other constants
    return f"{path} is a link"


def NOT_A_FILE(path: str) -> str:  # noqa: N802
    return f"{path} is not a file"


def DIFFERS(path: str, check: str = "its checksum (SHA-256) differs") -> str:  # noqa: N802
    return f"{path} does not match the package: {check}"


LARGER = "it is larger than listed"
SMALLER = "it is smaller than listed"

ROOT = "20261120-090000_base_ef56ab"
BASE = "20261128-101500_base_ab12cd"
CHILD = "20261129-093000_disease_cd34ef"
SOURCE_NAMES = {"hpo": "hp.obo", "mondo": "mondo.obo", "phenotype_hpoa": "phenotype.hpoa",
                "genes_to_phenotype": "genes_to_phenotype.txt"}
VERSION = "demo-cohort"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _checkpoint_bytes(run: str, name: str) -> bytes:
    return f"{run} {name}\n".encode()


def _run_id(checkpoint_sha256: str) -> str:
    """A run id the registry names for a checkpoint (`RUN_ID_PATTERN`)."""
    return f"20261201T074400Z-{checkpoint_sha256[:12]}-a1b2c3d4"


#: The digests the model's chain names: the base's ``last.pt``, its parent's two files.
BASE_LAST = _sha(_checkpoint_bytes(BASE, "last.pt"))
ROOT_LAST = _sha(_checkpoint_bytes(ROOT, "last.pt"))
ROOT_BEST = _sha(_checkpoint_bytes(ROOT, "model-01-0.5000.pt"))
CHOSEN = _sha(_checkpoint_bytes(CHILD, "model-03-0.4120.pt"))
REPORT_DIR = f"results/{VERSION}/{_run_id(CHOSEN)}"


def _files(*, contents: str, fixture: bool, build: bool, sources: bool, ancestors: bool = True,
           results: bool = False) -> dict:
    """A package's members by path. With `ancestors`, the base run travels (a model
    package with the box ticked); without, only the model's run. With `results`, one
    supplied data version and the chosen file's report with its ranks (I.1.3)."""
    files = {path: f"the bytes of {path}\n".encode()
             for path in pf.workspace_paths(build_record=build, fixture=fixture)}
    if contents == "model":
        carried = ((BASE, ("last.pt",)),) if ancestors else ()
        for run, names in (*carried, (CHILD, ("last.pt", "model-03-0.4120.pt"))):
            for name in names:
                files[f"runs/gatv2/{run}/checkpoints/{name}"] = _checkpoint_bytes(run, name)
            files[f"runs/gatv2/{run}/logs/progress.json"] = b'{"epoch": 3}\n'
            files[f"runs/gatv2/{run}/logs/train_20261128_101500.json"] = b'{"train": []}\n'
    if sources:
        for role, name in SOURCE_NAMES.items():
            files[f"sources/{name}"] = f"{role} source\n".encode()
    if results:
        files[f"results/{VERSION}/cohort.json"] = b'{"label": "demo-cohort"}\n'
        files[f"results/{VERSION}/samples.json"] = b'{"cases": []}\n'
        files[f"{REPORT_DIR}/report.json"] = b'{"metrics": {}}\n'
        files[f"{REPORT_DIR}/ranks.json"] = b'{"ranks": []}\n'
    return files


def _generation(run: str, *, parent: tuple = (None, None), checkpoints: tuple,
                files: int = 0) -> Generation:
    return Generation("gatv2", run, None, "base", "new", f"family-{run[-6:]}", "f" * 64,
                      parent[0], parent[1], files or len(checkpoints), checkpoints)


#: The two runs above the base, as a package that does not carry the base states them.
LINEAGE = (
    _generation(ROOT, checkpoints=(("last.pt", ROOT_LAST), ("model-01-0.5000.pt", ROOT_BEST)),
                files=3),
    _generation(BASE, parent=(ROOT, ROOT_BEST), checkpoints=(("last.pt", BASE_LAST),)),
)


def _manifest(files: dict, *, contents: str, fixture: bool) -> Manifest:
    """The record of `files`: its runs from the checkpoints listed (the base, a run with
    no parent, is carried when its files are; else it and its parent are the lineage),
    its results from the ``results/`` members."""
    def digest(path):
        return _sha(files[path])

    runs, model, lineage, results = (), None, (), None
    if contents == "model":
        child = f"runs/gatv2/{CHILD}/checkpoints/"
        runs = (
            RunEntry("gatv2", CHILD, "model", (
                CheckpointEntry("last.pt", digest(child + "last.pt"), "finetune", "disease",
                                "branch", "family-2", BASE, BASE_LAST),
                CheckpointEntry("model-03-0.4120.pt", digest(child + "model-03-0.4120.pt"),
                                "finetune", "disease", "branch", "family-2", BASE,
                                BASE_LAST))),
        )
        if f"runs/gatv2/{BASE}/checkpoints/last.pt" in files:
            runs = (RunEntry("gatv2", BASE, "ancestor", (
                CheckpointEntry("last.pt", BASE_LAST, "base", None, "new", "family-1", None,
                                None),)), *runs)
        else:
            lineage = LINEAGE
        model = ("gatv2", CHILD, "model-03-0.4120.pt", digest(child + "model-03-0.4120.pt"))
    if f"{REPORT_DIR}/report.json" in files:
        results = Results(
            (ResultVersion(VERSION, "supplied", digest(f"results/{VERSION}/cohort.json")),),
            (ResultReport(VERSION, _run_id(CHOSEN), digest(f"{REPORT_DIR}/report.json"), CHOSEN,
                          True),))
    sources = tuple(SourceEntry(role, digest(f"sources/{name}"), name, "2026-11-01",
                                "download", "2026-11-02T08:00:00Z")
                    for role, name in SOURCE_NAMES.items() if f"sources/{name}" in files)
    return Manifest(
        created_at="2026-12-01T09:30:00Z", contents=contents, revision="ab" * 20, dirty=False,
        exporter_job_id="package_export-20261201-093000-ab12", workspace_name="demo",
        fingerprint=digest("workspace/split_manifest.json"), gene_fixture=fixture,
        built_at="2026-11-30T10:00:00Z", model=model, runs=runs, sources=sources,
        members=tuple(Member(path, len(data), _sha(data)) for path, data in sorted(files.items())),
        lineage=lineage, results=results)


def _beyond(manifest: Manifest) -> Manifest:
    """`manifest` (its base carried) whose base was itself trained from ROOT, which the
    package does not carry: ROOT is its lineage, and the base the junction."""
    base, child = manifest.runs
    entry = replace(base.checkpoints[0], parent_run=ROOT, parent_sha256=ROOT_BEST)
    return replace(manifest, runs=(replace(base, checkpoints=(entry,)), child),
                   lineage=LINEAGE[:1])


def _package(root: Path, *, contents: str = "model", fixture: bool = True, build: bool = True,
             sources: bool = True, ancestors: bool = True, results: bool = False):
    """A whole package at `root`: its members' bytes and its record, as an export writes
    them. Returns the manifest and the members' bytes by path."""
    files = _files(contents=contents, fixture=fixture, build=build, sources=sources,
                   ancestors=ancestors, results=results)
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


def _placed(refused: PackageRefused, words: str, place: str = None) -> str:
    """The place a record's refusal names (I.3.7): its words are `words`, then the place
    in brackets, which is also its cause; with `place`, that one. Returns the place."""
    found = str(refused.__cause__)
    assert refused.state == "unreadable"
    assert refused.words == f"{words} ({found})", refused.words
    if place is not None:
        assert found == place, found
    return found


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


#: Far over the bound of both records (1 MB each), and sparse, so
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
    _placed(caught.value, SHAPE, "files[1] is not after files[0] by path")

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
    if state == "newer":  # the whole record is its place: no brackets
        assert (refused.state, refused.words) == (state, words)
    else:
        _placed(refused, words, "format is not shepherd-package/1")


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
    place = _placed(refused, SHAPE)
    # The place names keys and indexes, never a value the record holds.
    assert "hello" not in place and "orphanet" not in place and "sibling" not in place
    assert "main" not in place and "everything" not in place and "d" * 201 not in place


def test_two_thousand_and_one_members_are_refused(manifest):
    record = _record(manifest)
    record["files"] += [{"path": f"zz/{n:05d}", "size": 0, "sha256": "0" * 64}
                        for n in range(pf.MAX_MEMBERS + 1 - len(record["files"]))]
    assert len(record["files"]) == 2_001
    refused = _refused(_data(record))
    _placed(refused, SHAPE, "files lists more than 2000 files")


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
    # I.1.3 and I.8: the registry's layout, flattened, and nothing else of it.
    ("results/demo./cohort.json", BAD_NAME), ("results/con/cohort.json", BAD_NAME),
    (f"results/x/reports/{_run_id(CHOSEN)}/report.json", NOT_TAKEN),
    ("results/x/evaluations.json", NOT_TAKEN), ("results/x/usage.jsonl", NOT_TAKEN),
    ("results/x/notes.jsonl", NOT_TAKEN), ("results/x/usage.jsonl.lock", NOT_TAKEN),
    (f"results/x/{_run_id(CHOSEN)}/notes.jsonl", NOT_TAKEN),
    (f"results/x/{_run_id(CHOSEN)}/imported.json", NOT_TAKEN),
    (f"results/x/{_run_id(CHOSEN)}/report.json.lock", NOT_TAKEN),
    (f"results/x/{_run_id(CHOSEN)}/cohort.json", NOT_TAKEN),
    (f"results/x/sources/{CHOSEN}.json", NOT_TAKEN), ("results/x/report.json", NOT_TAKEN),
    ("results/Demo/cohort.json", NOT_TAKEN), ("results/-x/cohort.json", NOT_TAKEN),
    ("results/cohort.json", NOT_TAKEN), ("results/x/ranks.json", NOT_TAKEN),
    ("results/x/20261201T074400Z-ABCDEF123456-a1b2c3d4/report.json", NOT_TAKEN),
    ("results/x/20261201T074400Z-abcdef12345-a1b2c3d4/report.json", NOT_TAKEN),
    (f"results/x/{_run_id(CHOSEN)}/x/report.json", NOT_TAKEN),
    # The whole folder name is the run id: nothing after its 8 hex (review Q1-R2).
    (f"results/x/{_run_id(CHOSEN)}.bak/report.json", NOT_TAKEN),
    (f"results/x/{_run_id(CHOSEN)}0/ranks.json", NOT_TAKEN),
    ("registry/versions/x/cohort.json", NOT_TAKEN),
]


@pytest.mark.parametrize("path,words", PATHS_REFUSED)
def test_a_path_off_the_allow_list_or_not_a_drive_name_is_refused(manifest, path, words):
    assert pf.member_path_problem(path) == words
    record = _with_member(_record(manifest), path)
    index = next(i for i, member in enumerate(record["files"]) if member["path"] == path)
    refused = _refused(_data(record))
    place = _placed(refused, words)
    # Its place in the record, never the path the record lists (no one here wrote it).
    assert place.startswith(f"files[{index}]") and path not in refused.words


def test_a_path_of_240_characters_is_a_name_a_drive_holds():
    path = _LONG.replace("r" * 10, "r" * 9, 1)
    assert len(path) == 240 and len(_LONG) == 241
    assert pf.member_path_problem(path) is None


def test_case_twins_are_one_name_on_a_drive(manifest):
    """Checked before the allow-list: ``workspace/KG.json`` is not on it, and still the
    words say why a drive cannot hold the two."""
    refused = _refused(_data(_with_member(_record(manifest), "workspace/KG.json")))
    assert _placed(refused, BAD_NAME).endswith("are one name on a drive that ignores case")

    record = _record(manifest)
    for member in list(record["files"]):
        if member["path"].startswith(f"runs/gatv2/{CHILD}/logs/progress"):
            record["files"].append(dict(member, path=member["path"].replace(CHILD, CHILD.upper())))
    record["files"].sort(key=lambda member: member["path"])
    _placed(_refused(_data(record)), BAD_NAME)


def test_every_allowed_path_is_one_the_allow_list_takes(manifest):
    assert all(pf.member_path_problem(member.path) is None for member in manifest.members)
    assert pf.member_path_problem("runs/hgt/r/checkpoints/model-01-0.1000.pt") is None
    assert pf.member_path_problem("sources/mondo.owl") is None
    # I.1.3: a data version's files and a report's, by the registry's names.
    for name in pf.VERSION_FILES:
        assert pf.member_path_problem(f"results/{VERSION}/{name}") is None
    for name in ("report.json", "ranks.json", "scores.bin"):
        assert pf.member_path_problem(f"{REPORT_DIR}/{name}") is None
    assert pf.member_path_problem(f"results/{'a' * 64}/{_run_id(CHOSEN)}/scores.bin") is None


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
    index = record["files"].index(member)
    _placed(refused, NOT_TAKEN, f"files[{index}] is larger than its kind's {limit} bytes")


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
    _placed(_refused(_data(record)), CONTRADICTS)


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

    assert (scan.state, scan.problem) == ("unreadable", LINK("sources/hp.obo"))


def test_a_linked_workspace_folder_makes_it_unreadable_naming_the_folder(tmp_path):
    """I.3.7: the first offending path is the deepest listed prefix the scan found to
    be a link, here the folder, never a file below it."""
    _package(tmp_path / "pkg")
    (tmp_path / "pkg" / "workspace").rename(tmp_path / "copied")
    (tmp_path / "pkg" / "workspace").symlink_to(tmp_path / "copied", target_is_directory=True)
    scan = pf.scan_package(tmp_path / "pkg")
    assert (scan.state, scan.problem) == ("unreadable", LINK("workspace"))


def test_a_linked_run_folder_is_named_by_its_own_path(tmp_path):
    _package(tmp_path / "pkg")
    run = tmp_path / "pkg" / "runs" / "gatv2" / CHILD
    run.rename(tmp_path / "run")
    run.symlink_to(tmp_path / "run", target_is_directory=True)
    scan = pf.scan_package(tmp_path / "pkg")
    assert (scan.state, scan.problem) == ("unreadable", LINK(f"runs/gatv2/{CHILD}"))


def test_the_record_as_a_link_makes_it_unreadable(tmp_path):
    _package(tmp_path / "pkg")
    record = tmp_path / "pkg" / pf.MANIFEST_NAME
    record.rename(tmp_path / "record.json")
    record.symlink_to(tmp_path / "record.json")
    scan = pf.scan_package(tmp_path / "pkg")
    assert (scan.state, scan.problem) == ("unreadable", LINK(pf.MANIFEST_NAME))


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

    assert (scan.state, scan.problem) == ("unreadable", NOT_A_FILE("workspace/kg.json"))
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
    assert (scan.state, scan.problem) == ("unreadable", NOT_A_FILE(pf.MANIFEST_NAME))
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
    assert (caught.value.state, caught.value.words) == ("differs", DIFFERS("workspace/kg.json"))
    assert not (tmp_path / "out" / "kg2.json").exists()


# =============================================================================
# One member's copy
# =============================================================================
@pytest.fixture
def member(tmp_path):
    within = (tmp_path / "pkg").resolve()
    folder = within / "workspace"
    folder.mkdir(parents=True)
    data = b"the graph, " * 1000
    (folder / "kg.json").write_bytes(data)
    (tmp_path / "out").mkdir()
    return within, folder / "kg.json", data


def test_a_member_is_copied_whole_and_its_digest_returned(member, tmp_path):
    within, source, data = member
    told = []

    digest = pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                            sha256=_sha(data), advance=told.append, chunk=4096)

    assert digest == _sha(data) and (tmp_path / "out" / "kg.json").read_bytes() == data
    assert told == [4096, 4096, len(data) - 8192] and sum(told) == len(data)
    assert sorted(os.listdir(tmp_path / "out")) == ["kg.json"]


def test_a_copy_keeps_its_sources_times(member, tmp_path):
    """Review UX-14: a run's files are listed newest first by their times, so the export's copy
    and the import's keep the source's (a copy dated by its copying listed one run's saves in
    another order on the other server); a time that cannot be set leaves the checked copy."""
    within, source, data = member
    os.utime(source, ns=(1_700_000_000_123_000_000, 1_600_000_000_456_000_000))
    pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                   sha256=_sha(data))
    copied = os.stat(tmp_path / "out" / "kg.json")
    assert copied.st_mtime_ns == 1_600_000_000_456_000_000
    assert copied.st_atime_ns == 1_700_000_000_123_000_000


def test_a_log_is_copied_and_its_digest_is_the_one_written(member, tmp_path):
    within, source, data = member
    assert pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                          sha256=None) == _sha(data)


@pytest.mark.parametrize("case,check", [
    ("another digest at the size", "its checksum (SHA-256) differs"),
    ("larger than listed", LARGER), ("smaller than listed", SMALLER),
    ("grows while copied", LARGER)])
def test_a_member_that_is_not_the_one_listed_leaves_nothing(member, tmp_path, case, check):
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

    # Named by its package path (its path within the package, I.3.7), then the check.
    assert (caught.value.state, caught.value.words) == (
        "differs", DIFFERS("workspace/kg.json", check))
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
    assert (caught.value.state, caught.value.words) == (
        "unreadable", NOT_A_FILE("workspace/kg.json"))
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
    assert (caught.value.state, caught.value.words) == ("unreadable", LINK("workspace/kg.json"))
    assert os.listdir(tmp_path / "out") == []


def test_a_linked_folder_leading_out_of_the_package_is_refused(member, tmp_path):
    within, source, data = member
    outside = tmp_path / "outside"
    source.parent.rename(outside)
    source.parent.symlink_to(outside, target_is_directory=True)
    with pytest.raises(PackageRefused) as caught:
        pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                       sha256=_sha(data))
    assert (caught.value.state, caught.value.words) == ("unreadable", LINK("workspace/kg.json"))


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
    files = _files(contents="model", fixture=True, build=True, sources=False)
    return {"job_id": job_id, "imported_at": imported_at,
            "package": {"name": "demo-disease-20261201", "manifest_sha256": "a" * 64,
                        "created_at": "2026-12-01T09:30:00Z", "revision": "ab" * 20},
            "workspace": "reused", "fixture": "added",
            "runs": [{"layout": "gatv2", "name": CHILD, "state": "added"},
                     {"layout": "gatv2", "name": BASE, "state": "already_here"}],
            "sources": [{"role": "hpo", "sha256": "b" * 64, "state": "not_kept"}],
            "lineage": pf.import_lineage(_beyond(_manifest(files, contents="model",
                                                           fixture=True)))}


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
        bad.write_bytes(json.dumps(good).encode() + b" " * 1_000_000)  # whole in 1,000,001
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


def test_an_import_record_of_1_000_000_bytes_is_read_and_one_byte_more_is_skipped(tmp_path):
    """C.6, bounded, at 1 MB since I.1.7 (an import record holds at most what its
    package's record held, its lineage included; 64 kB before): the padding follows the
    closing brace, so the bytes the bounded read takes still parse, and the size alone
    skips the larger record. 2026-12-01 (review PK-P1-R2): padded inside the record, the
    bytes read failed as JSON whether or not the size was compared, and deleting the
    compare passed."""
    assert pf._IMPORT_RECORD_MAX_BYTES == pf.MANIFEST_MAX_BYTES == 1_000_000
    record = _import_record("package_import-edge")
    path = tmp_path / f"{pf.IMPORT_RECORD_PREFIX}package_import-edge.json"
    data = pf.encode_import_record(record)
    path.write_bytes(data + b" " * (pf._IMPORT_RECORD_MAX_BYTES - len(data)))
    assert path.stat().st_size == 1_000_000
    assert [read["job_id"] for read in pf.read_import_records(tmp_path)] == [
        "package_import-edge"]

    path.write_bytes(data + b" " * (pf._IMPORT_RECORD_MAX_BYTES + 1 - len(data)))
    assert json.loads(path.read_bytes()[:pf._IMPORT_RECORD_MAX_BYTES + 1])["job_id"] == (
        "package_import-edge")
    assert pf.read_import_records(tmp_path) == []


def test_an_import_record_far_over_1_mb_is_read_only_one_byte_past_the_bound(
        tmp_path, monkeypatch):
    """C.6: a record of 64 MiB (a damaged or hostile file in the workspace) is read to
    1,000,001 bytes and skipped, never read whole. 2026-12-01 (review PK-P1-R2): an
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


def test_an_import_record_of_1_000_000_bytes_is_written_and_one_byte_more_never_is(tmp_path):
    """C.6 and I.1.7: the writer holds the reader's bound, so what it writes is read,
    and a record one byte past it is refused before anything is written (review Q1-R2:
    only the reader's bound was tested). Runs of long names fill it to the byte."""
    record = _import_record("package_import-edge")
    entry = {"layout": "gatv2", "name": "r" * 100, "state": "added"}
    one = (len(pf.encode_import_record(dict(record, runs=[entry, entry])))
           - len(pf.encode_import_record(dict(record, runs=[entry]))))
    runs = [dict(entry) for _ in range((pf._IMPORT_RECORD_MAX_BYTES
                                        - len(pf.encode_import_record(record))) // one)]
    record["runs"] = record["runs"] + runs
    short = pf._IMPORT_RECORD_MAX_BYTES - len(pf.encode_import_record(record))
    assert 0 <= short < one
    for run in runs:  # each name may grow by 100 characters, to its limit of 200
        grow = min(short, 100)
        run["name"] += "r" * grow
        short -= grow
    data = pf.encode_import_record(record)
    assert len(data) == pf._IMPORT_RECORD_MAX_BYTES == 1_000_000
    _write_import_record(tmp_path, record)
    assert [read["job_id"] for read in pf.read_import_records(tmp_path)] == [
        "package_import-edge"]

    runs[-1]["name"] += "r"
    with pytest.raises(ValueError, match="would be more than 1000000 bytes"):
        pf.encode_import_record(record)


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
    refusal = PackageRefused("differs", DIFFERS("workspace/kg.json"))
    assert isinstance(refusal, ValueError)
    assert (refusal.state, refusal.words, str(refusal)) == (
        "differs", DIFFERS("workspace/kg.json"), DIFFERS("workspace/kg.json"))
    assert pf.STATES == ("complete", "incomplete", "unreadable", "newer")
    assert errno.ELOOP  # the platform's link refusal, which `open_regular` gives


# =============================================================================
# I.1: the lineage and the test results
# =============================================================================
def _model(*, ancestors: bool = True, beyond: bool = False, results: bool = False) -> Manifest:
    """A model package's record: the base carried (`ancestors`, and with `beyond` its
    own parent ROOT in the lineage) or not (ROOT and the base in the lineage), with
    `results` or none."""
    files = _files(contents="model", fixture=True, build=True, sources=True,
                   ancestors=ancestors, results=results)
    manifest = _manifest(files, contents="model", fixture=True)
    return _beyond(manifest) if beyond else manifest


@pytest.mark.parametrize("ancestors,beyond,results", [
    (True, False, False), (True, True, False), (False, False, False),
    (True, False, True), (False, False, True), (True, True, True)])
def test_a_model_record_reads_back_with_and_without_lineage_and_results(
        tmp_path, ancestors, beyond, results):
    """I.8: round trips with and without lineage and results, through the bytes and
    through a package on disk."""
    manifest = _model(ancestors=ancestors, beyond=beyond, results=results)
    data = pf.encode_manifest(manifest)

    assert pf.parse_manifest(data) == manifest
    assert bool(manifest.lineage) == (beyond or not ancestors)
    assert (manifest.results is not None) == results
    record = json.loads(data)
    assert record["lineage"] == [pf._generation_record(g) for g in manifest.lineage]
    assert (record["results"] is None) == (not results)

    written, _ = _package(tmp_path / "pkg", ancestors=ancestors, results=results)
    assert pf.scan_package(tmp_path / "pkg").state == "complete"
    assert pf.read_manifest(tmp_path / "pkg").results == written.results


def test_a_workspace_record_has_an_empty_lineage_and_null_results():
    files = _files(contents="workspace", fixture=False, build=False, sources=False)
    record = json.loads(pf.encode_manifest(_manifest(files, contents="workspace",
                                                     fixture=False)))
    assert (record["lineage"], record["results"]) == ([], None)


@pytest.mark.parametrize("key", ["lineage", "results"])
def test_a_record_without_lineage_or_results_does_not_follow_its_format(manifest, key):
    """I.1.1: both keys are required of ``shepherd-package/1``: one writer, one reader,
    no format branch."""
    record = _record(manifest)
    del record[key]
    _placed(_refused(_data(record)), SHAPE, f"the record has no {key}")


def test_the_format_string_stays_and_a_later_one_is_newer():
    assert (pf.FORMAT, pf.IMPORT_RECORD_FORMAT) == (
        "shepherd-package/1", "shepherd-package-import/1")
    refused = _refused(_data({"format": "shepherd-package/2", "lineage": [], "results": None}))
    assert (refused.state, refused.words) == ("newer", NEWER)


def test_a_package_record_4f634d2_wrote_is_read_as_written():
    """K00's historical load (2026-12-19): the record of a workspace package
    4f634d2 exported with its four sources (`tests/fixtures/history/4f634d2`,
    its README says how) parses at this version: its workspace by the
    fingerprint of the manifest that build wrote, its sources by the digests
    of the files it was built from, and its 13 members."""
    history = Path(__file__).resolve().parents[1] / "fixtures" / "history" / "4f634d2"
    manifest = pf.parse_manifest((history / "package" / "shepherd-package.json").read_bytes())

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    kept = {path.parts[-3]: sha(path) for path in (history / "sources").glob("*/*/*")
            if not path.name.startswith("receipt-")}
    assert (manifest.contents, manifest.model, manifest.workspace_name) == (
        "workspace", None, "k00hist")
    assert manifest.fingerprint == sha(history / "workspace" / "split_manifest.json")
    assert {source.role: source.sha256 for source in manifest.sources} == kept
    members = {member.path: member.sha256 for member in manifest.members}
    assert len(members) == 13
    for name in ("kg.json", "kg.provenance.json", "split_manifest.json", "workspace_build.json"):
        assert members[f"workspace/{name}"] == sha(history / "workspace" / name)


def _lineage_record(**change) -> dict:
    """The record of a package that does not carry the base, its first generation
    changed by `change` (key: value; a value of ``...`` deletes the key)."""
    record = _record(_model(ancestors=False))
    for key, value in change.items():
        if value is ...:
            del record["lineage"][0][key]
        else:
            record["lineage"][0][key] = value
    return record


@pytest.mark.parametrize("change,place", [
    ({"layout": "gatv3"}, "lineage[0].layout is not one of "),
    ({"run": "con"}, "lineage[0].run is not a name every drive keeps"),
    ({"run": "run."}, "lineage[0].run is not a name every drive keeps"),
    ({"run": "a/b"}, "lineage[0].run is not a name every drive keeps"),
    ({"run": "r" * 201}, "lineage[0].run is longer than 200 characters"),
    ({"task": 3}, "lineage[0].task is not text"),
    ({"stage": "s" * 201}, "lineage[0].stage is longer than 200 characters"),
    ({"dataset_fingerprint": "F" * 64}, "lineage[0].dataset_fingerprint is not a SHA-256"),
    ({"parent_sha256": "0" * 63}, "lineage[0].parent_sha256 is not a SHA-256"),
    ({"files": True}, "lineage[0].files is not a whole number of at least its checkpoints"),
    ({"files": 1}, "lineage[0].files is not a whole number of at least its checkpoints"),
    ({"files": "3"}, "lineage[0].files is not a whole number of at least its checkpoints"),
    ({"checkpoints": []}, "lineage[0].checkpoints does not hold 1 to 16 entries"),
    ({"checkpoints": [{"file": f"model-{n:02d}.pt", "sha256": "0" * 64} for n in range(17)]},
     "lineage[0].checkpoints does not hold 1 to 16 entries"),
    ({"checkpoints": [{"file": "last.json", "sha256": ROOT_LAST}]},
     "lineage[0].checkpoints[0].file is not a checkpoint's file name"),
    ({"checkpoints": [{"file": ".pt", "sha256": ROOT_LAST}]},
     "lineage[0].checkpoints[0].file is not a checkpoint's file name"),
    ({"checkpoints": [{"file": "x/last.pt", "sha256": ROOT_LAST}]},
     "lineage[0].checkpoints[0].file is not a checkpoint's file name"),
    ({"checkpoints": [{"file": "last.pt"}]}, "lineage[0].checkpoints[0] has no sha256"),
    ({"carried": True}, "lineage[0] has a key this format does not define"),
    ({"family_id": ...}, "lineage[0] has no family_id"),
])
def test_a_generation_not_of_its_shape_is_refused_by_its_place(change, place):
    """I.1.2's value rules, each refused at its place, never echoing the value."""
    refused = _refused(_data(_lineage_record(**change)))
    assert _placed(refused, SHAPE).startswith(place)
    assert "gatv3" not in refused.words and "con" not in refused.words.split("(")[1]


def test_a_lineage_of_33_generations_is_refused():
    record = _record(_model(ancestors=False))
    record["lineage"] = [dict(record["lineage"][0], run=f"20261101-0000{n:02d}_base_000000")
                         for n in range(pf.LINEAGE_MAX + 1)]
    _placed(_refused(_data(record)), SHAPE, "lineage holds more than 32 generations")


@pytest.mark.parametrize("change,place", [
    (lambda r: r.update(results=[]), "results is not an object"),
    (lambda r: r["results"].update(notes="x"), "results has a key this format does not define"),
    (lambda r: r["results"]["versions"][0].update(kind="patients"),
     "results.versions[0].kind is not one of supplied, kg_edges, generated"),
    (lambda r: r["results"]["versions"][0].update(label="Demo"),
     "results.versions[0].label is not a data version's name every drive keeps"),
    (lambda r: r["results"]["versions"][0].update(label="demo."),
     "results.versions[0].label is not a data version's name every drive keeps"),
    (lambda r: r["results"]["versions"][0].update(label="aux"),
     "results.versions[0].label is not a data version's name every drive keeps"),
    (lambda r: r["results"]["versions"][0].update(manifest_sha256=None),
     "results.versions[0].manifest_sha256 is not a SHA-256"),
    (lambda r: r["results"]["reports"][0].update(run_id="20261201T074400Z-x-a1b2c3d4"),
     "results.reports[0].run_id is not a run id"),
    (lambda r: r["results"]["reports"][0].update(run_id=_run_id(CHOSEN) + "\n"),
     "results.reports[0].run_id is not a run id"),
    (lambda r: r["results"]["reports"][0].update(registered="yes"),
     "results.reports[0].registered is not true or false"),
    (lambda r: r["results"]["reports"][0].update(checkpoint_sha256=CHOSEN.upper()),
     "results.reports[0].checkpoint_sha256 is not a SHA-256"),
    (lambda r: r["results"]["reports"][0].pop("label"), "results.reports[0] has no label"),
])
def test_a_results_block_not_of_its_shape_is_refused_by_its_place(change, place):
    record = _record(_model(results=True))
    change(record)
    refused = _refused(_data(record))
    assert _placed(refused, SHAPE).startswith(place)
    assert "patients" not in refused.words and "Demo" not in refused.words


# --- I.1.4: caps -------------------------------------------------------------
@pytest.mark.parametrize("path,capped", [
    (f"results/{VERSION}/cohort.json", True), (f"{REPORT_DIR}/report.json", True),
    (f"results/{VERSION}/samples.json", False), (f"{REPORT_DIR}/ranks.json", False)])
def test_a_version_manifest_and_a_report_are_capped_at_16_mb(path, capped):
    """A data version's ``cohort.json`` and a report are read whole by their readers:
    16 MB each. Every other ``results/`` member is capped as any member."""
    record = _record(_model(results=True))
    member = next(member for member in record["files"] if member["path"] == path)
    member["size"] = pf.RESULT_RECORD_MAX_BYTES
    assert pf.parse_manifest(_data(record)).size_bytes > pf.RESULT_RECORD_MAX_BYTES
    member["size"] = pf.RESULT_RECORD_MAX_BYTES + 1
    if not capped:
        pf.parse_manifest(_data(record))
        return
    index = record["files"].index(member)
    _placed(_refused(_data(record)), NOT_TAKEN,
            f"files[{index}] is larger than its kind's 16000000 bytes")


# --- I.1.5: the record against itself -----------------------------------------
def _files_of(record: dict, prefix: str) -> list:
    return [member for member in record["files"] if member["path"].startswith(prefix)]


def _second_version(record: dict) -> None:
    """A second listed version with its own ``cohort.json``, which no report names."""
    data = b'{"label": "other"}\n'
    record["results"]["versions"].append({"label": "other", "kind": "kg_edges",
                                          "manifest_sha256": _sha(data)})
    record["files"].append({"path": "results/other/cohort.json", "size": len(data),
                            "sha256": _sha(data)})
    record["files"].sort(key=lambda member: member["path"])


def _report_for(record: dict, sha256: str) -> None:
    """The report moved to a run id named for `sha256`, its members with it."""
    old = record["results"]["reports"][0]["run_id"]
    record["results"]["reports"][0].update(run_id=_run_id(sha256), checkpoint_sha256=sha256)
    for member in record["files"]:
        member["path"] = member["path"].replace(old, _run_id(sha256))
    record["files"].sort(key=lambda member: member["path"])


def _contradiction(case: str) -> tuple:
    """(record, the place its refusal names) for one case of I.1.5."""
    if case.startswith("workspace"):
        files = _files(contents="workspace", fixture=False, build=False, sources=False)
        record = _record(_manifest(files, contents="workspace", fixture=False))
        if case == "workspace: a lineage":
            record["lineage"] = [pf._generation_record(LINEAGE[0])]
            return record, "lineage is not empty in a workspace package"
        if case == "workspace: results":
            results = _record(_model(results=True))
            record["results"] = results["results"]
            record["files"] += _files_of(results, "results/")
            record["files"].sort(key=lambda member: member["path"])
            return record, "results is not null in a workspace package"
        record["files"] += _files_of(_record(_model(results=True)), "results/")
        record["files"].sort(key=lambda member: member["path"])
        index = next(i for i, m in enumerate(record["files"]) if m["path"].startswith("results/"))
        return record, f"files[{index}] is a test result, and results is null"
    if case == "results null, a results/ member listed":
        record = _record(_model(results=True))
        record["results"] = None
        index = next(i for i, m in enumerate(record["files"]) if m["path"].startswith("results/"))
        return record, f"files[{index}] is a test result, and results is null"
    record = _record(_model(ancestors=not case.startswith("uncarried"),
                            beyond=case.startswith("beyond"), results="report" in case
                            or "version" in case or "output" in case))
    lineage, runs = record["lineage"], record["runs"]
    if case == "uncarried: a gap in the lineage":
        lineage[1]["parent_run"] = "20261101-000000_base_000000"
        return record, "lineage[1] does not follow lineage[0]"
    if case == "uncarried: a link to a digest the parent does not list":
        lineage[1]["parent_sha256"] = BASE_LAST
        return record, "lineage[1] does not follow lineage[0]"
    if case == "uncarried: a link with no digest":
        # Check 3 needs the digest: a link that names none follows nothing.
        lineage[1]["parent_sha256"] = None
        return record, "lineage[1] does not follow lineage[0]"
    if case == "uncarried: a generation twice":
        lineage.insert(1, dict(lineage[0]))
        return record, "lineage[1] repeats lineage[0]"
    if case == "uncarried: a file twice in a generation":
        lineage[0]["checkpoints"].append(dict(lineage[0]["checkpoints"][0]))
        return record, "lineage[0].checkpoints[2] is listed twice"
    if case == "beyond: a generation the package carries":
        lineage.append(dict(lineage[0], run=BASE, parent_run=ROOT, parent_sha256=ROOT_BEST))
        return record, "lineage[1] is a run the package carries"
    if case == "uncarried: a junction elsewhere":
        for entry in runs[0]["checkpoints"]:
            entry.update(parent_run=ROOT, parent_sha256=ROOT_LAST)
        return record, "runs[0].checkpoints[0] does not name a checkpoint of lineage[1]"
    if case == "uncarried: a junction digest the parent does not list":
        runs[0]["checkpoints"][1]["parent_sha256"] = ROOT_LAST
        return record, "runs[0].checkpoints[1] does not name a checkpoint of lineage[1]"
    if case == "carried: a lineage no run meets":
        record["lineage"] = [pf._generation_record(LINEAGE[0])]
        return record, "no run in runs names lineage[0] as its parent"
    if case == "beyond: two runs name a parent not carried":
        runs[1]["checkpoints"][1].update(parent_run=ROOT, parent_sha256=ROOT_LAST)
        return record, "runs[0] and runs[1] both name a parent the package does not carry"
    if case == "beyond: the model names a file of a carried run the package does not hold":
        # Check 4 reads "a parent the package does not carry" by digest (a recorded
        # deviation): the base travels, but not the file the model's run names, so the
        # model's run is a second junction, though its parent's name is a carried run's.
        for entry in runs[1]["checkpoints"]:
            entry["parent_sha256"] = "e" * 64
        return record, "runs[0] and runs[1] both name a parent the package does not carry"
    results = record["results"]
    if case == "report: none":
        results["reports"] = []
        return record, "results.reports is empty"
    if case == "report: of a version not listed":
        results["reports"][0]["label"] = "other"
        return record, "results.reports[0].label is not a listed version"
    if case == "report: twice":
        results["reports"].append(dict(results["reports"][0]))
        return record, "results.reports[1] repeats results.reports[0]"
    if case == "version: twice":
        results["versions"].append(dict(results["versions"][0]))
        return record, "results.versions[1] repeats results.versions[0]"
    if case == "version: no report measured on it":
        _second_version(record)
        return record, "results.versions[1] has no report"
    if case == "report: a run id not named for its checkpoint":
        results["reports"][0]["checkpoint_sha256"] = BASE_LAST
        return record, "results.reports[0].run_id is not named for its checkpoint"
    if case == "report: for a checkpoint the package does not carry":
        _report_for(record, ROOT_LAST)
        return record, ("results.reports[0].checkpoint_sha256 is not a checkpoint the package "
                        "carries")
    if case == "report: its report.json not the one listed":
        results["reports"][0]["report_sha256"] = "0" * 64
        return record, "results.reports[0] has no report.json listed with its digest"
    if case == "report: no report.json":
        record["files"] = [m for m in record["files"] if not m["path"].endswith("report.json")]
        return record, "results.reports[0] has no report.json listed with its digest"
    if case == "output: two":
        record["files"].append({"path": f"{REPORT_DIR}/scores.bin", "size": 1,
                                "sha256": "0" * 64})
        record["files"].sort(key=lambda member: member["path"])
        return record, ("results.reports[0] has not exactly one of ranks.json and scores.bin "
                        "beside it")
    if case == "output: none":
        record["files"] = [m for m in record["files"] if not m["path"].endswith("ranks.json")]
        return record, ("results.reports[0] has not exactly one of ranks.json and scores.bin "
                        "beside it")
    if case == "version: its cohort.json not the one listed":
        results["versions"][0]["manifest_sha256"] = "0" * 64
        return record, "results.versions[0] has no cohort.json listed with its digest"
    if case in ("version: a folder holding an unbound report",
                "version: a folder of a version not listed"):
        path = (f"results/{VERSION}/{_run_id(BASE_LAST)}/report.json"
                if case.endswith("unbound report") else "results/other/samples.json")
        record["files"].append({"path": path, "size": 1, "sha256": "0" * 64})
        record["files"].sort(key=lambda member: member["path"])
        index = next(i for i, m in enumerate(record["files"]) if m["path"] == path)
        return record, f"files[{index}] belongs to no listed version or report"
    raise AssertionError(case)


CONTRADICTIONS = [
    "workspace: a lineage", "workspace: results", "workspace: a results/ member",
    "results null, a results/ member listed",
    "uncarried: a gap in the lineage", "uncarried: a link to a digest the parent does not list",
    "uncarried: a link with no digest",
    "uncarried: a generation twice", "uncarried: a file twice in a generation",
    "beyond: a generation the package carries", "uncarried: a junction elsewhere",
    "uncarried: a junction digest the parent does not list",
    "carried: a lineage no run meets", "beyond: two runs name a parent not carried",
    "beyond: the model names a file of a carried run the package does not hold",
    "report: none", "report: of a version not listed", "report: twice", "version: twice",
    "version: no report measured on it", "report: a run id not named for its checkpoint",
    "report: for a checkpoint the package does not carry",
    "report: its report.json not the one listed", "report: no report.json", "output: two",
    "output: none", "version: its cohort.json not the one listed",
    "version: a folder holding an unbound report", "version: a folder of a version not listed",
]


@pytest.mark.parametrize("case", CONTRADICTIONS)
def test_each_cross_check_of_the_lineage_and_results_refuses_by_its_place(case):
    """I.1.5 and I.8: each refused as "its record contradicts itself (<place>)", the
    place key names and list indexes only: no run, label, run id or digest of the
    record is said."""
    record, place = _contradiction(case)
    refused = _refused(_data(record))
    _placed(refused, CONTRADICTS, place)
    for value in (ROOT, BASE, CHILD, VERSION, "other", _run_id(CHOSEN), CHOSEN[:12],
                  BASE_LAST[:12], ROOT_LAST[:12], "demo"):
        assert value not in refused.words, value


def test_unticked_keeps_every_test_result_out_whatever_the_files_hold():
    """I.7.2, item 3: the allow-list is one for every record, and cross-check 8 closes
    it per record, so no record whose ``results`` is null reads as carrying any file of
    the registry's layout."""
    with_results = _record(_model(results=True))
    for member in _files_of(with_results, "results/"):
        record = _record(_model())
        record["files"].append(member)
        record["files"].sort(key=lambda m: m["path"])
        _placed(_refused(_data(record)), CONTRADICTS)


# --- I.1.6: the registry's names, restated -------------------------------------
def test_the_registry_names_restated_here_are_the_registry_s():
    """`src.kg` may not import `src.evaluation` (the layers contract), so these are
    restated, each pinned equal to its source."""
    from src.evaluation import cohort_registry as cr

    assert pf.VERSION_MANIFEST_FILE == cr.VERSION_MANIFEST
    assert pf.VERSION_FILES == (cr.VERSION_MANIFEST, cr.VERSION_SAMPLES, cr.VERSION_PAIRS,
                                cr.VERSION_SPLIT_MANIFEST, cr.VERSION_TASK_FIXTURE,
                                cr.VERSION_TASK_FIXTURE_SAMPLES)
    assert pf.REPORT_FILE == cr.REPORT_FILE
    assert pf.OUTPUT_FILES == (cr.RANKS_FILE, cr.SCORES_FILE)
    assert pf.RESULT_KINDS == cr.VERSION_KINDS
    assert pf.RUN_ID_PATTERN.pattern == cr.RUN_ID_PATTERN.pattern
    assert pf.TOPS == ("workspace", "runs", "sources", "results")


# =============================================================================
# The lineage alone: the export's --lineage (I.2.4)
# =============================================================================
def test_a_lineage_is_one_compact_text_that_reads_back():
    text = pf.encode_lineage(LINEAGE)

    assert pf.parse_lineage(text.encode("ascii")) == LINEAGE
    assert text.isascii() and ", " not in text and ": " not in text and "\n" not in text
    assert json.loads(text) == [pf._generation_record(g) for g in LINEAGE]
    assert pf.encode_lineage(()) == "[]" and pf.parse_lineage(b"[]") == ()


def test_the_largest_lineage_of_plain_names_stays_one_argument():
    """I.2.4: 32 generations of 16 files each, with the names a run has, stay under
    100 kB, below Linux's 128 kB for one argument."""
    lineage = []
    for n in range(pf.LINEAGE_MAX):
        files = tuple((f"model-{k:02d}-0.{k:04d}.pt", f"{n:02x}{k:02x}" * 16)
                      for k in range(pf.LINEAGE_FILES_MAX))
        parent = (lineage[-1].run, lineage[-1].checkpoints[0][1]) if lineage else (None, None)
        lineage.append(Generation("gatv2", f"20261101-0{n:05d}_disease_ab12cd", "disease",
                                  "finetune", "branch", f"20261101-0{n:05d}_disease_ab12cd",
                                  "f" * 64, *parent, 40, files))
    text = pf.encode_lineage(lineage)
    assert pf.parse_lineage(text.encode()) == tuple(lineage)
    assert len(text) < 100_000, len(text)


@pytest.mark.parametrize("data,words,place", [
    (b"[", NOT_PLAIN, None), (b'[{"run": 1, "run": 2}]', KEY_TWICE, None),
    (b"{}", SHAPE, "lineage is not a list"),
    (None, SHAPE, "lineage holds more than 32 generations"),
    (b"gap", CONTRADICTS, "lineage[1] does not follow lineage[0]"),
])
def test_a_lineage_given_is_read_by_the_record_s_rules(data, words, place):
    if data is None:
        data = json.dumps([pf._generation_record(LINEAGE[0])] * 33).encode()
    elif data == b"gap":
        data = json.dumps([pf._generation_record(LINEAGE[0]),
                           pf._generation_record(replace(LINEAGE[1], parent_run=BASE))]).encode()
    with pytest.raises(PackageRefused) as caught:
        pf.parse_lineage(data)
    if place is None:
        assert (caught.value.state, caught.value.words) == ("unreadable", words)
    else:
        _placed(caught.value, words, place)


def test_a_lineage_the_reader_would_refuse_is_never_given():
    with pytest.raises(PackageRefused):
        pf.encode_lineage((LINEAGE[1], LINEAGE[0]))  # not base first: a gap
    with pytest.raises(ValueError):
        pf.encode_lineage((replace(LINEAGE[0], carried=True),))  # the import record's only
    with pytest.raises(ValueError, match="would not read back"):
        pf.encode_lineage([replace(LINEAGE[0], checkpoints=list(LINEAGE[0].checkpoints))])


# =============================================================================
# One member, read and hashed, writing nothing (I.3.2)
# =============================================================================
SHOWN = "workspace/kg.json"


def _tree(folder: Path) -> dict:
    return {str(path.relative_to(folder)): (path.stat().st_size, path.stat().st_mtime_ns)
            for path in sorted(folder.rglob("*"))}


def test_a_member_is_read_and_hashed_and_nothing_is_written(member, tmp_path, monkeypatch):
    within, source, data = member
    before = _tree(tmp_path)
    told = []

    def never(*args, **kwargs):
        raise AssertionError("check_member wrote")

    monkeypatch.setattr(pf, "publish_chunks", never)
    with count_opens() as opens:
        assert pf.check_member(source, within=within, size=len(data), sha256=_sha(data),
                               shown=SHOWN, advance=told.append, chunk=4096) is None

    assert told == [4096, 4096, len(data) - 8192]
    assert _tree(tmp_path) == before
    assert opens.counts == {os.path.realpath(source): 1}, opens.counts


@pytest.mark.parametrize("case,check", [
    ("another digest at the size", "its checksum (SHA-256) differs"),
    ("larger than listed", LARGER), ("smaller than listed", SMALLER),
    ("grows while read", LARGER)])
def test_a_member_read_that_is_not_the_one_listed_names_its_path_and_the_check(
        member, case, check):
    within, source, data = member
    size, advance, told = len(data), None, []
    if case == "another digest at the size":
        source.write_bytes(b"x" * len(data))
    elif case == "larger than listed":
        size -= 1
    elif case == "smaller than listed":
        size += 1

    def grow(n):
        told.append(n)
        with open(source, "ab") as handle:
            handle.write(b"x" * 4096)

    if case == "grows while read":
        advance = grow
    with pytest.raises(PackageRefused) as caught:
        pf.check_member(source, within=within, size=size, sha256=_sha(data), shown=SHOWN,
                        advance=advance, chunk=1024)
    assert (caught.value.state, caught.value.words) == ("differs", DIFFERS(SHOWN, check))
    assert sum(told) <= len(data)  # never read to the end of a member that keeps growing


@pytest.mark.parametrize("call", ["check_member", "copy_member"])
def test_a_member_far_larger_than_listed_is_read_one_byte_past_its_size(
        member, tmp_path, monkeypatch, call):
    """The piece generator asks for no more than the listed size and one byte, whatever
    its chunk: a member of 11 kB listed as 10 bytes is read to 11 bytes, never whole."""
    within, source, data = member
    reads = _count_reads(monkeypatch)
    with pytest.raises(PackageRefused) as caught:
        if call == "check_member":
            pf.check_member(source, within=within, size=10, sha256=_sha(data[:10]), shown=SHOWN)
        else:
            pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=10,
                           sha256=_sha(data[:10]))
    assert caught.value.words == DIFFERS(SHOWN, LARGER)
    assert [handle.got for handle in reads] == [11]


def test_check_and_copy_refuse_the_same_member_in_the_same_words(member, tmp_path):
    """One piece generator and one opener (I.3.2): the pass and the copy after it can
    only agree."""
    within, source, data = member
    source.write_bytes(b"x" * len(data))
    refusals = []
    for call in (lambda: pf.check_member(source, within=within, size=len(data),
                                         sha256=_sha(data), shown=SHOWN),
                 lambda: pf.copy_member(source, tmp_path / "out" / "kg.json", within=within,
                                        size=len(data), sha256=_sha(data))):
        with pytest.raises(PackageRefused) as caught:
            call()
        refusals.append((caught.value.state, caught.value.words, str(caught.value.__cause__)))
    assert refusals[0] == refusals[1] == (
        "differs", DIFFERS(SHOWN), "its digest is not the one listed")


@pytest.mark.parametrize("kind", ["a link", "a linked folder out of the package", "a fifo",
                                  "a socket", "a directory"])
def test_a_member_read_that_is_not_a_file_is_refused_by_its_path_without_blocking(
        member, tmp_path, kind):
    within, source, data = member
    held = None
    if kind == "a link":
        (source.parent / "real.json").write_bytes(data)
        source.unlink()
        source.symlink_to(source.parent / "real.json")
        words = LINK(SHOWN)
    elif kind == "a linked folder out of the package":
        source.parent.rename(tmp_path / "outside")
        source.parent.symlink_to(tmp_path / "outside", target_is_directory=True)
        words = LINK(SHOWN)
    else:
        source.unlink()
        if kind == "a fifo":
            os.mkfifo(source)
        elif kind == "a socket":
            held = _bound_socket(source)
        else:
            source.mkdir()
        words = NOT_A_FILE(SHOWN)
    with pytest.raises(PackageRefused) as caught:
        _blocks_not(lambda: pf.check_member(source, within=within, size=len(data),
                                            sha256=_sha(data), shown=SHOWN))
    assert (caught.value.state, caught.value.words) == ("unreadable", words)
    if held is not None:
        held.close()


def test_a_link_inside_the_package_in_a_middle_part_is_followed_and_the_bytes_decide(
        tmp_path):
    """What the opener refuses, as its words say (review Q1-R3): a link as the last part
    or one leading outside. A link inside the package, as a middle part, is followed,
    and the bytes read through it are held to the listed size and digest. The scan, run
    first, refuses every link, naming the deepest listed prefix."""
    _, files = _package(tmp_path / "pkg")
    root = (tmp_path / "pkg").resolve()
    run = root / "runs" / "gatv2" / CHILD
    run.rename(run.parent / "moved")
    run.symlink_to(run.parent / "moved", target_is_directory=True)
    path = f"runs/gatv2/{CHILD}/checkpoints/last.pt"
    data = files[path]

    assert pf.scan_package(root).problem == LINK(f"runs/gatv2/{CHILD}")
    pf.check_member(root / path, within=root, size=len(data), sha256=_sha(data), shown=path)

    (run.parent / "moved" / "checkpoints" / "last.pt").write_bytes(b"x" * len(data))
    with pytest.raises(PackageRefused) as read:
        pf.check_member(root / path, within=root, size=len(data), sha256=_sha(data),
                        shown=path)
    with pytest.raises(PackageRefused) as copied:
        pf.copy_member(root / path, tmp_path / "out.pt", within=root, size=len(data),
                       sha256=_sha(data))
    assert (read.value.state, read.value.words) == (copied.value.state, copied.value.words) \
        == ("differs", DIFFERS(path))
    assert not (tmp_path / "out.pt").exists()


def test_a_member_read_that_is_missing_is_the_os_error_it_is(member):
    within, source, data = member
    source.unlink()
    with pytest.raises(FileNotFoundError):
        pf.check_member(source, within=within, size=len(data), sha256=_sha(data), shown=SHOWN)


def test_a_cancel_during_the_read_stops_it(member):
    within, source, data = member

    def cancel(_n):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        pf.check_member(source, within=within, size=len(data), sha256=_sha(data), shown=SHOWN,
                        advance=cancel, chunk=1024)


def test_a_copy_names_the_path_it_is_given(member, tmp_path):
    within, source, data = member
    source.write_bytes(b"x" * len(data))
    with pytest.raises(PackageRefused) as caught:
        pf.copy_member(source, tmp_path / "out" / "kg.json", within=within, size=len(data),
                       sha256=_sha(data), shown="runs/gatv2/r/checkpoints/last.pt")
    assert caught.value.words == DIFFERS("runs/gatv2/r/checkpoints/last.pt")
    assert os.listdir(tmp_path / "out") == []


def test_a_copy_outside_its_folder_names_its_file(tmp_path):
    """A source whose path does not lie lexically below `within` (an export's copy from
    a folder given another way) is named by its file name, never a path outside."""
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "kg.json").write_bytes(b"x")
    (tmp_path / "out").mkdir()
    within = (tmp_path / "real").resolve()
    (tmp_path / "alias").symlink_to(within, target_is_directory=True)
    with pytest.raises(PackageRefused) as caught:
        pf.copy_member(tmp_path / "alias" / "kg.json", tmp_path / "out" / "kg.json",
                       within=within, size=2, sha256=None)
    assert caught.value.words == DIFFERS("kg.json", SMALLER)


# =============================================================================
# The import record keeps every generation (I.1.7)
# =============================================================================
def _generations(manifest: Manifest) -> list:
    return [(g["run"], g["carried"]) for g in pf.import_lineage(manifest)]


@pytest.mark.parametrize("ancestors,beyond,expected", [
    (True, False, [(BASE, True), (CHILD, True)]),
    (True, True, [(ROOT, False), (BASE, True), (CHILD, True)]),
    (False, False, [(ROOT, False), (BASE, False), (CHILD, True)]),
])
def test_the_import_record_keeps_every_generation_carried_or_not(tmp_path, ancestors, beyond,
                                                                 expected):
    manifest = _model(ancestors=ancestors, beyond=beyond)
    lineage = pf.import_lineage(manifest)

    assert [(g["run"], g["carried"]) for g in lineage] == expected
    child = lineage[-1]
    assert child == {
        "layout": "gatv2", "run": CHILD, "task": "disease", "stage": "finetune",
        "operation": "branch", "family_id": "family-2",
        "dataset_fingerprint": manifest.fingerprint, "parent_run": BASE,
        "parent_sha256": BASE_LAST, "files": 2, "carried": True,
        # The model's file first: the file on the chain.
        "checkpoints": [{"file": "model-03-0.4120.pt", "sha256": CHOSEN},
                        {"file": "last.pt", "sha256": manifest.runs[-1].checkpoints[0].sha256}]}
    for generation, stated in zip(lineage, manifest.lineage, strict=False):
        assert generation == {**pf._generation_record(stated), "carried": False}
    record = _import_record()
    record["lineage"] = lineage
    _write_import_record(tmp_path, record)
    assert pf.read_import_records(tmp_path)[0]["lineage"] == lineage


def test_a_workspace_package_s_import_record_has_no_lineage():
    files = _files(contents="workspace", fixture=False, build=False, sources=False)
    assert pf.import_lineage(_manifest(files, contents="workspace", fixture=False)) == []


def test_a_carried_generation_starts_with_the_files_the_run_under_it_names(tmp_path):
    """I.1.2's order, so each link survives the cap of 16: the file on the chain, the
    other files the run under it names, ``last.pt``, then the rest by name; `files`
    keeps the count of all."""
    manifest = _model()
    base, child = manifest.runs
    extra = tuple(CheckpointEntry(f"model-{n:02d}-0.1000.pt", f"{n:064x}", "base", None,
                                  "new", "family-1", None, None) for n in range(20, 0, -1))
    named = CheckpointEntry("model-99-0.0001.pt", "e" * 64, "base", None, "new", "family-1",
                            None, None)
    base = replace(base, checkpoints=(*extra, named, *base.checkpoints))
    child = replace(child, checkpoints=(child.checkpoints[0], replace(
        child.checkpoints[1], parent_sha256=named.sha256)))
    manifest = replace(manifest, runs=(base, child),
                       model=(*manifest.model[:3], child.checkpoints[1].sha256))

    generation = pf.import_lineage(manifest)[0]

    assert generation["files"] == 22
    assert [c["file"] for c in generation["checkpoints"]] == [
        "model-99-0.0001.pt", "last.pt",
        *[f"model-{n:02d}-0.1000.pt" for n in range(1, 15)]]
    assert len(generation["checkpoints"]) == pf.LINEAGE_FILES_MAX


def test_last_pt_comes_after_the_files_named_and_before_the_rest_whatever_their_names():
    """I.1.2's order where no run under it names ``last.pt``: the file on the chain,
    then ``last.pt``, then the rest by name, though the rest sort before it (review
    Q1-R2: the one order test had ``last.pt`` named by the child, and the rest sorting
    after it, so dropping the rule passed)."""
    manifest = _model()
    base, child = manifest.runs
    best, epoch = (CheckpointEntry(name, _sha(name.encode()), "base", None, "new", "family-1",
                                   None, None) for name in ("best.pt", "epoch-02.pt"))
    base = replace(base, checkpoints=(best, epoch, *base.checkpoints))
    child = replace(child, checkpoints=(
        *(replace(entry, parent_sha256=epoch.sha256) for entry in child.checkpoints),
        CheckpointEntry("best.pt", "d" * 64, "finetune", "disease", "branch", "family-2", BASE,
                        epoch.sha256)))
    manifest = replace(manifest, runs=(base, child))

    lineage = pf.import_lineage(manifest)

    assert [[c["file"] for c in generation["checkpoints"]] for generation in lineage] == [
        ["epoch-02.pt", "last.pt", "best.pt"], ["model-03-0.4120.pt", "last.pt", "best.pt"]]
    record = _import_record()
    record["lineage"] = lineage
    pf.encode_import_record(record)


def test_the_import_record_keeps_the_nearest_32_generations():
    """32 generations the package states, then the model's run: the farthest goes."""
    gens = [_generation(f"20261101-0000{n:02d}_base_000000",
                        checkpoints=((f"model-{n:02d}.pt", f"{n:064x}"),)) for n in range(31)]
    gens = [replace(g, parent_run=gens[n - 1].run, parent_sha256=gens[n - 1].checkpoints[0][1])
            if n else g for n, g in enumerate(gens)]
    gens.append(replace(LINEAGE[1], parent_run=gens[-1].run,
                        parent_sha256=gens[-1].checkpoints[0][1]))
    manifest = replace(_model(ancestors=False), lineage=tuple(gens))
    pf.parse_manifest(pf.encode_manifest(manifest))

    lineage = pf.import_lineage(manifest)

    assert len(lineage) == pf.LINEAGE_MAX
    assert [g["run"] for g in lineage] == [g.run for g in gens[1:]] + [CHILD]
    record = _import_record()
    record["lineage"] = lineage
    pf.encode_import_record(record)


def test_a_lineage_the_model_s_chain_does_not_meet_is_not_kept():
    """A carried run off the model's chain meets the package's lineage (the record's
    junction holds): the model's own chain ends at its carried base, so only that chain
    is the model's."""
    manifest = _model()
    other = RunEntry("gatv2", "20261127-080000_disease_aa11bb", "ancestor", (
        CheckpointEntry("last.pt", "a" * 64, "finetune", "disease", "branch", "family-3",
                        ROOT, ROOT_LAST),))
    files = {member.path: member for member in manifest.members}
    path = f"runs/gatv2/{other.name}/checkpoints/last.pt"
    files[path] = Member(path, 1, "a" * 64)
    manifest = replace(manifest, runs=(*manifest.runs, other), lineage=LINEAGE[:1],
                       members=tuple(files[p] for p in sorted(files)))
    pf.parse_manifest(pf.encode_manifest(manifest))
    assert _generations(manifest) == [(BASE, True), (CHILD, True)]


def test_a_chain_that_returns_to_a_run_already_on_it_stops():
    manifest = _model()
    base, child = manifest.runs
    looped = replace(base, checkpoints=(replace(
        base.checkpoints[0], parent_run=CHILD, parent_sha256=child.checkpoints[0].sha256),))
    manifest = replace(manifest, runs=(looped, child))
    lineage = pf.import_lineage(manifest)
    assert [(g["run"], g["carried"]) for g in lineage] == [(BASE, True), (CHILD, True)]
    record = _import_record()
    record["lineage"] = lineage
    pf.encode_import_record(record)


def test_a_lineage_the_chain_meets_by_name_alone_is_not_kept():
    """The package's lineage is kept only when the chain meets ``lineage[-1]`` by its
    run and one of its digests. A record the cross-checks pass can meet it by name
    alone: the model's chain turns back on itself at a run whose parent shares its name
    with a generation of another layout, and another carried run is the junction. Kept
    by its name, the import record's lineage would not follow itself."""
    manifest = _model()
    base, child = manifest.runs
    looped = replace(base, checkpoints=(replace(
        base.checkpoints[0], parent_run=CHILD, parent_sha256=child.checkpoints[0].sha256),))
    stated = replace(_generation(CHILD, checkpoints=(("last.pt", "c" * 64),)), layout="sage")
    junction = RunEntry("gatv2", "20261127-080000_disease_aa11bb", "ancestor", (
        CheckpointEntry("last.pt", "a" * 64, "finetune", "disease", "branch", "family-3",
                        CHILD, "c" * 64),))
    files = {member.path: member for member in manifest.members}
    path = f"runs/gatv2/{junction.name}/checkpoints/last.pt"
    files[path] = Member(path, 1, "a" * 64)
    manifest = replace(manifest, runs=(looped, child, junction), lineage=(stated,),
                       members=tuple(files[p] for p in sorted(files)))
    assert pf.parse_manifest(pf.encode_manifest(manifest)) == manifest

    lineage = pf.import_lineage(manifest)

    assert [(g["run"], g["carried"]) for g in lineage] == [(BASE, True), (CHILD, True)]
    record = _import_record()
    record["lineage"] = lineage
    pf.encode_import_record(record)


@pytest.mark.parametrize("damage", ["no lineage", "a generation without carried",
                                    "carried as text", "carried null", "a gap",
                                    "33 generations"])
def test_an_import_record_whose_lineage_is_not_read_is_skipped_and_never_written(
        tmp_path, damage):
    _write_import_record(tmp_path, _import_record("package_import-good"))
    record = _import_record("package_import-bad")
    if damage == "no lineage":
        del record["lineage"]
    elif damage == "a generation without carried":
        del record["lineage"][0]["carried"]
    elif damage == "carried as text":
        record["lineage"][0]["carried"] = "true"
    elif damage == "carried null":  # required: every generation says whether it travelled
        record["lineage"][0]["carried"] = None
    elif damage == "a gap":
        record["lineage"][1]["parent_sha256"] = "0" * 64
    else:
        record["lineage"] = [dict(record["lineage"][0], run=f"20261101-0000{n:02d}_x_000000")
                             for n in range(33)]
    with pytest.raises(ValueError, match="would not read back"):
        pf.encode_import_record(record)
    bad = tmp_path / f"{pf.IMPORT_RECORD_PREFIX}package_import-bad.json"
    bad.write_bytes(json.dumps({"format": pf.IMPORT_RECORD_FORMAT, **record}).encode())
    assert [r["job_id"] for r in pf.read_import_records(tmp_path)] == ["package_import-good"]
