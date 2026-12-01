"""
No value a file holds takes the Datasets answer or the workspace list down
=========================================================================
Review fix R12S-R3-N2 (2026-12-01), the class made structural. Four review
rounds each found one more reader on the Datasets answer or GET /workspaces
that carried a value it read from a file into its answer without the one rule
for such a value (`src.config.plain_data`): a lone surrogate (JSON's
``\\ud800``, as a hand edit leaves it) that no answer can encode, one file at a
time (a receipt, a job record, the dataset record, the build record, then the
split manifest, the cohort version manifest and a workspace folder's name).

This test does not list the readers. For one demo world (a workspace, its
cohort registry, its source store and its data jobs' records) it opens the
Datasets page through the page's own listeners (the opening, a row chosen,
the Sources view for every role, the build view) and asks GET /workspaces,
records **every file whose JSON those answers parse** (by the parser's input,
not by a list of names), and then, one file and one string at a time, plants a
lone surrogate in **every string value and every key** of each, the file's
other bytes untouched and every digest that binds it rebound (wherever
another file of the world records the old digest, it records the new one), so
each reader reaches the planted value itself. For every such case:

- every output of every listener encodes as Gradio encodes an answer
  (`ORJSONResponse`), the page's state included (Gradio keeps state on the
  server, but every later drawing reads it, so a value there that no answer can
  carry is one drawing away from failing), and GET /workspaces answers 200 as
  FastAPI encodes it;
- the one rule refused the planted place: a `NotPlainData` naming its path (a
  key's mapping, for a key), so the reader that parsed the file held all of it
  to the rule, first, whether or not it shows the value;
- the answer is not the one the unchanged world gives (digests rebound and the
  clock aside): the file reads as unverifiable or not usable;
- and no repaired form of the character (an escape, a replacement character)
  is shown in its place.

Plus a workspace folder whose name is not UTF-8: listed, named with backslash
escapes (BACKLOG 66's rule for a listed name), not trainable, never read and
never resolved. A new reader of a new file on these answers is in the walk the
day it parses the file.

**Its run time** (the R12 recheck's R12S-R4-N1, 2026-12-01): every case copies
the world back and opens the page and GET /workspaces again, so on a 4-CPU
container the test takes about 40 s on its own with coverage off (``--no-cov``)
and about 100-120 s under the repository's default options, whose ``--cov=src``
the full suite runs with (measured alone: 117 s, and 99 s for the call at a load
of 4). It is kept whole on purpose: its worth is that it plants in every value
and key of every file the answers parse, which no sample of them would keep.

Module: tests/unit/test_answers_hold_plain_data.py
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from json.decoder import scanstring
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

gr = pytest.importorskip("gradio")

FIXTURE_SOURCES = Path(__file__).resolve().parents[1] / "fixtures" / "sources"
SOURCES_JOB = "sources-20261129-074500-abcdef"
BUILD_JOB = "build-20261129-075200-ab12cd"
#: The character planted: JSON's escape of a lone surrogate, as a hand edit leaves it.
PLANT = "\\ud800"
#: An answer that shows the planted character repaired rather than refused.
REPAIRED = (b"\\\\ud800", "\ufffd".encode())
#: The answers' one clock: a version's kept files' check time (`kept_contents`).
STAMP = re.compile(rb"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")


# --------------------------------------------------------------------------- the world
def _build(target: Path, live: Path) -> None:
    """A demo workspace and its cohort registry (`build_registered_cohort`), the four
    synthetic source files kept in a source store with their receipts, and a sources job
    and a build job that failed, each with its record and progress file, written as the
    runner writes them, naming the paths the world has once it is copied to `live`."""
    import src.api.services.training_manager as tm
    from src.kg import source_store
    from src.utils.job_progress import JobProgress, progress_file
    from tests.fixtures.registered_cohort import build_registered_cohort

    cohort = build_registered_cohort(target / "cohort")
    root = target / "root"
    root.mkdir()
    shutil.copytree(cohort.data_dir, root / "demo")
    shutil.move(str(cohort.registry), str(target / "registry"))
    shutil.rmtree(target / "cohort")
    sources = target / "sources"
    sources.mkdir()
    for role, name, version in (("hpo", "hp.obo", "2026-09-01"),
                                ("mondo", "mondo.obo", "2026-11-03"),
                                ("phenotype_hpoa", "phenotype.hpoa", "2026-09-02"),
                                ("genes_to_phenotype", "genes_to_phenotype.txt", None)):
        data = (FIXTURE_SOURCES / name).read_bytes()
        staged = sources / f".stage-{role}"
        staged.write_bytes(data)
        source_store.publish(sources, role, staged, source_store.Receipt(
            role=role, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data),
            filename=source_store.canonical_name(role, "obo" if role in ("hpo", "mondo") else None),
            declared_version=version, verification="buildable", method="download",
            locator="https://mirror.example.org/x", resolved=("https://mirror.example.org/x",),
            counts={"rows": 12}, acquired_at="2026-11-29T07:44:00Z", job_id=SOURCES_JOB))
    jobs = target / "jobs"
    jobs.mkdir()
    inputs = {SOURCES_JOB: {"items": [{"role": "mondo", "method": "download"}]},
              BUILD_JOB: {"workspaces_root": str(live / "root"), "sources_dir": str(live / "sources"),
                          "form": {"name": "next", "sources": {}}}}
    for job_id, kind in ((SOURCES_JOB, "sources"), (BUILD_JOB, "build")):
        (jobs / f"{job_id}.json").write_text(json.dumps({
            "format": tm.RECORD_FORMAT, "job_id": job_id, "kind": kind, "resource": tm.DATA,
            "status": "failed", "owner_pid": 1, "owner_identity": None, "pid": None,
            "started": "2026-11-29T07:15:05Z", "ended": "2026-11-29T07:16:05Z", "exit_code": 1,
            "error_message": "Process exited with code 1", "inputs": inputs[job_id],
            "owned_paths": []}, indent=2), encoding="utf-8")
        JobProgress(progress_file(jobs, job_id)).item("mondo", "format_ok",
                                                      reason="Received 1 kB.")
    (target / "intake").mkdir()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    base = tmp_path_factory.mktemp("answers")
    pristine, live = base / "pristine", base / "live"
    pristine.mkdir()
    _build(pristine, live)
    return pristine, live


def _reset(world) -> None:
    pristine, live = world
    shutil.rmtree(live, ignore_errors=True)
    shutil.copytree(pristine, live, copy_function=shutil.copy)


@pytest.fixture(scope="module")
def page():
    """The Datasets page built once, and the listeners one opening runs."""
    from src.webui.components import build_form as bf
    from src.webui.components import datasets_page as dsp
    from src.webui.components import sources_view as sv
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        dsp.create_datasets_page(ctx)
    fns = list(demo.fns.values())

    def one(name, module):
        found = [f for f in fns if f.name == name and f.fn.__module__ == module.__name__]
        assert len({f.fn for f in found}) == 1, (name, found)  # one function, chained anew
        return found[0]

    return {"refresh": one("_refresh", dsp), "select": one("_select", dsp),
            "sources": one("_redraw", sv), "build": one("_opening", bf)}


@pytest.fixture
def served(world, page, monkeypatch):
    """The world's settings in effect, the runner reading the world's job records, and
    `answer()`: every answer of one opening, encoded, and GET /workspaces."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from gradio.routes import ORJSONResponse

    from src.api.routes import lists
    from src.api.services.training_manager import training_manager
    from src.webui.components import build_form as bf
    from src.webui.components import datasets_page as dsp
    from src.webui.components import sources_view as sv
    from tests.fixtures.operator_access import operator_request

    _pristine, live = world
    for variable, path in (("SHEPHERD_WORKSPACES_ROOT", "root"), ("SHEPHERD_REGISTRY", "registry"),
                           ("SHEPHERD_SOURCES_DIR", "sources"), ("SHEPHERD_INTAKE_DIR", "intake"),
                           ("SHEPHERD_SETTINGS_FILE", "settings.json")):
        monkeypatch.setenv(variable, str(live / path))
    monkeypatch.setattr(training_manager, "_records", live / "jobs")
    monkeypatch.setattr(training_manager, "_last", {})
    request = operator_request(monkeypatch)
    access = {"allowed": True, "reason": None}
    app = FastAPI()
    app.include_router(lists.router)
    client = TestClient(app, raise_server_exceptions=True)

    class Row:
        _data: Dict[str, Any] = {}

    def answer() -> Tuple[List[str], bytes, Dict[str, Any]]:
        """(what failed to encode, the answers' bytes, the opening's data)."""
        failed, bodies, data = [], [], {"rows": []}
        steps = [("opening", lambda: page["refresh"].fn(None, None, dsp.WORKSPACES, None, None,
                                                         False, request))]
        try:
            opening = steps[0][1]()
            data = opening[0]
            bodies.append(ORJSONResponse({"data": opening}).body)
        except Exception as exc:  # noqa: BLE001 - every failure is the finding
            failed.append(f"opening: {type(exc).__name__}: {exc}"[:200])
        for row in data["rows"]:
            Row._data = {"key": row["name"]}
            steps.append((f"row {row['name']!r}", lambda: page["select"].fn(
                dsp.WORKSPACES, data, None, None, None, access, None, Row())))
        for role in (None, *sv.SOURCE_ROLES):
            steps.append((f"Sources {role}", lambda role=role: page["sources"].fn(
                sv.VIEW, role, {}, {}, access, None, None, None)))
        values = list(bf.values_of([None] * len(bf.FIELDS)).values())
        steps.append(("build", lambda: page["build"].fn(dsp.WORKSPACES, data, bf.JOB, None, None,
                                                         [], access, None, {}, *values)))
        for name, step in steps[1:]:
            try:
                bodies.append(ORJSONResponse({"data": step()}).body)
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{name}: {type(exc).__name__}: {exc}"[:200])
        try:
            listed = client.get("/workspaces")
            if listed.status_code != 200:
                failed.append(f"GET /workspaces: {listed.status_code}")
            bodies.append(listed.content)
        except Exception as exc:  # noqa: BLE001
            failed.append(f"GET /workspaces: {type(exc).__name__}: {exc}"[:200])
        return failed, b"\n".join(bodies), data

    return answer


# --------------------------------------------------------------------------- the walk
_SPACE = re.compile(r"[ \t\n\r]*")
_NUMBER = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][-+]?\d+)?")


def strings(text: str) -> List[Tuple[Tuple[Any, ...], str, int]]:
    """Every string of a JSON text: its path (keys and indices), whether it is a key or a
    value, and the index of its closing quote, where a planted character goes."""
    found: List[Tuple[Tuple[Any, ...], str, int]] = []

    def space(i: int) -> int:
        return _SPACE.match(text, i).end()

    def value(i: int, path: Tuple[Any, ...]) -> int:
        i = space(i)
        if text[i] == '"':
            end = scanstring(text, i + 1)[1]
            found.append((path, "value", end - 1))
            return end
        if text[i] in "{[":
            close, n = "}" if text[i] == "{" else "]", 0
            i = space(i + 1)
            while text[i] != close:
                if close == "}":
                    key, end = scanstring(text, i + 1)
                    found.append((path + (key,), "key", end - 1))
                    i = value(space(end) + 1, path + (key,))
                else:
                    i = value(i, path + (n,))
                    n += 1
                i = space(i)
                if text[i] == ",":
                    i = space(i + 1)
            return i + 1
        for literal in ("true", "false", "null"):
            if text.startswith(literal, i):
                return i + len(literal)
        return _NUMBER.match(text, i).end()

    value(0, ())
    return found


def test_the_string_walk_finds_every_key_and_value():
    text = '{"a": ["x", {"b\\"c": "y"}], "n": 1.5e3, "t": true, "e": {}, "z": []}'
    found = strings(text)
    assert [(p, k) for p, k, _ in found] == [
        (("a",), "key"), (("a", 0), "value"), (("a", 1, 'b"c'), "key"),
        (("a", 1, 'b"c'), "value"), (("n",), "key"), (("t",), "key"), (("e",), "key"),
        (("z",), "key")]
    assert all(text[at] == '"' for _p, _k, at in found)


def _rebind(live: Path, old: str, new: str) -> List[Tuple[str, str]]:
    """Wherever a file of the world records the old digest (in its bytes or its name), it
    records the new one, and so on for each file that changed: the planted file is reached
    by its readers, never refused for a digest."""
    pairs, queue = [], [(old, new)]
    while queue:
        old, new = queue.pop()
        pairs.append((old, new))
        for path in sorted(live.rglob("*"), reverse=True):
            if old in path.name:
                path.rename(path.with_name(path.name.replace(old, new)))
        for path in sorted(live.rglob("*.json")):
            data = path.read_bytes()
            if old.encode() in data:
                fresh = data.replace(old.encode(), new.encode())
                path.write_bytes(fresh)
                queue.append((hashlib.sha256(data).hexdigest(), hashlib.sha256(fresh).hexdigest()))
    return pairs


def _same(body: bytes, pairs: List[Tuple[str, str]]) -> bytes:
    """`body` with each rebound digest (whole or shortened) read as the old one, and the
    answers' clock read as one stamp, so it compares with the unchanged world's."""
    for old, new in pairs:
        for k in range(64, 7, -1):
            body = body.replace(new[:k].encode(), old[:k].encode())
    return STAMP.sub(b"<at>", body)


def test_no_value_a_file_holds_takes_the_datasets_answer_or_the_workspace_list_down(
        world, served, monkeypatch):
    from gradio.routes import ORJSONResponse

    from src.api.services import server_lists as sl
    from src.config import plain_data as rule

    _pristine, live = world

    # The unchanged world: every answer encodes, and the files its JSON is parsed from.
    _reset(world)
    parsed_texts = set()
    real_loads = json.loads

    def loads(text, *args, **kwargs):
        raw = text if isinstance(text, (bytes, bytearray)) else text.encode("utf-8", "surrogatepass")
        parsed_texts.add(hashlib.sha256(bytes(raw)).hexdigest())
        return real_loads(text, *args, **kwargs)

    monkeypatch.setattr(json, "loads", loads)
    failed, body, _data = served()
    monkeypatch.setattr(json, "loads", real_loads)
    assert failed == []
    baseline = _same(body, [])
    assert _same(served()[1], []) == baseline, "the answers hold a clock the comparison misses"
    parsed = sorted(path.relative_to(live) for path in live.rglob("*.json")
                    if hashlib.sha256(path.read_bytes()).hexdigest() in parsed_texts)
    # What the walk covers comes from the parser; that it reaches each part of the world is
    # the check that the hook still sees the readers.
    assert {path.parts[0] for path in parsed} == {"root", "registry", "sources", "jobs"}, parsed

    # A workspace folder whose name is not UTF-8, beside the demo workspace.
    shutil.copytree(live / "root" / "demo", live / "root" / os.fsdecode(b"demo\xff"))
    failed, body, data = served()
    assert failed == []
    odd = next(row for row in data["rows"] if row["name"] == "demo\\xff")
    assert odd["trainable"] is False and "folder name is not valid text" in odd["not_trainable"]
    assert next(row for row in data["rows"] if row["name"] == "demo")["trainable"] is True
    listed = {item["name"]: item for item in json.loads(body.rsplit(b"\n", 1)[1])["workspaces"]}
    assert listed["demo\\xff"]["trainable"] is False and listed["demo"]["trainable"] is True
    refused: Dict[str, str] = {}
    assert list(sl.resolve_workspaces(refused=refused)) == ["demo"]
    assert list(refused) == ["demo\\xff"] and "not valid text" in refused["demo\\xff"]
    ORJSONResponse(refused)
    with pytest.raises(sl.ServerListRefused, match="not valid text"):
        sl.resolve_workspace(os.fsdecode(b"demo\xff"))

    # Every string value and every key of every file parsed, one at a time.
    met: List[Tuple[Tuple[Any, ...], str]] = []
    real_init = rule.NotPlainData.__init__

    def init(self, name, steps, why):
        met.append((tuple(steps), why))
        real_init(self, name, steps, why)

    monkeypatch.setattr(rule.NotPlainData, "__init__", init)
    problems, cases = [], 0
    for relative in parsed:
        text = (world[0] / relative).read_text(encoding="utf-8")
        for path, kind, at in strings(text):
            cases += 1
            _reset(world)
            target = live / relative
            target.write_text(text[:at] + PLANT + text[at:], encoding="utf-8")
            pairs = _rebind(live, hashlib.sha256(text.encode()).hexdigest(),
                            hashlib.sha256(target.read_bytes()).hexdigest())
            met.clear()
            failed, body, _data = served()
            case = f"{relative} {'.'.join(map(str, path))} ({kind})"
            where = path if kind == "value" else path[:-1]
            if failed:
                problems.append(f"{case}: did not encode: {failed}")
            elif not any(steps == where and "lone surrogate" in why for steps, why in met):
                problems.append(f"{case}: the plain-data rule never met it ({met[:2]})")
            elif _same(body, pairs) == baseline:
                problems.append(f"{case}: read as if nothing were wrong")
            elif any(form in body for form in REPAIRED):
                problems.append(f"{case}: shown repaired")
    assert cases > 300, cases
    assert problems == [], f"{len(problems)} of {cases} cases:\n" + "\n".join(problems[:40])
