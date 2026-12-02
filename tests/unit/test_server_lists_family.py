"""The family view draws the generations a package import recorded, grey (packages SPEC I.4).

`server_lists.list_family` reads the workspace's import records once per view
(`package_format.read_import_records`: bounded, strict, an unreadable record
skipped) and indexes every generation's checkpoints by digest
(`recorded_generations`, the newest record winning a digest); `family_rows`
places a parent with one more state, ``recorded``, after the rules it keeps:

1. a parent listed here by its digest is ``listed`` (a run here always wins);
2. a run of its name here that cannot be read, or holds other bytes, is ▲
   ``unavailable`` as before;
3. a parent in another listed workspace is ``elsewhere`` as before;
4. **the index holds the parent's digest under the parent's run name:
   ``recorded``**, with its grey chain (`FamilyRow.lineage`, nearest first),
   followed by each generation's parent digest while the run name matches,
   stopping at a missing link, at a digest listed here, at 32 steps or at a
   cycle;
5. otherwise ``unavailable`` as before.

A grey generation is never an item: no listing, select or job input holds it.
A carried run deleted here later reads grey from the import record's
generation (``carried`` true), with the runs above it.

Module: tests/unit/test_server_lists_family.py
"""
from __future__ import annotations

import pytest

from src.api.services import server_lists as sl
from src.config import server_settings as ss

AT = "2026-12-02T08:10:00Z"
JOB = "package_import-20261202-081000-a0a0a0"


def _item(run, filename="last.pt", *, sha, parent=None, task="disease"):
    return sl.CheckpointItem(
        workspace="ws", architecture="gatv2", run=run, filename=filename, sha256=sha,
        size_bytes=1, checkpoint_kind="training_state", epoch=1, validation=None,
        dataset_fingerprint=None, trained_on_this_dataset=None, problem=None,
        record="model", learning_stage="base" if parent is None else "finetune",
        task=None if parent is None else task,
        operation="new" if parent is None else "finetune", family_id="fam-a",
        parent_sha256=parent[0] if parent else None, parent_run=parent[1] if parent else None,
        encoder="gatv2")


def _generation(run, sha, *, parent=None, carried=False, task=None):
    """A generation as an import record keeps it (I.1.7)."""
    return {"layout": "gatv2", "run": run, "task": task,
            "stage": "base" if parent is None else "finetune",
            "operation": "new" if parent is None else "finetune", "family_id": "fam-a",
            "dataset_fingerprint": None, "parent_run": parent[1] if parent else None,
            "parent_sha256": parent[0] if parent else None, "files": 1,
            "checkpoints": [{"file": "last.pt", "sha256": sha}], "carried": carried}


def _record(lineage, *, package="demo-disease-20261202", at=AT, job=JOB):
    """An import record (C.6, I.1.7) holding `lineage`, base first."""
    return {"job_id": job, "imported_at": at,
            "package": {"name": package, "manifest_sha256": "9" * 64,
                        "created_at": "2026-12-01T08:00:00Z", "revision": None},
            "workspace": "new", "fixture": "none", "runs": [], "sources": [],
            "lineage": lineage}


def _child(parent_sha="b" * 64, parent_run="base"):
    return _item("child", sha="c" * 64, parent=(parent_sha, parent_run))


def test_a_parent_an_import_recorded_is_drawn_grey_with_its_chain_nearest_first():
    """Rule 4: the child's parent is held under its run's name, so the row is
    ``recorded``, its chain the base and the grandbase, nearest first, each
    with the package and the import's time; no listed key, no workspace."""
    index = sl.recorded_generations([_record([
        _generation("grandbase", "g" * 64),
        _generation("base", "b" * 64, parent=("g" * 64, "grandbase"), task="disease")])])
    (row,) = sl.family_rows((_child(),), recorded=index)

    assert (row.parent_state, row.parent, row.parent_workspace, row.parent_problem) == (
        "recorded", None, None, None)
    assert [(g["run"], g["package"], g["imported_at"], g["carried"]) for g in row.lineage] == [
        ("base", "demo-disease-20261202", AT, False),
        ("grandbase", "demo-disease-20261202", AT, False)]
    # Without the index the same row reads as before: unavailable.
    assert sl.family_rows((_child(),))[0].parent_state == "unavailable"


def test_a_run_here_always_wins_over_what_an_import_recorded():
    """Rule 1: the parent listed here by its digest is lit; rule 2: a run of
    its name here holding other bytes stays ▲, whatever the index holds; rule
    3: a parent another listed workspace holds is ``elsewhere``; and one whose
    run there cannot be read stays ▲ (whether it is the parent cannot be
    said)."""
    index = sl.recorded_generations([_record([_generation("base", "b" * 64)])])
    lit = {r.item.run: r for r in sl.family_rows(
        (_child(), _item("base", sha="b" * 64)), recorded=index)}
    assert (lit["child"].parent_state, lit["child"].lineage) == ("listed", ())
    other = {r.item.run: r for r in sl.family_rows(
        (_child(), _item("base", sha="d" * 64)), recorded=index)}
    assert other["child"].parent_state == "unavailable"
    assert "no longer holds the parent's bytes" in other["child"].parent_problem
    assert other["child"].lineage == ()
    away = sl.family_rows((_child(),), recorded=index,
                          lookup=lambda run, sha256: ("found", "ws-b"))[0]
    assert (away.parent_state, away.parent_workspace, away.lineage) == ("elsewhere", "ws-b", ())
    unread = sl.family_rows((_child(),), recorded=index,
                            lookup=lambda run, sha256: ("unread", "ws-b"))[0]
    assert unread.parent_state == "unavailable" and unread.lineage == ()


def test_the_grey_chain_stops_at_a_missing_link_a_digest_here_a_cycle_and_32_steps():
    """Followed by each generation's parent digest while the run name
    matches: a digest held under another run name is no link; a parent
    listed here ends the chain (that run is lit); a cycle ends at the first
    generation seen again; at most `LINEAGE_MAX` (32) generations."""
    from src.kg.package_format import LINEAGE_MAX

    # The index holds the parent's digest under another run's name: no link.
    wrong = sl.recorded_generations([_record([_generation("other", "b" * 64)])])
    assert sl.family_rows((_child(),), recorded=wrong)[0].parent_state == "unavailable"
    # The grandbase is listed here: the chain stops before it.
    here = sl.recorded_generations([_record([
        _generation("grandbase", "g" * 64),
        _generation("base", "b" * 64, parent=("g" * 64, "grandbase"), task="disease")])])
    rows = {r.item.run: r for r in sl.family_rows(
        (_child(), _item("grandbase", sha="g" * 64)), recorded=here)}
    assert [g["run"] for g in rows["child"].lineage] == ["base"]
    # A cycle: base names loop, loop names base.
    cycle = sl.recorded_generations([
        _record([_generation("loop", "l" * 64, parent=("b" * 64, "base"))], job=JOB),
        _record([_generation("base", "b" * 64, parent=("l" * 64, "loop"))],
                job="package_import-20261202-081000-b1b1b1")])
    assert [g["run"] for g in sl.family_rows((_child(),), recorded=cycle)[0].lineage] == [
        "base", "loop"]
    # 40 generations recorded by two imports: the nearest 32 are drawn.
    lineage, parent = [], None
    for number in range(40):
        sha = f"{number:064x}"
        lineage.append(_generation(f"run-{number:02d}", sha, parent=parent))
        parent = (sha, f"run-{number:02d}")
    deep = sl.recorded_generations([
        _record(lineage[20:]), _record(lineage[:20], job="package_import-20261201-081000-b1b1b1")])
    child = _item("child", sha="c" * 64, parent=parent)
    drawn = sl.family_rows((child,), recorded=deep)[0].lineage
    assert len(drawn) == LINEAGE_MAX
    assert [g["run"] for g in drawn][:2] == ["run-39", "run-38"] and drawn[-1]["run"] == "run-08"


def test_the_newest_import_record_wins_a_digest():
    """`read_import_records` gives them newest first; the first to hold a
    digest keeps it."""
    newer = _record([_generation("base", "b" * 64, carried=True)], package="newer",
                    at="2026-12-02T09:00:00Z")
    older = _record([_generation("base", "b" * 64)], package="older",
                    job="package_import-20261201-081000-b1b1b1", at="2026-12-01T08:10:00Z")
    index = sl.recorded_generations([newer, older])
    assert (index["b" * 64]["package"], index["b" * 64]["carried"]) == ("newer", True)


# ---------------------------------------------------------------------------
# On disk, through `list_family`
# ---------------------------------------------------------------------------
BASE_RUN = "20261001-000000_base_aaaaaa"
CHILD_RUN = "20261002-000000_disease_bbbbbb"


@pytest.fixture
def bundles():
    """The bundle checkpoint writers of `test_task_first_selection` (torch)."""
    pytest.importorskip("torch")
    from tests.unit import test_task_first_selection as written

    assert written.BASE_RUN == BASE_RUN
    return written


def _write(workspace, record):
    from src.kg.package_format import IMPORT_RECORD_PREFIX, encode_import_record

    (workspace / f"{IMPORT_RECORD_PREFIX}{record['job_id']}.json").write_bytes(
        encode_import_record(record))


def test_a_carried_run_deleted_later_reads_grey_and_is_never_an_item(tmp_path, bundles):
    """A base and its disease child, imported (the import record keeps both,
    ``carried`` true); the base deleted here since: the child's parent reads
    ``recorded`` from the record's generation, with ``carried`` true, and the
    base is in no listing, select or job input (it is not an item). An
    import record that cannot be read is skipped, never an error."""
    import shutil

    from src.utils.fingerprint import file_sha256

    root = tmp_path / "root"
    base = bundles._put(root / "b", "gatv2", BASE_RUN, bundles._record_payload(), 100)
    base_sha = file_sha256(base)
    child = bundles._put(root / "b", "gatv2", CHILD_RUN, bundles._record_payload(
        "disease", parent={"sha256": base_sha, "run": BASE_RUN}), 200)
    _write(root / "b", _record([
        {**_generation(BASE_RUN, base_sha, carried=True), "family_id": BASE_RUN},
        {**_generation(CHILD_RUN, file_sha256(child), parent=(base_sha, BASE_RUN),
                       carried=True, task="disease"), "family_id": BASE_RUN}]))
    (root / "b" / "package-import-package_import-20261202-090000-c2c2c2.json").write_bytes(b"{")
    environ = {ss.ENV_WORKSPACES_ROOT: str(root)}
    lit = {row.item.run: row for row in sl.list_family("b", environ=environ).items}
    assert lit[CHILD_RUN].parent_state == "listed" and lit[CHILD_RUN].lineage == ()

    shutil.rmtree(root / "b" / "runs" / "gatv2" / BASE_RUN)
    listing = sl.list_checkpoints("b", environ=environ)
    rows = sl.list_family("b", listing=listing, environ=environ).items

    (row,) = rows
    assert row.item.run == CHILD_RUN
    assert (row.parent_state, row.parent, row.parent_problem) == ("recorded", None, None)
    assert [(g["run"], g["carried"], g["package"]) for g in row.lineage] == [
        (BASE_RUN, True, "demo-disease-20261202")]
    assert [item.run for item in listing.items] == [CHILD_RUN]
    assert all(item.run != BASE_RUN for item in sl.list_checkpoints("b", environ=environ).items)
