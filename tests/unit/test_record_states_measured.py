"""
Where a result was measured: the one shared read of the import mark (packages SPEC I.5).
========================================================================================
`record_states.measured_where` reads the mark a package import writes beside a
report (``imported.json``) from the store's one scan (`StoreScan.imported`,
`imported_unread`), for the report bytes the caller read; `measured_of` joins
every read of one result; `contest_states` carries it by run id (``measured``)
to every surface that shows a record. Pinned here, on reports kept by the
store's own writers and marks written by `report_store.write_imported`:

- a run with no mark was measured ``here``; one whose mark names its bytes on
  ``another_server``, with the package, the time and the revision;
- everything else is ``cannot_be_verified``, never ``here`` (skill §6): a mark
  that cannot be read or names other bytes, a store that could not be scanned,
  a run the scan read no report in, bytes other than the scan read;
- a result that names no run predates packages, which carry results by run
  id: ``here``, whatever the store (lane Q5, 2026-12-02), for a record too
  (`record_measured`);
- reads of one result that differ, or none, cannot be verified;
- `contest_states`' ``measured``: every run the scan grouped under the key,
  and each record's run for the bytes the record names.

Module: tests/unit/test_record_states_measured.py
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("fastapi")  # record_states' callers read through the API's views

from tests.fixtures.model_records import keep, report_for, version_block  # noqa: E402

LABEL = "mygene2-2026-10"
CHECKPOINT = "c" * 64
PACKAGE = "demo-disease-20261202"
WHEN = datetime(2026, 12, 2, 8, 10, tzinfo=timezone.utc)
HERE = {"where": "here", "package": None, "imported_at": None, "revision": None}
UNVERIFIED = {"where": "cannot_be_verified", "package": None, "imported_at": None,
              "revision": None}
ELSEWHERE = {"where": "another_server", "package": PACKAGE,
             "imported_at": "2026-12-02T08:10:00Z", "revision": "ab" * 20}


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _metrics(mrr):
    from tests.unit.test_evaluation_sidecar import DISEASE_METRICS

    return {**DISEASE_METRICS, "pooled_mrr": mrr}


def _kept(registry: Path, mrr: float):
    """A report of `CHECKPOINT` kept in the store, and its record as a ledger
    names its run (``run_id``)."""
    path, record = keep(registry, report_for(CHECKPOINT, version_block(LABEL,
                                                                       "research_selection"),
                                             metrics=_metrics(mrr)))
    return path, {**record, "run_id": path.parent.name}


def _mark(report: Path, **overrides):
    """A package import's mark of the run holding `report`, for its bytes."""
    from src.evaluation.report_store import write_imported

    fields = dict(package=PACKAGE, manifest_sha256="9" * 64, report_sha256=_sha(report),
                  checkpoint_sha256=CHECKPOINT, revision="ab" * 20, at=WHEN)
    fields.update(overrides)
    return write_imported(report.parent, **fields)


def _store(report: Path):
    from src.api.services.record_states import read_report_store
    from tests.fixtures.report_store import version_of

    return read_report_store(version_of(report))


@pytest.fixture
def two_runs(tmp_path):
    """Two runs of one condition group, the first marked as imported."""
    registry = tmp_path / "registry"
    first, first_record = _kept(registry, 0.3)
    second, second_record = _kept(registry, 0.25)
    _mark(first)
    return registry, first, first_record, second, second_record


def test_a_run_without_a_mark_was_measured_here_and_a_marked_one_on_another_server(two_runs):
    from src.api.services.record_states import measured_where

    _registry, first, _, second, _ = two_runs
    store = _store(first)

    assert measured_where(store, first.parent.name, _sha(first)) == ELSEWHERE
    assert measured_where(store, second.parent.name, _sha(second)) == HERE


@pytest.mark.parametrize("how", ["not json", "other report bytes"])
def test_a_mark_that_cannot_be_read_or_names_other_bytes_cannot_be_verified(tmp_path, how):
    """Never "here": the scan lists the run in ``imported_unread``."""
    from src.api.services.record_states import measured_where
    from src.evaluation.report_store import IMPORTED_FILE

    first, _ = _kept(tmp_path / "registry", 0.3)
    if how == "not json":
        _mark(first)
        (first.parent / IMPORTED_FILE).write_bytes(b"{")
    else:
        _mark(first, report_sha256="f" * 64)

    assert measured_where(_store(first), first.parent.name, _sha(first)) == UNVERIFIED


def test_a_store_that_could_not_be_scanned_cannot_be_verified(two_runs, monkeypatch):
    """Every run of it, marked or not (`StoreRead.problem`)."""
    import src.evaluation.report_store as report_store
    from src.api.services.record_states import StoreRead, measured_where

    _registry, first, _, second, _ = two_runs

    def fails(version):
        raise OSError("unreadable")

    monkeypatch.setattr(report_store, "scan_report_store", fails)
    store = _store(first)
    assert store.scan is None and store.problem
    for report in (first, second):
        assert measured_where(store, report.parent.name, _sha(report)) == UNVERIFIED
    assert measured_where(StoreRead(None, "no cohort registry"), second.parent.name,
                          _sha(second)) == UNVERIFIED


def test_bytes_the_scan_did_not_read_there_cannot_be_verified(two_runs):
    """The mark is bound to the bytes the scan read: other bytes in the run
    than the caller's and a run whose report the scan did not read (none
    kept, or a link) are each ``cannot_be_verified``."""
    from src.api.services.record_states import measured_where
    from src.evaluation.report_store import IMPORTED_FILE
    from tests.fixtures.report_store import version_of

    _registry, first, _, second, _ = two_runs
    interrupted = version_of(first).directory / "reports" / (
        "20261016T120000Z-" + CHECKPOINT[:12] + "-0000000e")
    interrupted.mkdir()
    linked = version_of(first).directory / "reports" / (
        "20261016T120000Z-" + CHECKPOINT[:12] + "-0000000f")
    linked.mkdir()
    (linked / "report.json").symlink_to(second)
    _mark(linked / "report.json", report_sha256=_sha(second))
    assert (linked / IMPORTED_FILE).is_file()
    store = _store(first)

    assert measured_where(store, first.parent.name, "f" * 64) == UNVERIFIED
    assert measured_where(store, second.parent.name, "f" * 64) == UNVERIFIED
    assert measured_where(store, interrupted.name, None) == UNVERIFIED
    assert measured_where(store, linked.name, _sha(second)) == UNVERIFIED


def test_a_result_that_names_no_run_predates_packages_and_was_measured_here(two_runs):
    """A package carries test results only by their run ids (I.1.2,
    `RUN_ID_PATTERN`), so a result naming no run (a record merged before each
    run had its own record) was never imported: ``here``, whatever the store,
    one that could not be scanned included; one record's read
    (`record_measured`) says the same. A run id keeps every rule above."""
    from src.api.services.record_states import StoreRead, measured_where, record_measured

    _registry, first, _, _second, _ = two_runs
    store = _store(first)

    assert measured_where(store, None, None) == HERE
    assert measured_where(store, None, _sha(first)) == HERE
    assert measured_where(StoreRead(None, "no cohort registry"), None, "f" * 64) == HERE
    assert record_measured(None, None) == HERE
    assert record_measured({"measured": {first.parent.name: ELSEWHERE}}, None) == HERE
    assert record_measured({"measured": {first.parent.name: ELSEWHERE}},
                           first.parent.name) == ELSEWHERE
    assert record_measured({"measured": {}}, first.parent.name) == UNVERIFIED
    assert record_measured(None, first.parent.name) == UNVERIFIED
    assert measured_where(StoreRead(None, "no cohort registry"), first.parent.name,
                          _sha(first)) == UNVERIFIED


def test_reads_of_one_result_that_differ_or_none_cannot_be_verified():
    from src.api.services.record_states import measured_of

    assert measured_of([ELSEWHERE, dict(ELSEWHERE)]) == ELSEWHERE
    assert measured_of([HERE]) == HERE
    assert measured_of([HERE, ELSEWHERE]) == UNVERIFIED
    assert measured_of([ELSEWHERE, HERE]) == UNVERIFIED
    assert measured_of([ELSEWHERE, {**ELSEWHERE, "package": "other-package"}]) == UNVERIFIED
    assert measured_of([]) == UNVERIFIED


def _measured(records, registry, operator=True):
    from src.api.services.record_states import CohortVersions, contest_states, key_text
    from src.evaluation.sidecar import record_key

    found = contest_states(records, CohortVersions.listed({"SHEPHERD_REGISTRY": str(registry)}),
                           operator=operator)
    return found[key_text(record_key(records[0]))]["measured"]


@pytest.mark.parametrize("operator", [True, False])
def test_contest_states_carries_where_each_run_of_the_group_was_measured(two_runs, operator):
    """By run id: each run the scan grouped under the key, a run no given
    record names among them, the same on an open surface."""
    registry, first, first_record, second, _ = two_runs

    assert _measured([first_record], registry, operator) == {
        first.parent.name: ELSEWHERE, second.parent.name: HERE}


def test_a_records_run_is_read_for_the_bytes_the_record_names(two_runs):
    """A record naming other bytes than its run keeps now, and one naming a
    run the store no longer keeps, cannot be verified; the store's own read
    of that run is never shown for the record."""
    import shutil

    registry, first, first_record, second, second_record = two_runs
    other_bytes = {**second_record, "source_artifact_digest": "f" * 64}
    gone, gone_record = _kept(registry, 0.2)
    _mark(gone)
    shutil.rmtree(gone.parent)

    assert _measured([first_record, other_bytes, gone_record], registry) == {
        first.parent.name: ELSEWHERE, second.parent.name: UNVERIFIED,
        gone.parent.name: UNVERIFIED}
    assert _measured([first_record, second_record], registry) == {
        first.parent.name: ELSEWHERE, second.parent.name: HERE}


def test_a_version_the_registry_does_not_list_leaves_each_records_run_unverified(two_runs):
    """No registry is set: no store is scanned, so the record's run, marked
    or not, cannot be verified."""
    from src.api.services.record_states import CohortVersions, contest_states, key_text
    from src.evaluation.sidecar import record_key

    _registry, first, first_record, _second, _ = two_runs
    found = contest_states([first_record], CohortVersions([], {}))
    assert found[key_text(record_key(first_record))]["measured"] == {
        first.parent.name: UNVERIFIED}


def test_the_run_listing_says_where_each_run_was_measured_from_the_scan_it_reads(two_runs):
    """`server_lists._report_items` (the run listing ``GET /api/v1/cohorts``
    and the Test page share, I.5's table; lane Q5): each run's ``measured``
    from the one scan its group's description comes from, for the bytes its
    state read; a run that kept no report has neither (an interrupted run)."""
    from src.api.services import server_lists
    from src.config import server_settings as ss
    from tests.fixtures.report_store import version_of

    registry, first, _, second, _ = two_runs
    interrupted = version_of(first).directory / "reports" / (
        "20261016T120000Z-" + CHECKPOINT[:12] + "-0000000e")
    interrupted.mkdir()

    (version,) = server_lists.list_cohort_versions(
        environ={ss.ENV_REGISTRY: str(registry)},
        report_state=server_lists.stored_report_state).items
    runs = {item.run_id: item for item in version.reports}

    assert runs[first.parent.name].measured == ELSEWHERE
    assert runs[second.parent.name].measured == HERE
    assert runs[interrupted.name].contest is None and runs[interrupted.name].measured is None
