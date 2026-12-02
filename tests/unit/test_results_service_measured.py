"""
The results service says where each result was measured (packages SPEC I.5).
============================================================================
Each row of `src/api/services/results.py` gains ``measured`` and, measured on
another server, ``imported`` (package, time, revision), from the one shared
read of the import mark (`record_states.measured_where`, `measured_of`) over
each listed store keeping its report; the long form adds ``measured``,
``imported_package`` and ``imported_at``. Read on the export tests' world
(`test_results_export.world`: a run kept and registered, one kept only, one
registered from a store not listed, a historical merged record), with marks
written by `report_store.write_imported`:

- a run whose mark names its report: ``another_server``, with the mark's facts;
- a run with no mark: ``here``, ``imported`` null;
- a mark that cannot be read, a row no listed store keeps (a ledger record
  alone), and a run two listed stores say differently: ``cannot_be_verified``,
  never ``here``;
- a historical record names no run, so it predates packages: ``here`` (lane
  Q5, 2026-12-02);
- the three columns in CSV and JSON, by the one serializer.

Module: tests/unit/test_results_service_measured.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("fastapi")  # the one reader's views are the API's models

from tests.unit.test_results_export import _by_run, _query, world  # noqa: E402, F401

PACKAGE = "demo-disease-20261202"
WHEN = datetime(2026, 12, 2, 8, 10, tzinfo=timezone.utc)
IMPORTED = {"package": PACKAGE, "imported_at": "2026-12-02T08:10:00Z", "revision": "ab" * 20}


def _mark(report: Path, **overrides):
    from src.evaluation.report_store import write_imported

    report = Path(report)
    data = json.loads(report.read_bytes())
    fields = dict(package=PACKAGE, manifest_sha256="9" * 64,
                  report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
                  checkpoint_sha256=data["manifest"]["artifact_digests"]["checkpoint"],
                  revision="ab" * 20, at=WHEN)
    fields.update(overrides)
    return write_imported(report.parent, **fields)


def test_each_row_says_where_it_was_measured_never_merging_unknown_into_here(world):
    from src.api.services import results
    from src.evaluation.report_store import IMPORTED_FILE

    _mark(world["registered"])
    _mark(world["odd"])
    (world["odd"].parent / IMPORTED_FILE).write_bytes(b"{")
    found = _query(world)
    rows = _by_run(found)

    imported = rows[world["registered"].parent.name]
    assert (imported["measured"], imported["imported"]) == ("another_server", IMPORTED)
    assert (imported["report"], imported["registered"]) == ("kept", "registered")
    here = rows[world["second"].parent.name]
    assert (here["measured"], here["imported"]) == ("here", None)
    unread = rows[world["odd"].parent.name]
    assert (unread["measured"], unread["imported"]) == ("cannot_be_verified", None)
    # Its report is kept by no listed store: where it was measured cannot be
    # verified (the mark lives beside a report), never "here".
    ledger_only = rows[world["elsewhere"].parent.name]
    assert ledger_only["report"] == "report not available"
    assert (ledger_only["measured"], ledger_only["imported"]) == ("cannot_be_verified", None)
    # A historical record names no run: packages carry results by run id, so
    # it was never imported (lane Q5, 2026-12-02).
    (historical,) = [row for row in found if row["result"] == results.HISTORICAL]
    assert historical["run_id"] is None
    assert (historical["measured"], historical["imported"]) == ("here", None)


def test_a_run_two_listed_stores_say_differently_cannot_be_verified(world, tmp_path):
    """A copy of the registry listed beside it: one row with both stores.
    Marked in both alike, it reads as marked; marked in one only, the two
    reads differ and nothing is chosen between them."""
    from src.api.services import results

    copy = tmp_path / "registry-copy"
    shutil.copytree(world["registry"], copy)
    run = world["registered"].parent.name
    copied = copy / world["registered"].relative_to(world["registry"])
    _mark(world["registered"])

    def query():
        return _by_run(results.query(results.explicit_sources(
            workspaces_roots=[("a", world["root_a"]), ("b", world["root_b"])],
            registries=[("main", world["registry"]), ("copy", copy)])))[run]

    one = query()
    assert [store["source"] for store in one["stores"]] == ["main", "copy"]
    assert (one["measured"], one["imported"]) == ("cannot_be_verified", None)
    _mark(copied)
    both = query()
    assert (both["measured"], both["imported"]) == ("another_server", IMPORTED)


def test_the_long_form_carries_where_it_was_measured_in_csv_and_json(world):
    from src.api.services import results

    _mark(world["registered"])
    found = _query(world)
    names = list(results.COLUMN_NAMES)
    assert names[names.index("conflict") + 1:names.index("conflict") + 4] == [
        "measured", "imported_package", "imported_at"]
    table = list(csv.DictReader(io.StringIO(results.to_csv(found))))
    exported = json.loads(results.to_json(found))["rows"]
    cells = {(row["run_id"], row["measured"], row["imported_package"], row["imported_at"])
             for row in table}
    values = {(row["run_id"], row["measured"], row["imported_package"], row["imported_at"])
              for row in exported}
    registered, second = world["registered"].parent.name, world["second"].parent.name
    assert (registered, "another_server", PACKAGE, "2026-12-02T08:10:00Z") in cells
    assert (registered, "another_server", PACKAGE, "2026-12-02T08:10:00Z") in values
    assert (second, "here", results.NULL_WORD, results.NULL_WORD) in cells
    assert (second, "here", None, None) in values
