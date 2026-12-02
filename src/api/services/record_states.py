"""
How a condition group's runs compare, for every surface that shows it: of ledger records and of report runs.
=============================================================================================================
`docs/working/PLAN_TEST_RESULTS.md` D5 and D4, policy rev 16 (K8-6r.2): every
run is kept as its own record, and how the runs of one condition group compare
in the store is **a description that decides nothing**. The state names stay as
machine values with a new meaning (Decision 3): ``contested`` says runs under
these conditions differ and only describes it (a surface flags it for
investigation when the group records deterministic algorithms on, so its runs
were expected to agree), ``cannot_be_checked`` that the comparison is
incomplete, never read as agreeing, and ``uncontested`` neither.
No surface disables, hides, orders out or refuses a record or a run by them.

**One implementation** (BACKLOG 36, the M5 review's P2-6), moved here from the
dashboard's `src/webui/components/model_list.py` so that the API never imports
a UI module: the read-only route ``GET /api/v1/evaluations/loaded-model``
(`src/api/routes/evaluations.py`) and the dashboard's model list, Models page
and Diagnosis card all take a record's state from `contest_states`, so an API
client and the dashboard cannot disagree about a record. The read-only Models
view shows the route's answer and computes nothing itself. The results service
takes each listed store's description of a group from the same body
(`group_state`).

**A run's description** (`run_contest`) is the same comparison for one run
directory of a store: the one run listing that ``GET /api/v1/cohorts`` and the Test page
share (`server_lists._report_items`) attaches it. **One layer turns a scan into
a shown state**, for records and runs alike: a scan that fails is caught and
worded once (`read_report_store`), and the problems' words, which may name a
server path, are left out of an open surface's answer in one place (`_shown`).

**Where a result was measured** (`docs/working/packages/SPEC.md` I.5): the one
reader of the mark a package import writes beside a report (`imported.json`),
which the store's one scan reads (`StoreScan.imported`, `imported_unread`).
`measured_where` says it for one run's report bytes, and `measured_of` for
every read of one result; `contest_states` carries it by run (``measured``),
`record_measured` says it for one record from there, and the results service,
the loaded-model route and the dashboard's surfaces take it from them.
``cannot_be_verified`` is never merged into ``here``. A result that names no
run (a record merged before each run had its own record) was measured here:
a package carries test results only by their run ids
(`package_format.RUN_ID_PATTERN`), so no import can have written one.

Read at each call, with no cache: the registry's version manifests, each
``cohort.json`` once (`CohortVersions.listed`, to find a record's version by the
cohort digest its key carries), and one scan of each named version's report
store (`scan_report_store`).

Module: src/api/services/record_states.py
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

#: A digest as the server's lists give it: 64 lowercase hexadecimal digits.
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _is_digest(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def key_text(key: Sequence[Any]) -> str:
    """A ledger key (`record_key`'s tuple) as one comparable text."""
    return json.dumps(list(key))


def _shown(problems: Iterable[str], operator: bool) -> List[str]:
    """The problems' words on an operator's surface; none on an open one, since
    they may name a server path."""
    return list(problems) if operator else []


class StoreRead(NamedTuple):
    """A version's report store as one scan read it (`scan_report_store`'s
    `StoreScan`), or why it could not be scanned (`problem`)."""

    scan: Optional[Any]
    problem: Optional[str]


def read_report_store(version: Any) -> StoreRead:
    """One scan of `version`'s report store (`scan_report_store`): each kept
    report read once and built into the record the ledger would hold. **The one
    place a scan's failure is caught and worded**, for records and runs alike:
    its reason, never an exception, so every record and run is still shown, its
    group's comparison incomplete."""
    from src.evaluation.report_store import scan_report_store

    try:
        return StoreRead(scan_report_store(version), None)
    except Exception as exc:  # noqa: BLE001 - the keys' states then read "cannot be checked"
        logger.exception("A report store could not be scanned")
        return StoreRead(None, f"its report store could not be read ({type(exc).__name__})")


#: Why a kept report has no group description of its own: the store's scan
#: read no report in its run directory (it was written after the scan, before
#: its state was read). The Test page's words for the same fact.
_NOT_LISTED = "the report store's listing did not read it"


def run_contest(store: StoreRead, run_id: str, state: Mapping[str, Any], *,
                operator: bool) -> Optional[Dict[str, Any]]:
    """How the condition group run `run_id`'s report is under compares, from
    the store's one scan (`StoreScan.run_status`, which finds the run by its
    id), **for the bytes `state` read** (its ``report_sha256``, the
    registration's one helper's read): a report replaced between the scan's read
    and that one is ``cannot_be_checked``, so a run's kept/registered state and
    its group's description are always of one byte string. A report the scan
    read but could not place is ``cannot_be_checked`` with its own reason only,
    and so is one it did not read, or every run of a store that could not be
    scanned: never no description while a report may be kept. None for a run
    that kept none. It decides nothing. `operator` False leaves out the
    problems' words."""
    status = (store.scan.run_status(run_id, state.get("report_sha256"))
              if store.scan is not None else None)
    if status is None:
        if state.get("kept") == "not_kept":
            return None
        return {"state": "cannot_be_checked", "differing": [], "disagreeing_runs": [],
                "problems": _shown([store.problem or _NOT_LISTED], operator)}
    return {"state": status.state, "differing": list(status.differing),
            "disagreeing_runs": list(status.disagreeing_runs),
            "problems": _shown(status.problems, operator)}


#: Where a result whose place cannot be told was measured (`measured_where`).
_UNVERIFIED = {"where": "cannot_be_verified", "package": None, "imported_at": None,
               "revision": None}
#: Where a result with no mark beside it was measured.
_HERE = {"where": "here", "package": None, "imported_at": None, "revision": None}


def measured_where(store: StoreRead, run_id: Optional[str],
                   report_sha256: Optional[str]) -> Dict[str, Any]:
    """**Where the report in run directory `run_id` was measured**, for the
    report bytes the caller read there (`report_sha256`), from the store's one
    scan (SPEC I.5): ``{"where", "package", "imported_at", "revision"}``.

    ``another_server`` when the scan read those bytes there and the mark
    beside them names them (`StoreScan.imported`: the package it came in,
    when it was imported and the exporting server's code revision); ``here``
    when the scan read those bytes and the run holds no mark. Otherwise
    ``cannot_be_verified``, never ``here``: a store that could not be scanned
    (`StoreRead.problem`), a mark that cannot be read or names other bytes
    (`StoreScan.imported_unread`), a run the scan read no report in, or other
    bytes than the caller's (the mark is bound to the bytes the scan read).

    **No run at all** (`run_id` None: a record merged before each run had
    its own record) is ``here``, whatever the store: a package carries test
    results only by their run ids (`package_format.RUN_ID_PATTERN`, I.1.2),
    so such a result predates packages and no import can have marked it
    (lane Q5, 2026-12-02; until then it read ``cannot_be_verified`` on every
    surface). It decides nothing."""
    if run_id is None:
        return dict(_HERE)
    scan = store.scan
    if scan is None or run_id in scan.imported_unread:
        return dict(_UNVERIFIED)
    read = scan.digests.get(run_id)
    if read is None or read != report_sha256:
        return dict(_UNVERIFIED)
    mark = scan.imported.get(run_id)
    if mark is None:
        return dict(_HERE)
    return {"where": "another_server", "package": mark["package"],
            "imported_at": mark["imported_at"], "revision": mark["revision"]}


def record_measured(group: Optional[Mapping[str, Any]], run_id: Optional[str]) -> Dict[str, Any]:
    """**Where one record's result was measured**, from its group's entry of
    `contest_states` (`group`, None when none was read): a record naming no
    run is `measured_where`'s answer for no run (``here``); a run the group's
    ``measured`` holds, that answer; any other, ``cannot_be_verified``. The
    one read every surface showing a record takes (the loaded-model route,
    the dashboard's Recorded results)."""
    if run_id is None:
        return measured_where(StoreRead(None, None), None, None)
    found = (group.get("measured") or {}).get(run_id) if isinstance(group, Mapping) else None
    return dict(found) if isinstance(found, Mapping) else dict(_UNVERIFIED)


def measured_of(reads: Iterable[Mapping[str, Any]]) -> Dict[str, Any]:
    """Where one result was measured, from every read of it (`measured_where`
    for each place that keeps it, or each byte string its run is named for):
    their answer when all agree, ``cannot_be_verified`` when none was read or
    they differ. Nothing is chosen between them."""
    reads = [dict(read) for read in reads]
    if reads and all(read == reads[0] for read in reads):
        return reads[0]
    return dict(_UNVERIFIED)


class CohortVersions:
    """The registry's versions by the digest of their ``cohort.json``: the one
    place a record's cohort version is found (the route, the rows, Models and
    the Diagnosis card).

    Two ways in. `listed` reads the registry's versions now, each manifest once
    (`cohort_registry.list_versions`), and keeps each read: the digest a record
    is matched by and the version returned for it come from that one read.
    The constructor takes versions a server's list gave earlier (label and
    digest each, Models' page data); each is read again on first use, bound to
    the digest it was given (`resolve_version(expected_sha256=)`, compared
    before the bytes are decoded)."""

    def __init__(self, versions: Sequence[Mapping[str, Any]],
                 environ: Optional[Mapping[str, str]]) -> None:
        from src.config import server_settings

        self.listed = {v["sha256"]: v for v in versions if _is_digest(v.get("sha256"))}
        setting = server_settings.cohort_registry(environ)
        self.registry = setting.value if setting.available else None
        #: Why no version can be found (`registry` None), as `by_digest` says it.
        self.problem = None if setting.available else (
            f"no cohort registry: {setting.problem or 'none is configured'}")
        self._resolved: Dict[str, Any] = {}

    @classmethod
    def listed(cls, environ: Optional[Mapping[str, str]] = None) -> "CohortVersions":
        """The versions the server's registry holds now, each ``cohort.json``
        read once and nothing else (`list_versions`: no report store is listed
        here), kept as read; none when they cannot be listed, and why (every
        record then "cannot be checked", for that reason)."""
        from src.evaluation.cohort_registry import RegistryRefused, list_versions

        found = cls((), environ)
        if found.registry is None:
            return found
        try:
            entries = list_versions(found.registry)
        except RegistryRefused as exc:  # the listing's own refusal: nothing is listed
            found.registry, found.problem = None, (
                f"the registry's cohort versions cannot be listed: {exc}")
            return found
        except Exception as exc:  # noqa: BLE001 - contested then reads "cannot be checked"
            logger.exception("The cohort versions could not be listed")
            found.registry, found.problem = None, (
                f"the registry's cohort versions cannot be listed ({type(exc).__name__})")
            return found
        for entry in entries:
            if entry.version is None:
                continue
            digest = entry.version.identity.sha256
            # The version's kind and role, as its one read says them: a KG edge
            # set is listed as one, beside the supplied cohorts.
            found.listed[digest] = {"label": entry.label, "sha256": digest,
                                    "kind": entry.version.kind,
                                    "role": entry.version.manifest.get("role")}
            found._resolved[entry.label] = (entry.version, None)
        return found

    def by_digest(self, digest: Any) -> Tuple[Any, Optional[str]]:
        """``(version, None)`` or ``(None, why)`` for a cohort version digest."""
        from src.evaluation.cohort_registry import CohortVersionChanged, resolve_version

        if self.registry is None:
            return None, self.problem
        listed = self.listed.get(digest)
        if listed is None:
            shown = digest[:12] if _is_digest(digest) else "—"
            return None, (f"its cohort version ({shown}) is not one the server's registry "
                          "lists")
        label = listed["label"]
        # Read by `listed` already, or once here for a version a list gave
        # earlier, bound to the digest it gave: other bytes, or none, are
        # "changed", whatever they are, and never decoded.
        if label not in self._resolved:
            try:
                version = resolve_version(self.registry, label, expected_sha256=digest)
            except CohortVersionChanged:
                self._resolved[label] = (None, f"{label} changed since it was listed")
            except Exception as exc:  # noqa: BLE001 - a state, never a crash of the page
                self._resolved[label] = (None, f"{label} cannot be read ({type(exc).__name__})")
            else:
                self._resolved[label] = (version, None)
        return self._resolved[label]


def contest_states(records: Iterable[Mapping[str, Any]], versions: CohortVersions, *,
                   operator: bool = True) -> Dict[str, Dict[str, Any]]:
    """Each record group's description in its cohort version's report store,
    by the group's text: one scan of each store (`read_report_store`), then
    `StoreScan.status`. A group whose description cannot be read is
    ``cannot_be_checked``, never uncontested. For a ``contested`` group (runs
    under these conditions differ), every run carrying a differing report,
    byte-identical runs each named, with its values of the metrics that differ,
    as its report holds them (a hand-edited report may hold null, NaN or text
    there; the description stays contested). It decides nothing. `operator`
    False leaves out the problems' own words, which may name a server path.

    **With the group's investigation notes** (BACKLOG 40): ``notes``, who,
    when and what, oldest first, as the version's store keeps them for the
    group's key, and ``notes_problems``, why they cannot all be read (empty
    words on an open surface), so a page or an answer never says "no note is
    kept" when one may be. Read once per store, beside its scan; on an open
    surface a note's words carry no absolute server path (`_open_note`).

    **With where each run was measured** (``measured``, SPEC I.5): by run
    id, `measured_where` for each run the scan grouped under the key, and for
    each given record's run, for the report bytes the record names; two reads
    of one run that differ (a record naming other bytes than the store keeps)
    are ``cannot_be_verified`` (`measured_of`). Its words name no path."""
    from src.evaluation.sidecar import record_key

    keys: Dict[str, Tuple[Any, ...]] = {}
    named: Dict[str, List[Tuple[str, Any]]] = {}
    for record in records:
        try:
            key = record_key(dict(record))
        except ValueError:
            continue
        keys[key_text(key)] = key
        if isinstance(record.get("run_id"), str):
            named.setdefault(key_text(key), []).append(
                (record["run_id"], record.get("source_artifact_digest")))
    scans: Dict[str, StoreRead] = {}
    notes: Dict[str, Tuple[List[Dict[str, Any]], List[str]]] = {}
    out: Dict[str, Dict[str, Any]] = {}
    for text, key in keys.items():
        digest = key[2]
        if digest not in scans:
            version, why = versions.by_digest(digest)
            scans[digest] = (StoreRead(None, why) if version is None
                             else read_report_store(version))
            notes[digest] = (([], [why]) if version is None else _store_notes(version))
        out[text] = {**group_state(scans[digest], key, operator=operator),
                     **_group_notes(notes[digest], key, operator=operator),
                     "measured": _group_measured(scans[digest], key, named.get(text, ()))}
    return out


def _group_measured(store: StoreRead, key: Sequence[Any],
                    named: Iterable[Tuple[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Where each run of one group was measured, by run id: each run the
    scan grouped under `key`, for the bytes the scan read, and each run a
    record names (`named`, ``(run id, report digest)``), for the bytes the
    record names; reads of one run that differ are ``cannot_be_verified``."""
    reads: Dict[str, List[Dict[str, Any]]] = {}
    if store.scan is not None:
        for run_id in store.scan.runs.get(tuple(key), ()):
            reads.setdefault(run_id, []).append(
                measured_where(store, run_id, store.scan.digests.get(run_id)))
    for run_id, digest in named:
        reads.setdefault(run_id, []).append(measured_where(store, run_id, digest))
    return {run_id: measured_of(found) for run_id, found in sorted(reads.items())}


def _store_notes(version: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Every investigation note a version's store keeps, and why any cannot
    be read; a store whose notes cannot be read at all says so, never "none"."""
    from src.evaluation.report_store import read_investigation_notes

    try:
        entries, problems = read_investigation_notes(version)
    except Exception as exc:  # noqa: BLE001 - a state, never a 500
        return [], [f"the investigation notes could not be read ({type(exc).__name__})"]
    return [e for e in entries if isinstance(e, Mapping)], list(problems)


def _open_note(value: Any) -> str:
    """A note's words for an open surface: no absolute server path left (the
    one redaction, `redact_paths`), each read in the words every surface uses
    (`SERVER_PATH`)."""
    from src.utils.path_redaction import SERVER_PATH, redact_paths

    return redact_paths(value, (), other=SERVER_PATH)


def _group_notes(read: Tuple[List[Dict[str, Any]], List[str]], key: Sequence[Any], *,
                 operator: bool) -> Dict[str, Any]:
    """One group's notes (its key's) from its store's (`_store_notes`): who,
    at and what each, as text; on an open surface without a server path."""
    from src.evaluation.sidecar import KEY_FIELDS

    entries, problems = read
    wanted = dict(zip(KEY_FIELDS, key, strict=False))
    shown = []
    for entry in entries:
        if entry.get("key") != wanted:
            continue
        note = {field: str(entry.get(field) or "") for field in ("who", "at", "what")}
        if not operator:
            note = {field: _open_note(value) for field, value in note.items()}
        shown.append(note)
    # Why the notes cannot all be read: the words on an operator's surface,
    # one empty mark on an open one (which may not name a server path).
    unread = _shown(problems, operator) if operator else [""] * bool(problems)
    return {"notes": shown, "notes_problems": unread}


def group_state(store: StoreRead, key: Sequence[Any], *, operator: bool) -> Dict[str, Any]:
    """One condition group's description in one store (`StoreScan.status`),
    as every surface shows it: ``state``, ``differing``, ``runs`` (for a
    ``contested`` group, each run carrying a differing report with its values
    of the metrics that differ) and ``problems``. A store that could not be
    read, or a scan that fails to describe the group, is ``cannot_be_checked``
    with why, never uncontested. **The one turning of a scan into a group's
    state**: `contest_states` takes each record's from it, and the results
    service each listed store's (`src/api/services/results.py`). It decides
    nothing. `operator` False leaves out the problems' own words, which may
    name a server path."""
    scan, why = store
    if scan is None:
        return {"state": "cannot_be_checked", "differing": [], "runs": [],
                "problems": _shown([why], operator)}
    try:
        status = scan.status(tuple(key))
    except Exception as exc:  # noqa: BLE001
        return {"state": "cannot_be_checked", "differing": [], "runs": [],
                "problems": _shown([f"({type(exc).__name__})"], operator)}
    runs = []
    if status.state == "contested":
        for run_id, record in (scan.reports.get(tuple(key)) or {}).values():
            if run_id in status.disagreeing_runs:
                metrics = record.get("metrics") if isinstance(record, Mapping) else None
                runs.append({"run": run_id, "values": {
                    name: metrics.get(name) for name in status.differing
                    if isinstance(metrics, Mapping) and name in metrics}})
    return {"state": status.state, "differing": list(status.differing),
            "runs": sorted(runs, key=lambda run: run["run"]),
            "problems": _shown(status.problems, operator)}


__all__ = ["CohortVersions", "StoreRead", "contest_states", "group_state", "key_text",
           "measured_of", "measured_where", "read_report_store", "record_measured",
           "run_contest"]
