"""The cross-layer case, head side: one hand-written dataset at every exit a test reaches.

*2026-12-20, KG K01 commit 1* (BACKLOG 123; the K01-K03 design, revision 3, `CROSS_LAYER_CASE.md`, the common
acceptance of K01, K02 and K03). The files are `tests/fixtures/cross_layer/` (its README says what each row is);
the expected answers are its `expected.json`, written by hand from the rows, one column per step. The four files go
into a source store by the real acquisition (from an import folder), and the workspace is built by the build command
naming each stored file by its digest (``--source``), as an operator or the service names them. Then:

- **today's column** is pinned at E1 (receipts, the build record, provenance), E2 (the ambiguous ID mapped silently),
  E3 (no evidence record), E4 (the edges the model sees, with their weights, and the tensors), E5 (the synthesis
  pool), E6's matching phenotypes, E7b (the package), the two variants (rows swapped; qualifiers removed) and a read
  broken once (a refused receipt; a refused data file; the build by hand and as a service job, whose words are
  observed and pinned here, then the restored build);
- **K01's column** is `xfail(strict=True, raises=AssertionError)` until the commit that makes it pass, which removes
  that mark: the build record's ``sources`` section and the package carrying it (commit 2, which removed their
  marks and the two cells of today's column they replace, 2026-12-20), each receipt's release and the HPO trio
  (commit 3, which removed their marks, and made today's 13 fields the receipt's first 13, 2026-12-20), the
  warning mark for another phenotype.hpoa file of one release (part 2, the Sources page), and a refused receipt
  said by its class, with no system text (N3's words, at integration).

*2026-12-21, after the N3 merge (`0dee47b4`, BACKLOG 122 into `wt/k`):* the integration moved two cells. Today's
column pinned the system's text in a refused receipt's problem (N3's finding); the merged head says that read by its
class, the receipt named, with the class's step, so today's pin now states that. K01's column test for a refused
receipt passes, and its strict mark is removed. The build's own refused read of phenotype.hpoa is not among N3's
sources: its traceback pin below is unchanged.

*2026-12-21, K01 commit 5 (the Sources page):* K01's column cell for the warning mark passes, and its strict
mark is removed; no cell of this test is a strict expected failure now.

*2026-12-21, K01 part 2, fix round 2 (P1-1, XL-4; BACKLOG 123):* the build's own refused read of phenotype.hpoa is
now the build's refusal by N3's class (`workspace_build._read_input`): the two pins of the build by hand and as a
service job, which observed Python's traceback and the runner's "An unexpected error" line, are moved to say it.

E6's ranking, E7a and E8 need a training run or an older version's code: `tests/fixtures/cross_layer/run_case.py`
runs them as a script on the step's local combined copy (the fixture's README).

Module: tests/integration/test_cross_layer_case.py
"""
from __future__ import annotations

import builtins
import contextlib
import errno
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("pronto")

from tests.fixtures.cross_layer import run_case  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "build_knowledge_graph.py"
EXPECTED = run_case.EXPECTED
ROLES = tuple(run_case.FILES)
#: The eight files a build binds (the byte pin's).
BOUND = ("kg.json", "node_features.pt", "edge_indices.pt", "num_nodes.json", "kg.provenance.json",
         "train_samples.json", "val_samples.json", "split_manifest.json")
BUDGET = ["--feature-dim", "64", "--generate-samples", "--num-train", "200", "--num-val", "50",
          "--val-disease-fraction", "0.2", "--sample-seed", "42"]
#: The text a refused open carries in these tests: the system's words a reader must never be shown.
MARKER = "CROSS_LAYER_REFUSED_TEXT"
#: The build's refusal of its own read of phenotype.hpoa, refused once (K01 part 2, fix round 2, P1-1, XL-4).
READ_REFUSED_WORDS = ("The disease annotation file (phenotype.hpoa) cannot be read (permission to read it is "
                      "denied). Ask the administrator to check the file's permissions, then try again. Nothing "
                      "was written.")
ENDED = ("completed", "failed", "cancelled", "interrupted")


def column(exit_: str, step: str = "today") -> dict:
    """One step's column of an exit, a ``same_as`` column read as the column it names."""
    held = EXPECTED[exit_][step]
    return EXPECTED[exit_][held["same_as"]] if set(held) == {"same_as"} else held


def _env(case: SimpleNamespace, **extra: str) -> dict:
    """The case's command environment: its own settings file, state, store and workspaces folder."""
    return {**os.environ, "HOME": str(case.top / "home"),
            "SHEPHERD_SETTINGS_FILE": str(case.top / "settings" / "deployment.json"),
            "SHEPHERD_STATE_DIR": str(case.top / "state"), "SHEPHERD_SOURCES_DIR": str(case.store),
            "SHEPHERD_WORKSPACES_ROOT": str(case.workspaces), **extra}


def _build_command(name: str, digests: dict) -> list:
    sources = [arg for role in ROLES for arg in ("--source", f"{role}={digests[role]}")]
    return [str(SCRIPT), "--workspace", name, *sources, *BUDGET]


def _run(case: SimpleNamespace, argv: list, **extra: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *argv], cwd=str(REPO), env=_env(case, **extra),
                          capture_output=True, text=True, timeout=600)


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    """The case's store (the base files and the two variants' phenotype.hpoa, each got by the real acquisition
    from an import folder) and three workspaces built by the command by ``--source``: the base, swapped and
    qualifiers-removed files."""
    from src.kg.acquire import AcquireItem, acquire

    top = tmp_path_factory.mktemp("cross-layer")
    for name in ("home", "settings", "state", "sources", "workspaces"):
        (top / name).mkdir()
    store, workspaces = top / "sources", top / "workspaces"
    files = {variant: run_case.write_files(top / "intake" / variant, variant) for variant in run_case.VARIANTS}
    batches = {"base": ROLES, "swapped": ("phenotype_hpoa",), "qualifiers_removed": ("phenotype_hpoa",)}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SHEPHERD_SOURCES_DIR", str(store))
        patch.setenv("SHEPHERD_WORKSPACES_ROOT", str(workspaces))
        for number, (variant, roles) in enumerate(batches.items(), start=1):
            kept = acquire(store, [AcquireItem(role=role, method="server_file", path=files[variant][role])
                                   for role in roles],
                           job_id=f"sources-20261220-00000{number}-c1c1c{number}", policy=None)
            assert all(result.kept for result in kept), kept
    digests = {variant: {role: run_case.sha256(files[variant][role]) for role in ROLES}
               for variant in run_case.VARIANTS}
    made = SimpleNamespace(top=top, store=store, workspaces=workspaces, files=files, digests=digests,
                           workspace={variant: workspaces / f"xcase-{variant}" for variant in run_case.VARIANTS})
    made.built = {}
    for variant in run_case.VARIANTS:
        done = _run(made, _build_command(f"xcase-{variant}", digests[variant]))
        assert done.returncode == 0, done.stderr[-4000:]
        made.built[variant] = done
    made.trace = {variant: run_case.trace(made.workspace[variant]) for variant in run_case.VARIANTS}
    return made


def _receipts(case: SimpleNamespace, variant: str = "base") -> dict:
    """Each role's one receipt of `variant`'s file, as its file holds it."""
    out = {}
    for role in ROLES:
        [path] = (case.store / role / case.digests[variant][role]).glob("receipt-*.json")
        out[role] = json.loads(path.read_text(encoding="utf-8"))
    return out


def _build_record(workspace: Path) -> dict:
    return json.loads((workspace / "workspace_build.json").read_text(encoding="utf-8"))


def _listing(case: SimpleNamespace) -> list:
    from dataclasses import asdict

    from src.api.services import server_lists

    listing = server_lists.list_sources(environ={"SHEPHERD_SOURCES_DIR": str(case.store)})
    assert listing.problem is None, listing.problem
    return [asdict(item) for item in listing.items]


@contextlib.contextmanager
def _refused(path: Path):
    """Every open of `path` in this process refused (EACCES, `MARKER` as its text) while the block runs: root
    reads a file whatever its mode, so the refusal is a patched open (`io.open`, `builtins.open`, `os.open`,
    `pathlib.Path.open`)."""
    wanted = os.path.realpath(path)
    real_io, real_os, real_path = io.open, os.open, pathlib.Path.open

    def check(name):
        try:
            hit = os.path.realpath(os.fsdecode(name)) == wanted
        except (TypeError, ValueError):
            hit = False
        if hit:
            raise PermissionError(errno.EACCES, MARKER, str(path))

    def io_open(name, *args, **kwargs):
        check(name)
        return real_io(name, *args, **kwargs)

    def os_open(name, *args, **kwargs):
        check(name)
        return real_os(name, *args, **kwargs)

    def path_open(self, *args, **kwargs):
        check(self)
        return real_path(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(io, "open", io_open)
        patch.setattr(builtins, "open", io_open)
        patch.setattr(os, "open", os_open)
        patch.setattr(pathlib.Path, "open", path_open)
        yield


def _export(case: SimpleNamespace, name: str) -> Path:
    """The base workspace exported as a workspace package with its four sources, by the real export."""
    from src.evaluation.package_transfer import ExportRequest, export_package

    transfer = case.top / "transfer"
    transfer.mkdir(exist_ok=True)
    workspace = case.workspace["base"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SHEPHERD_SOURCES_DIR", str(case.store))
        patch.setenv("SHEPHERD_WORKSPACES_ROOT", str(case.workspaces))
        patch.setenv("SHEPHERD_TRANSFER_DIR", str(transfer))
        return export_package(ExportRequest(
            transfer_dir=transfer, device=os.stat(transfer).st_dev, name=name, contents="workspace",
            workspace_dir=workspace, workspace_name="xcase-base",
            fingerprint=run_case.sha256(workspace / "split_manifest.json"), runs=(), model=None,
            sources_dir=case.store, sources=dict(case.digests["base"]),
            job_id=f"package_export-20261220-000000-{name[-6:]}"), progress=None).path


# ---------------------------------------------------------------------------
# Today's column
# ---------------------------------------------------------------------------
class TestE1SourcesToday:

    def test_each_receipt_holds_the_13_fields_and_the_files_declared_version(self, case):
        """Today: a receipt is its 13 fields; phenotype.hpoa's declared version is its ``#version:`` line, which
        nothing ties to the HPO release its ``#hpo-version:`` names. K01 commit 3 adds the release after the 13
        (2026-12-20: the 13 alone became the 13 first; K01's column checks the five after them)."""
        today = column("E1")
        receipts = _receipts(case)
        assert {role: list(r)[:13] for role, r in receipts.items()} == \
            dict.fromkeys(ROLES, today["receipt_fields"])
        assert {role: r["declared_version"] for role, r in receipts.items()} == today["declared_version"]
        variants = {v: _receipts(case, v)["phenotype_hpoa"]["declared_version"] for v in run_case.VARIANTS}
        assert variants == dict.fromkeys(run_case.VARIANTS, "2026-12-20")

    def test_provenance_is_kept_by_k01(self, case):
        """Schema 1; the annotation files' declared version null (phenotype.hpoa's reaches its receipt, never
        provenance: K09); the three counters. K01 keeps it byte for byte."""
        assert column("E1", "k01")["provenance"] == {"same_as": "today"}
        provenance = case.trace["base"]["provenance"]
        expected = column("E1")["provenance"]
        assert provenance["schema_version"] == expected["schema_version"]
        assert {entry["role"]: entry["declared_version"] for entry in provenance["sources"]
                if entry["role"] in expected["annotation_declared_version"]} == \
            expected["annotation_declared_version"]
        assert provenance["counters"] == expected["counters"]
        assert {entry["role"]: entry["digest"] for entry in provenance["sources"]} == case.digests["base"]


class TestE2E3Today:

    def test_the_ambiguous_id_maps_silently_to_the_last_term(self, case):
        """OMIM:600003 is an xref of D3 and D4; today its two rows become F-D4 and G-D4, with no record and no
        count. K01 keeps this (K02 changes it)."""
        today, traced = column("E2"), case.trace["base"]["E2"]
        assert EXPECTED["E2"]["k01"] == {"same_as": "today"}
        assert traced["edges_from_the_ambiguous_id"] == today["edges_from_the_ambiguous_id"]
        assert traced["counters"]["rows_skipped_unresolved_disease_id"] == \
            today["rows_skipped_unresolved_disease_id"]
        assert traced["mapping_record"] is False

    def test_no_evidence_record_is_written(self, case):
        assert EXPECTED["E3"]["k01"] == {"same_as": "today"}
        assert case.trace["base"]["E3"] == {"evidence_record": False}
        assert not (case.workspace["base"] / "derived").exists()


class TestE4E5E6Today:
    """The edges the model sees, the synthesis pool and the matching phenotypes: K01 keeps every one."""

    def test_k01_keeps_them(self):
        for exit_ in ("E4", "E5", "E6", "E7a", "E8"):
            assert EXPECTED[exit_]["k01"] == {"same_as": "today"}, exit_

    def test_the_edges_their_weights_and_the_tensors(self, case):
        today, traced = column("E4"), case.trace["base"]["E4"]
        assert traced["nodes"] == today["nodes"] and traced["genes"] == today["genes"]
        edges = traced["edges"]
        assert sorted(map(tuple, edges["phenotype_of_disease"])) == sorted(map(tuple, today["phenotype_of_disease"]))
        assert [e[:2] for e in edges["gene_associated_with_disease"]] == today["gene_associated_with_disease"]
        assert [e[:2] for e in edges["gene_has_phenotype"]] == today["gene_has_phenotype"]
        assert {e[2] for e in edges["gene_has_phenotype"]} == {today["gene_has_phenotype_weight"]}
        assert traced["is_a"] == today["is_a"] and traced["edges_total"] == today["edges"]
        assert traced["tensors"] == today["tensors"]
        assert traced["tensors_hold_weights"] is today["tensors_hold_weights"]

    def test_the_pool_patients_are_drawn_from(self, case):
        today, traced = column("E5"), case.trace["base"]["E5"]
        assert traced["pools"] == today["pools"]
        assert traced["k"] == {disease: [k] for disease, k in today["k"].items()}
        assert sorted(set(run_case.DISEASES) - set(traced["pools"])) == today["ineligible"]
        assert len(traced["pools"]) == today["eligible"]
        assert {split: len(d) for split, d in traced["allocated"].items()} == today["allocation"]
        assert traced["each_sample_a_subset_of_its_pool"] is today["each_sample_a_subset_of_its_pool"]
        assert traced["train_and_val_disjoint"] is today["train_and_val_disjoint"]

    def test_the_matching_phenotypes(self, case):
        assert case.trace["base"]["E6"]["matching_phenotypes"] == column("E6")["matching_phenotypes"]


class TestE7bToday:

    def test_the_package_carries_the_build_record_byte_for_byte_and_no_derived_member(self, case):
        today = column("E7b")
        package = _export(case, "xcase-pkg-e7b-today")
        record = json.loads((package / "shepherd-package.json").read_text(encoding="utf-8"))
        assert record["format"] == today["package_format"]
        assert record["sources"] and all(len(entry) == today["source_entry_keys"] for entry in record["sources"])
        members = [p.relative_to(package).as_posix() for p in package.rglob("*") if p.is_file()]
        [copied] = [m for m in members if m.endswith("/workspace_build.json")]
        assert (package / copied).read_bytes() == (case.workspace["base"] / "workspace_build.json").read_bytes()
        assert not any("derived/" in member for member in members) and not today["derived_member"]


class TestTheVariantsToday:

    def test_the_rows_swapped_move_one_weight_and_no_patient(self, case):
        today = EXPECTED["variants"]["swapped"]["today"]
        base, swapped = case.trace["base"], case.trace["swapped"]
        moved = [e for e in swapped["E4"]["edges"]["phenotype_of_disease"]
                 if e not in base["E4"]["edges"]["phenotype_of_disease"]]
        assert moved == today["E4"]["changed_edges"]
        assert swapped["E4"]["nodes"] == base["E4"]["nodes"]
        same_kg = (case.workspace["swapped"] / "kg.json").read_bytes() == \
            (case.workspace["base"] / "kg.json").read_bytes()
        assert same_kg is today["E4"]["kg_json_same_bytes"]
        assert (swapped["E5"]["pools"] == base["E5"]["pools"]) is today["E5"]["pools_same"]
        for split in ("train", "val"):
            same = (case.workspace["swapped"] / f"{split}_samples.json").read_bytes() == \
                (case.workspace["base"] / f"{split}_samples.json").read_bytes()
            assert same is today["E5"][f"{split}_samples_same_bytes"], split
        assert swapped["E6"] == base["E6"]
        assert swapped["provenance"]["counters"] == today["counters"]

    def test_the_qualifiers_removed_change_the_graph_and_no_patient(self, case):
        today = EXPECTED["variants"]["qualifiers_removed"]["today"]
        base, removed = case.trace["base"], case.trace["qualifiers_removed"]
        pod = removed["E4"]["edges"]["phenotype_of_disease"]
        before = {(s, t): w for s, t, w in base["E4"]["edges"]["phenotype_of_disease"]}
        assert [e for e in pod if (e[0], e[1]) not in before] == today["E4"]["added_edges"]
        assert [e for e in pod if (e[0], e[1]) in before and before[(e[0], e[1])] != e[2]] == \
            today["E4"]["changed_edges"]
        assert len(pod) == today["E4"]["phenotype_of_disease"]
        assert (removed["E5"]["pools"] == base["E5"]["pools"]) is today["E5"]["pools_same"]
        for split in ("train", "val"):
            same = (case.workspace["qualifiers_removed"] / f"{split}_samples.json").read_bytes() == \
                (case.workspace["base"] / f"{split}_samples.json").read_bytes()
            assert same is today["E5"][f"{split}_samples_same_bytes"], split
        assert removed["E6"]["matching_phenotypes"]["Q1"]["D1"] == today["E6"]["Q1"]["D1"]
        assert removed["provenance"]["counters"] == today["counters"]


class TestABrokenReadToday:
    """A read of one stored file refused once, then restored (the case's third variant)."""

    def test_a_refused_receipt_makes_its_file_unusable_and_nothing_takes_its_place(self, case):
        """Today the refused receipt's file is listed not usable, its problem naming the receipt and carrying
        the system's text (observed: ``(<strerror>)``, a finding N3 fixes, BACKLOG 122); no other phenotype.hpoa
        file resolves for its digest; restored, the listing is as before. K01's column below says it by class.

        *2026-12-21, moved by the integration (the N3 merge, `0dee47b4`):* the merged head says the refused read
        by its class, the receipt named by its file, then the class's step, and never the system's text; this
        pin states that now. The rest of the cell is as before."""
        from src.api.services import server_lists

        base = case.digests["base"]["phenotype_hpoa"]
        [receipt] = (case.store / "phenotype_hpoa" / base).glob("receipt-*.json")
        before = _listing(case)
        with _refused(receipt):
            during = _listing(case)
            with pytest.raises(server_lists.ServerListRefused):
                server_lists.resolve_source("phenotype_hpoa", base,
                                            environ={"SHEPHERD_SOURCES_DIR": str(case.store)})
        [refused] = [item for item in during if item["sha256"] == base]
        assert not refused["buildable"] and receipt.name in refused["problem"]
        assert refused["problem"] == (
            f"the receipt {receipt.name} cannot be read (permission to read it is denied); Ask the "
            "administrator to check the file's permissions, then try again."), refused["problem"]
        assert MARKER not in refused["problem"]
        assert [item for item in during if item["sha256"] != base] == \
            [item for item in before if item["sha256"] != base]
        assert _listing(case) == before

    def test_a_refused_data_file_is_not_seen_by_the_listing(self, case):
        """The listing reads stats and receipts, never a kept file (the cross-layer step's F3): a file whose read
        the system refuses still lists ready to build."""
        stored = case.store / "phenotype_hpoa" / case.digests["base"]["phenotype_hpoa"] / "phenotype.hpoa"
        before = _listing(case)
        with _refused(stored):
            assert _listing(case) == before

    def test_the_build_by_hand_with_its_read_refused_once_publishes_nothing(self, case):
        """**Observed and pinned** (K01 commit 1): an `OSError` from the build's read of phenotype.hpoa is not
        one of the build's refusals today (`workspace_build._parse_annotations` turns only
        `AnnotationFormatError` into one), so the command ends with Python's traceback, which carries the
        system's text and the stored file's path: a finding for N3 and BACKLOG 116, not fixed in K01. Nothing is
        published and no staging is left. Restored, the same command builds the eight bound files of the
        unbroken build.

        *2026-12-21, moved by K01 part 2, fix round 2 (P1-1, XL-4; BACKLOG 123):* the read is now the build's
        refusal by its class (`workspace_build._read_input`): the command's last words name the file by its
        role, N3's class words and the administrator's step, exit 1 as every build refusal; the system's text
        is only in the log's traceback, marked as said (`logger.SAID_MARK`), and Python's own traceback is gone.
        The rest of the cell is as before."""
        stored = case.store / "phenotype_hpoa" / case.digests["base"]["phenotype_hpoa"] / "phenotype.hpoa"
        done = _run(case, [str(run_case.HERE / "run_case.py"), "refuse-once", "--target", str(stored), "--",
                           *_build_command("xcase-broken", case.digests["base"])])
        assert done.returncode == 1, done.stderr[-3000:]
        lines = done.stderr.strip().splitlines()
        assert "Traceback (most recent call last):" not in lines
        assert lines[-1] == READ_REFUSED_WORDS, lines[-1]
        from src.utils.logger import SAID_MARK

        assert [line for line in lines if MARKER in line and not line.startswith(SAID_MARK)] == []
        assert "Knowledge Graph Construction Complete" not in done.stdout
        assert not (case.workspaces / "xcase-broken").exists()
        assert not [p for p in case.workspaces.iterdir() if p.name.startswith(".build-")]

        again = _run(case, _build_command("xcase-restored", case.digests["base"]))
        assert again.returncode == 0, again.stderr[-3000:]
        for name in BOUND:
            assert (case.workspaces / "xcase-restored" / name).read_bytes() == \
                (case.workspace["base"] / name).read_bytes(), name
        shutil.rmtree(case.workspaces / "xcase-restored")

    def test_the_build_job_with_its_read_refused_once_fails_and_says_only_the_exceptions_type(
            self, case, tmp_path, monkeypatch):
        """**Observed and pinned** (K01 commit 1): the same refusal in a service build job. The job fails with the
        child's exit status 1; its message's last output holds the child's traceback as the runner's one line
        (`training_manager.unexpected_output_line`: the job's id and the exception's type, never its text), so no
        system text reaches the job's page; the lines before it are the build's own log lines (they name the
        stored files by their server paths, as every build job's output does). Nothing is published.

        *2026-12-21, moved by K01 part 2, fix round 2 (P1-1, XL-4; BACKLOG 123):* the job's last output is the
        build's refusal by its class, as by hand, and the build form's reason is those words; the runner's "An
        unexpected error" line is gone (the traceback the build logs is marked as said and is the service log's
        alone). The rest of the cell is as before."""
        import src.api.services.training_manager as tm
        from src.api.services import workspace_builds
        from src.webui.components import build_form as bf

        stored = case.store / "phenotype_hpoa" / case.digests["base"]["phenotype_hpoa"] / "phenotype.hpoa"
        driver = tmp_path / "refusing_build.py"
        driver.write_text(textwrap.dedent(f'''
            import os, sys
            sys.path.insert(0, {str(run_case.HERE)!r})
            import run_case
            sys.exit(run_case.refuse_once(os.environ["CROSS_LAYER_REFUSE"], {str(SCRIPT)!r}, sys.argv[1:]))
        '''))
        row = tm.JOB_TYPES["build"]
        monkeypatch.setitem(tm.JOB_TYPES, "build", tm.JobType(
            row.name, row.noun, row.none_running, str(driver), row.stopped_status, resource=row.resource))
        root = tmp_path / "workspaces"
        root.mkdir()
        monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
        monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(case.store))
        monkeypatch.setenv("CROSS_LAYER_REFUSE", str(stored))
        manager = tm.TrainingManager()
        monkeypatch.setattr(workspace_builds, "training_manager", manager)
        try:
            started = workspace_builds.start_build(workspace_builds.BuildForm(
                "xcase-job", dict(case.digests["base"]), feature_dim=64, num_train=200, num_val=50,
                val_disease_fraction=0.2, sample_seed=42))
            assert started["success"], started
            deadline = time.monotonic() + 300
            while (status := manager.job_status(started["job_id"]))["status"] not in ENDED:
                assert time.monotonic() < deadline, status
                time.sleep(0.1)
        finally:
            for job in list(manager._last.values()):
                if job.process is not None and job.process.poll() is None:
                    job.process.kill()
                    job.process.wait(timeout=30)
                job.done.wait(30)
        assert (status["status"], status["exit_code"]) == ("failed", 1), status
        message = status["error_message"]
        assert message.startswith("Process exited with code 1"), message
        assert message.splitlines()[-1] == READ_REFUSED_WORDS, message
        assert "An unexpected error" not in message and bf.build_reason(message) == READ_REFUSED_WORDS
        assert MARKER not in message
        assert status["progress"]["stage"] == "parsing" and status["progress"]["role"] == "phenotype_hpoa"
        assert not (root / "xcase-job").exists() and not [p for p in root.iterdir() if p.name.startswith(".")]

    def test_the_case_scripts_read_says_a_readers_refusal_in_one_line(self, case, tmp_path):
        """**K01 part 2, fix round 2 (the cross-layer step's XL-7; BACKLOG 123, 2026-12-21)**: ``run_case.py
        read`` on a workspace whose kg.json no longer matches its manifest (cut in half, as E8's broken copy):
        the reader's refusal is one of its problems, one line naming the read and the refusal's type and first
        line, the JSON printed and exit 1; the store's listing still read. At ba21901c the refusal escaped as a
        Python traceback and nothing was printed (the exit status was 1 all the same)."""
        broken = tmp_path / "xcase-base"
        shutil.copytree(case.workspace["base"], broken, ignore=shutil.ignore_patterns("runs"))
        data = (broken / "kg.json").read_bytes()
        (broken / "kg.json").write_bytes(data[:len(data) // 2])
        done = _run(case, ["-I", str(run_case.HERE / "run_case.py"), "read", "--code", str(REPO),
                           "--workspace", str(broken), "--store", str(case.store)])
        assert done.returncode == 1, done.stderr[-3000:]
        assert "Traceback (most recent call last):" not in done.stderr, done.stderr[-3000:]
        seen = json.loads(done.stdout)["read"]
        [problem] = seen["problems"]
        assert problem.startswith("the workspace's reads: ArtifactRefused: ") and "\n" not in problem, problem
        assert "kg.json" in problem and seen["relations"] is None
        assert seen["store"] and all(entry["buildable"] for entry in seen["store"])


# ---------------------------------------------------------------------------
# K01's column: strict expected failures until the commit that makes each pass
# ---------------------------------------------------------------------------
class TestK01Column:

    def test_e1_the_build_record_says_how_each_file_was_named(self, case):
        """K01 commit 2: the four fields kept, and ``sources``: each role's file named by ``store``, its
        digest and name, and its receipts' facts; no path."""
        k01 = column("E1", "k01")["build_record_sources"]
        record = _build_record(case.workspace["base"])
        assert sorted(set(record) - {"sources"}) == column("E1", "k01")["build_record_keys_kept"]
        sources = record.get("sources")
        assert isinstance(sources, dict) and sources.get("rule") == k01["rule"]
        roles = sources["roles"]
        assert {role: roles[role]["named_by"] for role in ROLES} == k01["named_by"]
        assert {role: roles[role]["filename"] for role in ROLES} == k01["filename"]
        assert {role: roles[role]["sha256"] for role in ROLES} == case.digests["base"]
        assert {role: [r["method"] for r in roles[role]["receipts"]] for role in ROLES} == k01["receipt_methods"]
        # §3.3: each receipt kept as its name and these facts, never its locator or job id (written out by
        # hand; K01 fix round 1, K01-P1-4, 2026-12-20: a locator added to the writer's list failed no test).
        assert {key for role in ROLES for r in roles[role]["receipts"] for key in r} == {
            "name", "method", "acquired_at", "declared_version", "release", "release_basis",
            "release_request", "product", "release_rule"}
        text = json.dumps(sources)
        assert str(case.top) not in text, "no absolute path: the workspaces list answers anyone"

    def test_e7b_the_package_carries_the_sources_section(self, case):
        """K01 commit 2: the export copies the build record byte for byte, its ``sources`` with it (F14)."""
        k01 = column("E7b", "k01")
        package = _export(case, "xcase-pkg-e7b-k01")
        record = json.loads((package / "shepherd-package.json").read_text(encoding="utf-8"))
        assert record["format"] == k01["package_format"]
        [copied] = list(package.rglob("workspace_build.json"))
        assert copied.read_bytes() == (case.workspace["base"] / "workspace_build.json").read_bytes()
        assert ("sources" in json.loads(copied.read_text(encoding="utf-8"))) is k01["build_record_has_sources"]

    def test_e1_each_receipt_records_its_release(self, case):
        """K01 commit 3: the 13 fields first, then the five release facts (D1.5), phenotype.hpoa's from its
        ``#hpo-version:``."""
        k01 = column("E1", "k01")
        receipts = _receipts(case)
        for role in ROLES:
            assert list(receipts[role])[:13] == column("E1")["receipt_fields"], role
            assert {key: receipts[role].get(key, "absent") for key in k01["receipt_fields_added"]} == \
                k01["receipts"][role], role

    def test_e1_the_build_record_records_the_hpo_trio(self, case):
        """K01 commit 3: the build record's section records the HPO trio the build parsed (D1.9)."""
        trio = column("E1", "k01")["hpo_trio"]
        found = (_build_record(case.workspace["base"]).get("sources") or {}).get("hpo_trio")
        assert isinstance(found, dict)
        assert {part: found[part]["release"] for part in ("ontology", "phenotype_hpoa", "genes_to_phenotype")} \
            == {part: trio[part]["release"] for part in ("ontology", "phenotype_hpoa", "genes_to_phenotype")}
        assert found["genes_to_phenotype"]["basis"] == trio["genes_to_phenotype"]["basis"]
        assert found["verdict"] == trio["verdict"]

    def test_e1_another_phenotype_hpoa_of_the_same_release_gets_the_warning_mark(self, case):
        """K01 commit 5 (the Sources page): the qualifiers-removed copy, kept beside the base file, is another
        phenotype.hpoa of release 2026-09-01 with other bytes, so the base file's row gets the warning mark.
        *2026-12-21:* it passes since K01 commit 5, and its strict mark is removed."""
        from src.webui.components import sources_view

        data = sources_view.read_sources(operator=True, environ={"SHEPHERD_SOURCES_DIR": str(case.store)})
        html = sources_view.files_table_html(data, "phenotype_hpoa", {}, True)
        assert "Another phenotype.hpoa file says release 2026-09-01 too" in html

    def test_broken_read_a_refused_receipt_is_said_by_its_class(self, case):
        """N3's refusal classes (BACKLOG 122): a refused receipt said by its class, never the system's text.
        *2026-12-21:* it passes since the N3 merge (`0dee47b4`), and its strict mark ("at integration with K01
        part 2") is removed."""
        base = case.digests["base"]["phenotype_hpoa"]
        [receipt] = (case.store / "phenotype_hpoa" / base).glob("receipt-*.json")
        with _refused(receipt):
            during = _listing(case)
        [refused] = [item for item in during if item["sha256"] == base]
        assert not refused["buildable"]
        assert MARKER not in refused["problem"]
