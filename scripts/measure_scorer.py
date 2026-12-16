#!/usr/bin/env python
r"""
Measure a model on a cohort by an evaluation protocol.
======================================================
**`--mode` names the protocol, and is required** (`src/evaluation/protocols.py`):
a measurement this build implements, today disease, gene and patients_like_me,
each taking a model that carries its task head and measuring a patient cohort,
and kg_link_prediction, taking any model whose LP head scores by DistMult (a
base and each of its finetunes) and measuring a KG edge set. A protocol states what it needs
of a model's capabilities, the data kinds it measures and the evaluator that
runs it (`src/evaluation/task_measurement.py`,
`docs/working/PLAN_TEST_RESULTS.md` §8), and the report's `mode` is its name.
The data's kind (and a registered version's counts) is judged against what the
protocol needs right after the split is resolved or the version's `cohort.json`
is read, before the workspace or the checkpoint is; the checkpoint's capability
description is judged against what the protocol needs right after the
checkpoint is read. A refusal writes nothing. **The Test page runs these**: the
job runner passes `--mode <protocol>`, the protocol the operator chose among
those the listed model's capabilities admit.

**Mode D** (Batch 3's measurement of the served ranking) was removed in K7: it
no longer runs, and its kept reports and records are read by the shared
readers (policy rev 15). A kept Mode D report registers by the general rules,
under its own mode, and the same run's report again answers `already_registered`.

**A thin CLI.** Argument parsing, one read of each input, manifest assembly, one
call into the protocol's evaluator (`task_measurement.TASK_RUNS`), and
publishing what it returns. No measurement logic lives here, so the harness
stays testable without a subprocess.

**Two kinds of cohort, named by the argument that names them** (contract M4,
decision 8): exactly one of `--split` and `--cohort`.

**By data kind** (research comparison §5 Stage 5). A registered version is
measured by its recorded kind. A supplied cohort version is read and checked
as below. A **KG edge set** (`--mode kg_link_prediction --cohort <label>`)
reads no patient samples: its `pairs.bin` is read once and refused before it
is parsed unless it is the bytes the version binds, and then unless it parses
to the rows and pairs digest the version records (`read_kg_edge_pairs`); R1,
R3, R5, the version's graph binding and the expected digests are checked as
for a supplied version. Refused before anything is written, besides those: the
version's graph view other than the model's (measuring across views needs a
node mapping this build does not have: a stated capability gap, not a research
rule), a file without a model spec, a protocol and a data kind that do not
match (the LP protocol on a supplied or generated version or with `--split`; a
task protocol on a KG edge set), `--training-evidence` (R10 is a supplied
version's; a KG edge set's relation to the model's training is its exposure),
a version with no pair, and, in the evaluator, a version whose recorded split
does not rebuild from the view or whose pairs are not its part's edges, or do
not hold what their pair rule declares though their digests match (an id
outside the view; for fixed-lp-pairs/v1, a negative equal to its own tail or
not a tail of its relation in its batch). A
model whose recorded split differs from the version's, on the same view, is
measured: its exposure says how many of the measured edges were in that
model's recorded graph use. Its run keeps, in its run directory, `scores.bin`
(each pair's actual raw scores and state, keyed to the pairs file's rows,
streamed in chunks, never replacing a file) and then `report.json`, which
names it by digest and row count and carries the run's `exposure` block. It
is registered as any kept report is (`--record`, or the register-later command
printed), its ledger record a KG edge set's: its own cohort block, no R10, the
run's counts and metric statuses, and its exposure block (research comparison
Stage 6).

A **generated split kept as a version** (`--cohort <label>` of kind
`generated`; research comparison Stage 5b) is measured by the task protocol
the model's capabilities admit (disease, gene, patients_like_me) through the
same evaluator as `--split`. For disease its `samples.json` is read once and
refused before it is parsed unless it is the bytes the version binds; for gene
and patients_like_me the functional gene fixture the version keeps is read
instead, its record and its split's rows each compared with the digest the
version binds before they are parsed (`read_generated_task_fixture`). A
version that keeps no fixture, or whose fixture holds no row, is refused for
gene and patients_like_me with that stated data gap, before anything is read
(`protocols.inputs_refusal`). Its graph binding is checked as a supplied
version's; it has no R10 (its relation to training is its allocation's) and
takes no `--training-evidence`. Its manifest records `cohort_kind` `generated`,
the version's block (its role as recorded, train or val today, and its
generation identity) and `split` the role, never test unless the role is. Its
report is kept in its version's report store like any version's, and
registered as any kept report is, its ledger record a generated split's (its
role and generation identity, no R10; Stage 6). A generated `test` role cannot
be imported today (the generator writes train and val), so none is measured.

    # A registered test cohort version: the formal measurement. The report is
    # kept in the registry's report store; --record registers it in the ledger
    # beside the checkpoint.
    python scripts/measure_scorer.py --mode disease \
        --checkpoint <workspace>/runs/<arch>/<run>/checkpoints/best.pt \
        --workspace <name> \
        --cohort mygene2-2026-10 [--registry /srv/shepherd/registry] \
        [--training-evidence DIR ...] [--record] [--deterministic] \
        [--expect-checkpoint-sha256 HEX] [--expect-version-sha256 HEX] [--outcome FILE]

    # **The workspace is named** (DLU round 2, 2026-12-09), as train_model.py
    # names it: --workspace NAME, the workspace the server lists in the
    # workspaces folder in effect (Settings › Data locations, or
    # SHEPHERD_WORKSPACES_ROOT set for this command), or --data-dir PATH, a
    # workspace directory. Neither or both: refused before anything is read.
    # --registry omitted is the results registry in effect (below).

    # A generated split. --split val is the checkpoint-selection split, not
    # held-out data. Its report and ranks are new files at --output, and are
    # not registered: a report from --split has no registered version, so no
    # data identity the ledger records results by. The same split kept as a
    # version (scripts/import_cohort.py --kind generated) is measured with
    # --cohort instead, its report kept in the version's report store and
    # registered.
    python scripts/measure_scorer.py --mode disease \
        --checkpoint checkpoints/best.pt \
        --data-dir data/processed \
        --split val \
        --output measurement.json

**A registered version's report goes to the report store**,
`<registry>/versions/<label>/reports/<run id>/`: `ranks.json` (the per-case
ranks, patient-level, so kept in the registry outside the repository) and then
`report.json`, which names the ranks by the digest written and is the run's
commit point. Each file is staged and renamed into place (`publish_bytes`), and
the run directory is new for every run, so no report is ever overwritten.
`--record` registers it right away through the one registration function the
later `scripts/record_evaluation.py --report` uses; a refused registration exits
3, and the report is kept unless it is no longer the one the run published (see
the exit status below). Each run is appended to the version's usage history
right after its report is published (`src/evaluation/report_store.py`), so a
run from the command line counts as one started from the Test tab.

**Only in the deployment's registry** (D7, BACKLOG 37): a `--cohort` run is
refused before the GPU lock is taken, the device resolved or anything read,
unless `--registry`, resolved, is the deployment's registry, resolved: the
one `SHEPHERD_REGISTRY` names when it is set, else the Results registry saved
in Settings › Data locations (`server_settings.deployment_registry_refusal`,
the rule every registration applies). **The root checked is the root the run
reads and writes through**: resolved once, before the lock, and passed on, so a
`--registry` link retargeted after the check cannot move the run into another
directory. So every run on a cohort version is in the usage history
the service reads, and its report in the store a registration accepts; a copy
of the registry keeps its own. With neither set, every `--cohort` run is
refused saying to choose it in Settings or set the variable for this command
to the service's value. **`--registry` omitted** (DLU round 2, 2026-12-09) is
that registry, read by the shared resolution
(`server_settings.command_folder`); with none set the run is refused in words
that name the setting and the flag, and no registry is assumed. A shell of the
account the service runs as reads the saved registry, so nothing needs to be
set first (for a service started with
`--settings-file`, name that file here with `SHEPHERD_SETTINGS_FILE`; for a
service given the registry by a variable at start, the systemd unit's
`Environment=` lines, give this shell the same `SHEPHERD_REGISTRY`, deployment
guide §4.11); a variable set for this command wins, so a command run with it
set to another directory on purpose measures there (D2: the rule catches a
registry named by mistake; it is not tamper-proof).

**For a job that chose its inputs beforehand** (M5's job runner):
`--expect-checkpoint-sha256` and `--expect-version-sha256` refuse the run before
anything is measured when the checkpoint or the version's `cohort.json` read now
is not the one chosen; `--outcome FILE` writes a small JSON once the report is
published and again at the end (`_write_outcome`): the report's path, run id and
digest, the measurement mode, and whether it was registered and why. FILE must not exist yet, so a
file an earlier run left is never read as this one's. The file says what the
run did; the report store and the ledger stay the record, and
`src/evaluation/registration.report_state` reads kept and registered from them.

**`--deterministic`** turns on PyTorch's deterministic algorithms (never
warn-only), makes cuDNN deterministic and turns its benchmark off, and sets
`CUBLAS_WORKSPACE_CONFIG` itself, all before CUDA is initialised
(`_execution_settings`). An operation with no deterministic implementation
refuses the run (`DeterministicExecutionUnsupported`); it never falls back. The
manifest observes the settings in effect, and they are in the semantics digest,
so a deterministic run is another key (D5).

**A generated split's report goes to `--output`**, with `<output stem>_ranks.json`
beside it, **and neither ever replaces a file** (K8-6r.4, policy rev 16). Before
the GPU lock and any read, `_check_generated_targets` refuses a run whose
`--output` is a directory or whose `--output` or ranks file already exists (a
link, even a dangling one, included), naming an empty file at `--output` as a
claimed place whose publication failed and ranks with no report at `--output`
as an interrupted publication, never as a result (or, for either, another
run's publication not yet finished; the ranks name may also hold a file
another `--output` wrote), and leaving them in place: no earlier file is
deleted or renamed to make room. At publication each file is
staged and then placed with `publish_bytes(..., replace=False)`, the ranks
first and the report last as the commit point, so a file that appears after
the check is not overwritten either: that run fails (`ReportNotWritten`), and
of two runs on one new `--output` one publishes both files and the other none.
A run whose report fails after its ranks leaves its own ranks with no report
beside them, which the next run on that path is refused by, so they are never
paired with another run's report. The report and ranks are not registered: a
report from `--split` has no registered version, so no data identity the
ledger records results by, not because such a result counts for less; the
same split kept as a version (`import_cohort.py --kind generated`) is measured
with `--cohort` and registered.

**Where the filesystem has no hard links** (`publish_bytes`' fallback), each
file is claimed as a new empty file (`O_CREAT | O_EXCL`) and the staged file is
then renamed onto that claim. That rename is itself an overwriting call: it
does not overwrite another run's file only because the target is still the
empty file this run claimed a moment before, and because every supported
publisher follows the same claim-then-replace rule (only `_publish_generated`
publishes a generated output, and it never replaces or removes a claim). It is
not safe against another writer, or a person, replacing or removing the
claimed file between the claim and the rename, and nothing here claims to
close that window. A failure after the claim leaves the empty file at
`--output` (or at the ranks), which the next run is refused by.

Exit status, run as a program (`_exit_as_program`): 0 measured (and, with
`--record`, registered or already held); 1 refused before anything was written,
with one message and no traceback, or measured but the report could not be
written, with a message saying what may be on disk (or the run failed after
writing it, with a message naming it); 2 the command line was rejected; 3
measured, but not registered: the registration was refused and the report is
kept, or the report was no longer the one the run published
(`ReportNotAsPublished`: it may be gone, so it is not called kept); the message
says which, and `registration.report_state` reads whether it is kept. **A
cancel** (SIGINT: the job runner's stop on POSIX, or Ctrl+C) prints one line,
`measure_scorer: cancelled ...`, and no traceback, then ends the process by
SIGINT on POSIX (the signal's default action, raised again once the line is
printed), so a parent reads "ended by SIGINT" as before; elsewhere it exits
130 (on Windows the runner's stop is CTRL_BREAK_EVENT, which this program does
not catch). The run unwinds first: a staged file is removed, the GPU lock
released, nothing more is written, and what it had published stays as it is.
A cancel while the program's modules still load (`_cancelled_while_loading`)
prints the same line and ends the same way. The job runner starts a test run
with SIGINT blocked and the program unblocks it once that handler is in place,
so a cancel that lands while the interpreter itself still starts waits for it
and ends the run the same way, never as a start-up failure (K8-13). **Only the
program ends itself**
(`_exit_as_program`, the `__main__` entry): an in-process caller of
`_run_as_program` (the tests) gets the line and then the KeyboardInterrupt
back, so its own cleanup runs. `main` itself raises its refusals, typed, for
the tests and the deployment probe that call it.

**One managed GPU job at a time** (M5): `main` takes the deployment's GPU lock
(`src/utils/gpu_lock.py`) before the device is resolved or anything is read and
holds it until it returns; a busy lock is a refusal naming its holder, and so
is a lock that is not configured (no workspaces folder set, the lock's one
name: Settings › Data locations; Ref: SHEPHERD_WORKSPACES_ROOT) or set but
unusable, each with exit 1 and nothing written (review of 8242b47, P2-4).

Module: scripts/measure_scorer.py
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import platform
import re
import signal
import stat
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

#: What a cancelled run prints, once, instead of a KeyboardInterrupt traceback.
CANCELLED_LINE = (
    "measure_scorer: cancelled by an interrupt (SIGINT); the run stopped where it was and "
    "nothing more was written. The report store and the ledger say whether a report was "
    "kept and registered."
)


def _end_as_cancelled() -> int:
    """End the process as the interrupt would have, without its traceback: on
    POSIX, SIGINT again with the default action, so the parent (the job
    runner) reads the exit status as "ended by SIGINT"; elsewhere, 130
    (128 + SIGINT, the shells' convention). **Called only where this file runs
    as the program** (`_exit_as_program`, `_cancelled_while_loading`), never
    from a function an in-process caller runs: it would end that caller's
    process, its cleanup and `finally` blocks unrun."""
    if os.name == "posix":
        with contextlib.suppress(OSError, ValueError, AttributeError):
            sys.stderr.flush()
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGINT)
    return 130


def _cancelled_while_loading(signum: int, frame: Any) -> None:
    """SIGINT while this program's modules load, before `_run_as_program`
    (importing torch takes seconds, and a Cancel right after Start lands
    there): the same line and ending as a cancel during the run, not an
    import's traceback. Nothing has been read or written yet. A SIGINT that
    arrived before this handler was installed, while the job runner held it
    blocked, is taken here as soon as `__main__` unblocks it."""
    with contextlib.suppress(OSError, ValueError, AttributeError):
        print(CANCELLED_LINE, file=sys.stderr)
    raise SystemExit(_end_as_cancelled())


if __name__ == "__main__":
    signal.signal(signal.SIGINT, _cancelled_while_loading)
    if hasattr(signal, "pthread_sigmask"):
        # The job runner starts a test run with SIGINT blocked
        # (`training_manager._started_with_sigint_held`), so a cancel that
        # arrived while the interpreter started waits for the handler above;
        # from here a cancel is taken, a pending one at once.
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})

import torch  # noqa: E402 - after the loading guard, which must cover this import

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import protocols
from src.evaluation.caveats import COHORT_ARGUMENT_HELP, SPLIT_ARGUMENT_HELP
from src.evaluation.cohort import GENERATED_SPLITS, CohortProvenance, resolve_cohort
from src.evaluation.cohort_registry import RANKS_FILE, REPORT_FILE, cohort_version_block
from src.utils import training_device
from src.utils.checkpoint_paths import refusal_line  # noqa: E402 - after the path set-up, as the imports beside it
from src.utils.gpu_lock import take_gpu_lock
from src.utils.interrupts import interrupt_deferred

if TYPE_CHECKING:
    from src.evaluation.cohort_registry import CohortVersionRead
    from src.evaluation.measurement import ModeResult
    from src.evaluation.r10 import EvidenceCandidate
    from src.kg.artifacts import DatasetRecord, ManifestRead
    from src.kg.storage.file_storage import GraphArtifactsRead, SamplesRead
    from src.utils.checkpoint_io import CheckpointRead

logger = logging.getLogger(__name__)

#: The semantic fields a measurement's evaluator gives its manifest
#: (`task_measurement.task_semantics`): every one of them, and never `mode`,
#: which is the protocol asked (`--mode`), set by `build_manifest`.
SEMANTIC_FIELDS: Tuple[str, ...] = (
    "metric_schema_version", "candidate_construction", "batch_size", "score_semantics",
    "canonical_tie_policy_version", "model_construction",
)

#: A run's two files in the report store, in the order they are published (the
#: ranks, then the report that names them by digest: the run's commit point),
#: and the version as a report records it (`cohort_version_block`) are the
#: registry's own definitions, imported above: the registration compares a kept
#: report with the same block of the version the store holds it under.

#: The exit status of a run that measured and published its report but whose
#: `--record` registration was refused (the report kept), or found the report
#: no longer as published (it may be gone): not a refusal before writing
#: (exit 1, one message), and not a success, since the ledger holds nothing new.
EXIT_NOT_REGISTERED = 3

#: The cuBLAS workspace settings PyTorch documents as deterministic (CUDA 10.2
#: and later); `--deterministic` sets the first when the variable is unset.
DETERMINISTIC_CUBLAS_CONFIGS: Tuple[str, ...] = (":4096:8", ":16:8")

#: The version of the `--outcome` file's shape.
OUTCOME_SCHEMA_VERSION = 1

#: How a refusal says nothing was written, in the words this codebase uses
#: ("Nothing was written.", R10's "nothing was read or written"), so the
#: program entry adds the sentence only to a message that does not say it.
_SAYS_NOTHING_WRITTEN = re.compile(r"nothing was (?:read or )?written", re.IGNORECASE)


class UnparseableCheckpoint(ValueError):
    """A checkpoint that was read but does not load as a weights-only
    checkpoint, refused under the name it was given (`path`) as every list
    refuses one (`checkpoint_paths.refusal_line`): "<path>: the file cannot be
    read as a checkpoint; Ref: UnpicklingError". **Torch's text is not in it**
    (LR-S 三; R-INT1-2, decided 2026-12-08): the refusal is the job's output,
    which its tail, the Test page's card and the job's error message show, and
    the loader's words can carry a device, an address, markup or a path; it
    stays chained (``__cause__``) for whoever debugs the measurement in process.
    It is not printed to stderr either, which is that same output."""

    def __init__(self, path: Path, exc: Exception) -> None:
        super().__init__(f"{path}: {refusal_line(exc)}")
        self.path = path


class DeterministicExecutionUnsupported(ValueError):
    """`--deterministic` was asked for and this run cannot honour it: an
    operation it needs has no deterministic implementation on the device, or
    the process is in a state where deterministic execution cannot be set up.
    Raised before anything is written; the run does not fall back to
    non-deterministic execution or to another device (D5)."""


class ExpectedDigestMismatch(ValueError):
    """The checkpoint or the cohort version read is not the one the run was
    started for (`--expect-checkpoint-sha256`, `--expect-version-sha256`):
    refused before anything is measured or written."""


class ReportNotWritten(Exception):
    """The measurement ran, and publishing its report failed.

    **Neither a `ValueError` nor an `OSError`, on purpose.** Those are the
    refusals `main` raises before anything is written, which the program entry
    prints as such, with "Nothing was written." A publication failure comes
    after the first write may have happened, so its message says what may be on
    disk instead (`_publication_failure`), and the cause is chained.
    """


class FailedAfterPublishing(Exception):
    """The report was published, and what followed it failed: the console, or a
    registration that raised rather than refused. Not a refusal either, for the
    same reason as `ReportNotWritten`; its message says where the report is."""


class MeasurementInputs(NamedTuple):
    """What a run read once each: the workspace files it checked, the cohort (or
    a KG edge set's pairs), and the checkpoint, whose recorded graph roles were
    compared with `bound` (contract M2.1, S7; M2.4).

    Carried whole from `read_measurement_inputs` to `measurement_input_digests`
    and the manifest, so the tensors and samples a measurement scores, the
    checkpoint its model is built from and the digests its manifest records come
    from the same reads and cannot be paired with another read of a file that
    changed in between.

    Exactly one of `cohort` (a generated split) and `version` (a registered
    cohort version) is set. The other generated split, read for its binding and
    the disjointness check, is not kept: it is checked, not consumed, and no
    role records it; nor are R10's evidence files, which are reduced to counts.
    """

    #: The generated split, resolved; `None` for a registered version.
    cohort: Optional[CohortProvenance]
    #: The registered version as resolved (its one read of `cohort.json`); `None`
    #: for a generated split.
    version: Optional[CohortVersionRead]
    #: The version as its report records it (`cohort_version_block`), built from
    #: that one read; `None` for a generated split.
    cohort_version: Optional[Dict[str, Any]]
    manifest: ManifestRead
    graph: GraphArtifactsRead
    #: The samples measured; None for a KG edge set, which has none.
    samples: Optional[SamplesRead]
    checkpoint: CheckpointRead
    #: The digest the run's one manifest reading binds for each of the four
    #: graph roles, `kg` included, as `verify_graph_reads` returned it after
    #: comparing the three tensors read with it. Kept, not discarded: it is the
    #: `kg` role (M2.1 decision 2), what M2.4 compares the checkpoint with, and
    #: what a registered version's graph is compared with (M4 decision 7).
    bound: Dict[str, str]
    #: The workspace's dataset record, read once and verified against this
    #: manifest reading and `bound["kg"]` (contract M3b), for both kinds of
    #: cohort. Its summary goes on the manifest, so a number measured over a
    #: synthetic workspace says so.
    dataset_record: DatasetRecord
    #: The R10 block (contract §5.4) for a supplied cohort version; `None` for
    #: a generated split, whose relation to training is the allocation's, and
    #: for a KG edge set, whose relation to the model's training is its
    #: run's exposure block.
    r10: Optional[Dict[str, Any]]
    #: The kind of data measured, as the protocol judged it
    #: (`protocols.inputs_refusal`): `generated` for a generated split, the
    #: registered version's recorded kind (`CohortVersionRead.kind`) otherwise.
    #: The manifest records this same kind (`build_manifest(cohort_kind=)`).
    data_kind: str
    #: A protocol with gene fields over a generated split: the workspace's
    #: functional fixture read against this manifest reading, or the one a
    #: registered generated split keeps, read through the registry; `samples`
    #: is its split.
    task_data: Optional[Any] = None
    #: A KG edge set's pairs, one read of its `pairs.bin` checked against the
    #: version (`read_kg_edge_pairs`); None for every other kind.
    pairs: Optional[Any] = None


def read_measurement_inputs(
    checkpoint: Path,
    data_dir: Path,
    device: torch.device,
    *,
    split: Optional[str] = None,
    cohort: Optional[str] = None,
    registry: Optional[Path] = None,
    training_evidence: Sequence[Path] = (),
    expect_checkpoint_sha256: Optional[str] = None,
    expect_version_sha256: Optional[str] = None,
    protocol: str,
) -> MeasurementInputs:
    """Read the manifest, the graph tensors, the cohort and the checkpoint once
    each, and verify from those reads (contract M2.1, S7; M4 §6).

    **`protocol`** names the measurement asked for (`--mode`;
    `src.evaluation.protocols`), and the inputs are judged by it, never by
    taking its name for the model's task. A name that is not a protocol is
    refused before anything is read. The data's kind is judged against the
    kinds the protocol measures (`protocols.inputs_refusal`): a generated
    split's (`generated`) right after it is resolved, a registered version's
    recorded kind (`CohortVersionRead.kind`) with its counts, against what the
    protocol needs, right after its `cohort.json` is read; both before the
    workspace and the checkpoint are. The checkpoint's model is judged by its
    capability description (`ModelRecord.capabilities`, the description the
    lists carry) against what the protocol needs (`protocols.model_refusal`,
    raised as `ModelRecordError`) right after the checkpoint is read and its
    graph roles compared, before anything protocol-specific (README §8
    regression 7: the model filter runs first). For a protocol with
    `gene_fields`, a supplied version's samples are read with their gene
    fields, and a generated split, once verified as always, is measured
    through the workspace's functional fixture of that split, read after the
    model check: its record against this manifest reading and its files
    against the digests and row counts the record names (`read_gene_fixture`,
    the one reader of a workspace's fixture, by whose rules a generated split's
    import keeps it). A registered generated split is measured through the
    fixture it keeps, read where a version's samples are read
    (`_read_version_fixture`), its record and rows each against the digest
    the version binds; its counts said before anything was read whether it
    keeps one with rows. Each of these refusals ends "Nothing was written."

    Exactly one of `split` (a generated split) and `cohort` (a registered
    version's label, with `registry`) is given; `training_evidence` applies to a
    supplied cohort version only (R10).

    **What the run was started for** (M5's job runner): with
    `expect_version_sha256`, the version's `cohort.json` read must have that
    digest, compared on that read before it is decoded
    (`resolve_version(expected_sha256=)`); with `expect_checkpoint_sha256`, the
    checkpoint read must, compared on that read before torch parses it (so
    before R3). Either refuses (`ExpectedDigestMismatch`) before anything is
    measured or written, so a file replaced after it was chosen -- torn, of
    another schema or format, valid but other, or gone -- is refused as changed
    since it was chosen, never parsed. No file is read again for it: each
    comparison is with the digest of the read the run makes anyway.

    **Before any model is built or any output written.** `main` calls this
    right after the device is resolved, and every refusal below raises before
    the first byte is written.

    **A generated split is resolved first, and that only stats.** A split that
    is not an identifier, or not one of the generator's, or a workspace with no
    manifest, is refused before any file is opened. It then reads its sibling
    split too, with the default fields, so `verify_cohort_reads` checks both
    splits' bindings (R2), the disease sets, and the manifest's disjointness
    claim and the measured disjointness.

    **A KG edge set** is read like a supplied version but for its data: no
    samples (its `pairs.bin` instead, `read_kg_edge_pairs`, where the
    samples are read), no `--training-evidence` (refused right after its
    `cohort.json` is judged: R10 is a supplied version's) and no R10, and its
    graph view must be the checkpoint's model's (refused right after the model
    is judged: there is no node mapping between views in this build).

    **A registered version, in this order** (M4 §6): the evidence directories
    are checked (listed, nothing read); `resolve_version` reads `cohort.json`
    once; its counts are judged against the protocol's needs; the workspace
    manifest and tensors are read; the version's `samples.json` is read once
    and refused **before it is parsed** unless its digest is the one
    `cohort.json` binds; R1, the `kg.json` identification and R5 as for a
    split; then the version's four graph digests and dataset record must be
    this run's (`verify_cohort_binding`), so a version mapped against another
    graph is refused before the checkpoint is read; then the checkpoint, R3 and
    the model record; then R10 over the evidence candidates, each read at most
    once and compared before it is parsed; a place R10 cannot look in is
    recorded in its block, never a refusal (`_r10`). The workspace's
    `train_samples.json` and `val_samples.json` are read only as R10 candidates.

    **The digests compared are those of the bytes parsed.** Each tensor's digest
    and, for a generated split, each sample file's digest is compared with the
    one manifest reading; a version's samples with the digest its manifest
    binds. A file replaced after its read is the one scored and recorded. A
    graph tensor, or a generated split's sample file, replaced before its read
    and after the manifest's is refused by name; so is a version's samples
    replaced before their read. The checkpoint is bound by R3 to the graph and
    recorded as read. Nothing is hashed again by path.

    `kg.json` is never parsed by measurement, so it gets the identification
    check (M2.1 decision 1): the file on disk is compared with this run's one
    manifest reading, and its digest is not recorded as a file read; the `kg`
    role is the manifest-bound source graph (`bound["kg"]`, decision 2).

    **The dataset record is required, for both kinds of cohort** (contract M3b):
    `kg.provenance.json` is read once and refused unless it is the record this
    manifest reading binds and names the graph the tensors were verified as.

    The graph tensors load on CPU (`map_location="cpu"`, the shared reader's
    default and what this run passed before); the evaluator moves what it
    scores to the run's device.
    The checkpoint keeps this site's options: `map_location` the run's device,
    `weights_only=True`. It is read at its resolved path, so the read's identity
    is the file measured and `--record` files the ledger beside it (M4 decision
    15) even if a link to it is retargeted during the run. It is read after the
    workspace checks, so a refused workspace reads no checkpoint, and its
    recorded graph roles are compared
    with `bound` (`verify_training_record`, contract M2.4): a checkpoint from
    before the contract, or from a same-shaped other graph, is refused here. A
    file that does not load as a weights-only checkpoint is refused naming it
    (`_read_checkpoint`).
    """
    from src.kg.artifacts import (
        GRAPH_ARTIFACTS,
        check_unparsed_kg_json,
        read_split_manifest,
        verify_dataset_record,
        verify_graph_reads,
    )
    from src.kg.storage.file_storage import read_graph_artifacts
    from src.models.bundle.record import ModelRecordError, read_model_record
    from src.utils.fingerprint import verify_training_record

    if (split is None) == (cohort is None):
        raise ValueError("measure exactly one of a generated split and a registered cohort")
    if split is not None and (registry is not None or training_evidence
                              or expect_version_sha256 is not None):
        raise ValueError("a registry, training evidence and an expected version digest apply "
                         "to a registered cohort only")
    asked = protocols.PROTOCOLS.get(protocol) if isinstance(protocol, str) else None
    if asked is None:
        # `model_refusal` names a protocol it does not know before it looks at
        # any record: the same sentence the runner and the Test page give.
        raise ValueError(f"{protocols.model_refusal(protocol, None)} Nothing was written.")

    if split is not None:
        resolved, siblings = _resolve_generated(data_dir, split)
        version = cohort_version = candidates = None
        # **The data's kind**: a generated split, which the protocol must measure.
        data_kind = protocols.GENERATED
        why = protocols.inputs_refusal(protocol, data_kind, None)
    else:
        resolved, siblings = None, ()
        version, cohort_version, candidates = _resolve_registered(
            data_dir, cohort, registry, training_evidence,
            expected_sha256=expect_version_sha256,
        )
        # **What the protocol needs from the version**, its recorded kind and
        # its counts, judged on this one read of its `cohort.json`, before the
        # workspace or the checkpoint is read.
        data_kind = version.kind
        why = protocols.inputs_refusal(protocol, data_kind, version.manifest.get("counts"))
        # **R10's evidence by the version's kind**: the one rule the job
        # runner's evidence choice follows too (`protocols.takes_training_evidence`).
        if (why is None and training_evidence
                and not protocols.takes_training_evidence(data_kind)):
            relation = protocols.TRAINING_RELATION.get(
                data_kind, "not one this build records")
            why = (f"--training-evidence applies to a supplied cohort version only (R10: its "
                   f"cases' overlap with the training and validation inputs the checkpoint "
                   f"records); {cohort!r} is {_version_words(version)}, whose relation to the "
                   f"model's training is {relation}.")
    if why is not None:
        raise ValueError(f"{why} Nothing was written.")

    manifest = read_split_manifest(data_dir)
    graph = read_graph_artifacts(data_dir, map_location="cpu")
    gene_fields = asked.gene_fields
    pairs = task_data = None
    if version is None:
        samples, checked = _read_generated(data_dir, split, siblings)
    elif data_kind == protocols.KG_EDGES:
        # **No patient samples**: a KG edge set's pairs, one read, the digest
        # compared before the bytes are parsed (M2.1).
        samples, checked = None, {}
        pairs = _read_version_pairs(version)
    elif data_kind == protocols.GENERATED and gene_fields:
        # **A registered generated split's functional gene fixture**, the one
        # the version keeps, read through the registry: its record and its
        # split's rows, each digest compared before the bytes are parsed. The
        # rows are what the protocol scores, as the workspace's fixture is
        # for `--split` (research comparison Stage 5b).
        task_data = _read_version_fixture(version)
        samples, checked = task_data.samples[version.manifest["role"]], {}
    else:
        samples, checked = _read_version_samples(version, gene_fields=gene_fields), {}

    bound = verify_graph_reads(manifest, graph.reads)
    check_unparsed_kg_json(data_dir, manifest)
    dataset_record = verify_dataset_record(manifest, bound["kg"])
    if version is None:
        _verify_generated(manifest, split, samples, checked)
    else:
        _verify_version_binding(version, bound, dataset_record)
    # The sibling is checked, not consumed: nothing holds it past this point, so
    # it is not resident while the checkpoint is read.
    del checked

    # **Read at its resolved path**, so the read's identity names the file whose
    # bytes were measured, and `--record`'s ledger directory is fixed now: a link
    # retargeted during the run cannot move this run's record beside other weights.
    # `--expect-checkpoint-sha256` is compared on that one read, before torch
    # parses the bytes (`read_checkpoint(expected_sha256=)`), so other bytes at
    # the chosen path, a checkpoint or not, are refused as changed, never parsed.
    read = _read_checkpoint(checkpoint, device, expected_sha256=expect_checkpoint_sha256)
    # **The model scored must have been trained on this graph** (contract M2.4):
    # the checkpoint's recorded graph roles against `bound`, whose `kg` is the
    # manifest-bound source graph and whose tensor digests equal this run's
    # reads. Before any model is built or any output written; a refusal raises.
    verify_training_record(
        read.checkpoint,
        bound,
        tuple(GRAPH_ARTIFACTS),
        recorded_by=f"checkpoint {checkpoint}",
        compared_with=f"the workspace {data_dir}",
    )
    # **The model the protocol takes**: the record's capability description
    # (the one the lists carry) against what the protocol needs, never its
    # name. A file without a model spec is refused by the record reader itself
    # (not readable by this build).
    record = read_model_record(read.checkpoint)
    why = protocols.model_refusal(protocol, record.capabilities)
    if why is not None:
        raise ModelRecordError(f"{why} Nothing was written.")
    if pairs is not None:
        _refuse_another_view(version, record.graph_view.digest)
    if gene_fields and version is None:
        from src.kg.task_fixture import read_gene_fixture

        task_data = read_gene_fixture(data_dir, manifest_sha256=manifest.identity.sha256)
        if split not in task_data.samples:
            raise ValueError(f"the functional fixture has no {split!r} split")
        samples = task_data.samples[split]
    # R3 has passed, so the checkpoint is a mapping that records its inputs.
    # R10 is a supplied cohort version's only.
    r10 = (_r10(read.checkpoint.get("training_input_digests"), samples, candidates)
           if data_kind == protocols.SUPPLIED and version is not None else None)

    logger.info(
        "Read %s of %s; checkpoint %s (sha256 %s)",
        (f"{int(pairs.pairs.head.numel())} pairs" if pairs is not None
         else f"{len(samples.samples)} samples"),
        split if version is None else f"version {cohort_version['label']}",
        read.identity.path, read.identity.sha256[:12],
    )
    logger.info(
        "Dataset record %s: binding %s, origin %s (sha256 %s)",
        dataset_record.identity.path.name, dataset_record.binding, dataset_record.origin,
        dataset_record.identity.sha256[:12],
    )
    return MeasurementInputs(resolved, version, cohort_version, manifest, graph, samples, read,
                             bound, dataset_record, r10, data_kind, task_data, pairs)


def _version_words(version: CohortVersionRead) -> str:
    """A registered version in the registry's words, by its kind and role ("a
    KG edge set (test)", `cohort_registry.version_words`)."""
    from src.evaluation.cohort_registry import version_words

    return version_words(version.kind, version.manifest.get("role"))


def _read_version_pairs(version: CohortVersionRead) -> Any:
    """A KG edge set's pairs: one read of its `pairs.bin`, refused before it is
    parsed unless it is the bytes the version binds, then unless it parses to
    the rows and pairs digest the version records (`read_kg_edge_pairs`,
    M2.1). Each refusal is `read_kg_edge_pairs`' own sentence, which names its
    cause (bytes that are not the ones bound, pairs that are not the ones
    recorded, a missing file, a layout this revision does not read), and says
    that nothing was written."""
    from src.evaluation.cohort_registry import CohortVersionRefused, read_kg_edge_pairs

    try:
        return read_kg_edge_pairs(version)
    except CohortVersionRefused as exc:
        raise CohortVersionRefused(f"{_sentence(exc)} Nothing was written.") from None


def _refuse_another_view(version: CohortVersionRead, model_view: str) -> None:
    """Refuse a KG edge set of another graph view than the checkpoint's model
    reads, before anything is built or written. Its edges are view node and
    relation ids of its own view; scoring them in another view needs a node
    mapping, which this build does not have: a capability gap, stated as one,
    never a rule about which model may be measured on which data."""
    recorded = version.manifest["graph_view"]["digest"]
    if recorded == model_view:
        return
    raise ValueError(
        f"the KG edge set {version.manifest['label']!r} is a part of graph view "
        f"{recorded[:12]}..., and this checkpoint's model reads graph view {model_view[:12]}...: "
        "its edges are named by another view's node and relation ids, and this build has no "
        "node mapping between graph views, so it cannot score them in this model's view. That "
        "is a capability this build lacks, not a research rule: a KG edge set taken from a "
        "model of this view (scripts/import_cohort.py --kind kg_edges --from-checkpoint) is "
        "measured, whatever split, family or result that model has. Nothing was written.")


def _changed_since_chosen(what: str, found: Optional[str],
                          expected: str) -> ExpectedDigestMismatch:
    """The one wording of `ExpectedDigestMismatch`, for both expectations, each
    compared by its reader before parsing: the cohort version's
    (`CohortVersionChanged`, `_resolve_registered`) and the checkpoint's
    (`CheckpointChanged`, `_read_checkpoint`). `found` is the digest the read
    has, None when there was nothing to read."""
    held = f"holds bytes {found[:12]}..." if found is not None else "is gone"
    return ExpectedDigestMismatch(
        f"{what} {held}, not the {expected[:12]}... this run was started for: it changed "
        "after it was chosen, so it is not measured under that choice. Nothing was written."
    )


def _resolve_generated(data_dir: Path, split: str) -> Tuple[CohortProvenance, Tuple[str, ...]]:
    """The split and its sibling, resolved. Stat only."""
    resolved = resolve_cohort(data_dir, split)
    siblings = tuple(name for name in GENERATED_SPLITS if name != split)
    for name in siblings:
        resolve_cohort(data_dir, name)
    return resolved, siblings


def _resolve_registered(
    data_dir: Path, label: str, registry: Optional[Path], training_evidence: Sequence[Path],
    *, expected_sha256: Optional[str] = None,
) -> Tuple[CohortVersionRead, Dict[str, Any], List[EvidenceCandidate]]:
    """The evidence candidates (listed, nothing read) and the version (one read
    of its `cohort.json`), with the block its report records.

    The evidence directories come first: they are the operator's arguments, and
    one known not to be a directory (absent, a file, a link loop, a name too
    long to exist) is refused before anything is read. One that exists and
    cannot be listed, or whose own state cannot be learned (its stat fails
    otherwise: a parent this account may not enter, an I/O error), is not
    refused: it stays in the list as a place R10 could not look in
    (`evidence_candidates`; K8-6 completion review, 2026-11-08).

    With `expected_sha256` (`--expect-version-sha256`) the read is compared
    before it is decoded: other bytes, or no version, are
    `ExpectedDigestMismatch`, never a malformed version or an interrupted import.
    """
    from src.evaluation.cohort_registry import CohortVersionChanged, resolve_version
    from src.evaluation.r10 import evidence_candidates

    if registry is None:
        raise ValueError("a registered cohort is resolved in a registry; none was given")
    candidates = evidence_candidates(data_dir, training_evidence)
    try:
        version = resolve_version(registry, label, expected_sha256=expected_sha256)
    except CohortVersionChanged as exc:
        raise _changed_since_chosen(f"the cohort version {label!r} ({exc.path})",
                                    exc.found, exc.expected) from None
    return version, cohort_version_block(version), candidates


def _read_generated(
    data_dir: Path, split: str, siblings: Tuple[str, ...]
) -> Tuple[SamplesRead, Dict[str, SamplesRead]]:
    """The split's samples and its sibling's, one read each, default fields."""
    from src.kg.storage.file_storage import read_samples

    return read_samples(data_dir, split), {name: read_samples(data_dir, name) for name in siblings}


def _read_version_samples(version: CohortVersionRead, *,
                          gene_fields: bool = False) -> SamplesRead:
    """The version's `samples.json`, one read, refused before it is parsed
    unless its digest is the one the version's `cohort.json` binds.

    A mismatch or a missing file means the registry was altered after the
    import, since a committed version's files are never rewritten; either is
    refused naming both files.

    **The samples read are the count the version records.** `cohort.json`'s
    `samples.n` and its count of the samples measured (a supplied cohort's
    `counts.ranked_eligible`, a generated split's `counts.samples`) become the
    report's and the ledger's denominators, so they must be the number of
    samples this run read and will rank; a `cohort.json` edited after the
    import, whose samples digest still matches, is otherwise recorded with
    counts that describe no run.
    """
    from src.evaluation.cohort_registry import CohortVersionRefused
    from src.kg.storage.file_storage import SamplesDigestMismatch, read_samples_file

    bound = version.manifest["samples"]["sha256"]
    try:
        samples = read_samples_file(version.samples_path, expected_sha256=bound,
                                    gene_fields=gene_fields)
    except SamplesDigestMismatch as exc:
        raise CohortVersionRefused(
            f"{version.samples_path} is not the samples {version.identity.path} binds "
            f"(its bytes are {exc.sha256[:12]}..., the version binds {bound[:12]}...): "
            "the registry was altered after the import, and its bytes were not parsed. "
            "Nothing was written."
        ) from None
    except FileNotFoundError:
        raise CohortVersionRefused(
            f"{version.samples_path} is missing, though {version.identity.path} binds it: "
            "the registry was altered after the import. Nothing was written."
        ) from None
    n_read = len(samples.samples)
    recorded_n = version.manifest["samples"]["n"]
    measured = "samples" if version.kind == protocols.GENERATED else "ranked_eligible"
    counted = version.manifest["counts"][measured]
    if not n_read == recorded_n == counted:
        raise CohortVersionRefused(
            f"{version.samples_path} holds {n_read} samples, and {version.identity.path} "
            f"records samples.n {recorded_n!r} and counts.{measured} "
            f"{counted!r}: the registry was altered after the import, and its "
            "counts would be recorded as this run's denominators. Nothing was written."
        )
    return samples


def _read_version_fixture(version: CohortVersionRead) -> Any:
    """A registered generated split's functional gene fixture, the one the
    version keeps (`read_generated_task_fixture`): its record and its split's
    rows, each read once and refused before it is parsed unless it is the
    bytes the version binds, then unless it is what the version records of
    it. Each refusal is the reader's own sentence, which names its cause, and
    says that nothing was written. The protocol judged the version's counts
    first, so a version that keeps none was refused for that data gap before
    anything was read."""
    from src.evaluation.cohort_registry import CohortVersionRefused, read_generated_task_fixture

    try:
        return read_generated_task_fixture(version)
    except CohortVersionRefused as exc:
        raise CohortVersionRefused(f"{_sentence(exc)} Nothing was written.") from None


def _verify_generated(
    manifest: ManifestRead, split: str, samples: SamplesRead, checked: Mapping[str, SamplesRead]
) -> None:
    """R2: both generated splits against the one manifest reading."""
    from src.evaluation.cohort import verify_cohort_reads

    verify_cohort_reads(
        manifest,
        {name: samples if name == split else checked[name] for name in GENERATED_SPLITS},
    )


def _verify_version_binding(
    version: CohortVersionRead, bound: Mapping[str, str], dataset_record: DatasetRecord
) -> None:
    """The cohort↔graph relation (M4 decision 7): the version's graph digests
    and dataset record against this run's, before the checkpoint is read."""
    from src.evaluation.cohort_registry import verify_cohort_binding

    verify_cohort_binding(version.manifest, bound, dataset_record.identity.sha256)


def _read_checkpoint(checkpoint: Path, device: torch.device, *,
                     expected_sha256: Optional[str] = None) -> CheckpointRead:
    """The checkpoint, one read at its resolved path, or a refusal naming it.

    With `expected_sha256` (`--expect-checkpoint-sha256`) the read is compared
    before torch parses it: other bytes, or no file, are `ExpectedDigestMismatch`
    (root-cause round, BACKLOG 43), never `UnparseableCheckpoint` or a
    `FileNotFoundError`.

    `read_checkpoint` passes on whatever torch raises for the bytes, as its
    contract says, and for bytes that are not a weights-only checkpoint that is
    a different type for each kind of junk (`UnpicklingError`; a `KeyError` or
    an `IndexError` for text; an `EOFError` for an empty file; a `RuntimeError`
    for a truncated archive) whose message names no file. So the measurement
    names it, as the graph readers do for a tensor file (`_read_tensors`), with
    torch's error chained (`UnparseableCheckpoint`). A file that cannot be read
    keeps the read's own `OSError`, which names it.
    """
    from src.utils.checkpoint_io import CheckpointChanged, read_checkpoint

    resolved = Path(checkpoint).resolve()
    try:
        return read_checkpoint(resolved, map_location=device, weights_only=True,
                               expected_sha256=expected_sha256)
    except CheckpointChanged as exc:
        raise _changed_since_chosen(f"the checkpoint {checkpoint} (read at {resolved})",
                                    exc.found, exc.expected) from None
    except (OSError, MemoryError):
        # A MemoryError is not a property of the file. Converting it would send
        # a capacity shortfall to whoever reads the message as a corrupt file.
        raise
    except RuntimeError as exc:
        # Neither is torch's own report of a failed allocation (c10's CPU
        # allocator raises a plain RuntimeError, a device `torch.OutOfMemoryError`),
        # nor, since the checkpoint is loaded onto the run's device, the
        # device's: a CUDA error (`torch.AcceleratorError`), or a CUDA device
        # on a host without CUDA, which `_resolve_device` refuses first for `main`.
        if (isinstance(exc, (torch.OutOfMemoryError, torch.AcceleratorError))
                or "can't allocate memory" in str(exc)
                or (device.type == "cuda" and not torch.cuda.is_available())):
            raise
        raise UnparseableCheckpoint(checkpoint, exc) from exc
    except Exception as exc:  # noqa: BLE001 — torch raises a different type for each kind of junk
        raise UnparseableCheckpoint(checkpoint, exc) from exc


def _r10(recorded: Any, samples: SamplesRead,
         candidates: Sequence[EvidenceCandidate]) -> Dict[str, Any]:
    """R10 from the checkpoint's own record of its training inputs, taken from
    its one read (`training_input_digests`), and the candidates.

    Recorded, never enforced (contract §5.4). **A candidate or an evidence
    directory that cannot be read does not stop the run** (K8-6r.3):
    `compute_r10` records it, reads the remaining candidates, and leaves a
    scope that none of them holds *unverifiable* with that reason
    (`search_incomplete`), never "not found". The run's required inputs were
    verified before this. A `MemoryError` reading a candidate is not converted:
    `compute_r10` names the candidate and the run ends as a resource failure,
    before anything is published.
    """
    from src.evaluation.r10 import compute_r10

    return compute_r10(recorded, samples.samples, candidates)


def measurement_input_digests(inputs: MeasurementInputs) -> Dict[str, str]:
    """The record of what a run consumed, by role, built only from its reads
    (contract M2.1, S7).

    **Only from the readers' results.** Every file role is the digest of the
    bytes a reader parsed: the checkpoint the model was built from, the cohort
    scored (a generated split's file or a version's `samples.json`), the three
    graph tensors encoded, and, for a generated split, the manifest those were
    verified against; a KG edge set's run records its pairs file as `pairs`
    in place of `samples`. Nothing here hashes a path, so a file replaced after its
    read cannot change what is recorded, and a digest that was never taken
    cannot be recorded as `None`.

    **`kg` is not a file this run read.** Measurement never parses `kg.json`;
    its role is the digest the run's manifest binds for the source graph, the
    graph the tensors scored were verified as the export of (M2.1 decision 2).
    The identification check compared `kg.json` on disk with that digest at the
    start of the run; it records nothing itself.

    `split_manifest` is recorded for a ``--split`` run only, the manifest its
    samples were verified against. A registered version's run reads the
    workspace's manifest too, for the graph binding, but its data are checked
    against the bytes the version binds, not against that manifest: a
    supplied cohort or a KG edge set was cut by no allocation, and a generated
    split version names the allocation that cut it by its own block (its kept
    split manifest and generation definition). The version's own manifest,
    those blocks included, is identified by `cohort_version`.

    Nothing globs the directory, so an unrelated file beside these does not
    change the record of a run that never read it.
    """
    from src.kg.artifacts import GRAPH_TENSOR_ROLES

    tensors = {role: inputs.graph.reads.get(role) for role in GRAPH_TENSOR_ROLES}
    # The data measured: a cohort's samples, or a KG edge set's pairs file.
    data = (("pairs", inputs.pairs.identity) if inputs.pairs is not None
            else ("samples", inputs.samples.identity))
    reads: Dict[str, Any] = {
        "checkpoint": inputs.checkpoint.identity,
        data[0]: data[1],
        **tensors,
    }
    if inputs.version is None:
        reads["split_manifest"] = inputs.manifest.identity
    if inputs.task_data is not None:
        reads["task_fixture"] = inputs.task_data.identity

    missing = sorted(role for role, read in reads.items() if read is None)
    if missing:
        raise ValueError(
            f"no read of {', '.join(missing)}, so there is no digest to record; a "
            "measurement record names only bytes a reader parsed"
        )
    digests = {role: read.sha256 for role, read in reads.items()}
    digests["kg"] = inputs.bound["kg"]
    return digests


def _resolve_device(requested: str) -> Tuple[torch.device, bool]:
    """Return the device and whether it is CUDA.

    **CUDA is a hard project requirement**, so `auto` falling back to CPU would
    silently produce a number that looks institutional and is not: different
    kernels, different reduction orders, and no statement at all about the
    hardware the tool actually runs on. `auto` therefore fails without CUDA rather
    than substituting a device nobody asked for.

    Explicit `--device cpu` stays available, because development in a container
    without a GPU is real work — but the manifest records `cuda_executed: false`,
    so a development number cannot later be quoted as one produced on the
    deployment hardware.

    An explicit `cuda` on a host without CUDA is refused here too, before
    anything is read, rather than by torch when the checkpoint is loaded onto
    the device after every workspace check has run.

    **Which requests need CUDA, and whether this host has it, is the one rule's**
    (`src.utils.training_device`: `wants_cuda`, `cuda_visible`), which training
    and serving ask too; the refusal is this command line's, in its own words.

    The boolean means only "this ran on CUDA". Whether the run is acceptable to
    the institution depends on which artifacts it consumed, which is checked by a
    person against the recorded digests, not here.
    """
    if training_device.wants_cuda(requested) and not training_device.cuda_visible():
        if requested == "auto":
            raise SystemExit(
                "--device auto requires CUDA, which is not available here.\n"
                "Hardware acceleration is a hard requirement for deployment, CUDA "
                "is currently the only supported backend, and every deployment "
                "environment has it, so a silent CPU fallback would produce a "
                "number that reads as institutional but is not.\n"
                "Pass --device cpu explicitly for development; the run is then "
                "recorded as cuda_executed=false."
            )
        raise SystemExit(
            f"--device {requested} requires CUDA, which is not available here.\n"
            "Pass --device cpu explicitly for development; the run is then "
            "recorded as cuda_executed=false."
        )

    device = torch.device("cuda" if requested == "auto" else requested)
    return device, device.type == "cuda"


@contextlib.contextmanager
def _execution_settings(deterministic: bool):
    """The run's numerical execution settings, set for the run and put back as
    they were after it, however it ends (`main` is also called in process, by
    the tests and the deployment probe, and torch's settings are global).

    **With `--deterministic`** (D5): PyTorch's deterministic algorithms on,
    **never warn-only**; cuDNN deterministic, its benchmark off; and
    `CUBLAS_WORKSPACE_CONFIG` set to `DETERMINISTIC_CUBLAS_CONFIGS[0]` when it
    is unset, which cuBLAS reads when CUDA first creates its handle -- so this
    runs before the device is resolved. Refused (`DeterministicExecutionUnsupported`,
    nothing read or written) rather than run in a state that is not what it
    would be recorded as: the variable set to a value PyTorch does not document
    as deterministic, or CUDA already initialised in this process with the
    variable unset. The manifest observes the settings in effect
    (`build_manifest`), and all three are in the semantics digest.

    **Without it**, nothing is changed, but deterministic algorithms left on in
    warn-only mode by an in-process caller are refused: the manifest would
    record a deterministic run whose non-deterministic operations only warned.
    """
    if (not deterministic and torch.are_deterministic_algorithms_enabled()
            and torch.is_deterministic_algorithms_warn_only_enabled()):
        raise DeterministicExecutionUnsupported(
            "deterministic algorithms are on in warn-only mode in this process, so the run "
            "would be recorded as deterministic although a non-deterministic operation "
            "would only warn. Run it as its own process, or with --deterministic. Nothing "
            "was read or written."
        )
    if not deterministic:
        yield
        return
    config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if config is not None and config not in DETERMINISTIC_CUBLAS_CONFIGS:
        raise DeterministicExecutionUnsupported(
            f"--deterministic: CUBLAS_WORKSPACE_CONFIG is {config!r}, which PyTorch does not "
            f"document as deterministic ({' or '.join(DETERMINISTIC_CUBLAS_CONFIGS)}). Unset "
            "it, and the run sets the first, or set one of those. Nothing was read or written."
        )
    if config is None and torch.cuda.is_initialized():
        raise DeterministicExecutionUnsupported(
            "--deterministic: CUDA was initialised in this process before "
            "CUBLAS_WORKSPACE_CONFIG could be set, so cuBLAS may already run without it. Run "
            "the measurement as its own process. Nothing was read or written."
        )
    saved = (torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled(),
             torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    if config is None:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = DETERMINISTIC_CUBLAS_CONFIGS[0]
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        yield
    finally:
        torch.use_deterministic_algorithms(saved[0], warn_only=saved[1])
        torch.backends.cudnn.deterministic = saved[2]
        torch.backends.cudnn.benchmark = saved[3]
        if config is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def _is_determinism_error(exc: BaseException) -> bool:
    """Whether torch refused an operation because deterministic execution was
    asked for: its messages name it ("does not have a deterministic
    implementation", "Deterministic behavior was enabled ..."), and nothing
    else this run raises does."""
    return "deterministic" in str(exc).lower()


def build_manifest(args: argparse.Namespace, graph_data: Dict[str, Any],
                   n_samples: int, device: torch.device, *,
                   digests: Mapping[str, str],
                   dataset_record: Mapping[str, Any],
                   regime: Any,
                   cohort_kind: str,
                   cohort_version: Optional[Mapping[str, Any]] = None,
                   r10: Optional[Mapping[str, Any]] = None,
                   cuda_executed: Optional[bool] = None,
                   model: Any = None,
                   semantics: Mapping[str, Any]) -> Any:
    """Build the manifest of one measurement: the protocol asked (`args.mode`)
    measured by its evaluator, whose `semantics` give the semantic fields.

    `digests` is the record of what the run read, from
    `measurement_input_digests` (contract M2.1, S7); nothing here hashes a file.

    `dataset_record` is the verified record's summary (`DatasetRecord.summary`,
    contract M3b): its binding state and its origin, recorded apart.

    `regime` is the `AutocastRegime` observed for the run's device
    (`observe_autocast_regime`) before the evaluator runs. It is required, and
    the evaluator refuses a manifest whose regime is not the one in effect when
    it ranks (`task_measurement._check_regime`).

    `model` is optional and is used only to **observe** whether what ran was a
    `torch.compile` wrapper object. Omitting it records
    `torch_compile_wrapped=None` — "not observed", which is deliberately not the
    same claim as "not compiled". Neither value says a compiled graph executed;
    see `observe_torch_compile_wrapper`.

    **The environment comes from the one collector training uses**
    (`collect_environment` for the device in effect, `code_revision` of this
    repository), and `software_revision` is that revision: the same commit
    `git rev-parse HEAD` names, so taking it from there changes no semantics
    digest. Recorded, never enforced (contract §5.3).

    **The kind of cohort is the kind the protocol judged**
    (`MeasurementInputs.data_kind`: `generated`, or the registered version's
    recorded kind), so the run is judged and recorded by one kind. With a
    version (`cohort_version_block`) the manifest is a registered version's:
    `split` is the version's role and the relations are a registered
    version's; `r10` is given for a supplied cohort version and only for one.
    Without one it is the generated split `args.split`, with no R10. The
    manifest refuses, when it is built, a kind that is not the version's (or,
    with no version, not `generated`) and an R10 that is not a supplied
    version's (`MeasurementManifest.__post_init__`).

    `n_samples` is the data's measured units: a cohort's samples, a KG edge
    set's positive edges.

    **The mode is the protocol asked, set here once** (`args.mode`, the
    `--mode` the run was started with), never by the evaluator. **The
    evaluator gives every other semantic field** (`semantics`, from
    `task_measurement.task_semantics`; `SEMANTIC_FIELDS`: the metric schema,
    candidate construction, batch size, score semantics, tie policy and model
    construction), and there is no default for any of them: a `semantics` that
    sets `mode`, lacks one of them or names another field is refused. Everything
    else, the regime, the digests, the relations, R10 and the environment, is
    built here the same way for every protocol.
    """
    from src.evaluation.measurement import (
        MeasurementManifest,
        expected_relations,
        observe_torch_compile_wrapper,
    )
    from src.utils.fingerprint import compute_fingerprint
    from src.utils.run_environment import code_revision, collect_environment

    if "mode" in semantics:
        raise ValueError("an evaluator's semantics do not set the manifest's mode: the mode is "
                         "the protocol asked (--mode)")
    missing = [name for name in SEMANTIC_FIELDS if name not in semantics]
    if missing:
        raise ValueError(f"the evaluator's semantics lack {missing}")
    unknown = sorted(set(semantics) - set(SEMANTIC_FIELDS))
    if unknown:
        raise ValueError(f"semantic values for fields an evaluator does not set: {unknown}")
    registered = cohort_version is not None
    code = code_revision(PROJECT_ROOT)
    return MeasurementManifest(
        mode=args.mode,
        split=cohort_version["role"] if registered else args.split,
        metric_schema_version=semantics["metric_schema_version"],
        cohort_kind=cohort_kind,
        n_samples=n_samples,
        candidate_construction=semantics["candidate_construction"],
        batch_size=semantics["batch_size"],
        score_semantics=semantics["score_semantics"],
        model_construction=semantics["model_construction"],
        canonical_tie_policy_version=semantics["canonical_tie_policy_version"],
        checkpoint_path=str(args.checkpoint),
        data_dir=str(args.data_dir),
        graph_fingerprint=compute_fingerprint(graph_data),
        artifact_digests=dict(digests),
        dataset_record=dict(dataset_record),
        cuda_executed=(
            device.type == "cuda" if cuda_executed is None else cuda_executed
        ),
        software_revision=code["revision"],
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        device=str(device),
        dtype=str(torch.get_default_dtype()),
        # Observed, not asserted. The evaluator opens no autocast context, but
        # a caller can, and a literal `False` then described a run that did not
        # happen.
        amp_enabled=regime.enabled,
        amp_dtype=regime.dtype,
        torch_compile_wrapped=observe_torch_compile_wrapper(model),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic if torch.cuda.is_available() else None,
        cudnn_benchmark=torch.backends.cudnn.benchmark if torch.cuda.is_available() else None,
        cohort_version=dict(cohort_version) if registered else None,
        relations=expected_relations(registered=registered),
        r10=dict(r10) if r10 is not None else None,
        environment={"facts": collect_environment(str(device)), "code": code},
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure a model on a cohort by an evaluation protocol this build "
                    "implements that the model's capabilities admit (what the Test page "
                    "runs)"
    )
    # The protocol names are read now, from the one definition, not copied at import.
    parser.add_argument("--mode", choices=protocols.names(), required=True,
                        help="The evaluation protocol: a measurement this build implements, "
                             "judged by what the model offers (its capability description: "
                             "heads and their scoring semantics, representations, "
                             "computation, inputs; src/evaluation/protocols.py), average "
                             "ranks (docs/working/PLAN_TEST_RESULTS.md §8). The checkpoint's "
                             "model must be one the protocol takes; the report's mode is the "
                             "protocol's name")
    parser.add_argument("--checkpoint", type=Path, required=True)
    # Text until the shared workspace rule has read it (`_named_workspace`): an
    # empty one is refused there, never read as "." (B2, 2026-12-15).
    parser.add_argument("--data-dir", default=None, metavar="PATH",
                        help="The workspace directory, by its path. A measurement names its "
                             "workspace by this or --workspace; none is assumed")
    parser.add_argument("--workspace", default=None, metavar="NAME",
                        help="The workspace, by its name in the workspaces folder in effect "
                             "(Settings › Data locations, or SHEPHERD_WORKSPACES_ROOT set for "
                             "this command), as the dashboard lists it; or --data-dir")
    cohort = parser.add_mutually_exclusive_group(required=True)
    cohort.add_argument("--split", metavar="{train,val}", help=SPLIT_ARGUMENT_HELP)
    cohort.add_argument("--cohort", metavar="LABEL", help=COHORT_ARGUMENT_HELP)
    parser.add_argument("--registry", type=Path, default=None, metavar="DIR",
                        help="The registry --cohort was imported into: an absolute path "
                             "outside the repository that already exists, the deployment's. "
                             "Omitted with --cohort, the results registry in effect "
                             "(Settings › Data locations, or SHEPHERD_REGISTRY set for this "
                             "command); with neither the run is refused. Refused with --split")
    parser.add_argument("--training-evidence", type=Path, action="append", default=None,
                        metavar="DIR",
                        help="A directory whose *_samples.json files (not recursive) may "
                             "hold the training or validation inputs the checkpoint "
                             "records, for R10, after the workspace's own splits. Only "
                             "bytes whose digest the checkpoint records count; a scope "
                             "whose bytes are found nowhere is unverifiable, never "
                             "zero. A path that is not a directory is refused; one that "
                             "cannot be checked or listed is not looked in, and R10 "
                             "names it for a scope found nowhere else. Repeatable; "
                             "--cohort only, and a supplied cohort version's: refused "
                             "for a KG edge set, whose run records its exposure instead, "
                             "and for a generated split, whose relation to training is "
                             "its disease allocation's")
    parser.add_argument("--record", action="store_true",
                        help="Register the kept report in evaluations.json beside the "
                             "checkpoint, as scripts/record_evaluation.py --report "
                             "would. A refused registration exits 3; the report is kept "
                             "unless it is no longer the one the run published. --cohort "
                             "only, a registered version of any kind: a report from --split is "
                             "not registered, because it has no registered version (the same "
                             "split kept with scripts/import_cohort.py --kind generated is "
                             "measured with --cohort and registered); its report and ranks "
                             "stay at --output")
    parser.add_argument("--output", type=Path, default=None,
                        help="Where a generated split's measurement JSON is written: a new "
                             "file. The per-sample ranks go beside it, as <output "
                             "stem>_ranks.json; neither it nor its ranks file may exist, and "
                             "neither is ever replaced. Required with --split; refused with "
                             "--cohort, whose report the registry's report store keeps")
    parser.add_argument("--batch-size", type=_positive_int, default=32,
                        help="What is scored per chunk (a positive integer): patients for a "
                             "task protocol, (positive, negative) pairs for "
                             "kg_link_prediction. Recorded on the manifest: it can move the "
                             "numbers at floating-point level")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"],
                        help="auto requires CUDA and fails without it. Explicit cpu "
                             "is permitted for development and records "
                             "cuda_executed=false in the manifest")
    parser.add_argument("--deterministic", action="store_true",
                        help="Run with PyTorch's deterministic algorithms (never warn-only), "
                             "cuDNN deterministic and its benchmark off, and "
                             f"CUBLAS_WORKSPACE_CONFIG={DETERMINISTIC_CUBLAS_CONFIGS[0]} when "
                             "unset. An operation with no deterministic implementation "
                             "refuses the run; it never falls back. Recorded on the manifest, "
                             "so a deterministic run is a different measurement key")
    parser.add_argument("--expect-checkpoint-sha256", type=_sha256_argument, default=None,
                        metavar="HEX",
                        help="Refuse before measuring unless the checkpoint read has this "
                             "SHA-256 (the one chosen for this run)")
    parser.add_argument("--expect-version-sha256", type=_sha256_argument, default=None,
                        metavar="HEX",
                        help="Refuse before measuring unless the cohort version's "
                             "cohort.json read has this SHA-256. --cohort only")
    parser.add_argument("--outcome", type=Path, default=None, metavar="FILE",
                        help="Write the run's outcome as JSON to FILE (a new file: it must "
                             "not exist, and its directory must): the report's path, run id "
                             "and digest, and whether it "
                             "was registered and why. Written once the report is published "
                             "and again at the end; nothing is written to it when the run is "
                             "refused before its report. --cohort only")
    args = parser.parse_args(argv)
    args.training_evidence = list(args.training_evidence or [])
    _refuse_mixed_arguments(parser, args)
    return args


def _positive_int(value: str) -> int:
    """A positive integer: refused at the command line, before the GPU lock or
    any read."""
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not an integer") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"{value!r} is not a positive integer")
    return number


def _sha256_argument(value: str) -> str:
    """A SHA-256 as the lists show it: 64 lowercase hexadecimal digits."""
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a SHA-256 (64 lowercase hexadecimal digits)")
    return value


def _refuse_mixed_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse an argument that belongs to the other kind of cohort (M4 decision
    8), before the device is resolved or anything is read. `parser.error` exits
    with status 2 and one message."""
    if args.split is not None:
        given = [flag for flag, value in (("--registry", args.registry),
                                          ("--training-evidence", args.training_evidence),
                                          ("--record", args.record),
                                          ("--expect-version-sha256",
                                           args.expect_version_sha256),
                                          ("--outcome", args.outcome)) if value]
        if given:
            parser.error(
                f"{', '.join(given)} apply to a registered version (--cohort LABEL "
                "--registry DIR) only: a report from --split has no registered version, so it "
                "is not registered (the same split kept with scripts/import_cohort.py --kind "
                "generated is measured with --cohort and registered), and R10 is not computed "
                "for it. Nothing was read or written."
            )
        if args.output is None:
            parser.error(
                "--split needs --output: a generated split's report is written where you "
                "say. Nothing was read or written."
            )
        return
    # A --cohort run with no --registry measures in the results registry in
    # effect (`_refuse_another_registry`), the only one it may measure in;
    # with none set it is refused there, naming the setting and the flag.
    if args.output is not None:
        parser.error(
            "--output does not apply to --cohort: a registered version's report is kept in "
            "the registry's report store, <registry>/versions/<label>/reports/<run id>/. "
            "Nothing was read or written."
        )


def _ranks_path(output: Path) -> Path:
    """Where a generated split's ranks go: `<output stem>_ranks.json` beside
    `output`. The one name the check, the publication and the failure message
    use."""
    return output.with_name(f"{output.stem}_ranks.json")


def _check_generated_targets(output: Optional[Path]) -> None:
    """Refuse a generated split's run whose report or ranks file is already
    there, before the GPU lock and anything is read (K8-6r.4).

    A ``ValueError`` ending "Nothing was read or written." when `output` is a
    directory, or when `output` or its ranks file exists (``lexists``: a link,
    even a dangling one, counts). What is found is named: an empty file at
    `output` is a place an earlier run claimed and whose publication failed,
    not a report, and ranks with no report at `output` are an interrupted
    publication, not a result. Only those two names are looked at, so each
    is said with what else it may be: another run's publication not yet
    finished leaves the same files, and the ranks name may hold a file
    another `--output` wrote (one with the same stem, or one named so). Each
    is left in place: nothing is deleted or renamed to make room. The check
    creates no directory. It is not the guarantee: a file that appears after
    it is still never overwritten (`_publish_generated`).
    """
    if output is None:
        return
    if output.is_dir():
        raise ValueError(
            f"--output {output} is a directory; it names the new file a generated split's "
            "report is written to. Nothing was read or written.")
    ranks = _ranks_path(output)
    report_there = os.path.lexists(output)
    report_empty = report_there and _empty_file(output)
    found = []
    if report_empty:
        found.append(f"{output} is an empty file: a claimed place whose publication failed, "
                     "or another run's not yet finished, not a report")
    elif report_there:
        found.append(f"{output} exists")
    if os.path.lexists(ranks):
        if report_there and not report_empty:
            found.append(f"{ranks} exists")
        else:
            found.append(f"{ranks} exists with no report at {output}: ranks a run on this "
                         "--output left with no report are an interrupted publication, or "
                         "another run's not yet finished, not a result; it may also be a file "
                         "another --output wrote under that name")
    if found:
        raise ValueError(
            f"--output {output} cannot be used: {'; '.join(found)}. A generated split's run "
            "writes its report and its ranks as new files: it never replaces a file, nor "
            "deletes or renames one to make room, so what is there stays as it is. Measure "
            "again to a new --output. Nothing was read or written.")


def _empty_file(path: Path) -> bool:
    """A regular file of no bytes at `path` itself (a link is not followed)."""
    try:
        found = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(found.st_mode) and found.st_size == 0


def _publish_generated(result: ModeResult, output: Path) -> Tuple[Path, Path]:
    """A generated split's report at `output` and its ranks beside it, each a
    new file that never replaces one (K8-6r.4).

    Both are encoded before anything is written, so a value JSON cannot hold
    refuses with nothing on disk. Then each is staged and placed with
    `publish_bytes(..., replace=False)`: the ranks first and the report last,
    as the commit point. A run that finds its ranks file taken (another run's
    ranks appeared after `_check_generated_targets`) writes nothing; one whose
    report then fails leaves its own ranks with no report beside them, which
    the next run on that path is refused by, so they are never paired with
    another run's report. No earlier file is deleted or renamed. The parent
    directory is made here, at publication only.
    """
    from src.utils.file_modes import publish_bytes

    ranks_path = _ranks_path(output)
    report_bytes = json.dumps(result.to_dict(), indent=2, allow_nan=False).encode("utf-8")
    ranks_bytes = json.dumps(result.to_ranks(), indent=2, allow_nan=False).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    publish_bytes(ranks_path, ranks_bytes, replace=False)
    publish_bytes(output, report_bytes, replace=False)
    return output, ranks_path


def _publish_to_store(
    result: Any, inputs: MeasurementInputs
) -> Tuple[str, Path, str]:
    """A registered version's report in a new run directory of its report store.

    Encoded as every registry file is (`encode_json`) and checked to encode
    before the run directory exists. Then the run's kept output is published
    -- a patient cohort's `ranks.json`, or a KG edge set's `scores.bin`
    (`SCORES_FILE`: each pair's raw scores and state, streamed into the run
    directory in chunks and placed whole, never replacing a file,
    `publish_chunks(replace=False)`) -- and `report.json` last, carrying
    ``"ranks": {"file", "sha256"}`` or ``"scores": {"file", "sha256", "rows",
    ...}`` (`LinkPredictionResult.scores_block`) with the digest the
    publication returned for the bytes it wrote: the report is the commit
    point, and a run directory without one is an interrupted write that nothing
    registers. Returns the run id, the report's path, and the digest
    `publish_bytes` returned for the report bytes it wrote: `--record` registers
    only a report that still holds exactly those bytes (`MeasuredRun`).
    """
    from datetime import datetime, timezone

    from src.evaluation.cohort_registry import SCORES_FILE, create_report_dir, encode_json
    from src.utils.file_modes import publish_bytes, publish_chunks

    report = result.to_dict()
    scored_pairs = inputs.data_kind == protocols.KG_EDGES
    ranks_bytes = None if scored_pairs else encode_json(result.to_ranks())
    encode_json(report)  # refuses a value JSON cannot hold before anything exists
    run_id, run_dir = create_report_dir(
        inputs.version, inputs.checkpoint.identity.sha256, datetime.now(timezone.utc)
    )
    if scored_pairs:
        scores_sha256, size = publish_chunks(run_dir / SCORES_FILE, result.scores_chunks(),
                                             replace=False)
        report["scores"] = result.scores_block(SCORES_FILE, scores_sha256, size)
    else:
        ranks_sha256 = publish_bytes(run_dir / RANKS_FILE, ranks_bytes)
        report["ranks"] = {"file": RANKS_FILE, "sha256": ranks_sha256}
    report_path = run_dir / REPORT_FILE
    report_sha256 = publish_bytes(report_path, encode_json(report))
    return run_id, report_path, report_sha256


def _sentence(exc: BaseException) -> str:
    """`exc`'s message ending in a full stop, so a sentence can follow it: an
    `OSError`'s never does ("[Errno 28] No space left on device: '...'")."""
    text = str(exc).rstrip()
    return text if text.endswith(".") else f"{text}."


def _publication_failure(
    exc: Exception, inputs: MeasurementInputs, output: Optional[Path]
) -> ReportNotWritten:
    """A failed publication, saying what it may have left on disk.

    `publish_bytes` leaves its target as it was, and each kind of cohort
    publishes its report last, so a failure leaves at most what was published
    before it: for a generated split, which replaces no file (K8-6r.4), this
    run's ranks beside `output` with no report, and, where the filesystem has
    no hard links, an empty file this run claimed at `output` or at the ranks;
    for a registered version, a new run directory, empty or holding only
    `RANKS_FILE`, with no report to commit it. Which of those happened depends
    on the step that failed, so the message says "may" (a KG edge set's run
    keeps `scores.bin` where a cohort's keeps `ranks.json`). A generated split's
    file that is already taken (`FileExistsError` naming it, raised only when
    something appeared there after `_check_generated_targets`) is said exactly:
    a taken ranks file means this run wrote no file at all; a taken report
    means this run's ranks are beside a report that is not this run's.

    **`create_report_dir`'s own refusal is kept as it is.** Its text already
    says what it created ("Nothing was written." before the run directory, or
    "Only the empty run directory ... was created" after it), and is the only
    `RegistryRefused` publication raises.
    """
    from src.evaluation.cohort_registry import REPORTS_DIR, RegistryRefused

    if isinstance(exc, RegistryRefused):
        return ReportNotWritten(str(exc))
    if inputs.version is None:
        ranks = _ranks_path(output)
        if isinstance(exc, FileExistsError) and exc.filename == str(ranks):
            return ReportNotWritten(
                f"{_sentence(exc)} No file was replaced, and this run wrote no file: {ranks} "
                f"appeared after this run checked it and is not this run's, and {output} was "
                "not written. Measure again to a new --output."
            )
        if isinstance(exc, FileExistsError) and exc.filename == str(output):
            return ReportNotWritten(
                f"{_sentence(exc)} No file was replaced. {output} appeared after this run "
                f"checked it and is not this run's report; {ranks} holds this run's ranks, "
                "which do not belong to that file. Measure again to a new --output."
            )
        return ReportNotWritten(
            f"{_sentence(exc)} No file was replaced. No report was written at {output}; "
            f"{ranks} may hold this run's ranks, or an empty file this run claimed, with no "
            f"report beside it, an interrupted write, and {output} may be an empty file this "
            "run claimed. Measure again to a new --output."
        )
    from src.evaluation.cohort_registry import SCORES_FILE

    kept = SCORES_FILE if inputs.data_kind == protocols.KG_EDGES else RANKS_FILE
    return ReportNotWritten(
        f"{_sentence(exc)} No {REPORT_FILE} was published, so this run kept no report and "
        f"nothing can register it. A new run directory in "
        f"{inputs.version.directory / REPORTS_DIR} may exist, empty or holding only "
        f"{kept}: an interrupted write, which nothing registers. Measure again to "
        "keep a report."
    )


def _failure_after_publishing(
    exc: Exception, inputs: MeasurementInputs, report_path: Path
) -> FailedAfterPublishing:
    """A failure after the report was published, saying where it is.

    For a registered version of any kind, whether `--record` got as far as
    the ledger is not known here, so the message gives the command that
    registers the report later: run for a report already registered, it says
    so and writes nothing.
    """
    said = f"{_sentence(exc)} The report was written: {report_path}."
    if inputs.version is not None:
        measured = Path(inputs.checkpoint.identity.path)
        said += (" To register it, or to see that it already is: "
                 f"{register_later_command(report_path, measured)}")
    return FailedAfterPublishing(said)


def register_later_command(report_path: Path, checkpoint: Path) -> str:
    """The command that registers a kept report later, printed for the operator
    to paste.

    **`--checkpoint` names the file this run measured**: its read's path,
    resolved when it was read. `record_evaluation.py` then hashes that one file
    against the report, whatever its name (a directory is searched for `*.pt`
    files only), and files the ledger beside it, where the service reads it.

    **Each path is double-quoted**, so a path with a space (a Windows user
    profile, "My Models") stays one argument whether the line is pasted into a
    POSIX shell, cmd or PowerShell. `shlex.quote` would be right for POSIX
    shells only: cmd does not understand its single quotes. Double quotes
    protect ordinary paths; a path holding a double quote, `$`, a backtick, `%`
    or `!` is expanded by one shell or another and has to be quoted by hand.
    """
    return (f'python scripts/record_evaluation.py --report "{report_path}" '
            f'--checkpoint "{checkpoint}"')


def _registration_outcome(requested: bool, **fields: Any) -> Dict[str, Any]:
    """The ``registration`` block of the `--outcome` file. Before an attempt it
    says so (``registered`` is `None`: not yet established); without
    `--record` it says the report was not registered because none was asked
    (`_offer_later_registration`)."""
    if not requested:
        return {"requested": False, "registered": False, "outcome": "not_requested",
                "sequence": None, "ledger": None,
                "why": fields.get("why", "--record was not given; the report is kept for a "
                                         "later registration")}
    block = {"requested": True, "registered": None, "outcome": None, "sequence": None,
             "ledger": None, "why": "registration had not been attempted when this was written"}
    block.update(fields)
    return block


def _register(
    report_path: Path, report_sha256: str, inputs: MeasurementInputs
) -> Tuple[int, Dict[str, Any]]:
    """`--record`: the report this run published into the ledger beside the
    checkpoint this run read. Returns the status and what the `--outcome` file
    says about the registration.

    Through `register_report`, the function `record_evaluation.py --report`
    uses, given what this run holds about itself (`MeasuredRun`): its checkpoint
    read's identity -- the path read at its resolved form (M4 decision 15) and
    the digest of those bytes, so the weights are not hashed again -- and the
    digest of the report bytes it published. The report is read back, and
    registered only if it still holds those bytes and names that checkpoint; a
    file replaced after publication is refused, not filed in this run's name.

    A refusal returns `EXIT_NOT_REGISTERED` with the reason. When the report is
    still the one published, it is kept and the command that registers it later
    is printed -- unless its
    registry is no longer the deployment's (`NotFromTheDeploymentRegistry`: the
    deployment's registry setting resolves elsewhere than when the run was
    allowed to start, the link it names retargeted during the run, say; the run
    itself reads and writes through the registry root resolved once before it
    started, so a retargeted `--registry` cannot cause this), when that command
    would be refused the same way; when the
    file no longer holds it -- replaced, changed, damaged, removed, unreadable
    or no longer in the store (`ReportNotAsPublished`) -- the run's own report
    may be gone, and the operator is told to re-measure. A registration that
    stands although the version's usage history could not be appended says so
    on stderr.

    **A registered run prints two notes that decide nothing** (policy rev 16,
    K8-6r.2): how its record differs from the other records of its condition
    group (`group_note`: every run is kept as recorded; deterministic runs that
    differ are flagged for investigation), and a possible overlap with records
    merged before each run had its own record (`historical_note`: not
    confirmed). No other run's report or result refuses this registration.
    """
    from src.evaluation.registration import (
        MeasuredRun,
        NotFromTheDeploymentRegistry,
        RegistrationRefused,
        ReportNotAsPublished,
        group_note,
        historical_note,
        register_report,
    )

    measured = Path(inputs.checkpoint.identity.path)
    try:
        registered = register_report(
            report_path,
            measured=MeasuredRun(inputs.checkpoint.identity, report_sha256),
        )
    except ReportNotAsPublished as exc:
        print(
            f"\nNOT REGISTERED. {exc}\n"
            "The measurement itself succeeded; nothing at that path is offered for a "
            "later registration in this run's name.",
            file=sys.stderr,
        )
        return EXIT_NOT_REGISTERED, _registration_outcome(
            True, registered=False, outcome="refused", why=str(exc))
    except NotFromTheDeploymentRegistry as exc:
        print(
            f"\nNOT REGISTERED. {exc}\n"
            f"The measurement succeeded and its report is kept at {report_path}. No "
            "register-later command is offered: from that registry it would be refused the "
            "same way.",
            file=sys.stderr,
        )
        return EXIT_NOT_REGISTERED, _registration_outcome(
            True, registered=False, outcome="refused", why=str(exc))
    except RegistrationRefused as exc:
        print(
            f"\nNOT REGISTERED. {exc}\n"
            f"The measurement succeeded and its report is kept at {report_path}.\n"
            "Register it later with:\n"
            f"  {register_later_command(report_path, measured)}",
            file=sys.stderr,
        )
        return EXIT_NOT_REGISTERED, _registration_outcome(
            True, registered=False, outcome="refused", why=str(exc))
    sequence = registered.record["registration"]["sequence"]
    said = {
        "registered": f"Registered as record {sequence}",
        "already_registered": f"Already held as record {sequence}; nothing written",
    }[registered.outcome]
    print(f"\n{said} in {registered.ledger_path}")
    for note in (group_note(registered), historical_note(registered)):
        if note is not None:
            print(note)
    why = said
    if registered.usage_history_problem is not None:
        print(f"NOTE: {registered.usage_history_problem}.", file=sys.stderr)
        why = f"{said}; {registered.usage_history_problem}"
    return 0, _registration_outcome(
        True, registered=True, outcome=registered.outcome, sequence=sequence,
        ledger=str(registered.ledger_path), why=why)


def _offer_later_registration(inputs: MeasurementInputs, report_path: Path) -> Dict[str, Any]:
    """Without `--record`: say the report was not registered and print the
    command that registers it later. Returns what the `--outcome` file says
    about the registration.

    **The command is always printed** (policy rev 16, K8-6r.2), for a run on
    a registered version of any kind (research comparison Stage 6): a
    registration reads only the run it registers, so no other run's report or
    result can refuse it, and nothing is checked here.
    """
    command = register_later_command(report_path, Path(inputs.checkpoint.identity.path))
    print(f"\nNot registered (no --record). Register it with:\n  {command}\n")
    return _registration_outcome(False)


def _check_outcome_target(path: Optional[Path]) -> None:
    """Refuse an `--outcome` file that cannot be written, before anything is
    read: its directory must exist (none is created), and it must not be one.

    **Nor may it exist** (a link, even a dangling one, included). A run refused
    before its report writes no outcome file, so a file already there -- an
    earlier run's, with ``"complete": true`` -- would be read as this run's
    outcome; and a path named by mistake would replace a file that is not an
    outcome at all. The run's own second write still replaces its first.
    """
    if path is None:
        return
    if path.is_dir():
        raise ValueError(f"--outcome {path} is a directory; it names the file the run writes "
                         "its outcome to. Nothing was read or written.")
    if not path.parent.is_dir():
        raise ValueError(f"--outcome {path}: its directory {path.parent} does not exist, and "
                         "none is created. Nothing was read or written.")
    if os.path.lexists(path):
        raise ValueError(
            f"--outcome {path} already exists. The run writes a new file there and never "
            "replaces one, so a file an earlier run left is not read as this run's outcome "
            "and a file named by mistake is not overwritten. Name a new file, or move that "
            "one away. Nothing was read or written."
        )


def _write_outcome(
    path: Path,
    *,
    complete: bool,
    inputs: MeasurementInputs,
    run_id: str,
    report_path: Path,
    report_sha256: str,
    deterministic: bool,
    registration: Mapping[str, Any],
    mode: str,
) -> None:
    """The `--outcome` file: what this run did, once its report is published
    (``complete`` false) and again at the end (``complete`` true), each time
    staged and renamed into place, so a reader sees one whole version.

    It names the report the run published (path, run id, digest), the checkpoint
    it read (resolved path and digest), the version, the measurement mode (an
    added key: a reader that ignores unknown keys is unaffected), whether the run
    was deterministic, and whether the report was registered and why. **What the
    run did, not the record:** whether the report is still kept and registered
    is read from the store and the ledger (`registration.report_state`), and
    ``complete`` false means the run stopped after publishing, so its later
    steps are unknown here. No path in it is an identity; the digests are.
    """
    from src.evaluation.cohort_registry import encode_json
    from src.utils.file_modes import publish_bytes

    block = inputs.cohort_version
    publish_bytes(path, encode_json({
        "what_this_is": ("the outcome of one measure_scorer run, written by the run; the "
                         "report store and the ledger beside the checkpoint are the record"),
        "schema_version": OUTCOME_SCHEMA_VERSION,
        "complete": complete,
        "run_id": run_id,
        "report": str(report_path),
        "report_sha256": report_sha256,
        "checkpoint": str(inputs.checkpoint.identity.path),
        "checkpoint_sha256": inputs.checkpoint.identity.sha256,
        "cohort": {"label": block["label"], "role": block["role"],
                   "manifest_sha256": block["manifest_sha256"]},
        "mode": mode,
        "deterministic": deterministic,
        "registration": dict(registration),
    }))


def _record_run(inputs: MeasurementInputs, result: ModeResult, run_id: str,
                report_sha256: str, record_requested: bool) -> None:
    """This run in its version's usage history (D4), right after its report is
    published: which weights, which report, its result and whether it was
    deterministic. A failure is re-raised saying this run is not in it."""
    from src.evaluation.report_store import record_test_run

    manifest = result.manifest
    try:
        record_test_run(
            inputs.version, run_id=run_id, report_sha256=report_sha256,
            checkpoint_sha256=inputs.checkpoint.identity.sha256,
            metrics=result.authoritative_metrics, n_ranked=result.n_ranked,
            deterministic=bool(manifest.deterministic_algorithms), device=manifest.device,
            record_requested=record_requested, mode=manifest.mode,
        )
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"the cohort version's usage history could not be appended, so this run is not "
            f"in it ({type(exc).__name__}: {exc})"
        ) from exc


def _r10_label_text(label: str, value: Mapping[str, Any], evidence_state: str) -> str:
    """One R10 label's state in the caveats' words, with its count and
    denominator only where the state has one -- the words the Diagnosis panel
    shows for the record.

    **"unverifiable" and "no validation inputs recorded" are words, never a
    number,** and an unverifiable label gives its scope's reason
    (`R10_UNVERIFIABLE_REASON`): bytes not found, found and not readable, a
    place that may hold them that could not be read (its path and error are on
    the evidence line above the labels), or a checkpoint that names no such
    file, which no `--training-evidence` can help.
    **"none" says it is not evidence about data outside the recorded inputs.**
    The raw state stays in the report, which holds no prose.
    """
    from src.evaluation.caveats import R10_STATE_TEXT, R10_UNVERIFIABLE_REASON

    state = value["state"]
    words = R10_STATE_TEXT[state]
    if state == "unverifiable":
        words = R10_UNVERIFIABLE_REASON.get(evidence_state, words)
    if state not in ("overlap", "none"):
        return words
    if label == "disease_overlap":
        return (f"{words} — {value['k']} of {value['n']} distinct test diseases; "
                f"{value['cases']} test cases with one of them")
    return f"{words} — {value['k']} of {value['n']} test cases"


def _print_kg_edges_summary(inputs: MeasurementInputs, result: Any) -> None:
    """A KG edge set's run: which version, its counts with their units, the
    exposure's reading and the scores kept. Aggregates only; no edge."""
    block = inputs.cohort_version
    evidence = result.sampler_evidence
    print(f"\nKG edge set {block['label']} (role {block['role']}), manifest sha256 "
          f"{block['manifest_sha256'][:12]}...")
    for name, value in evidence["counts"].items():
        print(f"  {name}: {value} ({evidence['count_units'][name]})")
    exposure = result.exposure
    print(f"\nExposure ({exposure['definition_version']}): {exposure['reading']}")
    if exposure["reason"]:
        print(f"  {exposure['reason']}")
    passing = exposure["measurement_message_passing"]
    print(f"  message passing: {passing['graph']}; measured edges in it: "
          f"{passing['measured_edges_in_it']}")
    print(f"  {exposure['caveat']}")


def _print_generated_summary(inputs: MeasurementInputs, result: Any) -> None:
    """A registered generated split's run: which version, under its role as
    recorded (train or val, never presented as test or as a supplied
    cohort), its counts with their units, its generation identity, and, for a
    protocol that scores its functional gene fixture, the fixture's rows
    scored. Aggregates only; no sample. There is no R10: a generated split's
    relation to training is its allocation's."""
    from src.evaluation.cohort_registry import version_words

    block = inputs.cohort_version
    generation, split_manifest = block["generation"], block["split_manifest"]
    words = version_words(block["kind"], block["role"])
    print(f"\n{words[:1].upper()}{words[1:]}: {block['label']}, manifest sha256 "
          f"{block['manifest_sha256'][:12]}...")
    for name, value in block["counts"].items():
        print(f"  {name}: {value} ({block['count_units'][name]})")
    print(f"  generation: {generation.get('algorithm')} v{generation.get('algorithm_version')}, "
          f"split manifest sha256 {split_manifest['sha256'][:12]}...")
    if inputs.task_data is not None:
        fixture = block["task_fixture"]
        print(f"  scored: its {fixture['label']} ({fixture['rule']}, seed {fixture['seed']}), "
              f"{result.n_ranked} ranked of {fixture['samples']['n']} rows")


def _print_registered_summary(inputs: MeasurementInputs, result: ModeResult, run_id: str,
                              report_path: Path) -> None:
    """Which version, its coverage with every denominator, and R10's labels
    (a KG edge set's run: `_print_kg_edges_summary`; a generated split's:
    `_print_generated_summary`).

    Each R10 label is shown in the caveats' words (`_r10_label_text`), then the
    four label definitions once, as the Diagnosis panel shows them: the operator
    reading the console is told what a phenotype-set overlap compares and what
    "none" does not establish, without either being written into the report.

    Aggregates and paths on the operator's machine only; no case id."""
    from src.evaluation.caveats import R10_LABEL_TEXT, R10_STATE_TEXT
    from src.evaluation.r10 import R10_LABELS, R10_SCOPES

    if inputs.data_kind in (protocols.KG_EDGES, protocols.GENERATED):
        (_print_kg_edges_summary if inputs.data_kind == protocols.KG_EDGES
         else _print_generated_summary)(inputs, result)
        print(f"\nReport: {report_path}\nRun id: {run_id}")
        return
    block = inputs.cohort_version
    counts = block["counts"]
    excluded = ", ".join(f"{name} {n}" for name, n in counts["excluded"].items())
    print(f"\nCohort version {block['label']} (role {block['role']}), manifest sha256 "
          f"{block['manifest_sha256'][:12]}...")
    print(f"  coverage: {result.n_ranked} ranked of {counts['source_cases']} source cases; "
          f"{counts['n_excluded']} excluded ({excluded})")
    print("\nR10, against the inputs this checkpoint records:")
    for scope, _ in R10_SCOPES:
        entry = inputs.r10[scope]
        evidence = entry["evidence"]
        where = f" at {evidence['path']}" if evidence["path"] else ""
        problem = f" ({evidence['problem']})" if evidence["problem"] else ""
        print(f"  {scope} evidence: {evidence['state']}{where}{problem}")
        for label in R10_LABELS:
            name = R10_LABEL_TEXT[scope][label]["name"]
            print(f"    {name:34s} {_r10_label_text(label, entry[label], evidence['state'])}")
    print("\nR10 labels:")
    for scope, _ in R10_SCOPES:
        for label in R10_LABELS:
            text = R10_LABEL_TEXT[scope][label]
            print(f"  {text['name']}: {text['definition']}.")
    print(f'  A "none" label: {R10_STATE_TEXT["none"]}.')
    print(f"\nReport: {report_path}\nRun id: {run_id}")


def main(argv: Optional[List[str]] = None) -> int:
    from src.utils.logger import job_logging

    job_logging("%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    args.data_dir = _named_workspace(args)
    _check_outcome_target(args.outcome)
    _check_generated_targets(args.output)
    registry = _refuse_another_registry(args)
    _refuse_a_record_kept_apart(args)
    # **One managed GPU job at a time** (M5): the deployment's GPU lock, taken
    # before the device is resolved or anything is read, and held until this
    # returns; the kernel releases it however the process ends. A busy lock is
    # `GpuLockBusy`, an OSError, so the program entry refuses with exit 1 and
    # "Nothing was written." The execution settings are set inside it, before
    # the device is resolved and CUDA initialised, and put back as they were
    # when the run ends, whatever ended it (`_execution_settings`).
    with take_gpu_lock("test" if args.cohort is not None else "split measurement",
                       "measure_scorer.py", log=logger):
        with _execution_settings(args.deterministic):
            return _run(args, registry=registry)


def _named_workspace(args: argparse.Namespace) -> Path:
    """**The workspace this measurement names** (DLU round 2, 2026-12-09), by
    the rule train_model.py applies (`server_lists.command_workspace`):
    ``--workspace NAME``, the workspace the server lists under that name in
    the workspaces folder in effect, or ``--data-dir PATH``, taken as given.
    Neither or both, or either empty: refused (a ValueError, exit 1) before
    anything is read; the path is a Path only once the rule has read its text."""
    from src.api.services.server_lists import command_workspace

    return Path(command_workspace(args.workspace, args.data_dir, what="A measurement"))


def _refuse_another_registry(args: argparse.Namespace) -> Optional[Path]:
    """**A `--cohort` run measures in the deployment's registry only** (D7,
    BACKLOG 37), checked before the GPU lock, the device or any input: the
    registry rule first (`validate_registry`, its own refusal), then the rule
    every registration applies (`deployment_registry_refusal`: `--registry`
    and the deployment's registry, `SHEPHERD_REGISTRY` else the saved one,
    compared by resolved path; neither set, refused). A run
    in another directory -- a copy of the registry, say -- would be in that
    copy's usage history only, which the service never reads, and its report
    could not be registered. A generated split has no registry (None).

    **Without ``--registry``** (DLU round 2, 2026-12-09) the root is the
    deployment's own, read by the shared resolution
    (`server_settings.command_folder`: SHEPHERD_REGISTRY set for this command,
    else the results registry saved in Settings › Data locations, by its
    rule); with neither, refused in words that name the setting and the flag
    (a ValueError, exit 1). No registry is assumed.

    **Returns the root it checked**, resolved (`validate_registry`'s contract:
    every later step joins onto it), and the run reads and writes through that
    root, never through `--registry` resolved again: a link named there and
    retargeted after this check, while the lock is taken or the device comes up,
    cannot move the measurement, its report or its usage history into another
    directory.

    **The report keeps the write rule** (2026-12-16): its place in the registry is
    refused when the registry overlaps the source files or transfer folder set
    (BACKLOG 109), before the GPU lock."""
    if args.cohort is None:
        return None
    from src.config.deployment_settings import KEY_REGISTRY
    from src.config.server_settings import command_folder, deployment_registry_refusal
    from src.evaluation.cohort_registry import validate_registry
    from src.evaluation.report_store import NotTheDeploymentRegistry

    if args.registry is None:
        args.registry = command_folder(KEY_REGISTRY, flag="--registry")
    root = validate_registry(args.registry)
    why = deployment_registry_refusal(root)
    if why is not None:
        raise NotTheDeploymentRegistry(
            f"--cohort measures a version of the deployment's registry only, and {why}. Every "
            "run on a cohort version belongs in its usage history, the deployment registry's "
            "(D4, D7), and only a report kept there can be registered. Nothing was read or "
            "written.")
    # **The write rule** (2026-12-16; BACKLOG 109): the report is written in the
    # registry only where Settings would allow it, refused here, before the GPU
    # lock and the scoring, not after them (the report store's own check).
    from src.config.server_settings import DirectoryRefused, write_apart
    from src.evaluation.cohort_registry import VERSIONS_DIR

    try:
        write_apart(KEY_REGISTRY, root / VERSIONS_DIR / args.cohort, what="--cohort's report")
    except DirectoryRefused as exc:
        raise ValueError(f"{exc} Nothing was read or written.") from None
    return root


def _refuse_a_record_kept_apart(args: argparse.Namespace) -> None:
    """**`--record` keeps the write rule before the run** (2026-12-16): the ledger
    beside the checkpoint is written only where Settings would allow the workspaces
    folder (a checkpoint inside a package in the transfer folder, or in a workspaces
    folder that is the transfer folder, is not), refused before the GPU lock and the
    scoring; the registration's own check would refuse it only after the report is
    kept. The one check the registration makes (`checkpoint_paths.run_file_apart`:
    the workspace whose run holds the checkpoint too). A ValueError, exit 1."""
    if not args.record:
        return
    from src.config.server_settings import DirectoryRefused
    from src.utils.checkpoint_paths import run_file_apart

    try:
        run_file_apart(Path(args.checkpoint),
                       what="The evaluation record beside the checkpoint")
    except DirectoryRefused as exc:
        raise ValueError(f"{exc} Nothing was read or written.") from None


def _run(args: argparse.Namespace, *, registry: Optional[Path]) -> int:
    """`main`'s run, under the GPU lock and inside its execution settings, in
    the registry root `main` checked (`registry`, resolved; None for a
    generated split)."""
    device, cuda_executed = _resolve_device(args.device)
    logger.info("Device: %s (%s)", device, platform.platform())
    if not cuda_executed:
        logger.warning(
            "Not running on CUDA (%s). The manifest will record cuda_executed=false; "
            "this is a development number, not one from the deployment hardware.", device
        )

    try:
        inputs, result = _measure_task(args, registry, device, cuda_executed)
    except RuntimeError as exc:
        # **No fallback** (D5): an operation without a deterministic
        # implementation ends the run, before anything is written, saying so.
        if args.deterministic and _is_determinism_error(exc):
            raise DeterministicExecutionUnsupported(
                f"--deterministic was asked for, and this run needs an operation with no "
                f"deterministic implementation on {device} ({type(exc).__name__}: "
                f"{' '.join(str(exc).split())}). It does not fall back to non-deterministic "
                "execution or to another device, so it did not complete as requested. "
                "Nothing was written."
            ) from exc
        raise

    # **Publication, the usage history and the first outcome file are one step
    # against a cancel** (M5-3 review EVAL-1, `interrupt_deferred`): a SIGINT
    # (the job runner's Cancel) arriving among them is held until all three
    # are done, then ends the run as before, so a kept report is never left out
    # of its version's usage history by a cancel.
    with interrupt_deferred():
        # **Publication is the first write**, so a failure in it is no refusal:
        # the run measured, and what it published before failing may be on
        # disk. It is re-raised saying so (`ReportNotWritten`), never as a
        # ValueError or OSError, which the program entry prints as a refusal
        # before anything was written.
        try:
            if inputs.version is None:
                report_path, ranks_path = _publish_generated(result, args.output)
                logger.info("Mode %s -> %s, %s", result.manifest.mode, report_path, ranks_path)
            else:
                run_id, report_path, report_sha256 = _publish_to_store(result, inputs)
                logger.info("Mode %s -> %s", result.manifest.mode, report_path)
        except (ValueError, OSError) as exc:
            raise _publication_failure(exc, inputs, args.output) from exc

        # Nor is a failure after it (the console closed under the run, say): it
        # is re-raised saying the report was written (`FailedAfterPublishing`).
        try:
            if inputs.version is not None:
                # The run in its version's usage history (D4), the record, and
                # what this run did so far (`--outcome`), the job runner's view,
                # before anything else can fail. **Each is tried whatever the
                # other did**: a failed outcome write must not keep a published
                # run out of the history, nor a failed history append leave a
                # published run with no outcome file. The first failure is then
                # raised, saying both.
                deterministic = bool(result.manifest.deterministic_algorithms)
                history_failure: Optional[ValueError] = None
                try:
                    _record_run(inputs, result, run_id, report_sha256, args.record)
                except ValueError as exc:
                    history_failure = exc
                if args.outcome is not None:
                    try:
                        _write_outcome(args.outcome, complete=False, inputs=inputs,
                                       run_id=run_id, report_path=report_path,
                                       report_sha256=report_sha256,
                                       deterministic=deterministic,
                                       registration=_registration_outcome(args.record),
                                       mode=result.manifest.mode)
                    except (ValueError, OSError) as exc:
                        raise ValueError(
                            f"the --outcome file {args.outcome} could not be written "
                            f"({type(exc).__name__}: {exc}); "
                            + (f"and {history_failure}" if history_failure is not None
                               else "this run is in its version's usage history")
                        ) from exc
                if history_failure is not None:
                    raise history_failure
        except (ValueError, OSError) as exc:
            raise _failure_after_publishing(exc, inputs, report_path) from exc

    try:
        _print_result(result)

        # **The number says what its graph was built from** (contract M3b), here
        # as in the manifest: binding state and origin apart.
        record = inputs.dataset_record
        print(f"\nDataset record: binding {record.binding}, origin {record.origin}")
        if record.origin == "synthetic":
            print("SYNTHETIC WORKSPACE — this number is not over a graph built from real files.")
        if not cuda_executed:
            print("\nNOT ON CUDA — development run. Recorded as cuda_executed=false.")
        print("\nWhether this is the institution's number depends on the checkpoint and\n"
              "cohort it consumed, which a person checks against the recorded digests.")

        if inputs.version is None:
            print(f"\nReport: {report_path}\n")
            status = 0
        else:
            _print_registered_summary(inputs, result, run_id, report_path)
            if args.record:
                # **Flushed before the ledger is touched**, so a console that
                # has gone is found here whatever stdout's buffering, as an
                # unbuffered one is at its first print: the run registers
                # nothing, and the failure's line offers the registration.
                _flush_stdout()
                status, registration = _register(report_path, report_sha256, inputs)
            else:
                status, registration = 0, _offer_later_registration(inputs, report_path)
            if args.outcome is not None:
                _write_outcome(args.outcome, complete=True, inputs=inputs, run_id=run_id,
                               report_path=report_path, report_sha256=report_sha256,
                               deterministic=deterministic, registration=registration,
                               mode=result.manifest.mode)
            if status != 0:
                # Decided, and said on stderr: a refusal writes nothing to
                # stdout, and `_run_as_program` settles it, so this status
                # stands rather than becoming a failure after the fact.
                return status
        # **Flushed here**: on a pipe or a file stdout is buffered, and a closed
        # console would otherwise fail only when the interpreter flushes at exit,
        # outside this handler.
        _flush_stdout()
        return status
    except (ValueError, OSError) as exc:
        raise _failure_after_publishing(exc, inputs, report_path) from exc


def _measure_task(args: argparse.Namespace, registry: Optional[Path], device: torch.device,
                  cuda_executed: bool) -> Tuple[MeasurementInputs, Any]:
    """The protocol asked (`--mode`) measured by its evaluator
    (`src.evaluation.protocols`, `src.evaluation.task_measurement`).

    Every input read once and verified before anything is built or written,
    the model judged by what the protocol needs right after the checkpoint
    read (provenance §9.3 hazard 3; `read_measurement_inputs(protocol=)`: the
    record's capability description, never the protocol's name); then the
    graph view rebuilt from the graph read by the spec's rule and compared
    with the record, and the bundle built from that same record and strictly
    loaded. The semantics and the run are the protocol's evaluator's, and the
    manifest's mode is the protocol's name (`build_manifest`). A checkpoint
    without a model spec is refused: it was written before the switch and is
    history.
    """
    from dataclasses import asdict as _asdict

    from src.evaluation.task_measurement import TASK_RUNS, task_semantics
    from src.kg.graph_view import build_graph_view
    from src.models.bundle.record import load_bundle, read_model_record
    from src.utils.run_environment import observe_autocast_regime

    inputs = read_measurement_inputs(
        args.checkpoint, args.data_dir, device, split=args.split, cohort=args.cohort,
        registry=registry, training_evidence=args.training_evidence,
        expect_checkpoint_sha256=args.expect_checkpoint_sha256,
        expect_version_sha256=args.expect_version_sha256,
        protocol=args.mode,
    )
    asked = protocols.PROTOCOLS[args.mode]
    graph_data = inputs.graph.graph_data
    samples = inputs.samples.samples if inputs.samples is not None else None
    record = read_model_record(inputs.checkpoint.checkpoint)
    rule = _asdict(record.model_spec.graph_view)
    rule["exclude_relations"] = list(rule["exclude_relations"])
    view = build_graph_view(graph_data, rule=rule)
    # The record the protocol judged (`read_measurement_inputs`), read from the
    # same payload: what the model offers decided, so the load checks the view.
    bundle, record = load_bundle(inputs.checkpoint.checkpoint, view_digest=view.digest)
    bundle.to(device)
    # The measured units (`n_samples`): a cohort's samples, a KG edge set's
    # positive edges.
    units = (int(inputs.cohort_version["counts"]["positive_edges"]) if samples is None
             else len(samples))
    manifest = build_manifest(
        args, graph_data, units, device, digests=measurement_input_digests(inputs),
        dataset_record=inputs.dataset_record.summary(), cohort_kind=inputs.data_kind,
        cohort_version=inputs.cohort_version, r10=inputs.r10, cuda_executed=cuda_executed,
        model=bundle, regime=observe_autocast_regime(device),
        semantics=task_semantics(asked.evaluator, args.batch_size, bundle),
    )
    # **Dispatch by the data kind**, into the one evaluator the protocol
    # names: a KG edge set's pairs, with the model's record for the exposure;
    # a cohort's samples.
    if inputs.pairs is not None:
        result = TASK_RUNS[asked.evaluator](bundle=bundle, view=view, pairs=inputs.pairs.pairs,
                                            record=record, manifest=manifest, device=device,
                                            batch_size=args.batch_size)
        return inputs, result
    result = TASK_RUNS[asked.evaluator](bundle=bundle, view=view, samples=samples,
                                        manifest=manifest, device=device,
                                        batch_size=args.batch_size)
    if inputs.task_data is not None:
        # The split's samples are the fixture's, bound by its record (not by the
        # workspace manifest, which binds the disease split R2 checked, nor by
        # a generated version's samples digest): say so, with the cases the
        # derivation left out. The split is the one measured: `--split`, or a
        # registered generated split's role.
        record = inputs.task_data.record
        split = result.manifest.split
        result.sampler_evidence["task_fixture"] = {
            "record_sha256": inputs.task_data.identity.sha256,
            "label": record.get("label"), "rule": record.get("rule"),
            "seed": record.get("seed"), "split": split,
            "derivation": (record.get("counts") or {}).get(split)}
    return inputs, result


def _print_result(result: Any) -> None:
    """The run's figures on the console, under its mode's label, and its
    candidates as its manifest describes them (`candidate_construction`). A
    KG edge set's run gives every metric of its schema, a value or the status
    that says why none was computed."""
    from src.evaluation.caveats import mode_label

    print(f"\n{mode_label(result.manifest.mode)}")
    if result.manifest.cohort_kind == protocols.KG_EDGES:
        print(f"  {result.n_ranked} pairs scored")
        for name, status in result.sampler_evidence["metrics"].items():
            value = result.authoritative_metrics.get(name)
            shown = f"{value:.6f}" if value is not None else f"not computed: {status['reason']}"
            print(f"  {name:38s} {shown}")
        print(f"  candidates: {result.manifest.candidate_construction}")
        return
    print(f"  {result.n_ranked} ranked, {result.n_ground_truth_absent} absent")
    for name, value in result.authoritative_metrics.items():
        print(f"  {name:38s} {value:.6f}")
    most = result.sampler_evidence["candidate_columns"]["max"]
    print(f"  candidates, {result.manifest.candidate_construction}: at most {most} per case")


def _flush_stdout() -> None:
    """Flush stdout, if there is one: started with its descriptor closed, Python
    sets `sys.stdout` to None, and `print` then writes nothing."""
    if sys.stdout is not None:
        sys.stdout.flush()


def _settle_stdout() -> None:
    """Flush stdout, or point it at the null device when it cannot be written.

    Python flushes stdout once more at exit, outside every handler: output
    still buffered for a closed console fails there, prints "Exception ignored
    ... BrokenPipeError", and exit 120 replaces the status returned. The
    redirect is the recipe in Python's note on SIGPIPE. **Only a stdout that
    failed is redirected**: one that still works (a registration raised, stdout
    on a file) is flushed instead, so the summary buffered in it is kept, ahead
    of the failure's line. A stdout with no file descriptor (an in-process
    caller's capture), or none at all, is left as it is.
    """
    if sys.stdout is None:
        return
    try:
        sys.stdout.flush()
    except (OSError, ValueError):
        try:
            fd = sys.stdout.fileno()
        except (OSError, ValueError):  # io.UnsupportedOperation is both
            return
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, fd)
        os.close(devnull)


def _run_as_program(argv: Optional[List[str]] = None) -> int:
    """`main` as the operator runs it: a refusal is one message on stderr and
    exit 1, not a traceback (BACKLOG 26).

    **Only here.** `main` keeps raising its typed refusals, because the tests
    and the deployment probe call it in process and read them and their fields
    (`TrainingRecordMismatch`, `DatasetRecordRefused.binding`,
    `CohortBindingMismatch.roles`); a `SystemExit` raised inside `main` would
    also escape the probe's `refuses`, which catches `Exception`.

    **Exactly `ValueError` and `OSError`**, as `import_cohort.py` and
    `audit_split_overlap.py` catch them: the refusals `main` raises before
    anything is written, every check's and a file that cannot be read.
    "Nothing was written." is added unless the message already says so. A
    ValueError that is really a bug becomes one line too, without its
    traceback; nothing had been written when it was raised. A failure in or
    after publication is neither (`ReportNotWritten`, `FailedAfterPublishing`)
    and is printed in its own words, also with exit 1. A cancel
    (`KeyboardInterrupt`, from SIGINT) is `CANCELLED_LINE`, printed after
    stdout is settled, and then **the KeyboardInterrupt goes on to the
    caller**: `_exit_as_program` ends the process by SIGINT, and an in-process
    caller (the tests) unwinds as it would from any interrupt, never killed
    here. Stdout is settled first because that ending skips the
    interpreter's last flush, which would lose what a pipe's buffer still
    holds. Anything else keeps its
    traceback -- an out-of-memory error, a regime mismatch -- and `SystemExit`
    (exit 2 for the command line, 1 for the device check) and the status `main`
    returns (3 for a refused registration) pass through as they are; stdout is
    settled first, so output a closed console could not take cannot turn that
    status into 120 at the interpreter's last flush.
    """
    if signal.getsignal(signal.SIGINT) is _cancelled_while_loading:
        # Loaded: a cancel is a KeyboardInterrupt again, so the run unwinds
        # (a staged file removed, the GPU lock released) before it ends.
        signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        status = main(argv)
    except KeyboardInterrupt:
        _settle_stdout()
        print(CANCELLED_LINE, file=sys.stderr)
        raise
    except ReportNotWritten as exc:
        print(f"measure_scorer: measured, but the report was not written: {exc}",
              file=sys.stderr)
        return 1
    except FailedAfterPublishing as exc:
        _settle_stdout()
        print(f"measure_scorer: measured, but the run did not finish: {exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        message = _sentence(exc)
        if not _SAYS_NOTHING_WRITTEN.search(message):
            message += " Nothing was written."
        print(f"measure_scorer: refused: {message}", file=sys.stderr)
        return 1
    _settle_stdout()
    return status


def _exit_as_program(argv: Optional[List[str]] = None) -> None:
    """The program's entry (`__main__`), and the only place a cancel ends the
    process: `_run_as_program`'s status is the exit status, and its
    KeyboardInterrupt (the cancel, whose line it has printed) ends the process
    by SIGINT (`_end_as_cancelled`), so the job runner reads "ended by SIGINT"
    as the cancel's doing. Raises `SystemExit`."""
    try:
        status = _run_as_program(argv)
    except KeyboardInterrupt:
        status = _end_as_cancelled()
    sys.exit(status)


if __name__ == "__main__":
    _exit_as_program()
