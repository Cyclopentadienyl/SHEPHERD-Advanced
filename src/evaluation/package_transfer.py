"""
Package export and import: the two data jobs that move a workspace and its models
==================================================================================
`docs/working/packages/SPEC.md` §B and §C (the package round, 2026-12-01). A
package is a plain folder in the transfer folder (`src.kg.package_format`);
these are the jobs that write one and read one, each the child of a data job
of the runner (``package_export``, ``package_import``;
`scripts/export_package.py`, `scripts/import_package.py`). They read no
settings: the service resolved every path once and passes it on the command
line.

**Export** (`export_package`), in four stages:

1. ``checking``: what goes out is checked by its consumers' own readers,
   and each reader's digest is kept: `verify_workspace` for the eight bound
   files, `read_gene_fixture` for the fixture, and, for each checkpoint of
   each run, `read_checkpoint(weights_only=True, within=<workspace>)`,
   `read_model_record`, its encoder kind against its layout directory and
   `verify_training_record` over the strict roles (`strict_roles`) against
   this workspace; the run's files must agree with one another
   (`_run_problem`). A source file is the one the workspace's dataset record
   names, resolved in the store (`source_store.resolve_entry`). A log and the
   build record have no reader here: their stat identity binds them. A
   lineage given (the runs the model was trained from that do not travel,
   I.2.4) must meet the carried runs as their checkpoints read here name
   their parent (`_lineage_unmet`); with a results registry (Models' box
   ticked), the carried checkpoints' kept test results are gathered by the
   registry's own readers with this workspace's binding (`_export_results`,
   `package_results.gather`), and join the copies after the sources.
   Everything the importer refuses is refused here, so it never travels.
2. ``copying``: each member streamed onto the drive by
   `package_format.copy_member` into ``<transfer>/.incoming/<job_id>``,
   hashed as it is written against the digest its reader returned (a
   checkpoint replaced since its read, a kept source damaged in place, is
   refused before the file is placed), with the drive bound by its device
   number before each member and its free space checked.
3. ``verifying``: the staging's directories synced (`file_modes.sync_tree`),
   then each file put on disk and dropped from the page cache
   (`file_modes.drop_cached`) and read back by digest (`_read_back`): a
   failing or counterfeit stick is caught here.
4. ``publishing``: the record written last (`encode_manifest`, which its
   reader reads back first), put on disk, dropped from the page cache and
   read back from the drive with the staging scanned whole (`scan_package`:
   the record's digest must be the one written, decision row 6), and the
   folder renamed into place without replacing anything
   (`file_modes.publish_directory`), SIGINT held from the last parent check
   on (`workspace_build.hold_cancel`, the build's own hold), so a cancel
   never lands between the rename and the stage ``published``.

**Import** (`import_package`), in order, each step on copies the server owns
(SPEC I.3.1):

1. ``reading``: the drive's device, the record read and scanned
   (`scan_package`: no link, nothing that is not a file, every listed file at
   its size) and bound to the digest the preview showed; the import record
   this job may write encoded once, so a value it cannot hold refuses the
   import here (`_check_import_record`); then **every listed member read
   once and hashed against its listed size and digest** (`_check_members`,
   `package_format.check_member`, decision 6), whether this import adds it
   or not: a source kept here already or with no folder to go to, a reused
   workspace's files, a fixture or a run here already, and the test
   results, with or without a registry. A member whose bytes are not the
   ones listed fails the import, by its path, before anything is copied.
2. ``workspace``: a new workspace is copied into
   ``<root>/.build-<job_id>`` and published whole by
   `workspace_build.write_and_publish`; every file is copied against its
   listed digest and then read by `read_split_manifest(expected_sha256)`,
   `verify_workspace` and `read_gene_fixture`. A workspace reused (the same
   dataset already here) is checked with `verify_workspace`, each of the
   package's files its split manifest binds against the digest this
   server's read of it returned (`_check_bound_files`), and a missing gene
   fixture is staged in ``<ws>/.incoming/<job_id>`` and checked there; one
   here is the package's only when its three digests are the package's
   (else it is neither written nor said to be here). Into either, each
   source the package carries must be the one the workspace's verified
   dataset record names for its role (`_check_sources_named`, the
   exporter's own check, `_named_sources`).
3. ``models``: each run's files are copied against their digests, every
   checkpoint read with `read_checkpoint(weights_only=True,
   expected_sha256=<the copy's digest>, within=<staging>)`, its record read
   and its training digests compared with the workspace's over the strict
   roles; logs are copied and never parsed. Each checkpoint's record words
   (stage, task, operation, family, parent) must be the ones its package
   record lists, and with a lineage the run that joins it must name
   ``lineage[-1]`` by its bytes (`_checked_words`); a run already here (the
   same names and digests) is not copied, and its files here are read for
   the same two checks. Another run of the same name refuses the whole
   import before anything is published.
4. ``results`` (with a results registry, the import box ticked): the test
   results copied into the job's own ``<registry>/.incoming/<job_id>``
   (`package_results.owned_staging`, removed on every way out) and checked
   there by the registry's own readers, every one of them, added or not
   (`package_results.stage`); a check's refusal fails the import. Too
   little room there, or a registry that cannot be used, leaves them ▲ not
   added, and the import goes on (`_import_results`).
5. The source files a store does not keep yet, through the one acquisition
   (`src.kg.acquire`: copied with the role's limit, checked against the
   digest the record lists before any reader parses them, verified by the
   build's own reader, published with a receipt of this server's facts). A
   refused file is not kept, and the import goes on, as it does when the
   source files folder cannot be written (each file not kept, with why,
   by the acquisition's own refusal); a file whose received bytes are not
   the record's fails the import there (decision 6): the files are acquired
   one at a time, so none after it is, and those added before it stay kept.
   *As built, this step runs once steps 2 to 4 have checked
   the workspace, the runs and the test results in their staging*, so a
   package refused there adds nothing at all; the publishes keep the spec's
   order (the source files, then the workspace and its runs).
6. ``publishing`` (a reused workspace): under the held SIGINT, the fixture
   and each run renamed into the workspace without replacing anything, then
   the import record, then the stage ``published``: one commit, with no
   parent check from its last one on (`_reused_workspace`); each item is
   said after it.
7. After ``published``, the test results committed into the registry
   (`package_results.commit`: each run marked, renamed without replacing
   anything, its usage entry kept, and registered when this import added it
   and the exporter had registered it), each version said as an item
   ``results:<label>``; none of it fails the import.

**Nothing in a package is trusted, nothing is re-serialised**: every member
is hashed against the digest its record lists, then copied byte for byte
against it, and only then read by the reader that already checks it; the
record's checkpoint words are compared with the bytes read (the lineage
hangs on them), and its other values are display words. Evaluation data
enters or leaves only through `src.evaluation.package_results`, imported
lazily by `_export_results` and `_import_results` alone, each called only
when a box is ticked or the record holds results (SPEC I.7.2); the import
contract ``packages-carry-no-evaluation-data`` keeps this module from
importing the registry, the report stores, the ledger or registration
directly (and, until it was retired on 2026-12-02, the browser uploads).

**Refusals** are `TransferRefused`: its words are said after "Not
exported: " or "Not imported: " (§B.5, §C.3; the scripts print them so, and
a page's lead takes their first sentence), its `reason` one of
`REFUSAL_REASONS`, its `stage` where it stopped. A cancel (``SIGINT``) and an
orphaned job (`JobOrphaned`) are `BaseException`s that pass through after the
job's own staging is removed. **A step the system refused** (a file of this
server's whose open or read was refused at the copy, a kept source's read at
its check, a run's folder listing) is said by its class, never the exception's
text (`refused_by_system`; N3 fix round 5, 2026-12-20): its reason the class's
code the source store's readers use (`source_store.READ_REFUSED`), whose next
step a page and the scripts' last words say (`refusal_words`); and an
`OSError` no words here name, which the scripts catch last, the same way
(`unnamed_refusal`). The scripts had printed "Not exported: <strerror>.".

Module: src/evaluation/package_transfer.py
"""
from __future__ import annotations

import errno
import logging
import os
import posixpath
import shutil
import stat
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from src.config import system_refusals
from src.config.deployment_settings import KEY_SOURCES_DIR, KEY_TRANSFER_DIR, KEY_WORKSPACES_ROOT
from src.config.kg_sources import SOURCE_ROLES
from src.config.server_settings import DirectoryRefused
from src.evaluation.workspace_check import verify_workspace
from src.kg import source_store
from src.kg.acquire import NOT_RECEIVED, ROLE_WORDS, AcquireItem, acquire
from src.kg.artifacts import (
    GRAPH_ARTIFACTS,
    MANIFEST_FILENAME,
    WORKSPACE_BUILD_FILENAME,
    DatasetRecordRefused,
    read_split_manifest,
    read_workspace_build,
)
from src.kg.package_format import (
    CONTENTS,
    IMPORT_RECORD_PREFIX,
    LOG_MAX_BYTES,
    MANIFEST_NAME,
    MAX_MEMBERS,
    CheckpointEntry,
    Generation,
    Manifest,
    Member,
    PackageRefused,
    Results,
    RunEntry,
    SourceEntry,
    check_member,
    copy_member,
    encode_import_record,
    encode_lineage,
    encode_manifest,
    import_lineage,
    member_path_problem,
    package_name_problem,
    scan_package,
    workspace_paths,
)
from src.kg.source_store import MB, SourceRefused
from src.kg.task_fixture import (
    FIXTURE_DIR,
    FIXTURE_RECORD,
    TaskFixtureError,
    fixture_dir,
    read_gene_fixture,
)
from src.kg.workspace_build import MIN_FREE_BYTES, BuildRefused, hold_cancel, write_and_publish
from src.models.bundle.record import ModelRecordError, read_model_record
from src.utils.checkpoint_io import CheckpointChanged, read_checkpoint
from src.utils.checkpoint_paths import (
    RUN_CHECKPOINTS_DIRNAME,
    RUN_LAYOUT_KEYS,
    RUN_LOGS_DIRNAME,
    RUNS_DIRNAME,
    exception_line,
    normalize_run_layout_key,
    read_run_checkpoints,
    refusal_line,
    run_dir_outside,
)
from src.utils.file_modes import (
    drop_cached,
    fat_name_problem,
    publish_bytes,
    publish_directory,
    size_words,
    sync_tree,
)
from src.utils.fingerprint import (
    ReadOutside,
    TrainingRecordMismatch,
    file_sha256,
    stat_identity,
    verify_training_record,
)
from src.utils.job_progress import job_write_apart

logger = logging.getLogger(__name__)

__all__ = [
    "DRIVE_MARGIN", "EXPORT_STAGES", "IMPORT_STAGES", "LINEAGE_ARGUMENT_MAX", "NO_SOURCES_FOLDER",
    "REFUSAL_ITEM", "REFUSAL_REASONS", "REGISTRY_UNUSABLE", "SOURCES_FOLDER_UNUSABLE",
    "ExportRequest", "ExportResult", "ImportRequest", "ImportResult", "TransferRefused",
    "export_package", "fixture_files", "import_package", "lineage_argument", "own_disk",
    "record_refusal", "refusal_words", "refused_by_system", "run_here", "strict_roles",
    "unnamed_refusal", "workspace_roles",
]

#: The free space an export keeps on a drive beyond the package (§D.3); on the
#: server's own disk it keeps `MIN_FREE_BYTES` (1 GB). The one definition: the
#: service's form reads it from here (`src.api.services.packages`).
DRIVE_MARGIN = 64 * MB
#: Why an import adds no source file, when no source files folder can take them
#: (an item's reason, and the service's preview of it, `packages.preview_import`).
NO_SOURCES_FOLDER = "no source files folder is set"
SOURCES_FOLDER_UNUSABLE = "the source files folder cannot be used"
#: An export's stages, in order, and an import's (the acquisition's own
#: ``receiving`` and ``checking`` come before ``publishing`` when sources are
#: added; ``results`` only with a results registry).
EXPORT_STAGES = ("checking", "copying", "verifying", "publishing")
IMPORT_STAGES = ("reading", "workspace", "models", "results", "publishing")
#: The most bytes of lineage an export is given on its command line (I.2.4):
#: one argument, below Linux's 128 kB for one (``MAX_ARG_STRLEN``), with room.
#: The runs today's training names hold 32 generations of 16 files in about
#: 67 kB (`test_package_format`); only names at every text limit pass it, and
#: such a lineage is refused at the start, in words (`lineage_argument`), so
#: the job's every input stays on the one command line the runner logs.
LINEAGE_ARGUMENT_MAX = 100_000
#: Why an import adds no test result, when the registry given cannot take them
#: (an item's reason; with no registry given, `package_results.NO_REGISTRY`),
#: and the service's preview of it (`packages.preview_import`, lane Q5).
REGISTRY_UNUSABLE = "the results registry cannot be used"
#: Why a package job was refused (`TransferRefused.reason`).
REFUSAL_REASONS = (
    "usage",            # a request this job cannot act on
    "drive_gone",       # the drive was removed or replaced, or could not be read
    "not_writable",     # the transfer folder cannot be written
    "no_space",         # too little free space, or a disk that filled
    "too_large",        # a file larger than the drive holds in one file
    "read_back",        # the drive did not keep what was written
    "changed",          # a file changed while it was copied
    "kept_source",      # a kept source file is not the bytes its digest names
    "not_exportable",   # what was asked fails its consumers' checks
    "name_taken",       # a package or a workspace of that name appeared
    "unreadable",       # the package's record or files cannot be read as a package
    "newer",            # made by a newer version
    "incomplete",       # a listed file is missing or short
    "package_changed",  # the record is not the one the preview read
    "differs",          # a member's bytes are not the ones listed
    "workspace",        # the workspace fails its own checks
    "run",              # a run fails its checks
    "run_conflict",     # another run of the same name is here
    "results",          # the package's test results fail their own checks
    "kept_apart",       # the write rule: the place overlaps a folder kept apart from its own
    # a step the system refused, by its class (`refused_by_system`; N3 fix round 5): the
    # store's readers' codes, whose next step is the class's (`source_store.way_forward`)
    *source_store.READ_REFUSED.values(),
)
#: The roles every model records, whatever its stage: the four graph roles and
#: the split manifest (`check_resume_parent`'s roles, train_model.py).
_GRAPH_ROLES = (*GRAPH_ARTIFACTS, "split_manifest")
#: The run's file a resume continues from by default: written after the best-k
#: files are pruned, so its best-k list names the files the run keeps
#: (`src.training.callbacks.ModelCheckpoint`).
_LAST = "last.pt"
#: Where the code that exports runs: its revision goes into the record.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_WORKSPACE = "workspace"
_SOURCES = "sources"
_RESULTS = "results"
_SAID_MAX = 300


class TransferRefused(Exception):
    """A package export or import that will not go on: `words` for an
    operator, said after "Not exported: " or "Not imported: " (never a value
    read from a package); `reason`, one of `REFUSAL_REASONS`; `stage`, the
    stage it stopped in; and, for reads the system refused by more than one
    class (a kept source's two receipts, `SourceRefused.steps`), each distinct
    next step for the administrator (`steps`, N3 fix round 7, 2026-12-21), which
    the last words and the end card say after the words, each once, in place of
    the one the reason's class gives (`refusal_words`, `record_refusal`); () for
    the reason's own."""

    def __init__(self, words: str, *, reason: str, stage: str,
                 steps: tuple[str, ...] = ()) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"{reason!r} is not a package refusal reason")
        super().__init__(words)
        self.words = words
        self.reason = reason
        self.stage = stage
        self.steps = tuple(steps)


#: **The progress item a package job's refusal is said under** (`record_refusal`): level
#: ``refused``, its reason the refusal's words, its cause the refusal's `TransferRefused.reason`,
#: so a page chooses the next step by that code, never by the words (SPEC I.3.7, I.12 item 20;
#: lane P5-0, 2026-12-02: the job's record held the words alone, in its last output).
REFUSAL_ITEM = "refusal"


def record_refusal(progress: Any, exc: TransferRefused) -> None:
    """**Say `exc` in the job's progress** (`REFUSAL_ITEM`, through `JobProgress.item`, whose
    ``cause`` is a code a page chooses its way forward by, and, for a refusal with its own
    steps, ``steps``, which a page says in place of the cause's one: N3 fix round 7), for the
    scripts' refusal branch. Nothing with no progress (a run by hand); a parent gone
    meanwhile (`JobOrphaned`) leaves it unsaid, so the script still ends as refused."""
    if progress is None:
        return
    from src.utils.job_progress import JobOrphaned

    steps = {"steps": exc.steps} if exc.steps else {}
    try:
        progress.item(REFUSAL_ITEM, "refused", reason=exc.words, cause=exc.reason, **steps)
    except JobOrphaned:
        return


def refused_by_system(exc: OSError, subject: str, verb: str, stage: str, place: Any
                      ) -> TransferRefused:
    """**A step of a package job the system refused, said by its class** (N3 fix round 5,
    P5-2, 2026-12-20; the WebUI skill's §9b): "<subject> (<the class for `verb`>).", the
    class in our words (`system_refusals.words`), never the exception's text, which can name
    a path, a limit or a device; its reason the class's code the source store's readers use
    (`source_store.READ_REFUSED`), so a page says the class's next step for the
    administrator by that code (`source_store.way_forward`) and the scripts' last words say
    it after the words (`refusal_words`). `place` (the file or folder) and the exception are
    written to the log here, once, where it was caught, **marked as said**
    (`system_refusals.SAID`; K01 part 2 close-out, ID2-1, BACKLOG 123, 2026-12-21: as fix round
    4's I marked the build child's), so a job's output tail keeps the record for the service
    log and never says "An unexpected error … Ref: PermissionError" beside these words, nor
    the record's line naming `place` by its server path."""
    refused = system_refusals.cause_class(exc)
    said = system_refusals.words(refused, verb)
    logger.warning("%s: %s (%s).", place, subject, said,
                   exc_info=(type(exc), exc, exc.__traceback__), extra={system_refusals.SAID: True})
    return TransferRefused(f"{subject} ({said}).", reason=source_store.READ_REFUSED[refused],
                           stage=stage)


def unnamed_refusal(exc: OSError, job: str) -> TransferRefused:
    """**An `OSError` no words of a package job name, by its class** (N3 fix round 5, P5-2):
    the last resort of `scripts/export_package.py` and `scripts/import_package.py` (`job`:
    ``"export"`` or ``"import"``), which had printed "Not exported: <strerror>.": "a file of
    this <job> could not be read or written (<class>).", logged once with the exception
    (`refused_by_system`). Its stage is the job's progress's (the page's Stage row); the
    words name none."""
    return refused_by_system(exc, f"a file of this {job} could not be read or written",
                             "read or write", "", exc.filename or f"The package {job}")


def _registry_why(exc: Exception, verb: str, what: str, registry: Any) -> str:
    """**Why an import's test results were not added: the results registry cannot be used**
    (`REGISTRY_UNUSABLE`), with its refusal: the registry's own (a ``ValueError``) in its
    words; a step the system refused, `what` (this job's folder in it, the results' write)
    by its class for `verb` and the class's next step, never the exception's text, which
    with `registry` goes to the service log here, once (N3 fix round 5, the sweep,
    2026-12-20: "(<the system's text>)" reached the import's item and its end's Details)."""
    if not isinstance(exc, OSError):
        return f"{REGISTRY_UNUSABLE} ({_said(exc)})"
    said, step = system_refusals.refused_words(exc, verb)
    # Said by its class in the import's item: marked as said (ID2-1, 2026-12-21).
    logger.warning("%s: %s (%s).", registry, what, said,
                   exc_info=(type(exc), exc, exc.__traceback__), extra={system_refusals.SAID: True})
    return f"{REGISTRY_UNUSABLE}: {what} ({said}); {step}"


def refusal_words(exc: TransferRefused) -> str:
    """**A refusal as a package job's last words say it**, after "Not exported: " or "Not
    imported: ": its words, then, for a step the system refused (`refused_by_system`), the
    class's next step for the administrator (`source_store.way_forward`), which a page says
    by the recorded reason instead; for reads refused by several classes, each of its own
    `steps` once (N3 fix round 7)."""
    if exc.steps:
        return f"{exc.words} {' '.join(exc.steps)}"
    step = source_store.way_forward(exc.reason) if exc.reason in _READ_REFUSED else None
    return f"{exc.words} {step}" if step else exc.words


def _said(exc: BaseException | str) -> str:
    """A reader's refusal as words in a sentence: its own text, on one line,
    cut at `_SAID_MAX` characters. **Only a refusal this program words** (a
    reader's, by its type); an exception a broad handler caught says its kind
    only (`_checks_said`, `_read_model`; the owner's supplement, LR-S 三)."""
    text = _one_line(str(exc)) or type(exc).__name__
    return text if len(text) <= _SAID_MAX else text[:_SAID_MAX - 1].rstrip() + "…"


def _one_line(text: str) -> str:
    """`text` on one line: each run of white space one space."""
    return " ".join(text.split())


def _checks_said(exc: Exception, checked: str) -> str:
    """**What a workspace's own checks said, after "does not pass its own
    checks"** (`verify_workspace` and the readers beside it, caught broadly):
    a reader's refusal, a ``ValueError`` by the readers' contract, in its words
    (": " and `_said`); anything else is unexpected (the owner's supplement,
    LR-S 三, 2026-12-07: its text reaches no reader), said by its kind only
    ("; Ref: PermissionError", `exception_line`), its text in the service log
    (`checked`, the workspace's folder, names it there)."""
    if isinstance(exc, ValueError):
        return f": {_said(exc)}"
    logger.warning("The checks of the workspace %s failed unexpectedly", checked,
                   exc_info=(type(exc), exc, exc.__traceback__))
    return f"; Ref: {exception_line(exc)}"


def _checks_refused(exc: Exception, ws: Path, subject: str, reason: str, stage: str,
                    refused: Callable[[str, str, str], TransferRefused]) -> TransferRefused:
    """**A package job's own check of a workspace on this server, refused** (the three
    catches of `verify_workspace` and the readers beside it: the export's workspace, the
    import's workspace here and the new workspace it staged). **A read the system refused**
    is said by its class at `stage`, its reason the class's code, whose next step for the
    administrator a page and the job's last words say (`refused_by_system`; N3 fix round 6,
    P6-1, 2026-12-20): an `OSError` (a file's absence or kind aside, which the checks' own
    words name) as "<the file in `ws`> in <subject> could not be read on this server
    (<class>).", logged once with the file; the dataset record's read (R2, a
    `DatasetRecordRefused` with its class, logged where it was read) as "the dataset record
    kg.provenance.json in <subject> …". They had been "<subject> does not pass its own
    checks; Ref: PermissionError" or R2's words cut at `_SAID_MAX` before their step, with a
    rebuild's step or none. Anything else is a check that failed (`_checks_said`), its
    `reason`."""
    if isinstance(exc, OSError) and not isinstance(exc, (FileNotFoundError,
                                                         NotADirectoryError)):
        try:
            named = Path(os.fsdecode(exc.filename)).relative_to(ws).as_posix()
        except (TypeError, ValueError):
            named = "."
        what = "a file" if named == "." else named
        return refused_by_system(exc, f"{what} in {subject} could not be read on this server",
                                 system_refusals.READ, stage, exc.filename or ws)
    if isinstance(exc, DatasetRecordRefused) and exc.refused in system_refusals.CLASSES:
        from src.kg.provenance import PROVENANCE_FILENAME

        said = system_refusals.words(exc.refused, system_refusals.READ)
        return TransferRefused(f"the dataset record {PROVENANCE_FILENAME} in {subject} could "
                               f"not be read on this server ({said}).",
                               reason=source_store.READ_REFUSED[exc.refused], stage=stage)
    return refused(f"{subject} does not pass its own checks{_checks_said(exc, str(ws))}",
                   reason, stage)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stage(progress: Any, name: str, *, total: Optional[int] = None,
           unit: Optional[str] = None) -> None:
    if progress is not None:
        progress.stage(name, total=total, unit=unit)


# =============================================================================
# The roles a model is compared on
# =============================================================================
def strict_roles(checkpoint: Mapping[str, Any]) -> Tuple[str, ...]:
    """**The roles a checkpoint is compared on when it moves** (§C.3 step 4,
    decision 10): every role its ``training_input_digests`` records but its
    own lineage (``resume_checkpoint``), and the five every model needs (the
    four graph roles and ``split_manifest``), sorted. These are
    `check_resume_parent`'s roles, so a model imported is never one that
    Continue later refuses; a role the workspace does not hold (another
    split's, a fixture it lacks) is refused by name."""
    record = checkpoint.get("training_input_digests") if isinstance(checkpoint, Mapping) else None
    recorded = {str(role) for role in record} if isinstance(record, Mapping) else set()
    return tuple(sorted((recorded - {"resume_checkpoint"}) | set(_GRAPH_ROLES)))


def workspace_roles(bound: Mapping[str, str], digests: Mapping[str, str], fingerprint: str,
                    fixture: Optional[Any]) -> Dict[str, str]:
    """**The digests a workspace holds for each training role**, from its
    readers' results only: the four graph roles `verify_workspace` bound
    (`bound`), its split manifest (`fingerprint`), its two cohorts by the
    digests its reads returned (`digests`, by file name), and, given the gene
    fixture `read_gene_fixture` read (`fixture`), its record and two sample
    files. Nothing is hashed here."""
    current = {role: str(bound[role]) for role in GRAPH_ARTIFACTS if bound.get(role)}
    current["split_manifest"] = fingerprint
    for split in ("train", "val"):
        digest = digests.get(f"{split}_samples.json")
        if digest:
            current[f"{split}_samples"] = digest
    if fixture is not None:
        current["task_fixture"] = fixture.identity.sha256
        for split in ("train", "val"):
            current[f"task_{split}_samples"] = fixture.samples[split].identity.sha256
    return current


# =============================================================================
# One checkpoint's facts, and a run's agreement with itself
# =============================================================================
@dataclass(frozen=True)
class _Facts:
    """What a run's check needs from one checkpoint read, once its payload is
    let go: its entry (`CheckpointEntry`, the record's words) and each file
    its record names by a name relative to its own checkpoint directory, with
    the digest named and whether the run must hold it."""

    entry: CheckpointEntry
    named: Tuple[Tuple[str, Optional[str], bool], ...]


def _text(value: Any) -> Optional[str]:
    """A record's value as a package record holds it: text of at most 200
    characters, or None; anything else raises `ValueError`."""
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > 200:
        raise ValueError("its record holds a value a package record cannot hold")
    return value


def _facts(name: str, sha256: str, checkpoint: Mapping[str, Any], record: Any) -> _Facts:
    """`_Facts` of the checkpoint `name` read with digest `sha256`: its
    record's stage, task, operation, family and parent, and the files its
    callbacks name (each best-k file, and early stopping's best weights,
    `run_plan._locate_best_weights`' names). The best weights must be held
    (Continue reads them); a best-k file must be held when ``last.pt`` names
    it (written after pruning, its list is the run's kept files: an earlier
    best-k file may name one pruned since).

    Raises:
        ValueError: a value the record cannot carry.
    """
    parent = record.parent if isinstance(record.parent, Mapping) else {}
    parent_sha = parent.get("sha256")
    entry = CheckpointEntry(
        file=name, sha256=sha256, stage=_text(record.learning_stage), task=_text(record.task),
        operation=_text(record.operation), family_id=_text(record.family_id),
        parent_run=_text(parent.get("run")),
        parent_sha256=parent_sha if isinstance(parent_sha, str) and len(parent_sha) == 64
        and all(c in "0123456789abcdef" for c in parent_sha) else None)
    callbacks = checkpoint.get("callbacks")
    callbacks = callbacks if isinstance(callbacks, Mapping) else {}
    named: List[Tuple[str, Optional[str], bool]] = []
    kept = callbacks.get("model_checkpoint")
    for item in (kept.get("best_k") or []) if isinstance(kept, Mapping) else []:
        if isinstance(item, Mapping) and isinstance(item.get("file"), str):
            digest = item.get("sha256")
            named.append((item["file"], digest if isinstance(digest, str) else None, name == _LAST))
    source = callbacks.get("best_weights_source")
    if isinstance(source, Mapping) and source.get("kind") == "file" \
            and isinstance(source.get("file"), str):
        digest = source.get("sha256")
        named.append((source["file"], digest if isinstance(digest, str) else None, True))
    return _Facts(entry, tuple(named))


def _run_problem(layout: str, run: str, facts: Sequence[_Facts],
                 held: Mapping[str, str]) -> Optional[str]:
    """**Why a run's files do not agree with one another**, or None (§C.3
    step 4.4): its checkpoints share one family; a file a record names by a
    relative name inside a run the package carries is among the package's
    checkpoints with the digest named (a best-k file only when held or
    required, `_facts`); and a parent run the package carries holds the file
    each record names as its parent. `held` maps each package checkpoint's
    path to its digest; a name that leads outside the package's runs (a
    parent elsewhere, where the chain stopped) is not judged here."""
    families = {fact.entry.family_id for fact in facts}
    if len(families) > 1:
        return "its files belong to more than one family"
    base = f"{RUNS_DIRNAME}/{layout}/{run}/{RUN_CHECKPOINTS_DIRNAME}"
    carried = {tuple(path.split("/")[:3]) for path in held}
    for fact in facts:
        for named, digest, required in fact.named:
            if named.startswith("/") or "\\" in named:
                continue
            target = posixpath.normpath(posixpath.join(base, named))
            parts = target.split("/")
            if len(parts) != 5 or tuple(parts[:3]) not in carried \
                    or parts[3] != RUN_CHECKPOINTS_DIRNAME:
                continue
            here = held.get(target)
            if here is None and required:
                return f"{fact.entry.file} names {named}, which the run does not hold"
            if here is not None and digest is not None and here != digest:
                return f"{fact.entry.file} names {named} with another digest than the file's"
        parent, parent_sha = fact.entry.parent_run, fact.entry.parent_sha256
        if parent and parent_sha:
            theirs = {digest for path, digest in held.items()
                      if path.split("/")[2:3] == [parent]}
            if theirs and parent_sha not in theirs:
                return (f"{fact.entry.file} was continued from a file its parent run {parent} "
                        "does not hold")
    return None


def _read_model(path: Path, name: str, run: str, layout: str, within: Path,
                current: Optional[Mapping[str, str]], compared_with: str, *,
                expected_sha256: Optional[str] = None) -> Tuple[str, _Facts]:
    """One checkpoint read once by the consumers' readers, its digest and
    `_Facts`: `read_checkpoint` with ``weights_only=True`` inside `within`
    (with `expected_sha256` compared before anything is unpickled),
    `read_model_record`, its encoder kind against its layout directory, and
    `verify_training_record` over `strict_roles` against `current` (None: a
    run already here, read for its facts alone, I.3.2). Its payload is let
    go before this returns.

    Raises:
        ValueError: why the file cannot travel, as a clause after its run.
    """
    try:
        read = read_checkpoint(path, map_location="cpu", weights_only=True,
                               expected_sha256=expected_sha256, within=within)
    except CheckpointChanged as exc:
        # The reader's own refusals, worded here from their facts: their text
        # names server paths (each caller words its own).
        held = ("is gone" if exc.found is None else
                f"holds {exc.found[:12]}..., not {exc.expected[:12]}...")
        raise ValueError(f"holds {name}, which is not the file the package lists: it "
                         f"{held}") from None
    except ReadOutside as exc:
        where = ("was opened outside the workspace" if exc.opened is not None
                 else f"cannot be placed inside the workspace ({exc.why})")
        raise ValueError(f"holds {name}, which {where}, so it is not read") from None
    except Exception as exc:  # noqa: BLE001 - torch's refusals have no one type
        # **Said as every list says a refused read** (`refusal_line`; the owner's
        # supplement, LR-S 三): the plain words, the exception's kind as the
        # reference, never the loader's text, which goes to the service log here.
        logger.warning("Checkpoint %s could not be read", path, exc_info=True)
        raise ValueError(f"holds {name}: {refusal_line(exc)}") from None
    checkpoint = read.checkpoint
    try:
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"holds {name}, which is not a checkpoint record")
        try:
            record = read_model_record(checkpoint)
        except ModelRecordError as exc:
            raise ValueError(f"holds {name}, whose record this version cannot read "
                             f"({_said(exc)})") from None
        try:
            kind = normalize_run_layout_key(record.model_spec.encoder.kind)
        except ValueError:
            kind = None
        if kind != layout:
            raise ValueError(f"holds {name}, whose model is not filed under its layout {layout}")
        try:
            if current is not None:
                verify_training_record(checkpoint, current, strict_roles(checkpoint),
                                       recorded_by=f"{run}/{name}", compared_with=compared_with)
        except TrainingRecordMismatch as exc:
            raise ValueError(f"holds {name}, which does not match {compared_with}: "
                             f"{_said(exc)}") from None
        try:
            facts = _facts(name, read.identity.sha256, checkpoint, record)
        except ValueError as exc:
            raise ValueError(f"holds {name}: {exc}") from None
    finally:
        del checkpoint, read
    return facts.entry.sha256, facts


# =============================================================================
# Export
# =============================================================================
@dataclass(frozen=True)
class ExportRequest:
    """What one export writes, resolved by the service once (§B.1): the
    transfer folder and its device number, the package's name and kind, the
    workspace (its folder, listed name and fingerprint), for a model package
    its runs (``(layout, run)``, the chosen model's and the ancestors that
    travel) and the chosen file (``(layout, run, file, sha256)``), the source
    files folder and the digests of the source files to carry by role, the
    job's id; for a model package, the runs it was trained from that do not
    travel, base first (`lineage`, I.2.2), and the results registry whose
    test results of the carried checkpoints go with it (`registry`, None
    with Models' box unticked, I.2.4)."""

    transfer_dir: Path
    device: int
    name: str
    contents: str
    workspace_dir: Path
    workspace_name: str
    fingerprint: str
    runs: Tuple[Tuple[str, str], ...]
    model: Optional[Tuple[str, str, str, str]]
    sources_dir: Optional[Path]
    sources: Mapping[str, str]
    job_id: str
    lineage: Tuple[Generation, ...] = ()
    registry: Optional[Path] = None


@dataclass(frozen=True)
class ExportResult:
    """The package published: its folder, the bytes of its files, whether the
    transfer folder is on the server's own disk (§D.2), and, with a results
    registry, the test results it carries (None when none went) and what
    stayed on this server by cause (`package_results.Gathered.staying`:
    ``unchecked``, ``not_kept``), the child's final count (I.2.3)."""

    path: Path
    size_bytes: int
    own_disk: bool
    results: Optional[Results] = None
    staying: Mapping[str, int] = dataclass_field(default_factory=dict)


@dataclass(frozen=True)
class _Copy:
    """One member to write: its path in the package, the file it is read from
    inside `within`, its size, the digest its reader returned (None for a
    file no reader reads here: a log, the build record), the stat identity
    that binds such a file, and the words when it changed while copied."""

    path: str
    source: Path
    within: Path
    size: int
    sha256: Optional[str]
    identity: Optional[Tuple[int, ...]]
    changed: str


def _same_device(folder: Path, device: Optional[int]) -> bool:
    if device is None:
        return True
    try:
        return os.stat(folder).st_dev == device
    except OSError:
        return False


def own_disk(transfer: Path, workspaces_root: Optional[Path]) -> bool:
    """**Whether the transfer folder is on the server's own disk** (§D.2): on
    the device of ``/`` or of the workspaces root. The one rule: the export
    says it in its result, and the service's form, its import and Data
    locations say it from `src.api.services.packages.folder_facts`, which
    calls this. A folder that cannot be stat-ed is not said to be on it."""
    try:
        device = os.stat(transfer).st_dev
    except OSError:
        return False
    others = set()
    for path in (Path("/"), workspaces_root):
        if path is None:
            continue
        try:
            others.add(os.stat(path).st_dev)
        except OSError:
            continue
    return device in others


def _export_refused(words: str, reason: str, stage: str) -> TransferRefused:
    return TransferRefused(words, reason=reason, stage=stage)


def lineage_argument(lineage: Sequence[Generation]) -> str:
    """**The lineage as the export's ``--lineage`` takes it** (I.2.4): compact
    JSON by the record's own rules (`package_format.encode_lineage`), refused
    in words when it is longer than `LINEAGE_ARGUMENT_MAX`, so it never meets
    Linux's 128 kB limit for one argument, which a lineage with every text
    at its 200-character limit passes (about 193 kB; SPEC Deviations, lane
    Q1). Refused, not passed in a file: on the command line, every input of
    the job is in the one command the runner logs. The one rule: the export
    refuses such a request (`export_package`), and the service's start says
    it before it starts the job (`src.api.services.packages`, lane Q5).

    Raises:
        TransferRefused: reason ``usage``, stage ``checking``: the lineage is
            not one a record holds (its reader's words), or it is too long.
    """
    try:
        text = encode_lineage(lineage)
    except PackageRefused as exc:
        raise _export_refused(f"the lineage given is not readable: {exc.words}.", "usage",
                              "checking") from None
    except ValueError as exc:
        raise _export_refused(f"the lineage given is not readable: {_said(exc)}", "usage",
                              "checking") from None
    if len(text) > LINEAGE_ARGUMENT_MAX:
        raise _export_refused(
            f"the record of the runs it was trained from takes {size_words(len(text))}, more "
            f"than the {size_words(LINEAGE_ARGUMENT_MAX)} an export is given. Include the runs "
            "it was trained from, so they travel as runs.", "usage", "checking")
    return text


def _check_export_request(request: ExportRequest) -> None:
    """The request's own shape, before anything is read (exit 2's refusals
    of the script are its own; these are the library's)."""
    def usage(words: str) -> TransferRefused:
        return _export_refused(words, "usage", "checking")

    if package_name_problem(request.name) is not None:
        raise usage(f"the package name is refused: {package_name_problem(request.name)}")
    if request.contents not in CONTENTS:
        raise usage(f"a package holds {' or '.join(CONTENTS)}")
    if (request.contents == "model") != (request.model is not None) or \
            (request.contents == "model") != bool(request.runs):
        raise usage("a model package names its runs and its model; a workspace package neither")
    if request.model is not None and tuple(request.model[:2]) not in set(request.runs):
        raise usage("the model is not in one of the runs named")
    if len(set(request.runs)) != len(request.runs):
        raise usage("a run is named twice")
    if request.sources and request.sources_dir is None:
        raise usage("source files are named without the source files folder")
    if not Path(request.transfer_dir).is_absolute() or not Path(request.workspace_dir).is_absolute():
        raise usage("the folders are named by their absolute paths")
    if request.contents != "model" and (request.lineage or request.registry is not None):
        raise usage("a workspace package carries no lineage and no test results")
    if request.registry is not None and not Path(request.registry).is_absolute():
        raise usage("the results registry is named by its absolute path")
    lineage_argument(request.lineage)


def _checked_workspace(request: ExportRequest, copies: List[_Copy]
                       ) -> Tuple[Path, Dict[str, str], Optional[str], bool, Any,
                                  Mapping[str, str]]:
    """Stage ``checking`` for the workspace: its folder, the digests of its
    training roles, its build time, whether its fixture goes too, its
    dataset record and the four graph roles `verify_workspace` bound; each
    file's copy is appended to `copies`."""
    ws = Path(request.workspace_dir).resolve()
    try:
        bound, _cohorts, digests, record = verify_workspace(ws)
    except Exception as exc:  # noqa: BLE001 - the consumers' readers' refusals, whatever their type
        raise _checks_refused(exc, ws, "this workspace", "not_exportable", "checking",
                              _export_refused) from None
    fingerprint = digests.get(MANIFEST_FILENAME)
    if fingerprint != request.fingerprint:
        raise _export_refused("this workspace is not the dataset that was chosen: its "
                              "fingerprint changed since.", "not_exportable", "checking")
    for path in workspace_paths(build_record=False, fixture=False):
        name = path.split("/", 1)[1]
        if name not in digests:
            raise _export_refused(f"this workspace does not pass its own checks: {name} was not "
                                  "read", "not_exportable", "checking")
        copies.append(_Copy(path, ws / name, ws, _size(ws / name), digests[name], None,
                            f"{name} changed while it was copied."))
    built = ws / WORKSPACE_BUILD_FILENAME
    built_at = None
    info = _lstat(built)
    if info is not None and stat.S_ISREG(info.st_mode):
        # Descriptive and unbound (artifacts.py): carried byte for byte, bound
        # by its stat identity, never re-made.
        copies.append(_Copy(f"{_WORKSPACE}/{WORKSPACE_BUILD_FILENAME}", built, ws, info.st_size,
                            None, stat_identity(info),
                            f"{WORKSPACE_BUILD_FILENAME} changed while it was copied."))
        build = read_workspace_build(ws, fingerprint)
        built_at = build.built_at if build.state == "recorded" else None
    fixture = None
    if os.path.lexists(fixture_dir(ws) / FIXTURE_RECORD):
        try:
            fixture = read_gene_fixture(ws, manifest_sha256=fingerprint)
        except (TaskFixtureError, OSError) as exc:
            # Carried only when its reader passes (A.7); a run trained on it
            # is then refused by name, below.
            logger.warning("The gene fixture is not exported: %s", _said(exc))
    if fixture is not None:
        for file_name, digest in fixture_files(fixture).items():
            source = fixture_dir(ws) / file_name
            copies.append(_Copy(f"{_WORKSPACE}/{FIXTURE_DIR.as_posix()}/{file_name}",
                                source, ws, _size(source), digest, None,
                                f"{file_name} changed while it was copied."))
    current = workspace_roles(bound, digests, fingerprint, fixture)
    return ws, current, built_at, fixture is not None, record, bound


def fixture_files(fixture: Any) -> Dict[str, str]:
    """The digest of each of a gene fixture's three files by its name, as
    `read_gene_fixture` returned them (`fixture`): what an export carries and
    lists, and what an import, and the service's preview of it
    (`src.api.services.packages.preview_import`), compare with the package's
    listed digests."""
    return {FIXTURE_RECORD: fixture.identity.sha256,
            **{f"{split}_samples.json": fixture.samples[split].identity.sha256
               for split in ("train", "val")}}


def _lstat(path: Path) -> Optional[os.stat_result]:
    try:
        return os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None


def _size(path: Path) -> int:
    info = _lstat(path)
    return info.st_size if info is not None else 0


def _checked_run(ws: Path, layout: str, run: str, current: Mapping[str, str],
                 copies: List[_Copy]) -> List[_Facts]:
    """Stage ``checking`` for one run: every ``.pt`` of its ``checkpoints/``
    read by the consumers' readers (`_read_model`), its two kinds of log by
    their stat identity; each file's copy is appended to `copies`. Files of
    other names (``evaluations.json``, ``config.yaml``, ``graph_split.pt`` at
    the run's top) are never opened."""
    def refused(words: str) -> TransferRefused:
        return _export_refused(words, "not_exportable", "checking")

    if layout not in RUN_LAYOUT_KEYS:
        raise refused(f"the run {run} is filed under {layout}, which this version does not "
                      "export.")
    if fat_name_problem(run) is not None:
        raise refused(f"the run {run} has a name a drive cannot hold, and a run is never "
                      "renamed.")
    run_dir = ws / RUNS_DIRNAME / layout / run
    info = _lstat(run_dir)
    if info is None or stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode) \
            or run_dir_outside(run_dir, ws) is not None:
        raise refused(f"the run {run} is not a folder in this workspace.")
    base = f"{RUNS_DIRNAME}/{layout}/{run}"
    changed = f"the run {run} changed while it was copied."
    facts: List[_Facts] = []
    for directory, kind in ((RUN_CHECKPOINTS_DIRNAME, "checkpoint"), (RUN_LOGS_DIRNAME, "log")):
        folder = run_dir / directory
        try:
            names = sorted(entry.name for entry in os.scandir(folder))
        except FileNotFoundError:
            names = []
        except OSError as exc:
            # By its class, never its text (N3 fix round 5; the cross-layer step's F2).
            raise refused_by_system(exc, f"the run {run}'s {directory} cannot be listed",
                                    system_refusals.LIST, "checking", folder) from None
        for name in names:
            path = f"{base}/{directory}/{name}"
            if kind == "log" and member_path_problem(path) is not None:
                continue  # not a log the run view reads (or not a name it writes): never opened
            if kind == "checkpoint" and not name.endswith(".pt"):
                continue  # evaluations.json, its .lock: never opened (D7)
            if member_path_problem(path) is not None:
                raise refused(f"the run {run} holds {name}, a name a drive cannot hold.")
            entry = _lstat(folder / name)
            if entry is None or not stat.S_ISREG(entry.st_mode):
                raise refused(f"the run {run} holds {name}, which is not a file.")
            if kind == "log":
                if entry.st_size > LOG_MAX_BYTES:
                    raise refused(f"the run {run} holds a log larger than "
                                  f"{size_words(LOG_MAX_BYTES)}.")
                copies.append(_Copy(path, folder / name, ws, entry.st_size, None,
                                    stat_identity(entry), changed))
                continue
            try:
                sha256, fact = _read_model(folder / name, name, run, layout, ws, current,
                                           "this workspace")
            except ValueError as exc:
                raise refused(f"the run {run} {exc}.") from None
            facts.append(fact)
            copies.append(_Copy(path, folder / name, ws, entry.st_size, sha256, None, changed))
    if not facts:
        raise refused(f"the run {run} holds no checkpoint.")
    return facts


def _checked_sources(request: ExportRequest, record: Any, copies: List[_Copy]
                     ) -> Tuple[SourceEntry, ...]:
    """Stage ``checking`` for the source files: each the one the workspace's
    dataset record names for its role, kept in the store (`resolve_entry`),
    its copy appended to `copies`."""
    if not request.sources:
        return ()
    named = _named_sources(record)
    if set(request.sources) - set(SOURCE_ROLES):
        raise _export_refused("a source file is named by a role that is not one.", "usage",
                              "checking")
    root = Path(request.sources_dir).resolve()
    out = []
    for role in SOURCE_ROLES:
        sha256 = request.sources.get(role)
        if sha256 is None:
            continue
        if named.get(role) != sha256:
            raise _export_refused(f"the {ROLE_WORDS[role]} file named is not the one this "
                                  "workspace was built from.", "not_exportable", "checking")
        try:
            entry = source_store.resolve_entry(root, role, sha256)
        except SourceRefused as exc:
            if exc.cause in _READ_REFUSED:
                # A read the system refused (N3 fix round 5, P5-1): its class's code, whose
                # step is the administrator's, said once by it (`refusal_words`), never the
                # Get that ``kept_source`` leads to; the store's words, the fact alone (the
                # store logged the read). Its steps are the store's field, each said once
                # (N3 fix round 7, P7-1: the first read's class gave the only step). The facts
                # are the store's own words, one per refused read: said whole, never cut at
                # `_SAID_MAX`, a reader's own text's cap (N3 fix round 8, P8-1: a third read's
                # fact was cut mid-word while its step was said).
                facts = system_refusals.facts_of(str(exc), exc.steps)
                raise TransferRefused(f"the kept {ROLE_WORDS[role]} file cannot be used: "
                                      f"{_one_line(facts)}.", reason=exc.cause, stage="checking",
                                      steps=exc.steps) from None
            raise _export_refused(f"the kept {ROLE_WORDS[role]} file cannot be used: "
                                  f"{_said(exc)}", "kept_source", "checking") from None
        receipt = entry.receipts[-1] if entry.receipts else None
        out.append(SourceEntry(
            role=role, sha256=sha256, filename=entry.path.name,
            declared_version=_text_or_none(entry.declared_version),
            acquired_method=receipt.method if receipt else None,
            acquired_at=_text_or_none(receipt.acquired_at) if receipt else None))
        copies.append(_Copy(f"{_SOURCES}/{entry.path.name}", entry.path, root,
                            int(entry.size_bytes or 0), sha256, None,
                            f"the kept {ROLE_WORDS[role]} file does not match its digest."))
    return tuple(out)


def _named_sources(record: Any) -> Dict[Any, Any]:
    """Each role's source digest as the workspace's dataset record names it,
    from the record `verify_workspace` returned (verified against the split
    manifest and the graph): the one rule by which the export carries a
    source (`_checked_sources`) and the import takes one
    (`_check_sources_named`, I.3.2)."""
    return {entry.get("role"): entry.get("digest")
            for entry in (record.record.get("sources") or []) if isinstance(entry, Mapping)}


def _text_or_none(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and len(value) <= 200 else None


def _lineage_unmet(runs: Sequence[RunEntry], model: Optional[Tuple[str, str, str, str]],
                   lineage: Sequence[Generation]) -> Optional[str]:
    """**The run a lineage given does not meet**, or None (I.2.4): the carried
    runs' checkpoints, as this export read them (`_read_model`, so their
    parents are their bytes'), against the record's junction rule (I.1.5,
    checks 2 and 4): no generation is a carried run; exactly one carried run
    names a parent the package does not carry; and each of that run's
    checkpoints that names a parent names ``lineage[-1]``'s run and one of
    its digests. Returns that run's name, else the lowest carried run on the
    model's chain (the one the lineage would join)."""
    if not lineage:
        return None
    carried = {(run.layout, run.name) for run in runs}
    files = {(run.name, entry.sha256) for run in runs for entry in run.checkpoints}
    joins = [run for run in runs if any(
        entry.parent_run is not None and (entry.parent_run, entry.parent_sha256) not in files
        for entry in run.checkpoints)]
    parent = lineage[-1]
    digests = {sha256 for _file, sha256 in parent.checkpoints}
    if len(joins) == 1 and not any((g.layout, g.run) in carried for g in lineage) and all(
            entry.parent_run is None
            or (entry.parent_run == parent.run and entry.parent_sha256 in digests)
            for entry in joins[0].checkpoints):
        return None
    if joins:
        return joins[0].name
    by_file = {(run.name, entry.sha256): (run, entry) for run in runs for entry in run.checkpoints}
    layout, name, file, _sha256 = model if model is not None else (None, None, None, None)
    run = next((run for run in runs if (run.layout, run.name) == (layout, name)), runs[0])
    entry = next((entry for entry in run.checkpoints if entry.file == file), run.checkpoints[0])
    seen = {run.name}
    while entry.parent_run is not None:
        found = by_file.get((entry.parent_run, entry.parent_sha256))
        if found is None or found[0].name in seen:
            break
        run, entry = found
        seen.add(run.name)
    return run.name


def _export_results(request: ExportRequest, copies: Sequence[_Copy],
                    binding: Tuple[Mapping[str, str], str]
                    ) -> Tuple[Optional[Results], List[_Copy], Mapping[str, int]]:
    """Stage ``checking`` for the test results (I.2.4), called only with a
    results registry (Models' box ticked): `package_results.gather` over the
    carried checkpoints (each ``.pt`` among `copies`, by the digest its read
    gave) with this workspace's `binding` (its bound graph digests and its
    dataset record's digest, as `verify_workspace` returned them), so a
    result the target's binding check would refuse stays here. Returns the
    record's ``results`` block, a copy for each of their files (bound by the
    digest its reader gave) and what stayed, by cause. **The one place the
    export imports evaluation data's module** (I.7.2 item 4).

    Raises:
        TransferRefused: a version or a report that would travel cannot
            (I.2.5's words, reason ``not_exportable``), or the registry is
            refused (reason ``usage``).
    """
    from src.evaluation import package_results

    carried = {str(copy.sha256): copy.source for copy in copies
               if copy.path.startswith(f"{RUNS_DIRNAME}/") and copy.path.endswith(".pt")}
    try:
        gathered = package_results.gather(Path(str(request.registry)), carried, binding=binding)
    except package_results.ResultsRefused as exc:
        raise _export_refused(exc.words, "not_exportable", "checking") from None
    except ValueError as exc:  # the registry, or its versions/, refused (`RegistryRefused`)
        raise _export_refused(f"the results registry cannot be used: {_said(exc)}", "usage",
                              "checking") from None
    out = []
    for copy in gathered.copies:
        parts = copy.path.split("/")
        changed = (f"the test results of {parts[2]} changed while they were copied."
                   if copy.checkpoint_sha256 is not None else
                   f"the data version {parts[1]} changed while it was copied.")
        out.append(_Copy(copy.path, copy.source, copy.within, copy.size, copy.sha256, None,
                         changed))
    return gathered.results, out, dict(gathered.staying)


def _copy_refusal(exc: OSError, copy: _Copy, written: int, total: int, transfer: Path,
                  device: int) -> TransferRefused:
    """A copy's `OSError` in §B.5's words. **The server's own file** (its open or a read,
    which `copy_member` names) is not the drive's: gone, it changed while it was copied;
    otherwise its open or read the system refused, said at the copy by its class
    (`refused_by_system`; N3 fix round 5, P5-2, 2026-12-20: it had been raised, and the
    command printed "Not exported: <strerror>."). Any other is the drive's
    (`_drive_refusal`)."""
    if not _same_device(transfer, device):
        return _export_refused("the drive was removed or replaced while it was written.",
                               "drive_gone", "copying")
    if exc.filename is not None and Path(exc.filename) == copy.source:
        if isinstance(exc, FileNotFoundError):
            return _export_refused(copy.changed, "changed", "copying")
        return refused_by_system(exc, f"{copy.path} could not be read on this server",
                                 system_refusals.READ, "copying", copy.source)
    return _drive_refusal(exc, copy.path, written, total, transfer, device)


def _drive_refusal(exc: OSError, path: str, written: int, total: int, transfer: Path,
                   device: int) -> TransferRefused:
    """A write of the package's `path` to the drive refused, in §B.5's words (a drive gone,
    full, read-only, a file too large for it); one those words do not name by its class
    (`refused_by_system`; N3 fix round 5: it had been raised to the command's last words)."""
    if not _same_device(transfer, device):
        return _export_refused("the drive was removed or replaced while it was written.",
                               "drive_gone", "copying")
    code = exc.errno
    if code in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
        return _export_refused(f"the drive is full: {size_words(written)} of "
                               f"{size_words(total)} were written.", "no_space", "copying")
    if code == errno.EFBIG:
        return _export_refused(f"{posixpath.basename(path)} is larger than this drive "
                               "holds in one file.", "too_large", "copying")
    if code in (errno.EROFS, errno.EACCES, errno.EPERM):
        return _export_refused("the service cannot write to the transfer folder.",
                               "not_writable", "copying")
    if code in (errno.EIO, errno.ENODEV, errno.ENXIO):
        return _export_refused("the drive was removed or replaced while it was written.",
                               "drive_gone", "copying")
    return refused_by_system(exc, f"{path} could not be written to the transfer folder",
                             system_refusals.WRITE, "copying", exc.filename or transfer)


def _need_space(transfer: Path, need: int, margin: int, stage: str) -> None:
    try:
        free = shutil.disk_usage(transfer).free
    except OSError:
        return
    if free < need + margin:
        raise _export_refused(f"the drive has {size_words(free)} free, and the package needs "
                              f"{size_words(need + margin)}.", "no_space", stage)


def _read_back(staging: Path, written: Sequence[Tuple[str, str, int]],
               progress: Any, total: int) -> None:
    """Stage ``verifying``: the staging's directories synced, then each file
    written put on disk, dropped from the page cache and hashed again from
    the drive (`file_sha256`), which must give the digest written."""
    sync_tree(staging)
    done = 0
    for path, digest, size in written:
        target = staging / path
        drop_cached(target)
        if file_sha256(target) != digest:
            raise _export_refused(f"the drive did not keep {posixpath.basename(path)} as "
                                  "written.", "read_back", "verifying")
        done += size
        if progress is not None:
            progress.advance(done, total)


def export_package(request: ExportRequest, *, progress: Optional[Any]) -> ExportResult:
    """**Write the package `request` names into its transfer folder** (the
    module docstring's four stages; §B.2).

    Returns:
        The package published.

    Raises:
        TransferRefused: what was asked fails a check (the transfer folder
            overlapping a folder it is kept apart from among them: the write
            rule, ``kept_apart``, checked first, at the folder and at the job's
            staging ``<transfer>/.incoming/<job_id>``, where a folder mounted
            whole at ``.incoming`` is seen: fix round 2, F9), or the drive or the copy
            failed; nothing was published, and the job's staging is removed
            (unless the drive is gone).
        OSError: a failure the table of words does not name, after the same
            cleanup (the command says it by its class, `unnamed_refusal`).
        BaseException: a cancel (`KeyboardInterrupt`) or an orphaned job
            (`JobOrphaned`), after the same cleanup.
    """
    _check_export_request(request)
    transfer = Path(request.transfer_dir)
    _stage(progress, "checking")
    _write_apart(KEY_TRANSFER_DIR, transfer, "The package", "checking", _export_refused)
    _write_apart(KEY_TRANSFER_DIR, transfer / source_store.INCOMING / request.job_id,
                 "The package's staging", "checking", _export_refused)
    if not _same_device(transfer, request.device):
        raise _export_refused("the drive was removed or replaced.", "drive_gone", "checking")
    final = transfer / request.name
    if os.path.lexists(final):
        raise _export_refused(f"a package named {request.name} is in the folder already. "
                              "Nothing was replaced.", "name_taken", "checking")
    copies: List[_Copy] = []
    ws, current, built_at, fixture, record, bound = _checked_workspace(request, copies)
    runs: List[RunEntry] = []
    facts_of: Dict[Tuple[str, str], List[_Facts]] = {}
    for layout, run in request.runs:
        facts_of[(layout, run)] = _checked_run(ws, layout, run, current, copies)
    held = {copy.path: str(copy.sha256) for copy in copies
            if copy.path.startswith(f"{RUNS_DIRNAME}/") and copy.path.endswith(".pt")}
    for (layout, run), facts in facts_of.items():
        problem = _run_problem(layout, run, facts, held)
        if problem is not None:
            raise _export_refused(f"the run {run} does not agree with itself: {problem}.",
                                  "not_exportable", "checking")
        role = "model" if request.model is not None and request.model[:2] == (layout, run) \
            else "ancestor"
        runs.append(RunEntry(layout=layout, name=run, role=role,
                             checkpoints=tuple(fact.entry for fact in facts)))
    if request.model is not None:
        layout, run, file, sha256 = request.model
        if held.get(f"{RUNS_DIRNAME}/{layout}/{run}/{RUN_CHECKPOINTS_DIRNAME}/{file}") != sha256:
            raise _export_refused(f"the chosen model {file} changed since it was chosen.",
                                  "changed", "checking")
    unmet = _lineage_unmet(runs, request.model, request.lineage)
    if unmet is not None:
        raise _export_refused(f"the lineage given does not meet the run {unmet}.", "usage",
                              "checking")
    sources = _checked_sources(request, record, copies)
    results: Optional[Results] = None
    staying: Mapping[str, int] = {}
    if request.registry is not None:
        results, result_copies, staying = _export_results(
            request, copies, (bound, record.identity.sha256))
        copies += result_copies
        _item(progress, "results", "carried" if results is not None else "none",
              counts={"reports": len(results.reports) if results is not None else 0,
                      "versions": len(results.versions) if results is not None else 0,
                      **staying})
    for copy in copies:
        if member_path_problem(copy.path) is not None:
            raise _export_refused(f"{posixpath.basename(copy.path)} has a name a drive cannot "
                                  "hold.", "not_exportable", "checking")
    if len(copies) > MAX_MEMBERS:
        raise _export_refused(f"the package would list more than {MAX_MEMBERS:,} files.",
                              "not_exportable", "checking")

    total = sum(copy.size for copy in copies)
    on_own_disk = own_disk(transfer, ws.parent)
    margin = MIN_FREE_BYTES if on_own_disk else DRIVE_MARGIN
    _stage(progress, "copying", total=total, unit="bytes")
    _need_space(transfer, total, margin, "copying")
    incoming = transfer / source_store.INCOMING
    staging = incoming / request.job_id
    try:
        incoming.mkdir(exist_ok=True)
        staging.mkdir()
    except FileExistsError:
        raise _export_refused("this job's staging is in the folder already.", "usage",
                              "copying") from None
    except OSError as exc:
        if exc.errno in (errno.EROFS, errno.EACCES, errno.EPERM):
            raise _export_refused("the service cannot write to the transfer folder.",
                                  "not_writable", "copying") from None
        raise
    release = None
    try:
        written = _copy_all(copies, staging, transfer, request.device, total, margin, progress)
        _stage(progress, "verifying", total=total, unit="bytes")
        try:
            _read_back(staging, written, progress, total)
        except OSError as exc:
            if not _same_device(transfer, request.device) or exc.errno in (
                    errno.EIO, errno.ENODEV, errno.ENXIO, errno.ENOENT):
                raise _export_refused("the drive was removed or replaced while it was written.",
                                      "drive_gone", "verifying") from None
            raise
        _stage(progress, "publishing")
        revision = _revision()
        manifest = Manifest(
            created_at=_now(), contents=request.contents, revision=revision["revision"],
            dirty=revision["dirty"], exporter_job_id=request.job_id,
            workspace_name=request.workspace_name, fingerprint=request.fingerprint,
            gene_fixture=fixture, built_at=_text_or_none(built_at), model=request.model,
            runs=tuple(runs), sources=sources,
            members=tuple(sorted((Member(path, size, digest) for path, digest, size in written),
                                 key=lambda member: member.path)),
            lineage=tuple(request.lineage), results=results)
        try:
            data = encode_manifest(manifest)
        except ValueError as exc:
            raise _export_refused(f"its package record cannot be written: {_said(exc)}",
                                  "not_exportable", "publishing") from None
        try:
            record_sha256 = publish_bytes(staging / MANIFEST_NAME, data, replace=False)
        except OSError as exc:
            raise _drive_refusal(exc, MANIFEST_NAME, total, total, transfer,
                                 request.device) from None
        # The record's read-back (decision row 6, I.2.4): put on disk, dropped
        # from the page cache, and read from the drive by the scan, whose
        # digest of the bytes it read must be the one written.
        try:
            sync_tree(staging)
            drop_cached(staging / MANIFEST_NAME)
            scan = scan_package(staging)
        except OSError as exc:
            if not _same_device(transfer, request.device) or exc.errno in (
                    errno.EIO, errno.ENODEV, errno.ENXIO, errno.ENOENT):
                raise _export_refused("the drive was removed or replaced while it was written.",
                                      "drive_gone", "publishing") from None
            raise
        if scan.state != "complete" or scan.manifest is None \
                or scan.manifest.sha256 != record_sha256:
            raise _export_refused("the drive did not keep the package as written.",
                                  "read_back", "publishing")
        if not _same_device(transfer, request.device):
            raise _export_refused("the drive was removed or replaced while it was written.",
                                  "drive_gone", "publishing")
        release = hold_cancel(progress)
        if progress is not None:
            progress.check_parent()
        try:
            publish_directory(staging, final)
        except FileExistsError:
            raise _export_refused(f"a package named {request.name} appeared in the folder. "
                                  "Nothing was replaced.", "name_taken", "publishing") from None
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        try:
            incoming.rmdir()
        except OSError:
            pass
        if release is not None:
            release()
        raise
    try:
        incoming.rmdir()
    except OSError:
        pass
    _published(progress)
    return ExportResult(path=final, size_bytes=manifest.size_bytes + len(data),
                        own_disk=on_own_disk, results=results, staying=staying)


def _revision() -> Dict[str, Any]:
    """The exporter's code revision and whether its checkout is dirty
    (`run_environment.code_revision`), or nothing when it cannot be read."""
    from src.utils.run_environment import code_revision

    try:
        found = code_revision(_PROJECT_ROOT)
    except Exception:  # noqa: BLE001 - the revision is display, never a reason to refuse
        return {"revision": None, "dirty": None}
    revision = found.get("revision")
    dirty = found.get("dirty")
    return {"revision": revision if isinstance(revision, str) else None,
            "dirty": dirty if isinstance(dirty, bool) else None}


def _copy_all(copies: Sequence[_Copy], staging: Path, transfer: Path, device: int, total: int,
              margin: int, progress: Any) -> List[Tuple[str, str, int]]:
    """Stage ``copying``: each member through `copy_member` into `staging`,
    in the order the copies were checked (the workspace, the fixture, the
    runs, the sources), the drive's device and free space checked before
    each; returns each file's path, digest written and size."""
    counter = _Counter(progress, total)
    written: List[Tuple[str, str, int]] = []
    for copy in copies:
        if not _same_device(transfer, device):
            raise _export_refused("the drive was removed or replaced while it was written.",
                                  "drive_gone", "copying")
        _need_space(transfer, total - counter.done, margin, "copying")
        target = staging / copy.path
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = copy_member(copy.source, target, within=copy.within, size=copy.size,
                                 sha256=copy.sha256, advance=counter)
        except PackageRefused as exc:
            reason = "kept_source" if copy.path.startswith(f"{_SOURCES}/") else "changed"
            raise _export_refused(copy.changed, reason, "copying") from exc
        except OSError as exc:
            raise _copy_refusal(exc, copy, counter.done, total, transfer, device) from None
        if copy.identity is not None:
            info = _lstat(copy.source)
            if info is None or stat_identity(info) != copy.identity:
                raise _export_refused(copy.changed, "changed", "copying")
        written.append((copy.path, digest, copy.size))
    return written


def _published(progress: Any) -> None:
    """The stage `PUBLISHED`, once a commit is whole: written with no parent
    check, and none after it (`JobProgress.stage`), since an orphaned job is
    complete once it has published (C.5), so the items said after it are
    written too, as `write_and_publish`'s are."""
    if progress is None:
        return
    from src.utils.job_progress import PUBLISHED

    progress.stage(PUBLISHED)


# =============================================================================
# Import
# =============================================================================
@dataclass(frozen=True)
class ImportRequest:
    """What one import reads and where it goes, resolved by the service once
    (§C.3): the package's folder, the digest of the record its preview read,
    the transfer folder's device number (None by hand: not bound), the
    workspaces root, a new workspace's `name` or the workspace to reuse
    (`into`), the source files folder (None: no source is added), the job's
    id, and the results registry its test results go into (None: the import
    box unticked, or no usable registry; nothing under a registry is opened,
    I.3.5)."""

    package_dir: Path
    manifest_sha256: str
    device: Optional[int]
    workspaces_root: Path
    name: Optional[str]
    into: Optional[str]
    sources_dir: Optional[Path]
    job_id: str
    registry: Optional[Path] = None


@dataclass(frozen=True)
class ImportResult:
    """What an import came to: the workspace's name, whether it was created,
    its fixture (``added``, ``already_here`` or ``none``), each run as
    ``(layout, name, state)`` (``added``, ``already_here``, or ``not_added``
    when a run of its name appeared at the publish), each source as
    ``(role, state, reason)`` (``added``, ``already_kept`` or ``not_kept``, or
    ``not_added``: kept here, its read refused by the system, in the store's words),
    and each test result the record carries as ``(label, run_id, state,
    why)`` (``added``, ``already_here`` or ``not_added``, I.3.6)."""

    workspace: str
    created: bool
    fixture: str
    runs: Tuple[Tuple[str, str, str], ...]
    sources: Tuple[Tuple[str, str, Optional[str]], ...]
    results: Tuple[Tuple[str, str, str, Optional[str]], ...] = ()


def _import_refused(words: str, reason: str, stage: str) -> TransferRefused:
    return TransferRefused(words, reason=reason, stage=stage)


def _write_apart(key: str, place: Path, what: str, stage: str,
                 refused: Callable[[str, str, str], TransferRefused]) -> None:
    """**A package job's writes keep the write rule** (2026-12-16;
    `job_progress.job_write_apart`): `place`, written for the data location
    `key` (a package in the transfer folder, an imported workspace), only where
    Settings would allow that folder, before anything is written there. A data
    job the runner started had its folders kept apart when it was started, and is
    not checked again.

    Raises:
        TransferRefused: ``kept_apart``, in the write rule's words, whole (never
            cut: they name both folders and the fix)."""
    try:
        job_write_apart(key, place, what=what)
    except DirectoryRefused as exc:
        raise refused(" ".join(str(exc).split()), "kept_apart", stage) from None


def _read_package(request: ImportRequest) -> Tuple[Path, Manifest]:
    """Stage ``reading``: the drive bound, the package folder not a link, its
    record read and scanned whole, and the record's digest the preview's."""
    package = Path(request.package_dir)
    if not _same_device(package.parent, request.device):
        raise _import_refused("the drive was removed or replaced.", "drive_gone", "reading")
    info = _lstat(package)
    if info is None:
        raise _import_refused("the package is not in the transfer folder now.", "drive_gone",
                              "reading")
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
        raise _import_refused("the package is not readable: it is a link or not a folder.",
                              "unreadable", "reading")
    root = package.resolve()
    try:
        scan = scan_package(root)
    except FileNotFoundError:
        raise _import_refused("the folder holds no package record.", "unreadable",
                              "reading") from None
    except OSError as exc:
        raise _import_refused("the drive could not be read. Plug it in and import again.",
                              "drive_gone", "reading") from exc
    if scan.state == "newer":
        raise _import_refused("the package was made by a newer version of SHEPHERD.", "newer",
                              "reading")
    if scan.state == "unreadable" or scan.manifest is None:
        raise _import_refused(f"the package is not readable: {scan.problem}.", "unreadable",
                              "reading")
    if scan.manifest.sha256 != request.manifest_sha256:
        raise _import_refused("the package changed since it was read. Choose it again.",
                              "package_changed", "reading")
    if scan.state != "complete":
        count = len(scan.missing) + len(scan.short)
        raise _import_refused(f"the package is incomplete: {count} of its files "
                              f"{'is' if count == 1 else 'are'} missing or cut short.",
                              "incomplete", "reading")
    return root, scan.manifest


def _check_members(manifest: Manifest, package: Path, device: Optional[int],
                   progress: Any) -> None:
    """**Decision 6's one integrity rule** (I.3.2), stage ``reading`` in
    bytes: every member the record lists read once and hashed against its
    listed size and SHA-256 (`package_format.check_member`, which writes
    nothing), the drive's device checked before each, before anything is
    copied, acquired or published. It covers the members this import does
    not add (a source kept here or with no folder to go to, a reused
    workspace's files, a fixture or a run here already, the test results with
    or without a registry), so a damaged package is refused as damaged,
    whatever it would have added; the copies after it hash again
    (`copy_member`), so a drive that changes its bytes is still caught.

    Raises:
        TransferRefused: a member's bytes are not the listed ones
            (``differs``, by its path and the check), it is a link or not a
            file (``unreadable``), or the drive is gone or fails
            (``drive_gone``, naming the member).
    """
    counter = _Counter(progress, manifest.size_bytes)
    _stage(progress, "reading", total=counter.total, unit="bytes")
    for member in manifest.members:
        if not _same_device(package.parent, device):
            raise _import_refused("the drive was removed or replaced.", "drive_gone", "reading")
        try:
            check_member(package / member.path, within=package, size=member.size,
                         sha256=member.sha256, shown=member.path, advance=counter)
        except PackageRefused as exc:
            if exc.state == "differs":
                raise _import_refused(f"{exc.words}.", "differs", "reading") from None
            raise _import_refused(f"the package is not readable: {exc.words}.", "unreadable",
                                  "reading") from None
        except OSError:
            raise _import_refused(f"the drive could not be read at {member.path}. Plug it in "
                                  "and import again.", "drive_gone", "reading") from None


def _check_sources_named(manifest: Manifest, record: Any) -> None:
    """Stage ``workspace`` (I.3.2, S2): each source the package carries must
    be the one the workspace's verified dataset record names for its role
    (`_named_sources`, the exporter's own rule), before anything is
    acquired. A source the record names that the package does not carry is
    not judged: the sources box may have left it out.

    Raises:
        TransferRefused: reason ``differs``, naming the source's path.
    """
    named = _named_sources(record)
    for source in manifest.sources:
        if named.get(source.role) != source.sha256:
            raise _import_refused(f"{_SOURCES}/{source.filename} is not the source its "
                                  "workspace's dataset record names: its checksum (SHA-256) "
                                  "differs.", "differs", "workspace")


def _check_bound_files(manifest: Manifest, digests: Mapping[str, str]) -> None:
    """Stage ``workspace`` of a reused workspace (I.3.2, S5): each of the
    package's files its split manifest binds must carry the digest this
    server's read of the workspace returned (`verify_workspace`'s, bound by
    the same split-manifest bytes), as a new workspace's are held by its
    readers on the staging.

    Raises:
        TransferRefused: reason ``differs``, naming the file's path.
    """
    listed = {member.path: member.sha256 for member in manifest.members}
    for path in workspace_paths(build_record=False, fixture=False):
        if listed.get(path) != digests.get(path.split("/", 1)[1]):
            raise _import_refused(f"{path} is not the file its split manifest binds: its "
                                  "checksum (SHA-256) differs.", "differs", "workspace")


def _copy_in(member: Member, package: Path, target: Path, device: Optional[int],
             advance: Callable[[int], None], stage: str) -> str:
    """One listed member copied off the drive into server-owned `target`
    against its listed size and digest (`copy_member`), before any reader
    sees it."""
    if not _same_device(package.parent, device):
        raise _import_refused("the drive was removed or replaced.", "drive_gone", stage)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        return copy_member(package / member.path, target, within=package, size=member.size,
                           sha256=member.sha256, advance=advance)
    except PackageRefused as exc:
        if exc.state == "differs":
            raise _import_refused(f"{exc.words}.", "differs", stage) from None
        raise _import_refused(f"the package is not readable: {exc.words}.", "unreadable",
                              stage) from None
    except OSError as exc:
        code = exc.errno
        if code in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
            raise _import_refused("the server's disk filled while the package was copied.",
                                  "no_space", stage) from None
        if code in (errno.EIO, errno.ENOENT, errno.ENODEV, errno.ENXIO) or \
                not _same_device(package.parent, device):
            raise _import_refused("the drive could not be read. Plug it in and import again.",
                                  "drive_gone", stage) from None
        raise


class _Counter:
    """The bytes a stage has copied, reported to the job's progress."""

    def __init__(self, progress: Any, total: int) -> None:
        self.progress, self.total, self.done = progress, total, 0

    def __call__(self, size: int) -> None:
        self.done += size
        if self.progress is not None:
            self.progress.advance(self.done, self.total)


def _members(manifest: Manifest, prefix: str) -> List[Member]:
    return [member for member in manifest.members if member.path.startswith(prefix)]


def _run_prefix(run: RunEntry) -> str:
    return f"{RUNS_DIRNAME}/{run.layout}/{run.name}/"


def _sources_apart(request: ImportRequest, roles: Sequence[str]) -> None:
    """**The write rule at the source places an import writes** (fix round 2 of the
    write rule, F9; probe 3, F13; `_write_apart`): the acquisition's staging and the
    folder of each role in `roles`, the roles the store does not keep yet. Reads
    the settings and the paths' links only.

    Raises:
        TransferRefused: reason ``kept_apart``, stage ``checking``."""
    if not roles:
        return
    root = Path(str(request.sources_dir))
    _write_apart(KEY_SOURCES_DIR, root / source_store.INCOMING / request.job_id,
                 "The source files' staging", "checking", _import_refused)
    for role in roles:
        _write_apart(KEY_SOURCES_DIR, root / role, f"The {role} files' folder",
                     "checking", _import_refused)


#: **A source kept here whose read the system refused** (`SourceRefused.cause`, the read's
#: class: `source_store.READ_REFUSED`; N3 fix round 4, P4-5, 2026-12-20): not one to add.
_READ_REFUSED = frozenset(source_store.READ_REFUSED.values())


def _sources_to_add(manifest: Manifest, request: ImportRequest) -> list[str]:
    """The roles of the package's source files the store here does not keep yet,
    in role order, as step 5 finds them; none when the source files folder is not
    usable here (step 5 then keeps none). A source kept here whose read the system
    refused (`_READ_REFUSED`) is not one: step 5 writes nothing for it. Reads the
    store's listing only: nothing is hashed."""
    root = Path(request.sources_dir) if request.sources_dir is not None else None
    if not manifest.sources or root is None or not root.is_absolute() or not root.is_dir():
        return []
    roles = []
    for source in sorted(manifest.sources, key=lambda s: SOURCE_ROLES.index(s.role)):
        try:
            source_store.resolve(root, source.role, source.sha256)
        except SourceRefused as exc:
            if exc.cause not in _READ_REFUSED:
                roles.append(source.role)
    return roles


def _import_sources(manifest: Manifest, package: Path, request: ImportRequest,
                    progress: Any) -> List[Tuple[str, str, str, Optional[str]]]:
    """Step 5: the source files the store does not keep yet, through the one
    acquisition, one file at a time in role order; returns each source as
    ``(role, sha256, state, reason)``. A source this server cannot keep is
    not kept, and the import goes on (decision 4); one whose received bytes
    are not the record's (the drive gave other bytes than step 1 hashed)
    fails the import there (decision 6): no later file is acquired, and the
    files kept before it stay kept (I.3.2's residual), counted in the words
    (review Q3-R1, 2026-12-02: one batch acquired every later file too, and
    the words called them added before it stopped).

    **The write rule at the places it writes** (fix round 2 of the write rule,
    F9, 2026-12-16; `_write_apart`): the acquisition's staging and the folder of
    each role it adds, all before the first file is acquired, so a folder mounted
    whole at ``<sources>/hpo`` refuses the import with no source added, rather
    than the acquisition's own check stopping it after the roles before it.
    `import_package` compares the same places before either workspace step
    (`_sources_apart`; probe 3, F13); here they are compared again where written.

    **A source kept here whose read the system refused is not acquired** (N3 fix
    round 4, P4-5, 2026-12-20; `_READ_REFUSED`): it is ``not_added``, in the store's
    words (the read's stage, its class, the administrator's step), as the import's
    preview says it (`packages.preview_import`), its progress item with that refusal
    as its cause, and the import goes on; the import's record keeps the format's
    ``not_kept`` for it (`_import_record`). It had been taken for a file not kept and
    acquired, so a role folder the service account cannot search ended in the
    acquisition's write and the job said "HPO: not kept. The file could not be kept
    (Permission denied).": the system's text, at another stage, for a kept file.

    Raises:
        TransferRefused: reason ``differs``, naming the source's path; reason
            ``kept_apart``, a place the write rule refuses."""
    out: List[Tuple[str, str, str, Optional[str]]] = []
    if not manifest.sources:
        return out
    root = Path(request.sources_dir) if request.sources_dir is not None else None
    usable = root is not None and root.is_absolute() and root.is_dir()
    items = []
    for source in sorted(manifest.sources, key=lambda s: SOURCE_ROLES.index(s.role)):
        if not usable:
            why = NO_SOURCES_FOLDER if root is None else SOURCES_FOLDER_UNUSABLE
            out.append((source.role, source.sha256, "not_kept", why))
            if progress is not None:
                progress.item(source.role, NOT_RECEIVED, reason=why, sha256=source.sha256)
            continue
        try:
            source_store.resolve(root, source.role, source.sha256)
        except SourceRefused as exc:
            if exc.cause in _READ_REFUSED:
                out.append((source.role, source.sha256, "not_added", str(exc)))
                if progress is not None:
                    progress.item(source.role, NOT_RECEIVED, reason=str(exc),
                                  sha256=source.sha256, cause=exc.cause)
                continue
            items.append(AcquireItem(
                role=source.role, method="server_file",
                path=package / _SOURCES / source.filename,
                locator=source_store.package_locator(package.name, source.filename),
                expect_sha256=source.sha256, within=package, follow_links=False))
            continue
        out.append((source.role, source.sha256, "already_kept", None))
        if progress is not None:
            progress.item(source.role, "already_kept", sha256=source.sha256)
    _sources_apart(request, [item.role for item in items])
    try:
        for item in items:
            (result,) = acquire(root, [item], job_id=request.job_id, policy=None,
                                progress=progress)
            if not result.kept and result.sha256 not in (None, item.expect_sha256):
                filename = next(source.filename for source in manifest.sources
                                if source.role == item.role)
                kept = sum(1 for entry in out if entry[2] == "added")
                raise _import_refused(
                    f"{_SOURCES}/{filename} does not match the package: its checksum (SHA-256) "
                    "differs. " + (f"Added before it stopped: {kept} source "
                                   f"file{'' if kept == 1 else 's'}." if kept else
                                   "No source file was added."), "differs", "checking")
            out.append((result.role, str(item.expect_sha256),
                        "added" if result.kept else "not_kept",
                        None if result.kept else result.reason))
    finally:
        if items:
            try:
                # Each acquisition removes its own staging; its parent goes too
                # when no other job's staging is in it.
                (root / source_store.INCOMING).rmdir()
            except OSError:
                pass
    out.sort(key=lambda entry: SOURCE_ROLES.index(entry[0]))
    return out


#: The record's checkpoint words the bytes must say (I.3.2), each with the
#: word a refusal names it by, the parent first.
_WORD_FIELDS = (("parent", ("parent_run", "parent_sha256")), ("stage", ("stage",)),
                ("task", ("task",)), ("operation", ("operation",)), ("family", ("family_id",)))


def _junction_run(manifest: Manifest) -> Optional[Tuple[str, str]]:
    """The carried run that joins the package's lineage, by the record's
    words (I.1.5, check 4: the one whose checkpoints name a parent the
    package does not carry), or None without a lineage."""
    if not manifest.lineage:
        return None
    files = {(run.name, entry.sha256) for run in manifest.runs for entry in run.checkpoints}
    for run in manifest.runs:
        if any(entry.parent_run is not None
               and (entry.parent_run, entry.parent_sha256) not in files
               for entry in run.checkpoints):
            return run.layout, run.name
    return None


def _checked_words(manifest: Manifest, run: RunEntry, fact: _Facts) -> None:
    """**The record's words against the bytes** (I.3.2), for one checkpoint
    read here: with a lineage, the run that joins it (`_junction_run`) must
    name, by its bytes, ``lineage[-1]``'s run and one of its digests as its
    parent (the one link of the uncarried lineage confirmed by bytes read
    here, I.4); then its stage, task, operation, family and parent must be
    the ones the record lists for that file, which the import record's
    lineage is written from (`import_lineage`).

    Raises:
        TransferRefused: reason ``run``, naming the run, and the file and the
            word that differs.
    """
    said = fact.entry
    if said.parent_run is not None and _junction_run(manifest) == (run.layout, run.name):
        parent = manifest.lineage[-1]
        if said.parent_run != parent.run or said.parent_sha256 not in {
                sha256 for _file, sha256 in parent.checkpoints}:
            short = f" ({said.parent_sha256[:12]})" if said.parent_sha256 else ""
            raise _import_refused(f"the run {run.name} names its parent {said.parent_run}{short}, "
                                  "which the package's lineage does not hold.", "run", "models")
    listed = next(entry for entry in run.checkpoints if entry.file == said.file)
    for word, fields in _WORD_FIELDS:
        if any(getattr(said, field) != getattr(listed, field) for field in fields):
            raise _import_refused(f"the run {run.name} holds {said.file}, whose {word} is not the "
                                  "one its package record lists.", "run", "models")


def _import_runs(manifest: Manifest, runs: Sequence[RunEntry], package: Path, into: Path,
                 within: Path, current: Mapping[str, str], device: Optional[int],
                 progress: Any, compared_with: str = "the package's workspace", *,
                 here: Sequence[RunEntry] = (), workspace: Optional[Path] = None) -> None:
    """Step 3 for `runs`: each run's files copied off the drive into
    ``<into>/<layout>/<run>/`` against their digests, each checkpoint read
    by the consumers' readers against its copy's digest (`_read_model`), its
    words held to its bytes (`_checked_words`), the run's files agreeing
    with one another (`_run_problem`); logs are copied and never parsed. The
    runs already `here` (in `workspace`, the same names and digests) are
    not copied: each of their checkpoints is read here, against the listed
    digest, for its words alone (`_checked_words`; I.3.2: the import record's
    lineage hangs on them). Every run is checked before anything is
    published."""
    members = [member for run in runs for member in _members(manifest, _run_prefix(run))]
    counter = _Counter(progress, sum(member.size for member in members) + sum(
        member.size for run in here
        for member in _members(manifest, f"{_run_prefix(run)}{RUN_CHECKPOINTS_DIRNAME}/")))
    _stage(progress, "models", total=counter.total, unit="bytes")
    held = {member.path: member.sha256 for member in manifest.members
            if member.path.startswith(f"{RUNS_DIRNAME}/") and member.path.endswith(".pt")}
    for run in runs:
        facts: List[_Facts] = []
        for member in _members(manifest, _run_prefix(run)):
            rest = member.path[len(_run_prefix(run)):]
            target = into / run.layout / run.name / rest
            digest = _copy_in(member, package, target, device, counter, "models")
            directory, name = rest.split("/", 1)
            if directory != RUN_CHECKPOINTS_DIRNAME:
                continue
            try:
                _sha, fact = _read_model(target, name, run.name, run.layout, within, current,
                                         compared_with, expected_sha256=digest)
            except ValueError as exc:
                raise _import_refused(f"the run {run.name} {exc}.", "run", "models") from None
            _checked_words(manifest, run, fact)
            facts.append(fact)
        problem = _run_problem(run.layout, run.name, facts, held)
        if problem is not None:
            raise _import_refused(f"the run {run.name} does not agree with itself: {problem}.",
                                  "run", "models")
    for run in here:
        for member in _members(manifest, f"{_run_prefix(run)}{RUN_CHECKPOINTS_DIRNAME}/"):
            name = posixpath.basename(member.path)
            try:
                _sha, fact = _read_model(Path(str(workspace)) / member.path, name, run.name,
                                         run.layout, Path(str(workspace)), None, compared_with,
                                         expected_sha256=member.sha256)
            except ValueError as exc:
                raise _import_refused(f"the run {run.name} here {exc}.", "run",
                                      "models") from None
            _checked_words(manifest, run, fact)
            counter(member.size)


class _Results:
    """**An import's test results, from their staging to their commit**
    (I.3.1 steps 4 and 7), made by `_import_results` only: `module` is
    `src.evaluation.package_results`, which no other function of the import
    imports; `staging` is the job's own ``<registry>/.incoming/<job_id>``
    (`package_results.owned_staging`), None when no registry takes them,
    `why` saying why (none given: `package_results.NO_REGISTRY`; one that
    cannot be used: `REGISTRY_UNUSABLE`, with its refusal)."""

    def __init__(self, module: Any, request: ImportRequest, package: Path, manifest: Manifest,
                 progress: Any, staging: Optional[Path], why: Optional[str]) -> None:
        self.module, self.request, self.package = module, request, package
        self.manifest, self.progress = manifest, progress
        self.staging, self.why = staging, why
        self.staged: Any = None

    @property
    def adds(self) -> bool:
        """Whether a run of the test results is to be added (a commit to hold)."""
        return self.staged is not None and "to_add" in self.staged.runs.values()

    def stage(self, bound: Mapping[str, str], dataset_record_sha256: str,
              checkpoints: Collection[str]) -> None:
        """Step 4, stage ``results`` in bytes: every test result the record
        carries copied into the staging and checked there by the registry's
        own readers, with the binding of the workspace it goes into (`bound`,
        `dataset_record_sha256`) and the checkpoints this import adds or
        finds here (`package_results.stage`): a check's refusal fails the
        import, nothing added. Nothing without a staging.

        Only a registry that refuses since its staging was made
        (`RegistryRefused`) leaves the results not added (▲, I.3.5); every
        other refusal fails the import (review Q3-R2, 2026-12-02: any
        ``ValueError`` read as an unusable registry, and only the clauses'
        order kept a member's copy that differs from reading so).

        Raises:
            TransferRefused: reason ``results`` (a check's words, I.3.7),
                ``differs`` or ``unreadable`` (a member's copy),
                ``drive_gone`` or ``no_space``.
            ValueError: a refusal the words do not name, nothing added.
        """
        if self.staging is None:
            return
        package, device = self.package, self.request.device
        counter = _Counter(self.progress, sum(
            member.size for member in self.manifest.members
            if member.path.startswith(f"{_RESULTS}/")))
        _stage(self.progress, "results", total=counter.total, unit="bytes")
        try:
            self.staged = self.module.stage(
                self.manifest, package, self.staging, Path(str(self.request.registry)),
                bound=bound, dataset_record_sha256=dataset_record_sha256,
                checkpoints=checkpoints, device_ok=lambda: _same_device(package.parent, device),
                advance=counter)
        except self.module.ResultsRefused as exc:
            raise _import_refused(exc.words, "results", "results") from None
        except PackageRefused as exc:
            if exc.state == "differs":
                raise _import_refused(f"{exc.words}.", "differs", "results") from None
            raise _import_refused(f"the package is not readable: {exc.words}.", "unreadable",
                                  "results") from None
        except self.module.RegistryRefused as exc:
            # The registry refused since its staging was made: an intact
            # result this server cannot keep is not added (I.3.5).
            self.staging, self.why = None, f"{REGISTRY_UNUSABLE} ({_said(exc)})"
        except OSError as exc:
            if exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)):
                raise _import_refused("the results registry's disk filled while the test "
                                      "results were copied.", "no_space", "results") from None
            if exc.errno in (errno.EIO, errno.ENOENT, errno.ENODEV, errno.ENXIO) or \
                    not _same_device(package.parent, device):
                raise _import_refused("the drive could not be read. Plug it in and import "
                                      "again.", "drive_gone", "results") from None
            raise

    def commit(self, files: Mapping[str, Path]) -> Tuple[Tuple[str, str, str, Optional[str]], ...]:
        """Step 7, after ``published``: the staged results committed
        (`package_results.commit`, given this server's file of each
        checkpoint by digest, `files`), each data version said as an item
        ``results:<label>`` with its counts; without a staging, every result
        not added, said as one item ``results``. Returns a row per result,
        ``(label, run_id, state, why)``. Nothing here fails the import."""
        reports = self.manifest.results.reports if self.manifest.results is not None else ()
        if self.staged is None:
            rows = tuple((r.label, r.run_id, "not_added", self.why) for r in reports)
            _item(self.progress, "results", "not_added", self.why,
                  counts={"not_added": len(rows)})
            return rows
        try:
            rows = self.module.commit(self.staged, Path(str(self.request.registry)),
                                      self.manifest, package=self.package.name, files=files)
        except (ValueError, OSError) as exc:
            why = _registry_why(exc, system_refusals.WRITE, "the test results could not be "
                                "written to it", self.request.registry)
            rows = tuple((r.label, r.run_id, "not_added", why) for r in reports)
        by_label: Dict[str, List[Tuple[str, str, str, Optional[str]]]] = {}
        for row in rows:
            by_label.setdefault(row[0], []).append(row)
        for label, its in by_label.items():
            counts = {state: sum(1 for row in its if row[2] == state)
                      for state in ("added", "already_here", "not_added")}
            counts["not_registered"] = sum(1 for row in its
                                           if row[3] and "kept, not registered" in row[3])
            level = ("added" if counts["added"] else
                     "already_here" if counts["already_here"] else "not_added")
            whys = sorted({row[3] for row in its if row[3]})
            _item(self.progress, f"results:{label}", level, "; ".join(whys) or None,
                  counts=counts)
        return rows


@contextmanager
def _import_results(request: ImportRequest, package: Path, manifest: Manifest,
                    progress: Any) -> Iterator[_Results]:
    """**The import's test results** (I.3.1, I.3.5), entered only when the
    record holds results, around steps 4 to 7 (around `write_and_publish`
    for a new workspace): with a registry, the job's own staging in it
    (`package_results.owned_staging`), removed on every way out with its
    ``.incoming`` when empty, as a runner job's owned path is; without one,
    or with one whose staging cannot be made (refused, read-only), nothing
    under it is touched and the results are not added (▲), the import going
    on. **The one place the import imports evaluation data's module** (I.7.2
    item 4).

    Raises:
        TransferRefused: this job's staging is in the registry already.
    """
    from src.evaluation import package_results

    if request.registry is None:
        yield _Results(package_results, request, package, manifest, progress, None,
                       package_results.NO_REGISTRY)
        return
    with ExitStack() as stack:
        try:
            staging: Optional[Path] = stack.enter_context(
                package_results.owned_staging(Path(request.registry), request.job_id))
            why = None
        except FileExistsError:
            raise _import_refused("this job's staging is in the results registry already.",
                                  "usage", "reading") from None
        except (ValueError, OSError) as exc:
            staging, why = None, _registry_why(exc, system_refusals.CREATE, "this job's folder "
                                               "in it could not be made", request.registry)
        yield _Results(package_results, request, package, manifest, progress, staging, why)


def run_here(workspace: Path, run: RunEntry, manifest: Manifest) -> str:
    """Whether a run of the package is here already: ``absent``,
    ``already_here`` (the workspace's run of that name holds the same
    checkpoint names and digests, by this server's own reads) or
    ``conflict``. The one judgement: the import and the service's preview of
    it (`src.api.services.packages.preview_import`) both make it."""
    run_dir = workspace / RUNS_DIRNAME / run.layout / run.name
    if not os.path.lexists(run_dir):
        return "absent"
    listed = read_run_checkpoints(workspace, run.layout, run=run.name, within=workspace)
    here = {(Path(entry.path).name, entry.sha256) for entry in listed
            if entry.path != entry.run_dir}
    if any(entry.problem is not None for entry in listed):
        return "conflict"
    ours = {(posixpath.basename(member.path), member.sha256)
            for member in _members(manifest, f"{_run_prefix(run)}{RUN_CHECKPOINTS_DIRNAME}/")}
    return "already_here" if here == ours else "conflict"


def _import_record(request: ImportRequest, package: Path, manifest: Manifest, *,
                   created: bool, fixture: str, runs: Sequence[Tuple[str, str, str]],
                   sources: Sequence[Tuple[str, str, str, Optional[str]]]) -> bytes:
    """The import record's bytes (§C.6, `encode_import_record`)."""
    return encode_import_record({
        "job_id": request.job_id, "imported_at": _now(),
        "package": {"name": package.name, "manifest_sha256": manifest.sha256,
                    "created_at": manifest.created_at, "revision": manifest.revision},
        "workspace": "new" if created else "reused", "fixture": fixture,
        "runs": [{"layout": layout, "name": name, "state": state}
                 for layout, name, state in runs if state in ("added", "already_here")],
        # The format's three states (SPEC §C.6): a source kept here whose read the
        # system refused (``not_added``, `_import_sources`) is one this import did not keep.
        "sources": [{"role": role, "sha256": sha256,
                     "state": "not_kept" if state == "not_added" else state}
                    for role, sha256, state, _why in sources],
        "lineage": import_lineage(manifest)})


def _check_import_record(request: ImportRequest, package: Path, manifest: Manifest) -> None:
    """Stage ``reading``: the import record this job may write, encoded once
    before anything is acquired or copied, with every run and source of the
    package in the longest state each can take (the record written at the
    end holds the same values, or fewer runs, in states no longer). So a
    value the record cannot hold (a package folder's name of more than 200
    characters, which a drive allows) is a refusal in words, and nothing is
    kept: encoded only at the end, its `ValueError` came after the source
    files were kept (review P3-R4, 2026-12-01).

    Raises:
        TransferRefused: the record would not read back.
    """
    try:
        _import_record(request, package, manifest, created=False, fixture="already_here",
                       runs=[(run.layout, run.name, "already_here") for run in manifest.runs],
                       sources=[(source.role, source.sha256, "already_kept", None)
                                for source in manifest.sources])
    except ValueError as exc:
        raise _import_refused(f"the record of this import cannot be written ({_said(exc)}).",
                              "usage", "reading") from None


def _item(progress: Any, key: str, state: str, reason: Optional[str] = None, *,
          counts: Optional[Mapping[str, int]] = None) -> None:
    if progress is None:
        return
    if counts is None:
        progress.item(key, state, reason=reason)
    else:
        progress.item(key, state, reason=reason, counts=counts)


def _checkpoint_files(workspace: Path, manifest: Manifest,
                      runs: Collection[Tuple[str, str]]) -> Dict[str, Path]:
    """This server's file of each checkpoint of the package's `runs` (``(layout,
    run)``) in `workspace`, by its digest: where a test result it carries is
    registered (`package_results.commit`)."""
    return {entry.sha256: workspace / RUNS_DIRNAME / run.layout / run.name /
            RUN_CHECKPOINTS_DIRNAME / entry.file
            for run in manifest.runs if (run.layout, run.name) in runs
            for entry in run.checkpoints}


def _new_workspace(request: ImportRequest, package: Path, manifest: Manifest,
                   progress: Any, results: Optional[_Results]) -> ImportResult:
    """A new workspace: everything copied and checked in
    ``<root>/.build-<job_id>`` (steps 2 and 3), the test results staged and
    checked (step 4), the source files added (step 5, once nothing of the
    package is refused), the workspace published whole by
    `write_and_publish`, then the test results committed (step 7)."""
    root = Path(request.workspaces_root)
    name = str(request.name)
    workspace_members = _members(manifest, f"{_WORKSPACE}/")
    run_members = _members(manifest, f"{RUNS_DIRNAME}/")
    fixture_state = "added" if manifest.gene_fixture else "none"
    states = tuple((run.layout, run.name, "added") for run in manifest.runs)
    sources: List[Tuple[str, str, str, Optional[str]]] = []

    def write(staging: Path) -> None:
        staging = staging.resolve()
        counter = _Counter(progress, sum(member.size for member in workspace_members))
        _stage(progress, "workspace", total=counter.total, unit="bytes")
        for member in workspace_members:
            _copy_in(member, package, staging / member.path[len(_WORKSPACE) + 1:],
                     request.device, counter, "workspace")
        try:
            read_split_manifest(staging, expected_sha256=manifest.fingerprint)
            bound, _cohorts, digests, record = verify_workspace(staging)
            fixture = (read_gene_fixture(staging, manifest_sha256=manifest.fingerprint)
                       if manifest.gene_fixture else None)
        except Exception as exc:  # noqa: BLE001 - the readers' refusals, whatever their type
            raise _checks_refused(exc, staging, "the package's workspace", "workspace",
                                  "workspace", _import_refused) from None
        _check_sources_named(manifest, record)
        built = read_workspace_build(staging, manifest.fingerprint)
        logger.info("The package's build record is %s.", built.state)
        current = workspace_roles(bound, digests, manifest.fingerprint, fixture)
        _import_runs(manifest, manifest.runs, package, staging / RUNS_DIRNAME, staging, current,
                     request.device, progress)
        if results is not None:
            results.stage(bound, record.identity.sha256,
                          {entry.sha256 for run in manifest.runs for entry in run.checkpoints})
        sources.extend(_import_sources(manifest, package, request, progress))
        publish_bytes(staging / f"{IMPORT_RECORD_PREFIX}{request.job_id}.json",
                      _import_record(request, package, manifest, created=True,
                                     fixture=fixture_state, runs=states, sources=sources),
                      replace=False)

    try:
        write_and_publish(root / name, write, staging_name=f".build-{request.job_id}",
                          progress=progress,
                          need_bytes=sum(m.size for m in workspace_members + run_members))
    except BuildRefused as exc:
        if exc.reason == "name_taken":
            raise _import_refused(f"a workspace named {name} appeared meanwhile. Nothing was "
                                  "replaced.", "name_taken", "workspace") from None
        if exc.reason == "no_space":
            raise _import_refused(_said(exc), "no_space", "workspace") from None
        if exc.reason == "kept_apart":
            # The write rule's words whole: they name both folders and the fix.
            raise _import_refused(" ".join(str(exc).split()), "kept_apart",
                                  "workspace") from None
        raise
    _item(progress, "workspace", "added")
    if manifest.gene_fixture:
        _item(progress, "fixture", "added")
    for layout, run, state in states:
        _item(progress, f"run:{layout}/{run}", state)
    rows = results.commit(_checkpoint_files(root / name, manifest, {
        (layout, run) for layout, run, _state in states})) if results is not None else ()
    return ImportResult(workspace=name, created=True, fixture=fixture_state, runs=states,
                        sources=tuple((role, state, why) for role, _s, state, why in sources),
                        results=rows)


def _reused_workspace(request: ImportRequest, package: Path, manifest: Manifest,
                      progress: Any, results: Optional[_Results]) -> ImportResult:
    """A workspace already here with the same dataset: checked as it is (its
    files against the package's, its dataset record against the package's
    sources), a missing fixture and the new runs staged and checked in
    ``<ws>/.incoming/<job_id>`` and the runs already here read for their
    words (steps 2 and 3), the test results staged and checked (step 4), the
    source files added (step 5, once nothing of the package is refused),
    then the rest published into it under the held SIGINT: the fixture, each
    run, the import record; then the test results committed (step 7), the
    SIGINT held for them too when they are the only thing added.

    **The commit is one unit**, as `write_and_publish`'s one rename is: from
    the last parent check before the first publish to the stage `PUBLISHED`
    nothing checks the parent (no progress item is said in between) and a
    SIGINT stays held, so a service that dies or a cancel that lands
    meanwhile never splits the publishes from one another, from the import
    record or from `PUBLISHED`; each item is said after it (review P3-R1,
    2026-12-01: an item said after each run's publish checked the parent).

    **A fixture here is the package's only by its three digests** (C.2): one
    that differs, or that cannot be read here, is neither written nor said to
    be here (``none``); a gene or patients-like-me run is then refused by its
    fixture roles, by name (review P3-R3).

    **The write rule first** (2026-12-16; `_write_apart`): the workspace is
    written into only where Settings would allow the workspaces folder, checked
    before it is read. *(Fix round 2, F9:)* then each place it is written at,
    before the staging is made: the staging ``<ws>/.incoming/<job_id>``, the
    fixture's folder when one is added, and each added run's place
    ``<ws>/runs/<layout>/<run>``, so a folder mounted whole at ``<ws>/runs`` is
    seen there, where the workspace alone was judged and the import left a
    layout folder in it."""
    root = Path(request.workspaces_root)
    into = str(request.into)
    workspace = root / into
    _stage(progress, "workspace")
    _write_apart(KEY_WORKSPACES_ROOT, workspace, "The workspace", "workspace", _import_refused)
    info = _lstat(workspace)
    if info is None or stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode) \
            or workspace.resolve().parent != root.resolve():
        raise _import_refused(f"the workspace {into} is not a folder in the workspaces folder.",
                              "workspace", "workspace")
    workspace = workspace.resolve()
    try:
        bound, _cohorts, digests, record = verify_workspace(workspace)
    except Exception as exc:  # noqa: BLE001 - the readers' refusals, whatever their type
        raise _checks_refused(exc, workspace, f"the workspace {into} here", "workspace",
                              "workspace", _import_refused) from None
    if digests.get(MANIFEST_FILENAME) != manifest.fingerprint:
        raise _import_refused(f"the workspace {into} here holds another dataset.", "workspace",
                              "workspace")
    _check_bound_files(manifest, digests)
    _check_sources_named(manifest, record)
    states: Dict[Tuple[str, str], str] = {}
    for run in manifest.runs:
        here = run_here(workspace, run, manifest)
        if here == "conflict":
            raise _import_refused(f"another run of this name is here: {run.name}. Nothing is "
                                  "replaced.", "run_conflict", "workspace")
        states[(run.layout, run.name)] = "already_here" if here == "already_here" else "added"
    adding = [run for run in manifest.runs if states[(run.layout, run.name)] == "added"]
    fixture_members = _members(manifest, f"{_WORKSPACE}/{FIXTURE_DIR.parent.as_posix()}/")
    has_fixture = os.path.lexists(fixture_dir(workspace))
    add_fixture = manifest.gene_fixture and not has_fixture
    fixture_state = "added" if add_fixture else "none"
    need = sum(member.size for run in adding for member in _members(manifest, _run_prefix(run)))
    need += sum(member.size for member in fixture_members) if add_fixture else 0
    try:
        free: Optional[int] = shutil.disk_usage(workspace).free
    except OSError:
        free = None
    if free is not None and free < need + MIN_FREE_BYTES:
        raise _import_refused(f"the disk holding the workspaces folder has {size_words(free)} "
                              f"free, and the import needs {size_words(need + MIN_FREE_BYTES)} "
                              "there.", "no_space", "workspace")
    incoming = workspace / source_store.INCOMING
    staging = incoming / request.job_id
    places = [("The import's staging", staging)]
    if add_fixture:
        places.append(("The gene fixture", fixture_dir(workspace)))
    places += [("The run", workspace / RUNS_DIRNAME / run.layout / run.name) for run in adding]
    for what, place in places:
        _write_apart(KEY_WORKSPACES_ROOT, place, what, "workspace", _import_refused)
    incoming.mkdir(exist_ok=True)
    staging.mkdir()
    release: Optional[Callable[[], None]] = None
    committed = False
    why_not: Dict[Tuple[str, str], Optional[str]] = {}
    try:
        fixture = None
        if add_fixture:
            counter = _Counter(progress, sum(member.size for member in fixture_members))
            for member in fixture_members:
                _copy_in(member, package,
                         staging / "fixture" / member.path[len(_WORKSPACE) + 1:],
                         request.device, counter, "workspace")
            try:
                fixture = read_gene_fixture(staging / "fixture",
                                            manifest_sha256=manifest.fingerprint)
            except OSError as exc:
                # Its read the system refused, by its class (N3 fix round 5, the sweep): it had
                # been said "does not pass its own checks: <the system's text>".
                raise refused_by_system(exc, "the package's gene fixture could not be read "
                                        "on this server", system_refusals.READ, "workspace",
                                        staging / "fixture") from None
            except TaskFixtureError as exc:
                raise _import_refused(f"the package's gene fixture does not pass its own "
                                      f"checks: {_said(exc)}", "workspace",
                                      "workspace") from None
        elif has_fixture:
            try:
                fixture = read_gene_fixture(workspace, manifest_sha256=manifest.fingerprint)
            except (TaskFixtureError, OSError) as exc:
                # A gene or patients-like-me run is then refused by its
                # fixture roles, by name; no other run reads the fixture.
                logger.warning("The gene fixture of %s cannot be read: %s", into, _said(exc))
            listed = {posixpath.basename(member.path): member.sha256 for member in
                      _members(manifest, f"{_WORKSPACE}/{FIXTURE_DIR.as_posix()}/")}
            if manifest.gene_fixture and fixture is not None \
                    and fixture_files(fixture) == listed:
                fixture_state = "already_here"
        current = workspace_roles(bound, digests, manifest.fingerprint, fixture)
        _import_runs(manifest, adding, package, staging, staging, current, request.device,
                     progress, compared_with=f"the workspace {into} here",
                     here=[run for run in manifest.runs
                           if states[(run.layout, run.name)] == "already_here"],
                     workspace=workspace)
        if results is not None:
            results.stage(bound, record.identity.sha256,
                          {entry.sha256 for run in manifest.runs for entry in run.checkpoints})
        sources = _import_sources(manifest, package, request, progress)
        if adding or add_fixture or (results is not None and results.adds):
            _stage(progress, "publishing")
            release = hold_cancel(progress)
            if progress is not None:
                # The last parent check: from here to `PUBLISHED` the commit
                # is one unit (docstring), and nothing below reports progress.
                progress.check_parent()
            if add_fixture:
                fixture_dir(workspace).parent.mkdir(parents=True, exist_ok=True)
                try:
                    publish_directory(staging / "fixture" / FIXTURE_DIR, fixture_dir(workspace))
                except FileExistsError:
                    raise _import_refused(f"a gene fixture appeared in {into} meanwhile. "
                                          "Nothing was replaced.", "name_taken",
                                          "publishing") from None
                committed = True
            for run in adding:
                state, why = _publish_run(workspace, staging / run.layout / run.name, run,
                                          manifest)
                committed = committed or state == "added"
                states[(run.layout, run.name)] = state
                why_not[(run.layout, run.name)] = why
            if committed:
                publish_bytes(workspace / f"{IMPORT_RECORD_PREFIX}{request.job_id}.json",
                              _import_record(request, package, manifest, created=False,
                                             fixture=fixture_state,
                                             runs=_listed(states), sources=sources),
                              replace=False)
            elif not (results is not None and results.adds
                      and "already_here" in states.values()):
                # Nothing was published (each run's place taken meanwhile), and no test
                # result will be (none of their models is here): the commit did not
                # happen, so the hold is given back and a SIGINT held since the last
                # check is a cancel (`hold_cancel`'s release). *The integration's review,
                # P1 (2026-12-02): it was released only on an error, so such a child kept
                # SIGINT held to its end and a cancel in that moment ended as published.*
                undo, release = release, None
                if undo is not None:
                    undo()
    except BaseException:
        # Before the first publish, a SIGINT held since the last check is a
        # cancel; after it, the commit is this job's end and stays held.
        if release is not None and not committed:
            release()
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        try:
            incoming.rmdir()
        except OSError:
            pass
    _published(progress)
    _item(progress, "workspace", "already_here")
    if fixture_state != "none":
        _item(progress, "fixture", fixture_state)
    for (layout, run), state in states.items():
        _item(progress, f"run:{layout}/{run}", state, why_not.get((layout, run)))
    rows = results.commit(_checkpoint_files(workspace, manifest, {
        key for key, state in states.items() if state in ("added", "already_here")})) \
        if results is not None else ()
    return ImportResult(workspace=into, created=False, fixture=fixture_state,
                        runs=_listed(states),
                        sources=tuple((role, state, why) for role, _s, state, why in sources),
                        results=rows)


def _listed(states: Mapping[Tuple[str, str], str]) -> Tuple[Tuple[str, str, str], ...]:
    return tuple((layout, run, state) for (layout, run), state in states.items())


def _publish_run(workspace: Path, staged: Path, run: RunEntry,
                 manifest: Manifest) -> Tuple[str, Optional[str]]:
    """One checked run renamed into the workspace without replacing anything
    (``added``): its layout folder made, and the run's place judged inside
    the workspace before and after (`run_dir_outside`); a run of its name that
    appeared meanwhile is compared again (``already_here`` when it is this
    one, else ``not_added``), as is a rename that failed."""
    target = workspace / RUNS_DIRNAME / run.layout / run.name
    if run_dir_outside(target, workspace) is not None:
        return "not_added", "its place lies outside the workspace"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if run_dir_outside(target, workspace) is not None:
            return "not_added", "its place lies outside the workspace"
        publish_directory(staged, target)
    except FileExistsError:
        if run_here(workspace, run, manifest) == "already_here":
            return "already_here", None
        return "not_added", "another run of this name appeared meanwhile"
    except OSError as exc:
        # By its class and its step, never its text (N3 fix round 5; the cross-layer step's
        # F2), the exception logged here once, marked as said (K01 part 2 close-out, ID2-1,
        # 2026-12-21: the run's item says it by its class).
        said, step = system_refusals.refused_words(exc, "place")
        logger.warning("The run %s could not be placed at %s (%s).", run.name, target, said,
                       exc_info=(type(exc), exc, exc.__traceback__),
                       extra={system_refusals.SAID: True})
        return "not_added", f"it could not be placed ({said}); {step}"
    return "added", None


def import_package(request: ImportRequest, *, progress: Optional[Any]) -> ImportResult:
    """**Read the package `request` names into this server** (the module
    docstring's five steps; §C.3).

    Returns:
        What was added or found here already.

    Raises:
        TransferRefused: the package, a member's bytes, its workspace, a run
            or its test results are refused; nothing of the workspace, its
            runs or its test results is published, and the source files
            acquired before a received file whose bytes were not the
            record's stay (said in its words).
        OSError: a failure the words do not name, after the same cleanup (the
            command says it by its class, `unnamed_refusal`).
        BaseException: a cancel (`KeyboardInterrupt`) or an orphaned job
            (`JobOrphaned`): the job's staging is removed, and what was
            committed before stays.
    """
    if (request.name is None) == (request.into is None):
        raise _import_refused("an import goes into a new workspace or one already here, and "
                              "names one of them.", "usage", "reading")
    root = Path(request.workspaces_root)
    if not root.is_absolute() or not root.is_dir():
        raise _import_refused("the workspaces folder is not a folder here.", "usage", "reading")
    if request.name is not None:
        from src.evaluation.cohort import SPLIT_NAME

        if not SPLIT_NAME.fullmatch(request.name):
            raise _import_refused("the workspace's name is not one a workspace takes.", "usage",
                                  "reading")
        if os.path.lexists(root / request.name):
            raise _import_refused(f"a workspace named {request.name} is here already. Nothing "
                                  "was replaced.", "name_taken", "reading")
    _stage(progress, "reading")
    package, manifest = _read_package(request)
    _check_import_record(request, package, manifest)
    _check_members(manifest, package, request.device, progress)
    # The source places before either workspace step writes (probe 3, F13); step 5
    # compares the places it then writes again.
    _sources_apart(request, _sources_to_add(manifest, request))
    into = _new_workspace if request.name is not None else _reused_workspace
    if manifest.results is None:
        return into(request, package, manifest, progress, None)
    with _import_results(request, package, manifest, progress) as results:
        return into(request, package, manifest, progress, results)
