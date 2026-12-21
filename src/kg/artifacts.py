"""
What a built workspace holds, named once.
=========================================
`KnowledgeGraph.save_json` writes one file and `export_graph_data` writes three
more. Those four are one production event from one in-memory graph, and three
places need to agree on their names: the writer that produces them, the manifest
builder that binds their digests, and every consumer that verifies them.

The map lived in `src/evaluation/cohort.py`, which put a fact about
`src.kg`'s own output above `src.kg` in the layer order — so `sample_generator`
importing it broke the layered-architecture contract. It belongs here, at the
layer that writes the files, and the verifier above imports it.

No torch, so a consumer that needs these does not pull in the graph machinery to
get them — which is what lets `src.inference` verify a workspace without reaching
above its own layer.

Module: src/kg/artifacts.py
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple

from src.config import system_refusals
from src.config.plain_data import plain_data_problem
from src.utils.fingerprint import ReadIdentity

logger = logging.getLogger(__name__)

#: Manifest role → filename, for the artifacts a graph consumer reads.
#:
#: `kg.json` is the serialised graph; the other three are the PyG export a model
#: actually loads. Binding only the first left the tensors bound to nothing, and
#: `graph_fingerprint` does not close that — it is structural, so a same-shaped
#: `node_features.pt` from another workspace shares it.
GRAPH_ARTIFACTS: Dict[str, str] = {
    "kg": "kg.json",
    "node_features": "node_features.pt",
    "edge_indices": "edge_indices.pt",
    "num_nodes": "num_nodes.json",
}

#: The three files of the PyG export a model loads. Training and measurement parse
#: only these; on the read forms (contract M2.1: training since S8, measurement
#: since S7) they identify `kg.json` with `check_unparsed_kg_json` (decision 1).
#: Serving parses these and `kg.json`; the SP producer parses `kg.json` alone.
GRAPH_TENSOR_ROLES: Tuple[str, ...] = ("node_features", "edge_indices", "num_nodes")

#: The file the generator writes to record how a workspace was cut.
MANIFEST_FILENAME = "split_manifest.json"

#: The manifest's key for the digest of `kg.provenance.json`, the dataset record
#: (contract M3b): required at write (`generate_training_samples`) and at read
#: (`verify_dataset_record`).
DATASET_RECORD_ROLE = "provenance"

#: Bumped when the manifest's shape changes in a way that makes an old file
#: unreadable under the new rules.
#:
#: v2 — the manifest binds the **exported graph artifacts** as well as `kg.json`
#: and the sample files. v1 bound only `kg.json` and the samples, so a workspace
#: built under it cannot show that the tensors a model consumes are this graph's
#: export. Bumped rather than extended in place, and refused rather than migrated:
#: the missing digests cannot be recovered after the fact, because only the writer
#: could have vouched for them.
#:
#: **Lives here rather than in `sample_generator`** so that this module — which
#: every graph consumer imports, down to the clinical inference pipeline — does
#: not have to reach up into the generator to know what schema it is reading.
SPLIT_MANIFEST_SCHEMA_VERSION = 3

_REBUILD = "Rebuild it with scripts/build_knowledge_graph.py --generate-samples."


class ManifestRead(NamedTuple):
    """A split manifest as parsed, and the identity of the bytes it was parsed from.

    A run reads its manifest once and compares every file's digest with this one
    reading (contract M2.1), so a file replaced between two reads shows up as a
    mismatch instead of being checked against a second, newer manifest.
    """

    manifest: Dict[str, Any]
    identity: ReadIdentity


class ArtifactRefused(ValueError):
    """A workspace artifact refused for what it holds: a manifest this revision cannot read,
    a file that is not the one it binds, a graph file that does not parse, a dataset record
    that is not verified (`DatasetChanged`, `DatasetRecordRefused`).

    **The readers' refusals by name** (the recheck of the LR2 roots lane, NEW-2): their words
    say what to put right, and a caller that shows a refusal keeps them, as the service's
    reload does (`src.inference.pipeline.BUILD_REFUSALS`). Any other `ValueError` is not
    one of them: a caller that pairs two readings wrongly, or a fault in the code, which
    the reload answers as unexpected, its text in the service log. A ``ValueError``, so
    every handler of the readers' refusals still catches it."""


class DatasetChanged(ArtifactRefused):
    """The workspace's `split_manifest.json` is not the one a caller was shown.

    Raised by `read_split_manifest` when it is given the fingerprint shown
    (``expected_sha256``) and its one read has other bytes, or finds no
    manifest. The message is the single wording of this refusal: the job
    runner's early check (`TrainingManager.dataset_refusal`) and the training
    process (`read_training_inputs`, `--expect-dataset-sha256`) both say it
    (review of 8242b47, P2-2, and the root-cause round's P22-S2). A
    ``ValueError``, so a handler of the reader's other refusals still catches it.
    """

    def __init__(self, expected: str, found: Optional[str]) -> None:
        now = (f"Its {MANIFEST_FILENAME} holds {found[:12]}... now" if found is not None
               else f"Its {MANIFEST_FILENAME} is gone")
        super().__init__(f"The dataset changed since it was shown; select it again. "
                         f"{now} (shown: {expected[:12]}...).")


def read_split_manifest(
    data_dir: Path, *, expected_sha256: Optional[str] = None
) -> ManifestRead:
    """Read `split_manifest.json` once, and refuse one this revision cannot read.

    The refusals are the ones each verifier made when it parsed the manifest
    itself: an absent manifest, a schema other than the current one, and a
    missing or malformed export recipe. A file that is not UTF-8 JSON, or not a
    JSON object, is refused naming the file; it used to surface as a bare
    decoding or attribute error. So is one holding a value that is not plain
    data (`src.config.plain_data`; review fix R12S-R3-N2, 2026-12-01).

    **`expected_sha256` compares before it decodes** (the dataset fingerprint a
    caller showed): the digest of this one read against it, before the bytes
    are decoded, parsed or schema-checked, so other bytes, valid or not, raise
    `DatasetChanged` and are never interpreted; an absent manifest raises the
    same, since the bytes shown are no longer there. As `read_report` and
    `read_samples_file` do.

    Decoded as UTF-8, as the generator writes it; the bytes are released before
    the text is parsed.
    """
    from src.utils.fingerprint import read_once

    manifest_path = data_dir / MANIFEST_FILENAME
    try:
        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)
        read = read_once(manifest_path)
    except FileNotFoundError:
        if expected_sha256 is not None:
            raise DatasetChanged(expected_sha256, None) from None
        raise ArtifactRefused(
            f"{data_dir} has no {MANIFEST_FILENAME}, so nothing records which "
            f"graph export its artifacts are. {_REBUILD}"
        ) from None
    identity = read.identity
    if expected_sha256 is not None and identity.sha256 != expected_sha256:
        del read
        raise DatasetChanged(expected_sha256, identity.sha256)
    # `RecursionError` is how `json` meets nesting deeper than the interpreter's
    # limit: a file this revision cannot read, refused like any other (M5-1).
    try:
        text = read.data.decode("utf-8")
        del read
        manifest = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise ArtifactRefused(f"{manifest_path} is not UTF-8 JSON ({exc}). {_REBUILD}") from exc
    # **What it holds is plain data** (`src.config.plain_data`, the one rule for
    # a value read from a file that an answer carries; review fix R12S-R3-N2,
    # 2026-12-01): every page and list that shows a workspace reads its manifest
    # here, and JSON's escapes let a hand edit leave a lone surrogate
    # (``"\ud800"``) that no answer can encode. One in ``allocation.seed`` made
    # the whole Datasets answer fail, one in ``artifacts.kg`` GET /workspaces
    # too. Checked first and alone, so the refusal names the place, never the
    # value. The generator writes nothing this refuses (`generate_training_samples`
    # holds its manifest to the same rule before writing).
    problem = plain_data_problem(manifest)
    if problem is not None:
        raise ArtifactRefused(
            f"{manifest_path} holds a value that is not plain data: {problem}. {_REBUILD}"
        )
    if not isinstance(manifest, dict):
        raise ArtifactRefused(
            f"{manifest_path} is not a JSON object, so it records nothing this "
            f"revision can read. {_REBUILD}"
        )
    require_manifest_schema(manifest, manifest_path)
    return ManifestRead(manifest, identity)


def _no_digest(manifest_path: Path, role: str, path: Path) -> ArtifactRefused:
    return ArtifactRefused(
        f"{manifest_path} records no digest for {role}, so nothing says {path} "
        "is this workspace's. A manifest that does not bind the graph its cohorts "
        "were cut from cannot say the tensors beside it are that graph's export. "
        "Rebuild the workspace."
    )


def _not_the_artifact(
    path: Path, role: str, manifest_path: Path, recorded: Any, observed: Any
) -> ArtifactRefused:
    return ArtifactRefused(
        f"{path} is not the {role} artifact {manifest_path} records "
        f"({str(recorded)[:12]}... vs {str(observed)[:12]}...). The graph export, "
        "the allocation and the samples are one production event; this file came "
        "from another."
    )


def manifest_section(
    manifest: Dict[str, Any], manifest_path: Path, *keys: str
) -> Dict[str, Any]:
    """A nested section of a manifest that must be a JSON object, or a refusal.

    An absent section reads as empty, so the check that needs a value in it
    refuses with its own message ("records no digest for ..."). A section that is
    there and is not an object is refused here, naming the manifest, instead of
    surfacing as an `AttributeError` that names nothing.
    """
    section: Any = manifest
    for depth, key in enumerate(keys):
        section = section.get(key, {})
        if not isinstance(section, dict):
            where = ".".join(keys[: depth + 1])
            raise ArtifactRefused(
                f"{manifest_path} records {where} as {type(section).__name__}, not "
                f"an object, so it binds nothing this revision can compare. {_REBUILD}"
            )
    return section


def _bound_graph_digests(manifest: ManifestRead) -> Dict[str, str]:
    """The digest the manifest records for each of the four graph roles."""
    manifest_path = manifest.identity.path
    artifacts = manifest_section(manifest.manifest, manifest_path, "artifacts")
    bound: Dict[str, str] = {}
    for role, filename in GRAPH_ARTIFACTS.items():
        recorded = artifacts.get(role)
        if recorded is None:
            raise _no_digest(manifest_path, role, manifest_path.parent / filename)
        bound[role] = recorded
    return bound


def verify_graph_reads(
    manifest: ManifestRead, reads: Mapping[str, ReadIdentity]
) -> Dict[str, str]:
    """The graph files a run read must be the export its one manifest reading binds.

    **A separate contract from the cohort one, and it applies to every graph
    consumer.** A supplied institutional cohort carries no allocation and is never
    subject to the generated splits' disjointness — but it is scored against
    ``node_features.pt`` and ``edge_indices.pt`` exactly like a generated one. Had
    graph binding lived inside the cohort check (`verify_cohort_reads`), generated
    validation would have been protected while supplied evaluation went on
    consuming a mixed workspace.

    ``graph_fingerprint`` does not substitute for this. It is structural — node
    types, counts, feature dimensions — so a same-shaped ``node_features.pt`` from
    another workspace shares it and passes.

    **Compares, and reads nothing** (contract M2.1). `reads` are the identities
    the readers returned with what they parsed (`read_graph_artifacts`, keyed by
    role), and `manifest` is the run's one reading of its manifest. A file
    replaced between the manifest read and its own read therefore shows up here
    as a mismatch, and the run refuses instead of mixing. Since S9 there is no
    path form beside it: no path form verifies the tensors, and `kg.json`, where
    a run does not parse it, is identified by `check_unparsed_kg_json`.

    **The dataset record is checked after this, not here** (contract M3b).
    Training, serving and measurement each call `verify_dataset_record` with
    the `kg` digest this returns, so the record is compared with the graph these
    reads were verified as. It is its own check because it answers its own
    question, what this graph was built from, and names its own states.

    **Every tensor role must have been read** (`GRAPH_TENSOR_ROLES`). An absent
    file has no identity, and is refused rather than skipped: the manifest binds
    all four files of one export. A role given with no identity (`None`) is
    refused the same way, whichever role it is. `kg` is compared when it is in
    `reads`; otherwise the caller must cover it itself, with
    `verify_graph_source_read` if it parses `kg.json` or `check_unparsed_kg_json`
    if it does not, because the `kg` digest returned here is the manifest's.

    Returns the manifest-bound digest of all four graph roles: the opening for
    M2.2's `kg` role and M2.4's comparison with a checkpoint.

    Raises:
        ArtifactRefused: naming the manifest, and the file when the refusal is
            about one.
        ValueError: `reads` names a role that is not a graph artifact, a
            caller's error, not a state of the workspace.
    """
    manifest_path = manifest.identity.path
    bound = _bound_graph_digests(manifest)
    unknown = sorted(set(reads) - set(GRAPH_ARTIFACTS))
    if unknown:
        files = [str(getattr(reads[role], "path", None)) for role in unknown]
        raise ValueError(
            f"{files} were read as {unknown}, which are not graph artifacts "
            f"{manifest_path} binds; its roles are {list(GRAPH_ARTIFACTS)}"
        )
    unread = [
        role for role in GRAPH_ARTIFACTS
        if (role in GRAPH_TENSOR_ROLES or role in reads) and reads.get(role) is None
    ]
    if unread:
        files = [str(manifest_path.parent / GRAPH_ARTIFACTS[role]) for role in unread]
        raise ArtifactRefused(
            f"{files} ({', '.join(unread)}) was not read, so nothing shows it is "
            f"the export {manifest_path} binds. The manifest binds all four files "
            "of one export; a workspace missing one is not that export."
        )
    for role in GRAPH_ARTIFACTS:
        if role not in reads:
            continue
        identity = reads[role]
        if identity.sha256 != bound[role]:
            raise _not_the_artifact(
                identity.path, role, manifest_path, bound[role], identity.sha256
            )
    return bound


def verify_graph_source_read(
    manifest: ManifestRead, graph: ReadIdentity, reads: Mapping[str, ReadIdentity]
) -> Dict[str, str]:
    """The graph object's source bytes must be the `kg.json` this manifest binds.

    **The composition, not the components.** `verify_graph_reads` proves the
    tensors are this workspace's, and two workspaces can each be internally
    consistent while a caller pairs one's `kg.json` with the other's tensors. The
    clinical path did exactly that: the API resolves ``SHEPHERD_KG_PATH`` and
    ``SHEPHERD_DATA_DIR`` independently. Embedding rows then come from one graph
    and the node-id mapping that interprets them from another, and same-shaped
    workspaces pass every structural check on the way.

    **Compared by digest rather than by path.** Requiring the graph's file to
    *be* ``data_dir/kg.json`` would break a deployment that mounts or copies it
    elsewhere; any location holding the bound bytes is the bound graph.

    For a consumer that parses `kg.json`. `graph` must be the identity
    `KnowledgeGraph.read_json` returned with the graph the caller uses: that
    pairing is the caller's to keep, by passing the `GraphRead` whole, and
    nothing here can see it. Given that, the comparison is of the bytes the graph
    was built from, at any path. Reads nothing.

    Raises:
        ArtifactRefused: naming the manifest, and the file when the refusal is
            about one.
    """
    bound = verify_graph_reads(manifest, reads)
    if graph.sha256 != bound["kg"]:
        raise ArtifactRefused(
            f"{graph.path} is not the graph {manifest.identity.path} binds "
            f"({graph.sha256[:12]}... vs {bound['kg'][:12]}...). Its embeddings "
            "would be computed from one graph's tensors and read through another "
            "graph's node identifiers, which no structural check can see. Point "
            "both at one workspace."
        )
    return bound


def check_unparsed_kg_json(data_dir: Path, manifest: ManifestRead) -> None:
    """Identify `kg.json` before a run that does not parse it (M2.1, decision 1).

    For training (since S8) and measurement (since S7):
    they compute from the tensors and never parse `kg.json`, and the role they
    record is the manifest-bound source graph (decision 2; measurement records it
    since S7, training from M2.2). This
    hashes the file and compares it with the run's one manifest reading, so a
    workspace whose `kg.json` is not the graph its manifest binds is refused.

    **Narrow on purpose.** It shows only that the file on disk matched at that
    moment: not that the run consumed it, and not that it will load at serving
    later. It never reads the manifest itself and returns nothing to record. A
    consumer that parses `kg.json` compares the identity of its own read instead
    (`verify_graph_source_read`); this is not a second verification API for it.
    It is the one read form that opens a file: `kg.json`, to hash it.

    Raises:
        ArtifactRefused: naming the file and the manifest.
    """
    from src.utils.fingerprint import file_sha256

    manifest_path = manifest.identity.path
    path = data_dir / GRAPH_ARTIFACTS["kg"]
    recorded = manifest_section(manifest.manifest, manifest_path, "artifacts").get("kg")
    if recorded is None:
        raise _no_digest(manifest_path, "kg", path)
    observed = file_sha256(path)
    if observed is None:
        raise ArtifactRefused(
            f"{path} is absent, so it cannot be the kg artifact {manifest_path} "
            "records. The manifest binds all four files of one export."
        )
    if observed != recorded:
        raise _not_the_artifact(path, "kg", manifest_path, recorded, observed)


#: The graph-export recipe a persisted schema-3 manifest must carry. The point
#: of schema 3 is that `node_features.pt` can be rebuilt, not merely recognised,
#: so a manifest that omits these is not a schema-3 workspace whatever its
#: version field says. Unknown keys beside them are welcome: additive
#: description that an old reader can ignore is not a schema change.
GRAPH_EXPORT_REQUIRED: Tuple[str, ...] = (
    "feature_dim",
    "feature_seed",
    "initialisation",
    "initialisation_version",
)


def validate_graph_export_recipe(recipe: Any) -> Dict[str, Any]:
    """The recipe's own rules, with no manifest and no file around it.

    **One rule, two boundaries.** The reader below re-frames these refusals with
    the path it was reading; the writer in `sample_generator` raises them as they
    are, before it has a path to name. Keeping the rules in one pure function is
    what stops the two from drifting into a state where the writer produces a
    recipe the reader rejects — an artifact guaranteed to be refused is a defect
    whichever side is "right".

    **Shape, never membership.** `initialisation` must name something; it is not
    checked against a list of names this revision knows how to execute. A future
    producer's well-formed, digest-bound artifact must stay readable here — the
    tool asked to *run* a recipe is where capability belongs, and a reader that
    refused unknown names would make every new initialisation a breaking change.

    Raises:
        ValueError: naming the field and what was wrong with it.
    """
    from src.kg.graph import validate_feature_dim, validate_feature_seed

    if not isinstance(recipe, dict) or not recipe:
        raise ValueError(
            "records no graph_export recipe, so its node_features.pt can be "
            "recognised and not rebuilt"
        )
    missing = [name for name in GRAPH_EXPORT_REQUIRED if name not in recipe]
    if missing:
        raise ValueError(
            f"graph_export is missing {missing}; a recipe without them cannot "
            "reproduce the export it describes"
        )

    try:
        validate_feature_dim(recipe["feature_dim"])
        validate_feature_seed(recipe["feature_seed"])
    except ValueError as exc:
        raise ValueError(f"graph_export is malformed: {exc}") from exc

    name = recipe["initialisation"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            "graph_export names no initialisation, so the recipe's numbers "
            f"describe an unknown draw (got {name!r})"
        )
    version = recipe["initialisation_version"]
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(
            "graph_export initialisation_version must be a positive integer, "
            f"got {version!r}"
        )
    return dict(recipe)


class DatasetRecord(NamedTuple):
    """The dataset record a run read and verified, and the identity of its bytes
    (contract M3b).

    **Its binding state is verified**: nothing else is returned. Its origin is
    the other fact, kept apart: `files` or `synthetic`, a description of what
    produced the graph, never a binding state. Wherever the record is shown,
    both are shown (`summary`), so a synthetic workspace never reads as plainly
    verified.
    """

    record: Dict[str, Any]
    identity: ReadIdentity

    @property
    def binding(self) -> str:
        return "verified"

    @property
    def origin(self) -> str:
        return self.record["origin"]

    def summary(self) -> Dict[str, Any]:
        """The record as it is shown and recorded beside results: its binding
        state and its origin apart, the digest of its bytes, the sources it
        names, and what it says it does not establish (displayed, never
        refused)."""
        return {
            "binding": self.binding,
            "origin": self.origin,
            "sha256": self.identity.sha256,
            "sources": [dict(entry) for entry in self.record["sources"]],
            "incomplete_by_design": list(self.record.get("incomplete_by_design", [])),
        }


class DatasetRecordRefused(ArtifactRefused):
    """A dataset record the formal pipeline refuses (contract M3b).

    `binding` is the binding state established: `mismatch`, `unrecorded` or
    `unverifiable`, or `verified` for a bound `files` record that leaves a
    required input unidentified. `origin` is the record's, when it was read.
    `refused` is the class of a read of the record the system refused
    (`system_refusals.CLASSES`), so a reader tells it from a record refused for
    what it holds (N3 fix round 4, P4-1, 2026-12-20); None otherwise.
    """

    def __init__(self, message: str, binding: str, origin: Optional[str] = None, *,
                 refused: str | None = None) -> None:
        from src.kg.provenance import BINDING_STATES

        if binding not in BINDING_STATES:
            raise ValueError(f"{binding!r} is not a binding state ({', '.join(BINDING_STATES)})")
        super().__init__(message)
        self.binding = binding
        self.origin = origin
        self.refused = refused


def verify_dataset_record(manifest: ManifestRead, kg_digest: str) -> DatasetRecord:
    """Read the workspace's dataset record once and refuse it unless it is the
    one the run's manifest reading binds and names the run's graph (contract
    M3b).

    **Required.** Training, serving and measurement call this after their graph
    check, with the `kg` digest that check returned; anything but *verified*
    refuses, as R1–R5 do.
    - *unrecorded*: the manifest binds no record.
    - *unverifiable*: the record it binds is not here, cannot be read, or is not
      a record this revision reads.
    - *mismatch*: the file is not the bytes the manifest binds, or the record
      names another graph.
    A bound `files` record that leaves a required input unidentified is refused
    too (`require_identified`); a synthetic record is fully bound and passes.

    **One read** (M2.1): the record is hashed and parsed from the same buffer,
    compared with this one manifest reading and this `kg` digest, and nothing
    is hashed again by path. The record is the one beside the manifest.

    Raises:
        DatasetRecordRefused: naming the file, the manifest and the state.
        ValueError: `kg_digest` is not the one this manifest reading binds — a
            caller pairing two readings, not a state of the record.
    """
    from src.kg.provenance import (
        PROVENANCE_FILENAME,
        ProvenanceError,
        require_identified,
        validate_record,
    )
    from src.utils.fingerprint import read_once

    manifest_path = manifest.identity.path
    artifacts = manifest_section(manifest.manifest, manifest_path, "artifacts")
    # A manifest that binds no graph digest names no graph to compare the record
    # with: refused as the graph check refuses it (review fix R12S-R3-N2,
    # 2026-12-01). The workspace listing reaches here without that check, and a
    # missing ``artifacts.kg`` (or one that is not a digest) made the record's
    # mismatch words fail, and with them GET /workspaces and the Datasets answer.
    if not isinstance(artifacts.get("kg"), str):
        raise _no_digest(manifest_path, "kg", manifest_path.parent / GRAPH_ARTIFACTS["kg"])
    if artifacts.get("kg") != kg_digest:
        raise ValueError(
            f"the graph digest given ({str(kg_digest)[:12]}...) is not the one "
            f"{manifest_path} binds; the record is compared with the graph of the "
            "same manifest reading"
        )
    path = manifest_path.parent / PROVENANCE_FILENAME
    bound = artifacts.get(DATASET_RECORD_ROLE)
    if bound is None:
        raise DatasetRecordRefused(
            f"{manifest_path} binds no {PROVENANCE_FILENAME} (unrecorded), so nothing "
            "says what this workspace's graph was built from. The dataset record is "
            f"required (contract M3b). {_REBUILD}",
            "unrecorded",
        )
    try:
        read = read_once(path)
    except FileNotFoundError:
        raise DatasetRecordRefused(
            f"{path} is not here, and {manifest_path} binds one (unverifiable): what "
            f"this graph was built from was recorded and is lost. {_REBUILD}",
            "unverifiable",
        ) from None
    except OSError as exc:
        # A read the system refused (N3 fix round 3, R2, 2026-12-20): by its class with
        # the next step, never its text, which reached the workspace list and the Test
        # and evaluation paths' refusals; the exception logged here, once, marked as said (K01
        # part 2 close-out, ID2-1, 2026-12-21: a package job says it by its class,
        # `package_transfer._checks_refused`, so its tail keeps no "An unexpected error" line).
        said, step = system_refusals.refused_words(exc, system_refusals.READ)
        logger.warning("The dataset record %s could not be read (%s).", path, said, exc_info=exc,
                       extra={system_refusals.SAID: True})
        raise DatasetRecordRefused(
            f"{path} could not be read ({said}), so whether it is the record {manifest_path} "
            f"binds cannot be established (unverifiable). {step}",
            "unverifiable", refused=system_refusals.cause_class(exc),
        ) from exc
    identity = read.identity
    if identity.sha256 != bound:
        raise DatasetRecordRefused(
            f"{path} is not the dataset record {manifest_path} binds "
            f"({str(bound)[:12]}... vs {identity.sha256[:12]}...; mismatch): it was "
            f"replaced after the build. {_REBUILD}",
            "mismatch",
        )
    # A parse that fails in any way is a record this revision does not read;
    # `RecursionError` is how `json` meets nesting deeper than the interpreter's
    # limit, and `TypeError` stands for a shape no rule anticipated.
    try:
        text = read.data.decode("utf-8")
        del read
        record = validate_record(json.loads(text), str(path))
    except (ValueError, TypeError, RecursionError) as exc:
        raise DatasetRecordRefused(
            f"{path} is the record {manifest_path} binds and is not one this revision "
            f"reads (unverifiable): {exc}. {_REBUILD}",
            "unverifiable",
        ) from exc
    if record["kg_digest"] != kg_digest:
        raise DatasetRecordRefused(
            f"{path} describes the graph {record['kg_digest'][:12]}..., and this "
            f"workspace's graph is {kg_digest[:12]}... (mismatch): the record belongs "
            "to another build, and reading its sources as this graph's would "
            f"attribute inputs it never had. {_REBUILD}",
            "mismatch",
            record["origin"],
        )
    try:
        require_identified(record, str(path))
    except ProvenanceError as exc:
        raise DatasetRecordRefused(str(exc), "verified", record["origin"]) from exc
    return DatasetRecord(record, identity)


def require_graph_export_recipe(
    manifest: Dict[str, Any], manifest_path: Path
) -> Dict[str, Any]:
    """The recipe a persisted manifest promises, checked where it is read.

    **The writer being correct is not the guarantee, which is why this stays.**
    `generate_training_samples` once persisted a workspace with `graph_export={}`
    whenever a caller passed no recipe, and every consumer accepted it: the
    version check reads a number and the artifact check reads digests, so a
    schema-3 manifest could promise a reproducible export and carry none. That
    writer now refuses before it creates anything — but a manifest can reach a
    reader from a workspace built by an older revision, a partial copy, or a hand
    edit, and none of those went through it. A promise only its producer checks
    is a promise about that producer.

    The rules are `validate_graph_export_recipe`'s, so the reader cannot come to
    require something the writer would not produce; what this adds is the path,
    which is the only part of the message a reader can supply and the writer
    cannot.
    """
    try:
        return validate_graph_export_recipe(manifest.get("graph_export"))
    except ValueError as exc:
        raise ArtifactRefused(
            f"{manifest_path} is schema {SPLIT_MANIFEST_SCHEMA_VERSION} and "
            f"{exc}. Rebuild the workspace with "
            "scripts/build_knowledge_graph.py --generate-samples."
        ) from exc


#: The file the workspace builder writes beside the manifest: when the workspace
#: was built and from which code revision (M5, the owner, 2026-10-19).
#:
#: **Descriptive, and not bound by the manifest**, so two byte-identical builds
#: keep one dataset fingerprint (the SHA-256 of `split_manifest.json`). It names
#: the manifest it describes by that digest, the other way round: a record left
#: beside another manifest (a rebuild that stopped after its manifest, or a
#: rebuild by a revision that does not write this file) is never shown as that
#: manifest's build. A workspace without one reads "not recorded", never a file
#: modification time.
WORKSPACE_BUILD_FILENAME = "workspace_build.json"

#: Bumped when the build record's shape changes; a reader shows another value as
#: not recorded rather than guessing.
WORKSPACE_BUILD_SCHEMA_VERSION = 1

#: `built_at`: UTC, ISO 8601, to the second (`2026-10-20T08:15:00Z`).
_BUILT_AT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")
_HEX_SHA256 = re.compile(r"[0-9a-f]{64}")


class WorkspaceBuild(NamedTuple):
    """A workspace's build record as read: `recorded`, with when and from which
    code revision, or `not_recorded`, with why. Never an error: a workspace
    without a usable record is still a workspace.

    `sources` is its ``sources`` section (`BUILD_SOURCES_RULE`; KG K01, BACKLOG
    123, 2026-12-20): how each source file was named and what its receipts said,
    None when the record has none (built before K01, by the demo, or not
    recorded) or when the section cannot be read, which `sources_problem` then
    says. A section that cannot be read never makes the record `not_recorded`."""

    state: str
    built_at: Optional[str] = None
    code_revision: Optional[Dict[str, Any]] = None
    reason: Optional[str] = None
    sources: dict[str, Any] | None = None
    sources_problem: str | None = None


#: **The build record's ``sources`` section** (KG K01, BACKLOG 123, 2026-12-20; the
#: K01-K03 design, revision 3, D1.3, D1.4, §3.3): the rule its content is written by.
#: A reader reads a section of another rule as "written by another version: not read".
BUILD_SOURCES_RULE = "build-sources/1"
#: How a build named each role's file: ``store`` (``--source ROLE=SHA256``, a stored
#: file with its receipts), ``path`` (the role's own path flag), ``external_dir`` (an
#: annotation file by its fixed name in ``--external-dir``) or ``found`` (an ontology the
#: loader chose among the roots and the cache, or downloaded).
NAMED_BY: tuple[str, ...] = ("store", "path", "external_dir", "found")
#: What the section keeps of each receipt of a stored file: its file name and the facts
#: of how and when the file was got and what it declares (the release fields when the
#: receipt holds them). Never a locator, a job id or a path.
BUILD_RECEIPT_FACTS: tuple[str, ...] = ("name", "method", "acquired_at", "declared_version",
                                         "release", "release_basis", "release_request",
                                         "product", "release_rule", "unreadable")
#: **The HPO trio's verdicts** (the section's ``hpo_trio``; K01 commit 3, 2026-12-20; the
#: K01-K03 design, D1.9): one release for the ontology and phenotype.hpoa (``same``),
#: two known releases that disagree (``differs``), or one of the two not known.
HPO_TRIO_VERDICTS: tuple[str, ...] = ("same", "differs", "not_known")
#: The trio's three parts, and how each part's release can be known: the bases
#: `kg_sources.release_of` gives on the bytes the build parsed (K01 fix round 1,
#: 2026-12-20), and ``requested`` for a part whose bytes declare nothing and whose receipts
#: the build read record one asked release (`workspace_build.hpo_trio`; K01 part 2, fix
#: round 1, PI-2, 2026-12-21: it was never ``requested``, so the record and the build form
#: gave the gene file two verdicts).
_TRIO_PARTS: tuple[str, ...] = ("ontology", "phenotype_hpoa", "genes_to_phenotype")
_TRIO_BASES: tuple[str, ...] = ("declared", "requested", "unreadable", "none")
#: The bases that name a release (the others name none).
_TRIO_KNOWN: tuple[str, ...] = ("declared", "requested")


def hpo_trio_verdict(ontology: str | None, phenotype_hpoa: str | None,
                     genes_to_phenotype: str | None) -> str:
    """**The HPO trio's verdict** of its three releases (`HPO_TRIO_VERDICTS`; the
    K01-K03 design, D1.9): ``not_known`` when the ontology's or phenotype.hpoa's is not
    known, ``same`` when the known releases are one, ``differs`` otherwise. The one
    definition the build writes (`workspace_build.hpo_trio`) and the reader checks
    (K01 fix round 1, K01-P1-1, 2026-12-20)."""
    if ontology is None or phenotype_hpoa is None:
        return "not_known"
    known = {release for release in (ontology, phenotype_hpoa, genes_to_phenotype)
             if release is not None}
    return "same" if len(known) == 1 else "differs"


def _is_file_name(value: Any) -> bool:
    """Whether `value` is a file name: text, never a path; the name `Path` gives, as the
    dataset record holds a file's (`provenance.source_entry`). *K01 fix round 4
    (2026-12-21): a backslash, which a Linux file name may hold, was refused here alone,
    so a build of such a file refused where 768e217f built it.*"""
    return isinstance(value, str) and bool(value) and Path(value).name == value


def _receipt_facts_problem(where: str, receipt: dict[str, Any]) -> str | None:
    """Why one receipt's facts in a ``sources`` section (`BUILD_RECEIPT_FACTS`) are not
    what this version reads, naming the field and never its value: its name a file
    name, its method one of the receipt methods, when it was got as text and what it
    declares as text or null, as `source_store.read_receipt` reads them; its release
    facts as `source_store.read_release_facts` reads a receipt's, so a fact a receipt
    would read as not readable, or a release whose rule is not ``release-of/1`` (another,
    one it cannot read, or none: the trio's reading), is never read from a section
    either; and ``unreadable``, when held, naming only release facts it does not hold.
    *K01 fix round 1 (K01-P1-1, 2026-12-20): only the name was read, so a section
    carried a release "latest" and another rule's release as recorded. K01 fix round 2
    (K01-P2-1, 2026-12-20): a release with no rule, or a rule that is not text, was
    read, here and in a receipt, as a release-of/1 release.*"""
    from src.config.kg_sources import RELEASE_BASES, RELEASE_RULE
    from src.kg.source_store import METHODS, read_release_facts

    if not _is_file_name(receipt.get("name")):
        return f"its {where}.name is not a file name"
    if receipt.get("method") not in METHODS:
        return f"its {where}.method is not one of {', '.join(METHODS)}"
    for key, optional in (("acquired_at", False), ("declared_version", True)):
        value = receipt.get(key)
        if not ((value is None and optional)
                or (isinstance(value, str) and value and len(value) <= 4096)):
            return f"its {where}.{key} is not text{' or null' if optional else ''}"
    if (receipt.get("release_rule") != RELEASE_RULE
            and (receipt.get("release") is not None or receipt.get("release_basis") is not None)):
        return f"its {where}.release_rule is not {RELEASE_RULE}: written by another version, not read"
    if receipt.get("release_basis") not in (None, *RELEASE_BASES):
        # Named before its release, which a basis it cannot read leaves unread too.
        return f"its {where}.release_basis is not readable here"
    facts = read_release_facts(receipt)
    del facts["unreadable"]
    for key, value in facts.items():
        if value is None and receipt.get(key) is not None:
            return f"its {where}.{key} is not readable here"
    if "unreadable" in receipt:
        named = receipt["unreadable"]
        if not (isinstance(named, list) and all(
                isinstance(key, str) and key in facts and receipt.get(key) is None for key in named)):
            return f"its {where}.unreadable is not a list of the release facts it does not hold"
    return None


def _trio_problem(trio: Any) -> str | None:
    """Why a section's ``hpo_trio`` is not what this version reads, naming the field
    and never its value: an object of `kg_sources.RELEASE_RULE`, each of its three
    parts a release (``YYYY-MM-DD``, ``declared`` or ``requested``) or none (``unreadable``,
    ``none``),
    and the verdict of those releases (`hpo_trio_verdict`). A trio of another rule is
    "written by another version: not read" (I2). *K01 fix round 1 (K01-P1-1,
    2026-12-20): only the verdict's word was read.*"""
    from src.config.kg_sources import RELEASE_RULE, RELEASE_TEXT

    if not (isinstance(trio, dict) and trio.get("verdict") in HPO_TRIO_VERDICTS):
        return f"its hpo_trio is not an object whose verdict is one of {', '.join(HPO_TRIO_VERDICTS)}"
    if trio.get("release_rule") != RELEASE_RULE:
        return f"its hpo_trio.release_rule is not {RELEASE_RULE}: written by another version, not read"
    releases = []
    for part in _TRIO_PARTS:
        value = trio.get(part)
        release = value.get("release") if isinstance(value, dict) else None
        basis = value.get("basis") if isinstance(value, dict) else None
        known = isinstance(release, str) and RELEASE_TEXT.fullmatch(release) is not None
        named = basis in _TRIO_KNOWN
        if not (basis in _TRIO_BASES and ((named and known) or (not named and release is None))):
            return f"its hpo_trio.{part} is not a release and how it is known"
        releases.append(release)
    if trio["verdict"] != hpo_trio_verdict(*releases):
        return "its hpo_trio.verdict is not the verdict of its releases"
    return None


def build_sources_problem(section: Any) -> str | None:
    """Why `section` is not a build record's ``sources`` section this version reads
    (`BUILD_SOURCES_RULE`), naming the field and never its value; None when it is: an
    object of plain data, of this rule, whose ``roles`` maps source roles to the file's
    `sha256`, its `filename` (a name, never a path), how it was named (`NAMED_BY`) and
    its `receipts` (a list of objects with a `name`, or null when none was consulted),
    each receipt's facts read as a receipt's are (`_receipt_facts_problem`), and its
    ``hpo_trio``, when held, of the release rule this version knows (`_trio_problem`).
    The writer refuses such a section before it writes; the reader reads it as None.
    (K01 fix round 1, K01-P1-1, 2026-12-20: the facts and the trio's rule were not
    read, so a section of another rule's facts was read as recorded.)"""
    from src.config.kg_sources import SOURCE_ROLES

    if not isinstance(section, dict):
        return f"it is not a JSON object ({type(section).__name__})"
    problem = plain_data_problem(section)
    if problem is not None:
        return f"it holds a value that is not plain data: {problem}"
    if section.get("rule") != BUILD_SOURCES_RULE:
        return f"its rule is not {BUILD_SOURCES_RULE}: written by another version, not read"
    roles = section.get("roles")
    if not isinstance(roles, dict):
        return "its roles is not an object"
    for role, entry in roles.items():
        if role not in SOURCE_ROLES:
            return f"its roles names {str(role)[:40]!r}, which is not a source role"
        if not isinstance(entry, dict):
            return f"its roles.{role} is not an object"
        if not (isinstance(entry.get("sha256"), str) and _HEX_SHA256.fullmatch(entry["sha256"])):
            return f"its roles.{role}.sha256 is not a SHA-256 hexdigest"
        if not _is_file_name(entry.get("filename")):
            return f"its roles.{role}.filename is not a file name"
        if entry.get("named_by") not in NAMED_BY:
            return f"its roles.{role}.named_by is not one of {', '.join(NAMED_BY)}"
        receipts = entry.get("receipts")
        if receipts is not None and not (isinstance(receipts, list) and all(
                isinstance(r, dict) and isinstance(r.get("name"), str) for r in receipts)):
            return f"its roles.{role}.receipts is not a list of receipts, each with its name"
        for index, receipt in enumerate(receipts or ()):
            problem = _receipt_facts_problem(f"roles.{role}.receipts[{index}]", receipt)
            if problem is not None:
                return problem
    if "hpo_trio" in section:
        return _trio_problem(section["hpo_trio"])
    return None


def _build_record_problems(record: Any) -> list:
    """What makes `record` not a build record this revision reads: the shape
    rules, shared by the writer (before it writes) and the reader.

    **What it holds is plain data** (`src.config.plain_data`, no bounds: the
    one rule for a value read from a file that an answer carries; review fix
    R12S-R2, 2026-12-01), checked first and alone, naming the field and never
    the value. Its code_revision was only checked to be an object, so a value
    in it holding a lone surrogate (JSON's ``\\ud800``, as a hand edit leaves
    it) read as *recorded*, was carried into the workspace listing, and
    GET /workspaces could not encode its answer."""
    if not isinstance(record, dict):
        return [f"it is not a JSON object ({type(record).__name__})"]
    # The ``sources`` section is held to its own rule (`build_sources_problem`), so
    # a section that cannot be read never makes the record unread (K01, 2026-12-20).
    problem = plain_data_problem({key: value for key, value in record.items()
                                  if key != "sources"})
    if problem is not None:
        return [f"it holds a value that is not plain data: {problem}"]
    problems = []
    if record.get("schema_version") != WORKSPACE_BUILD_SCHEMA_VERSION or isinstance(
            record.get("schema_version"), bool):
        problems.append(f"its schema_version is {record.get('schema_version')!r}, not "
                        f"{WORKSPACE_BUILD_SCHEMA_VERSION}")
    if not (isinstance(record.get("built_at"), str) and _BUILT_AT.fullmatch(record["built_at"])):
        problems.append("its built_at is not a UTC time like 2026-10-20T08:15:00Z")
    if not isinstance(record.get("code_revision"), dict):
        problems.append("its code_revision is not an object")
    if not (isinstance(record.get("split_manifest_sha256"), str)
            and _HEX_SHA256.fullmatch(record["split_manifest_sha256"])):
        problems.append("its split_manifest_sha256 is not a SHA-256 hexdigest")
    return problems


def encode_workspace_build(
    *, built_at: str, code_revision: Mapping[str, Any], split_manifest_sha256: str,
    sources: Mapping[str, Any] | None = None,
) -> bytes:
    """The bytes of a build record, refused before anything is written when the
    reader would not read them back (`_build_record_problems`,
    `build_sources_problem`).

    `code_revision` is `src.utils.run_environment.code_revision`'s result, the
    collector training records as a checkpoint's producer. `sources`, when
    given, is the ``sources`` section (`BUILD_SOURCES_RULE`; K01, 2026-12-20):
    a new top-level key, which a reader of an older version ignores, beside the
    four fields, which keep their meaning.
    """
    record = {
        "schema_version": WORKSPACE_BUILD_SCHEMA_VERSION,
        "what_this_is": ("when this workspace was built and from which code revision; "
                         "descriptive, not bound by split_manifest.json"),
        "built_at": built_at,
        "code_revision": dict(code_revision),
        "split_manifest_sha256": split_manifest_sha256,
    }
    if sources is not None:
        record["sources"] = dict(sources)
        problem = build_sources_problem(record["sources"])
        if problem is not None:
            raise ValueError(f"the build record is refused before it is written: its sources "
                             f"section: {problem}")
    problems = _build_record_problems(record)
    if problems:
        raise ValueError(f"the build record is refused before it is written: "
                         f"{'; '.join(problems)}")
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")


def read_workspace_build(data_dir: Path, split_manifest_sha256: Optional[str]) -> WorkspaceBuild:
    """The build record beside a workspace's manifest, read once, for the
    manifest whose digest is `split_manifest_sha256` (`None` when the workspace
    has no readable manifest, so nothing can be paired with a record).

    `recorded` only when the record is readable, has this revision's shape, and
    names this manifest; every other case is `not_recorded` with the reason. It
    never falls back to a file modification time.

    Without a manifest the record is not read: a graph-only build writes
    neither, and nothing could be paired with one. An absent record beside a
    manifest has two causes this cannot tell apart (a build by a revision
    before M5-1, or a build that stopped between the two files), and the
    reason names both.
    """
    from src.utils.fingerprint import read_once

    if split_manifest_sha256 is None:
        return WorkspaceBuild("not_recorded", reason=(
            f"there is no readable {MANIFEST_FILENAME} for a {WORKSPACE_BUILD_FILENAME} to "
            "describe"))
    path = Path(data_dir) / WORKSPACE_BUILD_FILENAME
    try:
        read = read_once(path)
    except FileNotFoundError:
        return WorkspaceBuild("not_recorded", reason=(
            f"no {WORKSPACE_BUILD_FILENAME} beside this {MANIFEST_FILENAME}: it was built "
            "by a revision before M5-1, or its build stopped before writing one"))
    except OSError as exc:
        return WorkspaceBuild("not_recorded", reason=(
            f"{WORKSPACE_BUILD_FILENAME} could not be read ({type(exc).__name__})"))
    try:
        text = read.data.decode("utf-8")
        del read
        record = json.loads(text)
    except (ValueError, RecursionError) as exc:
        return WorkspaceBuild("not_recorded", reason=(
            f"{WORKSPACE_BUILD_FILENAME} is not UTF-8 JSON ({type(exc).__name__})"))
    problems = _build_record_problems(record)
    if problems:
        return WorkspaceBuild("not_recorded", reason=(
            f"{WORKSPACE_BUILD_FILENAME} is not a build record this revision reads: "
            f"{'; '.join(problems)}"))
    if record["split_manifest_sha256"] != split_manifest_sha256:
        return WorkspaceBuild("not_recorded", reason=(
            f"{WORKSPACE_BUILD_FILENAME} describes another {MANIFEST_FILENAME} "
            f"({record['split_manifest_sha256'][:12]}..., this one is "
            f"{split_manifest_sha256[:12]}...), so this dataset's build time is not recorded"))
    if "sources" not in record:
        return WorkspaceBuild("recorded", record["built_at"], record["code_revision"])
    problem = build_sources_problem(record["sources"])
    if problem is not None:
        return WorkspaceBuild("recorded", record["built_at"], record["code_revision"],
                              sources_problem=f"its sources section is not read: {problem}")
    return WorkspaceBuild("recorded", record["built_at"], record["code_revision"],
                          sources=record["sources"])


def require_manifest_schema(manifest: Dict[str, Any], manifest_path: Path) -> None:
    version = manifest.get("schema_version")
    if version != SPLIT_MANIFEST_SCHEMA_VERSION:
        raise ArtifactRefused(
            f"{manifest_path} is split-manifest schema {version!r}; this code "
            f"reads {SPLIT_MANIFEST_SCHEMA_VERSION}. "
            + (
                "Schema 1 did not bind the exported graph artifacts, so a "
                "workspace built under it cannot show that its tensors are this "
                "graph's export. "
                if version == 1
                else "Schema 2 bound the graph artifacts but recorded no export "
                "recipe, so its `node_features.pt` can be identified and not "
                "rebuilt. "
                if version == 2
                else "That version is not one this revision knows how to read, so "
                "which of its fields still mean what they say is a guess. "
            )
            + "Rebuild it with scripts/build_knowledge_graph.py "
            "--generate-samples; there is no migration and no unbound-digest path."
        )
    require_graph_export_recipe(manifest, manifest_path)


__all__ = [
    "GRAPH_ARTIFACTS",
    "MANIFEST_FILENAME",
    "SPLIT_MANIFEST_SCHEMA_VERSION",
    "GRAPH_EXPORT_REQUIRED",
    "GRAPH_TENSOR_ROLES",
    "ManifestRead",
    "ArtifactRefused",
    "read_split_manifest",
    "manifest_section",
    "verify_graph_reads",
    "verify_graph_source_read",
    "check_unparsed_kg_json",
    "validate_graph_export_recipe",
    "require_graph_export_recipe",
    "require_manifest_schema",
    "WORKSPACE_BUILD_FILENAME",
    "WORKSPACE_BUILD_SCHEMA_VERSION",
    "WorkspaceBuild",
    "BUILD_RECEIPT_FACTS",
    "HPO_TRIO_VERDICTS",
    "BUILD_SOURCES_RULE",
    "NAMED_BY",
    "build_sources_problem",
    "encode_workspace_build",
    "hpo_trio_verdict",
    "read_workspace_build",
    "DATASET_RECORD_ROLE",
    "DatasetRecord",
    "DatasetRecordRefused",
    "verify_dataset_record",
]
