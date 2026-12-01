"""
A registered test cohort over a workspace with real HPO and MONDO ids.
=====================================================================
No other fixture combines the three things M4's flow needs: a workspace whose
`kg.json` holds real `HP:`/`MONDO:` ids (so a source can be mapped against it),
a checkpoint recorded over that workspace, and a cohort version committed
into a registry outside the repository. This builds all three with the
production functions, never a copy of them:

- the workspace is `scripts/setup_demo.build_demo_kg()` written by
  `src/kg/workspace.write_workspace` (manifest, tensors, synthetic dataset
  record, generated train and val cohorts);
- the checkpoint is `write_checkpoint_without_model_spec` over that
  workspace (below): no model and no weights, only the
  `training_input_digests` record a training run over the workspace writes
  (`train_samples`, `val_samples`, the graph roles, `split_manifest`, `kg`),
  so no rank comes from it;
- the version is imported through `prepare_import` and `commit_import`.

One option: a source built from the workspace's own val cases
(`source="val_cases"`), so its phenotype-set overlap with validation is every
case by construction.

The graph source has deliberate exclusions and one repeated term; its expected
counts are `GRAPH_SOURCE_COUNTS`. CPU, a few seconds, deterministic.

For tests that change files, `copy_registered_cohort` copies a built tree, so a
module builds once and each test works on its own copy; `write_demo_workspace`
with another `sample_seed` gives a re-sampled workspace over the same graph.

`registered_cohort_from_child` lays out a trained disease child the same way
(`trained_disease_child` in tests/conftest.py; `tests/fixtures/trained_children.py`
trains it, nothing here does): its workspace and checkpoint copied, the graph
source written and a version of it imported. What the disease task's binding
makes of that version in the demo graph's view is `GRAPH_SOURCE_BINDING`.

`write_checkpoint_without_model_spec` writes that checkpoint, and the one a
test writes for itself: a checkpoint without a model spec, which the lists
show as history and every runner refuses. It is written without any model
class and holds no weights: only its `epoch` and `logs`, which the lists show,
and, with a workspace, its record. Measurement, training's run plan and
serving refuse it for its missing spec; serving before any model is built.

Module: tests/fixtures/registered_cohort.py
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

from src.kg.graph import DEFAULT_FEATURE_SEED

#: Recorded as the version's `imported.at`, so two builds differ only where the
#: code revision differs.
IMPORTED_AT = datetime(2026, 10, 16, 12, 0, 0, tzinfo=timezone.utc)

LABEL = "demo-test-1"
ROLE = "demo"
SOURCE_FILENAME = "cases.json"

SOURCES = ("graph", "val_cases")

#: Well-formed ids that are not nodes of the demo graph.
UNKNOWN_HPO = "HP:9999999"
UNKNOWN_HPO_2 = "HP:9999998"
UNKNOWN_MONDO = "MONDO:9999999"

#: What the graph source maps to under each partial-phenotype policy.
GRAPH_SOURCE_COUNTS: Dict[str, Dict[str, Any]] = {
    "keep": {
        "source_cases": 13, "ranked_eligible": 10,
        "excluded": {"ground_truth_absent": 2, "phenotype_unmappable": 1}, "n_excluded": 3,
        "cases_with_lost_terms": 1, "terms_unmappable": 2,
        "repeats_removed": 1, "cases_with_repeats": 1,
    },
    "exclude": {
        "source_cases": 13, "ranked_eligible": 9,
        "excluded": {"ground_truth_absent": 2, "phenotype_unmappable": 2}, "n_excluded": 4,
        "cases_with_lost_terms": 0, "terms_unmappable": 2,
        "repeats_removed": 1, "cases_with_repeats": 1,
    },
}
GRAPH_SOURCE_UNMAPPABLE_TERMS = {UNKNOWN_HPO_2: 1, UNKNOWN_HPO: 2}

#: What the disease task's binding (`bind_disease_cases`, a report's
#: `sampler_evidence.binding`) makes of the graph source's version under
#: "keep", in the demo graph's view. Written out, not read back from a run: the
#: demo graph gives two phenotypes, HP:0002311 and HP:0001290, no edge at all
#: (`scripts/setup_demo.build_demo_kg`), so the view's largest-component rule
#: leaves both out. case-03 lists only those two, and case-10 only HP:0002311
#: once its unknown term is dropped, so neither binds; case-06 loses
#: HP:0001290 and binds on HP:0000486: four phenotypes dropped, two cases
#: unranked. The model's weights play no part.
GRAPH_SOURCE_BINDING: Dict[str, int] = {
    "cases": 10, "bound": 8, "excluded": 2, "phenotypes_outside_view": 4,
    "excluded_no_phenotype_in_view": 2,
}
GRAPH_SOURCE_UNRANKED = frozenset({"case-03", "case-10"})


class RegisteredCohort(NamedTuple):
    """Where everything is. `version` is `commit_import`'s result."""

    data_dir: Path
    checkpoint: Path
    checkpoint_sha256: str
    registry: Path
    source: Path
    version: Any


#: The width of the demo workspace's node features (`write_demo_workspace`).
DEMO_FEATURE_DIM = 8


def write_demo_workspace(data_dir: Path, *, feature_seed: int = DEFAULT_FEATURE_SEED,
                         sample_seed: Optional[int] = None) -> Path:
    """The demo graph as a complete workspace. Another `feature_seed` gives the
    same `kg.json` with different `node_features.pt`: another graph export, for
    a binding that must refuse. Another `sample_seed` gives the same graph
    export and dataset record with other `train` and `val` cohorts: a workspace
    re-sampled after a checkpoint was trained on the first, for R10."""
    from scripts.setup_demo import build_demo_kg
    from src.kg.workspace import SampleBudget, write_workspace

    budget = SampleBudget(num_train=20, num_val=5, val_disease_fraction=0.2)
    if sample_seed is not None:
        budget = budget._replace(seed=sample_seed)
    write_workspace(
        build_demo_kg(), data_dir, feature_dim=DEMO_FEATURE_DIM, feature_seed=feature_seed,
        samples=budget,
    )
    return data_dir


#: The words of the long disease names `write_long_named_workspace` adds: a
#: name as long as the long ones a real ontology holds (about 120 to 190
#: characters), one with an unbroken 40-character token.
LONG_NAME_PARTS = (
    "Autosomal recessive early-onset epileptic encephalopathy with developmental delay, "
    "hypotonia, cortical visual impairment and progressive microcephaly",
    "X-linked intellectual disability syndrome with macrocephaly, seizures, sleep "
    "disturbance and autistic behaviour, Snyder-Robinson-like variant",
    "Neurodevelopmental disorder with regression, abnormal movements, loss of speech and "
    "seizures (NEDRMLS)-HyperphosphorylatedTauopathyAssociatedVariant",
)


def write_long_named_workspace(data_dir: Path, *, extra: int = 20) -> Path:
    """The demo graph with `extra` more diseases, each with a long name
    (`LONG_NAME_PARTS` and its number), as a complete workspace like
    `write_demo_workspace`: enough diseases for Diagnosis' largest Top-K (20)
    to fill its results with long names (PLAN_TEST_RESULTS §6's layout
    acceptance, PTR-LAYOUT). Each added disease is linked to two of the
    demo's phenotypes and one of its genes, so it is ranked like the others;
    the ids are this fixture's own (MONDO:99000NN)."""
    from scripts.setup_demo import build_demo_kg
    from src.core.types import DataSource, Edge, EdgeType, Node, NodeID, NodeType
    from src.kg.workspace import SampleBudget, write_workspace

    kg = build_demo_kg()
    phenotypes = sorted(n.id.local_id for n in kg.iter_nodes(NodeType.PHENOTYPE))
    genes = sorted(n.id.local_id for n in kg.iter_nodes(NodeType.GENE))
    for i in range(extra):
        mondo = f"MONDO:99000{i:02d}"
        name = f"{LONG_NAME_PARTS[i % len(LONG_NAME_PARTS)]}, type {i + 1}"
        disease = NodeID(source=DataSource.MONDO, local_id=mondo)
        kg.add_node(Node(id=disease, node_type=NodeType.DISEASE, name=name,
                         attributes={"mondo_id": mondo, "name": name}))
        for hpo in (phenotypes[i % len(phenotypes)], phenotypes[(i + 3) % len(phenotypes)]):
            kg.add_edge(Edge(source_id=NodeID(source=DataSource.HPO, local_id=hpo),
                             target_id=disease, edge_type=EdgeType.PHENOTYPE_OF_DISEASE,
                             weight=0.5))
        kg.add_edge(Edge(source_id=NodeID(source=DataSource.DISGENET, local_id=genes[i % len(genes)]),
                         target_id=disease, edge_type=EdgeType.GENE_ASSOCIATED_WITH_DISEASE,
                         weight=0.5))
    write_workspace(kg, data_dir, feature_dim=8, feature_seed=DEFAULT_FEATURE_SEED,
                    samples=SampleBudget(num_train=20, num_val=5, val_disease_fraction=0.2))
    return data_dir


def _terms(data_dir: Path) -> tuple[List[str], List[str]]:
    """The workspace graph's phenotype and disease ids, in node order."""
    from src.kg.graph import KnowledgeGraph

    mapping = KnowledgeGraph.read_json(data_dir / "kg.json").kg.get_node_id_mapping()
    local = [[node.split(":", 1)[1] for node in sorted(mapping[t], key=mapping[t].get)]
             for t in ("phenotype", "disease")]
    return local[0], local[1]


def graph_source_cases(data_dir: Path) -> List[Dict[str, Any]]:
    """Cases built from the graph's own ids: eight plain ones, one listing a term
    twice, one with a term the graph lacks (kept or excluded by policy), one
    whose disease is not a node, one with no term that maps, and one with
    both."""
    phenotypes, diseases = _terms(data_dir)
    cases = [
        {"case_id": f"case-{i + 1:02d}",
         "phenotypes": [phenotypes[i % len(phenotypes)], phenotypes[(i + 3) % len(phenotypes)]],
         "disease": diseases[i % len(diseases)]}
        for i in range(8)
    ]
    cases += [
        {"case_id": "case-09", "phenotypes": [phenotypes[0], phenotypes[1], phenotypes[0]],
         "disease": diseases[0]},
        {"case_id": "case-10", "phenotypes": [phenotypes[2], UNKNOWN_HPO],
         "disease": diseases[1]},
        {"case_id": "case-11", "phenotypes": [phenotypes[3], phenotypes[4]],
         "disease": UNKNOWN_MONDO},
        {"case_id": "case-12", "phenotypes": [UNKNOWN_HPO_2], "disease": diseases[2]},
        {"case_id": "case-13", "phenotypes": [UNKNOWN_HPO], "disease": UNKNOWN_MONDO},
    ]
    return cases


def val_source_cases(data_dir: Path) -> List[Dict[str, Any]]:
    """The workspace's val cases, translated back to their HPO and MONDO ids, in
    the order the sample file lists them."""
    from src.kg.graph import KnowledgeGraph
    from src.kg.storage.file_storage import read_samples

    reverse = KnowledgeGraph.read_json(data_dir / "kg.json").kg.get_reverse_node_mapping()
    return [
        {"case_id": sample.patient_id,
         "phenotypes": [reverse["phenotype"][i].split(":", 1)[1] for i in sample.phenotype_ids],
         "disease": reverse["disease"][sample.disease_id].split(":", 1)[1]}
        for sample in read_samples(data_dir, "val").samples
    ]


def write_source(path: Path, cases: List[Dict[str, Any]]) -> Path:
    path.write_text(json.dumps({"format": "shepherd-cases/1", "cases": cases}, indent=2),
                    encoding="utf-8")
    return path


def write_checkpoint_without_model_spec(path: Path, *,
                                        data_dir: Optional[Path] = None) -> str:
    """A checkpoint without a model spec, written without any model class;
    returns the digest written.

    It holds no weights: only its `epoch` and `logs` (`val_mrr` 0.0) and,
    with `data_dir`, its record. The lists read whether a `model_spec` is
    there (none, so the file is listed as history), its `epoch` and `logs`
    and its record's `split_manifest`.
    Measurement and serving compare the record's graph roles first; then both
    refuse the file for its missing model spec, serving before any model is
    built. Training's run plan refuses it as written before the model spec.

    With `data_dir`, the record is the one a training run over that workspace
    writes (`training_input_digests`: both sample files, the four graph roles
    and the manifest), each digest the one that workspace's manifest binds, so
    measurement refuses the file for its missing spec and for nothing else.
    Without `data_dir` it records nothing, as a model from before the
    provenance contract.
    """
    from src.kg.artifacts import GRAPH_ARTIFACTS, read_split_manifest
    from src.utils.checkpoint_io import write_checkpoint

    payload: Dict[str, Any] = {"epoch": 1, "logs": {"val_mrr": 0.0}}
    if data_dir is not None:
        manifest = read_split_manifest(data_dir)
        bound = manifest.manifest["artifacts"]
        payload["training_input_digests"] = {
            **{role: bound[role] for role in ("train_samples", "val_samples", *GRAPH_ARTIFACTS)},
            "split_manifest": manifest.identity.sha256,
        }
    return write_checkpoint(payload, path)


def import_version(registry: Path, data_dir: Path, source: Path, *, label: str = LABEL,
                   role: str = ROLE, partial_phenotypes: str = "keep") -> Any:
    """Preview, then commit under the preview's own id: the importer's two steps."""
    from src.evaluation.cohort_registry import commit_import, prepare_import

    plan = prepare_import(registry, data_dir, source, label, role, partial_phenotypes)
    return commit_import(plan, registry, plan.preview_id, now=IMPORTED_AT)


def build_registered_cohort(
    root: Path,
    *,
    source: str = "graph",
    label: str = LABEL,
    role: str = ROLE,
    partial_phenotypes: str = "keep",
) -> RegisteredCohort:
    """Workspace, checkpoint, source and registry under `root`, which must be
    outside the repository (a pytest tmp directory is)."""
    from src.evaluation.cohort_registry import REPO_ROOT

    root = Path(root).resolve()
    if root == REPO_ROOT or REPO_ROOT in root.parents:
        raise ValueError(f"{root} is inside the repository; build the fixture in a tmp dir")
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}")

    data_dir = write_demo_workspace(root / "workspace")
    checkpoint = root / "checkpoints" / "best.pt"
    checkpoint_sha256 = write_checkpoint_without_model_spec(checkpoint, data_dir=data_dir)
    cases = graph_source_cases(data_dir) if source == "graph" else val_source_cases(data_dir)
    source_path = write_source(root / SOURCE_FILENAME, cases)
    registry = root / "registry"
    registry.mkdir()
    version = import_version(registry, data_dir, source_path, label=label, role=role,
                             partial_phenotypes=partial_phenotypes)
    return RegisteredCohort(data_dir, checkpoint, checkpoint_sha256, registry, source_path,
                            version)


def copy_registered_cohort(cohort: RegisteredCohort, root: Path) -> RegisteredCohort:
    """A copy of a built cohort's whole tree at `root`, for a test that changes
    files: one build per module, one copy per test.

    **No version is made here.** The copy is the bytes `commit_import` wrote,
    resolved again through `resolve_version`, which checks the copy as it checks
    any version. A version names no path (only its source's basename), so the
    copy is the same version, with the same manifest digest, somewhere else.
    `root` must not exist and must be outside the repository.
    """
    import shutil

    from src.evaluation.cohort_registry import REPO_ROOT, resolve_version

    source = cohort.data_dir.parent
    root = Path(root).resolve()
    if root == REPO_ROOT or REPO_ROOT in root.parents:
        raise ValueError(f"{root} is inside the repository; copy the fixture to a tmp dir")
    shutil.copytree(source, root)

    def moved(path: Path) -> Path:
        return root / Path(path).relative_to(source)

    registry = moved(cohort.registry)
    return RegisteredCohort(
        moved(cohort.data_dir), moved(cohort.checkpoint), cohort.checkpoint_sha256, registry,
        moved(cohort.source), resolve_version(registry, cohort.version.manifest["label"]),
    )


def registered_cohort_from_child(trained: Mapping[str, Path], root: Path, *,
                                 commit: bool = True) -> RegisteredCohort:
    """A trained disease child as a registered-cohort tree under `root`, laid
    out as `build_registered_cohort` lays out its own; **nothing is trained
    here**.

    `trained` is `train_children`'s mapping (the session's
    `trained_disease_child`): its ``"data_dir"`` workspace and ``"disease"``
    checkpoint are copied, so the trained files stay read-only; the graph
    source is written and a version of it imported (`import_version`). With
    `commit=False` nothing is imported: the registry is left empty and
    `version` is None, for a test that imports through the command line
    itself. `root` must be outside the repository; it is created.
    """
    import shutil

    from src.evaluation.cohort_registry import REPO_ROOT

    root = Path(root).resolve()
    if root == REPO_ROOT or REPO_ROOT in root.parents:
        raise ValueError(f"{root} is inside the repository; copy the child to a tmp dir")
    data_dir = Path(shutil.copytree(trained["data_dir"], root / "workspace"))
    checkpoint = root / "checkpoints" / "best.pt"
    checkpoint.parent.mkdir()
    shutil.copyfile(trained["disease"], checkpoint)
    source = write_source(root / SOURCE_FILENAME, graph_source_cases(data_dir))
    registry = root / "registry"
    registry.mkdir()
    version = import_version(registry, data_dir, source) if commit else None
    return RegisteredCohort(data_dir, checkpoint,
                            hashlib.sha256(checkpoint.read_bytes()).hexdigest(), registry,
                            source, version)


__all__ = [
    "GRAPH_SOURCE_BINDING",
    "GRAPH_SOURCE_COUNTS",
    "GRAPH_SOURCE_UNMAPPABLE_TERMS",
    "GRAPH_SOURCE_UNRANKED",
    "IMPORTED_AT",
    "LABEL",
    "ROLE",
    "RegisteredCohort",
    "SOURCES",
    "UNKNOWN_HPO",
    "UNKNOWN_HPO_2",
    "UNKNOWN_MONDO",
    "build_registered_cohort",
    "copy_registered_cohort",
    "graph_source_cases",
    "import_version",
    "registered_cohort_from_child",
    "val_source_cases",
    "write_checkpoint_without_model_spec",
    "write_demo_workspace",
    "write_source",
]
