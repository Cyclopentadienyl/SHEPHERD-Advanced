"""Today's graph relations, and what each reader of a workspace sees of them.

*2026-12-20, ahead of KG K01-K03* (the owner: "負向與零觀察證據請提前建立回歸測試，K03 必須確保舊版訓練及測量不會誤用新增關係";
`docs/working/KG_K00_INVENTORY.md` §6.3 and §7 items 2, 4, 5 and 12). Training, measurement and the workspace list
never parse `kg.json`: they take the relations from the graph tensors, and `build_graph_view` takes every relation it
finds there, a key no `EdgeType` names included. So a new relation in the tensors would be trained and measured on
by an older version as an ordinary neighbour. These helpers pin what a default build exports today and what each
reader sees of a workspace, at this version (`tests/unit/test_training_reads.py`, `test_workspace_publish.py`) and, as
a script, at an older version's code (the old-reader check, `tests/fixtures/annotation_cases/README.md`).

**Nothing here imports the product code at import time**, so the script can put an older version's code first on
the path before it does. As a script (run it with ``python -I`` from outside both trees)::

    python -I tests/fixtures/relations_today.py build --code <tree> --fixture cases --workspace <dir>/cases
    python -I tests/fixtures/relations_today.py read  --code <tree> --workspace <dir>/cases

``build`` writes a workspace with ``<tree>``'s build from one of the two fixtures below, with the sources fixture's
budget; ``read`` prints, as JSON, what ``<tree>``'s readers see of a workspace, and exits 1 when any reader sees a
relation set other than `TODAY_RELATIONS` or refuses the workspace, or the list gives another fingerprint than the
workspace's own (`own_fingerprint`); ``add-unknown-relation`` is the negative control (`add_unknown_relation`), on a
copy of a workspace, which ``read`` must then report.

Module: tests/fixtures/relations_today.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]

#: `src.core.types.EdgeType`'s values at 348575cb (2026-12-20), copied, never derived: a later item that declares a
#: new value cannot widen this pin, and a relation of that value must not reach the tensors an older version trains on.
TODAY_EDGE_TYPES = frozenset({
    "gene_associated_with_disease", "gene_causes_disease", "phenotype_of_disease", "gene_has_phenotype",
    "is_a", "part_of", "has_subclass", "ortholog_of", "human_mouse_ortholog", "human_zebrafish_ortholog",
    "ortholog_in_group", "mouse_gene_has_phenotype", "gene_in_pathway", "pathway_involves_gene",
    "protein_interacts_with", "drug_targets_gene", "drug_treats_disease", "publication_mentions_gene",
    "publication_mentions_disease", "publication_supports_association", "patient_has_phenotype",
    "patient_diagnosed_with",
})

#: The relation keys (`graph_view.relation_key`, ``source|relation|target``) a default build of either fixture
#: exports to `edge_indices.pt` at 348575cb, as 4f634d2, 232fa6be and 768e217f do: five relations and their ``rev_``
#: twins. Every reader of a workspace below sees exactly these.
TODAY_RELATIONS = frozenset({
    "disease|is_a|disease", "disease|rev_is_a|disease",
    "phenotype|is_a|phenotype", "phenotype|rev_is_a|phenotype",
    "phenotype|phenotype_of_disease|disease", "disease|rev_phenotype_of_disease|phenotype",
    "gene|gene_associated_with_disease|disease", "disease|rev_gene_associated_with_disease|gene",
    "gene|gene_has_phenotype|phenotype", "phenotype|rev_gene_has_phenotype|gene",
})

#: The sources fixture's budget (tests/fixtures/sources/README.md), which the K00 fixture was built with.
BUDGET = {"feature_dim": 64, "generate_samples": True, "num_train": 200, "num_val": 50,
          "val_disease_fraction": 0.2, "sample_seed": 42}

FIXTURES = ("k00", "cases")


def fixture_files(which: str, fixtures: Path = REPO / "tests" / "fixtures") -> dict[str, Path]:
    """The four files a build of `which` reads: ``k00``, the store `4f634d2` wrote
    (`tests/fixtures/history/4f634d2/sources`, the sources fixture's bytes); ``cases``, the annotation cases
    (`tests/fixtures/annotation_cases`) with the sources fixture's two ontologies."""
    if which == "k00":
        store = fixtures / "history" / "4f634d2" / "sources"
        return {role: next((store / role).glob(f"*/{name}")) for role, name in (
            ("mondo", "mondo.obo"), ("hpo", "hp.obo"), ("phenotype_hpoa", "phenotype.hpoa"),
            ("genes_to_phenotype", "genes_to_phenotype.txt"))}
    if which == "cases":
        cases, sources = fixtures / "annotation_cases", fixtures / "sources"
        return {"mondo": sources / "mondo.obo", "hpo": sources / "hp.obo",
                "phenotype_hpoa": cases / "phenotype.hpoa",
                "genes_to_phenotype": cases / "genes_to_phenotype.txt"}
    raise ValueError(f"no fixture {which!r} ({', '.join(FIXTURES)})")


def build(files: Mapping[str, Path], target: Path, **budget: Any) -> Path:
    """A workspace at `target` built from `files` by the build importable here (`build_knowledge_graph`, path
    flags, as the 4f634d2 build job named a Datasets build), with `BUDGET` unless `budget` replaces it. The path
    flags win over the external directory at every version; it is named because `4f634d2`'s summary prints it."""
    from scripts.build_knowledge_graph import build_knowledge_graph

    build_knowledge_graph(
        Path(files["phenotype_hpoa"]).parent, Path(target), mondo_path=files["mondo"], hpo_path=files["hpo"],
        phenotype_hpoa_path=files["phenotype_hpoa"], genes_to_phenotype_path=files["genes_to_phenotype"],
        **{**BUDGET, **budget})
    return Path(target)


def tensor_relations(workspace: Path) -> list[str]:
    """The relation keys of the workspace's `edge_indices.pt`, as written (no reader's checks)."""
    import torch

    from src.kg.graph_view import relation_key

    tensors = torch.load(Path(workspace) / "edge_indices.pt", map_location="cpu", weights_only=True)
    return sorted(relation_key(key) for key in tensors)


#: The relation the negative control adds (`add_unknown_relation`): a name no `EdgeType` has, formed as a negative
#: relation's name would be (the kind `kg.json` and the tensors must not hold), and its ``rev_`` twin.
UNKNOWN_RELATION = ("phenotype|not_phenotype_of_disease|disease", "disease|rev_not_phenotype_of_disease|phenotype")


def add_unknown_relation(workspace: Path) -> None:
    """The negative control, in place: one edge of `UNKNOWN_RELATION` (phenotype 0 to disease 0) and its twin added
    to `edge_indices.pt`, and `split_manifest.json` bound to the new tensors again (its ``edge_indices`` digest), as
    a build that wrote such a relation would have bound it. `kg.json` and the dataset record are left as they are."""
    import hashlib

    import torch

    workspace = Path(workspace)
    tensors = torch.load(workspace / "edge_indices.pt", map_location="cpu", weights_only=True)
    one = torch.tensor([[0], [0]], dtype=torch.long)
    for key in UNKNOWN_RELATION:
        tensors[tuple(key.split("|"))] = one.clone()
    torch.save(tensors, workspace / "edge_indices.pt")
    manifest = json.loads((workspace / "split_manifest.json").read_text(encoding="utf-8"))
    manifest["artifacts"]["edge_indices"] = hashlib.sha256((workspace / "edge_indices.pt").read_bytes()).hexdigest()
    (workspace / "split_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


class _CheckpointReachedError(Exception):
    """Raised where measurement would read its checkpoint: every workspace check came before it."""


def read_relations(workspace: Path) -> dict[str, Any]:
    """What the readers importable here see of `workspace`'s relations:

    - ``training_input_read``: `scripts/train_model.py` `read_training_inputs` (manifest, tensors, both splits,
      dataset record), the relation keys of the graph it read;
    - ``measurement_input_read``: `scripts/measure_scorer.py` `read_measurement_inputs` for the generated
      ``val`` split and the ``disease`` protocol, stopped where it would read a checkpoint (there is none: nothing is
      trained), the relation keys of the graph it read; ``reached_the_checkpoint`` says every workspace check passed;
    - ``graph_view``: `build_graph_view` of the training read with the default rule (a Base's spec excludes nothing);
    - ``workspace_list``: `list_workspaces` over the workspace's parent: it reads no relation, so whether it lists
      the workspace trainable and with which fingerprint;
    - ``kg_json``: `KnowledgeGraph.read_json`, the relation names it parses (Load and the workspace check read it).
    """
    import torch

    from scripts import measure_scorer
    from scripts.train_model import read_training_inputs
    from src.api.services.server_lists import list_workspaces
    from src.kg.graph import KnowledgeGraph
    from src.kg.graph_view import build_graph_view, relation_key
    from src.kg.storage import file_storage

    workspace = Path(workspace)
    seen: dict[str, Any] = {}
    inputs = read_training_inputs(workspace)
    seen["training_input_read"] = sorted(relation_key(k) for k in inputs.graph.graph_data["edge_index_dict"])
    seen["graph_view"] = sorted(build_graph_view(inputs.graph.graph_data).relations)

    captured: dict[str, Any] = {}
    read_graph = file_storage.read_graph_artifacts
    read_checkpoint = measure_scorer._read_checkpoint

    def capture(*args: Any, **kwargs: Any) -> Any:
        captured["graph"] = read_graph(*args, **kwargs)
        return captured["graph"]

    def stop(*args: Any, **kwargs: Any) -> Any:
        raise _CheckpointReachedError()

    file_storage.read_graph_artifacts, measure_scorer._read_checkpoint = capture, stop
    try:
        measure_scorer.read_measurement_inputs(workspace / "no-checkpoint.pt", workspace, torch.device("cpu"),
                                               split="val", protocol="disease")
        reached = False
    except _CheckpointReachedError:
        reached = True
    finally:
        file_storage.read_graph_artifacts, measure_scorer._read_checkpoint = read_graph, read_checkpoint
    seen["measurement_input_read"] = {
        "reached_the_checkpoint": reached,
        "relations": sorted(relation_key(k) for k in captured["graph"].graph_data["edge_index_dict"])}

    listing = list_workspaces(environ={"SHEPHERD_WORKSPACES_ROOT": str(workspace.parent)})
    item = next((i for i in listing.items if i.name == workspace.name), None)
    seen["workspace_list"] = None if item is None else {
        "trainable": item.trainable, "dataset_fingerprint": item.dataset_fingerprint,
        "dataset_record": item.dataset_record.get("binding")}

    try:
        graph = KnowledgeGraph.read_json(workspace / "kg.json").kg
        seen["kg_json"] = sorted(graph.get_statistics()["edges_by_type"])
    except Exception as exc:  # an older parser's refusal of a relation it does not know: named, not quoted
        seen["kg_json"] = {"refused": type(exc).__name__}
    return seen


def own_fingerprint(workspace: Path) -> str:
    """The workspace's dataset fingerprint as its own files give it: its `split_manifest.json`'s SHA-256, which the
    workspace list reports at every version since `4f634d2`."""
    import hashlib

    return hashlib.sha256((Path(workspace) / "split_manifest.json").read_bytes()).hexdigest()


def problems(seen: Mapping[str, Any], fingerprint: str | None = None) -> list[str]:
    """Where `seen` (`read_relations`) differs from today: a reader that sees another relation set than
    `TODAY_RELATIONS`, a measurement read that did not reach the checkpoint, a list that does not offer the
    workspace for training (with `fingerprint`, under that fingerprint), or a `kg.json` parse of other relations."""
    today = sorted(TODAY_RELATIONS)
    out = [f"{reader} sees {seen[reader]}" for reader in ("training_input_read", "graph_view")
           if seen[reader] != today]
    measured = seen["measurement_input_read"]
    if not measured["reached_the_checkpoint"] or measured["relations"] != today:
        out.append(f"measurement_input_read: {measured}")
    listed = seen["workspace_list"]
    if not listed or not listed["trainable"] or (fingerprint and listed["dataset_fingerprint"] != fingerprint):
        out.append(f"workspace_list: {listed}")
    names = sorted({key.split("|")[1] for key in today if not key.split("|")[1].startswith("rev_")})
    if seen["kg_json"] != names:
        out.append(f"kg_json: {seen['kg_json']}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("build", "read", "add-unknown-relation"))
    parser.add_argument("--code", type=Path, required=True, help="the source tree whose code runs (a git archive)")
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--fixture", choices=FIXTURES, help="build: which fixture")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.code.resolve()))
    if args.command == "build":
        if args.fixture is None:
            parser.error("build needs --fixture")
        build(fixture_files(args.fixture), args.workspace)
        print(json.dumps({"built": str(args.workspace), "relations": tensor_relations(args.workspace)}))
        return 0
    if args.command == "add-unknown-relation":
        add_unknown_relation(args.workspace)
        print(json.dumps({"changed": str(args.workspace), "relations": tensor_relations(args.workspace)}))
        return 0
    seen = read_relations(args.workspace)
    found = problems(seen, fingerprint=own_fingerprint(args.workspace))
    from src.kg import graph_view  # which tree's code ran, as evidence

    print(json.dumps({"code": str(args.code), "loaded_from": graph_view.__file__, "seen": seen,
                      "problems": found}, indent=2, sort_keys=True))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
