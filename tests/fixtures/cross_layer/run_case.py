"""The cross-layer case: its files, its variants, a trace of a workspace at each exit, and the exits a test cannot run.

*2026-12-20, KG K01 commit 1* (BACKLOG 123; the K01-K03 design, revision 3, `CROSS_LAYER_CASE.md`). One hand-written
dataset followed through every exit (this folder's README). The head side runs in
`tests/integration/test_cross_layer_case.py`, which imports the helpers below. **Nothing here imports the product code
at import time**, so the script can put another version's code first on the path before it does, as
`tests/fixtures/relations_today.py` does. As a script (``python -I`` from an empty scratch folder outside both trees,
``HOME`` and ``SHEPHERD_SETTINGS_FILE`` in it)::

    python -I run_case.py files --out <dir>
    python -I run_case.py build --code <tree> --files <dir>/base --workspace <dir>/ws/xcase-base
    python -I run_case.py trace --code <tree> --workspace <dir>/ws/xcase-base
    python -I run_case.py train --code <tree> --workspace <dir>/ws/xcase-base
    python -I run_case.py rank --code <tree> --workspace <dir>/ws/xcase-base --checkpoint <last.pt> --out <dir>/rank
    python -I run_case.py read --code <tree> --workspace <dir>/ws/xcase-base [--store <S>] [--settings <file>]
    python -I run_case.py refuse-once --target <file> -- <script> [args ...]

``files`` writes the base files and the two variants (``base/``, ``swapped/``, ``qualifiers_removed/``, each with the
four files under their canonical names). ``build`` builds a workspace from a folder of four files with ``<tree>``'s
build (path flags, as the 4f634d2 build job named a Datasets build) and the case's budget. ``trace`` prints the
workspace at E2, E4, E5 and E6's matching phenotypes, in the case's letters. ``train`` trains a base and one disease
child on the CPU (`scripts/setup_demo.py`'s `train_demo_model`, the demo's sizes, one epoch) and prints the child's
``last.pt``. ``rank`` is E6 and E7a: the served ranking of Q1-Q3 and of each validation sample, the first case whose
target ranks 2nd or lower shown at Top-K = r - 1, its CSV and Markdown written to ``--out``, and Q1's CSV row for D1;
with no such case ("not exercised"), or another row than E7a's, it exits 1. ``read`` is E8's reads at ``<tree>``: the workspace list, training's and measurement's
input reads (`relations_today.read_relations`), the store (every role buildable) and the settings file (read as
written), a reader that refuses one of its problems in one line (K01 part 2, fix round 2, XL-7, 2026-12-21: it escaped
as a traceback). ``refuse-once`` runs a script with the first open of one file refused (EACCES), as the broken-read
variant needs (it needs no product code). Each prints JSON; exit 1 when a check of its own fails.

Module: tests/fixtures/cross_layer/run_case.py
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXPECTED = json.loads((HERE / "expected.json").read_text(encoding="utf-8"))
#: The case's letters and diseases (expected.json), both ways.
LETTERS: dict[str, str] = EXPECTED["letters"]
DISEASES: dict[str, str] = EXPECTED["diseases"]
_NAMES = {**{term: letter for letter, term in LETTERS.items()},
          **{term: name for name, term in DISEASES.items()}}
#: The four roles and the names the store and a build read them by.
FILES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
         "genes_to_phenotype": "genes_to_phenotype.txt"}
#: The case's build (the sources fixture's budget).
BUDGET = {key: EXPECTED["build"][key] for key in ("feature_dim", "num_train", "num_val",
                                                   "val_disease_fraction", "sample_seed")}
VARIANTS = ("base", "swapped", "qualifiers_removed")
#: phenotype.hpoa's data rows are lines 6-22; lines 8 and 10 are the two NOT rows.
_FIRST_ROW, _NOT_LINES = 6, (8, 10)


def label(value: Any) -> str:
    """A node or term in the case's letters (``A``, ``D1``, ``GENE1``); anything else as it is."""
    text = str(value)
    if text in _NAMES:
        return _NAMES[text]
    local = text.split(":", 1)[1] if text.count(":") >= 2 else text
    if local.startswith("hpo:"):  # a gene node (`hpo:GENE1`)
        return local[len("hpo:"):]
    return _NAMES.get(local, local)


def source_bytes(role: str, variant: str = "base") -> bytes:
    """One role's file of `variant`: the base files are this folder's (and the sources fixture's ``hp.obo``); the
    two variants change only phenotype.hpoa, made here from the base file, never kept as a second copy:
    ``swapped`` reverses the data rows (lines 6-22), ``qualifiers_removed`` empties column 3 of lines 8 and 10."""
    if variant not in VARIANTS:
        raise ValueError(f"no variant {variant!r} ({', '.join(VARIANTS)})")
    if role == "hpo":
        return (REPO / "tests" / "fixtures" / "sources" / "hp.obo").read_bytes()
    data = (HERE / FILES[role]).read_bytes()
    if role != "phenotype_hpoa" or variant == "base":
        return data
    lines = data.split(b"\n")
    assert lines[-1] == b"" and len(lines) == 23, "phenotype.hpoa is 22 lines, each ended by a newline"
    head, rows = lines[:_FIRST_ROW - 1], lines[_FIRST_ROW - 1:-1]
    if variant == "swapped":
        rows = rows[::-1]
    else:
        for line in _NOT_LINES:
            columns = rows[line - _FIRST_ROW].split(b"\t")
            assert columns[2] == b"NOT", (line, columns)
            columns[2] = b""
            rows[line - _FIRST_ROW] = b"\t".join(columns)
    return b"\n".join(head + rows + [b""])


def write_files(folder: Path, variant: str = "base") -> dict[str, Path]:
    """The four files of `variant` in `folder`, under the names a store and a build read; their paths by role."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for role, name in FILES.items():
        (folder / name).write_bytes(source_bytes(role, variant))
        out[role] = folder / name
    return out


def build(files: Mapping[str, Path], target: Path) -> Path:
    """A workspace at `target` from `files` by the build importable here, with path flags and the case's budget."""
    from scripts.build_knowledge_graph import build_knowledge_graph

    build_knowledge_graph(
        Path(files["phenotype_hpoa"]).parent, Path(target), mondo_path=files["mondo"], hpo_path=files["hpo"],
        phenotype_hpoa_path=files["phenotype_hpoa"], genes_to_phenotype_path=files["genes_to_phenotype"],
        generate_samples=True, **BUDGET)
    return Path(target)


def trace(workspace: Path) -> dict[str, Any]:
    """The workspace at the exits the head side reaches, in the case's letters: E2 (the ambiguous ID's edges, the
    counters, a mapping record), E3 (an evidence record), E4 (nodes, each relation's edges with their weights, the
    tensors' keys and counts, whether they hold a weight), E5 (each eligible disease's pool and k, the allocation,
    each sample a subset of its pool) and E6's matching phenotypes for Q1-Q3."""
    import torch

    from src.core.types import DataSource, NodeID
    from src.kg.graph import KnowledgeGraph
    from src.kg.graph_view import relation_key
    from src.kg.sample_generator import build_eligible_disease_profiles
    from src.reasoning.explanation_generator import find_matching_phenotypes

    workspace = Path(workspace)
    kg = KnowledgeGraph.read_json(workspace / "kg.json").kg
    nodes: dict[str, int] = {}
    genes = []
    types = {}
    for node in kg._nodes.values():
        nodes[node.node_type.value] = nodes.get(node.node_type.value, 0) + 1
        types[str(node.id)] = node.node_type.value
        if node.node_type.value == "gene":
            genes.append(label(node.id))
    edges: dict[str, list[list[Any]]] = {}
    is_a: dict[str, int] = {}
    for edge in kg._edges:
        kind = edge.edge_type.value
        edges.setdefault(kind, []).append([label(edge.source_id), label(edge.target_id), edge.weight])
        if kind == "is_a":
            source = types[str(edge.source_id)]
            is_a[source] = is_a.get(source, 0) + 1
    tensors = torch.load(workspace / "edge_indices.pt", map_location="cpu", weights_only=True)
    mapping = kg.get_node_id_mapping()
    back = {kind: {index: key for key, index in ids.items()} for kind, ids in mapping.items()}
    profiles = build_eligible_disease_profiles(kg, EXPECTED["build"]["min_phenotypes"])
    pools = {label(back["disease"][disease]): sorted(label(back["phenotype"][p]) for p in profile["phenotype_ids"])
             for disease, profile in profiles}
    samples = {split: json.loads((workspace / f"{split}_samples.json").read_text(encoding="utf-8"))
               for split in ("train", "val")}

    def disease_of(sample: Mapping[str, Any]) -> str:
        held = sample["disease_id"]
        return label(back["disease"][held] if isinstance(held, int) else held)

    def phenotypes_of(sample: Mapping[str, Any]) -> list[str]:
        return [label(back["phenotype"][p] if isinstance(p, int) else p) for p in sample["phenotype_ids"]]

    k: dict[str, list[int]] = {}
    for sample in samples["train"] + samples["val"]:
        k.setdefault(disease_of(sample), [])
        if len(sample["phenotype_ids"]) not in k[disease_of(sample)]:
            k[disease_of(sample)].append(len(sample["phenotype_ids"]))
    provenance = json.loads((workspace / "kg.provenance.json").read_text(encoding="utf-8"))
    queries = EXPECTED["E6"]["today"]["queries"]
    matches = {name: {disease: [label(term) for term in find_matching_phenotypes(
        NodeID(source=DataSource.MONDO, local_id=DISEASES[disease]),
        [LETTERS[letter] for letter in query["phenotypes"]], kg)] for disease in sorted(DISEASES)}
        for name, query in queries.items()}
    allocated = {split: sorted({disease_of(s) for s in samples[split]}) for split in samples}
    return {
        "E2": {"edges_from_the_ambiguous_id": sorted([s, t] for s, t, _ in edges.get("phenotype_of_disease", [])
                                                    if (s, t) in {("F", "D4"), ("G", "D4")}),
               "counters": provenance.get("counters"),
               "mapping_record": (workspace / "derived" / "mapping").exists()},
        "E3": {"evidence_record": (workspace / "derived" / "evidence").exists()},
        "E4": {"nodes": nodes, "genes": sorted(genes),
               "edges": {kind: sorted(found, key=lambda e: (e[0], e[1])) for kind, found in edges.items()},
               "is_a": is_a, "edges_total": sum(len(found) for found in edges.values()),
               "tensors": {relation_key(key): int(value.shape[1]) for key, value in tensors.items()},
               "tensors_hold_weights": any(value.dtype != torch.long or value.shape[0] != 2
                                           for value in tensors.values())},
        "E5": {"pools": dict(sorted(pools.items())), "k": {d: sorted(v) for d, v in sorted(k.items())},
               "allocated": allocated,
               "each_sample_a_subset_of_its_pool": all(
                   set(phenotypes_of(s)) <= set(pools[disease_of(s)]) for s in samples["train"] + samples["val"]),
               "train_and_val_disjoint": not set(allocated["train"]) & set(allocated["val"])},
        "E6": {"matching_phenotypes": matches},
        "provenance": provenance,
    }


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(workspace: Path) -> Path:
    """A base and one disease child, one epoch each on the CPU, at the demo's sizes, through the real trainer
    (`train_demo_model`); the child's ``last.pt``."""
    from scripts.setup_demo import train_demo_model

    return Path(train_demo_model(Path(workspace), num_epochs=1, device="cpu"))


def rank(workspace: Path, checkpoint: Path, out: Path) -> dict[str, Any]:
    """E6 and E7a (the case's §4): the whole served ranking of Q1-Q3 and of each validation sample in file order;
    the first case whose target's served rank r is 2 or lower, shown at Top-K = r - 1, its API body, CSV and
    Markdown written to `out` (explanations on and off); where the target is in each. None found: ``exercised``
    False, which the script reports as a failure, never a pass."""
    import csv
    import io
    from dataclasses import asdict

    from src.api.routes.diagnose import DiagnoseResponse, _candidate_body, _summary
    from src.core.types import PatientPhenotypes
    from src.inference.pipeline import build_served_pipeline
    from src.kg.graph import KnowledgeGraph
    from src.webui.components import diagnosis_panel

    workspace, out = Path(workspace), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    kg = KnowledgeGraph.read_json(workspace / "kg.json").kg
    back = {kind: {index: key for key, index in ids.items()} for kind, ids in kg.get_node_id_mapping().items()}
    cases = [(name, [LETTERS[x] for x in q["phenotypes"]], q["target"])
             for name, q in EXPECTED["E6"]["today"]["queries"].items()]
    for number, sample in enumerate(json.loads((workspace / "val_samples.json").read_text(encoding="utf-8"))):
        terms = [str(back["phenotype"][p] if isinstance(p, int) else p) for p in sample["phenotype_ids"]]
        terms = [term.split(":", 1)[1] if term.count(":") >= 2 else term for term in terms]
        held = sample["disease_id"]
        cases.append((f"val#{number}", terms, label(back["disease"][held] if isinstance(held, int) else held)))
    pipe = build_served_pipeline(workspace / "kg.json", checkpoint_path=str(checkpoint), data_dir=str(workspace),
                                 device="cpu")
    whole, chosen = {}, None
    for name, terms, target in cases:
        ranked = [label(c.disease_id) for c in pipe.rank(PatientPhenotypes(patient_id=name,
                                                                             phenotypes=terms)).candidates]
        served = ranked.index(target) + 1 if target in ranked else None
        whole[name] = {"target": target, "ranking": ranked, "served_rank": served}
        if chosen is None and served is not None and served >= 2:
            chosen = (name, terms, target, served)
    result: dict[str, Any] = {"checkpoint_sha256": sha256(checkpoint), "cases": len(cases),
                              "queries": {k: v for k, v in whole.items() if not k.startswith("val#")},
                              "exercised": chosen is not None}
    def answered(name: str, terms: list[str], top_k: int, explanations: bool) -> dict[str, Any]:
        """The served answer as the API sends it and the page exports it."""
        run = pipe.run(PatientPhenotypes(patient_id=name, phenotypes=terms), top_k=top_k,
                       include_explanations=explanations)
        body = {"result_kind": run.result_kind, "served_identity": run.served_identity.to_dict(),
                "phenotype_input": asdict(run.phenotype_input),
                "candidates": [_candidate_body(c, explanations, True) for c in run.candidates],
                "tie_policy": run.tie_policy, "result_schema_version": run.result_schema_version,
                "session_id": "cross-layer", "patient_id": name, "timestamp": "2026-12-20T00:00:00",
                "summary": None, "inference_time_ms": 1.0, "warnings": list(run.warnings)}
        body["summary"] = _summary(len(body["candidates"]), len(terms), run.phenotype_input, body["result_kind"])
        answer = DiagnoseResponse.model_validate(body).model_dump(mode="json")
        return {**answer, "_query_phenotypes": list(terms), "_explanations": explanations}

    # E7a: Q1's row for D1, shown by a cut at the whole ranking (explanations on).
    q1 = [LETTERS[x] for x in EXPECTED["E6"]["today"]["queries"]["Q1"]["phenotypes"]]
    whole_q1 = diagnosis_panel._build_results_csv(answered("Q1", q1, len(whole["Q1"]["ranking"]), True))
    row = next((r for r in csv.DictReader(io.StringIO(whole_q1)) if label(r["disease_id"]) == "D1"), None)
    result["csv_row_Q1_D1"] = None if row is None else {
        key: row.get(key) for key in EXPECTED["E7a"]["today"]["csv_row_Q1_D1"]}
    if chosen is None:
        return result
    name, terms, target, served = chosen
    top_k, target_id = served - 1, DISEASES[target]
    shown = {}
    for explanations in (True, False):
        answer = answered(name, terms, top_k, explanations)
        table = diagnosis_panel._build_results_csv(answer)
        report = diagnosis_panel._build_results_report_md(answer)
        tag = "on" if explanations else "off"
        (out / f"{name.replace('#', '_')}_k{top_k}_{tag}.csv").write_text(table, encoding="utf-8")
        (out / f"{name.replace('#', '_')}_k{top_k}_{tag}.md").write_text(report, encoding="utf-8")
        rows = list(csv.DictReader(io.StringIO(table)))
        shown[tag] = {"api_rows": [label(c["disease_id"]) for c in answer["candidates"]],
                      "csv_rows": [label(row["disease_id"]) for row in rows],
                      "target_in_csv": target_id in table,
                      "target_in_markdown_text": target_id in report}
    result["k_plus_1"] = {"case": name, "target": target, "served_rank": served, "top_k": top_k,
                          "whole_ranking": whole[name]["ranking"], "shown": shown}
    return result


def stopped(what: str, exc: BaseException) -> str:
    """**A reader's refusal as one of `read`'s problems, one line** (K01 part 2, fix round 2, the cross-layer
    step's XL-7; BACKLOG 123, 2026-12-21): what was read, then the refusal's type and its first line, the
    version's own words (an `ArtifactRefused` naming the file); a read the system refused by its type alone,
    never the system's text. It escaped as a traceback before (the exit status was right)."""
    if isinstance(exc, OSError):
        return f"{what}: the system refused a read ({type(exc).__name__})"
    first = next((line.strip() for line in str(exc).splitlines() if line.strip()), "")
    return f"{what}: {type(exc).__name__}" + (f": {first}" if first else "")


def read(workspace: Path, store: Path | None = None, settings: Path | None = None) -> dict[str, Any]:
    """E8's reads at the code importable here: what `relations_today.read_relations` sees (the list, training's
    and measurement's input reads, the graph view, `kg.json`), the store (each role's files, buildable or not)
    and the settings file (read as written, or why not). A reader that refuses is one of the problems
    (`stopped`), and the other reads go on."""
    sys.path.insert(0, str(HERE.parent))
    import relations_today

    seen: dict[str, Any] = {"relations": None, "problems": []}
    try:
        seen["relations"] = relations_today.read_relations(Path(workspace))
        seen["problems"] += relations_today.problems(
            seen["relations"], fingerprint=relations_today.own_fingerprint(Path(workspace)))
    except Exception as exc:  # noqa: BLE001 - any version's refusal, said in one line
        seen["problems"].append(stopped("the workspace's reads", exc))
    if store is not None:
        try:
            from src.kg import source_store

            seen["store"] = [{"role": e.role, "sha256": e.sha256[:12], "buildable": e.buildable,
                              "problem": e.problem is not None} for e in source_store.list_store(Path(store))]
            if not all(entry["buildable"] for entry in seen["store"]):
                seen["problems"].append("the store holds a file this version cannot build from")
        except Exception as exc:  # noqa: BLE001 - any version's refusal, said in one line
            seen["problems"].append(stopped("the store's listing", exc))
    if settings is not None:
        try:
            from src.config import deployment_settings

            read_file = deployment_settings.read_file(Path(settings))
            seen["settings"] = {"problem": read_file.problem, "applied": sorted(read_file.applied)}
            if read_file.problem:
                seen["problems"].append("the settings file is not read")
        except Exception as exc:  # noqa: BLE001 - any version's refusal, said in one line
            seen["problems"].append(stopped("the settings file's read", exc))
    return seen


def refuse_once(target: Path, script: Path, args: list[str]) -> int:
    """Run `script` (as ``__main__``) with the first open of `target` refused (EACCES), every later one allowed;
    its exit status. Patches `io.open`, `builtins.open`, `os.open` and `pathlib.Path.open`."""
    import builtins
    import io
    import pathlib
    import runpy

    wanted = os.path.realpath(target)
    state = {"refused": False}
    real = {"io": io.open, "path": pathlib.Path.open, "os": os.open}

    def refused(name: Any) -> None:
        try:
            hit = os.path.realpath(os.fsdecode(name)) == wanted
        except (TypeError, ValueError):
            hit = False
        if hit and not state["refused"]:
            state["refused"] = True
            raise PermissionError(errno.EACCES, "CROSS_LAYER_REFUSED_TEXT", str(target))

    def io_open(name: Any, *a: Any, **k: Any) -> Any:
        refused(name)
        return real["io"](name, *a, **k)

    def path_open(self: Any, *a: Any, **k: Any) -> Any:
        refused(self)
        return real["path"](self, *a, **k)

    def os_open(name: Any, *a: Any, **k: Any) -> Any:
        refused(name)
        return real["os"](name, *a, **k)

    builtins.open = io.open = io_open
    os.open = os_open
    pathlib.Path.open = path_open
    sys.argv = [str(script), *args]
    sys.path.insert(0, str(Path(script).resolve().parents[1]))
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            return exc.code or 0
        print(exc.code, file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("files", "build", "trace", "train", "rank", "read", "refuse-once"))
    parser.add_argument("--code", type=Path, help="the source tree whose code runs (a git archive)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--files", type=Path, help="build: a folder holding the four files")
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--target", type=Path, help="refuse-once: the file whose first open is refused")
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    args = parser.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    if args.command == "files":
        print(json.dumps({variant: {role: sha256(path) for role, path in
                                    write_files(args.out / variant, variant).items()} for variant in VARIANTS},
                         indent=2))
        return 0
    if args.command == "refuse-once":
        if args.target is None or not rest:
            parser.error("refuse-once needs --target and -- <script> [args ...]")
        return refuse_once(args.target, Path(rest[0]), rest[1:])
    if args.code is None:
        parser.error(f"{args.command} needs --code")
    sys.path.insert(0, str(args.code.resolve()))
    from src.kg import graph  # which tree's code runs, as evidence

    done: dict[str, Any] = {"code": str(args.code), "loaded_from": graph.__file__}
    if args.command == "build":
        done["built"] = str(build({role: args.files / name for role, name in FILES.items()}, args.workspace))
    elif args.command == "trace":
        done["trace"] = trace(args.workspace)
    elif args.command == "train":
        done["checkpoint"] = str(train(args.workspace))
    elif args.command == "rank":
        done["rank"] = rank(args.workspace, args.checkpoint, args.out)
        print(json.dumps(done, indent=2, sort_keys=True, default=str))
        expected = EXPECTED["E7a"]["today"]["csv_row_Q1_D1"]
        return 0 if done["rank"]["exercised"] and done["rank"]["csv_row_Q1_D1"] == expected else 1
    else:
        done["read"] = read(args.workspace, args.store, args.settings)
        print(json.dumps(done, indent=2, sort_keys=True, default=str))
        return 1 if done["read"]["problems"] else 0
    print(json.dumps(done, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
