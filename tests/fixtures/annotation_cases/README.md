# Annotation cases: one row, or pair of rows, per kind of evidence today's graph cannot tell apart

*2026-12-20, ahead of KG K01–K03* (the owner: "負向與零觀察證據請提前建立回歸測試，K03 必須確保舊版訓練及測量不會誤用新增關係";
`docs/working/KG_K00_INVENTORY.md` §7 items 2, 4 and 12; Codex's R9 review, "最優先的資料問題"). Synthetic. Two
annotation files, written by hand for these tests, that a build reads with the sources fixture's ontologies
([`../sources/mondo.obo`](../sources/README.md) and `hp.obo`, whose terms and xrefs they use). Not an HPO release.

| File | Role | What it holds |
|---|---|---|
| `phenotype.hpoa` | `phenotype_hpoa` | 21 rows (3 `NOT`), the sources fixture's header, `#version: 2026-12-20`; the cases below, for the five diseases of `mondo.obo` |
| `genes_to_phenotype.txt` | `genes_to_phenotype` | 7 rows: six of five genes whose diseases map, and `NOMAPGENE`, whose only disease (`OMIM:999999`) maps to nothing |

## The cases, and what today's parser and default build make of them

Each `phenotype.hpoa` row has reference `PMID:0000001`, evidence `PCS`, aspect `P`. "Edge" is the
`phenotype_of_disease` edge's weight in `kg.json` (none: no edge). The same at `4f634d2`, `232fa6be`, `768e217f` and
348575cb: the parser, builder, graph file and graph view are byte-identical across them.

| Case | Disease (MONDO) | Phenotype | Row(s): qualifier, frequency | Edge today |
|---|---|---|---|---|
| Explicit NOT, no positive row | Dravet `OMIM:607208` (0011073) | HP:0000256 | `NOT`, empty | none; counted in `rows_skipped_negated` |
| Excluded | Rett `OMIM:312750` (0010582) | HP:0002069 | `HP:0040285` | 0.005 |
| 0/n | Rett | HP:0002311 | `0/7` | 0.0 |
| 0 % | Rett | HP:0000486 | `0%` | 0.0 |
| 0.5 % | Rett | HP:0001290 | `0.5%` | 0.005, as Excluded |
| 1/200 | Rett | HP:0000256 | `1/200` | 0.005, as Excluded |
| Low positive | TSC `OMIM:191100` (0010730) | HP:0002069 | `1/50` | 0.02 |
| Very rare | TSC | HP:0002311 | `HP:0040284` | 0.02 |
| Missing | TSC | HP:0000486 | empty | 1.0 |
| Unparsable | TSC | HP:0001290 | `Frequent` (a word) | 1.0 |
| True 100 % | TSC | HP:0002360 | `100%` | 1.0, as missing |
| 12/12 | Achondroplasia `OMIM:100800` (0007037) | HP:0002069 | `12/12` | 1.0, as missing |
| Conflict, NOT first | Achondroplasia | HP:0000729 | `NOT`, empty; then `HP:0040282` | 0.55, the NOT dropped |
| Conflict, positive first | Achondroplasia | HP:0000486 | `HP:0040283`; then `NOT`, empty | 0.1, the NOT dropped |
| One pair, two sources | CDKL5 (0012091) | HP:0002311 | `OMIM:300672` `0/5`; then `ORPHA:1934` `HP:0040281` | 0.0, the first row's; the second dropped, counted nowhere; 0.9 with the rows swapped |
| Gene with no mapped disease | — | HP:0002360 | `NOMAPGENE`, `OMIM:999999` | no gene node, no `gene_has_phenotype` edge, no count |

Three control rows (Dravet HP:0001250 `HP:0040281` and HP:0001263 `HP:0040282`; CDKL5 `ORPHA:1934` HP:0001250
`HP:0040281`) give Dravet and CDKL5 the two phenotypes synthesis needs, so all five diseases are eligible. With the sources fixture's budget (`--generate-samples --num-train 200
--num-val 50 --val-disease-fraction 0.2 --sample-seed 42`, feature dim 64) the graph has 24 nodes (7 diseases,
12 phenotypes, 5 genes) and 45 edges, and the allocation puts 4 diseases in training and 1 in validation. Its
`kg.json` is `e885711a9bcd…` and its dataset fingerprint `253ebeb48cd3…` (with `node_features.pt` as an x86_64 host
draws it), at all four versions.

**Who reads it.** `tests/unit/test_data_pipeline.py` (`TestTheEvidenceKindsTodaysGraphCannotTellApart`: one pin per
case at the parser and the build, and the strict xfail for one pair's row order, which stays one through K03);
`tests/unit/test_workspace_publish.py` (the pinned graph and relations: invariants K01–K03 keep, K03 keeping the
first-row rule, BACKLOG 125; the pinned dataset fingerprint: a pin that detects change, moved only in a recorded
change, which no K01–K03 step makes on these files, BACKLOG 123, 124 and 125, 2026-12-20);
`tests/unit/test_training_reads.py` (what every reader sees of its relations). The helpers are
`tests/fixtures/relations_today.py`. A new case changes the pinned digests: add it with them, in one
recorded change.

## The old-reader check (scripted)

A test cannot import an older version's code beside this one, so this check is a script. It builds a workspace with
one version's code and reads it with another's: training's input read (`scripts/train_model.py`
`read_training_inputs`), measurement's (`scripts/measure_scorer.py` `read_measurement_inputs`, up to its checkpoint
read: nothing is trained), `build_graph_view`, the workspace list and `kg.json`'s parse. It exits 1 when any of them
sees other relations than today's ten, or refuses the workspace, or when the list gives another fingerprint than the
workspace's own (its `split_manifest.json`'s SHA-256; 2026-12-20, the first probe's F6). Its head side is
`test_training_reads.py::test_every_reader_of_a_default_build_sees_exactly_todays_relations`. It does not cover import
or load, which Codex R9's triage row 5 also names (the first probe's F5): they are left to K03's acceptance (BACKLOG
125).

From an empty scratch folder `<S>`, outside the repository, with the project's interpreter, `HOME` and
`SHEPHERD_SETTINGS_FILE` in `<S>`, and `<R>` this checkout:

```
for c in HEAD 4f634d2 232fa6be 768e217f; do mkdir -p <S>/arch/$c; git -C <R> archive $c | tar -x -C <S>/arch/$c; done
for f in k00 cases; do
  python -I <R>/tests/fixtures/relations_today.py build --code <S>/arch/HEAD --fixture $f --workspace <S>/ws/$f
  for c in HEAD 4f634d2 232fa6be 768e217f; do
    python -I <R>/tests/fixtures/relations_today.py read --code <S>/arch/$c --workspace <S>/ws/$f
  done
done
```

Each `read` prints what it saw and `"problems": []`, exit 0. The negative control: on a copy of a workspace,
`python -I <R>/tests/fixtures/relations_today.py add-unknown-relation --code <S>/arch/HEAD --workspace <copy>` adds
one `not_phenotype_of_disease` edge and its twin to the tensors and binds the manifest to them again; each version's
`read` of the copy then reports the relation and exits 1. K03 reruns the check on workspaces its own default build
wrote: every `read` must still exit 0.
