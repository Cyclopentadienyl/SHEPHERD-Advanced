# Files 4f634d2 wrote: a source store, a workspace's records and graph, a package record

*2026-12-19, KG K00 (the current-state inventory, `docs/working/KG_K00_INVENTORY.md`).* Synthetic. Every file here
was written by the code of commit `4f634d2` (2026-12-09), the revision the GB10 knowledge graph and Base model were
built at, from the four files of [`../../sources/`](../../sources/README.md). Nothing here was edited by hand. The
historical-load regressions read them with today's readers, so a later change to the receipt, the dataset record, the
manifest, the graph file or the package record that stops an older version's files from reading fails a test.

| Folder | What 4f634d2 wrote | Read by |
|---|---|---|
| `sources/` | The source store after one Get of the four files from an import folder: each file under `<role>/<sha256>/` with its receipt (`shepherd-source-receipt/1`, method `server_file`) | `tests/unit/test_source_store.py` |
| `workspace/` | Four of the workspace's files: `split_manifest.json` (schema 3, dataset fingerprint `fc3af7adba2b…`), `kg.provenance.json` (schema 1, origin `files`), `workspace_build.json` (schema 1) and `kg.json` (27 nodes, 69 edges). The tensors and sample files are not kept | `tests/unit/test_kg_provenance.py`, `tests/unit/test_workspace_build_record.py` |
| `package/` | The record of a workspace package carrying the four sources (`shepherd-package.json`, `shepherd-package/1`); its member files are not kept | `tests/unit/test_package_format.py` |

**How they were made.** On a `git archive 4f634d2` copy (not a git checkout, so the build record's code revision is
`unrecorded`), with `HOME` and `SHEPHERD_SETTINGS_FILE` in an empty scratch folder and no other `SHEPHERD_*` variable
set, from the copy's root:

```
python scripts/acquire_sources.py --sources-dir <S> mondo=<I>/mondo.obo hpo=<I>/hp.obo \
    phenotype_hpoa=<I>/phenotype.hpoa genes_to_phenotype=<I>/genes_to_phenotype.txt
python scripts/build_knowledge_graph.py --workspace <W>/k00hist \
    --mondo-path <S>/mondo/<sha>/mondo.obo --expect-sha256 mondo=<sha> \
    --hpo-path <S>/hpo/<sha>/hp.obo --expect-sha256 hpo=<sha> \
    --phenotype-hpoa-path <S>/phenotype_hpoa/<sha>/phenotype.hpoa --expect-sha256 phenotype_hpoa=<sha> \
    --genes-to-phenotype-path <S>/genes_to_phenotype/<sha>/genes_to_phenotype.txt \
    --expect-sha256 genes_to_phenotype=<sha> \
    --feature-dim 64 --generate-samples --num-train 200 --num-val 50 --val-disease-fraction 0.2 --sample-seed 42
python scripts/export_package.py --transfer-dir <T> --device <device of T> --name k00hist-4f6 \
    --contents workspace --workspace-dir <W>/k00hist --workspace-name k00hist \
    --fingerprint <sha256 of split_manifest.json> --sources-dir <S> \
    --source mondo=<sha> --source hpo=<sha> --source phenotype_hpoa=<sha> --source genes_to_phenotype=<sha>
```

`<I>` held copies of `tests/fixtures/sources`; `<S>`, `<W>` and `<T>` were empty folders. The build is named as the
4f634d2 build job named a Datasets build (path flags with `--expect-sha256`; `--source` came after 4f634d2), with
the sources fixture's budget. The files were then copied here unchanged, without the store's empty `.incoming`.
A build of the same files at `768e217f` writes the same manifest, record and graph bytes (only `built_at` differs).

**Never regenerated.** These are an older version's output: a later change that moves them is a change of what an
older version wrote, which never happens. A new format gets fixtures of its own beside these.
