# A synthetic source set: the four files a build reads

Small text files, one per source role, shaped like the real products and sized from the demo graph
(`scripts/setup_demo.py`, `build_demo_kg`). They go through the same acquisition (`scripts/acquire_sources.py`,
`src/kg/acquire.py`) and the same build as any downloaded file. They are not a demo pipeline and not a release of
any ontology.

| File | Role | What it holds |
|---|---|---|
| `mondo.obo` | `mondo` | 7 terms: the 5 demo diseases and 2 grouping terms, each disease with the OMIM and Orphanet xrefs the annotations use; `data-version: releases/2026-11-03` |
| `hp.obo` | `hpo` | 12 terms: the 10 demo phenotypes, the root and "Phenotypic abnormality", each with its `is_a`; `data-version: hp/releases/2026-09-01` |
| `phenotype.hpoa` | `phenotype_hpoa` | 24 annotation rows (one `NOT`), the current `database_id` header, `#version: 2026-09-02`; diseases named by OMIM and by ORPHA ids, so the MONDO mapping is exercised |
| `genes_to_phenotype.txt` | `genes_to_phenotype` | 21 rows for the 8 demo genes, today's `ncbi_gene_id` header; it declares no version, as the real file does not |

**The budget it supports.** Built with the demo's sample budget, `--generate-samples --num-train 200 --num-val 50
--val-disease-fraction 0.2 --sample-seed 42` (feature dim 64), the graph has 27 nodes (7 diseases, 12 phenotypes,
8 genes) and 69 edges, and the allocation puts 4 diseases in training and 1 in validation. Checked on 2026-11-29 with
the CLI build at the sources lane's head; the build lane proves it through the new build path.

**Who uses it.** The sources lane serves these bytes over its real-socket HTTP fixture
(`tests/integration/test_acquire_http.py`) and checks that each reaches `buildable` as its role; the build lane builds
a workspace from them; the integration lane reuses them for the CPU flow and the manual sheet. A resize is the build
lane's hand-off edit only (`docs/working/datasets-pipeline/INTERFACE_SPEC.md` §5.8).
