# External Data Directory

The four source files a knowledge-graph build reads, where they come from, and how a build takes them.

> *2026-12-09 (DLU):* **nothing reads this folder unless you name it.** The files are kept in the source files folder
> (Settings › Data locations, suggested `~/SHEPHERD-data/sources`), and a build names each one: `--source ROLE=SHA256`
> (the stored file, as Datasets › Sources lists it), its path flag, or `--external-dir DIR` for a folder holding the
> two annotation files. Until then `--external-dir` defaulted to this folder. Its contents stay git-ignored.

> *2026-11-29 (the Datasets round; checked on `claude/datasets-pipeline`, stacked on `claude/ops-wiring-and-ui-ux`,
> not merged into `main`):* this page used to link the HPO annotation download page for the two annotation files and
> said the ontologies were downloaded automatically. It now names the one list of sources,
> `src.ontology.settings.DEFAULT_ONTOLOGY_SOURCES`, and the source files folder that `scripts/acquire_sources.py` gets
> the files into, and says how a build takes them. A build no longer rebuilds an existing `--workspace`: each build is
> a new name.

**Prerequisites**: this assumes you have already run `./deploy.sh` (Linux) or
`deploy.cmd` (Windows). The deploy script uses uv to create `.venv/` with all
dependencies from `uv.lock`. The `python` invocations below resolve to that
`.venv/` interpreter.

## The four source files

A build reads one file per **role** (`src.config.kg_sources.SOURCE_ROLES`). Where each comes from by default is the one
list `src.ontology.settings.DEFAULT_ONTOLOGY_SOURCES`, which the command line, the dashboard's service and the build's
own download share; the URLs are tried in the order given.

| Role | File | Default URLs (`DEFAULT_ONTOLOGY_SOURCES`) | What it holds |
|------|------|------------------------------------------|---------------|
| `mondo` | `mondo.obo` | `https://purl.obolibrary.org/obo/mondo.obo`, then `.../mondo.owl` | MONDO, the disease ontology |
| `hpo` | `hp.obo` | `https://purl.obolibrary.org/obo/hp.obo`, then `.../hp.owl` | HPO, the phenotype ontology |
| `phenotype_hpoa` | `phenotype.hpoa` | `https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa` | Phenotype-disease annotations (286,651 rows in the file fetched on 2026-11-29, `#version: 2026-09-02`) |
| `genes_to_phenotype` | `genes_to_phenotype.txt` | `https://purl.obolibrary.org/obo/hp/hpoa/genes_to_phenotype.txt` | Gene-phenotype and gene-disease links (333,983 rows in the file fetched that day) |

Each PURL redirects through github.com to the release's asset (three hops). On 2026-11-29 the four OBO and
annotation files were 53.4 MB (MONDO `releases/2026-11-03`), 10.9 MB (HPO `hp/releases/2026-09-01`), 35.8 MB
(`phenotype.hpoa`, `#version: 2026-09-02`) and 20.8 MB (`genes_to_phenotype.txt`, which declares no version): about
121 MB in all (MB = 10^6 bytes). A deployment that must fetch them elsewhere changes a role's URLs in its settings,
not in this file: which URL a role is fetched from is `load_ontology_settings`'s four layers
(`docs/CONFIG_AUTHORITY.md`), and an in-house mirror is admitted through `ontology.allowed_hosts` in
`configs/deployment.yaml`.

## Getting them: the source files folder and `scripts/acquire_sources.py`

The source files folder holds each file once, by its content, with a receipt of how it was obtained. Choose it in
Settings › Data locations ("Source files folder"), or set `SHEPHERD_SOURCES_DIR` for a start from the command line:
an existing directory outside the repository, neither inside nor around the workspaces folder or the results registry.
Then:

```bash
python scripts/acquire_sources.py --sources-dir /srv/shepherd/sources \
    mondo=default hpo=default phenotype_hpoa=default genes_to_phenotype=default
```

- **`ROLE=SOURCE`**, one or more: `default` (the role's configured URLs, read once at the start), an `http`/`https`
  URL with no user name, password, query or fragment (repeat the role for fallbacks, tried in order, at most four), or
  the absolute path of a file you placed somewhere, which is copied, read once while hashed, and never moved.
- **Each file is checked as its role before it is kept**, by the build's own reader (an ontology by the loader with
  its role and imports checks; an annotation file by the parser's scan, which needs at least one row with an `HP:`
  term), and kept only when a build could read it, at
  `<sources-dir>/<role>/<sha256>/<file name>` with `receipt-<UTC time>-<job id>.json` beside it: how it was
  obtained, from where (the redirect hops without any signed query), when, what it declares as its version, and the
  check it passed. The same bytes obtained twice are one file with two receipts; a file is never replaced.
- **Exit status**: 0 every file kept; 1 a file was not kept (the others were, and the output says why for each); 2 an
  argument or a settings error, nothing done; 130 cancelled (Ctrl-C), with nothing more kept and the job's staging
  under `<sources-dir>/.incoming/` removed.

The dashboard's Datasets page gets the files through the same code; its view for that is being built and is not on
this branch yet.

## Building from them

A build names each file. The shortest way is by its role and digest, as Datasets › Sources lists it; the file is
found in the source files folder in effect (Settings › Data locations, or `SHEPHERD_SOURCES_DIR` set for the command)
by the lookup the Datasets build uses, and read against that digest:

```bash
python scripts/build_knowledge_graph.py --workspace ~/SHEPHERD-data/workspaces/hpo_2026_09 \
    --source mondo=<sha256> --source hpo=<sha256> \
    --source phenotype_hpoa=<sha256> --source genes_to_phenotype=<sha256> \
    --generate-samples --num-train 10000 --num-val 2500 --val-disease-fraction 0.2
```

Or by path, with `--expect-sha256`, the digest it was chosen by (the folder holding it is named by that digest):

```bash
S=/srv/shepherd/sources
python scripts/build_knowledge_graph.py \
    --workspace /srv/shepherd/workspaces/hpo_2026_09 \
    --mondo-path $S/mondo/<sha256>/mondo.obo \
    --hpo-path $S/hpo/<sha256>/hp.obo \
    --phenotype-hpoa-path $S/phenotype_hpoa/<sha256>/phenotype.hpoa \
    --genes-to-phenotype-path $S/genes_to_phenotype/<sha256>/genes_to_phenotype.txt \
    --expect-sha256 mondo=<sha256> --expect-sha256 hpo=<sha256> \
    --expect-sha256 phenotype_hpoa=<sha256> --expect-sha256 genes_to_phenotype=<sha256> \
    --generate-samples --num-train 10000 --num-val 2500 --val-disease-fraction 0.2
```

- **`--workspace` must not exist.** The build writes into a hidden staging folder beside it, checks the workspace
  whole, and publishes it under that name in one step that never replaces anything. An existing folder, even an
  empty one, is refused before anything is read; a rebuild is a new name.
- **`--expect-sha256 ROLE=HEX`** (repeat per role): a file whose bytes are not those is refused and nothing is
  published. The build's record, `kg.provenance.json`, holds the same four digests as the source store, so each
  workspace's sources are found again by digest.
- **The sample budgets must cover every disease allocated to each side**, a number known only once the graph is
  built. On the files of 2026-11-29, with `--val-disease-fraction 0.2`, 8,442 diseases went to training and 2,111 to
  validation, so `--num-train 200 --num-val 50` (the demo's budget) was refused: "--num-train=200 cannot cover 8442
  allocated diseases; every allocated disease must receive at least one sample. Nothing was written." The build
  above (10,000 and 2,500, at that fraction) built 57,279 nodes and 619,826 edges in about a minute on a CPU
  container. *(2026-11-30: since the T08 fix that gives each refusal its field, the same refusal reads "--num-train
  is 200, which cannot cover the 8,442 diseases allocated to training. Every allocated disease must receive at least
  one sample."; the Datasets page names the field "Train samples" instead.)*

The deployment guide (§4.5) has the build's other flags, its exit codes and what each refusal means.

## A folder of annotation files named by hand (`--external-dir`)

Still supported, for any folder you name. Put `phenotype.hpoa` and `genes_to_phenotype.txt` (from the URLs above) in
it and build with `--external-dir`; without `--mondo-path`/`--hpo-path` (or `--source`) the ontologies are chosen
among the configured ontology roots and the ontology cache, or downloaded into that cache, which writes no receipt:

```bash
python scripts/build_knowledge_graph.py \
    --workspace ~/SHEPHERD-data/workspaces/<a new name> \
    --external-dir <the folder holding the two files> \
    --generate-samples --num-train <training samples> --num-val <validation samples>
```

`--workspace` must name a folder that does not exist. The budgets have no default: each must cover every allocated
disease (above). The annotation files are updated by the HPO project; to use a new release, get it and build a new
workspace.

This directory is gitignored: data files are not version controlled.

---

## Currently Supported Data Sources

The KG build pipeline uses per-source parsers under `src/data_sources/`.
Each parser converts an external file format into a normalised
`List[Dict[str, Any]]` that `src/kg/builder.py` then assembles into the
graph. Adding a new data source means writing a new parser; the builder
and downstream pipeline do not need to change.

| Data Source | Parser | Status | Notes |
|-------------|--------|--------|-------|
| **HPO annotations** (`phenotype.hpoa`, `genes_to_phenotype.txt`) | `src/data_sources/hpo_annotations.py` | ✅ Active | Drives the current production pipeline (52K nodes / 494K edges from real HPO data) *(2026-11-29: built from the releases current that day, 57,279 nodes and 619,826 edges)* |
| **HPO / MONDO ontologies** | `src/ontology/loader.py` | ✅ Active | Auto-downloaded; no manual file placement needed *(2026-11-29: that download into the ontology cache stays for the command line and writes no receipt; `scripts/acquire_sources.py` gets them into the source files folder with a receipt, above)* |
| **PubMed** literature edges | `src/data_sources/pubmed.py` | ⏸️ Frozen | Implementation present but not wired into builder; literature integration is deferred (see `medical-kg-todo.md`) |
| **Ortholog** mappings (mouse, zebrafish) | `src/data_sources/ortholog.py` | ⏸️ Reserved | Interface defined; cross-species inference is a Phase 3 feature |
| **PrimeKG** (Harvard Dataverse `kg.csv`) | — | 🔜 Planned | Tracked in `docs/Repair/REPAIR_CHECKLIST.md` L206; integration requires extending `NodeType` / `EdgeType` enums and writing a new parser following the `hpo_annotations.py` pattern |
| **DisGeNET**, **ClinVar**, **Orphanet**, **GO**, **Reactome** | — | 📋 Backlog | Listed in `medical-kg-blueprint.md`, its data sources table (第1層, 1.1; priorities P0-P1); no parser yet |

### Adding a new data source

The recommended pattern is to follow `hpo_annotations.py`:

1. Create `src/data_sources/<source_name>.py` exposing a parser class.
2. Each `parse_*()` method returns `List[Dict[str, Any]]` matching the
   key schema expected by the relevant `KnowledgeGraphBuilder.add_*`
   method (see docstrings on those methods).
3. Wire it into the build, `src/kg/workspace_build.py` (`_build_into`), as another step;
   `scripts/build_knowledge_graph.py` is a thin entry over it since 2026-11-29.
4. Do **not** import `src/kg/*` from within the parser — it should stay
   format-translation-only. The data dict is the contract.

This keeps the parser ⇄ builder boundary clean (data coupling only)
and allows each new source to be added without touching the GNN
training / inference path.
