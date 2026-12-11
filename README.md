# SHEPHERD-Advanced

Phenotype-driven diagnostic reasoning for rare disease. A graph neural network is pretrained on a
medical knowledge graph (HPO phenotypes, MONDO diseases, genes, pathways, cross-species orthologs)
by link prediction, then finetuned into task models that rank, from a patient's HPO terms,
candidate diseases, the patient's candidate genes, or similar patients of a reference cohort. A
path reasoner supplies the evidence chains a clinician can inspect beside a ranked disease.

> **Status:** research/engineering build. Not a certified medical device and not for autonomous
> clinical decision-making. Output is decision *support* for a qualified clinician.

## How it works

```
knowledge graph ──► base (link-prediction pretraining) ──► finetuned task models
                                                              │
patient HPO terms ──► the loaded task model ──────────────────┤
   │                    disease:          every disease of its graph view, ranked by the disease head
   │                    gene:             your candidate genes, model similarity mixed with exact hop distance
   │                    patients-like-me: a reference cohort's patients, ranked by similarity
   │
   └─► PathReasoner ──► evidence paths (phenotype → gene → disease) for the disease rows shown
```

One model is served at a time, and it serves its own task: switching task means loading another
model. A disease model ranks every disease of its graph view; nothing is gated by path discovery
and no shortest-path table is read. The gene task's shortest-path term is an exact hop distance
computed in process from the model's graph view. The path evidence explains a row without
changing its score or order. Nothing is served without a trained model. See
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the layered design and the design principles it
must satisfy.

## Requirements

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** for dependency management
- **Platforms:** Windows x86-64, Linux x86-64, Linux aarch64 (NVIDIA DGX Spark)
- **Hardware acceleration:** required to train and to serve a model; CUDA (NVIDIA) is currently the
  only supported backend. An unset or `auto` device means CUDA and is refused on a host without it; `cpu` (`--device cpu` for training, `SHEPHERD_DEVICE=cpu` for
  serving) is an explicit choice for development, recorded as such (deployment guide §4.8).

## Install

```bash
# Linux (x86 / ARM)
bash deploy.sh

# Windows
deploy.cmd
```

`deploy.sh` resolves the PyTorch/PyG stack for the detected platform and CUDA line, then runs
installation validation. Verify an existing environment at any time:

```bash
make validate          # or: uv run python scripts/validate_installation.py
```

## Run

```bash
bash launch_shepherd.sh                            # Linux, from any directory
bash launch_shepherd.sh --install-desktop-entry    # Linux: a desktop entry to start it by double click
launch_shepherd.cmd                                # Windows
```

Both start the FastAPI service with the Gradio dashboard mounted on it and open it in the
browser; on a computer where no browser can be opened they print the address to open instead,
and a second start opens the service already running rather than starting another (one whose
environment sets a deployment mode or a data location that service does not have says so and
opens nothing). **Nothing
needs to be set first** (since 2026-11-16): a start on this computer turns the
operator controls on for this machine, and the data locations are chosen in the dashboard's
⚙ Settings › Data locations, saved outside the repository and reused at the next start
([deployment guide §4.12](deployment-guide.en.md)): the Workspaces folder (every training and
test run needs it: it names the GPU lock, §4.11), the Results registry (the Test page's cohort
measurements and registration) and the Import folder. Until a folder is chosen only what needs it
is off, and the page says so. Settings › Stop service stops the service. A variable set where the
service starts still wins, for a systemd unit or a scripted start: `SHEPHERD_DEPLOYMENT_MODE`,
`SHEPHERD_WORKSPACES_ROOT`, `SHEPHERD_REGISTRY`, `SHEPHERD_INTAKE_DIR` (§4.12).

| | |
|---|---|
| Dashboard (Diagnosis; Research › Datasets, Training, Fine-tune, Test, Models; Settings) | http://127.0.0.1:8000/ui |
| API docs (Swagger) | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/health |

## Build a model

Two steps, in order. Full walkthrough with data sources and expected artifacts:
[`docs/TRAINING_PIPELINE_PLAYBOOK.md`](docs/TRAINING_PIPELINE_PLAYBOOK.md).

| Step | Command | Produces |
|---|---|---|
| 1. Knowledge graph | `scripts/build_knowledge_graph.py` | `kg.json`, `node_features.pt`, `edge_indices.pt` |
| 2. Train | a base on the dashboard's Research › Prepare › Training, then its task models on Research › Prepare › Fine-tune; or `scripts/train_model.py --workspace <name> --stage base` (or `--data-dir <workspace directory>`; a run names its workspace, none is assumed) run by the account that runs the service, which reads the Workspaces folder chosen in Settings › Data locations and takes the GPU lock it names (deployment guide §4.11; Ref: `SHEPHERD_WORKSPACES_ROOT`, which wins when set), then `--stage finetune` with `--task` and `--finetune-from` the base's checkpoint, adding `--frozen-parts graph_side` for the frozen-backbone control: the base's input module, encoder and LP head kept as they are, only the patient encoder and task head trained (research comparison Stage 9b; on the Fine-tune page, Graph backbone: Frozen, and listed as "Disease · frozen graph backbone") | `runs/<arch>/<run>/checkpoints/*.pt` |

There is no shortest-path step: no task model reads `shortest_paths.pt`, and neither does the
GB10 acceptance probe (`scripts/probe_deployment.py`, its `--m2-acceptance` run), which trains,
serves and measures task models on a workspace as it is built.

Artifacts live in their workspace, `<Workspaces folder>/<kg>/` (the folder chosen in Settings › Data
locations, suggested `~/SHEPHERD-data/workspaces`; deployment guide §4.12), keeping each knowledge graph's outputs separate from
the KG-independent models in `models/pretrained/`. See
[`docs/DIRECTORY_STRUCTURE.md`](docs/DIRECTORY_STRUCTURE.md).

> **There is no vector-index step.** Building a vector index used to be listed here. The vector-index
> subsystem has been detached from diagnosis — it is kept, implemented and tested, for planned
> natural-language and vector-mapping work, and is built with `make vector-index` when that work
> needs it. It is not part of building a model. See
> [`docs/RETRIEVAL_AND_CANDIDATE_DISCOVERY_FINDINGS.md`](docs/RETRIEVAL_AND_CANDIDATE_DISCOVERY_FINDINGS.md).

## Test a model

A checkpoint is tested on a registered test cohort version, from the CLI below or from the
dashboard's Research › Evaluate › Test, and its result is recorded beside it (provenance contract
M4; deployment guide §4.9). Run the commands as the account that runs the service: its shell
reads the data locations chosen in Settings › Data locations from the same saved file as the
service, so nothing needs to be set first (deployment guide §4.11). Two services need the
service's setting in the shell too: one started with `--settings-file` (name that file, Ref:
`SHEPHERD_SETTINGS_FILE`), and one given a location by a variable at start, such as the systemd
unit's `Environment=` lines (give the shell the same variable: each process reads its own). The
`<registry>` below must be the deployment's Results registry: registration and `--cohort` refuse
any other, and refuse while none is set. Step 2 takes the GPU lock the Workspaces folder names. A
variable set for a command wins over the saved value (Ref: `SHEPHERD_REGISTRY`,
`SHEPHERD_WORKSPACES_ROOT`).

| Step | Command | Produces |
|---|---|---|
| 1. Import a cohort | `scripts/import_cohort.py --registry <registry> --data-dir <workspace> --source <cases.json> --label <label> --role <role>`: a preview, then the same with `--commit <preview id>` | an immutable cohort version, mapped to one workspace's graph, in a registry outside the repository |
| 1b. Import a KG edge set | `scripts/import_cohort.py --kind kg_edges --registry <registry> --data-dir <workspace> --from-checkpoint <file> --label <label> --role test`, the role `train`, `val` or `test`: a preview, then the same with `--commit <preview id>` | an immutable KG edge set in the same registry: that part of the edge split the checkpoint was trained on, with its fixed link-prediction pairs (deployment guide §4.9); measured by `--mode kg_link_prediction` (step 2) |
| 1c. Keep a generated split | `scripts/import_cohort.py --kind generated --registry <registry> --data-dir <workspace> --label <label> --role val`, the role `train`, `val` or `test`: a preview, then the same with `--commit <preview id>` | an immutable generated split in the same registry: the workspace's own split, its samples and split manifest copied as written, identified by their digests and the generation definition, with the workspace's functional gene fixture of that split when it holds one (deployment guide §4.9); measured by `--mode disease`, and by `gene` or `patients_like_me` when it keeps the fixture (step 2) |
| 2. Measure | `scripts/measure_scorer.py --checkpoint <file> --data-dir <workspace> --mode disease --cohort <label> --registry <registry>`, with `--mode` (required) a protocol this build implements that the model's capabilities admit (today `disease`, `gene` or `patients_like_me`, each taking a model that carries its task head and measuring a patient cohort, a supplied cohort version or a generated split, and `kg_link_prediction`, taking a base or any finetune by its LP head and measuring a KG edge set) | a report, kept in the registry's report store; a KG edge set's run also keeps each pair's raw scores and its exposure (what the model's record says of the measured edges) |
| 3. Record | `--record` on step 2, or later `scripts/record_evaluation.py --report <report> --checkpoint <file>`, the command step 2 prints | a record in `evaluations.json` beside the checkpoint's resolved path, where the service reads it |
| 4. Export | `scripts/export_results.py --workspaces-root <root> --registry <registry> --format csv --output <file>`, run as the operator on the machine, each source named explicitly (several of each may be given) | every kept report and readable ledger record as CSV or JSON, one row per result and metric, with what its records say of the model, data, measurement, environment and exposure, and `unknown` naming what has no source (research comparison Stage 8; deployment guide §4.9) |

The Diagnosis page's "Model in use" card shows the loaded checkpoint's recorded results as a
state (how many, and for how many the runs under the same conditions differ); Research › Evaluate › Models lists them, each with its run, and API clients
read them through `GET /api/v1/evaluations/loaded-model`. Models' Results segment (research
comparison Stage 8b) lists every result of a model's family or of the workspace through step 4's
service (the workspace's with any result found in no listed workspace, counted in either scope),
compares up to five side by side and exports every one chosen or shown. The Test page measures a model as step 2
does, by a protocol this build implements, chosen among those its listed capabilities admit:
today one for each task head of a finetuned model, and the KG link-prediction measurement for a
base and every finetune, which measures a KG edge set (research comparison Stage 5; its report is
registered like any kept report since Stage 6, its record keeping the run's exposure; since Stage
7 the Test page offers the measurements that take the model and measure the chosen version's kind,
and the job runner chooses R10's evidence by that kind, so a KG edge set's run is given none). A
record it registers names the
mode of its report: the protocol of a new run (Disease, Gene, Patients-like-me or KG link
prediction), or a kept report's own mode, and is read by the kind of data it measured. A Mode C record, the model's own disease
ranking from before the tasks, is historical: kept Mode C reports and records are read by the
shared readers (policy rev 15), and since K8-6a no command writes one (`--mode` is required and
names a protocol; a checkpoint without a model spec, a ShepherdGNN history file, is refused).
Mode D, the served ranking Batch 3 measured, was removed in K7: its kept reports and records stay
readable, and a kept report registers by the general rules under its own mode (the same run's
report again answers `already_registered`). Since K8-6e.2 the Test and Models pages show a kept
Mode C or Mode D record, like any mode this build has no words for, as recorded: its own mode,
every metric by its recorded name and value, and its score semantics exactly as recorded.

## Development

The development tooling — pytest, ruff, mypy, import-linter — is in the `dev` extra, which
`deploy.sh` does **not** install: it syncs runtime dependencies only. On a machine that has only
been deployed, install them first, or `make check` stops at `lint-imports` with `import-linter is
not installed`:

```bash
uv sync --inexact --extra dev
```

`--inexact` matters: it stops uv removing the out-of-lock PyG native extensions and `cuvs-cu13`
simply for being extraneous, which is how `deploy.sh` installs them. (It is not an unconditional
guarantee — a package that conflicts with a project dependency can still be replaced.) `deploy.sh`
and `deploy.cmd` sync with `--inexact` for the same reason.

```bash
make check          # the gate: lint-imports + test-unit
make test           # full suite      make test-unit / make test-integration
make lint-imports   # layered-architecture check
```

Run `make help` for every target. Optional local hooks: `uv run pre-commit install`.

**`make check` is the gate** and is expected to pass. It contains only checks that are green on the
current tree, so a red result means something you changed.

`make lint-imports` enforces the layered architecture mechanically (`.import-linter.ini`): a lower
layer may never import a higher one, and the WebUI may not import the training stack directly. These
rules were documented as "enforced" long before anything ran them; they are now actually checked.

**Known-red commands.** These are useful for measuring debt, but they do **not** pass today and are
deliberately excluded from `make check`:

| Command | Current state |
|---|---|
| `make lint` (ruff) | large pre-existing backlog; most findings are auto-fixable via `make format`, but that rewrites annotations across `src/` and needs its own reviewed change |
| `make typecheck` (mypy `--strict`) | large pre-existing backlog; the codebase predates any type gate |
| `make test-integration` | passes on the development container, but has not been demonstrated green across all supported platforms; promoting it into `check` is a separate, measured decision |

Clearing these backlogs is tracked as separate work. They were not silenced with blanket ignores:
a check that passes without checking anything is worse than one that honestly reports debt.

Tests are invoked as `python -m pytest` so the repository root stays on `sys.path` and
`import src...` resolves without an editable install. Tests that need optional dependencies
(torch, gradio, fastapi, cuVS) skip cleanly when those are absent.

## Documentation

Start here for the living documents:

| Document | Contents |
|---|---|
| [`ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Layered design, scoring model, design principles |
| [`DIRECTORY_STRUCTURE.md`](docs/DIRECTORY_STRUCTURE.md) | Where artifacts live and why |
| [`TRAINING_PIPELINE_PLAYBOOK.md`](docs/TRAINING_PIPELINE_PLAYBOOK.md) | End-to-end build walkthrough |
| [`CONFIG_AUTHORITY.md`](docs/CONFIG_AUTHORITY.md) | Which module owns which configuration, and why |
| [`RETRIEVAL_AND_CANDIDATE_DISCOVERY_FINDINGS.md`](docs/RETRIEVAL_AND_CANDIDATE_DISCOVERY_FINDINGS.md) | Findings on candidate discovery (the BFS gate, gone from serving since K8-4), retrieval and the vector-index subsystem |
| [`DISEASE_SCORER_POLICY.md`](docs/DISEASE_SCORER_POLICY.md) | Decision record: what ranks disease candidates, and the role of the shortest-path signal |
| [`SP_SCORE_GUIDE.md`](docs/SP_SCORE_GUIDE.md) | **For clinicians:** what the shortest-path score means, and when it should and should not be consulted |
| [`GNN_ARCHITECTURE_NOTES.md`](docs/GNN_ARCHITECTURE_NOTES.md) | Survey of GNN encoder options (2026-05-14, with dated notes); the reference encoder is GATv2 |
| [`module_dependencies.md`](docs/module_dependencies.md) | Inter-module dependency map |

[`docs/README.md`](docs/README.md) indexes **every** Markdown document in the repository and labels
each one **Living**, **Dated snapshot**, or **Archived** — several documents under `docs/` are
point-in-time reports that are deliberately not kept current, and the index is how you tell which
is which. It also lists the validation and diagnostic scripts that nothing runs automatically.

Project-level planning documents (`medical-kg-blueprint.md`, `medical-kg-todo.md`,
`deployment-guide.md`) stay at the repository root and are referenced from several documents by
path.

## Licence

**No open-source licence is granted.** The repository is public for transparency and review, not
for redistribution — see [`LICENSE`](LICENSE).

This is a decision, not a gap. The project is built for one deploying institution and tailored to
that deployment, so attaching an open-source licence to it before anyone has asked to use it would
grant rights nobody requested. If you want to use or collaborate on this project, open an issue —
the licence will be chosen then.

`pyproject.toml` previously declared MIT while `LICENSE` was empty, announcing a grant that had
never been made. It now declares no licence at all.
