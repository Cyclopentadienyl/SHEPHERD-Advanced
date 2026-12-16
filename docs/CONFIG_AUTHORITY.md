# Config Authority — Decision Record

**Status:** Accepted (2026-07). Supersedes the unused `HyperparameterManager`.

## Decision — Model B + B-lite

**Runtime configuration authority stays with the per-concern dataclasses:**

| Concern | Authority | Location |
|---|---|---|
| Training runtime | `TrainerConfig` | `src/training/trainer.py` |
| Inference runtime | `PipelineConfig` | `src/inference/pipeline.py` |
| Model architecture | `ModelSpec` (the model spec a bundle checkpoint records); the reference recipe for lifecycle defaults | `src/models/bundle/spec.py`; `src/config/recipe.py` |

*Model architecture (corrected at K7, 2026-10-29):* the model spec has been the architecture's
authority since K1: every model bundle is rebuilt from the spec its checkpoint records, through
the one builder. `ShepherdGNNConfig` (`src/models/gnn/shepherd_gnn.py`) describes only the
ShepherdGNN path, which stays for history files until K8. *(K8, 2026-11-08: that path is gone.
Its settings left `TrainConfig` in K8-7, and `ShepherdGNNConfig` with
`src/models/gnn/shepherd_gnn.py` in K8-10; the model spec is the architecture's only authority.)*

- **No central `HyperparameterManager`.** `src/config/hyperparameters.py` is **removed**: it
  was never on the live runtime path (only re-exported from `config/__init__.py` and exercised
  by a smoke test), and its spec had drifted from the dataclasses actually used — a second,
  unsynchronised source of truth.
- **B-lite (later PR):** the one genuinely shared config concern is the ~50-field training
  parameter set duplicated across the API `TrainingStartRequest`, the WebUI
  `_collect_config`/widgets (and the brittle positional `SEED_PARAM_INDEX`), and `TrainerConfig`.
  It will be consolidated into a **lightweight training field-spec** module
  (names / types / defaults / ranges / descriptions) that the API and WebUI *derive* from —
  **not** by resurrecting a heavyweight manager.
  - *Note (2026-10-28, K6):* the WebUI form this paragraph names is gone. `_collect_config`, its
    widgets and `SEED_PARAM_INDEX` were deleted with the ShepherdGNN form; the Training page's base
    form offers the reference recipe's base settings (`src/config/recipe.py` `BASE`), each checked
    by the field spec's `value_problem` (`src/config/training_fields.py`), the check the job
    runner's start makes again. The record above is left as written.
  - *Note (2026-11-09):* PR-4 is partly done (4a–4c, see Rollout). `src/config/training_fields.py`
    is the one lightweight training field-spec (names / types / defaults / ranges / descriptions).
    The surfaces still write their own constraints, and parity tests assert they agree with the
    spec (guard, not derive); the job runner's start check, the Training page's base form and the
    Fine-tune page check values with its `value_problem`. The record above is left as written.
  - *Note (2026-11-12, ops-wiring round A1a):* what a new run takes is stated once
    (`src/utils/run_plan.py` `new_run_settings`, the training process's rule) and judged by one
    check (`new_run_problem`: the settings a run does not read, each value by `value_problem`,
    the rules across settings), which the training process and the job runner's starts make
    alike. The API's `TrainingStartRequest` is a thin projection of it: it offers every setting
    a new base reads, checks each value first by `value_problem` (strictly, in its words) and
    **derives its bounds from the field spec** (`FieldSpec.valid`, for the schema); the parity
    tests still compare the two. The rules across settings are data in the spec
    (`CROSS_FIELD_RULES`) with one evaluator (`cross_field_problems`), which that check and a
    branch's plan (on what it changes) call; the Trainer refuses the onecycle rule in the same
    sentence. The WebUI's base form and Fine-tune page still offer part of the settings and
    check values with `value_problem`; the rules across settings are judged at the start (the
    pages follow in B1 and B2).
  - *Note (2026-11-12, checkpoint A's verification):* `TrainingStartRequest` now carries every
    learning setting the field spec defines (`run_plan.RUN_SETTINGS`) and the task, each
    optional with the field spec's bounds: a new base still refuses what a base does not read
    in `new_run_problem`'s sentence, and a continuation's stated fields go to the runner, which
    judges them as the training process does (`run_plan.plan_continuation`: the parent's stage
    and task by `parent_identity_problem`, then the settings stated by `stated_problem`, then
    the parent's settings). The runner resolves the training device by the process's resolver
    (`src/utils/training_device.py`) before any start.
  - *Note (2026-11-13, ops-wiring round B1a):* the Training page's base form offers what a new
    base takes (`new_run_settings("base")`), each field starting at the one fill's value
    (`new_run_values`), and the reference spec's input, encoder and LP head fields generated
    from their dataclasses; a setting a rule across settings reads only under its guard shows
    only while it applies (`training_fields.not_read_by_rules`, the rules' own guard). The base
    form and the Fine-tune page send a setting when the operator touched its field, whatever its
    value (decision S2); the K6 rule of sending only what differs from the reference retired.
    The help leads are the field spec's `description`.
  - *Note (2026-11-13, ops-wiring round B2):* the Fine-tune page offers what every chosen
    task's run takes (the intersection of `new_run_settings("finetune", task)` over the
    tasks, as the job runner's start takes it), each field starting at the one fill's value;
    a task's own settings (`recipe.FINETUNE_TASKS`) only with one task, the hop list with
    any, checked against the base's encoder by `spec.hops_problem`. The base's split seed and
    model spec are its summary's facts, never fields.
  - *Note (2026-11-14, OPS-R2 of the external review of 46a5c2b):* each field of the spec says
    whether an explicit null is one of its values (`FieldSpec.null_means`: early stopping's
    patience, off; no parent; no extension; a base's task; the stage's reference spec), apart
    from its stored `default`. `value_problem` refuses a null wherever the field gives it no
    meaning ("task_loss_weight must be set."), whatever the default: a task's loss
    weights and sample sizes store None only because the recipe fills them for each task, so
    they are left out for their reference, never stated null. The one rule serves the CLI, the
    HTTP start, Fine-tune and branch requests, the job runner and the pages; the callers' own
    allowance of a null (by a run's reference or by the caller) retired with it, and an emptied
    task setting on Fine-tune is refused beside Start instead of failing in the child.

## Rationale

Centralization ≠ modularity. The project principle is **"one clear home per concern,"** not
"all config in one global file." Training, inference, and model configs are *different concerns*
and belong with their owning modules. A single global manager would re-couple those layers
(training ↔ inference ↔ models ↔ API ↔ UI) — precisely the coupling this project avoids.

The planned *architecture* (layered, protocol-first, one-home-per-concern) was sound; a single
implementation attempt (`hyperparameters.py`) that was never wired in is not the same as that
architecture, and keeping it while the dataclasses do the real work created two homes for one
concern — a modularity violation. Removing it **serves** the principle.

## Consequences / related dispositions

- **`core/types.py` `ModelConfig` / `TrainingConfig` / `DataConfig`:** legacy *protocol-surface*
  types (referenced by `ConfigLoaderProtocol` and `TrainerProtocol` in `core/protocols.py`, and
  re-exported by `core/__init__.py`) — **not** runtime authorities. Cleanup **deferred** to the
  future protocols refactor (avoid churning the `protocols` hub for limited immediate value).
  *(2026-11-09: removed in K7, 2026-10-29; `ConfigLoaderProtocol` and `TrainerProtocol`, which
  named them, remain in `core/protocols.py`.)*
- **`runtime_presets.py`:** real runtime-settings source of truth (allocator presets / launch
  settings); **relocated to `src/config/runtime_presets.py`** (PR-2) — `REPO_ROOT` bumped to
  `parents[2]`; all importers/tests updated.
- **`config_validator.py` / `schema_loader.py`:** kept as **documented RESERVED homes** for
  committed-config validation (`configs/deployment.yaml` + `configs/schemas/*.json` exist but are
  not yet validated). Empty by design until deployment-config validation is built.
- *Note (2026-11-16, UI-06):* **the deployment's data locations** (the workspaces folder, the
  results registry, the import folder, the training evidence folders) are no dataclass's concern and
  have one home. Which value is in effect is `src/config/server_settings.py`'s one resolver
  (`_resolve`): an environment variable set at start, else the applied value of the saved settings
  file, else nothing. That file's place, format (`shepherd-deployment-settings/1`) and reading are
  `src/config/deployment_settings.py`; every write to it (save, apply, replacing an unreadable
  file) is `src/utils/settings_store.py`'s. The dashboard's Settings › Data locations,
  `GET /api/v1/settings/deployment` and `scripts/deployment_settings.py show` show one view of them
  (`src/utils/deployment_view.py`). From M5-1 until that date these settings came only from the
  environment; the owner withdrew that rule, and an explicit variable still wins.
- *Note (2026-11-29, the Datasets round, T01):* **the source files folder** (`sources_dir`,
  `SHEPHERD_SOURCES_DIR`: the ontology and annotation files Datasets downloads or adds) is one more
  data location with the same home and the same resolution; it lies outside the repository and is
  kept apart from the workspaces folder and the results registry (`server_settings.KEPT_APART`).
  **The knowledge graph's source URLs** are one more concern with one home: which URLs a role is
  downloaded from is `src/ontology/settings.py`'s `load_ontology_settings`, by four layers, role by
  role, each attributed (`OntologySettings.url_layers`):
  1. an explicit URL for one job (Datasets' "Another URL…", `acquire_sources.py ROLE=URL`), which
     never passes through the reader; an explicit `config_path` is explicit too, and the YAML it
     names wins for the roles it sets; *(checked 2026-11-29 at `3175bff`, where the GUI merged:
     Datasets draws no "Another URL…". The GUI lane did not build it (`working/datasets-pipeline/
     INTERFACE_SPEC.md` §5.6.1, stage G1), so a one-job URL comes from `acquire_sources.py ROLE=URL`
     only (the service takes a URL item, `RequestItem(role, "url", url=…)`, which no page submits);
     a lasting address is saved with Sources' Change source…, layer 2)*
  2. the URLs saved and applied in Datasets › Sources (`source_urls` in the same saved settings
     file, written only by `settings_store`; an unreadable file is refused, never read as empty);
  3. the legacy `ontology.sources` block of `configs/deployment.yaml`, read for compatibility and
     written by nothing;
  4. the built-in `DEFAULT_ONTOLOGY_SOURCES`.

  The roles and the rule for a source URL (http or https, a host, no user name, password, query or
  fragment) are defined once, in `src/config/kg_sources.py`. The file's format stays
  `shepherd-deployment-settings/1`. A saved change is applied key by key, each when nothing could be
  using its old value (`settings_store.APPLY_GATES`); a URL waits for nothing, since a job snapshots
  its URLs when it starts. `configs/deployment.yaml` no longer claims that `SHEPHERD_<KEY>`
  variables override its keys: nothing implemented that.
- *Note (2026-12-01, the package round, lane P2):* **the transfer folder** (`transfer_dir`,
  `SHEPHERD_TRANSFER_DIR`: where Datasets writes a package for another server and reads one brought
  from one, usually the folder a USB drive is mounted at) is one more data location with the same
  home and the same resolution (`server_settings.transfer_directory`). It is optional and has no
  suggested folder. It lies outside the repository and is kept apart, both ways, from the
  workspaces, import and source files folders and the results registry (`server_settings.KEPT_APART`,
  with each pair's words keyed by its newer key, `APART_WHY`); a read refuses an overlap a start-up
  setting made with an older folder. Nothing at its path (a drive unplugged) is a state of its own,
  `Setting.missing` (`DirectoryMissing`), said neutrally by the pages (`workspaces.MISSING_NOTICES`,
  Settings › Data locations' row); Save still requires the folder to be there. Its saved change waits
  for a data job (`settings_store.APPLY_GATES["transfer_dir"] == ("data",)`). The file's format stays
  `shepherd-deployment-settings/1`; the other A/B slot keeps the key it does not know.
- *Note (2026-12-09, DLU):* **every entry point takes its data locations from that one resolver**,
  the command lines and the job runner's children included, and **no code has a repository default**
  any more: `scripts/train_model.py` names its workspace (`--workspace NAME`, looked up by
  `server_lists.resolve_workspace` in the Workspaces folder in effect, or `--data-dir PATH`);
  `TrainConfig.data_dir` and its field spec default to `""`; the job runner and `/pipeline/reload`
  refuse an empty `data_dir` (`training_manager.workspace_problem`); `scripts/build_knowledge_graph.py`
  takes a stored source as `--source ROLE=SHA256` (`server_lists.resolve_source`, the Datasets
  build's lookup), its path flags, or an explicit `--external-dir`, with no default folder. Until then
  an unnamed workspace was `data/workspaces/default` and the annotation folder `data/external/`. The
  precedence stays: a variable set for the process, else the saved value, else a plain refusal. The
  folders, a workspace's inner structure and the command lines are in the deployment guides §4.12
  ("One set of data locations for every entry point").
- *Note (2026-12-15, the owner's decision):* **the registry, import, source files and transfer folders
  stay refused inside the repository**, as `check_operator_directory` refuses them (after `resolve()`,
  so a symlink into the tree is caught). The owner weighed it: the registry and the import folder hold
  patient-level data that one `git add -A` would put in the history, an update, a clean checkout or the
  other A/B slot would lose or strand what the tree holds, and one set of locations outside the tree is
  the DLU goal; the cost is choosing folders outside the tree once. The workspaces folder keeps its
  exception: inside the repository only when named.
- *Note (2026-12-16, Codex's rule, which the owner forwarded for this round and confirms at its
  review):* **one write rule for every entry.** A write for a data location's purpose is allowed only
  where Settings would allow that folder: a new workspace, a run, the GPU lock, an evaluation record
  beside a checkpoint or a gene fixture is written for the workspaces folder; a cohort version, a
  report, a usage or note entry or a results staging for the results registry; a source file for the
  source files folder; a package for the transfer folder. The same settings and the same real place
  give the same answer from every entry: a command by name or by path, the demo's default, a service
  job and a WebUI handler.
  - **Adopted** *(2026-12-16, the owner, after Codex's review of `1301de18`)*: Codex recommended
    this rule (O-0) and the GPU lock's refusal (D2: the lock is not put elsewhere instead, where two
    jobs could each find the card free) for adoption, and the check that the service started a job
    (D3) for a trusted local host; the owner had Codex explain the recommendations and raised no
    objection (「我有請Codex說明過它的建議解法，並且至少在說明上我沒有異議。」). KEPT_APART and the
    exceptions recorded here stay.
  - **The place compared** (the anchor): when the write is, or lies inside, the folder set for its
    purpose (by path or by identity), that folder is compared; otherwise the write's own resolved
    path. So `--workspace NAME`, `--workspace PATH` at the same place, the service build and
    `setup_demo.py` agree, and so do a run and the GPU lock in that folder. *(2026-12-16, fix
    round 1 of the probe of this rule:)* the write's own resolved path is compared after the
    anchor too, so a source files or transfer folder bind-mounted whole inside the folder set (or
    inside a workspace's `runs/`) counts as that folder there as it does elsewhere; and a write into
    a workspace named by its path is judged by that workspace's directory, as a run in it is: its
    gene fixture, and an evaluation record beside a checkpoint of the run layout
    (`checkpoint_paths.run_file_apart`). *(2026-12-16, fix round 2:)* the write's path is the place
    the system writes (`server_settings.written_place`): a `..` after a link is that link's
    parent, never folded away first, so `X/lnk/../x` with `lnk` a link into the transfer folder is
    judged where it lands, as Settings judges it; the place compared is the place written, not a
    folder above it: each writer names its own (a supplied cohort's source copy in `sources/`, the
    source store's staging, each role's folder and a file's digest folder, an export's staging,
    and an import's staging, fixture and run places in a workspace here); and the folder above a run
    layout is a workspace only when it holds its manifest (`split_manifest.json`), so a run copied
    out of its workspace is judged by the record's own place. *(2026-12-16, probe 3:)* whether a run
    directory is given under its workspace is read from its spelling with each `..` folded, as the
    operator reads it, while where it lands stays the place written: `<workspace>/../run2` is the
    place beside the workspace, as `<parent>/run2` is, and `<workspace>/lnk/../run` with `lnk` a link
    out of the workspace stays refused (F12); an import run by hand compares its source files'
    places before either workspace step, as the service's start does (F13).
  - **The folders protected:** for each data location `server_settings.KEPT_APART` keeps the purpose
    from, the command's own folder for it, the folder in effect, and the folder set but not in effect
    because its own reader refuses it for an overlap (`_set_folder`).
  - **Where it lives:** `server_settings.write_apart` and `command_folders_apart(writes=)`, called just
    before the first file change where every write of a kind passes: the workspace publish
    (`write_and_publish`, and an import into a workspace already here), the run directory
    (`checkpoint_paths`), the GPU lock (`take_gpu_lock`, `lock_state`), the registry's version,
    report store and results staging, the evaluation record (`register_report`), the source store
    (`acquire`), the package writer (`export_package`), the gene fixture and Settings' Create
    suggested folder. A new entry gets the check by reusing these helpers. *(2026-12-16, fix
    round 1:)* Create suggested folder also makes the Save's own comparison first
    (`server_settings.save_apart`: the values saved, applied and set at start), so it never makes
    a folder the Save after it refuses; the sweep of an ended export's staging
    (`TrainingManager.remove_leftovers`) removes only where the rule allows the transfer folder;
    `train_model.py --data-dir`/`--run-dir` and `setup_demo.py --train-model` check their places
    before they take the GPU lock; and Settings' Apply, which takes the lock files of the folders
    in use itself, only probes one the rule refuses, never making it (`gpu_lock.place_refused`).
    *(2026-12-16, fix round 2:)* an export's start makes the rule's comparison of all its folders
    before that sweep (`packages._export_kept_apart`), so a start the rule refuses, for whichever
    folder, removes nothing; one refused later by the form's own checks has swept, as SPEC B.1
    step 3 orders it.
  - **The service checks in its one reading:** `TrainingManager.start_data_job(folders=)` compares the
    folders a data job is given before its record and its child. Its child skips the comparison with
    the settings only when `job_progress.started_by_runner` proves the runner started it (its parent
    is the pid in `SHEPHERD_JOB_OWNER_PID`, beside an open record that pid owns); a `--progress-file`
    given by hand proves nothing (BACKLOG 107). The proof guards against mistakes; it is not a
    security boundary (2026-12-16): a command run by hand with both forged, the variable set to its
    real parent's pid and an open record planted in the records directory, skips the comparison.
    *(2026-12-16, fix round 2:)* the start also compares the places the job writes below its
    folders, as far as they are known then (`start_data_job(writes=)`): its staging (the owned
    paths), each role's folder of a Get, and each new run's place and the fixture's folder in a
    workspace an import adds to.
  - **What stays:** the readers and their precedence, the workspaces folder and the registry not kept
    apart (BACKLOG 74), the four folders refused inside the repository, nothing moved, overwritten or
    removed, the GPU lock and its mutual exclusion, and each entry's exit code (BACKLOG 108).
  - **What changes for a deployment:** while the workspaces folder overlaps a source files or transfer
    folder set (a configuration Settings refuses), every write into it is refused, the GPU lock too,
    so every GPU job and CUDA serving are refused until the folders are corrected; while the registry
    overlaps one, measurement, registration, notes and the evaluation import are. Nothing was moved:
    the fix is the folder in Settings.
  - **Known limits:** a second path to a subfolder of a protected folder (a bind of `T/inner`) is not
    seen, and nothing scans directory trees (BACKLOG 112); a value refused for another reason (a
    relative path, a drive not there, a folder inside the repository) names no folder and protects
    nothing; an operator-named report file (`--output` of the audits, `export_results.py`,
    `build_index.py`, `measure_scorer.py --split --output`, and `measure_scorer.py --outcome`,
    named 2026-12-16) is not a data-location write; where a volume gives inode 0 (some Windows
    volumes) only paths and links are compared; a training refused under its GPU lock (an
    argument checked once the lock is held: BACKLOG 103) leaves the empty lock file in its own
    workspaces folder. *(2026-12-16, fix round 2:)* a folder mounted whole below a data job's
    folders at a place its start cannot name (a stored file's digest folder already there, the
    versions of the test results an import adds) is seen by a command run by hand, not by the job
    the service started, which does not compare again (D3); keep one mount per data folder.
    *(2026-12-16, Codex's review of `1301de18`:)* the proof that the service started a job is for a
    trusted local host: it does not tell apart operators of the same system account, so operators
    who must be kept apart and share an account that can write the job records need a permission
    separation of their own (not built); a path through a folder not there yet, then `..`
    (`Sources/new/../../elsewhere/x`), leaves that empty folder where it passes (BACKLOG 114); a
    build refused with a hand-given `--progress-file` has written that file (BACKLOG 115).
- *Note (2026-12-01, review P2R-1):* a transfer folder not there now carries one neutral sentence as
  its problem (`server_settings.TRANSFER_DIR_NOT_THERE`, from the missing notice's parts), never a
  refusal's words, so `scripts/deployment_settings.py show`, the settings route (paths shown or
  hidden) and the package service say the same state the pages do.

## Rollout (behavior-preserving; each step an independent, revertible PR)

| PR | Change |
|---|---|
| PR-1 ✅ | Remove `hyperparameters.py` (+ update `config/__init__.py`, `run_local_tests.py`, this record) |
| PR-2 ✅ | Move `runtime_presets.py` → `src/config/runtime_presets.py` |
| PR-3 ✅ | Docstring the reserved `config_validator.py` / `schema_loader.py` |
| PR-4 | B-lite shared training field-spec (with API/WebUI/`TrainerConfig` parity tests) |

*(2026-11-09: PR-4 is partly done, as 4a–4c (`5b1c846` to `dd999e3`): the surfaces are guarded by
the parity tests, not derived from the spec; the note under the decision above.)*
*(2026-11-12: the API's start derives its bounds from the spec since the ops-wiring round's
A1a; the pages' fields follow in its stages B1 and B2; the note under the decision above.)*
