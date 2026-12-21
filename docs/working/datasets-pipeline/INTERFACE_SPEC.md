# Datasets round: interface spec and lane split (T00, CP0)

The builders' contract for the Datasets round. Read it with `PLAN_FOR_CLAUDE.txt` and `ACCEPTANCE.txt` from the
owner's package. Where this file and the package disagree, §1.3 says which one is right and why. Every line number
is at `f5f7f28`.

## CP0 status

CP0 closes T00 (PLAN T00 and checkpoint CP0). It is a review point, not an approval gate: the lanes start from it.

| T00 / CP0 requires | Where it is met | State |
|---|---|---|
| T00.1 The real base and head; if not the package's baseline, the difference and the newer wiring | §1.1: both branches at `f5f7f28`, the package's baseline. The datasets branch is stacked on ops-wiring, not on `main` (§5.0) | met |
| T00.2 Every IMPLEMENTATION_MAP item with its real caller and tests | §1.2: M01–M35, each with its code, production caller and tests | met |
| T00.3 This round's current state revised by BLUEPRINT_RECONCILIATION, dated history kept | §1.3 (C1–C23); B01–B09 below, each with the document and lane that carries it | met as a plan; the document edits land at integration (§5.7, T07.6) |
| T00.4 Static mockups of the three views, at least zero setup, sources obtained, working, build done and evaluation preview, in the existing shell, panels, hints and scrolling | [`mockups/`](mockups/README.md): 26 states and their states table (the HTML and PNGs are made again from its sources). Zero setup W1, S1, E1; sources obtained S3; working B3, S4, S5, S9; build done B5; preview E4. Built from the app's own CSS, scripts and renderers. Self-checked only, not owner-approved, and H01 stays open | met. The spec changes they caused are in §2.10 and §4.4; the changes they still need are in §5.6.1 |
| T00.5 Entry → common service → artifact → reader, marking the only new persistent things | §3, with every new public name and its caller in §3.1 | met |
| CP0: why the new raw-source directory is not a second registry | §3, "Why the source store is not a second registry" | met |

**B01–B09**, where each lands:

- B01: a dated link from `medical-kg-blueprint.md` to the current architecture, nothing in it marked done.
- B02: `ARCHITECTURE.md`, with "checked branch" kept apart from "merged into main" (§5.0).
- B03: the `PLAN_ONTOLOGY_PROVENANCE.md` dated status table.
- B04: §2.1, and the `PLAN_ONTOLOGY_PHASE2.md` §3.6 follow-up.
- B05: `CONFIG_AUTHORITY.md` (L-settings, C19).
- B06: the `PLAN_TEST_RESULTS.md` M5 follow-up.
- B07: BACKLOG 19.13 closed with tests; 25 and 29 partly; the stale lines of C20.
- B08: no new identity. Receipts join provenance by digest (§2.6, §3).
- B09: a follow-up note in `docs/working/ops-wiring-and-ui-ux/` that its "no source or build GUI" exclusion is taken
  over, with H01 and H02 still pending.

*2026-11-29, at integration (T07, for the four merged back-end lanes, at `d73926d`):* B01, B02, B03, B04, B07 and B09
are written; B05 is checked against `src/config/kg_sources.py` and `src/ontology/settings.py` and needed no
correction; B08 holds as built (a receipt names the file's digest, and the A21 build's `kg.provenance.json` holds the
same four digests). B06 waits for L-intake-eval's evaluation import. The parts these documents leave for the GUI and
the evaluation views are added when those lanes merge (the round's README, "Not done here").

*2026-11-29, at integration (T07, for L-intake-eval and L-gui, at `3175bff`):* B06 is written
(`PLAN_TEST_RESULTS.md`'s M5 follow-up: the evaluation import's one flow and the browser upload D7 foresaw); B02's
`ARCHITECTURE.md` gains the Datasets views and the browser receiver (component rows, §11 rows, a §12 rule), with the
branch's head moved to `3175bff` and its state unchanged; B07's BACKLOG 25 has its upload part (dated) and 29 its pages
(still open for the owner), and rows 77–82 record what the round leaves open; B05 is checked again against the
settings these lanes use (the source files folder, the source URLs, the `"uploads"` gate): one correction, the
"Another URL…" that `CONFIG_AUTHORITY.md` named and the GUI lane did not build. Both deployment guides describe the GUI
paths, the receiver and the CLI kept for automation, and the UI ledger gains the two GUI rows no lane wrote (DS-12,
Evaluation data's case file from this computer; DS-13, Test's Cancel bound to its run).

*2026-11-30, at integration (the T08 fixes: `25d54f0`, `2605b12`, `eae9f29`, `13df589`, `60dd3a5` on the fix branch
`wt/fix8`, merged in `44b0251`; the branch at `5802103`; T08 documents):* the fixes of the A22 audit (F1–F10: one home
for each rule kept twice, `REFUSAL_REASONS` read, the dead `TrainingManager._active` and two unused loggers removed,
the runner's "Called by"), of the build's refusal words (DS-9/D3: each number named as the surface names it) and of
A20's findings on the round's path (receipt rows, the generated preview's words, Workspaces' Fine-tune tasks row, the
policy refusal's words) are on the branch. Where they land here: §2.2 (the `check_destination` fold, done; where
`strip_credentials` lives), §2.3 (the plain-name and size-word rules), §2.6 (receipt rows, the roles, the policy
words), §2.7 (`_active`, the progress file's `refused` key), §2.8 (the request's `names`, `BuildRefused.fields`,
`REFUSAL_REASONS`), §2.9 (the import plan's fixture state), §3.1 (every new public name of L-gui and of the fixes,
with its caller), §5.6.1 (G2's number words and D3, superseded), §5.7 and §5.8 (one row a file the fix stage edited).
What they leave open is BACKLOG 83–90 and the UI ledger's DS-9 (Sources' 140-character lead); the deployment guides'
quote of the build's refusal is corrected, dated. The full suite at `5802103` and the round's status are the
integrator's (the round's README).

*2026-12-02 (the browser upload retired; branch `wt/pk-retire`):* the owner's rule of 2026-12-01 — the client sees
only the web interface, every dataset and model exists only on the server, and the client only has the server
download and manage datasets, build training sets and serve models — retires the browser upload: Sources' **Add a
file › This computer**, `POST /api/v1/uploads/{kind}`, the `file_intake` control, Choose a file… and Cancel sending.
Deleted: `src/api/routes/uploads.py`, `src/api/services/uploads.py`, `src/webui/components/file_intake.py`,
`tests/fixtures/uploads.py` and `tests/unit/test_uploads_route.py`. What is current now, in place of what this spec
built: §2.3 is retired whole, except the plain-name and size-word rules (`file_modes`), which other callers keep; Add a
file (§2.10, §4.4, §5.6.1) is the import folder's pick and **Add** alone, and Evaluation data's case file comes from
the import folder alone (§2.9); an import's hold on the registry moved to `src.api.services.registry_imports`
(`importing`, `import_reason`), under the registry's own `"imports"` gate, so an Apply of the source files folder no
longer waits for an import into the registry (§2.1, §2.9); `kg.acquire` refuses the method `"upload"` and
`acquire_sources.py` a path in the source files folder's own staging, `.incoming` (§2.6); Retry of an older job
record's sent file says plainly that the browser upload no longer exists and to add the file from the import folder,
never retrying or skipping it (§2.6); a receipt whose method is `"upload"` reads as before ("From this computer",
§2.6); what the receiver left (`.incoming/up-*` older than a day, in the source files folder and the registry) is
removed at the service's start (`src.api.services.retired_uploads`); Gradio's upload route stays refused, in words
that name no route. The sections below keep their lane records as dated history; each one this supersedes carries a
dated line.

**Record.**

- Base: `f5f7f28`. T00's one repository change is this folder, `docs/working/datasets-pipeline/` (this spec, the
  round's README and the mockups' sources and measurements), in one docs commit on `claude/datasets-pipeline`
  (2026-11-29). No product code changed.
- Done: T00.1–T00.5.
- Checks run: the four maps' tests at `f5f7f28` (§1.1); the renameat2 and dependency-order probes and the 19.13
  repro (end of file); the mockups' self-check over 52 screenshots.
- Limits: the mockups' contrast, keyboard focus, Firefox and stacked sizes are not checked. This spec has had one
  completeness review and no external review.
- Next: the lanes of §5, from that docs commit, in §5's merge order.

---

**Working rules for every lane**

- **Ownership.** At any moment, exactly one lane edits a file. A later lane edits a file another lane owns only after
  that owner has merged, and only for the entries this spec lists (§5.8). Nothing else is a hand-off. A file no lane
  lists is edited by nobody this round.
- **Merge order.** `jobs → settings → sources → build → intake-eval → gui`, then the integration lane works on the
  branch itself. Every lane starts at once from the CP0 docs commit (product code `f5f7f28`). Each one codes against the signatures here, rebases onto
  `claude/datasets-pipeline` as the earlier lanes merge into it, and merges in that order. Nothing is rebased onto
  `main`: the branch is stacked on ops-wiring (§5.0).
- **Never** add a second downloader, builder, registry, settings writer, runner or upload path. No stub or dummy
  API: every new public name has a production caller **at the integrated head**, and none is called only by tests.
  A lane may merge a name whose caller arrives in a later lane only when §3.1 names that caller. A22 checks the
  whole of §3.1.
- **Tests.** A test for a fixed defect must fail on `f5f7f28` first. A test for a new guard must fail against a
  deliberately broken variant of that guard, recorded in the lane's evidence. Real IO, processes and HTTP are used
  where §5 says so. Each lane runs its own related tests plus `lint-imports`. The full suite runs once, at
  integration.
- **Hashing and JSON pins.** A new `read_once`, `hashlib.*`, `file_sha256` or `json.loads` call site in `src/**`, or
  in a scanned script, needs an entry in `tests/unit/test_provenance_pins.py::ALLOWED` with its reason. Hash while
  writing through `fingerprint.DigestingFile` or `file_modes.publish_chunks` where possible; these add no site.

---

## 1. Baseline

### 1.1 Facts

- `claude/datasets-pipeline` = `claude/ops-wiring-and-ui-ux` = `f5f7f28e9800d37622f04cb5dd697f57439b688e`, locally
  and on `origin`. The datasets branch is stacked on ops-wiring and has no commits of its own yet, so there is no
  diff to reconcile. The package names ops-wiring as its base, and the code is the same.
- `origin/main` is `30e8ae1`, 1,013 commits behind this head; the local `main` ref is a stale `0e64666`. Ops-wiring
  is not merged: it still awaits H01, H02 and its external re-review, so it may gain commits during this round. §5.0
  gives the rules for a stacked branch.
- The package's `SHA256SUMS` verifies (`sha256sum -c`: the five evidence files are OK).
- The four maps' test runs passed at `f5f7f28`; none failed:
  - settings: 191 + 121 + 52 tests;
  - sources and build: 268;
  - jobs and intake: 220;
  - evaluation and UI: 75.

### 1.2 Already done: reuse it, do not rebuild it

Every IMPLEMENTATION_MAP item (M01–M35), with its code, its production caller and its tests at `f5f7f28` (T00.2,
A01). "Caller" is production code or a real CLI; tests are listed apart.

| ID | Item | Code | Production caller | Tests | This round |
|---|---|---|---|---|---|
| M01 | Ontology settings resolution | `src/ontology/settings.py:203` `load_ontology_settings` | `loader.py:181` (`OntologyLoader`); `build_knowledge_graph.py:138`; `probe_deployment.py:9348` | `test_ontology_download_policy.py`; `test_ontology_selection_cli.py` | extend (§2.1, C7) |
| M02 | One explicit-or-unique ontology choice, never "latest" by stealth | `resolver.py:584-657` `select_ontology_file`; candidates top-level only (`:509-581`, `iterdir`) | `loader.py:373`; `build_knowledge_graph.py:158` | `test_ontology_resolver.py::TestSelection`; `test_ontology_selection_cli.py::TestThePrecedenceTable` | reuse |
| M03 | One guarded HTTP transfer | `download.py:330-421`: destination check on every hop (`:173-258`, `:318-327`), `MAX_REDIRECTS=5`, short-read check (`:395-402`), stage then `os.replace`, cleanup on `BaseException` (`:406-418`) | `loader.py:512` (`_download_ontology`, reached from `_fetch_ontology` `:586`) | `test_ontology_download_policy.py` (55 tests, real urllib with a canned handler) | extend (§2.2) |
| M04 | Ontology parse, digest of the parsed handle, role check, imports refused | `loader.py:189-302` `load(path, expect=)`; `roles.py:75-150` | `build_knowledge_graph.py:168` (through `_select_and_load`); `loader.py:592` | `test_ontology_imports_and_role.py::TestTheDigestIsOfWhatWasParsed`, `TestTheRoleCheck` | reuse |
| M05 | The "latest"-only version boundary | `loader.py:139-170` | `loader.py:354` | `test_ontology_version_promise.py` | reuse; boundary kept (G5) |
| M06 | Four-role build entry | `scripts/build_knowledge_graph.py:171-456` | its `main` (`:564`); `probe_deployment.py:9134`, `:9184` (phase F) | `test_data_pipeline.py`; `test_workspace_producer.py`; `test_dataset_record_required.py:541-561`; `test_ontology_selection_cli.py:871`; `tests/integration/test_build_provenance.py` | moves to `src/kg/workspace_build.py`; the function stays the thin entry (§2.8, C11) |
| M07 | phenotype.hpoa parser | `hpo_annotations.py:138-226` | `build_knowledge_graph.py:291` | `test_data_pipeline.py:193-217` | same-read fix (§2.5, C12, BACKLOG 19.13) |
| M08 | genes_to_phenotype parser | `hpo_annotations.py:228-297` | `build_knowledge_graph.py:298` | `test_data_pipeline.py` | same as M07 |
| M09 | The one workspace writer and its pre-write refusals | `src/kg/workspace.py:124-363` `write_workspace` | `build_knowledge_graph.py`; `setup_demo.py` (the probe and test fixtures call it in their own roots, §2.8) | `test_workspace_producer.py:78-131` (the sole-producer guard) | reuse; staged publish added (§2.8, C13) |
| M10 | Source identity in provenance | `src/kg/provenance.py:99-140` `source_entry`; `SOURCE_ROLES` `:60` | `provenance.py:200` (the writer's entries) | `test_kg_provenance.py:171`, `:370` | reuse; receipts stay outside (§2.6, C14) |
| M11 | Workspace readers | `src/kg/artifacts.py` (`read_split_manifest :105`, `verify_dataset_record :490`, …) | `server_lists.py:481`; `cohort_registry.py:1007`; `inference/pipeline.py:655`; `train_model.py:712`; `webui/components/workspaces.py:259` | `test_kg_provenance.py`; `test_graph_artifact_binding.py`; every consumer's tests | reuse; the full check moves into `src` (§2.8, C15) |
| M12 | The settings file | `src/config/deployment_settings.py:76` `FORMAT` (compared exactly `:319`; unknown keys kept by `_merged :382-392`) | `settings_store`; `deployment_view`; `server_settings` | `test_server_settings.py` | new keys, `FORMAT` kept (§2.1, C10) |
| M13 | One writer, one lock, atomic save | `src/utils/settings_store.py:138-178`; `src/config/atomic_json.py:96-149` | `data_locations.py:78` (`save_and_apply`); `scripts/deployment_settings.py` | `test_server_settings.py::TestSavingApplyingAndRepairing` (including `test_concurrent_saves_never_lose_a_value`) | per-key checks (C8) |
| M14 | Apply, gated by locations and locks | `src/api/services/data_locations.py:52` `apply_saved` | `main.py:1223-1240` (`_apply_saved_settings`, at startup); the Data locations panel's Save and Apply | `test_backend_control.py:615-641`; `test_webui_data_locations.py` | per-key gates (§2.1, C9) |
| M15 | Job types | `training_manager.py:216-221` `JOB_TYPES`; `JobType :193-213` (no resource field) | `start_training`, `start_finetune`, `start_test` (`:1424`, `:1648`, `:1789`) | `test_job_runner.py` | resource field (§2.7) |
| M16 | Slot refusal | `training_manager.py:1128` `_slot_refusal_locked`, which **reads** `lock_state()` (`:1151`) | `:1424`, `:1648`, `:1724`, `:1789` | `test_job_runner.py`; `test_gpu_lock.py` | by slot (§2.7, C2, C3) |
| M17 | Runner process groups, SIGINT then SIGTERM then SIGKILL, the shutdown stop | `training_manager.py:1189-1248`, `:1940-2126`; `src/api/main.py:1133-1200` | `_spawn_locked` from `:1472`, `:1694`, `:1806`; the lifespan's shutdown | `test_job_runner.py`; `test_job_process_group.py`; `tests/integration/test_backend_stops_its_job.py` | reuse, shared by both slots |
| M18 | Stop service and Restart | `backend_control.py:268` `stop_backend`; both refuse while a job runs (`:290`, `:169`) | `runtime_settings.py:403`, `:350` | `test_backend_control.py`; `test_backend_shutdown.py`; `test_service_unit.py:222` | see every slot (C4) |
| M19 | Cross-process CUDA lock | `src/utils/gpu_lock.py` (its place is the workspaces root, `:27-41`, `lock_location :164`) | taken by `train_model.py:1800`, `measure_scorer.py:2015` and serving (`main.py:542-557`); read by `training_manager.py:1151` | `test_gpu_lock.py` | kept; data jobs never read or take it (§2.7) |
| M20 | The Gradio upload route refused before its body is read | `src/api/middleware/gradio_routes.py:73-77`, `:114-120` | mounted by `main.py:76` | `test_gradio_routes_guard.py`; `test_dashboard_mount.py:274,286` (a real app, `receive_calls == 0`) | kept; a separate controlled receiver (§2.3) |
| M21 | Server intake by name only, confined, re-checked | `server_lists.py:1393-1470` (`list_intake_files :1442`; `*.json` only, `:120`, `:1405`) | `test_page.py:2926`, `:2950` | `test_server_lists_intake.py` | list by kind (§2.4, C5) |
| M22 | The shared version list | `server_lists.py:1259` `list_cohort_versions` | `test_page.py:586`; `models_page.py:427`; `datasets_page.py:205`; `diagnosis_card.py:419`; `routes/lists.py:94`; `probe_deployment.py:4615` | `test_server_lists.py`; `test_generated_versions.py`; `test_kg_edge_versions.py` | reuse (it has no workspace name and no kg_edges `taken_from`: map-evaluation-ui §5) |
| M23 | Supplied import | `cohort_registry.py:1238` `prepare_import` | `test_page.py:2951`; `import_cohort.py:427` | `test_cohort_registry.py:519-789` | through `prepare_version` (§2.9, C22) |
| M24 | Graph edges import | `cohort_registry.py:1410` `prepare_kg_edges_import` | `import_cohort.py:422` | `test_kg_edge_versions.py` | its first GUI path (§2.9) |
| M25 | Generated import | `cohort_registry.py:1680` `prepare_generated_import` (refuses `test`, `:1762-1767`) | `import_cohort.py:425` | `test_generated_versions.py` | `generated_roles` (§2.9) |
| M26 | The one commit and schema | `cohort_registry.py:1908-2007` `commit_import` | `test_page.py:2999`; `import_cohort.py:448` | `test_cohort_registry.py`; `test_import_cohort_cli.py` | reuse; the registry joins the preview binding (§2.9) |
| M27 | Test's import drawer | `test_page.py:2955` `preview_import` | `test_page.py:3870` (the drawer's Preview) | `test_webui_test_page.py` | retired into `evaluation_import` (§2.9, N01) |
| M28 | The Datasets read | `datasets_page.py:169` `read_datasets` | `datasets_page.py:656` (open and refresh) | `test_webui_datasets.py` (41 tests) | three views, one selection group (§2.10, C17) |
| M29 | Workspace identity and source display | `src/webui/components/workspaces.py` | `datasets_page`, `training_console`, `finetune_page`, `test_page`, `models_page`, `model_list`, `diagnosis_card`, `diagnosis_panel` | `test_training_page.py`; `test_generated_versions.py`; `test_diagnosis_card.py` | reuse; one new phrase (§5.6) |
| M30 | Cross-page hand-offs | `src/webui/shell.py:458-474` `PageContext` (`training_workspace`, `test_model`) | `shell.py:546`, `:710` (built once per app) | `test_webui_models_page.py:1628`; `test_webui_datasets.py:440`; `test_webui_shell.py` | a version and a reverse hand-off (§2.10, C16) |
| M31 | The Data locations panel: rows from `KEYS`, drafts kept, Create suggested folder | `src/webui/components/data_locations.py:790-888` | `runtime_settings.py:589` | `test_webui_data_locations.py` (including the browser test of drafts) | one row added (§2.1) |
| M32 | Selection, generation and stale-response guard | `src/webui/components/model_list.py` (`ListClock`) | `models_page`, `diagnosis_card`, `diagnosis_panel`, `test_page`, `training_console`, `results_segment` | `test_webui_model_list.py` | not Datasets' guard: one Datasets concurrency group (C17) |
| M33 | The evaluation import CLI, three kinds | `scripts/import_cohort.py:416-476` | its `main`; `probe_deployment.py:3347` (`_import_cohort`) | `test_import_cohort_cli.py` | onto `prepare_version` (§2.9) |
| M34 | The synthetic demo | `scripts/setup_demo.py` (takes the GPU lock even with `--device cpu`, `:585-592`) | its `main`; `probe_deployment.py:1356`, `:1867` (`build_demo_kg`, `demo_task_training`) | `test_setup_demo.py` | staged publish (§2.8, C18) |
| M35 | The deployment probe | `scripts/probe_deployment.py` (`verify_workspace :618-660`; phase F `:9120-9190`; download phase `:9325-9390`) | run by hand for the GB10 acceptance (`docs/working/ops-wiring-and-ui-ux/GB10_ACCEPTANCE.md`) | `test_probe_*.py` (download, workspace, serving, m2, …) | `verify_workspace` moves (§2.8); T08 adds data-flow checks |

Also reused, outside the map:

| Item | Code evidence | Test evidence |
|---|---|---|
| Hidden `.name` entries invisible to every workspace lister | `server_lists.py:415-436` | `test_server_lists.py:177`, `:274-313` |
| No-clobber publish of a file; same-read primitive; credential stripping | `src/utils/file_modes.py:143-283` (`publish_chunks(replace=False)`, `_place_new :256-276`); `src/utils/fingerprint.py:195` `read_once`, `:281` `DigestingFile`; `src/utils/pyg_native_check.py:429` `strip_credentials` | `test_provenance_pins.py` pins them; `test_pyg_install_identity.py:282` |
| Ontology Phase 2 landed (B03): resolver, roles, download, loader | M02–M05 | as above |

### 1.3 What the package got wrong or left out, and the correction

| # | Package | At `f5f7f28` | Correction for this round |
|---|---|---|---|
| C1 | Base branch is `claude/ops-wiring-and-ui-ux` | Work happens on the stacked `claude/datasets-pipeline`, at the same commit; ops-wiring is not on `main` | Record both names and the stacked base in A01; every diff is against ops-wiring (§5.0) |
| C2 | T03: "`_slot_refusal_locked` takes the GPU lock for every job" | It **reads** `lock_state()` (`training_manager.py:1151`). The children take the lock (`train_model.py:1800`, `measure_scorer.py:2015`). The read refuses **every** kind when no workspaces root is set. | Data jobs never read or take the GPU lock (§2.7) |
| C3 | M15/M16: one GPU slot | GPU-only assumptions also sit in `serving_refusal` (`:1164`), `run_while_idle`/`busy_reason` (`:1094-1127`, the Apply of data locations), `active_job`/`gpu_state` (`:1250`, `:1263`; the GPU chip), `close_if_idle` (`:1038`) and `end_active_job` (`:2036`) | All of these are reworked by slot (§2.7) |
| C4 | M18 names only `backend_control.py` | Stop service and Restart **refuse** while a job runs; they never stop one. Jobs are stopped at shutdown by `main.py:1133-1200`. `TimeoutStopSec=150` is pinned by `test_service_unit.py:222` against `END_ACTIVE_JOB_SECONDS=110`. | Stop the two slots in parallel; the bound stays 110 s |
| C5 | M21: the intake listing is reusable as it is | It lists `*.json` only (`server_lists.py:120`, `:1405`). The folder is declared patient-level (`server_settings.py:644`). Its words say "case file". | List by kind (§2.4) and reword the Holds line |
| C6 | T02.3: refuse a read-only request before its body | `OPERATOR_ONLY` runs **after** FastAPI has read a JSON or multipart body (measured on FastAPI 0.136.1; `probe/dep_order.py`: JSON 1 of 1 `receive()` calls, `UploadFile` 21 of 21, `Request`-only 0) | The receiver takes only `Request` plus path and query parameters (§2.3) |
| C7 | M01: the GUI save is missing | Also missing: an environment layer, a deployment.json layer, any production caller of `config_path`, per-role attribution, and defaults for the two annotation roles. One build reads the settings 2-3 times (`build_knowledge_graph.py:138`, `loader.py:181`), so it takes no snapshot. | §2.1 |
| C8 | M13: reuse `save` as it is | `save` refuses every key outside `KEYS` (`settings_store.py:151`). A URL check cannot import `src.ontology` (layers). | Per-key checks in `src.config` (§2.1) |
| C9 | M14: apply checks locations and locks | Apply is all-or-nothing over every pending key and gated by the GPU slot only. `save_and_apply` also applies other rows' pending changes. | Per-key gates; a save applies only its own keys (§2.1) |
| C10 | M12: extend `FORMAT` | `FORMAT` is compared exactly (`deployment_settings.py:319`). Bumping it makes the other A/B slot, which shares the per-account file, read it as unreadable. | Keep `shepherd-deployment-settings/1`; unknown keys survive (`_merged :382-392`) |
| C11 | M06: four-role entry | The annotation roles have no path flags (fixed names in `--external-dir`, `:219-235`). The script calls the private `_fetch_ontology` (`:155`, `:166`). Its exits are untyped, and it has import side effects (`:41`, `:49-52`). `src` may not import `scripts`. | Move it to `src/kg/workspace_build.py` (§2.8) |
| C12 | M07/M08: only the hash gap | An HTML page or a role-swapped file parses to zero rows **silently**. The gene-file header check (`gene_id`, `:253`) does not match the current `ncbi_gene_id`. Without MONDO the hpoa parser maps almost nothing, so a full mapping parse cannot be the per-file role check. | Structural scan in the parser (§2.5) |
| C13 | M09: no whole-directory transaction | Worse: an existing directory without checkpoints is overwritten in place, and POSIX `rename` silently replaces an **empty** directory | Kernel no-replace publish (§2.8) |
| C14 | M10: receipts are missing | `validate_record` refuses any extra field in a source entry (`provenance.py:262-272`) | Receipts live outside the workspace and join it by digest (§2.6) |
| C15 | M11: reuse the readers for the publish check | The only full workspace check is the probe's `verify_workspace` (`probe_deployment.py:618-660`), and it needs `src.evaluation` | Move it to `src/evaluation/workspace_check.py` (§2.8) |
| C16 | M30: hand-offs exist | None carries a version, and no reverse hand-off (Test → Datasets) exists | §2.10 |
| C17 | M32: the model list's guard | `ListClock` belongs to the model list. Test and Training use serialized concurrency groups. The Datasets page has none (G4: `_refresh`, `_select` and `_run_bar_changed` each run in their own group). | Use one Datasets selection group (§2.10) |
| C18 | M34 | `setup_demo` takes the GPU lock even with `--device cpu` (`:585-592`) and writes a workspace in place | It moves onto the staged publish (§2.8) |
| C19 | B05: precedence is documented | `CONFIG_AUTHORITY.md` says nothing about ontology settings. `configs/deployment.yaml:12` promises `SHEPHERD_<KEY>` overrides that nothing implements. | The settings lane writes the section and removes the claim |
| C20 | B07 19.13 line references | They are stale: the hash is now at `:350-351` (not `:342-343`), the ontology digest at `:328-330`, the loader hash at `:243-246` | Fixed in the BACKLOG row at integration |
| C21 | Official annotation URLs | The code holds none, only hints (`build_knowledge_graph.py:220`, `hpo_annotations.py:11`) | Checked live today (§4.1) |
| C22 | Preview binding (A16) | The registry is in neither layer of the binding (G2). The supplied basename is inside the preview id (G3, `cohort_registry.py:1276`). | §2.9 |
| C23 | T06.5: carry kind, version and workspace to Test | The kind is a property of the listed version. Carrying it separately would be a second truth. | Carry the version label, `manifest_sha256` and the workspace; read the kind on arrival |

---

## 2. The one pipeline as code

```
 official URL ─┐ download_first → download_ontology (+limits, progress; cancel is SIGINT)
 browser file ─┼→ uploads.receive_upload (staged) ────┐  one batch per Get
 import folder ┘  server_lists.resolve_intake_file ───┴→ kg.acquire: verify_source (loader / parser)
                                                          → kg.source_store.publish (digest dir + receipt)
                                                                    ↓ (role → sha256, chosen in the GUI or by CLI path)
                         kg.workspace_build.build_workspace → write_workspace(staging) → verify_workspace
                                                          → file_modes.publish_directory (no replace)
                                                                    ↓
                                     server_lists.list_workspaces → Training / Fine-tune → Models / Diagnosis
 workspace + split / checkpoint / supplied case file → cohort_registry.prepare_version → commit_import → registry → Test
 support, once each: settings_store, load_ontology_settings, TrainingManager (slots), D8, server_lists, renderers
```

### 2.1 Sources settings and resolution (settings lane)

**Owners.** `src/ontology/settings.py` resolves the source URLs. `src/config/server_settings.py` resolves the
sources folder. `settings_store` is the one writer.

**New settings keys** (`src/config/deployment_settings.py`; `FORMAT` unchanged):

```python
KEY_SOURCES_DIR = "sources_dir"           # path; in PATH_KEYS and KEYS, so Data locations gets a row
KEY_SOURCE_URLS = "source_urls"           # {role: [url, ...]}; NOT in KEYS (no Data locations row)
SOURCE_KEYS: Tuple[str, ...] = (KEY_SOURCE_URLS,)
SETTING_KEYS: Tuple[str, ...] = KEYS + SOURCE_KEYS   # what parse/compose/pending/save cover
SUGGESTED[KEY_SOURCES_DIR] = "sources"     # ~/SHEPHERD-data/sources
```

The file then reads:
`{"format": "shepherd-deployment-settings/1", "applied": {…, "sources_dir": "/abs", "source_urls": {"hpo": ["https://…"]}}, "saved": {…}}`.
A role that is absent from `source_urls` has no GUI value. An empty list is never stored: clearing a role removes
its key.

**The new module `src/config/kg_sources.py`** (lowest layer, so config, utils, ontology and kg all import one
definition):

```python
SOURCE_ROLES = ("mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype")   # provenance.SOURCE_ROLES re-exports this
ALLOWED_SCHEMES = ("http", "https")       # download.ALLOWED_SCHEMES imports this (one definition)
MAX_URLS_PER_ROLE = 4; MAX_URL_CHARS = 2048
def check_url_scheme(url: str) -> SplitResult   # readable (host, port) and http(s): what a legacy YAML URL meets too
def check_source_url(url: str) -> str     # http(s) and a host; no user name, password, query or fragment; ValueError
def normalise_source_urls(value: Any) -> Dict[str, Tuple[str, ...]]   # ValueError naming the role and URL
```

*Added 2026-11-29 (L-settings, its review's S1 and S4): `check_url_scheme` is the part of the rule the legacy
YAML's read checks too (`ontology.settings`), so both readers refuse a URL in one set of words. No refusal carries the
URL parser's own words, which quote what they cannot read, a user name and password included (a full-width colon or
slash in the host), and a refusal of the legacy YAML (`OntologySettingsError`, which the Sources view shows in every
role's problem) quotes no credential either: a URL by the rule above, a nested value by its type, a file that is not
valid YAML by the parser's problem and place.*

**A source URL carries no credentials.** `check_source_url`, which `normalise_source_urls` calls for each URL,
refuses a user name or password, a query and a fragment, and names the URL without them. It runs wherever a URL
enters this round's paths: the GUI save, the one-off URL, `acquire_sources.py ROLE=URL`, and the acquisition
snapshot of every layer, so a legacy YAML URL with credentials is refused for a job (§6 question 2). The CLI build's
own download path reads the YAML as today. So no argv, job record, progress file or child log can hold a credential
(A06, T02.5), and nothing has to be stripped after the fact. §2.2 covers the server-chosen redirect hops.

**Sources folder** (`server_settings.py`):

- `ENV_SOURCES_DIR = "SHEPHERD_SOURCES_DIR"`, with an `_FIELDS` entry.
- `SOURCES_FOLDER = "Source files folder"`, `SOURCES_DIR_NOT_SET`, `SOURCES_DIR_NOTICE`.
- `sources_directory(environ=None) -> Setting`, by `_directory_setting` with
  `check=partial(check_operator_directory, what="the source files folder", holds="the source files", outside_repository=True)`.
- Entries in `check_data_location` and `all_settings`.
- Its precedence is the existing data-location rule: an environment variable at start, else the applied value, else
  unset. The variable is named only in a "Ref:" line, never as an instruction.
- **It is kept apart from the other folders.** It may not be, lie inside or contain the workspaces root or the
  registry, as saved or applied. Inside the workspaces root it would list as a broken workspace, because
  `server_lists._workspace_entries` lists every visible subdirectory. The check runs at the save of `sources_dir`,
  and at the save of either of the other two while a sources folder is set. The same overlap between the registry
  and the workspaces root is possible today; it is left as it is and becomes a BACKLOG row (§5.7).

**URL resolution** (`src/ontology/settings.py`; the signature `load_ontology_settings(config_path=None)` is
unchanged, so the four monkeypatched `lambda config_path=None:` stand-ins keep working):

1. **Explicit.** A one-job URL (the GUI "Another URL…" choice, or the CLI `ROLE=URL`; §2.6) wins for that job. It
   never passes through this function.
2. **GUI applied.** `deployment_settings.read_saved().applied["source_urls"][role]`.
3. **Legacy YAML.** `ontology.sources.<role>` in `configs/deployment.yaml`, read only for compatibility (N05).
   Nothing writes it.
4. **Built-in.** `DEFAULT_ONTOLOGY_SOURCES`, now with all four roles (§4.1) plus the existing go and mp.

An explicit `config_path` is an explicit input: the YAML it names provides layer 1 for the roles it sets, and the
roles it leaves out fall back to layer 2, then 4 (the default YAML is not read). An unreadable deployment.json raises
`OntologySettingsError` naming it: the service fails closed and never ignores a saved value it cannot read.
Attribution is a new field:

```python
@dataclass(frozen=True)
class OntologySettings:          # existing fields kept
    ...
    url_layers: Mapping[str, str]   # role -> "config_path" | "settings" | "deployment.yaml" | "built-in"
```

**Save and apply** (`settings_store.py`, `data_locations.py`):

```python
# settings_store
def save(values, environ=None) -> SaveOutcome            # over SETTING_KEYS; per-key check: data locations ->
                                                         # check_data_location, source_urls -> normalise_source_urls
APPLY_GATES = {  # key -> resources that must be idle; "gpu_locks" is checked here as today (_old_lock_files)
    KEY_WORKSPACES_ROOT: ("gpu", "gpu_locks", "data"),
    KEY_REGISTRY: ("gpu", "gpu_locks", "uploads"), KEY_INTAKE_DIR: ("gpu", "gpu_locks"),
    KEY_TRAINING_EVIDENCE_DIRS: ("gpu", "gpu_locks"),    # existing keys keep every check they have today
    KEY_SOURCES_DIR: ("data", "uploads"), KEY_SOURCE_URLS: (),   # a URL waits for nothing: the next job snapshots it
}   # "uploads" (a file streaming into that folder, §2.3) is added by L-intake-eval with its answer (§5.8)
    # 2026-12-02: "uploads" retired with the receiver. KEY_REGISTRY: ("gpu", "gpu_locks", "imports") (an import
    # writing a version, registry_imports.import_reason); KEY_SOURCES_DIR: ("data",).
def apply_saved(environ=None, *, keys: Optional[Iterable[str]] = None,
                busy: Optional[Callable[[str], Optional[str]]] = None) -> ApplyOutcome
class ApplyOutcome(NamedTuple):           # the existing three fields keep their types and meaning
    applied: bool; pending: bool; message: str
    applied_keys: Tuple[str, ...] = ()    # added
    pending_reasons: Mapping[str, str] = {}   # added: key -> its own reason
# api/services/data_locations
def apply_saved(environ=None, *, keys: Optional[Iterable[str]] = None) -> ApplyOutcome   # via run_with_slots
def save_and_apply(values, environ=None) -> SaveAndApply  # .save: SaveOutcome, .apply: Optional[ApplyOutcome];
                                                          # applies only values.keys() (C9)
def save_source_urls(role: str, urls: Sequence[str], environ=None) -> SaveAndApply   # [] removes the GUI value
def source_settings_view() -> Dict[str, SourceSetting]    # role -> role, urls, layer, saved, pending, problem
```

*Corrected 2026-11-29 (L-settings, its review's S3): these four lines read `apply_saved(keys)`, `-> SaveOutcome`
twice and `saved_but_pending`. The code at `f5f7f28` already took `environ` first in `apply_saved` and returned
`SaveAndApply` (the save, and the apply tried after it, None when nothing was saved) from `save_and_apply`, so `keys`
is keyword-only (a positional call passes `environ`), a caller reads `outcome.save.saved`, `.save.message` and
`.save.refusals`, and `save_source_urls`, which is `save_and_apply` for one role, returns the same.
`SourceSetting.saved` is the role's saved URLs while they are not in effect (`pending`), else None; the two are
apart because a pending removal has no saved URLs.*

**Public shapes are kept.** `ApplyOutcome` keeps `applied`, `pending` and `message` as they are, so
`main.py:1223-1240` (`_apply_saved_settings`) and `test_backend_control.py:615-641` need no edit. `deployment_view`
keeps its one `pending_reason` sentence, which `GET /api/v1/settings/deployment` and `scripts/deployment_settings.py
--json` give (`deployment_view.py:379-381`), and adds `pending_reasons` (key → its own reason); the panel shows each
row's own reason. No existing key loses a gate. Startup and the Apply button still apply every pending key.

**Snapshot rule.** A job's URLs, folders and paths are resolved once, by the service that starts it, and passed in
argv or a plan file. A child never reads settings. The CLI resolves once at its own start. `OntologyLoader` takes
`settings=` (build lane) so that one build reads its settings once.

*2026-12-01 (the review of `88bbccd`, DS-R2; branch `wt/r12-jobstart`, not reviewed yet then; corrected 2026-12-02: the lane was reviewed and rechecked in R12 and merged, `dc8abba`, the branch at `f219a9e`; not reviewed externally since):* "resolved once" did not
hold at `88bbccd`. A start resolved through several readers, each of which read the saved file again: a build read
both folders, then each chosen file's folder again (`server_lists.resolve_source`); a Get read its folder, then its
URLs, an import-folder file and a sent file's folder; Test's Start read the registry, the evidence folders and the
workspaces folder twice; Fine-tune's and Continue's the workspaces folder twice; the import flow (§2.9) as many. And
the reads came before the runner's lock, so an Apply landing between two of them was answered "applied" (nothing held
a slot yet) while the job then took the old value: the reviewer's build took MONDO from the old source files folder
and the rest from the new, recorded the old one and published under the old workspaces folder. **Now a start is
resolved from one reading** (`deployment_settings.one_reading`: every `read_saved` of the file in the start's thread
returns that reading, whichever reader asks) and **the runner compares that reading with the file under its lock**
(`TrainingManager._slot_refusal_locked`, after the closed and busy checks and before a slot is taken or anything else
reads a setting there; this line said "after the slot" until the lane's review, JS-6, 2026-12-01), the lock every
Apply writes under (`run_with_slots`). A reading an Apply replaced refuses the start before anything is taken or made
(`training_manager.SETTINGS_APPLIED_MEANWHILE`), and the start is resolved again from a new reading
(`training_manager.start_from_one_reading`, at most three readings; the words above only if every one was replaced).
So a job never mixes two generations, records what it runs, and never takes a value an Apply answered as replaced;
an Apply once it holds its slot waits as its key's gates say. The starts that do so: `workspace_builds.start_build`,
`source_acquisition.start` (and so Retry), Test's Start, Fine-tune's Start, Training's Start and Continue/Branch; the
import flow resolves its inputs from one reading too (`evaluation_import.resolved_inputs`; it is no runner job, see
§2.9's dated line). An API route given its paths holds no reading and is not asked. Tests:
`tests/integration/test_job_start_one_reading.py` (a build and a Get, the Apply made between two of their reads, from
another thread), `tests/unit/test_job_slots.py` (every start refuses a replaced reading before anything; one is
resolved again), `tests/unit/test_webui_test_page.py::test_start_takes_its_workspace_and_checkpoint_from_one_reading`.

*2026-12-01 (the lane's review, JS-1, JS-2, JS-4, JS-5; branch `wt/r12-jobstart`, not reviewed yet then; corrected 2026-12-02: the lane was reviewed and rechecked in R12 and merged, `dc8abba`, the branch at `f219a9e`; not reviewed externally since):* the audit had
left two readers out. **The evaluation import's commit** now holds the registry's Apply off while it prepares and
commits (`uploads.importing`, the `"uploads"` gate, §2.3's and §2.9's dated lines) and asks the runner, under the same
lock, whether its reading is still in effect (`TrainingManager.reading_refusal`), so the registry's Apply is never
answered "applied" while a version lands in the registry it replaced. **The Models and Diagnosis reload**
(`model_list._target_now`, Load's confirmation and its reload) resolves its workspace and its checkpoint from one
reading; it is no runner job and takes no gate: an Apply after that resolution has the reload load what it resolved,
both from one folder, as a model loaded before that Apply goes on serving. `SETTINGS_APPLIED_MEANWHILE` reads "Settings
were applied while this job was being prepared, so what it read is no longer in use. Start it again. Nothing was
started." (no semicolon, the WebUI skill's message shape; the next step before "Nothing was started.", as the
runner's other refusals put it, so a page says it once). Tests: Test's Start now runs the real runner
(`test_webui_test_page.py::test_start_takes_its_workspace_and_checkpoint_from_one_reading`: the replaced reading is
refused, then Start resolves the new folder and starts once), `test_job_slots.py::
test_a_start_whose_every_reading_is_replaced_says_so_and_starts_nothing` (every reading replaced: the refusal after
the last, nothing started),
`test_webui_model_list.py::test_the_reload_takes_its_workspace_and_checkpoint_from_one_reading`,
`test_evaluation_import.py::test_an_apply_of_the_registry_waits_while_an_import_writes_into_it` and
`::test_an_import_bound_before_an_apply_of_the_registry_is_bound_again`, and Training's Start with the real runner
(`test_training_page.py::test_start_after_an_apply_starts_on_the_folder_then_applied`). Continue/Branch still has no
interleaving test of its own (it needs a real parent's preview); it goes through the same `start_from_one_reading` and
the same runner check.

### 2.2 Source transfer (sources lane)

The one transfer stays `src/ontology/download.py::download_ontology`. **It is not renamed**: no caller gains from a
new name, and a rename would churn about 15 stand-ins. Its messages name the file, not "ontology". New optional
keyword arguments are added; the default behaviour is unchanged.

```python
# src/ontology/download.py
@dataclass class TransferResult: final_url: str; hops: Tuple[str, ...]; size_bytes: int; sha256: str  # URLs credential-stripped
def download_ontology(url, destination, *, policy=None, opener_factory=None, timeout=60.0,
                      max_bytes: Optional[int] = None,          # over it -> OntologyDownloadError(reason="too_large")
                      deadline_seconds: Optional[float] = None, # whole transfer; -> reason="timed_out"
                      progress: Optional[Callable[[int, Optional[int]], None]] = None,  # (received, declared|None)
                      result: Optional[TransferResult] = None) -> Path
# src/ontology/loader.py (beside FetchAttempt and OntologyFetchError, which it raises)
class Delivered(NamedTuple): staged: Path; target: Path; result: TransferResult; attempts: Tuple[FetchAttempt, ...]
def download_first(name: str, urls: Sequence[str], target_for: Callable[[str], Path], *, policy, **transfer) -> Delivered
```

- The hooks sit in the read loop (`:380-385`). Staging writes go through `DigestingFile`, so the digest is of the
  bytes written.
- A 4xx or 5xx status becomes `reason="http_status"` with the code.
- **Cancel needs no new exception.** A runner cancel reaches the child as SIGINT (`KeyboardInterrupt`), and an
  orphaned child's progress hook raises `JobOrphaned` (§2.7). Both are `BaseException`s, which the existing path at
  `:414-418` already cleans up. (An earlier draft added a `TransferCancelled` that only a test raised; it is
  dropped.)
- **`download_first` is the URL-list loop of `OntologyLoader._download_ontology` (`loader.py:495-546`), moved
  unchanged.** The method calls it, so the rule is defined once:
  - a policy refusal (`OntologyDestinationRefused`) is recorded, and the next URL is tried;
  - any other `OntologyDownloadError` is recorded, and the next URL is tried;
  - the first URL that delivers a whole file ends the list;
  - any other `BaseException` removes the staging and propagates;
  - if every URL was refused by policy and none failed otherwise, it raises `OntologyFetchError(reason="refused_by_policy")`;
    otherwise the existing "nothing delivered" error. Both carry the attempts.
  - `tests/unit/test_probe_download_phase.py:179-189` (two attempts, both `refused_by_policy`) passes unchanged.
- **Verification follows the list, as today** (`loader.py:586-598`). A file that arrived whole and then fails its
  check is refused, and the next URL is **not** tried. So an HTML page answered for `mondo.obo` does not fall back to
  `mondo.owl`. A change to that rule would be a behaviour change; none is made.
- **URLs in words.** `download.py` and `loader.py` name every URL, in an exception text or a log line, through
  `strip_credentials`. A redirect hop's signed query (the final hop of a GitHub release asset), or a legacy YAML
  URL's user name, therefore never reaches a refusal, a progress reason or a log. Today the redirect check names the
  whole hop (`download.py:189-251`), and the loader logs it (`loader.py:519`, `:530`).
- `strip_credentials` **stays** in `src/utils/pyg_native_check.py`, which imports only the standard library.
  Ontology and kg import it from there. No move is needed, and so `test_pyg_install_identity.py:58` is untouched.
- The signed final hop is never stored or shown. Inputs carry no credentials at all (§2.1, `check_source_url`).

*2026-11-29, at integration (L-sources, merged in `bf0273b`; the code as built, where it differs from the block
above):*

- `OntologyDownloadError` takes `reason=` and `status=` as keyword-only arguments, and `FetchAttempt` carries them as
  its two optional last fields (`download_first` builds it positionally); the reasons add `no_space`
  (the disk filled while the file was written). `TransferResult` is an out-parameter: `download_ontology(...,
  result=TransferResult())` fills the one passed in.
- `download.check_destination` refuses an address that carries a user name or password, a space or a control
  character before the allowed-hosts list is read (review SRC-R1): an allowed host never fetched them. The probe and
  the loader report these as `refused_by_policy`. The loader's refusal still names the key `ontology.allowed_hosts`,
  the one place an in-house mirror is admitted (§6 question 2).
- Open: `check_destination`'s refusal of an address the URL parser cannot read still carries the parser's own words
  (`"... is not a well-formed URL ({exc})"`). L-settings' hand-off to use `kg_sources.check_url_scheme` there is not
  done. A configured or command-line URL meets `check_source_url` or `check_url_scheme` before it gets there, so only
  a server-chosen redirect hop can reach it.

*2026-11-30, at integration (the T08 fixes, `25d54f0`, A22's F4 and F5; merged in `44b0251`):*

- **The fold is done.** `check_destination` reads every address it is given, a redirect hop included, by
  `kg_sources.check_fetchable` (new): one piece with no space or control character, then `check_url_scheme`'s read of
  the host, the port and the scheme, then a host. It keeps only its own refusal of a user name or password (a hop may
  carry a query, so the rest of `check_source_url` is not its rule) and the host policy. A hop the URL parser cannot
  read is refused as `refused_by_policy` in that rule's words, never the parser's; its own split, port, scheme and
  character checks and `_UNSENDABLE` are gone. `check_source_url` runs `check_fetchable` too, so one URL reading
  serves both. Test: `tests/unit/test_ontology_download_policy.py::test_a_hop_the_parser_cannot_read_is_refused_by_the_one_url_rule`.
- **`strip_credentials` moved** to `src/config/kg_sources.py`, the lowest layer, which `download.py` and `kg.acquire`
  import and `kg_sources._named` calls; `src/utils/pyg_native_check.py` re-exports it, so `test_pyg_install_identity.py`'s
  import, `loader.py`, `data_locations` and `run_environment` read it unchanged. The bullet above that says it "stays"
  in `pyg_native_check` held until then; the copy `_named` kept, held equal to it by a test, is gone (RETIREMENT N03).

### 2.3 Browser intake route (intake-eval lane)

*Retired 2026-12-02 (the CP0 status's record of that day):* no file comes from a browser. This section is the built
receiver's record. Its plain-name and size-word rules stay in `file_modes` for their other callers, and what its sweep
would have removed is removed at the service's start (`retired_uploads`).

An upload only **stages** a file and returns its id, for a source role as for a case file. No upload starts a job.
A role's sent file becomes that role's choice in the Sources view, and the next **Get** checks it in one batch with
the other roles (§2.6, G6). So four local files can be sent one after another, or at once, while a build runs: only
Get waits for the data slot.

```
POST /api/v1/uploads/{kind}?name=<original basename>     dependencies=OPERATOR_ONLY
     body: the raw file bytes (application/octet-stream), Content-Length required
     kind ∈ UPLOAD_KINDS (the four roles and "cases")
     -> 201 {"upload_id", "kind", "name", "size_bytes", "sha256"}
     refusals -> {"detail": words}: 400 kind/name, 403 D8, 409 root not set, 411 no length, 413 over limit, 507 no space
```

```python
# src/api/services/uploads.py
UPLOAD_KINDS = SOURCE_ROLES + ("cases",)
UPLOAD_LIMITS = {**source_store.SIZE_LIMITS, "cases": 64 * MB}      # MB = 10**6 (§4.2); the GUI's size words read it
class UploadRefused(Exception): status: int; words: str
class StagedUpload(NamedTuple): upload_id: str; kind: str; name: str; root: Path; path: Path; size_bytes: int; sha256: str
async def receive_upload(request: Request, kind: str, name: str) -> StagedUpload
def resolve_upload(kind: str, upload_id: str, environ=None) -> StagedUpload   # refuses a root that is no longer applied
def discard_upload(kind: str, upload_id: str, environ=None) -> None
def sweep_uploads(root: Path, *, older_than_seconds: float = 86400) -> int     # only .incoming/up-* entries
def open_upload_reason(root: Path) -> Optional[str]   # "A file is being sent into this folder", while one streams
# src/api/routes/uploads.py
router = APIRouter(); @router.post("/uploads/{kind}", dependencies=OPERATOR_ONLY)
async def upload(kind: str, request: Request, name: str = Query(...)) -> JSONResponse
```

**Checks before the first `receive()`, in this order:**

1. D8.
2. The kind.
3. The name, by the plain-name rule: one component, not `.`/`..`, no leading dot, no `/` `\` NUL or control
   character, at most 255 UTF-8 bytes.
4. The destination root is set and usable: `sources_directory()` for a role, `cohort_registry()` for cases. The root
   is **captured** here: the upload is registered as open under it (in process, until it ends), and its id is bound
   to it.
5. `Content-Length` is present and at most the kind's limit.
6. `shutil.disk_usage(root).free >= length + 512 MB`.

The data slot is not checked: staging a file needs no job.

**Streaming.**

- The body is read with `async for chunk in request.stream()` into a server-named file, created `O_EXCL` inside
  `<root>/.incoming/`:
  - for a role: `up-<uuid>.part`, then renamed to `up-<uuid>`;
  - for cases: `up-<uuid>/<name>.part`, then renamed to `<name>` inside a server-named directory, so that
    `prepare_import` records the user's basename (G3). The preview id rule is unchanged.
- Each chunk is written in a worker thread through `DigestingFile`.
- The transfer is aborted, and its file removed, when:
  - more bytes arrive than `Content-Length`, or the stream ends short of it (a client disconnect);
  - no chunk arrives for 60 s;
  - any exception or cancellation occurs.
- Only that one file is removed. The registry's `.incoming` lies outside `versions/`, so `list_versions` never sees
  it. Sources' `.incoming` holds no store layout.
- A browser refresh during an upload aborts it (a browser limit), with nothing left behind. The UI says "Keep this
  page open until the file is sent."

**Using a staged file.**

- `resolve_upload` re-reads the root of its kind and refuses an upload whose bound root is no longer that root:
  "The source files folder changed after this file was sent. Send it again." It then discards the file. This is what
  keeps a crossing Apply correct.
- An Apply of the folder an upload streams into waits while it is open (`APPLY_GATES` resource `"uploads"`, §2.1), so
  a long upload is not wasted. The binding above covers the moment the two cross.
- A role's sent file is used by the next Get: `source_acquisition.start` takes `RequestItem(role, "upload",
  upload_id=…)`, resolves it, and renames it into the job's own `<sources_dir>/.incoming/<job_id>/` before the child
  starts. The job owns it from then on and removes it at its end, published or not (§2.7).
- A sent file never used is removed by `sweep_uploads` after 24 h; a sweep runs at each upload, on the root it
  receives into. A file left in a folder that is no longer applied stays until that folder is in use again. It is
  this system's own `.incoming/up-*`, never a user file.

**Uploaded case files.** One is removed after its Commit (the core keeps its own copy, `_keep_source`), when the
flow's source changes, or by `sweep_uploads` after 24 h.

**Browser side** (`src/webui/components/file_intake.py`):

- An `<input type=file>` plus XHR with `upload.onprogress`, posting to the route. The size limit is said beside
  Choose a file…, before a file is chosen (T02.3, §4.4).
- On success it writes the JSON answer into a hidden Gradio Textbox and fires `input`. The handler re-checks D8.
- `gradio_api/upload` stays refused. Its `REFUSALS["upload"]` words and the docstrings at `gradio_routes.py:26-28`
  and `webui/app.py:282-291` now point to this receiver.

*As built, 2026-11-29 (L-intake-eval, phase B).* Where the receiver differs from the text above, and why:

- **The refusal's shape** is the service's one error shape, `{"error": words, "status_code", "path"}`
  (`main.http_exception_handler`, which D8's 403 on this route already answers in), with `connection: close`;
  the page's control reads `error`. A missing `?name=` is the receiver's 400 with its words, not FastAPI's 422.
  Also refused: an empty file (400); no bytes for 60 s (408); more bytes than the length said (413).
- **A case file's part file** is `up-<id>/.part`, a server name, renamed to `up-<id>/<name>`: `<name>.part` could
  pass 255 bytes, and the user's name now names only that leaf.
- **`UploadRefused(words, status=400)`**; **`discard_upload(kind, upload_id)`** takes no `environ`: it removes the
  receiver's own entry wherever the id was received. A bound id lives in this process (the page that sent it
  holds it in its session, which a restart ends too); a file sent before a restart is swept after a day.
- **The `"uploads"` gate** names no folder (`busy` takes a resource only), so `data_locations` answers it for the
  source files folder and the registry in effect together: a file streaming into either makes an Apply of
  either wait, with words that name the folder. A send ends in minutes, and the precise gate would change
  `settings_store`'s `busy` contract; recorded as a trade-off, not a defect.
- **Sizes in the receiver's refusals** are exact bytes (the page says its own sizes, and checks the limit before
  sending): no third size-words rule beside `renderers.size_words` and `kg.acquire`'s. `renderers.size_words`
  now rounds half up on whole numbers, so the control's script says the same words for the same size.
- **The browser side** is one `gr.Button` (Choose a file…, drawn and gated as every button) and one `gr.HTML` (the
  file input, the limit, the sending line with its bar and Cancel sending, the sent or refused line). Its
  script hands the answer to the page as that view's click (`trigger`, the app's one script-to-handler path),
  not through a hidden Textbox; the handler takes only the upload id, asks D8 again and resolves the id, so the
  name and size shown are the server's. The route is `../api/v1/uploads/<kind>` relative to the mount.

*Phase B review fixes, 2026-11-29 (L-intake-eval, B-R1 to B-R3).*

- **D8's 403 closes its connection too.** The service's error handler dropped the headers an `HTTPException`
  carries, so D8's refusal of this route kept the connection open and the server read and discarded the
  refused body (40 MB measured on a real server). `main.http_exception_handler` now passes them, and
  `require_operator_access` answers `connection: close` on every route it gates (§5.8, `main.py` and
  `operator_access.py`).
- **The sending line is built once, then updated.** Each progress event changes only the bar, its value and its
  figures, so Cancel sending stays the node under the pointer or the focus; drawn afresh at every event (about
  every 50 ms), a press or the keyboard met a new node and nothing was cancelled. The live region says
  "Sending <name>" once, then the outcome; the figures ("31.2 of 53.4 MB") stand beside the bar as its value
  (`aria-valuetext`), outside the live region. Through this control, the mockups' S9 line "Sending …: 31.2 of
  53.4 MB" becomes "Sending …" with "31.2 of 53.4 MB" beside its bar. When a send ends, the focus its Cancel
  sending held goes to Choose a file….
- **The file the form holds stays said** beside a later file that is refused, fails or is cancelled, and beside
  a D8 refusal of the form's handler (`view_html(sent=…, refused=…)` draws both). The form went on using that
  file while its line was gone.

*2026-11-29, at integration (L-intake-eval, merged in `81bce93`, its commits as re-signed on the branch: phase A
`e649ec3`, `1f95b3b`, `8979d03`, its fix stage `fe1c6e5`, `d9d1010`, `ac2e7e1`; phase B `8251290`, `3d413de`,
`6e18a22`, `a1d1c79`; where its deviations landed):* the
receiver as built and its review fixes are the two blocks above; the import flow's, §2.9 (the kind words, Case file
from); the kind words, §4.4 and §5.6.1 item 6; the CLI build words left drawn until L-gui's build form, §5.5 (L-gui
retired them: no `BUILD_COMMAND`, `DEMO_COMMAND`, `COMMANDS`, `commands_html`, `BUILD_STEP`, `BUILD_LINE` or
`build_line_html` is left in `src/` at `3175bff`); its new public names, §3.1's phase B row; its shared-file edits,
§5.8's rows. The hand-offs it closed: the `"uploads"` gate is answered (`data_locations._with_uploads`, §2.7's dated
line said it was not on the branch); L-sources' upload path runs through the real receiver (§2.6, next dated line);
Test's Cancel carries the job id its card shows (`8251290`, §2.9). Left open: BACKLOG 77 (the plain-name rule and a
third size-words rule), 79 (c) and (d) (the focus at a keyboard-started send, the gate that names no folder), 81 and
82 (a), (c).

*2026-11-30, at integration (the T08 fixes, `25d54f0`, A22's F1 and F2):* BACKLOG 77's two rules here have one home.
The plain-name rule is `src/utils/file_modes.py`'s `plain_name_problem(name)` (why, or None); the receiver's
`_name_problem` words it with status 400 (its words unchanged) and `acquire_sources.py --name` as a usage error. The
size words are `file_modes.size_words` and `SIZE_UNITS`, which `renderers` imports (`renderers.size_words` is that
function) and `kg.acquire` says its limits in: a refusal says "250 MB" as the page does, where it said "250.0 MB". The
receiver's refusals keep their exact bytes, as above. BACKLOG 79 (e) (no timer removes a sent file; the two
docstrings' "after a day") stands at `5802103`.

*2026-12-01 (the review of `88bbccd`, BACKLOG 79 (b); branch `wt/r12-jobstart`, not reviewed yet then; corrected 2026-12-02: the lane was reviewed and rechecked in R12 and merged, `dc8abba`, the branch at `f219a9e`; not reviewed externally since; the receiver it changed was retired on 2026-12-02, §2.3):* **a Get claims
the sent file it takes.** A second file sent for a role already in a Get's batch, taken while that Get started its
job, discarded the held file (`file_intake.take_sent`, `discard_upload`) between the Get's resolution and its link
into the job's staging, and the start failed ("could not be put in the job's staging"). The receiver now has
`claim_upload(kind, upload_id, environ=None)`, `resolve_upload`'s checks with the file claimed under the receiver's
lock, the lock `discard_upload` takes, and `release_upload(upload_id, *, taken)`, which every claim is given when the
start ends. While claimed, a discard marks the file let go and leaves it to the job, the sweep leaves it, and a second
claim is refused in words. Released `taken`, the job holds its own name and the receiver removes this one and forgets
the id; not taken, the file stays held for the page, or is removed if the page let it go meanwhile. A discard that
lands before the Get claims the file still removes it, and that Get is refused before anything starts ("No sent file
waits under that id …"), naming no job. Nothing on the page changes. Tests:
`tests/unit/test_acquire_sources.py::TestASentFileLetGoWhileAGetStarts`.

*2026-12-01 (the lane's review, JS-3; branch `wt/r12-jobstart`, not reviewed yet then; corrected 2026-12-02: the lane was reviewed and rechecked in R12 and merged, `dc8abba`, the branch at `f219a9e`; not reviewed externally since; the receiver it changed was retired on 2026-12-02, §2.3):* **79 (b) is narrowed, not
removed.** Gradio reads a Get's batch (the `drawn` state) when `_on_get` starts in the acts' group, not at
`_after_the_choices` (Gradio 6.30's `Blocks.preprocess_data` reads a `gr.State` input from the session as the event is
processed), so a role's file answered before `_on_get` starts is in its batch. The window left is in the process,
between `_on_get` reading the batch and `_plan` claiming its files: a role's file the page replaces or removes there
(`_on_sent`, `file_intake.take_sent`, in the selection group) is gone when the Get claims it. Closing it would need the
batch read and the claim in one step, which Gradio does not give a handler, or a claim held from `_after_the_choices`
across a client round trip, which a closed tab would leave held. That Get is now refused in true words, before
anything starts: "The file sent for HPO was replaced or removed on the page after Get read its choices. Press Get
again. Nothing was started." (the receiver remembers the ids of the role files the page let go, the last 256,
`uploads._LET_GO_WORDS`); the words above, "No sent file waits under that id …", were untrue for it. A file the
receiver removed itself (its folder changed, or its file is gone) keeps its own words. Test:
`TestASentFileLetGoWhileAGetStarts::test_a_file_the_page_let_go_before_the_claim_is_refused_in_its_own_words`.

*2026-12-01 (the lane's review, JS-1):* **an import writing into the results registry is registered with the
receiver as a send into it is** (`uploads.importing(environ=None)`, a context manager: the registry as read in the
import's reading, under a key of its own in the receiver's open set), so `open_upload_reason` answers the `"uploads"`
gate for it ("a version is being imported into the results registry") and an Apply of the registry waits until the
import has ended. As for a send, the gate names no folder, so an Apply of the source files folder waits too (79 (d)).

### 2.4 Server intake pick (sources lane)

```python
INTAKE_SUFFIXES = {"cases": (".json",), "hpo": (".obo", ".owl"), "mondo": (".obo", ".owl"),
                   "phenotype_hpoa": (".hpoa",), "genes_to_phenotype": (".txt", ".tsv")}
def list_intake_files(environ=None, *, kind: str = "cases") -> Listing        # default keeps every caller as is
def resolve_intake_file(name: str, environ=None, *, kind: str = "cases") -> Path
```

- The rules stay the same: listed by name only, confined (`_inside`), regular files, a stat and no read, and resolve
  re-checks the name.
- A picked source file is **copied**, read once while hashed, into the job's own staging. The user's file is never
  moved or linked.
- Legacy files (`data/external/*`, `~/.shepherd/ontologies/*`) are adopted by placing them in the import folder and
  picking them. Their receipt says `server_file` with an unknown origin.

*2026-11-29, at integration (L-sources, merged in `bf0273b`):* `environ` is keyword-only in both,
`list_intake_files(*, environ=None, kind="cases")` and `resolve_intake_file(name, *, environ=None, kind="cases")`;
every caller at the merged head passes it by name.

### 2.5 Role validation and verification levels (sources lane, which also owns the parser)

`source_store.LEVELS = ("received", "format_ok", "buildable")`:

| Level | Ontology (`hpo`, `mondo`) | Annotation (`phenotype_hpoa`, `genes_to_phenotype`) |
|---|---|---|
| `received` (downloaded, uploaded or copied) | Every byte arrived: the declared length matched, the size is within the limit, and the SHA-256 is of the bytes written | same |
| `format_ok` | The content is OBO (`format-version:`) or OWL/RDF (`<?xml` / `<rdf:RDF`). An HTML page is refused here. | Not HTML, and valid UTF-8. A header recognised as the **other** annotation role is refused with that name. |
| `buildable` | `OntologyLoader().load(path, expect=role)` passes: the build's own parse, role check and imports refusal | `HPOAnnotationParser().scan(role, path)` finds at least one annotation row in the build parser's structural form |

- Only `buildable` is published.
- A failure keeps the level reached and its reason in the job's progress: "Received 35.8 MB; this is an HTML page,
  not an annotation file." A truncated download is refused at `received`.
- "Buildable" means that one file reads as its role. The MONDO pairing (the OMIM/ORPHA mapping) is checked by the
  build. The existing counters say how many rows did not map.

**Parser changes** (`src/data_sources/hpo_annotations.py`; they also fix BACKLOG 19.13 at its shared root):

```python
class AnnotationFormatError(ValueError)                       # names the file, the role and why
class AnnotationRead(NamedTuple): sha256: str; size_bytes: int; declared_version: Optional[str]
class HPOAnnotationParser:
    last_reads: Dict[str, AnnotationRead]                     # set by every parse_* and scan
    def parse_phenotype_hpoa(self, path) -> List[Dict]        # return unchanged; read_once, then parse those bytes
    def parse_genes_to_phenotype(self, path) -> Tuple[List, List]
    def scan(self, role: str, path) -> AnnotationScan         # rows, rows_with_hp_id, declared_version; no MONDO needed
```

- There is one structural row generator, used by `parse_*` and `scan`. It reads the bytes of `read_once` with
  `io.TextIOWrapper(io.BytesIO(read.data), encoding="utf-8")`, the same text semantics as `open(path, "r")`.
- **It keeps today's row rule exactly** (`hpo_annotations.py:160-170`, `:250-261`): a line starting `#` is skipped,
  and in genes_to_phenotype one starting `gene_id` too; then `line.strip()`; an empty line is skipped; the line is
  split on tabs; fewer than 4 fields is skipped. So the same files give the same graph and the same fingerprint (G8,
  T04.4), and a test pins that (§5.4). The header recognition of `format_ok` is a separate check in `scan`. It does
  not change which rows a parse keeps.
- `scripts/audit_generator_fidelity.py:410-430` **keeps its own reader**. It audits the generator's output against
  the raw file under its own documented rule (`rstrip("\r\n")`, for the leading-tab case), and an audit that reused
  the code it checks would prove less. It is listed as retained in §3 for A22.
- An HTML start or zero structural annotation rows raises `AnnotationFormatError`, in the build as well (no more
  silent empty graphs). Rows that do not map to MONDO stay counted, as today, and are not a refusal.
- The declared version comes from `#version:` (or `#date:`) in phenotype.hpoa. genes_to_phenotype.txt declares none,
  so it is `None`.
- The build records `parser.last_reads[role].sha256`. The `file_sha256(path)` calls at
  `build_knowledge_graph.py:350-351` are deleted.

*2026-11-29, at integration (L-sources, merged in `bf0273b`):* `buildable` for an annotation file needs at least one
row with an `HP:` term in the role's own column (`AnnotationScan.rows_with_hp_id`), not only a structural row. The
build's parse refuses a file with no such row, and a file whose header is the other annotation role's, with
`AnnotationFormatError`. The rows a parse keeps are unchanged (the row rule above).

### 2.6 Managed source store and receipts (sources lane)

**Layout.** Content-addressed, immutable, under the sources folder. Never an ontology root: candidate search is
top-level only, and the files sit two levels down.

```
<sources_dir>/
  .incoming/                      staging this system owns: up-<uuid>[.part] (sent, not yet used),
                                  <job_id>/ (a job's own staging, its sent files included; removed at its end)
  <role>/<sha256>/<canonical name>     hp.obo|hp.owl, mondo.obo|mondo.owl, phenotype.hpoa, genes_to_phenotype.txt
  <role>/<sha256>/receipt-<YYYYmmddTHHMMSSZ>-<job_id>.json     one per acquisition, never rewritten
```

- Canonical names keep the provenance `filename` the same as a CLI build's, and no user-given name becomes a server
  path (A06).
- Identical bytes are one file with several receipts (A07).
- Different bytes are a new directory, and the old one is untouched.

**Receipt.** JSON, mode 0644, written with `write_json_atomic` under a name unique to the job (timestamp and job
id), and never rewritten:

```json
{"format": "shepherd-source-receipt/1", "role": "phenotype_hpoa",
 "sha256": "<64 hex>", "size_bytes": 35816037, "filename": "phenotype.hpoa",
 "declared_version": "2026-09-02",            "verification": "buildable",
 "method": "download",                         "locator": "https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa",
 "resolved": ["https://github.com/obophenotype/human-phenotype-ontology/releases/download/v2026-09-01/phenotype.hpoa",
              "https://release-assets.githubusercontent.com/github-production-release-asset/41063438/30a4…"],
 "counts": {"rows": 270000, "rows_with_hp_id": 269000},
 "acquired_at": "2026-11-29T07:15:05Z", "job_id": "sources-20261129-071505-ab12cd"}
```

- `method` is one of `download`, `upload`, `server_file` or `adopted`.
- `locator`:
  - for a download, the requested URL through `strip_credentials`;
  - for an upload, the plain-checked original basename;
  - for a server file, its import-folder name;
  - for an adoption, `null`.

  *2026-12-02 (the browser upload retired; CP0 status):* no new receipt has the method `upload`, and one an older job
  wrote reads as before ("From this computer"). `.incoming/` holds a job's staging only; what the receiver left there
  (`up-<uuid>[.part]`) is removed at the service's start once a day old (`retired_uploads`).
- `resolved` holds the redirect hops through `strip_credentials`. The signed query is dropped.
- The release tag in a hop is a **locator**, not a declared version.
- *2026-12-20 (KG K01 part 1, BACKLOG 123; on `wt/k`, not merged into `main`):* the release is not read from a hop
  either. It is derived from what the file declares by the rule **`release-of/1`** (`src.config.kg_sources`:
  `RELEASE_RULE`, `release_of`; HPO and MONDO from the `releases/YYYY-MM-DD` part of their `data-version`,
  phenotype.hpoa from that part of its `#hpo-version:`, the gene file none; a declaration without that part is
  `unreadable`, never guessed), and a receipt written since then records it in five **optional** fields after the
  13 above: `release`, `release_basis` (`declared`, `requested`, `unreadable`, `none`), `release_request`,
  `product` (a download's: the last part of the address asked; an import-folder or Check file's: its own name) and
  `release_rule`. `RECEIPT_FORMAT`, `METHODS`, `LEVELS`, `SOURCE_ROLES` and the 13 required fields are unchanged,
  so every older reader reads such a receipt (it ignores extra keys). `read_receipt` reads the five only when
  present; one it cannot read is `None`, named in `Receipt.unreadable` ("not readable"), and never makes the file
  unusable. A receipt written before then has none and is never rewritten; `kg_sources.release_now` reads a release
  for it at read time, labelled `read_now`, never written. A release Get (choice `release`, `acquire_sources.py
  --release ROLE=RELEASE`) fetches one address, never a fallback, and keeps the file only when it declares that
  release or declares nothing (`requested`); its Retry uses the address its job recorded.

```python
# src/kg/source_store.py
SIZE_LIMITS = {"hpo": 250 * MB, "mondo": 1 * GB, "phenotype_hpoa": 250 * MB, "genes_to_phenotype": 250 * MB}  # decimal, §4.2
@dataclass(frozen=True) class Receipt: ...fields above...
@dataclass(frozen=True) class StoredSource: role; sha256; path; size_bytes; receipts: Tuple[Receipt, ...]; problem: Optional[str]
def list_store(root: Path) -> List[StoredSource]       # stats and small receipt reads only; never hashes
def resolve(root: Path, role: str, sha256: str) -> Path   # needs a buildable receipt, else SourceRefused
def publish(root: Path, role: str, staged: Path, receipt: Receipt) -> StoredSource
def read_receipt(path: Path) -> Receipt                # json.loads: one pin entry
# src/kg/acquire.py
@dataclass(frozen=True) class AcquireItem: role: str; method: str; urls: Tuple[str, ...] = (); path: Optional[Path] = None; locator: Optional[str] = None
def verify_source(role: str, path: Path) -> Verified   # §2.5; raises SourceRefused(level_reached, reason)
def acquire(root: Path, items: Sequence[AcquireItem], *, job_id: str, policy, progress: JobProgress) -> List[ItemResult]
```

**`publish`, in order:**

1. `file_modes.place_new(staged, <dir>/<name>)`: the existing no-clobber placement (`_place_new`,
   `file_modes.py:256-276`, made public), a hard link, or on a filesystem without hard links an exclusive claim then
   a replace. A raw `os.link` would lack that fallback. If the file is already there (`EEXIST`), it must match the
   size, and only a receipt is added.
2. Write the receipt. The receipt is the commit point for "usable".
3. Remove the staged name.

A crash between steps 1 and 2 leaves a complete, digest-named file without a receipt. It is listed as
"Origin unknown · Not checked" and can be adopted with **Check**: a sources job with `method="adopted"`. That job
re-verifies the file and its digest against the directory name, then adds a receipt with an unknown origin. Nothing
fabricates history.

**Thin wrappers.**

- `server_lists.list_sources(environ=None) -> Listing` wraps `list_store` (items with `role`, `sha256`,
  `size_bytes`, `filename`, `declared_version`, `receipts`, `problem`).
- `server_lists.resolve_source(role, sha256, environ=None) -> Path` wraps `resolve`.

**Service and child.**

```python
# src/api/services/source_acquisition.py
@dataclass(frozen=True) class RequestItem: role: str; method: str; url: Optional[str] = None   # url = explicit one-off
    intake_name: Optional[str] = None; upload_id: Optional[str] = None; sha256: Optional[str] = None  # sha256: Check
def start(items: Sequence[RequestItem]) -> Dict[str, Any]   # one batch: resolves the snapshot once, writes the plan,
                                                            # moves sent files into the job's staging, start_data_job
def retry(job_id: str) -> Dict[str, Any]                    # a new job for the failed items of job_id, from its record
```

*2026-12-02 (the browser upload retired):* `RequestItem` has no `upload_id`, `start` moves no sent file, and a new job's
choice is one of `configured`, `url`, `server_file` or `adopted` (`source_acquisition.CHOICES`); `upload` is read in an
older job's record only.

The job record's `inputs` hold each item's **choice** (`configured`, `url`, `server_file`, `upload` or `adopted`) beside
the snapshot resolved from it. **Retry** starts a new job, with a new id (T02.8), for the failed items:

- a configured item takes the URLs configured **now**: a retry is the next job, and a new job takes a new snapshot
  (T01.4);
- a one-off URL is reused as recorded;
- an import-folder file is resolved again by its name (refused if it is gone);
- a Check is repeated on the same digest;
- an upload item is **not** retried, because its bytes left with its job. The GUI offers "Send the file again".
  *2026-12-02: nothing is sent again (the browser upload retired). Such an item, in an older job's record, is still not
  retried and never skipped unsaid: `retry` answers it in `not_retried` with "The browser upload no longer exists. Add
  the file from the import folder." (`UPLOAD_RETIRED`), and refuses a job that has nothing else to retry in those
  words. Sources leaves it out of Retry's count and shows the words in the file's details; with nothing else to retry,
  Get stands in Retry's place.*

`retry` refuses, with the job's words, a job that is still running or that has no failed item. A build has no retry
function: **Build again** submits the build form through the same `start_build` (§2.8). The form keeps its values
after a failure, and after a refresh it is refilled from the record (`BuildForm.from_inputs(job["inputs"])`), so the
user can change the name or the budgets before building again.

```
scripts/acquire_sources.py --sources-dir DIR [--job-id ID] [--progress-file F] ROLE=SOURCE [ROLE=SOURCE ...]
   SOURCE: an http(s) URL (repeat the role for fallbacks, in order), an absolute file path, or "default"
           (the configured URLs, resolved once at start; the runner never passes "default")
   exit 0 every item buildable; 1 any item failed (the others are published); 2 settings error; 130 cancelled
```

The runner's plan is the same argv. `start` renames each sent file from `.incoming/up-<uuid>` into the job's own
`<sources_dir>/.incoming/<job_id>/` before the child starts (§2.3). A path there is an upload, recorded as `upload`,
and removed with the job's staging at its end, published or not. Any other path is copied, read once while hashed,
and recorded as `server_file`. Items run one after another, in role order. A cancelled job publishes nothing more.
*2026-12-02 (the browser upload retired):* `start` moves no sent file, and a path in the source files folder's own
`.incoming/` (a job's staging, or what the receiver left) is refused by `acquire_sources.py` before anything runs,
exit 2 ("… is not a source: place it in the import folder"), never recorded as `upload` or `server_file`; `kg.acquire`
refuses the method `upload`.

*2026-11-29, at integration (L-sources, merged in `bf0273b`; the code as built, where it differs from §2.3 and this
section):*

- **The child's argv** adds `--allowed-host HOST` (repeatable: the deployment's `ontology.allowed_hosts`, which the
  service reads in its snapshot and passes, so the child reads no settings) and `--name ROLE=NAME` (a sent file's
  original basename, for its receipt). Run by hand without `--job-id`, `acquire_sources.py` takes an id from the
  runner's own form (`training_manager.new_job_id("sources")`).
- **A sent file is linked, not renamed**: `source_acquisition.start` hard-links it into the job's staging (a copy where
  the folder's filesystem has no hard links, `_give_to_job`) and removes its `.incoming/up-<id>` name only after
  `start_data_job` has started the job, so a start that is refused leaves the sent file where it was. The import of
  `src.api.services.uploads` is lazy, inside `_plan`, and only for an upload item: until L-intake-eval merges, the
  upload path is tested through a stand-in (`resolve_upload` and the sweep with the link are checked once it merges).
- `SourceRefused` (the store's refusal, with the level reached) is defined in `src.kg.source_store`; `kg.acquire`
  raises it, and `server_lists.resolve_source` catches the store's and raises `ServerListRefused` with its words. A
  receipt is written by `write_json_atomic`, mode 0644.
- **Check refuses a file that already has a buildable receipt** ("… is already checked; there is nothing to adopt.").
- **Retry with sent files**: an upload item is not retried; `retry` answers `not_retried`, `{role: "Send the file
  again"}` (`SEND_AGAIN`), beside the new job for the other failed items.
- **The commit point is the batch, not the item.** The child writes the stage `published` once, after the batch, and
  only when every item was kept (exit 0). A batch with an item not kept exits 1 with what was kept published, as the
  exit table says.
- **Exit 130 is also an orphaned child's** (`JobOrphaned`, its own words: "Stopped: …; this job's staging was
  removed."), not only a cancel's. The build child exits 1 when orphaned (§2.8, dated line). The integrator kept both as
  recorded: nothing reads the exit of a child whose service is gone.
- **A narrow window, recorded, not closed:** a cancel that arrives while the last file is being published waits for
  that publish (`src.utils.interrupts.interrupt_deferred`, so a file never lands without its receipt) and then ends
  the job as `cancelled`, although every file was kept with its receipt. Nothing is lost; the job's words understate
  what was kept. Closing it needs `src/utils/interrupts.py`, which no lane owns this round (§6, item 14).
- The integration tests admit `127.0.0.1` through `ontology.allowed_hosts`, through a temporary `DEFAULT_CONFIG_PATH`;
  the production policy is unchanged.
- Not tested: the TLS paths of the whole-transfer deadline; Windows.

*2026-11-29, at integration (L-intake-eval, `81bce93`):* the upload path no longer runs through a stand-in.
`tests/unit/test_acquire_sources.py`'s `sent` fixture sends its file through the real receiver
(`tests/fixtures/uploads.py`), and `tests/unit/test_uploads_route.py::test_a_sent_file_taken_into_a_job_keeps_its_bytes_when_the_sweep_runs`
checks `resolve_upload` and a sweep between the link and the start: the sweep removes only the `.incoming/up-<id>`
name, and the job keeps the file and publishes it with an `upload` receipt. The TLS deadline paths and Windows stay
untested. *2026-12-01 (BACKLOG 79 (b), §2.3's dated line):* the Get claims the sent file (`uploads.claim_upload`), so
that sweep now leaves the `.incoming/up-<id>` name too, and the Get's release removes it once the job has started.

*2026-11-30, at integration (the T08 fixes, `25d54f0`, `eae9f29`, `13df589`):*

- **A receipt's `counts.rows` no longer counts the role's header line** (A20's F6): `HPOAnnotationParser.scan` skips a
  first structural row whose first field names the role's columns (`_HEADER_FIELDS`), so the fixture's phenotype.hpoa
  reads 24 rows and genes_to_phenotype.txt 21 (25 and 22 before). The rows a build parses are unchanged; a receipt is
  never rewritten, so one written before keeps its count.
- **The roles have one home** (A22's F3): `kg.acquire` imports `ONTOLOGY_ROLES` and `ANNOTATION_ROLES` from
  `src/config/kg_sources.py` and no longer lists `ONTOLOGY_ROLES` in its `__all__`; the parser's `ANNOTATION_ROLES` is
  the same tuple. Its refusals say sizes by `file_modes.size_words` (§2.3, dated line) and name a URL by
  `kg_sources.strip_credentials` (§2.2, dated line).
- **The policy refusal's words** (A20's F1, the words only): `_TRANSFER_WORDS["refused_by_policy"]` reads "the address
  or a redirect is refused: only public addresses and hosts an administrator allowed are fetched", true whatever the
  deployment admits and naming no setting (§6 question 2), and whole within Sources' 140-character lead. What the
  policy refuses is unchanged; that the GUI cannot admit a host, and that Change source… Save does not warn of one, is
  BACKLOG 83.

*2026-12-01, review fixes DS-R3 and DS-R1 (the external review of `88bbccd`):*

- **`publish` step 1 compares content, not size** (DS-R3). A file already at the digest's name is reused only when it
  is a regular file that hashes to that digest (`fingerprint.file_sha256`, one pin entry, `source_store._kept_problem`:
  the same no-clobber rule as `cohort_registry._keep_source`, which hashes with `fingerprint.read_once`). Anything else
  is refused at `buildable`, no receipt added and nothing replaced, its reason naming the case: the copy kept as
  <12 hex> "does not match its digest" (another size, or another hash), "is not a regular file" (a link or anything
  else), or "cannot be checked" or "cannot be read" (the system's words). Size alone let a kept file damaged in place,
  its size the same, be vouched for by a new buildable receipt. The hash is taken only when the name is taken (the
  same bytes got again, an upload of them, or Check); `list_store` and `resolve` still hash nothing. *Corrected
  2026-12-01 (R12S-6, the review of this fix): this line said every case was refused with "does not match its digest"
  and that the check used `_keep_source`'s function; and its quoted words ended in their own way forward, which
  R12S-4 below removed.*
- **A receipt is read as plain data** (DS-R1). `read_receipt` holds the receipt's fields to
  `checkpoint_paths.plain_data` before its own field checks, so a string that is not text (a lone surrogate, which
  JSON's escapes allow) makes that receipt unreadable, its file's problem naming the field and never the value; the
  other files list and draw as before. Valid text of every script is kept as written. A digest directory, and an
  import-folder file (`server_lists._intake_item`, §2.4), whose name is not UTF-8 is listed with backslash escapes
  (`checkpoint_paths.shown_path`, BACKLOG 66's rule) and never offered; either one used to make the whole Sources view's
  answer fail.

*2026-12-01, the review of those fixes (R12S-1 to R12S-7):*

- **`publish` adds a receipt only where the store then lists the file usable** (R12S-3). Once the file is placed or
  found to be those bytes, the digest's folder is read as `list_store` reads it (`_digest_entry`); an entry a new
  receipt does not make usable (a receipt beside the file that cannot be read, names another file or describes other
  bytes) is refused at `buildable` with the store's own reason, naming that receipt, and no receipt is added. Getting
  the file again, or Check, beside a receipt that cannot be read had been reported kept and buildable while the store
  went on listing the file not usable. Once that receipt is removed, the same Get keeps the file.
- **The store states the fact, the page the way forward** (R12S-4). A refusal's reason no longer ends in advice
  ("remove it … and retry", which Sources' own "Retry, change the source, …" then doubled, inviting a Retry refused
  again). `SourceRefused.cause` names what is in the way (`KEPT_COPY_DIFFERS`, `KEPT_RECEIPT_UNUSABLE`; None for a
  copy that could not be looked at), `ItemResult.cause` and the job's progress item (`"cause"`, written only when
  there is one) carry it, and Sources chooses the way forward by it (`source_store.way_forward`: "Remove that copy
  from the source files folder, then retry.", or "…then send the file again from this computer." for a sent file).
  *Corrected 2026-12-01 (R12S-R4, the recheck of this fix): this line named `sources_view.REMOVE_BY_CAUSE`; the table
  moved beside the codes, to `source_store`, so the command line reads it too (below).*
  *2026-12-02: a sent file's way forward is "…then add the file from the import folder." (the browser upload
  retired; an older record's sent file is never retried, and Retry says why).*
- **A receipt that cannot be read is named once, by its file name** (R12S-7). `read_receipt`'s reason no longer
  repeats the receipt's absolute path (its folder is the digest's, which the page shows); `_digest_entry` names the
  receipt. Sources draws a file's receipt facts under its row, across the table (`sources_view._details_row`), where
  the narrow Acquired cell left them a few pixels wide at the display floor.
- **The plain-data rule reaches the dataset record and the settings file** (R12S-1, R12S-2). The rule moved, unchanged,
  to `src.config.plain_data` (the lowest layer that reads such a file; `checkpoint_paths` re-exports it).
  `provenance.validate_record`, the record's one rule for its reader and its writer, holds the record to it first: a
  record a manifest binds whose declared version holds a lone surrogate read as *verified* and made the workspace
  listing and the whole Datasets answer fail; it is now *unverifiable*, and no build writes one.
  `deployment_settings.parse` holds the whole settings file to it: a source URL or a path holding one was read as
  fine and made the Sources view's answer fail for every role; the file now reads as unreadable, with its existing
  words naming the place.

*2026-12-01, the recheck of those fixes (R12S-R1 to R12S-R5):*

- **The legacy YAML is held to the same rule** (R12S-R1). `load_ontology_settings` holds what it takes from
  `configs/deployment.yaml` or an explicit `config_path` (`ontology.sources`, `ontology.allowed_hosts`,
  `paths.ontology_roots`) to `src.config.plain_data` and refuses the file with its existing refusal
  (`OntologySettingsError`, "… holds a value that is not plain data: ontology.sources.mondo[0] is not text: …"), the
  place named and never the value; `source_settings_view` says it as every role's problem. A source URL holding a lone
  surrogate (YAML's double-quoted `"\ud800"`) had passed the scheme check and made the Sources view's answer fail for
  every role, as the settings file did before R12S-2. Only those three values: the file is shared (the launcher reads
  its `defaults` and `platforms`), and a YAML date or a number as a key elsewhere reaches no answer from this reader.
- **So is the workspace build record** (R12S-R2). `artifacts._build_record_problems`, the build record's one rule for
  its writer and its reader, holds `workspace_build.json` to the rule first: a code revision holding a lone surrogate
  read as *recorded* and made GET /workspaces fail to encode; it is now *not recorded*, the field named, and no build
  writes one.
- **A receipt in the way is said fact first** (R12S-R3). A `KEPT_RECEIPT_UNUSABLE` reason starts with the fact and its
  consequence (`source_store.RECEIPT_IN_THE_WAY`: "the copy kept as <12 hex> is not usable while a receipt beside it
  cannot be used"), then "no receipt was added", then each receipt's own why, which names it. Sources leads with
  those first words alone (`sources_view.LEAD_BY_CAUSE`), whole, and shows the whole reason under Details › Why. Put
  first, the receipt's own why (a 60-character file name and a field code) had filled the 140-character lead, which
  was cut inside its parenthesis before the consequence.
- **One table of ways forward** (R12S-R4). `source_store.REMOVE_BY_CAUSE` and `way_forward` sit beside the codes; Sources
  and `scripts/acquire_sources.py` both read them, so the command an operator runs by hand ends such a refusal with
  the way forward the page gives ("… Remove that copy from the source files folder, then retry."). Since R12S-4 it
  had printed the store's fact alone.

*2026-12-01, the third recheck (R12S-R3-N1, R12S-R3-N2):*

- **Every file the Datasets answer and GET /workspaces parse is held to the rule, first and alone** (R12S-R3-N2).
  `artifacts.read_split_manifest` (the manifest's one reader: the listing, the Datasets details and binding,
  training, serving and measurement) and `cohort_registry.resolve_version` (a version's one read) now refuse a
  manifest that is not plain data with their existing refusals, naming the place and never the value: a lone
  surrogate in `allocation.seed` or `artifacts.kg` had made the whole Datasets answer (and, for `artifacts.kg`,
  GET /workspaces) fail, and one in a version's `dataset_record.origin` or a count's name was read as a good version
  and carried into the page's data, which every later drawing reads. `generate_training_samples` holds the
  manifest it writes to the same rule before anything is written. The receipt, job-record and progress readers
  (`read_receipt`, `training_manager._read_record`, `job_progress.read_progress`) apply the rule before their own
  shape checks, over the whole file. `tests/unit/test_answers_hold_plain_data.py` holds the class: it plants a lone
  surrogate in every string value and every key of every file those answers parse (found by the parser, not by a
  list), one at a time, and requires each listener output to encode (the page's state too, which Gradio keeps on
  the server and every later drawing reads), the rule to name the planted place and the answer to read the file as
  not usable. The walk also found a manifest that binds no `artifacts.kg` (or one that is not a
  digest): the listing reached the dataset record's verifier without the graph check training runs first, and the
  record's mismatch words failed on it, so GET /workspaces answered 500. `verify_dataset_record` now refuses it as
  the graph check does ("records no digest for kg").
- **A workspace folder whose name is not text** (R12S-R3-N2) is listed with backslash escapes (BACKLOG 66's rule,
  `server_lists._name_not_text`), not trainable and never read, resolved or found by name; it had made the Datasets
  answer and GET /workspaces fail for every viewer.
- **The legacy YAML's walk is bounded** (R12S-R3-N1). `load_ontology_settings` walks what it takes within the bounds
  of a loader that shares parts (`plain_data.PLAIN_DEPTH`, `PLAIN_VALUES`, moved beside the rule; the checkpoint
  readers pass the same), so a few lines of nested YAML aliases are refused at the bound at once ("… ontology.sources
  holds more than 10000 values") instead of being walked value by value at every Sources drawing.

### 2.7 Job runner: resource classes, records and projections (jobs lane)

**One runner and one lifecycle** (spawn, process group, monitor, log tail, stop escalation, shutdown), with two
slots:

```python
GPU, DATA = "gpu", "data"
@dataclass(frozen=True) class JobType: ...existing...; resource: str = GPU
# The two data rows are added by the lanes that add their scripts (L-sources, L-build; §5.8):
JOB_TYPES["sources"] = JobType("sources", "A source download", "No source download is running",
                               "scripts/acquire_sources.py", "cancelled", resource=DATA)
JOB_TYPES["build"]   = JobType("build", "A workspace build", "No workspace build is running",
                               "scripts/build_knowledge_graph.py", "cancelled", resource=DATA)
self._slots: Dict[str, Optional[_Job]] = {GPU: None, DATA: None}
_active = property(lambda self: self._slots[GPU])       # read-only: never a second truth (N06)
```

**How the slots behave.**

- `_slot_refusal_locked(kind)` refuses when the runner is closed or `_slots[kind.resource]` is busy. It reads
  `lock_state()` **only** for `resource == GPU`.
- A data job does not read or take the GPU lock, does not block `serving_refusal`, does not show on the GPU chip
  (`active_job` and `gpu_state` read the GPU slot), and runs without CUDA or a workspaces root. For a download, only
  the sources folder is needed. For a build, the workspaces root and the sources folder are needed.
- There is one data slot per service: one download batch or one build at a time. A second data request is refused
  with the running job's noun.

**New public methods** (`TrainingManager`):

```python
def new_job_id(self, kind: str) -> str                                     # f"{kind}-{YYYYmmdd-HHMMSS}-{6 hex}"
def start_data_job(self, kind: str, *, job_id: str, args: Sequence[str], inputs: Mapping[str, Any],
                   owned_paths: Sequence[Path]) -> Dict[str, Any]          # {"success","job_id","status","error"}
def cancel_job(self, job_id: str) -> Dict[str, Any]                         # exact id; another or ended job: refused
def job_status(self, job_id: str) -> Optional[Dict[str, Any]]
def last_job(self, kind: str) -> Optional[Dict[str, Any]]                   # memory, else the newest record
def get_log(self, job_type: str, job_id: Optional[str] = None) -> Dict[str, Any]
    # unchanged {"job_type", "job_id", "lines"} (readers: test_page.py:937, probe :4666, :5418, :5555,
    # tests/integration/test_job_runner_measure.py, test_job_runner.py:1107); job_id picks that job, or refuses
def busy_reason(self, resource: str = GPU) -> Optional[str]
def run_with_slots(self, action: Callable[[Callable[[str], Optional[str]]], T]) -> T
    # run_while_idle stays as its projection until L-settings switches its one caller, then is deleted (§5.8)
def stop_training(self, job_id: Optional[str] = None); def cancel_test(self, job_id: Optional[str] = None)
def close_if_idle(self) -> bool                                             # every slot idle
def end_running_jobs(self) -> List[Dict[str, Any]]                          # replaces end_active_job; parallel
def open_records(self, directory: Optional[Path]) -> List[str]              # startup: mark interrupted
def job_records_directory(environ=None) -> Optional[Path]   # state_directory()/jobs/<instance_key(PROJECT_ROOT, settings file)>
```

**Data job status** (`job_status` and `last_job`):

`{"job_id", "kind", "noun", "resource", "status", "started", "ended", "elapsed_seconds", "exit_code",
"error_message", "inputs", "progress", "after_publish"}`

`status` is one of `running`, `stopping`, `completed`, `failed`, `cancelled` or `interrupted`.

**The child contract.**

- The runner appends `--job-id <id> --progress-file <records>/<id>.progress.json`.
- The child reports through `src/utils/job_progress.py`:

  ```python
  class JobOrphaned(BaseException)
  class JobProgress:                       # path None = no file (CLI by hand)
      def __init__(self, path: Optional[Path], *, min_interval: float = 0.5)
      def stage(self, name: str, *, role: Optional[str] = None, total: Optional[int] = None, unit: Optional[str] = None)
      def advance(self, done: int, total: Optional[int] = None)     # throttled; calls check_parent
      def item(self, role: str, level: str, *, reason=None, sha256=None, size_bytes=None)
      def check_parent(self)               # os.getppid() changed -> JobOrphaned
  def read_progress(path: Path) -> Optional[Dict[str, Any]]        # json.loads: one pin entry
  ```

  The progress file is
  `{"format": "shepherd-job-progress/1", "job_id", "updated_at", "stage", "role", "done", "total", "unit", "items": {role: {"level", "reason", "sha256", "size_bytes"}}}`.
  It is written atomically. `total` is `null` when unknown. There are no fake percentages and no ETA.
- `check_parent()` runs at every tick **and immediately before every publish**. An orphaned child (the service
  died) cleans its own staging and exits before it publishes anything.
- **Publishing is the commit point.** After a successful publish, the child ignores SIGINT, writes the stage
  `published`, and exits 0.

**Job records** (only what restart recovery needs; this is not a history database).

- Each record is `<records>/<job_id>.json`, mode 0600, written with `write_json_atomic`. The newest 50 per kind are
  kept.
- The record is written **before** `Popen` (status `starting`), updated with the pid after it, and closed at the
  end:

  ```json
  {"format": "shepherd-job-record/1", "job_id": "build-20261129-071505-ab12cd", "kind": "build", "resource": "data",
   "status": "running", "owner_pid": 1234, "pid": 5678, "started": "…Z", "ended": null, "exit_code": null,
   "error_message": null, "inputs": {…plain data…}, "owned_paths": ["/…/workspaces/.build-build-20261129-071505-ab12cd"]}
  ```

- **Startup** (`main.py` `lifespan`, after `_open_the_gpu_slot`): `open_records(job_records_directory())`.
  - Every record in `starting`, `running` or `stopping` whose owner process is gone (`owner_pid` not alive and not
    this process) becomes `interrupted`. The launcher's instance lock makes a live second owner impossible in a
    normal start, and the liveness check keeps a hand-started second service safe.
  - Its `owned_paths` are removed.
  - If its progress reached `published`, the record says "Interrupted after the workspace was published; it is
    complete."
  - Nothing is relaunched.
- **Removal safety.** An owned path is removed only when its name contains the job id and its parent is a
  `.incoming` directory, or the workspaces root **recorded in the job's own record** (`inputs`), compared by resolved
  path. The setting as it reads now is never the judge, so an Apply between a job's start and its end changes
  nothing about what is removed.
- A job's record `inputs` are plain data. They hold no credential, because no URL that enters a job can carry one
  (§2.1).
- The runner also removes the owned paths after any non-completed end, once the process group is gone. This covers
  a SIGKILLed child.
- Tests and the probe construct `TrainingManager()` without records (`open_records` is never called). Only the
  service persists records.

**Projections kept for existing clients.** These are unchanged in shape and still read the GPU slot and `_last`:
`get_status()`, `get_test_status()`, `get_job_status_word()`, `get_log()`, `active_job()`, `gpu_state()`,
`GET /api/v1/training/status` (`TrainingStatusResponse`), and `serving_refusal`. They never consult the records, so
after a restart training still reads `idle` as today. No new job HTTP route is added: the WebUI reads the runner in
process, as Training and Test do.

**Stop service and Restart.**

- `close_if_idle` and `is_training_active` count every slot.
- The refusal words name the running job's noun. "A workspace build is running" replaces "A GPU job (training or a
  test run) is in progress" whenever the data slot is the busy one.
- `end_running_jobs` stops both slots in **parallel** threads, so `END_ACTIVE_JOB_SECONDS` (110 s) still fits
  `TimeoutStopSec=150`.

*2026-11-29, at integration (L-jobs, merged in `bbaa826`; the code as built, where it differs from the blocks above):*

- **`check_parent` compares `os.getppid()` with the runner's own pid**, which the runner names to the child in
  `SHEPHERD_JOB_OWNER_PID` (`job_progress.OWNER_ENV`, set by `TrainingManager._spawn_locked` for a data job). So a
  child adopted before it built its `JobProgress` is orphaned at its first check. A child started by hand with a
  progress file watches the parent it had when it built its `JobProgress`.
- **A data child starts with SIGINT held** (`training_manager._started_with_sigint_held`, as a test run starts), and
  `JobProgress` unblocks it when it is built: a cancel that arrives while the interpreter still starts waits and is
  taken there. So each child builds its `JobProgress` first, before its staging and its long work.
- `close()` returns the jobs that held a slot, read under the same lock as the closing; `src.api.main`'s
  `_stop_the_running_jobs` stops those (`end_running_jobs`).
- **A record carries `owner_identity`** beside `owner_pid` (on Linux the boot id and the process's start time,
  `_process_identity`), so a pid given to another process after a reboot is not taken for the owner.
- **A build's record `inputs` name the workspaces root under `"workspaces_root"`** (`INPUTS_WORKSPACES_ROOT`), the
  key the removal rule reads; a path is removed only directly in that root or in a `.incoming` directory, and its
  name must hold the job id (`_owned_path_problem`).
- **The interruption words are the runner's, for any data job**: `INTERRUPTED` ("Interrupted when the service
  stopped.") and `INTERRUPTED_AFTER_PUBLISH` ("Interrupted when the service stopped, after its result was published;
  it is complete."); the view words of §4.4 ("after the workspace was published") are L-gui's, from `after_publish`.
- Public in `src.utils.job_progress`: `progress_file(directory, job_id)`, `PUBLISHED`, `FORMAT`, `SUFFIX`. Every job
  type's id is UTC (`new_job_id`).
- `get_log(kind, job_id=…)` refuses an unknown id with an `"error"` key beside its unchanged keys.
- **`busy(resource)`**, the answer `run_with_slots` passes, **raises `ValueError` for a resource it does not know**:
  the `"uploads"` gate (§2.1) is answered by its caller before it (L-intake-eval's hand-off, not on the branch yet).
- **Restart's and Stop service's words** name the running job (`backend_control.running_job_names`, `GPU_JOB_NAME`
  for the GPU slot's job, a data job by its noun). Open (the review's JOBS-R3, residual): when the runner lists no job
  at the moment the Settings note is drawn (a job that ended between the check and the words), the note keeps
  `RESTART_BUSY`'s GPU words (`runtime_settings._restart_busy_words`). Changing that needs the stand-ins in
  `tests/unit/test_webui_gradio6.py` (three tests; no owner this round) and `test_webui_data_locations.py` to put a
  job in the runner; not done.
- Not checked: Windows (the SIGINT hold and `OWNER_ENV`).

*2026-11-29, at integration (L-intake-eval, `81bce93`):* the `"uploads"` gate is on the branch: `data_locations`
answers it from the receiver (`uploads.open_upload_reason`) before it asks the runner's `busy`, for the source files
folder and the registry in effect (§2.3, dated). JOBS-R3's residual is BACKLOG 82 (b).

*2026-11-30, at integration (the T08 fixes, `25d54f0` and `2605b12`):* **`TrainingManager._active` is removed** (A22's
F7): the read-only alias in the block above had no reader left in `src`, `scripts` or the tests (N06: no dead alias
kept), and the GPU slot is read as `_slots[GPU]` only (`tests/unit/test_job_slots.py::test_the_gpu_slot_has_no_second_name`).
The module docstring's "Called by" names the data jobs' services (`source_acquisition`, `workspace_builds`: `new_job_id`,
`start_data_job`, `job_status`) and Datasets' `sources_view` and `build_form` (`last_job`, `cancel_job`,
`running_jobs`, `busy_reason`) (F9). The progress file gains one optional key, `refused` (field → the words after its
name), which only a build refused for its numbers writes (`JobProgress.refused`, §2.8's dated line); `read_progress`
passes it on unchanged, and a file without it reads as before. JOBS-R3's residual (BACKLOG 82 (b)) was examined and
not changed.

*2026-12-01, review fix DS-R1 at the job's display boundary:* a data job's record and progress file are read as plain
data (`checkpoint_paths.plain_data`): `training_manager._read_record` and `job_progress.read_progress` read one holding
a string that is not text (a hand edit: `write_json_atomic` never writes a lone surrogate) as none, as they read a file
of another format. `job_status` and `last_job` carried such a string whole, and Workspaces' build view (an error
message, a workspace name) and the Sources view (an item's reason) failed at every drawing after a restart.

*2026-12-01 (the review of `88bbccd`, DS-R2; §2.1's dated line):* `_slot_refusal_locked(kind)` also refuses a start
resolved from a reading of the saved settings that an Apply has replaced since (`SETTINGS_APPLIED_MEANWHILE`), after
the closed and busy checks and before the GPU lock is read, for the data slot and the GPU slot alike; a start with no
reading held is not asked. `start_from_one_reading(start, environ=None)` is the services' and the pages' way to start
from one reading. *2026-12-01 (the lane's review, JS-1, JS-5):* `TrainingManager.reading_refusal()` asks the same
check under the lock for a step that writes and is no job (the evaluation import's commit, §2.9), and
`SETTINGS_APPLIED_MEANWHILE` has no semicolon (§2.1's second dated line).

### 2.8 Build service and publish (build lane)

```python
# src/kg/workspace_build.py   (the orchestration moved out of scripts/build_knowledge_graph.py; no copy remains)
@dataclass(frozen=True) class SourceInput: path: Path; expect_sha256: Optional[str] = None
@dataclass(frozen=True) class WorkspaceBuildRequest:
    target: Path                                   # <parent>/<name>; must not exist
    sources: Mapping[str, SourceInput]             # GUI: all four; CLI may leave mondo/hpo to roots or a download
    feature_dim: int = 128; samples: Optional[SampleBudget] = None    # None = graph-only (CLI only)
    val_disease_fraction: float = 0.15; sample_seed: int = 42
    settings: Optional[OntologySettings] = None    # snapshot; read once, only if a role has no path
    ontology_cache_dir: Optional[Path] = None; force_download: bool = False
    staging_name: Optional[str] = None             # ".build-<job_id>"; default ".build-<pid>-<8 hex>"
class BuildRefused(Exception)                      # typed: name taken, budgets, unidentified source, digest mismatch
def build_workspace(request, *, verify: Callable[[Path], Any],
                    progress: Optional[JobProgress] = None) -> WorkspaceBuildResult
def select_and_load(loader, ontology, explicit_path, cache_dir, force_download)   # moved _select_and_load
def verify_graph_only(directory: Path, written: WorkspaceWrite) -> None            # graph readers, CLI graph-only
# src/evaluation/workspace_check.py
def verify_workspace(directory: Path)   # moved unchanged from probe_deployment.py:618-660; the probe imports it
# src/ontology/loader.py
class OntologyLoader: def __init__(self, cache_dir=None, *, settings: Optional[OntologySettings] = None)
    def fetch_ontology(self, name, *, force_download, roots=()) -> Ontology      # public; was _fetch_ontology
```

**Order inside `build_workspace`:**

1. Run the phase-one checks before reading anything: the target is absent, `validate_feature_dim`,
   `validate_sample_budgets`, the fraction is in (0, 1), and the seed is an integer.
2. Create `<target.parent>/<staging_name>` with `mkdir(exist_ok=False)`.
3. Load MONDO, then HPO, through `select_ontology_file(explicit_path=…)` and `load(expect=role)`. Check each digest
   against `expect_sha256`.
4. Parse the annotations with the same-read parser and check their digests.
5. Build the graph.
6. `write_workspace(kg, staging, …)`, unchanged.
7. `verify(staging)`: `verify_workspace` for a sampled build, `verify_graph_only` otherwise.
8. `publish_directory(staging, target)`.
9. Report the stage `published` and return.

**Failures, cancel and interruption.**

- Any `BaseException` before step 8 removes the staging directory.
- A name taken at step 8 is refused: nothing is replaced, the staging is removed, and the reason names the
  workspace that appeared.
- Disk full (`ENOSPC`) is a failure with its own words. Nothing is published.
- `--force-download` is never passed by the GUI. Every GUI build is from four explicit store paths. The CLI keeps
  roots and downloads (the retained path of §3).

**`publish_directory(staged: Path, target: Path) -> None`** goes in `src/utils/file_modes.py`, beside
`publish_chunks`:

- **Linux.** `renameat2(AT_FDCWD, staged, AT_FDCWD, target, RENAME_NOREPLACE)` through `ctypes` (the glibc ≥ 2.28
  symbol), then an fsync of the parent.
- **What guarantees no overwrite under concurrency on Linux.** The kernel checks for the name and performs the
  rename as one operation under the parent directory's lock. If any entry named `target` exists (a file, a link, an
  empty directory or a full one), the call fails with `EEXIST` and changes nothing. So of N concurrent publishers to
  one name, exactly one succeeds. Measured in this container (an ext-family filesystem, kernel 6.18): 50 threads gave 1 winner and 49 `EEXIST`; an empty target
  directory gave `EEXIST`, where `os.rename` replaced it silently (`probe/rn_probe.py`).
- **Preconditions, and how far the guarantee reaches.**
  - Staging is created beside the target, so both are on one filesystem.
  - What holds for any writer: `RENAME_NOREPLACE` never replaces an existing name, and no workspace path or name is
    recorded in a workspace's artifacts, so a published directory is the same bytes under its new name.
  - **Among the producers of this code** (the GUI build, the CLI build and `setup_demo`), `write_workspace` writes
    only into a fresh staging directory. So no two of them publish one name, and none writes into a published
    directory.
  - The probe and the test fixtures call `write_workspace` directly (`probe_deployment.py:1434`, `:1628`, `:1707`,
    `:8065`, `:8185`; `tests/fixtures/registered_cohort.py:129`; …), into their own temporary roots, never a
    configured workspaces root. They stay as they are.
  - **Not covered:** the other A/B slot's older code. It shares this account's `deployment.json`, and so the
    workspaces root (C10), and its `build_knowledge_graph.py --workspace` and `setup_demo.py` still rebuild a
    checkpoint-free workspace in place (C13). T08 and the H sheet say not to run them on the shared root until both
    slots carry this code (§6, risk 12). Training also writes checkpoints into a published workspace, by design; that
    is not a producer.
- **Fallback.**
  - Used when the symbol is missing, or the call answers `EINVAL` or `ENOSYS` (for example on NFS), and on other
    POSIX systems: `os.mkdir(target)` as an exclusive claim, then `os.rename(staged, target)` onto that empty claim.
    `rename(2)` refuses a non-empty directory, so content is never overwritten. The cost is one rename during which
    an empty directory is visible.
  - Windows: `os.rename`, which refuses an existing target.

**CLI** (`scripts/build_knowledge_graph.py`, a thin entry with no algorithm):

- New flags: `--phenotype-hpoa-path`, `--genes-to-phenotype-path` (falling back to `--external-dir/<fixed name>`),
  `--expect-sha256 ROLE=HEX` (repeatable), `--job-id`, `--progress-file`.
- An existing `--workspace` is refused before anything is read. **This is a behaviour change**: rebuilding into a
  directory in place is gone (G4, A13). The guides are updated at integration.
- Exits: 0 published; 1 refused or failed; 2 settings error; 130 cancelled.
- **`build_knowledge_graph()` keeps its signature** and its refusal as `SystemExit`, now with `BuildRefused`'s words.
  It is the thin entry with real callers: its `main`, the probe's phase F (`probe_deployment.py:9134`, `:9184`) and
  the tests (`test_data_pipeline.py`, `test_workspace_producer.py`, `test_dataset_record_required.py`,
  `test_ontology_selection_cli.py`, `tests/integration/test_build_provenance.py`). It builds a
  `WorkspaceBuildRequest` and calls `build_workspace`.
- **The retained CLI download.** `--force-download` and the no-candidate fallback (`:153-166`) still fetch into the
  ontology cache through `OntologyLoader.fetch_ontology`, with no receipt. That is the automation path (§3). The GUI
  never passes them and never reads the cache. The script's annotation hints (`:219-221`, hpo.jax.org) name
  `DEFAULT_ONTOLOGY_SOURCES` instead, so the CLI, the service and the UI share one list (T02.1).
- `scripts/setup_demo.py` builds `demo` through `publish_directory` and refuses an existing target, like every
  producer.

**Start service** (`src/api/services/workspace_builds.py`):

```python
@dataclass(frozen=True) class BuildForm: name: str; sources: Mapping[str, str]     # role -> sha256
    feature_dim: int; num_train: Optional[int]; num_val: Optional[int]; val_disease_fraction: float; sample_seed: int
    @classmethod
    def from_inputs(cls, inputs: Mapping[str, Any]) -> "BuildForm"      # the form a build job recorded (Build again)
def check_build_form(form: BuildForm, environ=None) -> Dict[str, str]   # field -> problem; {} = startable
def start_build(form: BuildForm) -> Dict[str, Any]                       # check, resolve_source x4, start_data_job
```

The job's record `inputs` hold the form as plain data and the workspaces root it was started against (the removal
rule of §2.7 reads that root).

- One function decides every phase-one field problem. The GUI shows its answers beside the fields, and the runner
  start refuses with the same words (A14).
- A new name follows the existing identifier rule, `cohort.validate_split_name`, worded for a workspace. The rule is
  not applied to existing names or to CLI paths (G8).
- Allocation minimums are known only after the graph is built. They are reported by the shared
  `require_budget_coverage` refusal, and nothing is published.

**2026-11-29, L-build (the code as built, and its review fixes BUILD-R1..R8).** Where the code differs from
the blocks above:

- `WorkspaceBuildRequest(target, sources, feature_dim, samples, ontology_cache_dir, force_download,
  staging_name, train_label, val_label)`. The fraction and the seed are not request fields: they are in
  `samples` (`kg.workspace.SampleBudget`, the writer's existing type: `val_disease_fraction`, `seed`).
  `train_label`/`val_label` name the budgets in the coverage refusal: the flags for a CLI run by hand, the
  form's fields (`num_train`, `num_val`, the defaults) for a Datasets build's child (BUILD-R7).
- No `settings` snapshot, and no `OntologyLoader(settings=)`: no caller had one to give. A Datasets build
  names all four files and reads no settings; a CLI build makes one loader, which reads them once through
  `OntologyLoader.settings` (the property that replaced `_settings()`; callers `select_and_load` and the
  loader itself) (BUILD-R7).
- `SourceInput.path` is `Optional[Path]`: None for an ontology the CLI leaves to the selection, carrying
  the digest it must have, which is checked on the file taken (BUILD-R1). An annotation role needs a path.
- `BuildRefused(words, *, reason, problems)`; `reason` in `REFUSAL_REASONS`, `problems` field -> words for
  the phase-one checks.
- Phase one is `check_request(request)`; its numbers are `check_values(feature_dim, samples)`, which need
  no target. `check_build_form` runs `check_values` whatever the name and the folders are, so a bad name or
  a missing workspaces folder no longer hides them (BUILD-R3). The CLI has no budget check of its own any
  more (`require_usable_budgets` retired): its refusal is `SystemExit(str(BuildRefused))` with the
  `BuildRefused` as `__cause__`, every phase-one problem at once (BUILD-R4).
- `write_and_publish(target, write, *, staging_name, progress)` is the one staged publish: steps 2 and 8-9
  of `build_workspace`, and `setup_demo.py`'s producer.
- The commit point holds for every CLI build, by hand as for a job's child: the CLI always builds a
  `JobProgress` (no file by hand), and from the last check before the publish on a SIGINT is held by a
  Python handler, not a signal mask (a mask in the main thread does not hold a SIGINT the kernel gives one
  of torch's threads). After the publish the build ends as published, exit 0 (BUILD-R5).
- `setup_demo.py` no longer prints a `setup_demo.py --train-model` command for the demo it just made (it is
  refused by name); the command-line route is `train_model.py --data-dir` (BUILD-R2). The probe's F2
  compares only a first build of the same run (BUILD-R6).

*2026-11-29, at integration (L-build, merged in `a8f6078`), beside the lane's own lines above:*

- The CLI's exits as built: 0 published; 1 refused or failed, and an orphaned child (`JobOrphaned`, "Stopped: …
  This build's files were removed."); 2 an ontology selection or settings refusal (`OntologyResolutionError`,
  `OntologyRoleError`, `OntologyImportError`, `OntologyFetchError`, `OntologySettingsError`); 130 cancelled. The
  sources child exits 130 when orphaned (§2.6, dated line); both are kept as recorded.
- Open: `ONTOLOGY_ROLES` is defined twice, in `src/kg/acquire.py` and in `src/kg/workspace_build.py`, with the same
  value. One home is the fix (a code change for the owning lanes' fix branch, not this docs round).
- Not tested: a runner SIGTERM or SIGKILL exactly at the publish; Windows; a real `ENOSPC` (the tests inject it);
  the fallback publish on the GB10's filesystem (§6 risk 4).

*2026-11-30, at integration (the T08 fixes, `25d54f0` and `2605b12`, `13df589`; the UI ledger's DS-9, the GUI lane's
design review D3):* **each number of a build is named as its surface names it**, with the rule's words after it; what
is refused is unchanged.

- `WorkspaceBuildRequest.names` (field → the name a refusal uses) replaces `train_label`/`val_label`, which named only
  the coverage refusal's two budgets. The CLI by hand gives its flags (`build_knowledge_graph.FLAGS`: "--num-train is
  200, which cannot cover the 8,442 diseases allocated to training. …"); a Datasets build's child gives none, so its
  words name the field (`num_train`); a field not in `names` is said by its own name.
- `NUMBER_FIELDS` (the five number fields in the form's order) and `field_words(fields, names)` (a refusal's fields in a
  surface's words). `check_values(feature_dim, samples, names=None)` asks each rule with the caller's name: the
  validators take it (`validate_feature_dim(name=)`, `validate_sample_budgets(names=)`, `validate_val_fraction(name=)`,
  `validate_allocation_seed(name=)`), and their words for their own default names are unchanged.
  `validate_val_fraction` gives its "use train_only_allocation" hint only to a caller that names the field
  `val_fraction` (`13df589`), so the page's Val fraction note names no library function.
- `require_budget_coverage`'s words are "<name> is 2,400, which cannot cover the 2,914 diseases allocated to training.
  Every allocated disease must receive at least one sample." (was "<name>=2400 cannot cover 2914 allocated diseases;
  …"), and its `WorkspaceRefusal` carries `fields` (the budget it is about, with the words after its name).
- `BuildRefused(words, *, reason, problems, fields)`: `fields` is the number fields a refusal is about, with the words
  after each name (the phase-one number problems, `_phase_one_refusal`; a budget too small for its allocation, whose
  `problems` are now that budget's too). **`reason` must be one of `REFUSAL_REASONS`** (a `ValueError` otherwise; A22's
  F6: the set had no reader, and §3.1's dated line said otherwise): the probe's phase F still compares the literal
  `name_taken`. Test: `tests/unit/test_workspace_publish.py::test_a_refusal_reason_is_one_of_the_listed_reasons`.
- A Datasets build refused for its numbers reports them in its progress (`build_knowledge_graph.py` calls
  `JobProgress.refused(exc.fields)`; §2.7's dated line), and the build form names each by its label
  (`build_form.NUMBER_NAMES`, `ended_html`): "✕ Not built: Train samples is 2,400, which cannot cover the 2,914
  diseases allocated to training.". `workspace_builds.check_build_form(form, environ=None, *, names=None)` and
  `start_build(form, *, names=None)` take the page's labels the same way, so a field's problem reads "Train samples
  must be >= 0, got -1." under it.
- **The roles have one home** (A22's F3): `ONTOLOGY_ROLES` and `ANNOTATION_ROLES` are `src/config/kg_sources.py`'s,
  imported here and no longer in this module's `__all__`; the "Open" line above (defined twice) is closed.
- Tests: `tests/integration/test_workspace_build_job.py::test_a_budget_out_of_its_domain_is_refused_in_the_same_words_everywhere`
  (the service by its field, the page by its label, the CLI by its flag, no library hint) and
  `::test_budgets_too_small_for_the_allocation_are_refused_before_the_publish` (the child's `refused`);
  `tests/unit/test_data_pipeline.py` and `test_workspace_producer.py` (the CLI's flags).

### 2.9 Shared evaluation import flow (intake-eval lane)

**Core** (`cohort_registry.py`; the CLI moves onto the same dispatch):

```python
def prepare_version(kind: str, *, registry, data_dir, label: str, role: str, source_path=None,
                    partial_policy=None, checkpoint=None) -> ImportPlan   # supplied | generated | kg_edges
def generated_roles(data_dir) -> Tuple[str, ...]    # G8: the one rule (split files ∩ GENERATED_SPLITS)
def nothing_to_commit(plan: ImportPlan) -> Optional[str]   # G10: moved from scripts/import_cohort.py
```

**UI** (`src/webui/components/evaluation_import.py`, a non-page module, G6):

- `create_evaluation_view(ctx, page) -> EvaluationView`.
- It also takes over `case_free` (G13; Test imports it) and the preview renderer, which reads both
  `dataset_record` shapes.

**The form.**

- Kind: "Supplied cases", "Generated split" or "Graph edges". Decided 2026-11-29 (L-intake-eval, phase A fix stage):
  the Kind control and the version table name the kinds by the app's one wording of a data kind,
  `caveats.DATA_KIND_WORDS` through `renderers.kind_label` (**Supplied cohort version** / **Generated split** / **KG
  edge set**), which Test, Models and Results already name the same versions by. `caveats.py` is no lane's file this
  round, and a second set of names for one kind would make the version table, Test's version select and Models' rows
  disagree; renaming a kind is a change of that one wording, the owner's.
- Source: for Supplied, a file in the import folder (`kind="cases"`). *2026-12-02: the import folder alone; until
  then also one sent from the browser (§2.3, cases), as built below.*
  As built (2026-11-29, phase B): **Case file from** · Import folder / This computer (`ORIGIN_CHOICES`); the
  binding's source is the import folder's name, or `sent <upload id>` for a sent file, whose name and registry the
  receiver binds to the id. A sent case file is removed after its Import, when another is sent in its place, and
  when the form opens again or closes. "Case file from" has a line of its own above the case file, as Kind has:
  a segmented control draws its label beside its segments where the line has room, so beside the case file's
  select its label sat lower than the select's (the walk's row-top finding at 1080x1920).
- Workspace: the Datasets selection.
- Checkpoint: Graph edges only, operator only, from `model_list.checkpoint_choices`. It is dimmed with a reason when
  the workspace has none, and it never blocks the other kinds.
- Role: generated roles come from `generated_roles`. `test` is never offered as generated.
- Lost terms (the partial policy) and label.
- Actions: **Preview**, then **Import**.

**Binding.** A preview is bound to `{kind, registry (resolved, G2), workspace name + dataset fingerprint, source
(intake name or upload id + basename), checkpoint key, role, policy, label}` plus the core's `preview_id`.

- Import prepares again from fresh reads. It refuses when the form or the resolved registry differs, then calls
  `commit_import(plan, registry, expected_preview_id)`.
- There is one server-wide import concurrency group, `shep-eval-import` (renamed from `shep-test-import`), limit 1.
  The follow-up read runs in the Datasets selection group.
- Graph edges stays in the request, like the CLI (G9). The lane measures it on the demo and on the largest workspace
  available, and records the time.

**Test page.**

- The drawer, its form, callbacks, state, CSS and tests retire (N01).
- "Import a version…" navigates to Datasets › Evaluation data, with the workspace and `return_to="test"`.
- Test reads `version` from `ctx.test_model` (§2.10).
- `cancel_test(job_id=<shown job>)` replaces the unbound Cancel (A08).

*2026-11-29, at integration (L-intake-eval, `81bce93`; L-gui, `3175bff`):* the Cancel is bound (`8251290`:
`test_page.cancel_test_run(request, job_id=…)`, the job id beside the card's state; with no run shown nothing is
cancelled). Graph edges in the request was measured on the demo only (a preview 0.54 s, its import 0.05 s), not on the largest workspace
available; A21's graph (619,826 edges) is not measured (BACKLOG 81 (a), §6 item 6). A label the form filled is not
refilled when the role changes (BACKLOG 81 (b)). The import flow's panels are written in the selection group with the
view (L-gui's fix stage, §5.8 row).

*2026-11-30, at integration (the T08 fixes, `eae9f29`; A20's F5):* `ImportPlan` gains `task_fixture_state` (one of
`src.kg.task_fixture.FIXTURE_STATES`: `absent`, `another_build`, `unreadable`), why a generated split keeps no gene
fixture, beside `task_fixture_note`. The page's preview keeps the state, not the note, and says it in Fine-tune's words
(`server_lists.READINESS_WORDS`: "none kept: no functional fixture"), never the note's server path and command; the
command line's preview still prints the note (`scripts/import_cohort.py`). The preview's count says "1 disease".

*2026-12-01 (the review of `88bbccd`, DS-R2's audit; §2.1's dated line):* the flow's inputs are resolved from one
reading of the saved settings (`evaluation_import.resolved_inputs`, for Preview and for Import): the registry, the
workspace, a KG edge set's checkpoint, an import-folder file and a sent file's registry were each read again, and an
Apply of the workspaces folder between two of them gave a workspace from one folder and its checkpoint from the other
(`tests/unit/test_evaluation_import.py::test_the_inputs_come_from_one_reading_of_the_settings`). An import is no
runner job, and an Apply of the results registry did not wait for one: an Apply landing while an Import wrote was
answered "applied", the Import "Imported …", and the version landed in the registry that Apply had replaced, which
the registry in effect did not list. (Corrected the same day after the lane's review, JS-1: this line first called
that "nothing mixed or lost" and left it as the owner's call. It was neither, and it is fixed below.)

*2026-12-01 (the lane's review, JS-1; branch `wt/r12-jobstart`, not reviewed yet then; corrected 2026-12-02: the lane was reviewed and rechecked in R12 and merged, `dc8abba`, the branch at `f219a9e`; not reviewed externally since):* no new gate was needed: **Import is
bound from one reading of the saved settings** (`import_version` through `training_manager.start_from_one_reading`),
**registered with the receiver while it prepares and commits** (`uploads.importing`, which the existing `"uploads"` gate
of the registry answers: "a version is being imported into the results registry"), and **asks the runner, once
registered and under the lock every Apply writes under, whether its reading is still in effect**
(`TrainingManager.reading_refusal`). So an Apply of the registry either came first, and Import is bound again from a new
reading, which refuses the changed registry as a changed preview is refused ("Refused: the results registry changed
since the preview. Preview again. Nothing was written."), or comes while Import writes, and waits, saying why, until it
has ended. If every reading is replaced, Import says "Refused: settings were applied while this import was being
prepared. Import again. Nothing was written." (`evaluation_import.IMPORT_APPLIED_MEANWHILE`). The workspace an Import
reads from is not gated: an Apply of the workspaces folder while it writes leaves the old folder's files where they are,
and the version is bound to the workspace's dataset fingerprint, not its folder. Preview writes nothing and takes no
gate. Tests: `test_evaluation_import.py::test_an_apply_of_the_registry_waits_while_an_import_writes_into_it` and
`::test_an_import_bound_before_an_apply_of_the_registry_is_bound_again`. *2026-12-01 (the R12 recheck's N1):* the
every-reading-replaced refusal, its words and its `READING_ATTEMPTS` readings were not pinned by these; they are by
`::test_an_import_whose_every_reading_an_apply_replaced_is_refused_in_its_own_words`, which also finds nothing written
and nothing left registered with the receiver, and an import after one unrelated Apply done.
*2026-12-02:* the hold moved, with the receiver's retirement, to `registry_imports.importing`, under the registry's own
`"imports"` gate, in the same words; an Apply of the source files folder no longer waits for it
(`::test_an_apply_of_the_source_files_folder_never_waits_for_an_import_into_the_registry`).

### 2.10 Datasets page: three views and cross-page context

- **View switch** (level 3 segmented, `gr.Radio(elem_classes=["shep-seg"])`, `elem_id="shep-ds-view"`):
  **Workspaces** (the default) · **Sources** · **Evaluation data**. The intake-eval lane adds Workspaces and
  Evaluation data. The gui lane adds Sources.
- **One selection group.** `DATASETS_SELECTION = "shep-ds-selection"`, limit 1, `trigger_mode="multiple"`. Every
  writer of the selected workspace or view uses it: refresh, row select, run-bar change, an arriving hand-off, a
  commit follow-up and a job-end refresh (fixes G4). The three views share the workspace selection. Raw sources are
  never shown as belonging to a workspace.
- **Hand-offs** (`shell.py`):
  - `ctx.test_model` gains the optional keys `version` (the label) and `manifest_sha256`. Test keeps the version
    while it is listed with that digest. Otherwise it says "That version changed since it was chosen."
  - **Back to Test ›** hands over the version only. Test then keeps the checkpoint it had when "Import a version…"
    was pressed (T05.1, "return to the original test selection"): a hand-off without a model key changes no model.
  - The new `ctx.datasets_view: gr.State`, `{"view", "workspace", "return_to"}`, is read and cleared by Datasets on
    its next open.
  - "Use for training" is unchanged (`ctx.training_workspace`).
- **Data jobs, drawn where their items are** (the CP0 mockups' form, §5.6.1).
  - Sources draws `training_manager.last_job("sources")` in the role rows it fills (bytes received, with a bar only
    when the total is declared) and one job line with **Cancel download** in its footer.
  - Workspaces draws `last_job("build")` in the details' place, as its stages, with **Cancel build**.
  - The other view says only why its own action waits, as a need line beside the dimmed control ("A source download
    is running."). The page is never made read-only by a running job (A09).
  - Both use the shell's fast timer while Datasets is shown, change-detecting with a hidden hand-off into the
    selection group.
  - Cancel carries the job id drawn (`cancel_job(id)`).
  - A refresh, a page change or reopening Datasets re-reads the real job, so the browser holds no job (A08).
- **Gating.** Every new handler calls `operator_access(request)` first and draws its controls with `chips.gated`.
  A missing folder dims only the actions that need it, with the notice phrase beside them (R-WHY):
  - Get and Add a file need the sources folder.
  - Build needs the workspaces root and the sources folder.
  - Import needs the registry.

---

## 3. Entry → common service → artifact → reader

| Entry | Common service | Artifact | Readers |
|---|---|---|---|
| Settings › Data locations: "Source files folder" | `data_locations.save_and_apply` → `settings_store` | deployment.json `sources_dir` | `server_settings.sources_directory`: acquisition start, build start, the Sources view; the start's sweep of what the retired receiver left (`retired_uploads`). *2026-12-02: the upload route, a reader until then, is retired.* |
| Sources: "Change source…" | `data_locations.save_source_urls` → `settings_store` | deployment.json `source_urls` | `load_ontology_settings` (layered): the acquisition snapshot, the CLI build download, the probe |
| Sources: **Get**, **Retry**; CLI `acquire_sources.py` | `source_acquisition.start`/`retry` → runner `sources` → `kg.acquire` → `download_first` → `download_ontology` → `verify_source` → `source_store.publish` | `<sources>/<role>/<sha>/<file>` + receipt | `server_lists.list_sources`; `source_store.resolve` (build); the Workspaces view (join by digest) |
| *Retired 2026-12-02:* Sources: "Add a file" › This computer | `POST /api/v1/uploads/{role}` → `uploads.receive_upload` (staged in `<sources>/.incoming/up-*`), then the next **Get** → the same acquisition | same | same |
| Sources: "Add a file" › Import folder | the role's choice; the next **Get** → `server_lists.resolve_intake_file(kind=role)` → the same acquisition | same | same |
| Workspaces: **Build workspace**; CLI `build_knowledge_graph.py`; `setup_demo.py` | `workspace_builds.start_build` → runner `build` → CLI → `build_workspace` → `write_workspace` → `verify_workspace` → `publish_directory` | `<workspaces_root>/<name>` (existing format) | `server_lists.list_workspaces`/`resolve_workspace`; training, measurement, serving |
| Evaluation data: **Import**; Test's shortcut; CLI `import_cohort.py` | `cohort_registry.prepare_version` → `commit_import` | `<registry>/versions/<label>` (existing) | `list_cohort_versions`: Test, Models, Results, Diagnosis |
| *Retired 2026-12-02:* Browser case file | `POST /api/v1/uploads/cases` → `prepare_import(source_path=…)` | `<registry>/.incoming/up-*/<name>` (transient) | the preview only; removed after Commit or after 24 h |
| Every data job | `TrainingManager` slots | `<state>/jobs/<instance>/<job_id>.json` + `.progress.json` | `job_status`/`last_job`: the Sources and Workspaces views; `open_records` at startup |

**The only new persistent things:**

1. The source store (digest directories and their receipts).
2. Job records (and each job's progress file beside its record).
3. Two settings fields, `sources_dir` and `source_urls`.

Transient staging (`.incoming/`, `.build-<job_id>`) is owned by a job id and removed by it.

Unchanged:

- the workspace format, `kg.provenance.json` (schema 1);
- the manifest (schema 3);
- the registry, the ledger and every rule version.

**Why the source store is not a second registry:**

- It holds raw inputs, one layer below workspaces. The registry holds evaluation versions, which sit above
  workspaces.
- It has no labels, kinds, roles of use, ledger or commit protocol. Its identity is the content digest that
  provenance already records.
- Nothing in the registry, a ledger, a checkpoint or a workspace refers to it. A workspace keeps its sources'
  digests whether the store keeps the files or not.
- Receipts only add acquisition facts (how, from where, when), joined to provenance by digest. A missing receipt
  reads as "unknown".
- It never versions, migrates or deletes anything.

**Retained on purpose, each with its consumer** (for A22):

- **The CLI build's own download into the ontology cache** (`--force-download` and the no-candidate fallback,
  `build_knowledge_graph.py:153-166`): automation and the probe's download phase. It writes no receipt. The GUI never
  passes it and never reads the cache. The script's annotation hints and `data/external/README.md` name
  `DEFAULT_ONTOLOGY_SOURCES`, so there is one list of sources (T02.1).
- **The legacy YAML read of `ontology.sources`** (layer 3): deployments that set it (N05). Nothing writes it.
- **`build_knowledge_graph()` as the thin entry:** its `main`, the probe's phase F and the tests (§5.4).
- **`scripts/audit_generator_fidelity.py`'s own row reader:** an independent audit under its own documented rule
  (§2.5).
- **`tests/fixtures/workspace_reads.verify_workspace_reads`:** the graph-and-cohorts check without the record. It
  answers a different question, pinned by `test_kg_provenance.py::TestTheGraphCheckIsItsOwnQuestion`, composes the
  same shared verifiers, and adds no rule.
- **`server_lists.list_sources` and `resolve_source`:** thin wrappers with real users (the Sources view, the build
  form and `start_build`).

### 3.1 New public names and their production callers (A01, A22)

Each new public name has a production caller at the integrated head, and none is called only by tests.

| New name | Production caller |
|---|---|
| `kg_sources.SOURCE_ROLES`, `ALLOWED_SCHEMES`, `normalise_source_urls`, `check_source_url` | `settings_store.save`; `ontology.settings`; `download.py`; `provenance` (re-export); `source_acquisition.start` |
| `kg_sources.check_url_scheme` (added 2026-11-29, §2.1) | `ontology.settings` (the legacy YAML's read); `check_source_url` |
| `server_settings.sources_directory` and its notice | `source_acquisition.start`; `workspace_builds.start_build`; `uploads.receive_upload`; the Sources view; Data locations |
| `OntologySettings.url_layers` | `data_locations.source_settings_view` |
| `data_locations.save_source_urls`, `source_settings_view` | the Sources view's Change source… |
| `settings_store.apply_saved(keys=, busy=)`, `APPLY_GATES`, `ApplyOutcome.applied_keys`/`pending_reasons` | `data_locations.apply_saved`, `deployment_view` |
| `TrainingManager.new_job_id`, `start_data_job` | `source_acquisition.start`; `workspace_builds.start_build` |
| `cancel_job`, `job_status`, `last_job` | the Sources view; the Workspaces view (a build) |
| `busy_reason(resource)`, `run_with_slots` | `data_locations.apply_saved` and `view`; the need lines beside Get and Build |
| `end_running_jobs`, `open_records`, `job_records_directory` | `main.py` (shutdown; lifespan) |
| `job_progress.JobProgress`, `JobOrphaned`; `read_progress` | `acquire_sources.py`, `build_knowledge_graph.py` (child side); `TrainingManager.job_status` |
| `download_ontology(max_bytes=, deadline_seconds=, progress=, result=)`, `TransferResult` | `kg.acquire` |
| `loader.download_first`, `Delivered` | `OntologyLoader._download_ontology`; `kg.acquire` |
| `HPOAnnotationParser.last_reads`, `scan`, `AnnotationFormatError` | `workspace_build`; `acquire.verify_source` |
| `source_store.list_store`, `resolve`, `publish`, `read_receipt`, `SIZE_LIMITS` | `server_lists.list_sources`/`resolve_source`; `kg.acquire`; `uploads.UPLOAD_LIMITS` |
| `file_modes.place_new` | `source_store.publish`; `file_modes.publish_bytes` |
| `acquire.verify_source`, `acquire` | `acquire_sources.py` |
| `source_acquisition.start`, `retry` | the Sources view's Get and Retry |
| `server_lists.list_intake_files(kind=)`, `resolve_intake_file(kind=)` | the Sources view's Add a file; `source_acquisition.start` |
| `server_lists.list_sources`, `resolve_source` | the Sources view; the build form; `workspace_builds.start_build`; the Workspaces details (join by digest) |
| `workspace_build.build_workspace`, `WorkspaceBuildRequest`, `SourceInput`, `BuildRefused`, `select_and_load`, `verify_graph_only` | `build_knowledge_graph.py`; `setup_demo.py`; the probe (`select_and_load`) |
| `workspace_check.verify_workspace` | `workspace_build` (its verify step); the probe |
| `OntologyLoader(settings=)`, `fetch_ontology` | `workspace_build.select_and_load` |
| `file_modes.publish_directory` | `workspace_build`; `setup_demo.py` |
| `workspace_builds.BuildForm` (with `from_inputs`), `check_build_form`, `start_build` | the build form (Build workspace, Build again) |
| *Retired 2026-12-02:* `uploads.receive_upload`, `resolve_upload`, `discard_upload`, `sweep_uploads`, `open_upload_reason`, `UPLOAD_LIMITS` | `routes/uploads`; `source_acquisition.start`; `evaluation_import`; `data_locations.apply_saved`; the size words |
| `cohort_registry.prepare_version`, `generated_roles`, `nothing_to_commit` | `evaluation_import`; `import_cohort.py` |
| `evaluation_import.create_evaluation_view`, `case_free` | `datasets_page`; `test_page` (`case_free`) |
| *Retired 2026-12-02:* `file_intake` | the Sources view; `evaluation_import` |
| *Retired 2026-12-02:* *Added 2026-11-29 (L-intake-eval, phase B), not named above:* `uploads.CASES`, `StagedUpload`, `UPLOAD_KINDS`; `file_intake.FileIntake`, `create_file_intake`, `view_html`, `sent_id`, `CSS` | `evaluation_import` (`CASES`, `create_file_intake`, `view_html`, `sent_id`), `source_acquisition.start` (`StagedUpload`'s fields), `file_intake.view_html` (`UPLOAD_KINDS`), `datasets_page.PAGE_CSS` (`CSS`); the Sources view (L-gui) takes `create_file_intake` for Add a file |
| `ctx.datasets_view`; `ctx.test_model["version"]`, `["manifest_sha256"]` | `test_page` (Import a version…, its opening); `datasets_page` (Back to Test ›, Open in Test ›) |
| *Added 2026-12-01 (BACKLOG 83):* `download.judge_destination`; `data_locations.judge_source_urls`, `SourceSetting.unfetched`, `by_name`; `sources_view.unfetched_html`, `save_outcome_html`, `ALLOWED_HOSTS_REF` | `data_locations.source_settings_view` (`judge_source_urls`, which asks `judge_destination`); the Sources view (a role's row, Save's note) |

2026-11-29, L-build (review fix BUILD-R8): the build lane's public names as built. Besides its row above:
`workspace_build.check_request` (`build_workspace`; `workspace_builds.check_build_form`/`start_build`),
`check_values` (`check_request`; `workspace_builds.check_build_form`), `write_and_publish`
(`build_workspace`; `setup_demo.py`), `WorkspaceBuildResult` (what `build_workspace` returns; the CLI's
summary), the module constants `ONTOLOGY_ROLES`, `MIN_FREE_BYTES`, `STAGING_PREFIX`, `REFUSAL_REASONS` (used
by the module; `REFUSAL_REASONS` is what `BuildRefused.reason` holds, which the probe's phase F reads), and
`ANNOTATION_ROLES`, the parser's own, re-exported; `OntologyLoader.settings` (`select_and_load`); and
`disease_allocation.validate_val_fraction` (`allocate_diseases`; `check_values`; its §5.8 row).
`workspace_builds` adds `JOB_KIND`, `NAME_RULE`, `WORKSPACES_ROOT`, `SOURCES_DIR` (its own refusals and
problem keys). `OntologyLoader(settings=)` is not added: no caller had a snapshot to give (§2.8, dated line).

2026-11-29, at integration: the public names L-jobs and L-sources added beyond the rows above, each with its
production caller at `d73926d` (A22 checks the whole list):

- L-jobs: `TrainingManager.running_jobs` (`backend_control.is_training_active` and `running_job_names`);
  `job_progress.OWNER_ENV` (`TrainingManager._spawn_locked`, and `JobProgress`, which reads it);
  `job_progress.progress_file` (`TrainingManager`, a data job's progress path), `PUBLISHED` (`acquire_sources.py`,
  `workspace_build`, and `TrainingManager.open_records`, which reads it), `FORMAT` and `SUFFIX` (the module's own
  writer and reader); `backend_control.running_job_names` and `GPU_JOB_NAME` (`backend_control._job_busy_words`,
  `runtime_settings._restart_busy_words` and `RESTART_BUSY`); `training_manager.INPUTS_WORKSPACES_ROOT`
  (`workspace_builds.start_build`, the removal rule), `INTERRUPTED` and `INTERRUPTED_AFTER_PUBLISH`
  (`TrainingManager.open_records`).
- L-sources: `source_store.SourceRefused` (`kg.acquire` raises it; `server_lists.resolve_source` catches it),
  `CANONICAL_NAMES`, `canonical_name`, `INCOMING`, `MB`, `Receipt`, `StoredSource` (`kg.acquire`; `Receipt` and
  `StoredSource` also the store's own writer and readers), `LEVELS`, `METHODS`, `GB`, `RECEIPT_FORMAT` (the store's
  own: `SIZE_LIMITS` and the receipt's validation; `kg.acquire` and the parser's scan name `LEVELS` and `METHODS` only
  in docstrings); `kg.acquire.AcquireItem`, `ItemResult`,
  `Verified` (`acquire_sources.py`, through `acquire`), `TRANSFER_DEADLINE_SECONDS`, `FREE_SPACE_MARGIN`,
  `NOT_RECEIVED`, `ONTOLOGY_ROLES` (the module's own; `ONTOLOGY_ROLES` is defined twice, §2.8 dated line);
  `HPOAnnotationParser`'s `AnnotationRead` and `AnnotationScan` (the values of `last_reads` and `scan`);
  `server_lists.INTAKE_SUFFIXES` (`list_intake_files`, `resolve_intake_file`); `source_acquisition.JOB_KIND`,
  `RequestItem`, `CHOICES`, `SEND_AGAIN`, `AcquisitionRefused` (`start` and `retry` themselves; their caller, the
  Sources view's Get and Retry, is L-gui's and not on the branch, as this table's row for `start` says).

2026-11-29, at integration (L-intake-eval at `81bce93`, L-gui at `3175bff`): the callers the rows above named in the
GUI are on the branch, each checked there: `source_acquisition.start` and `retry` (the Sources view's Get and Retry,
`sources_view`), `data_locations.save_source_urls` and `source_settings_view` (Change source… and the view's read),
`server_lists.list_intake_files(kind=role)` (Add a file), `list_sources` (the Sources view, and
`build_form.read_source_files`, which the build form and the Workspaces details read; the details join it by digest to
the dataset record's files, `workspaces.record_sources`), `workspace_builds.BuildForm.from_inputs`,
`check_build_form` and `start_build` (the build form), `cancel_job` and `last_job` (both views),
`busy_reason` (the data views' tick, `sources_view.data_slot`), `file_intake.create_file_intake` (Sources' Add a file
and Evaluation data). One row differs as built: `job_status` has no GUI caller (the views read `last_job`); its
production callers are `source_acquisition.retry` and the runner's own `cancel_job` and `start_data_job`. L-gui's
public names beyond the rows, each with its production caller: `sources_view.create_sources_view`, `SourcesHost`,
`data_job_poll`, `VIEW`, `JOB_KIND` and `PAGE_CSS` (`datasets_page`), and `data_slot`, `signature`, `ACT_CONCURRENCY`
and `SLOTS_CLOSED` (`build_form`); `build_form.create_build_view`, `BuildHost`, `read_source_files`, `VIEW`,
`JOB_KIND`, `PAGE_CSS`, `SHOW_JS`, `DETAILS`, `FORM`, `JOB`, `NEW`, `NEW_ID` and `NEW_LINE` (`datasets_page`);
`file_intake.take_sent` and `discard` (`evaluation_import`, `sources_view`), and `Taken`, the answer of `take_sent`
those two read; in `renderers`, `SOURCE_ROLE_NAMES` and `source_version_html` (`sources_view`, `build_form`,
`datasets_page`), `job_state_html` and `job_time` (`sources_view`, `build_form`), `source_row_html` and
`ANNOTATION_ROLES` (`datasets_page`; the second a copy of `hpo_annotations.ANNOTATION_ROLES`, BACKLOG 77),
`acquired_words` (`datasets_page`, `sources_view`), `release_words` and `NOT_DECLARED` (`build_form`),
`progress_words` (`sources_view`), and `ACQUIRED_WORDS`, `JOB_MARKS`, `SIZE_UNITS`, `job_mark` (the module's own); in
`workspaces`, `record_sources` (the module's own `manifest_facts`, whose `sources` Datasets' details read),
`server_words` (`sources_view`, `build_form`), `own_sentences` (`sources_view`); in `datasets_page`, `SOURCES_TITLE`,
`sources_updates`, `BUILD_NEXT`, `SOURCES` and `sources_group_html` (the module's own; `build_form` has its own
`SOURCES_TITLE`, "Source files"); `evaluation_import.VIEW` (`datasets_page`). The other module-level names of
`sources_view` and `build_form`, their `header_html` and `head_html` among them, are their own words and drawing
helpers, used in their module; A22 lists them.

*2026-11-30 (T08 documents, A22's F12; at `5802103`):* every public name L-gui added (new at `3175bff`, not at
`81bce93`) and every one the T08 fixes added, as rows, each with its production caller at `5802103`. The callers are
module-qualified references (`from M import N`, or `alias.N` where the alias is bound to M), read from the code by an
AST scan that counts tuple-assigned constants too, and checked by grep; no name below is called only by tests. Two
lines above no longer hold as written: the L-build paragraph's `REFUSAL_REASONS` had no reader until the T08 fixes
(A22's F6; `BuildRefused` now refuses a reason outside it, §2.8's dated line, and the probe compares the literal
`name_taken`), and `ONTOLOGY_ROLES` and the annotation roles have one home in `kg_sources` (§2.8's dated line).

| New name (L-gui, at `3175bff`) | Production caller at `5802103` |
|---|---|
| `sources_view.create_sources_view`; `SourcesHost` (`access`, `view`, `selection`); `SourcesView`'s `main`, `side`, `form`, `form_open`, `refresh`, `seen`, `handoff`; `data_job_poll`, `VIEW`, `JOB_KIND`, `PAGE_CSS` | `datasets_page` (it builds the view with a `SourcesHost`, places and switches its panels, runs `data_job_poll` on the shell's fast timer and hands a change to the view shown, and joins its CSS) |
| `sources_view.data_slot`, `signature`, `ACT_CONCURRENCY`, `SLOTS_CLOSED` | `build_form` (the data slot's need line, the job's sight, the views' one act group, a closed runner) |
| `sources_view`'s other 93 names, its words, element ids, reads and drawing: `PAGE`, `DATA_SLOT`, `ROLE_NAMES`, `ROLE_WHAT`, `LIST_TITLE`, `LIST_SIDE`, `LIST_INTRO`, `DETAILS_TITLE`, `DETAILS_NONE`, `FORM_TITLE`, `GET`, `CANCEL_DOWNLOAD`, `CHANGE_SOURCE`, `CHECK`, `ADD`, `SAVE`, `CLOSE`, `ADD_TITLE`, `FROM_LABEL`, `FROM_INTAKE`, `FROM_UPLOAD`, `FROM_CHOICES`, `INTAKE_LABEL`, `URLS_LABEL`, `URLS_FORMAT`, `FROM_CONFIGURED`, `FROM_CONFIGURED_ONE`, `TICK_A_FILE`, `BUILD_RUNNING`, `CHOOSE_A_FILE`, `SENT_NOT_CHECKED`, `CHOSEN_SENT`, `NONE_YET`, `NONE_YET_RUNNING`, `NEXT_AFTER_FAILURE`, `SEND_AGAIN`, `NOT_TRIED`, `LEVEL_WORDS`, `LAYER_WORDS`, `GET_ID`, `CANCEL_ID`, `CHANGE_ID`, `INTAKE_ID`, `ADD_ID`, `URLS_ID`, `SAVE_ID`, `FROM_ID`, `SEND_ID`, `HANDOFF_ID`, `TOPIC_HELP`, `CURRENT`, `read_sources`, `job_line_html`, `role_files`, `default_ticks`, `ready_cell`, `version_cell`, `roles_table_html`, `header_html`, `plan`, `foot_note_html`, `source_html`, `files_table_html`, `failure_html`, `choice_html`, `details_html`, `size_note`, `intake_choices`, `add_state`, `send_id`, `choose_id`, `send_then`, `held_file`, `send_view`, `origin_for`, `add_classes`, `send_why_html`, `url_lines`, `urls_check_html`, `form_text`, `form_head_html`, `save_note_html`, `SourcesView`, `selected_role`, `draw`, `DRAWN`, `AddGroup` (`box`, `origin`, `pick`, `add`, `note`, `sends`) | `sources_view` itself (its handlers and drawing); no caller outside it |
| `build_form.create_build_view`; `BuildHost` (`access`, `view`, `data`, `selection`, `details`, `new_button`, `new_note`); `BuildView`'s `panel`, `place`, `built`, `refresh`, `redraw`, `seen`, `handoff`; `read_source_files`, `VIEW`, `JOB_KIND`, `DETAILS`, `FORM`, `JOB`, `NEW`, `NEW_LINE`, `NEW_ID`, `SHOW_JS`, `PAGE_CSS` | `datasets_page` (it builds the panel with a `BuildHost`, switches the details' place, reads the source files for a workspace's details, and joins the script and CSS) |
| `build_form`'s other 65 names, its words, element ids, reads and drawing: `FORM_TITLE`, `FORM_SIDE`, `JOB_TITLE`, `JOB_SIDE`, `BUILD`, `BUILD_AGAIN`, `CANCEL_BUILD`, `CLOSE`, `SHOW_BUILD`, `NAME_LABEL`, `NAME_NOTE`, `SOURCES_TITLE`, `SAMPLES_TITLE`, `SAMPLES_NOTE`, `RUNNING_NOTE`, `CANCEL_NOTE`, `BUILT_FROM`, `NOTHING_PUBLISHED`, `KEEPS_VALUES`, `KEEPS_VALUES_SHORT`, `BUILD_RUNNING`, `STAGES`, `PUBLISHED`, `NUMBERS`, `DEFAULTS`, `FIELDS`, `LABELS`, `BUILD_ID`, `CANCEL_ID`, `HANDOFF_ID`, `CLOSE_ID`, `NAME_ID`, `pick_id`, `number_id`, `read_job`, `fresh_files`, `form_roots`, `ready_files`, `pick_choices`, `fresh_values`, `recorded_values`, `form_of`, `values_of`, `problems_of`, `name_note_html`, `pick_note_html`, `samples_note_html`, `build_state`, `stage_words`, `stages_html`, `built_from_html`, `running_html`, `build_reason`, `ended_html`, `settle`, `head_html`, `new_state`, `Drawn` (`job_id`, `build`, `values`), `draw`, `DRAWN`, `BuildView`, `signature` | `build_form` itself (its handlers and drawing); no caller outside it |
| `datasets_page.SOURCES`, `BUILD_NEXT`, `SOURCES_TITLE`, `sources_group_html`, `sources_updates` | `datasets_page` itself (`build_form` has its own `SOURCES_TITLE`, "Source files") |
| `renderers.SOURCE_ROLE_NAMES`, `source_version_html` | `sources_view`, `build_form`, `datasets_page` |
| `renderers.acquired_words` | `sources_view`, `datasets_page` |
| `renderers.source_row_html` | `datasets_page` |
| `renderers.job_state_html`, `job_time` | `sources_view`, `build_form` |
| `renderers.progress_words` | `sources_view` |
| `renderers.release_words`, `NOT_DECLARED` | `build_form` |
| `renderers.ACQUIRED_WORDS`, `JOB_MARKS`, `job_mark` | `renderers` itself (`acquired_words`, `job_state_html`) |
| `renderers.ANNOTATION_ROLES`, `SIZE_UNITS` | no longer `renderers`' own since the T08 fixes: it imports the one definition (`kg_sources.ANNOTATION_ROLES`, `file_modes.SIZE_UNITS`, rows below) and keeps both in its `__all__`; `datasets_page` reads `ANNOTATION_ROLES` through it |
| `workspaces.server_words` | `sources_view`, `build_form` |
| `workspaces.own_sentences` | `sources_view` |
| `workspaces.record_sources` | `workspaces` itself (`manifest_facts`, whose `sources` a workspace's details read) |
| *Retired 2026-12-02:* `file_intake.take_sent`, `discard`; `Taken` (`held`, `refused`), the answer of `take_sent` | `sources_view` (Add a file › This computer) and `evaluation_import` (Case file from) read the fields; `file_intake` builds `Taken` |
| *Retired 2026-12-02:* `file_intake.FileIntake.why` (the fix stage) | `sources_view` (each role's control: its reason's place) |
| `evaluation_import.VIEW`, `EvaluationHost.view` (the fix stage) | `datasets_page` |

| New name (the T08 fixes, 2026-11-30) | Production caller at `5802103` |
|---|---|
| `kg_sources.ONTOLOGY_ROLES`, `ANNOTATION_ROLES` (`SOURCE_ROLES` is now their sum) | `kg.acquire`; `kg.workspace_build`; `hpo_annotations` (`ANNOTATION_ROLES`, its `PHENOTYPE_HPOA` and `GENES_TO_PHENOTYPE`); `renderers` (`ANNOTATION_ROLES`, `_release_facts`) |
| `kg_sources.ROLE_NAMES` | `workspace_builds` (the form's problem words); `renderers.SOURCE_ROLE_NAMES` is it |
| `kg_sources.strip_credentials` (moved from `pyg_native_check`, which re-exports it) | `kg_sources._named`; `ontology.download`; `kg.acquire`; through the re-export, `pyg_native_check`'s own records, `ontology.loader`, `data_locations` and `run_environment` |
| `kg_sources.check_fetchable` | `check_source_url`; `ontology.download.check_destination` |
| `file_modes.plain_name_problem` | `uploads._name_problem`; `scripts/acquire_sources.py` (`_plain_name`) |
| `file_modes.size_words`, `SIZE_UNITS` | `kg.acquire` (its refusals); `renderers` (imports both: `size_words` for the page, `SIZE_UNITS` for `progress_words`) |
| `workspace_build.NUMBER_FIELDS`, `field_words` | `workspace_build` (`check_values`' fields of a refusal; a coverage refusal's problems); `build_form` (`field_words`, a failed build's lead) |
| `workspace_build.WorkspaceBuildRequest.names` (replaces `train_label`, `val_label`) | `scripts/build_knowledge_graph.py` (`FLAGS` by hand); `workspace_builds` (`check_build_form`, `start_build`); `workspace_build` itself |
| `workspace_build.BuildRefused.fields`; `kg.workspace.WorkspaceRefusal.fields` | `scripts/build_knowledge_graph.py` (`progress.refused(exc.fields)`); `workspace_build._build_into` (a `WorkspaceRefusal`'s fields into its `BuildRefused`) |
| `job_progress.JobProgress.refused`; the progress file's optional `refused` key | `scripts/build_knowledge_graph.py` (writes it); `build_form._refused_reason` (reads it from the job's progress, which `TrainingManager` reads with `read_progress`) |
| `build_knowledge_graph.FLAGS` | the script itself (`build_knowledge_graph()`) |
| `names=` on `workspace_builds.check_build_form` and `start_build` | `build_form` (`problems_of`, `_on_build`: `NUMBER_NAMES`) |
| `names=` on `workspace_build.check_values` | `workspace_builds` (`check_build_form` and `start_build`, through `_resolved`: the page's labels); `workspace_build.check_request` (`request.names`) and `_value_fields` (a refusal's `fields`) |
| `name=` on `validate_feature_dim`, `validate_val_fraction`, `validate_allocation_seed`; `names=` on `validate_sample_budgets` | `workspace_build.check_values` |
| `build_form.NUMBER_NAMES` | `build_form` itself (`problems_of`, `_on_build`, `_refused_reason`) |
| `cohort_registry.ImportPlan.task_fixture_state` | `cohort_registry.prepare_generated_import` (fills it); `evaluation_import.preview_summary` |
| `renderers.tasks_readiness_words` | `datasets_page.tasks_html`; `renderers.tasks_not_ready_words` |
| `renderers.tasks_not_ready_words` | `finetune_page.tasks_note_html` |
| `datasets_page.tasks_html`, `TASKS_TITLE` | `datasets_page` itself (`details_html`) |

Removed by the T08 fixes: `TrainingManager._active` (§2.7's dated line); `WorkspaceBuildRequest`'s `train_label` and
`val_label`; `ONTOLOGY_ROLES` from `kg.acquire`'s `__all__`, and `ONTOLOGY_ROLES` and `ANNOTATION_ROLES` from
`kg.workspace_build`'s (both import the one definition); `kg.acquire._size_words`, `workspace_builds._ROLE_NAMES`,
`build_knowledge_graph.py`'s `_ROLES` and `download._UNSENDABLE` (each a copy of a rule); the definitions of
`strip_credentials` in `pyg_native_check`, of `ANNOTATION_ROLES` in `hpo_annotations`, and of `ANNOTATION_ROLES`,
`SIZE_UNITS` and `size_words` in `renderers` (each now imports the one); and two unused module loggers
(`scripts/acquire_sources.py`, `evaluation_import`).

*2026-12-01 (the review of `88bbccd`, DS-R2 and BACKLOG 79 (b); branch `wt/r12-jobstart`, not reviewed yet then; corrected 2026-12-02: the lane was reviewed and rechecked in R12 and merged, `dc8abba`, the branch at `f219a9e`; not reviewed externally since; its `uploads` names were retired or moved on 2026-12-02, the rows above):* new
public names and their production callers. `deployment_settings.one_reading`, `held_reading`, `HeldReading`:
`training_manager.start_from_one_reading` and `TrainingManager._slot_refusal_locked`; `evaluation_import.resolved_inputs`.
`training_manager.start_from_one_reading`, `SETTINGS_APPLIED_MEANWHILE`, `READING_ATTEMPTS`:
`workspace_builds.start_build`, `source_acquisition.start`, `test_page.start_test_run`, the Fine-tune page's Start, the
Training page's Start and Continue/Branch; the runner's own refusal. `uploads.claim_upload`, `release_upload`:
`source_acquisition.start` (through `_plan`). *2026-12-01 (the lane's review, JS-1, JS-2):* `uploads.importing` and
`TrainingManager.reading_refusal`: `evaluation_import.import_version`; `evaluation_import.IMPORT_APPLIED_MEANWHILE`: its
refusal; `deployment_settings.one_reading` also: `model_list._target_now` (the Models and Diagnosis reload);
`training_manager.start_from_one_reading` also: `evaluation_import.import_version`.

---

## 4. Defaults chosen

### 4.1 Official URLs, checked live today (2026-11-29, `curl -sS -I -L`, max 5 redirects)

| Role | Default URL list (in order) | Final host and status | Size | Release in hop 2 | Declared in the file |
|---|---|---|---|---|---|
| `hpo` | `https://purl.obolibrary.org/obo/hp.obo`, then `…/hp.owl` | release-assets.githubusercontent.com, 200 | 10,863,613 (OWL 76,854,086) | `v2026-09-01` | `data-version: hp/releases/2026-09-01` |
| `mondo` | `https://purl.obolibrary.org/obo/mondo.obo`, then `…/mondo.owl` | release-assets.githubusercontent.com, 200 | 53,442,278 (OWL 255,163,272) | `v2026-11-03` | `data-version: releases/2026-11-03` |
| `phenotype_hpoa` | `https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa` | release-assets.githubusercontent.com, 200 | 35,816,037 | `v2026-09-01` | `#version: 2026-09-02` |
| `genes_to_phenotype` | `https://purl.obolibrary.org/obo/hp/hpoa/genes_to_phenotype.txt` | release-assets.githubusercontent.com, 200 | 20,821,704 | `v2026-09-01` | none (unknown) |

- **The chain.**
  `purl.obolibrary.org` 302 → `github.com/<org>/<repo>/releases/latest/download/<file>` 302 →
  `…/releases/download/<tag>/<file>` 302 → `release-assets.githubusercontent.com` 200. That is three hops, within
  the limit of 5. Every host is public and admitted by the default policy.
- **The repositories:** obophenotype/human-phenotype-ontology and monarch-initiative/mondo.
- **The headers seen** (the first 700 bytes, by a ranged GET):
  - phenotype.hpoa: `database_id\tdisease_name\tqualifier\thpo_id\t…`
  - genes_to_phenotype.txt: `ncbi_gene_id\tgene_symbol\thpo_id\thpo_name\tfrequency\tdisease_id`
- **Why these.** They are the PURLs the existing code and docs point to (C21), and the products named on the
  official MONDO download page and in the HPO annotation documentation (package B-file).
- **Why https.** The defaults move from `http://` to `https://` for all six entries, go and mp included. A plaintext
  first hop lets an on-path party redirect anywhere public. The https form gives the same chain, and no test pins
  the http form.
- **Total.** About 121 MB for the four OBO and annotation files.

### 4.2 Limits, timeouts, retries

Sizes are decimal (MB = 10⁶ bytes, GB = 10⁹), as the GUI shows them, so the words beside Choose a file… are exact. *2026-12-02: Choose a file… is retired;
the size words are Add a file's note, under the import folder's pick.*

| What | Value | Why |
|---|---|---|
| Size limit: hpo / mondo / phenotype_hpoa / genes_to_phenotype | 250 MB / 1 GB / 250 MB / 250 MB | At least 3× today's largest product per role, the OWL fallback included (77 MB, 255 MB). It bounds disk and parse memory. It applies alike to download and import-folder copies (and to uploads until 2026-12-02, when they were retired). |
| Size limit: supplied case file | 64 MB | `prepare_import` reads the whole file into memory. That is about 60k cases at ~1 KB, far above the synthetic cohorts this round uses. *2026-12-02: this limit was the browser receiver's (`uploads.UPLOAD_LIMITS`) and was retired with it. A case file from the import folder has no size limit now (risk 3).* |
| Free space before a transfer | declared length + 512 MB | Keeps the disk usable. With no declared length, `ENOSPC` while writing fails the item and removes its staging. |
| Free space before a build | 1 GB, plus `ENOSPC` handling | There is no measured workspace size, so no tighter number is invented. |
| Socket timeout | 60 s per operation (existing) | unchanged |
| Whole-transfer deadline | 30 min per URL | 1 GB at ~0.6 MB/s. It stops a slow-drip server holding the slot. |
| Upload idle timeout | 60 s with no bytes | the same rule as the socket timeout. *Retired 2026-12-02 with the browser upload.* |
| Unused sent file | removed after 24 h | the sweep at each upload (§2.3). *2026-12-02: no file is sent; what the receiver left is removed at the service's start once a day old (`retired_uploads`).* |
| Redirects | 5 (existing) | the official chains take 3 |
| Automatic retries | 0 | The configured list is the fallback (OBO, then OWL), under the existing rule (§2.2). **Retry** is a new job from the failed items' recorded choices (§2.6), so the record stays honest. A sent file is sent again. *2026-12-02: nothing is sent again; an older record's sent file is not retried, and its words say to add the file from the import folder (§2.6).* |
| Stop escalation | SIGINT 30 s, SIGTERM 10 s, SIGKILL 10 s, then 60 s wait (existing) | Both slots stop in parallel: 110 s ≤ `TimeoutStopSec=150` |
| Job records kept | the newest 50 per kind | Enough for a restart; this is not a history |

### 4.3 Suggested sources folder

`~/SHEPHERD-data/sources` (`SUGGESTED["sources_dir"] = "sources"`).

- It is created by the existing Create suggested folder.
- It is **not** in `PRIVATE_KEYS`: public ontologies are not patient-level, so the default mode is fine.
- It must lie outside the repository, so the store never lands in git's tree.
- It is not an ontology root, and needs no exclusion: candidate search is top-level and the store is two levels
  down.

### 4.4 Names in the UI (front-loaded, plain)

These agree with the CP0 mockups (§5.6.1 lists what the mockups still change). Navigation buttons keep the app's
"›" (today's "Use for training ›").

| Where | Name |
|---|---|
| Datasets view switch | **Workspaces** · **Sources** · **Evaluation data** |
| Role names | **HPO**, **MONDO**, **Disease annotations** (phenotype.hpoa), **Gene annotations** (genes_to_phenotype.txt); the file name is secondary |
| Sources: primary action | **Get N files**: one batch over the roles ticked in the table's **Get** column (by default those with no ready file); its line says where from ("From each configured source, one after another." or "1 downloaded, 1 copied from the import folder."). *2026-12-02: "1 sent from this computer." left with the browser upload.* |
| Sources: secondary actions | **Add a file** (the import folder's pick, then **Add**; until 2026-12-02 also From: **This computer**, then Choose a file…), **Change source…** (in a role's details; operator), the source choice "Configured" / **Another URL…** (this batch only), **Check** (adopt a file without a receipt), **Cancel download**. *2026-12-02: **Cancel sending** left with the browser upload.* *2026-12-21 (KG K01 part 2, BACKLOG 123; on `wt/k`):* **Get a release…** (in a role's details; operator): **Release**, and **Release address** only where the configured source names no release address, then **Choose** (the role's part of the next Get, "Chosen for the next Get: release 2026-09-01.", with **Use the configured source** to take it back; starts nothing) and **Close**. The line beside Get names where a release Get fetches from, read from no network: "HPO release 2026-09-01 from purl.obolibrary.org; kept already as 620f4c4f08ec." |
| Sources: states | **None yet**, **Received**, **Format checked**, **Ready to build**, **Not kept** (its reason in the details), **Not checked**, **Origin unknown**; until 2026-12-02, a sent file: **Sent, not checked yet**. The Version column gives the declared version, or **Not declared**, never "—" *2026-12-21 (KG K01 part 2, BACKLOG 123; on `wt/k`):* the Version column gives the release a file belongs to (`release-of/1`), with **(asked)** or **(read now)** after a weaker basis, or **Receipts disagree**; else the declared version, or **Not declared**, as before; never "latest". A role's row adds **+N more** while ready files of other releases are kept. A file's "Details ›" adds **Release**, **Product** and **Declared**, and two marks stand under its row: "Another hp.obo file says release 2026-09-01 too: …" (warning: other bytes) and "Also kept as mondo.owl of this release: …" (neutral) |
| Size limits, before a file is chosen | "Up to 1 GB. Copied, never moved, and checked as MONDO before it is kept." (250 MB for the other roles), Add a file's note under the import folder's pick, read from `source_store.SIZE_LIMITS`. *2026-12-02: until then the words beside Choose a file…, "Up to 1 GB. Checked as MONDO before it is kept." and 64 MB for a case file, read from `uploads.UPLOAD_LIMITS`; that module is retired, and a case file has no limit to say now (§4.2).* |
| Data job states | running ("◌ Downloading 1 of 2: MONDO"; a build's current stage), stopping, done ("● Downloaded 2 files at 07:44 UTC."), failed ("✕ Download ended: 1 of 2 files not kept."), cancelled ("○ Cancelled at 07:45 UTC. Nothing was kept."), interrupted ("○ Interrupted when the service stopped. Nothing was kept."; after a publish, "Interrupted after the workspace was published; it is complete."). *2026-12-02: "Keep this page open until the file is sent.", said while sending, left with the browser upload.* |
| Retry | Sources: **Retry MONDO** (one role) or **Retry N files**, a new job from the record (§2.6); an older record's file sent from the browser is not retried, and its details say "The browser upload no longer exists. Add the file from the import folder." (with nothing else to retry, Get stands in Retry's place). *2026-12-02: until then a sent file offered **Send the file again**.* Workspaces: **Build again** (the form, kept or refilled from the record). **Cancel build** |
| Workspaces | **New workspace…**, then the form's primary **Build workspace**; the existing **Use for training ›**. A role with one ready file is preselected; with several, the user picks (no default). The table's Sources cell names the two ontology releases ("HPO 2026-09-01, MONDO 2026-11-03"); the details list all four by role, version, digest and how each was acquired *2026-12-21 (KG K01 part 2, BACKLOG 123; on `wt/k`):* New workspace…'s options name a file by its release when known ("2026-09-01 · 620f4c4f08ec"), with the chosen file's facts under its select ("hp.obo · release declared · Downloaded"); under the selects, the HPO trio line ("One HPO release: 2026-09-01") and **Match the HPO release** (operator). The details add **Build from these sources…** (operator; dimmed with "Not kept here: …" while a file of the record is not a ready file here), and an annotation file the store no longer keeps reads "2026-09-02, recorded at build" ("…, recorded where it was built" for a workspace a package brought; "Built from files named by path: no receipt") |
| Evaluation data | **Import version…**; Kind **Supplied cases** / **Generated split** / **Graph edges** (drawn as **Supplied cohort version** / **Generated split** / **KG edge set**, the app's one wording of a kind: §2.9, 2026-11-29); Role; **Lost terms** (the partial policy); Version label; **Preview**, then **Import**; **Open in Test ›**; after a hand-off, **Back to Test ›** |
| Test | **Import a version…** (opens Datasets › Evaluation data) |
| Settings › Data locations | Row **Source files folder**: "Ontology and annotation files that Datasets downloads or adds, kept once by content. Needed to download, add or build." Unset: "No source files folder is set." (`SOURCES_DIR_NOTICE`); beside a dimmed action: "Needs a source files folder" (the `REASONS` phrase) |

---

## 5. Lanes

Each lane has a worktree on its own branch from `claude/datasets-pipeline` at the CP0 docs commit (product code
`f5f7f28`): `wt/jobs`, `wt/settings`,
`wt/sources`, `wt/build`, `wt/intake-eval`, then `wt/gui` (no branch of these names exists yet). Integration happens
on `claude/datasets-pipeline` itself.

### 5.0 A stacked branch: base, diffs and words

`claude/datasets-pipeline` is stacked on `claude/ops-wiring-and-ui-ux`, which is not merged into `main` (§1.1).

- **Base.** Every diff, review package and changed-file list of this round uses `claude/ops-wiring-and-ui-ux` at
  `f5f7f28` as its base, named by commit, never `main`. (`origin/main` `30e8ae1` would count ops-wiring's 1,013
  commits as this round's; the local `main` ref is a stale `0e64666`.)
- **If ops-wiring moves** (its H01 or H02 fixes, its re-review), it is merged into `claude/datasets-pipeline` once, at
  integration, by a merge commit. The checks that its changed files touch are run again and recorded, and the diff
  base becomes that ops-wiring commit, named. Nothing is rebased onto `main`, and no lane merges ops-wiring by itself.
- **Words.** `ARCHITECTURE.md`, this round's README, the indexes and the package say "stacked on ops-wiring, not on
  main" (B02). No `main` status column claims this round.
- A01 records the base, the head, both branch names, and the ops-wiring merge if one happened.

### 5.1 L-jobs (T03); merges first

- **Owns:**
  - `src/api/services/training_manager.py`, `src/api/services/backend_control.py`;
  - `src/api/main.py` (lifespan, shutdown and router block);
  - `src/utils/job_progress.py` (new);
  - `src/webui/components/chips.py`, `src/webui/components/runtime_settings.py`;
  - `src/webui/components/training_console.py`, only `confirm_stop`, which passes the job id it shows;
  - `tests/unit/test_job_runner.py`, `test_job_process_group.py`, `test_backend_control.py`,
    `test_backend_shutdown.py`, `test_service_unit.py`, `test_serving_lifecycle.py` (`:61` calls `end_active_job`);
  - `tests/integration/test_backend_stops_its_job.py`;
  - new `tests/unit/test_job_slots.py`, `test_job_records.py` and `test_job_progress.py`;
  - first owner of `tests/unit/test_provenance_pins.py`.
- **Must not touch:** settings, ontology, kg and data_sources modules, `server_lists.py`, any page builder except
  `confirm_stop`, the probe.
- **Provides:** §2.7 in full, plus `job_progress`: the `resource` field, the two slots and the data-job methods. The
  two data `JOB_TYPES` rows are added by the lanes that add their scripts (§5.8), so no merged state names a script
  that does not exist.
- **Keeps for one merge:** `run_while_idle`, as a projection over `run_with_slots`. Its one caller
  (`data_locations.py:57`) and its fake (`test_webui_data_locations.py:64`) are L-settings' files; L-settings deletes
  it once it has switched them. `get_log` keeps its dict (§2.7).
- **Needs:** nothing.
- **Tests (each fails on `f5f7f28` first):**

  | Test | A item | Fails at baseline because |
  |---|---|---|
  | With a fake CUDA holder holding the GPU lock and no workspaces root, a data job starts (a test job type with `resource=DATA`, through the real `_spawn_locked`); `serving_refusal` stays None while only the data slot is busy; a second data job is refused with the first one's noun; a GPU job is still refused while a GPU job runs | A09 | the lock read refuses every kind |
  | Job A ends and B starts; `cancel_test(job_id=A)` and `cancel_job(A)` refuse, and B runs on | A08 | the unbound cancel kills B |
  | Stop service and Restart refuse while a data job runs. Real short processes in both slots at shutdown: both end within `END_ACTIVE_JOB_SECONDS`, and no process from either group is left | A10 | data jobs are not seen; stops run one after another |
  | A record left `running` by a dead owner reads `interrupted` after `open_records`, its staging is removed, and nothing respawns. A record in `starting` (the just-submitted window). A record whose progress says `published` (the publishing window) | A10 | no records exist |
  | A real child that reports through `JobProgress`, its parent SIGKILLed: its next check, and the one before its publish, raise `JobOrphaned`; it removes its own staging and publishes nothing | A10 | there is no progress module |
  | Owned paths are removed against the root recorded in the job's record, not the current setting: an Apply between start and end changes nothing about what is removed | A10 | no records exist |
  | Existing projections: `get_status`, `get_test_status`, the training status route and `get_log` (`{"job_type","job_id","lines"}`), with the same keys; `get_log(kind, job_id=…)` gives that job's tail or refuses an unknown id | regression | n/a |

- **Retires:** `end_active_job` (`main.py:1191`, its tests, `test_serving_lifecycle.py:61`), the GPU-only
  `STOP_BUSY_JOB` words, and the module docstring's stale "Called by" list. (`run_while_idle` is retired by
  L-settings.)

### 5.2 L-settings (T01); merges second

- **Owns:**
  - `src/config/kg_sources.py` (new), `src/config/deployment_settings.py`, `src/config/server_settings.py`;
  - `src/utils/settings_store.py`, `src/utils/deployment_view.py`;
  - `src/api/services/data_locations.py`, `src/api/operator_access.py` (the env tuple at `:102-104`);
  - `src/ontology/settings.py`;
  - `src/webui/components/data_locations.py` (phase 1);
  - `configs/deployment.yaml` (comments: remove the stale `:12` claim; the sources block says the GUI is the place);
  - `docs/CONFIG_AUTHORITY.md` (the ontology-settings concern and its four layers);
  - `tests/unit/test_server_settings.py`, `test_webui_data_locations.py`, new `test_source_settings.py`.
- **Hand-off edit:** `training_manager.py`: deletes `run_while_idle` after switching `data_locations.apply_saved` and
  the fake to `run_with_slots` (§5.8).
- **Must not touch:** `download.py`, `loader.py`, `renderers.py`, `workspaces.py`, any Datasets or Test module, the
  runner (but that one deletion).
- **Provides:** §2.1. That is `kg_sources.*` (with `check_source_url`), `sources_directory()` and its notice and
  nesting rule, `OntologySettings.url_layers`, `save_source_urls`, `source_settings_view`, per-key `apply_saved`
  (with `ApplyOutcome` and `pending_reason` kept), and `HOLDS` made optional per key (a row with no lister shows no
  Holds line).
- **Needs:** `run_with_slots` and `busy_reason(resource)` (L-jobs).
- **Tests:**

  | Test | A item | Fails at baseline because |
  |---|---|---|
  | A table test of the four layers, each attributed: explicit `config_path` over GUI applied, GUI applied over the default YAML, YAML over built-in, and a role missing from an explicit YAML falls back | A03 | there is no GUI layer and no attribution |
  | `SHEPHERD_SOURCES_DIR` set at start: the Source files folder row, and `sources_directory()` as the Sources view reads it, say the environment provides the value (a "Ref:" line, never an instruction); a saved value is held back as for the other folders | A03 | there is no such variable |
  | A source-URL save is applied while a GPU job holds the slot and a CUDA holder holds the lock | A03 | `save` refuses the key; apply waits for the GPU |
  | Saving one row leaves another row's pending change pending, and leaves the draft typed in it (browser test) | A03 | `save_and_apply` applies every pending key |
  | A `workspaces_root` apply waits while a data job runs (a FakeProcess data job) | A03 | data jobs are invisible |
  | `check_source_url` refuses a user name or password, a query, a fragment, another scheme, a fifth URL and a 2,049-character one, naming the role and the URL without its credentials; the acquisition snapshot refuses a legacy YAML URL that carries them | A06 | there is no check |
  | A sources folder that is, lies inside or contains the workspaces root or the registry is refused at its save, and at the save of either of those while it is set | fail-closed | n/a |
  | `ApplyOutcome.applied/.pending/.message` and `pending_reason` (in `GET /api/v1/settings/deployment` and `scripts/deployment_settings.py --json`) keep their shapes; `applied_keys` and `pending_reasons` are added | regression | n/a |
  | Existing keys keep every GPU check | regression | n/a |
  | Restart reads the same settings (a real subprocess; the launcher part is L-integration's A02) | A02 | n/a |
  | Concurrent saves of URL and path keys lose nothing (real `flock`) | A03 | n/a |
  | An unreadable file refuses the URL read | fail-closed | n/a |

- **Retires:**
  - `run_while_idle`;
  - the stale YAML-only and env-only GUI guidance, including the loader refusal text at `loader.py:537-546` (whose
    words move to the sources lane);
  - the all-or-nothing apply;
  - `HOLDS`' "the dashboard builds no graph".

### 5.3 L-sources (T02, except the browser receiver); merges third

- **Owns:**
  - `src/ontology/download.py`;
  - `src/ontology/loader.py` (phase 1: `download_first`, URLs through `strip_credentials`, the refusal words);
  - `src/data_sources/hpo_annotations.py` (§2.5; its `:11` hint names `DEFAULT_ONTOLOGY_SOURCES`);
  - `src/kg/source_store.py`, `src/kg/acquire.py` (new);
  - `src/api/services/source_acquisition.py` (new, with `retry`);
  - `src/api/services/server_lists.py` (intake by kind, `list_sources`, `resolve_source`);
  - `src/utils/file_modes.py`, first owner (`_place_new` made public as `place_new`);
  - `scripts/acquire_sources.py` (new);
  - `tests/fixtures/sources/` (new: the four-file synthetic source set, below);
  - `tests/unit/test_ontology_download_policy.py`, `test_server_lists_intake.py`, `test_probe_download_phase.py`;
  - new `test_source_store.py`, `test_acquire_sources.py`, `test_annotation_format.py`;
  - new `tests/integration/test_acquire_http.py`, with a real `http.server` on 127.0.0.1, admitted by
    `allowed_hosts`.
- **Hand-off edit:** `training_manager.py`: the `JOB_TYPES["sources"]` row (§2.7).
- **Must not touch:** settings modules, the runner (but that row), the build modules and CLI, any WebUI module,
  `cohort_registry`.
- **The fixture.** `tests/fixtures/sources/` holds `mondo.obo`, `hp.obo`, `phenotype.hpoa` and
  `genes_to_phenotype.txt`: small text files sized from `setup_demo.build_demo_kg` (10 phenotypes, 8 genes, 5
  diseases). MONDO terms carry the OMIM and ORPHA xrefs the annotations use, HPO terms their `is_a`, phenotype.hpoa a
  `#version:` line, and genes_to_phenotype.txt today's `ncbi_gene_id` header. A short README states the budget it
  supports. L-sources serves these bytes over its HTTP fixture; L-build proves they allocate (§5.4); L-integration
  reuses them for A20 and the H sheet (T08's "independent test data"). It is not a demo pipeline: it goes through the
  same acquisition and build as any file.
- **Provides:** §2.2, §2.4, §2.5, §2.6, and the parser's `last_reads`/`scan` for the build lane.
- **Needs:**
  - from L-settings: `sources_directory`, `kg_sources`, `load_ontology_settings` layers;
  - from L-jobs: `start_data_job`, `new_job_id`, `job_progress`.
- **Tests:**

  | Test | A item | Fails at baseline because |
  |---|---|---|
  | Each of the four roles from the real-socket HTTP fixture (200, the 3-hop chain), from a server-folder file and from a staged upload gives one store entry with one digest. The same bytes twice give one file and two receipts. | A04, A07 | n/a |
  | Through the real transfer: a 404/500, a body shorter than Content-Length, an HTML 200, a wrong role (hp.obo as mondo; a gene file as disease annotations), unparsable bytes, a redirect to a private address, a body over the limit, and a stall past the deadline. Each is refused at its level with its reason, publishes nothing, and leaves an earlier entry untouched. | A05 | for annotations, an HTML 200 and a role swap are accepted as zero rows |
  | A policy refusal of the first URL still moves on to the next (`test_probe_download_phase.py:179-189` unchanged); an HTML page delivered for `mondo.obo` is refused and `mondo.owl` is not tried | regression | n/a |
  | Cancel: SIGINT to the real `acquire_sources.py` child during a slow fixture body gives exit 130, no staging left, the OWL URL not tried and nothing published | A05, A08 | there is no acquisition child |
  | No credentials or signed query anywhere: the HTTP fixture redirects to an asset URL with a signed query and, in a second case, to a refused address carrying one. The runner's log line, the record's `inputs`, the progress file, the child's log tail, the receipt and the refusal words hold neither | A06 | the redirect refusal names the whole hop (`download.py:189-251`) |
  | One batch from four staged uploads and one download | A04 | n/a |
  | Retry gives a new job id: a configured item uses the URLs configured now, a one-off URL is reused, an import-folder file is resolved again by name, and an upload item is refused with "Send the file again" | A08 | there is no retry |
  | Changing the saved URL during a job: the job's plan is unchanged and the next job uses the new value | A03 | there is no snapshot |
  | The parser's digest is of the bytes it parsed even when the file is replaced right after its read | A12 (parser level) | it reads in text mode and is hashed later; the repro is `repro/test_repro_19_13.py` |
  | Offline: an existing entry resolves with the network refused | A07 | n/a |
  | An unreceipted store file is listed as origin unknown and **Check** adopts it without inventing history | A07 | n/a |
  | Each fixture file reaches `buildable` as its role | A04 | n/a |

- **Retires:** the `_download_ontology` loop body (now `download_first`), the GUI-facing YAML hint in the refusal
  text, the annotation parsers' separate text open, and the second source hint at `hpo_annotations.py:11`.

### 5.4 L-build (T04); merges fourth

- **Owns:**
  - `src/kg/workspace_build.py` (new), `src/kg/provenance.py` (re-export `SOURCE_ROLES`);
  - `src/utils/file_modes.py`, second (`publish_directory`);
  - `src/evaluation/workspace_check.py` (new);
  - `src/api/services/workspace_builds.py` (new);
  - `src/ontology/loader.py` (phase 2: `settings=`, public `fetch_ontology`);
  - `scripts/build_knowledge_graph.py` (the thin entry; its `:219-221` hints name `DEFAULT_ONTOLOGY_SOURCES`),
    `scripts/setup_demo.py`;
  - `scripts/probe_deployment.py`: the moved `verify_workspace` and `_select_and_load` imports, and phase F's two
    build calls (`:9120-9190`);
  - `tests/unit/test_workspace_producer.py`, `test_data_pipeline.py`, `test_ontology_selection_cli.py`,
    `test_setup_demo.py`, `test_workspace_build_record.py`, `test_dataset_record_required.py` (it monkeypatches
    `_select_and_load` on the script module, `:541-561`);
  - `tests/integration/test_build_provenance.py`;
  - new `tests/unit/test_workspace_publish.py` and `tests/integration/test_workspace_build_job.py`.
- **Hand-off edits:** `training_manager.py`: the `JOB_TYPES["build"]` row; `tests/fixtures/sources/`: a resize only
  if its allocation test needs one (§5.8).
- **`build_knowledge_graph()` keeps its signature** and its refusal as `SystemExit`, now with `BuildRefused`'s words.
  It is the thin entry that its `main`, the probe (`:9134`, `:9184`) and the tests call: it builds a
  `WorkspaceBuildRequest` and calls `build_workspace`. Tests that stubbed its stages stub them on
  `src.kg.workspace_build`.
- **Must not touch:** the parser, download, store, settings and runner modules (but the one row), any WebUI module.
- **Provides:** §2.8.
- **Needs:**
  - `parser.last_reads`, `source_store.resolve`, `loader` phase 1 and the fixture (L-sources);
  - `job_progress` and `start_data_job` (L-jobs);
  - `kg_sources.SOURCE_ROLES` (L-settings).
- **Tests:**

  | Test | A item | Fails at baseline because |
  |---|---|---|
  | `tests/fixtures/sources/` through the CLI and through `start_build` (a real child process): both outputs are accepted by `verify_workspace` and `server_lists`, with the budget the fixture's README states. The content contracts are compared (graph digests, provenance sources, manifest bindings), not timestamps. | A11, A20 | n/a |
  | An annotation file replaced right after the parser's read, through the real build entry: the record holds the parsed bytes' digest | A12 | it records the replacement |
  | A store file rewritten in place after the form chose it: `expect_sha256` mismatch, `BuildRefused`, nothing published (through `start_build` and a real child) | A12 (GUI path) | there is no store |
  | The `test_data_pipeline` fixtures build the graph digests recorded at `f5f7f28`, pinned in the test: the same-read parser keeps every row | G8, T04.4 | it passes at baseline by design; it is shown to fail against a variant that drops the `strip()` |
  | Two real processes publish one name: exactly one wins, and the other is refused with nothing replaced | A13 | n/a |
  | An existing workspace, an existing workspace with checkpoints, and an empty directory squatting the name: all refused | A13 | `rename` replaces an empty directory; in-place writes |
  | An `OSError` and an `ENOSPC` injected in the tensor write; SIGINT mid-build; SIGKILL mid-build (runner cleanup by the record) | A13 | a failure after `mkdir` leaves a half directory under the final name |
  | A real build child whose parent is SIGKILLed before its publish publishes nothing and removes its staging | A10 | n/a |
  | `null`, non-integer, out-of-domain and insufficient budgets: the same field words from `check_build_form`, the runner start and the CLI. Insufficient coverage is refused before publish. | A14 | n/a |
  | Probe phase F into a fresh `--work` builds as before; into a re-used one, the existing `real_workspace` is refused by name before anything is read | A13 | in-place rebuild |
  | Every old workspace reader still passes | regression | n/a |

  *2026-12-01 (the Codex review of 88bbccd, DS-T1):* the G8 row's test pins the digests recorded at `f5f7f28` for
  `kg.json`, `edge_indices.pt` and `num_nodes.json` only. `node_features.pt` is compared byte for byte with the
  f5f7f28 feature rule (one generator seeded with 20260909, each type's nodes at the requested width, in the pinned
  `num_nodes.json`'s order) drawn in the test's own process (`tests/fixtures/node_features.py`): torch draws the
  features through a CPU kernel it picks per host (vectorised on x86 with AVX2 or AVX-512, scalar on aarch64), so an
  aarch64 host wrote other bytes for the same build, at `f5f7f28` as at 88bbccd, and failed the digest pinned here.

- **Retires:**
  - the orchestration body in `scripts/build_knowledge_graph.py` (N03);
  - the `file_sha256` annotation hashing;
  - the in-place CLI rebuild and the in-place `setup_demo` write;
  - the probe's own copy of `verify_workspace`;
  - the script's second set of source hints (`:219-221`).

### 5.5 L-intake-eval (T02.3 browser receiver, T05); merges fifth

*2026-12-02:* the browser receiver and `file_intake` this lane built are retired (the CP0 status's record of that
day); its evaluation import flow (T05) stays.

- **Owns:**
  - `src/api/services/uploads.py`, `src/api/routes/uploads.py` (new);
  - `src/api/middleware/gradio_routes.py` (words only);
  - `src/evaluation/cohort_registry.py` (§2.9 helpers), `scripts/import_cohort.py` (onto `prepare_version`);
  - `src/webui/components/evaluation_import.py`, `src/webui/components/file_intake.py` (new);
  - `src/webui/components/test_page.py`;
  - `src/webui/components/datasets_page.py` (phase 1: the view switch with two views and the selection group);
  - `src/webui/shell.py` (phase 1: the hand-off fields);
  - `src/webui/components/renderers.py` (phase 1: the shared version rendering moved from Test and Datasets, G11);
  - `src/webui/app.py` (phase 1: CSS and the upload docstring);
  - `tests/unit/test_webui_test_page.py`, `test_webui_datasets.py`, `test_cohort_registry.py`,
    `test_import_cohort_cli.py`, `test_gradio_routes_guard.py`;
  - new `test_uploads_route.py`, `test_evaluation_import.py`;
  - first owner of `tests/unit/test_operator_access.py` (`:425` route set, `GATED_HANDLERS`) and of
    `tests/unit/test_webui_shell.py` (walk stops).
- **Hand-off edits (§5.8):** `settings_store.py` and `data_locations.py` (the `"uploads"` gate, two lines);
  `data_locations.py` `HOLDS` words for the registry and the import folder, with their pins in
  `test_webui_data_locations.py:663-700`; `main.py` (the router, two lines); `operator_access.py` (the docstring's
  route list).
- **Must not touch:** the runner, settings (but those lines), the sources and build modules, `server_lists.py`.
- **Provides:** §2.3, §2.9, §2.10 (phase 1), `file_intake` for the gui lane, and `ctx.datasets_view`. It builds the
  Workspaces and Evaluation data views to the CP0 mockups (W1–W3, E1–E8).
- **Needs:**
  - `source_acquisition.start` with upload items and the intake listing default (L-sources);
  - the registry setting (it exists).
- **Tests:**

  | Test | A item | Fails at baseline because |
  |---|---|---|
  | Real app in a subprocess (the `test_dashboard_mount.py:286` pattern): a read-only request, a bad name, an over-limit length, a missing length and an unset root each get their status with `receive_calls == 0`. Each guard is also shown to fail against a variant that reads the body first. | A06 | variant only |
  | Over-limit streaming, a disconnect mid-body, an injected `ENOSPC`: only that upload's file is removed, and other `.incoming` and user files are untouched | A06 | n/a |
  | Two concurrent uploads with one name and different bytes: two upload ids, two digests, no overwrite | A06 | n/a |
  | The user's filename never appears in a server path except as the basename leaf of a case upload | A06 | n/a |
  | An Apply of the sources folder waits while an upload into it is open; a folder applied after the bytes arrived makes the start refuse the upload with its words, and discards it | A06 | n/a |
  | One test, one set of bytes: through the real route, the HTTP fixture and the server folder, they give one store entry, one digest and three receipts | A04 | there is no route |
  | Supplied (intake file and browser file), generated val and graph edges with the real trained fixture: each through the flow's handlers, in the registry, read by Test, Models and Results with one identity. A supplied import's output is byte-for-byte the old flow's. | A15 | there is no GUI path for two kinds |
  | Preview, then a change of workspace, source, role, content **or registry**: Import refuses and writes nothing | A16 | a registry change commits elsewhere (G2) |
  | A committed version is unchanged after a later upload of different bytes with the same basename: its files and manifest digest are equal | A16 | n/a |
  | Test → Datasets → Import → Back to Test: Test keeps the checkpoint it had when "Import a version…" was pressed and shows the imported version (label and digest). A late Cancel on Test never cancels a newer run. | A19, A08 | no version hand-off; unbound cancel |
  | The Datasets selection under a slow refresh with a click in between (controlled event order, no sleeps) | A18 | G4 |
  | The case file's size limit is said before a file is chosen | T02.3 | n/a |

- **Retires (N01):**
  - the Test import drawer: `preview_summary`, `_prepare`, `preview_import`, `commit_import_ui`, `open_import`, the
    drawer components and states, its CSS, `_IMPORT_FOCUS_JS`, `KG_EDGES_IMPORT` and the CLI-only empty state;
  - the tests that pin them (moved to the flow or removed with the drawer); `test_the_import_is_one_at_a_time_and_there_is_no_upload`
    is rewritten to pin "only the controlled receiver, never Gradio's upload";
  - `IMPORT_LINE` and `BUILD_COMMAND`/`commands_html`, as shown words (the CLI stays documented in the guides);
    2026-11-29 (phase A fix stage): `IMPORT_LINE` is retired. `BUILD_COMMAND`, `DEMO_COMMAND`, `COMMANDS`,
    `commands_html`, `BUILD_STEP`, `BUILD_LINE` and `build_line_html` stay drawn on Workspaces until L-gui's
    New workspace… gives W1 and W2 their next step: retired before it, an empty or unset workspaces folder
    would name no way to build a dataset (the WebUI skill's §9). L-gui retires them with its build form, as
    "the CLI-only build words" of §5.6;
  - the import-flow branches of `scripts/import_cohort.py`, which now go through `prepare_version`.

### 5.6 L-gui (T06); after the five lanes merge

- **Owns** (the phase-2 owner of every shared UI file):
  - `datasets_page.py`;
  - new `sources_view.py` and `build_form.py`;
  - `workspaces.py` (`NOTICES`/`NOT_USABLE`: "Needs a source files folder");
  - `renderers.py` (`REASONS`, the source rows, a data job's state, one size-words helper);
  - `data_locations.py` (`HOLDS["sources_dir"]` → `list_sources`) and its pin in `test_webui_data_locations.py`;
  - `shell.py`, `app.py` CSS;
  - `test_webui_datasets.py`, new `test_webui_sources.py`;
  - `test_webui_shell.py` walk stops, `tests/fixtures/browser.py`;
  - the `test_operator_access.py` handlers;
  - `docs/working/datasets-pipeline/mockups/` and the `UI_LEDGER.md` rows.
- **Must not touch:** back-end modules. A defect found there is fixed by its owner lane, on a fix branch.
- **The mockups exist already.** T00 made them (CP0) and committed their README, states table, measurements and
  sources in [`mockups/`](mockups/README.md); the HTML and the PNGs are not committed, as the ops-wiring mockups'
  PNGs were not, and are made again from the sources. L-gui makes the changes of §5.6.1 and builds to them. They stay self-checked, never owner-approved, and H01 stays open.
- **Provides:** the Sources view (§2.10), the source settings UI over `save_source_urls`, the build form over
  `check_build_form`/`start_build`, and the data jobs drawn by kind over `last_job`/`cancel_job`.
- **Needs:** everything above.
- **Tests:**
  - **A17, every state rendered** in the layout walk at the skill's sizes, operator and read-only: zero setup, empty
    sources, partial sources, an empty workspaces folder, a workspace with a model, one with results, downloading,
    sending, building, failed, cancelled, interrupted, a long error, unknown version, and one- and two-line warnings.
  - **A18:** a slow download completing, a slow workspace read, search, clear and paste in the lists, a fast
    workspace switch, a click during a Sources refresh, and Get or Build right after a source change. Controlled event
    order; Build submits exactly the selected digests.
  - **A19:** the three views share one workspace identity; Use for training changes no served model; a new build
    changes no served identity.
  - **A08:** a refresh, a page change and reopening Datasets reattach to the same job id; Cancel carries it.
  - **A09:** while a data job runs the page stays operable; only the actions that wait on the data slot are dimmed,
    each with its need line.
  - **A03:** a Save in Change source… keeps the other roles' drafts.
  - **T02.3:** each role's size limit is said beside Choose a file….
  - **Firefox** where available, recorded separately.
- **Retires:** the read-only Datasets docstring ("Nothing here is gated") and the CLI-only build words
  (`BUILD_COMMAND`, `DEMO_COMMAND`, `COMMANDS`, `commands_html`, `BUILD_STEP`, `BUILD_LINE`,
  `build_line_html` and their tests in `test_webui_datasets.py`, left drawn by L-intake-eval until the
  build form exists: §5.5, 2026-11-29).
- *2026-11-29, L-gui stage G4:* **Sources' Add a file › This computer is built**, on the intake lane's one
  control (`file_intake`, merged at `81bce93`), with the sending state S9 and the sent state walked at every
  layout size (A17). What it is and where it differs from the mockups: §5.6.1's dated G4 block.
- *2026-11-29, L-gui fix stage:* the lane's functional and design reviews of `2447217` are answered: every
  writer of a Datasets panel reads the view in the selection group, Get spends only what it started, Retry
  follows the service's rule, the build form reads the source store where it is drawn, and Add a file, the
  forms' notes and the selected row follow the mockups. §5.6.1's dated fix-stage block.
- *2026-11-29, at integration (L-gui, merged in `3175bff`, its commits as re-signed on the branch: `3557869` a merge of
  L-intake-eval's phase A, `ba651ca` G1, `7185e97` G2, `68da425` G3, `16ce28b` a merge of the branch at `81bce93`,
  `b071781`, `2447217` G4, `8cd4c50` the fix stage):* its
  deviations are §5.6.1's dated G1–G4 and fix-stage blocks and this section's two lines above; its shared-file edits
  are §5.8's rows (`renderers` pins, and `file_intake` and `evaluation_import` twice). Its retirements hold at
  `3175bff`: no CLI-only build word is left in `src/` (§2.3's dated line), and the read-only docstring is gone. Left
  open: BACKLOG 79 (a) and (b) (a view switch during a send; a second send while a Get starts), 80 (the build's and a
  download's refusal leads, UI ledger DS-9), and the UI ledger's DS-8 (Data locations' five rows at 1850 × 960, the
  owner's look); Firefox was not run (Chromium only), and every new screen waits for the owner's look (H01).

### 5.6.1 Mockup changes, and spec changes the mockups caused

The GUI lane makes these changes when it commits the mockups:

1. **S6, Details › "Then".** "the OWL address was not tried: a refused file stops the list" states a rule the code
   does not have. The real rule (§2.2): a policy refusal or a failed transfer moves on, and a file that arrives whole
   and then fails its check does not. The words become "Not tried: the first address answered with a whole file, and
   a file that fails its check is not followed by the next address."
2. **S9 and Add a file.** Sending only stages the file (§2.3). Once sent, the role's row shows it as that role's
   choice, "Sent, not checked yet", and the next Get checks it. S9's "The check then runs on the server." becomes "It
   is checked when you press Get." An import-folder pick likewise sets the role's choice and starts nothing.
3. **The Sources primary is the one batch** (G6). "Download 4 files" (S2, S4, S7) becomes "Get N files", matching the
   table's "Get" column, with its line saying where from.
4. **Two states the table lacks:** interrupted (a sources job, and a build interrupted after its publish), and a
   failed sent file, whose action is "Send the file again", not Retry (§2.6).
5. **Size words** use §4.2's decimal limits ("Up to 1 GB" for MONDO, "Up to 250 MB" for the other roles, "Up to 64 MB"
   for a case file). The mockups already read so for MONDO.
6. **Kind words** (added 2026-11-29 by L-intake-eval): E3, E4 and E6 name the kinds "Supplied cases" and "Graph edges";
   the view draws the app's one wording of a kind ("Supplied cohort version", "KG edge set", §2.9), and the mockups
   take it.

The spec changed to agree with the mockups:

- A data job is drawn by kind, in its own view, not as one card over both panels (§2.10). It uses the same reader
  (`last_job`, `cancel_job(id)`), and it does not repeat the facts the rows and stages already show.
- §4.4's names: Not declared, Not kept, None yet, Cancel download / Cancel build / Cancel sending, Retry MONDO, Build
  again, the "›" on navigation buttons, Lost terms, the Workspaces table's Sources cell, and the sources folder's
  notice words (the mockups' open point 7).

Left to L-gui (the mockups README's open points): 2, Preview spans its panel (kept); 3, Sources at zero setup shows
only the notice (kept: T06.2); 4, a third `.shep-link` copy. That last one is a shell candidate, not a decision here:
`renderers.py` and `model_list.py` also draw the class, so a SHELL_CSS rule changes other pages, and L-gui moves it
only if the shared walk shows no change elsewhere. Also 5, `#shep-ds-table` `flex: 1 1 auto`; and 6, a named
renderer for a job's state.

*2026-11-29, L-gui stage G1 (the Sources view, `src/webui/components/sources_view.py`), where it
differs from the mockups or decides what they left open:*

- **Row order** is the order a Get runs the roles (`kg_sources.SOURCE_ROLES`: MONDO, HPO, Disease
  annotations, Gene annotations), so a running batch fills the rows from the top; the mockups drew
  HPO first.
- **Check and Add start nothing.** Each makes its file that role's part of the next Get and ticks
  the role (§5.6.1 item 2); Get submits the batch exactly as drawn (a Check by its digest, a pick
  by its import-folder name). **Retry** stands in Get's place after a failed batch while the reader
  has changed nothing, and retries that job by its id; Cancel download is drawn only for a job that
  runs. "Another URL…" (§4.4) is not drawn: no mockup has it, and Change source… covers a lasting
  address. While a sources job runs, the Get column shows its batch, dimmed (S4).
- **The job line is the shared reason line** (`.shep-reason`) beside Get, so a dimmed Get has its
  reason beside it (R-WHY); the done, failed, cancelled and interrupted words count the files
  actually kept ("Nothing was kept." only when none was).
- **Add a file shows the import folder only** until the intake lane's `file_intake` merges: its
  seam is `sources_view._add_group` (This computer and S9's sending state join there). A failed
  sent file's details already say "Send the file again from this computer." from the job record.
  The size limit beside the pick reads `source_store.SIZE_LIMITS` (`uploads.UPLOAD_LIMITS` is not on
  this branch; §3.1 has it derived from the same table).
- **Change source…** opens in the details' place; its Save is secondary (the view's one primary
  stays Get); the field's format is said under it, then `check_source_url`'s words per line.
- **A failure's words** are the server's, each message its own sentence (no semicolon) and no
  server path; the redirect hops ("Answered by" in S6) are not drawn: a failed item's progress
  carries none.
- **Read-only**: the import folder is not listed (it is declared patient-level), Check is not
  drawn, the ticks are dimmed, and Get, Add and Change source… carry the lock with D8's phrase.
- **The poll** is on the shell's fast timer, as §2.10 says; it reads the runner's memory only, and
  the latest sources job only while a data job holds the slot or held it at the last tick.
- `.shep-link` gets a third, page-scoped copy (open point 4 stays open).

*2026-11-29, L-gui stage G2 (the build, `src/webui/components/build_form.py`, and Workspaces' Sources
group), where it differs from the mockups B1-B5 and W1-W3 or decides what they left open:*

- **Roles** read in `SOURCE_ROLES` order everywhere (MONDO, HPO, Disease annotations, Gene annotations),
  as in Sources; the mockups drew HPO first.
- **A select's option** is "release · 12-hex digest", the release being the declared version's last
  segment (`renderers.release_words`: "hp/releases/2026-09-01" reads "2026-09-01"; the whole value is the
  Sources view's and the cell's title), "Not declared" where none is; its value is the full digest, and
  Build hands `start_build` exactly the digests chosen (A18). A role with one ready file is chosen for the
  reader; with several, none is ("2 files are ready: choose one. A build never picks for you."); with none,
  the select's note says where to get one.
- **Field problems** come from `check_build_form` alone (A14). A field's problem stands under it once the
  reader has changed that field; until then the form's first need stands beside the dimmed Build ("○ Name
  the workspace first."), so a fresh form is not a page of red. A name the list shows reads in the page's
  words ("A workspace named demo exists. Choose a new name."); every other problem in the service's words,
  each message its own sentence, no server path. The numbers' words name the request's parameters
  ("num_train must be >= 0, got -1."): the build lane's wording (§6). *2026-11-30: superseded by the T08 fixes
  (`2605b12`): a number's problem names it by its label ("Train samples must be >= 0, got -1."), the rule's words
  after it, and Val fraction's names no library function (§2.8's dated line; UI ledger DS-9).*
- **The samples** are five numbers on one line at the owner's window (Train samples, Val samples, Val
  fraction, Sample seed, Feature size; "Val fraction" for the mockups' "Val disease fraction", which wrapped
  its label and put the numbers on two lines), under them the one line on the shared rules.
- **A running build** shows the build lane's stages (`workspace_build` progress) as eight steps: "Check the
  form" first, and the two annotation files' parse as one step ("Read the annotations"); B3 drew seven.
  Under them "Built from": the job record's form (name, start in UTC, each role's release and digest, the
  samples), no server path. The build's output is not drawn: the runner keeps its last lines, and a
  failure's reason reads them.
- **A failed build** leads with "✕ Not built: <the reason's first sentence>.", then "Nothing was published.
  The form keeps its values."; Details › holds the stage it reached, the whole reason (the child's last
  line that is not a logging line, or a traceback's last line: `build_form.build_reason`) and the job. The
  form is filled from the job's record (`BuildForm.from_inputs`) once, never over the reader's edits after;
  the primary is Build again. Cancelled and interrupted read grey with the same "Nothing was published."
- **The details' place** follows the runner's latest build (`build_form.settle`): a running build is shown
  when the page or the view opens (A08) and kept while shown; a workspace chosen meanwhile is shown, and
  the line beside the dimmed New workspace… says "○ A workspace build is running. Show it ›". A build that
  ended unpublished comes back on an opening the day it ended (or when this tab started it) until Close. A
  build this tab started or watched that published selects its workspace, whose details lead with "● New:
  your build published it." (B5; interrupted after its publish counts as published, §4.4). The page's
  data views share one tick (`sources_view.data_job_poll`, wired by `datasets_page`): the fast timer,
  off the queue, the runner's memory only, a change handed to the view shown through a hidden component
  (`sources_view.HANDOFF_ID`, `build_form.HANDOFF_ID`), not a ``gr.State``: the answer to a ``queue=False``
  request dispatches no State's ``.change``, so G1's Sources view did not move while it stayed open (a
  download started elsewhere was drawn only once the reader acted). One listener, since each listener a
  tick is one more request on every page.
  *2026-12-01 (BACKLOG 88):* every request, this tick's included, also costs the browser a pass of
  Gradio's loading status over its record: the inputs of every listener whose event has completed, the
  components a listener showing progress has named, and, before `shell.no_hidden_progress_targets`,
  every listener's outputs seen so far (the whole layout once the page load's restore had run). This
  tick, which shows no progress, adds no output to the record but still makes the pass; since the R12
  review's T88-R1 each listener that shows progress names at most one component, and one whose outputs
  are States only (Build, Get and their Cancels) names none: 17 components in all (corrected
  2026-12-01, the R12 recheck's N4: this said they name one component each, 17 in all; 24 name one,
  several of them the same one, and four name none). What is left is mostly the inputs, which Gradio
  keeps (127 components once every page has been shown).
  *(Corrected 2026-12-01: this said a tick costs its request alone.)*
- **Sources (4)** in the details: Role, Version ⓘ, Digest, Acquired, joined by digest to the store's
  receipts; a file the store no longer keeps reads the record's declared release (an annotation file,
  whose release no record declares, "Unknown") and "Unknown" for how it was acquired. A synthetic build
  draws no group. The table's Sources cell names the two ontology releases, each one fact of a chain
  (`chain_html`), " · " between them (§4.4's example has a comma).
- **An empty Workspaces list** says its state and one next step, the button that takes it ("No workspace
  yet. Next, build one from the four source files with New workspace."); an unset folder, its notice
  alone. The CLI-only build words and the read-only docstring are retired (§5.6).
- **`renderers.py`** holds the one renderer of a data job's state (`job_state_html`, `job_mark`,
  `job_time`: the mockups' open point 6), the source row (`source_row_html`, `source_version_html`,
  `acquired_words`), the role names (`SOURCE_ROLE_NAMES`) and the size words (`size_words`,
  `progress_words`, one unit table). The Sources view (G1) draws through them; its cancelled line, which
  closed its paragraph with `</span>`, is well-formed, and a download interrupted after every file was
  kept now wears the done mark.
- **Data locations**: the source files folder's Holds entry reads `list_sources`. No density change: at
  1850 × 960 with nothing set the body is 747 px and its rows 860 px; the four suggestion lines under
  Create are 120 px of that, and putting each beside its Create needs every box at most 16.9em (from 30em),
  the floor kept for a path, at the owner's window only. The body scrolls with the shared cue (SW-LK1's
  done-when), as before.
- **Read-only**: New workspace…, the fields, Build and Cancel build are locked with D8's phrase.
- Firefox is not installed in this environment; the look ran in Chromium only.

*2026-11-29, L-gui stage G3 (the lane's checks and records), what was checked and where, what it
found, and the built screens against the CP0 mockups:*

- **A17, every state rendered** (`test_webui_shell.py::test_every_datasets_state_at_every_layout_size_has_no_finding`):
  the real dashboard (`app.create_gradio_app`, mounted as the API mounts it) over real folders
  (`tests/fixtures/datasets_states.py`: a store with all four roles and an older MONDO, one with three and a
  digest-named MONDO of no receipt, an empty one; a workspace built from the four files and the demo, whose
  model is served, with two versions in the registry), the runner's answers standing in for a job
  (`last_job`, `running_jobs`). Nine states (zero setup, empty, partial with an unknown version and a saved
  address not in effect yet, downloading with a declared total, receiving without one, building, failed with
  long errors, cancelled, interrupted), each view they change reached by acting on the page
  (`browser.UI_WALK_JS`' new ``act`` steps: a view chosen, a row chosen, a form opened, Evaluation data's
  preview made and then changed for its two-line warning), at every layout size, as an operator and as a
  read-only viewer: 46 views, 598 stops. `layout_problems` at zero everywhere, `ui_problems` at zero at every
  window at or above the floor (under it the document scrolls by design), the focus walked at 1850 × 960
  and 1280 × 720, each view's primary inside the window, each state's own words drawn where it is said, D8's
  phrase in every read-only state but zero setup. Sending a file (S9) is not walked: the intake lane's browser
  receiver is not on this branch.
- **What the walk found.** The walk's ``edge-heading`` rule counted the controls after a region (its panel's
  footer: Import and Close) as the last heading's, so Evaluation data's form ending at its preview's heading
  over words alone read as a lone title at 1280 × 720 (the rule fixed: only the heading's controls in the
  region; its self-test fails on the old rule). Nothing else: no page change was needed for A17. Seen in the
  shots and recorded for the owner's look, not changed: a long failure reason leads Sources' failure block
  cut at 140 characters ("… not …"), its whole text behind Details ›; at 1280 × 720 the stale preview's ▲
  lies under the import form's fade, Import dimmed beside "Preview again first.".
- **A18, controlled event order** (an `threading.Event` holding one handler inside its work, never a sleep):
  Get right after a Check (`test_webui_sources.py`; **a defect of G1's wiring, fixed**: Get ran in the acts'
  group alone and read the batch drawn before a Check, a tick or an Add still waiting in the selection group,
  so it started the old batch; Get now first waits in the selection group, `sources_view._after_the_choices`,
  while Cancel still carries the job drawn when pressed); a click and a tick during a held Sources read;
  Build right after another MONDO file is chosen (`test_webui_datasets.py`: the digest shown is the one
  submitted); a fast switch, a Workspaces row then Evaluation data's Workspace select, the first held; search,
  clear and paste in the build form's MONDO select, then Build (a real browser); a slow download completing
  while Sources stays open, the reader's chosen role kept (a real browser, the tick's hand-off). The slow
  workspace read is G4's existing test.
- **A19**: no Datasets listener writes the served model and no Datasets module reaches the serving lifecycle;
  Workspaces and Evaluation data draw the one selected workspace, Sources takes none.
  **A08** in a real browser: Sources opened, the page reloaded, Training and Datasets again each draw the same
  job, and Cancel download asks for exactly its id. **A09**: the walk's downloading and receiving states keep
  Use for training pressable beside the dimmed New workspace… and its need line (G1 and G2's unit tests
  keep the rest). **A03** and **T02.3** are G1's tests.
- **Mutations** (each broken variant fails its test, the lane's evidence `ev/g3/mutations`): Get without its
  wait; a role chosen outside the selection group; Build handing the drawn values; a row's choice outside the
  group; the old ``edge-heading`` rule; Use for training writing the served model; the tick never handing a
  job's end over; a download's job line not drawn (the A17 walk).
- **The built screens against the mockups** (the mockups README dates its own changes, §5.6.1's items 1-6):

  | Mockup | Built | Why |
  |---|---|---|
  | Roles HPO first (all S and B states) | MONDO, HPO, Disease annotations, Gene annotations | the order a Get runs them (G1, G2) |
  | Add a file: This computer and Import folder (S2, S3, S9) | Import folder only; S9 not built | the intake lane's `file_intake` is not on this branch; the seam is `sources_view._add_group` |
  | "Another URL…" (§4.4) | not built | no mockup drew it; Change source… keeps a lasting address (G1) |
  | Change source…: a help bubble on the format | the format words under the field, Save secondary | `test_webui_help` forbids a new `info=` source; the view's one primary stays Get |
  | S6 details: Reached, Refused at, Why, Asked, Answered by, Then | Reached, Why, Asked, Then | a failed item's progress carries no hops |
  | S6 lead: the reason in a few words | the server's reason, cut at 140 characters | the server's words are kept; the whole reason is under Details › (an owner look) |
  | Job line in its own footer note | the shared reason line beside Get (`.shep-reason`) | R-WHY: a dimmed Get has its reason beside it |
  | B3: seven stages | eight: "Check the form" first, the two annotation parses one stage | the build lane's progress stages |
  | B1: "Val disease fraction" | "Val fraction" | the five numbers fit one line at 1850 |
  | B1 options: declared version · digest | release · 12-hex digest | the version's last segment (`renderers.release_words`) |
  | B2: the field's ✕ shown at once | under a field once it is touched; the first need beside Build | a fresh form is not a page of red |
  | W3 Sources cell: a comma | " · " between the two releases | each release one fact (`chain_html`) |
  | B4: Log behind Details › | Stage, Why, Job | the runner keeps its last lines; the reason reads them |
  | S12 (added): Get ended, a sent file | as drawn, the need line over the job line | — |
  | Data locations (not mocked): five rows in view | the body scrolls with the shared cue at 1850 × 960 | five rows fit only at 16.9em boxes (G2's measure) |

- Firefox is not installed here: every browser check ran in Chromium only.

*2026-11-29, L-gui stage G4 (Sources' Add a file › This computer, on the intake lane's `file_intake`), what
is built and where it differs from the mockups S2, S9, S10 and §5.6.1 item 2 (this block takes the place of
the G1 block's "Add a file shows the import folder only" and the G3 table's Add a file row):*

- **From** (`sources_view.FROM_CHOICES`): **Import folder**, then **This computer**, a segmented control under
  "Add a file", Import folder chosen when the page opens; the mockups drew This computer first and chosen.
  The order and the default are Evaluation data's "Case file from" (one control, one order on the page) and
  G1's group as it stood. A role chosen opens Add a file where its choice was made (a sent file on This
  computer, a pick on Import folder), else where the reader left it (`origin_for`).
- **One control a role.** Each role has the one "This computer" control (`file_intake.create_file_intake`)
  of its own kind, posting to the receiver's route for that kind, its limit beside Choose a file… ("Up to
  1 GB. Checked as MONDO before it is kept.", §4.4; the mockups put it under the button). Only the selected
  role's is shown, and only with This computer chosen, by a class (`add_classes`, `PAGE_CSS`), never by
  ``visible``: Gradio 6.30 unmounts what ``visible`` hides (measured: the view's script runs again, a fresh
  control). So a send goes on, drawn, while another role is chosen, and its answer is its own role's: one
  listener a role (`_on_sent` with that role), never the role shown. Trade-off: four controls in the page
  for one shown, against a send that would otherwise draw itself under the wrong role or lose its line.
- **The answer** is taken by the step Evaluation data's case file used inline, moved into `file_intake`
  (`take_sent`, `discard`, `Taken`) and called by both views (§5.8 row): D8 asked again by the handler, the
  id resolved by the receiver (`uploads.resolve_upload`) for the role's kind, so a forged id, one of another
  role or a case file's is refused in the receiver's words, and the name and size drawn are the server's.
- **The sent file is the role's choice** exactly as a pick is (§5.6.1 item 2): ticked, its row "○ Sent, not
  checked yet" (§4.4), the details "Chosen for the next Get: the file sent from this computer. A file sent
  after it takes its place." with "Use the configured source"; the name and size are said once, by the
  control ("● mondo-2026-11-03.obo sent, 53.4 MB."). Get's line counts it ("1 downloaded, 1 sent from this
  computer.", §4.4) and Get submits `RequestItem(role, "upload", upload_id=…)` through
  `source_acquisition.start`, nothing else of it.
- **The file a role holds** (the phase B review's B-R2, as Evaluation data keeps it, said in the page by the
  details' line): it stays the role's choice while another role is chosen (each role holds its own), and
  stays said beside a later send the browser refuses, that fails or that is cancelled; a later file the
  receiver takes replaces it and the one replaced is removed; an answer the receiver refuses leaves the role
  holding none (the step's one rule, both views); Use the configured source, an import-folder pick (Add) and
  Check take its place and remove it; Get gives it to its job (spent, not removed: the job owns it). Sources
  has no form to close; a reload ends the page's session and the receiver's sweep removes an unused file
  after a day (§2.3).
- **A send uses no data slot**, so nothing waits for it and nothing dims (A09): Get stays pressable and
  submits the batch drawn; a file still being sent joins the batch when it arrives (its role ticked). An
  answer asked before Get is drawn before Get starts (the answer runs in the Datasets selection group, where
  Get first waits: A18, "Get right after a send").
- **S9** is the control's own: the spinner and "Sending <name>", the bar with its figures, "Keep this page
  open until the file is sent." and Cancel sending, Choose a file… dimmed meanwhile. "It is checked when you
  press Get." (item 2's S9 words) is not drawn while a file is sent: once sent, the row's "Sent, not checked
  yet" and Get's line say it where the reader looks next (the mockups README's dated G4 line).
- **Found and fixed at the root (`file_intake`, §5.8 row):** the control dimmed its own Choose a file…
  while a file was sent with no shared reason beside it (the walk's ``disabled-reason`` rule at 1850 × 960
  and 1280 × 720): its sending line is now drawn as the shared reason line (`shep-reason`), so "◌ Sending
  <name>" is the dimmed button's reason, for Evaluation data's case file too.
- **Read-only**: Choose a file… is locked with D8's phrase under it (`send_note_html`); From still shows
  either way (it changes the view only).
- **Known limit, recorded:** switching the Datasets view, opening Change source… or another page during a
  send unmounts the Sources panels (they are switched by ``visible``, as G1 built them): the send goes on and
  its answer is still taken when it arrives (probed: a closure's ``trigger`` reaches the server after its
  component was unmounted), but its line is not drawn again on return and Choose a file… is usable again.
  Evaluation data's "Case file from" hides its control by ``visible`` too, the same way (L-intake-eval's
  view, unchanged). "Keep this page open until the file is sent." stays the control's words.
- **Tests**: `test_webui_sources.py` (the control a role with its limit, D8, the server's name, forged and
  other kinds' ids refused, Get's exact upload id, the held file's life, escaping, the listeners in the
  selection group; A18: Get right after a send, a role chosen while an answer is taken, and in a real
  browser a send going on while another role is shown and Cancel sending keeping the held file; the real-app
  look through the service's own receiver); `test_webui_shell.py`'s A17 walk with two states added,
  ``sending`` and ``sent`` (an operator's only); `test_operator_access.py` (`_on_sent` gated). Nine
  deliberately broken variants each fail their test (the lane's evidence, `ev/g4/mutations.txt`).
- Firefox is not installed here: every browser check ran in Chromium only.

*2026-11-29, L-gui fix stage (the lane's functional review F1-F6 and design review D1-D9 of `2447217`), what
changed and why (this block takes the place of the G4 block's "its limit beside Choose a file…" and
"D8's phrase under it"):*

- **A panel follows the view shown** (F1, F2; §2.10's one selection group). Every writer of a Datasets
  panel's visibility runs in the selection group, with the view switch as an input, and writes only for
  its own view: Evaluation data's Import version…, Close and the read after an Import leave its details
  and form to one step after them (`evaluation_import._panels`, `EvaluationHost.view`); Sources' Close runs
  in the group and Change source… opens the form only while Sources is shown; a Workspaces row writes its
  panels only while Workspaces is shown (`view_updates`' rule). An act answered after another view was
  chosen changes its view's state, which that view's switch draws when it is chosen again. Import
  version…'s slow read of the import folder stays outside the group, so a slow folder never holds a switch.
- **Get spends only what it started** (F3). Get's own step (the acts' group) writes none of the selection:
  it answers what it gave its job (`_on_get`'s ``spent``), and the batch is spent from the selection as it
  is by then, in the selection group (`sources_view._spend`): a role's tick and choice go where they are
  still what was submitted, so an answer, a tick, a Check or an Add drawn while the service started the job
  stays the reader's.
- **Retry is the service's rule** (F4): the items not kept (`_kept`: refused, and never reached), as
  `source_acquisition.retry` takes them; the job line counts the same once the job reached a file, and a
  job that ended before its first file says why in the runner's words.
- **The build form reads the store where it is drawn** (F5): `build_form.read_source_files` (moved from
  `datasets_page`, which calls it for the page's opening) is read again by the build's drawing from a fresh
  read (the opening, a view chosen, a tick's hand-off) and by New workspace…, and written back to the
  page's data (`fresh_files`), so a field's check sees the same files.
- **One sight of the job** (F6): `read_sources` takes the tick's sight (`seen`) from the runner's job before
  its words are made the page's, so a reason with "; " no longer redraws the view at every tick.
- **Add a file › This computer** (D1, D8, D9; the shared control, §5.8 row). Choose a file… with only its
  reason beside it (the control's ``why``: D8's phrase for a read-only viewer, as beside Get and Change
  source…); the limit, the file held and a send on the lines under it, on its edge, as the mockup S9 stacks
  them; Cancel sending drawn as a Gradio secondary button. T02.3's "beside Choose a file…" is read as next
  to it: the limit is the line under it, as the import folder's is under its pick and Add.
- **The Datasets forms' spacing** (D5, D6, D7): in `.shep-ds-form` a field's block pads nothing above or
  below it, so the form's one gap (8 px) spaces the fields, a field's note sits that gap under its control,
  From is as far from the import folder's pick as from Choose a file…, Add's bottom is the select's, and
  Add a file's title is closer to its content than to the files above it. Evaluation data's import form
  shares the rule.
- **Each fact once** (D2): the details' moved Sources row (a narrow table drops its column) is drawn only
  for a workspace with no Sources group.
- **No row marked beside the build** (D4): while the build's panel is mounted (New workspace, a build
  running or ended unpublished), the table draws no row's mark; the selection stays (``aria-current``;
  Evaluation data and Use for training read it). The mockups B1 and B3 mark none.
- **Not taken:** D3, the failed build's lead naming a request parameter ("Not built: num_train=2400 cannot
  cover 2914 allocated diseases."). The words are the build lane's allocation refusal
  (`src/kg/workspace_build.py`, like G2's number problems), a back-end module this lane does not edit; the
  lead taking the server's own first sentence is DS-9's owner look. Recorded for the build lane. *2026-11-30: taken
  by the T08 fixes (`2605b12`): the build child reports which numbers its refusal is about in its progress
  (`refused`), and the lead names each by its label: "✕ Not built: Train samples is 2,400, which cannot cover the
  2,914 diseases allocated to training." (§2.8's dated line). The lead is still the reason's first sentence;
  Sources' 140-character lead stays DS-9's.*
- **The walk's edge rule reads a turned mark where it is laid out** (`tests/fixtures/browser.py`, found by
  this stage's rerun): with a send's lines on the panel's edge, the walk read the sending line's spinner
  by the box round its turned corners, up to 3 px left of the title's edge at some frames, and failed on
  a line that is on it. A mark is read by its own box at the centre it turns about; one laid out off the
  edge is still found.
- **Tests**: `test_webui_datasets.py` (every panel writer in the group with the view; an act asked after
  another view was chosen; five real-browser races, each failing at `2447217`; New workspace… after files
  kept with the page open; the moved Sources row; the design review's geometry at 1850 × 960 and
  1280 × 720, operator, read-only and sending, with no layout or UI finding); `test_webui_sources.py`
  (Retry against the real `retry`; the tick's sight after a "; " reason; a sent file and a tick drawn
  while Get starts its job, through Gradio's queue); `test_webui_shell.py`'s edge rule self-test (a
  spinner turned 45 degrees, on the edge and 14 px in). Evidence: the lane's `ev/fix/`.
- Firefox is not installed here: every browser check ran in Chromium only.

### 5.7 L-integration (T07, T08 preparation)

- **Owns:**
  - the merges and their conflict resolution, on the stacked base (§5.0), including the one ops-wiring merge if it
    moved;
  - the full suite and `lint-imports` once at the integrated head;
  - **A02:** the real launcher (`launch_shepherd.sh`) on an isolated settings file (`SHEPHERD_SETTINGS_FILE`), with no
    `SHEPHERD_WORKSPACES_ROOT`, `SHEPHERD_REGISTRY` or YAML edit. The GUI creates the suggested folders, a restart
    keeps them, and the user's own settings file is untouched. Two starts are recorded, zero setup and kept settings
    (B02);
  - the real-launcher CPU flow (A20) on an isolated synthetic root, from `tests/fixtures/sources/`;
  - the official-source smoke (A21: the four PURLs through `acquire_sources.py`, then the parser and builder; if the
    network is refused, recorded as blocked with the actual error);
  - **A22:**
    - the retirement audit, by grep evidence for every item retired above;
    - every new public name with its production caller (§3.1);
    - the retained items of §3, each with its consumer;
    - the diff of goldens, schema and rule constants against `f5f7f28` (`FORMAT`, provenance schema 1, manifest
      schema 3, registry, ledger and rule versions), which must be empty;
  - the docs:
    - `ARCHITECTURE.md` (`:397`, `:633`, new rows; "checked branch" apart from "merged into main", B02);
    - `BACKLOG.md` (19.13 closed with tests; 25 and 29 partly; the registry/workspaces-root overlap of §2.1 as a new
      row);
    - the `PLAN_ONTOLOGY_PROVENANCE.md` dated status table (B03), the `PLAN_ONTOLOGY_PHASE2.md` §3.6 follow-up (B04),
      the `PLAN_TEST_RESULTS.md` M5 follow-up (B06);
    - a dated link at the top of `medical-kg-blueprint.md` to `ARCHITECTURE.md` and this round's plan, nothing in it
      marked done (B01);
    - a dated follow-up note in `docs/working/ops-wiring-and-ui-ux/README.md` that its "no source or build GUI"
      exclusion is taken over by this round, with H01 and H02 still pending, and a §12 Record row for the base this
      round stacks on (B09);
    - this round's README (its plan, its status line and its record rows), and the indexes `docs/README.md` and
      `docs/working/README.md` (T07.6);
    - `deployment-guide.en.md`/`deployment-guide.md` (the GUI paths, the CLI kept for automation, the no-overwrite
      `--workspace`);
    - `data/external/README.md`, which names `DEFAULT_ONTOLOGY_SOURCES` instead of its hpo.jax.org links;
  - T08: the probe's data-flow checks (acquisition and build CLIs into the existing report schema), the H01-H11 sheet
    with the real button names, the evidence template, and the package (< 30 MB). The sheet and T08's environment
    step say: until both A/B slots carry this code, do not run the other slot's `build_knowledge_graph.py
    --workspace` or `setup_demo.py` on the shared workspaces root (§2.8).
- **Must not:** add features. A defect found is fixed in the lane that owns the file, on a fix branch, then
  re-merged.
- *2026-11-30:* the T08 fixes (A22's duplicates, DS-9/D3, A20's findings on the round's path) ran on one fix branch,
  `wt/fix8` from `3175bff`, merged in `44b0251`: every owning lane had merged and closed, so the fix stage edited
  their files itself, each file under a dated §5.8 row (39 files: 23 in `src` and `scripts`, 16 tests and fixtures).
  Each change answers one of those findings (the Workspaces details' Fine-tune tasks row is the mockup W3's, which
  L-gui had not built); a test whose words or names changed is listed with its file.

### 5.8 Shared-file hand-offs (edit only after the earlier owner has merged)

| File | Owner, then the later editor and exactly what it adds |
|---|---|
| `src/api/services/training_manager.py` | L-jobs → L-settings (deletes `run_while_idle`, after switching its caller and its fake) → L-sources (the `JOB_TYPES["sources"]` row) → L-build (the `JOB_TYPES["build"]` row) |
| `tests/unit/test_provenance_pins.py` | L-jobs (job record and progress reads) → L-sources (receipt read, parser `read_once`) → L-build (sites moved from scripts into `src`, `workspace_check` from the probe) |
| `src/api/main.py` | L-jobs → L-intake-eval (the `uploads` router in the `:1440-1453` block, two lines). `_apply_saved_settings` (`:1223-1240`) needs no edit: `ApplyOutcome` keeps its fields (§2.1); and, added 2026-11-29 by L-intake-eval (phase B review, B-R3), which found it: `http_exception_handler` passes the `headers` an `HTTPException` carries (it dropped them, so D8's 403 could not close its connection), one argument |
| `tests/unit/test_backend_control.py` | L-jobs only. Its `:615-641` assertions stay valid, because `ApplyOutcome` and `pending_reason` keep their shapes |
| `src/utils/settings_store.py`, `src/api/services/data_locations.py` | L-settings → L-intake-eval (`"uploads"` in `APPLY_GATES` for `sources_dir` and `registry`, and its busy answer from `uploads.open_upload_reason`: two lines) |
| `src/webui/components/data_locations.py`, `tests/unit/test_webui_data_locations.py` | L-settings → L-intake-eval (`HOLDS` words for the registry and the import folder, "appears in Datasets › Evaluation data", and their pins at `:663-700`) → L-gui (the `sources_dir` Holds entry and its pin) |
| `src/ontology/loader.py` | L-sources (`download_first`, URL words, refusal words) → L-build (`settings=`, `fetch_ontology`) |
| `src/ontology/download.py` | L-sources; it imports `ALLOWED_SCHEMES` from L-settings' `kg_sources` after that lane merged |
| `src/utils/file_modes.py` | L-sources (`place_new` made public) → L-build (`publish_directory`) |
| `tests/fixtures/sources/` | L-sources → L-build (a resize, only if its allocation test needs one) |
| `src/api/operator_access.py` | L-settings (env tuple) → L-intake-eval (docstring route list `:10-17`; and, added 2026-11-29 by L-intake-eval (phase B review, B-R3), which found it: `require_operator_access`'s 403 carries `connection: close`, one argument and its docstring sentence) |
| `src/webui/components/datasets_page.py`, `shell.py`, `renderers.py`, `app.py`, `test_webui_datasets.py`, `test_webui_shell.py`, `test_operator_access.py` | L-intake-eval → L-gui |
| `scripts/probe_deployment.py` | L-build (imports, phase F; and, added 2026-11-29 by L-settings, which found it, `SHEPHERD_SOURCES_DIR` in `_M5_SETTINGS`: the probe's M5 isolation holds back and restores every deployment setting, and `test_probe_m5_acceptance.py::test_the_m5_settings_cover_every_deployment_setting` fails until it names L-settings' new one; and, added 2026-11-29 by L-intake-eval (phase B), which found it, one row in `OPERATOR_ROUTES`, `("POST", "/api/v1/uploads/{kind}", 400)`: the probe asks every route D8 gates, and `test_probe_m5_acceptance.py::test_every_gated_api_route_is_d8_s_and_found` fails until the list names the receiver; allowed, it refuses the probe's kind before it reads the body, so nothing is written) → L-integration (T08 checks) |
| `tests/unit/test_probe_download_phase.py` | L-sources → L-build (only the import of the moved `select_and_load`). 2026-11-29, L-build: also its one call of the renamed `OntologyLoader.fetch_ontology` (was `_fetch_ontology`, `:202`); nothing else |
| `src/webui/components/training_console.py` | L-jobs (`confirm_stop` only); no one else this round |
| `tests/unit/test_training_page.py`, `tests/unit/test_training_console_resume.py`, `tests/unit/test_webui_finetune_page.py` | Added 2026-11-29 by L-jobs, which found them: their `stop_training` stand-ins take the `job_id` that `confirm_stop` now passes (§5.1). Nothing else in them changes |
| `tests/unit/test_job_slots.py` | Added 2026-11-29 by L-settings, which found it: once `run_while_idle` is deleted (§5.2's hand-off), the one test that called it asks the same answers of `run_with_slots` (closed slots, an unknown resource). Nothing else in it changes |
| `tests/unit/test_webui_runtime_settings.py` | Added 2026-11-29 by L-settings, which found it: its Display test at 1850 × 960 held every Settings panel's body to no scroll. Data locations' fifth row (Source files folder, §2.1) runs that body past the window, so it now accepts that body scrolling with the shared scroll cue, SW-LK1's done-when, as `test_webui_data_locations.py` checks it. Runtime settings, Display and the page still may not scroll. Nothing else in it changes |
| `src/kg/disease_allocation.py` | Added 2026-11-29 by L-build, which found it: the fraction rule of `allocate_diseases` (`:334-340`) becomes `validate_val_fraction`, called by `allocate_diseases` and by the build's phase-one check (§2.8 step 1), so the check before reading anything is the allocator's own rule, not a copy. Words and behaviour unchanged; nothing else in it changes |
| `tests/unit/test_generated_versions.py`, `tests/unit/test_kg_edge_versions.py`, `tests/unit/test_webui_renderers.py`, `tests/unit/test_webui_help.py` | Added 2026-11-29 by L-intake-eval (phase A): no lane listed them. L-intake-eval only, for the lines that pinned Test's retired import pieces (`kg_edges_empty_html`, `import_reason_html`, N01) and, in `test_webui_help.py`, the Test texts' count and the visible-note list that the moved import texts now meet in Datasets › Evaluation data; nothing else in them changes |
| `tests/unit/test_webui_renderers.py` (sources pins) | Added 2026-11-29 by L-gui (stage G2): `renderers.sources_html` draws each release as one fact of a chain (`chain_html`), so its two pins in `test_a_workspaces_sources_counts_and_build_time_read_one_way_wherever_shown` read the fact's markup. Nothing else in it changes |
| `tests/unit/test_acquire_sources.py` | Added 2026-11-29 by L-intake-eval (phase B), which found it: L-sources → L-intake-eval for its `sent` fixture only, which stood in for the receiver until it merged and now sends the file through the real one (`tests/fixtures/uploads.py`); its tests take the upload id from the sent file's name. Nothing else in it changes |
| `src/utils/deployment_view.py` | Added 2026-11-29 by L-intake-eval (phase B), which found it: L-settings → L-intake-eval for one phrase, the import folder's purpose, which named the retired Test › Import drawer; it names Datasets › Evaluation data. Nothing else in it changes |
| `src/webui/style.py` | Added 2026-11-29 by L-intake-eval (phase A fix stage): no lane listed it. L-intake-eval only, for one rule: R-ALIGN's "a field's note follows its control" in `SHELL_CSS` (the box holding label, note and control drawn as a table, the note its caption), which gives that box its own height, so a select's note is never cut by its field (Gradio sets a select's box to `height: 100%`). The Datasets-only copy of the rule in `datasets_page.PAGE_CSS` goes with it; nothing else in `style.py` changes |

| `src/webui/components/file_intake.py`, `src/webui/components/evaluation_import.py` | Added 2026-11-29 by L-gui (stage G4), which needs them: L-intake-eval (merged and closed) → L-gui for two things only. (1) The step that takes the control's answer (`sent_id`, `uploads.resolve_upload`, the held file replaced and removed, a refused answer leaving none), which Evaluation data's `_on_sent` did inline, moved into `file_intake` (`take_sent`, `discard`, `Taken`) so Sources' Add a file calls the same one; `evaluation_import._on_sent` and `_discard` call it, their behaviour unchanged. (2) The control's script draws its line (`lead`) as the shared reason line (`shep-reason`): found by G4's walk of the sending state, Choose a file…, which the control dims while a file is sent, had no shared reason beside it (R-WHY). Nothing else in them changes |
| `src/webui/components/file_intake.py`, `src/webui/components/evaluation_import.py` (fix stage) | Added 2026-11-29 by L-gui (fix stage), whose reviews found them: L-intake-eval (merged and closed) → L-gui for two things only. (1) `evaluation_import`: the form's two panels are written by one step in the Datasets selection group with the view switch as an input (`_panels`, `EvaluationHost.view`, `VIEW`), after Import version…, Close and the read after an Import, which no longer write them; an answer that came after another view was chosen showed the form or the details in that view (F1). (2) `file_intake`: the control's layout, Choose a file… with only its reason's place beside it (`FileIntake.why`) and the view on the line under it, and Cancel sending drawn as Gradio's secondary button (D1, D8, D9). Nothing else in them changes |

*2026-11-30, the T08 fix stage (`wt/fix8` from `3175bff`, merged in `44b0251`; §5.7's dated line):* every lane
below had merged and closed; a file no lane listed says so. Each row names the file's owner, then the fix stage, its
commits and exactly what it adds; nothing else in the file changes. A22's findings F1–F10 are `25d54f0`; DS-9/D3 is
`2605b12`; A20's findings on the round's path are `eae9f29`; the two follow-ups the A20 rerun showed and the probe
test's stale words are `13df589`; `60dd3a5` changes two tests only.

| File | Owner, then the T08 fix stage and exactly what it adds |
|---|---|
| `scripts/acquire_sources.py` | L-sources → T08 (`25d54f0`): `_plain_name` asks `file_modes.plain_name_problem` and adds its reason to the usage error (F2); the unused module logger removed (F8) |
| `scripts/build_knowledge_graph.py` | L-build → T08 (`25d54f0`, `2605b12`): `--expect-sha256` checks a role against `kg_sources.SOURCE_ROLES`, its `_ROLES` copy removed (F3); `FLAGS`, each number's flag, given as the request's `names` by hand (none for a job's child), and a refusal's `fields` written to the child's progress (`progress.refused`); the docstring |
| `src/api/services/training_manager.py` | L-jobs (→ L-settings, L-sources, L-build) → T08 (`25d54f0`): `_active` removed (F7); the module docstring's "Called by" names the data jobs' services and Datasets' views (F9) |
| `src/api/services/uploads.py` | L-intake-eval → T08 (`25d54f0`): `_name_problem` words `file_modes.plain_name_problem`'s reason (F2); its words unchanged |
| `src/api/services/workspace_builds.py` | L-build → T08 (`25d54f0`, `2605b12`): role names from `kg_sources.ROLE_NAMES`, its `_ROLE_NAMES` copy removed (F10); `check_build_form` and `start_build` take `names=` and give them to the request |
| `src/config/kg_sources.py` | L-settings → T08 (`25d54f0`): `ONTOLOGY_ROLES`, `ANNOTATION_ROLES` (`SOURCE_ROLES` their sum) and `ROLE_NAMES` (F3, F10); `strip_credentials`, moved here from `pyg_native_check`, which `_named` uses (F4); `check_fetchable`, which `check_source_url` uses (F5); the module docstring |
| `src/data_sources/hpo_annotations.py` | L-sources → T08 (`25d54f0`, `eae9f29`): its annotation roles are `kg_sources.ANNOTATION_ROLES` (F3); `scan` does not count the role's header line (A20's F6) |
| `src/evaluation/cohort_registry.py` | L-intake-eval → T08 (`eae9f29`): `ImportPlan.task_fixture_state`, which `_workspace_task_fixture` returns beside its note (A20's F5) |
| `src/kg/acquire.py` | L-sources → T08 (`25d54f0`, `eae9f29`, `13df589`): the roles and `strip_credentials` from `kg_sources` (`ONTOLOGY_ROLES` out of `__all__`), its refusals' sizes by `file_modes.size_words`, `_size_words` removed (F1, F3, F4); the `refused_by_policy` words (A20's F1), shortened to stand whole in Sources' lead |
| `src/kg/disease_allocation.py` | L-build (its row above) → T08 (`2605b12`, `13df589`): `validate_allocation_seed` and `validate_val_fraction` take `name=`; the fraction's `train_only_allocation` hint only for the name `val_fraction`; the words for their own names unchanged |
| `src/kg/graph.py` | no lane listed it → T08 (`2605b12`): `validate_feature_dim` takes `name=`; its words for `feature_dim` unchanged |
| `src/kg/sample_generator.py` | no lane listed it → T08 (`2605b12`): `validate_sample_budgets` takes `names=`; its words for its own names unchanged |
| `src/kg/workspace.py` | no lane listed it → T08 (`2605b12`): `WorkspaceRefusal.fields`; `require_budget_coverage`'s words ("<name> is N, which cannot cover the M diseases allocated to training. …", was "<name>=N cannot cover M allocated diseases; …") and the budget its refusal is about |
| `src/kg/workspace_build.py` | L-build → T08 (`25d54f0`, `2605b12`): the roles from `kg_sources`, out of `__all__` (F3); `BuildRefused` refuses a reason outside `REFUSAL_REASONS` (F6) and carries `fields`; `NUMBER_FIELDS`, `field_words`, `WorkspaceBuildRequest.names` (replacing `train_label` and `val_label`) and `check_values(…, names)` |
| `src/ontology/download.py` | L-sources → T08 (`25d54f0`): `check_destination` reads an address by `kg_sources.check_fetchable`, its own split, port, scheme and character checks and `_UNSENDABLE` removed (F5); `strip_credentials` from `kg_sources` (F4) |
| `src/utils/file_modes.py` | L-sources → L-build → T08 (`25d54f0`): `plain_name_problem` (F2), `size_words` and `SIZE_UNITS` (F1) |
| `src/utils/job_progress.py` | L-jobs → T08 (`2605b12`): `JobProgress.refused` and the progress file's optional `refused` key |
| `src/utils/pyg_native_check.py` | no lane listed it → T08 (`25d54f0`): `strip_credentials` moved to `kg_sources` and re-exported here (F4) |
| `src/webui/components/build_form.py` | L-gui → T08 (`2605b12`): `NUMBER_NAMES`, given to `check_build_form` and `start_build`; the samples' note says the rule's words, which name the field; a failed build's numbers named from its progress (`_refused_reason`, used by `ended_html`) |
| `src/webui/components/datasets_page.py` | L-intake-eval → L-gui → T08 (`eae9f29`): `read_datasets` reads `task_readiness` for a trainable workspace; `tasks_html` and `TASKS_TITLE`, the details' Fine-tune tasks row (A20's F4, the mockup W3) |
| `src/webui/components/evaluation_import.py` | L-intake-eval → L-gui (its two rows above) → T08 (`25d54f0`, `eae9f29`): the unused module logger removed (F8); the generated preview's disease count and its fixture state in Fine-tune's words (`preview_summary`'s `fixture_state`, `_fixture_words`) (A20's F5) |
| `src/webui/components/finetune_page.py` | no lane listed it → T08 (`eae9f29`): `tasks_note_html` says the tasks not ready through `renderers.tasks_not_ready_words`, the words Workspaces' details say too |
| `src/webui/components/renderers.py` | L-intake-eval → L-gui → T08 (`25d54f0`, `eae9f29`): `size_words` and `SIZE_UNITS` imported from `file_modes`, `ANNOTATION_ROLES` from `kg_sources`, and `SOURCE_ROLE_NAMES` is `kg_sources.ROLE_NAMES` (F1, F3, F10); `tasks_readiness_words` and `tasks_not_ready_words` (A20's F4) |
| `tests/fixtures/datasets_states.py` | L-gui → T08 (`2605b12`): the failed build's long error in the new words, and its child's `refused` (`LONG_BUILD_REFUSED`) |
| `tests/integration/test_workspace_build_job.py` | L-build → T08 (`2605b12`, `13df589`): A14's test names each field by surface (the service's field, the page's label, the CLI's flag) and finds no library hint; the coverage test reads the child's `refused` |
| `tests/unit/test_acquire_sources.py` | L-sources → L-intake-eval (its row above) → T08 (`25d54f0`, `eae9f29`, `13df589`): a limit said by the one size rule; the policy words, whole within 140 characters; the receipts' rows (24 and 21) |
| `tests/unit/test_annotation_format.py` | L-sources → T08 (`eae9f29`): the scan's rows without the header line |
| `tests/unit/test_data_pipeline.py` | L-build → T08 (`2605b12`): a run by hand names the budgets by their flags; a stand-in takes `names=` |
| `tests/unit/test_evaluation_import.py` | L-intake-eval → T08 (`eae9f29`): the generated preview's words |
| `tests/unit/test_file_modes.py` | no lane listed it → T08 (`25d54f0`): one plain-name rule for the receiver and the CLI |
| `tests/unit/test_job_slots.py` | L-jobs → L-settings (its row above) → T08 (`25d54f0`): the GPU slot has no second name (`_active`) |
| `tests/unit/test_ontology_download_policy.py` | L-sources → T08 (`25d54f0`): a hop the parser cannot read, refused by the one URL rule |
| `tests/unit/test_probe_m5_acceptance.py` | no lane listed it → T08 (`13df589`): the gated-routes test's docstring, and `GUARD` read from the guard's own words (BACKLOG 82 (a)) |
| `tests/unit/test_pyg_install_identity.py` | no lane listed it → T08 (`25d54f0`): the standard-library-only test allows `src.config.kg_sources` and checks that it is standard library only too |
| `tests/unit/test_source_settings.py` | L-settings → T08 (`25d54f0`): one definition of the roles and of the credential rule, not two copies held equal; one line that still said an empty source files folder shows no Holds line, from before L-gui's Holds entry |
| `tests/unit/test_webui_datasets.py` | L-intake-eval → L-gui → T08 (`2605b12`, `eae9f29`, `60dd3a5`): the field words by label, the failed build's lead, the Fine-tune tasks row, stand-ins that take `names=`; the `srcclose` race releases Close after the switch is asked, since Close and the switch share one concurrency group |
| `tests/unit/test_webui_sources.py` | L-gui → T08 (`60dd3a5`): the slow-download test's job ends today (UTC), not on a date pinned to 2026-11-29 |
| `tests/unit/test_workspace_producer.py` | L-build → T08 (`2605b12`): the coverage and fraction refusals' new words (the CLI's flags) |
| `tests/unit/test_workspace_publish.py` | L-build → T08 (`25d54f0`): a refusal reason is one of `REFUSAL_REASONS` |

A file no lane lists is edited by nobody this round. A lane that finds it must change one adds a row here first.

*Found 2026-11-29 by L-settings:* the deployment guides (`deployment-guide.en.md`, `deployment-guide.md`;
L-integration's, §5.7) must name `SHEPHERD_SOURCES_DIR` in a Ref line, since
`test_server_settings.py::test_both_guides_document_every_setting` requires every deployment setting there.

---

## 6. Risks and open questions

**For the owner.** None of these blocks the build. Each default is stated and taken until the owner says otherwise.

1. **A content-record choice.** Should `kg.provenance.json` record phenotype.hpoa's declared version
   (`#version:`)? The default is **no**: the build keeps writing `null` for the annotation roles, as today, and the
   UI shows the receipt's declared version, joined by digest. Recording it would change the record bytes, and so the
   dataset fingerprint, of new builds against older builds of the same files.
2. **Private mirrors and credentials.** The official PURLs need none. A private-network mirror stays admissible only
   through `ontology.allowed_hosts` in the deployment configuration. The GUI says the address is refused and names
   no YAML step. A source URL with a user name, password, query or fragment is refused where it enters (§2.1,
   `check_source_url`), so nothing stores, passes or logs credentials. If the hospital needs an authenticated or
   internal source, that is the owner's decision, for a later round.
   *2026-12-01, decided by the owner (BACKLOG 83):* no GUI control admits a private or loopback host; only
   `ontology.allowed_hosts` does, as above. Change source…'s Save stores any address and warns, beside Save and on the
   role's row, of one the destination policy will refuse, judged by the download's own rule with no lookup
   (`download.judge_destination`, `data_locations.judge_source_urls`); a name is judged when it is fetched.
3. **The supplied case file limit** (64 MB) is sized for this round's synthetic cohorts. Institutional files are a
   later data-validation round. *2026-12-02: the limit was the browser receiver's and was retired with it, so a case
   file from the import folder has no size limit now, and `prepare_import` reads it whole into memory. Open again, for
   the owner or a later round.*

**Real risks, decided here:**

4. **renameat2 on the deployment filesystem.** On NFS-like filesystems the fallback has a visible empty-directory
   window, and a crash in that window leaves an empty directory that lists as "not a workspace". T08 records the GB10
   filesystem type.
   *2026-11-30 (T08, review R1):* where it is recorded. The acceptance sheet's part B step 6
   ([`ACCEPTANCE_SHEET.md`](ACCEPTANCE_SHEET.md)) records the shared workspaces root's filesystem type on the GB10,
   read-only (`findmnt -no FSTYPE -T <root>`), into the run's `environment.md`: that root is where real builds
   publish, beside their target. The probe's K3 `publish` fact (`_publish_filesystem`) records the filesystem that
   holds the probe's `--work-dir` and whether it answers the no-replace rename, never judged; it is the root's only
   when the work directory is on the same filesystem (`../ops-wiring-and-ui-ux/GB10_ACCEPTANCE.md`, its 2026-11-30
   paragraph). Neither has run on the GB10 yet.
5. **Parse time and memory.** Verification parses MONDO with pronto (53 MB OBO; 255 MB OWL if the OBO fails), and
   the build parses it again. That is correct: the build must read what it records. It costs about one minute on the
   container, and the measured times go into the evidence. There is no shared cache of parsed ontologies. Because
   uploads only stage (§2.3), this minute is spent once per Get, not once per file sent.
6. **Graph edges import inside a request** (G9) on a real-size graph may hold a Gradio worker for minutes. The lane
   measures it. Moving it into the data slot is a follow-up unless the measurement is unacceptable.
7. **CLI behaviour change.** `--workspace` on an existing directory, and `setup_demo` over an existing `demo`, are
   now refused. Automation that rebuilt in place breaks loudly, not silently. The guides say so, and the tests and
   probe sites that re-run into one root use fresh roots.
8. *Retired 2026-12-02 with the browser upload.* **A browser upload ends with the page.** A refresh during an upload cancels it, with nothing left behind. A sent
   file waits on the server for the next Get, for up to 24 h.
9. **The just-submitted and publishing windows** are covered by record-before-spawn, parent checks before every
   publish, publish as the commit point, and the `published` stage. A data job's child that is still running after
   an abrupt service death exits at its next check (tested with a really orphaned child, §5.1, §5.4). A long single
   parse delays that, but never past a publish.
10. **No suggested sample counts this round.** The minimums are data-dependent and known only after allocation, so
    they come back in the shared refusal, and the form keeps its values for the retry. A "Suggest counts" action
    driven by the same allocation is a follow-up candidate, not a promise.
11. **The official-source smoke depends on this container's network.** The live HEAD checks passed today. A full
    download may still be refused by the proxy, in which case A21 is recorded as blocked with its error.
12. **The other A/B slot shares the workspaces root** (C10). Until both slots carry this code, that slot's
    `build_knowledge_graph.py --workspace` and `setup_demo.py` still rebuild a checkpoint-free workspace in place
    (C13), outside the no-overwrite guarantee (§2.8). T08 and the H sheet say not to run them on the shared root
    during this round's acceptance. Nothing else of the old slot is affected: it ignores and keeps the new settings
    keys (`deployment_settings.py:281-298`, `:382-392`).
13. **Ops-wiring may move under this round** (§5.0). It is merged once, at integration, and the affected checks are
    run again.

*2026-11-29, at integration (the merged lanes and the official-source run, A21, at `d73926d`; its evidence is kept
outside the repository, in the round's scratch `a21/evidence/`, for the delivery package):*

- Item 1, as the default: the A21 build's `kg.provenance.json` records `declared_version: null` for both annotation
  roles (the contract as at `f5f7f28`), and the receipts carry what the files declare (phenotype.hpoa `2026-09-02`;
  genes_to_phenotype.txt none). The four digests in the record equal the store's.
- Item 5, measured on this container: `acquire_sources.py` with all four roles `default` took 15 s (the four
  downloads and both ontology parses); the build from those four files, 10,000 / 2,500 samples at fraction 0.2,
  seed 42, took 58 s with a peak resident memory of 3,050,008 KiB (about 3.1 GB), and wrote a 262 MB workspace
  (`kg.json` 211 MB): 57,279 nodes (32,137 disease, 19,894 phenotype, 5,248 gene) and 619,826 edges. The GB10 is not
  measured.
- Item 10, measured: the demo's budget does not cover a real graph. The same build with `--num-train 200
  --num-val 50` was refused before its publish, nothing written: "--num-train=200 cannot cover 8442 allocated
  diseases; every allocated disease must receive at least one sample. Nothing was written." (8,442 training and
  2,111 validation diseases allocated of 10,553 eligible at fraction 0.2). "Suggest counts" stays a follow-up
  candidate (BACKLOG 76).
- Item 11: the full download was not refused. A21 passed on this container's network (2026-11-29, 13:04-13:07 UTC).

14. **A cancel during a batch's last publish reads "cancelled"** although every file was kept with its receipt (§2.6,
    dated line). No data is lost; the job's words understate what was kept. Closing it needs `src/utils/interrupts.py`,
    which no lane owns this round. Recorded, not closed (2026-11-29).
15. **pronto's encoding warning on HPO `2026-09-01` is a false alarm** (found by A21, 2026-11-29; older than this
    round; recorded that day as a mis-decoding, which the round's documentation check refuted). `OntologyLoader.load`
    hands the file to pronto, which guesses its encoding: the release's `hp.obo` has 22 non-ASCII bytes in 10.9 MB,
    and pronto warns "assuming ISO-8859-1 (73% confidence)" (MONDO: utf-8). The names are not mis-decoded: the
    recoding wrapper pronto adds (`codecs.EncodedFile` inside a `BufferedReader`) recodes only an unsized read, and
    fastobo reads in sized blocks, so it gets the bytes unchanged and reads them as UTF-8; A21's graph holds
    `HP:5200418` as "Folie à deux". Nothing to decide and nothing changed (BACKLOG 75, closed 2026-11-29).

*2026-11-29, at integration (L-intake-eval at `81bce93`, L-gui at `3175bff`):*

- Item 6: measured on the demo workspace only (a preview 0.54 s, its import 0.05 s); the largest workspace this round built (A21's, 619,826 edges)
  is not measured. Moving the import into the data slot stays the follow-up if that time is not acceptable (BACKLOG
  81 (a)).
- Item 8, as built: besides a refresh, changing the Datasets view, opening Change source… or another page during a
  send unmounts the panels drawing it; the send goes on and its file is taken, but its line is not drawn again
  (BACKLOG 79 (a)). "For up to 24 h" does not hold as built: nothing removes a sent file on a timer. `sweep_uploads`
  has one caller, the receiver's `_create`, on the folder a file is being sent into (§2.3 says so: "a sweep runs at
  each upload, on the root it receives into"), so a sent file nobody uses stays in its folder's `.incoming/` until the
  next file is sent into that same folder after it is a day old, whose sweep removes it; with no later send it stays,
  and after a restart the service no longer knows its id, so only that sweep can remove it. For a case file that is
  patient-level data left in the registry (BACKLOG 79 (e)).

Evidence files referenced (T00's scratch evidence, not in the repository; carried in the round's delivery package
under `evidence/t00/`):

- `probe/rn_probe.py`
  (renameat2: EEXIST onto an empty directory; 1 of 50 concurrent publishers wins)
- `probe/dep_order.py`
  (dependency order versus the body)
- `repro/test_repro_19_13.py`
  (the annotation digest gap at `f5f7f28`)
