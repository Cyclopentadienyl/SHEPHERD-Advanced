# KG K00 — the current-state inventory

**2026-12-19. Read-only inventory, done on the branch `wt/k00` from `768e217f`.** The owner authorised K00 on
2026-12-19 as a read-only inventory. No product code changed: `git diff --stat 768e217f -- src scripts configs` is
empty. The branch adds this document, BACKLOG 121 and four test-only historical-load regressions with their fixture
(§5). Not reviewed externally.

## 0. Purpose and scope

| | |
|---|---|
| What K00 asks | The KG plan's checklist row K00: compare the actual versions with the old blueprints, and list the shared entry points and the old-format consumers. Its acceptance is a state table and historical-load regressions. Codex's R8 review (2026-12-19), next-round item 1: take the KG plan as the main draft. List the differences between the versions and the old blueprints, the shared entry points from Sources to the build and the workspace, the old-format consumers, and the historical-load regressions with why the rest is unverified. Mark the interfaces K01–K03 can reuse. No whole-graph replacement and no training |
| Versions compared | `4f634d2`, `232fa6be` and `768e217f`, and the three R8 branches (§1) |
| Not done | No whole-graph replacement, training, download or real data. The `2026-12-09-preflight` snapshot's numbers (264,180 pairs, 2,177 unmapped rows and so on) are the KG plan's; they were not measured again. The GB10, the A/B slots and the real checkpoints were not read. The defects in §7 are recorded, not fixed |
| How it was checked | Two readers inventoried the code at `768e217f`. The writer then checked every entry point, consumer, version difference and K01–K03 interface below against the code, and corrected the readers where they were wrong. File:line references are at `768e217f` unless another commit is named |
| Blueprints | The owner's KG plan package of 2026-12-17, which is not in the repository: the plan `01_PLAN_zh.md` (**PLAN**), the 12-16 KG and simulation plan `evidence/KG/02_kg_and_simulation_zh.md` (**KG16**), the PrimeKG notes `evidence/PrimeKG/PrimeKG_zh.md` (**PKG**) and the 12-17 local findings `evidence/local/REPORT_zh.md` (**LOC**). Each is cited as name:line. Also the repository's own design documents: `datasets-pipeline/README.md` and `INTERFACE_SPEC.md`, `docs/ARCHITECTURE.md`, `docs/CONFIG_AUTHORITY.md`, `PLAN_PROVENANCE_CONTRACT.md`, `PLAN_ONTOLOGY_PROVENANCE.md` and `packages/SPEC.md` |

## 1. Versions

| Commit | Date | What it is | Relation (git) |
|---|---|---|---|
| `4f634d2` | 2026-12-09 | Tip of `claude/datasets-pipeline`. The GB10 graph and Base were built at it (PLAN:10, LOC:4). The GB10 workspace's build record would show this; it was not read | ancestor of `232fa6be` |
| `232fa6be` | 2026-12-16 | The version on trial; the Disease fine-tune ran on it | 95 commits after `4f634d2` |
| `768e217f` | 2026-12-17 | Base of the R8 branches and of this one | 9 commits after `232fa6be`; in `src`, `scripts` and `configs` only `training_manager.py` and `training_console.py` change |
| R8 branches | 2026-12-18 | `s7-epoch-status` `15176dfd` (8 commits), `d-evidence` `945d0d0a` (13), `ui-a-relations` `f685a7c5` (3); each has merge-base `768e217f` | They touch no Sources, acquisition, store, build, workspace, dataset, synthesis, allocation, annotation or package file (`git diff --name-only 768e217f <branch>`). S7 changes `_spawn_locked`'s start-failure words, which data jobs share (`training_manager.py:1784`). d-evidence adds a reader of the graph's edge meanings, which K03 must keep (§6.3) |

**By area.** Changes from `4f634d2` to `232fa6be` are `git diff --numstat` (+added/−removed). From `232fa6be` to
`768e217f` nothing below changes.

| Area | Files | `4f634d2` → `232fa6be` |
|---|---|---|
| Graph content | `kg/builder.py`, `graph.py`, `graph_view.py`, `provenance.py`, `artifacts.py`, `workspace.py`, `package_format.py`, `data_loader.py`; `data_sources/hpo_annotations.py`; `config/kg_sources.py`; `ontology/settings.py` | **none** |
| Synthesis, allocation, training core | `kg/sample_generator.py`, `kg/disease_allocation.py`, `src/training`, `src/models`; `scripts/derive_task_fixture.py` | **none** |
| Data locations (DLU, 12-09) | `config/server_settings.py` +436/−20 (`command_folder` :1547, `KEPT_APART` :1128, `command_folders_apart` :1600, `write_apart` :1783); `configs/deployment.yaml` +4/−2 (drops `workspaces_root`/`default_workspace` under the repository's `data/`); `config/training_fields.py` +4/−2 (`data_dir` default `""`) | changed |
| Acquisition and store | `kg/acquire.py` +21/−1 and `kg/source_store.py` +27/−1 (the S5 write rule only: acquire.py:537-550, source_store.py:551-570); `scripts/acquire_sources.py` +87/−5 (`--sources-dir` optional); `api/services/source_acquisition.py` +24/−3; `ontology/loader.py` +12/−3 (cache made only for a download) | changed: where it writes and where folders come from. What is fetched, checked and recorded is the same: `RECEIPT_FORMAT`, `METHODS` and the receipt fields (source_store.py:133-158) |
| Build and workspace | `kg/workspace_build.py` +48/−11 (`_kept_apart` :673-686, write rule in `write_and_publish` :744); `api/services/workspace_builds.py` +46/−6 (`name_problem`, `new_workspace_target` :110-139); `scripts/build_knowledge_graph.py` +188/−46 (`--source ROLE=SHA256` :329-372, `--workspace NAME`, no default `--external-dir`); `kg/task_fixture.py` +15/−1; `scripts/setup_demo.py` +11 | changed: `_build_into` (:826-971) is the same, so the same files give the same graph |
| Packages and registry | `evaluation/package_transfer.py` +102/−5, `package_results.py` +19/−1, `cohort_registry.py` +43/−1, `registration.py` +29/−1; `api/services/packages.py` +115/−9 (CX4f); the export, import and cohort CLIs | changed: the write rule, folders and CX4f; `shepherd-package/1` and its keys are the same |
| WebUI | `sources_view.py` +21/−14, `build_form.py` +47/−28, `datasets_page.py` +214/−81, `datasets_packages.py` +56/−39 | changed: layout and words. `ready_files`, `pick_choices` and `fresh_values` are the same (build_form.py:282-311) |
| Training entry | `scripts/train_model.py` +75/−5 (`--workspace NAME`, write rule before the lock); `training_manager.py` +128/−87 | changed |

No format, schema or version constant changed between `4f634d2` and `768e217f`. The job record's
`"shepherd-job-record/1"` moved from `training_manager.py` to `job_progress.py:129` with the same value. The same four
files therefore give the same artefacts at all three commits. Checked on synthetic data: the sources fixture built at
`4f634d2` and at `768e217f` gives byte-identical bound files (dataset fingerprint `fc3af7adba2b…`); only
`workspace_build.json`'s `built_at` differs (§5.2).

**PLAN:10's sentence holds, but it is incomplete.** It is right that the synthesiser, the disease allocation, the
HPO annotation parser and the training core (`src/training`, `src/models`) are unchanged, and that the build
service, workspace creation and the Sources and Build forms changed. It leaves out:

1. the graph content code is unchanged too (first row above);
2. acquisition, the store's write rule, packages, the registry's writers, the Data locations settings and the
   `build_knowledge_graph`, `train_model`, `import_cohort` and `setup_demo` commands also changed;
3. every change in these areas is one of four kinds: the shared data locations (DLU, with checkpoint B's folder
   fixes), the S5 write rule, WebUI layout and words, and CX4f (`git log 4f634d2..232fa6be` on these files);
4. "the training core" is unchanged, but `train_model.py` and the job runner did change.

## 2. Blueprint against code

Verdicts: **as specified**, **differs** (how), **not built**, or **cannot tell** (why).

| # | Blueprint | Code at `768e217f` | Verdict |
|---|---|---|---|
| S1 | KG16:74: with several verified files, choose by version and fingerprint; one is preselected | Ready files newest first, labelled by declared version and a 12-hex digest; preselected only when there is exactly one (build_form.py:282-311) | As specified |
| S2 | KG16:76, PLAN:30: a version choice in Sources (latest, named release, saved, local), and a preview before Get | A display-only Version column (sources_view.py:15-17, 588-621, 900). The choices are configured, url, server_file and adopted (source_acquisition.py:73). Nothing is shown before Get | Not built |
| S3 | KG16:76, PLAN:30: resolve "latest" to a named release before fetching; a missing pinned release fails with no fallback | The built-in URLs are unversioned PURLs (ontology/settings.py:117-131). The URL-list rule tries the next URL after any failure (loader.py:127-150). A release tag survives only in a receipt's `resolved` hops, "a locator, not a declared version" (INTERFACE_SPEC.md:784) | Not built; the fallback rule conflicts with it |
| S4 | KG16:78, PLAN:30: MONDO product and version kept apart | The only product notion is obo against owl (source_store.py:145-150). No product field (:251-268) | Not built |
| S5 | KG16:79, PLAN:30: choose the HPO trio together, check it against the declared HPO version, keep an unknown version unknown | Roles are chosen one by one (build_form.py:303-311). The parser reads `#version:` and `#date:` only (hpo_annotations.py:83, 142-158); `#hpo-version:` (tests/fixtures/sources/phenotype.hpoa:4) is never read. An unknown version stays null | Differs: "unknown stays unknown" holds; the trio and the check are not built |
| S6 | PLAN:30: record source, product, release, declared version, time, hash and compatibility | The receipt has role, sha256, size, filename, declared_version, verification, method, locator, resolved, counts, acquired_at and job_id (source_store.py:156-158, 251-268) | Differs: no product, release or compatibility |
| S7 | PLAN:30, KG16:80: identical content stored once; every acquisition kept | Content-addressed, one receipt per acquisition, never rewritten (source_store.py:15-25) | As specified |
| S8 | KG16:80: the same label with different bytes is shown as a difference; old workspaces unchanged | Different bytes get a new directory and the old one is untouched (source_store.py:20-22). No "same version, different bytes" mark | Differs: the mark is not built |
| S9 | KG16:80: a file with only a local fingerprint is marked; no false "latest" claim offline | No upstream checksum. Nothing claims "latest" | Not built (nothing false is claimed) |
| S10 | KG16:80, PLAN:30: "use this workspace's sources"; build again from historical receipts | Provenance names each source by digest (workspace_build.py:902-916), and a new build can name the same digests. Build again refills only the last job's form (build_form.py:314-320) | Differs: no one-step reuse |
| S11 | PLAN:38: the CLI and the UI resolve to the same receipt | `--source` uses `server_lists.resolve_source` (build_knowledge_graph.py:351-355), as the form does (workspace_builds.py:171-175). The CLI still takes files without a receipt: path flags, `--external-dir`, ontology roots, the cache and the loader's own download (build_knowledge_graph.py:397-458; workspace_build.py:442-531) | As specified for `--source`; a second way in remains (§7 item 6) |
| S12 | PLAN:12: Data locations, folders kept apart, one check before writing | server_settings.py:1128, 1547, 1600, 1783; CONFIG_AUTHORITY.md:162-240 (the DLU and write-rule notes) | As specified |
| S13 | KG16:81: download time and path do not change the data identity | Provenance keeps basenames (provenance.py:111-116, 141). `workspace_build.json` is not bound (workspace.py:383). The fingerprint is the manifest's SHA-256 (server_lists.py:600) | As specified |
| M1 | PLAN:32, KG16:88: keep raw namespace and ID, target, version, basis, kind and status per mapping | The maps are plain dicts of the mapped ID (hpo_annotations.py:272-324). The xref qualifier never reaches them (hierarchy.py:207 keeps the ID only; under pronto 2.7.3 its description is `None`). Nodes carry no xrefs | Not built |
| M2 | PLAN:32: unmapped, ambiguous, retired, replaced and many-to-one | Unmapped rows are only counted (:441-444, 478-482). An OMIM or ORPHA ID xref'd by several MONDO terms maps to the last in sorted ID order (:294, 324; hierarchy.py:645-680). Obsolete terms are skipped and `replaced_by` is not followed (:284, 313) | Differs: ambiguity is hidden (§7 item 1) |
| M3 | PLAN:32, KG16:114: no matching by equal numbers or similar names | Exact xref string; the only rewrite is `Orphanet:` → `ORPHA:` (:320-324) | As specified |
| M4 | PLAN:32: unmapped rows grouped by namespace (OMIM 958, ORPHA 923, DECIPHER 296), with row and disease counts | One counter, `rows_skipped_unresolved_disease_id` (:478-482). DECIPHER is unmapped by design (:341). Gene-file rows with an unmapped disease are not counted (:538-549) | Differs |
| M5 | PLAN:34: collision, leading-zero and similar tests | Prefixes are kept, so bare numbers cannot collide. `ORPHA:0558` does not match `Orphanet:558`. No such test found | Not built (tests) |
| M6 | PLAN:35: disjointness after normalisation; equivalence groups | The allocation partitions mapped node indices and asserts disjointness (disease_allocation.py:227-243). No equivalence groups | As specified at node level; groups not built |
| M7 | PKG:24, PLAN:36: xrefs, concept equivalence and annotations kept apart; no merge | Disease and phenotype nodes stay separate (builder.py:119-230); MONDO–HP xrefs are never read | "No merge" as specified; keeping them as data not built |
| R1 | PLAN:42, KG16:50, 87: keep the gene, source-disease and phenotype triple with qualifier, raw frequency, aspect, reference and row | 3 of 12 `phenotype.hpoa` columns are kept (hpo_annotations.py:426-459). Gene–phenotype pairs drop the disease (:527-534) | Not built |
| R2 | PKG:15, PLAN:42: keep NOT rows | Skipped and counted (:433-435); no negative relation | Not built |
| R3 | PLAN:42: raw evidence, model edges and synthesis candidates described apart | One edge set feeds the model view (graph_view.py:11-26) and the candidates (sample_generator.py:607-676) | Not built |
| R4 | PLAN:42, KG16:87: deduplicate edges, keep every piece of evidence | The first row wins (hpo_annotations.py:446-450, 527-534). `Edge.evidence_sources` exists but the annotation path leaves it empty (builder.py:327-342), and kg.json never writes it (graph.py:752-764) | Differs |
| R5 | PLAN:42, KG16:87: a rebuildable index identified by graph, sources and rule version | None. Precedent: the graph view, computed and identified by digest, nothing stored (graph_view.py:34-36) | Not built |
| R6 | KG16:68: 0/n against a missing frequency | Missing and 100 % both give 1.0 (hpo_annotations.py:559-610). `HP:0040285` (Excluded) gives 0.005 (:584). Sampling ignores weights (sample_generator.py:740) | Differs (§7 item 2) |
| R7 | KG16:98, LOC:56: P aspect only; inheritance apart | No aspect filter (:424-459) | Not built |
| G1 | KG16:81: provenance v1 lacks parser and builder versions and parameters; annotations' declared_version empty | `INCOMPLETE_BY_DESIGN` (provenance.py:69-73). The build passes no annotation version (workspace_build.py:912-916), although the parser holds phenotype.hpoa's (hpo_annotations.py:350) | As described (§7 item 3) |
| G2 | KG16:81: record settings, mapping and generation rules, seed, candidate order and hashes | The manifest records generation, allocation, the export recipe and artefact digests (sample_generator.py:549-559; disease_allocation.py:227-243). No mapping or candidate rule. KG build record v2 is planned, not built (PLAN_PROVENANCE_CONTRACT.md:3771-3782) | Differs (partly built) |
| G3 | KG16:30: manifest plus seven artefacts | Eight bound files (package_format.py:438-440) | As specified |
| G4 | PKG:9: build on the existing largest-component view | graph_view.py:11-26 | As specified |
| G5 | PKG:9: each training run records its graph, disease set and mapping rules | Checkpoints record their training input digests (`verify_training_record`, fingerprint.py:402); no mapping rules | Differs |
| G6 | PLAN:21: raw, mapped, component, synthesisable and scored counts with reasons, in one view | The pieces exist apart (parser counters; graph view counts; allocation). BACKLOG 86 (the details give no graph size) is open | Not built |
| P1 | KG16:126: a versioned package contract; the old four roles still read | `/1` matched exactly; `/n` (n > 1) reads "newer" (package_format.py:128-131, 231). The source keys are exact (:217-218) | As specified; a new source fact needs `/2` |
| P2 | KG16:90: only permitted summaries for sources that may not be redistributed | Sources travel all or none, by a tick box; no licence field | Not built |
| P3 | KG16:118, PLAN:88-90: a package round trip rebuilds the same fingerprint | Members are verified at import; nothing is rebuilt and compared | Differs |
| O1 | PLAN:12: never rebuild on read; existing artefacts kept | Readers refuse other schemas rather than migrate (§4) | As specified |
| O2 | KG16:81: old files stay readable; missing facts read "not recorded then" | Receipts with method `upload` still read (source_store.py:133). A file without a receipt reads as of unknown origin. No dual reader exists for a future schema; the ledger's readable set (sidecar.py:150) is the precedent | As specified for today's formats |
| O3 | KG16:118: old node indices are never reinterpreted | Node indices follow sorted term IDs (hierarchy.py:645-680) and samples store them; serving checks the bindings | As specified |
| O4 | PLAN:11: one definition everywhere; snapshot scripts stay independent | The KG plan's checkers stay outside the repository. `audit_generator_fidelity.py` keeps its own phenotype.hpoa reader by design (INTERFACE_SPEC.md:726-728) | Differs; the owner to confirm |

## 3. Shared entry points

The WebUI's handlers call the services in the same process. No HTTP route serves Sources, the build, packages or
registry import: the API only lists workspaces and cohorts, and a workspace's checkpoints and family for the
operator (routes/lists.py:73-109). A service start reads the settings once (`start_from_one_reading`,
training_manager.py:4467; source_acquisition.py:243, workspace_builds.py:238, packages.py:1184, 1822). It then
starts a data job (`TrainingManager.start_data_job`, training_manager.py:2562). The job's kind runs a script
(`JOB_TYPES`, :455-474), and the script reads no settings.

| Step | WebUI | Command line | Service | The shared function | Second ways and duplicate decisions |
|---|---|---|---|---|---|
| Source URLs | Sources › Change source…; Settings › Data locations | none | data_locations.py:128 `save_and_apply`, :145 `save_source_urls` | `load_ontology_settings` (ontology/settings.py:346): settings, then the legacy YAML, then built-in | The legacy YAML layer (`configs/deployment.yaml` `ontology.sources`, `paths.ontology_roots`) is still read when set |
| Acquisition | Sources: Get, Retry, Check, Add a file (sources_view.py:1337) | `acquire_sources.py` (main :234): `ROLE=URL`, `default` or an absolute path | kind `sources`: `source_acquisition.start` :236, `retry` :294, `_plan` :160 | `kg.acquire.acquire` (acquire.py:497) → `verify_source` (:207) → `source_store.publish` (source_store.py:572) | The method is decided twice: in `_plan`, and again from the path in `acquire_sources._method_of` (:136). The CLI takes any absolute path; the WebUI only the import folder (`resolve_intake_file`, server_lists.py:1813) |
| Store read | The Sources table; the build form's choices | `build_knowledge_graph.py --source` (since DLU) | none | `list_store` (source_store.py:462), `resolve_entry` (:497), through `server_lists.list_sources` (:1868) and `resolve_source` (:1892) | none |
| KG build | Workspaces: New workspace…, Build workspace, Build again (build_form.py:832) | `build_knowledge_graph.py` (main :373); `setup_demo.py` (main :549, synthetic) | kind `build`: `workspace_builds.start_build` :224 → `_resolved` :149 → `_start_build` :241 | `build_workspace` (workspace_build.py:688) → `check_request` (:332) → `_build_into` (:826) → `write_workspace` (workspace.py:137) → `verify_workspace` (workspace_check.py:28) → `write_and_publish` (workspace_build.py:744) | (a) The CLI can build from files with no receipt (§7 item 6). The service resolves receipts, then passes path flags with `--expect-sha256` (workspace_builds.py:247-253), not `--source`. (b) The defaults 128, 0.15 and 42 are written twice: `BuildForm` (workspace_builds.py:86-90) and the CLI's argparse (build_knowledge_graph.py:420-484). (c) `setup_demo` is a second producer, sharing the writer and the publish |
| Datasets, splits, synthesis | Build form, Samples | `--generate-samples`; `derive_task_fixture.py` (gene fixture, command line only) | inside the build job | `write_workspace` (workspace.py:241-349) → `build_eligible_disease_profiles` (sample_generator.py:575) → `allocate_diseases` (disease_allocation.py:335) → `generate_training_samples` (sample_generator.py:173) → `build_split_manifest` (:499); `publish_gene_fixture` (task_fixture.py:141) | The audit scripts import the same functions; `audit_generator_fidelity` also has its own phenotype.hpoa reader (O4) |
| Workspace read | Workspaces list and details | `train_model.py --workspace` or `--data-dir` | `GET /api/v1/workspaces` | `read_split_manifest` (artifacts.py:119), `verify_dataset_record` (:521), `read_workspace_build` (:746); the list item `server_lists._workspace_item` (:561); names `resolve_workspace` (:719), `command_workspace` (:740) | none |
| Package export | Workspaces › Export…; Models › Export with its workspace… | `export_package.py` (main :334) | kind `package_export`: `packages.plan_export` :967, `start_export` :1166 | `package_transfer.export_package` (:1070) | Which sources travel is decided twice: `packages._named_sources` (packages.py:644) filters roles and digests, `package_transfer._named_sources` (package_transfer.py:921) does not |
| Package import | Workspaces › Import package… (`preview_import`, packages.py:1574) | `import_package.py` (main :263) | kind `package_import`: `packages.start_import` :1805 | `package_transfer.import_package` (:2268) → `parse_manifest` (package_format.py:1030) → `verify_workspace` → `write_and_publish`; sources re-acquired through `kg.acquire` as `server_file` with a package locator (source_store.py:55-61) | none |
| Registry import | Evaluation data: Preview, Import (evaluation_import.py:820) | `import_cohort.py` (main :456) | none: in process, under `registry_imports.importing` (:64) | `cohort_registry.prepare_version` (:1900) → `commit_import` (:2004) | none |

**Rules every step shares.**

- **Data locations.** The readers are `workspaces_root` (server_settings.py:883), `cohort_registry` (:988),
  `intake_directory` (:1079), `sources_directory` (:1313) and `transfer_directory` (:1390). A command takes its flag,
  else the setting, never a default path (`command_folder`, :1547). It then compares the folders
  (`command_folders_apart`, :1600, `KEPT_APART` :1128).
- **The S5 write rule.** `write_apart` (:1783) is reached through `job_write_apart` (job_progress.py:279) just before
  each writer's first change. The call sites are acquire.py:540-550, source_store.py:567, workspace_build.py:682,
  task_fixture.py:162-163, setup_demo.py:607, package_transfer.py:1093, 1369, 1544-1547 and the registry writers.
- **The operator gate** is checked in the WebUI handlers (`operator_access`, webui/operator_access.py:33) and on the
  operator-only list routes. The services do not check it.

## 4. Old-format consumers

| Artefact | Reader | Accepted | Older or unknown | Covered by |
|---|---|---|---|---|
| Source receipt | `read_receipt` (source_store.py:318) | `shepherd-source-receipt/1` exactly (:357); the 13 fields (:156-158); a known role, method and level (:372-380); extra keys ignored; method `upload` (retired) still read | Not read; its file is listed with why. **Any unreadable receipt makes its whole digest directory unusable**: not buildable, and `resolve` refuses it even beside a readable receipt (:424-459, 514-517) | §5.1; the new 4f634d2 pin |
| Job record (Build again, Retry) | `read_record` (job_progress.py:204); `BuildForm.from_inputs` (workspace_builds.py:93) | `shepherd-job-record/1` exactly | Read as no record; a missing form field takes its default | One form-refill test, current format only |
| `split_manifest.json` | `read_split_manifest` → `require_manifest_schema` (artifacts.py:797) | Schema 3; added sections accepted | Schemas 1 and 2 refused, saying what each lacked and to rebuild; others refused | §5.1; the new pin |
| `workspace_build.json` | `read_workspace_build` (artifacts.py:746) | Schema 1, naming this manifest | "Not recorded", with the reason; never an error | §5.1; the new pin |
| `kg.provenance.json` | `verify_dataset_record` (artifacts.py:521) → `validate_record` (provenance.py:212) | Schema exactly 1 (:253); each source entry exactly the four keys `source_entry` writes (:285); extra top-level keys tolerated; `counters` free-form | "Unverifiable": training, serving and measurement refuse it | §5.1; the new pin |
| `kg.json` and its node order | `read_json` (graph.py:787) → `_from_json_data` (:844); node index = insertion order, from sorted term IDs | Writes `format_version` "1.0" (:768) and never reads it | An unknown node or edge type is refused with the parser's own exception text (:817-823) | The f5f7f28 rebuild pin; the new pin |
| Graph tensors | `read_graph_artifacts` (file_storage.py:214) | No mark; bound by digest | Refused by digest | P0-4 golden |
| Sample files | `read_samples_file` (file_storage.py:285) | No mark; three required fields; extra keys ignored | The retired `causal_genes_listed` refused (:343) | §5.1 |
| Generation and allocation versions | Shown only (renderers.py:3762; import_cohort.py:379; measure_scorer.py:1972) | Any algorithm and whole version | Read without question (§7 item 9) | none |
| Gene fixture | `parse_fixture_record` (task_fixture.py:208) | Schema 1 | Refused | Old rows tested; no schema-mismatch test |
| Package record | `parse_manifest` (package_format.py:1030) → `_read_shape` (:772) | `shepherd-package/1`; exact key sets (:209-226); the file allow-list | `/n` (n > 1) "newer"; anything else, an extra key or an unlisted file refused | §5.1; the new pin |
| Package import records | `read_import_records` (package_format.py:1560) | `/1`, exact keys | Skipped | §5.1 |
| Cohort version (`cohort.json`) | `resolve_version` (cohort_registry.py:2733) | Schemas 1 and 2, by kind | Refused | P0-1, P0-4 goldens |
| Ledger | `read_ledger` (sidecar.py:579) | Schemas 3 and 4 (:150) | 1 and 2 refused with "archive it, re-measure" | §5.1 |
| Imported-result mark | report_store.py:128 | `shepherd-imported-result/1` | "Not one this version reads" | §5.1 |
| Checkpoint record | `verify_training_record` (fingerprint.py:402); `record_version` 2 (models/bundle/record.py:306) | Input digests per role | Missing digests refused ("retrain it") | §5.1 |
| Legacy settings | ontology/settings.py:346 reads `configs/deployment.yaml` `ontology.sources` and `paths.ontology_roots` when set; the CLI's ontology cache defaults to `~/.shepherd/ontologies` (workspace_build.py:502-514) | as set | absence is absence | not examined |

## 5. Historical loads

### 5.1 Tests run

Every run used `python -m pytest --no-cov -p no:cacheprovider` with one process. Reader B ran the first group once,
on a `git archive 768e217f` copy, from 38 selectors: **85 collected, 85 passed** in 13.7 s. The rest ran in this
branch's worktree.

| Consumer | Tests (run by) | Passed |
|---|---|---|
| Source receipts | `test_webui_sources.py::test_a_file_an_older_receipt_says_was_sent_from_the_browser_reads_as_before`; `test_source_store.py::TestListAndResolve` (unreceipted file; unreadable receipt, 2) (B) | 4 |
| `split_manifest.json` | `test_shared_readers.py::…::test_an_old_schema_is_refused`; `test_graph_artifact_binding.py::test_a_pre_migration_manifest_is_refused_with_a_rebuild_instruction`; `test_workspace_producer.py` (schema 2 refused; descriptive field accepted) (B) | 4 |
| `workspace_build.json` | `test_workspace_build_record.py::TestTheReaderSaysNotRecorded`; `test_server_lists.py::…::test_a_workspace_built_before_build_records` (B) | 17 |
| `kg.provenance.json` | `test_kg_provenance.py::…::test_a_malformed_record_is_refused` (B) | 9 |
| Sample files | `test_samples_file_reader.py`, `test_cohort_gene_fields.py` (4), `test_verifiers_from_reads.py`, `test_task_fixture.py` (B) | 7 |
| Package record and import records | `test_package_format.py` (format compared exactly, newer, format string, unreadable import record) (B) | 19 |
| Ledger | `test_evaluation_sidecar.py` (3), `test_loaded_model_evaluations_api.py` (2), `test_registration.py` (1) (B) | 6 |
| Golden corpora | `test_golden_p0_1_kept_reports.py` (3), `test_golden_p0_4_registry.py` (1), `test_kg_edge_versions.py` (2) (B) | 6 |
| Imported-result mark | `test_report_store.py` (B) | 1 |
| Checkpoints | `test_training_record.py` (4), `test_model_record.py` (2), `test_pipeline_fails_closed.py`, `test_training_fields.py` (2), `test_branch_plan.py` (2) (B) | 11 |
| Job record | `test_packages_service.py::test_the_forms_refill_from_their_records_with_each_box_s_default` (B) | 1 |
| Rebuild: the same files give the same graph | `test_workspace_publish.py::test_the_same_files_build_the_graph_recorded_at_f5f7f28` (2 inputs; pins `kg.json`, `edge_indices.pt`, `num_nodes.json` written at `f5f7f28`, before `4f634d2`) (writer) | 2 |
| **New: files 4f634d2 wrote** | `test_source_store.py::TestListAndResolve::test_a_store_4f634d2_wrote_lists_and_resolves_as_it_was_written`; `test_kg_provenance.py::TestTheRecordMustBeTheOneBound::test_the_files_record_a_4f634d2_build_wrote_is_verified`; `test_workspace_build_record.py::TestTheReaderSaysNotRecorded::test_a_record_4f634d2_wrote_is_recorded_as_written`; `test_package_format.py::test_a_package_record_4f634d2_wrote_is_read_as_written` (writer) | 4 |

The four new tests read `tests/fixtures/history/4f634d2`. That fixture is 43 kB, written by `4f634d2`'s own
`acquire_sources.py`, `build_knowledge_graph.py` and `export_package.py` from `tests/fixtures/sources`; its README
gives the commands. All four pass on this branch, whose product code is `768e217f`'s. Each fails on a scratch copy with its format constant bumped, so it
fails when a format change stops older files from reading. Until these, only the P0-1 and P0-4 goldens loaded bytes
an earlier version wrote, and those date from the research-comparison round (2026-11-09, from `2da28cf`). Every
other test above builds the older shape with today's code.

### 5.2 Loads run once in scratch (synthetic, not pinned)

| Load | Result |
|---|---|
| The demo workspace (`setup_demo.py`) at `4f634d2` and at `768e217f` (reader B) | Byte-identical except `built_at`. `768e217f`'s `verify_workspace`, `read_workspace_build`, `read_training_inputs`, `list_workspaces` and `task_readiness` accept the `4f634d2` workspace |
| Acquire, build and export the sources fixture at `4f634d2`, then `import_package.py` at `768e217f` (reader B) | Exit 0; a new workspace and four sources added. `768e217f`'s readers accept both the imported workspace and the old one in place (fingerprint `fc3af7adba2b…`, record verified) |
| The same four stored files built at `4f634d2` and at `768e217f`, both with path flags and `--expect-sha256` (writer) | The eight bound files are identical; only `workspace_build.json` differs (`built_at`) |

### 5.3 Gaps, and why each is unverified

| Gap | Why unverified | When it matters |
|---|---|---|
| The GB10 `2026-12-09-preflight` workspace, its store and the A/B checkouts | Out of bounds for this lane (real data, the GB10, the slots) | Before any K01–K03 change ships to the GB10 |
| Whether the deployed copies are git checkouts | Not readable here. A copy that is not a checkout records its code revision as `unrecorded`, as the fixture's does, so the build record cannot tell `4f634d2` from `232fa6be` | K09 |
| A `download` receipt an older version wrote | Writing one needs a fetch; downloads are not allowed in K00. `test_acquire_http.py` covers download receipts written by today's code | K01 if it changes the receipt |
| A whole older workspace (tensors, samples) through `verify_workspace` | Loaded once (§5.2), not pinned: the tensors and samples are not touched by K01–K03, and the files would add about 40 kB of torch and sample files | K07–K09 |
| An older package imported end to end | Loaded once (§5.2), not pinned: it needs the members (about 81 kB) and the import job's folders. `tests/integration/test_package_round_trip.py` covers today's export into today's import (not run in K00) | K01 if it changes the package format (`/2`) |
| Checkpoints, model packages, ledgers and registries written by `4f634d2` or `232fa6be` | Writing them needs training or the real artefacts | K09 |
| `kg.json` carrying a node or edge type an older reader does not know | Nothing writes one yet | K03 (§6.3) |
| The CLI's ontology cache, roots and download, and the legacy YAML layer | Not exercised: they download, or read the machine's own folders | K01's retirement of the receipt-less path (§7 item 6) |

## 6. K01–K03: the interfaces to reuse, and what each lacks

### 6.1 K01 — pin source versions

| Interface | Where | Reusable as | Lacks or constrains |
|---|---|---|---|
| Receipt | `Receipt` (source_store.py:251-268), `read_receipt` (:318-397), `RECEIPT_FORMAT` /1 (:136) | The place for product, release and compatibility, joined to workspaces by digest. Optional new fields stay readable to `4f634d2`–`768e217f`, which ignore extra keys | No product, release or compatibility fields. **A new method, verification level, role or format is unreadable to older versions, and it blocks the whole digest directory for them** (§4). The package round kept `METHODS` and `RECEIPT_FORMAT` for this reason (source_store.py:55-61). A receipt is at most 64 kB (:155) |
| Acquisition | `AcquireItem` (acquire.py:122), `acquire` (:497), `verify_source` (:207); the URL-list rule `download_first` (loader.py:127) | The one acquisition, for the CLI and the service | No step that resolves "latest" to a release, and no refusal for a missing pinned release: the URL-list rule falls back to the next URL, and the build's cache download shares it (loader.py:135-141). The loader honours only "latest" (loader.py:300), so pinning belongs in acquisition |
| Service and settings | `source_acquisition.CHOICES`/`_plan`/`start`/`retry` (:73, 160, 236, 294); `kg_sources.normalise_source_urls` (:203); ontology/settings.py:117-140 | Add a version choice to the existing choices | No release choice, no preview before Get, no HPO trio |
| Listing and resolving | `server_lists.SourceItem`/`list_sources`/`resolve_source` (:1843-1908) | The form and `--source` already share it | Nothing reuses a workspace's sources in one step (S10) |
| WebUI | The Sources Version column and Files table (sources_view.py:588-621, 841-900); the build form (build_form.py:282-320) | The column and the choices | Display only |
| Records | `provenance.source_entry` (provenance.py:103-144) and its call (workspace_build.py:902-916); package `SourceEntry` (package_format.py:317-326) | Digest-keyed joins to receipts | The provenance source entry is exactly four keys under schema 1 (provenance.py:253, 285): a new key there makes every current reader refuse the record. A new top-level section is tolerated, but it changes the bytes and so the dataset fingerprint of a rebuild. Passing phenotype.hpoa's declared version (legal today) does the same (§7 item 3). The package's keys are exact, so a new source fact needs `/2`, which older servers show as "newer" |
| Folders | `job_write_apart(KEY_SOURCES_DIR)` (acquire.py:537-550; source_store.py:551-570) | Any staging or cache goes through it | BACKLOG 114: run its adjacent tests first if K01 touches folder creation |
| Regressions | `tests/fixtures/history/4f634d2` and its four tests (§5.1) | Old receipts, records and the `/1` package record must keep reading | — |

### 6.2 K02 — mappings as data

| Interface | Where | Reusable as | Lacks or constrains |
|---|---|---|---|
| Mapping | `HPOAnnotationParser.build_omim_to_mondo_map`, `build_orpha_to_mondo_map`, `_resolve_disease_id` (hpo_annotations.py:272-341) | The one mapping rule; extend it in place | No record per raw ID (namespace, target, version, qualifier, kind, status). Ambiguous IDs map silently (§7 item 1). No handling of obsolete terms or `replaced_by` |
| Ontology access | `Ontology.get_term` (hierarchy.py:194-226) | The one ontology reader | Drops the xref qualifier; pronto 2.7.3 does not expose it on OBO. Extend this reader rather than add a second parser (PLAN:11) |
| Counters | `last_hpoa_counts` (hpo_annotations.py:478-482) → provenance `counters` (workspace_build.py:917-920) | Free-form under schema 1, so grouped counters fit; they change the record's bytes, and so the fingerprint of a rebuild | No grouping by namespace or reason; no disease counts; no gene-file count (§7 item 4) |
| Allocation | `allocate_diseases` (disease_allocation.py:335) over mapped node indices | Disjointness after normalisation at node level | No equivalence groups. A new mapping changes the graph digest, node indices and allocation universe, so it means new workspaces only |
| Audits and imports | `audit_split_overlap.py`, `audit_generator_fidelity.py`; the cohort importer | The places to show overlap after mapping | The cohort importer must use the same rule |
| Regressions | The f5f7f28 rebuild pin; `workspace/kg.json` in the history fixture | A new mapping updates the pin; the old graph keeps reading | — |

### 6.3 K03 — keep raw relations

| Interface | Where | Reusable as | Lacks or constrains |
|---|---|---|---|
| Row reader | `_structural_rows` (hpo_annotations.py:205-223), with today's row rule pinned by the f5f7f28 test; `parse_phenotype_hpoa`, `parse_genes_to_phenotype` (:393-556) | The one reader; extend it, do not add a second parser | Keeps 3 of 12 columns; drops NOT rows and the gene file's disease from the gene–phenotype pair |
| Edge data | `Edge.evidence_sources`, `attributes`, `data_source`; `EvidenceSource` (core/types.py:234-264) | Fields that exist | Left empty by the annotation path (builder.py:327-342) and never written to kg.json (graph.py:752-764) |
| Graph file | `save_json`/`read_json` (graph.py:752-823), bound by the manifest, checkpoints, serving and packages | Not for evidence: anything in kg.json changes the graph identity and forces retraining | `format_version` is never read, and an unknown edge type is refused with raw parser text (§7 item 5) |
| Model view and candidates | `graph_view` (:11-36); `_build_disease_profiles` (sample_generator.py:607-676) | The layers to keep apart from raw evidence | The view takes every relation not excluded, so a negative relation would become an ordinary neighbour (PKG:36 rules that out) |
| Downstream reader | d-evidence's `src/reasoning/candidate_evidence.py` (at `945d0d0a`): `phenotype_of_disease`, `gene_has_phenotype` with `gene_associated_with_disease`/`gene_causes_disease`, one `is_a` step | Its edge meanings must stay | D2b waits for K03 |
| Index | none; the graph view is the precedent (computed, identified by digest, nothing stored) | Rebuildable, under `write_apart(KEY_WORKSPACES_ROOT)`, never authoritative, never written twice | Packages do not carry it; it must degrade cleanly when the sources or the right index are missing |

## 7. Defects and risks found (recorded, not fixed)

Each becomes its own item if the owner agrees.

1. **An ambiguous OMIM or ORPHA ID maps silently to one MONDO term.** When several MONDO terms xref an ID, the
   last in sorted ID order wins, whatever the qualifier (hpo_annotations.py:283-294, 312-324; hierarchy.py:645-680).
   A synthetic probe (a four-term OBO read by the `768e217f` code) mapped `OMIM:100001` to its `relatedTo` term,
   not its `equivalentTo` one. How often
   this happens in the real MONDO was not measured. For K02; fixing it changes graphs.
2. **`HP:0040285` (Excluded, 0 %) becomes frequency 0.005**, a positive weight (hpo_annotations.py:584). Missing,
   unparseable and 100 % all give 1.0. Sampling ignores weights today (sample_generator.py:740), so no current
   output changes. For K06, K08 and S1.
3. **phenotype.hpoa's declared version is recorded two ways.** Its receipt and the package's source entry say
   `2026-09-02`, but the build's provenance records null (workspace_build.py:912-916, although
   hpo_annotations.py:350 holds it). So the Workspaces list (server_lists.py:614-615) shows no version where Sources
   and packages show one. Filling it changes provenance bytes, and so the dataset fingerprint of a rebuild of the
   same files. K09 decides.
4. **Gene-file links dropped without a count.** A row whose disease does not map loses its gene–disease link
   uncounted (hpo_annotations.py:538-549). A gene with no mapped disease gets no node, so its gene–phenotype rows
   are dropped uncounted too (builder.py:452). For K02 and K03.
5. **`kg.json` has no format check and its refusal is raw.** `format_version` is written and never read
   (graph.py:768). A node or edge type the reader does not know is refused as "could not be parsed as a knowledge
   graph (ValueError: …)" (:817-823). An older version given a K03 graph would show that text. Where it surfaces was
   not traced.
6. **A command-line build can still use files with no receipt**: path flags, `--external-dir`, ontology roots, the
   `~/.shepherd/ontologies` cache and the loader's own download (build_knowledge_graph.py:397-458;
   workspace_build.py:442-531). So "the CLI and the UI resolve to the same receipt" holds for `--source` only. The
   service's own build job passes path flags too (workspace_builds.py:247-253), so it must move to `--source` before
   the path flags can retire (K01, K11).
7. **A receipt an older reader cannot read blocks its file for that reader** (source_store.py:424-459, 514-517).
   This is a design constraint for K01, not a defect: if the A and B slots share one Source files folder, a new
   method, level, role or format would stop the older slot building from that file.
8. **Raw exception text in refusal messages**:
   - training_manager.py:2701-2703: the data job's progress-folder failure (still at the S7 branch's :2770);
   - server_lists.py:581: a workspace that cannot be resolved, with the exception's type and message;
   - artifacts.py:164 and cohort_registry.py:2800-2814: JSON's own message.

   Whether these reach a toast, the footer or Details was not traced. For the refusal-words items (BACKLOG 116,
   S7-R2's rule).
9. **Generation and allocation versions are never compared.** `algorithm_version` is written
   (sample_generator.py:551-559; disease_allocation.py:230-231) and only shown; `cohort_registry.py:2637-2640`
   checks its shape for a registered cohort. A version 2 from K08 would be read without a compatibility decision
   (K08, K09).
10. **Small duplicates for K11**: the two `_named_sources` (packages.py:644 and package_transfer.py:921, which filter
    differently); the build defaults written twice (workspace_builds.py:86-90 and build_knowledge_graph.py:420-484);
    the acquisition method decided in `_plan` and again in `_method_of` (acquire_sources.py:136).
11. **A stale sentence.** ontology/settings.py:62-63 says `paths:` "already reads `data/workspaces/`"; DLU removed
    those keys (configs/deployment.yaml:152-158).
