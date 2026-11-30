# The datasets pipeline round (2026-11-29)

**Status (2026-11-30): T00–T08 done and self-checked (CP0–CP4); the round is ready for external review at the head this
README is committed in.** All six lanes merged and checked on the branch (the back-end lanes at `d73926d`, the
evaluation import at `81bce93`, the GUI at `3175bff`); the official-source run (A21) at `d73926d`; the real launcher end
to end through the GUI (A02, A20) and the retirement and public-name audit (A22) at `3175bff`, their findings on the
round's path fixed (`44b0251`) and the rest recorded (BACKLOG 83–90); the probe's data-flow checks and the owner's
acceptance sheet (`0883805`); the documents (`5802103`, `acf4ff5`, `43c6bce`); and the full suite at the final code, its
failures fixed or explained but one walk stall left open and recorded (the record below). Built on
`claude/datasets-pipeline`, stacked on `claude/ops-wiring-and-ui-ux` at `f5f7f28`. Nothing of this round is reviewed
externally, accepted by the owner, merged into `main` or deployed; no GB10 run and no manual acceptance has taken place.

## What the round is

The owner's plan package, *SHEPHERD Datasets: download, import and build integration* (rev 1, 2026-11-29, checked
against `f5f7f28`; zip SHA-256 `9c9494f4ce1dbfdec71793ab015e6423f829f1e77477eb2ac27273bfd63c6674`, kept outside the
repository), asks for one pass through the whole data path in the GUI:

> start the launcher → set the locations in Settings → obtain the four graph sources on Datasets (download or
> import) → build a new workspace → base training and disease fine-tuning → register evaluation data → test and
> compare → load for inference.

Its goals G1–G9, tasks T00–T08 and checkpoints CP0–CP4 are the package's. The four sources are the ones the formal
build reads today: HPO, MONDO, `phenotype.hpoa` and `genes_to_phenotype.txt`.

## The owner's authorisation (2026-11-29)

The owner authorised the whole package in one message, without approvals in between:

1. The package's scope and default decisions are accepted. T00–T08 run in order; CP0–CP4 are self-checks, and a
   passed one goes on. Existing capabilities are wired in, not rebuilt from an outdated blueprint.
2. Ordinary implementation and interface details are Claude's (names, words, form layout, the suggested storage
   place, upload limits, timeouts and retries), reusing the existing components. Mockups are self-checked before
   building, not approved one by one; the owner's hands-on acceptance comes after delivery. The design stays to the
   standard of the best UI/UX designers.
3. Shared mechanisms may be extended, extracted, moved or renamed, and replaced duplicates removed. No parallel
   pipeline is kept; a CLI or route with real users keeps a thin adapter, not a second copy of the logic.
4. The round's new records (source receipts, data job state, new settings fields) may be designed and wired. That
   does not change the content contract of existing models, evaluation data or training rules: an old record
   without the new facts shows them as unknown.
5. Isolated implementation and tests are allowed: the named public sources, synthetic data, test tools, and
   cleaning up the round's own scratch. Not allowed: real data, models, the GB10, the A/B slots, the user's global
   settings, or updating the core frameworks, CUDA or accelerator packages.
6. Commits and normal pushes on the working branch are allowed. No PR, no merge into `main`, no force push, no
   deploy. The delivery is a fixed head, test results, screenshots, limits and a review package under 30 MB.
7. Questions only for what goes beyond this: a change of research meaning or of an existing content contract, a
   private credential or paid service, or a wider scope. Network, hardware or dependency limits are recorded with
   their evidence and marked unverified.

Within this round, this authorisation and the package replace earlier scope limits they contradict (the ops-wiring
round's "no source or build GUI" among them; INTERFACE_SPEC B09). Dated history is kept, and no manual or GB10
acceptance that has not run is written as passed.

## The branch

- `claude/datasets-pipeline` is stacked on `claude/ops-wiring-and-ui-ux` (the owner's choice, 2026-11-29), so that
  the externally reviewed `f5f7f28` stays a rollback point if this round goes wrong. Ops-wiring is not merged into
  `main`; INTERFACE_SPEC §5.0 says how diffs, words and later ops-wiring commits are handled.
- Each lane works in its own worktree and branch from this branch and merges back in the order of INTERFACE_SPEC
  §5: jobs, settings, sources, build, intake-eval, gui; integration then works on the branch itself.

## Documents

| Document | What it is |
|---|---|
| [`INTERFACE_SPEC.md`](INTERFACE_SPEC.md) | The builders' contract (T00, CP0): the baseline and what is already done, the package's corrections (C1–C23), the one pipeline as code with its signatures, entry → service → artifact → reader, the defaults chosen, the lanes with their files, tests and retirements, and the risks |
| [`mockups/README.md`](mockups/README.md) | The Datasets page's three views as 26 static states in the real shell, their states table and self-check; **self-checked, not owner-approved** |
| [`ACCEPTANCE_SHEET.md`](ACCEPTANCE_SHEET.md) | T08: the owner's H01–H11 in the product's own page, view, button and field names (at `3175bff`), the environment step before them (the A/B slots read first, the last used one kept for rollback, the shared workspaces root rule) and the evidence template; with the probe's data-flow checks K1–K4. **Prepared, not run**; ops-wiring's H01 and H02 stay pending |

## Checkpoints

| Checkpoint | Requires (package) | State |
|---|---|---|
| CP0 | T00: the implementation map, the ownership map and the mockups; why the new source folder is not a second registry | **done, self-checked** (2026-11-29): INTERFACE_SPEC's CP0 status |
| CP1 | T01–T03: settings, download and local intake, and job state wired through the common services | **T01–T03 merged on the branch** (2026-11-29: `bbaa826` jobs, `27acc05` settings, `bf0273b` sources), each checked there with its internal review's fixes; T02.3's browser upload, the evaluation-import lane's, merged with it (2026-11-29, `81bce93`). Not reviewed externally |
| CP2 | T04–T05: four sources → build → the existing readers → three kinds of version import, every identity traceable | **T04 and T05 merged on the branch** (2026-11-29: `a8f6078` the build, `81bce93` the evaluation import), each checked there, and the official sources built end to end (A21: the record's four digests are the store's). Not reviewed externally |
| CP3 | T06: the GUI walkable from the real launcher; the states matrix and real screenshots | **done, self-checked** (2026-11-30): T06 merged (2026-11-29, `3175bff`) with its reviews' fixes (unit and real-browser tests in Chromium, every state walked at every layout size); A02 and A20 walked it from the real launcher end to end, with screenshots (the record below). Firefox not run; every new screen waits for the owner's look (H01). Not reviewed externally |
| CP4 | T07–T08: the final tested head, the retirement check, docs, reproduction material and the manual acceptance sheet | **done, self-checked** (2026-11-30): A02, A20, A21 and A22 run; T07's documents written and checked; the probe's checks K1–K4 and [`ACCEPTANCE_SHEET.md`](ACCEPTANCE_SHEET.md) (H01–H11, prepared, not run); the full suite at the final code, one walk stall left open (BACKLOG 88), `lint-imports` 4 contracts kept (the record below). Not reviewed externally; no GB10 run |

## Record

| Date | What |
|---|---|
| 2026-11-29 | The owner hands over the package and the authorisation above; the stacked branch is created at `f5f7f28`. |
| 2026-11-29 | T00 done: four code maps, INTERFACE_SPEC, the 26 mockups and their self-check; one completeness review of the spec, its findings settled. CP0 self-checked. This folder is committed; no product code changed. |
| 2026-11-29 | **L-jobs (T03) merged**, `bbaa826` (`39d9f53`, `4462330`, `55d795d`; the merged tree is wt/jobs'): the runner's GPU slot and data slot, data jobs with records and progress files, `cancel_job` by exact id, both slots stopped in parallel at shutdown, records read at startup. Its deviations are INTERFACE_SPEC §2.7's dated line. |
| 2026-11-29 | **L-settings (T01) merged**, `27acc05` (`d9770f9`, `0ea147c`, `e5c5907` a merge of wt/jobs, `0f0fd81`, `408c89c`; the merged tree is wt/settings'): the Source files folder (`SHEPHERD_SOURCES_DIR`) and the source URLs in the one settings file, the URLs' four layers, applies key by key on the runner's slots, `run_while_idle` retired, CONFIG_AUTHORITY's section. Its corrections are in INTERFACE_SPEC §2.1 and §5.8, dated. |
| 2026-11-29 | `32a50fd` (integration): the Source files folder's row in both guides' settings tables, so that `test_server_settings.py::test_both_guides_document_every_setting` passes. |
| 2026-11-29 | **L-sources (T02, but the browser receiver) merged**, `bf0273b` (`7273a32`, `d7b65d5`, `e3892fc`, `51c9648` a merge of the branch, `c757f0c`, `53efc79`): one acquisition into the content-addressed source store with receipts, `acquire_sources.py`, the same-read annotation parser (BACKLOG 19.13), the intake listing by kind, Get, Cancel and Retry as the runner's sources job. The merged tree differs from wt/sources (the branch had the settings lane's later commits and the guides row): its related tests passed at the merged head (1,077), `lint-imports` 4 contracts kept. Its deviations are INTERFACE_SPEC §2.2, §2.4–§2.6, dated. |
| 2026-11-29 | **L-build (T04) merged**, `a8f6078` (`e21d397` a merge of the branch, `b9bb90e`, `0709436`, `822e5cb` a merge of wt/sources, `114f210`, `e25079f`): one build in `src/kg/workspace_build.py`, published whole under a name nothing holds, the build data job and `workspace_builds`, `setup_demo.py` on the same publish, `verify_workspace` moved out of the probe. The spec's §5.8 conflict was resolved keeping every row. Its related tests passed at the merged head (1,215) after one docs-index row (next), `lint-imports` 4 kept. |
| 2026-11-29 | `d73926d` (integration): the docs index row for `tests/fixtures/sources/README.md`. The head the T07 documents and the A21 run describe. |
| 2026-11-29 | **The official-source run (A21), at `d73926d`**, on this container (13:04–13:07 UTC; evidence kept outside the repository, in the round's scratch `a21/evidence/`): `acquire_sources.py` with all four roles `default` into an isolated store, exit 0 in 15 s: MONDO `b5a3d848…` 53,442,278 bytes (`releases/2026-11-03`, 58,714 terms), HPO `93dace95…` 10,863,613 bytes (`hp/releases/2026-09-01`, 19,894 terms), phenotype.hpoa `e89aa39c…` 35,816,037 bytes (`#version: 2026-09-02`), genes_to_phenotype.txt `507a17bf…` 20,821,704 bytes (no version); each receipt `buildable`, method `download`, three redirect hops, the release asset's URL stored without its signed query. Then `build_knowledge_graph.py` from the store's files with `--expect-sha256` per role: with the demo's 200 / 50 it was refused before its publish, nothing written ("--num-train=200 cannot cover 8442 allocated diseases; …"); with 10,000 / 2,500, fraction 0.2, seed 42, exit 0 in 58 s (peak memory 3,050,008 KiB): 57,279 nodes (32,137 disease, 19,894 phenotype, 5,248 gene) and 619,826 edges (264,179 phenotype-disease, 733 NOT rows and 2,130 unmapped disease ids skipped; 273,591 gene-phenotype; 10,850 gene-disease), 8,442 training and 2,111 validation diseases, disjoint, a 262 MB workspace; its `kg.provenance.json` holds the store's four digests. Seen: pronto's warning "assuming ISO-8859-1 (73% confidence)" on HPO `2026-09-01`; the names are right (`HP:5200418` is "Folie à deux" in the graph), so nothing to decide (BACKLOG 75, closed). Not run: the GB10. |
| 2026-11-29 | **T07 documentation of the four merged lanes** (on `wt/docs-ds` from `d73926d`): INTERFACE_SPEC's dated lines at integration (§2.2–§2.8, §3.1, §6) and where B01–B09 landed; ARCHITECTURE (B02); the blueprint's pointer (B01); PLAN_ONTOLOGY_PROVENANCE's status table (B03); PLAN_ONTOLOGY_PHASE2 §3.6's follow-up (B04); CONFIG_AUTHORITY checked against `kg_sources` and the ontology settings, no correction needed (B05); BACKLOG 19.13 closed with its tests, 25 and 29 partly, rows 74–76 (B07); ops-wiring's follow-up and its §12 row (B09); `data/external/README.md`; both deployment guides (the CLI kept for automation, not the GUI paths); dated lines where history names a retired entry. Documents only; the three docs tests passed before each commit. B06 waits for the evaluation import. |
| 2026-11-29 | **The T07 documents checked** (a read-only check of `d73926d..wt/docs-ds` against the code and A21's evidence; nine findings, each confirmed and corrected in place): HPO `2026-09-01` is not mis-decoded, only warned about (the A21 row above, BACKLOG 75, INTERFACE_SPEC §6 item 15 and both guides said it was, and asked the owner to decide); `server_lists.resolve_source` turns `SourceRefused` into `ServerListRefused` (§2.6); the L-sources names' callers (§3.1); `FetchAttempt`'s fields are positional (§2.2); the build's exit 2 is the ontology refusals and a rejected command line, its own refusals exit 1 (both guides, §4.5); the annotation files' row counts without their header line, and the data README's build example with the fraction its numbers came from; `e21d397` in the L-build row above; ARCHITECTURE §12's one-acquisition rule is about the source files folder, not every way a build takes a file. Documents only; the three docs tests passed before the commit. |
| 2026-11-29 | **L-intake-eval (T02.3's browser receiver, T05) merged**, `81bce93` (phase A `e649ec3`, `1f95b3b`, `8979d03`, its fix stage `fe1c6e5`, `d9d1010`, `ac2e7e1`; `2b902de` a merge of the branch; phase B `8251290`, `3d413de`, `6e18a22`, `a1d1c79`; re-signed before any push): the browser receiver `POST /api/v1/uploads/{kind}`, one prepare for every kind of version, Datasets › Evaluation data with Test's hand-off to it, and Test's Cancel bound to the run its card shows. The spec's §5.8 conflicts were resolved keeping every row. At the merged head its related tests passed (1,262) and its browser set (459), `lint-imports` 4 contracts kept. Where its deviations landed is INTERFACE_SPEC §2.3's dated line at integration. |
| 2026-11-29 | **L-gui (T06) merged**, `3175bff` (`3557869` a merge of L-intake-eval's phase A, `ba651ca` G1, `7185e97` G2, `68da425` G3, `16ce28b` a merge of the branch at `81bce93`, `b071781`, `2447217` G4, `8cd4c50` the fix stage): the Sources view (Get, Retry, Cancel download, Add a file from the import folder or this computer, Change source…), the build form with its stages and Cancel build, and the page's one tick for its data views. Its final functional and design reviews' findings were fixed but one, D3, the build's refusal words (BACKLOG 80, UI ledger DS-9). At the merged head the docs, renderers, data-locations, runtime-settings, pins and chips tests passed (362), `lint-imports` 4 kept. Where its deviations landed is INTERFACE_SPEC §5.6's dated line at integration. |
| 2026-11-29 | **T07 documentation of the evaluation import and the GUI** (on `wt/docs7` from `3175bff`: `dbf24e5`, `a737926`): both guides' GUI paths (Datasets' three views, the browser receiver, the Source files folder's row and the Apply gates) beside the command line kept for automation; ARCHITECTURE's Datasets and receiver rows (B02); B06, `PLAN_TEST_RESULTS.md`'s M5 follow-up; BACKLOG 25's upload part, 29's pages and rows 77–82 (B07); CONFIG_AUTHORITY's one correction (B05); INTERFACE_SPEC's dated lines at integration; UI ledger DS-12 and DS-13. Documents only; the three docs tests passed. |
| 2026-11-30 | **Those T07 documents checked** (a read-only check of `3175bff..wt/docs7` against the code; five findings, each confirmed and corrected): a sent file nobody uses is removed only by the sweep of a later send into its folder once it is a day old, never on a timer (both guides, ARCHITECTURE, B06, BACKLOG 25, INTERFACE_SPEC §6 item 8's line; BACKLOG 79 (e) records what it leaves); the L-gui names' callers in §3.1, where checking found more than was reported (two names no other module calls, the names `datasets_page` and `build_form` take from the two views, and `renderers.ANNOTATION_ROLES`, a second copy BACKLOG 77 now lists); the receiver's 500 in both guides; three branch-state sentences of the guides kept with dated notes instead of rewritten; this README's status line, checkpoints and record, and the two indexes. Documents only; the three docs tests passed before the commit. |
| 2026-11-30 | **A02 and A20, the real launcher, at `3175bff`** (an archive of that commit on this container; evidence and screenshots kept outside the repository, in the round's scratch `a20/ev/`). Started only through `app/launch_shepherd.sh`, with no arguments, no terminal and one isolated settings file; no `SHEPHERD_WORKSPACES_ROOT`, no registry variable, no YAML edit; Chromium at 1850 × 960. **A02 passed**: at zero setup the GUI points to Settings › Data locations, Create suggested folder made and applied the four folders, Stop service ended the process, and the second start kept them with the settings file byte-identical and no other settings file written. **A20 ran end to end through the GUI with two deviations**: (1) the four source URLs on a loopback fixture server were refused by the destination policy (older than the round; BACKLOG 83), so the same fixture bytes were sent from This computer and Get kept all four; (2) Test refused at the service device `auto` on a CPU-only host (older than the round; BACKLOG 84), so the service was stopped from the GUI and started again with `SHEPHERD_DEVICE=cpu`, as the refusal says. Then: New workspace… (200 / 50, fraction 0.2), its four source digests equal to its `kg.provenance.json`; Use for training and a GATv2 base run on the CPU; full and frozen disease fine-tunes; three evaluation versions imported from the GUI (supplied cases from This computer, a generated split, a KG edge test set); Test on each, registered; Models › Results Compare and both exports; Diagnosis load, run, input change, switch, Stop inference; a third start kept everything with no new data file, job record or settings change. Findings: 2 P2 (A20-F1, F2, both older than the round), 7 P3. |
| 2026-11-30 | **A22, the retirement and public-name audit, at `3175bff`** (read only, against `f5f7f28`): no content contract changed (goldens, schemas, FORMAT, provenance schema 1, manifest schema 3, registry, ledger, training-rules, allocation and generation versions and every digest pin unchanged; the only constants added are the three new formats of INTERFACE_SPEC §3); every listed retirement done; one receiver, one runner, one settings writer; every new public name has a production caller but one constant. Findings: 5 P2 and 7 P3, rules kept in two places among them (the two size-word rules disagreed: "250 MB" against "250.0 MB"). |
| 2026-11-30 | **The T08 fixes merged**, `44b0251` (wt/fix8: `25d54f0`, `2605b12`, `eae9f29`, `13df589`, `60dd3a5`): one home for each rule A22 found twice (size words and plain names in `src/utils/file_modes.py`; the source roles, the URL reading and `strip_credentials` in `src/config/kg_sources.py`; A22 F1–F10); a build's refusal carries the field it is about and each surface names it its own way (the form by its label, the CLI by its flag, a job in its progress file; what is refused is unchanged; DS-9); A20's findings on this round's path (receipts count rows without the header, the generated-split preview's words, Workspaces details' Fine-tune tasks row, the destination policy's words); two browser tests that could not pass at `3175bff`, test only. The changed test files, run against `3175bff`'s code, gave 55 failures covering every fixed item, and pass on the fixes; A20's steps were rerun for the changed screens. |
| 2026-11-30 | `5802103` merges wt/docs7 (`dbf24e5`, `a737926`, `440cdbf`: the two rows above it). **T08's probe checks and the acceptance sheet merged**, `0883805` (wt/probe8: `ff99cc4`, `1c9b58e` a merge of the branch, `1b55055`, `7affeb3`): `scripts/probe_deployment.py` phase K, whose K1–K4 run the acquisition and build command lines as the runner's jobs on the synthetic sources over local HTTP and write into the existing report schema (K3 records its work directory's filesystem; K4 checks each refusal's own words and the field it names), and [`ACCEPTANCE_SHEET.md`](ACCEPTANCE_SHEET.md); reviewed twice, each finding fixed. `acf4ff5` (wt/docs7: `43d7d49`, `ebebdee`): BACKLOG 83–90 for what A20 and A22 leave open, INTERFACE_SPEC §3.1 rows for every new public name with its production caller, §5.8 rows, UI ledger DS-9; reviewed, fixed. `43c6bce`: `data/external/README.md`'s dated note on the budget refusal's words since the field fix. |
| 2026-11-30 | **The full suite at the final code** (`43c6bce`, in a detached git worktree, in three parts of two workers each without coverage, the first and third side by side; logs kept in the round's scratch `suite2/`): 8,646 passed, 16 failed, 6 errors, 7 skipped; `lint-imports` 4 contracts kept. Each failure was rerun alone or bisected: **twelve** (eleven in `test_training_page.py`, one in `test_training_poll_display.py`) were the tests' shared helper finding listeners by bare name, which since the Sources view (`3175bff`) picked that view's `_poll` for Training's; fixed in the test, `fba33ec` (no product change), the twelve pass. **Four** are older than the round or the run's load: a stacked-layout frame-count test (21 frames where 30 are asked, under three runs at once; all fifteen of its kind pass run alone), the Help keyboard-order test's first wait (passes alone), the two `test_r10.py` errors (the test environment's pytest retention option; they pass without it), and a Diagnosis test that read Gradio's hidden status-tracker timer ("0.0s") with the result's words (passes alone; the mechanism of UI_LEDGER's `99fa45e` entry, a test from `0149db5` that does not use the walk's shared reader; recorded, not fixed here). **Five** in `test_webui_shell.py` (one failed, four errors) are one stop of the shared walk: Training's Continue drawer, opened at 1850 × 960 after Diagnosis' Change drawer, not shown within 30 s. Rerun alone, four of them passed; the shared measurement check passed once in three runs, once failed with its words lost to the run's own time limit and once stopped at the same stall. That stall came in 3 of 6 walks at this head, also on a nearly idle machine; a direct probe of the step (6 opens each, side by side) gave about 3.0 s at the head against 1.85 s at `f5f7f28`, none near 30 s. **Not attributed and left open**, as AGENTS rule 4 asks after the probe: BACKLOG 88's dated note. |

## Not done here, and whose

- *(2026-11-29)* The documents' parts for the lanes still being built: the GUI paths in both guides and in
  ARCHITECTURE's WebUI rows, B06 (`PLAN_TEST_RESULTS.md`'s M5 follow-up, the evaluation import), the browser upload's
  part of BACKLOG 25, and the `UI_LEDGER.md` rows that are L-gui's; written when those lanes merge. *(2026-11-29:
  written at T07 for `3175bff`, and checked on 2026-11-30; the record above.)*

- The owner's hands-on acceptance of the round (the package's H01–H11) and any GB10 run: after delivery, by the
  owner's instruction.
- *(2026-11-30)* What the T08 checks leave open, each recorded in `docs/working/BACKLOG.md` with its evidence: a
  loopback or private source address cannot be admitted from the GUI, and Save does not warn of one (83, an owner
  decision); a Test run on a CPU-only host is refused and the GUI cannot change the device (84); Start test's reason
  after Open in Test ›, seen once and not reproduced in three tries (85); no graph size in a workspace's details (86);
  option labels that lose the part telling two items apart (87); the Datasets views' slowness, not attributed (88);
  Stop service's confirmation after the stop (89); a third list of where the ontology sources come from (90); and a
  second send for a role already in a starting Get's batch, narrowed but not removed (79 (b)). Items 83, 84, 87, 89
  and 90 are older than the round.
- *(2026-11-30)* Firefox was not run (not installed here); every browser check of the round ran in Chromium.
- *(2026-11-30)* From the full suite: the shared walk's stall at Training's Continue drawer (3 of 6 walks), not
  attributed (BACKLOG 88's dated note); and `test_diagnosis_panel.py`'s input-method test reading Gradio's hidden
  status-tracker timer with the result's words, as the walk's reader did before `99fa45e` (a test fix, not made here).
- Ops-wiring's own H01 (the look and feel, Firefox 1550 × 830) and H02 (GB10 and CUDA) stay open; this round does
  not close them.
