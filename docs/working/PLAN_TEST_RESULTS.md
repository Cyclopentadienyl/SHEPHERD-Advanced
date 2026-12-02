# PLAN — backlog item 14: test results recorded by the pipeline, shown where a model is chosen

**Current status (2026-11-09, at `main` `db8ee5a`).** Both phases of item 14 and §8's task-aware
evaluation are built, accepted and merged. *As accepted by 2026-10-25:* **Phase 1** (the contract's
M4): test cohorts imported as immutable versions, Mode C measured on them, every report kept, one
registration function, ledger schema 3; accepted on the GB10 at `2c94a4e` (84 of 84) and merged as
#126. **Phase 2** (the contract's M5): the research WebUI (Datasets, Training, Test, Models), the
job runner and GPU lock, D4, D5 and D8; accepted on the GB10 at `b14c4de` (99 of 99) and in the
WebUI's manual rounds to `773dc4a`, and merged as #129. **K8 changed what the phases built:**
measurement is `--mode <protocol>` and Mode C leaves the command line (K8-6a `22487a6`), Mode C's
executor retires (K8-6b `f35bb93`), D4's ordering by test score retires (K8-6d `3ed3938`), and D5's
block is withdrawn: registration is by the verified run, ledger schema 4 (K8-6r.2 `f74db89`; policy
rev 16). Today's rules are §4, "Current rules". **What is complete is the engineering tool; the
institution's evaluation conditions are not** (§4.9: the acceptance rule and metric, the
institutional cohort's data, terms and protocol, MyGene2's terms; EVALUATION_COHORTS §5). The
WebUI's usability is not accepted (BACKLOG 52). Where each capability is entered:
`docs/ARCHITECTURE.md` §11. The status record below is dated history: "on this branch", "not merged"
and "not yet reviewed" there describe the date written.

**§8, task-aware evaluation, is built and merged** (#131, `db8ee5a`): the base's link-prediction
validation (K2), the disease task (K3), the gene and patients-like-me tasks (K4) and their pages
(K6), on this plan's infrastructure. The K8 reference flow passed its functional acceptance on the
GB10 at `f2c2012` (2026-11-09; 101 of 101 probes, the closing check 110 of 110;
[`k8-acceptance-2026-11-09/`](k8-acceptance-2026-11-09/README.md)); the gene and patients-like-me
tasks ran on synthetic functional fixtures and were checked on CPU only (`BACKLOG.md` §0, package
B). *(2026-11-12: at `e60f23e` on `claude/research-comparison`, not merged, one-epoch demo-sized gene
and patients-like-me children were trained and measured on CUDA on the GB10, on both deploy routes,
and the KG link-prediction measurement ran there too (L2, L3, L5);
[`research-comparison-acceptance-2026-11-12/`](research-comparison-acceptance-2026-11-12/README.md).)*
Deferred out of K8 ([`scorer-retraining/README.md`](scorer-retraining/README.md) §8, "K8 record"), among others: the base's formal KG test (N1), comparing, querying and exporting results
(N3; its direction set on 2026-11-09, `BACKLOG.md` §0 and 63), the patients-like-me reference set
and R10's exposure scope. *(2026-11-10: N1's measurement is built since on
`claude/research-comparison`, Stage 5a, not merged: §8.1, "The KG link-prediction measurement as
built"; registering its runs is that round's Stage 6.)* *(2026-11-10: registered since by data
kind, Stage 6, not merged: §4, "Current rules".)* §8.6's institutional-approval record does not exist yet (§8.6 is design).

**2026-10-27: task-aware evaluation for the paper-aligned stages is designed in §8, not
implemented.** It covers the base's link-prediction validation and the disease, gene and
patients-like-me tasks, with their candidates, denominators and reference cohort. It also defines
the clinical evaluation status as three kinds of evidence. Work packages A and B build it on this
plan's infrastructure ([`scorer-retraining/README.md`](scorer-retraining/README.md) §8).
*(2026-11-09: built and merged since; the paragraph above.)*

**Status history: revision 4, corrected 2026-10-16.** **Phase 1 (the contract's M4) is implemented on
this branch (2026-10-16)** (§6, "Phase 1 as implemented"; the contract's §4, "M4 as implemented").
Its internal review's 29 findings (none P1, two P2) are fixed in `f3108c4`; the reviewer's code
review of `59f519d..f3108c4` (2026-10-17) found one P2, fixed in `29c3d1f`, and its incremental
review closed it and found one P3, fixed in `2c94a4e`. **Its GB10 functional acceptance, within
the scope agreed, passed at `2c94a4e`** (2026-10-17; 84 of 84 probes, demo and real data; the
contract's §4, "M4's acceptance on the GB10"). Functional only: not model quality and not an
institutional test. Merged into `main` by the owner (#126, `d2d31dd`, 2026-10-17). Phase 2 (M5)
is implemented on this branch, reviewed once and not merged: M5-0 (`14176c3`, `84371dd`), M5-1 (`85af1fa..bfc0b7c`), M5-2 (`badf546..da2a8b1`) and M5-3 (`4c7d12f..b2db17d`: the shared follow-ups, the probe's M5 acceptance, the internal review of all of M5 — 42 findings, none P1, every P2 fixed — and two UI polishes from the acceptance screenshots) are pushed; full suite 5116 passed, 14 skipped. Delivered for the reviewer's review on 2026-10-22 (`150105f..8242b47`), which found no P1, seven P2 and the probe's W11/RW3 timing. M5 is implemented, reviewed once with seven P2 now fixed, incremental review next, GB10 acceptance after: the fixes are implemented and not yet reviewed (P2-1, P2-6 and P2-7, the evaluation boundaries, under D5; P2-2 under §6, the Training Console; P2-3 and P2-4 under §6, the GPU lock; P2-5 under §6, the charts; W11/RW3 under §6, Acceptance), and neither "review passed" nor "GB10 acceptance passed" (the probe's M5 phase) is claimed. The owner decided on 2026-10-22 that stopping the backend stops its jobs. Before the incremental review our own root-cause review of those fixes (five lenses, each finding checked by a skeptic; the owner said the incremental review checks that problems are solved at their root, not patched on the surface) found four P2 and seventeen P3 of the same classes at entry points the fixes had not reached; they are fixed too, implemented and not reviewed: the dashboard's Load is bound to the model it showed (EB-1), a continued run to the parent it showed (P22-S1), the workspaces root is the GPU lock's one name and `SHEPHERD_GPU_LOCK_FILE` is no longer read (P24-S1), and the probe's M4 flow reads its own registry and checks P2-6's state end to end (INT-1); what was left is BACKLOG 42, 45 and 46. Our integration review of that round found, after each finding's verification, no P1 or P2 and sixteen P3 where one concern still had two mechanisms or a guard sat at a consumer; round 3 of the review fixes closes them, implemented and not reviewed: a shown checkpoint, cohort version or report is compared on the one read that parses it, before parsing (the Load, the test job's version, the Test page's Register, the Diagnosis card); on the Test page what the session saw of the job has one writer, the poll, and the selection with Start and its reason is written in one queued order, as is the Training run bar's workspace (the display pieces, Training's cache and its chosen parent keep the writers BACKLOG 46 lists); the backend stops its job once per shutdown and says when it cannot attach to the server's signals, Restart Backend's last check and its exec are one step, and on POSIX the process a supervisor starts is the server. What is left is BACKLOG 42, 45 (the README and the playbook), 46 (narrowed) and 47 (a limit of the self-exec restart). **The reviewer's incremental review of `8242b47..2887506` (2026-10-23)** checked the seven P2 as fixed (P2-1's original hook now registers the bytes shown, which it judged correct), found one new P2 and two P3 classes, and asked for a narrow close-out, implemented and not yet reviewed: on the Training page every piece drawn from the selection is written only by the queued render in the run bar's group, and the fast poll writes only the job runner's status pill and hands a change to that render, so a late poll can no longer show one dataset while Start trains another (P2-NEW-1); the tests that read process states share one reader that treats a process reaped mid-read as gone, the real trainer's stop test holds its workers by construction, and the job runner reaps an adopted worker that ends while its group is checked (found by that close-out's verification); README and the training playbook work as written and point to the guide's settings (BACKLOG 45). The reviewer's incremental review of that close-out (`2887506..87d189c`, 2026-10-23) found no P1 or P2 and closed the three, keeping `99616a9`; **the GB10 functional acceptance of a clean deployment passed at `b14c4de` (2026-10-24)**: a fresh clone and environment from `deploy.sh`, the identified real workspace and an explicit preset; 99 of 99 probes and the run's closing check 102 of 102 (checks of the run, not product tests), reviewed by the reviewer (evidence [`m5-acceptance-2026-10-24/`](m5-acceptance-2026-10-24/README.md)); the code tested is `b14c4de`, later documentation commits not tested again. As it stood on 2026-10-24, the actual service configuration and the WebUI's manual acceptance were next, so M5 was not closed (both done since, below). **The WebUI's manual acceptance (2026-10-24/25):** its Training findings were fixed in two rounds (`4764faa`, `1f4eb05`), and the reviewer's review of `4764faa..e6ab1c3` found no new P1 or P2. A design review ([`WEBUI_UX_REVIEW_2026-10-25.md`](WEBUI_UX_REVIEW_2026-10-25.md)) found no redesign needed, and the owner and the reviewer chose a narrow close-out (its §4–§5). *Must-fix, done and reviewed (the reviewer's incremental review of `e6ab1c3..f9202b6`, 2026-10-25: no P1 or P2):* the score named "Score" and said not to be a calibrated disease probability (API field, scoring and CSV unchanged); `info=` lines and placeholders readable through the existing tokens; the Hits@K legend's own dash patterns; report rows that read alike told apart. *Passed:* the functional acceptance above (its evidence stays tied to `b14c4de`; the UI increments since carry their own tests). *The owner's local UI recheck at `f9202b6`* (2026-10-25, read by the reviewer) accepted F1 and F5 at the real window and evidenced a normal start and stop, the existing model's load, a diagnosis and its exports, whose identity matches the files on disk; it found the written explanation still saying "Confidence: HIGH", fixed after it at the explanation's generators (`ff664f6`; the reviewer's incremental review of `d486839..773dc4a`, 2026-10-25: no P1, P2 or P3). *The close-out round at `773dc4a`* (2026-10-25, read by the reviewer; [`m5-webui-acceptance-2026-10-25/`](m5-webui-acceptance-2026-10-25/README.md)) supplied the rest of the planned manual acceptance: Test's import, measurement, registration by hand and read-back, Models' record and ordering warning, the operator controls refused to a read-only tab, and a normal stop; the Test run card's "Not registered" from the run's end, beside Result's "Registered", now says it is the run's end (`9a4273d`; the reviewer's review of `b326ee3..a9e375c`, 2026-10-25: no P1 or P2). **M5's agreed functional scope is complete, reviewed and accepted (2026-10-25), and merged into `main` by the owner (#129, `416a242`, 2026-10-25)**: the GB10 functional acceptance of a clean deployment at `b14c4de` (99 of 99 probes), the WebUI's manual acceptance in rounds (the training rounds at `b14c4de`, the local recheck at `f9202b6`, the close-out at `773dc4a`; [`m5-webui-acceptance-2026-10-25/`](m5-webui-acceptance-2026-10-25/README.md)), and the reviewer's reviews of every increment, the last (`b326ee3..a9e375c`) with no P1 or P2. This is not an acceptance of the WebUI's usability (BACKLOG 52 stays open, with the owner's report that the pages are overloaded), not a release (BACKLOG 50, the PyG pin, is required before one) and not an institutional or clinical test. The owner authorised the pull request, the reviewer accepted it, and the owner merged it (#129, `416a242`, 2026-10-25). *Later, not M5 gates:* BACKLOG 52. *Not M5's (cross-reference, 2026-10-25):* the GNN's own disease ranking (every disease scored, raw cosine), SP taken out of the ranking and offered only as an optional post-ranking analysis surface (sort or filter the view, the canonical rank kept, conditions C1–C10), and SP computed once for the whole selected set when the result is produced (path evidence lazily, per page) are work item B-1 ([`DISEASE_SCORER_POLICY.md`](../DISEASE_SCORER_POLICY.md) §1, §1.1, §1.2, §2; gated, §6): decided, not implemented, not part of M5's close and not asked again; M5 keeps to its small fixes, the remaining manual acceptance and recording its evidence, with no UI redo and no new scorer. Each step's "as implemented" note is in D4, D5, D7, D8 and
§6, "M5's boundaries" (2026-10-19). It runs under deployment mode M1 (§4.9 question 3). §4 lists the decisions; phase 1
runs on the engineering defaults §4.9 records, each asked of the owner once, and an answer
changes a default without adding a second path.

**Corrected 2026-10-16, with M4** (the reviewer's instructions, relayed by the owner):
- **Repeated phenotype terms are decided, not open** (§4.9, question 2). The owner adopted the
  rule on 2026-10-07 (`PLAN_PHENOTYPE_NORMALISATION.md` §8): map, then remove repeats by graph
  node, keeping the first occurrence. Three states are kept apart: the principle is decided; N1
  is delivered (serving, and since M4 the importer); N2 (the generator, the reader's check and
  the workspace manifest) is not delivered: it is its own change, not yet scheduled. M4 has no N2
  dependency. *(Dated: N2 was delivered since without its manifest field, merged as #128,
  `150105f`, 2026-10-19.)*
- **"Ledger v2" was a feature name.** The ledger file's `schema_version` was already 2 (R2), so
  the format this plan designs is **ledger schema 3** (§5); no two formats are labelled 2.
- **What M2 and M3 already completed is stated as done**: single reads (M2.1), the checkpoint
  listing over the run layout (M3a-2) and its `weights_only=True` read (M3a) (§2.4, §5, §6
  step 5).
- §2.1's ledger location follows the run layout; citations in the sections touched name
  functions rather than lines.

**Amended 2026-10-19, later:** the reviewer's six decisions, relayed by the owner: D8 gates every
administrative operation, training start and stop included, with no exceptions left; ordering by
test score is answered (§4.9 question 1); import sources come from a server intake directory
(D7); registration takes reports from the registry's report store only (D5); and §6, "M5's
boundaries", adds the loopback default bind and one GPU lock for managed training and
evaluation jobs.

**Amended 2026-10-19:** §4.9 question 3 is answered (deployment mode M1), and §6 records M5's
boundaries ("M5's boundaries"), both from the reviewer's M5 boundaries as the owner relayed
them; N2's bullet in §4.9 records the reviewer's review of batch B (no P1 or P2).

**Amended 2026-10-18, with N2:** §4.9, question 2, records N2 as implemented on the development
branch without its manifest field (batch B; awaiting review, not merged; merged since as #128): the shared reader
refuses a stored case that lists a phenotype twice, the generator applies the rule, and the
split manifest's field is deferred (`PLAN_PHENOTYPE_NORMALISATION.md` §6). The 2026-10-16
bullet above is the record as it stood.

**Revision 4 (2026-10-06)** follows the review of `627ed08` and the provenance contract
(`docs/working/PLAN_PROVENANCE_CONTRACT.md`, "the contract" below), which now carries the
relations that a test result depends on.
- **Item 14 is two phases** (§6).
  - **Phase 1** is the contract's M4: a complete CLI flow from import to display.
  - **Phase 2** is M5: the Test tab, job runner, model list, D8, and D4's ordering and D5's
    arbitration.
  - Phase 1 depends on the contract's M1–M3, not on phase-2 machinery.
- **Deterministic runs are no longer described as a cross-environment guarantee** (D4, D5).
  - The measurement key does not record every hardware condition.
  - A disagreement calls for investigation under the recorded conditions, not a verdict of
    defect.
  - Preferring a deterministic record is a declared protocol choice, not a claim that it is
    more accurate.
- **D2 is settled by the owner:** digest binding and its stated limit only, with options (b)
  and (c) removed.
- **The owner's decisions of 2026-10-06 apply** (contract §1):
  - a model whose recorded training graph does not match is refused, so measurement checks the
    model↔graph relation;
  - old-pipeline artifacts are not supported, so §4.9 question 4 is answered and ledger v2
    starts clean.
- **Amended 2026-10-06, after the review of `463a0df`**, to match the contract's revision 2:
  - the read-only display of a v1 ledger, kept as a condition until question 4 was answered,
    is removed (§5);
  - R10 is recorded as the contract's §5.4 defines it (§6, step 2). Its case label compares
    phenotype sets and does not claim the same scoring input; repeated terms are a new data
    question (§4.9, question 2);
  - every digest the measurement records comes from the same read that parses the file (§5,
    §6 step 2);
  - training start's `checkpoint_dir` restriction moves back to step 5, with the listing.

Facts about the code are cited from `main` at `1cab39f`, except where §3 notes the F1–F3 fix on
this branch, and where a note says "since R2" (the Mode A/B retirement's step R2, not the
contract's relation R2): R2 (2026-10-12) left the measurement CLI with Mode C only, no `--modes`, no
`--seed` and no `--num-workers`, and removed the seeds, the loader and sampler fields and the two
`legacy_*` fields from the manifest. R2 also set the ledger file's `schema_version` to 2, so a file
written before it is refused; the "ledger v2" this plan designs (§5) is a later, different change,
and takes the next schema number: **ledger schema 3**, implemented in M4. "Ledger v2" and "v1" in
the revision notes are the old feature names (v1 the ledger before this item, schema 1 and since
R2 schema 2; v2 this item's format, schema 3); everywhere else this plan says schema 3.
**A bare § number refers to this plan.** Sections of `EVALUATION_COHORTS.md` are
written "EC §x", and other documents are named.

**Revision 3 (2026-10-02; amended 2026-10-05)** follows the review of revision 2 (`6854265`),
and the owner's caution that between two pipelines a compatibility layer easily becomes a
parallel one:
- **One path per concern** is now a stated rule (§4.0), and the plan is checked against it. As a
  result, ledger v2 no longer reads v1 files (§5).
- **D8:** a recorded M3 risk acceptance does not unlock the controls. The refusal happens where
  the event is handled, and a direct call to the endpoint is part of acceptance.
- **D6:** Mode C's metrics keep their own denominator, the ranked cases. Coverage and the
  all-source figure are shown separately.
- **D5:** a key whose runs disagree stays blocked. The way forward is a deterministic re-run,
  which is a different key.
- **Existing paths are upgraded to fit, not worked around** (§4.0, the owner's rule; amended
  2026-10-05, `cf23970`). The job runner is made by reshaping `training_manager`, with the
  Training Console moved onto it. The existing checkpoint listing route is upgraded instead of
  adding a second one.
- **F1–F3 are fixed** (`d95965e`, `88569e4`, `fe44b8f`, `20f43d1`, `a57ed2d`; merged as #119, `4298aac`).
- **Corrected after an independent verification (2026-10-05).** Five reviewers checked every
  claim in revision 3. The corrections:
  - **the pool is not shared** (§2.2, D3, §4.0). Only the cosine is, so unifying the pool is
    part of the constraint on B-1;
  - **D4 groups by scoring semantics**, not the whole semantics digest, which splits at every
    commit; and it orders by the first registered record;
  - **D5's block holds within one key.** Across keys the choice is made visible: test runs fix
    the seed and batch formation, and D4 uses the first registered record. The block rests on
    plain files;
  - **the supplied-cohort path has other consumers,** which move with it (§5; the second
    round, below, found where the file is really read);
  - **the listing route's `weights_only=False` load is converted** when the route is upgraded
    (§5, §6 step 5);
  - **D8** excludes a same-host reverse proxy from M1 and names training start as a known
    ungated exception.

  The pool claim and D4's grouping were carried over from revision 2. The same pass stated
  D2(b)'s single-account limit and moved reports onto the shared staging helper.
- **A second verification round (2026-10-05)** corrected the first round's corrections:
  - **the cohort file is located twice today,** by `resolve_cohort` and by `read_samples`. One
    resolver now locates it, so the digest recorded is that of the samples scored. The frozen
    oracle was then the named exception (since closed with the oracle, §5);
  - **the checkpoint list is C3 checkpoint inspection,** so it follows D8 rather than being
    display. The Training Console's resume dropdown is a second listing, and it moves onto
    the one listing function;
  - **D4 names its fields** (seven, after a third check moved two Mode-A-only constants out).
    Contested means not ordered, and only a deterministic record can supersede. Ledger v2
    carries what D4 needs from it, and contested status comes from the report store;
  - **D5:** batch size and code changes do move Mode C's numbers at floating-point level, so
    the job runner fixes a test run's inputs;
  - **D8:** M1 is an explicit setting, checked together with the request's arrival socket and
    the absence of forwarding headers. Stop is per job type;
  - **D3:** B-1 must also settle the served disease clamp and the silent phenotype drop.
- **A third, focused check (2026-10-05)** corrected the frozen oracle's staging design, a
  directory the oracle would read as its `--data-dir` (since closed with the oracle, §5). It
  also corrected the reader list, now limited to measurement and audit readers with the
  generated-split readers named; the Training Console's resume listing, now a named C3
  exception; D4's field count; and the D3 citations, now at `1cab39f`.

Revision 2 (`6854265`) settled D3 by the scorer policy, made D5 follow the owner's checkbox, and
reworked D4, D6 and D8.

---

## 1. What the owner asked for

Restated from the owner's description of 2026-10-02 (recorded in `EVALUATION_COHORTS.md` §5,
question one, and BACKLOG item 14):

- **When it happens.** A checkpoint chosen on validation is tested on MyGene2 and on the
  hospital's own offline cohort (`EVALUATION_COHORTS.md` §6.0, steps 4–5).
- **The problem today.** Its measured performance would be written into the checkpoint's file
  name. That is easy to forget, easy to get wrong, and easy to alter.
- **What the pipeline should do instead.** It writes the result itself, as part of the
  checkpoint's identity, so that a user's mistake cannot drop or corrupt it.
- **Where the result is shown:**
  - in a field when the model is loaded for inference;
  - beside each entry in the list of selectable models;
  - as an advanced option, ordering that list by test score.
- **The shape the owner proposed:**
  - a separate **Test** tab;
  - **test-cohort management** with version verification modelled on the training datasets.
    MyGene2's release cadence is unknown, so versions are verified either way;
  - a **checkbox** on the test output. Checked, the result is written automatically. Unchecked
    covers a special case: several rounds of testing with a result chosen by hand. That case
    arises while a new test cohort is itself being evaluated, before it becomes a baseline.
- **What a test measures** (the owner, on revision 1). A test examines the neural network
  *itself*. Shortest-path (SP) analysis is not part of it. In the reference paper SP enters only
  the candidate-gene score, and the clinician-facing results view was redesigned so that
  auxiliary scores are optional views the clinician turns on.

## 2. What existed when this plan was written

### 2.1 The evaluation ledger

*As it stood at `1cab39f`, with M4's changes. Today's ledger (schema 4, registration by the
verified run, one registration at a time; K8-6r.1, K8-6r.2): §4, "Current rules".*

`src/evaluation/sidecar.py` and `scripts/record_evaluation.py` implement
`EVALUATION_COHORTS.md` §6.5. The bullets below describe the ledger at `1cab39f`, before M4; the
last one says what M4 changed.

- **The file.** One `evaluations.json` sits beside the checkpoints it describes.
- **The key.** Each record is keyed by `checkpoint_digest`, `cohort_role`, `cohort_digest` and
  a `measurement_semantics_digest` (`record_key`). That digest covers every manifest
  field that can move a number, seeds and the numerical regime included
  (`SEMANTIC_MANIFEST_FIELDS`; since R2 the manifest records no seed).
- **A result stays tied to the weights.** It is bound to the checkpoint's SHA-256, never to its
  file name, so a rename does not lose it.
- **A contradiction is refused.** A second record with the same key is accepted only if it is
  *equal as a whole* (`append_record` at `1cab39f`); anything else is refused, with no override
  flag. The record carries `source_artifact_digest`, the digest of the report file. So
  re-recording the same measurement from a report whose bytes differ is refused even when its
  metrics are identical, for example after the checkpoint has moved and its path in the manifest
  changed.
- **A seed is not bit-determinism.** The ledger's own documentation says so: a seed controls
  the harness's random streams, not CUDA's arithmetic, so a refusal is "an instruction to look,
  not a proof of a defect" (the module docstring at `1cab39f`). Since R2 a measurement records no
  seed, and the ledger's documentation rests the point on the regime fields alone.
- **Writing.** An atomic replace with stale-write detection. It was single-writer, with no
  locking, until K8-6r.1; since then a registration holds the ledger's lock
  (`evaluations.json.lock` beside it) across processes from its read to its write, and the
  stale-write check stays as a second guard.
- **Schema.** A file whose `schema_version` is not 1 is refused, with the instruction to read it
  with the revision that wrote it "rather than reinterpreting its fields under new rules"
  (`read_ledger`). Since R2 the version is 2, so a file written before R2 is refused the same way.
- **Location.** `find_checkpoint` looks only directly inside the directory it is given. Under
  the run layout (contract M3a-2, which replaced `1cab39f`'s per-architecture
  `checkpoints/<arch>/`), the ledger is `<workspace>/runs/<arch>/<run>/checkpoints/evaluations.json`,
  beside the checkpoint's resolved path.
- **Readers.** Nothing reads it except `record_evaluation.py --show`. No API route, UI or
  serving code does.
- **Since M4 (merged as #126, 2026-10-17):** ledger schema 3 (§5). The cohort digest
  in the key is the registered cohort version's manifest digest; D5's duplicate rule replaces
  whole-record equality (a second agreeing report is added to the first record's corroborating
  reports); a schema 1 or 2 file is refused and archived by hand, never read or migrated; only a
  registered cohort version's report is recorded. `register_report`
  (`src/evaluation/registration.py`) is the one registration function, used by
  `measure_scorer.py --record` and `record_evaluation.py --report`, and parses and identifies the
  report and the ledger each from one read (BACKLOG item 18). The ledger stayed single-writer
  until K8-6r.1, which made registrations into one ledger take turns through its lock; it
  sits beside the checkpoint's resolved path on every write path (`--record`, and
  `record_evaluation.py` with `--checkpoint FILE` or `--checkpoint-dir DIR`) and on the read
  side, so a symlinked checkpoint's ledger is beside the link's target. The read-only route
  `GET /api/v1/evaluations/loaded-model` reads it for the Diagnosis tab's model status. The
  contract's §4, "M4 as implemented", has the detail. *(2026-11-09: K8-6r.2, `f74db89`, withdrew
  the duplicate rule; today's ledger: §4, "Current rules".)*

### 2.2 The measurement engine, and what each mode measures

*As it stood at `1cab39f`, before M4 and K8.* Since K8, `measure_scorer.py --mode <protocol>` is
required and runs only the task protocols (K8-6a, `22487a6`): Mode D was removed in K7,
`run_mode_c` retired in K8-6b (`f35bb93`), and the served mixture in K8-4 (`f4a8c0f`), so Diagnosis
serves task models only. `src/inference/scoring.py` was removed in K8-11 (`9d76bbe`); the one task
scorer is `src/models/tasks/scoring.py`, used in validation, measurement and serving (policy
rev 17). Today's rules: §4, "Current rules"; the tasks: §8.

`scripts/measure_scorer.py` is the only producer whose output the ledger accepts.

- **How a cohort is given.** It is `<data_dir>/<split>_samples.json` with `--cohort-kind
  supplied`. Even then the workspace's graph artifacts are verified (`read_measurement_inputs`),
  so a test cohort has to sit in a valid generated workspace. **Since M4** that path and
  `--cohort-kind` are gone: a test cohort is a registered version, `--cohort LABEL --registry
  DIR`, and `--split` names the generator's `train` or `val` only.
- **Mode A** could not run on any checkpoint in the scanned family (`BACKLOG.md`, the M1/M2
  finding), and Mode B depended on it. Both were retired by R2 (2026-10-12); the CLI measures Mode C.
- **Mode C is the approved disease scorer, measured.** `run_mode_c`
  (`src/evaluation/measurement.py`):
  - pools each patient's phenotype embeddings (masked mean);
  - scores the result by raw cosine against **every disease node in the graph**;
  - ranks by score, breaking ties by ascending global disease id (`canonical_ranking`).

  That is `DISEASE_SCORER_POLICY.md` statements 1–3, which the institution accepted (§3.4
  there).
- **Mode C and the served pipeline share the cosine, not the pool** (`src/inference/scoring.py`).
  - The cosine is one primitive: the served `cosine_scores` delegates to
    `cosine_score_matrix`.
  - The pool is two implementations, bound by an equivalence test on valid input: the served
    `pool_patient_embeddings` and Mode C's `masked_mean_pool`. The served one clamps an
    out-of-range phenotype index into range. Mode C validates every id first and refuses an
    out-of-range one (`_assert_ids_in_range`, called in `run_mode_c`), because a clamp scores a
    different patient with a plausible rank.
- **What the Diagnosis tab shows today is the legacy behaviour.** It is
  `0.7 × ((cos+1)/2) + 0.3 × SP` behind a BFS discovery gate. The policy replaces it in work
  item B-1, which is gated and not implemented (`DISEASE_SCORER_POLICY.md` §2, §6).
- **Mode D**, the production path-reachable candidates with the η/SP mixture, measures that
  legacy behaviour. It is for B-0.5's attribution work. *(History: when this was written it was not
  built and its design had an unresolved problem, `PLAN_B03.md` §4. It was designed in batch 2 and
  built in batch 3, 2026-10-26, and run on a synthetic cohort on the GB10, 2026-10-27:
  `docs/working/scorer-measurement/PLAN_B05.md` §11–§12.3.)*
- **Patient-level output.** The rank side file carries patient `sample_id`s and is written
  without staging (the prediction side file went with Mode A in R2). **Since M4** both files are
  staged and renamed into place (`publish_bytes`); a registered version's ranks stay in the
  registry's report store, outside the repository.

### 2.3 Test cohorts

- **Format.** A supplied cohort uses the generated format: a JSON list of
  `{patient_id, phenotype_ids, disease_id}`, whose values are **integer graph node indices**.
- **No importer.** Nothing converts HPO or MONDO/OMIM/ORPHA identifiers from an external file
  into those indices. MyGene2 has no loader, no format and no download in this repository. The
  reference repository's preprocessing writes its diseases as MONDO ids, which matches this
  graph's disease nodes (`EVALUATION_COHORTS.md` §2).
- **No binding to a graph.** A supplied cohort records no graph digest. An index that is in
  range but belongs to a *different* graph or index order is detected nowhere.
- **No version label.** No such field exists for cohorts, or for workspaces.
- **Since M4 (merged as #126, 2026-10-17)** each of these is closed for test cohorts:
  `scripts/import_cohort.py` maps a `shepherd-cases/1` source (HPO phenotypes, MONDO diseases)
  against the graph a workspace manifest binds and publishes an immutable version with a label
  and a role, bound to the four graph digests and the dataset record, in a registry outside the
  repository (D6, as implemented in the contract's §4, "M4 as implemented"). OMIM and ORPHA
  ground truth, and real file formats, are §4.9's M4 questions 3 and 5. Workspaces still carry
  no version label.

### 2.4 WebUI and API

*As it stood at `1cab39f`, before M4 and M5.* Since M5 (#129) the WebUI has the two-level navigation
with Datasets, Training, Test and Models; the job runner has training and test jobs under one GPU
lock (`src/api/services/training_manager.py`, `src/utils/gpu_lock.py`); workspaces, checkpoints and
cohort versions come from the server's lists (`src/api/services/server_lists.py`); recorded results are
shown on Models, while the Diagnosis card shows a recorded-tests state. `docs/ARCHITECTURE.md` §11 is
the current map.

- **Tabs.** The WebUI has four: Training Console, Diagnosis, Runtime Settings, and **Model
  Management, a placeholder** that reads "Coming soon — will provide checkpoint listing and
  metrics comparison" (`src/webui/app.py:191-206`).
- **How the tabs reach the backend.** It is mixed:
  - the Training Console imports `training_manager` directly;
  - the Diagnosis tab calls the API over HTTP, at a hard-coded `http://127.0.0.1:8000` on
    `main` (`diagnosis_panel.py:44`; F1, fixed and merged as #119).
- **One job runner.** `training_manager` tracks one subprocess, with `train_model.py` hard-coded.
  It is not a general job runner.
- **Checkpoint listing.** The only listing route is `GET /api/v1/training/checkpoints`. No route
  lists checkpoints by workspace and architecture.
  - **Which directory.** It reads the training singleton's `checkpoint_dir`: the relative
    `checkpoints` until something sets it. A training start sets it, and so do two Training
    Console handlers, from values the request carries (`training_console.py:368, 510`). It
    looks at the top level only (`*.pt`), so under the per-architecture layout it finds
    nothing (`src/api/services/training_manager.py:88, 102, 448`).
  - **A second listing already exists.** The Training Console's resume dropdown
    (`_refresh_checkpoints`, `training_console.py:499-524`) lists by workspace and
    architecture through the same `get_checkpoints`.
  - **How it reads.** It loads every file with `torch.load(weights_only=False)` (`:464`). That is
    one of SPEC_4 §2.1's client-reachable deserialisation sites, reached through a
    client-influenced directory.
  - **Since M3a (2026-10-15)** two of these are done: the route and the resume dropdown list
    through one function over the run layout, `list_run_checkpoints`
    (`src/utils/checkpoint_paths.py`, M3a-2), and the Training Console's handlers no longer set
    `checkpoint_dir`; each file's record is read with `weights_only=True` (decision 10). The
    workspace is still the one the last training request or the console names, not one chosen
    among those the server lists, and the metadata read keeps no digest (BACKLOG 19.3); both
    stay with §6 step 5.
- **Diagnosis tab.** It has no checkpoint picker, only a free-text path and an architecture
  dropdown. **Since M4** its model status shows the loaded checkpoint's recorded test results,
  read-only, through `GET /api/v1/evaluations/loaded-model`.
- **Network exposure.** The launcher's default bind is `0.0.0.0`
  (`scripts/launch/shep_launch.py:17`), and the systemd unit keeps it while SPEC_4 item C1 is
  open. Gradio is mounted at `/ui` in the same app, and every UI callback is an HTTP endpoint.
  Anyone who can reach the port can therefore trigger any UI action, the Training Console's
  included. *Since M5-1 (2026-10-20):* the bind defaults to `127.0.0.1` and every operator
  control, in the API and in the dashboard, checks D8 (D8, "As implemented").
- **Authentication.** The API has none. `docs/working/results-review/SPEC_4_DEPLOYMENT_SECURITY.md`
  (normative, draft) classes reload, config and checkpoint inspection (C3), and training start
  and stop (C4), as **disable or protect**. The Gradio handlers call the managers directly, so
  protecting the HTTP routes alone would not cover `/ui`.

### 2.5 Protocol constraints already decided

From `docs/working/EVALUATION_COHORTS.md`:

- **EC §4.1.** A valid test cohort:
  - is frozen, versioned and digested;
  - declares its metrics and acceptance rules before the result;
  - is separated from training and from selection;
  - is access-controlled, *so that repeated inspection does not silently convert it into a
    selection set*. Condition 6 is "an operating rule for the institution, not a piece of
    software".
- **EC §4.2.** MyGene2 and the institutional cohort are **reported separately, never pooled**.
- **EC §5 item 5.** A cohort is identified by **digest and version label, never by filename or
  path**. Fetching a dataset by URL into a clinical system "would need its own review".
- **EC §6.7.**
  - "A control that changes a cohort's role is a protocol change, not a display setting."
  - A burned cohort "cannot be returned to untouched by a checkbox, a rename, or a new run
    label".
  - "A UI that permits the relabelling silently is worse than no UI."

## 3. Found while planning — outside item 14

These were not looked for, and each is from reading the code. They touch what item 14 builds
on. The owner authorised F1–F3 as one small change separate from this item, and it is on this
branch. F4 is a documentation fix, left to §6 step 4.

| | Finding | Evidence |
|---|---|---|
| F1 | **Under the systemd unit, the Diagnosis tab could not reach the API** (verified). The unit passes `--port 8264` after the launcher's default `--port 8000`, and uvicorn takes the last value. The tab calls port 8000. **The fix takes the address from one shared source**: an address the server accepted a request on. It adds no second hard-coded port and does not probe several | `scripts/service/systemd/shepherd.service:25`; `scripts/launch/shep_launch.py:17, 416`; `diagnosis_panel.py:44`. **Verified by running**: the launcher with the unit's arguments served 8264 and refused 8000. **Fixed in `d95965e`**: the address is recorded from each request's ASGI `server` field. Follow-up `fe44b8f`: self-calls bypass proxy settings, and a failed status read gives its real reason |
| F2 | **For checkpoints written by the current trainer, the loaded model's ranking metrics are never shown.** The pipeline looks for `mrr`, `hits_at_1` and `hits_at_10` in the checkpoint's `logs`. The current trainer stores its `val_`-prefixed validation dict there (`val_mrr`, `val_hits@k`), so only the losses appear. No trainer in this repository has written the names looked for | `src/inference/pipeline.py:934`; `src/training/trainer.py:723`; `src/training/callbacks.py:303`. **Fixed in `d95965e`, `88569e4`**: the ranking keys copied are `RANKING_SCORE_KEYS`, the list auto-selection uses, and the old names are not kept as a fallback |
| F3 | **The Diagnosis tab's model status is not refreshed when the page loads.** Its initial value is computed once, when the app is built, before the server is serving. A page opened later shows that build-time status until Reload is pressed; Reload does update it. `_on_load_status` is defined and never wired | `diagnosis_panel.py:719-722, 754-756, 909-913`. **Fixed in `d95965e`**: read on every page load |
| F4 | **EC §6.5 says the ledger key includes mode and tie policy.** The code keys on the semantics digest, which hashes both. A documentation fix | `EVALUATION_COHORTS.md` §6.5; `record_key` in `src/evaluation/sidecar.py`. **Fixed with M4 (2026-10-16)**: EC §6.5's "As built" states the key as the code has it |

## 4. Decisions

Each lists the options and a recommendation. **D3 was settled by the scorer policy** for Mode C
(for task models today: D3, "Today"); the rest are recommendations until the owner confirms
them. §4.9 gathers what is actually asked.

### Current rules (2026-11-09, `main` `db8ee5a`)

What holds today for measuring, keeping, registering and showing test results. D1–D8 and §4.9
below keep their reasoning and dates; where one of them says otherwise, this list is today's rule
and the decision's text is history.

*(2026-11-10: the Measuring, Data versions, Keeping and Registering items are as of research
comparison Stage 5a on `claude/research-comparison`, after this stamp; the rest of the list holds
as stamped.)*
*(2026-11-10: and, for a registered generated split, as of Stage 5b.)*
*(2026-11-10: the Registering, The ledger and Showing items, and the registration of the runs the
Data versions and Keeping items keep, as of Stage 6.)*

- **Measuring.** `scripts/measure_scorer.py --mode <protocol>` (`--mode` required) runs a protocol
  of `src/evaluation/protocols.py` (`PROTOCOLS`: `disease`, `gene`, `patients_like_me`,
  `kg_link_prediction`). A protocol
  is offered for what a model can do: it states what it needs of a model (the head it scores with,
  the representations and computation it reads, the inputs it supplies) and the data kinds it
  measures, and every consumer judges the model's one capability description, derived from its
  spec and carried by the listing (`src/models/bundle/capabilities.py`; `model_refusal`,
  `inputs_refusal`; research comparison Stage 3). Each task protocol takes a model carrying its
  task head and measures a patient cohort; `kg_link_prediction` takes any model whose LP head
  declares DistMult's scoring semantics (a base and every finetune; a head is judged by its
  semantics, never its name) and measures a KG edge set (research comparison Stage 5a; §8.1, "The
  KG link-prediction measurement as built"). Its name is not the model's task (K8-6a). One task scorer (`src/models/tasks/scoring.py`) serves
  validation, measurement and serving, one LP core (`src/models/bundle/lp_head.py`) serves base
  validation and the KG measurement, and one metrics module (`src/models/bundle/metrics.py`)
  serves validation and measurement; each protocol's evaluator is in
  `src/evaluation/task_measurement.py` (`TASK_RUNS`; metric schema 2 for the tasks, 3 for KG link
  prediction). The base message retired with its last caller: a base asked for a task protocol
  gets that protocol's reason, naming `kg_link_prediction`.
- **Data versions** (research comparison Stage 4, 2026-11-10, on `claude/research-comparison`).
  The registry (`src/evaluation/cohort_registry.py`) holds versions of three kinds, all read by
  its one reader, `resolve_version`: a supplied cohort, schema 1, which records no kind and is
  written as since M4; a KG edge set, schema 2, `kind` `kg_edges` (`scripts/import_cohort.py
  --kind kg_edges --from-checkpoint`), one part of a checkpoint's recorded edge split with its
  role (`train`, `val` or `test`) as given and its fixed LP pairs in a digest-bound file; and,
  since Stage 4b, a generated split, schema 2, `kind` `generated` (`scripts/import_cohort.py
  --kind generated`), one of a workspace's own generated splits with its role as given, its
  samples and split manifest copied byte for byte and its data identity the samples' digest, the
  split manifest's and split files' digests, the generation definition and the role. A supplied
  cohort's role is still never `train` or `val`. A KG edge set is measured by
  `kg_link_prediction` only, and a task protocol refuses it; `--training-evidence` is refused for
  it (R10 is a supplied version's; its run records its exposure instead). A
  generated split is never presented as a supplied cohort, nor as test unless its role is test.
  Since Stage 5b it keeps the workspace's functional gene fixture of its split (record and rows,
  byte for byte and digest-bound, with a counted `task_fixture_samples`) when the workspace
  holds one of its build, and is measured with `measure_scorer.py --cohort` by the task protocols
  the model's capabilities admit, through the same evaluators as `--split`: disease over its
  samples, gene and patients-like-me over the fixture it keeps (refused, as a stated data gap,
  on a version that keeps none or whose fixture holds no row). Its manifest records `cohort_kind`
  `generated`, the version's block and its role as the split; no R10, and `--training-evidence`
  is refused (its relation to training is its allocation's). The job runner chooses R10's
  evidence once by the version's kind (Stage 7, `training_manager.evidence_choice`, the rule
  `protocols.takes_training_evidence`): a supplied cohort's run takes the evidence setting's
  directories, and a KG edge set's or a generated split's run takes none and does not need the
  setting, so its Test-page run starts whatever the setting says. Its report is kept in the version's report store and
  registered as any kept report is (Stage 6). A generated test role cannot be imported today (the
  generator writes train and val).
  Reports measured with `--split` stay as they are, unregistrable, with no identity made up. Every
  version names its dependencies by content (`version_references`), never by path, and a missing
  one is a state (`check_references`).
- **Keeping.** Every valid result of every real execution is kept as its own report (policy
  rev 16), a run that repeats another's conditions included; a generated split's report never
  replaces an earlier run's (K8-6r.4), at `--output` or, for a registered generated split, in a
  new run directory of its version's report store. A KG edge set's run keeps its actual outputs
  beside its report (research comparison F4): `scores.bin`, each pair's raw scores and state keyed to the
  pairs file's rows, written before `report.json`, which names it by digest and row count and
  carries the run's exposure block.
- **Registering.** One writer, `register_report` (`src/evaluation/registration.py`), by the verified
  run (K8-6r.2): the same run with the same bytes answers `already_registered` and writes nothing;
  the same run with other bytes is refused; any other run gets its own record. Differences between
  runs are described, never used to refuse (rev 16). A kept report of a registered version of
  any kind is registered (research comparison Stage 6): `measure_scorer.py --record`, or the
  register-later command every run on a registered version is offered
  (`record_evaluation.py --report`). Its record is built per data kind through one function
  (`sidecar.build_record`): a supplied cohort's exactly as before (its cohort block, R10); a KG
  edge set's with its own cohort block (view, split, message-passing graph, pairs, counts with
  their units), no R10, the run's counts and each metric's status (`measured`) and the run's
  exposure block as written, with its definition version and sources (`exposure`, F4); a
  generated split's with its role and generation identity (split manifest and split files by
  digest, generation definition, allocation, the gene fixture it keeps) and its counts with their
  units, no R10. The key fields keep their names and meanings (`cohort_role` the version's role,
  `cohort_digest` its manifest's digest); the exposure is outside the condition-group comparison,
  and `measured` is compared by its facts only (its counts and each metric's status and
  denominator count, never the words of its units and reasons). A report whose exposure names
  another checkpoint or version than it measured contradicts itself and is refused; nothing else
  of the exposure is checked, since it is never a gate. A report measured with `--split` is still
  refused, with its sentence: it has no registered version.
- **The ledger.** Schema 4 (`src/evaluation/sidecar.py`, `LEDGER_SCHEMA_VERSION`). Schemas 3 and 4
  are read as written, and reading never rewrites a file; schemas 1 and 2 are refused. The first
  registration into a schema 3 file writes schema 4. One registration at a time per ledger, and one
  append at a time per usage-history file (K8-6r.1). Records of every data kind sit in one file;
  the record's own `cohort.kind` tells them apart (research comparison Stage 6). A reader older
  than Stage 6 lists a KG edge set's or a generated split's record as unreadable, record by
  record, and its writer still appends other runs beside them (checked against `2da28cf`).
- **Showing.** One reader, discriminated by data kind (`src/api/services/record_views.py`,
  `read_records`; in the route until research comparison Stage 8), behind the API's
  loaded-model route, Models, `record_evaluation.py --show` and the results service, and, for
  a kept report registered or not, the Test page's Result (its kind's result view,
  `result_view`, since Stage 8b, every field but the metric values read from it; a record it
  cannot read is shown with its reason, not as a result; a supplied cohort's R10 and a KG edge
  set's and a generated split's lines in one rendering with Models' and Models › Results'):
  each record as its kind's view (`RecordView` for a supplied cohort, unchanged;
  `KgEdgesRecordView` with its exposure view; `GeneratedRecordView` with its generation
  identity). A record of a kind this build does not read is listed with its reason, naming the
  field and never its value, and hides no other. Models shows results with their exposure (O8 ii),
  a KG edge set's through the one display for every mode; R10 is shown for a supplied cohort only,
  and a KG edge set's "held out" is scoped to the recorded graph use, never a patient cohort's
  holdout. A KG edge set's exposure is read apart from its result: a block this build cannot
  read as its view is shown as "exposure not recorded" with the reason (fields named, never
  values) beside the result; only an exposure naming another checkpoint or version makes the
  record unreadable. Models lists every kind and role under "Recorded results" ("Recorded test
  results" before), never calling a train or val result a test. No view carries a case id, a
  server path or R10's evidence paths, and a KG edge set's exposure reason and caveat stay in the
  ledger.
- **Kept reports of retired modes.** Kept Mode C and D reports are read by the shared readers,
  shown by the one display for every record and registered by the general rules under their own
  mode (rev 15; K8-6c, K8-6e.2). A record a reader cannot read is listed with its reason, never
  counted as a result and never hidden (K8-6e.1).
- **R10.** Every measurement of a supplied cohort version records R10; one of a KG edge set or a
  generated split records none, and its run is given no evidence directory (the job runner's one
  choice by kind, research comparison Stage 7). An unverifiable cell never reads 0, and a scope found
  nowhere while a place could not be looked in is `search_incomplete` (K8-6r.3, `082f90b`;
  extended to optional evidence directories in the K8-6 completion review, `af3a8a9`).
- **Ordering and comparing.** Nothing is ordered by test score (By test score retired in K8-6d;
  Models offers Newest first and By family). Automatic checkpoint selection never reads test
  results (`.import-linter.ini`, `selection-ignores-test-results`). The owner set the direction on
  2026-11-09: comparing, querying and exporting results (`BACKLOG.md` 63, N3), for any models,
  datasets or environments, with a default order or the figure per task proposed when needed.
  Different tasks' metrics are never read as one scale. Since research comparison Stage 8 (on
  `claude/research-comparison`, not merged), one read-only results service
  (`src/api/services/results.py`) reads every kept report and every readable ledger record, and
  `scripts/export_results.py` exports them as CSV or JSON, one row per result and metric, each
  protocol's metrics under their own names, never ordered by a metric. Research › Models ›
  Results (Stage 8b) shows the same rows for the selected model's family or the workspace (the
  workspace's with every result found in no listed workspace, which either scope counts, so
  none is hidden), one table per protocol newest first by run time, compares up to five side by
  side (differences only by default; values as recorded, no computed difference, each metric
  row one protocol's) and exports the chosen or shown rows through the same serializer,
  uncapped; each of its
  handlers asks D8 first, since reading the results opens every workspace's checkpoints. A
  default order for task records stays the owner's.
- **Who may act.** D8's one check governs every operator operation (`src/utils/operator_access.py`).
  *(2026-11-16, UI-06:)* its first condition, the deployment mode, is an explicit
  `SHEPHERD_DEPLOYMENT_MODE` (exactly `M1` enables; any other value is read-only and never
  upgraded), else the local start's default: `M1` when the launcher's `--local-entry` (the
  desktop entry, `launch_shepherd.sh`, `launch_shepherd.cmd`) set `SHEPHERD_LOCAL_ENTRY=1` for a
  loopback bind; else read-only. The request checks that follow are unchanged and apply to every
  control; no route skips them.
- **Where the data locations come from** (2026-11-16, UI-06; the owner withdrew M5-1's
  "environment only" rule). The workspaces root, the registry, the intake directory and the
  evidence directories are read at each use through one read point
  (`src/config/server_settings.py`, `_resolve`): an explicit environment variable (a start-time
  setting, which wins), else the applied value of the saved settings file chosen in Settings ›
  Data locations (`src/config/deployment_settings.py`, outside the repository), else nothing:
  the feature is off with its reason, never a default path. A saved value is checked by the same
  rules as an environment value, at each read. Every write is an operator control under the
  file's lock (`src/utils/settings_store.py`); Apply changes what is in use only while no job and
  no holder of the old GPU lock could be using the old locations, and never applies a location
  the applying service's own start-time setting sets to another value (it stays pending until a
  start without that setting; T03 review, 2026-11-16). The service, a command of the
  same account and a job the service starts read the same applied values; the workspaces root
  stays the GPU lock's one name. One view of them all: Settings, `GET
  /api/v1/settings/deployment` and `scripts/deployment_settings.py show`
  (`src/utils/deployment_view.py`).

### 4.0 One path per concern

The project is moving from older paths to newer, verifiable ones. In that transition, a
compatibility layer easily becomes a second path that has to be kept working and kept agreeing
with the first, although only the newer one will be used. This item adds none:

| Concern | The one path | Not used for it here, and not added alongside |
|---|---|---|
| Producing a test number | `measure_scorer.py`, Mode C | Mode D, which measures the legacy behaviour and is a separate item |
| Scoring | one implementation of the pool, the cosine, the candidate universe and the tie rule, shared by Mode C and B-1 (D3). Only the cosine is shared today | a test-only scorer; two pools |
| Resolving a test cohort | the cohort registry (D6): one resolver locates a cohort's file, and both the digest recorded and the samples scored come from that file (§5) | the loose `<split>_samples.json` supplied path, which was located twice, by `resolve_cohort` and by `read_samples` (removed in M4) |
| Recording | ledger schema 3 | a reader of schema 1 or 2 inside schema 3 code (§5) |
| Running a job | one job runner, made by reshaping `training_manager`; the Training Console moves onto it | a second process manager, or a runner extracted around the old one |
| Listing checkpoints | one listing function behind the existing route and the Training Console's resume dropdown, upgraded: by workspace and architecture chosen among those the server lists, with a safe metadata read (§5) | a second listing path |
| A checkpoint's validation ranking score | `RANKING_SCORE_KEYS` and `ranking_score_detail` | a second key list (F2 removed one) |

*(2026-11-09: the table is revision 2's. Today's paths are §4, "Current rules": `measure_scorer.py
--mode <protocol>`, one task scorer (`src/models/tasks/scoring.py`), and ledger schema 4, whose one
reader reads schemas 3 and 4. Mode D was removed in K7 and Mode C in K8-6a and K8-6b; B-1 is not
built.)*

**Existing paths are changed to fit, not worked around.** Where an existing path has a defect or
a shape that does not fit, it is upgraded, and the new module is built for the upgraded path. A
new module is not bent around an old one's limits.

A compatibility reader is added only where a file that must stay readable actually exists. It
then states the condition for removing it.

### D1 — Where a test result lives

| Option | Consequence |
|---|---|
| Inside the `.pt` | Changes the checkpoint's SHA-256. Every record, evidence file and citation of that model then points at bytes that no longer exist (EC §5 item 4) |
| In the file name | The current practice, and what the owner wants to replace |
| **Beside it, in the existing ledger** | Bound by checkpoint and cohort digest; survives a rename; contradictions refused; already built |

*(2026-11-09: since K8-6r.2, policy rev 16, a run's registered report is sealed: the same run offered
with other bytes is refused, and a different result from another run is its own record. §4,
"Current rules".)*

**Recommendation:** the ledger. The file name stays as it is; a display name can show the score
without becoming the record.

### D2 — What tamper resistance is claimed

- **What digest binding gives:**
  - a result cannot be moved onto another model or cohort without the mismatch showing;
  - a rename cannot detach it;
  - a second, different number for the same measurement is refused. *(2026-11-09: since K8-6r.2,
    policy rev 16, a run's registered report cannot be replaced: the same run offered with other
    bytes is refused, and another run's different number is its own record. A record written before
    each run had its own record (schema 3, and schema 4 before its run-identity boundary) names no
    run, so this check does not cover it.)*
- **What it does not give.** Anyone who can write the directory can edit `evaluations.json`.
  `PLAN_ONTOLOGY_PHASE2.md`'s rule applies: *a digest is not a signature*.

**Settled (owner, 2026-10-06):** state the limit and claim only binding. The threat this stage
addresses is misalignment between stages, not a malicious account holder. Keyed signing (HMAC
or asymmetric), an append-only log and a hash chain are out of scope. The claim boundary is the
contract's §6.

### D3 — What a test result measures: settled by the scorer policy

**Today (2026-11-09).** A test result is a task protocol's measurement (§8; §4, "Current rules").
The disease protocol ranks every disease of the model's graph view by the disease head
(`-||z_d - z_P||^2` on L2-normalised projected vectors), ties by average rank (`average-rank/v1`),
and reports metric schema 2: pooled and macro readings, coverage and the conservative reading
(`src/evaluation/task_measurement.py`, `src/models/bundle/metrics.py`). The policy's statements 1
and 3–6 bind the new disease ranking (rev 12). **Proposed, not approved (the owner, then the
institution):** rev 11's revisions of statement 2 (raw cosine), gate 1's comparison and B-1's scope,
and rev 12's replacement of gate 1's B-0 prerequisite by the task models' own effect evaluation.
Until approved, statement 2 and gate 1 stand as written; they bind the clinical switch, not research
implementation (rev 11). The open decisions: the policy's §2.1, "Who decides what", and
[`scorer-retraining/README.md`](scorer-retraining/README.md), "Who decided what", "Not decided here,
and open". This engineering rule approves nothing for clinical use. *The rest of D3 is history
(revision 2, 2026-10-02, to K8): Mode C as the policy settled it (retired in K8-6a and K8-6b), its
labels (K8-6e.2) and Mode D (removed in K7). "What it does not claim" still holds for the paper's
cohort.*

Revision 1 offered Mode C as the model-only fallback and asked whether acceptance needed the
served ranking. That framing was wrong. A test examines the network itself (§1), and the
institution has already said what the network's disease ranking is.

**The task, stated exactly:**

- **Ranked:** every disease node in the graph, for each patient (statement 3).
- **Score:** raw cosine between the masked-mean pool of the patient's phenotype embeddings and
  the disease embedding (statements 1–2). Embeddings come from one full-graph forward pass, as
  in serving.
- **Order:** by score, descending; ties go to the lower global disease id.
- **Ground truth:** the patient's disease node. A truth that is not a disease node in the graph
  cannot be ranked, so it is handled at import (D6), never inside the measurement. Mode C treats
  absence as fatal.
- **Metrics:** the authoritative family that `measurement.py:_authoritative` computes —
  `untruncated_mrr`, mean rank and hits@1/5/10/20/50/100. Which of them, if any, carries an
  acceptance rule is declared before the first result (EC §4.1, and §4.9 question 1).

**This is Mode C**, and it is the primary score this item records, not a substitute for
something else.

**What is not in it:**
- **SP.** Statement 4a forbids SP from admitting, excluding, reordering or rescoring a disease
  candidate. Statement 5 allows it only as an optional analysis after ranking.
- **The BFS discovery gate**, which statement 3 removes.
- **Patients-like-me** (the paper's Eq 16) and **causal gene discovery** (Eq 14, the paper's
  only SP fusion). These are other tasks with their own measures, outside this item.

**How it is labelled.** Everywhere a result appears it reads "disease ranking by the model,
approved scorer policy (Mode C)", with the cohort's role and version. Until B-1 lands, the
Diagnosis tab still ranks by the legacy mixture behind the BFS gate. While that holds, the
label adds that the tab's current ranking differs from the measured one. The note goes when
B-1 ships.

**One scorer, not two.** The number is meant to describe what the Diagnosis tab shows once B-1
ships. That holds only if B-1's production scorer and Mode C share one implementation of the
pool, the cosine, the candidate universe and the tie rule. Today only the cosine is shared
(§2.2):
- **the pool is two implementations.** The served one clamps an out-of-range index, and Mode C
  validates ids and refuses one. Under §4.0's rule the served path adopts Mode C's id
  validation: the clamp is the defect, and Mode C's rule is the one to keep;
- **the universe and the tie rule** live in `measurement.py`;
- **two more served-path behaviours** that Mode C does not share must also be settled:
  - the disease-index clamp (`src/inference/pipeline.py:1536` at `1cab39f`), which an
    all-disease universe removes;
  - the silent drop of phenotypes the graph does not map (`pipeline.py:1509-1513` at
    `1cab39f`). The clinician should be told about it, rather than having the ranking scored
    around it.

This is recorded as a **constraint on B-1**. It is not built here. **Designed (Batch 2,
2026-10-26):** `results-review/SPEC_1_RESULTS_REVIEW.md` §2.2 puts the shared boundary in
`src/inference/scoring.py` (one composed `score_patients`, `canonical_ranking` moved there, the
clamp replaced by a refusal; *2026-11-08: that module was removed in K8-11, and the one task scorer
is `src/models/tasks/scoring.py`, policy rev 17*) and settles the second behaviour: an unknown
phenotype is dropped and
always stated, never scored around silently, and a graph node with no tensor row is refused. The
statement above that the drop is "silent" was already only half true at `60feb6d`: a phenotype the
graph lacks is dropped with a warning and listed in the result's phenotype account; a graph node
with no tensor row is the silent case.

**What it does not claim:**
- **The paper's number.** Statement 2 is interim. The paper's disease scorer is a squared
  distance (Eq 18), not cosine. If retraining changes the scorer, `score_semantics`, which is in
  the semantics digest, keeps old and new results apart.
- **The paper's cohort.** A MyGene2 snapshot taken from the public pages need not be the cohort
  the paper evaluated (N = 146 in its deposit). The version label records which one was used.

**Mode D** measures the legacy served behaviour: it is policy gate 1's comparison with Mode C. Its
C→D difference is joint (candidates, score and tie policy at once); it separates them only through
derived readings on the formal C side's scores, one change at a time
(`scorer-measurement/PLAN_B05.md` §5). It is a separate item and **not a prerequisite** for
this one.

### D4 — Ordering by test score

**Today: retired in K8-6d (`3ed3938`, 2026-11-06).** Nothing is ordered by test score:
`src/evaluation/ordering.py`, `SHEPHERD_ORDERING_ROLES` and `role_offers_ordering` are deleted, and
Models offers Newest first and By family (`src/webui/components/models_page.py`). What stands:
automatic selection never reads test results (below), and the usage history keeps `test_run` and
`registered` entries; kept `model_load` entries are read as written, and none is written now
(`src/evaluation/report_store.py`). Ordering or comparing task records: the direction is set
(comparing, querying and exporting results, `BACKLOG.md` 63, N3), and a default order and the
figure per task are the owner's, proposed when needed (§4, "Current rules"). *The rest of D4 is
history (revision 2, 2026-10-02, built in M5, to K8-6d).*

A list ordered by test score invites choosing by it. A cohort used to choose stops being an
independent test (EC §4.1 condition 6, EC §6.7). The owner asked for ordering as an advanced option,
so the aim is to make that use visible and comparable, not to forbid it.

**Proposed rules:**

- **Only comparable numbers are ordered together.** Ordering is by one metric over records of
  one cohort version and one **scoring semantics**.
  - **Scoring semantics is narrower than `measurement_semantics_digest`.** That digest also
    covers the batch formation (and, before R2, the seeds) and the numerical regime,
    `software_revision` included (`REGIME_FIELDS` in `sidecar.py`). Grouping by it would split
    the list at every
    commit, so checkpoints tested at different commits could never be compared.
  - **Scoring semantics is a named list of seven fields,** the ones that say *what* a Mode C
    test computed: `mode`, `cohort_kind`, `candidate_construction`, `score_semantics`,
    `model_construction`, `canonical_tie_policy_version` and `metric_schema_version`.
  - **Four groups are left out:**
    - the seeds and batch formation (since R2 only `batch_size` remains);
    - the numerical regime (the rest of `REGIME_FIELDS`);
    - the sampler and loader fields. Mode C records these from loader defaults but does not
      use them (before R2), so a changed default must not split the group;
    - `legacy_truncation_k` and `legacy_tie_policy`. They are constants on every manifest
      (before R2) that only Mode A's legacy ranking reads, so for the same
      reason: they would split every group when the oracle's surface retires.

    Since R2 the manifest carries neither the sampler and loader fields nor the two `legacy_*`
    fields, so those two exclusions are moot; they stay here as the reason for the list.

    The graph needs no field of its own, because a cohort version is bound to one graph
    (D6). The regime is shown on each row, and a row whose regime differs from the rest is
    marked. A CPU run is such a row: a different key (§5), in the same group, marked.
  - **Labels say why a checkpoint is not ordered.** One with no record on this cohort version
    is listed after the rest as "not tested on this cohort version". One whose records are
    all under other scoring semantics is listed as "tested under different scoring
    semantics". Neither is interleaved by a number that is not comparable.
- **One number per checkpoint, chosen by a fixed rule.** A checkpoint can have several records
  in one group, from re-runs after commits or under a deterministic regime. Ordering uses:
  - the first registered record from a deterministic regime, if there is one;
  - otherwise, the first registered record.

  The others are shown beside it, with any difference marked.
  - **Contested means not ordered.** If the record the rule picks is contested (D5), the
    checkpoint is listed as "contested — not ordered". The next record is not promoted, so
    contesting a score can take a checkpoint out of the order but cannot put a better number
    in.
  - **A deterministic record takes precedence by a declared protocol choice.** A later
    deterministic record takes precedence over an earlier non-deterministic one. This is a
    display rule declared in advance, not a claim that the deterministic number is more
    accurate. Another environment can give another deterministic number: the key does not
    record every hardware condition (contract §5.3). Otherwise a later re-run cannot replace an
    earlier score.
  - **The same limit as D5.** Contested status comes from the report store, so ordering reads
    the ledger and the report store's contested status, and carries D5's limit: it rests on
    plain files.
- **Auto-selection never reads test results.** `select_auto_checkpoint`
  (`src/utils/checkpoint_paths.py`) stays on validation under every option. *(2026-11-09: the
  rule still holds; the function is `select_auto_run_checkpoint` since M3a-2.)*
- **The cohort's usage history is kept.** It holds:
  - every run and every registration against a cohort version;
  - every model load made from a list ordered by that version's score.

  Nothing removes an entry: not a rename, re-map, relabel or "baseline" label. The history
  makes use for selection visible; it does not pretend to prevent it.
- **Per role.** Ordering is offered for research roles, MyGene2 among them. *Since 2026-10-19
  (§4.9 question 1):* by the cohort version's declared purpose, its role, never by the source's
  name; a MyGene2 cohort offers ordering only when its role declares that purpose. For the
  institutional acceptance role, ordering by its score *is* selecting by it.
  **Recommendation:** off by default there, unless the institution decides otherwise (§4.9
  question 1).

**As implemented in M5-1 (2026-10-20), backend only:** `order_by_test_score`
(`src/evaluation/ordering.py`) is one pure function over ledger records of one cohort version
(its manifest digest) and one scoring-semantics digest. It is offered only for a role the caller
passes from `SHEPHERD_ORDERING_ROLES`, and never for `institutional_acceptance`, even when listed.
The fixed rule (`chosen_record`) takes the lowest registration sequence among records with
`regime.deterministic_algorithms` true, else the lowest overall. A record whose sequence or flag
cannot be read is not picked around. A pick whose key is contested, or whose state cannot be
checked (`StoreScan.state`, D5), is listed as not ordered, and the next record is never promoted.
Mean rank is lower-better and ties share a position. One digest with records in two ledgers is
not ordered. A row whose regime is not the most common one is marked. A record on the version
naming another role than the caller's stops the ordering, and each candidate names its ledger
(review, 2026-10-20). The usage history is `<version>/reports/usage.jsonl`
(`src/evaluation/report_store.py`), append-only. The measurement appends each run after its
report is published, before its outcome file, `register_report` each registration that wrote a
ledger, and `record_model_load` serves M5-2's Load from an ordered list. Automatic selection is
kept away from the ledger by the import-linter contract `selection-ignores-test-results` (direct
imports of the reload route and `checkpoint_paths`) and a behavioural test. Model Management and
the Load control are M5-2's (done: §6, "M5's boundaries", Model Management as implemented).
*(2026-11-09: retired in K8-6d, `3ed3938`; D4's opening paragraph.)*

### D5 — The checkbox, reports and records

> **Note (2026-11-07, K8-6r.2, policy rev 16).** The blocking rules below are history. A key whose
> runs disagree no longer blocks anything, and "cannot be checked" refuses nothing: every valid run
> is registered as its own record, naming its run (`run_id`), and runs under one key that differ
> are kept and described ("runs under these conditions differ"), in neutral words; the pages mark
> the difference in amber with "— investigate" only when the group records deterministic
> algorithms on, so its runs were expected to agree. The state names `uncontested`, `contested`
> and `cannot_be_checked` stay as values that only describe. A registration reads only the run it
> registers. The ledger is schema 4 since then (schema 3 is still read; §5's schema-3 passages
> are history too). The current rules: `docs/DISEASE_SCORER_POLICY.md` rev 16 and
> `deployment-guide.en.md` §4.9.
>
> *(2026-11-09: today's rules are §4, "Current rules". The owner's semantics just below still
> hold; from "Repeat runs that disagree" to the end of D5 the text is history to K8-6r.2
> (`f74db89`; the amber rule `9dc8c36`), and D4's fixed rule retired in K8-6d.)*

The owner's semantics, followed as stated:

- **Every run keeps its report**, checked or not. The report is the measurement's full output:
  manifest, metrics and counts. It is stored with the cohort version it ran on, and the UI
  never deletes it.
- **Checked.** When the run completes, its report is registered in the ledger automatically.
- **Unchecked.** The report is kept and not registered. The operator may register it later from
  the Test tab, as a **whole report**.
- **"By hand" means choosing which report, never what it says.** No metric is typed, edited or
  copied in by hand.
- **Registration takes a report from the registry's report store only** (the reviewer's decisions, relayed by the owner, 2026-10-19).
  Checking for disagreeing reports under the key needs the store, which an outside copy cannot
  give, so `--record`, the Test tab and `record_evaluation.py --report` all go through the one
  registration function on a report the store holds. Its place in the store is not taken as
  proof: the source is located through the registry's own structure and refused when that
  cannot be established, never guessed and never falling back to a copy; the digest,
  checkpoint and cohort checks all stay; and a registry moved as a whole still works once
  `SHEPHERD_REGISTRY` names its new place, so no original absolute path becomes a permanent
  identity. A copy can still be shared and read; it is not an entry point for registration,
  since only the deployment's registry, the one `SHEPHERD_REGISTRY` names, is (compared by
  resolved path; the M5 review's P2-7, 2026-10-22). No database, signature or second writer is added.
  This narrows M4's `record_evaluation.py --report`, which accepted a report anywhere.
- **No status gate.** Revision 1 required a candidate→baseline promotion before recording; that
  is dropped. A cohort version is usable once it is imported and verified. "Baseline" may be
  shown as a label. Setting it writes no data and clears no usage history.

**Repeat runs that disagree.** Under a non-deterministic CUDA regime, two runs under one key can
differ (§2.1). So can two runs under one key on different hardware: the key records the device
string, torch and CUDA versions and the determinism flags, but not the GPU model, driver or
cuDNN version. The contract's M4 adds those facts to the report (contract §5.3).

- **Evidence is never lost.** Every report is kept, so refusing a registration loses nothing.
- **A disagreement is flagged.** When reports under one key disagree, the Test tab marks the
  key "runs disagree — investigate" and shows which fields differ.
- **Within one key, picking the best run is prevented.** While a disagreeing report exists
  under a key, registering any report under it is refused, checked or unchecked.
- **A disagreeing key stays blocked, by design.** Two numbers were obtained under one
  identity, and registering either would be choosing between results. An investigation adds a
  recorded note: who, when and what was found. The note is kept in the report store with that
  key's reports, not in the ledger. It deletes no report, and it does not lift the block.
- **Across keys, the choice is made visible rather than prevented.** Mode C consumes no
  randomness, so its seeds, shuffle and worker count did not change what it computes; since R2
  the manifest records none of them.
  - **Batch size and code changes can.** They move numbers at floating-point level: with the
    repository's own pool and cosine, batch size 1 against 32 differs in the seventh decimal.
    A code change can move them further while `model_construction` stays the same.
  - **All of these are key fields** (`SEMANTIC_MANIFEST_FIELDS`), so a re-run under another
    batch size (before R2, also another seed), or after any commit, is a new key. Two rules
    keep that from becoming a way round the block:
    - **the job runner fixes the inputs a test run has no reason to vary:** the batch size
      (since R2 the CLI takes no seed and no worker count), and the device, which is the
      deployment's own with no fallback (§5). Only the deterministic setting is selectable,
      and it is recorded;
    - **D4's fixed rule** picks one record per checkpoint, and later records in the same
      group are shown beside it with any difference marked.
- **The way forward is a deterministic re-run.** `deterministic_algorithms`,
  `cudnn_deterministic` and `cudnn_benchmark` are in the semantics digest
  (`SEMANTIC_MANIFEST_FIELDS`).
  A run under deterministic settings is therefore a different key. A single deterministic run
  is registrable.
  - **A second one that disagrees with it calls for investigation under the recorded
    conditions.** Compare the environment facts first. It is not presumed to be a code
    defect.
  - **What deterministic mode does, and does not do.** It guards against known
    non-deterministic operations; it does not certify a number, and PyTorch promises
    reproducibility only on the same platform, device and versions
    (https://docs.pytorch.org/docs/stable/notes/randomness.html).
  - **There is no automatic fallback.** If deterministic execution is unsupported on the
    device, the run reports that it could not complete as requested. It does not change device
    or mode to finish.
  - **The switch.** `measure_scorer` records these settings but has no switch to request them;
    phase 2 adds one (§6).
- **If deterministic execution is not possible** for an operation the run needs, the key stays
  contested. The Test tab shows every report's values for it, and no single number is
  registered.
- **A record registered before the disagreement appeared** stays, marked contested wherever it
  is shown, with the note.
- **The block rests on plain files.** Reports, notes and the usage history are files in the
  workspace, and deleting a disagreeing report lifts the block. The tools refuse; they do not
  make the refusal tamper-proof (D2).

**The duplicate rule, a ledger change.** Today, re-registering an identical measurement from a
report whose bytes differ is refused (§2.1). The proposed rule:

- **Two records under one key are duplicates when every field agrees except those shown to be
  non-semantic.** Today that is exactly one field, `source_artifact_digest`. The key fixes
  everything else that describes the run:
  - the mode, the tie and metric versions and the cohort block are in the semantics digest;
  - so are the runtime block's fields, or `device` implies them.

  What is left to compare is the results: `metrics`, `n_ranked` and `n_ground_truth_absent`.
- **A duplicate keeps the first record** and adds the new report's digest to that record's list
  of corroborating reports.
- **Anything else is refused**, as now.
- **The split is checkable**, as the semantics list is (`SEMANTIC_MANIFEST_FIELDS`). A test
  lists the record's fields, and fails if a new one is in neither the compared set nor the
  excluded set. Schema 3's new fields (§5) are classified the same way when they are added. The
  list of corroborating reports is excluded by its nature.
- **Records of different schemas never meet.** A schema 3 ledger holds only schema 3 records
  (§5). The rule always compares two records of one schema, so no field is ever missing on one
  side.

This changes the ledger's semantics and gets its own review.

**As implemented in M4 (ledger schema 3):** the key stays the four fields, with `cohort_digest`
now the registered version's manifest digest. The compared fields are
`RECORD_COMPARED_FIELDS` (the scoring-semantics digest, the seven scoring fields, the twelve
regime fields, the cohort block, `metrics`, `n_ranked`, `relations`, `dataset_record`); the
excluded ones are `RECORD_EXCLUDED_FIELDS`, each with its reason (`r10`, `environment`,
`source_artifact_digest`, `corroborating_reports`, `registration`). `n_ground_truth_absent` is not
carried: it is 0 in every written report. The same report again is a no-op; another report
agreeing on every compared field is added to the first record's corroborating reports; anything
else is refused, naming the fields that differ. A corroborating report does not update the
record: the record keeps its first report's R10 and environment, and when the later report's
differ, the registration says so in one sentence naming the report that keeps them. The
disagreement block, contested states and investigation notes are phase 2.

**As implemented in M5-1 (2026-10-20):**
- **Registration from the store only.** `register_report` (both entry points) finds the version
  from the report's resolved path, `<registry>/versions/<label>/reports/<run id>/report.json`,
  and resolves it (`locate_store_report`). It then requires the report's cohort block to equal
  `cohort_version_block` of that version, and the run directory to be named for the measured
  checkpoint. A copy elsewhere, or a path off that structure, is refused before it is read,
  saying to register the store's original. The
  digest, checkpoint and ledger checks are unchanged.
- **Only the deployment's registry** (the M5 review's P2-7, BACKLOG 37; implemented
  2026-10-22, its core issue checked by the reviewer's incremental review of `2887506`,
  2026-10-23). A copy of the whole registry holds the same bytes in the same
  structure, so it used to register too, with its own usage history and its own block. Now the
  registry a report's path names must be the one `SHEPHERD_REGISTRY` names, both resolved
  (`server_settings.deployment_registry_refusal`; never device and inode, which can be 0 for
  every file on some Windows volumes): `locate_store_report` checks it before anything in the
  registry is read, and `register_report` refuses otherwise with `NotFromTheDeploymentRegistry`,
  the Test page, `--record` and `record_evaluation.py` alike. Unset, every registration is
  refused saying to set it as the service's environment sets it. A link to the deployment's
  registry is that registry; the same directory reached through a bind mount resolves elsewhere
  and is refused, the message naming the path to use. A registry moved as a whole registers once
  `SHEPHERD_REGISTRY` names its new place. **`measure_scorer.py --cohort` measures only there
  too**, refused before the GPU lock, the device or any input (D7: every run on the acceptance
  cohort is in its usage history, D4), so the "cannot be registered later" cases are gone.
  *Since the review of `8242b47` (EB-2 of the root-cause round; implemented, its incremental
  review next):* the root checked is the root the run reads and writes through
  (`_refuse_another_registry` returns it and `main` passes it to the run), so a `--registry`
  link retargeted while the lock is taken or the device starts cannot move the measurement, its
  report or its usage-history entry into another directory. `--record` whose deployment
  registry stops being the one `SHEPHERD_REGISTRY` names during the run (that link retargeted)
  offers no register-later command. The command line reads the variable from its own shell, so
  a command run with it set to another directory on purpose uses that one: the rule catches a
  registry reached by mistake, as D2 says of the store's other rules, and is not tamper-proof.
  *(2026-11-16, UI-06, `dd5f162`..`97824cd`: the deployment's registry is `SHEPHERD_REGISTRY` when it is
  set, else the Results registry saved in Settings › Data locations, which the command line of
  the same account reads too, so a fresh shell of that account is no longer refused for want of
  it; with neither set, the refusal says to choose it there or to set the variable for the
  command to the service's value. "Current rules" above, "Where the data locations come
  from".)*
- **The report that was shown** (the M5 review's P2-1; implemented 2026-10-22, not yet
  reviewed). `register_report(..., expected_report_sha256=...)` compares the digest shown on
  the one read it registers, before the bytes are decoded (M4's compare-before-parse,
  `read_report`), and refuses other bytes, another valid report or damaged ones, with "… is not
  the report that was shown … select it again", nothing written; the Test page's Register passes
  the digest it showed and the settings it found the report by. Since round 3 of the review
  fixes (F2, implemented) that read is the page's only one and its comparison the only judge:
  the page no longer reads the report first, and the ledger's place comes from the same read.
  So a swap is refused when it lands before that read (before the click, or when the page has
  found the report, `resolve_report` returning) and registers the bytes shown when it lands
  after it: the reviewer's reproduction swaps the file when `ledger_checkpoint` returns, which
  since F2 runs inside the registration after its one read (the placement passed in), and the
  record names the digest shown, the replacement never recorded. Refusing there would need a
  second read, a second judge. That reproduction as written therefore expects a refusal it no
  longer gets; the same swap at `resolve_report`'s return is refused in the registration's
  words, nothing written (both in
  `test_the_reviewers_swap_is_refused_before_the_one_read_and_registers_the_bytes_shown_after_it`).
- **The block.** `scan_report_store` builds every stored report with `build_record`, groups the
  records by `record_key` and compares them with `differing_fields`, the comparison
  `append_record` now uses too. A contested key refuses every registration under it
  (`RunsDisagree`), the same report again included. A key that cannot be checked is refused too
  (`DisagreementNotChecked`): an unreadable report, a link out of the store, or a report whose
  key cannot be told affects every key; a report `build_record` refuses affects only the key its
  manifest names. Under `--record` the refusal exits 3 and offers no register-later command;
  without it, the run checks the same way after publishing (`key_refusal`) and prints "runs
  disagree — investigate" instead of the command (review, 2026-10-20). A run's own report that
  no longer resolves into the store is refused as not the one it published.
- **Notes** (`add_investigation_note`) go to `<version>/reports/notes.jsonl`: the key, who (as
  typed, unverified under M1), when and what. They are accepted only for a key that a stored
  report holds, and nothing reads them to decide anything.
- **The switch.** `measure_scorer --deterministic` sets deterministic algorithms (never
  warn-only), cuDNN deterministic, benchmark off and `CUBLAS_WORKSPACE_CONFIG` before CUDA
  starts, refuses rather than falls back, and restores the process's settings. The job runner's
  hooks are `--expect-checkpoint-sha256`, `--expect-version-sha256`, `--outcome FILE` (a new
  file: an existing one is refused, so no earlier run's outcome reads as this one's) and
  `registration.report_state` (kept and registered, read from disk).
- **Where the contested state is shown (M5-2, 2026-10-21):** the Diagnosis card's "Recorded
  tests: N · K contested", the model list's rows and Models' records read it from the version's
  report store (`model_list.recorded_tests_for`, `scan_report_store`). With `SHEPHERD_REGISTRY`
  unset, or a record's version not listed, they say "contested state not checked", never
  uncontested; since the M5-3 review the contested and the uncheckable records are counted
  apart ("3 · 1 contested · contested state of 1 not checked"). **Since the M5 review's P2-6
  (BACKLOG 36; implemented 2026-10-22, its core issue checked by the reviewer's incremental
  review of `2887506`, 2026-10-23)** `GET /api/v1/evaluations/loaded-model`
  gives each record it shows its state (`contest`: uncontested, contested with the differing
  fields and runs, or cannot_be_checked) from the same function the dashboard uses
  (`src/api/services/record_states.contest_states`, moved there from the dashboard's model list
  so that the API imports no UI module), computed for the records shown only, without the
  problems' words, in the thread pool once the served identity is taken; the read-only Models
  view shows the route's answer and computes nothing itself, so an API client and the dashboard
  cannot disagree. A contested state is never downgraded by a value it cannot show: a run's
  value that is not a finite number is null in the route (and "not a finite number" on the
  page), and a contested state whose details cannot be carried (they fail validation, or cannot
  be built) is shown contested without them. *Since the review of `8242b47` (EB-3 and EB-4 of
  the root-cause round; implemented, its incremental review next):* **the runs too.** D5's
  state of each run's key is part of the one run listing (`server_lists._report_items`, from
  one scan of the version's store), so `GET /api/v1/cohorts` carries it (`contest`, without the
  problems' words) and Research › Test shows the same state from the same listing instead of
  its own join; the scan names every report it read by its run id (`StoreScan.run_key`,
  `run_status`), so a report whose key cannot be told is "cannot be checked" on both, never no
  state, and no run id is read out of a problem's words. A run's lookup is bound to the digest
  of the bytes its kept/registered state read, so the two describe one byte string: a report
  replaced between the scan's read and the state's is "cannot be checked" and is given no key.
  Records and runs turn a scan into a shown state through one layer
  (`record_states.read_report_store`, `run_contest`): one wording for a store that cannot be
  scanned, one place that leaves the problems' words out of an open route. The cost is one
  scan of each listed version's store per request of the open route, each kept report read by
  the scan and again by the state (BACKLOG 36). The loaded-model route finds a record's
  version by reading each version manifest once (`CohortVersions.listed` on `list_versions`),
  and its docstring says what it reads: the ledger, the manifests and the shown records'
  stores.
  Neither Models nor the API shows the investigation notes D5 keeps with a key (BACKLOG 40). The
  scan is not atomic with a run publishing into the version (one writer).

**As implemented in M5-2 (2026-10-20), the Test page** (`src/webui/components/test_page.py`):
each run directory of a version's store is listed with kept and registered from
`stored_report_state` and its key's state from `scan_report_store`; a contested key reads "runs
disagree — investigate" with the fields that differ, its reports' Register is off, and the
investigation notes kept with the key (who, when, what) are listed and added, gated, lifting
nothing. Register calls `register_report` (store only), which, since the M5 review's P2-1,
compares the digest shown on the one read it registers (above), and files the record beside the
checkpoint the server lists holding the weights the report measured, found by full digest in the
workspace's checkpoint list (never the report's recorded path); the one function checks the
store, the version, the block and the checkpoint's bytes again. *Since round 3 of the review
fixes (F2), implemented:* Register reads and compares no report itself; the listed file is found
from the registration's own read (`place`, the page's placement passed in). For
the selected report, an operator's page asks `report_state` again with that listed file, so "not
registered" is said for the ledger a registration from the page would write; *since that round's
verification (A-3), implemented,* that answer too comes from one read, `report_state`'s, which
places the ledger through the same `place` (a report changed since the list is never decoded to
place one, and the list's answer stands), so the page reads no report itself. *Review fixes
(2026-10-21):* Register and that answer find the listed file in one order: the file the run read
when it is listed with those weights (the ledger `stored_report_state` reads), then a listed copy
in the workspace the run measured, then one in the workspace shown, so a report measured on one
workspace is not filed beside a copy in another (a digest with records in two ledgers is left
out of D4's ordering). Every row is asked again from the session's checkpoint listing; another
workspace is listed only for the selected report, D8 asked on that request. Notes that cannot be
read are said, never shown as "no note". *Since the root-cause round (2026-10-22, P2-5-F2;
implemented, not reviewed):* every event that writes the session's selection (the checkpoint
listing, the version's reports, the report shown, and the list and result drawn from them) runs
in one queued group of one (`SELECTION_CONCURRENCY`: page open, workspace, version, a report's
row, ↻, the read after an act or an import), first asked first run, each from what the one
before it wrote; Gradio orders no two events of a session otherwise, so an answer that ended late
wrote back the selection it started from. Every choice joins it, also one made while an earlier
one waits (`trigger_mode="multiple"`: Gradio's default drops it). The 5-second poll writes no
selection: on the tick that sees the job change it hands the store's re-read to that group.
*Round 3 (2026-10-22, F6; implemented, not reviewed):* the poll is the one writer of what the
session saw of the job, so it hands each change over once, and only that hand-off chooses an
ended run's report (a run the poll saw busy, or one that started and ended between two ticks;
the read after an act decides no end; the consumer-side guard of the first version is deleted);
the poll writes the job card and Cancel only, and Start and its reason are written in the group
(BACKLOG 46).

### D6 — How a test cohort is imported, identified and versioned

**Two levels:**

- **A source case set** is the operator's file, identified by its digest. It never changes, and
  re-mapping does not change its identity.
- **A mapped cohort version** is that set mapped to node indices for one graph. It carries:
  - a version label, for example `mygene2-2026-10`;
  - a role: `mygene2`, `institutional_acceptance`, or another named research role;
  - a manifest recording the source digest, the graph's artifact digests (`kg.json` and the
    PyG export whose indices the samples use, `src/kg/artifacts.py:32-37`), the HPO version
    mapped against, the mapping rule's version and the counts below.

  It is immutable. A new graph needs a re-map, which is a new mapped version from the same
  source.

**Import has two steps: preview, then commit.** The preview writes nothing. It shows the source
case count and every case that will not map, in categories:

| Category | Example | Effect |
|---|---|---|
| **Malformed** | The file or a record cannot be parsed, or lacks a required field | The import is refused as a whole |
| **Phenotype term unmappable** | An obsolete HPO term, or one absent from the graph's HPO version | Per case, the terms lost are counted. A case with no mappable term cannot be scored |
| **Ground truth absent from the graph** | The case's disease is not a disease node in this graph | The case cannot be ranked |

- **A case is never dropped silently.** Every excluded case is in the manifest with its
  category.
- **Each figure keeps its own denominator, and they are shown apart:**

  | Figure | Denominator | Shown |
  |---|---|---|
  | Mode C's metrics: MRR, hits@k, mean rank | the ranked cases, `n_ranked`, as Mode C computes them | always, with `n` |
  | Coverage | ranked over source cases, for example `80/100`, with each exclusion count | always, beside the metrics |
  | All-source figure: MRR and hits@k, each unrankable case counted as a miss | the source cases | only if the owner wants it (§4.9), labelled with its own denominator. Mean rank has no value for a miss and is omitted |

  For example: 100 source cases, 20 excluded, and the other 80 all ranked first. Mode C's MRR
  is 1.0 over 80, coverage is 80/100, and the all-source MRR is 0.8 over 100. "MRR 1.0" is never
  shown beside a denominator of 100. The all-source figure exists so that a cohort cannot look
  better by losing its hard cases.

  *(2026-11-09: Mode C retired in K8-6a and K8-6b. Today the task metrics, pooled MRR and top-k
  (E1) and macro readings (E2), keep the ranked cases and their positive pairs as their
  denominator (`ranked_units`, `positive_pairs`). Beside them stands the conservative reading
  (E5): `conservative_pooled_mrr`, an assessable case the model could not rank counted as 0, over
  `conservative_denominator_pairs`, the cases after import (never called end to end).)*
- **Binding.** A run against a workspace whose graph artifact digests differ from the mapped
  version's is refused. This closes §2.3's undetected-index hazard.
- **No URL download** in this item (EC §5 item 5). If wanted later, it goes through the existing
  guarded downloader (`src/ontology/download.py`) and its own review.

**Left to the owner** (§4.9 question 2): the real file formats; whether a case that loses some
phenotype terms is kept with the rest or excluded; whether the all-source figure is reported;
and MyGene2's terms of use, which is not an engineering question. **Since M4** the first three
are asked once with an engineering default each (§4.9, M4 questions 1, 2 and 5), and M4 adds
two about the data (questions 3 and 4).

### D7 — Patient data in the institutional cohort

**Proposed rules:**

- **Patient-level files stay on the machine and out of the repository and all evidence.** These
  are the source file, the mapped samples, and the per-patient rank and prediction files.
- **The UI shows aggregate metrics only.** The import preview lists excluded cases by their
  case identifier only, on the machine.
  **Open (owner; `BACKLOG.md` 62):** for an institutional reference cohort, the patient-level
  reference rows on Diagnosis conflict with this rule, and the conflict is undecided. Since K6, a
  patients-like-me result on Diagnosis shows each reference patient's research id, rank,
  similarity, recorded HPO terms and diagnosis or gene, in rows, the CSV and the report (§8.4).
  Today's reference cohorts are synthetic functional fixtures, and nothing in the code
  enforces that. Before an institutional cohort is registered as a reference, the owner chooses
  patient-level rows, aggregates only, or a role that may not be a reference; the reviewer's
  2026-10-29 recommendation is not a decision.
- **Sources come from a server intake directory** (the reviewer's decisions, relayed by the owner, 2026-10-19). The operator places a
  `shepherd-cases/1` file in it and chooses it from the Test tab's list; the same importer
  previews and commits it. The intake directory and the registry are both outside the
  repository and set by server configuration; the backend checks the chosen file again and
  refuses any other path or a link that leaves the directory. The browser preview shows only
  the exclusion reasons and their counts; the per-case exclusion detail stays in a controlled
  record on the machine, for troubleshooting. **No browser upload in M5:** that is this
  round's scope, not a judgement that an upload is unsafe; it would later feed the same
  importer once a controlled staging area and its cleanup exist (BACKLOG item 25). *As
  implemented in M5-2 (2026-10-20):* the Test page lists the intake directory's `*.json` files
  by name (`server_lists.list_intake_files`; nothing read to list them) and resolves the chosen
  name in that listing again (`resolve_intake_file`), refusing any other name, a path or a link
  that leaves the directory; the preview and the commit run `prepare_import` and
  `commit_import` in the service (on the CPU; the graph is read), one at a time, and the page
  keeps the manifest's aggregates only, so no case id reaches the browser; Commit prepares again
  and commits under the preview id shown. There is no upload component. *Review fixes
  (2026-10-21):* a source refused as malformed (`MalformedSource`, whose problems name case ids)
  is shown by case index only, at most ten problems, with the command-line preview named for
  the ids; the job card's output tail and error line leave out the patient id a measurement
  refusal names. *(2026-11-29, on `claude/datasets-pipeline`, not merged into `main`: the import
  moved to Datasets › Evaluation data, and the browser upload this bullet foresaw is built there, a
  controlled staging area with its cleanup that feeds the same importer; "M5's boundaries", its M5
  follow-up.)* *(2026-12-02: that browser upload is retired by the owner's rule of 2026-12-01 (the
  client sees only the web interface, and every dataset and model exists only on the server): a case
  file comes from the intake directory, the Import folder, only, as this bullet first had it.)*
- **They are stored outside the repository tree**, at a path set by server configuration and
  never by a request (SPEC_4: a client-supplied path is not trusted). *As implemented in M4:*
  phase 1 is CLI only, so the registry is the operator's `--registry DIR` on the machine: an
  existing absolute directory, refused when it resolves inside the repository. Each directory
  below it is resolved again right before it is written into or a version is read from it, and
  refused when a link takes it into the repository or outside the registry; those checks are not
  atomic with the write (one writer, the operator's machine). A refusal of a malformed source
  names where a value is wrong, never a phenotype or a diagnosis. No request can name the
  registry, and no configuration key is read for it yet; phase 2's controls need the server
  configuration this rule names. *As implemented in M5-1 (2026-10-20):* the service reads the
  registry from `SHEPHERD_REGISTRY` and the intake directory from `SHEPHERD_INTAKE_DIR`
  (`src/config/server_settings.py`), at each use and never from a request. Both are checked by
  the registry's one rule (`check_registry_root`, which `validate_registry` applies to
  `--registry` too: absolute, existing, outside the repository). Unset or refused, their
  features are off and say why; no default path is assumed. *(2026-11-16, UI-06: or, with the
  variable unset, from the value saved in Settings › Data locations, checked by the same rule;
  "Current rules" above, "Where the data locations come from".)*
- **Every run on the acceptance cohort is in its usage history** (D4): when it ran, on which
  checkpoint, and its result. Condition 6 is the institution's rule. The history makes its
  observance visible; it does not pretend to enforce it.

### D8 — Who can trigger a test

**Applies to phase 2.** Phase 1's import, run and record are CLI operations on the machine, and
it adds no operation that the network can trigger to change state (§6). D8 governs the UI
controls that phase 2 adds.

Revision 1 said an in-process UI adds "no unauthenticated network surface". That was wrong: a
Test-tab button is a Gradio callback, an HTTP endpoint reachable by anyone who reaches the port
(§2.4).

- **What a test run does:**
  - it loads a checkpoint, which is a pickle;
  - it uses the GPU;
  - on the institutional cohort, it reads patient data;
  - it writes the ledger.

  This is C3/C4's exposure.

**Proposed rules:**

- **The controls that change state** (import, run and register) work only where an actual
  protection limits who can trigger them:
  - SPEC_4's **M1**: a verified single-workspace deployment, reached locally or through
    controlled SSH forwarding. The server checks three things:
    - its deployment setting says M1, which is an explicit operator setting, never inferred;
    - the request arrived on a loopback socket;
    - the request carries no forwarding header (`Forwarded`, `X-Forwarded-For`,
      `X-Forwarded-Host`, `X-Real-IP`).

    This plan reads M1 as excluding a reverse proxy on the same host; SPEC_4's M1 row
    (SPEC_4:128) does not say so. Behind such a proxy every request arrives on loopback, and
    the socket check alone would pass for any remote user (SPEC_4 §3: loopback is not
    authorisation). The header check catches a proxy that announces itself. A silent proxy
    is excluded by the deployment guide, not detected;
  - **M2**: an authenticated, authorised actor, once SPEC_4's protection exists.
- **A recorded M3 risk acceptance does not unlock them.**
  - Treating these as C3/C4-class operations is this plan's classification; SPEC_4 does not
    list the Test tab.
  - SPEC_4 §2 marks both classes "Disable or protect". C3 adds "Not covered by
    clinical-exposure risk acceptance" (SPEC_4:61). For both, the acceptance flag "does not
    unlock them" (SPEC_4:64-68), and M3 itself requires C3/C4 "disabled or protected"
    (SPEC_4:130).
  - Under M3 without an actual protection, the Test tab is read-only.
- **The refusal is where the event is handled, not in the button.** Each state-changing
  handler checks the condition itself before doing anything. Disabled buttons only show the
  reason; they are not the control. A direct call to the event endpoint, through Gradio's HTTP
  API as `gradio_client` makes one, meets the same refusal.
- **The check reads the triggering request's own arrival address**: its ASGI `server` field,
  never a client-supplied header.
  - F1's recorded address cannot serve here. It is the latest across all requests, not this
    request's.
  - How Gradio exposes the triggering request is verified in §6 step 6. If it cannot be read
    reliably, the controls stay refused: the check fails closed.
- **Checkpoints and cohorts are chosen from server-side lists**, never from a path in a request.
- **Acceptance includes direct calls.** Each state-changing endpoint, called directly from a
  non-loopback address, is refused; called from loopback under M1, it works.
- **The checkpoint list follows SPEC_4's C3.** Listing opens checkpoint files, which SPEC_4
  classes as checkpoint inspection: "Disable or protect" (SPEC_4:61). So the list is available
  only where the state-changing controls are.
  - The read-only view shows recorded results from the ledger, which opens no checkpoint.
  - Taking a safe metadata read out of C3 would be an amendment to SPEC_4. This plan does not
    propose one.
- **Known exceptions, outside this item,** named so the gap is not read as closed:
  *(2026-11-09: history; closed on 2026-10-19 by the next bullet.)*
  - **training start and stop stay ungated,** through the Training Console and
    `POST /api/v1/training/start` and `/stop` alike. Until SPEC_4's C4 is addressed, the one
    job runner has two entry policies: test start gated, training start not. Stop is per job
    type, so a training stop cannot stop a test job;
  - **the Training Console's resume dropdown** calls the same listing function (§6 step 5) and
    stays ungated with the rest of the Console. It is a C3 listing outside D8 until SPEC_4's
    C3 and C4 are addressed.
- **Since 2026-10-19 there are no such exceptions** (the reviewer's decisions, relayed by the owner, 2026-10-19). Administrative
  operations are restricted in the backend (§6, "M5's boundaries"), so one check covers, in M5:
  - import, test start, registration and the checkpoint list, as above;
  - **training start and stop**, through the Training Console, the API routes and the Gradio
    events alike; the stop stays per job type;
  - **the operations the multi-frontend audit found ungated:** pipeline reload, the UI
    configuration save, Runtime Settings' restart and apply, the training-path save, and
    loading a model from Model Management;
  - the Training Console's workspace comes from the server's list; a parent checkpoint for
    resume or extend, if still typed, only locates an item the server lists and is checked
    like the rest. The CLI keeps its typed paths: it runs on the machine.
  The check reads the triggering request's own arrival: a WebUI handler that reaches the API
  through a loopback self-call is checked in the handler, never by the API's view of that
  self-call. *(2026-11-09: since work packages A and B, the finetune start,
  `POST /api/v1/training/finetune` (`src/api/routes/training.py`), takes the same check.)*
- **As implemented (M5-1, 2026-10-20).** One check, `check_operator_access`
  (`src/utils/operator_access.py`), a pure function of the triggering request's own ASGI scope
  and the deployment setting; one FastAPI dependency (`src/api/operator_access.py`) and one
  Gradio helper (`src/webui/operator_access.py`, reading `gr.Request.request.scope`, the HTTP
  call that started the event under the queue and with `queue=False` alike) call it, and
  nothing else decides. An operator control is allowed only when all hold, and the first that
  fails is named:
  - `SHEPHERD_DEPLOYMENT_MODE` is exactly `M1` (read at each check); *(2026-11-16, UI-06: or,
    unset, the local start's default `M1`, "Current rules", "Who may act")*;
  - the request can be read (an HTTP or WebSocket scope with a host and port `server`, and
    headers as byte pairs): anything unreadable, or an exception while reading, is refused;
  - `scope["server"]` is a loopback address (127.0.0.0/8, `::1` or an IPv4-mapped form);
    `scope["client"]`, which uvicorn rewrites from `X-Forwarded-For`, is never read;
  - no forwarding header: the four above, and also `X-Forwarded-Proto`,
    `X-Original-Forwarded-For`, `CF-Connecting-IP` and `True-Client-IP`;
  - exactly one `Host`, naming `localhost`, `127.0.0.1` or `[::1]` with any port (the DNS
    rebinding guard, added to D8's three checks);
  - an `Origin`, when present, equal to `http://<Host>` or `https://<Host>` (the cross-site
    request guard, added likewise);
  - a `Sec-Fetch-Site`, when present, equal to `same-origin` or `none` (added after review,
    2026-10-20): a GET another site's page makes with an image, a script or a link carries no
    Origin, so the Origin check alone let such a page make the server open every checkpoint of
    a workspace through the two gated lists. Current browsers (Chrome and Edge 76, Firefox 90,
    Safari 16.4) send the header; an older one that sends neither is not caught on such a GET.
  A refusal names the condition in words an operator can act on, ends "Nothing was done." and
  never repeats a header's value. Gated: the API's reload, configuration save, training start
  and stop, and both checkpoint lists (`GET /training/checkpoints`, and
  `GET /workspaces/{name}/checkpoints`, mounted now); in the dashboard, Diagnosis Reload and
  Save Config, Runtime Settings Restart and Apply, and the Training Console's Start, Stop,
  Continue, Check checkpoint, run list and path save. The Console's run list and Check
  checkpoint open checkpoint files, so they follow C3 like the route; the earlier exception for
  the resume dropdown is closed. Gated handlers call the shared services in process: the
  Diagnosis Reload runs the route's own function (`run_reload`), on the event loop as the route
  does, and Save Config the API's one atomic writer (`write_ui_config`); none calls the API over
  HTTP. Read-only routes stay open. A read-only status, `GET /api/v1/system/operator-access`,
  answers for the request that asks (for M5-2's chip). A reload D8 refuses no longer marks a
  real pipeline as requested. Tests call every gated route and every gated event through
  Gradio's HTTP API, refused and allowed. *M5-2 changed the dashboard's set:* Diagnosis' Reload and
  Save Config and the Training Console's path save are gone (the gated save function stays,
  unused). "Change model…" and Models list and load through the shared model list, whose
  listing, Load and confirmation each call the Gradio helper on their own request
  (`model_list.list_models`, `request_load`, `finish_load`). The Diagnosis card and the Training
  page open a checkpoint for display only for a request the helper allows. *M5-3 review
  (2026-10-21):* a parent checkpoint typed in Continue… only locates a checkpoint the run bar's
  workspace lists (`server_lists.locate_checkpoint`), as decided on 2026-10-19; until then the
  typed path was opened as typed. **D8 cannot see framing**: a dashboard loaded inside another
  site's frame makes same-origin requests D8 allows, so every response refuses to be framed
  (`X-Frame-Options: DENY`, `Content-Security-Policy: frame-ancestors 'none'`,
  `src/api/middleware/frame_guard.py`); "D8 protects the operator controls" holds with it.
  *M5-2 (2026-10-20), the
  Test page:* listing the intake directory, Preview, Commit, Start, Cancel, Register, Add note
  and the checkpoint list each call the Gradio helper on their own request first and then the
  shared service in process (the job runner, the importer, the registration, the report store);
  a read-only request is shown every control disabled with the reason and no checkpoint list,
  and the lists a start uses are the session's state, never values a client posts. No API route
  was added.

**Left to the owner** (§4.9 question 3): who operates, and which deployment mode applies on the
machine where the controls are enabled. *Answered 2026-10-19:* deployment mode M1, operated by
the owner or a designated technician (§4.9).

### 4.9 What is asked of the owner

D1, D5 and D7 stand as recommended unless the owner objects; D5's ledger rule also gets its own
review. D2 is settled by the owner and D3 by the scorer policy. Questions 1 and 2 gated phase 1;
since M4, phase 1 is built on the engineering defaults of "Asked once with M4" below, and what is
still open in questions 1 and 2 is either one of those questions or not engineering. Question 3
gates phase 2; question 4 is answered:

1. **The test's use.**
   - Confirm D3: a test result is the model's disease ranking under the approved policy.
     *(2026-11-09: D3's engineering rule is §4, "Current rules"; for task models, rev 11's and
     rev 12's proposals are not approved and wait for the owner and then the institution, and until
     approved statement 2 and gate 1 stand as written (policy §2.1, "Who decides what";
     [`scorer-retraining/README.md`](scorer-retraining/README.md), "Not decided here, and open").)*
   - For the institutional cohort: which metrics, and which acceptance rule, are declared
     before the first result (EC §4.1)? **Open, and not an engineering question:** it is the
     institution's, and it is declared before the first institutional result.
   - Is ordering by its score offered (D4)? Phase 2. **Answered 2026-10-19** (the reviewer's decisions, relayed by the owner, 2026-10-19):
     *(2026-11-09: retired in K8-6d, `3ed3938`: the ordering, its role setting, its predicate and
     the `model_load` writer are gone, and kept `model_load` entries are read as written; the
     answer below is history except the independence principle of its last point, which stays
     protocol guidance.)*
     - a cohort version whose declared purpose is exploration, comparison and model selection
       offers ordering; the purpose is its role, never inferred from the source's name;
     - `institutional_acceptance` does not, until the institution's formal evaluation rules
       exist; *as implemented (M5-1, 2026-10-20):* the roles that offer ordering are
       `SHEPHERD_ORDERING_ROLES` (none by default), and `institutional_acceptance` is ignored
       even when listed (`role_offers_ordering`, the one predicate D4 asks);
     - only records of one cohort version with comparable scoring semantics are ordered
       together, and a contested record (D5) is left out;
     - "Load this model" from that list is offered, gated by D8 and recorded in the usage
       history; no model is ever chosen automatically by its test score; *as implemented
       (M5-2, 2026-10-20):* Models' shared Load writes a `model_load` entry
       (`record_model_load`) for a list ordered by test score, whether or not it took effect;
       newest first writes none; the sentence below is shown wherever ordering is offered;
     - **a cohort whose scores were used to choose a model has taken part in model selection**,
       so it is no longer an independent final test for that model; a manual choice is no
       different, and its record in the usage history does not undo that. The UI says so where
       ordering is offered.
2. **The data.**
   - The actual file formats: M4 question 5 below.
   - D6's exclusion rules: a case with some lost phenotype terms (M4 question 1), and whether
     the all-source figure is reported (M4 question 2).
   - A case that lists a phenotype term twice. **Decided by the owner on 2026-10-07**
     (`PLAN_PHENOTYPE_NORMALISATION.md` §8): map, then remove repeats by graph node, keeping the
     first occurrence; keep the source bytes; record the rule version and counts. Three states,
     kept apart:
     - **the principle is decided**;
     - **N1 is delivered**: serving since `af49bd3` (2026-10-07), and since M4 the importer,
       which calls `normalise_phenotypes` (`src/kg/phenotype_normalisation.py`) after mapping,
       keeps the source bytes verbatim, and records the rule's version
       (`mapping.phenotype_normalisation_version`) and its counts (`repeats_removed`,
       `cases_with_repeats`) in the version manifest;
     - **N2 is implemented without its manifest field** (2026-10-18,
       BACKLOG item 16, batch B; reviewed by the reviewer with no P1 or P2 at `2e099b6` (2026-10-19); merged as #128, `150105f`, 2026-10-19): the
       generator applies the rule, and the shared reader refuses a stored samples file with a
       repeated phenotype, naming its producer. The workspace manifest's field is deferred to
       the next split-manifest schema change or the first change of the rule's version
       (`PLAN_PHENOTYPE_NORMALISATION.md` §6). M4 rebuilt no workspace and has no N2
       dependency: the importer normalises through N1's function, Mode C reads the mapped
       samples, and R10 compares sets; since N2, R10 evidence with a repeat is *unverifiable*.
   - MyGene2's terms of use. **Open, and not an engineering question.**
3. **Operators and access.**
   - Who may import, run and register, above all on the institutional cohort?
   - Which deployment mode (D8) does the machine with enabled controls run under? Under this
     revision only deployment mode M1 enables them today: mode M3 does not unlock them, and
     mode M2 does not exist yet. These are SPEC_4's deployment modes (D8), not the contract's
     milestones.
   - **Answered (2026-10-19; the reviewer's M5 boundaries, relayed by the owner):** M5's first
     version runs under SPEC_4/D8's deployment mode **M1**: the owner or a designated
     technician operates it, on the machine or through controlled SSH forwarding. The
     institution's multi-user remote operation is planned separately, and this is not asked
     again unless the deployment changes. D8's rules hold as written (the check in each
     handler, on the triggering request's own arrival, never a loopback self-call made by the
     WebUI; server-side lists; the named exceptions recorded as exceptions), and no claim is
     made that the system's access control as a whole is complete.
4. **Existing ledgers — answered by the owner's decision (contract §1, decision 2).**
   Old-pipeline artifacts are not supported. Any earlier `evaluations.json` (schema 1, or 2
   since R2) describes old-pipeline models, and is archived with them. Schema 3 starts clean
   (§5): since M4 a schema 1 or 2 file is refused, naming the file, and the operator archives it
   by hand (for example as `evaluations.v2.json`). *(2026-11-09: since K8-6r.2 the ledger is
   schema 4, and the one reader reads schema 3 and 4; §4, "Current rules".)*

**Asked once with M4 (2026-10-16).** Each changes behaviour, so each is asked once, with the
default M4 runs on and a concrete example. An answer changes a default; it adds no second path.

1. **A case that loses some, but not all, of its phenotype terms in mapping.** *Default:
   keep* (`import_cohort.py --partial-phenotypes keep`): the case is ranked on the terms that
   mapped and counted in `cases_with_lost_terms`; `--partial-phenotypes exclude` is supported
   and excludes it as `phenotype_unmappable`. Either policy is recorded in the version
   (`mapping.partial_phenotypes`), and a case with no mappable term is always excluded. *Example:*
   a case lists three HPO terms and one is absent from the graph's HPO release; under `keep` it
   is ranked on two, under `exclude` it leaves the denominator. *Recommendation:* keep, so a
   cohort does not look better by dropping its harder cases, the effect D6's all-source figure
   guards against.
2. **The all-source figure** (D6). *Default:* not computed or displayed. Coverage
   (`n_ranked` of `source_cases`) and every exclusion count are recorded and shown beside Mode
   C's metrics, so the figure stays derivable without re-measuring. *Example:* D6's 100 source
   cases with 20 excluded and the other 80 ranked first show MRR 1.0 over 80 with coverage
   80/100; the all-source MRR would be 0.8 over 100. Should the display show it, labelled with
   its own denominator? *Recommendation:* not by default; add it, so labelled, if the protocol
   the institution declares names it.
3. **Ground truth given as OMIM or ORPHA.** *Default:* refused. A source naming an `OMIM:`,
   `ORPHA:` or `Orphanet:` disease is refused as a whole, naming the namespace and the count;
   the graph's diseases are MONDO terms. *Later:* translation through the MONDO file the dataset
   record verifies, with an ambiguous cross-reference excluded under its own category, never
   resolved by the build's current last-match rule. *Example:* a MyGene2 export whose diagnosis
   column holds `OMIM:` numbers is refused today. Is MONDO-only acceptable for the first real
   cohort, or is the translation needed first? *Recommendation:* MONDO-only until a real source
   that needs the translation is in hand; then build it on the verified MONDO file.
4. **Obsolete and alternative HPO ids.** *Default:* they are not nodes of the graph, so they
   count as unmappable and are listed by term (`unmappable_terms`, with the number of cases
   listing each). *Later, with real data:* following `replaced_by` needs the HPO file verified
   against the dataset record. *Example:* a case recorded under an older HPO release lists a
   term that release later made obsolete; today that term is lost, and under question 1's
   default the case is ranked on its other terms. *Recommendation:* keep counting them until real
   data shows how many there are; the preview lists them by term before anything is committed.
5. **Real file formats** (MyGene2, the institution's). *Default:* only `shepherd-cases/1` is
   read, the project's shared import format (its name says how a file is laid out, not whether
   its cases are synthetic or real); a real format gets an adapter that writes it,
   once de-identified samples exist. *Example:* a phenopacket or a CSV of case id, HPO list and
   diagnosis is converted to `{"format": "shepherd-cases/1", "cases": [...]}` before import.
   Which formats, and who supplies a sample to build the adapter against? *Recommendation:* one
   adapter per real format, writing `shepherd-cases/1`, so there is still one importer and one
   mapping rule.
6. **A generated split's report is not registrable.** *Default:* the ledger records results on
   registered test cohort versions only. `measure_scorer.py --split val --output …` still
   measures and writes its report, but `--record` is refused with `--split` and
   `record_evaluation.py` refuses that report ("a generated split's report is not registered"):
   `val` is the selection split, and D3 labels a result by cohort role and version. Confirm.
   *Recommendation:* confirm; a `val` number stays in its own report as checkpoint-selection
   data. *Reworded in K8-6r.4 (2026-11-07), behaviour unchanged:* the reason is that the ledger
   does not yet support a generated split's data identity (it has no registered cohort version),
   not that such a result counts for less; its report and ranks stay at `--output`, and extending
   the ledger to them is later work (policy rev 16).

**Checked against the literature (the reviewer, 2026-10-17).** The reviewer checked the six
questions against the SHEPHERD paper and its code [S1–S3], PhEval [S4], STARD 2015 [S5], Mondo
[S6], the OBO format guide [S7] and the Phenopacket schema [S8]. **The owner found the
recommendations reasonable (2026-10-17).** They keep M4's defaults above for its functional
acceptance and add no gate to it. They are not the institution's protocol: its target
population, primary metric, denominators, mapping and exclusion policy, model choice and pass
threshold are still declared before its first result, and a paper does not set a threshold or
license data. MyGene2's terms were not checked. Questions 2–4 describe today's behaviour as a
support limit, not a permanent best practice. Per question:

1. **Keep.** The SHEPHERD code scores only the positive phenotypes its mapping holds
   (`dataset.py:118`) [S2], and PhEval tests robustness with perturbed, less precise
   phenotypes [S4]. Normalise ids where a rule is certain (question 4), score on what maps, record
   the terms and cases lost, and treat a case with nothing mappable as unrankable. Keep or
   exclude is fixed before results are seen, never chosen by score; keep reduces selective
   exclusion and is not shown to be best on every dataset.
2. **Two denominators in a formal evaluation.** Keep Mode C's metrics over `n_ranked` with
   coverage and each exclusion reason, as M4 does. A formal end-to-end evaluation adds a second
   denominator: the cases eligible beforehand with a determinable truth, in which a case the
   system could not rank contributes zero. STARD asks that missing results and exclusions be
   accounted for, without prescribing zero [S5]; a case with no reliable truth, a duplicate or an
   ineligible case is not a model error. *Example:* 100 eligible cases with truth, 80 ranked
   first, 20 unrankable by the system: conditional MRR 1.0, coverage 80%, end-to-end MRR 0.8,
   shown side by side. MRR and hits@k follow from the recorded aggregates times coverage only when
   that denominator and zero rule are exactly the ones used; mean rank does not, and no formal
   figure is computed from rounded display values. A display, if added, reads the same report and
   scorer, not a second evaluator.
3. **MONDO inside is right; refusing OMIM and ORPHA is a support limit.** The SHEPHERD paper maps
   UDN's OMIM diagnoses to MONDO [S1], and Mondo distinguishes exact equivalence from related
   mappings [S6]. With a real cohort that needs it: the ontology version the workspace's dataset
   record verifies; only an exact, unique mapping to a disease in the graph accepted
   automatically; ambiguous and unmapped cases excluded under their own reasons. Never the last
   match, a fuzzy name or a hand edit. No format is guessed before a real sample exists.
4. **Deterministic HPO normalisation belongs to preparing real-data import.** The SHEPHERD
   preprocessing maps old HPO ids to current nodes (`preprocess_patients_and_kg.py:113-115,
   146-147`) [S3], and the OBO guide separates `alt_id`, `replaced_by` and `consider` [S7]. With
   the verified HPO release: an `alt_id` to its unique primary id; an obsolete id only when its
   `replaced_by` chain is unique, acyclic and ends at a graph node; `consider`, several targets or
   none stay unresolved; no ancestor or semantic expansion. The original id, the result and the
   rule and source versions are kept, then the existing dedup by node runs. It goes in the same
   import and mapping layer. Until then the exact lookup is not "full support for historical HPO
   ids".
5. **One shared import format, thin adapters.** PhEval standardises cases as Phenopackets [S4],
   which keep positive and excluded phenotypes apart, beside fields such as onset and severity
   [S8]. `shepherd-cases/1` stays the project's exchange format; a CSV or Phenopacket adapter is
   written once a de-identified sample exists, into the same importer, mapping and Mode C.
   Positive and excluded phenotypes are never mixed, and information the format cannot express
   gets an explicit rule. A format's name says nothing of whether data is real, independent or
   licensed.
6. **Keep train and val out of the test record.** The SHEPHERD paper selects hyperparameters on
   simulated validation, apart from its UDN evaluation [S1]. Train and val stay measured and
   tested, not registered as an independent test; an independent synthetic test cohort can be
   registered. Renaming or importing `val` does not make it independent, R10 keeps disclosing the
   overlap, and the probe's `val`-derived cohort shows only that the flow works.

Sources, consulted by the reviewer on 2026-10-17:
- [S1] SHEPHERD, *npj Digital Medicine* (2025), Methods (cohort preprocessing, hyperparameter
  selection): https://www.nature.com/articles/s41746-025-01749-1 (full text:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC12181314/). Its tasks differ; the causal-gene task's
  numbers are not an acceptance threshold for Mode C's disease ranking.
- [S2] SHEPHERD code at `e95433a`, `shepherd/dataset.py:118`:
  https://github.com/mims-harvard/SHEPHERD/blob/e95433a/shepherd/dataset.py#L118
- [S3] SHEPHERD preprocessing at `e95433a`, `data_prep/preprocess_patients_and_kg.py:113, 146`:
  https://github.com/mims-harvard/SHEPHERD/blob/e95433a/data_prep/preprocess_patients_and_kg.py#L113
- [S4] Bridges et al., PhEval, *BMC Bioinformatics* 26:87 (2025):
  https://doi.org/10.1186/s12859-025-06105-4
- [S5] Cohen et al., STARD 2015 explanation and elaboration, *BMJ Open* (2016), items 15, 16, 19:
  https://doi.org/10.1136/bmjopen-2016-012799 (a reporting guideline for diagnostic accuracy
  studies, borrowed for its transparency requirements; it does not define MRR).
- [S6] Mondo, "About" and "How was Mondo created": https://mondo.monarchinitiative.org/
- [S7] OBO Flat File Format Guide 1.4 (`alt_id`, `replaced_by`, `consider`; a companion draft, not
  a normative standard): https://owlcollab.github.io/oboformat/doc/GO.format.obo-1_4.html
- [S8] GA4GH Phenopacket schema 2.0, PhenotypicFeature:
  https://phenopacket-schema.readthedocs.io/en/2.0.0/phenotype.html

**Not asked again — decided:** the repeat rule (above), no legacy compatibility path (contract
decision 2), no silent CPU fallback (contract §5.2). **Still open, and not engineering:** the
institution's declared metrics and acceptance rule before its first result (question 1 of the
list above), and MyGene2's terms of use (question 2 of it). Real institutional testing waits for data, terms and a
pre-declared protocol; M4's functional acceptance on a synthetic cohort does not replace it.

## 5. Proposed shape, if §4 is taken

This is one pipeline extended, not a second one.

- **Cohort registry** (new, in `src/evaluation/`):
  - **import:** source case sets; preview; mapping; mapped versions with their manifest, staged
    and published as the workspace manifest is;
  - **verification:** the source and samples digests, the graph binding and the manifest schema;
  - **listing:** versions by role;
  - **usage history:** append-only, per mapped version.

  *As implemented in M4:* `src/evaluation/cohort_registry.py` with the CLI
  `scripts/import_cohort.py` does the import (preview, then commit by preview id) and the
  verification (`resolve_version`, `verify_cohort_binding`). Listing and the usage history are
  not built; they serve phase 2's Test tab and D4.
- **Measurement.** `measure_scorer`'s Mode C path resolves a registered mapped version.
  - **A cohort's file was located twice.** `resolve_cohort` (`src/evaluation/cohort.py`)
    located `<split>_samples.json` for the provenance and the recorded digest, and
    `read_samples` (`src/kg/storage/file_storage.py`) built the same path again for the samples
    scored and audited. Changing only one would have recorded a registered version's digest
    while measuring the loose file. Since M2.1 (S7, S9) each file was read once, with its digest
    taken from that read, by the measurement and both audits; what remained was the two path
    constructions, and M4 removes the supplied one.
  - **The upgrade makes one resolver the only place a cohort's file is located.** For a
    supplied cohort, that is a registered mapped version. The file is read once and its digest
    taken from the same read that parses it (the contract's M2.1), so the digest recorded is the
    digest of the samples scored. *As implemented in M4:* `resolve_version` reads the version's
    `cohort.json` once, and `read_samples_file` (`src/kg/storage/file_storage.py`) reads its
    `samples.json` once and refuses it, before decoding, unless its digest is the one that
    manifest binds (`SamplesDigestMismatch`). `resolve_cohort(data_dir, split)` resolves the
    generator's `train` and `val` only.
  - **Every measurement and audit reader moves onto it.** As implemented in M4:
    - `measure_scorer` (Mode C alone since the Mode A/B retirement's R2, 2026-10-12):
      `--cohort LABEL --registry DIR`, or `--split train|val` for a generated split;
    - `scripts/audit_split_overlap.py`: `--registry DIR --cohort LABEL` (report schema 6). It
      had no direct hash since S9;
    - `scripts/audit_generator_fidelity.py`: generated splits only, through the two-argument
      `resolve_cohort`; its digests come from its reads since S9;
    - `src/evaluation/cohort.py`'s overlap reader (`verify_generated_cohorts`, which at `1cab39f`
      hashed each generated split by path and read it again through `read_samples` to measure
      train/val disjointness) has compared only, with no read of its own, since M2.1
      (`verify_cohort_reads`). It covers generated splits only, so M4 had nothing to move.

    A supplied cohort's argument changed from a split name to a registered cohort version, and
    `--cohort-kind` is gone. The tests that passed `--split test --cohort-kind supplied`, or
    tested `read_samples`' split-name contract, moved with it in M4
    (`tests/integration/test_measure_scorer_run.py`, `tests/unit/test_measurement_reads_once.py`,
    `tests/unit/test_measurement_mode_c.py`, `tests/unit/test_measure_scorer_cli.py` among them).
  - **Readers of generated splits only are not moved onto the resolver,** and are listed so the
    claim is not read as wider.
    - `scripts/train_model.py` reads `train` and `val` through the shared reader once each and
      records those reads' digests since M2.1 (S8). It needs no cohort resolver.
    - `scripts/measure_served_pipeline.py` and `scripts/probe_deployment.py` read `val` by
      name (the former's workload read is BACKLOG 19.8's separate fix).

    None of them reads a test cohort. Moving them onto the resolver is a follow-up outside
    this item.
  - **The frozen oracle's named exception is closed.** `scripts/evaluate_model.py` was
    byte-pinned, so this plan exempted it from the resolver and designed a staging directory for
    the calibration launcher and `tests/integration/test_legacy_equivalence.py` to drive it on
    supplied cohorts. The launcher and the oracle were deleted on 2026-10-10 (the contract's
    M2.1, decisions 3 and 6), so neither the exception nor the staging design is needed.
  - Generated cohorts, the workspace's own splits, stay where they are. The measurement and
    audit readers locate them through `resolve_cohort`.
  - The report carries the cohort's label and role, the source case count and the exclusion
    counts. *As implemented:* the manifest's `cohort_version` block (aggregates only), with
    `relations`, `r10` and `environment` beside it.
- **Report store.** Every run's report is kept with its cohort version, and disagreements are
  found by key. D5's investigation notes live here, beside the reports they concern. Reports
  publish through the shared staging helper (`src/utils/file_modes.py`), replacing the plain
  `write_text` measurement used before M4, so a report is never half-written. *As implemented
  in M4:* `<registry>/versions/<label>/reports/<run id>/`, a new directory per run, with
  `ranks.json` and then `report.json`, which names the ranks by digest, both through
  `publish_bytes`. Finding disagreements by key and the investigation notes are phase 2.
- **Ledger schema 3:**
  - **New fields:**
    - the cohort's version label and role;
    - the source case count, with the exclusion counts;
    - corroborating report digests;
    - and what D4 needs from the ledger: a digest over D4's seven scoring-semantics fields,
      the numerical-regime fields, and a registration sequence number. D4 also reads
      contested status, which comes from the report store (D5);
  - **Rules:** D5's duplicate rule, and its refusal while reports disagree.

  *As implemented in M4:* all four new fields, plus the relation states, R10, the environment
  and the dataset record's origin and digest (D5, "As implemented in M4"). D5's duplicate rule
  is built; the refusal while reports disagree needs the report store's disagreement finding
  and is phase 2.
- **Ledger compatibility, decided before the format changes: schema 3 does not read schema 1 or
  2.**
  - Schema 3 code refuses an earlier file, as the code before it refused any other version:
    "read it with the revision that wrote it" (§2.1). There is no dual reader, and so no
    question of how an earlier record compares with a schema 3 one.
  - Registering into a directory that holds an earlier ledger is refused, naming the file. The
    operator archives it deliberately, for example as `evaluations.v2.json` (`read_ledger`'s
    message names the schema it found, and says its results are not carried over: re-measure
    with this revision and register the new reports, since no earlier report can be registered
    under schema 3).
  - The archived file stays readable with the revision that wrote it, under its original name:
    that revision's `record_evaluation.py` reads `evaluations.json`. Its results are re-measured
    through the new path if they are wanted.
  - Nothing is backfilled, converted or inferred, and no earlier record is displayed. An
    earlier ledger describes old-pipeline models, which are archived with it (§4.9 question 4).

  *Since K8-6r.2 (`f74db89`, policy rev 16):* the format is schema 4, and one reader reads schema 3
  and 4, each with its own meaning, and never rewrites a file; schema 1 and 2 are still refused.
  The duplicate rule and the refusal while reports disagree are withdrawn (§4, "Current rules").
  The design above is kept as written.
- **Job runner.** `training_manager`'s subprocess core becomes the one job runner, reshaped for
  both jobs rather than extracted around the old one (§4.0).
  - **A test run's inputs are fixed** (D5): the batch size (since R2 there is no seed or worker
    count to fix), and the
    deployment's device. Only the deterministic setting is selectable.
  - **Stop is per job type.** A training stop cannot stop a test job (D8).
  - Training becomes one job type, and the Training Console moves onto the runner. The runner
    no longer hard-codes `train_model.py`; each job type names its own script.
  - **The test job** runs `measure_scorer.py` as a subprocess, so the CLI remains the single
    producer.
  - **One GPU job at a time.** A test start while training runs is refused, with the reason.
  - **The served model may hold GPU memory.** A test that cannot get it fails as a run: it is
    reported, and no record is written.
  - **There is no automatic CPU fallback.** `device` is a semantic field, so a CPU run is a
    different measurement, not a degraded one.
  - *As implemented (M5-1, 2026-10-20):* `src/api/services/training_manager.py`, reshaped in
    place, with job types `training` and `test`. Running and stopping both hold the one slot
    for either type (a start during a stop was accepted before, with a regression test now);
    `stop(job_type)` refuses across types; each monitor holds its own process; each job keeps
    its own output tail; a test run ends `completed`, `failed` or `cancelled` (training keeps
    `stopped`). The test command line is built from `TestRunInputs` (server lists and
    settings), with expected digests and `SHEPHERD_DEVICE` as the device, no batch size, and
    `--outcome` naming a new file in a directory made for the job. Once a test run ends, what
    it published is read from that outcome file, and kept and registered from the report store
    and the ledger by the registration's one helper (`registration.report_state`, given the
    published digest), never from the exit status; no outcome file means no report was
    published, unless a run directory for its checkpoint appeared meanwhile (a run stopped
    between publishing and writing its outcome), which is read the same way and said so. A
    stop that arrives after the process ended on its own is refused and changes nothing; a
    test run is `cancelled` only when the stop ended it. The restart lock reads any job; the
    stop route is a plain `def`.
    Routes for test runs, and the Test tab, are not in this step.
- **UI:**
  - **Test tab** (new):
    - cohorts: import with preview, source sets and mapped versions, usage history;
    - runs: choose a checkpoint from the server's list by workspace and architecture. That list
      is the one listing function, upgraded in §6 step 5 (§2.4). The request names a
      workspace and architecture from those the server lists, and the server resolves the
      directory, so a path never comes from a request or the last training configuration.
      Metadata is read with `weights_only=True` (SPEC_4 A1). Choose a
      cohort version; the checkbox "record the result automatically"; start; follow progress;
    - reports: read them, see disagreement flags, register one.
  - **Model Management** (replacing the placeholder): checkpoints by workspace and
    architecture, with the validation ranking score and each recorded test result, labelled as
    D3 says. The validation score comes from `ranking_score_detail`, the number auto-selection
    used, and is labelled as the trainer's validation metric.
    Ordering follows D4.
  - **Diagnosis:** the loaded checkpoint's recorded results, read-only, with D3's label.
    Built in M4, inside the existing model status.
  - **Gating and components:** D8 gates the controls; Gradio's own components are used
    (SPEC_1 §5.1).
- **No change** to auto-selection, to the `.pt` format, or to the served scorer.

## 6. Order of work

**What comes first.** Phase 1 depends on the provenance contract's M1–M3:
- B-2's fail-closed core;
- the model↔graph relation, enforced;
- training, serving and dataset records with their checks.

It does not depend on any phase-2 machinery. Each step below is one reviewable change. F1–F3
are done on this branch (`d95965e`, `88569e4`, `fe44b8f`, `20f43d1`, `a57ed2d`).

### Phase 1 — a complete CLI flow (contract M4)

The aim is that an operator can do all of this from the CLI:
- choose a model and a test cohort that pass the checks;
- run the test;
- keep the full report and record it, or not;
- see the result, correctly bound, when that model is loaded.

1. **The cohort registry, from the CLI.**
   - Import with a printed preview (D6), producing mapped versions bound to the graph.
   - One resolver for the measurement and audit readers (§5).
   - Tests use fixtures only; no real patient data enters the repository.
2. **Measurement and recording.**
   - **Checks:** Mode C on a registered version, with the contract's relations checked: R1,
     R2, R3 (model↔graph), R5, and the cohort↔graph binding. Each is checked on the bytes the
     run read (contract M2.1).
   - **Recorded:**
     - R10 as the contract defines it (§5.4):
       - disease overlap and phenotype-set overlap (same disease, same set of phenotype
         terms) with the model's *recorded training inputs* and its *recorded validation
         inputs*, four labels in all. Phenotype-set overlap does not claim the same scoring
         input: a repeated term changes Mode C's input, and the set ignores it;
       - each label is *overlap* with counts, *none*, *unverifiable*, or, for validation, *no
         validation inputs recorded*. *Unverifiable* is never shown as zero;
       - the evidence is only the sample files whose bytes have the digests the checkpoint
         records. They are found in the measurement workspace or in directories named with
         `--training-evidence`, never assumed from the current workspace;
     - the environment facts (contract §5.3);
     - D6's denominators.
   - **Reports:** kept in the report store, published through the staging helper.
   - **Ledger schema 3:** keeps the conservative contradiction refusal (`append_record`), with
     D5's duplicate rule. It refuses rather than arbitrates.
   - **Recording:** automatic with `--record`, or later by hand with `record_evaluation`, on a
     whole report. One recording path serves both.
3. **Display on the existing model status.**
   - The Diagnosis tab's model status shows the records of the checkpoint that is actually
     loaded. They are found by its digest (contract M3c) and read through the API, not from the
     UI process.
   - Each record carries D3's label, its relation states, its environment class and the
     contract's §6 line.
   - **No network-triggered write operation.** Phase 1 adds none, so no new protection
     mechanism is needed. A UI "register" button would be such an operation, and it belongs to
     phase 2.
4. **Documentation and acceptance on the homelab.**
   - The deployment guide.
   - `EVALUATION_COHORTS.md` §6.5, F4 included.
   - Acceptance with a synthetic supplied cohort, and with MyGene2 once its data and terms
     allow.

### Phase 1 as implemented (2026-10-16)

**Implemented 2026-10-16; code-reviewed, its functional acceptance passed on the GB10 at
`2c94a4e` (84 of 84), merged as #126 (`d2d31dd`, 2026-10-17).** Built over `main` at `59f519d`
in `6e37208` (the registry and importer, R10, ledger schema 3, the registration function, the
read-only view) and `d3d6ce7` (the measurement's
registered path, the report store, the audits, the tests moved), with the probe's M4 probes and
these documents after them. The full suite passed at `d3d6ce7` (3751 passed, 14 skipped). The
contract's §4, "M4 as implemented", is the record: what was built and where, the decisions taken,
the behaviour changes, what is not claimed, the reviews, and the acceptance ("M4's acceptance on
the GB10").

- **Step 1:** `scripts/import_cohort.py` previews, then commits by preview id, an immutable
  version in a registry outside the repository, mapped through N1's rule; tests use synthetic
  fixtures only (`tests/fixtures/registered_cohort.py`).
- **Step 2:** `scripts/measure_scorer.py --cohort LABEL --registry DIR` checks R1, R3, R5 and
  the cohort↔graph binding on the bytes read (R2 is a generated split's, recorded as not
  applicable), records R10, the environment and every denominator, keeps every report in the
  report store, and registers it with `--record` or later with `record_evaluation.py --report`
  (naming the checkpoint with `--checkpoint FILE` or `--checkpoint-dir DIR`) through one
  function, into the ledger beside the checkpoint's resolved path. A refused `--record` keeps the
  report, prints the `--checkpoint` command that registers it later, and exits 3.
- **Step 3:** the Diagnosis tab's model status shows the loaded checkpoint's records, found by
  its digest through `GET /api/v1/evaluations/loaded-model`. D3's label and the note that until
  B-1 the tab ranks by the legacy mixture introduce the records once, and the R10 definitions and
  the contract's §6 line follow them once: once per block, not per record.
- **Step 4:** the deployment guides' §4.9 and EC §6.5 (F4 included) are written. **Done since
  (2026-10-17):** the reviewer's code review and incremental review (one P2 and one P3, fixed in
  `29c3d1f` and `2c94a4e`) and the bounded GPU acceptance through the deployment probe's formal
  run, passed at `2c94a4e`.
  MyGene2 waits for its data and terms, and the institutional test for data, terms and a
  declared protocol (§4.9).
- **Differs from the text above, by decision:** the registry is a CLI argument, not server
  configuration (D7, as implemented); a generated split's report is not registrable (§4.9, M4
  question 6); the new format is ledger schema 3; step 3's label, note and §6 line are shown once
  per block rather than with each record. **Not built in phase 1:** version listing, the
  usage history, finding disagreements by key, investigation notes (all phase 2).
- **Internal review:** ten dimensions, each finding put to independent skeptics; 29 kept (none
  P1; two P2, the ledger split for a symlinked checkpoint and links below the registry root; the
  rest P3), one refuted, all 29 fixed in `f3108c4`. The contract's §4, "M4 as implemented",
  "Internal review", lists them. It was not the external review, and at the time the GPU
  acceptance was still pending; both have since been done (the reviewer's reviews, and the
  acceptance at `2c94a4e`).

### Phase 2 — the operating interface (contract M5)

5. **The job runner.** `training_manager` is reshaped into it, with the Training Console moved
   onto it, and test runs go through it. It enforces the GPU-busy rule, test runs have fixed
   inputs, and stop is per job type. The same change upgrades the checkpoint listing:
   - **one listing function** serves both the route and the Training Console's resume
     dropdown. *Done in M3a-2:* `list_run_checkpoints`;
   - **it lists by a workspace and architecture** chosen among those the server lists, and the
     server resolves the directory. The two Training Console handlers stop setting
     `checkpoint_dir` from request values. *The handlers no longer set it since M3a-2; the
     choice among server-listed workspaces is still to do;* *M5-1 (2026-10-20): the server
     lists the workspaces under `SHEPHERD_WORKSPACES_ROOT` and resolves one only by finding its
     name in that list (`src/api/services/server_lists.py`); moving the console onto it is
     M5-2's; done in M5-2 (the Training page's run bar and Continue… list through it; §6, "M5's
     boundaries");*
   - **training start's explicit `checkpoint_dir`**, honoured verbatim at the time, is restricted
     to directories the server resolves in this same change, since it shares the write path
     (contract M5). *Superseded by M3a-2:* every run writes into its own run directory, and what
     phase 2 adds is the network-side restriction (contract M5);
   - **its load becomes `weights_only=True`** (SPEC_4 A1). A checkpoint whose format that
     refuses is listed without metadata. *Done in M3a* (decision 10); the read keeps no digest
     yet (BACKLOG 19.3). *M5-1 (2026-10-20):* `read_run_checkpoints` reads each listed file once
     through `read_checkpoint` and keeps the SHA-256 of those bytes, the Trainer's validation
     figure, the dataset fingerprint it records and a load problem as a value;
     `TrainingManager.get_checkpoints`, and so the route and the resume dropdown, use it.
     `list_run_checkpoints` stays the read-free form for the reload's file check.
6. **The UI.** The Test tab, with progress and cancellation, and Model Management. It also
   carries D8: the refusal in each state-changing handler, and the direct-call acceptance
   test.
7. **Advanced ordering and arbitration.**
   - D4's ordering;
   - D5's disagreement block and contested states;
   - the usage history in the UI;
   - a `measure_scorer` switch that requests deterministic execution.

D3's shared-scorer constraint goes to B-1's plan. Mode D and B-1 are separate items, and
neither is a prerequisite here.

### M5's boundaries (2026-10-19)

*Read with the current status at the top: every "implemented, not reviewed" or "its incremental
review next" mark below was closed by the reviewer's incremental reviews of `8242b47..2887506` and
`2887506..87d189c` (2026-10-23), the code was accepted on the GB10 at `b14c4de`, and M5 was merged as
#129. The marks are kept as the record of each step.*

The reviewer's boundaries for M5, relayed by the owner. They narrow phase 2 above; this plan, the
contract and BACKLOG stay the record, and no new planning document is added.

*M5 follow-up, 2026-11-29 (the Datasets round's B06; at `3175bff` on `claude/datasets-pipeline`,
which is stacked on `claude/ops-wiring-and-ui-ux`; neither is merged into `main`, and the round is
not reviewed externally or accepted by the owner).* Two of the boundaries below were M5's scope, not
standing rules, and the owner's authorisation of 2026-11-29 takes them over
([`datasets-pipeline/README.md`](datasets-pipeline/README.md)): the read-only Datasets page and an
import from the server's intake directory only. **The evaluation import is one flow**, in Datasets ›
Evaluation data, for the three kinds (a supplied cohort, a generated split, a KG edge set), through
the registry's one entry, `cohort_registry.prepare_version` and then `commit_import`, which
`scripts/import_cohort.py` calls too. Test's import drawer (its form, preview, commit, state and
CSS) is retired (N01); Test's "Import a version…" opens that view on its workspace, and "Back to Test
›" hands the imported version back while Test keeps its checkpoint. A preview is bound to its inputs,
the resolved registry among them, and Import prepares again and refuses, writing nothing, when any
differs. **The browser upload D7 foresaw** feeds that importer through a controlled staging area with
its cleanup: `POST /api/v1/uploads/{kind}` (D8 on the route; the kind, the plain name, the registry,
the length within 64 MB for a case file and the free space checked before the body is read), staged
under an upload id in the registry's `.incoming/`, outside `versions/`, and removed after its Import,
when another file takes its place, or when the form opens again or closes; one left behind is not
removed on a timer, only by the sweep of the next file sent into the registry once it is a day old,
and with no later send it stays (BACKLOG 79 (e)). D7's rules stand: the preview keeps aggregates
only and no case id reaches the browser, a refused source is shown by case index, and the version
records the user's file name as its source's. Gradio's own upload route stays refused. The page
also gets the graph's source files and builds a workspace (BACKLOG 29), each an operator control.
The rest of M5's boundaries is unchanged. Contract: `datasets-pipeline/INTERFACE_SPEC.md` §2.3, §2.9.
*2026-12-02: the browser upload is retired, by the owner's rule of 2026-12-01 (the client sees only the
web interface; every dataset and model exists only on the server, and the client only has the server
download and manage datasets, build training sets and serve models). The receiver, its route and
Evaluation data's This computer are gone, and a case file comes from the Import folder only, D7's own
rule again; D7's other rules stand. What the receiver left in the registry's `.incoming/` is removed at
the service's start once a day old (BACKLOG 79 (e), `src/api/services/retired_uploads.py`). An import
still holds off the registry's Apply while it writes (`src/api/services/registry_imports.py`), and no
other folder's. Gradio's own upload route stays refused, in words that name no route.*

- **Deployment:** mode M1 (§4.9 question 3; D8 above). *Its setting (M5-1, 2026-10-20):*
  `SHEPHERD_DEPLOYMENT_MODE`, read at each use. D8's check applies it (D8, "As implemented"):
  only the exact value `M1` enables operator controls, and unset or anything else is read-only
  for them. *(2026-11-16, UI-06: unset, a local start from the desktop entry or
  `launch_shepherd.sh` with a loopback bind gives `M1`; an explicit value still decides and is
  never upgraded; "Current rules", "Who may act".)*
- **The default bind is `127.0.0.1`** (the reviewer's decisions, relayed by the owner, 2026-10-19; SPEC_4 B1, §3.1). Another address
  stays possible by explicit configuration, under SPEC_4's rules, and never lifts D8's checks on
  operator controls; a deployment that relied on the old `0.0.0.0` default gets migration notes.
  No account system or institutional SSO is added. *As implemented (M5-1, 2026-10-20):* the
  launcher, `src.api.main:main()` and the systemd unit bind `127.0.0.1`; a bind to any other
  address is refused, nothing started, unless `SHEPHERD_ACCEPT_UNAUTHENTICATED_NETWORK_BIND=1`
  (`server_settings.network_bind`), whose warning says it is risk acceptance, not a control,
  at SPEC_4 §3.1's three enforcement points (the launcher, before it installs anything, reading
  `--fd`, `--uds` and `--host` as uvicorn does; `main()`; and application startup, on the host
  those two pass in as `SHEPHERD_BIND_HOST`); the launcher prints what it binds and starts
  uvicorn with `--no-proxy-headers`; migration notes in the deployment guide (§4.13).
- **One GPU lock for managed training and evaluation jobs** (the reviewer's decisions, relayed by the owner, 2026-10-19). Jobs the
  WebUI or the API start and the formal training and evaluation CLIs (`train_model.py`,
  `measure_scorer.py`) take the same lock, one per deployment whatever the workspace (since the
  root-cause round, the deployment's workspaces root is its one name, below); a busy
  lock is refused with who holds it, never queued. The lock covers the working process's whole
  life, with tests for a stop, an abnormal exit and a parent and child process. What is claimed
  is exactly that: managed training and evaluation jobs exclude each other. `flock` is
  released only when every descriptor of its file is closed, which a child can inherit, and it
  is cooperative, so a GPU process that does not take it is not stopped; the resident
  inference service may still hold memory. No cross-process inference scheduling, multi-GPU
  allocation or automatic model unloading is added; the owner's requirement that training and
  inference exclude each other (2026-10-23) is BACKLOG 48, recorded and not started.
  *(2026-11-12: the service's CUDA inference takes the same lock while it serves on CUDA, and
  serving on the CPU takes none, so CUDA inference and the managed jobs exclude each other; no
  inference scheduling, multi-GPU allocation or automatic unloading is added. BACKLOG 48 is met
  in its minimal form by the ops-wiring round's A3a,
  [`ops-wiring-and-ui-ux/README.md`](ops-wiring-and-ui-ux/README.md) I1-I10: an operator loads
  and stops inference, a stop lets the accepted diagnoses finish before it releases the model
  and the lock, and a GPU job is refused while CUDA inference holds the lock, naming it.)*
  *As implemented (M5-1, 2026-10-20):* `src/utils/gpu_lock.py`. The lock file was
  `SHEPHERD_GPU_LOCK_FILE`, or `.shepherd-gpu.lock` under `SHEPHERD_WORKSPACES_ROOT` (since the
  root-cause round only the latter, below); with
  neither set the lock was not configured and a CLI said so in its log and ran (changed after
  the review of `8242b47`, below); a setting that is set but unusable refuses. `train_model.py` and `measure_scorer.py` take it right after
  argument parsing, before the device or any input is read, and refuse naming the holder from
  its descriptive `<lock file>.json` (exit 1, "Nothing was written."); the runner checks it
  before a start and its child takes it itself. The descriptor is close-on-exec; tests cover a
  normal exit, SIGTERM, SIGKILL, a program the holder starts (does not keep it), a child
  forked without exec (a holder that ends normally releases it for the child too; one that is
  killed or exits without releasing leaves it with the child until it exits, and the message
  says the recorded holder exited) and two workspaces sharing one lock. Windows uses
  `msvcrt.locking`, untested.
  *After the reviewer's review of `150105f..8242b47` (2026-10-22; implemented, its incremental
  review next, the GB10 acceptance after):* **no managed job runs without the lock** (P2-4):
  with neither setting set, the runner refuses every start and `train_model.py`,
  `measure_scorer.py` and `setup_demo.py --train-model` (which trains through the same trainer
  and now takes the lock) refuse before anything is read, each saying how to configure it; the
  location's one rule is the server settings' (`server_settings.gpu_lock_location`), which
  `gpu_lock.lock_location` applies, and the dashboard's chip says the lock is not configured and
  jobs are refused. **A job's processes end with it** (P2-3): each job the runner starts leads
  its own process group (POSIX `process_group=0`; Windows its own console group); a stop sends
  SIGINT to the main process only, then SIGTERM and SIGKILL to the group (systemd's
  `KillMode=mixed`), and once the main process has been waited for the runner ends what is
  left of the group, reaping zombies it adopted and, on Linux, counting only members that are
  not zombies (`/proc/<pid>/stat`), before it records how the job ended and frees the slot; a
  group is recorded only for a process it started, with a pid above 1, that leads it. On Windows
  a stop that cannot send CTRL_BREAK_EVENT (no console) goes on to TerminateProcess; DataLoader
  workers are spawned there and do not inherit the lock's handle; a Job Object is not added
  while the Windows backend is untested. A training CLI (`train_model.py`, `setup_demo.py
  --train-model`) whose main process alone is ended, by `kill <pid>` or `kill -9 <pid>`, leaves
  its forked DataLoader workers holding the lock until they notice (torch's 5 s watchdog plus
  the sample in progress, longer if one hangs); `kill -INT <pid>` releases it at once, even sent
  to the main process alone, and `kill -TERM -- -<pid>` ends the whole group when the CLI leads
  one *(2026-11-08, superseded by K8-7: a training CLI forks no DataLoader workers any more, so
  ending its main process releases the lock; deployment guide §4.11)*; `measure_scorer.py` forks
  no workers (a worker's PR_SET_PDEATHSIG, the critic's optional
  measure, is not added). **Stopping the backend stops its jobs** (the owner's decision,
  2026-10-22): the backend stops the runner's active job (`TrainingManager.end_active_job`,
  bounded by the stop's escalation; *2026-11-29, the Datasets round, on `claude/datasets-pipeline`, not merged into
  `main`: replaced by `end_running_jobs`, which stops the jobs of the runner's two slots in parallel within the same
  bound*) from the shutdown signal on: `src/api/main.py` wraps the
  server's SIGINT and SIGTERM handlers and routes a hangup and a Ctrl-\ (SIGQUIT) to the
  SIGTERM one, so the stop starts at the signal, not after uvicorn's wait for open connections,
  which an open dashboard tab's heartbeat stream held until the tab was closed (found by the
  verification of the fix, 2026-10-22), and the dashboard's heartbeat streams end at the same
  signal; the stop closes the job runner's GPU slot first, so no job starts while the backend
  waits for its connections, and the lifespan's shutdown waits for that stop. The launcher in its browser
  mode waits for the server through a Ctrl-C (since round 3 of the review fixes it waits beside
  the server only on Windows, and becomes the server on POSIX, below); a second Ctrl-C ends uvicorn's wait for
  connections and the backend still waits for the job's stop; SIGKILL or the out-of-memory
  killer still leave the job running, and `--reload` is gone from the printed commands and from
  `python -m src.api.main`, since each reload's shutdown would stop a training. Tests:
  `tests/unit/test_job_process_group.py`, `tests/unit/test_backend_shutdown.py`,
  `tests/integration/test_backend_stops_its_job.py`, `tests/unit/test_gpu_lock.py`.
  *Root-cause round (2026-10-22; implemented, not reviewed):* **the workspaces root is the
  lock's one name** (P24-S1). The location's one rule had two sources with a precedence
  (`SHEPHERD_GPU_LOCK_FILE` won over the root), so a service with a lock file and the root and a
  shell given only the root both counted as configured, locked two files and ran side by side.
  A first form kept the lock file where no root was set, which left the split reachable (the
  round's verification, T2-V1: a service with a lock file and no root lists no workspace, but
  `POST /api/v1/training/start` takes a workspace path and runs a job beside a shell given only
  the root). So **`SHEPHERD_GPU_LOCK_FILE` is no longer read**: the lock is
  `<root>/.shepherd-gpu.lock` and nothing else names one; with no root, the runner, the CLIs and
  the chip refuse as not configured; the tests and the probe take a lock of their own by naming
  a workspaces root of their own (an empty directory), and the status's `source` field went with
  the second name (BACKLOG 44, closed by it). The limit that remains is inherent to a
  cooperative lock named by each process's environment: a process that names another root takes
  another file. **One reader of the lock's state** (P24-S3): `gpu_lock.lock_state` alone turns the location and the
  probe into a status (with the holder's record), the chip reads it, and "not configured" is
  the setting's structural `unset`, never its words. **The GPU slot has a closed state**
  (P23-1): the backend's stop closes it at the signal (`TrainingManager.close`, which returns the
  job holding it read in the same step), so a start still under way is refused ("The backend is
  stopping; nothing was started.") by every route; Restart Backend closes it only when idle and
  open (a stop begun during its delay owns the slot and aborts the restart; a failed exec opens
  only the restart's own close; T2-V2) and keeps it closed through the exec. **The signals a job
  no longer gets are defined once** (P23-2): `training_manager.JOB_DETACHED_SIGNALS`, beside the
  spawn; the backend and the probe route each of them, Ctrl-\ (SIGQUIT) included, which used to
  leave the job training with the lock (the backend still ends by SIGQUIT, after the job's
  stop); the backend tells the server's own handlers by the handler, the one SIGTERM has, never
  by a copy of uvicorn's list of signal names (T2-V4). **The systemd unit hands its
  stop to the backend** (P23-3): `KillMode=mixed` (SIGTERM to the server, the main process since
  the launcher execs into it; SIGKILL to what is left once it exits) and `TimeoutStopSec=150`,
  which covers `END_ACTIVE_JOB_SECONDS` (110 s), checked against the runner's constants by a
  test. **One wording for a CLI killed by hand** (P23-4, above), and `build_knowledge_graph.py`'s
  printed training step says the lock this shell takes, or the rule's own refusal (INT-3).
  Tests: `tests/unit/test_gpu_lock.py` (the cross-process service/shell case through the
  runner's start check and `train_model.py`), `tests/unit/test_webui_chips.py`,
  `tests/unit/test_backend_shutdown.py`, `tests/unit/test_backend_control.py`,
  `tests/unit/test_service_unit.py`, `tests/unit/test_probe_m5_acceptance.py`,
  `tests/unit/test_data_pipeline.py`, `tests/integration/test_backend_stops_its_job.py` (a start
  under way at SIGTERM refused; Ctrl-\; the unit's start and stop).
  *Round 3 of the review fixes (2026-10-22; implemented, not reviewed):* **one stop of the job
  per shutdown** (P3-4): the lifespan's end waits for the stop a signal began and no longer stops
  again, which for a job SIGKILL cannot end waited a second `END_ACTIVE_JOB_SECONDS`; the backend
  now spends at most the one bound `TimeoutStopSec=150` covers. **Restart Backend's last check and
  its exec are one step** (P3-3): `TrainingManager.exec_if_closed_for_restart` runs the exec under
  the runner's lock only while the restart still owns the closed slot and no shutdown signal has
  been recorded, and the backend's signal handler records the stop before anything else
  (`record_stop_signal`, a plain store), so a stop whose thread has not yet closed the slot refuses
  the exec too. The one residual, a limit of this self-exec restart that no check in the process
  can close (a restart made by a supervisor could close it; none is built): a stop signal whose
  handler had not recorded it when that check ran is lost with the old image (systemd then
  SIGKILLs the service after `TimeoutStopSec`; in a terminal a second Ctrl-C stops the new
  backend; BACKLOG 47). **The PID
  that was started is the server on every POSIX start path** (P3-2): `launch_shepherd.sh` execs
  the launcher, and the launcher execs into uvicorn in its browser mode too, the browser opened by
  a helper (a new interpreter that forks once and exits, so the server has no child of the start);
  chosen over a forwarding path in the waiting launcher, which would have been a second mechanism
  for the same rule and could not reach the script's case. `serve` waits beside the server only on
  Windows, where exec changes the PID; there Ctrl-C and Ctrl-Break reach the server through the
  console, and a SIGTERM is TerminateProcess, which nothing can pass on. **The shutdown's
  fallbacks say so** (F4): a warning when the server's SIGTERM handler cannot be wrapped in the
  main thread (the job's stop and the closed slot then begin only at the lifespan's end, after
  every open connection), a debug line off the main thread, and a warning when the mounted
  dashboard has no `stop_event`. **Why the dashboard's streams are ended through `stop_event`,
  not uvicorn's `timeout_graceful_shutdown`**: setting the served Gradio app's `stop_event` is
  what Gradio's own server does when it stops (`Blocks._end_streaming_responses`), and it ends the
  heartbeat streams only. `timeout_graceful_shutdown` (unset by default: no bound) cancels every
  request still in flight once it runs out, real unfinished requests included, which the backend
  deliberately waits for (`test_the_job_stops_at_the_signal_while_a_connection_holds_the_backend`),
  and holds the exit for its whole length whenever a tab is open. It could only bound what is
  left of the drain, as a complement; for the service, systemd's `TimeoutStopSec` already bounds
  it. **The operator's files:** the unit template offers commented `SHEPHERD_WORKSPACES_ROOT` and
  `SHEPHERD_REGISTRY` lines and says M1 is necessary, not sufficient (P3-7); `.gitignore` ignores
  everything under `data/workspaces/` but its `.gitkeep`, and the lock's name anywhere, so
  `git clean -fd` or `git stash -u` no longer delete a held lock (P3-8); `measure_scorer.py`'s
  docstring states the lock rule as implemented (P3-5). **An upgrade precondition** (P3-1): a job
  started by an earlier build is not seen by this build's lock (a build from `main` takes none; an
  M5 build from before the root-cause round may hold the file `SHEPHERD_GPU_LOCK_FILE` named), so
  the deployment guide (§4.11) says to upgrade only while no training or test run is running and
  to remove `SHEPHERD_GPU_LOCK_FILE` afterwards; no check of the retired name is put back into the
  code. Tests: `tests/unit/test_backend_shutdown.py`, `tests/unit/test_backend_control.py`,
  `tests/unit/test_service_unit.py`, `tests/unit/test_launcher_browser_wait.py`,
  `tests/unit/test_gpu_lock.py`, `tests/integration/test_backend_stops_its_job.py`
  (`launcher-sigterm`, `script-sigterm`).
- **Gradio 6.30.0 is M5's first commit** (the owner, 2026-10-20, with the reviewer's
  boundaries). The smallest dependency change: `gradio==6.30.0`, and in `uv.lock` only what it
  forces (gradio-client, starlette, huggingface-hub; brotli and hf-gradio new). The mount
  switches off run history, monitoring, MCP and server-side rendering, and a guard in front of
  the mount refuses the two routes Gradio gives no switch for, `file=<URL>` (fetched
  server-side since 6.20) and `process_recording` (deployment guide §4.10; BACKLOG item 34).
  CORS is tightened in the D8 batch: by default no cross-origin browser access is granted;
  administrative operations are still checked by D8 in the backend; the parent app keeps its
  `CORSMiddleware`, with an empty allow list, so the mounted Gradio follows it. Until then the
  CORS configuration was unchanged (`allow_origins=["*"]`, `allow_credentials=True`), and under
  Starlette 1.9 it echoed every `Origin` with credentials allowed on every response (0.52.1 did
  so only when a cookie was sent, and sent `*` otherwise). *As implemented (M5-1, 2026-10-20):*
  `fastapi.middleware.cors.CORSMiddleware` itself (Gradio defers only to that class, never a
  subclass) with `allow_origins=[]`: no `Access-Control-Allow-Origin` for another origin on
  `/api`, `/ui/config` or `file=`, on a LAN Host too, and every cross-origin preflight is 400;
  same-origin works. Gradio's upload route, which the dashboard does not use and which a
  cross-origin multipart POST still reaches (up to 1000 files a request), is refused in front of
  the mount before its body is read; its 1 MB per-file limit (`max_file_size`) stays as a second
  line of defence (deployment guide §4.10, §4.13). Platforms are
  accepted on the backends actually run: Linux x86_64 (the development environment) and Linux
  ARM64 (the homelab, checked by the reviewer); Windows browsers are in the browser checks, and
  a Windows backend is marked untested until one exists.
- **Several frontends stay possible** (the reviewer's advice on the owner's question, relayed by
  the owner, 2026-10-19). M5 is built for mode M1 and opens nothing on the LAN, but keeps the
  architecture able to serve several frontends through the shared API from one inference
  backend:
  - every frontend reaches the one real pipeline through the shared API: no local-only or
    LAN-only inference, and nothing that assumes a single browser;
  - a case, its result and its exports belong to their own request or session, never to a
    global "current patient" or "latest result". A random session id separates requests;
    it is not access isolation and is never claimed as such;
  - administrative operations are restricted in the backend, never only by hiding controls;
  - each diagnosis uses one consistent pipeline and identity: a reload never mixes two models
    within a running request, and never rewrites a produced result's served identity.
  LAN inference itself is BACKLOG item 28.
- **Scope (steps 5–7):**
  - **one job runner**, reshaped from `training_manager`, for training and tests alike; a test
    runs the real `measure_scorer`, never a second evaluator;
  - **the Test tab** on M4's flow: the import preview and commit, the version choice, start,
    progress, cancel, the report and registration; *as implemented (M5-2, 2026-10-20):* Research
    › Test (`src/webui/components/test_page.py`; deployment guide §4.14): the workspace and the
    cohort version from the server's lists, with whether the version was mapped against the
    workspace's graph; the model from the workspace's checkpoint list (operator only, read once
    per workspace); Start through the job runner with the inputs the server resolves again and
    the digests shown as the expected ones, the batch size and device fixed by the server and
    only the deterministic switch and "Register the result" chosen; the job's state (never green
    when failed or cancelled), elapsed time and output tail, read every 5 s while the page is
    shown; Cancel for test runs only; the outcome as the runner reads it from disk; the report as
    its record (Mode C apart from the Trainer's validation, *unverifiable* never a number);
    Register, the D5 block and notes (D5 above); the import (D7 above). No absolute server path
    is shown; *(2026-11-29, on `claude/datasets-pipeline`: the import moved to Datasets › Evaluation
    data, the M5 follow-up above, and Test's Cancel carries the job id of the run its card shows)*
  - **Model Management** on the shared model list, keeping Trainer validation figures and each
    cohort's Mode C results apart; *as implemented (M5-2, 2026-10-20):* Research › Models
    (`src/webui/components/models_page.py`) places the research preset of the one shared list
    and Load and shapes it through the list's view and ordering, drawing no row and loading
    nothing itself. Ordering by test score is offered only for a version whose role WP1's list
    says offers it (`SHEPHERD_ORDERING_ROLES`; `institutional_acceptance` listed, off, with its
    reason) and comes from WP4's one function over the records each listed checkpoint's ledger
    holds (`read_ledger`), one metric, one version and one scoring semantics (a second semantics
    is a choice, never interleaved), each record key's state from the version's report store
    (`scan_report_store`): groups "Ordered by …", "Contested on this version · not ordered",
    "Contested status cannot be checked · not ordered" (a state that cannot be read is never
    put under "Contested", nor ordered), "Not compared on this version · not ordered" and "Not
    tested on this cohort version · newest first", the regime on each ordered row and "regime
    differs" (with its ⓘ) where it is not the most common;
    the independence sentence of §4.9 question 1 wherever ordering is offered; a refusal by the
    function itself (records naming another role) said, the list left newest first. The detail
    keeps the Trainer's figure in its own card and shows every record as the API's record view
    (`_record_view`) with its contested state ("cannot be checked" is never uncontested), D4's
    pick and the others' difference, and the checkpoint's entries in every listed version's
    usage history. A Load from the ordered list passes the ordering to the shared Load, which
    writes the `model_load` entry; newest first writes none. A request D8 refuses gets no list
    (D8's three conditions named) and "Recorded test results of the model in use" from the API's
    read-only route function, by the served digest, opening no checkpoint, with each record's
    contested state as that route answers it (reasons naming no server path; since the M5
    review's P2-6, D5). *Review fixes
    (2026-10-21):* the page reads its data again after every Load, also one that leaves the
    listing unchanged (a refused reload, the model in use loaded again), so the usage history
    shows the entry that Load wrote, and selects the same checkpoint again after it; the
    dataset identity under the workspace select; narrow, choosing a row scrolls to its detail;
    the confirmation's buttons stay in view on a short window;
  - **D4 and D5 as planned:** ordering, disagreement and contested states, usage history, the
    deterministic-execution switch, with no change to scoring semantics;
  - **the Diagnosis tab's integration:** the shared layout, the identity display and the
    recorded results;
  - **the Training Console:** only its move onto the job runner and what shared components
    need, not a redesign of its forms. *Amended at the owner's request (2026-10-19, second
    mockup round):* its move onto the job runner; D8 on start and stop; the workspace chosen
    from the server list; its controls in a top run bar; the dataset identity shown at all
    times; a start refused when that dataset changed after it was shown; and the metric charts
    replaced by zoomable ones, with the Epoch Window removed. Its parameter fields are not
    redesigned; *as implemented (M5-2, 2026-10-21):* `src/webui/components/training_console.py`,
    one page under the shell's contract. A run bar that never scrolls: the Dataset select over
    the server's workspace list (the shared option label and dataset identity, a "Details ›"
    popover with the full fingerprint, what the manifest binds and the path relative to the
    workspace root), disabled and showing the running job's dataset while a training job runs;
    the status pill (never green for a failed or stopped run); one reason line (D8's short words,
    or the GPU job from the job runner and the lock's holder record, with "Open Test ›" for a
    test run); 🔒 Start, 🔒 Continue… and 🔒 Stop with the code's stop confirmation; a failed
    run's banner with its output tail. **Start sends the full dataset fingerprint the session
    showed**, and `TrainingManager.start_training(…, expected_dataset_fingerprint=…)` reads the
    manifest again through its one reader and refuses another one ("The dataset changed since
    it was shown; select it again.") before a parent is read, a run named or anything written
    or started; the API route takes the same check as an optional query parameter (409 on a
    mismatch, 422 for a value that is not a full lowercase SHA-256), through the same service
    call. *Since the review of `8242b47` (P2-2; implemented, its incremental review next):* the
    training process checks it again on its own one manifest read (`train_model.py
    --expect-dataset-sha256`, an argument, neither a configuration key nor a recorded setting,
    compared inside `read_training_inputs` before the graph and the samples are read), so a
    workspace republished after the runner's check is refused (`DatasetChanged`, exit 1, no
    run directory) rather than trained on (`tests/unit/test_training_dataset_expected.py`).
    *Root-cause round (implemented, not yet reviewed):* the comparison is the manifest reader's
    own (P22-S2): `read_split_manifest(…, expected_sha256=)` compares the digest of its one read
    before the bytes are decoded and raises the one `DatasetChanged`, also for a manifest that
    is gone, and both the runner's check and the process call it, the process checking nothing
    about the workspace before it, so a manifest torn, of another schema or gone with its whole
    workspace is said as changed by both instead of a traceback or "build training data" advice
    in the process. A continued
    run is bound to the parent shown the same way (P22-S1): `read_checkpoint(…,
    expected_sha256=)` compares before torch loads the file (`CheckpointChanged`, which carries
    the facts while each caller words the refusal, the console with the action for where the
    fingerprint was shown; early stopping's best weights a parent names are read through it
    too);
    `preview_continuation(expected_sha256=)` is the one comparison of a caller's digest (the
    Continue drawer sends the run list's model fingerprint, or the one a typed path's Check
    showed, and deletes its own comparison; the API takes an optional `expected_parent_sha256`);
    and `start_training` always hands the process `--expect-resume-sha256` with the digest of its
    own preview read, the read its placement, cross-field verdict and extend mode came from, so a
    parent replaced after the start is refused before it is loaded, never continued from or placed
    under another architecture's runs (`tests/unit/test_training_parent_expected.py`). The Data Paths section, its gated Save Path and the startup read of
    `.shepherd_training_config.json` are gone; the gated save function stays unused (nothing
    else calls it) for the owner's question "Save as the default dataset". "Continue…" is a
    drawer over the parameters: the run bar's workspace's checkpoints from the server's list (D8,
    since listing opens them) or a typed path, which only locates a checkpoint that list holds
    (since the M5-3 review; D8), the one check, the parent's recorded dataset
    fingerprint against the workspace's current one, and Continue Training disabled with the
    reason while they differ. The run view shows the job runner's latest run, or the run bar's
    workspace's latest (listed again every 10 seconds while the page is open): the used
    dataset fingerprint from its checkpoint (operators only; a read-only request is told why it
    is not shown), the snapshot sentence, the shared chart figure and the resources line. The
    page keeps its state in `gr.State` (the selection, the drawer, the last values sent, the
    dismissed banners) and is refreshed by the shell's timers (`queue=False`, no work while
    another page is shown), sending only what changed. *Round 3 (2026-10-22, F7; implemented,
    not reviewed):* the fast poll writes no session selection; a training job seen running in
    another workspace than the session's is handed to a queued render, which follows it only if
    it still runs there (the workspace change it makes runs the same chain as a dataset chosen by
    hand: with Continue… open, the parents are listed again), and every writer of the run bar's
    workspace (page open and its render, the select, Datasets' "Use for training ›", every
    render) runs in one queued group of one (`shell.TRAINING_SELECTION_CONCURRENCY`), so a
    workspace chosen after a job ended is never set back (BACKLOG 46). *Since the reviewer's
    incremental review of `2887506` (P2-NEW-1, 2026-10-23; implemented, not reviewed):* every
    piece of the run bar and the run view drawn from the session's selection (the select's
    value, the chip, the reason, Start, Continue…, Stop and Continue Training, the drawer's line,
    the run head, the snapshot sentence, the chart token) is written only by the queued
    listeners of that group; the fast poll writes the status pill (the job runner's state) and
    the chips, and hands every other change it finds to a queued render as it hands over a job
    running in another workspace (one hand-off), so a tick that crosses a choice never shows
    another dataset than the one Start would train (BACKLOG 46). The Datasets page's
    temporary bridge into the old Data Directory is
    deleted;
  - **added at the owner's request (2026-10-19):**
    - **navigation in two levels**: "Diagnosis (clinical)" and "Research (pre-clinical)";
      under Research one row of tabs in two labelled groups, Prepare (Datasets, Training) and
      Evaluate (Test, Models); Settings at the header's right; Diagnosis is the first screen;
      *as implemented (M5-2, 2026-10-20):* `src/webui/shell.py`, two `gr.Tabs` (so a cross-link
      switches both levels from Python, `PageContext.go`) that wrap and never use an overflow
      menu; Training is the default research page; the group labels are generated content, not
      clickable, with the grouping in the tablist's accessible name; the browser title follows
      the location; the header row holds the brand, two chips read per request (D8's answer for
      that browser, never a header value; the GPU job from the job runner and the lock's holder
      record, never "free") and Settings. The shell's docstring is the page contract the other
      pages build on (one builder per page, one context: the shared ⓘ, the timers outside the
      tabs and the page shown for their listeners to skip work, the chips, the shared model
      list, the served-model-changed trigger, each page's own style sheet registered beside its
      builder). A research page is read again only when it is the page shown (returning to
      Research refreshes that one page, never the other three, since Models' list opens every
      checkpoint). The page is always drawn light (Gradio's dark mode left its text unreadable on
      the dashboard's colours) and Gradio's own footer is off. Test and Models are built (the Test
      tab and Model Management, above; deployment guide §4.14);
    - **the Diagnosis tab's "Model in use" card**, directly above Run Diagnosis, so the model
      is known before a diagnosis, with "Change model…": a drawer on the one shared model list
      and the one gated Load that Models also uses (one component, two views, no second
      implementation); it replaces the Model Configuration accordion and the header's
      "Serving now" strip, so the identity is shown once; *the shared component as implemented
      (M5-2, 2026-10-20):* `src/webui/components/model_list.py`, with a clinical preset (the
      latest four runs, "In use" pinned) and a research preset (Models' table, every run); a
      page shapes its view (one architecture, groups such as "Ordered by …", one extra column,
      a note beside Load) without drawing rows itself. Listing opens checkpoints, so it is
      checked by D8 like the Load; the Load is D8 on its own request, the item found again in
      the server's list and its bytes hashed again, one confirmation from → to with the changed
      rows marked, D8 again on the confirm, **both columns read again** (what is served, as the
      whole served identity and data directory, and what would be loaded: the file's bytes, the
      workspace's graph and SP table; a change in either is said with the new values and
      nothing is reloaded until that is confirmed), the API's one reload (`run_reload`) with
      what the server resolves, bound to the model fingerprint shown (*since the review of
      `8242b47`, EB-1 of the root-cause round; implemented, its incremental review next:* the
      request's `expected_checkpoint_sha256` is compared on the build's own checkpoint read
      before publication, so bytes rewritten after the confirmation are refused, never served,
      and the after-the-fact "Reloaded, but not with the model shown." is gone; the API route
      takes the same optional field; *since round 3 of the review fixes, INT-R1, implemented:*
      the comparison is that read's own, before torch parses the bytes
      (`read_checkpoint(expected_sha256=)` inside the build), so a file rewritten, torn, of
      another graph or removed is refused as "not the model that was shown" before any model is
      built from it, and the comparison after the build is deleted), the served-model-changed
      trigger set when any part of what is served changed, and a usage history entry only for
      a list ordered by a cohort version's score; the page stops waiting
      after 180 s, counting in that list's own confirmation, and offers "Read again". Placing it
      (the card's drawer, Models) is the Diagnosis and Models pages' part; *the card and its
      drawer as implemented (M5-2, UI-B, 2026-10-21):* `src/webui/components/diagnosis_card.py`
      and `diagnosis_panel.py`. The card reads the status through the dashboard's one reader
      with a 5 s limit, per browser session (on load, when Diagnosis is shown, on the shell's
      5 s timer while it is shown, after each diagnosis, after a Load and on ↻), and names the
      model, its fingerprint and the dataset the checkpoint records it was trained on (that
      file alone read, only for a request D8 allows and only on a queued refresh; a read-only
      request is told "not shown"), the mode chips only when true and the recorded tests as a
      state from the ledger (read again on every refresh but the 5 s timer's, so a test
      recorded since shows when Diagnosis is shown again). Its states are words, not only
      colour: a change since this session's last read (dismissable), cannot check and stale
      (grey, "last known", never current), read-only (Change model… disabled with D8's
      reason), no model loaded, a graph without a trained model, and a model change open (the
      identity drawer never opens over it). The results badge compares the
      result's whole served identity, part by part, with the card's last read, read again
      after each diagnosis; a failed or older read never shows "Produced by the model in use".
      Change model… is D8 on its own request before the clinical list is read, and the drawer
      holds UI-A's list and Load unchanged; the Model Configuration accordion, its saved
      settings file read at build time and the "Serving now" strip are removed, and the page
      calls neither reload nor configuration writer itself (`POST /pipeline/config` stays for
      API clients). Diagnosis shows no Mode C number: the records are Models' (deployment guide
      §4.14, "Diagnosis (clinical)");
    - **Run Diagnosis greyed out and not clickable while no model is loaded**, with a bubble on
      hover saying no model is loaded; the API's demo answer for API clients is unchanged; *as
      implemented (M5-2, UI-B, 2026-10-21):* disabled when the card's last read succeeded and
      found no pipeline (an unreadable status leaves it on; a graph without a trained model
      too), and while this session's model change is open; a transparent shared ⓘ over the
      button opens the bubble on hover and on keyboard focus, and the reason is also written
      under it. A primary button's white text is at least 4.5:1 at rest and on hover (the
      theme's own was 2.98:1 on hover), and a disabled one is grey, not a faded accent;
    - **the dataset identity**: the workspace name, its build time and one fingerprint, the
      first 12 hex digits of the SHA-256 of its `split_manifest.json` (compared in full,
      never by the short form), which binds the graph files, both sample files and the dataset
      record, so two different dataset builds always differ; *as implemented (M5-2,
      2026-10-20):* one renderer for every page (`src/webui/components/renderers.py`): 12 hex
      shown, all 64 in the tooltip and on Copy, more digits when two listed workspaces share the
      first 12, every comparison on the full digest; the same module draws a model row and the
      Model Facts, with a checkpoint's recorded tests as a state from its ledger, never a
      result's number;
    - **the build time is recorded from now on** (the owner, 2026-10-19): the workspace builder
      writes a `workspace_build.json` beside the manifest (`built_at` in UTC and the code
      revision), descriptive and not bound by the manifest, so two byte-identical builds keep
      one fingerprint; a workspace built before it shows "build time not recorded" with its
      sources' declared releases, never a file modification time; *as implemented (M5-1,
      2026-10-20):* `write_workspace` writes it after the manifest, with schema version 1 and
      `split_manifest_sha256`, the digest of the manifest it describes, so a record left
      beside another manifest reads "not recorded" (`read_workspace_build`); the server's
      workspace list shows it with the full fingerprint, the dataset record's origin and
      binding state, the declared releases, the sample counts and whether it is trainable;
    - **a read-only Datasets page** over the server's workspace list; *as implemented (M5-2,
      2026-10-20):* `src/webui/components/datasets_page.py`, on the server's list
      (`list_workspaces`, read through the dashboard's one workspace reader,
      `src/webui/components/workspaces.py`, which the model list's select uses too), with the
      markers "serving reads this workspace", "same dataset as served" (the full fingerprint),
      "in your Training run bar" and "not trainable: <why>" ("no split manifest" when the file
      is absent, "no readable split manifest" when it cannot be read); the details show the path
      relative to the workspace root and how the workspace compares with the others ("Same
      graph build as …, another cut: …"), and no reason shows an absolute path to any request (a
      link's target outside the root, a refused root setting); the manifests are read once per
      refresh; "Use for training ›" sets this browser session's workspace for Training and opens
      it, changing nothing on the server. Nothing on it opens a checkpoint, so it is not gated;
      *(2026-11-29, on `claude/datasets-pipeline`: no longer read-only; three views with gated acts,
      the M5 follow-up above)*
    - **the charts**: axis-aware wheel zoom (over the X axis only X, over the Y axis only Y,
      inside the plot both, centred on the cursor), drag to pan, one-click and double-click
      reset, keyboard equivalents, and the view kept across the periodic refresh. Neither
      Gradio 5.29.1 nor 6.30.0 does this with its own components (tested in a browser: the
      native plots have no wheel or Y zoom, and `gr.Plot` rebuilds the chart on every data
      change), so a small vendored chart library (uPlot, MIT) with the project's own interaction
      code is used, loading nothing from the network; *as implemented (M5-2, 2026-10-21):*
      uPlot 1.6.32, byte-identical to its npm tarball with its licence and a README of digests
      (`src/webui/static/vendor/uplot-1.6.32/`, a test checks each sha256 and that each file is
      served), and one chart component: a Python builder (`src/webui/components/charts.py`,
      one `gr.HTML` with a static template, its scripts only in that component's `head=`) and
      one script (`src/webui/static/js/shep_charts.js`, `window.ShepCharts`) taking curve
      groups as data, colours by label, the second series also dashed. The value is a small
      token (the run and its row count); the data comes through the component's server function
      for a run the server lists (never a path), rounded to about six significant digits, and
      only when the token changed. The four charts share one epoch view and keep one value view
      each; the view is kept per run in the browser tab across refreshes, page switches and a
      reconnect reload, and while zoomed during a live run a button counts the new epochs. Two
      uPlot 1.6.32 defects are worked around in our code (log-axis ticks for a minimum that is
      not a power of ten; a locale `Intl` refuses), as is its leaked mouse listener. Checked in a
      browser with controlled metrics: the gestures, a zoomed view held through polling, a
      changing series set, a re-mount and a server restart, and a log grown to 5000 epochs with
      flat listener, chart, canvas and observer counts. *As fixed after the reviewer's review of
      M5 (2026-10-22, its P2-5; implemented, the incremental review and the GB10 acceptance to
      follow):* a reply is drawn only if it answers the newest request and the token the
      component holds now, so a late reply no longer brings a run back after the selection was
      cleared, or after A shown, B pending and A again (the sequence number alone was never
      advanced by a clear or by a return to the run drawn). Each condition has its own job,
      pinned by its own scenarios since the root-cause round (P2-5-F1; implemented): the token
      held now drops a reply for a token no longer asked, and the sequence number lets the
      newer of two calls for the same token win, since the server's answer can change between
      them (the run no longer listed, more rows read). Found while fixing it and fixed in
      the same change: Gradio 6.30's client answers a failed server call with `undefined`, which
      the chart read as "This run is no longer listed."; it is now a failure, retried every 3 s up
      to 20 times for each token (the budget was shared by every run) and said ("The charts could
      not be loaded. Trying again…") unless the run is already drawn; another run's curves never
      stay under the run asked for, a clear leaves no zoom note, and a zoom made within 250 ms of
      a clear is kept for its run. While the reply for a run other than the one drawn is
      outstanding the figure is busy (`aria-busy`, hidden with `visibility` so its charts are
      kept and measured, the toolbar's view buttons idle) and says "Charts loading…"; never for a
      retry or for new epochs of the run drawn. Checked again in a browser (Chromium, a scratch
      app whose server function is delayed or fails on demand): the cue, A pending then cleared,
      A to B pending to A, the chart, run label and Export CSV agreeing, new epochs without the
      cue, a failed call and its retry, the narrow layout and a server restart; `8242b47` fails
      the same check (A drawn after the clear, B drawn under A, "no longer listed" for a failed
      call). Left as it is: the run drawn whose newer rows keep failing until its retries are
      spent stays at its older epochs without saying so (BACKLOG item 41);
    - **the Epoch Window's two defects** fixed with its removal: returning to "All" never
      cleared the locked range (Gradio drops `x_lim=None` from an update), and the refresh
      cache shared by every browser session left a reloaded page or a second browser showing
      "IDLE" and empty charts. *As implemented (M5-2, 2026-10-21):* the Epoch Window is
      removed, and the poll cache, the banner and the last values sent are each browser
      session's `gr.State`, so a reloaded page or a second browser shows the real state at once.
    Recorded for later, not in M5: dataset building and management in the WebUI, a release
    designation for diagnosis, model comparison and housekeeping, navigation follow-ups, and
    exporting and importing a model with its dataset (BACKLOG items 29 to 33).
- **Layout and help** (BACKLOG item 27): in an ordinary window at normal text size, with no
  details expanded, the main operations fit on one screen as far as possible, clear and
  uncrowded. Text is never shrunk, content never clipped and warnings never hidden to avoid
  scrolling. The layout follows the browser's usable width and height, not the monitor's
  resolution.
  - **Wide:** the Diagnosis tab is input, candidate list and the selected candidate's details;
    selecting a candidate updates one fixed details area instead of adding content below. *As
    implemented (M5-2, UI-B, 2026-10-21):* three panels, each scrolling inside itself; the card
    and Run Diagnosis are the last item of the input panel's scroll body, sticky at its bottom,
    and from 1707 × 870 up the input panel does not scroll in any one card state (checked in a
    browser; a change notice together with a grey state can still scroll it a little at that
    size); the identity drawer covers the details panel, the change-model drawer the
    candidates and the details.
  - **Narrow or portrait:** candidates and details can be switched, and the necessary vertical
    scrolling is allowed, without nested scroll containers. *As implemented (M5-2, UI-B,
    2026-10-21):* the panels stack (input, the card and Run, the results, the details) and only
    the page scrolls, as the mockup draws it, rather than a switch between them.
  - **Help:** an ordinary field's help sits behind one shared "i" control that works with the
    mouse, the keyboard and a click, can be dismissed, and stays readable when the pointer
    moves into the bubble. Long explanations go into the details area. A refusal's reason, a
    job's state, a synthetic workspace and an unverified source stay visible as short text.
    *As implemented (M5-2, 2026-10-20):* `src/webui/components/help.py`, a registry of help
    texts by component `elem_id` and one head script (the alternative, restyling Gradio's
    `info=` in place, was not taken: Gradio 6.30 puts `info=` inside the field's label, and a
    state-bearing text such as the HGT/AMP refusal travels in it). Every ordinary help text of
    Diagnosis, the Training Console and Runtime Settings moved behind it; `info=` now carries
    only texts that must stay visible. The texts are escaped once in Python and shown with
    `textContent`; the bubble opens on hover, focus and click, stays open while the pointer is
    in it, pins on click and closes on Esc or a click outside; the field's input is labelled by
    its title and described by the help, and a click on the title still focuses the field; the
    bubble is drawn in the dashboard's font, on the side of its ⓘ with room, and never taller
    than the window.
- **The served identity is shown together, never merged.** The identity serving now and each
  result's own identity are kept apart. One shared block shows a readable summary by default;
  expanded, it shows either one in full, with its digests to copy. Beside a result, one of
  three states:

  | State | Shown as |
  |---|---|
  | The full identities are equal | The result's source is what is served now |
  | They differ | The result came from an earlier pipeline; the differing parts can be viewed |
  | What is served cannot be read | What is served cannot be checked yet |

  The whole structure is compared, never a checkpoint or a short digest alone. A reload never
  rewrites a result's source, and the CSV and Markdown exports always use the identity the
  result kept. A status that could not be read, or is stale, never leaves "equal" showing; the
  status is refreshed through the existing flow, with no second provenance system.
- **Acceptance:**
  - the UI and the CLI share the import, measurement, registration and provenance checks: no
    second reader, scorer or ledger, and no fallback to the old pipeline;
  - GPU jobs exclude each other; a stop affects only its job type; a failed or cancelled job is
    never shown as a success;
  - whether a report was kept and whether it was registered is said as the publication contract
    defines, never inferred from the job's exit alone;
  - a direct call to a gated API route or Gradio event meets the same D8 check;
  - the chosen model and cohort are checked again by the provenance contract when the job
    starts, never trusted from an earlier preview;
  - after a model switch no other model's records show; validation, Mode C, coverage, R10 and
    provenance states stay apart, and *unverifiable* is never shown as zero;
  - "A produces a result, B is reloaded, A's result is viewed and exported" keeps A's source;
  - the layout is checked landscape and portrait, at high DPI and zoom, with long disease names,
    many results and warnings, recording the viewport and zoom used; neither content nor the
    main operations are clipped.
  *Checked against the code (M5-3, 2026-10-21):*
  - shared checks: the Test page's import calls `prepare_import`/`commit_import`
    (`src/evaluation/cohort_registry.py`, as `scripts/import_cohort.py` does), Start test runs the
    real `scripts/measure_scorer.py` through `TrainingManager.start_test`, and Register calls
    `register_report`. Holds;
  - exclusion, stop per type, never green: `src/utils/gpu_lock.py` and the job runner
    (`tests/unit/test_job_runner.py`),
    `test_training_page.py::test_a_failed_or_stopped_run_is_never_green`,
    `test_webui_test_page.py::test_the_pill_is_never_green_for_a_failed_or_cancelled_run`, probe
    W7, W8, W11. Holds;
  - kept and registered from the publication contract: the runner reads the outcome file and
    `registration.report_state`
    (`test_kept_and_registered_come_from_the_disk_not_the_exit_status`; probe W8, W9). Holds;
    since the M5-3 review a cancel cannot fall between publishing and the usage history, or
    between a ledger record and its history entry (`src/utils/interrupts.py`);
  - direct calls: every gated API route (`OPERATOR_ONLY`; probe W2, W5) and the M5-1 dashboard
    events (`test_operator_access.py`) are called through Gradio's HTTP API. Of M5-2's events,
    Test's Start and the model list's refresh are called that way in unit tests, and Training's
    Stop, Test's Start and Register in the probe. Preview, Commit, Cancel, Add note, the intake
    and checkpoint lists, and Load with its confirmation are refused in handler tests with a
    read-only request; adding an HTTP call for each would complete this item;
  - checked again at start: `--expect-checkpoint-sha256`/`--expect-version-sha256`
    (`tests/integration/test_job_runner_measure.py`, probe W10), the dataset fingerprint at
    training start, and the import's commit preparing again. Holds;
  - no other model's records after a switch, states apart, *unverifiable* never 0: records are
    found by full digest (`model_list.recorded_tests_for`, the read-only route), and Trainer
    validation and Mode C sit in separate cards and columns. Holds; since the M5 review's P2-6
    the API route carries each record's contested state too, from the function the dashboard
    uses (D5);
  - A's source kept: exports carry the result's own `served_identity`, and the badge compares the
    whole identity (`test_a_result_older_than_a_load_says_how_many_parts_differ`). Holds;
  - layout: **not yet recorded** (as written). The screenshot matrix (1920×1080, 1707×870, 1536×760,
    1440×900, 1280×720, 1080×1920, 200 % zoom; M1 and read-only) was M5-3's next step. *Since:* the
    layout was checked, functionally, in the WebUI's manual rounds at the owner's window (F1 wide and
    again after narrow at `f9202b6`, the narrow layout's lower charts by the owner's report only; the
    read-only tab in the close-out at `773dc4a`; `m5-webui-acceptance-2026-10-25/`), not accepted as
    usable: the collapsed Training run bar's blank area is BACKLOG 52 F. The full matrix was not run
    and is not an M5 gate (the design skill picks its checks by risk; BACKLOG 52).
  The GPU acceptance uses the existing tools and a qualified model, centred on starting and
  stopping jobs, their exclusion, registration and UI operation; long training, S10 and the
  memory investigation are not rerun unless a related regression appears. *The probe's part,
  as implemented (M5-3, 2026-10-21):* the deployment probe's acceptance run
  (`scripts/probe_deployment.py --m2-acceptance --device cuda`) carries M5's acceptance where
  it runs headless, every probe required. A5 records the installed packages against the
  `uv.lock` beside the checkout by name and version, and whether that lock is the one
  committed at the tested commit, so a set that differs from it (versions moved past the lock,
  a package installed twice, packages an older lock left behind, told apart from what the
  deploy scripts install after the sync) is stated, never hidden, and said again beside the
  acceptance's verdict. On the demo, after M4's T1–T6 and on the probe's own deployment under
  its work directory: the server's lists by name and digest, resolving only what they list
  (W1); the service started as the launcher starts it, in M1 and read-only, where D8 allows a
  loopback request and refuses a forwarding header, a foreign Host, a foreign Origin and a
  cross-site request on every API route its dependency gates and on three gated dashboard
  events (Training's Stop, Test's Start and Register), and refuses them all without M1 (W2,
  W5), with off loopback asked of the application in process (W6); no cross-origin grant on
  `/api` or `/ui` (W3); the route guard refusing the `file=` URL forms it tries, none
  reaching Gradio's URL fetch (counted in process), and `process_recording` and uploads before
  the body is read (W4); a busy GPU lock refusing the runner and both CLIs naming its holder,
  released when the holder is killed (W7); a test run through the job runner from the
  server's lists, its outcome file, its report kept and not registered, its usage-history
  entry, a training stop meanwhile refused (W8), then registered from the store, a copy
  outside it refused (W9); a start for another model or cohort failing before measuring,
  nothing kept (W10); a training job holding the lock while a test start, a test cancel and
  the CLI are refused, its stop ending it as stopped (W11). On the real workspace, before R8:
  the workspace as the server lists it, a test run through the runner kept and registered,
  and a training job started and stopped (RW1–RW3). Every M5 setting is the probe's own
  while M5's probes run, so they never use the deployment's lock, root or registry (W1 and RW1
  read the deployment's lock once, as M5's probes begin, and state whether a job holds it
  then). Not the layout or a browser
  session, which the screenshots and the owner's use cover. *After the review of `8242b47`
  (implemented, its incremental review next):* W11's and RW3's training job holds the GPU by
  configuration (a million epochs, early stopping as long), and that it runs and is the lock's
  recorded holder is checked before a test start is tried and after the measurement CLI is, so
  a job that ended meanwhile fails the probe as one that could not hold the lock, never as a
  pass, a skip, or a start or the lock failing to refuse, and a test run that a start not
  refused began is stopped (W11/RW3: on the reviewer's CPU the demo job stopped early within a
  second and released the lock before the CLI ran); without `os.waitid` (Windows, macOS before
  Python 3.13) they fail saying so. The earlier measurement probes take a lock of the probe's
  own under its work directory, since a CLI now refuses without one, and so do not exclude a
  deployment job running meanwhile. *Since the review of `8242b47` (INT-1, W11-1, W11-2, W11-4
  and INT-2 of the root-cause round; implemented, its incremental review next):* the hold is
  applied where both probes start their job (`_held_config`: no pause, no parent and no
  extension either, whatever the settings name), and one bracket covers the whole check: the
  start, the cancel, the training status and the CLI are observed, the job is checked again,
  and only then is any answer judged. The runner's record of training, read after the start,
  the cancel and the CLI, says what reached it: the first of them after which the runner says
  a stop was asked of it fails as reaching training, and a job that ended with no stop asked
  fails naming the action during which it ended and how the runner says it ended (a crash and
  a signal sent outside the runner's stop look alike there); without `os.waitid` W11 and RW3
  fail before they start a job. M4's flow names the
  probe's registry as the deployment's once for T1–T6 and once for RT1–RT3, not per call, so
  T5 and RT3 read the loaded-model route's D5 state from the probe's report store and require
  their record uncontested, observing P2-6 end to end (before, they accepted "cannot be checked"
  from a fresh shell, and from the operator's shell listed the deployment's registry). The
  training probes (D1, M2, M9, R3, R4) take no GPU lock at all, not even the probe's own: they
  call the production trainer in process, and `train()` takes no lock, only the program entries
  do (`train_model.py`, `measure_scorer.py`, `setup_demo.py --train-model`); they exclude
  nothing either, so the acceptance is run while no managed GPU job runs.
- **Two checkpoints:** the layout direction, confirmed once on a thin, operable prototype in the
  existing Gradio, showing representative wide and narrow layouts and the identity switch (a
  static image may help, but cannot stand in for zoom, scrolling and keyboard checks); then M5's
  delivery for review, once. The owner asks for a mockup before UI work starts and screenshots
  at its completion for acceptance (2026-10-19). Component choices, spacing and wording are
  engineering's; a question is raised only for new product behaviour, a data-format or
  compatibility change, going beyond the deployment boundary, or a conflict with a decision.
- **Not in M5:** a new frontend framework, a site rewrite, a generic UI platform or job
  scheduler; the institution's multi-user remote deployment, a reverse proxy, accounts and
  permissions; real institutional data, MyGene2's terms, clinical metrics and acceptance
  thresholds; a new scorer, Mode D or B-1, choosing a model by test score; branch training,
  the AMP study, HGT Edit 2, other hardware backends and the memory attribution.

## 7. Out of scope

- Downloading cohorts by URL.
- Signing records, an append-only log or a hash chain (D2).
- Refit, and a synthetic test partition (`EVALUATION_COHORTS.md` §5).
- Auto-selection by test score.
- Pooling MyGene2 with the institutional cohort.
- Patient-level display. *(Patient-level reference rows on Diagnosis, built in K6, are open
  against D7: the owner decides, `BACKLOG.md` 62; D7.)*
- B-1, which is not built (`DISEASE_SCORER_POLICY.md` rev 11, rev 12). *(This bullet also named
  Mode D, removed in K7, and the Training Console's exposure, behind D8 since 2026-10-19.)*

*2026-10-27:* evaluating patients-like-me and the gene task is no longer out of scope: §8 designs
it for work package B. B-1 as a raw-cosine ranking is not built (`DISEASE_SCORER_POLICY.md` rev 11).
*(2026-11-09: K4 built it (§8.3–8.4 as built), so its bullet, "Evaluating Patients-like-me and
causal gene discovery.", is taken off the list.)*

## 8. Task-aware evaluation for the paper-aligned stages (design revision 2, 2026-10-27)

**Status: built and merged** (K2–K6, closed at K8; #131, `db8ee5a`; the opening status says what
the GB10 acceptance covered). Deferred out of K8, among others: the base's formal held-out KG test
(§8.1; `protocols.BASE_MESSAGE`, N1), comparing, querying and exporting task records
(`BACKLOG.md` 63, N3), the patients-like-me reference set and R10's exposure scope; §8.6's
institutional-approval record does not exist yet (§8.6 is design). *(2026-11-10: N1's measurement
is built since, research comparison Stage 5a, and `protocols.BASE_MESSAGE` retired with it: §8.1,
"The KG link-prediction measurement as built".)* *(History: designed as
revision 2, 2026-10-27, and built on `claude/paper-aligned-two-stage`.)* Revision 2
applies the reviewer's decision record of 2026-10-27 (multi-positive metrics, patients-like-me on
Diagnosis, the archived Mode C/D). The recipe it measures is
[`scorer-retraining/README.md`](scorer-retraining/README.md) §2, whose §2.6 (E1–E7) holds the
metric rules this section applies; the records are `PLAN_PROVENANCE_CONTRACT.md` §9. It reuses
this plan's infrastructure:
- the cohort registry, `measure_scorer.py` and the measurement engine;
- the report store, the one registration function and the sidecar;
- R10 and the usage history *(the design also named D4's ordering, which never ordered a task
  record and retired in K8-6d; `BACKLOG.md` 63)*.

It adds a task, a metric schema and a scoring identity to the same entry. There is no second
evaluation, report, ledger or registration system: one entry and one metrics module, and each
protocol names its evaluator function (`task_measurement.TASK_RUNS`: disease, gene,
patients_like_me). *(The design, 2026-10-27, said "and no evaluator per task".)*

### 8.1 The base: link-prediction validation

- **The split.** The edge split artifact, by digest, cut on the reference graph view (README G1),
  with reverse edges in the same part. Validation and test message passing use training edges only.
- **What is evaluated.** Every validation edge once, in a seeded fixed order and fixed batches,
  against negatives drawn by the source's same-relation rule within each batch under a recorded
  seed. A negative never equals its positive; other true edges are not filtered, so a negative is
  not claimed to be a proven non-relation. The edge-uniform weighting differs from the source's
  node-uniform draw, and that is recorded.
- **Metrics.**
  - **LP accuracy at raw score > 0.** For binary single-label predictions this is the micro-F1 the
    paper selects on, so it is reported once, not twice.
  - **ROC-AUC and AP** beside it, whole-set statistics; with one class missing they are undefined
    and said so.
  - **Aggregation over the whole set** (correct over total). The source averages per batch; that
    difference is recorded.
- **Embeddings** come from the forward rule of the model spec (README §2.8).
- **Selection.** The full schedule runs and the best validation epoch by LP accuracy is restored
  (early stopping disabled, as the source). A finetune child records its selection as
  `{"rule": "the operator's choice of base checkpoint", "parent_logs": <the base's logs>}`
  (`scripts/train_model.py`). The validation report's digest is designed (2026-10-27: the
  selection rule and the validation report's digest), not built: no validation report artifact
  exists, so no digest of one is recorded, a gap against the design. Test edges never take part in
  selection.
- **Not a patient-task claim.** A base has no task head, so no patient-task MRR is a property of a
  base.
- **The held-out boundary.** A finetune's validation, tests and serving pass messages over the full
  view, and the gene task's SP uses it too (README G4, §6). After that exposure, LP figures on the
  held-out edges are never called held-out.

**The KG link-prediction measurement as built** (research comparison Stage 5a, 2026-11-10, on
`claude/research-comparison`, not merged; the owner's O3). N1's formal KG test and a family's
common read-out use one protocol and one evaluator; their data role, exposure and research
question are described apart.

- **The protocol.** `kg_link_prediction` (`src/evaluation/protocols.py`) takes any model whose
  capability description lists a link-prediction head with DistMult's scoring semantics, a base
  and every finetune alike, and measures a KG edge set (`kind` `kg_edges`) of any role, `train`,
  `val` or `test`, recorded as it is.
- **The data.** The version's stored pairs (`pairs.bin`, the LP core's pair rule on the role's
  part of the recorded split), read once and compared with the digest the version binds before
  they are parsed. A `val` set's pairs are base validation's.
- **The scoring.** The one LP core, `score_lp_pairs`, over the full-view vectors of the version's
  message-passing graph, the split's train part with the view's node types, for every model; no
  full-view variant. The measured edges are never in it for roles `val` and `test`; for `train`
  they are, and the version and the exposure say so. The run draws from no random generator.
- **Metric schema 3.** LP accuracy (raw > 0 for a positive, raw <= 0 for a negative, over both),
  ROC-AUC (average ranks), AP and lp_loss over the whole set, each with its unit and denominator,
  and the counts with theirs (`n_samples` the version's positive edges, `n_ranked` the pairs,
  `n_ground_truth_absent` 0); a metric that cannot be computed is a status, never a number.
- **The outputs kept** (F4). `scores.bin`: each pair's actual raw scores and state, keyed to the
  pairs file's rows, streamed in chunks into the run's new directory and placed whole, never
  replacing a file; then `report.json`, the commit point, naming it by digest and row count. The
  scores file, the pairs and the summary verify each other.
- **The exposure** (`src/evaluation/exposure.py`, definition `kg-lp-exposure/v1`). A top-level
  report block, with its sources (the checkpoint's model record and the version), read from the
  record's `graph_exposure` in its one writer's words (`src/models/bundle/record.py`). Its
  readings: held out relative to the recorded training and validation graph use (a base on its
  own test set), k of n (its val or train set, or a model of another split of the same view),
  after full-view exposure (a finetune), or exposure not recorded. It is never a gate, and the
  negatives are rule-generated, never proven non-relations.
- **Refused before anything is written:** a pairs file that is not the bytes bound, or a record
  that contradicts them; a recorded split that does not rebuild from the view, or pairs that are
  not the role's edges; another graph view than the model's (no node mapping between views: a
  capability gap, not a research rule); a file without a model spec; a protocol and data kind
  that do not match, `--split` included; `--training-evidence`; a version with no pair. A model of
  another split of the same view is measured, not refused.
- **Not yet:** registering its report (research comparison Stage 6: until then the run offers no
  register-later command and says why); its run from the Test page with R10's evidence chosen by
  kind (Stage 7). Until Stage 7 the Test page offers KG link prediction whatever the chosen
  version's kind: a finetune on a supplied cohort has two options, so neither is preselected, and
  a run on a KG edge set started while R10 evidence directories are set is refused for
  `--training-evidence` after it starts.

*(2026-11-10: its report is registered since, research comparison Stage 6: the register-later
command is offered and `--record` registers it, its ledger record keeping the run's exposure block,
counts and metric statuses; §4, "Current rules", Registering and Showing. The Test page's offer
stays Stage 7's.)*

*(2026-11-10: the Test page's offer and the run from it, research comparison Stage 7: the
Measurement options are the protocols that take the model and measure the chosen version's kind,
so a finetune on a supplied cohort is offered its task's measurement alone, chosen, and KG link
prediction alone on a KG edge set; the job runner chooses R10's evidence once by the version's
kind, so a run on a KG edge set started from the page with R10 evidence directories set is given
none and runs.)*

### 8.2 The disease task

- **Candidates:** every disease of the view, computed exactly in chunks. Truths stay among the
  candidates, and no ANN is used.
- **Ranks:** exact ties by average rank (README E3); the screen orders ties by stable id. A case
  whose truth is not in the view is refused at import, or listed as not rankable for this
  configuration with its reason, and counted.
- **Readings:** pooled positive-pair MRR and top-k (E1, the selection metric), macro per-case figures
  beside them (E2), coverage and the conservative reading (E5).
- **The denominator** is every case of the cohort version; import exclusions are reported apart and
  post-import figures are never called end to end.
- **Two splits, two contracts.** The KG edge split and the patient split differ. The paper's patient
  split is disease-disjoint, which does not remove validation diseases from the KG. Held-out links
  are never put back into the base's training input. What each stage saw is recorded
  (`graph_exposure`).

### 8.3 The gene task

- **Input and truths.** The patient's candidate gene list is an input at each request
  (`candidate_genes`), and the truths are the causal genes, all of them positives (README F9). A new
  list never needs a retrained model.
- **Candidates and denominators.**
  - The candidates are the patient's own list, with no upsampling. Its length is reported, since a
    rank depends on it.
  - An unmapped candidate gene or phenotype is excluded and reported per case ("N mapped of M
    submitted"). A case is not rankable when no causal gene maps.
  - A case whose needed distances are unreachable or incomplete (README §6) is non-scorable, with its
    reason, and stays in the denominator.
- **Readings:** E1 (selection), E2, E5, with the SP bounds and η in the scoring identity.
- **Data roles.** The paper put part of MyGene2 and DDD into the gene task's training ("disease-split
  training"), so a source's name never proves independence. Roles, versions and overlaps are
  recorded through the registry and R10.

### 8.4 Patients-like-me

- **The reference cohort.** A registered cohort version, embedded with the same checkpoint and
  representation version as the query. Results, exports, caches and reports name it.
- **Positives and exclusions.**
  - A pair is positive when the two patients' causal-gene sets intersect; the query itself is
    excluded by stable case identity, also when query and reference lists are ordered differently.
  - States kept apart (E4): no other positive in the reference set; no reliable truth; input
    excluded; model run failed. None of them is a recall of 0.
  - Vectors from different finetuned models never share an index.
- **Readings:** pooled positive-pair MRR and top-k (E1; validation selection queries each validation
  patient against all other validation patients), macro recall@k = relevant patients found within
  the top-k threshold ÷ all relevant patients in the reference set, averaged over eligible queries
  (E2), and coverage (E5). A count over k is precision@k.
- **Search.** Exact search, chunked, keeps the scoring contract. ANN would need its own declared
  approximation policy.
- **On Diagnosis (this round):** a reference cohort version chosen from the server list; candidates
  show research id, rank, similarity and the recorded HPO terms and diagnosis or gene; no name or
  contact field. A known causal gene is truth or reference context, never an input for an unknown
  query. K6 built these rows, in the CSV and the report too. **Open (owner; `BACKLOG.md` 62):** for
  an institutional reference cohort they conflict with D7's aggregates-only rule; today's reference
  cohorts are synthetic functional fixtures, and the choice is made before an institutional cohort
  is registered as a reference.

### 8.3–8.4 as built (K4, 2026-10-27)

- **Measurement:** `measure_scorer.py --mode gene` ranks each case's own list;
  `--mode patients_like_me` ranks each patient of the measured cohort against all the others. A
  generated split is measured through the workspace's functional fixture of that split (recorded as
  `task_fixture`). A registered version's cases carry genes when its source listed
  `causal_genes`/`candidate_genes` (the optional import fields). The manifests name η, the SP
  bounds and the augmentation (gene task), and the self-exclusion rule (patients-like-me).
- **Serving:** the reference cohort version is resolved by the API in `SHEPHERD_REGISTRY` and
  read against its bound digest. Its graph binding must be the served graph's. The pipeline
  embeds the version once per samples digest.

*(2026-11-10, research comparison Stage 5b on `claude/research-comparison`: a registered generated
split is measured through the copy of that fixture it keeps; a version that keeps none is refused
as a stated data gap; §4, "Current rules".)*

### 8.5 Manifests, ordering and registration

*Today (2026-11-09); the 2026-10-27 design is the history block at the end.*

- **Manifests.** A task report has the same manifest fields as every measurement. Its `mode` is the
  protocol's name, and its evaluator gives the values: `metric_schema_version` 2,
  `candidate_construction`, `score_semantics` (for the gene task with η, the SP bounds and the
  augmentation), `model_construction` and `canonical_tie_policy_version` `average-rank/v1`
  (`src/evaluation/task_measurement.py`). The graph view's digest is in the report's
  `sampler_evidence`. No field gives a per-record manifest schema version. A patients-like-me
  measurement names no separate reference cohort: it ranks the measured version's patients against
  each other (§8.3–8.4 as built).
- **The ledger** is schema 4, and the one reader reads schema 3 and 4 (K8-6r.2; §4, "Current
  rules"); its key fields are unchanged.
- **No ordering.** Nothing is ordered by test score (K8-6d, `3ed3938`). Every record, a kept Mode C
  or D one included, is shown by one generic display under its recorded mode, and none is named,
  ordered or hidden by its mode (K8-6e.2, `6992597`). The Mode C/D comparison is archived by the
  owner: not run again, not a prerequisite, not marked as passed (policy rev 12). "Archived" means
  that the build no longer runs Mode C or D; it does not restrict research, and whether two results
  are comparable is the researcher's judgement: the platform records each result's conditions
  (rev 15).
  Comparing, querying and exporting task records is the set direction (`BACKLOG.md` 63, N3); a
  default order and the figure per task are the owner's, proposed when needed.
- **Registration** is one function, `register_report`, by the verified run (§4, "Current rules"),
  with the protocol in the record (`mode`). A kept report of any mode registers under its own mode
  when its manifest carries exactly the current field set and it passes registration's checks
  (the store, the version, the report's digest and the checkpoint), and a repeat answers
  `already_registered`. `build_record` refuses another field set and names the fields: a format
  rule, not a mode rule (`src/evaluation/sidecar.py`).

*History (2026-10-27 to K8-6c): §8.5 as written, kept verbatim.* *(2026-11-09: today's rules are
the bullets above; K8-6c is `701d743`.)*

- **New manifests** name the task, the metric schema, the scoring identity, the candidate universe,
  the reference cohort (patients-like-me), the graph view and the forward rule, with a per-record
  manifest schema version. The ledger's file-level schema stays 3 and its key fields are unchanged.
- **Ordering (D4)** groups records by one task, one cohort version, one protocol and one scoring
  semantics. Historical Mode C/D records are listed read-only, apart, never ordered with new ones.
- **The archived comparison.** Mode C/D is archived by the owner: not run again, not a prerequisite,
  not marked as passed. A new-spec model is never measured as Mode C and called comparable with
  historical numbers.
- **Registration** stays one function, with the task in the record. Old manifests are not accepted
  for new registration; their reports stay readable. *(Withdrawn by policy rev 15: a kept report
  that the shared checks read registers by the general rules; see the K7 bullet below.)*
- **Where the refusal lives (K7, 2026-10-29).** The refusal of an old mode is made in
  `register_report`, the one writer, right after it reads the stored report and before anything is
  written; never in `build_record`, which the report store also uses to read every kept report,
  so a gate there would make every kept C/D report unreadable. **Mode D:** since K7 a kept D report
  is refused there ("… is a Mode D report (the served ranking), and Mode D was removed in K7 …"),
  through `--record`, `scripts/record_evaluation.py` and the Test page's Register alike; the
  registry and the checkpoint directory are left byte for byte as they were, the report still reads
  as before (mode D, its D5 key state), and a ledger's existing D record stays and does not stop the
  next registration. **Mode C:** the same refusal, for a C report, lands at K8 in the commit that
  moves probe T2, T3 and RT2 to task reports; until then a kept C report can still be registered.
  **Withdrawn (policy rev 15):** no registration refusal keyed on a mode stands. K8-6c removed the
  Mode D one, and the Mode C one never landed: a kept C or D report registers by the general rules
  under its own mode, and a repeat answers `already_registered`.

### 8.6 Clinical evaluation status: three kinds of evidence

*Design (2026-10-27), not built as a whole: no institutional-approval record exists in the code yet,
and the clinical adoption it serves is open (owner, then the institution;
[`scorer-retraining/README.md`](scorer-retraining/README.md), "Not decided here, and open").*

These are axis 3 of README §5. They are not one promotion line.

1. **Validation selection:** a selection step, not clinical validity.
2. **Registered test reports:** each names its cohort version and protocol. Registration is not a
   pass, and one model may hold several reports with different conclusions.
3. **Institutional approval:** carries its scope, and is never generated from a score or a
   registration state.

Each is derived from its own record. The doctors' model selector also shows the task, the required
inputs, the applicable data and the model's identity.
