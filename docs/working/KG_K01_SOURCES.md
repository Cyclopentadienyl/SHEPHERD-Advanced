# KG K01: pinned source versions, part 1 as built

**2026-12-20. BACKLOG 123, part 1 (commits 1–4 and this docs commit).** Built on the branch `wt/k`, on
`7dc2ce62` (the K regressions' fix round 4); not merged into `main`, not reviewed externally, not accepted on the
GB10, not deployed. Synthetic data only; every download came from a loopback HTTP server
(`--allowed-host 127.0.0.1`). Part 2 (commits 5–6, the Sources page, the build form and Workspaces details) waits
for N3's line to be merged into `wt/k` by the coordinator, with an explicit merge commit; it is not built here, and
no WebUI page changed (`git diff --stat 7dc2ce62 HEAD -- src/webui` lists only `renderers.py`'s
`release_words`, commit 3). The design is the K01–K03 design, revision 3 (§3), in the coordinator's scratch; the
common acceptance is the cross-layer case (`tests/fixtures/cross_layer/README.md`).

## The commits

| # | Commit | What it does |
|---|---|---|
| 1 | `88a4104b5399c7831897c5f1934bd892e473a68a` | Tests only: the receipt and settings-file pins (`TestOlderSlotsStillRead`, `TestOlderSlotsStillReadTheSettingsFile`), the `4f634d2-download` fixture, today's Retry skip of an unknown choice, the cross-layer case (fixture, `expected.json`, `run_case.py`, the test) with K01's column as strict xfails, and the refused annotation read observed and pinned |
| 2 | `73bfae3b4adc5115a42e333dc94471605b621863` | One resolution of a stored file: `resolve_source(root=)` and `resolve_source_entry`, `build_knowledge_graph.py --sources-dir`, `workspace_builds.build_job_args` for the service and the probe, `named_by`, the named-by-path line, the build record's `sources` section |
| 3 | `01a8a359e3b5791d46cc77860d87c33f2c5f6100` | Release facts in receipts: `release-of/1`, `release_now`, `#hpo-version:`, `Verified.release`, the five optional fields, the HPO trio in the build record, `release_words` |
| 3, style | `b5f6dc5acfd8e288c9a5b916fa6633eb2fe5961a` | Commit 3's new annotations in the form ruff asks (27 UP006/UP045 findings on its own lines); no behaviour change |
| 4 | `567fe41484966f6ac6a63fe277e45c7e7055d9a1` | The release Get: `CHOICES` `release`, the `YYYY-MM-DD` pattern, `RELEASE_ADDRESSES`, `acquire_sources.py --release`, the comparison, Retry from the recorded address |
| 4, follow-up | `58a6d94df0be19fd65527a232db9019c2bce32a1` | `acquire_sources._arguments` reads `--release` by `getattr`: the related-test run at commit 4 found 5 failures in `test_data_locations_explicit.py`, which builds the argument namespace without it |

Commit 4 (`567fe414…`) is kept as an independent, traceable baseline. Part 1's related tests pass from
`58a6d94d` on; at `567fe414` itself the five tests above fail (an `AttributeError` in a test's hand-built
namespace; the command line itself always has the attribute).

## As built

**Never changed** (§2.1): `RECEIPT_FORMAT` (`shepherd-source-receipt/1`), `METHODS`, `LEVELS`, `SOURCE_ROLES` and
the 13 required receipt fields; no receipt is rewritten; the settings file's format (`shepherd-deployment-settings/1`)
and keys, with no new key; `kg.json`, the tensors, provenance's keys and every bound file of a build from the same
files (the byte pin stays green; the case's eight bound files of a `--source` build equal those of a path build).

**Release facts in receipts (commit 3).**

- `src/config/kg_sources.py` (standard library, the lowest layer): `RELEASE_RULE` (`release-of/1`), `RELEASE_BASES`
  (`declared`, `requested`, `unreadable`, `none`), `RELEASE_TEXT` (`YYYY-MM-DD`), `release_segment` (the one reading
  of a `releases/YYYY-MM-DD` part), `hpo_version_line` (phenotype.hpoa's `#hpo-version:` from its comment block),
  `release_of` (at acquisition and build) and `release_now` (at read time for a receipt that records none:
  `read_now`, never written).
- The annotation parser's one head reader gives `#hpo-version:` (`AnnotationRead.hpo_version`,
  `AnnotationScan.hpo_version`); `#version:` stays the declared version.
- `acquire.verify_source` gives `Verified.release` and `release_basis`; every receipt the acquisition writes ends
  with `release`, `release_basis`, `release_request`, `product` and `release_rule` after the 13.
- `source_store.read_receipt` reads the five only when present. One it cannot read (another type, empty text, not
  `YYYY-MM-DD`, an unknown basis, a basis that disagrees with its release, a release with no basis it reads, the
  release and basis of a `release_rule` that is not `release-of/1`, one it cannot read, or none: fix round 2)
  reads `None` and is named in `Receipt.unreadable`; the file stays buildable. `Receipt.as_json` gives back a
  receipt written before K01 as its file holds it (the 13 alone), and a receipt's unreadable facts under
  `unreadable`, a key no written receipt holds.
- The build record's `sources` section gains `hpo_trio`: the ontology's, phenotype.hpoa's and the gene file's HPO
  release as the build parsed them, each with its basis, the rule, and the verdict `same`, `differs` or
  `not_known`; recorded, never refused (`workspace_build.hpo_trio`, `artifacts.HPO_TRIO_VERDICTS`).
- `renderers.release_words` reads the rule's segment first and its last-part reading otherwise: the fixtures'
  forms read as before; a release address now reads its release, not its file name.

**The release Get (commit 4).**

- `source_acquisition.CHOICES` gains `release`; `RequestItem` gains `release` and `retry_of`. The plan checks the
  release as `YYYY-MM-DD` before it names anything, then resolves one address: the one given (`given`), or the
  configured source's release address (`configured`: `ontology.settings.release_address` on the first configured
  URL, by `RELEASE_ADDRESSES`); a configured URL the table does not know is refused ("The configured HPO source
  names no release address. Give the release's address."). The job record's item is
  `{"role", "choice": "release", "release", "urls": [url], "address", "retry_of"}`; the child gets
  `--release role=release` and `role=url`.
- `RELEASE_ADDRESSES` holds one `{release}` template for each built-in latest URL of the four roles, each entry with
  a dated line that it is upstream's convention, **not checked against a real release here (no network)**.
- `acquire_sources.py --release ROLE=RELEASE` (repeatable): that role takes exactly one SOURCE, a URL or `default`
  (the configured source's release address); a second SOURCE (exit 2, "a release is fetched from one address,
  never a fallback"), a file, a release of a role no SOURCE names, a role given twice and a release that is not
  `YYYY-MM-DD` are refused before anything is done. `acquire` refuses a release of anything but a download from
  one address.
- After the check the file is compared (`acquire._as_asked`): declares the release asked, kept (`declared`);
  declares nothing at all, kept (`requested`); another release ("it is HPO release 2026-09-01, not 2026-06-01, so
  it is not kept"; phenotype.hpoa: "it was made with HPO release …") or a declaration the rule does not read ("it
  declares v2026-09-01, which is not read as a release here, so it is not kept as release …") is refused at
  `format_ok`, nothing kept, no staging left. Every receipt records `release_request`.
- `retry` retries a release item from its recorded address (`address: recorded`, `retry_of` the job), never through
  the settings in effect; its answer's `release_addresses` names the address. A record holding no address is
  refused, never resolved again.

## Design against code (the code's facts kept, the design's intent kept)

1. **The trio's bases.** The design's example gives phenotype.hpoa the basis `read_at_build` and the ontology
   `declared`. All three values are read from the bytes the build parsed by the same rule, so each carries the
   rule's own basis (`declared`, `unreadable`, `none`), and the trio records `release_rule` once.
2. **"Not readable" for a receipt's fact** is `Receipt.unreadable` and, in the listing's answer
   (`list_sources`, which passes `as_json`), the key `unreadable`; `artifacts.BUILD_RECEIPT_FACTS` keeps it in the
   build record. A release that cannot be read with a basis `declared` makes both unreadable (a basis is never kept
   without its release, and, since fix round 2, a release never without its basis).
3. **`release_now`** returns `(release, "read_now")`, or `(None, "unreadable")` / `(None, "none")` when there is no
   release to read; for phenotype.hpoa it needs the head lines, which its caller reads.
4. **`server_lists.source_release_now(role, sha256)`** (the bounded head read of a stored phenotype.hpoa, D1.12) is
   not built: its only reader is the build form's trio line, part 2.
5. **`default` with `--release`** in the command line resolves the configured source's release address by the same
   table as the service's plan (the design names the plan only); `--release` with a file is refused.
6. **The configured release address** is the table's address for the role's first configured URL (the one a latest
   Get tries first); the design says "the configured source".
7. From commits 1–2 (build 1's report): `_another_mondo` names another MONDO file by path, and K4's broken variant
   is the stored file changed in place; `WorkspaceBuild` gains `sources` and `sources_problem`; `--sources-dir`
   without `--source` exits 2 through argparse; the case's broken-read data-file cell stays today's (the listing
   reads no file).

## The tests run

| Commit | Run | Result |
|---|---|---|
| 1 | The touched files (build 1) | 393 passed, 6 xfailed |
| 2 | The touched files; neighbours and the byte pin (build 1) | 239 passed, 4 xfailed; 683 items: 681 passed, 2 failed, both fixed in the commit, those files rerun: 87 passed |
| 3 | `test_annotation_format`, `test_source_store`, `test_workspace_build_record`; `test_acquire_sources`, `test_acquire_http`, `test_cross_layer_case`; `test_provenance_pins`, `test_answers_hold_plain_data`, `test_server_lists`, `test_package_exports` | 162 passed; 129 passed, 2 xfailed; 161 passed |
| 4 | `test_acquire_sources`, `test_acquire_http`, `test_source_settings` | 309 passed |
| Part 1, related | 38 files at `567fe414`, one pytest process, Node on `PATH`: §3.6's files for commits 1–4 (`test_source_store`, `test_source_settings`, `test_server_settings`, `test_acquire_sources`, `test_acquire_http`, `test_workspace_build_job`, `test_job_start_one_reading`, `test_probe_download_phase`, `test_workspace_build_record`, `test_workspace_publish`, `test_annotation_format`, `test_cross_layer_case`) and their neighbours (`test_write_rule_entries`, `test_data_locations_explicit`, `test_ontology_selection_cli`, `test_build_provenance`, `test_entry_documents`, `test_package_round_trip`, `test_provenance_pins`, `test_workspace_producer`, `test_server_lists`, `test_answers_hold_plain_data`, `test_write_rule`, `test_package_import`, `test_package_format`, `test_packages_service`, `test_package_export`, `test_package_exports`, `test_data_pipeline`, `test_ontology_download_policy`, `test_kg_provenance`, `test_dataset_record_required`, `test_file_modes`, `test_pyg_install_identity`, `test_probe_m5_acceptance`, `test_webui_renderers`, `test_webui_sources`, `test_webui_datasets`) | 2944 passed, 5 failed, 2 skipped (root reads a mode-000 file; no `setfacl`), 3 xfailed (part 2's warning mark, N3's refusal classes, K03's row-order rule) in 18 min. The 5 failures were commit 4's (above), fixed in `58a6d94d`; that file and `test_acquire_sources` rerun: 141 passed |
| Part 1 | `lint-imports --config .import-linter.ini` on the archives of `01a8a359`, `567fe414` and `58a6d94d` | 5 kept, 0 broken |
| Part 1 | ruff, counts per file and rule on full archive copies against `348575cb` | `01a8a359`: 27 new (UP006, UP045), fixed in `b5f6dc5a`; `b5f6dc5a`, `567fe414`, `58a6d94d`: 0 new |

**The cross-layer case.** K01's column for E1 (the receipts' five facts; the build record's `sources`, its four
fields kept, each role named by `store`, its receipts' methods; the HPO trio `same` with the gene file `none`) and
E7b (the package `/1`, `workspace_build.json` byte for byte with its `sources`, no derived member) passes at
`567fe414`, with today's E1–E5, E7b, the two variants and the broken read unchanged (the 13 fields are the receipt's
first 13 since commit 3). Two K01 cells stay strict xfails: the warning mark for another phenotype.hpoa of one
release (part 2) and a refused receipt said by its class (N3). `run_case.py` with `567fe414`'s code: E6 exercised
(Q1's target D1 at 6 of 6, shown at K = 5, in no row and not in the CSV; its ID in the Markdown text with
explanations on), E7a's row as today's ("Strong path support", `direct_path`, `HP:0002311`). The case ran on `wt/k`
alone, not on a local combined copy with N3: the screen comparison of E1 waits for part 2.

## Older versions (§2.3, §3.5): the old-reader and rollback check

The expected outcome of each line was written before it ran. `567fe414`'s archive wrote, from synthetic files: the
settings file (its settings store, plus an unknown sibling key as a later version writes one); a store holding the
case's four files from the import folder, the qualifiers-removed phenotype.hpoa, a release Get of `hp.obo`
2026-09-01 and of the gene file (second receipts in their digest folders: `declared`, `requested`), a latest Get of
an `hp.obo` declaring `v2026-09-01` (`unreadable`), and a refused release Get through the service (a job record with
a failed `release` item); two workspaces (by `--sources-dir`/`--source`, and by path); a package; and the related
tests wrote 957 receipts (783 with the release facts) and 915 build records (412 with a `sources` section). Each
version ran from its own `git archive`, `python -IB`, outside every tree, its `src` recorded with the archive's
`combined_src_py`.

| Line | 4f634d2 (`4e0a080a…`) | 232fa6be (`b1609bd3…`) | 768e217f (`4092e493…`) |
|---|---|---|---|
| Receipts: every one the head reads is read, with the same 13 fields; every one it refuses is refused (8 of the store's; 942 of the tests' 957) | pass | pass | pass |
| The store: six digest folders, all buildable, each resolves | pass | pass | pass |
| Build records: `recorded`, its built_at, for the 2 workspaces and the tests' 868 the head reads `recorded`; the 10 hand-made sections the head reads with a `sources_problem` read `recorded`, but the one holding a lone surrogate, which the version's whole-record rule reads `not_recorded`, as expected | pass | pass | pass |
| The list: both workspaces trainable, record verified, their own fingerprint | pass | pass | pass |
| Training input load and measurement input read (`relations_today` through the version's code): the ten keys, problems none | pass | pass | pass |
| Generated import preview (`import_cohort.py --kind generated`, no `--commit`): exit 0, nothing registered | pass | pass | pass |
| The package import (the version's `import_package.py`, an empty server): exit 0, `workspace_build.json` byte for byte with `sources`, four sources added as `server_file`, no derived member | pass | pass | pass |
| Rollback, settings: read as written; the version's Save of a changed HPO URL and its Apply; the head reads that file and its Retry of the refused release Get plans the recorded address, not the new URL, and names it; the version clears the role; the head reads it; the unknown key kept at every step | pass | pass | pass |
| Rollback, the version's Retry of the head's job with a failed `release` item: "no failed item", nothing started | pass | pass | pass |
| Rollback, the version's own build of the four digests (by `--source`; at 4f634d2, by the stored paths with `--expect-sha256` and `--workspace` as a path, its own form): a new workspace whose eight bound files equal the head's; the head's workspace unchanged | pass | pass | pass |
| `derived/`: none written, none opened | pass | pass | pass |

The head's own reader, given a copy of its workspace whose `sources` section is of another rule, reads the record
`recorded` with "its sources section is not read: its rule is not build-sources/1: written by another version, not
read", never another workspace's section. The two script mistakes made on the way (a clear saved as `{}`, which
clears no role; 4f634d2's `--workspace` taken as a name) were corrected and those lines rerun; nothing was
otherwise rerun.

## What part 1 states (§2.7)

- **Identity.** `wt/k` at `58a6d94d` (code) and this docs commit; `combined_src_py` of `567fe414`'s `src`
  (208 files; `58a6d94d` changes only `scripts/`): `e8ca3fd4e61222fe318e353bf97f710d2530bcfa1270ac8a9da09225056997f0`.
- **Not checked.** Part 2 (the pages); the case on a local combined copy with N3; real releases (no network: the
  `RELEASE_ADDRESSES` templates and the real files' `#hpo-version:` are unverified, design §7 R2); the GB10, the A/B
  slots, real data and models; the service over HTTP (the release Get ran through the job runner in tests and the
  check, not through the API); `source_release_now`; Windows.
- **The first lost qualifier after K01** is still the parse (`kg.json`, the tensors, the pool, the display); K01
  changes no exclusion (§2.6).

## Findings outside the task (recorded, not fixed)

- **For N3 or BACKLOG 116.** `src/kg/acquire.py` puts the system's text into an item's reason in three places that
  reach the Sources page's progress and the command's output: "The file cannot be read (<strerror>)"
  (`verify_source`), "Not received: the file cannot be opened (<strerror>)" (`_copy_in`) and "The file could not be
  kept (<strerror>)" (`_acquire_one`). Pre-existing; N3 does not change this file. Not observed on a user's exit in
  this build's runs (read from the code).
- Build 1's findings stand: the build command by hand with its phenotype.hpoa read refused ends in a traceback with
  the system's text (N3 / 116); the Sources listing's refused-receipt problem carries the system's text (fixed on
  N3); a failed build job's "Last output" names stored files by absolute server path; `_workspace_item`'s three
  hand-built `build` dicts lack `sources`/`sources_problem`; the case's §5 cell for a refused data file cannot be
  met by a listing that reads no file.

## Fix round 1 (2026-12-20)

The adversarial probe of `f4e50efa` (`86bd048b`; regression tests that fail at `f4e50efa`, 21, and pass):

- **K01-P1-1, fixed.** The build record's `sources` reader (`artifacts.build_sources_problem`) read the section's
  shape only: a section whose receipt facts said release `latest` or another `release_rule`, or whose `hpo_trio`
  was of another rule, was read `recorded` with no problem and shown by the workspaces list, while `read_receipt`
  read the same facts as not readable. It now reads each receipt's release facts through
  `source_store.read_release_facts` (`read_receipt`'s reading), the receipt's other facts as `read_receipt` does,
  and the trio's `release_rule`, its three parts and its verdict (`artifacts.hpo_trio_verdict`, which
  `workspace_build.hpo_trio` writes through). Such a section is not read ("written by another version, not read"
  or "is not readable here", naming the field); the record stays `recorded`; the writer refuses it first. A
  section a build writes from receipts whose facts were read as not readable holds them as read and reads back as
  written. The fixed reader reads the 18 build records of the probe's old-reader check (written by `f4e50efa` and
  the three older versions) as written.
- **K01-P1-2, fixed.** phenotype.hpoa's release was read from the parser's filtered view: a comment block behind a
  UTF-8 byte-order mark read as none, and a `#version:` that is not a plain date or label as none, so a release
  Get kept such a file as `requested` under the release asked. `release-of/1` now reads the declarations as written
  (`kg_sources.version_line`, `AnnotationRead.version_as_written`; `_comment_block` drops the mark), at acquisition
  (`verify_source`), at build (`hpo_trio`) and read now (`release_now`) alike: another release behind the mark is
  refused ("it was made with HPO release 2026-08-01, not 2026-09-01"), the other is `unreadable` and refused.
- **K01-P1-4, fixed (tests).** The build record's receipt entries' keys are written out by hand in
  `test_workspace_build_record.py` and the case's E1, with no locator or redirect address in the section.
- **K01-P1-3, recorded for N3 or BACKLOG 116, not fixed.** The build command's `--sources-dir` refusal carries the
  system's text ("cannot be checked (PermissionError: <strerror>)", `server_settings._error_reason` through
  `command_folder`), as `acquire_sources.py --sources-dir` did before K01; N3 keeps `_error_reason`. The service's
  build job passes `--sources-dir`, so the line could reach a job's last output (not reproduced).
- **Outside the task, recorded.** The parser's own `_declared_version` and `_header_role` still read a comment
  block behind a byte-order mark as none (before K01), so such a file's receipt keeps `declared_version` null
  while its release is read. A receipt's name, which the section keeps (D1.4), holds its job's id.

## Fix round 2 (2026-12-20)

The adversarial probe of `d5651067` (`5965081c`; regression tests that fail at `d5651067`, 18, and pass):

- **K01-P2-1, fixed.** `source_store.read_release_facts`, the one reading of a receipt's release facts (and of a
  build record's copy of them), refused a release and its basis only under a `release_rule` that was other text.
  Under a rule that is not text (a number, an object, empty text), a null rule or none, the release was read as
  `release-of/1`'s; a basis it could not read (`read_now`, which is never written, D1.12, or a number) left its
  release kept with no basis. `read_receipt` read them so, a `--source` build recorded them, and the section's
  reader read them back `recorded`, while the trio's reader refuses the same states (`trio-no-rule`). A release and
  its basis are now read only under `release-of/1` and only together: such a receipt reads both `None` and names
  them in `unreadable` (the file stays buildable), the section a build writes from it records no release, and a
  section holding them as written is not read ("release_rule is not release-of/1: written by another version, not
  read", as the trio's; "release_basis is not readable here"). A receipt with no release fact, every receipt
  written before K01, reads as before. End to end on a copy of the probe's store, the build's eight bound files
  are byte for byte the same before and after the fix; `4f634d2`, `232fa6be` and `768e217f` read the round's
  receipts, stores and build records as before.

## Fix round 3 (2026-12-21)

The K01 probes' remaining P3s, all in scope (`5dd18198`, with `b4021337` putting one new test import in the form
ruff asks; regression tests that fail at `714032b4`'s code, 19, and pass):

- **K01-P1-6, fixed.** The release Get's refusals named no next step. Each now states the facts, then one step:
  - another declared release (`acquire._as_asked`): "Received 1.2 kB; it is HPO release 2026-09-01, not
    2026-06-01, so it is not kept. Give the address of release 2026-06-01." (phenotype.hpoa: "it was made with HPO
    release …"), as the plan's refusal of a configured source with no release address says "Give the release's
    address.";
  - a declaration the rule does not read: "… it declares v2026-09-01, which is not read as a release here, so it is
    not kept as release 2026-09-01. To keep it with no release, get it without naming one." A Get that names no
    release keeps such a file with its release not known; it is never guessed (P2-4);
  - nothing at a release item's one address (HTTP 404 or 410): "Nothing was received: the address answered HTTP
    404. Give the address of release 2026-09-01." A latest Get's words are unchanged, and so are the other
    transfer failures' (a time-out, a refused host, another status);
  - a Retry of a release item whose job record holds no address: "Job … recorded no address for the hpo release
    2026-09-01, so it is not retried. Get release 2026-09-01 again. Nothing was started."

  The quoted words of both guides stay as they read. `acquire.py`'s words that carry the system's text are not
  changed: they wait on the owner's decision and on N3.
- **K01-P3-1, fixed (tests).** No test held a release basis held alone, with no release and no rule, so the
  probe's mutation MF6 (the basis left out of `read_release_facts`'s rule condition) passed. Such a basis is now
  pinned in the receipt reader (`basis-none-alone`, `basis-unreadable-alone`), the section reader
  (`fact-basis-alone`), the path from a receipt file to the section (`basis-alone`) and a `--source` build through
  the service's job and the command. MF6 fails four of them. The section reader's own check does not depend on the
  mutated line, so it still passes there.
- **K01-P3-2, fixed.** `read_release_facts` read a `requested` release beside another `release_request`, or beside
  none. `requested` is the release a release Get asked for (D1.5), and `_as_asked` always writes it equal to the
  request, so such a release and its basis now read `None` and are named in `unreadable`. The file stays buildable,
  and the build records no release for it. The section reader shares the one reading: a section entry holding such
  a release is not read ("its roles.hpo.receipts[0].release is not readable here"). A `declared` release beside
  another request is still read: it stands on the file's own declaration, and the writer never writes one.
- **K01-P2-2, fixed.** A `--source` build named each receipt `Receipt.file_name()`, the name a new receipt is given
  from its fields, not the file it read. So a receipt whose job id holds "/" (a hand edit: the store lists the file
  as buildable and resolves it) made every `--source` build refuse, the service's build job included, which runs
  the same command through `build_job_args`. `Receipt` gains `name`, the file `read_receipt` read (never written
  into a receipt; `publish` still names a new receipt by `file_name()`), and the build names each receipt by it; the
  build goes ahead, as `f4e50efa` did, and records the receipt's real file name.
- **"Nothing … written" once, with a step.** The refusal had said "Nothing has been written. Nothing was written."
  `WorkspaceRefusal` is raised before anything is written, and its caller, the build, says "Nothing was written."
  Two of its raisers said it as well: the sources section's (K01), and the provenance's that cannot be serialised
  (from before K01, reachable only past the record's own rule, R12S-1). Neither says it now. When the cause is a
  stored file's receipts, the one part of the section a build reads from outside itself, the refusal ends "…
  Remove that receipt from the source files folder, then build again. Nothing was written."

**The checks** (each run once):

| Check | Result |
|---|---|
| The regression tests at `714032b4`'s code (the round's start, `49b37a58`) | 19 failed (K01-P1-6: 7; K01-P3-2: 8; K01-P2-2: 4), 117 passed; the same tests at the fix: 136 passed |
| MF6 on a copy of the fix | 4 failed, 103 passed |
| The writer and reader agreement fuzz (probe 3's, with the receipt's name as the build now takes it) | 4000 receipts: 0 sections refused; 686 trios: 0 refused |
| The related tests: fix round 1's 16 files, `test_graph_view` and `test_training_reads` (the relation pin's users) and `test_kg_provenance` (the writer's words); one process, Node on `PATH` | 1038 passed, 1 skipped (root reads a mode-000 file), 3 xfailed (K03's row order, part 2's mark, N3's refused receipt), 0 failed |
| The cross-layer case (inside the run above) | 19 passed, 2 xfailed; K01's column for E1 and E7b passes, today's columns unchanged |
| lint-imports (`--config .import-linter.ini`, the archive of `b4021337`) | 5 kept, 0 broken |
| ruff, counts per file and rule on full archives against `348575cb` | `5dd18198`: 1 new (I001, the test import), fixed in `b4021337`; `b4021337`: 0 new (9079 → 9074) |

**Older versions.** No new shape is written. A receipt's fields are unchanged (`name` is never written). A section's
receipt entry is unchanged for every receipt this version writes, whose file name is its `file_name()`. A requested
release beside another request is recorded as no release, a form fix round 2 already wrote. So the old-reader check
needs no rerun. Its receipt, store and build-record lines were still run, at `4f634d2`, `232fa6be` and `768e217f`,
on everything this round's regression tests wrote. That is 57 receipts (the hand-edited job id holding "/" among
them), 41 stores and 65 build records (the four end-to-end ones among them), each expected outcome written first:

- All 57 receipts read, with the head's 13 fields.
- All 41 stores list the head's files, buildable and resolving.
- 55 of the head's 56 `recorded` build records read `recorded`. The one that does not is the older section holding
  a lone surrogate, as above.

**Recorded, not fixed (outside the task).**

- The store's problem for a receipt that describes other bytes names the receipt by its fields
  (`receipt.file_name()` in `_digest_entry`, before K01), not by the file read. This is the same cause as
  K01-P2-2, but that line is in a function N3 changes, so it waits for the merge, after which it can name
  `receipt.name`.
- The provenance refusal that cannot be serialised still carries the exception's type and text (before K01).
- The section's refusal names the receipt by its place (`roles.hpo.receipts[0]`), not by its file name.

## Fix round 4 (2026-12-21)

The adversarial probe of `1889f985` (fix round 3's head) found two defects in scope (`e4bc9257`; regression tests
that fail at `1889f985`, 11, and pass):

- **F1, fixed: a file whose name holds a backslash.** The build record's `sources` section refused such a file
  name (`artifacts._is_file_name`, since commit 2, `73bfae3b`). A Linux file name may hold a backslash, and the
  dataset record takes the name as written. So a build of such a file exited 1, whether the file was named by its
  path flag or found in `--ontology-cache-dir` (`named_by` `found`). It said "…its roles.hpo.filename is not a file
  name. Nothing was written." and named no step. `768e217f` built and published both, and D1.3 keeps the path
  flags with their exit codes unchanged. A file's name in the section, and a receipt's, is now the dataset
  record's: the name `Path` gives (`provenance.source_entry`). A name with "/" is still a path and still refused.
  The build goes ahead and records the name in both records. The section's shape is unchanged, and `4f634d2`,
  `232fa6be` and `768e217f` read the two workspaces the new test publishes as verified and `recorded`.
- **F2, fixed: every HTTP status of a release Get names its step.** Fix round 3 above, and BACKLOG 123's line for
  it, disagreed. This document said a release item's other transfer failures, "another status" among them, kept a
  latest Get's words. BACKLOG 123 said each refusal now ends with a step. In fact only 404 and 410 did. Each HTTP
  status at the release's one address, directly or through a redirect, now names one step (`acquire._status_step`):

  | The address answered | The refusal ends |
  |---|---|
  | 404 or 410: nothing there | "Give the address of release 2026-09-01." (as before) |
  | 5xx, 408 or 429: the server's own failure, or a wait it asks for | "Get release 2026-09-01 again later." |
  | Any other status (400, 401, 403, 451, …): the address refused the request | "Give another address of release 2026-09-01." |

  This corrects fix round 3's "and so are the other transfer failures' (a time-out, a refused host, another
  status)" for a status. A transfer failure that is not an HTTP status still keeps a latest Get's words and names
  no step: a time-out, a refused or unresolved host, a cut transfer, a file over the size limit or a full disk. A
  latest Get's words are unchanged; its guard in `TestEachFailureIsRefusedAtItsLevel` now checks every release
  step.

**The checks** (each run once):

| Check | Result |
|---|---|
| The regression tests at `1889f985` | 11 failed (F1: 3, F2: 8), 15 passed; at the fix, 26 passed |
| The related tests: fix round 1's 16 files, one process, Node on `PATH` | 902 passed, 3 xfailed (K03's row order, part 2's mark, N3's refused receipt), 0 failed |
| The cross-layer case (inside the run above) | 19 passed, 2 xfailed; K01's column for E1 and E7b passes, today's columns unchanged |
| lint-imports (`--config .import-linter.ini`, the archive of `e4bc9257`) | 5 kept, 0 broken |
| ruff, counts per file and rule on full archives against `348575cb` | `e4bc9257`: 0 new (9079 → 9074) |
| Older versions on the two workspaces the new build test publishes (`hp\copy.obo` by path flag and from the cache) | `4f634d2`, `232fa6be`, `768e217f` and the head: dataset record verified, cohorts verified, build record `recorded`, the HPO file named `hp\copy.obo` |

**Recorded, not fixed (outside the task).** A file name that is not UTF-8 text is refused by the dataset record's
own rule ("the provenance this build would record is unusable: … is not text …"). That rule predates K01, and
`768e217f` refuses with the same words and exit code. The refusal names no step.

## After the N3 merge (2026-12-21)

The explicit merge commit `0dee47b4` (parents `f4a99f58`, fix round 4's head, and `9cf04d3a`, N3 at its fix round 8,
BACKLOG 122, with S7 and BACKLOG 120 under it) brought N3's shared refusal classes into `wt/k`, as the owner
approved, so that part 2 builds on them; it does not include `main`, deployment, the A/B slots, real data or
training. What the merge itself changed and K01's leftovers are settled here, each at its shared root with a
regression test that fails at `0dee47b4` and passes at the head: `15650203`, `88352aa5`, `c9aa79e7`, `51d36475`,
`a672714c`, `9991783a` and the style follow-up `b5a180e8`. Part 2 is not built here.

- **The post-merge run: the cross-layer case's two designed flips** (`15650203`). The 45 related test files of both
  sides, in one process on an archive of `0dee47b4`, gave 2 failed, 3995 passed, 1 skipped and 2 xfailed. Both
  failures were the integration's flips of `tests/integration/test_cross_layer_case.py`. Today's column pinned the
  system's text in a refused receipt's problem (N3's finding), and K01's column held "a refused receipt said by its
  class" as a strict xfail "at integration", which now passed. Today's pin now states what the merged head says, with
  a dated docstring line: "the receipt … cannot be read (permission to read it is denied); Ask the administrator to
  check the file's permissions, then try again.", the receipt named and no marker. K01's mark is removed. Neither
  `expected.json` nor its README states either cell, so both are unchanged. The two other xfails stay: commit 5's
  warning mark (part 2 makes it pass) and K03's row order.
- **K01-P1-3, fixed at its shared root** (`88352aa5`). `--sources-dir DIR`, with DIR a folder whose check the
  system refuses, ended the build command with "… cannot be checked (PermissionError: <strerror>). The account that
  runs this must be able to reach it and every directory above it. Nothing was read or written.". A build job's
  record keeps those last words as its last output, and the Datasets page leads a failed build with them. The root
  is `server_settings.check_operator_directory` and its `_error_reason`, the one rule for every folder an operator
  names. So the same text was also in each data location's problem (Settings › Data locations, Datasets, the
  status), in every command's folder flag and in the evidence folders' note on the Test page. The rule now says the
  stage, the class in our words and the class's step, by N3's one classification (`system_refusals`, with the verbs
  CHECK and RESOLVE), for example "the source files folder DIR cannot be checked (permission to check it is denied).
  Ask the administrator to check the file's permissions, then try again.". The exception goes to the service log
  once, where it is caught. In a command that is its log on stderr; the job runner keeps a logged traceback as one
  line naming the exception's type. The evidence note says the class with no step, because the run is not refused.
  The build job's progress has no item for this refusal: the child stops before its first progress write.
- **A receipt that describes other bytes is named by the file read** (`c9aa79e7`; fix round 3's recorded line). The
  store's problem named such a receipt by `Receipt.file_name()`, the name its fields would give a new receipt. So a
  receipt kept under another name was named as a file that is not there. It now names the file read
  (`Receipt.name`), as a `--source` build does since fix round 3. This waited for the merge because
  `_digest_entry` is a function N3 changes.
- **P8-2, fixed at its shared root** (`51d36475`; N3's probe 8, pre-existing). The one resolution of a stored file
  (`server_lists.resolve_source_entry`) kept the store's words and dropped its next steps (`SourceRefused.steps`).
  Each of its two readers then added a full stop of its own after the store's last step. The build's `--source`
  printed "…then try again.. Nothing was read or written.". The Datasets build's check (`check_build_form`, the
  start's answer), found while reproducing, said "HPO: …then try again..". The refusal now carries the steps
  (`ServerListRefused.steps`). Both readers say the facts with one full stop, then each step once, each its own
  sentence (`ServerListRefused.sentences`, by `system_refusals.facts_of`), as every reader of the store's words does
  since N3's fix round 7.
- **K probe 2's N1, N2 and R1** (`a672714c`; `acquire._status_step`, K01's lines only). This corrects fix round
  4's table above for 407, 511 and a status of 600 or more:

  | The address answered | The refusal ends |
  |---|---|
  | 404 or 410: nothing there | "Give the address of release 2026-09-01." (as before) |
  | 407 or 511: the network on the way (a proxy asking for its own sign-in, a network sign-in) | "Network sign-in needed on the way: ask the administrator to sign this server in to its proxy or network, then get release 2026-09-01 again." |
  | 500–599, 408 or 429: the server's own failure, or a wait it asks for | "Get release 2026-09-01 again later." |
  | Any other status (400, 401, 403, 418, 451, 600, …): the address refused the request | "Give another address of release 2026-09-01." |

  Why these words: a 407 or a 511 comes from the proxy or the network between this server and the address. The
  address never answered, and another address goes through the same proxy or network, so "Give another address"
  (407) and "again later" (511) named a step that cannot help. Only the administrator can sign this server in, and
  then the same Get from the same address can work. The sentence's first words name the cause, and its step is said
  as N3's steps for the administrator are. "the address answered HTTP 407" before it is a latest Get's words from
  before K01, and stays. A status of 600 or more had fallen under 5xx because the code tested `status >= 500`; both
  documents said 5xx. The tests R1 found missing now run: 408, 502, 504 and another 4xx (418), and an empty file
  name in the build record's section (`artifacts._is_file_name`). Each fails against the probe's mutant of it. The
  latest Get's guard checks the new step too.
- **A graph export named by `--source` advises the same form** (`9991783a`; the K01 probes' observation, before K01
  too). A graph-only build prints the build that completes it. Built from stored files, it advised the path flags
  with each file's path in the store, which is a build named by path; the build's own next line asks to name files
  by `--source` instead. It now names each stored file by `--source ROLE=SHA256`, with the `--sources-dir` the build
  was given. A file named by path keeps its path flag, so a path build prints as before.

**The checks** (each run once):

| Check | Result |
|---|---|
| `0dee47b4`'s own two cross-layer tests | 2 failed (the flips above) |
| The regression tests: the head's tests on `0dee47b4`'s code | 26 failed (K01-P1-3: 19, the receipt's name: 1, P8-2: 2, N1 and N2: 3, OBS-1: 1), 81 passed |
| The same tests at the head | 107 passed |
| R1's new tests against the probe's mutants (408 dropped; "again later" for 500 and 503 only; a step for the listed 4xx only; an empty name taken) | each mutant caught: 1, 2, 2 and 2 failures |
| The related tests: 23 files, one process, network cut, Node on `PATH`, at `9991783a` | 2201 passed, 1 skipped (chmod 000 as root), 2 xfailed (commit 5's mark, K03's row order), 0 failed |
| The cross-layer case whole (inside the run above) | 20 passed, 1 xfailed (commit 5's mark) |
| lint-imports (`--config .import-linter.ini`, the archive of `b5a180e8`) | 5 kept, 0 broken |
| ruff, counts per file and rule on full archives against `0dee47b4` | `b5a180e8`: 0 new (9069 → 9069); `9991783a` had 1 (UP006, the new helper's return type), fixed by the style follow-up |

**Recorded, not fixed (outside the task).**

- `scripts/acquire_sources.py --sources-dir DIR`, with DIR a folder whose check the system refuses, still ends with
  Python's traceback. Its own pre-check (`root.is_dir()`) raises the `PermissionError` before the shared rule runs,
  as at `0dee47b4`. A Get job's child is given the folder the service checked, so only a folder refused after that
  reading reaches it there, and the runner then says the exception's type.
- `check_operator_directory`'s resolve that says the folder cannot be one keeps Python's words: "(RuntimeError:
  Symlink loop from '<path>')", or a `ValueError`'s text. That is not a refusal by the system, so it is outside the
  one classification.
- R10's own reads of a candidate place (`r10._reason`, "<ErrorType>: <strerror>") are a separate function, and
  their words are written into evaluation records. Settings' Create suggested folder (`data_locations`, "cannot be
  created (<ErrorType>: <strerror>)") and the registry's, the report store's and registration's own reads format
  the system's text too; several are on row 122's open list. None of them calls the folder rule.
- The build's own read of a data file the system refuses still ends with Python's traceback, with the system's text
  and the stored file's path. The cross-layer case pins it as observed. It is not among N3's sources.
- `src/kg/acquire.py`'s three Get reasons that show the system's text wait on the owner's decision about a Get's way
  forward. None of these changes shows them in a new place.
