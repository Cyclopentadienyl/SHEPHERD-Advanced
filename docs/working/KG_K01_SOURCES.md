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

## Part 2 and the N3 merge (2026-12-21)

**2026-12-21. BACKLOG 123, part 2 (commits 5 and 6), the integration checks after it, and this line of commit 7.**
Part 2 landed on `wt/k` on the merge `0dee47b4`, which brought N3 (BACKLOG 122, at `9cf04d3a`) and its shared refusal
classes into the branch, as the owner approved (the design's G1b (a)). Not merged into `main`, not reviewed
externally, not accepted on the GB10, not deployed; the A/B slots, real data and models were not touched. Synthetic
data only, and every test, build, probe and served page ran with only loopback up. BACKLOG 123 stays open until the
review. This section is the part-2 line commit 7 was written to get (§3.7); the sections above stay as written.

### The commits

| # | Commit | What it does |
|---|---|---|
| 5 | `dc3a42a0d2c7552e54cc16542a5637196abf8dc9` | Datasets › Sources: each file's release and its basis (the Version cell, "Details ›"), "+N more", "Receipts disagree", the two marks, Get a release… and its Get line |
| 6 | `99f49cdff759b8814630ff41296b640857a393e6` | Datasets › Workspaces: New workspace…'s options by release and the chosen file's facts, the HPO trio line, Match the HPO release, a release read now for an older phenotype.hpoa (`server_lists.source_release_now`); the details' Build from these sources… and the version recorded at build |
| condition 5, tests | `769f33f3f6c852d9f9e6362fb608e055aee4bc49` | Three behaviours that held at `99f49cdf` and that no test pinned (8 cells): a receipt the store refuses to write, one release and basis on every surface, the three part-2 controls through the served page's queue |
| condition 5, fix | `cf2813942c2ba95de23d1b62f36bc846188857b9` | A Get whose staging the system refuses at the service's start is said by its class (below) |

**Identity.** `wt/k` at `cf281394` (code) and this docs commit, which changes no code. `combined_src_py` of
`cf281394`'s `src` (209 files): `264f4489cd71f4f65e2abc2fe09755b480541e681418e8f2b55a440d377ad4e7` (computed from the
commit's objects by the definition in design §2.5 I5; the same method gives part 1's `e8ca3fd4…` at `567fe414`).

### As built: the surfaces of §3.4

| Surface | Commit | What it shows and does |
|---|---|---|
| Datasets › Sources | 5 | Version cell, release and basis in the files' details, the two marks, receipts disagreeing, Get a release… and the Get line (below). Never "latest" |
| Datasets › Workspaces › New workspace… | 6 | Release in each option, the chosen file's facts under its select, the HPO trio line, Match the HPO release |
| Datasets › Workspaces details | 6 | Build from these sources… under the Sources table; the version recorded at build for an annotation file no longer kept; the path-built label |
| `acquire_sources.py`, `build_knowledge_graph.py`, the service and the probe | part 1 | Unchanged by part 2. The pages start part 1's Get (`source_acquisition.start` with `RequestItem(role, "release", url=…, release=…)`) and part 1's build (`BuildForm` with the four digests, `build_job_args`); `cf281394` changes only how the service's start says a staging the system refuses |
| HTTP | — | Nothing new. `GET /api/v1/workspaces` carries `workspace_build.sources` as part 1 made it; the pages read the store in process |

**Sources (commit 5; D1.7, D1.12, P2-3, P2-13, P3-11).**

- **A kept file's release** (`sources_view.file_release`) comes from its receipts as the listing read them; the
  listing reads no file. One recorded release: that release, with the basis of the newest receipt recording it. Two
  different recorded releases: "Receipts disagree" (a missing or null fact is "not recorded", never a
  disagreement). None recorded: "Not readable" for facts this version cannot read or a read the system refused,
  else the newest receipt's own basis (`unreadable`, `none`), else, for receipts from before K01, the release read
  now from their declared version (HPO and MONDO, `kg_sources.release_now`, never written), nothing for the gene
  file, and "not recorded" for phenotype.hpoa (its head is read only where the trio is shown).
- **The Version cell** (the role row and the files table) is that release, "(asked)" after a requested one,
  "(read now)" after one read now, "▲ Receipts disagree", else `renderers.source_version_html` as before, so a store
  with no release facts reads exactly as it did (a test pins it). The role row adds "+N more" while ready files of
  other releases are kept. Its ⓘ says what "(read now)" and "(asked)" mean.
- **"Details ›"** adds the rows Release (the basis words: "2026-09-01 (declared)", "2026-09-01 (asked; the file
  declares nothing)", "Declares v2026-09-01; not read as a release", "2026-09-01 (read now)", "Not known", "Not
  recorded", "Not readable", "▲ Receipts disagree: release A and release B"), Product (with "(named by its file)"
  for a product a file's own name gave), Declared (the declaration as written, a token) and, with two receipts or
  more, each acquisition's own release ("release not recorded" for one from before K01).
- **The two marks** (`marks_html`), lines under a file's row before its "Details ›", keyed on (role, product,
  release), recorded products only: "▲ Another <product> file says release R too: <12-hex>" (other bytes, the same
  product and release) and "○ Also kept as <product> of this release: <12-hex>"; "(named by its file)" after a
  digest whose product is its file's name (the method is not `download`).
- **Get a release…** (operator only), between a role's files and Add a file: the field Release, and Release address
  only where the configured source names no release address; the format line at all times ("A release is written
  YYYY-MM-DD, as 2026-09-01. It is fetched from one address, never a fallback."); then a need, a refusal ("This is
  not a release: write it as YYYY-MM-DD.", "The address is refused: …" by `check_source_url`) or the preview.
  Choose sets the role's part of the next Get, `{"method": "release", "release": R[, "url": U]}`, ticks the role,
  folds the fields and gives the focus back to the opener; Close folds them. Starts nothing.
- **The Get line** (`release_line`), from the address the Get would use now and no network read: "HPO release
  2026-09-01 from purl.obolibrary.org; kept already as 620f4c4f08ec."; where the configured source names no release
  address, Get is dimmed beside "Give the address of HPO release 2026-09-01: the configured source names no release
  address." (P2-3). A failed release item gets no generic step from the page (K probe 2's R4): its reason carries its
  own wherever its one address answered.

**The build form and Workspaces (commit 6; D1.8–D1.12; the two Workspaces rows of §3.4).**

- **Options and facts** (D1.8): each ready file by its release when known (recorded, or read now), "Receipts
  disagree" for two recorded releases, else today's words, then its 12-hex. Under a chosen select, one line: the
  product its newest receipt recorded, how its release is known and how it was got ("hp.obo · release declared ·
  Downloaded", "genes_to_phenotype.txt · release asked · Downloaded", "Release read now · Downloaded" for a receipt
  from before K01, which records no product), or "▲ Receipts disagree: …". `fresh_values` still chooses only a role's
  one ready file.
- **The trio line** (D1.9; `trio_html`, its verdict by `artifacts.hpo_trio_verdict`, the definition the build
  records): "● One HPO release: 2026-09-01" (" (read now)" after it when a value was read now); "▲ The disease
  annotations were made with HPO 2026-08-01 (read now); the ontology is 2026-09-01" (and the gene annotations,
  "(asked)"); "○ Gene annotations: release not known"; "○ HPO: release not known". A mixed trio is said, never
  refused.
- **The release read now** (D1.12; `server_lists.source_release_now(role, sha256)`): resolved as a build resolves
  it; HPO and MONDO from the receipt's declared version, no file opened; phenotype.hpoa by one bounded read of its
  first 64 KiB and 64 lines (`hpo_annotations.head_lines_of`, through the parser's one head reader); never written.
  The form reads it once per reading of the store, for ready phenotype.hpoa files whose receipts record no release.
  A read the system refuses returns `not_readable` with N3's class words and step, logged once; the trio says "○
  Disease annotations: release not known (permission to read it is denied). Ask the administrator to check the
  file's permissions, then try again."
- **Match the HPO release** (operator only; a link under the trio): each annotation select takes the one ready file
  of the HPO file's release; where there is none or several it is left as it was and the line says "No Gene
  annotations file of HPO 2026-06-01 is ready." or "2 Disease annotations files of HPO 2026-09-01 are ready: choose
  one.". Dimmed beside "Choose an HPO file first." or the trio's "HPO: release not known".
- **Build from these sources…** (D1.10; operator only), closing a workspace's Sources table: usable while the four
  digests of the dataset record are ready files here; it opens New workspace… with them (no name, the service's
  defaults; a digest no longer ready is left unchosen, never another picked) and puts the focus on Name. No new
  service: Build submits `BuildForm` with the digests. Otherwise dimmed, its line saying which and why: "Not kept
  here: Gene annotations 64a4eda1bc53. Get it again, or import its package.", "Not ready to build here: HPO
  620f4c4f08ec. Sources says why.", "Cannot be read: Gene annotations 64a4eda1bc53." (N3's word; the class and step
  are the group's line above it), or the folder's phrase with no source files folder.
- **The version recorded at build** (D1.11; `datasets_page.recorded_version_html`): an annotation file the store no
  longer keeps reads, from the build record's `sources` section, the declared version of its newest recorded receipt,
  "2026-09-02, recorded at build", or "…, recorded where it was built" for a workspace a package brought (the
  receipt names are never joined to this store); a role named by path, or found by the build, reads "○ Built from
  files named by path: no receipt"; no section, another digest or no receipts keep today's "○ Unknown".

**The operator gate (D8).** Get a release…, Match the HPO release and Build from these sources… are operator
controls: for a request D8 refuses they are drawn with the lock and "Operator controls only" beside them, and
every handler asks `operator_access` first and changes nothing when refused (pinned in the handlers, and through the
served page's queue by `769f33f3`).

### Design against code, part 2 (the code's facts kept, the design's intent kept)

1. The Details key is "Release" and its value the basis words without a second "Release" (the design writes
   "Release 2026-09-01 (declared)"; key and value read the same).
2. **Marks need a recorded product.** Receipts written before K01 record none, so a store from before K01 (the GB10's)
   shows no mark until a file is got again. A product read now from an older receipt's locator was not built: it
   would be a second reading of `acquire._product`'s rule. For the coordinator and the owner.
3. phenotype.hpoa's Version cell shows its HPO release where a K01 receipt records it (2026-09-01), not its own
   `#version:` (2026-09-02), which stays in Details › Declared. Receipts from before K01 read as before.
4. The Release address field is shown only where the configured source names no release address (D1.7): with a
   built-in source no other address can be given from the page.
5. Get a release… is a button over a fields group (Gradio fields keep typed text across the view's redraws; an HTML
   field inside the details would not).
6. Option labels carry the release and the 12-hex only; "(read now)" and "(asked)" are said in the chosen file's
   facts line and the trio line (the mockup's "2026-11-03 (read now) · 15e5afbbe9…" was cut in the select at
   1850 × 960, the digest hidden).
7. The facts line leaves out the product for a receipt that records none and uses Sources' short basis words.
8. Match fills **each** annotation select that has exactly one ready file of the ontology's release and gives the
   count for the other (a reading of "when exactly one of each exists … otherwise says how many").
9. Match is a line under the trio, not a button row: with a row the form ran past its body at 1850 × 960; with the
   line, and the facts and trio lines at the skill's compact line height, it fits, with 0 px to spare in the test
   world.
10. Build from these sources… is not tied to the data slot (New workspace… dims while a data job runs, A09): it
    opens the form, whose Build waits beside the slot's need. For the coordinator, if New workspace…'s rule should
    extend to it.
11. For an operator, Build from these sources…'s "Get it again, or import its package." stands in for
    `SOURCES_NOT_KEPT_NEXT` (said once); a read-only browser keeps today's line.
12. D1.11 reads the recorded **declared version** (the column the Workspaces table shows for kept files: the design's
    "2026-09-02"), not the release; the path label is in a not-kept annotation file's Version cell only.
13. The trio's warning keeps the design's semicolon (the skill's copy review asks for none: reported, not changed).

### The tests run, part 2

| Commit | Run | Result |
|---|---|---|
| 5 | The 11 new tests (test_webui_sources 10, test_webui_datasets 1; the cross-layer case's E1 strict xfail removed) on an archive of the parent `c4c1b37c` | 10 failed, 1 passed (the "reads as before" pin); at `dc3a42a0`, 11 passed |
| 5 | The related files once, one process: test_webui_sources, test_webui_datasets, test_webui_renderers, test_server_lists, test_source_store, test_cross_layer_case | 572: 568 passed, 4 failed, all in test_webui_sources (positional reads of the view's outputs, the listing's declared version two old tests set), fixed in the code; the two files whose code changed again: 210: 209 passed, 1 failed (a new test's helper), fixed in the test; the lint-only edits, the 13 new and nearby tests: 13 passed. The cross-layer case: 21 passed, no xfail left in it |
| 6 | The 8 new tests (test_webui_datasets 6, test_server_lists 1, test_workspace_build_job 1) on an archive of the parent `dc3a42a0` | 8 failed; at `99f49cdf`, 8 passed |
| 6 | The related files once, one process: test_webui_datasets, test_webui_renderers, test_server_lists, test_workspace_build_job, test_job_start_one_reading, test_cross_layer_case, test_webui_datasets_packages, test_webui_sources, test_annotation_format, test_operator_access, test_answers_hold_plain_data | 780: 748 passed, 32 failed: 31 old pins of what the commit changes on purpose (updated, each with a comment) and the browser fit test (the form 8 px past its body at 1850 × 960, fixed in the code); those 38 rerun: 38 passed; test_webui_datasets whole once more: 126 passed; the lint-only edits: 11 passed |
| 5, 6 | The skill's §12 in the real app, Chromium, before and after, 1850 × 960 and 1280 × 720, operator and read-only (a static mockup first for each) | Every stop: no sideways page scroll; at most one scroll region per panel; smallest text 14 px; nothing sticky or fixed over a control or a row at rest; Tab walks (45 stops on Sources; 30, 25 and 12 on Workspaces) with no focus under anything sticky or fixed, also after 1100 × 720 and back; the focus in Release after Get a release…, on its opener after Choose, in Name after Build from these sources…, on Match after Match; read-only: the three controls locked with their phrase |
| condition 5 | The next section | — |
| each | lint-imports (`--config .import-linter.ini`) on the archives of `dc3a42a0`, `99f49cdf` and `cf281394` | 5 kept, 0 broken |
| each | ruff, counts per file and rule on full archives against `0dee47b4` | `dc3a42a0`, `99f49cdf`, `cf281394`: 0 new (9069 → 9067) |

### Integration condition 5: N3 × K01 at the head

Checked at `99f49cdf`, with the expected outcome of each case written before it ran. Read refusals were made by a
patched open (root ignores modes), in process and in children; write refusals by a real `EPERM` (`chattr +i` on store
folders, removed afterwards).

| Claim | Result |
|---|---|
| (a) Every refusal K01 adds or changes is said by N3's class words with its step, at every exit and both access levels; the one exception is `src/kg/acquire.py`'s three reasons | Holds for the `--sources-dir` folder check, a `--source` receipt read, the read now, Build from these sources…'s refused role, the Sources listing, and the export of a K01 build record, at the commands' last words, the service's answers, the job records and the pages. **One defect, fixed in `cf281394`:** a Get whose staging (`<store>/.incoming/<job>`) the system refuses at the service's start raised an `OSError` out of `source_acquisition._start`, and the page said only the guard's "Unexpected error while processing. Check the job state or refresh the page to confirm the result."; it now says "The source files' staging could not be made (permission to create it is denied). Ask the administrator to check the file's permissions, then try again. Nothing was started.", logged once, nothing started or left (6 errnos: 6 failed before, 6 passed after; a real `EPERM` before and after). Pre-existing since the Get service. Outside N3's words, recorded (F1–F3 below): a job record whose read is refused, the build record's refused read in the API, a package member's refused read at import. Known and unchanged: the build's own refused read of a data file ends with Python's traceback |
| (b) Recovery: once the cause is gone, the same act works and nothing is left | Holds: a release Get, its Retry (from the recorded address), a refused receipt write (a second receipt, the first untouched, no half receipt), a refused staging, builds by folder, receipt and data file, the read now, Build from, the listing, export and import |
| (c) Permissions (D8 and a store the account cannot write) | Holds: read-only, Get a release…, Match and Build from are locked with "Operator controls only", and through the served page's queue change nothing (Get answers "Refused: Operator controls are off, …", no job); for an operator they act. A store folder the account cannot write: refused with `acquire.py`'s reason, no receipt, no staging, older receipts byte for byte; the store's root: refused by class since `cf281394` |
| (d) One source identity | Holds: the service build, the probe's argument list and a CLI `--source` build record equal `sources` sections (whole records equal but `built_at`; the eight bound files equal); the release and basis a Get recorded are the same on Sources, the build form, the build record and `GET /api/v1/workspaces` at both levels. **Except Workspaces details** (F4): a kept file's Version cell shows its declared version, not its release |
| (e) Older versions (the ORC, §2.3) | Holds at all three versions: the table below |

**The item acceptances at the head** (run once): Codex's `sources_probe` (its R9 SHA-256): viewer and operator,
marker in the row and in the HTML false, the root in the HTML false, usable false, 3 other files ready, usable again
after the restore; R8's N4_O1: false, false, false, true; `reproduce.py --check` (the S7 package): exit 0, its stdout
byte for byte `768e217f.json`; Codex's six S7 checks: 6 passed. **K01's acceptance**, §3.6's 14 test files in one
process on an archive of `99f49cdf`: 1218 passed, 0 failed, skipped or xfailed. **The cross-layer case at the head**
(`run_case.py`): E6 exercised (Q1's target D1 at served rank 6, shown at K = 5), E7a's CSV row as before; E8 is the
ORC. **The two commits' own checks:** `769f33f3`'s 8 cells pass at `99f49cdf`; the related files at `cf281394`
(test_acquire_sources, test_acquire_http, test_webui_sources, test_job_start_one_reading,
test_workspace_build_job, test_webui_datasets), one process: 426 passed, 0 failed.

**Where `acquire.py`'s three reasons show** (unchanged; none in a new place): the Get child's last words, the job's
error message and record, each progress item's reason, and Sources' failure lead and its Details › Why, at both
levels. A release Get chosen by Get a release… reaches the same places a latest Get does.

### Older versions (§2.3, §3.5): part 2's artefacts

Commits 5 and 6 add no file format and write no file themselves: the pages start part 1's Get and build, Choose and
Match change only the page's state, and the release read now is never written. So part 2's artefacts are part 1's
shapes, made through new entries. The ORC ran once, on `99f49cdf`'s output, at `4f634d2`, `232fa6be` (the slot on
trial) and `768e217f`, each line's outcome written first. The head's commands and service wrote, from synthetic files
and a loopback server: the settings file (Save, Apply, an unknown sibling key), a store of 12 receipts (bases
`declared`, `requested`, `unreadable`, `none` and receipts shaped as before K01; release Gets, imports, a latest Get of
an unreadable declaration, a release Get refused at `format_ok`), five workspaces (by `--source`, by path flags, mixed,
found by the cache and `--external-dir`, and brought by the head's own package), a package and job records.
`cf281394` changes no artefact, so the ORC was not run again on it.

| Artefact (§3.5) | At `4f634d2`, `232fa6be` and `768e217f` | Checked by |
|---|---|---|
| A receipt with the five fields, of any basis | Every one of the 12 read with the 13 fields equal to the head's; the store's 8 digest folders buildable and resolving | O1, O2: pass at all three |
| A job record with the choice `release` | The older Retry of the head's job fetches only its `configured` item (`/latest/mondo.obo`); the release item is skipped; nothing else fetched | O9: pass at all three |
| `workspace_build.json` with `sources` (store, path, mixed, found, package-brought) | Read `recorded`, the section ignored; listed trainable, record verified, its own fingerprint; training and measurement reads with no problem | O3, O4, O5: pass at all three |
| A workspace built through `--source`, as Build from these sources… builds | The older version's own build of the same four digests is a new workspace whose eight bound files equal the head's; the head's workspace unchanged | O6: pass at all three |
| The settings file after the head's Save and Apply, the older version's Save and Apply (an HPO address moved) and a cleared role, alternating, 12 steps | Read as written at every step; the unknown key kept at every step; the head's Retry of a release Get after the move uses the recorded address (`…/2026-06-01/hp.obo`), never the moved one | O8, O8e: pass at all three |
| A package exported at the head | The older `import_package.py` into an empty server: exit 0, `workspace_build.json` byte for byte with its section, four sources added | O7: pass at all three |
| Receipts after every step, `derived/` | Unchanged; none written or opened | pass at all three |

### What part 2 states (§2.7)

- **Identity:** above (`cf281394`, `combined_src_py` `264f4489…`).
- **Passed:** the tests above, K01's acceptance (1218), the item acceptances, the ORC at the three versions, the
  cross-layer case (no strict xfail left; E1 and E7b K01's column; E6 and E7a at the head), the skill's §12 checks;
  claims (a)–(e) of condition 5 with the one defect fixed and F1–F4 recorded.
- **Not checked:** Firefox, the skill's standard conditions (zoom 110–200 %, 200 % text, 320 px reflow, WCAG 1.4.12
  spacing, Chinese stand-ins) and the shared walk at every layout size, axe-core (not installed); a Get started from
  Get a release… and a build started from Build from these sources… end to end in the browser (each is tested to the
  service's request and through the service in process); "recorded where it was built" in a browser; Match through
  the served route with chosen selects; the new staging words on the page in a browser; a real permission refusal of
  a read (root ignores modes) and a real `EROFS`; a Retry after a real service restart from the page; the
  screenshots were taken before the commits' lint-only and output-order edits; real releases and their addresses
  (no network, design §7 R2); the GB10, the A/B slots, real data and models; the whole suite; Windows; an external
  review.
- **The first place a source qualifier is still lost after K01** is the parse: a `phenotype.hpoa` row's qualifier
  (`NOT`), its frequency (a 0/n, a 0 %, Excluded `HP:0040285`) and the gene file's rows become edges of `kg.json` with
  a weight and no qualifier, then the tensors (which carry no weight), the synthesis pool and the display (design
  §2.6, X1–X9). K01 records which files and releases a build used and keeps releases side by side; it changes no
  exclusion and no byte of `kg.json` or the tensors (a `--source` build's eight bound files equal a path build's,
  and the older versions' own builds of the same digests equal the head's, O6). **Who it affects:** whoever trains
  on, samples from or reads a workspace built from the four source files: training reads a NOT or Excluded pair, a
  zero frequency or a phenotype a gene brings from another disease as an ordinary positive edge (X1–X6); the
  synthesis pool takes them in; the diagnosis display shows them as "Direct Evidence" or a path ("Strong path
  support", the cross-layer case's E7a row). The owner's GB10 workspaces, and the models the A/B slots serve, were
  built and trained this way. **Existing artefacts that still read under
  the old rule:** every workspace (`kg.json`, the tensors, the samples, `kg.provenance.json`, the dataset fingerprint),
  those built with K01 included, and every model trained on them, the served ones included; every receipt written
  before K01 (no release facts: the pages read a release now and never write it, and they show no mark for it); every
  build record without a `sources` section, written before K01 (no trio recorded; a not-kept annotation file stays
  "Unknown"); every package exported before K01. After K02 the first loss is still the parse; after K03 none is lost
  in the record, while the positive graph, the pool and the display still lose it until K06 and D2b change them.

### Findings outside the task (recorded, not fixed)

- **F1 (pre-existing, every job kind).** A job record whose read the system refuses is read as no record
  (`job_progress.read_record` returns None on any `OSError`): a release Retry after a restart says "No job <id> is
  known to this service; nothing was started.", and Sources no longer shows that job. No system text, but not N3's
  words. For N3's open list or the coordinator.
- **F2 (pre-existing since M5-1).** `artifacts.read_workspace_build` says a refused read of `workspace_build.json` as
  "workspace_build.json could not be read (PermissionError)": the exception's type name in `GET /api/v1/workspaces`'
  `build.reason` at both levels; the details say "Built (UTC) not recorded" with no class, and the `sources` section
  is then null with no word why.
- **F3 (packages).** The import says a refused read of a package member as the drive's ("the drive could not be read
  at workspace/workspace_build.json. Plug it in and import again."), so a permission refusal reads as a removed drive.
  No system text.
- **F4 (claim (d)).** Workspaces details show a kept file's declared version, not its release (design-against-code
  12): disease annotations "2026-09-02" against release 2026-09-01, the gene file "○ Not declared" against 2026-09-01
  (asked). Commit 5's shared ⓘ ("The release a file belongs to, else the version it declares") is on that column too.
  Everywhere else the release and its basis are one fact. A UI decision for the coordinator or the owner.
- A path-built workspace whose files are all kept says nowhere that it was named by path (D1.11 puts the label in a
  not-kept annotation file's cell only; P3-7 asked for it in the details).
- The build form fits its body at 1850 × 960 in the test world with 0 px to spare: another font or a longer product
  name would make its body scroll and its fit test fail.
- A release item whose transfer fails without an HTTP status (a time-out, a refused host, a cut transfer, the size
  limit, a full disk) names no step (part 1); the page now adds none either (R4), so only the footer's Retry stands
  beside it.
- The help bubble closes 250 ms after its focus leaves (`help.py`): a Tab walk faster than that saw the larger
  "Version" bubble over the list's rows while it closed; at 300 ms per Tab nothing covers the focus.
- `src/kg/acquire.py`'s three reasons that show the system's text still wait on the owner's decision about a Get's
  way forward; part 2 shows them in no new place (above).

### Fix round 1 of part 2 (2026-12-21)

**2026-12-21. BACKLOG 123, part 2, fix round 1: the two adversarial probes of `50987eb9`** (the UI's F1–F4, the
integration's PI-1–PI-5), fixed in `1f404910` (code and tests), each at its shared root, with a regression test that
fails at `50987eb9` and passes at `1f404910`. On `wt/k`, not merged into `main`, not reviewed externally, not accepted
on the GB10, not deployed; synthetic data only, every test, build, probe and served page with only loopback up. The
sections above stay as written; where this round changes what they say, it is said here.

| Finding | Root | Fix (`1f404910`) |
|---|---|---|
| PI-1 (P1): a `--source` build whose stored `hp.obo` or `mondo.obo` read the system refused said "(PermissionError: [Errno 13] <strerror>: '<path>')" in its last words, job record and the build form's ended line, at both levels; pre-existing since the resolver (`768e217f` shows the same), now reached by K01's routes | `resolver.scan_identity` formatted the exception | `scan_identity` says a refused check or read by N3's class and step ("<path> cannot be read (permission to read it is denied). Ask the administrator to check the file's permissions, then try again."), the exception logged once where caught |
| PI-2: the record's `hpo_trio` said the gene file's release was not known (verdict `same`) where the form's trio, Sources and the record's own receipt said 2026-08-01 (asked) | `workspace_build.hpo_trio` read only the parsed bytes | A part whose bytes declare nothing takes the one release its receipts record as asked (basis `requested`); two that differ, or none, leave it not known. `artifacts`' trio reader reads `requested` beside `declared` (written only by this version; an older version ignores the section) |
| F1, PI-3: Workspaces details' Version showed a kept file's declared version under Sources' ⓘ ("The release a file belongs to …"), and the release a Get asked for reached no page of a server that imported the workspace | `datasets_page.sources_group_html` read the build record only for an annotation file not kept, and said its declared version | The column is the release each file had at build, as the record says it, in Sources' words for the same facts ("2026-08-01 (asked)", "2026-11-03 (read now)"), kept here or not: ", recorded where it was built" for a package's workspace, ", recorded at build" for a file not kept; a workspace built before K01 reads as before. Its ⓘ is its own ("The release each file had at build, else the version it declares.") |
| F2: Get a release… previewed a loopback or private address as fetched; the Get then failed | `release_state` and `release_line` applied only the URL rule | The one address is judged by the download's destination rule with the server's allowed hosts and no lookup (`data_locations.judge_source_urls`, BACKLOG 83), in Change source…'s words, as a refusal: "✕ Will not be fetched: 127.0.0.1 is not a public address, and the server's configuration does not allow it."; Choose dimmed, and Get for such a release item chosen earlier |
| F3: with the configured HPO URL refused (credentials), the preview said "… from purl.obolibrary.org; kept already as …" and Get was usable; the service refused "… names no release address" | `release_address_now` templated the URL the page shows, which drops a refused URL's credentials; `plan` dimmed only configured items | The page reads the service's own release template of the first URL as the settings hold it (`ontology.settings.release_template`, carried by `data_locations.SourceSetting`): the page now asks for the address, as the service does. Get is also dimmed for a release item while the settings cannot be read, which the service refuses whatever the item |
| F4: a release item not kept whose one address did not answer (or was refused) said no next step | `failure_html` dropped the generic step for every release item | A release refusal that ends with its own step holds it in its progress item (`steps`, `acquire`); any other not-kept release item takes "Retry, change the source, or add the file from the import folder.", as a url item does |
| PI-5: with a release read now refused, Match picked the other file without a word and the option showed the declared version (2026-09-02) | `match_values` dropped a `refused` file; `option_words` fell back to the declared version | The option reads "Not known"; Match picks no file of that role and says "No Disease annotations file is picked: the release of f2bf58b7d587 is not known (permission to read it is denied). Ask the administrator …" |
| PI-4: at `4f634d2`, `232fa6be` and `768e217f` the Sources page reads the head's release job, offers "Retry 2 files", and the older Retry drops the release item without a word | The older `_retryable` counts every item not kept; the older `retry` has no `release` branch | **Not changed in code.** Older code cannot change; the head's only lever is the job record's shape, which the design fixes (§3.3: the item in `inputs.items` with choice `release`). Two options for the owner: (a) keep the shape and accept it (it lasts until the next Get after an in-place rollback, and that version cannot get a release at all); (b) hold release items under a key older pages do not read (their page then offers "Retry MONDO" alone, though its failure line for the release item still says the generic ways), which changes §3.3's record. **Correction of the older-versions table above:** "never read by another checkout" holds for another checkout, not for an in-place rollback on the same folders, whose page reads the job as above; ORC O9 checked only the service's Retry |

**Where the words changed on the pages** (both guides have a dated line): Workspaces details' Version and its ⓘ;
Get a release…'s refusals and the address field for a refused configured source; a failed release item's ways
forward; New workspace…'s "Not known" option and Match's words; the build's refusal of a stored ontology file it
cannot read (the CLI's last words, the job's, the build form's lead and Why). The job's output tail holds N3's one
line for the exception now logged ("An unexpected error, written to the service log with this job's whole output
(job …); Ref: PermissionError"), as for N3's other refusals in the build child (`source_store._refused`); the build
form's reason skips it (`build_reason`).

**Earlier lines this round answers:** "Findings outside the task" above: F4 (Workspaces details' declared version)
and the release item with no step; "A release item that is not kept says its own next step …, and the page adds
none" (both guides' §4.14) is corrected by their dated lines; the build record's `hpo_trio` "as the build parsed
them" now takes an asked release where the bytes declare nothing.

**Checks.** The new tests (8 tests, 28 cells with one older test whose record it updates): at `50987eb9`, 25 failed
and 3 passed (the two producer cells whose address never answered pin "no step", and the older test); at
`1f404910`, all pass. The related files once (12: the resolver, acquisition (unit and HTTP), Sources, Datasets and its
packages view, the build record, the build job, the annotation format, the cross-layer case, help, source settings):
967 passed and 2 failed: an older test that modelled a mirror by the shown URLs (its data now carries the template;
updated) and `TestAnOrphanedJob`'s publish check, an artefact of running that process in the background (re-parented,
so `os.getppid()` was the 1 the test patches in; it passes in the foreground). After the last change, Sources and
source settings once more: 273 passed; the tests the lint edits touched: 310 passed. PI-1 end to end (hp.obo and
mondo.obo, EACCES and EIO, CLI by `--source` and by path, the service's build): the system's text in every last word,
record and ended line at `50987eb9`, none at the fix; the restored builds publish with no staging left. The skill's §12
in a browser at 1850 × 960 and 1280 × 720, both access levels, before and after: page sideways 0, frame scroll 0, at
most one scroll region per panel, smallest text 14 px, nothing sticky over a focused control, the same after a
resize; the fingerprints and releases counted in each screen's visible text (each 12-hex once but where its line at an
action names it, as before). lint-imports 5 kept; ruff 0 new per file and rule against `0dee47b4` (9069 → 9067).

**Not checked:** Firefox and the standard conditions; a package round trip in a browser ("recorded where it was
built" is unit-tested); the ORC again (this round adds no file format: `hpo_trio`'s `requested` is in the section
older versions ignore, and `steps` is a key of a job's progress item older pages ignore); a real permission refusal
(root ignores modes: a patched open); real releases; the GB10; the whole suite.

### Fix round 2 of part 2 (2026-12-21)

**2026-12-21. BACKLOG 123, part 2, fix round 2: the second probe of `ba21901c` (P1-1, P2-1, P3-2–P3-4), the UI
probe's remaining P3s (F5–F9) and the cross-layer step's XL-4 and XL-7**, fixed in eight commits (code and tests),
each at its shared root, with a regression test that fails at `ba21901c` and passes at its commit. On `wt/k`, not
merged into `main`, not reviewed externally, not accepted on the GB10, not deployed; synthetic data only, every
test, build and served page with only loopback up. The sections above stay as written; where this round changes
what they say, it is said here.

| Finding | Root | Fix | Commit |
|---|---|---|---|
| P1-1 (P1) with XL-4: a `--source`, path-flag or service build whose stored `hp.obo` or `mondo.obo` read the system refused where the loader opens it (`open`, and `os.dup`, which the open-file limit refuses), after the identity scan read it, or whose `phenotype.hpoa` (or gene file) read was refused at its parse, ended with Python's traceback carrying the system's text and the path; the job record and the build form said "An unexpected error … Ref: PermissionError" | The build's one place where it reads its inputs did not classify a read the system refused: `scripts/build_knowledge_graph.py` catches the ontology errors only, `_parse_annotations` the format error only; and a refusal logged with its traceback became the runner's "An unexpected error" line in the job's tail | `workspace_build._read_input` (an ontology's load in `select_and_load` for a file named or found; an annotation file's parse): an `OSError` with an errno is `_read_refused`'s `BuildRefused`, "The HPO ontology (hp.obo) cannot be read (permission to read it is denied). Ask the administrator to check the file's permissions, then try again. Nothing was written.", the file named by its role, N3's class and step, its reason the read's class (`source_store.READ_REFUSED`), exit 1. The exception is logged once, marked as said (`logger.SAID`): its traceback is drawn after `SAID_MARK`, which `OutputTail` keeps out of the tail with no line of its own, so the record, status and "Not built" line read the class words; the resolver's scan refusal (fix round 1) is marked the same way. The download's own reads and writes stay the download's | `0fde8a44` |
| P2-1: Workspaces details' Version read the declared version for a K01-built workspace whose files were named by path (kept here: "Disease annotations 2026-09-02" beside a record trio of 2026-09-01) and for one built from receipts written before K01 (2026-09-02 for annotations made with HPO 2026-08-01) | `recorded_version_html` read the receipts' facts only, and nothing for a file not named by the store | `_recorded_release`: the record's HPO trio for HPO and the two annotation files (the release the build parsed, or the one asked), whatever named the file and whatever its receipts hold, else the receipts', in Sources' basis words; a disagreement stays the warning; a file named by path and not kept reads its release, then P3-7's "Built from files named by path: no receipt"; MONDO named by path or found (its record holds its declared version only) and a workspace built before K01 keep today's words | `db620b58` |
| F5: the trio said "○ Gene annotations: release not known" for a part whose receipts disagree, under a select that said "▲ Receipts disagree: …" | `trio_html` took basis `disagree` as not known | A warning: "▲ Gene annotations: receipts disagree, release 2026-06-01 and release 2026-08-01" (and "▲ HPO: …", Match dimmed and tied to it) | `e5c43aea` |
| F6: "+N more" left out a ready file whose receipts disagree | `version_cell` counted known releases only | Such a file counts as one more (`_release_of`) | `d64d0ca0` |
| F9 and P3-3: Retry never said it fetches a release item from its recorded address; a failed release item's generic ways forward said "change the source", which its Retry ignores | The page's words for a release item's Retry did not follow D1.6 (retried from the recorded address, never the source in effect) | After Retry: "MONDO is fetched again from the address its Get recorded, on mirror.example, whatever its source is now." (the answer's `release_addresses`, by host); the ways forward: "Retry asks the same address again. Get a release… with another address, or add the file from the import folder." | `e623d438` |
| P3-2: while the deployment configuration cannot be read, a release item with its own address was dimmed with "Change the source of MONDO first." | `plan` said every refused role as a source to change | "The deployment configuration cannot be read, and a Get reads it first." and that read's step for the administrator (`system_refusals.NEXT_STEP`, which the settings' problem ends with), else "Selected source says why."; for any item | `e4011757` |
| P3-4: a refused release address with a 1,500-character unbroken path scrolled the Selected source body sideways by 10,724 px; Change source…'s line refusals the same | The refusal's words, the address included, were plain text | `refused_address_html`: the address as the refusal names it is one identifier unit (`renderers.ident_html`), which wraps at its separators and, as the last resort, inside its box; both drawings use it | `7d9e99d9` |
| XL-7: `run_case.py read` let a reader's refusal escape as a traceback | No reader's refusal was caught | Each read that refuses is one of its problems in one line (the read, the refusal's type and first line; a system refusal by type alone); the JSON is printed; exit 1 | `acb4c143` |

**F7, a correction of "so a store with no release facts reads exactly as it did (a test pins it)" (the as-built
section above, the Version cell):** that holds for declarations the release rule does not read (the pinning test's
bare dates), phenotype.hpoa and the gene file. HPO and MONDO kept before K01 whose receipts declare
`releases/YYYY-MM-DD` (every real store's, the GB10's among them) now read the release with "(read now)" after it
("2026-11-03 (read now)", where `0dee47b4` read "2026-11-03"), as the bullet before it says of a release read now.

**F8, the two repeated 12-hex facts at action lines, delivered with their reason (no code change).** Build from these
sources…'s line names each file it lacks by role and 12-hex ("Not kept here: Disease annotations 7574949228b2.")
beside the table row that says "○ Not kept here" with that digest, and Get a release…'s line ends "kept already as
620f4c4f08ec." under a files table that shows that digest. The skill's §1.2: where a fact changes what an action
will do, a short line in that action's own terms may stand at the action and point to the full statement. Each
line says what its action will do or lacks (Build from would build exactly these digests and cannot without this
one; a Get of this release would keep bytes already kept as this file), at the control the reader acts on, and the
12-hex is the short reference to the row whose full, copyable digest is the statement: a role may hold several
files, so its name alone does not say which. Neither line repeats a whole statement.

**Where the words changed on the pages and in the commands** (both guides have a dated line): the build's last
words, its job and the build form's "Not built" line for a refused read of an input (§4.5); a failed release item's
ways forward, the line after Retry, Get's line while the deployment configuration cannot be read (§4.14); the trio
for a part whose receipts disagree (§4.14); Workspaces details' Version for a path-built workspace and one built
from receipts written before K01 (§4.14).

**Older tests moved on purpose** (each with a dated line or comment): the cross-layer case's two pins of the build
with its phenotype.hpoa read refused once (the traceback by hand, the runner's line in the job; the test of the job
keeps its name); the path-built fixture's Sources (4) (P2-1's own symptom, 2026-09-02 → 2026-09-01, and the
not-kept cell's release before the path label); N3's two refused-read tests, whose row is a package's workspace (its
HPO cell now ", recorded where it was built"); the failed release item's ways forward (P3-3); the unreadable-settings
cell of the refused configured source test (P3-2); the save rule's test reads its words as drawn (P3-4).

**Checks.** The 17 new or moved tests at `ba21901c` (an archive with this round's test files): 17 failed, each at
its finding's point; at the head all pass. The related files once, in the foreground, one process at a time:
test_webui_sources 97 (96 passed, the save rule's older test then read as words, 1 passed), test_webui_datasets 131
passed (after the three older pins above), test_workspace_build_job 36, test_cross_layer_case with test_job_slots,
test_job_start_one_reading, test_ontology_resolver, test_ontology, test_ontology_imports_and_role,
test_ontology_selection_cli, test_build_provenance and test_workspace_build_record 367, test_package_export (the
tail's other reader) 117: 748 passed. The skill's §12 for P3-4 in Chromium at 1850 × 960, 1280 × 720 and the floor
back to the owner's window, operator and read-only, before and after: before, the side body and Change source…'s
fields scrolled sideways (+10,724 / +10,914 px); after, page and regions sideways 0, the address inside its line
box, frame scroll 0, nothing sticky over a control or the focus, smallest text 14 px. lint-imports 5 kept; ruff 0 new
per file and rule against `0dee47b4` (9069 → 9067).

**Not checked:** Firefox and the standard conditions; screenshots of the other changed words (F5, F6, F9, P3-2,
P3-3, P2-1; their words are unit-pinned); a real permission refusal (root ignores modes: patched opens and
`os.dup`); real releases; the GB10; the whole suite; an external review.

**Not this round, recorded:** P3-1 (loopback names and inet_aton spellings pass the shared no-lookup judge, BACKLOG
83's rule shared with Change source…); XL-1 (`expected.json`'s E7a cell assumes a line without BACKLOG 118);
PI-4 / P2-2 (an older checkout's Retry of a release item; the owner's decision, the job record's shape unchanged).
N3's other refusals said by class in a job's child (`source_store._refused`) still log their traceback with the
ordinary mark, so their job's tail keeps "An unexpected error … Ref: …" before their words; `logger.SAID` is there
for them (for N3's owner).

### Fix round 3 of part 2 (2026-12-21)

**2026-12-21. BACKLOG 123, part 2, fix round 3: the third probe of `5d72071d` (A, B, C, D)**, fixed in three
commits (code and tests), each at its shared root, with a regression test that fails at `5d72071d` and passes at its
commit. On `wt/k`, not merged into `main`, not reviewed externally, not accepted on the GB10, not deployed; synthetic
data only, every test, build and probe with only loopback up. The sections above stay as written; where this round
changes what they say, it is said here.

| Finding | Root | Fix | Commit |
|---|---|---|---|
| B (P1): a build that finds its ontologies (the roots, the ontology cache) whose `hp.obo` the system refuses to read (a refusal that holds: `chmod 000` under an account without the DAC capabilities) skipped the file and downloaded: offline its last words said "no hpo file was found" with the fetch's `URLError` text; with a source reachable it published a workspace of another HPO release (`hp/releases/2099-01-01` in `kg.provenance`), exit 0. The same at `0dee47b4` | `enumerate_candidates` logged and skipped a candidate whose identity scan the system refused, and `select_and_load` downloads when no candidate is left; the scan's refusal was an untyped `OntologyResolutionError`, so nothing could tell it from a file that is not an ontology | `resolver.OntologyReadRefusedError` (the path, the `OSError`, the verb), raised by `_system_refused`; `select_ontology_file` refuses on a file under the roots that its name claims for the slot (`_listed(keep_refused=True)`: a file whose declaration cannot be read is its name's, as one that declares nothing is), before any candidate is taken or the caller downloads. The listing (`enumerate_candidates`) logs and skips as before | `07f661e4` |
| A (P2): such a refusal of a file named (`--source`, `--hpo-path`, `--mondo-path`, a service build) stopped the build as "Ontology selection stopped the build:" with the file's server path ("a server path" on the page), exit 2; fix round 2's role words came only for a refusal that began after the scan | The scan's refusal reached the command as an ontology selection error | `workspace_build._selected`: the scan's refusal is `_read_refused`'s `BuildRefused`, "The HPO ontology (hp.obo) cannot be read (permission to read it is denied). Ask the administrator to check the file's permissions, then try again. Nothing was written.", exit 1, logged once (the resolver's record, marked as said); a refused check is "cannot be checked" | `07f661e4` |
| C (P1, a regression of fix round 2): under a locale whose encoding has no "¦" (`LC_ALL=C` without Python's UTF-8 mode; Windows' cp950, cp936, cp932 and cp949), a service build whose input read the system refused showed Python's traceback ("PermissionError: [Errno 13] …") in its record, status and the build form's "Not built" line | `logger.SAID_MARK` was "¦ " (U+00A6): a job's standard error is written in its locale's encoding, which wrote it "\xa6 ", so `OutputTail` never matched it | `SAID_MARK = "\|: "`, ASCII as `TRACEBACK_MARK` ("\| ") is; neither starts the other | `e7fd4f6e` |
| D (P2), its gene-file half: a file of a K01-built workspace named by path or found and kept here, whose record holds no release of it, read "○ Not declared" (the gene file kept with a receipt asked 2026-09-01) or "2026-11-03" (MONDO) in Workspaces where Sources read "2026-09-01 (asked)" and "2026-11-03 (read now)" | `recorded_version_html` gave such a file to today's words (the version it declares), not to Sources' renderer for the same listing item | `sources_view.release_html` on the store's listing item (`item=`); a workspace built before K01 and a file not kept here read as before | `2acbe59d` |

**D's other half, not changed, with its reason:** a disease annotations file kept before K01 (`cd2b1d339252`:
`#hpo-version:` 2026-08-01, `#version:` 2026-09-02) reads "2026-09-02" in Sources, at both levels, and "2026-08-01"
in the build form's option and trio ("HPO 2026-08-01 (read now)"), the build record's trio and Workspaces details.
Sources and the build form disagree there by design: the Sources listing reads no data file (D1.12, the owner's
decision 5: phenotype.hpoa's release from a bounded head read "only where the trio is shown or built"), and its
Version is "recorded, else read now, else `release_words(declared_version)`" (D1.7), which for phenotype.hpoa is its
`#version:` (`release-of/1` keeps that its declared version). No Workspaces value agrees with both, and Workspaces
keeps the release its record holds (fix round 2, P2-1). The ways out change a design decision and are the owner's:
the listing reads that head too (D1.12), or its Version cell says such a value as a declared version rather than a
release, "Declares 2026-09-02; release not recorded" (D1.7's words), or it stays as it is.

**Where the words changed** (both guides have a dated line): the build's last words, its job and the build form's
"Not built" line for an ontology file the system refuses at the check that identifies it, and a found one is never
passed over (§4.5); Workspaces details' Version for MONDO and a gene annotations file named by path or found and kept
here (§4.14). A job's service log draws a said refusal's traceback after "|: " (was "¦ ").

**An older test moved on purpose** (a dated comment): the record-reading test's two pins of MONDO and the gene file
named by path or found (now "2026-11-03 (read now)" and "2026-09-01 (asked)", as Sources reads them).

**Checks.** The 5 new tests and the moved one against an archive of `5d72071d` with this round's test files: 6
failed, each at its finding's point; at the head all pass. Real refusals before and after (EACCES as root without
`CAP_DAC_OVERRIDE` and `CAP_DAC_READ_SEARCH`, the third probe's scripts copied): B with a loopback source, `5d72071d`
exit 0 and a workspace of `hp/releases/2099-01-01` published after 1 request, the head exit 1, the role's words, no
request, nothing published, offline the same; A by `--source` and by `--mondo-path` exit 1 with the role's words, a
service build `5d72071d` exit 2 "Ontology selection stopped the build: a server path …", the head exit 1 with the
role's words in its record, status and page; C under an ASCII locale, the head's record, status and page with no
Python text; D on real builds, the gene file and MONDO of the path-named and found workspaces as Sources reads them,
the rest unchanged. The related files once, in the foreground, one process at a time: test_webui_datasets 132 (the
moved pins first failed, then passed), the ontology tests (resolver, selection, imports and role, version promise,
provenance pins, dataset record, download policy, the probe's download phase) 403, test_job_slots with
test_package_export, test_cross_layer_case and test_webui_datasets_packages 209, test_workspace_build_job with
test_job_start_one_reading 39, test_build_provenance with test_workspace_build_record 92: 875 passed (and 148 again
after a rename lint asked for). lint-imports 5 kept; ruff 0 new per file and rule against `0dee47b4` (9069 → 9066).

**Not checked:** Windows itself (C simulated by an ASCII locale); a browser (no layout change; the changed Version
words are unit-pinned and read on real builds); real releases; the GB10; the whole suite; an external review.

**Recorded, not fixed:** a file under the roots whose read the system refuses and whose name claims no ontology, or
another one, is still logged and skipped by a selection (its declaration cannot be read: an unreadable
`ontology.obo` that declares HPO would be passed over); by code reading, `--force-download` with a refused `hpo.obo`
in the cache refuses as "is already there and is not a hpo file (it declares '(unidentifiable)')" (pre-existing,
the download's own check); a workspace built before K01 still
reads a kept file's declared version in Workspaces where Sources reads its release (D1.11, "keeps today's words");
by code reading, a job's own non-ASCII words (a "›" in a refusal) reach its record escaped under an ASCII locale
(pre-existing); the third probe's `ce0.py` counts lines by the old mark ("\u00a6 "), so it reads "|: " lines as
unmarked.

### Fix round 4 of part 2 (2026-12-21)

**2026-12-21. BACKLOG 123, part 2, fix round 4: the fourth probe of `182beac2` (E, F, G, H, I, D, D2, J)**, fixed in
three commits (code and tests), each at its shared root, with regression tests that fail at `182beac2` and pass at
their commit. On `wt/k`, not merged into `main`, not reviewed externally, not accepted on the GB10, not deployed;
synthetic data only, every test, build and probe with only loopback up. The sections above stay as written; where
this round changes what they say, it is said here.

Three rounds of probes each found one more file-system call on the build's inputs that a refusal of the system
slipped past (fix round 2's P1-1 parse, fix round 3's identity scan, now E, F, G and H). This round fixes the
boundary once, from a table of **every** call the build makes on its four inputs (hp.obo, mondo.obo,
phenotype.hpoa, the gene file), from the command's arguments to the publish, by every way a file comes in: the
store (`--source`, `--sources-dir`), the path flags and `--external-dir`, a file found under the configured roots or
the ontology cache, the build's own download into the cache and `--force-download`, and the service's start and its
child. The table, each call's site at `182beac2`, how a refusal was handled there and how now, and the test that
pins it, is in the round's report; its summary:

| Finding | Root | Fix | Commit |
|---|---|---|---|
| E (P1): a found build whose ontology folder the system refuses to list (0300: listed by no one; 0000) passed over the `hp.obo` in it: 0300 downloaded and published another release (`hp/releases/2099-01-01`), exit 0; 0000 ended with Python's `PermissionError` and a traceback. The same at `0dee47b4` | `resolver._listed` logged a refused root with the system's text and went on, so the selection found nothing and the build downloaded; the download's check of its target (`loader._download_ontology`, `target.exists()`) raised the system's error | A root's check and listing are typed (`OntologyReadRefusedError`, `where` FOLDER) and, in the selection's listing (`keep_refused`), stop it: "The folder cache, searched for the HPO ontology, cannot be listed (permission to list it is denied). …", exit 1, nothing fetched | `529921a6` |
| F (P1): a path-flag build whose named file sits in a folder the account may not search ended with Python's `PermissionError` and a traceback, for each of the four roles | `select_ontology_file`'s `path.exists()` for a named ontology and `check_request`'s `Path(given.path).is_file()` for an annotation file raised the system's error, before any typed check | The named ontology's check is typed (`resolver.checked_exists`) and said by its role; `check_request` says a refused annotation check by its class as that role's problem ("The gene annotation file (genes_to_phenotype.txt) cannot be checked (permission to check it is denied). …"), the build's refusal reason `READ_REFUSED`'s, and so does the service's form check | `529921a6` |
| G (P1): a found build skipped a refused `hp_2026-09-01.obo` (its name does not name the slot) and downloaded and published another release, exit 0 | The name rule of fix round 3: a refused file stopped the selection only when its file name claimed the slot | **No name rule**: in the selection's listing every refused file with an ontology suffix that is not hidden stops it, named by its role when its name claims the slot, else by its file name: "The file hp_2026-09-01.obo, in a folder searched for the HPO ontology, cannot be read (…)" | `529921a6` |
| H (P1): a found `hp.obo` that is a symlink loop ended with "RuntimeError: Symlink loop from '<path>'" | `entry.resolve()` was guarded by `except OSError`; Python 3.12's `Path.resolve` raises `RuntimeError` for a loop | `resolver._checked` takes that `RuntimeError` as the system's refusal (an `ELOOP`, N3's class "other"): "The HPO ontology (hp.obo) cannot be checked (the system could not check it). …" | `529921a6` |
| Fix round 3's recorded `--force-download` case: a cached `hpo.obo` the system refuses to read refused as "is already there and is not a hpo file (it declares '(unidentifiable)')" with its server path, exit 2; a cache that cannot be listed made a cached `hpo.obo` "not a hpo file (it declares 'hp')" after MONDO had been fetched | The download's own listing was the lenient one and its target's identity check caught every error | The download checks the cache with the selection's listing (`keep_refused`) and its targets with the typed checks, before anything is fetched | `529921a6` |
| I (P2): a store refusal that began after the service's start check put "An unexpected error, written to the service log … Ref: PermissionError" twice in the job's record, status and tail beside the store's own words | `source_store._refused` logged the exception unmarked, so the runner's tail called it unexpected | Marked as said (`system_refusals.SAID`, which `logger` re-exports since `src.config` cannot import `src.utils`); so is `server_settings._refused` (the `--sources-dir` check in a build job's child) | `c7d46b93` |
| D (P2): Sources' Version read a declared version the release rule does not read as a release (phenotype.hpoa's `#version:` from a receipt written before K01) as a release, "2026-09-02", under an ⓘ that says the release | `release_html` fell back to the declared version as a bare value | Said as a declared version: "Declares 2026-09-02" (`sources_view.declared_html`; below) | `49daa365` |
| D2 (P2): Workspaces gave a gene file named by path or found the store's receipt ("2026-09-01 (asked)") as if its build record held that release (its trio says none) | Fix round 3 (`2acbe59d`) read such a file as Sources reads the kept file | "○ Not recorded at build · kept here as 2026-09-01 (asked)" (below) | `49daa365` |
| J (P2): the docs said "never passes over" without the name rule's limit | Fix round 3's docs commit | Corrected by new dated lines in BACKLOG 123 and both guides (this round's docs commit) | — |

**The one rule, and where Python's own reading stays.** A call that raises the system's refusal (an `OSError` with an
errno; Python 3.12's `RuntimeError` for a symlink loop from `Path.resolve`) is the build's refusal by N3's class at
its step: "cannot be read" (a read), "cannot be checked" (a stat, `exists`, `is_file`, `is_dir`, `resolve`), "cannot
be listed" (a folder); the file named by its role when the role is known (a file named for its slot, chosen, found
with a name that names the slot, a download target), else by its file name ("The file …, in a folder searched for
the …"), a folder by its name ("The folder …, searched for the …"); never a path; logged once, marked as said; exit 1;
nothing published, nothing fetched, the staging removed. Reused, not added: `resolver._system_refused` and
`OntologyReadRefusedError` (now with `where` and the stage words `STAGES`), `workspace_build._selected` (now around
the whole selection, load and download step), `_read_refused` and `_read_input`; N3's classes. **Python's predicates
keep reading ENOENT, ENOTDIR, EBADF and ELOOP as not there** (`exists`, `is_file`, `is_dir` return False; no errno
table is added), so a named file that is itself a symlink loop still reads "does not exist" / "was not found" (the
words of a missing file, as before: recorded below).

**Which listing each caller uses.** `select_ontology_file` (the build's selection, and the library's `load_hpo`,
`load_mondo`) and `OntologyLoader._download_ontology` (the fallback download and `--force-download`) list strictly
(`enumerate_candidates(..., keep_refused=True)`): the first refusal stops them. `enumerate_candidates`' default stays
lenient (logged once, skipped), for a listing a person chooses from; no caller in `src/` or `scripts/` uses it
after this round, and the resolver's tests pin it.

**The rows by way in** (the report's table has each site): the store (`--source`: the digest folder's check, its
listing, each receipt's read, the file's `lstat`) already said N3's words, now marked as said (I); `--sources-dir`'s
check is the data locations' rule (`server_settings.check_operator_directory`), N3's words for a refused check,
marked as said; a named or stored file: its check (F), the identity scan's check and reads (fix round 3), the
loader's check (now typed: "cannot be checked" where it said "cannot be read"), its open, its descriptor's
duplicate and pronto's and the import scan's reads (fix round 2); an annotation file: `check_request`'s check (F)
and the parse's one read (fix round 2); a found file: the root's check and listing (E), each entry's `resolve` (H)
and identity scan (G); the download: its listing of the cache and its targets' `exists`, `resolve` and identity
scan (E, the recorded case). **The download's writes are not reads, checks or listings** and stay outside this rule
(recorded below): the cache's `mkdir`, the staging file's creation (and `create_staging_file`'s `stat` of the
target, reached only after the target's own check passed), the transfer's `.part` writes and renames, and the
verified file's replace.

**The Version words: the author's decision within the design** (D1.7, D1.11, D1.12), for Codex's review. *Sources*
(D1.7: "recorded, else read now, else `release_words(declared_version)`"): a value the release rule does not read as
a release is said as a declared version, never as a release. Its full row words, "Declares 2026-09-02; not read as a
release", are the file's details' (and the cell's title); the role's and the files' Version cells keep a value on
one line (as "2026-09-01 (read now) +1 more"), so the cell says the shortest form, "Declares 2026-09-02", and the ⓘ's
lead says that kind ('The release a file belongs to, or "Declares …" for a version not read as one.'). D1.12 is kept:
the listing still reads no file, so a disease annotations file kept before K01 has no release in Sources, and the
build form, the build record's trio and Workspaces read its head's 2026-08-01. What reads releases only does not
change: "+N more" (a declared value is no release), the marks keyed on (role, product, release), Match the HPO release
and the build form's options (its release read now from the head; under a select, the chosen file's facts say a
declaration "not read as a release" as before). A store whose receipts record no release and declare bare dates
(not releases by the rule) now reads "Declares 2026-09-01" where it read "2026-09-01". *Workspaces* (D1.11: "what was
recorded at build"): the cell reads the build record alone. A file it holds no release of that this store keeps says
that first, then the store's value as this server's receipt now, "○ Not recorded at build · kept here as 2026-09-01
(asked)" (one " · ", front-loaded; "kept here, not declared" when the store knows none either), never the store's
value alone; this revises fix round 3's `2acbe59d`. An ontology named by path or found reads the release its dataset
record's declaration (recorded at build) gives by the release rule, as the build's HPO trio reads HPO's: MONDO
"2026-11-03" (fix round 3 had "2026-11-03 (read now)" from the store's receipt), ", recorded at build" once it is not
kept and ", recorded where it was built" for a package's workspace, as HPO's; a declaration the rule cannot read is
"Declares …" there too. A workspace built before K01 keeps today's words. The Workspaces ⓘ says each kind (within
the text budget).

**This corrects fix round 3's docs** (new dated lines; the earlier ones stay as written): BACKLOG 123's "a build that
finds its ontologies never passes such a file over" held only for a file whose name names the slot, and the guides'
"never passes over a file there that the system refuses to read and whose name names that ontology: it stops with
the same words" did not hold for a folder that cannot be listed or a symlink loop (Python's text). Since this round
neither is passed over.

**The intermittent browser test** (`test_webui_datasets_packages`, "every package state", "export-running read_only:
a row is marked beside job", 2 of 3 runs at `182beac2` by the fourth probe): diagnosed, recorded, not changed. A scratch
harness walked that state alone, every server write of the workspaces table logged: 1 finding in 54 walks (operator
this time), at both window sizes of one walk (a lasting state, measured seconds apart after a resize and the walk's
own idle and settle, the pointer at rest), and the cause is `aria-current` on the selected row (its look is the
plain one). The last write the server made in that walk was the panel opening's unmarked table (after the run bar's,
the page refresh's and a tick hand-off redraw's marked ones, all in the Datasets selection group), so the page ended
showing an earlier answer than the last one written: a page-side ordering of the table's four writers, not the
walk's wait. Recorded for the WebUI owner with the logs (the round's report).

**Where the words changed** (both guides have dated lines): §4.5, the build's last words for a folder searched that
cannot be listed or checked, any refused file found there, a symlink loop, a named file in a folder that cannot be
searched, and `--force-download`; §4.14, Sources' Version for a declared version not read as a release and Workspaces'
Version for a file its record holds no release of.

**Older tests moved on purpose** (dated comments): fix round 3's MONDO selection beside a refused `hp.obo` (it stops
now, the file named by its file name); the record-reading test's MONDO and gene pins; the details test's gene and
not-kept MONDO; the role-folder test's MONDO; the store without release facts (`test_webui_sources`); fix round 3's
D test (rewritten for D2); the `--sources-dir` job test (its traceback now marked as said).

**Checks.** Before and after: the boundary's 16 new unit tests (one per row of the table that had none) at an archive
of `182beac2` with this round's test files: 16 failed (DID NOT RAISE, Python's `PermissionError`, `RuntimeError: Symlink
loop`, "is already there and is not a hpo file"), all pass; I's 22 (the store's resolve record, the late store
refusal through the service, the `--sources-dir` job) failed, all pass; D's and D2's 15 failed, all pass. Real
refusals (EACCES as root without `CAP_DAC_OVERRIDE` and `CAP_DAC_READ_SEARCH`, the fourth probe's scripts copied, a
loopback source serving `hp/releases/2099-01-01`): by the command, E 0300 (`182beac2` exit 0, 1 request, 2099
published) and 0000 (Python's text), H (`RuntimeError`), G (exit 0, 2099 published), `--force-download` with a refused
cached `hpo.obo` (MONDO fetched, then "(unidentifiable)", exit 2) and with a cache that cannot be listed (MONDO
fetched, then "it declares 'hp'"), F for the four roles (Python's text): at the head each exit 1 with the words
above, no request, nothing published, no staging, no unmarked Python text, and the readable control publishes; by
the service, I (the digest folder made 0600 right after the start): `182beac2` two "An unexpected error" lines, the
head none and no Python text in record, status, tail or page. D and D2 on real builds (the fourth probe's world):
Sources' `cd2b1d339252` "Declares 2026-09-02", the path-named and found workspaces' gene file "○ Not recorded at build ·
kept here as 2026-09-01 (asked)" and MONDO "2026-11-03", the `--source` workspaces and the build form unchanged. The
related files once, in the foreground, one process at a time: the ontology tests with test_job_slots,
test_source_store and test_server_settings 815; test_workspace_build_job, test_job_start_one_reading and
test_cross_layer_case 62; test_package_export 117; test_webui_datasets, test_webui_sources and test_webui_help 272
(a first run 271 and 11 that this round's D2 moved, then those 16 again after the move) with
test_webui_datasets_place 10; the docs tests 406 (test_docs_index, test_entry_documents, test_workspace_publish,
test_data_locations_explicit, test_operator_access, and the guide and BACKLOG pins of test_server_settings and
test_webui_datasets). lint-imports 5 kept; ruff 0 new per file and rule
against `0dee47b4` (9069 → 9065).

**Not checked:** Windows itself; a browser walk of the changed words (no layout change: the one-line cells' words
are no longer than before, and the Workspaces cell wraps); real releases; the GB10; the whole suite; an external
review; a real `EMFILE` or `EIO`.

**Recorded, not fixed:** the download's writes into the cache (its folder, the staging file, the transfer's `.part`,
the replace) raise the system's error or the transfer's "fetching … failed (PermissionError: …)" for a cache the
account may read but not write (a write, outside this round's read/check/list rule; `download.py` is shared with the
Datasets Get); a named file that is a symlink loop reads "does not exist" / "was not found" (Python's predicates read
`ELOOP` as not there; the fourth probe's recorded words); `--sources-dir` (and every data location) naming a symlink
loop says "cannot be resolved (RuntimeError: Symlink loop from …)" (`server_settings.check_operator_directory`, the
data locations' K8-6 rule that a loop cannot be a directory; the settings' words, shared with Settings); by code reading, a
refused read of the staging's own dataset record during the build's verify ends the build with Python's traceback (a
read of the staging, not an input: `DatasetRecordRefused`, which no entry catches); the intermittent browser finding above (page-side); still the owner's: P3-1, XL-1,
PI-4 / P2-2 and `src/kg/acquire.py`'s three reasons.

### Fix round 5 of part 2 (2026-12-21)

**2026-12-21. BACKLOG 123, part 2, fix round 5: the fifth probe of `55cb6e32` (F1 to F6)**, fixed in one commit (code
and tests, `fa117fc0`), each at its shared root inside fix round 4's rule (no new rule, no new table), with regression
tests that fail at `55cb6e32` and pass at the commit. On `wt/k`, not merged into `main`, not reviewed externally, not
accepted on the GB10, not deployed; synthetic data only, every test, build and probe with only loopback up. The sections
above stay as written; where this round changes what they say, it is said here.

| Finding | Root | Fix |
|---|---|---|
| F1 (P1): rows 1 and 2 with a symlink loop: `--sources-dir` naming one, or the source files folder in effect being one, said "cannot be resolved (RuntimeError: Symlink loop from '<path>')" in the command's last words, the job's record, status and tail, the build form's "Not built" line and the start's refusal | `server_settings.check_operator_directory` turned the `RuntimeError` of `Path.resolve` into a `DirectoryRefused` carrying "(<type>: <text>)" | The `RuntimeError` is read as the `ELOOP` it stands for (`_link_loop`, as the resolver reads it) and a resolve error that says the folder cannot be one is said by N3's class for the resolve with its step, logged once as said: "… cannot be resolved (the system could not resolve it). Ask the administrator to check the service log for the cause, then try again." Still a `DirectoryRefused`, so the evidence folders' K8-6 rule refuses a loop as before |
| F2 (P1): row 24, the download's writes into the cache: a cache the account may read but not write, a cache not there under a folder it may not write, and a cache that is a symlink loop ended with Python's `PermissionError` or `FileExistsError` and a traceback | `loader._download_ontology`'s `mkdir` of the cache, `download_first`'s staging file and `fetch_ontology`'s rename were unguarded; `Path.is_dir` read a looping cache as not there, so its `mkdir` was reached | Each write goes through `resolver.checked_write` (N3's `CREATE` for the folder made, `WRITE` for a file created or renamed in it; `resolver.STAGES` gains their words, "cannot be created", "cannot be written"), said by the build as a folder searched: "The folder cache, searched for the MONDO ontology, cannot be written (permission to write it is denied). …", before anything is fetched; a looping cache is F6's |
| F3 (P2): "Nothing fetched" was false when the refusal came after an ontology download: MONDO downloaded and published into the cache, then `--hpo-path`'s check refused; both downloaded, then `phenotype.hpoa`'s read refused | `_build_into` chose, fetched and loaded MONDO before choosing HPO, and both before an annotation file was opened; phase one only checks that the annotation files are there | Both slots are chosen and identified first (`_chosen`: a named file's check and identity read, a folder's listing), then, when one is to be fetched, each annotation file is opened once (`_openable`), and only then is anything fetched or loaded (`_loaded`) |
| F4 (P2): rows 3 and 4: a digest folder whose listing or check the system refused was said by its server path ("--source hpo: /…/sources/hpo/<sha256> cannot be listed (…)"), and the "Not built" line read "a server path cannot be listed", naming no file | `source_store._digest_entry`'s listing problem and `_unlisted` named the folder by its path | A digest's folder is named by the file it holds (`_digest_folder`): "--source hpo: the directory for the hpo file 620f4c4f08ec cannot be listed (permission to list it is denied). …"; the build, Sources and an export's plan say it alike (a role's folder keeps its words) |
| F5 (P2): every refusal's job record, status and tail named the server path through its log record ("… WARNING - /…/hpo/<sha256>/hp.obo cannot be read (…).") | Only a said record's traceback was drawn after the said mark; its own line was not | `logger.JobLogFormatter` draws a record marked said whole after `SAID_MARK`, its line and its traceback, so the runner's tail keeps it out; the service log keeps the record whole |
| F6 (P2): row 15: a configured root (`paths.ontology_roots`) that is a symlink loop was passed over (an INFO line), another release downloaded and published, exit 0 | `resolver._listed` checked a root with `Path.is_dir`, which reads `ELOOP` as not there | Each root's `resolve` is checked first (`_checked`): a loop is the system's refusal, class "other": "The folder cfgroot, searched for the HPO ontology, cannot be checked (the system could not check it). …" |

**2026-12-21 (fix round 5): the rows fix round 4's table missed, and the rows it changes** (the table is in fix round
4's report; the sites are at `55cb6e32`):

| # | Call site | What it does | At `55cb6e32` | After fix round 5 | Pinned by |
|---|---|---|---|---|---|
| 1 (changed) | `server_settings.check_operator_directory` `given.resolve()` | `--sources-dir`'s resolve, a symlink loop | "(RuntimeError: Symlink loop from '<path>')", exit 2 | N3's class for the resolve and its step, exit 2 (the folder named as the command gave it, the data locations' words) | `test_server_settings::…::test_a_folder_that_is_a_symlink_loop_is_said_by_its_class_never_pythons_text`; `test_workspace_build_job::test_a_sources_dir_that_is_a_symlink_loop_is_said_by_its_class` |
| 2 (changed) | the same, through `server_settings.sources_directory` | the folder in effect, a symlink loop | the setting's problem with Python's text | the same words in the setting's problem | the same unit test |
| 3, 4 (changed) | `source_store.py` `_unlisted` (the digest folder's check), `_digest_entry` (its listing) | `--source`'s digest folder | its server path in the words | "the directory for the <role> file <sha12>" | `test_source_store::TestAKeptFileWhoseReadIsRefused` (10 + 1) |
| 15a (new) | `resolver._listed` `root.resolve()` before `root.is_dir()` | a configured root or the cache, a symlink loop | read as not there: passed over (F6) or the download's `mkdir` reached (F2) | FOLDER CHECK, class "other" | `test_ontology_selection_cli::TestTheBuildsInputBoundary::test_a_configured_root_that_is_a_symlink_loop_stops_the_selection`, `…::test_a_cache_that_is_a_symlink_loop_stops_before_anything_is_fetched` |
| 24a (new) | `loader._download_ontology` `self.cache_dir.mkdir` | the cache's folder made | Python's `PermissionError` | FOLDER, `CREATE`: "cannot be created" | `…::test_a_write_into_the_cache_the_system_refuses_fetches_nothing[folder-*]` |
| 24b (new) | `download_first` `target.parent.mkdir`, `create_staging_file` (and `download_ontology`'s `.part`, created before its transfer) | the staging files in the cache | Python's `PermissionError` | FOLDER, `WRITE`: "cannot be written" | `…[staging-*]` |
| 24c (new) | `OntologyLoader.fetch_ontology` `os.replace(staged, final)` | the verified file renamed into place | Python's error | FOLDER, `WRITE`; the staging removed | `…::test_the_verified_files_rename_into_the_cache_refused_is_said_by_its_class` |
| 24d (unchanged) | `download.py` the transfer's writes into its `.part` and its rename | a write refused after the folder accepted the `.part` (an I/O error, a quota) | "fetching … failed (<type>: <text>)" | unchanged, recorded: `download.py` is shared with the Datasets Get, whose reasons wait on the owner; a full disk has its own words | — |
| 27 (new) | `workspace_build._build_into` | the order of the build's steps | MONDO chosen, fetched and loaded before HPO was chosen; both before an annotation file was opened | both slots chosen first; each annotation file opened once (`_openable`) before a fetch | `…::test_a_named_file_refused_beside_a_download_is_said_before_anything_is_fetched`, `…::test_an_annotation_file_refused_beside_a_download_is_said_before_anything_is_fetched` |
| 28 (new) | the said log records (`resolver._system_refused`, `workspace_build._refused_said`, `source_store._refused`, `server_settings._refused`) | the refusal written to the service log | its line, with the server path, kept in the job's record, status and tail | drawn after `SAID_MARK`, kept out | `test_job_slots::test_a_traceback_logged_with_a_refusal_said_by_its_class_is_the_service_logs_alone` (and the locale test); `test_workspace_build_job::test_a_store_refusal_that_begins_after_the_start_is_said_by_its_class_alone` |

**2026-12-21 (fix round 5): what fix round 4's text above no longer says rightly.** "The download's writes are not
reads, checks or listings and stay outside this rule": they are inside it now (24a to 24c), except the transfer's own
writes once its `.part` exists (24d). "Python's predicates keep reading ENOENT, ENOTDIR, EBADF and ELOOP as not there":
still for a file named or found, no longer for a folder searched, whose resolve is checked first (15a). "Nothing
fetched": true now also when a download would have come before the refused file (27). "Never a path": the refusal's
words and its log record no longer put a server path in a job's record, status or tail (rows 3, 4, 28); two things
still do, as before this round: the build's progress lines ("mondo: using the explicitly named <path>", "Loading
ontology from <path>"), which every job's output has, and row 1's words, the data locations' own, which name the
folder as the command was given it (the build form shows "a server path"). Recorded in fix round 4's list and fixed
now: the download's writes, `--sources-dir` naming a symlink loop.

**Where the words changed** (both guides have dated lines in §4.5): a symlink loop as the source files folder; a
folder searched that is a symlink loop; a cache the build cannot write or create; a digest folder of the store
refused (also in Datasets › Sources and an export's plan: "The directory for the hpo file 620f4c4f08ec cannot be
listed (…)", where they said the folder by its path under the store's).

**Older tests moved on purpose** (dated comments): the K8-6 guard for a resolve error that says the entry cannot exist
(N3's words now); fix round 2's two tail tests in `test_job_slots` (the said record's line is out of the tail now); the
store's digest-folder words in `test_source_store`, `test_packages_service`, `test_webui_sources`,
`test_webui_datasets`, `test_package_export` and `test_package_import`.

**Checks.** Before and after: the 28 regression tests (selection boundary 10, settings 3, the tail 2, the store 11,
the build job 2) at an archive of `55cb6e32` with this round's test files: 28 failed (another release published,
Python's `RuntimeError`, `PermissionError` or `FileExistsError`, a fetch before the refusal, the path in the words or
the tail), all pass. Real refusals (as root without `CAP_DAC_OVERRIDE` and `CAP_DAC_READ_SEARCH`, the fifth probe's
scripts copied, a loopback source serving `hp/releases/2099-01-01`), at the head where the probe had found them at
`55cb6e32`: `--sources-dir` loop (exit 2, N3's words), the folder in effect a loop (exit 1), the cache 0555 by the
fallback and by `--force-download` ("cannot be written"), the cache not there under a 0555 folder ("cannot be
created"), the cache a loop and a configured root a loop ("cannot be checked (the system could not check it)"),
`--hpo-path` in a 0600 folder beside a MONDO download and `phenotype.hpoa` 000 beside two downloads (no request), the
store's digest folder 0000 and 0300, a role folder 0000 and the store root 0000 and 0600 (the file named, no path):
each exit 1 (but `--sources-dir`'s 2), no request, nothing published, no staging, no Python text, no path in a
WARNING line; each restored store case and the controls (found, `--force-download` with two downloads, an empty cache
with two downloads, path flags) publish. By the service: the late store refusals (digest folder 0300 and 0000, role
folder 0000, receipt 000, digest folder 0600) have no server path in the record's words or the tail; the late source
files folder loop and the start's refusal say N3's words. The related files once, in the foreground, one process at a
time: the ontology tests with test_job_slots, test_source_store and test_server_settings 826; test_workspace_build_job,
test_job_start_one_reading and test_cross_layer_case 63; test_source_store, test_webui_sources,
test_packages_service, test_acquire_sources and test_server_lists 553 and the 25 moved pins; test_package_export and
test_package_import 275 and the 16 moved pins; test_webui_datasets 133. lint-imports 5 kept; ruff 0 new per file and
rule against `0dee47b4` (9069 → 9065).

**Not checked:** Windows itself; Python 3.13 and later, whose `Path.resolve` raises no `RuntimeError` for a loop (the
folder rule then reads a loop with `is_directory`, "does not exist or is not a directory", and a folder searched as not
there); a real `EIO`, `EMFILE` or quota; the browser tests of `test_webui_datasets_packages` (its source words there
are given, not read); real releases; the GB10; the whole suite; an external review.

**Recorded, not fixed:** the transfer's own write errors once its `.part` exists (24d, shared with the Get); the
build's progress lines name its files by path in a job's tail, and row 1's words name the folder the command was
given; row 1 exits 2 (the fifth probe's F9); a resolve of a data location that raises `ValueError` (an embedded NUL,
only from a saved settings file) still says "(ValueError: …)"; a dangling symlink as a configured root is read as a
folder that is not there (a mount not mounted), as before; the fifth probe's F7 to F9 and its recorded list (the
deployment probe's download phase, `--force-download` with `--source` naming the path flags, a named file that is a
loop read as not there, "Stage Check the form" for a late store refusal); still the owner's: P3-1, XL-1, PI-4 / P2-2
and `src/kg/acquire.py`'s three reasons.

### Close-out of part 2 (2026-12-21)

**2026-12-21. BACKLOG 123, part 2 close-out.** The fix rounds are stopped. Two items are fixed, each at its root, each
in its own commit with regression tests that fail at `739cb3cd` and pass at the commit: R1 (`75c11457`) and ID2-1
(`8babc1ba`). Nothing else changed. On `wt/k`, not merged into `main`, not reviewed externally, not accepted on the
GB10, not deployed; synthetic data only, every test and probe with only loopback up. The sections above stay as
written.

| Item | Root | Fix |
|---|---|---|
| R1, a regression of fix round 4 (`529921a6`): the deployment probe's download phase (`scripts/probe_deployment.py`, `G1`, `G2`) read a cache the system refuses (its check, its listing, a write) as `failed_otherwise`, "the delivered file could not be loaded", with nothing fetched. At `182beac2` a 0000 or 0555 cache read `local_filesystem_error`, "the work directory could not be written" (`PermissionError`) | Since fix round 4, `workspace_build._selected` says such a refusal as `BuildRefused` by its class, its reason a `source_store.READ_REFUSED` code. The phase's except chain knew only the `OSError` it had been | The phase reads a `BuildRefused` whose reason is a `READ_REFUSED` code as `local_filesystem_error` again, as every other reader of the class tells it (`reason in READ_REFUSED.values()`). The report carries the type (`error_type: BuildRefused`) and the closed code (`reason`), never the text or a path. Any other `BuildRefused` stays `failed_otherwise` |
| ID2-1, the same root as fix round 4's I (`c7d46b93`): an export or import refused by `package_transfer.refused_by_system` had "An unexpected error, written to the service log … Ref: PermissionError" in its job's output tail, beside the class's words. The log record's own line, which the tail kept, named the refused file by its server path | The refusal was logged with `exc_info` but not marked as said (`system_refusals.SAID`), so `logger.JobLogFormatter` drew it as a traceback the runner's tail (`training_manager.OutputTail`) calls unexpected | Marked as said: the record and its traceback are drawn after `SAID_MARK`, which the tail keeps for the service log alone. So are the three other sites the sweep below found that a class-said refusal follows in these jobs |

**2026-12-21 (close-out): the sweep.** Every logger call with `exc_info` in the modules a package export, package
import or source Get job's child imports. The modules were traced, not guessed: each command run by the tests of
`test_package_export`, `test_package_import`, `test_acquire_sources` and `test_acquire_http` wrote its `sys.modules`
at exit (21 export, 39 import and 82 Get runs; 76 project modules). 27 sites, lines at `739cb3cd`:

| Site | What follows it in these jobs | Marked |
|---|---|---|
| `package_transfer.py:387` `refused_by_system` | a `TransferRefused` by its class: the export's copy, its check's reads, a run folder's listing, the transfer folder's write, the import's gene fixture, the commands' last resort (`unnamed_refusal`) | yes (ID2-1) |
| `package_transfer.py:414` `_registry_why` | the import's results item, by its class with its step | yes |
| `package_transfer.py:2441` `_publish_run` | the run's item, "it could not be placed (<class>); <step>" | yes |
| `artifacts.py:600` `verify_dataset_record` | a `DatasetRecordRefused` with its class, said by `package_transfer._checks_refused` (the export's check, the import's two) | yes |
| `resolver.py:433`, `workspace_build.py:756`, `source_store.py:569`, `server_settings.py:463` | said by class | already (fix rounds 2 to 4) |
| `cohort_registry.py:2805` `resolve_version` (a data version's `cohort.json` read) | not said by class by these jobs: an export passes the version over (`list_versions` keeps the refusal as a value); an import says the version here "holds other data" (`_OTHER_DATA`); only a staged version's read passes the words on (`_reason`) | no; recorded |
| `cohort_registry.py:1401` | a checkpoint torch cannot parse; an `OSError` is raised again before the log | no |
| `package_transfer.py:455` `_checks_said` | an unexpected check failure, said by its kind ("; Ref: <type>") by design | no |
| `package_transfer.py:673` | a checkpoint read in a run's check, said by its kind (`refusal_line`), an `OSError` of the system included | no; recorded |
| `checkpoint_paths.py:679`, `:1416` | a run folder's listing with no system words, a checkpoint's read: said by kind | no |
| `file_storage.py:205`, `:209` | a tensor file that does not parse: no refusal of the system | no |
| `deployment_settings.py:480` | the saved settings file's read: a child the service starts is given its folders by flag and reads no setting (`command_folder`, `job_write_apart`) | no (a command by hand only) |
| `training_manager.py:533`, `:2002`, `:2443`, `:2509`, `:2540`, `:3057`, `:3477`, `:3507`, `:4039`, `:4122` | the runner's own, in the service | no |

**Before and after.**

| Case | At `739cb3cd` | At the head |
|---|---|---|
| R1: the phase with a real refusal (no `CAP_DAC_OVERRIDE`), the work directory's cache 0000, 0300, 0555 | `failed_otherwise`, "mondo: the delivered file could not be loaded", `BuildRefused`, for `G1` and `G2`; 0 requests | `local_filesystem_error`, "mondo: the work directory could not be written", `BuildRefused`, `kept_read_refused_permission`; 0 requests, `attempts` empty |
| ID2-1: the export command, the kept HPO file's open refused (EACCES), through `OutputTail` | a WARNING line with the file's server path, then "An unexpected error … Ref: PermissionError", then "Not exported: sources/hp.obo could not be read on this server (permission to read it is denied). …" | "Not exported: …" alone; the record and its traceback after `\|: ` in the output |
| ID2-1: the export's check, `split_manifest.json` or the dataset record refused | the same two lines before the job's words | the job's words alone |
| ID2-1: the import command, its record's write refused | a WARNING line with the record's staging file by its server path, then "An unexpected error … Ref: PermissionError", then "Not imported: a file of this import could not be read or written (permission to read or write it is denied). …" | "Not imported: …" alone |

**Where the words changed:** nowhere a guide quotes. The probe's `outcome` for a refused cache is
`local_filesystem_error` again; the guides' `G1`/`G2` table lists neither it nor `failed_otherwise`. A package job's
card and last words are unchanged; only the extra line is gone from its tail.

**Checks**, once each, in the foreground, one process at a time: the new tests at an archive of `739cb3cd` (3 R1
cases failed; 13 ID2-1 cases failed), all pass at the head; `test_probe_download_phase` 51 and `test_provenance_pins`
7 passed; `test_package_export` and `test_package_import` 295 passed; `test_job_slots`, `test_source_store` and
`test_dataset_record_required` 162 passed, 1 failed (recorded below; it fails at `739cb3cd` too). lint-imports 5 kept;
ruff 0 new per file and rule against `0dee47b4` (9069 → 9065), on full archives.

**Not checked:** Windows itself; a real `EIO` or `EMFILE` (simulated in the tests); a service run of an export or
import job (the tail rule is the runner's own, fed the real command's output); a full deployment-probe run (the
download phase alone); the browser; the GB10; the whole suite; an external review.

**Recorded, not fixed:**
- `test_dataset_record_required::test_the_build_stops_rather_than_record_an_input_as_missing` fails at `739cb3cd`
  (it passes at `55cb6e32`). Its stub patches `workspace_build.select_and_load`, which `_build_into` has not called
  since fix round 5 (`fa117fc0`: `_chosen`, `_loaded`). The guard it pins (`_check_digest`, `unidentified_source`)
  is still called. *Fixed 2026-12-21, after the R17 package:* the stub now patches `_loaded`; the test passes, and
  fails again with the `_check_digest` call taken out of `_build_into`.
- `cohort_registry.py:2805` in a package job: a refused read of a data version's `cohort.json` leaves "An unexpected
  error … Ref: PermissionError" in a finished export's tail, and an import says that version "holds other data".
- A checkpoint read the system refuses, in an export's or import's run check, is said by its kind ("Ref:
  PermissionError"), not by N3's class (`package_transfer.py:673`, `checkpoint_paths.refusal_line`).
- A package job's tail still names server paths through its own progress lines ("Exporting … into <transfer
  folder>", "KG loaded from <path>/kg.json"), as a build's do (fix round 5's list).
- Still the owner's: `src/kg/acquire.py`'s three reasons and the job record's shape.
