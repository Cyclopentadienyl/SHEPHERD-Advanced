*2026-12-01: the design agreed for the package round; deviations are recorded below as built.*

## Deviations (as built)

Each line is dated and names the lane or review that built it. The spec after this section is the design as agreed,
unchanged. Where a line here differs from it, the line here is what the code does.

- **2026-12-01, lane P1 (A.4 steps 5 and 6): the words for a record that does not follow its format.** A.4 gives no
  words for this case: an unknown, missing or wrongly typed key, a digest that is not 64 lowercase hex characters,
  more than 2,000 files, files not sorted by path, text over 200 characters, or a `format` other than
  `shepherd-package/1` that names no later version. As built, each reads "its record does not follow its format"
  (`PackageRefused`, state `unreadable`; `package_format._SHAPE`). The place it found is the refusal's `__cause__`,
  never the value. A member past its kind's cap (step 8) reads "it lists a file this version does not take".
- **2026-12-01, lane P1 (F.5): the import contract lists only the modules that exist.** import-linter 2.15 refuses a
  forbidden contract whose source module does not exist ("Module 'src.evaluation.package_transfer' does not exist").
  So `packages-carry-no-evaluation-data` in `.import-linter.ini` lists only `src.kg.package_format` as its source,
  with F.5's five forbidden modules. `src.evaluation.package_transfer` (P3) and `src.api.services.packages` (P4) join
  its `source_modules` in the lanes that create them.
- **2026-12-01, lane P1 (E.2, the I5 leads): the newer-format Details line has no data yet.** E.2's "Newer format" row
  shows Details › "Format: shepherd-package/2". Neither `PackageScan` nor `PackageRefused` carries the format string:
  a newer record's refusal has only its state and the words "made by a newer version of SHEPHERD", and its scan has
  no manifest. C.1's `PackageItem` has no field for it either. Open for P4 and P5: carry the format string found, or
  drop the line.
- **2026-12-01, review PK-P1-R1 (A.4 step 4): each refusal of the strict parse is told apart by its type.** A key
  stated twice is a `plain_data.DuplicateKey` with `refuse_duplicate_keys`' words. Every other refusal is a
  `NotPlainData`, among them a whole number past the interpreter's limit on digits (4,300 by default), which the
  parser raised as a bare `ValueError` and the record's reader had worded as a key stated twice. The words stay
  A.4's: "its record states a key twice" and "its record is not plain data".
- **2026-12-01, lane P3 (C.3 steps 2 to 4, decision 9): the source files are added once the workspace and the runs
  have been checked.** The import copies and checks the workspace (step 3) and every run (step 4) in their staging
  first, and only then acquires the source files (step 2), before anything of the workspace is published. The
  publishes keep decision 9's order (the source files, then the workspace and its runs), and a refused source file
  still lets the import go on. As written, a package refused at its workspace or a run left its valid source files
  added, against pass condition 2 ("nothing is published"). The progress stages run `reading`, `workspace`,
  `models`, the acquisition's `receiving` and `checking` by role, then `publishing`: E.3's stage list (P5) follows
  that order. The acquisition's empty `<sources>/.incoming` is removed after it.
- **2026-12-01, lane P3 (B.2 step 4, C.3 step 5): a commit holds SIGINT with the build's own hold.** The export's
  rename, and the fixture, runs and record a reused workspace receives, are held by `workspace_build.hold_cancel`
  (SIGINT held from the last parent check on, and kept held once the first publish happened), not by
  `interrupt_deferred`, which raises a held SIGINT again when its block ends: a cancel landing at the rename would
  have ended a published export as cancelled (exit 130), and a page would say "No package was written".
- **2026-12-01, lane P3 (C.3 step 4.4): which named files a run must hold.** Early stopping's best weights
  (`best_weights_source`, which Continue reads) must be among the package's checkpoints with the digest named. A
  best-k file must be there only when the run's `last.pt` names it: `ModelCheckpoint` saves a new best file before
  it prunes, so an earlier best file's record can name one pruned in the same epoch, and requiring every best-k name
  would refuse every run whose best file was replaced by a better one (callbacks.py, `on_epoch_end`). A named file
  that is there must have the digest named. A
  name that leads into a run the package does not carry (where the parent chain stopped) is not judged.
  The export applies the same rule (`package_transfer._run_problem`).
- **2026-12-01, lane P3 (B.2 step 1, A.7): two bindings the spec did not state.** (a) Each `--source` must be the
  digest the workspace's own dataset record (`kg.provenance.json`, read by `verify_workspace`) names for its role,
  or the export is refused ("the HPO file named is not the one this workspace was built from"). (b)
  `workspace_build.json` has no reader that returns a digest (`read_workspace_build` is descriptive), so it is bound
  like a log: its stat identity before and after the copy, and the digest written is the one listed.
- **2026-12-01, lane P3 (B.5, C.3): the refusals' words.** `TransferRefused.words` are said after "Not exported: "
  or "Not imported: ", so they start lowercase (C.3's sentences too: "the package changed since it was read.
  Choose it again."). The scripts print them so, as the last line of stderr, which a page's lead takes the first
  sentence of. Words the spec gives none for are added in the same manner (for example "a workspace named demo is
  here already. Nothing was replaced.", checked before the package is read). A checkpoint of a reused workspace is
  compared with "the workspace demo here", not "the package's workspace" (C.3 step 4.3), since that is what it is
  compared with.
- **2026-12-01, lane P3 (C.3 step 3, reuse): the staged fixture and the free-space check.** A missing fixture is
  staged at `<ws>/.incoming/<job_id>/fixture/derived/gene_fixture/`, so `read_gene_fixture` reads that staging as it
  reads a workspace. The free space (the runs' and the fixture's bytes, and `MIN_FREE_BYTES`) is checked before
  anything is copied, not at step 5.2, when the copies already sit in staging on the same disk.
- **2026-12-01, lane P3 (F.1, F.2): names placed or added.** `DRIVE_MARGIN` is defined in
  `src.evaluation.package_transfer`, where the export's child needs it; `src.api.services.packages` (P4) imports it
  from there. `source_store.resolve_entry` (the entry `resolve` checks, with its receipts) gives the record's
  `declared_version`, `acquired_method` and `acquired_at`; `acquire._ROLE_WORDS` is public as `ROLE_WORDS` for the
  package refusals' role words. `source_store.is_package_locator` has no production caller until P5's
  `acquired_words` (A22).
- **2026-12-01, lane P3 (G.1): tests placed where their guard is.** The live-run refusal (B.3) is the service's
  (P4); this lane tests `writing_run_dirs` itself (`test_job_slots.py`). Finding the ancestor chain (B.1 step 1) is
  P4's too; the child checks that each run it is given agrees with itself and that a carried parent run holds the
  file its child names. The `need_bytes` test is in `test_workspace_publish.py`, beside the other
  `write_and_publish` tests. The hostile packages of G.2 run through `scripts/import_package.py` as a child with a
  progress file, under a driver that records each reader call (`test_package_import.py`); export names refused by
  A.5 exit 2 from `scripts/export_package.py` (`check_export` is P4's).
- **2026-12-01, review PK-P3-R1 (C.3 step 5, C.5, §2.7): a reused workspace's commit is one unit, and `PUBLISHED`
  is said without a parent check.** From the last parent check before the first publish to the stage `PUBLISHED`,
  nothing checks the parent: the fixture, each run and the import record are published with no progress item between
  them, then `PUBLISHED`, then each item (`workspace`, `fixture`, `run:<layout>/<run>` with its reason). As built, a
  run's item was said after its publish and checked the parent, so a service that died there split the commit (a
  run published, the next not, no import record) or ended it without `PUBLISHED`. The stage `PUBLISHED` needed the
  same rule at its root: `JobProgress.stage(PUBLISHED)` checked the parent first, so an orphan during any job's
  publish lost the stage and the job read as interrupted with its work published. Now `JobProgress`
  (`src/utils/job_progress.py`, outside F.6's P3 files) writes `PUBLISHED` with no parent check and watches no parent
  after it, for every data job (a build, a source download, an export, an import); `write_and_publish` and the
  export lost their `except JobOrphaned` around it, which could no longer fire.
- **2026-12-01, review PK-P3-R3 (C.2, C.6): a fixture here is the package's only by its three digests.** A reuse
  import compares the package's listed digests of `task_fixture.json`, `train_samples.json` and `val_samples.json`
  with those `read_gene_fixture` returns here. Equal: `already_here`. One that differs, or that cannot be read here,
  is not written (it is never replaced) and is not said as here: the result and the import record say `none` (C.6's
  record has no other state for it) and no `fixture` item is said; a gene or patients-like-me run is refused by its
  fixture roles, by name, as before.
- **2026-12-01, review PK-P3-R4 (C.3 step 1, C.6): the import record is encoded at `reading`.** Before anything is
  acquired or copied, the import record this job may write is encoded once with every run and source of the package
  in the longest state each can take (the record written at the end holds the same values or fewer runs, in states no
  longer). A value it cannot hold (a package folder's name of more than 200 characters, which a drive allows) is
  refused as "the record of this import cannot be written (…)." (reason `usage`), and nothing is kept; encoded only
  at the end, its `ValueError` came after the source files were kept, with a traceback for the last line.
- **2026-12-01, review PK-P3-R5 (decision 9, C.2, C.3 step 2): a source files folder that cannot be written is each
  source not kept.** `acquire` makes its staging (`<sources>/.incoming/<job_id>`) inside each item's own refusal,
  so a folder made read-only or full when the job runs marks each source not kept with why ("The file could not be
  kept (Read-only file system).") and the import goes on. This is `acquire`'s rule for every caller: a source
  download (Get) into such a folder now ends with each item not kept, with why, instead of an uncaught `OSError`.
- **2026-12-01, review PK-P3-R6 (F.6): a test fixture F.6 does not name.** `tests/fixtures/package_world.py` builds
  server A by the production path (the synthetic sources acquired into a store, a workspace built from them, a base
  and its children trained on it), writes packages by the real export, and makes hostile ones from good ones
  (`restamp`, `drop`, `write_record`), for `test_package_export.py` and `test_package_import.py` alike.
- **2026-12-01, review PK-P3-R6 (F.2): the build's hold is public.** `workspace_build._hold_cancel` is
  `workspace_build.hold_cancel`, in its `__all__`, since `src.evaluation.package_transfer` holds its commits with it;
  the comment in `scripts/build_knowledge_graph.py` (outside F.6's P3 files) that names it follows the name.
- **2026-12-01, lane P2 (E.11, the unset notice): its first term is "Carries", not "Holds".** The notices'
  test says each details term once across them, since one screen may merge them, and the results registry's notice
  already says "Holds". `TRANSFER_DIR_NOTICE.details` reads "Carries: packages of workspaces and models, for another
  server or from one", then E.11's "Usually" and "Kept apart" rows as written. Data locations' Holds line (P4) keeps
  E.11's words.
- **2026-12-01, lane P2 (D.2): the missing notice's parts the spec does not give.** `TRANSFER_DIR_MISSING_NOTICE`
  has D.2's summary and action, the key `transfer_dir_missing` (the cause `REASONS` and `_NOTICE_CAUSE` name), the
  short form "the transfer folder is not there now", one details row "Setting: kept as it is, used again once the
  folder is there", and Ref `SHEPHERD_TRANSFER_DIR`.
- **2026-12-01, lane P2 (E.11, the row): the missing state is drawn as the not-usable state is, in neutral words.**
  In effect reads "○ Not there now" before the folder set and its source (a read-only viewer: "Set (path hidden)"),
  and the next step "If it is on a USB drive, plug the drive in on the server." stands on a row "Next step" in the
  Problem's place, so E.11's one line is two rows of the row's summary list. No refusal is quoted. The box stays open
  ("Change to") to choose another folder.
- **2026-12-01, lane P2 (D.5): a read refuses an overlap a start-up setting made.** A save cannot see a variable set
  at a later start, so `transfer_directory` checks the folder it reads against the workspaces, import and source
  files folders and the registry in effect, each read by its own reader, as `sources_directory` already did against
  its two. Both go through one helper (`_apart_in_effect`). Of a pair that overlaps only the newer folder's read is
  refused (`_newer`: the later in `PATH_KEYS`, the key `APART_WHY` is chosen by), so the older folder in use stays
  usable.
- **2026-12-01, lane P2 (D.6): names D.6 does not list.** The missing state travels through the one view:
  `deployment_view.FieldView.missing`, the route's ``"missing"`` and the text form's "(not there now)". Also
  `server_settings.NO_TRANSFER_FOLDER` (the notice's and the sentence's shared part, as for the other folders),
  `workspaces.MISSING_NOTICES` (the table `setting_notice` chooses the missing notice from, by variable) and
  `data_locations.NOT_THERE`, `NOT_THERE_STEP` and `NEXT_STEP` (the row's words). `check_operator_directory` raises
  `DirectoryMissing` for every folder; only the transfer folder's reader turns it into `Setting.missing`, and every
  other reader refuses it as before.
- **2026-12-01, lane P2 (D.1): optional in its words, not in the view's `OPTIONAL_KEYS`.** Unset, the transfer folder
  turns the packages off, so its row reads "○ Not set" as a required folder's does and it counts for a first start
  (`nothing_set`). `OPTIONAL_KEYS` stays the evidence folders, whose unset is usable (an empty list).
- **2026-12-01, lane P2 (F.6, G.1): the tests where their module's tests already are.** `test_settings_store.py`
  and `test_deployment_view.py` do not exist: `APPLY_GATES` and the one view are tested in
  `test_server_settings.py` (`TestTheTransferFolder`) and the apply through the job runner's slots in
  `test_source_settings.py`. The page's notice choice, phrases and `<transfer>` token are tested in
  `test_webui_data_locations.py`. The guide rows and `_M5_SETTINGS` are pinned by the existing tests that read every
  setting of `all_settings` (`test_both_guides_document_every_setting`,
  `test_the_m5_settings_cover_every_deployment_setting`). Both guides' Data locations paragraph and Apply-gate note
  also gain a dated sentence for the row and its gate.
- **2026-12-01, lane P4 (B.1 step 3): the leftovers are swept before the export is planned.**
  `start_export` calls `training_manager.remove_leftovers("package_export")` first, then plans
  and checks the form. In B.1's order (check, then sweep) a drive whose free space only an
  earlier export's leftover staging used up refused every export ("Needs …"), and the sweep,
  which runs at the next export only, never came. The form's need line (`plan_export`) does
  not count those bytes as free, since it never removes anything: open for P5 (the start says
  what it found).
- **2026-12-01, lane P4 (F.6): three of P3's rules made public in `package_transfer.py`, for
  the service to share.** `run_here` (a run of the package here already, or another of its
  name: the import's and the preview's one judgement), `fixture_files` (a gene fixture's
  three digests by name) and `own_disk(transfer, workspaces_root)` (D.2's rule, which the
  export says it by and `packages.folder_facts` calls), and the words `NO_SOURCES_FOLDER` and
  `SOURCES_FOLDER_UNUSABLE` (a source not added, said by the job's item and the preview
  alike). Each was private (`_run_here`, `_fixture_files`, `_own_disk(transfer, workspace)`);
  nothing else in the file changed.
- **2026-12-01, lane P4 (C.1): what the list considers, and its counts.** The 50-entry cap
  counts the entries judged (folders holding a record, and link entries); a folder without a
  record costs two stats (its `lstat`, then a `lexists` of its record; this line said "one
  `lstat`" until review P4-R5 corrected it, 2026-12-01) and is skipped and counted
  (`Listing.skipped`), and the packages past the cap are counted and never read (`Listing.more`,
  a field C.1 does not name, so a page can say there are more). Files in the transfer folder are never considered. `Listing` gains both
  fields with 0 as their default; `as_dict` is unchanged. A folder name that is not text is
  listed unreadable, "its folder name is not valid text", shown with backslash escapes and
  never resolved; a record gone between the listing and the scan reads "its record is not there
  now", and a drive that fails to read "it could not be read from the drive".
- **2026-12-01, lane P4 (C.1, E.2's I5): `PackageItem`'s counts and one more field.** `runs`
  is the runs the package carries (each a model with its saved files: E.2's "2 models"),
  `models` the checkpoint files they hold, `sources` the source files, `missing` every listed
  path not there or shorter than listed (A.6's `missing` and `short`, sorted), and `files`
  (added) how many files the record lists, for I5's "3 of 14 files". The format string of a
  newer record (P1's open item for E.2's "Format: shepherd-package/2") is not carried:
  `PackageRefused` has none. P5 drops that Details line unless P1's refusal gains it.
- **2026-12-01, lane P4 (C.1, C.2): one judgement of a package for the list and the preview.**
  `server_lists.judge_package(entry)` (public, beside `list_packages` and `resolve_package`)
  gives the item and its scan, so `preview_import` reads the record once. `resolve_package`
  lists the folder again (no scan) and returns the listed entry; a link entry is refused by
  name.
- **2026-12-01, lane P4 (B.1 step 1): the ancestor chain is the family view's.** The runs that
  go with a model are found from one `list_checkpoints` listing through
  `server_lists.list_family` (each child under the exact file its record names, matched by
  digest, the run its record names first). B.1 names the run first; the two differ only when
  the parent's bytes are found in another run of the workspace and not in the one named, and
  then the family view's run goes, the one Models shows as its parent. A parent no run of the
  workspace holds stops the chain; `ExportPlan.base_elsewhere` names the listed workspace that
  holds it (the family view's `parent_workspace`), else None.
- **2026-12-01, lane P4 (F.1): the signatures as built.** `plan_export` raises
  `ServerListRefused` for a workspace or a model not listed (or no workspaces folder), and
  `check_export` turns that into the field's problem, with the name's and the transfer folder's.
  `ExportPlan` and `ImportPreview` carry, beside F.1's fields, what a start needs and a form
  does not show, as private fields (`_workspace_dir`, `_fingerprint`, `_model`, `_transfer`,
  `_sources_dir`, `_not_trainable`; `_package_dir`, `_root`, `_into_dir`, `_sources_dir`,
  `_device`, `_manifest`, `_root_cause`), so a start reads nothing twice; `ExportPlan` adds
  `total_bytes(include_sources)`, `margin()` and `need_bytes(include_sources)` (the last two since
  review P4-R5, below; the form's choice passed in since review NF-1, 2026-12-02, the plan holding
  none). `ImportPreview.runs` states are `new`, `already_here`,
  `conflict` and `fixture_differs`; `fixture` is `added` (it goes, with a new workspace too),
  `already_here`, `differs` or `none`; `sources` are `to_add`, `already_kept` or `not_added`;
  `need_bytes` is the bytes to copy, without `MIN_FREE_BYTES`, which the check adds.
  `FolderFacts.own_disk` comes from `package_transfer.own_disk` with the workspaces root in
  effect.
- **2026-12-01, lane P4 (B.1 step 2, C.3 step 2): the problems' keys and the words the spec
  does not give.** Export: `workspace` (not listed; "Not trainable: …", E.4's shared cause),
  `model` ("The model to export is not listed in this workspace now.", "The model chosen …" until
  2026-12-07, the review of 0b1ce7c, RV-2; "Its record cannot be read here.", "Trained on another
  dataset than this workspace's.", B.3's live-run words), `name`
  (A.5's words, or "A package named … is in the transfer folder. Choose a new name.", by
  `casefold`), `sources` ("It names no source files.", "Not all 4 are kept here: HPO.", or the
  source files folder's setting words), `transfer_dir` (the setting's words, in every state:
  not there now, `TRANSFER_DIR_NOT_THERE` since review P2R-1, below; "The service cannot write
  to the transfer folder.") and `space` ("Needs 738 MB free there, 512 MB is free.", the need with its margin,
  since free must cover both). Import: `transfer_dir`, `package` (not listed; not complete, in
  the job's words; a record, a mode or a target other than the ones previewed: C.3's words),
  `workspaces_root`, `name` (the build's words for a name that is not one, "A workspace named …
  holds another dataset here. Choose a new name.", "Something named … is in the workspaces
  folder already. Choose a new name."), `runs` (the job's conflict words), `fixture` ("Its gene
  fixture differs from …'s, so the run … cannot be added."), `here` (C.4's words) and `space`.
  A start refuses with every problem's words joined, then "Nothing was started.", as the build
  does.
- **2026-12-01, lane P4 (B.1 step 4, C.3): inputs as recorded.** An export's `model` input is
  `{"workspace", "key", "layout", "run", "file", "sha256"}` (null for a workspace package) and
  its `runs` are ``layout/run`` texts; `ExportForm.from_inputs` refills the form from
  `workspace`, `package`, `include_sources` and the model's `workspace` and `key`. An import's
  `runs` and `sources` are the preview's states (`{"layout", "name", "state"}`, `{"role",
  "sha256", "state"}`). The import passes `--sources-dir` only when the source files folder in
  effect is usable and the package carries sources; it owns `<sources>/.incoming/<job_id>`
  then.
- **2026-12-01, lane P4 (C.2, open): the words for a source files folder set and refused.** The
  preview says "the source files folder cannot be used" (`SOURCES_FOLDER_UNUSABLE`), but a
  start passes no refused folder, so the job's items say "no source files folder is set".
  Open for P5 and the integration: pass the state, or say one sentence for both.
- **2026-12-01, lane P4 (D.2, E.11, E.12): the own-disk words live in Data locations.** `OWN_DISK`
  ("On this server's own disk: no drive is mounted there.") is defined in
  `src/webui/components/data_locations.py`, which says it under Check's Holds line
  (`own_disk_words`, by `packages.folder_facts`); E.12 lists it among `package_panel.py`'s
  constants, which P5 takes from there.
- **2026-12-01, lane P4 (G.1, G.3): tests placed or narrowed.** The Holds line and the own-disk
  line are tested in `test_webui_data_locations.py`, beside the other folders' Holds tests.
  `test_package_round_trip.py` gets server A's sources by the acquisition in process (as
  `tests/fixtures/package_world.py` does), builds its workspace with the real `build` job and
  saves and applies every location as Settings does. "The Sources view reads From a package"
  is checked on B's receipts (`server_file`, `source_store.is_package_locator`, the locator
  `<package>/sources/<file>`), since `renderers.acquired_words`' package rule is P5's.
  Serving's checks are `verify_workspace` and `verify_training_record` over the four graph
  roles and the split manifest; Continue's parent check (`check_resume_parent`) reads the
  inputs of each file's stage (a base: the graph alone). Each guard's test was run against a
  broken variant of it (18 variants, each failing its test), and the D7 contract against an
  import of `src.api.services.uploads` into the service (lint-imports: broken).
- **2026-12-01, review P2R-1 (D.2, D.6): a transfer folder not there now has one problem
  sentence of its own.** `transfer_directory`'s problem for it is
  `server_settings.TRANSFER_DIR_NOT_THERE` ("The transfer folder is not there now, so Datasets
  cannot export or import a package. Plug in its drive on the server, or choose another folder in
  Settings › Data locations. The setting is kept as it is and used again once the folder is there.
  Ref: SHEPHERD_TRANSFER_DIR"), built from `TRANSFER_DIR_MISSING_NOTICE`'s parts as
  `TRANSFER_DIR_NOT_SET` is from its notice's, never the refusal's "is refused … The operator
  creates it". `_directory_setting` takes it as `missing` (it replaces the flag
  `missing_is_state`). It quotes no value, so `deployment_view.problem_words` gives it as it is to
  a viewer whose paths are hidden. The text form ("problem:" under "(not there now)"), the route,
  `server_lists.list_packages` and the package service all say this one sentence: the service's
  own `_missing_words` (the notice's summary and action) is gone, so `check_export`'s and
  `check_import`'s `transfer_dir` word is the setting's problem in every state. D.6 does not name
  the constant. The launcher's comparison of asked settings (`launch_instance._state`) still words
  such a folder "(refused)": outside P2's and P4's files, open as P2 left it.
- **2026-12-01, review P2R-2 (D.2): the guides say what an empty mount point is.** Both guides'
  `SHEPHERD_TRANSFER_DIR` row tie "Not there now" to a folder that goes with the drive: a desktop
  automount (`/media/<account>/<label>`) or a folder on the drive below a fixed mount point
  (`<mount point>/shepherd`, made on the drive before it is saved). A fixed mount point itself
  stays, empty, when the drive is out: it passes every check and is the server's own disk, so a
  package exported then is written there, which Check says under its Holds line (`OWN_DISK`).
  The Data locations paragraph says the same in a clause. Pinned by
  `test_entry_documents.py::test_the_guides_say_an_empty_fixed_mount_point_is_the_server_s_own_disk`.
- **2026-12-01, review P2R-3: docstrings as built.** `settings_store.save` names every
  `KEPT_APART` pair its lock-time check covers; `server_settings`' `SHEPHERD_SOURCES_DIR` row
  says the source files folder is kept apart from the transfer folder too; `data_locations.
  changeable` and `key_html` list the folder not there now among the rows whose box stays open
  ("Change to").
- **2026-12-01, review P4-R2 (E.11): the Holds line counts every package.** `holds_words` counts
  the items a list gives and those past its cap it only counts (`len(items) + Listing.more`;
  `more` is 0 for every list but the transfer folder's), so 55 packages read "Holds 55
  packages.", not 50. Screenshots before and after (1850x960, 1280x720) were taken.
- **2026-12-01, review P4-R5 (F.1, D.3): the export's need is one rule.** `ExportPlan`'s
  `total_bytes(include_sources)` is the workspace, the runs and, when the form sends them, the
  source files; `need_bytes(include_sources)` adds the `margin()`. `check_export` compares
  `need_bytes(form.include_sources)` with the folder's free bytes (so `start_export`, which
  refuses by `check_export`, uses it too), and a form's need line (P5) says `need_bytes` for the
  box as it is. The private `_export_needs` is gone. Before, `total_bytes` left the sources out,
  though its docstring said otherwise. *Corrected 2026-12-02 (review NF-1):* this line first said
  the plan carried `include_sources`, the choice it was made for, and `total_bytes` and
  `need_bytes` were properties reading it. A plan made for the other choice, reused for a form
  (as a page keeping one plan per pick does), then gave a check that said nothing where the
  start, which plans again, refused for space. The plan now holds no sources choice: the form's
  is the one input, passed to `need_bytes` by the check (and so by the start) and by a form's
  need line alike, so a reused plan and a fresh one give the same need. Pinned by
  `test_packages_service.py::test_a_plan_made_for_either_sources_choice_gives_the_form_s_need`.
- **2026-12-01, reviews P4-R1, P4-R3, P4-R4: guards pinned by tests.** In
  `test_packages_service.py`: everything-here with the source files folder empty (the four
  sources to add, so `nothing_to_add` is False and the import can start); a three-level chain
  (a branch of the disease child, trained for real, goes with the child and the base); the
  fixture's bytes in `need_bytes` when it is added to a reused workspace; and a reuse form that
  also names a new workspace refused as changed. Each new guard of this review was run against a
  broken variant of it (11 variants, each failing its test). One test left stale between the
  lanes is corrected: `test_source_settings.py`'s P2 placeholder asserted no Holds line for the
  transfer folder ("its Holds line is lane P4's") and failed once P4 added the line, which lane
  P4 did not run; it now asserts the empty folder's "Holds no package yet.".
- **2026-12-02, lane Q1 (I.1.5, I.1.2): checks the section does not list.** As built, the record is also refused
  ("its record contradicts itself (<place>)") for a data version listed twice, a version no carried report was
  measured on (I.1.3: a version travels only for one), and a generation that lists one file twice; and as not
  following its format for a lineage file name that is not a checkpoint's (`<name>.pt`, a name every drive keeps)
  and a generation's `run` a drive cannot keep. Check 4 reads "a parent run that is not carried" by digest: a
  checkpoint's parent is carried when a carried run of that name lists its digest. `files` has no upper bound.
- **2026-12-02, lane Q1 (I.3.7): places and paths as built.** Every refusal of a field, a path or a cross-check
  names its place in brackets, which is also its `__cause__` (for example "it lists a file this version does not
  take (files[12].path is not on the allow-list)"). Four name none: "its record is not plain data" and "its record
  states a key twice", whose causes can quote a key from the package (review PK-P1-R1's words), and "made by a
  newer version of SHEPHERD" and "its record is larger than 1 MB", whose place is the whole record. An unknown key
  is said "<where> has a key this format does not define", no longer with a count. A non-file, a link as the
  member's last part, or a link leading outside the package (also as a middle part), found by `open_regular` in a
  read or a copy, is said of the member opened ("runs/…/last.pt is a link"). A link inside the package as a middle
  part is followed there, not refused (`open_regular`'s rule), and the bytes read through it must still be the
  listed size and digest. So I.3.2's "a link … is refused the same way" holds for the scan, which runs first,
  refuses every link and alone names the deepest listed prefix ("workspace is a link"); corrected for review Q1-R3,
  pinned by `test_a_link_inside_the_package_in_a_middle_part_is_followed_and_the_bytes_decide`. The record's own
  name stands for the record ("shepherd-package.json is a link").
- **2026-12-02, lane Q1 (I.7.1): `copy_member`'s `shown` defaults to the source's path within `within`.** Every
  import copy (`package_transfer._copy_in`, whose `within` is the package) so names the member's package path
  with no change to its caller, and P3's tests pinning "last.pt is not the file the package lists" now read
  "<path> does not match the package: its checksum (SHA-256) differs". A source not lexically below `within` is
  named by its file name (the export's copies, whose words it never says).
- **2026-12-02, lane Q1 (I.1.7): the import record's lineage as built (`package_format.import_lineage`).** It is
  computed from the record alone, at `reading` (review P3-R4). The carried generations follow the model's file
  down, each file's parent while a carried run of that name lists its digest, never a run twice; a carried run
  off that chain is no generation. The package's `lineage` is kept only when the lowest carried run on the chain
  names `lineage[-1]`'s run and one of its digests, so the record reads as one chain. The model's own run lists
  the model's file first (I.1.2's order covers only a generation with one under it), and each ancestor lists the
  file on the chain before the other files the run under it names, so every link survives the cap of 16. The
  reader holds the import record's lineage to the package record's rules for one (shape, at most 32, checks 2 and
  3), and `encode_import_record` refuses what it would skip.
- **2026-12-02, lane Q1 (I.7.3): files outside the lane, each a minimal change.** `src/evaluation/package_transfer.py`
  (Q3's): the export's `Manifest` states `lineage=()` and `results=None` (both fields are required, as the keys
  are; Q3 passes the request's), and `_import_record` writes `"lineage": import_lineage(manifest)`. Without them
  every export and import refused once the keys were required. The words I.3.7 changes are followed where other
  lanes' tests pin them: `tests/unit/test_package_import.py` (the link, non-file and checksum words),
  `tests/unit/test_server_lists_packages.py` (its hand-made record and import record gain the new keys; "workspace/
  kg.json is a link") and `tests/integration/test_package_round_trip.py` (G.2's substring, I.3.7). Each new guard's
  test was run against a broken variant of it (59 variants, each failing its test), and the hashing site of
  `test_provenance_pins.ALLOWED` moved to the shared piece generator `_member_pieces` (I.7.2, item 6). Of the 59,
  seven were added for reviews Q1-R1 and Q1-R2, whose broken variants had passed every test: check 4's parent
  carried by its digest, check 3's link with no digest, the allow-list's whole run id, `encode_import_record`'s
  1 MB bound, `last.pt` second in a generation, `carried` required in the import record, and (found by the
  review's own variants once those were caught) the package's lineage kept only when the chain meets it by digest.
- **2026-12-02, lane Q1 (I.2.4, open): the 100 kB bound of `--lineage` holds for the names runs have, not for
  every value the rules take.** 32 generations of 16 files with today's run, task and file names encode to about
  67 kB (pinned below 100 kB by `test_the_largest_lineage_of_plain_names_stays_one_argument`); with every text at
  its 200-character limit they reach about 193 kB, past Linux's 128 kB for one argument. Open for Q3 and Q5:
  refuse such a lineage at the start in words, or pass it in a file the job owns.
- **2026-12-02, lane Q2 (I.5, I.7.2 item 6): the mark is read bounded, and nothing new hashes.**
  `report_store.read_imported` opens ``imported.json`` with `open_regular` inside the run (no
  link, no FIFO), reads at most 64 kB and parses it with `strict_json` by its exact keys: not
  `read_once`, which reads a whole file before any bound and would be a reading site
  `test_provenance_pins.ALLOWED` does not list. The mark is never hashed; it binds the report by
  the digest the scan read. Likewise `check_result` reads a report's kept output through
  `package_format.check_member` (the shared piece generator, already listed), so
  `package_results` adds no hashing or reading site. A ``report.json`` that is a link, or a
  version file that is one, is not one the store keeps: its report stays ``unchecked``, as the
  store's scan lists such a run apart. The mark's ``package`` is held, by its writer and its reader
  alike, to `file_modes.plain_name_problem` (one plain name: no control character, separator or
  leading dot) and 200 characters, not to A.5's `package_name_problem` (review Q2-R7 asked for that
  rule): the import names a package by its folder, and the transfer folder lists any folder whose
  name is text (C.1, `server_lists.judge_package`), so a package copied on a drive as "… - Copy"
  would make every mark unwritable and its results ▲. Its ``imported_at`` must be a time the
  calendar has (`datetime.strptime`), not only its shape. A dangling ``imported.json`` link reads
  as a mark that cannot be read, never as none (review Q2-R3).
- **2026-12-02, lane Q2 (I.7.1): `ResultsRefused.words` are said as they are.** From `stage`
  they are I.3.7's whole sentence, "the package's test results do not pass their own checks:
  <member path>: <the reader's words>." (the import's reason ``results``), with no path of this
  server's staging (a file in it is named ``versions/<label>/…``); from `gather`, I.2.5's
  sentences, said after "Not exported: "; from `check_result`, the reader's words alone. Words
  the section does not give, in the same manner: "the data version demo holds a file larger
  than a package takes." (a version's file over its cap, I.1.4); `check_result`'s "it is a
  link…", "it measured another checkpoint than the one it is listed for", "its run is not named
  for the checkpoint it measured", "it records another data version than the one it is kept
  under, differing in: <fields>", "it does not name exactly one kept output (ranks or scores)",
  "its ranks.json is not the file it names: <check>", "its data version was mapped against
  another graph than the workspace's (<roles> differ)"; `stage`'s "its data version's record
  does not bind it", "its data version's record binds it, and the package does not list it",
  "it measured a checkpoint this import neither adds nor finds here"; `commit`'s
  "<label>: it could not be placed (<why>).", "<label>/<run_id>: its mark could not be written
  (<why>)." and "kept, not registered: its checkpoint is not on this server"; and, for a run of a
  version here that is neither the same run nor another one (review Q2-R5, `_run_here`, said by
  the preview and at a rename alike), "<label>: its report store here cannot be used (<why>)."
  (its ``reports/`` refused, a link out of the registry) and "<label>/<run_id>: the run of this
  id here cannot be read (<why>)." (the run a link out of its store, a file in it a link or not
  readable), where I.3.4 has "another run of this id is here." only for other bytes.
- **2026-12-02, lane Q2 (I.3.3, I.3.4, I.3.8): what an import stages, and the states said.**
  `stage` judges first (`_judge`, the judgement `preview` makes too), then copies and checks
  only what it would add: a version to add whole, with its runs; for a version here with a run
  to add, the version's own files (checked there, I.3.3 checks 1 to 3) and the runs to add. A
  result already here, or one the registry cannot keep (▲), is neither copied nor read by the
  registry's readers; step 1's pass (lane Q3) still hashes it. The bytes an import needs, said
  by `preview` (``need_bytes``) and compared by `stage` with the registry's free space plus
  `MIN_FREE_BYTES` (I.3.5), are those staged bytes, a version here's own files included. Short,
  `stage` adds nothing and copies nothing, every result ``not_added`` with "needs 1.2 GB free
  in the results registry, 0.4 GB is free.", for the job to say after "Test results not
  added: ". A version's state is ``to_add``, ``here`` or **``not_added``** in the preview
  (I.3.8 named the first two) and ``add``, ``here`` or ``not_added`` in `Staged`; causes are
  keyed by label, or by ``label/run_id`` for a run of a version here. `commit` judges a version
  here again at each rename: one that no longer verifies takes no run, in I.3.4's words.
  **So a result that is not added is never checked** (review Q2-R4): when I.3.4 says the
  registry cannot keep it (another version of the label, a version here that does not verify, a
  run of the id here) or its disk is short (I.3.5), its bytes are hashed by step 1 against the
  record only, and `check_result` and checks 1 to 3 never read it. A package whose such result
  was changed and restamped in its record then imports with ▲ not added (exit 0), where I.3.3
  ("a failure of any of them fails the import") and I.8's hostile row ("a report changed, record
  restamped") say it fails; nothing of it is added either way. Copying and checking it anyway
  (into a staging the short disk may not hold) is the owner's to decide, beside I.10 Q4. Pinned
  by `test_a_result_not_added_is_never_checked`. **The preview reads more than I.3.8 names**
  (review Q2-R6): `preview` makes `stage`'s judgement (`_judge`), so it reads each label's
  ``cohort.json`` here, hashes that version's own files (`kept_contents`, to tell ``here`` from a
  version that does not verify) and, for each package run whose id is in such a version, reads
  its ``report.json`` and hashes its kept output (`_run_here`, to tell ``already_here`` from
  another run): `list_report_runs`' names alone cannot. Its cost grows with the package's versions
  and runs already here, on each preview the service makes (lane Q5).
- **2026-12-02, lane Q2 (I.2.3): what `gather` counts.** ``unchecked`` counts reports: every
  carried report of a version whose own files do not verify counts once. A run directory with
  no ``report.json`` (an interrupted run) is passed over, as the store's scan passes it, and
  counts for nothing. ``not_kept`` counts the ledger records of a carried checkpoint that name
  a run the registry does not list; a record written before each run had its own record names
  no run and is not counted. Two carried checkpoints whose digests share their first 12 hex
  characters are each tried against a run named for both. The label and size refusals of
  I.2.5 come after the checks, so only a version that would travel refuses an export, and a
  report's caps are judged before its version's files.
- **2026-12-02, lane Q2 (I.3.6, I.5): `commit` takes the time it records, and the usage entry's
  fields.** `commit(..., at=None)`: the one time of the marks and the usage entries (now when
  omitted). The ``imported`` entry holds ``kind``, ``at``, ``run_id``, ``report_sha256``,
  ``checkpoint_sha256``, ``package``, ``manifest_sha256`` and ``revision``: the mark's facts,
  its ``imported_at`` being the entry's ``at``. A mark that cannot be written leaves its run in
  staging, not added.
- **2026-12-02, lane Q2 (A22): names whose production caller is a later lane.**
  `package_results.gather` (the export's child and the service's plan), `preview` (the
  service), `owned_staging`, `stage`, `commit` and `NO_REGISTRY` (the import job), each naming
  its caller in its docstring: lane Q3 (`package_transfer`) and lane Q5 (`packages`).
  `StoreScan.imported` and `imported_unread` are read by `record_states.measured_where` (lane
  Q4). `publish_staged`, `write_imported`, `record_import` and `read_imported` are called in
  this lane (`commit`, the store's scan). Each new guard's test was run against a broken
  variant of it (61 variants, each failing its test; four passed every test at first and were
  caught once a test was added for them: the ledger's report digest, a report digest the
  record does not name, a member copied at its size with other bytes, and another valid
  version of the label appearing before a rename), and the D7 contract against a direct import
  of `report_store` into `package_transfer` (lint-imports: broken).
- **2026-12-02, lane Q2, review Q2-R1 to Q2-R7: a test for each guard a broken variant passed.**
  In `test_package_results.py`: a mark that cannot be written (two runs in one version to add,
  one mark failing) leaves that run out of the renamed version, so every run the scan reads there
  is marked (Q2-R1); a version that appears before the rename with ``reports/`` linked out of the
  registry takes no run and nothing lands outside, and `publish_staged` refuses a label
  `validate_label` refuses, renaming nothing (Q2-R2); a store, a run and an output that are links
  are each said by their cause, by the preview and at the rename, and the report beyond a linked
  run is never opened (Q2-R5). In `test_report_store.py`: a dangling mark (Q2-R3), an impossible
  time and a package that is no plain name read as marks that cannot be verified, and a folder
  name "… - Copy" is a mark (Q2-R7). Each was run against a broken variant (14, each caught by the
  related tests: the review's M1, M2, M3 and M5; its M9 and M10, whose code this fix changed; the
  five words of Q2-R5; the calendar and plain-name checks; and A.5's rule in place of the
  plain-name one).
- **2026-12-02, lane Q3 (I.2.4, Q1's open point): a lineage longer than an argument is refused at the start, in
  words; it is not passed in a file.** A lineage with every text at its 200-character limit encodes to about 193 kB,
  past Linux's 128 kB for one argument (the exec fails with E2BIG, no words). `package_transfer.lineage_argument`
  encodes it (`encode_lineage`) and refuses one longer than `LINEAGE_ARGUMENT_MAX` (100,000 bytes, I.2.4's bound):
  "the record of the runs it was trained from takes 193 kB, more than the 100 kB an export is given. Include the
  runs it was trained from, so they travel as runs." (reason `usage`, stage `checking`). Chosen over a file the job
  owns because it keeps the job's inputs auditable: every input stays on the one command line the runner logs at
  the start, where a lineage file would be a second input that the job must bind, own and remove, and that is gone
  once it ends. Today's names take about 67 kB (Q1's pin). The export refuses such a request before it reads
  anything (`_check_export_request`), the script's `--lineage` is read by the record's own rules
  (`parse_lineage`), and the service's start must call `lineage_argument` before it starts the job: open for Q5.
- **2026-12-02, lane Q3 (Q2-R4, decided by decision 6): every carried test result is checked, added or not.**
  `package_results.stage` (lane Q2's file, changed minimally): `_to_stage` is every `results/` member the record
  lists, so each version and report is copied into the staging and checked by I.3.3's checks 1 to 5 whether it
  will be added, is here already, or this registry cannot keep it (another version of its label, a version here
  that does not verify, another run of its id); a failure fails the import before anything is published, naming
  the member and its check. Only a registry without room for that staging (every result's bytes plus
  `MIN_FREE_BYTES`) leaves them not added, unchecked (▲), and the import goes on (I.3.5). `commit` publishes only
  what is to be added, as before. Q2's line above "So a result that is not added is never checked" no longer
  holds. `preview`'s `need_bytes` is the same staging (one rule for the preview's room and the job's): open for
  Q5, whose `results_bytes` I.3.8 calls "what would be written in the registry". Q2's tests follow
  (`tests/unit/test_package_results.py`, outside I.7.3's Q3 files): `test_a_result_not_added_is_never_checked`
  is `test_every_result_is_checked_whether_it_is_added_or_not` (a restamped report fails into an empty registry,
  beside another version of its label and with the same run here; a short disk leaves it unread),
  `..._copies_only_what_it_adds` is `..._checks_every_result_it_carries`, and the conflict test's `need_bytes` is
  every result's.
- **2026-12-02, lane Q3 (I.8, decision 4 kept): the test at test_package_import.py:252 changes how it makes a
  source this server cannot keep.** Its hp.obo restamped with annotation rows is exactly I.3.2's "intact source its
  dataset record does not name", which now fails at step 2 (that test is the S2 one). Decision 4 stays pinned by
  the same test, with this server's source reader refusing the named bytes (a driver patches
  `acquire.verify_source`): "HPO: not kept.", exit 0. The test at :297 is unchanged. Likewise
  `test_no_checkpoint_is_unpickled_before_its_digest_and_only_weights_only` now finds nothing read at all (step 1
  refuses first), and its weights-only half is `test_every_checkpoint_read_is_weights_only_and_bound_to_its_digest`.
- **2026-12-02, lane Q3 (I.3.2): the words of runs already here are read too, and the junction comes first.**
  Each checkpoint's stage, task, operation, family and parent must be the record's, for a run this import adds
  (read from its staged copy) and for one already here (its file here read against the listed digest, for its
  facts alone, without comparing its training record again): the import record's lineage writes each carried
  generation from the record's words as "confirmed by bytes read here" (I.1.7), which an unread run would not be.
  The words: "the run X holds last.pt, whose parent is not the one its package record lists." (or stage, task,
  operation, family; parent first). The junction is checked before the words, so a restamped lineage reads "…
  which the package's lineage does not hold." and a restamped entry "… whose parent is not …" (I.8's two rows
  apart). `tests/fixtures/package_world.restamp` now writes a checkpoint's entry as its bytes say it (the import's
  own reading, `package_transfer._facts`), so a restamped package still reaches the reader that must refuse it
  (P3-R2's `DISAGREEING` tests).
- **2026-12-02, lane Q3 (I.3.1, I.3.5, I.3.6): the steps and words as built.** The stages are `reading` (the
  import record encoded, then the pass in bytes, `_check_members`), `workspace` (with S2 and S5), `models`,
  `results` (only with a registry and a record that holds results), the acquisition's `receiving` and `checking`,
  `publishing`; the results commit follows `published`. The registry's staging (`owned_staging`) is made
  as the workspace step begins, around both workspace flows (around `write_and_publish` for a new one), not at step
  4, and removed on every way out all the same. Without `--registry` one item `results`, level `not_added`, reason
  `NO_REGISTRY`, counts `{"not_added": n}`: the child is not told the service's reason, which a page takes from the
  job's inputs (`results_cause`, I.3.5); with a registry whose staging cannot be made (refused, absent, read-only)
  the same item with "the results registry cannot be used (<why>)" and the import goes on. With a registry, an item `results:<label>` per data version: level `added` when any was added, else
  `already_here` when any is, else `not_added`; reason the distinct words joined by "; "; counts `{added,
  already_here, not_added, not_registered}` (`not_registered`: added results whose words say "kept, not
  registered"). For those counts `JobProgress.item` gains `counts` (`src/utils/job_progress.py`, outside I.7.3's
  Q3 files), held only when given, as `cause` is: an item had no place for them. A reused workspace whose runs are
  all here and whose results are new holds SIGINT for the results commit as for any first publish, and writes no
  import record (test results are not listed in it, I.1.7). Words the section does not give: the pass "the drive
  was removed or replaced." / "the drive could not be read at <path>. Plug it in and import again."
  (`drive_gone`); a received source digest other than the record's "sources/<file> does not match the package: its
  checksum (SHA-256) differs. Added before it stopped: 3 source files." (or "No source file was added.", reason
  `differs`, stage `checking`), counting every file the acquisition kept, since it publishes item by item; "this
  job's staging is in the results registry already." (`usage`); the results registry's disk filling while the
  results were copied (`no_space`).
- **2026-12-02, lane Q3 (I.2.3, I.2.4, I.2.5): the export as built.** The test results join the copies after the
  sources; what went and what stayed is the export's item `results` (level `carried` or `none`, counts `reports`,
  `versions`, `unchecked`, `not_kept`) and `ExportResult.results` and `.staying` (added), and the script prints
  "Test results: 1 carried, measured on 1 data version." with a clause per cause that stayed (E.6's Done, I.6.1).
  Words the section does not give: "the results registry cannot be used: <words>" (`usage`); "the data version
  <label> changed while it was copied." (`changed`, beside I.2.5's report words); "a workspace package carries no
  lineage and no test results" and "the results registry is named by its absolute path" (`usage`); the script's
  "--results and --registry go together" and "--lineage is not a lineage: <the reader's words>" (exit 2). A lineage
  that meets no run names the lowest carried run on the model's chain (the one it would join). The record's
  read-back syncs the staging, drops the record from the page cache and scans it from the drive, its digest the one
  `publish_bytes` returned.
- **2026-12-02, lane Q3 (F.1, I.7.1, A22): names.** `ExportRequest.lineage` and `.registry`,
  `ImportRequest.registry`, `ImportResult.results`, `ExportResult.results` and `.staying`, `"results"` in
  `REFUSAL_REASONS` and `IMPORT_STAGES`, `LINEAGE_ARGUMENT_MAX` and `lineage_argument` are public; the last two
  have their production caller here (`_check_export_request`), and the service's start (Q5) shares them. The words
  of a registry that cannot be used stay private (`_REGISTRY_UNUSABLE`) until a page needs them. `_named_sources`,
  `_check_members`, `_check_sources_named`, `_check_bound_files`, `_junction_run`, `_checked_words`,
  `_lineage_unmet`, `_export_results`, `_import_results` and `_Results` are private; only the last two of the
  export's and the import's functions import `package_results` (pinned by
  `test_package_export.py::test_package_results_is_imported_only_where_a_box_is_ticked`, which also lists
  `packages.py`'s `_results_plan` and `_results_preview` for Q5). `tests/fixtures/package_world.py` gains
  `build_world(measured=True)` (`measure`: a supplied version imported from the workspace's own graph, the disease
  child measured by the real `measure_scorer --record` on CPU and registered, the registry the deployment's),
  `LABEL`, `kept_reports` and `lineage_of`. The runner admits `<registry>/.incoming/<job_id>` as an owned path
  already (its parent is `.incoming`); a round trip through the runner owns it, and the service's start passing it
  is Q5's.
- **2026-12-02, lane Q3 (I.8, G): each new guard's test was run against a broken variant of it** (41 variants,
  each failing its test: 13 of the export, 19 of the import, 4 of the scripts, 2 of Q2-R4's `stage`, 1 of the
  item's `counts`, 2 of the import-site test). One, a record without results entering the results' staging, passed
  every test at first and was caught once `test_a_package_without_test_results_says_nothing_of_them` held that
  `package_results` is never reached for it.
- **2026-12-02, lane Q3, review Q3-R1 (I.3.2's residual, I.9 risk 2): a received source of other bytes stops the
  acquisition there.** `_import_sources` gives the one acquisition (`acquire`, unchanged) one file at a time, in
  role order, and stops at the first whose received digest is not the record's: no later file is acquired, and
  "Added before it stopped: 2 source files." counts the files added before it ("No source file was added." when
  none; one kept here already is not counted). As first built, one batch acquired every later file too and the
  words counted them as added before it stopped, wider than I.3.2's residual and not true; the Q3 line above
  ("counting every file the acquisition kept, since it publishes item by item") no longer holds. Pinned by
  `test_other_bytes_received_after_the_pass_stop_the_import_there_and_say_what_was_kept` (the first role and the
  third, with the roles acquired).
- **2026-12-02, lane Q3, review Q3-R2 (I.3.5): only the registry's own refusal at the results' stage is ▲.** The
  stage takes `RegistryRefused` (read through `package_results`, which imports it; the D7 contract keeps
  `cohort_registry` from `package_transfer`) as a registry that cannot be used; any other `ValueError` fails the
  import (a traceback, exit 1). As first built, every `ValueError` but `ResultsRefused` and `PackageRefused` read as
  ▲ and the import went on, and only the order of the clauses kept a member's copy that differs from reading so.
- **2026-12-02, lane Q3, review Q3-R5 (I.3.5; outside I.7.3's Q3 files, minimal): a `<registry>/.incoming` that is
  not a folder is a registry that cannot be used.** `package_results.owned_staging` raises `RegistryRefused`
  ("<registry>/.incoming is not a folder. Replace it with a folder. Nothing was written.") when `.incoming` is a
  file or a link leading nowhere: its `mkdir(exist_ok=True)` raised `FileExistsError`, which the function documents
  for the job's staging alone, and the import refused every package with "this job's staging is in the results
  registry already.". Now the results are not added (▲) with those words and the import goes on, as with a link to
  a folder already. Changed where the error arose, not in its caller, so the words say what is there.
- **2026-12-02, lane Q3, review Q3-R6 (I.3.3 check 5 at the commit; outside I.7.3's Q3 files, minimal): no result
  is added without its model.** `package_results.commit` adds no run whose checkpoint has no file here (`files`):
  before any mark it removes that run's staged copy, so a version to add is renamed without it (and not at all when
  none of its runs stays), and the row says "<label>/<run_id>: its model was not added.". Into a workspace here
  whose run is not added at the publish (a run of its name appeared, or the rename failed), its results were
  committed, marked and said "kept, not registered: its checkpoint is not on this server" (Q2's words, now gone
  with their unreachable branch), so the registry held results of a model this server does not hold. The rule is in
  `commit`, not the import job, because a version to add is renamed whole with every run staged in it and only
  `package_results` knows that layout. Q2's `test_a_checkpoint_not_named_here_is_kept_and_not_registered` becomes
  `test_a_result_whose_model_is_not_here_is_not_added_nor_renamed_with_its_version`, and its mark test names a file
  for both checkpoints so its second run still reaches the mark (`tests/unit/test_package_results.py`). Unchanged
  and open: such an import says `PUBLISHED` although nothing of the workspace was published (P3's rule for a run
  that appeared at the publish: said by name, exit 1).
- **2026-12-02, lane Q3, reviews Q3-R3, Q3-R4, Q3-R7 (I.8): tests for the guards a broken variant passed.** The
  tampered report, restamped, into a workspace here as into a new one (no source kept: step 4 comes before step 5);
  a results commit that fails after `published` (the registry refusing, an I/O error): every result not added,
  "the results registry cannot be used (…)", exit 0 through the command; the registry's disk filling while the
  results are staged (`no_space` at `results`); this job's staging in the registry already (refused, `usage`, left
  as it was); S5 for `workspace/train_samples.json` as for `workspace/kg.json`; a results member changed after the
  pass (`differs` at `results`, naming it); a registry refusing at the stage (▲) and any other refusal there
  (fails); `.incoming` a file, a link leading nowhere and a link to a folder (▲). The import-site test resolves a
  relative import against its module's package (`from . import package_results`, `from .package_results import
  …`, `from ..evaluation import package_results`). The new tests failed on the code before these fixes where it
  changed (7: Q3-R1 twice, Q3-R2, Q3-R5 twice, Q3-R6 twice), and each guard's test was run against a broken variant
  of it (14 variants, each failing its test: the review's U1 to U7, and seven of the fixes: the stop at the first
  mismatch, twice; the stage's `RegistryRefused`, twice; `.incoming` not a folder; a result whose model is not
  here, twice).
- **2026-12-02, lane Q4 (I.5): `measured_where` is bound to the bytes, and says more than the
  two causes I.5 names.** `record_states.measured_where(store, run_id, report_sha256)` reads
  ``here`` only when the store's one scan read exactly those report bytes in that run and found
  no mark, and ``another_server`` only when the mark it read names them. Beside I.5's two causes
  (a run in `imported_unread`, a store that could not be scanned) it is ``cannot_be_verified``
  for a run the scan read no report in (none kept, a link, one that does not read), for bytes
  other than the scan read there (the mark binds the scan's bytes, not the caller's), and for no
  run (a record merged before each run had its own record names none). Never "here" (skill §6).
  It also returns the mark's ``revision`` beside I.5's ``where``, ``package`` and
  ``imported_at``, so the results row's ``imported`` (I.5's ``{"package", "imported_at",
  "revision"}``) comes from the one read.
- **2026-12-02, lane Q4 (I.5): one rule joins the reads of one result, `measured_of`.** Every
  read of one result (`measured_where` for each place that keeps it, or each byte string its run
  is named for) is said by `record_states.measured_of`: their answer when all agree,
  ``cannot_be_verified`` when none was read or they differ, nothing chosen between them. Its
  production callers are `contest_states` and the results service's row (`results._result`).
- **2026-12-02, lane Q4 (I.5, `contest_states`): ``measured`` also holds each given record's run,
  for the bytes the record names.** I.5 names "each run the scan grouped under that key". As
  built, each record passed in that names a run (``run_id``) adds that run, read for its own
  ``source_artifact_digest``; a run read both ways that differs (the record names other bytes
  than the store keeps now) is ``cannot_be_verified`` (`measured_of`), and a record's run the
  store no longer keeps is in the map as ``cannot_be_verified``, not missing. So
  `contest[key]["measured"][run_id]` (P5's Recorded results, the route) holds every record that
  names a run, and never shows the store's mark for bytes the record does not name. A record
  naming no run has no entry: the route reads it as ``cannot_be_verified``, and P5 does the same.
  `contest_states` now reads `StoreScan.runs`, `digests`, `imported` and `imported_unread`, so the
  stand-in scan of `tests/unit/test_webui_model_list.py` (outside the lane;
  `test_contested_and_unchecked_are_counted_apart_from_the_report_store`) gains those four fields,
  empty; nothing else in it changed.
- **2026-12-02, lane Q4 (I.5, the results rows): a row no listed store keeps cannot be verified.**
  Each row's ``measured`` is `measured_of` over `measured_where` for each listed store keeping its
  report (`_Kept` carries its store's read). A ledger record alone ("report not available") and
  a historical record are ``cannot_be_verified``; a run two listed stores say differently (a mark
  in one copy only) is ``cannot_be_verified``, as `_group` says stores that describe a group
  differently. ``imported`` is ``{"package", "imported_at", "revision"}`` only for
  ``another_server``, null otherwise. `long_rows`' three columns stand after ``conflict``
  (``measured``, ``imported_package``, ``imported_at``); the revision is in the rows only, as I.5
  lists the columns.
- **2026-12-02, lane Q4 (I.5, the route): the field is ``where_measured``, a `RecordMeasured`.**
  I.5 names it ``measured``, but `KgEdgesRecordView` already has a field of that name (a KG edge
  set's run's own counts and metric statuses, which the results rows read), so a KG edge set's
  record could not be shown (pinned by `test_ledger_by_data_kind.py`'s union test). Each loaded
  record view gains ``where_measured`` instead, a `RecordMeasured` (``where``, ``package``,
  ``imported_at``; a validator holds ``package`` and ``imported_at`` set exactly for
  ``another_server``); P5's read-only view reads that name. The route
  takes it from the same `contest_states` read as ``contest`` (`_contest_states` returns both),
  by the view's ``run_id``; a record naming no run, or whose entry the model refuses (logged),
  reads ``cannot_be_verified``, never a 500 that would take the model status with it.
- **2026-12-02, lane Q4 (I.7.3, I.8): tests placed, two test files outside the lane.** No
  `test_record_states*.py` or `test_results_service*.py` existed: the rules are tested in the new
  `tests/unit/test_record_states_measured.py` and `tests/unit/test_results_service_measured.py`
  (the latter on `test_results_export.py`'s ``world``), the route's in
  `tests/unit/test_loaded_model_evaluations_api.py`. `tests/unit/test_results_export.py`, the
  results service's existing test, gains the three columns in its pin of the export's column
  order (the pin fails otherwise; nothing else in it changed); `test_webui_model_list.py`'s
  stand-in scan is said above. Each new guard's test was run
  against a broken variant of it (21 variants, each failing its test: the four causes of
  `measured_where`, `measured_of`'s agreement, empty and order, `contest_states`' two sources and
  its record binding, the rows' store agreement, ledger-only rows and ``imported``, the three
  columns, and the route's shared read, fallback, validator and refused entry), and every new
  test failed before the change. A22: `measured_where` and `measured_of` are called by
  `contest_states` and the results service; Q5's `server_lists._report_items` (I.5's table) is
  to call `measured_where` with the store it already scans and the run's ``report_sha256``,
  which reads ``cannot_be_verified`` for a run that kept no report.
- **2026-12-02, lane Q5 (I.2.1, I.2.2): the export plan as built.** `ExportForm` gains `include_ancestors` (True) and
  `include_results` (False), read back by `from_inputs` with `is not False` and `is True`. `ExportPlan` keeps `runs`,
  `run_files`, `log_files` and `run_bytes` as the workspace's whole chain (what goes with the box ticked) and adds
  `ancestor_runs` (base first), `ancestor_files` (their checkpoint files) and `ancestor_bytes` (their checkpoints and
  logs); `beyond`, I.2.2's "lineage parts": each run found past the workspace, base first, as ``(workspace,
  Generation)`` (the listed workspace it is in, None for a generation recorded here, grey);
  `lineage(include_ancestors)`; `best_weights_in`; `results` and `results_cause`. `total_bytes` and `need_bytes` take
  `include_ancestors=True, include_results=False` as I.2.1 says. A generation's words are those of its file on the
  chain (the one the run under it names as its parent), its files those of the run's listing, a file whose digest was
  not read counted and never listed. In another listed workspace the walk takes the run of the parent's name holding
  its digest, and a run already passed ends the chain there; at most `LINEAGE_MAX` generations are found past the
  workspace. `best_weights_in` is the run holding the chosen file's best weights whenever it is not the file's own
  (`CheckpointItem.best_weights_run`, resolved as Continue resolves it, `checkpoint_paths.recorded_file_run`): the
  form says it when that run does not go (an ancestor with the box unticked, any run the plan does not carry). I.10's
  first open point, best weights in a left-out run, is built to its default: allowed, the plan saying where they are
  for the ▲ words.
- **2026-12-02, lane Q5 (I.2.3): the plan's results, two gathers.** Ticked, `package_results.gather` runs once over
  the model's run's checkpoints and once over its ancestors' in the workspace (an empty one is not asked), without
  the workspace's binding (I.2.3), so the numbers follow the ancestors box: `ExportPlan.results` maps the box's value
  to a `CarriedResults` (reports, versions, bytes, files, and what stays by cause, summed), a data version both were
  measured on counted once. A version both gathers read is hashed by `kept_contents` twice; `gather`'s `staying` is
  not split by checkpoint, which one gather over the whole chain would need. Unticked, `results` is None and the
  registry is not opened; `results_cause` ("Needs a results registry.", the setting's refusal, a result that cannot
  travel in I.2.5's words, or `package_transfer.REGISTRY_UNUSABLE` with the registry's) is said for a model package
  whichever way the box is, and is a problem only ticked. `check_export` plans again when the form asks for results
  its plan did not read (`_reads_less`, the NF-1 rule).
- **2026-12-02, lane Q5 (I.2.1, I.2.4): the problems and the start.** A lineage longer than an export is given (Q3's
  open point) is the check's problem under a new key, ``ancestors``, in `lineage_argument`'s words, and
  `start_export` refuses with it before anything starts. More files than a record lists (`MAX_MEMBERS`, counted for
  the three boxes as the form has them) is ``results``' problem, I.2.1's words, whichever box is ticked (with none
  ticked it cannot happen to a workspace's files). The start passes ``--run`` for the model's run and, with the box
  ticked, each ancestor in the workspace; ``--lineage`` whenever the plan's lineage is not empty (a base in another
  workspace travels as lineage with the box either way, where P4's start passed none); ``--results --registry`` only
  ticked. Its ``inputs`` gain ``include_ancestors``, ``include_results`` and ``registry``.
- **2026-12-02, lane Q5 (I.3.8, I.10's third open point, PKM-04): the import's box is unticked by default.**
  `ImportForm` gains `include_results: bool = False` (I.3.8 says True), read back with `is True`: I.10's first
  alternative, the one recommended for this lane, a receiving server opting in as the exporter did, kept a one-line
  change. `start_import` passes ``--registry`` and owns ``<registry>/.incoming/<job_id>`` only with the box ticked, a
  record holding results and a results registry that is usable and writable (`os.access`); a registry short of room
  is still passed (the child says so, as its stage does). Its ``inputs`` gain ``include_results``, ``registry``,
  ``results`` (``{label, run_id, state}`` as previewed) and ``results_cause``: the preview's, or `RESULTS_LEFT_OUT`
  ("left out on import") with the box unticked, None for a record without results.
- **2026-12-02, lane Q5 (I.3.8): the preview as built.** `ImportPreview` gains `lineage_grey`, `best_weights_in`,
  `results`, `results_versions`, `results_cause`, `results_causes` and `results_bytes`. `nothing_to_add` keeps its
  meaning (test results aside) and `adds_nothing(include_results)` is the one rule `check_import` refuses by (a
  form's need line says it too). The one cause: `NO_REGISTRY_HERE` ("no results registry is set here"),
  `REGISTRY_UNUSABLE` (made public in `src/evaluation/package_transfer.py`, outside I.7.3's Q5 files, so the job and
  the page say one sentence) and `RESULTS_NO_SPACE` (`package_results._NO_SPACE`, restated and pinned equal); with no
  room for the staging, each result and version to add reads ``not_added``, as `stage` makes them. **`results_bytes`
  is the staging the check needs** (Q3's open point): every ``results/`` member, added or not (decision 6, Q2-R4),
  more than what is written into the registry for keeps. `lineage_grey` asks each generation's digests of the family
  view's own lookup (`server_lists.parent_lookup`, `_parent_lookup` made public with this second caller; `None` for
  every listed workspace).
- **2026-12-02, lane Q5 (I.3.8, C.2, the mockups' change 24, PKM-14): the preview reads one file of the drive, for a
  continued model.** C.2 says nothing on the drive is opened but the record, and the record does not say where a
  model's best weights are. So `best_weights_in` is read from the model's own file, only when its record entry says
  it continued a run (``resume`` or ``extend``: another run's best epoch can hold them), only when it is at most 512
  MB, bound to its listed digest before it is parsed (`read_checkpoint(expected_sha256=, within=package,
  weights_only=True)`, `checkpoint_paths.recorded_best_weights`); that run when the package does not carry it and the
  workspace it goes into does not hold that file with that digest. Any other model's file is never opened. A file not
  as listed says nothing; the import's own pass refuses it.
- **2026-12-02, lane Q5 (I.4): the recorded state as built.** `family_rows(..., recorded=)` places a parent
  ``recorded`` after ``elsewhere`` and after a run of its name in another listed workspace that cannot be read (that
  stays ▲: whether it is the parent cannot be said), before "changed" and "absent". `RecordedIndex` and
  `recorded_generations(records)` (public: `list_family` and its test) index every generation of the import records
  by each checkpoint digest, the newest record winning; `FamilyRow.lineage` holds them as the record keeps them plus
  ``package`` and ``imported_at``. A grey generation is never an item. Until P5 passes it on
  (`model_list.family_views`) and draws it, a Models row whose parent is recorded draws no ▲ "parent unavailable"
  where a4f7ef9 drew one, on three surfaces (review Q5-R4, below).
- **2026-12-02, lane Q5 (I.5, Q4's open point): a result that names no run was measured here.** Packages carry
  results only by run id (`RUN_ID_PATTERN`), so a record merged before each run had its own record was never
  imported: `record_states.measured_where(store, None, …)` is ``here`` whatever the store, and
  `record_states.record_measured(group, run_id)` is the one read of one record (the loaded-model route's, P5's
  Recorded results'). The results service's row that no listed store keeps is read by `measured_where` with no scan:
  a historical row ``here``, a ledger-only row with a run ``cannot_be_verified`` as before. A mark that cannot be
  read or names other bytes on a run id still reads ``cannot_be_verified``. Files outside I.7.3's Q5 row, each
  changed minimally: `src/api/services/record_states.py`, `src/api/services/results.py`,
  `src/api/routes/evaluations.py` (the route's `measured` and `RecordMeasured`'s description), and the tests that
  pinned the old answer, `tests/unit/test_record_states_measured.py`, `tests/unit/test_results_service_measured.py`
  and `tests/unit/test_loaded_model_evaluations_api.py`.
- **2026-12-02, lane Q5 (I.5's table): the run listing's ``measured``.** `ReportItem.measured` is `measured_where`
  from the scan `run_contest` reads, for the bytes the run's state read; None exactly when the description is (no
  state read, or no report kept), not ``cannot_be_verified`` for a run that kept none (Q4's open point). Its test is
  in `tests/unit/test_record_states_measured.py`, beside the marks' fixtures.
- **2026-12-02, lane Q5 (C.1, the mockups' service gaps): the listing names what is not a package and measures what
  it cannot read.** `Listing.not_packages` names the first `MAX_NOT_PACKAGES` (5) visible folders without a record (a
  name that is not text with backslash escapes); `skipped` stays the count of all, so the rest are counted. A
  ``newer`` or ``unreadable`` package whose record was not read as one has `size_bytes` from its folder's regular
  files' stats (`_folder_bytes`: no link followed, no file opened, at most 10,000 entries, else None); a link entry,
  a name that is not text, a record gone and a drive that fails are not measured. Tests in
  `tests/unit/test_server_lists_packages.py`, outside I.7.3's Q5 row.
- **2026-12-02, lane Q5 (owner question PKM-07): the transfer folder's drive and folder names.** `FolderFacts` gains
  `drive_name` (the mount point's last part when the folder is not on the server's own disk; None there, or when the
  mounts cannot be read) and `folder_name`, from `/proc/self/mountinfo` through one reader, `packages._mount_point`
  (its fifth field, the kernel's octal escapes undone, the longest mount point at or above the folder). No new
  dependency.
- **2026-12-02, lane Q5 (I.3.8's last row): the registry's Apply gate.** `APPLY_GATES[KEY_REGISTRY]` is ``("gpu",
  "gpu_locks", "imports", "data")``: I.3.8's ``"uploads"`` is the retirement's ``"imports"`` (the service's own
  version import), kept as it is, then any data job. Two tests of `tests/unit/test_source_settings.py` pinned the
  registry applying while a data job ran: the one by key applies the intake folder beside the waiting keys instead,
  the one through the real runner now has the registry wait.
- **2026-12-02, lane Q5 (I.8): the round trip and the tests as placed.** The six steps run in one test
  (`test_both_boxes_carry_the_lineage_and_the_test_results_through_the_runner`) on the `servers` fixture: A's child
  measured by `package_world.measure`; B, C, D and E are folders of their own, saved and applied. The loaded-model
  route's answer is its body for B's file read (`evaluations._recorded_results`), not a served pipeline. Step 5's
  import goes into a fresh server (the package's record is the one B imported). The family view's rules are tested in
  the new `tests/unit/test_server_lists_family.py`; the gate in `tests/unit/test_server_settings.py`; the best
  weights' read in `tests/unit/test_checkpoint_paths.py`. The second open point of I.10, a supplied version's case
  source, keeps its default (not carried): `gather` carries only a version's own files.
  `tests/unit/test_webui_data_locations.py` built a `Manifest` without Q1's `lineage` and `results` and failed at
  a4f7ef9 already; its two arguments are added.
- **2026-12-02, lane Q5: the checks as run.** Against a4f7ef9's source, 35 of the lane's new or changed tests fail
  and pass after (the round trip's six steps among them; the other 619 tests of those ten files pass either way). 62
  broken variants of the lane's guards, each applied in place, its test run and the file restored: 54 caught at once;
  7 caught once their tests were made to reach them (a record of kind ``self`` naming a file, a grey chain past 32
  generations held by two imports, a folder past the entries its size reads, the results by the ancestors box read
  apart (`test_the_results_follow_the_ancestors_box`), one gather over the whole chain, ``--registry`` passed with
  the box unticked, a grey generation left out of an export's lineage); 1 equivalent (the later of two mounts at one
  place: they are one path), whose words were dropped from `_mount_point`. Caught among the 54: the best-weights read
  (its own run, the listing's run), the recorded state's place and chain (run name, a listed digest, a cycle, the
  newest record, `list_family`'s read), the run listing's ``measured`` (no contest, no bytes), `not_packages`' cap,
  the folder size (links, unread packages), ``here`` for no run (`measured_where`, `record_measured`, the results
  service, the route), the registry's gate, the forms' defaults and read-backs, the ancestors box (bytes, lineage,
  ``--run``, files), the results box (NF-1, read only ticked, its cause only ticked, ``NEEDS_REGISTRY``, a version
  counted once), the lineage check, ``--lineage``, `MAX_MEMBERS`, the walk past the workspace, the files named first,
  `best_weights_in`, the preview's registry causes, room and adds-nothing rule, the import's ``--registry``, owned
  staging and cause, the grey count, each gate of the preview's one read, and the mount reader (escapes, longest, own
  disk). Related test files once (1,903 passed; the three that failed are the two registry-gate pins and the
  `Manifest` fixture above); `lint-imports`: 5 kept, 0 broken.
- **2026-12-02, lane Q5 (open):** P5 draws `FamilyRow.lineage` (passed through `model_list.family_views`), the export
  form's lines from `ancestor_runs`, `beyond`, `best_weights_in` and `results` (the results box's words from
  `results_cause_for` with the form's ancestors box), the import form's from `results*`, `lineage_grey` and
  `best_weights_in`, the drive's and folder's names, and the listing's Holds and "Exported by" from
  `PackageItem.results`, `revision` and `dirty`. P4's open point on the sources' words (a folder set and refused,
  said two ways) is not taken here: the results' one cause is in the inputs, the sources' is not. Until P5 draws
  ``recorded``, three Models surfaces lose a ▲ (review Q5-R4, below).
- **2026-12-02, lane Q5, review Q5-R1 (I.2.3): a refusal of the ancestors' test results refuses only a package that
  carries them.** `_results_plan` gathers the model's own run first and the ancestors apart, each refusal caught on
  its own: the own run's (I.2.5's words, or the registry's) is `results_cause`, as before, whichever way the
  ancestors box is; the ancestors' alone leaves ``True`` out of `ExportPlan.results` and is kept privately, and the
  new `ExportPlan.results_cause_for(include_ancestors)` (production caller `check_export`; P5's form words) gives it
  only with the box ticked. So unticked, the model's own results go, as the export job gathers only the checkpoints
  it carries; `_results_for` reads the box's value with `.get`. Test:
  `test_a_refusal_of_the_ancestors_results_is_a_problem_only_while_they_go`.
- **2026-12-02, lane Q5, reviews Q5-R2 and Q5-RB-3 (§C.4, I.3.5): test results that cannot be added are refused by
  their cause, never as "here".** `ImportPreview.adds_nothing` is unchanged; its refusal's words come from
  `_adds_nothing_words`: with the results box ticked and a result ``not_added``, `NOTHING_ELSE_HERE` ("Everything else
  in it is here already, and its test results cannot be added") and the cause after ": " (the one `results_cause`:
  no registry set, one that cannot be used, not the room its check needs; else that result's own in
  `results_causes`, by ``label/run_id`` then label, as a version of the label here holding other data); unticked, or
  every result here already, `EVERYTHING_HERE` as before. `start_import` refuses with the same words. Test:
  `test_test_results_that_cannot_be_added_are_refused_by_their_cause_never_as_here` (the four causes, the box
  unticked, every result here).
- **2026-12-02, lane Q5, review Q5-R3 (PKM-07): the mount reader splits at newlines only.** The kernel escapes a
  newline in a mountinfo field and leaves every other line break as it is (a volume label may hold U+2028, U+0085, a
  form feed or a carriage return), so `_mount_point` reads the file as bytes (no newline translation), decodes with
  ``surrogateescape`` and splits at ``\n`` only. Its test adds those four breaks in a mount point and in a source
  field.
- **2026-12-02, lane Q5, review Q5-R4 (I.4, open until P5): three Models surfaces lose the ▲ of a recorded parent.**
  `family_rows` returns ``recorded`` (with no ``parent_problem``) where a4f7ef9 returned ``unavailable``, and
  `src/webui/components/models_page.py` (P5's) knows only ``listed``, ``elsewhere`` and ``unavailable``: the family
  view draws no parent bound (`family_view`, its ``bounds``), the detail's Parent row (`parent_html`) shows the
  parent run and fingerprint with no state and no "parent unavailable", and the provenance's "Parent unavailable"
  row (`identity_html`) is not drawn. Not changed here: the page is P5's, which draws the grey chain in their place; until P5 merges,
  an imported fine-tune whose base was not carried reads as if its parent were unremarkable on those three surfaces.
- **2026-12-02, lane Q5, reviews Q5-RB-1 and Q5-RB-2 (I.6.3's Holds, E.2 I4's "Exported by"): the listing says what
  a page draws per row.** `PackageItem` gains `results` (the record's kept reports, 0 for none or a record not read),
  `revision` and `dirty` (as the record states them; None when not recorded or not read), set by `judge_package`,
  so P5 needs no preview and no private read per row. Tests: `test_the_listing_says_how_many_test_results_a_package_carries`
  (reports counted, not versions) and `test_each_package_is_listed_by_name_in_its_state`.
- **2026-12-02, lane Q5, review Q5-RB-4 (I.8): the round trip binds the grey base to A's bytes.** Step 3 also asserts
  that the recorded generation's checkpoint digests are A's base's (the child's parent digest among them), its file
  count, dataset fingerprint (A's, the package's) and package name, and that B2's child files and dataset
  fingerprint are A's.
- **2026-12-02, lane Q5, review Q5-RB-5 (I.3.5): the four results causes in one form.** `RESULTS_NO_SPACE` is
  `package_results._NO_SPACE` less its full stop (the pin above becomes ``RESULTS_NO_SPACE + "." == _NO_SPACE``), so
  `NO_REGISTRY_HERE`, `REGISTRY_UNUSABLE`, `RESULTS_NO_SPACE` and `RESULTS_LEFT_OUT` are clauses alike, lowercase with
  no stop of their own, pinned together in `test_the_no_space_words_are_the_job_s`.
- **2026-12-02, lane Q5, the review fixes' checks as run.** Against 1b40586's source, 9 of the new or changed tests
  fail and pass after (R1, R3, RB-1, RB-2, RB-5, and R2/RB-3's four causes; the refactored
  `test_new_test_results_are_something_to_add_only_while_the_box_is_ticked` passes either way). 20 broken variants,
  each applied in place, its test run and the file restored, all caught: 2 of the mount reader (`splitlines`, read
  with newline translation), 6 of R1 (the cause for the box ignoring it, either way; the check reading the box-free
  cause; either gather refusing both; the own run's refusal only with the ancestors; a strict key), 4 of R2 (always
  "here", the cause unticked, a result here already read as not added, no result's own cause), 2 of RB-1 (versions
  counted, none counted), 2 of RB-2, 1 of RB-5, and 3 of the export's generations through the round trip (only the
  file named first listed, no dataset, a file count of 1), of which the first two pass 1b40586's round trip. Related
  test files once (`test_packages_service.py`, `test_server_lists_packages.py`, `test_server_lists_family*.py`,
  `test_checkpoint_paths*.py`, `test_server_settings.py`, `test_webui_data_locations.py`, `test_operator_access.py`,
  `test_entry_documents.py`, `test_pyg_install_identity.py`, the round trip): 630 passed; `lint-imports`: 5 kept, 0
  broken.
- **2026-12-02, lane P5-0 (I.12, E.12, F.1, F.6): the shared pieces, so the two page lanes edit no shared file.**
  §I.12 settles the mockups' 33 proposals and the open owner questions at their defaults; P5 builds to it where it
  differs from E or I.6. `src/webui/components/package_panel.py` holds every word of E.12, I.6.6 and I.12, the six
  help topics (`TOPIC_HELP`, registered once by `shell.build_shell` beside `RENDERER_HELP`, not by each page), the
  job readers (`read_job`, `read_export_job`, `job_roots`), the stages (`stage_words`, `stage_name`) and the pure
  HTML builders: the export form's rows and lines (`what_goes_html`, `size_row`, `sources_box`, `ancestors_box`,
  `results_box`, `transfer_row`, `folder_words`, `name_note_html`, `export_need`), the jobs as they run
  (`running_html`, `cancel_words`) and end (`export_done_html`, `export_ended_html`, `import_done_html`,
  `import_ended_html`, `retry_primary`). F.1's Gradio pieces (`create_package_panel`, `create_model_export`, their
  hosts and views, `settle`, `opening_place`) are the page lanes', in modules of their own, as are the import form's
  own builders (Datasets only). The pieces have no production caller until those lanes wire them (A22's exception,
  as for the Q lanes' names). Names and places the spec did not give: `NOT_HERE` and the grey generation's words are
  in `package_panel` (I.6.6 put `NOT_HERE` in `model_list.py`, a page lane's file); the constants hold no status
  mark, which the renderer draws; `package_panel` imports `src.evaluation.package_transfer` (`REFUSAL_ITEM`) and
  `src.kg.package_format` (`package_name_problem`) beside F.5's two packages (`lint-imports`: 5 kept). E.12's
  `OWN_DISK` is not restated: I.12 item 21's two lines replace it on the forms. The test file is
  `tests/unit/test_webui_package_panel.py` (F.6's `test_webui_packages.py` stays the page lanes').
- **2026-12-02, lane P5-0 (I.3.7, I.12 item 20): a package job records its refusal's reason.** I.3.7 and item 20
  choose a failure's next step by `TransferRefused.reason`, and the job's record held only the words (its last
  output). Both scripts now say it in the job's progress (`package_transfer.REFUSAL_ITEM`, level ``refused``, the
  words as its reason and the code as its ``cause``, the item field a page chooses its way forward by) through
  `package_transfer.record_refusal`, which a parent gone meanwhile leaves unsaid; a page reads it
  (`package_panel.refusal`) and never searches the words. Files outside the lane, each a minimal change:
  `src/evaluation/package_transfer.py`, `scripts/export_package.py`, `scripts/import_package.py`.
- **2026-12-02, lane P5-0 (E.3, E.11, I.5, I.6.6): the shared renderers and styles.** `renderers.stage_list_html`
  is the data jobs' one stage list (`build_form.stages_html` calls it; its classes `shep-ds-stages` and
  `shep-ds-wait` kept, their CSS moved unscoped into `style.SHELL_CSS`), and `progress_bar_html` their one bar
  (moved from the Sources view's `_bar`, its class `shep-ds-prog` kept, its CSS likewise). `run_words_html` keeps a
  run's date and time one unit; `measured_html` is the one builder of where a result was measured
  (`MEASURED_ELSEWHERE`, `WHERE_UNVERIFIED`, as a line or a row's value, from `record_states.record_measured` or a
  row's ``measured``; anything not read is "cannot be verified", never "here"); `RecordedTests` gains `imported`
  and `where_unknown`, said by `recorded_tests_text`; `acquired_words` reads a package's source file "From a
  package" (`FROM_A_PACKAGE`, E.11); `marked_line` takes `rows` (its "Details ›") and `words_html`, and
  `job_state_html` `words_html`, so a sentence keeps a package's name in its own pieces. `style.SHELL_CSS` gains
  the grey generation (`.shep-fam-gone`: dotted, the only dotted border, 6.95:1 and its text 8.45:1 on its ground),
  the roomy cell drawing no `<wbr>`, `.shep-measured` and the package pieces (`.shep-pk*`); the page-specific rules
  the mockups' `mockup.css` proposes (Datasets' footers by id, the unmark keyed on `data-pkg`, Models' foot grid and
  aside) stay with their pages' `PAGE_CSS`.
- **2026-12-02, lane P5-0: the checks as run.** `tests/unit/test_webui_package_panel.py`: 63 tests, one for each rule
  (escaping and redaction included), with a browser check of the shared styles under the browser slot. 45 broken
  variants, each applied in place, its test run and the file restored: 44 caught, 1 equivalent (the grey
  generation's rule without its `:hover` selector: it follows `.shep-fam-node:hover` in `style.SHELL_CSS` at the same
  specificity, so it holds the dotted look under the pointer either way; the static test pins the selector). Related
  test files once (`test_webui_renderers.py`, `test_webui_sources.py`, `test_webui_datasets.py`,
  `test_webui_help.py`, `test_webui_style.py`, `test_webui_button_contrast.py`, `test_webui_model_list.py`,
  `test_webui_data_locations.py`, `test_job_progress.py` with the new file): 489 passed and 1 failed under load
  (`test_in_a_browser_search_clear_and_paste_in_a_select_build_what_it_shows`, run beside the variants; it passes
  alone); `test_package_export.py`, `test_package_import.py`, `test_job_slots.py`: 197 passed;
  `test_webui_shell.py` (the six topics registered once): 165 passed. `lint-imports`: 5 kept, 0 broken.
- **2026-12-02, lane P5-D (F.1, F.2): the Datasets package panel in a module of its own.**
  `src/webui/components/datasets_packages.py` holds the panel (`create_package_panel(ctx, PackageHost)` returning
  `PackageView`), its builders, `settle` (F.1's `opening_place` is `settle(..., opening=True)`; a build that ended
  later than an unfinished package job keeps the place, `build_job`), `draw`, the handlers, the tick's package watch
  and its `PAGE_CSS` (appended to `datasets_page.PAGE_CSS`); `datasets_page.py` wires it to the shared `place`, the
  footers, the details and the selection. The two forms are two field groups in one panel, so E.2's Workspace name
  is `#shep-ds-pkg-target` (E.5's Package name keeps `#shep-ds-pkg-name`), the boxes `#shep-ds-pkg-results` and
  `#shep-ds-pkg-sources`. The package table is written in the openers' own answer, not by a later step, so no
  layout pass runs on a half-drawn place. `build_form.settle` leaves the package places as they are
  (`PACKAGE_PLACES`) and `draw` shows the build's panel for `place in (FORM, JOB)`, as F.2 says.
- **2026-12-02, lane P5-D (F.2, F.4): the package watch composed onto the page's one poll.** F.2's `Watch`
  generalisation of `sources_view.data_job_poll` is not built (this lane touches `sources_view.py` only for the
  acquired words). `datasets_packages.watch_poll(base)` wraps `sv.data_job_poll({...})`: still one listener and one
  request a tick; on Workspaces only, and only while the data slot is held or the last tick saw a job busy, it reads
  `package_panel.read_job` and hands a change (`sv.signature`) to the panel's one redraw. The tick takes 5 inputs and
  6 outputs; `test_webui_datasets.py`'s pin finds `_poll` in the package module.
- **2026-12-02, lane P5-D (E.1, E.4): the openers' lines.** Causes both list buttons share are New workspace…'s line,
  naming both (`build_form.new_state`: D8 and the workspaces folder with `control="shep-ds-new shep-ds-import"`; the
  slot line `build_form.slot_line`, whose "Show it ›" also opens a package job, `data-act="show-package"`). Import
  package…'s own line says only the transfer folder unset or refused (`transfer_notice`; one not there now dims
  nothing). In the details footer, Use's note names Export… too for the causes they share (`control="shep-ds-use
  shep-ds-export"`); Export…'s own line says only its own causes. A footer note with nothing to say takes no row
  (`style.SAYS_NOTHING`).
- **2026-12-02, lane P5-D (E.3, I.12 item 10): Imported (UTC).** The time alone while the import's own outcome leads
  the details (this tab's import, whose lead names the package); selected later, with no lead, the row reads
  "2026-12-01 07:52, from demo-20261201" (E.3's words), so the package is said once either way. `fresh` is
  `{"name", "line", "imported"}` (`datasets_page.fresh_line`).
- **2026-12-02, lane P5-D (E.8): a read-only viewer's ended job.** It shows the lead and its Details from the record
  and no refilled form (no form opens for a request D8 refuses); Close stays.
- **2026-12-02, lane P5-D (E.9): no scroll on opening when stacked.** `build_form.SHOW_JS` is the "Show it ›" act,
  not a scroll, and the Datasets page has no row-to-detail scroll: stacked, the page scrolls as a whole and a form or
  a job opens under the list, as the build's form does. Not built; the walk holds the primary and Cancel in the
  window side by side only.
- **2026-12-02, lane P5-D (I.12 item 33): `renderers.run_words_html`'s fact after its separator.** At the display
  floor the best-weights line and a model's row broke "disease · GATv2" / "2026-11-29 09:10" (the walk's
  `chain-break`) and then ended a line with " · " (`sep-end`). The fact after the separator is now one unit
  (`shep-nowrap`) and the separator the shared `SEP`, which the layout pass does not draw at a line's end. Files
  outside the lane, each a minimal change: `src/webui/components/renderers.py`, P5-0's pin in
  `tests/unit/test_webui_package_panel.py`.
- **2026-12-02, lane P5-D: not changed.** `sources_view.py` (E.11's "From a package" is P5-0's
  `renderers.acquired_words`) and `data_locations.py` (E.11's Transfer folder row was built before this lane). The
  walk's "each fingerprint once" leaves out the states where the selected workspace's details hold the place (its
  fingerprint in its row and its details, as before this lane).
- **2026-12-02, lane P5-D: the checks as run.** `tests/unit/test_webui_datasets_packages.py`: 25 tests of what
  renders and of the handlers (escaping, D8 first on every handler, the form submitted by listed names, the tick's
  watch), and two browser tests under the browser slot: the walk of every state (19 an operator reaches, from the
  openers to an import's and an export's ends, 5 a read-only viewer reaches; `walk_ui`, `ui_problems`,
  `layout_problems`, `repeat_problems`) and an operator's whole round on the real page (import, its end handed over by
  the tick, Show it in Models ›, export, its end, Close). 47 broken variants, each applied in place, its test run and
  the file restored: all caught, after four the first pass missed were answered (one variant written wrong; three weak
  tests strengthened, one of which hid a fault: a taken suggested name read the empty field's words, not C.2's). The
  walk found and the lane fixed: the run words' separator ending a line at the display floor (above), the list's
  `aria-current` kept beside an export job (the place moved by Export package before the redraw read it: the panel's
  record now keeps the mark drawn, `Drawn.marked`). Related test files once (`test_webui_datasets.py`,
  `test_webui_package_panel.py`, `test_answers_hold_plain_data.py`, `test_webui_renderers.py`, `test_webui_sources.py`,
  `test_webui_help.py`, `test_operator_access.py`, `test_server_lists.py`, `test_training_page.py`,
  `test_evaluation_import.py`, `test_webui_style.py`, `test_webui_button_contrast.py`,
  `tests/integration/test_workspace_build_job.py` with the new file): 857 passed and 3 failed on pins this lane moves
  (the poll's 6 outputs; the box's help titled by its label; the help walk's checkbox set, which leaves out the box
  drawn only in the import form), all passing after; `test_webui_shell.py`: 165 passed. `lint-imports`: 5 kept, 0
  broken. Screenshots: 49, every state at 1850 x 960 and 1280 x 720, the import preview also at 960 x 1080.
- **2026-12-02, lane P5-M (F.1, F.2, E.7): the export's module, host and aside as built.** F.1's
  `create_model_export` is `src/webui/components/model_export.py`, with `ModelExportHost(handle, button, note,
  parts)` and `ModelExportView(panel, seen, handoff, redraw)`: the host carries the aside's components, which
  `model_export.build_aside` makes as the shared list's ``aside`` builder; it has no ``access``, since Models reads
  D8 per request (`operator_access`) in every handler, as its other handlers do. `model_list.create_model_list`
  gains `aside` and `also_described`; the aside column is the list's own `<elem_id>-aside`
  (`#shep-models-research-aside`, E.7's `#shep-mp-export-panel` being a page id in a shared module), and
  `ModelList.aside` and `aside_extra` stand last in the class (its construction is positional).
  `also_described` reaches only Load's D8 line (`load_reason_html(also=)`, `list_drawing(also=)`): "No usable GPU
  here" is Load's cause alone, and "Choose a model in the list first." stays Load's line, under both buttons.
  The two Models boxes' ⓘ beside their labels are the shared texts attached by element id
  (`ctx.help.field(ANCESTORS_ID, *package_panel.TOPIC_HELP[...])`): no text of the page's own.
- **2026-12-02, lane P5-M (E.6, E.7, A08): the aside's place and its job.** `model_export.settle`: none for a
  request D8 refuses; a running export on an opening (the page shown or a workspace chosen: the list's change)
  and while shown; one that ended, while shown until Close, and on an opening only when this tab started it; the
  form while open, closed when another model is chosen. **Close stays while an export runs** (navigation only: the
  job goes on, and "Show it ›" beside the dimmed button brings it back), where E.6 lists Cancel export alone.
  Done's size is the package as the transfer folder lists it (`list_packages`), its own-disk sentence from
  `packages.folder_facts` of the job's folder. The foot's own causes (`foot_state`) are read without a plan: the
  item's record and dataset, a run the runner writes (`writing_run_dirs`, by workspace, layout and run name), the
  transfer folder's notice and the data slot; the form's are the service's one check (`check_export`) on the one
  plan (`plan_for`, read again only for another model or results the plan did not read).
- **2026-12-02, lane P5-M (I.4, I.6.4, I.12 items 32 and 33): the grey lineage as drawn.** `family_views` passes
  each row's ``lineage``; `models_page.family_view` adds ``recorded`` bounds with it; `model_list.grey_node_html`
  draws a generation, nested by `root_html`, farthest outermost, each in the graph's ``data-shape``. Two drawing
  choices the walk asked for: a node's architecture and start time are one unit (the chain-break rule parted
  "GATv2" from "2026-11-30 14:20" in a deep node), and the Parent row's run words are "disease ·" then its
  architecture and time as one unit after the shared separator (`models_page._run_unit_html`, not
  `renderers.run_words_html`, whose unit is the time alone), its "Details ›" on a line of its own under the state
  and each Earlier run's 12 hex on a line under it, as the mockups' G2 draws them: the rule counts the words after
  " · " up to the next separator as one fact. The review Q5-R4 regression is closed: the graph, the Parent row
  and the Family row say the recorded parent ("○ Not on this server") where Q5 said nothing.
- **2026-12-02, lane P5-M (I.5): where a result was measured, on each surface.** Models › Results' State cell and
  each record's block (`models_page.measured_of_view`: the route's ``where_measured`` for the read-only view, else
  `record_states.record_measured` of the record's run) by `renderers.measured_html`; Compare's **Measured** field
  is that builder's row words, drawn as built (`results_segment._DRAWN`); the Test page's **Measured** row after
  Version (none when here) from the run listing's ``measured`` (`read_reports`); `model_list.recorded_tests`
  counts ``imported`` and ``where_unknown`` (the Diagnosis card reads them through `recorded_tests_for`); Usage
  history draws an ``imported`` entry. A row or record whose place was not read reads "cannot be verified", never
  here, so `test_webui_model_list.py`'s `test_contested_and_unchecked_are_counted_apart_from_the_report_store`
  (its stand-in scan lists no run) gains ", where N were measured cannot be verified" in its three pins (outside
  the lane's new tests, nothing else in it changed).
- **2026-12-02, lane P5-M: what the checks changed, and the checks as run.** A results row says where it was
  measured in two fields (``measured``, the word, and ``imported``, apart: `results._result`), so the State cell and
  Compare build the one builder's shape from both (`results_segment.measured_of_row`): the cell had read
  ``measured`` as that shape, and every row said "cannot be verified" (`renderers.measured_html`'s docstring now
  names both fields, a docstring change to a P5-0 piece). The two Models boxes' ⓘ are field help titled by the
  boxes' labels ("Include the runs it was trained from", "Include its test results and test data") with the shared
  topics' texts, since a field's help is titled as its field is labelled (`test_webui_help.py`); that file's
  checkbox order walk leaves the two boxes out, drawn only in the export aside (as it leaves out Branch's Mixed
  precision), and the lane's walk checks each box before its ⓘ there. Every export handler asks D8 first, the
  navigation ones (Close, Show it ›, Cancel's own dimming, another model chosen) and the slow tick too, which reads
  nothing for a request D8 refuses; the handlers are named `_export_*` (`test_webui_models_page.py` finds a page's
  handler by its name, and Models has an `_open` of its own). An ended export's form is refilled once, also when
  this tab watched it run (`draw`'s ``drawn["ended"]``). A tree node's architecture and time stay one unit, the date
  and time their own unbroken word inside it. `test_webui_models_page.py`'s two pins follow the foot's two buttons
  (its grid areas; the one D8 phrase's `data-for` naming Load, then Export, which the shell reads id by id).
  `package_panel.transfer_row` draws the folder's names and free space as a line of their own (a `div`), so a ▲ or
  ✕ line under them is another fact (the walk's chain-break rule; lane P5-M's commit 891ef54).
  `tests/unit/test_webui_models_export.py`: 37 tests, one for each rule (escaping included; the service's own rows
  for the measured marks), one of them a browser walk of the nine states (`tests/fixtures/models_states.py`) and a
  read-only viewer's Models at 1850 × 960 and 1280 × 720 (and 960 × 1080 for the aside and the grey tree), the
  shared walk's layout, UI and repeat rules on each, the grey generations no tab stop, each export box before its
  ⓘ. 51 broken variants, each applied in a copy of the worktree, its tests run: 50 caught, 1 equivalent (the grey
  node's task words unescaped: `package_panel.task_words` returns fixed words only). Related test files once
  (`test_webui_models_export.py`, `test_webui_models_page.py`, `test_webui_model_list.py`, `test_webui_test_page.py`,
  `test_models_results_segment.py`, `test_diagnosis_card.py`, `test_diagnosis_panel.py`, `test_webui_package_panel.py`,
  `test_webui_help.py`, `test_webui_renderers.py`, `test_record_states_measured.py`,
  `test_loaded_model_evaluations_api.py`, `test_server_lists.py`): 1200 passed and 3 failed (the walk's Results
  state, which found no measured mark, and the two help tests above), each fixed as above and its file run again
  (`test_webui_models_export.py`, `test_webui_help.py`, `test_webui_models_page.py`: 207 passed;
  `test_models_results_segment.py`, `test_webui_renderers.py`: 123 passed); `test_webui_shell.py`'s all-pages walks
  (`-k "every_page_at_every_size or one_layout_decision or fingerprint_is_said_once"`, the Models foot's two
  buttons among them): 5 passed. `lint-imports`: 5 kept, 0 broken. Findings older than the lane, which the walk
  meets only because this world keeps results, are filtered by name in the walk test and left open: Recorded
  results' mode note is a help text drawn on the page, the selected model's 12 hex is said again inside the run ids
  a record and the Results table name, and the Results table's wrap, its result names breaking after " · " and its
  row heights.
- **2026-12-02, lane P5-fix (E.6, the job's footer and its end; reviews UX-12, UX-13).** The running job's footer is
  one builder on both pages (`package_panel.job_foot`): **Cancel export** / **Cancel import**, dimmed while a cancel
  is under way (D10), with **Close** beside it on Datasets as on Models (navigation only: the job goes on, the
  openers' "Show it ›" brings it back), and Cancel's note a row of its own under the buttons (`shep-pk-jobnote`), or
  D8's phrase keyed to Cancel. E.6 lists Cancel export alone; Close beside it is one line to drop if the owner says
  so. The finished export's lead is one sentence with its size, "● Exported at 07:44 UTC as demo-20261201 (674 MB,
  checked).", then what is left as numbered steps (1. `EJECT`, 2. "On the other server: Datasets › Import package…",
  `NEXT_SERVER_STEP`); on the server's own disk one sentence stays, "It is on this server's own disk. Then, on the
  other server: Datasets › Import package…". The size is the package list's, read for the operator only and only
  while the transfer folder is usable (`package_panel.done_facts(listed=)`): a read-only viewer's redraw reads no
  package list (E.8, review P5-R2) and reads "(checked)".
- **2026-12-02, lane P5-fix (E.3, E.6, E.7; reviews UX-7, P5-R3): one record of what Close put away, shared by both
  pages.** Close records the job and the phase it showed (`package_panel.shown_key`: `<job>:running` or
  `<job>:ended`) in one `PageContext.package_closed`, which Datasets and Models both read
  (`package_panel.dismissed`): a run closed on either page stays put away on both while it runs, its end is shown
  once when it ends (E.6: "The outcome stays until Close"), and that end closed stays closed. A bare job id no longer
  closes a job's later phase; the published import that gives way (E.3) records its end itself.
- **2026-12-02, lane P5-fix (E.3, I.6; reviews UX-2, UX-8): "Show it in Models ›" hands its model over, and the focus
  follows.** The published import hands the workspace it went into and the first run it added (the record's
  ``run:<layout>/<run>`` items whose level is ``added``, `package_panel.added_runs`, `datasets_packages.models_pick`)
  through `PageContext.models_pick`; Models' opening reads that workspace, selects the run's latest save as a Run →
  Checkpoint choice does (`model_list.run_choice`, its search cleared, its run unfolded, committed through the list's
  clock as a pick) and focuses its row (`models_page.HANDED_JS`, through a hidden `gr.JSON`: a `gr.State` never
  reaches the page). An import that added no model hands nothing, and Models opens as before. The focus stays on what
  was acted on in the import form (a row chosen with Enter or a click, Look again, Choose another:
  `datasets_packages.ACTS_JS` waits for the redraw), and Close gives it back to the opener the panel's header names
  (`data-opener`), else the openers' "Show it ›", else the list's selected row (Datasets'
  `CLOSE_FROM_JS`/`CLOSE_TO_JS`); Models' Close to Export with its workspace…, else its "Show it ›", else Load. A
  reader who moved the focus meanwhile keeps it.
- **2026-12-02, lane P5-fix (E.1, E.2; reviews UX-3, UX-4).** The empty list's next step names both openers: "Next,
  build one with New workspace…, or bring one from another server with Import package…" (`datasets_page.BUILD_NEXT`),
  and gives way while a data job holds the slot (the slot's line, now marked `shep-slot-line` by
  `build_form.slot_line`, says why both openers are dimmed; the page's style hides the step by that mark). The import
  form's header names the folder it read by the drive's and the folder's names, never a path (PKM-07's default,
  `package_panel.import_side`, through `folder_names`): "Drive STICK, folder shepherd"; the folder's own name from
  its setting where it cannot be read (a drive unplugged); "from the transfer folder" only with neither.
- **2026-12-02, lane P5-fix (E.11, I.6; review UX-5): a source file this server does not keep.** A workspace's Source
  files row whose file the source store does not list reads "○ Not kept here" (`renderers.NOT_KEPT_HERE`,
  `source_row_html(kept=)`), only where the store was read; under the group, for a workspace a package brought, the
  one way to keep them: "Import its workspace package with the source files to keep them here."
  (`datasets_page.SOURCES_NOT_KEPT_NEXT`). The annotation file's version stays "Unknown": the build record declares
  no annotation release, and a package without its sources carries none.
- **2026-12-02, lane P5-fix (I.5, I.6; reviews UX-6, UX-9, UX-10, UX-11).** Where a result was measured is said in
  Models › Results' Result cell, under the result's name (`results_segment._result_cell`), never in the State cell,
  where the wrap cut it (amends lane P5-M's I.5 entry above). Export with its workspace…'s short phrase sits beside
  it on the buttons' row (the foot's ``xbeside`` area, R-WHY), a longer line under Load's reason from Export's edge;
  Load's "Operator controls only" stays where L7 put it. One earlier run reads "1 earlier run is not in it: it cannot
  be trained from here." The Family row of a model whose recorded root is its parent says the relation the Parent row
  already says, "its parent's run (the family's root)" (`models_page.PARENT_FAMILY`), never the root's name again.
- **2026-12-02, lane P5-fix (E.2, E.5, E.7; review UX-1): one gap between a package form's groups.** Each group (a
  box with its lines, the size and transfer rows, the name, the rest) is 16 px from the one above
  (`--shep-gap-between`), 8 px inside, by one rule in `style.py` for `.shep-pk-form` on both pages (`shep-pk-group`
  marks a group that is no box); the dead per-page margins are gone.
- **2026-12-02, lane P5-fix (A.6, C.3; review UX-14): a copied file keeps its time.** `package_format.copy_member`
  sets the copy's access and modification times to its source's once it is published (export and import alike), so
  the checkpoint list's newest-first order after an import is the source server's. A file system that rounds times
  (FAT, 2 s) may tie two saves; one that cannot set them leaves the copy's own.
- **2026-12-02, lane P5-fix (C.2, E.2, E.4; reviews P5-R1, P5-R2, P5-R4).** Look again on an ended import reads the
  folder for the recorded package and only that one (`read_import(keep=True)`): another package the folder holds is
  never previewed, drawn or submitted; the recorded one not listed reads `NOT_LISTED_NOW`, listed but not complete
  "The package is not complete now." (`NOT_COMPLETE_NOW`) with its state's lead. The refill read asks D8 first (D1).
  The transfer folder's opener rule is one, `package_panel.transfer_notice` (moved from `datasets_packages`): unset
  or not usable dims both pages' openers; a drive only unplugged dims neither (the form says it, with Look again), on
  Models too.
- **2026-12-02, lane P5-fix: the checks as run.** New and changed tests: `test_webui_datasets_packages.py` (the
  refilled import and its stray preview, a read-only redraw that reads nothing, the dimmed boxes and Close, the empty
  list both ways, the import header, a source not kept here, the published import's hand-over, the job footer and the
  done steps; its browser walk measures each form's group gaps at 15.5–24.5 px), `test_webui_models_export.py` (the
  Result cell, the unplugged drive, the dimmed boxes and the plan read again, another model closing the form, a
  closed run held, the shared close record's wiring, the hand-over, the Family relation; a browser test of the focus
  after a row chosen with Enter among two packages, after the hand-over and after Close on both pages; the walk's new
  newest-first Results state, whose list's own Fingerprint column names the selected save, filtered as the older
  repeats are), `test_webui_package_panel.py` (seven builders), `test_package_format.py` (a copy keeps its times),
  `test_webui_models_page.py` (the foot's grid pin), `test_models_results_segment.py` (the Result cell's pins: a
  name's parts, then where it was measured), `test_webui_datasets.py` (a file the store does not keep reads "Not kept
  here"). Models' opening takes the hand-over after the list's clock (`_open(..., request, clock=None,
  handed=None)`), so the callers that pass the clock by position keep working. 51 broken variants, each applied in a
  copy of the worktree and its tests run (46 by the unit tests, 5 by the browser tests: the act's focus, Close's
  focus on each page, the handed row's focus, the one group-gap rule): 49 caught at first; the 2 missed were tests
  too weak, strengthened and run again, then caught: the hand-over's workspace (the test's root listed one workspace,
  so the select's fell back to it; it now lists two) and the focus after a row chosen (one package listed was chosen
  for the reader, so Enter drew nothing new; two are listed now). Related test files once (31 files: the three
  package files, `test_webui_datasets.py`, `test_webui_models_page.py`, `test_models_results_segment.py`,
  `test_webui_model_list.py`, `test_webui_renderers.py`, `test_webui_sources.py`, `test_webui_help.py`,
  `test_webui_style.py`, `test_package_format.py`, `test_package_export.py`, `test_package_import.py`,
  `tests/integration/test_package_round_trip.py`, `test_answers_hold_plain_data.py`, `test_operator_access.py`,
  `test_webui_test_page.py`, the three `test_diagnosis_*` files, `test_evaluation_import.py`,
  `test_package_results.py`, `test_provenance_pins.py`, `test_webui.py`, `test_webui_start_selection.py`,
  `test_webui_finetune_page.py` and the four Training page files; two workers): 2262 passed and 8 failed: 4 Models
  opening callers that pass the clock by position (the hand-over then sat before it; moved after it), the 2 Results
  segment and 1 Datasets pins above, and `test_webui_datasets.py`'s browser search test, which read a select's
  options twice under two workers and passed alone (the build form, not changed here). Run again:
  `test_webui_models_page.py`, `test_models_results_segment.py` and `test_webui_models_export.py` without its walk:
  207 passed; the two Datasets tests: 2 passed. `test_webui_shell.py`'s walks (`-k "every_datasets_state or
  every_page_at_every_size or fingerprint_is_said_once or one_layout_decision"`): 22 passed. `lint-imports`: 5 kept,
  0 broken. Where a result was measured elsewhere, the Result column is as wide as "Measured on another server" (kept
  whole, I.12 item 13), wider than a name's longest part; the Results table's sideways scroll in its wrap is older
  (lane P5-M's open point).
- **2026-12-02, lane P5-fix2 (E.3, E.6, E.7; review RC-N1, the rest of UX-7): what Close put away is kept per job.**
  `PageContext.package_closed` stays the one record both pages read, now each job's id to the `shown_key` closed
  (`package_panel.closing` writes it, `dismissed` reads it), where it held one key. Datasets settles the latest package
  job of either kind and Models the latest export, so one key let a Close on one page, or the import Datasets published
  (which records its end), bring back an end the reader had closed on the other: an export closed on Models came back
  in the aside at the next pick, a failed import closed on Datasets came back after a Close on Models. A later phase of
  a job replaces that job's entry only (a run closed still shows its end once); the record grows by one entry per job
  closed in the tab. Amends lane P5-fix's "one record" entry above.
- **2026-12-02, lane P5-fix2 (E.7; review RC-N2, older than lane P5-fix): an export that ends between two ticks reaches
  the aside.** Every drawing of Models' aside writes the slow poll's last sight (`sources_view.signature` of the export
  and the data slot it drew), as Datasets' redraw does; the sight was the tick's alone, so an export the start drew
  running that ended before the first tick (the slot free at both ticks) was never handed over, and the aside stayed on
  "Exporting …" with Cancel export enabled until a pick.
- **2026-12-02, lane P5-fix2 (E.6, I.12 item 26; reviews RC-N3, RC-N4, RC-N5).** The finished export's lead keeps a
  number with its unit: its time ("07:44 UTC") and its size ("(2.9 MB, checked).") are each one piece
  (`renderers.bound_html`), on both pages; the Models aside read "(2.9" / "MB, checked).". The refilled import (Import
  again) says why it cannot be pressed once, beside it, whatever the cause: the recorded package not listed, not
  complete, or its preview refused (the service's words, ○); the ✕ line of a refused preview in the lead is the import
  form's only (it said the refusal twice, with two marks). `read_import(keep=True)` chooses the recorded package only,
  and none when the record names none: it fell back to the folder's only complete package and previewed it for a form
  that cannot submit it (against lane P5-fix's "another package the folder holds is never previewed").
- **2026-12-02, lane P5-fix2: the checks as run.** New and changed tests: `test_webui_package_panel.py` (the record per
  job; the done lead's time and size each one piece), `test_webui_models_export.py` (the recheck's two cross-page
  sequences through both pages' handlers; an export that ends at once, its end handed over at the next tick; the
  settle and Close records; the hand-over's run unfolded and a hand-over of another workspace picking nothing, the
  recheck's X14 and X13), `test_webui_datasets_packages.py` (settle with the records; Close and the publish keeping
  another job's entry; a refused preview said once, after Look again too; a kept read choosing none, the recheck's X1).
  Against 7371733's source, 11 of the 12 fail; the hand-over test passes, as it pins guards that were there. 16 broken
  variants, each in a scratch copy with its files' unit tests run: all 16 caught (the one-slot record, any phase
  dismissing, words that are no job's display recorded, each writer dropping the record on each page, the drawing
  writing no sight or the slot free, the size and the time unbound, the refusal twice and never, the old keep guard
  and keep ignored, X13 and X14). In the app, at 1850x960 and 1280x720 (after-shots in the lanes' `PK/p5fix2/shots`):
  an export that ends 1.5 s after its start reaches "Exported at …" in the aside (at 7371733 the same walk waited 30 s
  on "Exporting …"); an export closed on Models, an import published on Datasets, another model picked: the aside stays
  closed (at 7371733 it came back over the details); the time and the size each one line box; the refusal once, beside
  Import again. Related test files once (the three package files, `test_webui_models_page.py`,
  `test_webui_datasets.py`, `test_webui_sources.py`, `test_answers_hold_plain_data.py`; two workers, the browser cases
  under the lanes' slot): 399 passed, 1 failed, `test_webui_datasets.py`'s browser search test, which fails alone at
  7371733 too (the build form's select, not changed here). `lint-imports`: 5 kept, 0 broken. `ruff` on the changed
  files: one new finding, UP006 for `closing`'s `Dict`, written as the module writes every type.
- **2026-12-02, the integration's fixes (E.7; its full suite's FS-1): Export's line in Models' foot is a row of the shared
  kind.** Export with its workspace… and its line are one `shep-beside` row in the foot grid's `export` area
  (`model_export.ROW_ID`; the grid is `"detail detail" "load export" "reason reason" "note note"`): the line stands beside
  Export while that row holds it on one line, else on a line of its own under Export, from Export's edge, as Datasets'
  footers draw theirs; Load keeps the row's first line. A longer line of Export's goes by the same rule, so it is drawn
  under Export, above Load's reason (amends lane P5-fix's "a longer line under Load's reason, from Export's edge"). The
  P5-fix grid's cell beside the buttons (`xbeside`) could not move the phrase under them: with no transfer folder set,
  "Needs a transfer folder" ran 56 to 76 px past the page's right edge at 1550, 1366 and 1280 wide
  (`test_webui_shell.py`'s configured walk failed at 1280 x 720 since `7371733`). *Superseded by "the review of the
  integration's fixes" below: drawn under Export, a line of Export's pushed Load's reason away from Load, and the row
  was 12 px wider than its cell.*
- **2026-12-02, the integration's fixes (E.2; its two-server run's F5): the source files' bytes are said where they go.**
  The import preview's Source files row says the bytes it adds and where: "4 to add: 6.3 kB in the source files folder"
  (`ImportPreview.sources_bytes`, the sources to add, never those kept here), as the results box says its bytes in the
  registry; To copy stays the workspaces' disk and its free space. A dataset package of 77.1 kB with 4 sources read
  "To copy 70.8 kB" and no size for the 6.3 kB of sources.
- **2026-12-02, the integration's fixes: the checks as run.** The regression tests: `test_webui_models_export.py`'s package
  walk gains the state `no_transfer` (`models_states`, Export dimmed by its phrase), where at 1280 x 720 the phrase is
  under Export from its edge and nothing scrolls sideways, beside it at 1850 x 960 (with HEAD's foot: "sideways-scroll …
  76 px … (first: \"Needs a transfer folder\")"); the foot's style-sheet and structure test; `test_packages_service.py`
  and `test_webui_datasets_packages.py` for the sources' bytes (4 fail with the bytes not counted or not said). Test
  only: every unit test now puts the process's SIGINT handler back (`tests/unit/conftest.py`; FS-2: an import with a
  progress in process left `hold_cancel`'s handler, and `test_probe_m5_acceptance` failed after it in the suite's order;
  the module's own `sigint_kept` fixture retired); the datasets search test reads the select's options once they are
  drawn for the text typed (FS-3: Gradio 6.30's Dropdown filters after `await tick()`, a task after the last key, not
  a frame: Svelte's async tick resolves at the earlier of the next animation frame and a 0 ms timeout; with frames
  slowed to 400 ms while typing, the old read failed 3 of 3 and the new one passed 3 of 3, *corrected after the
  review's N2: its own reproduction slowed both callbacks, and the old read failed 2 of 2, the new one passed 2 of 2*).
  Each broken variant caught. From the
  real launcher (an archive of the working tree, CPU): Models with no transfer folder, 0 px sideways at 1850 x 960 and
  1280 x 720; Import package… with a workspace package of 4 sources: "Source files 4 to add: 6.3 kB in the source files
  folder", "To copy 70.9 kB · 9.5 GB free here". The affected test files once: the five WebUI files (`test_webui_shell.py`,
  whose configured walk failed, among them) 447 passed; `test_package_import.py`, `test_probe_m5_acceptance.py` after it
  and `test_packages_service.py` 261 passed; `lint-imports` 5 kept, 0 broken.
- **2026-12-02, the review of the integration's fixes (E.7; its R1 to R4): Export's line never stands between Load and
  Load's reason.** The foot is E.7's grid again, lane P5-fix's (`"detail detail detail" "load export xbeside" "reason
  reason reason" ". xreason xreason" "note note note"`): Export's phrase beside it on the buttons' row while that row
  holds it on one line, else, as a longer line of Export's always is, under Load's reason, from Export's edge; Load's
  reason starts right under Load in every state. Export's note is a cell of the shared measure of words beside a
  control (`shell.py`'s `besides`, ``shep-beside-cell``): a cell whose words stand beside its controls on two lines or
  more, or run past it (a phrase never wraps), is marked `data-shep-own-line`, measured with the mark off, and the
  page's grid places the marked cell (only `#shep-mp-export-note:has(.shep-why-line):not([data-shep-own-line])` is
  `xbeside`); a row wraps such words itself, so a row's are measured as before. The FS-1 row (`model_export.ROW_ID`) is
  retired. Why: under Export, a line of Export's pushed Load's reason away from Load, 30 px for the phrase and 50 px
  for "Its run is being trained now. Export it once training ends." on two lines at 1550, 1366 and 1280 wide, where
  the walk's disabled-reason rule failed for Load (R1, R3); and the row, a `.row` as wide as its cell plus a 12 px
  margin, made the foot 12 px wider than itself in every state (R2). The Models package walk gains the state
  `live_run` (`models_states`: the last fine-tune's run trained now, `packages.LIVE_RUN`; R4) and measures the foot at
  every stop: nothing past its right edge, Load's reason starting at Load's bottom, Export's phrase beside Export at
  1850 x 960 and under Load's reason from Export's edge at 1280 x 720, its longer line there at both.
- **2026-12-02, the review of the integration's fixes (I.3.6, `hold_cancel`; its P1): an import that publishes nothing
  gives the held cancel back.** Into a workspace here, the commit holds SIGINT from its last check; it was given back
  only on an error, so when every run met a run of its name at the publish (``not_added``) and no test result could
  be added, the child kept SIGINT held to its end and a cancel in that moment ended as published. Now, with nothing
  published and no test result to commit (none of their models here), the hold is given back and a held SIGINT is a
  cancel, as `hold_cancel` says; the results' commit after ``published`` stays under the hold.
- **2026-12-02, the review of the integration's fixes: the checks as run.** The regression tests: the Models package walk
  (`test_every_models_package_state_has_no_layout_finding`, with `live_run` and the foot's measures) fails at `bc646f1`
  ("1280x720 models M0_live_run: disabled-reason: #shep-models-research-load …"; its foot measured there: 12 px past
  its edge at every stop, Load's reason 29.8 px under Load with the phrase and 49.6 px with the longer line at 1280 x
  720) and passes now; its broken variants (the phrase kept in `xbeside` whatever its room, and the cell's run-past
  measure taken out of `besides`) each fail on "sideways-scroll … 76 px … (first: \"Needs a transfer folder\")" at
  1280 x 720. The foot's style-sheet and structure test pins E.7's grid and the cell, the shell's test the cell's
  measure. `test_package_import.py::test_a_commit_that_publishes_nothing_gives_the_held_cancel_back` fails at `bc646f1`
  (the handler left as `hold_cancel`'s `note`) and with the hold given back only where test results are carried, and
  passes now. The search test (N1): without its clearing key it fails now (the cleared read one option); `bc646f1`'s
  read failed that variant too in the one run made, so the race N1 describes was not shown here, and the new read
  rules it out by its order. The affected test files once: `test_webui_shell.py`, `test_webui_models_export.py`,
  `test_webui_models_page.py` and `test_webui_datasets.py` (the browser cases under the lanes' slot) 412 passed;
  `test_package_import.py` 120 passed; the docs tests 137 passed; `lint-imports` 5 kept, 0 broken; `ruff` on the changed
  files: no new finding.
- **2026-12-06, the review of `aadf4a8` (E.7; Codex's PK-R1): every answer that draws Models' export aside is tied to
  the selection it was computed for, and Export package starts only the model the form shows and the page has
  selected.** A redraw held where it read the plan's test results (the results box ticked), with another model chosen
  meanwhile and its form closed, came back and drew the previous model's form again, and Export package submitted that
  model (Codex's `export-race.json`: `disease` selected, `disease-tuned` submitted). The rule is the list's own (G07,
  `model_list.ListClock`): the aside's redraw, its opening redraw and Export with its workspace…'s opening judge their
  answer by the list's clock once their reads are done (`ListClock.still_selected`: the listing's generation and the
  selection committed last); an answer for a selection no longer committed writes nothing, and the later selection's
  own drawing draws the aside. Every drawing writes the model it shows to a hidden part the page holds
  (`model_export.SHOWN_ID`), and Export package's request carries it: the start goes only when that is the model the
  aside drew and the selection the clock has committed, in the listing's workspace; otherwise nothing is started and
  "Nothing was started: this form is not for the model selected now. Close it, then export the selected model."
  (`NOT_THE_SELECTED`) stands under the buttons. Export again, an ended export's form refilled from its record, is
  judged alike: its model must be the one selected. The clock's stated limit stands (`ListClock`): a commit landing
  between a drawing's check and Gradio writing its outputs can still cross it, and Export package's own check covers
  that moment. (*Superseded in part the same day by the review of `ce5406a`, below: a drawing is judged by the clock's
  mark, Export again by its own job, and the refusal reads `FORM_CHANGED`.*)
- **2026-12-06, the owner's D3 (I.10 Q1, I.6.1): best weights left out are named by their file and their run, with what
  that costs on the other server.** Still allowed. The ▲ line under **Include the runs it was trained from** reads
  "Continuing this model will be refused there: its best weights, last.pt in disease · GATv2 2026-11-29 09:10, stay
  here. It is never continued from other weights. Branch and Fine-tune from it use its own weights."
  (`BEST_WEIGHTS_LEFT_OUT`, `BEST_WEIGHTS_OWN`, `package_panel.best_weights_line`: the file a token, the run as every
  sentence names one, both filled in one pass). The file's name comes from the listing's one read of the record
  (`CheckpointItem.best_weights_file`, beside `best_weights_run`) through the plan (`ExportPlan.best_weights_file`).
  The receiving server, checked: Continue (resume or extend) is refused by the file its record names and that file's
  digest (`run_plan._locate_best_weights`, `train_model.plan_from_parent`), never planned from the model's own weights
  or another file; Branch (`plan_branch`, `read_branch_parent`) and Fine-tune (`read_finetune_parent`) read the
  model's own weights and never look for the best weights. Nothing falls back, so nothing there changed; a test pins
  it (below). Datasets' import line (`BEST_WEIGHTS_HERE`) still names the run alone. The Models states
  (`tests/fixtures/models_states.py`) now have the last fine-tune name its parent run's `last.pt` as its best weights,
  so the Models walk's `M3_choices` draws this line. (*Its words superseded the same day by the review of `ce5406a`,
  below: the lead closed by "Details ›", Fine-tune named for a base alone, and the import's line naming the file.*)
- **2026-12-06, the review of `aadf4a8` and the owner's D3: the checks as run.** The regression test
  `test_webui_models_export.py::test_a_late_drawing_never_reopens_the_previous_models_export_form_in_a_browser`
  (Codex's probe made a test: the plan with test results held on the server, another model chosen, then let go) fails
  at `aadf4a8` (the previous model's form open again and Export package submitting `disease-tuned`) and passes now; the
  form of the model selected then exports that model alone, the hidden part carried by a real request. Broken
  variants, each caught: the redraw's judgement taken out (the browser test: the form reopens, and Export package's own
  check refuses it in its words, nothing submitted; and the handlers' test), the opening's
  (`test_a_drawing_for_a_selection_no_longer_committed_draws_nothing`), Export package's check of the model shown and
  of the clock's selection, each apart
  (`test_export_package_starts_only_the_model_the_form_shows_and_the_page_has_selected`), and `still_selected`
  ignoring the selection (the clock's own test and both handler tests). D3:
  `test_packages_service.py::test_a_model_whose_best_weights_stay_here_is_never_continued_from_other_weights_there`
  (a real export without the run, a real import into server B, the job runner's Continue and Branch previews there)
  passes, and fails with Continue made to fall back to the model's own weights where the file is missing; the line's
  test pins its words, the file one unit, the run and the one-pass filling. The Models walk with the line drawn
  (`M3_choices`, and `X7_failed`, whose form refilled from its record leaves the runs out) found the file broken over
  two lines at 1280 x 720 ("last" / ".pt", token-break) until the file was drawn as one unit, and passes now. Before
  and after screenshots of the aside at 1850 x 960 and 1280 x 720 were taken (not committed). The related test files
  once (`test_webui_models_export.py`, `test_webui_package_panel.py`, `test_packages_service.py`,
  `test_server_lists_packages.py`, `test_webui_models_page.py` and `test_webui_model_list.py`, the browser cases under
  the lanes' slot): 393 passed and 4 failed, the Models walk (fixed as above, then passed with the line's test) and the
  three tests Codex's PK-T2 names (a day other than the fixture's adds " on 2026-12-02"; another lane's).
  `lint-imports` 5 kept, 0 broken; the docs tests 137 passed; `ruff` on the changed files: no new finding but the
  files' own `Optional` annotations.
- **2026-12-06, the review of `aadf4a8` (Codex's PK-T1; test only): the mount list a test writes reads as the kernel's.**
  `test_folder_facts_name_the_drive_and_the_folder_never_by_path` wrote its own temporary folder into a synthetic
  ``mountinfo`` as it is, so a test folder whose path held a space split its line, and `_mount_point` (which undoes the
  kernel's octal escapes, as it must) found `/`: the test failed under a path with a space and passed otherwise. Every
  path the test writes there now goes through one helper, `_mountinfo_field`, which escapes as the kernel's
  `show_mountinfo` does: a space, a tab, a newline and a backslash as a backslash and three octal digits. The product's
  reader is unchanged.
- **2026-12-06, the review of `aadf4a8` (Codex's PK-T2): the pages' today has one reader, and a test that compares a
  drawn time with a fixture's fixed stamp holds it with one shared fixture.** A job's time reads "07:44 UTC" on the day
  it ended and "07:44 UTC on 2026-12-02" on any other (`renderers.job_time`), so three tests passed only on 2026-12-02,
  the day of their fixtures' stamps. The day was read in four places (`job_time`, and Build, the package panel and the
  Sources view each judging a job that ended today); it is read in one now, `renderers.utc_today`, with
  `renderers.ended_today` the one rule of a job that ended today, which those three call. `tests/unit/conftest.py`'s
  `fixture_day` holds that reader on `FIXTURE_DAY` (2026-12-02), and every test that compares a drawn time with a fixed
  stamp asks for it: Codex's three (`test_an_exports_done_says_what_was_checked_the_eject_step_and_the_other_servers`,
  `test_an_import_failure_counts_what_it_added_once`, `test_the_job_is_drawn_in_the_aside_with_its_ends`) and two that
  passed on any day only because they compare a part of the line (`test_an_export_cancelled_or_interrupted_says_no_package_was_written`,
  `test_webui_sources.py::test_every_job_state_has_its_own_mark_and_words`). A test whose stamps are made from the
  real clock (`now_stamp`, `_today_stamp`) keeps the real day; the layout walks keep it too, so on every day but the
  fixtures' they draw the longer, dated form.
- **2026-12-06, the owner's D1 (I.13; I.6.3, I.12's Q3): the import's results row names what ticking it would add.**
  The box stays unticked by default. Under its counts ("4 test results and 2 data versions to add: 18 MB in the results
  registry") and its own lines (any ▲ not-added line, then "○ Left out: …" or the ▲ duty line), a summary list says
  which (`datasets_packages.results_named_html`): **Data versions**, the names of the
  versions to add (one here already is not added and not named); **Test results**, each result to add under its model,
  its run's words and its file as one unit ("disease-tuned · GATv2 2026-11-30 14:20, last.pt"), as its test, its data
  version and when it was measured ("lab-a-cohort, measured 2026-12-01 08:00 UTC", from its run id); the first
  `RESULTS_SHOWN` (4) named, then "And 3 more" and the rest behind "Details ›". A result here already, or one that
  cannot be added (its ▲ line says why), is not named. The model comes from the record alone: `ImportPreview` gains
  `results_models`, each result's ``(layout, run, file)`` by ``label/run_id``, the carried checkpoint its report names
  by digest (I.1.5 check 6), filled whether or not a registry here could add it (`packages._result_models`). A run is
  named again in this list after the Models row, as a result's own identity (the skill's rule 1.2). The list comes
  after the box's own lines so that the box's state stays in view under its counts at the display floor while Import
  package is enabled (the Datasets package walk's rule): placed first, it pushed "○ Left out: …" out of the form's view
  at 1280 x 720 in `import-chosen`, `import-same` and `import-failed`.
- **2026-12-06, the owner's D2 (I.13; PKM-07): the transfer folder's full path is read in Settings › Data locations.**
  The forms keep "Drive STICK, folder shepherd". Settings › Data locations, the folder's one setting, already shows an
  operator its path in effect (and a folder not there now, its path and its next step), and a read-only viewer "Set
  (path hidden)" under D8 (`test_webui_data_locations.py`'s
  `test_a_transfer_folder_not_there_now_reads_neutral_with_its_next_step`); no line or ⓘ of the package panels said
  so. The package's ⓘ (`datasets-package`, drawn on Datasets' panel and Models' aside) gains "Settings › Data
  locations shows the transfer folder's full path." (within `help.TEXT_BUDGET`).
- **2026-12-06, the owner's D4 (I.13; I.10 Q2): the test data that goes is processed test data that may hold
  case-level information, never called anonymised.** A supplied version's case source still never goes. The duty lines
  read "Its processed test data may hold case-level information. Keeping it safe is the hospital's and your
  responsibility." (`RESULTS_DUTY`; `RESULTS_DUTY_HERE` "… safe here …"), in place of I.6.1's, I.6.3's and I.6.6's
  "Its test data may hold patient-level cases. …"; the import's ⓘ item reads "Its processed test data may hold
  case-level information.", and the export's ⓘ lead "Ticked, processed test data that may hold case-level information
  leaves here." No word of the package panel or its help calls the data anonymised or de-identified, which a test
  pins.
- **2026-12-06, PK-T1, PK-T2, D1, D2 and D4: the checks as run** (against `92a2594`, the head before them). PK-T1:
  `test_folder_facts_name_the_drive_and_the_folder_never_by_path` under a base folder whose path holds a space and an
  octal-looking backslash (`…/bt-t1 sp a\101ce`) fails at `92a2594` (`_mount_point` found `/`, as in Codex's log) and
  passes now, and passes under the default one; `_mountinfo_field` with the space left unescaped and with the backslash
  left unescaped each fail there. PK-T2: a probe outside the repository moved the clock of every `src` and `tests`
  module to another day. On 2027-03-15 at `92a2594`, Codex's three tests fail and pass on 2026-12-02; now they pass on
  both days and on the real one (2026-12-06, the related run below). Of the 18 test files of the pages that draw a
  job's time, nothing else failed by the day but the probe's own artifacts, alike before and after: two Datasets tests
  whose stamp a local import takes from the real clock, and two that mix file times or `time.time` with
  `datetime.now`. Broken
  variants, each caught: `fixture_day` holding nothing and `job_time` reading the clock itself (Codex's three and
  `test_webui_renderers.py::test_the_pages_today_is_read_in_one_place_and_one_fixture_holds_it`), `ended_today` or
  Build's place reading the clock itself (that test). D1:
  `test_the_results_row_names_which_results_and_data_versions_ticking_it_adds` and
  `test_packages_service.py::test_the_preview_names_each_test_results_model_by_the_checkpoint_its_report_names` fail
  at `92a2594` and pass now; caught: results not to add named, versions here named, a label not escaped, no cap, the
  list not drawn, `results_models` left empty. The Datasets package walk
  (`test_in_a_browser_every_package_state_has_no_finding_and_shows_what_it_is`) first failed with the list placed
  before the box's lines (above) and passes now; before and after screenshots of the import preview at 1850 x 960 and
  1280 x 720 were taken from that walk (not committed). D2 and D4: their tests fail at `92a2594` (no pointer; "patient-level
  cases") and catch the item removed and a help text saying "anonymised". The related test files once
  (`test_webui_package_panel.py`, `test_webui_models_export.py`, `test_packages_service.py`,
  `test_webui_datasets_packages.py`, `test_webui_sources.py`, `test_webui_renderers.py`, `test_webui_datasets.py`,
  `test_server_lists_packages.py`, `test_webui_help.py` and the Data locations transfer-folder test; the browser cases
  under the lanes' slot): 465 passed. The docs tests 137 passed, the two tests that read both guides passed;
  `lint-imports` 5 kept, 0 broken; `ruff` on the changed files: no new finding but the files' own `typing`
  annotations (UP006, UP045).
- **2026-12-06, the review of `ce5406a` (E.7; its RV-2 to RV-4, and the second reviewer's RV-1 and RV-2): a drawing of
  Models' export aside is judged by what was committed since it began, and Export again by its own job.** The PK-R1
  rule judged a held drawing by the selection's value alone. Held for A and let go after the reader chose B and then A
  again, a drawing passed it and reopened A's form with its old boxes (its results box ticked), and Export package sent
  them; held when Close was pressed, it passed too, and Close's own drawing, queued behind it in the redraw's
  concurrency group, drew the form again. The list's clock now counts turns (`ListClock.turns`): each change of the
  selection it commits (`_select`, through `commit_pick`, `commit_listing` and `reselect`; A, B, then A again are two)
  and each act a page counts on what it draws from the selection (`ListClock.acted`). Every handler that writes the
  aside's state counts its act (Export with its workspace…, a box or the name, Export package and Export again, Cancel
  export, Close, Show it ›, Look again; never for a request D8 refuses). The aside's drawings and the opening take the
  clock's `mark` before their reads and ask `still_selected(listing, key, since)` once they are done: one begun before a
  later change or act writes nothing, and the later one's own drawing follows it. The listing's half of the rule (its
  generation and workspace) is now pinned by a test where the same key is selected in another workspace's listing.
  **Export again** (an ended export's form, refilled from its record) starts the model its job recorded, whatever is
  selected; it needs only the page to show the form the aside drew. The PK-R1 check had refused it whenever its model
  was not the committed selection, with nothing selected too (Models opened after the export failed), and Export again
  was never dimmed for it. The refusal's words are true after the drawing that follows them: "Nothing was started: the
  form changed as it was sent. Check it, then export again." (`FORM_CHANGED`, in place of `NOT_THE_SELECTED`, whose
  "this form is not for the model selected now" stood under the selected model's form once it was drawn). Recorded,
  not changed: every drawing of the aside runs in Gradio's default concurrency group of its function, one at a time
  across every session (BACKLOG 97); the ended export's aside names no model (BACKLOG 98).
- **2026-12-06, the review of `ce5406a` (the owner's D3; its RV-1, and the second reviewer's RV-3, RV-4 and RV-9): the
  best-weights line names only what the other server offers, in the message shape, and the import names the file.**
  "Branch and Fine-tune from it use its own weights." was said of every model, but a fine-tuned model is no Fine-tune's
  parent on any server (`record.finetune_parent_problem`), and a continued fine-tune is the line's usual case; with "It
  is never continued from other weights." the line had three sentences, its block 7 lines at 1280 x 720 (R-LOAD). The
  ▲ line is now its lead, "Continuing this model will be refused there: its best weights, last.pt in disease · GATv2
  2026-11-29 09:10, stay here.", closed by "Details ›", whose rows are the other server's continuations: **Continue**
  "Refused there: never run from other weights", **Branch** "Not affected: it starts from the model's own weights",
  and, for a base model alone, **Fine-tune** the same (`BEST_WEIGHTS_CONTINUE`, `BEST_WEIGHTS_OWN`,
  `best_weights_line`; the plan carries the chosen file's stage as its record says it, `ExportPlan.stage`). A reason
  line's "Details ›" now closes its line as a notice's does (R-DETAILS: the shared rule names `.shep-reason` lines
  too; under the three package lines with rows and this one it had stood alone on the next line). Datasets' import
  preview names the file as well: "Continuing this model will be refused here: its best weights, last.pt in disease ·
  GATv2 2026-11-29 09:10, are not here." (`BEST_WEIGHTS_HERE`, the same builder; `ImportPreview.best_weights_file`,
  which `_best_weights_here` reads with the run).
- **2026-12-06, the review of `ce5406a` (the owner's D1; the second reviewer's RV-5 to RV-8): the named results in one
  shape.** A time measured is one unit (`renderers.bound_html`: "measured 2026-12-01" / "08:01 UTC" broke inside it).
  Past `RESULTS_SHOWN`, "And 3 more" is closed by its "Details ›", and the rest opens under it in the shape of the named
  ones, each model once over its tests (`renderers.more_line`, `datasets_packages._results_groups`); they were rows
  keyed by version, each repeating its run with a bare time, under a "Details ›" on a line of its own. The Datasets
  package walk walks that path now (`import-many`: 7 results, one under a long version name), and its rule for the
  box's state line reads the box's own lines, never a line of the list under it. RV-5 (the form's body cut with no cue
  at 1850 x 960 on that path) was not seen on the changed list, in the reviewer's probe or the walk; the shared cue is
  unchanged. RV-8 (at 1280 x 720 the named results lie under the region's edge while Import package is enabled) is kept
  as the D1 entry above placed it: the box and its state line stay in view, and the list follows them in the one region
  that scrolls, under its cue.
- **2026-12-06, the review of `ce5406a`: the checks as run.** Against `ce5406a` with the new tests: the A-B-A and Close
  browser cases of `test_a_late_drawing_never_reopens_the_previous_models_export_form_in_a_browser` fail (the first
  model's form open again with its results box ticked, and Export package sending it), Export again's test fails
  (refused with nothing selected), and the D3, D1, import-line and R-DETAILS tests fail; all pass now. Broken variants,
  each caught: the drawing ignoring its mark (the handler test, the A-B-A and Close browser cases), a change of the
  selection not counted (the clock's test, the handler test, A-B-A), Close not counted (the acts' test, Close), the
  listing's half of `still_selected` dropped (the clock's test, the opening's handler test), Export again judged by
  the selection again or not checked against the form shown (its test), Fine-tune named for every stage, the shared
  R-DETAILS rule without reason lines, the measured time not one unit, the rest in its old shape, and the import's
  line without its file (their tests). Reviewer B's own probes on the changed tree: Export again with nothing selected
  reaches the start, and the `import-many` path has no finding. The Models and Datasets package walks pass (screenshots
  at 1850 x 960 and 1280 x 720 taken from them and from the probes; not committed). The related test files once
  (`test_webui_models_export.py`, `test_webui_model_list.py`, `test_webui_models_page.py`,
  `test_webui_package_panel.py`, `test_webui_datasets_packages.py`, `test_webui_renderers.py`,
  `test_packages_service.py`, `test_server_lists_packages.py`, `test_package_import.py` and the two docs tests; the
  browser cases under the lanes' slot): 786 passed. `lint-imports` 5 kept, 0 broken; `ruff` on the changed files: no
  new finding but the files' own `typing` annotations (UP006, UP045).

- **2026-12-07, Codex's recheck of `36c4f4d` (item 1; I.6.3, the owner's D1): the import's results box says what it does
  first.** With the footer's environment warnings on two lines (Codex's host), the import form's box was in the body's
  first view at 1280 x 720 and "○ Left out: the model is imported without them." was under the body's edge, under the
  counts (the box 506 to 527 px, the line 556 to 577, the edge at 566; the same at `aadf4a8`, so older than D1's list).
  A product problem in the form's order, reproduced here with the footer stood in by the test. As built
  (`datasets_packages.results_box`), the box's state is the first line under it: unticked "○ Left out: …", ticked the
  ▲ duty line, and a box that cannot add says its ▲ or ○ line as before; then the counts, the results that cannot be
  added, and which results and data versions it would add (D1's list, which the body scrolls to). The box stays unticked
  by default, its words and what Import package sends are unchanged, and nothing is made taller, hidden, held in place
  or asked of the reader before Import package. Tests: the footer's warnings are the test's (`RUNTIME_FOOTERS`: none,
  one line, two lines, several), never the host's; the package walk draws the one-line footer;
  `test_the_results_box_says_what_it_does_beside_it_under_any_footer_in_a_browser` walks the floor under none, one
  line, two lines (since the review of `0b1ce7c`) and several, unticked, ticked and a package whose results cannot be
  added, judged by the box's state being its
  first line (nearer to it than the box to what is above it, and seen with it when brought into view), the box focused
  in view and uncovered, every line and the body's end reached by the body's own scroll, Import package in the window
  and uncovered, the shared UI and layout rules, and the form sent carrying the results exactly when the line said so;
  36c4f4d's order (`_old_order`, under the two-line footer) and 36c4f4d's own `results_box` fail it. Asked under
  none, one and two lines (the review of `0b1ce7c`): the box in the form's view is seen there with its state line's
  first line. Not asked under several: under four warnings at the floor the box is the last line of the first view
  and its state line the first under the edge, one scroll away, the dimmed box's ▲ reason too (a visual trade-off left
  to the owner, `shots/after/item1_footer-several_*`; see the review of `0b1ce7c` below).
- **2026-12-07, Codex's recheck of `36c4f4d` (item 2): "package" and its name are one unit.** Under type wider than this
  host's (IBM Plex Sans spaced 0.02em, or DejaVu Sans, a host without Plex), Models' grey views G1 and G2 drew "package
  demo" / "-disease-20261202": the line broke inside the name though the fact fitted a line of its own (the walk's
  `chain-break`, 247 of 446 px at 1280 x 720). A product problem in the shared renderer. As built,
  `renderers.package_html(name, after)` draws "package" and the name as one `shep-unit` (the comma after it inside), so
  it moves to the next line whole where it fits a line and breaks only after "package" or before its name's own
  separators where it does not (after "package" first, the name a unit of its own inside it, since the review of
  `0b1ce7c`); never a blanket nowrap. Used by `measured_html` (the line and the row: Models' records
  block, the Test page's Measured row, Compare's Measured field) and Models' Recorded by; Results' Result cell draws the
  line without its package, unchanged. "Measured on another server" and the package's name are kept, no word changed.
  Tests: every direct user's drawing swept 200 to 640 px wide in IBM Plex Sans and DejaVu Sans at 100 % and 125 %
  zoom, judged by completeness, nothing past the box or over the next line, no line led by punctuation and the unit
  whole where it fits, the name whole after "package" where it fits (36c4f4d's markup fails each, `0b1ce7c`'s the
  last; the Test page's row and Compare's field drawn in their containers' markup and style sheets, not walked on
  their real pages); the grey views walked in wider type at 1850 x 960, 1280 x 720 and
  125 % zoom with the shared rules at zero (fails at 36c4f4d). Whether the break at the floor ("Measured on another
  server" / "package demo-disease-20261202") reads naturally is the owner's call on the real screen.
- **2026-12-07, Codex's recheck of `36c4f4d` (item 3; test only): the Load drawer's check accepts any usable
  arrangement.** `test_the_drawers_list_and_details_each_scroll_on_their_own_in_a_browser` asked that, with the tree's
  words 0.04em wider at 1280 x 900, the list's region grow or the tree switch to its narrow form from its wide one. On
  Codex's host the tree was narrow before and after, and whole both times (the rows 528 of 528 px, the details 352),
  so the test failed on a usable drawer; reproduced here by drawing the tree's words wider before that step (the same
  figures). A test problem: no product defect was reproduced, and no product layout changed. The test now judges
  every step by its content against its regions (`_drawer_findings`): the wheel over each region scrolls it alone,
  Load stays in the window uncovered, each region's end is reached in it, the chosen row and Load focused are in view
  uncovered; at each step of the tree's type, walked from whatever form the host draws across the tree's fit and a
  step past it, then far past (letter spacing standing in for other hosts' metrics), the drawer's body is never cut,
  the details are whole and never under their own `min-width`, the tree is whole, or scrolls sideways in its own
  region only while the details are at their minimum (in the type as served it is whole, as before the sweep: the
  review of `0b1ce7c`), and its wide form is drawn only where it is whole; the walk must
  cross the fit and never go wide again as the words widen; stacked, choosing a file and Back to the list keep the
  focus. The figure 222 is gone (the details' minimum is read from their style). It still fails on broken drawers
  (`BROKEN_DRAWERS`: the two regions one box that scrolls whole, the list a fixed width with its overflow cut, and the
  list held narrow, scrolling sideways, beside details at their minimum in the type as served).
- **2026-12-07, Codex's recheck of `36c4f4d` (item 4; BACKLOG 98; E.6): Export again's form names the model its export
  recorded.** After a failed, cancelled or interrupted export, with another model selected, nothing selected or
  another workspace listed, the form with Export again said only "Model: Its whole run: 2 saved files and its training
  logs", so the selected row was the only model named on the screen; Export again did retry the recorded one. As built,
  the form opens "Export again retries the previous export" (`package_panel.RETRYING`; "Retrying the previous export"
  until the review of `0b1ce7c`), then **Model**: the recorded model by its run's words and its file (the format of
  the import form's models and the best-weights line), its fingerprint as recorded, its whole run as what goes, and
  **Workspace**, all from the job's record through `model_export.job_model`'s one read, never the selection; where its
  plan cannot be read here now (the file or the workspace gone), the record's words and "○ Its whole run cannot be
  verified here now" (`RETRY_UNVERIFIED`), Export again dimmed as before with the service's why under it.
  No second state, no confirmation, no need to select the model again. E.6 named no model in the ended form. Open for
  the owner: a file rewritten under the same name since the export is retried as it is now (the service's existing
  rule; the record's sha256 is not compared).

- **2026-12-07, Codex's recheck of `36c4f4d`: the checks as run.** Reproduced first, each with its conditions controlled
  in the test: item 1 under the two-line footer (the figures above, the same as Codex's), item 2 in spaced Plex and
  DejaVu Sans (`chain-break` 247 of 446 px), item 3 with the tree's words wider before the fit step (Codex's figures).
  Items 2 and 4 (`3877158`): their six related test files once, 421 passed and 1 failed, a pin of `job_model`'s old
  shape updated and rerun alone (1 passed); both item 2 browser tests fail against `36c4f4d`'s product code. Items 1
  and 3 (the commit after it): `test_webui_datasets_packages.py`, `test_webui_model_list.py` and
  `test_webui_package_panel.py` once, the browser cases under the lanes' slot: 202 passed in 351 s, pytest's own
  summary reached; item 1's new test run with `36c4f4d`'s own `results_box` fails on every unticked and ticked stop
  (the counts the first line under the box), and its broken variant inside it fails as written; item 3's judgement
  on a host stood in as Codex's (the tree narrow at the fit step) finds nothing and crosses the fit the other way,
  and its two broken drawers fail (one region: the list moved with the details' wheel; clipped: the tree cut in its
  region). Codex's three walks, as they stand now: the Datasets package walk and the drawer test in the 202, the
  Models walk in the 421. `lint-imports` 5 kept, 0 broken. Seen and recorded, not fixed (outside the items): with
  four footer warnings at 1850 x 960 and the box ticked, the shared walk's `scroll-cue` rule and the shared cue pass
  disagree by 2 px at the import form's edge (the same at `36c4f4d`); under DejaVu Sans, G2_parent's grey generation
  scrolls the detail body 12 px sideways at 1280 x 720 (the same before item 2). Not run: the full suite, Firefox,
  the real launcher, GB10/CUDA, the owner's machine.
- **2026-12-07, the review of `0b1ce7c` (the four items' commits): its findings, as built.** Item 1: the positive
  test walks Codex's own two-line footer too, and asks that a box in the form's view is seen with its state line's
  first line (RV-C1; 36c4f4d's order fails it under two lines, Codex's report); a box with nothing it can add, each
  result for its own cause (no cause of the registry's), says so first too: ticked, its ▲ line of the results not
  added, unticked "○ Left out: …", and no "0 test results to add" (RV-C2; at `0b1ce7c` the ticked box had no state line);
  unticked, the counts have no verb ("4 test results and 2 data versions: 18 MB in the results registry"), never "to
  add" under "Left out", and take no more room than ticked (RV-5). Not changed, for the owner
  (RV-3, RV-4): under two warnings in wider type the ticked ▲ duty line's first line is in the form's first view and
  its second under the fade; under four warnings at the floor the box is the first view's last line and its state
  line, the dimmed box's ▲ reason too, one scroll away. One option within Codex's limits: the shared cut pass
  (`shell.py` `cutOf`) treating a box and its first line as one, as it treats a title whose controls are under the
  edge; a shared change, not made here. Item 2: the name is a unit of its own inside "package"'s, so a narrow
  Recorded by breaks "package" / "demo-disease-20261202," before it breaks inside the name (RV-6); the item 2 judge
  reads a unit's lines from its own characters (a summary list's key spanning the value's lines hid a broken unit
  from it), and asks for the name whole wherever it fits; the Test page's row and Compare's field are judged in their
  containers' markup and style sheets (RV-C3), their real pages still unwalked (no fixture draws such a result there).
  Item 3: in the type as served the tree must be whole (RV-C4), with a broken drawer that only that catches. Item 4:
  the heading says what Export again does (RV-1); the Model row adds the record's fingerprint, the list's Fingerprint
  column's 12 hex digits (RV-7, RV-C5; "last.pt" against the list's "Latest save" stays for the owner, the record
  holding no epoch); with the plan unread, "Its whole run cannot be verified here now", why the line under the dimmed
  button, the refilled name field hidden (it stood between them), and the service's words "The model to export is not
  listed in this workspace now." (RV-2); the Models walk draws that state (`X8_gone`). Outside the four items, recorded
  in BACKLOG 99 to 101: a detail header line led by a comma (RV-8), the ended form's ancestors line and Compare under
  wider type (RV-9), and the import body's sliver at 1850 x 960 (RV-10). Checks as run (the CX3 scratch's `logs/`,
  each reaching pytest's own summary line): the eight related files once (`fx-related.log`: the Models, package panel,
  renderers, Results segment, Models page, Datasets packages, model list and packages service tests, 561 passed and 1
  failed in 1004 s: the package walk's import-many at 1850 x 960, the unticked counts then worded "… would be added"
  and on two lines, BACKLOG 101's sliver; the counts made no longer than the ticked line, `test_webui_datasets_packages.py`
  was run again alone, 37 passed, `fx-related-datasets.log`); the docs tests, 137 passed; `lint-imports`, 5 kept, 0
  broken. The broken variants fail inside their tests: 36c4f4d's and `0b1ce7c`'s package markup, 36c4f4d's box order
  under two lines (its state line under the edge with the box in view), the three broken drawers, the form drawn for
  the selection. Not run: the full suite, Firefox, the real launcher, GB10/CUDA, the owner's machine.

---

# Package export and import of datasets and models: the spec

*Judge's synthesis, 2026-12-01.*

- **Base:** design "reuse", with grafts from "safety" and "user", each named where it is taken.
- **Build on:** the integrated R12 head, with the browser upload path retired. Two lanes from it matter here:
  - the store lane: `src/config/plain_data.py`, and `source_store.publish` hashing a kept copy;
  - the jobstart lane: `start_from_one_reading` and `deployment_settings.one_reading`.
- **Line numbers** are at `88bbccd`.
- **Fixed constraints:** the owner's decisions of 2026-12-01 are constraints here. This spec places them and reopens none.

## 0. The design in one paragraph

A **package** is a plain folder that a data job writes into one new server setting, the **Transfer folder**. Another data job reads it from there.

**Export:**
1. Checks what it exports with the consumers' own readers.
2. Copies each file onto the drive, hashing it against the digest the server's reader returned.
3. Reads every file back from the drive.
4. Writes the package record last.
5. Renames the folder into place without replacing anything.

**Import:**
1. Copies every listed file into staging the server owns, hashing it against the record.
2. Runs only the existing checks on that copy:
   - acquire's verify path for the source files;
   - `read_split_manifest(expected_sha256)`, then `verify_workspace`, then `read_gene_fixture` for the workspace;
   - `read_checkpoint(weights_only=True, expected_sha256, within)`, then `read_model_record`, then `verify_training_record` for the models.
3. Publishes through the existing no-replace publishes.

**What always holds:**
- Nothing is re-serialised.
- Nothing in a package is trusted.
- No package byte passes through the browser.
- No evaluation or patient-level file can enter a package. An allow-list and a lint-imports contract enforce this.

**Pass condition:**
1. A CPU round trip through the real runner reproduces, byte for byte:
   - the dataset fingerprint;
   - every checkpoint's SHA-256 and run directory name;
   - every source digest.
2. Every hostile package in G.2 is refused before any reader parses it, and nothing is published.
3. There is no route, `gr.File` or download for packages.

### 0.1 Disagreements and how they are resolved

| # | Question | Decision | Taken from | Why |
|---|---|---|---|---|
| 1 | Where the format code lives | `src/kg/package_format.py` | safety | One allow-list, named from the constants that already name the files, is read by the lister, the exporter and the importer. `src.utils` (reuse) cannot import `src.kg` to name those files. A new `src.transfer` layer (user) changes the layers contract for nothing. |
| 2 | Runs inside `workspace/` or at the top | Top-level `runs/` | safety, user | `workspace/` is then exactly the dataset identity. The importer maps paths either way. |
| 3 | Record name | `shepherd-package.json` | reuse, user | It says what it is on a drive full of other files. |
| 4 | Files the record does not list | Ignored, never opened | safety, user | A copy made through macOS adds `._*` and `.DS_Store`. Failing those packages helps nothing, because only listed members are read. |
| 5 | Receipt of an imported source | `server_file`, locator `<package>/sources/<file>` | safety | `METHODS` and `RECEIPT_FORMAT` are unchanged, so the older A/B slot still reads the store. A `/` can never occur in an import-folder locator (a single component), so "From a package" is told apart by structure. A `package:` prefix (reuse) can collide, because `plain_name_problem` allows `:`. |
| 6 | Read-back after writing | Yes, by digest only, with the page cache dropped | safety, user | A failing or counterfeit USB stick is caught here, not at the hospital. Rerunning the consumer checks on the drive copy (user) adds nothing, since equal digests already prove the bytes are the same. |
| 7 | Transfer folder on the server's own disk | Warned, not refused, with a 1 GB floor | reuse, user | The owner's "e.g. a USB" allows a plain folder. Refusing (safety) forces bind mounts and a mountinfo parser. The drive's `st_dev` is still bound across the job (safety's `--device`). |
| 8 | Drive unplugged (its folder gone) | A neutral "Transfer folder not found". The openers stay usable, and the forms say it and offer **Look again**. | user (state), safety (opener stays usable) | Plugging the drive in while the form is open must work without a page reload. A red "cannot be used" is wrong for a normal state. |
| 9 | Import order and a refused source | Sources, then the workspace, then the runs. A refused source is ▲ and the import goes on. | reuse (the owner's order) | No consumer needs source files. Stopping (user) would block a good dataset. |
| 10 | Strict match at import | Every role the checkpoint records except `resume_checkpoint`. The four graph roles and `split_manifest` are required. A missing gene fixture is added to a reused workspace. | user, safety | These are `check_resume_parent`'s roles (train_model.py:892-918), so an imported run is never one that Continue later refuses. |
| 11 | Picking a package | A single-select table | safety, user | Skill §4: options that need columns go in a table, and a state needs its mark (§6), which `gr.Dropdown` options cannot draw. |
| 12 | Where a Models export is drawn | In place on Models, polled on `ctx.timer_slow` (Fine-tune and Test draw their jobs this way, finetune_page.py:1652, test_page.py:3226). It is also drawn in Datasets › Workspaces. | judge | The operator starting on Models sees progress and the eject step there. Two alternatives are rejected. Reuse's hand-off only makes them switch pages. Safety's and user's shell-level registry changes every page and the standalone test context. |
| 13 | Record of an import | One `package-import-<job_id>.json` per import, in the workspace | reuse | It keeps history over several imports and puts no new file in run directories. |
| 14 | Job kinds | `package_export`, `package_import` | reuse, safety | The nouns are exact in every refusal (`backend_control.running_job_names`). "import" alone reads as Evaluation data's import. |
| 15 | D7 structurally | Allow-list plus a forbidden import contract | safety | — |
| 16 | Staging left on a pulled drive | Swept at the next export from this server's records | safety | `_remove` swallows `OSError` (training_manager.py:337-345). |
| 17 | Mark for Incomplete | ✕ | skill §6 | It blocks the import. ▲ is for what does not block. |
| 18 | Training logs | Copied byte for byte and digest-bound, never parsed at import | judge | A NaN loss written by `json.dump` would make a strict parse refuse a good run. The run view's own reader stays the boundary, as on the origin server. |
| 19 | Default model package name | `<workspace>-<task>-<YYYYMMDD>` | user | It reads well ("demo-disease-20261201"). Run slugs often read "run". |

---

## A. The package format

### A.1 A folder, not an archive

**Why a folder:**

1. **FAT32's limit is 4 GiB − 1 per file.** A folder meets it per member:
   - `kg.json` is 211 MB (INTERFACE_SPEC.md:2417);
   - a checkpoint is about 48 MB;
   - `mondo.owl` is at most 1 GB (source_store.py:93-98).

   A single archive meets it for the whole set, and a model package with its sources nears 2 GB already.
2. **No archive code exists in `src/` or `scripts/`.** A tar would need `filter='data'` (the interpreter's patch level on the GB10 and at the hospital is unverified), member caps, refusal of duplicate members, and an extract step.
3. **Every member goes straight into staging the server owns,** to be read by its existing reader. `publish_directory` (file_modes.py:391-430) already commits a whole folder without replacing anything.

**What a folder brings, and how each is closed:**

| Hazard | Closed by |
|---|---|
| Links | One opener with no-follow and a descriptor check (A.6) |
| Special files | The same opener: `O_NONBLOCK` and a regular-file check |
| Case folding | Paths unique under `casefold()` |
| Extra files | Never opened |

An operator can also see on the desktop what a package holds.

### A.2 Layout

```
<transfer folder>/
  .incoming/<job_id>/                      an export's staging (owned by that job, hidden, never listed)
  <package name>/                          e.g. demo-20261201, demo-disease-20261201
    shepherd-package.json                  the package record, written last
    workspace/
      split_manifest.json  kg.json  node_features.pt  edge_indices.pt  num_nodes.json
      train_samples.json   val_samples.json   kg.provenance.json
      workspace_build.json                                  (when the source has one)
      derived/gene_fixture/task_fixture.json                (when the source has a fixture: all three)
      derived/gene_fixture/train_samples.json
      derived/gene_fixture/val_samples.json
    runs/                                                   (model packages only)
      <layout>/<run directory name>/checkpoints/<file>.pt   every .pt of the run
      <layout>/<run directory name>/logs/progress.json, logs/train_<stamp>.json
    sources/                                                (only with "Include the source files")
      hp.obo | hp.owl   mondo.obo | mondo.owl   phenotype.hpoa   genes_to_phenotype.txt
```

**Every name comes from the code that names it.** No new list of file names is written anywhere:

| Names | From |
|---|---|
| `GRAPH_ARTIFACTS`, `MANIFEST_FILENAME` | artifacts.py:35-49 |
| `WORKSPACE_BUILD_FILENAME` | artifacts.py:631 |
| `PROVENANCE_FILENAME` | provenance.py:51 |
| `FIXTURE_DIR`, `FIXTURE_RECORD` and the record's `<split>_samples.json` | task_fixture.py:45-46, :229 |
| `RUN_LAYOUT_KEYS`, `RUNS_DIRNAME`, `RUN_CHECKPOINTS_DIRNAME`, `RUN_LOGS_DIRNAME` | checkpoint_paths.py:184-202 |
| `CANONICAL_NAMES` | source_store.py:119-124 |

**Run directory names are kept exactly.** `parent.run` and `family_id` are run names, and the family view matches by them (server_lists.py:1043-1076).

**`sources/` is flat.** The four canonical names are distinct. The folder holds no `<role>/<sha>/receipt-*.json`, so pointing the Source files folder at a drive never yields a ready store (`list_store`, source_store.py:335-356).

**The package has no top-level `split_manifest.json`,** so a workspaces root pointed at a drive lists nothing usable.

### A.3 The package record `shepherd-package.json`

The record is UTF-8 JSON. It is written in one canonical form: `json.dumps(sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n"`. Every value in it is a claim.

| Key | Shape | Used for |
|---|---|---|
| `format` | `"shepherd-package/1"`, compared exactly | `shepherd-package/<n>` with n > 1 reads "Newer format". Anything else reads "Not readable". |
| `created_at` | `YYYY-MM-DDTHH:MM:SSZ` | Display |
| `contents` | `"workspace"` or `"model"` | The Holds column |
| `exporter` | `{"revision": hex or null, "dirty": bool or null, "job_id": str}`. The first two come from `run_environment.code_revision(PROJECT_ROOT)` (run_environment.py:138). | Display under Details ›. Never a host or a path. |
| `workspace` | `{"name", "fingerprint", "gene_fixture": bool, "built_at": str or null}` | The suggested name and the relations. The fingerprint is compared with the copy. |
| `model` | `null`, or `{"layout", "run", "file", "sha256"}` | The file the operator chose (model packages) |
| `runs` | a list of `{"layout", "name", "role": "model" or "ancestor", "checkpoints": [{"file", "sha256", "stage", "task", "operation", "family_id", "parent_run", "parent_sha256"}]}` | Preview words only. Re-read from the checkpoints at import. |
| `sources` | a list of `{"role", "sha256", "filename", "declared_version", "acquired_method", "acquired_at"}` | Each item's expected digest, and display. |
| `files` | a list of `{"path", "size", "sha256"}`, sorted by path | The only list of files the importer ever opens, with each copy's size and digest |

**What never travels:** the origin's receipt files, and the receipts' `locator` and `resolved` fields (in-house mirror hosts).

### A.4 Reading the record

`package_format.read_manifest(directory) -> Manifest` reads it in nine steps:

1. **Open the record.** `fingerprint.open_regular(directory / MANIFEST_NAME, within=directory)`, with no-follow and non-blocking (F.2).
2. **Read it bounded.** At most `MANIFEST_MAX_BYTES + 1` = 1,000,001 bytes. More is refused before any parse: "its record is larger than 1 MB".
3. **Take its digest.** `hashlib.sha256` over the bytes read. This is the record's identity, which the preview and the job bind to.
4. **Parse it strictly.** `plain_data.strict_json(data, "the package record", depth=8, values=200_000)`:
   - strict UTF-8;
   - `json.loads` with `object_pairs_hook=refuse_duplicate_keys`, moved from cohort_registry.py:783-791;
   - `parse_constant` refusing `NaN` and `Infinity`;
   - `RecursionError` turned into a refusal;
   - then `plain_data(...)`. A lone surrogate is refused with its field named, never echoed.
5. **Compare the format exactly.**
6. **Check every field:**
   - exact key sets, so an unknown key is refused (a new key needs a new format string);
   - digests are 64 lowercase hex characters;
   - sizes are `int`, not `bool`, within 0..`MEMBER_MAX_BYTES` (4,294,967,295);
   - text fields are at most 200 characters;
   - `contents` is one of `CONTENTS`;
   - roles are in `SOURCE_ROLES` and unique;
   - at most `MAX_MEMBERS` (2,000) files.
7. **Check every path against the allow-list.** Each path must be exactly one of these:
   - `workspace/<one of the 8 bound names>`, all 8 required;
   - `workspace/workspace_build.json`, optional;
   - the 3 fixture paths, if and only if `workspace.gene_fixture`;
   - `runs/<layout in RUN_LAYOUT_KEYS>/<run>/checkpoints/<name>.pt`;
   - `runs/<layout>/<run>/logs/progress.json` or `.../logs/train_<x>.json`;
   - `sources/<a CANONICAL_NAMES[role] value>`.

   Further rules on paths:
   - every component passes `file_modes.fat_name_problem` (A.5);
   - paths are unique under `casefold()`;
   - at most 5 components and 240 characters.
8. **Apply the caps by kind:**
   - a source is at most `SIZE_LIMITS[role]`;
   - a log is at most 64 MB;
   - any other member is at most `MEMBER_MAX_BYTES`.
9. **Cross-check the record against itself:**
   - `workspace.fingerprint` equals the listed digest of `workspace/split_manifest.json`;
   - each checkpoint entry has its member, with an equal digest, and each `.pt` member belongs to a run entry;
   - each source entry has `sources/<filename>`, with an equal digest and `filename` among `CANONICAL_NAMES[role]`;
   - `contents == "model"` if and only if there is at least one run, exactly one run has role `model`, and `model` names one of that run's checkpoints;
   - a log belongs to a listed run.

   A mismatch is refused: "its record contradicts itself".

**Refusal states and words** (`PackageRefused(state, words)`):
- **newer:** "made by a newer version of SHEPHERD";
- **unreadable:** "its record is larger than 1 MB", "its record is not plain data", "its record states a key twice", "its record contradicts itself", "it lists a name a drive cannot hold", "it lists a file this version does not take", "it holds a link", "it holds something that is not a file".

### A.5 Names that FAT and exFAT keep

**`file_modes.fat_name_problem(name) -> Optional[str]`** sits beside `plain_name_problem` (file_modes.py:436-454). It applies that rule and then refuses:
- any of `" * : < > ? |`;
- a trailing `.` or space;
- a DOS device stem, compared before the first dot and ignoring case: `con`, `prn`, `aux`, `nul`, `com0`–`com9`, `lpt0`–`lpt9`.

**`package_format.package_name_problem(name)`** is `SPLIT_NAME` (cohort.py:91: `[a-z0-9][a-z0-9_.-]{0,63}`) plus `fat_name_problem`. Its words:
- "Use 1 to 64 lowercase letters, digits, “-”, “_” or “.”, starting with a letter or digit.";
- "It ends in a dot.";
- "con is a name a drive keeps for a device."

Names are lowercase, so two packages never fold together.

**System-made names already pass:**
- run directories `YYYYMMDD-HHMMSS_<slug>_<6 hex>`, whose slug is `[a-z0-9-]` (checkpoint_paths.py:189-196, :276-280);
- checkpoints `last.pt` and `model-{epoch:02d}-{metric:.4f}.pt` (callbacks.py:243, :327; trainer.py:505);
- logs `train_<stamp>.json` and `progress.json` (callbacks.py:472-473).

The exporter still checks every component it would write. It refuses, by name, a run an operator named otherwise. It never renames, because a rename breaks lineage.

### A.6 Completeness, the opener and the listing state

**The completeness marker.** The record is written last inside staging, and the folder appears under its name only by `publish_directory`. A folder the exporter wrote is therefore whole under its name.

**A package copied by hand** is judged by **`package_format.scan_package(directory) -> PackageScan`**. It reads stats and the record's own bytes, and hashes nothing else.

1. Read the record (A.4). A refusal gives `unreadable` or `newer` with its words.
2. For each listed member, `lstat` each path component under the package:
   - a link anywhere means `unreadable`, "it holds a link";
   - a FIFO, socket, device or directory where a file is listed means `unreadable`, "it holds something that is not a file";
   - a missing member, or a size other than the listed one, counts toward `incomplete`.
3. Files the record does not list are never opened and never judged.
4. The state is `complete` when every listed member is a regular file at its size.

`PackageScan(state, problem, manifest, missing: Tuple[str, ...], short: Tuple[str, ...])`.

**The opener, `fingerprint.open_regular(path, *, within=None, follow_links=False) -> BinaryIO`** (from "user"):
1. `os.open` with `O_RDONLY|O_NONBLOCK|O_CLOEXEC`, plus `O_NOFOLLOW` unless `follow_links`.
2. `fstat` must show `S_ISREG`. Otherwise it raises `NotRegularFile(OSError)`, "is not a regular file".
3. With `within`, `_refuse_outside(handle, path, within)` (fingerprint.py:181-192) judges the open descriptor and raises `ReadOutside`.
4. `O_NONBLOCK` is cleared with `fcntl`, and the descriptor is returned as `os.fdopen(fd, "rb")`.

A FIFO swapped in after the scan therefore never blocks a job. A link in a middle component that is swapped in after the scan can only deliver bytes that must still equal the listed digest.

**Hard links** are accepted. Every copy is hashed against the record, so an alias can only bring bytes the digest names.

### A.7 What each kind carries, and why

The exporter builds the allow-list. It never filters a walk. So D7 holds by construction.

| Member | Workspace package ("Export…") | Model package ("Export with its workspace…") | Why |
|---|---|---|---|
| The 8 bound workspace files | yes | yes | The identity is the SHA-256 of `split_manifest.json`, which binds the other seven (artifacts.py:35-49). `node_features.pt` depends on the host (DS-T1), so the bytes must travel. |
| `workspace_build.json` | if present | if present | Descriptive and unbound (artifacts.py:621-631). Carried byte for byte, so the import shows the original build, never one made at import. |
| `derived/gene_fixture/` (3 files) | if present and `read_gene_fixture` passes | the same | It is small, and gene and patients-like-me runs record its digests. Only `scripts/derive_task_fixture.py` can make one. |
| The chosen model's run: every `checkpoints/*.pt` | no | yes | Best-k and best-weights entries name their siblings by name and digest, and Continue refuses when one is missing. |
| Ancestor runs in the same workspace (the `parent_run` chain), whole | no | yes | The family tree, Continue and Branch need them. The chain stops at a parent outside the workspace, and the form says so. Descendant runs are not carried. |
| `logs/progress.json`, `logs/train_*.json` | no | yes | The run view's charts: metrics and timestamps, no paths. |
| `checkpoints/evaluations.json` and its `.lock` | **never** | **never** | Evaluation data is out of scope (owner rule 5). Its rows reference registry versions and the measuring machine's R10 evidence paths (sidecar.py:51-56). |
| `config.yaml`, `runtime.json`, `graph_view.json`, `final_metrics.json`, `graph_split.pt` | **never** | **never** | No product reader. `config.yaml` holds absolute `data_dir` and `run_dir` (train_model.py:1559-1560), and `graph_split.pt` is a pickle nothing loads. |
| Legacy `checkpoints/` at the workspace root, dot entries, `package-import-*.json` | never | never | Nothing reads them, or they are this server's own record. |
| `sources/<canonical name>` | with the checkbox | with the checkbox | The four files `kg.provenance.json` names by digest (provenance.py:102-143), resolved with `source_store.resolve` (source_store.py:358-381). |
| Registry versions, reports, rank files, import-folder case files | never | never | D7. The exporter is never given those paths, and an import contract forbids the modules (F.5). |

---

## B. Export

### B.1 The job

**Runner row:** `JOB_TYPES["package_export"] = JobType("package_export", "A package export", "No package export is running", "scripts/export_package.py", "cancelled", resource=DATA)`.

**Service:** `packages.start_export(form)` runs inside `start_from_one_reading`. It does five things in order.

1. **Resolve once:**
   - the transfer folder (`server_settings.transfer_directory()`) and its `folder_facts`: device, free bytes, writable, on the server's own disk;
   - the workspace (`server_lists.resolve_workspace`, server_lists.py:600);
   - for a model, the chosen file (`resolve_checkpoint`, :1079) and its ancestor runs;
   - when the checkbox is set, the source files folder and the four provenance digests.

   The ancestor runs are found from `list_checkpoints(workspace)`. Each `parent_run` that is listed in this workspace and holds `parent_sha256` is taken whole, and its own parent is followed in turn.
2. **Refuse what the form refuses** (`check_export`, the same words, as A14 does for builds).
3. **Sweep leftovers.** `training_manager.remove_leftovers("package_export")`: for ended records of that kind whose owned paths exist again (a drive plugged back in), remove them by the existing rule (`_remove_owned`).
4. **Start the job:**

   ```
   start_data_job("package_export", job_id=new_job_id("package_export"), args=…, inputs=…,
                  owned_paths=[<transfer>/.incoming/<job_id>])
   ```

   The owned path passes `_owned_path_problem` unchanged, because its parent is named `.incoming` (training_manager.py:438-459).
5. **The child's command line.** The runner appends `--job-id` and `--progress-file`. The child reads no settings.

   ```
   scripts/export_package.py --transfer-dir DIR --device N --name NAME --contents workspace|model
       --workspace-dir DIR --workspace-name NAME --fingerprint HEX
       [--run LAYOUT/RUN]... [--model LAYOUT/RUN/FILE=SHA256]
       [--sources-dir DIR --source ROLE=SHA256 ...]
   ```

**Record `inputs`**, as plain data: `{"workspace", "package", "contents", "model" (or null), "runs", "include_sources", "sources", "transfer_dir", "device"}`. **Export again** refills the form from them (`ExportForm.from_inputs`).

**Exit codes:**

| Code | Meaning |
|---|---|
| 0 | published |
| 1 | refused or failed |
| 2 | usage |
| 130 | cancelled or orphaned |

### B.2 What the child does, in order

`src/evaluation/package_transfer.py: export_package`. The child builds `JobProgress` first (the §2.7 SIGINT hold), then works through five stages.

1. **`checking`: "Check what is exported".**
   - `os.stat(transfer).st_dev` must equal `--device`, or: "The drive was removed or replaced."
   - **The workspace.** `verify_workspace(workspace_dir)` (workspace_check.py:28-70) checks it. Its `digests` (by file name) give the source digest of the 8 bound files. `split_manifest.json`'s digest must equal `--fingerprint`.
   - **The fixture**, when present: `read_gene_fixture(ws, manifest_sha256=fp)` (task_fixture.py:242) gives its three digests: the record's identity and each split's.
   - **Each checkpoint of each run** (`run_checkpoint_dir(run)/*.pt`, regular files by `lstat`):
     1. Read it with `read_checkpoint(path, map_location="cpu", weights_only=True, within=ws)`, which gives its SHA-256.
     2. `read_model_record` must pass. Otherwise: "Its run holds model-03-0.4120.pt, whose record this version cannot read."
     3. Normalise the encoder kind with `normalize_run_layout_key`. It must equal the run's layout directory.
     4. `verify_training_record` runs with the strict roles (C.3 step 5) against this workspace's digests.
     5. A name failing `fat_name_problem` is refused by name.
     6. The `--model` file's digest must equal its `=SHA256`.
   - **Logs:** `logs/progress.json` and `logs/train_*.json`, regular files only. Their `stat_identity` is taken (fingerprint.py:60).
   - **Sources:** `source_store.resolve(root, role, sha)` for each `--source`.
   - Everything the importer would refuse is refused here, so it never travels.
2. **`copying`: "Copy the files"** (unit bytes, total the sum).
   1. **Free space.** Free space at the transfer folder must be at least the total plus `DRIVE_MARGIN` (64 MB). On the server's own disk the margin is `MIN_FREE_BYTES` (1 GB). Otherwise: "The drive has 512 MB free, and the package needs 674 MB."
   2. **Staging.** `mkdir(<transfer>/.incoming, exist_ok=True)`, then `mkdir(<transfer>/.incoming/<job_id>, exist_ok=False)`.
   3. **Each member,** in the order workspace, fixture, runs, sources, through `package_format.copy_member(src, dst, within=<its root>, size=, sha256=<source digest>, advance=…)`:
      - it opens the source with `open_regular(..., within=root)`;
      - it streams 1 MiB chunks through `publish_chunks(dst, chunks, replace=False)` (file_modes.py:224-253), which hashes as it writes, fsyncs, never replaces, and makes no `fchmod` on a new file;
      - a chunk generator compares the digest after the last chunk and raises before `publish_chunks` places the file, so a mismatch leaves nothing: "kg.json changed while it was copied.";
      - for logs (no prior digest) `sha256=None`, and the digest written is recorded. A `stat_identity` that differs after the copy refuses: "The run 20261128-101500_base_ab12cd changed while it was copied.";
      - `st_dev` is checked before each member.
3. **`verifying`: "Read them back"** (unit bytes).
   - `file_modes.sync_tree(staging)` fsyncs each directory bottom-up. A failure is logged, never raised.
   - For each written file:
     1. `file_modes.drop_cached(path)` fsyncs, then calls `posix_fadvise(DONTNEED)` (best effort).
     2. `fingerprint.file_sha256(path)` must equal the digest written. Otherwise: "The drive did not keep kg.json as written."
4. **`publishing`: "Finish the package".**
   1. `package_format.encode_manifest(m)` is validated by `parse_manifest(encode_manifest(m)) == m`, as `encode_workspace_build` is (artifacts.py:672-690).
   2. It is written with `publish_bytes(staging/shepherd-package.json, data, replace=False)`, then `sync_tree(staging)`.
   3. `scan_package(staging)` must read `complete`.
   4. `st_dev` is checked, then `progress.check_parent()`, then, under `interrupt_deferred()` (interrupts.py:36), `publish_directory(staging, <transfer>/<name>)`. That is `RENAME_NOREPLACE`, or the mkdir-claim fallback (file_modes.py:418-430), and the parent is fsynced.
   5. If the name was taken meanwhile: "A package named demo-20261201 appeared in the folder. Nothing was replaced."
   6. Then `progress.stage(PUBLISHED)`.
5. **Any `BaseException` before the rename** removes the staging (`shutil.rmtree`), removes `.incoming` if it is empty (best effort), and re-raises.

### B.3 Refusing a live run

- **In the service and the form.** `TrainingManager.writing_run_dirs() -> Tuple[Path, ...]` returns the resolved `run_dir` of the GPU slot's training or fine-tune job while it is busy (training_manager.py:1029, :1818, :2069-2071). An included run whose resolved directory is among them is refused: "Its run is being trained now. Export it once training ends."
- **A training started by hand.** The child binds every checkpoint copy to the digest its one read took, and every log copy to its `stat_identity`. `last.pt` and the best-k files are replaced each epoch, so a run being written is refused as "changed while it was copied". An inconsistent set never travels.

### B.4 The package name

**Rule:** A.5.

**Default** (`packages.default_package_name(workspace, task, taken, today)`, UTC date):
- a workspace package: `<workspace>-<YYYYMMDD>`;
- a model package: `<workspace>-<task>-<YYYYMMDD>`, where `task` is the model record's task, or `base` for a base model.

How the default is made:
1. Lowercase it.
2. Turn each character outside `[a-z0-9_.-]` into `-`.
3. Cut the workspace part so the whole name stays within 64 characters, stripping a trailing `.` or `-`.
4. While the folder holds the name (compared by `casefold`), append `-2`, `-3`, and so on up to `-99`.

### B.5 Failures in words

These are the first sentence after "Not exported: ". In every case the staging is removed, unless the drive is gone.

| Cause | Words |
|---|---|
| `ENOSPC` | "the drive is full: 412 MB of 674 MB were written." |
| `EFBIG` | "kg.json is larger than this drive holds in one file." |
| `EROFS`, `EACCES` | "the service cannot write to the transfer folder." |
| `EIO`, `ENODEV`, or `st_dev` changed | "the drive was removed or replaced while it was written." |
| Read-back differs | "the drive did not keep kg.json as written." |
| Changed while copied | "the run 20261128-101500_base_ab12cd changed while it was copied." |
| Kept source damaged in place (DS-R3) | "the kept MONDO file does not match its digest." |
| Consumer check fails | "this workspace does not pass its own checks: <verify_workspace's words>" |
| Name appeared | "a package named demo-20261201 appeared in the folder. Nothing was replaced." |

### B.6 When it ends

- **The outcome stays** in its place until **Close**.
- **The server never ejects.** The drive is mounted by the server's desktop, so ejecting is the desktop's job.
- **What the page says:** what the job guaranteed (every file written, fsynced, read back and checked), and the one step left to the operator (E.6).

---

## C. Import

### C.1 Listing the packages in the folder

`server_lists.list_packages(*, environ=None) -> Listing` and `resolve_package(name, *, environ=None) -> Path` follow the import-folder pattern (`_intake_item`, `resolve_intake_file`, server_lists.py:1447-1517; `_inside`, :411-417).

**What is considered:**
- visible directories of the transfer folder, by name;
- dot entries are skipped, so `.incoming` is never listed;
- at most 50 entries.

**How each is judged:**
- An entry that is a link is listed `unreadable`, "it is a link". It is never opened.
- A directory without `shepherd-package.json` is not a package. It is skipped and counted (`Listing.problem` stays None, and the count goes on the listing as `skipped`).
- Each package is judged by `scan_package` only. Nothing is hashed but each record's own bytes (BACKLOG 88).

**`PackageItem` fields:** `(name, state, problem, contents, created_at, size_bytes, manifest_sha256, workspace_name, fingerprint, runs, models, sources, missing)`, where `runs` and `sources` are counts.

| `state` | Mark and words |
|---|---|
| `complete` | ● Complete |
| `incomplete` | ✕ Incomplete |
| `unreadable` | ✕ Not readable |
| `newer` | ✕ Newer format |

**Resolving.** `resolve_package` lists again and accepts only a listed name. A request never carries a path. The UI lists packages for operators only.

### C.2 The preview

`packages.preview_import(name, environ=None) -> ImportPreview` is operator-only (D8). It reads four things:
- the record, again;
- `list_workspaces()`, for fingerprints and names;
- `source_store.resolve(root, role, sha)`, for each source;
- for a reuse target, `read_run_checkpoints(ws, layout, run=<name>, within=ws)` (checkpoint_paths.py:1474) on the runs of the same names (cached reads of server files, C3).

It never unpickles anything from the drive. Run words come from the record's display fields.

| Relation | Rule | Shown as |
|---|---|---|
| Same dataset already here | A listed workspace has the full fingerprint. With several, the first by name is used, and the others appear under Details › "Also here as". | "Same dataset as demo: its models are added there." With no runs: "Same dataset as demo: already here." |
| New dataset, name free | No such workspace. The package's workspace name passes `SPLIT_NAME` and is free. | "New to this server, under the name below." The name is prefilled. |
| New dataset, name taken | That name is listed with another fingerprint | The field is empty, with "A workspace named demo holds another dataset here. Choose a new name." under it |
| Run already here | The target holds `runs/<layout>/<name>` with the same set of checkpoint names and digests | "○ Already here" |
| Different run, same name | The same directory name, with other checkpoint names or digests | "✕ Another run of this name is here." Import dims. |
| Fixture missing in the target | The package has one, the target has none | "● Added to demo" |
| Fixture differs | Both have one, and the digests differ | Each gene or patients-like-me run reads "✕ Its gene fixture differs from demo's". Import dims. With no such run, the fixture is not written and nothing is said. |
| Source already kept | `resolve` succeeds | It counts toward "already kept here". It is not copied again and gets no new receipt. |
| Source to add | Not kept | It counts toward "to add" |
| No usable source files folder | The package carries sources | "○ Not added: no source files folder is set." or "○ Not added: the source files folder cannot be used." The import still runs. |
| Nothing to add | Same dataset, every run already here, no fixture to add, every source kept or not addable | The need line reads "Everything in it is here already." |

**The space needed:** the workspace and run bytes to copy, plus `MIN_FREE_BYTES` (1 GB, workspace_build.py:110), on the workspaces root's filesystem. Sources follow acquire's own rule.

### C.3 The job

**Runner row:** `JOB_TYPES["package_import"] = JobType("package_import", "A package import", "No package import is running", "scripts/import_package.py", "cancelled", resource=DATA)`.

**Service:** `packages.start_import(form)` runs inside `start_from_one_reading`.
1. It previews again.
2. It refuses when `manifest_sha256`, the mode (new or into) or the target differ from the form: "What the folder or this server holds changed since it was shown. Look at it again."
3. It starts the job.

**The child's command line:**

```
scripts/import_package.py --package-dir DIR --manifest-sha256 HEX --device N --workspaces-root DIR
    (--name NAME | --into NAME) [--sources-dir DIR]
```

**Inputs:** `{"package", "manifest_sha256", "workspaces_root", "sources_dir", "workspace": {"action": "new" or "reuse", "name"}, "runs", "sources"}`. Here `"workspaces_root"` is `INPUTS_WORKSPACES_ROOT`, training_manager.py:189.

**Owned paths**, each passing the existing rule:

| Path | Owned while | Why it passes |
|---|---|---|
| `<root>/.build-<job_id>` | the workspace is new | Directly in the recorded root. The listers skip it as a dot name (server_lists.py:439-450). |
| `<root>/<into>/.incoming/<job_id>` | the workspace is reused | Its parent is `.incoming`. It is never under `runs/`, because `list_runs` lists dot directories (checkpoint_paths.py:541-575). |
| `<sources>/.incoming/<job_id>` | sources are added | Acquire's own staging (acquire.py:483). |

**The order.** Each step works on server-owned copies only.

1. **`reading`: "Read the package".**
   - `st_dev` of the transfer folder equals `--device`.
   - `read_manifest(package)`. Its SHA-256 equals `--manifest-sha256`, or: "The package changed since it was read. Choose it again."
   - `scan_package` is `complete`.
2. **Sources: "Add the source files"** (acquire's own stages `receiving` and `checking`, with a role). This step runs only for roles not already kept, and only with a usable sources folder.
   - It calls `acquire(sources_dir, items, job_id=job_id, policy=None, progress=progress)` (acquire.py:455-496), with one item per role:

     ```
     AcquireItem(role, method="server_file", path=<package>/sources/<file>,
                 locator=source_store.package_locator(<package name>, <file>),
                 expect_sha256=<record digest>, within=<package dir>, follow_links=False)
     ```

   - The existing path does the work:
     1. `_copy_in` copies with the role's size limit and free space (acquire.py:279-284, :327-370), now through `open_regular`.
     2. The new `expect_sha256` check refuses a mismatch at level `received`. It generalises `adopted`'s check (:407-412).
     3. `verify_source` runs the build's own reader.
     4. A fresh `Receipt` holds this server's facts.
     5. `source_store.publish` runs under `interrupt_deferred` after `check_parent`.
   - Kept roles get `progress.item(role, "already_kept")`.
   - A refused file stays not kept, with its reason (▲ in the outcome). The import goes on.
3. **Workspace: "Copy and check the workspace"** (stage `workspace`, unit bytes).
   - **New workspace:**

     ```
     write_and_publish(<root>/<name>, write, staging_name=f".build-{job_id}", progress=progress,
                       need_bytes=<workspace and run bytes>)
     ```

     (workspace_build.py:698-777, gaining `need_bytes`). Its `write(staging)` does this:
     1. `copy_member(<pkg>/workspace/<f>, staging/<f>, within=<pkg>, size=, sha256=<record's>)` for each workspace and fixture file. A digest other than the record's is refused before anything parses it.
     2. `read_split_manifest(staging, expected_sha256=fingerprint)` (artifacts.py:105).
     3. `verify_workspace(staging)` gives `bound` and the per-file digests.
     4. With a fixture: `read_gene_fixture(staging, manifest_sha256=fingerprint)`.
     5. `read_workspace_build(staging, fingerprint)`, for display only.
     6. Step 4 runs into `staging/runs/<layout>/<run>/`.
     7. The import record is written (C.6).
     8. `write_and_publish` then publishes everything in one `publish_directory` and writes `PUBLISHED`.
     9. A name taken meanwhile (`BuildRefused(reason="name_taken")`) reads: "A workspace named demo appeared meanwhile. Nothing was replaced."
   - **Reuse:**
     1. The target must resolve inside the root and must not be a link.
     2. `verify_workspace(<ws>)` must pass, and its manifest digest must equal the fingerprint. Otherwise: "The workspace demo here does not pass its own checks: …"
     3. If the target has no fixture and the package has one, the three fixture files are copied into `<ws>/.incoming/<job_id>/gene_fixture/` and checked with `read_gene_fixture` on that staging, against `fingerprint`.
4. **Models: "Copy and check the models"** (stage `models`, unit bytes). For each run in the record:
   1. Copy each file with `copy_member` into its staging run directory (new: `staging/runs/...`; reuse: `<ws>/.incoming/<job_id>/<layout>/<run>/`).
   2. For each `.pt`:
      - `read_checkpoint(path, map_location="cpu", weights_only=True, expected_sha256=<copied digest>, within=<staging>)` (checkpoint_io.py:112-157);
      - `read_model_record` (record.py:301). A file without a readable record refuses the run;
      - `normalize_run_layout_key(record encoder kind) == layout`.
   3. **The strict match.**

      ```
      verify_training_record(checkpoint, current, roles, recorded_by=f"{run}/{file}",
                             compared_with="the package's workspace")
      ```

      (fingerprint.py:320). It is called as follows:
      - `roles = sorted((recorded − {"resume_checkpoint"}) ∪ {kg, node_features, edge_indices, num_nodes, split_manifest})`;
      - `current` comes from this workspace's reads: `bound`; `split_manifest` = the fingerprint; `train_samples` and `val_samples` from `verify_workspace`'s digests; `task_fixture`, `task_train_samples` and `task_val_samples` from `read_gene_fixture`. In a reuse, these are the target's fixture, or the staged one when it is added.
   4. **Run consistency:**
      - all files share `family_id`;
      - every file a record names by relative name and digest (best-k, best weights; `run_plan.resolve_recorded_file`, run_plan.py:550) is among the run's copies with that digest;
      - a `parent_run` that is in the package holds `parent_sha256`.
   5. Logs are copied and digest-checked, never parsed.
   6. **A run already here:** the target's `read_run_checkpoints` gives the same names and digests, so it is skipped (`already_here`).
   7. **A different run of the same name** refuses the whole import before any run is published: "Another run of this name is here: 20261128-101500_base_ab12cd. Nothing is replaced."
5. **Publishing: "Publish"** (reuse only; the new case was published in step 3).
   1. Every run is checked before any is published.
   2. Free space is checked: the run bytes plus `MIN_FREE_BYTES`.
   3. `check_parent()`.
   4. Under `interrupt_deferred()`:
      - the fixture, when added: `mkdir(<ws>/derived, exist_ok=True)`, then `publish_directory(staged, <ws>/derived/gene_fixture)`;
      - each run: `mkdir(<ws>/runs/<layout>, exist_ok=True)`, then `publish_directory(staged run, <ws>/runs/<layout>/<run>)`, with the target's parent re-resolved inside the workspace first (`checkpoint_paths._refuse_outside`).
      - On `EEXIST`, the target is compared again: identical means `already_here`, otherwise the run is "not added".
   5. The import record is written.
   6. `PUBLISHED`, and the empty `<ws>/.incoming` is removed.

**Progress items:** acquire's role keys; `workspace` (`added` or `already_here`); `fixture` (`added` or `already_here`); `run:<layout>/<run>` (`added`, `already_here` or `not_added` with a reason).

**Exit codes:**

| Code | When |
|---|---|
| 0 | The workspace and every run are added or already here, even with a source not kept (▲) |
| 1 | The workspace or a run is refused. What was added before is listed. |
| 130 | Cancelled |

**What the import never does:** reload, serve, or take the GPU lock (A19). Loading an imported model stays a Load, which re-verifies everything.

### C.4 Conflicts

| Case | Behaviour |
|---|---|
| The same fingerprint is here | Reuse it. Write only new runs, a missing fixture and the import record. A second copy of a dataset is never made. |
| The same name holds another dataset | Ask for a name (`SPLIT_NAME`, with the words of `workspace_builds.NAME_RULE`, workspace_builds.py:55). |
| Identical run | "Already here", skipped |
| A different run with the same name | Refused before anything is published. It is never renamed (that would break `parent.run` and `family_id`), never replaced and never merged. |
| The target's fixture differs | Gene and patients-like-me runs are refused by `verify_training_record`'s fixture roles, by name. Nothing is published. |
| Everything is here | The start is refused: "Everything in it is here already." |

### C.5 Cancellation and cleanup

- **Cancel** is bound to the exact job id (`cancel_job`, training_manager.py:2344).
- **Before a commit point:**
  1. The child removes its staging: `write_and_publish`'s handler, acquire's `finally`, and a `finally` around the run staging.
  2. The runner then removes every owned path after any end other than `completed` (INTERFACE_SPEC §2.7), a SIGKILLed child's included.
- **A commit already started finishes:** a receipt under `interrupt_deferred`, a rename under a held SIGINT. What was added before the cancel stays and is listed.
- **Service death:** `open_records` marks the job interrupted and removes the owned paths. A child past `PUBLISHED` reads complete (`INTERRUPTED_AFTER_PUBLISH`).
- **A drive pulled during an import:** `EIO` or `ENOENT` reads "The drive could not be read. Plug it in and import again." Nothing half-written stays on the server.
- **A drive pulled during an export:** its `.incoming/<job_id>` stays on the drive. It is never listed, and it is removed at the next export from this server (`remove_leftovers`).

### C.6 What records the import

Records are written and never consulted to skip a check.

1. **The job record and its progress items** (the newest 50 per kind).
2. **Each source receipt:** method `server_file`, locator `<package>/sources/<file>`, with this server's `acquired_at`, `job_id`, `verification`, `counts` and `declared_version`.
3. **`package-import-<job_id>.json` in the workspace,** whenever the workspace was created or a run or fixture was added to it.
   - **Written:** with `publish_bytes(replace=False)`.
   - **Format:**

     ```json
     {"format": "shepherd-package-import/1", "job_id": "…", "imported_at": "…Z",
      "package": {"name": "…", "manifest_sha256": "…", "created_at": "…", "revision": "…" | null},
      "workspace": "new" | "reused", "fixture": "added" | "already_here" | "none",
      "runs": [{"layout": "…", "name": "…", "state": "added" | "already_here"}],
      "sources": [{"role": "…", "sha256": "…", "state": "added" | "already_kept" | "not_kept"}]}
     ```

   - **New workspace:** written into the staging, so it commits with the workspace.
   - **Reuse:** written after the runs are published.
   - **Read by:** `package_format.read_import_records(ws)`, newest first. Each read is bounded to 64 kB and parsed with `strict_json`. An unreadable record is skipped.
   - **Never exported.**

---

## D. Settings

### D.1 One new Transfer folder, used both ways

| Property | Value |
|---|---|
| Key | `transfer_dir` |
| Variable | `SHEPHERD_TRANSFER_DIR` |
| Name | **Transfer folder** |
| Need | Optional |
| Suggested folder | None, so it is not in `SUGGESTED` |
| Patient-level | No, so it is not in `PRIVATE_KEYS` |

**Why not the Import folder.** Its contract is "where an operator places import sources" (server_settings.py:42). It is patient-level, made 0700 and listed to operators only (data_locations.py:146). The service never writes into it, and its Apply gates do not hold off a data job (settings_store.py:106).

**Why not two folders.** A drive is one object and one mount point. One folder gives one notice and one set of phrases.

**Check:** `check_operator_directory(..., what="the transfer folder", holds="packages for another server", outside_repository=True)` (server_settings.py:381-443).

**Saving:** Save still requires an existing folder (unchanged), so an operator sets it while the drive is mounted.

### D.2 The unplugged drive and the system-disk hazard

**1. The folder is gone** (a desktop automount, `/media/<account>/<label>`, with the drive out).
- `check_operator_directory` raises a new `DirectoryMissing(DirectoryRefused)` when nothing is at the resolved path.
- `_directory_setting` returns `Setting(..., missing=True)`. This is a new last field of `Setting` (server_settings.py:353-375), defaulting to False. Every other reader is unaffected: the setting stays not available.
- **Notice.** `workspaces.setting_notice` chooses `TRANSFER_DIR_MISSING_NOTICE`, kind neutral, for this variable only:
  - summary: "The transfer folder is not there now."
  - action: "Plug in its drive on the server, or choose another folder in Settings › Data locations"
- **Phrase:** `REASONS["transfer_dir_missing"]` = "Transfer folder not found".
- **The openers stay usable,** and the forms say it (E.2, E.5).

**2. The mount point stays, empty** (an fstab mount with the drive out).
- The folder passes every check.
- `packages.folder_facts(folder)` reports `own_disk = os.stat(folder).st_dev in {st_dev("/"), st_dev(<workspaces root>)}`.
- **The page warns and never refuses.** The warning appears on the export form, the import empty state, the Data locations Holds line and the export outcome.
- A local transfer folder thus stays possible, and the disk written is never in doubt.
- **During a job,** `--device` binds the drive. A drive swapped or pulled mid-job stops it: "removed or replaced".

### D.3 Free space

| Direction | Rule |
|---|---|
| Export to a drive | free ≥ total + 64 MB (`DRIVE_MARGIN`), checked in the form, at start, before the first byte and per member. `ENOSPC` has words. |
| Export to the server's own disk | free ≥ total + `MIN_FREE_BYTES` (1 GB) |
| Import of the workspace and runs | free ≥ bytes + `MIN_FREE_BYTES` on the workspaces root's filesystem. `write_and_publish(..., need_bytes=0)`, and `_require_free_space(directory, need_bytes=0)` compares `need_bytes + MIN_FREE_BYTES`. A build passes 0, which is unchanged. |
| Import of sources | acquire's own rule (size + 512 MB, acquire.py:279-284) |

### D.4 Writable

The form and the start check `os.access(folder, W_OK | X_OK)`, and the child's `mkdir` checks again: "The service cannot write to the transfer folder."

An import needs read access only.

### D.5 Kept apart, Apply gate, A/B slots

**Kept apart.** `KEPT_APART` (server_settings.py:1024-1028) gains `KEY_TRANSFER_DIR: (KEY_WORKSPACES_ROOT, KEY_REGISTRY, KEY_INTAKE_DIR, KEY_SOURCES_DIR)`, and each of those four gains `KEY_TRANSFER_DIR`. Inside the workspaces root, every package would list as a broken workspace (server_lists.py:439-450). Inside the import folder, packages would sit among patient-level files.

**Per-pair words.** `_apart_refusal`'s fixed source-files sentence (:1046-1068) becomes a table `APART_WHY` keyed by the newer key of the pair:
- `sources_dir`: today's sentence;
- `transfer_dir`: "The transfer folder is kept apart from the other data folders, so no package lands among their files: give a folder outside each."

**Apply gate.** `APPLY_GATES[KEY_TRANSFER_DIR] = ("data",)` (settings_store.py:103-110). The workspaces root and the sources folder already wait for `data`. The registry is never written.

**A/B slots:**
- The other slot keeps the unknown key (INTERFACE_SPEC §6, risk 12).
- Receipts keep the `server_file` method, so its older code still reads imported sources.
- Two runners may run package jobs at once. Staging names carry unique job ids, and every publish is no-replace with a re-check.

### D.6 Every file the key touches (the `sources_dir` precedent, d9770f9)

| File | Change |
|---|---|
| `src/config/deployment_settings.py` | `KEY_TRANSFER_DIR`, added to `PATH_KEYS` (:108) and `__all__` |
| `src/config/server_settings.py` | `ENV_TRANSFER_DIR`; `_FIELDS` (:477); the module table row; `TRANSFER_FOLDER`, `TRANSFER_DIR_NOT_SET`, `TRANSFER_DIR_NOTICE`, `TRANSFER_DIR_MISSING_NOTICE`; `DirectoryMissing`; `Setting.missing`; `_check_transfer_directory`, `transfer_directory(environ=None)`; `KEPT_APART`, `APART_WHY`; `check_data_location`'s map (:1217-1219); `all_settings` (:1227) |
| `src/utils/settings_store.py` | `APPLY_GATES` |
| `src/utils/deployment_view.py` | `FIELD_WORDS` (:72), `_READERS` (:94) |
| `src/webui/components/workspaces.py` | `NOTICES`, `NOT_USABLE` ("The transfer folder cannot be used.") (:206-216); the missing choice in `setting_notice`; the `<transfer>` token in `path_roots` (:122) |
| `src/webui/components/renderers.py` | `REASONS`: `transfer_dir` "Needs a transfer folder", `transfer_dir_unusable` "Transfer folder not usable", `transfer_dir_missing` "Transfer folder not found"; `_NOTICE_CAUSE`, `_NOTICE_TARGET` (:1351-1376) |
| `src/webui/components/data_locations.py` | The row's missing state (neutral words); `HOLDS[KEY_TRANSFER_DIR]` (by lane P4, after P2); the own-disk line |
| `scripts/probe_deployment.py` | `SHEPHERD_TRANSFER_DIR` in `_M5_SETTINGS` (:3823). It is pinned by `test_probe_m5_acceptance.py:572`. |
| `deployment-guide.en.md`, `deployment-guide.md` | The variable's row, pinned by `test_server_settings.py:506`. A short section "Moving workspaces and models": a fixed mount point owned by the service account; eject on the desktop. |
| `docs/CONFIG_AUTHORITY.md`, `docs/ARCHITECTURE.md` | The setting, the two jobs and the flows |

---

## E. The UI

### E.0 What every state keeps

**Layout:**
- **Placement.** Forms and jobs take the **details panel's place** (build_form.py:1-60). Datasets keeps its three views (`VIEWS`, test_webui_sources.py:724 unchanged), with no drawer and no third panel. Models' form takes the detail's foot area.
- **Panel shape.** Each panel is a header (an h2 and its right-hand meta, 14 px), one scroll region with its cue, and a footer. The footer holds one primary, then secondaries, then each control's line on a row of its own under the buttons (the Models foot precedent, models_page.py:2116-2132).

**Status and refusals:**
- **Marks** follow skill §6: ● ok, ○ neutral, ▲ warn, ✕ error, the spinner only for running.
- **Every dimmed control** has its phrase (≤ 5 words, `REASONS`) or a need line (`need_words`) beside it, in its own words. A cause dimming two controls is one line naming both (`data-for="<id> <id>"`).
- **A refusal from a start** replaces the need line with the service's words (`workspaces.server_words`). It never auto-dismisses.

**Facts and paths:**
- **No absolute path is shown.** The folder is "the transfer folder". Server words go through `server_words`, with the token `<transfer>`.
- **Each fact once per screen.** A dataset fingerprint shows only when no listed workspace has it; otherwise the relation "Same dataset as demo" stands in its place. Size and state show in the package table, not again in the preview.

**Gating and data flow:**
- **D8 first:** `operator_access(request)` in every handler, drawn with `chips.gated`.
- **No package byte passes through the browser.** Options carry package names, and the server resolves them.

### E.1 Workspaces: the list footer

```
[New workspace…]  [Import package…]
<one line per cause>
```

**Import package…** is secondary, `#shep-ds-import`, with its line `#shep-ds-import-note`. Its first applicable cause:

| Cause | Line |
|---|---|
| D8 refuses | 🔒 on both buttons, one line for both: "Operator controls only" |
| No workspaces folder | One line for both: "Needs a workspaces folder" (its notice is in the table's place) |
| Transfer folder unset | "Needs a transfer folder". The phrase opens Settings › Data locations (`_NOTICE_TARGET`), since this view draws no transfer notice. |
| Set and refused | "Transfer folder not usable" |
| Data slot held | One line for both when both dim: "A workspace build is running." / "A source download is running." / "A package export is running." / "A package import is running." / the closed-slots words (`sv.SLOTS_CLOSED`). " Show it ›" follows when the holder is drawn in this place and the place shows something else. |

A transfer folder that is not found does **not** dim Import package…: the form says it.

### E.2 The import form (the details' place)

**Header:** "Import package", right "from the transfer folder", with ⓘ `datasets-package`.

The body is one scroll region (`#shep-ds-pkg-body`).

| # | State | Body |
|---|---|---|
| I0 | Reading | `.shep-empty` "Reading the transfer folder…" |
| I1 | Folder not found | Lead "○ The transfer folder is not there now." Next: "If it is on a USB drive, plug it in on the server, then look again." Link button **Look again** (`#shep-ds-pkg-look`). Details › "Why: a drive's folder exists only while the drive is mounted." Ref `SHEPHERD_TRANSFER_DIR`. |
| I2 | Empty | "No package is in the transfer folder." / "Export one on the other server, then plug its drive in here." **Look again**. On the server's own disk: "No package is in the transfer folder, and no drive is mounted there." / "Plug in the drive, then look again." Folders that are not packages go under Details › "Not packages: 3 folders". |
| I3 | Packages | `h3` "Packages (2)", with **Look again** at the title row's end, then "Choose one to see what it adds here. Nothing is copied until you import." A single-select table (`#shep-ds-pkg-table`, the `_ROWS_JS` row pattern: click, Enter, Space; keyed by name) with columns **Package · Holds · Size · State**. Holds: "Workspace", "Workspace, sources", "Workspace, 2 models", "Workspace, 2 models, sources". State: "● Complete", "✕ Incomplete", "✕ Not readable", "✕ Newer format", with ⓘ `datasets-package-state`. Exactly one complete package is preselected. With several, none is, and the preview's place reads "3 packages are in the folder: choose one." |
| I4 | Chosen and complete | `h3` "What it adds here", then a summary list (keys 8–12em). See below. |
| I5 | Chosen and not complete | One lead in the preview's place. See below. |

**The I4 summary rows:**

| Row | When | Words |
|---|---|---|
| **Workspace** | — | One of the C.2 relation words |
| **Dataset** | new only | `fingerprint_value`, 12 hex with ⧉ |
| **Models** | model packages | One line per run: `renderers.run_words(...)`, then its mark: "● New" / "○ Already here" / "✕ Another run of this name is here" / "✕ Its gene fixture differs from demo's" |
| **Gene fixture** | only when added | "● Added to demo" |
| **Source files** | — | "4 to add" / "3 to add, 1 already kept here" / "All 4 already kept here" / "○ Not added: no source files folder is set." / "○ Not added: the source files folder cannot be used." / "None in this package" |
| **To copy** | — | "1.5 GB · 230 GB free here" |
| **Exported (UTC)** | — | "2026-12-01 07:44", with Details › rows **Package record** (12 hex ⧉), **Exported by** ("Revision 88bbccd4a1b2" / "Revision 88bbccd4a1b2, with local changes" / "Not recorded"), **Format** "shepherd-package/1", **Also here as** (only when several workspaces match) |

**Workspace name** (new datasets only) is a `gr.Textbox` with `shep-w-name` and `#shep-ds-pkg-name`:
- its info is `build_form.NAME_NOTE` (build_form.py:120);
- its problems show once the field is touched;
- a taken suggestion shows at once, with the field empty.

A visible note closes the form: "Every file is checked again on this server before anything is added."

**The I5 leads:**

| State | Lead | Next | Details › |
|---|---|---|---|
| Incomplete | "✕ Incomplete: 3 of 14 files are missing or shorter than listed." | "Copy the package onto the drive again." | Up to 5 **Missing** rows (member paths), then "And 2 more" |
| Not readable | "✕ Not readable: <A.4 words>." | "Export it again on the server it came from." | — |
| Newer format | "✕ Newer format: made by a newer version of SHEPHERD." | "Update this server, then import it." | "Format: shepherd-package/2" |

**Footer:**
- **Import package** is primary (`#shep-ds-pkg-go`); **Close** is `#shep-ds-pkg-close`; the line is `#shep-ds-pkg-note`.
- In I1 and I2 the footer is **Close** only.
- Need lines, the first that applies:
  1. "Choose a package first."
  2. "Choose a complete package first."
  3. "Name the workspace first." / "Correct the name first." / "Choose a new name first."
  4. "Another run of this name is here."
  5. "Its gene fixture differs from demo's."
  6. "Everything in it is here already."
  7. "Needs 1.5 GB free here, 0.9 GB is free."
  8. The slot line.

**Import package** submits `ImportForm(package, manifest_sha256 (as previewed), name, into)`.

### E.3 The import job and its end

**Running.** Header "Package import", right "the latest import".

| Element | Words |
|---|---|
| While stopping, first | "Cancelling the import." (the build's stopping line) |
| Stages (`renderers.stage_list_html`, moved from `build_form.stages_html`, build_form.py:455-470; only those that apply) | 1. "Read the package" 2. "Add the source files" 3. "Copy and check the workspace" (reuse: "Check the workspace") 4. "Copy and check the models" 5. "Publish" |
| Under the current stage | "312 MB of 1.2 GB", with its bar |
| Note | "It runs on the server: leaving or refreshing this page does not stop it. Keep the drive plugged in until it ends." |
| `h3` "Importing" | **Package** demo-20261201 · **Into** "A new workspace, demo" / "demo, the same dataset" · **Started (UTC)** |
| Footer | **Cancel import** (`#shep-ds-pkg-cancel`, carrying the drawn job id), with the note "Removes its unfinished files. What is already added stays." |

**Done.** The place gives way to the details of the workspace imported into, which is selected. The first line generalises `NEW_LINE`; `fresh` becomes `{"name", "line"}`.

| Case | First line |
|---|---|
| New workspace | "● New: imported from demo-20261201." |
| Runs added | "● Imported from demo-20261201: 2 models added." |
| Runs and sources added | "● Imported from demo-20261201: 2 models and 3 source files added." |
| Sources only | "● Imported from demo-20261201: 3 source files added." |
| A source not kept | A second line, "▲ 1 source file was not kept. Details ›", with rows such as "MONDO: <reason>" |

The details gain one summary row from the newest import record: **Imported (UTC)** "2026-12-01 07:52, from demo-20261201".

**Ended without completing.** The lead comes first. The form follows, refilled from the record, and the primary becomes **Import again**. **Details ›** holds **Stage**, **Why** and **Job** (`job_state_html`).

| Status | Lead | Then |
|---|---|---|
| Failed | "✕ Not imported: <first sentence>." | "Nothing was added. The form keeps its values." or "Added before it stopped: 4 source files. The form keeps its values." |
| Cancelled | "○ Cancelled at 07:53 UTC." | The same consequence line |
| Interrupted | "○ Interrupted when the service stopped." | The same consequence line |

### E.4 Workspaces: the details footer

```
[Use for training ›]  [Export…]
<Use's line>
<Export…'s line, only when it is dimmed for a cause Use does not share>
```

**Export…** is secondary, `#shep-ds-export`, with its line `#shep-ds-export-note`.
- **Causes shared with Use** ("Choose a workspace in the list first.", "Not trainable: …") are one line naming both.
- **Its own causes:**
  - 🔒 "Operator controls only";
  - "Needs a transfer folder";
  - "Transfer folder not usable";
  - the slot line, with "Show it ›".
- **Pins.** Use's note keeps its words (`USE_NOTE`, datasets_page.py:162). Only its row moves under the buttons.

**Choosing another row** while the export form is open shows that row's details, as for the build (`_select` returns DETAILS, datasets_page.py:824-839). While the Export form is open, the selected row stays marked. It is unmarked for the import form and for jobs (the build's rule).

### E.5 The export form (Workspaces)

Header "Export workspace", right "the selected one". The workspace's name is not repeated, because the list marks the row.

| Row | Words |
|---|---|
| **Holds** | "The workspace, with its gene fixture" / "The workspace" |
| **Size** | "262 MB", or with the box ticked "674 MB, with the source files" |
| ☐ **Include the source files** (`gr.Checkbox`, `#shep-ds-pkg-sources`) | Info "The 4 files it was built from, as kept here: 412 MB." When it cannot be ticked, it is unticked and dimmed, with its line under it: "It names no source files." / "Not all 4 are kept here: HPO, MONDO." / the phrase "Needs a source files folder" / "Source files folder not usable" |
| **Package name** (`gr.Textbox`, `shep-w-name`, `#shep-ds-pkg-name`, default per B.4) | Info "Lowercase letters, digits, “-”, “_” and “.”. Nothing is replaced." Problems: A.5's words, or "A package named demo-20261201 is in the transfer folder. Choose a new name." |
| **Transfer folder** | "31.2 GB free" / "▲ 31.2 GB free on this server's own disk: no drive is mounted there." / "○ Not there now. Plug in the drive, then look again." with **Look again** / "✕ The service cannot write to it." |

The visible note: "Each file is copied, read back and checked. No evaluation data or patient data goes in."

**Footer:** **Export package** (primary, `#shep-ds-pkg-go`) and **Close**. Its line, the first that applies:
1. the phrase "Transfer folder not found";
2. "Name the package first." / "Correct the name first." / "Choose a new name first.";
3. "Needs 674 MB free there, 512 MB is free.";
4. "The service cannot write to the transfer folder.";
5. the slot line.

### E.6 The export job (Datasets and Models alike)

**Running.** Header "Package export", right "the latest export".

| Element | Words |
|---|---|
| Stages | "Check what is exported", "Copy the files" (with "312 MB of 674 MB" and its bar), "Read them back" (with its bar), "Finish the package" |
| Note | "It runs on the server: leaving or refreshing this page does not stop it. The package appears in the folder only once it is whole." |
| `h3` "Exporting" | **Package** demo-20261201 · **Holds** "The workspace" / "The workspace and its source files" / "A model with its workspace" / "A model with its workspace and source files" · **Started (UTC)** |
| Footer | **Cancel export**, with "Removes its unfinished files. No package is written." |

**Done.** The outcome stays until **Close**, for this tab's job or the one it watched. The place does not give way, because the eject step must be read.
- Lead: "● Exported at 07:44 UTC as demo-20261201."
- Then: "674 MB, each file read back and checked. Eject the drive on the server's desktop before unplugging it."
- On the server's own disk, the second sentence is: "674 MB, each file read back and checked. It is on this server's own disk."
- Footer: **Close**.

**Interrupted after publishing:** "● Interrupted after the package was written: it is complete." followed by the same second sentence.

**Ended without completing.** The form follows, refilled, with **Export again** and **Close**.

| Status | Lead | Then |
|---|---|---|
| Failed | "✕ Not exported: <B.5 words>" | "No package was written. The form keeps its values." **Details ›**: **Stage**, **Why**, **Job**. When the drive was gone at cleanup, also **Left on the drive**: "A hidden unfinished folder, removed at the next export." |
| Cancelled | "○ Cancelled at 07:45 UTC." | "No package was written." |
| Interrupted | "○ Interrupted when the service stopped." | "No package was written." |

### E.7 Models: Export with its workspace…

**The foot:**

```
[Load]  [Export with its workspace…]
<Load's reason row>   <Export's line row>   <Load's note row>
```

The foot's grid becomes `"detail detail" "load export" "reason reason" "xreason xreason" "note note"` (models_page.py:2116-2132).

**Export with its workspace…** is secondary, `#shep-mp-export`, with its line `#shep-mp-export-note`.
- **Causes shared with Load:**
  - "Choose a model in the list first.";
  - the D8 refusal.

  Load's reason row names both buttons. `create_model_list` gains `also_described: Sequence[str] = ()`, which `load_reason_html(control=…)` adds to `data-for`.
- **Its own causes:**
  - "Its record cannot be read here." (record not `model`);
  - "Trained on another dataset than this workspace's." (`trained_on_this_dataset` is False, BACKLOG 15);
  - "Its run is being trained now.";
  - the transfer folder phrases (unset, not usable);
  - "A package export is running." with "Show it ›";
  - the other slot lines.
- **Bases can be exported.** Load's base refusal does not apply.

**The aside.**
- **Built:** `create_model_list(..., aside=builder)` creates a `gr.Column(visible=False, elem_id="shep-mp-export-panel", elem_classes=["shep-model-aside"])` after the confirm box, in `grid-area: foot`, as the confirm box is (model_list.py:3664-3676).
- **Hiding the foot:** while the aside is shown, the Models CSS hides the foot with `{_LIST}:has(> .shep-model-aside) > .shep-model-foot {display: none !important}`. This is the Diagnosis drawer's precedent, `:has(.shep-model-confirm-box)` (diagnosis_panel.py:4607).
- **Header:** "Export with its workspace", right "the selected model".
- **Rows:**

  | Row | Words |
  |---|---|
  | **Model** | "Its whole run: 5 saved files and its training logs" |
  | **Trained from** | "Its base run: 3 saved files" / "2 earlier runs: 7 saved files" / "Nothing: it is a base model" / "▲ Its base is in workspace other-ws, so it does not travel." |
  | **Workspace** | "Its workspace, with its gene fixture" / "Its workspace" |

  Then **Size**, the checkbox, **Package name** (default `demo-disease-20261201`) and **Transfer folder**, as in E.5.
- **Note:** "A model always travels with the workspace it was trained on. Its evaluation records stay here."
- **Footer:** **Export package** (`#shep-mp-export-go`) and **Close** (`#shep-mp-export-close`).
- **The job** (E.6) is drawn in the same aside, with **Cancel export** (`#shep-mp-export-cancel`). Done stays until Close.
- **Choosing another model** while the form, not a job, is shown closes the form.

**Polling.**
- **Models:** one listener on `ctx.timer_slow` (5 s), as Fine-tune and Test poll their jobs:

  ```
  ctx.timer_slow.tick(_export_poll, inputs=[ctx.location, seen],
                      outputs=[seen, handoff], queue=False, show_progress="hidden")
  ```

  It does work only when the location is `models` and the data slot is busy or was busy at the last tick (memory only). It hands a change to the aside's redraw through `#shep-mp-export-handoff`. The docstring's "Nothing ticks" (models_page.py:104) is corrected.
- **Datasets:** its Workspaces package panel draws every package job, whether started on Models or on Datasets.

### E.8 Read-only viewers

| Page | What the viewer sees |
|---|---|
| Datasets › Workspaces | Import package… and Export… are locked, with "Operator controls only" (one line where shared). No form opens. No package list or preview is read. A running or ended package job is drawn from its record: stages, words, rows. Cancel is locked, with its phrase. |
| Models | No list is shown, as today. Export with its workspace… is drawn locked, sharing Load's D8 line. |
| Settings › Data locations | The Transfer folder row shows as every row does |

### E.9 Narrow (stacked) layouts

- **Stacking.** Under side by side's width (`shell.area()`), the list stacks above the details' place. Opening a form or a job brings its header into view (`SHOW_JS`, the row-to-detail scroll).
- **Footers** wrap groups whole: buttons first, then each line on a row of its own.
- **The package table** keeps Package and State. Holds wraps. Size takes `shep-col-opt` and is dropped first. Package names break only before their own separators (`renderers.name_pieces_html`).
- **Models stacked:** the aside takes the foot's place under the list and keeps "Back to the list". Opening it scrolls it into view (`SCROLL_JS`).
- **Nothing scrolls sideways** at or above `STACK_FLOOR_WIDTH` (864 px).

### E.10 Help (within `help.TEXT_BUDGET`; must-know facts are also visible text)

`datasets-package` ("Package"), the ⓘ by both form titles:

```
A folder the server writes or reads to move a workspace, its models and source files.
- Every file is checked again on the server that imports it.
- Holds no patient data and no evaluation data.
- Eject the drive on the server's desktop before unplugging it.
Ref: shepherd-package/1, SHEPHERD_TRANSFER_DIR
```

`datasets-package-state` ("State"), the ⓘ by the State column:

```
Whether the package in the folder is whole, judged without opening its files.
Complete: every file it lists is there, at its size.
Incomplete: a file is missing or short. Copy the package again.
Not readable: its record or one of its files cannot be taken.
Newer format: made by a newer version of SHEPHERD.
```

### E.11 Settings › Data locations and the Sources view

- **Row.** **Transfer folder**, with the purpose "Where Datasets writes and reads packages, usually a USB drive's folder. Optional." It appears from `KEYS`.
- **Holds:**
  - `HOLDS[KEY_TRANSFER_DIR] = ("list_packages", "package", "packages", "Each package written here or brought on a drive is offered by Import package… in Datasets › Workspaces.")`.
  - When it applies, a line under it: "▲ On this server's own disk: no drive is mounted there."
  - When the folder is missing, the row reads, neutral: "○ Not there now. If it is on a USB drive, plug the drive in on the server."
- **Unset notice** (`TRANSFER_DIR_NOTICE`):
  - summary "No transfer folder is set."
  - action "Choose one in Settings › Data locations"
  - details: "Holds: packages of workspaces and models, for another server or from one"; "Usually: the folder a USB drive is mounted at on this server"; "Kept apart: from the workspaces, source files and import folders and the results registry"
  - Ref `SHEPHERD_TRANSFER_DIR`
- **Sources view.** `renderers.acquired_words` reads the newest receipt. A `server_file` receipt whose locator passes `source_store.is_package_locator` reads **From a package**. Every other receipt reads as today (renderers.py:1499-1527), and "From the import folder" is unchanged.

### E.12 Word constants (`package_panel.py`, each pinned)

**Openers:**
- `IMPORT` "Import package…"
- `EXPORT` "Export…"
- `EXPORT_MODEL` "Export with its workspace…"

**Panel titles:**
- `IMPORT_TITLE` "Import package"
- `EXPORT_TITLE` "Export workspace"
- `EXPORT_MODEL_TITLE` "Export with its workspace"
- `IMPORT_JOB_TITLE` "Package import"
- `EXPORT_JOB_TITLE` "Package export"

**Buttons:**
- `IMPORT_GO` "Import package"
- `EXPORT_GO` "Export package"
- `IMPORT_AGAIN` "Import again"
- `EXPORT_AGAIN` "Export again"
- `CANCEL_IMPORT` "Cancel import"
- `CANCEL_EXPORT` "Cancel export"
- `CLOSE` "Close"
- `LOOK_AGAIN` "Look again"

**Labels and headings:**
- `SOURCES_LABEL` "Include the source files"
- `NAME_LABEL` "Package name"
- `TARGET_LABEL` "Workspace name"
- `ADDS_HERE` "What it adds here"

**Fixed sentences:**
- `OWN_DISK` "On this server's own disk: no drive is mounted there."
- `EJECT` "Eject the drive on the server's desktop before unplugging it."

**State words:** `STATE_WORDS = {"complete": ("ok", "Complete"), "incomplete": ("error", "Incomplete"), "unreadable": ("error", "Not readable"), "newer": ("error", "Newer format")}`.

**Text budgets:** every lead is at most 20 words and every phrase at most 5. No text uses a semicolon, "please" or "invalid".

---

## F. Code plan

### F.1 New modules and their signatures

**`src/kg/package_format.py`** (layer `src.kg`).

*Imports:* `src.config.plain_data`; `src.utils.file_modes`, `.fingerprint` and `.checkpoint_paths` (constants only); `src.kg.artifacts`, `.provenance`, `.task_fixture` and `.source_store` (constants only).

```python
FORMAT = "shepherd-package/1"; FORMAT_PREFIX = "shepherd-package/"; MANIFEST_NAME = "shepherd-package.json"
MANIFEST_MAX_BYTES = 1_000_000; MAX_MEMBERS = 2_000; MEMBER_MAX_BYTES = (1 << 32) - 1
LOG_MAX_BYTES = 64 * MB; PATH_MAX_CHARS = 240; TOPS = ("workspace", "runs", "sources")
CONTENTS = ("workspace", "model"); STATES = ("complete", "incomplete", "unreadable", "newer")
IMPORT_RECORD_FORMAT = "shepherd-package-import/1"; IMPORT_RECORD_PREFIX = "package-import-"
class PackageRefused(ValueError):           # .state in STATES or "differs"; .words
    def __init__(self, state: str, words: str) -> None
@dataclass(frozen=True) class Member: path: str; size: int; sha256: str
@dataclass(frozen=True) class CheckpointEntry: file: str; sha256: str; stage: Optional[str]; task: Optional[str]
    operation: Optional[str]; family_id: Optional[str]; parent_run: Optional[str]; parent_sha256: Optional[str]
@dataclass(frozen=True) class RunEntry: layout: str; name: str; role: str; checkpoints: Tuple[CheckpointEntry, ...]
@dataclass(frozen=True) class SourceEntry: role: str; sha256: str; filename: str; declared_version: Optional[str]
    acquired_method: Optional[str]; acquired_at: Optional[str]
@dataclass(frozen=True) class Manifest: created_at: str; contents: str; revision: Optional[str]; dirty: Optional[bool]
    exporter_job_id: str; workspace_name: str; fingerprint: str; gene_fixture: bool; built_at: Optional[str]
    model: Optional[Tuple[str, str, str, str]]; runs: Tuple[RunEntry, ...]; sources: Tuple[SourceEntry, ...]
    members: Tuple[Member, ...]; sha256: str = ""          # sha256 of the bytes read; "" before writing
    @property
    def size_bytes(self) -> int
@dataclass(frozen=True) class PackageScan: state: str; problem: Optional[str]; manifest: Optional[Manifest]
    missing: Tuple[str, ...]; short: Tuple[str, ...]
def workspace_paths(*, build_record: bool, fixture: bool) -> Tuple[str, ...]
def member_path_problem(path: str) -> Optional[str]
def package_name_problem(name: str) -> Optional[str]
def parse_manifest(data: bytes) -> Manifest                 # A.4 steps 4-9; raises PackageRefused
def encode_manifest(manifest: Manifest) -> bytes            # canonical; parse_manifest(...) round-trips
def read_manifest(directory: Path) -> Manifest              # A.4 steps 1-9
def scan_package(directory: Path) -> PackageScan            # A.6; stats only
def copy_member(source: Path, target: Path, *, within: Path, size: int, sha256: Optional[str],
                advance: Optional[Callable[[int], None]] = None, chunk: int = 1 << 20) -> str
def encode_import_record(record: Mapping[str, Any]) -> bytes
def read_import_records(workspace: Path) -> List[Dict[str, Any]]
```

**`src/evaluation/package_transfer.py`** (layer `src.evaluation`). It calls `verify_workspace`, `read_model_record` and `acquire`. Its home is the same as `workspace_check`'s, workspace_check.py:14-17.

```python
class TransferRefused(Exception):
    def __init__(self, words: str, *, reason: str, stage: str) -> None
@dataclass(frozen=True) class ExportRequest: transfer_dir: Path; device: int; name: str; contents: str
    workspace_dir: Path; workspace_name: str; fingerprint: str; runs: Tuple[Tuple[str, str], ...]
    model: Optional[Tuple[str, str, str, str]]; sources_dir: Optional[Path]; sources: Mapping[str, str]; job_id: str
@dataclass(frozen=True) class ExportResult: path: Path; size_bytes: int; own_disk: bool
def export_package(request: ExportRequest, *, progress: Optional[JobProgress]) -> ExportResult
@dataclass(frozen=True) class ImportRequest: package_dir: Path; manifest_sha256: str; device: Optional[int]
    workspaces_root: Path; name: Optional[str]; into: Optional[str]; sources_dir: Optional[Path]; job_id: str
@dataclass(frozen=True) class ImportResult: workspace: str; created: bool; fixture: str
    runs: Tuple[Tuple[str, str, str], ...]; sources: Tuple[Tuple[str, str, Optional[str]], ...]
def import_package(request: ImportRequest, *, progress: Optional[JobProgress]) -> ImportResult
def strict_roles(checkpoint: Mapping[str, Any]) -> Tuple[str, ...]
def workspace_roles(bound: Mapping[str, str], digests: Mapping[str, str], fingerprint: str,
                    fixture: Optional[Any]) -> Dict[str, str]
```

**`scripts/export_package.py`, `scripts/import_package.py`.** These are thin entries in `build_knowledge_graph.py`'s shape:
1. `JobProgress` first;
2. argparse;
3. the call;
4. a refusal's words to stderr;
5. exits 0, 1, 2 or 130.

**`src/api/services/packages.py`** (layer `src.api`). It is the service, as `workspace_builds.py` is for builds.

```python
EXPORT_KIND = "package_export"; IMPORT_KIND = "package_import"; DRIVE_MARGIN = 64 * MB
@dataclass(frozen=True) class FolderFacts: device: int; free_bytes: int; writable: bool; own_disk: bool
def folder_facts(folder: Path, *, environ: Optional[Mapping[str, str]] = None) -> FolderFacts
@dataclass(frozen=True) class ModelChoice: workspace: str; key: str          # the listed checkpoint key Models selected
@dataclass(frozen=True) class ExportForm: workspace: str; name: str; include_sources: bool
    model: Optional[ModelChoice] = None
    @classmethod
    def from_inputs(cls, inputs: Mapping[str, Any]) -> "ExportForm"
@dataclass(frozen=True) class ExportPlan: runs: Tuple[Tuple[str, str], ...]; run_files: int; log_files: int
    base_elsewhere: Optional[str]; workspace_bytes: int; run_bytes: int; fixture: bool
    sources: Mapping[str, str]; sources_bytes: Optional[int]; sources_cause: Optional[str]
    default_name: str; taken: FrozenSet[str]; folder: Optional[FolderFacts]; folder_cause: Optional[str]
    live_run: bool; record_cause: Optional[str]
def plan_export(form: ExportForm, environ=None) -> ExportPlan
def check_export(form: ExportForm, plan: Optional[ExportPlan] = None, environ=None) -> Dict[str, str]
def start_export(form: ExportForm) -> Dict[str, Any]
@dataclass(frozen=True) class ImportForm: package: str; manifest_sha256: str; name: Optional[str]; into: Optional[str]
    @classmethod
    def from_inputs(cls, inputs: Mapping[str, Any]) -> "ImportForm"
@dataclass(frozen=True) class ImportPreview: item: Any; same_as: Tuple[str, ...]; into: Optional[str]
    suggested: Optional[str]; suggested_taken: bool; runs: Tuple[Tuple[str, str, str], ...]; fixture: str
    sources: Tuple[Tuple[str, str], ...]; sources_cause: Optional[str]; need_bytes: int
    free_bytes: Optional[int]; nothing_to_add: bool
def preview_import(package: str, environ=None) -> ImportPreview
def check_import(form: ImportForm, preview: Optional[ImportPreview] = None, environ=None) -> Dict[str, str]
def start_import(form: ImportForm) -> Dict[str, Any]
def default_package_name(workspace: str, task: Optional[str], taken: Collection[str], today: date) -> str
```

**`src/webui/components/package_panel.py`** is one module for the three surfaces. `build_form.py` stays the build's own module.

```python
VIEW = "workspaces"; EXPORT, IMPORT, PACKAGE = "export", "import", "package"     # place values
KINDS = (packages.EXPORT_KIND, packages.IMPORT_KIND)
def read_job() -> Optional[Dict[str, Any]]           # newest by "started" of last_job(kind) for KINDS
def read_export_job() -> Optional[Dict[str, Any]]    # last_job(EXPORT_KIND)
def settle(place, job, mine, closed, *, opening: bool) -> Tuple[str, Optional[str], Optional[str]]
    # place; a workspace to select; its first line (import done)
def opening_place(build_place: str, build_job, package_job, *, package_mine, package_closed) -> str
    # busy job wins; else the later-ended unfinished job of today not closed; else build_place
def stage_words(job) -> List[Tuple[str, str]]        # (words, state) for stage_list_html
class PackageHost(NamedTuple): access; view; data; selection; details; place; mine; closed
    import_button; import_note; export_button; export_note; selected; fresh
class PackageView(NamedTuple): panel; seen; handoff; redraw; refresh
def create_package_panel(ctx, host: PackageHost) -> PackageView
class ModelExportHost(NamedTuple): access; handle; button; note
class ModelExportView(NamedTuple): panel; seen; handoff; redraw
def create_model_export(ctx, host: ModelExportHost) -> ModelExportView
```

### F.2 Changed modules

| File | Change |
|---|---|
| `src/config/plain_data.py` (the store lane's) | + `refuse_duplicate_keys(pairs)`, moved from cohort_registry.py:783-791; + `strict_json(data: bytes, name: str, *, depth: int = 8, values: int = 200_000) -> Any` |
| `src/evaluation/cohort_registry.py` | Imports `refuse_duplicate_keys` from `plain_data` (the local copy is deleted). Nothing else changes. |
| `src/utils/fingerprint.py` | + `open_regular(path, *, within=None, follow_links=False) -> BinaryIO`; + `NotRegularFile(OSError)` |
| `src/utils/file_modes.py` | + `fat_name_problem(name)`, `sync_tree(directory)`, `drop_cached(path)` |
| `src/kg/acquire.py` | `AcquireItem` gains `expect_sha256: Optional[str] = None`, `within: Optional[Path] = None` and `follow_links: bool = True` (:112-125). `_copy_in` opens with `open_regular(path, within=item.within, follow_links=item.follow_links)`, so a FIFO swapped in no longer hangs an import-folder copy either. After a receive, `expect_sha256` is compared beside the adopted check (:407-412), refusing at `received`. |
| `src/kg/source_store.py` | + `package_locator(package: str, filename: str) -> str` (`f"{package}/sources/{filename}"`); + `is_package_locator(locator) -> bool` (a `/` in a `server_file` locator). `METHODS` and `RECEIPT_FORMAT` are unchanged. |
| `src/kg/workspace_build.py` | `write_and_publish(..., need_bytes: int = 0)`; `_require_free_space(directory, need_bytes=0)` |
| `src/api/services/training_manager.py` | Two `JOB_TYPES` rows (F.3); + `writing_run_dirs() -> Tuple[Path, ...]`; + `remove_leftovers(kind: str) -> int`; the "Called by" docstring |
| `src/api/services/server_lists.py` | + `PackageItem`, `list_packages`, `resolve_package`; `WorkspaceItem.imported: Optional[Dict]` (the newest import record's `imported_at` and package name, from `_workspace_item`) |
| Settings files | D.6 |
| `src/webui/components/sources_view.py` | `data_job_poll(watches: Sequence[Watch])`, with `class Watch(NamedTuple): view: str; read: Callable[[], Optional[Mapping]]`. Still one listener and one request a tick. For the view shown, `data_slot()` is read once, and each watch of that view compares `signature(read(), slot)` with its `seen`. The outputs are `(seen, handoff)` per watch. |
| `src/webui/components/build_form.py` | `settle` leaves a place not its own unchanged (:603). `draw` shows its panel for `place in (FORM, JOB)` instead of `place != DETAILS` (:709-710). `stages_html` calls `renderers.stage_list_html`. `_slot_need` already names a package job by its noun (:398-405). |
| `src/webui/components/datasets_page.py` | The list footer's **Import package…** and line; the details footer's **Export…** and line, with the footer rows' CSS; `create_package_panel` with the shared `place`; `view_updates` (:689-697) adds the package panel's visibility; `_select` (:824-839) hides it; `_refresh` uses `package_panel.opening_place`; `fresh` becomes `{"name", "line"}`; the **Imported (UTC)** details row; the tick (:771-774) becomes `[Watch(sv.VIEW, sv.read_job), Watch(bf.VIEW, bf.read_job), Watch(bf.VIEW, pp.read_job)]` |
| `src/webui/components/model_list.py` | `create_model_list(..., aside: Optional[Callable[[], Any]] = None, also_described: Sequence[str] = ())`; `ModelList.aside_extra` |
| `src/webui/components/models_page.py` | The Export button and line in `foot()`; the aside builder through `create_model_export`; the foot grid and the `:has()` rule; the slow-timer poll; the module docstring |
| `src/webui/components/renderers.py` | (P2) `REASONS`, `_NOTICE_*`. (P5) + `stage_list_html(stages)`; `acquired_words` package rule; `phrase_line` and `need_words` lines accept space-separated `control` ids |
| `.import-linter.ini` | The new forbidden contract (F.5) |
| `tests/unit/test_provenance_pins.py` | `ALLOWED` entries (F.5) |

### F.3 Job type rows (`training_manager.py:286-298`)

```python
    # A package written to the transfer folder (Datasets › Workspaces' Export…, Models'
    # Export with its workspace…), through `src.api.services.packages.start_export`.
    "package_export": JobType("package_export", "A package export", "No package export is running",
                              "scripts/export_package.py", "cancelled", resource=DATA),
    # A package read from the transfer folder (Datasets › Workspaces' Import package…).
    "package_import": JobType("package_import", "A package import", "No package import is running",
                              "scripts/import_package.py", "cancelled", resource=DATA),
```

Records, owned paths, cancel, reattach (`last_job`) and the Restart and Stop refusals (backend_control.py:127-149) need no new code. The job id regex admits `package_export` (training_manager.py:192).

### F.4 Polls

- **Datasets:** one fast listener, as today (sources_view.py:1529-1556, wired at datasets_page.py:771). It has three watches, its inputs are `location, view, *seens` and it has six outputs.
- **Models:** one slow listener (E.7).
- **No change to `shell.py`** and no new page timer.

### F.5 Import layering

**Placement.** The `layers` contract is unchanged, and each module sits where its imports allow:

| Module | Imports |
|---|---|
| `src.kg.package_format` | `src.config`, `src.utils` and `src.kg` |
| `src.evaluation.package_transfer` | `src.kg`, `src.models.bundle.record`, `src.utils` and `src.evaluation.workspace_check` |
| `src.api.services.packages` | above both |
| `src.webui.components.package_panel` | `src.api.services` and `src.webui` only, so the `webui-training` contract holds |

**New contract** (the structural D7 guard):

```
[importlinter:contract:packages-carry-no-evaluation-data]
name = Packages never import the registry, the report stores, the ledger, registration or uploads (D7)
type = forbidden
source_modules =
    src.kg.package_format
    src.evaluation.package_transfer
    src.api.services.packages
forbidden_modules =
    src.evaluation.cohort_registry
    src.evaluation.report_store
    src.evaluation.sidecar
    src.evaluation.registration
    src.api.services.uploads
allow_indirect_imports = True
```

*2026-12-02:* `src.api.services.uploads` left the forbidden list with the module itself: the browser upload is
retired by the owner's rule of 2026-12-01 (no file comes from a browser), and the contract's name no longer says
"or uploads" (`.import-linter.ini`). The other four forbidden modules stand.

**`test_provenance_pins.py::ALLOWED` gains:**
- `src/config/plain_data.py strict_json json.loads`: "not a provenance input, a record read before any answer shows it";
- `src/kg/package_format.py read_manifest hashlib.sha256`: the record's own bytes, its identity for the job;
- `src/kg/package_format.py copy_member hashlib.sha256`: the chunk generator's digest compare;
- `src/evaluation/package_transfer.py _read_back file_sha256`: a member written to a drive, compared with its copy;
- `read_import_records` goes through `strict_json`, so it adds no site.

### F.6 Lanes, order and file ownership

All lanes start at once from this spec on the integrated R12 head, after the upload retirement. Each codes against the signatures above.

- A file is edited by one lane at a time. A hand-off happens only after the owner merges.
- Every lane runs its related tests and `lint-imports`.
- No public name merges without its production caller (A22).
- **Merge order: P1 → P2 → P3 → P4 → P5 → Integration.**

| Lane | Owns | Deliverable |
|---|---|---|
| **P1 format** | `src/config/plain_data.py`, `src/evaluation/cohort_registry.py` (the import only), `src/utils/fingerprint.py`, `src/utils/file_modes.py`, `src/kg/package_format.py`, `.import-linter.ini`, `tests/unit/test_provenance_pins.py` (its rows), `tests/unit/test_package_format.py`, `tests/unit/test_open_regular.py`, additions to the `file_modes` and `plain_data` tests | The format, the opener and the names, with every hostile-record test |
| **P2 settings** | `src/config/deployment_settings.py`, `src/config/server_settings.py`, `src/utils/settings_store.py`, `src/utils/deployment_view.py`, `src/webui/components/workspaces.py`, `src/webui/components/renderers.py` (the `REASONS` and `_NOTICE_*` block only), `src/webui/components/data_locations.py` (row states), `scripts/probe_deployment.py` (`_M5_SETTINGS`, one line), both deployment guides (setting rows), `docs/CONFIG_AUTHORITY.md`, and tests `test_server_settings.py`, `test_source_settings.py` (kept-apart words), `test_settings_store.py`, `test_deployment_view.py`, `test_webui_data_locations.py` | The Transfer folder, end to end in Settings |
| **P3 transfer** | `src/kg/acquire.py`, `src/kg/source_store.py`, `src/kg/workspace_build.py`, `src/evaluation/package_transfer.py`, `scripts/export_package.py`, `scripts/import_package.py`, `src/api/services/training_manager.py`, `test_provenance_pins.py` (its rows, after P1), and tests `test_package_export.py`, `test_package_import.py`, `test_acquire_sources.py` (additions), `test_job_slots.py`, `test_workspace_build*.py` (`need_bytes`) | Both jobs, runnable by hand |
| **P4 service** | `src/api/services/server_lists.py`, `src/api/services/packages.py`, `src/webui/components/data_locations.py` (`HOLDS` and the own-disk line, after P2), and tests `test_server_lists_packages.py`, `test_packages_service.py`, `tests/integration/test_package_round_trip.py` | List, preview, check, start, and the CPU round trip |
| **P5 GUI** | First, the static mockup and its self-checked README in `docs/working/packages/mockups/` (skill §12, never called accepted without the owner). Then `package_panel.py`, `datasets_page.py`, `build_form.py`, `sources_view.py` (after the upload-retirement lane), `models_page.py`, `model_list.py`, `renderers.py` (after P2), `tests/fixtures/datasets_states.py`, a Models states fixture, `test_webui_packages.py`, `test_webui_models_export.py`, the pins in `test_webui_datasets.py` and `test_webui_sources.py`, and the guides' GUI paragraphs (after P2) | The three surfaces |
| **Integration** | `docs/ARCHITECTURE.md`, `docs/working/packages/SPEC.md` (this spec as built, with dated deviations), the UI ledger rows, BACKLOG 33 and related rows | Runs once: screenshots and the full suite |

---

## G. Tests

Every test of a new guard must fail against a deliberately broken variant of that guard. The lane records that as evidence.

### G.1 Unit tests per module

**`test_package_format.py`**
- A round trip: `parse_manifest(encode_manifest(m)) == m`, and the bytes are canonical.
- Format strings: `shepherd-package/2` reads `newer`; `"shepherd-package/1 "` reads `unreadable`.
- 1,000,000 bytes read; 1,000,001 bytes are refused before `json.loads` (`tests/fixtures/opens.py`).
- Each refused by name: not UTF-8; a BOM; `NaN` and `Infinity`; a duplicate key at the top and nested; a lone surrogate `"\ud800"` (the value is never echoed); 10,000-deep nesting (no `RecursionError` escapes); unknown, missing and wrongly typed keys (`true` as a size); a 63-hex or uppercase digest; 2,001 members.
- **Paths refused:** absolute; `..`; a backslash; an empty part; a leading dot; each of `" * : < > ? |`; a trailing dot or space; `con`, `aux.json`, `LPT1`; 6 components; 241 characters; case twins; an unknown top. Also `runs/gatv2/r/config.yaml`, `runs/gatv2/r/graph_split.pt`, `runs/gatv2/r/checkpoints/evaluations.json`, `workspace/notes.txt`, `registry/x` and a layout outside `RUN_LAYOUT_KEYS`.
- **Cross-checks:** the fingerprint against the manifest member; a source name not canonical; a role twice; `contents` and runs disagreeing; a checkpoint entry without its member; a fixture flag without its files.
- **`scan_package`:**
  - each state;
  - a link as the last component and as a middle directory (`workspace/` linked out);
  - a FIFO and a socket member: no block, under a 2 s guard;
  - a directory where a file is listed;
  - a missing file and a truncated file (half copied);
  - extra files and `._kg.json` are never opened (`opens` fixture);
  - `hashlib.sha256` is called once (the record).
- **`copy_member`:**
  - a digest mismatch leaves no target;
  - a file growing past its size, or short of it;
  - a FIFO is refused without blocking;
  - `O_NOFOLLOW`;
  - an `advance` count.
- **`package_name_problem`** (a table), and the import record written then read, with an unreadable record skipped.

**`test_open_regular.py`**
- A final link is refused.
- A linked parent leaving `within` is refused (`ReadOutside`).
- A FIFO is refused at once; `/dev/null` and a directory are refused.
- A hard link is accepted.
- `follow_links=True` keeps the import folder's inside links.

**`test_package_export.py`** (CPU)

*Fixtures:* a workspace built from `tests/fixtures/sources/` by `build_workspace`, and runs bound to its digests (`tests/fixtures/trained_children.py`).

- **What goes in:**
  - The exact allow-list per kind. Planted `config.yaml`, `graph_split.pt`, `runtime.json`, `graph_view.json`, `final_metrics.json`, `evaluations.json`, `*.lock`, `reports/` and a legacy `checkpoints/` are absent and never opened.
  - **D7:** every opened path lies in the allow-list's sources (`opens` fixture).
  - Ancestors are included. The chain stops at a parent in another workspace.
  - Every member is byte-identical to its source.
- **Refused:**
  - a workspace failing `verify_workspace`;
  - a file whose record is not `model`;
  - a checkpoint recording another `split_manifest`;
  - a run name with `:`;
  - a store file with one byte flipped in place (DS-R3);
  - a checkpoint replaced between the read and the copy (a hook in the copy loop);
  - a log changed during the copy;
  - a run in `writing_run_dirs()`.
- **Drive:**
  - an injected read-back mismatch;
  - injected `ENOSPC`, `EFBIG`, `EROFS` and a changed `st_dev`, each turned into words;
  - in every refusal, staging is removed and nothing is published.
- **Commit:**
  - the record is the last file written;
  - no folder exists under the final name before the rename;
  - `os.fsync` is called for every member, the record and each directory;
  - `posix_fadvise(DONTNEED)` is called before the read-back;
  - a name appearing at the rename is never replaced;
  - SIGINT during the copy gives exit 130 and no staging;
  - SIGINT is held during the rename.

**`test_package_import.py`** (hostile packages are built by a fixture from a good one; see G.2)
- **New workspace:** the fingerprint is equal; `verify_workspace` passes; `workspace_build.json` is byte-identical.
- **Reuse:**
  - no second workspace; runs added; a missing fixture added;
  - an identical run is `already_here`;
  - a different run of the same name is refused before any run is published;
  - a differing fixture refuses gene runs by name.
- **Strict match:** a checkpoint recording another graph, another `split_manifest` or another `task_fixture` is refused. A `WRITTEN_BEFORE_SPEC` file is refused.
- **Run consistency:** a missing best-k sibling is refused.
- **Source refused:** a source refused by `verify_source` (for example `hp.obo` holding annotation rows) is `not_kept`, while the workspace and runs are added (exit 0).
- **Binding:** a record changed after the preview is refused.
- **Cancel:** a cancel in each stage keeps only what was committed. An orphaned child publishes nothing.
- **Order:** no `torch.load` runs before the digest compare (monkeypatched to fail); `torch.load` is called with `weights_only=True` only.
- **Receipts:** `server_file`, with locator `<pkg>/sources/<file>` and this server's `job_id`, `acquired_at` and `counts`.
- **Record:** the import record is written and is never read by a check.

**`test_acquire_sources.py`** (additions)
- An `expect_sha256` mismatch is refused at `received`, nothing is published, and the staging is gone.
- `adopted` is unchanged.
- A FIFO in the import folder no longer hangs.

**`test_server_lists_packages.py`**
- The four states.
- Dot entries and folders without a record are skipped and counted.
- A link entry is listed `unreadable` and never opened.
- The 50-entry cap.
- `resolve_package` refuses a path, `..` and an unlisted name, and scans again.
- Listing hashes nothing but records.

**`test_packages_service.py`**
- `check_export` and `check_import` field by field, in the same words the start refuses with (A14).
- `default_package_name`: the date, the task word, the 64-character cut, `-2`, and casefold collisions.
- Inputs are plain data, and every owned path passes `_owned_path_problem`.
- An Apply between resolution and start is resolved again (`start_from_one_reading`).
- `remove_leftovers` touches only ended records' paths that the rule admits.
- The live-run refusal.
- Each C.2 relation.
- "Everything in it is here already."
- `folder_facts.own_disk` with a patched `st_dev`.

**Settings (P2)**
- `transfer_directory`: unset, missing (`Setting.missing` is True only when nothing is at the path), not a directory, inside the repository.
- `KEPT_APART` both ways for all four keys, with the per-pair words.
- `check_data_location`, `all_settings`, `APPLY_GATES["transfer_dir"] == ("data",)`, the `FIELD_WORDS` row, the guide rows (`test_server_settings.py:506`), and `_M5_SETTINGS`.

**`test_job_slots.py`**
- Both rows are `DATA`, with their nouns in the Restart refusal.
- `writing_run_dirs` while a training runs.

**`test_webui_packages.py`, `test_webui_models_export.py`**
- **Words:**
  - every E.12 constant and E words pinned;
  - leads of at most 20 words and phrases of at most 5;
  - `help.budget_problems` for the two topics.
- **Behaviour:**
  - D8 is first in every handler, and a read-only request gets locks and no form;
  - a record whose package name, workspace name and run name hold `<img src=x onerror=1>` draws literal text;
  - Cancel sends the drawn job id;
  - a reopened page reattaches (A08);
  - `settle` and `opening_place` (a busy job wins, then the later-ended unfinished job of today, and Close is respected);
  - the Models aside hides the foot;
  - the slow poll does nothing off Models or with the slot idle;
  - the Watch poll hands a change only to the watch shown.
- **Screen:**
  - status marks per state (shape, word, class);
  - each fingerprint is drawn once per screen (`repeat_problems`).

### G.2 Hostile packages (each refused before any reader parses a member; nothing published)

| Package | Refused at | State or words |
|---|---|---|
| A member that is a symlink (to `/etc/passwd`, or into the registry) | `scan_package` | Not readable: it holds a link |
| `workspace/` itself a linked directory | `scan_package` | the same |
| A FIFO, socket or device member | `scan_package`; one swapped in later by `open_regular` | Not readable: it holds something that is not a file |
| A hard-linked member | accepted; the copy's digest decides | (a test documents it) |
| Extra unlisted files, including `._*` | ignored, never opened | — |
| A listed file outside the allow-list (`workspace/runs/x/config.yaml`, `checkpoints/evaluations.json`) | `parse_manifest` | Not readable: it lists a file this version does not take |
| A missing file; a half-copied (truncated) file | `scan_package` | ✕ Incomplete |
| A wrong digest at the right size | `copy_member` | "kg.json is not the file the package lists"; no reader called |
| A record over 1 MB | `read_manifest`, before parse | Not readable: its record is larger than 1 MB |
| A lone surrogate, NaN, a duplicate key, deep nesting | `strict_json` | Not readable, naming the field |
| An unknown key; another format | the schema; `format` | Not readable / Newer format |
| `..`, an absolute path, a backslash, `con.json`, `kg?.json`, a trailing dot, case twins | the path rule | Not readable: it lists a name a drive cannot hold |
| The fingerprint not equal to `split_manifest.json`'s listed digest | cross-check | Not readable: its record contradicts itself |
| A consistent record over a tampered `split_manifest.json` | `read_split_manifest(expected_sha256)` / `verify_workspace` | ✕ Not imported, with the reader's words |
| A weights-only checkpoint, or one recording another graph | `read_model_record` / `verify_training_record` | ✕ Not imported |
| A checkpoint holding a global the safe loader refuses | `read_checkpoint(weights_only=True)` | ✕ Not imported; never retried another way |
| Export names `con`, `Demo`, `a:b`, `demo.` | `check_export` | A.5's words |

### G.3 CPU end to end through the real runner

`tests/integration/test_package_round_trip.py` uses real child processes, with records open in a tmp state directory.

1. **Server A** (tmp roots):
   - get the four fixture sources through the real acquisition;
   - build a workspace with the real `build` job;
   - place a base and a disease child bound to its digests (`trained_children.py`).
2. **Export** `start_export(ExportForm(model=child, include_sources=True))` into a tmp "drive" and wait for `completed`. Then check:
   - the members equal the allow-list;
   - every digest equals its source;
   - `list_packages` reads `complete`;
   - no `.incoming` is left.
3. **Server B** (another environ with its own roots). `preview_import` says new dataset, 2 new runs, 4 sources to add. Then run `start_import` and wait. Then check:
   - the fingerprint is equal and every file is byte-identical;
   - `list_checkpoints` lists both runs with `trained_on_this_dataset` True and equal SHA-256s;
   - `list_family` shows the child under its base;
   - `source_store.resolve` gives the four digests, and the Sources view reads "From a package";
   - serving's checks pass on CPU with no GPU lock (`verify_workspace` and `verify_training_record` over `GRAPH_ARTIFACTS`);
   - `check_resume_parent` (run inside the test, as a script function) passes on the imported `last.pt`;
   - the import record exists;
   - no `.build-*` or `.incoming` is left.
4. **Preview again:** "Everything in it is here already", and the start is refused.
5. **One flipped byte** in the drive's `kg.json` fails the import. B's workspaces, store and staging are unchanged.
6. **A cancel held at the copy** (a held driver, as the build job test does) adds nothing and removes the owned paths.
7. **An Apply of `transfer_dir`** while an export runs waits, pending with the job's noun.

### G.4 Browser checks

**Mockup first,** with a self-checked README (skill §12).

**New states:**
- In `tests/fixtures/datasets_states.py`, the import states:
  - `pkg_no_folder`, `pkg_not_found`, `pkg_import_empty`, `pkg_import_own_disk`;
  - `pkg_import_one`, `pkg_import_several`, `pkg_import_new`, `pkg_import_same`, `pkg_import_taken`;
  - `pkg_import_run_conflict`, `pkg_import_incomplete`, `pkg_import_unreadable`, `pkg_import_newer`;
  - `pkg_importing`, `pkg_imported`, `pkg_imported_source_not_kept`, `pkg_import_failed`.
- In the same file, the export states:
  - `pkg_export_form`, `pkg_export_no_sources`, `pkg_export_own_disk`, `pkg_export_not_found`;
  - `pkg_exporting`, `pkg_exported`, `pkg_export_failed`, `pkg_export_cancelled`.
- In a Models fixture: `mp_export_form`, `mp_exporting`, `mp_exported`.

**Walks:**
- `test_every_datasets_state_at_every_layout_size_has_no_finding` and `test_every_page_of_every_state_has_no_layout_finding` at `LAYOUT_SIZES` (1850 × 960, 1280 × 720, stacked 1100 × 1050 and 1080 × 1920 included).
- Every state as a read-only viewer.
- `repeat_problems` at zero. For example, `pkg_import_same` shows the relation, not the fingerprint.

**Screenshots** at 1850 × 960 and 1280 × 720 for each new state, named in the ledger rows.

### G.5 Regression pins that must change

- **The poll pins:**
  - `test_webui_datasets.py:2215-2230`: the poll takes `Watch`es, with 6 inputs and 6 outputs;
  - `test_webui_sources.py:759` and `:1274`: the `data_job_poll` argument;
  - `test_webui_datasets.py:2244-2247`: the public-name list, which gains `Watch` and `stage_list_html`.
- **build_form's `settle` and `draw` visibility tests.**
- **Settings pins:**
  - Data locations' row count and order;
  - the kept-apart words (`grep "is kept apart from"`);
  - the `APPLY_GATES` table;
  - the guides' rows;
  - `CONFIG_AUTHORITY` tables.
- **Job and store pins:**
  - `test_job_slots.py`'s data-row listing and docstring;
  - the `ACQUIRED_WORDS` and `acquired_words` pins;
  - `test_provenance_pins.ALLOWED`.
- **Models pins:** the foot grid and `ModelList` fields.
- **`datasets_states.STATES`.**
- **Unchanged on purpose:**
  - `VIEWS` (test_webui_sources.py:724): no fourth view;
  - "From the import folder" for import-folder receipts;
  - `test_webui_datasets.py:570` (Use's line words).

---

## H. Risks

**Filesystem and drive:**

1. **FAT and exFAT are unverified** for `RENAME_NOREPLACE` (a fallback exists, file_modes.py:418-430), directory fsync (logged, never raised) and `place_new`'s claim-then-replace (no hard links). `fchmod` is avoided by design. A real-drive manual check goes on the GB10 and hospital acceptance sheet: export, eject, import on a second machine.
2. **A drive the desktop mounted** may refuse the service account (uid and umask). The form says so, and the guides say to mount it for the service's account or with a fixed mount point.

**Resources:**

3. **One data slot.** A long USB copy plus the read-back holds the data slot, so Get, Build and Restart wait. A hung USB in uninterruptible I/O can outlast the 110 s stop budget. Cancel is checked every 1 MiB.
4. **GB10 memory.** `verify_workspace` (211 MB `kg.json`) and the checkpoint loads in a data job compete with training. This is the same open decision as builds (BACKLOG.md:1425). Package jobs take no GPU lock.

**Trust and versions:**

5. **No signing,** by contract. Verification catches damage and misalignment, not a crafted package with self-consistent digests. The drive's custody is the trust boundary.
6. **Code-revision skew.** A stricter reader at the hospital may refuse what the lab accepted. The record names the exporter's revision, and the refusal is the reader's own words.

**Operations:**

7. **A different run with the same name** blocks an import. There is no in-app remedy, by design: nothing is renamed or replaced.
8. **Leftover staging.** An `.incoming/<job_id>` on a stick pulled while exporting from another server stays until someone deletes it on a desktop.
9. **The Datasets page's weight** (BACKLOG 88): the panel adds blocks and listeners. Measure the view switch before and after.

## Decisions the owner may want to know

These are repeated in `owner_decisions`.
---

## I. The owner's decisions of 2026-12-02

*Addendum of 2026-12-02, written on `wt/pk-int` at `22c32ac` (lanes P1 to P4 built and integrated, GUI lane P5
not built). Line numbers in this section are at `22c32ac`. Where this section and an earlier one differ, this
section is the design; I.0 lists each earlier text it amends. Deviations found while building it are recorded at
the top of this file, as before. Revised the same day for two reviews (findings S1 to S13 and PK2-UX-1 to
PK2-UX-14); I.11 answers each, and I.10 holds what only the owner can decide.*

**What it adds.** Two choices on Models' export form. A lineage record in every model package. Test results that
can travel, marked wherever they are shown as measured on another server. One integrity rule for every file a
package lists. Everything else stays as built.

**Minimal at the shared roots** (AGENTS.md, "A minimal change at the shared root cause"):

- One record format (`package_format`), still `shepherd-package/1`: two more required keys, one more top, one
  member-reading rule.
- One new module for evaluation data (`src/evaluation/package_results.py`). Every registry read and write goes
  through the registry's existing readers and writers. The registry gains one no-replace rename. A report's run
  directory gains one optional file, `imported.json`, and the usage history one entry kind.
- One family view (`server_lists.family_rows`) learns grey generations. No list, select or job ever sees them.
- One store scan (`report_store.scan_report_store`) reads the "measured on another server" mark, and the one
  shared read of it (`record_states`) carries it to every surface that shows a result: the ledger's views
  included.

### I.0 The decisions, and what each changes

**Decision 1 (lineage).**

> 「關於上游模型是否一并打包帶走的選擇權我覺得應該留給使用者，建議做checkbox（帶有“i”提示未打包上游可能的風險）。預設為打包上游，勾選可不打包上游。我在思考家族樹目前有沒有記錄文件可以一并打包進去，至少在模型管理那邊可以讀取並顯示反灰的家族樹，只有確實存在於server本地的模型是亮起并且可選。這個設計主要是方便匯入資料的使用者知道當前模型的家族來歷。」

As acknowledged: a box **Include the runs it was trained from**, ticked by default (a positive label: ticked carries
the ancestors). Its ⓘ says the risk, and the risk is also visible text when unticked. Every model package carries a
lineage record, and the target keeps every generation, carried or not. After import, Models › By family draws the
whole lineage: runs here lit and selectable, runs not here grey, "Not on this server", not selectable. Scope: the
ancestor chain only.

What it changes:

- Today nothing records lineage beyond each file's own parent (record.py:61-84; train_model.py:1576-1589). The
  package's `runs[].checkpoints[]` are "preview words only" (SPEC.md:463). A chain that stopped imports cleanly,
  and on the target its parent reads like a deleted one: ▲ "the parent run X (sha12) is not in a listed
  workspace" (server_lists.py:1029-1031; model_list.py:1677-1680). I.1, I.2.2 and I.4 replace that.
- A.7's claim that "the family tree, Continue and Branch need them" (SPEC.md:577) is too broad. Load and Test read
  the chosen file only. Branch uses that file's weights only (run_plan.py:864-905). Continue of the model needs an
  earlier run only when early stopping's best weights are in it (`_locate_best_weights`,
  src/utils/run_plan.py:1098-1162; checkpoint_payload.py:104-117). The A.7 row is amended below.

**Decision 2 (test results and test data).**

> 「測試結果是選取模型的重要參考依據，如果無法匯出的話，匯入資料的使用者，例如醫院那邊，很可能就被迫必須要在自己的本地重跑一輪test。我個人建議同樣加入checkbox（帶有“i”提示打包資料的風險和免責聲明，這部分資料安全管理是醫院和使用者要負責的事情）。默認不打包測試結果和測試資料，勾選可打包。」

As acknowledged: a box **Include its test results and test data**, unticked by default, on Models' export form only.
Its ⓘ leads with the risk and carries the disclaimer. A visible line says it whenever something will go. Contents:
the test results of every checkpoint in the package, and the data versions they were measured on. On import they
pass the registry's own verification and go into the target's results registry. With no usable registry there,
they are not added (▲) and the rest is imported. **Every surface that shows such a result marks it as measured on
another server** (I.5): Models › Results, Compare, the Test page, Models' Recorded results, the Diagnosis card, the
model list's rows, the read-only view and the loaded-model API.

The importing side's choice to leave them out (a box on the import form) is an owner question (I.10, Q3). The
design default, so building need not wait: the box, ticked (I.6.3).

What it changes: §0's "No evaluation or patient-level file can enter a package" (SPEC.md:351), decision row 15
(SPEC.md:379), A.7's registry row (SPEC.md:583), D.5's "The registry is never written" (SPEC.md:995), E.5's visible
note on the model form, E.7's note (SPEC.md:1255), E.10's "Holds no patient data and no evaluation data"
(SPEC.md:1294) and F.5's contract (SPEC.md:1529-1564). The ledger file stays "never" (SPEC.md:579): a target writes
its own by registration.

**Decisions 3 to 5.** Agreed as designed and unchanged: a different run of the same name stops the import (C.4,
SPEC.md:886-895); a source file this server cannot keep is ▲ and the import goes on (decision row 9, SPEC.md:373);
a transfer folder on the server's own disk is warned, not refused (decision row 7, D.2).

**Decision 6 (integrity).**

> 「沒有數位簽章，但是匯入的那些資料和檔案應該要能夠通過我們管綫原本就有的資料驗證，例如指紋、校驗等。如果有問題，則本次匯入算失敗，并且提示哪邊有問題。」

As acknowledged: any file whose fingerprint or checksum does not match fails the whole import. Nothing is added,
and the words name the file and the check. Boundary with decision 4: only an intact file (its digest matching)
that this server cannot keep is ▲ and skipped.

What it changes. Today a source file whose bytes are not the record's is only "not kept" ▲
(acquire.py:453-459, :489; package_transfer.py:1165-1168; import_package.py:137, :176-179). Several members are
never read at all: source files already kept here or with no folder set (package_transfer.py:1132-1153), and in an
import into an existing workspace its workspace files, a fixture already here and runs already here
(package_transfer.py:1359-1374, :1411-1422, :1207-1223). Two fingerprint checks the exporter makes are never made
on import: a source must be one the workspace's dataset record names (export: package_transfer.py:705-718; import:
the record `verify_workspace` returns is dropped, `_record` at :1292 and :1360), and an existing workspace's
package files are never compared with the digests its split manifest binds (:1359-1366). §0 import step 1 ("Copies
every listed file into staging … hashing it against the record", SPEC.md:340) and A.6's "Every copy is hashed"
(SPEC.md:565) hold only for members that are copied. I.3.2 makes both true for every member and adds the two
fingerprint checks.

**Earlier text amended.**

| Where | Was | Becomes |
|---|---|---|
| §0, What always holds (SPEC.md:351) | "No evaluation or patient-level file can enter a package. An allow-list and a lint-imports contract enforce this." | "No evaluation or patient-level file enters a package unless the operator ticks **Include its test results and test data** on a model's export. Then only the test results of the checkpoints it carries go, with the data versions they were measured on, through one module (`package_results`). The allow-list, a record cross-check and the import guards keep everything else out (I.7.2)." |
| §0, Import step 1 (SPEC.md:340) | "Copies every listed file into staging the server owns, hashing it against the record." | "Hashes every listed file against the record once, before anything is copied (I.3.2). Then copies what it adds into staging the server owns, hashing it again." |
| §0, Import step 2 | the existing checks | adds "the sources against the workspace's dataset record, an existing workspace's files against its split manifest, and the registry's readers for test results" (I.3.2, I.3.3) |
| §0, Import step 3 | publishes | adds "then the test results, by the registry's no-replace rename, each with its mark, and the registration of those it added" (I.3.6) |
| §0.1 row 6 (SPEC.md:370) | read-back of members | "… and of the package record itself" (I.2.4) |
| §0.1 row 9 (SPEC.md:373) | "Sources, then the workspace, then the runs. A refused source is ▲ and the import goes on." | "Sources, then the workspace, then the runs, then the test results. A file whose bytes are not the record's, or that its workspace's own records do not name, fails the whole import. An intact file this server cannot keep is ▲, and the import goes on." |
| §0.1 row 13 (SPEC.md:377) | one `package-import-<job_id>.json` | "… which also keeps every generation of the model's chain, carried or not (I.1.7)" |
| §0.1 row 15 (SPEC.md:379) | "Allow-list plus a forbidden import contract" | "Allow-list, a record cross-check and the forbidden import contract. Evaluation data only through `src.evaluation.package_results`, imported only where a box is ticked or a record holds results (I.7.2)." |
| A.3, A.4 | `shepherd-package/1`, its keys and checks | I.1 (the format string stays) |
| A.7 ancestor row (SPEC.md:577) | "yes … The family tree, Continue and Branch need them." | "With **Include the runs it was trained from**, ticked by default. Left out, they travel as lineage only and show grey there. The model itself loads, tests and branches without them. Continue, Branch and Fine-tune from those runs need them there. Continue of the model needs them only when its best weights are in one, and the form says so." |
| A.7 registry row (SPEC.md:583) | "Registry versions, reports, rank files, import-folder case files: never" | two rows, I.1.3 |
| C.2, C.3, C.6 | | I.3, I.4 |
| D.5 (SPEC.md:995) | "The registry is never written." | "An import that adds test results writes the registry: its own `<registry>/.incoming/<job_id>`, removed on every way out, then no-replace renames and registrations. `APPLY_GATES[KEY_REGISTRY]` gains `"data"`." |
| E.2, E.3, E.5 (model form), E.7, E.10, E.12 | | I.6 |
| F.1, F.2, F.5, F.6 | | I.7 |
| G.1 to G.3 | | I.8 |
| H.5 (SPEC.md:1831) | no signing | adds "Carried results are the exporting server's claims, checked for consistency, never measured again." |

**New decision rows** (continuing §0.1's table):

| # | Question | Decision | Why |
|---|---|---|---|
| 20 | Ancestors on Models' export | A box, ticked by default. Left out, they travel as lineage only, and the form says what that costs. | Owner, 2026-12-02 (1) |
| 21 | Where the lineage lives | In the package record (`lineage`), then in the target's import record, every generation. Never in a run directory. | Decision row 13: no new file in run directories |
| 22 | Test results on Models' export | A box, unticked by default. With it, each carried checkpoint's kept reports and the data versions they were measured on. | Owner, 2026-12-02 (2) |
| 23 | Integrity at import | Every listed member is hashed once, before anything is copied. Sources are checked against the workspace's dataset record, an existing workspace's files against its split manifest. A mismatch fails the import and names the file and the check. | Owner, 2026-12-02 (6) |
| 24 | Where "measured on another server" lives | `imported.json` beside the report, written before the run is published, read by the store's scan. The usage history keeps the event. | A mark that a reader of one file can lose is no mark (I.5) |
| 25 | Registration on import | Only of results this import added, that the exporter had registered, through registration's own deployment-registry check. | Registration stays this server's act on its own results (I.3.6) |

### I.1 The format

#### I.1.1 The format string stays `shepherd-package/1`

A new key needs a new format string only where a reader of the old keys exists: the key sets are exact
(SPEC.md:484; package_format.py:387-396). None does. The package code is on worktree branches only
(`git branch -a --contains 0469a63` lists `wt/pk-*` alone); P5, the GUI, is not built; this addendum's lanes merge
before it (I.7.3). A `shepherd-package/1` record without the new keys exists only in tests.

**Decided:** `lineage` and `results` become **required** keys of `shepherd-package/1` (`[]` and `null` when
empty), and `lineage` a required key of `shepherd-package-import/1`. One writer, one reader, no format branch.
`shepherd-package/<n>` with n > 1 still reads `newer` (package_format.py:165, :507-511). If a build holding P1 to P4
is deployed anywhere before Q1 merges, Q1 renames both to `/2` instead and says which build that was; nothing
else in this section changes.

#### I.1.2 The record's new keys

| Key | Shape | Used for |
|---|---|---|
| `lineage` | a list of at most `LINEAGE_MAX` (32) generations, **base first**, each `{"layout", "run", "task", "stage", "operation", "family_id", "dataset_fingerprint", "parent_run", "parent_sha256", "files", "checkpoints": [{"file", "sha256"}]}` | The runs the model was trained from that the package does **not** carry. A carried run is described by its `runs` entry, so each generation is said once in the package. `[]` for a workspace package and for a model whose ancestors all travel and end at a base. |
| `results` | `null`, or `{"versions": [{"label", "kind", "manifest_sha256"}], "reports": [{"label", "run_id", "report_sha256", "checkpoint_sha256", "registered"}]}` | The test results that travel. `null` when the box is unticked or nothing was found. |

Value rules, as for every other key (A.4 step 6):

- `layout` in `RUN_LAYOUT_KEYS`; `run` a name `fat_name_problem` passes; text at most 200 characters.
- Digests are 64 lowercase hex: `dataset_fingerprint` and `parent_sha256` may be null.
- `files` is the number of `.pt` files the run held (an `int`, not a `bool`, at least `len(checkpoints)`).
- `checkpoints` holds 1 to `LINEAGE_FILES_MAX` (16) entries: first the files the generation under it names as its
  parent, then `last.pt`, then the rest by name. `files` keeps the count of all.
- `kind` in `RESULT_KINDS`; `label` passes `package_name_problem` (A.5); `run_id` fully matches `RUN_ID_PATTERN`;
  `registered` is a `bool`.

What the generation fields are, on the exporter: a `CheckpointItem`'s `architecture`, `run`, `task`,
`learning_stage`, `operation`, `family_id`, `dataset_fingerprint`, `parent_run` and `parent_sha256`
(server_lists.py:232-340), the last two of the run's topmost file. **When it was trained** is the run directory's
name, as everywhere else (`renderers.run_words`, renderers.py:1823). That time is the exporter's local clock with
no zone (checkpoint_paths.py:286), so it is never compared with a UTC time.

#### I.1.3 The allow-list, per form choice

`TOPS` gains `"results"`. Paths stay within 5 parts and 240 characters (package_format.py:147-149), so the
registry's layout is flattened.

| Member | Workspace package | Model package, boxes as default (ancestors ☑, results ☐) | Ancestors ☐ | Results ☑ |
|---|---|---|---|---|
| `workspace/…` (8 bound, build record, fixture) | yes | yes | yes | yes |
| `runs/<layout>/<model run>/…` | no | yes | yes | yes |
| `runs/<layout>/<ancestor run>/…`, same workspace | no | yes | **no**: in `lineage` | as the ancestors box |
| `sources/<canonical name>` | with its box | with its box | with its box | with its box |
| `results/<label>/<version file>` | **never** | no | no | yes, for each version a carried report was measured on |
| `results/<label>/<run_id>/report.json` and `ranks.json` or `scores.bin` | **never** | no | no | yes, for each kept report of a carried checkpoint |
| Record key `lineage` | `[]` | the generations above the carried chain | every ancestor | as the ancestors box |
| Record key `results` | `null` | `null` | `null` | the block |

`<version file>` is one of `VERSION_FILES` (I.1.6). A version folder holds only the files its own `cohort.json`
binds in the version (I.3.3, check 2). A run's `imported.json` (I.5) is on no row: it never travels.

A.7's registry row (SPEC.md:583) becomes two rows:

| Member | Workspace package | Model package | Why |
|---|---|---|---|
| A data version (`cohort.json` and its kind's files) and the kept reports of a carried checkpoint, with each report's ranks or scores | never | only with **Include its test results and test data** | Owner, 2026-12-02 (2). Each is checked by the registry's own readers on both sides (I.2.3, I.3.3). |
| A supplied version's case source (`sources/<sha>.json`), import-folder case files, `evaluations.json`, the usage history, investigation notes, `imported.json`, lock files | never | never | Not part of a result's identity, or this server's own record. The target writes its own ledger, usage and marks. A supplied version's source also holds the cases it excluded (cohort_registry.py:1089-1095), which were never measured. |

#### I.1.4 Caps (A.4 step 8)

| Member | Cap |
|---|---|
| `results/<label>/cohort.json`, `results/<label>/<run_id>/report.json` | `RESULT_RECORD_MAX_BYTES` = 16 MB: each is read whole by its reader (`read_once`, report_store.py:183) |
| every other `results/` member | `MEMBER_MAX_BYTES`, as any other member |
| lineage | at most 32 generations, each 1 to 16 checkpoint entries |
| the record | 1 MB and 2,000 files, unchanged (package_format.py:106-107) |

The exporter refuses what would pass none of these, by name (I.2.5).

#### I.1.5 Cross-checks (A.4 step 9 gains these)

Each failure reads "its record contradicts itself", followed by its place in brackets (I.3.7): key names and list
indexes only, never a value, for example "(lineage[2] does not follow lineage[1])".

1. A workspace package has `lineage == []` and `results == null`.
2. Lineage: no two generations share `(layout, run)`, and none is a carried run.
3. Lineage links: for each generation after the first, `parent_run` is the previous generation's `run`, and
   `parent_sha256` is among its checkpoint digests.
4. The junction: when `lineage` is not empty, exactly one carried run has checkpoints naming a parent run that is
   not carried. Each of its checkpoints that names a parent names `lineage[-1].run` and one of its digests.
5. Results: `reports` is not empty. Each report's `label` is a listed version, and `(label, run_id)` is unique.
6. Each report's `run_id` 12-hex part (`RUN_ID_PATTERN`, group 1) is `checkpoint_sha256[:12]`, and
   `checkpoint_sha256` is the digest of a listed checkpoint of a carried run.
7. Each report has `results/<label>/<run_id>/report.json` listed with digest `report_sha256`, and exactly one of
   `ranks.json` and `scores.bin` beside it.
8. Each version has `results/<label>/cohort.json` listed with digest `manifest_sha256`. **Every `results/` member
   belongs to a listed version or report, so a record whose `results` is `null` lists no `results/` member at
   all.** This is the reader-side half of "unticked keeps evaluation data out" (I.7.2): `_member_kind` is one
   allow-list for every record (package_format.py:322-347), and this check closes it per record.

#### I.1.6 Names restated in `src.kg`, each pinned

`src.kg` may not import `src.evaluation` (layers, `.import-linter.ini:20-34`). As `_PACKAGE_NAME` restates
`SPLIT_NAME` (package_format.py:140-142), `package_format` restates these, and `test_package_format.py` pins each
equal to its source:

| Name in `package_format` | Value | Source |
|---|---|---|
| `VERSION_MANIFEST_FILE` | `"cohort.json"` | `cohort_registry.VERSION_MANIFEST` (cohort_registry.py:271) |
| `VERSION_FILES` | `cohort.json`, `samples.json`, `pairs.bin`, `split_manifest.json`, `task_fixture.json`, `task_fixture_samples.json` | cohort_registry.py:271-284 |
| `REPORT_FILE` | `"report.json"` | cohort_registry.py:296 |
| `OUTPUT_FILES` | `ranks.json`, `scores.bin` | cohort_registry.py:294-295 |
| `RESULT_KINDS` | `supplied`, `kg_edges`, `generated` | `VERSION_KINDS`, cohort_registry.py:251 |
| `RUN_ID_PATTERN` | `[0-9]{8}T[0-9]{6}Z-([0-9a-f]{12})-[0-9a-f]{8}` | cohort_registry.py:303 |

#### I.1.7 The import record keeps every generation

- **Format:** `shepherd-package-import/1`, whose keys (C.6, package_format.py:880-884) gain the required
  `"lineage"`: **every generation of the model's chain, from its base to the model's own run, carried or not**,
  base first, at most the nearest `LINEAGE_MAX`. Each is I.1.2's shape plus `"carried": bool`.
  - A carried generation (`true`) is written from what this server read at step 3: `_Facts.entry` of each of its
    checkpoints (package_transfer.py:340-360), which step 3 requires to equal the record's words (I.3.2), and the
    package's fingerprint as its dataset. Its digests are confirmed by bytes read here.
  - A generation of the package's `lineage` (`false`) is copied as its record lists it: the exporter's claim.
  - A workspace package's record has `"lineage": []`.
- **Why every generation:** a carried run deleted here later is then still drawn, grey, and the runs above it are
  not lost (I.4). Rule 1 of I.4 keeps it lit while it is listed.
- **Written:** as today (package_transfer.py:1304-1308, :1450-1455). Encoded at `reading` with the longest states
  (review P3-R4, package_transfer.py:1241-1261), from the record's own words, which step 3 then requires the bytes to
  match. So a record it cannot hold refuses before anything is kept.
- **Cap:** raised from 64 kB (package_format.py:192) to `MANIFEST_MAX_BYTES`. It holds at most what its package
  record held.
- **Read:** `read_import_records` reads it by its exact keys and skips anything else (package_format.py:944-976).
- **Test results are not listed in it.** Their outcome is the job's progress items, each run's `imported.json` and
  the usage history (I.3.6). A new workspace's import record is written in staging, before the results are published
  (package_transfer.py:1303-1308), so it could not say their outcome truly.

#### I.1.8 Older servers and A/B slots

"Older" means a build without this addendum: today's deployments (R12 and before), or a rollback slot of one.

| What | On an older server or slot |
|---|---|
| Any package | A server without package code reads none. (No build reading only today's `/1` keys was deployed: I.1.1.) |
| A data version or report published by an import | Ordinary registry files, read as any other. **The result reads as measured here: the older scan reads only `report.json`** (report_store.py:441-522), so `imported.json` is ignored, harmless and unread. |
| A ledger record an import registered | Read as any other registration. No mark. |
| A usage entry of kind `imported` | Drawn by the Usage table's generic branch as "imported" (models_page.py:1663-1664); the usage reader takes any kind line by line (report_store.py:613-652). |
| An import record with `lineage` | A build without package code never reads it. |

**Rollback note** (for the deployment guides at Integration): after rolling back to an older slot, results
imported on the newer one are shown without "Measured on another server". Rolling forward shows the mark again:
nothing was rewritten.

### I.2 Export

#### I.2.1 The two boxes and the plan

`ExportForm` gains `include_ancestors: bool = True` and `include_results: bool = False`.

- `ExportForm.from_inputs` reads `include_ancestors` as `inputs.get("include_ancestors") is not False`, so a job
  recorded before the box existed refills ticked (today's behaviour). It reads `include_results` with `is True`, as
  `include_sources` (packages.py:252-262).
- **The plan holds no choice** (reviews P4-R5 and NF-1, SPEC.md:290-308): `ExportPlan` gains `ancestor_runs`,
  `ancestor_files`, `ancestor_bytes`, the lineage parts (I.2.2), `best_weights_in` (below) and `results` (I.2.3).
  `total_bytes` and `need_bytes` take the form's choices as keywords: `need_bytes(include_sources,
  include_ancestors=True, include_results=False)`. The defaults keep every existing caller's need
  (packages.py:307-325).
- **Results are read only when ticked.** `plan_export` reads the registry only when `form.include_results`.
  `check_export` plans again when the form asks for results its plan did not read, so a plan reused for a form
  never under-counts (the NF-1 rule). A form's need line follows the same rule.
- **Where the chosen file's best weights are** (`best_weights_in`, PK2-UX-3). The listing already reads each
  record's best-k list from `callbacks.model_checkpoint` (`ListedCheckpoint.best_k`, checkpoint_paths.py:835-866,
  :1269-1292). It also reads `callbacks.best_weights_source` the same way: `ListedCheckpoint.best_weights`, the file
  it names and its digest when its kind is `file`. `CheckpointItem` gains `best_weights_run`: the run key that file
  resolves into when it is another run directory (`resolve_recorded_file`, as `_locate_best_weights` resolves it,
  src/utils/run_plan.py:1146). `ExportPlan.best_weights_in` is that run when it is an ancestor the box can leave out,
  or one in another workspace. The form says it (I.6.1).
- `check_export` gains the problem key `results`: "Needs a results registry" (unset), the registry's own problem
  (refused), or "The package would list more than 2,000 files. Leave out its test results or the runs it was
  trained from." (`MAX_MEMBERS`).
- `start_export` passes `--run` for the model's run, and for each ancestor run only when `include_ancestors`
  (packages.py:658-659). The child needs no flag for the box: a name that leads into a run it does not carry is
  not judged (`_run_problem`, package_transfer.py:363-384).

#### I.2.2 The lineage: how it is found

`packages._chain` (packages.py:449-485) walks the family view of one listing. It goes on past the workspace:

1. **In the workspace:** as today. Each run it passes is an ancestor run (carried with the box, else a generation).
2. **In another listed workspace** (`row.parent_state == "elsewhere"`, `row.parent_workspace`): it lists that
   workspace once (`list_checkpoints`, `list_family`; server_lists.py:770-800, :1095-1123) and goes on there. Each
   workspace is listed at most once. These runs are generations, never carried: a package carries one workspace.
3. **Grey on this server** (`row.parent_state == "recorded"`, I.4): the row's grey chain is added as it is,
   base first. An imported model exported again keeps its history, as a claim of the package it came in.
4. **It stops** at a base (no parent), at a parent unavailable here (its link stays in the topmost generation's
   `parent_run` and `parent_sha256`), at 32 generations (the nearest 32 are kept), or at a run already seen.

Each run becomes one generation from its `CheckpointItem`s (I.1.2). `ExportPlan.lineage(include_ancestors)`
returns the generations to record: the in-workspace ancestors when unticked, then those found beyond. The plan
reads nothing new: every fact is in the listings it already holds (packages.py:456) or in another workspace's
listing.

`base_elsewhere` (packages.py:268-272) stays, for the form's words.

#### I.2.3 The test results: what is gathered

`src/evaluation/package_results.py`:

```python
def gather(registry: Path, checkpoints: Mapping[str, Path], *,
           binding: Optional[Tuple[Mapping[str, str], str]] = None) -> Gathered
def check_result(version, report: Path, *, report_sha256: Optional[str], checkpoint_sha256: str,
                 binding: Optional[Tuple[Mapping[str, str], str]]) -> Dict[str, Any]
```

**`check_result` is the one check of a kept result**, which `gather` (export) and `stage` (import, I.3.3) both
call, so the importer refuses nothing the exporter let travel (the rule of package_transfer.py:23-24). In order:

1. `read_report(report, expected_sha256=report_sha256)` (report_store.py:167) and `build_record` (sidecar.py:696).
2. Its `checkpoint_digest` is `checkpoint_sha256`, and its run id is named for it (registration.py:619-629).
3. Its version block equals `cohort_version_block(version)` (cohort_registry.py:3173), the rule registration keeps
   (registration.py:596-614).
4. Its output (`ranks` or `scores`) is the file and digest the report names (measure_scorer.py:1540-1548).
5. With `binding` (`bound`, dataset record digest): `verify_cohort_binding(version.manifest, bound, digest)`
   (cohort_registry.py:3127-3160), the measurement's own R3 comparison.

`checkpoints` maps each carried checkpoint's digest to its resolved file. For each version `list_versions` reads
(cohort_registry.py:3046):

1. **Its runs, by name only.** `list_report_runs(version)` (cohort_registry.py:3076, reads no file). A run whose id
   is named for none of the carried digests (`RUN_ID_PATTERN` group 1 against `sha256[:12]`) is never opened.
2. **Each run named for a carried checkpoint:** `check_result`.
3. **Its version:** `kept_contents(version)` must read `VERIFIED` (cohort_registry.py:3566). The version's files
   are its `cohort.json`, at `version.identity.sha256`, and the files it binds, at the digests it names.
4. **Registered or not:** the ledger beside the checkpoint's resolved path (registration.py:355-360), read with
   `sidecar.read_ledger` (sidecar.py:579). `registered` is true when `sidecar.find_run` (sidecar.py:1091) finds a
   record of that run, cohort and checkpoint whose `source_artifact_digest` is the report's digest. A ledger that
   cannot be read leaves `registered` false, logged.

**Who passes `binding`.** The child passes the `bound` digests and the dataset record `_checked_workspace` already
verified (package_transfer.py:589-609, `verify_workspace`'s return), so a result the target would refuse at its
binding check never travels. The service's plan passes none: it hashes no workspace file, and a kept report bound
to another graph means the workspace changed after it was measured, which the measurement's own R3 check otherwise
excludes. The child's count is therefore final, and its Done line says what stayed (I.6.1).

**What stays, and why** (`Gathered.staying`, by cause): `unchecked`, a report or version that fails `check_result`
or check 3, counted after it is read; `not_kept`, a ledger record of a carried checkpoint whose report the registry
does not keep, counted and never read. The form says each cause in its own words (I.6.1). (A `--split` report is
neither in the registry nor in the ledger (sidecar.py:762-771), so `gather` never sees it and counts nothing for it.)

`Gathered` holds the `Results` block, one copy per member (its package path, source, the registry as `within`,
size, and the digest its reader gave), the bytes per checkpoint (so the form's bytes follow the ancestors box) and
`staying`.

#### I.2.4 The child

Command line (B.1 step 5) gains:

```
scripts/export_package.py … [--lineage JSON] [--results --registry DIR]
```

- `--lineage` is `package_format.encode_lineage(plan.lineage(include_ancestors))`: compact JSON. With I.1.4's caps
  it stays under 100 kB, below Linux's 128 kB limit for one argument. The child reads it with `parse_lineage`, the
  record's own rules. Recorded `inputs` gain `include_ancestors`, `include_results` and `registry`, not the
  lineage.
- `--results --registry DIR` only when ticked. The registry is the one in effect, resolved once by the service.

Stage `checking` gains, after the runs (package_transfer.py:824-845):

- **The junction, by bytes.** The child read every carried checkpoint (`_read_model`). With a lineage, the
  carried root's parent (`_Facts.entry.parent_run`, `parent_sha256`) must be `lineage[-1]`'s run and one of its
  digests. Otherwise: "the lineage given does not meet the run 20261128-101500_base_ab12cd." (reason `usage`).
- **The results** (with `--results` only): `package_results.gather(registry, <carried digests>, binding=(bound,
  record digest))`. Their copies join the list after the sources: copied by `copy_member` against their readers'
  digests, read back like every member (`_read_back`, package_transfer.py:777-792).

Stage `publishing` gains **the record's read-back** (decision row 6). After `publish_bytes` writes the record
(package_transfer.py:894), `drop_cached(record)`, then `scan_package` (package_transfer.py:903), whose
`manifest.sha256` must equal the digest `publish_bytes` returned. Otherwise, the existing "the drive did not keep
the package as written." (package_transfer.py:905).

#### I.2.5 Words (B.5 gains)

| Cause | Words, after "Not exported: " |
|---|---|
| A version label a drive cannot hold (A.5) | "the data version demo. has a name a drive cannot hold, and a data version is never renamed. Leave out its test results." |
| A results member over its cap | "the report of run 20261201T074400Z-3f2a9c1d0e4b-a1b2c3d4 is larger than a package takes." |
| A kept result changed while copied | "the test results of 20261201T074400Z-3f2a9c1d0e4b-a1b2c3d4 changed while they were copied." |
| The lineage does not meet the runs | "the lineage given does not meet the run 20261128-101500_base_ab12cd." |
| More than 2,000 files | "the package would list more than 2,000 files." |

### I.3 Import

#### I.3.1 The steps, in order

| Step | Stage | What | A refusal |
|---|---|---|---|
| 1 | `reading` (bytes) | Device; record read and bound to the preview's digest; `scan_package` complete; the import record encodable; **every listed member hashed** (I.3.2) | Fails the import. Nothing is added. |
| 2 | `workspace` | As built (package_transfer.py:1283-1299, :1349-1422), plus **the sources against the dataset record** and, into an existing workspace, **its files against the split manifest** (I.3.2) | Fails. Nothing is added. |
| 3 | `models` | As built, plus the record's words against the bytes and the lineage junction (I.3.2) | Fails. Nothing is added. |
| 4 | `results` (new; bytes) | With `--registry` (the import box ticked and a usable registry, I.3.5): copy into `<registry>/.incoming/<job_id>`, check with `check_result` (I.3.3), judge against the registry (I.3.4) | A check's refusal fails. Nothing is added. A version or run this registry cannot keep is ▲. |
| 5 | `receiving`, `checking` | Sources acquired, as built (package_transfer.py:1125-1170). A received digest other than the record's fails. | Other refusals are ▲ (decision 4). |
| 6 | `publishing` | Workspace or runs, the import record, then `PUBLISHED`, as built | As built |
| 7 | after `PUBLISHED` | The results committed (I.3.6) | ▲ each, with words. Exit stays 0. |

`IMPORT_STAGES` (package_transfer.py:198) becomes `("reading", "workspace", "models", "results", "publishing")`.
Step 4 runs inside `write(staging)` for a new workspace (before `_import_sources`, package_transfer.py:1303), and
before `_import_sources` for a reused one (package_transfer.py:1426). So a refused result adds nothing at all, as
P3 made a refused run add nothing (SPEC.md:28-35).

**The results staging is removed on every way out** (S6). `_import_package` opens
`package_results.owned_staging(registry, job_id)`, a context manager, around everything from step 4 to step 7
(around `write_and_publish` for a new workspace). Its exit removes `<registry>/.incoming/<job_id>` and
`<registry>/.incoming` when empty, whatever the way out, as the export's and a reused workspace's stagings are
removed (package_transfer.py:918-927, :1458-1466). A runner job also lists it among its owned paths
(training_manager.py:483-504, removed after any end but completed, :2602, :2646); a run by hand relies on the
context. `scripts/import_package.py`'s "What it owns" (:22-26) gains it.

#### I.3.2 Decision 6: one integrity rule for every member

**The rule.** Every member the record lists is read once and hashed against its listed size and SHA-256 before
anything is copied, acquired or published. A mismatch fails the import. This covers members this import does not
add: a source already kept here, sources with no source files folder, a reused workspace's package files, a
fixture already here, runs already here, and test results with no registry or left out. A damaged package is
refused as damaged, whatever it would have added.

**Where.** In `_read_package` (package_transfer.py:1038-1074), after the scan is complete and the record's digest
is bound, `_check_members(manifest, root, device, progress)` streams each member through
`package_format.check_member`. The device is checked before each member, as at :1082. Progress is in bytes, total
`manifest.size_bytes`.

**`check_member`** is `copy_member`'s twin that writes nothing. Both share one piece generator, factored out of
`copy_member` (package_format.py:854-870), and one opener (`open_regular`, no-follow, within the package). So a
link, a FIFO or a member growing past its size is refused the same way, by its package path (I.3.7). `copy_member`
keeps its checks as a defence: a drive that changes its bytes after the pass is still caught.

**The sources against the workspace's dataset record** (S2, the exporter's own check, package_transfer.py:705-718).
In stage `workspace`, for a new and a reused workspace alike, `_named_sources(record)` maps each role to the digest
the verified dataset record names: the same `named` map the export builds (:705-706), from the record
`verify_workspace` returned (kept, not dropped, at :1292 and :1360). Each `manifest.sources` entry must be named
with its digest. Otherwise the import fails before anything is acquired, reason `differs`: "sources/hp.obo is not
the source its workspace's dataset record names: its checksum (SHA-256) differs." A source the record names that
the package does not carry is not judged: the sources box may have left it out.

**An existing workspace's files against its split manifest** (S5). In `_reused_workspace`, after the target's own
`verify_workspace` and the fingerprint check (package_transfer.py:1359-1366): each listed `workspace/<name>` whose
name is one of the eight bound files must carry the digest `digests[name]` this server's read returned, which the
same split-manifest bytes bind. Otherwise, reason `differs`: "workspace/kg.json is not the file its split manifest
binds: its checksum (SHA-256) differs." A new workspace already gets this check from `read_split_manifest` and
`verify_workspace` on its staging (:1291-1292), so the same package is refused the same way into either.

**After acquisition.** In `_import_sources` (package_transfer.py:1165-1168), a result whose received digest is
not the record's (`result.sha256 not in (None, expected)`; `ItemResult.sha256` is the received digest,
acquire.py:489) raises `TransferRefused(reason="differs")`. Acquire is unchanged. Any other refusal of a source the
pass proved intact stays ▲ (decision 4): no folder, a folder that cannot be written, `verify_source` refusing it,
the store refusing it.

**The record's words against the bytes.** `_import_runs` (package_transfer.py:1173-1204) compares each
checkpoint's `_Facts.entry` with the record's `CheckpointEntry` for that file (stage, task, operation, family,
parent run and digest). A difference fails the run, naming the file and the field. The lineage hangs on these
values, so they are verified, not "preview words only" (SPEC.md:463).

**The junction by bytes.** With a lineage, the carried root's parent, as its checkpoints read on this server name
it, must be `lineage[-1]`'s run and one of its digests. This is the one link of the uncarried lineage confirmed by
bytes read here (I.4).

**Residual.** acquire publishes item by item (acquire.py:541-543). If the drive returns other bytes on the second
read, the import fails, but the source files acquired before stay kept. Each passed every check, and its receipt is
honest. E.3's consequence line already says it: "Added before it stopped: 2 source files." (SPEC.md:1145).

#### I.3.3 Test results: staging and the registry's own readers

**Staging**, owned by the job (`_owned_path_problem`: its parent is `.incoming`, training_manager.py:483-504) and by
`owned_staging` (I.3.1):

```
<registry>/.incoming/<job_id>/                  a registry by validate_registry (cohort_registry.py:623-653)
  versions/<label>/<version file>               from results/<label>/<version file>
  versions/<label>/reports/<run_id>/<file>      from results/<label>/<run_id>/<file>
```

Each member is copied with `copy_member` against its listed digest. Then these checks run, each through the
registry's own reader, on the staging only:

1. `resolve_version(staging, label, expected_sha256=manifest_sha256)` (cohort_registry.py:2664). The digest is
   compared before anything is decoded.
2. The version folder holds exactly the files its manifest binds in the version (`version_references`, its
   `IN_VERSION` entries, cohort_registry.py:3327), and `reports/`.
3. `kept_contents(version)` reads `VERIFIED` (cohort_registry.py:3566).
4. Each report: `check_result(version, path, report_sha256=…, checkpoint_sha256=…, binding=(bound, record
   digest))` (I.2.3), with the `bound` and dataset record `verify_workspace` returned for the workspace this import
   goes into (workspace_check.py:28-70).
5. Each report's `checkpoint_sha256` is a checkpoint this import adds or finds here.

A failure of any of them fails the import: they are the pipeline's own fingerprint and checksum checks (decision
6). That includes a reader of this server's revision that refuses a version or report it cannot read (H.6). Whether
an intact result that this server's reader refuses should instead be ▲ and left out, as a source is, is the
owner's question Q4 (I.10). The default stays "fails", and the failure's words give the next step (I.3.7).

**Without a usable registry, or with the import box unticked, nothing of it is read.** Step 1's pass still hashes
every results member.

#### I.3.4 Conflicts with what the registry holds

Judged at step 4, before anything is published, and again at each rename (as `_publish_run` does,
package_transfer.py:1482-1503):

| Case | State | Words |
|---|---|---|
| No version of that label here | `add`: the whole version, with its reports | — |
| The same version here (same `cohort.json` digest), and its files verify (`kept_contents`) | `here`: each of its runs judged below | — |
| The same version here, and its files do not verify | ▲ not added, with its reports | "<label>: the data version here does not pass its own checks." |
| Another version of that label here, or a folder without `cohort.json` (an interrupted import, cohort_registry.py:761-782) | ▲ not added, with its reports. No rename is possible: the label is inside `cohort.json` and every report's block. | "<label>: a data version of this name here holds other data." |
| A run of that id here with the same report and output digests | `already_here` | — |
| A run of that id here with other bytes | ▲ not added | "<label>/<run_id>: another run of this id is here." |
| A kept source under the registry's `sources/` | not touched: no source travels (I.1.3) | — |

▲ is decision 4's class: an intact file this server cannot keep. It never fails the import.

#### I.3.5 No registry, one that cannot be used, or left out

- **The service** passes `--registry` only when the import box is ticked (I.6.3), the registry in effect is usable
  (`server_settings.cohort_registry`) and writable, and the package has `results`. It records `include_results`
  and `results_cause` in `inputs` (the preview's words), as it does for sources.
- **Free space.** The results bytes to add plus `MIN_FREE_BYTES` must be free on the registry's disk. Short, they
  are ▲ not added, and the import goes on.
- **The child** without `--registry` says one item, `results`, state `not_added`, with the reason the service
  recorded, or `NO_REGISTRY` ("no results registry was given") by hand. A page says the inputs' `results_cause`
  (I.6), the same answer P4 left open for sources (SPEC.md:237-240), now taken for both.
- **The words:** "Test results not added: no results registry is set here." / "… the results registry cannot be
  used." / "… needs 1.2 GB free in the results registry, 0.4 GB is free." / "… left out on import."

#### I.3.6 Publishing, in order

1. Sources, workspace and runs, the import record, `PUBLISHED`: as built. After the first publish SIGINT stays held
   until the process ends (`hold_cancel`, workspace_build.py:609-635), so the results commit is never cut by a
   cancel and the job ends as imported.
2. **The mark, in staging.** Each staged run directory gains `imported.json` (`report_store.write_imported`,
   I.5) before any rename, so every published imported run arrives with its mark in one rename.
3. **Each version to add.** Its staged usage history gains one `imported` entry per report
   (`report_store.record_import`, through `_append_entry` on the staged version: no other writer can hold its
   lock). Then `cohort_registry.publish_staged(staging, registry, label)` renames `versions/<label>` into place
   without replacing anything.
4. **Each run to add to a version here.** `publish_staged(staging, registry, label, run_id)`, then
   `record_import(version_here, …)`. An append that fails or whose lock is busy leaves the run published with its
   mark; its item reads ▲ "added, its usage history entry could not be written: <words>".
5. **Registration, only of what this import added** (S12, S13). For each report whose result state is `added`, that
   the exporter registered (`registered: true`), and not in the target ledger:
   `register_report(<registry>/versions/<label>/reports/<run_id>/report.json, checkpoint=<this server's file of
   that digest>)` (registration.py:362-372), unchanged, with `environ` left `None`. So its deployment-registry check
   (D5, registration.py:384-386, :519-533) compares the report's registry with `SHEPHERD_REGISTRY` or the saved
   setting, as for any registration. A child the runner starts inherits the service's environment, so a runner job
   is unaffected. An import run by hand with another registry gets ▲ "kept, not registered: not the deployment's
   registry". The ledger goes beside that file (registration.py:355-360): the registration's own place, not the
   import's record, so decision row 13 holds. Any other failure (`LedgerBusy`, a ledger that cannot be read) is ▲
   "kept, not registered: <its words>". It can be registered later by hand (`record_evaluation.py`).
   **A result already here keeps its registration state**: the package's claim never changes a record this server
   held before. When the exporter had registered it and this ledger does not hold it, its item says "registered on
   the other server, not here".
6. The staging is removed by `owned_staging`'s exit (I.3.1).

`EEXIST` at a rename is compared again: the same digests mean `already_here`, anything else ▲ not added.

**Items** (after `PUBLISHED`, as the existing items are): `results:<label>`, with state `added`, `already_here` or
`not_added`, counts `{added, already_here, not_added, not_registered}` and a reason. `ImportResult` gains
`results: Tuple[Tuple[str, str, str, Optional[str]], ...]`, as `(label, run_id, state, why)`.
`import_package.py` prints "Test results: 4 added, 1 here already." and a line for each one not added or not
registered. Exit codes are unchanged (SPEC.md:880): results never make exit 1 except through step 4's checks.

#### I.3.7 Words (after "Not imported: "), and the next step

Every refusal names **where**: a member's package path, or a record's place (key names and list indexes, never a
value). Paths are allow-listed, FAT-checked and at most 240 characters; saying one is a recorded deviation from
"never a value from the package" (package_format.py:59-61).

| Cause | Words |
|---|---|
| A member's bytes (step 1, or a copy after it) | "workspace/kg.json does not match the package: its checksum (SHA-256) differs." Also "…: it is larger than listed." / "…: it is smaller than listed." |
| A link, or something that is not a file (step 1, a copy, or the scan) | "the package is not readable: runs/gatv2/20261128-101500_base_ab12cd/checkpoints/last.pt is a link." / "… is not a file." The first offending path: the deepest listed prefix the scan found to be one (package_format.py:800, :807; `_opened_refusal`, :708-718). |
| A record that contradicts itself, or does not follow its format | "the package is not readable: its record contradicts itself (lineage[2] does not follow lineage[1])." / "… its record does not follow its format (runs[0].checkpoints[1] has no sha256)." `_refusal` (package_format.py:380-383) gains the place it was given, appended in brackets. |
| A source its dataset record does not name (step 2) | "sources/hp.obo is not the source its workspace's dataset record names: its checksum (SHA-256) differs." |
| An existing workspace's file (step 2) | "workspace/kg.json is not the file its split manifest binds: its checksum (SHA-256) differs." |
| A member the drive cannot read (step 1) | "the drive could not be read at sources/mondo.owl. Plug it in and import again." |
| Incomplete (step 1) | "the package is incomplete: 3 of its 14 files are missing or shorter than listed, first runs/gatv2/20261128-101500_base_ab12cd/checkpoints/last.pt." The service's `_not_complete` (packages.py:887-896) says the same sentence. |
| The record's words against the bytes | "the run 20261128-101500_base_ab12cd holds last.pt, whose parent is not the one its package record lists." |
| The lineage junction | "the run 20261128-101500_base_ab12cd names its parent 20261120-090000_base_cd34ef (3f2a9c1d0e4b), which the package's lineage does not hold." |
| A result's check (step 4) | "the package's test results do not pass their own checks: results/demo-cohort/20261201T074400Z-3f2a9c1d0e4b-a1b2c3d4/report.json: <the reader's words>." (reason `results`, new in `REFUSAL_REASONS`) |

`_DIFFERS` (package_format.py:134) becomes "{path} does not match the package", with the check after the colon in
plain words. Today it names the basename only, which is ambiguous (every run has `last.pt`), and keeps the check in
`__cause__` (package_format.py:858-870). G.2's pinned substring "kg.json is not the file the package lists" becomes
"kg.json does not match the package" (a recorded deviation).

**The next step** (E.3's Then line, by reason). The form keeps its values; **Import again** stays, as a secondary
button for these reasons, because the next step is outside the form.

| Reason | Then |
|---|---|
| `differs`, `incomplete`, a member's `unreadable` | "Nothing was added. Copy the package onto the drive again, or export it again on the server it came from." |
| `results` | "Nothing was added. Import it again with its test results left out, or update this server." |
| any other | as E.3 (SPEC.md:1141-1145) |

#### I.3.8 The service: preview, check, start

- `ImportForm` gains `include_results: bool = True`; `from_inputs` reads it with `is not False`
  (packages.py:688-711).
- `ImportPreview` gains `lineage_grey` (how many generations of the record's lineage no listed workspace here
  holds), `results` (`(label, run_id, state)`, state `to_add`, `already_here` or `not_added`), `results_versions`
  (`(label, state)`, `to_add` or `here`), `results_cause` (one cause for all, I.3.5), `results_causes` (by label,
  I.3.4) and `results_bytes` (what would be written in the registry).
- `preview_import` reads the registry only when the record has `results`, through
  `package_results.preview(registry, manifest.results, manifest.members)`: `resolve_version` per label and
  `list_report_runs` per version here. Nothing on the drive is opened but the record (C.2).
- `nothing_to_add` (packages.py:876-878) also needs no result `to_add` while the box is ticked. A package whose runs
  are all here and whose results are new is importable.
- `start_import` passes `--registry` per I.3.5, owns `<registry>/.incoming/<job_id>`, and records `registry`,
  `include_results`, `results` and `results_cause` in `inputs` (packages.py:999-1020).
- `APPLY_GATES[KEY_REGISTRY]` (settings_store.py:111) becomes `("gpu", "gpu_locks", "uploads", "data")`. The
  `uploads` answer covers only the service's own version import (uploads.py:665-690), not a data child that runs
  for minutes. The sources folder already waits for `data` (settings_store.py:114).

### I.4 The lineage on the target

**Kept** in the import record (I.1.7): every generation, carried or not. It is never stored elsewhere, and grey is
computed at read time.

**Read** by `server_lists.list_family` (server_lists.py:1095-1123). It calls `read_import_records(ws)` once per
view (bounded, strict, an unreadable record skipped; package_format.py:944-976) and indexes every generation's
checkpoints by digest. The newest record wins a digest.

**Placed** by `family_rows` (server_lists.py:968-1092), in its existing order, with one new state:

1. A parent listed here, by digest: `listed` (server_lists.py:1006-1013). A run here always wins, so a carried run
   stays lit while it is listed.
2. A run of that name here that cannot be read, or holds other bytes: ▲ as today (server_lists.py:1018-1023).
3. A parent in another listed workspace: `elsewhere` as today. It is drawn as a boundary, not a run node (below).
4. **New: the index holds the parent's digest under the parent's run name: `recorded`.** The row gets
   `lineage`, the grey chain nearest first. From that generation it follows `parent_sha256` through the index
   while the run name matches. It stops at a missing link, at a digest listed in this workspace, at 32 steps or at
   a cycle.
5. Otherwise `unavailable`, as today.

So a grey node needs three things. No run of that name is listed in this workspace. The link is confirmed by
bytes read here: the lit child's checkpoint, read by this server's listing, names that run and digest. And the
node is drawn from the record only. A grey generation that this server read at import (`carried: true`), say a
carried base deleted since, is said so; one the package recorded is said to be its claim.

`FamilyRow` gains `lineage: Tuple[Mapping[str, Any], ...] = ()`, plain data: layout, run, task, stage, dataset
fingerprint, files, checkpoints, parent run and digest, `carried`, and the package's name and import time from its
record. `model_list.family_views` passes it through (model_list.py:572-598). `models_page.family_view` adds it to
the bound (models_page.py:1011-1081: state `recorded` joins `elsewhere` and `unavailable`).

**Drawn** by `model_list.root_html` (model_list.py:1810-1817). A `recorded` bound becomes nested grey boxes,
farthest outermost, the lit root innermost. Each grey node leads with its state and has a look no usable node has:

```html
<li class="shep-fam-li shep-fam-gli">
  <div class="shep-fam-node shep-fam-gone">
    <span class="shep-fam-ln">○ Not on this server</span>
    <span class="shep-fam-ln">base · GATv2 2026-11-28 10:15</span>
    <span class="shep-fam-ln">Base model</span>
  </div>
  <ul class="shep-fam-kids">…the next node…</ul>
</li>
```

- **Its own look** (PK2-UX-2): `.shep-fam-gone` does **not** inherit `.shep-fam-bound`. A dotted border, which
  neither a context node (dashed, style.py:1323) nor a boundary (dashed, style.py:1328-1331) uses; the panel's grey
  ground and `--shep-text-2`, at 4.5:1; no `shep-fam-name` weight; no hover fill, pointer or focus. A style test
  pins that no other node class draws a dotted border.
- **The run words** are `r.run_words(layout, run, fit=False)` (renderers.py:1823-1845): one separator, the
  architecture as every other node writes it.
- **The `elsewhere` boundary stays as built** ("Parent in workspace **other-ws**", model_list.py:1667-1679, G5): it is
  not a run node, and its words say where the run is. That run is on this server, lit and selectable in its own
  workspace's view; one workspace's view never selects across workspaces. The two never read alike: the boundary
  names a workspace, the grey node leads with "○ Not on this server" and has its own border.

**Never a run anywhere else:**

- No `<button class="shep-fam-body">`, no `data-run`, no tab stop. `run_choice` never returns one
  (model_list.py:1600-1610), since it is never in the listing's items.
- Load, Test, Fine-tune and Continue take their choices from `list_checkpoints` items (Fine-tune: listed bases
  only, finetune_page.py:26-29). A grey generation is never an item, so none of them can offer it.
- Its key never collides with a listing key. A run of its name imported later is listed and wins (rule 1).
- The export's `_chain` reads `row.lineage` as lineage only (I.2.2): never carried, never a `--run`.

**A carried run deleted later** reads grey from the import record's generation (I.1.7), with the runs above it,
instead of today's ▲ "Parent unavailable".

### I.5 Test results on the target

**The mark lives beside the report.** No report or row says where it was measured: the environment block records
no host (run_environment.py:10-12). So the import writes one, in the run directory, before the run is published
(I.3.6 step 2):

```
<registry>/versions/<label>/reports/<run_id>/imported.json
{"format": "shepherd-imported-result/1", "package": "demo-disease-20261202", "manifest_sha256": "…",
 "imported_at": "2026-12-02T08:10:00Z", "report_sha256": "…", "checkpoint_sha256": "…", "revision": "…" | null}
```

- `report_store.IMPORTED_FILE = "imported.json"`; `write_imported(run_dir, …)` (no replace) and
  `read_imported(run_dir, report_sha256)`: bounded (64 kB, `read_once`), exact keys, plain data.
- It is not on the package allow-list (I.1.3), so it never travels. A re-export (A to B to C) carries B's reports
  again, and C writes its own mark naming B's package.
- The usage history keeps the **event**: one `imported` entry per published report (I.3.6), with the same fields as
  the mark and `"kind": "imported"`, `"at"`. `report_store.USAGE_KINDS` (report_store.py:107) gains `"imported"`.
  `record_import` is written as `record_registration` is (report_store.py:699-717). The usage history decides
  nothing (report_store.py:103-106), and the mark never depends on it: a usage file that is not UTF-8 loses every
  entry (report_store.py:630-633), never a mark.

**One scan reads it** (the shared root). `scan_report_store` (report_store.py:441-522) reads `imported.json` beside
each `report.json` it reads. `StoreScan` gains `imported: Mapping[str, Mapping[str, Any]]` (by run id: package,
imported_at, revision) for a mark whose `report_sha256` is the scanned report's digest (`StoreScan.digests`), and
`imported_unread: FrozenSet[str]` (a mark that cannot be read, or names other report bytes). A run with no
`imported.json` was measured here.

**One function says where** (`record_states.measured_where(store, run_id, report_sha256)`, beside `run_contest`,
record_states.py:95-127): `{"where": "here" | "another_server" | "cannot_be_verified", "package", "imported_at"}`.
`cannot_be_verified` for a run in `imported_unread`, or for any run of a store that could not be scanned
(`StoreRead.problem`). Skill §6: never merged into "here".

**Every surface takes it from there** (S1, PK2-UX-1, PK2-UX-5):

| Where | Change | Words |
|---|---|---|
| `record_states.contest_states` (record_states.py:206-245) | Each group's entry gains `measured`: by run id, `measured_where` for each run the scan grouped under that key. The Models page, the model list, the Diagnosis card and the loaded-model route all read records' states here (record_states.py:14-19). | — |
| `results._read_registry`, `_result` (results.py:337-395, :719-790) | Each row gains `measured` and `imported` (`{"package", "imported_at", "revision"}` or null). `long_rows` (results.py:1045) adds `measured`, `imported_package` and `imported_at`. | — |
| `server_lists._report_items` (server_lists.py:1254; the run listing `GET /api/v1/cohorts` and the Test page share, record_states.py:24-26) | Each run gains `measured` beside `run_contest`'s description. | — |
| Models › Results, `_state_cell` (results_segment.py:534-561) | One plain line under the registration line (a normal state is quiet, skill §6); `cannot_be_verified` as its own grey state | "Measured on another server" / "○ Where measured: cannot be verified" |
| Compare, `_fields` (results_segment.py:868-886) | One field after **Registration**: `_Field("Result", "Measured", …, ref="measured")`. Differences-only shows it exactly when the rows differ. | "On another server: package demo-disease-20261202, imported 2026-12-02 08:10 UTC" / "On this server" / "Cannot be verified" |
| Test page, `read_reports` (test_page.py:537-600) and `result_identity_rows` (test_page.py:1992-2031) | Each run gains `measured`; one row after **Version** | **Measured** "On another server: package demo-disease-20261202, imported 2026-12-02 08:10 UTC" / "○ Cannot be verified" (no row when here) |
| Models › Recorded results, `record_block_html` (models_page.py:806) through `records_block_html` (models_page.py:857), the same for the operator's detail and the read-only view | One plain line in each record's block, from `contest[key]["measured"][run_id]` | "Measured on another server · package demo-disease-20261202" / "○ Where measured: cannot be verified" |
| Loaded-model route (evaluations.py:332-370, :373-430; models :200-280) | Each record view gains `measured` (where, package, imported_at). The read-only view, "Recorded results of the model in use" (models_page.py:93-99), draws the route's answer with the same `record_block_html`. | as above |
| Model list rows and the Diagnosis card: `model_list.recorded_tests` (model_list.py:507-540), `renderers.RecordedTests` and `recorded_tests_text` (renderers.py:1693-1744), read by `diagnosis_card._recorded_html` (diagnosis_card.py:896-904) | `RecordedTests` gains `imported` and `where_unknown` counts; the text adds them as notes after its one " · " | "Recorded results: 3 · 2 measured on another server" / "…, where 1 was measured cannot be verified" |
| Models › Usage history, `usage_entry_html` (models_page.py:1613-1667) | A branch for `imported` | What "Imported", detail "run <run_id>", result "from package demo-disease-20261202" |

Each fact once per screen: the package and time on the Test page's Result and in Compare, the plain line in
Results' table and each record's block, the counts in the one-line states, the event in Usage.

### I.6 The UI (WebUI skill; English)

#### I.6.1 Models: Export with its workspace (E.7's rows, amended)

What always goes, then the three choices together, then their total (PK2-UX-8):

| Row | Words |
|---|---|
| **Model** | "Its whole run: 5 saved files and its training logs" (unchanged) |
| **Workspace** | unchanged |
| **Trained from** | ☑ **Include the runs it was trained from** (`gr.Checkbox`, `#shep-mp-export-ancestors`, ticked) with ⓘ `models-export-ancestors`. Info: "Its base run: 3 saved files, 140 MB" / "2 earlier runs: 7 saved files, 320 MB". Unticked, a visible line under it, led by the consequence: "▲ Left out: the other server cannot fine-tune, continue or branch from them." |
| | When the chosen file's best weights are in a run that does not go (`best_weights_in`, I.2.1), a second line: "▲ Continue of this model will be refused there: its best weights are in base · GATv2 2026-11-28 10:15." |
| | No ancestor in this workspace: no box, and the row reads "Nothing: it is a base model" or "▲ Its base is in workspace other-ws: the other server cannot fine-tune, continue or branch from it." (E.7's ▲ kept, SPEC.md:1251) |
| | The chain also goes on elsewhere: a plain line "And 1 earlier run in workspace other-ws: recorded, not carried." |
| **Test results** | ☐ **Include its test results and test data** (`gr.Checkbox`, `#shep-mp-export-results`, unticked) with ⓘ `models-export-results`. Info unticked: "They stay on this server." Ticked: "4 test results, measured on 2 data versions: 18 MB" or "No test results are kept here for the models it carries." What stays, a line per cause: "1 more has no kept report and stays here." / "1 more does not pass its checks here and stays." |
| | Ticked and something will go, a visible line under it: "▲ Its test data may hold patient-level cases. Keeping it safe is the hospital's and your responsibility." |
| | Dimmed and unticked, with its phrase: "Needs a results registry" / "Results registry not usable" |
| **Include the source files** | unchanged (E.5) |
| **Size** | The total for the three boxes as they are (`need_bytes` without its margin) |
| **Package name**, **Transfer folder** | unchanged (E.5) |

- **Note:** "A model always travels with the workspace it was trained on." ("Its evaluation records stay here." is
  dropped: SPEC.md:1255. E.5's "No evaluation data or patient data goes in." is the workspace form's only.)
- **Footer line**, after E.5's: "The package would list more than 2,000 files."
- **E.6's Holds row** reads the parts that travel, joined in prose: "A model, the runs it was trained from, its
  workspace, test results and source files". **E.6's Done** says what stayed: "1 test result stayed here: it does
  not pass its checks." (the child's count, I.2.3).

#### I.6.2 ⓘ texts (each checked with `help.budget_problems(text, help.TEXT_BUDGET)` at `22c32ac`: no problem)

Each lead states the risk of the choice (PK2-UX-6).

`models-export-ancestors` ("Runs it was trained from"):

```
Unticked, the runs it was trained from stay here, and show grey there.
- The other server cannot fine-tune, continue or branch from a run left out.
- Continue of this model is refused there if its best weights are in one.
- Ticked, each of those runs travels whole, and the package is larger.
```

`models-export-results` ("Test results and test data"):

```
Ticked, test data that may hold patient-level cases leaves this server.
- Once exported, keeping it safe is the hospital's and your responsibility.
- Its test results go with it, with the rank of each case.
- Its reports also name the folders on this server where they were measured.
- Without a results registry there, the rest is imported without them.
Ref: SHEPHERD_REGISTRY
```

`datasets-import-results` ("Test results and test data"), by the import box (I.6.3):

```
Ticked, its test results and test data are added to the results registry here.
- Its test data may hold patient-level cases.
- Keeping it safe here is the hospital's and your responsibility.
- Unticked, the model is imported without them and they stay on the drive.
Ref: SHEPHERD_REGISTRY
```

`models-not-here` ("Not on this server"), by the grey Parent row (I.6.4):

```
A run this model was trained from, recorded by the package it came in.
- Its files are not on this server, so it cannot be chosen or loaded.
- Its link to the run under it is checked against that run's own file.
- Runs the package did not carry are as the exporting server recorded them.
```

`datasets-package` (E.10, amended; its lead of 85 characters is E.10's, unchanged):

```
A folder the server writes or reads to move a workspace, its models and source files.
- Every file is checked again on the server that imports it.
- Test results and test data go only when ticked on Models.
- Eject the drive on the server's desktop before unplugging it.
Ref: shepherd-package/1, SHEPHERD_TRANSFER_DIR
```

The must-know facts are also visible text (skill §7): the left-out line and the best-weights line, the ▲ duty lines
on both forms, the dimmed phrases.

#### I.6.3 Datasets: the import form and its end (E.2, E.3)

**The Holds column** (E.2 I3) gains "test results": "Workspace, 2 models, test results, sources".

**I4 rows** gain, after **Models**:

| Row | When | Words |
|---|---|---|
| **Trained from** | `lineage_grey` > 0 | "○ 2 earlier runs are not in it: Models shows them grey." |
| **Test results** | the record has results | ☑ **Add its test results and test data** (`gr.Checkbox`, `#shep-ds-pkg-results`, ticked; owner question Q3) with ⓘ `datasets-import-results`. Info: "4 test results and 2 data versions to add: 18 MB in the results registry" / "3 test results to add, 1 already here, on 1 data version already here" / "All 4 already here". Ticked with something to add, a visible line: "▲ Its test data may hold patient-level cases. Keeping it safe here is the hospital's and your responsibility." Unticked: "○ Left out: the model is imported without them." |
| | no usable registry | Unticked and dimmed, with the registry notice's phrase (R-WHY, skill §9), which leads to Settings › Data locations: "Needs a results registry" / "Results registry not usable". Short of space: "▲ Not added: needs 1.2 GB free in the results registry, 0.4 GB is free." |
| | per-label causes | The row's Details › rows: "demo-cohort: a data version of this name here holds other data." |

**To copy** stays the drive-to-workspace bytes (SPEC.md:1083); the results' bytes are on the registry's disk, said in
the row's info.

- **Need lines**: "Everything in it is here already." also needs no result to add while the box is ticked.
- **Stages (E.3)**: "Check the test results" between "Copy and check the models" and "Publish", only when results
  are imported. "Read the package" shows its bar (it hashes every file now).
- **Done (E.3)**: "● Imported from demo-disease-20261202: 2 models and 4 test results added." When results were
  added, the duty line again: "▲ Its test data may hold patient-level cases. Keeping it safe here is the hospital's
  and your responsibility." A line when any is not added: "▲ 4 test results were not added. Details ›" with **Why**.
  When any was kept but not registered: "▲ 1 test result was kept, not registered. Details ›".
- **Failed (E.3)**: the lead is the job's first sentence (I.3.7), which names the file and the check; the Then line
  is I.3.7's next step.

#### I.6.4 Models › By family and the details

- **The grey node** (I.4): "○ Not on this server", run words, task words. Its own dotted look, at 4.5:1, no hover
  fill, no pointer, no focus.
- **The selected lit child's Parent row** (`models_page.parent_html`, models_page.py:956-993) gains a state
  `recorded`: "○ Not on this server: base · GATv2 2026-11-28 10:15" (`run_words`, PK2-UX-7), with ⓘ
  `models-not-here`. Its **Details ›** rows:
  - **Task** "Base model"
  - **Dataset** "Same as this workspace's", or its 12-hex fingerprint with ⧉ when it differs
  - **Files** "3 saved files", then the recorded ones, each 12 hex with ⧉
  - **Checked here** "When it was imported" (`carried`) / "No: as the package recorded it"
  - **Earlier** one line per higher generation: its run words, then its first recorded file's 12 hex with ⧉ (only
    when there are any)
  - **Recorded by** "package demo-disease-20261202, imported 2026-12-02 08:10 UTC"

#### I.6.5 Read-only viewers and narrow layouts

- **Read-only:** E.8 holds. The export aside is drawn locked, and its boxes are not drawn. A viewer sees "Recorded
  results of the model in use" (models_page.py:93-99), drawn from the loaded-model route's answer by the same
  `records_block_html`; each record carries the route's `measured`, so the viewer sees the same "Measured on another
  server" line. It holds no path and no case.
- **Narrow:** grey nodes wrap and indent as nodes do (E.9). Each box's lines sit on rows of their own under it.

#### I.6.6 Word constants (E.12 gains, in `package_panel.py`, each pinned)

`ANCESTORS_LABEL` "Include the runs it was trained from"; `RESULTS_LABEL` "Include its test results and test
data"; `IMPORT_RESULTS_LABEL` "Add its test results and test data"; `ANCESTORS_LEFT_OUT` "▲ Left out: the other
server cannot fine-tune, continue or branch from them."; `BEST_WEIGHTS_LEFT_OUT` "▲ Continue of this model will be
refused there: its best weights are in {run}."; `RESULTS_DUTY` "▲ Its test data may hold patient-level cases.
Keeping it safe is the hospital's and your responsibility."; `RESULTS_DUTY_HERE` "▲ Its test data may hold
patient-level cases. Keeping it safe here is the hospital's and your responsibility."; `RESULTS_OFF` "They stay on
this server."; `RESULTS_LEFT_OUT` "○ Left out: the model is imported without them."; `NO_RESULTS_HERE` "No test
results are kept here for the models it carries."; `NOT_HERE` "Not on this server" (`model_list.py`);
`MEASURED_ELSEWHERE` "Measured on another server" and `WHERE_UNVERIFIED` "Where measured: cannot be verified"
(`renderers.py`, shared by Results, Recorded results and the Diagnosis card). Leads stay at 20 words or fewer,
phrases at 5 or fewer, with no semicolon (E.12).

### I.7 Code plan

#### I.7.1 Modules and signatures

**`src/kg/package_format.py`** (built by P1; changed):

```python
FORMAT = "shepherd-package/1"                       # unchanged; `lineage` and `results` required (I.1.1)
IMPORT_RECORD_FORMAT = "shepherd-package-import/1"  # unchanged; `lineage` required (I.1.7)
TOPS = ("workspace", "runs", "sources", "results")
LINEAGE_MAX = 32; LINEAGE_FILES_MAX = 16; RESULT_RECORD_MAX_BYTES = 16 * MB
VERSION_MANIFEST_FILE, VERSION_FILES, REPORT_FILE, OUTPUT_FILES, RESULT_KINDS, RUN_ID_PATTERN   # I.1.6
@dataclass(frozen=True) class Generation: layout: str; run: str; task: Optional[str]; stage: Optional[str]
    operation: Optional[str]; family_id: Optional[str]; dataset_fingerprint: Optional[str]
    parent_run: Optional[str]; parent_sha256: Optional[str]; files: int
    checkpoints: Tuple[Tuple[str, str], ...]                  # (file, sha256)
    carried: Optional[bool] = None                            # the import record's only
@dataclass(frozen=True) class ResultVersion: label: str; kind: str; manifest_sha256: str
@dataclass(frozen=True) class ResultReport: label: str; run_id: str; report_sha256: str
    checkpoint_sha256: str; registered: bool
@dataclass(frozen=True) class Results: versions: Tuple[ResultVersion, ...]; reports: Tuple[ResultReport, ...]
# Manifest gains, after `members`: lineage: Tuple[Generation, ...]; results: Optional[Results]
def parse_lineage(data: bytes) -> Tuple[Generation, ...]         # the record's rules; PackageRefused
def encode_lineage(generations: Sequence[Generation]) -> str
def check_member(source: Path, *, within: Path, size: int, sha256: str, shown: str,
                 advance: Optional[Callable[[int], None]] = None, chunk: int = 1 << 20) -> None
def copy_member(..., shown: Optional[str] = None) -> str         # `shown` names it in every refusal's words
def _refusal(words: str, why: str, state: str = "unreadable", place: Optional[str] = None) -> PackageRefused
# PackageScan names the first offending path in its problem's words (I.3.7)
```

**`src/evaluation/package_results.py`** (new; layer `src.evaluation`). The only package-side importer of
`cohort_registry`, `report_store`, `sidecar` and `registration`. It never imports `src.api.services.uploads`, and
the layers contract already keeps it from `src.api` and `src.webui`.

```python
class ResultsRefused(ValueError):                # .words: a member's package path and the reader's words
    def __init__(self, words: str) -> None
def check_result(version, report: Path, *, report_sha256: Optional[str], checkpoint_sha256: str,
                 binding: Optional[Tuple[Mapping[str, str], str]]) -> Dict[str, Any]         # I.2.3
@dataclass(frozen=True) class ResultCopy: path: str; source: Path; within: Path; size: int; sha256: str
    checkpoint_sha256: Optional[str]           # None for a version's file
@dataclass(frozen=True) class Gathered: results: Optional[Results]; copies: Tuple[ResultCopy, ...]
    bytes_by_checkpoint: Mapping[str, int]; version_bytes: Mapping[str, int]
    staying: Mapping[str, int]                 # cause ("unchecked", "not_kept") -> count
def gather(registry: Path, checkpoints: Mapping[str, Path], *,
           binding: Optional[Tuple[Mapping[str, str], str]] = None) -> Gathered               # I.2.3
@dataclass(frozen=True) class ResultsPreview: states: Tuple[Tuple[str, str, str], ...]
    versions: Tuple[Tuple[str, str], ...]; causes: Mapping[str, str]; need_bytes: int
    free_bytes: Optional[int]
def preview(registry: Path, results: Results, members: Mapping[str, Member]) -> ResultsPreview    # I.3.8
@contextmanager
def owned_staging(registry: Path, job_id: str) -> Iterator[Path]  # removed, and .incoming when empty, on every exit
@dataclass(frozen=True) class Staged: staging: Path; versions: Mapping[str, str]      # label -> add|here|not_added
    runs: Mapping[Tuple[str, str], str]; why: Mapping[str, str]
def stage(manifest: Manifest, package: Path, staging: Path, registry: Path, *, bound: Mapping[str, str],
          dataset_record_sha256: str, checkpoints: Collection[str], device_ok: Callable[[], bool],
          advance: Callable[[int], None]) -> Staged                   # I.3.3, I.3.4; raises ResultsRefused
def commit(staged: Staged, registry: Path, manifest: Manifest, *, package: str,
           files: Mapping[str, Path]) -> Tuple[Tuple[str, str, str, Optional[str]], ...]  # I.3.6
NO_REGISTRY = "no results registry was given"
```

**`src/evaluation/cohort_registry.py`** (one writer, beside `commit_import`):

```python
def publish_staged(staging: Path, registry: Any, label: str, run_id: Optional[str] = None) -> Path
    # staging/versions/<label> (or its reports/<run_id>) renamed into the registry without replacing anything
    # (file_modes.publish_directory); versions/ and reports/ resolved first (_registry_directory,
    # report_store_directory(create=True)), as commit_import resolves them (cohort_registry.py:2074-2092)
```

**`src/evaluation/report_store.py`**: `USAGE_KINDS += ("imported",)`; `IMPORTED_FILE = "imported.json"`;
`write_imported(run_dir, *, package, manifest_sha256, report_sha256, checkpoint_sha256, revision, at=None)`;
`read_imported(run_dir, report_sha256) -> Tuple[Optional[Dict[str, Any]], Optional[str]]`; `record_import(version,
*, run_id, report_sha256, checkpoint_sha256, package, manifest_sha256, revision, at=None) -> Dict[str, Any]`;
`StoreScan.imported`, `StoreScan.imported_unread`, filled by `scan_report_store`.

**`src/evaluation/package_transfer.py`** (built by P3; changed): `REFUSAL_REASONS` gains `"results"`;
`IMPORT_STAGES` gains `"results"`; `ExportRequest` gains `lineage: Tuple[Generation, ...] = ()` and
`registry: Optional[Path] = None`; `ImportRequest` gains `registry: Optional[Path] = None`; `ImportResult` gains
`results`. New `_check_members`, `_named_sources` (shared by `_checked_sources` and the import), the reused
workspace's bound-file check, `_export_results` and `_import_results`. Only the last two import `package_results`,
lazily.

**`src/api/services/packages.py`** (built by P4; changed): the `ExportForm`, `ExportPlan`, `ImportForm` and
`ImportPreview` fields of I.2 and I.3.8; `_chain` returns the lineage parts; `_results_plan` and `_results_preview`
are the only functions that import `package_results`, lazily.

**`src/utils/checkpoint_paths.py`**: `ListedCheckpoint.best_weights`, read beside `best_k`.
**`src/api/services/server_lists.py`**: `CheckpointItem.best_weights_run`; `FamilyRow.lineage`;
`family_rows(..., recorded=None)`; the `recorded` state; `list_family` reads the import records; `_report_items`
attaches `measured`.

**`src/api/services/record_states.py`**: `measured_where`; `contest_states`' `measured`.
**`src/api/services/results.py`**: the row's `measured` and `imported`, and three `long_rows` columns.
**`src/api/routes/evaluations.py`**: each loaded record view's `measured`. **`src/utils/settings_store.py`**:
`APPLY_GATES[KEY_REGISTRY]`.

**Scripts**: `export_package.py` gains `--lineage`, `--results` and `--registry`. `import_package.py` gains
`--registry`, the results lines, and the registry staging under "What it owns".

#### I.7.2 The D7 contract's replacement

1. **The forbidden contract stays** (`.import-linter.ini:112-125`): `package_format`, `package_transfer` and
   `packages` may not import the registry, the report store, the ledger, registration or uploads directly. Its
   `name` becomes "Packages reach evaluation data only through package_results (D7, decision 2)", and its comment
   says why `allow_indirect_imports` (.import-linter.ini:125) admits `package_results`.
2. **One module.** `src.evaluation.package_results` is the only module of the package code that imports those
   four. The layers contract already keeps it from `src.api` and `src.webui`.
3. **The reader refuses results a record does not declare** (I.1.5, cross-check 8): a record with `results: null`
   that lists any `results/` member is not readable. This is the structural half: no export that left the box
   unticked can be read as carrying evaluation data, whatever its files.
4. **Only when ticked.** An import-site test parses `package_transfer.py` and `packages.py` and asserts that
   `package_results` is imported only inside `_export_results`, `_import_results`, `_results_plan` and
   `_results_preview`. Each is called only when a box is ticked, or when the record has `results` (the preview).
   The existing import pin of `package_format` (test_package_format.py:1061-1069) gains its new names. Matching
   pins list the `src` modules `package_transfer` and `packages` import.
5. **Nothing opened when unticked.** The export opens test (test_package_export.py:105-141) plants a registry
   beside the workspace. Unticked, no path under it is opened. Ticked, only these are: each version's `cohort.json`
   (the registry's listing, as Datasets › Evaluation data reads it), the runs named for a carried checkpoint, the
   bound files of the versions they were measured on, and the ledgers beside the carried checkpoints. Never
   `usage.jsonl`, `notes.jsonl`, `imported.json`, a lock, `sources/`, or a run named for another checkpoint. The
   import's twin: with the import box unticked, no path under the registry is opened.
6. **Provenance pins.** The hashing site in `test_provenance_pins.ALLOWED` (test_provenance_pins.py:293) moves from
   `copy_member` to the shared piece generator. `package_results` reads through the registry's readers and copies
   with `copy_member`, so it adds no site.

#### I.7.3 Lanes, order and file ownership

P1 to P4 are built and merged. These lanes start from `wt/pk-int`. A file is edited by one lane at a time; every
lane runs its related tests and `lint-imports`; no public name merges without its production caller (A22).

| Lane | Owns | Deliverable | Rough size |
|---|---|---|---|
| **Q1 format** | `src/kg/package_format.py`, `tests/unit/test_package_format.py`, `tests/unit/test_provenance_pins.py` (its row) | I.1: required `lineage` and `results`, allow-list, caps, cross-checks (8 for `null`), pins, `check_member`, path and place in every refusal's words, the import record's every-generation `lineage` | 1 source (~+350 lines), 2 test files, ~40 tests |
| **Q2 results** | `src/evaluation/package_results.py` (new), `src/evaluation/cohort_registry.py` (`publish_staged` only), `src/evaluation/report_store.py` (`imported` kind, `imported.json`, the scan's read), `.import-linter.ini`, `tests/unit/test_package_results.py` (new), the report store's scan test | I.2.3, I.3.3 to I.3.6 and I.5's mark as library functions, on a planted registry | 1 new source (~600 lines), 2 changed (~+150), 1 config, ~45 tests |
| **Q3 transfer** | `src/evaluation/package_transfer.py`, `scripts/export_package.py`, `scripts/import_package.py`, `tests/unit/test_package_export.py`, `tests/unit/test_package_import.py`, `tests/fixtures/package_world.py` (a registry and a measured report) | Decision 6 with the two fingerprint checks, the record's read-back, lineage through the child, results through both jobs, the owned staging | 3 sources (~+500), 1 fixture, ~45 tests |
| **Q4 readers** | `src/api/services/record_states.py`, `src/api/services/results.py`, `src/api/routes/evaluations.py`, and their tests (`test_record_states*.py`, `test_results_service*.py`, the loaded-model route's) | I.5's reads: `measured_where`, `contest_states`' `measured`, the rows, the route's field | 3 sources (~+150), ~20 tests |
| **Q5 service** | `src/api/services/packages.py`, `src/api/services/server_lists.py`, `src/utils/checkpoint_paths.py` (`best_weights`), `src/utils/settings_store.py`, and tests `test_packages_service.py`, `test_server_lists_family*.py`, `test_checkpoint_paths*.py` (its row), `test_server_settings.py` (gate row), `tests/integration/test_package_round_trip.py` | I.2.1, I.2.2, I.3.8, I.4's reader, `_report_items`' `measured` | 4 sources (~+450), ~35 tests, the round trip's 6 steps |
| **P5 GUI** (not built; absorbs I.6) | as F.6, plus `results_segment.py`, `test_page.py` (the Measured row), `models_page.py` (Parent row, record block line, Usage branch), `model_list.py` (grey nodes, `recorded_tests`), `renderers.py` (`RecordedTests`, the shared words), `style.py` (`.shep-fam-gone`), the Datasets import form (the box), the five help topics, the mockup first (skill §12) | I.6 | ~10 sources, ~35 unit tests, 11 browser states |
| **Integration** | `SPEC.md` (this section and its deviations), `docs/ARCHITECTURE.md`, both guides (the registry's Apply gate, the boxes, the rollback note of I.1.8) | Full suite, screenshots, review | docs only |

**Merge order: Q1 → Q2 → Q3 → Q4 → Q5 → P5 → Integration.** Q3 and Q4 share no file and may be built in parallel
once Q2 merges. Q5 follows both: its round trip asserts Q4's rows and drives Q3's children. P5's mockup may start at
once.

### I.8 Tests

Every test of a new guard must fail against a broken variant of that guard; the lane records it (G).

**Unit** (`test_package_format.py`, Q1):

- Round trips with and without lineage and results. A record without `lineage` or `results` reads "does not
  follow its format". `shepherd-package/2` reads `newer`.
- Each cross-check of I.1.5 is refused by its place, and the words carry that place and no value: a gap in the
  lineage, a junction elsewhere, a report for an uncarried checkpoint, a run id not named for its checkpoint, two
  outputs, a version folder holding an unbound name, results in a workspace package, **a model package with
  `results: null` that lists a `results/` member**.
- Paths refused: `results/demo./cohort.json`, `results/x/reports/<run>/report.json` (not flattened),
  `results/x/evaluations.json`, `results/x/<run>/notes.jsonl`, `results/x/<run>/imported.json`.
- The six restated names pinned equal to `cohort_registry`'s.
- `check_member`: never writes, refuses a link, a FIFO without blocking, more and fewer bytes, a digest. Each
  refusal names the package path and the check.
- `scan_package`: a link and a non-file are refused naming the first offending listed path.
- The import record: every generation kept with `carried`, the 1 MB cap, a record without `lineage` skipped.

**Unit** (`test_package_results.py` and the report store's scan, Q2), on a registry planted with one supplied cohort
(ranks), one KG edge set (scores) and one generated split:

- `gather` finds exactly the carried checkpoints' kept reports. It leaves out another checkpoint's report, without
  opening it, a report under a version whose block differs, and, with `binding`, one bound to another graph.
  `staying` counts each by its cause; a ledger record with no kept report counts as `not_kept`.
- `registered` follows the ledger (`find_run` and the report digest), and an unreadable ledger reads false.
- `check_result` is the one check: a test calls it through `gather` and `stage` with the same bad report and gets
  the same refusal.
- `stage` refuses, naming the member, each of: a restamped `cohort.json`, a `samples.json` its manifest does not
  bind, a report's block, a run not named for its checkpoint, an output digest, and a version bound to another
  graph.
- Each conflict of I.3.4 gives its state.
- `commit`: no-replace renames; every published run holds `imported.json` before its rename; a busy usage lock
  leaves the run published with its mark, ▲; registration goes through `register_report` with `environ=None`, only
  for `added` runs; an `already_here` run the exporter registered is not registered and says so; a registry that is
  not the deployment's gives "kept, not registered: not the deployment's registry"; `LedgerBusy` gives "kept, not
  registered".
- `owned_staging`: a refusal inside it leaves no `<registry>/.incoming`.
- The scan: a matching `imported.json` reads `imported`; one naming other report bytes, or one that cannot be read,
  reads `imported_unread`; a usage history that is not UTF-8 changes no mark.

**Unit** (`test_package_export.py`, `test_package_import.py`, Q3):

- *Export:* ancestors unticked carries only the model's run, with the ancestors in `lineage`. A lineage that does
  not meet the runs is refused. Results ticked: the members are exactly I.1.3's; a result the target's binding
  check would refuse stays. Unticked: the planted registry is never opened. A record corrupted on the drive after
  the write is refused at read-back.
- *Decision 6:* a wrong digest at the right size, for each of these, exits 1 and adds nothing (workspaces, sources
  folder and registry unchanged), with words naming the path and "checksum":
  - a source to add;
  - a source already kept;
  - a source with no folder set;
  - `workspace/kg.json` into an existing workspace;
  - a checkpoint and a log of a run already here;
  - a fixture file when one is here;
  - a results member, with and without a registry, and with the import box unticked.
- *The two fingerprint checks:* a package whose `sources/hp.obo` is intact but not the source its dataset record
  names fails at step 2, into a new and an existing workspace alike, before anything is acquired. A package whose
  `workspace/kg.json` is intact against its listing but not the file its split manifest binds fails into an
  existing workspace, as it already does into a new one.
- *The residual:* acquire receiving other bytes after the pass (monkeypatched) exits 1, saying what was kept.
- *Decision 4 kept:* the tests at test_package_import.py:252 and :297 still exit 0.
- *Words against bytes:* a record whose `parent_sha256` differs from the checkpoint is refused by file and field.
- *Lineage:* the import record holds every generation, carried ones with `carried: true`, and a junction the bytes
  do not confirm is refused.
- *Results:* no registry gives ▲ with the rest imported (exit 0). A label holding other data gives ▲. A tampered
  report, restamped in the record, fails the whole import at step 4, and no source is kept. **Run by hand, a
  refusal at step 4 leaves no `<registry>/.incoming`.**

**Unit** (Q4): `measured_where` for here, another server, an unreadable mark and an unscanned store;
`contest_states`' `measured` by run id; the results rows and `long_rows` columns; the loaded-model route's
`measured` on an open surface.

**Unit** (Q5): `ExportForm.from_inputs` and `ImportForm.from_inputs` defaults; `need_bytes` for each box (the NF-1
reuse test, test_packages_service.py); the plan reads no registry unticked; `best_weights_in` for a continued run
whose best epoch is in its parent; the results cause per registry state; the preview's results and version states
and bytes; `nothing_to_add` with new results, ticked and unticked; the start's args, owned paths and inputs with the
import box either way. The family view: lit wins, another workspace wins, a same-name run with other bytes stays ▲,
a grey node is never an item, a carried run deleted later reads grey with the runs above it, the chain cap, a
cycle, an unreadable import record skipped. The registry Apply waits while an import runs.

**Unit** (P5): each surface of I.5's table draws its words for each state; the grey node's dotted look is pinned
apart from `.shep-ctx` and `.shep-fam-bound`; the export form's rows in I.6.1's order; the import form's box and
lines; every help text within `TEXT_BUDGET`.

**Hostile packages** (G.2 gains):

| Package | Refused at | Words |
|---|---|---|
| A source file with a wrong digest at its size | step 1 | "sources/hp.obo does not match the package: its checksum (SHA-256) differs." Nothing added. |
| An intact source its dataset record does not name (restamped) | step 2 | "sources/hp.obo is not the source its workspace's dataset record names: …" |
| An intact `workspace/kg.json` its split manifest does not bind (restamped), into an existing workspace | step 2 | "workspace/kg.json is not the file its split manifest binds: …" |
| A report changed, record not restamped | step 1 | "results/…/report.json does not match the package: …" |
| A report changed, record restamped | step 4, `check_result` | "the package's test results do not pass their own checks: results/…/report.json: …" |
| A results path not flattened, or a ledger under `results/` | `parse_manifest` | Not readable: it lists a file this version does not take |
| Results in a workspace package; `results/` members under `results: null`; a lineage gap | cross-check | Not readable: its record contradicts itself (<place>) |
| A listed member that is a link | step 1, the scan | "the package is not readable: <path> is a link." |
| A lineage naming a parent the child's bytes do not name (restamped) | step 3 | "… which the package's lineage does not hold." |
| A checkpoint entry's words other than the file's (restamped) | step 3 | "… whose parent is not the one its package record lists." |

**CPU round trip** (G.3 gains, `test_package_round_trip.py`, through the real runner):

1. On A, measure the disease child on a fixture cohort with the real measurement, and register it.
2. Export it with both boxes ticked. Import into B with a registry set. B's Models › Results row reads
   `measured: another_server`, and so do the Test page's run, the record in Recorded results beside B's file
   (`contest_states`) and the loaded-model route's answer once that model is loaded. The ledger beside B's file
   holds the run, registered as on A. Every result file is byte-identical, and `imported.json` is beside each.
3. Export the child again from A with ancestors unticked, into a fresh B. B's family view shows the base grey
   (`recorded`), the child lit. `list_checkpoints` and every run choice hold no grey run.
4. Delete the carried base from the first B: the family view shows it grey, with `carried: true`.
5. One flipped byte in a result member fails the whole import. B's workspaces, store and registry are unchanged,
   and B's registry holds no `.incoming`.
6. An import into B with no registry set, and one with the import box unticked, add the model, with "Test results
   not added".

**Browser checks** (G.4 gains): states `mp_export_both`, `mp_export_ancestors_off` (the ▲ lines),
`mp_export_no_registry`, `pkg_import_results`, `pkg_import_results_off`, `pkg_import_results_no_registry`,
`mp_family_grey`, `results_imported` (Results and Compare), `records_imported` (Recorded results and the Diagnosis
card), `test_result_imported`, and `readonly_records_imported` (the read-only viewer's "Recorded results of the
model in use"), each at `LAYOUT_SIZES`. Grey nodes are no tab stop. Each fingerprint is drawn once per screen.

### I.9 Risks

1. **One more read of the package.** The integrity pass reads every member once before the copies, which usually
   come from the page cache next. A package larger than free RAM is read twice: about 1 minute per 1.5 GB on USB 2
   (estimated, not measured). Members never read before are now read once: up to 1.5 GB of sources, and the whole
   package in an import into an existing workspace.
2. **The residual of I.3.2.** A drive that changes its bytes between two reads in one job leaves the source files
   acquired before it kept, and the import refused, saying so.
3. **Reports name the exporting server's folders.** `checkpoint_path`, `data_dir` and R10 evidence paths are inside
   `report.json` (sidecar.py:44-57, :262-263). They cannot be cut without changing the digest the ledger binds. The
   ⓘ says it, and the read-only views keep stripping R10 paths (record_views.py:50-51).
4. **Patient-level data on a drive.** A supplied version's `samples.json`, its exclusions' case ids and each
   `ranks.json` row (cohort_registry.py:1089-1122; measurement.py:421-446) travel when ticked. An export's staging
   left on a pulled drive stays until the next export from that server (C.5). The visible ▲ lines on both forms and
   the ⓘ carry the owner's disclaimer.
5. **Results after `PUBLISHED`.** A full registry disk, `LedgerBusy` or a registry that is not the deployment's
   after the model is published leaves results ▲ not added, or kept and not registered. The job still reads
   imported.
6. **Code-revision skew.** A stricter reader on the target refusing an intact carried result fails the whole import
   (decision 6, literally; owner question Q4). The failure says to import again with the test results left out, or
   to update this server.
7. **A version label taken by other data** cannot be renamed. Its results are ▲ not added.
8. **The registry's Apply waits for any data job**, builds and exports included. That is a little more waiting than
   needed, and simpler than a runner answer for one job kind.
9. **Grey generations the package did not carry are claims** of the exporting server, said so in the details.
10. **A deep or wide lineage** is cut to the nearest 32 generations and 16 files each, with the counts kept. So
    `--lineage` stays under Linux's 128 kB limit for one argument (I.2.4).
11. **The mark can be deleted.** A removed `imported.json` reads as measured here. Without signatures (H.5), a
    file on the server's own disk is the strongest record this design has. An older slot shows no mark (I.1.8).

### I.10 Open points for the owner

True trade-offs only. Each has a design default above, so building need not wait.

1. **The model's best weights in a left-out run.** Default: allowed, and the form now says so as visible ▲ text
   (I.6.1), from the listing's own read of the record (I.2.1). The alternative carries that one run whatever the box
   says: Continue works there, and the package is bigger than the box suggests.
2. **A supplied data version's case source** (`sources/<sha>.json`, cohort_registry.py:1964-1993). Default: not
   carried, since it also holds every case the version excluded, which were never measured. The version still
   verifies and its results register (`kept_contents` checks only files kept in the version itself,
   cohort_registry.py:3566-3580). On the target, its source reference reads as missing in Datasets › Evaluation
   data.
3. **Can the receiving server leave the test data out?** (S3, PK2-UX-10.) Without a choice, the only way for a
   hospital to refuse possibly patient-level data is to unset its results registry for the whole server, although
   decision 2 places its safekeeping on the hospital. Default in this design: a box on the import form, **Add its
   test results and test data**, ticked, with the duty line and an ⓘ (I.6.3). Unticked, no `--registry` is passed,
   nothing under the registry is opened, and the results are "not added: left out on import". Alternatives: the
   box unticked by default, so the hospital opts in as the exporter did; or no box, the import always adding them
   when a registry is set (the addendum then states so on the form).
4. **An intact result this server's reader refuses** (PK2-UX-4). Default: the whole import fails, as decision 6
   reads ("if there is a problem, this import fails"), and the words say to import again with the test results left
   out (which Q3's box makes one click) or to update this server. Alternative: the boundary the owner accepted for
   sources: a checksum or fingerprint mismatch fails the import (I.3.3 checks 1, 3 and the digests of `check_result`),
   while a reader refusing the decoded contents of intact bytes (`build_record`, the version block, the binding)
   makes that version or report ▲ "not added: this server cannot read it (<reader's words>)", and the model is
   imported. The cost of the alternative: a restamped, internally inconsistent result is left out quietly instead of
   stopping the import.

### I.11 Review answers

Each finding of the two reviews of 2026-12-02, and where it is answered.

| Finding | Answer |
|---|---|
| S1, PK2-UX-1 | Fixed: the mark is read once by the store's scan and carried by `record_states` to every surface, the ledger's views, the Diagnosis card, the model list, the read-only view and the API included (I.5, I.6.5, I.8). Registration on import stays, narrowed by S12 and S13. |
| S2 | Fixed: sources against the dataset record, new and reused workspaces alike (I.3.2, I.3.7, G.2). |
| S3, PK2-UX-10 | Owner question Q3, with a box as the default (I.6.3, I.10). |
| S4 | Fixed: the ▲ duty line on the import form and in Done (I.6.3). It shows while the box is ticked and something will be added; unticked, nothing reaches the server. |
| S5 | Fixed: an existing workspace's package files against the split manifest's digests (I.3.2, G.2). |
| S6 | Fixed: `owned_staging` around steps 4 to 7, listed under the script's "What it owns", with a by-hand test (I.3.1, I.8). |
| S7 | Fixed in its first half: cross-check 8 refuses `results/` members under `results: null` (I.1.5, I.7.2). Its second half, passing the format to `_member_kind`, is not needed: with one format (PK2-UX-13) no record of another format lists them. |
| S8 | Fixed: one `check_result`, called by `gather` with the exported workspace's binding and by `stage` (I.2.3). The service's plan alone skips the binding, since it hashes no workspace file; the child's count is final and said. |
| S9 | Fixed: the path in link and non-file words, the place in a record's (I.3.7, I.8). |
| S10, PK2-UX-12 | Fixed: the import record keeps every generation, `carried` said (I.1.7, I.4). |
| S11 | Fixed: the mark is `imported.json` beside the report, read by the scan; the older slot and rollback are stated (I.1.8, I.5). |
| S12 | Fixed: only results this import added are registered (I.3.6). |
| S13 | Fixed: `environ` left `None` (I.3.6). |
| PK2-UX-2 | Fixed: the grey node has its own dotted look and leads with its state. The `elsewhere` boundary stays as built, the reviewer's second option, with the reason (I.4): it names where a run on this server is, and one workspace's view never selects across workspaces. |
| PK2-UX-3 | Fixed: visible ▲ lines, led by the consequence, for unticked ancestors, for best weights in a run that does not go, and for a base in another workspace (I.2.1, I.6.1). |
| PK2-UX-4 | Owner question Q4; the default stays "fails", with a next step (I.3.3, I.3.7, I.10). |
| PK2-UX-5 | Fixed: Compare's **Measured** field (I.5). |
| PK2-UX-6 | Fixed: risk-first leads, one noun pair, the ▲ line only when something goes, each staying cause in its own words; the `--split` claim is dropped (I.2.3, I.6.1, I.6.2). |
| PK2-UX-7 | Fixed: `run_words` on the node and the Parent row; higher generations listed under Details › Earlier (I.4, I.6.4). |
| PK2-UX-8 | Fixed: the export form's rows reordered (I.6.1). |
| PK2-UX-9 | Fixed: versions and bytes to add, the visible line, the registry notice's phrase (I.3.8, I.6.3). |
| PK2-UX-11 | Fixed by S11's durable mark: an unreadable or mismatched mark, or an unscanned store, reads "Where measured: cannot be verified" (I.5). Its third state "neither record found" is not taken: a local result has no mark by design, and inferring "here" from a `test_run` usage entry would make every local result unverifiable whenever its version's usage file cannot be read. |
| PK2-UX-13 | Fixed: one format string, `shepherd-package/1`, with the new keys required; decision row 24 replaced (I.1.1, I.1.8). |
| PK2-UX-14 | Fixed: a next step per reason, Import again secondary, "checksum (SHA-256)" in the lead (I.3.7). |

### I.12 P5 as settled (2026-12-02)

Lane P5-0 settles the mockups' "Changes to the spec this proposes" (`mockups/README.md`, items 1 to 33, with the
design review's PKM-01 to PKM-23) and the owner questions still open, at their defaults. **P5 builds to this section
where it differs from E or I.6.** The words are `src/webui/components/package_panel.py`'s constants (each pinned by
`tests/unit/test_webui_package_panel.py`) and the shared ones of `renderers` (`MEASURED_ELSEWHERE`,
`WHERE_UNVERIFIED`, `FROM_A_PACKAGE`); a status mark is drawn by the renderer (`marked_line`, `status_mark`), so no
constant holds "▲" or "○" (I.6.6 wrote them into `ANCESTORS_LEFT_OUT` and its siblings). The help texts are
`package_panel.TOPIC_HELP`, registered once by the shell beside `renderers.RENDERER_HELP`.

| # | Verdict | What P5 builds, and why |
|---|---|---|
| 1 | Adopted | I3's preview place says nothing while none is chosen: the list's line and the need line already say it (skill §1.2). |
| 2 | Adopted | A package is preselected only when the folder lists exactly one and it is complete: among several, a page never picks for the operator. |
| 3 | Adopted | I1 draws the built `TRANSFER_DIR_MISSING_NOTICE` (`go=False`), then **Look again** on a line of its own; E.2's own I1 words are retired: one notice per cause, one action (skill §9). |
| 4 | Adopted, words of item 21 | The own-disk warning is a ▲ line of its own (I2b under the empty line, the export under the Transfer folder row), never merged into a sentence. |
| 5 | Adopted | The boxes are `gr.Checkbox` fields on the form's edge between summary lists, their info and lines under them (`package_panel.Box`): a box cannot sit in an HTML `dl`. |
| 6 | Adopted | A newer or unreadable row: Holds "○ Not read" (`NOT_READ`), Size its folder's bytes (`PackageItem.size_bytes`, lane Q5), "○ Unknown" where none was measured. |
| 7 | Adopted | Package and Holds keep 9em and 12em, Size is `shep-col-opt`, a name is `CELL_ROOMY`; a `<wbr>` is not drawn in a roomy cell (`style.SHELL_CSS`, the shared rule), so a name is one line while its table has room. |
| 8 | Adopted | The import's stages as built (`IMPORT_STAGE_WORDS`): Read the package, Copy and check the workspace (into one here: Check the workspace), Copy and check the models, Check the test results, Add the source files, Publish; only those that apply (`stage_words`). |
| 9 | Adopted, with a change | One rule for the counts: the models, source files and test results added, each said when not 0, joined "a, b and c"; a new workspace reads "● New: imported from X, with …" (`import_done_html`). E.3's cases are its instances. |
| 10 | Adopted | **Imported (UTC)** is the details' first row, its value the time only: the lead names the package. |
| 11 | Adopted | The job in Models' aside takes E.6's header (`EXPORT_JOB_TITLE`, `EXPORT_JOB_SIDE`): one job, one look. |
| 12 | Adopted, with a change | A generation's task words for every task (`task_words`): "Base model", "Disease model", "Gene model", "Patients-like-me model", and "Task not recorded" when the record names none. |
| 13 | Adopted | "Measured on another server" on one line (`renderers.measured_html`, ``shep-nowrap``). |
| 14 | Adopted, with a change | The aside's title carries the ⓘ `datasets-package`, whose second item now reads "Test results go only from Models, when their box is ticked." (read on Models, the old item pointed at itself). |
| 15 | Adopted | I2 by cause (`EMPTY_DRIVE`, `EMPTY_DRIVE_NEXT`, `EMPTY_OWN_DISK`, `EMPTY_OWN_DISK_NEXT`, `not_packages_words`, `NOT_PACKAGES_NEXT`); the names from `Listing.not_packages` (lane Q5, at most 5), each in code style, the rest counted. |
| 16 | Adopted | The unmark is keyed on the panel's `data-pkg` (`:has`), `aria-current` dropped with it: Datasets' own `PAGE_CSS` and its browser assertion (that page's lane). |
| 17 | Adopted | The preview in the order of its decisions, a complete package kept as its one table row under `CHOSEN` with `CHOOSE_ANOTHER`; refilled after a failed import, the package is one summary row. |
| 18 | Adopted | `LIST_LINE` only while none is chosen; then `IMPORT_NOTE_CHOSEN` closes the form. |
| 19 | Adopted | The grey generations are part of the graph's `data-shape` (Models' lane). |
| 20 | Adopted, with a change | The next step is chosen by the refusal's reason (`EXPORT_NEXT`, `IMPORT_NEXT`), which the job now records (`package_transfer.REFUSAL_ITEM` through `record_refusal`; its words alone were in the record); a reason with none, or a job that recorded none, says the consequence alone. One retry rule (`retry_primary`): primary only for cancelled or interrupted. |
| 21 | Adopted | `OWN_DISK_EXPORT`, `OWN_DISK_IMPORT`; E.12's `OWN_DISK` stays `data_locations.OWN_DISK`, Settings' words only. |
| 22 | Adopted | A dimmed control's phrase beside the buttons it names, else on the first line under them (`.shep-pk-beside`, `.shep-pk-ftline`, the shared sheet); other lines rows of their own. |
| 23 | Adopted, with a change | To copy is the preview's `need_bytes` (the workspaces' disk); "…, the rest already here" only where a run or the fixture of the package is here already. Where it differs from Size because sources and test results go to other disks, the results' bytes are said in their box's info. |
| 24 | Adopted | `not_in_it_words` ("2 earlier runs are not in it: they cannot be trained from here.", one run in the singular) and `BEST_WEIGHTS_HERE`, from `ImportPreview.lineage_grey` and `best_weights_in`. |
| 25 | Adopted | `SHOW_IN_MODELS`, `SHOW_THEM_IN_MODELS` (``data-act="show-models"``, the page's to answer). |
| 26 | Adopted | `NEXT_SERVER` after the eject step, or after `OWN_DISK_DONE` on the server's own disk; its GUI place one unit. |
| 27 | Adopted, with a change | "<path> was damaged on the way." for a checksum or a larger file, "<path> was cut short on the way." for a smaller one (a larger file is not short); the check under Why; one next step (`DAMAGED_NEXT`) for `differs`, `incomplete` and `unreadable`. |
| 28 | Adopted | Cancel's note by what the import has added so far, counted from its source items (`cancel_words`). |
| 29 | Adopted | I1, I2, I2b and I2c: the next step's sentence, then **Look again** on a line of its own. |
| 30 | Adopted | The Workspace row "demo, always included" (with its fixture: "demo and its gene fixture, always included"), the model form's closing note dropped, `BEST_WEIGHTS_LEFT_OUT` "Continuing this model…", and the help item reworded. |
| 31 | Adopted | A model export's Done: `RESULTS_DUTY` when test results went, and each that stayed by its cause (`STAYING_WORDS`). |
| 32 | Adopted | `CHECKED_RECORDED` "○ Not checked: as the package recorded it" and `CHECKED_CARRIED` "● When it was imported"; the Family row of a root not on this server marked `NOT_HERE`. |
| 33 | Adopted | A run's date and time one unit wherever run words sit in a line (`renderers.run_words_html`), a package's name in its own pieces in every row and sentence (`name_pieces_html`). |

**The owner questions, at their defaults (each a one-line change):**

- **Q3 (PKM-04), the import's box:** unticked by default (`packages.ImportForm.include_results = False`, lane Q5;
  mockup I4c): "○ Left out: the model is imported without them." (`RESULTS_LEFT_OUT`).
- **PKM-07, which drive:** the transfer folder is shown by the drive's name and the folder's name, never a path:
  the Transfer folder row reads "Drive STICK, folder shepherd · 31.2 GB free" (the drive's own folder: "Drive STICK
  · …"; on the server's own disk, or with no drive's name read: "Folder shepherd · …"), from
  `FolderFacts.drive_name` and `folder_name` (`folder_words`). The change: `package_panel.SHOW_FOLDER_NAMES`.
- **I.10 Q1, best weights in a left-out run:** allowed, with the ▲ line (`BEST_WEIGHTS_LEFT_OUT`, `ancestors_box`).
- **I.10 Q2, a supplied version's case source:** not carried (lane Q5's `gather`); the forms say nothing of it.

**The mockups' open points, settled:** both export forms put **Size** after the boxes it depends on, ", with the
source files" while that box is ticked (`size_row`); the Model row says its files, its bytes being in Size (each fact
once); the By family count line counts the runs listed here (a grey generation is no run here); a read-only viewer's
two "Operator controls only" lines (the list's and the details') stand, as E.8 allows; the newer-format Details
"Format" line is dropped (no data: P1, P4); "Exported by" reads `PackageItem.revision` and `dirty` (lane Q5). P4's
open point on the sources' words for a folder set and refused stays open (not this lane's).

### I.13 The owner's decisions of 2026-12-06 (the open points closed)

*2026-12-06: taken after Codex's review of `aadf4a8` and its advice on the open points, which the owner read and
adopted. Each closes a point that I.10 or I.12 left at its default; the Deviations above say what was built.*

| # | The point | The decision | What it changes |
|---|---|---|---|
| D1 | I.10 Q3 and I.12's Q3 (PKM-04): the import's **Add its test results and test data** | Stays unticked by default: receiving a model is not receiving its test data. Beside the box the form says which test results and which data versions ticking it would add, not only how many. | Under the box's counts and its own line, a summary list (`datasets_packages.results_named_html`): **Data versions**, the names of those to add; **Test results**, each to add under its model (its run's words and its file) as its test (its data version and when it was measured, from its run id), the first four named and the rest behind "Details ›". The preview carries each result's model (`ImportPreview.results_models`, from the record). |
| D2 | I.12's PKM-07 | The forms keep the transfer folder's short drive and folder names. An operator finds its full location in the existing Settings › Data locations; there is no second path setting. | Data locations already shows an operator the path in effect and a read-only viewer "Set (path hidden)" (D8). The package's ⓘ (`datasets-package`, on Datasets' panel and Models' aside alike) gains "Settings › Data locations shows the transfer folder's full path." |
| D3 | I.10 Q1 | Allowed, with an explicit warning: which weights are missing (their file and run), which continuation on the other server is affected, and nothing silently uses other weights. | Built with PK-R1 (the Deviations of 2026-12-06); its words settled by the review of `ce5406a`: the lead names the file and the run, and its Details › each continuation there (Fine-tune for a base alone); the import's line names the file too. |
| D4 | I.10 Q2 | A supplied version's case source stays not carried. That is never called anonymisation or de-identification: the processed test data a package carries can still hold case-level information. | The duty lines and both results ⓘ say "processed test data" that "may hold case-level information"; no word of the panels, the guides or this spec calls what a package carries anonymised or de-identified. |
| D5 | BACKLOG 91's note F6: a model package carries every saved file of its runs | A "chosen checkpoint only" export is worth doing, as a separate small task; the whole run stays the default. Deploying for inference needs only the chosen weights; reproducing research and continuing training need the whole run. | No code now: BACKLOG 96. |
