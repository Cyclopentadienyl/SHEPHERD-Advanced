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
  `model` ("The model chosen is not listed in this workspace now.", "Its record cannot be read
  here.", "Trained on another dataset than this workspace's.", B.3's live-run words), `name`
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