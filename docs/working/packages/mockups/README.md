# Package screens: mockups (GUI lane P5, before it is built)

**Self-checked by their author, not approved by the owner.** These are static mockups of the package round's
screens, made on 2026-12-02 at base `cfb5de0` (branch `wt/pk-int`: lanes P1 to P4 built, SPEC section I written,
P5 not built), so the owner can see the screens early and redirect them. The author (Claude) checked them against the
WebUI skill (`.claude/skills/webui-design/SKILL.md`) and recorded the measurements below. Nobody else has reviewed
them. They are not the owner's visual acceptance (B27-P). The design they draw is `../SPEC.md` section E (E.0 to E.12)
as amended by section I (the owner's decisions of 2026-12-02: I.6 the UI, I.4 the grey lineage, I.5 the "measured on
another server" mark) and the "Deviations (as built)" section. Where these pages differ from the spec, the difference
is listed under **Changes to the spec this proposes**; where the spec is unclear, contradicts the skill or contradicts
the built service, under **Open points**. Neither changes SPEC.md: P5, or the owner, settles them there.

**What is in the repository:** this README, the states list (`states.json`), the measurements of the 57 screenshots
(`check.json`) and the sources that made them (`src/`). The 27 HTML pages, their `assets/` and `fonts/`, and the PNGs
are not committed, as the Datasets mockups' were not: the steps under **Files** make them again.

## How they were made

The method is the Datasets mockups' (`../../datasets-pipeline/mockups/`), with one difference: Datasets and Models are
built now, so each page starts from the **running page itself** and replaces only what this round adds.

- **The real shell and the real pages.** The service ran from this worktree in a scratch state (`src/run_service.sh`:
  every data folder set, the transfer folder among them). Its world is `src/seed_world.py`'s: the four test source
  files acquired by the real acquisition, the workspace `demo` built from them by the real build, and three models in
  it written as the family graph's test world writes them (a base, a disease fine-tune of its `model-03.pt`, and a
  disease fine-tune of that one, `disease-tuned`). Nothing is trained. `src/capture.cjs` drove the service to five
  base views and saved each body and Gradio's style sheets: Datasets › Workspaces with `demo` selected, the same as a
  read-only viewer, Models with `disease-tuned`'s latest save selected, the same By family, and its Results segment.
- **The code's own CSS, scripts and renderers.** `src/build.py` takes the dashboard's head from
  `src.webui.app.dashboard_head()` (so the layout pass, the fit, the scroll cue and the help bubble run on each static
  page), draws the selected workspace's details with `datasets_page.details_html` on `read_datasets()`, the results
  table with `results_segment.protocol_table_html`, and every mark, notice, phrase, need line, summary list,
  fingerprint, run name and job state with `renderers`' own functions. Buttons, text boxes and boxes are Gradio
  6.30's own markup.
- **Words from the code where it has them:** `renderers.REASONS` (the phrases "Needs a transfer folder", "Operator
  controls only"), `server_settings.TRANSFER_DIR_MISSING_NOTICE` (I1), `data_locations.OWN_DISK` (I2b, X4),
  `build_form.NAME_NOTE` (both name fields), `datasets_page.USE_NOTE`, `renderers.ACQUIRED_WORDS`. **Words the code
  does not have yet** are SPEC E.12's and I.6.6's, kept in `build.py`'s `W` (proposals until P5 pins them), and the
  help texts E.10 and I.6.2 give (`HELPS`), registered on each page so every ⓘ opens.
- **What is new** is `src/mockup.css`: the proposed additions to `datasets_page.PAGE_CSS` and `models_page.PAGE_CSS`,
  tokens only, no new hex.
- **Content is fictional:** package names, sizes, dates, digests of the packages and the transfer folder's contents.
  The workspace, its sources, the three models and their fingerprints are the scratch service's own.
- **Screenshots:** `src/shoot.cjs`, Playwright's Chromium, at 1850 × 960 and 1280 × 720 for every state, and at
  960 × 1080 (stacked) for I4, M3 and G1, each measured into `check.json`. Shot at deviceScaleFactor 1 to keep the 57
  PNGs small (7.4 MB in all).

## The states

| State | Page | What it shows |
|---|---|---|
| `W1_list_footer` | Workspaces | The list's footer **New workspace…** **Import package…** (E.1) and the details' footer **Use for training ›** **Export…** with Use's line under both (E.4). |
| `W2_transfer_unset` | Workspaces | No transfer folder: Import package… and Export… dimmed, each with the phrase "Needs a transfer folder" (`REASONS["transfer_dir"]`), which opens Settings › Data locations. |
| `I1_folder_not_there` | Workspaces | Import package with the folder not there now: the built notice, its step said in words, and **Look again** as the one action. Footer: Close. |
| `I2_empty` | Workspaces | No package in the folder: what will appear and Look again. |
| `I2b_empty_own_disk` | Workspaces | The same on the server's own disk: "▲ On this server's own disk: no drive is mounted there." |
| `I3_packages` | Workspaces | Packages (3) with Look again; the single-select table (Package, Holds, Size, State ⓘ): ● Complete, ✕ Incomplete, ✕ Newer format; none chosen; Import package dimmed with "Choose a package first." At 1280 × 720 the shell's fit drops Size. |
| `I4_chosen_new` | Workspaces | `lab-a-disease-20261202` chosen, a new dataset here. What it adds here: Workspace, Dataset (12 hex ⧉), Models (● New), **Trained from** "○ 2 earlier runs are not in it: Models shows them grey."; ☑ **Add its test results and test data** ⓘ, its counts and the ▲ duty line; Source files, To copy, Exported (UTC) with Details ›; **Workspace name** `lab-a`; the closing note. |
| `I4b_chosen_same` | Workspaces | The folder's only package, preselected: same dataset as demo. Models "○ Already here" and "● New"; results "3 test results to add, 1 already here, on 1 data version already here"; sources "3 to add, 1 already kept here"; no name field. |
| `I5_incomplete` | Workspaces | An incomplete package chosen: "✕ Incomplete: 3 of 14 files are missing or shorter than listed." "Copy the package onto the drive again." The missing paths under Details ›. Import dimmed with "Choose a complete package first." |
| `I6_import_running` | Workspaces | Package import: six stages, the current one's bytes and bar, the note, Importing (Package, Into, Started), **Cancel import** with its line. The openers wait: "A package import is running." |
| `I7_import_done` | Workspaces | The details of demo, selected: "● Imported from demo-disease-20261201: 1 model, 3 source files and 3 test results added.", the ▲ duty line, the row **Imported (UTC)**, Sources "From a package" (E.11) and Data versions (2). |
| `I8_import_failed` | Workspaces | "✕ Not imported: workspace/kg.json does not match the package: its checksum (SHA-256) differs." with I.3.7's next step, Stage, Why and Job under Details ›, the form refilled, **Import again** as a secondary button. |
| `X1_details_footer` | Workspaces | The details' footer alone (the same page as W1). |
| `X2_export_form` | Workspaces | Export workspace: Holds, Size, ☐ **Include the source files** with its info, **Package name** `demo-20261202`, Transfer folder "31.2 GB free", the closing note; Export package, Close. The row stays marked. |
| `X3_export_sources` | Workspaces | The box ticked: Size "674 MB, with the source files". |
| `X4_export_own_disk` | Workspaces | The transfer folder on the server's own disk: ▲ `OWN_DISK` under its row, never refused. |
| `X5_export_running` | Workspaces | Package export: four stages, "312 MB of 674 MB" with its bar, Exporting (Package, Holds, Started), **Cancel export**. |
| `X6_export_done` | Workspaces | "● Exported at 07:44 UTC as demo-20261202." "674 MB, each file read back and checked. Eject the drive on the server's desktop before unplugging it." Close. |
| `X7_export_failed` | Workspaces | "✕ Not exported: the drive did not keep kg.json as written." "No package was written. The form keeps its values." Stage, Why, Job under Details ›; the form refilled; **Export again**. |
| `M1_models_export` | Models | `disease-tuned` selected: **Load this model** and **Export with its workspace…** side by side (E.7's foot grid), Load's note under them. |
| `M2_models_aside` | Models | The aside in the foot's place: Model, Workspace; ☑ **Include the runs it was trained from** ⓘ "2 earlier runs: 5 saved files, 180 MB"; ☐ **Include its test results and test data** ⓘ "They stay on this server."; ☐ Include the source files; Size; Package name `demo-disease-20261202`; Transfer folder; the note. |
| `M3_models_aside_choices` | Models | Ancestors unticked: "▲ Left out: the other server cannot fine-tune, continue or branch from them." and "▲ Continue of this model will be refused there: its best weights are in disease · GATv2 2026-11-29 09:10."; results ticked: "4 test results, measured on 2 data versions: 18 MB", "1 more has no kept report and stays here.", the ▲ duty line. |
| `M4_models_done` | Models | The export done in the aside (header Package export): what was checked, the eject step, "▲ 1 test result stayed here: it does not pass its checks." |
| `G1_family_grey` | Models | By family on the target: the lit `disease-tuned` under two grey generations, each "○ Not on this server", its run words and task words, dotted border, no hover, no pointer, no focus. The Parent row "○ Not on this server: disease · GATv2 2026-11-29 09:10" ⓘ with Details ›. |
| `G2_parent_details` | Models | The same with the Parent row's Details › open: Task, Dataset, Files (12 hex ⧉), Checked here, Earlier, Recorded by. |
| `T1_results_measured` | Models | Results (This family): two disease results, the second with the plain line "Measured on another server" under its registration line (I.5), brought into view in the detail. |
| `R1_readonly` | Workspaces | A read-only viewer: 🔒 New workspace… and 🔒 Import package… with one shared "🔒 Operator controls only" line; Use for training › usable; 🔒 Export… with its own line. |

The demo data: workspace `demo` (built from four source files, fingerprint `fc3af7adba2b…`), its base and two disease
fine-tunes; the transfer folder holds `lab-a-disease-20261202` (a model package of another dataset, its two earlier
runs left out, with test results and sources), `demo-20261128` (incomplete) and `lab-c-20261201` (a newer format); in
I4b another drive holds only `demo-disease-20261201` (the same dataset as demo).

## Design choices and why

- **One place per job, as the build's.** Every form and every job takes the details panel's place (E.0); the openers
  stay in their footers. The import form and a job unmark the list's row, the export form keeps it (E.4).
- **Footers hold buttons first, then each control's line on a row of its own** (E.0, E.1, E.4), so a line never shares
  a row with a button (skill §2). Use's line keeps its words.
- **A box is a field, not a summary row.** The boxes (Include the source files, the two Models boxes, Add its test
  results) are drawn on the form's edge between summary lists, each with its notes and its ▲ lines under it: a
  `gr.Checkbox` cannot sit in an HTML `dl`, and its own label says what the row's key would.
- **Groups stand apart:** 8 px inside a group, 16 px before a box, a summary list or a field (skill §2).
- **Status is mark, colour and word:** ● Complete, ✕ Incomplete, ✕ Newer format, ○ Unknown, ○ Already here, ● New,
  ○ Not on this server, ▲ for what does not block (the duty lines, the left-out lines, own disk, what stayed), ✕ for the
  failures. Red only on failures.
- **Each fact once.** The package's size is in the table, its bytes to copy in the preview; the dataset fingerprint
  only where no listed workspace holds it (I4), the relation in its place (I4b, E.0).
- **The grey generation has a look no node has:** a dotted border (`--shep-grey-600`, 6.95:1 on its ground), the
  panel's grey ground and the secondary text (8.45:1), no hover fill, no pointer, no focus stop (I.4).

## Changes to the spec this proposes (2026-12-02)

Proposals for P5 or the owner to settle in SPEC.md; nothing here is decided.

1. **I3 (E.2): no "3 packages are in the folder: choose one." in the preview's place.** The list's line ("Choose one to
   see what it adds here…") and the dimmed button's need line ("Choose a package first.") already say it: three
   "choose" on one screen (skill §1.2).
2. **I3/I4b (E.2): preselect only when the folder lists exactly one package and it is complete** (I4b). E.2's
   "Exactly one complete package is preselected. With several, none is" also reads as "the one complete package among
   several"; the mockup takes the first reading.
3. **I1 (E.2): the built notice, with its step as words and Look again as the one action.** E.2 gives I1 its own words
   ("If it is on a USB drive, plug it in on the server, then look again", Details "Why: …"); P2 built
   `TRANSFER_DIR_MISSING_NOTICE` with another step and details. The mockup draws the built notice with `go=False`, so
   the page has one action (skill §9), and adds **Look again** under it.
4. **I2 own disk (E.2, D.2) and X4 (E.5): the code's `OWN_DISK` sentence on a ▲ line of its own**, under the empty
   line and under the Transfer folder's "31.2 GB free", instead of E.2's and E.5's merged sentences.
5. **E.2, E.5, I.6.1, I.6.3: boxes on the form's edge**, between summary lists (above), not as summary rows.
6. **E.2 newer and unreadable rows: Holds and Size read "○ Unknown"** (their record is not read; E.2 gives no words).
7. **E.2 and E.9: the table's Package and Holds columns keep a least width** (9em, 12em), so the shell's fit drops
   Size (`shep-col-opt`) at the display floor; with cells that wrap freely the table never overflows and the fit drops
   nothing (the names broke into three lines at 1280 × 720).
8. **E.3 stages in the order as built and in I:** Read the package, Copy and check the workspace, Copy and check the
   models, Check the test results, Add the source files, Publish (E.3 lists the sources second; P3's deviation moved
   them after the models, and I.3.1 puts the results before them).
9. **E.3 Done with three counts:** "Imported from <package>: 1 model, 3 source files and 3 test results added." (E.3
   and I.6.3 give two-count forms only).
10. **E.3: the details' Imported (UTC) row first**, beside the lead that names the same import.
11. **E.7: the job in the aside takes E.6's header** ("Package export", "the latest export"), as on Datasets.
12. **I.4 and I.6.4: a task generation's words "Disease model"**, as the base's "Base model" (I.4 gives only the
    base's).
13. **I.5: "Measured on another server" on one line** in Results' State cell (it wrapped to four lines in the Models
    detail's column; the table already scrolls sideways in its wrap).
14. **Help: the Models aside's title carries the ⓘ `datasets-package`** as both Datasets forms do (E.10 names only those).

## Open points (where SPEC E/I is unclear, contradicts the skill or the built service)

Recorded for P5; each is also in the delivery's `spec_gaps`.

- **Preselection** (E.2 I3): which reading of "Exactly one complete package is preselected" (change 2).
- **I1's words** (E.2 against `server_settings.TRANSFER_DIR_MISSING_NOTICE`, lane P2) and its two next steps against
  the skill's one action (change 3).
- **Own-disk words**: E.2's and E.5's merged sentences against `data_locations.OWN_DISK` (change 4).
- **Boxes in summary lists** (E.2, E.5, I.6.1, I.6.3 give them as rows): not buildable in Gradio as written (change 5).
- **Size and form order differ between the two export forms**: E.5 puts Size before the box, I.6.1 after the three
  boxes. One order for both (Size after the boxes it depends on) would read alike.
- **The model's own bytes**: I.6.1's Model row says its files, not its bytes, while the ancestors' row says both.
- **Stage order and Done's three counts** (changes 8, 9).
- **Grey task words** (change 12) and **the By family count line**: whether "1 family, 1 run, 2 saved files" counts
  grey generations is not said (the mockup counts runs here only).
- **Export failures have no next step**: E.6 gives "No package was written. The form keeps its values." for every
  B.5 cause; a drive that did not keep a file, or is full, needs one (I.3.7 gives the import's).
- **Read-only, two "Operator controls only" lines** (E.8, R1): the list's (New workspace…, Import package…) and the
  details' (Export…, whose cause Use does not share). E.8's "one line where shared" allows it; confirm.
- **I.6.2's `datasets-package` text** says "Test results and test data go only when ticked on Models.": read on the
  Models aside itself (change 14) it points at itself.
- **The built service (`src/api/services/packages.py` at `cfb5de0`) does not return yet** what these screens draw
  from I: `ExportForm` has no `include_ancestors`/`include_results`, `ExportPlan` no `ancestor_runs`/`ancestor_files`/
  `ancestor_bytes`/`best_weights_in`/`results`/lineage (today `run_files` and `run_bytes` add the model's run and
  its ancestors together, so neither M2's Model row nor its "2 earlier runs: 5 saved files, 180 MB" can be said apart);
  `ImportForm` has no `include_results`, `ImportPreview` no `lineage_grey`, `results`, `results_versions`,
  `results_cause`, `results_bytes`; `check_import`'s "Everything in it is here already." ignores results. These are
  I.2.1 and I.3.8's planned fields (Q lanes), not P5's.
- **The built service and E.2's I4 rows**: "Exported by" (the record's revision) and "Package record" are in the
  preview's private `_manifest` only; the Newer-format Details "Format" line has no data (P1 and P4 deviations: dropped).
- **Sources' words for a folder set and refused** (P4's open point): the preview says "the source files folder cannot
  be used", a start says "no source files folder is set"; I.3.5 settles it for results, not for sources.

## Self-check (measured on each of the 57 screenshots, `check.json`)

- **Text floor:** the smallest text drawn is 14 px in every shot.
- **No sideways scroll** of the page in any shot. Side by side (1850 × 960, 1280 × 720) the frame never scrolls; the
  three stacked shots (960 × 1080) scroll the page as a whole, as the app's stacked arrangement does.
- **One scroll region per panel**: at most one in any panel; the 25 regions that hold more than they show all carry the
  shell's cue (`data-shep-more`), 4 of them where the edge falls in a gap (the edge cue). At 1850 × 960 only I4, I7,
  I8, G2 and T1 need one.
- **Overlaps:** no two drawn controls overlap (each box cut by its scroll region's edge; a control inside a closed
  Details › is not drawn and not counted).
- **Clipping:** no text is clipped by its own box.
- **Footers in view:** every footer button is inside the window in every shot.
- **Mark contrast:** every status mark's shape is at least 6.5:1 on its ground (3:1 needed) and every mark's word at
  least 6.5:1 (4.5:1 needed); the grey generation's dotted border 6.95:1 and its text 8.45:1.
- **Looked at by the author, and fixed after looking:** the Models selects drew empty (a captured field keeps its value
  in a property: the capture now writes it as an attribute); the box's notes sat 20 px under it (a summary list was in
  the same block); the closing notes had no gap above them (the page's `.shep-ds-what` reset); the package table
  squeezed names into three lines at the floor (change 7); the Imported row went into the list the narrow table only
  shows; the model export's job kept the form's header (change 11); a test overlap counted a Copy inside a closed
  Details ›.
- **Not checked here:** keyboard focus was not walked; Firefox was not run; the skill's other check sizes and the
  shared walk (`walk_ui`, `layout_problems`) were not run on these static pages (P5's states run them, SPEC G.4);
  axe-core is not installed. The family graph's orientation and the shell's fit are the captured page's and the
  static page's own pass; nothing was resized live.

## Files

In the repository:

- `states.json`: the 27 states, in order, with their page, what each shows, and which are also shot stacked.
- `check.json`: the self-check's measurements of the 57 screenshots, by state and size.
- `src/seed_world.py`: the scratch world (sources, workspace, three models).
- `src/run_service.sh`: the scratch service, never on real data.
- `src/capture.cjs`: captures the five base views.
- `src/build.py`: composes the states.
- `src/mockup.css`: the proposed PAGE_CSS additions.
- `src/shoot.cjs`: screenshots and measures.

**To make them again** (`W` a scratch folder; `PY` the repository's Python; Node with Playwright):

1. `$PY src/seed_world.py $W/data` (it builds `demo` itself; the folder must not hold one).
2. `MOCKUP_WORK=$W src/run_service.sh 8931`, then `node src/capture.cjs http://127.0.0.1:8931/ui/ $W/cap`.
3. `$PY src/build.py $W/cap $W/out $W/data`, then `node src/shoot.cjs $W/out`: the pages, `shots/` and `check.json`.
