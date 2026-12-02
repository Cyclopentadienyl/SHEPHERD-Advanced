# Package screens: mockups (GUI lane P5, before it is built)

**Self-checked by their author, not approved by the owner.** These are static mockups of the package round's
screens, made on 2026-12-02 at base `cfb5de0` (branch `wt/pk-int`: lanes P1 to P4 built, SPEC section I written,
P5 not built), so the owner can see the screens early and redirect them. The author (Claude) checked them against the
WebUI skill (`.claude/skills/webui-design/SKILL.md`) and recorded the measurements below. A design review of the
first round (findings PKM-01 to PKM-23, 2026-12-02) was answered the same day: **Review of 2026-12-02** below says
what changed for each. They are not the owner's visual acceptance (B27-P). The design they draw is `../SPEC.md`
section E (E.0 to E.12) as amended by section I (the owner's decisions of 2026-12-02: I.6 the UI, I.4 the grey
lineage, I.5 the "measured on another server" mark) and the "Deviations (as built)" section. Where these pages differ
from the spec, the difference is listed under **Changes to the spec this proposes**; where the spec is unclear,
contradicts the skill or contradicts the built service, under **Open points**; what only the owner can settle, under
**For the owner**. None of them changes SPEC.md: P5, or the owner, settles them there.

**What is in the repository:** this README, the states list (`states.json`), the measurements of the 61 screenshots
(`check.json`) and the sources that made them (`src/`). The 29 HTML pages, their `assets/` and `fonts/`, and the PNGs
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
  fingerprint, run name, package name and job state with `renderers`' own functions. Buttons, text boxes and boxes
  are Gradio 6.30's own markup. One script stands in for one the static page cannot run: the family graph's
  orientation (`model_list.FAMILY_JS`'s `decide()`, which Gradio's `js_on_load` runs in the app) is `build.py`'s
  `FAMILY_DECIDE_JS`, the same measure, run once the page and its fonts are in.
- **Words from the code where it has them:** `renderers.REASONS` (the phrases "Needs a transfer folder", "Operator
  controls only"), `server_settings.TRANSFER_DIR_MISSING_NOTICE` (I1), `build_form.NAME_NOTE` (both name fields),
  `datasets_page.USE_NOTE`, `renderers.ACQUIRED_WORDS`. **Words the code does not have yet** are SPEC E.12's and
  I.6.6's and this round's proposals, kept in `build.py`'s `W` (proposals until P5 pins them), and the help texts
  E.10 and I.6.2 give (`HELPS`), registered on each page so every ⓘ opens.
- **What is new** is `src/mockup.css`: the proposed additions to `datasets_page.PAGE_CSS` and `models_page.PAGE_CSS`,
  tokens only, no new hex.
- **Content is fictional:** package names, sizes, dates, digests of the packages and the transfer folder's contents.
  The workspace, its sources, the three models and their fingerprints are the scratch service's own.
- **Screenshots:** `src/shoot.cjs`, Playwright's Chromium, at 1850 × 960 and 1280 × 720 for every state, and at
  960 × 1080 (stacked) for I4, M3 and G1, each measured into `check.json`. Shot at deviceScaleFactor 1 to keep the 61
  PNGs small (7.8 MB in all).

## The states

| State | Page | What it shows |
|---|---|---|
| `W1_list_footer` | Workspaces | The list's footer **New workspace…** **Import package…** (E.1) and the details' footer **Use for training ›** **Export…** with Use's line under both (E.4). |
| `W2_transfer_unset` | Workspaces | No transfer folder: Import package… and Export… dimmed, each with the phrase "Needs a transfer folder" (`REASONS["transfer_dir"]`) **beside** the buttons it names, which opens Settings › Data locations; Use's line under the details' buttons. |
| `I1_folder_not_there` | Workspaces | Import package with the folder not there now: the built notice, its step said in words, and **Look again** on a line of its own. Footer: Close. |
| `I2_empty` | Workspaces | The folder is on a mounted drive and holds nothing: "No package is in this drive's transfer folder." "On the other server, export into its transfer folder on this drive." Look again. |
| `I2b_empty_own_disk` | Workspaces | No drive is mounted there: "No package is in the transfer folder.", "▲ Not on a drive: the transfer folder is on this server's own disk.", "Plug in the drive the package is on." Look again. |
| `I2c_not_packages` | Workspaces | The drive's folder holds a folder that is not a package: "1 folder in it is not a package: `shepherd`", "A package may be inside it: set the transfer folder to that folder in Settings › Data locations." Look again. |
| `I3_packages` | Workspaces | Packages (3) with Look again; the single-select table (Package, Holds, Size, State ⓘ): ● Complete, ✕ Incomplete, ✕ Newer format (Holds "○ Not read", its folder's size); none chosen; Import package dimmed with "Choose a package first." Names on one line at 1850 × 960; at 1280 × 720 the shell's fit drops Size. |
| `I4_chosen_new` | Workspaces | `lab-a-disease-20261202` chosen, a new dataset here. The table keeps its row under **Chosen package** with **Choose another**. What it adds here, in the order of its decisions: **Workspace name** `lab-a`; ☑ **Add its test results and test data** ⓘ, its counts and the ▲ duty line; Dataset (12 hex ⧉, ● New), Models (● New), **Trained from** "○ 2 earlier runs are not in it: they cannot be trained from here." and the ▲ best-weights line; Source files, To copy, Exported (UTC) with Details ›; the closing note. |
| `I4b_chosen_same` | Workspaces | The folder's only package, preselected: same dataset as demo. Workspace "Same dataset as demo…", the results box and its lines, Models "○ Already here" and "● New", sources "3 to add, 1 already kept here", To copy "212 MB, the rest already here"; no name field. |
| `I4c_results_off` | Workspaces | For the owner (Q3): I4 with the import box unticked by default, "○ Left out: the model is imported without them." |
| `I5_incomplete` | Workspaces | An incomplete package chosen: "✕ Incomplete: 3 of 14 files are missing or shorter than listed." "Export it again onto the drive on the server it came from." The missing paths under Details ›. Import dimmed with "Choose a complete package first." |
| `I6_import_running` | Workspaces | Package import: six stages, the current one's bytes and bar, the note, Importing (Package, Into, Started), **Cancel import** with "Removes its unfinished files. Nothing has been added yet." The openers wait: "A package import is running." |
| `I7_import_done` | Workspaces | The details of demo, selected: "● Imported from demo-disease-20261201: 1 model, 3 source files and 3 test results added. **Show it in Models ›**", the ▲ duty line, the row **Imported (UTC)** "2026-12-02 08:10", Sources "From a package" (E.11) and Data versions (2). |
| `I8_import_failed` | Workspaces | "✕ Not imported: workspace/kg.json was damaged on the way." "Nothing was added. Export it again onto the drive on the server it came from." Stage, Why (the checksum), Job under Details ›; the form refilled, its package as one row; **Import again** as a secondary button. |
| `X1_details_footer` | Workspaces | The details' footer alone (the same page as W1). |
| `X2_export_form` | Workspaces | Export workspace: Holds, Size, ☐ **Include the source files** with its info, **Package name** `demo-20261202`, Transfer folder "31.2 GB free", the closing note; Export package, Close. The row stays marked. |
| `X3_export_sources` | Workspaces | The box ticked: Size "674 MB, with the source files". |
| `X4_export_own_disk` | Workspaces | The transfer folder on the server's own disk: "▲ Not on a drive: the package stays on this server's own disk." under its row, never refused. |
| `X5_export_running` | Workspaces | Package export: four stages, "312 MB of 674 MB" with its bar, Exporting (Package, Holds, Started), **Cancel export**. |
| `X6_export_done` | Workspaces | "● Exported at 07:44 UTC as demo-20261202." "674 MB, each file read back and checked. Eject the drive on the server's desktop before unplugging it. Then, on the other server: Datasets › Import package…" Close. |
| `X7_export_failed` | Workspaces | "✕ Not exported: the drive did not keep kg.json as written." "No package was written. Try another drive, then export again." Stage, Why, Job under Details ›; the form refilled; **Export again** as a secondary button. |
| `M1_models_export` | Models | `disease-tuned` selected: **Load this model** and **Export with its workspace…** side by side (E.7's foot grid), Load's note under them. |
| `M2_models_aside` | Models | The aside in the foot's place: Model, Workspace "demo, always included"; ☑ **Include the runs it was trained from** ⓘ "2 earlier runs: 5 saved files, 180 MB"; ☐ **Include its test results and test data** ⓘ "They stay on this server."; ☐ Include the source files; Size; Package name `demo-disease-20261202`; Transfer folder. |
| `M3_models_aside_choices` | Models | Ancestors unticked: "▲ Left out: the other server cannot fine-tune, continue or branch from them." and "▲ Continuing this model will be refused there: its best weights are in disease · GATv2 2026-11-29 09:10."; results ticked: "4 test results, measured on 2 data versions: 18 MB", "1 more has no kept report and stays here.", the ▲ duty line. |
| `M4_models_done` | Models | M3's export done in the aside (header Package export): "420 MB, each file read back and checked.", the eject step and the other server's step, the ▲ duty line, "▲ 1 test result stayed here: it has no kept report." |
| `G1_family_grey` | Models | By family on the target: the lit `disease-tuned` under two grey generations, each "○ Not on this server", its run words and task words, dotted border, no hover, no pointer, no focus. Left to right at 1850 × 960, top to bottom at 1280 × 720 (the orientation pass with the grey generations counted). The Parent row "○ Not on this server: disease · GATv2 2026-11-29 09:10" ⓘ with Details ›; the Family row "○ Not on this server: run base · 2026-11-28 10:15". |
| `G2_parent_details` | Models | The same with the Parent row's Details › open: Task, Dataset, Files (12 hex ⧉), Checked here "○ Not checked: as the package recorded it", Earlier, Recorded by. |
| `T1_results_measured` | Models | Results (This family): two disease results, the second with the plain line "Measured on another server" under its registration line (I.5), brought into view in the detail. |
| `R1_readonly` | Workspaces | A read-only viewer: 🔒 New workspace… and 🔒 Import package… with one shared "🔒 Operator controls only" beside them; Use for training › usable; 🔒 Export… with its own phrase beside it, Use's line under both. |

The demo data: workspace `demo` (built from four source files, fingerprint `fc3af7adba2b…`), its base and two disease
fine-tunes; the transfer folder holds `lab-a-disease-20261202` (1.5 GB: a model package of another dataset, its two
earlier runs left out, with test results and sources), `demo-20261128` (incomplete) and `lab-c-20261201` (a newer
format, 1.1 GB on disk); in I4b another drive holds only `demo-disease-20261201` (the same dataset as demo); in I2c
the drive's transfer folder holds only a folder `shepherd`, with a package inside it.

## Design choices and why

- **One place per job, as the build's.** Every form and every job takes the details panel's place (E.0); the openers
  stay in their footers. The import form and a job unmark the list's row and drop its `aria-current`; the export form
  keeps it (E.4). The look is keyed on what the place holds (`#shep-ds-pkg-panel[data-pkg]`), as the build panel's
  is.
- **Footers hold buttons first.** A dimmed control's phrase (five words at most, R-WHY) stands beside the buttons it
  names while their row holds it, else on the first line under them; every other line (Use's note, a need line, a
  cancel note) is a row of its own under the buttons (skill §2, E.0).
- **The import preview in the order of its decisions.** Once a complete package is chosen, the table keeps its row
  (Choose another brings the rest back), and What it adds here starts with what the operator decides: the workspace's
  name, then the test results box with its duty line. What the package carries and what it costs follow, then the
  record behind Details ›. So whenever **Import package** is enabled, the name, the box and its ▲ duty line are in
  view, at 1850 × 960 and at the display floor (measured: `decisions` in `check.json`).
- **A box is a field, not a summary row.** The boxes (Include the source files, the two Models boxes, Add its test
  results) are drawn on the form's edge between summary lists, each with its notes and its ▲ lines under it: a
  `gr.Checkbox` cannot sit in an HTML `dl`, and its own label says what the row's key would.
- **Groups stand apart:** 8 px inside a group, 16 px before a box, a summary list or a field (skill §2).
- **Status is mark, colour and word:** ● Complete, ✕ Incomplete, ✕ Newer format, ○ Not read, ○ Already here, ● New,
  ○ Not on this server, ○ Not checked, ▲ for what does not block (the duty lines, the left-out lines, not on a drive,
  what stayed), ✕ for the failures. Red only on failures.
- **Warnings lead with the consequence.** "Not on a drive: the package stays on this server's own disk."; "2 earlier
  runs are not in it: they cannot be trained from here."
- **Each fact once.** The package's size is in the table, its bytes to copy in the preview (equal where nothing is
  here yet, with the reason where they differ); the dataset fingerprint only where no listed workspace holds it (I4),
  the relation in its place (I4b, E.0); the package's name once in the import's done state.
- **Every message ends in its one next step,** where the operator's next act is: the other server's export (I2), the
  drive (I2b), Settings › Data locations (I2c), another drive (X7), a new export (I5, I8), the other server's import
  (X6, M4), the model just added (I7). A retry whose cause is the medium is secondary (I8, X7).
- **The grey generation has a look no node has:** a dotted border (`--shep-grey-600`, 6.95:1 on its ground), the
  panel's grey ground and the secondary text (8.45:1), no hover fill, no pointer, no focus stop (I.4).
- **Names and times break only where they may:** package names through `name_pieces_html` in every row and sentence,
  whole on one line while their table has the room; a run's date and time one unit (`.shep-nowrap`).

## Changes to the spec this proposes (2026-12-02)

*Settled the same day by lane P5-0 in `../SPEC.md` §I.12 (each adopted, adopted with a change, or rejected, with
why), with the owner questions below at their defaults; P5 builds to §I.12.*

Proposals for P5 or the owner to settle in SPEC.md; nothing here is decided. Items 1 to 14 come from the first round;
15 to 33 from the design review of the same day (finding ids in brackets).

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
4. **I2 own disk (E.2, D.2) and X4 (E.5): a ▲ line of its own**, under the empty line and under the Transfer folder's
   "31.2 GB free", instead of E.2's and E.5's merged sentences; its words are item 21's.
5. **E.2, E.5, I.6.1, I.6.3: boxes on the form's edge**, between summary lists (above), not as summary rows.
6. **E.2 newer and unreadable rows: Holds reads "○ Not read" and Size the folder's bytes on disk** (measured without
   reading the record; E.2 gives no words, and "○ Unknown" twice beside "✕ Newer format" said one fact three
   times) [PKM-11].
7. **E.2 and E.9: the table's Package and Holds columns keep a least width** (9em, 12em), so the shell's fit drops
   Size (`shep-col-opt`) at the display floor; **a package name is `CELL_ROOMY`**, one line while the table has the
   room (at 1850 × 960) [PKM-10]. `name_pieces_html`'s `<wbr>`s break even under the roomy cell's `nowrap`
   (Chromium): `mockup.css` hides them inside a roomy cell, a proposal for the shared rule in `style.py`. The table
   sits on the panel's one content edge (the shared wrapper's 16 px inset dropped inside the form).
8. **E.3 stages in the order as built and in I:** Read the package, Copy and check the workspace, Copy and check the
   models, Check the test results, Add the source files, Publish (E.3 lists the sources second; P3's deviation moved
   them after the models, and I.3.1 puts the results before them).
9. **E.3 Done with three counts:** "Imported from <package>: 1 model, 3 source files and 3 test results added." (E.3
   and I.6.3 give two-count forms only).
10. **E.3: the details' Imported (UTC) row first**, beside the lead that names the same import, **and its value the
    time only** ("2026-12-02 08:10"): the lead names the package [PKM-15].
11. **E.7: the job in the aside takes E.6's header** ("Package export", "the latest export"), as on Datasets.
12. **I.4 and I.6.4: a task generation's words "Disease model"**, as the base's "Base model" (I.4 gives only the
    base's).
13. **I.5: "Measured on another server" on one line** in Results' State cell (it wrapped to four lines in the Models
    detail's column; the table already scrolls sideways in its wrap).
14. **Help: the Models aside's title carries the ⓘ `datasets-package`** as both Datasets forms do (E.10 names only those).
15. **E.2 I2 by cause** [PKM-01]. A folder on a mounted drive that holds nothing: "No package is in this drive's
    transfer folder." / "On the other server, export into its transfer folder on this drive." Folders that are not
    packages: their names, relative to the transfer folder, visible (not under Details ›): "1 folder in it is not a
    package: `shepherd`" / "A package may be inside it: set the transfer folder to that folder in Settings › Data
    locations." (I2c). "Plug … in" only where no drive is mounted (I1, I2b). C.1 needs the skipped folders' names
    (at most a few), not only their count (open point below).
16. **E.4 and E.0: the unmark keyed on the place** [PKM-02]: `.shep-datasets:has(#shep-ds-pkg-panel:is([data-pkg="import"],
    [data-pkg="job"])) #shep-ds-table tr.shep-on` drawn unmarked, as `PAGE_CSS` does for `#shep-ds-build-panel`, and
    the row's `aria-current` dropped while the import form or a package job holds the place. G.4 gains a browser
    assertion: no row has `aria-current` while `data-pkg` is `import` or `job`.
17. **E.2 I4 and I.6.3: the preview in the order of its decisions** [PKM-03]: **Workspace name** first (for a new
    dataset the row is the field itself, replacing "New to this server, under the name below."; the Dataset row says
    "● New" beside its fingerprint), then the test results box with its count and duty line, then Dataset, Models and
    Trained from, then Source files, To copy and Exported (UTC) with Details ›. **A complete package chosen keeps
    its table row only**, under "Chosen package" with **Choose another** at the title row's end; an incomplete or
    unreadable one keeps the whole table (another must be chosen). Refilled after a failed import (I8), the package
    is one summary row. G.4 gains an assertion: whenever Import package is enabled, the name field, the box and its
    duty line are wholly in view at 1850 × 960 and 1280 × 720.
18. **E.2: the list's line only while none is chosen** [PKM-12]; once one is, "Nothing is copied until you import."
    opens the closing note ("Nothing is copied until you import. Every file is checked again on this server before
    anything is added.").
19. **I.4 and I.6.4: the grey generations are part of the graph's `data-shape`** [PKM-05], so `FAMILY_JS` decides the
    orientation again with them counted (`family_rows`' lineage goes into the shape token and the fit measure). G.4
    gains: at the display floor the selected lit node is wholly in view, or its region shows its cue.
20. **E.6 and B.5: every export failure gives its cause's next step** [PKM-06]: the drive did not keep a file, or
    was removed or replaced: "Try another drive, then export again."; full: "Free space on the drive, or try another,
    then export again."; cannot write: "Choose a folder this service can write in Settings › Data locations."; a
    run changed while copied: "Export again once it has stopped changing."; a kept source damaged: "Get that source
    again in Datasets › Sources, then export again."; the consumer check: "Rebuild the workspace, then export
    again."; a name appeared: "Choose a new name, then export again." "The form keeps its values." is dropped from
    E.3 and E.6 (the refilled form shows it). **One retry rule for both jobs:** Import again and Export again are
    secondary while the cause is the medium or outside the form, primary only for a passing cause (interrupted,
    cancelled).
21. **E.5, E.2 I2, D.2: the own-disk warning leads with its consequence on the forms**: export "▲ Not on a drive: the
    package stays on this server's own disk."; import "▲ Not on a drive: the transfer folder is on this server's own
    disk." then "Plug in the drive the package is on." [PKM-08]. `data_locations.OWN_DISK` stays Settings' words.
22. **E.0, E.1, E.4: a dimmed control's phrase beside the buttons it names** [PKM-09], on their row while it holds
    it, else on the first line under them, before any other control's line; need lines and notes stay rows of their
    own. (E.0's "each control's line on a row of its own under the buttons" holds for everything but the phrase.)
23. **E.2: the chosen package's size and To copy agree where nothing is here yet** [PKM-13]; where they differ, To
    copy says why: "212 MB, the rest already here · 230 GB free here".
24. **I.6.3 Trained from: what the missing runs cost** [PKM-14]: "○ 2 earlier runs are not in it: they cannot be
    trained from here.", and when the model's best weights are in one, I.6.1's line here too: "▲ Continuing this
    model will be refused here: its best weights are in disease · GATv2 2026-11-29 09:10."
25. **E.3 Done: the lead closes with "Show it in Models ›"** when models were added ("Show them in Models ›" for
    several) [PKM-15].
26. **E.6 Done: a line for the other server** after the eject step: "Then, on the other server: Datasets › Import
    package…" (on the own disk: after "It is on this server's own disk.") [PKM-16].
27. **I.3.7 and E.2 I5: plain words in the lead, one next step** [PKM-17]: "Not imported: workspace/kg.json was
    damaged on the way." with the check ("does not match the package: its checksum (SHA-256) differs") under Details
    › Why; "…was cut short on the way." for the larger/smaller variants. One next step for `differs`, `incomplete`
    and a member's `unreadable`, and for I5's Incomplete: "Export it again onto the drive on the server it came
    from." G.2's pinned substring moves to the Why row.
28. **E.3 Cancel import's note by stage** [PKM-18]: before "Add the source files", "Removes its unfinished files.
    Nothing has been added yet."; after it, "Removes its unfinished files. The 3 source files already added stay."
29. **I1, I2, I2b, I2c: one pattern** [PKM-19]: the next step's sentence, then **Look again** on a line of its own;
    no sentence says "look again" itself.
30. **I.6.1 and E.7: the Workspace row carries its fact, "demo, always included"**, and the note "A model always
    travels with the workspace it was trained on." is dropped [PKM-20]. **`BEST_WEIGHTS_LEFT_OUT`** reads
    "▲ Continuing this model will be refused there: its best weights are in {run}.", and `models-export-ancestors`'s
    second item "Continuing this model is refused there if its best weights are in one." (`help.budget_problems`: no
    problem).
31. **I.6.1 E.6 Done for a model export: when test results went, the RESULTS_DUTY ▲ line** after the eject step, as
    I.6.3 does for import; what stayed names its own cause ("1 test result stayed here: it has no kept report.")
    [PKM-21].
32. **I.6.4 Checked here: "○ Not checked: as the package recorded it"** (`carried`: "● When it was imported"), and
    the Family row of a root not on this server: "○ Not on this server: run base · 2026-11-28 10:15" [PKM-22].
33. **E.9: run words and package names in every new row break only where they may** [PKM-23]: a run's date and time
    in `.shep-nowrap` wherever run words sit in a line (Models rows, Parent, Earlier, the best-weights lines, grey
    nodes); package names through `name_pieces_html` in rows and sentences (Importing, Exporting, the done leads,
    Recorded by), not only the table.

## For the owner

Two review findings are choices only the owner makes; the mockups draw the spec's design default in both.

- **Q3, the import box's default** [PKM-04]. Choice: ticked (I.6.3's default, I4) or unticked, so adding possibly
  patient-level data is the receiving operator's own act (`I4c_results_off`). With change 17, the box and its ▲ duty
  line are now in view whenever Import package is enabled, at both sizes, so the ticked default is no longer hidden
  at the floor. **Recommendation: unticked**, as the export's box is: decision 2 places the data's safekeeping on the
  hospital, so the hospital's opt-in should be as explicit as the exporter's, and I4c shows the cost is one visible
  line ("○ Left out: the model is imported without them.") and one click.
- **Showing which drive or folder** [PKM-07]. Choice: keep E.0 (no path; a mismatch between the two servers is
  diagnosed only in Settings) or show the drive's volume label or the folder's last segment as a token on the
  Transfer folder row and in the import header ("On drive STICK · 31.2 GB free", "from STICK › shepherd"), with
  "Change in Settings ›". **Recommendation: show the volume label and the folder's name, never the mount path**: it
  keeps E.0's reason (no absolute path) and is the only on-screen way to confirm the destination before exporting
  and to spot two servers reading different folders (the I2c case).

## Open points (where SPEC E/I is unclear, contradicts the skill or the built service)

Recorded for P5; each is also in the delivery's `spec_gaps`.

- **Preselection** (E.2 I3): which reading of "Exactly one complete package is preselected" (change 2).
- **I1's words** (E.2 against `server_settings.TRANSFER_DIR_MISSING_NOTICE`, lane P2) and its two next steps against
  the skill's one action (change 3).
- **Boxes in summary lists** (E.2, E.5, I.6.1, I.6.3 give them as rows): not buildable in Gradio as written (change 5).
- **Size and form order differ between the two export forms**: E.5 puts Size before the box, I.6.1 after the three
  boxes. One order for both (Size after the boxes it depends on) would read alike.
- **The model's own bytes**: I.6.1's Model row says its files, not its bytes, while the ancestors' row says both.
- **Stage order and Done's three counts** (changes 8, 9).
- **Grey task words** (change 12) and **the By family count line**: whether "1 family, 1 run, 2 saved files" counts
  grey generations is not said (the mockup counts runs here only).
- **Read-only, two "Operator controls only" phrases** (E.8, R1): the list's (New workspace…, Import package…) and the
  details' (Export…, whose cause Use does not share). E.8's "one line where shared" allows it; confirm.
- **I.6.2's `datasets-package` text** says "Test results and test data go only when ticked on Models.": read on the
  Models aside itself (change 14) it points at itself.
- **The built listing** (`server_lists.list_packages`, C.1) counts the folders that are not packages (`skipped`) but
  does not name them: I2c (change 15) needs their names, relative to the transfer folder, capped.
- **The built service (`src/api/services/packages.py` at `cfb5de0`) does not return yet** what these screens draw
  from I: `ExportForm` has no `include_ancestors`/`include_results`, `ExportPlan` no `ancestor_runs`/`ancestor_files`/
  `ancestor_bytes`/`best_weights_in`/`results`/lineage (today `run_files` and `run_bytes` add the model's run and
  its ancestors together, so neither M2's Model row nor its "2 earlier runs: 5 saved files, 180 MB" can be said apart);
  `ImportForm` has no `include_results`, `ImportPreview` no `lineage_grey`, `best_weights_in`, `results`,
  `results_versions`, `results_cause`, `results_bytes`; `check_import`'s "Everything in it is here already." ignores
  results. These are I.2.1 and I.3.8's planned fields (Q lanes), not P5's; change 24 adds `best_weights_in` to the
  preview.
- **The built service and E.2's I4 rows**: "Exported by" (the record's revision) and "Package record" are in the
  preview's private `_manifest` only; the Newer-format Details "Format" line has no data (P1 and P4 deviations:
  dropped); a newer or unreadable package's folder size (change 6) is not measured by `PackageItem` today.
- **Sources' words for a folder set and refused** (P4's open point): the preview says "the source files folder cannot
  be used", a start says "no source files folder is set"; I.3.5 settles it for results, not for sources.
- **Settings › Data locations' Transfer folder row** (E.11) is not mocked here, although it is the first step every
  operator takes.

## Review of 2026-12-02 (PKM-01 to PKM-23)

Each finding, what the mockups now draw, and the change it proposes.

| Finding | Now | Change |
|---|---|---|
| PKM-01 I2's wrong next step | I2 by cause: I2 (a drive, nothing in it), I2b (no drive), I2c (folders that are not packages, named) | 15 |
| PKM-02 the row stayed marked | `mockup.css`'s rule now applies (`:has` on `data-pkg`); `aria-current` dropped; measured (`rowMarked`) in 13 import and job states at every size | 16 |
| PKM-03 decisions below the fold | preview reordered, table kept to its row, I8 refilled with one package row; name, box and duty line measured in view in I4, I4b, I8 at every size | 17, 18 |
| PKM-04 Q3 box default | for the owner, with I4c drawn | — |
| PKM-05 lit node clipped at the floor | grey generations in `data-shape`; top to bottom at 1280 × 720; the selected node measured whole (`famSel`) | 19 |
| PKM-06 X7 without a next step | "Try another drive, then export again."; Export again secondary; one rule for both jobs | 20 |
| PKM-07 which drive | for the owner | — |
| PKM-08 own-disk condition, not consequence | "▲ Not on a drive: …" on both forms | 21 |
| PKM-09 Export's phrase under Use's note | phrases beside the buttons they name (W2, R1) | 22 |
| PKM-10 table inset, names broken | table on the panel's edge; names whole at 1850 × 960 (`CELL_ROOMY`); Size dropped at the floor | 7 |
| PKM-11 "○ Unknown" twice | "○ Not read" and the folder's size | 6 |
| PKM-12 "Choose one" with one chosen | the line only while none is chosen | 18 |
| PKM-13 1.6 GB against 1.5 GB | both 1.5 GB; I4b says "the rest already here" | 23 |
| PKM-14 Trained from's cost | "they cannot be trained from here" and the best-weights line | 24 |
| PKM-15 the package named twice, no next step | Imported (UTC) the time only; "Show it in Models ›" | 10, 25 |
| PKM-16 no bridge to the other server | "Then, on the other server: Datasets › Import package…" in X6 and M4 | 26 |
| PKM-17 code in the lead, two remedies | "was damaged on the way", SHA-256 under Why, one next step in I5 and I8 | 27 |
| PKM-18 Cancel's note | "Nothing has been added yet." by stage | 28 |
| PKM-19 Look again three ways | one pattern | 29 |
| PKM-20 "Its workspace", "Continue of" | "demo, always included", note dropped; "Continuing this model" | 30 |
| PKM-21 M4 against M3 | 420 MB, "it has no kept report", the duty line | 31 |
| PKM-22 bare "No", Family row | "○ Not checked: …"; Family row marked | 32 |
| PKM-23 tokens broken at the floor | run times whole, package names by `name_pieces_html` in every new row | 33 |

## Self-check (measured on each of the 61 screenshots, `check.json`)

- **Text floor:** the smallest text drawn is 14 px in every shot.
- **No sideways scroll** of the page in any shot. Side by side (1850 × 960, 1280 × 720) the frame never scrolls; the
  three stacked shots (960 × 1080) scroll the page as a whole, as the app's stacked arrangement does. The one region
  that scrolls sideways is T1's results table in its own wrap, as built.
- **One scroll region per panel**: at most one in any panel; the 27 regions that hold more than they show all carry the
  shell's cue (`data-shep-more`), 5 of them where the edge falls in a gap (the edge cue). At 1850 × 960 only I4, I4c,
  I7, I8, G2 and T1 need one.
- **Overlaps:** no two drawn controls overlap (each box cut by its scroll region's edge; a control inside a closed
  Details › is not drawn and not counted).
- **Clipping:** no text is clipped by its own box.
- **Footers in view:** every footer button is inside the window in every shot.
- **Mark contrast:** every status mark's shape is at least 6.5:1 on its ground (3:1 needed) and every mark's word at
  least 6.5:1 (4.5:1 needed); the grey generation's dotted border 6.95:1 and its text 8.45:1.
- **New this round:** `rowMarked` (the list's row drawn unmarked and without `aria-current` in the 13 import and job
  states, marked in the details and export states); `decisions` (with Import package or Import again enabled, the
  name field, the results box and its duty line wholly in view in I4, I4b and I8 at every size; I4c has no duty line,
  its box unticked); `famSel` (the selected family node wholly in view in G1 and G2 at every size: left to right at
  1850 × 960, top to bottom at 1280 × 720 and stacked); `sidewaysRegions`.
- **Looked at by the author, and fixed after looking:** in the first round, the Models selects drew empty, the box's
  notes sat 20 px under it, the closing notes had no gap above them, the package table squeezed names at the floor,
  the Imported row went into the list the narrow table only shows, the model export's job kept the form's header, and
  a test overlap counted a Copy inside a closed Details ›. In this round, the review's 23 findings (above); then, from
  looking: the Family row's first rewrite swallowed the next row's markup; the roomy mark sat on the cell, where the
  shell's rule does not reach; `<wbr>` broke names inside a roomy cell; I8's duty line fell under the edge at the
  floor (the refilled form now shows its package as one row); "Settings › Data locations" and "Datasets › Import
  package…" broke at "›"; the done state's ▲ lines sat tight under its lead.
- **Not checked here:** keyboard focus was not walked; Firefox was not run; the skill's other check sizes and the
  shared walk (`walk_ui`, `layout_problems`) were not run on these static pages (P5's states run them, SPEC G.4);
  axe-core is not installed. The shell's fit and the family graph's orientation are the static page's own pass;
  nothing was resized live.

## Files

In the repository:

- `states.json`: the 29 states, in order, with their page, what each shows, and which are also shot stacked.
- `check.json`: the self-check's measurements of the 61 screenshots, by state and size.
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
