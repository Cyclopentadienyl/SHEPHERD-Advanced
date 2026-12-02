# Datasets page mockups (T00 step 4, CP0)

**Self-checked by their author, not approved by the owner.** These are static mockups of the Datasets
page's three views, made at base `f5f7f28` (branch `claude/datasets-pipeline`) on 2026-11-29, before any of
this round's UI is built. The author (Claude, T00) checked them against the WebUI skill and recorded the
numbers below. Nobody else has reviewed them. They are not the owner's visual acceptance (B27-P), and they do
not close H01. The GUI lane builds to them (INTERFACE_SPEC §5.6). A deviation it finds necessary is recorded
there, not here.

**What is in the repository** (committed 2026-11-29 with the round's CP0 record): this README, the states list
(`states.json`), the measurements of the 52 screenshots (`check.json`) and the sources that made them (`src/`).
The 26 HTML pages, their `assets/` and `fonts/`, and the PNGs are not committed, as the ops-wiring mockups' PNGs
were not: the steps under Files make them again, and the round's delivery package carries the screenshots.

**2026-12-02: the browser upload is retired** (the owner's rule of 2026-12-01: the client sees only the web
interface; every dataset and model exists only on the server, and the client only has the server download and
manage datasets, build training sets and serve models). What these mockups draw of it is no longer the product:
Add a file's **This computer** and **Choose a file…** (S2, S9, S10), S9's sending state and **Cancel sending**, a
file "added from this computer" (S8) and a sent file's failure (S12), and Evaluation data's case file from this
computer. As built now, Add a file is its title over the import folder's pick and **Add** alone, and Evaluation
data's case file comes from the import folder only (INTERFACE_SPEC's CP0 status, the record of 2026-12-02). The
mockups, their states table and their self-check are left as they were made, as the record of the round's design;
they are not regenerated.

## The GUI lane's changes (2026-11-29)

The GUI lane (INTERFACE_SPEC §5.6, stage G3) made INTERFACE_SPEC §5.6.1's changes in `src/build.py` and
regenerated the pages, the states list and the self-check. Still self-checked by their author, not approved by the
owner; H01 stays open. Each changed row of the table below carries a dated note with the words it replaced.

- **Item 1, S6's "Then"** says the rule the code has: "Not tried: the first address answered with a whole file, and
  a file that fails its check is not followed by the next address."
- **Item 2, S9 and Add a file**: sending only stages the file, so "The check then runs on the server." reads "It is
  checked when you press Get." S9's lead names the file ("◌ Sending mondo-2026-11-03.obo"), the figures beside the
  bar, as the intake lane's receiver draws them (its review fix B-R1).
- **Item 3, the one batch**: "Download N files" reads "Get N files" (S2, S4, S7, S10, and the Get column's ticks),
  "Tick a file to download." reads "Tick a file to get.", and "None yet. Download it, or add one below." reads
  "None yet. Get it, or add one below."
- **Item 4, three states added**: `S11_sources_interrupted`, `S12_sources_sent_failed` (a sent file is sent again,
  never retried) and `B6_build_interrupted` (before its publish; a build interrupted after its publish is complete
  and reads as B5). 29 states, 58 screenshots.
- **Item 5, size words**: "Up to 250 MB" for the roles other than MONDO (was 256 MB; §4.2's decimal limits).
- **Item 6, kind words**: "Supplied cohort version" and "KG edge set" in E2, E3, E4 and E6 (the app's one wording
  of a kind, §2.9).
- **The sources folder's notice and phrase** are the settings lane's (`server_settings.SOURCES_DIR_NOTICE`,
  `renderers.REASONS["sources_dir"]`): `build.py` imports them where it drew its CP0 proposal (open point 7,
  closed).

The screens as built differ from these pages where INTERFACE_SPEC §5.6.1's dated G1, G2 and G3 blocks say (the
role order, Add a file without This computer until the intake lane's component merges, eight build stages, and
others); those blocks are the record, as this README's first paragraph says.

*2026-11-29, the GUI lane's stage G4 (Sources' Add a file › This computer, built on the intake lane's one control,
`file_intake`):* S9's sending words in `src/build.py` are the words that control draws: "◌ Sending
mondo-2026-11-03.obo", the bar with "31.2 of 53.4 MB" beside it, "Keep this page open until the file is sent." and
**Cancel sending**. "It is checked when you press Get." (item 2's words, above) is no longer drawn while a file is
sent: once sent, the role's row says "Sent, not checked yet" and Get's line counts it ("1 sent from this computer."),
which say the same where the reader then looks. The pages and S9's two screenshots were made again
(`check.json`: S9 at 1280 × 720, its details' content 631 px, was 652; no other change); still self-checked, not
owner-approved. The built group differs from S2, S9 and S10 as INTERFACE_SPEC §5.6.1's dated G4 block says (From
offers Import folder first, chosen when the page opens; the limit stands beside Choose a file…).

*2026-11-29, the GUI lane's fix stage (the lane's design review):* the built This computer now stacks as S9 does:
Choose a file…, then under it, on its edge, the limit, the file held and a send (Cancel sending drawn as Choose a
file… is); only D8's phrase stands beside the button. The mockups are unchanged.

*2026-12-02:* This computer, S9's sending state and the sent states are retired with the browser upload (the
record at the top of this file); the mockups are unchanged.

## How they were made

- **The real shell, not a copy of it.** The service ran from the repository at `f5f7f28` in a scratch state
  (`src/run_service.sh`: `cfg` with an empty registry, an import folder and one synthetic `demo` workspace from
  `scripts/setup_demo.py`; `first` with nothing set). `src/capture.cjs` saved, once per state of the header
  (operator, first use, read-only viewer), the page's body and Gradio's own style sheets.
- **The code's own CSS and scripts.** `src/build.py` takes the dashboard's head from
  `src.webui.app.dashboard_head()`: HELP_CSS, SHELL_CSS and its tokens, the tab groups, every page's PAGE_CSS,
  and the shell's scripts. So the layout pass, the fit, the scroll cue and the help bubble run on each static
  page as they run in the app. The fonts are the app's IBM Plex files (`fonts/`).
- **The real renderers.** Status marks, notices, summary lists, fingerprints, reason phrases and need lines come
  from `renderers.status_mark`, `notice_block`, `summary_list`, `fingerprint_value`, `phrase_line` and
  `need_words`. Buttons, text boxes, selects, radios, segmented controls and checkboxes are Gradio 6.30's own
  markup, copied from Fine-tune, Models and Test.
- **What is new** is `src/mockup.css`: the proposed additions to `datasets_page.PAGE_CSS`. It uses tokens only
  and adds no new hex.
- **Content is fictional.** Workspace names, digests, counts, dates and URLs are made up. The URLs are the
  defaults of INTERFACE_SPEC §4.1.
- **Screenshots:** `src/shoot.cjs`, preinstalled Playwright Chromium, deviceScaleFactor 2, at 1850 × 960 and
  1280 × 720: 52 screenshots, measured into `check.json`. Today's page was shot too, for comparison. The
  screenshots are in the delivery package, not here.
- **Viewing them:** make them (Files, below), then open any `*.html` file in a browser. Each one is a static file
  that links `assets/` and `fonts/`.

## The page

- **The view switch is level 3.** It is the app's segmented control (`.shep-seg`, kept whole), placed over both
  panels on the page's ground: **Workspaces** (the default) · **Sources** · **Evaluation data**, as in spec
  §2.10 and §4.4.
  - The task's "Datasets (default)" is Workspaces, and its "Download & import" is Sources.
  - Build is not a fourth view. It is Workspaces' **New workspace…**, as in §4.4.
- **Every view has one form:** a list on the left, and the selected item's details on the right.
  - Each panel is one scroll region between its header and its footer, with the shell's cue.
  - Each view has one primary action, in a panel footer, beside its one line of words.
  - Today's Datasets page has the same form, so nothing about it is new to the user.
- **A form takes the details' place.** That covers New workspace and Import a version. There is no third panel
  and no drawer over the list. At 1280 × 720 the two panels still fit side by side: the list's minimum is 32 to
  40 rem and the details' is 31 rem.

## What each state shows

| File | State | What it shows |
|---|---|---|
| `W1_workspaces_zero` | zero | No workspaces folder. The table's place holds the one notice: "○ No workspaces folder is set. Choose one in Settings › Data locations", with Details ›. New workspace… and Use for training are dimmed, each with the phrase "Needs a workspaces folder". The header chip reads "GPU jobs: not set up" (captured from the first-use service). |
| `W2_workspaces_empty` | empty | The folder is set and holds no workspace. The list says so, then names the next step ("build one from the four source files with New workspace"). Use for training is dimmed with "No workspace is listed yet." |
| `W3_workspaces_list` | has workspaces | Two rows: a build from files and the synthetic demo. The details hold the fingerprint with Copy, the disease split and the seeds. **Fine-tune tasks** (from `task_readiness`): Disease, with the gap named. **Sources (4)**: role, declared version, 12-hex digest and how it was acquired, joined by digest. Then Manifest contents ›, and Data versions (0) pointing to Evaluation data. Primary: **Use for training ›**. |
| `B1_build_form` | form | **New workspace**: Name; the four source files as four selects (option: declared version · digest); Samples (train, val, val disease fraction, seed, feature size) under one line saying the shared rules check them. MONDO has two ready files and no default, so **Build workspace** is dimmed with "Choose a MONDO file first." |
| `B2_build_refused` | refusal | The name is taken. The field-level ✕ is under the Name box, and the reason beside the dimmed Build is "Choose a new name." This is `check_build_form`'s words, shown before any work starts (A14). |
| `B3_build_running` | running | **Workspace build · the latest build**: the seven stages of §2.8 (● done, spinner on the current one, the rest plain), a line saying the build runs on the server and that nothing is listed until it is checked and published, and the inputs it was started with (the job's snapshot). **Cancel build** (secondary) names what it removes. New workspace… shows "A workspace build is running." |
| `B4_build_failed_long` | failed, long error | The lead is "✕ Not built: too few training diseases for 2,400 samples.", followed by its consequence and the next step. The stage, the long reason, the rule and the build log are behind Details ›. The form keeps its values, and the primary is **Build again**. |
| `B5_build_done` | done | The new workspace is selected in the list, because it is this tab's own build. Its details open with "● New: your build published it." The primary stays Use for training ›: nothing switches Training or what is served (A19). |
| `B6_build_interrupted` | interrupted *(2026-11-29, the GUI lane: added, item 4)* | A build the service stopped before its publish: the grey lead "○ Interrupted when the service stopped.", then "Nothing was published. The form keeps its values.", the form refilled from the job's record and **Build again**. A build interrupted after its publish is complete and reads as B5. |
| `S1_sources_zero` | zero | No source files folder. There is one notice and one next step, its link to Settings › Data locations ("Choose one in…"). Download is dimmed with "Needs a source files folder". Nothing else is shown. |
| `S2_sources_empty` | empty | The folder is set and holds nothing. All four roles are ticked, and the primary reads **Get 4 files** *(2026-11-29, the GUI lane: was "Download 4 files", INTERFACE_SPEC §5.6.1 item 3)*. MONDO's details show its configured source (then the OWL fallback, built-in, Change source…), "Files (0)", and the **Add a file** group (From: This computer / Import folder). |
| `S3_sources_acquired` | acquired | Every role has a ready file. MONDO also has a digest-named file with no receipt: "○ Unknown" version, "○ Not checked" with **Check**, "○ Origin unknown" (§2.6). Nothing is ticked, so Get is dimmed with "Tick a file to get." *(2026-11-29, the GUI lane: was Download and "Tick a file to download.", item 3)* Add a file is shown From: Import folder (a pick list, and Add). |
| `S4_sources_running_known` | running, known total | MONDO "◌ 23.4 of 53.4 MB" with a bar, which is drawn only because the server declared the length. Gene annotations shows "Waiting". The footer holds the dimmed Get *(2026-11-29, the GUI lane: was Download)*, **Cancel download**, and the job line "◌ Downloading 1 of 2: MONDO". The details' Add a file is dimmed with "A source download is running." |
| `S5_sources_running_unknown` | running, unknown total | Gene annotations "◌ 12.1 MB received", with no bar and no percent. MONDO shows "● 1 file new, 07:46 UTC". |
| `S6_sources_failed_long` | failed, long error | The row says "✕ Not kept". The details lead with "✕ Not kept: the file is an HTML page, not an ontology." and the three ways forward. Behind Details › are the level reached, the level refused at, the full reason, the asked and answering addresses, and why OWL was not tried: "Not tried: the first address answered with a whole file, and a file that fails its check is not followed by the next address." *(2026-11-29, the GUI lane: was "the OWL address was not tried: a refused file stops the list", a rule the code does not have; item 1)* The primary is **Retry MONDO**, and the job line reads "✕ Download ended: 1 of 2 files not kept." |
| `S7_sources_cancelled` | cancelled | The row reads "○ Cancelled at 23.4 MB" and nothing was kept. The footer reads **Get 1 file** *(2026-11-29, the GUI lane: was "Download 1 file")* and "○ Cancelled at 07:45 UTC. Nothing was kept." |
| `S8_sources_done` | done | "● Downloaded 2 files at 07:44 UTC." Disease annotations, selected, shows two ready files: one downloaded, one added from this computer. |
| `S9_sources_sending` | running (browser) | Sending a file from this computer: "◌ Sending mondo-2026-11-03.obo", the bar with "31.2 of 53.4 MB" beside it, then "**Keep this page open until the file is sent.** It is checked when you press Get." and **Cancel sending** (§2.3). *(2026-11-29, the GUI lane: the lead names the file and the figures stand beside the bar, as the intake lane's receiver draws them (its B-R1); "The check then runs on the server." became "It is checked when you press Get.": sending only stages the file, item 2)* *(2026-11-29, the GUI lane's G4: "Keep this page open until the file is sent." alone, as `file_intake` draws it; the row's "Sent, not checked yet" says the rest once the file is sent)* |
| `S10_sources_readonly` | read-only | Captured from a read-only request: the header chip reads "🔒 Read-only: forwarded by a proxy". Get *(2026-11-29, the GUI lane: was Download)*, Choose a file… and Change source… carry the lock, with "Operator controls only" beside Get (D8's phrase). The checkboxes are dimmed, and Check is not drawn. |
| `S11_sources_interrupted` | interrupted *(2026-11-29, the GUI lane: added, item 4)* | A download the service stopped: the row reads "○ Interrupted at 1.2 MB", the job line "○ Interrupted when the service stopped. Nothing was kept.", and the primary **Get 1 file**. A download interrupted after every file was kept reads "● Interrupted after every file was kept: the download is complete." |
| `S12_sources_sent_failed` | failed, a sent file *(2026-11-29, the GUI lane: added, item 4)* | A file sent from this computer failed its check when Get ran: MONDO's row keeps "● 1 file" with "✕ Not kept" under it; the details lead "✕ Not kept. The file holds no MONDO term." with "Send the file again from this computer." (a sent file is not retried, §2.6); no Retry, so Get stays the primary, dimmed with "Tick a file to get.", over the job line "✕ Get ended: 1 of 1 file not kept." |
| `E1_eval_zero` | zero | No results registry. The registry's own notice, and Import version… dimmed with its phrase. |
| `E2_eval_list` | list | The **Workspace** select is the shared selection, with its fingerprint under it. The versions mapped against its graph are listed by version, kind, role, size and import date. The details hold kind, role, cases, manifest digest with Copy, workspace (by relation), source file and measures. Primary: **Open in Test ›**. |
| `E3_eval_form` | form | **Import a version**: Kind (Supplied cohort version · Generated split · KG edge set *(2026-11-29, the GUI lane: was "Supplied cases" and "Graph edges": the app's one wording of a kind, item 6)*); case file from the import folder or this computer; Role and Lost terms; Version label; **Preview**. Import is dimmed with "Preview first." |
| `E4_eval_preview` | preview | The preview is bound to its inputs: workspace and fingerprint, kind and role, source and digest, cases read and kept, Rejected (14) "Which and why ›", Unmapped terms "Which ›". **Import** is enabled and says what it writes. |
| `E5_eval_stale_two_line` | two-line warning | The workspace was switched to demo after the preview. The left panel says that no version is mapped to demo yet. A two-line "▲ This preview no longer matches the form…" sits above the old preview, and Import is dimmed with "Preview again first." (A16) |
| `E6_eval_edges_no_checkpoint` | refusal, kind gap | A KG edge set *(2026-11-29, the GUI lane: was "Graph edges")* with no checkpoint in the workspace. Only the Checkpoint field and Preview are dimmed, with "Train a base on Research › Training first." The other kinds are not blocked (T05.4). |
| `E7_eval_generated` | kind gap | Generated split offers train and val only, and says why test is not offered and what to use instead (T05.3). |
| `E8_eval_done_back_to_test` | done | The version just imported is selected, with "● Imported at 08:03 UTC.". The page was opened from Test, so the primary is **Back to Test ›** (`return_to="test"`, §2.10). |

## States table

| State | Workspaces and Build | Sources | Evaluation data |
|---|---|---|---|
| zero (no folder set) | W1 | S1 | E1 |
| empty | W2 | S2 | E5's list (no version for that workspace) |
| acquired / listed | W3 | S3 | E2 |
| running | B3 (stages) | S4 (known total), S5 (unknown total), S9 (browser sending) | not drawn: Import runs inside the request (spec G9) |
| failed | B4 | S6; S12, a sent file (2026-11-29) | E5 and E6 are refusals, not failures |
| cancelled | not drawn: as B4, with a grey "○ Cancelled" lead and the form kept | S7 | not applicable |
| interrupted (2026-11-29) | B6; after its publish, B5 | S11 | not applicable |
| done | B5 | S8 | E8 |
| read-only | not drawn: as S10 (lock on New workspace…, Use for training stays usable) | S10 | not drawn: as S10 (lock on Import version…) |
| long error | B4 (lead and Details ›) | S6 (lead and Details ›) | not applicable |
| two-line warning | not drawn | not drawn | E5 |
| refusal beside a control | B1, B2 | S1, S3, S4 | E3, E6 |

## Design choices and why

- **One job, drawn once, where its items are.** A download's progress is in the role rows it fills, with one
  job line and Cancel in the Sources footer. A build's progress is in the details' place, as its stages.
  - The other view says only why its own action waits, as a need line beside the dimmed control ("A source
    download is running.").
  - This narrows spec §2.10's single "data job card, whichever started last". It is the same reader
    (`last_job`, `cancel_job(id)`), drawn by kind. A card above both panels repeated each fact that the rows
    and the stages already show.
- **Real bytes, never a guess.**
  - A bar is drawn only when the total is declared, and the number always stands beside it.
  - An unknown total shows bytes received.
  - There is no percent text and no ETA (T03.2).
- **Status is colour, shape and word, and quiet when normal.** The marks are ● Ready to build, ○ None yet,
  ○ Not declared, ○ Unknown, ○ Origin unknown, ◌ Running, ✕ Not kept and ▲ for the stale preview.
  - Missing states keep their own words. A file that declares no version reads "Not declared", never "—" (G5).
  - Red appears only on failures and refusals.
- **Refusals stand beside what they disable.** Every dimmed control has, beside it, either its cause's phrase
  (R-WHY) or one need line in the page's words.
  - Setting causes are said once per screen, by the one notice with its GUI path as the link.
  - Long reasons sit behind Details ›, on the lead's last line (R-DETAILS). Nothing auto-dismisses.
- **Identity in three layers.**
  - Tables give a short label: the role name, the declared version, a count.
  - Details give the 12-hex digest with Copy.
  - The full provenance is one click away.
  - Raw files are never shown as belonging to a workspace. A workspace's details list the digests it was built
    from, joined to the receipts (G5, §2.6).
- **The words come from §4.4:** HPO, MONDO, Disease annotations, Gene annotations (with the file name
  secondary); Download; Add a file; Change source…; Check; New workspace…, then Build workspace; Import
  version…, Preview, then Import; Open in Test ›, or Back to Test ›.
  - **Small changes made here:** "Not declared" under a "Version" header, in place of "Version not declared".
    Primaries name their count or target ("Download 4 files", "Retry MONDO"; "Get 4 files" since 2026-11-29,
    §5.6.1 item 3).
  - **Workspaces table:** the Sources cell names the two ontology releases joined by a comma, never a " · "
    chain. All four sources are in the details.
- **Retired words.** The CLI build commands under the list are gone, as the spec retires them. The guides keep
  the CLI. The "Data versions" empty line now points to Evaluation data.
- **Restraint.**
  - No icon, tint or box is added: no box sits inside another, and no colour carries meaning on its own.
  - Text uses three sizes and two weights, and nothing is under 14 px.
  - Every panel keeps one content edge.
  - The empty space under a short list is left empty, never filled.

## Self-check (measured on every one of the 52 screenshots)

- **Text floor:** the smallest text drawn in the page is 14 px in every shot.
  - The walk covers every text node of the page that is drawn and not kept only for a screen reader.
  - An early build had 12.6 px digests inside an `info=` line. They were moved to a line of their own.
- **Layout:** both sizes are side by side (`data-shep-layout="side"`), and the page never scrolls sideways.
- **Scroll regions and cues:**
  - At most one scroll region per panel.
  - Each of the 16 regions that hold more than they show carries the shell's cue. That is the fade over words,
    or the edge cue in 6 cases where the edge falls in a gap.
  - At 1850 × 960, only the preview states (E4, E5) need a region to scroll.
- **Overlap:** no two drawn controls overlap. Each box is measured as drawn, cut by its scroll region's edge.
- **Clipping:** no text is clipped by its own box.
- **Looked at by the author, and fixed after looking:**
  - A form region squeezed its fields to slivers, so a form's blocks keep their own height.
  - The fields were centred by Gradio's auto margin, so they now sit on the panel's edge.
  - A lone failure lead broke into one word a line, so it now uses the one notice form.
  - The From choice was truncated, so it is kept whole.
  - Checkboxes did not draw their checked state, so they now use Gradio's checkbox class.
  - Dates broke at their hyphens, so dates and states are kept whole.
  - "New workspace…." ended in a double stop.
  - Add a file named the wrong role.
  - A running build drew two spinners for one job.
  - A done line repeated the build time from the table.
  - A failed role said its reason twice. The row now says "Not kept", and the details give the reason.
  - An empty version table showed bare headers. It now says what will appear.
- **Not checked here:**
  - Contrast was not measured: only existing tokens are used, and no new colour.
  - Keyboard focus was not walked.
  - Firefox was not run.
  - The stacked and portrait arrangements were not shot, and neither were the skill's other check sizes. The
    GUI lane's shared walk covers them (§5.6, A17).
  - axe-core is not installed.

## Open points for the GUI lane and the owner (recorded, not decided here)

1. **The job's place (above).** Per kind and in its view, or one card over both panels as §2.10 says. The
   mockups take the per-kind form.
2. **Preview spans its panel's width.** That is the shell's own rule for the one action of a fieldless area,
   and today's Test drawer does the same. If the owner finds it heavy, Preview could stand in the footer before
   Import.
3. **Sources at zero setup** shows only the notice. Showing the four roles and their configured sources (they are
   settings, not files) would say what will be fetched, at the cost of the "one next step" calm.
4. **`.shep-link`** is defined per page (Fine-tune, Models), and this page adds a third copy. It is a candidate
   for SHELL_CSS.
5. **Footers sit at the panel's foot.** `#shep-ds-table` needs `flex: 1 1 auto` side by side, where it is
   `0 1 auto` today.
6. **Job states use `notice_block`'s dict form** in these mockups: a lead, its consequence, and Details ›. A named
   renderer for a job's state, not a fake setting Notice, is the GUI lane's call.
7. **The sources folder's notice and phrase words** ("No source files folder is set.", "Needs a source files
   folder") are proposals for the settings lane's `SOURCES_DIR_NOTICE` and `REASONS` entry.

## Files

In the repository:

- `states.json`: the 26 states, in order (29 since 2026-11-29).
- `check.json`: the self-check's measurements of the 52 screenshots (58 of the 29 states since 2026-11-29).
- `src/build.py`: composes the states.
- `src/mockup.css`: the proposed PAGE_CSS additions.
- `src/capture.cjs`: captures the shell.
- `src/shoot.cjs`: screenshots and measures.
- `src/run_service.sh`: the scratch service, never on real data.

Made by the steps below, not committed: `*.html` (the 26 states), `assets/`, `fonts/` and `shots/` (two PNGs per
state and `check.json`).

**To make them again** (`MOCKUP_WORK` is a scratch folder; `PY` the repository's Python; Node with Playwright):

1. Start `MOCKUP_WORK=<scratch> src/run_service.sh cfg 8891` and `MOCKUP_WORK=<scratch> src/run_service.sh first
   8892`. The `cfg` service lists a synthetic `demo` workspace once `scripts/setup_demo.py` has written it under
   `<scratch>/data/workspaces`.
2. Run `node src/capture.cjs <url> <capture dir>/capture_<cfg|first>.json`, and
   `node src/capture.cjs <cfg url> <capture dir>/capture_ro.json ro`.
3. Run `$PY src/build.py <capture dir> <out dir>`.
4. Run `node src/shoot.cjs <out dir>`.
