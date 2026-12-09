# LR1's pass condition: the walk's findings at the base, before and after

*2026-12-07, on `wt/lr`. Old layer: `8d8b9cb`'s `tests/` (before LR1). New layer: the LR1 head (`3fe2ad6`).
Product code `c52db25`'s in both, unchanged (`git diff c52db25 HEAD -- src` is empty). Chromium only (Playwright's
bundled build). The PLAN's §7, "LR1's pass condition". Self-checked; reviewed once (the review of LR1, below: its
confirmed findings fixed in the test layer, its corrections made here); not accepted.*

The full record, with every finding of both layers by rule and its stops, the counts per stop, the screenshots and
the scripts that ran, is `evidence/lr1/baseline/` (the step's evidence folder): `tables.json`, `roots.json`,
`findings/`, `old/`, `new/`, `new/review-*.jsonl` (the visual-review report), `scripts/`, `unit/junit.xml`.

## The verdict, item by item

| Item | Result |
|---|---|
| Product code unchanged | Yes. |
| BACKLOG 101 a gate finding | Yes: `sliver` and `scroll-cue` at Datasets › Import package…, import-many with its results box ticked, 1850 × 960, IBM Plex, one-issue footer ("Models" shows 7 of its 18 px above the edge, under the fade); the same body cuts lines at 1280 × 720 and under footer-0, footer-2, zoom 125 % and long names. |
| BACKLOG 99 in the visual-review report with its root | Yes: `lead-punct` (visual review), 15 entries in DejaVu Sans with the four-issue footer at 1550 × 830 and 1280 × 720 (G1_grey, G2_parent, M0_live_run, M0_no_transfer, M1_foot, T1_results, ...): `"0 / , recorded"`, the unit before the comma named (`renderers.bound_html`, LR2a) with its block's `text-wrap: balance`. None in IBM Plex; no `punct-split` (the gate's form). The old layer had no rule for it. |
| BACKLOG 100 (a) no longer reported | Yes: `chain-break` 28 findings old, 0 new (below). |
| BACKLOG 100 (b): Compare's region nested in `#shep-mp-detail-bd` | Yes, in both fonts: `region-nested` and `regions-per-area` at C1_compare, IBM Plex at 1280 × 640, 1280 × 720, 1366 × 768, 1550 × 830; DejaVu Sans with four issues at 1280 × 720 and 1550 × 830 (not at 1850 × 960 in either: Compare fits). Same as the old layer. |
| BACKLOG 100 (b): the Results table's sideways frame by the skill's §2 | Judged from the browser, and **not usable by §2's terms** (corrected by the review of LR1; this row first said "usable"): keyboard: a Details › summary inside it is a focus stop and ArrowRight from it moves the frame; the wheel moves it; but **the row's identity is lost** at its middle and its far end: its name column (`td.shep-rs-name`, "2026-10-16 12:00 UTC · …") is not pinned and scrolls out of the frame (the walk had read a `th[scope=row]` of the table folded into the row's last cell, Details ›, and called the row named), and **no cue shows on its left** at its middle (its shade is on its far side only). Its shade is a cue where it is seen, **1.28:1** against the frame at its darkest (`cue-contrast`, visual review: whether it is enough stays BACKLOG 100 (b)'s open question). Gate findings at T1_results 1850 × 960 and 1280 × 720 and at C1_compare 1280 × 720 (the review's re-walk), roots X1 and X2 below. Compare's own frame shows the words "Wider than the panel: scroll sideways. The Field column stays.", is reached as a focus stop by the browser itself and keeps its Field column; its fault is the vertical nesting above. |
| The documented false failures gone from the gate | Yes for LR1c's four (their self-tests pass). This step found five more in the walk itself and fixed them in the test layer (below). |
| The Models stops' `sep-end`, `help-on-page`, `chain-break` | Below: `sep-end` visual review, `help-on-page` still a gate finding (LR3b), `chain-break` gone. |
| Gate findings left at the base | Each has its root and the step that fixes it (below). They are product defects; none was hidden by weakening a verdict. |

## What was walked

Old and new walked the same pages, states and windows from one shared world, 384 matched stops:

| Group | Pages and states | Windows |
|---|---|---|
| first use | Training, Models, Datasets at first use | `LAYOUT_SIZES` |
| configured | the same, configured, its drawers and a Models row; then read-only | `LAYOUT_SIZES`, `_DRAWER_SIZES`, `_MODELS_PICK_SIZES` |
| models | `models_states.VIEWS`, C1_compare (Compare drawn: not in VIEWS), R1_readonly; IBM Plex, one issue | `LAYOUT_SIZES` |
| models-dv | the same views, DejaVu Sans with the four-issue footer | 1850 × 960, 1550 × 830, 1280 × 720 |
| datasets | `package_states.walk_states`, import-many ticked | 1850 × 960, 1280 × 720 |

The new layer also walked the LR1e conditions on the three pilots (234 stops: Training at first use; Models M1_foot,
and T1_results and C1_compare under the conditions that load a sideways frame; Datasets import-many ticked) and a
frames walk of T1_results, T2_results_newest and C1_compare in both fonts. Each walk builds its world afresh, so run
ids and dates differ between runs: a finding that hangs on one line's width can appear in one run only (the old
walk's `#shep-mp-detail-bd scrolls sideways: 12 px` at G2_parent, DejaVu, 1280 × 720 did not recur; a region of
words scrolling sideways is now reported as `sideways-region`, visual review, `e671b98`).

## Totals

| Group | Stops | Old findings (stops) | New gate (stops) | New visual review | New copy review |
|---|---|---|---|---|---|
| first use | 33 | 1 (1) | 35 (22) | 22 | 0 |
| configured | 88 | 46 (41) | 72 (45) | 48 | 0 |
| models | 168 | 422 (92) | 181 (105) | 245 | 0 |
| models-dv | 42 | 132 (29) | 71 (30) | 88 | 0 |
| datasets | 53 | 11 (10) | 38 (15) | 10 | 0 |
| **all** | 384 | 612 (173) | 397 (217) | 413 | 0 |

Under the conditions (new only): Training 50 stops, gate 113, visual 102, copy 10; Models 123 stops, gate 344
(68 of them the in-view misreading fixed in `3fe2ad6`), visual 432, copy 30; Datasets 61 stops, gate 81, copy 10.

## Every rule, before and after

| Rule | Old: findings (stops) | New class | New: findings (stops) | Why the class |
|---|---|---|---|---|
| `adjacency` | none | gate | 141 (104) | new (LR1c): words tied by `aria-describedby`, next in reading order, seen together; replaces disabled-reason's place reading |
| `chain-break` | 28 (19) | gate | 0 | read from the renderer's units since LR1d (R9); see 100 (a) |
| `help-on-page` | 113 (113) | gate | 113 (113) | unchanged; the old Models tests excused it as "older" |
| `narrow-box` | 2 (2) | gate | 1 (1) | unchanged; Compare's chooser in the portrait windows (one window differs by run) |
| `region-nested` | 32 (23) | gate | 32 (23) | unchanged |
| `regions-per-area` | 6 (6) | gate | 6 (6) | unchanged |
| `scroll-cue` | 46 (34) | gate | 13 (7) | a classification decision of LR1b, corrected in its words by the review of LR1: the old rule read the cue as drawn too (a mask, Compare's words), and LR1b counted the frame's scroll-attached shade (a 14 px gradient at 0.12 alpha) as the sideways cue, so the 33 old "no sideways cue" lines on the Results table left; since the review the shade counts only where it is seen (no opaque cell painted over it) and its contrast is reported (`cue-contrast`); a cue on each side where more lies is held at the frame's middle (new findings, X2); the 13 under-edge findings stay |
| `scroll-relation` | none | gate | 5 (5) | new (LR1c), real keys and wheel |
| `sideways-scroll` | 31 (31) | gate | 0, then every Results frame (X1) | restated by §2 (LR-D3): a table may scroll sideways in its own frame; what gates is a frame with no cue, out of keyboard reach, rows losing their names or a pinned column of half the frame. The 0 was the walk's misreading (the review of LR1, VH-1): the Results frame loses its rows' names; the Results and Compare stops walked again hold it (2 lines a stop: its middle and far end), the others are inferred to (X1) |
| `sliver` | none | gate | 66 (25) | new (LR1d), under the fade and the edge cue alike (BACKLOG 101) |
| `target-size` | none | gate | 20 (20) | new (LR1d), WCAG 2.5.8 |
| `fingerprint-repeat` | 160 (160) | visual review | 160 (160) | a repeat is reported with its reason (LR-S O2); each is a run id embedding its checkpoint's 12 hex |
| `lead-punct` | none | visual review | 15 (15) | new (LR1d): BACKLOG 99's shape, its root LR2a |
| `reason-place` | none | visual review | 44 (33) | LR1c: a reason under or before its button is a shape (UI-SW-ER3 C) |
| `row-height` | 81 (28) | visual review | 81 (28) | a shape (§5.2) |
| `sep-end` | 113 (42) | visual review | 113 (42) | a shape: every fact stays whole and in view (LR-S O2, §5.2) |

## The Models stops' counts

| Rule | Walk | Old: findings (stops) | New: findings (stops), class |
|---|---|---|---|
| `sep-end` | IBM Plex, `LAYOUT_SIZES` | 83 (30), 2 to 12 a stop | 83 (30), visual review |
| `sep-end` | DejaVu, four issues | 30 (9), 2 to 6 a stop | 30 (9), visual review |
| `help-on-page` | IBM Plex | 89 (81), 1 to 2 a stop | 89 (81), gate: H1 below, LR3b |
| `help-on-page` | DejaVu, four issues | 24 (24), 1 a stop | 24 (24), gate |
| `chain-break` | IBM Plex | 20 (10), 1 to 6 a stop | 0 |
| `chain-break` | DejaVu, four issues | 8 (8) | 0 |

At the review's own stops (G1_grey, G2_parent, T1_results, C1_compare, X7_failed at 1850 × 960, 1550 × 830 and
1280 × 720), a walk holds `sep-end` 28 (IBM Plex) and 24 (DejaVu), old and new alike, and `chain-break` 8 and 2 old,
0 new. What left `chain-break`: Compare's column heads, where the old reading joined pieces drawn on lines of their
own by design ("8df5080defdf" over its task line, `div.shep-sub`; a date over its clock, `results_segment._name_html`
breaks only after the date or the " · "); BACKLOG 100 (a)'s notice tail; and run words broken between two units under
DejaVu Sans. None is a unit broken. Whether a date and its clock belong together in Compare's heads where
they fit is LR2a's rule and LR3b's move (Compare's own helpers go then).

## The gate findings left at the base, by root

| Root | Rule | Walks | Conditions | What the page does | Fixed by |
|---|---|---|---|---|---|
| A1 | `adjacency` | 36 | 0 | Models: Export with its workspace… dimmed with nothing tied while no model is chosen | LR3b (E.7 foot) |
| A2 | `adjacency` | 11 | 0 | Models configured: Load this model dimmed with nothing tied | LR3b |
| A3 | `adjacency` | 11 | 0 | Models read-only: Export's words are Load's, with Details › between | LR3b |
| A4 | `adjacency` | 1 | 0 | Models M0_no_transfer at 1280 × 640: Export and its phrase not in view together | LR3b with LR2g |
| A5 | `adjacency` | 14 | 0 | Models X8_gone: Export again dimmed, its cause the foot line with no tie | LR3b (export aside) |
| A6 | `adjacency` | 22 | 102 | Training first use: Start's and Continue…'s notice with Run name between | LR3a (run bar) |
| A7 | `adjacency` | 22 | 0 | Datasets' bar: both buttons, then both phrases | LR2c's rule; the bar itself in LR4 |
| A8 | `adjacency` | 8 | 0 | Datasets' bar while a package job runs: New workspace…, Import package… with nothing tied | LR3c |
| A9 | `adjacency` | 6 | 0 | Import package…: its Import package button with nothing tied | LR3c |
| A10 | `adjacency` | 4 | 0 | package Cancel read-only: Close between it and its phrase | LR3c |
| A11 | `adjacency` | 6 | 0 | Datasets' evaluation import form: Import with nothing tied | LR4 |
| H1 | `help-on-page` | 113 | 123 | Models' Recorded results: the measurement's note (`caveats.DISEASE_TASK_NOTE`) is also its help text, drawn on the page | LR3b (not in the PLAN's list; proposed) |
| N1 | `narrow-box` | 1 | 5 | Compare's chooser too narrow in portrait windows | LR3b |
| R1 | `region-nested` | 26 | 18 | 1280 × 640 (under the floor height): the page scrolls, every region inside it | LR2g |
| R2, R3 | `region-nested`, `regions-per-area` | 12 | 20 | BACKLOG 100 (b): Compare's frame a second vertical region in the detail | LR2d and LR3b |
| C1, C2 | `scroll-cue` | 12 | 22 | at Compare: the detail's fade over a gap; Compare's frame with rows under its edge and no cue | LR2d and LR3b |
| C3, L1 | `scroll-cue`, `sliver` | 20 | 58 | BACKLOG 101 and its kind: the import body cuts its last line | LR2d and LR3c |
| L2 | `sliver` | 44 | 52 | Models: detail, family rows, export aside cut a line at the edge (1 to 8 px of ink above) | LR2d and LR3b |
| L3, L4 | `sliver` | 3 | 13 | Training's parameters body; other Models lines under conditions | LR2d, LR3a |
| S1 | `scroll-relation` | 5 | 0 | Models export aside: the Ancestors checkbox's Gradio block scrolls 1 px and takes PageDown | LR2d and LR3b |
| S3 | `scroll-relation` | 0 | 1 | spacing: Compare's frame covers the detail body's part in view, no point left for the wheel | LR2d and LR3b |
| T1 | `target-size` | 20 | 24 | Models: Load's phrase (20 px tall) meets "All shown" or a ⓘ | LR3b (phrase style with LR2c) |
| T3 | `target-size` | 0 | 1 | spacing: Import package…'s results box label meets Close | LR3c |
| P2 | `page-sideways` | 0 | 16 | below 864 CSS px (zoom 150 % to 200 %, reflow 320) the page is drawn wider than its window | LR2g |
| K1 | `chain-break` | 0 | 4 | doubled type: a fingerprint and its Copy in one nowrap cell over two lines | LR2a |
| X1 | `sideways-scroll` | walked: T1_results (1850 × 960, 1280 × 720), C1_compare (1280 × 720), and the Models page test's T1_results and T2_results_newest; **inferred** for the other Results/Compare stops (the same frame) | likewise inferred | the Results table's rows lose their names at the frame's middle and far end: its name column is not pinned (the review of LR1, VH-1) | LR2d (the shared frame) and LR3b |
| X2 | `scroll-cue` | walked and inferred as X1 | likewise inferred | the Results frame shows no cue on its left at its middle (its shade on its far side only) | LR2d and LR3b |
| S4 | `scroll-relation` | 2 | 3 | the wheel's first turn over a region taken by a Gradio checkbox block that scrolls 1 px: the Models export aside over its Results or Ancestors box (M3_choices 1366 × 768, X7_failed 1550 × 830), the import body over its results box (import-many ticked, 1850 × 960, DejaVu, long names, Chinese); kept as a raw fact before the review (CF-2) | LR2d with LR3b and LR3c (S1's root) |
| F1 | `text-floor` | 0 | 10 stops (about 1,850 texts) | under the browser's 200 % text setting every px size stays put, under the floor read relative to the reader's setting (28 px there); a fixed 14 px passed it (CF-1) | LR2h |
| O1 | `overlap` | 0 | 1 | doubled type at 1280 × 720: the header's brand drawn over the area switch ("Diagnosis (clinical)", 130 × 36 px); no rule judged words over a control before (CF-3) | LR2g (the shell's header) |
| G1 | `left-open` | every checked stop of a page with a Gradio select (the recheck's walks, below) | not walked | a select's option list the real Tab opens stays drawn after Tab leaves the select, over what lies under it (Fine-tune's Run list over the Checkpoint ⓘ, Training's Dataset list over its Copy); a click elsewhere does not close it, only the select focused and left again. Gradio 6.30's own Dropdown does the same in a bare app (the recheck's probe) | LR2 (proposed, not in the PLAN's list: one shared fix in the shell that closes a select's list when the focus leaves it, beside LR2g's shell work) |
| G2 | `tab-reach` | 2 (the shared UI walk's Continue drawer stops, 1850 × 960 and 1440 × 1600) | not walked | Training with its Continue drawer open: Tab leaving the Dataset select, with nothing chosen, re-runs its choice (a Dropdown's choice is its blur, `shell.picked`), which draws the run view anew and dims the drawer's "▸ Continue Training" (the recheck's `probe_resume.py`) | LR3a (Training), its root `shell.picked` shared (LR2, proposed) |

A6, A7, A3, A10: they hang on reading "next in reading order" as "no other control between" (LR1c's open question for
checkpoint A). Training's notice is the owner's D6 same-bar notice; if checkpoint A reads D6's notice as next to every
control it names, A6 (124 findings) and A3 move to `reason-place`.

## The gate's honesty: what this step fixed in the test layer

Each fix is in the walk, never in a threshold, each proven on a usable and a broken arrangement (its self-test fails
on the walk before the commit); no product code changed.

| Commit | What the walk did wrong | Gate before → after |
|---|---|---|
| `996cafe` | `toggle-keeps`: focus moved into a toggle's own dialog (Training's Details ›) called lost | configured 36 → 0 |
| `996cafe` | `scroll-relation`: PageDown with nothing focused scrolled the box an earlier stop's click fell in, not the page; a frame out of view was "covered"; Compare's top scrollbar was a region | first use 1 → 0, configured 4 → 0, Models 30 → 3 |
| `0958ba1` | broken arrangement passing: any mask counted as a cue on every side | self-test only (the 12 px case did not recur) |
| `e671b98` | a region of words scrolling sideways dropped from every list | now `sideways-region`, visual review |
| `a8e8106` | the toggle walk left Data locations' Change… open (it hides itself as it opens), so the next stop read it open; focus moved into the box it opened called lost | 2 unit tests failing → passing |
| `3fe2ad6` | `in-view`: the Results table stacked under the window called unreachable, though the page scrolls to it and it scrolls sideways | 68 → 0 on the same 14 stops walked again |

## The unit tests the LR1 commits touched, run once

21 files (`test_diagnosis_panel`, `test_models_results_segment`, `test_training_console_config`,
`test_training_console_runview`, `test_training_page`, `test_webui_chips`, `test_webui_conditions`,
`test_webui_data_locations`, `test_webui_datasets`, `test_webui_finetune_page`, `test_webui_help`,
`test_webui_model_list`, `test_webui_models_export`, `test_webui_models_page`, `test_webui_package_panel`,
`test_webui_renderers`, `test_webui_review_report`, `test_webui_runtime_settings`, `test_webui_shell`,
`test_webui_test_page`, `test_webui_walk_independence`), at `0958ba1`, once: 1595 passed, 25 failed (1 h 41 min).

- **Test misjudgement, fixed (2):** `test_webui_data_locations`' two browser tests, from the toggle walk (`a8e8106`);
  both pass after it.
- **Product defects at the base the new gate finds (23):** `test_webui_shell`'s Datasets states (16 cases) and
  every-page walk (4: Diagnosis' Run Diagnosis dimmed with nothing tied at first use and empty; A7 configured;
  Training's parameters sliver read-only), `test_webui_datasets` (2) and `test_webui_models_export` (1). Every one
  fails on `adjacency`, `sliver`, `target-size` or `scroll-relation` of a page as built. The Datasets sections
  outside Import package… and Diagnosis move in LR4.
- **Environment or pre-existing failures:** none.
- Later commits' own tests, run after them: the relations, LR1d and L7 rule self-tests, the page-key test, the
  walk's independence and the review report (all passed).

## Known product defects at the base

- Dimmed controls with nothing tied to them: Models' Export with its workspace…, Load this model, Export again;
  Import package…'s Import package; Datasets' bar while a job runs; Datasets' Add, Get, Cancel download, Use for
  training ›, Export…, Build workspace, Import version…, Open in Test ›, Import; Diagnosis' Run Diagnosis.
- Words not next to their control in reading order: Training's Start and Continue… (A6), Datasets' bar (A7), Models
  read-only Export (A3), package Cancel (A10), Datasets' Build again (Close between).
- A help text drawn on the page: Models' Recorded results note (H1).
- Lines cut at a region's edge: the import body (BACKLOG 101), the Models detail, family rows and export aside,
  Training's parameters body, Datasets' evaluation fields, build body and sources side body.
- BACKLOG 100 (b): Compare a second vertical region in the detail, its rows under its edge with no cue, the detail's
  fade over a gap, the wheel covered under WCAG spacing.
- The export aside's Ancestors box takes PageDown (a Gradio block scrolling 1 px).
- Targets under 24 px meeting another: Load's phrase; the results box label under spacing.
- Compare's chooser too narrow in portrait windows.
- 1280 × 640 and below 864 CSS px: the page drawn larger than its window (LR2g).
- Doubled type: a fingerprint and its Copy broken over two lines (LR2a).
- BACKLOG 99 (visual review): a header line led by a comma under DejaVu Sans.
- Under doubled type at 1280 × 720 the header's brand is drawn over the area switch (O1: seen in a screenshot by
  LR1's pass condition, found by `overlap` since the review of LR1).
- The Results table loses its rows' names when scrolled sideways, and shows no cue on its left at its middle (X1,
  X2; BACKLOG 100 (b)).
- A region's first wheel turn taken by a Gradio box that scrolls 1 px (S4).
- Under the browser's 200 % text setting no text follows it (F1, LR2h).
- A select's option list stays drawn after the real Tab leaves the select, over the controls under it, on every page
  with a Gradio select (G1; reproduced in a bare Gradio 6.30 app: Gradio's own behaviour, the product's to work round).
- Tab leaving Training's Dataset select with nothing chosen re-runs its choice and dims the Continue drawer's
  "▸ Continue Training" (G2).
- Pages outside LR1's pass-condition walk, found by the recheck's layout walk (T-A, S-A, T4, L5, S5 below): Test's
  ↻, Register this report and Start test dimmed with nothing tied; Settings' locked Check and Save with a control
  between them and their phrase; targets under 24 px meeting another on Diagnosis' Options, Settings' torch.compile
  row and the Start phrases of Fine-tune and Test; Settings' Data locations body cutting a line at its edge; Test's
  read-only body scrolling with no focus stop in it.

## After the review of LR1

The review's findings were verified against the code and, where they claimed a page's behaviour, against the page
(its probes under `evidence/lr1/review/`; this round's under `evidence/lr1/review-fix/`). Each confirmed one is
fixed in the test layer, each rule proven on a usable and a broken arrangement (its self-test fails on the walk
before the fix: `review-fix/logs/before-old-browser.log`), no product code changed. What changed at the base:

| Rule | Change | At the base |
|---|---|---|
| `sideways-scroll` | a row's identity from its own cells, its first line whole in the frame and drawn on top, at its middle and far end; a pinned column under half the frame | X1 at every Results/Compare stop |
| `scroll-cue` | a cue on each side where more lies at a frame's middle; a shade counts where it is seen | X2 |
| `cue-contrast` (new, visual review) | a shade under 3:1 against its frame, measured | 1.28:1 at every Results frame |
| `in-view` | held at every window (it was dropped below the floor's constants); what lies past the right edge is the document's sideways scroll's to reach unless a box that hides its overflow cuts it | **inferred, not walked again** (the recheck of LR1, R2-DOC-1): read from the stored records the old `LOOK_JS` made, no new finding (the 116 entries it dropped were all past the right edge where the page scrolls sideways, which `page-sideways` holds: P2); no stop under the floor (reflow 320, zoom 150 % to 200 %) was walked with the new rule |
| `scroll-relation` | the wheel's first turn lost to a box, with the box named | S4: 5 stops |
| `text-floor` | 0.875 of the reader's default size | F1: every text-200 stop |
| `overlap` | words drawn over a control, the header included | O1 |
| `tab-reach` (new, gate) | the real Tab from the page's start reaches every enabled control | none at first use (14 stops, every page at 1850 × 960 and 1280 × 720) |
| `target-size` | WCAG 2.5.8's spacing against every target's box | the first-use re-walk: the one finding LR1d had |
| `clipped` | a control cut by its box whatever its own ellipsis | none at first use |
| `unsafe-output` | a path drawn by the renderers (`token_html`, `literal_html`) read whole, by block | none at first use |
| `reflow-2d` (new, gate) | anything but a table or a picture scrolled sideways at 320 CSS px or less (WCAG 1.4.10); wider it stays `sideways-region` | none in the stored reflow stops |

The base walks were not run again in full: the review's re-walks were targeted (every page at first use at
1850 × 960 and 1280 × 720 with the focus walk, 14 stops; Models T1_results, C1_compare, M3_choices and X7_failed,
5 stops; Training at first use under doubled type, 200 % text and the baseline, 3 stops), and the counts above
that need no browser come from the stored records. The totals and per-rule tables above are the pass condition's
walk before the review; the next full walk (checkpoint A) counts again.

The tests this round touched, run once: every rule self-test passes (`test_webui_shell`'s rule and walk tests,
`test_webui_conditions`, `test_webui_review_report` with a `-n 2` run, `test_webui_walk_independence` and the docs
tests). **Not run in that round** (corrected by the recheck of LR1, R2-DOC-1): the shared UI walks
(`test_every_page_at_every_size_passes_the_ui_measurement_check`, the acceptance and the read-only walk) and the shared
layout walk (`test_every_page_of_every_state_has_no_layout_finding`), for their length; run by the recheck, they failed
on what the new Tab walk left behind (R2-TAB-1, below). The four page tests whose exemptions the review removed now
record what they find before they assert it, and three fail at the base on product defects, as they should:

- `test_webui_finetune_page`'s first use: `hint-order` on `#ft_run` at 1850 × 960 (LR1d's A6, now held instead of
  filtered out).
- `test_webui_models_export`'s grey views: `help-on-page` (H1) at G1_grey and G2_parent, no longer filtered.
- `test_webui_models_export`'s package states (no stop skipped any more): H1, `sliver`, `target-size`, `adjacency`
  (X8_gone, M0_live_run), `scroll-relation` (M2_aside's PageDown) and `sideways-scroll`/`scroll-cue` at T1_results
  and T2_results_newest (X1, X2).
- `test_webui_data_locations`' beside test passes.

## After the recheck of LR1 (fix2)

The recheck's seven findings were each reproduced (or read) first, then fixed in the test layer with a
self-test whose broken variant fails and usable variant passes; no product code changed. Evidence:
`evidence/lr1/fix2/` (`probes/` with their scripts and outputs, `logs/` with every run below).

| Finding | Reproduced | Fixed in the walk | Self-test |
|---|---|---|---|
| R2-TAB-1 (P1) | yes: Training then Fine-tune in the shared walk's order (`probe_tab_state.py`) gave the same 9 Fine-tune lines; the cause, read press by press: **Gradio 6.30's Dropdown keeps its option list drawn when the real Tab leaves the select** (a click elsewhere does not close it; a bare Gradio app does the same, `probe_bare_gradio.py`), so each stop's Tab walk left its lists open and the next stops' focus walk found a ⓘ under them; and the press budget (stops counted + 12) ended a walk short | the walk presses Tab until the focus has gone round the page (back on its start's stop or its first stop, out of the page twice, or kept on one control), else says "not measured"; it closes every list it left (the select focused and blurred by script, waited for) and says one it cannot (`stuck`); each stop's one Tab before the focus walk starts from the page's start (`homeFrom`); a list left drawn is the gate's `left-open` at the stop where it happens; a control drawn anew meanwhile is matched by its place, words and rank; one dimmed by the focus alone is said as that | `test_the_tab_walk_goes_round_once_puts_back_what_it_left_and_says_what_it_could_not_measure` (a Gradio-like select that keeps its list on Tab and one that closes it, two walks of one page, the starting point, a redrawn block, a dimmed button, a list that never closes, a page that never goes round) |
| R2-OVL-1 (P1) | yes: the review's `probe_fix.py` and `probe_fix_lh16.py` ("Read" drawn over a wrapping link, 40 × 17 px) | words are tested against each box the control is drawn in (`getClientRects`, each clipped), an inline box read as its share of its line (its line-height), for pairs of controls too | `#ov-link`, `#ov-link-tight` (line-height 1) pass, `#ov-over` over `#ov-link-bad`'s second box is found |
| R2-CUE-1 (P1) | yes: the new self-test on the walk before the fix (`#sw-jscue`: "no cue on its left side") | `relations()` is asynchronous; the sideways frame is read two frames after each scroll, as a reader sees it | `#sw-jscue` (a listener draws each side) passes, `#sw-jsone` (its right only) is found on its left |
| R2-TAB-2 (P3) | yes: the review's probe (`#fs-btn` "never reached") | one shared `off()` (`:disabled`) wherever the walk reads "enabled" | `#kb-fs` passes |
| R2-PROBE-1 (P3) | yes, by reading: nothing read `measured` | `ui_findings` raises when a rule of `FOCUS_RULES` is asked of a stop walked without its focus walk; `scroll-cue` (its `cueSides`) and `reflow-keeps` (a window change the stop said not to measure) joined `_PROBES`; the Models, Datasets and conditions tests that walk no focus ask `UI_RULES_UNFOCUSED` | `test_a_rule_asked_of_a_probe_the_stop_turned_off_is_an_error_never_a_pass` |
| R2-DOC-1 (P3) | yes | the in-view row, X1 and X2 marked as inferred where they are; the walks not run named (above) | — |
| R2-DOC-2 (P3) | yes: `base_shot` looked under `<state>/<condition>/`, the walk wrote flat | the walk writes each shot there itself (`review.stop_folder`, `browser.shot_dirs`), so a base run's shots folder is a base folder as it is; the skill's §12 and the PLAN's LR1a say so | `test_a_base_runs_shots_folder_is_a_base_folder_as_it_is` |

**The walks, run once after the fixes** (`logs/shared-walks.log`, `logs/shared-ui-walk-keys.log`; every gate line
in `logs/*-lines.json`). Before them, `probe_tab_state_after.py` walked Training and Fine-tune in the shared order
and reversed: the Fine-tune `focus-covered`/`focus-sticky` lines are gone, every Tab walk went round, and both
orders give the same 25 `left-open` lines. Two more test misjudgements the walks showed were fixed at their root,
each with its self-test, and the walk that showed them was checked again: the shared UI walk (its 4 drawer-stop
`tab-reach` lines) once more, the drawer's overlap lines by a targeted walk (`probe_drawer_overlap.py`: 0 left).

| Test | Gate lines | Classified |
|---|---|---|
| shared UI walk | 93, then 91 | 89 `left-open` (G1, below); 2 `tab-reach`: Training's Continue drawer's "▸ Continue Training" dimmed once Tab passed the Dataset select (G2, below); the first run's other 4 lines, at the same two stops: "Details ›" never reached (2), the walk's misjudgement (the run view drawn anew as Tab passed the select; matched by its place, words and rank now, reached), and "▸ Continue Training" never reached (2), G2 said as "never reached" before the walk told a control the focus dimmed apart |
| acceptance walk | 55 | 55 `left-open` (G1) |
| read-only walk | 49 | 49 `left-open` (G1) |
| layout walk, first use | 101 | 14 `overlap` under the Load drawer (misjudgement, fixed); A1 11, A6 22, Diagnosis' Run Diagnosis 17 (known list), `hint-order` on `#ft_run` 11 (known, above), L3 1; new: T-A 11, L5 1, T4 13 |
| layout walk, empty | 158 | 11 `overlap` under the drawer (fixed); A1 11, A2 17 (11 on Models, 6 in Diagnosis' Load drawer: the same list), A6 22, A7 22, Datasets' Export… and Use for training › 22 (known list), Diagnosis' Run 17, L3 1; new: T-A 33, T4 2 |
| layout walk, configured | 97 | 16 `overlap` under the drawer (fixed); A1 11, A2 17 (likewise), A7 22, A11 6, L3 1; new: T-A 22, T4 2 |
| layout walk, read-only | 37 | A3 11, L3 1; new: T-A 11, S-A 8, S5 3, T4 3 |

The roots the walks found that this record did not list (pages outside LR1's pass-condition walk, or a behaviour
only the real Tab shows), each a product defect at the base:

| Root | Rule | What the page does | Fixed by |
|---|---|---|---|
| G1 | `left-open` | every Gradio select: its option list stays drawn after the real Tab leaves it (row G1 above) | LR2 (proposed) |
| G2 | `tab-reach` | Training with its Continue drawer open: the Dataset select's blur re-reads its choice even when nothing was chosen (`shell.picked`: a Dropdown's choice is its blur), which draws the run view anew and dims the drawer's "▸ Continue Training" (`probe_resume.py`: enabled for 12 s with no input, dimmed as Tab left the select) | LR3a (Training), its root `shell.picked` shared (LR2, proposed) |
| T-A | `adjacency` | Test: "↻", "Register this report" and "▶ Start test" dimmed with nothing tied; read-only, the locked "↻" with a control between it and its phrase | LR4 |
| S-A | `adjacency` | Settings' Data locations, read-only: the locked Check and Save and their phrase "Operator controls only" not seen together when the control is brought into view (the walk's line since LR1; this row said "a control between", corrected by the recheck of the integration, RC-GATE-2) | LR4 |
| T4 | `target-size` | Diagnosis' Options (Explanations' label, 20 px tall, and "Details ›" meet each other or a notice's link at 1280 × 720 and under), Settings' torch.compile row, the Start phrases of Fine-tune and Test, Settings' Apply phrase read-only | LR4 (the phrases' style with LR2c) |
| L5 | `sliver` | Settings' Data locations body cuts "Advanced: source ›" at its edge at first use | LR2d and LR4 |
| S5 | `scroll-relation` | Test read-only at 1366 × 768 and under: its body scrolls with no focus stop in it, so the keyboard cannot scroll it | LR2d and LR4 |

**Test misjudgements fixed in this round** besides the seven: words of the page under an open drawer read as drawn
over the drawer's select, search and links (`overlap`'s words over a control, from the review of LR1: 41 lines at the
Load drawer's stops; now a layer that holds the control and is drawn over the words exempts them, as it does for two
controls; `#ov-under-drawer`; narrowed after the recheck of this round to a layer that draws its own opaque surface,
below), and a control drawn anew while the Tab walk ran read as never reached (above).

**Tests run once in this round**: the rule self-tests and static tests of `test_webui_shell` (every test that
serves no world), `test_webui_review_report`, `test_webui_conditions` and `test_webui_walk_independence`
(`logs/unit-selftests.log`: 106 passed, 20 failed, below); after the walk's last two fixes (a redrawn control's key,
the drawer's layer) the self-tests they touch (`logs/selftests-tab-keys.log`, `logs/selftests-overlap-layer.log`),
`test_webui_conditions` and `test_webui_walk_independence` once more (`logs/final-conditions-independence.log`);
and the walks above. The 20 failures: the four layout walks, run a second time by a slip in the deselection list
(the same 101, 158, 97 and 37 lines), and the Datasets states test's 16 cases, 481 lines: 52 `left-open` (G1: the
sources' intake select, the build form's four, the evaluation's workspace select) and 429 of the Datasets roots
known at the base (Add, Get, Cancel download, New workspace…, Use for training ›, Export…, Build workspace, Import
version…, Open in Test ›, Import dimmed with nothing tied; Build again with Close between; the bar's words; Import
package… and its phrase not in view together at 1280 × 640; the evaluation fields, build body and sources side body
cut at their edge), each line of them in the base run's log (`baseline/logs/unit.log`). It ran before the walk's
last two fixes; neither rule's lines appear in it.

**Not run, and why**: the page tests whose call sites now ask `UI_RULES_UNFOCUSED` or split their stops by focus
(`test_webui_models_export`'s grey views and package states, `test_webui_datasets`' focus-less views test,
`test_webui_datasets_packages`' package states), and the page tests whose pages draw a Gradio select under the real
Tab (`test_diagnosis_panel`'s three walks, `test_webui_sources`, `test_webui_datasets`' build test): each is long and
walks the rules the shared walks walked. Inferred, not walked: those that walk the focus on a page with a select
will report G1 as the shared walks and the Datasets states test do.

## After the recheck of fix2 (fix3)

The independent recheck after the second fix round left one P1 and one P3, both in the test layer (`tests/fixtures/browser.py`),
each reproduced first, fixed at its root with a self-test whose broken variant fails and usable variant passes; no
product code changed. Evidence: `evidence/lr1/fix2/fix3/` (`probes/`, `logs/`).

| Finding | Reproduced | Fixed in the walk | Self-test |
|---|---|---|---|
| N-OVL-LAYER (P1) | yes: the recheck's `probe_layer_words.py` (copied to `fix3/probes/`): 52bbbb3 reported neither the brand drawn over a chip in an absolutely placed box that draws no surface (`#brand-a-h`) nor the chip drawn over the brand (`#brand-d-h`, the product's order); 76beb0c reported both. The root, shared by words and pairs of controls: `drawnOver` took any absolute or fixed box that is no control as a layer, and read the order by a hit test that words taking no pointer never answer | `drawnOver` exempts only a layer meant to cover what lies under it: a positioned box that is no control and draws its own opaque background at the meeting point (a drawer's panel, a popover, the help bubble; the header's chips box draws none), and only where that surface is drawn over the other, the order read with every element taking the pointer (`paintedAt`: a sheet of the walk's own adopted for one hit test, so no element's style changes). Pairs of controls use the same reading | on `_LR1D_PAGE_JS`' second page, found: `#ov-brand-a` over `#ov-chip-a`, `#ov-chip-d` over `#ov-brand-d`, `#ov-chip-p` (in such a box) over `#ov-switch-p`, and `#ov-over-layer` (words taking no pointer) over a drawer's `#ov-layer-btn`; still exempt: `#ov-under-drawer` under the drawer, and S10's `#under`. Against 52bbbb3's walk the new assertions fail (`logs/selftests-broken-head.log`); on the fixed walk they pass (`logs/selftests-fixed.log`: 4 passed) |
| N-TAB-REMOVED (P3) | yes: the recheck's `probe_tab_removed.py`: a field whose blur removes the next button gave `unreached []`, `changed []`; one whose blur dims it gave `changed ['#go "Go" dimmed']` | `tabMissing` keeps a wanted control taken away with none drawn in its place, and `tabEnd` says it as `removed` (named as the walk found it), the same `tab-reach` line as one dimmed or hidden ("moving the focus alone changed it, so Tab never met it as it was") | `#rd-gone` beside `#rd-go`: `changed` is `['#rd-go "Go" dimmed', '#rd-gone "Gone" removed']`; it fails against 52bbbb3's walk |

One slip of the fix's own, caught by the self-tests before the walks: the page's `adoptedStyleSheets` list is live, so
putting back the saved list kept the walk's sheet, and every rule after the first meeting point read words that take no
pointer as hit-testable (`#ov-words` dropped out as "under a layer"). The list is copied now.

**The walks, run once after the fixes** (`logs/shared-walks.log`; lines in `logs/shared-walks-lines.json`; against the
previous round, the generated `#html-*` ids normalized, in `logs/shared-walks-diff.txt`):

| Test | Gate lines | Against fix2 |
|---|---|---|
| shared UI walk | 91 | the same 89 `left-open` (G1) and 2 `tab-reach` (G2), the two G2 lines in the new words; three G1 lines name another control under the same list (what lies under a list left open varies by run). No `removed` line |
| acceptance walk | 55 | the same 55 `left-open` (G1) |
| read-only walk | 49 | the same 49 `left-open` (G1) |
| layout walk, first use | 87 | 101 less the 14 `overlap` lines under the Load drawer; every other line the same |
| layout walk, empty | 147 | 158 less the 11 `overlap` lines under the drawer; the rest the same |
| layout walk, configured | 81 | 97 less the 16 `overlap` lines under the drawer; the rest the same |
| layout walk, read-only | 37 | the same 37 |

So the 41 drawer lines stay gone with the narrowed exemption (the walk itself confirms what fix2's targeted probe
inferred), no walked stop shows the brand over or under a chip, and no other line moved. No product defect is newly
found or hidden.

**Not changed, and why**: `underLayer`, which keeps a control under an open layer out of `overlap`'s words check, the Tab
walk and the focus walk, still takes any absolute box that is no control and takes the pointer at the control's middle
as a layer: the recheck probe's case (b), the brand taking the pointer over a chip, is found neither by 76beb0c nor by
this head. Narrowing it changes what every focus rule measures, beyond this finding's scope; it is listed as an open
question for the lead.

## Not run, limits

- **Firefox: not run** (not installed here). Command: `SHEP_WALK_BROWSER=firefox python -m pytest -q -p
  no:cacheprovider tests/unit/test_webui_shell.py tests/unit/test_webui_conditions.py`. Every verdict uses
  Playwright's cross-browser API; no CDP. Since the review of LR1 the rule self-tests in those two files take the
  same engine (they launched Chromium whatever was named, so a Firefox run proved no rule there), and each stop
  and review entry names the engine and its version (`engine`). Other files' page scripts stay Chromium's.
- **The focus rules were measured at 37 of 618 stops** (Datasets' 21 and the first window of each Training
  condition, 16): every other walk ran with `focus=False`, so `focus-covered`, `focus-cue`, `focus-sticky` and,
  since the review, `tab-reach` read zero there because they were not measured, never as a pass (a stop walked
  without its focus walk says `measured: false`, and since the recheck of LR1 a focus rule asked of it is an error,
  `ui_findings`: a walk of such stops asks `UI_RULES_UNFOCUSED`, as the Models, Datasets and conditions tests now do).
  The review's first-use re-walk ran it on every page at two windows.
- **Not built**: anything sticky or fixed over a plot or a table row (the skill's §2; only over a focused control,
  `focus-sticky`); it comes with LR2d's shared table frame and its sticky header.
- **A condition not produced**, 11 stops: the Chinese stand-ins at import-many, where the state shows no phrase
  (LR1e's open question, LR3c to decide); a harness limit, never a product defect.
- The walks ran once at `e671b98`, before `a8e8106` and `3fe2ad6`; neither changes a base walk's stop except the
  14 in-view stops, walked again.
- Open: D6's same-bar notice and "next in reading order" (A6); `sliver` takes 1 px of ink as a cut (some Models
  findings are 1 to 2 px under the fade's faintest part); whether the Results frame's shade is enough of a cue
  (1.28:1, BACKLOG 100 (b)).

## At the integration with the LR2 shared roots (411001d, 2026-12-07)

The gate at the merged head (`411001d`: LR1 to `78f6605` with the roots lane to `5698c4e`), Chromium only. Ran: the
37 unit-test files either branch changed (`git diff 8d8b9cb..411001d -- tests/`), on a `git archive` of `411001d`;
the non-browser layer once (1871 passed, 1 failed, 260 browser tests skipped), then those 260 browser tests, the
four shared walks and the page tests LR1's fix rounds did not run among them. Each browser test's verdict is from one
completed run; the failing walks and page tests ran up to three times, because the first run printed no full
assertions and the second was stopped before its summary (the evidence folder's `README` says which run holds
which). 222 passed, 38 failed. Evidence: the integration's `evidence/integrate1/` (`logs/`, `logs/lines-final.json`,
`probes/`, `tools/`).

| Failed at 411001d | Class | Root and step |
|---|---|---|
| `test_the_test_pages_shell_script_fills_every_placeholder` and the three shell pages built on it | merge break | LR2b's toast placeholders unfilled by LR1b's `_page_shell_js`; fixed (`d001f6e`), the four pass |
| `test_in_a_browser_each_condition_is_produced_as_its_stop_names_it` | merge break | it pinned F1, which LR2h fixed; it now holds the type doubling with the 200 % text setting and no `text-floor` finding there (`d001f6e`); passes |
| `test_real_regions_draw_the_chevron_and_give_the_band_back_as_they_scroll` | merge break | NEW-6's stand-in and the controlled case's reliance on the old footer's height (LR2e's two lines are 42 px); fixed (`03e2cd5`); passes. `test_diagnosis_fields_never_end_at_a_title…` passed at 411001d and after |
| the layout walk, four states | known lines, and one new kind | first use 88 (base 87), empty 148 (147), configured 83 (81), read-only 38 (37): every base line again, and the new lines below |
| the shared UI, acceptance and read-only walks | known | the same 91, 55 and 49 lines: G1 (`left-open`) and G2's two `tab-reach` lines; only what lies under a list left open differs |
| `test_every_datasets_state_at_every_layout_size_has_no_finding` (16 of 17) | known | 487 lines: G1's 52 and 435 on the Datasets roots LR1 listed (429 at fix2: the same subjects, the counts of edge cuts moved with the footer) |
| Diagnosis' two short-window walks | known | G1 on `#dx_reference_cohort` (5 lines); nothing of the footer they stand in |
| Datasets' build and Sources' view | known | two roots in the build walk: G1 (16 `left-open` lines on the four source picks, LR2g) and the Datasets dimmed list (4 `adjacency` lines: Build workspace and New workspace… dimmed with nothing tied, LR4); Sources' view, G1 only (2 lines on `#shep-ds-src-intake`). *(Both roots named by the integration recheck, R-INT1-7, 2026-12-08; the row said G1 alone.)* |
| Datasets' controls | known | Add and Build workspace dimmed with nothing tied (the Datasets list, LR4) |
| Import package…: package states; the results box under any footer | known | A8, A9, A10, BACKLOG 101's cut (C3, L1; R2-TR-1), now under the two-line footer too (LR2d, LR3c) |
| Fine-tune at first use | known | `hint-order` on `#ft_run` |
| Models' grey views and package states | known | H1, L2, T1, A1, A5, S1, X1, X2 (LR3b, LR2d) |

**New lines, one root:** a line cut at a region's edge (`sliver`) on Settings › Runtime (`#shep-settings-bd`,
1366 × 768, first use, empty and configured), Data locations read-only (`#shep-dl-bd`, 1366 × 768: L5's region at
another stop) and Diagnosis' Load drawer facts (`#shep-models-clinical-facts`, 1280 × 720, configured). They follow
from the room LR2e's shorter footer and LR2h's type leave these bodies; the root is LR2d's text-line cut, each page's
part in LR4 (PLAN §7).

**LR2's pages under the gate.** Models' detail header: no gate line of LR2a's (its comma test passes; the walks' Models
lines are all base roots); the DejaVu four-issue walk that found BACKLOG 99 is LR1's pass-condition walk, not part of
the unit layer, so not walked again. Datasets' names and versions, Test's result identity, Fine-tune's job card and
Diagnosis' card: no new line (their page tests pass; their walks hold the base roots only). The notices and the toasts'
place: `test_webui_notify`'s four browser tests pass. The footer at 0, 1, 2 and 4 issues: produced and walked
(`footer-0`, `footer-4`; Diagnosis' two-warning walks; `test_runtime_status`), with no line of its own; the Import
body's cut is BACKLOG 101's. The rem type scale under the 200 % text setting: **F1 is gone where walked** (Training at
first use: its first words 28 px, twice the baseline's 14, and no text under the 28 px floor); Models' type is held by
`test_webui_type_scale`, and the conditions walk on the other pilots is not part of the unit layer. O1 (doubled type)
was not walked.

**The integration's recheck (2026-12-08).** The footer the two sweeps stand in is now the line the product draws last,
closed by its "Details ›" with the Versions row (`_FOOTER_LAST_LINE`; R-INT1-4), the sentences set before that
Details: `test_diagnosis_fields_never_end_at_a_title…` and `test_real_regions_draw_the_chevron…` pass, one run each.
`lint-imports` reads `.import-linter.ini` at the repository root (the integration took it for missing): 5 contracts
kept. A test runner's limit, not a product line: under `pytest-xdist`, a test whose captured log holds a lone
surrogate (`test_a_refused_read_is_listed_with_its_message_escaped_and_bounded[lone-surrogate]`, since its read's text
is logged) stops the worker when it hands the report back, at `7c732fe` as after; run without `-n` it passes. The
refused-read sites the recheck found outside `src/webui` and `src/api` are in PLAN §6, "Unexpected errors, as built".

## LR2c on `wt/lr2cd` (2026-12-08)

LR2c, the overflow strategy (PLAN §7; R1, R4, R5; the skill's §2 "When room runs out"), built on `wt/lr2cd` from
`f660010`, Chromium only. Commits: `1eafe7f` (the shared rules and the regression), `327cb42` (the regression also
reads `reason-place`), `e90b850` (the skill's text). Evidence: the lane's `evidence/lr2cd/` (`README.txt`, `logs/`,
`shots/`).

**What the shared rules do now** (no page code added, none deleted):

- *A group gives way whole, then stacks inside itself* (R1): a bar's group is no longer `nowrap`; it moves to the bar's
  next line whole and wraps its own items by flex-wrap only when a whole line cannot hold it. The pass marks a group
  the browser wrapped so (`data-shep-narrow`, read with the mark off, as a choice group's) and the sheet draws the
  declared stacked form: one item a line in reading order, the primary first as the markup gives it; a field with its
  buttons on one line where they fit ("Search" above its box, Clear on the box's line).
- *A button and a phrase give way whole* (R1, R5's phrase part): neither is `nowrap` or held at its `max-content`;
  each moves to the next line whole and wraps at its spaces only where no line of its own holds it, never past its
  box. A dimmed control's phrase is a 24 CSS px target on its own (a line of 1.5rem, at least 24 px).
- *Words beside a control in any row* (R5): words of the shared kind (`shep-beside`) are the last item of any wrapping
  row after the control they explain (a `shep-beside-row`, a foot, a bar, a group, a `gr.Row`); the browser moves them
  whole under the control, and `besides()` now measures every container's words for the one case CSS cannot express
  (words that fit beside only as two lines take their own line).
- *Height* (R4): no new code. `FOLD`/`FOLD_PART` already fold any box by class, a foot included; notices and the
  footer already keep each consequence line with the technical layer under Details › (LR2b, LR2e); a foot scrolling
  with its content exists only in a window drawn under its floor height, which LR2g's shell draws first. No gate
  line at the base has its root there, so no patch for it (the supplement's O11/O12).

**Regression.**
`test_webui_shell.py::test_a_group_and_the_words_beside_a_control_give_way_whole_under_the_standard_conditions`:
a page of the shared sheet and head script (Gradio's row, column and button stood in, every phrase by
`renderers.reason_phrase`) read by the gate's rules (`page-sideways`, `clipped`, `in-view`, `overlap`, `adjacency`,
`reason-place`, `target-size`) at the baseline (1280 × 720), the reflow at 320 CSS px (an equivalent window) and the
browser's 200 % text setting, DejaVu Sans at each, then the reflow's keeping of a typed and selected search and the
focus. At `f660010` it fails (`logs/regression-at-f660010.log`: the phrase 20 px tall meeting a ⓘ; at 320 the search
box, Clear and "Export with its workspace…" cut by their panel and drawn past the window; under 200 % text "Export
with its workspace…" cut); after, it passes (`logs/regression-after.log`). Screenshots: `shots/harness-f660010/`,
`shots/harness-after/`.

**The gate on the touched pages and states, line by line against `integrate1/logs/lines-final.json`**
(`tools/compare.py`; ids and pixel counts normalised; each walk's lines counted without the assertion's own summary lines,
pytest's `assert not [...]` and `AssertionError:` echoes, as in the LR2d section: corrected by the review fix):

| Walk | Base | Now | Lines that changed, classified |
|---|---|---|---|
| layout walk, first use | 88 | 84 | gone: Test's "Needs a results registry" phrase at 1280 × 640 and 1280 × 720 and Fine-tune's "Needs a workspaces folder" at 1366 × 768 meeting a ⓘ or a label (`target-size`: T4's phrase part, **fixed** by the phrase style); Test's "↻" dimmed with nothing tied at 1280 × 640 (`adjacency`, T-A): **masked, not fixed**, the Run help bubble a focus left open at that stop covers it (`shots/pages-after/first_use-test_1280x640.png`) and the walk skips a control under a layer; the line stands at the other ten sizes (LR4) |
| layout walk, empty | 148 | 148 | none; A7's 22 lines stay (below) |
| layout walk, configured | 83 | 83 | none |
| layout walk, read-only | 38 | 35 | gone: Fine-tune's and Settings' Apply "Operator controls only" phrases meeting a label or a disclosure (`target-size`, T4's phrase part: **fixed**); Data locations' body cutting "Ontology and annotation files" at 1366 × 768 (`sliver`, L5's region): **moved**, the rows' heights changed with the phrase's line, the text-line cut is LR2d's and stays |
| Models' package states (`test_every_models_package_state_has_no_layout_finding`) | 62 | 50 | gone: Load's "No usable GPU here" meeting the Validation ⓘ at G1_grey, M0_no_transfer and M1_foot, 1280 × 720 (`target-size`, T1's phrase part: **fixed** by the phrase style; Models' own placement stays LR3b's); nine `sliver` lines of the detail body at five stops (L2): **moved**, the foot's phrase line grew to 24 px and the body's edge rose with it, so those lines now lie wholly under the edge; L2's root, LR2d's text-line cut, stays. The eight `sideways-scroll` lines (X1) are the same lines, their row named by a run whose generated hash differs per world |
| Import package…'s states, its results box under any footer, the grey views | 17, 19, 6 | 17, 19, 6 | none |
| Datasets' states at every layout size, operator (`test_every_datasets_state_at_every_layout_size_has_no_finding`, 9 cases: Datasets' bar) | 357 | 357 | none (zero passes, as at the base; empty 68, partial 76, downloading 39, receiving 39, building 43, failed 22, cancelled 35, interrupted 35) |
| Datasets' states at every layout size, read-only (8 cases) | 114 | 113 | gone: the Sources side body cutting "The import folder is on the se…" at 1366 × 768, partial (`sliver`): **moved** as above, LR2d's root stays |
| Fine-tune at first use (`test_at_first_use_start_stands_on_its_bar_and_the_notice_is_said_once`) | 3 | 3 | none (`hint-order` on `#ft_run`, known) |
| Diagnosis' two short-window walks | 3, 2 | 3, 2 | none (G1 on `#dx_reference_cohort`) |
| The shared UI check at every page and size (`test_every_page_at_every_size_passes_the_ui_measurement_check`); the layout decision at every size and back | 91; passed | 91; passed | the same G1 and G2 lines; five G1 lines name another thing under the list left open (Fine-tune's Checkpoint list, Training's Dataset and Continue lists), as at the integration: G1, LR2g's. The layout decision walk passes: one decision at every size and back with the buttons' floor gone |
| Datasets' build, its controls' edges, Sources' view | 19, 4, 2 | 19, 4, 2 | the same lines; in the build, two G1 `left-open` lines name another thing under the list left open (the page's words where the base read a pick's box; not traced further): the same list left open, G1, LR2g's |

**A7, the rule and the bar.** A7 (Datasets' workspace foot: New workspace…, Import package…, then both phrases) stays
22 lines: its root is the bar's markup, which draws both buttons before both phrases (datasets_page.py:816-838), so
the first phrase stands beside Import package… and reads as its (`shots/pages-after/empty-datasets_1280x720.png`).
The shared rule now gives the bar its form once LR4 draws each control's words right after it: each phrase the next
item in reading order (no control between), on its control's line while one line holds both, else whole on a line of
its own under it from the row's start, and a 24 px target. The regression's foot (`gw-foot`, and the aside's) is that
form, held at the three conditions; nothing more of the bar is LR2c's.

**T1 and T4.** The phrase style's part is done: no `target-size` line on a phrase is left in the walks above (T4's
four phrase lines and T1's three are gone). What remains of T4 is not a phrase: Diagnosis' Explanations label and its
"Details ›", Settings' torch.compile row (LR4); of T1, nothing on the gate.

**The page copies the shared rules replace**, each left in place and deleted with its page (PLAN §7: LR3 pilots, LR4
the rest), never in LR2:

| Page copy (file:line at `e90b850`) | Replaced by | Deleted in |
|---|---|---|
| Training's run bar: `.shep-rb-grp` and the FIT bar `nowrap` (training_console.py:5536, 5571, 5576-5577), `.shep-rb-grp > button` at `max-content`, `nowrap` (5608), the phrase link `nowrap` (5633), the run name's and the check prompt's flex bases (5558, 5574, 5778) | the group, button and phrase rules; `shep-beside` | LR3a |
| Models' foot grid areas and the Export words' slot chosen by `:has(.shep-why-line)` (models_page.py:2362, 2383-2392), its phrase link `nowrap` (2393) | `shep-beside` in a wrapping row, `besides()`; the phrase style | LR3b |
| model_export's slot chosen in Python, `.shep-pk-beside` / `.shep-pk-ftline` (model_export.py:541-543; style.py:1737-1740) | `shep-beside`, the shared own-line mark | LR3b (the export aside), and the `shep-pk-ft` feet of Datasets with their pages (LR3c, LR4) |
| Import package… and the workspace feet's `:has(.shep-why-line)` predicates (datasets_packages.py:1571-1578) | `shep-beside`, `besides()` | LR3c |
| Datasets' bar: both buttons then both phrases (datasets_page.py:816-838, A7) and the words' flex base (1148) | each control's words right after it, `shep-beside` | LR4 |
| Diagnosis: the Load drawer's foot grid areas (diagnosis_panel.py:4643-4649) and the right-aligned reasons (4465, 4486-4487) | `shep-beside`, start-aligned words under the group | LR4 |
| Fine-tune's Start and Stop reason slots (finetune_page.py:1828-1833) | `shep-beside` | LR4 |
| Test's foot flex bases (test_page.py:3422, 3431) | `shep-beside`; buttons that give way whole | LR4 |
| Settings' flex bases (runtime_settings.py:826, 833) and Data locations' measuring script and its base (data_locations.py:430-513, 1073, 1077) | `shep-beside`, `besides()` | LR4 |

**The gate for this item.** Of the lines whose root is LR2c's (the shared row rule, the phrase style, a `nowrap`
group or button), none is left on the touched pages and states: the phrase `target-size` lines (T1's three, T4's four)
are gone; no `adjacency`, `reason-place` or `target-size` line has a root in the shared row rule (A7's 22 are the bar's
markup, LR4; T-A, S-A and the A-rows the pages' markup, LR3 and LR4); no line is new. The other changed lines are
classified above: slivers moved off an edge (LR2d), one `adjacency` line masked by an open bubble (T-A, LR4), G1's
lines naming another thing under an open list (LR2g).

**Ran once** (Chromium; `evidence/lr2cd/logs/`, each failure written as it happened, `tools/int1_eachfail.py`): the
non-browser layer of `test_webui_shell`, `test_webui_renderers`, `test_webui_walk_independence`,
`test_webui_type_scale`, `test_webui_model_list`, `test_webui_models_export`, `test_webui_datasets`,
`test_webui_finetune_page`, `test_training_page`, `test_webui_test_page`, `test_webui_data_locations` and
`test_diagnosis_panel` (974 passed, 207 browser tests skipped; no test pins the `nowrap` or `max-content` rules this
item removed); the regression at `f660010` (fails) and after (passes, with the beside self-test); `test_webui_shell`'s
harness tests for bars, groups, buttons, phrases and rows (51 passed); the layout walk in its four states; the Datasets
states at every layout size (17 cases); the browser tests of Models, Models export, the model list and Import package…
(31 passed, 4 failed as above), of Training, Fine-tune and Test (33 passed, 1 failed as above), of Diagnosis, Data
locations and Settings (29 passed, 2 failed as above), of Datasets and Sources (15 passed, 3 failed as above); and the
shared UI check at every page and size with the layout decision at every size (in the table above).

**Not run, and why**: Firefox (not installed here); the acceptance-size and read-only UI walks and the conditions walk
on the pilots (their rules are the shared UI check's and the regression's, run above; the narrow-width, 200 % text
and DejaVu conditions are the regression's own stops, produced as an equivalent window, the browser's text setting
and an injected style respectively); the other browser tests of `test_webui_shell` (headers, tables, cues and
drawers that no rule of this item touches). The page "before" screenshots were not kept: the base's gate lines are
the before record (`integrate1/logs/lines-final.json`).

## LR2d on `wt/lr2cd` (2026-12-08)

LR2d, scroll and cue (PLAN §7; LR-D3; R3, R13, R20, R21; the skill's §2 R-CUE, scroll regions and the sideways frame,
§8), built on `wt/lr2cd` after LR2c (`d9b06af`), Chromium only. Commits: `ca20f54` (the shared cut, the unit, the
table frame, the toggle, the regression), `a708985` (BACKLOG 101's walk, the skill), and the docs commit. Evidence:
the lane's `evidence/lr2cd/` (`README.txt`, `logs/lr2d-*`, `shots/lr2d-*`). The gate's lines are compared line by line
with the integration's (`integrate1/logs/lines-final.json`, `f660010`), pixel counts and generated ids normalised, each
walk's lines counted without the assertion's own summary lines.

**What the shared mechanism does now** (no page code added; one page copy deleted, as the item says):

- *The text-line cut* (`shell.py` `cutOf`, beside `boxTop`, with `shows` and `lowestLine`): at a region's top, a text
  or value line the edge would cut with less than half of it above goes under the edge whole, with any line beside it
  the edge cuts so (`sliverTop`), under the fade or the edge cue alike (R-CUE "never a sliver"). The rules are asked in
  turn until none moves the edge (`CUT_STEPS` 12), never past half the region.
- *The control and its state line* (BACKLOG 101; Codex's recheck of `36c4f4d`, item 1): a control seen above the edge
  whose tied words (`aria-describedby`, or the words' `data-for`) start right under it and are not seen goes under
  with its field box (`unitTop`): the two are seen together, or neither. Brought into view by the browser's own scroll,
  the shared caret room (`--shep-caret-room`) already brings that line with its control, at every offset the
  regression walks, so no scroll margin of the pass's was kept (tried and dropped: not reproduced as needed).
- *One table frame in two forms* (`.shep-tbl-wrap`; R20): the pass reads each frame's table against its width and marks
  the form, `data-shep-tbl`: `fit` (side by side `overflow: clip`, no scroll container, so the header sticks to the
  area's region), `x` (sideways, `overflow-y: hidden`, no height cap, its header not sticky; stacked, every table),
  `region` (a frame that scrolls down too: the declared `shep-tbl-region`, the area's one region with its header sticky
  in it, or a page's own capped box, Compare's, until LR3b). A sideways frame holding no focus stop of its own is one
  (`tabindex`, a named `region`). Its identity column (a row's own header cell, else its first cell) is pinned only
  while it takes less than half the frame (§2), opaque, with a hairline (X1).
- *A cue on each side* (X2): a region scrolled sideways keeps `data-shep-more-l` while more lies on its left, drawn
  after a pinned column (`--shep-tbl-pin-w`); the mask is one layer per edge, composed, so the foot's fade, the right's
  and the left's hold together.
- *The header's room* (R21): the pass keeps `--shep-tbl-head-h` on every frame (the header's height where it sticks,
  else 0); rows, the tree's fold toggles and every focus stop in a table's rows take it as their scroll margin. The
  model list's own script that set it (`model_list.py`, the `headRoom` lines) is deleted.
- *`NOT_REGION`*: `.shep-rs-wrap` goes (the frame covers it: Results and Compare are cued and pinned by the pass);
  `.shep-rs-top` stays, Compare's own sideways bar, which is no frame and goes with Compare's box in LR3b.
- *`toggle`*: a native Details opened or closed lays the page out again (it changes no class and resizes nothing the
  pass watched, so a region it grew kept no cue).

**Regression.**
`test_webui_shell.py::test_a_regions_edge_never_leaves_a_sliver_keeps_a_unit_together_and_frames_its_tables`: a page of
the shared sheet and head script read by the gate's own rules (`sliver`, `scroll-cue`, `adjacency`, `sideways-scroll`,
`scroll-relation`, `in-view`, `clipped`, and `region-nested` / `regions-per-area` over the walk's region list), at
1280 × 720: three bodies whose content is moved past the edge a pixel (or three) at a stop, 48 stops, with prose, a
summary list, a checkbox tied to its state line and a dimmed button with its phrase; a Details opened by a click; and
a fitting table, a Results-like sideways table, one whose identity column is half its frame or more, and a frame
declared its area's region. At `f660010` it fails (`logs/lr2d-regression-at-f660010.log`): 27 `sliver` lines, the box
seen with its state line under the edge at 11 stops, no cue after the toggle, no left cue on three frames, rows'
names lost sideways, the fitting table's header gone with its frame, the wide frame sticky and capped. After, it passes
(`logs/lr2d-regression-after.log`). Screenshots: `shots/lr2d-harness-f660010/`, `shots/lr2d-harness-after/`.

**The gate on the touched pages and states, line by line** (`tools/compare.py`):

| Walk | Base | Now | Lines that changed, classified |
|---|---|---|---|
| layout walk, first use | 88 | 81 | gone: three `sliver` lines (Training's parameters "Set by you", L3; `#shep-settings-bd`'s field note at 1366 × 768, an integration sliver; `#shep-dl-bd`'s "Advanced: source ›" at 1550 × 830): **fixed** by the text-line cut; and LR2c's four (T4's phrases, the masked ↻) |
| layout walk, empty | 148 | 146 | gone: Training's parameters and `#shep-settings-bd` slivers: **fixed** |
| layout walk, configured | 83 | 80 | gone: `#shep-models-clinical-facts` "Disease" (the Load drawer at 1280 × 720, an integration sliver), `#shep-settings-bd`, Training's parameters: **fixed** |
| layout walk, read-only | 38 | 34 | gone: `#shep-dl-bd` "Ontology and annotation files" at 1366 × 768 (the third integration sliver), Training's parameters: **fixed**; and LR2c's two phrase lines |
| Import package…: the results box under any footer (BACKLOG 101, C3/L1) | 19 | **0, passes** | all 17 `sliver` and 2 `scroll-cue` lines gone: **fixed** by the shared cut, no page change. Its broken variant's last assertion is rewritten (`a708985`): Codex's own symptom, the box in view with its state line under the edge, was the old cut's sliver and no longer occurs in either order |
| Import package…'s states | 17 | 15 | gone: the import body's two slivers at 1280 × 720: **fixed**; A8, A9, A10 stay (LR3c) |
| Models' package states | 62 | 32 | gone: X1's eight `sideways-scroll` lines (the Results name column pinned) and X2's four left-cue lines: **fixed**; seventeen `sliver` lines of the detail body and the export aside at their top (L2): **fixed**; LR2c's three phrase lines. **New, moved:** two `sliver` lines at T1_results 1280 × 720 in the detail body ("CUDA, deterministic algorithms", a Results row), a stop its act scrolls to the Results (`reveal`): scrolled, the region gives its top cut back (H01) and its edge lands where the scroll puts it (`probes`: scrollTop 1010, no cut), here on a row the base stop's edge missed. Left: the family rows' ten slivers (`#shep-models-research-rows`, the tree scrolled to the chosen row by its own `locate`: a scrolled state too), S1 (below), A1/A5/H1 (LR3b) |
| Models' grey views | 6 | 6 | none |
| Datasets' states (partial and building, operator and read-only) | 76, 43, 15, 14 | 65, 41, 14, 12 | gone: every `sliver` line (the evaluation fields, the build body, the Sources side body): **fixed**; no new line (the rest is the assertion's summary line) |
| Diagnosis' two short-window walks; the stop question | 3, 2; passes | 3, 2; passes | none (G1 on `#dx_reference_cohort`, LR2g's) |
| The shared UI check at every page and size; the layout decision | 91; passes | 91; passes | the same G1 and G2 lines; five G1 lines name another thing under the list left open, as at the integration and in LR2c (G1, LR2g's) |
| `test_webui_shell`'s region, cue, table and title walks, the two footer sweeps among them (22) | passed | passed | none |

**The gate for this item.** Of the lines whose root is LR2d's: C3/L1 (BACKLOG 101) is gone and its test green; every
top-state `sliver` line on the touched pages (L1, L2's detail and aside, L3/L4, the three integration slivers, the
Datasets bodies) is gone; X1 and X2 are gone on every Results stop walked. No line of the item's rules is left at a
region's top. **Left, each with its root:**

- *Slivers in a scrolled region* (the Models family rows, ten lines, unchanged; T1_results, two lines, moved): the
  region was scrolled by a page script (the tree's `locate`) or by the walk's own act (`reveal`), so its edge lies
  where that scroll put it; the shared cut is the top state only (H01, the owner's direction of 2026-11-28: scrolled,
  the region takes its room back and content passes its edge). The gate's `sliver` rule asks every state. **Open, for
  the planner:** whether a scrolled region's edge must also never cut a line (the scroll that brings a row into view
  stopping on a line, a page's `locate` in LR3b; or a shared rule), or the rule is the top state's. *(Named since:
  LR1, "LR2 review fix on `wt/lr2cd`" below.)*
- *S1 and S4* (a Gradio checkbox block whose own box scrolls 1 px, taking PageDown and the wheel's first turn): neither
  the frame nor the cut is its root; S1's line is unchanged. It waits for LR3b (the export aside) and LR3c (the import
  body), or a shared rule for Gradio's blocks, which is not this item's.
- *Test's read-only body* (`div.column.shep-test-bd` at 1366 × 768, 1280 × 720 and 1280 × 640: no focus stop the
  keyboard scrolls it by): three `scroll-relation` lines, unchanged; a page region with no control in it, not a table
  frame, so the frame's focus stop does not reach it (the known defect "Test's read-only body scrolling with no focus
  stop in it", LR4).
- *C1, C2, R2/R3, S3* (Compare; walked since, "LR2 review fix on `wt/lr2cd`" below: C2 fixed, C1 and R2/R3 left to
  LR3b): not walked by this lane's runs (the unit layer walks no Compare stop; LR1's
  pass-condition walk does). Inferred from the code and the regression's region-form frame: Compare's box is cued
  again by the pass (C2's "rows under its edge with no cue"), its rows' identity pinned; C1 (the detail's fade over a
  gap at Compare) is unverified. R2/R3 and S3 are Compare's box itself, a second vertical region height-capped by its
  page inside the detail's (`models_page.py:2557, 2628`): LR3b moves it onto the declared region form.

**Page copies the shared frame replaces**, left in place and deleted with their pages (LR3, LR4): Results' shade
(`models_page.py:2499-2502`, now under the shared cue), Compare's capped box, its words and bar and observers
(`results_segment.py:1435-1476`, `models_page.py:2543-2553, 2625`) (LR3b); the pages' `overflow: visible` overrides of
the frame (`models_page.py:2627` the tree, LR3b; `diagnosis_panel.py:4694`, `datasets_page.py:1116`, LR4), which the
`fit` form now draws for them.

**Ran once** (Chromium; `evidence/lr2cd/logs/lr2d-*`, each failure written as it happened, `tools/int1_eachfail.py`):
the non-browser layer of the nine touched test files (424 passed, 166 browser tests skipped); the regression at
`f660010` (fails) and after (passes); `test_webui_shell`'s 22 region, cue, table and title browser tests (passed);
the layout walk in its four states; the shared UI check and the layout decision; the Models, Models export, model list
browser tests (31 passed, 2 failed as above); Import package…'s states and the results box under any footer
(the latter twice: once before its broken variant's assertion was rewritten, once after, passing); Diagnosis' three
short-window walks (2 failed with the base's G1 lines, 1 passed); the Datasets states partial and building, operator
and read-only. The first runs of the layout and UI walks in `-q` printed truncated lists and were run again in `-vv`.

**Not run, and why:** Firefox (not installed here); LR1's pass-condition walk (Compare's stops, the conditions on the
pilots); the Datasets states other than partial and building (no line of this item's rules at the base); the
acceptance-size and read-only UI walks (the shared UI check's rules, run above).

## LR2 review fix on `wt/lr2cd` (2026-12-08)

The independent review of lane CD (`f660010..de88155`) left one P1, four P2 and four P3 findings. Each was verified
against the code first. Commits: `014e7d9` (the frame's focus stop and the `overflow: visible` frame, with their
regression steps), `620a7db` (the LR2c regression proves its rules), and the docs commit. Evidence: the lane's
`evidence/lr2cd/` (`logs/rvfix-*`, `tools/rvfix_*`, `README.txt`). Counts here follow the rule now stated in both lane
sections above: a walk's lines without the assertion's own summary lines.

| Finding | Verified | Done |
|---|---|---|
| LR2d-FOCUS-1 (P1) | reproduced: the review's `focus_probe.cjs` on `de88155`'s sheet and script, the frame `x` with `tabindex=0`, Tab focuses it, widened to 1850 px it is `fit` with no `tabindex` and the focus is on `BODY` (`logs/rvfix-probes-at-de88155.txt`) | **fixed** (`014e7d9`): `tables()` takes a stop it added back only once the focus is not in the frame; a `focusout` from a frame the pass made a stop lays the page out again, so the stop goes as soon as the focus leaves |
| LR2d-VISIBLE-1 (P2) | reproduced: `visible_probe.cjs`, form `x`, `tabindex=0`, the header at -287 px from its region's top | **fixed** (`014e7d9`): a wide frame takes a form, a pin and a stop only where it scrolls sideways itself (its `overflow-x` read with the fit form's `clip` off); a frame its page draws `overflow: visible` takes none, so its header sticks to the region that scrolls it, as at the base. The overrides themselves still go with LR3b and LR4 |
| LR2c-PROOF-1 (P2) | confirmed: no case of the harness exercised the button rules, the phrase's wrap, the stacked form beyond flex-wrap or `besides()` outside a `shep-beside-row` | **fixed** in the regression (`620a7db`); all six of the review's green variants now fail it (below) |
| LR2d-GATE-1 (P2) | confirmed: twelve lines were "Open, for the planner" | **step named** (below) |
| LR2d-PROOF-2 (P2) | confirmed: Compare's stops were not walked | **walked** (below): C2 fixed; C1, R2/R3 and part of X1 left, each with its step |
| DOC-COUNT-1 (P3) | confirmed: the LR2c section counted summary lines, the LR2d section did not, and "eighteen" was seventeen | **corrected** in both sections, the rule stated once in each |
| LR2d-EXEMPT-1 (P3) | confirmed, and found on the real page: Results' name column is half its frame or more at 1280 × 720 in DejaVu Sans, unpinned by §2, its rows nameless sideways (six lines below) | **recorded open for LR3b** (below); the harness's exemption stays local |
| TEST-VARIANT-1 (P3) | confirmed: the results-box test's broken variant only asserts that its detector does not fire | **left**, not cheap: a positive variant needs a served walk with a stood-in head script (the cut's two rules taken out), which no fixture offers. The class is proven elsewhere: the LR2d regression's own reading of the unit (`UNIT`) fails at `f660010` and on the review's `d2` variant. Recorded for LR3c, which reworks that page and its test |
| WALK-POINTER-1 (P3) | taken from the review's `bubble-*.jsonl` (not re-run) | **recorded for LR1**: `tests/fixtures/browser.py`'s UI walk should move the pointer to a neutral point and close any help bubble before each stop's reads; until then Test's "↻" line at first use, 1280 × 640, stays "masked, not fixed" (T-A, LR4). This lane does not change the gate |

**The regressions** (`logs/rvfix-regs-*.log`). Both pass at the head. At `de88155` (the lane's head before the fix,
with the new test file) the LR2d regression fails on exactly the two defects: "the frame that came to fit while it
held the focus lost the focus or its stop: {form: fit, tab: None, active: BODY}" and the `overflow: visible` frame
"took a sideways form, a stop or a pin … head: static, at: -287"; the LR2c regression passes there (its product rules
did not change). At `f660010` both fail, as before (the LR2c harness now also reports `#gw-long` cut at 320 px).
Writing the LR2c additions found two harness faults, corrected in `620a7db`: Load's phrase stood centred, away from its
control, and `reason-place` had passed only because the aside's phrase happened to share Load's line
(`logs/rvfix-regs-head-try1.log`); and the phrase ties were drawn only if a node change arrived by chance (the reflow
stop once found none), so the harness makes one, as the dashboard does.

**Broken variants** (`tools/rvfix_variants.py` on a `git archive` of `620a7db`, each restored after; logs
`logs/rvfix-variant-*.log`): every one fails its regression, for its own reason.

| Variant | Fails with |
|---|---|
| c2: the generic button rule back to `nowrap` and `max-content` | `#gw-long` cut by its panel and drawn past the window at 320 px |
| c2b: both button rules back | `#gw-export` and `#gw-long` cut at 320 px |
| c2c: the group's button rule back | `#gw-export` cut by its panel at 320 px |
| c5: the stacked form removed | under 200 % text, Start and Continue… share a line in the marked group |
| c6: `besides()` and the own-line rule back to `shep-beside-row` | the sentence after Reset stands beside it on two lines at the baseline |
| c7: the phrase back to `nowrap` | under 200 % text, "Workspaces folder not usable" ends past its row |
| f1: the stop taken back while focused | the focus on `BODY` after the widening |
| f2: no `focusout` | the frame that fits keeps `tabindex=0` after Tab moved the focus on |
| v1: the form read from the width alone | the `overflow: visible` frame `x`, with a stop and a pin, its header 287 px above its region |

**Compare's stops, walked** (LR1's frames walk, `evidence/lr1/baseline/scripts/frames_walk.py`, copied as
`tools/rvfix_frames_walk.py` to also record each region's `scrollTop`; T1_results, T2_results_newest and C1_compare at
1850 × 960, 1550 × 830 and 1280 × 720, in IBM Plex with one issue, LR1's models group, and DejaVu Sans with four; 18
stops at `f660010` and at the head; judged by each tree's own layer, `tools/rvfix_judge.py`; compared line by line,
`logs/rvfix-cmp-frames.txt`). The integration's `lines-final.json` holds no Compare stop, so the base is this walk at
`f660010`. Gate lines: 107 at the base, 65 now.

| Root | Base | Now | Classified |
|---|---|---|---|
| C2: Compare's frame with rows under its edge and no cue | 4 | 0 | **fixed** by the pass's region form |
| X2: no cue on the frame's left (and one right cue at 1850 × 960) | 19 | 0 | **fixed** |
| T1: Load's phrase meets "All shown" | 6 | 0 | **fixed** (LR2c's phrase style) |
| X1: rows without their identity sideways | 36 | 10 | **fixed** where the name column is pinned. Left: six lines at 1280 × 720 in DejaVu Sans (T1_results, T2_results_newest, C1_compare), where the name cell (`2026-10-16 12:00 UTC · ee08b61`) is half the 446 px frame or more, so §2 leaves it unpinned: EXEMPT-1's case, **LR3b** (below). Four lines at C1_compare (Plex 1280 × 720, DejaVu 1550 × 830): the column is pinned (three sticky cells) but the frame, taller than the detail's view and scrolled above it to show Compare, has one of its two rows reported out of view; not traced further, **LR3b** with the Results/Compare pilot |
| C1: the detail's fade over a gap at Compare | 4 | 4 | **left**, unchanged: the detail scrolled to Compare (`scrollTop` 1907 of 2089 at Plex 1280 × 720) ends at the bottom of Compare's capped box, the foot's "Export" 25 px under its edge, and the pass draws the 28 px fade where the gate sees no line. Not traced to the line `fadeAt` reads there; the box at that edge is Compare's own region nested in the detail (R2/R3). **LR3b**, which moves Compare onto the declared region form, checking first which line `fadeAt` reads |
| R2, R3: Compare's box a second region in the detail | 8 | 8 | **left**, LR3b, as recorded |
| S3 | 0 | 0 | not reproduced by this walk (its base line came from the spacing condition) |
| `sliver` | 3 | 16 | every one in the detail body scrolled by the walk's own reveal (`scrollTop` 812 to 2024): the base's three at C1_compare (DejaVu, 1550 × 830) stay, thirteen at T1_results and T2_results_newest are new where the reveal now leaves the detail's edge: the scrolled-state class, named below |
| H1 (`help-on-page`) | 18 | 18 | unchanged, LR3b |
| O1 (`overlap`: the brand over the area switch, DejaVu with four issues) | 9 | 9 | unchanged, LR2g (the shell's header) |

**Slivers in a scrolled region: the step named (LR2d-GATE-1).** Twelve lines on the touched pages (the Models family
rows, ten, in `#shep-models-research-rows`, scrolled by the tree's own `locate` to the chosen row: `scrollTop` 41 in the
lane's probe of 04:40Z, `PROGRESS.md`; T1_results' two in the detail body, scrolled by the stop's `reveal`: 1010 in that
probe) and the sixteen above (the detail body at `scrollTop` 812 to 2024, `logs/rvfix-cmp-frames.txt`) lie in a region
scrolled by a script, none at a region's top. Root: the gate's `sliver` rule reads every scroll state, while the
owner's H01 (2026-11-28) makes the cut the region's top state only: "scrolled down by any means, … content passing its
edge with the fade or the edge cue". **Step: LR1**, which restates `sliver` to the region's top state (a scrolled
region's edge read by the cue rule alone), with the planner at Checkpoint A since it reads the owner's H01; until then
these lines stay on the known list under this root. Should the owner rule instead that a scroll a page makes itself
must land on a line, the family rows' ten go to LR3b (the Models tree's `locate`); the walk's own reveal is no product
step.

**Open for LR3b (LR2d-EXEMPT-1).** A table whose identity column is half its frame or more is not pinned (§2: a pinned
column never takes most of a narrow frame), so its rows lose their names sideways. The regression's `#tb-wide2` is that
case, exempted in the harness alone; Results at 1280 × 720 in DejaVu Sans is the same case on a page (six X1 lines
above). LR3b's Results/Compare pilot decides how such rows keep their identity: an identity cell capped under half the
frame (Results' name can wrap its fingerprint under its date at its " · "), or another form the owner prefers.

**Ran once** (Chromium; `$SLOT` for every browser run; logs in `evidence/lr2cd/logs/rvfix-*`): the review's two probes at
`de88155`; the two regressions at the head (passed), at `de88155` and at `f660010` (failed as above); the nine broken
variants; the frames walk at `f660010` and at the head; the non-browser layer of `test_webui_shell`,
`test_webui_models_page` and `test_webui_model_list` (262 passed, 144 browser tests skipped). A first head run of the
regressions (`rvfix-regs-head-try1.log`) found the two harness faults above. **Not run:** Firefox (not installed); the
Models package states and the other page walks of the lane, since the fix changes a frame only where it is focused
while its table comes to fit, or where its page draws it `overflow: visible` while wider than it, and every frame on
the configured pages at 1850 × 960 and 1280 × 720 fits (the review's `frames-head.json`); the results-box variant
(TEST-VARIANT-1, left above).

## The LR2g lane: the shell at 320 CSS px and in short windows, and G1 (wt/lr2g, 2026-12-08)

*2026-12-08, on `wt/lr2g` from `f660010`. Chromium only, each test's verdict from one completed run; the evidence
folder is the scratchpad's `evidence/lr2g/` (`README.txt`, `logs/`). PLAN §7, LR2g's note.*

**What the lane owns** (this record's table "The gate findings left at the base, by root"): R1 (`region-nested` at
1280 × 640), P2 (`page-sideways` below 864 CSS px: zoom 150 to 200 %, the 320 reflow), O1 (the brand over the area
switch at doubled type), A4's LR2g part (Models at 1280 × 640) and G1 (`left-open`).

**The regressions, each failing at `f660010` and passing after** (`test_webui_shell.py`; the base run is a
`git archive` of `f660010` with the new tests and walk, `logs/run-base-regress.log`):

| Test | At `f660010` | After |
|---|---|---|
| `test_the_shell_reflows_at_320_and_draws_a_short_window_at_its_own_height` (every page at first use; 1850 × 960 then 1280 × 640; zoom 200 % of 1850 × 960 and 1280 × 720; 400 %: 462 × 240, then 320 × 180) | 186 lines: R1 at 1280 × 640 (7 regions inside the page: Diagnosis' fields, Training's parameters, Fine-tune's form, Test's body, Settings' three bodies), the frame 720 px tall there and the document scrolling 80 px (14 `floor`), P2 on every page at 640 × 360, 462 × 240 and 320 × 180 (224, 402 and 544 px; 21 lines and their 42 `floor` lines), and the header and footer drawn past the window there (102 lines: Settings, the stage hint, the area switch, the chips, the research tabs, the footer) | passes |
| `test_the_header_holds_its_words_at_the_browsers_doubled_text_size` (Chromium's own 32 px default size; Training and Diagnosis at 1850 × 960 and 1280 × 720) | 30 lines: O1, the brand drawn over "Diagnosis (clinical)" on both pages at both windows (4), and 26 words standing out of their boxes (the research tabs 10, the area switch 8, Settings 4, the chips 4) | passes |
| `test_a_selects_list_is_drawn_only_while_the_focus_is_in_its_select` (a bare Gradio 6.30 app with the shell's style sheet) | fails: both lists stay drawn after Tab leaves, and the second one takes the pointer's click meant for the first one's option | passes: no list drawn once Tab has left, the focus on the next control, no value changed, no change or select event; a pointer pick still one change and one select |
| `test_the_real_tab_leaves_no_list_drawn_on_a_page_with_a_select` (the gate's `left-open` on Fine-tune and Training at first use) | 4 lines (`#ft_dataset`, `#ft_run`, `#ft_checkpoint`, `#shep-train-dataset`) | passes |

**The gate on the touched walks**, against the integration's lines (`integrate1/logs/lines-final.json`), generated ids
and px counts normalised (the integration's `compare.py`):

| Walk | Base | After | The lines that changed |
|---|---|---|---|
| the shared UI walk | 91 | 2 | G1's 89 `left-open` gone; the 2 left are G2's `tab-reach` (`shell.picked`, not this lane's) |
| the acceptance sizes walk | 55 | 0 | G1's 55 gone; passes |
| the read-only walk | 49 | 0 | G1's 49 gone; passes |
| Diagnosis' two short-window walks | 5 | 0 | G1 on `#dx_reference_cohort` gone; both pass |
| Datasets' build walk | 20 (16 G1, 4 `adjacency`) | 4 | G1's 16 gone; the 4 dimmed-list lines (LR4) are the base's. The first run also drew "Show it ›" between "Import package…" and its phrase at the running stop (2 lines); a second run of the worktree and a run of `f660010` with only G1's rule did not: run-to-run variance of that stop, the Datasets bar's root (A7/A8) |
| Sources' view | 2 (G1) | 6 | G1's 2 gone; 6 `adjacency` it hid: Get and Add dimmed with nothing tied (the known "Datasets' controls" root, LR4). Reproduced: `f660010` with only G1's rule draws the same 6 |
| the layout walk, first use | 88 | 92 | all at 1280 × 640, below |
| the layout walk, empty | 148 | 151 | all at 1280 × 640, below |
| the layout walk, configured | 83 | 87 | all at 1280 × 640, below |
| the layout walk, read-only | 38 | 45 | all at 1280 × 640, below |
| the Datasets states test (16 failing cases of 17; zero-operator passes, as at the base) | 487 | 430 | G1's 52 gone; at 1280 × 640, now drawn at its own height, 6 gone (Import package… and its phrase "not seen together" in three operator states; three `sliver` cuts of the evaluation preview's fields) and 1 new, a `sliver`: Sources' side body cuts "Details ›" at its edge (partial, read-only; LR2d's text-line cut). Every other line is the base's |
| Models' views at 1280 × 640 and 320 × 180 (a scratch walk, `models_short.py`: 13 views, 26 stops) | not walked by this lane (LR1's pass-condition walk found R1 and A4 there) | 2 | no line of R1, P2 or `floor`; A4 gone (Export and its phrase seen together at M0_no_transfer); the 2 left are `adjacency`, A1 (M0_live_run) and A5 (X8_gone), LR3b's |

**The layout walks' changed lines, every one at 1280 × 640.** The window is now drawn at its own height, the frame
still and each area's region taking what is left, where at the base it was drawn 720 px tall and the walk measured the
floor's layout. What a shorter region shows there is the page's, of roots this record already lists at other stops:
`target-size` on Diagnosis' Explanations row (its neighbour differs: "Why Run Diagnosis is unavailable", "Change
model…" or its read-only phrase in place of "Choose one in Settings › Data locations"; the base has the same row at
1280 × 720), Fine-tune's start phrase meeting "More settings ▼", Test's "Deterministic execution" meeting its start
phrase, Settings' "What each allocator does ▼" meeting "Automatic" (the base's 1366 × 768 kind), and `sliver`, a line
a region's edge cuts (Test's body; read-only Settings' and Data locations' bodies: LR2d's text-line cut, each page's
part in LR4, as at the integration). None is R1, P2, O1 or G1: the page does not scroll at 1280 × 640 (no
`floor`, no `region-nested` in the regression walk).

**Lines G1 hid** (a list left drawn lies over what is under it, and the walk judges no control under an open
layer): Sources' Get and Add dimmed with nothing tied, reproduced on `f660010` with only G1's rule added
(`logs/run-baseg1-srcbuild.log`).

**The shell's own walks** (`test_webui_shell.py`): `test_no_header_element_covers_a_tab_at_any_width` (now to 640
and 320), `test_the_wrapped_chips_sit_on_their_own_line_under_the_area_switch`,
`test_a_window_wider_than_tall_stacks_where_side_by_side_does_not_fit` (800 × 600 at its own width, 1280 × 640 at its own
height), `test_one_layout_decision_at_every_size_and_back` and
`test_the_floor_rule_reads_side_by_side_as_drawn_and_holds_the_claim` pass. The header test's first run found two
defects of this lane's own header at 320 and 800 px with a chip as wide as its cap (its words cut short of the cap,
then Settings' top under the chips' box): fixed in `03f6709` (the chips' words wrap on a line of their own, Settings
below the chips' box) and passing after. `test_every_select_choice_in_the_dashboard_is_its_one_event_per_pick` and the
non-browser layer of the related files pass (`logs/nonbrowser1.log`, `nonbrowser3.log`).

**Which code each run saw.** The shared, layout, page and Datasets walks ran on the worktree before its last header
changes (`03f6709`: the chips' wrap on a line of their own, their one-line measure, Settings' place under them), which
act only where one line cannot hold the chips beside Settings, a width none of those walks' windows reaches (1050 px and
wider). The regressions and the header test ran on `03f6709`'s code.

**Test-layer changes with the item.** The walk's `floor` rule holds every window at its own size (frame no larger
than the window, side by side no taller; no sideways document scroll; side by side no document scroll; nothing fixed
or sticky over half the window), its self-test is `test_the_floor_rule_holds_every_window_at_its_own_size`, and
`effective_size` and `at_floor` are gone. The walk's `open` waits for the page to hold still before it clicks a tab,
as its drawer opener does: the header now reflows with the window, and a click right after a resize from 320 × 180
to 462 × 240 landed where the layout pass was about to move Settings from (the first run of the reflow regression).

**Not run, limits.** Firefox. Real browser zoom (every zoom step is an equivalent window at that device scale; the
32 px text is Chromium's own setting). The zoom steps of 150 and 175 % (their windows between 1280 and 640 CSS px wide,
stacked at their own width under the same frame rule) are not among the regression's stops. LR1's pass-condition walk on the pilots under every condition (not part of the
unit layer); the conditions this lane touches are walked by its regressions on every page at first use and, for
Models, by the scratch walk above. `aria-expanded` stays as Gradio leaves it on a select whose list the rule hides
(Gradio's own attribute; the list is drawn again as the select takes the focus).

## The LR2g lane, second assignment: G2, the job output tail and the service log (wt/lr2g, 2026-12-08)

*2026-12-08, on `wt/lr2g` from `f7984f7` (the LR2g lane's head; `shell.picked`, the job runner and the job scripts
as at `f660010`). Chromium only, each test's verdict from one completed run; the evidence folder is the scratchpad's
`evidence/lr2g/` (`README.txt`, second assignment; `logs/`, `g2/`, `tail/`). PLAN §7 LR2g's G2 note, §6's R-INT1-2
paragraph. Commits: `63c6c2e` (G2), `8a3f253` (the tail), `17f41af` (the service log).*

**What the lane owns:** G2 (`tab-reach`, this record's table "The gate findings left at the base, by root": the shared
UI walk's two lines on Training's Continue drawer); R-INT1-2, a job's output tail, decided by the planner under LR-S
三 on 2026-12-08 (no gate rule reads a job's output: its checks are the regressions below); and the integration
recheck's note on logging a lone surrogate ("At the integration with the LR2 shared roots").

**The regressions, each failing on `f7984f7` and passing after** (the base runs: a `git archive` of `f7984f7` with
the new tests, `logs/g2-unit-base.log`, `logs/tail-unit-base.log`):

| Test | At `f7984f7` | After |
|---|---|---|
| `test_webui_shell.py::test_one_pick_of_a_select_is_one_request_and_the_pages_write_is_none` (a bare Gradio 6.30 page, ten acts on one select) | fails: Tab, a typed filter left with Tab, Escape then Tab and a click elsewhere each sent one request; the five picks one each, the server's write none | passes: each pick one request (an option clicked, the same option again, ArrowDown and Enter, Enter on the value shown, a typed filter and Enter), none for the four blurs that chose nothing or the server's write |
| `test_webui_shell.py::test_every_select_choice_in_the_dashboard_is_its_one_event_per_pick` (the wiring) | fails: `_on_workspace` listens to the select's blur | passes: each single select's one blur step runs in the browser alone; every choice listener is on its pick number's change |
| `test_job_slots.py::test_a_jobs_traceback_is_one_line_in_its_tail_and_whole_in_the_service_log` | fails: the training tail holds the chained traceback (the device, the address, the markup, the server path) | passes: the tail, `error_message`, the status the API returns, Training's banner and Test's card hold the job's own lines and one line per traceback naming its type; the service log every line, under the job's id |
| `test_job_slots.py::test_a_running_jobs_progress_reads_at_once_and_a_traceback_only_once_it_ends` | fails: no `OutputTail` | passes |
| `test_measure_scorer_program.py::test_a_checkpoint_that_does_not_parse_is_refused_naming_it` (five kinds of junk) | 5 fail: torch's text in the refusal line (up to 900 characters: PyTorch's advice, a URL, terminal escapes) | 5 pass: "<path>: the file cannot be read as a checkpoint; Ref: <Type>. Nothing was written.", torch's text in neither stream |
| `test_train_base_stage.py::test_an_error_after_the_run_directory_is_claimed_is_a_failure_not_a_refusal` | fails: "Training failed: a shape the model does not take" | passes: "Training failed", the text in the traceback |
| `test_service_log.py::test_a_records_lone_surrogate_reaches_the_service_log_as_its_escape` | passes (nothing to fix, below) | passes |

**The gate on the touched walks:**

| Walk | Base | After | The lines that changed |
|---|---|---|---|
| the shared UI walk (`test_every_page_at_every_size_passes_the_ui_measurement_check`) | 2 (the LR2g lane's after run, `logs/run-after-shellwalks.log`) | 0 | G2's two `tab-reach` lines ("▸ Continue Training" dimmed once the focus went round the page, 1850 × 960 and 1440 × 1600) gone; passes (`logs/g2-uiwalk-after.log`) |
| the acceptance sizes walk and the read-only walk (every select on every page picked or passed by Tab) | 0 and 0 (the LR2g lane's after runs) | 0 and 0 | none; both pass (`logs/run-g2-accept.log`) |

**G2 as the owner meets it** (`g2/probe_drawer.py`, the demo workspace with a disease run trained on the CPU, the
service run from each repository (`served_page.served_service`: uvicorn, its footer stood in), 1850 × 960: Training, the
Continue drawer open, the focus on the Dataset select, one real Tab): at `f7984f7` the Tab sent 2 requests and "▸
Continue Training" went from enabled to dimmed (`g2/drawer_before.json`, `training_continue_tab_before.png`); after, it
sent none and the button stays enabled, the focus on the dataset fingerprint's copy button (`drawer_after.json`,
`training_continue_tab_after.png`).

**The pages that pick, in a browser** (`logs/run-g2-picks.log`): the browser tests of the pages whose selects
`picked` wires and of the requests a pick sends, 10 cases: Test's run options, Models' one pick one request and its
tree, Models' export form under a late drawing (3), Diagnosis' stale answer, Start's selection, Datasets' search,
clear and paste in a select, Settings' restart: 10 passed.

**The non-browser layer of the related files** (58 unit files and two integration files: every `test_webui*`,
`test_training*`, `test_diagnosis_panel`, `test_finetune*`, `test_evaluation_import`, `test_job_*`,
`test_measure_scorer_program`, `test_train_base_stage`, `test_dashboard*`, `test_entry_documents`; `logs/nb*.log`): in
four parts, `-n 2` but `test_training_api` (without, its surrogate case). The first 18 files: 710 passed, 1 failed,
`test_diagnosis_panel.py::test_the_task_inputs_are_never_run_outputs_and_clear_on_every_edit`, which pinned the cohort's
`blur` and ran before its update in the G2 commit (passes after it, `logs/nb1-rerun.log`). The next 18 and the two
integration files: 738 passed, 4 failed (read from its progress lines: it was stopped after its last test, before its
summary), the four Datasets browser tests, every line the base's known roots (`adjacency`: Build workspace, New
workspace…, Add and Import package dimmed with nothing tied, the Datasets list, LR4; `sliver`: the package body's cuts
at 1280 × 720, BACKLOG 101). Those two parts found a Node.js on the path, so their browser tests ran, outside the shared
slot; the last two ran with none: the other 21 `test_webui*` files 906 passed, 192 skipped (the browser tests),
`test_training_api` 105 passed. Nothing unexplained.

**The job output tail, as drawn** (`tail/jobs_before.png`, `tail/jobs_after.png`, the regression's output through
the runner of each head with the dashboard's style sheet): before, Training's banner says "Last error printed:
_pickle.UnpicklingError: invalid load key, '<' at 10.20.30.40:29500." and its Last output the two tracebacks whole
(a device, an address, `<img src=x onerror=alert(1)>` as text, the frames' paths redacted to "a path outside the
workspaces root"), and Test's card the out-of-memory traceback with `<script>alert(1)</script>`; after, each
traceback is one line, "An unexpected error, written to the service log with this job's whole output (job …); Ref:
UnpicklingError" (and "Ref: OutOfMemoryError"), the progress line, the job's own ERROR line and measure_scorer's
refusal kept. Training's "Last error printed" now reads the job's last ERROR line ("Training failed"), not the one
line: that reader is the page's (`training_console.last_error_line`), left to LR3a.

**Logging a lone surrogate: safe, recorded and pinned.** The service's one logging setup is `src/api/main.py`'s
`logging.basicConfig`: one `StreamHandler` on stderr (no file handler anywhere in `src/`; the launcher points fds 1
and 2 at the launch log and execs the server, systemd at the journal). Python opens stderr with
`errors="backslashreplace"` whatever it is and whatever `PYTHONIOENCODING` says, so a refused read's loader text with
a lone surrogate is written as `\udc80`, never dropped (`test_service_log.py`; `logs/log-broken-variant.txt`: the same
record through a strict UTF-8 `FileHandler` in the handler's place prints "--- Logging error ---"). The integration's
note stands as it was: the only failure is pytest-xdist's, a worker stopping when it hands back a report whose
captured log holds the surrogate (`test_checkpoint_paths`' case, and `test_training_api`'s
`legacy-protocol-surrogate` case, met by this lane's first `-n 2` run, `logs/nonbrowser-g2tail-xdistcrash.log`); both
run without `-n`.

**Found, recorded, not fixed (outside these items):** Diagnosis' own head script (`diagnosis_panel.INPUTS_HEAD`)
counts every `focusout` of the Reference cohort as an edit of its inputs, its copy of "the blur is the choice": Tab
passing that select still hides a shown answer by the page's answer gate (no request now, where `f7984f7` also sent
the cohort's pick and cleared the result). It would count the pick the shell records (`PICKS_HEAD`); Diagnosis'
move (LR4). `build_form.build_reason`'s traceback branch meets no traceback in a tail any more (the one line is the
reason a failed build shows); it goes with Datasets' move (LR4). `cohort_registry._read_checkpoint_record` refuses a KG
edge set's checkpoint torch cannot parse with torch's text in its words, which Datasets › Evaluation data import shows
in process (not a job, so not the tail's rule); it would say `refusal_line`'s words (PLAN §6, R-INT1-2). *(Both fixed
by the recheck of the integration, 2026-12-08: the cohort refusal in `refusal_line`'s words, RC-LEAK-1; the
traceback branch gone, a record read back by the tail's rule, RC-LEAK-2; below.)*

**Not run, limits.** Firefox. The real launcher's flow (the service log's handler was exercised by importing
`src.api.main` with stderr a file, as the launcher leaves it). A real job dying on a real loader error through the
real runner (the runner's tests stand the process in, `FakeProcess`, with the output a dying script prints; the
scripts' own lines are tested in process). Keyboard picks with an IME composing (an Enter that ends a composition is
recorded as a pick only if Gradio then blurs the box).

## The LR2g lane, the review's fixes (wt/lr2g, 2026-12-08)

*2026-12-08, on `wt/lr2g` from `80b0f7d`, the independent review of lane G: LR2G-CUT-1 (P1), GATE-1 and TAIL-1 (P2),
TAIL-2, PROOF-1, CLASS-1, DOC-1 and A11Y-1 (P3). Chromium only, each verdict from one completed run; the evidence
folder is the scratchpad's `evidence/lr2g/fix3/` (`README.txt` of `evidence/lr2g/`, third assignment; `logs/`,
`shots/`, `probes/`). PLAN §7 LR2g's note and §6's R-INT1-2 note.*

**LR2G-CUT-1, confirmed and fixed at the shell.** Gradio 6.30's own `.gradio-container-6-30-0 { overflow: hidden }`
(its `core-*.css`), with the floor gone, cut what a page that has not moved still lays out wider than the window, and
so did the shared panel (`.shep-panel { overflow: hidden }`, for its corners) where a page's row ran past it: out of
reach, where `f660010` drew the frame 864 px wide and scrolled sideways to it. Stacked, both now draw their overflow
(`style.SHELL_CSS`, the `STACK` block); the frame stays the window's width and holds no floor, so the document scrolls
sideways around such a page alone, by what its own content needs. Three ways were measured on every page at first use
(`probes/variant.*`, `logs/v_*.json`): the frame's overflow alone left Datasets' "Settings › Data locations", Settings'
Stop service and Diagnosis' Top-K cut by their panels; the frame taking its content's `min-content` width (the
review's suggestion) widened Fine-tune, Datasets and Settings at 320 CSS px by 71, 45 and 18 px where nothing
overflows and still left most of Training's run bar past its frame (frame 586 px, content 657); the frame and the
panel drawing their overflow (taken) leave nothing cut by the shell and scroll only the pages whose content needs it.

| Window (first use) | Training | Diagnosis | Models | Datasets, Fine-tune, Test, Settings |
|---|---|---|---|---|
| 640 × 360 (zoom 200 %) | scrolls 17 px | none | none | none |
| 462 × 240 (zoom 400 %) | 195 px | 20 px | none | none |
| 320 × 180 (reflow) | 337 px | 91 px | 92 px | none |

**LR2G-GATE-1: the regression now asks what the shell cuts, and lists the pages' own lines.**
`test_the_shell_reflows_at_320_and_draws_a_short_window_at_its_own_height` keeps the frame's part of `floor` (frame no
larger than the window, side by side no taller and the document still, nothing fixed or sticky over half the window;
the document's sideways scroll is the page's once the frame is the window's width), `region-nested`, `reflow-keeps`
and the header, and adds `_CUT_JS`: no box of the shell (the frame, a box around it, or a shared panel) cuts a control
or a line of a page's words, in either axis, at any of its windows (what a closed `<details>` holds is not drawn).
At `80b0f7d` it fails with 20 such lines (`logs/run-reflow-base2.log`): Training's Run name, its ⓘ, the Dataset select,
Start's reason and Details cut by `.gradio-container` at 640, 462 and 320; Models' Clear, Help: Order, the empty-list
text, the panel's right-hand words and Export at 320; Diagnosis' Top-K and Explanations, Datasets' "Settings › Data
locations" and Settings' Stop service cut by their panels. After: passes (`logs/run-reflow-after2.log`), at the
new 1280 × 540 stop too (A11Y-1: side by side, the document still, no region in another, nothing cut at its foot).
The gate's rules on the pages' own content are asked at the same stops and printed with the test's output; they are
the pages', each with its step:

| Line at first use | Root | Step |
|---|---|---|
| `page-sideways`: Training 17, 195, 337 px (640, 462, 320); `narrow-box`: Run name holds 9.8 px (640, 462, 320) | Training's run bar: its fields keep their row (Run name's `min-width: min-content` beside the Dataset select) | LR3a |
| `page-sideways`: Models 92 px (320); `overlap`: "Order" over Clear by 37 × 18 px (640) | Models' search bar and its panel head keep one line | LR3b |
| `page-sideways`: Diagnosis 20, 91 px (462, 320); `in-view`: Top-K 20, 91 px right of the window (462, 320) | Diagnosis' inputs keep their row of options; Top-K's own field box (`#dx_top_k`) cuts it | LR4 (Diagnosis); the `in-view` line is the base's (7 at `f660010`) |

None is the shell's: the frame is the window's width at every stop, and nothing of the shell cuts anything.

**LR2G-TAIL-1 and -2, confirmed and fixed** (`1c3fd53`). The root: `OutputTail` held every line after a traceback's
exception line, as its message, until a logging line or a script's name; a job script that logged a traceback
(`exc_info`) and went on printed its own words after it, so export's and import's refusal after `package_transfer`'s
warning became the one unexpected-error line. The six job scripts now set their logging up through
`src/utils/logger.job_logging`: a logged traceback's every line is drawn after "| " (`TRACEBACK_MARK`), and the tail
ends it at the first line without the mark. The interpreter's tracebacks keep their rule; an exception group is one
(Ref: `ExceptionGroup`), and the program's own next line is only a record in the scripts' exact formats or a script's
name first, so "ERROR: /srv/…" inside a message stays the message's. train_model logs torch.compile's failure by its
kind, its text in the marked traceback. Regression `test_package_export.py::test_a_refusal_printed_after_a_logged_traceback_stays_in_the_jobs_tail`
runs the real export command with its loader raising a text holding a device, an address, markup and a path: at
`80b0f7d` the tail ends with the one line and the refusal is gone (`logs/tail-base.log`); after, the one line then
"Not exported: the run … : the file cannot be read as a checkpoint; Ref: UnpicklingError.", nothing of the loader's
text. `test_job_slots.py::test_a_logged_traceback_ends_at_its_mark_and_an_interpreters_at_the_jobs_own_line` (real
tracebacks from Python's own formatting; at `80b0f7d` an `ImportError`, a unit test of the new rule) and
`::test_every_job_script_sets_its_logging_up_as_a_job_script`. The 620 non-browser tests of the files the change
touches pass (`logs/tail-nb-after*.log`; `test_listed_checkpoint_reads.py` without `-n`, its surrogate case). Left to
Datasets' move (LR4): `build_form.build_reason` now joins the one line and a refusal printed after it, where it would
take the refusal alone (a package job's page reads its recorded words first; no build path logs a traceback today).

**LR2G-PROOF-1.** `test_a_selects_list_is_drawn_only_while_the_focus_is_in_its_select` now reads the three Tab states
before the pointer's pick and says a click a list intercepts instead of throwing: on `80b0f7d` with the G1 rule removed
it fails on its own assertion, the second Tab's state (`logs/run-g1-noRule.log`). The lane's
`test_a_running_jobs_progress_reads_at_once_and_a_traceback_only_once_it_ends` is a unit test of the new rule (at
`f7984f7` it failed only for want of `OutputTail`), not a reproduction; the reproduction is
`test_a_jobs_traceback_is_one_line_in_its_tail_and_whole_in_the_service_log`.

**LR2G-CLASS-1, corrected (the lane's section above, its 1280 × 640 paragraph).** Three kinds of line at 1280 × 640
have no line at any stop in `integrate1/logs/lines-final.json`: they are new at the condition LR2g touches, each the
page's: `target-size`, Fine-tune's start phrase against "More settings ▼" (LR4, Fine-tune); `target-size`, Test's
"Deterministic execution" against its start phrase (LR4, Test); `sliver`, a line of Test's body cut at its region's
edge (LR2d's text-line cut, Test's part in LR4). The allocator line ("What each allocator does ▼" meeting "Automatic")
has its base kind at 1550 × 830 read-only, where the same summary meets "Operator controls only", not at 1366 × 768
(Settings' own, LR4).

**LR2G-DOC-1.** `shell.TAB_GROUPS`' comment no longer says a line never starts with a separator: at 320 CSS px the
research tabs wrap and the second line starts with the group separator before "Test", a visual-review line (the
`tab-lines` rule), recorded here, not prevented. The deployment guides (en, zh) say a page whose content still needs
more width than the window scrolls sideways to it until its layout is reworked, and the skill's §1.1 note that the frame
and a shared panel hide nothing of it. PLAN §3.1's LR-D6 row still names `STACK_FLOOR_WIDTH`, and §3.3's OWN-SW5 record
is superseded: left to the integrator (this lane adds notes under its own items only).

**LR2G-A11Y-1.** `aria-expanded` stays `true` on a select whose list G1's rule hides while the focus is elsewhere
(Gradio's own attribute). *Fixed since, at the integration (`b2596ee`, `shell.SELECT_EXPANDED_HEAD`), and so not on
checkpoint A's questions; a screen reader is not verified, which checkpoint A lists among what was not verified (this
line said "on checkpoint A's list, as before" until the recheck of the integration, RC-CPA-1).* A side-by-side window
shorter than 1280 × 640 is now walked (1280 × 540, every page at first use): no line.

**The walks the stacked change can reach, one run each on the fix** (`logs/runlists-fix3.log`; lines by
`integrate1/tools/faillines.py`, compared with the lane's after run, `lr2g/logs/lines-after.json`, by `compare.py`):
the shared UI walk passes, and so do the shell's other walks (`test_a_window_wider_than_tall_stacks…` at 800 × 600
included), but `test_no_header_element_covers_a_tab_at_any_width`, which asserted the document never scrolls sideways
at any width: at 320 Diagnosis, the default page, now scrolls 91 px by its own inputs, where `80b0f7d`'s frame cut
them. The test is a header test; it now holds the frame at the window's width and every part of the header inside the
window (`e295200`), and passes. The layout walks: first use 92, empty 151, configured 87, read-only 45 lines, each
line the same as the lane's after run. The Datasets states test: every case's lines the same (zero-operator passes, as
before). Datasets' build walk: the 4 dimmed-list lines (the "Show it ›" run variance did not recur); Sources' view: the
same 6. Diagnosis' two short-window walks pass. Not run: the acceptance-sizes and read-only walks (every window 1440 CSS
px wide or more, side by side, where the change does not act), the header's 32 px test (1850 and 1280 wide).

**Not run, limits.** Firefox. Real browser zoom (the zoom steps are equivalent windows). The configured and read-only
states at 640 and 320 CSS px (the regression walks first use; the layout and Datasets walks above walk their sizes,
1050 CSS px and wider).

## The integration of LR2c/d/g and LR2f (`wt/lr`, 2026-12-08)

The gate at the merged head `b4a9b9b` (`432887a`, lane CD with lane G, and LR2f's record), Chromium only, on a
`git archive` of it, each test run once. Ran: the non-browser layer of every unit-test file changed since `f660010`
and of the shell's own (`test_webui_shell`, `walk_independence`, `conditions`, `review_report`, `notify`,
`type_scale`, `service_log`; 24 files with the page tests: 1236 passed, no failure, 226 browser tests skipped), then
those 226 browser tests in nine chunks: **200 passed, 26 failed**. `lint-imports`: 5 contracts kept. `ruff` on the 23
changed `.py` files: 744 findings against 854 at `f660010`; the 8 new ones (an `E402` in `measure_scorer`'s path
block, `UP006`/`UP045` on the job output tail's and the logger's new lines, a `B905` in a test) fixed in `d05a66a`, so
none is new. Evidence: the integration's `evidence/integrate2/` (`logs/`, `lists/`, `tools/`, `PROGRESS-integrate.md`);
each failing line compared with the base's (`integrate1/logs/lines-final.json`) and each lane's after run
(`tools/cmp2.py`, `logs/cmp-sofar.json`).

| Failed at `b4a9b9b` | Class | Root and step |
|---|---|---|
| `test_details_opens_model_in_use_at_its_top_and_recorded_results_at_evidence` (Diagnosis) | test misjudgement, **fixed** | it read the drawer region's room at its top state (60 px) and asked a redraw at the end to keep it (51 px); LR2d's shared cut (`ca20f54`) ends the region at its top state in the gap above a line it would cut, 9 px shorter than scrolled (its view 747 against 756 px, `logs/dx-view.log`); lane CD last ran the test at 02:42, before that commit. The test now reads the room where the reader scrolled |
| the layout walk, first use (83 lines) | known lines, and one test misjudgement, **fixed** | every line a base or lane line but Test's at 1280 × 640: "Register when the run ends" `target-size`, meeting the Start phrase. The checkbox lies under the Run region's edge, its box under the foot's Start button (`probe-t4/`: the label at 488 to 509 px, Start at 459 to 498, the region's edge at 448): the walk took a target its region had scrolled out of view as drawn there (the base's "Help: Batch size" and lane G's "Deterministic execution" lines at that stop: the same misjudgement, and so were 20 other `target-size` lines in the four states, below). Fixed in the walk (below) |
| the layout walk, empty (149), configured (83), read-only (36) | known | every line a base or lane line; gone against the lanes: LR2d's slivers on lane G's side, G1's lines on lane CD's |
| `test_every_datasets_state_at_every_layout_size_has_no_finding` (16 of 17) | known | every line a base or lane line (the Datasets roots LR1 listed, LR4); gone: G1's and LR2d's slivers |
| Datasets' build (4), controls (4), Sources' view (6) | known | the Datasets dimmed list (LR4): lane G's lines |
| Import package…: package states (16) | known | A8, A9, A10 (LR3c): lane CD's lines |
| Fine-tune at first use (3) | known | `hint-order` on `#ft_run` (the base's) |

Passed at the merged head: the shared UI walk, the acceptance sizes, the read-only walk, the layout decision,
Diagnosis' two short-window walks, the Training, Fine-tune and Test page walks, the results box under any footer.

**What the integration fixed, each with a regression that fails first** (variants of the fix tree with the one fix
taken out: `logs/varBase-varBase.log` on `b4a9b9b`'s product with the new tests, `logs/varV-varV.log`,
`logs/varT-varT.log`; after: `logs/fixA-fixA.log`, `logs/fixC-fixC.log`):

- *A build's reason* (`d05a66a`): a refusal printed after a traceback is the reason alone again; the tail's one line
  stands only when nothing followed it (`test_a_refusal_printed_after_a_traceback_is_the_builds_reason_alone`).
- *The research tabs' separators* (the design review's DR-3): a row the browser wrapped is marked
  (`data-shep-tabs-wrapped`, `tabLines`) and draws no separator; the gaps stay. Before: at 320 CSS px the second
  line started with the separator before "Test".
- *The key-value list's stacked form* (DR-4): a list narrower than `style.KV_STACK_BELOW` (22em of its own text, 330
  px at the default size) draws each key above its value, by a container query of its own. Before: at 288 px the
  value stood beside its key, a word a line. The threshold: every list of a panel at 320 CSS px is 254 px wide; at
  the owner's two windows the narrowest list is Settings › Data locations' "In effect", 351 px at 1550 × 830 (a value
  217 px beside its key), so none stacks there; 26em, tried first, stacked those (`redesign/`, `tools/dr2/kvjudge.py`).
  Lists drawn on pages wider than the window at 320 (Models, the accepted interim LR2G-CUT-1) are 363 px and keep
  their keys beside.
- *A select's list the focus has left* (A11Y-1): `shell.SELECT_EXPANDED_HEAD` says `aria-expanded="false"` on a box
  Gradio holds expanded while its list is not drawn (G1), and gives Gradio's word back when the focus returns to a
  select whose list Gradio still holds. Before: `aria-expanded="true"` on the select the real Tab had left.
  **Not verified: a screen reader** (none on this host); the state is read from the DOM in Chromium.
- *The walk's pointer* (WALK-POINTER-1): each stop is measured with the pointer at the window's corner and no help
  bubble open. Before: a bubble a click left pinned stayed open over the stop. On the fix tree Test's "↻" `adjacency`
  line at 1280 × 640 at first use shows again (T-A, LR4): first use 84 lines, the 83 and that one.
- *The walk's `target-size` rule*: a target its own region scrolls wholly out of view (past the padding box of an
  ancestor that clips or scrolls it; the page's own scroll is not one) is no target there. Self-test case
  `#ts2-hidden` under `#ts2-foot`; before, it was found.
- *Diagnosis' Details test*: above.

**The walks on the fix tree, one run each** (`logs/lines-fixB1.json`, `logs/lines-fixB2.json`,
`logs/lines-fixC.json`, `logs/lines-fixD.json`; `tools/cmpfix.py` against the merged head): the layout walk at first
use 76 lines (the merged head's 83), empty 144 (149), configured 78 (83), read-only 33 (36). Added: Test's "↻" at 1280
× 640 at first use (WALK-POINTER-1); Diagnosis' "Details ›" at 1280 × 720 is now named against the notice's link it
also meets (it was named against the Explanations label). Gone: 21 `target-size` lines, every one a target under its
region's edge (`target-size` fix): Test's "Register when the run ends" (first use), Diagnosis' Explanations label at
1280 × 640 (every state) and 720 (first use), Settings' "What each allocator does ▼" at 1280 × 640, "About torch.compile ▼" at 1366 ×
768 and the torch.compile checkbox at 1550 × 830 (first use, empty, configured; the two disclosures read-only). So T4's
Diagnosis Explanations and Settings torch.compile parts, as LR1 listed them at these stops, were this misjudgement;
Diagnosis' "Details ›" meeting the notice's link stays (T4, LR4). Every other line is the merged head's: DR-3 and DR-4
add none. The shared UI walk passes, as at the merged head.

**The design review's re-capture on the fix tree** (`redesign/after/`, `tools/dr2/`): the research tabs at 1850 and
1550 draw both separators; at 320 the row wraps ("Test" starts the second line) and draws none. Key-value lists at
320: the Models export aside, Import package…'s lists, Training's Continue facts, Settings' lists, Diagnosis' Load
drawer and Test's fields all stacked; at 1850 and 1550 none (the first-use and Models worlds were captured at 26em,
before the threshold was lowered, and are judged at 22em by their lists' widths).

**Not run, limits.** Firefox; a screen reader (A11Y-1). On the fix tree: the Datasets states, build, controls and
Sources' walks, the package states and Diagnosis' short-window walks (DR-4 changes only lists narrower than 330 px;
the layout walks above cover the Datasets page at their sizes); the acceptance-sizes and read-only shared walks (the
shared UI walk ran, above). The `target-size` fix can only remove lines; the other walks' `target-size` lines (the
Datasets and package states) were not re-run on it. The gate's `sliver` rule is unchanged (LR2d-GATE-1, a question at
checkpoint A).

## The recheck of the integration (`wt/lr`, 2026-12-08)

*The independent recheck of the integration at `6d718b9`: two P1 (RC-TS-1, RC-LEAK-1), two P2 (RC-LEAK-2, RC-CPA-1)
and three P3 (RC-DR4-1, RC-DR3-1, RC-GATE-2). Each verified first, then fixed at its root with a regression that fails
without the fix, or recorded under a named step. Chromium only, each verdict from one completed run; the evidence is
the scratchpad's `evidence/integrate2/` (`rcfix/`, `logs/rcfix-*`, `logs/*rcf*`, `PROGRESS-rcfix.md`). PLAN §6, §7's
LR2 note, LR3a, checkpoint A and LR4.*

| Finding | Verified | Outcome | Regression and runs |
|---|---|---|---|
| RC-TS-1 (P1) | reproduced: the recheck's probe (`recheck/ts/`), two 16 px targets 4 px apart under one region's fold, found before `a9da91b` and not at `6d718b9` (relations are read once, at a stop's top state) | **fixed** (`1298b6d`): the walk's `target-size` keeps a scrolled-out target and measures a pair where both are drawn, or where the same nearest box that scrolls or clips moves both; a pair across a region's edge is not measured | self-test `#ts2-fold-a` and `#ts2-fold-b` found, failing with `a9da91b`'s rule (`logs/rcfvar-rcf-self.log`), `#ts2-hidden` against `#ts2-foot` still not; the probe on the fix (`rcfix/ts/result.txt`): both of its pairs found, its cross-region lines not; the four layout walks give the fix tree's lines exactly, first use 76, empty 144, configured 78, read-only 33 (`logs/lines-rcfix-a.json`, `lines-rcfix-b.json` against `lines-fixC`, `-fixD`, `-fixB2`, a Gradio `#html-…` id aside), so the 21 lines `a9da91b` removed were all across a region's edge; the shared UI walk passes |
| RC-LEAK-1 (P1) | reproduced (`recheck/nb-probe-leaks.txt`; the regression at `6d718b9`: the page said torch's whole text, its link included) | **fixed** (`f34edca`): `cohort_registry._read_checkpoint_record` says `refusal_line`'s words, torch's text logged once | `test_evaluation_import.py::test_a_checkpoint_torch_cannot_read_is_refused_in_our_words_and_logged` fails at `6d718b9` (`logs/rcfix-leak1-variant.log`); the import, KG edge set and import CLI files, 122 passed (`logs/rcfix-leak1-fix.log`) |
| RC-LEAK-2 (P2) | reproduced (the probe; the regression with the record read as it was: the traceback's frames, device, address and path in the message) | **fixed** (`6d83e96`): the record view reads a record's message by the tail's one rule (`training_manager.stored_output`), `build_reason`'s legacy branch gone | `test_job_records.py::test_a_record_an_older_service_kept_with_a_traceback_is_read_by_the_tail_rule` fails with the record read raw (`logs/rcfix-leak2-variant.log`); the related files 384 passed, the three failures their known browser lines (Sources' view 6, Datasets' build 4, controls 4 `adjacency`, the Datasets dimmed list, LR4), `test_job_slots.py` 24 passed (`logs/rcfix-leak2-fix*.log`) |
| RC-CPA-1 (P2) | confirmed, (a) to (d) | **docs**: checkpoint A's question 2 reworded with both readings and what each means; question 8, H01's look; question 9, DR-2 as a known defect at a standard condition with its LR4 timing; DR-4's read-only pair and A11Y-1's screen reader in checkpoint A's material; the LR2G-A11Y-1 line above corrected | none (documents) |
| RC-DR4-1 (P3) | confirmed from the recheck's capture (`recheck/kvcap/`): read-only Settings › Data locations at 1280 × 720, 668 px to 277 px, stacked; Import package…'s inline Details at 320, 90 to 254 px | **recorded** (PLAN, LR2's note): the container also sizes a list by its content; both read as well or better; the read-only pair goes to checkpoint A's screenshots. The regression keeps its synthetic boxes: the real export aside and Import package… at 320 are held by the layout walks' gate | none |
| RC-DR3-1 (P3) | reproduced: the header test at `1298b6d` reads the second line at 320 starting 20 px in (`[0, 20]`, `logs/rcfix-dr3-rcf-dr3v.log`) | **fixed** (`055de2b`): a wrapped line led by a group's first tab has its tabs drawn moved back by the gap (`data-shep-tab-pull`, a transform: no layout changes); the leading gap stays, so the row wraps where a group starts. `22e8985` had made the gap the earlier group's trailing margin, which its after shot showed splitting the Training group at 320 ("Datasets Training" / "Fine-tune Test Models"); replaced | the header test, the static tab-group test and the 320 reflow test pass (`logs/rcfix-dr3-pull.log`); shots `rcfix/dr3after/header_firstuse_320x568.png` (against `redesign/after/` of the integration) and `_1850x960.png` (unchanged) |
| RC-GATE-2 (P3) | confirmed: no LR1 rule reads a control drawn in a state where it must be hidden (LR2f's L2 variant: Training's "Stop training / Keep training" at first use); S-A's row said "a control between" | **recorded** as an open gate item under LR3a (a state-to-visibility check on the pilot's known hidden controls, by the browser's own hit test; LR4 for the other pages); S-A's row aligned with its line | none |

**Found while fixing, recorded (older than LR, D7):** Datasets › Evaluation data import's refusals name server paths,
a KG edge set's checkpoint by its whole path and a source the intake directory does not list with the directory's
path. `redact_server` over the whole refusal was tried and dropped: a source name echoed cut (`'…...`) has no closing
quote, so the scan took the rest of the sentence (`test_only_a_listed_case_file_and_a_listed_checkpoint_are_read`
failed on it). With the Datasets views' move (LR4; PLAN §6's recheck note).

**Deviation.** One non-browser run of RC-LEAK-2's related files (`-n 2`) also ran those files' three browser tests
outside the slot lock; their lines were the known ones above.

**Not run, limits.** Firefox; a screen reader (A11Y-1); real browser zoom; GB10. On the pair rule: the Datasets
states, package states, build, controls and Sources' walks (at the merged head they ran with the rule that measured
every drawn pair, so the pair rule can only take cross-region lines from them).

## LR2j: the scroll cue without a reserved band, and the LR tests as relations (`wt/lr2j`, 2026-12-08)

*The owner's second supplement (LR-S2, PLAN §2) on `wt/lr2j` from `df0c96d`: LR2j (its §3: a fade, no chevron, no row
reserved for a cue) and its test rule applied to the LR programme's own tests outside the header (the header and LR2i
are lane N's). Chromium only; each verdict from one completed run; the evidence is the scratchpad's `evidence/lr2j/`
(`logs/`, `shots/`, `PROGRESS.md`).*

**What the band was, measured at `df0c96d`** (first use, the walk's stood-in footer; `logs/probe/before_*.json`). No code
made a cut larger for the chevron: the band was the room a content rule's cut gives up at a region's top state, and
H01's chevron was drawn in it where that room held 14 px.

| Page, window | Region (height at its top) | Cut | What the cut keeps whole | Chevron |
|---|---|---|---|---|
| Diagnosis, 1280 × 640 | `#shep-dx-fields` (179 px; 200 scrolled) | 21 px | the lone title "Patient ID (optional)" | drawn |
| Diagnosis, 1280 × 720 | `#shep-dx-fields` (277 px) | 3 px | a line shown by less than half | none |
| Settings, 1280 × 640 | Runtime settings (194 px), DR-9's case | none | (its edge in its text: the fade) | none |
| Settings, 1280 × 720 | Runtime settings (233 px; 274 scrolled) | 41 px | the lone title "Memory allocator" | drawn |
| Settings, 1550 × 830 | Data locations (605 px) | 14 px | "Advanced: source ›" with its box | drawn |
| Test, 1280 × 720 | its Run region | 5 px | a box in the gap | none |

So what changes on screen is the chevron and the layers it set on the region's box; the room a content rule takes
stays where that rule needs it, under the region's own edge cue, and comes back as soon as the region scrolls. Whether
that room should go too (the lone-title rule is the owner's D4 of 2026-11-24, which LR-S2 does not withdraw) is the
owner's to judge from the screenshots at checkpoint A.

**Found by the new focus relation, fixed at the same root.** Under the browser's 32 px text a control the focus
brings into a region sat under the fade: the shared room under what a region brings into view was a fixed 32 px, the
fade reaches over one and a half of the region's lines (45 px each there). Measured with the real Tab
(`logs/focus3/before_settings_text200.json`): Data locations' Check and Save 11 px under the fade at 2560 × 1440, its
folder box's first line 1.5 px. At 1 × no focused control was under the cue, before or after (`logs/focus/`); at
1280 × 720 under 200 % text every page stacks (no region of its own) but Diagnosis, whose 8 px region is DR-2's
(question 9, not this lane). `--shep-caret-room` is now in the body size (PLAN §7, LR2j).

**Regressions** (each fails at `df0c96d`, `logs/regress_at_df0c96d.txt`, and passes after):

| Test | At `df0c96d` |
|---|---|
| `test_a_regions_cue_is_its_own_edge_and_its_cut_is_given_back_as_it_scrolls` (stand-in) | the chevron's layers on the box `cu-big`'s room lies in, ink in that room |
| `test_the_scroll_cue_lives_on_the_region_and_its_scrollbar_is_never_hidden` (style sheet) | `--shep-caret-room: 32px` alone (the chevron was painted into the host's inline style, which no sheet rule shows; corrected by the review, Q-DOC-2) |
| `test_real_regions_keep_their_cue_on_their_edge_and_give_a_cut_back_as_they_scroll` (real app, 1280 × 720 and 1280 × 640) | the chevron's layers on Diagnosis' fields' box (the controlled case) |
| `test_a_control_the_focus_brings_into_a_region_is_never_under_its_cue_at_the_doubled_text` (real app, `text-200`, 2560 × 1440) | Check, Save and the folder box under the fade |

The stand-in's 32 px text part holds at `df0c96d` too (its rows end in the edge cue there; run once with the chevron
gone and the old room, `cu-text` passed); the real-app test is the one that reproduces the focus under the fade.

**The screens** (`shots/`, 96 PNGs; before at `df0c96d`, after at the work; first use, the walk's stood-in footer with
one issue and with four; `README.txt` says how they were taken): Diagnosis and Settings at 1850 × 960, 1550 × 830,
1280 × 720, 1280 × 640, 640 × 360 and 320 × 568, Training at 1280 × 720 and 1280 × 640, Fine-tune at 1280 × 640,
Settings at 2560 × 1440 under the doubled text; each region that scrolls at its top, middle and foot. The same runs
read every region's geometry: identical before and after at every window (the cuts 21, 3, 41 and 14 px as above, the
doubled text's Runtime settings 15 px; with four issues Diagnosis' fields 29 px and Data locations 4 px). What
changes on screen is the chevron alone, and with it nothing moves. Not captured: long names and Chinese (the cue does
not read a region's words; the shared walks hold them), 320 × 180 and the 200 % page zoom (below the display floor,
drawn as at it). Headless Chromium draws no classic scrollbar, so the shots cannot show the one the shared style
leaves on.

**The runs** (each test once; the machine shared with lane N at a load of about 7 on 4 CPUs, so the shell file ran in
parts capped at 28 minutes, `logs/chain-shellA.log`): of `test_webui_shell.py`'s 183 tests on the work, 157 passed (46 +
22 + 46 + 7 + 2 + 34 in six runs: every cue, cut and focus test among them, the four regressions, H01's give-back kept
in the stand-in, the Diagnosis sweep and the options title); the first-use and empty layout walks failed with 76 and 144
lines, the counts the recheck's fix tree recorded at `1298b6d` for the same walks (the scratchpad's
`evidence/integrate2/logs/lines-rcfix-a.json`: the base's known lines; counted, not compared line by line); the 24 long
walks left by the caps are run after this commit (part 3's paragraph below). `test_webui_button_contrast.py`'s cue test
3 passed; ruff on every changed file: no finding the base lacks.

**The LR tests as relations** (LR-S2's test rule: a test states the relation it protects, never a count of lines, an
arrangement direction or a symbol's presence; part 3 of this lane). The scope: the tests the LR programme added or
changed since `8d8b9cb` (`git log 8d8b9cb..df0c96d -- tests/`: 283 tests, `logs/lr_tests.txt`), outside the header
(lane N's, LR2i). Each pin found is rewritten into the relation it protects, and each rewritten test was run once on
its old defect put back in a tree carrying this lane's work, the file put back after (`logs/variants.log`): each fails
there, and each passes on the work (`logs/part3-after.log`).

| Test | The pin | The relation now | Its defect put back |
|---|---|---|---|
| `test_webui_shell.py::test_a_key_value_lists_values_keep_their_room_and_stay_with_their_keys` (DR-4; was `…_too_narrow_for_a_key_beside_its_value_draws_each_key_above_it`) | each key above its value under 330 px, beside it at 720 px: an arrangement direction | each value keeps at least its key's width, lies inside its list, and stays with its key (on its line to its right, or under it on the list's edge), each row under the one before; beside or above is the layout's own choice | the list's container rule taken out: fails, "a value squeezed narrower than its key" (the package panel's 10em key, 150 px, its value 124 px at 288 px) |
| `test_webui_shell.py::test_diagnosis_fields_never_end_at_a_title_over_its_moved_box_as_their_room_changes` (UI-SW-ER2) | the stood-in warning on exactly one line, then two | the warning's second step draws a taller footer than its first (heights); the sweep's relations unchanged | `cutOf` as at `c78b9fd` (the title rule, one box move, never asked again): fails, the region ends at "Patient ID (optional)" with its control under the edge. A narrower variant (return after the box move alone) passes: LR2d's unit rule holds the case too |
| `test_webui_model_list.py::test_back_to_the_list_keeps_its_words_on_one_line_in_a_stacked_drawer` (V-23; the name kept, `UI_LEDGER.md` cites it) | the button on exactly one line | its words wrap only where no line of the title can hold them (its one-line width against the title's room), whole and inside the title | the button squeezed beside the name (60 px): fails, three lines for a 116 px phrase in a 1214 px title |
| `test_webui_notify.py::test_in_a_browser_an_unexpected_exception_shows_no_text_of_its_own` (LR2b) | a literal "✕" | the line leads with the shared mark of an error, `renderers.STATUS_MARKS["error"]` | the unexpected error drawn as a warning: fails, "▲" leads the line |
| `test_runtime_status.py::test_the_footer_keeps_what_limits_the_reader_and_summarises_the_rest` (LR2e) | a literal "▲" | each line leads with the shared mark of a condition to watch, `STATUS_MARKS["warn"]` | the limiting line drawn with an error's mark: fails, "✕" leads it (counts 1, 2 and 4) |
| `test_diagnosis_panel.py::test_a_short_window_folds_the_cards_identity_and_keeps_every_input_usable` (OPS-FIX-N1; changed by LR in `1125efe`) | the folded card's run on exactly one line | that count reported for visual review (`visual_review("shape-pin", …)`), never failed; the fold's relations unchanged (folded exactly where the whole card leaves the fields under their floor, every input the topmost at its centre, every action in view) | the card never folding: fails, the fields 179 px under their 304 px floor at 1280 × 720 |

Also rewritten, in LR2j's commit: the real-app cue test steps the stood-in footer by its height, never its count of
lines. Reviewed and kept, being relations already or no pin of a look: LR1c's visual-review conversions (the model
list, Data locations), "a group and the words beside a control give way whole", the walk and review machinery's own
self-tests (a "▲" there is a fixture's words read back), Diagnosis' walks' `footer >= 2` (a precondition: the
scenario's two warning lines are drawn), the footer's count of issue lines (one per limiting issue and one summary:
content, not wrapping) and the job logs' lines (content). Left to LR3a by the plan: R-38's run bar `oneLine` in
`test_one_layout_decision_at_every_size_and_back`. Not in scope: glyph markup in renderer unit tests older than the LR
programme. `UI_LEDGER.md`'s OWN-SW10 row stays the record of H01 as built; this lane writes the LR documents only.

**The long walks, after LR2j's commit** (`392731b`'s product; the 24 tests of `test_webui_shell.py` its runs left by the
time caps, `logs/chain-shellA.log`): the acceptance sizes with twenty long-named results, the fingerprint walk on a
screen, the group and the words beside a control under the standard conditions and the header and tab groups at first
use passed; Datasets' zero state for an operator passed. Failed, every line the base's: the configured and read-only
layout walks (78 and 33 lines, line for line the recheck fix tree's, `logs/lines-long1.json` against
`logs/lines-base-rcfix.json`) and 16 of Datasets' 17 state walks (every line an `adjacency` line of the Datasets roots
LR4 holds, line for line the integration's record, `logs/lines-long2n.json` against the scratchpad's
`evidence/integrate2/logs/lines-sofar.json`). The fingerprint walk with twenty results, cut by the time cap in the
earlier runs under the shared machine's load, passed run alone at `0c50ab5` (26 min 32 s, `logs/last-d.log`). No line is
a `scroll-cue`, `edge-heading` or `sliver` finding.

## LR2j: the review's fixes (`wt/lr2j`, 2026-12-08)

*The independent review of lane Q (`d3a9968`): no P1; two P2s and seven P3s, each verified first. Evidence: the
scratchpad's `evidence/lr2j/fix/` (`logs/`, `shots/`, `README.txt`); the probe reads, at a region's top state, each
control and each line of a field's own words in its view that its fade reaches into (`tools/cover.cjs`, first use, the
walk's stood-in footer).*

**Q-COVER-1 (P2): the cue over controls and a field's words at a region's top, fixed at the shared root.** Verified at
`d3a9968` (`logs/cover-d3a9968/`); the edge cue is an inset shadow drawn under a region's content, so only the fade, a
mask over it, covers anything:

| Page, window | Region | Under the fade at `d3a9968` | After |
|---|---|---|---|
| Settings, 1850 × 960 | Data locations | "Advanced: source ›", 19 px into the 28 px fade | the edge cue, no cut; drawn whole |
| Settings, 1550 × 830 | Runtime settings | "What each allocator does", wholly in it (16 of 22 px shown) | under the edge; cut 26 px |
| Settings, 1550 × 830, 1280 × 720, 1280 × 640 | Display | Shown, Folded and Automatic, 15 px into it | the edge cue, no cut; drawn whole |
| Settings, 1280 × 720 | Data locations | "Advanced: source ›", wholly in it | the edge cue, no cut; drawn whole |
| Training, 1280 × 720 | Parameters | the Model disclosure (14 of 22 px shown) | under the edge; cut 18 px |
| Training, 1280 × 640 (pilot 1) | Parameters | the Device note, its remedy "Choose cpu." faded almost out | the note's refusal line whole, "Choose cpu." under the edge; cut 12 px |
| Fine-tune, 1280 × 720 | the form | Reset to reference (18 of 29 px shown) | under the edge; cut 19 px |
| Fine-tune, 1280 × 640 | the form | Epochs' and Seed's values, Graph backbone's choices | the row under the edge with its labels; cut 55 px |
| Test, 1280 × 640 | Run | the R10 evidence help, 10 px into it | the edge cue, no cut; its last line of words, shown by more than half, cut by the edge |

After (`logs/cover-fix2/`), no region at its top draws a fade over a control or a field's words at these windows;
Runtime settings at 1280 × 640 (DR-9's case) keeps its fade over its reading text, and the cuts the review measured
(21, 3, 41, 14 and 5 px) are unchanged. The root: `fadeAt` drew the fade wherever the edge fell in text, whatever lay
in its reach. `shell.py` now refuses it there at a region's top state (`covered`: a control in the region's view
reaching into the fade, or a line of a field's label, its note or the words tied to a control), the region drawing
the edge cue; the cut (`cutOf`) then sends any control or line of a field's words its edge cuts under it whole, at
each step (`sliverTop`'s `every`), so none is left cut over the edge cue. A first form of the fix sent every line the
edge cut under it, and left Data locations at 1850 × 960 ending on "Advanced: source ›" cut in two (the line beside
it went under, the summary stayed): a line of reading text shown by half or more stays, as over the edge cue anywhere.
Scrolled, content passes the edge under the fade as before (the cut is the top state's only); the focus is kept clear
by the caret room. Shots, before at `d3a9968` and after (`shots/`): Settings at 1850 × 960, 1550 × 830, 1280 × 720,
1280 × 640 and 320 × 568, Training at 1280 × 720, 1280 × 640 and 320 × 568, Fine-tune at 1280 × 720 and 1280 × 640,
Test and Diagnosis at 1280 × 640.

**Q-BAND-1 (P2): documents.** Verified: PLAN §2's reconciliation (A) and question 6's and 8's notes said the band
was retired; the chevron and the least band kept for it are, the room a content cut gives up at the top state is not
(D4's lone title and LR2d's rules, and now the fade's refusal). Corrected in place, and put to the owner as checkpoint
A's question 10 with the windows where the room shows, no code change until decided.

**P3s.** Q-DOC-1: the caret room at 32 px text is 71.5 px (`--shep-space-1` is a fixed 4 px), 4 px over the fade's
67.5 px reach (PLAN). Q-DOC-2: the style-sheet test fails at `df0c96d` on `--shep-caret-room: 32px` alone (the table
above and its docstring). Q-TEST-1: the real-app cue test focuses a text area again, judged by its first line.
Q-TEST-2: the tests read the cue's reach from the page (the fade's length the pass set, or the mask the browser draws;
the edge cue's computed inset shadow), not 16 and 28; one source for `fadeAt`'s reach and `--shep-caret-room` is not
built (a token the script would read), the focus tests at 1x and 2x text checking the outcome. Q-TEST-3: the new
real-app test asserts some region still fades over its reading text, so a band reserved on every region fails it.
Q-DOC-3 is left to the integration, to keep the merge clean: `UI_LEDGER.md`'s OWN-SW10/H01 row still describes H01's
chevron as built and names its retired tests; it wants a dated line "superseded by LR2j (LR-S2 §3)" naming
`test_a_regions_cue_is_its_own_edge_and_its_cut_is_given_back_as_it_scrolls`,
`test_the_scroll_cue_lives_on_the_region_and_its_scrollbar_is_never_hidden` and
`test_real_regions_keep_their_cue_on_their_edge_and_give_a_cut_back_as_they_scroll`.

**The runs** (each once; `logs/`). At a git archive of `d3a9968` with this fix's test file, the two new regressions
fail on their defect (`regress-base.log`): the stand-in on `cu-ctl`'s Reset under the fade, the real app on eleven
regions (the table's rows). On the fix (`after-cue.log`): 15 passed, the two regressions, the stand-in's every other
act, the real-app cue and doubled-text focus tests, the style-sheet test, Diagnosis' fields sweep (UI-SW-ER2) and
options title, the lone-title stand-in, the scroll-cue rules, the box focused under a foot, LR2d's sliver and unit
walk, the focus walk's cue reader and the walk-independence file. The pages whose cut moved (`after-pages.log`): 7
passed, Fine-tune's main flow (Tasks in view at the owner's windows and the floor), Settings' Display choice and its
giving way under Runtime settings, and Data locations' rows. ruff: no finding the base lacks.

**The layout walks on the fix (Q-PROOF-1)**, with `-vv`, compared line by line with the recheck fix tree's record
(the scratchpad's `evidence/integrate2/logs/lines-rcfix-a.json`, generated ids normalised; `logs/compare-walk-*.txt`):
the empty walk's 144 lines are the record's, line for line, so its count-only comparison is closed. The first-use
walk gave the record's 76 and one more, "scroll-relation: #shep-dl-bd (down) does not move under PageDown with …
summary focused" at 1850 × 960. Read directly (`tools/pd.cjs`, `logs/pd/`): with that summary ("Details ›") focused,
PageDown takes Data locations to its end three times of three on the fix, as on `d3a9968`; the walk run once more
gave the record's 76 lines exactly (`logs/compare-walk-firstuse2.txt`). The line was the walk reading the region at
rest before the key's scroll began, on a machine shared with three other lanes, not the fix.
## The LR2i lane, compact navigation (`wt/lr2i`, 2026-12-08)

*LR-S2 §2 with the owner's reconciliation (B): the header's tabs wrap whole and keep the pages' navigation in
`gr.Tabs` at normal widths; where the header has no room for its full form the same `gr.Tabs` are presented
compactly, built in the shared shell and judged on the pilots' pages. Chromium only; each verdict from one completed
run; the evidence is the scratchpad's `evidence/lr2i/` (`README.txt`, `logs/`, `shots/before`, `shots/after`).
PLAN §7, "LR2i, compact navigation".*

**Reproduced at `df0c96d`** (`logs/probe-before.json`; Research › Training, the stood-in footer): the header's foot
at 1850 × 960, 1550 × 830 and 1280 × 640 at 84 px, one line each; at 640 × 360 at 167 px (the area switch wrapped,
the chips alone on a line, ⚙ Settings on a line of its own); at 320 × 568 and 320 × 180 at 361 px (the area switch
on two lines, the research tabs on two). At 320 × 180 the selected tab and the stage lay below the window's foot:
where the reader is was not in view.

**Gradio's own form, read first.** `gr.Tabs(overflow_behavior="menu")` in Gradio 6.30's built Tabs
(`templates/frontend/assets/Index-Bl9A3fpy2.js` and its SSR chunk): one "More tabs" button per `gr.Tabs` (two menus
for the two levels), named by `aria-label` only, no `aria-expanded`, no Esc, no group labels; a selected tab moved
into the menu is not named, only the button marked (`overflow-item-selected`). Not used.

**Built** (`src/webui/shell.py`, `src/webui/style.py`, `src/webui/components/chips.py`; no page code):

- *When:* the head script's layout pass decides from the full form's own widths as the browser draws them (the full
  rows stay laid out while hidden, at their own widths, so the measure is the same in either form and never flips):
  the brand, the area switch and ⚙ Settings no longer fit one line; or the research tabs with their groups' gaps no
  longer fit theirs; or, in a short window (`style.SHORT`), row 1 would need a second line even with the chips in
  their short words (since the review fix below: a chip's whole words, a job's details, never decide it). No ratio,
  breakpoint or window size decides it. The owner's windows and the display floor keep the full form in every chip
  state tried (the review fix below).
- *What:* one disclosure button (`#shep-cnav-btn`, `aria-expanded`, `aria-controls`) names the area and the page
  shown ("Research, Training"), with the stage's plain words beside it (its `aria-describedby`), and opens a list in
  the flow under the header (`nav` "Areas and pages", covering nothing): Diagnosis, the research stages as labels
  with their pages, ⚙ Settings (`shell.COMPACT_NAV`, from `LABELS`, `STAGES` and `TAB_GROUPS` alone); the page shown
  `aria-current="page"`. Esc closes it and gives the focus back to the control; the arrows, Home and End move
  between items; a click elsewhere or the focus leaving closes it.
- *One navigation:* an item works the same tab buttons a click would (`ShepShell.go`, the cross-links' path); no page
  state, request or event of its own.
- *The chips:* their mark and short words (`chips.Chip.short`; the whole words stay for a screen reader, the ⓘ one
  click away). A refusal's phrase stays beside its control on the page.
- *Reflow:* nothing of the page is remounted, so input, selections and job state stay; a focus on a full row that
  hides goes to the control, and back to the selected tab when the full form returns.

**Research's first opening, found and fixed at the shared root** (`ShepShell.go`, the path a notice's link and a
pick both take; `logs/dbg3.json` to `logs/dbg6.json`): Gradio draws the research tabs, then sends the page they show
its select and renders that page (`gradio_tab_select`), and a click on another page's tab before that render was
undone by it. Asked for Models from Diagnosis on a new page, the shell's path clicked the tab on the frame it was
drawn and landed on Training (2 of 2 at 0 frames; kept at 3 frames or more). `goTo` now clicks, on Research's first
opening only, once two location writers have been sent since (`sent`'s count: Research's select and the shown
page's) and a frame drawn after them, or a second after the tab was drawn should they not come: 3 of 3 kept, with
the requests the tabs' own clicks send (Research, Training as it mounts, Models).

**Measured after** (`logs/probe-after1.json`): 1850 × 960, 1550 × 830 and 1280 × 640 unchanged (84 px, the shell's
classes the same); 640 × 360 167 → 89 px; 320 × 568 361 → 167; 320 × 180 361 → 167, the control and the stage in
view.

**Tests, as relations** (never a line count, a direction or a symbol's presence):

| Test | At `df0c96d` | After |
|---|---|---|
| `test_webui_compact_nav.py` (new, 25): the list from the shell's mappings; the chips' short words; in a browser at 640 × 360, 320 × 568 and 320 × 180 (the owner's two windows for the switch counts): where the reader is named in view, no separator at a header line's ends, the groups apart, the header's controls inside and uncovered; the primary action reached with its refusal beside it; the control by the real Tab, Enter, Esc and the pointer; a pick counted in location requests and keeping what was entered; a window's change keeping page, input and focus; Research's first opening (below) | 16 failed, 9 passed (`logs/cn-base2-df0c96d.log`; at 320 × 180 the "where" relation itself, at 1550 × 830 the shell's own path landing on Training) | 25 passed (`logs/fix3.log`) |
| `test_no_header_element_covers_a_tab_at_any_width` (rewritten) | — | passes (`logs/shell-header-1.log`) |
| `test_the_tab_groups_and_a_notices_link_in_a_browser` (one relation restated) | — | passes (`logs/fix2.log`) |
| `test_webui_walk_independence.py` (the walk's marks and parts) | — | 3 passed (`logs/fix3.log`) |

**Pins rewritten, not renamed trade-offs.** `test_no_header_element_covers_a_tab_at_any_width` pinned the header
wrapped at 1280, the brand beside, the chips alone at 320, the tabs' and separators' line counts and a 19 px gap
(DR-3's tests). They are now relations: no header element covers a tab or the control; a drawn line's separators
stand between tabs only; a group's gap is wider than any gap inside it; the compact control is drawn where no tab
is. `test_the_tab_groups_and_a_notices_link_in_a_browser`'s "below the floor, as at the floor" (1024 × 640) holds
the row as at the floor or the compact control standing for it. What the pins held as a look goes to the owner's
screenshots.

**The shared walk** (`tests/fixtures/browser.py`): where the tabs are hidden, `open()` opens a page through the
control and its item, named as its tab is (`shell.LABELS`); `stageHint()` reads the stage beside the control; the
walk's parts list names the compact parts (`WALK_PARTS`), and it reads none of the layout pass's marks.

**Runs** (each once; the browser runs under the shared two-slot lock; logs in `evidence/lr2i/logs/`):

- the compact tests: 25 passed (`fix3.log`); at `df0c96d` 16 failed, 9 passed (`cn-base2-df0c96d.log`);
- `test_webui_shell.py`'s header tests: 3 failed, 24 passed (`shell-header-1.log`), each cause fixed (the stage
  mapping's source slice, the hidden tab rows shrinking as flex items, Research's first opening), then passed
  (`fix2.log`, `fix4-reflow.log`); after the `goTo` change, `test_the_tab_groups_and_a_notices_link_in_a_browser`
  passed (`notice-after-goto.log`);
- chips, walk independence, notices and the type scale: 2 failed, 123 passed (`related-1.log`; the walk read a mark
  of the shell's), the walk now picks an item by its name, and walk independence passed (`fix3.log`);
- the non-browser layer of every WebUI unit file with `test_diagnosis_card.py` and `test_training_page.py` (`-n 2`,
  Node off the path): 1 failed, 1218 passed, 272 skipped (`nonbrowser-3.log`). The failure was this lane's: the
  shell's own test pages (`_page_shell_js`) left the new `__NAV__` unfilled, so there the head script stopped at
  the compact navigation's line; filled as `SHELL_HEAD` fills it, the placeholder test and the five browser tests on
  those pages pass (`testpages-nav.log`);
- Fine-tune at first use (`hint-order` at 1850 × 960), Models' grey views (`help-on-page`) and the Datasets build
  (`adjacency`) fail with the same lines at `df0c96d` (`pages-base-df0c96d.log`) and after (`fix4-pages.log`):
  findings older than this lane (Models' H1 and the Datasets bar's A7 and A8 above; Fine-tune's Start and its hint
  with the Checkpoint field between them), not this lane's.
- *Deviation:* two runs meant as the non-browser layer (`nonbrowser-1.log`, `nonbrowser-2.log`) ran browser tests
  outside the slot lock (Node stayed on the path); both were stopped and are no verdict.

**For the owner (checkpoint A):** the brand kept visible in the compact form (a line of its own at 320); in a short
window a chip naming a long GPU holder, or a job stopping, takes D10's second line at the display floor while it
lasts, as at `df0c96d`, the tabs kept (before the review fix those states turned the header compact up to about
1450 CSS px); side by
side and compact (Diagnosis under 200 % text at 1280 × 720), the open list pushes the page's regions down while it
is open. Screenshots before and after (`shots/before`, `shots/after`): 1850 × 960, 1550 × 830, 1280 × 640,
640 × 360, 320 × 568 and 1280 × 720 at 200 % text; the list closed and open; Training at first use, Models detail,
Datasets › Import package… and Diagnosis.

**Not run, limits.** Firefox; a screen reader (the control's name, `aria-expanded` and the list's `aria-current` are
read from the DOM, not heard); real browser zoom; GB10.

### The LR2i review's findings, fixed (2026-12-08, `e4e368f`, `ee861cc` on `wt/lr2i`)

*The independent review of `df0c96d..08c5a33` found no P1, three P2s and eight P3s. Each was checked first; the
evidence is the scratchpad's `evidence/lr2i/fix/` (`logs/`, `tools/`, `shots/after-fix` under `evidence/lr2i/shots`)
and the review's own `evidence/lr2i/review/`. Chromium only; each verdict from one completed run.*

- **N-LIST-1 (P2), the list opened out of view at 320 × 180.** Confirmed (the review's `p2_head.json`: the list's top
  at 167 of 180 px, no item in view). Opening the list now brings as much of it as the window holds into view from
  its top, the page shown's item with it; where that item is in view already nothing moves (640 × 360, 320 × 568).
  Closing it with the focus given back (Esc, a pick) brings the control into view, so the focus is never left off
  screen. Relation: the page shown's item in view and uncovered after the pointer opens the list at the top state.
- **N-ESC-1 (P2), Esc from an item untested.** Confirmed. The test now puts the focus on an item with the arrow first,
  then Esc: the focus on the control, the list closed, the control in view. At `08c5a33` the 320 × 180 case already
  failed it (the arrow had scrolled the control away and Esc gave it the focus off screen).
- **N-TRIGGER-1 (P2), a chip's words turned the navigation over.** Confirmed by its root (`fix/logs/terms_app_*.json`:
  with operator controls on and a training job stopping, the full row 1 needs 1280.3 px at a 1280 px window). In a
  short window the compact form is now decided on the chips' short words (the state without its details); a chip's
  whole words never decide it, and where only they overflow, the full form takes D10's second line, as at `df0c96d`.
  A stopping job's short words now name the stop ("GPU job: stopping", the job in its whole words), so they keep the
  running job's width. Measured (`fix/logs/hdr_fix_*.json`, the review's own probe): at 1850 × 960, 1550 × 830,
  1440 × 800, 1366 × 768, 1280 × 800 and 1280 × 640 the header's form and foot are those of `df0c96d` in every chip
  state compared (default; a long GPU holder 133 px wrapped at 1440 × 800 and under, as then; read-only with a job
  stopping 133 px at 1280; operator with a job running 84 px). Width sweeps 1500 → 600 → 1500 at 800 tall: compact at
  1000 px and under with the default chips, 950 with a long holder, 1050 with a job stopping (`08c5a33`: up to 1440 to
  1450 with a long holder). Relation: at the display floor in a short window, the chips drawn as the server draws
  them for a long holder and for a job stopping leave the header's switching parts as the page's own chips drew them.
  *For the owner:* pressing Stop at 1280 × 640 with operator controls on now adds D10's second line for the seconds of
  the stop (84 → 133 px), as it did at `df0c96d`; the tabs stay.
- **N-HYST-1 (P3), the form depended on the path to a width.** Root found (`fix/logs/terms_app_default.json`): in the
  compact form the chips' whole words were read from their clipped one-pixel box, whose scroll width came out 9 to
  10 px wider per chip than the same words drawn, so `need` was about 18 px larger there. Each words' box is now laid
  out on one line for the measure alone, the same in either form (the wider of that and the box as drawn, so a box
  given a width counts as drawn). The sweeps above found no width where the form differs going down and going up,
  and no flip while settled.
- **N-RACE-1 (P3), the first of two choices won.** Reproduced: at `08c5a33`, Models asked by the shell's own path and
  then Test asked the moment the research tabs were drawn landed on Models with 4 location requests. Each `goTo` is
  now a choice of its own (the reader's own tab click is one too); one still waiting when a later one is made stops,
  and the later one waits for the same opening. Relation: Test shown, with the 3 requests the tabs' own clicks send.
- **N-A11Y-1 (P3), the control's name.** Fixed: "Areas and pages: Research, Training" (the list's name, never drawn,
  before its words, `aria-labelledby`); relation: one button by that exact name. Left: the chips' ⓘ come before the
  control in the Tab order in the compact form (the inherited DOM order); moving `#shep-cnav` before the chips moves
  the shared header's DOM for every page and is left to the integration, with a screen reader run.
- **N-DOC-1 (P3), "a pick is the tab's one select".** Reworded in the shell's docstring, the skill's §3 and the PLAN
  bullet: a pick sends exactly what the same tab clicks send for its path (one select within the area shown;
  Research's select, then the page's, across the areas).
- **N-TEST-1 (P3), the header test had loosened.** It now asks for all three area switches drawn and uncovered, or the
  compact control, and for each drawn group separator inside its gap with at least a group's own gap clear on each
  side. Running it found the measure's first form (`e4e368f`) counting the test's stood-in GPU chip short (a words'
  box given a width): fixed in `ee861cc` (above).
- **N-EVID-1 (P3), the evidence's navopen and header shots.** The capture tool (`evidence/lr2i/tools/cap.py`) now
  opens the list at the top state, and takes the header crop with the list closed and the control's bar in it;
  recaptured at `ee861cc` into `shots/after-fix/` (Training at first use with its header and footer crops, Diagnosis,
  Models detail and Datasets › Import package… at the five windows and 1280 × 720 under 200 % text, the list open at
  640 × 360, 320 × 568 and 200 % text; 48 files), with the shell's test page's list opened at 320 × 180
  (`compactpage_list_open_320x180.png`: Research's stages and Training, the page shown, in view).
- **N-DOC-2 (P3), checkpoint A's question 7 (DR-10).** It still describes the header before LR2i (350 of 568 px at
  320 × 568; 167 px after LR2i). The list is shared with the other lane, so it is left for the merge: mark question 7
  as answered by LR2i and add LR2i's questions (PLAN §7's LR2i bullet, "For the owner").
- **N-DESIGN-1 (P3), for the owner's screenshots:** (a) in the open list "Datasets" and "Training, Fine-tune" are set
  apart by 8 px only; (b) the compact D8 chip reads "Read-only", its cause behind ⓘ (the refusal's phrase stays beside
  Start); (c) at 640 × 360 the D8 why-bubble opened from the page's "Operator controls only" opens upward over the
  compact control until the pointer leaves: the help bubble's placement (`help.py`), a separate item, not changed here.

**Runs** (`evidence/lr2i/fix/logs/`): `test_webui_compact_nav.py` 28 passed (`cn-after1.log`, again after `ee861cc`
`cn-after2.log`); the same tests at `08c5a33`: 6 failed, 22 passed (`cn-base-08c5a33.log`: the control's name at
640 × 360 and 320 × 568, the list and Esc's focus out of view at 320 × 180, the two choices, both chip states); broken
variants of the fix: Esc giving no focus back fails the control test in all three windows (`variant_vesc.log`), no
list scroll fails it at 320 × 180 (`variant_vscroll.log`); the shell's header tests 6 passed and the cover test failed
at 1280 (`shell-header.log`), then passed (`shell-header-3.log`); the non-browser layer of `test_webui_chips.py` and
`test_webui_shell.py`: one pin failed (`window.innerHeight` read once more; the check now uses `viewBottom`) and then
passed (`nonbrowser-chips-shell.log`); the first-use header and tab groups walk (every page at the layout sizes, the compact list opened where the tabs
are hidden): passed (`walk-firstuse.log`); the review's probe of the opened list (`p2_fix.json`): at 320 × 180 four of
seven items fully in view with the page shown, at 320 × 568 and 640 × 360 all seven and no scroll, and Esc from an
item gives the focus to the control in all three.

## The LR3a pilot: first-run, unconfigured Training (`wt/lr3a`, 2026-12-08)

*2026-12-08, on `wt/lr3a` from `df0c96d` (`7536043`, `666bc31`, `969167b`). Chromium only, each verdict from one
completed run; the evidence folder is the scratchpad's `evidence/lr3a/` (`README.txt`, `PROGRESS.md`, `logs/`,
`shots/`). PLAN §7, LR3a's note.*

**The regressions, each failing at `df0c96d` and passing after** (the base run is a `git archive` of `df0c96d` with
the new test file):

| Test | At `df0c96d` | After |
|---|---|---|
| `test_at_first_use_training_holds_its_content_in_its_panels_narrow_short_and_enlarged` (first use at 320 × 568, 1280 × 640, zoom 200 % of 1280 × 720 and 1280 × 720 under the browser's doubled text; the gate's `page-sideways`, `in-view`, `clipped`, `narrow-box`, `overlap`) | 4 lines: the page scrolls sideways by 337 px at 320 × 568 and by 17 px at 640 × 360 (DR-5), Run name's box 9.8 px wide at both (`logs/dr5-before.log`) | passes |
| `test_the_drawer_says_the_check_is_optional_beside_a_normal_check_button` (DR-11) | fails: the prompt is a column beside Check checkpoint | passes: the check row's note, under its group |
| `test_the_common_settings_are_a_grid_of_number_fields_as_narrow_as_one` | fails: the page's own group grid | passes: `.shep-field-grid`, its floor the number field's or its label line's |
| `test_the_banners_lead_with_their_condition_by_the_shared_mark` | fails: the boxed banner markup | passes: the failure an error notice (✕, announced), the fallback a warning led by "This training will run slower.", the probe's words under Details |
| `test_a_refusal_is_said_in_the_notices_parts_its_ref_inline_and_nothing_folded` | fails: one span of the whole sentence | passes: the lead whole with "; Ref: UnpicklingError." inline, "Nothing was started." its consequence, no Details |

The before runs: `logs/dr5-before.log`, `logs/ref-inline-before.log`, `logs/dr11-before.log`.

**Added checks, no defect known at `df0c96d`:** RC-GATE-2's hit test
(`test_at_first_use_the_controls_its_state_hides_are_not_drawn_and_a_blur_sends_nothing`: at 1850 × 960 and
320 × 568 at first use, `elementFromPoint` finds none of Stop, Stop's pair, the drawer's start and Close, and finds
Start) with G2 on Training's Dataset select (Tab through it with nothing chosen: 0 joins of `_on_dataset`; a pick by
the pointer: 1). `test_webui_notify`'s pilots test has Training's assertion back: Start's Error toast says the page
shows what is known, and the run bar's notice still holds the error after Close.

**Found by the page's own browser tests and fixed before delivery:** `7536043` drew R-38's one-line form (a dataset
chosen, 1850 × 960) with the facts slot and the job's state a block's whole width (1784 px, the two groups' shared
bar notes), so Start and Continue… stood at x 2489, past the window (the run bar test's `configured` and
`long_name` cases). `666bc31` sizes each part of the one-line form by what it holds; both cases pass. The
after shots then showed Run name's label 8 px from the Dataset select, as near as to its own box (24 px at
`df0c96d`): the set group, a bar of its own, took a group's inner gap. `969167b` gives a group that is itself a bar
a bar's gaps (a shared rule, `style.py`); the run bar test now reads that proximity (label and ⓘ nearer their box
than the select before them), failing at `666bc31` in three cases (`logs/gap-before.log`) and passing after.

**Tests rewritten to relations** (the markup they pinned is gone; one browser proof dropped, below):
`test_webui.py`'s three banner tests, the refusal tests of `test_training_console_config.py` and
`test_webui_finetune_page.py`, the two stop notices of `test_training_console_resume.py` (read as text), the poll's
outputs (the job's marks added) in `test_training_page.py`; R-38's "one line at 1850 × 960" and "two lines
elsewhere" of the run bar test to visual review (PLAN's *Deleted*); the two window-default tests of a failed run's
tail and `test_webui_shell.py`'s check of the banner script's window gate deleted with that default (the tail is
under the notice's one Details, kept as the reader left it). One of those two deleted tests also proved, in the
browser, that the reader's open or closed choice of the tail survives a redraw of the same failed job and resets for
another (V-16); on Training only a markup check of the notice's `data-keep` replaces it (the review of pilot A,
DOC-V16).

**Related runs** (final code `969167b`): the related non-browser files (`-n 2`, Node hidden): 353 passed, 35
skipped; the 2 node-script tests (no browser) pass with Node (`logs/unit-step6.log`, `unit-fix1.log`). In the
slot, Training's 14 browser tests and `test_webui_notify`'s pilots test: the hidden-controls and pilots tests and the
popover tests pass (`logs/browser-a.log`), the fold and automatic-choice tests 16 of 16 (`browser-b.log`, at
`666bc31`; the later change is the run bar's nested gap), the run bar test's three cases and the narrow, short and
enlarged walk pass at `969167b` (`browser-c.log`). ruff: two new UP006/UP045 lines (`job_state`'s
`Tuple`/`Optional`, the module's own style); lint-imports: 5 kept. The shared lanes' `READY-shared` did not exist
by the end: verified on `df0c96d`, not merged with `wt/lr`.

**Deviation.** After the container restart, one non-browser run (`unit-step3`) found `/usr/local/bin/node` on a PATH
without `/opt/node22/bin` and ran Training's browser tests outside the slot; it was stopped at about 75 %, and the
later runs put stubs of `node` and `npm` first on PATH.

**Visual review, not a defect by the rules:** Device's hint ("No CUDA device here: …") wraps to two lines in the
Parameters panel at 1850 × 960 (one at `df0c96d`): the shared field grid's choice row; nothing hidden.

**Not run, limits.** Firefox; the shared walks (acceptance, layout, read-only, Datasets) are the integration's; the
failure and PyG notices are checked by unit tests, not shot (first use has neither).

**The review of pilot A, fixed (2026-12-08, on `f5b3757`; Chromium; the before runs on a `git archive` of
`f5b3757` with the new tests):**

| Finding | Regression | At `f5b3757` | After |
|---|---|---|---|
| RB-WRAP-1 (P2) | the run bar test's new relation: where the inputs, the gap and the actions' own width fit the bar's line, Start stands on Dataset's line | 3 of 3 cases fail at 1280 × 720: Start at y 198, Dataset at 109 (`logs/rbwrap-before.log`) | passes with the narrow, short and enlarged walk and the hidden-controls check (`review-browser-1.log`) |
| TOAST-FT-1 (P2) | `test_a_fine_tune_childs_change_is_no_notice_of_trainings` | a Fine-tune child's end read on Fine-tune gives Training's "finished" toast | none for the child; a base run's end still announced |
| RAW-STOP-1 (P2) | `test_a_stop_that_cannot_reach_the_process_says_so_in_words_its_type_the_ref` | "Not stopped: [Errno 13] Permission denied: '/srv/x'", kept as the job's error | the words with "Ref: PermissionError", no errno, path or message in the notice or the record |
| FAILED-NEXT-1, LAST-ERR-1 (P3) | cases in the failed notice's and the last error line's tests | "Read its output under Details" with no Details; "Training failed" as the last error | "Start again."; the tail's one exception line (`logs/review-unit-before.log`) |

After, on the fix (`dfb3aff`): the related non-browser files (`-n 2`, Node hidden) 408 passed, 35 skipped
(`review-unit-after.log`); the run bar test, the narrow, short and enlarged walk and the hidden-controls check, 5
passed (`review-browser-1.log`); ruff: no new finding in the changed files. **Merged with `wt/lr` at `6a9044b`**
(`READY-shared`; merge `7f9575b`, the findings' two appended sections both kept) and run once more there: the
non-browser files 408 passed, 35 skipped, the 2 node-script tests passing with Node (`merged-unit.log`,
`merged-node-scripts.log`); in the slot the run bar test, the walk and `test_webui_notify`'s pilots test 5 passed
(`merged-browser-1.log`), Training's fold and automatic-choice tests 21 passed (`merged-browser-2.log`); lint-imports
5 kept. The hidden-controls check failed once on the merge: it clicked Research's tab, which the compact navigation
(LR2i) hides at 320 × 568; it now works the tab with no pointer, as the compact list does, and passes
(`merged-browser-3.log`).

## LR3c: Datasets › Import package… (`wt/lr3c`, 2026-12-08)

*The pilot's defects, each reproduced at `df0c96d` with the narrowest check, fixed at the shared root or on the page,
and caught by a regression that fails at `df0c96d` (its tests copied onto a `git archive` of it) and passes after.
Chromium only, each verdict from one completed run; the evidence is the scratchpad's `evidence/lr3c/` (`PROGRESS.md`,
`logs/`, `walk-base/`, `walk-after/`, `shots/before`, `shots/after`). PLAN §7, LR3c's as-built note.*

| Defect at `df0c96d` | Fix | Regression: at `df0c96d` → after |
|---|---|---|
| The results box in the body's view and its state line under the edge, four-issue footer, 1280 × 720 (unticked and "cannot") | the line names the box by data (`data-for`); the shared cut keeps the unit | `test_the_results_box_says_what_it_does_beside_it_under_any_footer_in_a_browser`: fails → passes; its broken variants under two issues, 36c4f4d's order and TEST-VARIANT-1 (the tie taken off, LR3C-R1), each reported |
| The packages table at 320 CSS px: scrolled sideways, its row's name out of view (`sideways-scroll`, gate; LR1's walk at reflow-320 and the 320 test) | the table's own column floors deleted; it scrolls in the shared frame with its identity in view | `test_in_a_browser_the_package_forms_reflow_at_320_css_px`: fails → passes |
| A size parted from its unit at 320 ("18" / "MB" in the results box's counts; DR-6's "6.2" / "GB free"; To copy, Size, the boxes' info and a job's progress drawn the same plain way) | `bound_html` for every size the panel draws | the same test (its first run after the free space's fix still found "18 MB"); `test_the_free_space_and_a_next_steps_place_are_each_one_unit` and `test_size_follows_the_boxes_as_they_are`: fail → pass |
| A failure's lead ending "; Ref: UnpicklingError." | `reason_lead`; the Ref a row under Details | `test_a_failures_lead_says_its_plain_words_and_its_reference_only_under_details`: fails → passes |
| Use for training's error toast said "Check the job state…": no line declared | `progress_on(use_note)` | `test_on_the_pilots_a_toast_covers_no_chip_nor_the_control_in_use`: fails → passes |
| The box's state line not tied in the markup | `_tied` | `test_the_results_boxs_state_line_is_tied_to_the_box_in_every_case`: fails → passes |
| A9, A8: Import package dimmed beside "Choose a package first." and the bar's New workspace… and Import package… beside the data slot's line, nothing tied (LR3C-R2) | `marked_line(control=)`'s `data-for`, read by the shell's R-WHY script | `test_a_dimmed_package_control_names_the_need_line_beside_it`: fails untied → passes |
| At 320 CSS px the chosen package row lost its mark under the frame's pin (LR3C-R3) | the pinned first cell of a chosen row draws both (style.py) | the 320 test's chosen-row check: fails at `cae8354` → passes |

**LR1's walk on the pilot** (`pilot_conditions.py datasets`, import-many with its box ticked, nine conditions, 11
stops; `walk-base/` at `df0c96d`, `walk-after/` at the LR3c head): at `df0c96d` 4 gate lines, `sideways-scroll` at
reflow-320 (2: the packages table's row without its name scrolled sideways) and `chain-break` under 200 % text (2:
the Workspaces list's fingerprint cell, "… Copy" in a `td.shep-nowrap`); after, the second pair only, which is the
Workspaces list's (LR4). No `sliver` or cut line at the body's edge at either, under any footer of 0 to 4 issues.

**For the owner's look** (`shots/before`, `shots/after`, the same plan): at 1280 × 640 the packages table now
shows Size and its Holds cell wraps to four lines (at `df0c96d` Size was dropped and Holds took two); at 320 CSS px the
table scrolls sideways in its frame with each row's name pinned, the frame's fade the cue.

**Left** (the package walk, `test_in_a_browser_every_package_state_has_no_finding_and_shows_what_it_is`; 16 lines at
`df0c96d` and at `cae8354`, 8 after, each "Close between" a dimmed button and its words): A8 and A9's "nothing tied"
are fixed (above). A10 (read-only Cancel: Close between it and
its phrase) stays, and A9's need line, now tied, is read after Close (the footer is Go, Close, then the line): the
footers' reading order, with the footer classes on LR3c's Deleted list not done (they serve every Datasets footer and
Models' aside, which LR3b moves): one shared step with LR4, its deferral for Codex and the owner to accept at
checkpoint A, and question 1. S4 (the results checkbox block scrolling by 1 px) is not fixed; the box's tie rests on
it (PLAN §7, LR3c's note).
*(2026-12-08, at the integration on `wt/lr`: this section's "Left" (A10 and S4 open) is superseded by PLAN §7's
note on LR3c's finish (`wt/lrft`).)*

## LR3b, Models search and detail, Results and Compare (`wt/lr3b`, 2026-12-08)

*The Models pilot on `df0c96d` (LR2's shared roots, LR-S2). Chromium only; Plex unless named. Each defect reproduced at
the base first (the base code with the new tests: `evidence/lr3b/bv`, `logs/before_*`), fixed at the shared root or
the page, and held by one regression that fails before and passes after. The evidence is the scratchpad's
`evidence/lr3b/` (`PROGRESS.md`, `logs/`, `shots/`, `walk1/`).*

| Item | Reproduced at the base | Fix | Regression (fails before, passes after) |
|---|---|---|---|
| DR-1 (P1, the owner's D1) | a disease fine-tune chosen By family: "Test this model ›" at y 779 to 803 under a detail body ending at 689 (1550 × 830) | Family, Encoder and Relation to the paper into the detail's one "Details ›" | `test_test_this_model_is_in_view_with_a_fine_tune_chosen_by_family` (1550 × 830, 1850 × 960) |
| DR-7 | Compare's frame read as the "region" form, a second vertical region in the detail | the shared frame's "x" form; Compare's box, cue, bar, script and pinned column, the Results shade, `NOT_REGION`'s entry and the walk's words-cue exemption deleted | `test_a_scroll_cue_while_more_is_below_and_compares_sideways_bar_in_reach` (rewritten B72-C3 pin) |
| DR-13 | Clear 29 px tall in 14 px type beside 39 px, 15 px secondary buttons; at 320 it dropped alone under the box | the shared secondary button; a narrow group's field gives way to its box's floor first | `test_at_first_use_the_search_keeps_its_floor_and_order_moves_whole_in_a_browser` (adds 320 × 568 and Clear's form) |
| DR-6 | the Parent row's run words plain text ("2026-11-" / "28 10:15") | `whole_words`, `run_words_html`; the page and tree copies deleted | `test_the_parents_run_words_part_only_between_its_date_and_time`, `test_a_node_keeps_its_start_time_whole_…` |
| DR-12 | the empty list's place plain words | one `renderers.Unit` | `test_the_empty_folders_next_step_keeps_its_gui_place_one_unit` |
| §6 "Reloaded." | a green box kept in the page after the reload | a Success toast; the confirmation closes | `test_confirm_returns_the_phase_and_the_served_model_changed_token` |
| R6 (Compare's tokens) | a run id broke after its hyphens, a code after its separators | `renderers.name_pieces_html`, `token_html` | `test_compare_keeps_numbers_and_run_ids_whole_and_scrolls_inside_its_wrapper` |

| Order's segment labels cut (found by the after-shots, from DR-13's deletion of the page's no-shrink row; the group's own label "Order" was not covered, see RV-B1 below) | "New…" / "By fa…" at 1536 × 864 and 1550 × 830 | Order a `SEG_WHOLE` segment; in a bar group it keeps its labels' width, the group wrapping whole | the first-use test's `orderCut` (fails at `22d3522`) |
| The page 412 px wide at 320 CSS px (every Models state; `page-sideways` 92 px at M1_foot, reflow-320) | the base shots' document width 412 at 320 × 568 | the foot's Load and Export columns `minmax(0, max-content)`, their words wrapping | the first-use test's page width at 320 × 568 |

**The walk** (`tools/pilot_lr3b.py`, `walk1/stops.json`; 15 stops: M1_foot at the baseline 1850 × 960 and 1550 ×
830, reflow-320 and text-200; G2_parent 1550 × 830; T1_results at the baseline, DejaVu 1280 × 720 and zoom 200 %;
C1_compare at the baseline and DejaVu 1550 × 830; C1_compare at reflow-320 timed out choosing its results). Gate lines
left: `help-on-page` at every stop (H1, left); `page-sideways` and `floor` at M1_foot 320 (fixed above, after the
walk); `adjacency` at M1_foot text-200 (Load and "No usable GPU here" not seen together; the E.7 foot, left);
`sideways-scroll` in DejaVu only (X1, below). **C1**: not reproduced; no `scroll-cue` line at any Compare stop once its
box went. **X1**: in IBM Plex no row loses its name (T1_results 1850 × 960 and 1280 × 720, C1_compare); in DejaVu
Sans (T1_results 1280 × 720, C1_compare 1550 × 830) the probe (`shots/probe_x1`) shows a real loss, not the walk's
vertical reading: the frame (444 px) does not pin the identity cell, whose least width (232 px) is set by "Measured
on another server", the line SPEC I.12 item 13 keeps whole.

**EXEMPT-1, a trade-off for the owner.** Chosen form: Results' identity cell at its least width (`width: 1px` on
`td.shep-rs-name`), its name wrapping at its date, its time and its fingerprint, so that wherever the cell's widest
unbreakable line is under half the frame, the frame pins it and a row scrolled sideways keeps its name. With a result
measured on another server that widest line is "Measured on another server", which SPEC I.12 item 13 keeps on one
line: in IBM Plex the cell stays under half the frame at 1280 × 720 and is pinned (no `sideways-scroll` line); in
DejaVu Sans it is 232 of 444 px at 1280 × 720, just over half, so it is not pinned there and those rows lose their
names sideways (X1). The owner's choice: let that line wrap in the Results cell (the column is then pinned in DejaVu
too), or keep it whole and accept X1 in DejaVu at 1280 × 720. The other form considered, a cell capped under half the
frame, would cut that same line. Before and after: `shots/before/models_results_*.png`,
`shots/after3/models_results_*.png`; DejaVu: `shots/probe_x1/`.

**Shared changes** (generic, no page code): style.py, a `SEG_WHOLE` segment in a bar group keeps its labels'
width; a multiselect's chips break at spaces only; a narrow bar
group's text field gives way to its floor before its buttons leave the line; the search row's own `nowrap` rules
deleted (it is a bar group); a group with a bar label centred on its control; the table frame's comment. shell.py,
`NOT_REGION` loses Compare's bar. browser.py, the walk's words-cue exemption and its class deleted.

**Left, with the reason** (the owner's time priority; none named by the owner or P1): H1, Recorded results' note
drawn as its help (`help-on-page`); moving the E.7 foot onto the shared bar, A1 to A5 (models_page.py:2362-2396)
and the text-200 adjacency line; the export
aside's best-weights line and models_page.py:2426; T1 (Load's phrase meets an ⓘ) and N1 (Compare's chooser in
portrait); `test_every_models_package_state_has_no_layout_finding`, which now walks C1_compare, was not run here
(it fails at the base on H1). Not run: Firefox, real zoom, a screen reader, GB10.

**Review of pilot B (RV-B1 to RV-B6), 2026-12-08.** Each reproduced on `ae3cffa` first (`evidence/lr3b/logs/fix_diag.log`,
`fix_before_*`), fixed and held by a regression that fails before and passes after (`fix_after_browser.log`).

| Item | Reproduced | Fix | Regression |
|---|---|---|---|
| RV-B1 (P1) | 320 × 568: "Order" in a 15 px block, its words 37 px, the segmented control over "der"; at first use its block narrower than its words at 1536 × 864 too | style.py: a bar group's label block and a lone ⓘ block as wide as what they hold (they took Gradio's `flex: 1 1 0%`); the group wraps and stacks, each item on its edge (the bar label's centring held in the stacked form too, "Order" mid-line: now only while not stacked) | the first-use test's bar label (words inside their block, on top at their own points); `test_order_and_compares_chooser_keep_their_words_whole_at_every_window_in_a_browser` (also: a stacked Order group's items on its edge) |
| RV-B3 | 320 × 568: "Differences only" in a 78 px box (its words 101 px) that scrolled sideways; the chosen chips 180 px in a 160 px select | style.py: in a field row a checkbox at its words' width (`fit-content`), a select with chosen chips at their least width; the checkbox wraps under the select | the same new test (chips inside the select, the checkbox's words inside its block, at 320 × 568, 640 × 720 and 1550 × 830) |
| RV-B6 | the listed parent's run label drew a plain " · " | `chain_html` over its parts | `test_the_parents_run_words_part_only_between_its_date_and_time` (no plain " · ") |
| RV-B5 | two tests pinned markup strings | relations: the words read the same, no break inside a date or a time | the same two tests (the node test renamed) |

**RV-B2, the final code walked** (`fix/tools/walk_rv.py`, `fix/walk/stops.json`): M1_foot at reflow-320 has no
`page-sideways` or `floor` line now; its gate lines are `help-on-page` (H1) and `in-view` (the detail's segmented
control's "Recorded results · 1 (1 where …" label 15 px past the window: the shared segment's longest label giving way
with an ellipsis, newly seen once the page stopped being 412 px wide; left). C1_compare at 320 × 568: the same two, and
`sideways-scroll` on Results' frame (at 320 its identity cell is over half the frame, so it is not pinned: EXEMPT-1's
limit, the owner's decision). C1_compare at 320 × 180 timed out again while choosing its two results (not traced).
**RV-B4, the owner's decision**: Compare keeps the "x" form in the detail's one region (DR-7). Where it is wider than the
detail (at 320 here; with 3 to 5 results at 1550 × 830, not shot, as the test world records two) its row of result heads
scrolls away as it is read down; Compare's bounded box at the base kept it in view. Declaring the frame the detail's one
region would need the detail not to scroll while Compare is shown, a redesign of the detail, not done here.

## LR3b finish (`wt/lr3b2`, 2026-12-08)

*The Models pilot's open items on `a9afc67`. Chromium, IBM Plex unless named. Evidence: the scratchpad's
`evidence/lr3b2/` (`PROGRESS.md`, `logs/`, `walk*/stops.json`, `shots/`).*

| Item | Reproduced | Fix | Regression (fails before, passes after) |
|---|---|---|---|
| E.7 foot, A1–A5, text-200 | walk1: M1_foot text-200 `adjacency` (Load and "No usable GPU here" not seen together); at 320 × 568 Load's and Export's words wrapped inside grid columns narrower than them | the foot one shared bar of groups (`model_list` page foot); Models' grid and the shell's `shep-beside-cell`/`past()` deleted | the chooser test's foot relations (each phrase beside its button or under it from its edge, Export never between Load and its reason, no button's words wrapped while the line holds them); its 200 % text stop (1280 × 720, the browser's text doubled: Load and its reason tied and seen together either brought into view; fails on `a9afc67`, its reason drawn under Load from the panel's edge across the foot, review RV-M4) |
| DR-1 kept | the first bar form put Export on a line of its own at 1550 × 830: "Test this model ›" 24 px under the detail's edge | Load's group takes the line's room, its reason adding no width (`contain: inline-size`) | `test_test_this_model_is_in_view_with_a_fine_tune_chosen_by_family` |
| H1 | `help-on-page` at every Models stop | first the note behind an ⓘ; the review (RV-M1) found a caveat taken off the page (§9a, §7): the note is page text after its label on Models, Results and Test (`renderers.mode_head_html`) and no help text, the ⓘ route deleted | `test_a_described_measurements_caveat_stays_on_the_page_and_is_no_help_text` (fails on `e38797a`) |
| RV-M2 (review) | a static probe: a splitting segment whose labels' longest words outgrow its box (Diagnosis' candidate details) ran 77 to 165 px past it | every segment takes the shared narrow form (one label a line) where its narrowest row is wider than its box (the shell's choice-group mark, a splitting segment measured at its longest words) | `test_every_segmented_control_stays_in_its_box_with_every_label_whole` (fails on `e38797a`) |
| RV-B2 | 320 × 568: "Recorded results", "Usage history" cut by their ellipsis | the shared segment's labels wrap at their spaces | the chooser test's segment labels |
| N1 | `narrow-box` on `#shep-rs-chosen`: 7.9 and 9.5 "0" at 1050 × 1100 and 1080 × 1920 | a multiselect's typing box keeps the text box's floor, else its own line | the chooser test's typing-box relation (the box at least a text box's floor or the select's room; with the rule taken out it fails at 1550 × 830, 83 px for a 108 px floor; review RV-M4) |
| A1, A5 | the models export walk: M0_live_run's Export with its workspace… and X8_gone's Export again dimmed, their own lines ("Its run is being trained now.", the export's model gone) tied to nothing | a line of a cause in the page's words names the control it dims (`renderers.marked_line(control=)`, R-WHY's `data-for`, read by the shell's head script): Export's, Export again's and Export package's lines | `test_a_dimmed_exports_own_line_names_its_button`; the export walk |

**Walked after** (`walk2/stops.json`): M1_foot at 1850 × 960, 1550 × 830, text-200 and reflow-320, and C1_compare at
1050 × 1100, 1080 × 1920 and 320 × 568: no `help-on-page`, `adjacency`, `in-view`, `narrow-box` or `target-size`
line; left, the owner's: `sideways-scroll` on Results' frame at 320 and in DejaVu Sans (EXEMPT-1, X1).
**The models export walk** (`test_every_models_package_state_has_no_layout_finding`, once at `a9afc67` and once at the
end, `logs/export_walk_base.log` and `logs/export_walk.log`): 38 lines to 19. Gone: H1's 17 `help-on-page` lines and
the A1/A5 ties (4). Left, the same at the base: the family rows' ten slivers at 1280 × 720 (L2), S1 at M2_aside,
X1's two `sideways-scroll` lines at C1_compare in DejaVu Sans, four detail-body slivers at the scrolled Results stops
(T1_results, T2_results_newest; moved, as the foot changed the detail's height, the edge lands on other rows). New
in form, not in cause: X8_gone's Export again, now described by its line, has Close between them in reading order,
A10's question (LR1c, checkpoint A). Datasets' package states walk, which shares `export_need`
(`logs/ds_walk.log`): its 16 known lines (A8, A9, A10, LR3c), none from the tie; A8 and A9 can take the same tie.
**C1_compare at 320 × 180**: a product problem (the shared select's list opens upward into the 50 px above its box,
under the label and the select; a click on an option chooses nothing), recorded for the shared select, not fixed.
**Item 2**: the best-weights line needed no change (100 (a) is the walk's misjudgement); the aside's `shep-ds-words`
override deleted. **X1, RV-B4**: unchanged, the owner's; their shots are `shots/x1` and `shots/rvb4`.

## Checkpoint A's full run: two defects fixed while it waits (`wt/lrfix`, 2026-12-09)

From `1d9193b` (checkpoint A's head), merged after the submission (PLAN §7, Checkpoint A's dated note). Evidence in the
lane's `evidence/lrfix/` (PROGRESS.md, logs, tools).

| Defect (found by) | Root | Fix | Regression: before / after |
| --- | --- | --- | --- |
| Diagnosis' Change model drawer at 1280 × 720, configured: "words "Model" (th) drawn over button.shep-fold by 22 × 16 px" ([configured] page walk) | bisected (the walk's two drawer stops alone): absent at `84f6637`, `83423f5`; present from LR3b `fe9faed` (DR-6: the run's facts break as whole words, so the drawer's table gives Model about 110 px and the run row grows to four lines, 104 px). The tree (255 px) outgrew its region (208 px) and the list's own `locate` brought the model in use, 2 px past the foot, up to the foot's room (every region's 38 px scroll padding): 40 px, the run row behind the sticky header (41 px), its next line cut by the header's edge. No stacking fault. The review of the first fix (`25c6020`, the scroll taken back to a cut row's top) found the model in use out of view at 1280 × 640, 1366 × 620 and 1280 × 560: `locate` runs once, when the drawer's list is drawn and before its region takes its height (229 px, then 128, at 1280 × 640; logged in `evidence/lrfix/logs/loc-head.json`), so `1d9193b`'s place there was an accident of the unsettled height; and a chosen row that was already the one named was never located again (Gradio patches the rows in place: only `shep-on` changes) | `model_list.MODEL_LIST_JS` `place`: in the header's own scroll container, (1) no control of a row behind the header, (2) the located row whole, else as much of it as can be, never none, (3) no line cut by the header's edge, (4) none behind it, then nearest the browser's nearest scroll with the foot's room; placed again as the region settles or the rows are drawn or marked again, until the reader acts in or scrolls the region; a chosen row located again. The order puts the cover rule before the row (the review asked the reverse): they agree wherever one position holds both. The walk chooses a drawer stop's row by a mouse click at its part in view. Left: at 1280 × 720 with a row chosen the room holds no position with the row whole and the fold clear (the row's last 8 px past the foot, under the cue), and Models' last row chosen at 1280 × 580 likewise (11 px); the drawer at 1280 × 640, 1366 × 620 and 1280 × 560 shows the model in use whole (`evidence/lrfix/logs/loc-final.json`); a keyboard reader's Tab gets the browser's focus scroll (a reader's scroll, the focused row clear of the header) | `test_nothing_sticky_covers_a_model_trees_control_where_the_page_leaves_it` (the walk's drawer stops at 1280 × 720 and 1280 × 640, a row chosen, 1366 × 620, Models' walk stop and Models' last row chosen in a window that cuts it; in every tree that scrolls, no position covers fewer controls, then hides less of the located row, then cuts fewer lines; the overlap rule where a position covers none): fails on `1d9193b` (a control behind the header) and on `54dd944` (the model in use not whole), passes on the fix. The [configured] page walk once at the first fix (`25c6020`) and once at the review's fix (`cf66841`, `f6df33a`): 78 lines each, `1d9193b`'s 79 less the drawer's overlap, none new (`evidence/lrfix/logs/cmp-configured-final.txt`) |
| Training's run bar at first use, 1100 × 1050 and 1080 × 1920: the job state's first line 1.125 px off the facts' line (tolerance 1 px; `test_at_first_use_the_job_state_stands_on_the_run_bars_line`) | LR3a `7536043`, `dfb3aff` (RB-WRAP-1: the state's note as wide as its group, so its words wrap under the actions). The shared bar rule holds: the two notes' boxes stand on one line at every size. The state pill (an inline-flex centring its words in a 30 px min-height over 4 px padding) set one line 1.25 px lower than a wrapped state's first line. The test reads the right relation (the groups' second rows start on one line) | the pill's block padding is half of what its line leaves in its 30 px, so one line fills it and a wrapped first line stands where one line does (larger text keeps 4 px). No first-baseline bar rule: it would move field boxes in other bar groups; RV-M5 (a group lined up on its items' bottoms) stays as recorded | the existing test, unchanged: fails on `1d9193b`'s code (1.125 px at 1100 × 1050), passes on `619eb43`'s; Training at first use, every layout size: -1.125 px at both sizes before, +0.125 px at every size where the state shares the facts' line after. Review (PILL-1): the pill's height, border and line are its own rule's custom properties and the padding derives from them (`f6df33a`, values unchanged; a wrapped state's pill 2.5 px taller than before, its padding the one-line slack); run once more with a scratch probe of the page rules in the same first-use walk: passes, and `layout_problems` finds nothing on Training at first use at any layout size, the two wrapped ones included |

**The review of the fix** (Codex, the same day: NOT READY): LOCATE-1 (P1) and PROOF-1 (P2) fixed as in the first row (`cf66841`); WALK-1 (P2) recorded: the walk keeps the reader's mouse click, and a keyboard reader's Tab to a row gets the browser's focus scroll, the focused row clear of the header by its scroll margin and the page's hold released (classified a reader's scroll, no test); RUNS-1 (P3): the tree's related browser tests run once on the fix (`test_the_drawers_list_and_details_each_scroll_on_their_own_in_a_browser`, `test_the_tree_folds_searches_filters_and_keeps_the_selection_in_a_browser`, `test_the_family_graph_in_a_browser`: 3 passed); PILL-1 (P3) as in the second row (`f6df33a`); DOC-1 (P3): these notes state the scroll rule's order and what it leaves, and the lane's PROGRESS is in time order.

**The recheck** (2026-12-09, `1301e54`): choosing a row already whole in view had moved the list 4 to 36 px under the pointer (CHOICE-JUMP-1, P1, in a third of the recheck's own cases to clear a fold behind the header, so its suggested "unless a control is covered" would have kept the largest jumps), and now a chosen row standing whole between the header's edge and the foot's room keeps the reader's scroll and its hold places it only once the region's settling cuts it (`test_a_row_chosen_where_it_stands_in_view_keeps_the_readers_scroll`, a stand-in tree: fails on `6412f5e`, passes on the fix), the hold's release has a test that fails on a hold deaf to a reader's pointer (HOLD-PROOF-1, P2: `test_the_trees_hold_lets_go_at_the_readers_first_act_in_its_region`), the walk regression owes (1) and (2) at a reader's choice, the Models pin `"focusin" not in js` (failing since `cf66841`) checks what it meant, HOLD-RACE-1, COST-1 and ORACLE-SCOPE-1 (P3) stay as the recheck records them, and the affected browser tests (8 passed) and the [configured] page walk once (`6412f5e`'s 78 lines, none new) ran on it.

## LR4s: shared rules and the shell (`wt/lr4s`, 2026-12-09)

Built from `9106553`, commits `1cbbae6`, `e0c9274`, `aa529e2`, `82437d8` (evidence: `evidence/lr4s/`, PROGRESS.md and
`logs/`). Each regression failed on the commit before its fix and passes after.

- **Question 10 (b), the shared cut:** a region runs to its foot; a lone title may stand under the fade. The gate's
  `edge-heading` rule is now `fade-cover` (the fade over a control, a field's label or note at the top state).
- **Question 2 (a), `sliver`:** read at a region's top state only. The known lines this takes out of the gate (about
  28 per checkpoint A: Models' detail, the family rows) were not listed here; checkpoint B's run shows them gone.
- **Toasts:** one place; aside only for a focused control entirely hidden; roles by level. A toast over background
  content (Models' aside heading at 1550 × 830) is no longer a line.
- **Question 12 (b)** and **question 13 (a):** `test_webui_compact_nav.py`, 31 passed; before, 3 failed.
- **Help bubble and DR-14:** `test_webui_type_scale` (marks 12 px beside 28 px words before) and the wheel test's cue
  check.
- **The gate's fixed numbers (Codex's point (i)), kept, with their reasons** (`tests/fixtures/browser.py`):
  - `target-size` 24 × 24 px and the 24 px circle (≈2124-2142): WCAG 2.5.8's own measure.
  - `field-border` and `cue-contrast` 3:1 (≈4042, 1542): WCAG 1.4.11's own ratio.
  - `overlap` (boxes meeting by more than 2 px each way, ≈1000) and `clipped` (1 px, ≈1081): tolerances under the
    relation (drawn over, cut by a box), so a touch of 1 to 2 px never fails by itself.
  - `sliver`, `scroll-cue`, `fade-cover`: half or a quarter of the line's own height, relations in the line's units.
  - `narrow-box`, ten "0" glyphs of the box's own font (≈976): it scales with the text, but it reads no value; a
    relation (the value or placeholder whole in the box) would change lines on every page. Left for Codex.
  - `sideways-scroll`'s pinned column under half the frame (≈2273): it mirrors the product's own pin rule (skill §2,
    LR2d); a relation (a data cell whole beside the identity at the far end) needs the product rule changed too. Left.
  - Visual-review rules (they never fail a test): `row-top` and `row-control-top` (2 px), `centred`, `split-group`
    and `tab-lines` (8 and 4 px rows), `edge` (0.4 of the width), `row-height` (1.5 times).
- **Not done:** before/after at question 10's listed stops (checkpoint B takes the shots); no screenshots taken.

## LR4m: the owner's answers on the pilot pages (`wt/lr4m`, 2026-12-09)

From `9106553`. Evidence in `evidence/lr4m/` (PROGRESS.md, logs). The gate lines this lane's pages had:

| Line | Before | After |
| --- | --- | --- |
| A6, Training first use: Start and Continue…'s words come before them (the facts slot's notice) | `adjacency` at 1850 × 960, 1280 × 720, 1100 × 1050 (the gate's new reading; the old one passed it as `reason-place`) | none: the phrase after both, once |
| A3, Models read-only: Export with its workspace…'s words are Load's, before it | `adjacency` at 1850 × 960 and 1280 × 720 | none: Export's own D8 phrase after it |
| X1 / EXEMPT-1, Results in DejaVu Sans at 1280 × 720: rows nameless sideways | the name cell half its frame or more, unpinned | the note wraps; the column pinned (static page at the detail's width) |
| Compare read down: the result heads scroll away with the frame's top | heads out of view at the frame's middle | heads at the region's top (static page, four results) |

EXEMPT-1 is retired. Not rerun on the real page: the walk at T1_results and C1_compare; checkpoint B's run takes them.

## LR4p1: Fine-tune and Test (`wt/lr4p1`, 2026-12-09)

From `9106553`. Evidence in the lane's `evidence/lr4p1/` (PROGRESS.md, logs, tools/probe.py). Each line was reproduced at
the base first; each regression fails there and passes after.

| Gate line or item | Fix | Regression |
| --- | --- | --- |
| T-A: Test's ↻, Register this report and Start test dimmed with nothing tied; read-only, the locked ↻ with a control between it and its phrase; Fine-tune's dimmed controls and their right-aligned reasons | `pair_row` (one reason after Run, Checkpoint and ↻, naming them); `phrase_line`/`marked_line` naming each control | `test_each_dimmed_control_on_fine_tune_and_test_is_tied_to_its_reason_said_after_it`, `test_a_read_only_viewer_reads_why_the_reload_is_locked_beside_it` |
| S5: Test read-only at 1366 × 768 and under, a body that scrolls with no focus stop | the shell's named region stop | `test_a_read_only_viewers_test_body_that_scrolls_is_reached_by_the_keyboard` |
| LR2G-CUT-1: Fine-tune's dataset line 8 px past at 320 | the fingerprint's label wraps, its value one unit | `test_the_dataset_line_stays_inside_its_box_at_the_narrowest_page` |
| §6: a Fine-tune child or a test run that ends elsewhere told nowhere; Test's ok boxes | `notify.away_notices`; done acts as toasts | `test_a_fine_tune_child_that_ends_elsewhere_is_a_toast_and_its_stop_is_one`, `test_a_test_run_that_ends_elsewhere_and_the_acts_done_on_test_are_toasts` |
| T4: the Start phrases of Fine-tune and Test | none needed: each already one 24 px target (probe at every size) | none |

Not re-walked here: the whole LR1 page walks (the integration runs them once).

## LR4 lane P2: Diagnosis, Settings › Runtime and Data locations (`wt/lr4p2`, 2026-12-09)

From `9106553`. Evidence in the lane's `evidence/lr4p2/` (PROGRESS.md, `logs/`, `tools/probe.py`, before shots).
**Reproduced at the base and fixed** (PLAN §7, LR4's "P2 as built" note): Run Diagnosis' `adjacency` line (dimmed, no
`aria-describedby`) at every window and state; the stacked fields and options 27 to 29 px wider than their column at
320 × 568 and 320 × 180 (LR2G-CUT-1); S-A, read-only Data locations' evidence folders row from 1550 × 830 to
1280 × 640 (Check and Save and their phrase not seen together); the folded card's run line cut with an ellipsis.
**Not reproduced** (first use, empty, read-only; 1850 × 960 to 1280 × 640 and 320 × 568): L5, the 1366 × 768 line cuts
at `#shep-settings-bd` and read-only `#shep-dl-bd`, Settings' T4 parts; Settings at 320 never scrolls sideways.
**Left, pre-existing:** read-only Runtime at 320 × 568 and 320 × 180, `adjacency`: Restart Backend and Stop service
and the bar's one phrase "Operator controls only" (it names Apply and the two fields too) not seen together when the
phrase is brought into view; three buttons on three lines and one phrase cannot all be in reach (a decision for the
owner, not patched per page). The 1850 × 960 first-use `scroll-relation` timing line at `#shep-dl-bd` (above, LR1's
list) stays as it was.

## LR4p3: the Datasets page's other views (`wt/lr4p3`, 2026-12-09)

From `9106553`. Evidence in the lane's `evidence/lr4p3/` (PROGRESS.md, logs). Each "before" ran on `9106553` (a
`git archive` snapshot, or the base file copied in by `git show`); no screenshots (checkpoint B takes them).

| Item | Gate or test at `9106553` | After |
| --- | --- | --- |
| A7, the Workspaces list foot (answer 1 (b)) | `test_no_control_stands_between_a_foots_act_and_its_words`: Import package… between New workspace… and its line | passes: two groups, each opener's line after it, a cause both share said once under both (`data-for` both) |
| D7, Evaluation data import's refusals | `test_a_refusal_names_no_server_path`: the checkpoint's whole server path | passes: `<workspaces>/…`, `<intake>` |
| Datasets jobs on the notices for jobs that change elsewhere | `test_a_data_job_that_ends_while_the_reader_is_elsewhere_is_a_toast_once`: no marks | passes |
| Dates on the text unit; the page's tag and heading rules | `test_a_date_and_its_time_part_only_between_them_and_no_page_rule_holds_a_tag_or_heading` | passes |
| R-WHY ties (adjacency: "dimmed with no aria-describedby: nothing tied to it says why") | the build fits: 2 lines (Build); the controls' edges: 4 (Add, Build); Sources' view: 6 (Get, Add); the A17 states walk at `partial`: operator 53, read-only 14 (Add, Build, Evaluation data's Import and Open in Test ›), the same lines after the steps above | the build fits and the controls' edges pass; the states walk at `partial` passes both accesses (0 and 0); Sources' view passes once the running job's line is said once for Get and Cancel (an intermediate run tied it to Get alone: Cancel stood between them in reading order). Regressions: `test_a_dimmed_get_or_add_names_the_line_that_says_why`, `test_a_dimmed_build_names_the_line_that_says_why`, `test_a_dimmed_import_or_open_in_test_names_the_line_that_says_why` (each fails with the old file) |

Run once each on the lane's code: the Datasets page's browser tests (13: 11 passed, the two above failing at base
too, then passing on the tie fix), the package view's (4 passed), Sources' five (four passed, the view's test after
the last fix), the A17 states walk at `partial` (after and base, then after the fix). Not run: the other A17 states, the every-page walks and the whole browser layer (the
integration runs them); Fine-tune, Test and the other pages. Still open on these views: Build, Get and the package
form's Go declare no `progress_on` line (PLAN §7, P3 as built).
