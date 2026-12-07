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
| `sideways-scroll` | 31 (31) | gate | 0, then every Results frame (X1) | restated by §2 (LR-D3): a table may scroll sideways in its own frame; what gates is a frame with no cue, out of keyboard reach, rows losing their names or a pinned column of half the frame. The 0 was the walk's misreading (the review of LR1, VH-1): the Results frame loses its rows' names; re-walked, every Results and Compare stop holds it (2 lines a stop: its middle and far end) |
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
| X1 | `sideways-scroll` | every Results/Compare stop | likewise | the Results table's rows lose their names at the frame's middle and far end: its name column is not pinned (the review of LR1, VH-1) | LR2d (the shared frame) and LR3b |
| X2 | `scroll-cue` | every Results/Compare stop | likewise | the Results frame shows no cue on its left at its middle (its shade on its far side only) | LR2d and LR3b |
| S4 | `scroll-relation` | 2 | 3 | the wheel's first turn over a region taken by a Gradio checkbox block that scrolls 1 px: the Models export aside over its Results or Ancestors box (M3_choices 1366 × 768, X7_failed 1550 × 830), the import body over its results box (import-many ticked, 1850 × 960, DejaVu, long names, Chinese); kept as a raw fact before the review (CF-2) | LR2d with LR3b and LR3c (S1's root) |
| F1 | `text-floor` | 0 | 10 stops (about 1,850 texts) | under the browser's 200 % text setting every px size stays put, under the floor read relative to the reader's setting (28 px there); a fixed 14 px passed it (CF-1) | LR2h |
| O1 | `overlap` | 0 | 1 | doubled type at 1280 × 720: the header's brand drawn over the area switch ("Diagnosis (clinical)", 130 × 36 px); no rule judged words over a control before (CF-3) | LR2g (the shell's header) |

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
| `in-view` | held at every window (it was dropped below the floor's constants); what lies past the right edge is the document's sideways scroll's to reach unless a box that hides its overflow cuts it | from the stored records: no new finding (the 116 dropped entries were all past the right edge where the page scrolls sideways, which `page-sideways` holds: P2) |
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
tests). The four page tests whose exemptions the review removed now record what they find before they assert it,
and three fail at the base on product defects, as they should:

- `test_webui_finetune_page`'s first use: `hint-order` on `#ft_run` at 1850 × 960 (LR1d's A6, now held instead of
  filtered out).
- `test_webui_models_export`'s grey views: `help-on-page` (H1) at G1_grey and G2_parent, no longer filtered.
- `test_webui_models_export`'s package states (no stop skipped any more): H1, `sliver`, `target-size`, `adjacency`
  (X8_gone, M0_live_run), `scroll-relation` (M2_aside's PageDown) and `sideways-scroll`/`scroll-cue` at T1_results
  and T2_results_newest (X1, X2).
- `test_webui_data_locations`' beside test passes.

## Not run, limits

- **Firefox: not run** (not installed here). Command: `SHEP_WALK_BROWSER=firefox python -m pytest -q -p
  no:cacheprovider tests/unit/test_webui_shell.py tests/unit/test_webui_conditions.py`. Every verdict uses
  Playwright's cross-browser API; no CDP. Since the review of LR1 the rule self-tests in those two files take the
  same engine (they launched Chromium whatever was named, so a Firefox run proved no rule there), and each stop
  and review entry names the engine and its version (`engine`). Other files' page scripts stay Chromium's.
- **The focus rules were measured at 37 of 618 stops** (Datasets' 21 and the first window of each Training
  condition, 16): every other walk ran with `focus=False`, so `focus-covered`, `focus-cue`, `focus-sticky` and,
  since the review, `tab-reach` read zero there because they were not measured, never as a pass (a stop walked
  without its focus walk now says `measured: false`). The review's first-use re-walk ran it on every page at two
  windows.
- **Not built**: anything sticky or fixed over a plot or a table row (the skill's §2; only over a focused control,
  `focus-sticky`); it comes with LR2d's shared table frame and its sticky header.
- **A condition not produced**, 11 stops: the Chinese stand-ins at import-many, where the state shows no phrase
  (LR1e's open question, LR3c to decide); a harness limit, never a product defect.
- The walks ran once at `e671b98`, before `a8e8106` and `3fe2ad6`; neither changes a base walk's stop except the
  14 in-view stops, walked again.
- Open: D6's same-bar notice and "next in reading order" (A6); `sliver` takes 1 px of ink as a cut (some Models
  findings are 1 to 2 px under the fade's faintest part); whether the Results frame's shade is enough of a cue
  (1.28:1, BACKLOG 100 (b)).
