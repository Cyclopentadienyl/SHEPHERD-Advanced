# LR1f: the page tests' pins, restated by class

*2026-12-07, on `wt/lr` after LR1e. The PLAN's §5.2 and §7 (LR1f), LR-S O1, O2 and O9. Self-checked; not reviewed or
accepted.*

## What changed

- A moved pin is not deleted. Where its shape or words differ from the pin, the test writes a report entry to
  the walk's report and the run's (`tests/fixtures/review.py`), and that entry never fails the test.
- Each moved entry carries its rule, its class and where it was found. A browser stop's entry also carries the
  stop and its screenshot.
- What a pin also held of the gate's kinds stays asserted: a line not cut by its panel, words whole and inside
  their box, options told apart, the facts' own words.
- New in `review.py`:
  - the copy-review rule `separators`, for a line's or a cell's " · " count;
  - `review_separators()`;
  - a wider `shape-pin` note.
- Pins the PLAN gives to a pilot or to LR2 are listed below and left as they are.

## Moved here

Line numbers are at this commit. All moved pins report to the review report; none fails a test.

### Visual review

| File | Pin | Class and rule | What stays a gate |
|---|---|---|---|
| test_webui_shell.py `_state_walk_holds_the_shells_rules` (≈4837) | the header on one line at or above the floor's width (§5.2: 4810-4811) | visual review, `shape-pin`, with the stop's screenshot | the GPU chip's words, the tabs' order and content |
| test_webui_shell.py `test_at_first_use_trainings_resources_line_ends_its_run_view` (≈4859) | the resources line within 1 px of the run view's foot (§5.2: 4829) | visual review, `shape-pin` | the line not under the panel's content bottom |
| test_webui_model_list.py `test_back_to_the_list_…` (≈1104) | Back to the list's box 32 px tall (§5.2: 992) | visual review, `shape-pin` | its words on one line, whole and inside its box; nothing past the drawer |
| test_webui_models_export.py `test_every_models_package_state_has_no_layout_finding` (≈1850) | each box 15.5 to 24.5 px under the line above (§5.2: 1843-1845) | visual review, `shape-pin`, per stop with its screenshot | the form's boxes drawn and measured |
| test_webui_finetune_page.py `test_at_first_use_start_stands_on_its_bar_…` | Start within 1 px of its bar's top; its reason beside it on its line or under it | visual review, `shape-pin` and `reason-place` | the setup notice drawn; the layout gate, every rule (the review of LR1: only the four shape rules were asked, all visual review, so it could not fail, and 1440 × 1600 had no gate at all) |
| test_webui_data_locations.py `test_in_a_browser_no_row_of_settings_…` | the name's words above the row's box; Check and Save on one line; no empty line drawn | visual review, `shape-pin` | one row per location; the layout gate |
| test_diagnosis_panel.py `test_in_a_browser_the_input_column_…` | docstring only: a control centred in a tall row, beside, orphan and edge are visual review since LR1a | (none moved) | the asserts as they are |

### Copy review

| File | Pin | Class and rule |
|---|---|---|
| test_webui_renderers.py `_option_rules`; `model_kind_text` test | options ≤ 40 characters and ≤ 1 separator; the kind text's length and one separator | copy review, `option-length` and `option-separators` (`review_options`); unique labels stay the gate's |
| test_training_page.py `_option_rules`; test_webui_finetune_page.py `_option_rules`; test_training_console_runview.py (≈152); test_webui_test_page.py (≈532, 4213, 4659, 5002, 5030); test_models_results_segment.py (≈616, 686); test_diagnosis_panel.py (≈4013); test_training_console_config.py (≈663) | the same option pins inline | copy review, `option-length`, `option-separators`, `separators` |
| test_webui_renderers.py (≈193, 240); test_webui_models_page.py (≈870, 976, 1094); test_webui_test_page.py (≈603); test_training_page.py (≈518, 527, 1181, 1261) | a line's or a cell's " · " count | copy review, `separators`; the lines' exact words, where pinned, stay |
| test_training_page.py (≈811, 3239); test_webui_finetune_page.py (≈358, 523, 813); test_webui_models_page.py (≈2150, 3961); test_webui_test_page.py (≈5242); test_training_console_config.py (≈578) | no semicolon | copy review, `semicolons` |
| test_training_console_config.py (≈573, 669); test_webui_test_page.py (≈4756, 4763, 5242) | a lead ≤ 90 or 100 characters, a help ≤ 80 words, ≤ 2 sentences | copy review, `lengths` |

## Moved before LR1f

| Pin | Moved in |
|---|---|
| tabs on one line, a separator at a line's start | LR1a (`tab-lines`) |
| `repeat_problems`' repeats | LR1a |
| the wording tests' budgets, semicolons, banned words and lengths | LR1a |
| `_TOOLBAR_JS`'s one line and 1 px end (test_webui_model_list.py) | LR1c (`shape-pin`, Order wrapping whole passes the gate) |
| `_DRAWER_JS`'s same top, Load's unchanged box, the tree whole in the served font | LR1c (`shape-pin`, a usable drawer drawn apart passes) |
| disabled-reason's reading by place | LR1c (`reason-place`) |

## Left for the step that moves them

| Pin (file) | Class | Moves in |
|---|---|---|
| R-38, the run bar on one row: test_webui_shell.py `test_one_layout_decision_at_every_size_and_back` (≈3107-3110); test_training_page.py:4292-4305 | visual review | LR3a |
| the job state under Start within 1 px, the separator's width: test_webui_shell.py `test_at_first_use_the_job_state_stands_on_the_run_bars_line` (§5.2: 4849-4854) | visual review | LR3a |
| the charts' plot floor and arrangement: test_training_page.py `PLOT_MIN_HEIGHT` tests (≈3427, 3614-3646) | visual review (their labels, data and controls stay the gate's) | LR3a |
| `_LOAD_REASON_JS`'s width, line count and place at 1280 × 720: test_webui_models_page.py:3696-3779 (3768-3770) | visual review (no-overlap and adjacency stay gate) | LR3b |
| optional columns per named window, epochs on one line: test_webui_models_page.py:4107-4172 (4151, 4155, 4160) | visual review ("every fact reachable" stays gate) | LR3b |
| Compare's nesting pinned as correct: test_webui_shell.py (§3.2 R3: 3931-3935 at `c52db25`; the B72-C3 test, ≈3932) | rewritten | LR3b |
| box gaps 15.5 to 24.5 px: test_webui_datasets_packages.py (§5.2: 1340-1343) | visual review | LR3c |
| `_PKG_JS`'s and `_BOX_JS`'s first views and their waivers: test_webui_datasets_packages.py (1321-1326, 1497-1500; 1478-1483, 1629) | product review with screenshots at the owner's window | LR3c |
| `RUNTIME_FOOTERS`: test_webui_datasets_packages.py | → the shared stand-in (`conditions.FOOTER_ISSUES`, LR1e) | LR3c |
| below the floor drawn as at the floor, the document scrolling: test_webui_shell.py `test_one_layout_decision_…` (≈3083-3088) and the walk floor's test (§7 LR2g: 6817-6823 at `c52db25`) | retired rule (LR-S O3, O5) | rewritten in LR2g |
| `fit_option`'s own contract (≤ 40 characters by cutting): test_webui_renderers.py:418-433, 476 | a renderer's contract | LR2a decides |

## First views (LR-S O9)

Decided by the owner, so they stay gates at their windows. Each was checked unchanged:

- **D1**, "Test this model ›" in view with a row chosen:
  test_webui_models_page.py `test_test_this_model_is_in_view_with_a_row_chosen_at_1550` (≈1588), at 1550 × 830
  and 1850 × 960 only.
- **OPS-FIX-N1 (b)**, Diagnosis' fold: test_diagnosis_panel.py (≈1225).
- **F4**, R-HELP's residual cover: test_webui_help.py.
- **D9**, the fold preference: test_training_page.py (≈4489-5158).

Not decided by the owner, so judged by product review:

- **OPS-C10**, Test's Start, job state and Cancel. No coordinate pin exists:
  test_webui_test_page.py:3323 is structural (the foot outside the one scroll region, the scroll relation's gate).
  Its first view is product review, with the screenshot at the owner's window from the first-use walk
  (`evidence/lr1/LR1d/shots-first_use/test_1850x960.png`).
- **`_PKG_JS` and `_BOX_JS`**: move in LR3c.

## Searched, nothing to move

- **R-LOAD**: test_webui_data_locations.py:220 asserts the notice's words and its Details, not a line count.
- **The squint test**: no test.
- **The text brief's numbered checks**:
  - #8 (budget) and #11 (semicolons) are named only in test_webui_help.py and moved in LR1a;
  - the other checks' inline counts are the copy-review pins above.

## Found while running the affected tests

- **A harness bug, fixed** in `browser.py`:
  - `test_webui_finetune_page.py::test_tasks_are_in_view_with_a_parent_chosen_at_the_owner_windows_and_the_floor`
    failed with the form 24 px down at 1280 × 720. It fails the same way with LR1d's fixtures.
  - Cause: the toggle walk (LR1d) scrolls each toggle into view to click it and never put the regions back, so
    the next stop measured a scroll the walk had made.
  - Fix: `scrollsSave()` and `scrollsRestore()` in `LOOK_JS`, used by the toggle walk and the reflow check. That
    test now passes; the LR1c and LR1d rule self-tests still pass.
- **Base findings, unchanged by LR1f**:
  - `test_webui_models_export.py::test_every_models_package_state_has_no_layout_finding` fails at base on LR1c's
    and LR1d's gate rules, as LR1d listed: `sliver`, `target-size`, `adjacency` and `scroll-relation` on the
    Models states.
  - Since the review of LR1 the box gaps are recorded before the gate is asserted, so their report entries are
    written whether or not the gate fails (the same order in the Fine-tune first-use and Data locations tests).

## Exemptions removed (the review of LR1)

- `test_webui_models_export.py`: the test's `older()` dropped every gate line naming the Results table's frame
  (`shep-rs-wrap`, `td.shep-rs-name`) and a fingerprint said twice or more, and both Models walks dropped the
  Recorded results note drawn on the page (H1). Written for the old sideways-scroll, row-height and repeat lines,
  since LR1 they hid only gate findings of the restated rules on the one unit test that walks the Results frame
  (its rows' identity, cue, keys, wheel, slivers). Removed: nothing is filtered. Their lines are the known base
  defects of LR1_FINDINGS.md (H1 and the Results frame's, LR3b and LR2d), and
  `test_the_grey_views_keep_the_package_fact_whole_under_wider_type_and_zoom_in_a_browser` fails at base on H1
  until LR3b, as `test_every_models_package_state_has_no_layout_finding` already did.
