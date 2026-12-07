# Layout robustness: the rules and the programme (LR0 to LR4)

*2026-12-07. Written on `wt/lr0`, branched from `c52db25` (the pushed head of `claude/datasets-pipeline`). Status:
**LR0 written** (this plan, and the WebUI skill and its references rewritten to the decisions below), the fourteen
confirmed findings of its first review (2026-12-07) answered (the table frame's two forms, the proposed gate items
marked open, the toasts held for O8, LR1 split, how the test conditions combine), going to Codex's review; LR1 to LR4
not started. Nothing here is accepted, and no product code or test changed in LR0.*

The owner and Codex decided on 2026-12-07 how the WebUI's text and layout are to hold up under any font, name,
zoom, language or panel width, instead of being patched page by page. This plan records those decisions (§2), says
where each now lives in the skill and which code it supersedes (§3), and orders the work that builds them (§4 to §8).
The rules themselves are the skill's: [`.claude/skills/webui-design/SKILL.md`](../../../.claude/skills/webui-design/SKILL.md)
(its ids LR-D1 to LR-D7, LR-E1 to LR-E4 and LR-T are this plan's). `AGENTS.md`'s rules on the scale of a fix come
first for every step.

## 1. Why

The author's root-cause audit of 2026-12-07 (six read-only audits of `c52db25`, one per component kind, with
Chromium repros on the repository's own CSS) and a research pass over external practice found:

- **The design rules are mostly right; the layer between them and the code is missing.** Shared components do not
  guarantee their results: "a fact is never parted" is done by about nine mechanisms, one run name is drawn nine
  ways, dates follow three rules. A fix in one place leaves the others broken.
- **Nothing says what gives way when room runs out.** Each page holds its shape with overrides (about 970
  `!important` in the repository, no cascade layers), so a page rule always beats the shared one.
- **The tests mostly check shape, not use, and every rule gates with no allow-list.** A reason moved under its
  button, a reasonable fold and a drawer usable on another host all failed; pages were bent to pass; the result is a
  loop of false finding, patch and more overrides.
- **External practice does the opposite**: rules live in a few shared primitives the browser guarantees (a unit that
  closes with its punctuation, one scroll region per area, status in a row that cannot be pushed out); sizes come from
  content within bounds; tests perturb what really varies (spacing, zoom, name length, warning count, panel width)
  and judge use.

The audit, its research note and the report the owner decided on were written for the owner and Codex and are not
committed. What this plan relies on is restated here with `file:line` at `c52db25`.

## 2. The decisions (2026-12-07)

The owner's decisions of 2026-12-07, agreed with Codex on the author's report; binding. The owner wrote them in
Chinese; this is a close English rendering, section by section.

### LR-D1: text units

Unify, but tell "keep the information complete" apart from "never wrap".

| Content | Rule |
|---|---|
| Numbers, signs, units, epochs | Keep the meaning whole; never cut a part that changes how they read |
| Dates and times | Whole when there is room; when there is not, a line may break between the date and the time |
| Long names, identifiers, paths | May wrap at sensible places; never squeeze other controls to keep one line |
| Summary names and short fingerprints in lists | The existing short form may stay, but the full value must be viewable and copyable, and options must stay distinguishable |
| Ordinary explanatory text | Wraps naturally; a whole sentence is never locked into one unbreakable block |

In plain words: data must not be lost, but not every value has to be an iron bar that cannot bend. Compare follows
the same text rules; nothing shows it needs a break system of its own. The raw identifier is never changed for the
layout, so what is copied stays the same. The cost is that some rows get taller; the gain is that names, fonts and
panel widths can change and everything still reads whole.

### LR-D2: what gives way first

The order is a default strategy, and secondary content may fold when height runs short. The author's direction is
adopted, but no component has to walk the four steps in order: when width runs short, stacking usually works; when
height runs short, stacking can make it worse, and the technical details can fold at once, or the action area can
scroll with its content. Warnings split three ways:

- the consequence for the current operation and the next step stay prominent ("No workspace is set, so training
  cannot start" and the way to set it);
- error codes, package versions, technical causes and long explanations go into Details;
- other reminders not directly related to the current operation may merge into a meaningful summary with a way to
  view them.

The footer is never reduced to "Warnings: 3": the reader still needs to know whether something is slower,
unavailable, or a result needs attention. The trade: a leaner screen, one more click for a technical cause. When the
window shrinks, what the reader is reading or operating never folds suddenly, and input, selection and keyboard focus
are never lost.

### LR-D3: sideways scrolling in tables

Agreed, but not forced on every table, and not every identity column is pinned. It suits content that must keep the
comparison between columns, such as Results and Compare; forms and explanations reflow. The conditions:

- the sideways scroll stays inside the table's own frame and never widens the page;
- it is visible that there is more, and the keyboard can operate it;
- scrolled to later columns, the reader still knows which model or result the row is;
- a pinned column never covers data or takes most of a narrow screen.

In plain words: a big table can be read left to right like a spreadsheet, but the site must not become one very wide
spreadsheet. The report's "tables only" exception was a little narrow: WCAG also lets content that truly needs two
dimensions, such as charts and maps, keep two-dimensional operation (W3C Reflow), and the family topology graph is
judged by its real need. Scroll regions: not "one in the whole app". A list and its detail each scrolling can be
reasonable; what to avoid is layers nested inside layers, where it is hard to tell which one is scrolling.

### LR-D4: test classes

Agreed, but "report only" must not become "nobody handles it". Two classes:

- **block delivery**: text or a control covered, data that cannot be reached, a wrong operation, focus lost, a hint
  on the wrong target, a required accessibility requirement not met;
- **visual review**: preferences of appearance, such as how many columns, exactly how many lines, side by side
  required, edges exactly flush.

Shape checks need not stop the automated suite, but they still supply screenshots and diffs for the owner to accept
or not. What the owner has called ugly, cluttered or hard to find is not closed because "the button still works". Nor
is every "must be seen at first glance" requirement withdrawn: "Test this model" concerns whether an entry is easy to
discover and stays a product judgement. The cost is no single green light for everything; the gain is that nobody
bends a screen to fit a wrong test assumption.

### LR-D5: Details inside drawers and asides

Agreed: one level. A drawer is a container; it can still hold one simple "view technical details". Secondary
explanation may fold, but these stay: what is selected; what this operation will do; why it cannot be done, and the
next step; the main fields people often change. No Details inside a Details, and opening or closing Details never
resets a form. The trade is a few clicks for a screen that scans more easily; GOV.UK's Details guidance likewise keeps
Details for what only some users need and warns against hiding what most need.

### LR-D6: zoom and WCAG

WCAG 2.2 AA is the formal design target, verified in stages:

- daily operation is verified from 100 % to 200 % zoom, the common steps between included;
- this round's layout work includes a reflow check at the equivalent of 320 CSS px wide; the typical case is a
  1280 CSS px content window at 400 %;
- also tested: text enlargement, the user's text-spacing settings, Chinese, long names, Chromium and Firefox.

200 % text enlargement and narrow reflow are different requirements; passing one is not done. The narrow form may be
one column with more vertical scrolling; it need not keep the desktop's density (W3C Resize Text, Reflow). The
report's letter spacing +0.04em is a stress test, not the WCAG text-spacing test, which also sets line height,
paragraph spacing and word spacing (W3C Text Spacing). This is the largest investment and the surest way to avoid
repairing everything again on the next computer or larger text. This round completes the layout requirements and
lists the other AA items in a separate inventory; nobody claims "AA conformant" before whole pages and flows are
verified (W3C conformance requirements). Standard test sizes are not the old appearance thresholds ("this panel must
be so many pixels tall"): rejecting arbitrary pixel limits does not reject standard test conditions.

### LR-D7: Training's two banners

Agreed: they use the existing shared notice, `Notice` / `notice_block`, drawn as what happened and what it means for
me, then what I can do, then technical details. No Training-only notice, and no change to what the backend allows or
refuses for the sake of a uniform look. "The same thing only once" is not absolute: the site can summarise
"acceleration is limited" while Training's button still needs an in-place "this training will be slower". A whole
long paragraph is not repeated, and the place of operation gets enough information. Banners may become less
eye-catching, so their severity and state stay clear, never faded into ordinary small text.

### LR-E1 to LR-E4: engineering constraints

Added by the owner and Codex to the author's two engineering choices:

- **LR-E1**: CSS `@layer` may be adopted, but together with the existing cascade order. Layering only the shared
  styles and leaving page styles outside can make ordinary rules easier to override, and `!important` reverses the
  order of layers. So it is proven step by step on the three pilots, and the number of `!important` removed is never
  the measure of success (MDN @layer).
- **LR-E2**: tests do not rest wholly on the product's own judgement. They may share component marks and basic
  measuring tools, but acceptance independently confirms that things are visible, clickable, scrollable and
  reachable by focus. Otherwise a product that computes wrong has a test that computes wrong with it, and both pass.
- **LR-E3**: the browser's native layout handles wrapping and reflow first. The shared measuring mechanism is used
  only where truly needed, so that fixing CSS fragility does not grow a layout engine that measures text glyph by
  glyph and moves things back and forth.
- **LR-E4**: the skill records the rules and the components enforce them. Once the three pilots are confirmed, pages
  move over one by one and the special cases they replace are removed; no second presentation path is kept for the
  old look.

### LR-T: the owner's toast request

"Gradio supports pop-up toasts, timed or untimed; some warnings and notices suit a toast better. Make a
classification rule too, so the messages that suit a toast are handled under one rule." The rule written for it is
the skill's §9a (this plan's §6). It is the author's proposal for that request and has not yet been agreed with Codex;
LR0's review settles it (O8). Its answer to the owner's premise, that some warnings and notices suit a toast, is in
§6: for today's warnings and notices it declines it, with the reasons.

## 3. Where each rule now lives

### 3.1 The new rules

| Decision | Skill | Enforced by | Built in |
|---|---|---|---|
| LR-D1 text roles | §2 Text roles, §5, §8 | `renderers.bound_html` (`_BOUND`), `token_html` (`_pieces`), `ident_html`, `fit_option`, `middle_cut` | LR2a |
| LR-D2 giving way, warnings | §2 When room runs out, §6 | the shared layout pass (`shell.py`: FIT, FOLD, the cut), `notice_block`, the runtime footer | LR2c, LR2e |
| LR-D3 scrolling | §2 scroll regions and sideways frame, §8 | `.shep-tbl-wrap` and the cue pass | LR2d |
| LR-D4 test classes | §12 (gate, visual review, proposed items open) | the shared walk (`tests/fixtures/browser.py`) | LR1a to LR1f |
| LR-D5 Details in drawers | §1.5 | `notice_block`'s Details; each drawer | LR3, LR4 |
| LR-D6 WCAG 2.2 AA, conditions | §1.1, §10, §12 | the walk's conditions; the shell's frame | LR1, LR2g |
| LR-D7 notices | §1.2, §9 | `server_settings.Notice`, `notice_block` | LR2b, LR3a |
| LR-E1 `@layer` | §11 | the style sheets' order | LR2f |
| LR-E2 independent tests | §12 | the walk | LR1 |
| LR-E3 browser first | §2 | the shared pass | LR2c |
| LR-E4 components enforce | the skill's opening | every step | LR3, LR4 |
| LR-T toasts (open, O8) | §9a, §11 | one toast helper, `app.mount_options()` | once O8 is settled: the helper LR2b; Done toasts with their pages, LR3a, LR3b, LR4; Away toasts LR4 |

### 3.2 The rule conflicts R1 to R21

The audit's 21 conflicts between rules (the skill, the briefs, the tests) at `c52db25`, where the skill now resolves
each, and the code and tests that still carry the old rule.

| # | Conflict at `c52db25` | Resolved in the skill | Code and tests still to change | Step |
|---|---|---|---|---|
| R1 | Buttons and groups `nowrap` (style.py:841-843, 1084) against "nothing scrolls sideways": a group wider than its line had no next step | §2: a group stacks inside itself; a button wraps at its spaces only when no line of its own holds it | style.py:841-843, 1084; Training's copies training_console.py:5522-5527, 5597 | LR2c, LR3a |
| R2 | `split-group` gate (browser.py:836-844) against `.shep-grp-wrap` (style.py:1076, 1095) | §2 declared group forms; `split-group` in visual review | browser.py:836-844 | LR1 |
| R3 | One region, nothing sideways (browser.py:2042-2048, 1180-1194) against Compare, the graph pan and a table's own frame; Compare's nesting pinned as correct (test_webui_shell.py:3931-3935) | §2 sideways frame, one vertical region per area | exemptions browser.py:409-411, 1171, 1187; `NOT_REGION` shell.py:1294-1295; Compare's box models_page.py:2544-2557, 2628-2629 and observers results_segment.py:1435-1476; the pin | LR1, LR2d, LR3b |
| R4 | Foot `flex: none` (style.py:814), "the foot never scrolls" (OPS-C10), warnings always visible (OPS-FIX-N1's option (c) rejected) | §2 When room runs out; §6 warnings | test_webui_test_page.py:3320 restated as the Next-step relation | LR1, LR2c |
| R5 | Phrase `nowrap` (style.py:1008), five placement mechanisms, right-aligned reasons, the `disabled-reason` band (browser.py:1260-1261) | §2: beside while one line holds both, else under the group; adjacency by data | diagnosis_panel.py:4455-4460; finetune_page.py:1786-1789; datasets_packages.py:1571-1578; models_page.py:2394; flex bases datasets_page.py:1147, test_page.py:3423, runtime_settings.py:826, 835, data_locations.py:1077, training_console.py:5767; model_export.py:349-354; data_locations.py:445-513; `movedOff` browser.py:676-695 | LR1, LR2c, LR3, LR4 |
| R6 | Tokens break before their separators, against Compare breaking after them (results_segment.py:1218-1240), Fine-tune's ident (finetune_page.py:1874), headings' `overflow-wrap: anywhere` | §2 text roles, Compare included | results_segment.py:1218-1240; models_page.py:2443; datasets_page.py:1079; diagnosis_panel.py:4522 | LR2a, LR3b, LR4 |
| R7 | `bound_html` binds "a date and its time" as an inline-block that leaves the trailing comma outside (renderers.py:317-325) | §2: a unit closes with its punctuation; a date and its time may part | `_BOUND`; `package_html(after=)` renderers.py:1893-1907; `_place_bound` renderers.py:1148-1157; test_webui_renderers.py:1912-1939; test_webui_models_export.py:373-385 | LR2a |
| R8 | `balance` on headings (style.py:1067) multiplies R7 | §2: progressive enhancement only | none: with R7 fixed the repro shows no comma-led width | LR2a |
| R9 | The walk infers facts from " · " (browser.py:490-494, 1380-1418; shell.py:1679-1683) | §12: units read from markup | `chain-break`, `SEP_END` | LR1 |
| R10 | Relative pass conditions against line counts, page pins, R-38, columns per window, the header on one line | §12 | the pins of §5.2 become visual-review reports | LR1 |
| R11 | "The skill adds no gate" against every rule held at zero | the skill's opening; §12 | the zero of test_webui_shell.py:6826 for gate rules only | LR1 |
| R12 | No accordion inside a drawer | §1.5 | none | — |
| R13 | R-CUE's "never a sliver" against `cutOf` moving only boxes and titles (shell.py:1502-1530, its box rule `boxTop` 1474-1486) and the walk accepting any edge cue (browser.py:1101-1102) | §2 R-CUE; §12 gate | `cutOf`; browser.py:1101-1102 | LR1, LR2d |
| R14 | Each fact once, against the footer's "Slower kernels" and Training's PyG banner (training_console.py:2038-2047, 4848) | §1.2 softened | the banner's long text | LR3a |
| R15 | The notice has no box (style.py:940-946) against `.shep-notice-amber/red`, `.shep-outcome`, `.shep-banner` (style.py:711-713, 1500-1503) | §9: every notice through `notice_block` | training_console.py:2001-2073, 5663-5679; the boxed variants once unused | LR3a, LR4 |
| R16 | Nothing compressed to fit, against `.shep-form-dense` (style.py:1634-1643) | unchanged | none (open point O7) | — |
| R17 | Message shape enforced only for help texts and `Notice`s | §2 message shape: every producer returns parts | operator_access.py:180-186 as drawn by training_console.py:3299-3357, finetune_page.py:1276-1286, diagnosis_panel.py:3323, 3425, 3474; version_checker.py:166-215; app.py:96-99; renderers.py:1059-1062; the 13 character cuts (`short_reason` renderers.py:945-951 and others) | LR2b, LR3, LR4 |
| R18 | The ident contract (renderers.py:254-262) against local exceptions; six literal " · " | §2 text roles; §5 `SEP` | finetune_page.py:1874; datasets_page.py:1066; package_panel.py:683-689; datasets_packages.py:344-347; the literals | LR2a, LR3c, LR4 |
| R19 | R-38 and tabs or header on one line, against `overflow_behavior="wrap"` | §3: one row while it holds them | test_webui_shell.py:3108-3111, 4810-4811; test_training_page.py:4292-4305; browser.py:2295-2297 | LR1 |
| R20 | `.shep-tbl-wrap { overflow: auto }` with a sticky `th` (style.py:1207-1209) and four page `overflow: visible` overrides; a sideways frame is its `th`'s scrollport (CSS Overflow 3), so its header cannot stick to the area's region | §2 one table frame, its two forms; §8 | the overrides; Compare's box | LR2d, LR3b |
| R21 | The sticky header's room is set only by model_list.py:2783-2795 | §2, §8 | moved into the shared pass | LR2d |

Other skill rules rewritten in LR0: the stacked width floor (`style.STACK_FLOOR_WIDTH`, 864 px, OWN-SW5 of
2026-11-23) gives way to the 320 CSS px reflow (§1.1); "nothing auto-dismisses" is narrowed to refusals, states,
warnings and must-know facts (§9); the accessibility floor becomes WCAG 2.2 AA verified in stages (§10); the text
brief's text-spacing check is no longer "broad layout changes only", and its "middle ellipsis plus Copy in a narrow
column" holds only for lists, options and chips.

### 3.3 Records the new rules supersede

Kept as written; each is annotated when the step that changes its test lands, not in LR0.

- UI_LEDGER OPS-C10 (Test's Start, job state and Cancel in a non-scrolling foot; test_webui_test_page.py:3320): stays
  a product judgement at the owner's window; elsewhere the Next-step relation applies (LR1).
- OPS-FIX-N1 option (c) (the footer warnings fold) was rejected because the skill then kept every environment
  consequence visible. Under LR-D2 a warning about the current operation still stays, and unrelated reminders may
  merge into a meaningful summary; Diagnosis' option (b) stands.
- OWN-SW5 (2026-11-23), the stacked floor of 864 px for width.
- The 2026-10-25 review's DX-07 and P14 ("nothing informational is a modal or a toast",
  `webui-ux-review-2026-10-25/review.json`): narrowed by the skill's §9a; the review file is a record and is not
  edited.
- `test_runtime_status.py::test_reading_the_card_raises_no_toast` (line 276) and
  `test_training_console_config.py` line 23 ("inline (no toast)") agree with §9a and stay.

## 4. How the steps are run

Each step is a small fix under `AGENTS.md`: its own scope and pass condition, a regression test that reproduces its
defect first, the related tests and the checks next to them, and one external review. The test layer comes first so
that the pilots have a judge that accepts any usable form. Shared roots come before pages, the three pilots before the
rollout, and a page's special cases are deleted in the same step that moves it to the shared component (LR-E4).
Verification widens only for a concrete reason; past about 30 to 45 minutes stuck, a step reports where it is.

## 5. The test layer's terms

### 5.1 Standard test conditions (LR-D6)

| Condition | How it is produced | Note |
|---|---|---|
| Page zoom 100, 110, 125, 150, 175 and 200 % of 1850 × 960 and of 1280 × 720 | the CSS viewport is the window divided by the zoom, with that device scale factor (Playwright cannot set a browser's zoom) | 1850 × 960 at 150 % is 1233 × 640 CSS px, which stacks |
| Reflow at 320 CSS px | a 320 × 180 viewport (1280 × 720 at 400 %), scale factor 4 | stacked, one column; only §2's sideways frames scroll sideways |
| 200 % text | Firefox's text-only zoom on the Firefox host, or an injected style that doubles every font size | a pass of its own, never stood in for by reflow; open point O4 |
| Text spacing | the full WCAG 1.4.12 style sheet injected | +0.04em letters alone is an extra stress only |
| Chinese | stand-ins for one label, one phrase and one message per pilot | real CJK rendering depends on the host's fonts |
| Long names | run and dataset names stretched about 40 %, with visible delimiters | a cut shows at a glance |
| Fonts | the served IBM Plex, asserted loaded, and DejaVu Sans as the fallback | the served Plex is a Latin subset; symbols and the monospace come from system fonts |
| Footer | one stood-in runtime footer: one issue in the baseline, 0, 2 and 4 issues as stops of their own | replaces the per-test stand-ins and the host's own footer |
| Browsers | Chromium here; Firefox where Playwright's Firefox is installed | see LR1 |
| Windows | the walk's `LAYOUT_SIZES` | unchanged |

**How the conditions combine.** They are applied one at a time against a baseline, not crossed. The baseline is the
served IBM Plex, the one-issue footer, page zoom 100 % and Chromium, at each of `LAYOUT_SIZES`. Each other condition
changes that one factor at the windows it names: the zoom steps at 1850 × 960 and 1280 × 720; the reflow at
320 × 180; 200 % text and the spacing set at 1850 × 960 and 1280 × 720; DejaVu Sans, long names and Chinese at
`LAYOUT_SIZES`; the footer of 0, 2 and 4 issues at 1850 × 960 and 1280 × 720; Firefox at the baseline, where it
runs. One crossing is added because the defects it must reproduce need it: DejaVu Sans with the four-issue footer at
1850 × 960, 1550 × 830 and 1280 × 720 (BACKLOG 99 to 101 were found there). Each stop is walked in the states the
step names (a pilot's, LR3), as a read-only viewer at the baseline only.

**When it stops** (`AGENTS.md` rules 2 and 3): a pilot passes when every stop of that list passes once; a passed stop
is not rerun for more confidence. A further crossing is added only for a concrete reason (a finding that needs two
factors to appear), named in the delivery with that reason. Other pages run the conditions their change touches
(skill §12).

### 5.2 Today's checks by class (LR-D4)

From the audit of `tests/fixtures/browser.py` and the page walks at `c52db25`.

- **Gate.** Covered or clipped: `overlap` (browser.py:446-449, 757-774), `clipped` (465-466, 775-790, 1195-1221), a
  label cut by its field (2062-2070), focus covered or out of view (2049-2052), anything sticky over a focused control,
  a plot or a row, `scroll-cue`'s "a region with more shows a cue" and "no line partly under the edge without one"
  (942-950, 1091-1137; its fade arithmetic and the chevron's look are visual review), a help bubble over the field it
  explains. Data reachable and intact: `overX` at every condition (2039-2040), `in-view` (937-941, 1068-1090) and the
  new Reachability relation, `empty-region` (869), `token-break` (964, 1294-1333), `sep-end` (965, 1352-1365),
  `chain-break` read from markup (966-969), an identifier cut with no full value, the sideways frame's conditions, no
  loss under 200 % text, the spacing set or 320 px reflow. Operation: the same control under the pointer, `settle`
  (2224-2227, 2278-2281), the same after floor → wide, a fold or Details toggle keeping input, selection and focus,
  `narrow-box` read from the role's floor (446, 751-756). Focus: visible at 3:1 (1568-1569), Tab reaching every enabled
  control, kept after a resize, a fold or a toggle. A hint on the right target: `disabled-reason` as adjacency by data
  (959-963, 1252-1293), `pointer-words`, `dimmed-words` (882-906), `help-on-page` (875), every `aria-describedby` target
  present and worded, `tab-groups`' order and content (470-471, 912-930). Accessibility: 14 px (2053-2061), contrast,
  target size by WCAG 2.5.8 with its exceptions (spacing, an equivalent control, inline, the browser's own), roles,
  status by colour, shape and word, live status, reading order, `floor` side by side (2252-2277; its stacked branch is
  replaced by the reflow).
- **Proposed gate, open** (§9; the skill's §12 lists them so). Until each is decided the code holds it as today and a
  delivery names a finding of one as provisional. O2: `edge-heading` (951-953, 1138-1169); the new rule for a line led
  by closing punctuation (BACKLOG 99), the mirror of `sep-end`; the chart floor (`PLOT_MIN_HEIGHT`);
  `reason-repeat` and `notice-repeat` counting whole statements (2282-2289). O1: the wording and token tests below.
  O8: §6's toast checks.
- **Visual review.** `beside` (440-445, 722-750), `orphan` (450-451, 823-835), `centred` (452-455, 791-822),
  `split-group` (456-457, 836-844), `edge` (458-464, 845-868), `wrap-end` (957-958, 1222-1251), `row-top`,
  `row-control-top` (970-975, 1419-1462), `row-height` (976-978, 1465-1482); tabs on one line (2295-2297) and the
  header on one line (test_webui_shell.py:4810-4811); R-38 (test_webui_shell.py:3108-3111; test_training_page.py:4292-4305);
  the resources line and the job state under Start within 1 px, separator width 1 (test_webui_shell.py:4829, 4849-4854);
  `_TOOLBAR_JS`'s one line and its 1 px end (test_webui_model_list.py:778-814; its box floor stays gate);
  `backHeight == 32` (test_webui_model_list.py:992); `_LOAD_REASON_JS`'s width, line count and place at 1280 × 720
  (test_webui_models_page.py:3696-3779; its no-overlap and adjacency parts stay gate); optional columns per named
  window and epochs on one line (test_webui_models_page.py:4107-4172; "every fact reachable" stays gate); box gaps of
  15.5 to 24.5 px (test_webui_datasets_packages.py:1340-1343; test_webui_models_export.py:1843-1845); `_DRAWER_JS`'s
  same top, Load's unchanged box and the tree whole in the served font (test_webui_model_list.py:574-575, 588-589,
  610-615); text-brief checks 1 to 6, 9 and 10 (10's whole notice and reason statements are proposed gate, above); a
  fingerprint, run id or name repeated with its reason (`repeat_problems`); R-LOAD clusters; the squint test; the
  charts' 2 × 2 or one column.
- **Product judgement** (the skill's §12), checked only at the windows its record names. Decided by the owner, so a
  failure there blocks delivery until the owner revises it: "Test this model ›" in view with a row chosen at
  1850 × 960 and 1550 × 830 (the owner's D1 of 2026-11-24; test_webui_models_page.py:1588); Diagnosis' fold
  (OPS-FIX-N1 (b), adopted by the owner on 2026-11-20); R-HELP's residual cover (F4); D9's fold preference. Not decided
  by the owner, so each keeps the class its test has today and is raised for the owner to keep or drop, a failure
  delivered with its screenshot: Test's Start, job state and Cancel in view at the owner's window (OPS-C10, from an
  internal review); `_PKG_JS`'s and `_BOX_JS`'s first views (test_webui_datasets_packages.py:1321-1326, 1497-1500,
  waived at 1478-1483 and 1629; O9).
- **Wording and tokens**, proposed gate that gates as before (open point O1): options' length, uniqueness and separator;
  `budget_problems`; text-brief checks 7, 8, 11, 12; the 20-word lead; the literal-text escape test; type scale,
  weights and label styles (2053-2070); toast wording and kinds once the helper exists.

## 6. Toasts (LR-T)

The rule is the skill's §9a: a toast only announces an event whose lasting result is already on the page; refusals,
reasons, states, validation, anything to act on later or to copy, anything a read-only viewer must see and anything
that would otherwise be the only record stay inline; three kinds (Done, Away, Unplanned failure); the time is set by
the level (Success and Info 10 s, Warning and Error until closed); one shared helper; queued events only.

**How Gradio 6.30 behaves** (read in the installed package, then run in Chromium at 1280 × 720 on 2026-12-07 with two
throwaway apps; nothing in the repository changed): a toast reaches only the session whose queued event raised it,
and a second browser session saw nothing; a `queue=False` event raises none (`/run/predict` sets no event id), and
`src/webui` has 58 `queue=False` mentions, every timer poll among them; one `.toast-wrap`, fixed at the top right,
424 px wide, two toasts covering x 844 to 1268, y 12 to 239 (row 1's chips and ⚙ Settings); one box per level whose
header shows only the level's word (`title=` ignored); every box `role=status aria-live=polite`, focus never moved;
the message is sanitised HTML with `word-break: break-word`; a level's timer is set only while its group holds one
message and closes the whole group (a 4 s warning followed by an untimed one: both gone at 5.8 s); `duration=0` closes
at once. The app raises no toast of its own today; it shows two of Gradio's: "Connection Lost" (kept), and, because
`gr.mount_gradio_app` defaults `show_error=True` and `app.mount_options()` does not change it, an uncaught handler
exception as a red "Error" toast with `str(exc)` for 10 s; the probe's showed an unredacted server path.

**The owner's premise, and why this proposal declines it for today's warnings and notices.** The owner wrote that
some warnings or notices suit a toast. Every warning and notice the WebUI draws today was checked against §9a's
conditions, and none moves: each states something that stays true while its cause lasts (a missing setting, a chip's
state, the runtime footer's "Slower kernels", a governed caveat), refuses or says why a control cannot act, or must
be seen by a read-only viewer or another operator; a toast reaches only the session that raised it and then goes. So
under this proposal only success confirmations move, and warning-level toasts exist only for events that have no
inline record yet (an Away job that went badly, an unplanned failure). This is put to the O8 review as a question: if
the owner or Codex names a warning or notice that should be a toast, it is classed by §9a's conditions and this list
changes with it. *2026-12-07, the owner's further note: toast messages are usually time-sensitive. §9a now leads with
that test (a time-bound event, done once seen; IBM Carbon, Material, WCAG 2.2.1's example in the skill's sources), so a
warning is a toast exactly when it is such an event, and a warning about a lasting state stays inline whatever its
level. The list above is unchanged by it: no warning drawn today is a time-bound event.*

**Where today's messages go** (the author's proposal under LR-T, settled in LR0's review, O8). Nothing here is built
before O8 is settled. The helper is a shared root (LR2b) with no page call site; each Done toast is wired in the step
that moves its page, after the pilots (LR-E4):

- **Would become Done toasts, their green or grey box removed:** Models Load's "Reloaded." (model_list.py:2679;
  LR3b); the plain stop-done line on Training (LR3a) and Fine-tune (LR4); Test's "The test run started…"
  (test_page.py:3209; its explanation moves to the job line or a help ⓘ; LR4); Test's Register and Note "ok" boxes
  (test_page.py:3320, 3334; LR4); Data locations' bare "Saved" (data_locations.py:744, 750; LR4). Their failures stay
  inline.
- **Stay inline:** every notice, the 15 reasons, every handler refusal, validation; "Saved and in effect" and "Saved,
  not applied yet: …" (a row's state); Sources' "Saved at … The next Get takes them." (a consequence); the footer,
  the chips, job state lines, empty states, governed caveats; Training's failure notice (the record) and the PyG
  fallback (a `notice_block`, LR-D7); Copy's in-place "Copied".
- **New, later:** Away toasts for training, fine-tune, test, download, build, export and import jobs and for a Load
  that finished after the page stopped waiting (model_list.py:2558). They need one queued shell tick, because every
  poll today is `queue=False`; its queue cost is measured first (LR4).

**Checks** (LR-D4), proposed gate items until O8 is settled (the skill's §12): no `gr.Info`, `gr.Warning`, `gr.Success`
or `gr.Error` outside the helper; the level-to-time map (`None` for Warning and Error, never 0); escaping
(`<img src=x onerror=…>` comes out literal); the unplanned failure carries no exception text and `show_error` is off;
after each toast-raising act neither the raising control nor the focused control is under `.toast-wrap`
(`elementsFromPoint`); a walk that ignores toasts still finds every must-know fact as a read-only viewer. Visual
review: wording, position and look.

**Not verified:** Firefox (the probes ran in Chromium only); a hidden tab's expiry (read in the code and Chrome's
documentation, not run); the toast's text size and contrast under the dashboard theme and its Close button's target
size; its placement on the real pages, including whether Training's run bar lies under the top right corner; the
queue cost of a queued shell tick. Outcome lines drawn by the shared renderers carry no live role today (no
`role=status` in renderers.py; 10 such marks across 8 page files), which is 4.1.3's business and goes to the AA
inventory except where LR2b touches them.

## 7. The programme

### LR0: rules and plan (this change)

- **Scope:** the skill and its three references record LR-D1 to LR-D7, LR-E1 to LR-E4 and LR-T as rules a person can
  apply, with every rule they supersede rewritten (§3); this plan; BACKLOG item 102 and the corrected items 99 to 101;
  the documents' indexes. No product code, no tests.
- **Pass condition:** no rule in the skill or its references contradicts another or a decision (R1 to R21 resolved or
  recorded as open, §3.2, §9); the skill reads as rules, the rationale here; the docs tests pass; Codex's review
  accepts it or names what to change, LR-T included.
- **Verified:** `tests/unit/test_docs_index.py` and `tests/unit/test_entry_documents.py` (no test reads the skill's
  text). **Not verified:** anything in a browser.
- **Rests on:** every decision of §2.

### LR1: the test layer

Six small steps, each its own fix under `AGENTS.md` with its own scope, pass condition and review, in this order; the
last one's pass condition is LR1's.

- **LR1a, the classes.** The shared walk's rules split into the skill §12's gate list, visual-review list and proposed
  items (§5.2). A visual-review finding writes a report entry (stop, screenshot, a diff against the base revision's
  screenshot, the rule) that goes with the delivery; nothing is dropped. *Pass:* every rule of the walk is in exactly
  one of the skill's three lists; a self-test shows a visual-review finding written to the report and not failing, a
  gate finding failing, and a proposed item failing as today with its finding named provisional.
- **LR1b, independent verdicts** (LR-E2). The walk may share marks and primitives (line boxes, a box's own scroller),
  but its verdicts come from hit tests, real Tab, real wheel and key scrolling and real clicks; it never calls `cutOf`
  or `fadeAt` for a verdict. The harness's missing `__FADE_VAR__` substitution (test_webui_shell.py:3861-3872) is fixed.
  *Pass:* no verdict reads a product mark or measure (a test over the walk's source allows only the marks and primitives
  it names); each rewritten rule has a broken variant that fails and a usable one that passes.
- **LR1c, the relations.** Relation checks for the shape rules: **adjacency** (a dimmed control's `aria-describedby`
  target drawn, worded, next in reading order, and in view with it or brought into view by its phrase),
  **reachability** (every fact visible or one activation away), **scroll** (each region reachable, cued in its own
  axes, keyboard operable, never trapping focus, no same-axis nesting), **next step** (the primary action and its line
  seen together when either is brought into view). *Pass:* each relation has a broken variant that fails and a usable
  one that passes; at `c52db25` the documented false failures, a reason moved under its button (UI-SW-ER3 C), a usable
  drawer arrangement (Codex's 36c4f4d item 3) and Order wrapping whole under wider type (`_TOOLBAR_JS`), no longer
  gate and appear in the visual-review report where their shape differs.
- **LR1d, the new gate rules.** Reading order of a control and its hint; WCAG 2.5.8's target size with its exceptions
  (a target spaced clear of others, an equivalent control, an inline link in a sentence, the browser's own); a fold or
  Details toggle keeping input, selection and focus; nothing sticky or fixed over the focused control; units read from
  the renderer's markup (R9); slivers judged by geometry under the fade and the edge cue alike (browser.py:1101-1102
  removed). As proposed items, held as §5.2 says until decided: a line led by closing punctuation (O2) and §6's toast
  checks (O8). *Pass:* each rule has a broken variant that fails and a usable one that passes; at `c52db25` it reports
  BACKLOG 101 (the import body's sliver, in IBM Plex) as a gate finding, BACKLOG 99 (a header line led by a comma) in
  the class O2 settles, and no longer reports 100 (a) (a sentence's tail counted as a run's fact).
- **LR1e, the conditions.** §5.1's conditions as walk stops, one factor at a time with its one crossing, on the three
  pilots' pages and states first. *Pass:* each condition is produced as §5.1 says and named in its stop; how 200 % text
  is produced in Chromium (O4) is answered or reported as not produced.
- **LR1f, the pins.** The pins of §5.2 restated by class, file by file: shape pins become visual-review reports, never
  deleted silently; product judgements stay at the windows their records name, in the class the skill's §12 gives.
  *Pass:* each moved pin is named with its file and its class; none is removed without its report entry.
- **LR1's pass condition** (after LR1f): on `c52db25`'s product code, unchanged, the new layer reports BACKLOG 99 and
  101 as LR1d says, and for 100 (b) it reports Compare's region nested in `#shep-mp-detail-bd` (in IBM Plex and DejaVu
  Sans alike) and judges the Results table's sideways frame by the skill's §2 conditions from the browser (its cue as
  drawn, keyboard reach, the row's identity when scrolled), whatever that verdict is; the documented false failures
  are gone from the gate; the walk's findings at `c52db25` are listed before and after, each change of class
  explained, among them those the same Models stops hold today (`sep-end`, 14 to 17 a walk; `help-on-page`, 1 to 3 a
  stop; and, in IBM Plex, `chain-break`, 3 to 5 a walk), each either a gate finding with the step that fixes it or
  reclassed with its reason.
- **Verified:** Chromium (Playwright's bundled build). **Not verified here: Firefox**, which is not installed in the
  author's environment, where nothing may be installed. The gate's verdicts use only Playwright's cross-browser API
  (no Chromium-only protocol calls), and LR1's delivery gives the command that runs the Firefox stops; they run where
  Playwright's Firefox is installed (Codex's review host or the owner's machine), and until a run is recorded every
  delivery says "Firefox: not run". Chromium has no text-only zoom, and its font-size setting does not scale today's
  px sizes; how 200 % text is produced there is LR1's first question (O4).
- **Rests on:** [LR-D4](#lr-d4-test-classes), [LR-D6](#lr-d6-zoom-and-wcag), [LR-E2](#lr-e1-to-lr-e4-engineering-constraints).

### LR2: the shared roots

Each item is a small fix of its own, judged by LR1's gate on the pages and states it touches.

- **LR2a, text roles in `renderers`** (LR-D1). `_BOUND`'s date-time branch closes with the trailing `[.,:;)]` and lets a
  date and its time part between them (renderers.py:317-325); `package_html(after=)` (1893-1907) and `_place_bound`
  (1148-1157) close the same way and `after` retires; `run_words_html`'s `nowrap` last fact (2059-2072) and
  `whole_words` (363-370) become units with token pieces; `ident_html` (254-262; `.shep-ident`, style.py:725-728) wraps
  outside lists, options and chips; a token piece wider than its box breaks inside it as a last resort (`code.shep-tok`,
  style.py:1015-1016). The page copies of these (models_page.py:1082-1087; model_list.py:1431-1434, 1797-1813) and
  Compare's `_TOKEN_BREAKS`, `_run_id_html` and `_breakable` (results_segment.py:1218-1240) are left to LR3b, which
  deletes them as Models moves onto `_pieces` (LR-E4). The same comma pattern at model_list.py:2147, 2275, 2310,
  test_page.py:1210 and diagnosis_card.py:980 goes with the shared closing. *Regression:* BACKLOG 99's header swept from
  200 to 700 px wide in Plex and DejaVu (the audit's repro: 104 and 142 comma-led widths as shipped, none with the comma
  inside the unit); test_webui_renderers.py:1912-1939 and test_webui_models_export.py:373-385 rewritten to "date and
  time together where they fit; no line led by punctuation".
- **LR2b, notices and toasts** (LR-D2, LR-D7, LR-T). Producers return parts: handler refusals (operator_access.py:180-186,
  as Training, Fine-tune and Diagnosis draw them), footer issues (version_checker.py:166-215), the listing problem
  passed as a plain string (training_console.py:1442-1443, through `_as_notice`'s plain-string path,
  renderers.py:1059-1062), registry problems; the 13 per-call character cuts retire. Notices carry their live role
  (4.1.3). *The toast part, only once O8 is settled:* one toast helper (kinds, levels, times, words, escaping) with no
  page call site, each Done toast of §6 being wired in the step that moves its page (LR3a, LR3b, LR4);
  `show_error=False` in `app.mount_options()` with a wrapper that turns an unplanned exception of a queued handler
  into the fixed-words error toast and logs the cause; a `queue=False` handler catches and draws inline;
  `.toast-wrap` placed once by the shell, measured on the pilots, and added to the Gradio-internal inventory with its
  test; toasts carry their live role.
- **LR2c, the overflow strategy** (LR-D2, LR-E3). Words beside a control drop whole under its group by CSS first (a
  wrapping row whose last item is the words); the shared `besides()` (shell.py:1732-1796) stays only where CSS cannot
  express the choice and then covers every container, so the flex bases, the `:has(.shep-why-line)` predicates,
  model_export's slot chosen in Python with `.shep-pk-beside` and `.shep-pk-ftline` (style.py:1688-1694), the Models and
  Diagnosis foot grid areas (models_page.py:2363-2401; diagnosis_panel.py:4607-4621) and Data locations' measuring
  script go as their pages move. A group alone wider than its line stacks inside itself (Search above its box with
  Clear on the box's line; actions one a line, primary first), by flex-wrap where it can, else by the pass's mark as
  `CHOICE` is set. Height folds secondary content (`style.FOLD`, `FOLD_PART`): a foot's and the footer's technical
  layers, each consequence line kept; an action foot may scroll with its content under the Next-step relation.
- **LR2d, scroll and cue** (LR-D3, R13, R20, R21). `cutOf` gains the text-line cut (shell.py:1502-1530, beside its box
  rule `boxTop`, 1474-1486, with `shows()` and `lastLine`, 1319-1358) and the "control and its state line" unit tied by
  `aria-describedby` or `data-for` (BACKLOG 101; Codex's 36c4f4d item 1). One table frame (`.shep-tbl-wrap`,
  style.py:1207-1212) in the skill's two forms (§2), because a frame that scrolls sideways is its sticky header's
  scrollport (CSS Overflow 3), so that header can never stick to a region outside it: a table that fits its width lies
  in its area's region, its frame scrolling neither way, its header sticky to that region; a sideways table scrolls
  sideways in a frame with no height cap and a header that is not sticky, or, side by side where its headers must stay
  in view as it is read down, its frame is its area's one vertical region with the header sticky in it. Either way the
  frame is focusable, its cue set by the pass, its row identity kept, its name column pinned only under §2's terms; the
  sticky header's room moves into the pass from model_list.py:2783-2795; `NOT_REGION`'s `.shep-rs-*` go
  (shell.py:1294-1295). The pass also observes `toggle` events.
- **LR2e, the footer summary** (LR-D2). `app._runtime_footer` (app.py:72-102) joins every issue into one mark
  (96-99): instead, an issue that limits what the reader can do keeps its consequence line, the others merge into
  one summary naming their kinds with a way to view each, and versions and exception text go under its Details.
- **LR2f, cascade layers** (LR-E1). One explicit order for Gradio's unlayered CSS, the shared CSS and the page CSS,
  introduced on the pilots' pages only, with their behaviour compared under §5.1's conditions before and after; no
  count of `!important` as a goal. If the order cannot be held, the step reports why and the pilots go on without it.
- **LR2g, the shell at 320 CSS px** (LR-D6). The frame, the header (chips, area switch, tabs) and the footer reflow
  at 320 CSS px wide with no sideways page scroll, and nothing sticky or fixed takes most of a 320 × 180 window;
  `STACK_FLOOR_WIDTH` stops being a draw floor for each page as it moves (LR3, LR4); the walk's stacked `floor` branch
  and test_webui_shell.py:6817-6823 are rewritten.
- **Pass condition:** each item's regression reproduces its defect first and passes after; LR1's gate is zero for the
  touched pages and states under the conditions the item touches; no page-specific code is added.
- **Verified:** Chromium, the unit tests of each renderer and helper. **Not verified:** Firefox, until the Firefox
  host runs; real CJK fonts beyond the host's.
- **Rests on:** [LR-D1](#lr-d1-text-units), [LR-D2](#lr-d2-what-gives-way-first),
  [LR-D3](#lr-d3-sideways-scrolling-in-tables), [LR-D7](#lr-d7-trainings-two-banners), [LR-T](#lr-t-the-owners-toast-request),
  LR-E1, LR-E3.

### LR3: the three pilots

Each pilot is judged at §5.1's stops (one condition at a time against the baseline, with its one crossing) by LR1's gate
only, its visual-review report delivered with screenshots and diffs, and the special cases it replaces deleted in the
same step. **LR4 starts only after the owner has looked at the three pilots' screenshots** and accepted them or said
what to change.

- **LR3a, first-run, unconfigured Training.** Exercises: the workspaces notice in the facts slot
  (training_console.py:1433-1477, 5533-5537); the listing problem (1442-1443); the failure and PyG-fallback banners
  (2001-2073, 2038-2047, 4848, 5663-5679) moved to `notice_block` with their severity kept, and a short in-place line at
  Start allowed ("This training will run slower"); handler refusals with the Ref inline (3299-3357); the run bar's
  groups (5522-5527) and its actions with their phrase (`.shep-grp-wrap`, 4819-4833, 5617-5622), R-38's one-line form
  (5552-5566) as visual review; the Continue drawer's `nowrap` row (5744-5745); the base form's grid (339, 5778-5789);
  the check row (5756-5767); D8's read-only phrase; the stop-done line as a Done toast, if O8 settles it so (§6).
  *Pass:* Start, Continue… and Stop reachable and uncovered, each with its reason adjacent by data; the cause said once
  with its next step visible and its technical part under Details; the failure notice red at body size; the backend's
  allow and refuse tests unchanged and passing; Parameters and the run view keep their floors. *Deleted:*
  training_console.py:5522-5527, 5597 (copied group and button rules), 5619-5621, 5641-5643, 5714-5715 (its own reason
  forms), 3299-3313 (`notice_html`) once refusals come in parts, 5778-5789 and `NUMBER_GRID_LABEL` (replaced by
  `.shep-field-grid`), 5760-5767, the banners' markup and CSS; test_training_page.py:4292-4305 and
  test_webui_shell.py:3108-3111, 4849-4854 to visual review.
- **LR3b, Models search and detail, Results and Compare.** Exercises: the tools bar's search group
  (models_page.py:2332-2342; model_list.py:3792-3816) with Order wrapping whole and the declared stack; the detail
  header built by `model_name_html` (BACKLOG 99); the export aside's best-weights line (package_panel.py:1050-1076; 100
  (a)); the E.7 foot with Load's reason and Export's phrase (models_page.py:2356-2401); Results and Compare through the
  one table frame, Compare added to `models_states.VIEWS` (tests/fixtures/models_states.py:268-289), its value folds
  re-cued by the pass (BACKLOG 100 (b)), each table in the one of §2's two sideways forms it needs (the frame with no
  sticky header, or the frame as the detail's one region); the optional columns; Load's "Reloaded." as a Done toast, if
  O8 settles it so (§6). *Pass:* as LR3a's relations, with every column's fact reachable, the row identity known when
  scrolled sideways, one vertical region in the detail. *Deleted:* models_page.py:2342, 2444-2445, 2362-2396, 2426,
  1082-1087, 2499-2502 (the shade cue), 2544-2557 and 2628-2629 (Compare's bounded box), 2443 after review;
  results_segment.py:1435-1476 and 1218-1240; model_list.py:1431-1434, 1797-1813; shell.py:1294-1295; browser.py:1171,
  1187; test_webui_model_list.py:809-814, test_webui_models_page.py:3768-3770, 4151, 4155, 4160 to visual review;
  test_webui_shell.py:3931-3935 rewritten.
- **LR3c, Datasets › Import package….** Exercises: the body `#shep-ds-pkg-body` as the one region
  (datasets_packages.py:1155-1191) with the sliver at its edge (BACKLOG 101); the results box and its state line
  (586-645) as one unit under footers of 0 to 4 lines; the package table's frame (410, 1612); the transfer row and
  results groups (520-537) with the page-made unit around `token_html` (536) and `_gui`'s place (344-347, 378); the
  footer note with both footer classes (1189-1190); the duty line (package_panel.py:186-192). *Pass:* no line cut
  at the edge under either cue; the box and its state line seen together when either is scrolled to; Go and Cancel
  reachable. *Deleted:* datasets_page.py:1147-1148; datasets_packages.py:1567-1589, 344-347, the unit at 536;
  style.py:1688-1694 and model_export.py:349-354; package_panel.py:683-689 and its wrappers at 952 and 1064; the
  reorder rationale at datasets_packages.py:586-590 if the shared unit makes it redundant;
  test_webui_datasets_packages.py:1340-1343 to visual review, and the `first_view` waivers (1478-1483, 1629) for the
  owner (§5.2); the RUNTIME_FOOTERS stand-in (1352-1390) moves to the shared walk.
- **Verified:** Chromium under the whole matrix; Firefox only if the Firefox host has run. **Rests on:** every
  decision of §2; the owner's acceptance of the pilots' screenshots.

### LR4: rollout and deletion

- **Scope:** page by page, each its own small step: Fine-tune, Test, Diagnosis, Settings › Runtime, Settings › Data
  locations, the Datasets page's other views, and the shell. Each moves to the shared components and deletes, in the
  same step, the overrides the audit listed: headings' `anywhere` (datasets_page.py:1079; diagnosis_panel.py:4522);
  Fine-tune's ident (finetune_page.py:1874); the Datasets tag (datasets_page.py:1066); Data locations' `nowrap` reason
  and fixed columns (data_locations.py:1077-1128); the folded Diagnosis card's undoing of the unit
  (diagnosis_panel.py:4642-4644); right-aligned reasons (diagnosis_panel.py:4455-4460; finetune_page.py:1786-1789); the
  Test note form's second region (test_page.py:3430); the help bubble's own cue (help.py:867-870) onto the shared one;
  the six literal " · "; about 15 page `nowrap` dates; four hand-built lock lines; the remaining character cuts; the
  boxed notice variants once unused; one Run → Checkpoint arrangement for Training, Fine-tune and Test. Then, if O8
  settles them so: the Done toasts of Fine-tune, Test and Data locations (§6), each with its page, and the Away toasts
  on one queued shell tick, its queue cost measured first; the inventory of the AA criteria this round did not verify;
  `STACK_FLOOR_WIDTH` retired as a draw floor everywhere.
- **Pass condition:** for each page, LR1's gate zero under the conditions its change touches, its visual-review report
  delivered, its listed special cases gone, and no page override left for a rule a component holds.
- **Not verified, at the end of the programme unless done:** whole pages and flows against every AA criterion (so no
  "AA conformant" claim); Firefox where no run is recorded.
- **Rests on:** [LR-E4](#lr-e1-to-lr-e4-engineering-constraints), [LR-D6](#lr-d6-zoom-and-wcag), LR-T.

## 8. Amendments to the audit's proposal

The audit proposed a fix before the decisions; these change it.

1. Its ladder (§4.0) is a default, not a sequence: width runs short, stack; height runs short, fold technical or
   secondary content or let the action area scroll; nothing being read or operated folds, and no input, selection or
   focus is lost.
2. Sideways scrolling covers tables that compare columns and true two-dimensional content (charts, maps, the graph when
   needed), not "data tables only".
3. "And N more" in a list of warnings is replaced by a meaningful summary that names the kinds.
4. Text units: Compare has no exception; an ident outside lists wraps instead of cutting; a date and its time may
   part; where the audit said "nowrap only where a measure shows it fits", CSS that wraps when the unit does not fit
   comes first.
5. "The phrase never wraps" (its §4.4) is replaced by the skill's §2: beside while one line holds both, else under the
   group, wrapping at its spaces only when its own line cannot hold it.
6. "The walk calls the product's own measures" (its §4.5, §5.4) is limited by LR-E2: shared primitives, independent
   verdicts.
7. Its "drop `_BOX_JS`'s first view" and "restate `_PKG_JS`'s" are product judgements for the owner, not decided.
8. Its new gate items add focus, input and selection kept on a fold or toggle; no loss under reflow, zoom or text
   spacing; reading order; target size by WCAG 2.5.8 with its exceptions; and, proposed with LR-T (O8), a toast over a
   focused control.
9. Its pilot variants use §5.1's conditions (the full spacing set, not +0.04em alone); no AA claim.
10. Training's banners move to `notice_block` (decided), severity kept and backend rules unchanged, with a short
    in-place line at Start allowed.
11. Its decisions 1 to 6 (§7) are closed by LR-D1 to LR-D7; LR0 also writes LR-T and LR-E1 to LR-E4 into the skill.
12. `@layer` (its X4) is conditional and measured by the pilots' behaviour.

## 9. Open points

Decision-related points the decisions do not settle; each is raised with Codex's review of LR0 or at the step named.

- **O1, wording and token tests.** LR-D4 names two classes; the existing wording, budget and escape tests keep gating
  as they do today, listed in the skill's §12 as proposed gate items, not settled ones. To confirm.
- **O2, four proposed gate items:** a line led by closing punctuation (the owner reported BACKLOG 99); `edge-heading`;
  the chart floor (`PLOT_MIN_HEIGHT`; the skill calls its other chart numbers guidance and its 2 × 2 or one-column
  arrangement visual review); and a notice's or reason's whole statement drawn twice on one screen (`notice-repeat`,
  `reason-repeat`), since LR-D4's six gate kinds name no repeat and LR-D7 softens "once". The skill's §12 lists them as
  proposed: until decided the code holds them at zero and a finding of one is named provisional. Every other repeated
  fact is visual review, delivered with its reason. To confirm.
- **O3, the size of the 320 px reflow.** It supersedes the stacked 864 px floor (OWN-SW5) on every stacked page, not
  only the pilots. This plan carries it in LR2g (the shell), LR3 (the pilots) and LR4 (the rest); until a page moves,
  its code keeps the old floor.
- **O4, text enlargement and px font sizes.** Every `font-size` in style.py is in px (66 declarations), so a browser's
  default-font-size setting does not scale them; only page zoom and Firefox's text-only zoom do. Whether text
  enlargement must follow that setting (rem) is open, and so is how LR1 produces 200 % text in Chromium.
- **O5, two scroll layers under 720 px tall.** A side-by-side window under 720 px tall is drawn as at the floor and the
  page scrolls around its areas' regions: two layers. Check against LR-D3's "no ambiguous layers" at LR1's stops under
  720 px tall (1280 × 640 among them); the skill marks the case as open (§1.1, §2). The stacked arrangement, the
  320 × 180 reflow included, has one layer: the page scrolls and no area's region scrolls inside (`style.py`'s stacked
  rules), Compare's box excepted until LR3b.
- **O6, rarely changed fields in a drawer.** LR-D5 keeps the main fields people change in view; it does not say
  whether rarely changed fields may fold behind the drawer's one Details.
- **O7, dense forms (R16).** `.shep-form-dense` stays a fixed style of the forms that declare it; no decision.
- **O8, LR-T.** The toast rule and §6's list of Done toasts are the author's proposal for the owner's request, not yet
  agreed with Codex; nothing of it is built before it is (LR2b's toast part, the pilots' and LR4's Done toasts). The
  review is asked to confirm or answer §6's reply to the owner's premise: no warning or notice drawn today becomes a
  toast. The position of `.toast-wrap` is unmeasured.
- **O9, first views.** `_PKG_JS`'s and `_BOX_JS`'s first-view requirements: the owner keeps or drops each (§5.2).
- **O10, the footer's exception text.** The runtime footer applies no redaction, including its own failure line
  (`f"… ({exc})"`, app.py), and read-only viewers see it; whether a server path can appear there is not determined.
  LR2b's toast wrapper fixes only the toast path; LR2e puts the text under Details but does not redact it.
- **O11, the served font.** The served IBM Plex is a Latin subset of about 230 glyphs; → ✓ ✕ ▸, the non-breaking
  characters and the monospace come from each computer's system fonts, and `font-display: swap` draws the first frame
  in a fallback (from the research pass; not re-checked here). The matrix's fonts (§5.1) cover the fallback only in
  part.
- **O12, what the audit did not determine:** the real width of `#shep-mp-detail-hd h2` at the owner's windows; which
  of two causes produced BACKLOG 101's 2 px pass and walk disagreement; whether 100 (a)'s finding broke at
  "stay / here." or before `Details ›`; real CJK rendering and browser zoom; and whether latent cases (Training's phrase
  counted as `split-group`, Settings' lock note beside its groups, Test's note form and body overflowing together,
  the family graph's pan, the "."-led place lines) occur in walked states. LR1's walk answers most of them.
