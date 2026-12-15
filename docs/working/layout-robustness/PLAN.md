# Layout robustness: the rules and the programme (LR0 to LR4)

*2026-12-07. LR0 was written on `wt/lr0`, branched from `c52db25` (the pushed head of `claude/datasets-pipeline`), with
the fourteen confirmed findings of its first review answered, and reviewed by Codex. The owner's supplement of the same
day, agreed with Codex (LR-S, §2), settles that review, LR-T and the open points O1 to O12 (§9). Status: **LR0b
written** (the skill, its references and this plan brought in line with LR-S, on `wt/lr` from `46d1e9c`); **LR1a and
LR1b done** on `wt/lr` (the walk's rules and the wording tests in the skill's two classes, review findings written to a
report; the walk's verdicts independent of the layout pass's marks, `tests/fixtures/review.py`,
`tests/unit/test_webui_walk_independence.py`); **LR1c and LR1d done** on `wt/lr` (the relations and the new gate rules
read from the browser, with the scroll relation, the folds and the reflow by real keys, wheel, clicks and resizes;
BACKLOG 101 a gate finding, 99 in visual review with its root, 100 (a) no longer reported; §6's toast checks a named
hook until LR2b); **LR1e done** on `wt/lr` (§5.1's conditions as walk stops, each named with how it was produced,
`tests/fixtures/conditions.py`; 200 % text by the browser's own setting in Chromium's full build; the stood-in footer in
the shared walk; the pilots walked once at base, the served font's coverage and O12 recorded in
[`LR1_CONDITIONS.md`](LR1_CONDITIONS.md)); **LR1f done** on `wt/lr` (the page tests' pins restated by class: shape pins
reported as visual review, inline wording pins as copy review, the owner's first-view decisions kept as gates,
[`LR1_PINS.md`](LR1_PINS.md)); **LR2 built** on `wt/lr` (2026-12-07 and 08; §7's LR2 items, each with its dated note:
LR2a, LR2b, LR2e and LR2h on `wt/lr-roots`, LR2c and LR2d on `wt/lr2cd`, LR2g with G1 and G2, the job output tail
and the service log on `wt/lr2g`, merged in `432887a`; LR2f tried and not built; the integration's fixes after it);
LR3 and LR4 not started, from start head `46d1e9c` on `claude/datasets-pipeline` (worktree branch `wt/lr`). Nothing
here is accepted by the owner; no product code changed in LR0, LR0b or LR1a to LR1f.*

The owner and Codex decided on 2026-12-07 how the WebUI's text and layout are to hold up under any font, name,
zoom, language or panel width, instead of being patched page by page. This plan records those decisions and the
owner's supplement to them (§2), says where each now lives in the skill and which code it supersedes (§3), and orders
the work that builds them (§4 to §8). The rules themselves are the skill's:
[`.claude/skills/webui-design/SKILL.md`](../../../.claude/skills/webui-design/SKILL.md) (its ids LR-D1 to LR-D7, LR-E1
to LR-E4, LR-T and LR-S are this plan's). `AGENTS.md`'s rules on the scale of a fix come first for every step, as LR-S
applies them to this programme (§4).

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
classification rule too, so the messages that suit a toast are handled under one rule." The author's first rule for
it (LR0) was reviewed by Codex and replaced by the owner's supplement (LR-S, below; O8 closed): the skill's §9a and
§9b, this plan's §6.

### LR-S: the owner's supplement (2026-12-07, agreed with Codex)

The owner confirmed it after Codex reviewed LR0; it is binding, and where it conflicts with an earlier line of this
plan, the skill or its references, it wins, and LR0b corrected those documents so that no two rules conflict. The
owner wrote it in Chinese; this is a close English summary, section by section, with where each part now lives.

- **Scope and principles.** Work continues on the working branch, its real start head recorded (`46d1e9c`), with no
  later work withdrawn to match it. The author changes the documents, shared components, wiring and tests this
  programme needs and checks them itself. No merge to `main`, no deployment, no change to GB10 or the A/B slots, no use
  or change of the existing real data or models. The existing notification, job-state, form, settings and layout
  mechanisms are reused, new capability is added to them, and the special case a shared mechanism replaces is removed,
  with no second presentation or state pipeline. Wrapping and reflow that native HTML and CSS can do are left to the
  browser; shared measuring only where truly needed, never an engine that measures text glyph by glyph or moves
  elements back and forth. No fixed pixel, fixed ratio or "this window has so many columns" to please a test; WCAG's
  standard test conditions and the usability requirements stay. Everyday engineering choices, how an authorized rule is
  built and defects in scope are the author's, done and recorded without waiting on the owner item by item (§4).
- **Toasts and the page's messages** (skill §9a; §6 here). Classified by purpose, not by the word "warning": event
  feedback, lasting state, operation guidance, technical detail. Three presentations: toast only, page only, toast
  plus the page's state. Must-know information never only in a toast; not every success becomes one; clear in-place
  feedback may stay. When both are used they divide the content (the toast: the event, its impact, where to look; the
  page: the subject, state, cause, next actions, Details), from the same job record or structured message. Success
  and Info 10 s as the project's default, Warning and Error until closed; one notice per job state change; no focus
  taken, nothing in use covered; no change to permissions or to what counts as success. One shared entry point over
  Gradio's own toasts; notices for jobs that changed elsewhere from the existing job state; a queued check measured
  first; if it cannot be made reliable, the page state stays correct and the limit is delivered.
- **Unexpected errors and internal paths** (skill §9b; §6 here). No raw exception text in a toast, the footer or
  Details, and moving it into Details is not redaction; the existing safe-message and log mechanisms reused; paths the
  reader may view and set in Settings stay shown; expected validation failures keep their specific guidance. The fixed
  words "Nothing on this page changed." are withdrawn; where the outcome cannot be confirmed the UI may say the
  owner's words 「處理時發生未預期錯誤。請查看工作狀態或重新整理，以確認結果。」, in the English UI "Unexpected error while
  processing. Check the job state or refresh the page to confirm the result." (the author's rendering), with no
  automatic retry and no unconditional "try again".
- **The open points O1 to O12** are closed (§9).
- **Process** (§4, §7). LR0b syncs the rules, then LR1 starts without further questions. LR1a to LR1f and the LR2 items
  pass the author's self-check without separate external review. Three pilots, then one checkpoint A (to Codex: the
  shared roots, the test classes, the toast and status wiring, the regression evidence; to the owner: before and after
  screenshots, short recordings where needed, the trade-offs to judge); while it waits, only work that needs no visual
  decision, and no site-wide visual rollout. LR4 after the owner confirms the pilots' direction, page moves and
  deletions in the same stage, then checkpoint B. External review only at A and B; an earlier report only with evidence
  that would overturn the plan.
- **Self-check and delivery** (§7's checkpoint delivery list; the skill's §12 for this programme's deliveries).
- **Done means:** the shared mechanisms hold normal changes of content and display, messages are divided clearly, the
  old special cases are actually retired, and the tests tell a usable result from an unusable one; not more rules, and
  not a suite that is green only on the surface.

### LR-S2: the owner's second supplement (2026-12-08, agreed with Codex)

The owner's answer to checkpoint A's open questions. Words alone could not show the effect, so the owner had Codex draw
a concept mock-up (「模擬界面」) and judged from it together with Codex; the owner notes that the mock-up may be imprecise
and lead to a wrong judgement, but that the basic design principles below are detailed enough, and asked to be told of
any conflict with the existing layout and typography skill (the three found, and how they are reconciled: the end of
this section). Codex: the owner has seen the concept sketch and agrees with the direction below; that is agreement to
go on building in this direction, and the real layout and feel are still for the owner to accept in person, from real
screenshots, once the three pilots are done (「實際版面與使用手感，仍須在三個試點完成後，由使用者看真實截圖並親自驗收」). It
supplements the LR plan and opens no second layout system. It is binding, and where it differs from an earlier line of
this plan, LR-S, the skill or its references, it wins. The owner and Codex wrote it in Chinese (kept verbatim with the
planner's records); this is a close English rendering, section by section.

1. **Overflow on pages not yet moved, in the interim.** The state may exist for a time while the work goes on; it is no
   reason to stop other shared fixes or to ask the owner page by page. But "all the content can be scrolled to"
   (「所有內容都捲得到」) is not enough to mark a page done.
   - Problems inside the three pilots' scope are fixed before the pilots are delivered; each other page's is mapped to
     LR4 and tracked explicitly.
   - Ordinary forms, explanations, search bars and "label: value" content wrap or stack with the room they have
     (「隨可用空間換行或上下排列」); a whole-page sideways scroll is not the remedy for ordinary content pushing a panel
     wide.
   - A data table that truly must keep its columns' relation may keep the agreed local sideways scroll (LR-D3), with its
     cue and keyboard operation.
   - Fixed from the shared containers, text units and arrangement rules; never closed by hiding content, shrinking text
     or stacking per-page overrides.

   Acceptance looks at whether the content still belongs to a clear region, the text is readable, the controls operate
   and the full information is reachable; a normal wrap or a stacking is not a failure.
2. **Narrow and short windows: a compact navigation first.** A header that keeps squeezing the main work is not
   accepted (「不接受頁首長期擠壓主要工作內容的狀態」). The pilots adopt a compact navigation first; normal widths keep
   today's navigation, picked directly.
   - Where room is short, the area and page switches may collapse into a compact menu; the normal state's full
     explanations and the settings entry may fold within reason.
   - The current area, page and Prepare / Evaluate stage stay identifiable. Why an operation is refused, and an
     important state that needs action now, stay visible where they concern, never all hidden in the menu.
   - The compact form uses the existing selected state, switch events and permission mechanism: another presentation of
     the same navigation (「同一套導覽的另一種呈現」), with no page state of its own and no switch request sent twice.
   - Changing form keeps the current page, input and job state; a reflow never resets a form or loses focus.
   - The wide form keeps the agreed grouping, `Datasets | Training Fine-tune | Test Models`; wrapped or compact, no
     separator is left alone at a line's start or end.

   Acceptance: the reader knows where they are, finds the way to switch, and has room enough for the work in hand. No
   share of the window for the header and no least content height is a pass line. The concept sketch is not a finished
   spec to copy point by point.
3. **Short windows: a fade only, no chevron.** "Every region must show a chevron" is no longer a hard condition
   (「不再把『每個區域都必須出現 chevron』當成硬性條件」); whether the fade is enough is judged by real discoverability and
   the result of operating it.
   - The shared scroll-cue mechanism stays; where a clearer cue is needed, a scrollbar or an arrow drawn along the
     existing edge may be used.
   - No whole line's height is reserved for the cue, and no field is compressed to fit an arrow
     (「不為提示另外保留一整行高度，也不為了塞入箭頭壓縮欄位」).
   - The cue never covers text, an operable area or the keyboard focus. An arrow that can be clicked has a clear
     accessible name and keyboard operation.
   - At the bottom, with nothing left to overflow, or when the content changes, the cue reflects the real state and
     never implies content that does not exist.
   - Systems may hide scrollbars automatically, so "a scrollbar is set" never proves the reader can tell it scrolls.

   Automated checks prove that the content is reachable, scrolling works, and the focus and the main operations are not
   covered; whether the cue is intuitive stays with the owner, judged from real screens.

**Shared rules for the build and its self-check:**
- Fixes are made inside the existing shared components; once the callers move, the special cases they replace retire
  naturally. No parallel navigation, no parallel settings, no second set of measuring rules.
- No fixed pixel, fixed ratio or screenshot-difference percentage is an acceptance threshold. The build may use the
  CSS sizes and breakpoints it needs, but must be able to explain each by its content's need, never the other way
  round, bending the product to pass a number.
- The scenarios stay: the normal working window, narrow and short windows, enlarged text, long names, Chinese and
  multi-line warnings. The existing sizes are samples, not the only screens supported.
- Tests verify real operation and content relations, and avoid hard-coding a specific line count, an arrangement
  direction or whether a symbol appears (「避免把特定行數、排列方向、是否出現某個符號寫死」).
- A new regression is never renamed a "visual trade-off" (「視覺取捨」) to skip it; a purely aesthetic preference keeps
  its screenshots, for the owner to decide.

**The work and the next delivery.** The necessary shared integration goes on, and the three pilots: (1) first-run,
unconfigured Training; (2) Models search and detail, with the related problems LR3b already covers; (3) Datasets'
import panel. Small fixes are not stopped for external review one by one. Once the three pilots are done, self-checked
and their regressions handled, checkpoint A is delivered at once, with LR-S2's screenshot rules (§7, checkpoint A).
After the pilots the owner first looks at real screenshots; as before, LR4's site-wide rollout starts only once the
owner confirms the pilots' direction. Passing automated tests is neither the owner's acceptance of the screens nor the
GB10 acceptance on the real machine.

**Three conflicts with the skill, and how they are reconciled** (the owner asked to be told; reported to the owner
2026-12-08):

- **(A) H01's chevron band** (the skill's §2, R-CUE: at its top state a region gives up a band under it that holds the
  chevron) is retired by §3: no row is reserved for a cue, and no chevron is required. *(As built, LR2j's review,
  Q-BAND-1: the chevron and the least band H01 kept for it are retired; the room a content rule's cut gives up at a
  region's top state, D4's lone title among them, stays as blank room under the edge cue until the region scrolls:
  checkpoint A, question 10.)* The shared fade and edge cue
  stay; where a clearer cue is needed, the region's own scrollbar or an arrow along the existing edge that covers
  nothing; the cue follows the real state (gone at the bottom, gone when nothing overflows, updated when the content
  changes). Built by LR2j (§7).
- **(B) The navigation.** The skill's "tabs wrap whole" (`overflow_behavior="wrap"`) and its §11's "keep page
  navigation in `gr.Tabs`" stay for normal widths; where room is short, the same navigation (the same `gr.Tabs`, their
  selected state, change events and permissions) is presented compactly (§2): no `gr.Sidebar`, no second navigation,
  no second page state, no switch request sent twice. The header is shared by every page, so it is built in the shared
  shell and judged on the pilots' pages (LR2i).
- **(C) The tests** check operation and content relations, not a line count, an arrangement direction or a symbol's
  presence (the shared rules above); visual preferences stay screenshots for the owner, and a new regression is never
  renamed a visual trade-off.

## 3. Where each rule now lives

### 3.1 The new rules

| Decision | Skill | Enforced by | Built in |
|---|---|---|---|
| LR-D1 text roles | §2 Text roles, §5, §8 | `renderers.bound_html` (`_BOUND`), `token_html` (`_pieces`), `ident_html`, `fit_option`, `middle_cut` | LR2a |
| LR-D2 giving way, warnings | §2 When room runs out, §6 | the shared layout pass (`shell.py`: FIT, FOLD, the cut), `notice_block`, the runtime footer | LR2c, LR2e |
| LR-D3 scrolling | §2 scroll regions and sideways frame, §8 | `.shep-tbl-wrap` and the cue pass | LR2d |
| LR-D4 test classes, with LR-S O1 and O2 | §5, §7, §8, §12 (gate; visual review, copy review included) | the shared walk (`tests/fixtures/browser.py`); the wording tests' report | LR1a to LR1f |
| LR-D5 Details in drawers, with LR-S O6 | §1.5 | `notice_block`'s Details; each drawer | LR3, LR4 |
| LR-D6 WCAG 2.2 AA, conditions, with LR-S O3 to O5 | §1.1, §2, §10, §12 | the walk's conditions; the shell's frame at the window's own size (`style.FLOOR_WIDTH` only says where side by side is tried; `STACK_FLOOR_WIDTH` retired in LR2g); the shared type tokens | LR1, LR2g, LR2h, LR3, LR4 |
| LR-D7 notices | §1.2, §9 | `server_settings.Notice`, `notice_block` | LR2b, LR3a |
| LR-E1 `@layer` | §11 | the style sheets' order | LR2f |
| LR-E2 independent tests | §12 | the walk | LR1 |
| LR-E3 browser first | §2 | the shared pass | LR2c |
| LR-E4 components enforce | the skill's opening | every step | LR3, LR4 |
| LR-T and LR-S toasts (O8) | §9a, §11 | one shared toast entry point over Gradio's toasts; the existing job state; `app.mount_options()` | the entry point and the mechanism for jobs that change elsewhere LR2b; Training's job and toasts LR3a; Models' LR3b; the other jobs and pages LR4 |
| LR-S unexpected errors and paths (O10) | §2 message shape, §6, §9b | `path_redaction.redact_paths` and its WebUI wrappers, handlers' `logger.exception`, the toast entry point, the runtime footer | LR2b, LR2e |
| LR-S dense forms (O7) | §2 | `.shep-form-dense` | LR3a, LR4 |
| LR-S first views (O9) | §12 | screenshots at the owner's window | LR1f, LR3 |
| LR-S fonts, evidence, Firefox (O11, O12) | §12 | the walk's conditions and reports | LR1e, every delivery |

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
| R16 | Nothing compressed to fit, against `.shep-form-dense` (style.py:1634-1643) | §2: dense by the shared rule only, never by smaller text, hard-to-hit controls or covered content (LR-S O7) | `.shep-form-dense` checked against it: it tightens padding only, today | LR3a, LR4 |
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

Rewritten in LR0b for LR-S: a window under the display floor is no longer drawn as at the floor, and no minimum size
makes a page larger than its window (§1.1); the type sizes follow the browser's default font size, the 14 px floor
becoming 0.875rem (§2, §10); "nothing auto-dismisses" now names Warning and Error toasts as untimed (§9); LR0's toast
kinds and their fixed failure words give way to the three presentations and §9b; the wording, budget and separator
tests, the chart's plot height and the four former candidate gate items become copy or visual review, misleading cases
excepted (§2, §5, §7, §8, §12), and `sep-end` goes with its mirror (§5.2); the "proposed gate items, open" list is gone;
first views are judged by product review (§12); the text brief's wording checks (W) become copy review.

### 3.3 Records the new rules supersede

Kept as written; each is annotated when the step that changes its test lands, not in LR0.

- UI_LEDGER OPS-C10 (Test's Start, job state and Cancel in a non-scrolling foot; test_webui_test_page.py:3320): judged
  by product review with screenshots at the owner's window (LR-S O9), never a coordinate gate under the stress
  conditions; elsewhere the Next-step relation applies (LR1).
- OPS-FIX-N1 option (c) (the footer warnings fold) was rejected because the skill then kept every environment
  consequence visible. Under LR-D2 a warning about the current operation still stays, and unrelated reminders may
  merge into a meaningful summary; Diagnosis' option (b) stands.
- OWN-SW5 (2026-11-23), the stacked floor of 864 px for width; and, from the display floor of the same date, the
  drawing of a side-by-side window under 720 px tall at the floor's size (LR-S O3, O5). *(Superseded 2026-12-08 by
  LR2g: `style.STACK_FLOOR_WIDTH` and the frame's floor are gone, every window is drawn at its own size and a short
  side-by-side window at its own height; a page that has not moved keeps only what its own style sheet sets, until LR3
  and LR4 move it.)*
- The package walks' `first_view` requirements (`_PKG_JS`, `_BOX_JS`; test_webui_datasets_packages.py:1321-1326,
  1497-1500, waived at 1478-1483 and 1629): product review with screenshots at the owner's window (LR-S O9).
- The 2026-10-25 review's DX-07 and P14 ("nothing informational is a modal or a toast",
  `webui-ux-review-2026-10-25/review.json`): narrowed by the skill's §9a; the review file is a record and is not
  edited.
- `test_runtime_status.py::test_reading_the_card_raises_no_toast` (line 276) and
  `test_training_console_config.py` line 23 ("inline (no toast)") agree with §9a and stay.

## 4. How the steps are run

LR1 to LR4 run on `claude/datasets-pipeline` from start head `46d1e9c` (LR0 and its review fixes), in the worktree
branch `wt/lr`; that head is recorded as it is, and no later work is withdrawn to match an earlier one (LR-S). Its
product code is `c52db25`'s (LR0 and LR0b changed documents only), so this plan's `file:line` references hold for it.

Each step is a small fix under `AGENTS.md`: its own scope and pass condition, a regression test that reproduces its
defect first, and the related tests and the checks next to them. **External review comes at two checkpoints only**
(LR-S, which for this programme stands for the one external review `AGENTS.md` asks of each fix): checkpoint A after
the three pilots and checkpoint B after the rollout (§7). LR1a to LR1f and the LR2 items each pass the author's own
self-check and the next step starts; a report is made earlier only with concrete evidence that would overturn the
plan, and ordinary difficulty or a short stall is not that. The test layer comes first so that the pilots have a judge
that accepts any usable form. Shared roots come before pages, the three pilots before the rollout, and a page's special
cases are deleted in the same step that moves it to the shared component (LR-E4). Verification widens only for a
concrete reason; past about 30 to 45 minutes stuck, a step reports where it is.

**What the author decides** (LR-S): the documents, shared components, wiring and tests the programme needs; everyday
engineering choices; how an authorized rule is built; and defects in scope, those found in review included, are done
and recorded without waiting on the owner item by item. New capability goes into the existing notification, job-state,
form, settings and layout mechanisms, and the special case it replaces is removed once the replacement holds, with no
second presentation or state pipeline. Native HTML and CSS wrapping and reflow come first; shared measuring only where
truly needed, never a glyph-by-glyph engine. No fixed pixel, fixed ratio or "this window has so many columns" is added
to satisfy a test; WCAG's standard test conditions and the usability requirements stay.

**Boundaries** (LR-S): no merge to `main`, no deployment, no change to GB10 or the A/B slots, and no use or change of
the existing real data or models; tests and walkthroughs use independent test data.

## 5. The test layer's terms

### 5.1 Standard test conditions (LR-D6)

| Condition | How it is produced | Note |
|---|---|---|
| Page zoom 100, 110, 125, 150, 175 and 200 % of 1850 × 960 and of 1280 × 720 | the CSS viewport is the window divided by the zoom, with that device scale factor (Playwright cannot set a browser's zoom) | 1850 × 960 at 150 % is 1233 × 640 CSS px, which stacks; reported as an equivalent window, never as real browser zoom (LR-S O4) |
| Reflow at 320 CSS px | a 320 × 180 viewport (1280 × 720 at 400 %), scale factor 4 | stacked, one column; only §2's sideways frames scroll sideways; reported as an equivalent window, never as real browser zoom (LR-S O4) |
| 200 % text | the browser's default font size doubled where it can be set (Firefox's text-only zoom on the Firefox host; in Chromium, LR1e's question), otherwise an injected style that doubles every font size, reported as an injection | a pass of its own, never stood in for by reflow; since LR2h the browser setting scales the type, which is in rem; each report names how the condition was produced (LR-S O4) |
| Text spacing | the full WCAG 1.4.12 style sheet injected | +0.04em letters alone is an extra stress only |
| Chinese | stand-ins for one label, one phrase and one message per pilot | real CJK rendering depends on the host's fonts |
| Long names | run and dataset names stretched about 40 %, with visible delimiters | a cut shows at a glance |
| Fonts | the served IBM Plex, asserted loaded, and DejaVu Sans as the fallback | the served Plex is a Latin subset; symbols and the monospace come from system fonts; the real coverage and fallback are recorded, and Plex is not required to draw every glyph (LR-S O11) |
| Footer | one stood-in runtime footer: one issue in the baseline, 0, 2 and 4 issues as stops of their own | replaces the per-test stand-ins and the host's own footer |
| Browsers | Chromium here; Firefox where Playwright's Firefox is installed (the review host, a real machine) | otherwise "Firefox: not run"; it blocks no other work, and no AA claim is made (LR-S O12) |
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
  (942-950, 1091-1137; its fade arithmetic is visual review, and the chevron's look went with the chevron,
  LR2j), a help bubble over the field it
  explains. Data reachable and intact: `overX` at every condition (2039-2040), `in-view` (937-941, 1068-1090) and the
  new Reachability relation, `empty-region` (869), `token-break` (964, 1294-1333), `chain-break` read from markup
  (966-969), an identifier cut with no full value, the sideways frame's conditions, no loss under 200 % text, the
  spacing set or 320 px reflow. Operation: the same control under the pointer, `settle` (2224-2227, 2278-2281), the same
  after floor → wide, a fold or Details toggle keeping input, selection and focus, `narrow-box` read from the role's
  floor (446, 751-756). Focus: visible at 3:1 (1568-1569), Tab reaching every enabled control, kept after a resize, a
  fold or a toggle. A hint on the right target: `disabled-reason` as adjacency by data (959-963, 1252-1293),
  `pointer-words`, `dimmed-words` (882-906), `help-on-page` (875), every `aria-describedby` target present and worded,
  `tab-groups`' order and content (470-471, 912-930). Accessibility: 14 px (2053-2061), contrast, target size by WCAG
  2.5.8 with its exceptions (spacing, an equivalent control, inline, the browser's own), roles, status by colour, shape
  and word, live status, reading order, `floor` (2252-2277) in its at-floor branch (no sideways page scroll; side by
  side, the frame never scrolls). Its below-the-floor branch, which requires a window under a floor to be drawn as at
  the floor with the document scrolling, is retired (LR-S O3, O5), replaced by "no window drawn larger than itself" and
  the scroll relation's one vertical layer per area; its stacked branch is replaced by the reflow. Safety and data (LR-S
  O1): the literal-text escape test, option uniqueness, every fact kept, identifiers unchanged, the 14 px floor read
  relative to the default size (0.875rem); no unexpected exception's text or server path shown; §6's toast checks that
  guard information, safety, focus and covering.
- **Former candidate gate items, settled** (LR-S O1, O2): `edge-heading` (951-953, 1138-1169), the new rule for a line
  led by closing punctuation (BACKLOG 99, the mirror of `sep-end`), and `reason-repeat` and `notice-repeat` counting
  whole statements (2282-2289) report as visual review, and are gate findings only where they make a fact misread, an
  operation's reason unreadable or content unreachable; their known shared roots are fixed with regression evidence
  (BACKLOG 99 in LR2a). `sep-end` (965, 1352-1365), a separator ending a line with its next fact on the next, goes
  with its mirror into this class: every fact stays whole and in view, so it is none of the gate's kinds, and no text
  role ties " · " to a fact (the author's application of LR-D4 and LR-S O2; LR0 had kept it a gate). The chart floor
  (`PLOT_MIN_HEIGHT`) is guidance; the gate is the charts' labels, data and controls readable and reachable.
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
  610-615); text-brief checks 1 to 6, 9 and 10 (10's whole notice and reason statements as settled above); a
  fingerprint, run id or name repeated with its reason (`repeat_problems`); R-LOAD clusters; the squint test; the
  charts' 2 × 2 or one column and their plot height.
- **Copy review** (LR-S O1), the visual-review class for words, reported with the text and never failing for being
  over: options' length and separator count; `budget_problems`; text-brief checks 7, 8, 11, 12; the 20-word lead and
  sentence lengths; the banned words and semicolons; the three sizes, two weights and label styles (2053-2070, their
  14 px floor excepted, which gates); a toast's wording and how it divides the content with its page.
- **First views and product judgement** (the skill's §12, LR-S O9). Decided by the owner, so a failure blocks delivery
  at the windows or in the states its record names until the owner revises it (the one exception to the gate's
  kinds, as the skill's §12 says): "Test this model ›" in view with a row chosen at
  1850 × 960 and 1550 × 830 (the owner's D1 of 2026-11-24; test_webui_models_page.py:1588), shown specifically in
  LR3b's screenshots; Diagnosis' fold (OPS-FIX-N1 (b), adopted by the owner on 2026-11-20); R-HELP's residual cover
  (F4); D9's fold preference. First-view requirements the owner did not decide are judged by product review with
  screenshots at the owner's window, never as coordinate gates under the stress conditions, where only the relations
  apply (a control found with its state or reason): Test's Start, job state and Cancel (OPS-C10, from an internal
  review); `_PKG_JS`'s and `_BOX_JS`'s first views (test_webui_datasets_packages.py:1321-1326, 1497-1500, waived at
  1478-1483 and 1629).

## 6. Toasts and the page's messages (LR-T, LR-S)

The rules are the skill's §9a and, for unexpected errors, §9b, as the owner's supplement decided them (LR-S, closing
O8 and O10). They replace the author's LR0 proposal (three toast kinds, fixed words for an unplanned failure, and a
reply that declined the owner's premise), which Codex reviewed. In short: a message is classified by its purpose, not
by the word "warning"; event feedback may be a toast, a lasting state and operation guidance stay in the page,
technical detail goes under Details or to the log; three presentations (toast only, page only, toast plus the page's
state); when both are used they divide the content; Success and Info 10 s (the project's default), Warning and Error
until closed; one notice per change of a job's state; one shared entry point over Gradio's own toasts, the notices for
jobs that changed elsewhere taken from the existing job state.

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

**Why the rule is shaped so.** A toast reaches only the session that raised it and then goes, so whatever must
outlast it (a state, a reason, a refusal, what a read-only viewer needs) has its home in the page, and the toast
announces the event. Classifying by purpose rather than by level lets a warning-level event, a job that failed while
the reader was on another page, be a toast, while a warning about a lasting state stays in the page (the owner's note
of the same day: toast messages are usually time-sensitive). The toast and the page read the same job record or
structured message, so they cannot disagree and nothing new is stored. 10 s for Success and Info is the project's
shared default, not an industry rule or an accessibility guarantee; Warning and Error wait for the reader. No message
drawn today has to become a toast for the rule to be met.

**Unexpected errors** (§9b). LR-S withdraws "Nothing on this page changed." from LR0's fixed words ("That did not
finish. Nothing on this page changed."): an exception does not mean the operation was rolled back, so "Nothing changed"
is said only where the operation guarantees it. "That did not finish." goes with it by the same rule (the author's
application), since an exception does not show whether the operation finished. Otherwise the UI says the state it knows
and, where the outcome cannot be confirmed, may say so in the author's English rendering of the owner's words (quoted in
§2): "Unexpected error while processing. Check the job state or refresh the page to confirm the result." No automatic
retry before the outcome is confirmed, and no unconditional "try again". The raw exception reaches no toast, footer or
Details (moving it into Details is not redaction); it goes to the service log. **What exists to reuse** (a search of
`src/webui` and `src/api` at `46d1e9c`): `src/utils/path_redaction.py`'s `redact_paths` (D7: "the one redaction every
surface uses") with its WebUI wrappers `workspaces.redact`, `redact_server` and `server_words` and
`diagnosis_card.redacted`, for expected words that may name a path; 21 handler-level `logger.exception` calls in 9 WebUI
files, each with page words of its own (Models' `failed_html`, models_page.py:1373-1378, shows what was not applied and
the exception's type name, never its text); and the API's `general_exception_handler` (src/api/main.py:1438-1449:
"Internal server error", the exception logged). **What does not exist:** a shared WebUI entry point for an unexpected
handler exception; each handler catches its own, and Gradio's `show_error` is on (`app.mount_options()`). The runtime
footer shows exception text in its own failure line (app.py:91-93, `f"… ({exc})"`) and in the probe's issue words
(version_checker.py:116, 135, 170, 205, 210). LR2b builds the shared entry point from the mechanisms above; LR2e takes
the exception text out of the footer.

**Where today's messages go**, by the three presentations; the final wiring of each is decided in the step that moves
its page, on LR2b's entry point (LR-E4):

- **Toast only** (a low-risk act whose result the normal page already shows; the green or grey box goes where the page
  shows the result): Models Load's "Reloaded." (model_list.py:2679; LR3b); the plain stop-done line on Training (LR3a)
  and Fine-tune (LR4), where the job state shows the stop; Test's "The test run started…" (test_page.py:3209; its
  explanation moves to the job line or a help ⓘ; LR4); Test's Register and Note "ok" boxes (test_page.py:3320, 3334;
  LR4); Data locations' bare "Saved" (data_locations.py:744, 750; LR4). Their failures stay in the page. A step that
  finds the page does not show the result keeps the line, or makes it a toast plus the page's state.
- **Page only:** every notice (a missing setting; limited acceleration, such as the PyG fallback and the footer's
  "Slower kernels"), the 15 reasons, every handler refusal and permission limit (D8), validation, "Saved and in
  effect" and "Saved, not applied yet: …" (a row's state), Sources' "Saved at … The next Get takes them." (a
  consequence), the footer, the chips, job state lines, empty states, governed caveats, anything pending; and Copy's
  in-place "Copied", clear feedback that stays as it is.
- **Toast plus the page's state:** a job that finished, failed or was stopped while the reader is on another page
  (training, fine-tune, test, download, build, export and import jobs, and a Load that finished after the page stopped
  waiting, model_list.py:2558). The toast says the event and where to look; the page's job state and, for a training
  that failed, Training's failure notice (the record, a `notice_block`, LR-D7) hold the cause, the actions and Details.
  Training's job is wired in LR3a on LR2b's mechanism, the others in LR4. An unexpected error in a queued handler is an
  Error toast that says the event and where to look, while the page draws the state it knows at the action (where the
  outcome cannot be confirmed, that it is unconfirmed and how to check, §9b), so closing the toast loses nothing
  **where the act declares its line** (`shell.progress_on(line)`); see "Unexpected errors, as built" below for the acts
  that do not yet.

**How the mechanism is built** (LR2b). One entry point over `gr.Success`, `gr.Info`, `gr.Warning` and `gr.Error` owns
the classification, the words, the escaping, the exception rule and the times. The notices for jobs that changed while
the reader was elsewhere read the job records the pages already poll and compare each job's state with the one this
session last saw (for example in the session's own `gr.State`, which is no store: a refresh starts a session whose first
read announces nothing, and a return to a page in the same session finds nothing new), and announce a change only once
it is read as having happened. Every timer poll today is `queue=False` (58 mentions in `src/webui`) and raises no toast,
so the check needs one queued event: its latency cost on clicks and job-state updates is measured before it is kept, the
existing `queue=False` polls are not all made queued, nothing waits on a toast, and Gradio's own timers are not patched.
If the mechanism cannot be made reliable inside these limits, the page's state stays correct, the limit is delivered
with its evidence, and the other LR2 items and the pilots go on. *(Built and measured 2026-12-07 (LR2b): the one queued
check is `notify.away_notices`' listener on a hidden job-marks box the existing poll writes; Gradio 6.30 dispatches a
hidden component's change from a `queue=False` answer that changed it (a State's it does not), so it runs only on a
change. On the dashboard with a demo workspace, a stub job record polled on the shell's fast timer, Chromium at
1280 × 720, two rounds per variant (60 clicks per condition, 30 record writes), on a machine shared with other
browser runs: a click (Datasets' view switch, pointerdown to the frame drawn) took a median of 165 ms without the
check and 184 ms with it while the record held still (the rounds gave +61 and −7 ms: this machine's spread), 158 and
195 ms while it changed every 1.6 s (each finish a Success toast); the job line drawn after a write, a median of 272
and 279 ms; the first toast 364 ms after the write. *Corrected by the review of LR2b (R1-TL-8):* two rounds of 30
clicks cannot resolve a difference under about 60 ms on this shared machine, so no single cost is claimed for the
record holding still: the rounds gave +61 ms (147 to 208) and −7 ms (187 to 180), opposite signs. While the record
changes, both rounds cost more, +54 ms (149 to 203) and +25 ms (167 to 192): **the measured cost is about +25 to +54 ms
a click while jobs change state**, inferred (not traced) to be the extra output each tick and the listener's inputs in
the client's status pass (BACKLOG 88). The job line's medians held (272 and 279 ms) but its tail did not settle (p90
791 to 359 ms in round 1, 313 to 1410 ms in round 2), so no "no cost" is claimed for it either; only 4 of 15 writes a
round were timed to their toast. The cost is kept as acceptable for one queued listener that runs only on a change;
five or more interleaved rounds would be needed before stating one number (`toasts/latency.json`). The poll that
writes the marks must run on every page to see a change while the reader is elsewhere: a page's own poll that skips its
work while another page is shown sees the change only on the return (LR3a chooses the poll for Training's job).
*Corrected by the review of LR2b (2026-12-07):* a job this session reads for the first time, in any state, is a first
reading and raises nothing (R1-TL-6: a poll whose list widened to another workspace's ended runs raised a toast for each),
and the marks seen keep every job read in the session; a job that starts and ends between two readings is never read live
and its own page shows it. A stop asked for (training's `stopped`, the other jobs' `cancelled`) is `STOPPED`, Info, and a
job the service left behind (`interrupted`) `ENDED_EARLY`, a Warning (R1-TL-2: the stop was a Warning that stayed,
`interrupted` raised nothing). A later Success or Info that joins an open group of its level closes with the first one
(Gradio's group timer, not patched), so it may show for under 10 s: a measured limit (`test_webui_notify`'s away test pins
it), the page's job state holding what matters (R1-TL-7).)*

**Checks** (LR-D4, LR-S). Unit tests pin the entry point's contract, as the skill's §12 asks of a shared widget or
renderer (they are no gate items of their own): no page calls `gr.Info`, `gr.Warning`, `gr.Success` or `gr.Error` itself
(a test over `src/webui`), and the level map (Success and Info on the shared default, 10 s today; Warning and Error
`None`, never 0). Gate findings, in the skill's §12 kinds: escaping (`<img src=x onerror=…>` comes out literal); no
exception text in any toast and `show_error` off; after each toast-raising act the focused control never entirely
hidden under `.toast-wrap` (`elementsFromPoint` over a grid of its points; *2026-12-09, the owner's toast rule
(§7, checkpoint A answered): a toast over the raising control, a header chip or other content is no defect, and
"neither the raising control, the focused control nor a header chip under it" is withdrawn*) and focus has not moved;
the close button reached and worked by keyboard; the toast announced (Error and Warning `role=alert`, Success and
Info `role=status`); a poll, a refresh, a redraw or a return to a page raising
no old event, and the first read raising none; closing a Warning or an Error leaving the job record and the page's state
as they were; a walk that ignores toasts still finding every must-know fact as a read-only viewer. Visual review:
wording, position, look, and how a toast and its page divide the content. **Evidence a delivery carries** (LR-S): a
success, a failure, a job that changed while the reader was elsewhere, closing, repeated polls, the result found again
on the page, the keyboard and what the toast covers, and an error message with no internal information.

**Unexpected errors, as built** (LR2b, corrected by its review of 2026-12-07: R0-RV-SE-1, R0-RV-SE-2, R1-TL-1,
R1-TL-5, R1-TL-9). The guard (`notify.guard_listeners`) draws the unexpected-error notice only in a line the listener
declares as its own, its one `gr.HTML` named with `shell.progress_on(line)` (`show_progress="minimal"`, the page
contract's act's own line), and never guesses one from its outputs: at 0d4d1a0 "its one HTML output" took the header's
chips (the chips' read, 63 listeners, on every page), the Datasets table, the resource panel and Training's Set by line
for lines, and a failing read drew "Check the job state…" over the D8 chip. Any other listener is answered as Gradio
answers an error, in the safe words (`gr.Error`, untimed, not printed): a queued event raises Gradio's Error toast with
the step, and Gradio's own "Error" mark appears on the listener's progress target where it names one (a region it fills
with `progress_on(…, elapsed=True)`, a select it reloads). **Known limits, with their counts at this head** (500
listeners with a function on the dashboard, 349 queued and 151 `queue=False`; 10 declare a line, all queued: Test's
Start, Cancel, Register, Note and Workspace, Evaluation data import's open, kind, preview and import, Sources' Save): a
queued act with no line keeps its unexpected error in the Error toast only, which stays until closed and leaves no trace
in the page once closed; a `queue=False` listener with no progress target (every timer poll, the chips' read) shows it
nowhere but the service log, as at 85828a3 (Gradio's mark needs a progress target, and the shell gives a hidden listener
none, `no_hidden_progress_targets`). Each page declares its acts' lines, and its polls' job lines, with `progress_on` as
it moves: Training's Start in LR3a, Datasets' Use for training in LR3c, the others in LR4. A failure in Gradio's own pre-
or postprocessing (an answer it cannot draw) lies outside the listener's function: with `show_error` off it shows nothing
and goes to the service log only (R1-TL-9). A handler's own catch that put an exception's text in its answer
(Diagnosis' `_call_diagnose`, "Unexpected error: {e}", out of the guard's reach, and the diagnose route's "Diagnosis
failed: {e}", R0-RV-SE-3 and R1-TL-5) logs it now and says the shared lead and what is known; `test_webui_notify` reads
`src/webui` and `src/api` for any broad `except Exception as e` that uses `e` other than in a logger's call, as
`type(e)` or `isinstance(e, …)`, in a raise, or handed to a named helper that reads only its type or its chain of
causes (an allow-list since the recheck's NEW-5, so an attribute, an alias, `__str__`, a dictionary for `%` or a
`detail=e` is found too, not only the formats a list foresaw). *(The recheck of the LR2 roots lane, NEW-2, 2026-12-07:
the reload route's catch-alls, "Pipeline built but its configuration cannot be reported: {e}", "Pipeline initialization
failed: {e}" for a failure other than the build's own refusals, and "(the running pipeline's status could not be
rendered: {exc})", reached Models' Load as its outcome's reason with a device, an address and markup, the page's
redaction replacing only the path; four service catch-alls did the same (a Test run's monitor, a finetune child's
start and configuration, a report state's read). Each logs it now (`logger.exception`) and says what is known with
`response_models.UNEXPECTED_IN_LOG` ("an unexpected error, written to the service log"); out of memory keeps its own
words, the allocator's text in the log. **The build's refusals keep their words by name only**
(`inference.pipeline.BUILD_REFUSALS`: `PipelineBuildError`, the artifacts' `ArtifactRefused`, `UnparseableFile`): at
1125efe the reload kept every `ValueError`'s, so a fault's text, the late configuration read's among them, still
reached Load; the readers' refusals in `src/kg/artifacts.py` and the graph file's parse are `ArtifactRefused` now, and
a plain `ValueError` is unexpected (fix3). **A checkpoint the build cannot read** is refused as every list refuses
one (`refusal_line`), no longer with the loader's whole text inside the sentence (NEW-4). **The loader's Ref, decided
by LR-S 三 (2026-12-07), not open:** NEW-4 kept the loader's first line, escaped and bounded, as the trailing Ref and
called dropping it the owner's open decision; the supplement's §3 settles it ("非預期例外不得直接將原始錯誤文字…顯示給所有人",
"原始例外留在適當的服務日誌", "不能只把原始錯誤搬進 Details，當成已遮蔽", and "不把可預期的驗證失敗全部改成泛用錯誤；具體且安全的修正指引應保留"). The
loader's message is not this program's words, so a refused read keeps its plain, specific words and a Ref that names
the exception's type only: "the file cannot be read as a checkpoint; Ref: UnpicklingError" (`checkpoint_paths.
refusal_line` and `exception_line`, shared by every list, the build's read in `inference.pipeline`, the training
status's read, and Fine-tune's and Continue's parent reads in `training_manager`, which said "(<type>: <message>)"),
its whole text in the service log where it is caught (`logger.warning` with `exc_info`). The scan's `_READ_REFUSALS`
exemptions are retired with it (the reads now pass the type only, `refusal_line` and `exception_line` among the
helpers that read no text), so the allow-list scan covers them; kept and named: the inference stop's worker, which
hands its exception whole to where it is raised again (`_HANDS_ON`). Regression:
`test_webui_model_list.py::test_a_refused_checkpoint_read_says_its_type_and_logs_its_text` (a two-line and a
one-line loader exception holding a device, a host and port and markup reach Models' list and Load as the type only,
the log holding the whole text; fails on 411001d). The scan reads `src/webui` and `src/api`; the build in
`src/inference` reaches an answer through `BUILD_REFUSALS` only.)* *(The integration recheck of 2026-12-08, R-INT1-1
to R-INT1-6: the same event where the scan does not read. **A package's checkpoint read**
(`package_transfer._read_model`) said "holds model-3.pt, which cannot be read as a checkpoint (<the loader's whole
text on one line>)", the words the Datasets and Models package page draws as its "Not exported: " or "Not imported: "
lead and its Why row (the page redacts a path, not a device, an address or markup); it says "holds model-3.pt: the
file cannot be read as a checkpoint; Ref: UnpicklingError" now, the text logged, and the reader's own refusals, whose
text names server paths (`CheckpointChanged`, `ReadOutside`), are worded from their facts. **A package's workspace
checks** (`package_transfer._checks_said`: the export's, and the import's of the package's workspace and of one here)
keep a reader's refusal (a `ValueError`) in its words and say anything else by its type, logged. **A graph tensor
file torch refuses** (`file_storage._read_tensors`, reached by the reload through `BUILD_REFUSALS` and by those
checks) says "could not be parsed as a tensor file; Ref: UnpicklingError", torch's text logged; JSON's and the samples
parser's words say what in the file is wrong and stay (`_unparseable`). **Fine-tune's start** says a parent that is
not there by its name, "The parent x.pt is gone." (the system's text named the server's path). **A listing** logs a
refused read's text once for each state of the file (its path and `stat_identity`), a later pass at debug (R-INT1-5):
refusals are never kept, and pages poll their lists. Regressions, each failing on 7c732fe:
`test_package_export.py::test_a_checkpoint_the_loader_refuses_is_refused_by_its_kind_only` and
`::test_a_workspace_check_that_fails_unexpectedly_says_its_kind_only`,
`test_package_import.py::test_a_checkpoint_read_refused_says_no_loader_text_and_no_server_path`,
`test_shared_readers.py::...::test_a_tensor_file_torch_refuses_says_its_kind_and_logs_its_text`,
`test_finetune_children.py::test_a_parent_read_refused_says_no_loader_text_and_no_server_path`,
`test_webui_model_list.py::test_a_refused_checkpoint_read_says_its_type_on_test_and_in_a_parents_check` (Test's model
line and Continue's parent check) and
`test_checkpoint_paths.py::test_a_refused_reads_text_is_logged_once_for_each_state_of_the_file`. **A job's own output
tail (R-INT1-2), decided by the planner under LR-S 三 (2026-12-08)**, which names Details ("非預期例外不得直接將原始錯誤文字
透過 toast、頁尾或 Details 顯示給所有人", "原始例外留在適當的服務日誌", "不能只把原始錯誤搬進 Details，當成已遮蔽", "不把可預期的驗證失敗全部改成泛用錯
誤；具體且安全的修正指引應保留"). Until then `scripts/measure_scorer.py`'s `UnparseableCheckpoint` printed
"measure_scorer: refused: <path> could not be parsed as a weights-only checkpoint (<type>: <torch's text>)", and a job
script's unexpected error its traceback; the last 20 lines reached the job's `error_message`
(`TrainingManager._failure_text`), the API's views of the job and the cards' "Last output" (Test, Training, Fine-tune),
paths redacted, text not. *Built 2026-12-08 on wt/lr2g:* **one rule where the output is read**, the job runner's
`_drain`, which feeds the tail every reader takes (`_Job.tail`: `_failure_text`, `get_log`, the pages through them):
`training_manager.OutputTail` keeps the job's own lines as they come (a running job's progress reads at once; its
refusals, `<script>: refused: <plain words>`, keep their specific guidance) and turns a Python traceback, from
"Traceback (most recent call last):" to its exception line and what follows that line until the program's own next
line (a chain, a message on more lines), into one line in the shared words for an unexpected error:
"An unexpected error, written to the service log with this job's whole output (job <job id>); Ref: <Type>"
(`response_models.UNEXPECTED_IN_LOG`, the last exception's type only, no path). **The whole output is the service
log's:** `_drain` writes every line, whole, to the service log at INFO as "[<kind> <job id>] <line>" (at debug until
then, so it was kept nowhere but the tail). **The scripts' lines of the same root:** `UnparseableCheckpoint` says
"<path>: the file cannot be read as a checkpoint; Ref: UnpicklingError" (`checkpoint_paths.refusal_line`), torch's
text nowhere in the job's output (its stderr is that output; it stays chained for an in-process caller); train_model's
"Training failed: <the exception's text>" before its traceback is "Training failed". The job scripts' other refusal
lines with an exception's text name an OS error's words or a program's own (a configuration's read, a record's write,
the packages' `strerror`), not a loader's, and stay. **Found outside the tail, recorded (not this item's):**
`cohort_registry._read_checkpoint_record` refuses a KG edge set's checkpoint torch cannot parse as "<path> could not
be read as a checkpoint (<type>: <torch's text>)", which Datasets › Evaluation data import shows in process (not a
job); it would say `refusal_line`'s words, its text logged (the planner, or Datasets' move in LR4). Regressions, each
failing on f7984f7 (the runner and the scripts as at f660010):
`test_job_slots.py::test_a_jobs_traceback_is_one_line_in_its_tail_and_whole_in_the_service_log` (a training job that
dies with a chained traceback holding a device, an address, markup and a server path, and a test run's measure_scorer
refusal then an out-of-memory traceback: the tail, `error_message`, the status the API returns, Training's banner and
Test's card hold the job's own lines and the one line with the type; the service log every line),
`::test_a_running_jobs_progress_reads_at_once_and_a_traceback_only_once_it_ends`,
`test_measure_scorer_program.py::test_a_checkpoint_that_does_not_parse_is_refused_naming_it` (five kinds of junk: the
type only, torch's text in neither stream) and `test_train_base_stage.py`'s failed-run message. Left to the pages
that move (LR3a, LR4): Training's "Last error printed" reads the last ERROR line ("Training failed") rather than the
one line, and `build_form.build_reason`'s traceback branch no longer meets a traceback.)*
*(Done 2026-12-08 on wt/lr2g, the review of lane G, LR2G-TAIL-1 and -2: **where a logged traceback ends.** A job
script that logged a traceback (`exc_info`) and went on printed its own words after it, and the tail held them as the
exception's message: `package_transfer`'s warning about a checkpoint torch cannot read swallowed export's and import's
"Not exported: …" / "Not imported: …", and the tail and `error_message` held only the one line. The six job scripts now
set their logging up in one place (`src/utils/logger.job_logging`, the reserved home's job part, each with its own
format): `JobLogFormatter` draws every line of a logged traceback after `TRACEBACK_MARK` ("| "), and `OutputTail` ends
such a block at the first line without the mark, whatever the script prints next. An interpreter's traceback keeps the
rule above; an exception group is one too (Ref: its type), and the program's own next line is a record in the job
scripts' exact formats or a script's name first, so a message line that merely starts with "ERROR:" stays the
message's. train_model logs torch.compile's failure by its kind, its text in the traceback under it. Regressions:
`test_package_export.py::test_a_refusal_printed_after_a_logged_traceback_stays_in_the_jobs_tail` (the real export
command, its loader raising a text with a device, an address, markup and a path; fails on `80b0f7d`: the refusal
dropped) and `test_job_slots.py`'s marked block, exception group and ERROR-led message line, and every job script on
`job_logging`. Left to Datasets' move (LR4): `build_form.build_reason` joins the one line and a refusal printed after
it, where it would take the refusal; a package job's page reads its recorded words first.)*
*(2026-12-08, the integration: `build_form.build_reason` takes the words a child printed after the tail's one line
again, or that line alone when nothing follows (the planner; `training_manager.is_unexpected_output_line`; regression
`test_webui_datasets.py::test_a_refusal_printed_after_a_traceback_is_the_builds_reason_alone`). **Recorded, not seen
in the job scripts** (lane G's review): an interpreter's traceback that no script logged (a forked worker's, a crash
at exit) still ends only at a line in the job scripts' exact log formats or a line led by a script's name, so a plain
print after such a traceback, in a process that goes on, would be held as the exception's message and said as the one
line; the job scripts print through their logging, and no such print is known.)*
*(2026-12-08, the recheck of the integration. **RC-LEAK-1, fixed** (`f34edca`): `cohort_registry._read_checkpoint_record`
says `refusal_line`'s words ("<path>: the file cannot be read as a checkpoint; Ref: UnpicklingError") and logs
torch's text once where it catches it, so Datasets › Evaluation data import no longer shows torch's "Weights only load
failed …" and its link (`test_evaluation_import.py::test_a_checkpoint_torch_cannot_read_is_refused_in_our_words_and_logged`).
**RC-LEAK-2, fixed** (`6d83e96`): a data job's record stays on disk, and one an older service wrote may hold a raw
traceback in its last output, which `build_form.build_reason`'s "older record" branch gave as the reason (its
exception's text) to "Not built: …", a package's refusal and Sources' Why row. The record view reads a record's
message by the tail's one rule (`training_manager.stored_output`; the kept window may begin inside a traceback, read as
one), and the branch is gone (`test_job_records.py::test_a_record_an_older_service_kept_with_a_traceback_is_read_by_the_tail_rule`).
In such a record, words printed after an interpreter's traceback with no log record's form are read as its message, as
the live tail reads them. **Found, recorded, older than LR (D7), for Datasets' move (LR4):** Evaluation data import's
refusals name server paths, a KG edge set's checkpoint by its whole path (the registry's other checkpoint refusals
too) and a source the intake directory does not list with the directory's path (`server_lists.resolve_intake_file`).
`redact_server` over the whole refusal is not the fix (tried: a source name echoed cut, `'…...`, has no closing quote,
so the scan takes the rest of the sentence); the registry's and the listing's words would name the file under its
server directory as the page shows it.)*

**Not verified:** Firefox (the probes ran in Chromium only); a hidden tab's expiry (read in the code and Chrome's
documentation, not run); the toast's text size and contrast under the dashboard theme and its Close button's target
size; a screen reader's announcement (only the `role=status` markup was read). *(The review of LR2b, R2-TR-6, not
reproduced: a notice's live role sits on the notice itself, which Gradio's HTML component inserts together with its
words into a slot hidden while empty (`display: none`: Training's run bar and drawer notices, Fine-tune's and
Diagnosis' notice slots), and a `role="status"` region inserted with its content is commonly not announced, where an
`alert` is. The fix, a persistent polite region per slot (the slot kept in the accessibility tree while empty), is the
slot's page's: LR3a for Training's, LR4 for the others; until then a refusal, `alert`, is announced and a plain state
may not be.)* *(Verified in LR2b: the placement on
Training, Datasets and Models at 1850 × 960 and 1280 × 720, Training's Start lying under the old top right corner at
1280 × 720, `tests/unit/test_webui_notify.py`; the queued check's latency, above.)* Outcome lines drawn by the shared renderers carry no live role today (no
`role=status` in renderers.py; 10 such marks across 8 page files), which is 4.1.3's business and goes to the AA
inventory except where LR2b touches them.

## 7. The programme

### LR0: rules and plan (done)

- **Scope:** the skill and its three references record LR-D1 to LR-D7, LR-E1 to LR-E4 and LR-T as rules a person can
  apply, with every rule they supersede rewritten (§3); this plan; BACKLOG item 102 and the corrected items 99 to 101;
  the documents' indexes. No product code, no tests.
- **Pass condition:** no rule in the skill or its references contradicts another or a decision (R1 to R21 resolved,
  §3.2); the skill reads as rules, the rationale here; the docs tests pass. Reviewed by Codex on 2026-12-07; the
  owner's supplement (LR-S) settled that review.
- **Verified:** `tests/unit/test_docs_index.py` and `tests/unit/test_entry_documents.py` (no test reads the skill's
  text). **Not verified:** anything in a browser.
- **Rests on:** every decision of §2.

### LR0b: the rules brought in line with the supplement (this change)

- **Scope:** the skill and its three references, this plan and BACKLOG item 102 (and 99's class) brought in line with
  LR-S: each clause recorded where it belongs (the rules in the skill, the rationale and the programme here), each
  older clause that conflicts with it rewritten or removed, and O1 to O12 closed (§9). No product code, no tests.
- **Pass condition:** no rule in the skill or its references contradicts another or LR-S, and no item is left
  "proposed" or "open"; the docs tests pass; the author's self-check, then LR1 with no further question to the owner
  (LR-S).
- **Verified:** `tests/unit/test_docs_index.py` and `tests/unit/test_entry_documents.py`. **Not verified:** anything
  in a browser.
- **Rests on:** [LR-S](#lr-s-the-owners-supplement-2026-12-07-agreed-with-codex).

### LR1: the test layer

Six small steps, each its own fix under `AGENTS.md` with its own scope and pass condition, in this order, each passing
the author's self-check before the next starts (external review at checkpoint A); the last one's pass condition is
LR1's. Throughout (LR-S): usability, safety and data-correctness checks stay gates; an appearance difference produces
a report entry and screenshots and is never silently dropped; each new or rewritten check is proven on a known-good
arrangement and on a deliberately broken one; known product defects may remain at the base and are listed as they
are, never hidden by weakening a verdict; and no check takes the product's own "no overflow" or "not covered" as its
evidence.

- **LR1a, the classes.** The shared walk's rules and the wording tests split into the skill §12's gate list and
  visual-review list, copy review included (§5.2). A visual-review finding writes a report entry (stop, screenshot, a
  diff against the base revision's screenshot, the rule) that goes with the delivery; nothing is dropped; the base's
  screenshots are a base run's own shots folder, which the walk lays out by state and condition
  (`<state>/<condition>/<page>…_<w>x<h>.png`, where the report looks each stop's up), named by `SHEP_REVIEW_BASE` as
  it is;
  `test_webui_help.py`'s budget becomes a report. *Pass:* every rule of the walk and every wording test is in exactly
  one of the skill's two lists; a self-test shows a visual-review finding written to the report and not failing, and a
  gate finding failing.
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
  removed); unsafe output (an unexpected exception's text or a server path shown). A rule for a line led by closing
  punctuation, reported as visual review and as a gate finding where it misleads (LR-S O2); §6's toast checks in their
  classes once LR2b's entry point exists. *Pass:* each rule has a broken variant that fails and a usable one that
  passes; at `c52db25` it reports BACKLOG 101 (the import body's sliver, in IBM Plex) as a gate finding, BACKLOG 99 (a
  header line led by a comma) in the visual-review report with its shared root named (LR2a), and no longer reports
  100 (a) (a sentence's tail counted as a run's fact).
- **LR1e, the conditions.** §5.1's conditions as walk stops, one factor at a time with its one crossing, on the three
  pilots' pages and states first. *Pass:* each condition is produced as §5.1 says and named in its stop with how it was
  produced (real zoom, a browser setting, an injected style or an equivalent window; LR-S O4); how 200 % text is
  produced in Chromium is answered or reported as not produced; the served font's real coverage and fallback are
  recorded (O11); each of §9's O12 items is recorded as reproduced, inferred from the code or still to verify.
- **LR1f, the pins.** The pins of §5.2 restated by class, file by file: shape pins become visual-review reports, never
  deleted silently; first-view pins become product review with screenshots at the owner's window (LR-S O9), D1 staying
  the owner's gate at its windows. *Pass:* each moved pin is named with its file and its class; none is removed
  without its report entry.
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
  delivery says "Firefox: not run"; it blocks no other work, and no AA claim is made. Chromium has no text-only zoom,
  and its font-size setting scales the type since LR2h moved it to rem; how 200 % text is produced there is LR1e's
  question.
- **Rests on:** [LR-D4](#lr-d4-test-classes), [LR-D6](#lr-d6-zoom-and-wcag), [LR-E2](#lr-e1-to-lr-e4-engineering-constraints).

### LR2: the shared roots

Each item is a small fix of its own, judged by LR1's gate on the pages and states it touches, kept traceable and
distinguishable in its own commits, and passing the author's self-check before the next goes on, with no external
review per item (LR-S; checkpoint A covers them). A problem of the same root found in scope is fixed and recorded in
the item that finds it.

*Built (2026-12-08; each item's dated note below has what and how): LR2a, LR2b, LR2e and LR2h on `wt/lr-roots`
(merged in `411001d`); **LR2c** (`1eafe7f`, `327cb42`, review fix `620a7db`) and **LR2d** (`ca20f54`, `a708985`, review
fix `014e7d9`) on `wt/lr2cd`; **LR2g** (`b1aa9db`, `03f6709`, review fixes `2fb1997`, `e295200`), **G1** (`2f235f2`),
**G2** (`63c6c2e`), the job output tail (`8a3f253`, review fix `1c3fd53`) and the service log's lone surrogate
(`17f41af`) on `wt/lr2g`; both lanes merged in `432887a`. LR2f tried on the pilots and not built (`b4a9b9b`). The
integration after them, on `wt/lr`: the note at the end of this list.*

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
  *(The review of LR2b, 2026-12-07.)* **The Models tree at 1366 × 768 (R2-TR-2), decided:** with names wrapping at their
  pieces the whole tree fits there with its optional columns (Epochs, Files, Fingerprint), where 8d8b9cb dropped them;
  wrapping first is LR-D2's order (fold optional columns when wrapping is not enough) and LR-S forbids a "this window
  has so many columns" pin, so `test_the_tree_drops_its_optional_columns_before_it_scrolls_sideways_in_a_browser`
  (test_webui_models_page.py) now pins the invariant (Model, Task and Operation drawn, the optional columns all or none,
  nothing sideways) and which form a window shows goes to LR1f's visual review (LR3b's Models pilot). **The import
  preview's "Kind and role" (R2-TR-7):** `renderers.kind_label` is a `Unit`, so the comma after a kind this build does
  not read closes inside its identifier's unit (`closed_html`); test_evaluation_import.py pins it with
  `text_units.led_after_unit`.
- **LR2b, notices, toasts and unexpected errors** (LR-D2, LR-D7, LR-T, LR-S). Producers return parts: handler refusals
  (operator_access.py:180-186, as Training, Fine-tune and Diagnosis draw them), footer issues
  (version_checker.py:166-215), the listing problem passed as a plain string (training_console.py:1442-1443, through
  `_as_notice`'s plain-string path, renderers.py:1059-1062), registry problems; the 13 per-call character cuts retire.
  Notices carry their live role (4.1.3). **The toast entry point** (skill §9a; §6 here): one shared function over
  Gradio's toasts owning the classification, the words, the escaping, the exception rule and the times, with no page
  call site of its own; each page's toasts are wired in the step that moves the page (LR3a, LR3b, LR4). **The notices
  for jobs that change while the reader is elsewhere**, built here from the existing job state as §6 says, with its
  queued check's latency on clicks and job-state updates measured before it is kept; Training's job is wired in LR3a,
  the others in LR4; if it cannot be made reliable within those limits, the page's state stays correct, the limit is
  delivered, and the other items go on. **Unexpected errors** (skill §9b): `show_error=False` in
  `app.mount_options()`, and the entry point turns an unexpected exception of a queued handler into an Error toast that
  says the event and where to look, while the page draws the state it knows at the action (where the outcome cannot be
  confirmed, that it is unconfirmed and how to check, for example "Unexpected error while processing. Check the job
  state or refresh the page to confirm the result."), so closing the toast loses nothing; the exception goes to the
  service log through `logger.exception`; a `queue=False` handler catches it and draws the same in the page; the
  existing redaction (`path_redaction.redact_paths`
  and its WebUI wrappers) stays for expected words. `.toast-wrap` is placed once by the shell, measured on the pilots,
  and added to the Gradio-internal inventory with its test; toasts carry their live role.
  *(The notices part done 2026-12-07 on `wt/lr-roots`: D8's refusal in parts (`OperatorAccess.refusal_parts`, the
  backend's `reason`, `refusal` and rules unchanged), drawn by `operator_access.refusal_html` on Training, Fine-tune and
  Diagnosis; the listing problem by `workspaces.listing_notice`; `short_reason` and its 15 calls retired
  (`renderers.first_sentence`; a test over `src/webui` keeps only LR-D1's short forms); `notice_block` and
  `notices_block` carry `role="status"`, a refusal `role="alert"`. The footer's issues come in parts with LR2e.)*
  *(The toasts part done 2026-12-07 on `wt/lr-roots`, in three commits. **The entry point**,
  `src/webui/components/notify.py`: a caller names what happened (`FINISHED`, `SAVED`, `STARTED`, `SENT`,
  `STOPPED`, `ENDED_EARLY`, `FAILED`) and `announce` sets the level, the words (the subject and what happened, then
  "Open <place> to see …"), the escaping and redaction, and the time (`DURATIONS`: Success and Info 10 s, Warning
  and Error None); the Error level goes through Gradio's own message channel (`ERROR_CHANNEL`, the function
  `gr.Warning` calls, with `"error"`), so it comes with the event's outputs; a test over `src/webui` allows no other
  call. `.toast-wrap` sits under the header's bottom and over the footer's top while the control in use lies under it
  (`style.TOASTS_ATTR`, the head script's `toasts()`), in the inventory with its test. **Unexpected errors**:
  `show_error=False`; `app.mount_dashboard` guards every listener (`notify.guard_listeners`), the exception to
  `logger.exception`, every output kept but the listener's own line (its progress line, else its one HTML output),
  which draws `notify.unexpected_html`, and from a queued event an Error toast. **The away notices**:
  `notify.away_notices(page=, location=, describe=)` returns a hidden job-marks box which a poll that already reads
  the job records writes (`notify.job_marks`); Gradio dispatches a hidden component's change from a `queue=False`
  answer that changed it, so its one queued listener runs only on a change, comparing with the marks this session
  saw (a `gr.State`). Measured before keeping it (below). Pages and states for LR1's gate: every page's header and
  footer under a toast, Training's run bar notice, Datasets' Use for training, Models' search; no page raises a toast
  of its own until LR3a and LR4 wire them.)*
  *(The review of LR2b, 2026-12-07, fixed on `wt/lr-roots`: the guard draws only in a line the listener declares
  (`progress_on`), else answers with Gradio's error in the safe words, its limits recorded in §6 "Unexpected errors, as
  built"; Training's Start declares no line yet, so its unexpected error is the Error toast's until LR3a; the away
  notices' first readings and stop kinds (§6); `.toast-wrap` re-placed as the page scrolls, a press counting only until
  the focus or the keyboard moves on, and back under the header once no toast is shown; Diagnosis' and the diagnose
  route's catch-alls; the handlers' own notices (`training_console.notice_html`: Training's Start and Stop, the drawer,
  Fine-tune's Start) carry the shared live roles; **registry problems** now in parts too
  (`workspaces.registry_listing_notice`, the one `listing_notice` shape): Datasets' versions, Evaluation data import's
  workspace line and Test's version line draw the registry listing's notice, its words under Details ›.)*
- **LR2c, the overflow strategy** (LR-D2, LR-E3). Words beside a control drop whole under its group by CSS first (a
  wrapping row whose last item is the words); the shared `besides()` (shell.py:1732-1796) stays only where CSS cannot
  express the choice and then covers every container, so the flex bases, the `:has(.shep-why-line)` predicates,
  model_export's slot chosen in Python with `.shep-pk-beside` and `.shep-pk-ftline` (style.py:1688-1694), the Models and
  Diagnosis foot grid areas (models_page.py:2363-2401; diagnosis_panel.py:4607-4621) and Data locations' measuring
  script go as their pages move. A group alone wider than its line stacks inside itself (Search above its box with
  Clear on the box's line; actions one a line, primary first), by flex-wrap where it can, else by the pass's mark as
  `CHOICE` is set. Height folds secondary content (`style.FOLD`, `FOLD_PART`): a foot's and the footer's technical
  layers, each consequence line kept; an action foot may scroll with its content under the Next-step relation.
  *(Done 2026-12-08 on `wt/lr2cd`, browser first: a bar's group is no longer `nowrap` and wraps by flex-wrap only when
  a whole line cannot hold it, the pass marking a group it wrapped (`data-shep-narrow`, read with the mark off, as
  `CHOICE` is) for the declared stacked form; a button and a dimmed control's phrase are no longer `nowrap` (R1, R5's
  phrase part): each moves whole and wraps at its spaces only where no line of its own holds it, and the phrase is a
  24 CSS px target on its own (T1's and T4's phrase part); words of the shared kind (`shep-beside`) are the last item
  of any wrapping row, `besides()` measuring every container's. Height needed no new code: `FOLD`/`FOLD_PART` already
  fold any box by class, a foot included, and notices and the footer already keep their consequence line with the
  technical layer under Details › (LR2b, LR2e); a foot scrolling with its content exists only in a window drawn under
  its floor height, which LR2g's shell draws first; no gate line at the base has its root there. No page copy deleted:
  each goes with its page (LR1_FINDINGS, "LR2c on `wt/lr2cd`"). Regression:
  `test_a_group_and_the_words_beside_a_control_give_way_whole_under_the_standard_conditions`.)*
  *(Done 2026-12-08 on `wt/lr2cd`, the review fix (LR2c-PROOF-1): the regression now proves what the note above
  claims, at the sizes that exercise it: a group's button and a button alone in a row longer than their line at 320 px,
  a phrase longer than its line under 200 % text, a sentence longer than its measure after a control in a panel's foot
  (`besides()` over every container's words), and the stacked form wherever the group is marked; the review's six
  green broken variants now fail it. LR1_FINDINGS, "LR2 review fix on `wt/lr2cd`".)*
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
  *(Done 2026-12-08 on `wt/lr2cd`: `cutOf` asks, beside its title and box rules, for a text or value line the edge
  would cut with less than half of it above (`sliverTop`, the line and any beside it go under whole) and for a
  control seen above the edge whose tied words (`aria-describedby`, or the words' `data-for`) start right under it and
  are not (`unitTop`, its field box goes under with them); brought into view by the browser's own scroll, the shared
  caret room already brings such a line with its control (measured in the regression; no scroll margin of the pass's
  was kept, none being reproduced as needed). The one frame: the pass reads each frame's table against its width and
  marks its form (`data-shep-tbl`: `fit`, side by side `overflow: clip` with the header sticky to the area's region;
  `x`, sideways with no height cap and a header that is not sticky; `region`, a frame that scrolls down too, the
  declared `shep-tbl-region` or a page's own capped box); a sideways frame with no focus stop of its own is one (a
  named region); the identity column is pinned only while under half the frame; a left cue (`data-shep-more-l`, after
  a pinned column) joins the right one, the mask one layer per edge; the header's room is the pass's on every frame
  and every focus stop in a table's rows takes it, so model_list's own script went. `NOT_REGION` keeps `.shep-rs-top`
  only: Compare's own bar, deleted with Compare's box in LR3b; `.shep-rs-wrap` is a region again. A Details opened or
  closed lays the page out (`toggle`). No page code added; the model list's header-room script is the one page copy
  deleted, as this item says. Regression:
  `test_a_regions_edge_never_leaves_a_sliver_keeps_a_unit_together_and_frames_its_tables`; the gate on the touched
  pages: LR1_FINDINGS, "LR2d on `wt/lr2cd`".)*
  *(Done 2026-12-08 on `wt/lr2cd`, the review fix: the frame's own focus stop is taken back only once the focus is out
  of the frame, a `focusout` from it laying the page out again, so a frame whose table comes to fit while focused keeps
  the focus (LR-S, LR-D2; LR2d-FOCUS-1, P1); a wide frame takes a form, a pin and a stop only where it scrolls sideways
  itself (its `overflow-x` read with the fit form's `clip` off), so a frame its page draws `overflow: visible` keeps
  its header sticky to the region that scrolls it and gets no stop (LR2d-VISIBLE-1); both in the regression, failing
  at `de88155`. Compare's stops walked (LR1's frames walk, 18 stops; gate lines 107 at `f660010`, 65 now): C2, X2 and
  T1 fixed; C1, R2/R3 left to LR3b; X1 left where the name column is half its frame or more (DejaVu Sans at
  1280 × 720), an open design case for LR3b, and in four lines at Compare, not traced (LR3b). Slivers in a scrolled region named to LR1: the `sliver` rule's scope under
  H01, with the planner at Checkpoint A. LR1_FINDINGS, "LR2 review fix on `wt/lr2cd`".)*
- **LR2e, the footer summary** (LR-D2, LR-S O10). `app._runtime_footer` (app.py:72-102) joins every issue into one
  mark (96-99): instead, an issue that limits what the reader can do keeps its consequence line, the others merge into
  one summary naming their kinds with a way to view each, and the versions go under its Details. No exception's raw
  text is shown anywhere in it, Details included: its own failure line (app.py:91-93) stops showing `({exc})`, and the
  probe's issue words that embed an exception's text (version_checker.py:116, 135, 170, 205, 210) give the consequence
  and a summary, the exception going to the service log.
  *(Done 2026-12-07 on `wt/lr-roots`: `version_checker.Issue` in the report's `issue_parts`, `issues` built from it for
  the API; no exception text in either, each import or probe failure logged with its traceback; the footer as above,
  its own failure "Runtime status unavailable: the environment could not be probed." with `logger.exception`.
  Regression: test_runtime_status.py's footer with 0, 1, 2 and 4 issues and a server path and markup in an exception
  reaching neither the footer nor its Details, both logged.)*
  *(The review of LR2b, 2026-12-07.)* **The open runtime API (R0-RV-SE-4):** each probed module's ``error`` (torch,
  torch_geometric, the retrieval backends, the PyG native extensions) carried the import's own text in
  `GET /api/v1/system/runtime`; it says `version_checker.NOT_IMPORTABLE` now and the text goes to the service log.
  **A test turned red by the footer's new height (R2-TR-1), recorded as found:** the footer is 28.3 px with no issue and
  29.75 px with one where it was 32 px (1280 wide), which moves the edge of Datasets › Import package…'s body onto a line
  of text: `test_webui_datasets_packages.py::test_the_results_box_says_what_it_does_beside_it_under_any_footer_in_a_browser`
  fails since 85828a3 at 1280 × 720 under the "none" and "one line" footers with BACKLOG 101's signature
  (`#shep-ds-pkg-body` fades its last 28 px over no line, "disease" 4 and 2 px below the edge, no cue). Its verdict is
  kept; it stays red until LR2d's text-line cut and is on LR1's known-defect list. A change to the footer's or the
  shell's height runs the footer-dependent walks (datasets_packages' "under any footer" walks, the package walk, and
  Diagnosis' three short-window walks: `test_diagnosis_panel.py::test_a_short_window_folds_the_cards_identity_and_keeps_every_input_usable`,
  `::test_a_card_with_nothing_more_to_fold_leaves_one_scroll_region_and_run_in_view` and
  `::test_the_stop_question_takes_the_card_actions_place_and_leaves_the_inputs_usable`, and `test_webui_shell.py`'s
  two sweeps that grow the footer: `::test_diagnosis_fields_never_end_at_a_title_over_its_moved_box_as_their_room_changes`
  and `::test_real_regions_draw_the_chevron_and_give_the_band_back_as_they_scroll`, since LR2j
  `::test_real_regions_keep_their_cue_on_their_edge_and_give_a_cut_back_as_they_scroll`).
  **Two shell sweeps stand in a footer LR2e no longer draws (the recheck of the LR2 roots lane, NEW-6), recorded as
  found:** they replace the footer's lead with `status_mark('warn', '')` (their comment calls it the product's own
  warning mark) and grow its `.shep-st-w`, where LR2e draws each line as a `marked_line` (the mark in its own column).
  They read the lead they drew, so they pass, but sweep the room under a footer shape the product no longer has. Left
  to LR1's lane, which owns `test_webui_shell.py`'s walks: stand the lead in with `marked_line('warn', …)` or with the
  footer `app._runtime_footer` draws from an `issue_parts` report, read its words through the footer box, and correct
  the two comments. *(Done at the integration of LR1 and LR2, 2026-12-07: both sweeps replace the footer's lines with
  one `renderers.marked_line('warn', …)` line, the shape LR2e draws, and count its lines through the footer box
  (`.shep-rt`'s words, the mark aside), putting the footer back after. The chevron sweep's controlled case also leaned
  on the old footer's height: LR2e's two lines are 42 px at 1280 × 720 and leave Patient ID's field whole above the
  fields region's edge, so no cut and no chevron, at 411001d with either stand-in; the sweep now pads the footer until
  the region's uncut edge lies inside Patient ID's input, as the fields sweep steps it.)*
  **Three Diagnosis walks red since 85828a3 (the recheck of the LR2 roots lane, NEW-1), recorded as found:** not the
  product's: they counted the footer's lines through `.shep-rt .shep-st-w`, which LR2e's footer no longer draws (its
  lines are `marked_line`s), so they read 0 lines, and their stand-in report held only `issues`, the shape before
  LR2e, which the footer draws as limiting lines. They read the footer's box (`.shep-rt`) now and stand the probe in
  with LR2e's report (`issue_parts`: no CUDA device, which limits, and cuVS without cupy, the summary line); the three
  pass at their windows with no geometry finding left (fix2, 2026-12-07).
- **LR2f, cascade layers** (LR-E1). One explicit order for Gradio's unlayered CSS, the shared CSS and the page CSS,
  introduced on the pilots' pages only, with their behaviour compared under §5.1's conditions before and after; it is
  judged by that effect, never by a count of `!important` removed. If the order cannot be held, the step reports why
  and the pilots go on without it.
  *(Not built 2026-12-08 on `wt/lr` at `432887a`: the order cannot be held, so the pilots go on without layers and
  every style sheet stays unlayered as it is; no product code changed. **Why.** Gradio 6.30's own CSS is unlayered
  `<link>` sheets, nine before the head's one style element and about twenty-five component sheets loaded after it as
  components mount, with 152 `!important` of its own; an unlayered rule beats every layered one whatever its
  specificity, Gradio's inline styles beat every normal rule, and `!important` reverses the layers' order. **Tried**,
  each against `432887a` (Chromium; the owner's window 1850 × 960, 1280 × 720, the 320 CSS px reflow and 200 % text
  by the browser's own setting; evidence `evidence/integrate2/lr2f/`): (1) the shared sheets (`HELP_CSS`,
  `SHELL_CSS`, `TAB_GROUP_CSS`) in `@layer shep-shared` and every page's in `@layer shep-page`, in that order, Gradio's
  as served: Gradio's rules won on 221 of Training's 286 drawn elements at first use (Models 159 of 202, Datasets 104
  of 145), under every condition. The area switch and the chips lost their look, region titles fell from 20 to 15 px,
  fields lost their borders, select lists stayed drawn after Tab left them (G1's rule lost), Training's hidden stop
  confirmation was drawn, and at 200 % text the chips lay over the research tabs, so the walk could not open Models or
  Datasets. LR1's gate on the pilots' states: Training's 2, 2, 7, 2 and 2 lines (1850 × 960, 1280 × 720, the reflow,
  200 % text at both windows) became 6, 6, 12, 19 and 18 (`field-border`, `focus-cue`, `left-open`, `overlap`,
  `focus-covered`); Models' M1_foot and T1_results gained 55 lines and lost 2 (`field-border`, `left-open`,
  `target-size`, `sliver` among them); Datasets' import gained 2 and lost 4. (2) The same with Gradio's sheets put
  under ours by a head script that re-imports each of its links into a lowest layer and switches the link off: the
  only way short of patching Gradio, and itself a second path for Gradio's CSS. The look came back, but the reversed
  `!important` order let shared rules beat the pages' overrides of them. Training's stop confirmation ("■ Stop
  training", "Keep training") was drawn at first use (`.shep-bar`'s `display: flex !important` over
  `.shep-rb-confirm`'s `display: none !important`; no gate rule reads it), its run bar's gaps and alignment changed,
  and at the reflow the Run name field was cut (`clipped`, `in-view`); Models' order controls wrapped; Gradio's own
  `<style>` in its page stayed unlayered over the shared root colour. Holding the order would mean restating every
  page `!important` that overrides a shared one, and every shared one that meets a Gradio inline style, page by page:
  not a minimal, reversible change. Not run: Firefox, real browser zoom.)*
- **LR2g, the shell at 320 CSS px and in short windows** (LR-D6, LR-S O3, O5). The frame, the header (chips, area
  switch, tabs) and the footer reflow at 320 CSS px wide with no sideways page scroll, and nothing sticky or fixed takes
  most of a 320 × 180 window. No minimum size draws a page larger than its window: `STACK_FLOOR_WIDTH` (864 px) stops
  being a draw floor, and a side-by-side window under `FLOOR_HEIGHT` is drawn at its own height, the frame still not
  scrolling, secondary content folding or an area's actions scrolling with its content, one vertical layer per area.
  The shell's part is built here; each page drops its old floor as it moves (LR3, LR4), and until a page moves its code
  keeps the old floor. The walk's `floor` rule below the floor and its stacked branch, and test_webui_shell.py:6817-6823,
  are rewritten; 1280 × 640 is the short stop that shows it.
  *(2026-12-07, at the integration of LR1 and LR2: **G1 joins LR2g** as one shared shell fix, not a page's: a Gradio
  6.30 select's option list stays drawn after the real Tab leaves the select, over what lies under it (reproduced in a
  bare Gradio app: Gradio's own behaviour, the gate's `left-open` on every page with a select); the shell closes a
  select's list when the focus leaves it. **G2 joins LR2 beside LR2g** as a shared root in `shell.picked`, which wires a
  Dropdown's blur as its choice event, so a focus that chose nothing still sends a request (on Training it redraws the
  run view and dims the Continue drawer's "▸ Continue Training", the gate's `tab-reach`): a blur that chose nothing
  sends nothing, while every pick stays one event
  (`test_every_select_choice_in_the_dashboard_is_its_one_event_per_pick`); LR3a confirms Training. Neither is built
  yet.)*
  *(Done 2026-12-08 on wt/lr2g, G1 with it; G2 is not this lane's. **The shell holds no draw floor:**
  `style.STACK_FLOOR_WIDTH`, the width the layout pass wrote for the frame (`FLOOR_VAR`) and the frame's `min-width`
  are gone, side by side the frame is the window's height (`100vh`, not `max(100vh, 720px)`), and `shell.area()`
  decides every mark on the window's own size; `FLOOR_WIDTH` only says where side by side is tried. **How a page that
  has not moved keeps its floor:** the shell keeps none and no list of pages; what remains is the page's own code,
  drawn as it writes it: its `--shep-panel-min` (which decides side by side and is never a draw floor) and, stacked,
  any minimum its own content sets (a cell kept on one line, a table's columns), where the document scrolls sideways
  around that page alone until it moves (LR3, LR4). Measured at first use, every page stacks at 640 and 320 CSS px
  with no sideways scroll and is side by side at 1280 × 640 with the document still. **The header** (O1, LR2h's list):
  the brand's reserved px width (`style.BRAND_WIDTH`) is its width as drawn (`--shep-brand-w`, the header pass's
  measure), the brand takes a line of its own where one line cannot hold it with the area switch, the chips their
  wrapped line whole where it cannot hold them beside Settings (`shep-chips-alone`, a chip's words wrapping there
  instead of ending in an ellipsis), and the area switch, Settings,
  the research tabs (`min-height` at the compact line height) and row 1 grow with their words; the chips' cap is
  22.5rem and their words' line the compact line height. **G1:** one rule in `style.SHELL_CSS`, a select's option
  list (Gradio's `.options`) drawn only while the focus is in its select (`:focus-within`): no script, no event, no
  value or focus changed; Gradio's own `aria-expanded` is left as Gradio sets it. **The walk:** `open` waits for the
  page to hold still before it clicks a tab (the header reflows with the window now), and `floor` holds every
  window at its own size (frame no larger than the window, side by side no taller; no sideways document scroll; side
  by side no document scroll; nothing fixed or sticky over half the window), `effective_size` and `at_floor` are gone,
  and test_webui_shell.py's old 6817–6823 is `test_the_floor_rule_holds_every_window_at_its_own_size`. Regressions,
  failing at `f660010`: `test_the_shell_reflows_at_320_and_draws_a_short_window_at_its_own_height`,
  `test_the_header_holds_its_words_at_the_browsers_doubled_text_size`,
  `test_a_selects_list_is_drawn_only_while_the_focus_is_in_its_select`,
  `test_the_real_tab_leaves_no_list_drawn_on_a_page_with_a_select`. The gate's lines before and after: LR1_FINDINGS,
  "The LR2g lane".)*
  *(Done 2026-12-08 on wt/lr2g: **G2**, in `shell.picked` alone. Gradio 6.30's single-select Dropdown ends a pick by
  blurring its own box (inside an option's mousedown, or in the microtasks of the Enter that chose) and sends the same
  `blur` for a focus that chose nothing; its `select` misses a pick by keys, and its `change` follows the server's
  writes and misses the value chosen again, so no Gradio event alone is the pick. The shell's head script
  (`shell.PICKS_HEAD`, part of `SHELL_HEAD`; listeners in the capture phase, no event stopped, nothing Gradio draws
  or keeps changed) arms the box an option's mousedown or an Enter is in until that task ends and records its blur
  while armed as a pick; `picked(select)` gives the select, once, a hidden number and a blur step that runs in the
  browser alone (no request), counting the blur in it only when the script recorded a pick, and returns the number's
  change: one request per pick (an option clicked; one reached with the arrow keys, or put first by a typed filter,
  and taken with Enter; the value already chosen chosen again), none for Tab, a filter left with Tab, Escape then
  Tab, a click elsewhere or the server's write. A page served without the dashboard's head counts every blur, as
  before. No page changed: the 22 selects wired through `picked` take it. Regressions, failing on `f7984f7`
  (`picked` as at `f660010`):
  `test_one_pick_of_a_select_is_one_request_and_the_pages_write_is_none` (ten acts, with `PICKS_HEAD`) and
  `test_every_select_choice_in_the_dashboard_is_its_one_event_per_pick` (the wiring); the shared UI walk's two
  `tab-reach` lines on Training's Continue drawer are gone (LR1_FINDINGS, "The LR2g lane, second assignment"). LR3a
  confirms Training. **Recorded for Diagnosis' move (LR4), not fixed here:** its own head script
  (`diagnosis_panel.INPUTS_HEAD`) counts every `focusout` of the Reference cohort as an edit of the inputs (its copy
  of "the blur is the choice"), so Tab passing that select still hides a shown answer by the page's answer gate,
  now with no request; it would count the pick the shell records instead.)*
  *(Done 2026-12-08 on wt/lr2g, the review of lane G: **the shell cuts nothing a page draws** (LR2G-CUT-1). With the
  floor gone, Gradio's own `.gradio-container` (`overflow: hidden`) and the shared panel (`.shep-panel`, hidden for its
  corners) cut what a page that has not moved still lays out wider than the window, out of reach where `f660010`
  scrolled sideways to it: Training's Run name, Start's reason and Details, Models' Export and Clear, Datasets'
  "Settings › Data locations", Settings' runtime stop. Stacked, both now draw their overflow (`style.SHELL_CSS`'s
  `STACK` block); the frame stays the window's width, so the document scrolls sideways around such a page alone,
  by what its own content needs, until it moves. Measured at first use: Training 17, 195 and 337 px at 640, 462 and
  320 CSS px, Diagnosis 20 and 91 px at 462 and 320, Models 92 px at 320, every other page none. A frame taking its
  content's `min-content` width, the review's suggestion, was measured and not taken: it widened Fine-tune, Settings
  and Datasets at 320 (by 71, 18 and 45 px) where nothing overflows, and missed most of Training's (its frame 586
  px, its content 657). **The proof** (LR2G-GATE-1): `test_the_shell_reflows_at_320_and_draws_a_short_window_at_its_own_height`
  asks the frame's part of `floor`, `region-nested`, `reflow-keeps`, the header, and a check that no box of the shell
  (the frame or a shared panel) cuts a control or a line of words anywhere (`_CUT_JS`), at 1280 × 540 too
  (LR2G-A11Y-1); the gate's `page-sideways`, `in-view`, `clipped`, `narrow-box` and `overlap` at the same stops are the
  pages' own, listed by step in LR1_FINDINGS, "The LR2g lane, the review's fixes". The note above said the document
  scrolled sideways around such a page and that every page stacked at 640 and 320 CSS px with no sideways scroll: at
  `80b0f7d` the frame cut what ran past it, so neither held, and the measure saw no scroll for that reason. §3.1's LR-D6 row still names
  `STACK_FLOOR_WIDTH` and §3.3's OWN-SW5 record is superseded: left to the integrator.)*
  *(2026-12-08, the integration: **the accepted interim** (the planner, LR2G-CUT-1): until LR3 and LR4 move them, the
  pages that have not moved are drawn past their panel's border at stacked widths, the document scrolling sideways to
  them, nothing cut or out of reach; checkpoint A shows it with screenshots and asks the owner (Checkpoint A, below).
  §3.1's LR-D6 row and §3.3's OWN-SW5 record are corrected.)*
- **LR2h, the type scale in rem** (LR-S O4). The shared font-size tokens and the controls that inherit them, Gradio's
  theme text sizes included, move from px (66 `font-size` declarations in style.py) to rem, so that they follow the
  browser's default font size; no page converts its own, and borders, gaps and other sizes are not converted
  mechanically. At the default size (16 px) today's hierarchy is kept (20, 15 and 14 px: 1.25, 0.9375 and 0.875rem);
  at a larger setting the layout reflows and no text shrinks to offset it; no second font-size preference or setting
  path. A `font-size` left in px is listed with its reason. *Regression:* the tokens' computed sizes at a default size
  of 16 and 32 px, the 14 px floor read as 0.875rem of the setting, and the pilots' screenshots at the default size
  matching today's type.
  *Built (2026-12-07, `wt/lr-roots`).* The four tokens (`--shep-title-size`, `--shep-body-size`, `--shep-key-size`,
  `--shep-label-size`) and the theme's text sizes (`app.TEXT_SIZE`) are rem. The 190 page and shared `font-size`
  declarations are routed through the tokens: style.py 66, training_console 34, diagnosis_panel 28, finetune_page 15,
  charts 11, models_page 11, data_locations 9, test_page 7, help 4, datasets_page 3, renderers 1, evaluation_import 1.
  The charts' canvas axes take the key size from the plot's own box when a chart is drawn, and their room grows with
  it; a setting changed while a chart is shown applies when it is next drawn. **Left in px:** the close glyph ×
  drawn in a px hit box, an icon sized with its box (`test_webui_type_scale.KEPT_PX`): Diagnosis' change-notice
  dismiss and drawer close, Training's dataset details close (28 px square), the help bubble's close (26 px box).
  **JS checked at 32 px:** the shell's layout pass reads rem through the root's computed size and every text measure
  from the browser (it runs, stacks every pilot, no sideways scroll at 1850 × 960 or 1280 × 720); the help bubble
  opens and places (below); the charts as above. *Regression:* `tests/unit/test_webui_type_scale.py`, under
  Chromium's own default-font-size preference: at 16 px today's sizes, at 32 px the tokens, the theme's sizes, a
  label, an input, a button, a tab, a table cell, the bubble's text and every text on Models doubled, none under
  0.875rem of the setting; and `chart_host.cjs`' axes scenario. On the pilots at 16 px, 480 texts compared with
  0d4d1a0: no size or line height differs.
  **What breaks at 32 px**, as listed by the evidence harness (text out of its own box, or drawn over another),
  for the step that owns it:
  - *Every page's header (LR2g):* the brand's reserved width is px (`style.BRAND_WIDTH`, 156 px), so
    "SHEPHERD-Advanced" runs under the area switch's first tab; the level-2 tabs and Settings keep a 32 px box
    (`--shep-tab-h`) and their words stand out of it; the two header chips draw over each other.
  - *Training's run bar (LR3a):* the ▼ markers of More training settings and Model stand out of their boxes (Start and
    Continue… grow with their words since the review of LR2b, above).
  - *Models, detail and Results (LR3b):* ↑ Back to the list stands out of its box; the marks (synthetic, not in use)
    and the Results table's Train/test overlap (R10) summary stand out of their boxes; the Models page's own copies of
    the summary rule (`.shep-rs-fold`, `.shep-rs-cmp … .shep-rs-gfold`, `.shep-mp-fold`, `line-height: 24px`) go with
    the page. *(Fixed at the shared root by the review of LR2b, R2-TR-3: the shared Details › summary, record fold and
    version units' summary take `line-height: 1.5rem` (24 px at the default), and Copy (`button.shep-copy`) and a field
    row's button (`.shep-field-row > button`, Training's Start and Continue… among them) a `min-height` in place of their
    px height, so they grow with their words; `test_webui_type_scale` pins both at 16 and 32 px.)*
  - *Datasets › Import package… (LR3c):* stacked, the panel lies under the Workspaces list, below the first view at
    1280 × 720 (its Copy grows with its words since the review of LR2b, above).
  - *The help bubble, every page (LR4, the help bubble's move):* its width is still a px measure
    (`help.BUBBLE_MAX_WIDTH`, 320 px), so at 30 px text the operator chip's bubble is 944 px tall and runs 33 px past
    the window's foot at 1850 × 960; its close × stays 20 px beside a 28 px Esc keycap.
- **LR2i, compact navigation** (LR-S2 §2). *Built (2026-12-08, `wt/lr2i` from `df0c96d`; LR1_FINDINGS, "The LR2i lane,
  compact navigation").* When the header has no room for its full form, the shell presents the same two `gr.Tabs`
  compactly; at normal widths nothing changes (at 1850 × 960, 1550 × 830 and 1280 × 640 the header is drawn as at
  `df0c96d`, its classes and its 84 px the same; with a long chip, 1280 × 640 takes D10's second line as it did then,
  since the review fix below). **Gradio's own form first:** `overflow_behavior="menu"` was read from
  Gradio 6.30's built Tabs and not used: one "More tabs" button per `gr.Tabs` (two for the two levels), no
  `aria-expanded`, Esc or group labels, and a selected tab moved into its menu is not named, only the button marked.
  **When** (the head script's `layout()`, from the full form's own widths as the browser draws them, never from the form
  it sets, so it never flips back and forth): the brand, the area switch and Settings no longer fit one line (the line
  the full form gives them, with its 16 px insets and 24 px gaps), or the research tabs with their groups' gaps no
  longer fit theirs, or, in a short window (`style.SHORT`, the shell's existing mark for denser headers, under
  `SHORT_BELOW`), row 1 would need D10's second line even with the chips in their short words (a chip's whole words,
  a job's details, never decide it: the review fix below); no share of the window decides it. The tall
  windows of D10 (1080 × 1920, 1100 × 1050) keep the full form, two header lines. **What:** one control
  (`#shep-cnav-btn`, a disclosure button with `aria-expanded` and `aria-controls`, its accessible name "Areas and
  pages: Research, Training" since the review fix) names the area and the page shown, the stage beside it as the hint's plain words (its `aria-describedby`),
  and opens a list in the flow under the header (`nav` "Areas and pages", covering nothing): Diagnosis (clinical),
  Research (pre-clinical) and its stages as labels with the pages in `TAB_GROUPS` under them, ⚙ Settings
  (`shell.COMPACT_NAV`, built from `LABELS`, `STAGES` and `TAB_GROUPS` alone, drawn by `createElement` and
  `textContent`); the page shown `aria-current="page"` with the accent bar, text and weight. Esc closes the list and
  gives the focus back to the control, the arrows, Home and End move between items, the focus leaving it or a click
  elsewhere closes it. An item works the same tab button a click would (`ShepShell.go`, the cross-links' own path;
  disabled exactly while its tab is): a pick sends exactly the requests the same tab clicks send for its path: one
  select for a page of the area shown; from Diagnosis, Research's select, then the page's (and the first page's as
  Research first opens; Research's select briefly names the last research page shown); no page state, event or request of its own, D8
  unchanged. **Research's first opening** (found here, at the shared root a notice's link takes too): Gradio draws the
  research tabs, then sends the page they show its select and renders that page, and a click on another page's tab
  before that render was undone by it (Models asked from Diagnosis, by a pick or by `ShepShell.go`, landed on Training);
  `goTo` now clicks once both location writers have been sent and a frame drawn after them (`sent`'s count; a second
  after the tab is drawn should they not come). The chips keep their marks and short words (`chips.Chip`'s `short`:
  "Operator controls: on", "Read-only", "GPU job: training", "GPU: in use"; the whole words a screen reader's, the ⓘ one
  click away); a refusal's phrase stays beside its control on the page. The full rows stay laid out, hidden from sight,
  pointer, keyboard and assistive technology in a clipped box, so the pass reads their widths in either form; a focus
  they held goes to the control, and back to the selected tab when the full form returns; nothing of the page is
  remounted, so input, selections and job state stay. **Measured** (Research › Training, the stood-in footer): the
  header's foot at 640 × 360 167 → 89 px, at 320 × 568 361 → 167, at 320 × 180 361 → 167 (there the selected tab and the
  stage lay below the window at `df0c96d`, and the control and the stage are in view now). *Tests:*
  `tests/unit/test_webui_compact_nav.py` (new: the list from the shell's mappings, the chips' short words, and in a
  browser at 640 × 360, 320 × 568, 320 × 180 and the owner's two windows: where the reader is named in view, no
  separator at a header line's ends, the groups apart, the header's controls inside and uncovered, the primary action
  reached and its refusal beside it, the control by the real Tab, Enter, Esc and the pointer, picks counted in location
  requests, a window's change keeping page, input and focus, Research's first opening landing on the page asked; at
  `df0c96d` 16 of 25 fail, among them the 320 × 180 window's "where" relation and the shell's own path landing on
  Training); `test_no_header_element_covers_a_tab_at_any_width` restated as relations (its pins of the header wrapped at
  1280, the brand beside, the chips alone at 320, the tabs' line counts and separator counts, and the 19 px gap figure,
  retired to visual review); `_HEAD_JS` reads the compact form's parts; the shared walk opens a page through the control
  where the tabs are hidden (its item named as its tab, `shell.LABELS`), and reads the stage beside it
  (`tests/fixtures/browser.py`). *For the owner (checkpoint A):* the brand is kept visible in the compact form (a line
  of its own at 320); in a short window a chip naming a long GPU holder (the lock's command, at its cap) or a job
  stopping takes D10's second line at the display floor while it lasts, as at `df0c96d`, the tabs kept (the review fix
  below; before it, those states turned the header compact up to about 1450 CSS px); side by side and compact
  (Diagnosis under 200 % text at 1280 × 720), the open list pushes the page's regions down while it is open. *Not
  run:* Firefox, a screen reader. *Review fix (2026-12-08, `e4e368f`, `ee861cc`; LR1_FINDINGS, "The LR2i review's findings,
  fixed"):* the list opened brings the page shown's item into view (at 320 × 180 it opened below the window), and Esc
  or a pick gives the focus back to the control in view; in a short window the compact form is decided on the chips'
  short words, so a job stopping or a long GPU holder no longer turns the tabs into the control (the header at the
  owner's windows, 1440 × 800, 1366 × 768 and the floor is now as at `df0c96d` in every chip state compared); the
  chips are measured the same way in either form (no width depends on the path to it); of two choices the last wins;
  the control is named "Areas and pages: …"; the header test holds all three area switches and the separator inside
  its gap. Left, with reasons: the Tab order of the chips' ⓘ before the control (the shared header's DOM, with a
  screen reader run, at integration); question 7 below (DR-10) describes the header before LR2i and LR2i's questions
  ("For the owner" above) are not yet in that list, which is shared with the other lane, so both are for the merge
  (done by LR3c's finish, 2026-12-08: question 7's built line and questions 11 to 13);
  the help bubble opening over the compact control at 640 × 360 (`help.py`'s placement, its own item).
- **LR2j, the scroll cue without a reserved band** (LR-S2 §3). *(Built 2026-12-08 on `wt/lr2j` from `df0c96d`.)*
  **Measured first** (first use, the walk's stood-in footer, `df0c96d`): no code widened a cut for the chevron. The
  band was the room a content rule's cut gives up at a region's top state (a lone title, a line or a box the edge would
  cut, a control parted from its tied words), and H01 drew its chevron there where that room held 14 px: Diagnosis'
  fields at 1280 × 640 (21 px, over "Patient ID (optional)"), Runtime settings at 1280 × 720 (41 px, over "Memory
  allocator"), Data locations at 1550 × 830 (14 px). DR-9's own case, Runtime settings at 1280 × 640, had no cut, its
  fade over its last line. **Built:** the chevron retired with its least band (`shell.py`'s `mark()`, the box layers
  it set and `owners`; `style.py`'s `--shep-more-gap`, `--shep-more-mark-w`, `-h`, `--shep-more-chev` and
  `--shep-more-mark`): nothing of the cue lies outside the region, its fade or edge cue being its own layers; the cut
  rules and their top-state-only room stay, given back as soon as the region scrolls (H01's give-back kept); the
  region's own scrollbar is never hidden by the shared style; no arrow is built (a clearer cue is the owner's to ask
  for from real screens). **Found and fixed at the same root** (the cue covering the focus, LR-S2 §3): the room every
  region keeps under what it brings into view was a fixed 32 px while the fade reaches over one and a half of the
  region's lines, so under the browser's 32 px text Settings › Data locations' Check and Save, brought into view by the
  Tab at 2560 × 1440, sat 11 px under the fade (its folder box's first line 1.5 px); `--shep-caret-room` is now
  `calc(2.25 * var(--shep-body-size) + var(--shep-space-1))`, one and a half of a region's lines (Gradio's line height,
  1.5) and a step: 37.75 px at the default 16 px, 71.5 px at 32 px (the body size 30 px there, `--shep-space-1` a
  fixed 4 px: 4 px over the fade's 67.5 px reach; Q-DOC-1 of the review). **Regressions** (relations, each failing at
  `df0c96d` and passing after): `test_a_regions_cue_is_its_own_edge_and_its_cut_is_given_back_as_it_scrolls` (a stand-in
  page: no ink or layer in the room a cut gives up, a region with no cut as tall at its top as scrolled, the cue drawn
  while more lies below and gone at its end, after a toggle that shuts what overflowed, emptied or grown, what lies
  past the edge reached by the wheel, Page Down and End and Tab, the focused field above the cue, under the browser's
  32 px text too, and the cut's top-state lifecycle H01's tests held),
  `test_the_scroll_cue_lives_on_the_region_and_its_scrollbar_is_never_hidden` (the style sheet),
  `test_real_regions_keep_their_cue_on_their_edge_and_give_a_cut_back_as_they_scroll` (the real app at 1280 × 720 and
  1280 × 640) and `test_a_control_the_focus_brings_into_a_region_is_never_under_its_cue_at_the_doubled_text` (the real
  app, LR1e's `text-200` at 2560 × 1440). They replace H01's two chevron tests, the real-app chevron test and the
  chevron token's contrast case. Screenshots (before and after, top, middle and bottom): `evidence/lr2j/shots/`.
  LR1_FINDINGS, "LR2j".
  *After the independent review of lane Q (2026-12-08; LR1_FINDINGS, "LR2j: the review's fixes").* **Q-COVER-1
  (P2), fixed at the shared root:** LR-S2 §3's "the cue covers no text in use, no operable area and no focus" was met
  for the focus only; at a region's top the fade lay over controls and a field's note, at the owner's windows too
  (Runtime settings' "What each allocator does" wholly in it at 1550 × 830, Data locations' "Advanced: source ›"
  19 px into it at 1850 × 960, Display's choices, Training's Model disclosure at 1280 × 720 and its Device note,
  "Choose cpu." faded almost out, at 1280 × 640, Fine-tune's Reset to reference and fields, Test's R10 evidence
  help). `shell.py`: at a region's top state no fade is drawn where it would reach a control or a line of a field's
  own words (its label, its note, the words tied to a control; `covered`), the region drawing the edge cue (under
  its content) instead, and the cut sends a control or a field's words its edge cuts under it whole at each step
  (`sliverTop`'s `every`); a line of reading text shown by half or more stays, as over the edge cue anywhere.
  Scrolled, content passes the edge under the fade as before. Regressions, each failing at `d3a9968`: the stand-in's
  `cu-ctl`, `cu-cutb` and `cu-note` in `test_a_regions_cue_is_its_own_edge_and_its_cut_is_given_back_as_it_scrolls`,
  and `test_at_its_top_no_regions_fade_covers_a_control_or_a_fields_own_words` (the real app, five pages at the
  owner's two windows, 1280 × 720 and 1280 × 640). New cuts it gives: Fine-tune 1280 × 640 55 px, Runtime settings
  1550 × 830 26 px, Fine-tune 1280 × 720 19 px, Training 1280 × 720 18 px and 1280 × 640 12 px (question 10).
  **Q-BAND-1 (P2), documents:** reconciliation (A) and questions 6 and 8 said the band was retired; the chevron and
  the band kept for it are, the room a content cut gives up is not: corrected, and put to the owner as question 10.
  **P3s:** Q-DOC-1 (71.5 px, above), Q-DOC-2 (the style test's docstring), Q-TEST-1 (the real-app focus check
  takes a text area again, judged by its first line), Q-TEST-2 (the cue's reach read from the page: the fade from
  the pass's length, the edge cue from its computed inset shadow; one token for `fadeAt` and the caret room is left,
  the focus tests at 1x and 2x text checking their outcome), Q-TEST-3 (the new real-app test fails on a band
  reserved on every region: no region would still fade over its reading text), Q-PROOF-1 (the first-use and empty
  layout walks on this fix, line for line the recheck fix tree's record: 76 and 144, LR1_FINDINGS); Q-DOC-3 (`UI_LEDGER.md`'s OWN-SW10/H01 row) is left to the integration, to keep the
  merge clean.
- **The integration of LR2c/d/g and LR2f** (on `wt/lr`, 2026-12-08; LR1_FINDINGS, "The integration of LR2c/d/g
  and LR2f"). The merged head `b4a9b9b` checked once: the non-browser layer of every unit file changed since `f660010`
  and the shell's, no failure; 226 browser tests, 200 passed and 26 failed, each failing line a base or lane line but
  two, both the test's: Diagnosis' Details drawer test read its region's room at the top state, which LR2d's shared cut
  makes shorter (fixed); the layout walk counted a target its region had scrolled out of view as meeting the foot's
  Start phrase at 1280 × 640 (Test's "Register when the run ends"; the walk's `target-size` rule fixed, with a
  self-test: 21 such lines leave the four layout walks, T4's Diagnosis Explanations and Settings torch.compile parts
  among them). Fixed at the shared roots, each with a regression that fails on the merged head: a refusal printed
  after a traceback is a build's reason alone again (`d05a66a`, the tail's one-line rule kept); the research tabs draw
  no group separator in a row the browser wrapped (DR-3, `tabLines`); a key-value list narrower than
  `style.KV_STACK_BELOW` (22em of its own text: every list of a panel at 320 CSS px, none at the owner's two windows)
  draws each key above its value (DR-4); a select's list the focus has left says it is closed (`aria-expanded`,
  A11Y-1, `shell.SELECT_EXPANDED_HEAD`; a screen reader not verified); the shared walk measures each stop with the
  pointer at rest and no help bubble open (WALK-POINTER-1: Test's "↻" line at 1280 × 640 shows again, T-A, LR4). The
  gate's `sliver` rule is unchanged (LR2d-GATE-1, a question at checkpoint A).
- **The recheck of the integration** (2026-12-08; LR1_FINDINGS, "The recheck of the integration"). Fixed at their
  roots, each with a regression that fails first: the walk's `target-size` rule keeps a target its own region has
  scrolled out of view and measures a pair only where both are drawn or the same region moves both (RC-TS-1: the
  integration's rule had taken every scrolled-out target out of the set, so two meeting under one region's fold were
  measured at no stop; the four layout walks give the fix tree's lines exactly, so the 21 lines it removed were all
  across a region's edge); a KG edge set's checkpoint torch refuses is said in `refusal_line`'s words (RC-LEAK-1, §6);
  a data job's record an older service kept is read back by the tail's one rule (RC-LEAK-2, §6); a wrapped line of
  the research tabs led by a group's first tab is drawn on the row's edge (RC-DR3-1: the group's leading gap kept, so
  the row still wraps where a group starts, and that line's tabs moved back by the gap with a transform, which changes
  no layout). **DR-4's container also sizes its list by its content** (RC-DR4-1, beyond "only lists under 330 px"):
  on read-only Settings › Data locations at 1280 × 720 the "In effect" list moved from a 668 px row under its
  description into a 277 px right column, stacked (the arrangement 1366 × 768 and 1550 × 830 already had), and
  Import package…'s inline Details list at 320 widened from 90 to 254 px; both read as well or better, the read-only
  pair is in checkpoint A's screenshots, and DR-4's regression keeps its synthetic 288, 351 and 720 px boxes (the
  export aside and Import package… at 320 are held by the layout walks' gate, not by that regression).
- **Pass condition:** each item's regression reproduces its defect first and passes after; LR1's gate is zero for the
  touched pages and states under the conditions the item touches; no page-specific code is added.
- **Verified:** Chromium, the unit tests of each renderer and helper. **Not verified:** Firefox, until the Firefox
  host runs; real CJK fonts beyond the host's.
- **Rests on:** [LR-D1](#lr-d1-text-units), [LR-D2](#lr-d2-what-gives-way-first),
  [LR-D3](#lr-d3-sideways-scrolling-in-tables), [LR-D7](#lr-d7-trainings-two-banners), [LR-T](#lr-t-the-owners-toast-request),
  [LR-S](#lr-s-the-owners-supplement-2026-12-07-agreed-with-codex), LR-E1, LR-E3.

### LR3: the three pilots

Each pilot is judged at §5.1's stops (one condition at a time against the baseline, with its one crossing) by LR1's gate
only, its visual-review report delivered with screenshots and diffs, and the special cases it replaces deleted in the
same step. The author may make mockups and adjust the build without waiting for approval of each; they are marked
self-checked, never "accepted by the owner" (LR-S). **Checkpoint A** follows the three pilots, and **LR4 starts only
after the owner confirms the pilots' direction** there.

- **LR3a, first-run, unconfigured Training.** Exercises: the workspaces notice in the facts slot
  (training_console.py:1433-1477, 5533-5537); the listing problem (1442-1443); the failure and PyG-fallback banners
  (2001-2073, 2038-2047, 4848, 5663-5679) moved to `notice_block` with their severity kept, and a short in-place line at
  Start allowed ("This training will run slower"); handler refusals with the Ref inline (3299-3357); the run bar's
  groups (5522-5527) and its actions with their phrase (`.shep-grp-wrap`, 4819-4833, 5617-5622), R-38's one-line form
  (5552-5566) as visual review; the Continue drawer's `nowrap` row (5744-5745); the base form's grid (339, 5778-5789);
  the check row (5756-5767); D8's read-only phrase; the dense parameter forms under the shared rule (LR-S O7); the
  training job on LR2b's mechanism as a toast plus the page's state (the toast: the run did not finish, open Training;
  the failure notice: the cause, the actions, Details), and the stop-done line as a toast only where the job state shows
  the stop (§6); Start, Stop and the drawer's Start declare their line with `shell.progress_on(line)` (§6
  "Unexpected errors, as built"). *Pass:* Start, Continue… and Stop reachable and uncovered, each with its reason
  adjacent by data; the cause said once with its next step visible and its technical part under Details; the failure
  notice red at body size; the backend's allow and refuse tests unchanged and passing; Parameters' and the run view's
  labels, data and controls readable and reachable (their heights reported as visual review, LR-S O2); the toast
  evidence of §6 for Training's job; an unexpected error in Start, Stop and the drawer's Start draws
  `notify.unexpected_html` in that act's line and the Error toast says the page shows what is known (with the lines
  declared, `test_webui_notify`'s pilots test gets back its assertion that the line holds the notice after Close).
  *Deleted:*
  training_console.py:5522-5527, 5597 (copied group and button rules), 5619-5621, 5641-5643, 5714-5715 (its own reason
  forms), 3299-3313 (`notice_html`) once refusals come in parts, 5778-5789 and `NUMBER_GRID_LABEL` (replaced by
  `.shep-field-grid`), 5760-5767, the banners' markup and CSS; test_training_page.py:4292-4305 and
  test_webui_shell.py:3108-3111, 4849-4854 to visual review.
  *(2026-12-08, the integration of LR2c/d/g, from the independent design review of LR2 (its screenshots:
  `evidence/integrate2/design/`): **DR-11**, the Continue drawer's step "3. Check": "Optional: it shows the plan. The start
  checks first anyway." stands as a two-line note beside "Check checkpoint" at 1850 × 960, 1550 × 830 and 1280 × 720
  (older than LR2; at 320 it already drops under the button): draw it as the group's full-width note under the Check row
  (`.shep-bar-note`) or as a one-line phrase, with 5756-5767 above. **DR-5's recommendation for this step:** Training's
  run bar is drawn past its panel at 640 × 360 by 17 px (the display floor at 200 % zoom, a common condition; the
  accepted interim LR2G-CUT-1, LR2g's note): deleting the run bar's own minimum (5522-5527, above) here clears it
  before checkpoint A.)*
  *(2026-12-08, the recheck of the integration, RC-GATE-2: **an open gate item.** No LR1 rule reads a control drawn in
  a state where it must be hidden: LR2f's L2 variant drew Training's "Stop training / Keep training" at first use and
  no walk line said so (LR2f's note). This step adds a state-to-visibility check on the pilot's known hidden controls
  (each control a state hides, such as the stop pair with no run, read as not drawn at the walk's stops in that state,
  by the browser's own hit test, never by a mark the page sets); LR4 extends it to the pages it moves.)*
  *(2026-12-08, as built (LR3a): **the run bar** is two groups of the shared bar (`.shep-bar` groups: Dataset and
  Run name with the facts slot as the group's note, the actions with their phrase as shared `shep-beside` words and the
  job's state as the note); its own grid, the Dataset group's `--shep-grp-min`, the `nowrap` groups, the
  `max-content` buttons and the phrase's `nowrap` are deleted, so it fits its panel at 640 × 360 and 320 × 568 (DR-5:
  at `df0c96d` the page scrolled sideways by 17 and 337 px and Run name held 9.8 px); a group that is a bar of its own
  keeps a bar's gaps (shared, `style.py`), so Run name's label stands by its own box. R-38's one-line form stays
  (visual review), each part as wide as it holds; in it the facts follow Run name, the DOM's order. **The Continue
  drawer**: the parent row's `nowrap` and
  the check row's own measures are gone; step 3 is a shared bar whose note is its prompt, full width under Check
  checkpoint (DR-11). **The base form** lies on `.shep-field-grid` (the common settings' floor by
  `--shep-field-min`; `NUMBER_GRID_LABEL` and the page's group grid deleted); the drawer's own smaller text in its
  check is gone (dense by `.shep-form-dense` only). **Messages**: the two banners are `notice_block`s (a failed run's an
  error: its lead and next step, the cause printed, the run, its log and its output's last lines under its one
  Details; PyG's fallback a warning, "This training will run slower.", its text under Details), the banners' markup,
  CSS and window-default script deleted; `notice_html` draws every handler notice in the shared notice's parts (first
  sentence the lead, a runner's "Ref:" inline, the rest on its line; Fine-tune's Start and Stop go with it). Start,
  the confirmed Stop and the drawer's start declare their line (`progress_on`); the stop done is an Info toast where
  the record says `stopped`; the fast poll writes the training job's marks on every page
  (`training_manager.job_state`), so a job that ends while the reader is elsewhere is a toast ("The training job did
  not finish. Open Training to see why.") and the page's state the rest. **Checks added**: the narrow, short and
  doubled-text walk of Training, the hit-test check of the controls first use hides (RC-GATE-2) with G2's blur and
  pick, a refusal's parts with its Ref inline, the run bar label's proximity. **Left**: the `notice_html` name stays
  as the one adapter Fine-tune calls (LR4 moves that page); the drawer's label-beside-choices for Operation and Device
  (a density of the page's own, kept for step 3 at 1850 × 960 until its walk is rerun); the in-place line at Start
  for a slower run (allowed, not built); Device's hint wraps to two lines in the Parameters panel (the shared field
  grid's choice row; visual review). **After pilot A's review**: a group that is a bar of its own draws its note as
  wide as its groups (`contain: inline-size`, shared; it replaces the page's containment of the facts slot) and the
  run group grows into its line's room from its actions' width (the shared grow group), so the actions stand beside
  the inputs wherever they fit (RB-WRAP-1: at 1280 × 720 and 1280 × 640 the state note's one line, 510 px, put Start
  and Continue… on a third row and took about 100 px from the panels); Training's poll marks only the jobs Training
  starts (`job_state` names a Fine-tune child, whose state and notices are Fine-tune's, LR4; TOAST-FT-1); a stop the
  system refuses is said in words with the exception's type as its Ref, its text in the service log only
  (RAW-STOP-1); a failed run with nothing under Details says "Start again."; "Last error printed" reads the tail's
  one exception line; Fine-tune's dead `.shep-notice-t` selector is gone. Left: DR-11's browser proof (its test reads
  the markup; the review's capture at 1850 × 960 shows the prompt under Check checkpoint), the browser proof that the
  tail's Details keeps the reader's choice per job (now a markup check of its `data-keep`), the common settings'
  7.5rem label floor set by hand (its comment says so), and for visual review Dataset's and Run name's boxes on
  different left edges when stacked under doubled text. Checked again after merging `wt/lr` at `6a9044b`.)*
- **LR3b, Models search and detail, Results and Compare.** Exercises: the tools bar's search group
  (models_page.py:2332-2342; model_list.py:3792-3816) with Order wrapping whole and the declared stack; the detail
  header built by `model_name_html` (BACKLOG 99); the export aside's best-weights line (package_panel.py:1050-1076; 100
  (a)); the E.7 foot with Load's reason and Export's phrase (models_page.py:2356-2401); Results and Compare through the
  one table frame, Compare added to `models_states.VIEWS` (tests/fixtures/models_states.py:268-289), its value folds
  re-cued by the pass (BACKLOG 100 (b)), each table in the one of §2's two sideways forms it needs (the frame with no
  sticky header, or the frame as the detail's one region); the optional columns; Load's "Reloaded." as a toast only
  where the loaded state shows the result (§6); "Test this model ›" shown specifically in the screenshots at
  1850 × 960 and 1550 × 830 with a row chosen (the owner's D1), never called accepted because it can be scrolled to
  (LR-S O9). *Pass:* as LR3a's relations, with every column's fact reachable, the row identity known when scrolled
  sideways, one vertical region in the detail. *Deleted:* models_page.py:2342, 2444-2445, 2362-2396, 2426,
  1082-1087, 2499-2502 (the shade cue), 2544-2557 and 2628-2629 (Compare's bounded box), 2443 after review;
  results_segment.py:1435-1476 and 1218-1240; model_list.py:1431-1434, 1797-1813; shell.py:1294-1295; browser.py:1171,
  1187; test_webui_model_list.py:809-814, test_webui_models_page.py:3768-3770, 4151, 4155, 4160 to visual review;
  test_webui_shell.py:3931-3935 rewritten.
  *(2026-12-08, the integration of LR2c/d/g: what this step takes from LR2's lanes and the design review of LR2.
  **DR-1 (P1, the owner's D1)**: with a fine-tune with no recorded result chosen (`models_states` idle, FT1), at
  1550 × 830 the detail region ends at "Details ›" under its fade and the Recorded results / Usage history / Results
  switch and "Test this model ›" are under the edge (in view at 1850 × 960; the same at `f660010`): the facts rows push
  the record segment below the region's top state (Relation to the paper wraps to 3 lines). Give the record line with
  "Test this model ›" a place in view at 1550 × 830 with a row chosen (fold the long facts rows behind the detail's one
  Details, or the record segment above them), shown specifically at both owner windows; never accepted because it can
  be scrolled to. **DR-7**: at the owner's window the detail region's edge cuts the "Chosen results" select and leaves
  "Differences only" a half line, Compare's Export, Format and Export controls are cut at the edge, and at 1280 × 720 a
  result row's fingerprint is a sliver under the fade (older than LR2): Results and Compare onto the one table frame's
  two forms and the detail onto the shared cut, the page's shade and box deleted as listed above, Compare added to
  `models_states.VIEWS`. **DR-6**: the parent's run words break inside the date at 320 ("2026-11-" / "28 10:15";
  models_page.py:1040-1041 draws them as plain text): draw them through `renderers.run_words_html` and `bound_html` and
  delete the page copy; Compare's chosen-results chips break a fingerprint the same way. **DR-12, Models' part**: the
  list's empty text breaks the GUI place, "(Research" / "› Datasets)." at 1850 × 960: draw it as a GUI-place unit
  (`renderers.Unit`). **DR-13**: at 320 Clear drops alone under the full-width search field, and is drawn as a
  near-borderless chip unlike the other secondary buttons: the search group onto the shared `.shep-grp` with LR2c's
  declared stacked form and the shared secondary button. **From lane CD's review** (LR2d's note): **C1** at Compare, the
  detail's fade drawn over a gap with Export 25 px under the edge, not traced to the line `fadeAt` reads (Compare's
  nested capped box lies there): check it before Compare moves onto the declared region form; **X1** at C1_compare
  (Plex 1280 × 720, DejaVu 1550 × 830), the Results name column pinned yet one of two rows reported without its
  identity in a frame taller than the detail's view, not traced (perhaps the walk's vertical reading); **EXEMPT-1**,
  Results' identity cell is half its frame or more at 1280 × 720 in DejaVu Sans, so §2 leaves it unpinned and its rows
  lose their names sideways: this step chooses the form (an identity cell capped under half the frame, its fingerprint
  wrapping under the date, or another form the owner prefers).)*
  *(2026-12-08, as built on `wt/lr3b`: **DR-1**: the detail's Family, Encoder and Relation to the paper rows moved
  into its one "Details ›" (first there; the family follows from the Parent row, the encoder is the title's
  architecture), so with a disease fine-tune chosen By family the record line and "Test this model ›" lie inside the
  unscrolled detail at 1550 × 830 and 1850 × 960 (a browser regression; the after-shots). **DR-7**: Results and
  Compare are the shared table frame in the form the layout pass gives them (sideways, the "x" form, inside the
  detail's one region; its cue, focus stop and identity pin); deleted: Compare's bounded box and container query,
  `SCROLL_CUE`/`COMPARE_JS` and their CSS, Compare's own pinned column, the Results shade, `NOT_REGION`'s entry
  (shell.py), the walk's words-cue exemption and its class (browser.py); Compare added to `models_states.VIEWS`
  (`C1_compare`) and to the Models pilot's states; the B72-C3 nesting pin (test_webui_shell.py) rewritten to the
  relation (the "x" form, no vertical region of its own, a cue and a focus stop). **R6**: Compare's
  `_TOKEN_BREAKS`, `_run_id_html` and `_breakable` replaced by `renderers.name_pieces_html`/`token_html`.
  **DR-13**: Clear is the shared secondary button and, in a narrow bar group, the search field gives way to its
  text box's floor before Clear leaves its line; models_page.py's search basis and Order's `nowrap` row deleted.
  **DR-6**: the Parent, family and recorded-parent run words and Compare's training runs drawn by `whole_words` and
  `run_words_html`; `_run_unit_html` and the tree's and graph's `nowrap` copies deleted; a multiselect's chips
  break at spaces only. **DR-12**: the empty list's GUI place one `renderers.Unit`. **§6**: Load's "Reloaded." is a
  Success toast and the confirmation closes. **EXEMPT-1**: chosen form: the identity cell at its least width, its
  name wrapping at its date, time and fingerprint, so the frame pins it wherever its widest line is under half the
  frame; a trade-off for the owner (LR1_FINDINGS' LR3b section). **C1** not reproduced (no cue finding at C1_compare once
  Compare's box went); **X1** gone in Plex, and traced in DejaVu Sans: a real loss, not the walk's reading, the
  identity cell's least width (232 of a 444 px frame at 1280 × 720) set by "Measured on another server", a line SPEC
  I.12 item 13 keeps whole, so the frame does not pin it (the owner's choice, LR1_FINDINGS). Found by the after-shots
  and fixed: Order's segment labels ellipsized once the page's no-shrink row went (now `SEG_WHOLE`, kept whole in a bar
  group), and the foot's max-content Load and Export made every Models state 412 px wide at 320 (their columns may
  now be narrower than their words). Pins: `_LOAD_REASON_JS`'s width and lines and
  the optional columns per window to visual review. **Left** (the owner's time priority, none named by the owner
  or P1): H1 (Recorded results' note drawn as its help), moving the E.7 foot onto the shared bar and A1 to A5
  (models_page.py:2362-2396; under the browser's 200 % text Load and its phrase are not seen together), the export
  aside's best-weights line and 2426, T1 and N1 (past the chooser's clipping, fixed below), C1_compare at 320 × 180 (the walk's choice of two results timed
  out there; Compare is reached at 320 × 568 in the after-shots); the models export walk
  (`test_every_models_package_state_has_no_layout_finding`, which now walks C1_compare) was not run here. **Review
  of pilot B** (RV-B1 to RV-B6): **RV-B1** (P1): the group's own label "Order" stood in a 15 px block under its
  segmented control at 320 × 568, and its block was narrower than its words at every window at first use (a
  `gr.HTML` block in a bar group took Gradio's row default, `flex: 1 1 0%`); style.py keeps a group's bar label and a
  lone ⓘ as wide as what they hold, so the group's items wrap and the layout pass stacks it, each item on the group's
  edge (the bar label's centring rule now holds only while the group is not stacked). **RV-B3**: Compare's
  chooser cut "Differences only" to a 78 px box and ran the chosen chips under the select's edge at 320 × 568;
  style.py's field row keeps a checkbox at its words' width (`fit-content`) and a select with chips at their least
  width, so the checkbox wraps under the select. Both held by the first-use test and
  `test_order_and_compares_chooser_keep_their_words_whole_at_every_window_in_a_browser` (fail before). **RV-B6**:
  the listed parent's run and file words are the shared chain (`chain_html`); **RV-B5**: the parent and node tests
  assert the relation, not the markup. **RV-B2**: the final code walked at M1_foot reflow-320 and C1_compare 320 ×
  568: `page-sideways` and `floor` gone; left: `help-on-page` (H1), `in-view` on the detail's segmented control
  ("Recorded results · 1 (1 where …", the shared segment's longest label ending in an ellipsis, drawn 6 to 15 px
  past the window once the page is no longer 412 px wide), and `sideways-scroll` on Results' frame at 320 (its
  identity cell over half the frame, so not pinned: EXEMPT-1's limit, the owner's decision); C1_compare at 320 × 180
  timed out again choosing its results (not traced). **RV-B4** is the owner's decision: Compare keeps the "x" form in
  the detail's one region (DR-7), so where it is wider than the detail (320 wide here; 3 to 5 results at 1550 × 830,
  not shot: the test world records two) its result heads scroll away as it is read down, which Compare's own
  bounded box at the base kept in view; the frame as the detail's one region would need the detail not to scroll
  while Compare is shown, a redesign of the detail. Verified after merging `wt/lr` (6a9044b): the page's unit and
  browser tests and the Compare frame's test.)*
  *(2026-12-08, the finish of pilot B on `wt/lr3b2`: **the E.7 foot** is the page preset's foot in `model_list`: the
  detail, then one shared bar (Load with its reason one group, which takes the line's room, its reason adding no width
  of its own; Export with its phrase another; each phrase a `shep-beside`, beside its button while one line holds it,
  else under it; each group moving whole), then what Load does. Deleted: Models' grid areas and the shell's
  `shep-beside-cell` measure (`past()`); the Load drawer keeps its grid until Diagnosis moves (LR4). Under 200 % text
  Load and "No usable GPU here" stand on one line (the walk's M1_foot text-200 has no `adjacency` line); at 320
  Export's group moves under Load's whole; at 1550 × 830 with no usable GPU the foot keeps one line of buttons, so
  DR-1 holds (drawn first as two groups a line each, it took 16 px more and "Test this model ›" went under the edge:
  caught by DR-1's test and fixed in the next commit). **A1, A5**: a line of a cause in the page's words names the
  control it dims (`renderers.marked_line(control=)`, R-WHY's `data-for`), so Export's own line (its run trained now)
  and Export again's describe them; A4 was gone before, A3 is `reason-place`'s (LR1c), A2 (configured Load) was not
  walked here; at X8_gone Close stands between Export again and its line (A10's reading-order question). The models
  export walk: 38 lines at `a9afc67`, 19 after, none new in cause (LR1_FINDINGS).
  **H1**: no help text repeats a described measurement's note, which stays page text after its label on Models'
  Recorded results, Results and Test, one definition (`renderers.mode_head_html`; the review's RV-M1, below); Test's
  copies deleted. **RV-B2**: a segmented control's label wraps at its spaces and is never cut (the ellipsis rule and its
  titled-ellipsis entry deleted). **N1**: a multiselect's typing box keeps the text box's floor beside its chips, else
  takes the next line (style.py). **T1**: no `target-size` line at the walked stops. **100 (a) and 2426**: the aside's
  borrowed `shep-ds-words` class and its min-width override deleted; the best-weights line was already drawn by
  `closed_html`/`run_words_html`, and 100 (a) is the walk's misjudgement (LR1). **C1_compare at 320 × 180**: a
  product problem, traced, not fixed: the "Chosen results" list opens upward into the 50 px above its select inside
  the detail region and lies under the label and the select, so a click on an option picks nothing and Compare is
  never drawn; the fix is the shared select's list in a short region (LR2g's G1 and LR4), not this page's. **X1**
  unchanged (the owner's choice), shot in DejaVu Sans at 1550 × 830 and 1280 × 720; **RV-B4** unchanged (the owner's
  trade-off), Compare with four results (two added in the capture only) shot mid-table at 1550 × 830 and 320 × 568.
  LR1_FINDINGS, "LR3b finish".)*
  *(2026-12-08, the review of that finish (RV-M1 to RV-M7): **RV-M1** the note had gone into an ⓘ only, a caveat taken
  off the page against the skill's §9a and §7: it is page text after its label again on Models, Results and Test
  (`renderers.mode_head_html`), registered as no help text, so `help-on-page` stays clear; the ⓘ route
  (`MODE_HELP_TOPICS`, `mode_label_html`, `help.sentence_items`) is deleted, the note's words unchanged (§13: its
  presentation, not its semantics; the owner's bubble layout of 2026-11-24 gives way to §9a of 2026-12-07). **RV-M2**
  every segmented control takes the shared narrow form, one label a line, where its narrowest row is wider than its box
  (the shell's choice-group mark; a segment whose labels split at their spaces is measured at its longest words), so
  Diagnosis' candidate details no longer run past a narrow box. **RV-M3, a SPEC E.7 deviation for the owner**: at
  1850 × 960 and 1550 × 830 Export stands at the end of the foot's line, apart from Load, because Load's group takes
  the line's room for its reason; the review's option A (Load's group not grown) does not hold as stated: with its
  reason adding no width the group is as wide as Load, so the reason under it wraps at Load's width, and sized by its
  reason it puts Export on a second line at 1550 × 830 and breaks DR-1. Kept as built; the owner compares
  `evidence/lr3b/shots/after4/models_detail_1550x830.png` (before) with `evidence/lr3b2/shots/after/` (after).
  **RV-M4** the 200 % text foot (1280 × 720, the browser's text doubled: Load and its reason tied and seen together)
  and N1's typing box are relations of the chooser test. **RV-M5** (P3, left): beside Load at 1850 × 960 the reason's
  line sits about 8 px under Load's label (the group lines up on its items' bottoms); a first-baseline rule would
  reach every bar group's field boxes, so it waits for the bar rules' owner (LR2c). **RV-M6** a phrase is told by its
  element (`class="shep-why"`), not by any "shep-why" in the markup. **RV-M7** one shot of the foot at 1280 × 720 with
  200 % text, scrolled to its end.)*
- **LR3c, Datasets › Import package….** Exercises: the body `#shep-ds-pkg-body` as the one region
  (datasets_packages.py:1155-1191) with the sliver at its edge (BACKLOG 101); the results box and its state line
  (586-645) as one unit under footers of 0 to 4 lines; the package table's frame (410, 1612); the transfer row and
  results groups (520-537) with the page-made unit around `token_html` (536) and `_gui`'s place (344-347, 378); the
  footer note with both footer classes (1189-1190); the duty line (package_panel.py:186-192); Use for training
  declares its line with `shell.progress_on(line)` (§6 "Unexpected errors, as built"). *Pass:* no line cut at the
  edge under either cue; the box and its state line seen together when either is scrolled to; Go and Cancel
  reachable; an unexpected error in Use for training draws `notify.unexpected_html` in its line and the Error toast
  says the page shows what is known (with the line declared, `test_webui_notify`'s pilots test gets back its
  assertion that the line holds the notice after Close). *Deleted:* datasets_page.py:1147-1148; datasets_packages.py:1567-1589, 344-347, the unit at 536;
  style.py:1688-1694 and model_export.py:349-354; package_panel.py:683-689 and its wrappers at 952 and 1064; the
  reorder rationale at datasets_packages.py:586-590 if the shared unit makes it redundant;
  test_webui_datasets_packages.py:1340-1343 to visual review, and the `first_view` requirements and their waivers
  (1321-1326, 1497-1500; 1478-1483, 1629) to product review with screenshots at the owner's window (LR-S O9; §5.2); the
  RUNTIME_FOOTERS stand-in (1352-1390) moves to the shared walk.
  *(2026-12-08, the integration of LR2c/d/g: **TEST-VARIANT-1** (lane CD's review): the results-box test
  (`test_the_results_box_says_what_it_does_beside_it_under_any_footer_in_a_browser`) has no positive broken variant;
  one needs a served walk with a stood-in head script, added with this step's rework of the page and its test.
  **DR-6, the package panel's part**: "6.2 GB free" parts the number from its unit at 320 ("transfer · 6.2" / "GB
  free", the export aside and Import package…): draw the folder's free space through `bound_html`. **DR-4's
  remainder**: the shared key-value list draws each key above its value when narrow since the integration (LR2's
  integration note); the package panel's own fixed 10em key column (`.shep-pk-kv`, style.py) is deleted when this
  step moves the panel.)*
  *(2026-12-08, as built (`wt/lr3c`): **the results box and its state line are one unit**: the line names the box by
  data (`data-for`, `datasets_packages._tied`), which the shared cut's tied unit (LR2d, `shell`'s `units`) reads, so
  under footers of 0 to 4 issues the box and its line are in view together or under the edge together; the
  several-line waiver is deleted, the `first_view` placement and each box's gap go to visual review with the stop's
  screenshot (`shape-pin`), and the RUNTIME_FOOTERS stand-in is the shared walk's (`conditions.stood_in_app`). The tie
  itself is pinned by the markup (`test_the_results_boxs_state_line_is_tied_to_the_box_in_every_case`), and the
  browser test has two broken variants under two issues, each reported: 36c4f4d's order (the counts first under the
  box) and **TEST-VARIANT-1, the tie taken off** (`_untied`, drawn by the server; the review of the pilot, LR3C-R1:
  unticked, the box is the body's last line in view and its line under the edge). **DR-6**: the folder's free space, "N GB free
  here" and the Exported date through `bound_html` (two `shep-nowrap` phrases deleted). **DR-4's remainder**:
  `.shep-pk-kv`'s 10em column deleted onto the shared key-value list (the class stays the panel's list hook), and the
  packages table's own column floors (9em, 12em) deleted onto the shared frame: Size goes first, and at 320 CSS px the
  table scrolls in its frame with its rows' names in view (the walk's `sideways-scroll` at `df0c96d`: the name's floor
  took half the frame, so it was not pinned). Every size the panel draws (To copy, Size, the boxes' info, the results'
  counts, a job's progress) is one unit too; a chosen row keeps its mark where the frame pins its first column (the
  pin's hairline replaced it at 320 CSS px, LR3C-R3: the shared frame draws both, style.py). **Need lines named by
  data** (LR1's A8, A9; LR3C-R2): `renderers.marked_line(control=)` names the dimmed controls (`data-for`) and the
  shell's R-WHY script describes them by it (`.shep-reason[data-for]`): every need line beside Import package and
  Export package (`import_need`, `package_panel.export_need`, so Models' export aside too, and "Choose a package
  first."), and the Workspaces bar's data-slot line (New workspace… and Import package…, or Import package… alone, and
  Export…). **Units by role**: `_place`, `_named` and `_gui` (word searches) replaced
  by `renderers.place_unit` with the place from the message's data (`package_panel.NEXT_PLACES`, a notice's target);
  the page-made unit round `token_html` was already `ident_html` (LR2a). **Use for training** declares its line
  (`progress_on(use_note)`); `test_webui_notify`'s pilots test has its assertion back. **Wording**: a failed import or
  export leads with its plain words, the Ref on a row of its own under Details (`reason_lead`, as Models' rows). **The
  body** `#shep-ds-pkg-body`: LR1's walk finds no cut or sliver at base or after under the conditions walked. **Left,
  and why** (LR3C-R2, R4, R5): the footer classes (`shep-pk-ft`, `-ftline`, `-beside`, `shep-ds-ftnote`: their rules
  in style.py and in datasets_packages' and datasets_page's page CSS, and model_export's aside footer) are on this
  pilot's Deleted list and are not done: they serve every Datasets footer and Models' export aside, which LR3b moves in
  parallel, so they go as one shared step (onto `.shep-beside` and a footer note rule) with LR4, **a deferral for Codex
  and the owner to accept at checkpoint A**. With them the footers' reading order: A10 (read-only Cancel, Close between
  it and its phrase) and Import package's need line, now tied but read after Close (the footer is Go, Close, then the
  line): the package walk's remaining 8 lines (16 before), both waiting on checkpoint A's question 1 and that step. The results
  box's tie rests on its checkbox block not scrolling: LR1's S4 (`#shep-ds-pkg-results` scrolls by 1 px, and the shared
  cut drops a unit whose control's block scrolls) is not fixed (a trial was reverted). The packages table at 1280 ×
  640 keeps Size and wraps Holds over four lines: the owner's look (checkpoint A's trade-offs); a shared FIT rule that
  drops an optional column before narrowing a wrapping text column is for the integration or LR4. The Workspaces
  list's fingerprint cell drawing "… Copy" over two lines under 200 % text (`td.shep-nowrap`) is the Datasets list's,
  LR4.)*
  *(2026-12-08, LR3c's finish (`wt/lrft`): **the footer classes' shared step, done.** `shep-pk-ft`, `-ftline`,
  `-beside` and `shep-ds-ftnote`, their rules in style.py, datasets_page's and datasets_packages' page CSS (the
  Workspaces feet's own placement, the job note's row, their empty-line rules) and Models' aside's empty-line rule
  are deleted, with model_export's Python choice of a "beside" or an "under" slot (one words slot, `line`) and
  `package_panel.job_foot`'s `shep-pk-jobnote`. Every such foot is on LR2c's shared rules: a control's words are
  `shep-beside` after it (beside while one line holds both, else under its group, as the layout pass measures), an
  empty one takes no room, and **the action foot** (`shep-panel-ft shep-bar`, style.py) holds Go or Cancel and its
  words as one group and Close, navigation only, in a group of its own after them (DR-8's form): Import package…'s
  and Models' export aside's feet, New workspace…'s (DR-8 itself) and Evaluation data import's; Workspaces' side
  foot is two groups, Use for training with its line and Export… with its own. Export again's why (its words, beside
  it or under its group), dimmed where its model is gone, names it by data (`control=`). So LR1's A9 (the need line read after Close) and A10
  (read-only Cancel, Close between it and its phrase) are gone: the package walk passes (8 lines at `d2998fc`, 0
  now). Regression: `test_no_control_stands_between_a_foots_act_and_its_words` (reading order of every such foot;
  fails at `d2998fc`: Close between). **S4, fixed at its root**: the ⓘ's 24 px hit target keeps its line's height
  by negative margins (`help.HELP_CSS`), so it reaches past the box's label by design, and Gradio's block scrolls
  its overflow: the box's block scrolled by itself by a pixel. A package box's block (`.shep-pk-box`, Datasets'
  and Models' forms) is no scroll container now; the label's own form was not the root (drawn as a flex row, the
  lr3c trial, the block still scrolled at every stop). The results-box test now also asks that the box's own block
  never scroll by itself (fails at `44668c0`, the merge before this step; passes after). Models' export walk
  (`test_every_models_package_state_has_no_layout_finding`) gives the same 33 lines at `44668c0` and with this
  step's feet (help-on-page, the family rows' sliver, the Models
  foot's dimmed Export… opener, the aside's PageDown at 1280 × 720: LR3b's and LR4's); among them X8_gone's dimmed
  Export again with nothing tied, now tied by data, not yet rerun in a browser.)*
  *(2026-12-08, the finish review's fixes (`wt/lrft`): **F1 (P1)**: datasets_page's own `#shep-ds-use-note`
  rule (a row of its own) still sat beside the shared rule, so at 1850 × 960 and 1550 × 830 the side foot read Use /
  its words / Export… on three rows where one line holds all three. Deleted; LR2c's `shep-beside` places the words
  (beside Use while one line holds them, else under its group). Regression: the first-use walk (now also at
  1550 × 830) measures the side foot: while one line holds Use, its words and Export…, the three share it (fails
  with the rule, passes without). **F2**: Sources' Save foot (Save, Close, then Save's words) is the action foot
  now, Save and its words one group and Close after them; the reading-order test finds every Datasets and
  Models-aside foot with words itself, so none is left unlisted (fails with the old foot). Workspaces' list foot
  (New workspace…, Import package…, then their lines) is LR1's A7, LR4's. **F3**: Models' export walk, rerun once on
  this tree: 30 lines against 33 before S4's fix. The aside's PageDown at 1280 × 720 (M2_aside) was S4's and is gone
  with it, and X8_gone's Export again is tied in the browser too (both windows). None is added; the rest are
  help-on-page, the family rows' sliver and the Models foot's dimmed Export… opener (M0_live_run): LR3b's and
  LR4's. **F4**: reviewer shots of the feet with words (the side foot, Import package… dimmed, the build
  foot, Sources' Save foot) at the five conditions are in the lane's evidence. Left: **F5**, Models' aside foot's
  page rule keeps `gap: 12px` where the shared bar's groups are 16 px apart: LR3b edits the same line, so it is
  dropped at the merge; a running import's Cancel and its note and the Models aside were not shot (no running job
  in the capture harness). LR1_FINDINGS' LR3c "Left" (A10 and S4 open) is superseded by these notes: one dated line
  at the integration.)*
- **Verified:** Chromium under the whole matrix; Firefox only if the Firefox host has run. **Rests on:** every
  decision of §2.

### Checkpoint A (after the three pilots)

One submission, once the three pilots pass the author's self-check (LR-S):

- **to Codex:** the shared root causes (LR2's items and what each replaced), the test classification (LR1), the toast
  and status wiring, and the regression evidence;
- **to the owner:** the three pilots' before and after screenshots, short recordings where a behaviour needs them,
  and the trade-offs to judge. This is the first time the owner is asked to look at screens. *The screenshots follow
  LR-S2's rules (§2, 2026-12-08):*
  - the real app under the normal launcher, before and after, each showing the header, the footer and the main
    actions, never local crops alone;
  - representative states in the normal working window, narrow and short windows; the navigation collapsed and
    expanded; regions scrolled to their top, middle and bottom;
  - each set labelled with its product commit, browser, font, window, zoom and warning state; pictures taken under
    different conditions are never presented as a direct comparison;
  - the results of LR-S2's three items (the interim overflow, the compact navigation, the scroll cue without a
    chevron), their known limits and the trade-offs still for the owner to judge;
  - short recordings for interaction questions.

While it waits, only work that needs no visual decision goes on (tests, documents, confirmed defects); LR4's site-wide
visual rollout does not start. The submission carries the checkpoint delivery list below.

*The accepted interim (the planner, 2026-12-08; LR2G-CUT-1):* until LR3 and LR4 move them, a page that has not moved is
drawn past its panel's border at stacked widths and the document scrolls sideways to it (Training at 640 CSS px and
below, Models and Diagnosis at 320; smaller overflows on Fine-tune, Settings and Datasets › Import package…); nothing
is cut or out of reach. Checkpoint A shows it explicitly, with before and after screenshots at 640 × 360 and 320 × 568
(the design review of LR2's `evidence/integrate2/design/`, DR-5), and asks the owner about it (below). *Also shown
(the recheck of the integration, 2026-12-08):* DR-4's read-only Settings › Data locations at 1280 × 720, before and
after (the "In effect" list a 668 px row under its description, then a 277 px right column, stacked:
`evidence/integrate2/design/after/settings_readonly_1280x720.png`,
`evidence/integrate2/recheck/kvcap/settings_readonly_1280x720.png`);
DR-2's Diagnosis under 200 % text (question 9); and, among what was not verified, a screen reader for A11Y-1 (the
select's `aria-expanded`, read from the DOM in Chromium only).

**Questions for the owner at checkpoint A** (collected 2026-12-08; each with its evidence in the submission; 3, 6, 7
and 8 decided by LR-S2 and 9 by the planner the same day, 1, 2, 4 and 5 open; 10 added by LR2j's review, open; 11 to
13 raised by LR2i, open, added by LR3c's finish):

1. **LR1c's adjacency reading** (A6, A3; LR1_FINDINGS): is D6's same-bar notice read as next to every control it
   names? If so, Training's Start and Continue… with Run name between them and their notice (A6, 124 findings) and
   Models' read-only Export (A3) move from the gate's `adjacency` to `reason-place`.
2. **LR2d-GATE-1, the sliver rule in a scrolled region**: the gate's `sliver` rule reads every scroll state a walk
   reaches, and H01 cuts a region at its top state only ("scrolled down by any means … content passing its edge with
   the fade or the edge cue"). Two readings, with what each means: (a) `sliver` at a region's top state only: the
   about 28 lines known under this root (the Models detail scrolled by the walk's reveal, the family rows scrolled by
   the tree's own `locate`) leave the gate, and a scrolled region's edge is read by the cue rule alone; (b) `sliver`
   in every scroll state: those lines stay gate lines, and a scroll a page makes itself must land on a line, so the
   family rows' fix goes to LR3b. The gate's rule is unchanged until the owner chooses (2026-12-08, reworded neutrally
   by the recheck of the integration, RC-CPA-1).
3. **LR2G-CUT-1's interim look** (the design review's DR-5): the unmoved pages drawn past their panel at 640 × 360 and
   320 × 568 (above), acceptable until LR3a, LR3b and LR4? The review recommends LR3a clearing Training's run bar at
   640 × 360 (17 px) before checkpoint A, Models in LR3b and the rest in LR4.
   *Decided by LR-S2 §1 (2026-12-08): the interim may stand while the work goes on, but a page is not done because
   its content can be scrolled to; the pilots' problems are fixed before they are delivered, the other pages' mapped
   to LR4.*
4. **R-INT1-2, accepted under LR-S 三** (§6): a traceback in a job's output is one line in its tail ("An unexpected
   error, written to the service log with this job's whole output (job <id>); Ref: <Type>"), the job's own refusals
   and results kept whole, every line of the output in the service log. Decided by the planner; the owner may object.
5. **OQ-run-count**: the integrations' browser layers ran in parts within the 30-minute limit, and some walks ran up
   to three times (at `411001d` two attempts were cut before their summary; each verdict comes from one completed
   execution, LR1_FINDINGS). Is that accepted for checkpoint A, or is one uninterrupted full run on the review host
   wanted?
6. **H01's band under its least at 1280 × 640** (DR-9): with the short window drawn at its own height (LR2g), regions
   such as Settings › Runtime settings (194 px tall) fall under the band's least and show no chevron, only the fade
   over a line at 68 %; at `f660010` the frame was 720 tall and the chevron band showed. Keep the band at a reduced
   height, or let the region drop it and rely on the fade and the hairline? (The skill's open question "what a band
   under the least should show"; no code change until decided.)
   *Decided by LR-S2 §3 (2026-12-08): no band for the cue at any height (the room a content cut gives up stays:
   question 10); the region relies on the shared fade and edge cue, a
   scrollbar or an edge arrow only where a clearer cue is needed (LR2j).*
7. **The header's first view at 320 × 568** (DR-10): before any content the header takes 350 of 568 px (the brand; the
   area switch as two stacked boxes of different widths; two chips one a line; ⚙ Settings and "Stage: …" each
   right-aligned on a line of their own). It is not sticky. The review's polish proposal: one shared width for the two
   area buttons when stacked, Settings and the Stage hint on the left edge; and whether the two chips may fold into one
   summary line at 320 is the owner's call.
   *Decided by LR-S2 §2 (2026-12-08): where room is short, the header presents the same navigation compactly, the
   current area, page and stage still identifiable; no header share is a pass line (LR2i).*
   *Built by LR2i (2026-12-08; §7, LR2i): at 320 × 568 the area switch, the tabs and the stage are one control naming
   the area, page and stage, its list opening under the header; the header's foot on Research › Training went from
   361 to 167 px. The review's polish proposal for the stacked area switch no longer applies; what is left for the
   owner is the compact form's look (questions 11 to 13).*
8. **H01's look** (the skill's §2: "the new look, and what a band under the least should show, await the owner";
   question 6 is the band under its least only; added by the recheck of the integration, RC-CPA-1): the band under a
   region that holds the chevron, the chevron's mark and the fade over the last line, as LR2d draws them, shown at the
   owner's windows (1850 × 960, 1550 × 830) and the floor (1280 × 720), each region at its top state and scrolled.
   Accept the look, or name what changes.
   *Decided by LR-S2 §3 (2026-12-08): the chevron and the band kept for it are retired, no chevron required (a content
   cut's room stays: question 10); the fade over the last
   line and the edge cue stay, and whether they are clear enough is the owner's to judge from real screens (LR2j).*
9. **DR-2, a known defect at a standard test condition, older than LR2** (added by the recheck of the integration,
   RC-CPA-1): Diagnosis (clinical) under the browser's 200 % text at 1280 × 720 (WCAG 1.4.4) stays side by side in
   three columns, its Patient phenotypes input region a sliver of about 20 px, the model line cut and Run Diagnosis out
   of view; its panel minimums are px (diagnosis_panel.py:4385-4387), so `sideFits()` never sees them grow with the
   text. Shown with its screenshot. Its fix is planned with Diagnosis' move in LR4, after the owner confirms the
   pilots (LR4's note); being a confirmed defect, it could instead be fixed while checkpoint A waits. Which order?
   *Planner, 2026-12-08: fixed while checkpoint A waits, as a confirmed defect (LR-S: work that needs no visual
   decision).*
10. **The room a content cut gives up at a region's top** (added by LR2j's review, Q-BAND-1, 2026-12-08). With the
   chevron retired (questions 6 and 8), where a content rule cuts a region at its top state, the room it gives up is
   blank under the region's hairline and soft shadow until the region scrolls, when it comes back. Shown before and
   after: Runtime settings at 1280 × 720 (41 px, about two lines, over the lone title "Memory allocator"),
   Diagnosis' fields at 1280 × 640 (21 px, over "Patient ID (optional)"), Data locations at 1550 × 830 (14 px), and,
   since the review's fix for the cue over controls (the fade no longer drawn over a control or a field's label or
   note at a region's top), Fine-tune's form at 1280 × 640 (55 px: Epochs, Seed and Graph backbone go under the edge
   whole), Runtime settings at 1550 × 830 (26 px) and Training's Parameters at 1280 × 720 and 1280 × 640 (18 and
   12 px) (`evidence/lr2j/shots/` and `evidence/lr2j/fix/shots/`, first use, the walk's stood-in footer). Two
   readings: (a) keep the room, the region ending on whole content over its edge cue; (b) let the region run to its
   foot, a lone title faded or masked over its edge (D4 withdrawn for titles). Under LR-S2 §3, (b) cannot apply to a
   control, a field's label or note or the focus (the cue covers none of them), so it changes the lone-title cuts
   only. No code change until decided.
11. **The brand in the compact header** (LR2i, 2026-12-08). In the compact form at 320 CSS px the brand keeps a line
   of its own above the control that names the area, page and stage. Two readings: (a) keep it; (b) fold it onto the
   control's line, giving its line back to the page. Shown at 320 × 568 and 320 × 180 (`evidence/lr2i/shots/`).
12. **A long GPU holder's chip in a short window** (LR2i, 2026-12-08). While a GPU job held by a long command runs, or
   a job is stopping, its chip takes D10's second header line at the display floor in a short window (84 → 133 px at
   1280 × 640), the tabs kept, as at `df0c96d`; before LR2i's review fix those states turned the header compact up to
   about 1450 CSS px. Two readings: (a) keep the second line while the job lasts; (b) turn the header compact in those
   states, the chip's whole words a click away.
13. **The open compact list in the page's flow** (LR2i, 2026-12-08). The list the compact control opens is drawn in
   the page's flow under the header, covering nothing; while it is open it pushes the page's regions down (side by
   side and compact: Diagnosis under 200 % text at 1280 × 720). Two readings: (a) keep it in the flow; (b) draw it
   over the page, as a menu does, the page unmoved and the list covering it until closed.

*(2026-12-08, **submitted at `1d9193b`**.) The package is `SHEPHERD_LR_checkpointA_1d9193b_20261209/` and its zip,
in the planner's scratch folder `c6a5/LR/checkpointA/pkg/`, outside the repository. It holds `README.md` (base
`46d1e9c`, the commits by step, which shared mechanism took over which special case, the test summary, the
walkthrough, the toast evidence, the open problems, the items for the owner's manual acceptance, and the questions
above under their numbers) and `CODEX_BRIEF.md` (the external review's brief and diff range). It also holds the three
pilots' before (`46d1e9c`) and after (`1d9193b`) screenshots with their index, manifests and recordings, each set
labelled with its commit, browser, font, window, zoom, text scale and warning state. The real-launcher walkthrough and
the toast evidence of §6 were taken on `936208f` and are labelled so. The test logs are trimmed to their summaries and
failure lines. The tests: the non-browser layer at `936208f` gave 11356 passed and 1 failure, pre-existing at
`df0c96d`. One full browser run of 364 tests on `936208f` gave 341 passed and 23 failed, each classified: 13
pre-existing; 9 with a product defect of this round (in 8 of them its lines are gone on `1d9193b` by `3baab1a` and
`5a1b13e`, those walks still failing on base lines only, but for the Diagnosis drawer line below; the 9th is the run
bar below); 1 test misjudgement, fixed by `1d9193b`. The failing tests were rerun once on `1d9193b`. `lint-imports` is
clean; ruff has 9 new typing-style and unused-import findings from the lanes. Open, not fixed: the run bar's job state
sits 1.125 px off the facts where it wraps (LR3a), and the Diagnosis Change model… drawer draws its sticky "Model"
header over a row's fold at 1280 × 720 (from LR3b's shared model tree). **Not tested:** Firefox, a real screen reader,
the browser's own zoom (200 % text is Chromium's default font size setting), GB10, and the owner's hands-on use.
Nothing here is "accepted by the owner".*

*2026-12-09, found by the full run, fixed while it waits* (confirmed defects, `wt/lrfix` from `1d9193b`, merged after
the submission; LR1_FINDINGS, "Checkpoint A's full run: two defects fixed while it waits"):

- **A model tree's own scroll left a control under its sticky header** (from LR3b `fe9faed`): at 1280 × 720 Diagnosis'
  Change model drawer opened with its tree scrolled 40 px by the list's own `locate` (the model in use 2 px past the
  region's foot, brought up to the foot's room, every region's scroll padding), the run's row, its name and fold, behind
  the sticky header and its next line cut by the header's edge; DR-6 had made that row four lines in the drawer. Not a
  stacking matter. The first fix (`25c6020`) took the scroll back to a cut row's top, and its review found the model in
  use out of the region's view at 1280 × 640 and 1366 × 620: the drawer's list is drawn before its region takes its
  height (229 px when `locate` ran, 128 settled, at 1280 × 640) and the row was placed once; and a row chosen was never
  located again when it was already the one named (Gradio patches the rows in place, so only their marks change). The
  shared tree's own scroll (the drawer and Models' list) now places the located row by this order: (1) no control of a
  row behind the header (the skill's §2; the walk's overlap rule); (2) the row whole in the region's view, else as much
  of it as can be, never none; (3) no line of words cut by the header's edge; (4) no line behind it; then nearest the
  browser's own nearest scroll, clear of the foot's room where it can be. It places it again as the region settles or
  the list is drawn or marked again, until the reader acts in the region (wheel, touch, pointer, key, focus) or scrolls
  it; a row the operator chooses is located again. *The order is a choice*: the review asked for the row whole first;
  wherever a position holds both (every case it measured) the two orders agree, and where none does the cover rule
  gives first, so no page-made scroll puts a control under the header. Left, by the order: at 1280 × 720 the Load
  drawer shows the model in use whole but inside the foot's room (under the cue's fade); with a row chosen there (its
  facts take 17 px of the list's room) no position keeps the chosen row whole and the run's fold clear, so the fold
  stays clear and the row's last 8 px lie past the foot, under the cue; Models' last row chosen in a window that cuts
  it (1280 × 580) likewise keeps its last 11 px past the foot. At 1280 × 640, 1366 × 620 and 1280 × 560 the drawer now
  shows the model in use whole (it was out of view at `54dd944`). A keyboard reader who Tabs to a row gets the
  browser's focus scroll (the focused row clear of the header by its scroll margin, the rows above passing under it as
  in any reader's scroll, the page's hold released): a reader's scroll, not the page's, classified, not covered by a
  test. The walk's drawer stop chooses its row as a reader clicks it, at the middle of its part in view (Playwright's
  click had scrolled it first). Regression at the walk's drawer stops (1280 × 720, 1280 × 640, a row chosen),
  1366 × 620, Models' walk stop and Models' last row chosen where a short window cuts it: fails on `1d9193b` and on
  `54dd944`, passes on the fix (`cf66841`); the [configured] page walk once on it: `1d9193b`'s 79 lines less the drawer's
  overlap, none new. *2026-12-09, the recheck* (`1301e54`): a row the reader chooses where it stands whole between the
  header's edge and the foot's room keeps the reader's scroll, and the hold that choice makes places it only once the
  region's settling cuts it, where the order had moved the list 4 to 36 px under the pointer to clear other rows' words
  or fold (CHOICE-JUMP-1: `test_a_row_chosen_where_it_stands_in_view_keeps_the_readers_scroll` fails on `6412f5e`,
  passes on the fix), the hold's letting go has its test (HOLD-PROOF-1), the walk regression owes (1) and (2) at a
  reader's choice, and the [configured] page walk once on it gives `6412f5e`'s 78 lines, none new.
- **A wrapped job state left the run bar's line** (from LR3a `7536043`, `dfb3aff`): where the state's words wrap under
  the actions (1100 × 1050, 1080 × 1920) their first line stood 1.125 px above the facts' words. The shared bar rule
  holds (the two notes' boxes stand on one line); the drift was the state pill centring one line in its 30 px. The
  pill's padding now fills those 30 px with one line, so a wrapped first line stands where one line does; no
  first-baseline bar rule (it would move field boxes in other groups; RV-M5 stays as recorded): `619eb43`. The
  pill's height, border and line are its own rule's custom properties, the padding derived from them (review, PILL-1,
  `f6df33a`); a wrapped state's pill is 2.5 px taller than before (its padding is the one-line slack).

*2026-12-09, **checkpoint A answered.*** The owner had Codex analyse the submission, read the analysis and accepted
most of Codex's recommendations, with one exception, toasts (below). LR4 starts on these answers; each changes a
shared rule or a page's item in LR4, never by a page override.

- **1. Adjacency: (b), not next to.** A phrase on the same bar is not next to every control it names: the reader must
  see which control a phrase explains. A reason shared by several controls may be said once, grouped with the controls
  it is for. A6 (Training's Start and Continue… with Run name between them and their phrase) and A3 (Models' read-only
  Export) stay gate lines (`adjacency`) and are fixed in LR4.
- **2. Sliver: (a), the top state only.** A part of a line revealed by an ordinary scroll is allowed; the gate's
  `sliver` rule reads a region's top state only. Nothing sticky covers a focused field or control in any scroll state
  (§2, unchanged).
- **4. A traceback as one line: accepted.** The screen keeps a reason the reader understands; the whole technical
  content goes to the log.
- **5. Browser layers run in parts: accepted**, on condition that each part's commit, coverage and result are recorded
  and no failure goes uncounted.
- **10. The room at a region's top: (b), content uses the room.** A region runs to its foot and the fade says more lies
  below; no large blank is kept so that every title shows whole. The cue still covers no control, label, note or the
  focus (LR-S2 §3); a lone title under the fade is allowed (D4 withdrawn for titles).
- **11. The brand in the compact header: (a), kept** on its own line.
- **12. A long GPU holder's chip in a short window: (b), compact.** The header turns compact in those states; the job's
  state stays in view, its whole words a click away; the long name never squeezes the work area.
- **13. The open compact list: (a), in the flow.** While open it is a page change; closing it restores the page's
  scroll position and inputs.
- **The measurement note (RV-M1): the must-know sentence shown, the explanation behind ⓘ or Details.** The one
  sentence that changes how a number is read ("a training validation score, not an independent test") is visible
  text where the number is; its explanation is a click away (§7: a bubble explains, it never warns).
- **Export at the foot's end (RV-M3): accepted**, not beside Load; each is clear on its own.
- **The Results name column (EXEMPT-1, X1): (b), the note wraps.** A note such as "Measured on another server" wraps in
  its cell so it never widens the column; the name column that identifies a result stays pinned.
- **Two further points from Codex, accepted:** (i) a misalignment of about 1 px is not a product defect by its number:
  a test reads whether the reader is misled (Training's run bar state test moves from a px tolerance to a relation;
  `619eb43`/`f6df33a` stay as harmless); (ii) Compare keeps each column's identity while the reader reads down (the
  shared table frame keeps the result heads in view), not only that every value can be scrolled to. Both are LR4.
- **The confirmations** of the report (Models' detail behind Details ›, Training's Run name under Dataset, Device's
  two lines, a failed run's output folded, Datasets' Size column and the 320 px package table, the fade-only cue) stand
  as built, but for Compare's heads (above) and the toast (below).
- **Toasts, the owner's exception (published guidance checked the same day).** A toast floats above the page on
  purpose: it is conspicuous, it carries time-sensitive or urgent news, and the reader reads it whole and closes it
  before going on. Covering background content (words, a heading, a panel, a table row, a chart, the header's chips) is
  therefore no defect (Carbon: toasts "cover content on the screen so they should always be easily dismissed";
  Atlassian: flags "overlay any content"; WCAG 2.2 regulates only the focused component). What stays:
  (1) one consistent place, under the header at the top right, never moved to dodge content; it steps aside only where
  the control holding the focus would be entirely hidden (WCAG 2.4.11, AA: content that appears without the reader
  asking must not hide the focused item); (2) Warning and Error stay until closed; Success and Info close after 10 s
  (at or above every published figure: Carbon 5 s, Fluent 7 s, Atlassian's 8 s minimum), what they say being in the
  page too (WCAG 2.2.1's exception); (3) a close button reached by keyboard; a toast never takes the focus; (4) Error
  and Warning are announced at once (`role=alert`; Fluent: assertive for every level but Info), Success and Info
  politely (`role=status`); (5) prominence by level: Error and Warning the strong treatment, Success and Info quieter
  (Carbon). Withdrawn: §9a's "never covers the control in use … or the header chips" (the focused control alone
  stays) and "a toast included" in §2's cover line; the walk's toast checks become: the focused control never entirely
  hidden, closable by keyboard, raised once, no internal information.
- **Codex's three further points (relayed by the owner the same day), and what they change.** Codex states that its
  analysis was a direction review of the report and screenshots: it read no product diff and reran no test, so
  checkpoint A's code has had no external code review; checkpoint B's brief asks for one over the whole range from
  `46d1e9c`. (i) A misalignment of about 1 px never fails a test by itself; a test reads whether reading, recognition
  or operation is affected, and a tolerance is never just widened to pass (Training's run bar test: a relation of
  reading on one line, not a larger number). (ii) A part of a line revealed by an ordinary scroll and a control
  covered are judged apart: the first is accepted; a sticky header over a fold, the focus or an operating area is
  still a defect; no mechanism forces scroll positions to align so that no line is cut. This withdraws the line
  criteria of the model tree's own page-made scroll (`MODEL_LIST_JS` `place`, the lrfix order's (3) "no line of words
  cut by the header's edge" and (4) "no line behind it", and the regression's cut-line cost): the tree's own scroll
  keeps (1) no control behind the header and (2) the located row whole where it can be, then the browser's nearest
  position; done at LR4's integration (lane M owns the file meanwhile). (iii) A phrase's tie to its controls is never
  read from sharing a row: a reason shared by several controls may be said once, but the screen and the reading order
  (the phrase next to its controls in the document, the controls described by it) both show which operations it is
  for; checked across the lanes at the integration.

### LR4: rollout and deletion

- **Starts** after the owner confirms the pilots' direction at checkpoint A. Findings of the external review that fall
  in scope are fixed by the author without waiting for the owner item by item (LR-S).
- **Scope:** page by page, each its own small step: Fine-tune, Test, Diagnosis, Settings › Runtime, Settings › Data
  locations, the Datasets page's other views, and the shell. Each moves to the shared components and deletes, in the
  same stage, the special cases they replace, with no old and new presentation paths kept side by side and no shared
  component called deployed before it is wired; the overrides the audit listed: headings' `anywhere` (datasets_page.py:1079; diagnosis_panel.py:4522);
  Fine-tune's ident (finetune_page.py:1874); the Datasets tag (datasets_page.py:1066); Data locations' `nowrap` reason
  and fixed columns (data_locations.py:1077-1128); the folded Diagnosis card's undoing of the unit
  (diagnosis_panel.py:4642-4644); right-aligned reasons (diagnosis_panel.py:4455-4460; finetune_page.py:1786-1789); the
  Test note form's second region (test_page.py:3430); the help bubble's own cue (help.py:867-870) onto the shared one;
  the six literal " · "; about 15 page `nowrap` dates; four hand-built lock lines; the remaining character cuts; the
  boxed notice variants once unused; one Run → Checkpoint arrangement for Training, Fine-tune and Test. With them: the
  toasts of Fine-tune, Test and Data locations (§6), each with its page, and every other job on LR2b's mechanism for
  jobs that change elsewhere; the inventory of the AA criteria this round did not verify; the old floors
  (`STACK_FLOOR_WIDTH`, and drawing a short side-by-side window at the floor's height) retired everywhere.
  *(2026-12-07, at the integration of LR1 and LR2: the gate's lines on pages outside the pilots, found by LR1's
  recheck walks (LR1_FINDINGS), go here with their pages: **T-A** (Test's ↻, Register this report and Start test dimmed
  with nothing tied; read-only, the locked ↻ with a control between it and its phrase), **S-A** (Settings' Data
  locations read-only: the locked Check and Save and their phrase not seen together when the control is brought into
  view, the walk's line since LR1), **T4** (targets under 24 px
  meeting another: Diagnosis' Options, Settings' torch.compile row and Apply phrase, the Start phrases of Fine-tune
  and Test; the phrases' style with LR2c), **L5** (Settings' Data locations body cuts "Advanced: source ›" at its
  edge) and **S5** (Test read-only at 1366 × 768 and under: a body that scrolls with no focus stop in it); L5's and
  S5's scroll part comes with LR2d's frame and cut. Of the same kind, found at the merged head by the layout walk: a
  line cut at a region's edge on Settings › Runtime (`#shep-settings-bd` at 1366 × 768, every state), Data locations
  read-only (`#shep-dl-bd` at 1366 × 768) and Diagnosis' Load drawer facts (`#shep-models-clinical-facts` at
  1280 × 720, configured): the root is LR2d's text-line cut, each page's part with its page here.)*
  *(2026-12-08, the integration of LR2c/d/g, from the design review of LR2 and the lanes. **DR-2**: Diagnosis
  (clinical) under the browser's 200 % text at 1280 × 720 stays side by side in three columns, its Patient phenotypes
  panel about 300 px wide with its input region a sliver of about 20 px, the model line cut and Run Diagnosis out of view
  (older than LR2; a standard test condition, WCAG 1.4.4): its panel minimums are px (diagnosis_panel.py:4385-4387), so
  `sideFits()` never sees them grow with the text; set its `--shep-panel-min` and basis in rem, as Training does
  (training_console.py:5813-5815), and check that its fold (OPS-FIX-N1 (b), the owner's) never folds the inputs to a
  sliver. **DR-8**: Datasets › Workspaces › New workspace…'s foot reads "Build workspace | Close | ○ Name the workspace
  first.", another control between Build and its words (older than LR2; build_form.py, datasets_page.py): Build, its
  words (`shep-beside`, last of its own group), then Close in a group of its own. **DR-12, Diagnosis' part**: the Load
  drawer's facts end with the "Data" heading faded at the region's edge, its rows under it (1850 × 960): draw the facts'
  group titles as headings so the shared cut ends the region above them. **DR-14**: under 200 % text the ⓘ marks and
  Copy icons stay about 13 to 14 px beside 30 px words (older than LR2; `help.py`): size them in em of their own text,
  keeping the 24 px target, when the help component moves. **Diagnosis' Top-K** (lane G's review): `#dx_top_k`, its own
  field box, cuts Top-K at 462 and 320 CSS px (a base line, 7 at `f660010`), with Diagnosis' move. **LR2G-CUT-1's
  pages** (the accepted interim, LR2g's note; DR-5's roots): Diagnosis' options and field rows (its Top-K field 411 px
  at 320; HPO terms and Patient ID squeezed into two columns of about 115 px), Fine-tune's dataset line (8 px past at
  320), Settings' Data locations line kept on one line (data_locations.py:1077-1128, 16 px past at 320), each deleting
  its page minimum as it moves. **T4's Diagnosis and Settings parts**: the Explanations label (1280 × 640 and 720) and
  Settings' allocator and torch.compile rows (1280 × 640 to 1550 × 830) were the walk's `target-size` misjudgement, a
  target under its region's edge, gone since the integration's rule fix; Diagnosis' "Details ›" meeting the notice's
  link stays here.)*
  *(2026-12-08, the recheck of the integration: **Datasets › Evaluation data import's refusals name server paths**
  (D7, older than LR; §6's recheck note), a KG edge set's checkpoint by its whole path and the intake directory's
  path: with the Datasets views' move.)*
  *(2026-12-08, **LR4d: Diagnosis' confirmed defects while checkpoint A waits** (checkpoint A's question 9, the
  planner's answer: work that needs no visual decision; merged only after checkpoint A is submitted).
  **DR-2, fixed:** the three panel minimums and the input column's floor in rem (`diagnosis_panel.py`'s `INPUT_MIN`,
  `RESULTS_MIN`, `DETAILS_MIN` and `DX_IN_W`: 18.75, 33.25 and 23.75rem, the 300, 532 and 380 px they were at 16 px;
  the gaps stay px), so `sideFits` sees them grow with the text, as Training's; under 200 % text at 1280 × 720 the page
  stacks, no box of the input column holds content wider than itself (the column's body ran 98 px and its fields
  159 px past their width) and Run Diagnosis is in view; at 16 px every width is what it was. The fold (OPS-FIX-N1 (b))
  checked: it is side by side only, so stacked it folds nothing and no input; its floor (`FIELDS_FLOOR`, 304 px) stays
  px. **Top-K, fixed:** its own box rule (``11ch + 16px``, its own height and padding) deleted, the shared number width
  (`shep-w-num`) in its place, its box going under its key where the options' line cannot hold the widest key, its ⓘ
  and the box (`OPTIONS_ONE_LINE`, 16rem, a container query on the options' own width); at 462 × 240, 320 × 180 and
  320 × 568 the page no longer scrolls sideways (20, 91 and 91 px before). **DR-12, Diagnosis' part, fixed at the
  shared cut:** the facts' group titles were headings (h3) already; the lone-title rule (`shell.py` `loneTitle`) asked
  only of a title heading a control, so a heading over words alone ("Data", "Uses" over their rows) stayed the region's
  last line, faded. A heading over no control now heads its lines of words (`headsWords`): with none of them above the
  edge, the region ends in the gap above it (the skill's §2 line updated). It reaches every region whose top-state edge
  falls under such a heading (Evaluation data's preview among them; the room the cut gives up is question 10's); the
  shell test's text heading (`lt-text`, the Datasets round's A17) now goes under the edge with its words, its guard (a
  footer's control is no part of what the heading heads) kept. **T4, Diagnosis' part, fixed at the shared notice:** its
  "Details ›" (drawn inline at `min-height: 0`) and its next-step link (`button.shep-nb-go`) are each a pointer target
  of 2.5.8's size on its own, a line of 1.5rem, never under 24 px, as a disclosure's summary and a phrase are
  (`style.py`; the skill's §10 line updated): a notice's line holding one is 24 px tall, about 2 px more.
  **Regressions**, each failing on `96bdb54` (a snapshot with the new tests) and passing after:
  `test_diagnosis_panel.py`'s `test_under_200_percent_text_the_inputs_keep_their_width_and_run_diagnosis_is_reached`,
  `test_top_k_keeps_its_box_whole_in_view_at_the_reflow_and_phone_widths` and
  `test_the_cards_details_and_the_notices_link_are_each_a_whole_pointer_target`, and `test_webui_model_list.py`'s
  `test_the_load_drawers_facts_never_end_at_a_group_title_alone` (a height sweep at 1850 px wide: "Uses" alone at its
  edge at 960); relations only. Pins moved with them: Top-K's CSS pin, the drawer's regions test (the rem minimums read
  at 16 px), the lone-title test's `lt-text`. Evidence: `evidence/lr4d/` (PROGRESS.md; before and after at 1280 × 720
  under 200 % text and at 320 × 568). **Left:** the stacked fields' two columns at 320 CSS px (LR2G-CUT-1's field
  rows: HPO terms and Patient ID about 115 px each, the options' Explanations row 9 px past its column, inside the
  window); Run Diagnosis' known `adjacency` line (dimmed, nothing tied); `FIELDS_FLOOR` in rem for a loaded model's
  card under enlarged text side by side (not measured); the walk's `edge-heading` rule still reads controls only (the
  shell's words rule has its own regression); DR-14 and the rest of Diagnosis' move stay with LR4.)*
  *(2026-12-09, S as built (`wt/lr4s`, from `9106553`; LR1_FINDINGS, "LR4s"). **Question 10 (b):** the shared cut
  no longer gives up room so that a title shows whole (`loneTitle` and `headsWords` deleted): a region runs to its
  foot, a lone title may stand under the fade, which still covers no control, field label or note; the gate's
  `edge-heading` became `fade-cover`. **Question 2 (a):** the gate's `sliver` reads a region's top state only;
  `focus-sticky` and `focus-covered` stay in every state. **Toasts** (the owner's rule): one place under the header at
  the top right, aside only where the focused control would be entirely hidden; the cases for the control in use,
  the last pressed and the header chips deleted; Error and Warning `role=alert`, Success and Info `role=status`,
  prominence by level. **Question 12 (b):** in a short window the chips' whole words decide the compact header
  (`needShort` deleted). **Question 13 (a):** closing the compact list puts the document's and each region's scroll
  back; inputs untouched. **Shell items:** the help bubble's own fixed-length fade retired onto the shell's cue
  (`ShepShell.cue`); DR-14, the ⓘ and Copy marks in em of their words, the ⓘ's box `max(24px, 1.5em)`; the old
  floors have no trace left in code (LR2g). **Codex's point (i):** the gate's fixed numbers are listed in
  LR1_FINDINGS with their reasons; none converted. **Left:** before/after readings at question 10's listed stops
  (checkpoint B's shots); the known lines question 2 takes out of the gate not enumerated (checkpoint B's run);
  `narrow-box`'s ten-glyph floor and the half-frame pin rule kept, for Codex.)*

  *(2026-12-09, M as built: the owner's answers on the pilot pages. **Question 1 (b)**: the gate's relations read
  words before a dimmed control as an `adjacency` line (its same-bar reading, `readBefore`, retired), so A6 and A3 are
  gate lines until fixed, and the fix removes them: Training's facts-slot notice names no action
  (`notice_block(describes=…)` deleted) and Start and Continue… have the cause's phrase once, after them, grouped
  with them; Models' read-only Export has its own D8 phrase after it (Load's `also`/`also_described` deleted).
  **RV-M1**: `renderers.mode_head_html`, the one renderer of Test, Models and Results, shows the note's must-know
  sentence (its first) where the number is and the rest behind the ⓘ after it (`MODE_HELP_TOPICS`). **EXEMPT-1
  (b)**: "Measured on another server" wraps at its spaces (`measured_html`'s `nowrap` deleted), so Results' name
  column stays under half its frame and pinned in DejaVu Sans at the detail's 1280 × 720 width; EXEMPT-1 retired.
  **Compare's heads (Codex's (ii))**: the shared frame's pass moves a sideways frame's header down inside the frame
  to its region's top (`shell` `heads`, `--shep-tbl-head-y`), so every sideways table keeps its heads in view read
  down, with no second vertical region; the header's room is its rows' scroll margin. **The model tree's place**
  keeps (1) no control behind the header and (2) the located row whole, then the browser's nearest position; its
  cut-line criteria and the walk test's cut-line cost deleted, the hold kept. **Training's run bar state test**
  reads a relation (the state's first line box overlaps the facts' by more than half a line), not a 1 px
  tolerance. Regressions fail at `9106553` and pass after (`evidence/lr4m/`). **Left, not verified:** the LR1 walk
  at C1_compare and T1_results (DejaVu) on the real page; the stuck heads judged by the gate's focus and fold rules
  on the real page; checkpoint B's shots.)*

  *(2026-12-09, **P1 as built** (`wt/lr4p1`, from `9106553`): Fine-tune and Test. **One Run → Checkpoint
  arrangement**, `model_list.pair_row`/`pair_ids`: Run, Checkpoint, the list's reload, then one reason line naming the
  three (question 1 (b)); Fine-tune and Test use it, Training can adopt it. **Replaced:** Fine-tune's right-aligned
  reasons (`_why`, `.shep-ft-reasons`) and parent-row CSS, its ident's `RUN_FLOOR` grid (`ident_html`); Test's
  hand-built lock and off lines (`phrase_line`/`marked_line`, each naming its control: T-A); the note form's second
  scroll region (the form now in the Result body); the shared fingerprint's `nowrap` (LR2G-CUT-1: its label wraps, its
  value, Copy and ⓘ one `shep-unit`); Test's ok/amber/grey boxes (`marked_line`); Test's literal " · " in the
  server-fixed values (`SEP`) and in an unreadable checkpoint's reason (a sentence), the report name's `nowrap` date
  (`bound_html`), a run id cut to 8 characters (its own last part), a digest cut (`short_hex`), the check labels' and
  Cancel's `nowrap`. **Shell:** a region that scrolls with no plain focus stop is a named region stop (S5); a dimmed
  control and its reason get scroll margins so the nearest scroll shows both. **Toasts (§6):** Fine-tune's children
  and Test's runs on `notify.away_notices`; Test's started line, Register and Add note done, and Fine-tune's plain
  Stop done (`confirm_stop(subject=)`) are toasts, the start's explanation on the running job's card; refusals stay
  in the page. **T4:** no change (each Start phrase was already one target). **Left:** Fine-tune's task options keep
  their one " · " (an option's form, skill §8) and its tags' "more" summary its `nowrap`; Training is not moved onto
  `pair_row` (lane M's page); question 10 (b) is lane S's cut. Not run here: the whole LR1 walks and checkpoint B's
  screenshots. Evidence: `evidence/lr4p1/`.)*

  *(2026-12-09, P2 as built: Diagnosis, Settings › Runtime and Data locations. **Answer 1 (b):** each phrase is the last
  item of its controls' group (`shep-beside`), after them in reading order and named in their `aria-describedby`: Data
  locations' read-only "🔒 Operator controls only" in Check and Save's group (S-A; it was a group of the bar of its own
  and went under the box, a line below them), Run Diagnosis' reason tied to it (`control=RUN_BTN`) and before Clear,
  the card's Change model… / Stop inference reason in their group by `renderers.phrase_line` (the hand-built lock line
  and the page's right-aligned reason rules deleted), Runtime's Restart/Stop note in their group. The shared layout
  pass judges a group by its controls only (`shell.py`, `rowsOf(grp, '.shep-beside')`): a phrase under its actions is
  the declared form, never a stack. Data locations' phrase adds no width to its group (`contain: inline-size`, as
  RB-WRAP-1's note) so Check and Save keep the box's line (K4) and the group takes that line's rest. **Shared forms
  replacing page rules:** Data locations' top row and Runtime's confirm row are bars (note, then a group); the flex
  bases, `nowrap` groups and `min-width: max-content` buttons of both pages are gone; LR2G-CUT-1's Diagnosis part: the
  stacked fields are one column under `FIELDS_TWO_COLUMNS` (a container query on the input body); the candidate
  heading's name by `renderers.whole_words` (its `overflow-wrap: anywhere` gone); the folded card's run line keeps the
  chain's units (its `nowrap`/ellipsis and the title holding the cut words gone); the literal " · " in these files by
  `renderers.SEP`/`chain_html`; the card's time by `bound_html`. **Toast (§6):** Data locations' bare "Saved" is a
  Success toast through `notify.announce`; an outcome with more to say stays in the row. **Regressions** (fail on
  9106553, pass after): `test_webui_data_locations.py`'s S-A walk and toast tests, `test_diagnosis_panel.py`'s
  phone/reflow fields and Run tie, folded card and path-settings separator tests. **Not reproduced** at 9106553 (first
  use, empty, read-only; 1850 to 1280, 320): L5, the 1366 × 768 line cuts at `#shep-settings-bd` / `#shep-dl-bd`,
  Settings' T4. **Left:** Runtime read-only at 320 × 568 and 320 × 180: Restart and Stop and the bar's one phrase
  (which also names Apply and the two fields) are not seen together when the phrase is brought into view; one phrase
  for three buttons stacked on three lines cannot be in reach of each (pre-existing; a decision, not a patch). Question
  10 (b) comes from lane S's shared cut.)*

  *(2026-12-09, **the inventory of the WCAG 2.2 AA criteria this round did not verify** (LR-D6; LR4p3, docs only).
  Verified by this round's layout work, at the conditions §5.1 names and on the pages each step walked: 1.4.1, 1.4.3,
  1.4.4, 1.4.10, 1.4.11, 1.4.12, 2.4.7, 2.4.11, 2.5.8, and 4.1.3 for the notices and toasts it touched (the skill's
  §10). **Not verified** (no claim either way): 1.1.1 non-text content (the ⓘ, Copy and status shapes have names; the
  charts and the family graph have no verified text alternative); 1.3.1 info and relationships and 1.3.2 meaningful
  sequence (tables, lists, tabs and the tied words are unit-tested, no whole-page audit); 1.3.3 sensory
  characteristics; 1.3.4 orientation (portrait windows are walked, a locked orientation is not checked); 1.3.5
  identify input purpose; 1.4.5 images of text; 1.4.13 content on hover or focus (the help bubble is not checked
  against it); 2.1.1 keyboard and 2.1.2 no keyboard trap (focus walks and
  the compact navigation's keys, no whole flow by keyboard alone); 2.1.4 character key shortcuts; 2.2.1 timing
  adjustable (the 10 s toasts rest on the exception that their facts are in the page, §6, not audited) and 2.2.2
  pause, stop, hide (the polled job lines and the chips update by themselves); 2.3.1 three flashes; 2.4.1 bypass
  blocks; 2.4.2 page titled; 2.4.3 focus order (walked at the stops, not whole flows); 2.4.4 link purpose; 2.4.5
  multiple ways; 2.4.6 headings and labels; 2.5.1 pointer gestures, 2.5.2 pointer cancellation, 2.5.4 motion
  actuation and 2.5.7 dragging movements; 2.5.3 label in name; 3.1.1 language
  of page and 3.1.2 language of parts; 3.2.1 on focus and 3.2.2 on input (a pick that opens or redraws a panel);
  3.2.3 consistent navigation, 3.2.4 consistent identification and 3.2.6 consistent help; 3.3.1 error
  identification, 3.3.2 labels or instructions, 3.3.3 error suggestion and 3.3.4 error prevention (a build, an
  import or a registry write: previews and Cancel exist, not audited); 3.3.7 redundant entry; 3.3.8 accessible
  authentication (the WebUI has no sign-in of its own: D8 reads the request); 4.1.2 name, role, value (roles
  unit-tested, no assistive-technology run); 4.1.3 for messages no step touched. **Judged not to apply, to confirm
  with the pages:** 1.2.1 to 1.2.5 (no audio or video) and 1.4.2 audio control. Firefox and real screen readers are
  not run (§7, "Not verified").)*
  *(2026-12-09, P3 as built (`wt/lr4p3`): the Datasets page's other views. **A7** (the owner's answer 1 (b)): the
  Workspaces list foot is two groups of the shared bar, New workspace… and Import package…, each with its own line
  after it (`shep-beside`); a cause both share (D8, the workspaces folder, the data slot) is said once, the bar's note
  under both (`build_form.BOTH_NOTE_ID`), its phrase tied to both by `data-for` and `aria-describedby`; it replaced
  New workspace…'s line standing between the two buttons. **DR-8** was already built by LR3c's finish (`632cd8c`):
  checked, unchanged. **D7**: every Evaluation data import refusal goes through `evaluation_import.refused`, each
  absolute server path under its folder's name (`workspaces.redact_server`, the listing problems' rule), so a KG edge
  set's checkpoint and the intake directory are named by `<workspaces>/…` and `<intake>`; `server_lists._echo` keeps
  a cut value's closing quote (shared, needed so the redaction does not swallow the sentence). **Jobs**: a source
  download, a build (with its publish), a package import and export are on LR2b's notices for jobs that change
  elsewhere (`datasets_page.data_job_marks` into `notify.away_notices` from the page's one fast tick); on Datasets
  each view's job state shows the job as before. **Text units**: the Built cell and row, Imported (UTC), Sources'
  times and a file's acquired day are on `renderers.bound_html` (the Built column's role is now date); the page's
  own `nowrap` on dates, its rule wrapping the shared tag and its `anywhere` on the details' heading are deleted.
  No literal " · ", hand-built lock line or character cut was in these files (the six " · " are in Models, the
  model list, Diagnosis and Fine-tune). **R-WHY ties** (found by LR1's adjacency gate on these views, the same at
  `9106553`): Sources' Get and Add, the build form's Build, and Evaluation data's Import, Open in Test › and Import
  version… said their need beside them tied to nothing; each need line now names its control through
  `marked_line(control=)` (LR3c's mechanism), and while Get's own download runs the job line, said once after Get
  and Cancel, names both (`renderers.job_state_html` takes the same optional `control`: shared, generic, default
  unchanged). **Left:** Build, Get and Go (the package form's) and their Cancels write
  States only, so they declare no `progress_on` line and an unexpected error stays in Gradio's Error toast (§6
  "Unexpected errors, as built"; it needs each act to output its line, a flow change past this lane's budget);
  the A17 states walk was run at `partial` only (both accesses, zero lines), the other states and the every-page
  walks at the integration; no screenshots (checkpoint B takes them).)*
  *(2026-12-11, checkpoint B's fix lane on `wt/lr` from `366ed90`: the ⓘ's rim only brings a ring under 24 px to
  its target, so under 200 % text a field's ⓘ is its 41 px ring, whole in Gradio's block (Training's Run name; LR4s'
  DR-14, `help.py`); Data locations' In effect gap before its source only where the source follows on its line (a path
  that fits its cell broke at 2560 × 1440 and 1440 × 2560), and a read-only row's phrase under Check and Save gives
  back the group's gap (rows 8 px apart since `82fcfe0b`); the walk reads Chromium 158's `flow-end`; a browser test
  moved to `82fcfe0b`'s phrase after Create; Datasets' building-read_only empty details, intermittent, root open.)*
  *(2026-12-15, Codex's review of checkpoint B (`4b0e5b83`), its answer 2: Fix 5 accepted. A read-only Data locations
  row says its reason phrase once, after the last control it names (after Create where Create is offered); every
  locked control of the group, its box included, is described by it (`aria-describedby`) and comes before it in the
  reading order with no other control between (the row-locks browser test reads both since this date). The rule of
  2026-11-19, the phrase "within one button's height of each locked button", is retired.)*
- **Pass condition:** for each page, LR1's gate zero under the conditions its change touches, its visual-review report
  delivered, its listed special cases gone, and no page override left for a rule a component holds.
- **Not verified, at the end of the programme unless done:** whole pages and flows against every AA criterion (so no
  "AA conformant" claim); Firefox where no run is recorded.
- **Rests on:** [LR-E4](#lr-e1-to-lr-e4-engineering-constraints), [LR-D6](#lr-d6-zoom-and-wcag), LR-T, LR-S.

### Checkpoint B (after the rollout)

One submission (LR-S): the site-wide wiring, which special cases were retired and which shared mechanism took over each,
the final regression, and the material for the owner's manual acceptance. External review comes at A and B only; an
earlier report is made only with evidence that would overturn the plan.

### The checkpoints' delivery list (LR-S)

Each of A and B delivers, on the snapshot it submits:

- the tests each change affects run during development, and not rerun for more confidence once passed;
- on that final snapshot, which holds the site-wide shared mechanisms, one full run of the applicable regression suite,
  the import contracts (`lint-imports`), and a walk through the main flows from the real launcher;
- each failure of the full run classified one by one as a product defect, a test misjudgement, an environment
  problem or a pre-existing one; separate reruns never stand in for the full run;
- independent test data only, never the existing real data or models;
- screenshots showing the footer, the main actions and the states, each comparison set under one content and
  environment, with stress cases for fonts, long names, zoom and many warnings;
- the toast evidence of §6: success, failure, a job that changed elsewhere, closing, repeated polls, the result found
  again, the keyboard and what it covers, no internal information in an error;
- "not tested" marked apart for a real browser, Firefox, GB10 and the owner's hands-on use, never merged into
  "accepted";
- the base and final heads, which shared mechanism took over which special case, a test summary, the open problems and
  the items for manual acceptance;
- each package under 30 MB, with no environment, cache or real model data.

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
7. Its "drop `_BOX_JS`'s first view" and "restate `_PKG_JS`'s" are settled by LR-S O9: product review with
   screenshots at the owner's window, never coordinate gates under the stress conditions.
8. Its new gate items add focus, input and selection kept on a fold or toggle; no loss under reflow, zoom or text
   spacing; reading order; target size by WCAG 2.5.8 with its exceptions; and (LR-S) a toast over the raising or the
   focused control, and unsafe output.
9. Its pilot variants use §5.1's conditions (the full spacing set, not +0.04em alone); no AA claim.
10. Training's banners move to `notice_block` (decided), severity kept and backend rules unchanged, with a short
    in-place line at Start allowed.
11. Its decisions 1 to 6 (§7) are closed by LR-D1 to LR-D7; LR0 also writes LR-T and LR-E1 to LR-E4 into the skill,
    and LR0b writes LR-S.
12. `@layer` (its X4) is conditional and measured by the pilots' behaviour.

## 9. The open points O1 to O12, closed

Raised with LR0 and closed on 2026-12-07 by the owner's supplement agreed with Codex (LR-S); each says what was open,
how it is settled and where the rule now lives. None waits on a further decision.

- **O1, wording and token tests. Closed 2026-12-07.** Was: whether the wording, budget and escape tests keep gating.
  Escaping, options that can be told apart, information complete and identifiers kept as they are stay delivery (gate)
  checks; fixed word, line and separator counts and the help budget are copy review and never block for being over;
  nothing is cut or dropped to meet a count (skill §5, §7, §8, §12; text brief §14; LR1a).
- **O2, four candidate gate items. Closed 2026-12-07.** Was: a line led by closing punctuation, `edge-heading`, the
  chart floor and a whole statement drawn twice. The first, the second and the fourth have their known shared roots
  fixed with regression evidence (BACKLOG 99 in LR2a) and are otherwise visual or copy review, gate findings only where
  they make a fact misread, an operation's reason unreadable or content unreachable. The chart's plot height
  (`PLOT_MIN_HEIGHT`) is guidance; the gate is the labels, data and controls readable and reachable. No new set of
  zero-tolerance appearance gates (skill §2, §12).
- **O3, the size of the 320 px reflow. Closed 2026-12-07.** It applies to every page, delivered through the pilots
  (LR3) and the rollout (LR4) with the shell (LR2g); the stacked 864 px floor (`STACK_FLOOR_WIDTH`, OWN-SW5) no longer
  makes a page wider than its window. Until a page moves, its code keeps the old floor (skill §1.1).
- **O4, text enlargement and px font sizes. Closed 2026-12-07.** Was: whether text must follow the browser's
  default-font-size setting, every `font-size` in style.py being px (66 declarations). It must: the shared font-size
  tokens and the controls that inherit them move to rem, with no per-page conversion and no mechanical conversion of
  borders and sizes; today's hierarchy is kept at the default size; at large text the layout reflows and no text shrinks
  to offset the setting; no second font-size preference or setting path. The 14 px floor is 14 px at the default size
  (0.875rem). Reports say whether a result came from real browser zoom, the browser's text setting, an injected style
  or an equivalent narrow window, and never report a simulation as a real operation. Built in LR2h; how 200 % text is
  produced in Chromium is LR1e's engineering question (skill §2, §10, §12).
- **O5, two scroll layers under 720 px tall. Closed 2026-12-07.** Was: a side-by-side window under 720 px tall kept at
  the floor's size with the page scrolling around its areas' regions. No minimum size makes the page larger than its
  window: such a window is drawn at its own height, folds secondary content or lets an area's actions scroll with its
  content, one vertical layer per area. A list and its detail may each scroll; nested layers where it is unclear which
  one scrolls are avoided; necessary local scrolling of native inputs and option lists is not by itself a violation; a
  reflow never changes input, a selection or a job's state, and never loses focus (skill §1.1, §2; the shell in LR2g,
  until then the code keeps it).
- **O6, rarely changed fields in a drawer. Closed 2026-12-07.** One Details level may hold them, while the main and
  common fields stay easy to find, an important setting that was changed or that affects this operation can be told
  from the summary, a validation failure leads to its field, toggling never resets input, and no Details is nested in
  it (skill §1.5).
- **O7, dense forms (R16). Closed 2026-12-07.** Dense forms are allowed under the shared rule (`.shep-form-dense`),
  never by smaller text, controls too small to hit or covered content, and no text shrinks silently when the layout
  mode changes (skill §2; checked on Training in LR3a and Fine-tune in LR4).
- **O8, LR-T. Closed 2026-12-07** by LR-S's sections on toasts and errors (skill §9a, §9b; §6 here). No warning has to
  be named to become a toast; the reply to the owner's premise in LR0's proposal is withdrawn.
- **O9, first views. Closed 2026-12-07.** Main actions are easy to find in normal use; under zoom, larger text or a short
  window a reasonable scroll is allowed; not all content must reach the first screen at every size; a control and its
  state or reason are found together; no fixed viewport coordinate stands in for a usability judgement. `_PKG_JS`'s and
  `_BOX_JS`'s first views, and Test's Start, job state and Cancel (OPS-C10), are judged by product review with
  screenshots at the owner's window, never as coordinate gates under stress conditions. "Test this model ›" is shown
  specifically in LR3b's screenshots and never called accepted because it can be scrolled to; the owner's D1 of
  2026-11-24 stays the owner's decision (skill §12; LR1f).
- **O10, the footer's exception text. Closed 2026-12-07** by LR-S's section on errors: the runtime footer's own failure
  line stops showing `({exc})` (app.py:91-93) and its issue words carry no exception text (version_checker.py:116, 135,
  170, 205, 210); a summary and the next step are shown and the exception goes to the service log; putting the text
  under Details is not redaction (skill §9b; LR2e).
- **O11, the served font. Closed 2026-12-07** as an engineering check: the served IBM Plex is a Latin subset of about
  230 glyphs, and the real coverage and the fallback that draws → ✓ ✕ ▸, the non-breaking characters, CJK and the
  monospace are confirmed and recorded in LR1e; Plex is not required to draw every glyph (skill §12).
- **O12, what the audit did not determine. Closed 2026-12-07** as engineering verification: the real width of
  `#shep-mp-detail-hd h2` at the owner's windows; which of two causes produced BACKLOG 101's 2 px disagreement; where
  100 (a)'s line broke; real CJK rendering and browser zoom; and whether the latent cases (Training's phrase counted as
  `split-group`, Settings' lock note beside its groups, Test's note form and body overflowing together, the family
  graph's pan, the "."-led place lines) occur in walked states. Each is recorded as reproduced, inferred from the code
  or still to verify, mostly by LR1's walk, and nothing is patched for a cause not reproduced. Firefox runs where it is
  installed (the review host, a real machine) or is marked "Firefox: not run"; it blocks no other work, and no AA
  claim is made (skill §12).
