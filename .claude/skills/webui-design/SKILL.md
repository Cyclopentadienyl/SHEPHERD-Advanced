---
name: webui-design
description: Design rules and the review workflow for the SHEPHERD-Advanced Gradio WebUI. Use whenever adding, changing or reviewing a WebUI screen, label, select, table, help text, status indicator or chart layout (src/webui/**), and before delivering any UI change for review.
---

# WebUI design rules

The rules every WebUI change follows, the author's and the reviewer's alike. They come from the owner's
requirements (BACKLOG 27), the GB10 WebUI acceptance and recheck (2026-10-24/25), and a research pass over design
systems, Gradio, ML tools, clinical decision-support guidance and agent review workflows
(`docs/working/WEBUI_UX_REVIEW_2026-10-25.md`; sources in `references/sources.md`), and the layout-robustness
decisions of 2026-12-07 (the owner with Codex: LR-D1 to LR-D7, the engineering constraints LR-E1 to LR-E4 and the
owner's toast request LR-T; `docs/working/layout-robustness/PLAN.md` §2 has them in full and says which step builds
each in code). When a screen cannot meet a rule, say why in the delivery.
The design brief and the text brief are `references/design-brief.md` and `references/text-brief.md`; this skill wins.

**How this skill applies.** `AGENTS.md`'s rules on the scale of a fix and when verification stops come first. The
skill says how to do the UI work a task asks for; it never widens a task's scope, and a finding outside the task is
recorded for later, not fixed in passing. A task neither adds nor drops a gate: the one gate list, the one
visual-review list and the proposed gate items still open are §12's (LR-D4). Its numbers are guidance, except the
owner's 14 px text floor, the WCAG values (4.5:1 text, 3:1 non-text, 2.5.8's 24 × 24 px target size with its
exceptions, §10) and §12's standard test conditions, which are conditions to test under, never a size a panel must
have (LR-D6); the chart floor (§2) is a proposed gate item, open. **The skill records each rule; a shared component
enforces it** (LR-E4): a page uses that component, and once the component holds the rule the page's special case
for it is deleted, with no second presentation path or flag for the old look. Where a sentence describes code that
does not hold its rule yet, an italic note names the PLAN step that builds it and what stands until then; the code
that still carries a superseded rule is listed in the PLAN's §3.2.

## 1. The owner's principles

1. **One screen, nothing expanded.** At the deployment window (about 1850 × 960 CSS px; landscape 1080p to 4K) a page's
   main task fits without scrolling the page. When it cannot, an area's region scrolls inside (§2), never the frame. **The
   arrangement is chosen by width** (R-ARR, the owner's D11 of 2026-11-24, as Apple's and Google's size classes are;
   `shell.area()`): a window wider than tall tries side by side first, which needs the display floor's width and the
   page's panels to fit (`sideFits()`); every other window, a portrait one or a landscape one too narrow for side
   by side (1100 × 1050, 1233 × 640), stacks. Height never changes the arrangement (a short window folds secondary
   content instead, §2 "When room runs out"). **The display floor** (the owner, 2026-11-23) is side by side's: a
   usable browser area of 1280 × 720 CSS px (`style.FLOOR_WIDTH`, `FLOOR_HEIGHT`). At or above it the interface is
   whole and tidy, the frame never scrolls (each area's region scrolls inside, with its cue), the page never scrolls
   sideways and nothing is compressed to fit; a side-by-side window under 720 px tall is drawn as at the floor,
   shrinks no further, and the browser scrolls the page as a whole. *(Open, the PLAN's O5: there the page and each
   area's region both scroll vertically, two layers against §2's "never nest"; it is settled at LR1's stops under
   720 px tall, 1280 × 640 among them.)* **The stacked arrangement reflows down to 320 CSS px wide** (LR-D6, WCAG
   1.4.10: a 1280 px window at 400 %): the page is its one vertical scroller (its areas flow one under another and no
   area's region scrolls inside, `style.py`'s stacked rules), so a 320 × 180 window has one layer; one column, more
   vertical scrolling and less density are fine; nothing overlaps, covers or is cut; the page never scrolls sideways
   (only §2's sideways content scrolls, in its own frame); and at that size nothing sticky or fixed takes most of the
   window. *(The code still draws a stacked window under `style.STACK_FLOOR_WIDTH`, 864 px, at that width with a
   sideways page scroll, OWN-SW5 of 2026-11-23; that floor is superseded for width and retired by the PLAN's LR2 to
   LR4, never a size to build to. Compare's box still scrolls inside, stacked too, until LR3b.)*
2. **A fact's full statement once on a screen** (softened by LR-D7). A fingerprint, a name, a state, a number or a
   message appears in full in one place, where it reads naturally and stands out. Elsewhere it is referred to by a
   short relation ("same dataset as the run bar"). Repeat it only where the two places can differ (a result's own
   identity against what is selected). Where a fact changes what an action will do, a short line in that action's own
   terms may stand at the action ("This training will run slower") and point to the full statement; it never repeats
   the statement's text.
3. **Pick the form by the content's shape, not plain text by default** (section 4).
4. **Status is colour, shape and word together** (section 6): the owner's traffic lights, readable without colour.
5. **Low-priority detail is one click away** behind a control with a specific label ("Details ›"), never two levels
   deep: no popover inside a popover, no Details inside a Details. A drawer or aside is a container, not a level
   (LR-D5): Details in it may fold secondary explanation and technical detail, one level deep (a simple "view the
   technical details", and each notice in it keeps its own `Details ›`), while what is selected, what this action
   will do, why it cannot act with the next step, and the main fields people change stay in view. Details holds what
   only some readers need, never what most need. Opening or closing it never resets a form, a selection or focus.

## 2. Layout, hierarchy and spacing

- **Three text sizes, two weights.** Region title 20 px, body and values 15 px, keys and meta 14 px (the floor: nothing
  under 14 px); weights 400 and 600. At most two large elements per page, the primary one largest. Squint test: blur
  a screenshot 5–10 px; the main region (results, charts, table) must still dominate.
- **One spacing scale** (2/4/8/12/16/24/32 px): 8 px or less inside a group, 16–24 px between groups; a heading sits
  closer to its content than to the group above. One container level per region: no bordered box inside a box.
- **One vertical scroll region per area** (LR-D3). Header and status rows are in flow, the content row takes
  `minmax(0, 1fr)` and is what scrolls. A list and its detail are two areas and may each scroll; two vertical regions
  never nest, and the reader can always tell which one scrolls (its cue). *(One case stands open, the PLAN's O5: a
  side-by-side window under 720 px tall, where the page scrolls too, §1.1.)* Nothing sticky or fixed, a toast included,
  may cover a chart's plot or axes, a table row or a focused control; a status line is a row of its own (the run view:
  header, charts, resources).
- **Sideways scrolling only in its own frame** (LR-D3, WCAG 1.4.10's two-dimensional exception). The page never
  scrolls sideways. A table whose meaning is in comparing its columns (Results, Compare), or content that truly needs
  two dimensions (a chart, a map, the family graph when its room requires it), may scroll sideways inside its own
  frame when all of these hold:
  - the frame adds no vertical region inside another one: it has no height cap of its own, or it is its area's one
    vertical region itself (the table frame's second form, below);
  - an edge cue on each side shows where more lies;
  - the keyboard reaches and scrolls it;
  - the row's identity (which model or result) stays known at every scroll position;
  - a pinned column covers no data and takes less than half the frame, or it is not pinned.

  Forms, prose and other tables reflow instead.
- **One shared table frame** (`.shep-tbl-wrap`) serves every table, in one of two forms. A box that scrolls sideways
  is a scroll container on both axes (CSS Overflow 3: `overflow-x: auto` turns `overflow-y: visible` into `auto`),
  and a sticky header sticks to its nearest scroll container, so a sideways table's header can never stick to a
  region outside its frame:
  - **a table that fits its width** lies in its area's vertical region, its frame scrolling neither way, its header
    sticky to that region (the room under the header kept by the shared pass);
  - **a sideways table** has, by default, a frame with no height cap, which adds no vertical region, and a header
    that is not sticky (stacked, every table takes this form: `style.py`'s stacked rules). Side by side, where its
    column headers must stay in view as it is read down, the frame is instead its area's one vertical region:
    nothing else in that area scrolls, what heads the table sits in the area's header row, and its header is sticky
    in the frame.

  A page keeps no frame, cue, observer or height cap of its own. *(LR2d builds the shared forms and LR3b moves
  Results and Compare onto them; until then Compare's box is height-capped inside the detail's region
  (`models_page.py:2557, 2628`) with a cue and observers of its own (`results_segment.py:1435-1476`), Results' cue
  is its page's shade (`models_page.py:2499-2502`), and the header's room is set by `model_list.py` alone.)*
- **A region that scrolls ends in a cue over words** (R-CUE, the owner's D4 of 2026-11-24; `shell.py` `fadeAt()`,
  `recut`): its fade, at most about one and a half of the region's lines, is drawn only where it draws the last text
  or value line out (the edge cuts the line, or the line's foot lies in the fade's lower half), a line shown by half
  its height or more above the edge (`shows`: never a sliver of a line's tops in the fade's faintest part); anywhere
  else, the edge in a gap, the region draws the one shared edge cue (a hairline and an inset shadow,
  `data-shep-more-edge`), never a fade over blank space, and a field's box or a control's that starts in that gap goes
  under the edge whole, so its ground never hides the cue. A text or value line the edge would cut without showing
  goes under the edge whole too, as a box does, so no sliver of a line is drawn under either cue (BACKLOG 101; the cut
  learns it in LR2). Words kept for a screen reader are no line. Where its last line in view would be a title (a
  heading or a field's label) with every control it heads under the edge, the region ends in the gap above that
  title, with the edge cue. A group title is drawn as a heading so that rule can see it. That cut is the region's
  top state only (H01, the owner's direction of 2026-11-28): a band that holds the chevron, its height with a step
  of the spacing scale clear above and below it (`--shep-more-gap`; 14 px, a least of the mark's own, never a
  figure of its own), shows a small downward chevron in its middle, under the region, while more lies below (one
  mark token at 3:1, no plate, no motion, nothing to press or focus; drawn on the band's own ground by the shared
  pass, never a node); scrolled down by any means, the chevron goes and the region takes the band's room back in
  the same pass (taller by its cut, the block under it unmoved), content passing its edge with the fade or the edge
  cue; back at its top the cut is measured again from what it holds now, read as at its top (a scrollTop of 1 px
  sets the same cut as 0, once). The new look, and what a band under the least should show, await the owner.
- **A message never shares a row with fields or buttons.** Beside a dimmed control stands only its reason's short
  phrase or one line in the page's words (R-WHY, §9: "Needs a workspaces folder", "Choose a dataset to start."), and
  only while one line holds the control's group and the words; otherwise the words go whole to a line of their own
  under the group, start-aligned, by the browser's own wrap first. Anything longer is the full-width note under its
  group (`.shep-bar-note`), from the group's left edge, at the measure. Words and their control are tied by data, not
  by a position: the control's `aria-describedby` (or the words' `data-for`) names them, they come next in reading
  order, and they are in view with it. A phrase wraps at its spaces only when its own line cannot hold it; it is never
  cut and never right-aligned.
- **Side-by-side groups share their first lines and their first controls' tops** (R-ALIGN, the owner's A of
  2026-11-24): a note one field alone has (its `info=`) follows its control, never between its label and its control,
  and a title with a note keeps a plain label's room; bottoms may be ragged, with no spacer, `min-height` or stretched
  box to even them.
- **Bars wrap groups whole.** A bar (`.shep-bar`) is a wrapping row of groups (`.shep-grp`, `-grow`, `-end`); a
  group moves to the next line whole, and a text box keeps its floor (`--shep-input-floor`): its group wraps
  first, never a squeezed box. A group wider than a whole line stacks inside itself, in reading order, the primary
  action first and one action a line; "a phrase under its actions" and "a group stacked inside itself" are declared
  group forms that the shared pass sets, never an overflow *(LR2c; until then buttons and groups are `nowrap`, the
  PLAN's R1)*. Choice groups are whole too: one line, or one option per
  line when a whole line cannot hold them (the layout pass's mark), never one option alone. In a row of fields a
  choice group takes its one-line width; in a column it keeps the column's width, on its edge. A segmented control
  whose labels must stay whole (`style.SEG_WHOLE`) is a choice group too: one row, or one label a line.
- **One content edge per panel.** Every heading, text, label and field of a panel column starts on one edge
  (`--shep-inset`; Gradio blocks in a panel pad vertically only, so a form's row keeps
  `--shep-gap-between` between its fields and draws no ground of its own). Indent only for subordination:
  list text, a Details body, the words after a status mark (which keeps a column of its own).
- **Panels sized by what they hold** (`.shep-sized`: `--shep-panel-basis`, `--shep-panel-grow`,
  `--shep-panel-min`, in rem or em), not by `scale=` shares fitted to one window.
- **A field's width comes from its role** (R-WIDTH, the owner's D12 of 2026-11-24): a number `--shep-w-num` (10ch), a
  name `--shep-w-name` (28ch), a path or a search growing along its row from `--shep-w-grow-min` (24ch), a choice its
  longest option (`shep-w-num`, `-name`, `-path`, `-search`); white space beside a short field is fine. An accordion's
  mark sits by its title and the whole title row toggles. A button is its words' width (the least specific default)
  and keeps every word; only when no line of its own can hold them do they wrap at their spaces, never past its box.
  It spans only as the one drawn action of a fieldless area no wider than its panel's widest field, with nothing
  beside it (`shell.spans()`), and a column that only wraps one action is that action's width.
- **Charts are never squeezed.** Each plot keeps a floor (`PLOT_MIN_HEIGHT`, 170 px of plot area; about 200 px
  at the owner's window, where the four plots measure 198 px each, the shared epoch axis labelled once under them),
  judged by the chart's container, never the window; where the plots cannot all keep it, the chart region scrolls.
  The floor is a proposed gate item, open (§12; the PLAN's O2). The arrangement is the default, and its check is
  visual review (§12): stacked, 2 × 2 from a figure of `charts.TWO_COLUMNS_FROM`, one column below; side by side,
  2 × 2. Lines meet 3:1 against the plot; series differ by more than colour, and the legend and tooltip swatches
  draw each series' own dash pattern.

### When room runs out (LR-D2)

A default order, not a sequence every component must walk: each kind takes the step that works for the room it
lacks.

1. **Wrap** inside each box: prose at the measure; a unit moves to the next line whole, then breaks only as its role
   allows (Text roles, below).
2. **Stack**, usually the answer when width runs short: words beside a control go under its group; groups and fields
   wrap whole; grids lose columns; a group wider than its line stacks inside itself.
3. **Fold secondary content**, usually the answer when height runs short (stacking makes a short window worse): a
   notice's technical layer behind its `Details ›`; optional table columns into row facts; a card's identity behind
   its Details; reminders unrelated to the current operation into one meaningful summary (§6).
4. **Scroll**, in the area's vertical region with its cue; an action area may scroll with its content. Sideways only
   in its own frame (above).

At every step: the consequence and next step of a warning about the current operation stay visible; the primary
action and the line that says what it will do are seen together when either is brought into view; folded facts stay
one activation away; and a change driven by room never suddenly folds what the reader is reading or operating (what
holds focus, the pointer or an edit), and never loses input, selection or focus (a reflow may move it, never take it
away). **The browser lays out first** (LR-E3): wrap and reflow come from CSS (flex-wrap, intrinsic sizes, grid
`minmax`, container queries); the shared layout pass (FIT, FOLD, the cut) measures only what CSS cannot express, never
text glyph by glyph and never by moving things back and forth in a loop, and no page has a measuring script of its
own. *(LR2c to LR4 remove the page placement mechanisms that remain, Data locations' measuring script among them; the
PLAN's R5 lists them.)*

### Text layout

- **Measure and rhythm.** Prose takes `max-width: var(--shep-measure)` (56ch: about 73 characters a line);
  tables, key-value rows, options and code rows are exempt. Spacing comes from the tokens, never from
  `<br><br>` or a first-line indent: item 4 px < paragraph 8 px < above a heading 16 px, below a heading
  4 px; line height 1.45 for text that wraps, 1.3 for one or two lines. Text that can wrap is start-aligned.
- **Text roles** (LR-D1): no data is lost, but not every value is a bar that cannot bend; a row may grow taller so
  that a name, a font or a panel's width can change and the text still reads whole.

  | Role | Rule | Drawn by |
  |---|---|---|
  | A number with its sign and unit; an epoch | One unit: never cut, never broken inside, never parted from its sign or unit | `renderers.bound_html` |
  | A date and a time | Whole when the line holds them; otherwise the one break allowed is between the date and the time; neither is ever broken inside | `bound_html` (`_BOUND`) |
  | A long name, identifier or path | Wraps at its own separators (`/ . _ -`, with `<wbr>`), as a last resort anywhere inside its box rather than overflow; never cut, and never kept on one line by squeezing a neighbour | `renderers.token_html` (`_pieces`) |
  | A short name or fingerprint in a list, option or chip | May keep its short form (a middle cut that keeps the part that tells it apart, such as a date tail); the full value can be seen by keyboard and copied, and options stay distinguishable; a `title` alone is not enough (§6) | `ident_html`, `fit_option`, `middle_cut` |
  | Prose and labels | Wraps naturally at the measure; a sentence is never `nowrap` | the shared text classes |

  A unit closes with the punctuation that follows it, up to the next space, so no line starts with `,` `.` `:` `;`
  or `)` (BACKLOG 99). Layout never changes an identifier's or a value's characters, so what is copied is the value
  itself: a break inside one is `<wbr>` or CSS only, never U+200B, U+2011, a soft hyphen or any other inserted
  character. Compare follows these same rules; no view has a break system of its own. `text-wrap: balance` and `pretty` are progressive enhancement: no unit depends on them.
  *(LR2a makes the renderers close a unit with its punctuation and let a date and its time part; until then `_BOUND`
  leaves the comma after it outside, BACKLOG 99. Compare's own breaks go in LR3b.)*
- **Message shape** (reasons, refusals, notices, warnings, empty states, toasts), in this order: what happened or is
  true and what it means for the reader, one lead of 20 words or fewer; then what the reader can do or who can act,
  as a sentence or one link; then the technical layer (why and how, codes, paths, versions, exception text) as term rows
  under `Details ›`, which closes the lead's last line where the line has room and opens its rows under it, on the
  words' edge (R-DETAILS, `renderers.notice_block`); environment variables, lock files, guide sections and codes only
  there or in Ref. Every producer returns these parts (a handler refusal, a footer issue, a listing or registry
  problem, a notice, a toast) and one renderer draws them; no message is cut mid-sentence by a character count.
  *(LR2b for the shared producers, each page's own as the page moves, LR3 and LR4; the PLAN's R17 lists those that do
  not yet.)* No
  semicolons, "please", "sorry", "oops", "invalid", "an error occurred" or "we".
- **Literal tokens** (paths, variables, flags) in the monospace token (`code`, `.shep-mono`), at least 14 px,
  breaking as their role says (`renderers.token_html`), never `break-all` on words, never U+200B.

## 3. Navigation and what looks clickable

- **Each navigation level looks different.** Level 1 is the header switch (Diagnosis / Research; its accessible name
  is "Area"), level 2 the page tabs (underline, at least two cues for the selected one; a tab under the pointer gets a
  fill, never the underline), level 3 in-page segmented controls. No two levels share a treatment, and in-page radios
  do not copy the level-1 switch.
- **The research tabs are drawn in groups** (decided by the owner, 2026-11-22): "Datasets │ Training Fine-tune
  │ Test Models" (`shell.TAB_GROUPS`). The groups are not stages (Datasets is still Prepare): a gap before each
  later group's first tab and a decorative line in it (an empty `::before`: no node, role, focus stop or text),
  drawn only while the tabs sit on one line; no tab moves and the tab order is unchanged.
- **One row while it holds them.** Tabs, the header's items and a bar's facts sit on one row while it holds them and
  otherwise wrap whole (`overflow_behavior="wrap"`); one row is a visual-review preference (§12), never kept by
  squeezing.
- **The research stage is a hint, not a tier of labels.** The research page tabs sit in one row with no group captions
  above them; the stage of the page shown is plain text at the right of that row ("Stage: Prepare", "Stage: Evaluate"),
  from the one mapping `shell.STAGES`. It is no control: no tab box, hover, underline, pointer, focus stop, role or live
  region. It follows the page shown however it was opened, never a running job, and none shows off the research pages.
  When the row has no room it takes a right-aligned line of its own; nothing is shrunk to fit.
- **Labels are text, not chips.** Field labels are plain 14 px/600 text; a tinted pill reads as a tag or a button.
  Static headings get no background.
- **A lock means "refused".** A gated button shows no lock while the operator may use it; when D8 refuses, the button
  is dimmed, shows the lock and has R-WHY's phrase "Operator controls only" beside it (§9), which opens the D8 chip's
  answer for this request.

## 4. Choosing the form

| Content | Form | Example |
|---|---|---|
| One thing, several attributes | Key-value summary list (`dl`: key column 8–12em, value, optional Copy) | Run details, the chosen checkpoint, a model's identity |
| Many things, the same fields, compared | Table (rows × columns), 32–40 px rows, 1–2 word headers | Models, reports, the R10 overlap matrix (training / validation × disease / phenotype set) |
| Choose one of many | Short options; two cascading selects for a hierarchy; a single-select table when options need columns | Run → Checkpoint |
| How to do something | Numbered steps | Continue: Run → Checkpoint → Check → Continue Training |
| Two things that differ | Comparison table, differences only | the parent checkpoint against the run shown |
| A quantity or proportion | A bar or progress line with the number | 195 / 1000 epochs, 10 of 13 cases ranked |
| A state | Status indicator (section 6) | Operator controls, GPU, a model loaded |
| An explanation | One-sentence answer, then facts as key-value rows, the narrative collapsed | Evidence for a candidate |
| A lineage (what was made from what) | Node-link tree drawn as DOM: one node per run, each edge from the exact parent file; nested lists, per node a body button (selects) and, with children, a sibling arrow button (folds only); an idle node is as large as its text, the arrow area shows on hover or keyboard focus and always on touch; details stay in the Details column | Models › By family |

Text that runs past two lines gets structure: an answer-first lead, then bullets or key-value rows. **Information
load** (R-LOAD, the owner's B of 2026-11-24): adjacent text with no control or heading between stays within about
three rendered lines, or it becomes key-value rows or goes behind `Details ›`; a summary shows the facts its stage
needs, declared as data (Fine-tune's `PARENT_STAGE_FACTS`), the rest behind its one Details. A reviewer judges each
cluster; no walk rule counts lines.

## 5. Words

- **Front-load.** The first two words (about 11 characters) carry the meaning of a label, option, row or help lead.
- Sentence case and full words ("Learning rate", "Graph layer type"); internal codes (Mode C, D3, R10, SHEPHERD_*)
  only beside a plain label, or in a trailing "Ref:" line.
- Sentences up to 20 words (25 at most), paragraphs up to 3 sentences.
- **No dot-joined chains.** At most one " · " (`renderers.SEP`, never a literal) in a label, option or row; facts that
  need more go into a key-value list.
- **Identity in three layers:** a short human label in titles, lists and options (name · architecture · time); the
  12-hex fingerprint with an icon Copy in that object's details; the full provenance one click away. Option values keep
  the full key (Gradio `(label, value)` tuples), so shortening a label never changes what is chosen; a short label keeps
  the part that tells it apart, and the full value stays viewable and copyable (§2, Text roles).
- An uncalibrated number is named for what it is ("Score", never "Confidence" or "Probability").
- Numbers are right-aligned with tabular figures; units are said once, in the header or key; a number in a sentence
  keeps its sign and unit with it as one unit.

## 6. Status indicators (traffic lights)

The `--shep-status-*` tokens exist since K6 (`src/webui/style.py`), as aliases of the tag colours with no new hex; the
existing `shep-tag-ok/-grey/-amber/-red` classes carry the same colours.

| State | Colour token | Shape | Word |
|---|---|---|---|
| OK, on, current | `--shep-status-ok` (green) | ● filled | On / Loaded / Current |
| Off, not loaded, not applicable, unknown, cannot be verified, absent | `--shep-status-neutral` (grey) | ○ hollow | the state's own word (below) |
| Needs attention, does not block | `--shep-status-warn` (amber) | ▲ | the condition, short |
| Error, refused, blocks the task | `--shep-status-error` (red) | ✕ | the condition, short |
| Running | `--shep-status-info` (blue) | spinner (only here) | Running |

- **Missing states keep their own words.** Off, Not loaded, Not applicable, Unknown, Cannot be verified (unverifiable)
  and Absent (not recorded) say different things and are never merged into one "Off" or "—". A dash means only "no
  value here" where nothing else is meant; an unverifiable result never reads 0, — or "none".
- Colour never carries meaning alone (WCAG 1.4.1): the shape and the word do. Show the word beside the mark; a mark
  without its word is allowed only where space forces it, and then it gets a bubble on hover **and** keyboard focus
  plus an `aria-label`. Hover-only text is not enough (keyboard, touch, screen readers).
- Red is for errors and refusals only; "disabled" or "off" is grey. Normal states are quiet (plain text or neutral);
  only states to watch get a coloured lozenge. A notice or warning keeps its mark and word at body size wherever it
  is drawn: moving, folding or summarising it never demotes it to muted small text.
- No raw status hex outside the tokens.
- **Warnings by what they do to the reader** (LR-D2). A warning that affects the operation in front of the reader
  keeps its consequence and next step visible and prominent ("No workspaces folder is set. Training cannot start." and
  the link to Settings › Data locations). Error codes, package versions, technical causes and long explanations go
  under its `Details ›`. Reminders unrelated to the current operation merge into one meaningful summary that names
  their kinds (slower, unavailable, a result needs attention), with a way to view each; never a bare count ("Warnings:
  3"). Environment warnings lead with the consequence ("No CUDA device visible: GPU training is unavailable"); the
  runtime footer draws its issues this way, versions and exception text under its Details. *(LR2e; today it joins
  every issue into one mark, `app.py:96-99`.)*
- **A header chip that names no holder has four states, never one** (R-STATE, the owner's "unread" of 2026-11-24;
  `chips.py`): not set up (a missing setting, "GPU jobs: not set up": grey ○), not read yet (before the first read,
  "… not read yet": grey, no mark), could not be read (cannot be verified: grey ○) and lock not usable (it refuses
  every managed job: red ✕). Each is its own kind, `data-state`, class and words; a page reads them by kind
  (`chips.LOCK_UNUSABLE`), never by their words.

## 7. Help bubbles (ⓘ)

- A bubble is a **toggletip**: click, Enter or Space opens and pins it; Esc and an outside click close it; hover and
  focus preview it (hover after a short delay). Pinned, it is a dialog; a hover preview is a tooltip.
- **Budget (guidance):** a lead of about 90 characters that answers the question (aim at 78: two lines of a
  320 px bubble); then none or 2–4 items or term rows of one form, each 76 characters at most; about 60–80
  words in all; Ref last. `help.budget_problems(text, help.TEXT_BUDGET)` names what a text runs over. Every
  registered text is held to it (`test_webui_help.py`); the one exemption is words kept verbatim from their
  source: a lead that is its field's `FieldSpec.description` (API wording) and a governed note.
- **A bubble is judged by four things** (R-HELP, the owner's C9 of 2026-11-24): it covers no control, it reads at
  4.5:1, every trimmed fact stays reachable (Details or the Ref line), and its facts are complete: up to four items
  when needed, different facts never merged to reach three, never padded to two. The two-line count in the 320 px
  bubble is a note, not a gate (fonts and zoom change it); the budget above stays the gate. In a setup topic the GUI
  path and the desktop start come before environment variables and SSH.
- **Never the only place for must-know facts.** Formats, units, refusals and states that change what happens are
  visible text (`info=` under the field, or a dimmed control's phrase or need line). A bubble explains; it does not
  warn.
- **Placement never covers the field it explains**, nor, for a reason's phrase, the controls the phrase names
  (`data-for`). `help.py`'s `place()` tries beside, above and below, sliding along each side, and takes a place that
  covers no other control; where none holds the whole bubble, it opens shorter in the tallest place that covers none
  and still shows its head, its lead and two lines, its text scrolling inside under the shared cue, and where no place
  of its width is clear, the same at a narrower width (220 px at the least); only where no such place exists does it
  take, of the places tried, the one over the fewest controls. That least (its head, its lead and two lines) is the
  floor, kept by the owner's F4 of 2026-11-25: a bubble is not compressed further, so that it stays readable; one
  bubble is open at a time and the scroll cue says there is more to read, so the few places where it still lies over
  another control are accepted. A reason's phrase opens this same bubble, anchored at
  the phrase and reading its source's hidden text by id.
- **One bubble, extended only when needed.** Today's bubble (`src/webui/components/help.py`) reads every text by one
  small grammar, defined there once (`BULLET`, `TERM_PATTERN`, `REF_PREFIX`, read in Python by `help_lines`) and given
  to its script as written: the first line is the lead, shown bold; "- " lines form one list; a line led by a short
  capitalised "Term: " shows the term bold; a "Ref:" line, last, holds codes and source references, muted; any other
  line is a paragraph. When a text needs more structure than that, extend that one shared component and its grammar;
  do not add a second tooltip mechanism, and do not make every text take on more structure in advance. Whatever it
  renders is built with `createElement` and `textContent`, never parsed as HTML; a test feeds `<img src=x onerror=…>`
  and must see literal text.

## 8. Selects, lists and tables

- Options are 40 characters or fewer, unique, with the distinguishing token first and at most one separator. Over
  about 15 options: filterable; under 5: a radio or segmented control.
- The chosen item's details show in a summary list beside or under the select, never in its option text.
- Checkpoint options say what the file is ("Latest save", "Top-k save") and how far it trained (`completed_epochs`;
  an older file without it says "recorded epoch"). If "best" is used, it means the best value of the run's own
  recorded selection metric, in its recorded direction, among this run's saved files (the checkpoint's
  `callbacks.model_checkpoint` `monitor` and `mode`: a base selects on `val_lp_accuracy`, a task model on
  `val_pooled_mrr`, both higher is better; `checkpoint_paths.ranking_score_detail` reads the value), named by that
  metric and read from the list's metadata, never from file names; ties may share it; an LP figure is never called
  MRR; a missing score, weights only, early stop and extend limits stay visible. A word on an option never changes its
  value, digest or permission. A validation figure is named as the Trainer's, never as a test result.
- Tables: a title with its count, a one-line description, the name column first, selection opens details beside the
  list without leaving it. A table that scrolls sideways (§2) keeps each row's identity known when scrolled; its name
  column is pinned only while it covers no data and takes less than half the frame. A focusable row never sits under
  the sticky header. No ARIA `aria-selected` on rows of a plain `table`.

## 9. Empty, waiting and refused states

Every empty region says, in its own words per cause, what will appear and the next step, with at most one action:
first use, waiting for a job, filtered to nothing, not recorded, refused. **First use** (no workspaces folder, no
results registry): each cause once per screen, where it empties a region, through the one notice
(`renderers.notice_block` / `notices_block`, from `server_settings.Notice` via `workspaces.setting_notice` and
`lock_notice`), its GUI path as the link ("Choose one in Settings › Data locations"), the rest under Details ›;
every control it dims has the notice's phrase beside it (R-WHY, below), never the notice again. An empty state is in
the flow (`.shep-empty`), never an overlay. A refusal says who can act ("Operator controls only", D8's reason one
activation away). Refusals stay visible inline next to what they disable. No refusal, reason, state, warning or
must-know fact auto-dismisses or lives only in a toast; the one timed message is §9a's toast, whose fact is also on
the page.

**Every notice is a `server_settings.Notice` drawn by `notice_block`** (LR-D7), Training's failure and PyG-fallback
banners included: what happened and what it means for me, then what I can do, then the technical details under a
closed `Details ›`. It has no box, no scroll of its own and no page-only kind; its severity (§6's colour, shape and
word) stays clear at body size, so a notice that was a banner keeps how serious it is. Drawing a message as a notice
never changes what the backend allows or refuses. *(LR3a moves Training's two banners; until then they are its own,
`training_console.py:2001-2073`.)*

**Why a control is dimmed** (R-WHY, the owner's D6 of 2026-11-24, and SW-C11): one reason source per cause
(`renderers.REASONS`: a setting's notice, a header chip's hidden text, or, since 2026-12-01, a registered help
text, ``"help"``, for a cause of the server with neither: `no_gpu`, "No usable GPU here", BACKLOG 84), its whole
reason drawn once per screen.
Beside each dimmed control stands either its cause's phrase, five words at most, a focusable link-styled button keyed
to that source (`reason_phrase`: a notice's is brought into view with the focus on its link, a chip's or a help
text's opens the help bubble at the phrase), or, for a cause of the page's own, one line in the page's words led by the need
(`need_words`: "Choose a dataset to start.", "Load a model first."). Where the cause's own notice is drawn in the same
bar as the controls it dims, nothing is added beside them: the notice names them (`notice_block(describes=…)`). The
control's `aria-describedby` names its phrase or notice. Two causes are never one phrase, and the words never say
"disabled", "see above", "see below" or "(see <place>)": the dimmed look says the control cannot be used.

## 9a. Toasts (LR-T, the owner's request of 2026-12-07)

*Proposed, open until Codex's review settles it (the PLAN's O8): nothing of this section is built before then
(LR2b), and its checks are proposed gate items (§12). Under it no warning or notice drawn today becomes a toast, each
of them being true for as long as its cause lasts, a refusal or its reason, or something a read-only viewer must see
(conditions 1 to 3 below); only success confirmations move. The PLAN's §6 gives the reasons for that review.*

**A toast is for a time-bound message** (the owner's note of 2026-12-07: toast messages are usually time-sensitive):
it reports an event at a moment and has done its work once seen, as IBM Carbon's toasts ("short, time-based", for
system messages), Material's snackbars ("brief messages about app processes") and WCAG 2.2.1's example (a new-mail
toast, the mail itself in the inbox) are. A warning can be one when it is such an event (a job this session started
went badly while the reader was elsewhere); a warning about something that stays true is not, whatever its level.
A toast (Gradio's `gr.Success`, `gr.Info`, `gr.Warning`, `gr.Error`) announces an **event** whose lasting result is
already shown or recorded on the page; it is never the record of what happened. **A message stays inline** (in the
flow beside what it concerns, until its cause changes or the reader acts again) when any of these is true:

1. it refuses, dims or blocks something, or says why (R-WHY);
2. it states something that stays true: a missing setting, a chip's state, the runtime, no model loaded, a job
   running, failed or done, a caveat;
3. a read-only viewer or another operator must see it (a toast reaches only the session that raised it);
4. it asks for an action later, or holds a value to read or copy (a path, a code, an exception's text, a full name);
5. it is a form validation failure;
6. it would otherwise be the only record of what happened.

Otherwise one toast may announce the event, of one of three kinds:

| Kind | When | Level and time |
|---|---|---|
| Done | The reader's own act succeeded and the page shows the result only as a quiet change (a model loaded, a report registered, a note added, a stop done, a row saved with nothing waiting); its failure stays inline | `gr.Success`, 10 s |
| Away | A job this session started finished, failed or was stopped while the reader is on another page; once per change and session, never on a read or a poll | went well: `gr.Info`, 10 s; went badly: `gr.Warning`, until closed |
| Unplanned failure | A handler failed in a way nobody planned: fixed words ("That did not finish. Nothing on this page changed."), never the exception's text, whose cause goes to the log | `gr.Error`, until closed |

- **The level sets the time, never the call:** Success and Info 10 s, Warning and Error until closed
  (`duration=None`, never `0`); a level never mixes timed and untimed toasts, because Gradio's timer closes a level's
  whole group.
- **Shape:** the message shape's first two layers in at most two sentences: what happened and its effect (20 words or
  fewer), then where to look ("Open Research › Training to see it."). No technical layer, codes, paths or versions: they
  stay in the inline record under its Details. The lead is in the text, because the toast's header shows only the
  level's word; every value is escaped; long identifiers are left out.
- **Placement:** a toast covers neither the header chips, nor the control that raised it, nor the focused control,
  the shell placing `.toast-wrap` once. *(LR2b; today it is Gradio's own, fixed at the top right, where row 1's
  chips and ⚙ Settings are drawn.)*
- **One shared helper** raises every toast and holds the kinds, levels, times, words and escaping; no page calls
  `gr.Info`, `gr.Warning`, `gr.Success` or `gr.Error` itself. *(LR2b builds the helper; none exists yet, and the app
  raises no toast of its own today.)* Toasts come only from queued events, so a `queue=False` handler (every timer
  poll) draws its failure inline. `show_error` is off: an uncaught exception never shows its raw text; the helper's
  unplanned-failure toast does the telling. *(LR2b; today `app.mount_options()` leaves Gradio's default, on, §11.)*
- **Kept as they are:** Gradio's own "Connection Lost" (a lost connection is an emergency, WCAG 2.2.4), and Copy's
  in-place "Copied" (a browser-only act raises no toast).

## 10. Accessibility

**WCAG 2.2 AA is the design target** (LR-D6), verified in stages. This round verifies the criteria the layout work
touches: 1.4.4 resize text (200 %), 1.4.10 reflow (320 CSS px), 1.4.12 text spacing, 1.4.3 and 1.4.11 contrast, 1.4.1
use of colour, 2.4.7 and 2.4.11 focus visible and not obscured, 2.5.8 target size, and 4.1.3 status messages for the
notices and toasts it touches; the other AA criteria are inventoried separately (the PLAN). 200 % text and 320 px
reflow are different requirements: passing one never stands for the other. No delivery says "AA conformant" until
whole pages and flows are verified.

The floor, today: text contrast 4.5:1 (placeholders and `info=` included; never use a placeholder for information);
borders, focus rings, selected indicators and chart lines 3:1; every interactive element shows focus; targets at least
24 × 24 px by 2.5.8 with its exceptions: an undersized target passes when a 24 px circle centred on it meets no other
target or its circle (spacing), when another control on the page does the same thing and meets the size
(equivalent), when it sits in a sentence or a block of text, as a notice's GUI-path link does (inline), or when it is
the browser's own; the ⓘ and Copy buttons are not inline and meet the size; correct roles (tablist/tab,
listbox/option, dialog for a pinned bubble); a control and its hint in the same reading order as they are drawn; a
status message announced
without moving focus (`role=status`, `alert` only for an important error); text survives the 1.4.12 overrides (line
height 1.5, paragraph spacing 2×, letters 0.12em, words 0.16em) with nothing clipped, covered or lost.

## 11. Gradio 6.30 notes

- `gr.Dropdown` options are plain text: no per-option description, no grouping, no two-line options. Use
  `(label, value)` tuples, cascade with `.change` (or `.select`, which carries the index), and put the chosen item's
  facts in `info=` (markdown; HTML escaped) or a summary list. The options list fades out for 200 ms on blur and
  reopens on focus: screenshots and tests wait for it to detach, and Print Screen catches it half-transparent.
- Gradio writes inline styles on blocks (e.g. `overflow: visible`): a scroll region needs `!important`.
- **Cascade layers** (LR-E1): `@layer` may be adopted only with one explicit order for Gradio's unlayered CSS, the
  shared rules and the page rules together, because unlayered rules beat every layer, inline styles beat normal rules,
  and `!important` reverses the order of layers; wrapping only the shared rules would let page rules win more often.
  It is proven step by step on the three pilots by behaviour under §12's conditions; the number of `!important`
  removed is never the measure.
- **Toasts** (§9a): `gr.Info`, `gr.Warning`, `gr.Success` and `raise gr.Error` take `duration` (10 s by default) and
  reach only the session whose **queued** event raised them: a `queue=False` event (`/run/predict`) or a browser-only
  act raises none. They stack in one fixed `.toast-wrap` at the top right, one box per level, `role=status` (the error
  box too), focus never moved; the header shows only the level's word (`title=` is ignored); the text is sanitised
  HTML with `word-break: break-word`. A level's timer closes its whole group; only `duration=None` is untimed (`0`
  closes at once); a hidden tab's timers run on, throttled. `gr.mount_gradio_app` defaults `show_error=True`, which
  shows an uncaught exception's text, a server path included, to the session for 10 s.
- Theme variables reach Gradio's own pieces: `--block-title-background-fill` (label chips), `--input-border-color`,
  `--block-info-text-color`, `--input-placeholder-color`.
- `gr.Sidebar` is a fixed full-height overlay: not for page navigation. Keep page navigation in `gr.Tabs`
  (`overflow_behavior="wrap"`, Settings with `alignment="right"`).
- A third-party `gradio_*` component is judged on its merits: it must work offline (no CDN, no Google Fonts), be
  pinned, be maintained and render safely (escape what it shows). Otherwise build the small widget as `gr.HTML` with
  `js_on_load`, event delegation on `element`, and every value escaped in Python.
- Target only `elem_id`, `elem_classes`, the documented `<elem_id>-button` tab ids and ARIA attributes; keep a tested
  inventory of any Gradio-internal class used (since the 2026-11-22 sweep: `fieldset.block` with its options'
  `.wrap`, `.wrap:has(> .wrap-inner)`, `.block.padded` and `--block-padding`, a panel's `.form` ground and
  gap, `.row` as a row of fields, a `gr.HTML`'s `.html-container` and the element inside it, empty while it
  says nothing; and `.toast-wrap` once the shell places it).
- Gradio's reset (`.gradio-container-<version> p, ol, ul { margin: 0; padding: 0 }`) is one class and an
  element: a rule that spaces a paragraph or a list needs two classes. If such overrides keep growing across milestones, record the decision
  between `gr.HTML` islands and a custom frontend on `gr.Server`.

## 12. Before delivering UI work

Choose the checks by the change's risk, run them once, and say in the delivery what was checked and how. Do not rerun
checks that already passed for the same code.

| Change | Checks |
|---|---|
| A new screen or a changed layout (before it is built) | a static mockup first, its small sources committed with a README that says who checked it (self-checked or owner-approved; e.g. `docs/working/ops-wiring-and-ui-ux/mockups/`); without the owner's approval it is never called accepted (B27-P) |
| Any visible change (when it is delivered) | before and after screenshots of what changed, at the owner's window (about 1850 × 960) and the display floor (1280 × 720), named in the delivery and in the ledger row it closes (B27-P) |
| Wording, a label, an option or help text | the unit test that pins it (options: unique, short, one separator; help: the lead answers the question) |
| A colour or theme token | the contrast test of the tokens it touches |
| A widget or renderer (HTML, JS) | a unit or Node test of what it renders, escaping included; one look in the real app |
| Layout or scrolling | geometry measured in the browser at the owner's window (about 1850 × 960) and the display floor (1280 × 720), judged by the gate below (no horizontal page scroll, no ambiguous or nested region, nothing sticky over a chart axis or a focused control by `document.elementsFromPoint`, the same after floor → wide); a screenshot of each. Pass conditions are relations to what is drawn (inside its row, off its neighbours, the same control under the pointer), never a line count, a column count, a named window or a fixed pixel figure |
| A broad layout change across pages | the above at the check sizes (1850 × 960, 1550 × 830, 1366 × 768, 1280 × 720, 2560 × 1440, one window below the floor, drawn as at the floor, a landscape window too narrow for side by side (1100 × 1050) and the same window turned (1050 × 1100), stacked, and the portrait windows 1080 × 1920 and 1440 × 2560, stacked) and under the standard conditions below that the change touches, a read-only browser, and axe-core offline (e.g. `axe-playwright-python`) |
| A repeated fact (rule 1.2) | count the fingerprint, run id or name in one screen's visible text; each repeat is delivered with its reason (two places that can differ, or a short in-place line at an action), as visual review; a notice's or reason's whole statement drawn twice is a proposed gate item (below) |

**Two classes of finding** (LR-D4), and the items still open:

- **Gate: blocks delivery.** LR-D4's six kinds, and nothing else:
  - *text or a control covered or clipped*, a sliver of a line at a region's edge included, under a fade or the
    edge cue alike;
  - *data that cannot be reached or is not whole*: the page scrolling sideways, a fact neither visible nor one
    activation away, a unit or token broken against §2's text roles, an identifier cut with no full value to see and
    copy, options that cannot be told apart;
  - *an operation that goes wrong*: the control under the pointer changes, a stop never settles, a fold or a Details
    toggle loses input, selection or focus or suddenly folds what is being read or used;
  - *focus lost*: not reachable by Tab, not visible at 3:1, covered by anything sticky or fixed;
  - *a hint on the wrong target*: a dimmed control's `aria-describedby` missing, empty or not next in reading order;
    words that point at a reason drawn elsewhere ("see above") or name a dimmed control's state ("disabled") instead
    of its cause; a help text drawn on the page instead of in its bubble;
  - *a required accessibility value missed* (§10).
- **Proposed gate items, open** (the PLAN's §9). Each is a candidate, not a settled gate: until it is decided the code
  holds it as it does today, a delivery names a finding of one as provisional, and the decision moves it into the
  gate or the visual-review list here.
  - O2: a line led by closing punctuation (BACKLOG 99); `edge-heading`; the chart floor (`PLOT_MIN_HEIGHT`, §2); a
    notice's or reason's whole statement drawn twice on one screen (`notice-repeat`, `reason-repeat`; rule 1.2 as
    LR-D7 softened it).
  - O1: the wording and token tests (options short, unique, one separator; `budget_problems`; the banned words; the
    literal-text escape test; the type scale), which gate today.
  - O8: §9a's checks (a refusal or state sent only as a toast, an exception's text in one, the raising or the focused
    control under `.toast-wrap`).
- **Visual review: never fails the suite, never dropped.** Preferences of shape: how many columns, exactly how many
  lines, side by side rather than stacked, edges exactly flush, one row for facts, tabs or the header, gaps of a given
  size, a repeated fact with its reason, a toast's wording and position. Each finding is delivered with its stop
  (page, state, condition), a screenshot, a diff against the base and the rule, for the owner to accept or not. A
  screen the owner called ugly, cluttered or hard to find is not done because its controls work: it closes on the
  owner's acceptance.
- **Product judgement stays the owner's.** Whether an entry is easy to find at first sight is checked only at the
  windows its record names. One the owner decided ("Test this model ›" in view with a row chosen at 1850 × 960 and
  1550 × 830, the owner's D1 of 2026-11-24) blocks delivery there when it fails, until the owner revises it. One the
  owner has not decided (Test's Start, job state and Cancel at the owner's window, UI_LEDGER OPS-C10, from an internal
  review; `_PKG_JS`'s and `_BOX_JS`'s first views, the PLAN's O9) keeps the class its test has today and is raised
  for the owner to keep or drop, a failure of it delivered with its screenshot. Under the stress conditions only the
  relations apply.

**Standard test conditions** (LR-D6) are conditions to test under, never sizes a panel must have: page zoom from 100
% to 200 % of the owner's window and of the floor, with the common steps between (110, 125, 150, 175 %); 320 CSS px
wide, the reflow (1280 × 720 at 400 %: 320 × 180); 200 % text enlargement, a pass of its own; the full 1.4.12
spacing set (letters +0.04em alone is only an extra stress); Chinese stand-ins and long names; Chromium and Firefox.
They are applied one at a time against a baseline, with the few crossings a known defect needs (the PLAN's §5.1). A
delivery names the conditions it ran and those it did not.

**Verified independently** (LR-E2): a check may share the components' marks and basic measuring primitives (line
boxes, a box's own scroller), but every gate verdict comes from the browser itself: hit tests
(`document.elementsFromPoint`), real Tab and focus, real scrolling by wheel and keys, real clicks. A product's own
verdict or flag (`fadeAt`, `cutOf`, `data-shep-more-edge`, a fold mark) is never the evidence that something is
visible, reachable or scrolled; otherwise a product that is wrong and its test are wrong together.

The layout, scrolling, type, border and focus rows are measured on every page at the representative sizes by one
shared check, which a layout, token or navigation change runs rather than a script of its own:
`tests/unit/test_webui_shell.py::test_every_page_at_every_size_passes_the_ui_measurement_check` (`walk_ui` and
`ui_problems` in `tests/fixtures/browser.py`; its screenshots in the test's temporary `ui-walk*/shots`). The layout
rules (`layout_problems`) are measured in the same walk and, with the **first-use and empty-folder walks**
(`walk_state("first_use" | "empty", …)`, `layout_stops`), on every page at `LAYOUT_SIZES` (1850 × 960, 1550 × 830,
1366 × 768, 1280 × 720, 2560 × 1440, 1280 × 640 under the floor, 1100 × 1050 a landscape window that stacks and
1050 × 1100 the same window turned, 1080 × 1920, 1440 × 2560 and 1850 × 960 again) in all three states, first use,
empty and configured, and configured as a read-only viewer (`test_every_page_of_every_state_has_no_layout_finding`);
a page's change runs them on its own pages at first use and configured. **Gate rules**, held at zero: narrow-box,
overlap, clipped, empty-region, help-on-page, pointer-words, dimmed-words, tab-groups' order and content, in-view,
scroll-cue, disabled-reason (adjacency by data, §2), token-break, sep-end, chain-break (units read from the
renderer's markup, not inferred from " · "), the sideways rule restated by §2, floor (side by side), and settle (a
stop is measured once three frames in a row are the same, read at every frame, and one that never holds still is a
finding). **Proposed gate rules** (open, above): edge-heading, notice-repeat, reason-repeat, and LR1's rule for a
line led by closing punctuation. **Visual-review rules**, reported: beside, orphan, centred, split-group, edge,
wrap-end, row-top, row-control-top, row-height, tabs on one line, and `repeat_problems`' repeats with their
reasons. *Until LR1 splits the walk, the code still holds every rule at zero: a visual-review finding on a usable
layout is delivered with its screenshot and raised for the owner, never met by bending the page or by a test special
case.* The same walk counts each fingerprint drawn in a screen's visible text (`repeat_problems`), and walks
PLAN_TEST_RESULTS §6's other sizes with Diagnosis' largest Top-K answered on long disease names, and every page as a
read-only viewer (`acceptance_walk`). axe-core is not installed here: those rows' accessibility checks are the walk's
own measurements until it is. Firefox is not installed here either: a delivery says so, and the Firefox stops run where
Playwright's Firefox is (the PLAN, LR1).

## 13. Decided

- **Decided (2026-10-25):** the 14 px floor stays; the PREPARE / EVALUATE group labels are set apart by position,
  spacing and weight, not a smaller size.
- **Decided (2026-10-25):** governed texts (the caveats, the D3 label, the §4.9 note, R10) may change their
  presentation within fixed semantics without a line-by-line sign-off: R10 keeps each cell's state, k/n, units, cases
  and unverifiable reasons, and an unverifiable cell never reads 0, — or "no overlap"; Mode C never implies an online
  total; the key warnings (ordering by test score uses up the cohort's independence) stay visible where the choice is
  made; denominators, thresholds and the ordering and registration policy do not change. A change to the semantics is
  the owner's. *(2026-11-12: ordering by test score retired in K8-6d and Mode C's measurement in K8-6a and K8-6b, so
  no page offers that choice; kept Mode C records are still read and shown by the shared readers.)*
- **Decided (2026-11-21, supersedes the first 2026-10-25 line's group labels):** the PREPARE / EVALUATE captions above
  the research tabs are retired; the stage is a plain-text hint at the right of the tab row (§3). The owner and the
  external reviewer found the captions read as a second tab tier and the hovered tab's underline as a second selection.
- **Decided (2026-11-22, the owner):** the research tabs are grouped "Datasets │ Training Fine-tune │ Test
  Models" with decorative separators drawn only while the tabs sit on one line (§3); the Stage hint is unchanged.
  First use is said once per screen by the one notice, its GUI path as the link (§9); text follows the measure,
  the spacing tokens and the message shape (§2).
- **Decided (2026-11-24, the owner, after the L7 package):** the arrangement is chosen by width (§1.1); a lock's
  whole reason is said once, with a short phrase beside each control it dims (§9); not set up, not read yet, could
  not be read and lock not usable never share one state or one vague word (§6); a help bubble is judged by covering no
  control, readability and a reachable full reference, its two lines a reminder (§7); a region that must scroll has a
  recognisable cue, never a lone title at its edge or a fade over blank space (§2); a path's source keeps a line of
  its own; Firefox and Gradio are not patched for a single word's wrap. A screen that scrolls is judged by three
  questions: can the reader see the next step, find all of the content and see the focus.
- **Decided (2026-11-21):** Models › By family is a node-link family view drawn as DOM, with no graph library, because
  DOM nodes give this view real buttons, keyboard focus and a hierarchy that assistive technology reads, with no new
  dependency: a choice for this view, not a rule against a graph library later. The view data stays runs
  plus edges keyed by the exact parent file, so a layout engine could place the same nodes if lineage ever has several
  parents. Its orientation follows the measured room (left to right when it fits, else top to bottom), decided only when
  the graph's content, the region's width or the fonts change, never by a hover, a fold or a selection. A body pick
  never scrolls or re-orients the graph; the room of a line gone above it is kept until the pointer and focus leave,
  then given back as scroll as far as the region has scrolled.
  Details' "Saved files" offers only the files the list draws. No run panel and nothing sticky: a panel under a tall
  graph is out of view after a click. A graph wider than its region pans inside the region, never the page, on §2's
  sideways terms; at a narrow width it takes its top-to-bottom orientation first.
- **Decided (2026-11-25, the owner, revising D9 the same day):** a choice that changes only the viewer's own page is a
  **display preference**, kept in that browser (⚙ Settings › Display, `components/display.py`: `localStorage`, every
  access wrapped, a missing, unreadable or unknown value the default), with no Apply, no server setting and no
  operator lock, so a read-only viewer may change it too. It is read in the head before anything is painted (a mark
  on the root element that the style sheets and the page's scripts read), so no frame shows another state, and a
  change applies at once to the open page unless its reader acted on that control there. The first one: stacked,
  Training's Parameters start Shown (the default, the page scrolling), Folded, or Automatic (the fold by the room,
  the run view kept invisible in its place until the fold has decided, a few seconds at most, so it never jumps);
  the reader's own Hide or Show wins for the page session. Side by side nothing changes.
- **Decided (2026-12-07, the owner with Codex, on the author's layout-robustness report and root-cause audit):**
  LR-D1 to LR-D7 and the engineering constraints LR-E1 to LR-E4, written into §1, §2, §6, §9, §10, §11 and §12 above
  and superseding the rules they replace (each superseded rule is listed in the PLAN's §3). **LR-T** (§9a), the toast
  classification, was written by the author for the owner's request of the same day and goes to Codex's review with
  this change. The decisions in full and the programme that builds them (LR1 to LR4):
  `docs/working/layout-robustness/PLAN.md`.
