---
name: webui-design
description: Design rules and the review workflow for the SHEPHERD-Advanced Gradio WebUI. Use whenever adding, changing or reviewing a WebUI screen, label, select, table, help text, status indicator or chart layout (src/webui/**), and before delivering any UI change for review.
---

# WebUI design rules

**LR-S2 is in force** (2026-12-08, the owner's second supplement agreed with Codex, PLAN §2); where a line below differs,
LR-S2 wins.

The rules every WebUI change follows, the author's and the reviewer's alike. They come from the owner's
requirements (BACKLOG 27), the GB10 WebUI acceptance and recheck (2026-10-24/25), and a research pass over design
systems, Gradio, ML tools, clinical decision-support guidance and agent review workflows
(`docs/working/WEBUI_UX_REVIEW_2026-10-25.md`; sources in `references/sources.md`), the layout-robustness
decisions of 2026-12-07 (the owner with Codex: LR-D1 to LR-D7, the engineering constraints LR-E1 to LR-E4 and the
owner's toast request LR-T) and the owner's supplement of the same day, agreed with Codex after its review of LR0
(LR-S: how toasts and the page share messages, unexpected errors and internal paths, and the answers to the open
points O1 to O12); `docs/working/layout-robustness/PLAN.md` §2 has them in full and says which step builds each in
code. When a screen cannot meet a rule, say why in the delivery.
The design brief and the text brief are `references/design-brief.md` and `references/text-brief.md`; this skill wins.

**How this skill applies.** `AGENTS.md`'s rules on the scale of a fix and when verification stops come first. The
skill says how to do the UI work a task asks for; it never widens a task's scope, and a finding outside the task is
recorded for later, not fixed in passing. A task neither adds nor drops a gate: the one gate list and the one
visual-review list are §12's (LR-D4, LR-S). Its numbers are guidance, except the owner's text floor (14 px at the
browser's default font size, 0.875rem, §2), the WCAG values (4.5:1 text, 3:1 non-text, 2.5.8's 24 × 24 px target
size with its exceptions, §10) and §12's standard test conditions, which are conditions to test under, never a size
a panel must have (LR-D6). A count of words, characters, lines or separators, a help budget and a chart's plot height
are copy or visual review, never a gate, and no text is cut and no fact dropped to meet one (LR-S O1, O2).
**The skill records each rule; a shared component enforces it** (LR-E4): a page uses that component, and once the
component holds the rule the page's special case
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
   sideways and nothing is compressed to fit. **No minimum size makes the page larger than its window** (LR-S O3,
   O5): a window under a floor is drawn at its own size. A short side-by-side window keeps one vertical layer per
   area: the frame still never scrolls, and secondary content may fold or an area's actions scroll with its content
   (§2 "When room runs out"); a page that scrolls around areas that scroll inside it, two vertical layers in one
   place, is never drawn. **The stacked arrangement reflows down to 320 CSS px wide** (LR-D6, WCAG 1.4.10: a 1280 px
   window at 400 %; on every page, through the pilots and the rollout, LR-S O3): the page is its one vertical
   scroller (its areas flow one under another and no area's region scrolls inside, `style.py`'s stacked rules), so a
   320 × 180 window has one layer; one column, more vertical scrolling and less density are fine; nothing overlaps,
   covers or is cut; the page never scrolls sideways (only §2's sideways content scrolls, in its own frame); and at
   that size nothing sticky or fixed takes most of the window. A reflow, in either arrangement, never changes input,
   a selection or a job's state, and never loses focus. *(The shell's part is built, LR2g: the frame is the
   window's own size at every window, stacked down to 320 CSS px and side by side under `FLOOR_HEIGHT` (720 px) too,
   and the shell holds no draw floor (`STACK_FLOOR_WIDTH`, 864 px, OWN-SW5, is gone). Each page drops what remains of
   its own floor as it moves, LR3 and LR4: until then a minimum its own style sheet sets (a cell kept on one line, a
   table's columns) is drawn as it sets it, and where that is wider than the window the document scrolls sideways
   around that page alone: stacked, neither the frame nor a shared panel hides what runs past the window (the review
   of lane G, LR2G-CUT-1, 2026-12-08); a box of the page's own that hides its overflow is the page's. Compare's box still scrolls inside, stacked too, until LR3b.)*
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
   Rarely changed fields may fold behind a Details in the drawer, one level deep (LR-S O6), while the main and common
   fields stay easy to find, an important setting that was changed or that affects this operation can be told from
   the summary, a validation failure leads the reader to its field even when it is folded, and no Details is nested
   inside it.

## 2. Layout, hierarchy and spacing

- **Three text sizes, two weights, following the reader's text size** (LR-S O4). At the browser's default font size
  (16 px): region title 20 px (1.25rem), body and values 15 px (0.9375rem), keys and meta 14 px (0.875rem, the floor:
  no text smaller than that relative to the reader's setting); weights 400 and 600. The shared font-size tokens and
  the controls that inherit them carry the relative unit, never a page of its own; borders, gaps and other sizes are
  not converted mechanically. At the default size the hierarchy is today's; at a larger setting the layout reflows
  and no text is shrunk to offset it; there is no second font-size preference or setting path. The tokens are
  `style.py`'s `--shep-title-size`, `--shep-body-size`, `--shep-key-size` and `--shep-label-size`, in rem, and Gradio's
  theme text sizes (`app.TEXT_SIZE`) are the same three; every style sheet's `font-size` is one of them (or `inherit`),
  nothing sets the root's size, and text drawn on a canvas (the charts' axes) takes the key size from its own box.
  Only a close glyph (×) drawn in a px hit box stays px (`test_webui_type_scale.KEPT_PX`). *Sizes tied to text but
  still in px (the header's row and tab heights, a field row's measures, a fixed-height button) do not grow with it
  yet: the PLAN's LR2h entry lists what breaks at 32 px and the step that owns each.* At most two large elements per page,
  the primary one largest. Squint test: blur a screenshot 5–10 px; the main region (results, charts, table) must
  still dominate.
- **One spacing scale** (2/4/8/12/16/24/32 px): 8 px or less inside a group, 16–24 px between groups; a heading sits
  closer to its content than to the group above. One container level per region: no bordered box inside a box. A
  form may be drawn dense (`.shep-form-dense`) by that shared rule only (LR-S O7): its density comes from tighter
  spacing, never from smaller text, a control too small to hit or covered content, and a change of layout mode never
  shrinks text silently.
- **One vertical scroll region per area** (LR-D3). Header and status rows are in flow, the content row takes
  `minmax(0, 1fr)` and is what scrolls. A list and its detail are two areas and may each scroll; two vertical regions
  never nest, and the reader can always tell which one scrolls (its cue). Necessary local scrolling of a native
  input, text area or options list is not by itself a nested region or a violation (LR-S O5). Nothing sticky or
  fixed may cover a chart's plot or axes, a table row or a focused control; a toast floats over the page on purpose
  and may cover them, but never hides the focused control entirely (§9a, the owner's toast rule of 2026-12-09); a
  status line is a row of its own (the run view: header, charts, resources).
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
    the shared pass keeps in view as the table is read down: moved down inside its own frame to its region's top,
    over the rows read under it, as a sticky header would be (`shell` `heads`; checkpoint A's answers, 2026-12-09:
    Compare keeps each column's identity, not only every value within reach). Stacked, every table takes this
    form (`style.py`'s stacked rules). Side by side, where its
    column headers must stay in view as it is read down, the frame is instead its area's one vertical region:
    nothing else in that area scrolls, what heads the table sits in the area's header row, and its header is sticky
    in the frame.

  A page keeps no frame, cue, observer or height cap of its own. *(Built in LR2d: the layout pass reads each frame's
  table against its width and marks its form, `data-shep-tbl` (`shell.py` `tables`, `style.py`); a sideways frame
  holding no focus stop of its own is one; its identity column is pinned only under the terms above; the header's
  room is the pass's on every frame. LR3b moves Results and Compare onto the forms; until then Compare's box is
  height-capped inside the detail's region (`models_page.py:2557, 2628`), read by the pass as the region form, with
  a cue and observers of its own (`results_segment.py:1435-1476`) beside the shared cue, and Results keeps its page's
  shade (`models_page.py:2499-2502`) under the shared cue.)* *(2026-12-09, LR4p1, S5: a region that scrolls
  with no plain focus stop of its own is one too, named by its region (`shell.py` `regionStop`), so the keyboard
  reaches what it holds; a page adds no `tabindex` of its own.)*
- **A region that scrolls ends in a cue over words** (R-CUE, the owner's D4 of 2026-11-24; `shell.py` `fadeAt()`,
  `recut`): its fade, at most about one and a half of the region's lines, is drawn only where it draws the last text
  or value line out (the edge cuts the line, or the line's foot lies in the fade's lower half), a line shown by half
  its height or more above the edge (`shows`: never a sliver of a line's tops in the fade's faintest part); anywhere
  else, the edge in a gap, the region draws the one shared edge cue (a hairline and an inset shadow,
  `data-shep-more-edge`), never a fade over blank space, and a field's box or a control's that starts in that gap goes
  under the edge whole, so its ground never hides the cue. A text or value line the edge would cut without showing
  goes under the edge whole too, as a box does, so no sliver of a line is drawn under either cue (BACKLOG 101; the
  shared cut since LR2d), and so does a control whose tied words (its state or reason line, tied by
  `aria-describedby` or `data-for`, right under it) the edge would leave under it: the two are seen together, or
  neither. Words kept for a screen reader are no line. **A title may stand alone at the edge** (checkpoint A's
  question 10, the owner's (b) of 2026-12-09, withdrawing D4 for titles): a region runs to its foot and its cue says
  more lies below; no room is given up so that a title shows whole with what it heads. A heading may stand under the
  fade; a field's label, which the fade never covers, stands over the edge cue, its box drawing no ground across the
  edge so the cue shows through (`style.py`). The cuts above, of what the cue may not cover or cut, are the region's
  top state only (H01, the owner's direction of 2026-11-28): scrolled down by any means, the region takes the room
  back in the same pass (taller by its cut, the block under it unmoved), content passing its edge with the fade or
  the edge cue; back at its top the cut is measured again from what it holds now, read as at its top (a scrollTop
  of 1 px sets the same cut as 0, once). **No row is reserved for the cue** (LR-S2 §3, the owner's second
  supplement of 2026-12-08, retiring H01's chevron and the band that held it; LR2j): the cue is the region's own
  fade or edge cue, drawn inside its box, and nothing of it lies outside the region; the room a cut gives up is the
  cut rule's alone (a line, a title, a box or a control with its words kept whole), never widened for a mark, and
  holds nothing; no field is squeezed to fit a cue. The cue follows the real state: drawn while more lies below,
  gone at the bottom and when nothing overflows, and laid out again when the content changes (a toggle, new
  content, a resize, the text size). It covers no text in use, no control and no focus: at a region's top state no
  fade is drawn where it would reach a control or a field's own words (its label, its note, the words tied to a
  control), the cue there being the edge cue, drawn under the content, and a control or a line of a field's own
  words the edge cuts going under it whole (`shell.py` `covered`, `cutOf`; LR2j's review); scrolled, content passes
  the edge under the fade, and the room every region keeps under what it brings into view (`--shep-caret-room`, in
  the body size) is more than the fade's reach, so a control the focus brings into view is never under it. The room
  a cut gives up is blank at the top state and given back on scroll. Where a clearer cue is needed, the owner judges from real screens: the region's own scrollbar (never hidden by the shared style; systems may hide it at rest, so its being
  set proves nothing) and, only if asked, an arrow along the existing edge that covers no text, control or focus
  ring (aria-hidden and not focusable, or, if it can be pressed, named and operable by the keyboard). None is
  built yet. Tests check these relations (content reachable by wheel, keys and Tab; the cue present or gone with
  the state; nothing in use covered), never a symbol.
- **A message never shares a row with fields or buttons.** Beside a dimmed control stands only its reason's short
  phrase or one line in the page's words (R-WHY, §9: "Needs a workspaces folder", "Choose a dataset to start."), and
  only while one line holds the control's group and the words; otherwise the words go whole to a line of their own
  under the group, start-aligned, by the browser's own wrap first. The words are the last item of the control's own
  wrapping row (`shep-beside`, in a foot, a bar, a group or any row), right after the control they explain, never with
  another control between; two controls with words each are two such pairs in reading order (LR2c). Anything longer
  is the full-width note under its group (`.shep-bar-note`), from the group's left edge, at the measure. Words and
  their control are tied by data, not by a position: the control's `aria-describedby` (or the words' `data-for`)
  names them, they come next in reading order, and they are in view with it. A phrase wraps at its spaces only when
  its own line cannot hold it; it is never cut and never right-aligned.
- **Side-by-side groups share their first lines and their first controls' tops** (R-ALIGN, the owner's A of
  2026-11-24): a note one field alone has (its `info=`) follows its control, never between its label and its control,
  and a title with a note keeps a plain label's room; bottoms may be ragged, with no spacer, `min-height` or stretched
  box to even them.
- **Bars wrap groups whole.** A bar (`.shep-bar`) is a wrapping row of groups (`.shep-grp`, `-grow`, `-end`); a
  group moves to the next line whole, and a text box keeps its floor (`--shep-input-floor`): its group wraps
  first, never a squeezed box. A group wider than a whole line stacks inside itself, in reading order, the primary
  action first and one action a line; "a phrase under its actions" and "a group stacked inside itself" are declared
  group forms, never an overflow: the browser wraps the group's items first, and the shared pass marks a group whose
  controls it wrapped so (`data-shep-narrow`, as it marks a choice group) for the stacked form: one item a line, a
  field with its buttons on one line where they fit, its label above them (LR2c); its words (`shep-beside`, its last
  item) going under its actions are the first form, never a stack (LR4, 2026-12-09: a read-only row's Check and Save
  stood one a line at 320 CSS px, their phrase two lines under Check). Neither a group nor a button is `nowrap`. Choice
  groups are whole too: one line, or one option per line when a whole line cannot hold them (the layout pass's
  mark), never one option alone. In a row of fields a choice group takes its one-line width; in a column it keeps the
  column's width, on its edge. A segmented control whose labels must stay whole (`style.SEG_WHOLE`) is a choice group
  too: one row, or one label a line.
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
- **Charts are never squeezed.** Each plot's labels, data and controls stay readable and reachable, judged by the
  chart's container, never the window (§12's gate: covered or clipped, data reachable); where the plots cannot all
  keep their room, the chart region scrolls. The plot's height is guidance, never a gate (LR-S O2): `PLOT_MIN_HEIGHT`,
  170 px of plot area, about 200 px at the owner's window, where the four plots measure 198 px each, the shared epoch
  axis labelled once under them. The arrangement is the default, and its check is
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

At every step: the consequence and next step of a warning about the current operation stay visible; the primary action
and the line that says what it will do are seen together when either is brought into view; folded facts stay one
activation away; and a change driven by room never suddenly folds what the reader is reading or operating (what holds
focus, the pointer or an edit), never changes input or a selection and never loses focus (a reflow may move the focused
control, never take focus away). **The browser lays out first** (LR-E3): wrap and reflow come from CSS (flex-wrap,
intrinsic sizes, grid `minmax`, container queries); the shared layout pass (FIT, FOLD, the cut) measures only what CSS
cannot express, never text glyph by glyph and never by moving things back and forth in a loop, and no page has a
measuring script of its own. *(LR2c built the shared rules: words in any row, a group's stacked mark, no `nowrap`
group, button or phrase; LR3 and LR4 remove the page placement mechanisms that remain as their pages move, Data
locations' measuring script among them; the PLAN's R5 lists them.)*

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
  | A long name, identifier or path | Wraps at its own separators (`/ . _ -`, with `<wbr>`), never after a hyphen, as a last resort anywhere inside its box rather than overflow; never cut, and never kept on one line by squeezing a neighbour; an identifier, or a hyphenated name among words, is one unit that moves whole where a line holds it | `renderers.token_html` (`_pieces`); `ident_html` and `whole_words` (one unit round the pieces) |
  | A short name or fingerprint in a list, option or chip | May keep its short form (a middle cut that keeps the part that tells it apart, such as a date tail); the full value can be seen by keyboard and copied, and options stay distinguishable; a `title` alone is not enough (§6) | `fit_option`, `middle_cut` |
  | Prose and labels | Wraps naturally at the measure; a sentence is never `nowrap` | the shared text classes |

  A unit closes with the punctuation that follows it, up to the next space, so no line starts with `,` `.` `:` `;`
  or `)` (BACKLOG 99): `_BOUND`'s units in their own pattern, a unit given by its role (a package's name, a GUI
  place: `renderers.Unit`) through `closed_html` with the text after it; no caller closes a unit by an argument of its
  own. Layout never changes an identifier's or a value's characters, so what is copied is the value
  itself: a break inside one is `<wbr>` or CSS only, never U+200B, U+2011, a soft hyphen or any other inserted
  character. Compare follows these same rules; no view has a break system of its own. `text-wrap: balance` and `pretty` are progressive enhancement: no unit depends on them.
  *(LR2a, 2026-12-07: the renderers close every unit with its punctuation, a date parts from its time only, and an
  identifier wraps instead of ending in an ellipsis. The Models and Compare page copies, `_run_unit_html`, the
  tree's `nowrap` facts and Compare's `_TOKEN_BREAKS`, go in LR3b.)*
- **Message shape** (reasons, refusals, notices, warnings, empty states, toasts), in this order: what happened or is
  true and what it means for the reader, one short lead (about 20 words, copy review); then what the reader can do or
  who can act, as a sentence or one link; then the technical layer (why and how, codes, versions, paths the reader may
  see, an expected problem's own safe words) as term rows under `Details ›`, which closes the lead's last line where
  the line has room and opens its rows under it, on the words' edge (R-DETAILS, `renderers.notice_block`);
  environment variables, lock files, guide sections and codes only there or in Ref. An unexpected exception's raw
  text is in no layer: it goes to the service log (§9b). Every producer returns these parts (a handler refusal, a
  footer issue, a listing or registry problem, a notice, a toast) and one renderer draws them; no message is cut
  mid-sentence by a character count.
  *(LR2b, 2026-12-07: D8's refusal comes in parts (`OperatorAccess.refusal_parts`, drawn by
  `operator_access.refusal_html` on Training, Fine-tune and Diagnosis), so does the workspaces listing's problem
  (`workspaces.listing_notice`); the 15 per-call character cuts (`renderers.short_reason`) are retired, a reason leading
  with its first sentence whole (`renderers.first_sentence`) or read whole. The other pages still draw the joined
  `OperatorAccess.refusal` and move with their pages, LR3 and LR4; the PLAN's R17 lists them.)* No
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
  drawn only while the tabs sit on one line (the layout pass marks a row it wrapped, `shell` `tabLines`, and its
  separators are not drawn, the gaps kept, so the row wraps where a group starts; a line led by a group's first tab
  is drawn on the row's edge, its tabs moved back by the gap with a transform that changes no layout; since the
  integration of LR2 and its recheck, 2026-12-08); no tab moves in the reading order and the tab order is
  unchanged.
- **One row while it holds them.** Tabs, the header's items and a bar's facts sit on one row while it holds them and
  otherwise wrap whole (`overflow_behavior="wrap"`); one row is a visual-review preference (§12), never kept by
  squeezing. That holds at normal widths, the owner's windows among them, where the tabs stay direct to click.
- **The same navigation, compact when the header has no room for it** (LR-S2 §2, 2026-12-08; LR2i): where the
  brand, the area switch and Settings no longer fit one line, the research tabs with their groups' gaps no longer
  fit theirs, or in a short window (`style.SHORT`) row 1 would need D10's second line with the chips in their whole
  words, the shell presents the same two `gr.Tabs` compactly, decided from the full form's own widths as drawn,
  never a ratio of the window. In a short window a long GPU holder's or a stopping job's chip thus turns the header
  compact, the job's state in view in its short words and its whole words a click away (checkpoint A's question 12,
  the owner's (b) of 2026-12-09); in a taller window the chips' whole words never decide it, and where only they
  overflow the full form takes D10's second line. One control (a disclosure button, `aria-expanded`) names the area and the page shown, the stage beside it
  as plain text, and opens a list of every area and page in the flow under the header (it covers nothing): the
  research pages in their groups (`shell.TAB_GROUPS`) under the stage words, the research area and the stages
  labels, never items; the full descriptions and Settings fold into it (`shell.COMPACT_NAV`). An item works the
  same tab buttons a click would (no second navigation, page state, event or request; a pick sends exactly what the
  same tab clicks send for its path, and of two choices the last wins), is disabled exactly while its tab is, and the
  page shown carries `aria-current`; opening the list brings that item into view, and Esc closes it and gives the
  focus back to the control, in view. The open list is a page change in the flow; closing it without going to
  another page puts the document's and every region's scroll back where they stood, and it touches no input
  (question 13, the owner's (a)). The chips keep their mark and their short words (`chips.Chip`'s `short`),
  their whole words for a screen reader and their ⓘ one click away; a refusal's reason stays beside its control
  on the page, never only in the list. A switch between the forms keeps the page, input and selections and moves a
  focus the hidden form held to the form drawn. No separator starts or ends a line in either form; the wide form
  keeps the groups.
- **The research stage is a hint, not a tier of labels.** The research page tabs sit in one row with no group captions
  above them; the stage of the page shown is plain text at the right of that row ("Stage: Prepare", "Stage: Evaluate"),
  from the one mapping `shell.STAGES`. It is no control: no tab box, hover, underline, pointer, focus stop, role or live
  region. It follows the page shown however it was opened, never a running job, and none shows off the research pages.
  When the row has no room it takes a right-aligned line of its own; nothing is shrunk to fit. In the compact
  navigation (above) the same words stand beside its control.
- **Labels are text, not chips.** Field labels are plain 14 px/600 text; a tinted pill reads as a tag or a button.
  Static headings get no background.
- **A lock means "refused".** A gated button shows no lock while the operator may use it; when D8 refuses, the button
  is dimmed, shows the lock and has R-WHY's phrase "Operator controls only" beside it (§9), which opens the D8 chip's
  answer for this request.

## 4. Choosing the form

| Content | Form | Example |
|---|---|---|
| One thing, several attributes | Key-value summary list (`dl`: key column 8–12em, value, optional Copy; a list narrower than `style.KV_STACK_BELOW`, 22em of its own text, draws each key above its value, by a container query of its own) | Run details, the chosen checkpoint, a model's identity |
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

The counts in this section and in §7 and §8 (words, characters, sentences, separators, the help budget) are copy
review (LR-S O1): reported with the text, never failing a delivery by being over, and never met by cutting text or
dropping a fact. What gates is §12's: escaping, options that can be told apart, information complete, and identifiers
and values kept as they are.

- **Front-load.** The first two words (about 11 characters) carry the meaning of a label, option, row or help lead.
- Sentence case and full words ("Learning rate", "Graph layer type"); internal codes (Mode C, D3, R10, SHEPHERD_*)
  only beside a plain label, or in a trailing "Ref:" line.
- Sentences of about 20 words (25 at most), paragraphs of up to 3 sentences (copy review).
- **No dot-joined chains.** Aim at one " · " (`renderers.SEP`, never a literal) in a label, option or row (copy
  review); facts that need more go into a key-value list.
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
  runtime footer draws its issues this way, versions under its Details and no exception's raw text anywhere (§9b).
  *(LR2e, 2026-12-07: the probe gives each issue in parts, `version_checker.Issue` (what it does: slower,
  unavailable; whether it limits the reader; lead, step, rows), its exception written to the service log with its
  traceback; `app._runtime_footer` keeps each limiting issue's line, merges the rest into one summary naming them ("Also:
  slower PyG kernels, the CPU vector index unavailable."), and one "Details ›" holds each issue's row and the versions.)*
- **A header chip that names no holder has four states, never one** (R-STATE, the owner's "unread" of 2026-11-24;
  `chips.py`): not set up (a missing setting, "GPU jobs: not set up": grey ○), not read yet (before the first read,
  "… not read yet": grey, no mark), could not be read (cannot be verified: grey ○) and lock not usable (it refuses
  every managed job: red ✕). Each is its own kind, `data-state`, class and words; a page reads them by kind
  (`chips.LOCK_UNUSABLE`), never by their words.

## 7. Help bubbles (ⓘ)

- A bubble is a **toggletip**: click, Enter or Space opens and pins it; Esc and an outside click close it; hover and
  focus preview it (hover after a short delay). Pinned, it is a dialog; a hover preview is a tooltip.
- **Budget (copy review, LR-S O1):** a lead of about 90 characters that answers the question (aim at 78: two lines
  of a 320 px bubble); then none or 2–4 items or term rows of one form, each 76 characters at most; about 60–80
  words in all; Ref last. `help.budget_problems(text, help.TEXT_BUDGET)` names what a text runs over, as a report
  with the text; being over never fails a delivery, and no fact is cut or dropped to fit. Words kept verbatim from
  their source are exempt: a lead that is its field's `FieldSpec.description` (API wording) and a governed note.
  *(Until LR1a, `test_webui_help.py` still fails a registered text over the budget.)*
- **A bubble is judged by four things** (R-HELP, the owner's C9 of 2026-11-24): it covers no control, it reads at
  4.5:1, every trimmed fact stays reachable (Details or the Ref line), and its facts are complete: up to four items
  when needed, different facts never merged to reach three, never padded to two. The two-line count in the 320 px
  bubble and the budget above are copy review, not gates (fonts and zoom change the one, LR-S O1 settles the other).
  In a setup topic the GUI path and the desktop start come before environment variables and SSH.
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

- Options are unique and can be told apart, the distinguishing token first (a gate, §12); about 40 characters or
  fewer with at most one separator (copy review). Over about 15 options: filterable; under 5: a radio or segmented
  control.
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
activation away). Refusals stay visible inline next to what they disable. No refusal, reason, state or must-know
fact auto-dismisses or lives only in a toast (§9a); the only timed messages are Success and Info toasts, whose result
the page shows too.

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
(`need_words`: "Choose a dataset to start.", "Load a model first."). It follows the controls it explains, grouped
with them, even where the cause's own notice is drawn in the same bar: a notice elsewhere in the bar is not next to
the controls it would name (checkpoint A's question 1, the owner's (b) of 2026-12-09; D6's same-bar notice and
`notice_block(describes=…)` are retired), and a cause shared by several controls is said once, after them, naming
each. The control's `aria-describedby` names its phrase or line. Two causes are never one phrase, and the words never say
"disabled", "see above", "see below" or "(see <place>)": the dimmed look says the control cannot be used.

## 9a. Toasts and the page's messages (LR-T; LR-S, the owner's supplement of 2026-12-07 agreed with Codex)

**A message is placed by what it does, never by its level** (the word "warning" decides nothing):

- **event feedback** says what just happened: a toast may carry it;
- **a lasting state** says what is still true (a missing setting, a chip's state, the runtime, a job running, failed
  or done, a caveat): it stays in the page where it applies, until its cause changes;
- **operation guidance** says why a control cannot act or what to change: it stays at the control (R-WHY, §9), and
  a form's validation failure at its field;
- **technical detail**, to read, diagnose or copy: it goes under the existing `Details ›` or to the log (§9b).

No message drawn today has to become a toast for this rule to be met.

**Three presentations:**

| Presentation | When |
|---|---|
| Toast only, with no lasting confirmation line | A low-risk act's short confirmation whose result the page already shows (a saved field shows the saved value) |
| Page only | A missing setting, a permission limit, limited acceleration, a form's validation failure, a refusal's reason, something pending |
| Toast and the page's state | A job finished or failed while the reader is on another page; an event that needs attention at once and also has a lasting result |

Must-know information never lives only in a toast. Not every success becomes a toast, and clear in-place feedback
that already exists may stay (Copy's "Copied").

**When both speak, they divide the content and never repeat it.** The toast says the event, its key impact and where
to look ("Training did not finish. Open Training to see why."); the page says the subject, its current state, the
cause, the next actions and the Details (on Training: the run stopped because its data could not be read, with the
job, what can be done and `Details ›`). A name or a state word may repeat so that the reader knows which job it is;
no blanket count of repeated strings decides. Both are drawn from the same existing job record or structured message
(`server_settings.Notice`): no notification store, no second job record, and no state inferred apart for the toast.

**How it shows:**

- Success and Info close after 10 s, the project's shared default (a project choice, neither an industry rule nor an
  accessibility guarantee), and the reader may close them sooner. Warning and Error never close by themselves; the
  reader may close them, and closing one clears no job record and does not mean the problem is solved. Gradio's
  timer closes a level's whole group, so the level sets the time, never the call (`duration=None` for Warning and
  Error, never `0`); a later Success or Info that joins an open group of its level closes with the first one, so it
  may show for less than 10 s (a measured limit, Gradio's timers not patched): what matters is in the page too.
- A toast announces an event only once it has happened: "request sent", "job started" and "job done" never stand for
  one another.
- **Where it sits, and what it may cover** (the owner's toast rule of 2026-12-09, after Codex's analysis; PLAN §7,
  checkpoint A answered). A toast floats above the page on purpose: it is conspicuous, carries time-sensitive news,
  and the reader reads it whole and closes it before going on, so covering background content (words, a heading, a
  panel, a table row, a chart, the header's chips) is no defect (Carbon: toasts "cover content on the screen so they
  should always be easily dismissed"; Atlassian: flags "overlay any content"; WCAG 2.2 regulates only the focused
  component). What stays: (1) one consistent place, under the header at the top right, never moved to dodge content;
  it steps aside only where the control holding the focus would be entirely hidden (WCAG 2.4.11, AA), onto the
  runtime footer's top, and comes back once that is no longer so; (2) Warning and Error stay until closed, Success
  and Info close after 10 s (above), what they say being in the page too; (3) a close button reached by keyboard, and
  a toast never takes the focus; (4) Error and Warning are announced at once (`role=alert`), Success and Info politely
  (`role=status`); (5) prominence by level: Error and Warning the strong treatment (a tinted ground and a bar of
  their colour), Success and Info quieter (Gradio's white box, their icon). *(Built in LR4s, 2026-12-09:
  `shell.py`'s `toasts()` and `toastRoles()`, `style.py`'s toast rule. Withdrawn: "never covers the control in use
  … or the header chips" (LR2b's step aside for the control last pressed or any part of the one in use under it); the
  focused control entirely hidden alone stays.)*
- One toast per change of a job's state: a poll, a refresh, a redraw or a return to the page never raises an old
  event again, and the first read of the job records that exist is no event, nor is the first read of any one job
  (a poll's list that widens to old records raises nothing). A stop asked for is Info ("stopped"), a job left behind
  with no stop asked (`interrupted`) a Warning, a failure an Error (`notify.EVENT_OF_STATE`).
- A toast never changes who may do what: a read-only viewer finds every state it needs in the page. Notifying never
  changes what counts as a job's success or failure.
- Its words are the message shape's first two layers, short (§2): the event and its effect, then where to look. The
  lead is in the text, because the toast's header shows only the level's word; every value is escaped and long
  identifiers are left out; no technical layer.

**Built from what exists.** Gradio's own toasts (`gr.Success`, `gr.Info`, `gr.Warning`, `gr.Error`, §11) go through
**one shared entry point** that owns the classification, the words, the safety (escaping, no exception text, §9b) and
the times; no page calls them itself. A toast for a job that changed while the reader was elsewhere comes from the
existing job state, with no second job poll or state judgement of its own. Gradio raises a toast only from a queued
event (§11). If that needs a queued notice check, its cost to the latency of clicks and job-state updates is measured
first; the existing `queue=False` polls are not all made queued; a toast never holds up a click, a form or a
job-state update; and Gradio's own timers are not patched. Where this cannot be done reliably inside those
mechanisms, the page's state stays right, the delivery names the concrete limit, and the other work goes on.
*(LR2b, 2026-12-07: `src/webui/components/notify.py`. A caller names what happened (`FINISHED`, `SAVED`, `STARTED`, `SENT`, `STOPPED`, `ENDED_EARLY`, `FAILED`) and `announce`
chooses the level, the words and the time; the Error level goes through Gradio's own message channel, the one
`gr.Warning` calls, so it comes with the event's own outputs. The jobs that change elsewhere: `away_notices` returns a
hidden job-marks box that a poll which already reads the job records writes (`job_marks`), and its one queued listener
runs only on the box's change; the click and job-state latency was measured with and without it on the dashboard
(PLAN §6). LR3a wires Training's job, LR4 the others; until then the one toast the app raises is the guard's Error
for an unexpected exception, §9b.)*

**Kept as they are:** Gradio's own "Connection Lost" (a lost connection is an emergency, WCAG 2.2.4), and Copy's
in-place "Copied" (a browser-only act raises no toast).

## 9b. Unexpected errors and internal paths (LR-S)

- **An unexpected exception never shows its raw text** to anyone, in a toast, the footer or Details; moving it into
  Details is not redaction. The exception goes to the service log (`logger.exception`); the reader gets a summary
  they understand and the next step as a toast plus the page's state (§9a). In a queued handler the shared entry
  point (§9a) raises an Error toast that says the event and where to look, and the page draws the state it knows at
  the action (where the outcome cannot be confirmed, that it is unconfirmed and how to check, below), so closing the
  toast loses nothing; a `queue=False` handler (every timer poll), which can raise no toast, draws it in the page
  only. `show_error` is off in `app.mount_options()`, so Gradio never shows an uncaught exception's text. *(LR2b,
  2026-12-07, and its review: `notify.guard_listeners`, run by `app.mount_dashboard`, wraps each listener's function
  once; an exception other than a `gr.Error` goes to `logger.exception`. **An act declares its line** with
  `shell.progress_on(line)` (the page contract's act's own line); there the event answers with every output as it was
  but that line, which draws the shared notice (`notify.unexpected_html`: "Unexpected error while processing." and how
  to check, `role=alert`), and a queued event adds an Error toast. The guard never guesses a line from a listener's
  outputs (it once took the header's chips for one). A listener with no declared line is answered as Gradio answers an
  error, in the safe words: an Error toast with the step from a queued event, Gradio's "Error" on its progress target
  where it names one, and nothing but the log from a `queue=False` listener with none, every timer poll among them.
  So each page declares its acts' and polls' lines as it moves (LR3, LR4; PLAN §6 counts them), and until then
  "closing the toast loses nothing" holds only where the line is declared. A failure in Gradio's own pre- or
  postprocessing shows nothing and is in the log only.)*
- **Reuse the mechanisms that exist:** `src/utils/path_redaction.redact_paths` (D7: no page shows a server path) and
  its WebUI wrappers (`workspaces.redact`, `redact_server`, `server_words`, `diagnosis_card.redacted`) for expected
  words that may name a path, such as a refusal or a listing problem; a handler's own `logger.exception` with a
  page-worded line (Models' `failed_html` names what was not applied, never the exception's text); the API's
  `general_exception_handler` ("Internal server error", the cause logged). *(The shared entry point is
  `notify.guard_listeners`, above; each handler's own catch stays where it says more, and never says the exception's
  text: Diagnosis' request and the diagnose route said it until the review of LR2b, the reload route's catch-alls,
  which Models' Load shows, until its recheck (NEW-2); a test over `src/webui` and `src/api` reads every broad
  `except Exception as e` for any use of `e` it does not allow (a logger's call, its type, `isinstance`, a raise, a
  named helper that reads only its type), and an API answer says `response_models.UNEXPECTED_IN_LOG`. A caller that
  keeps a refusal's words catches it by name, never by a built-in class such as `ValueError` that a fault raises
  too: the reload keeps the build's `BUILD_REFUSALS`.)*
- **Say only what is known.** An exception does not mean the operation was rolled back: "Nothing changed" is said only
  where the operation guarantees no change. Otherwise the page says the state it knows, and where the outcome cannot
  be confirmed it may say: "Unexpected error while processing. Check the job state or refresh the page to confirm the
  result." (the author's English rendering of the owner's words).
  Nothing retries by itself before the outcome is confirmed, and no message tells the reader to try again
  unconditionally.
- **Not a reason to hide what the reader may see:** the paths in Settings that the reader may view and set stay
  shown; this rule is about internal information that an exception carries by accident.
- **Expected failures keep their guidance:** a validation failure or a refusal keeps its specific, safe words and
  where to put it right; it is never turned into a generic error.
- **A refusal caused by a library's exception keeps our words, not the library's** (LR-S 三, decided 2026-12-07; not
  an open question): a file whose read is refused says what happened in plain words and names only the exception's
  kind as its Ref, "the file cannot be read as a checkpoint; Ref: UnpicklingError" (`checkpoint_paths.refusal_line`
  and `exception_line`: every list, Models' Load through the build's read, the training status, Fine-tune's and
  Continue's parent reads, a package's export and import; a graph tensor file the same way), never its message, which
  can carry a device, an address, markup or a path; the message
  goes to the service log where it is caught (`logger` with `exc_info`). Our own refusal classes keep their words
  (`CheckpointChanged`, `ReadOutside`, a model record's refusal), worded by the caller from their fields.

## 10. Accessibility

**WCAG 2.2 AA is the design target** (LR-D6), verified in stages. This round verifies the criteria the layout work
touches: 1.4.4 resize text (200 %, by the browser's default font size as well as by page zoom, §2), 1.4.10 reflow
(320 CSS px), 1.4.12 text spacing, 1.4.3 and 1.4.11 contrast, 1.4.1 use of colour, 2.4.7 and 2.4.11 focus visible and
not obscured, 2.5.8 target size, and 4.1.3 status messages for the notices and toasts it touches; the other AA criteria
are inventoried separately (the PLAN). 200 % text and 320 px reflow are different requirements: passing one never
stands for the other. No delivery says "AA conformant" until whole pages and flows are verified, Firefox's included.

The floor, today: text no smaller than 14 px at the browser's default size (0.875rem, §2); text contrast 4.5:1
(placeholders and `info=` included; never use a placeholder for information);
borders, focus rings, selected indicators and chart lines 3:1; every interactive element shows focus; targets at least
24 × 24 px by 2.5.8 with its exceptions: an undersized target passes when a 24 px circle centred on it meets no other
target or its circle (spacing), when another control on the page does the same thing and meets the size
(equivalent), when it sits in a sentence or a block of text (inline), or when it is
the browser's own; the ⓘ and Copy buttons are not inline and meet the size, and so does a dimmed control's phrase
(§2: it stands beside its control, not in a sentence; LR2c), a notice's next-step link and the "Details ›" that closes
its line (each a line of 1.5rem, never under 24 px: where one wraps to a line of its own it is in no sentence; LR4d,
T4); correct roles (tablist/tab,
listbox/option, dialog for a pinned bubble); a control and its hint in the same reading order as they are drawn; a
status message announced
without moving focus (`role=status`, `alert` only for an important error: every notice `renderers.notice_block` draws
carries `role="status"`, a handler's refusal of the reader's own act `role="alert"`, LR2b; so does a handler's own
notice, `training_console.notice_html`, until its page moves onto the shared one; a `status` region is announced
reliably only where it exists before its words arrive, so a notice slot hidden while empty becomes a persistent polite
region as its page moves, LR3a and LR4: PLAN §6, not verified); text survives the 1.4.12 overrides (line
height 1.5, paragraph spacing 2×, letters 0.12em, words 0.16em) with nothing clipped, covered or lost.

## 11. Gradio 6.30 notes

- `gr.Dropdown` options are plain text: no per-option description, no grouping, no two-line options. Use
  `(label, value)` tuples, cascade with `.change` (or `.select`, which carries the index), and put the chosen item's
  facts in `info=` (markdown; HTML escaped) or a summary list. The options list fades out for 200 ms on blur and
  reopens on focus: screenshots and tests wait for it to detach, and Print Screen catches it half-transparent. Gradio
  keeps the list (and `aria-expanded="true"`) after the real Tab has left the select: the shell draws the list only
  while the focus is in its select (G1, `style.SHELL_CSS`) and its box says collapsed while the focus is out
  (`shell.SELECT_EXPANDED_HEAD`, putting back what Gradio said when the focus returns; Gradio's own state unchanged).
- Gradio writes inline styles on blocks (e.g. `overflow: visible`): a scroll region needs `!important`.
- **Cascade layers** (LR-E1): `@layer` may be adopted only with one explicit order for Gradio's unlayered CSS, the
  shared rules and the page rules together, because unlayered rules beat every layer, inline styles beat normal rules,
  and `!important` reverses the order of layers; wrapping only the shared rules would let page rules win more often.
  It is proven step by step on the three pilots by behaviour under §12's conditions; the number of `!important`
  removed is never the measure. *(LR2f, 2026-12-08: tried on the pilots and not adopted, so every style sheet stays
  unlayered. Gradio's own sheets are unlayered links and won over the layered shared and page rules on most of each
  pilot's elements; put under ours by a script, the reversed `!important` order let shared rules beat the pages'
  overrides of them. The PLAN's LR2f has the evidence.)*
- **Toasts** (§9a): `gr.Info`, `gr.Warning`, `gr.Success` and `raise gr.Error` take `duration` (10 s by default) and
  reach only the session whose **queued** event raised them: a `queue=False` event (`/run/predict`) or a browser-only
  act raises none. They stack in one fixed `.toast-wrap` at the top right, one box per level, `role=status` (the error
  box too; the shell's head script sets Error and Warning to `role=alert`, §9a), focus never moved; the header shows only the level's word (`title=` is ignored); the text is sanitised
  HTML with `word-break: break-word`. A level's timer closes its whole group; only `duration=None` is untimed (`0`
  closes at once); a hidden tab's timers run on, throttled. `gr.mount_gradio_app` defaults `show_error=True`, which
  shows an uncaught exception's text, a server path included, to the session for 10 s (off in `app.mount_options()`
  since LR2b). With it off an uncaught exception shows no toast at all, only Gradio's own "Error" on the listener's
  progress target, and none where the listener has no progress target (`show_progress_on=[]`, every hidden listener
  on the dashboard). A raised `gr.Error` shows its message as an Error toast from a queued event only (a `queue=False`
  event shows none, its mark only), drops every output of its event and stops a `.success()` chain. Its browser client
  draws an `"error"` message of the queue's log channel as an Error toast with the event's outputs applied
  (`notify.ERROR_CHANNEL`). A hidden component's
  `.change` (`visible=False`) is dispatched from a `queue=False` answer that changed its value, a State's is not
  (`notify.away_notices` rests on the first).
- Theme variables reach Gradio's own pieces: `--block-title-background-fill` (label chips), `--input-border-color`,
  `--block-info-text-color`, `--input-placeholder-color`.
- `gr.Sidebar` is a fixed full-height overlay: not for page navigation. Keep page navigation in `gr.Tabs`
  (`overflow_behavior="wrap"`, Settings with `alignment="right"`); when the header has no room for them, the shell
  presents the same `gr.Tabs` compactly (§3, LR2i), never through `gr.Sidebar` or a second navigation. Gradio's own
  `overflow_behavior="menu"` was evaluated first (2026-12-08) and not used: one "More tabs" button per `gr.Tabs`
  (two for our two levels), no `aria-expanded`, Esc or group labels, and a selected tab in its menu is not named,
  only the button marked.
- A third-party `gradio_*` component is judged on its merits: it must work offline (no CDN, no Google Fonts), be
  pinned, be maintained and render safely (escape what it shows). Otherwise build the small widget as `gr.HTML` with
  `js_on_load`, event delegation on `element`, and every value escaped in Python.
- Target only `elem_id`, `elem_classes`, the documented `<elem_id>-button` tab ids and ARIA attributes; keep a tested
  inventory of any Gradio-internal class used (since the 2026-11-22 sweep: `fieldset.block` with its options'
  `.wrap`, `.wrap:has(> .wrap-inner)`, `.block.padded` and `--block-padding`, a panel's `.form` ground and
  gap, `.row` as a row of fields, a `gr.HTML`'s `.html-container` and the element inside it, empty while it
  says nothing; and `.toast-wrap`, placed by the shell, its toasts' `[data-testid="toast-body"]` and
  `[data-testid="toast-close"]`, `tests/unit/test_webui_notify.py`).
- Gradio's reset (`.gradio-container-<version> p, ol, ul { margin: 0; padding: 0 }`) is one class and an
  element: a rule that spaces a paragraph or a list needs two classes. If such overrides keep growing across milestones, record the decision
  between `gr.HTML` islands and a custom frontend on `gr.Server`.

## 12. Before delivering UI work

Choose the checks by the change's risk, run them once, and say in the delivery what was checked and how. Do not rerun
checks that already passed for the same code. A delivery of the layout-robustness programme (LR-S; the PLAN's §7
checkpoint delivery list) names its base and final head; uses independent test data, never the real data or models;
shows the footer, the main actions and the states in its screenshots, one comparison set under one content and
environment; records each finding's evidence as reproduced, inferred from the code or still to verify, and patches
nothing for a cause not reproduced; and marks apart what it did not test (a real browser, Firefox, GB10, the owner's
hands-on use), never folding them into "accepted".

| Change | Checks |
|---|---|
| A new screen or a changed layout (before it is built) | a static mockup first, its small sources committed with a README that says who checked it (self-checked or owner-approved; e.g. `docs/working/ops-wiring-and-ui-ux/mockups/`); without the owner's approval it is never called accepted (B27-P) |
| Any visible change (when it is delivered) | before and after screenshots of what changed, at the owner's window (about 1850 × 960) and the display floor (1280 × 720), named in the delivery and in the ledger row it closes (B27-P) |
| Wording, a label, an option or help text | the unit test that pins what gates (escaping; options unique and told apart; every fact kept; identifiers and values unchanged) and the copy-review report of the rest (lengths, separators, the help budget, the banned words; help: the lead answers the question) |
| A message's presentation or a toast | which of §9a's three presentations it takes, and the toast evidence: a success, a failure, a job changed while the reader was elsewhere, closing it, repeated polls raising nothing, the result found again on the page, the keyboard and what it covers, and no internal information in an error |
| A colour or theme token | the contrast test of the tokens it touches |
| A widget or renderer (HTML, JS) | a unit or Node test of what it renders, escaping included; one look in the real app |
| Layout or scrolling | geometry measured in the browser at the owner's window (about 1850 × 960) and the display floor (1280 × 720), judged by the gate below (no horizontal page scroll, no ambiguous or nested region, nothing sticky over a chart axis or a focused control by `document.elementsFromPoint`, the same after floor → wide); a screenshot of each. Pass conditions are relations to what is drawn (inside its row, off its neighbours, the same control under the pointer), never a line count, a column count, a named window or a fixed pixel figure (an owner's own decision at the windows its record names excepted, below) |
| A broad layout change across pages | the above at the check sizes (1850 × 960, 1550 × 830, 1366 × 768, 1280 × 720, 2560 × 1440, one window under the floor's height (1280 × 640), drawn at its own size, a landscape window too narrow for side by side (1100 × 1050) and the same window turned (1050 × 1100), stacked, and the portrait windows 1080 × 1920 and 1440 × 2560, stacked) and under the standard conditions below that the change touches, a read-only browser, and axe-core offline (e.g. `axe-playwright-python`) |
| A repeated fact (rule 1.2) | count the fingerprint, run id or name in one screen's visible text; each repeat is delivered with its reason (two places that can differ, a short in-place line at an action, or a name that tells a toast's job apart), as visual review; a notice's or reason's whole statement drawn twice is a gate finding only where it misleads (below) |

**Two classes of finding** (LR-D4, with the owner's supplement LR-S):

- **Gate: blocks delivery.** LR-D4's six kinds and unsafe output, and nothing else (besides them, only the owner's
  own product decisions block, where their records apply, below):
  - *text or a control covered or clipped*, a sliver of a line at a region's edge at its top state included, under a
    fade or the edge cue alike (a part of a line an ordinary scroll reveals is allowed: checkpoint A's question 2, (a),
    2026-12-09), and a region's fade at its top state over a control or a field's label or note (`fade-cover`); a
    chart's labels, data or controls among them;
  - *data that cannot be reached or is not whole*: the page scrolling sideways, a fact neither visible nor one
    activation away, a must-know fact, refusal or state said only in a toast, a unit or token broken against §2's
    text roles, an identifier cut with no full value to see and copy, an identifier or value shown or copied with
    characters other than its own (by the layout or a renderer), options that cannot be told apart;
  - *an operation that goes wrong*: the control under the pointer changes, a stop never settles, a fold, a Details
    toggle or a reflow changes input, a selection or a job's state, or loses focus, or suddenly folds what is being
    read or used, a toast announcing an event that did not happen or raising an old one again (a poll, a refresh, a
    return, the first read);
  - *focus lost*: not reachable by Tab, not visible at 3:1, covered by anything sticky or fixed, entirely hidden under
    a toast (a toast over part of it is no finding, §9a), or taken by a toast;
  - *a hint on the wrong target*: a dimmed control's `aria-describedby` missing, empty or not next in reading order;
    words that point at a reason drawn elsewhere ("see above") or name a dimmed control's state ("disabled") instead
    of its cause; a help text drawn on the page instead of in its bubble;
  - *a required accessibility value missed* (§10), the text floor relative to the reader's setting included;
  - *unsafe output* (LR-S): a value drawn unescaped (the literal-text escape test), an unexpected exception's raw
    text, or an unredacted server path (D7; the paths Settings lets the reader view and set excepted), in a toast,
    the footer, Details or anywhere else (§9b).

  A shape finding becomes a gate finding when it makes a fact misread, an operation's reason unreadable or content
  unreachable (LR-S O2): a line led by closing punctuation, or its mirror, a separator ending a line (`sep-end`); a
  notice's or reason's whole statement drawn twice on one screen. (A title alone at a region's edge is no finding
  since checkpoint A's question 10, (b), 2026-12-09: `edge-heading` is retired.)
- **Visual review, copy review included: never fails the suite, never dropped.** Preferences of shape: how many columns,
  exactly how many lines, side by side rather than stacked, edges exactly flush, one row for facts, tabs or the header,
  gaps of a given size, a chart's plot height (`PLOT_MIN_HEIGHT`) and arrangement, a repeated fact with its reason, the
  three text sizes and two weights, a toast's wording and position and how it divides the content with the page. A line
  led by closing punctuation (BACKLOG 99) and its mirror `sep-end`, `notice-repeat` and `reason-repeat`
  are reported here unless they mislead (above); their known shared roots are fixed and keep their regression evidence
  (LR-S O2). Copy review (LR-S O1): lead, sentence and option lengths, separator counts, the help budget
  (`budget_problems`), the banned words and semicolons, tokens in prose, tabular figures; reported with the text, never
  met by cutting it. Each finding is delivered with its stop (page, state, condition), a screenshot, a diff against the
  base and the rule, for the owner to accept or not. A screen the owner called ugly, cluttered or hard to find is not
  done because its controls work: it closes on the owner's acceptance.
- **First views and product judgement** (LR-S O9). The main actions are easy to find in normal use; under zoom, text
  enlargement or a short window, reasonable scrolling is allowed, and not all content must reach the first screen at
  every size. A control and its state or reason are easy to find together (a relation, checked at every stop). No
  fixed viewport coordinate stands in for that judgement: a first-view requirement the owner did not decide is judged
  by product review with screenshots at the owner's window, never as a coordinate gate under the stress conditions,
  as are Test's Start, job state and Cancel (UI_LEDGER OPS-C10) and `_PKG_JS`'s and `_BOX_JS`'s first views. **The
  owner's own product decisions stay the owner's**: one that fails at the windows or in the states its record names
  blocks delivery until the owner revises it. They are "Test this model ›" in view with a row chosen at 1850 × 960
  and 1550 × 830 (the owner's D1 of 2026-11-24), shown specifically in the pilots' screenshots and never called
  accepted because it can be scrolled to; Diagnosis' fold (OPS-FIX-N1 (b), 2026-11-20); R-HELP's residual cover
  (F4, §7); and D9's fold preference (§13).

**Standard test conditions** (LR-D6) are conditions to test under, never sizes a panel must have: page zoom from 100
% to 200 % of the owner's window and of the floor, with the common steps between (110, 125, 150, 175 %); 320 CSS px
wide, the reflow (1280 × 720 at 400 %: 320 × 180); 200 % text enlargement, a pass of its own; the full 1.4.12
spacing set (letters +0.04em alone is only an extra stress); Chinese stand-ins and long names; the served IBM Plex
with the real fallback for what it does not draw (Plex need not draw every glyph; the coverage and the fallback are
checked as they are, LR-S O11); Chromium and Firefox, where Firefox is installed (the review host, the owner's
machine), otherwise "Firefox: not run", which blocks no other work. They are applied one at a time against a
baseline, with the few crossings a known defect needs (the PLAN's §5.1). A delivery names the conditions it ran and
those it did not, and how each was produced (LR-S O4): real browser zoom, the browser's text-size setting, an
injected style or an equivalent narrow window; a simulation is never reported as a real operation. The shared walk
produces them (`tests/fixtures/conditions.py`, LR1e: each stop names its condition and how it was produced, reads back
what the browser did, and serves the stood-in runtime footer, one issue at the baseline, never the host's own).

**Verified independently** (LR-E2): a check may share the components' marks and basic measuring primitives (line
boxes, a box's own scroller), but every gate verdict comes from the browser itself: hit tests
(`document.elementsFromPoint`), real Tab and focus, real scrolling by wheel and keys, real clicks. A product's own
verdict or flag (`fadeAt`, `cutOf`, `data-shep-more-edge`, a fold mark) is never the evidence that something is
visible, reachable or scrolled; otherwise a product that is wrong and its test are wrong together. The walk names the
marks it reads (`browser.WALK_MARKS`, `WALK_PARTS`), and a test over its source holds that it calls no part of the
layout pass and reads no mark the pass sets; the pass's arrangement is read only as a claim the page is held to (side
by side, the frame never scrolls), with the panels as drawn, never as a pass.

The layout, scrolling, type, border and focus rows are measured on every page at the representative sizes by one shared
check, which a layout, token or navigation change runs rather than a script of its own:
`tests/unit/test_webui_shell.py::test_every_page_at_every_size_passes_the_ui_measurement_check` (`walk_ui` and
`ui_problems` in `tests/fixtures/browser.py`; its screenshots in the test's temporary `ui-walk*/shots`). The layout
rules (`layout_problems`) are measured in the same walk and, with the **first-use and empty-folder walks**
(`walk_state("first_use" | "empty", …)`, `layout_stops`), on every page at `LAYOUT_SIZES` (1850 × 960, 1550 × 830, 1366
× 768, 1280 × 720, 2560 × 1440, 1280 × 640 under the floor, 1100 × 1050 a landscape window that stacks and 1050 × 1100
the same window turned, 1080 × 1920, 1440 × 2560 and 1850 × 960 again) in all three states, first use, empty and
configured, and configured as a read-only viewer (`test_every_page_of_every_state_has_no_layout_finding`); a page's
change runs them on its own pages at first use and configured. **Gate rules**, held at zero: narrow-box, overlap
(controls over each other, and words drawn over a control, the header included), clipped, empty-region,
help-on-page, pointer-words, dimmed-words, tab-groups' order and content, in-view (at every window), scroll-cue
(its cue read as drawn and seen in each axis, on each side where more lies), the relations (LR1c, read after the stop's screenshot, every scroll put back):
adjacency (a dimmed control's `aria-describedby` words exist, are drawn and worded, next in reading order with no other
control between, seen with it when either is brought into view, its phrase pointing at a reason that is there), reach
(a folded fact one activation away, its toggle drawn), next-step (a primary action and its line seen together when either
is brought into view), scroll-relation (each region scrolled by real keys and the wheel, Tab leaving it, no sideways
frame in another), LR1d's (hint-order: any control's drawn hint next to it in reading order; target-size: WCAG 2.5.8
with its exceptions, spacing, an equivalent control, inline, the browser's own, a pair measured where both are drawn
or where the same region moves both, so two meeting under one region's fold are found and a target its region has
scrolled out of view is never measured against one drawn over its box; toggle-keeps and reflow-keeps: a fold,
a Details toggle or a window's change keeps input, selection and focus, by real clicks and resizes; sliver: at a
region's top state, no line shown by less than half above its edge with its ink, under the fade or the edge cue alike
(checkpoint A's question 2, (a)); fade-cover: at a region's top state, no fade over a control or a field's label or
note (LR-S2 §3, question 10, (b)); unsafe-output: no
exception's text or server path in the page's text, folded or not; punct-split: no number parted at its own
punctuation; focus-sticky: nothing sticky or fixed over any part of a focused control), token-break, chain-break (units
read from the renderer's markup, `shep-unit`, `shep-fact`, `shep-nowrap` and the chips, never inferred
from " · "), the sideways rule restated by §2 (a table's rows keep their identity, read from their own cells, at the
frame's middle and far end; a pinned column under half the frame), reflow-2d (at 320 CSS px, anything but a table or
a picture scrolled sideways), floor (at or above the floor the page never scrolls sideways and, side by
side, the frame never scrolls; its old branch below the floor is retired, and "no window drawn larger than itself", §1.1,
is LR2g's), and settle (a stop is measured once three frames in a row are the same, read at every frame, and one that
never holds still is a finding; each stop is measured with the pointer at the window's corner and no help bubble open,
so a bubble a click left open masks no line, WALK-POINTER-1); and of the shared UI check, the page's sideways scroll, nested or doubled regions,
focus covered or under 3:1, a control the real Tab never reaches once the focus has gone round the page from its
start (tab-reach, where the focus walk runs; a walk whose focus never goes round says it was not measured, never
"never reached"), a select's option list the real Tab leaves drawn after the focus left it (left-open, at the stop
where it happens; the walk closes it again so no later stop is measured with it), text under
the floor (0.875 of the reader's default size), field borders under 3:1, a label its field cuts and the stage hint. A
rule asked of a stop walked without what it reads (its focus walk, its relations, its toggles, a window's change it
said not to measure) is an error, never a pass: a walk of such stops asks the rules it measured (`UI_RULES_UNFOCUSED`).
**Visual-review rules**, reported: beside, orphan, centred, split-group, edge, wrap-end, row-top, row-control-top,
row-height, tab-lines (the tabs on one line, a separator at a line's start), reason-place (a dimmed control's reason
not on its line or under it, or just before it: the old disabled-reason's reading by place), shape-pin (a page test's
pinned arrangement, LR1c and LR1f), sideways-region (anything but a table or a picture scrolled sideways wider than
320 CSS px: §2 says forms and prose reflow instead; its cue and its keys are the gate's), cue-contrast (a sideways
frame's shade under 3:1, measured), notice-repeat,
reason-repeat, sep-end and lead-punct (LR1d: a line led by closing punctuation, named with its shared root where the
markup shows it), its mirror (each a gate finding where it misleads, above: punct-split), and `repeat_problems`'
repeats with their reasons; §6's toast checks wait for LR2b's shared entry point (`LOOK_JS`' `toastFacts`, a named
hook); **copy review**: the type scale's sizes and
weights, upper case, label styles, an option's length and separators, a line's or a cell's separator count a page test
pinned (`separators`, LR1f), and the wording tests' budgets, semicolons and banned words. `tests/fixtures/review.py` holds every rule's class (`RULES`): `layout_problems`, `ui_problems` and
`repeat_problems` return the gate's lines, which a test holds at zero, and write each review finding to the walk's
report and the run's (`SHEP_REVIEW_REPORT`; the run's summary names it and counts its entries) with its stop (page,
state, size, condition), rule, words, screenshot and the base revision's screenshot diff where a folder of them is
named (`SHEP_REVIEW_BASE`: a base run's own shots folder as the walk lays it out,
`<state>/<condition>/<page>…_<w>x<h>.png`, so it is named as it is), else "no base shot"; a wording test reports
with `copy_review`. A review finding on a
usable layout is delivered and raised for the owner, never met by bending the page or by a test special case. The
same walk counts each fingerprint drawn in a screen's
visible text (`repeat_problems`), and walks PLAN_TEST_RESULTS §6's other sizes with Diagnosis' largest Top-K answered on
long disease names, and every page as a read-only viewer (`acceptance_walk`). axe-core is not installed here: those
rows' accessibility checks are the walk's own measurements until it is. Firefox is not installed here either: a delivery
says "Firefox: not run", and the Firefox stops run where Playwright's Firefox is (the PLAN, LR1).

## 13. Decided

- **Decided (2026-10-25):** the 14 px floor stays (since 2026-12-07, 14 px at the browser's default font size,
  0.875rem, §2); the PREPARE / EVALUATE group labels are set apart by position, spacing and weight, not a smaller size.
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
  recognisable cue, never a lone title at its edge (withdrawn for titles on 2026-12-09, checkpoint A's question 10) or
  a fade over blank space (§2); a path's source keeps a line of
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
  and superseding the rules they replace (each superseded rule is listed in the PLAN's §3). **LR-T**, the owner's
  toast request of the same day, was answered by the author's first rule and reviewed by Codex with LR0.
- **Decided (2026-12-07, the owner's supplement agreed with Codex, LR-S):** it settles LR-T and the open points O1 to
  O12 and wins over any earlier rule it conflicts with: messages placed by purpose, toasts in three presentations from
  one shared entry point and the existing job state (§9a); no unexpected exception's raw text anywhere, and "Nothing
  changed" only where it is guaranteed (§9b, the fixed "Nothing on this page changed" words removed); counts and
  budgets as copy review, the gate kept for escaping, distinguishable options, complete information and unchanged
  identifiers (§5, §7, §8, §12); a line led by punctuation, a whole statement drawn twice and the
  chart's height as visual review unless they mislead (§2, §12); no minimum size forcing the page larger, the 320 CSS px
  reflow on every page (§1.1); text that follows the browser's default font size, the 14 px floor now 0.875rem
  (§2, §10); one Details level for rarely changed drawer fields (§1.5); dense forms by the shared rule only (§2);
  first views judged by product review at the owner's window (§12); fonts, evidence levels and Firefox as engineering
  checks (§12). The decisions in full and the programme that builds them (LR1 to LR4, with checkpoints A and B):
  `docs/working/layout-robustness/PLAN.md`.
