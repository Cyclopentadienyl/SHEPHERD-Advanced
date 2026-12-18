"""
The dashboard's look: tokens, the shell, the pages UI-A draws (M5-2).
=====================================================================
The approved look of the M5 mockups (round 2): IBM Plex Sans, an indigo
accent, 15 px body text and **nothing under 14 px**; two navigation levels with
two selection cues each; a third style for in-page segmented controls
(``.shep-seg``); the layout rule (side by side: one screen, regions scroll
inside; stacked: everything flows, nothing scrolls inside but a table wider
than its panel, sideways).

**The layout rule is one decision** (D02, the WebUI ledger's UI-02): the
shell's head script (`src/webui/shell.py`, its layout pass) writes
``data-shep-layout="side"`` or ``"stack"`` on the root element, and every
style sheet keys its side-by-side and stacked rules off it, through `SIDE`
and `STACK` (``SIDE + " { … }"``, the rules nested inside), never a media
query on the window's size. The arrangement is chosen by width (R-ARR, the
owner's D11 of 2026-11-24): a window wider than tall tries side by side
first, which needs `FLOOR_WIDTH` and the page shown to fit by its panels' own
minimum widths (each panel's ``--shep-panel-min``, set in its page's style
sheet; side by side, a panel is never narrower); otherwise stacked, the page
one column that flows down to 320 CSS px wide. A short window (`SHORT`, under
`SHORT_BELOW` px tall) is density only: height never changes the arrangement,
shrinks text or squeezes a chart. Before the first pass nothing is written,
which reads as stacked. **No minimum size draws the page larger than its
window** (LR-S O3, O5; LR2g): every mark is decided on the window's own inner
size, the frame is the window's width, and side by side its height too, so a
short side-by-side window keeps one vertical layer per area (its regions
scroll inside, the frame never does).

This style sheet goes into the page's head as a ``<style>`` element, with the
shared ⓘ's and each page's own ``PAGE_CSS`` (`src/webui/app.py`,
`dashboard_head`): Gradio 6 drops CSS given to ``gr.Blocks`` and rewrites the
mount's ``css=`` inside ``@media``. What is here is the shell and the pieces
every page shares (panels, tags, tables, the model list); a rule for one page
lives in that page's module. Gradio's own markup is reached only through the
``elem_id``\\ s and classes the shell sets, the tab roles (``[role="tab"]``,
``aria-selected``) and the wrapper classes Gradio documents for styling
(``.tab-wrapper``, ``.tab-container``, ``.block``).

The page is always light (the shell's head script keeps Gradio's dark mode
off): the tokens below have no dark values.

**Status colours** (the WebUI skill §6; K6 decision 2): ``--shep-status-ok``,
``-neutral``, ``-warn``, ``-error`` and ``-info`` are the colours of a status
mark and its word (the one indicator, `renderers.status_mark`, its
``.shep-st-*`` classes below), aliases of the existing tag colours (``.shep-tag-ok``,
``-grey``, ``-amber``, ``-red``, ``-accent``), so no new hex enters; a mark
always carries its shape and word too. `tests/unit/test_webui_button_contrast.py`
holds them to WCAG's 4.5:1 for text against every surface a mark sits on.

Module: src/webui/style.py
"""
from __future__ import annotations

#: The root element's attribute the layout pass writes (``side`` or ``stack``,
#: module docstring), and the selectors every style sheet nests its rules in:
#: a rule inside `SIDE` holds side by side, inside `STACK` stacked (also
#: before the first pass). ``:where()`` adds no specificity, as a media query
#: added none, so a rule moved inside keeps its weight against the rules
#: around it. Nested rules start with a selector (``#id``, ``.class``) or
#: ``&`` (the root element itself; ``& body`` for an element name).
LAYOUT_ATTR = "data-shep-layout"
SIDE = ':where(html[data-shep-layout="side"])'
STACK = ':where(html:not([data-shep-layout="side"]))'
#: Set while the window's inner height is under `SHORT_BELOW` px: denser
#: headers, never stacking (the density rules of Training's run view and the
#: Diagnosis load confirmation).
SHORT_ATTR = "data-shep-short"
SHORT = ':where(html[data-shep-short])'
#: Side by side and short at once (a dense header beside the plots, the load
#: confirmation's room).
SIDE_SHORT = ':where(html[data-shep-layout="side"][data-shep-short])'
SHORT_BELOW = 900
#: **The display floor** (the owner's decision of 2026-11-23): the browser area the dashboard is
#: whole and tidy at, in CSS px (a 1080p screen at 150 % gives about 1280 wide). At or above it in
#: both axes side by side the frame never scrolls (the area's one region scrolls inside, with its
#: cue), nothing scrolls sideways and nothing is compressed or folded to fit. It is the side-by-side
#: arrangement's floor: a window wider than tall tries side by side only at or above this width
#: (R-ARR, the owner's D11 of 2026-11-24), and a window narrower than it takes the stacked
#: arrangement. It is never a draw floor (LR-S O3, O5; LR2g): a window under it is drawn at its own
#: size, stacked down to 320 CSS px wide with no sideways page scroll, and side by side under
#: `FLOOR_HEIGHT` at its own height, the frame still not scrolling, where secondary content folds
#: or an area's actions scroll with its content (one vertical layer per area). The shell's layout
#: pass reads the width (`shell.py`'s ``area()``); no page names either number.
FLOOR_WIDTH, FLOOR_HEIGHT = 1280, 720
#: **A box drawn in its wide form while that form fits** (OPS-FIX-R2; the
#: layout pass's fit, `src/webui/shell.py`): a box of class `FIT` shows its
#: wide form (class `FIT_WIDE`, a table) while the form's own narrowest, its
#: min-content width in the type it is drawn in, fits the box; when it does
#: not, the pass sets `NARROW_ATTR` on the box and its page's style sheet
#: draws its narrow form instead. No fixed width decides it, so another
#: host's text metrics cannot make the wide form overflow its box.
FIT = "shep-fit"
FIT_WIDE = "shep-fit-wide"
#: **A segmented control whose labels stay whole** (with ``shep-seg``): one row while the row
#: holds them, else one label a line (the layout pass's narrow mark, `NARROW_ATTR`, measured as
#: a choice group's), never a label ended in an ellipsis nor one left alone on a line.
SEG_WHOLE = "shep-seg-whole"
#: **The act's own line, while the act runs** (`shell.progress_on`; the WebUI skill's §6,
#: running is the spinner and its word; BACKLOG 88, the R12 review's N3, 2026-12-01): a
#: ``gr.HTML`` of this class draws the running mark, the spinner and "Running", on its first
#: line while Gradio 6.30 marks it pending (its ``.html-container`` has ``pending``), its own
#: words kept in their place but not drawn, and nothing at any other time. The mark draws no
#: ground of its own (2026-12-01, the R12 recheck's R3-N2).
RUNNING_MARK = "shep-runs"
#: **A line that says only that its act runs** (`shell.running_line`; 2026-12-01, the R12
#: recheck's R3-N2): drawn beside the control that starts the act, and only while it runs.
RUNNING_LINE = "shep-runs-line"
#: **A ``gr.HTML`` that says nothing and runs nothing** (2026-12-01, the R12 recheck's R3-N1),
#: the selector a page's rule appends to hide such a line (``.x > .block.shep-html`` +
#: `SAYS_NOTHING`): its content empty and Gradio not marking it pending. A line an act runs on
#: shows its running mark even while it says nothing (Kind's note in Import a version, hidden
#: by the Datasets form's rule while it ran, showed no mark).
SAYS_NOTHING = ":has(> .html-container:not(.pending) > div:empty)"
#: **A column a narrow table drops** (the shared ``[data-shep-narrow]`` rule below): a cell of a
#: column whose facts the row's details also show carries it, so a `FIT_WIDE` table drops that
#: column before its box scrolls sideways.
COL_OPT = "shep-col-opt"
#: **An optional column's fact said in its row while the column is dropped** (the shared
#: ``[data-shep-narrow]`` rule below): drawn only while its FIT box is narrow, so the fact is
#: said once in either form (the model tree's file rows: how far each file trained).
COL_TWIN = "shep-col-twin"
#: **A table cell whose value reads as one** (``white-space: nowrap``): a value of a closed set (a
#: model's task, its operation), so its column takes the value's width and a column of names or
#: prose wraps instead (the L6 check: the Models table broke "Fine-tune, full" and "Record not
#: readable" over two lines while its Model column had room). A table that cannot then fit drops
#: its optional columns, then scrolls in its frame (`FIT`).
CELL_WHOLE = "shep-cell-whole"
NARROW_ATTR = "data-shep-narrow"
#: **A table cell whose words read as one while their table has the room** (a count's words in
#: its place: "recorded epoch 9", `renderers.epoch_words`): the layout pass measures a `FIT` box's
#: wide form once more with these cells whole and, when that still fits, marks the box
#: `ROOMY_ATTR`, and the cells keep their words on one line; otherwise they wrap as words do, so
#: binding them never makes a table drop its optional columns or scroll where it fitted (the
#: sweep's L7 check, D13: "recorded" / "epoch 9" doubled every older run's row at 1850 x 960
#: while the Model column had room; bound always, the tree dropped its Epochs at 1550 x 830).
CELL_ROOMY = "shep-cell-roomy"
ROOMY_ATTR = "data-shep-roomy"
#: **The width a `FIT` box's narrow form needs** (a custom property, in px): the layout pass
#: measures that form at its narrowest, adds what the panel holding the box draws around it (the
#: nearest ancestor with a ``--shep-panel-min``) and writes the sum on that panel's row, so a
#: page whose panel shares move (Models with a row chosen) leaves the panel at least that wide
#: where it can, from the type drawn and the names listed, never a width fitted to one world (the
#: sweep's L7 check, K2: the chosen details left the list its fixed minimum, 2.6 px under the
#: narrow form beside a 52-character run name, and the rows scrolled sideways at 1366 x 768).
FIT_LEAST = "--shep-fit-least"
#: **The width a `FIT` box's wide form needs, given to its panel** (a custom property, in px, on
#: the panel holding the box, the nearest ancestor with a ``--shep-panel-min``): the layout pass
#: measures the wide form at its narrowest and adds what the panel draws around it, and writes
#: that where the panels beside it keep their own minimums, else 0px, before it judges the box,
#: so a page whose panels share the row (Datasets) can give the box's panel that width from the
#: panel beside, never a width fitted to one world (the sweep's L7 check, K3: bound whole, a mark
#: made the workspaces table 5 px too wide for its share at 1366 x 768; its narrow form then moved
#: two facts into the details beside, which scrolled, where the details could spare the 5 px).
FIT_WANT = "--shep-fit-want"
#: **A box drawn whole while its column has the room** (OPS-FIX-N1; the layout
#: pass's fold, `src/webui/shell.py`): side by side, a box of class `FOLD`
#: shares a column with a region of class `FOLD_ROOM` (the column: the box's
#: nearest ancestor that holds such a region as a child), and the region names
#: its floor, a height in px in its custom property `FOLD_FLOOR` (a region without it
#: has a floor of 0, so its box folds only when it alone overflows). While the column
#: holds everything in it with the box whole and the region at its floor (or
#: at its whole content, when that is less), the box is drawn whole; when it
#: does not, the pass sets `FOLDED_ATTR` on the box, whose parts of class
#: `FOLD_PART` are then not drawn (this sheet; they stay one click away in the
#: box's own details), and its page's style sheet may draw the rest denser.
#: The floor decides the fold and is not a CSS minimum: where the box, folded
#: or with nothing to fold, still leaves the region less, the region takes
#: what is left and stays its column's one scroll region (a minimum there
#: overflowed the column, a second scroll region around the region, the
#: column's foot out of view; the review of the fold's first version). The box
#: is measured drawn whole, so the measure never depends on the state it sets,
#: and no window size decides it: the box's own height, the column's and the
#: region's floor do.
#: **The bottom scroll cue's fade length** (a custom property, px): the shell's layout pass sets
#: it on a region with more below so the fade reaches back over the last text line the region
#: draws above its edge (28 px at least; the sweep's L7 check, C1: a fade over the gap between two
#: fields reads as nothing), and at most about one and a half text lines (R-CUE, the owner's D4 of
#: 2026-11-24). Where no line is in that reach, or that line would end in the fade's upper half
#: (the fade over more blank than words: LOOK5's L8-2 and L8-4), the region's edge cue
#: (``data-shep-more-edge``) is drawn instead of a fade.
FADE_VAR = "--shep-more-fade"
FOLD = "shep-fold"
FOLD_ROOM = "shep-fold-room"
FOLD_FLOOR = "--shep-fold-floor"
FOLD_PART = "shep-fold-part"
FOLDED_ATTR = "data-shep-folded"

#: **Where Gradio's toasts sit** (LR2b; the WebUI skill's §9a; `shell.py`'s toast rule): the
#: header's bottom and the runtime footer's height in view, written by the shell's pass, and the
#: root's mark that moves the toasts onto the footer while the focused control would be entirely
#: hidden under them (the owner's toast rule of 2026-12-09).
TOASTS_ATTR = "data-shep-toasts"
TOAST_TOP_VAR = "--shep-toast-top"
TOAST_BOTTOM_VAR = "--shep-toast-bottom"

#: **The width under which a key-value list draws each key above its value** (`.shep-kv`, the
#: design review of LR2, DR-4): the list's own width, in its own em, below which a key column of
#: 8 to 12em and the gap leave a value too few words a line to read (at the default size 330 px:
#: every list of a panel stacked at 320 CSS px, 254 px wide; none at the owner's two windows,
#: measured, the narrowest there Settings › Data locations' "In effect" lists, 351 px at
#: 1550 × 830, whose value keeps 217 px beside its key).
KV_STACK_BELOW = "22em"

SHELL_CSS = """
:root {
  --shep-bg: #f3f4f7; --shep-panel: #ffffff; --shep-panel-2: #f8f9fb;
  --shep-border: #e1e4ea; --shep-border-2: #cdd2da;
  --shep-text: #1d2230; --shep-text-2: #434a58; --shep-muted: #5b6270;
  --shep-accent: #5558e3; --shep-accent-600: #4447cf; --shep-accent-50: #eef0ff;
  --shep-accent-100: #dfe2fe; --shep-accent-text: #3a3dbd;
  --shep-amber-50: #fff7e3; --shep-amber-100: #fdeab8; --shep-amber-300: #f0c252;
  --shep-amber-600: #c27c00; --shep-amber-800: #7a4600;
  --shep-green-50: #edf9f1; --shep-green-200: #a9dfbb; --shep-green-800: #126133;
  --shep-grey-50: #f2f3f5; --shep-grey-200: #d9dce2; --shep-grey-500: #737a87; --shep-grey-600: #535a66; --shep-grey-800: #2f3540;
  --shep-red-50: #fdf0f0; --shep-red-200: #f1b9b9; --shep-red-700: #a52222;
  --shep-status-ok: var(--shep-green-800); --shep-status-neutral: var(--shep-grey-800);
  --shep-status-warn: var(--shep-amber-800); --shep-status-error: var(--shep-red-700);
  --shep-status-info: var(--shep-accent-text);
  /* Code, paths and variables (M7, the sweep's decision 2): the system's monospace faces, scaled
     to Plex Sans' x-height (`font-size-adjust` on every element drawn in it), so a token sits in
     a sentence at the body's size. No monospace font file ships. */
  --shep-mono: ui-monospace, 'SFMono-Regular', Menlo, Consolas, 'DejaVu Sans Mono', 'Liberation Mono', monospace;
  --shep-mono-adjust: 0.516;
  /* The header's first row: the area switch's 36 px box and its 5 px above and below, growing with
     the switch's own line of words (the body size at the compact line height, its 1 px borders) at
     a larger text setting (LR2g), so the brand and the chips beside it stay on that line. */
  --shep-row1-h: calc(max(36px, var(--shep-lh-compact) * var(--shep-body-size) + 2px) + 10px);
  /* The cues every navigation level and control reads (D01, UI-10): aliases
     of the colours above, no new hex. */
  --shep-tab-h: 32px; --shep-tab-hover-bg: var(--shep-grey-50);
  --shep-tab-selected-line: var(--shep-accent); --shep-tab-selected-text: var(--shep-accent-text);
  --shep-focus-ring: var(--shep-accent-600);
  --shep-control-border: var(--shep-grey-500); --shep-control-border-hover: var(--shep-grey-600);
  --shep-disabled-bg: var(--shep-grey-50); --shep-disabled-border: var(--shep-grey-200);
  --shep-disabled-text: var(--shep-grey-600);
  /* The one type scale (the WebUI skill's §2): a region's title, body and
     values, keys and meta; two weights; one field-label style. In rem, so every
     text follows the reader's default font size (LR-S O4, LR2h): 20, 15 and 14 px
     at the browser's default 16 px, doubled at 32 px; the 14 px floor is 0.875rem.
     Every style sheet's font size is one of these tokens (the theme's text sizes,
     `app.TEXT_SIZE`, are the same three); none sets the root's size, and no page
     converts a size of its own. */
  --shep-title-size: 1.25rem; --shep-body-size: 0.9375rem; --shep-key-size: 0.875rem;
  --shep-weight-strong: 600;
  --shep-label-size: var(--shep-key-size); --shep-label-weight: 600; --shep-label-color: var(--shep-text);
  /* **A field's width by its role** (R-WIDTH, the owner's D12 of 2026-11-24), in ``ch`` of each
     field's own type: a short number modest, a name wider, a path and a search growing from a
     floor with their container. A choice keeps its longest option (``OPTION_CHARS``). */
  --shep-w-num: 10ch; --shep-w-name: 28ch; --shep-w-grow-min: 24ch;
  /* A field row's two measures (D03, `.shep-field-row`): a select's or text box's box, 39 px and
     its 1 px border each side, and the room Gradio's padded block leaves under it. */
  --shep-field-box-h: 41px; --shep-field-pad-b: 10px;
  /* The room every scroll region keeps under what it brings into view (R-25; LR2j): one and a
     half of a region's lines (Gradio's line height, 1.5 of the body size), the most the region's
     fade reaches over its last lines (R-CUE, the shell's `fadeAt`), and a step of the spacing
     scale more: a text box's next line has room (R-25), and a control the focus brings into view
     is never under the cue (LR-S2 §3). In the body size, so it grows with the reader's text (LR-S
     O4): 38 px at the default 16 px; the fixed 32 px it was left a focused control under a fade of
     about 68 px at the browser's 32 px text. */
  --shep-caret-room: calc(2.25 * var(--shep-body-size) + var(--shep-space-1));
  /* **The spacing scale and the text layout** (the WebUI skill's §2; the text brief's §6): one
     scale; a panel's one content edge; the gap inside a group and between groups; the measure
     of prose (56 characters of its own size: about 73 a line); unitless line heights for text
     that wraps and for one or two lines; the order item < paragraph < above a heading, and a
     heading closer to its content than to what is above it. */
  --shep-space-1: 4px; --shep-space-2: 8px; --shep-space-3: 12px; --shep-space-4: 16px;
  --shep-space-5: 24px; --shep-space-6: 32px;
  --shep-inset: 16px;
  --shep-gap-in: var(--shep-space-2); --shep-gap-between: var(--shep-space-4);
  --shep-page-gap: var(--shep-space-4);
  --shep-measure: 56ch;
  --shep-lh-prose: 1.45; --shep-lh-compact: 1.3; --shep-lh-title: 1.3;
  --shep-space-para: 8px; --shep-space-item: 4px;
  --shep-space-head-above: 16px; --shep-space-head-below: 4px;
  /* The narrowest a text box is drawn (its group wraps first) and the room a select takes
     when it has it (M2). */
  --shep-input-floor: 12ch; --shep-select-floor: 14rem;
  /* The gap before the first tab of each later tab group, its separator in the middle (M8). */
  --shep-tabgroup-gap: 20px;
}
/* A panel's size by what it holds (M4): registered, so every reader (the layout pass's measure
   included) reads a length in px whatever unit a page writes it in (rem, em). */
@property --shep-panel-min { syntax: '<length>'; inherits: false; initial-value: 0px; }
@property --shep-panel-basis { syntax: '<length>'; inherits: false; initial-value: 0px; }
@property --shep-panel-grow { syntax: '<number>'; inherits: false; initial-value: 1; }

/* ---------------------------------------------------------------- page frame */
:root { color-scheme: light; }
body, gradio-app, .gradio-container { background: var(--shep-bg) !important; }
body { color: var(--shep-text); }
.gradio-container { font-size: var(--shep-body-size); color: var(--shep-text); }
/* **Every text that wraps breaks prettily** (the text brief's §4; the sweep's L7 check, D13): the
   wrap style is inherited, so one rule at the dashboard's root reaches every paragraph, reason,
   table cell, summary value and link, and the browser may rebalance a text's last lines so one
   short word is less often left alone ("only", "server", "better" stood alone on a last line in
   cells and values the page rules did not reach). It is a preference, not a guarantee: Chromium
   leaves some two-line texts with a word alone (the sweep's L7 check, K7: "Supplied cohort" /
   "version" in a narrow cell), and Firefox ignores ``pretty`` and keeps its greedy breaks, so
   nothing may depend on it. A ``white-space: nowrap`` text keeps its one line; a heading
   or a lead keeps its own ``balance``. */
.gradio-container { text-wrap-style: pretty; }
/* The header runs edge to edge; each page pads itself. */
.gradio-container > .main { padding: 0 !important; }
.gradio-container > .main > .wrap, .gradio-container .contain { padding: 0 !important; max-width: none !important; }
.gradio-container sub, .gradio-container small { font-size: var(--shep-key-size); vertical-align: baseline; }
.gradio-container code { font-family: var(--shep-mono) !important; font-size: var(--shep-key-size); font-size-adjust: var(--shep-mono-adjust); }
/* **Monospace where a page asks for it** (M7): a literal token, a log, an identifier. Two
   classes, so the mount's rule that draws everything in Plex Sans (`app.DASHBOARD_CSS`,
   ``.gradio-container *``) does not win over it. */
.gradio-container .shep-mono, .gradio-container .shep-fpv, .gradio-container .shep-full,
.gradio-container :is(code, .shep-mono) * {
  font-family: var(--shep-mono) !important; font-size-adjust: var(--shep-mono-adjust);
}
/* Two weights (the type scale): bold text in rendered HTML and Markdown is the
   strong weight, never the browser's 700. */
.gradio-container b, .gradio-container strong, .gradio-container th { font-weight: var(--shep-weight-strong); }
#shep-shell { position: relative; gap: 0 !important; background: var(--shep-bg); }
/* **No minimum size draws the page larger than its window** (LR-S O3, O5; LR2g): the app's frame
   is the window's width at every size, stacked down to 320 CSS px, and side by side the window's
   height too (`SIDE`, below); what a page's own content needs wider than its window is that page's
   (its move, LR3 and LR4), never the frame's. */

/* ---------------------------------------------------------------- row 1: brand, area switch, chips, Settings */
/* **The brand on a line of its own** above the area switch, in the header's ground: before the
   layout pass, and whenever one line cannot hold the brand and the whole area switch (a narrow
   window, a larger text setting; LR2g). Beside it while one line holds both (the pass's
   ``shep-brand-beside``): the switch's row starts after the brand's own width as drawn
   (``--shep-brand-w``, the pass's measure of its words in their type), so the words never run
   under the switch (LR2h's O1: a reserved width in px did at the browser's 32 px text). */
#shep-brand {
  position: relative; height: var(--shep-row1-h);
  display: flex; align-items: center; pointer-events: none; padding: 0 16px !important;
  width: auto !important; min-width: 0 !important; border: 0 !important; background: var(--shep-panel) !important;
}
#shep-shell.shep-brand-beside #shep-brand {
  position: absolute; top: 0; left: 16px; z-index: 4; padding: 0 !important; background: none !important;
}
.shep-brand { font-size: var(--shep-body-size); font-weight: 600; letter-spacing: -0.01em; white-space: nowrap; color: var(--shep-text); }
/* The brand is the page's h1: no heading size or margin of its own. */
#shep-brand h1.shep-brand { margin: 0; padding: 0; line-height: inherit; font-size: var(--shep-body-size); font-weight: 600; letter-spacing: -0.01em; color: var(--shep-text); }
#shep-chips {
  position: absolute; top: 0; right: calc(var(--shep-settings-w, 120px) + 32px); z-index: 4;
  height: var(--shep-row1-h); display: flex; align-items: center; justify-content: flex-end;
  padding: 0 !important; width: auto !important; min-width: 0 !important; border: 0 !important;
  background: none !important; max-width: calc(100% - var(--shep-settings-w, 120px) - 48px);
}
/* The chips on one line in a box that hugs its right edge (``#shep-chips``): at the display floor's
   width the widest two chips, each capped below (``.shep-chip-text``), leave the box room to spare. */
.shep-chips { display: flex; align-items: center; gap: 10px; }
/* The header's chips (R-21; the WebUI skill's §6, normal states are quiet): a
   normal state ("Operator controls: on", "GPU jobs: none") is plain text with
   its mark, no box, and so is a chip not read yet (``pending``: grey words, no
   mark); only a state to watch is a lozenge: read-only amber with the lock, a
   GPU job running in the info colour, a missing setting (``unset``) and a read
   that failed (``unreadable``) grey with their own words, a lock that refuses
   every managed job (``blocked``) red with the cross (R-STATE: four states,
   never one ``unread``). The marks are the status tokens: on a filled green
   dot, none, not set up and could not be read a hollow grey ring, a job the
   info colour, the lock problem the error's cross. */
.shep-chip {
  display: inline-flex; align-items: center; gap: 5px; min-height: 28px; padding: 0 2px; border-radius: 999px;
  font-size: var(--shep-key-size); line-height: 1; white-space: nowrap; border: 1px solid transparent;
  background: none; color: var(--shep-text-2); max-width: 100%;
}
/* A chip naming a long holder (the GPU lock's command, pid and start) ends its words in an
   ellipsis at its cap, their whole text as their title (the shell's titled ellipsis). The cap
   follows the reader's text size (360 px at the browser's default; LR2g), and so does the words'
   line, the compact line height, so the box that ends them in an ellipsis holds their whole line
   (at the chip's ``line-height: 1`` that box was shorter than the words' line and cut what stood
   above or below it, the more so at a larger text setting: 3 to 4 px each way at the browser's 32 px
   text; LR2g). */
.shep-chip-text { overflow: hidden; text-overflow: ellipsis; max-width: 22.5rem; min-width: 0; line-height: var(--shep-lh-compact); }
#shep-chips > div, #shep-chips > div > div { min-width: 0; max-width: 100%; }
.shep-chip button.shep-i { margin: 0 -3px 0 -1px; color: inherit; }
.shep-chip button.shep-i::before { inset: 3px; border-color: currentColor; background: transparent; }
.shep-chip-readonly, .shep-chip-unset, .shep-chip-unreadable, .shep-chip-blocked, .shep-chip-busy { padding: 0 4px 0 10px; }
.shep-chip-readonly { background: var(--shep-amber-50); border-color: var(--shep-amber-300); color: var(--shep-amber-800); }
.shep-chip-unset { background: var(--shep-grey-50); border-color: var(--shep-grey-200); color: var(--shep-status-neutral); }
.shep-chip-pending { color: var(--shep-status-neutral); }
.shep-chip-unreadable { background: var(--shep-grey-50); border-color: var(--shep-grey-200); color: var(--shep-status-neutral); }
.shep-chip-blocked { background: var(--shep-red-50); border-color: var(--shep-red-200); color: var(--shep-status-error); }
.shep-chip-mark { flex: none; line-height: 1; }
.shep-chip-busy { background: var(--shep-accent-50); border-color: var(--shep-accent-100); color: var(--shep-accent-text); }
.shep-dot {
  width: 8px; height: 8px; border-radius: 50%; box-sizing: border-box; flex: none;
  border: 1.5px solid var(--shep-status-neutral); background: none;
}
.shep-chip-on .shep-dot { background: var(--shep-status-ok); border-color: var(--shep-status-ok); }
.shep-chip-busy .shep-dot { background: var(--shep-status-info); border-color: var(--shep-status-info); box-shadow: 0 0 0 3px var(--shep-accent-100); }

#shep-nav > .tab-wrapper {
  height: auto !important; padding: 0 !important; margin: 0 !important;
  background: var(--shep-panel); border-bottom: 1px solid var(--shep-border);
}
#shep-nav > .tab-wrapper > .tab-container {
  height: auto !important; min-height: var(--shep-row1-h); background: none !important;
  padding: 5px 16px; align-items: center; overflow: visible;
}
#shep-shell.shep-brand-beside #shep-nav > .tab-wrapper > .tab-container { padding-left: calc(16px + var(--shep-brand-w) + 16px); }
#shep-nav > .tab-wrapper > .tab-container::after { display: none; }
/* Level 1's boxes and the research tabs below keep their heights at the default text size and
   grow with their words at a larger one (``min-height``, the compact line height; LR2g). */
#shep-nav > .tab-wrapper > .tab-container > button[role="tab"] {
  height: auto; min-height: 36px; line-height: var(--shep-lh-compact); padding: 0 16px; border: 1px solid var(--shep-border-2); background: #fff;
  font-size: var(--shep-body-size); font-weight: 400; color: var(--shep-text-2); border-radius: 0; overflow: visible;
}
#shep-nav > .tab-wrapper > .tab-container > button[role="tab"]:first-of-type { border-radius: 9px 0 0 9px; }
#shep-nav > .tab-wrapper > .tab-container > button[role="tab"] + button[role="tab"] { border-left: 0; border-radius: 0 9px 9px 0; }
#shep-nav > .tab-wrapper > .tab-container > button[role="tab"]::after { display: none; }
#shep-nav > .tab-wrapper .right-tab-group { flex-wrap: nowrap; }
#shep-nav > .tab-wrapper .right-tab-group > button[role="tab"] {
  height: auto; min-height: 34px; line-height: var(--shep-lh-compact); padding: 0 12px; border: 1px solid transparent; border-radius: 8px;
  font-size: var(--shep-body-size); font-weight: 400; color: var(--shep-text-2); overflow: visible;
}
#shep-nav > .tab-wrapper .right-tab-group > button[role="tab"]::before,
#shep-nav > .tab-wrapper .right-tab-group > button[role="tab"]::after { display: none !important; }
/* Level 1's one selected look (R-20): the area switch's segment and Settings
   alike are filled in the accent with white text, a look no other level has
   (level 2 is an underline, level 3 a raised white segment, a form's radio a
   tinted option with its dot). */
#shep-nav > .tab-wrapper > .tab-container > button[role="tab"][aria-selected="true"],
#shep-nav > .tab-wrapper .right-tab-group > button[role="tab"][aria-selected="true"] {
  background: var(--shep-accent); border-color: var(--shep-accent); color: #fff; font-weight: 600; box-shadow: none;
}
#shep-nav > .tab-wrapper button[role="tab"]:hover:not([aria-selected="true"]) {
  background: var(--shep-tab-hover-bg); color: var(--shep-text);
}
/* Keyboard focus on every tab: a 2 px ring from the focus token (level 1
   outside the tab, level 2 inside it, so its row never clips it). */
#shep-nav > .tab-wrapper button[role="tab"]:focus-visible,
#shep-research-nav > .tab-wrapper button[role="tab"]:focus-visible {
  outline: 2px solid var(--shep-focus-ring) !important; outline-offset: 2px; box-shadow: none;
}
#shep-research-nav > .tab-wrapper button[role="tab"]:focus-visible { outline-offset: -2px; }
/* Not enough room for one row: the chips and Settings go onto a second line (D10, the owner of
   2026-11-24): the states start at the line's left, on the brand's edge (the layout pass's
   ``--shep-chips-left``), and Settings ends it at the right; the chips never reach Settings. */
#shep-shell.shep-nav-wrapped #shep-nav > .tab-wrapper > .tab-container { row-gap: 10px; padding-bottom: 0; }
#shep-shell.shep-nav-wrapped #shep-nav > .tab-wrapper .right-tab-group {
  flex-basis: 100%; justify-content: flex-end; min-height: max(44px, calc(var(--shep-chips-h, 28px) + 12px));
}
#shep-shell.shep-nav-wrapped #shep-chips {
  top: var(--shep-chips-top, var(--shep-row1-h)); height: max(44px, calc(var(--shep-chips-h, 28px) + 12px));
  left: var(--shep-chips-left, 16px); right: auto; justify-content: flex-start;
  max-width: calc(100% - var(--shep-chips-left, 16px) - var(--shep-settings-w, 120px) - 32px);
}
/* **A line too narrow for the chips and Settings together** (at 320 CSS px, or a chip naming a
   long holder; LR2g; the pass's ``shep-chips-alone``, from the chips' own one-line width): the
   chips take that line whole, one under another where it cannot hold two, and Settings ends the
   line under them, below the chips' own box, so no chip's words are cut for want of Settings' room
   and nothing of theirs lies over Settings. */
#shep-shell.shep-chips-alone #shep-chips { max-width: calc(100% - var(--shep-chips-left, 16px) - 16px); }
#shep-shell.shep-chips-alone .shep-chips { flex-wrap: wrap; row-gap: 4px; }
/* There a chip's words longer than the line wrap inside the chip, never cut to an ellipsis: at
   320 CSS px nothing of them is lost (WCAG 1.4.10; their cap and titled ellipsis are for a line
   that holds them beside Settings). */
#shep-shell.shep-chips-alone .shep-chip, #shep-shell.shep-chips-alone .shep-chip-text { white-space: normal; overflow-wrap: anywhere; }
#shep-shell.shep-chips-alone #shep-nav > .tab-wrapper .right-tab-group {
  min-height: 0; padding-top: max(44px, calc(var(--shep-chips-h, 28px) + 12px));
}

/* ---------------------------------------------------------------- row 2: the research pages, the stage hint */
/* The research pages' tabs in one row, 32 px, and after them the stage hint
   (the shell's head script, `shell.STAGES`): the row wraps by itself, so when
   it has no room for both the hint goes onto a line of its own, still at the
   right, and the tabs wrap among themselves only when they alone do not fit
   (no measure, no window size). The tablist sizes to its tabs and takes the
   rest of its line. */
#shep-research-nav > .tab-wrapper {
  height: auto !important; padding: 0 !important; margin: 0 !important; flex-wrap: wrap; align-items: center;
  background: var(--shep-panel); border-bottom: 1px solid var(--shep-border);
}
#shep-research-nav > .tab-wrapper > .tab-container {
  width: auto; flex: 1 1 auto; min-width: 0;
  height: auto !important; min-height: var(--shep-tab-h); background: none !important;
  padding: 4px 16px 0; align-items: flex-end; overflow: visible;
}
#shep-research-nav > .tab-wrapper > .tab-container::after { display: none; }
#shep-research-nav > .tab-wrapper > .tab-container > button[role="tab"] {
  height: auto; min-height: var(--shep-tab-h); line-height: var(--shep-lh-compact); padding: 0 12px; font-size: var(--shep-body-size); font-weight: 400; color: var(--shep-text-2);
  border-top: 0; border-bottom: 3px solid transparent; border-radius: 6px 6px 0 0; overflow: visible;
}
/* A tab under the pointer: a fill and darker text, never a line under it, so
   the selected tab is the only one that reads as selected (N7). */
#shep-research-nav > .tab-wrapper > .tab-container > button[role="tab"]:hover:not([aria-selected="true"]) {
  background: var(--shep-tab-hover-bg); color: var(--shep-text);
}
#shep-research-nav > .tab-wrapper > .tab-container > button[role="tab"][aria-selected="true"] {
  color: var(--shep-tab-selected-text); border-bottom-color: var(--shep-tab-selected-line); font-weight: 600;
}
#shep-research-nav > .tab-wrapper > .tab-container > button[role="tab"]::after { display: none; }
/* The stage hint: plain text, "Stage:" in the muted colour and the stage in
   the body text's strong weight; no control's look (no box, pointer or hover).
   Its words break between them before they would ever run out of the row. */
#shep-research-nav > .tab-wrapper > .shep-stage {
  flex: 0 1 auto; min-width: 0; margin: 0 16px 0 auto; padding: 6px 0 4px; line-height: 1.4;
  font-size: var(--shep-key-size); font-weight: 400; color: var(--shep-muted); text-align: right;
  overflow-wrap: anywhere; cursor: default;
}
#shep-research-nav > .tab-wrapper > .shep-stage > .shep-stage-v {
  font-size: var(--shep-body-size); font-weight: var(--shep-weight-strong); color: var(--shep-text);
}

/* ---------------------------------------------------------------- the compact navigation (LR2i) */
/* **The same navigation, presented compactly** (LR-S2 §2; the shell's `layout()` sets
   ``shep-nav-compact`` while the header has no room for its full form, from that form's own
   widths): one control (``#shep-cnav-btn``) names the area and the page shown, the stage hint beside
   it, and opens the list of every area and page (``#shep-cnav-list``), whose items work the same tab
   buttons. The header is then one grid over the page: the brand, the control and the chips on one
   row while it holds them (the pass's ``shep-cnav-brand-alone`` and ``shep-cnav-chips-alone`` give
   the brand, then the chips, a line of their own where it does not), the open list under them in
   the flow, so it covers nothing, and the page shown in the rest (side by side the frame keeps the
   window's height, LR2g, and the page's row takes what the header leaves). Its sizes are the full
   form's: the 16 px inset, the 36 px least control and the tokens. */
#shep-cnav { display: none; }
#shep-shell.shep-nav-compact {
  display: grid !important; grid-template-columns: auto auto minmax(0, 1fr);
  grid-template-areas: "brand nav chips" "list list list" "page page page";
  grid-template-rows: auto auto minmax(0, 1fr);
}
#shep-shell.shep-nav-compact.shep-cnav-brand-alone {
  grid-template-columns: auto minmax(0, 1fr);
  grid-template-areas: "brand brand" "nav chips" "list list" "page page";
  grid-template-rows: auto auto auto minmax(0, 1fr);
}
#shep-shell.shep-nav-compact.shep-cnav-chips-alone {
  grid-template-columns: auto minmax(0, 1fr);
  grid-template-areas: "brand nav" "chips chips" "list list" "page page";
  grid-template-rows: auto auto auto minmax(0, 1fr);
}
#shep-shell.shep-nav-compact.shep-cnav-brand-alone.shep-cnav-chips-alone {
  grid-template-columns: minmax(0, 1fr);
  grid-template-areas: "brand" "nav" "chips" "list" "page";
  grid-template-rows: auto auto auto auto minmax(0, 1fr);
}
/* The header's ground under every row above the list (a box of the grid's own, no node). */
#shep-shell.shep-nav-compact::before {
  content: ""; grid-column: 1 / -1; grid-row: 1 / list-start;
  background: var(--shep-panel); border-bottom: 1px solid var(--shep-border);
}
#shep-shell.shep-nav-compact > #shep-nav, #shep-shell.shep-nav-compact #shep-cnav { display: contents; }
#shep-shell.shep-nav-compact #shep-nav > .tabitem { grid-area: page; }
#shep-shell.shep-nav-compact #shep-brand {
  grid-area: brand; align-self: center; position: static; height: auto; min-height: var(--shep-row1-h);
  padding: 0 0 0 16px !important; background: none !important;
}
#shep-shell.shep-nav-compact .shep-cnav-bar {
  grid-area: nav; align-self: center; display: flex; flex-wrap: wrap; align-items: center;
  column-gap: 12px; row-gap: 2px; min-width: 0; padding: 5px 0 5px 16px;
}
#shep-shell.shep-nav-compact #shep-chips {
  grid-area: chips; align-self: center; justify-self: end; position: static; height: auto;
  max-width: 100%; padding: 5px 16px !important;
}
/* On a line of its own the chips start on the header's edge (D10), under the control. */
#shep-shell.shep-nav-compact.shep-cnav-chips-alone #shep-chips { justify-self: start; padding-top: 0 !important; }
#shep-shell.shep-nav-compact .shep-chips { flex-wrap: wrap; row-gap: 4px; }
/* **The chips' short words** (`chips.Chip`'s ``short``): the state's words with the chip's mark
   and its ⓘ, the whole words kept for a screen reader (the shared visually hidden box, `.shep-vh`'s),
   still laid out, so the pass reads their width; a short word wraps inside its chip before it
   would run past the line. */
.shep-chip-short { display: none; }
#shep-shell.shep-nav-compact .shep-chip { white-space: normal; }
#shep-shell.shep-nav-compact .shep-chip-short { display: inline; min-width: 0; overflow-wrap: anywhere; line-height: var(--shep-lh-compact); }
#shep-shell.shep-nav-compact .shep-chip-text {
  position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap;
}
/* **The full form's rows, kept laid out and hidden** (sight, pointer, keyboard and assistive
   technology): their tabs stay the ones the list's items work, and the pass reads their widths,
   each tab as wide as its words, in a box that clips them so they widen nothing. */
#shep-shell.shep-nav-compact #shep-nav > .tab-wrapper,
#shep-shell.shep-nav-compact #shep-research-nav > .tab-wrapper {
  position: absolute !important; top: 0; left: 0; width: 1px; height: 1px !important; overflow: hidden;
  visibility: hidden; pointer-events: none;
}
#shep-shell.shep-nav-compact #shep-nav > .tab-wrapper > .tab-container,
#shep-shell.shep-nav-compact #shep-research-nav > .tab-wrapper > .tab-container {
  flex: none !important; width: max-content !important; min-width: max-content !important;
  flex-wrap: nowrap !important; white-space: nowrap;
}
#shep-shell.shep-nav-compact :is(#shep-nav, #shep-research-nav) > .tab-wrapper button[role="tab"] { flex: none !important; }
/* The control: the area's name over the page's, a mark that turns while its list is open; a
   box of the level-1 switch's border and radius, so it reads as the header's own control. */
#shep-shell .shep-cnav-btn {
  display: inline-flex; align-items: center; gap: 12px; min-height: 36px; padding: 3px 12px;
  border: 1px solid var(--shep-border-2); border-radius: 9px; background: #fff; color: var(--shep-text);
  text-align: start; cursor: pointer;
}
#shep-shell .shep-cnav-btn:hover { background: var(--shep-tab-hover-bg); }
#shep-shell .shep-cnav-btn:focus-visible, #shep-shell .shep-cnav-item:focus-visible {
  outline: 2px solid var(--shep-focus-ring) !important; outline-offset: 2px; box-shadow: none;
}
#shep-shell .shep-cnav-words { display: flex; flex-direction: column; min-width: 0; line-height: var(--shep-lh-compact); }
#shep-shell .shep-cnav-area { font-size: var(--shep-key-size); color: var(--shep-muted); }
#shep-shell .shep-cnav-area:empty { display: none; }
#shep-shell .shep-cnav-page { font-size: var(--shep-body-size); font-weight: 600; overflow-wrap: anywhere; }
#shep-shell .shep-cnav-mark {
  flex: none; width: 0.45em; height: 0.45em; margin: 0 0.15em 0.25em; border-right: 1.5px solid currentColor;
  border-bottom: 1.5px solid currentColor; transform: rotate(45deg);
}
#shep-shell .shep-cnav-btn[aria-expanded="true"] .shep-cnav-mark { margin: 0.25em 0.15em 0; transform: rotate(-135deg); }
/* The stage beside the control, in the full form's hint's look: plain text, no control. */
#shep-shell .shep-cnav-stage {
  margin: 0; font-size: var(--shep-key-size); color: var(--shep-muted); line-height: var(--shep-lh-compact); cursor: default;
}
#shep-shell .shep-cnav-stage > .shep-stage-v { font-size: var(--shep-body-size); font-weight: var(--shep-weight-strong); color: var(--shep-text); }
/* The open list, in the flow under the header: the areas, Research's stages and each stage's
   groups side by side while a line holds them, one under another where it does not (the
   browser's wrap); the research area and its stages labels, the items full width of their
   column, the page shown marked by the accent bar, the accent text and the strong weight
   (``aria-current``). */
#shep-shell.shep-nav-compact .shep-cnav-list:not([hidden]) {
  grid-area: list; display: block; padding: 8px 16px 12px; background: var(--shep-panel);
  border-bottom: 1px solid var(--shep-border);
}
#shep-shell .shep-cnav-list ul { list-style: none; margin: 0; padding: 0; }
#shep-shell .shep-cnav-areas { display: flex; flex-wrap: wrap; align-items: flex-start; gap: 8px 32px; }
#shep-shell .shep-cnav-stages { display: flex; flex-wrap: wrap; align-items: flex-start; gap: 4px 24px; }
#shep-shell .shep-cnav-group + .shep-cnav-group { margin-top: 8px; }
#shep-shell .shep-cnav-label, #shep-shell .shep-cnav-sublabel {
  margin: 0; padding: 8px 12px 2px; font-size: var(--shep-key-size); color: var(--shep-muted); line-height: var(--shep-lh-compact);
}
#shep-shell .shep-cnav-label { font-weight: var(--shep-weight-strong); color: var(--shep-text-2); }
#shep-shell .shep-cnav-item {
  display: block; width: 100%; min-height: 36px; padding: 6px 12px; border: 0; border-radius: 6px;
  background: none; color: var(--shep-text-2); font-size: var(--shep-body-size); font-weight: 400;
  line-height: var(--shep-lh-compact); text-align: start; cursor: pointer;
}
#shep-shell .shep-cnav-item:hover:not([aria-current="page"]):not(:disabled) { background: var(--shep-tab-hover-bg); color: var(--shep-text); }
#shep-shell .shep-cnav-item[aria-current="page"] {
  color: var(--shep-tab-selected-text); font-weight: 600; box-shadow: inset 3px 0 0 var(--shep-tab-selected-line);
}
#shep-shell .shep-cnav-item:disabled { color: var(--shep-muted); cursor: default; }

/* ---------------------------------------------------------------- tab panels */
#shep-nav > .tabitem, #shep-research-nav > .tabitem { padding: 0 !important; border: 0 !important; background: none !important; }
#shep-nav > .tabitem > .column, #shep-research-nav > .tabitem > .column { gap: var(--layout-gap); }
#shep-tab-clinical > .column, #shep-tab-settings > .column, #shep-research-nav > .tabitem > .column { padding: 16px; }

/* ---------------------------------------------------------------- in-page segmented control (third style) */
.shep-seg .wrap { display: inline-flex !important; gap: 2px !important; padding: 3px; border: 1px solid var(--shep-grey-200); border-radius: 8px; background: var(--shep-grey-50); }
.shep-seg .wrap label { border: 1px solid transparent !important; border-radius: 6px !important; background: none !important; box-shadow: none !important; padding: 5px 12px !important; font-size: var(--shep-body-size); font-weight: 400; }
.shep-seg .wrap label { color: var(--shep-text-2) !important; }
.shep-seg .wrap label.selected { background: #fff !important; border-color: var(--shep-grey-200) !important; box-shadow: 0 1px 2px rgba(20,24,40,.12) !important; font-weight: 600; color: var(--shep-text) !important; }
.shep-seg .wrap label span { color: inherit !important; }
.shep-seg .wrap label input { position: absolute; opacity: 0; width: 1px; height: 1px; }
/* One row while its box holds it (M5-3: the candidate details' "Paths 5" wrapped onto a
   second row at 1536 x 760). The segments are grid columns sized up to their text: when
   the row is short of room, a label wraps at its spaces inside its segment, never
   narrower than its longest word, and none is cut (LR3b, RV-B2: Models' "Recorded
   results · 1 (1 where …" ended in an ellipsis 6 to 15 px past a 320 px window;
   LR-S2 hides no words). Where even that row is wider than its box, one label a line
   (the narrow form below). */
.shep-seg .wrap {
  display: inline-grid !important; grid-auto-flow: column; grid-auto-columns: minmax(min-content, max-content);
  max-width: 100%; box-sizing: border-box;
}
.shep-seg .wrap label { min-width: 0 !important; }
.shep-seg .wrap label span { margin-left: 0 !important; white-space: normal; }
/* A segment whose labels stay whole (`SEG_WHOLE`): one row while it fits, never a label split.
   **Every segment's narrow form**: where its narrowest row (a splitting segment's labels at their
   longest words, a whole one's labels whole) is wider than its box, the layout pass marks it
   narrow (as a choice group) and it stands one label a line, never one alone under the others,
   never past its box (LR3b finish, RV-M2: Diagnosis' candidate details, four labels, ran 77 to
   165 px past a 200 to 288 px box). */
.shep-seg.__SEG_WHOLE__ .wrap { display: inline-flex !important; flex-wrap: nowrap !important; }
.shep-seg[__NARROW__] .wrap { display: inline-flex !important; flex-direction: column !important; align-items: stretch !important; }
/* In a bar's group it keeps its labels' width, so the group moves to the next line whole before a
   label would end in an ellipsis (LR3b: Models' Order read "New…" / "By fa…" at 1550 x 830 once
   the page's own no-shrink row was deleted); in a line narrower than it, one label a line (above). */
.shep-bar > .shep-grp > :is(fieldset.shep-seg.__SEG_WHOLE__, .form:has(> fieldset.shep-seg.__SEG_WHOLE__)) {
  flex: none !important; width: auto !important; max-width: 100%;
}

/* ---------------------------------------------------------------- primary buttons */
/* White text on every primary button at a contrast of at least 4.5:1, at rest
   and on hover (the Soft theme's indigo-500 is 4.47:1 and its hover indigo-400
   2.98:1). A disabled primary button is grey with grey text, never a faded
   accent: it reads as off, and its words stay readable. */
.gradio-container {
  --button-primary-background-fill: var(--shep-accent);
  --button-primary-background-fill-hover: var(--shep-accent-600);
  --button-primary-border-color: var(--shep-accent);
  --button-primary-border-color-hover: var(--shep-accent-600);
  --button-primary-text-color: #ffffff;
  --button-primary-text-color-hover: #ffffff;
}
/* One disabled look for every button, primary, secondary or stop (M5-3: Gradio
   fades a disabled secondary button to half opacity, so beside a grey primary
   one a second style read as "almost enabled"). */
.gradio-container button.primary:disabled, .gradio-container button.secondary:disabled, .gradio-container button.stop:disabled {
  background: var(--shep-grey-50) !important; border-color: var(--shep-grey-200) !important;
  color: var(--shep-grey-600) !important; opacity: 1 !important; filter: none !important; box-shadow: none !important;
  cursor: not-allowed;
}

/* ---------------------------------------------------------------- field labels and checkboxes */
/* A field's label (HPO terms, Patient ID, Workspace) is plain 14 px / 600 text,
   never a chip (the WebUI skill's §3: the Soft theme drew it as a tinted pill,
   indigo-500 on indigo-100 at 3.63:1, which reads as a tag or a button): no
   fill, no padding, the body text's colour, at least 4.5:1 on every surface a
   field sits on. A component's corner label (``block-label``, a plot's or a
   file's) stays the theme's chip, its text at least 4.5:1 on it. An
   unchecked checkbox's border is what shows it is there: at least 3:1 against
   its fill and what is around it (WCAG 1.4.11; the theme's grey-100 is 1.1:1,
   and its hover grey-300 1.4:1). A field's info= line (a state set at runtime,
   such as the Reference cohort select's "…: cannot be read: …", travels there)
   and a placeholder are text too: the theme's subdued grey (#9ca3af) is 2.54:1
   on white; the secondary text and the muted token are 8.9:1 and 6.1:1.

   **A chosen radio** (Training's Device, Fine-tune's Graph backbone) is a form
   option, not navigation (R-20): its label is tinted with an accent border,
   its text the body colour and its dot filled in the accent, never the
   level-1 switch's solid accent fill with white text (the theme's chosen fill
   was 4.47:1, and the accent made it the switch's exact look).

   **A field's box** (R-8): text, number and text-area inputs and every select
   have a 1 px border in the control token, 4.3:1 on white (the theme's was
   0 px, #f9fafb, 1.05:1), darker on hover, the focus token when focused; no
   shadow. A select's border is on its wrap (`.wrap` around `.wrap-inner`:
   Gradio 6.30 draws it in its own grey, #e5e7eb, by a rule as specific as a
   two-class one, so these name ``body`` too), and a text box drawn without a
   container (Training's Run name) gets the same border Gradio gives one in a
   container. */
.gradio-container {
  --block-title-text-color: var(--shep-label-color);
  --block-title-background-fill: transparent;
  --block-title-padding: 0;
  --block-title-radius: 0;
  --block-title-text-size: var(--shep-label-size);
  --block-title-text-weight: var(--shep-label-weight);
  --block-label-text-color: var(--shep-accent-text);
  --checkbox-border-color: var(--shep-grey-500);
  --checkbox-border-color-hover: var(--shep-accent);
  --checkbox-border-color-focus: var(--shep-focus-ring);
  --checkbox-border-color-selected: var(--shep-accent);
  --checkbox-background-color-selected: var(--shep-accent);
  --checkbox-label-border-width: 1px;
  --checkbox-label-border-color: var(--shep-grey-200);
  --checkbox-label-border-color-selected: var(--shep-accent);
  --checkbox-label-background-fill-selected: var(--shep-accent-50);
  --checkbox-label-text-color-selected: var(--shep-text);
  --block-info-text-color: var(--shep-text-2);
  --input-placeholder-color: var(--shep-muted);
  --body-text-color-subdued: var(--shep-text-2);
  --input-border-width: 1px;
  --input-border-color: var(--shep-control-border);
  --input-border-color-hover: var(--shep-control-border-hover);
  --input-border-color-focus: var(--shep-focus-ring);
  --input-shadow: none;
  --input-shadow-focus: 0 0 0 1px var(--shep-focus-ring);
}
body .gradio-container .wrap:has(> .wrap-inner),
body .gradio-container :is(input[type=text]:not([role=combobox]), input[type=number], input[type=password], textarea) {
  border: var(--input-border-width) solid var(--input-border-color); box-shadow: none;
}
body .gradio-container .wrap:has(> .wrap-inner):hover,
body .gradio-container :is(input[type=text]:not([role=combobox]), input[type=number], input[type=password], textarea):hover {
  border-color: var(--input-border-color-hover);
}
body .gradio-container .wrap:has(> .wrap-inner):focus-within,
body .gradio-container :is(input[type=text]:not([role=combobox]), input[type=number], input[type=password], textarea):focus {
  border-color: var(--input-border-color-focus); box-shadow: var(--input-shadow-focus);
}
/* **A select's option list is drawn only while the focus is in its select** (G1, LR2g): Gradio
   6.30's Dropdown opens its list when the real Tab focuses it and keeps it drawn after Tab has
   left (reproduced in a bare Gradio app: its input still says ``aria-expanded="true"``), so the
   list stayed drawn over what lies under it until the select was focused and left again. The list (Gradio's ``.options``, beside
   ``.wrap-inner`` in the select's ``.wrap``) is not drawn while the focus is outside the select:
   no value, choice or event changes and the focus stays where Tab put it; focused again, the
   select draws its list as Gradio does on focus. A pick by the pointer keeps the focus in the
   select (Gradio's options take no focus on ``mousedown``), so the list is there to click. */
.gradio-container .wrap:has(> .wrap-inner):not(:focus-within) > .options { display: none; }
/* **A disabled field looks off** (a read-only viewer's Settings,
   NEW-settings-datasets-footer-3): a disabled text box, number box or select
   is grey with grey text and a light border, a disabled checkbox or radio
   grey (a checked one grey filled, its mark kept), and its words grey, so it
   never reads as one that can be changed (WCAG 1.4.11 exempts an inactive
   control's border; its text stays at 4.5:1). Hover changes nothing: Gradio
   6.30's own hover rule (.gradio-style input[type=checkbox]:hover, and
   radio's) ignores disabled, so it would turn the accent like an enabled one. */
.gradio-container input:not([type=checkbox]):not([type=radio]):disabled, .gradio-container textarea:disabled {
  background-color: var(--shep-disabled-bg) !important; border-color: var(--shep-disabled-border) !important;
  color: var(--shep-disabled-text) !important; -webkit-text-fill-color: var(--shep-disabled-text) !important;
  cursor: not-allowed;
}
body .gradio-container .wrap:has(> .wrap-inner input:disabled),
body .gradio-container .wrap:has(> .wrap-inner input:disabled):hover {
  background-color: var(--shep-disabled-bg); border-color: var(--shep-disabled-border);
}
.gradio-container input[type=checkbox]:disabled:not(:checked), .gradio-container input[type=radio]:disabled:not(:checked),
.gradio-container input[type=checkbox]:disabled:not(:checked):hover,
.gradio-container input[type=radio]:disabled:not(:checked):hover {
  border-color: var(--shep-disabled-border); background-color: var(--shep-disabled-bg); cursor: not-allowed;
}
.gradio-container input[type=checkbox]:disabled:checked, .gradio-container input[type=radio]:disabled:checked,
.gradio-container input[type=checkbox]:disabled:checked:hover, .gradio-container input[type=radio]:disabled:checked:hover {
  border-color: var(--shep-disabled-text); background-color: var(--shep-disabled-text);
}
.gradio-container label:has(> input[type=checkbox]:disabled), .gradio-container label:has(> input[type=radio]:disabled) {
  color: var(--shep-disabled-text); cursor: not-allowed;
}

/* ---------------------------------------------------------------- shared pieces */
.shep-muted { color: var(--shep-muted); }
.shep-note { font-size: var(--shep-key-size); color: var(--shep-muted); max-width: var(--shep-measure); }
/* A note in a span (beside a button) keeps the measure too: as an inline box it took none. */
span.shep-note { display: inline-block; }
.shep-note p { font-size: var(--shep-key-size); }
.shep-sep { color: var(--shep-border-2); }
/* A fact of a " · " chain (`renderers.chain_html`): one unit, moved to the next line whole where
   its line cannot hold it, wrapped inside only when it is wider than a line (L7 SW-LK7). */
.shep-fact { display: inline-block; max-width: 100%; }
/* What a line never parts (`renderers.bound_html`: a count and its unit, a date and its time, a
   short parenthesis): one unit the same way, so a narrow box never cuts or overflows it. */
.shep-unit { display: inline-block; max-width: 100%; }
/* A unit draws the line its text is decorated with: no decoration is drawn into an inline block,
   so a link's underline stopped where its place began ("Choose one in" underlined, "Settings ›
   Data locations" not; the sweep's L7 check, K1). It takes the decoration of the element it
   stands in, a link's hover thickness included. */
.shep-fact, .shep-unit { text-decoration: inherit; }
/* A multiselect's chosen chips (Gradio's ``.token``) break at their words' spaces only, never inside a
   word (its own ``word-break: break-word`` broke a result's fingerprint inside at 320 CSS px:
   LR3b, DR-6); a word wider than the chip still wraps rather than run past it. */
.gradio-container .token { word-break: normal !important; overflow-wrap: break-word !important; }
/* A separator the line breaks after is not drawn (the shell's layout pass marks it; its box stays,
   so nothing moves): a line neither starts nor ends with " · " (the sweep's L7, SW-LK2, SW-LK7). */
.shep-sep[data-shep-end] { visibility: hidden; }
/* A workspace's marks ("synthetic", the record's state; `renderers.dataset_marks_html`) move as one
   group, wrapping inside only where a line cannot hold them, on every page (Test's chips parted on
   two lines, Fine-tune's did not, Training kept its own copy of this rule). */
.shep-ds-marks { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 4px 6px; vertical-align: middle; }
.shep-nowrap { white-space: nowrap; }
/* A name drawn in pieces (`renderers.name_pieces_html`): a line breaking only before the name's
   own separators (its <wbr>), never after a hyphen (`renderers._piece_html` draws a hyphen with
   the character after it as one nowrap span), and a piece wider than its box broken inside as
   the last resort, never drawn past it (LR2a: the pieces were nowrap bars). */
.shep-brk { overflow-wrap: break-word; }
.shep-w600 { font-weight: 600; }
.shep-sub { font-size: var(--shep-key-size); color: var(--shep-text-2); }
.shep-num { text-align: right !important; font-variant-numeric: tabular-nums; }
.shep-vh { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
.shep-fpk { color: var(--shep-text-2); }
.shep-fpv { font-family: var(--shep-mono) !important; font-weight: 600; color: var(--shep-text); font-size: var(--shep-key-size); }
.shep-full { font-family: var(--shep-mono) !important; font-size: var(--shep-key-size); overflow-wrap: anywhere; word-break: break-all; }
.shep-tag {
  display: inline-flex; align-items: center; gap: 4px; height: 24px; padding: 0 8px; border-radius: 999px;
  font-size: var(--shep-key-size); white-space: nowrap; border: 1px solid var(--shep-border-2); background: #fff; color: var(--shep-text-2);
  vertical-align: middle;
}
.shep-tag-amber { background: var(--shep-amber-50); border-color: var(--shep-amber-300); color: var(--shep-amber-800); }
.shep-tag-ok { background: var(--shep-green-50); border-color: var(--shep-green-200); color: var(--shep-green-800); }
.shep-tag-grey { background: var(--shep-grey-50); border-color: var(--shep-grey-200); color: var(--shep-grey-800); }
.shep-tag-accent { background: var(--shep-accent-50); border-color: var(--shep-accent-100); color: var(--shep-accent-text); }
.shep-tag-red { background: var(--shep-red-50); border-color: var(--shep-red-200); color: var(--shep-red-700); }
.shep-amber-t { color: var(--shep-amber-800); }
/* The one status indicator (`renderers.status_mark`, the WebUI skill's §6):
   the state's colour, its shape (hidden from a screen reader) and its word,
   in the weight of the text around it. */
.shep-st-ok { color: var(--shep-status-ok); }
.shep-st-neutral { color: var(--shep-status-neutral); }
.shep-st-warn { color: var(--shep-status-warn); }
.shep-st-error { color: var(--shep-status-error); }
.shep-st-info { color: var(--shep-status-info); }
/* The shape is inline, never an atomic box: a line may break after an atomic inline whatever
   follows it, so a line parted "●" from "verified" (the sweep's L7, SW-LK7); inline, with the no-break
   space after it (`renderers.MARK_SPACE`), its word starts on its line. */
.shep-st-shape { display: inline; margin-right: 4px; font-size: var(--shep-body-size); line-height: 1; }
.shep-st > .shep-spinner { margin-right: 6px; }
/* The space between the shape and the word (`renderers.MARK_SPACE`): in the text, so a copy reads
   "○ Saved", of no width, so the shape's margin draws the gap as before. In a chip the shape, space
   and word are one inline run (`shep-st-in`), so the tag's flex gap is the shape's margin. */
.shep-st-sp { font-size: 0; }
.shep-st-chip .shep-spinner { margin-right: 4px; }
/* **A reason** (why a control is off, what a list cannot show): text in one flow, never a row of
   columns (M5: as a flex box its text and each element in it were columns of their own), at the
   measure, start-aligned. Led by a mark hidden from a screen reader (a lock, a status shape), the
   mark keeps a column of its own and every line of the words starts on one edge: the mark and
   one element of words after it (`data_locations.reason_line`, `renderers.phrase_line`), as every
   producer draws it. Both columns are as wide as what they hold (the words' at most the line): an
   ``auto`` mark column took the room the words left, so on a line wider than them the words
   started far from their mark (74 px on Fine-tune, 209 px on Test), and a page's own
   ``justify-content`` still places the pair. */
.shep-reason {
  display: block; font-size: var(--shep-key-size); color: var(--shep-text-2); line-height: var(--shep-lh-prose);
  max-width: var(--shep-measure); text-align: start;
}
.shep-reason:has(> :first-child[aria-hidden="true"]) {
  display: grid; grid-template-columns: max-content minmax(0, max-content); column-gap: 6px; align-items: baseline;
}
.shep-reason:has(> :first-child[aria-hidden="true"]) > :not(:first-child) { grid-column: 2; }
/* A neutral reason (a refusal, a state not read) is a reason line like every other, in the
   neutral text colour: no filled box of its own (one container per region; it was the one boxed
   reason, beside Models' and Diagnosis' Load). */
.shep-reason-grey { color: var(--shep-grey-800); }
.shep-notice { border-radius: 6px; padding: 8px 10px; font-size: var(--shep-key-size); max-width: var(--shep-measure); }
.shep-notice-amber { border: 1px solid var(--shep-amber-300); border-left: 4px solid var(--shep-amber-600); background: var(--shep-amber-50); color: var(--shep-amber-800); }
.shep-notice-red { border: 1px solid var(--shep-red-200); border-left: 4px solid var(--shep-red-700); background: var(--shep-red-50); color: var(--shep-red-700); }
.shep-touch-lost { margin-top: 4px; }
.shep-warn { color: var(--shep-amber-800); margin: 0 0 6px; }
/* A mark is one unit in its border: never drawn over two lines inside it (the sweep's L7 check, D5:
   Datasets' "serving reads this workspace" took two lines in one border at 1366 x 768); its cell
   wraps round it. */
.shep-mark { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: var(--shep-key-size); line-height: 1.4; margin: 1px 4px 1px 0; white-space: nowrap; }
.shep-mark-serve { background: var(--shep-accent-50); border: 1px solid var(--shep-accent-100); color: var(--shep-accent-text); font-weight: 400; }
.shep-btn { height: 32px; padding: 0 12px; border-radius: 8px; border: 1px solid var(--shep-border-2); background: #fff; font-size: var(--shep-key-size); cursor: pointer; }
/* Words kept in groups: a line breaks between groups, never leaving a word or
   two of a group alone on a line (`renderers.word_groups`); a group wider than
   its line still wraps inside itself. */
.shep-wg { display: inline-block; max-width: 100%; }
/* A select's value longer than its box ends in an ellipsis, and the shell's
   head script gives it its whole value as its title (the layout rule's
   titled ellipsis), on every page. */
.gradio-container .wrap-inner input[role="combobox"] { text-overflow: ellipsis; }
/* An accordion's ▼ turns in a square box, so turned it stays inside its header
   (M5-3: a turned glyph, taller than wide, spilled 3 px past the button). */
.gradio-container button.label-wrap > .icon {
  flex: none; display: inline-flex !important; align-items: center; justify-content: center;
  width: 22px; height: 22px; line-height: 1;
}
/* Its direction (R-31): Gradio 6.30 turns its ▼ 90° clockwise when closed, so
   it pointed left (◀). Closed it points right (▸), open down (▾), on every
   accordion: the turn is set here over Gradio's inline one. */
.gradio-container button.label-wrap > .icon { transform: rotate(-90deg) !important; }
.gradio-container button.label-wrap.open > .icon { transform: none !important; }
/* Its mark by its title (R-WIDTH, the owner's D12): within 1em after the words, as "Details ›"
   reads, never across the panel; the whole title row stays the one button that toggles it. One
   choice for the app. */
.gradio-container button.label-wrap { justify-content: flex-start !important; gap: 8px !important; }

/* **Widths by role** (R-WIDTH): the class on a field's block sets its box's width by what it
   holds; the block keeps its cell, so white space beside a short field is fine. A number is at
   most its token wide (and its padding and border); a name at most its token; a path and a search
   grow with their container from their floor (a floor never wider than the container). */
.shep-w-num :is(input[type=number], input[type=text]) {
  max-width: calc(var(--shep-w-num) + 2 * var(--input-padding, 10px) + 2 * var(--input-border-width, 1px));
}
.shep-w-name :is(input[type=text], textarea) {
  max-width: calc(var(--shep-w-name) + 2 * var(--input-padding, 10px) + 2 * var(--input-border-width, 1px));
}
.shep-w-path, .shep-w-search { min-width: min(var(--shep-w-grow-min), 100%) !important; }
/* Their grow is along a row's line (a row, a bar, a bar's group, or the form Gradio wraps a row's
   fields in, whose direction is its row's): in a column a flex basis is a height, and a path box
   stood 24ch tall (the L8 close; lane T put its path in a row to avoid it). The container part
   counts for nothing (``:where``), so the role keeps its weight against a row's own rules. */
:where(.row, .shep-bar, .shep-grp, :is(.row, .shep-bar, .shep-grp) > .form) > :is(.shep-w-path, .shep-w-search) {
  flex: 1 1 var(--shep-w-grow-min) !important;
}

/* **A field row** (D03, the WebUI ledger's UI-03): labelled fields with an action beside them
   (Fine-tune's base picker, Training's Continue drawer, Test's Run, the Diagnosis load drawer's
   head). Gradio 6.30 draws a field as a padded block whose last line is its box, its label and any
   info line above it, so every item lines up on the boxes: each block draws its box at its
   bottom (two fields with different labels or info lines still line up; their form wrapper keeps
   its stretch), an action button is the box's height and stands on the box's bottom line (an
   icon-only one, ``shep-icon-btn``, a square of it), and words or another control beside a field
   (``shep-field-aside``) end on the box's bottom, a line of words centred on it. A wrapped row
   keeps the button beside the last box. A region that draws its blocks denser sets
   ``--shep-field-pad-b`` with its padding, so the two never drift apart. */
.shep-field-row { align-items: flex-end !important; flex-wrap: wrap !important; gap: 8px 12px !important; }
.shep-field-row > .form > .block:not(fieldset), .shep-field-row > .block:not(.shep-field-aside, fieldset) {
  display: flex !important; flex-direction: column !important; justify-content: flex-end !important;
}
.shep-field-row > .form > .block > .container { flex: none !important; }
/* A choice group is no column: its title and its ⓘ are its own children, on one line (a column put
   them on two); it stands on the boxes' bottom line as a whole. */
.shep-field-row > .form > fieldset.block, .shep-field-row > fieldset.block { align-self: flex-end !important; }
.shep-field-row > button {
  align-self: flex-end !important; flex: none !important; width: auto !important; min-width: max-content !important;
  height: auto !important; min-height: var(--shep-field-box-h) !important; margin: 0 0 var(--shep-field-pad-b) !important;
  padding: 0 14px !important;
}
.shep-field-row > button.shep-icon-btn { min-width: var(--shep-field-box-h) !important; width: var(--shep-field-box-h) !important; padding: 0 !important; }
.shep-field-row > .shep-field-aside {
  align-self: flex-end !important; flex: none !important; width: auto !important; margin: 0 0 var(--shep-field-pad-b) !important;
  min-height: var(--shep-field-box-h); display: flex !important; align-items: center;
}
.shep-field-row > .shep-field-aside > .html-container { display: flex; align-items: center; }
/* Words beside a field row's last control (``shep-beside``: why its controls are off, said once after
   them) end on the boxes' bottom line, a line of words centred on it, as an aside's do; on a line of
   their own (the shared pass's mark) they start the row's next line. */
.shep-field-row > .shep-beside {
  align-self: flex-end !important; margin: 0 0 var(--shep-field-pad-b) !important;
  min-height: var(--shep-field-box-h); justify-content: center !important;
}
/* **Run → Checkpoint, the one arrangement** (`model_list.pair_row`: Fine-tune's parent, Test's model):
   the two selects side by side while the row holds both at their basis, one under the other where
   it does not (they wrap: no window size decides it), each never under a select's floor; the
   listing's reload on the last box's line, then the words that say why. */
.shep-pair-row > .form { flex: 1 1 14rem !important; min-width: min(14rem, 100%) !important; flex-wrap: wrap !important; }
.shep-pair-row > .form > .block { flex: 1 1 18rem !important; min-width: min(14rem, 100%) !important; }
/* A checkbox beside a field keeps its words' width, never wider than the row (``fit-content``), and
   a select's chosen chips set its least width (a chip breaks at its spaces only): the row then
   wraps the checkbox under the select where one line cannot hold both, never cutting either (LR3b
   review, RV-B3: at 320 CSS px Compare's "Differences only" read "Differen" in a 78 px box that
   scrolled sideways, and the chosen chips ran under the select's edge). */
.shep-field-row > .form > .block:has(> label.checkbox-container) { min-width: fit-content !important; }
.shep-field-row > .form > .block:has(.token) { min-width: min-content !important; }
/* **A multiselect keeps room to type a choice** beside its chosen chips: its own text box (Gradio's
   ``.secondary-wrap``, the box and its ▼) keeps the text box's floor (``--shep-input-floor``) and
   2rem for the ▼, and where the chips' last line leaves it less, it takes the next line, never
   narrower than its words' room (LR3b, N1: Compare's chooser left it 7.9 "0" wide at 1050 x 1100
   with two results chosen). */
.gradio-container .wrap-inner:has(> .token) > .secondary-wrap { min-width: min(calc(var(--shep-input-floor) + 2rem), 100%) !important; }

/* panels */
.shep-panel { background: var(--shep-panel) !important; border: 1px solid var(--shep-border) !important; border-radius: 10px !important; padding: 0 !important; gap: 0 !important; overflow: hidden; flex-wrap: nowrap !important; }
.shep-panel > .block, .shep-panel > .form { border: 0 !important; box-shadow: none !important; }
/* A panel's header keeps its own height: in a panel's column it never shrinks under its words (a
   drawer's header was squeezed at 1366 x 768). */
.shep-panel-hd { display: flex; align-items: center; gap: 10px; padding: 11px 16px; flex-wrap: wrap; border-bottom: 1px solid var(--shep-border); min-height: 48px; flex: none !important; }
.shep-panel-hd h2 { font-size: var(--shep-title-size); font-weight: 600; margin: 0; line-height: 1.3; }
.shep-panel-right { margin-left: auto; color: var(--shep-text-2); font-size: var(--shep-key-size); }
.shep-panel-bd { padding: 14px 16px; display: flex; flex-direction: column; gap: 12px; }
.shep-panel-ft { padding: 12px 16px !important; border-top: 1px solid var(--shep-border); align-items: center !important; gap: 12px !important; flex-wrap: wrap !important; }
/* A panel's footer keeps its own height: its body takes the room the panel has left (a footer
   drawn as a column grew with it, Fine-tune's Start row to 111 px). */
.shep-panel > .shep-panel-ft { flex: none !important; }
/* **Words beside a control only while they are one line** (the skill's §2: only a one-line
   relation sits beside the control it explains; anything longer takes a line of its own under
   it): in a wrapping row, the words (``shep-beside``) are as wide as their one line, so a row
   that cannot hold them and the control on one line puts them on the next line, from the row's
   start, never a column of two or three lines beside the button. ``shep-beside-row`` is such a
   row (a form's "Set by you" line and Reset to reference). */
.shep-beside-row { flex-wrap: wrap !important; align-items: baseline !important; gap: var(--shep-space-2) var(--shep-space-3) !important; }
.shep-beside-row > button { flex: none !important; width: auto !important; min-width: 0 !important; max-width: 100%; }
.shep-beside { flex: 1 1 max-content !important; min-width: 0 !important; }
/* Words that would stand beside the control on two lines or more (their sentence longer than the
   measure that caps it, in a row wide enough to hold the measure and the control: 2560 px) take
   the row's next line: the shell's layout pass marks them (``data-shep-own-line``). **Any wrapping row is such
   a row** (LR2c): words of the shared kind (``shep-beside``), the last item after the control
   they explain, in a panel's foot, a bar, a group or a ``gr.Row``, give way alike, with no row
   class of a page's own (the pass measures every one). */
.shep-beside-row > .shep-beside[data-shep-own-line],
:is(.row, .shep-bar, .shep-grp, .shep-panel-ft) > .shep-beside[data-shep-own-line] { flex-basis: 100% !important; }
/* **An action foot** (LR3c's finish, 2026-12-08; PLAN's DR-8): a panel's foot that is a bar
   (``shep-panel-ft shep-bar``) holds the act and its words as one group (Go or Cancel, then
   ``shep-beside``), and Close, navigation only, in a group of its own after it, so nothing stands
   between a control and its words and the groups give way whole. The words sit on their
   control's middle while one line holds both (a group's items meet at their foot), and a line
   with nothing to say takes no room of its own (`SAYS_NOTHING`). */
.shep-grp > .shep-beside { align-self: center !important; }
.shep-beside .shep-reason { margin: 0; }
.block.shep-html.shep-beside__SAYS_NOTHING__ { display: none !important; }
/* **R-WIDTH: a button is its words' width, full width only as the single action of an area no
   wider than its fields** (the owner's D12 of 2026-11-24: "whether a button is full width depends
   on its action area"): in a row (a panel's footer, a bar and a bar's group are rows) or a column,
   an action never takes the room its area has left (Gradio grows a button with its row and
   stretches it in a column), and its words stay on one line (the row wraps whole actions). The
   area the shell's layout pass marks (``data-shep-span``: one action with nothing beside it and
   no field in the area, no wider than its panel's widest field; never a group) is spanned by its
   action, as a form's one action under its fields is. The default is the least specific rule
   (``:where``), so a role's own size still applies (an icon-only button's square,
   ``shep-icon-btn``; a field row's button). **A button wraps at its spaces only when no line of
   its own holds it** (LR2c, the PLAN's R1: ``nowrap`` and a ``max-content`` floor left a button
   wider than its line with no next step, cut by its panel at 320 CSS px and under 200 % text):
   its basis is its words' one line, so a wrapping row moves it whole to the next line first, and
   only a line narrower than its words (``max-width``) makes them wrap, never past its box. */
.gradio-container :where(.row, .column, .shep-panel-ft, .shep-bar, .shep-grp) > :where(button.lg, button.md, button.sm) {
  flex: none !important; width: auto !important; min-width: 0 !important; max-width: 100%;
  white-space: normal; overflow-wrap: break-word;
}
.gradio-container :where(.column:not(.row)) > :where(button.lg, button.md, button.sm) { align-self: flex-start; }
.gradio-container [data-shep-span] > :is(button.lg, button.md, button.sm),
.gradio-container [data-shep-span] > .column > :is(button.lg, button.md, button.sm) {
  flex: 1 1 auto !important; width: 100% !important; min-width: 0 !important; align-self: stretch;
}
/* A column in a row that only wraps one action (the layout pass's ``data-shep-wrap``: no field,
   nothing else in its flow, the row not spanned) is its action's width, so the row's actions
   stand together (the L8 close: Run Diagnosis stood a 230 px hole away from Clear). */
.gradio-container .row > .column[data-shep-wrap] { flex: none !important; width: auto !important; }
.shep-intro { padding: 12px 16px 0; margin: 0; font-size: var(--shep-key-size); color: var(--shep-text-2); }
.shep-card { border: 1px solid var(--shep-border); border-radius: 8px; background: #fff; }
.shep-card-hd .shep-muted { font-weight: 400; font-size: var(--shep-key-size); }
.shep-card-hd { padding: 9px 12px; border-bottom: 1px solid var(--shep-border); font-weight: 600; font-size: var(--shep-body-size); }
/* The one key-value summary list (`renderers.summary_list`, the skill's §4): a
   dl, its key column 8 to 12em (a longer key wraps), keys at 14 px, values at
   15 px (a region that sets its own text size, the Continue drawer's dense
   check at 14 px, sets its lists' values with it); no border of its own (one
   container level per region). */
.shep-kv { display: grid; grid-template-columns: fit-content(12em) minmax(0, 1fr); gap: 6px 14px; font-size: var(--shep-body-size); align-items: baseline; margin: 0; }
.shep-kv > dt, .shep-kv > dd { margin: 0; }
.shep-kv:not(.shep-kv-2) > .shep-k { min-width: 8em; }
.shep-kv > .shep-k { font-size: var(--shep-key-size); overflow-wrap: anywhere; }
.shep-kv > .shep-v { min-width: 0; overflow-wrap: anywhere; }
.shep-card .shep-kv { padding: 10px 12px; }
.shep-kv-2 { grid-template-columns: max-content max-content max-content max-content; }
/* **A list too narrow for a key beside a readable value draws each key above its value** (the
   design review of LR2, DR-4, 2026-12-08; the design brief's stance 6: a row grows rather than a
   value squeezed to a word a line): the list is its own size container, so its own width decides,
   never the window's or a page's; under `KV_STACK_BELOW` every key and value spans the list, the
   value on the key's edge. A declared form of the one list, as a stacked group is, so a page's
   own key column (Datasets' 10em and 11em) gives way to it too. */
.shep-kv { container-type: inline-size; }
@container (max-width: __KV_STACK_BELOW__) {
  .shep-kv > dt, .shep-kv > dd { grid-column: 1 / -1; }
  .shep-kv:not(.shep-kv-2) > .shep-k { min-width: 0; }
  .shep-kv > dd + dt { margin-top: var(--shep-space-1); }
}
/* A summary list's "Details ›" (`renderers.model_spec_html`): one level, its
   body under it, never a disclosure inside another nor a bordered box. Its label is as wide
   as its words and wraps only where its box is narrower: a label built from data never sets
   its column's width (the sweep's L7, SW-LK3: Datasets' "Not admitted: Gene,
   Patients-like-me ›" made the Measurements column 280 px, the versions table scrolled
   sideways and the chevron was cut). */
.shep-more > summary { cursor: pointer; color: var(--shep-accent-text); width: fit-content; max-width: 100%; min-height: 24px; line-height: 1.5rem; list-style: none; }
.shep-more > summary::-webkit-details-marker { display: none; }
.shep-more > summary:hover { text-decoration: underline; }
/* Keyboard focus on every button, link and disclosure (Gradio's buttons, an
   accordion's head, a link-styled button, an icon Copy, a "Details ›"): the
   focus token's 2 px ring, never the browser's own (`outline: auto`, in no
   token: a faint grey ring on the accent buttons). At no specificity, so a
   control with a ring of its own (a tab, a table row, the ⓘ) keeps it (R-52, D08). */
:where(button, a[href], summary):focus-visible { outline: 2px solid var(--shep-focus-ring); outline-offset: 2px; }
.shep-more > .shep-kv { gap: 2px 12px; }
/* A form's one line on what the operator set (`training_console.set_by_line_html`: the
   Training base form's and the Fine-tune page's), and a value Start would refuse. */
.shep-setby p { margin: 0; font-size: var(--shep-key-size); color: var(--shep-text-2); overflow-wrap: anywhere; }
.shep-setby p.shep-amber-t { margin-top: 4px; color: var(--shep-amber-800); }
.shep-setby .shep-more { margin-top: 2px; font-size: var(--shep-key-size); }
.shep-setby-kv { font-size: var(--shep-key-size); }
/* A digest row (`renderers.summary_list`'s wide rows): its label on a line of
   its own over the whole list, its full value with an icon-only Copy on the
   line under it. */
.shep-kv > .shep-kv-wide { grid-column: 1 / -1; min-width: 0; }
.shep-kv > .shep-k.shep-kv-wide { font-size: var(--shep-key-size); font-weight: 600; margin-bottom: -4px; }
.shep-kv > .shep-v.shep-kv-wide { display: flex; flex-wrap: wrap; align-items: center; gap: 2px 8px; }
.shep-kv > .shep-v.shep-kv-wide > code.shep-full { flex: 0 1 auto; min-width: 0; }
/* A list that is a wide row's value (a record's relations, `renderers.relations_html`) takes
   the row's whole room: as a flex item sized by its content, the list, its own size container,
   was as wide as an empty list, the gap between its columns (UI-A, the GB10 trial of 2026-12-17:
   14 of 720 px, so it stacked and broke its states a few letters a line). */
.shep-kv > .shep-v.shep-kv-wide > .shep-kv { flex: 1 1 100%; }
.shep-k { color: var(--shep-text-2); }
/* A summary list among a form's fields (`renderers.FIELD_ROWS`): its keys are
   the form's field labels (R-16, one label style per page). */
.shep-kv.shep-kv-field > .shep-k { font-size: var(--shep-label-size); font-weight: var(--shep-label-weight); color: var(--shep-label-color); }
/* A record's relations (`renderers.relations_html`): a list of its own whose
   key column takes a relation's whole name on one line, up to 32em, and whose
   state keeps its room beside it: the state column is never narrower than the
   state's longest word ("applicable", "● Verified": the shape is tied to its
   word, `renderers.MARK_SPACE`), the state broken only between its words, and
   the two columns share what is left equally until the state stands on one
   line, so a long name wraps at its spaces before a state is squeezed (UI-A,
   the GB10 trial of 2026-12-17: beside a 32em name a state column of no floor
   broke "Verified" a few letters a line). Under `KV_STACK_BELOW` the list draws
   each name above its state, as every summary list does. */
.shep-kv.shep-kv-rel { grid-template-columns: fit-content(32em) minmax(min-content, auto); gap: 2px 14px; }
.shep-kv.shep-kv-rel > .shep-k { overflow-wrap: normal; }
.shep-kv.shep-kv-rel > .shep-v > .shep-st { overflow-wrap: break-word; }
/* R10's overlap matrix (`renderers.r10_table_html`, the skill's §4): a row
   per scope, a column per label, row lines only (no box of its own inside
   its region's). `table.` outranks the research tables' `.shep-tbl th/td`
   where it sits inside one (a Models record, a Results row): never their
   sticky, filled header. */
table.shep-r10 { border-collapse: collapse; margin: 0; font-size: var(--shep-body-size); line-height: 1.35; }
table.shep-r10 th, table.shep-r10 td { position: static; background: none; text-align: left; vertical-align: top; padding: 4px 14px 4px 0; border-bottom: 1px solid var(--shep-border); font-size: var(--shep-body-size); }
table.shep-r10 thead th { font-size: var(--shep-key-size); font-weight: 600; color: var(--shep-text-2); }
table.shep-r10 tbody th { font-size: var(--shep-key-size); font-weight: 600; min-width: 9em; }
table.shep-r10 tbody tr:last-child > * { border-bottom: 0; }
table.shep-r10 .shep-r10-n { font-size: var(--shep-key-size); font-weight: 400; color: var(--shep-text-2); }
/* One recorded result (`renderers.record_html`, R-82): the Test page's
   result and each of Models' records alike. Its answer first (a task's
   tiles), then its rows, then its metrics as recorded one click away, the
   disclosure's summary a 24 px target that shows the keyboard focus. */
/* Its label, bold, then its measurement's caveat as page text (`renderers.mode_head_html`). */
.shep-rec-label { font-size: var(--shep-body-size); }
.shep-rec-body { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.shep-rec-tiles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); grid-auto-rows: auto; gap: 8px; }
__STACK__ .shep-rec-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); }
/* Each tile spans three of the tiles' rows (name, value, what it is over) and
   takes them as its own (a subgrid), so every value of a row of tiles stands
   on one line however a name wraps (NEW-test-4: 19-20 px apart at 1536 and
   1440 wide). */
.shep-rec-tile { border: 1px solid var(--shep-border); border-radius: 8px; padding: 8px 10px; background: #fff; min-width: 0; display: grid; grid-row: span 3; grid-template-rows: subgrid; row-gap: 0; align-content: start; }
.shep-rec-tile-l, .shep-rec-tile-n { font-size: var(--shep-key-size); color: var(--shep-text-2); }
.shep-rec-tile-v { font-size: var(--shep-title-size); font-weight: 600; font-variant-numeric: tabular-nums; }
.shep-rec-fold { font-size: var(--shep-body-size); overflow-wrap: anywhere; }
.shep-rec-fold > summary { cursor: pointer; min-height: 24px; line-height: 1.5rem; width: max-content; max-width: 100%; color: var(--shep-text-2); }
.shep-rec-fold[open] > summary { margin-bottom: 4px; }
.shep-rec-ln { line-height: 1.45; }
.shep-rec-notes ul { margin: 4px 0 0; padding-left: 18px; font-size: var(--shep-body-size); }
.shep-digest { display: grid; grid-template-columns: 1fr auto; gap: 4px 12px; align-items: center; }
.shep-digest .shep-dl { grid-column: 1 / -1; font-size: var(--shep-key-size); font-weight: 600; color: var(--shep-text-2); }

/* ---------------------------------------------------------------- the notice (M1) */
/* **The one notice** (`renderers.notice_block`, `notices_block`, `phrase_line`; the text brief's
   §1): one line at the body size, its status mark in a column of its own so a wrapped line
   starts under the words; the page's consequence and the next step, a link to its place, in the
   same flow; the why and how under "Details ›" at 14 px, its references muted. Prose at the
   measure, start-aligned, in the secondary text colour; no box of its own (one container per
   region). Steps, Details and a second line hang on the words' edge, never under the mark. */
.shep-nb {
  --shep-nb-mark-w: 1em; --shep-nb-mark-gap: 6px;
  display: flex; flex-direction: column; gap: var(--shep-space-item); max-width: var(--shep-measure);
  font-size: var(--shep-body-size); line-height: var(--shep-lh-prose); color: var(--shep-text-2);
  text-align: start; text-wrap: pretty;
}
.shep-nb-line, .shep-nb-rel {
  display: grid !important; grid-template-columns: var(--shep-nb-mark-w, 1em) minmax(0, 1fr);
  column-gap: var(--shep-nb-mark-gap, 6px); align-items: baseline; margin: 0;
}
.shep-nb-rel { --shep-nb-mark-w: 1em; --shep-nb-mark-gap: 6px; }
.shep-nb-mark { font-size: var(--shep-body-size); line-height: inherit; text-align: center; }
.shep-nb-text { min-width: 0; }
/* Two classes: Gradio's reset (``.gradio-container-<version> p, ol``: margin and padding 0) is
   one class and an element. */
.shep-nb > :is(.shep-nb-next, .shep-nb-steps, .shep-nb-more) {
  margin: 0 0 0 calc(var(--shep-nb-mark-w) + var(--shep-nb-mark-gap));
}
.shep-nb > .shep-nb-steps { padding: 0 0 0 1.25em; list-style: decimal outside; }
.shep-nb-steps > li + li { margin-top: var(--shep-space-item); }
.shep-nb-steps > li::marker { color: var(--shep-muted); }
.shep-nb-more { font-size: var(--shep-key-size); line-height: var(--shep-lh-prose); }
.shep-nb-more[open] > summary { margin-bottom: var(--shep-space-item); }
/* **R-DETAILS** (`renderers._with_details`): a notice's "Details ›" closes its last line, after
   the words where the line has room (one unit, moved to the next line whole where it has none);
   opened, its rows go under the line on the words' edge. The summary reads at the line's size.
   A reason line's too (`renderers.marked_line` with rows, `more_line`; the review of ce5406a:
   it stood alone on a line under the words). **A pointer target of WCAG 2.5.8's size on its
   own**, as every disclosure's summary is (`.shep-more > summary`) and a phrase is
   (`button.shep-why`): its box a line of 1.5rem, never under 24 px, so where it stands on a line
   with no words of its own beside it it needs no spacing exception (LR1's T4, LR4d: in
   Diagnosis' card at 1280 x 720 its 51 x 18 px box met the notice's link above it). */
:is(.shep-nb-line, .shep-nb-next, .shep-reason) .shep-nb-more { display: inline !important; margin: 0; }
:is(.shep-nb-line, .shep-nb-next, .shep-reason) .shep-nb-more > summary {
  display: inline-block !important; white-space: nowrap; min-height: 24px; line-height: 1.5rem; font-size: inherit;
  margin: 0 0 0 0.25em; vertical-align: baseline;
}
/* The measure is the words' (prose, 56ch); a line that closes with "Details ›" keeps room for the
   control after them, so a one-line notice says its Details on that line (the owner's C: at 1850
   wide the run bar's notice drew "Details ›" alone on a second line). */
.shep-nb:has(> :is(.shep-nb-line, .shep-nb-next) > .shep-nb-text > .shep-nb-more),
.shep-nb:has(> .shep-nb-next > .shep-nb-more) { max-width: calc(var(--shep-measure) + 6em); }
:is(.shep-nb-line, .shep-nb-next, .shep-reason) .shep-nb-more::details-content { display: none; }
:is(.shep-nb-line, .shep-nb-next, .shep-reason) .shep-nb-more[open]::details-content { display: block; }
:is(.shep-nb-line, .shep-nb-next, .shep-reason) .shep-nb-more[open] > :not(summary):first-of-type,
:is(.shep-nb-line, .shep-nb-next, .shep-reason) .shep-nb-more[open] > summary + * { margin-top: var(--shep-space-item); }
.shep-nb .shep-nb-kv { gap: var(--shep-space-item) 12px; font-size: var(--shep-key-size); }
.shep-nb .shep-nb-kv > .shep-v { font-size: var(--shep-key-size); overflow-wrap: break-word; }
.shep-nb .shep-nb-ref { margin: var(--shep-space-item) 0 0; font-size: var(--shep-key-size); color: var(--shep-muted); }
/* Several notices' Details (`renderers.notices_block`): each notice's rows under its setting's name. */
.shep-nb .shep-nb-sub { margin: 0 0 var(--shep-space-item); font-size: var(--shep-key-size); font-weight: 600; }
.shep-nb .shep-nb-kv + .shep-nb-sub { margin-top: var(--shep-space-para); }
/* The next step: a link in the sentence (underlined, the accent text), a button to the keyboard.
   A pointer target of WCAG 2.5.8's size on its own, as the "Details ›" after it is (above): its
   line 1.5rem, never under 24 px; one unit that moves to the next line whole where its line
   cannot hold it and wraps at its spaces only where no line holds it (`button.shep-why`'s rule). */
.gradio-container button.shep-nb-go {
  display: inline-block; max-width: 100%; margin: 0; padding: 0; border: 0; background: none; font: inherit;
  line-height: 1.5rem; min-height: 24px; vertical-align: baseline; white-space: normal;
  color: var(--shep-accent-text); text-align: start; cursor: pointer;
  text-decoration: underline; text-decoration-thickness: 1px; text-underline-offset: 3px;
}
.gradio-container button.shep-nb-go:hover { text-decoration-thickness: 2px; }
/* **R-WHY: a dimmed control's phrase** (`renderers.reason_phrase`): five words at most beside the
   control, a link in the accent text (4.5:1 on the page's ground), focusable, one unit on its
   line; activated, its whole reason comes into view (a notice) or opens in the one help bubble
   (a header chip's). The words say the need or who can act, never "disabled". **One unit that
   gives way whole** (LR2c, the PLAN's R5: it was ``nowrap``, and ran past its panel where its
   line was narrower than its words): it moves to the next line whole where its line cannot hold
   it, and wraps at its spaces only where no line of its own holds it, never cut and never past
   its box. **A pointer target of WCAG 2.5.8's size on its own** (24 CSS px, the criterion's own
   unit): its box is a line of 1.5rem, never under 24 px, as a disclosure's summary is
   (`.shep-more > summary`), so it needs no spacing exception beside a ⓘ or another target (LR1's
   T1 and T4: Load's and Start's phrases, 20 px tall, met a ⓘ). */
.gradio-container button.shep-why {
  display: inline-block; max-width: 100%; margin: 0; padding: 0; border: 0; background: none; font: inherit;
  line-height: 1.5rem; min-height: 24px; vertical-align: baseline;
  color: var(--shep-accent-text); text-align: start; cursor: pointer; white-space: normal;
  text-decoration: underline; text-decoration-thickness: 1px; text-underline-offset: 3px;
}
.gradio-container button.shep-why:hover, .gradio-container button.shep-why[aria-expanded="true"] {
  text-decoration-thickness: 2px;
}
/* A literal token or an identifier (`renderers.token_html`, `renderers.ident_html`): breaks at its
   <wbr>, before its own separators, never after a hyphen (`renderers._piece_html`), no hyphen
   drawn; a piece wider than its box breaks inside as the last resort (``break-word``: its
   narrowest stays its longest piece), never cut and never drawn past its box (LR-D1, LR2a). */
.gradio-container code.shep-tok { hyphens: none; white-space: normal; overflow-wrap: break-word; }
/* **An empty region's words** (the WebUI skill's §9; M9): in the flow, never an overlay. */
.shep-empty {
  margin: 0; padding: var(--shep-space-2) 0; max-width: var(--shep-measure); font-size: var(--shep-body-size);
  line-height: var(--shep-lh-prose); color: var(--shep-text-2); text-align: start; text-wrap: pretty;
}
/* **Paragraphs** (M5, the text brief's §2): Gradio's reset draws every paragraph with no margin;
   a region spaces its paragraphs by its own gap (``--shep-space-para``), never by a margin of a
   page's own or a <br><br>. Prose in a panel keeps the measure; at no specificity, so a page's
   own class (a table's, a summary list's) keeps its width. */
:where(.shep-panel p, .shep-edge p) { max-width: var(--shep-measure); text-wrap: pretty; }
/* The same measure for a field's line under its label (Gradio's ``info=``) and a muted sentence
   on a line of its own after a break: Settings' torch.compile line ran to about 88 characters at
   1850 and 106 at 2560, its Acceleration sentence to 67 (the sweep's L7 check, C12). The muted
   line is a box only there, so a muted word inside a line still wraps with it. */
:where(.gradio-container .info-text) { max-width: var(--shep-measure); }
/* **A field's note follows its control** (R-ALIGN, the owner's A of 2026-11-24; Carbon's helper
   text, Material's supporting text): Gradio draws a field's ``info=`` line between its label and
   its control, so in a row of fields the control of the one field with a note stood a line under
   its neighbours' (Fine-tune's Device beside Run name, 16 to 35 px). The box that holds the label,
   the note and the control (a text box's, a number's, a select's) is drawn as a table whose
   caption, at its foot, is the note: its label and ⓘ stay one line of text as before (their own
   line box, wrapping as they did), its control follows, and the note comes last; a caption never
   sets its table's width beyond its longest word. A choice group's fieldset cannot be drawn as a
   table, so it lays the same order out as flex lines with no gap (Gradio gives the fieldset one,
   unused while it is a block): its label line (with the strut a line of text has, ``::before``),
   a break (``::after``), its options, its note; its title is short and stays one line. Either way the note never sets its field's width (``width: 0`` in the flex
   form: a choice group stays its options' width, the sweep's L7, SW-LK2). The label keeps a plain label's room under it (Gradio gives a label with a
   note under it less: ``span.has-info``), so the control's top is a plain field's; the note sits
   an item's space under the control. Only the order drawn changes: the note keeps its place in the
   page and its ``aria-describedby``.
   A note already after its control (a checkbox's) is not matched.
   **The table takes its own height** (``height: auto``): Gradio sets a select's box to
   ``height: 100%``, which a table spends on the table itself, so wherever its field's height was
   fixed (a row of fields stretching each field to the tallest, a column that sizes its fields)
   the caption was laid out under the whole field and cut by it (the Datasets round, 2026-11-29:
   Datasets' Role select 134 px tall with 177 px drawn, its note shown by 6 px of 39, and
   Diagnosis' Reference cohort note by 2 px of 20 at 1850 x 960). */
.gradio-container :not(fieldset):has(> .info-text + *) { display: table !important; width: 100%; height: auto !important; }
.gradio-container :not(fieldset):has(> .info-text + *) > .info-text {
  display: table-caption; caption-side: bottom; margin: var(--shep-space-item) 0 0;
}
.gradio-container fieldset:has(> .info-text + *) { display: flex !important; flex-wrap: wrap; align-items: baseline; gap: 0 !important; }
.gradio-container fieldset:has(> .info-text + *)::before { content: "\\200b"; flex: 0 0 0; }
.gradio-container fieldset:has(> .info-text + *)::after { content: ""; order: 1; flex: 1 0 100%; height: 0; }
.gradio-container fieldset:has(> .info-text + *) > .info-text ~ * { order: 2; flex: 1 1 100%; }
.gradio-container fieldset:has(> .info-text + *) > .info-text {
  order: 3; flex: 1 1 100%; width: 0; margin: var(--shep-space-item) 0 0;
}
.gradio-container :has(> .info-text + *) > [data-testid="block-info"] { margin-bottom: var(--spacing-lg); }
:where(br + .shep-muted) { display: inline-block; max-width: var(--shep-measure); }
:where(.shep-panel h2, .shep-panel h3, .shep-edge h2, .shep-edge h3) { text-wrap: balance; }

/* ---------------------------------------------------------------- bars and groups (M2) */
/* **A bar is a wrapping row of groups** (Training's run bar, a list's tools, a run's header): a
   group never splits, it moves to the next line whole; a message is never a group, it is the
   bar's note, a row of its own the bar's whole width (hidden while it says nothing: a ``gr.HTML``
   always draws its container and the element inside it, so what is tested is that element's
   content, never the container's). Give a
   ``gr.Row`` the class ``shep-bar`` and its parts ``shep-grp`` (``-grow``: takes the line's
   room, from ``--shep-grp-basis``; ``-end``: at the line's end; ``-wrap``: its aside may go under
   its field); the note ``shep-bar-note``. A text box in a group keeps its floor
   (``--shep-input-floor``): the group wraps before the box would shrink under it. */
.shep-bar {
  display: flex !important; flex-wrap: wrap !important; align-items: flex-end !important;
  gap: var(--shep-space-2) var(--shep-gap-between) !important;
}
.shep-bar > .shep-grp {
  flex: 0 1 auto !important; flex-wrap: wrap !important; align-items: flex-end !important;
  gap: var(--shep-gap-in) !important; width: auto !important;
  min-width: min(var(--shep-grp-min, 0px), 100%) !important;
}
.shep-bar > .shep-grp-grow { flex: 1 1 var(--shep-grp-basis, 20rem) !important; }
.shep-bar > .shep-grp-end { margin-inline-start: auto !important; }
/* An end group that the bar wrapped onto a line of its own starts that line, on the bar's edge
   (the shell's layout pass marks it; an auto margin takes no part in line breaking, so the mark
   never moves it to another line): pushed to the end alone, it left the line's start empty (the
   sweep's L7, SW-LK5: Training's actions 643 px in from the run bar's edge at 1550 x 830). */
.shep-bar > .shep-grp-end[data-shep-alone] { margin-inline-start: 0 !important; }
.shep-bar > .shep-grp-wrap { flex-wrap: wrap !important; }
/* A group that is a bar of its own (its groups and its note) keeps a bar's gaps between those
   groups, so a field's label stands nearer its own box than the box before it (proximity: at a
   group's inner gap a label read as the previous field's). */
.shep-bar > .shep-grp.shep-bar { gap: var(--shep-space-2) var(--shep-gap-between) !important; }
/* Its note is as wide as its groups, never wider (``contain: inline-size``: the note adds no width
   of its own to the group), so the note's words wrap under its groups, and the group moves to the
   bar's next line only when its groups do not fit there: a note's one line set the group's width
   and wrapped the group whole while its controls fitted beside the groups before it (RB-WRAP-1:
   Training's actions on a third row at 1280 x 720, its state note 510 px for 197 px of buttons). */
.shep-bar > .shep-grp.shep-bar > .shep-bar-note { contain: inline-size; }
.shep-bar > .shep-bar-note { flex: 1 1 100% !important; min-width: 0 !important; }
.shep-bar > .shep-bar-note:not(:has(> .html-container > :not(:empty), > .html-container.pending, .prose > *)) { display: none !important; }
.shep-grp :is(input[type=text], input[type=search], textarea):not([role=combobox]) { min-width: var(--shep-input-floor); }
/* A group's text box grows from 18ch over its floor: a default, the least specific rule
   (``:where``), so a box that carries its width role (``shep-w-search``, ``shep-w-path``) takes
   the role's (the L8 close: this rule, 0,3,1, overrode every role in a group). */
:where(.shep-grp) > :where(.block, .form):where(:has(input[type=text]:not([role=combobox]), textarea)) {
  flex: 1 1 18ch !important; min-width: calc(var(--shep-input-floor) + 24px) !important;
}
.shep-grp > button { flex: none !important; width: auto !important; min-width: 0 !important; max-width: 100%; white-space: normal; overflow-wrap: break-word; }
/* **A group alone wider than its line stacks inside itself** (LR2c, the PLAN's R1; the skill's §2
   "Bars wrap groups whole"): a group moves to the bar's next line whole (its basis is its one
   line), and only one that a whole line cannot hold wraps inside (``flex-wrap`` above: never
   cut, never past the bar). Where its items wrapped so, the shell's layout pass marks it
   (``data-shep-narrow``, measured with the mark off, as a choice group's) and it takes the
   declared stacked form, on a line of its own: one item a line in reading order, each its own
   width, the primary action first as the markup gives it; a field's group keeps its field and
   the buttons after it on one line where they fit, every other item ("Search", a group's label)
   on a line of its own above them. */
.shep-bar > .shep-grp[data-shep-narrow] {
  flex: 1 1 100% !important; flex-direction: column !important; align-items: flex-start !important;
}
.shep-bar > .shep-grp[data-shep-narrow]:has(> :is(.block, .form) :is(input:not([type=hidden]):not([type=radio]):not([type=checkbox]), textarea, select)) {
  flex-direction: row !important; align-items: flex-end !important;
}
.shep-bar > .shep-grp[data-shep-narrow]:has(> :is(.block, .form) :is(input:not([type=hidden]):not([type=radio]):not([type=checkbox]), textarea, select))
  > :not(:is(.block, .form):has(input:not([type=hidden]):not([type=radio]):not([type=checkbox]), textarea, select), button) {
  flex: 1 1 100% !important;
}
/* There the field gives way to its text box's floor before its buttons leave its line: its width
   role's grow-from width (a search's 24ch) is a side-by-side default, and kept as the basis it put
   a search's Clear alone on the next line at 320 CSS px (LR3b, DR-13). */
.shep-bar > .shep-grp[data-shep-narrow] > :is(.block, .form):has(input:not([type=hidden]):not([type=radio]):not([type=checkbox]), textarea) {
  flex: 1 1 calc(var(--shep-input-floor) + 24px) !important; min-width: calc(var(--shep-input-floor) + 24px) !important;
}
/* A column of groups (a form's sections): the gap between groups, a smaller one inside each. */
.shep-stack { display: flex !important; flex-direction: column !important; gap: var(--shep-gap-between) !important; }
.shep-stack > .shep-grp-v { display: flex; flex-direction: column; gap: var(--shep-gap-in); }

/* ---------------------------------------------------------------- fields and choice groups (M3) */
/* **A row of fields** (``shep-fields``): each field takes its basis (``--shep-field-basis``) and
   never goes under its floor (``--shep-field-min``); the row wraps whole fields. A grid of fields
   (``shep-field-grid``): as many columns of at least ``--shep-field-min`` as fit. Gradio draws a
   row's adjacent fields in one ``.form``, so the rules reach the fields through it: the form
   wraps them as the row would, or lays them in the grid's columns (it drew them as one line of
   equal shares, every floor and basis ignored). */
.shep-fields {
  display: flex !important; flex-wrap: wrap !important; align-items: flex-start !important;
  gap: var(--shep-space-2) var(--shep-space-4) !important;
}
.shep-fields > :is(.block, .form), .shep-fields > .form > .block:not(fieldset) {
  flex: 1 1 var(--shep-field-basis, 12rem) !important; min-width: min(var(--shep-field-min, 10rem), 100%) !important;
}
/* A row's fields share their labels' top line (the sweep's L7, SW-LK2: aligned by their bottoms,
   a field with an info line under its label lifted that label 23 px above its neighbour's). */
.shep-fields > .form {
  flex-wrap: wrap !important; align-items: flex-start !important; gap: var(--shep-space-2) var(--shep-space-4) !important;
}
.shep-field-grid, .shep-field-grid > .form {
  display: grid !important; gap: var(--shep-space-2) var(--shep-space-4) !important;
  grid-template-columns: repeat(auto-fill, minmax(min(var(--shep-field-min, 15rem), 100%), 1fr));
}
.shep-field-grid > .form { grid-column: 1 / -1; background: none !important; border: 0 !important; box-shadow: none !important; }
.shep-field-grid > fieldset.block:has(input[type=radio], input[type=checkbox]),
.shep-field-grid > .form > fieldset.block:has(input[type=radio], input[type=checkbox]) { grid-column: 1 / -1; }
/* **A choice group is whole or one per line** (M3; Gradio draws a radio or checkbox group as a
   fieldset block): in a row of fields it takes its one-line width and moves to the next line
   whole; in a column it keeps the column's width, on its edge (Gradio centres an auto-margin
   block, and a form's grey ground showed beside it); its options never wrap inside their words.
   When even a whole line cannot hold them, the layout pass marks it (`NARROW_ATTR`, its fit
   measured with the mark off) and they stand one per line: never one option alone under the
   others. */
.gradio-container fieldset.block:has(input[type=radio], input[type=checkbox]):not(.shep-seg) {
  max-width: 100% !important; margin-inline: 0 !important;
}
.gradio-container :is(.row, .shep-fields, .shep-bar, .shep-grp, .shep-field-row) > fieldset.block:has(input[type=radio], input[type=checkbox]):not(.shep-seg),
.gradio-container :is(.row, .shep-fields, .shep-bar, .shep-grp, .shep-field-row) > .form > fieldset.block:has(input[type=radio], input[type=checkbox]):not(.shep-seg) {
  flex: 0 1 auto !important; width: max-content !important;
}
.gradio-container fieldset.block:not(.shep-seg) > .wrap:has(> label) > label > span { white-space: nowrap; }
/* A choice group's line under its label (Gradio's ``info=``) wraps inside the options' width and
   never sets the group's width (Fine-tune's Device was the width of its note on one line, 388 px
   for options of 254, and pushed Run name off its row; the sweep's L7, SW-LK2); in a row of
   fields a group with such a line grows into the row's free room, so the line stays one line
   where there is room. */
.gradio-container fieldset.block:has(input[type=radio], input[type=checkbox]):not(.shep-seg) > .info-text {
  inline-size: 0; min-inline-size: 100%;
}
.gradio-container :is(.row, .shep-fields, .shep-field-row) > fieldset.block:has(> .info-text):has(input[type=radio], input[type=checkbox]):not(.shep-seg),
.gradio-container :is(.row, .shep-fields, .shep-field-row) > .form > fieldset.block:has(> .info-text):has(input[type=radio], input[type=checkbox]):not(.shep-seg) {
  flex-grow: 1 !important;
}
.gradio-container fieldset.block[__NARROW__]:not(.shep-seg) > .wrap:has(> label) {
  flex-direction: column !important; align-items: flex-start !important;
}
/* A select's box never runs past its container (M9; Training's Viewing was 520 px in 358). */
.gradio-container .wrap:has(> .wrap-inner) { max-width: 100%; }

/* ---------------------------------------------------------------- one content edge (M5) */
/* **Inside a panel every heading, text, label and field starts on one edge** (the panel's inset,
   ``--shep-inset``): a Gradio block's padding is vertical only there (it added 12 px beside its
   label and box, so fields stood right of the text above them), its vertical padding the field
   row's measure; a block placed straight in a panel, with no padded column around it, takes the
   inset itself. */
.shep-panel, .shep-edge { --block-padding: var(--shep-field-pad-b) 0; }
.shep-panel > .block.padded, .shep-panel > .form > .block.padded { padding-inline: var(--shep-inset); }
/* With no padding beside its blocks, a form's row of fields keeps the gap between fields (its
   boxes touched); a form's ground (Gradio draws it in the border colour, its gaps 0) showed grey
   wherever its blocks left part of a line empty: it is the panel's. */
.shep-panel .form, .shep-edge .form { column-gap: var(--shep-gap-between) !important; background: none !important; }
/* A region drawn as a column of a panel without its class (the shared model list's columns) takes
   the same edge with ``shep-edge``. A notice's link focuses its target's heading (the shell's go
   link): a heading is no control, so it draws no focus ring. */
.shep-panel-hd :is(h2, h3)[tabindex="-1"]:focus { outline: none; }

/* ---------------------------------------------------------------- tables that fit (M6) */
/* **A table drops its optional columns before it scrolls**: a wide table is a FIT box's wide form
   (``shep-fit`` on its wrapper, ``shep-fit-wide`` on the table); a cell of a column its row's
   details also show carries ``shep-col-opt``. While the whole table does not fit, the layout
   pass marks the wrapper narrow and those columns are not drawn; when even that does not fit,
   the wrapper scrolls sideways (its own region). A word breaks in a cell only when it alone is
   wider than its column. */
[__NARROW__] :is(th, td, col).__COL_OPT__ { display: none !important; }
/* **A dropped column's fact said in its row while its column is not drawn** (``shep-col-twin``):
   a row whose only facts beside its name are in optional columns (the model tree's saved files:
   how far each trained) says the one a reader compares rows by under its name, only while the
   wrapper is narrow, so each fact is drawn once in either form (the sweep's L7, SW-LK4: "Latest
   save" and "Best pooled MRR" rows showed a name and empty cells). */
.__FIT_BOX__:not([__NARROW__]) .__COL_TWIN__ { display: none !important; }
.shep-tbl td { overflow-wrap: break-word; }
.shep-tbl td.__CELL_WHOLE__ { white-space: nowrap; }

/* HTML the dashboard renders itself (`shell.plain_html`): no Gradio padding. */
.shep-html > .html-container { padding: 0 !important; }

/* **One table frame, in two forms** (LR-D3, R20, R21; the skill's §2 and §8; LR2d). A box that
   scrolls sideways is a scroll container on both axes (CSS Overflow 3), and a sticky header sticks
   to its nearest one, so the frame's form decides where its header sticks. The shell's layout pass
   reads each frame's table against the frame's width and marks the form (``data-shep-tbl``):
   - ``fit``, side by side: the frame scrolls neither way (``clip`` keeps its rounded corners and
     is no scroll container), so the table lies in its area's region, its header sticky to that
     region; the header's room (``--shep-tbl-head-h``, the pass's) is a focused row's scroll margin;
   - ``x``, a table wider than its frame (and stacked, every table: the stacked rules below): the
     frame scrolls sideways with no height cap, so it adds no vertical region, and its header is
     not sticky;
   - ``region``, a frame that is its area's one vertical region (``shep-tbl-region``, which a page
     declares side by side where the column headers must stay in view as the table is read down;
     nothing else in that area scrolls): it scrolls both ways, its header sticky in it.
   A sideways frame holding no focus stop is one (the pass names it a region), its ring inside its
   edge; its identity column is pinned only while it takes less than half the frame
   (``data-shep-tbl-pin``, the pass's measure), opaque, with a hairline at its side. */
.shep-tbl-wrap { border: 1px solid var(--shep-border); border-radius: 8px; overflow-x: auto; overflow-y: hidden; margin: 12px 16px; }
__SIDE__ .shep-tbl-wrap[data-shep-tbl="fit"]:not(.shep-tbl-region) { overflow: clip; }
__SIDE__ .shep-tbl-wrap.shep-tbl-region { overflow: auto; flex: 1 1 auto; min-height: 0; }
.shep-tbl-wrap:focus-visible { outline: 2px solid var(--shep-focus-ring); outline-offset: -2px; }
/* A region that is a focus stop of its own (the shell's ``data-shep-region-stop``: it scrolls and
   holds no control the keyboard can stand on, LR1's S5) shows the focus as a frame does. */
[data-shep-region-stop]:focus-visible { outline: 2px solid var(--shep-focus-ring); outline-offset: -2px; }
.shep-tbl { border-collapse: separate !important; border-spacing: 0; width: 100%; margin: 0 !important; padding: 0 !important; }
.shep-tbl th { position: sticky; top: 0; z-index: 1; background: var(--shep-panel-2); font-size: var(--shep-key-size); font-weight: 600; color: var(--shep-text-2); text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--shep-border); }
:where(.shep-tbl-wrap[data-shep-tbl="x"]) > .shep-tbl > thead th { position: static; top: auto; }
/* A sideways frame's heads stay in view as its rows are read down (checkpoint A's answers, Codex's
   point (ii)): the pass moves its header down inside the frame to the region's top
   (``--shep-tbl-head-y``, `shell` `heads`), opaque, over the rows read under it. */
.shep-tbl-wrap[data-shep-tbl="x"] > .shep-tbl > thead { position: relative; z-index: 3; transform: translateY(var(--shep-tbl-head-y, 0px)); }
.shep-tbl-wrap[data-shep-tbl-pin] > .shep-tbl > :is(thead, tbody, tfoot) > tr > :first-child:not([colspan]) {
  position: sticky; left: 0; z-index: 1; box-shadow: inset -1px 0 0 var(--shep-border);
}
.shep-tbl-wrap[data-shep-tbl-pin] > .shep-tbl > thead > tr > :first-child:not([colspan]) { z-index: 2; }
:where(.shep-tbl-wrap[data-shep-tbl-pin] > .shep-tbl > :is(tbody, tfoot) > tr > :first-child:not([colspan])) { background: var(--shep-panel); }
.shep-tbl td { padding: 8px 10px; border-bottom: 1px solid #edf0f3; font-size: var(--shep-body-size); vertical-align: top; line-height: 1.35; }
.shep-tbl tr:last-child td { border-bottom: 0; }
.shep-tbl tbody tr[data-key] { cursor: pointer; scroll-margin-top: var(--shep-tbl-head-h, 0px); }
/* Any focus stop in a table's rows scrolls clear of its sticky header too (the header's room, the
   pass's, 0 where the header does not stick): a frame that fits lies in its area's region, its
   header sticky over the rows that region scrolls (LR2d). */
:where(.shep-tbl > :is(tbody, tfoot) :is(a[href], button, input, select, textarea, summary, [tabindex])) {
  scroll-margin-top: var(--shep-tbl-head-h, 0px);
}
.shep-tbl tbody tr[data-key]:hover td { background: var(--shep-panel-2); }
.shep-tbl tbody tr.shep-on td { background: var(--shep-accent-50); }
.shep-tbl tbody tr.shep-on td:first-child { box-shadow: inset 4px 0 0 var(--shep-accent); }
/* A chosen row whose first cell the frame pins keeps the chosen row's own mark beside the pin's
   hairline: the pin's shadow would replace it (LR3c's review, at 320 CSS px). */
.shep-tbl-wrap[data-shep-tbl-pin] > .shep-tbl > tbody > tr.shep-on > td:first-child:not([colspan]) {
  box-shadow: inset 4px 0 0 var(--shep-accent), inset -1px 0 0 var(--shep-border);
}
.shep-tbl tbody tr[data-key]:focus-visible { outline: 2px solid var(--shep-focus-ring); outline-offset: -2px; }
.shep-tbl tbody tr.shep-row-dis td { background: var(--shep-grey-50); color: var(--shep-muted); cursor: default; }
/* A greyed row that can still be chosen (an unreadable file: its details say why); a greyed row
   with no key (an entry the listing could not list) is no choice and keeps the default cursor. */
.shep-tbl tbody tr.shep-row-dis[data-key] td { cursor: pointer; }

/* the shared model list: a note under a list (the Test page's), "Show older runs" under the
   tree (`model_list.older_html`) */
.shep-list-note { padding: 6px 12px; font-size: var(--shep-key-size); color: var(--shep-muted); border-bottom: 1px solid #edf0f3; }
button.shep-row {
  display: flex; flex-direction: column; align-items: flex-start; gap: 2px; text-align: left; width: 100%;
  padding: 8px 12px; border: 0; border-bottom: 1px solid #edf0f3; background: #fff; font: inherit; color: inherit; cursor: pointer;
}
.shep-row:hover { background: var(--shep-panel-2); }
.shep-row-dis { background: var(--shep-grey-50); color: var(--shep-muted); cursor: default; }
/* The shared list's line under its workspace select (`model_list.workspace_line_html`). */
.shep-ws-line { display: flex; flex-wrap: wrap; gap: 4px 8px; align-items: center; font-size: var(--shep-key-size); color: var(--shep-text-2); }
.shep-row-more { align-items: center; color: var(--shep-accent-text); font-weight: 400; }
.shep-mtbl-wrap { margin: 0; }
/* Words in the list's table break only where they must, in either layout (a column is
   never narrower than its longest word, so "Disease" stays one word); a table wider
   than its frame scrolls in it rather than squeezing a word. */
.shep-tbl.shep-mtbl td { overflow-wrap: break-word; }
.shep-mtbl-wrap + .shep-row-more { border: 1px solid var(--shep-border); border-top: 0; border-radius: 0 0 8px 8px; }
/* The shared list's tree (D04, `model_list._tree_html`): each group its own row group,
   each run's saved files under it, folded by a 24 x 24 toggle (the skill's §10 target)
   whose glyph is its cue (aria-expanded says its state). Every row is drawn; a folded
   one is `hidden`. */
.shep-mtree tr[hidden] { display: none; }
.shep-mtree .shep-fold {
  display: inline-flex; align-items: center; justify-content: center; flex: none;
  width: 24px; height: 24px; margin: 0 4px 0 -2px; padding: 0; border: 1px solid transparent;
  border-radius: 4px; background: none; color: var(--shep-text); font-size: var(--shep-key-size); cursor: pointer;
}
.shep-mtree .shep-fold:hover { border-color: var(--shep-grey-500); }
.shep-mtree .shep-fold:focus-visible { outline: 2px solid var(--shep-focus-ring); outline-offset: -2px; }
/* A toggle focused under the table's sticky header scrolls clear of it, as a row does
   (the shell's layout pass keeps the header's height on its frame in `--shep-tbl-head-h`). */
.shep-mtree .shep-fold { scroll-margin-top: calc(var(--shep-tbl-head-h, 0px) + 4px); }
/* The fold toggle stands on a wrapped name's first line, not the middle of its lines: its glyph
   on that line's baseline, as it stands beside a name of one line. */
.shep-mtree .shep-tree-name { display: flex; align-items: baseline; min-height: 24px; }
.shep-mtree .shep-tree-label { min-width: 0; overflow-wrap: break-word; }
/* A saved file's name stands in from its run's (past the fold toggle's column), and the line of
   its dropped columns' facts under it (``__COL_TWIN__``) on the same edge (the sweep's L7 check,
   C10: it started 26 px left of its row's name at 1366 and 1280). */
.shep-mtree .shep-tree-leaf, .shep-mtree .shep-tree-leaf + .__COL_TWIN__ { margin-left: 26px; }
.shep-mtree tr.shep-tree-run { cursor: pointer; }
.shep-mtree tr.shep-tree-run:hover td { background: var(--shep-panel-2); }
.shep-mtree td.shep-num { white-space: nowrap; }
/* A count is one figure; words in its place ("epochs not recorded") wrap as words do, and read
   as one line while their table has the room (``__CELL_ROOMY__``). */
.shep-mtree td.shep-num .shep-muted { white-space: normal; }
.__FIT_BOX__[__ROOMY__] .shep-tbl :is(td, th) .__CELL_ROOMY__ { white-space: nowrap; }
/* A name drawn in its own pieces (`renderers.name_pieces_html`) breaks at its ``<wbr>``s even under
   the roomy cell's nowrap (Chromium): while its table has the room, those breaks are not drawn,
   so a package's name is one line (the package mockups' PKM-10, SPEC I.12 item 7); without the
   room they break before the name's own separators again. */
.__FIT_BOX__[__ROOMY__] .shep-tbl :is(td, th) .__CELL_ROOMY__ wbr { display: none; }
/* A saved file's name, then its In-use chip, under it when the column is narrow. */
.shep-mtree .shep-tree-leaf { flex-wrap: wrap; column-gap: 6px; }
/* **The family graph** (Models' By family, `model_list._graph_html`; G1-G9, I1-I10): each
   family's runs as nested lists, a node a box as large as its text and padding (I1), the
   lines drawn from the lists' boxes, each meeting its node's box at its name line
   (`--shep-fam-anchor` from the node's top), so a node that grows down or a fold moves
   no line off a box. Top to bottom by default; left to right where the region holds it
   (`[data-fam-orient="h"]` on the region, set by `model_list.FAMILY_JS` from the graph's
   measured width; a subtree unfolded past it is panned to in the region). A node with
   child runs has its arrow area beside its body: hidden (focusable, of no size, I1) until
   the pointer is over the node or the keyboard's focus is in it (one box, one fill, so the
   pointer crosses no gap, I2/I4; focus a pointer's press leaves on an arrow keeps nothing
   open, or the area closing as the press moves on would shift what is under the pointer
   between its press and release, I7), then below the body top to bottom (the node grows
   down, the arrow centred, what follows moves down) and in the connector lane to its right
   left to right, over the line (no other box moves, the arrow level with the name line, so
   a line said under the body moves it nowhere, I2/I5); the whole area is the arrow's
   button; always shown where a pointer is coarse or none hovers (I4); no transition under
   reduced motion (I7). One look says "selected" (the run holding the selected model: the
   accent fill and bar; a node's body selects its run). Lines and node borders meet 3:1
   (the skill's §10). */
.shep-fam {
  --shep-fam-gap: 10px; --shep-fam-pad: 0.45em 0.7em; --shep-fam-anchor: calc(1px + 0.45em + 0.675em);
  --shep-fam-act: 2em; --shep-fam-lane: calc(var(--shep-fam-act) + 0.6em); --shep-fam-stub: 1.2em;
  --shep-fam-indent: 1.1em; --shep-fam-line: var(--shep-grey-500);
  display: flex; flex-direction: column; gap: 12px; min-width: 0; font-size: var(--shep-body-size);
}
.shep-fam [hidden] { display: none !important; }
.shep-fam ul { list-style: none; margin: 0; padding: 0; }
.shep-fam-forest { display: flex; flex-direction: column; gap: 12px; }
/* Families told apart by a rule between them, not only by space. */
.shep-fam-tree + .shep-fam-tree { border-top: 1px solid var(--shep-border); padding-top: 12px; }
.shep-fam-tree { display: flex; flex-direction: column; gap: var(--shep-fam-gap); }
.shep-fam-li { position: relative; }
.shep-fam-node {
  position: relative; box-sizing: border-box; width: max-content; max-width: min(100%, 30em);
  border: 1px solid var(--shep-control-border); border-radius: 8px; background: #fff;
}
.shep-fam .shep-fam-body {
  display: flex; flex-direction: column; gap: 2px; box-sizing: border-box; width: 100%; margin: 0;
  padding: var(--shep-fam-pad); border: 0; border-radius: 7px; background: none; font: inherit;
  color: var(--shep-text); text-align: left; line-height: 1.35; cursor: pointer; overflow-wrap: break-word;
}
.shep-fam-node:hover { background: var(--shep-panel-2); }
.shep-fam .shep-fam-body:focus-visible { outline: 2px solid var(--shep-focus-ring); outline-offset: -3px; }
.shep-fam-name { font-size: var(--shep-body-size); overflow-wrap: anywhere; }
.shep-fam-ln { font-size: var(--shep-key-size); color: var(--shep-text-2); }
/* The run holding the selected model: the selected look, the accent fill and the bar the
   tree's selected row has; hover keeps it. The folded ancestor it is in (I10): the bar and
   its words (`.shep-fam-held`), in the colour of the node's own lines: they act on nothing,
   so they never read as a link ("Show it" above the graph and the arrow show the way). */
.shep-fam-node.shep-sel, .shep-fam-node.shep-sel:hover { border-color: var(--shep-accent); background: var(--shep-accent-50); }
.shep-fam-node.shep-sel::before, .shep-fam-node.shep-fam-holds::before {
  content: ""; position: absolute; left: -1px; top: -1px; bottom: -1px; width: 4px;
  border-radius: 8px 0 0 8px; background: var(--shep-accent); pointer-events: none;
}
.shep-fam-held { display: block; padding: 0 0.7em 0.45em; font-size: var(--shep-key-size); line-height: 1.35; color: var(--shep-text-2); }
/* A run kept only for a shown run (a task filter's base, a search's ancestor): quieter. */
.shep-fam-node.shep-ctx { border-style: dashed; }
.shep-fam-node.shep-ctx .shep-fam-name .shep-w600 { font-weight: 400; }
/* A folded subtree: the box drawn as a stack, its arrow saying how many runs it hides. */
.shep-fam-node.shep-fam-shut { box-shadow: 3px 3px 0 -1px #fff, 3px 3px 0 0 var(--shep-control-border); }
/* A boundary: where a parent not listed here is, no choice (G5). */
.shep-fam-bound {
  display: flex; flex-direction: column; gap: 2px; padding: var(--shep-fam-pad); line-height: 1.35;
  border-style: dashed; background: var(--shep-panel-2); color: var(--shep-text-2);
}
/* **A generation not on this server** (SPEC I.4, I.6.4: a run the model was trained from that a
   package recorded, drawn from its import record only): a look no usable node has, a dotted
   border (no other node draws one: a context node and a boundary are dashed), the panel's grey
   ground and the secondary text (each over 4.5:1 there), no name weight, and no hover fill,
   pointer or focus: it is no control. It never inherits the boundary's look. */
.shep-fam-node.shep-fam-gone, .shep-fam-node.shep-fam-gone:hover {
  border: 1px dotted var(--shep-grey-600); background: var(--shep-panel-2); color: var(--shep-text-2);
  display: flex; flex-direction: column; gap: 2px; padding: var(--shep-fam-pad); line-height: 1.35;
  cursor: default;
}
.shep-fam-gone .shep-fam-gone-name { font-size: var(--shep-body-size); color: var(--shep-text-2); }
[data-fam-orient="h"] .shep-fam-node.shep-fam-gone { margin-right: var(--shep-fam-lane); }
/* The arrow area: of no size until shown, its button still a tab stop. */
.shep-fam-act { display: flex; justify-content: center; height: 0; overflow: hidden; opacity: 0; }
.shep-fam-node:is(:hover, :has(:focus-visible)) > .shep-fam-act { height: auto; overflow: visible; opacity: 1; }
.shep-fam .shep-fam-tog {
  display: inline-flex; align-items: center; justify-content: center; flex: none; width: 100%; height: 30px;
  padding: 0; border: 0; border-radius: 4px; background: none; font: inherit;
  color: var(--shep-accent-text); cursor: pointer;
}
.shep-fam .shep-fam-tog:hover { background: var(--shep-grey-50); }
.shep-fam .shep-fam-tog:focus-visible { outline: 2px solid var(--shep-focus-ring); outline-offset: -2px; }
.shep-fam .shep-fam-tog svg { transform: rotate(90deg); }
.shep-fam .shep-fam-tog[aria-expanded="true"] svg { transform: rotate(-90deg); }
/* Top to bottom: each child run in from its parent's left edge, a line down from the parent
   and across to the child's name line. */
.shep-fam-kids { margin-left: var(--shep-fam-indent); }
.shep-fam-kids > .shep-fam-li { padding: var(--shep-fam-gap) 0 0 var(--shep-fam-stub); }
.shep-fam-kids > .shep-fam-li::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; border-left: 1px solid var(--shep-fam-line);
}
.shep-fam-kids > .shep-fam-li:last-child::before { bottom: auto; height: calc(var(--shep-fam-gap) + var(--shep-fam-anchor)); }
.shep-fam-kids > .shep-fam-li::after {
  content: ""; position: absolute; left: 0; width: var(--shep-fam-stub);
  top: calc(var(--shep-fam-gap) + var(--shep-fam-anchor)); border-top: 1px solid var(--shep-fam-line);
}
/* Left to right: each run's children in a column after its connector lane, which a node
   with child runs keeps whether they are shown or folded, so the arrow area shown in it
   never pushes anything or widens the region. */
[data-fam-orient="h"] .shep-fam-forest { width: max-content; }
[data-fam-orient="h"] .shep-fam-tree { gap: 0; }
[data-fam-orient="h"] .shep-fam-li { display: flex; align-items: flex-start; }
[data-fam-orient="h"] .shep-fam-node { flex: none; max-width: 18em; margin: calc(var(--shep-fam-gap) / 2) 0; }
[data-fam-orient="h"] .shep-fam-node.shep-fam-parent, [data-fam-orient="h"] .shep-fam-bound { margin-right: var(--shep-fam-lane); }
[data-fam-orient="h"] .shep-fam-kids { position: relative; margin-left: 0; }
[data-fam-orient="h"] .shep-fam-kids::before {
  content: ""; position: absolute; left: calc(-1 * var(--shep-fam-lane)); width: var(--shep-fam-lane);
  top: calc(var(--shep-fam-gap) / 2 + var(--shep-fam-anchor)); border-top: 1px solid var(--shep-fam-line);
}
[data-fam-orient="h"] .shep-fam-kids > .shep-fam-li { padding: 0 0 0 var(--shep-fam-stub); }
[data-fam-orient="h"] .shep-fam-kids > .shep-fam-li::before { top: 0; bottom: 0; height: auto; }
[data-fam-orient="h"] .shep-fam-kids > .shep-fam-li:first-child::before { top: calc(var(--shep-fam-gap) / 2 + var(--shep-fam-anchor)); }
[data-fam-orient="h"] .shep-fam-kids > .shep-fam-li:last-child::before { bottom: auto; height: calc(var(--shep-fam-gap) / 2 + var(--shep-fam-anchor)); }
[data-fam-orient="h"] .shep-fam-kids > .shep-fam-li:only-child::before { display: none; }
[data-fam-orient="h"] .shep-fam-kids > .shep-fam-li::after { top: calc(var(--shep-fam-gap) / 2 + var(--shep-fam-anchor)); }
[data-fam-orient="h"] .shep-fam-act {
  position: absolute; z-index: 1; left: calc(100% - 1px); top: -1px; bottom: -1px; box-sizing: border-box;
  width: var(--shep-fam-act); height: auto; align-items: stretch; overflow: visible; padding: 0;
  opacity: 0; pointer-events: none; border: 1px solid var(--shep-control-border); border-left: 0;
  border-radius: 0 8px 8px 0; background: inherit;
}
[data-fam-orient="h"] .shep-fam-node:is(:hover, :has(:focus-visible)) > .shep-fam-act { opacity: 1; pointer-events: auto; padding: 0; }
[data-fam-orient="h"] .shep-fam-node.shep-fam-parent:is(:hover, :has(:focus-visible)) { border-top-right-radius: 0; border-bottom-right-radius: 0; border-right-color: transparent; }
[data-fam-orient="h"] .shep-fam-node.shep-sel > .shep-fam-act { border-color: var(--shep-accent); }
[data-fam-orient="h"] .shep-fam .shep-fam-tog {
  height: auto; align-items: flex-start; padding-top: max(0px, calc(var(--shep-fam-anchor) - 9px));
  border-radius: 0 7px 7px 0;
}
[data-fam-orient="h"] .shep-fam .shep-fam-tog svg { transform: none; }
[data-fam-orient="h"] .shep-fam .shep-fam-tog[aria-expanded="true"] svg { transform: rotate(180deg); }
@media (prefers-reduced-motion: no-preference) {
  [data-fam-orient="h"] .shep-fam-act { transition: opacity 0.12s ease; }
}
/* A coarse pointer, or none that hovers: the arrow area always there (I4). */
@media (any-pointer: coarse), (hover: none) {
  .shep-fam { --shep-fam-act: max(2em, 36px); }
  .shep-fam-act { height: auto; overflow: visible; opacity: 1; }
  .shep-fam .shep-fam-tog { height: 36px; }
  [data-fam-orient="h"] .shep-fam-act { opacity: 1; pointer-events: auto; padding: 0; }
  [data-fam-orient="h"] .shep-fam-node.shep-fam-parent { border-top-right-radius: 0; border-bottom-right-radius: 0; border-right-color: transparent; }
}
.shep-fam .shep-fam-show { padding: 0 12px; }
.shep-fam .shep-fam-h { margin: 4px 0 0; font-size: var(--shep-body-size); font-weight: 600; }
/* The shared list's search line (D04): "Search" beside its box, as a field row says it, and
   its Clear after it: a bar's group (``shep-grp``), which wraps and stacks by the shared rules. */
.shep-search-row > :first-child { flex: none !important; width: auto !important; min-width: max-content !important; }
/* The box is a group's text box (M2): it takes the line's room and never goes under its floor;
   where the row has not that room its parent wraps it whole (a bar) or it scrolls in its region,
   never a 22 px box with Clear over it (B-03: every child here was allowed to shrink to 0). A
   default, so the least specific rule (``:where``, as the button rule's default): a box that
   carries its width role (``shep-w-search``) takes the role's width (the L8 close: this rule,
   0,2,1, overrode the role's, 0,1,0, both !important). */
:where(.shep-search-row) > :where(:not(:first-child):not(button)) {
  flex: 1 1 18ch !important; min-width: calc(var(--shep-input-floor) + 24px) !important;
}
/* In a bar (whose groups stand on one bottom line) "Search" and Clear stay on the box's middle
   line, and any group's bar label (``shep-bar-lbl``: Models' "Order") on its control's: a label
   beside its control is no label above it. A group with a bar label that the layout pass stacked
   keeps the declared stack (each item on the group's edge): centred, "Order" and its ⓘ stood
   mid-line over the segment at 320 CSS px (LR3b review). */
.shep-bar > .shep-grp.shep-search-row, .shep-bar > .shep-grp:has(.shep-bar-lbl):not([data-shep-narrow]) { align-items: center !important; }
/* **A bar's label** (D14): a search row's "Search" and any other group's label in the same bar
   ("Order" on Models) read as one label style, every field label's tokens. */
.shep-search-lbl, .shep-bar-lbl { font-size: var(--shep-label-size); font-weight: var(--shep-label-weight); color: var(--shep-label-color); white-space: nowrap; }
/* A group's bar label and a lone ⓘ in a group are as wide as what they hold, never narrower: as a
   ``gr.HTML`` block each took Gradio's row default (``flex: 1 1 0%``, no least width), and at 320 CSS
   px Models' "Order" stood in a 15 px block under its segmented control (LR3b review, RV-B1). Kept
   whole, they make the group's items wrap, and the layout pass gives it the declared stack. */
.shep-bar > .shep-grp > .block:has(> .html-container > .shep-html > :is(.shep-bar-lbl, button.shep-i):only-child) {
  flex: none !important; width: auto !important; max-width: 100%;
}
.shep-list-outside { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 8px; margin: 0 0 8px; font-size: var(--shep-key-size); color: var(--shep-text-2); }
.shep-facts-title { display: flex; align-items: center; gap: 8px; margin-bottom: 8px; font-size: var(--shep-body-size); font-weight: 600; }
/* Its "↑ Back to the list" (`model_list.BACK_TO_LIST`), shown stacked only, at the title's end. */
.shep-facts-title > .shep-back-list { display: none; margin-left: auto; font-weight: 400; }
/* Model Facts' sections are groups of their column, not boxes in it (the skill's §2: one
   container level per region, one content edge per panel): each title and its rows start on
   the column's edge, a section set apart by the heading's space above it. A warning keeps its
   own mark and words (`renderers.warning_html`: ▲, amber). */
.shep-facts { display: flex; flex-direction: column; gap: var(--shep-space-head-above); }
.shep-facts-sec > h3 { font-weight: 600; font-size: var(--shep-body-size); margin: 0 0 var(--shep-space-head-below); }
.shep-confirm { border: 1px solid var(--shep-accent-100); background: #fbfbff; border-radius: 10px; padding: 12px 14px; }
.shep-confirm-q { font-size: var(--shep-body-size); font-weight: 600; margin: 4px 0 10px; }
.shep-ftbl { border-collapse: separate; border-spacing: 0; width: 100%; max-width: 1080px; border: 1px solid var(--shep-accent-100); border-radius: 8px; background: #fff; }
.shep-ftbl th, .shep-ftbl td { padding: 7px 10px; border-bottom: 1px solid #edf0f3; font-size: var(--shep-body-size); text-align: left; vertical-align: top; }
.shep-ftbl thead th { font-size: var(--shep-key-size); color: var(--shep-text-2); background: var(--shep-panel-2); }
.shep-ftbl tr.shep-changed th { box-shadow: inset 4px 0 0 var(--shep-accent); }
.shep-ftbl tr.shep-changed td:last-child { font-weight: 600; }
.shep-confirm-note { font-size: var(--shep-key-size); color: var(--shep-text-2); margin: 10px 0 4px; }
/* A reload in progress (the confirmation's status, Diagnosis' card): a small turning ring. */
.shep-spinner, .__RUNS__:has(> .html-container.pending)::before { width: 12px; height: 12px; border-radius: 50%; border: 2px solid var(--shep-accent-100); border-top-color: var(--shep-accent); animation: shep-spin 0.9s linear infinite; }
.shep-spinner { display: inline-block; vertical-align: -1px; }
@keyframes shep-spin { to { transform: rotate(360deg); } }
@media (prefers-reduced-motion: reduce) { .shep-spinner, .__RUNS__:has(> .html-container.pending)::before { animation: none; } }
/* **The running mark on the act's own line** (`RUNNING_MARK`, `shell.progress_on`; the skill's
   §6: the ring above and the word Running, in the running state's colour): while Gradio marks
   the line pending, the mark stands in its first line, and the line's own words, which the act
   replaces, keep their place but are not drawn. The mark draws no ground of its own, so it never
   hides a region's edge cue (§2; the R12 recheck's R3-N2, 2026-12-01: its panel-coloured plate
   on Export's note, at the Models detail's edge, painted over the cue). A line that says
   nothing yet is the mark's size, the mark in its flow: one line, beside a control centred on
   the control's box (`RUNNING_LINE`). */
.__RUNS__ { position: relative; }
.__RUNS__:has(> .html-container.pending) { min-height: calc(var(--shep-body-size) * 1.3); }
.__RUNS__:has(> .html-container.pending) > .html-container { visibility: hidden; }
.__RUNS__:has(> .html-container.pending)::before { content: ""; position: absolute; left: 0; top: calc((var(--shep-body-size) * 1.3 - 12px) / 2); }
.__RUNS__:has(> .html-container.pending)::after { content: "Running"; position: absolute; left: 0; top: 0; padding-left: 18px; color: var(--shep-status-info); font-size: var(--shep-body-size); font-weight: 400; line-height: 1.3; white-space: nowrap; }
.__RUNS__:has(> .html-container.pending > div:empty) > .html-container { display: none; }
.__RUNS__:has(> .html-container.pending > div:empty)::before { position: static; display: inline-block; vertical-align: -1px; margin-right: 6px; }
.__RUNS__:has(> .html-container.pending > div:empty)::after { position: static; padding-left: 0; }
/* A running line (`RUNNING_LINE`) says nothing but the mark, and takes no room in its row of
   fields, idle or running, so no control moves or is squeezed when its act starts (in its room,
   "This workspace" was cut to "This worksp…" at 1280 x 720, and Export's mark wrapped under its
   row at 1366 x 768, at the detail's edge). Before a control the row pushes to its end (Models'
   ↻ Read again), the mark is drawn back into the room the row leaves free before the control
   (83 px at the display floor for the mark's 73); last in a row of labelled fields (Export), at
   the row's top right, in its labels' line, where no label reaches. */
.__RUNS_LINE__ { pointer-events: none; }
.__RUNS_LINE__.block { flex-flow: row nowrap !important; align-items: center; }
.__RUNS_LINE__:not(:has(> .html-container.pending)) { display: none !important; }
.__RUNS_LINE__::before, .__RUNS_LINE__::after { flex: none; }
.shep-field-row > .__RUNS_LINE__ { min-height: var(--shep-field-box-h) !important; }
.shep-field-row > .__RUNS_LINE__:has(+ button) { flex: 0 0 0px !important; width: 0 !important; justify-content: flex-end; }
.shep-field-row:has(> .__RUNS_LINE__:last-child) { position: relative; }
.shep-field-row > .__RUNS_LINE__:last-child {
  position: absolute !important; top: var(--shep-field-pad-b); right: 0; margin: 0 !important; min-height: 0 !important;
}
.shep-outcome { border-radius: 8px; padding: 10px 12px; font-size: var(--shep-body-size); }
.shep-outcome-ok { background: var(--shep-green-50); border: 1px solid var(--shep-green-200); color: var(--shep-green-800); }
.shep-outcome-amber { background: var(--shep-amber-50); border: 1px solid var(--shep-amber-300); color: var(--shep-amber-800); }
.shep-outcome-grey { background: var(--shep-grey-50); border: 1px solid var(--shep-grey-200); color: var(--shep-grey-800); }
.shep-if-waited { display: none; }
.shep-waited .shep-if-waited { display: inline; }

/* ---------------------------------------------------------------- the runtime line */
#runtime_footer { padding: 4px 16px !important; font-size: var(--shep-key-size); }
/* Each line that limits the reader, then the one summary of the rest, "Details ›" closing
   the last (the issues' rows and the versions, `app._runtime_footer`, LR2e): lines sit side by
   side where the row has room and wrap whole where it has not; a line spans the row, never
   the prose measure. */
.shep-rt { display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px 16px; }
.shep-rt > .shep-reason { max-width: none; margin: 0; }

/* **A text box that grows as it is typed in keeps its caret in view** (R-25: at 1536 x 760 the
   Diagnosis HPO box's caret went out of view from its sixth line on). The browser brings the caret
   into its scroll region as a key is typed, then Gradio grows the box a line under it; every
   scroll region (the page's, a page's own region side by side, a panel's) keeps a line's room
   under what it brings into view, so the caret stays in view while the box grows. A page's own
   region side by side is its tab's (``#shep-nav`` and ``#shep-research-nav``'s tab items, the
   layout rule below): without the room there, a box partly under that region's foot was focused
   by bringing its first line just into view, its centre left under the runtime line below
   (Settings' evidence folders box at 1366 x 620). */
html, .shep-panel *, #shep-nav > .tabitem, #shep-research-nav > .tabitem {
  scroll-padding-bottom: var(--shep-caret-room);
}
/* **A scroll cue** (R-73): every region that scrolls (any element whose own overflow scrolls;
   no page opts in, the sweep's L7) and has more below fades its last lines out, and draws them
   whole again at its end; one with more past its right edge fades its right edge the same way
   (a table wider than its frame). The shell's head script keeps ``data-shep-more`` and
   ``data-shep-more-x`` on it as it scrolls and as its content changes, whatever the system's
   scrollbars (overlay ones draw nothing at rest). */
/* Each edge where more lies draws its own layer, the layers composed into one mask: the foot's
   fade (``data-shep-more``), the right edge's (``data-shep-more-x``) and, scrolled sideways, the
   left edge's (``data-shep-more-l``; the skill's §2: a cue on each side where more lies, LR2d),
   which starts where a pinned identity column ends (``--shep-tbl-pin-w``, the pass's), the column
   itself drawn whole (its own layer, added). An edge with nothing past it keeps a layer that
   hides nothing. */
[data-shep-more], [data-shep-more-x], [data-shep-more-l] {
  --shep-mask-b: linear-gradient(#000, #000);
  --shep-mask-r: linear-gradient(#000, #000);
  --shep-mask-l: linear-gradient(#000, #000);
  --shep-mask-pin: linear-gradient(transparent, transparent);
  -webkit-mask-image: var(--shep-mask-b), var(--shep-mask-r), var(--shep-mask-l), var(--shep-mask-pin);
  mask-image: var(--shep-mask-b), var(--shep-mask-r), var(--shep-mask-l), var(--shep-mask-pin);
  -webkit-mask-composite: source-in, source-in, source-over;
  mask-composite: intersect, intersect, add;
}
[data-shep-more] { --shep-mask-b: linear-gradient(to bottom, #000 calc(100% - var(--shep-more-fade, 28px)), transparent); }
[data-shep-more-x] { --shep-mask-r: linear-gradient(to right, #000 calc(100% - 28px), transparent); }
[data-shep-more-l] {
  --shep-mask-l: linear-gradient(to right, transparent var(--shep-tbl-pin-w, 0px), #000 calc(var(--shep-tbl-pin-w, 0px) + 28px));
  --shep-mask-pin: linear-gradient(to right, #000 var(--shep-tbl-pin-w, 0px), transparent var(--shep-tbl-pin-w, 0px));
}
/* **The edge cue** (R-CUE, the owner's D4 of 2026-11-24): where a region's edge falls in a gap
   (the shell's ``fadeOf``: no text line over it, within about one and a half lines, whose foot a
   fade would draw at half strength or less), no fade is drawn over the blank; the region's foot
   draws one shared cue that says nothing of its content, a hairline and a soft shadow inside its
   edge (Material's scrolled-under state, Apple's scroll edge effect), while more lies below
   (``data-shep-more-edge``, kept by the same pass). A region whose last line in view would be a
   lone title (a heading or a field's label, every control it heads under the edge) ends in the
   gap above it instead (``data-shep-more-cut``: the shell's ``recut`` gives its foot that much, a
   footer after it staying put) and draws this cue; so does one whose edge falls in a gap a field's
   box starts in, above that box (its ground would hide the cue). The cut is the region's top
   state only: scrolled down, the region gives that room back and is its column's whole height.
   **Nothing of the cue lies outside the region** (LR-S2 §3, 2026-12-08; LR2j): no row is kept for
   a cue and no chevron is drawn in the room a cut gives up (H01's chevron, retired); the fade and
   this edge cue are the region's own layers (its mask, its inset shadow), so they cover nothing
   beside it, and its own scrollbar is never hidden here. A fade sideways
   stays. The cue is drawn on whatever region ``fadeOf`` marks, whatever else styles it: a
   ``gr.HTML`` block's container rule (Gradio's ``.hide-container…:not(.fullscreen)``, three classes)
   clears every block's shadow, so the cue's shadow is ``!important`` (it was never drawn on a
   ``gr.HTML`` region: the Diagnosis Load drawer's facts, the L8 close). */
[data-shep-more][data-shep-more-edge] {
  --shep-mask-b: linear-gradient(#000, #000);
  box-shadow: inset 0 -1px 0 var(--shep-border-2), inset 0 -16px 12px -12px rgba(20, 24, 40, .16) !important;
}
[data-shep-more][data-shep-more-edge]:not([data-shep-more-x]):not([data-shep-more-l]) { -webkit-mask-image: none; mask-image: none; }
/* **A field's box lets the edge cue through** (checkpoint A's question 10, (b), 2026-12-09: a title
   may stand alone at the edge, D4 withdrawn for titles). The inset shadow is the region's ground,
   so a child's ground paints over it: a field whose label stands over the edge, its control under
   it, has its box (Gradio's ``.block``, white as the panel is) across the edge, and until then the
   cut sent the label under with the box so that no ground hid the cue. While the region draws the
   edge cue its blocks draw no ground of their own (the panel's shows through, the same white). */
[data-shep-more][data-shep-more-edge] .block { background-color: transparent !important; }
/* **A box folded** (`FOLD`, OPS-FIX-N1): its column has not the room for it whole beside the region
   at its floor (`FOLD_FLOOR`), so its long parts are not drawn; the box's own details hold them. */
[__FOLDED__] .__FOLD_PART__ { display: none !important; }

/* ---------------------------------------------------------------- the layout rule */
/* Side by side (`SIDE`, the shell's one decision): one screen. The selected
   page fills the space under the header; a page taller than that scrolls
   inside its own panel; a panel is never narrower than its page's
   ``--shep-panel-min`` (the decision's own measure). The frame is the window's height at every
   size (LR-S O3, O5; LR2g): nothing scrolls but the regions inside, one vertical layer per area,
   under the floor's height (`FLOOR_HEIGHT`) too, where each region has less room. */
.shep-page { --shep-panel-min: 0px; }
__SIDE__ {
  & { height: 100%; overflow: auto; }
  & body { height: 100%; overflow: visible; }
  & gradio-app { height: 100vh; display: flex; flex-direction: column; }
  .gradio-container { height: 100vh; min-height: 0 !important; display: flex !important; flex-direction: column; }
  .gradio-container > .main { flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }
  .gradio-container > .main > .wrap { flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }
  .gradio-container .contain { flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }
  .gradio-container .contain > .column { flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; gap: 0 !important; }
  #shep-shell { flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }
  #shep-nav { flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }
  #shep-nav > .tabitem { flex: 1 1 auto; min-height: 0; overflow: auto; }
  #shep-tab-research { overflow: hidden !important; }
  #shep-tab-research > .column { flex: 1 1 auto; min-height: 0; padding: 0 !important; display: flex; flex-direction: column; }
  #shep-research-nav { flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }
  #shep-research-nav > .tabitem { flex: 1 1 auto; min-height: 0; overflow: auto; }
  #shep-research-nav > .tabitem > .column { min-height: 100%; }
  /* A level-1 page laid out as a row of panels (`.shep-page`: Diagnosis, Settings) fills its tab,
     so its panels take the page's height and scroll inside, never the tab. */
  #shep-nav > .tabitem > .column:has(> .shep-page) { height: 100%; box-sizing: border-box; }
  .shep-page { min-height: 0; height: 100%; align-items: stretch !important; flex-wrap: nowrap !important; }
  .shep-page > .shep-panel { min-height: 0; max-height: 100%; display: flex; flex-direction: column; min-width: var(--shep-panel-min) !important; }
  .shep-page > .shep-panel > .block { flex: none; }
  /* **A panel sized by what it holds** (M4): a panel of class ``shep-sized`` grows from its
     basis by its share (``--shep-panel-basis``, ``--shep-panel-grow``, in rem or em) in place of
     Gradio's ``scale=``, and never under its ``--shep-panel-min``. */
  .shep-page > .shep-panel.shep-sized { flex: var(--shep-panel-grow) 1 var(--shep-panel-basis) !important; }
  & footer, #runtime_footer { flex: none; }
  /* A panel's header stays where it is when its body scrolls (M5-3: the Test
     Result panel's title scrolled away with the report): a header drawn inside
     the region that scrolls sticks to that region's top. */
  .shep-panel .shep-panel-hd { position: sticky; top: 0; z-index: 6; background: var(--shep-panel); }
  /* **A form drawn dense** (``shep-form-dense``: Training's parameters and its Continue drawer,
     Fine-tune's form; B27-1, NEW-training-finetune-2): each field's padded block, its label and
     its box as tight as drawn, with the field row's measure (``--shep-field-pad-b``) set to the
     same padding, so an action beside the fields still stands on their boxes' line. Stacked,
     nothing scrolls inside and the fields keep Gradio's room. */
  .shep-form-dense { --shep-field-pad-b: 4px; }
  .shep-form-dense .block.padded { padding-top: var(--shep-field-pad-b) !important; padding-bottom: var(--shep-field-pad-b) !important; }
  .shep-form-dense [data-testid="block-info"] { margin-bottom: 4px !important; padding-top: 2px !important; padding-bottom: 2px !important; }
  .shep-form-dense .wrap label { padding-top: 4px !important; padding-bottom: 4px !important; }
  .shep-form-dense input[type="number"], .shep-form-dense input[type="text"] { padding-top: 6px !important; padding-bottom: 6px !important; }
  /* The shared model list's tree (`model_list._tree_html`, on Models and in the Diagnosis load
     drawer) 7 px a side, so it fits the region it is given whole: at 10 px its columns' longest
     words and a 12-hex digest made it 602 px in a 589 px frame (Models at 1440 x 900, M5-3), and
     601 px in the drawer's 524 px list at 1280 x 900, cut at its Fingerprint column. Two classes:
     Gradio's own `.gradio-container-… th` (10 px) comes later and outranks one. */
  .shep-tbl.shep-mtbl th, .shep-tbl.shep-mtbl td { padding-left: 7px; padding-right: 7px; }
}
/* **A data job's stages** (`renderers.stage_list_html`: the build's and the package jobs'): each a
   status mark and its word, a stage not reached plain text on the marks' word edge, in the
   secondary colour. */
.shep-ds-stages { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: var(--shep-space-item); }
.shep-ds-stages > li > .shep-ds-wait { padding-left: 20px; color: var(--shep-text-2); }
/* **A quantity's bar beside its number** (`renderers.progress_bar_html`, the skill's §4): drawn only
   where the total is declared. */
.shep-ds-prog {
  display: block; width: 100%; max-width: 12rem; height: 4px; margin-top: 6px; border-radius: 2px;
  background: var(--shep-grey-200); overflow: hidden;
}
.shep-ds-prog > span { display: block; height: 100%; background: var(--shep-accent); }
/* **The package panel's shared pieces** (`components/package_panel.py`, SPEC E, I.6, I.12: Datasets'
   package panel and Models' export aside draw the same markup). Tokens only, no new colour. A
   job's current stage holds its bytes and their bar under its words; a note in the secondary
   text at the measure; a heading over a summary list a group apart; a box's notes and ▲ lines
   close under it; a link-styled button. */
.shep-pk-prog { display: flex; align-items: center; gap: var(--shep-space-2); margin: 2px 0 0 20px; }
.shep-pk-prog > .shep-ds-prog { margin-top: 0; flex: 0 1 12rem; }
.shep-pk .shep-pk-sub, .shep-pk-sub.shep-pk-note {
  display: block; margin: 0; font-size: var(--shep-key-size); color: var(--shep-text-2);
  line-height: var(--shep-lh-prose); max-width: var(--shep-measure); font-weight: 400;
}
.shep-pk .shep-ds-stages + .shep-pk-sub, .shep-pk-sub.shep-pk-note { margin-top: var(--shep-space-2); }
.shep-pk .shep-pk-h { margin: var(--shep-space-head-above) 0 var(--shep-space-head-below); font-size: var(--shep-body-size); font-weight: var(--shep-weight-strong); }
.shep-pk .shep-nb + .shep-reason, .shep-pk .shep-reason + .shep-reason { margin-top: var(--shep-space-2); }
.shep-pk .shep-reason { margin: 0; }
.shep-pk .shep-pk-lead { margin: 0; font-size: var(--shep-body-size); }
.shep-pk .shep-pk-run + .shep-pk-run { margin-top: var(--shep-space-1); }
.shep-pk .shep-pk-next { margin: var(--shep-space-1) 0 0; }
button.shep-pk-link {
  border: 0; background: none; padding: 0; min-height: 24px; color: var(--shep-accent-text); font: inherit;
  cursor: pointer; white-space: nowrap;
}
button.shep-pk-link:hover { text-decoration: underline; }
button.shep-pk-link:focus-visible { outline: 2px solid var(--shep-focus-ring); outline-offset: 2px; }
/* **The groups of a package form stand apart** (review UX-1; the skill's §2: 8 px inside a group,
   16 px between groups): a box with its info and its ▲ lines, Size, the package's name with its
   rule, the transfer folder, what the import adds, and the closing note each open a group, the
   gap between groups above them, on Datasets' forms and Models' aside alike. Gradio wraps a form
   component's block (`gr.Checkbox`, `gr.Textbox`) in a `.form`, whose own gap is the form's 8 px,
   so the rule keys that wrapper (`.shep-pk-box`, a group's field `.shep-pk-group`); a block
   of HTML that opens a group carries `.shep-pk-group` itself; the closing note is a line
   inside one. */
.shep-pk-form .form:has(> .block.shep-pk-box), .shep-pk-form .form:has(> .block.shep-pk-group),
.shep-pk-form .block.shep-html.shep-pk-group:not(__SAYS_NOTHING__) {
  margin-top: calc(var(--shep-gap-between) - var(--shep-space-2)) !important;
}
.shep-pk-form .shep-pk-note { margin-top: var(--shep-gap-between); }
/* A box (`gr.Checkbox`) on a form's edge: its label and ⓘ beside the box, in the body's size and
   the strong weight (a field's label, not a summary row's key). Its block is no scroll container
   (LR1's S4, 2026-12-08): the ⓘ's hit target is taller than its line and keeps the line's height
   by negative margins (`help.HELP_CSS`), so it reaches past the label by design; in Gradio's
   block, which scrolls its overflow, the box's block scrolled by itself by a pixel and the shared
   cut, which keeps a control with its tied line only while the control's block does not scroll,
   parted the box from its state line. */
.block.shep-pk-box { overflow: visible !important; }
.shep-pk-box .checkbox-container { display: inline-flex; align-items: center; gap: var(--shep-space-2); }
.shep-pk-box .label-text { font-size: var(--shep-body-size); font-weight: var(--shep-weight-strong); }
/* **Where a test result was measured** (`renderers.measured_html`): the plain line under a result's
   registration, in the text colour (a normal fact, quiet: no mark). */
.shep-measured { margin: 0; color: var(--shep-text); }
/* **Toasts** (LR2b; the WebUI skill's §9a and §11; the owner's toast rule of 2026-12-09):
   Gradio's one `.toast-wrap` (fixed, its toasts stacked at the right edge, in Gradio's own width),
   placed once here, in one consistent place under the header at the top right (the shell's pass
   writes the header's bottom as `__TOAST_TOP__`, 0 once the header has scrolled away). Only where
   the control holding the focus would be entirely hidden under it does the pass set
   `__TOASTS__="low"`, the wrap then sitting on the runtime footer's top (`__TOAST_BOTTOM__`, the
   footer's height in view), back under the header once that is no longer so. Over words, a
   heading, a row, a chart or the header's chips it is no defect: a toast floats over the page on
   purpose and is closed by the reader. **Prominence by level** (the owner's item (5)): Error and
   Warning take the strong treatment, a tinted ground and a bar of their status colour at their
   start; Success and Info keep Gradio's quiet white box, their level said by their icon. */
.toast-wrap {
  top: calc(var(__TOAST_TOP__, 0px) + var(--shep-space-2)) !important;
  bottom: auto !important;
}
.toast-wrap .toast-body.error { background: var(--shep-red-50) !important; border-color: var(--shep-red-200) !important;
  box-shadow: inset 4px 0 0 var(--shep-status-error), var(--shadow-drop) !important; }
.toast-wrap .toast-body.warning { background: var(--shep-amber-50) !important; border-color: var(--shep-amber-300) !important;
  box-shadow: inset 4px 0 0 var(--shep-amber-600), var(--shadow-drop) !important; }
html[__TOASTS__="low"] .toast-wrap {
  top: auto !important;
  bottom: calc(var(__TOAST_BOTTOM__, 0px) + var(--shep-space-2)) !important;
}
/* Stacked: the regions stack, the page scrolls, nothing scrolls inside; a
   table wider than its panel scrolls sideways in its own box (it was cut by
   the panel, out of reach: Datasets at 760 x 1000). **The shell cuts nothing a page draws**
   (the review of lane G, LR2G-CUT-1): the frame is the window's width (no draw floor, LR2g), and
   what a page that has not moved yet still lays out wider than that (a row its own style sheet
   keeps on one line, a field's own minimum) is drawn past it, the document scrolling sideways
   around that page alone until it moves (LR3, LR4), never hidden out of reach by Gradio's own
   ``.gradio-container`` (``overflow: hidden``) or by a panel's corners (``.shep-panel``). */
__STACK__ {
  .gradio-container { overflow: visible !important; }
  .shep-panel { overflow: visible; }
  .shep-page { flex-direction: column !important; }
  .shep-page > .shep-panel { width: 100% !important; }
  .shep-tbl-wrap { overflow-x: auto; overflow-y: hidden; }
  .shep-tbl th { position: static; }
  .shep-tbl td { overflow-wrap: break-word; }
  /* "↑ Back to the list" keeps its words' width, on one line; the title wraps its items, so the
     button takes a line of its own, at its end, when the name and its chip leave it no room (it got
     what they left: 57 px at 390 x 844, its words on three lines in its 32 px box; V-23). */
  .shep-facts-title { flex-wrap: wrap; }
  .shep-facts-title > .shep-back-list { display: inline-flex; align-items: center; flex: none; white-space: nowrap; }
}
""".replace("__SIDE__", SIDE).replace("__STACK__", STACK) \
    .replace("__FOLDED__", FOLDED_ATTR).replace("__FOLD_PART__", FOLD_PART) \
    .replace("__NARROW__", NARROW_ATTR).replace("__COL_OPT__", COL_OPT).replace("__COL_TWIN__", COL_TWIN).replace("__FIT_BOX__", FIT).replace("__SEG_WHOLE__", SEG_WHOLE) \
    .replace("__RUNS_LINE__", RUNNING_LINE).replace("__RUNS__", RUNNING_MARK) \
    .replace("__CELL_WHOLE__", CELL_WHOLE).replace("__CELL_ROOMY__", CELL_ROOMY).replace("__ROOMY__", ROOMY_ATTR) \
    .replace("__SAYS_NOTHING__", SAYS_NOTHING) \
    .replace("__TOASTS__", TOASTS_ATTR).replace("__TOAST_TOP__", TOAST_TOP_VAR) \
    .replace("__TOAST_BOTTOM__", TOAST_BOTTOM_VAR).replace("__KV_STACK_BELOW__", KV_STACK_BELOW)


__all__ = ["TOASTS_ATTR", "TOAST_BOTTOM_VAR", "TOAST_TOP_VAR", "CELL_ROOMY", "CELL_WHOLE", "COL_OPT", "COL_TWIN", "FADE_VAR", "FIT", "FIT_LEAST", "FIT_WANT", "FIT_WIDE", "SEG_WHOLE", "FOLD", "FOLD_FLOOR", "FOLD_PART", "FOLD_ROOM",
           "FLOOR_HEIGHT", "FLOOR_WIDTH", "FOLDED_ATTR", "LAYOUT_ATTR", "NARROW_ATTR", "RUNNING_LINE", "RUNNING_MARK", "SAYS_NOTHING", "SHELL_CSS", "SHORT",
           "SHORT_ATTR", "SHORT_BELOW", "SIDE", "SIDE_SHORT", "STACK", "ROOMY_ATTR"]
