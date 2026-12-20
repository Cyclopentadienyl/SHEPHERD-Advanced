"""
The dashboard's shell: navigation, header chips, shared timers, the page contract.
==================================================================================
M5-2, work package UI-A (`docs/working/PLAN_TEST_RESULTS.md` §6, "M5's
boundaries": navigation in two levels; Settings at the header's right;
Diagnosis is the first screen).

Navigation
----------
Two clickable levels, each a ``gr.Tabs`` (so ``gr.Tabs(selected=…)`` switches
them from Python, and Gradio's tablist semantics and keyboard stay):

- **Level 1** (``#shep-nav``, the tablist named "Area"): "Diagnosis (clinical)"
  (the first screen), "Research (pre-clinical)", and "⚙ Settings"
  (``alignment="right"``). Drawn as a segmented control: the selected area is
  filled in the accent colour with white text in the strong weight, and so is
  Settings when it is selected (one look for level 1's selected item, which no
  other level has, R-20).
- **Level 2** (``#shep-research-nav``, inside Research): Datasets · Training ·
  Fine-tune · Test · Models, 32 px tabs in one row (at the display floor's
  width they fit with room to spare). The selected page has a 3 px accent underline,
  the accent text and the strong weight; a tab under the pointer has a grey
  fill and darker text and never an underline, so only the selected tab ever
  reads as selected. The default inner page is Training.
- **The stage hint** (the stage-hint package of 2026-11-21, N1-N7): at the
  right of the research pages' row, after their tablist (never inside it),
  plain text says which stage of the research work the page shown belongs
  to, "Stage: Prepare" (Datasets, Training, Fine-tune) or "Stage: Evaluate"
  (Test, Models), from one mapping (`STAGES`, which also names the tablist,
  `RESEARCH_TABLIST_LABEL`). The head script writes it (``textContent``) on
  each of its passes from the tab selected, so a click, a key, a cross-link
  and a reload's restore all move it, and puts it back when Gradio draws the
  row again; it reads no job state and gates nothing. It is no control: no
  role, focus stop, pointer or hover. When the row has no room for both, the
  hint goes onto a line of its own, still at the right (the row wraps by
  itself: no measure, no window size). Diagnosis and Settings show none.
- Every tab of both levels shows keyboard focus as a 2 px ring in the focus
  token (``--shep-focus-ring``); hover, selected and focus cues are tokens in
  `src/webui/style.py`.
- In-page tabs use a third style: give a ``gr.Radio`` the class ``shep-seg``
  (a grey track with a raised white segment), never a ``gr.Tabs``. A form's
  own radio is a fourth look, a tinted option with its filled dot.
- Both levels use ``overflow_behavior="wrap"``: no tab ever goes into Gradio's
  overflow menu. Row 1 holds the brand, the D8 chip, the GPU chip and Settings: the brand
  and the chips are drawn over the level-1 tab row, and when they do not fit on
  one row (the head script measures them) the chips and Settings move onto a
  second line, so nothing overlaps or is cut (D10, the owner's of 2026-11-24).
- **The compact navigation** (LR-S2 §2, the owner's and Codex's supplement of
  2026-12-08; LR2i): when the header has no room for its full form, the same two
  ``gr.Tabs`` are presented compactly. The head script's pass decides it from the
  full form's own widths as the browser draws them, never from the form it sets:
  the brand, the area switch and Settings no longer fit one line, or the research
  pages' tabs (with their groups' gaps) no longer fit theirs, or, in a short window
  (``style.SHORT``, the mark that already makes headers denser), row 1 would need
  D10's second line with the chips in their whole words: a long GPU holder's or a
  stopping job's chip turns the header compact there, its state in view in its
  short words and its whole words a click away (checkpoint A's question 12, the
  owner's (b) of 2026-12-09). In a taller window the chips' whole words never
  decide it: where only they overflow, the full form takes D10's second line.
  Then one control
  (``#shep-cnav-btn``, a disclosure button with ``aria-expanded``, named "Areas and
  pages: " and the place) names the area and the page shown, the stage beside it,
  and opens a list of every area and page in the flow under the header (it covers
  nothing), grouped by `TAB_GROUPS` under the stage words (`STAGES`) and the
  research area as labels, never items, with the full descriptions and Settings
  (`COMPACT_NAV`). An item works the same tab buttons a click would
  (`ShepShell.go`, the cross-links' own path): no page state, event or request of
  its own, so a pick sends exactly the requests the same tab clicks send for that
  path: one within the area shown, Research's select and then the page's across
  the areas (and the first page's as Research first opens); of two choices the
  last wins. Opening the list brings the page shown's item into view; Esc closes
  it and gives the focus back to the control, in view. A switch between the forms
  keeps the page, every input and selection, and moves a focus the hidden form
  held to the form drawn. The chips keep their marks and their short words
  (`chips.Chip`'s ``short``), their ⓘ one click away. The full rows stay laid
  out, hidden from sight, the pointer, the keyboard and assistive technology, so
  the pass reads their widths in either form.
- **The browser title follows the location**: "Diagnosis · Clinical —
  SHEPHERD-Advanced", "Training · Research — SHEPHERD-Advanced", "Settings —
  SHEPHERD-Advanced" (`TITLES`).
- **A reload comes back on the page shown** (UI-14): the head script keeps
  the page shown (``clinical``, ``settings`` or a research page id) for this
  browser tab in ``sessionStorage`` (`KEPT_PAGE`), and the page load asks the
  shell to open it again (`_restore`, the cross-links' own `PageContext.go`),
  so a reload, Gradio's reload after a lost connection included, lands where
  it was, not on Diagnosis. Only the page id is kept: never the address,
  case data, a path, a choice or anything that starts, loads or registers;
  the page opened reads its state as any opening does (a running job is read
  back, never started).
- **The layout rule, one decision** (D02, the WebUI ledger's UI-02): the head
  script's layout pass writes ``data-shep-layout`` on the root element, and
  every style sheet keys its side-by-side and stacked rules off it
  (`src/webui/style.py`'s ``SIDE`` and ``STACK``; no media query on the
  window's size anywhere). **The arrangement is chosen by width** (R-ARR,
  the owner's D11 of 2026-11-24): a window wider than tall tries side by
  side first, which needs the display floor's width (``style.FLOOR_WIDTH``)
  and the page shown to fit by its panels' own minimum widths (each panel's
  ``--shep-panel-min`` in its page's style sheet, read from the panels as
  drawn: the shown ``.shep-page`` row's shown children, under any wrapper
  that holds one alone, with the gaps between them); ``side`` then.
  Otherwise, a window no wider than tall included, ``stack``: one column
  that flows, down to 320 CSS px wide. Height never changes the
  arrangement. **No minimum size draws the page larger than its window**
  (LR-S O3, O5; LR2g): every mark is decided on the window's own inner
  size, and the frame is the window's width and, side by side, its height,
  so a side-by-side window under ``style.FLOOR_HEIGHT`` keeps one vertical
  layer per area. Side by side the page never scrolls, the selected page
  fills the space under the header and a region too long scrolls inside
  its own panel; stacked, everything flows and the page scrolls, with no
  region scrolling inside (a table wider than its panel scrolls sideways in
  its own box). A short window (``data-shep-short``, under
  ``style.SHORT_BELOW`` px tall) only makes headers denser: height never
  stacks a page. A page with no ``.shep-page`` row (Settings) fits side by
  side at the floor's width. What a page's own content needs wider than
  its window (a minimum of its own style sheet, a cell that keeps one line)
  is laid out by the browser as before and scrolls the document sideways
  around that page alone: each page drops it as it moves (LR3, LR4), with
  no list of pages in the shell.
- **A wide form only while it fits** (OPS-FIX-R2): the same pass measures
  each box of class ``style.FIT`` (the Fine-tune job card): its wide form
  (``style.FIT_WIDE``, a table) laid out at its own narrowest, its
  min-content width in the type drawn, for the measure alone and put back
  before anything is painted, against the box's width. When the form does
  not fit, the box gets ``style.NARROW_ATTR`` and its page draws the narrow
  form (each child's summary list). The measure never reads the state it
  sets, and it is taken again when the page changes, the window resizes or
  a font arrives: no width fitted to one host's text decides it. A wide
  form that fits is measured once more with its cells of class
  ``style.CELL_ROOMY`` whole, and while it still fits the box gets
  ``style.ROOMY_ATTR``: those cells keep their words on one line (a count's
  words, "recorded epoch 9"), else they wrap, so they never cost the table
  its optional columns.
- **A box whole only while its column has the room** (OPS-FIX-N1): the same
  pass measures, side by side, each box of class ``style.FOLD`` (the
  Diagnosis card) drawn whole, with what else its column holds and the
  column's region of class ``style.FOLD_ROOM`` (the Diagnosis fields) at
  its floor (its custom property ``style.FOLD_FLOOR``). When the column has
  not that room, the box gets ``style.FOLDED_ATTR`` and its parts of class
  ``style.FOLD_PART`` are not drawn (they stay in the box's own details), so
  the region keeps its floor; stacked, nothing folds. The floor is not a
  CSS minimum: where even the folded box leaves less, the region takes what
  is left and stays the column's one scroll region. Like the fit, the
  measure never reads the state it sets: no window size decides it, the
  box's own height (a notice, a long name, the type drawn), the column's
  and the floor do.

The page contract (UI-B, UI-C and UI-D edit only their own modules)
------------------------------------------------------------------
Each page is built by one function, called inside its own ``gr.Tab`` with the
`PageContext` as its one argument:

=========================  ============================================  =======
Page                       Builder                                       Owner
=========================  ============================================  =======
Diagnosis (clinical)       ``diagnosis_panel.create_diagnosis_tab``      UI-B
Research › Datasets        ``datasets_page.create_datasets_page``        UI-A
Research › Training        ``training_console.create_training_tab``      UI-C
Research › Fine-tune       ``finetune_page.create_finetune_page``        K6
Research › Test            ``test_page.create_test_page``                UI-D
Research › Models          ``models_page.create_models_page``            UI-D
⚙ Settings                 ``runtime_settings.create_runtime_settings_tab``  UI-A
=========================  ============================================  =======

Every page id has its builder (one missing is a ``KeyError`` when the shell is
built, never a placeholder). **Registering a page**
is one line each in `src/webui/app.py`: its builder in ``PAGES`` (by the page
ids here) and, when it has one, its style sheet in ``PAGE_CSS``. The context
gives a page everything it shares, and a page reaches nothing else of another
page (one exception, recorded after this list):

- ``ctx.blocks``: the ``gr.Blocks`` (``ctx.blocks.load(...)`` for a page-load
  read);
- ``ctx.help``: the shared ⓘ registry (`HelpRegistry`): ``ctx.help.field(elem_id,
  title, text)`` for a component's help, ``ctx.help.topic(key, title, text)`` for
  a ⓘ inside rendered HTML (`help_button`). No ordinary help stays in ``info=``;
  only a state-bearing text does (Diagnosis' Reference cohort select: the
  chosen version's fingerprint and whether it was mapped against the served
  graph, or why it cannot be read);
- ``ctx.on_page_open(page, kwargs)``: run an event (``fn``, ``inputs``,
  ``outputs``, …) **each time the page is shown**: Diagnosis and Settings on
  their tab's ``select``; a research page when its own tab is selected and when
  Research is selected while it is the research page shown (only that page:
  returning to Research never refreshes the other four). The research pages
  are refreshed through ``ctx.page_tokens[page]`` (a `gr.State` the shell
  bumps from queued events, since Gradio 6.30 dispatches a State's ``.change``
  only from a queued event's answer; ``on_page_open`` listens to its
  ``.change``). **Once per opening**: the first opening of Research, and a
  cross-link that switches both levels, fire Research's select and the inner
  tab's (on mounting it, or on switching it); whichever runs first refreshes
  the page, and the other finds it already shown (`_open_research`).
  Diagnosis is shown at page load with no ``select``: read it on
  ``ctx.blocks.load`` too. It returns the event, so a page chains a step
  after it with ``.then`` (never a second listener on the same opening: the
  two would run in either order);
- ``ctx.timer_fast`` (1.5 s) and ``ctx.timer_slow`` (5 s): the shared
  ``gr.Timer``\\ s, created outside ``gr.Tabs`` (a timer inside an unopened tab
  never ticks in Gradio 6.30), so **they tick whichever page is shown**: a
  listener takes ``ctx.location`` (a `gr.State`, the id of the page shown:
  ``clinical``, ``settings`` or a research page id) as an input and returns
  ``gr.update()``\\ s, doing no work, while its page is not shown. Read-only polls
  use ``queue=False`` (``/ui/gradio_api/run/`` is kept out of the access log).
  **A listener costs one request per tick whatever it returns**, on every
  open page, whichever page is shown: returning ``gr.update()`` saves the
  work, not the request. So a poll goes on the slow timer unless it must be
  fast: two listeners are, Training's run view and, since the Datasets round,
  the Datasets page's data-job poll (`sources_view.data_job_poll`; corrected
  2026-12-01: this said Training's was the one fast listener); Test reads its
  job and Settings its restart lock on the slow timer, Test at once after
  Start, Cancel and Register too. A page that
  needs a fast poll only while something runs would need a timer of its own,
  outside ``gr.Tabs`` and made active only then; no page has a timer of its
  own. **Every request also costs the browser a pass of Gradio's loading
  status**, whose progress targets the next two rules bound;
- **A listener that shows no progress has no progress targets**
  (`no_hidden_progress_targets`, the shell's last step; BACKLOG 88,
  2026-12-01). Gradio 6.30's browser client keeps a record of every
  component a listener that ran has had as a progress target (by default its
  outputs); at every event's start and at each of its answers, a timer's
  tick included, it writes the loading status of every component in that
  record, each found by a search of the whole layout, and reads again the
  value of every component under one that is a container (the two
  ``gr.Tabs`` the page load's `_restore` outputs hold every page). With
  every listener's outputs in the record, one pass grew with every page
  shown, to about half a second once all of them had been (the shared walk,
  4-CPU test machine), and the timers' requests on every page kept the
  browser's main thread busy: an act's answer waited behind them (Training's
  Continue… drawer, shown after its four steps, took over 30 s). A listener
  with ``show_progress="hidden"``, every one but a few, shows no progress
  anywhere, so the shell gives it ``show_progress_on=[]`` (Gradio's own
  parameter: no component shows its progress): its outputs never enter the
  record, but each of its events still makes the pass over what is there
  (corrected 2026-12-01: this said such an event writes no loading status).
  Gradio also keeps there the inputs of every listener whose event has
  completed (its last status carries a stream state, which makes the client
  record the inputs too), and no parameter leaves them out: 127 components
  once every page has been shown, 76 of them States, which is most of what
  the pass still costs (BACKLOG 88). A page needs to do nothing for this;
- **A listener that shows progress names the one component where it shows**
  (``show_progress_on=[component]``; BACKLOG 88, the R12 review's T88-R1,
  2026-12-01): the act's own line (next rule), or the region an act that
  runs for seconds fills (Diagnosis' Run: the results body), never a
  container (Tabs, Tab, Column, Row, Group,
  Accordion and the like draw no progress, and each of their descendants is
  read again at every pass) and never a State (drawn nowhere); one whose
  outputs are States only names none (``[]``). The progress targets in the
  record are then at most those few, 17 in all (`tests/unit/test_webui_shell.py`
  bounds them). With their outputs instead (up to 38 a listener, 160 in all,
  containers among them) every pass also re-read a container's descendants,
  and a Run dimmed the Diagnosis card under timers of its own;
- **Where it shows, it shows the running mark** (`progress_on`, the one
  helper every such listener is wired with; the WebUI skill's §6 and §9;
  BACKLOG 88, the R12 review's N3, 2026-12-01): while the act runs, the line
  it names draws the skill's running mark, the spinner and "Running", on its
  first line, its own words kept in their place but not drawn, and no ground
  of its own, so the mark never hides a region's edge cue
  (`style.RUNNING_MARK`; Gradio 6.30 itself draws nothing on a ``gr.HTML``
  with ``"minimal"`` but a dim, which read as a disabled hint). **The line is
  the act's own, in view whenever the reader acts** (the skill's §13: the
  reader sees the focus; the R12 recheck's R3-N2, 2026-12-01): beside the
  control that starts the act (its reason's line, or a running line,
  `running_line`, that says nothing but the mark), the line under it in the
  same group, or a line of the area's head or foot, which never scroll (a
  list's read: its count line). Never a region's content, a table or a list's
  rows: under its region's edge it was out of view (Results' read at
  1280 x 720), at the edge its mark was cut there (Export), and scrolled down
  its top was out of view (a list's rows). A line a page hides while it says
  nothing still shows the mark while its act runs (`style.SAYS_NOTHING`). An
  act that runs for seconds by design (Diagnosis' Run, a model's Load, Settings'
  Apply) shows Gradio's own spinner and elapsed time over its region instead
  (``"full"``); a select a reload fills, Gradio's own timer on it. No act only
  dims: from the act to its answer the reader waited 0.1-1.1 s on the demo
  service (the listener's own work at most 0.11 s; the rest the pass above);
  only a list read, Start and Cancel ended under 300 ms each time there, the
  first two grow with the data, and Cancel shares Start's line;
- ``ctx.nav`` and ``ctx.research_nav``: the two ``gr.Tabs``; a cross-link returns
  ``ctx.go(page)`` for ``outputs=ctx.nav_outputs`` (both levels at once, and the
  research page shown, so only the target page refreshes; ``ctx.no_nav()``
  leaves them). Use the two together: ``go`` returns one value per output;
- ``ctx.chips`` and ``ctx.chip_refresh``: the header's chips; chain
  ``.then(**ctx.chip_refresh)`` after every gated act (D8's answer and the GPU
  jobs are read again for that request). A poll that reads the GPU job state
  (Training's run bar, Test's job) also outputs ``ctx.chips``, with
  ``chips.chips_on_change(seen, now, request)``: the chips are read again on
  the tick that sees the state change, so the header never lags the page, and
  no timer or request is added;
- ``ctx.create_model_list(preset, head=…, foot=…)``: the one shared model list
  and its Load (`src/webui/components/model_list.py`; ``"clinical"`` for
  Diagnosis' drawer: rows, "In use now" pinned, the latest 4 runs;
  ``"research"`` for Models: a table, every run). A page shapes it through the
  returned handle's ``view`` (`gr.State`: a task filter, groups such as a
  family, one extra column such as the lineage, a note beside Load);
  ``head``/``foot`` place the page's own components in the list's header and
  footer rows. Each preset has its own element ids (``shep-models-<preset>``),
  so both can sit in one page;
- ``ctx.served_model_changed``: a ``gr.State`` the Load sets (a new token)
  whenever what is served changed (any part of the served identity or the
  served workspace); Diagnosis listens to its ``.change`` to re-read its card;
- ``ctx.training_workspace``: this session's Training run-bar workspace (a
  ``gr.State``, a listed workspace name or None). Datasets' "Use for training ›"
  sets it and opens Training; Training's run bar reads it and writes the
  workspace it shows (the page open's, a hand choice, a running job's).
  **Every listener that writes it** (and Training's own record of its run
  bar's workspace) takes ``**ctx.training_workspace_writes``: one queued group
  of one (`TRAINING_SELECTION_CONCURRENCY`), first asked first run, so none
  writes back a workspace it started from over one chosen meanwhile;
- ``ctx.test_model``: a model a cross-link hands the Test page (a
  ``gr.State``, ``{"workspace", "key"}`` of a listed checkpoint, or None).
  Models' "Test this model ›" sets it and opens Test (``ctx.go``); the Test
  page's opening that follows chooses that workspace and checkpoint and
  clears it, so a later opening keeps the reader's own choice. It may also
  carry a data version, ``"version"`` (its label) and ``"manifest_sha256"``
  (the digest it was chosen with), both optional (Datasets › Evaluation
  data's "Open in Test ›" and "Back to Test ›"): Test chooses that version
  while it is listed with that digest, and says so when it is not. A
  hand-off with no ``"key"`` changes no model: "Back to Test ›" hands the
  version only, so Test keeps the checkpoint it had;
- ``ctx.datasets_view``: what another page asks the Datasets page to show
  on its next opening (a ``gr.State``, ``{"view", "workspace",
  "return_to"}``, or None): Test's "Import a version…" sets it to the
  Evaluation data view of its workspace, with ``"return_to": "test"``, and
  opens Datasets, which takes it and clears it as it opens.

**Toasts and unexpected errors** (LR2b; the WebUI skill's §9a, §9b): a page raises a
toast only through `notify.announce` (what happened, never a level; no page calls
``gr.Info`` and the like itself), and only from a queued event. A job that changed while
the reader was elsewhere is announced by `notify.away_notices`: a hidden job-marks box a
poll that already reads the job records writes (`notify.job_marks`), whose one queued
listener runs on its change only (LR3a wires Training's job on it, LR4 the others). An
exception a listener does not catch is the mount's guard's (`notify.guard_listeners`): it
goes to the service log, and the listener's own line (its progress line, else its one HTML
output) draws the shared unexpected-error notice. The shell places Gradio's ``.toast-wrap``
under the header and off the control in use (its head script's ``toasts()``).

**The one exception to "nothing else of another page"**: Fine-tune is
Training's second form (README §1: a base, then its task children; §8: "base
training and Fine-tune separately"). `finetune_page` uses `training_console`'s
public training-form pieces (the workspace state, the recipe settings' fields,
the parent selects, the stop question, the job status marks) and no other
page's; `tests/unit/test_webui_datasets.py` pins both.

**Recognise a component by its ``elem_id``, never by identity.** Once an
answer updates a component's properties, Gradio 6.30 keeps a rebuilt copy in
the session under the same key (a new object, with a new ``_id``;
``Blocks.postprocess_data``), and ``gr.EventData.target`` is that copy: a
handler that must tell which component fired compares ``elem_id``, never the
object or its ``_id``.

**Layout classes.** A page's top ``gr.Row`` takes ``elem_classes=["shep-page"]``
and each of its columns ``["shep-panel"]``, with its minimum width as
``--shep-panel-min`` in the page's style sheet (what its content needs;
the layout pass sums them): side by side the row fills the space under the
header and each panel scrolls inside its own region; stacked, the panels
stack and only the page scrolls. ``shep-panel-hd``,
``shep-panel-bd`` and ``shep-panel-ft`` are a panel's header, body and footer
(`src/webui/style.py`). In-page tabs: a ``gr.Radio`` with the class
``shep-seg``.

**A page's CSS** is its module's ``PAGE_CSS`` string, its selectors scoped to
its own element ids (``#shep-page-<page>``, ``#shep-tab-<tab>``, or ids and
classes the page sets), listed in ``app.PAGE_CSS``. It goes into the head's
``<style>`` with the shell's (never the mount's ``css=``, which Gradio 6.30
rewrites inside ``@media``); the test that no text is under 14 px reads the
whole head. Shared pieces (panels, tags, the model list) stay in
`src/webui/style.py`.

Shared renderers (`src/webui/components/renderers.py`: the dataset identity,
the workspace select's options ``workspace_choices``, the model row and table
row, Model Facts), the workspace reader (`workspaces.py`, ``read_workspaces``:
the server's list with each manifest's state and no absolute path, for every
page that offers a workspace), chips (`chips.py`) and the status reader
(`served_status.py`) are plain imports.
**Per browser session:** a page keeps its state in ``gr.State``, never in module
globals. **The page is always drawn light**: Gradio's dark mode (from the
system's setting or ``?__theme=dark``) is switched off by the head script, since
the dashboard's colours have no dark values; Gradio's footer (with its own
"Settings" and theme switch) is not shown.

Module: src/webui/shell.py
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

import gradio as gr

from src.webui.components.chips import CHIPS_PLACEHOLDER, read_chips
from src.webui.components.help import DESCRIBED_BY_JS, HelpRegistry, as_json_for_script
from src.webui.components.renderers import KEEP_OPEN_JS, RENDERER_HELP
from src.webui.style import (FADE_VAR, FIT, FIT_LEAST, FIT_WANT, FIT_WIDE, FLOOR_WIDTH, FOLD, FOLD_FLOOR,
                              FOLD_ROOM, FOLDED_ATTR, LAYOUT_ATTR, NARROW_ATTR, ROOMY_ATTR, RUNNING_LINE, RUNNING_MARK, SEG_WHOLE,
                              SHORT_ATTR,
                              SHORT_BELOW, TOAST_BOTTOM_VAR, TOAST_TOP_VAR, TOASTS_ATTR)

BRAND = "SHEPHERD-Advanced"

#: Level 1 (outer) tab ids and labels, in order.
CLINICAL, RESEARCH, SETTINGS = "clinical", "research", "settings"
#: Level 2 (Research) page ids.
DATASETS, TRAINING, FINETUNE, TEST, MODELS = "datasets", "training", "finetune", "test", "models"
RESEARCH_PAGES = (DATASETS, TRAINING, FINETUNE, TEST, MODELS)
DEFAULT_RESEARCH_PAGE = TRAINING

LABELS = {
    CLINICAL: "Diagnosis (clinical)",
    RESEARCH: "Research (pre-clinical)",
    SETTINGS: "⚙ Settings",
    DATASETS: "Datasets",
    TRAINING: "Training",
    FINETUNE: "Fine-tune",
    TEST: "Test",
    MODELS: "Models",
}

#: The browser title for each location.
TITLES = {
    CLINICAL: f"Diagnosis · Clinical — {BRAND}",
    SETTINGS: f"Settings — {BRAND}",
    **{page: f"{LABELS[page]} · Research — {BRAND}" for page in RESEARCH_PAGES},
}

#: **The stage of the research work each research page belongs to** (the
#: stage hint, module docstring): the one mapping, read by the research
#: tablist's name and by the head script's hint.
PREPARE, EVALUATE = "Prepare", "Evaluate"
STAGES = {DATASETS: PREPARE, TRAINING: PREPARE, FINETUNE: PREPARE, TEST: EVALUATE, MODELS: EVALUATE}
#: The hint's word before the stage ("Stage: Prepare").
STAGE_WORD = "Stage"


def _research_tablist_label() -> str:
    groups: Dict[str, list] = {}
    for page in RESEARCH_PAGES:
        groups.setdefault(STAGES[page], []).append(LABELS[page])
    return "Research pages: " + ", ".join(f"{stage} ({', '.join(pages)})"
                                          for stage, pages in groups.items())


#: The research tablist's name for a screen reader, its pages by stage
#: (`STAGES`): "Research pages: Prepare (Datasets, Training, Fine-tune),
#: Evaluate (Test, Models)".
RESEARCH_TABLIST_LABEL = _research_tablist_label()

#: **The research tabs in groups** (the owner's decision of 2026-11-22): data
#: (Datasets), training (Training, Fine-tune), evaluation (Test, Models),
#: drawn "Datasets │ Training Fine-tune │ Test Models". A visual grouping only:
#: not the stages (`STAGES`: Datasets is still Prepare), no tab moves, and the
#: tab order, the tablist's name and the stage hint are unchanged. The first
#: tab of each later group keeps a gap before it (`TAB_GROUP_GAP`), in which a
#: decorative line is drawn (`TAB_GROUP_CSS`), only while the tabs sit on one
#: line (the skill's §3). At or above the display floor (`style.FLOOR_WIDTH`)
#: they do. Below it the row is drawn at the window's own width (LR2g: no draw
#: floor) and wraps at 320 CSS px: the layout pass marks a wrapped row
#: (``data-shep-tabs-wrapped``, `tabLines`) and its separators are not drawn,
#: so no line starts with one (the design review of LR2, DR-3, 2026-12-08;
#: LR2G-DOC-1 had left it a visual-review line); the gaps stay, so the row
#: wraps where a group starts. A line that starts with a group's first tab is
#: drawn on the row's edge, as the first line is: the pass marks its tabs
#: (``data-shep-tab-pull``) and they are drawn moved back by the gap, a
#: transform that changes no layout, so nothing the pass measures moves (the
#: recheck of the integration, RC-DR3-1: "Test" started its line 20 px in).
TAB_GROUPS = ((DATASETS,), (TRAINING, FINETUNE), (TEST, MODELS))
#: The gap before a later group's first tab (the style token it reads).
TAB_GROUP_GAP = "var(--shep-tabgroup-gap)"


def _tab_group_css() -> str:
    """The tab groups' style, generated from `TAB_GROUPS` only, through the
    documented ``<elem_id>-button`` ids: the gap before each later group's
    first tab, and its separator, an empty ``::before`` (no node of the
    tablist, no role, no focus stop, no text: nothing a screen reader or the
    keyboard meets), drawn in the gap's middle, never over the tab's hit
    target, and not drawn in a row the layout pass marked wrapped; in such a
    row, the tabs of a line the pass found led by a group's first tab are
    drawn moved back by the gap (``data-shep-tab-pull``), so that line starts
    on the row's edge."""
    row = "#shep-research-nav > .tab-wrapper > .tab-container"
    rules = [f"{row}[data-shep-tabs-wrapped] > button[data-shep-tab-pull] "
             f"{{ transform: translateX(calc({TAB_GROUP_GAP} * -1)); }}"]
    for group in TAB_GROUPS[1:]:
        tab = f"{row} > #{page_elem_id(group[0])}-button"
        rules.append(f"{tab} {{ position: relative; margin-inline-start: {TAB_GROUP_GAP} !important; }}")
        rules.append(f"{tab}::before {{ content: \"\"; position: absolute; top: 8px; bottom: 8px; "
                     f"inset-inline-start: calc({TAB_GROUP_GAP} / -2 - 0.5px); width: 1px; "
                     "background: var(--shep-border-2); pointer-events: none; }")
        wrapped = tab.replace(".tab-container >", ".tab-container[data-shep-tabs-wrapped] >")
        rules.append(f"{wrapped}::before {{ display: none; }}")
    return "\n".join(rules) + "\n"


#: **Where a notice's next step may lead** (`renderers.notice_block`'s
#: ``data-shep-go`` and ``data-shep-focus``): each page by its id, with the
#: elements on it whose heading the link may focus. The head script opens
#: only a page listed here and focuses only an element listed for it.
GO_TARGETS = {SETTINGS: ("shep-dl",), **{page: () for page in RESEARCH_PAGES}}

#: The shared timers' periods, in seconds.
FAST_SECONDS = 1.5
SLOW_SECONDS = 5.0


def plain_html(value: Any = "", *, js_on_load: Optional[str] = None, **kwargs: Any) -> Any:
    """A ``gr.HTML`` for HTML the dashboard renders itself: without Gradio's
    default prose CSS (which restyles tables, buttons and paragraphs inside
    it) and without its default click script; pass ``js_on_load`` for one of
    your own (``trigger('click', {...})``). **Its disclosures stay as the
    reader left them across every drawing** (`renderers.KEEP_OPEN_JS`, before
    any script of its own): whatever event draws it again, a poll's, a
    tick's, a render's or the reader's own act's (a field edited, a Load, an
    order changed), and whatever it then holds, since what an HTML holds is
    its renderers' choice at run time. The chart figures take the same."""
    classes = kwargs.pop("elem_classes", None) or []
    classes = [classes] if isinstance(classes, str) else list(classes)
    return gr.HTML(value, apply_default_css=False, js_on_load=KEEP_OPEN_JS + (js_on_load or ""),
                   elem_classes=["shep-html", *classes], **kwargs)


def progress_on(component: Any, *, elapsed: bool = False) -> dict[str, Any]:
    """**Where a listener shows that it runs, and how** (the page contract's two
    rules on progress; the WebUI skill's §6 and §9; BACKLOG 88, the R12 review's
    T88-R1 and N3, 2026-12-01): the listener's ``show_progress`` and
    ``show_progress_on`` (``**progress_on(line)``), naming `component`, the
    act's own line, in view whenever the reader acts (beside or right under the
    control that starts it, or a line of its area's head or foot; never a
    region's content: the R12 recheck's R3-N2). A ``gr.HTML`` there is given
    `style.RUNNING_MARK`, so while the act runs it draws the running mark, the
    spinner and "Running", on its first line, in the place of its own words
    (Gradio's ``"minimal"`` draws nothing there but a dim). With `elapsed`, an
    act that runs for seconds by design shows Gradio's own spinner and elapsed
    time over its region instead
    (``"full"``: Diagnosis' Run, a model's Load, Settings' Apply). Any other
    component (a select a reload fills) shows Gradio's own timer on it."""
    if not elapsed and isinstance(component, gr.HTML):
        classes = component.elem_classes or []
        classes = [classes] if isinstance(classes, str) else list(classes)
        if RUNNING_MARK not in classes:
            component.elem_classes = [*classes, RUNNING_MARK]
    return {"show_progress": "full" if elapsed else "minimal", "show_progress_on": [component]}


def running_line(elem_id: str) -> Any:
    """**A line beside the control that starts an act, saying only that it runs**
    (the page contract's progress rules; 2026-12-01, the R12 recheck's R3-N2):
    an empty ``gr.HTML`` of `style.RUNNING_LINE`, placed in the control's row of
    fields (``shep-field-row``), for an act whose answer lands where the reader
    may not see it (a table under the region's edge, a note under the act's
    row). Named with `progress_on`, it is drawn only while its act runs, and it
    takes no room in the row, so no control moves or is squeezed: placed just
    before a control the row pushes to its end, its mark is drawn in the room
    before the control, on its line; placed last in a row of labelled fields,
    at the row's top right, in the labels' line."""
    return plain_html("", elem_id=elem_id, elem_classes=["shep-field-aside", RUNNING_LINE])


#: **A single select's pick, as the browser saw it** (`picked`; G2 of LR1's
#: findings, 2026-12-08). Gradio 6.30's single-select Dropdown ends a pick by
#: blurring its own box: inside the mousedown on an option, or in the
#: microtasks of the Enter that chose (an option reached with the arrow keys,
#: the one a typed filter put first, or the value already chosen); any other
#: blur (Tab, a click elsewhere, a script taking the focus away) chose
#: nothing, and Gradio's events cannot tell the two apart. So the box an
#: option's mousedown or an Enter is in stays armed until that task ends, and
#: its blur while armed is recorded as a pick, which the select's own blur
#: step takes once (``ShepPicks.take``, `_PICK_TAKES_JS`). Its listeners run
#: in the capture phase, before Gradio's own: no event is stopped, and nothing
#: Gradio draws or keeps is changed.
PICKS_HEAD = "<script>" + r"""
(function () {
  if (window.ShepPicks) { return; }
  var armed = null, picks = new WeakSet();
  function arm(box) { armed = box; setTimeout(function () { if (armed === box) { armed = null; } }, 0); }
  document.addEventListener('keydown', function (e) {
    var t = e.target;
    if (e.key === 'Enter' && t && t.matches && t.matches('input[role="combobox"]')) { arm(t); }
  }, true);
  document.addEventListener('mousedown', function (e) {
    var option = e.target && e.target.closest ? e.target.closest('[role="listbox"] [role="option"]') : null;
    var list = option ? option.closest('[role="listbox"]') : null;
    var box = list && list.id
      ? document.querySelector('input[role="combobox"][aria-controls="' + CSS.escape(list.id) + '"]') : null;
    if (box) { arm(box); }
  }, true);
  window.addEventListener('blur', function (e) {
    if (armed && e.target === armed) { picks.add(armed); armed = null; }
  }, true);
  window.ShepPicks = {take: function (selector) {
    var box = document.querySelector(selector);
    if (!box || !picks.has(box)) { return false; }
    picks.delete(box);
    return true;
  }};
})();
""" + "</script>"

#: **A select's list the focus has left says it is closed** (G1's state for
#: assistive technology, LR2G-A11Y-1; the planner of 2026-12-08). The shell
#: draws a select's option list only while the focus is in its select
#: (`style.SHELL_CSS`, G1), and Gradio 6.30 keeps its own ``show_options``
#: (``aria-expanded="true"`` on the box) after the real Tab has left, so a
#: screen reader heard an open list that was not drawn. While the focus is out
#: of its select, a box Gradio says is expanded is said collapsed; when the
#: focus comes back to a select whose list Gradio still holds (its listbox in
#: the select), what Gradio said is put back. Gradio's own state is never
#: changed: a box it opens or closes itself takes Gradio's word, and this only
#: says what the style sheet draws.
SELECT_EXPANDED_HEAD = "<script>" + r"""
(function () {
  if (window.ShepExpanded) { return; }
  var BOX = ':scope > .wrap-inner input[role="combobox"]', said = new WeakSet();
  function wrapOf(el) {
    var w = el && el.closest ? el.closest('.wrap') : null;
    return w && w.querySelector(BOX) ? w : null;
  }
  function settle(w) {
    var box = w.querySelector(BOX);
    if (box && box.getAttribute('aria-expanded') === 'true' && !w.matches(':focus-within')) {
      said.add(box); box.setAttribute('aria-expanded', 'false');
    }
  }
  new MutationObserver(function (records) {
    for (var i = 0; i < records.length; i++) {
      var w = wrapOf(records[i].target);
      if (w) { settle(w); }
    }
  }).observe(document.documentElement, {subtree: true, attributes: true, attributeFilter: ['aria-expanded']});
  document.addEventListener('focusout', function (e) {
    var w = wrapOf(e.target);
    if (w && !w.contains(e.relatedTarget)) { setTimeout(function () { settle(w); }, 0); }
  }, true);
  document.addEventListener('focusin', function (e) {
    var w = wrapOf(e.target), box = w ? w.querySelector(BOX) : null;
    if (box && said.has(box)) {
      said.delete(box);
      if (w.querySelector(':scope > .options') && box.getAttribute('aria-expanded') === 'false') {
        box.setAttribute('aria-expanded', 'true');
      }
    }
  }, true);
  window.ShepExpanded = true;
})();
""" + "</script>"

#: The select's blur step (in the browser only, no request): its pick count
#: one up when the blur ended a pick (`PICKS_HEAD`), else the same count,
#: which Gradio does not take as a change. On a page served without the
#: dashboard's head (no ``ShepPicks``) every blur counts, as before G2.
_PICK_TAKES_JS = ("(n) => (!window.ShepPicks || window.ShepPicks.take(__BOX__))"
                  " ? (Number(n) || 0) + 1 : n")


def picked(control: Any) -> Any:
    """**The one event of an operator's choice in a select**, for a listener
    to wire (``picked(select)(fn, …)``, or a trigger of ``gr.on``): once per
    option chosen, by pointer or by keys (an option clicked; one reached with
    the arrow keys, or put first by a typed filter, and taken with Enter; the
    value already chosen, chosen again), never for the page's own write of its
    value, and never for a focus that chose nothing.

    Gradio 6.30's single-select Dropdown (measured, the WebUI ledger's UI-11)
    sends ``input`` on every blur and once more for an option clicked (the
    click, then the blur it causes): two requests for one pick, and one for a
    focus that chose nothing. Its ``select`` is not sent for an option chosen
    with the arrow keys and Enter, and ``change`` follows the server's own
    writes of the value too (a page that writes a select back would start its
    listener again) and misses the value already chosen, chosen again. Its
    ``blur`` comes once per option chosen either way and never from a write,
    but also for a focus that chose nothing: Tab passing through the select
    sent a request (on Training with Continue… open it drew the run view anew
    and dimmed "▸ Continue Training": G2 of LR1's findings). So the select's
    blur runs a step in the browser only (`_PICK_TAKES_JS`), which counts it
    in a hidden number when the shell's head script saw it end a pick
    (`PICKS_HEAD`), and the choice is that number's change: one request per
    pick, none for a blur that chose nothing. The number and the step are
    made once per select, by its first `picked`. Every other control (a
    Radio, a multiselect Dropdown, a Checkbox) keeps its ``input``, which it
    sends once per change.

    **A listener keeps every choice** (``trigger_mode="multiple"``): with
    Gradio's default ("once") the browser drops a choice made while the
    listener still answers the one before it, and the session keeps that one
    under the select showing the next (OPS-C-R2: A, then B while A's read
    ran, then A again, left B's read for good). An action that uses the
    choice checks it first (`unread_choice`)."""
    if isinstance(control, gr.Dropdown) and not getattr(control, "multiselect", False):
        picks = getattr(control, "_shep_picks", None)
        if picks is None:
            if not control.elem_id:
                control.elem_id = f"shep-pick-{control._id}"
            box = f'#{control.elem_id} input[role="combobox"]'
            picks = gr.Number(value=0, visible=False, elem_classes=["shep-picks"])
            control.blur(None, inputs=[picks], outputs=[picks], show_progress="hidden",
                         js=_PICK_TAKES_JS.replace("__BOX__", json.dumps(box)))
            control._shep_picks = picks
        return picks.change
    return control.input


#: **What an action says of a choice not read yet** (`unread_choice`;
#: ``{what}`` is the select's label), after the page's own lead ("Not
#: started: "; on the Test page, before its "Nothing was started.").
UNREAD_CHOICE = ("the {what} you chose is still being read. Try again once it shows, or choose "
                 "it again.")


def unread_choice(*choices: Tuple[str, Any, Any]) -> Optional[str]:
    """**The submit boundary of a select's choice** (OPS-C-R2, the external
    review of 6a2d52e): an action that uses what a select chose (a start)
    takes the select's value in its own request, as the reader sees it, and
    is refused while the session's state was read for another choice.

    A choice is read by later events (its `picked` listener, then the lists
    written after it, each a request of its own), and a ``gr.State`` is read
    when the action runs: a Start pressed while that reading was on its way,
    or after it failed, read the state of the choice before (Fine-tune
    started on the dataset and the base shown before the one chosen; the
    Training run bar's Start on its dataset before). Each of `choices` is
    ``(what, shown, read)``: the select's label, its value as the action's
    own request carries it, and the value the state was read for. Returns
    `UNREAD_CHOICE` for the first whose two differ (the action then does
    nothing), else None. Nothing waits and nothing is locked: once the
    reading lands the two agree and the same action goes through; a reading
    that failed is made again by choosing again."""
    for what, shown, read in choices:
        if shown != read:
            return UNREAD_CHOICE.format(what=what)
    return None


def tab_elem_id(tab: str) -> str:
    return f"shep-tab-{tab}"


def page_elem_id(page: str) -> str:
    return f"shep-page-{page}"


#: The tab groups' style (`_tab_group_css`), for the head's style element
#: (`app.dashboard_head`).
TAB_GROUP_CSS = _tab_group_css()

#: **The compact navigation's words** (LR2i; the module docstring): each area's name in the
#: control, the full descriptions ("Diagnosis (clinical)", `LABELS`) folding into its list.
AREA_WORDS = {CLINICAL: "Diagnosis", RESEARCH: "Research", SETTINGS: "Settings"}
#: The list's name for a screen reader.
COMPACT_NAV_LABEL = "Areas and pages"


def _compact_nav() -> dict:
    """What the compact navigation's list holds, from the shell's own mappings only: the
    areas in their tab order, the research pages in `TAB_GROUPS` under the stage each group
    belongs to (`STAGES`, its label the stage hint's words), every item named by `LABELS`."""
    stages: list = []
    for group in TAB_GROUPS:
        stage = STAGES[group[0]]
        assert all(STAGES[page] == stage for page in group), group
        if not stages or stages[-1]["stage"] != stage:
            stages.append({"stage": stage, "label": f"{STAGE_WORD}: {stage}", "groups": []})
        stages[-1]["groups"].append([{"id": page, "label": LABELS[page]} for page in group])
    return {"label": COMPACT_NAV_LABEL, "words": AREA_WORDS, "labels": LABELS,
            "areas": [{"id": CLINICAL, "label": LABELS[CLINICAL]},
                      {"id": RESEARCH, "label": LABELS[RESEARCH], "stages": stages},
                      {"id": SETTINGS, "label": LABELS[SETTINGS]}]}


#: The compact navigation's list (`_compact_nav`), for the head script.
COMPACT_NAV = _compact_nav()


@dataclass
class PageContext:
    """What every page builder is given (the page contract, module docstring)."""

    blocks: Any
    help: HelpRegistry
    nav: Any
    research_nav: Any
    timer_fast: Any
    timer_slow: Any
    chips: Any
    served_model_changed: Any
    training_workspace: Any
    #: The id of the page shown (`gr.State`): clinical, settings or a research page.
    location: Any = None
    #: A model handed to the Test page by a cross-link (`gr.State`, the module
    #: docstring), taken and cleared by its next opening.
    test_model: Any = None
    #: The view another page asks Datasets to open with (`gr.State`, the module
    #: docstring), taken and cleared by its next opening.
    datasets_view: Any = None
    #: The research page shown under Research (`gr.State`), Training at first.
    research_page: Any = None
    #: A model handed to Models by a cross-link (`gr.State`: ``{"workspace", "run"}``,
    #: Datasets' "Show it in Models ›"), taken and cleared by Models' next opening.
    models_pick: Any = None
    #: The package job displays the reader closed in this browser tab, on either page
    #: (`gr.State`: each job's id to its `package_panel.shown_key`, `package_panel.closing`),
    #: so Close on Models or Datasets dismisses it on both (review UX-7), and a Close of one job
    #: never undoes another's (review RC-N1).
    package_closed: Any = None
    #: One `gr.State` per research page, bumped each time that page is shown.
    page_tokens: Dict[str, Any] = field(default_factory=dict)
    tabs: Dict[str, Any] = field(default_factory=dict)

    @property
    def nav_outputs(self) -> list:
        """The outputs a cross-link returns `go` for: both levels and the
        research page shown (so Research's own refresh, when the cross-link
        switches to it, is the target page's and no other's)."""
        return [self.nav, self.research_nav, self.research_page]

    @staticmethod
    def go(page: str) -> Tuple[Any, Any, Any]:
        """Updates for `nav_outputs` that open `page`: a level-1 id (clinical,
        research, settings) or a research page id."""
        if page in RESEARCH_PAGES:
            return gr.Tabs(selected=RESEARCH), gr.Tabs(selected=page), page
        if page in (CLINICAL, RESEARCH, SETTINGS):
            return gr.Tabs(selected=page), gr.update(), gr.update()
        raise ValueError(f"no page {page!r}")

    @staticmethod
    def no_nav() -> Tuple[Any, Any, Any]:
        return gr.update(), gr.update(), gr.update()

    @property
    def chip_refresh(self) -> Dict[str, Any]:
        """Keyword arguments for ``.then(**ctx.chip_refresh)``: both chips read
        again for the request that made the gated act."""
        return {"fn": read_chips, "inputs": None, "outputs": [self.chips], "queue": False,
                "show_progress": "hidden"}

    @property
    def training_workspace_writes(self) -> Dict[str, Any]:
        """Keyword arguments for every listener that writes
        ``training_workspace`` (or Training's own record of its run bar's
        workspace): one queued group of one (`TRAINING_SELECTION_CONCURRENCY`)."""
        return {"concurrency_id": TRAINING_SELECTION_CONCURRENCY, "concurrency_limit": 1}

    def on_page_open(self, page: str, kwargs: Dict[str, Any]) -> Any:
        """Run an event (``fn``, ``inputs``, ``outputs``, …) each time `page` is
        shown: Diagnosis' or Settings' tab ``select``; for a research page, the
        change of its token, which the shell bumps when its tab is selected and
        when Research is selected while it is the page shown (returning to
        Research shows that page as it is now, and only that page). Returns the
        event, so a step can follow it (``.then``)."""
        if page in RESEARCH_PAGES:
            return self.page_tokens[page].change(**kwargs)
        if page in self.tabs:
            return self.tabs[page].select(**kwargs)
        raise ValueError(f"no page {page!r}")

    def create_model_list(self, preset: str = "clinical", **kwargs: Any) -> Any:
        """The one shared model list and its Load, built here (`model_list`)."""
        from src.webui.components.model_list import create_model_list

        return create_model_list(self, preset, **kwargs)


def standalone_context(blocks: Any, help_registry: Optional[HelpRegistry] = None) -> PageContext:
    """A context for building one page alone (a test, a prototype): real
    components for everything a page may use, created in the current
    ``gr.Blocks``; no navigation is shown around the page."""
    with gr.Column(visible=False):
        chips = plain_html(CHIPS_PLACEHOLDER)
        with gr.Tabs() as nav:
            with gr.Tab("Research", id=RESEARCH) as research_tab:
                with gr.Tabs() as research_nav:
                    pass
    return PageContext(
        blocks=blocks, help=help_registry or HelpRegistry(), nav=nav, research_nav=research_nav,
        timer_fast=gr.Timer(FAST_SECONDS, active=False), timer_slow=gr.Timer(SLOW_SECONDS, active=False),
        chips=chips, served_model_changed=gr.State(None), training_workspace=gr.State(None),
        location=gr.State(CLINICAL), test_model=gr.State(None), datasets_view=gr.State(None),
        research_page=gr.State(DEFAULT_RESEARCH_PAGE), models_pick=gr.State(None),
        package_closed=gr.State(None),
        page_tokens={page: gr.State(0) for page in RESEARCH_PAGES},
        tabs={RESEARCH: research_tab})


def _shown(page: str) -> Callable[[], str]:
    def shown() -> str:
        return page
    shown.__name__ = f"_shown_{page}"
    return shown


#: **Every event that writes the session's location** (Diagnosis', Settings',
#: Research's and each research tab's select) runs one at a time, in the order
#: they were sent, each sent once per selection (`LOCATION_WRITES`): the
#: second of a pair sees the location the first set (`_open_research`) (UI-14,
#: B46-mount: it ran without the queue, so a slow answer set the location to
#: Diagnosis while Models was shown, and Models' poll did nothing). A select
#: that a page's mount fires (Diagnosis' tab, about 1.5 s after the page
#: loads, later after a reload's restore) never writes its page over one
#: opened after it: each writer writes only for the page shown as it was sent
#: (`SENT_JS`, `_written`).
OPEN_PAGE_CONCURRENCY = "shep-open-research-page"
#: The keyword arguments of every location writer (`OPEN_PAGE_CONCURRENCY`).
#: ``trigger_mode="multiple"``: with Gradio's default a select asked while
#: the same listener's event waits in the group would be dropped.
LOCATION_WRITES = {"concurrency_id": OPEN_PAGE_CONCURRENCY, "concurrency_limit": 1,
                   "trigger_mode": "multiple"}
#: Where the head script keeps this browser tab's page (``sessionStorage``).
KEPT_PAGE = "shep-location"
#: **What every location writer hands over as it is sent** (`ShepShell.sent`):
#: the page this browser tab shows then and when ("<page> <ms>", the page's
#: own clock), in a hidden box in front of the writer's own inputs. Ordering
#: the writers (`LOCATION_WRITES`) is not enough: Gradio sends a tab's select
#: when the tab mounts, and Diagnosis' mounts late, after a reload's restore
#: (or a hand) has already opened another page (UI-14, V-RB1-1). So a writer
#: writes only for its own page while it is the one shown, and never over a
#: write sent after it (`_written`).
SENT_JS = "(...args) => [window.ShepShell ? window.ShepShell.sent() : '', ...args.slice(1)]"

#: The one queued group of every listener that writes a session's Training
#: run-bar workspace (``PageContext.training_workspace`` and Training's own
#: record of it; `PageContext.training_workspace_writes`): Datasets' "Use for
#: training ›" and, on Training, the page open, the select, the change of
#: ``training_workspace`` and every render of the run bar, the one the fast
#: poll hands a running job's workspace to included. Gradio 6.30 reads a
#: ``gr.State`` when an event starts and writes it when the event ends and
#: orders no two events otherwise, so a late one wrote back the workspace it
#: started from. The group is the server's, as the Test page's selection group
#: is: two sessions' events wait for each other too.
TRAINING_SELECTION_CONCURRENCY = "shep-training-selection"


def _open_research(location: Any, research_page: Any, *tokens: Any) -> Tuple[Any, ...]:
    """Research selected: the research page shown is the one to refresh (its
    token bumped); the other pages' tokens stay, so they do no work.

    **Once per opening.** On the first opening of Research, and on a
    cross-link that changes the research page too, Gradio also fires the
    inner tab's select (on mounting it, or on switching it). Whichever of the
    two runs first refreshes the page and sets the location to it; the other
    finds the page already shown (`location`) and leaves its token. The two
    run one at a time (`OPEN_PAGE_CONCURRENCY`)."""
    page = research_page if research_page in RESEARCH_PAGES else DEFAULT_RESEARCH_PAGE
    if location == page:
        return (page, *(gr.update() for _ in tokens))
    bumped = tuple((t or 0) + 1 if p == page else gr.update()
                   for p, t in zip(RESEARCH_PAGES, tokens, strict=True))
    return (page, *bumped)


def _open_page(page: str) -> Callable[[Any, Any], Tuple[Any, Any, Any]]:
    """A research page's tab selected: it is the page shown and is refreshed,
    unless it already is (Research's select refreshed it for this opening)."""
    def open_page(location: Any, token: Any) -> Tuple[Any, Any, Any]:
        return page, page, (gr.update() if location == page else (token or 0) + 1)
    open_page.__name__ = f"_open_{page}"
    return open_page


def _sent(value: Any) -> Tuple[Optional[str], float]:
    """The page the browser showed when a writer was sent, and when
    (`SENT_JS`); ``(None, 0.0)`` when the head script gave nothing."""
    parts = value.split() if isinstance(value, str) else []
    if len(parts) == 2:
        try:
            return parts[0], float(parts[1])
        except ValueError:
            pass
    return None, 0.0


def _written(writer: Callable[..., Any], ours: Callable[[str], bool],
             outputs: int) -> Callable[..., Tuple[Any, ...]]:
    """`writer` as a location writer: given what the browser handed over as it
    was sent (`SENT_JS`) and the time of the last write applied, it writes
    (its own outputs, then that time) only when the page shown then is its
    own (`ours`) and it was sent no earlier than the write applied last; else
    it changes nothing. A select a tab's mount sends while another page is
    shown, or one that arrives after a later one, never moves the session's
    location off the page shown. With no head script it writes as asked."""
    def write(sent: Any, last: Any, *inputs: Any) -> Tuple[Any, ...]:
        shown, at = _sent(sent)
        if shown is not None and (not ours(shown) or at < (last or 0.0)):
            return tuple(gr.update() for _ in range(outputs + 1))
        answer = writer(*inputs)
        answer = answer if isinstance(answer, tuple) else (answer,)
        return (*answer, at if shown is not None else gr.update())
    write.__name__ = writer.__name__
    return write


def _restore(kept: Any) -> Tuple[Any, Any, Any]:
    """**The page this browser tab showed before it was loaded again**
    (UI-14): `kept` is the page id the head script kept (`KEPT_PAGE`). A
    research page or Settings is opened as a cross-link opens it
    (`PageContext.go`: both levels and the research page shown, so only that
    page refreshes); Diagnosis, nothing kept or a value no page has leaves
    the first screen. It opens a page and nothing else: the page reads its
    state as any opening does."""
    if isinstance(kept, str) and (kept in RESEARCH_PAGES or kept == SETTINGS):
        return PageContext.go(kept)
    return PageContext.no_nav()


def _brand_html() -> str:
    """The product's name: the page's one level-1 heading (a page title for a
    screen reader's heading list; the panels' titles are h2), drawn as it was
    (`.shep-brand`)."""
    return f'<h1 class="shep-brand">{BRAND}</h1>'


def build_shell(blocks: Any, pages: Dict[str, Callable[[PageContext], None]],
                *, help_registry: Optional[HelpRegistry] = None) -> PageContext:
    """Lay out the header, the two navigation levels and every page.

    `pages` maps every page id (clinical, datasets, training, finetune, test,
    models, settings) to its builder; a missing one is a ``KeyError``. Returns the
    context the pages were given."""
    # The package panel's topics (`package_panel.TOPIC_HELP`): drawn by both Datasets and
    # Models, so registered once here, beside the shared renderers' own. Imported here: the
    # panel's module reads the build's, which reads this one.
    from src.webui.components.package_panel import TOPIC_HELP as PACKAGE_HELP

    registry = help_registry or HelpRegistry()
    registry.topics(RENDERER_HELP)
    registry.topics(PACKAGE_HELP)
    served_model_changed = gr.State(None)
    training_workspace = gr.State(None)
    test_model = gr.State(None)
    datasets_view = gr.State(None)
    models_pick = gr.State(None)
    package_closed = gr.State(None)
    location = gr.State(CLINICAL)
    research_page = gr.State(DEFAULT_RESEARCH_PAGE)
    page_tokens = {page: gr.State(0) for page in RESEARCH_PAGES}
    # Timers outside gr.Tabs: one in an unopened tab never ticks (Gradio 6.30).
    timer_fast = gr.Timer(FAST_SECONDS)
    timer_slow = gr.Timer(SLOW_SECONDS)
    # Created first and placed later, so every page, Diagnosis included, can
    # cross-link to a research page (`ctx.go`).
    research_nav = gr.Tabs(selected=DEFAULT_RESEARCH_PAGE, overflow_behavior="wrap",
                           elem_id="shep-research-nav", render=False)
    with gr.Column(elem_id="shep-shell", elem_classes=["shep-shell"]):
        plain_html(_brand_html(), elem_id="shep-brand")
        chips = plain_html(CHIPS_PLACEHOLDER, elem_id="shep-chips")
        with gr.Tabs(selected=CLINICAL, overflow_behavior="wrap", elem_id="shep-nav") as nav:
            tabs: Dict[str, Any] = {}
            ctx = PageContext(blocks=blocks, help=registry, nav=nav, research_nav=research_nav,
                              timer_fast=timer_fast, timer_slow=timer_slow, chips=chips,
                              served_model_changed=served_model_changed,
                              training_workspace=training_workspace, location=location,
                              test_model=test_model, datasets_view=datasets_view,
                              research_page=research_page, models_pick=models_pick,
                              package_closed=package_closed, page_tokens=page_tokens,
                              tabs=tabs)
            with gr.Tab(LABELS[CLINICAL], id=CLINICAL, elem_id=tab_elem_id(CLINICAL),
                        elem_classes=["shep-tab"]) as clinical_tab:
                tabs[CLINICAL] = clinical_tab
                pages[CLINICAL](ctx)
            with gr.Tab(LABELS[RESEARCH], id=RESEARCH, elem_id=tab_elem_id(RESEARCH),
                        elem_classes=["shep-tab"]) as research_tab:
                tabs[RESEARCH] = research_tab
                research_nav.render()
                with research_nav:
                    for page in RESEARCH_PAGES:
                        with gr.Tab(LABELS[page], id=page, elem_id=page_elem_id(page),
                                    elem_classes=["shep-page-tab"]) as page_tab:
                            tabs[page] = page_tab
                            pages[page](ctx)
            with gr.Tab(LABELS[SETTINGS], id=SETTINGS, alignment="right",
                        elem_id=tab_elem_id(SETTINGS), elem_classes=["shep-tab"]) as settings_tab:
                tabs[SETTINGS] = settings_tab
                pages[SETTINGS](ctx)
    # Where this session is: the page shown, and the research page to refresh
    # when Research is selected (only that one, and once: Gradio also selects
    # a research tab when it first mounts and when a cross-link switches to
    # it; `_open_research`). The events that bump a token go through the
    # queue: Gradio 6.30 dispatches a State's ``.change`` only from a queued
    # event's answer (an answer to a ``queue=False`` POST carries no changed
    # states). Each writer is given the page shown as it was sent, and writes
    # only for its own page and never over a later write (`_written`).
    sent = gr.Textbox(visible=False, elem_id="shep-sent-page")
    written_at = gr.State(0.0)
    for tab in (CLINICAL, SETTINGS):
        tabs[tab].select(_written(_shown(tab), tab.__eq__, 1), [sent, written_at],
                         [location, written_at], show_progress="hidden", js=SENT_JS,
                         **LOCATION_WRITES)
    tokens = [page_tokens[page] for page in RESEARCH_PAGES]
    tabs[RESEARCH].select(_written(_open_research, RESEARCH_PAGES.__contains__, 1 + len(tokens)),
                          [sent, written_at, location, research_page, *tokens],
                          [location, *tokens, written_at], show_progress="hidden", js=SENT_JS,
                          **LOCATION_WRITES)
    for page in RESEARCH_PAGES:
        tabs[page].select(_written(_open_page(page), page.__eq__, 3),
                          [sent, written_at, location, page_tokens[page]],
                          [location, research_page, page_tokens[page], written_at],
                          show_progress="hidden", js=SENT_JS, **LOCATION_WRITES)
    # A reload comes back on the page this browser tab showed (`_restore`):
    # the head script hands over the page it kept, the answer opens it as a
    # cross-link does, and the script keeps the page shown again from then.
    kept = gr.Textbox(visible=False, elem_id="shep-kept-page")
    blocks.load(_restore, [kept], ctx.nav_outputs, show_progress="hidden",
                js="() => (window.ShepShell ? window.ShepShell.kept : '')").then(
        None, js="() => { if (window.ShepShell) { window.ShepShell.restored(); } }")
    # The chips: on load, on the slow timer and after every gated act, each
    # read for the request that asked, with no queue (plain POST, no SSE).
    blocks.load(**ctx.chip_refresh)
    timer_slow.tick(**ctx.chip_refresh)
    # Last: every listener of the shell and its pages exists.
    no_hidden_progress_targets(blocks)
    return ctx


def no_hidden_progress_targets(blocks: Any) -> int:
    """**A listener that shows no progress has no progress targets** (the page
    contract, module docstring; BACKLOG 88): every listener of `blocks` with
    ``show_progress="hidden"`` and no ``show_progress_on`` of its own is given
    ``show_progress_on=[]``, so Gradio's browser client keeps none of its outputs
    among the components every event's status pass visits (none would show its
    progress). Its events still run that pass over what is in the record: the
    components the listeners that show progress name, one each (the next rule
    of the page contract), and the inputs of every listener whose event has
    completed, which Gradio keeps there (corrected 2026-12-01: this said its
    events write no loading status).
    Returns how many listeners it changed."""
    changed = 0
    for fn in blocks.fns.values():
        if fn.show_progress == "hidden" and fn.show_progress_on is None:
            fn.show_progress_on = []
            changed += 1
    return changed


def help_texts(registry: HelpRegistry) -> Any:
    """The hidden container of every registered help text: created after every
    page has registered its help (it may sit anywhere in the page)."""
    return plain_html(registry.texts_html(), elem_id="shep-help-texts",
                   elem_classes=["shep-help-texts-block"])


# ---------------------------------------------------------------------------
# The browser side: the title and the header row
# ---------------------------------------------------------------------------
_SHELL_JS = r"""
(function () {
  if (window.ShepShell) { return; }
  // Always light: the dashboard's colours have no dark values, so Gradio's
  // dark mode (the system's setting, or ?__theme=dark) would leave light text
  // on the light page. Its class is kept off the body, and the address asks
  // for light, so a reload (Gradio reloads after a lost connection) starts so.
  function light() {
    if (document.body && document.body.classList.contains('dark')) { document.body.classList.remove('dark'); }
  }
  try {
    var here = new URL(window.location.href);
    if (here.searchParams.get('__theme') !== 'light') {
      here.searchParams.set('__theme', 'light');
      window.history.replaceState(window.history.state, '', here.toString());
    }
  } catch (err) { /* the address stays; the class is still kept off */ }
  light();
  if (document.body) {
    new MutationObserver(light).observe(document.body, {attributes: true, attributeFilter: ['class']});
  }
  var TITLES = __TITLES__, RESEARCH = 'research', DEFAULT_PAGE = '__DEFAULT__';
  // The page this browser tab showed (`KEPT_PAGE`), read before Gradio draws
  // the first screen: the page load hands it to the shell (`_restore`), and
  // nothing is kept again until that answer is in (`restored`) or the
  // operator picks a tab, so the first screen drawn never overwrites it.
  var KEPT = '__KEPT__', kept = '', restoring = false;
  try { kept = window.sessionStorage.getItem(KEPT) || ''; } catch (err) { kept = ''; }
  restoring = kept !== '';
  function keep(key) {
    if (restoring || !key) { return; }
    try { if (window.sessionStorage.getItem(KEPT) !== key) { window.sessionStorage.setItem(KEPT, key); } }
    catch (err) { /* nothing kept: a reload starts on Diagnosis */ }
  }
  document.addEventListener('click', function (e) {
    if (restoring && e.isTrusted && e.target && e.target.closest && e.target.closest('[role="tab"]')) {
      restoring = false;
    }
  }, true);
  var TABLIST_LABELS = {'shep-nav': 'Area', 'shep-research-nav': __RESEARCH_LABEL__};
  function selected(navId) {
    var b = document.querySelector('#' + navId + ' > .tab-wrapper [role="tab"][aria-selected="true"]');
    return b ? b.getAttribute('data-tab-id') : null;
  }
  function shownKey() {
    var outer = selected('shep-nav') || 'clinical';
    return outer === RESEARCH ? (selected('shep-research-nav') || DEFAULT_PAGE) : outer;
  }
  // What a location writer hands over as it is sent (`SENT_JS`): the page
  // shown now and when, by this page's clock.
  // Each location writer's send (SENT_JS) is counted: goTo waits for Research's first opening by
  // it (below).
  var sends = 0;
  function sent() { sends += 1; return shownKey() + ' ' + performance.now(); }
  function title() {
    var key = shownKey();
    var want = TITLES[key];
    if (want && document.title !== want) { document.title = want; }
    if (selected('shep-nav')) { keep(key); }
  }
  function labels() {
    for (var id in TABLIST_LABELS) {
      var list = document.querySelector('#' + id + ' > .tab-wrapper [role="tablist"]');
      if (list && list.getAttribute('aria-label') !== TABLIST_LABELS[id]) {
        list.setAttribute('aria-label', TABLIST_LABELS[id]);
      }
    }
  }
  // **The stage hint** (module docstring): plain text after the research
  // pages' tablist, never inside it, saying which stage (STAGES) the page
  // shown belongs to; hidden when no research page is shown. Written from
  // the tab selected on every pass (a click, a key, a cross-link, a reload's
  // restore), its words by textContent, and put back when Gradio draws the
  // row again. It reads no job state and is no control.
  var STAGES = __STAGES__, STAGE_WORD = __STAGE_WORD__;
  function stage() {
    var row = document.querySelector('#shep-research-nav > .tab-wrapper');
    if (!row) { return; }
    var hint = row.querySelector(':scope > .shep-stage');
    if (!hint) {
      hint = document.createElement('p');
      hint.className = 'shep-stage';
      var word = document.createElement('span');
      word.className = 'shep-stage-k';
      word.textContent = STAGE_WORD + ':';
      var value = document.createElement('span');
      value.className = 'shep-stage-v';
      hint.appendChild(word);
      hint.appendChild(document.createTextNode(' '));
      hint.appendChild(value);
    }
    if (row.lastElementChild !== hint) { row.appendChild(hint); }
    var want = STAGES[shownKey()] || '', shown = hint.querySelector('.shep-stage-v');
    if (shown.textContent !== want) { shown.textContent = want; }
    if (hint.hidden !== !want) { hint.hidden = !want; }
  }
  // Row 1 holds the brand, the area switch, the chips and Settings. When they
  // do not fit on one row (at the display floor's width, a GPU chip naming a
  // long holder), the chips and Settings move onto a line of their own, under
  // the area switch: the chips sit where that line starts, measured, so they
  // never cover a tab.
  // **The one layout decision** (the layout rule, R-ARR, module docstring): the arrangement is
  // chosen by width. A window wider than tall tries side by side first: at least the display
  // floor's width, and the page shown fits by its panels' own minimum widths. Otherwise the page
  // takes the stacked arrangement. Height never changes the arrangement. Read from the style
  // sheets (each panel's --shep-panel-min) and the window, never from the state it sets, so a
  // pass never undoes the one before it; a scrollbar the stacked page shows is counted back
  // (side by side has none).
  var LAYOUT = '__LAYOUT__', SHORT = '__SHORT__', SHORT_BELOW = __SHORT_BELOW__;
  // **The display floor's width** (style.FLOOR_WIDTH): side by side is tried at or above it only.
  // It is no draw floor (LR-S O3, O5; LR2g): every mark is decided on the window's own inner size,
  // and the frame is the window's (style.py), so no window is drawn larger than itself.
  var FLOOR_W = __FLOOR_W__;
  function area() {
    var w = window.innerWidth, h = window.innerHeight;
    return {side: w > h && w >= FLOOR_W && sideFits(shownTab()), w: w, h: h};
  }
  function shownTab() {
    var outer = selected('shep-nav') || 'clinical';
    if (outer === RESEARCH) {
      return document.getElementById('shep-page-' + (selected('shep-research-nav') || DEFAULT_PAGE));
    }
    return document.getElementById('shep-tab-' + outer);
  }
  function drawn(el) { return el.getClientRects().length > 0; }
  // A length a style sheet gives in a custom property, in px: registered (style.py's @property),
  // it computes to px; where a browser has no @property, a value in rem or em is converted by
  // the root's or the element's own font size (no probe element, no state read).
  function lengthPx(el, prop) {
    var raw = getComputedStyle(el).getPropertyValue(prop).trim(), n = parseFloat(raw) || 0;
    if (/rem$/.test(raw)) { return n * (parseFloat(getComputedStyle(document.documentElement).fontSize) || 16); }
    if (/em$/.test(raw)) { return n * (parseFloat(getComputedStyle(el).fontSize) || 16); }
    return n;
  }
  function sideFits(tab) {
    var rows = tab ? tab.querySelectorAll('.shep-page') : [], box = null, kids = [];
    for (var i = 0; i < rows.length && !box; i++) { if (drawn(rows[i])) { box = rows[i]; } }
    if (!box) { return true; }
    for (;;) {
      kids = Array.prototype.filter.call(box.children, drawn);
      if (kids.length === 1 && kids[0].children.length) { box = kids[0]; } else { break; }
    }
    var s = getComputedStyle(box), n = 0;
    var need = (parseFloat(s.paddingLeft) || 0) + (parseFloat(s.paddingRight) || 0);
    for (var j = 0; j < kids.length; j++) {
      var min = lengthPx(kids[j], '--shep-panel-min');
      if (min > 0) { need += min; n += 1; }
    }
    if (n > 1) { need += (n - 1) * (parseFloat(s.columnGap) || 0); }
    // The frame's width and the room the window's own scrollbar takes.
    var bar = window.innerWidth - document.documentElement.clientWidth;
    return need <= box.getBoundingClientRect().width + bar + 0.5;
  }
  function orientation() {
    var root = document.documentElement, a = area(), want = a.side ? 'side' : 'stack';
    if (root.getAttribute(LAYOUT) !== want) { root.setAttribute(LAYOUT, want); }
    if (root.hasAttribute(SHORT) !== (a.h < SHORT_BELOW)) { root.toggleAttribute(SHORT, a.h < SHORT_BELOW); }
  }
  // **A wide form only while it fits** (the layout rule's fit, module
  // docstring): each box of class FIT drawn shows its wide form (FIT_WIDE)
  // while that form's own narrowest, its min-content width, fits the box's
  // content width, and is marked NARROW when it does not, for its page's
  // style sheet to draw its narrow form. The form is laid out at its
  // narrowest for the measure alone (its own inline style, put back before
  // anything is painted; a style change is no mutation this pass listens
  // to), so the measure never depends on the state it sets.
  var FIT = '__FIT__', FIT_WIDE = '__FIT_WIDE__', NARROW = '__NARROW__', ROOMY = '__ROOMY__';
  var FIT_LEAST = '__FIT_LEAST__', FIT_WANT = '__FIT_WANT__';
  var AT_NARROWEST = 'position:absolute !important;visibility:hidden !important;'
    + 'width:min-content !important;min-width:0 !important;max-width:none !important;';
  // A choice group's options laid out on one line, for the measure alone.
  var ON_ONE_LINE = 'flex-wrap:nowrap !important;flex-direction:row !important;'
    + 'width:max-content !important;max-width:none !important;';
  // **A choice group whole or one per line** (style.py's M3): a radio or checkbox group (a
  // fieldset block, a segmented control among them) whose options at their narrowest do not fit
  // one line of its room is marked NARROW, and its options stand one per line, never one alone
  // under the others. A segment's labels may split at their spaces (style.py's ``.shep-seg``), so
  // its narrowest line is each label at its longest word (SEG_LEAST); one whose labels stay whole
  // (SEG_WHOLE), as any other group, is its options at their whole width (LR3b finish, RV-M2:
  // Diagnosis' candidate details ran up to 165 px past a narrow box).
  var CHOICE = 'fieldset.block';
  var SEG_SPLITS = '.shep-seg:not(.__SEG_WHOLE__)';
  var SEG_LEAST = 'width:min-content !important;max-width:none !important;';
  // **A group alone wider than its line stacks inside itself** (style.py's bars and groups; LR2c,
  // the PLAN's R1): a bar's group moves to the bar's next line whole, and the browser wraps the
  // items of one that a whole line cannot hold (CSS first, LR-E3); such a group, its items drawn on
  // more than one line with its mark off, is marked NARROW and takes the stacked form the style
  // sheet declares (one item a line; a field with its buttons). A group whose aside may go under
  // its field by its own declared form (``shep-grp-wrap``) is not marked.
  var GROUP = '.shep-bar > .shep-grp:not(.shep-grp-wrap)';
  // The lines an element's drawn children stand on, in order (a child that shares no height with
  // the line before it starts a line of its own; one out of flow is not counted).
  function rowsOf(el, skip) {
    var n = 0, bottom = -Infinity;
    for (var k = el.firstElementChild; k; k = k.nextElementSibling) {
      if (!drawn(k) || (skip && k.matches(skip)) || /^(absolute|fixed)$/.test(getComputedStyle(k).position)) { continue; }
      var q = k.getBoundingClientRect();
      if (q.width < 1 || q.height < 1) { continue; }
      if (q.top >= bottom - 0.5) { n += 1; bottom = q.bottom; } else { bottom = Math.max(bottom, q.bottom); }
    }
    return n;
  }
  // The scroll positions of `el`'s ancestors are held across the measure and put back: drawn
  // out of flow at its narrowest, `el` no longer fills a box that scrolls around it, and reading
  // its width clamps that box's scroll (a FIT table's sideways scroll went back to 0 on every
  // pass, the page near its end jumped to its top, a focused control left the view).
  function measured(el, extra, read) {
    var held = [];
    for (var a = el.parentElement; a; a = a.parentElement) {
      if (a.scrollLeft || a.scrollTop) { held.push([a, a.scrollLeft, a.scrollTop]); }
    }
    var kept = el.getAttribute('style');
    el.setAttribute('style', (kept ? kept + ';' : '') + extra);
    var value = read(el);
    if (kept === null) { el.removeAttribute('style'); } else { el.setAttribute('style', kept); }
    for (var i = 0; i < held.length; i++) {
      var h = held[i];
      if (h[0].scrollLeft !== h[1]) { h[0].scrollLeft = h[1]; }
      if (h[0].scrollTop !== h[2]) { h[0].scrollTop = h[2]; }
    }
    return value;
  }
  // **The room a box gives what it holds**, in fractions of a pixel as that is laid out in it:
  // its border box less its borders, its padding and the scrollbar it draws beside content that
  // runs past its foot. Every fit is judged against it with no slack: a form is drawn whole only
  // while its narrowest is no wider. Its client width is rounded to a whole pixel, and judged by
  // it with half a pixel's slack a whole table up to half a pixel wider than its box was drawn in
  // it and cut, at some windows and not at the next (UI-SW-ER3 B's other direction, Datasets).
  function roomOf(box) {
    var s = getComputedStyle(box), sides = px(s.borderLeftWidth) + px(s.borderRightWidth);
    var scrolls = s.overflowY === 'scroll' || (s.overflowY === 'auto' && box.scrollHeight > box.clientHeight);
    var bar = scrolls ? Math.max(0, box.offsetWidth - box.clientWidth - sides) : 0;
    return box.getBoundingClientRect().width - sides - bar - px(s.paddingLeft) - px(s.paddingRight);
  }
  function width(el) { return el.getBoundingClientRect().width; }
  // Each box is measured with its own mark taken off (put back before anything is painted; an
  // attribute this pass does not listen to), so what it measures never depends on the state it
  // sets: a table whose optional columns the mark hides, a group the mark stacks.
  // **What a box's narrow form needs** (FIT_LEAST): that form at its narrowest (measured with
  // the box's marks set so, put back before anything is painted), plus what the panel holding
  // the box draws around it, written on the panel's row for a page whose panel shares move
  // (style.py's FIT_LEAST). It reads no width the shares give, so it never depends on itself.
  function panelOf(box) {
    for (var a = box.parentElement; a; a = a.parentElement) {
      if (lengthPx(a, '--shep-panel-min') > 0) { return a.parentElement ? a : null; }
    }
    return null;
  }
  function least(box, wide, at, room) {
    var panel = panelOf(box);
    if (!panel) { return; }
    var narrow = box.hasAttribute(NARROW), roomy = box.hasAttribute(ROOMY);
    if (!narrow) { box.setAttribute(NARROW, ''); }
    if (roomy) { box.removeAttribute(ROOMY); }
    var need = measured(wide, at, width) + panel.getBoundingClientRect().width - room;
    if (!narrow) { box.removeAttribute(NARROW); }
    if (roomy) { box.setAttribute(ROOMY, ''); }
    var value = Math.ceil(need) + 'px', row = panel.parentElement;
    if (row.style.getPropertyValue(FIT_LEAST) !== value) { row.style.setProperty(FIT_LEAST, value); }
  }
  // **What a box's wide form needs, given to its panel** (FIT_WANT): that form at its narrowest
  // plus what the panel draws around it, written on the panel where the row still holds the
  // panels beside it at their own minimums (else 0px), before the box is judged, so a page that
  // gives its panel that width judges the box in it (style.py's FIT_WANT). Neither the need nor
  // the row's width depends on the width the panel then takes.
  function want(box, need) {
    var panel = panelOf(box);
    if (!panel) { return; }
    var row = panel.parentElement, s = getComputedStyle(row), n = 0, spare = roomOf(row);
    var kids = Array.prototype.filter.call(row.children, drawn);
    for (var j = 0; j < kids.length; j++) {
      var min = kids[j] === panel ? 0 : lengthPx(kids[j], '--shep-panel-min');
      if (min > 0) { spare -= min; n += 1; }
    }
    spare -= n * (parseFloat(s.columnGap) || 0);
    var value = Math.ceil(need + panel.getBoundingClientRect().width - roomOf(box));
    var v = (value <= spare ? value : 0) + 'px';
    if (panel.style.getPropertyValue(FIT_WANT) !== v) { panel.style.setProperty(FIT_WANT, v); }
  }
  function fits() {
    var boxes = document.querySelectorAll('.' + FIT);
    for (var i = 0; i < boxes.length; i++) {
      var box = boxes[i], wide = box.querySelector('.' + FIT_WIDE);
      if (!wide || !drawn(box)) { continue; }
      var was = box.hasAttribute(NARROW), roomy = box.hasAttribute(ROOMY);
      if (was) { box.removeAttribute(NARROW); }
      if (roomy) { box.removeAttribute(ROOMY); }
      var at = AT_NARROWEST + 'display:' + (wide.tagName === 'TABLE' ? 'table' : 'block') + ' !important;';
      var need = measured(wide, at, width);
      want(box, need);
      var room = roomOf(box);
      var narrow = need > room;
      // Its cells whose words read as one while the room allows (CELL_ROOMY), measured whole
      // once more: the box is ROOMY while the wide form fits with them whole too.
      var whole = false;
      if (!narrow) {
        box.setAttribute(ROOMY, '');
        whole = measured(wide, at, width) <= room;
        box.removeAttribute(ROOMY);
      }
      if (was) { box.setAttribute(NARROW, ''); }
      if (roomy) { box.setAttribute(ROOMY, ''); }
      if (box.hasAttribute(NARROW) !== narrow) { box.toggleAttribute(NARROW, narrow); }
      if (box.hasAttribute(ROOMY) !== whole) { box.toggleAttribute(ROOMY, whole); }
      least(box, wide, at, room);
    }
    var groups = document.querySelectorAll(CHOICE);
    for (var g = 0; g < groups.length; g++) {
      var group = groups[g], options = group.querySelector(':scope > .wrap:has(> label)'), stack = false;
      if (options && options.children.length > 1 && drawn(group)) {
        var had = group.hasAttribute(NARROW);
        if (had) { group.removeAttribute(NARROW); }
        var space = roomOf(group);
        stack = measured(options, group.matches(SEG_SPLITS) ? SEG_LEAST : ON_ONE_LINE, width) > space;
        if (had) { group.setAttribute(NARROW, ''); }
      } else if (!options || !drawn(group)) { continue; }
      if (group.hasAttribute(NARROW) !== stack) { group.toggleAttribute(NARROW, stack); }
    }
    // A group is judged by how its controls wrap: its words (``shep-beside``, the last item, after
    // the controls they explain) taking the group's next line is the declared form "a phrase under
    // its actions", never a stack (LR4, 2026-12-09: Data locations' Check and Save with their
    // phrase at 320 CSS px were stacked one a line, the phrase two lines under Check and not seen
    // with it). Their own line (`besides`, which runs after this and reads the stacked form) is
    // taken off too, so neither mark measures the other's. Measured with it on, a group whose words stand beside its control on two lines took
    // the stacked form for the line the words were given, `besides` then found them under the
    // control and took that line back, and each pass undid the last: the page never held still
    // (checkpoint A's browser regression: Datasets' Workspaces side foot, Use for training and its
    // words, at 1100 x 1050, 1050 x 1100, 1080 x 1920 and 1440 x 2560).
    var bars = document.querySelectorAll(GROUP);
    for (var b = 0; b < bars.length; b++) {
      var grp = bars[b], wrapped = false;
      if (drawn(grp)) {
        var marked = grp.hasAttribute(NARROW);
        var given = grp.querySelectorAll(':scope > .shep-beside[' + OWN_LINE + ']');
        if (marked) { grp.removeAttribute(NARROW); }
        for (var o = 0; o < given.length; o++) { given[o].removeAttribute(OWN_LINE); }
        wrapped = rowsOf(grp, '.shep-beside') > 1;
        for (var p = 0; p < given.length; p++) { given[p].setAttribute(OWN_LINE, ''); }
        if (marked) { grp.setAttribute(NARROW, ''); }
      }
      if (grp.hasAttribute(NARROW) !== wrapped) { grp.toggleAttribute(NARROW, wrapped); }
    }
  }
  // **A box whole only while its column has the room** (the layout rule's
  // fold, module docstring): side by side, each box of class FOLD drawn is
  // whole while its column (its nearest ancestor holding a region of class
  // FOLD_ROOM) holds what it holds with the box whole and that region at its
  // floor (its FOLD_FLOOR property, or its whole content when less), and is marked
  // FOLDED when it does not, for its long parts to give way. The box is
  // measured whole (the mark taken off for the measure alone and put back
  // before anything is painted; an attribute this pass does not listen to),
  // so the measure never depends on the state it sets. Stacked, nothing folds.
  var FOLD = '__FOLD__', FOLD_ROOM = '__FOLD_ROOM__', FOLD_FLOOR = '__FOLD_FLOOR__', FOLDED = '__FOLDED__';
  function px(v) { return parseFloat(v) || 0; }
  function folds() {
    var side = document.documentElement.getAttribute(LAYOUT) === 'side';
    var boxes = document.querySelectorAll('.' + FOLD);
    for (var i = 0; i < boxes.length; i++) {
      var box = boxes[i], column = box.parentElement, room = null;
      while (column && !(room = column.querySelector(':scope > .' + FOLD_ROOM))) {
        column = column.parentElement;
      }
      var fold = false;
      if (side && room && drawn(box) && drawn(room)) {
        var was = box.hasAttribute(FOLDED);
        if (was) { box.removeAttribute(FOLDED); }
        var c = getComputedStyle(column), r = getComputedStyle(room);
        var space = column.clientHeight - px(c.paddingTop) - px(c.paddingBottom);
        var floor = px(r.getPropertyValue(FOLD_FLOOR));
        var need = Math.min(floor, room.scrollHeight), kids = 0;
        for (var k = column.firstElementChild; k; k = k.nextElementSibling) {
          var s = getComputedStyle(k);
          if (!drawn(k) || s.position === 'absolute' || s.position === 'fixed') { continue; }
          kids += 1;
          // A region's foot given way by the cut (`recut`, CUT) is not counted: the measure
          // never depends on the state the cue pass sets.
          need += px(s.marginTop) + px(s.marginBottom) - (parseFloat(k.getAttribute('data-shep-more-cut')) || 0)
            + (k === room ? 0 : k.getBoundingClientRect().height);
        }
        need += Math.max(kids - 1, 0) * px(c.rowGap);
        if (was) { box.setAttribute(FOLDED, ''); }
        fold = need > space + 0.5;
      }
      if (box.hasAttribute(FOLDED) !== fold) { box.toggleAttribute(FOLDED, fold); }
    }
  }
  // **The scroll cue on every region that scrolls** (R-73; the sweep's L7, SW-LK1..8): an element
  // whose own overflow scrolls (auto or scroll) and whose content runs past its foot keeps
  // MORE while more lies below, and MORE_X while more lies past its right edge, which
  // `style.py` draws as a fade at that edge; at its end the words are drawn whole again. No page
  // names its regions (a region a page forgot scrolled with no cue: Settings, Fine-tune's form,
  // Training's charts, the Diagnosis fields). Not a region: a field's own box, a select's open
  // list and the help bubble's own box; the bubble's text is a region like any other (LR4: its own
  // cue, a fade of a fixed length toggled by `help.py`, moved onto this one; `help.py` asks for it
  // with `ShepShell.cue` once the bubble is placed, its changes laying nothing out). A table's frame is a region like
  // any other (LR2d: the Results and Compare frames were left out, so Compare's rows ran under its
  // edge with no cue and Results showed no cue on its left). A region scrolled sideways keeps
  // MORE_L while more lies past its left edge too (the skill's §2: a cue on each side where more
  // lies; X2), drawn after a pinned identity column where one is (`tables`, PIN_W).
  var MORE = 'data-shep-more', MORE_X = 'data-shep-more-x', MORE_L = 'data-shep-more-l';
  var NOT_REGION = 'textarea, select, input, ul.option-list, #shep-help-bubble';
  function scrolls(v) { return v === 'auto' || v === 'scroll'; }
  // **The cue reaches the last line read, and stays a cue** (R-CUE, the owner's D4 of
  // 2026-11-24; the sweep's L7 check, C1, before it): a fade over the gap between two fields, or
  // over a box's lower border, reads as nothing (Diagnosis' fields at 1550 x 830; Training's
  // parameters and charts at 1280 x 720 ended in a gap and read as complete). The bottom fade
  // reaches over the last text line the region draws above its edge (a label, a value, a field's
  // value or placeholder line), by at least a quarter of that line: FADE_VAR, its length, read by
  // the style sheet's mask. It stays a cue: at most about one and a half of the region's text
  // lines (its line height), never a whole group. It is drawn only where it fades words out:
  // that line is cut by the edge or ends in the fade's lower half, drawn at half strength or less
  // (LOOK5 of the L8 sweep, L8-2 and L8-4: a 32 px fade whose top 10 px met a title 22 px over
  // the edge left the title whole and faded only blank, so Settings' Runtime settings and Test's
  // Run at 1280 x 720 showed no cue over whole controls under the edge). Where the edge falls in
  // a gap (no such line: a field's empty box, a chart's plot, the room between two groups), no
  // fade is drawn over the blank: the region keeps EDGE, the one content-independent edge cue the
  // style sheet draws at its foot (Material's scrolled-under state, Apple's scroll edge effect).
  var FADE_VAR = '__FADE_VAR__', FADE = 28, EDGE = 'data-shep-more-edge';
  var VALUES = 'input:not([type=hidden]):not([type=checkbox]):not([type=radio]):not([type=range])'
    + ':not([type=file]), textarea, select';
  function seenEl(e) {
    return e.getClientRects().length > 0
      && (!e.checkVisibility || e.checkVisibility({opacityProperty: true, visibilityProperty: true}));
  }
  // **A line shows above an edge where half its height or more lies above it**: its words can
  // be read, not a sliver of their tops (the L8 close's final check, F3: at first use at
  // 1366 x 768 Data locations faded "Create suggested folder", 6 of its 19 px above the edge, in
  // the fade's faintest part, so the region read as ended over the Training evidence row and
  // "Where these are kept ›"). The same measure as a control seen (`lineOf`).
  function shows(q, edge) { return q.top <= edge - Math.max(1, q.height / 2); }
  // The lowest text line box drawn in `el` that shows above its edge (`shows`), among the lines
  // that end no higher than `reach` above the edge; null for none. Words
  // kept for a screen reader are no line (UNSAID: LOOK5 of the L8 sweep, Data locations at
  // 1280 x 720, a text box's hidden label straddled the edge, and a fade lay over boxes' tops).
  function lastLine(el, top, edge, reach) {
    var last = null;
    function take(q) {
      if (q.width < 1 || q.height < 1 || q.bottom <= top || q.bottom <= edge - reach
          || !shows(q, edge)) { return; }
      if (!last || q.bottom > last.bottom) { last = q; }
    }
    var walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), range = document.createRange();
    for (var n = walker.nextNode(); n; n = walker.nextNode()) {
      var p = n.parentElement;
      if (!p || !n.data.trim() || unsaid(p, el)) { continue; }
      var pr = p.getBoundingClientRect();
      if (pr.bottom <= edge - reach || pr.top > edge || !seenEl(p)) { continue; }
      range.selectNodeContents(n);
      var rs = range.getClientRects();
      for (var i = 0; i < rs.length; i++) { take(rs[i]); }
    }
    var fields = el.querySelectorAll(VALUES);
    for (var j = 0; j < fields.length; j++) {
      var f = fields[j];
      if (!(f.value || f.placeholder)) { continue; }
      var r = f.getBoundingClientRect();
      if (r.bottom <= edge - reach || r.top > edge || !seenEl(f)) { continue; }
      var fs = getComputedStyle(f);
      var above = (parseFloat(fs.paddingTop) || 0) + (parseFloat(fs.borderTopWidth) || 0);
      var below = (parseFloat(fs.paddingBottom) || 0) + (parseFloat(fs.borderBottomWidth) || 0);
      take({top: r.top + above, bottom: r.bottom - below, width: r.width, height: r.height - above - below});
    }
    return last;
  }
  // The fade's length in px over `edge` (`top` the top of the region's content), or 0 where the
  // edge falls in a gap (EDGE is drawn instead).
  function fadeLength(el, top, edge) {
    var s = getComputedStyle(el), lh = parseFloat(s.lineHeight) || 1.45 * (parseFloat(s.fontSize) || 15);
    var most = Math.max(1.5 * lh, FADE), line = lastLine(el, top, edge, most);
    if (!line || edge - line.bottom + line.height / 4 > most) { return 0; }
    var length = Math.min(most, Math.max(FADE, Math.ceil(edge - line.bottom + line.height / 2)));
    // Its words fade out: the line's foot lies in the fade's lower half, or under the edge.
    return edge - line.bottom <= length / 2 ? length : 0;
  }
  // **At its top a region's fade covers no control and no field's own words** (LR-S2 §3, the
  // owner's second supplement of 2026-12-08: the cue never covers text in use, an operable area or
  // the keyboard focus; Q-COVER-1 of LR2j's review: at the owner's 1550 x 830 Runtime settings'
  // "What each allocator does" lay wholly in the fade, at 1850 x 960 Data locations' "Advanced:
  // source ›" 19 px into it, and pilot 1's Device refusal, "Choose cpu.", was faded almost out at
  // 1280 x 640). The fade's mask dims whatever lies in it, so a control in it reads as dimmed and
  // a field's label, note or the words tied to a control as faded. Where it would reach one, no fade
  // is drawn: the region's cue is the edge cue, drawn under its content (`style.py`), and the cut
  // (`cutOf`) sends a control or a field's words the edge cuts under it whole. Read at the top
  // state only, as the cut is: scrolled, content passes the edge under the fade as before (the
  // focus is kept clear of it by the caret room).
  function covered(el, top, edge, length) {
    var from = edge - length;
    function into(q) { return q.width >= 1 && q.height >= 1 && q.bottom > from + 0.5 && q.top < edge - 0.5 && q.bottom > top; }
    var cs = el.querySelectorAll(CONTROLS);
    for (var i = 0; i < cs.length; i++) {
      var c = cs[i];
      if (!unsaid(c, el) && seenEl(c) && ownScroll(c, el) && into(c.getBoundingClientRect())) { return true; }
    }
    var words = units(el).map(function (u) { return u[1]; });
    var walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), range = document.createRange();
    for (var n = walker.nextNode(); n; n = walker.nextNode()) {
      var p = n.parentElement;
      if (!p || !n.data.trim() || unsaid(p, el) || !seenEl(p) || !ownScroll(p, el)
          || (!p.closest(OWN_WORDS) && !words.some(function (w) { return w.contains(p); }))) { continue; }
      range.selectNodeContents(n);
      var rs = range.getClientRects();
      for (var k = 0; k < rs.length; k++) { if (into(rs[k])) { return true; } }
    }
    return false;
  }
  // The fade at a region's top state: none where it would cover what `covered` reads.
  function fadeAt(el, top, edge) {
    var length = fadeLength(el, top, edge);
    return length && covered(el, top, edge, length) ? 0 : length;
  }
  function fadeOf(el) {
    var r = el.getBoundingClientRect(), top = r.top + el.clientTop, edge = top + el.clientHeight;
    return el.scrollTop <= 1 ? fadeAt(el, top, edge) : fadeLength(el, top, edge);
  }
  // **A title may stand alone at a region's edge** (checkpoint A's question 10, the owner's answer
  // (b) of 2026-12-09, withdrawing D4 of 2026-11-24 for titles: "a region runs to its foot and the
  // fade says more lies below; no large blank is kept so that every title shows whole"). Until
  // then a region whose last line in view was a heading or a field's label, every control it
  // headed under the edge, ended in the gap above that title (`loneTitle`, deleted): at the top
  // state the room it gave up was blank (41 px over Runtime settings' "Memory allocator" at
  // 1280 x 720). Now a heading may stand under the fade, and a field's label, which the fade never
  // covers (`covered`), over the edge cue. What the cut still sends under the edge whole is what
  // the cue may not cover or cut: a control, a field's own words, a control parted from its words,
  // a sliver of a line, a box starting in the gap the edge falls in (`cutOf`).
  var CUT = 'data-shep-more-cut';
  var LABEL = '[data-testid="block-info"]';
  // A field's own words (`covered`): its label and its note (Gradio's ``info=`` line).
  var OWN_WORDS = LABEL + ', .info-text';
  var CONTROLS = 'button, input:not([type=hidden]), textarea, select, a[href], [role=button], '
    + '[role=tab], [role=radio], [role=checkbox], [role=switch], summary';
  var UNSAID = 'script, style, noscript, .sr-only, .shep-vh, [hidden], #shep-help-texts, '
    + '#shep-help-bubble, ul.option-list';
  // `x` is kept out of what region `el` says: inside one of UNSAID that lies in `el` (a region
  // inside the help bubble reads its own words; the bubble is no line of a region under it).
  function unsaid(x, el) { var u = x.closest(UNSAID); return !!u && (!el || el.contains(u)); }
  // `p` is drawn in `el`'s own scroll, no region between them scrolling it.
  function ownScroll(p, el) {
    for (var a = p; a && a !== el; a = a.parentElement) {
      if (scrolls(getComputedStyle(a).overflowY) && a.scrollHeight > a.clientHeight + 1) { return false; }
    }
    return true;
  }
  // The lowest line drawn in `el` that shows above `edge` (`shows`): a line box of its words or a
  // field's value line, with its element; null for none.
  function lowestLine(el, top, edge) {
    var low = null;
    function take(q, p) {
      if (q.width < 1 || q.height < 1 || q.bottom <= top || !shows(q, edge)
          || (low && q.top <= low.r.top) || !ownScroll(p, el)) { return; }
      low = {r: q, el: p};
    }
    var walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), range = document.createRange();
    for (var n = walker.nextNode(); n; n = walker.nextNode()) {
      var p = n.parentElement;
      if (!p || !n.data.trim() || unsaid(p, el) || !seenEl(p)) { continue; }
      var pr = p.getBoundingClientRect();
      if (pr.bottom <= top || pr.top >= edge) { continue; }
      range.selectNodeContents(n);
      var rs = range.getClientRects();
      for (var i = 0; i < rs.length; i++) { take(rs[i], p); }
    }
    var fields = el.querySelectorAll(VALUES);
    for (var j = 0; j < fields.length; j++) {
      var f = fields[j];
      if (!(f.value || f.placeholder) || !seenEl(f)) { continue; }
      var r = f.getBoundingClientRect(), fs = getComputedStyle(f);
      var above = (parseFloat(fs.paddingTop) || 0) + (parseFloat(fs.borderTopWidth) || 0);
      var below = (parseFloat(fs.paddingBottom) || 0) + (parseFloat(fs.borderBottomWidth) || 0);
      var line = {top: r.top + above, bottom: r.bottom - below, width: r.width, height: r.height - above - below};
      // A field's value is shown by half its line, as a control is seen (`lineOf`).
      if (line.top < edge - Math.max(1, line.height / 2)) { take(line, f); }
    }
    return low;
  }
  // What of a control must show for it to be seen (the L8 close, CK8-2: Diagnosis' Top-K box
  // showed its top border, 12 px, under the fade, its value and its label under the edge, and
  // counted as in view): a field's value line where it holds a value or a placeholder (its
  // content box), else its box, by half its height (its words readable, not a sliver of them).
  function lineOf(c) {
    var r = c.getBoundingClientRect();
    if (!c.matches(VALUES) || !(c.value || c.placeholder)) { return r; }
    var s = getComputedStyle(c);
    var above = (parseFloat(s.paddingTop) || 0) + (parseFloat(s.borderTopWidth) || 0);
    var below = (parseFloat(s.paddingBottom) || 0) + (parseFloat(s.borderBottomWidth) || 0);
    return {top: r.top + above, bottom: r.bottom - below, height: r.height - above - below};
  }
  // The top of the highest box (a field's, or a control's) that starts in the gap over `at`
  // (under every line still shown above it) and ends under it, taken from the lowest up so that
  // a box left over the edge another one gave is taken too: `at` where there is none.
  function boxTop(el, top, at) {
    var low = lowestLine(el, top, at), floor = low ? low.r.bottom : top, gap = [];
    var boxes = el.querySelectorAll('.block, ' + CONTROLS);
    for (var b = 0; b < boxes.length; b++) {
      var q = boxes[b].getBoundingClientRect();
      if (q.top >= floor && q.top < at) { gap.push(q); }
    }
    gap.sort(function (p, q) { return q.top - p.top; });
    for (var k = 0; k < gap.length; k++) {
      if (gap[k].top < at && gap[k].bottom > at) { at = gap[k].top; }
    }
    return at;
  }
  // **No sliver of a line under either cue** (R-CUE: "a text or value line the edge would cut
  // without showing goes under the edge whole too, as a box does"; BACKLOG 101, LR2d). The top of
  // the highest line drawn in `el`'s own scroll (a line box of its words, or a field's value line)
  // that `at` cuts with less than half of it above (`shows`), or null for none: that line, and
  // any line beside it the edge cuts so (a key and its value), goes under the edge whole. Its
  // tops were left over the edge as a sliver under the fade or, crisp, over the edge cue (the
  // import form's body under any footer at 1280 x 720, the Models detail and family rows, a
  // Settings field's note at 1366 x 768): neither `lastLine` nor `lowestLine` sees such a line,
  // by design, so no rule moved it.
  // With `every` (a fade refused for what it would cover, `fadeAt`): also every control's box `at`
  // cuts and every line of a field's own words (`covered`) it cuts, shown or not, so no control and
  // no field's label or note is left cut by the edge over the edge cue. A line of reading text shown
  // by half or more stays, as over the edge cue anywhere (Q-COVER-1 of LR2j's review: sending it
  // under too left Data locations at 1850 x 960 ending on "Advanced: source ›" cut in two, the
  // summary standing beside that line).
  function sliverTop(el, top, at, every) {
    var high = null, words = every ? units(el).map(function (u) { return u[1]; }) : [];
    function own(p) { return every && (!!p.closest(OWN_WORDS) || words.some(function (w) { return w.contains(p); })); }
    function take(q, p, whole) {
      if (q.width < 1 || q.height < 1 || q.top >= at - 0.5 || q.bottom <= at + 0.5 || q.bottom <= top
          || (!whole && shows(q, at)) || !ownScroll(p, el)) { return; }
      if (high === null || q.top < high) { high = q.top; }
    }
    var walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), range = document.createRange();
    for (var n = walker.nextNode(); n; n = walker.nextNode()) {
      var p = n.parentElement;
      if (!p || !n.data.trim() || unsaid(p, el) || !seenEl(p)) { continue; }
      var pr = p.getBoundingClientRect();
      if (pr.bottom <= at || pr.top >= at) { continue; }
      range.selectNodeContents(n);
      var rs = range.getClientRects(), whole = own(p);
      for (var i = 0; i < rs.length; i++) { take(rs[i], p, whole); }
    }
    var fields = el.querySelectorAll(VALUES);
    for (var j = 0; j < fields.length; j++) {
      var f = fields[j];
      if (!(f.value || f.placeholder) || !seenEl(f)) { continue; }
      var v = lineOf(f);
      take({top: v.top, bottom: v.bottom, height: v.height, width: f.getBoundingClientRect().width}, f, every);
    }
    if (every) {
      var cs = el.querySelectorAll(CONTROLS);
      for (var k = 0; k < cs.length; k++) {
        if (!unsaid(cs[k], el) && seenEl(cs[k])) { take(cs[k].getBoundingClientRect(), cs[k], true); }
      }
    }
    return high;
  }
  // **A control and the words tied to it are one unit** (BACKLOG 101; Codex's recheck of
  // 36c4f4d, item 1: the import form's box was in the body's view and the line saying what it
  // does under the edge): a control and its state or reason line, tied by data (the control's
  // `aria-describedby`, or the words' `data-for`), drawn right under it in the same scroll (the
  // words' first line starts within one and a half of its own lines under the control), are seen
  // together: at a region's top the cut never parts them (`unitTop`); brought into view by the
  // browser's own scroll, the shared caret room every region keeps under what it brings
  // (`style.py`'s ``--shep-caret-room``) brings the line under the control with it. Each pair is
  // [control, words, the words' first line]; words kept for a screen reader are none.
  var TIED_BY = '[aria-describedby], [data-for]';
  function firstLine(w) {
    var walker = document.createTreeWalker(w, NodeFilter.SHOW_TEXT), range = document.createRange(), best = null;
    for (var n = walker.nextNode(); n; n = walker.nextNode()) {
      var p = n.parentElement;
      if (!p || !n.data.trim() || unsaid(p, null) || !seenEl(p)) { continue; }
      range.selectNodeContents(n);
      var rs = range.getClientRects();
      for (var i = 0; i < rs.length; i++) {
        if (rs[i].width >= 1 && rs[i].height >= 1 && (!best || rs[i].top < best.top)) { best = rs[i]; }
      }
    }
    return best;
  }
  function units(scope) {
    var out = [], all = scope.querySelectorAll(TIED_BY);
    function add(c, w) {
      if (!c || !w || c === w || c.contains(w) || w.contains(c) || !seenEl(c) || !seenEl(w)
          || unsaid(w, null) || unsaid(c, null)) { return; }
      var q = c.getBoundingClientRect(), f = firstLine(w);
      if (!f || q.height < 1 || f.top < q.bottom - 1 || f.top - q.bottom > 1.5 * f.height) { return; }
      for (var k = 0; k < out.length; k++) { if (out[k][0] === c && out[k][1] === w) { return; } }
      out.push([c, w, f]);
    }
    for (var i = 0; i < all.length; i++) {
      var e = all[i], ids, j;
      if (e.hasAttribute('aria-describedby')) {
        ids = e.getAttribute('aria-describedby').split(/\s+/);
        for (j = 0; j < ids.length; j++) { if (ids[j]) { add(e, document.getElementById(ids[j])); } }
      }
      if (e.hasAttribute('data-for') && !e.matches(CONTROLS)) {
        ids = e.getAttribute('data-for').split(/\s+/);
        for (j = 0; j < ids.length; j++) {
          var c = ids[j] ? document.getElementById(ids[j]) : null;
          if (c && !c.matches(CONTROLS)) { c = c.querySelector(CONTROLS); }
          add(c, e);
        }
      }
    }
    return out;
  }
  // The top of the highest unit `at` parts in `el`: its control shown above `at` (by half of
  // what shows it, `lineOf`) and its words' first line not; the control's field box (its
  // `.block` in `el`) goes under the edge with it. Null for none, and for a unit taller than the
  // region (it can never be seen whole there).
  function unitTop(el, top, at) {
    var high = null, pairs = units(el);
    for (var i = 0; i < pairs.length; i++) {
      var c = pairs[i][0], f = pairs[i][2];
      if (!el.contains(c) || !el.contains(pairs[i][1]) || !ownScroll(c, el) || !ownScroll(pairs[i][1], el)) { continue; }
      var q = lineOf(c);
      if (q.bottom <= top || !shows(q, at) || shows(f, at)) { continue; }
      var block = c.closest('.block'), box = block && el.contains(block) ? block : c;
      var t = Math.min(box.getBoundingClientRect().top, c.getBoundingClientRect().top);
      if (f.bottom - t > el.clientHeight) { continue; }
      if (high === null || t < high) { high = t; }
    }
    return high;
  }
  // How far `el`'s foot gives way (px) for it to end above what its edge may not cut (a sliver of
  // a line, a control parted from its words, a box that starts in the gap its edge falls in and,
  // where the fade is refused, a control or a field's own words the edge cuts), read whole (its
  // current cut added back): 0 for none.
  // **One edge that holds every rule at once** (UI-SW-ER2, the external review of ffb1483): a
  // box sent under the edge can leave another line or box over the new edge cut, so the rules are
  // asked in turn until none moves the edge. Each step only raises the edge, so the steps end
  // where none moves it, or past half the region, where no cut is given; CUT_STEPS bounds them,
  // and a cut that would need more is not given either. A title left alone over the new edge
  // stays there (checkpoint A's question 10, (b): the lone-title step is gone).
  var CUT_STEPS = 12;
  function cutOf(el) {
    var s = getComputedStyle(el), had = parseFloat(el.getAttribute(CUT)) || 0;
    if (!scrolls(s.overflowY) || el.scrollHeight - el.clientHeight - had <= 1) { return 0; }
    // Its content read where it lies at the region's top: `cue` recuts at a scrollTop of 1 px or
    // less, and a region recut there is measured as at 0, so the cut it gets on the way back to its
    // top is the one it keeps there (H01's review, R2: measured 1 px up, the cut came out 1 px more
    // at 1 px and was set again at 0, the region's height moving twice).
    var r = el.getBoundingClientRect(), top = r.top + el.clientTop - el.scrollTop, edge = top + el.clientHeight + had;
    var most = (el.clientHeight + had) / 2, at = edge;
    // A fade refused for what it would cover (`fadeAt`, `covered`): the region's cue is the edge
    // cue, so no control and no line of a field's own words is left cut by its edge (`sliverTop`'s
    // `every`), at each step.
    var fade = fadeAt(el, top, edge), refused = !fade && fadeLength(el, top, edge) > 0;
    for (var i = 0; i < CUT_STEPS; i++) {
      // A line the edge would cut without showing (`sliverTop`), and a control whose tied words
      // would be under the edge (`unitTop`), each going under it whole (LR2d).
      var head = sliverTop(el, top, at, refused);
      if (head === null) { head = unitTop(el, top, at); }
      var next = head === null ? at : head;
      // A field's box, or a control's, that starts in the gap the edge falls in (under every
      // line still shown) goes under the edge whole: no box's top is left over it (a block's own
      // background hid the edge cue's shadow). So too where the edge itself falls in a gap, no
      // line faded out over it (`fadeAt`; LOOK5 of the L8 sweep: Test's Deterministic box
      // started 12 px over the Run region's edge at 1280 x 720 and hid half its edge cue; the L8
      // close's final check, F3: first-use Data locations at 1366 x 768 kept the top of "Create
      // suggested folder", a button in a row, over its edge cue).
      if (head === null && (at < edge || !fade)) { next = boxTop(el, top, at); }
      if (next === at) {
        var cut = Math.ceil(edge - at);
        return cut > 0 && cut <= most ? cut : 0;
      }
      if (edge - next > most) { return 0; }
      at = next;
    }
    return 0;
  }
  // The region's foot given back: the margin that held the cut goes, and the region is its
  // column's whole height again.
  function release(el) {
    el.style.removeProperty('margin-bottom');
    el.removeAttribute(CUT);
  }
  function recut(el) {
    var had = parseFloat(el.getAttribute(CUT)) || 0, cut = cutOf(el);
    if (cut === had) { return; }
    var base = (parseFloat(getComputedStyle(el).marginBottom) || 0) - had, height = el.clientHeight + had;
    if (had) { release(el); }
    if (!cut) { return; }
    el.style.setProperty('margin-bottom', (base + cut) + 'px', 'important');
    // A region whose height is not its column's to give (its own height or maximum) keeps it.
    if (height - el.clientHeight < cut - 1) { el.style.removeProperty('margin-bottom'); return; }
    el.setAttribute(CUT, String(cut));
  }
  // **No row of the cue's own** (LR-S2 §3, the owner's second supplement of 2026-12-08: no line's
  // height is reserved for a scroll cue and no chevron is required; LR2j retired H01's chevron and
  // the least band that held it). The cue is the region's own: its fade over its last line, or the
  // edge cue at its foot, both drawn inside the region's box (`style.py`), so nothing of the cue
  // lies outside the region, over its neighbours or in the room a cut gives up. That room is a
  // cut rule's alone (a line or a box the edge would cut, a control parted from its
  // words), never widened for a mark, and its ground is the box it lies in. The region's own
  // scrollbar is never hidden by the shared style; where it shows, it is the system's, and its
  // being set proves nothing about whether a reader sees it (systems may hide it at rest).
  // **The cut is the top state only** (H01): at its top (scrollTop 1 px or less) the region's cut
  // is measured again from what it holds and its size now (`recut`): none where it fits, or once
  // what it holds is gone. Scrolled down by any means (a wheel, a key, its scrollbar, the focus
  // bringing a field into view, a script), it gives the cut back in the same pass (`release`):
  // the region is taller by its cut, the box under it in place, the
  // reader's place kept (its top where it was; where less than the cut was left to scroll, the
  // browser takes the view up by the difference, every line it showed still in view), so content
  // passes its edge as it scrolls, and a resize while scrolled leaves no cut behind. A release
  // never lands at the top: a cut is given only where the region at its whole height still runs
  // more than 1 px past its edge (`cutOf`), so the view it is taken up to is more than 1 px down.
  function cue(el) {
    if (el.scrollTop <= 1) { recut(el); } else if (el.hasAttribute(CUT)) { release(el); }
    var s = getComputedStyle(el);
    var more = scrolls(s.overflowY) && el.scrollHeight - el.scrollTop - el.clientHeight > 1;
    var side = scrolls(s.overflowX) && el.scrollWidth - el.scrollLeft - el.clientWidth > 1;
    var left = scrolls(s.overflowX) && el.scrollWidth > el.clientWidth + 1 && el.scrollLeft > 1;
    // A foot given way by a cut (CUT) ends in a gap: its cue is the edge cue.
    var length = more && !el.hasAttribute(CUT) ? fadeOf(el) : 0, fade = length ? length + 'px' : '';
    if (el.style.getPropertyValue(FADE_VAR) !== fade) {
      if (fade) { el.style.setProperty(FADE_VAR, fade); } else { el.style.removeProperty(FADE_VAR); }
    }
    if (el.hasAttribute(MORE) !== more) { el.toggleAttribute(MORE, more); }
    if (el.hasAttribute(EDGE) !== (more && !length)) { el.toggleAttribute(EDGE, more && !length); }
    if (el.hasAttribute(MORE_X) !== side) { el.toggleAttribute(MORE_X, side); }
    if (el.hasAttribute(MORE_L) !== left) { el.toggleAttribute(MORE_L, left); }
    regionStop(el, scrolls(s.overflowY) && el.scrollHeight > el.clientHeight + 1 && !el.closest(LAYS_NOTHING));
    // Its content may change size with no change this pass listens to (a chart drawn again at
    // its new width): a region marked once is watched for that too.
    if ((more || side || left) && ro && !watched.has(el) && !el.closest(LAYS_NOTHING)) {
      watched.add(el);
      for (var k = el.firstElementChild; k; k = k.nextElementSibling) { ro.observe(k); }
    }
  }
  var watched = typeof WeakSet !== 'undefined' ? new WeakSet() : { has: function () { return true; } };
  // **A region the keyboard reaches** (LR4, LR1's S5; WCAG 2.1.1): a region that scrolls down and
  // holds no control the keyboard can stand on while it scrolls (only ⓘs and reason phrases,
  // whose focus opens a bubble, or nothing: a read-only viewer's form with every field locked) is
  // a focus stop of its own, a named region (its panel's title), as a sideways table frame is
  // (`tables`, below); taken back once it holds such a control or stops scrolling, never while it
  // holds the focus (a reflow never loses the focus). A part that floats over the page and lays
  // nothing out (`LAYS_NOTHING`: the help bubble's text, which takes this cue since LR4 too) is
  // no region of the page's order: a stop there made the walk's Tab end in a bubble's text, under
  // a panel (checkpoint B's run, `focus-covered` at 1280 x 900 and 1440 x 900, Settings).
  var REGION_STOP = 'data-shep-region-stop';
  var PLAIN_STOP = 'a[href], button:not(.shep-i):not(.shep-why):not([data-help]), input:not([type=hidden]), '
    + 'select, textarea, summary, [tabindex]:not([tabindex="-1"])';
  function plainStopIn(el) {
    var all = el.querySelectorAll(PLAIN_STOP);
    for (var i = 0; i < all.length; i++) {
      if (!all[i].disabled && all[i].getClientRects().length) { return true; }
    }
    return false;
  }
  function regionStop(el, down) {
    var added = el.hasAttribute(REGION_STOP);
    if (!down && !added) { return; }
    var need = down && (added ? !plainStopIn(el) : !el.hasAttribute('tabindex') && !plainStopIn(el));
    if (need && !added) {
      var panel = el.closest('.shep-panel'), title = panel && panel.querySelector('h2, h3');
      el.setAttribute(REGION_STOP, '');
      el.setAttribute('tabindex', '0');
      el.setAttribute('role', 'region');
      el.setAttribute('aria-label', (title && title.textContent.trim()) || 'Scrolling region');
    } else if (!need && added && !el.contains(document.activeElement)) {
      el.removeAttribute(REGION_STOP);
      el.removeAttribute('tabindex');
      el.removeAttribute('role');
      el.removeAttribute('aria-label');
    }
  }
  // Every element that holds more than its box (a cheap read first; most hold none), and every
  // element still marked (its content shrank), is looked at again on each pass.
  function cues() {
    var all = document.body ? document.body.getElementsByTagName('*') : [];
    for (var i = 0; i < all.length; i++) {
      var e = all[i];
      if ((e.scrollHeight > e.clientHeight + 1 || e.scrollWidth > e.clientWidth + 1
           || e.hasAttribute(MORE) || e.hasAttribute(MORE_X) || e.hasAttribute(MORE_L) || e.hasAttribute(CUT))
          && !e.matches(NOT_REGION)) { cue(e); }
    }
  }
  document.addEventListener('scroll', function (e) {
    var t = e.target;
    if (t && t.nodeType === 1 && !t.matches(NOT_REGION)) { cue(t); }
  }, true);
  // **A separator never ends a line either** (`renderers.SEP`; the sweep's L7, SW-LK2 and
  // SW-LK7): SEP joins its "·" to the fact before it, so no line starts with one; where the line
  // breaks after it (the fact after it starts the next line), the pass marks it SEP_END and the
  // style sheet does not draw it. Only its visibility changes, never its box, so the mark never
  // changes what it measured.
  var SEP_END = 'data-shep-end';
  function blockOf(el) {
    var b = el.parentElement;
    while (b && /^(inline|contents)/.test(getComputedStyle(b).display)) { b = b.parentElement; }
    return b;
  }
  // The box of the first character drawn after `sep` in its block.
  function nextGlyph(sep) {
    var block = blockOf(sep);
    if (!block) { return null; }
    var walk = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
    walk.currentNode = sep;
    for (var n = walk.nextNode(); n; n = walk.nextNode()) {
      if (sep.contains(n)) { continue; }
      var at = n.data.search(/\S/);
      if (at < 0) { continue; }
      var range = document.createRange();
      range.setStart(n, at); range.setEnd(n, at + 1);
      var boxes = range.getClientRects();
      for (var k = 0; k < boxes.length; k++) { if (boxes[k].width > 0.1) { return boxes[k]; } }
    }
    return null;
  }
  function seps() {
    var all = document.querySelectorAll('.shep-sep');
    for (var i = 0; i < all.length; i++) {
      var sep = all[i], end = false;
      if (drawn(sep)) {
        var own = sep.getClientRects(), last = own[own.length - 1], next = nextGlyph(sep);
        end = !!next && next.top >= last.bottom - last.height / 2;
      }
      if (sep.hasAttribute(SEP_END) !== end) { sep.toggleAttribute(SEP_END, end); }
    }
  }
  // **An end group alone on its line starts it** (style.py's ``shep-grp-end``): a bar's end group
  // the bar wrapped onto a line of its own (its top under the previous group's line) is marked
  // ALONE, and drawn from the bar's edge. Its auto margin takes no part in line breaking, so the
  // mark never changes which line it is on, nor what this pass measured.
  var ALONE = 'data-shep-alone';
  function ends() {
    var all = document.querySelectorAll('.shep-bar > .shep-grp-end');
    for (var i = 0; i < all.length; i++) {
      var g = all[i], alone = false;
      if (drawn(g)) {
        var prev = g.previousElementSibling;
        while (prev && (!drawn(prev) || prev.getBoundingClientRect().height < 1
                        || /^(absolute|fixed)$/.test(getComputedStyle(prev).position))) {
          prev = prev.previousElementSibling;
        }
        alone = !!prev && g.getBoundingClientRect().top >= prev.getBoundingClientRect().bottom - 1;
      }
      if (g.hasAttribute(ALONE) !== alone) { g.toggleAttribute(ALONE, alone); }
    }
  }
  // **The research tabs' group separators only while the tabs sit on one line** (TAB_GROUP_CSS; the
  // skill's §3; the design review of LR2, DR-3): a row the browser wrapped (a tab's line under the
  // first tab's, at 320 CSS px) is marked TABS_WRAPPED and draws no separator, so no line starts
  // with one; each group keeps its gap. The separator is an empty ::before with no width of its
  // own in the flow, so the mark never changes where a tab wraps, nor what this pass measured.
  // **A line led by a group's first tab starts on the row's edge** (the recheck of the
  // integration, RC-DR3-1): its gap, a margin before it, would put that line in by the gap, so
  // each tab of such a line is marked TAB_PULL and drawn moved back by the gap, a transform: no
  // layout changes, so no tab wraps elsewhere and the lines read here (by their tops) stay.
  var TABS_WRAPPED = 'data-shep-tabs-wrapped', TAB_PULL = 'data-shep-tab-pull';
  function tabLines() {
    var row = document.querySelector('#shep-research-nav > .tab-wrapper > .tab-container');
    if (!row) { return; }
    var tabs = row.querySelectorAll(':scope > button[role="tab"]'), top = null, wrapped = false, pull = false;
    for (var i = 0; i < tabs.length; i++) {
      if (!drawn(tabs[i])) { continue; }
      var box = tabs[i].getBoundingClientRect();
      if (top === null) { top = box.top; }
      else if (box.top >= top + box.height / 2) {
        wrapped = true;
        top = box.top;
        pull = parseFloat(getComputedStyle(tabs[i]).marginInlineStart) > 0;
      }
      if (tabs[i].hasAttribute(TAB_PULL) !== pull) { tabs[i].toggleAttribute(TAB_PULL, pull); }
    }
    if (row.hasAttribute(TABS_WRAPPED) !== wrapped) { row.toggleAttribute(TABS_WRAPPED, wrapped); }
  }
  // **Words beside a control only while they are one line** (style.py's ``shep-beside``): words
  // of the shared kind, the last item of any wrapping row after the control they explain (a
  // ``shep-beside-row``, a panel's foot, a bar, a group: every container, never one page's; LR2c),
  // that stand beside its control on two lines or more (a sentence capped at the measure in a wide
  // row: Training's "Set by you" line at 2560 px) are marked OWN_LINE and take the row's next line,
  // from its start. The browser moves words that do not fit beside on one line to the next line
  // whole by itself (their basis is their one line); this measure is only for what CSS cannot
  // express: words that fit beside as a box capped at the measure, but on two lines (Models'
  // foot is such a row since LR3b: its grid's cell of words and their measure are gone). Each
  // is measured with its mark off (put back before anything is painted), so the mark never
  // changes what it measured.
  var OWN_LINE = 'data-shep-own-line';
  // The lines an element's words are drawn on: its text's own boxes, top to bottom.
  function lines(el) {
    var boxes = [], walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    for (var t = walk.nextNode(); t; t = walk.nextNode()) {
      if (!t.data.trim()) { continue; }
      var range = document.createRange();
      range.selectNodeContents(t);
      var rects = range.getClientRects();
      for (var j = 0; j < rects.length; j++) { if (rects[j].width > 0.5 && rects[j].height > 0.5) { boxes.push(rects[j]); } }
    }
    boxes.sort(function (a, b) { return a.top - b.top; });
    var n = 0, bottom = -Infinity;
    for (var i = 0; i < boxes.length; i++) {
      var q = boxes[i];
      if (q.top > bottom - q.height / 2) { n += 1; bottom = q.bottom; } else { bottom = Math.max(bottom, q.bottom); }
    }
    return n;
  }
  function besides() {
    var all = document.querySelectorAll('.shep-beside');
    for (var i = 0; i < all.length; i++) {
      var box = all[i], own = false;
      if (drawn(box)) {
        var was = box.hasAttribute(OWN_LINE);
        if (was) { box.removeAttribute(OWN_LINE); }
        var b = box.getBoundingClientRect(), beside = false;
        for (var k = box.parentElement.firstElementChild; k; k = k.nextElementSibling) {
          if (k === box || !drawn(k)) { continue; }
          var q = k.getBoundingClientRect();
          if (q.height >= 1 && q.top < b.bottom - 1 && q.bottom > b.top + 1) { beside = true; }
        }
        own = beside && lines(box) > 1;
        if (was) { box.setAttribute(OWN_LINE, ''); }
      }
      if (box.hasAttribute(OWN_LINE) !== own) { box.toggleAttribute(OWN_LINE, own); }
    }
  }
  // **R-WIDTH: a button is full width only as the single action of an area no wider than its
  // fields** (the owner's D12 of 2026-11-24: "whether a button is full width depends on its
  // action area"; style.py: every action is its words' width): an action area (a column, a
  // panel's footer or a bar the layout sizes, never a group sized by what it holds) that holds
  // one drawn action and no field, nothing beside that action (a row or a bar: nothing else
  // drawn in it, whether or not it wrapped; a column: nothing else on the action's line), and is
  // no wider than the widest field of its panel, is marked SPAN, and its action spans it (a
  // form's one action under a column of fields). The area is the action's parent, or, where that
  // is a column that only wraps the action inside a row of actions, that row. Each is measured
  // with its mark off (put back before anything is painted), so the mark never changes what it
  // measured. **A row or bar that holds words beside its action is no one-action area** (the L8
  // close, S2's open item 6): a reason or phrase slot of the shared kind (``shep-beside``), drawn
  // or not, so the action keeps one width whether or not its reason shows (Fine-tune's Start
  // spanned its bar while its reason slot was empty, and kept its words' width only by a page
  // copy of the button rule).
  var SPAN = 'data-shep-span', ACTION = 'button.lg, button.md, button.sm';
  var ACTION_AREA = ':is(.row, .column, .shep-panel-ft, .shep-bar) > :is(' + ACTION + ')';
  var FIELD = '.block:has(textarea, select, input:not([type=hidden]):not([type=radio]):not([type=checkbox]))';
  // An area's drawn actions, each with the child of the area it stands in.
  function actionsOf(area) {
    var out = [];
    for (var c = area.firstElementChild; c; c = c.nextElementSibling) {
      if (!drawn(c)) { continue; }
      if (c.matches(ACTION)) { out.push([c, c]); }
      else if (c.matches('.column') && !c.querySelector(FIELD)) {
        for (var k = c.firstElementChild; k; k = k.nextElementSibling) { if (drawn(k) && k.matches(ACTION)) { out.push([k, c]); } }
      }
    }
    return out;
  }
  function areaOf(button) {
    var area = button.parentElement, up = area.parentElement;
    if (area.matches('.column') && up && up.matches('.row') && !area.querySelector(FIELD)) { return up; }
    return area;
  }
  function holdsWords(box) {
    if (!box.matches('.row, .shep-bar')) { return false; }
    for (var c = box.firstElementChild; c; c = c.nextElementSibling) {
      if (c.matches('.shep-beside')) { return true; }
    }
    return false;
  }
  function spanned(box) {
    if (box.matches('.shep-grp') || box.querySelector(FIELD) || holdsWords(box)) { return false; }
    var acts = actionsOf(box);
    if (acts.length !== 1) { return false; }
    var a = acts[0][0].getBoundingClientRect(), across = box.matches('.row, .shep-bar');
    for (var c = box.firstElementChild; c; c = c.nextElementSibling) {
      if (c === acts[0][1] || !drawn(c)) { continue; }
      var q = c.getBoundingClientRect();
      if (q.width < 1 || q.height < 1) { continue; }
      if (across || (q.top < a.bottom - 1 && q.bottom > a.top + 1)) { return false; }
    }
    var panel = box.closest('.shep-panel') || box.parentElement, widest = 0;
    var fields = panel ? panel.querySelectorAll(FIELD) : [];
    for (var f = 0; f < fields.length; f++) {
      if (drawn(fields[f])) { widest = Math.max(widest, fields[f].getBoundingClientRect().width); }
    }
    var s = getComputedStyle(box);
    var room = box.clientWidth - (parseFloat(s.paddingLeft) || 0) - (parseFloat(s.paddingRight) || 0);
    return widest > 0 && room <= widest + 1;
  }
  // **A column that only wraps an action is that action's own box** (WRAP; the L8 close, CK8-3):
  // a column with no field, in a row, that holds one drawn action and nothing else in its flow (a
  // cover laid over the action aside: Diagnosis' Run Diagnosis under its ⓘ's cover) is sized by
  // its action, as the action is by its words, unless the row is spanned (its action then spans
  // it, the column with it). It grew as any column does, and Run Diagnosis, its words' width,
  // stood a 230 px hole away from Clear, its companion in the row.
  var WRAP = 'data-shep-wrap';
  function wrapsOne(col) {
    var up = col.parentElement, one = 0;
    if (!col.matches('.column') || !up || !up.matches('.row') || up.hasAttribute(SPAN)
        || col.querySelector(FIELD)) { return false; }
    for (var c = col.firstElementChild; c; c = c.nextElementSibling) {
      if (!drawn(c) || /^(absolute|fixed)$/.test(getComputedStyle(c).position)) { continue; }
      if (!c.matches(ACTION) || ++one > 1) { return false; }
    }
    return one === 1;
  }
  function spans() {
    var areas = [], all = document.querySelectorAll(ACTION_AREA);
    for (var i = 0; i < all.length; i++) {
      if (!drawn(all[i])) { continue; }
      var area = areaOf(all[i]);
      if (areas.indexOf(area) < 0) { areas.push(area); }
    }
    for (var a = 0; a < areas.length; a++) {
      var box = areas[a], was = box.hasAttribute(SPAN);
      if (was) { box.removeAttribute(SPAN); }
      var span = spanned(box);
      if (was) { box.setAttribute(SPAN, ''); }
      if (box.hasAttribute(SPAN) !== span) { box.toggleAttribute(SPAN, span); }
    }
    var marked = document.querySelectorAll('[' + SPAN + ']');
    for (var m = 0; m < marked.length; m++) { if (areas.indexOf(marked[m]) < 0) { marked[m].removeAttribute(SPAN); } }
    var wraps = [];
    for (var w = 0; w < all.length; w++) {
      var col = all[w].parentElement;
      if (drawn(all[w]) && wraps.indexOf(col) < 0 && wrapsOne(col)) { wraps.push(col); }
    }
    for (var n = 0; n < wraps.length; n++) { if (!wraps[n].hasAttribute(WRAP)) { wraps[n].setAttribute(WRAP, ''); } }
    var had = document.querySelectorAll('[' + WRAP + ']');
    for (var h = 0; h < had.length; h++) { if (wraps.indexOf(had[h]) < 0) { had[h].removeAttribute(WRAP); } }
  }
  // **One table frame, in two forms** (LR-D3, R20, R21; the skill's §2 "One shared table frame"
  // and §8). A box that scrolls sideways is a scroll container on both axes (CSS Overflow 3), and
  // a sticky header sticks to its nearest one, so a frame that scrolls sideways is its header's
  // scrollport and that header can never stick to the area's region. Each frame's table is read
  // against the frame's own width (the table's width never depends on the frame's form or on a
  // mark this pass sets) and the frame is marked with its form (TBL): "fit", the table no wider
  // than its frame, which then scrolls neither way and lies in its area's region, its header
  // sticky to that region (`style.py`, side by side); "x", wider, which scrolls sideways with no
  // height cap (no vertical region of its own) and a header that is not sticky; "region", wider
  // in a frame that scrolls down too, its area's one region (`shep-tbl-region`, declared by its
  // page), its header sticky in it. A wider table in a frame that does not scroll sideways
  // itself (a page's `overflow: visible`) takes no form: its area's region scrolls it. A
  // sideways frame holding no focus stop of its own is one (a named region, as the WAI's tables
  // tutorial draws it), so the keyboard reaches and scrolls it in every browser (TBL_STOP marks
  // what the pass set, taken back when it fits again and holds no focus). Its rows keep their
  // identity as it scrolls: the identity column (a row's own header cell, else its first cell)
  // is pinned (PIN) only while it takes less than half the frame (§2: a pinned column never
  // covers data or takes most of a narrow screen), its width given to the left cue (PIN_W: content passes under the
  // pinned column and fades there). The header's room (HEAD_H) is what a row or a fold toggle
  // focused under a sticky header scrolls clear of (`style.py`'s scroll margins): where the header
  // ends once it sticks, 0 where it does not (R21: the model list's own script set it). A scroll
  // margin counts from its region's top, while a sticky header sticks under the region's padding
  // and its own `top` (`stuckAt`; BACKLOG 118, R12's finding A: Diagnosis' rows reached by
  // Shift+Tab lay 14 px under it); a sideways frame's header is moved to the region's top
  // (`heads`). Its height is read unrounded and the room rounded up, so a row clears it whole.
  var TBL = 'data-shep-tbl', PIN = 'data-shep-tbl-pin', TBL_STOP = 'data-shep-tbl-stop';
  var PIN_W = '--shep-tbl-pin-w', HEAD_H = '--shep-tbl-head-h';
  var FOCUS_STOP = 'a[href], button, input:not([type=hidden]), select, textarea, summary, [tabindex]';
  function stuckAt(th, top) {
    for (var p = th.parentElement; p && p !== document.body; p = p.parentElement) {
      var ps = getComputedStyle(p);
      if (!/^(visible|clip)$/.test(ps.overflowX) || !/^(visible|clip)$/.test(ps.overflowY)) {
        return (parseFloat(ps.paddingTop) || 0) + top;
      }
    }
    return top;
  }
  function identityOf(row) {
    for (var i = 0; i < row.cells.length; i++) { if (row.cells[i].matches('th[scope=row]')) { return row.cells[i]; } }
    return row.cells[0] || null;
  }
  function setVar(el, name, value) {
    if (el.style.getPropertyValue(name) !== value) { el.style.setProperty(name, value); }
  }
  function tables() {
    var all = document.querySelectorAll('.shep-tbl-wrap');
    for (var i = 0; i < all.length; i++) {
      var w = all[i], t = w.querySelector(':scope > table');
      if (!t || !drawn(w)) { continue; }
      var wide = t.getBoundingClientRect().width > w.clientWidth + 1, form = 'fit';
      if (wide) {
        // Whether the frame itself scrolls sideways, read with the fit form's `clip` off (the one
        // form that sets its overflow). A frame its page draws `overflow: visible` scrolls nothing
        // of its own: its table spills into its area's region, which scrolls it (the Models tree,
        // Datasets' table, Diagnosis' drawer tree, until their pages move: LR3b, LR4), so it takes
        // no form, pin or focus stop, and its header keeps sticking to that region.
        if (w.getAttribute(TBL) === 'fit') { w.removeAttribute(TBL); }
        var fs = getComputedStyle(w);
        form = !scrolls(fs.overflowX) ? '' : scrolls(fs.overflowY) ? 'region' : 'x';
      }
      var sideways = form !== 'fit' && form !== '';
      if (!form) { if (w.hasAttribute(TBL)) { w.removeAttribute(TBL); } }
      else if (w.getAttribute(TBL) !== form) { w.setAttribute(TBL, form); }
      var pin = false, pinW = 0;
      if (sideways) {
        var body = t.tBodies.length ? t.tBodies[0].rows : [];
        for (var r = 0; r < body.length; r++) {
          if (body[r].cells.length < 2 || !drawn(body[r])) { continue; }
          var id = identityOf(body[r]);
          if (id && !id.hasAttribute('colspan')) {
            var width = id.getBoundingClientRect().width;
            pin = width < w.clientWidth / 2;
            pinW = pin ? Math.ceil(w.clientLeft + width) : 0;
          }
          break;
        }
      }
      if (w.hasAttribute(PIN) !== pin) { w.toggleAttribute(PIN, pin); }
      setVar(w, PIN_W, pinW + 'px');
      var th = t.tHead ? t.tHead.querySelector('th') : null, stuck = false, at = 0;
      if (th) {
        var hs = getComputedStyle(th);
        stuck = form === 'x' || (hs.position === 'sticky' && hs.top !== 'auto');
        if (stuck && form !== 'x') { at = stuckAt(th, parseFloat(hs.top) || 0); }
      }
      setVar(w, HEAD_H, (stuck ? Math.ceil(at + t.tHead.getBoundingClientRect().height) : 0) + 'px');
      var added = w.hasAttribute(TBL_STOP);
      var stop = sideways && (added || (!w.hasAttribute('tabindex') && !w.querySelector(FOCUS_STOP)));
      if (stop && !added) {
        w.setAttribute(TBL_STOP, '');
        w.setAttribute('tabindex', '0');
        w.setAttribute('role', 'region');
        w.setAttribute('aria-label', t.getAttribute('aria-label')
          || (t.caption ? t.caption.textContent.trim() : '') || 'Table');
      } else if (!stop && added && !w.contains(document.activeElement)) {
        // Taken back only once the focus is elsewhere (LR-D2: a reflow never loses the focus): a
        // frame that comes to fit while it holds the focus keeps its stop until the focus leaves,
        // and that `focusout` lays the page out again (below).
        w.removeAttribute(TBL_STOP);
        w.removeAttribute('tabindex');
        w.removeAttribute('role');
        w.removeAttribute('aria-label');
      }
    }
    heads();
  }
  // **A sideways frame keeps its heads in view as it is read down** (checkpoint A's answers,
  // Codex's point (ii), 2026-12-09: Compare keeps each column's identity, not only every value
  // within reach). Its header cannot stick to the region it is read down in (a sideways frame is
  // its header's scrollport, `tables` above), so the pass moves the header down inside its own
  // frame by as much as the frame's top lies above that region's top, never past the table's
  // last row (HEAD_Y, `style.py`): the heads stay at the region's top, over the rows read under
  // them, as a sticky header does; the header's room (HEAD_H) is a focused row's scroll margin.
  var HEAD_Y = '--shep-tbl-head-y';
  function heads() {
    var all = document.querySelectorAll('.shep-tbl-wrap[' + TBL + '="x"]');
    for (var i = 0; i < all.length; i++) {
      var w = all[i], t = w.querySelector(':scope > table'), h = t ? t.tHead : null, y = 0;
      if (h) {
        var top = 0;
        for (var p = w.parentElement; p && p !== document.body; p = p.parentElement) {
          if (scrolls(getComputedStyle(p).overflowY) && p.scrollHeight > p.clientHeight + 1) {
            top = p.getBoundingClientRect().top + p.clientTop;
            break;
          }
        }
        var room = t.offsetHeight - h.offsetHeight;
        y = Math.max(0, Math.min(room, top - w.getBoundingClientRect().top - w.clientTop));
      }
      setVar(w, HEAD_Y, y + 'px');
    }
  }
  document.addEventListener('scroll', heads, true);
  // **The compact navigation** (LR-S2 §2; LR2i; the module docstring): the same two tablists
  // presented as one control that names the area and the page shown, with the stage beside it,
  // and opens a list of every area and page (COMPACT_NAV), drawn while the header has no room for
  // its full form (layout(), below). Built once with createElement and textContent, kept right
  // after the area switch's own row in #shep-nav (put back when Gradio draws it again), and
  // written from the tabs selected on every pass. Its items own no state: a pick works the same
  // tab buttons a click would (goTo, the cross-links' path), so it sends what those clicks send
  // for its path (one select within the area shown; Research's and the page's across the areas),
  // and an item is disabled exactly while its tab is.
  var NAV = __NAV__, COMPACT = 'shep-nav-compact', CN_BRAND = 'shep-cnav-brand-alone';
  var CN_CHIPS = 'shep-cnav-chips-alone', CNAV_ITEM = '#shep-cnav-list button[data-shep-nav]';
  var cnavOpen = false;
  function make(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) { e.className = cls; }
    if (text) { e.textContent = text; }
    return e;
  }
  function navItem(id, label) {
    var li = make('li'), b = make('button', 'shep-cnav-item', label);
    b.type = 'button';
    b.setAttribute('data-shep-nav', id);
    li.appendChild(b);
    return li;
  }
  function buildCnav() {
    var root = make('div');
    root.id = 'shep-cnav';
    var bar = make('div', 'shep-cnav-bar'), btn = make('button', 'shep-cnav-btn');
    btn.type = 'button';
    btn.id = 'shep-cnav-btn';
    btn.setAttribute('aria-expanded', 'false');
    btn.setAttribute('aria-controls', 'shep-cnav-list');
    // Its name says what it opens, then where the reader is ("Areas and pages: Research,
    // Training"; the review's N-A11Y-1): the list's name, never drawn, before its own words.
    var name = make('span', '', NAV.label + ':');
    name.id = 'shep-cnav-name';
    name.hidden = true;
    btn.appendChild(name);
    btn.setAttribute('aria-labelledby', 'shep-cnav-name shep-cnav-words');
    var words = make('span', 'shep-cnav-words');
    words.id = 'shep-cnav-words';
    words.appendChild(make('span', 'shep-cnav-area'));
    words.appendChild(make('span', 'shep-vh shep-cnav-comma', ', '));
    words.appendChild(make('span', 'shep-cnav-page'));
    btn.appendChild(words);
    var mark = make('span', 'shep-cnav-mark');
    mark.setAttribute('aria-hidden', 'true');
    btn.appendChild(mark);
    bar.appendChild(btn);
    // The stage, as the full form's hint says it: plain text beside the control, no control.
    var hint = make('p', 'shep-cnav-stage');
    hint.id = 'shep-cnav-stage';
    hint.appendChild(make('span', 'shep-stage-k', STAGE_WORD + ':'));
    hint.appendChild(document.createTextNode(' '));
    hint.appendChild(make('span', 'shep-stage-v'));
    bar.appendChild(hint);
    root.appendChild(bar);
    var list = make('nav', 'shep-cnav-list');
    list.id = 'shep-cnav-list';
    list.setAttribute('aria-label', NAV.label);
    list.hidden = true;
    var top = make('ul', 'shep-cnav-areas');
    NAV.areas.forEach(function (a) {
      if (!a.stages) { top.appendChild(navItem(a.id, a.label)); return; }
      // An area with pages: its name and its stages are labels, never items.
      var li = make('li', 'shep-cnav-area-group'), head = make('p', 'shep-cnav-label', a.label);
      head.id = 'shep-cnav-l-' + a.id;
      li.appendChild(head);
      var stages = make('div', 'shep-cnav-stages');
      a.stages.forEach(function (st, i) {
        var g = make('div', 'shep-cnav-stage-group'), sub = make('p', 'shep-cnav-sublabel', st.label);
        sub.id = head.id + '-' + i;
        g.setAttribute('role', 'group');
        g.setAttribute('aria-labelledby', head.id + ' ' + sub.id);
        g.appendChild(sub);
        st.groups.forEach(function (grp) {
          var ul = make('ul', 'shep-cnav-group');
          grp.forEach(function (p) { ul.appendChild(navItem(p.id, p.label)); });
          g.appendChild(ul);
        });
        stages.appendChild(g);
      });
      li.appendChild(stages);
      top.appendChild(li);
    });
    list.appendChild(top);
    root.appendChild(list);
    return root;
  }
  function setText(el, text) { if (el && el.textContent !== text) { el.textContent = text; } }
  function setHidden(el, hidden) { if (el && el.hidden !== hidden) { el.hidden = hidden; } }
  function setAttr(el, name, value) {
    if (!el) { return; }
    if (value === null) { if (el.hasAttribute(name)) { el.removeAttribute(name); } }
    else if (el.getAttribute(name) !== value) { el.setAttribute(name, value); }
  }
  function cnav() {
    var nav = document.getElementById('shep-nav');
    var wrapper = nav ? nav.querySelector(':scope > .tab-wrapper') : null;
    if (!wrapper) { return null; }
    var root = document.getElementById('shep-cnav') || buildCnav();
    if (root.parentElement !== nav || root.previousElementSibling !== wrapper) { wrapper.after(root); }
    var outer = selected('shep-nav') || 'clinical', key = shownKey(), research = outer === RESEARCH;
    setText(root.querySelector('.shep-cnav-area'), research ? NAV.words[RESEARCH] : '');
    setHidden(root.querySelector('.shep-cnav-comma'), !research);
    setText(root.querySelector('.shep-cnav-page'), research ? (NAV.labels[key] || '') : (NAV.words[outer] || ''));
    var stageWords = STAGES[key] || '', hint = root.querySelector('.shep-cnav-stage');
    setText(hint.querySelector('.shep-stage-v'), stageWords);
    setHidden(hint, !stageWords);
    setAttr(document.getElementById('shep-cnav-btn'), 'aria-describedby', stageWords ? hint.id : null);
    var items = root.querySelectorAll('button[data-shep-nav]');
    for (var i = 0; i < items.length; i++) {
      var id = items[i].getAttribute('data-shep-nav'), tab = tabButton(id);
      setAttr(items[i], 'aria-current', id === key ? 'page' : null);
      if (items[i].disabled !== !!(tab && tab.disabled)) { items[i].disabled = !!(tab && tab.disabled); }
    }
    return root;
  }
  // Whether a box lies wholly inside the window's height (`viewBottom`, which marks no layout).
  function fullyInView(el) {
    var r = el.getBoundingClientRect();
    return r.top >= 0 && r.bottom <= viewBottom();
  }
  // **The open list is brought into view** (the review's N-LIST-1): where the window is too short
  // to show it under the header (the 320 x 180 extreme, the header taking nearly all of it),
  // opening it scrolls as much of the list as the window holds into view from its top, the page
  // shown's item with it; where that item is in view already nothing moves. Closing it with the
  // focus given back (Esc, a pick) brings the control into view again, so the focus is never left
  // off screen.
  // **Closing it gives the page back as it was** (checkpoint A's question 13, the owner's (a) of
  // 2026-12-09: the list stays in the flow, a page change while open, and closing it restores the
  // page's scroll position and its inputs). Opening it notes where the document and every region
  // the reader had scrolled stood (`cnavKept`); closing it without going to another page (Esc, the
  // control again, a click elsewhere, the page shown picked) puts each back once the list is gone,
  // so neither the list's own room nor the scroll that brought it into view moves the reader. The
  // list touches no input: what was entered stays as it was. A pick of another page drops the
  // note (that page opens as a tab's click opens it).
  // Its own name: the script's `kept` is the page this tab showed, which `ShepShell.kept` hands to
  // the page load (a second `var kept` in this one scope set it to null: a reload lost its page).
  var cnavKept = null;
  function scrolled() {
    var out = [], all = document.body ? document.body.getElementsByTagName('*') : [];
    var se = document.scrollingElement || document.documentElement;
    out.push([se, se.scrollTop, se.scrollLeft]);
    for (var i = 0; i < all.length; i++) {
      var e = all[i];
      if ((e.scrollTop > 0 || e.scrollLeft > 0) && !e.closest('#shep-cnav')) { out.push([e, e.scrollTop, e.scrollLeft]); }
    }
    return out;
  }
  function cnavSet(open, focusButton, leaving) {
    var btn = document.getElementById('shep-cnav-btn'), list = document.getElementById('shep-cnav-list');
    if (!btn || !list) { return; }
    if (open && !cnavOpen) { cnavKept = scrolled(); }
    var back = !open && cnavOpen && !leaving ? cnavKept : null;
    if (!open) { cnavKept = null; }
    cnavOpen = open;
    setAttr(btn, 'aria-expanded', open ? 'true' : 'false');
    setHidden(list, !open);
    for (var k = 0; back && k < back.length; k++) {
      if (!back[k][0].isConnected) { continue; }
      if (back[k][0].scrollTop !== back[k][1]) { back[k][0].scrollTop = back[k][1]; }
      if (back[k][0].scrollLeft !== back[k][2]) { back[k][0].scrollLeft = back[k][2]; }
    }
    var here = open ? list.querySelector('[aria-current="page"]') || list.querySelector('button') : null;
    if (here && !fullyInView(here)) {
      list.scrollIntoView({block: 'start'});
      if (!fullyInView(here)) { here.scrollIntoView({block: 'nearest'}); }
    }
    if (focusButton) {
      btn.focus({preventScroll: true});
      if (!fullyInView(btn)) { btn.scrollIntoView({block: 'center'}); }
    }
  }
  // The control opens and closes the list; an item closes it, gives the focus back to the
  // control and opens its page as a click on its tab does; a click anywhere else closes it.
  document.addEventListener('click', function (e) {
    var t = e.target && e.target.closest ? e.target : null;
    if (!t) { return; }
    if (t.closest('#shep-cnav-btn')) { cnavSet(!cnavOpen, false); return; }
    var item = t.closest(CNAV_ITEM);
    if (item) {
      e.preventDefault();
      cnavSet(false, true, item.getAttribute('aria-current') !== 'page');
      restoring = false;
      // A research page's tabs mount on Research's first opening, which a busy page may take a
      // few seconds to draw: the pick waits for its tab that long (about 20 s of frames).
      if (item.getAttribute('aria-current') !== 'page') { goTo(item.getAttribute('data-shep-nav'), '', 1200); }
      return;
    }
    if (cnavOpen && !t.closest('#shep-cnav-list')) { cnavSet(false, false); }
  });
  // Keys inside it: Esc closes the list and gives the focus back to the control; the arrows,
  // Home and End move between the items (Tab and Shift+Tab as everywhere).
  document.addEventListener('keydown', function (e) {
    if (!cnavOpen || !e.target || !e.target.closest || !e.target.closest('#shep-cnav')) { return; }
    if (e.key === 'Escape') { e.preventDefault(); cnavSet(false, true); return; }
    if (['ArrowDown', 'ArrowUp', 'Home', 'End'].indexOf(e.key) < 0) { return; }
    var items = Array.prototype.filter.call(document.querySelectorAll(CNAV_ITEM), function (b) { return !b.disabled; });
    if (!items.length) { return; }
    var at = items.indexOf(document.activeElement), n = items.length;
    var to = e.key === 'Home' ? 0 : e.key === 'End' ? n - 1
      : e.key === 'ArrowDown' ? (at + 1) % n : (at <= 0 ? n - 1 : at - 1);
    e.preventDefault();
    items[to].focus();
  }, true);
  // The focus leaving it for another element closes the list (a click elsewhere is the click's).
  document.addEventListener('focusout', function (e) {
    var root = document.getElementById('shep-cnav');
    if (!cnavOpen || !root || !root.contains(e.target)) { return; }
    if (e.relatedTarget && !root.contains(e.relatedTarget)) { cnavSet(false, false, true); }
  });
  // The tab button of the page shown, where a focus the compact form held goes when the full
  // form is drawn again.
  function shownTabButton() {
    var outer = selected('shep-nav') || 'clinical';
    return outer === RESEARCH ? tabButton(shownKey()) : tabButton(outer);
  }
  // **A box's one-line width** (the compact navigation's parts, LR2i): laid out on one line at
  // its widest for the measure alone, by its own inline style, put back before anything is
  // painted (a style change is no mutation this pass listens to), as fits() measures its forms.
  // A chip's words are read so whichever form hides them (`SHOWN`: drawn as a box, whole, for the
  // measure), so their width is the same in either form.
  var ONE_LINE = 'position:absolute !important;visibility:hidden !important;width:max-content !important;'
    + 'max-width:none !important;min-width:0 !important;flex-wrap:nowrap !important;white-space:nowrap !important;';
  var SHOWN = 'display:block !important;height:auto !important;overflow:visible !important;clip:auto !important;';
  function lineWidth(el, also) {
    if (!el) { return 0; }
    var kept = el.getAttribute('style');
    el.setAttribute('style', (kept ? kept + ';' : '') + ONE_LINE + (also || ''));
    var w = el.getBoundingClientRect().width;
    if (kept === null) { el.removeAttribute('style'); } else { el.setAttribute('style', kept); }
    return w;
  }
  function layout() {
    orientation();
    fits();
    tables();
    folds();
    // The words beside a control take their row's next line (`besides`) and an action spans its
    // area (`spans`) before any region's cut is measured (`cues`): either grows a foot under a
    // region, and a cut measured first was the one for the foot before it grew, its edge then
    // cutting a line to a sliver until some other change laid the page out (checkpoint A's
    // browser regression: Models' detail at 1850 x 960 with no transfer folder, Load's reason
    // moved to its own line after the detail's cut). Neither reads a region's height.
    besides();
    spans();
    cues();
    seps();
    ends();
    tabLines();
    var shell = document.getElementById('shep-shell');
    var row = document.querySelector('#shep-nav > .tab-wrapper > .tab-container');
    var chips = document.querySelector('#shep-chips .shep-chips');
    var brand = document.querySelector('#shep-brand .shep-brand');
    var right = row ? row.querySelector('.right-tab-group') : null;
    if (!shell || !row || !chips || !right) { return; }
    var compactNav = cnav();
    var left = 0;
    var buttons = row.querySelectorAll(':scope > button');
    for (var i = 0; i < buttons.length; i++) { left += buttons[i].offsetWidth; }
    // The Settings tab's own width: on a second line its group spans the row.
    var settingsTab = right.querySelector('[role="tab"]');
    var settings = settingsTab ? settingsTab.offsetWidth : right.offsetWidth;
    // What each part needs on one line, read from the parts as drawn and never from the forms this
    // sets (LR2g): the brand's words in their type, the area switch's boxes, and the chips' own
    // one-line width, in their whole words (each chip's up to its cap) and in their short words
    // (`chips.Chip`'s ``short``, the state without its details), read the same way in either form
    // (the review's N-HYST-1): the chip's own box (its mark, padding, gaps and ⓘ: the chip as
    // drawn less the words it draws now) and each words' box laid out on one line for the measure
    // alone (`lineWidth`, shown whatever the form hides), however the form draws them.
    var brandW = brand ? brand.offsetWidth : 0, room = shell.clientWidth;
    var chipsW = 0, chipGap = parseFloat(getComputedStyle(chips).columnGap) || 0;
    for (var c = 0; c < chips.children.length; c++) {
      var chip = chips.children[c], words = chip.querySelector('.shep-chip-text');
      var drawnWords = words && getComputedStyle(words).position !== 'absolute' ? words : chip.querySelector('.shep-chip-short');
      var box = chip.offsetWidth - (drawnWords ? drawnWords.offsetWidth : 0) + (c ? chipGap : 0);
      // A words' box drawn wider than its words (one given a width) counts as drawn; the compact
      // form's clipped box is narrower than its words, so this changes nothing between the forms.
      var whole = Math.max(lineWidth(words, SHOWN), words ? words.offsetWidth : 0);
      var cap = words ? parseFloat(getComputedStyle(words).maxWidth) : NaN;
      chipsW += box + Math.min(whole, isNaN(cap) ? whole : cap);
    }
    var need = 16 + brandW + 24 + left + 24 + chipsW + 16 + settings + 16;
    shell.style.setProperty('--shep-brand-w', brandW + 'px');
    shell.style.setProperty('--shep-settings-w', settings + 'px');
    // **Which form the header takes** (the compact navigation, LR2i; the module docstring), read
    // from the full form's own widths, which neither form changes (the full rows stay laid out,
    // hidden, in the compact form; the tabs are summed one by one, each as wide as its words,
    // with the gaps and insets drawn): compact while the brand, the area switch and Settings do
    // not fit one line (the line the full form gives them; 16 px insets, 24 px between parts, as
    // `need`), or while the research pages' tabs with their groups' gaps do not fit theirs, or,
    // in a short window (the SHORT mark: the header drawn denser), while the full row 1 would need
    // D10's second line with the chips in their whole words (`need`): a long GPU holder's chip or
    // a stopping job's then turns the header compact, the job's state still in view in its short
    // words and its whole words a click away (its ⓘ), so a long name never squeezes the work area
    // (checkpoint A's question 12, the owner's (b) of 2026-12-09; until then the chips' short words
    // decided it, the review's N-TRIGGER-1, and those states took D10's second line). In a taller
    // window the chips' whole words never decide it: where only they overflow, the full form takes
    // D10's second line. No size of the window decides it beyond the SHORT mark, only what the
    // header holds in its words as drawn.
    var navNeed = 16 + brandW + 24 + left + 24 + settings + 16;
    var rnav = document.getElementById('shep-research-nav');
    var rrow = rnav ? rnav.querySelector(':scope > .tab-wrapper > .tab-container') : null;
    var tabsOver = false;
    if (rrow && drawn(rnav) && rnav.clientWidth > 0) {
      var rs = getComputedStyle(rrow), tabsNeed = (parseFloat(rs.paddingLeft) || 0) + (parseFloat(rs.paddingRight) || 0);
      var rtabs = rrow.querySelectorAll(':scope > button[role="tab"]');
      for (var q = 0; q < rtabs.length; q++) {
        var ts = getComputedStyle(rtabs[q]);
        tabsNeed += rtabs[q].offsetWidth + (parseFloat(ts.marginLeft) || 0) + (parseFloat(ts.marginRight) || 0)
          + (q ? parseFloat(rs.columnGap) || 0 : 0);
      }
      tabsOver = tabsNeed > rnav.clientWidth + 0.5;
    }
    var compact = !!compactNav && (navNeed > room || tabsOver
      || (document.documentElement.hasAttribute(SHORT) && need > room));
    var focused = document.activeElement;
    if (compact !== shell.classList.contains(COMPACT)) {
      if (!compact) { cnavSet(false, false); }
      shell.classList.toggle(COMPACT, compact);
      // A reflow never loses the focus: a tab the hidden form held hands it to the control drawn,
      // and the control or an item of its list to the tab of the page shown.
      var moveTo = null;
      if (compact && focused && focused.closest && focused.closest('#shep-nav > .tab-wrapper, #shep-research-nav > .tab-wrapper')) {
        moveTo = document.getElementById('shep-cnav-btn');
      } else if (!compact && focused && focused.closest && focused.closest('#shep-cnav')) {
        moveTo = shownTabButton();
      }
      if (moveTo) { moveTo.focus({preventScroll: true}); }
    }
    // The full form: the brand beside the area switch while one line holds both, else on a line
    // of its own; wrapped, the chips beside Settings while their line holds both, else on that
    // line alone. The compact form: the brand, the control and the chips on one row while it
    // holds them (each part's one-line width, measured with the compact form drawn), else the
    // brand on a line of its own, and the chips on theirs.
    shell.classList.toggle('shep-brand-beside', !compact && 16 + brandW + 16 + left + 16 <= room);
    shell.classList.toggle('shep-nav-wrapped', !compact && need > room);
    shell.classList.toggle('shep-chips-alone', !compact && need > room && 16 + chipsW + 32 + settings + 16 > room);
    var brandAlone = false, chipsAlone = false;
    if (compact) {
      var navW = lineWidth(compactNav.querySelector('.shep-cnav-bar')), shortW = lineWidth(chips);
      brandAlone = 16 + brandW + 16 + navW + 16 > room;
      chipsAlone = (brandAlone ? 16 : 16 + brandW + 16) + navW + 24 + shortW + 16 > room;
    }
    shell.classList.toggle(CN_BRAND, brandAlone);
    shell.classList.toggle(CN_CHIPS, chipsAlone);
    shell.style.setProperty('--shep-chips-h', chips.offsetHeight + 'px');
    var line = Math.round(right.getBoundingClientRect().top - shell.getBoundingClientRect().top);
    shell.style.setProperty('--shep-chips-top', line + 'px');
    // D10: on the wrapped second line the states start on the brand's edge (Settings ends it).
    var edge = brand ? Math.round(brand.getBoundingClientRect().left - shell.getBoundingClientRect().left) : 16;
    shell.style.setProperty('--shep-chips-left', edge + 'px');
  }
  // The layout rule's titled ellipsis, on every page: a select's value or a
  // chip's words cut to an ellipsis have their whole text as their title, and
  // lose the title when they fit again (a segmented control's label wraps,
  // never cut: style.py's `.shep-seg`). Gradio sets a select's
  // value without an event to listen for, so each element is looked at again
  // on each layout pass (after the page changes) and when the pointer or the
  // focus reaches it.
  var TITLED = 'input[role="combobox"], .shep-chip-text';
  function titleOne(el) {
    var box = el, text;
    if (el.tagName === 'INPUT') { text = el.value || ''; }
    else { box = el.querySelector('span') || el; text = (box.textContent || '').trim(); }
    var want = text && box.scrollWidth > box.clientWidth + 1 ? text : '';
    if (want) { if (el.getAttribute('title') !== want) { el.setAttribute('title', want); } }
    else if (el.hasAttribute('title')) { el.removeAttribute('title'); }
  }
  function titles() {
    var all = document.querySelectorAll(TITLED);
    for (var i = 0; i < all.length; i++) { titleOne(all[i]); }
  }
  function titleAt(e) {
    var el = e.target && e.target.closest ? e.target.closest(TITLED) : null;
    if (el) { titleOne(el); }
  }
  document.addEventListener('mouseover', titleAt, true);
  document.addEventListener('focusin', titleAt, true);
  document.addEventListener('input', titleAt, true);
  // **Where the toasts sit** (LR2b; the WebUI skill's §9a; `style.py`'s toast rule; the owner's
  // toast rule of 2026-12-09, PLAN §7, checkpoint A answered): one consistent place, Gradio's one
  // `.toast-wrap` under the header at the top right (its bottom, __TOAST_TOP__), never moved to
  // dodge content: a toast floats over the page on purpose, so covering words, a heading, a row or
  // a chart there is no defect. It steps aside, onto the runtime footer's top (__TOASTS__="low",
  // the footer's height in view, __TOAST_BOTTOM__), only where the control holding the focus would
  // be entirely hidden under it (WCAG 2.4.11), and comes back under the header as soon as that is
  // no longer so (the focus moved on, or no toast is shown); where it would hide that control on
  // the footer too, it stays under the header. Until then it also stepped aside for the control
  // last pressed and for any part of the control in use under it (LR2b). A toast takes no focus,
  // and its arrival lays nothing out (`LAYS_NOTHING`): only this is measured again, then once more
  // when its slide-in has ended, and again as the page or a region scrolls while a toast is shown
  // (the header's bottom moves with it: a toast raised with the header scrolled away stayed over
  // it once scrolled back, the review of LR2b).
  // **A toast's live role follows its level** (the owner's item (4)): Error and Warning are
  // announced at once (`role=alert`), Success and Info politely (`role=status`, Gradio's own for
  // every level, set again here so the two can never disagree), each box set as it arrives.
  var TOASTS = '__TOASTS__', TOAST_WRAP = '.toast-wrap';
  function headBottom() {
    var parts = document.querySelectorAll('#shep-brand, #shep-chips, #shep-nav > .tab-wrapper, '
      + '#shep-research-nav > .tab-wrapper, #shep-cnav .shep-cnav-bar, #shep-cnav-list');
    var bottom = 0;
    for (var i = 0; i < parts.length; i++) {
      var r = parts[i].getBoundingClientRect();
      // The full form's rows kept laid out but hidden in the compact form are no part of it.
      if (r.width > 1 && r.height > 1 && getComputedStyle(parts[i]).visibility !== 'hidden') { bottom = Math.max(bottom, r.bottom); }
    }
    return Math.max(0, Math.round(bottom));
  }
  // The window's bottom, read here for this fixed overlay's place, and for whether the compact
  // list's item and control are in view (`fullyInView`), alone (it marks no layout: the layout
  // pass reads the window's size in area() only).
  function viewBottom() { return window.innerHeight; }
  function footRoom(bottom) {
    var foot = document.getElementById('runtime_footer');
    var r = foot ? foot.getBoundingClientRect() : null;
    return r && r.height > 0 && r.top < bottom ? Math.max(0, Math.round(bottom - r.top)) : 0;
  }
  // The focused control's box (none for the page itself or a toast's own Close).
  function focusBox() {
    var f = document.activeElement;
    if (!f || f === document.body || f === document.documentElement || f.closest(TOAST_WRAP)) { return null; }
    var r = f.getBoundingClientRect();
    return r.width > 0 && r.height > 0 ? r : null;
  }
  // Whether `boxes` (the toasts, each moved down by `dy`) hide every part of `r`: every point of a
  // grid over it lies under one of them (a control seen in a gap between two toasts is not hidden).
  function hidden(boxes, dy, r) {
    for (var i = 0; i <= 4; i++) {
      for (var j = 0; j <= 4; j++) {
        var x = Math.min(Math.max(r.left + (r.right - r.left) * i / 4, r.left + 0.5), r.right - 0.5);
        var y = Math.min(Math.max(r.top + (r.bottom - r.top) * j / 4, r.top + 0.5), r.bottom - 0.5);
        var under = false;
        for (var k = 0; k < boxes.length && !under; k++) {
          var q = boxes[k];
          under = x >= q.left && x <= q.right && y >= q.top + dy && y <= q.bottom + dy;
        }
        if (!under) { return false; }
      }
    }
    return true;
  }
  function toastRoles() {
    var items = document.querySelectorAll(TOAST_WRAP + ' .toast-body');
    for (var i = 0; i < items.length; i++) {
      var t = items[i], urgent = t.classList.contains('error') || t.classList.contains('warning');
      var role = urgent ? 'alert' : 'status', live = urgent ? 'assertive' : 'polite';
      if (t.getAttribute('role') !== role) { t.setAttribute('role', role); }
      if (t.getAttribute('aria-live') !== live) { t.setAttribute('aria-live', live); }
    }
  }
  function toasts() {
    var root = document.documentElement, top = headBottom(), bottom = viewBottom(), room = footRoom(bottom);
    root.style.setProperty('__TOAST_TOP__', top + 'px');
    root.style.setProperty('__TOAST_BOTTOM__', room + 'px');
    var wrap = document.querySelector(TOAST_WRAP);
    var items = wrap ? wrap.querySelectorAll('.toast-body') : [];
    toastRoles();
    var focus = focusBox();
    if (!items.length || !focus) { root.removeAttribute(TOASTS); return; }
    var boxes = [], first = Infinity, last = -Infinity;
    for (var i = 0; i < items.length; i++) {
      var r = items[i].getBoundingClientRect();
      boxes.push(r); first = Math.min(first, r.top); last = Math.max(last, r.bottom);
    }
    var low = root.getAttribute(TOASTS) === 'low', gap = 8;
    // Each place's offset from where the toasts are drawn now.
    var toTop = low ? (top + gap) - first : 0, toLow = low ? 0 : (bottom - room - gap) - last;
    var aside = hidden(boxes, toTop, focus) && !hidden(boxes, toLow, focus);
    if (aside !== low) { if (aside) { root.setAttribute(TOASTS, 'low'); } else { root.removeAttribute(TOASTS); } }
  }
  var placing = false;
  function toastsSoon() {
    if (placing) { return; }
    placing = true;
    requestAnimationFrame(function () { placing = false; toasts(); });
    setTimeout(toasts, 400);
  }
  document.addEventListener('focusin', toastsSoon, true);
  document.addEventListener('focusout', function () {
    if (document.querySelector(TOAST_WRAP + ' .toast-body')) { toastsSoon(); }
  }, true);
  document.addEventListener('scroll', function () {
    if (document.querySelector(TOAST_WRAP + ' .toast-body')) { toastsSoon(); }
  }, true);
  var queued = false;
  function update() {
    if (queued) { return; }
    queued = true;
    requestAnimationFrame(function () {
      queued = false; title(); labels(); stage(); layout(); titles(); toasts();
      if (typeof seenTogether === 'function') { seenTogether(); }
    });
  }
  // Gradio's status tracker (each output's progress overlay, hidden for a hidden progress)
  // changes on every event sent, a timer's poll included: its own nodes lay nothing out, so a
  // change inside one never lays the page out again (the L8 close: every timer poll laid the
  // whole page out, a frame grew to 200 ms once every page was drawn, and the page never rested).
  // So too the help bubble, fixed over the page: a change of its side (its class) laid the page
  // out again under a region the reader had scrolled, and the region went back to its top (the
  // L8 close's final fix: Training at 1366 x 768, a ⓘ's preview re-placed as Parameters scrolled
  // to "Reset to reference", the focused Reset left under the edge).
  var LAYS_NOTHING = '[data-testid="status-tracker"], #shep-help-bubble, .toast-wrap';
  function laysOut(records) {
    for (var i = 0; i < records.length; i++) {
      var t = records[i].target;
      var el = t && t.nodeType === 1 ? t : (t ? t.parentElement : null);
      if (!el || !el.closest(LAYS_NOTHING)) { return true; }
    }
    return false;
  }
  // A page shown, a panel shown or hidden (a drawer; Gradio's hidden class),
  // the page's own class that changes its panels: each lays the page out again.
  function toastsChanged(records) {
    for (var i = 0; i < records.length; i++) {
      var t = records[i].target;
      var el = t && t.nodeType === 1 ? t : (t ? t.parentElement : null);
      if (el && el.closest(TOAST_WRAP)) { return true; }
    }
    return false;
  }
  new MutationObserver(function (records) {
    if (toastsChanged(records)) { toastRoles(); toastsSoon(); }
    if (laysOut(records)) { update(); }
  })
    .observe(document.documentElement,
      {childList: true, subtree: true, attributes: true, attributeFilter: ['aria-selected', 'class']});
  window.addEventListener('resize', update);
  // **A Details opened or closed lays the page out again** (LR2d): a native disclosure's `open`
  // changes no class and resizes no box this pass watches, so a region it grew kept no cue (and
  // one it shrank kept a stale one) until something else moved. `toggle` does not bubble; it is
  // heard as it passes the document on its way down.
  document.addEventListener('toggle', function () { update(); }, true);
  // **The focus leaving a table frame the pass made a focus stop** lays the page out again, so a
  // frame that came to fit while it held the focus gives its stop back then (`tables()`).
  document.addEventListener('focusout', function (e) {
    var el = e.target;
    if (el && el.closest && el.closest('[' + TBL_STOP + ']')) { update(); }
  }, true);
  // A font arriving redraws text in its own widths: the fit is measured again.
  if (document.fonts && document.fonts.addEventListener) {
    document.fonts.addEventListener('loadingdone', update);
  }
  if (window.ResizeObserver) {
    var ro = new ResizeObserver(update);
    var watch = setInterval(function () {
      var chips = document.querySelector('#shep-chips');
      var shell = document.getElementById('shep-shell');
      if (chips && shell) { ro.observe(chips); ro.observe(shell); clearInterval(watch); }
    }, 200);
  }
  // **A notice's next step** (`renderers.notice_block`'s link): a click on a button with
  // data-shep-go opens that page as a tab click does (the research area first for a research
  // page), then brings the element named by data-shep-focus into view and moves the focus to
  // its heading. Only the places GO_TARGETS lists are opened; any other value does nothing.
  var GO = __GO__;
  function tabButton(page) {
    var outer = page === 'settings' || page === 'clinical' || page === RESEARCH;
    return document.getElementById((outer ? 'shep-tab-' : 'shep-page-') + page + '-button');
  }
  function land(focusId, tries) {
    var el = focusId ? document.getElementById(focusId) : null;
    if (!el || !drawn(el)) {
      if (focusId && tries > 0) { requestAnimationFrame(function () { land(focusId, tries - 1); }); }
      return;
    }
    var head = el.querySelector('h1, h2, h3') || el;
    if (!head.hasAttribute('tabindex')) { head.setAttribute('tabindex', '-1'); }
    head.scrollIntoView({block: 'start'});
    head.focus({preventScroll: true});
  }
  // **Research's first opening** (LR2i): Gradio draws the research tabs, then sends the page they
  // show its select and renders that page's content; a click on another page's tab before that
  // render is undone by it (the page shown goes back to Training, its select sent twice). So where
  // goTo opens Research before its tabs were ever drawn, it clicks the page's tab once two
  // location writers have been sent since (Research's select and the shown page's) and a frame
  // has been drawn after them, or, should they not come, a second after the tab was drawn.
  // **The last choice wins** (the review's N-RACE-1): each goTo is a choice of its own (`going`
  // counts them, and the reader's own click on a tab is one), and one still waiting when a later
  // choice is made stops; the later one waits for the same opening (`opening`) if it is still
  // under way, so its click is not undone by it either.
  var going = 0, opening = null;
  document.addEventListener('click', function (e) {
    if (e.isTrusted && e.target && e.target.closest && e.target.closest('[role="tab"]')) { going += 1; }
  }, true);
  function mounted(m) {
    m.drawn += 1;
    if (sends >= m.sends) { m.after += 1; }
    return m.after > 1 || m.drawn > 60;
  }
  function goTo(page, focusId, tries, mount, choice) {
    var research = page !== 'settings' && page !== 'clinical';
    if (choice === undefined) {
      choice = going += 1;
      mount = research ? opening : null;
    } else if (choice !== going) {
      return;
    }
    var outer = tabButton(research ? RESEARCH : page);
    if (research && outer && outer.getAttribute('aria-selected') !== 'true') {
      if (!tabButton(page)) { mount = opening = {sends: sends + 2, drawn: 0, after: 0}; }
      outer.click();
    }
    var tab = tabButton(page);
    if (!tab || !drawn(tab) || (mount && !mount.done && !mounted(mount))) {
      if (tries > 0) { requestAnimationFrame(function () { goTo(page, focusId, tries - 1, mount, choice); }); }
      return;
    }
    if (mount) { mount.done = true; if (opening === mount) { opening = null; } }
    if (tab.getAttribute('aria-selected') !== 'true') { tab.click(); }
    land(focusId, 120);
  }
  document.addEventListener('click', function (e) {
    var b = e.target && e.target.closest ? e.target.closest('button[data-shep-go]') : null;
    if (!b) { return; }
    var page = b.getAttribute('data-shep-go') || '', focusId = b.getAttribute('data-shep-focus') || '';
    if (!Object.prototype.hasOwnProperty.call(GO, page)) { return; }
    if (GO[page].indexOf(focusId) < 0) { focusId = ''; }
    e.preventDefault();
    restoring = false;
    goTo(page, focusId, 120);
  });
  // **R-WHY, a dimmed control's reason** (`renderers.reason_phrase`): an element that says why
  // controls are dimmed names them by id (data-for: a phrase beside them, a line of the cause
  // in the page's words, or the cause's own notice in the same bar); each such control is
  // described by it (aria-describedby), by every element that names it, and a description
  // whose element is gone is taken back. A line in the page's words (`renderers.marked_line`'s
  // `control`: a need line beside dimmed controls, or a cause's line under them) names them so.
  // Its ids are merged with the field help's (`help.DESCRIBED_BY_JS`): each script adds and
  // takes back only its own, so a dimmed field with a ⓘ keeps its info line, its help text and
  // its phrase.
__DESCRIBED_BY__
  var BY = 'data-shep-why-by';
  var WHY_FOR = 'button.shep-why[data-for], .shep-nb[data-for], .shep-reason[data-for]';
  function describeDimmed() {
    var want = {}, done = [];
    var els = document.querySelectorAll(WHY_FOR);
    for (var i = 0; i < els.length; i++) {
      var el = els[i], ids = (el.getAttribute('data-for') || '').split(/\s+/).filter(Boolean);
      if (!ids.length) { continue; }
      if (!el.id) { el.id = 'shep-why-' + ids[0]; }
      for (var j = 0; j < ids.length; j++) { (want[ids[j]] = want[ids[j]] || []).push(el.id); }
    }
    Object.keys(want).forEach(function (id) {
      var c = document.getElementById(id);
      if (!c) { return; }
      // A field's block: its own control, never the help's ⓘ drawn in its label.
      var b = c.matches('button, input, textarea, select') ? c
        : (c.querySelector('input:not([type=hidden]), textarea, select') || c.querySelector('button:not(.shep-i)') || c);
      describedBy(b, BY, want[id]);
      done.push(b);
    });
    // A control no element names any more: its own ids taken back, every other kept.
    var stale = document.querySelectorAll('[' + BY + ']');
    for (var k = 0; k < stale.length; k++) {
      if (done.indexOf(stale[k]) < 0) { describedBy(stale[k], BY, []); }
    }
    seenTogether();
  }
  // **A dimmed control and its words come into view together** (LR4, the skill's §2: "they are in
  // view with it"; the walk's `adjacency`, "seen together"): where the page scrolls a control into
  // view (a script's nearest scroll) or the focus brings its phrase there, each takes as scroll
  // margin the distance to the far edge of the other, so the nearest scroll shows both; a pair
  // farther apart than half the window keeps none (it could not be seen whole anyway). Measured
  // on each pass that ties them and on a resize, never moved back and forth.
  var TIE_MARGIN = 'data-shep-tie-margin';
  function seenTogether() {
    var old = document.querySelectorAll('[' + TIE_MARGIN + ']');
    for (var i = 0; i < old.length; i++) {
      old[i].style.removeProperty('scroll-margin-top');
      old[i].style.removeProperty('scroll-margin-bottom');
      old[i].removeAttribute(TIE_MARGIN);
    }
    var els = document.querySelectorAll(WHY_FOR);
    for (var j = 0; j < els.length; j++) {
      var w = els[j], ids = (w.getAttribute('data-for') || '').split(/\s+/).filter(Boolean);
      var line = w.closest('.shep-reason') || w;
      if (!line.getClientRects().length) { continue; }
      var wr = line.getBoundingClientRect(), own = w.getBoundingClientRect();
      for (var m = 0; m < ids.length; m++) {
        var c = document.getElementById(ids[m]);
        if (!c || !c.getClientRects().length) { continue; }
        var cr = c.getBoundingClientRect(), span = Math.max(wr.bottom, cr.bottom) - Math.min(wr.top, cr.top);
        if (span > innerHeight / 2) { continue; }
        if (wr.top >= cr.bottom - 1) {
          margin(c, 'bottom', wr.bottom - cr.bottom); margin(line, 'top', wr.top - cr.top);
          if (w !== line) { margin(w, 'top', own.top - cr.top); margin(w, 'bottom', wr.bottom - own.bottom); }
        } else if (cr.top >= wr.bottom - 1) {
          margin(c, 'top', cr.top - wr.top); margin(line, 'bottom', cr.bottom - wr.bottom);
          if (w !== line) { margin(w, 'bottom', cr.bottom - own.bottom); margin(w, 'top', own.top - wr.top); }
        }
      }
    }
  }
  function margin(el, side, px) {
    var prop = 'scroll-margin-' + side, now = parseFloat(el.style.getPropertyValue(prop)) || 0;
    if (px > now) { el.style.setProperty(prop, Math.ceil(px) + 'px'); }
    el.setAttribute(TIE_MARGIN, '');
  }
  window.addEventListener('resize', function () { requestAnimationFrame(seenTogether); });
  var whyPending = false;
  new MutationObserver(function (records) {
    if (whyPending || !laysOut(records)) { return; }
    whyPending = true;
    requestAnimationFrame(function () { whyPending = false; describeDimmed(); });
  }).observe(document.documentElement, {childList: true, subtree: true});
  // A phrase whose reason is a notice: the notice drawn on this screen (its key, or one it is
  // drawn with: data-why-notice) comes into view at its nearest edge and its link takes the
  // focus; with none drawn, the notice's place in the GUI opens (data-why-go), as its link does.
  function drawnNotice(keys) {
    var all = document.querySelectorAll('.shep-nb[data-notice], .shep-nb[data-notice-also]');
    for (var i = 0; i < all.length; i++) {
      var n = all[i];
      var has = ((n.getAttribute('data-notice') || '') + ' ' + (n.getAttribute('data-notice-also') || ''))
        .split(/\s+/);
      if (keys.some(function (k) { return k && has.indexOf(k) >= 0; }) && drawn(n)) { return n; }
    }
    return null;
  }
  document.addEventListener('click', function (e) {
    var b = e.target && e.target.closest ? e.target.closest('button.shep-why[data-why-notice]') : null;
    if (!b) { return; }
    e.preventDefault();
    var notice = drawnNotice((b.getAttribute('data-why-notice') || '').split(/\s+/));
    if (notice) {
      notice.scrollIntoView({block: 'nearest', inline: 'nearest'});
      var link = notice.querySelector('button.shep-nb-go, .shep-nb-more > summary');
      if (!link) { link = notice; if (!link.hasAttribute('tabindex')) { link.setAttribute('tabindex', '-1'); } }
      link.focus({preventScroll: true});
      return;
    }
    var page = b.getAttribute('data-why-go') || '', focusId = b.getAttribute('data-why-focus') || '';
    if (!Object.prototype.hasOwnProperty.call(GO, page)) { return; }
    if (GO[page].indexOf(focusId) < 0) { focusId = ''; }
    restoring = false;
    goTo(page, focusId, 120);
  });
  // ``layOut``: the layout pass now, no frame waited for, for a page that draws a part shown for
  // a measure alone. The marks inside that part are then those of it shown, so the measure never
  // reads a mark the pass set while the part was hidden (Training's fold under the Automatic
  // choice, the L8 LOOK5's L8-1: the "Set by you" line's own line is measured only while drawn,
  // and the fold read its own result back, opening and closing about 24 times a second).
  window.ShepShell = {update: update, layOut: layout, title: title, titles: titles, kept: kept, sent: sent,
                      go: goTo, restored: function () { restoring = false; update(); },
                      // ``cue``: the scroll cue of one region now, for a part whose changes lay
                      // nothing out (the help bubble's text, placed by `help.py`).
                      cue: function (el) { if (el && !el.matches(NOT_REGION)) { cue(el); } }};
})();
"""

#: The shell's scripts, for the mount's ``head=`` (with the help script): its
#: own, then a single select's picks (`PICKS_HEAD`) and the state its list's
#: box says (`SELECT_EXPANDED_HEAD`).
SHELL_HEAD = ("<script>" + _SHELL_JS
              .replace("__TITLES__", as_json_for_script(TITLES))
              .replace("__DEFAULT__", DEFAULT_RESEARCH_PAGE)
              .replace("__KEPT__", KEPT_PAGE)
              .replace("__RESEARCH_LABEL__", as_json_for_script(RESEARCH_TABLIST_LABEL))
              .replace("__STAGES__", as_json_for_script(STAGES))
              .replace("__STAGE_WORD__", as_json_for_script(STAGE_WORD))
              .replace("__NAV__", as_json_for_script(COMPACT_NAV))
              .replace("__LAYOUT__", LAYOUT_ATTR).replace("__SHORT__", SHORT_ATTR)
              .replace("__SHORT_BELOW__", str(SHORT_BELOW))
              .replace("__FLOOR_W__", str(FLOOR_WIDTH))
              .replace("__FIT__", FIT).replace("__FIT_WIDE__", FIT_WIDE)
              .replace("__NARROW__", NARROW_ATTR).replace("__SEG_WHOLE__", SEG_WHOLE)
              .replace("__ROOMY__", ROOMY_ATTR).replace("__FIT_LEAST__", FIT_LEAST)
              .replace("__FIT_WANT__", FIT_WANT)
              .replace("__FOLD__", FOLD).replace("__FOLD_ROOM__", FOLD_ROOM)
              .replace("__FOLD_FLOOR__", FOLD_FLOOR).replace("__FOLDED__", FOLDED_ATTR)
              .replace("__FADE_VAR__", FADE_VAR)
              .replace("__GO__", as_json_for_script({k: list(v) for k, v in GO_TARGETS.items()}))
              .replace("__DESCRIBED_BY__", DESCRIBED_BY_JS)
              .replace("__TOASTS__", TOASTS_ATTR).replace("__TOAST_TOP__", TOAST_TOP_VAR)
              .replace("__TOAST_BOTTOM__", TOAST_BOTTOM_VAR)
              + "</script>" + PICKS_HEAD + SELECT_EXPANDED_HEAD)


__all__ = [
    "BRAND",
    "AREA_WORDS",
    "CLINICAL",
    "COMPACT_NAV",
    "COMPACT_NAV_LABEL",
    "DATASETS",
    "DEFAULT_RESEARCH_PAGE",
    "FINETUNE",
    "GO_TARGETS",
    "KEPT_PAGE",
    "LABELS",
    "LOCATION_WRITES",
    "MODELS",
    "OPEN_PAGE_CONCURRENCY",
    "PICKS_HEAD",
    "PageContext",
    "RESEARCH",
    "RESEARCH_PAGES",
    "RESEARCH_TABLIST_LABEL",
    "SELECT_EXPANDED_HEAD",
    "SETTINGS",
    "SHELL_HEAD",
    "STAGES",
    "STAGE_WORD",
    "TAB_GROUPS",
    "TAB_GROUP_CSS",
    "TEST",
    "TITLES",
    "TRAINING",
    "UNREAD_CHOICE",
    "build_shell",
    "help_texts",
    "no_hidden_progress_targets",
    "page_elem_id",
    "picked",
    "progress_on",
    "running_line",
    "standalone_context",
    "tab_elem_id",
    "unread_choice",
]
