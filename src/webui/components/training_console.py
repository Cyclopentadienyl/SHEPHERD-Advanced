"""
Research › Prepare › Training (M5-2, UI-C)
==========================================
`docs/working/PLAN_TEST_RESULTS.md` §6, "M5's boundaries" (Training: the run
bar, the parameters for the next run, Continue, the run view and its charts).
Built by `create_training_tab` under the page contract (`src/webui/shell.py`).

Module: src/webui/components/training_console.py
Absolute Path: /home/user/SHEPHERD-Advanced/src/webui/components/training_console.py

**The run bar** (full width, never scrolls; L8 §2, the owner's C and
SW-LK5 of 2026-11-24) is two groups, each two rows deep. What you set over
what it is: the Dataset select over the server's workspace list
(`workspaces.read_workspaces`, the shared option label
`renderers.workspace_choices`) and the run name, then the facts slot under
Dataset (`chip_html`): the chosen dataset's identity
(`renderers.dataset_identity_html`) with a "Details ›" popover (the full
fingerprint with Copy, what the manifest binds, the split, the sources, the
path relative to the workspace root, "All datasets ›"), or, with none
chosen, the one dataset-level cause in the shared notice's form (no
workspaces folder, the GPU lock's notice merged into its Details; none
listed; none chosen), which names Start and Continue… and is said nowhere
else on the screen. What you do over what is happening: Start, Continue…
and Stop, each labelled by the one gated-button rule (`chips.gated`: no lock
while the operator may use it; disabled, with the lock, while a read-only
request is refused), with a phrase beside them only for a cause of their
own (R-WHY: D8's, the GPU chip's, with "Open Test ›" for a test run), then
the job's state under them (idle, starting, running with its epoch, then
its batch and time as the pill's details, stopping, completed, stopped,
failed in red; never green for a failed or stopped run). While a training
job runs the select is disabled and shows that job's dataset ("in use by the
running job"). The bar takes one line while the facts are the identity, no
phrase is drawn and the line holds it (the shared fit, R-38). Stop asks
first, in the code's words ("Stop training" / "Keep training"). A failed run's error banner spans the page: under its headline the
last error line the run printed, beside it where the run's log is (only when it
has one), then its output tail.

**Start sends the full dataset fingerprint it showed** (the session's
``gr.State``, never the client's); the job runner reads the manifest again and
refuses a different one before anything is written or started
(`TrainingManager.start_training`'s ``expected_dataset_fingerprint``, the one
start path the API route uses too).

**Parameters "for the next base run"** (ops-wiring round, decisions S1, S2,
S3, S5): what a new base takes (`run_plan.new_run_settings("base")`, in the
presentation order `BASE_FIELDS`), each field the one of its setting
(`setting_field`) and starting at the value the run takes without it (the
one fill, `run_plan.new_run_values`: the recipe's, else this build's
default). Epochs, Learning rate, Batch size, Seed, Split seed and Device are
shown; the rest are under "More training settings", where a setting a rule
across settings reads only under its guard shows only while it applies
(warmup with the cosine scheduler, the minimum ratio with a scheduler, the
dtype with mixed precision on: `training_fields.not_read_by_rules`). Beside
it, "Model": the architecture, a fact read from the encoder declarations (a
choice once two or more are declared), and the reference base spec's input,
encoder and LP head fields generated from their dataclasses
(`spec_form_fields`: numbers and switches to edit, texts as facts). Each
field's help is behind the shared ⓘ (`FIELD_HELP`: its field spec's
description, the value the run takes without it and its source); a format,
a unit or "off" is said under the field (`FIELD_FORMATS`). **Explicit is what
the operator touched** (decision S2): each field's input, every edit of the
operator's and a field emptied among them (`record_touches`), records it in
the form's record, held in the browser and carried by Start's own request
(`touched_record`; a click waits until each edit made before it is there,
`TOUCH_HEAD`), Reset to reference clears it, and the line under the form
says what is set ("Set by you: Epochs 5 (reference 200)", the first few
named and every one under its Details).
Start sends ``learning_stage="base"``, the settings touched that the run
reads, whatever their value, and the model spec whole when a field of it was
touched (`base_start_settings`); each value is checked first by its field
spec, the settings by the rules across settings the start applies, the spec
by its own validation and the hop list against the encoder it builds, a
problem named by its label. A base's task models are trained on
Research › Fine-tune (`src/webui/components/finetune_page.py`).

**Continue…** opens a drawer over the parameters column, "Continue or branch
a run", in numbered steps (the skill's §4): its operation, **Continue**
(resume a paused run or extend a finished one, every setting its own) or
**Branch** (a new run from the checkpoint's weights with a new optimizer;
ops-wiring round, decisions B1-B4); 1. Run and 2. Checkpoint, the parent
list being the run bar's workspace's model records only (bases and task
models; a file without a model spec is never continued or branched from the
dashboard, decision 1), from `server_lists.list_checkpoints` (an operator
control since it opens every checkpoint) in the shared Run → Checkpoint
selects (`model_list`'s, as Fine-tune's parent: short options whose values
are the listing's keys), or a typed path that locates one of them (behind
the link beside the list's note, `SOURCE_LINKS`); the chosen checkpoint's
details (its kind by `renderers.model_kind_text`, a frozen-backbone child
named so) and, in one line under them, the parent's recorded dataset
fingerprint against the workspace's current one; 3. Check, the drawer's
Device then Check checkpoint beside its prompt (`CHECK_PROMPTS`: optional to
continue, since the start checks first; to branch, the way to the settings
it may change), which shows what the operation does (the shared
run plan, through the job runner's one preview of each,
`preview_continuation` or `preview_branch`); 4. Start in the drawer's
footer, Continue Training or Start branch beside the start's reason, which
says what the check refused and what to do (`continue_refusal`; the
skill's §9). While the drawer is open the run bar draws none of its
actions and says no reason, and the drawer's one closer is Close in its
header (R-49). Extending a parent whose rate ended
at 0 asks its Extra-epoch rate (the preview's `zero_rate_groups`), sent as
`extend_lr`. **A branch's fields are the settings its parent's stage and
task may change** (the preview's `changeable`), each the one field of its
setting (`setting_field`), shown after a check at the parent's value; only
the fields the operator edits are sent (`branch_sent`, decision S2), none a
same-settings branch ("no setting changed: a new run from these weights
with a new optimizer", decision B1), and the start is the job runner's one
(`start_training` with `branch_from`). A listed parent is resolved by the
server from its list again (never a client path) and its bytes compared
with the digest listed; a Refresh that lists another file under the chosen
option shows it and clears the check (`_on_refreshed`), so the start sends
the digest the details show and the preview read, and the runner and the
training process still decide at start.

**The run view** (three rows: its header, the charts, the resources line)
shows the run chosen in its **Viewing** select: the run bar's workspace's
runs, latest first, each named by the one rule of a run's option
(`model_list.run_options`: short, name first) and valued by the run
resolver's full id (`resolve_run`). A choice holds while the run bar shows
the workspace it was made for and no job has started since (`_chosen_run`:
another workspace shown in between does not end it, and back on its own it
is shown again); without one, the run the job runner started last (a
Fine-tune child included), or, before any since the server started, the
workspace's latest run (`viewed_run`). **The training job and
the run viewed are kept apart**: the run bar, its status pill, its phrase,
its actions and a failed job's banner are always the job's; only the
header, the chart token and Export CSV follow the run viewed, and the header
says how it stands to the job (the running job, the last job, a past run
while another runs, the latest run: `view_relation`). Beside it the header
says which dataset fingerprint the run used (from its checkpoint: operators
only; a read-only request sees "not shown"), the run's state in a few words
(operators: where it can be continued from; the job's state only of the
job's own run) and its Details; then the shared chart component
(`src/webui/components/charts.py`: Loss, the Trainer's validation figure and
its companions, chosen by the keys the run's log holds (a base's LP
accuracy, ROC-AUC and AP; a task model's pooled MRR and pooled top-k; titles
that say no figure is charted for a log that holds neither), and the
learning rate on a log axis, one figure sharing the epoch axis, 2 × 2 in
the wide layout and, in the narrow one, from about 1000 px of its own width
(`charts.TWO_COLUMNS_FROM`); the data from the run's metrics log through the
component's server functions), each plot at least `PLOT_MIN_HEIGHT` px, the
plots' body scrolling under the toolbar's own row when they do not fit. An
empty region says what will appear and the next step (`NO_RUN_YET`, or who
takes it to a read-only request, `NO_RUN_YET_READ_ONLY`; `WAITING_FOR_EPOCH`,
`NO_EPOCH_LOGGED`, …), and an empty chart its own line in place of its plot
(`WAITING_FOR_VALIDATION` while the job's run logs, `NO_VALIDATION_LOGGED`
once a run ended without one).

**Per browser session, no module state:** the selection, the run viewed's
choice, the drawer, the last values sent and the banners a session dismissed
are ``gr.State``. The page is
refreshed when it is shown (``ctx.on_page_open``) and by the shell's timers
(outside ``gr.Tabs``: ``ctx.timer_fast`` for the run bar and the run view,
``ctx.timer_slow`` for the resources line), both ``queue=False``, doing no work
while another page is shown (``ctx.location``).
**The run bar and the run view are one projection of the session's
selection, written only by a queued render** (`render`, the pieces of
`VIEW_KEYS`: the run bar's workspace, ``ws`` and ``ctx.training_workspace``;
the select's value, the chip, the status pill, a failed job's banner, the
run viewed's header, its Viewing select and its chart token, Start,
Continue…, Stop and their reason, the drawer's line): every listener that
writes them, the selection they are drawn from (``ws``, ``mode``, the run
viewed's choice, the banners dismissed) or the Continue drawer's list,
choice and check drawn from it, is in one queued group of one
(``ctx.training_workspace_writes``),
first asked first run, each from what the one before it wrote: the page open,
then its render; the select; the Viewing select's choice (``viewing``, which
only it writes), then its render; Datasets' "Use for training ›" and the
change of ``ctx.training_workspace`` it makes; the render after every action,
and the render the fast poll hands a change over to. So a workspace or a run
chosen while a render waits is applied after it, and no piece drawn from an
older selection, or an older read of the job, is applied after one drawn from
a newer (B46-races: the pill, a dismissed banner, the drawer's list or check
of the workspace before each had a writer outside the group). **The fast
poll writes no piece**, only the header's chips and a hand-off: it renders
the page as it is now and compares it with
what the session was last sent; when a piece differs (new epochs, a job that
started or ended, the GPU slot, a running job's workspace to follow), it gives
a hidden component a new value (`CHANGED_ID`), whose ``.change`` runs the
queued render, which reads the session's selection and the job again at its
own turn and sends what changed (everything again every `FULL_SEND_TICKS`
hand-offs). It writes no cache: what the session was sent, and the reads a
render keeps, have the renders as their one writer (the poll keeps its own
record, its reads throttled by time, `POLL_READS`, and the GPU slot it saw,
in a State only it writes).

**D8:** Start, Continue…, Continue Training and Start branch, Check
checkpoint, the parent list and Stop (its confirmation reads the run's
checkpoint) call the Gradio helper
first, on their own request, then the shared service in process; each is
followed by the chips' read. A read-only request sees every action disabled
with D8's reason as text, and no checkpoint path, snapshot or recorded
fingerprint. The metrics log and the workspaces' JSON records are not
operator-only. Stop's question also names the Fine-tune children queued after
the running one (`stop_question`); the Fine-tune page's Stop runs the same
stop logic (`ask_stop`, `confirm_stop`) behind its own D8-checked handlers.

Architecture Note:
    The training service is the job runner (`src.api.services.training_manager`,
    allowed: webui -> api); nothing here imports `src.training`.

Version: 2.0.0
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import (Any, Callable, Collection, Dict, List, Mapping, Optional, Sequence, Tuple,
                    get_args)

import gradio as gr

from src.api.services.training_manager import (is_unexpected_output_line, start_from_one_reading,
                                               training_manager)
from src.config.recipe import FINETUNE_TASKS, branch_settings, reference_settings
from src.config.server_settings import WORKSPACES_ROOT_NOTICE
from src.config.runtime_presets import load_runtime_settings
from src.config.training_fields import (CROSS_FIELD_RULES, bound_words, by_name,
                                        cross_field_problems, names as field_names,
                                        not_read_by_rules, value_problem)
from src.evaluation.caveats import TASK_NAMES
from src.models.bundle.spec import (ENCODER_DECLARATIONS, REFERENCE_SOURCES, SpecError,
                                    declared_fields, hops_problem, reference_spec)
from src.utils.run_plan import new_run_hops, new_run_values
from src.utils.gpu_lock import lock_state
from src.webui.components import charts, display, notify
from src.webui.components import renderers as r
from src.webui.components.chips import busy_words, chips_on_change, gated, gpu_chip_from
from src.webui.components.help import HIT_TARGET, REF_PREFIX
from src.webui.components.workspaces import (
    listing_notice,
    lock_notice,
    manifest_facts,
    read_workspaces,
    redact,
    shown_path,
    workspaces_root,
)
from src.webui.operator_access import operator_access, refusal_html
from src.webui.style import FIT, FIT_WIDE, NARROW_ATTR, SIDE, SIDE_SHORT, STACK

logger = logging.getLogger(__name__)

#: This page's id in the shell (`src.webui.shell.TRAINING`, which a test
#: checks it equals). Not imported from the shell at the top:
#: ``src/webui/components/__init__.py`` imports this module while the shell
#: is still importing its own components, so the shell is imported where it
#: is used (`_shell`).
TRAINING = "training"


def _shell():
    from src.webui import shell

    return shell


def _model_list():
    """The shared model list (`src.webui.components.model_list`: the Run →
    Checkpoint selects' options), imported where it is used, as the shell is
    (`_shell`): it imports the shell."""
    from src.webui.components import model_list

    return model_list


def plain_html(value: Any = "", **kwargs: Any) -> Any:
    """The shell's ``plain_html`` (no prose CSS, no default click script)."""
    return _shell().plain_html(value, **kwargs)


TRAINING_CONFIG_FILE = Path(".shepherd_training_config.json")
DISPLAY_PREFIX = "SHEPHERD-Advanced/"

#: Every this many renders the fast poll hands over, the run bar and the run
#: view are sent whole, whatever the session's record of what it was last sent
#: says (each other one sends what changed; the render after an action, whole).
FULL_SEND_TICKS = 8
#: The GPU lock is read at most this often per session (seconds).
LOCK_READ_SECONDS = 5.0
#: The run bar's workspace's runs are listed again at most this often per
#: session (seconds), for the run view's Viewing select and the run it follows.
LATEST_READ_SECONDS = 10.0
#: Lines of a failed run's output the banner shows.
BANNER_TAIL_LINES = 12
#: The dataset chip's "Details ›" popover is this wide (px, at most the window
#: less 48): "What the manifest binds" lays four columns of 12-hex digests and
#: their labels in it (M5-3: at 460 the second column's digests ended 2 px
#: past the card's inner edge).
DETAILS_POPOVER_WIDTH = 480
#: The dataset chip's stacking level: above the parameter fields' labels
#: (Gradio's 40), which its Details popover opens over in a narrow window
#: (M5-3: at 1280 x 720 "Learning Rate" and "Batch Size" were drawn on it).
CHIP_Z_INDEX = 60


def _save_training_config(data_dir: str, request: gr.Request) -> str:
    """Save training path config: an operator control (D8), checked on this
    event's own request before anything is written.

    **Unused since M5-2**: its only caller, the Data Paths section's Save Path,
    is gone (the workspace is the run bar's select). Kept, gated, for the
    owner's question "Save as the default dataset", which is not built."""
    access = operator_access(request)
    if not access.allowed:
        return access.refusal
    stripped = data_dir.strip()
    if stripped.startswith(DISPLAY_PREFIX):
        stripped = stripped[len(DISPLAY_PREFIX):]
    try:
        with open(TRAINING_CONFIG_FILE, "w") as f:
            json.dump({"data_dir": stripped}, f, indent=2)
        return "Training path config saved."
    except Exception:  # noqa: BLE001 - the WebUI skill's §9b: its text (a path) to the log
        logger.exception("The training path config could not be saved")
        return "Not saved: the file could not be written. The error is in the service log."


# =============================================================================
# A new run's settings in a form (decisions S1, S2, S3, S5)
# =============================================================================
#: **The base form's settings, in its order** (presentation only): what a new
#: base takes (`run_plan.new_run_settings("base")`) but its model spec, whose
#: fields the Model accordion offers (`spec_form_fields`); a test holds the two
#: equal. The first `BASE_SHOWN`, with Device, are the common settings, always
#: shown; the rest are under "More training settings", each shown only while
#: the run would read it (`training_fields.not_read_by_rules`).
BASE_FIELDS: Tuple[str, ...] = (
    "num_epochs", "learning_rate", "batch_size", "seed", "split_seed",
    "num_neighbors", "scheduler_type", "warmup_steps", "min_lr_ratio", "weight_decay",
    "max_grad_norm", "gradient_accumulation_steps", "use_amp", "amp_dtype",
    "early_stopping_patience", "eval_every_n_epochs", "save_top_k")
BASE_SHOWN = 5


def _rule_bound_words(name: str) -> str:
    """The bound a rule across settings adds to the setting `name`'s own,
    in words, read from the rules themselves (`CROSS_FIELD_RULES`'
    ``min_exclusive``, its guard's values by their words): "more than 0 with
    onecycle"; empty for none. Several rules are one sentence each."""
    return ". ".join(
        f"more than {rule.threshold:g} with " + " or ".join(
            r.setting_words(guard, value) for guard, allowed in (rule.when or {}).items()
            for value in allowed)
        for rule in CROSS_FIELD_RULES if rule.kind == "min_exclusive" and rule.subject == name)


#: A field's format, unit or "off", said under it as visible text (``info=``;
#: the WebUI skill's §7: never only in a bubble), by its setting or its model
#: spec field's dotted path. A field not named here takes a plain number, a
#: switch or one of its choices. A bound is read from its root (the field
#: spec's, `bound_words`, and a rule's, `_rule_bound_words`); the warmup words
#: are the Trainer's (`Trainer._create_scheduler`: a number capped at half the
#: steps, 0 the warmup ratio of a tenth), which a test holds to a real Trainer.
FIELD_FORMATS: Dict[str, str] = {
    "num_neighbors": "Whole numbers separated by commas, one per encoder layer. -1 takes all.",
    "warmup_steps": "Optimizer steps, at most half the run's. 0 takes a tenth of them.",
    "min_lr_ratio": " ".join(f"{part[:1].upper()}{part[1:]}." for part in filter(None, (
        f"A fraction of the peak rate, {bound_words(by_name('min_lr_ratio').valid)}",
        _rule_bound_words("min_lr_ratio")))),
    "gradient_accumulation_steps": "Batches per optimizer step.",
    "eval_every_n_epochs": "Epochs between the Trainer's validations.",
    "early_stopping_patience": 'Epochs, or "off": no early stopping.',
    "encoder.relation_edge_dim": 'A whole number, or "off": edges carry no relation.',
}

#: What a setting's help closes with (`setting_help`): a tunable value's
#: reference is the source's provisional default (`src.config.recipe`), so
#: says that; a setting whose values are a study's arms, not a tuned value,
#: says what each arm is instead.
_SETTING_CLOSINGS = {
    "frozen_parts": "not a tuned value.\n- Trained: the source's full fine-tune\n"
                    "- Frozen: the frozen-backbone control",
}
_PROVISIONAL = "a provisional default from the source, not tuned on this data."


def setting_help(name: str, references: Mapping[str, Any], sources: Mapping[str, str]
                 ) -> Tuple[str, str]:
    """A setting's help, ``(title, text)``, in the bubble's grammar
    (`help.help_lines`; the UI sweep's text budget): its label; the lead,
    what it is (its field spec's description,
    `training_fields.FieldSpec.description`, the one text of it, API wording
    kept as it is); then one term row, the value a run takes when the
    operator sets none: "Reference: <value>, <what it is>" (the reference's,
    `_SETTING_CLOSINGS`, else a provisional default from the source), or
    "Default: <value>, set by this build. The reference recipe sets none."
    where the recipe sets none (`sources` names no source for it); then, for
    a reference, the trailing "Ref:" line, its source (a repository file and
    its lines). Fine-tune's settings take the same shape (its ``ft_`` help)."""
    lead = by_name(name).description
    shown = r.setting_words(name, references[name])
    if name not in sources:
        return (r.SETTING_LABELS[name],
                f"{lead}\n\nDefault: {shown}, set by this build. The reference recipe sets none.")
    return (r.SETTING_LABELS[name],
            f"{lead}\n\n"
            f"Reference: {shown}, {_SETTING_CLOSINGS.get(name, _PROVISIONAL)}\n"
            f"{REF_PREFIX} {sources[name]}")


def form_value(value: Any) -> Any:
    """A value as its field holds it, the text `parse_value` reads back: a
    list as its numbers separated by commas ("15, 10, 5", a ``-1`` as typed),
    and an optional number's None as "off" (`value_field`)."""
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)
    return r.OFF.lower() if value is None else value


def text_field(kind: str, value: Any) -> bool:
    """Whether the field of a value of `kind` built at `value` is a text box
    (`value_field`): a list of whole numbers, and an optional number whose
    value is None there; every other number is a number box, which takes a
    number or None, never text."""
    return kind == "list[int]" or (value is None and kind in ("int", "float"))


#: The width role of a number field (R-WIDTH: `style.py`'s ``--shep-w-num``), of a
#: name (``--shep-w-name``: the run's name) and of a path (grows with its row from
#: ``--shep-w-grow-min``: a typed checkpoint path).
NUMBER_ROLE = "shep-w-num"
NAME_ROLE = "shep-w-name"
PATH_ROLE = "shep-w-path"
#: **A grid of number fields** (the parameters' common settings, each a number by its
#: role): the shared grid of fields (``shep-field-grid``, `style.py`) with its column floor
#: (``--shep-field-min``) a number field's, its box (`NUMBER_ROLE`'s width) or its label line
#: with its ⓘ, whichever is wider (`PAGE_CSS`). So the fields share lines wherever the panel has
#: the room (240 px columns left one per line at the display floor: the owner's D4 and D12),
#: never one narrower than a label line (R-ALIGN: Learning rate's ⓘ under its label).
NUMBER_GRID = "shep-train-grid-num"


def value_field(kind: str, label: str, value: Any, *, elem_id: str,
                choices: Optional[Sequence[Tuple[str, Any]]] = None,
                info: Optional[str] = None, visible: bool = True) -> Any:
    """**The one field of a value**, by its kind (a field spec's, or a model
    spec field's declared type): a list of whole numbers as text, a switch, a
    few `choices` as a radio (``(words, value)``: each shown by its words and
    sent as the value), else a number box (whole numbers for an integer,
    which `value_problem` and the spec's type rule refuse as a float). **An
    optional number whose value is None** (early stopping's patience, the
    encoder's relation edge dimension) is a text box reading "off", a state
    the browser keeps: a number box shows None as 0 once mounted and sends 0
    after any edit. `info` is its format, unit or "off", said under it
    (`FIELD_FORMATS`); what it is stays behind its ⓘ. **Its width by its
    role** (R-WIDTH, the owner's D12): a number, a switch's or a few choices'
    excepted, takes the short number's width (``shep-w-num``) from its kind,
    never from a page; white space beside it is fine."""
    common = {"label": label, "elem_id": elem_id, "info": info, "visible": visible}
    if kind in ("int", "float") and not choices:
        common["elem_classes"] = [NUMBER_ROLE]
    if text_field(kind, value):
        return gr.Textbox(value=form_value(value), max_lines=1, **common)
    if kind == "bool":
        return gr.Checkbox(value=bool(value), **common)
    if choices:
        return gr.Radio(choices=list(choices), value=value, **common)
    return gr.Number(value=value, precision=0 if kind == "int" else None, **common)


def setting_field(name: str, value: Any, *, elem_id: str, visible: bool = True) -> Any:
    """**The one field of a learning setting** (the base form's and the
    Fine-tune page's), by its field spec (`value_field`): its kind, and its
    closed values shown by their words (`setting_words`) and sent as the
    spec's. Labelled by `r.SETTING_LABELS`, its format under it
    (`FIELD_FORMATS`), its help behind the ⓘ (`setting_help`)."""
    spec = by_name(name)
    choices = ([(r.setting_words(name, choice), choice) for choice in spec.choices]
               if spec.choices else None)
    return value_field(spec.kind, r.SETTING_LABELS[name], value, elem_id=elem_id,
                       choices=choices, info=FIELD_FORMATS.get(name), visible=visible)


def parse_value(kind: str, value: Any, *, optional: bool = False) -> Tuple[Any, Optional[str]]:
    """A field's value as its kind takes it (`value_field`): a list's text as
    whole numbers; a number's text (an `optional` number's field is a text
    box), "off" or empty as None, else the number it says; a whole float of an
    integer field (a number box's value) as an int; an int of a float field
    as a float. ``(value, why not)``, why not in the words that follow the
    field's name, "or "off"" only where None is taken."""
    if kind == "list[int]":
        try:
            return [int(part) for part in str(value or "").split(",") if part.strip()], None
        except ValueError:
            return None, "must be whole numbers separated by commas, such as 15, 10, 5."
    if kind in ("int", "float") and isinstance(value, str):
        text = value.strip()
        if text.lower() in ("", r.OFF.lower()):
            return None, None
        try:
            return (int(text) if kind == "int" else float(text)), None
        except ValueError:
            off = f' or "{r.OFF.lower()}"' if optional else ""
            return None, (f"must be a whole number{off}." if kind == "int"
                          else f"must be a number{off}.")
    if kind == "int" and isinstance(value, float) and value.is_integer():
        return int(value), None
    if kind == "float" and isinstance(value, int) and not isinstance(value, bool):
        return float(value), None
    return value, None


def _named(name: str, problem: str, label: str) -> str:
    """A problem whose sentence starts with `name` (a check's words), named
    by `label` instead; any other led by the label."""
    return label + problem[len(name):] if problem.startswith(name) else f"{label}: {problem}"


#: A sentence or clause of a check that names a setting first by its record
#: name: at the text's start, after another sentence's end (a check's
#: sentences are joined by one space), or after a colon that leads a clause
#: ("… does not fit its base's encoder: num_neighbors needs 2 numbers …"):
#: "min_lr_ratio must be more than 0 when …".
_LEADING_SETTING = re.compile(
    r"(?:^|(?<=\. )|(?<=: ))(" + "|".join(sorted(map(re.escape, r.SETTING_LABELS), key=len,
                                                 reverse=True)) + r")(?= )")


def labelled_problem(problem: Any) -> str:
    """**A check's sentences, each that names a setting first led by the
    setting's label instead** (`r.SETTING_LABELS`, as `_named` names a
    value's problem: "Final learning-rate ratio must be more than 0 when …"),
    as the form names its field; any other as it is. The base form's rules
    across settings and a Branch check's refusal of the settings it sends
    (the job runner's ``invalid_settings``, its sentences joined) are said by
    it, so one rule reads alike on the page (the B1c review). Plain text: the
    caller escapes it."""
    return _LEADING_SETTING.sub(lambda match: r.SETTING_LABELS[match.group(1)],
                                str(problem or ""))


def setting_problem(name: str, value: Any) -> Tuple[Any, Optional[str]]:
    """A field's value parsed (`parse_value`) and checked by its field spec
    (`value_problem`, the one check the start makes again): ``(value,
    problem)``, the problem named by the field's label (`r.SETTING_LABELS`).
    Empty is taken only where the field says what a null means
    (`FieldSpec.null_means`: early stopping's patience, off); an emptied task
    loss weight or sample size is refused ("Task loss weight must be set."),
    never read as its reference (OPS-R2)."""
    label = r.SETTING_LABELS[name]
    spec = by_name(name)
    parsed, why = parse_value(spec.kind, value, optional=bool(spec.null_means))
    if why:
        return None, f"{label} {why}"
    problem = value_problem(name, parsed)
    return parsed, (_named(name, problem, label) if problem else None)


def touched_keys(touched: Any) -> frozenset:
    """**A form's record of the fields the operator touched, as a request
    carries it** (decision S2: explicit is what the operator touched): its
    keys, each a setting or a model spec field's path. The record is the
    browser's (`touched_record`), so it is read as data: a list's strings;
    anything else is no key."""
    if not isinstance(touched, (list, tuple)):
        return frozenset()
    return frozenset(key for key in touched if isinstance(key, str))


#: **A field's input adds its key to its form's record, in the browser**
#: (`record_touches`; ``{key}`` is the key as a JSON string): the record's
#: keys and the key, each once, in order. Returned in a list, the listener's
#: one output (Gradio reads a returned array as the outputs).
TOUCH_JS = ("(touched) => [[...new Set([...(Array.isArray(touched) ? touched : []), {key}])]"
            ".sort()]")


#: **Keys leave a form's record, in the browser** (`record_drops`; ``{keys}``
#: is the keys as a JSON list): the record's keys but those, in order.
#: Returned in a list, the listener's one output, as `TOUCH_JS`.
DROP_JS = ("(touched) => [(Array.isArray(touched) ? touched : [])"
           ".filter((key) => !{keys}.includes(key))]")


def touched_without(touched: Any, keys: Collection[str]) -> List[str]:
    """A form's record (`touched_keys`) without `keys`: the record a
    listener leaves that drops them (`DROP_JS`), which a line said in the
    same event is said from."""
    return sorted(touched_keys(touched) - set(keys))


def touched_record(elem_id: str) -> Any:
    """**A form's record of the fields the operator touched** (decision S2),
    held in the browser: a hidden JSON list, empty at first and again after
    Reset, that each field's input adds its key to there (`record_touches`:
    every edit of the operator's, a field emptied included), with no request
    of its own, and that Start's own request carries beside the fields'
    values. A click the operator makes waits until every edit made before it
    has reached the record (`TOUCH_HEAD`: held, then replayed; never sent
    with the record as it was), so Start's request carries each of them.
    What Start sends is therefore read from the click's own payload alone,
    never from a state another request writes on the server (the base form's,
    the Fine-tune page's and the Continue drawer's Branch fields')."""
    return gr.JSON(value=[], visible=False, elem_id=elem_id)


#: The class `record_touches` gives each field whose touches it records: the
#: page's touch script (`TOUCH_HEAD`) acts on these fields alone.
TOUCH_CLASS = "shep-touch"


def touch_mark(record: Any, key: str) -> str:
    """**The class naming the record and the key a field's edits go to**
    (`record_touches`, beside `TOUCH_CLASS`):
    ``shep-touch:<the record's element id>:<key>``. The page's touch script
    (`TOUCH_HEAD`) counts the field's edits under it and the field's
    acknowledgement (`LANDED_JS`) names it, so each edit is waited for by its
    own record and key."""
    return f"{TOUCH_CLASS}:{record.elem_id}:{key}"


#: **How long the page holds an operator's click with no progress**
#: (`TOUCH_HEAD`), in animation frames run while a click is held (about 2 s
#: at 60 frames a second): the bound of a defect (an acknowledgement that
#: never comes), never the guarantee, which is the acknowledgement. Counted
#: again from each acknowledgement, so a slow page reaches it only when none
#: comes, and in frames, which a stalled page does not run, so a stall never
#: uses it up before the edit's ticks can run.
TOUCH_HOLD_FRAMES = 120

#: **What the page says when a click was not sent** (`TOUCH_HEAD`, under the
#: field; ``{field}`` is the field's title): an acknowledgement never came,
#: which only a defect explains, and the page holds every click until it is
#: loaded again.
TOUCH_LOST_WORDS = "Not sent: the edit of {field} did not reach the form. Reload the page."

#: **A field's input has reached its form's record** (`record_touches`;
#: ``{mark}`` is the field's `touch_mark` as a JSON string): the js-only
#: listener chained after the touch listener. Gradio 6.30 runs a listener's
#: js, then writes its outputs, then dispatches what is chained after it, so
#: the record holds the key when this runs; it counts one of the field's
#: edits off in the page's touch script (`TOUCH_HEAD`).
LANDED_JS = "() => { if (window.ShepTouch) { window.ShepTouch.landed({mark}); } }"

#: **An operator's every edit of a recorded field reaches its record, before
#: any click of theirs made after it goes out** (`record_touches`; in the
#: dashboard's head, `app.dashboard_head`). For the fields of `TOUCH_CLASS`:
#:
#: - **Every edit is the field's input.** Gradio 6.30's text box dispatches
#:   ``.input`` from a keypress alone: its Textbox calls its input handler
#:   from its keypress listener, and its listeners of the DOM's input event
#:   only take the box's value (its value binding) and size a box of several
#:   lines. An edit that comes with no keypress (select all, then Backspace or
#:   Delete; a cut; a paste; a drop; an input method's text) therefore fired
#:   ``.change`` alone, which a page's own write fires too, so a text field
#:   the operator emptied was never recorded and Start sent the reference in
#:   its place (OPS-R1, the external review of 46a5c2b). This script gives
#:   such an edit (a trusted input event) of a text box the keypress the box
#:   reads its input from (key "Unidentified": never Enter, so never a
#:   submit), in the input event's bubbling phase, after the box's value
#:   binding has taken the edit's value; an edit whose own key's keypress
#:   reached the box already has its input. The number box, the checkbox and
#:   the radio dispatch ``.input`` from each input event of theirs; the
#:   checkbox also takes Enter as a toggle in a keydown listener of its own,
#:   which writes the value and fires no input event, so a switch toggled
#:   with Enter was never recorded either: on a recorded checkbox the script
#:   stops that Enter and clicks the box instead, the toggle the browser
#:   makes for Space, whose input event is the field's ``.input``.
#: - **A click waits for the edits made before it** (the narrow re-review of
#:   214b523, OPS-R1's residual). A field's input reaches the record after
#:   the edit (a text box's two of its ticks after it, a radio's one, each
#:   tick the first of an animation frame and a zero timeout; a number box's
#:   and a checkbox's within the edit's own event), and Gradio reads an
#:   event's inputs when it dispatches the event, so a click on Start between
#:   the two carried the record as it was and the run took the reference for
#:   a field the operator had just set. The script counts, by each field's
#:   mark (`touch_mark`), the causes of the field's input: a keypress reaching
#:   a text box (the operator's or the one given above), an input event
#:   reaching a number box, a checkbox or a radio. Each cause is one input of
#:   the field, and the input's acknowledgement (`LANDED_JS`), which comes
#:   once the record holds the key, counts it off; the touch listener is the
#:   field's one input listener and the rest is chained after it
#:   (`record_touches`), so no input is run again without an edit, and no
#:   acknowledgement comes without a cause. While anything is counted,
#:   or a click is already held, the operator's click (a trusted one: the
#:   mouse's, or Enter or Space on a button, Space on a checkbox or a radio)
#:   and Enter on a checkbox (which Gradio's checkboxes take as a toggle: the
#:   Fine-tune tasks) are held: stopped before any listener sees them, their
#:   default prevented. Once nothing is counted they are replayed on the same
#:   element, in their order, each as one untrusted event of the same kind,
#:   position, buttons and keys, which this script lets through; a replay
#:   that makes an edit (a click on a checkbox) is waited for in turn. They
#:   are replayed in a task of their own after the last acknowledgement, so
#:   what the edit's dispatch still sends (its line) leaves first; that is a
#:   yield, not the guarantee, which is the acknowledgement. So
#:   Start, Check, Start branch, Reset to reference and a change of the
#:   Fine-tune tasks each go out after the edits made before them, and
#:   Reset's and the tasks' writes of the record come after the edits', in
#:   the operator's order. Every click is held, not a list of controls: any
#:   control's event may read or write a record, and the hold lasts until the
#:   edits' writes. A dropdown's option is chosen by a press, not a click, and
#:   is not held.
#: - **Bounded.** An acknowledgement that never comes is a defect: once
#:   `TOUCH_HOLD_FRAMES` animation frames have run with a click held and no
#:   acknowledgement, the held clicks are dropped, never sent with the record
#:   as it was. The page says so under each field still counted, as an alert
#:   in the error's mark and words (`TOUCH_LOST_WORDS`, the field named by
#:   its title, as the help script finds it), and the console names them.
#:   They stay counted, so a later click waits the same way, and is dropped
#:   the same way, until the page is loaded again.
#:
#: A page's write of a value (the first fill, Reset, a task change, a check's
#: or a Refresh's fills) fires no keypress and no input event, and a focus or
#: a Tab none: they count nothing and record nothing. ``ShepTouch.state()``
#: reads what is counted and held.
TOUCH_HEAD = "<script>" + r"""
(function () {
  if (window.ShepTouch) { return; }
  var FIELD = '.__CLASS__', MARK = '__CLASS__:', HOLD_FRAMES = __HOLD_FRAMES__;
  var LOST = __LOST__;
  // The element a key's own keypress reached, until that key's input or keyup.
  var keyed = null;
  // By field (its mark): the causes of its input not yet acknowledged.
  var counted = new Map();
  // The operator's clicks held, in their order; the animation frames run
  // since the last progress (the first click held, an acknowledgement, a
  // replay), and whether the next frame is asked for.
  var held = [], quiet = 0, framing = false;
  // By field (its mark): the line saying a click was not sent for it.
  var lost = new Map();
  function markOf(el) {
    var field = el && el.closest ? el.closest(FIELD) : null;
    if (!field) { return null; }
    for (var i = 0; i < field.classList.length; i++) {
      if (field.classList[i].indexOf(MARK) === 0) { return field.classList[i]; }
    }
    return null;
  }
  function textBox(el) {
    return !!el && (el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' && el.type === 'text'));
  }
  function checkbox(el) { return !!el && el.tagName === 'INPUT' && el.type === 'checkbox'; }
  function cause(el) {
    var mark = markOf(el);
    if (mark) { counted.set(mark, (counted.get(mark) || 0) + 1); }
  }
  function waiting() { return counted.size > 0 || held.length > 0; }
  function hold(e) {
    e.preventDefault();
    e.stopImmediatePropagation();
    if (!held.length) { quiet = 0; }
    held.push({target: e.target, event: e});
    watch();
  }
  function watch() {
    if (!framing && held.length) { framing = true; requestAnimationFrame(frame); }
  }
  function frame() {
    framing = false;
    if (!held.length) { return; }
    quiet += 1;
    if (quiet >= HOLD_FRAMES) { expire(); } else { watch(); }
  }
  function replay(h) {
    var e = h.event, init = {bubbles: true, cancelable: true, composed: true, view: window,
      detail: e.detail, ctrlKey: e.ctrlKey, shiftKey: e.shiftKey, altKey: e.altKey, metaKey: e.metaKey};
    if (e.type === 'keydown') {
      init.key = e.key; init.code = e.code; init.location = e.location; init.repeat = e.repeat;
      h.target.dispatchEvent(new KeyboardEvent('keydown', init));
      return;
    }
    ['screenX', 'screenY', 'clientX', 'clientY', 'button', 'buttons'].forEach(function (k) { init[k] = e[k]; });
    var Kind = MouseEvent;
    if (window.PointerEvent && e instanceof PointerEvent) {
      Kind = PointerEvent;
      init.pointerId = e.pointerId; init.pointerType = e.pointerType; init.isPrimary = e.isPrimary;
    }
    h.target.dispatchEvent(new Kind('click', init));
  }
  function release() {
    var sent = false;
    while (!counted.size && held.length) { replay(held.shift()); sent = true; }
    if (sent) { quiet = 0; }
  }
  // An acknowledgement never came (a defect): the held clicks are dropped, never sent, and said so.
  function expire() {
    if (!counted.size) { release(); return; }
    var marks = Array.from(counted.keys());
    console.error('SHEPHERD: ' + held.length + ' click(s) not sent: an edit of ' + marks.join(', ')
      + ' has not reached its record in ' + HOLD_FRAMES + ' animation frames.');
    held = [];
    quiet = 0;
    marks.forEach(tell);
  }
  function tell(mark) {
    var line = lost.get(mark);
    if (line && line.isConnected) { return; }
    var field = document.getElementsByClassName(mark)[0];
    var title = field && window.ShepHelp && window.ShepHelp.title ? window.ShepHelp.title(field) : null;
    var name = (title && title.textContent.trim()) || mark.slice(mark.lastIndexOf(':') + 1);
    line = document.createElement('div');
    line.className = 'shep-notice shep-notice-red shep-touch-lost';
    line.setAttribute('role', 'alert');
    var said = document.createElement('span'), shape = document.createElement('span');
    var words = document.createElement('span');
    said.className = 'shep-st shep-st-error';
    shape.className = 'shep-st-shape';
    shape.setAttribute('aria-hidden', 'true');
    shape.textContent = '\u2715';
    words.className = 'shep-st-w';
    words.textContent = LOST.replace('{field}', function () { return name; });
    var space = document.createElement('span');
    space.className = 'shep-st-sp';
    space.textContent = '\u00a0';
    said.appendChild(shape);
    said.appendChild(space);
    said.appendChild(words);
    line.appendChild(said);
    (field || document.body).appendChild(line);
    lost.set(mark, line);
  }
  function landed(mark) {
    var left = (counted.get(mark) || 0) - 1;
    if (left > 0) { counted.set(mark, left); } else { counted.delete(mark); }
    quiet = 0;
    if (!counted.size && held.length) { setTimeout(release, 0); }
  }
  window.addEventListener('keydown', function (e) {
    keyed = null;
    if (e.key !== 'Enter' || !checkbox(e.target)) { return; }
    if (e.isTrusted && waiting()) { hold(e); return; }
    // A recorded switch: Gradio's own Enter toggle fires no input event, so its click toggles it.
    if (markOf(e.target)) { e.preventDefault(); e.stopImmediatePropagation(); e.target.click(); }
  }, true);
  window.addEventListener('keyup', function () { keyed = null; }, true);
  window.addEventListener('keypress', function (e) {
    if (e.isTrusted) { keyed = e.target; }
    if (textBox(e.target)) { cause(e.target); }
  }, true);
  window.addEventListener('input', function (e) {
    var el = e.target;
    if (el && el.tagName === 'INPUT' && (el.type === 'number' || el.type === 'checkbox' || el.type === 'radio')) {
      cause(el);
    }
  }, true);
  window.addEventListener('click', function (e) { if (e.isTrusted && waiting()) { hold(e); } }, true);
  document.addEventListener('input', function (e) {
    var box = e.target, reached = keyed === box;
    keyed = null;
    if (!e.isTrusted || reached || !textBox(box) || !box.closest(FIELD)) { return; }
    box.dispatchEvent(new KeyboardEvent('keypress', {key: 'Unidentified'}));
  });
  window.ShepTouch = {
    landed: landed,
    state: function () { return {counted: Object.fromEntries(counted), held: held.length}; }
  };
})();
""".replace("__CLASS__", TOUCH_CLASS).replace("__HOLD_FRAMES__", str(TOUCH_HOLD_FRAMES)).replace(
    "__LOST__", json.dumps(TOUCH_LOST_WORDS)) + "</script>"

#: The field kinds whose every edit is one input of theirs (`TOUCH_HEAD`):
#: `value_field`'s text box, number box, checkbox and radio.
TOUCH_KINDS = (gr.Textbox, gr.Number, gr.Checkbox, gr.Radio)


def record_touches(field: Any, key: str, record: Any) -> Any:
    """**`field`'s every edit by the operator adds `key` to `record`**
    (`touched_record`), in the browser (`TOUCH_JS`), **before any click the
    operator makes after the edit goes out**: every edit does ("multiple"),
    and the acknowledgement chained after it (`LANDED_JS`) tells the page's
    touch script (`TOUCH_HEAD`) that it has, which holds the operator's
    clicks until each edit made before them has. The edit is the field's
    ``.input``, never ``.change``, which a page's own write fires too
    (decision S2): a typed value, the reference's own included, a number
    box's or a text box emptied, a cut, a paste. A text box's edit with no
    keypress reaches ``.input`` through the touch script too, which acts on
    the fields marked here (`TOUCH_CLASS`, and the record's and key's
    `touch_mark`). `field` is one of `TOUCH_KINDS` (a TypeError otherwise),
    the kinds whose every edit is one input. An emptied field is then sent as
    it is, empty, and meets its field spec's check (`sent_settings`).

    Returns the touch listener: **what else the field's edit does is chained
    after it** (``.then``: the line on what the operator set, a check gone
    stale), never wired as another input listener of `field`. Gradio 6.30
    dispatches what is chained after a listener once its outputs are written,
    so a listener chained here reads the record with `key`; and it runs a
    deferred listener ("always_last") again by dispatching that listener's
    trigger again: for a second input listener of `field`, every listener of
    the field's input, the touch listener with them, so `key` came back into
    the record with no edit, after a task switch or Reset made since had
    dropped it (the review of 9a6895f). Chained here, a deferred listener runs
    again alone. The base form, the Fine-tune page and the Continue drawer's
    Branch fields record by it."""
    if not isinstance(field, TOUCH_KINDS):
        raise TypeError(f"record_touches: {type(field).__name__} is not one of "
                        f"{[kind.__name__ for kind in TOUCH_KINDS]}")
    mark = touch_mark(record, key)
    field.elem_classes = [*(field.elem_classes or []), TOUCH_CLASS, mark]
    touch = field.input(None, inputs=[record], outputs=[record],
                        js=TOUCH_JS.replace("{key}", json.dumps(key)), queue=False,
                        trigger_mode="multiple", show_progress="hidden")
    touch.then(None, js=LANDED_JS.replace("{mark}", json.dumps(mark)), queue=False,
               show_progress="hidden")
    return touch


def record_drops(control: Any, keys: Collection[str], record: Any) -> Any:
    """`control`'s input (the operator's own change of what a form's fields
    mean: the Fine-tune page's tasks) drops `keys` from `record`
    (`touched_record`) in the browser (`DROP_JS`), as `record_touches` adds
    one: the record is never written by an answer of the server, so one
    that arrives late cannot undo a touch made since. Returns the drop
    listener: what else `control`'s input does is chained after it, never
    wired as another input listener of `control` (as `record_touches`: it
    then reads the record without `keys`, and a deferred run of it never
    runs the drop again)."""
    return control.input(None, inputs=[record], outputs=[record],
                         js=DROP_JS.replace("{keys}", json.dumps(sorted(keys))), queue=False,
                         trigger_mode="multiple", show_progress="hidden")


def sent_settings(values: Mapping[str, Any], touched: Collection[str]
                  ) -> Tuple[Dict[str, Any], List[str]]:
    """**What a start sends of a form's settings** (decisions S2, S3):
    ``(settings, problems)``. A setting is sent **when the operator touched
    its field** (`touched`, the form's record of its fields' input,
    `record_touches`), whatever its value: the reference's own value typed is
    sent, and recorded as the operator's; a field emptied is sent empty, so
    it is refused where the run needs a value ("Neighbours per hop needs at
    least 1 item(s).", "Task loss weight must be set.") and means
    off where empty does (early stopping's patience, by its field spec's
    `null_means`); an untouched one is not sent, and the run fills it (the
    reference's, or this build's default) and records it so. A touched
    setting the run would not read on the form's values (a rule across
    settings, `training_fields.not_read_by_rules`: warmup without cosine) is
    hidden and not sent. Each one sent is parsed and checked by its field
    spec (`setting_problem`), every problem named by its label. The base
    form, the Fine-tune page and the Branch fields send their settings by
    it."""
    unread = not_read_by_rules({name: parse_value(by_name(name).kind, value)[0]
                                for name, value in values.items()})
    settings: Dict[str, Any] = {}
    problems: List[str] = []
    for name, value in values.items():
        if name not in touched or name in unread:
            continue
        parsed, problem = setting_problem(name, value)
        if problem:
            problems.append(problem)
        else:
            settings[name] = parsed
    return settings, problems


# ----------------------------------------------------------------- the base form
def base_references() -> Tuple[Dict[str, Any], Dict[str, str]]:
    """What a new base trains with when the operator sets nothing, and the
    source of each value the reference recipe gives: **the one fill of a new
    run** (`run_plan.new_run_values`: the stage's reference, else this
    build's default, the field spec's) and the recipe's sources
    (`recipe.reference_settings`); a setting without a source is a build
    default. Its model spec, None here, is the reference spec
    (`reference_spec`)."""
    return new_run_values("base", None, {}), reference_settings("base")[1]


#: The model spec's sections the base form offers, in its order: the input
#: module, the encoder and the LP head (`spec.InputSpec`, `EncoderSpec`,
#: `LPHeadSpec`). The graph view is not the form's (no relation editor).
SPEC_SECTIONS = ("input", "encoder", "lp_head")
#: The architecture: the encoder's kind (`architecture_choices`).
ARCHITECTURE = "encoder.kind"
#: The form's one name of the architecture (`spec_key_words`).
ARCHITECTURE_LABEL = "Architecture"
#: The Model accordion's first line: what Start sends of it.
MODEL_NOTE = ("A new base builds the reference spec. Start sends it whole, with the fields you "
              "change, and checks it first.")
#: Each declared type a spec field may hold, as the field kinds name it
#: (`value_field`); a text, or any other type, is a fact the form shows.
_SPEC_KINDS = {int: "int", float: "float", bool: "bool"}


@dataclass(frozen=True)
class SpecField:
    """One field of a model spec section in the base form: its dotted path
    (``encoder.layers``, as `ModelSpec.differences_from_reference` names a
    field), its kind (`value_field`'s, or ``"fact"`` for a text the form
    shows and does not edit), and its value in the reference base spec."""

    path: str
    kind: str
    reference: Any

    @property
    def editable(self) -> bool:
        return self.kind != "fact"

    @property
    def elem_id(self) -> str:
        return "spec-" + self.path.replace(".", "-")


def spec_form_fields() -> Tuple[SpecField, ...]:
    """**The base spec's fields the form shows, generated from each
    section's dataclass fields** (`SPEC_SECTIONS`) and their declared types
    (`spec.declared_fields`, what the spec's own type rule reads), in their
    declared order: a number or a switch is a field the operator may edit
    (`Optional[int]`, the relation edge dimension, off or a number), a text
    is a fact (`spec_facts_html`). The encoder's kind is the architecture,
    offered apart (`architecture_choices`)."""
    reference = reference_spec("base")
    out: List[SpecField] = []
    for section in SPEC_SECTIONS:
        part = getattr(reference, section)
        for name, declared in declared_fields(type(part)):
            path = f"{section}.{name}"
            if path == ARCHITECTURE:
                continue
            members = [arg for arg in get_args(declared) if arg is not type(None)]
            kind = _SPEC_KINDS.get(members[0] if len(members) == 1 else declared, "fact")
            out.append(SpecField(path, kind, getattr(part, name)))
    return tuple(out)


def architecture_choices() -> List[Tuple[str, str]]:
    """**The architectures a new base may build** (decision S5): the encoder
    kinds this build implements, each by its declaration
    (`spec.ENCODER_DECLARATIONS`, pinned equal to the builder's
    implementations), by their words (`renderers.architecture_label`); a name
    only `ENCODER_KINDS` holds is never offered. With one, the Model accordion
    states it as a fact (`spec_facts_html`); with two or more it is a choice,
    sent as the spec's encoder kind (`ARCHITECTURE`)."""
    return [(r.architecture_label(kind), kind) for kind in ENCODER_DECLARATIONS]


def _spec_keys() -> Tuple[str, ...]:
    """The base form's spec fields an operator may touch, in its order: the
    architecture, when it is a choice, then each editable spec field."""
    choice = (ARCHITECTURE,) if len(architecture_choices()) > 1 else ()
    return choice + tuple(field.path for field in spec_form_fields() if field.editable)


def base_form_keys() -> Tuple[str, ...]:
    """The base form's fields in the order its handlers take their values:
    its settings (`BASE_FIELDS`), then its spec fields (`_spec_keys`)."""
    return BASE_FIELDS + _spec_keys()


def _spec_reference(key: str) -> Any:
    section, name = key.split(".", 1)
    return getattr(getattr(reference_spec("base"), section), name)


def spec_key_words(key: str) -> str:
    """**The base form's one name of a spec field**, wherever the form names
    it (its field, its facts, the line on what the operator set, a refusal):
    the architecture by `ARCHITECTURE_LABEL`, any other by its path's words
    (`renderers.field_path_words`: "Encoder › Layers")."""
    return ARCHITECTURE_LABEL if key == ARCHITECTURE else r.field_path_words(key)


def base_form_defaults() -> Tuple[Any, ...]:
    """The base form's starting values, in `base_form_keys` order: what a new
    base trains with when the operator sets nothing (`base_references`, and
    the reference base spec's fields), as each field holds it
    (`form_value`). Reset to reference writes them again."""
    references, _ = base_references()
    return tuple(form_value(references[key] if key in references else _spec_reference(key))
                 for key in base_form_keys())


#: A spec field's dotted path at the start of a check's sentence.
_SPEC_PATH = re.compile(rf"\b(?:{'|'.join(SPEC_SECTIONS)})\.[a-z_]+\b")


def edited_spec(values: Mapping[str, Any], touched: Collection[str]
                ) -> Tuple[Optional[Any], Optional[str]]:
    """**The model spec Start sends** (decisions S2, S5): ``(spec, problem)``.
    None and None when the operator touched no spec field: the run builds the
    reference spec and records it so. Otherwise the reference base spec with
    each touched field replaced by its value (`parse_value`, by its kind),
    checked by the spec's own validation (`ModelSpec.validate`: each field's
    declared type, each section's rules and its kind's declaration's), which
    the start makes again; or None and why not, each field named by the
    form's name of it (`spec_key_words`)."""
    keys = [key for key in _spec_keys() if key in touched]
    if not keys:
        return None, None
    fields = {field.path: field for field in spec_form_fields()}
    changes: Dict[str, Dict[str, Any]] = {}
    for key in keys:
        field = fields.get(key)
        parsed, why = parse_value(field.kind if field else "fact", values[key],
                                  optional=field is not None and field.reference is None)
        if why:
            return None, f"{spec_key_words(key)} {why}"
        section, name = key.split(".", 1)
        changes.setdefault(section, {})[name] = parsed
    reference = reference_spec("base")
    spec = replace(reference, **{section: replace(getattr(reference, section), **fields)
                                 for section, fields in changes.items()})
    try:
        spec.validate()
    except SpecError as exc:
        return None, _SPEC_PATH.sub(lambda match: spec_key_words(match.group(0)), str(exc))
    return spec, None


def _base_reading(values: Mapping[str, Any], touched: Collection[str]
                  ) -> Tuple[Dict[str, Any], Optional[Any], List[str]]:
    """The base form read once: ``(settings, spec, problems)``, the settings
    Start sends (`sent_settings`; the model spec among them, whole, when a
    field of it was touched: `edited_spec`), that spec, and every problem
    the start's own checks would find, each named by its label: each value's
    (`sent_settings`), **the rules across settings** on the run's settings as
    the start fills them, for what the form sends (`cross_field_problems` on
    `new_run_values`, as `run_plan.new_run_problem` asks them: onecycle needs
    a minimum ratio above 0), the spec's own (`edited_spec`), and the hop
    list the run would sample (`run_plan.new_run_hops`) against
    the encoder it would build (`hops_problem`), so a changed encoder is
    checked with the hops."""
    settings, problems = sent_settings({name: values[name] for name in BASE_FIELDS}, touched)
    problems.extend(labelled_problem(problem) for problem in
                    cross_field_problems(new_run_values("base", None, settings), settings))
    spec, problem = edited_spec(values, touched)
    if problem:
        problems.append(problem)
        return settings, None, problems
    if spec is not None:
        settings["model_spec"] = spec.to_dict()
    if not ("num_neighbors" in touched and "num_neighbors" not in settings):
        hops = hops_problem(new_run_hops("base", None, settings),
                            (spec or reference_spec("base")).encoder)
        if hops:
            problems.append(_named("num_neighbors", hops, r.SETTING_LABELS["num_neighbors"]))
    return settings, spec, problems


def base_start_settings(values: Mapping[str, Any], touched: Collection[str]
                        ) -> Tuple[Dict[str, Any], List[str]]:
    """**What Start sends of the base form** (decisions S1, S2, S3, S5):
    ``(settings, problems)``, `values` by `base_form_keys` and `touched` the
    form's record of its fields' input (`_base_reading`)."""
    settings, _spec, problems = _base_reading(values, touched)
    return settings, problems


def _spec_words(key: str, value: Any) -> str:
    return r.architecture_label(value) if key == ARCHITECTURE else r.setting_words(key, value)


#: How many of the settings the operator set a form's line names
#: (`set_by_line_html`); the rest are counted, and every one is in its Details.
SET_BY_SHOWN = 3


def without_words(name: str, value: Any, sourced: bool) -> str:
    """**The value a run takes without the setting `name`**, in a form's
    line on what the operator set (`set_by_line_html`): "reference 200",
    `value` the reference's (`sourced`: the recipe gives it a source), else
    "default 0", this build's."""
    return f"{'reference' if sourced else 'default'} {r.setting_words(name, value)}"


def set_by_line_html(rows: Sequence[Tuple[str, str, str]], problems: Sequence[str],
                     nothing: str) -> str:
    """**A form's one line on what the operator set** (decision S2), under its
    fields (the base form's, `set_by_you_html`, and the Fine-tune page's):
    "Set by you: Epochs 5 (reference 200), Encoder › Layers 2 (reference 3)",
    each of `rows` (``(name, value, without)``: what Start sends, by the
    form's name of it, its value's words and the words of the value the run
    takes without it, `without_words`), in the form's order. The first
    `SET_BY_SHOWN` are named and the rest counted ("and 4 more";
    `renderers.named_words`), every one a row of its "Details ›"
    (`renderers.details_list`). With none: "Set by you: nothing." and
    `nothing`, what the run then takes, a sentence of its own; but "Set by you: nothing valid."
    while Start would refuse, since no run then takes anything (OPS-R2: the
    line never says a reference is taken for a value refused). Then "Not
    valid: …", `problems`, what Start would refuse, each by its label.
    Escaped. Beside it, Reset to reference (`reset_outputs`) brings the form
    back to "nothing"."""
    if rows:
        text = "Set by you: " + r.named_words([f"{key} {value} ({without})"
                                               for key, value, without in rows], SET_BY_SHOWN)
    elif problems:
        text = "Set by you: nothing valid."
    else:
        text = f"Set by you: nothing. {nothing}"
    details = (r.details_list([(key, r.e(f"{value} ({without})")) for key, value, without in rows],
                              classes="shep-setby-kv")
               if len(rows) > SET_BY_SHOWN else "")
    refused = (f'<p class="shep-amber-t">Not valid: {r.e(" ".join(problems))}</p>'
               if problems else "")
    return f'<div class="shep-setby"><p>{r.e(text)}</p>{details}{refused}</div>'


def reset_outputs(starts: Sequence[Any], line: str) -> Tuple[Any, ...]:
    """**Reset to reference, a form's** (decision S2): its record empty
    (`touched_record`), its line (`set_by_line_html`, said for an empty
    record) and each field back at `starts`, the value it starts at, in the
    form's order. The values are a page's writes, so no field's input fires
    and none is recorded as touched; a guard's change shows or hides what
    depends on it. The base form's Reset (`_on_base_reset`) and the Fine-tune
    page's answer by it."""
    return ([], line, *(gr.update(value=value) for value in starts))


def set_by_you_html(values: Mapping[str, Any], touched: Collection[str]) -> str:
    """**The base form's line on what the operator set** (`set_by_line_html`):
    each setting and spec field Start sends (`_base_reading`), in the form's
    order, by the form's name of it, with the value the run takes without it
    (the reference's; "default" where the recipe sets none and the run takes
    this build's). With none: "The run takes the reference values", and this
    build's defaults where the recipe sets some. Its "Not valid: …" is what
    Start would refuse (`_base_reading`)."""
    references, sources = base_references()
    settings, spec, problems = _base_reading(values, touched)
    rows = [(r.SETTING_LABELS[name], r.setting_words(name, settings[name]),
             without_words(name, references[name], name in sources))
            for name in BASE_FIELDS if name in settings]
    if spec is not None:
        for key in _spec_keys():
            if key in touched:
                section, name = key.split(".", 1)
                rows.append((spec_key_words(key),
                             _spec_words(key, getattr(getattr(spec, section), name)),
                             f"reference {_spec_words(key, _spec_reference(key))}"))
    defaults = any(name not in sources for name in BASE_FIELDS)
    nothing = ("The run takes the reference values"
               + (" and this build's defaults." if defaults else "."))
    return set_by_line_html(rows, problems, nothing)


def spec_facts_html() -> str:
    """The Model accordion's facts (decision S5), one summary list (the
    skill's §4): the architecture, when this build implements one
    (`architecture_choices`; with more it is a choice), and each text field
    of the reference base spec (`spec_form_fields`), each by the form's name
    of it (`spec_key_words`), its value one identifier unit in code style
    (`renderers.ident_html`: it moves whole where a line holds it, wraps
    before its own separators otherwise, and is never cut)."""
    choices = architecture_choices()
    rows = [(spec_key_words(ARCHITECTURE), r.e(choices[0][0]))] if len(choices) == 1 else []
    rows += [(spec_key_words(field.path), r.ident_html(r.setting_words(field.path,
                                                                       field.reference)))
             for field in spec_form_fields() if not field.editable]
    return r.summary_list(rows, classes="shep-train-spec-facts")


def rule_fields(fields: Sequence[str] = BASE_FIELDS) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """A form's settings (`fields`, in its order: the base form's, the
    Continue drawer's Branch fields or the Fine-tune page's) that a rule
    across settings reads only under its guard (`CROSS_FIELD_RULES`'
    ``read_only_when``), and the settings of those guards, each in the
    form's order."""
    rules = [rule for rule in CROSS_FIELD_RULES if rule.kind == "read_only_when"]
    subjects = {rule.subject for rule in rules}
    guards = {name for rule in rules for name in (rule.when or {})}
    return (tuple(name for name in fields if name in subjects),
            tuple(name for name in fields if name in guards))


def rule_unread(fields: Sequence[str], values: Sequence[Any]
                ) -> Tuple[Tuple[str, ...], frozenset]:
    """**What a form's guards leave unread**: ``(dependent, unread)``, the
    settings of `fields` a rule across settings reads only under its guard
    (`rule_fields`) and those of them the run would not read on the guards'
    field `values` (in `rule_fields(fields)` order), by the rules
    themselves (`not_read_by_rules`). The base form's, the Fine-tune page's
    and the Branch fields' guards are answered by it."""
    dependent, guards = rule_fields(fields)
    return dependent, not_read_by_rules({name: parse_value(by_name(name).kind, value)[0]
                                         for name, value in zip(guards, values, strict=True)})


def guard_updates(fields: Sequence[str], values: Sequence[Any]) -> List[Any]:
    """A guard of a rule across settings changed (the scheduler, mixed
    precision; by the operator or by a page's own write): each setting of a
    form's `fields` that a rule reads only under its guard is shown while the
    run would read it and hidden otherwise (`rule_unread`). `values` are the
    guards', in `rule_fields(fields)` order. The base form's guards
    (`_on_base_guards`) and the Fine-tune page's are answered by it."""
    dependent, unread = rule_unread(fields, values)
    return [gr.update(visible=name not in unread) for name in dependent]


def _on_base_guards(*values: Any) -> List[Any]:
    """The base form's guards changed (by the operator or by Reset):
    `guard_updates` of its settings (`BASE_FIELDS`)."""
    return guard_updates(BASE_FIELDS, values)


def _on_base_input(touched: Any, *values: Any) -> str:
    """The base form's line on what the operator set (`set_by_you_html`),
    said again on each field's input, chained after the field's touch
    listener (`record_touches`): the record it reads holds the field's key,
    and, run again alone for the last input ("always_last"), it reads the
    record as it is when it runs (once Reset has landed, nothing set). Its
    values are the form's, in `base_form_keys` order. It writes only the
    line, never the record, which is the browser's: an answer that arrives
    late cannot undo a later touch. The line is display, said by more than
    one request (this one, Reset's): a run read before Reset landed can be
    answered after Reset's line and name what Reset cleared until the next
    edit, while the record, which Start sends, is Reset's."""
    return set_by_you_html(dict(zip(base_form_keys(), values, strict=True)),
                           touched_keys(touched))


def _on_base_reset() -> Tuple[Any, ...]:
    """The base form's Reset to reference (`reset_outputs`): every field back
    at the value the run takes without it (`base_form_defaults`), the line
    said for nothing set."""
    defaults = base_form_defaults()
    return reset_outputs(defaults, set_by_you_html(
        dict(zip(base_form_keys(), defaults, strict=True)), []))


# =============================================================================
# The run bar's workspace (the session's selection)
# =============================================================================
def empty_workspace() -> Dict[str, Any]:
    return {"name": None, "row": None, "facts": None, "choices": [], "listed": [],
            "digits": r.SHORT_HEX, "problem": None, "notice": None, "runs": []}


def _listed_runs(directory: Optional[Path]) -> List[str]:
    """A workspace's run directories, as "<arch>/<run>", from the run
    layout's one listing (`list_runs`: most recently trained first); none
    when it lists none. Only the runs inside the workspace, as `resolve_run`
    finds one: a run behind a link out of it is never named, so the page
    never names a run it then cannot show."""
    if directory is None:
        return []
    from src.utils.checkpoint_paths import list_runs, run_architecture

    try:
        runs = list_runs(directory)
        home = Path(directory).resolve()
    except (OSError, RuntimeError):  # a link loop: RuntimeError before 3.13
        return []
    named = []
    for run in runs:
        try:
            inside = home in run.resolve().parents
        except (OSError, RuntimeError):
            inside = False
        if inside:
            named.append(f"{run_architecture(run)}/{run.name}")
    return named


def workspace_state(name: Optional[str], listed: Optional[Mapping[str, Any]] = None
                     ) -> Dict[str, Any]:
    """The session's run-bar workspace, read now (or from `listed`, a
    `read_workspaces` answer just read): the server's list (the dashboard's one
    reader, every reason without an absolute path) with the options' labels,
    the selected item, what its manifest binds, the listed fingerprints (to say
    what a parent trained on) and its runs, latest first (`_listed_runs`). The
    full fingerprint kept here is the one Start sends."""
    listed = listed if listed is not None else read_workspaces()
    rows = listed["rows"]
    state = empty_workspace()
    # The options are every page's (`renderers.workspace_choices`: the name
    # first); the identity (fingerprint, record, why it cannot be trained) is
    # the chip's, beside the select.
    state["choices"] = [[label, name] for label, name in r.workspace_choices(rows)]
    state["listed"] = [{"name": x["name"], "dataset_fingerprint": x.get("dataset_fingerprint"),
                        "dataset_record": x.get("dataset_record")} for x in rows]
    state["digits"] = r.distinguishing_digits(x.get("dataset_fingerprint") for x in rows)
    state["problem"] = listed["problem"]
    # The workspaces folder's setup notice (`workspaces.setting_notice`, from
    # the same read): the run bar's note says it once.
    state["notice"] = listed.get("notice")
    row = next((x for x in rows if x["name"] == name), None)
    if row is not None:
        state["name"], state["row"] = row["name"], row
        directory = listed["directories"].get(row["name"])
        if row.get("manifest") == "read" and directory is not None:
            state["facts"], _problem = manifest_facts(directory, listed["root"])
        state["runs"] = _listed_runs(directory)
    return state


def workspace_fingerprint(ws: Optional[Mapping[str, Any]]) -> Optional[str]:
    row = (ws or {}).get("row") or {}
    value = row.get("dataset_fingerprint")
    return value if r.is_digest(value) else None


def dataset_choices_update(ws: Mapping[str, Any], *, interactive: bool = True) -> Any:
    choices = [tuple(c) for c in ws.get("choices") or []]
    return gr.update(choices=choices, value=ws.get("name"), interactive=interactive)


# --------------------------------------------------------------------------- the chip
#: The controls the run bar's reason explains (R-WHY's ``data-for``): Start and Continue…, the
#: reason said once after them, grouped with them (checkpoint A's question 1, the owner's (b) of
#: 2026-12-09); and the Continue drawer's start.
RUN_BAR_ACTIONS = "shep-train-start shep-train-continue"
DRAWER_START = "shep-train-resume"
LOCK_ICON = ('<svg class="shep-lock" width="12" height="12" viewBox="0 0 16 16" aria-hidden="true" '
         'focusable="false"><rect x="3" y="7" width="10" height="7.5" rx="1.6" '
         'fill="currentColor"/><path d="M5.2 7V5.2a2.8 2.8 0 0 1 5.6 0V7" fill="none" '
         'stroke="currentColor" stroke-width="1.6"/></svg>')


def details_html(ws: Mapping[str, Any]) -> str:
    """The chip's "Details ›" popover: the workspace's name and record, the
    shared details body (`renderers.dataset_details_html`, as Research ›
    Datasets shows it; in a popover every fact, the manifest's files open),
    and "All datasets ›"."""
    row = ws.get("row") or {}
    name = str(row.get("name") or "")
    head = (f'<div class="shep-pop-hd"><b>{r.e(name)}</b>{r.record_chip(row)}'
            '<button type="button" class="shep-pop-x" data-act="close" '
            'aria-label="Close the dataset details">×</button></div>')
    return (head + r.dataset_details_html(row, ws.get("facts"), popover=True)
            + '<button type="button" class="shep-link" data-act="datasets">All datasets ›</button>')


#: **The facts slot's statement with no dataset listed in a usable folder**
#: (the L8 amendment 3; the skill's §9: what is so and the next step): the
#: state, then where a dataset comes from in the Research › Datasets page's
#: own words (it is built on the server, by a command that page lists), its
#: link that page. Never a build in the GUI.
NOTHING_LISTED = {"summary": "The server lists no dataset yet.",
                  "action": "Build one on the server with a command in Datasets",
                  "target": "datasets"}
#: Why Start and Continue… are dimmed with datasets listed and none chosen: the need, said once
#: after them (no fact of a dataset, so the facts slot says nothing then).
NONE_CHOSEN = r.need_words("choose a dataset to start")
#: Why Start and Continue… are dimmed with no dataset listed (the facts slot says why none is).
NONE_LISTED = r.need_words("no dataset is listed yet")
#: What the workspaces folder's notice means on this page (`renderers.notice_block`'s
#: consequence, the page's own words): with no folder, or one that cannot be used, nothing
#: trains, so Start and Continue… are dimmed, with the notice's phrase after them.
NEEDS_FOLDER = "Training needs one."


def dataset_cause(ws: Optional[Mapping[str, Any]]) -> Any:
    """**Why no dataset can be chosen**, as the facts slot says it in the shared
    notice's form (`renderers.notice_block`), by its cause and never by its
    words: the workspaces folder's notice (not set, or not usable); the
    listing's own problem, in its parts (`workspaces.listing_notice`: what is so, where
    to check, its words under "Details ›"); none listed (`NOTHING_LISTED`). None while
    datasets are listed and none is chosen: that is no fact of a dataset, only the actions'
    need (`NONE_CHOSEN`, after them)."""
    ws = ws or {}
    if ws.get("notice"):
        return ws["notice"]
    if ws.get("problem"):
        return listing_notice(ws["problem"])
    return None if ws.get("choices") else NOTHING_LISTED


def chip_html(ws: Optional[Mapping[str, Any]], *, in_use: bool = False,
              also: Sequence[Any] = ()) -> str:
    """**The run bar's facts slot** (L8 §2, under Dataset: the select's
    helper line). With a dataset chosen, its identity: "in use by the running
    job" while a training job runs, the shared dataset identity (built or
    sources, the dataset fingerprint in bold monospace, synthetic, record
    verified, not trainable), and "Details ›" with its popover. With none,
    the one dataset-level cause (`dataset_cause`), said once on the screen in
    the shared notice's form with its next step, the notices that follow from
    it merged into its Details (`also`: the GPU lock's); nothing with datasets
    listed and none chosen. It names no action: the run bar's actions it dims
    have their reason after them, grouped with them (`run_bar_view`'s phrase:
    checkpoint A's question 1, the owner's (b) of 2026-12-09, D6's same-bar
    notice retired)."""
    ws = ws or {}
    row = ws.get("row")
    if not row:
        cause = dataset_cause(ws)
        if cause is None:
            return ""
        folder = isinstance(cause, Mapping) and cause.get("key") == WORKSPACES_ROOT_NOTICE.key
        said = r.notice_block(cause, also=also, consequence=NEEDS_FOLDER if folder else None)
        return f'<div class="shep-rb-chip shep-rb-cause">{said}</div>'
    lead = '<span class="shep-rb-inuse">in use by the running job</span>' if in_use else ""
    identity = r.dataset_identity_html(row, name=False, digits=ws.get("digits") or r.SHORT_HEX)
    # Its popover stays as the reader left it while the chip shows this workspace.
    shown = r.keep_as(row.get("name") or ws.get("name"))
    return (f'<div class="shep-rb-chip"{shown}>{lead}{identity}'
            '<button type="button" class="shep-link shep-rb-details" data-act="details" '
            'aria-expanded="false" aria-controls="shep-train-details">Details ›</button>'
            '<div class="shep-pop" id="shep-train-details" role="dialog" '
            f'aria-label="Dataset details" hidden>{details_html(ws)}</div></div>')


#: A "Details ›" popover's behaviour, element-scoped (the element is never
#: re-mounted, and a replaced value keeps the listeners, being delegated): the
#: dataset chip's, with its "All datasets ›" cross-link, and the run view
#: header's. Escape, a click outside or focus leaving it closes it. Both are
#: drawn again while read (a running job's render), and the shared keeper
#: every dashboard HTML runs before its own script (`shell.plain_html`,
#: `renderers.KEEP_OPEN_JS`) keeps it open or closed as the reader left it
#: while the chip shows the same workspace and the header the same run.
_POPOVER_JS = r"""
function pop() { return element.querySelector('.shep-pop'); }
function toggle(open) {
  var p = pop(), b = element.querySelector('[data-act="details"]');
  if (!p || !b) { return; }
  p.hidden = !open;
  b.setAttribute('aria-expanded', open ? 'true' : 'false');
  if (open) { var c = p.querySelector('.shep-copy, .shep-pop-x'); if (c) { c.focus(); } }
}
element.addEventListener('click', function (e) {
  var a = e.target.closest ? e.target.closest('[data-act]') : null;
  if (!a) { return; }
  var act = a.getAttribute('data-act');
  if (act === 'details') { var p = pop(); toggle(p && p.hidden); }
  else if (act === 'close') { toggle(false); var b = element.querySelector('[data-act="details"]'); if (b) { b.focus(); } }
  else if (act === 'datasets') { toggle(false); trigger('click', {act: 'datasets'}); }
});
element.addEventListener('keydown', function (e) {
  if (e.key === 'Escape' && pop() && !pop().hidden) { e.stopPropagation(); toggle(false);
    var b = element.querySelector('[data-act="details"]'); if (b) { b.focus(); } }
});
element.addEventListener('focusout', function (e) {
  var p = pop();
  if (p && !p.hidden && e.relatedTarget && !element.contains(e.relatedTarget)) { toggle(false); }
});
element.addEventListener('pointerdown', function (e) { e.stopPropagation(); });
document.addEventListener('pointerdown', function (e) {
  var p = pop();
  if (p && !p.hidden && element.isConnected && !element.contains(e.target)) { toggle(false); }
}, {passive: true});
"""

#: The banner slot's notices: Dismiss (`renderers.TRIGGER_JS`). A failed run's output tail is
#: under its notice's one "Details ›" (closed until the reader opens it, kept as the reader left
#: it while the notice names the same failed job: `renderers.keep_as`).
_BANNER_JS = r.TRIGGER_JS


# =============================================================================
# Status, GPU jobs and the reason line
# =============================================================================
def _clock(seconds: Any) -> Optional[str]:
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or seconds < 0:
        return None
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _elapsed(status: Mapping[str, Any]) -> Optional[str]:
    """How long the job has run (or ran, from its start and end)."""
    if status.get("elapsed_seconds") is not None:
        return _clock(status["elapsed_seconds"])
    try:
        start = datetime.fromisoformat(str(status["start_time"]))
        end = datetime.fromisoformat(str(status["end_time"]))
    except (KeyError, TypeError, ValueError):
        return None
    return _clock((end - start).total_seconds())


def _epochs(status: Mapping[str, Any], sep: str = " of ") -> Optional[str]:
    """How far the training job got, from the shared status (`get_status`):
    the epoch in progress while it runs ("epoch 12/100"), a completed run's
    last epoch ("epoch 60 of 60"), and for a run that ended stopped or failed
    the epochs it completed (`_completed_words`), never a guess at the epoch
    it ended in (BACKLOG 117)."""
    epoch, total = status.get("current_epoch"), status.get("total_epochs")
    if epoch is None:
        return None
    if status.get("status") in ("stopped", "failed"):
        return _completed_words(status)
    return f"epoch {epoch}{sep}{total}" if total else f"epoch {epoch}"


def _completed_words(status: Mapping[str, Any]) -> str | None:
    """An ended run's epochs completed, as the run view says a checkpoint's
    (`_epochs_done`): "2 of 100 epochs completed", "1 epoch completed" with no
    target; None when the run's record holds no count. Once the job ended the
    status's `current_epoch` is that count (BACKLOG 117, D3): a run that
    failed during its third epoch completed 2, and read "failed at epoch 2"."""
    done = status.get("current_epoch")
    if done is None:
        return None
    return _epochs_done({"completed_epochs": done, "target_epochs": status.get("total_epochs")})


#: **The status table of the training jobs** (K6 decision 9): each state's
#: kind, never green for a failed, stopped or cancelled run. The run bar's
#: pill reads it, and so does the Fine-tune job card for each child, whose
#: own states are a Fine-tune start's: queued, cancelled (by a stop) and
#: refused (the slot would not take it).
PILL_KIND = {"idle": "idle", "starting": "accent", "running": "running", "stopping": "accent",
             "completed": "ok", "stopped": "grey", "failed": "red",
             "queued": "grey", "cancelled": "grey", "refused": "red"}
#: Each kind's row of the shared status marks (`renderers.STATUS_MARKS`): a
#: job starting or stopping is busy, not yet or no longer running (the Stop
#: button's own square), and only Running turns.
STATUS_MARK_OF_KIND = {"ok": "ok", "grey": "neutral", "idle": "neutral", "red": "error",
                       "running": "running", "accent": "stopping"}


def job_status_html(status: str, words: Optional[str] = None) -> str:
    """A job's status as colour, shape and word together (the WebUI skill
    §6; `renderers.status_mark`), by its kind in `PILL_KIND`: never green for
    a failed, stopped, cancelled or refused job. `words` default to the
    status itself ("Running"). The Fine-tune job card's statuses."""
    kind = STATUS_MARK_OF_KIND[PILL_KIND.get(status, "grey")]
    return r.status_mark(kind, words or str(status).capitalize())


def pill_state(status: Mapping[str, Any]) -> Tuple[str, str]:
    """``(kind, words)`` for the status pill: the job's state and, after at
    most one " · " (the WebUI skill §5), how far it got ("RUNNING · epoch
    12/100", "Completed · epoch 60 of 60", "FAILED · 2 of 100 epochs
    completed": `_epochs`; a start's phase). The rest, its
    batch and how long it has run, is the pill's details (`pill_details`)."""
    s = status.get("status") or "idle"
    if s == "idle":
        return "idle", "Idle · no training job since the server started"
    if s == "running":
        if status.get("current_epoch") is None:
            phase = ("loading data and the model" if status.get("phase") == "initializing"
                     else "the process is starting")
            return "starting", f"Starting · {phase}"
        return "running", " · ".join(p for p in ("RUNNING", _epochs(status, "/")) if p)
    words = {"stopping": "Stopping", "completed": "Completed", "stopped": "Stopped",
             "failed": "FAILED"}.get(s)
    if words is None:
        return "stopped", str(s)
    return s, " · ".join(p for p in (words, _epochs(status)) if p)


def pill_details(status: Mapping[str, Any]) -> Optional[str]:
    """The pill's details after its words, with no second " · " (its text
    reads "RUNNING · epoch 12/100, batch 340/812, 00:14:32 elapsed",
    `pill_html`): the batch while an epoch runs and how long the job has run
    (or ran), "batch 340/812, 00:14:32 elapsed"; None when it has neither
    (idle)."""
    s = status.get("status") or "idle"
    if s == "idle":
        return None
    parts = []
    batch, batches = status.get("batch"), status.get("total_batches")
    if s == "running" and status.get("current_epoch") is not None and batch is not None \
            and batches:
        parts.append(f"batch {batch}/{batches}")
    elapsed = _elapsed(status)
    if elapsed:
        parts.append(f"{elapsed} elapsed")
    return ", ".join(parts) or None


def pill_html(status: Mapping[str, Any]) -> str:
    """The run bar's status pill: the training job's state by the one status
    rule (`job_status_html`: its shape and word with its colour, a grey ○
    while idle or stopped, the blue spinner only while it runs, a red ✕ only
    for a failure), then its details (`pill_details`). Always the job
    runner's job, whatever run the run view shows."""
    state, words = pill_state(status)
    kind = PILL_KIND.get(state, "grey")
    details = pill_details(status)
    # The details follow the words after a comma only its text carries (the
    # pill's gap shows it): a role="status" region is read as one text.
    more = (f'<span class="shep-pill-sub"><span class="shep-vh">, </span>{r.e(details)}</span>'
            if details else "")
    return (f'<div class="shep-pill shep-pill-{kind}" data-state="{r.e(state)}" role="status">'
            f'{job_status_html(state, words)}{more}</div>')


def _gpu_line(active: Optional[Mapping[str, Any]], lock: Optional[Mapping[str, Any]],
              test: Optional[Mapping[str, Any]], *, operator: bool) -> Optional[Dict[str, Any]]:
    """The GPU job holding the one slot when it is not this page's training
    job, from the job runner (a test run) or the GPU lock's holder record (a
    process this server did not start: a formal CLI, or another server's
    runner on the same lock; or a lock that cannot be used): ``{"text",
    "test", "unset", "notice"}`` or None. ``unset``: the lock cannot be used
    because no workspaces folder is set; ``notice``: the lock's notice
    (`workspaces.lock_notice`, for `renderers.notice_block` and `phrase_line`),
    None while the lock is not the reason. ``text`` keeps its words."""
    if active and active.get("job_type") == "test":
        inputs = (test or {}).get("inputs") or {}
        label = inputs.get("version_label")
        elapsed = None
        try:
            started = datetime.fromisoformat(str(active.get("start_time")))
            elapsed = _clock((datetime.now() - started).total_seconds())
        except (TypeError, ValueError):
            pass
        detail = " · ".join(str(p) for p in (label, elapsed) if p)
        text = "GPU job: test run" + (f" ({detail})" if detail else " (job runner)")
        if active.get("status") == "stopping":
            text += " · stopping"
        return {"text": text, "test": True, "unset": False, "notice": None}
    if active or lock is None:
        return None
    chip = gpu_chip_from(None, lock, operator=operator)
    if chip.kind == "busy" or lock.get("problem"):
        # The header chip's words, and where to stop this service's inference
        # when that holds it (`busy_words`): the runner refuses a start itself.
        text = busy_words(chip) if chip.kind == "busy" else "the GPU lock cannot be used"
        if lock.get("problem") and operator:
            text += f" ({lock['problem']})"
        return {"text": text, "test": False, "unset": bool(lock.get("unset")),
                "notice": lock_notice(lock, operator=operator)}
    return None


#: **The Continue drawer's two operations from a parent checkpoint**
#: (ops-wiring round, decisions B1-B4), each through the same run list, parent
#: path, check and start: **continue** it (resume a paused run or extend a
#: finished one, every setting its own) or **branch** it (a new run from its
#: weights with a new optimizer and schedule, its settings the parent's but
#: those changed on its stage's list, or none).
CONTINUE = "continue"
BRANCH = "branch"
#: The drawer's operation choice, a radio of two (the skill's §8), each by its
#: verb, sent as the operation: one line beside its label in the drawer's
#: width (the B1c review: "Continue: resume or extend" and "Branch: a new run
#: from these weights" wrapped to three rows at 1850 x 960 and pushed the
#: check's plan below the fold). What each does is the drawer's title, its
#: help (`FIELD_HELP`) and the check's plan.
OPERATION_CHOICES = [("Continue", CONTINUE), ("Branch", BRANCH)]
#: The drawer's start by the operation, the one button in its footer.
START_LABELS = {CONTINUE: "▸ Continue Training", BRANCH: "▸ Start branch"}
#: What a check says the operation does to a checkpoint: its verb, and its
#: past participle ("cannot be branched").
OPERATION_VERBS = {CONTINUE: ("continue", "continued"), BRANCH: ("branch", "branched")}

#: The run bar's gated actions (the render's keys) and their words, shown with
#: no lock while the operator may use them (`chips.gated`). ``resume`` is the
#: drawer's start, labelled by its operation (`start_label`).
ACTION_LABELS = {"start": "▸ Start", "cont": "Continue…", "stop": "■ Stop",
                 "resume": START_LABELS[CONTINUE]}


def operation_of(mode: Optional[Mapping[str, Any]]) -> str:
    """The drawer's operation as the session records it (`CONTINUE` unless
    Branch is chosen)."""
    return BRANCH if (mode or {}).get("operation") == BRANCH else CONTINUE


def start_label(mode: Optional[Mapping[str, Any]]) -> str:
    """The drawer's start button's words for the session's operation."""
    return START_LABELS[operation_of(mode)]


def stop_shown(status: Mapping[str, Any],
               reaches: Callable[[Mapping[str, Any]], bool] = lambda status: True) -> bool:
    """**Stop is drawn only while the job it stops runs or is stopping** (R-39:
    with none, the page's state says so once, and a disabled Stop has nothing
    to stop and no reason to give): a training job running or stopping that
    this page's Stop `reaches` (the run bar's, any training job; Fine-tune's
    job card's, a child of its Fine-tune start). The Training run bar and the
    Fine-tune job card draw their Stop by it (NEW-training-finetune-7)."""
    return (status.get("status") or "idle") in ("running", "stopping") and reaches(status)


def run_bar_view(status: Mapping[str, Any], ws: Mapping[str, Any], mode: Mapping[str, Any],
                 *, access: Any, active: Optional[Mapping[str, Any]],
                 gpu: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """**The run bar, decided once for the tick and every action** (L8 §2:
    two groups, what you set over what it is, what you do over what is
    happening). ``start``, ``cont``, ``stop`` and ``resume`` (interactive or
    not); ``stop_shown`` (Stop is drawn only while a training job runs or
    stops, R-39); ``facts``, the facts slot under Dataset (`chip_html`: the
    identity, or the one dataset-level cause in the shared notice's form);
    ``phrase``, after the actions and grouped with them, the reason Start and
    Continue… are dimmed, said once for both (checkpoint A's question 1, the
    owner's (b) of 2026-12-09: a reason drawn elsewhere in the bar is not next
    to the controls it names): a cause's phrase keyed to the one place its
    whole reason is said (R-WHY: D8's "Operator controls only", the GPU
    chip's "GPU in use" with "Open Test ›" for a test run, "GPU lock not
    usable", a setting's notice drawn in the facts slot: "Needs a workspaces
    folder"), else the need in the page's words ("Choose a dataset to
    start."); ``one_line``, whether the bar
    may take its one-line form (the facts are the identity and no phrase is
    drawn: a message never shares a line with fields, the skill's §2; the
    shared fit then decides by what is drawn, never a window size);
    ``notice`` and ``also`` (the facts slot's notice and the notices that
    follow from it); ``drawer_reason`` (the drawer footer's, under its start:
    a keyed phrase or a line in the page's words, the skill's §9); and
    ``progress`` (a fraction while running, else None). A running or
    stopping job dims Start and Continue… with no words of their own: the
    job's state, in the state slot under them, is the cause. **While the
    Continue drawer is open the run bar draws none of its actions** (Start,
    Continue… and Stop: the drawer's start is the one in its footer), so no
    phrase stands beside them (R-49); the facts stay, the screen's one word
    on its dataset."""
    view = _run_bar_actions(status, ws, mode, access=access, active=active, gpu=gpu)
    if mode.get("drawer"):
        view["phrase"] = ""
        view["one_line"] = bool(ws.get("row"))
    return view


def completed_work(status: Mapping[str, Any]) -> float | None:
    """**The run bar's progress, the work completed** (BACKLOG 117, D2), as a
    fraction of the run's target, from the one reading the pill reads: the
    epochs before the one in progress, plus that epoch's batches done when
    both its batch and its batches are known. An epoch counts whole only once
    done: its last batch counts with its end (validation and the epoch's
    record come after it), so a written last batch is not yet the epoch, and
    the epoch in progress counts whole once the run's history records it
    (`completed_epochs` equal to it: at its end, and in the final
    validation). A history ahead of the reading (its writes failing) does not
    move the bar away from the pill's epoch. Clamped to [0, 1], so a
    one-epoch job at batch 0 is 0 %, and 1 only once the last epoch is
    recorded. None with no epoch in progress or no target (the bar is not
    drawn). It read the epoch in progress over the target, 100 % as a
    one-epoch job began."""
    epoch, total = status.get("current_epoch"), status.get("total_epochs")
    if not _whole(epoch) or epoch < 1 or not _whole(total) or total < 1:
        return None
    done = float(epoch - 1)
    batch, batches = status.get("batch"), status.get("total_batches")
    if _whole(batch) and _whole(batches) and batches > 0:
        done += min(max(batch, 0), batches - 1) / batches
    completed = status.get("completed_epochs")
    if _whole(completed) and completed == epoch:
        done = float(epoch)
    return max(0.0, min(1.0, done / total))


def bar_percent(progress: float) -> str:
    """The run bar's one number, for its width and its aria-valuenow (the
    WebUI skill: the same number), in percent to 0.1: "100" only once the work
    is all done (`completed_work` 1), never by rounding (99.96 % reads
    "99.9")."""
    value = round(progress * 100, 1)
    if progress < 1 and value >= 100:
        value = 99.9
    return f"{value:g}"


def _whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _run_bar_actions(status: Mapping[str, Any], ws: Mapping[str, Any], mode: Mapping[str, Any],
                     *, access: Any, active: Optional[Mapping[str, Any]],
                     gpu: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """`run_bar_view`'s decision, its phrase said as if the drawer's state
    did not hide the run bar's actions."""
    s = status.get("status") or "idle"
    training_busy = s in ("running", "stopping")
    drawer = bool(mode.get("drawer"))
    row = ws.get("row") or {}
    lock = (gpu or {}).get("notice")
    # The GPU lock's notice follows from the workspaces folder's (no folder, or
    # one that cannot be used, so no lock): said in it, its rows merged into
    # its Details (`also`), once; the lock's own problem is the GPU chip's.
    follows = bool(lock) and bool(ws.get("notice") or (gpu or {}).get("unset"))
    shown = {**ws, "notice": lock} if follows and not ws.get("notice") else ws
    also = [lock] if follows and ws.get("notice") else []
    view: Dict[str, Any] = {"start": False, "cont": False, "stop": False, "resume": False,
                            "stop_shown": stop_shown(status), "progress": None,
                            "facts": chip_html(shown, in_use=training_busy, also=also),
                            "phrase": "", "one_line": False,
                            "notice": None if row else shown.get("notice"), "also": also,
                            "drawer_reason": ""}
    view["progress"] = completed_work(status) if s == "running" else None

    def phrase(cause: Any, *, locked: bool = False, then: str = "") -> None:
        """An action-level cause beside the actions (R-WHY), then a link of its own."""
        view["phrase"] = (f'<div class="shep-rb-phrase">'
                          f'{r.phrase_line(cause, control=RUN_BAR_ACTIONS, lock=locked)}{then}</div>')
        view["drawer_reason"] = r.phrase_line(cause, control=DRAWER_START, lock=locked)

    def local(cause: str) -> None:
        """The drawer's start's local cause, in the page's words led by the need."""
        view["drawer_reason"] = drawer_line(r.DISABLED_MARK, r.need_words(cause))

    def need(words: str) -> None:
        """A cause of the page's own beside the actions, in its words led by the need (R-WHY's
        ``need_words``), naming the actions it dims; the drawer's start's the same words."""
        view["phrase"] = (f'<div class="shep-rb-phrase">'
                          f'{r.marked_line("neutral", words, control=RUN_BAR_ACTIONS)}</div>')
        local(words)

    if not access.allowed:
        phrase("d8", locked=True)
    elif training_busy:
        view["stop"] = s == "running" and not confirming(status, mode)
        local("a training job is running" if s == "running" else "the training job is stopping")
    elif follows:
        # The notice is said in the facts slot; the actions it dims, and the drawer's start, have
        # its phrase after them (keyed to the notice drawn, the lock's merged into it).
        phrase(lock)
    elif lock:
        # The lock's own problem (the folder set): the GPU chip's reason, one activation away.
        phrase(lock)
    elif gpu:
        open_test = ('<button type="button" class="shep-link" data-act="open-test">Open Test ›</button>'
                     if gpu.get("test") else "")
        phrase("gpu_busy", then=open_test)
    elif not row:
        # A setting's notice (said in the facts slot): its phrase after the actions; else the
        # need (the listing's problem or none listed said in the facts slot, none chosen nowhere
        # else).
        if r.reason_key(shown.get("notice")):
            phrase(shown["notice"])
        else:
            need(NONE_CHOSEN if ws.get("choices") else NONE_LISTED)
    elif not row.get("trainable"):
        # Said in the facts slot, the identity's own "not trainable" fact.
        local(f"not trainable: {r.not_trainable_words(row)}")
    elif not drawer:
        # Nothing drawn is dimmed: Stop is not drawn while no job runs.
        view["start"] = view["cont"] = True
    else:
        # The drawer is open: its start's reason is beside it, in its footer.
        why = continue_refusal(mode.get("parent") or {}, ws, operation=operation_of(mode))
        view["resume"] = why is None
        if why:
            local(why)
    view["one_line"] = bool(row) and not view["phrase"]
    return view


def drawer_line(icon: str, text: str = "", phrase: str = "") -> str:
    """A reason line of the drawer's footer: its mark, then the page's words
    (escaped) or a phrase (R-WHY)."""
    return f'<span class="shep-rb-why">{icon}<span>{phrase or r.e(text)}</span></span>'


def _other_workspace(item: Mapping[str, Any], ws: Mapping[str, Any]) -> Optional[str]:
    """Why a listed parent is not the run bar's workspace's (the list was read
    for another workspace than the one selected now), or None."""
    listed = item.get("workspace")
    if listed is None or listed == ws.get("name"):
        return None
    return (f"the run list shows {listed}’s runs, not {ws.get('name')}’s. Refresh the list "
            "(Refresh beside it).")


#: **What the last check refused**, as the session's parent record keeps it
#: (``refused``, `_refusal_kind`): a setting the operator edited or entered
#: (the page's own value check, or the preview's ``invalid_settings``: a
#: setting not read or off the list, a value, a rule across settings, the hop
#: list), the parent changed since its fingerprint was shown (the preview's
#: ``changed``), the parent itself (the plan, its record, the device), or no
#: parent the run list holds (`_parent_path` found none to read).
REFUSED_SETTINGS, REFUSED_CHANGED, REFUSED_PARENT = "settings", "changed", "parent"
REFUSED_UNLISTED = "unlisted"


def _refusal_kind(preview: Mapping[str, Any]) -> Optional[str]:
    """What a refused preview refused (`REFUSED_SETTINGS`, `REFUSED_CHANGED`,
    `REFUSED_PARENT`), or None when it can go ahead."""
    if preview.get("ok"):
        return None
    if preview.get("invalid_settings"):
        return REFUSED_SETTINGS
    return REFUSED_CHANGED if preview.get("changed") else REFUSED_PARENT


def continue_refusal(parent: Mapping[str, Any], ws: Mapping[str, Any], *,
                     operation: str = CONTINUE) -> Optional[str]:
    """Why the drawer's start (Continue Training, or Start branch for the
    `operation` Branch) is disabled for the chosen parent, or None: said
    beside the start, so by its cause and what to do (the skill's §9; the
    B1c review: one sentence blamed the checkpoint for an edit the check
    refused). A refused check by what it refused (`_refusal_kind`): a setting
    the operator edited, to change and check again; the parent changed since
    its fingerprint was shown, with the action for where it was shown
    (`_changed_parent_action`); no checkpoint the run list holds, with what
    to do for where it was chosen; else the parent itself, which the check
    says why. A branch's data is its parent's as a continued run's is
    (BACKLOG 23), so another dataset is refused for both."""
    if not parent.get("chosen"):
        return "choose a checkpoint first."
    other = _other_workspace(parent, ws) if parent.get("source") == CONTINUE_FROM_LIST else None
    if other:
        return other
    refused = parent.get("refused")
    if refused == REFUSED_SETTINGS:
        return "the check refuses a setting you edited. Change it, then check again."
    if refused == REFUSED_CHANGED:
        return (f"the checkpoint changed since it was chosen. "
                f"{_changed_parent_action(parent.get('source'))}")
    if refused == REFUSED_UNLISTED:
        return ("the typed path is not a checkpoint the run list holds. Type one it holds, or "
                "Refresh the list if its run is new." if parent.get("source") == CONTINUE_FROM_PATH
                else "the checkpoint is no longer in the run list. Refresh the list, then "
                     "choose one.")
    if refused:
        return f"the check says this checkpoint cannot be {OPERATION_VERBS[operation][1]}."
    recorded, current = parent.get("fingerprint"), workspace_fingerprint(ws)
    if r.is_digest(recorded) and current and recorded != current:
        return "the parent’s dataset is not this workspace’s current one."
    return None


# =============================================================================
# The error banner (red: a failed run; amber: PyG's slow fallback)
# =============================================================================
def _get_pyg_warning() -> Optional[str]:
    """PyG native-extension fallback warning, probed in this process (cheap
    after its first, logged, probe: `pyg_native_check` caches it)."""
    try:
        from src.utils.pyg_native_check import get_fallback_warning

        return get_fallback_warning()
    except Exception as exc:  # torch stack may be unavailable in this process
        logger.debug("PyG native check unavailable in UI process: %s", exc)
        return None


#: A logging line at ERROR or CRITICAL ("<date> <time> - <logger> - ERROR -
#: <message>", train_model.py's format, or logging's default "ERROR:<logger>:
#: <message>"): its message.
_LOG_ERROR = re.compile(
    r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[,.]\d+)? - \S+ - (?:ERROR|CRITICAL) - (?P<m>\S.*)$"
    r"|^(?:ERROR|CRITICAL):[\w.]*:(?P<d>\S.*)$")
#: The last line of a Python traceback: an exception's (dotted) class name,
#: then ": message" or nothing, not indented, under the traceback's indented
#: lines.
_EXCEPTION_LINE = re.compile(r"^(?:[A-Za-z_]\w*\.)*[A-Z]\w*(?::\s+\S.*)?$")


def last_error_line(lines: Sequence[str]) -> Optional[str]:
    """The last error line a run printed in `lines` (its output tail), or None:
    a logging line at ERROR or CRITICAL (its message), the exception line
    that ends a Python traceback (as printed: the class and the message), or
    the one line a traceback became in the tail (`is_unexpected_output_line`:
    the shared words and the exception's type, which follow the logged
    "Training failed" that only repeats the notice's headline), whichever
    came last. Nothing is guessed from other lines."""
    found = None
    previous = ""
    for line in lines:
        text = line.rstrip()
        logged = _LOG_ERROR.match(text)
        if is_unexpected_output_line(text):
            found = text.strip()
        elif logged:
            found = (logged.group("m") or logged.group("d")).strip()
        elif (text and previous[:1].isspace() and _EXCEPTION_LINE.match(text)):
            found = text
        previous = line
    return found


def _log_where(run: Optional[str], run_dir: Optional[Path]) -> str:
    """Where a failed run's log is, as a Details row's words, said only when it is known: its
    training log (``logs/train_*.json``) named; else that none is there (no log in its
    ``logs/``; or no run directory, as a run refused before it made its run directory leaves
    it). Without `run` or `run_dir` (not known here), ""."""
    if not run or run_dir is None:
        return ""
    try:
        exists = Path(run_dir).is_dir()
    except OSError:
        exists = False
    if not exists:
        return "no run directory, so no log"
    log = training_manager.metrics_log_file(Path(run_dir))
    return f"logs/{log.name}" if log is not None else "no log in its logs/"


def printed_scrub(root: Optional[Path]) -> Callable[[str], str]:
    """**The redaction of a line a run printed, as every page shows it to every
    request** (`redact`: no absolute server path, a path inside the
    workspaces root by its place there; the round's §8: no error shows a
    server's path, as the Diagnosis drawer, the Load step and Test's job card
    redact for every request; the run's own log keeps the whole text), its
    leading indentation kept: `redact` joins whitespace, and a traceback's
    lines and its ``^^^`` markers line up by their indent."""
    def scrub(text: str) -> str:
        text = str(text)
        return text[:len(text) - len(text.lstrip())] + redact(text, root)
    return scrub


#: What the reader can do about a failed run (its notice's next step, LR-D2: the cause and the
#: next step stay in view, the technical part under Details).
FAILED_NEXT = "Read its output under Details, then start again."
#: What the reader can do when the failure has nothing under Details (no further message, output
#: or run): the step that needs none (FAILED-NEXT-1). A process that could not start says its own
#: next step instead (S7-R2: `training_manager.start_failure_words`, after its lead).
FAILED_AGAIN = "Start again."
#: A run slower than it could be (LR-D7: said in place, at Training, in a few words; the
#: footer's "Slower kernels" says it for the site), then what it means for this run.
SLOWER_LEAD = "This training will run slower."
SLOWER_THEN = "Training still runs: PyG's native extensions are missing on this server."


def dismiss_html() -> str:
    """The banner slot's Dismiss, after its notice (`_on_banner_click`)."""
    return ('<button type="button" class="shep-link shep-train-dismiss" data-act="dismiss">'
            'Dismiss</button>')


def _render_error_block(message: str, *, headline: str = "Training failed",
                        run: Optional[str] = None, run_dir: Optional[Path] = None,
                        job: Optional[str] = None) -> str:
    """**A failed run's notice** (`renderers.notice_block`, an error: ✕, red, at body size;
    LR-D7): what happened and its cause in the job's own words, the lead ("Training failed (2 of
    10 epochs completed): …", its first sentence whole), then what the reader can do
    (`FAILED_NEXT`); under its one "Details ›" the technical part: the rest of the job's
    message, the last error line the run printed (`last_error_line`), the run, where its log
    is, and the output's last lines (monospace, escaped). With none of the run's to read (a
    process that could not start), the rest of the message is its next step, said after the
    lead with no "Details ›" (S7-R2), else `FAILED_AGAIN`. The disclosure is kept as the reader
    left it while the notice names the same failed job (`job`, else `run`: `keep_as`); Dismiss
    after it. Every text the run printed goes through the one redaction of a printed line
    (`printed_scrub`), whoever calls, and then is escaped: the redaction reads text, never the
    markup around it."""
    scrub = printed_scrub(workspaces_root()[0])
    first, _sep, tail = str(message).partition("\n\n--- Last output ---\n")
    every = tail.splitlines() if tail else []
    lines = [scrub(line) for line in every[-BANNER_TAIL_LINES:]]
    cause = last_error_line(every)
    lead, rest = r.first_sentence(scrub(first.strip()))
    technical = [(key, r.e(value)) for key, value in (
        ("Last error printed", scrub(cause) if cause else ""),
        ("Run", run or ""), ("Log", _log_where(run, run_dir))) if value]
    if technical or lines:
        rows, then = ([("Message", r.e(rest))] if rest else []) + technical, FAILED_NEXT
    else:
        # Nothing of the run's to read (a process that could not start): the message's own
        # next step follows its lead in the line, never under a "Details ›" said to hold its
        # output (Codex's review of 768e217f, S7-R2); with none, the step that needs none.
        rows, then = [], rest or FAILED_AGAIN
    more = (r.summary_list(rows, classes="shep-nb-kv") if rows else "") + (
        f'<pre class="shep-train-tail">{r.e(chr(10).join(lines))}</pre>' if lines else "")
    notice = {"key": "training_failed", "kind": "error", "live": r.ALERT,
              "summary": f"{headline}: {lead}" if lead else f"{headline}.",
              "action": "", "target": "", "details": (), "ref": ()}
    named = job or run
    said = r.notice_block(notice, consequence=then, go=False, more=more,
                          keep=str(named) if named else "")
    return f'<div class="shep-train-said">{said}{dismiss_html()}</div>'


def _render_warning_block(message: str) -> str:
    """**A slower run's notice** (`renderers.notice_block`, a warning: ▲; LR-D7): what it means
    for this training in a few words (`SLOWER_LEAD`, `SLOWER_THEN`), the probe's whole text,
    through the one redaction of a printed line (`printed_scrub`), under its "Details ›";
    Dismiss after it."""
    scrub = printed_scrub(workspaces_root()[0])
    notice = {"key": "pyg_fallback", "kind": "warn", "live": r.STATUS, "summary": SLOWER_LEAD,
              "action": "", "target": "", "details": (f"Why: {scrub(str(message))}",),
              "ref": ()}
    said = r.notice_block(notice, consequence=SLOWER_THEN, go=False)
    return f'<div class="shep-train-said">{said}{dismiss_html()}</div>'


def _build_error_banner_payload(
    status_info: Mapping[str, Any], pyg_warning: Optional[str], *, run: Optional[str] = None,
    run_dir: Optional[Path] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """``(html, key)`` for the banner, or ``(None, None)`` when nothing must
    show. ``key`` names the content, so a session's dismissal holds until it
    changes (a new or different error shows again). Each block redacts each
    text before it is escaped (`printed_scrub`: no absolute path), for every
    caller."""
    blocks: List[str] = []
    key_parts: List[str] = []
    error_msg = status_info.get("error_message")
    if error_msg:
        # The epochs the run completed, never the epoch it failed in (BACKLOG 117).
        done = _completed_words(status_info)
        headline = f"Training failed ({done})" if done else "Training failed"
        blocks.append(_render_error_block(error_msg, headline=headline, run=run, run_dir=run_dir,
                                          job=status_info.get("job_id")))
        key_parts.append("ERR:" + str(error_msg))
    if pyg_warning:
        blocks.append(_render_warning_block(pyg_warning))
        key_parts.append("PYG:" + str(pyg_warning))
    if not blocks:
        return None, None
    return "".join(blocks), "||".join(key_parts)


# =============================================================================
# The run view
# =============================================================================
def _shown_path(path: Any) -> str:
    """A server path as an operator sees it here, only as the shared
    redaction gives one path (`workspaces.shown_path`; D7): relative to the
    workspaces root when it is inside it (``<workspace>/runs/…``, its names
    whole), and any other absolute path as "a path outside the workspaces
    root", never the path itself."""
    return shown_path(path, workspaces_root()[0])


def _snapshot_sentence(snapshot: Optional[Dict[str, Any]]) -> str:
    """Where a run can be continued from, in one sentence (contract M3a); the
    checkpoint named relative to the workspaces root."""
    if not snapshot:
        return "No checkpoint was saved, so nothing can be continued."
    shown = _shown_path(snapshot.get("checkpoint", ""))
    if not snapshot.get("readable", True):
        return f"The latest checkpoint {shown} cannot be read ({snapshot.get('reason')})."
    epoch, target = snapshot.get("completed_epochs"), snapshot.get("target_epochs")
    where = f"epoch {epoch} of {target}" if target else f"epoch {epoch}"
    end = snapshot.get("end")
    if end == "finished":
        return f"Finished ({where}): {shown}. To train further, use Continue…"
    if end == "stopped_early":
        return f"Stopped early at {where} ({snapshot.get('stop_reason')}). It cannot be continued."
    label = "Paused at" if end == "paused" else "Latest resumable checkpoint:"
    return f"{label} {where}, {shown}."


class RunRef(Dict[str, Any]):
    """A run the view can show: ``id`` (what the chart's token, its server
    functions and the Viewing select name it by: ``<workspace>/<arch>/<run>``,
    `resolve_run`'s ids), ``label`` ("gatv2/<run>"), ``path``, ``workspace``,
    ``job`` (True for the run the job runner started last, the run bar's
    training job) and ``latest`` (True for its workspace's latest listed run,
    when it is not that job's)."""


def workspace_of_run(run_dir: Any) -> Optional[str]:
    """The listed workspace a run directory is inside, by the name the server
    lists it under, or None (one listing of the root: `resolve_workspaces`)."""
    from src.api.services.server_lists import ServerListRefused, resolve_workspaces

    try:
        directories = resolve_workspaces()
    except ServerListRefused:
        return None
    try:
        resolved = Path(run_dir).resolve()
    except OSError:
        resolved = Path(run_dir)
    return next((listed for listed, directory in directories.items()
                 if directory in resolved.parents), None)


def _runner_run(status: Mapping[str, Any], cache: Dict[str, Any]) -> Optional[RunRef]:
    """The run of the training job `status` names (its own ``run_dir``: a job
    started since the status was read never lends it its run; BACKLOG 117),
    named by its listed workspace (``<workspace>/<arch>/<run>``) or, when the
    workspace is not listed, by its job (``job:<id>``); None for a job with no
    run directory (its process could not start). The workspace's name is
    looked up once per run and session (`workspace_of_run`)."""
    run_dir = status.get("run_dir")
    if not run_dir or (status.get("status") or "idle") == "idle":
        return None
    key = str(run_dir)
    named = cache.get("runner_ws")
    if not named or named[0] != key:
        named = (key, workspace_of_run(run_dir))
        cache["runner_ws"] = named
    arch = Path(run_dir).parent.name
    label = f"{arch}/{Path(run_dir).name}"
    run_id = f"{named[1]}/{label}" if named[1] else f"job:{status.get('job_id')}"
    return RunRef(id=run_id, label=label, path=Path(run_dir), workspace=named[1], job=True,
                  latest=False)


def _runs_of(ws: Mapping[str, Any], cache: Dict[str, Any]) -> List[str]:
    """The run bar's workspace's runs ("<arch>/<run>", latest first): first
    as its selection read them, then listed again at most every
    `LATEST_READ_SECONDS` per session, so a run started elsewhere (the CLI,
    the API, another browser) is offered and shown once it writes a
    checkpoint, while the page stays open."""
    name = ws.get("name")
    if not name:
        return []
    now = datetime.now().timestamp()
    held = cache.get("runs")
    if held and held[0] == name and now - held[1] < LATEST_READ_SECONDS:
        return list(held[2])
    if held and held[0] == name:
        from src.api.services.server_lists import ServerListRefused

        try:
            runs = _listed_runs(_workspace_path(name))
        except ServerListRefused:
            runs = []
    else:
        runs = list(ws.get("runs") or [])
    cache["runs"] = [name, now, runs]
    return list(runs)


def _listed_run(ws: Mapping[str, Any], label: str, runs: Sequence[str]) -> Optional[RunRef]:
    """The run bar's workspace's run `label` ("<arch>/<run>"), as the server
    finds it again (`resolve_run`), or None when it is no longer listed."""
    name = ws.get("name")
    path = resolve_run(f"{name}/{label}") if name else None
    if path is None:
        return None
    return RunRef(id=f"{name}/{label}", label=label, path=path, workspace=name, job=False,
                  latest=bool(runs) and runs[0] == label)


def _current_run(status: Mapping[str, Any], ws: Mapping[str, Any],
                 cache: Dict[str, Any]) -> Optional[RunRef]:
    """The run the view follows unless the session chose another: the run
    the job runner started last (a Fine-tune child included), or, before any
    since the server started, the run bar's workspace's latest run."""
    runner = _runner_run(status, cache)
    if runner is not None:
        return runner
    runs = _runs_of(ws, cache)
    return _listed_run(ws, runs[0], runs) if runs else None


def _job_id(status: Mapping[str, Any]) -> Optional[str]:
    """The training job the run bar shows (None before any since the server
    started)."""
    return status.get("job_id") if (status.get("status") or "idle") != "idle" else None


def _chosen_run(viewing: Optional[Mapping[str, Any]], status: Mapping[str, Any],
                ws: Mapping[str, Any]) -> Optional[str]:
    """The run id the session chose in the Viewing select (`_on_view_run`),
    while the choice holds: made for the run bar's workspace of now, with no
    training job started since (a job started is shown as it starts, from
    this page or any other entry); else None, and the view follows the run
    it would show without a choice (`_current_run`). The choice is compared
    with the workspace shown now, not ended by another shown in between: back
    on the workspace it was made for, with no job started since, it is shown
    again (only `_on_view_run` writes it)."""
    viewing = viewing or {}
    run = viewing.get("run")
    if not isinstance(run, str) or not run:
        return None
    if viewing.get("ws") != ws.get("name") or viewing.get("job") != _job_id(status):
        return None
    return run


def viewed_run(viewing: Optional[Mapping[str, Any]], status: Mapping[str, Any],
               ws: Mapping[str, Any], cache: Dict[str, Any]) -> Optional[RunRef]:
    """**The run the view shows**: the session's choice while it holds
    (`_chosen_run`) and its run is still listed (or is the job runner's),
    else the run it follows (`_current_run`). Only the view's pieces are drawn
    from it: the header, the chart token and Export CSV; the run bar and its
    status pill are always the training job's."""
    chosen = _chosen_run(viewing, status, ws)
    if chosen is not None:
        runner = _runner_run(status, cache)
        if runner is not None and chosen == runner["id"]:
            return runner
        prefix = f"{ws.get('name')}/"
        if chosen.startswith(prefix):
            ref = _listed_run(ws, chosen[len(prefix):], _runs_of(ws, cache))
            if ref is not None:
                return ref
    return _current_run(status, ws, cache)


def view_choices(ws: Mapping[str, Any], runs: Sequence[str],
                 run: Optional[RunRef]) -> List[Tuple[str, str]]:
    """The Viewing select's options: the run bar's workspace's runs, latest
    first, each named by the one rule of a run's option (`model_list.run_options`:
    short, name first) and valued by its full id; the run shown first when it
    is not among them (the training job's run before it is listed, or in a
    workspace the run bar no longer shows)."""
    entries: Dict[str, Tuple[str, str]] = {}
    if run is not None and run["id"] not in {f"{ws.get('name')}/{label}" for label in runs}:
        entries[run["id"]] = tuple(str(run["label"]).split("/", 1))
    for label in runs:
        entries[f"{ws.get('name')}/{label}"] = tuple(label.split("/", 1))
    return _model_list().run_options(entries)


#: How the run viewed stands to the run bar's training job (`view_relation`):
#: said once, beside the Viewing select; the run bar and its pill always show
#: the job.
RELATION_RUNNING = "the running job"
RELATION_LAST_JOB = "the last job"
RELATION_PAST_WHILE = "a past run, while another runs"
RELATION_LATEST = "the latest run"
RELATION_PAST = "a past run"


def view_relation(run: RunRef, live: bool) -> str:
    """How the run viewed stands to the training job: it is the running job,
    or the last job once that ended; another run is a past run, said "while
    another runs" while a job runs, else "the latest run" when it is its
    workspace's latest."""
    if run.get("job"):
        return RELATION_RUNNING if live else RELATION_LAST_JOB
    if live:
        return RELATION_PAST_WHILE
    return RELATION_LATEST if run.get("latest") else RELATION_PAST


def resolve_run(run_id: Any) -> Optional[Path]:
    """The directory of the run the server lists as `run_id`, or None: a
    listed workspace's run, found by listing its ``runs/`` and then the
    directory of that name again (names compared, never joined onto a path,
    so ``.`` or ``..`` names nothing), inside that workspace, whatever the
    directory's name (the listing reads every one); or ``job:<id>``, the job
    runner's latest training job."""
    if not isinstance(run_id, str) or len(run_id) > 400:
        return None
    if run_id.startswith("job:"):
        if training_manager.get_job_status_word("training") == "idle":
            return None
        # The job and its run from one status (BACKLOG 117).
        status = training_manager.get_status()
        job_id, run_dir = status.get("job_id"), status.get("run_dir")
        return Path(run_dir) if job_id and run_dir and run_id == f"job:{job_id}" else None
    parts = run_id.split("/")
    if len(parts) != 3 or not all(parts):
        return None
    workspace, arch, run = parts
    from src.api.services.server_lists import ServerListRefused, resolve_workspace
    from src.utils.checkpoint_paths import RUNS_DIRNAME

    try:
        directory = resolve_workspace(workspace)
        layouts = [entry for entry in (directory / RUNS_DIRNAME).iterdir() if entry.name == arch]
        entries = list(layouts[0].iterdir()) if layouts else []
    except (ServerListRefused, OSError):
        return None
    for entry in entries:
        if entry.name != run:
            continue
        try:
            resolved = entry.resolve()
            inside = directory in resolved.parents and resolved.is_dir()
        except OSError:
            inside = False
        return entry if inside else None
    return None


def _snapshot_for(run: RunRef, cache: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The run's latest saved state (`TrainingManager.latest_snapshot`, which
    reads the file `checkpoint_paths.latest_saved` names: its ``last.pt``,
    else the newest file it kept), read again only when that file changed
    since this session last read it. A run that kept only a ``best.pt`` is
    read from it: its header names the dataset that file records (B69)."""
    from src.utils.checkpoint_paths import latest_saved

    last = latest_saved(run["path"])
    try:
        stat = last.stat() if last is not None else None
        key = [str(last), stat.st_mtime_ns, stat.st_size] if stat else [str(last), None, None]
    except OSError:
        key = [str(last), None, None]
    held = cache.get("snapshot")
    if held and held[0] == key:
        return held[1]
    snapshot = training_manager.latest_snapshot(run["path"]) if key[1] is not None else None
    cache["snapshot"] = [key, snapshot]
    return snapshot


def _used_while_live(run: RunRef, cache: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """While the job runner's run is live: only what the run view's header
    needs, the dataset fingerprint the run records. It is fixed for a run, so
    it is read from the run's first saved state once per run and session and
    then kept (``last.pt`` is rewritten every epoch and read whole); the live
    snapshot sentence names the newest file without reading it."""
    held = cache.get("used")
    if held and held[0] == run["id"]:
        return {"readable": True, "dataset_fingerprint": held[1]}
    snapshot = _snapshot_for(run, cache)
    if snapshot and snapshot.get("readable", True):
        cache["used"] = [run["id"], snapshot.get("dataset_fingerprint")]
    return snapshot


def _newest_checkpoint(run_dir: Path) -> Optional[Path]:
    """The newest checkpoint file of a run, by its time (nothing is read)."""
    from src.utils.checkpoint_paths import run_checkpoints

    best, when = None, -1.0
    for path in run_checkpoints(run_dir):
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if mtime > when:
            best, when = path, mtime
    return best


def _dataset_relation(ws: Mapping[str, Any], *, operator: bool,
                      snapshot: Optional[Mapping[str, Any]], live: bool) -> Tuple[str, str]:
    """How the run's recorded dataset stands to the run bar's: ``(tag, row)``,
    the header's short tag (always shown: a mismatch, a missing record or a
    refusal changes what the curves mean) and the Details row: the
    fingerprint itself where it is not the run bar's, "same as the run bar"
    where it is (R-41: the run bar shows it, with its Copy). Reading it opens
    the run's checkpoint: an operator's only."""
    if not operator:
        return (f'<span class="shep-tag shep-tag-grey">{LOCK_ICON} dataset not shown · operator '
                'control</span>',
                '<span class="shep-muted">not shown: reading the checkpoint is an operator '
                'control</span>')
    if snapshot is None:
        words = "recorded at the first checkpoint" if live else "not recorded (no checkpoint)"
        return f'<span class="shep-muted">dataset {words}</span>', f'<span class="shep-muted">{words}</span>'
    if not snapshot.get("readable", True):
        return (r.warn_chip("checkpoint cannot be read"),
                '<span class="shep-muted">not read (the checkpoint cannot be read)</span>')
    recorded, current = snapshot.get("dataset_fingerprint"), workspace_fingerprint(ws)
    row = r.fingerprint_value(recorded, digits=ws.get("digits") or r.SHORT_HEX,
                              what="dataset fingerprint")
    # The skill's §6: "not recorded" only when the run recorded none; a run
    # that recorded one beside a run-bar dataset without a fingerprint cannot
    # be compared, which is another state.
    if not r.is_digest(recorded):
        return r.status_mark("neutral", f"dataset {r.NOT_RECORDED.lower()}"), row
    if not current:
        return (r.status_mark("neutral", f"dataset {r.CANNOT_BE_VERIFIED.lower()}: the run "
                                         "bar's dataset has no fingerprint"), row)
    if recorded == current:
        # A normal state, so quiet (R-57; the skill's §6): the mark and its
        # word, no tag; the fingerprint is the run bar's, named there once.
        return r.status_mark("ok", "same dataset as the run bar"), "same as the run bar"
    return r.warn_chip("not the selected dataset"), row


def _in_run(path: Any, folder: Path) -> str:
    """A file of a run by its place in the run's folder ("checkpoints/last.pt",
    "logs/train_20261116_204731.json"), which the run details name once in
    their own row (R-41: the folder was said twice); a file outside it by the
    shared redaction (`_shown_path`)."""
    try:
        return Path(path).relative_to(folder).as_posix()
    except (TypeError, ValueError):
        return _shown_path(path)


#: The icon before "the run continued from" (or branched from) in the run
#: view's header: an arrow from a parent, drawn in the text's colour.
_FROM_ICON = ('<svg class="shep-rv-from-ic" width="14" height="14" viewBox="0 0 16 16" '
              'aria-hidden="true" focusable="false"><path d="M4 2.5V8a3 3 0 0 0 3 3h5.5" '
              'fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M9.5 8l3 3-3 3" '
              'fill="none" stroke="currentColor" stroke-width="1.6"/></svg>')


def run_head_html(run: Optional[RunRef], ws: Mapping[str, Any], *, operator: bool,
                  snapshot: Optional[Mapping[str, Any]], live: bool = False,
                  relation: Optional[str] = None, state: str = "",
                  continuing: Optional[str] = None, operation: str = CONTINUE) -> str:
    """The run view's header, beside its Viewing select (which names the run,
    short and name first: `view_choices`), one line where it fits: how the
    run viewed stands to the training job (`relation`, `view_relation`'s
    words; the run bar and its pill always show that job), how its recorded
    dataset stands to the run bar's (`_dataset_relation`), while Continue… is
    open with a listed checkpoint chosen whether this is the run continued
    (or, for the drawer's `operation` Branch, branched) from (`continuing`,
    its "<architecture>/<run>": the drawer's parent and the run viewed are
    different runs unless chosen so), the run's state
    (`state`, `run_snapshot_html`), and Details ›. The rest, read less often,
    is in Details, a summary list with no help bubble of its own (R-41): the
    run's folder, named once, its checkpoint and log by their place in it,
    the checkpoint's model fingerprint (12 hex digits with Copy), the dataset
    it used (or "same as the run bar"), and its workspace when it is not the
    run bar's. `live`: the run viewed is the training job, running (its newest
    checkpoint, rewritten each epoch, is named without its fingerprint). With
    no run, nothing: the chart region says what will appear and how
    (`NO_RUN_YET`, `NO_RUN_YET_READ_ONLY`)."""
    if run is None:
        return ""
    label = str(run["label"])
    tag, used = _dataset_relation(ws, operator=operator, snapshot=snapshot, live=live)
    said = f'<span class="shep-rv-rel">{r.e(relation)}</span>' if relation else ""
    if continuing:
        done = OPERATION_VERBS[operation][1]
        # A relation, not a state to watch and not a link (R-57): plain grey
        # text, the run continued from led by its icon.
        said += (f'<span class="shep-rv-from">{_FROM_ICON}the run {done} from</span>'
                 if continuing == label else
                 f'<span class="shep-rv-from">not the run {done} from</span>')
    folder = Path(run["path"])
    rows = [("Run folder", f"<code>{r.e(_shown_path(folder))}</code>")]
    if run.get("workspace") and run.get("workspace") != ws.get("name"):
        # Said here only when it is not the run bar's (which names its own).
        rows.append(("Workspace", r.e(run["workspace"])))
    if operator:
        if live:
            newest = _newest_checkpoint(folder)
            rows.append(("Newest checkpoint", f"<code>{r.e(_in_run(newest, folder))}</code>"
                         if newest else '<span class="shep-muted">none written yet</span>'))
        elif snapshot and snapshot.get("checkpoint"):
            rows.append(("Checkpoint",
                         f"<code>{r.e(_in_run(snapshot['checkpoint'], folder))}</code>"))
            if r.is_digest(snapshot.get("sha256")):
                rows.append(("Model fingerprint",
                             r.fingerprint_value(snapshot["sha256"], what="model fingerprint")))
    log = training_manager.metrics_log_file(folder)
    rows.append(("Logs", f"<code>{r.e(_in_run(log, folder))}</code>" if log else
                 f'<span class="shep-muted">{"none written yet" if live else "none written"}'
                 '</span>'))
    rows.append(("Dataset used", used))
    details = ('<button type="button" class="shep-link shep-rv-details" data-act="details" '
               'aria-expanded="false" aria-controls="shep-train-run-details">Details ›</button>'
               '<div class="shep-pop shep-rv-pop" id="shep-train-run-details" role="dialog" '
               'aria-label="Run details" hidden><div class="shep-pop-hd"><b>Run details</b>'
               '<button type="button" class="shep-pop-x" data-act="close" '
               f'aria-label="Close the run details">×</button></div>{r.summary_list(rows)}'
               '</div>')
    # Its popover stays as the reader left it while the header shows this run.
    return (f'<div class="shep-rv-hd"{r.keep_as(run.get("id") or label)}>{said}{tag}{state}'
            f'<span class="shep-rv-tools">{details}</span></div>')


def _epochs_done(snapshot: Mapping[str, Any]) -> str:
    """"195 of 1000 epochs completed" from a snapshot's progress record, the
    unit's number by the total ("1 of 1 epoch completed"); with no total, the
    one epoch words of every page (`renderers.epoch_words`: "1 epoch
    completed", "epochs not recorded" for a file that records none)."""
    done, target = snapshot.get("completed_epochs"), snapshot.get("target_epochs")
    if target and isinstance(done, int) and not isinstance(done, bool):
        return f"{done} of {target} epoch{'' if target == 1 else 's'} completed"
    return r.epoch_words({"completed_epochs": done})


def _state(text: str) -> str:
    return f'<span class="shep-rv-snap">{text}</span>'


def run_snapshot_html(run: Optional[RunRef], status: Mapping[str, Any], *, operator: bool,
                      snapshot: Optional[Mapping[str, Any]], drawer: bool = False) -> str:
    """The run's state in a few words, in the header's line (`run_head_html`;
    the space it took as a row of its own went to the charts): how far it got
    and whether it can be continued, for an operator from its checkpoint's
    record; for a read-only request its state and that the rest is an
    operator's. The training job's state (`status`) is said only of the job's
    own run; a past run's is its checkpoint's. The checkpoint's and the logs'
    paths are in the header's Details. With no run, nothing.

    At most one " · " (the WebUI skill §5; B72: "Finished · 1 of 1 epochs
    completed · to train further, use Continue…"): the state and how far it
    got, then a sentence. A finished run points to Continue… only while the
    Continue drawer is closed (`drawer`: open, its button is hidden and the
    drawer is the next step itself).

    A snapshot read from a file other than the run's ``last.pt`` (its last
    save gone: `checkpoint_paths.latest_saved`'s fallback) is that file's
    state, not the run's, so the line names the file first ("best.pt: 2 of 4
    epochs completed · can be continued"; the T06 review: a best.pt saved at
    epoch 2 read as the state of a run that trained 4)."""
    if run is None:
        return ""
    s = (status.get("status") or "idle") if run.get("job") else "past"
    live = s in ("running", "stopping")
    try:
        exists = Path(run["path"]).is_dir()
    except OSError:
        exists = False
    ended = pill_state(status)[1].split(" · ")[0].capitalize()
    if not exists and not live:
        # A run refused before it made its run directory (e.g. "--device
        # auto requires CUDA" on a host without it): there is no
        # checkpoint and no log to point to (for any request: a directory's
        # existence is not checkpoint inspection).
        state = (f"{ended} ({_epochs(status)}). " if _epochs(status) else f"{ended}. ") \
            if s in ("completed", "stopped", "failed") else ""
        return _state(f'{r.e(state)}No run directory exists for this run, so it has no '
                      'checkpoint and no log.')
    if live:
        epochs = _epochs(status)
        return _state(f'Running{" · " + r.e(epochs) if epochs else ""}')
    if not operator:
        # An ended job's state word, with its count when its record holds one
        # ("Failed. Checkpoint …" when it completed none; fix round 2, N3).
        state = ((f"{ended} · {_epochs(status)}. " if _epochs(status) else f"{ended}. ")
                 if s in ("completed", "stopped", "failed") else "")
        return _state(f'{r.e(state)}{"Checkpoint" if state else "checkpoint"} details are an '
                      'operator control')
    if not snapshot:
        return _state("No checkpoint saved, so nothing can be continued")
    if not snapshot.get("readable", True):
        return _state(f'The latest checkpoint cannot be read ({r.e(snapshot.get("reason"))})')
    end = snapshot.get("end")
    if end == "finished":
        line = f"Finished · {_epochs_done(snapshot)}" + (
            "" if drawer else ". To train further, use Continue…")
    elif end == "stopped_early":
        reason = snapshot.get("stop_reason")
        line = (f"Stopped early{f' ({reason})' if reason else ''} · {_epochs_done(snapshot)}. "
                "It cannot be continued.")
    else:
        line = _epochs_done(snapshot) + (" · can be continued" if snapshot.get("resumable", True)
                                         else "")
    source = Path(str(snapshot.get("checkpoint") or "")).name
    return _state(r.e(f"{source}: {line}" if source and source != "last.pt" else line))


# =============================================================================
# The charts: data from the run's metrics log (the server function)
# =============================================================================
#: The four charts, in figure order (2×2): Loss, the Trainer's validation
#: figure ("mrr") and its companions ("hits"), the learning rate. The ids stay
#: whatever the run's kind; the middle two take their titles and series from
#: `VALIDATION_CHARTS`.
CHART_TITLES = {
    "loss": "Loss",
    "lr": "Learning rate (log scale)",
}
#: The four charts' one epoch axis, labelled once under the grid
#: (`charts.figure_payload`'s ``x_label``; R-54: each bottom chart said it).
SHARED_AXIS = "Epoch (shared axis)"
#: The validation loss a run's log may hold, the Loss chart's second series:
#: a task model's ``val_loss``, a base's ``val_lp_loss``.
VALIDATION_LOSS_KEYS = ("val_loss", "val_lp_loss")
_POOLED_TOP = re.compile(r"^val_pooled_top(\d+)$")
#: The middle two charts by the run's kind, read from the keys its validation
#: log holds (`validation_kind`): ``(the figure's title, its series, the
#: companions' title, theirs)``, each series ``(label, key)``; the companions
#: by cut-off are filled from the log (`_k_series`). A run that has logged no
#: validation yet is "none": its two charts wait, titled by what they will
#: show for any run. A log whose validation holds its loss alone is "loss":
#: its two charts are titled as for "none" and say the run logs only its loss
#: (B69: they read the generic "No other figure charted"). A log with
#: validation entries but neither stage's figure nor its loss alone is
#: "other": its two charts say no other figure is charted and that Export CSV
#: has every one, and draw no series; its Loss chart, learning rate and
#: Export CSV (every key) are as for any run.
VALIDATION_CHARTS = {
    "base": ("LP accuracy (validation, Trainer)", (("LP accuracy", "val_lp_accuracy"),),
             "ROC-AUC and AP (validation, Trainer)",
             (("ROC-AUC", "val_lp_roc_auc"), ("AP", "val_lp_average_precision"))),
    "finetune": ("Pooled MRR (validation, Trainer)", (("pooled MRR", "val_pooled_mrr"),),
                 "Pooled top-k (validation, Trainer)", _POOLED_TOP),
    "other": ("No other figure charted: Export CSV has every logged figure", (),
              "No further figure charted", ()),
    "loss": ("Validation figure (Trainer)", (), "More validation figures (Trainer)", ()),
    "none": ("Validation figure (Trainer)", (), "More validation figures (Trainer)", ()),
}
#: **A chart left with one series draws no legend key** (R-54; the charts
#: module's `keyed`), so its title names that series where the chart's own
#: title would not: the Loss chart of a run that logs only its training loss
#: (a task model's) "Loss (train)" (the T06 review: its key said "train"), and
#: the companions with one of theirs logged, "ROC-AUC (validation, Trainer)",
#: "Pooled top-10 (validation, Trainer)". The Trainer's figure and the
#: learning rate are one series their titles name.
ONE_SERIES_TITLES = {
    "loss": "Loss ({})",
    "base": "{} (validation, Trainer)",
    "finetune": "Pooled {} (validation, Trainer)",
}


def validation_kind(validation: Sequence[Mapping[str, Any]]) -> str:
    """Which run a validation log is, by its keys: "finetune" (pooled MRR),
    "base" (LP accuracy), "loss" for validation entries holding only its
    loss (`VALIDATION_LOSS_KEYS`, beside their epoch and time), "other" for
    entries holding none of these (no figure this build charts there), or
    "none" before the first validation."""
    keys = {str(key) for entry in validation for key in entry}
    if "val_pooled_mrr" in keys:
        return "finetune"
    if "val_lp_accuracy" in keys:
        return "base"
    figures = keys - {"epoch", "timestamp"}
    if figures and figures <= set(VALIDATION_LOSS_KEYS):
        return "loss"
    return "other" if keys - {"epoch"} else "none"


def _k_series(validation: Sequence[Mapping[str, Any]], pattern: Any, words: str
              ) -> List[Tuple[str, str]]:
    """Every cut-off k the log names by `pattern`, in order, as ``(label,
    key)``: "top-1", "top-10"."""
    found = {}
    for entry in validation:
        for key in entry:
            match = pattern.match(str(key))
            if match:
                found[int(match.group(1))] = str(key)
    return [(f"{words}{k}", found[k]) for k in sorted(found)]


def _by_epoch(entries: Sequence[Mapping[str, Any]], *keys: str) -> Dict[int, Any]:
    """{1-indexed epoch: the first of `keys` an entry has} (epochs in the log
    are 0-indexed; the status and the charts count from 1)."""
    out: Dict[int, Any] = {}
    for entry in entries:
        epoch = entry.get("epoch") if isinstance(entry, Mapping) else None
        if not isinstance(epoch, int) or isinstance(epoch, bool):
            continue
        for key in keys:
            if entry.get(key) is not None:
                out[epoch + 1] = entry.get(key)
                break
    return out


def _has_value(values: Sequence[Any]) -> bool:
    return any(charts.rounded(v) is not None for v in values)


#: A chart's own line when it has nothing to draw, in place of its plot
#: (BACKLOG 69: it kept its whole height, an axis label alone under an empty
#: box; the epoch label is the figure's since R-54), by cause: before the running job's first validation,
#: what its two validation charts will draw and when; a run that ended with
#: no validation logged (stopped or failed before its first, or validating
#: less often than it trained), that it logged none; a figure this run's log
#: does not hold, that it is not recorded there. The whole figure's line,
#: when no chart has anything, is the chart region's (`_chart_token`,
#: `training_chart_series`).
WAITING_FOR_VALIDATION = "Drawn once the run logs its first validation."
NO_VALIDATION_LOGGED = "This run logged no validation."
NOT_IN_THE_LOG = f"{r.NOT_RECORDED} in this run’s log."
#: A run whose validation logs only its loss (`validation_kind` "loss"): its
#: Trainer figure's chart says so and where the loss is drawn; the chart of
#: its companions, that they are not in its log (`NOT_IN_THE_LOG`).
LOSS_ONLY_LOGGED = "This run logs only its loss: the Loss chart draws it."


def training_charts(history: Mapping[str, Any], *, live: bool = False) -> List[Dict[str, Any]]:
    """The four chart specs from a metrics history (`get_metrics_history`):
    Loss (train, and validation where the run logs one: ``val_loss``, a
    base's ``val_lp_loss``), the Trainer's validation figure and its
    companions as the run's kind logs them (`VALIDATION_CHARTS`: a base's LP
    accuracy, then its ROC-AUC and AP; a task model's pooled MRR, then its
    pooled top-k; for a log holding neither, titles that say no figure is
    charted), and the learning rate on a log axis. A series with no value yet
    is left out, so no chart draws a figure the run does not log; a chart
    left with none says why in its own line (`WAITING_FOR_VALIDATION` while
    the run is `live`, the training job's run still logging, else
    `NO_VALIDATION_LOGGED`; `LOSS_ONLY_LOGGED` for a log whose validation is
    its loss alone; `NOT_IN_THE_LOG`; the generic state's titles say it
    themselves). A chart left with one series, which draws no legend key, is
    titled by it where its own title is not (`ONE_SERIES_TITLES`). Their
    shared epoch axis is labelled once, by the figure
    (`training_chart_series`)."""
    train = [e for e in history.get("train") or [] if isinstance(e, Mapping)]
    val = [e for e in history.get("validation") or [] if isinstance(e, Mapping)]
    specs = []

    def spec(chart_id, title, columns, *, y_scale="linear", empty=NOT_IN_THE_LOG, one=None):
        epochs = sorted(set().union(*[set(c) for _label, c in columns])) if columns else []
        series = [(label, [col.get(x) for x in epochs]) for label, col in columns]
        series = [(label, values) for label, values in series if _has_value(values)]
        if one and len(series) == 1:
            title = one.format(series[0][0])
        return charts.chart_spec(chart_id, title, epochs if series else [],
                                 series, y_scale=y_scale, empty=None if series else empty)

    def columns(pairs):
        return [(label, _by_epoch(val, key)) for label, key in pairs]

    kind = validation_kind(val)
    figure_title, figure, others_title, others = VALIDATION_CHARTS[kind]
    if not isinstance(others, tuple):
        others = _k_series(val, others, "top-")
    waiting = {"none": WAITING_FOR_VALIDATION if live else NO_VALIDATION_LOGGED,
               "loss": LOSS_ONLY_LOGGED, "other": None}.get(kind, NOT_IN_THE_LOG)
    specs.append(spec("loss", CHART_TITLES["loss"],
                      [("train", _by_epoch(train, "total", "train_loss")),
                       ("validation", _by_epoch(val, *VALIDATION_LOSS_KEYS))],
                      one=ONE_SERIES_TITLES["loss"]))
    specs.append(spec("mrr", figure_title, columns(figure), empty=waiting))
    specs.append(spec("hits", others_title, columns(others),
                      empty=NOT_IN_THE_LOG if kind == "loss" else waiting,
                      one=ONE_SERIES_TITLES.get(kind)))
    specs.append(spec("lr", CHART_TITLES["lr"],
                      [("learning rate", _by_epoch(train, "learning_rate"))], y_scale="log"))
    return specs


def _rows(history: Mapping[str, Any]) -> int:
    return len(history.get("train") or []) + len(history.get("validation") or [])


#: **The chart region's line when it has nothing to draw**, by cause (the
#: skill's §9: what will appear and the next step, one action at most): no
#: run yet in the run bar's workspace (its next step said to an operator, and
#: who takes it to a read-only request, whose Start is locked); the training
#: job's run before its first epoch is logged; a run that ended without
#: logging one, or without making its run directory (refused first); a run the
#: server no longer lists.
NO_RUN_YET = ("No run in this workspace yet: its curves appear here after its first epoch. "
              "Start one with ▸ Start.")
NO_RUN_YET_READ_ONLY = ("No run in this workspace yet: its curves appear here after its first "
                        "epoch. An operator starts one with ▸ Start.")
WAITING_FOR_EPOCH = "No epoch logged yet: the curves appear here when the run’s first epoch ends."
NO_EPOCH_LOGGED = "This run logged no epoch, so it has no curves: choose another run in Viewing."
NO_RUN_DIR_ENDED = ("This run has no run directory, so it logged no epoch: choose another run "
                    "in Viewing.")
NO_LONGER_LISTED = "This run is no longer listed: choose another run in Viewing."
#: **The run view with no run because the run bar has no dataset** (L8 §2.3):
#: what will appear, never the cause, which the run bar's facts slot says
#: once with its next step (the workspaces folder's notice, none listed, none
#: chosen), and never a pointer to it ("see above": it may have scrolled away).
NO_RUN_TO_SHOW = "No run to show yet: a run’s curves appear here after its first epoch."


def no_run_words(ws: Optional[Mapping[str, Any]], *, operator: bool) -> str:
    """What the run view says with no run to show (the skill's §9: what will
    appear): with no dataset chosen, `NO_RUN_TO_SHOW` whatever the cause (the
    run bar's facts slot says it); else no run in the dataset yet
    (`NO_RUN_YET`, to a read-only request `NO_RUN_YET_READ_ONLY`)."""
    if not (ws or {}).get("row"):
        return NO_RUN_TO_SHOW
    return NO_RUN_YET if operator else NO_RUN_YET_READ_ONLY


def _logging_now(path: Path) -> bool:
    """Whether `path` is the run of the training job, running now (its log
    still grows)."""
    if training_manager.get_job_status_word("training") not in ("running", "stopping"):
        return False
    try:
        return training_manager.run_dir is not None and \
            Path(training_manager.run_dir).resolve() == Path(path).resolve()
    except OSError:
        return False


def training_chart_series(data: Any) -> Dict[str, Any]:
    """The chart component's server function: the figure for the run its
    token names, if the server lists that run (`resolve_run`; never a path),
    read from the run's metrics log; when it logged no epoch, the region's
    line says whether one is still to come (`WAITING_FOR_EPOCH`) or not
    (`NO_EPOCH_LOGGED`), and so do its validation charts before a first
    validation (`training_charts`). Not an operator control: the metrics log is not
    checkpoint inspection."""
    t = charts.token_from(data)
    run_id = t.get("run")
    path = resolve_run(run_id)
    if path is None:
        return charts.figure_payload(None, 0, [], empty=NO_LONGER_LISTED)
    history = training_manager.get_metrics_history(path)
    live = _logging_now(path)
    return charts.figure_payload(run_id, _rows(history), training_charts(history, live=live),
                                 empty=WAITING_FOR_EPOCH if live else NO_EPOCH_LOGGED,
                                 x_label=SHARED_AXIS)


def _metrics_csv_text(history: Mapping[str, Any]) -> str:
    """Every metric the log holds, one row per entry and split (epochs from 1)."""
    train = [e for e in history.get("train") or [] if isinstance(e, Mapping)]
    val = [e for e in history.get("validation") or [] if isinstance(e, Mapping)]
    keys = sorted({k for entry in train + val for k in entry} - {"epoch"})
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=["epoch", "split", *keys], extrasaction="ignore",
                            lineterminator="\n")
    writer.writeheader()
    for split, entries in (("train", train), ("validation", val)):
        for entry in entries:
            row = {k: entry.get(k, "") for k in keys}
            epoch = entry.get("epoch")
            row["epoch"] = epoch + 1 if isinstance(epoch, int) and not isinstance(epoch, bool) else ""
            row["split"] = split
            writer.writerow(row)
    return out.getvalue()


def training_chart_csv(data: Any) -> Dict[str, Any]:
    """Export CSV, the component's second server function: the run's whole
    metrics log as CSV text, which the browser saves (no file is written on
    the server)."""
    t = charts.token_from(data)
    run_id = t.get("run")
    path = resolve_run(run_id)
    if path is None:
        return {"filename": None, "csv": ""}
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(run_id).split("/", 1)[-1])
    return {"filename": f"training_metrics_{name}.csv",
            "csv": _metrics_csv_text(training_manager.get_metrics_history(path))}


def _chart_token(run: Optional[RunRef], cache: Dict[str, Any], *,
                 operator: bool, live: bool = False,
                 ws: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The component's token for the run viewed: its id and how many rows its
    metrics log holds, counted again only when the log file changed (a stat).
    No run, and a run whose directory does not exist, are not asked for (the
    component would say "no longer listed" of a run that was never listed):
    the token's line says why there is nothing and what comes next, by its
    cause (`no_run_words`, from the run bar's workspace `ws`: no workspaces
    folder, no dataset listed or chosen, then `NO_RUN_YET` to an `operator`
    and `NO_RUN_YET_READ_ONLY` to a request D8 refuses; `WAITING_FOR_EPOCH`
    while the training job, `live`, has not made it yet; `NO_RUN_DIR_ENDED`).
    Without `ws` the dataset is taken as chosen."""
    if run is None:
        chosen = ws if ws is not None else {"row": True}
        return charts.token(None, 0, empty=no_run_words(chosen, operator=operator))
    try:
        exists = Path(run["path"]).is_dir()
    except OSError:
        exists = False
    if not exists:
        return charts.token(None, 0, empty=WAITING_FOR_EPOCH if live else NO_RUN_DIR_ENDED)
    log = training_manager.metrics_log_file(run["path"])
    try:
        stat = log.stat() if log is not None else None
        sig = [run["id"], str(log), stat.st_mtime_ns, stat.st_size] if stat else [run["id"], None]
    except OSError:
        sig = [run["id"], None]
    held = cache.get("rows")
    if held and held[0] == sig:
        rows = held[1]
    else:
        rows = _rows(training_manager.get_metrics_history(run["path"])) if sig[1] else 0
        cache["rows"] = [sig, rows]
    return charts.token(run["id"], rows)


# =============================================================================
# The resources line
# =============================================================================
_IDLE_RESOURCE_HTML = '<div class="shep-rv-res"><b>Resources</b> <span class="shep-muted">reading…</span></div>'


def _poll_resources(location: Any = TRAINING) -> Any:
    """The resources line, on the shell's slow timer while Training is shown."""
    if location != TRAINING:
        return gr.update()
    try:
        return r.resources_html(training_manager.get_system_resources())
    except Exception:  # noqa: BLE001 - the line must not break the page
        logger.exception("The resources could not be read")
        return '<div class="shep-rv-res"><b>Resources</b> <span class="shep-muted">not read</span></div>'


# =============================================================================
# The view: one render for the tick and after every action
# =============================================================================
#: The view's pieces, in output order (`create_training_tab` lists the same).
VIEW_KEYS = ("ws", "dataset", "chip", "pill", "why", "start", "cont", "stop",
             "resume",
             "runbar", "page", "run_name", "banner", "head", "view", "charts", "drawer_reason",
             "training_workspace")
#: The pieces that are the session's selection (the run bar's workspace):
#: written by a render only when it changed them (a running job's dataset:
#: `render`'s ``ws_changed``).
SELECTION_KEYS = ("ws", "training_workspace")
#: Every other piece, which a queued render alone writes (they are drawn
#: from the session's selection, ``ws``, ``mode`` where it shapes them: the
#: drawer, Stop's confirmation; the banners dismissed; and the run view's
#: choice, ``viewing``, for the Viewing select, the header and the chart
#: token; the status pill from the job runner alone, read at the render's
#: turn): when the poll finds one of them not what the session was last
#: sent, it hands the change over (`CHANGED_ID`). The poll writes none of
#: them (B46-races: it wrote the pill, and a tick that crossed a render
#: brought back the pill it read before the render's).
HANDED_KEYS = tuple(key for key in VIEW_KEYS if key not in SELECTION_KEYS)
#: The reads a render keeps per session that are throttled by time, not by a
#: file's change (the GPU lock's probe, `LOCK_READ_SECONDS`; the workspace's
#: runs, `LATEST_READ_SECONDS`): the fast poll keeps its own (``polled``, which
#: only it writes), so it reads them no more often than a render does; the
#: poll and the render it hands a change over to take each from there when it
#: is newer than the last render's (`_with_polled`).
POLL_READS = ("lock", "runs")
#: The hidden component the fast poll hands a change over through (`_poll`),
#: whose ``.change`` runs the queued render (`_render_changed`): not a
#: ``gr.State``, because the answer to a ``queue=False`` request dispatches a
#: component's ``.change``, never a State's.
CHANGED_ID = "shep-train-changed"


def gpu_view(active, cache: Dict[str, Any], operator: bool) -> Optional[Dict[str, Any]]:
    """The GPU line: the job runner each time; the lock (it probes the flock)
    at most every `LOCK_READ_SECONDS` per session, when the runner holds no job."""
    if active:
        test = training_manager.get_test_status() if active.get("job_type") == "test" else None
        return _gpu_line(active, None, test, operator=operator)
    now = datetime.now().timestamp()
    held = cache.get("lock")
    if not held or now - held[0] >= LOCK_READ_SECONDS:
        try:
            lock = lock_state()
        except Exception:  # noqa: BLE001 - a lock that cannot be read is said, not raised
            lock = {"configured": True, "problem": "it could not be read just now"}
        held = [now, lock]
        cache["lock"] = held
    return _gpu_line(None, held[1], None, operator=operator)


def render(ws: Optional[Mapping[str, Any]], mode: Optional[Mapping[str, Any]],
           cache: Optional[Mapping[str, Any]], dismissed: Optional[Sequence[str]],
           request: Optional[gr.Request],
           viewing: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Every piece of the run bar and the run view, computed now for this
    request, as plain values (`VIEW_KEYS`) plus the session's new cache. The
    run bar (its pill, its reason line, its actions, a failed job's banner) is
    the training job's; the run view is the run viewed (`viewed_run`: the
    session's choice in the Viewing select, `viewing`, while it holds)."""
    ws = dict(ws or empty_workspace())
    mode = dict(mode or {})
    cache = dict(cache or {})
    access = operator_access(request)
    status = training_manager.get_status()
    active = status.get("gpu", {}).get("job") if isinstance(status.get("gpu"), Mapping) else None
    s = status.get("status") or "idle"

    # While a training job runs, the select shows that job's dataset.
    job_run = _runner_run(status, cache)
    in_use = s in ("running", "stopping")
    ws_changed = False
    if in_use and job_run is not None and job_run.get("workspace") \
            and job_run["workspace"] != ws.get("name"):
        ws = workspace_state(job_run["workspace"])
        ws_changed = True
    run = viewed_run(viewing, status, ws, cache)
    # The run viewed is the training job's, running: its log and record grow.
    live = in_use and run is not None and bool(run.get("job"))
    gpu = None if in_use else gpu_view(active, cache, access.allowed)
    view = run_bar_view(status, ws, mode, access=access, active=active, gpu=gpu)
    # What this render read of the GPU slot, for the header's chips
    # (`chips_on_change`): the training state, the runner's job, the lock's
    # line. Not the test run's line, whose elapsed time changes every tick.
    job = active or {}
    cache["gpu_seen"] = [s, job.get("job_type"), job.get("status"), job.get("start_time"),
                         None if active or gpu is None else gpu.get("text")]

    # The run's checkpoint record (the used fingerprint, the snapshot): read
    # for an operator only, and again only when its last.pt changed; while
    # the job runner's run is live, its recorded fingerprint only, once.
    if run is None or not access.allowed:
        snapshot = None
    elif live:
        snapshot = _used_while_live(run, cache)
    else:
        snapshot = _snapshot_for(run, cache)
    # The banner is the failed job's, whatever run is viewed. No request sees
    # an absolute server path: the banner's blocks redact each printed text
    # before it is escaped (redacting the built markup took its closing tags
    # for paths: "</span>" became "<a path outside the workspaces root").
    banner_html, banner_key = _build_error_banner_payload(
        status if s == "failed" else {}, _get_pyg_warning(),
        run=job_run["label"] if job_run else None, run_dir=job_run["path"] if job_run else None)
    if banner_key is None or banner_key in (dismissed or ()):
        banner_html = ""
    cache["banner_key"] = banner_key

    progress = view["progress"]
    # One number for what is drawn and what is read (the bar's width, its aria-valuenow).
    percent = bar_percent(progress) if progress is not None else None
    bar = (f'<span class="shep-rb-progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" '
           f'aria-valuenow="{percent}" aria-label="Training progress">'
           f'<i style="width:{percent}%"></i></span>' if percent is not None else "")
    classes = ["shep-runbar"]
    if mode.get("drawer"):
        classes.append("shep-rb-drawer")
    if not view["stop_shown"]:
        classes.append("shep-rb-nojob")
    if confirming(status, mode):
        classes.append("shep-rb-confirming")
    if view["one_line"]:
        # The one-line form while its line holds it (L8 §2.2; R-38): the shared fit
        # measures the bar's groups unwrapped against the bar (`style.FIT`).
        classes.append(FIT)
    page = ["shep-page", "shep-train-page"] + (["shep-train-drawer-open"] if mode.get("drawer") else [])
    pieces = {
        "ws": ws,
        "dataset": (tuple(tuple(c) for c in ws.get("choices") or []), ws.get("name"), not in_use),
        # The facts slot: the identity, or the one dataset-level cause.
        "chip": view["facts"],
        # The job's state, then how far it got as a bar (the skill's §4: a
        # proportion is a bar with its number, the pill's epoch).
        "pill": pill_html(status) + bar,
        # Beside the actions: an action-level cause's phrase, or nothing.
        "why": view["phrase"],
        # The gated actions by the one rule (`chips.gated`): no lock while D8
        # allows this request; disabled with the lock while it refuses it,
        # beside the reason line's "Operator controls only: …". The drawer's
        # start is labelled by its operation.
        **{key: gated(start_label(mode) if key == "resume" else label, access.allowed,
                      interactive=view[key])
           for key, label in ACTION_LABELS.items()},
        "runbar": tuple(classes),
        "page": tuple(page),
        "run_name": bool(access.allowed),
        "banner": banner_html or "",
        "head": run_head_html(
            run, ws, operator=access.allowed, snapshot=snapshot, live=live,
            relation=view_relation(run, in_use) if run is not None else None,
            state=run_snapshot_html(run, status, operator=access.allowed, snapshot=snapshot,
                                    drawer=bool(mode.get("drawer"))),
            continuing=((mode.get("parent") or {}).get("run_label")
                        if mode.get("drawer") else None),
            operation=operation_of(mode)),
        # The Viewing select: its options and the run viewed (any request:
        # listing a workspace's runs is not checkpoint inspection).
        "view": (tuple(view_choices(ws, _runs_of(ws, cache), run)),
                 run["id"] if run is not None else None),
        "charts": _chart_token(run, cache, operator=access.allowed, live=live, ws=ws),
        "drawer_reason": (f'<div class="shep-drawer-why">{view["drawer_reason"]}</div>'
                          if view["drawer_reason"] else ""),
        "training_workspace": ws.get("name"),
    }
    return {"pieces": pieces, "cache": cache, "ws_changed": ws_changed}


def _update_for(key: str, value: Any) -> Any:
    """A piece as the component's update."""
    if key == "dataset":
        choices, name, interactive = value
        return gr.update(choices=[tuple(c) for c in choices], value=name, interactive=interactive)
    if key in ACTION_LABELS:
        return gr.update(**value)
    if key == "view":
        choices, run = value
        return gr.update(choices=[tuple(c) for c in choices], value=run,
                         interactive=bool(choices))
    if key in ("runbar", "page"):
        return gr.update(elem_classes=list(value))
    if key == "run_name":
        return gr.update(interactive=bool(value))
    return value


def _comparable(value: Any) -> str:
    """A piece as the session's record of what it was sent keeps it."""
    return json.dumps(value, sort_keys=True, default=str)


def view_updates(rendered: Mapping[str, Any], cache_before: Optional[Mapping[str, Any]], *,
                 full: bool = False) -> Tuple[Any, ...]:
    """A queued render's outputs (`VIEW_KEYS`) and the cache: a piece that
    equals what this session was last sent is ``gr.update()`` (nothing sent),
    unless `full`."""
    sent = dict((cache_before or {}).get("sent") or {})
    pieces = rendered["pieces"]
    cache = dict(rendered["cache"])
    out = []
    for key in VIEW_KEYS:
        value = pieces[key]
        if key in SELECTION_KEYS:
            # The session's selection is written only when this render changed
            # it (a running job's dataset); a queued render's turn in the run
            # bar's workspace group keeps it from writing back an older one.
            out.append(value if rendered.get("ws_changed") else gr.update())
            continue
        comparable = _comparable(value)
        if not full and sent.get(key) == comparable:
            out.append(gr.update())
        else:
            out.append(_update_for(key, value))
            sent[key] = comparable
    cache["sent"] = sent
    return (*out, cache)


def _render_view(ws, mode, cache, dismissed, viewing, request: gr.Request):
    """Every action's last step: the run bar and the run view as they are now,
    whole (an action changed what they show)."""
    rendered = render(ws, mode, cache, dismissed, request, viewing)
    rendered["cache"]["handed"] = 0
    return view_updates(rendered, cache, full=True)


def _with_polled(cache: Optional[Mapping[str, Any]], polled: Optional[Mapping[str, Any]]
                 ) -> Dict[str, Any]:
    """The session's cache with each of the fast poll's own reads kept by
    time (`POLL_READS`) in place of the last render's only when it is newer:
    the lock's (``[when, lock]``); the workspace's runs (``[workspace, when,
    runs]``) when they are of the same workspace too (another workspace's are
    not comparable, and the render's stay: `_runs_of` reads a workspace the
    renders have not drawn yet from its selection); and either when the
    render kept none. So neither a tick nor the render it hands over to
    draws an older read than the last render drew. The render after an
    action reads the lock or the runs again when its own read is too old,
    while the tick's own may still be young enough to keep and be from
    before a CLI took the GPU or a run was written."""
    merged = dict(cache or {})
    own = polled or {}
    lock, held = own.get("lock"), merged.get("lock")
    if lock and (not held or lock[0] > held[0]):
        merged["lock"] = lock
    runs, held = own.get("runs"), merged.get("runs")
    if runs and (not held or (runs[0] == held[0] and runs[1] > held[1])):
        merged["runs"] = runs
    return merged


def _render_changed(ws, mode, cache, dismissed, viewing, polled, request: gr.Request):
    """The render the fast poll hands a change over to (`CHANGED_ID`), at its
    turn in the run bar's workspace group: the run bar and the run view from
    the session's selection and the job as they are now, what changed since
    the session was last sent them, and everything every `FULL_SEND_TICKS`
    hand-offs. The reads kept by time (`POLL_READS`) are the newer of the
    poll's own and the last render's (`_with_polled`), so it draws what the
    poll found, never an older read than the last render drew."""
    rendered = render(ws, mode, _with_polled(cache, polled), dismissed, request, viewing)
    handed = int((cache or {}).get("handed") or 0) + 1
    rendered["cache"]["handed"] = handed
    return view_updates(rendered, cache, full=handed % FULL_SEND_TICKS == 0)


def _poll(location, ws, mode, cache, dismissed, viewing, polled, request: gr.Request):
    """The shell's fast timer (``queue=False``), while Training is shown: the
    header's chips on the tick that sees the GPU slot change
    (`chips_on_change`), the hand-off, and its own record (``polled``: its
    reads kept by time and the GPU slot it saw); nothing while another page
    is shown.

    It writes no piece and no cache (a tick's answer is applied whenever it
    arrives, also after a render that read a newer selection or a newer
    state of the job): it renders the page as it is now and compares it with
    what the session was last sent, the cache's record, which only the
    renders write. When a piece of `HANDED_KEYS` is not what was sent,
    the GPU slot is not what the last render saw, or a training job runs in
    another workspace than the session's (``ws_changed``), it gives the
    hand-off token (`CHANGED_ID`) a new value, naming what it found, and the
    queued render that token's change runs reads the session's selection
    and the job again at its own turn.

    The reads a render keeps by a file's change (a run's log rows and
    record, the runner's workspace) are the last render's; those it keeps by
    time (`POLL_READS`) are the poll's own, which only it writes, so it
    reads them no more often than a render does; it and the render it hands
    over to take each where it is newer than the last render's
    (`_with_polled`)."""
    # The training job's marks, read whichever page is shown (`notify.away_notices`: a job that
    # ends while the reader is elsewhere is a toast, its page's state the rest; PLAN §6). A
    # Fine-tune child runs in the training slot but is Fine-tune's job, shown on its page (its
    # notices are LR4's): Training marks only the jobs it starts (TOAST-FT-1).
    job, state, finetune = training_manager.job_state("training")
    marks = notify.job_marks({job: state} if job and not finetune else {})
    idle = (gr.update(), gr.update(), marks, gr.update())
    if location != TRAINING:
        return idle
    before = cache or {}
    try:
        rendered = render(ws, mode, _with_polled(before, polled), dismissed, request, viewing)
    except Exception:  # noqa: BLE001 - a tick that raises would stop the page's updates
        logger.exception("The Training page could not be read")
        return idle
    sent = before.get("sent") or {}
    pieces = rendered["pieces"]
    changed = [key for key in HANDED_KEYS if sent.get(key) != _comparable(pieces[key])]
    seen = rendered["cache"].get("gpu_seen")
    if seen != before.get("gpu_seen"):
        changed.append("gpu")
    if rendered["ws_changed"]:
        changed.append("ws")
    # The chips: read again on the tick that sees the GPU slot change.
    chips = chips_on_change((polled or {}).get("gpu_seen"), seen, request)
    # Each hand-off is a new value (its own time), so its .change always fires.
    handoff = {"changed": changed, "at": time.monotonic_ns()} if changed else gr.update()
    own = {key: rendered["cache"][key] for key in POLL_READS if key in rendered["cache"]}
    own["gpu_seen"] = seen
    return handoff, chips, marks, own


# =============================================================================
# The handlers
# =============================================================================
def _serving_name(rows: Sequence[Mapping[str, Any]], directories: Mapping[str, Path]
                  ) -> Optional[str]:
    """The listed workspace the served pipeline reads, or None (the status
    read in process, through the shared reader)."""
    from src.webui.components.served_status import read_status, serving_workspace

    try:
        status, _problem = read_status()
        return serving_workspace(status, rows, directories=directories) if status else None
    except Exception:  # noqa: BLE001 - a default, never a reason to fail the page
        logger.debug("The serving workspace could not be read", exc_info=True)
        return None


def _open(ws, preferred):
    """The page shown: the server's list read again (once), the run bar's
    workspace chosen: Datasets' "Use for training", else this session's own,
    else the running job's, else the one serving reads, else the first
    trainable; the cache emptied so the next tick sends everything; the
    resources read."""
    status = training_manager.get_status()
    cache: Dict[str, Any] = {}
    runner = _runner_run(status, cache)
    listed = read_workspaces()
    rows = listed["rows"]
    names = [x["name"] for x in rows]
    candidates = (preferred, (ws or {}).get("name"), runner and runner.get("workspace"))
    choice = next((n for n in candidates if n and n in names), None)
    if choice is None:
        serving = _serving_name(rows, listed["directories"])
        trainable = [x["name"] for x in rows if x.get("trainable")]
        choice = (serving if serving in trainable else
                  trainable[0] if trainable else names[0] if names else None)
    state = workspace_state(choice, listed)
    return (state, dataset_choices_update(state), chip_html(state), choice, {},
            _poll_resources(TRAINING))


def _on_dataset(name, mode, request: gr.Request):
    """A dataset chosen in the run bar: its manifest and record read now (the
    chip shows them), the session's run-bar workspace set (Datasets marks
    it), any check of a parent cleared (the drawer lists the new workspace's
    runs on its next refresh)."""
    state = workspace_state(name)
    mode = dict(mode or {})
    if mode.get("parent"):
        mode["parent"] = {}
    return state, chip_html(state), state.get("name"), mode, ""


def _on_view_run(choice, ws):
    """A run chosen in the Viewing select: the session's view choice, held
    while the run bar shows the workspace of now and no job has started
    since (`_chosen_run`: a job started later is shown as it starts). Only
    the run view follows it
    (its header, the chart token, Export CSV), never the run bar or its pill.
    Nothing is read or changed on the server but the job's id."""
    return {"run": choice if isinstance(choice, str) else None, "ws": (ws or {}).get("name"),
            "job": _job_id(training_manager.get_status())}


def _on_training_workspace(name, ws, mode):
    """Datasets' "Use for training ›" (``ctx.training_workspace``): the run
    bar selects that workspace (nothing changes on the server)."""
    if not name or name == (ws or {}).get("name"):
        return gr.update(), gr.update(), gr.update(), gr.update()
    state = workspace_state(name)
    if state.get("name") is None:
        return gr.update(), gr.update(), gr.update(), gr.update()
    mode = dict(mode or {})
    mode["parent"] = {}
    return state, dataset_choices_update(state), chip_html(state), mode


def notice_html(text: Any, *, mark: Optional[str]) -> str:
    """**A handler's notice in the shared notice's parts** (`renderers.notice_block`; the WebUI
    skill's §2 message shape; LR3a): the run bar's, the drawer's, Fine-tune's Start and Stop. A
    handler says one sentence or a few (a refusal, a state), carrying server text (a workspace
    or run name, a path, the job runner's words), so the words are escaped whole and drawn in
    the notice's parts: the first sentence the lead, whole, a runner's trailing reference
    ("…; Ref: UnpicklingError.") kept inline in it, as the runner wrote it, and the rest the
    notice's consequence on the same line ("Nothing was started."): nothing is cut and nothing
    is folded away. ``""`` for no notice. **Its kind is its caller's to say, every time**
    (`mark`, a `renderers.STATUS_MARKS` row, or None): a refusal is ``"error"``, the ✕ of a
    refusal at body size, red; a warning ``"warn"``, ▲; a plain state (a stop that found the
    job ended, nothing to stop) None, the quiet ○ of a normal state (`renderers.status_mark`,
    the skill's §6). **Its live role is the shared notice's** (WCAG 4.1.3): a refusal or a
    failure of the reader's own act (``"error"``) ``role="alert"``, any other
    ``role="status"``."""
    said = "" if text is None else " ".join(str(text).split())
    if not said:
        return ""
    lead, rest = r.first_sentence(said)
    kind = mark if mark in r.STATUS_MARKS else "neutral"
    notice = {"key": "", "kind": kind, "summary": lead, "short": lead, "action": "",
              "target": "", "details": (), "ref": (), "cause": None,
              "live": r.ALERT if mark == "error" else r.STATUS}
    return r.notice_block(notice, consequence=rest or None, go=False)


def _on_banner_click(dismissed, cache, evt: gr.EventData):
    """Dismiss: this session hides this banner until its content changes.
    It records the dismissal only; the render after it, the banner's one
    writer, hides it (B46-races: a render that crossed the click brought the
    banner back)."""
    key = (cache or {}).get("banner_key")
    if r.event_act(evt) != "dismiss" or not key:
        return gr.update()
    return [*(dismissed or []), key][-20:]


def _workspace_path(name: Any) -> Path:
    """The directory of the workspace the server lists as `name` (found in its
    list again: `server_lists.resolve_workspace`)."""
    from src.api.services.server_lists import resolve_workspace

    return resolve_workspace(name)


def _on_start(request: gr.Request, dataset, ws, run_name, device, touched, *values):
    """Start: an operator control (D8), checked first on this event's own
    request; then the run bar's Dataset as this click's own request carries
    it (`dataset`) against the workspace the session read (`ws`;
    `shell.unread_choice`: a choice whose reading has not landed, or failed,
    is refused, never started on the one before it, OPS-C-R2); then a new
    base run (`_start`). `touched` is the form's record of the fields the
    operator touched, as this click's own request carries it
    (`touched_record`); ``values`` are the base form's, in `base_form_keys`
    order.

    Returns the notice (`notice_html`): the refusal, inline, or nothing once
    started.
    """
    access = operator_access(request)
    if not access.allowed:
        return refusal_html(access)
    unread = _shell().unread_choice(("Dataset", dataset, (ws or {}).get("name")))
    if unread:
        return notice_html(f"Not started: {unread}", mark="error")
    # The workspace from one reading of the saved settings, as the runner's
    # start then checks it (the review of `88bbccd`, DS-R2's audit, 2026-12-01).
    return notice_html(start_from_one_reading(
        lambda: _start(ws, run_name, device, values, touched)), mark="error")


def _start(ws, run_name, device, values, touched) -> str:
    """Start's work after D8, as a plain sentence ("" once started): **a new
    base run** on the workspace the server resolves from its list, through
    the job runner's one start (`start_training`) with
    ``learning_stage="base"``, the run keys, and the settings the operator
    touched that the run reads, the model spec whole when a field of it was
    touched (`base_start_settings`; decision S2), with the full dataset
    fingerprint this session showed. The runner checks the settings again
    (`_new_bundle_run`) and refuses what a base does not take."""
    row = (ws or {}).get("row") or {}
    fingerprint = workspace_fingerprint(ws)
    if not row or not fingerprint:
        return "Not started: select a dataset from the server's list first."
    if not row.get("trainable"):
        return f"Not started: {row.get('name')} is not trainable: {r.not_trainable_words(row)}."
    settings, problems = base_start_settings(
        dict(zip(base_form_keys(), values, strict=True)), touched_keys(touched))
    if problems:
        return "Not started: " + " ".join(problems)
    from src.api.services.server_lists import ServerListRefused

    try:
        directory = _workspace_path(row["name"])
    except ServerListRefused:
        return (f"Not started: {row['name']} is no longer listed by the server. Select a dataset "
                "again.")
    config = {"data_dir": str(directory), "learning_stage": "base",
              "device": device or "auto", "run_name": (run_name or "").strip(),
              # torch.compile is a runtime setting (Settings), read once here.
              "compile": bool(load_runtime_settings().get("torch_compile", False)),
              **settings}
    result = training_manager.start_training(config, expected_dataset_fingerprint=fingerprint)
    if result.get("success"):
        return ""
    return not_started(result.get("error"))


def not_started(error: Any) -> str:
    """A start the job runner refused, as a page says it: its sentence after
    "Not started: ", unless the sentence already ends by saying nothing was
    started (the runner's refusals before anything starts do)."""
    text = str(error or "unknown error")
    return text if text.endswith("Nothing was started.") else f"Not started: {text}"


def running_job(status: Mapping[str, Any]) -> Optional[str]:
    """The id of the training job running now (the one Stop would stop), or
    None when none is running."""
    if (status.get("status") or "idle") != "running":
        return None
    return str(status.get("job_id") or "running")


def confirming(status: Mapping[str, Any], mode: Mapping[str, Any]) -> bool:
    """Whether the run bar shows Stop's confirmation: only for the job it was
    asked for, while that job runs. A confirmation left unanswered when its
    job ended (completed, failed, or stopped elsewhere) is never shown for, or
    applied to, the next job."""
    asked = mode.get("confirm")
    return isinstance(asked, str) and asked == running_job(status)


#: Stop's question. It names no epoch: the job goes on training while the
#: question is open, so an epoch read when it was asked would be out of date
#: by the answer (the GB10 acceptance: asked at epoch 183, at 186 on screen,
#: 195 saved). What can be continued is said once the job has stopped, from
#: the run's own checkpoint (the snapshot sentence).
STOP_QUESTION = ("<b>Stop training now?</b> The checkpoints it has saved are kept and progress "
                 "not yet saved is lost. If it has saved none yet, this run cannot be continued. "
                 "Once it has stopped, the page says where it can be continued from.")


def stop_question(status: Mapping[str, Any]) -> str:
    """Stop's question (`STOP_QUESTION`, HTML), and, when the job is a
    Fine-tune child with children queued after it, that those will not start
    (a stop cancels them: `TrainingManager._stop`). Read from the status the
    question is asked with; nothing else is read."""
    finetune = status.get("finetune") or {}
    queued = [TASK_NAMES.get(child.get("task"), str(child.get("task")))
              for child in finetune.get("children") or [] if child.get("status") == "queued"]
    if not queued:
        return STOP_QUESTION
    return (f"{STOP_QUESTION} The queued Fine-tune children ({r.e(', '.join(queued))}) will "
            "not start.")


#: How a job's process ended, as a stop that came after it says so.
_ENDED = ("completed", "failed", "stopped")


def ask_stop(access: Any, mode: Optional[Mapping[str, Any]], *,
             reaches: Callable[[Mapping[str, Any]], Optional[str]] = running_job,
             what: str = "training job") -> Tuple[str, Dict[str, Any]]:
    """**Stop's first step, the one for every page** (the Training run bar,
    the Fine-tune job card): for a request D8 allowed (`access`, read by the
    page's own handler on its own request), ask before anything happens
    (`stop_question`), reading nothing but the job's status. The
    confirmation is recorded for the job this page's Stop reaches now (its
    id, from `reaches`: the run bar's reaches the training job running,
    whichever page started it; the Fine-tune card's only a running child of
    its Fine-tune start). `what` names that job in the words.

    Returns the confirmation's text and the session's mode.
    """
    mode = dict(mode or {})
    mode["confirm"] = None
    if not access.allowed:
        return refusal_html(access), mode
    status = training_manager.get_status()
    job = reaches(status)
    if job is None:
        return notice_html(f"Nothing to stop: no {what} is running.", mark=None), mode
    mode["confirm"] = job
    return f'<div class="shep-rb-confirm-q">{stop_question(status)}</div>', mode


#: **What a training job is called in a toast** (`notify.Event`'s subject: the run bar's Stop,
#: the notices for the job while the reader is elsewhere): the toast says the event and where
#: to look, the page's job state and run view hold the rest (PLAN §6).
JOB_SUBJECT = "The training job"


def confirm_stop(access: Any, mode: Optional[Mapping[str, Any]], *,
                 reaches: Callable[[Mapping[str, Any]], Optional[str]] = running_job,
                 what: str = "training job", toast_done: bool = False,
                 subject: str = "") -> Tuple[str, Dict[str, Any]]:
    """**The confirmed Stop, the one for every page**: for a request D8
    allowed (`access`; refused, nothing is stopped). A confirmation asked for
    another job than the one this page's Stop reaches now (`reaches`, as for
    `ask_stop`) stops nothing (it described that job), and nor does any
    confirmation while the job running is one it does not reach (another
    page's). The notice names the queued Fine-tune children the stop
    cancelled, and says nothing was stopped when the job had already ended on
    its own (the runner's ``message``: `TrainingManager._stop`). **The stop is
    bound to the job this page shows** (its id, A08): one that ends before the
    runner reaches it is refused there, and a training started since is never
    stopped by this confirmation. **The stop done** is said as a toast only on a page whose job
    state shows the stop (`toast_done`: the Training run bar, its state "Stopped" and its run
    view's snapshot sentence; Fine-tune's card, each child's state and products; PLAN §6's toast
    only), its line then empty, the toast naming the page's job (`subject`).

    Returns the notice and the session's mode (the confirmation closed).
    """
    mode = dict(mode or {})
    asked = mode.get("confirm")
    mode["confirm"] = None
    if not access.allowed:
        return refusal_html(access), mode
    status = training_manager.get_status()
    job = reaches(status)
    if isinstance(asked, str) and asked != job:
        return notice_html(f"Not stopped: the {what} you asked to stop is no longer the one "
                           "running. Click Stop again if this one should stop.",
                           mark="error"), mode
    if job is None and running_job(status) is not None:
        return notice_html(f"Not stopped: no {what} is running.", mark="error"), mode
    result = training_manager.stop_training(job_id=status.get("job_id") if job else None)
    if result.get("success"):
        cancelled = [TASK_NAMES.get(task, str(task)) for task in result.get("cancelled_children")
                     or ()]
        tail = (f" The queued Fine-tune children ({', '.join(cancelled)}) were cancelled."
                if cancelled else "")
        if result.get("message"):
            # The process had ended on its own before the stop arrived: the
            # stop only cancelled the queued children.
            ended = result.get("status")
            how = f" ({ended})" if ended in _ENDED else ""
            return notice_html(f"Nothing was stopped: the job had already ended on its own{how}."
                               + tail, mark=None), mode
        if toast_done and not tail and result.get("status") == "stopped":
            notify.announce(notify.Event(notify.STOPPED, subject or JOB_SUBJECT))
            return "", mode
        return notice_html("Stopped. " + _snapshot_sentence(result.get("outcome")) + tail,
                           mark=None), mode
    return notice_html(f"Not stopped: {result.get('error', 'unknown error')}", mark="error"), mode


def _on_stop_request(request: gr.Request, mode):
    """Stop, on the run bar: D8 checked first, on this event's own request,
    as for the Stop itself; then the question (`ask_stop`)."""
    return ask_stop(operator_access(request), mode)


def close_stop_question(mode):
    """Keep training (and any Start: a confirmation left from an earlier job
    is closed)."""
    mode = dict(mode or {})
    mode["confirm"] = None
    return mode


def _on_stop(request: gr.Request, mode):
    """The confirmed Stop, on the run bar: an operator control (D8), checked
    on this event's own request (`confirm_stop`)."""
    return confirm_stop(operator_access(request), mode, toast_done=True)


# --------------------------------------------------------------------------- Device
#: The devices a page offers a run (`training_device.resolve_training_device`
#: resolves each): auto (CUDA, refused without it), cuda and cpu.
DEVICE_CHOICES = ("auto", "cuda", "cpu")
#: **The one Device note** (UI ledger R-32, NEW-training-finetune-1): on a
#: host with no CUDA device, every Device field (the base form's, the
#: Continue drawer's, Fine-tune's) says before any start what the start
#: would refuse, and what to choose, as its info line; the refusal itself is
#: the job runner's, in the same words (`training_device.unavailable_words`).
DEVICE_NOTE = "No CUDA device here: auto and cuda are refused. Choose cpu."


def device_note() -> Optional[str]:
    """`DEVICE_NOTE` on a host where no CUDA device is visible
    (`training_device.cuda_visible`), else None."""
    from src.utils.training_device import cuda_visible

    return None if cuda_visible() else DEVICE_NOTE


def device_field(elem_id: str) -> Any:
    """**The one Device field** of every form that starts a run: auto, cuda
    or cpu, auto first (the deployment's GPU), with the host's note as its
    info line (`device_note`)."""
    return gr.Radio(label="Device", choices=list(DEVICE_CHOICES), value="auto",
                    info=device_note(), elem_id=elem_id)


# --------------------------------------------------------------------------- Continue…
#: The two sources of a parent checkpoint. Both go through the same check.
CONTINUE_FROM_LIST = "From run list"
CONTINUE_FROM_PATH = "Manual path"
#: **The link that switches the source** (R-49: the rarely used typed path
#: took the drawer's first rows as a radio of its own), beside the list's
#: note: its words for the source it switches to, from the one shown.
SOURCE_LINKS = {CONTINUE_FROM_LIST: "Type a path instead ›",
                CONTINUE_FROM_PATH: "Choose from the list instead ›"}


def source_link_html(source: Any) -> str:
    """The drawer's source link (`SOURCE_LINKS`) for the `source` shown, a
    link-styled button the page's trigger reads (`renderers.TRIGGER_JS`: its act
    ``source``)."""
    shown = CONTINUE_FROM_PATH if source == CONTINUE_FROM_PATH else CONTINUE_FROM_LIST
    return (f'<button type="button" class="shep-link" data-act="source">'
            f'{r.e(SOURCE_LINKS[shown])}</button>')


def _on_source_link(source, evt: gr.EventData):
    """The source link: the other source (the hidden source radio's value,
    whose change shows its fields and clears the check), and the link's
    words for it; any other act, nothing."""
    if r.event_act(evt) != "source":
        return gr.update(), gr.update()
    other = CONTINUE_FROM_LIST if source == CONTINUE_FROM_PATH else CONTINUE_FROM_PATH
    return other, source_link_html(other)

#: The drawer's title: what it does from a checkpoint (`OPERATION_CHOICES`).
DRAWER_TITLE = "Continue or branch a run"
#: The drawer's numbered steps (the skill's §4), each a control's label (the
#: run and checkpoint selects, and their help's title) or a step's own words
#: (the check row, the footer).
STEP_RUN, STEP_CHECKPOINT, STEP_CHECK, STEP_START = (
    "1. Run", "2. Checkpoint", "3. Check", "4. Start")

#: **Step 3's prompt, beside Check checkpoint, by the operation** (R-48:
#: "Select a checkpoint, then click Check checkpoint." while a checkpoint was
#: chosen and the start enabled). To continue, the check is optional, since
#: the drawer's start checks first. To branch, it is how a setting is
#: changed: the Branch fields are shown only by a check (`_branch_updates`),
#: and a start without one is a same-settings branch (the T06 review: the
#: prompt said "Optional" there too). It is the check row's own words, so it
#: and the button are in view together (NEW-training-finetune-2); the
#: check's answer is under them. `check_prompt_html` draws it.
CHECK_PROMPTS = {
    CONTINUE: "Optional: it shows the plan. The start checks first anyway.",
    BRANCH: ("Needed to change a setting: it shows them and the plan. Without it, the "
             "branch keeps the parent’s settings."),
}


def check_prompt_html(operation: Any) -> str:
    """Step 3's prompt for `operation` (`CHECK_PROMPTS`; Continue for any
    value but Branch), escaped."""
    return (f'<span class="shep-note">'
            f'{r.e(CHECK_PROMPTS[BRANCH if operation == BRANCH else CONTINUE])}</span>')


#: The check's answer before a check, and after what it would check changed:
#: none (the prompt beside the button says what to do).
_CONTINUE_PROMPT = ""
#: **Step 3's answer brought into view** once a check (Check checkpoint, or
#: the start, which checks first) has written it: the drawer's body, the one
#: region that scrolls (the skill's §1.1), scrolls the least that shows the
#: check result (the B1c review: at 1850 x 960 the run, checkpoint and
#: details above it left the answer under the body's fold). Nothing moves
#: when it already shows, or when the drawer has closed (a start that ran).
SHOW_CHECK_JS = ("() => { const el = document.getElementById('continue_preview'); "
                 "if (el && el.offsetParent) el.scrollIntoView({block: 'nearest'}); }")
#: The check's prompt once a Branch field was edited after the last check.
_BRANCH_EDITED = ("A setting changed since the check: click <b>Check checkpoint</b> to see the "
                  "plan again, or <b>Start branch</b>, which checks first.")


#: What a checkpoint file holds, as its record says (`checkpoint_kind`).
CHECKPOINT_KINDS = {"training_state": "training state", "weights": "weights only"}

#: **The drawer's own fields of an extension**, by their names in a request
#: (the CLI's and the API's): each field's label, and the words the drawer
#: names it by in a plan's sentence (`page_words`).
EXTEND_WORDS = {"extend_epochs": "Extra epochs", "extend_lr": "Extra-epoch rate"}
_EXTEND_NAMES = re.compile(r"\b(" + "|".join(EXTEND_WORDS) + r")\b")


def page_words(text: Any) -> str:
    """A plan's sentence (the shared run plan's action or refusal, which names
    a request's fields as the CLI and the API do) with the drawer's extension
    fields named as the drawer labels them (`EXTEND_WORDS`): "To train
    further, extend it at a fixed rate with Extra epochs", beside the field so
    labelled, never `extend_epochs`. Plain text: the caller escapes it."""
    return _EXTEND_NAMES.sub(lambda match: EXTEND_WORDS[match.group(1)], str(text or ""))


def _branch_field_names() -> Tuple[str, ...]:
    """**The settings a branch may change, of any stage and task**: the
    closed lists a branch is judged by (`recipe.branch_settings`) of a base
    and of each task, one drawer field each, built once; a checked parent's
    preview names those its own stage and task may change (`changeable`),
    and only those show. In the base form's order, then a task model's own
    settings in the field spec's."""
    every = set(branch_settings("base")).union(
        *(branch_settings("finetune", task) for task in FINETUNE_TASKS))
    return (tuple(name for name in BASE_FIELDS if name in every)
            + tuple(name for name in field_names() if name in every and name not in BASE_FIELDS))


#: **The drawer's Branch fields** (decisions B1-B4), in its order.
BRANCH_FIELDS = _branch_field_names()


def _branch_field_value(name: str) -> Any:
    """A Branch field's value before a check: the one fill's of the first
    run that reads the setting (a base's, else a task model's:
    `run_plan.new_run_values`), which decides its field's kind (`value_field`:
    an optional number None there, early stopping's patience, is a text box
    reading "off"). A check writes the parent's value (`_branch_updates`)."""
    for stage, task in (("base", None), *(("finetune", task) for task in FINETUNE_TASKS)):
        values = new_run_values(stage, task, {})
        if name in values:
            return values[name]
    return None


def _branch_form_value(name: str, value: Any) -> Any:
    """A parent's value as its Branch field holds it, by the field built for
    the setting (`_branch_field_value`, `text_field`): a text box's text
    (`form_value`: "4, 4", "off"), a number box's number (None, empty)."""
    return (form_value(value) if text_field(by_name(name).kind, _branch_field_value(name))
            else value)


#: Where a Branch field's value starts, what is sent and what is kept, as the
#: help's term rows (`branch_setting_help`).
BRANCH_FIELD_ROWS = (
    "- Starts: at the parent's value, once Check checkpoint has read it",
    "- Sent: only a field you edit",
    "- Recorded: a value other than the parent's, as the branch's change",
)


def branch_setting_help(name: str) -> Tuple[str, str]:
    """A Branch field's help, ``(title, text)``: its label, what it is (its
    field spec's description, as the base form's help says it), and where
    its value starts, what is sent and what its record keeps
    (`BRANCH_FIELD_ROWS`, the bubble's term rows)."""
    return (r.SETTING_LABELS[name],
            f"{by_name(name).description}\n\n" + "\n".join(BRANCH_FIELD_ROWS))


def branch_sent(touched: Any, values: Sequence[Any]) -> Tuple[Dict[str, Any], List[str]]:
    """**What a branch sends of the drawer's fields** (decisions S2, B1):
    ``(settings, problems)``, by the one rule a form's settings are sent by
    (`sent_settings`): each field the operator touched (`touched`, the
    drawer's record of its fields' input), whatever its value, parsed and
    checked by its field spec, None taken where the field says what a null
    means (`FieldSpec.null_means`: early stopping's patience, off); a touched
    field the run would not read on the form's values is hidden and not sent
    (a rule across settings). None touched is a same-settings branch
    (decision B1). `values` are the fields', in `BRANCH_FIELDS` order. The
    plan judges what is sent again, by name and by value, at the check and
    at the start."""
    return sent_settings(dict(zip(BRANCH_FIELDS, values, strict=True)), touched_keys(touched))


def _run_label(item: Mapping[str, Any]) -> str:
    """A listed checkpoint's run as its details show it: its shown names,
    ``<architecture>/<run>``."""
    return f"{item.get('architecture')}/{item.get('run')}"


def checkpoint_items(listing: Any) -> Tuple[Dict[str, Any], Optional[str]]:
    """A checkpoint listing (`server_lists.list_checkpoints`) as the session
    keeps it: ``({key: item}, problem)``, each item by the list's identity
    (`CheckpointItem.key`: ``<architecture>/<run>/<file>`` for names that are
    text; never its shown names, so no entry hides another, BACKLOG 66), the
    problem redacted (no absolute path)."""
    from dataclasses import asdict

    if not listing.available:
        return {}, redact(listing.problem, workspaces_root()[0])
    return {item.key: asdict(item) for item in listing.items}, None


def _list_parents(ws: Mapping[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """The run bar's workspace's model records from the server's list (it
    opens every checkpoint: the caller checked D8): ``({key: item},
    problem)``. **Only a model record is offered** (K6 decision 1): a file
    without a model spec, or one whose record cannot be read, is never
    continued or branched from the dashboard; Research › Models lists it."""
    from src.api.services.server_lists import list_checkpoints

    name = ws.get("name")
    if not name:
        return {}, "Select a dataset in the run bar first."
    listed, problem = checkpoint_items(list_checkpoints(name))
    if problem:
        return {}, problem
    parents = {key: item for key, item in listed.items() if item.get("record") == "model"}
    if listed and not parents:
        return {}, (f"None of the {len(listed)} entries listed for this dataset's runs holds a "
                    "model record. A file without a model spec is never continued here "
                    "(Research › Models lists it).")
    return parents, None


def _parents_note(ws: Mapping[str, Any], parents: Mapping[str, Any], problem: Optional[str]) -> str:
    if problem:
        return f'<span class="shep-muted">{r.e(problem)}</span>'
    runs = len(_model_list().runs_of(parents))
    return (f'<span class="shep-muted">Server list: {runs} run{"s" if runs != 1 else ""}, '
            f'{len(parents)} checkpoint{"s" if len(parents) != 1 else ""}, latest first.</span>')


def parent_details_html(item: Optional[Mapping[str, Any]], operation: str = CONTINUE) -> str:
    """The chosen checkpoint's details, as the one summary list
    (`renderers.summary_list`), saying what its option does not
    (`model_list.checkpoint_words` gives what it is and its progress): its
    file, its kind in the words every page describes a model by
    (`renderers.model_kind_text`: "Base", a task's name, "Disease · frozen
    graph backbone" for the frozen-backbone control; decision F1), what it
    holds, how its stage ended where that limits continuing (for the
    `operation` Continue; a branch is a new run, whatever its parent's end),
    its Trainer validation figure (never a test result), what its run's saves
    were ranked by (`renderers.selection_value`: the recorded monitor and
    direction, or not recorded), its model fingerprint (copyable) and its
    run's directory. A file that cannot be read says why, beside the ▲ of a
    condition to watch. Empty when none is chosen from the list."""
    if not item:
        return ""
    filename = str(item.get("filename") or "")
    rows = [("File", f"<code>{r.e(filename)}</code>")]
    if item.get("problem") or not r.is_digest(item.get("sha256")):
        why = item.get("problem") or "it records no metadata"
        rows.append(("Cannot be read", r.status_mark("warn", why)))
        return f'<div class="shep-ckpt">{r.summary_list(rows)}</div>'
    rows.append(("Kind", r.e(r.model_kind_text(item))))
    kind = item.get("checkpoint_kind")
    rows.append(("Holds", "weights only (cannot be continued or branched)" if kind == "weights"
                 else r.e(CHECKPOINT_KINDS.get(kind or "", "not recorded"))))
    going_on = {"finished": "extends it by the Extra epochs you enter",
                "stopped_early": "not possible: it stopped early"}.get(item.get("end") or "")
    if going_on and kind != "weights" and operation == CONTINUE:
        rows.append(("Continuing", r.e(going_on)))
    rows.append(("Validation", r.e(r.validation_value(r.validation_figure(item),
                                                      read=r.record_read(item)))))
    rows.append(("Selection", r.e(r.selection_value(item))))
    rows.append(("Model fingerprint", r.fingerprint_value(item["sha256"],
                                                          what="model fingerprint")))
    # A token, broken only before its own separators (L7 SW-LK7).
    rows.append(("Run", r.token_html(_run_label(item))))
    return f'<div class="shep-ckpt">{r.summary_list(rows)}</div>'


def _cleared_check() -> Tuple[Any, ...]:
    """**The check's outputs once what it described changed** (the
    checkpoint, its source, the operation, the workspace; contract M3a review
    of `094b90d`, P2-2): Extra epochs and the Extra-epoch rate hidden and
    cleared, the prompt, the start's last notice gone, the Branch fields'
    record of what was edited emptied and their box hidden, so nothing
    entered for one parent or operation is sent for another. In the order of
    the page's ``check_cleared`` outputs."""
    hidden = gr.update(visible=False, value=None)
    return hidden, hidden, _CONTINUE_PROMPT, "", [], gr.update(visible=False)


def _on_continue_open(request: gr.Request, ws, mode):
    """Continue…: the drawer over the parameters, listing the run bar's
    workspace's checkpoints (an operator control: D8 first; refused, the
    drawer stays closed and nothing is opened), its operation Continue.

    Returns the notice, the session's mode, the parents (state), the run and
    checkpoint selects, their note, the operation, and the check's outputs
    cleared (`_cleared_check`)."""
    access = operator_access(request)
    mode = dict(mode or {})
    if not access.allowed:
        return (refusal_html(access), mode, *(gr.update(),) * 5,
                *(gr.update(),) * len(_cleared_check()))
    parents, problem = _list_parents(ws or {})
    mode.update(drawer=True, confirm=None, parent={}, operation=CONTINUE)
    runs, checkpoints = _model_list().parents_update(parents)
    first = checkpoints.get("value") if isinstance(checkpoints, dict) else None
    mode["parent"] = _chosen(CONTINUE_FROM_LIST, first, "", parents, ws)
    return ("", mode, parents, runs, checkpoints, _parents_note(ws or {}, parents, problem),
            CONTINUE, *_cleared_check())


def _refresh_checkpoints(request: gr.Request, ws, mode, current):
    """Refresh the parent list: the run bar's workspace's checkpoints, again
    from the server's list. It opens every checkpoint (SPEC_4 C3), so D8 is
    checked first, on this event's own request, as for the checkpoint
    routes; refused, the list is emptied, nothing is opened, and the note says
    why. The chosen option stays while it is listed (`_on_refreshed` then
    follows the file under it)."""
    access = operator_access(request)
    return _parents_listed(access, ws, current)


def _on_refreshed(source, listed, manual, parents, ws, mode):
    """**After a Refresh, the chosen listed checkpoint is the file the list
    holds now** (the B1c review: the option kept its key, so no selection
    event ran, and the session's record, the details and the check stayed
    the old file's while the start read the new list's digest, so it started
    from bytes no check read and no detail showed). When the file under the
    chosen option is not the one the session recorded (another fingerprint,
    or another option), the selection's path records it and shows its
    details (`_on_parent_chosen`), and the check, which read the old file,
    is cleared with what was entered for it (`_cleared_check`); the start
    then sends the fingerprint the details show. The same file: nothing
    changes, the check stands. A typed path's source is not the list's.

    Returns the session's mode, the dataset comparison, the details, then
    the check's outputs."""
    keep = (gr.update(),) * (3 + len(_cleared_check()))
    if source == CONTINUE_FROM_PATH or not (mode or {}).get("drawer"):
        return keep
    record = (mode or {}).get("parent") or {}
    item = (parents or {}).get(listed) if listed else None
    if record.get("key") == listed and record.get("sha256") == (item or {}).get("sha256"):
        return keep
    return (*_on_parent_chosen(source, listed, manual, parents, ws, mode), *_cleared_check())


def _parents_listed(access: Any, ws: Optional[Mapping[str, Any]], current: Any):
    """The parent list for `ws` as D8 allows it: ``(parents, run select,
    checkpoint select, note)``."""
    if not access.allowed:
        return ({}, gr.update(choices=[], value=None), gr.update(choices=[], value=None),
                refusal_html(access))
    parents, problem = _list_parents(ws or {})
    return (parents, *_model_list().parents_update(parents, current),
            _parents_note(ws or {}, parents, problem))


def _relist_parents(request: gr.Request, ws, mode):
    """The run bar's workspace changed (chosen by hand, by Datasets' "Use for
    training ›", or followed to a job running in another workspace) while
    Continue… is open: the parent list becomes the new workspace's runs,
    through the Refresh's path (it opens every checkpoint, so D8 first, on
    this event's own request; refused, the list is emptied and the note says
    why), and the comparison and the check's outputs, which were about the
    old list, are cleared (`_cleared_check`). With the drawer closed nothing
    is listed (it lists when opened).

    Returns the parents (state), the run and checkpoint selects, their note,
    the comparison and the check's outputs."""
    access = operator_access(request)
    if not (mode or {}).get("drawer"):
        return (gr.update(),) * (5 + len(_cleared_check()))
    parents, runs, checkpoints, note = _parents_listed(access, ws, None)
    return (parents, runs, checkpoints, note, "", *_cleared_check())


def _on_continue_close(mode):
    mode = dict(mode or {})
    mode.update(drawer=False, parent={})
    return mode


def _chosen(source: str, listed: Any, manual: Any, parents: Mapping[str, Any],
            ws: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The chosen parent as the session records it: whether one is chosen,
    its recorded dataset fingerprint when the list says it, the model
    fingerprint shown for it (``sha256``: the list's; none yet for a typed
    path, whose Check shows one, `_checked`), and the run it continues (for
    the run bar's line)."""
    if source == CONTINUE_FROM_PATH:
        path = _strip_display_prefix(manual or "")
        return {"chosen": bool(path), "source": source, "fingerprint": None,
                "run_label": None, "sha256": None}
    item = (parents or {}).get(listed) if listed else None
    if not item:
        return {"chosen": False, "source": source}
    return {"chosen": True, "source": source, "fingerprint": item.get("dataset_fingerprint"),
            "run_label": _run_label(item), "key": listed,
            "workspace": item.get("workspace"), "sha256": item.get("sha256")}


def compare_html(parent: Mapping[str, Any], ws: Mapping[str, Any]) -> str:
    """The parent's recorded dataset fingerprint against the workspace's
    current one, in the shared status mark (`renderers.status_mark`): ● the
    same, one line of text; when it differs, the ✕ of a refusal in its box
    (the start refuses another dataset, so the drawer's start is disabled)
    with the listed workspace it matches, or "matches no listed workspace";
    or what is not known yet, one line beside the ○ of a state."""
    if not parent.get("chosen"):
        return ""
    recorded, current = parent.get("fingerprint"), workspace_fingerprint(ws)
    digits = ws.get("digits") or r.SHORT_HEX
    if not r.is_digest(recorded):
        why = ("The parent’s recorded dataset is read when you check it."
               if parent.get("source") == CONTINUE_FROM_PATH and not parent.get("checked")
               else "The parent records no dataset fingerprint. The start checks it against "
                    "this workspace’s data.")
        return f'<p class="shep-cmp-line">{r.status_mark("neutral", why)}</p>'
    now = (f'this workspace now: <b>{r.e(ws.get("name"))}</b> · '
           + r.fingerprint_html("dataset fingerprint", current, digits=digits, copy=False))
    if current and recorded == current:
        # Said once, as a relation in one line of text (R-48: it was a filled
        # green box before any check): the fingerprint itself is the run bar's.
        return f'<p class="shep-cmp-line">{r.status_mark("ok", "Same dataset as the run bar")}</p>'

    listed = ws.get("listed") or []
    trained = r.trained_on_html(recorded, listed, digits=digits)
    built = r.built_text((ws.get("row") or {}).get("build"))
    rebuilt = (f"<p>It was {r.e(built)}. The start refuses a different dataset.</p>"
               if built else "<p>The start refuses a different dataset.</p>")
    head = r.status_mark("error", "The parent’s dataset is not this workspace’s current one")
    return (f'<div class="shep-cmp shep-cmp-red"><div class="shep-check-h">{head}</div>'
            f'<p>parent {trained}</p><p>{now}</p>{rebuilt}</div>')


def _check_html(preview: Mapping[str, Any], source: str, *, differs: bool = False,
                listed: Optional[str] = None, operation: str = CONTINUE) -> str:
    """The check result of the drawer's `operation`, what it does, and the
    settings taken from the checkpoint, as a read-only summary (contract
    M3a-3; not disabled inputs, which screen readers skip), each in the one
    summary list (`renderers.summary_list`) and the one value-words rule
    (`renderers.setting_words`, by the parent's stage and task), never
    Python's repr (BACKLOG 72): a refusal and a dataset the start refuses by
    the ✕ of a refusal (`renderers.status_mark`), the plan's sentence in the
    drawer's words (`page_words`: "Extra epochs", never `extend_epochs`);
    for a branch, the plan as its changes, each its parent's value and its
    own (`renderers.change_value`), or "no setting changed: a new run from
    these weights with a new optimizer" (decision B1); the model spec by its
    differences from its stage's reference, the full spec one click away
    (`renderers.model_spec_html`); and the other settings in a closed
    disclosure, each named in words (`renderers.field_words`, its record name
    the title): a continuation's every one, fixed (to train with others, the
    note points to Branch), a branch's those it keeps (the ones it may change
    are its fields, under the check, each at the parent's value). One level
    each, beside the other: no disclosure inside another."""
    verb, done = OPERATION_VERBS[operation]
    # The file read: named in full for a typed path; for a listed one by its
    # key in the server's list (`listed`, "<architecture>/<run>/<file>"), which
    # the server resolved to the file it read, its details shown above.
    if source == CONTINUE_FROM_PATH or not listed:
        lines = [f'<div><b>Checkpoint</b> (manual path): <code>{r.e(_shown_path(preview.get("parent", "")))}</code></div>'
                 if source == CONTINUE_FROM_PATH else
                 f'<div><b>Checkpoint</b> (run list): <code>{r.e(_shown_path(preview.get("parent", "")))}</code></div>']
    else:
        lines = [f'<div><b>Checked</b> <code>{r.e(listed)}</code> from the run list</div>']
    if preview.get("sha256") and source == CONTINUE_FROM_PATH:
        arch = preview.get("architecture")
        lines.append('<div>' + r.fingerprint_html("model fingerprint", preview["sha256"], copy=False)
                     + (f", architecture <b>{r.e(r.architecture_label(arch))}</b>" if arch else "") + "</div>")
    if not preview.get("ok"):
        # The service's reason names the file it read ("/srv/…/x.pt does not
        # exist."): shown only as the shared redaction gives it, as the
        # path line above is (D7). A refusal of the settings sent names each
        # setting it leads with by its field's label, as the base form does
        # (`labelled_problem`).
        reason = page_words(redact(preview.get("reason"), workspaces_root()[0]))
        if preview.get("invalid_settings"):
            reason = labelled_problem(reason)
        head = r.status_mark("error", f"Cannot {verb}.")
        return (f'<div class="shep-check shep-check-red"><div class="shep-check-h">{head}</div>'
                f'{"".join(lines)}<p>{r.e(reason)}</p></div>')
    # The plan is said once, in the line under the headline (M5-3: the
    # headline repeated it, two lines more in a drawer that must fit).
    able = "it can continue" if operation == CONTINUE else "it can be branched"
    head = (r.status_mark("error", f"Checkpoint read: it cannot {verb} on the current dataset.")
            if differs else r.status_mark("ok", f"Checkpoint read: {able} on this workspace."))
    head = f'<div class="shep-check-h">{head}</div>'
    inherited = dict(preview.get("inherited") or {})
    # A setting the checkpoint's record does not hold, which the settings
    # decode gave (a rules-1 parent's freeze), is listed once, with the
    # decode's own words as its value: where it came from is the fact shown.
    decoded = preview.get("decoded") or {}
    order = {name: index for index, name in enumerate(field_names())}

    def ordered(names: Collection[str]) -> List[str]:
        return sorted(names, key=lambda name: (order.get(name, len(order)), name))

    if operation == BRANCH:
        changes = preview.get("changes") or {}
        count = len(changes)
        said = (f"{count} setting{'s' if count != 1 else ''} changed" if changes
                else "no setting changed")
        lines.append(f"<p>Plan read from the checkpoint: {said}: a new run from these weights "
                     "with a new optimizer.</p>")
        if changes:
            names = ordered(changes)
            lines.append(r.summary_list(
                [(r.field_words(name), r.change_value(name, changes[name])) for name in names],
                titles={r.field_words(name): name for name in names},
                classes="shep-check-changes"))
        # The settings it may change are its fields, at the parent's value.
        changeable = set(preview.get("changeable") or ())
        inherited = {name: value for name, value in inherited.items() if name not in changeable}
    else:
        # A rate such as 3e-05 is never split at its hyphen.
        action = re.sub(r"(\d(?:\.\d+)?e-\d+)", r'<span class="shep-nowrap">\1</span>',
                        r.e(page_words(preview["action"])))
        lines.append(f"<p>Plan read from the checkpoint: {action}.</p>")
    if "model_spec" in inherited:
        # Its every field in the list took about 3,000 px (BACKLOG 72): said
        # by its differences, the whole spec behind its own Details ›.
        words, details = r.model_spec_html(inherited.pop("model_spec"))
        label = r.field_words("model_spec")
        lines.append(r.summary_list([(label, words + details)], titles={label: "model_spec"},
                                    classes="shep-check-spec"))
    if inherited or decoded:
        stage, task = preview.get("learning_stage"), preview.get("task")
        shown = ordered({*inherited, *decoded})
        rows = [(r.field_words(name), r.e(decoded[name]) if name in decoded else
                 r.e(r.setting_words(name, inherited[name], stage=stage, task=task)))
                for name in shown]
        if operation == BRANCH:
            summary, note = ("Settings this branch keeps", "They stay the parent’s in a branch. "
                             "The ones it may change are the fields below.")
            fixed = ""
        else:
            summary, note = ("Settings taken from this checkpoint",
                             "They cannot be changed when continuing. To train with other "
                             "settings, choose Branch above.")
            fixed = ", fixed when continuing"
        lines.append(
            f'<details class="shep-inherit"><summary>{summary} '
            f'<span class="shep-muted">({len(rows)}{fixed})</span></summary>'
            f'<p class="shep-note">{note}</p>'
            + r.summary_list(rows, titles={r.field_words(name): name for name in shown})
            + '</details>')
    if not differs:
        # When the datasets differ, the comparison above already says the
        # start refuses (M5-3: one line less, so the drawer fits).
        lines.append('<p class="shep-note">The start checks again against this workspace’s '
                     'data and graph.</p>')
    kind = "red" if differs else "ok"
    # Named by the checkpoint checked (`renderers.keep_as`), its key in the
    # list or its path as shown above (never the server's own path) and its
    # fingerprint: its disclosures stay as the reader left them across this
    # checkpoint's checks (a device or a branch field edited), never drawn
    # open for another checkpoint.
    named = r.keep_as(f'{listed or _shown_path(preview.get("parent", ""))} {preview.get("sha256")}')
    return f'<div class="shep-check shep-check-{kind}"{named}>{head}{"".join(lines)}</div>'


def _extra_epochs_update(preview: Mapping[str, Any], operation: str = CONTINUE):
    """The Extra epochs field belongs to continuing a finished checkpoint:
    shown for one, and hidden and cleared for any other (and for a branch),
    so no value is left behind for a checkpoint it does not apply to
    (contract M3a review of `094b90d`, P2-2)."""
    if operation == CONTINUE and preview.get("end") == "finished":
        return gr.update(visible=True)
    return gr.update(visible=False, value=None)


def _extend_lr_update(preview: Mapping[str, Any], operation: str = CONTINUE):
    """**The Extra-epoch rate belongs to extending a finished checkpoint whose
    rate ended at 0** in a parameter group (the preview's
    ``zero_rate_groups``, the groups `extend_lr` replaces, and only those;
    an extension of such a parent refuses without it and no rate is
    guessed): shown for one, hidden and cleared for any other, whose
    extension's rates are the plan's own sentence."""
    if operation == CONTINUE and preview.get("end") == "finished" \
            and preview.get("zero_rate_groups"):
        return gr.update(visible=True)
    return gr.update(visible=False, value=None)


def _branch_updates(preview: Mapping[str, Any], operation: str, touched: Any,
                    values: Sequence[Any]) -> Tuple[Any, ...]:
    """**The Branch fields after a check** (`BRANCH_FIELDS`, after their box):
    for a branch the preview read (its ``changeable`` and ``inherited``),
    the box shown, each field the parent's stage and task may change shown
    unless its run would not read it on the form's values (a rule across
    settings: the base form hides it so), and each of those not edited
    (`touched`) holding the parent's value in its field's form
    (`_branch_form_value`); every other field hidden and left as it is (a
    base records a task model's settings as unset, which no field of theirs
    shows). A refusal of the settings sent leaves the box and the fields as
    they were, the edit to fix; any other refusal of a branch (the parent
    itself, changed since it was shown, or not found) hides the box, whose
    values were read from a parent the check no longer reads, so no edit can
    stand for that refusal's fix (the B1c review). Continue leaves them."""
    keep = (gr.update(),) * len(BRANCH_FIELDS)
    if operation != BRANCH:
        return (gr.update(), *keep)
    if not preview.get("ok") or "changeable" not in preview:
        return (gr.update() if _refusal_kind(preview) == REFUSED_SETTINGS
                else gr.update(visible=False), *keep)
    changeable = set(preview["changeable"])
    inherited = preview.get("inherited") or {}
    edited = touched_keys(touched)
    given = dict(zip(BRANCH_FIELDS, values, strict=True)) if values else {}
    prefilled = {name for name in BRANCH_FIELDS
                 if name in changeable and name in inherited and name not in edited}
    now = {name: _branch_form_value(name, inherited[name]) if name in prefilled
           else given.get(name) for name in BRANCH_FIELDS}
    unread = not_read_by_rules({name: parse_value(by_name(name).kind, value)[0]
                                for name, value in now.items()})
    return (gr.update(visible=True),
            *(gr.update(visible=name in changeable and name not in unread,
                        **({"value": now[name]} if name in prefilled else {}))
              for name in BRANCH_FIELDS))


def _on_continue_selection_changed():
    """The chosen checkpoint, or where it comes from, changed: the last check
    and what was entered for it no longer apply, and are cleared
    (`_cleared_check`)."""
    return _cleared_check()


def _on_listed_changed(source):
    """The run list changed. It is the chosen checkpoint only when the source
    is the run list: a Refresh repopulates it even while a typed path is the
    source, and must not clear that path's check."""
    if source == CONTINUE_FROM_PATH:
        return (gr.update(),) * len(_cleared_check())
    return _on_continue_selection_changed()


def _on_manual_changed(source):
    """The typed path changed; it is the chosen checkpoint only when the
    source is the typed path."""
    if source != CONTINUE_FROM_PATH:
        return (gr.update(),) * len(_cleared_check())
    return _on_continue_selection_changed()


def _on_operation(operation, mode):
    """The operation chosen (Continue or Branch): the session records it (the
    drawer's start, its reason, the run bar's line and the run view's
    header follow it), step 3's prompt says what the check is for it
    (`check_prompt_html`), and the last check, which was the other
    operation's, is cleared with what was entered for it (`_cleared_check`).
    Returns the session's mode, the prompt, then the check's outputs."""
    mode = dict(mode or {})
    mode["operation"] = BRANCH if operation == BRANCH else CONTINUE
    return (mode, check_prompt_html(mode["operation"]), *_cleared_check())


def _on_branch_edited(mode):
    """A Branch field edited by the operator: the last check no longer
    describes what Start branch sends (its plan, its changes), so the check
    says so, and a refusal of the settings it sent (the edit is the fix) no
    longer disables Start branch, which checks what it sends first. A
    refusal of the parent itself is no edit's to dismiss: it stays, said in
    the check and beside the start (the skill's §9: nothing auto-dismisses;
    the B1c review). Returns the check's text and the session's mode."""
    mode = dict(mode or {})
    parent = dict(mode.get("parent") or {})
    if parent.get("refused") and parent.get("refused") != REFUSED_SETTINGS:
        return gr.update(), mode
    if parent.get("refused"):
        parent["refused"] = None
        mode["parent"] = parent
    return f'<p class="shep-note">{_BRANCH_EDITED}</p>', mode


def _on_branch_guards(mode, *values):
    """A Branch field that a rule across settings reads another by changed
    (the scheduler, mixed precision; by the operator or by a check's
    prefill): each field read only under its guard shows while the parent's
    stage and task may change it (the last check's ``changeable``, which the
    session's parent record keeps) and the run would read it
    (`not_read_by_rules`), as the base form's do (`_on_base_guards`).
    `values` are the guards', in `rule_fields(BRANCH_FIELDS)` order."""
    dependent, unread = rule_unread(BRANCH_FIELDS, values)
    changeable = set(((mode or {}).get("parent") or {}).get("changeable") or ())
    return [gr.update(visible=name in changeable and name not in unread) for name in dependent]


def _continue_device(device):
    """Continue…'s Device starts from the Parameters' each time it opens."""
    return device if device in DEVICE_CHOICES else "auto"


def _on_continue_device_changed():
    """The device is part of the check (mixed precision takes effect only on
    CUDA): the last check no longer describes what the start will do. What
    was entered stays; it belongs to the checkpoint, not the device."""
    return _CONTINUE_PROMPT


def _on_parent_chosen(source, listed, manual, parents, ws, mode):
    """The session records the chosen parent (for the drawer's start and the
    dataset comparison), and the chosen listed checkpoint's details are
    shown for the drawer's operation (none for a typed path, whose Check
    shows what it read)."""
    mode = dict(mode or {})
    if not mode.get("drawer"):
        return gr.update(), gr.update(), gr.update()
    mode["parent"] = _chosen(source, listed, manual, parents, ws)
    item = (parents or {}).get(listed) if source != CONTINUE_FROM_PATH and listed else None
    return (mode, compare_html(mode["parent"], ws or {}),
            parent_details_html(item, operation_of(mode)))


def _strip_display_prefix(path: str) -> str:
    """Strip the UI display prefix (``SHEPHERD-Advanced/...`` -> ``...``)."""
    p = (path or "").strip()
    return p[len("SHEPHERD-Advanced/"):] if p.startswith("SHEPHERD-Advanced/") else p


def _parent_path(source: str, listed: Any, manual: Any, ws: Mapping[str, Any],
                 parents: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str],
                                                      Optional[Mapping[str, Any]]]:
    """``(path, why_not, listed_item)`` for the chosen parent, always one the
    server lists in the run bar's workspace and resolved from that list again
    (never a client path, `PLAN_TEST_RESULTS.md` D8, 2026-10-19): a listed one
    by its names; a typed one only locates a listed checkpoint
    (`server_lists.locate_checkpoint`), and any other file is refused unopened."""
    from src.api.services.server_lists import (
        ServerListRefused,
        locate_checkpoint,
        resolve_checkpoint,
    )
    from src.utils.checkpoint_paths import listing_key

    if source == CONTINUE_FROM_PATH:
        typed = _strip_display_prefix(manual or "")
        if not typed:
            return None, "enter a checkpoint path", None
        if not ws.get("name"):
            return None, "select a dataset in the run bar first", None
        try:
            architecture, run, filename = locate_checkpoint(ws.get("name"), typed)
        except ServerListRefused as exc:
            return None, redact(exc, workspaces_root()[0]), None
        item = (parents or {}).get(listing_key((architecture, run, filename)))
        if not item:
            # Only a model record the run list offers is continued or
            # branched (K6 decision 1), so a file without a model spec is
            # refused unopened.
            return None, ("the typed path is not a model record the run list offers (a file "
                          "without a model spec is never continued here). Refresh the list if "
                          "its run is new"), None
    else:
        item = (parents or {}).get(listed) if listed else None
    if not item:
        return None, "choose a checkpoint from the run list", None
    other = _other_workspace(item, ws)
    if other:
        return None, other.rstrip("."), None

    try:
        path = resolve_checkpoint(ws.get("name"), item["architecture"], item["run"],
                                  item["filename"])
    except ServerListRefused as exc:
        return None, f"it is no longer listed ({redact(exc, workspaces_root()[0])}). Refresh the list", None
    return str(path), None, item


def _preview_for(operation: str, parent: str, device: Optional[str], *, extend_epochs=None,
                 extend_lr=None, settings: Optional[Mapping[str, Any]] = None,
                 expected_sha256: Optional[str] = None) -> Dict[str, Any]:
    """The service's preview of the drawer's `operation`; `expected_sha256` is
    the model fingerprint shown, which the service compares on its read. A
    branch's (`preview_branch`) with the `settings` the drawer sends
    (`branch_sent`; none, a same-settings branch). A continuation's
    (`preview_continuation`) with Extra epochs and the Extra-epoch rate only
    where the parent takes them (`extend_if_finished`): the fields are the
    console's, and a value left in one from an earlier selection is not a
    request. Empty or 0 in either is none. The API and the CLI send them as
    given and are refused as before."""
    if operation == BRANCH:
        return training_manager.preview_branch(parent, device=device or "auto",
                                               requested=dict(settings or {}),
                                               expected_sha256=expected_sha256)
    epochs = int(extend_epochs) if extend_epochs else None
    return training_manager.preview_continuation(
        parent, device=device or "auto", extend_epochs=epochs,
        requested={"extend_lr": float(extend_lr)} if extend_lr else {},
        extend_if_finished=True, expected_sha256=expected_sha256)


def _changed_parent_action(source: Any) -> str:
    """What to do when the service refuses the parent as changed (its
    ``changed``), for where its fingerprint was shown: a listed parent's is
    the run list's, sent again until the list is read again, and a Refresh
    shows the file there now under the same option (`_on_refreshed`), which
    the check then reads; a typed path's is its last Check's."""
    if source == CONTINUE_FROM_PATH:
        return "Click Check checkpoint to read the file there now."
    return "Refresh the list, then check it again."


def _checked(operation: str, source, listed, manual, device, ws, parents, mode, *,
             extend_epochs=None, extend_lr=None, touched: Any = None,
             values: Sequence[Any] = (), starting: bool = False):
    """The check every Check checkpoint and the drawer's start run, for the
    drawer's `operation`: the parent resolved, the preview of the parent
    shown, the dataset compared. Returns (preview or None, why_not, the
    session's parent record, the settings a branch sends).

    **The model fingerprint shown goes to the service's preview, which
    compares it on its read** (root-cause round, P22-S1; no comparison here):
    the run list's, which its option names, for a listed parent; for a typed
    path, the one its last Check read and showed for that same file, when
    the start (`starting`) follows it (a Check is what shows it). The record
    keeps the digest shown, which the start sends. A refusal as changed gets
    the action for that source (`_changed_parent_action`).

    **A branch sends what the operator edited of its fields** (`branch_sent`:
    the Branch fields `values`, `touched` their record): each value its field
    spec does not take is refused here, by its label, before the parent is
    read, as the plan would refuse it; the rest the preview judges by the
    plan (`preview_branch`), which names the settings the parent's stage and
    task may change (kept in the record as ``changeable``, for the fields a
    rule shows).

    **The record keeps what a refusal refused** (``refused``,
    `_refusal_kind`), so the reason beside the start says its cause and what
    to do (`continue_refusal`), and an edit dismisses only a refusal of the
    settings (`_on_branch_edited`)."""
    path, why, item = _parent_path(source, listed, manual, ws or {}, parents or {})
    record = dict((mode or {}).get("parent") or _chosen(source, listed, manual, parents, ws))
    if path is None:
        record.update(refused=REFUSED_UNLISTED, checked=True)
        return None, why, record, {}
    if source == CONTINUE_FROM_PATH:
        shown = record.get("sha256") if starting and record.get("path") == path else None
    else:
        shown = (item or {}).get("sha256")
    settings: Dict[str, Any] = {}
    if operation == BRANCH:
        settings, problems = branch_sent(touched, values)
        if problems:
            preview = {"ok": False, "invalid_settings": True, "parent": path,
                       "reason": " ".join(problems)}
            record.update(chosen=True, checked=True, refused=_refusal_kind(preview))
            return preview, None, record, settings
    preview = _preview_for(operation, path, device, extend_epochs=extend_epochs,
                           extend_lr=extend_lr, settings=settings, expected_sha256=shown)
    if preview.get("changed"):
        preview = {**preview, "reason": f"{preview['reason']} {_changed_parent_action(source)}"}
    recorded = preview.get("dataset_fingerprint") or (item or {}).get("dataset_fingerprint")
    record.update(chosen=True, checked=True, refused=_refusal_kind(preview),
                  fingerprint=recorded, sha256=shown or preview.get("sha256"), path=path)
    if operation == BRANCH and preview.get("ok"):
        record["changeable"] = list(preview.get("changeable") or ())
    return preview, None, record, settings


def _nothing_to_check_html(why: Any) -> str:
    """The check's text when the drawer's check found no checkpoint the run
    list holds to read (`_parent_path`'s reason), for Check checkpoint and
    for the start, which checks first."""
    return f'<div class="shep-reason">Nothing to check: {r.e(why)}.</div>'


def _on_check_continue(request: gr.Request, operation, source, listed, manual, device,
                       extend_epochs, extend_lr, ws, parents, mode, touched, *values):
    """Check checkpoint: preview what the drawer's operation does from the
    chosen checkpoint (continuing it, or branching it with the settings
    edited, `values` the Branch fields', `touched` their record). It opens
    the checkpoint (SPEC_4 C3), so D8 is checked first, on this event's own
    request; refused, nothing is opened.

    Returns the check's text, the Extra epochs and Extra-epoch rate updates
    (each shown only where continuing the checkpoint takes it), the
    session's mode, the dataset comparison, and the Branch box and fields
    (`_branch_updates`).
    """
    keep = (gr.update(),) * (1 + len(BRANCH_FIELDS))
    access = operator_access(request)
    if not access.allowed:
        return (refusal_html(access), gr.update(),
                gr.update(), gr.update(), gr.update(), *keep)
    op = BRANCH if operation == BRANCH else CONTINUE
    mode = dict(mode or {})
    mode["operation"] = op
    preview, why, record, _settings = _checked(
        op, source, listed, manual, device, ws, parents, mode, extend_epochs=extend_epochs,
        extend_lr=extend_lr, touched=touched, values=values)
    mode["parent"] = record
    if preview is None:
        hidden = gr.update(visible=False, value=None)
        return (_nothing_to_check_html(why), hidden, hidden, mode, compare_html(record, ws or {}),
                *_branch_updates({}, op, touched, values))
    differs = continue_refusal(record, ws or {}, operation=op) is not None and preview.get("ok")
    text = _check_html(preview, source, differs=bool(differs), listed=listed, operation=op)
    if op == CONTINUE and preview.get("end") == "finished" and not preview.get("ok") \
            and not extend_epochs:
        text += '<p class="shep-note">Enter <b>Extra epochs</b> above, then click <b>Check checkpoint</b> again.</p>'
    return (text, _extra_epochs_update(preview, op), _extend_lr_update(preview, op), mode,
            compare_html(record, ws or {}), *_branch_updates(preview, op, touched, values))


def _on_resume(request: gr.Request, dataset, run, operation, ws, run_name, device, source,
               listed, manual, extend_epochs, extend_lr, parents, mode, touched, *values):
    """The drawer's start, Continue Training or Start branch: an operator
    control (D8, checked first on this event's own request; refused, nothing
    is opened or started), then the run bar's Dataset and the list's Run as
    this click's own request carries them (`dataset`, `run`; the Checkpoint
    is `listed`) against what the session read for them (`ws`, the listed
    parent's run in `parents`; `shell.unread_choice`: a choice whose reading
    has not landed, or failed, is refused, nothing checked or started,
    OPS-C-R2), then the same check as the preview, the dataset comparison,
    then the job runner's start with the full dataset fingerprint and the
    parent's model fingerprint this session showed.

    A continuation sends only operational fields (contract M3a-3): every
    learning setting comes from the checkpoint, so the training form's values
    are not used. Either operation trains a new run of its own (contract
    M3a-2), named by the run bar's Run name as a new base is (`run_name`,
    blank for "run"), as POST /api/v1/training/branch and train_model.py
    --run-name name it; an extension its Extra epochs and, for a parent whose rate
    ended at 0, its Extra-epoch rate, as the check judged them. A branch
    sends ``branch_from`` and the settings the operator edited of its fields
    (`branch_sent`), none for a same-settings branch (decision B1). The job
    runner and the training process each check again, the process on the
    parent the runner decided on (P22-S1; decision B2).

    Returns the start's notice (`notice_html`, in the drawer's footer beside
    the start: only a refusal, so led by the ✕ of a refusal), the check's
    text, the Extra epochs and Extra-epoch rate updates, the session's mode
    (the drawer closed once started) and the Branch box and fields.
    """
    access = operator_access(request)
    if not access.allowed:
        return (refusal_html(access), gr.update(), gr.update(), gr.update(),
                gr.update(), *(gr.update(),) * (1 + len(BRANCH_FIELDS)))
    item = ((parents or {}).get(listed) if source != CONTINUE_FROM_PATH and listed else None)
    unread = _shell().unread_choice(
        ("Dataset", dataset, (ws or {}).get("name")),
        *([("Run", run, _model_list().item_run_key(item))] if item else []))
    if unread:
        return (notice_html(f"Not started: {unread}", mark="error"), gr.update(), gr.update(),
                gr.update(), gr.update(), *(gr.update(),) * (1 + len(BRANCH_FIELDS)))
    # The parent and the workspace from one reading of the saved settings, as the
    # runner's start then checks it: each was read again, and an Apply between the
    # two gave the run a parent from one workspaces folder and a workspace from
    # another (the review of `88bbccd`, DS-R2's audit, 2026-12-01).
    said, text, extend, rate, mode, branch = start_from_one_reading(lambda: _resume(
        operation, ws, device, source, listed, manual, extend_epochs, extend_lr, parents, mode,
        touched, values, run_name=run_name))
    return notice_html(said, mark="error"), text, extend, rate, mode, *branch


def _resume(operation, ws, device, source, listed, manual, extend_epochs, extend_lr, parents,
            mode, touched=None, values: Sequence[Any] = (), *, run_name: Any = ""):
    """The drawer's start's work after D8: ``(sentence, check text, Extra
    epochs update, Extra-epoch rate update, mode, Branch box and fields)``,
    the sentence plain text: "" once started, and "" when the start's own
    check refuses it, whose refusal the drawer's footer says beside the start
    from the same record, by its cause and what to do (`continue_refusal`:
    "Start branch disabled: the check refuses a setting you edited; …", the
    dataset comparison's) and the check says why, a checkpoint the run list
    does not hold included ("Nothing to check: …"): the fact said once (the
    skill's §1.2; the B1c review measured the footer at 174 px when a generic
    reason and this notice said one refusal twice); a refusal nothing else
    says (no dataset, the job runner's own) is the sentence."""
    op = BRANCH if operation == BRANCH else CONTINUE
    mode = dict(mode or {})
    mode["operation"] = op
    keep = (gr.update(),) * (1 + len(BRANCH_FIELDS))
    row = (ws or {}).get("row") or {}
    fingerprint = workspace_fingerprint(ws)
    if not row or not fingerprint:
        return "Not started: select a dataset first.", gr.update(), gr.update(), gr.update(), \
            mode, keep
    preview, why, record, settings = _checked(
        op, source, listed, manual, device, ws, parents, mode, extend_epochs=extend_epochs,
        extend_lr=extend_lr, touched=touched, values=values, starting=True)
    mode["parent"] = record
    hidden = gr.update(visible=False, value=None)
    if preview is None:
        return ("", _nothing_to_check_html(why), hidden, hidden, mode,
                _branch_updates({}, op, touched, values))
    refusal = continue_refusal(record, ws, operation=op)
    text = _check_html(preview, source, differs=preview.get("ok") and refusal is not None,
                       listed=listed, operation=op)
    shown = (_extra_epochs_update(preview, op), _extend_lr_update(preview, op))
    branch = _branch_updates(preview, op, touched, values)
    if not preview.get("ok"):
        if op == CONTINUE and preview.get("end") == "finished" and not extend_epochs:
            text += ('<p class="shep-note">Enter <b>Extra epochs</b> above, then click '
                     '<b>Continue Training</b> again.</p>')
        return "", text, *shown, mode, branch
    if refusal:
        return "", text, *shown, mode, branch
    from src.api.services.server_lists import ServerListRefused

    try:
        directory = _workspace_path(row["name"])
    except ServerListRefused:
        return (f"Not started: {row['name']} is no longer listed by the server.", text, *shown,
                mode, branch)
    config: Dict[str, Any] = {
        "data_dir": str(directory),
        "run_name": (run_name or "").strip(),
        "device": device or "auto",
        "compile": bool(load_runtime_settings().get("torch_compile", False)),
    }
    if op == BRANCH:
        config.update(settings, branch_from=preview["parent"])
    else:
        config["resume_from"] = preview["parent"]
        if preview["mode"] == "extend":
            # What the check judged: its epochs, and the rate it set for
            # the groups at 0 when the parent has one.
            config["extend_epochs"] = preview["stage"]["target_epochs"]
            rate = (preview["stage"].get("schedule") or {}).get("extend_lr")
            if rate is not None:
                config["extend_lr"] = rate
    result = training_manager.start_training(config, expected_dataset_fingerprint=fingerprint,
                                             expected_parent_sha256=record["sha256"])
    if result.get("success"):
        mode.update(drawer=False, parent={}, confirm=None)
        return "", text, *shown, mode, branch
    said = page_words(not_started(result.get("error")))
    if result.get("parent_changed"):  # changed after this check's own read
        said = f"{said} {_changed_parent_action(source)}"
    return said, text, *shown, mode, branch


def _toggle_continue_source(source):
    """The run list's two selects, its Refresh and the chosen checkpoint's
    details, or the typed path."""
    from_list = source != CONTINUE_FROM_PATH
    return (gr.update(visible=from_list), gr.update(visible=from_list),
            gr.update(visible=from_list), gr.update(visible=from_list),
            gr.update(visible=not from_list))

# =============================================================================
# Help
# =============================================================================
#: What each editable field of the Model accordion is (its help's lead), by
#: its spec field's dotted path (`spec_form_fields`); `spec_field_help` adds
#: the reference base spec's value and the source the reference recipe names.
SPEC_FIELD_WORDS = {
    "input.dim": "The width of each node's learned input vector.",
    "input.type_embedding": "Adds a learned vector for each node's type to its input vector.",
    "encoder.layers": "The encoder's GATv2 layers. The sampler takes one hop per layer.",
    "encoder.hidden": "Each head's width in the middle layers. The first layer multiplies it.",
    "encoder.output": "Each head's width in the last layer. The encoder's output is this × heads.",
    "encoder.heads": "Attention heads in every layer, their outputs concatenated.",
    "encoder.first_hidden_multiplier": "The first layer's width per head is Hidden × this.",
    "encoder.dropout": "Dropout after every layer but the last: a fraction, 0 or more and under 1.",
    "encoder.attention_dropout": "Dropout on each layer's attention weights: 0 or more and under 1.",
    "encoder.attention_slope": "The negative slope of the leaky ReLU in GATv2's attention scores.",
    "encoder.activation_slope": "The negative slope of the leaky ReLU after every layer but the last.",
    "encoder.relation_edge_dim": ("The width of a learned relation vector on each message-passing "
                                  "edge."),
    "encoder.add_self_loops": "Each node also attends to itself, through an added self-loop edge.",
    "encoder.share_weights": "One weight matrix for both ends of each message.",
    "encoder.concat": "Joins the heads' outputs. GATv2 needs it on, its width being output × heads.",
    "encoder.residual": "Adds each layer's input, projected, to its output.",
    "lp_head.margin": "The hinge loss margin: how far a positive edge's score should beat its negative's.",
}
#: What a spec field's reference is, where it is not a tunable default.
_SPEC_CLOSINGS = {
    "encoder.concat": "not a tuned value. The source's GATv2 concatenates its heads.",
}
#: The `REFERENCE_SOURCES` entry a spec field's reference value comes from,
#: where it is not the field's own path: the attention defaults are one
#: entry, the first layer's doubling is the hidden width's, the margin the
#: LP head's.
_SPEC_SOURCE_KEYS = {
    "encoder.attention_dropout": "encoder.attention",
    "encoder.attention_slope": "encoder.attention",
    "encoder.add_self_loops": "encoder.attention",
    "encoder.share_weights": "encoder.attention",
    "encoder.first_hidden_multiplier": "encoder.hidden",
    "lp_head.margin": "lp_head",
}


def spec_field_help(spec_field: SpecField) -> Tuple[str, str]:
    """A Model accordion field's help, ``(title, text)``: its label (the
    field's, `r.field_words`), what it is (`SPEC_FIELD_WORDS`), then the
    reference base spec's value with the source the reference recipe names
    for it, in a trailing "Ref:" line, or that this build's reference spec
    sets it where the recipe names none."""
    shown = r.setting_words(spec_field.path, spec_field.reference)
    source = REFERENCE_SOURCES.get(_SPEC_SOURCE_KEYS.get(spec_field.path, spec_field.path))
    text = f"{SPEC_FIELD_WORDS[spec_field.path]}\n\n"
    if source is None:
        text += f"Reference: {shown}, this build's reference spec."
    else:
        closing = _SPEC_CLOSINGS.get(spec_field.path, _PROVISIONAL)
        text += f"Reference: {shown}, {closing}\n{REF_PREFIX} {source}"
    return r.field_words(spec_field.path.split(".", 1)[1]), text


#: The fields' help, behind the shared ⓘ (`src/webui/components/help.py`):
#: ``{elem_id: (title, text)}``, registered by the tab builder. Only a
#: state-bearing text stays in ``info=``.
FIELD_HELP = {
    "shep-train-dataset": (
        "Dataset",
        "The workspace to train on, from the server's list as on Research › Datasets.\n\n"
        "- Choosing one only reads it. Nothing changes on the server.\n"
        "- Start sends the dataset fingerprint shown with the run.\n"
        "- The server refuses the start if the workspace changed since.",
    ),
    "run_name": (
        "Run name",
        "Optional. It names the new run's folder, always a new folder of its own.\n\n"
        "- Kept: letters, digits and hyphens\n"
        "- Blank: the name \"run\"\n"
        "- Also names: a continued or branched run\n"
        "- Shown: in the run view once training starts\n"
        "Ref: runs/<arch>/<time>_<name>_<id>/ in the workspace",
    ),
    # The base form: each setting's label, what it is, and the value a run
    # takes without it, with its source (`setting_help`).
    **{name: setting_help(name, *base_references()) for name in BASE_FIELDS},
    "device": (
        "Device",
        "Where the run trains. It never falls back to the CPU on its own.\n\n"
        "- auto: the GPU (CUDA). With no CUDA device visible, Start is refused.\n"
        "- cpu: for development, recorded as asked.\n"
        "- Continue… has its own Device, which starts from this one.",
    ),
    "continue_operation": (
        "Operation",
        "Both train a new run from the chosen checkpoint, which never changes.\n\n"
        "- Continue: resume a paused run, or extend a finished one by Extra epochs\n"
        "- Continue keeps: every setting of the checkpoint\n"
        "- Branch: a new run from its weights, with a new optimizer and schedule\n"
        "- Branch changes: what its stage allows, or none for the same settings",
    ),
    "manual_checkpoint": (
        "Checkpoint path",
        "A checkpoint by its typed path, instead of the run list's Run and Checkpoint.\n\n"
        "- Found: only a checkpoint that list has, this dataset's bases and task models\n"
        "- Refused, unopened: any other file\n"
        "- Checked: as a listed one is, never continued without a model spec\n"
        "- Back: \"Choose from the list instead ›\" returns to the run list",
    ),
    "continue_run": (
        STEP_RUN,
        "The run to continue or branch from, latest first.\n\n"
        "- Each option: its name or start time, then architecture and start time\n"
        "- Directory: in the table under Checkpoint\n"
        "- Chosen run: never changed, as either trains a new run of its own",
    ),
    "checkpoint_dropdown": (
        STEP_CHECKPOINT,
        "The chosen run's checkpoints, newest first, each by what the file is.\n\n"
        "- Latest save: last.pt, the run's last training state\n"
        "- Best, by its metric: the best recorded value in its direction, ties shared\n"
        "- Top-k save: another file the run kept by that metric\n"
        "- Metric: the Trainer's validation figure, never a test result\n\n"
        "The table under it names the file and the model fingerprint the server checks.",
    ),
    "continue_device": (
        "Device",
        "Where the new run trains: Parameters' Device, each time Continue… opens.\n\n"
        "- auto: the GPU (CUDA). With no CUDA device visible, the start is refused.\n"
        "- cpu: for development, recorded as asked.\n"
        "- Check checkpoint, Continue Training and Start branch all use it.\n"
        "- Mixed precision needs CUDA. The check says when it would not hold here.",
    ),
    "extend_epochs": (
        EXTEND_WORDS["extend_epochs"],
        "Extra epochs for a finished run, trained at the fixed rate the check shows.",
    ),
    "extend_lr": (
        EXTEND_WORDS["extend_lr"],
        "The Extra epochs' rate in the parameter groups whose rate ended at 0.\n\n"
        "Shown only for such a checkpoint: at 0, those groups would not train.\n"
        "No rate is guessed. The other groups keep the rate they ended at.",
    ),
    # The Branch fields: each setting's label, what it is, where it starts.
    **{f"branch_{name}": branch_setting_help(name) for name in BRANCH_FIELDS},
    # The Model accordion's fields: what each is, its reference and source.
    **{field.elem_id: spec_field_help(field) for field in spec_form_fields() if field.editable},
    "shep-train-view-run": (
        "Viewing",
        "The run whose curves and Export CSV the run view shows.\n\n"
        "- Options: the dataset's runs, latest first, by name or start time\n"
        "- Choosing one: changes only the view, never the run bar's training job\n"
        "- Beside it: how the run stands to that job, running or past\n"
        "- A later job: shown as it starts, its directory in Details",
    ),
}

#: The ⓘ inside the page's rendered HTML.
TOPIC_HELP = {
    "training-charts": (
        "Chart gestures",
        charts.GESTURES + "\n\n"
        "- Wheel: the epoch axis zooms all charts, a value axis its chart, a plot both\n"
        "- Keys, a chart focused: + and − zoom, x or y one axis, Shift zooms out\n"
        "- More keys: arrows pan, End shows the latest epochs, 0 resets\n"
        "- View: kept per run in this tab, its epochs never below 0\n\n"
        "Zoomed in on a live run, a button counts the new epochs beyond the view.",
    ),
}


# =============================================================================
# The page
# =============================================================================
def create_training_tab(ctx: Any) -> None:
    """Build Research › Prepare › Training (the page contract:
    `src/webui/shell.py`). `ctx` gives the help registry, the shared timers,
    the cross-links, the chips' read after every gated act and this session's
    run-bar workspace (``ctx.training_workspace``)."""
    ctx.help.fields(FIELD_HELP)
    ctx.help.topics(TOPIC_HELP)

    ws = gr.State(empty_workspace())
    mode = gr.State({})
    cache = gr.State({})
    # The fast poll's own record (its reads kept by time, `POLL_READS`, and the
    # GPU slot it saw last, for the chips): only it writes it.
    polled = gr.State({})
    dismissed = gr.State([])
    parents = gr.State({})
    # The run view's choice in its Viewing select (`_on_view_run`; read by
    # every render, `viewed_run`): only the select's input writes it.
    viewing = gr.State({})

    with gr.Column(elem_id="shep-train", elem_classes=["shep-train"]):
        # ------------------------------------------------------------- run bar
        # Its own height, never a share of the page's (scale 0: Gradio writes
        # a column's scale inline as its flex-grow, which the style sheet does
        # not outrank; at 1 the run bar took half the room the run view left
        # and drew it blank under its rows, BACKLOG 52 F).
        with gr.Column(elem_id="shep-train-runbar", elem_classes=["shep-runbar"],
                       scale=0) as runbar:
            # **Two groups** (L8 §2; SW-LK5): what you set over what it is (the
            # Dataset select and Run name, then the facts slot under Dataset: the
            # identity, or the one dataset-level cause), and what you do over what
            # is happening (Start, Continue… and Stop with an action-level cause's
            # phrase, then the job's state on the actions' edge). Narrowing moves
            # the run group whole under the set group. The one-line form,
            # [Dataset][identity][Run name][actions] ○ state, only while the facts
            # are the identity, no phrase is drawn and its line holds it (the
            # render's `style.FIT`, the shared fit measuring the wide form, the
            # bar's groups unwrapped: R-38). The facts slot follows Dataset in the
            # page's order, as its helper line, so the one-line form reads in it.
            with gr.Column(elem_classes=["shep-rb-wide", FIT_WIDE], min_width=0):
                # Each group a bar of its own (the shared bar rules, `style.py`): its fields or
                # actions wrap whole, a group too wide for its line stacks inside itself (the
                # layout pass's mark), and its second row is the bar's note, the group's width:
                # the facts slot under the fields, the job's state under the actions. The run
                # group takes the room its line leaves (the shared grow group, its basis its
                # actions: a note adds no width), so the state has that room and the actions
                # stand beside the fields wherever they fit (RB-WRAP-1). No minimum, ``nowrap``
                # or grid of the page's own (DR-5: the set group's grid kept Dataset and Run
                # name on one row, past the panel at 640 x 360).
                with gr.Row(elem_classes=["shep-bar", "shep-rb-bar"]):
                    with gr.Row(elem_classes=["shep-grp", "shep-grp-wrap", "shep-bar",
                                              "shep-rb-set"]):
                        with gr.Row(elem_classes=["shep-grp", "shep-rb-data"]):
                            dataset = gr.Dropdown(label="Dataset", choices=[], value=None,
                                                  elem_id="shep-train-dataset", scale=0,
                                                  min_width=0, container=False)
                        with gr.Row(elem_classes=["shep-grp", "shep-rb-name"]):
                            # A name's width by its role (R-WIDTH, the owner's D12).
                            run_name = gr.Textbox(label="Run name", value="", max_lines=1,
                                                  elem_id="run_name", scale=0, min_width=0,
                                                  container=False, elem_classes=[NAME_ROLE])
                        chip = plain_html(chip_html(None), elem_id="shep-train-chip",
                                          elem_classes=["shep-bar-note"], js_on_load=_POPOVER_JS)
                    with gr.Row(elem_classes=["shep-grp", "shep-grp-wrap", "shep-grp-grow",
                                              "shep-bar", "shep-rb-run"]):
                        with gr.Row(elem_classes=["shep-grp", "shep-rb-act"]):
                            # Labelled by the render's one gated-button rule (`ACTION_LABELS`).
                            start_btn = gr.Button(ACTION_LABELS["start"], variant="primary",
                                                  interactive=False, scale=0,
                                                  elem_id="shep-train-start")
                            cont_btn = gr.Button(ACTION_LABELS["cont"], interactive=False,
                                                 scale=0, elem_id="shep-train-continue")
                            stop_btn = gr.Button(ACTION_LABELS["stop"], variant="secondary",
                                                 interactive=False, scale=0,
                                                 elem_id="shep-train-stop",
                                                 elem_classes=["shep-stop"])
                            why = plain_html("", elem_id="shep-train-why",
                                             elem_classes=["shep-beside"],
                                             js_on_load=r.TRIGGER_JS)
                        pill = plain_html(pill_html({"status": "idle"}), elem_id="shep-train-pill",
                                          elem_classes=["shep-bar-note"])
            # Stop asks first, in the code's words (contract M3a): the question
            # a row of its own, its two answers under it. The question and
            # Check (in the drawer) are reached only through a Stop or a
            # Continue… D8 allowed, so they show no lock (the skill's §3);
            # their handlers check their own request again.
            with gr.Row(elem_classes=["shep-bar", "shep-rb-confirm"]):
                stop_text = plain_html("", elem_id="shep-train-stop-text",
                                       elem_classes=["shep-bar-note"])
                with gr.Row(elem_classes=["shep-grp", "shep-rb-confirm-act"]):
                    stop_confirm_btn = gr.Button("■ Stop training", variant="stop", scale=0,
                                                 elem_id="shep-train-stop-confirm")
                    stop_keep_btn = gr.Button("Keep training", scale=0,
                                              elem_id="shep-train-stop-keep")
            notice = plain_html("", elem_id="shep-train-notice")
        banner = plain_html("", elem_id="shep-train-banner", js_on_load=_BANNER_JS)

        with gr.Row(elem_id="shep-train-page", elem_classes=["shep-page", "shep-train-page"],
                    equal_height=False) as page:
            # ------------------------------------------------------- parameters
            # Each panel sized by what it holds (`style.py`'s ``shep-sized``,
            # its basis, share and minimum in `PAGE_CSS`), not by a share fitted
            # to one window.
            with gr.Column(elem_id="shep-train-params", elem_classes=["shep-panel", "shep-sized"],
                           min_width=0):
                # Stacked, the body starts as the reader chose in Settings › Display
                # (shown by default, folded, or by the room) and "Hide" / "Show" folds and
                # opens it (R-60; the owner's D9 of 2026-11-25: `FOLD_JS`); side by side the
                # body is always shown and the toggle is not.
                plain_html('<div class="shep-panel-hd"><h2>Parameters</h2>'
                           '<span class="shep-panel-right">for the next base run</span>'
                           '<button type="button" class="shep-link shep-train-fold" '
                           'aria-expanded="true" aria-controls="shep-train-params-bd">'
                           'Hide</button></div>',
                           elem_id="shep-train-params-hd", js_on_load=FOLD_JS)
                with gr.Column(elem_id="shep-train-params-bd",
                               elem_classes=["shep-train-bd", "shep-form-dense"]):
                    # What a new base takes (decision S1), each field starting at
                    # the value the run takes without it: the common settings
                    # first, the rest one click away, a setting the run would not
                    # read hidden (decision S3); the model spec by its fields.
                    references, _sources = base_references()
                    unread = not_read_by_rules(references)
                    fields: Dict[str, Any] = {}
                    # The common settings are short numbers: their grid's columns are a
                    # number's width (`NUMBER_GRID`), so they share lines where the panel
                    # has the room and Device follows them in view (D4, D12).
                    with gr.Row(elem_classes=["shep-field-grid", NUMBER_GRID]):
                        for name in BASE_FIELDS[:BASE_SHOWN]:
                            fields[name] = setting_field(name, references[name], elem_id=name)
                        device = device_field("device")
                    with gr.Accordion("More training settings", open=False,
                                      elem_id="shep-train-more"):
                        with gr.Row(elem_classes=["shep-field-grid"]):
                            for name in BASE_FIELDS[BASE_SHOWN:]:
                                fields[name] = setting_field(name, references[name],
                                                             elem_id=name,
                                                             visible=name not in unread)
                    with gr.Accordion("Model", open=False, elem_id="shep-train-model"):
                        plain_html(f'<p class="shep-note">{r.e(MODEL_NOTE)}</p>'
                                   f'{spec_facts_html()}', elem_id="shep-train-spec-facts")
                        if len(architecture_choices()) > 1:
                            fields[ARCHITECTURE] = gr.Radio(
                                label=spec_key_words(ARCHITECTURE),
                                choices=architecture_choices(),
                                value=_spec_reference(ARCHITECTURE),
                                elem_id="spec-encoder-kind")
                        for section in SPEC_SECTIONS:
                            plain_html(f'<h3 class="shep-train-sub">'
                                       f'{r.e(r.field_words(section))}</h3>',
                                       elem_id=f"shep-train-spec-{section}")
                            with gr.Row(elem_classes=["shep-field-grid"]):
                                for spec_field in spec_form_fields():
                                    if spec_field.editable and spec_field.path.startswith(
                                            f"{section}."):
                                        fields[spec_field.path] = value_field(
                                            spec_field.kind,
                                            r.field_words(spec_field.path.split(".", 1)[1]),
                                            spec_field.reference, elem_id=spec_field.elem_id,
                                            info=FIELD_FORMATS.get(spec_field.path))
                    # What the operator set (decision S2), and Reset to reference.
                    # The line beside Reset only while it is one line (`shep-beside`).
                    with gr.Row(elem_classes=["shep-train-setby-row", "shep-beside-row"]):
                        set_by = plain_html(set_by_you_html(dict(zip(
                            base_form_keys(), base_form_defaults(), strict=True)), []),
                            elem_id="shep-train-setby", elem_classes=["shep-beside"])
                        reset_btn = gr.Button("Reset to reference", size="sm", scale=0,
                                              elem_id="shep-train-reset")
                    # torch.compile is configured in the Runtime Settings tab (it is an
                    # execution/runtime knob, applied per training run).
                base_fields = [fields[key] for key in base_form_keys()]

            # ------------------------------------------------- Continue… drawer
            # Numbered steps (the skill's §4): what to do (Continue or Branch),
            # 1. Run, 2. Checkpoint, 3. Check, then 4. Start in the footer, the
            # start beside its reason (the skill's §9); the body scrolls above
            # it when it does not fit, the footer never.
            with gr.Column(elem_id="shep-train-drawer", elem_classes=["shep-panel", "shep-sized"],
                           min_width=0):
                with gr.Row(elem_classes=["shep-panel-hd", "shep-drawer-hd"]):
                    plain_html(f'<h2>{r.e(DRAWER_TITLE)}</h2><span class="shep-muted">in place of '
                               'the parameters</span>',
                               elem_id="shep-train-drawer-title")
                    close_btn = gr.Button("Close", scale=0, elem_id="shep-train-drawer-close",
                                          elem_classes=["shep-x-btn"])
                with gr.Column(elem_id="shep-train-drawer-bd",
                               elem_classes=["shep-train-bd", "shep-form-dense"]):
                    continue_operation = gr.Radio(choices=OPERATION_CHOICES, value=CONTINUE,
                                                  label="Operation",
                                                  elem_id="continue_operation")
                    # The source: the run list, or a typed path behind the
                    # link beside the list's note (R-49); the source itself is
                    # this radio, kept out of view, which the link sets.
                    continue_source = gr.Radio(choices=[CONTINUE_FROM_LIST, CONTINUE_FROM_PATH],
                                               value=CONTINUE_FROM_LIST, label="Checkpoint source",
                                               visible="hidden", elem_id="continue_source")
                    with gr.Row(elem_classes=["shep-train-source-row"]):
                        parents_note = plain_html("", elem_id="shep-train-parents-note")
                        source_link = plain_html(source_link_html(CONTINUE_FROM_LIST),
                                                 elem_id="shep-train-source-link",
                                                 js_on_load=r.TRIGGER_JS)
                    # Two steps (the GB10 WebUI recheck: one option per file, each the
                    # run, epoch, file, kind and fingerprint, read as a wall of text):
                    # the run, then its checkpoint, each in a few words; the chosen
                    # file's details in a table under them.
                    # The parent's source field: the run list's Run with its Refresh, or the
                    # typed path, a path's width by its role (R-WIDTH, the owner's D12: it
                    # grows with its row from its floor), in the row the source shows.
                    with gr.Row(elem_classes=["shep-train-parent-row", "shep-field-row"]):
                        continue_run = gr.Dropdown(label=STEP_RUN, choices=[], value=None,
                                                   elem_id="continue_run")
                        refresh_ckpt_btn = gr.Button("Refresh", size="sm", scale=0,
                                                     elem_id="shep-train-refresh")
                        manual_checkpoint = gr.Textbox(label="Checkpoint path", value="",
                                                       max_lines=1, visible=False,
                                                       elem_id="manual_checkpoint",
                                                       elem_classes=[PATH_ROLE])
                    checkpoint_dropdown = gr.Dropdown(label=STEP_CHECKPOINT, choices=[],
                                                      value=None, elem_id="checkpoint_dropdown")
                    parent_details = plain_html("", elem_id="shep-train-parent-details")
                    # The chosen parent's dataset against the run bar's, one
                    # line under its details (R-48).
                    compare = plain_html("", elem_id="shep-train-compare")
                    # The device is part of the check, so it is here, not only
                    # in the parameters the drawer covers.
                    continue_device = device_field("continue_device")
                    # Extra epochs (shown for a finished checkpoint) and its rate
                    # (for one whose rate ended at 0) beside Check checkpoint,
                    # above what the check says (M5-3: under a long result it
                    # fell below the fold at 1920 x 1080).
                    # Step 3 is a bar (the shared bar rules): its group, the step's name, the
                    # extra epochs and their rate where shown, and Check checkpoint, wraps whole,
                    # and the step's prompt is the group's full-width note under it (DR-11: a
                    # two-line note beside the button).
                    with gr.Row(elem_classes=["shep-bar", "shep-train-check-row"]):
                        with gr.Row(elem_classes=["shep-grp", "shep-train-check-grp"]):
                            plain_html(f'<span class="shep-step">{STEP_CHECK}</span>',
                                       elem_id="shep-train-step-check")
                            # No widget minimum: hidden and empty, a Number is sent as
                            # 0, which a minimum would reject before any handler runs.
                            # Empty or 0 means "not extending" (and "no rate"); the
                            # run plan refuses below 1 (and a rate of 0 or less).
                            extend_epochs = gr.Number(label=EXTEND_WORDS["extend_epochs"],
                                                      value=None, precision=0, visible=False,
                                                      elem_id="extend_epochs", scale=0,
                                                      min_width=0, elem_classes=[NUMBER_ROLE])
                            extend_lr = gr.Number(label=EXTEND_WORDS["extend_lr"], value=None,
                                                  visible=False, elem_id="extend_lr", scale=0,
                                                  min_width=0, elem_classes=[NUMBER_ROLE])
                            # A normal secondary button, the step's action (R-48:
                            # a small one read as a chip).
                            check_continue_btn = gr.Button("Check checkpoint", scale=0,
                                                           elem_id="shep-train-check")
                        check_prompt = plain_html(check_prompt_html(CONTINUE),
                                                  elem_id="shep-train-check-prompt",
                                                  elem_classes=["shep-bar-note"])
                    continue_preview = plain_html(_CONTINUE_PROMPT, elem_id="continue_preview")
                    # Branch: the settings its parent's stage and task may
                    # change, each the one field of its setting, shown after a
                    # check at the parent's value (`_branch_updates`).
                    with gr.Column(visible=False, elem_id="shep-train-branch") as branch_box:
                        plain_html('<h3 class="shep-train-sub">Settings to change</h3>'
                                   '<p class="shep-note">Each starts at the parent’s value. '
                                   'Only a field you edit is sent. Edit none for the same '
                                   'settings.</p>', elem_id="shep-train-branch-hd")
                        with gr.Row(elem_classes=["shep-field-grid"]):
                            branch_fields = [setting_field(name, _branch_field_value(name),
                                                           elem_id=f"branch_{name}",
                                                           visible=False)
                                             for name in BRANCH_FIELDS]
                # The footer is a bar (`style.py`'s ``shep-bar``): the step and
                # the start, one group, then the start's reason and its last
                # notice, each a row of its own under them (the skill's §2: a
                # message never shares a row with a button).
                with gr.Row(elem_id="shep-train-drawer-ft", elem_classes=["shep-panel-ft",
                                                                           "shep-bar"]):
                    with gr.Row(elem_classes=["shep-grp", "shep-train-ft-start"]):
                        plain_html(f'<span class="shep-step">{STEP_START}</span>',
                                   elem_id="shep-train-step-start")
                        # Labelled by the render's one gated-button rule
                        # (`ACTION_LABELS`, by the operation: `start_label`).
                        resume_btn = gr.Button(ACTION_LABELS["resume"], variant="primary",
                                               interactive=False, scale=0,
                                               elem_id="shep-train-resume")
                    drawer_reason = plain_html("", elem_id="shep-train-drawer-why",
                                               elem_classes=["shep-bar-note"])
                    drawer_notice = plain_html("", elem_id="shep-train-drawer-notice",
                                               elem_classes=["shep-bar-note"])

            # ------------------------------------------------------- run view
            with gr.Column(elem_id="shep-train-runview", elem_classes=["shep-panel", "shep-sized"],
                           min_width=0):
                # Three rows (`PAGE_CSS`): the header (the Viewing select, the
                # run viewed's relation to the training job, its state and
                # Details), the charts, and the resources line.
                with gr.Row(elem_id="shep-train-rv-top", elem_classes=["shep-panel-hd"]):
                    view_run = gr.Dropdown(label="Viewing", choices=[], value=None,
                                           interactive=False, elem_id="shep-train-view-run",
                                           scale=0, min_width=240, container=False)
                    run_head = plain_html("", elem_id="shep-train-run-head",
                                          js_on_load=_POPOVER_JS)
                figure = charts.chart_figure(
                    key="training", elem_id="shep-train-charts", series_fn=training_chart_series,
                    csv_fn=training_chart_csv, help_key="training-charts",
                    empty=charts.LOADING)
                resources = plain_html(_IDLE_RESOURCE_HTML, elem_id="resource_display")

    # =========================================================================
    # Wiring
    # =========================================================================
    # Explicit is what the operator touched (decision S2): the base form's
    # record, the browser's (`touched_record`), which Start's own request
    # carries. Each field's input (never a value a page writes) adds it there,
    # then (chained after it) says the line again; the line's last input is
    # always said ("always_last": an input while the one before is answered is
    # sent after it, never dropped). Reset to reference clears the record and
    # writes every field's starting value.
    touched = touched_record("shep-train-touched")
    for key, field in zip(base_form_keys(), base_fields, strict=True):
        record_touches(field, key, touched).then(
            _on_base_input, inputs=[touched, *base_fields], outputs=[set_by],
            queue=False, trigger_mode="always_last", show_progress="hidden")
    reset_btn.click(_on_base_reset, inputs=None, outputs=[touched, set_by, *base_fields],
                    queue=False, show_progress="hidden")
    # A setting a rule across settings reads only under its guard is shown while
    # the run would read it (decision S3): its guards' change, by the operator
    # or by Reset, shows or hides it.
    dependent, guards = rule_fields()
    gr.on(triggers=[fields[name].change for name in guards], fn=_on_base_guards,
          inputs=[fields[name] for name in guards],
          outputs=[fields[name] for name in dependent], queue=False, show_progress="hidden")
    view_outputs = [ws, dataset, chip, pill, why, start_btn, cont_btn, stop_btn,
                    resume_btn,
                    runbar, page, run_name, banner, run_head, view_run, figure, drawer_reason,
                    ctx.training_workspace, cache]
    view_inputs = [ws, mode, cache, dismissed, viewing]
    # Every render writes the run bar and the run view drawn from the session's
    # selection, and may write the workspace itself (a running job's dataset),
    # so every one is in the group of the workspace's writers
    # (`shell.TRAINING_SELECTION_CONCURRENCY`): it runs after those asked
    # before it, from what they wrote, and its answer is never applied after
    # the answer of one asked after it.
    in_order = ctx.training_workspace_writes
    view_step = {"fn": _render_view, "inputs": view_inputs, "outputs": view_outputs,
                 "show_progress": "hidden", **in_order}
    # In the group an event can wait as long as the one before it runs, and with
    # Gradio's defaults the browser does not send a listener's trigger while its
    # event waits (an input's "once" is dropped; a change's "always_last" is sent
    # once, with the first trigger's data): with "multiple" each choice of the
    # workspace joins, and the last one asked is the one that stays.
    every_one = {"trigger_mode": "multiple"}
    # The fast poll's hand-off of a change it found (`_poll`).
    changed = gr.JSON(value=None, visible=False, elem_id=CHANGED_ID)

    # The page shown: the list read again, then the run bar whole, in that order;
    # then the page's panels marked as showing the session's selection (`ANSWERED_JS`:
    # the Automatic choice's fold waits for it, `FOLD_JS`).
    ctx.on_page_open(TRAINING, {
        "fn": _open, "inputs": [ws, ctx.training_workspace],
        "outputs": [ws, dataset, chip, ctx.training_workspace, cache, resources],
        "show_progress": "hidden", **in_order}).then(**view_step).then(None, js=ANSWERED_JS)

    # The shell's timers (outside gr.Tabs), read-only polls without the queue.
    # The fast one writes the chips, and hands every change of a piece (the
    # pill's included) to a queued render in the group. That render reads
    # everything at its turn, so the token's default trigger ("always_last") is
    # the one wanted: tokens given while one render waits need one more render,
    # not one each.
    # The training job's state as the fast poll reads it on every page: a change while the reader
    # is on another page is a toast that says the event and to open Training (`JOB_SUBJECT`); the
    # run bar's state and a failed run's notice hold the cause and the actions (PLAN §6).
    marks = notify.away_notices(page=TRAINING, location=ctx.location,
                                describe=notify.job_event(lambda _job: JOB_SUBJECT, "Training"),
                                elem_id="shep-train-job-marks")
    ctx.timer_fast.tick(_poll, inputs=[ctx.location, *view_inputs, polled],
                        outputs=[changed, ctx.chips, marks, polled],
                        queue=False, show_progress="hidden")
    changed.change(**{**view_step, "fn": _render_changed, "inputs": [*view_inputs, polled]})
    ctx.timer_slow.tick(_poll_resources, inputs=[ctx.location], outputs=[resources],
                        queue=False, show_progress="hidden")

    # The run bar's dataset.
    picked = _shell().picked
    picked(dataset)(_on_dataset, inputs=[dataset, mode],
                    outputs=[ws, chip, ctx.training_workspace, mode, notice],
                    show_progress="hidden", **in_order, **every_one).then(**view_step)
    # The run view's run (the session's view choice, then the render that
    # draws it), in the same group: a render drawn from an older choice is
    # never applied after a newer one's.
    picked(view_run)(_on_view_run, inputs=[view_run, ws], outputs=[viewing],
                     show_progress="hidden", **in_order, **every_one).then(**view_step)
    # The session's workspace changed (a hand choice above writes it, and so
    # do Datasets' "Use for training ›" and a render that follows a job
    # running in another workspace): with Continue… open, the parent list
    # follows it (a gated listing, then the chosen parent, the run bar and the
    # chips again). A follow therefore costs its render and this chain.
    chosen_step = {"fn": _on_parent_chosen,
                   "inputs": [continue_source, checkpoint_dropdown, manual_checkpoint, parents, ws,
                              mode], "outputs": [mode, compare, parent_details],
                   "show_progress": "hidden", **in_order}
    # The drawer's record of the Branch fields the operator edited, the
    # browser's, as the base form's (`touched_record`).
    branch_touched = touched_record("shep-train-branch-touched")
    # What a check leaves once what it described changed (`_cleared_check`).
    check_cleared = [extend_epochs, extend_lr, continue_preview, drawer_notice, branch_touched,
                     branch_box]
    ctx.training_workspace.change(_on_training_workspace, inputs=[ctx.training_workspace, ws, mode],
                                  outputs=[ws, dataset, chip, mode],
                                  show_progress="hidden", **in_order, **every_one).then(
        _relist_parents, inputs=[ws, mode],
        outputs=[parents, continue_run, checkpoint_dropdown, parents_note, compare,
                 *check_cleared], show_progress="hidden", **in_order).then(**chosen_step).then(
        **view_step).then(**ctx.chip_refresh)
    def _on_chip_click(evt: gr.EventData):
        """The chip's "All datasets ›": Research › Datasets."""
        return ctx.go("datasets") if r.event_act(evt) == "datasets" else ctx.no_nav()

    def _on_reason_click(evt: gr.EventData):
        """The phrase's "Open Test ›" (a test run holds the GPU): Research › Test."""
        return ctx.go("test") if r.event_act(evt) == "open-test" else ctx.no_nav()

    chip.click(_on_chip_click, inputs=None, outputs=ctx.nav_outputs, show_progress="hidden")
    why.click(_on_reason_click, inputs=None, outputs=ctx.nav_outputs, show_progress="hidden")
    banner.click(_on_banner_click, inputs=[dismissed, cache], outputs=[dismissed],
                 show_progress="hidden", **in_order).then(**view_step)

    # Start, Stop.
    # Start also closes a Stop confirmation left from an earlier job. It
    # carries the run bar's Dataset as the reader sees it (`_on_start`).
    # Start, the confirmed Stop and the drawer's start each declare their line (`progress_on`:
    # the running mark there while they run, and the guard's unexpected-error notice there,
    # PLAN §6 "Unexpected errors, as built"): the run bar's notice, the drawer's.
    line = _shell().progress_on
    start_btn.click(_on_start, inputs=[dataset, ws, run_name, device, touched, *base_fields],
                    outputs=[notice], **line(notice)).then(
        close_stop_question, inputs=[mode], outputs=[mode], show_progress="hidden",
        **in_order).then(**view_step).then(**ctx.chip_refresh)
    stop_btn.click(_on_stop_request, inputs=[mode], outputs=[stop_text, mode],
                   show_progress="hidden", **in_order).then(**view_step).then(**ctx.chip_refresh)
    stop_confirm_btn.click(_on_stop, inputs=[mode], outputs=[notice, mode], **line(notice),
                           **in_order).then(**view_step).then(
        **ctx.chip_refresh)
    stop_keep_btn.click(close_stop_question, inputs=[mode], outputs=[mode],
                        show_progress="hidden", **in_order).then(**view_step)

    # Continue… (its operation Continue each time it opens).
    cont_btn.click(_on_continue_open, inputs=[ws, mode],
                   outputs=[notice, mode, parents, continue_run, checkpoint_dropdown,
                            parents_note, continue_operation, *check_cleared],
                   show_progress="hidden", **in_order).then(
        _continue_device, inputs=[device], outputs=[continue_device],
        show_progress="hidden", **in_order).then(**chosen_step).then(**view_step).then(
        **ctx.chip_refresh)
    # One closer, Close in the drawer's header (R-49: a footer Cancel did the same).
    close_btn.click(_on_continue_close, inputs=[mode], outputs=[mode],
                    show_progress="hidden", **in_order).then(**view_step)
    # Refresh, then the chosen option's file as the list holds it now: a
    # kept option fires no selection event, so the record, the details and
    # the check follow it here (`_on_refreshed`), then the drawer's start.
    refresh_ckpt_btn.click(_refresh_checkpoints, inputs=[ws, mode, checkpoint_dropdown],
                           outputs=[parents, continue_run, checkpoint_dropdown, parents_note],
                           show_progress="hidden", **in_order).then(
        _on_refreshed, inputs=chosen_step["inputs"],
        outputs=[*chosen_step["outputs"], *check_cleared], show_progress="hidden",
        **in_order).then(**view_step).then(**ctx.chip_refresh)
    # A run chosen: its checkpoints (the checkpoint select's change then
    # clears the last check and records the parent, as for any choice).
    continue_run.change(_model_list().on_run_chosen, inputs=[continue_run, parents, checkpoint_dropdown],
                        outputs=[checkpoint_dropdown], show_progress="hidden", **in_order)
    # Check checkpoint and the start take the operation, the parent, the
    # device, what continuing takes (Extra epochs and its rate) and what a
    # branch takes (the Branch fields and the record of those edited).
    taken = [extend_epochs, extend_lr, ws, parents, mode, branch_touched, *branch_fields]
    branch_shown = [branch_box, *branch_fields]
    check_continue_btn.click(
        _on_check_continue,
        inputs=[continue_operation, continue_source, checkpoint_dropdown, manual_checkpoint,
                continue_device, *taken],
        outputs=[continue_preview, extend_epochs, extend_lr, mode, compare, *branch_shown],
        show_progress="hidden", **in_order).then(**view_step).then(
        None, js=SHOW_CHECK_JS, queue=False).then(**ctx.chip_refresh)
    # The drawer's start carries the run bar's Dataset and the list's Run as
    # the reader sees them (`_on_resume`).
    resume_btn.click(
        _on_resume,
        inputs=[dataset, continue_run, continue_operation, ws, run_name, continue_device,
                continue_source,
                checkpoint_dropdown, manual_checkpoint, extend_epochs, extend_lr, parents, mode,
                branch_touched, *branch_fields],
        outputs=[drawer_notice, continue_preview, extend_epochs, extend_lr, mode,
                 *branch_shown],
        **line(drawer_notice), **in_order).then(**view_step).then(
        None, js=SHOW_CHECK_JS, queue=False).then(**ctx.chip_refresh)
    # None of the drawer's own listeners shows Gradio's progress timer on what
    # it writes (R-59): each answers at once, and a timer flashing over the
    # run select or the check reads as work being done. Each runs in the run
    # bar's group (B46-races): the list, the choice and the check are drawn
    # from the session's workspace, so one drawn from the workspace before is
    # never applied after a newer one.
    # The source link sets the source (`_on_source_link`), whose change below
    # shows its fields and clears the check.
    source_link.click(_on_source_link, inputs=[continue_source],
                      outputs=[continue_source, source_link], show_progress="hidden", **in_order)
    continue_source.change(fn=_toggle_continue_source, inputs=[continue_source],
                           outputs=[continue_run, checkpoint_dropdown, refresh_ckpt_btn,
                                    parent_details, manual_checkpoint], show_progress="hidden",
                           **in_order)
    # A changed selection, source or operation makes the last check, and what
    # was entered for it, stale: it is cleared (contract M3a review of
    # 094b90d, P2-2). `.change` fires on updates from other events too
    # (Refresh), so the run list and the typed path clear only when they are
    # the source.
    continue_source.change(fn=_on_continue_selection_changed, inputs=[],
                           outputs=check_cleared, show_progress="hidden", **in_order)
    checkpoint_dropdown.change(fn=_on_listed_changed, inputs=[continue_source],
                               outputs=check_cleared, show_progress="hidden", **in_order)
    manual_checkpoint.change(fn=_on_manual_changed, inputs=[continue_source],
                             outputs=check_cleared, show_progress="hidden", **in_order)
    continue_device.change(fn=_on_continue_device_changed, inputs=[], outputs=[continue_preview],
                           show_progress="hidden", **in_order)
    # The session's record of the chosen parent (the drawer's start).
    chosen_inputs = [continue_source, checkpoint_dropdown, manual_checkpoint, parents, ws, mode]
    for component in (continue_source, checkpoint_dropdown, manual_checkpoint):
        component.change(_on_parent_chosen, inputs=chosen_inputs,
                         outputs=[mode, compare, parent_details],
                         show_progress="hidden", **in_order).then(**view_step)
    # The operation chosen: the session's record, then the chosen parent's
    # record and details for it, then the drawer's start and the run bar.
    continue_operation.change(_on_operation, inputs=[continue_operation, mode],
                              outputs=[mode, check_prompt, *check_cleared], show_progress="hidden",
                              **in_order).then(
        **chosen_step).then(**view_step)
    # The Branch fields: each edit recorded in the browser first (decision
    # S2: what is sent is what the operator touched), then (chained after
    # it) the check says it is stale and the start checks again; a guard of a
    # rule across settings shows or hides what it guards, as on the base form.
    for name, field in zip(BRANCH_FIELDS, branch_fields, strict=True):
        record_touches(field, name, branch_touched).then(
            _on_branch_edited, inputs=[mode], outputs=[continue_preview, mode],
            show_progress="hidden", trigger_mode="always_last", **in_order).then(**view_step)
    branch_by_name = dict(zip(BRANCH_FIELDS, branch_fields, strict=True))
    branch_dependent, branch_guards = rule_fields(BRANCH_FIELDS)
    gr.on(triggers=[branch_by_name[name].change for name in branch_guards],
          fn=_on_branch_guards, inputs=[mode, *(branch_by_name[name] for name in branch_guards)],
          outputs=[branch_by_name[name] for name in branch_dependent], queue=False,
          show_progress="hidden")



#: The mark the render that follows the page's opening leaves on the page's panels
#: (``#shep-train-page``) once it is drawn (`ANSWERED_JS`, the page open's last step): the page
#: then shows the session's selection, not the build's placeholders (Automatic's fold waits for
#: it, `FOLD_JS`).
ANSWERED_ATTR = "data-shep-answered"
ANSWERED_JS = ("() => { var p = document.getElementById('shep-train-page'); "
               f"if (p) {{ p.setAttribute('{ANSWERED_ATTR}', ''); }} }}")

#: The mark on the page's panels (``#shep-train-page``) once the run view stands where it stays:
#: under the Automatic choice the style sheet keeps the run view invisible in its place until
#: the fold has decided (F2's option (c), the owner's preference of 2026-11-25), so it is first
#: seen in its final place; the reader's own fold, their work in the body or `HOLD_MOST_MS`
#: set it too.
PLACED_ATTR = "data-shep-placed"
#: The longest the Automatic choice keeps the run view invisible (ms after Training is first
#: seen undecided): where the page's first answers have not come by then (an error, a lost
#: connection, a slow host), the run view is shown anyway, the body as it stands, if Training
#: is still shown stacked then (a reader who left before it, and comes back before the
#: answers, waits again: shown anyway, the run view would have jumped when they came). That
#: is the page session's first decision: answers that come after it change nothing (opening
#: the body then moved the run view 416 px under the reader, the review of 36c0592); only a
#: later change of the window, or the reader, does. The fold measured with them took 1.2 to
#: 2.4 s from the click on a busy test host (the sweep's F2 recordings).
HOLD_MOST_MS = 5000

#: **The parameters' fold, stacked** (R-60; the owner's D9 of 2026-11-25, revised the same
#: day): "Hide" folds the body under its title and "Show" opens it again; the state is the
#: button's own ``aria-expanded``, which the style sheet reads (side by side the body is always
#: shown and the button is not); a ``button``, so Enter and Space toggle it too. **How it
#: starts is the reader's choice in ⚙ Settings › Display** (`display`, saved in their browser
#: and read before the page is painted): the header's script sets the button before Training
#: is first painted (the body is built shown, "Hide"; the style sheet folds it from the
#: choice alone in a frame drawn before the header):
#:
#: - **Shown** (the default, the owner's D9): shown; the page never folds or opens it, and the
#:   page scrolls.
#: - **Folded**: folded; the page never opens it.
#: - **Automatic** (the fold by the room, the D9 of 2026-11-24, kept by the owner's revision):
#:   shown unless folding it brings more of the run view's charts (its plot cards) into the
#:   first screen (the window's height from the page's top) than showing it leaves there, which
#:   is what folding trades the main parameters for: the charts following the run bar. So it
#:   is shown wherever the page with it shown holds the charts, and whenever the run view draws
#:   no chart (first use, a dataset with no run yet), where folding gains nothing but blank
#:   window (the L8 LOOK5's L8-3). Both states are measured, never read from a window size:
#:   the body is drawn folded, then shown and laid out (`shell.py`'s ``ShepShell.layOut``: the
#:   marks of what it holds, the "Set by you" line's own line among them, are then those of the
#:   body shown), all before anything is painted, so deciding never changes what it decides
#:   from (L8-1: the body opened and closed about 24 times a second). It waits for the page's
#:   first answers (`ANSWERED_ATTR`, and the run view's figure not ``aria-busy``), the body
#:   folded as built and the run view invisible in its place (`PLACED_ATTR`: F2's (c), so the
#:   run view never jumps when the body opens), at most `HOLD_MOST_MS`: past it the body
#:   stays as it stands, and that is the first decision. **After its first decision it is
#:   decided again only when the window changes**: its size (its height alone included) or
#:   the arrangement (the layout pass's mark), one made while Training was hidden included,
#:   read when Training is shown again. Never on a change of the page's content or answers
#:   (the review of 36c0592: the reader's pick of another run in "Viewing", one with no
#:   curves, opened the body 0.6 s later and moved the run view, the select they had just
#:   used, 416 px down; a run started, or a live run's curves coming, did the same), never by
#:   a timer or a poll, and only while Training is shown. Once the reader worked in the body
#:   (a press or a key in it: opening "More training settings" grew the page past the
#:   window, and the measure folded the body they were working in), nothing decides for them
#:   again.
#:
#: **The reader's own Hide or Show wins** for the page session, whatever the choice, across
#: resizes and page switches. A new choice made in Settings applies at once to this page
#: (`display.PARAMS_EVENT`) unless its reader used the button here: in the choice's starting
#: state (Automatic: folded, the run view held until it decides), as the page is next shown.
#: "More training settings" and "Model" stay closed.
FOLD_JS = r"""
// decided: the window (its size and the arrangement) at Automatic's last decision; null before
// this page session's first.
var pressed = false, worked = false, waiting = null, decided = null;
function here() {
  return window.innerWidth + 'x' + window.innerHeight + ':' + document.documentElement.getAttribute('data-shep-layout');
}
function fold() { return element.querySelector('.shep-train-fold'); }
function panels() { return element.closest('#shep-train-page') || document.getElementById('shep-train-page'); }
function choice() { return window.ShepDisplay ? window.ShepDisplay.params() : '__SHOWN__'; }
function show(b, open) {
  var want = open ? 'true' : 'false';
  if (b.getAttribute('aria-expanded') !== want) { b.setAttribute('aria-expanded', want); }
  var words = open ? 'Hide' : 'Show';
  if (b.textContent !== words) { b.textContent = words; }
}
// The run view stands where it stays: Automatic's hold ends.
function placed() {
  var p = panels();
  if (p && !p.hasAttribute('__PLACED__')) { p.setAttribute('__PLACED__', ''); }
}
// The choice's start, before Training is first painted: Shown shown, Folded and Automatic folded.
(function () { var b = fold(); if (b) { show(b, choice() === '__SHOWN__'); } })();
function used(e) {
  if (e.target && e.target.closest && e.target.closest('#shep-train-params-bd')) { worked = true; placed(); }
}
document.addEventListener('pointerdown', used, true);
document.addEventListener('keydown', used, true);
element.addEventListener('click', function (e) {
  var b = e.target.closest ? e.target.closest('.shep-train-fold') : null;
  if (!b) { return; }
  pressed = true;
  show(b, b.getAttribute('aria-expanded') !== 'true');
  placed();
});
function layOut() { if (window.ShepShell && window.ShepShell.layOut) { window.ShepShell.layOut(); } }
// How much of the run view's charts (the union of its plot cards) lies in the first screen.
function charts() {
  var cards = document.querySelectorAll('#shep-train-runview .shep-chart'), top = Infinity, bottom = -Infinity;
  for (var i = 0; i < cards.length; i++) {
    var r = cards[i].getBoundingClientRect();
    if (r.height > 0) { top = Math.min(top, r.top); bottom = Math.max(bottom, r.bottom); }
  }
  if (!(bottom > top)) { return 0; }
  return Math.max(0, Math.min(bottom + window.scrollY, window.innerHeight) - Math.max(top + window.scrollY, 0));
}
// Automatic's hold at its longest: the run view shown anyway, the body as it stands, if
// Training is still shown stacked, and that is the first decision (answers that come later
// change nothing); else nothing is placed, and its next showing waits again.
function atMost() {
  waiting = null;
  if (choice() === '__AUTO__' && decided === null && element.getClientRects().length
      && document.documentElement.getAttribute('data-shep-layout') === 'stack') {
    placed();
    decided = here();
  }
}
// Automatic: the fold by the room. After the first decision, only a change of the window.
function byRoom() {
  var b = fold(), page = panels();
  if (choice() !== '__AUTO__' || pressed || worked || !b || !page || !element.getClientRects().length
      || document.documentElement.getAttribute('data-shep-layout') !== 'stack') { return; }
  if (decided !== null && decided === here()) { return; }
  if (!page.hasAttribute('__ANSWERED__')
      || document.querySelector('#shep-train-runview .shep-charts[aria-busy="true"]')) {
    // Past the hold, unanswered: the body as it stands is this window's decision too.
    if (decided !== null) { decided = here(); return; }
    if (waiting === null) { waiting = setTimeout(atMost, __HOLD_MOST__); }
    return;
  }
  if (b.getAttribute('aria-expanded') !== 'false') { b.setAttribute('aria-expanded', 'false'); }
  var folded = charts();
  b.setAttribute('aria-expanded', 'true');
  layOut();
  var open = charts() + 0.5 >= folded;
  show(b, open);
  if (!open) { layOut(); }
  placed();
  decided = here();
}
var pending = false;
function later() {
  if (pending) { return; }
  pending = true;
  requestAnimationFrame(function () { pending = false; byRoom(); });
}
// A new choice in Settings: applied at once unless the reader used the button here, in the
// choice's starting state (Training is hidden then, so nothing seen changes): Automatic folded,
// the run view held until it decides afresh.
document.addEventListener('__EVENT__', function () {
  var b = fold();
  if (pressed || !b) { return; }
  if (waiting !== null) { clearTimeout(waiting); waiting = null; }
  worked = false;
  decided = null;
  if (choice() === '__AUTO__') {
    show(b, false);
    var p = panels();
    if (p) { p.removeAttribute('__PLACED__'); }
    later();
    return;
  }
  show(b, choice() === '__SHOWN__');
  placed();
});
// What asks for a decision: before the first, any of these; after it they still ask, and
// byRoom acts only where the window has changed since (`here()`).
new MutationObserver(later).observe(document.documentElement,
  {attributes: true, attributeFilter: ['data-shep-layout']});
var page = panels();
if (page) {
  new MutationObserver(later).observe(page,
    {attributes: true, subtree: true, attributeFilter: ['__ANSWERED__', 'aria-busy']});
}
var shell = document.getElementById('shep-shell') || document.body;
if (window.ResizeObserver) { var sized = new ResizeObserver(later); sized.observe(shell); sized.observe(element); }
window.addEventListener('resize', later);
if (document.fonts && document.fonts.ready) { document.fonts.ready.then(later); }
later();
""".replace("__ANSWERED__", ANSWERED_ATTR).replace("__PLACED__", PLACED_ATTR) \
    .replace("__HOLD_MOST__", str(HOLD_MOST_MS)).replace("__EVENT__", display.PARAMS_EVENT) \
    .replace("__SHOWN__", display.SHOWN).replace("__AUTO__", display.AUTO)

#: This page's element id (`shell.page_elem_id`), the scope of `PAGE_CSS`.
_PAGE = f"#shep-page-{TRAINING}"
#: The root element's attribute of the reader's Parameters choice (`display`).
_PARAMS = display.PARAMS_ATTR

#: The smallest plot area the run view draws side by side (M5-3: about 70 to
#: 100 px at 1536 x 760), and the room uPlot takes around it in the plot's box
#: (the epoch axis, 30 px, and its margins). 140 until B1b; 170 since, the most
#: at which the owner's window (1850 x 960) showed all four plots with their
#: axes under a two-row run bar. With the run bar one row (R-38) the chart body
#: there holds 565 px; with the epoch axis labelled once under the grid (R-54:
#: the two bottom charts each had the label, 19 px) the four plot areas measure
#: 198 px each (209, 209, 190 and 190 before), so only a smaller window, or a
#: banner, scrolls the plots.
PLOT_MIN_HEIGHT = 170
PLOT_AXIS_ROOM = 47
#: The run view's height (side by side) that holds its header, the charts'
#: toolbar, one row of plots and the resources line: the header at its tallest
#: (102 px, three lines at 1280 px wide), the toolbar's row (44), a plot card
#: (its title and keys, `PLOT_MIN_HEIGHT` and `PLOT_AXIS_ROOM`: 241), the
#: resources line (38) and the panel's border. A shorter run view (a short
#: laptop window: 288 px at 1280 x 600) scrolls as a whole with its plots in
#: flow, so a plot is never clipped by a body shorter than itself (T04 review:
#: the plots' body was 106 px there, a focused plot's centre under the
#: resources line), one scroll region either way.
RUN_VIEW_ONE_ROW = 430

#: This page's style sheet (the page contract: listed in `src/webui/app.py`'s
#: ``PAGE_CSS``), with the chart component's. Nothing under 14 px.
PAGE_CSS = charts.CHART_CSS + f"""
{_PAGE} .shep-train {{ gap: 12px !important; }}
/* **The run bar** (L8 §2, the owner's C and SW-LK5 of 2026-11-24; the WebUI skill's §2): a panel
   of its own height holding two groups, each two rows deep, apart by the scale's widest gap: what
   you set over what it is (Dataset and Run name, then the facts slot under Dataset, the select's
   helper line: the identity, or the one dataset-level cause) and what you do over what is
   happening (the actions with an action-level cause's phrase, then the job's state on the
   actions' edge). Narrowing moves the run group whole under the set group. The groups stand on
   the line's top and their first rows are one line of controls, so their second rows start on
   one line too (R-ALIGN). The Stop question takes the name's and the actions' place while it is
   asked; a handler's notice is a row of its own. The dataset's build time is in its Details ›
   (the bar keeps the fingerprint and the marks). */
{_PAGE} #shep-train-runbar {{ background: var(--shep-panel); border: 1px solid var(--shep-border); border-radius: 10px; padding: 8px 16px !important; flex: none; gap: 8px !important; }}
{_PAGE} .shep-rb-wide {{ gap: 0 !important; min-width: 0 !important; }}
/* The two groups stand on the line's top, so their first rows are one line of controls and their
   second rows start on one line too (R-ALIGN: the shared bar stands its one-line groups on their
   foot), apart by the scale's widest gap (the owner's C and SW-LK5). Every other measure of the
   groups, their fields and buttons is the shared bar's (`style.py`'s bars and groups). */
{_PAGE} .shep-rb-bar {{ align-items: flex-start !important; column-gap: var(--shep-space-6) !important; row-gap: var(--shep-space-3) !important; }}
/* The run group grows into the room its line leaves from its actions' width (the shared grow
   group's basis, ``auto``: its note, the job's state, adds none, `style.py`), never from a basis
   of the page's own: it moves under the inputs only when its actions do not fit beside them. */
{_PAGE} .shep-rb-run {{ --shep-grp-basis: auto; }}
/* The actions' reason, after them (checkpoint A's question 1, the owner's (b) of 2026-12-09), adds
   no width of its own either (``contain: inline-size``, as Models' Load reason): the actions' group
   takes the run group's room and the reason the room left beside the actions, on one line there,
   else its own line under them (the shell's ``besides()``); the actions never leave the inputs'
   line for their reason (RB-WRAP-1's relation). */
{_PAGE} .shep-rb-run > .shep-rb-act {{ flex-grow: 1 !important; }}
{_PAGE} .shep-rb-act > .shep-beside {{ contain: inline-size; }}
/* A cause in the facts slot is the shared notice: its words take the slot's width, the fields'
   above it, its "Details ›" on its last line (R-DETAILS). */
{_PAGE} .shep-rb-cause > .shep-nb {{ max-width: none; }}
/* A handler's notice (`notice_html`, the shared notice) takes no room until it says something or
   its act runs (the running mark on the act's own line, `shell.progress_on`). */
{_PAGE} #shep-train-notice:not(:has(.shep-nb, .html-container.pending)) {{ display: none !important; }}
{_PAGE} .shep-rb-chip .shep-ds-built, {_PAGE} .shep-rb-chip .shep-ds-built + .shep-sep {{ display: none; }}
/* The select's box shrinks with its field (below), never under its line's room. */
{_PAGE} #shep-train-dataset {{ flex: 0 1 auto !important; min-width: 0 !important; }}
{_PAGE} #shep-train-view-run {{ flex: 0 1 auto !important; min-width: 0 !important; max-width: 100%; }}
{_PAGE} #shep-train-dataset > div:not(.wrap), {_PAGE} #run_name > label, {_PAGE} #shep-train-view-run > div:not(.wrap) {{ display: flex !important; align-items: center; gap: 8px; }}
/* **The one-line form** (R-38; L8 §2.2): [Dataset][identity][Run name][actions] ○ state, only while
   the facts are the identity and no phrase is drawn (the render gives the bar the shared fit's
   class, `style.FIT`) and while its line holds it: the shared fit measures this form at its
   narrowest, every group whole and unwrapped, against the bar (the wrapper is its wide form,
   `style.FIT_WIDE`), and marks the bar narrow when it does not fit (`style.NARROW_ATTR`), which
   draws the two groups. No window size decides. The groups' boxes give way to their parts (one
   row of the bar, in the page's order), each part whole but the run's name, which takes what the
   line leaves from its floor; all stand on the line's centre. */
{_PAGE} #shep-train-runbar.{FIT}:not([{NARROW_ATTR}]) .shep-rb-bar {{ flex-wrap: nowrap !important; align-items: center !important; column-gap: var(--shep-space-5) !important; }}
{_PAGE} #shep-train-runbar.{FIT}:not([{NARROW_ATTR}]) :is(.shep-rb-set, .shep-rb-run) {{ display: contents !important; }}
/* Each part as wide as what it holds: the facts and the state are the groups' notes in the two-group
   form, a whole line wide (the shared bar note), and a Gradio block's width is its row's. */
{_PAGE} #shep-train-runbar.{FIT}:not([{NARROW_ATTR}]) :is(.shep-rb-data, #shep-train-chip, .shep-rb-act, #shep-train-pill) {{ flex: none !important; width: auto !important; }}
{_PAGE} #shep-train-runbar.{FIT}:not([{NARROW_ATTR}]) .shep-rb-name {{ flex: 1 1 14rem !important; min-width: min-content !important; }}
{_PAGE} #shep-train-runbar.{FIT}:not([{NARROW_ATTR}]) :is(#shep-train-chip, #shep-train-pill) {{ contain: none; }}
{_PAGE} #shep-train-runbar.{FIT}:not([{NARROW_ATTR}]) :is(.shep-rb-chip, .shep-rb-chip .shep-ds-marks, .shep-rb-act, #shep-train-pill .html-container > div) {{ flex-wrap: nowrap !important; white-space: nowrap; }}
{_PAGE} #shep-train-runbar.{FIT}:not([{NARROW_ATTR}]) #shep-train-pill .shep-pill {{ white-space: nowrap; }}
{_PAGE} #shep-train-dataset span[id^="shep-lbl-"], {_PAGE} #run_name span[id^="shep-lbl-"], {_PAGE} #shep-train-view-run span[id^="shep-lbl-"] {{ position: static !important; display: block !important; width: auto !important; height: auto !important; overflow: visible !important; clip: auto !important; clip-path: none !important; margin: 0 !important; padding: 0 !important; background: none !important; border: 0 !important; white-space: nowrap; font-size: var(--shep-label-size); font-weight: var(--shep-label-weight); color: var(--shep-label-color) !important; }}
/* A select's box is its width's basis and shrinks only with its field: a group (and the run view's
   header) moves to the next line whole, so a field is narrower than its content only alone on a
   line too narrow for it, and there no floor fits (the select floor against the whole field, its
   label and ⓘ beside it, pushed the box 14 px into the bar's padding at 390 x 844). */
{_PAGE} #shep-train-dataset .wrap:has(> .wrap-inner) {{ flex: 0 1 auto; width: 18rem; min-width: 0 !important; }}
/* A run's option is 40 characters at most (`renderers.OPTION_CHARS`), its end the start time that
   tells same-name runs apart, and the closed select is the header's one name for the run viewed: its
   box is sized by those 40 characters, never by the window (19vw cut 33 of them at 1536 x 760). The
   text has 40ch (40 digits' width: an option of dates, digits and lowercase names fits whole; one of
   mostly capitals may still end in the shell's titled ellipsis), and the box adds what Gradio draws
   around it: the chevron's 30 px in the input, its 2 x 4 px margins, the 2 x 12 px padding and the
   border: its basis, which it shrinks from with the panel (B-12: a 520 px box in a 358 px panel at
   390 x 844), only where its line is narrower than the field. The header's words beside it wrap to
   their own line where it does not fit. */
{_PAGE} #shep-train-view-run .wrap:has(> .wrap-inner) {{ flex: 0 1 auto; width: calc({r.OPTION_CHARS}ch + 64px); min-width: 0 !important; }}
{_PAGE} #shep-train-dataset input, {_PAGE} #shep-train-view-run input {{ flex: 1 1 auto !important; width: 0 !important; min-width: 0 !important; }}
{_PAGE} #shep-train-dataset .secondary-wrap, {_PAGE} #shep-train-view-run .secondary-wrap {{ min-width: 0 !important; }}
{_PAGE} #shep-train-dataset .icon-wrap, {_PAGE} #shep-train-view-run .icon-wrap {{ flex: none !important; }}
/* The two selects drawn as fields: a border, the text clear of the chevron, grey while disabled
   (a value too long ends in the shell's titled ellipsis, the rule for every select). */
{_PAGE} #shep-train-dataset .wrap:has(> .wrap-inner), {_PAGE} #shep-train-view-run .wrap:has(> .wrap-inner), {_PAGE} #continue_run .wrap:has(> .wrap-inner), {_PAGE} #checkpoint_dropdown .wrap:has(> .wrap-inner) {{ border-radius: 8px !important; background: #fff !important; }}
{_PAGE} #shep-train-dataset input, {_PAGE} #shep-train-view-run input, {_PAGE} #continue_run input, {_PAGE} #checkpoint_dropdown input {{ padding-right: 30px !important; }}
{_PAGE} #shep-train-dataset .icon-wrap, {_PAGE} #shep-train-view-run .icon-wrap, {_PAGE} #continue_run .icon-wrap, {_PAGE} #checkpoint_dropdown .icon-wrap {{ color: var(--shep-text-2) !important; }}
{_PAGE} #shep-train-dataset .wrap:has(input:disabled), {_PAGE} #shep-train-view-run .wrap:has(input:disabled), {_PAGE} #continue_run .wrap:has(input:disabled), {_PAGE} #checkpoint_dropdown .wrap:has(input:disabled) {{ background: var(--shep-disabled-bg) !important; border-color: var(--shep-disabled-border) !important; }}
{_PAGE} #shep-train-dataset input:disabled, {_PAGE} #shep-train-view-run input:disabled, {_PAGE} #continue_run input:disabled, {_PAGE} #checkpoint_dropdown input:disabled {{ color: var(--shep-grey-600) !important; -webkit-text-fill-color: var(--shep-grey-600); cursor: not-allowed; }}
{_PAGE} #shep-train-dataset .wrap:has(input:disabled) .icon-wrap, {_PAGE} #shep-train-view-run .wrap:has(input:disabled) .icon-wrap {{ color: var(--shep-grey-600) !important; }}
{_PAGE} #run_name .input-container {{ flex: 1 1 auto; min-width: 0; }}
{_PAGE} #run_name input {{ border-radius: 8px; padding: 6px 10px !important; background: #fff; height: 40px; }}
{_PAGE} #run_name input:disabled {{ background: var(--shep-grey-50); color: var(--shep-muted); }}
{_PAGE} #shep-train-chip {{ position: relative; z-index: {CHIP_Z_INDEX}; }}
{_PAGE} .shep-rb-chip {{ display: flex; flex-wrap: wrap; align-items: center; gap: 4px 6px; font-size: var(--shep-body-size); position: relative; min-height: 28px; }}
/* The identity's parts wrap one by one (never hidden): "built …", the fingerprint, then the marks with "Details ›". */
{_PAGE} .shep-rb-chip > .shep-ds {{ display: contents; }}
{_PAGE} .shep-rb-chip > .shep-ds > .shep-sep {{ margin: 0 -2px; }}
{_PAGE} .shep-rb-chip > .shep-ds > .shep-sep:has(+ .shep-ds-marks) {{ display: none; }}
{_PAGE} .shep-rb-inuse {{ color: var(--shep-text-2); font-size: var(--shep-key-size); }}
{_PAGE} .shep-link {{ border: 0; background: none; padding: 0; color: var(--shep-accent-text); font-size: var(--shep-body-size); cursor: pointer; font-weight: 400; }}
{_PAGE} .shep-link:hover {{ text-decoration: underline; }}
{_PAGE} .shep-pop {{ position: absolute; top: calc(100% + 8px); left: 0; z-index: 30; width: min({DETAILS_POPOVER_WIDTH}px, calc(100vw - 48px)); background: #fff; border: 1px solid var(--shep-border-2); border-radius: 10px; box-shadow: 0 10px 28px rgba(20,24,40,.16); padding: 12px 14px; display: flex; flex-direction: column; gap: 10px; font-size: var(--shep-body-size); }}
{_PAGE} .shep-pop[hidden] {{ display: none; }}
{_PAGE} .shep-pop-hd {{ display: flex; align-items: center; gap: 8px; overflow-wrap: anywhere; }}
{_PAGE} .shep-pop-x {{ margin-left: auto; width: 28px; height: 28px; border: 0; background: none; font-size: 20px; cursor: pointer; color: var(--shep-muted); }}
{_PAGE} .shep-pop-sub {{ font-weight: 600; font-size: var(--shep-body-size); }}
{_PAGE} .shep-pop .shep-kv-2 {{ grid-template-columns: max-content max-content max-content max-content; font-size: var(--shep-key-size); gap: 2px 12px; }}
{_PAGE} .shep-pop .shep-v {{ overflow-wrap: anywhere; }}
{_PAGE} .shep-pop .shep-link {{ align-self: flex-start; }}
/* The actions, then beside them only an action-level cause's phrase (R-WHY, `renderers.phrase_line`,
   one unit of five words at most, and "Open Test ›" for a test run): the shared words beside a
   control (``shep-beside``), which go under the actions, whole, where the line has no room. */
{_PAGE} #shep-train-why:not(:has(.shep-reason)) {{ display: none !important; }}
{_PAGE} .shep-rb-phrase {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 12px; }}
{_PAGE} #shep-train-pill .html-container > div {{ display: flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; }}
/* The job state's words wrap in the pill, its first line where one line stands: one line fills the
   pill's height by its padding (its two borders, then half of what its line leaves), so nothing
   centres it lower than a wrapped state's first line (checkpoint A's full run: at 1100 x 1050 and
   1080 x 1920 the state's two lines under the actions put its first 1.25 px above the facts' line,
   which a centred single line keeps). The pill's height, border and line are its own rule's custom
   properties, so the padding follows them. Text larger than that room keeps the 4 px padding. */
{_PAGE} #shep-train-pill .shep-pill {{ --shep-pill-lh: 1.25; white-space: normal; height: auto; min-height: var(--shep-pill-h); padding: max(4px, calc((var(--shep-pill-h) - 2 * var(--shep-pill-bw) - var(--shep-pill-lh) * 1em) / 2)) 12px; line-height: var(--shep-pill-lh); }}
{_PAGE} .shep-pill {{ --shep-pill-h: 30px; --shep-pill-bw: 1px; display: inline-flex; align-items: center; gap: 6px; height: var(--shep-pill-h); padding: 0 12px; border-radius: 999px; font-size: var(--shep-key-size); font-weight: 600; white-space: nowrap; border: var(--shep-pill-bw) solid var(--shep-border-2); background: var(--shep-panel-2); color: var(--shep-text-2); }}
{_PAGE} .shep-pill-sub {{ font-weight: 400; }}
/* The pill's tint by its kind; its mark and word are the shared status mark's (`job_status_html`),
   so a running job's spinner stays blue on the light tint, as every page draws it. */
{_PAGE} .shep-pill-running, {_PAGE} .shep-pill-accent {{ background: var(--shep-accent-50); border-color: var(--shep-accent-100); color: var(--shep-accent-text); }}
{_PAGE} .shep-pill-ok {{ background: var(--shep-green-50); border-color: var(--shep-green-200); color: var(--shep-green-800); }}
{_PAGE} .shep-pill-grey {{ background: var(--shep-grey-50); border-color: var(--shep-grey-200); color: var(--shep-grey-800); }}
{_PAGE} .shep-pill-red {{ background: var(--shep-red-50); border-color: var(--shep-red-200); color: var(--shep-red-700); }}
/* Idle is the normal state, so quiet (R-39; the skill's §6): its grey ○ and words as plain muted
   text, no bordered, rounded lozenge beside the buttons. */
{_PAGE} #shep-train-pill .shep-pill-idle {{ border-color: transparent; background: none; padding-left: 0; padding-right: 0; font-weight: 400; color: var(--shep-muted); }}
/* **A reason line of the drawer's footer** (`drawer_line`): its mark or tag in a column of its own
   and its words after it, start-aligned at the measure; a word wider than its line (a long
   workspace or run name) breaks inside it (the review of 5033d29: such a word widened its slot past
   the bar at 390 x 844). */
{_PAGE} .shep-rb-why > svg {{ margin-top: 4px; }}
{_PAGE} .shep-rb-why > span:not(.shep-tag) {{ min-width: 0; text-wrap: pretty; overflow-wrap: break-word; }}
{_PAGE} .shep-rb-why {{ display: grid; grid-template-columns: auto minmax(0, max-content); column-gap: 6px; align-items: start; max-width: min(100%, var(--shep-measure)); font-size: var(--shep-body-size); line-height: var(--shep-lh-prose); color: var(--shep-text-2); text-align: start; }}
{_PAGE} .shep-rb-progress {{ display: block; flex: 1 1 8rem; min-width: 6rem; max-width: 16rem; height: 8px; border-radius: 4px; background: var(--shep-grey-200); overflow: hidden; }}
{_PAGE} .shep-rb-progress > i {{ display: block; height: 100%; background: var(--shep-accent); }}
{_PAGE} button.primary:not(:disabled) {{ background: var(--shep-accent) !important; border-color: var(--shep-accent) !important; color: #fff !important; }}
{_PAGE} button.primary:not(:disabled):hover {{ background: var(--shep-accent-600) !important; border-color: var(--shep-accent-600) !important; }}
{_PAGE} #shep-train-stop:not(:disabled) {{ color: var(--shep-red-700) !important; border-color: var(--shep-red-200) !important; background: #fff !important; }}
{_PAGE} :is(.shep-rb-act, .shep-train-ft-start) > button:disabled {{ background: var(--shep-grey-50) !important; border: 1px solid var(--shep-grey-200) !important; color: var(--shep-grey-600) !important; opacity: 1 !important; box-shadow: none !important; cursor: not-allowed; }}
/* While the Continue drawer is open the run bar draws none of its actions: the drawer's start is
   in its footer (R-49: a disabled Start and its reason stayed). */
{_PAGE} .shep-rb-drawer #shep-train-start, {_PAGE} .shep-rb-drawer #shep-train-continue, {_PAGE} .shep-rb-drawer #shep-train-stop {{ display: none !important; }}
/* No training job runs or stops: Stop has nothing to stop and is not drawn (R-39: a visible,
   disabled Stop beside "Stop disabled: no training is running."). */
{_PAGE} .shep-rb-nojob #shep-train-stop {{ display: none !important; }}
{_PAGE} .shep-rb-k {{ font-size: var(--shep-label-size); font-weight: var(--shep-label-weight); color: var(--shep-label-color); margin-right: 8px; }}
/* Stop's question, a row of its own, its two answers under it; while it is asked, the name and the
   actions are not drawn (the dataset and the job's state stay). */
{_PAGE} .shep-rb-confirm {{ display: none !important; }}
{_PAGE} .shep-rb-confirming .shep-rb-confirm {{ display: flex !important; align-items: flex-start !important; }}
{_PAGE} .shep-rb-confirming :is(.shep-rb-name, #shep-train-start, #shep-train-continue, #shep-train-stop, #shep-train-why) {{ display: none !important; }}
{_PAGE} .shep-rb-confirm-q {{ max-width: var(--shep-measure); background: var(--shep-red-50); border: 1px solid var(--shep-red-200); border-radius: 8px; padding: 8px 12px; font-size: var(--shep-body-size); line-height: var(--shep-lh-prose); }}
{_PAGE} #shep-train-banner:not(:has(.shep-nb)) {{ display: none !important; }}
{_PAGE} #shep-train-notice {{ font-size: var(--shep-body-size); overflow-wrap: anywhere; }}
/* The banner slot (a failed run's notice, a slower run's): the shared notice, then Dismiss on its
   line's foot; a failed run's output tail is code (monospace, its lines as printed, wrapping
   inside a long word rather than past the panel). */
{_PAGE} #shep-train-banner {{ padding: 0 2px; }}
{_PAGE} .shep-train-said {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: var(--shep-space-1) var(--shep-space-3); }}
{_PAGE} .shep-train-said + .shep-train-said {{ margin-top: var(--shep-space-2); }}
{_PAGE} .shep-train-tail {{ margin: var(--shep-space-item) 0 0; font-family: var(--shep-mono) !important; font-size: var(--shep-key-size); line-height: 1.35; white-space: pre-wrap; overflow-wrap: anywhere; color: var(--shep-text); }}
{_PAGE} #shep-train-params-bd, {_PAGE} #shep-train-drawer-bd {{ padding: 4px 16px 12px !important; gap: 10px !important; }}
{_PAGE} #shep-train-drawer {{ display: none !important; }}
{_PAGE} .shep-train-drawer-open #shep-train-drawer {{ display: flex !important; }}
{_PAGE} .shep-train-drawer-open #shep-train-params {{ display: none !important; }}
/* The drawer's header keeps its title and Close on one line (its height is the shared panel
   header's own: a long body never squeezes it). */
{_PAGE} .shep-drawer-hd {{ flex-wrap: nowrap !important; }}
{_PAGE} #shep-train-drawer-title {{ flex: 1 1 auto !important; }}
{_PAGE} #shep-train-drawer-title .html-container > div {{ display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }}
{_PAGE} #shep-train-drawer-title h2 {{ font-size: var(--shep-title-size); font-weight: 600; margin: 0; }}
/* The drawer's one closer (R-49), its word drawn as words: it was a "×" drawn over a 0 px wide
   button whose "Close" was drawn at 0 px (a target of 0 x 32, and text off the type scale). */
{_PAGE} .shep-x-btn {{ flex: none !important; width: auto !important; min-width: 0 !important; height: 32px; padding: 0 8px !important; font-size: var(--shep-body-size) !important; font-weight: 400 !important; color: var(--shep-text-2) !important; background: none !important; border: 0 !important; box-shadow: none !important; }}
{_PAGE} .shep-x-btn:hover {{ text-decoration: underline; }}
/* The dataset comparison and the check result sit in the drawer's one container, the panel:
   a tint and the status mark's lead set them apart, never a border of their own (the skill's
   §2: no bordered box inside a box). A result that can continue has no tint. */
{_PAGE} .shep-cmp, {_PAGE} .shep-check {{ border-radius: 8px; padding: 10px 12px; font-size: var(--shep-body-size); }}
{_PAGE} .shep-cmp p, {_PAGE} .shep-check p {{ margin: 4px 0 0; }}
/* A refusal (the ✕ of the shared status mark: the start refuses it) is tinted red, the skill's §6. */
{_PAGE} .shep-cmp-red, {_PAGE} .shep-check-red {{ background: var(--shep-red-50); color: var(--shep-red-700); }}
/* The parent's dataset as one line of text (R-48), its mark the shared status mark's. */
{_PAGE} .shep-cmp-line {{ margin: 0; font-size: var(--shep-body-size); }}
{_PAGE} .shep-check-h {{ font-weight: 600; margin-bottom: 4px; }}
{_PAGE} .shep-check code {{ overflow-wrap: anywhere; word-break: normal; }}
/* The check's model spec and settings (`_check_html`): summary lists and one closed disclosure in
   the check, none a bordered box of its own (the skill's §2), at the check's own size. */
{_PAGE} .shep-check .shep-kv {{ font-size: inherit; gap: 4px 14px; margin-top: 6px; }}
{_PAGE} .shep-inherit {{ margin-top: 8px; }}
{_PAGE} .shep-inherit > summary {{ cursor: pointer; font-weight: 600; min-height: 24px; }}
/* The drawer's footer, under its body and never scrolled with it: the step and the start,
   then the start's reason (the render's) and its last notice, each taking the line's rest, wrapping
   under the buttons when narrow; an empty one takes no room. */
{_PAGE} #shep-train-drawer-ft {{ align-items: flex-start !important; row-gap: 4px !important; }}
{_PAGE} .shep-drawer-why {{ font-size: var(--shep-body-size); color: var(--shep-text-2); }}
{_PAGE} #shep-train-drawer-why:not(:has(.shep-drawer-why)), {_PAGE} #shep-train-drawer-notice:not(:has(.shep-nb, .html-container.pending)) {{ display: none !important; }}
{_PAGE} #shep-train-drawer-notice {{ font-size: var(--shep-body-size); overflow-wrap: anywhere; }}
/* A step's number and name (the skill's §4: numbered steps), as a field's label reads. */
{_PAGE} .shep-step {{ font-size: var(--shep-key-size); font-weight: 600; color: var(--shep-text-2); white-space: nowrap; }}
{_PAGE} #shep-train-step-check, {_PAGE} #shep-train-step-start {{ flex: none !important; width: auto !important; align-self: center; }}
/* The run view's header row: the Viewing select, then how the run viewed stands to the training
   job, its dataset's relation, its state and Details, wrapping as one line of words: beside the
   select while they need two lines there at most (about 540 px: a state line and Details ›), else
   on a line of their own under it, at the row's width (beside a select that holds a whole option,
   1536 x 760 drew them in three lines over the plots' room). */
{_PAGE} #shep-train-rv-top {{ flex: none !important; align-items: center !important; flex-wrap: wrap !important; gap: 6px 14px !important; padding: 6px 16px !important; }}
{_PAGE} #shep-train-rv-top > * {{ min-width: 0; }}
{_PAGE} #shep-train-run-head {{ flex: 1 1 34rem !important; min-width: 0 !important; }}
{_PAGE} .shep-rv-hd {{ display: flex; flex-wrap: wrap; align-items: center; gap: 4px 12px; }}
{_PAGE} .shep-rv-rel {{ font-size: var(--shep-body-size); font-weight: 600; color: var(--shep-text); }}
{_PAGE} .shep-rv-from {{ display: inline-flex; align-items: center; gap: 4px; font-size: var(--shep-key-size); color: var(--shep-text-2); }}
{_PAGE} .shep-rv-from-ic {{ flex: none; }}
{_PAGE} #shep-train-view-run .options {{ min-width: min(28rem, calc(100vw - 48px)); }}
{_PAGE} #shep-train-view-run .options li {{ min-width: 100%; }}
/* Details, at the header's end: its popover opens under it, aligned to the right. */
{_PAGE} .shep-rv-tools {{ margin-left: auto; position: relative; }}
{_PAGE} .shep-rv-pop {{ left: auto; right: 0; width: min(560px, calc(100vw - 48px)); }}
{_PAGE} .shep-rv-pop .shep-kv {{ font-size: var(--shep-key-size); gap: 4px 14px; }}
{_PAGE} .shep-rv-snap {{ font-size: var(--shep-body-size); color: var(--shep-text-2); overflow-wrap: anywhere; }}
{_PAGE} #shep-train-charts {{ padding: 8px 16px 6px !important; }}
{_PAGE} .shep-rv-res {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 6px; padding: 8px 16px; border-top: 1px solid var(--shep-border); font-size: var(--shep-body-size); color: var(--shep-text-2); }}
{_PAGE} .shep-rv-res b {{ color: var(--shep-text); margin-right: 8px; }}
{_PAGE} .shep-lock {{ flex: none; }}
{_PAGE} .shep-html svg {{ display: inline-block; vertical-align: -2px; }}
{_PAGE} #continue_run {{ flex: 1 1 auto !important; min-width: 0 !important; }}
/* An open list at least as wide as its few words need (Gradio sizes the list and each entry to
   the box, inline), so an option reads on one line; still fixed and opaque, as Gradio draws it,
   and kept inside the window. */
{_PAGE} #continue_run .options, {_PAGE} #checkpoint_dropdown .options {{ min-width: min(28rem, calc(100vw - 48px)); }}
{_PAGE} #continue_run .options li, {_PAGE} #checkpoint_dropdown .options li {{ min-width: 100%; }}
/* The chosen checkpoint's details: the one summary list in the drawer's panel, no box of its own
   (`parent_details_html`). */
{_PAGE} #shep-train-parent-details:not(:has(.shep-ckpt)) {{ display: none !important; }}
{_PAGE} .shep-ckpt .shep-kv {{ font-size: var(--shep-key-size); gap: 2px 14px; }}
/* Step 3's prompt, the check row's note under its group (`CHECK_PROMPTS`); the check's answer
   under the row takes no room until there is one. */
{_PAGE} #shep-train-check-prompt .shep-note {{ margin: 0; font-size: var(--shep-key-size); color: var(--shep-text-2); }}
{_PAGE} #continue_preview:not(:has(p, div)) {{ display: none !important; }}
{_PAGE} #shep-train-parents-note {{ margin-top: -4px; }}
/* The list's note and, at its end, the link to a typed path instead (R-49). */
{_PAGE} .shep-train-source-row {{ align-items: baseline !important; flex-wrap: wrap !important; gap: 2px 12px !important; }}
{_PAGE} .shep-train-source-row > #shep-train-parents-note {{ flex: 1 1 auto !important; width: auto !important; min-width: 0 !important; }}
{_PAGE} .shep-train-source-row > #shep-train-source-link {{ flex: none !important; width: auto !important; }}
/* The common settings' grid (`NUMBER_GRID`) on the shared grid of fields: its columns as narrow
   as a number field, its box (its role's token) or its label line, the longest of these labels
   ("Learning rate", about 7.5rem of words) and its ⓘ (`help.HIT_TARGET`), whichever is wider. The
   7.5rem is that label's measure, set by hand: a longer label in this grid changes it with it.
   The other grids keep the shared floor. */
{_PAGE} .{NUMBER_GRID} {{ --shep-field-min: max(calc(var(--shep-w-num) + 2 * var(--input-padding, 10px) + 2 * var(--input-border-width, 1px)), calc(7.5rem + {HIT_TARGET}px)); }}
{_PAGE} #shep-train-branch {{ gap: 4px !important; }}
{_PAGE} #shep-train-branch-hd .shep-note {{ margin: 2px 0 0; font-size: var(--shep-key-size); color: var(--shep-text-2); }}
/* The Model accordion: its note and facts, then each section's heading over its fields. */
{_PAGE} #shep-train-spec-facts .shep-note {{ margin: 0 0 6px; font-size: var(--shep-key-size); color: var(--shep-text-2); }}
{_PAGE} .shep-train-spec-facts {{ font-size: var(--shep-key-size); gap: 2px 14px; }}
{_PAGE} .shep-train-sub {{ margin: 6px 0 0; font-size: var(--shep-body-size); font-weight: 600; }}
/* The base form's line on what the operator set (decision S2) and Reset to reference: the
   shared row of words beside a control only while they are one line (`shep-beside-row`, the
   line's text the shared `.shep-setby`, `src/webui/style.py`). */
/* **The panels sized by what they hold** (``shep-sized``, M4 of the UI sweep; `style.py`): each a
   basis and a share of the room left, in rem, never under its minimum (the layout rule's measure,
   `src/webui/shell.py`): the form, or the Continue drawer in its place, a column of fields; the
   run view, whose four plots keep about 25rem each. The bases stand as the shares do (1 : 2.2), so
   the two panels keep the proportion they had at every width (10 : 22 of the room). */
{_PAGE} #shep-train-params {{ --shep-panel-basis: 22.5rem; --shep-panel-grow: 1; --shep-panel-min: 22.5rem; }}
{_PAGE} #shep-train-drawer {{ --shep-panel-basis: 22.5rem; --shep-panel-grow: 1; --shep-panel-min: 23rem; }}
{_PAGE} #shep-train-runview {{ --shep-panel-basis: 49.5rem; --shep-panel-grow: 2.2; --shep-panel-min: 53.75rem; }}
{SIDE} {{
  {_PAGE} > .column {{ height: 100%; min-height: 0 !important; }}
  {_PAGE} #shep-train {{ flex: 1 1 auto; min-height: 0; height: 100%; flex-wrap: nowrap !important; }}
  {_PAGE} #shep-train-page {{ flex: 1 1 auto; min-height: 0; height: auto; }}
  {_PAGE} #shep-train-params-bd, {_PAGE} #shep-train-drawer-bd {{ flex: 1 1 auto !important; min-height: 0; overflow: auto; flex-wrap: nowrap !important; }}
  {_PAGE} #shep-train-params-bd > *, {_PAGE} #shep-train-drawer-bd > * {{ flex-shrink: 0 !important; }}
  /* The parameters and the Continue drawer are dense forms by the shared rule only
     (`shep-form-dense`, the shared style sheet's: LR-S O7, never smaller text); a shorter window
     scrolls the body inside. */
  /* In every check result at 1920 x 1080 (M5-3: the first check of a finished parent and a
     parent whose dataset differs overflowed by 20 and 118 px): the source's label beside its
     choices, and the results' lines closer. */
  {_PAGE} #continue_operation, {_PAGE} #continue_device {{ display: flex !important; flex-wrap: wrap; align-items: center; gap: 2px 10px; }}
  {_PAGE} #continue_operation > [data-testid="block-info"], {_PAGE} #continue_device > [data-testid="block-info"] {{ margin: 0 !important; }}
  /* The run and checkpoint selects keep their labels above them, so each box has the drawer's
     width for its option's few words (the run's Refresh beside its box). */
  {_PAGE} #shep-train-drawer-bd {{ gap: 4px !important; }}
  {_PAGE} #shep-train-drawer-ft {{ padding: 8px 16px !important; }}
  {_PAGE} #shep-train-drawer-ft .html-container, {_PAGE} #shep-train-drawer-ft .shep-html {{ padding: 0 !important; }}
  /* Never clipped, and never cramped: each of the four plots keeps a plot area of at least
     PLOT_MIN_HEIGHT px whatever its title's keys take (the minimum is the plot box's, and each
     box around it grows to hold its content). The run view is three rows: its header, the
     charts, and the resources line. The charts take what the other two leave (the GB10 WebUI
     recheck: the resources line, kept over the plots, hid the last axis). In their row the
     toolbar is a row of its own, never over a plot (it was sticky over the top row's titles
     and plots once scrolled), and when the plots' minimum does not fit, only the plots' body
     under it scrolls: nothing is ever drawn over an axis. */
  /* (Gradio writes "overflow: visible" on the block itself, inline: only !important wins.) */
  {_PAGE} #shep-train-runview > #shep-train-charts {{ flex: 1 1 0 !important; min-height: 0 !important; overflow: hidden !important; display: flex; flex-direction: column; }}
  {_PAGE} #shep-train-charts .shep-chart-plot {{ min-height: {PLOT_MIN_HEIGHT + PLOT_AXIS_ROOM}px; }}
  /* The boxes between the charts' row and the grid take the row's height (min-height 0), so
     the grid's two rows share it, each at least what its own cards need (a card keeps its
     content's minimum: title, keys, the plot's minimum). The grid itself is never shorter than
     those rows (min-content): rows that need more than the body has make the grid taller, the
     body scrolls, and the epoch label under the grid stays under its last row (R-54; a grid
     shrunk below its rows let them run over the label). */
  {_PAGE} #shep-train-charts .shep-charts {{ min-height: 0; }}
  {_PAGE} #shep-train-charts .shep-charts-grid {{ min-height: min-content; }}
  /* The toolbar's row as dense as drawn (its buttons 30 px tall, the skill's §10 asks 24) and
     the grid's rows closer, so the room goes to the plots. */
  {_PAGE} #shep-train-charts {{ padding-top: 6px !important; padding-bottom: 4px !important; }}
  {_PAGE} #shep-train-charts .shep-charts-bar {{ flex: none; min-height: 34px; padding-bottom: 4px; }}
  {_PAGE} #shep-train-charts .shep-charts-btn {{ height: 30px; }}
  {_PAGE} #shep-train-charts .shep-charts-icon {{ height: 28px; }}
  {_PAGE} #shep-train-charts .shep-charts-grid {{ row-gap: 6px; }}
  {_PAGE} #shep-train-charts .shep-charts-body {{ flex: 1 1 0; min-height: 0; overflow-y: auto; }}
  {_PAGE} #shep-train-charts .shep-chart {{ min-height: auto; }}
  {_PAGE} #shep-train-charts .shep-charts-grid {{ grid-auto-rows: minmax(min-content, 1fr); }}
  {_PAGE} #shep-train-runview > #shep-train-rv-top {{ position: relative; z-index: 6; }}
  {_PAGE} #shep-train-runview > #resource_display {{ flex: none !important; }}
  {_PAGE} #shep-train-charts > .html-container {{ flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }}
  {_PAGE} #shep-train-charts > .html-container > div {{ flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }}
  {_PAGE} #shep-train-charts .shep-charts {{ flex: 1 1 auto; }}
  /* The run view's room, read by its own height (`RUN_VIEW_ONE_ROW`, below), never the window's. */
  {_PAGE} #shep-train-page {{ container: shep-train-page / size; }}
}}
/* A run view too short for one row of plots scrolls as a whole, its plots in flow (the plots'
   body no longer a region of its own): each plot can be brought wholly into view, nothing drawn
   over it (the header is not sticky, the resources line ends the scroll). The charts' row keeps
   what it holds (never shrunk) and takes the room left: with no plot to draw (an empty state)
   the resources line stays at the panel's foot, never mid-panel over a blank. */
@container shep-train-page (max-height: {RUN_VIEW_ONE_ROW}px) {{
  {_PAGE} #shep-train-runview {{ overflow-y: auto !important; }}
  {_PAGE} #shep-train-runview > #shep-train-charts {{ flex: 1 0 auto !important; }}
  {_PAGE} #shep-train-charts .shep-charts-body {{ flex: none; overflow-y: visible; }}
}}
{SIDE_SHORT} {{
  {_PAGE} #shep-train-rv-top {{ min-height: 40px; padding-top: 4px !important; padding-bottom: 4px !important; }}
  {_PAGE} .shep-rv-res {{ padding-top: 6px; padding-bottom: 6px; }}
}}
{_PAGE} .shep-train-fold {{ margin-left: 12px; font-size: var(--shep-body-size); min-height: 24px; }}
{SIDE} {{ {_PAGE} .shep-train-fold {{ display: none; }} }}
{STACK} {{
  {_PAGE} #shep-train-params:has(.shep-train-fold[aria-expanded="false"]) > #shep-train-params-bd {{ display: none !important; }}
  /* Folded and Automatic start folded (`FOLD_JS`): in a frame drawn before the header's
     script has set its button, the choice read in the head (`display.PARAMS_ATTR`) folds the
     body, so Training's first painted frame is in the choice's starting state. */
  &:is([{_PARAMS}="{display.FOLDED}"], [{_PARAMS}="{display.AUTO}"]) {_PAGE} #shep-train-params:not(:has(.shep-train-fold)) > #shep-train-params-bd {{ display: none !important; }}
  /* Automatic: the run view invisible in its place until the fold has decided (F2's (c),
     `PLACED_ATTR`), then shown where it stays. */
  &[{_PARAMS}="{display.AUTO}"] {_PAGE} #shep-train-page:not([{PLACED_ATTR}]) #shep-train-runview {{ visibility: hidden; }}
}}
"""


__all__ = ["PAGE_CSS", "create_training_tab", "training_chart_csv", "training_chart_series",
           "training_charts"]
