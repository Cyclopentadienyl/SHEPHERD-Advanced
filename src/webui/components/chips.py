"""
The header's two chips: operator controls (D8) and GPU jobs (M5-2, UI-A).
=========================================================================
Both are read per request, never cached between sessions: on page load, on the
shell's timer (outside ``gr.Tabs``, ``queue=False``) and after every gated act
(`src/webui/shell.py`, `PageContext.chip_refresh`).

**The D8 chip** says what D8's one check (`src/utils/operator_access.py`) answers
for the request that asked: "Operator controls: on (this machine)", or grey
"🔒 Read-only: <the failed condition in short words>" (the lock, which means
refused, leads only the read-only chip). Its ⓘ lists every operator
control and how to reach them, and, when refused, the check's own reason (which
repeats no header value). It is a display: each control checks its own request.

**Gated buttons** follow one rule (`gated`; the WebUI skill's §3, a lock means
refused): no lock while D8 allows the request; disabled, with the lock and
the visible "Operator controls only" phrase beside it (`operator_only`, which
opens this chip's whole reason), while D8 refuses it.

**The GPU chip** says what holds the one GPU slot, from the job runner
(`training_manager.active_job`) and, for a holder outside the runner, the GPU
lock's descriptive holder record (`src/utils/gpu_lock.py`): "GPU jobs: none",
"GPU job: training (job runner)", "GPU job: test run (job runner)", "GPU:
inference (this service)" (this process's CUDA inference, which holds the lock
while a model is loaded on CUDA, the ops round's I2; with where it is stopped),
"GPU: inference (pid …, since …)" (another process's) or "GPU job:
train_model.py (pid …, since …)" (what the holder record says: its command, pid
and start; never "CLI", which the record does not say). It never says "free":
the lock is cooperative (a GPU process that does not take it is not stopped by
it), and inference on the CPU takes no lock, which its ⓘ says. The research
start controls repeat its words, with where to stop this service's inference
(`busy_words`); the job runner's refusal stays the authority.

**Four states that are no holder, each its own** (R-STATE, the owner's
"unread" of 2026-11-24: they shared one kind and two of them "not read"):
"GPU jobs: not set up" (no workspaces folder, so no lock: ``unset``, grey and
hollow, a missing setting), "… not read yet" (before the first read after a
page load: ``pending``, grey with no mark), "GPU jobs: could not be read" (the
read raised: ``unreadable``, grey and hollow, cannot be verified) and "GPU
jobs: lock not usable" (a lock problem, which refuses every managed job:
``blocked``, the red cross). Each is its chip's kind, its ``data-state`` and
its class (`style.py`, the status tokens).

**Nothing here raises and no exception text is shown**: a read that fails is the
grey "could not be read" state with a fixed sentence. Every value from a file
or a request is escaped. A server path (the lock file's, in a lock problem) is
named only to a request D8 allows.

Module: src/webui/components/chips.py
"""
from __future__ import annotations

import html
import logging
from datetime import datetime
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional

import gradio as gr

from src.config.server_settings import DATA_LOCATIONS, GPU_LOCK_NOTICE, gpu_lock_lead
from src.utils.gpu_lock import SERVING_JOB_TYPE, held_by_inference, lock_state
from src.utils.operator_access import CONDITIONS, OperatorAccess, reason_parts
from src.webui.components.help import REF_PREFIX, help_button

logger = logging.getLogger(__name__)

#: The failed condition in short words, by D8's condition code.
D8_SHORT = {
    "deployment_mode": "deployment mode not set to M1",
    "unreadable_request": "request not readable",
    "not_loopback": "request not local",
    "forwarding_header": "forwarded by a proxy",
    "host_not_loopback": "not addressed to localhost",
    "origin_mismatch": "sent from another origin",
    "cross_site": "sent from another site",
}
assert set(D8_SHORT) == set(CONDITIONS) - {"enabled"}

D8_ON = "Operator controls: on (this machine)"
#: The D8 chip's short words (`Chip.short`): on, and read-only (its lock leads it).
D8_ON_SHORT = "Operator controls: on"
D8_READONLY_SHORT = "Read-only"

#: **The lock means "refused"** (the WebUI skill's §3): a gated control shows
#: it only while D8 refuses the request it was drawn for (`gated`).
LOCK = "🔒"
#: Who can act, beside a control D8 refuses (`operator_only`; R-WHY's ``d8``
#: phrase, `renderers.REASON_PHRASES`).
OPERATOR_ONLY = "Operator controls only"


def operator_only(condition: Optional[str] = None, *, control: Optional[str] = None) -> str:
    """**The phrase beside a gated control D8 refuses** for this request
    (R-WHY, `renderers.reason_phrase`): "Operator controls only", a
    focusable link that opens the D8 chip's whole reason in the one help
    bubble (the condition D8 named is the chip's, said there once, so
    `condition` changes nothing here). `control`: the element id of the
    control it explains. Every page says it so, beside the control it turns
    off, after the lock."""
    from src.webui.components.renderers import reason_phrase

    del condition
    return reason_phrase("d8", control=control)


def gated(label: str, allowed: bool, *, interactive: bool = True) -> Dict[str, Any]:
    """**The one rule of a gated button** (the WebUI skill's §3), as the
    fields of its ``gr.update``: while D8 allows the request, its words as they
    are, with no lock, usable when `interactive` (the page's own condition: a
    selection, a running job); while D8 refuses it, disabled, with the lock
    before its words, and the page shows `operator_only` beside it. Each
    handler still checks its own request first: a greyed-out button is not a
    control."""
    return {"value": label if allowed else f"{LOCK} {label}",
            "interactive": bool(allowed and interactive)}

#: Every operator control, as the D8 chip's ⓘ lists them (no exception
#: remains): a term row per area, each of two bubble lines at most.
D8_SCOPE = (
    "Data and tests: import, test start and cancel, registration\n"
    "Models: checkpoint list, model load, stopping inference, pipeline reload\n"
    "Training: training start and stop\n"
    "Service: saving settings and data locations, restart, stopping the service"
)
#: How to reach them (R-HELP, the owner's C9 of 2026-11-24: for general users
#: the desktop start comes before SSH and the variables): the service started
#: from its desktop entry on this computer, in the product's own words
#: (`server_settings.MODE_NOT_SET_WHY`, the Settings page's Stop service), then
#: what the request needs, the SSH forward among them; the start-up script,
#: the variable and the SSH command in the trailing Ref line (each D8 chip's ⓘ
#: ends with it, `d8_chip`).
D8_HOW = (
    "They need the service started from its desktop entry, and a request that:\n"
    "- Opens it as localhost here, or through an SSH forward\n"
    "- Has no forwarding header (no reverse proxy), from this dashboard\n"
    "Ref: launch_shepherd.sh or SHEPHERD_DEPLOYMENT_MODE=M1, ssh -L 8264:localhost:8264"
)
#: Each D8 chip's lead (the bubble's first line, `help.help_lines`), which
#: the list of controls (`D8_SCOPE`) follows.
D8_ON_LEAD = "This request may use the operator controls:"
D8_READONLY_LEAD = "This request may not use the operator controls:"

#: What the GPU chip's ⓘ always says, after its state's words (`gpu_detail`).
GPU_SCOPE = (
    "One GPU lock covers:\n"
    "- Training and test runs, from this dashboard, the API or the formal scripts\n"
    "- This service's inference, while a model is loaded on CUDA\n"
    "A second holder is refused, not queued. Inference on the CPU takes no lock."
)
#: The scripts `GPU_SCOPE` names in words, said in its trailing Ref line.
GPU_SCOPE_REF = "train_model.py, measure_scorer.py"
#: The GPU chip's lead when nothing holds the lock (its words: "none", never "free").
GPU_FREE_LEAD = "No managed job holds the GPU lock now."

GPU_NONE = "GPU jobs: none"
#: This service's CUDA inference holding the lock (`gpu_lock.held_by_inference`).
GPU_INFERENCE = "GPU: inference (this service)"
#: The GPU chip's short words (`Chip.short`) for inference (this service's or another
#: process's) and for a holder outside the runner, whose command, pid and start stay its text.
GPU_INFERENCE_SHORT = "GPU: inference"
GPU_HELD_SHORT = "GPU: in use"
#: Where an operator frees the GPU from this service's inference: said beside
#: every research start it disables (`busy_words`) and in the chip's ⓘ.
STOP_INFERENCE_HERE = "stop it with Stop inference on Diagnosis"
#: The same step as its own sentence, after the chip's words (`busy_words`).
STOP_INFERENCE_STEP = "Stop it with Stop inference on Diagnosis"
#: **The states that are no holder** (R-STATE): before the first read, a read
#: that raised, and a lock that cannot be used; with no workspaces folder,
#: `GPU_NOT_CONFIGURED`. Each its own words, never "not read" for two of them.
GPU_PENDING = "GPU jobs: not read yet"
D8_PENDING = "Operator controls: not read yet"
GPU_UNREADABLE = "GPU jobs: could not be read"
GPU_BLOCKED = "GPU jobs: lock not usable"
#: **No workspaces folder, so no GPU lock** (review of 8242b47, P2-4; the UI
#: sweep of 2026-11-22): a missing setting in its own short words, grey, the
#: header on one line at a laptop's width ("GPU jobs: refused, no workspaces
#: folder" took 308 px and wrapped the header at 1280).
GPU_NOT_CONFIGURED = "GPU jobs: not set up"
#: What the chip's ⓘ says then, from the GPU notice's own parts
#: (`server_settings.GPU_LOCK_NOTICE`, the one source the pages' notices read):
#: its state, its next step and where the lock is and who takes it (its last
#: row restates the state, which is the lead here), its references in the Ref
#: line. It names no server path, so every request may see it.
GPU_NOT_CONFIGURED_DETAIL = "\n".join((GPU_LOCK_NOTICE.summary, f"{GPU_LOCK_NOTICE.action}.",
                                       *GPU_LOCK_NOTICE.details[:-1]))
GPU_NOT_CONFIGURED_REF = ", ".join(GPU_LOCK_NOTICE.ref)
#: The chip's ⓘ before its first read (`CHIPS_PLACEHOLDER`).
NOT_READ_YET = "Not read yet. The page reads it once it has loaded."
#: Where a request that may not see the lock's problem is told to look.
GPU_LOCK_WHY_HIDDEN = f"An operator sees why in {DATA_LOCATIONS}."
_RUNNER_NOUN = {"training": "training", "test": "test run"}

_LOCK_SVG = ('<svg width="12" height="12" viewBox="0 0 16 16" aria-hidden="true" focusable="false">'
             '<rect x="3" y="7" width="10" height="7.5" rx="1.6" fill="currentColor"/>'
             '<path d="M5.2 7V5.2a2.8 2.8 0 0 1 5.6 0V7" fill="none" stroke="currentColor" '
             'stroke-width="1.6"/></svg>')

#: The ids of the hidden elements holding each chip's ⓘ text: the one source of
#: a reason a chip says, which a dimmed control's phrase opens by id
#: (`renderers.reason_phrase`, R-WHY).
D8_TEXT_ID = "shep-chip-d8-text"
GPU_TEXT_ID = "shep-chip-gpu-text"
#: **What the D8 chip's phrase opens** (R-WHY's ``d8`` phrase; R-HELP, the owner's C9 of
#: 2026-11-24, the L8 close): the hidden part of the same chip that answers the phrase's
#: question, why this control is off for this request (`Chip.why`), apart from the chip's
#: whole ⓘ, whose list of every operator control the header's ⓘ keeps. The whole ⓘ in a
#: phrase's bubble was 320 x 507 px, over the bubble's budget, and covered controls in every
#: place it could open at 1280 x 720.
D8_WHY_ID = "shep-chip-d8-why"
#: Each chip's ⓘ title, its bubble's title wherever it opens.
CHIP_TITLES = {"d8": "Operator controls", "gpu": "GPU jobs"}

#: **The kinds in which the GPU lock cannot be taken now** (R-STATE): not set
#: up, could not be read, not usable. A start the lock refuses reads them by
#: kind (the Test page's `start_state`), never by the chip's words; a holder
#: is ``busy``, nothing held ``none``, before the first read ``pending``.
LOCK_UNUSABLE = ("unset", "unreadable", "blocked")


class Chip(NamedTuple):
    """One chip: its state (`kind`: its ``data-state`` and its CSS modifier,
    ``on``, ``readonly``, ``none``, ``busy``, ``unset``, ``pending``,
    ``unreadable`` or ``blocked``), its words, its ⓘ text and,
    for a holder an operator here can end (this service's inference), where
    to end it (`remedy`, "" otherwise)."""

    kind: str
    text: str
    detail: str
    remedy: str = ""
    #: The cause a dimmed control's phrase names this chip's reason by
    #: (``data-reason``: `renderers.REASONS`, R-WHY), "" for none.
    reason: str = ""
    #: What that phrase opens, when it is not the whole ⓘ (`D8_WHY_ID`): the state and
    #: this request's own reason, never the list of what the chip covers; "" for the
    #: whole ⓘ.
    why: str = ""
    #: **Its short words** (the compact header, `shell`'s compact navigation, LR2i; LR-S2 §2):
    #: the state's words without their details (the holder's process, the condition that
    #: failed, where it runs), drawn with the chip's mark (the WebUI skill's §6: word and mark)
    #: where the header has no room for the whole words; the whole words stay the chip's text
    #: for a screen reader and its ⓘ one click away. "" for the same words as `text`.
    short: str = ""


# ---------------------------------------------------------------------------
# D8
# ---------------------------------------------------------------------------
def d8_chip(access: OperatorAccess) -> Chip:
    """The D8 chip for one decision. Allowed: the controls, then what they
    need (`D8_HOW`). Refused: the controls, then this request's own reason,
    D8's words (also the API's refusal): what failed and what to do, its
    codes in the bubble's one trailing Ref line (`reason_parts`), so the
    general conditions are not said again beside the one that failed.
    **What a refused control's phrase opens** (`Chip.why`, `D8_WHY_ID`): the
    state as its lead, then D8's own reason for this request (what failed,
    then the next step) and the same Ref line; the list of controls stays in
    the chip's ⓘ."""
    if access.allowed:
        return Chip("on", D8_ON, f"{D8_ON_LEAD}\n{D8_SCOPE}\n\n{D8_HOW}", short=D8_ON_SHORT)
    short = D8_SHORT.get(access.condition, "request not readable")
    text, ref = reason_parts(access.reason)
    ref_line = f"{REF_PREFIX} {ref or D8_HOW.rpartition(REF_PREFIX)[2].strip()}"
    return Chip("readonly", f"Read-only: {short}",
                f"{D8_READONLY_LEAD}\n{D8_SCOPE}\n\nFor this request: {text}\n{ref_line}",
                reason="d8", why=f"{D8_READONLY_LEAD.rstrip(':')}.\n{text}\n{ref_line}",
                short=D8_READONLY_SHORT)


# ---------------------------------------------------------------------------
# GPU jobs
# ---------------------------------------------------------------------------
def gpu_detail(text: str, *refs: str) -> str:
    """**A GPU chip's ⓘ text, the one way every state composes it**: the
    state's own words, then what the lock covers (`GPU_SCOPE`), then one
    trailing Ref line that names every reference the bubble's words lean on:
    the state's own, then the scope's (`GPU_SCOPE_REF`), each once (R-HELP,
    the owner's C9 of 2026-11-24: the full reference stays reachable; L7's C9
    had dropped the scope's to keep the line to two bubble lines, a reminder,
    not a rule). The bubble shows a "Ref:" line as the muted reference line,
    the last (`help.help_lines`, the WebUI skill's §7); a state's own Ref line
    placed before the scope stood mid-bubble (T06 review)."""
    named = list(dict.fromkeys((*refs, GPU_SCOPE_REF)))
    return f"{text}\n\n{GPU_SCOPE}\nRef: {', '.join(named)}"


def _since(started_at: Any) -> Optional[str]:
    """``HH:MM UTC`` from a holder record's ISO time, or None."""
    if not isinstance(started_at, str):
        return None
    try:
        moment = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        return None
    from src.webui.components.renderers import clock_utc

    return clock_utc(moment, seconds=False)


def _command(value: Any) -> str:
    """A holder record's command on one line, whole (LR2b: no character cut; the
    record holds the script the job started, as `gpu_lock` was given it)."""
    return " ".join(str(value or "unknown command").split())


def gpu_chip_from(active: Optional[Mapping[str, Any]], lock: Mapping[str, Any],
                  *, operator: bool) -> Chip:
    """The GPU chip from the runner's active job and the lock as
    `src.utils.gpu_lock.lock_state` reads it now, the one place that turns the
    lock's location and probe into a status (root-cause review, P24-S3): its
    ``problem``, ``unset`` (the problem is that no workspaces root is set),
    ``held_by`` (who holds it at this instant, in words; None when free),
    ``holder`` (the holder's description record, or None) and
    ``holder_alive`` (True, False, or None when that cannot be told).
    `operator` says whether the asking request may see a server path.
    """
    if active:
        job_type = active.get("job_type")
        noun = _RUNNER_NOUN.get(job_type, "job")
        text, short = f"GPU job: {noun} (job runner)", f"GPU job: {noun}"
        if active.get("status") == "stopping":
            # Short, the stop is the state and the job its detail (the whole words keep it): the
            # chip keeps its width as a job stops (the review's N-TRIGGER-1).
            text, short = text + " · stopping", "GPU job: stopping"
        return Chip("busy", text, gpu_detail(f"Held by the job runner's {noun}."), reason="gpu_busy",
                    short=short)
    if lock.get("unset"):
        return Chip("unset", GPU_NOT_CONFIGURED,
                    gpu_detail(GPU_NOT_CONFIGURED_DETAIL, GPU_NOT_CONFIGURED_REF))
    if lock.get("problem"):
        # One lead with the read-only deployment view (`server_settings.gpu_lock_lead`;
        # BACKLOG 120, fix round 1, F4): a check the system refused is a lock not checked.
        detail = gpu_lock_lead(lock.get("refused_by_system"))
        # An operator reads the problem itself (it says where to correct it);
        # anyone else, where an operator sees why, never the value's words.
        detail += f"\n{lock['problem']}" if operator else f"\n{GPU_LOCK_WHY_HIDDEN}"
        return Chip("blocked", GPU_BLOCKED, gpu_detail(detail), reason="gpu_problem")
    description = str(lock.get("held_by") or "")
    if not description:
        return Chip("none", GPU_NONE, gpu_detail(GPU_FREE_LEAD))
    holder = lock.get("holder")
    alive = isinstance(holder, Mapping) and lock.get("holder_alive") is not False
    if held_by_inference(lock):
        # **This service's inference**, named as such, never by its holder
        # record's words (which name the host), by the one rule the job
        # runner's refusal names it by (`gpu_lock.held_by_inference`).
        return Chip("busy", GPU_INFERENCE,
                    gpu_detail("Held by this service's inference: a model is loaded on CUDA.\n"
                               f"To start a training or a test run, {STOP_INFERENCE_HERE} "
                               "(Model in use).", "POST /api/v1/pipeline/stop"),
                    remedy=STOP_INFERENCE_STEP, reason="gpu_busy", short=GPU_INFERENCE_SHORT)
    if alive:
        # What the holder record says, and only that: its command, pid and
        # start. A formal CLI run and another server's job runner write the
        # same record (the runner starts the same scripts), so the record does
        # not say which it is, and neither does the chip (M5-3: a job of a
        # second server on the same lock read "CLI").
        parts = []
        pid = holder.get("pid")
        if isinstance(pid, int) and not isinstance(pid, bool):
            parts.append(f"pid {pid}")
        since = _since(holder.get("started_at"))
        if since:
            parts.append(f"since {since}")
        serving = holder.get("job_type") == SERVING_JOB_TYPE
        what = GPU_INFERENCE_SHORT if serving else f"GPU job: {_command(holder.get('command'))}"
        text = what + (f" ({', '.join(parts)})" if parts else "")
        short = GPU_INFERENCE_SHORT if serving else GPU_HELD_SHORT
    else:
        text, short = "GPU job: lock held, holder not described", GPU_HELD_SHORT
    return Chip("busy", text, gpu_detail(f"Held by {description}."), reason="gpu_busy", short=short)


def busy_words(chip: Chip) -> str:
    """The GPU chip's words as a research start control repeats them beside the
    start it disables (the Training run bar, Fine-tune, Test): the chip's own,
    then, for this service's inference, where to stop it. A display: the job
    runner refuses a start itself, naming the holder."""
    return f"{chip.text}. {chip.remedy}" if chip.remedy else chip.text


def read_gpu_chip(manager: Any, *, operator: bool,
                  lock_reader: Callable[[], dict] = lock_state) -> Chip:
    """The GPU chip, read now; the grey "could not be read" state when
    anything fails."""
    try:
        return gpu_chip_from(manager.active_job(), lock_reader(), operator=operator)
    except Exception:  # noqa: BLE001 - a chip that raises would hide the page's state
        logger.exception("The GPU chip could not be read")
        return Chip("unreadable", GPU_UNREADABLE,
                    gpu_detail("The job runner or the GPU lock could not be read just now."))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def chip_html(chip: Chip, *, which: str) -> str:
    """One chip as HTML: its words (with ``title``, since a long one may end in a
    titled ellipsis), its short words (`Chip.short`, drawn only by the compact header, hidden
    from a screen reader, which reads the whole words), its ⓘ and the ⓘ's hidden text, all
    escaped."""
    text_id = D8_TEXT_ID if which == "d8" else GPU_TEXT_ID
    title = CHIP_TITLES[which]
    # A lock means "refused" (the WebUI skill's §3): only a read-only D8 chip
    # leads with it; a lock that refuses every managed job with the error's
    # cross (the skill's §6); a chip not read yet with no mark; the others
    # with the dot.
    if which == "d8" and chip.kind == "readonly":
        lead = _LOCK_SVG
    elif chip.kind == "blocked":
        # The status table's own shape (read here, not at import: the
        # renderers read this module's ids as they load).
        from src.webui.components.renderers import STATUS_MARKS

        lead = f'<span class="shep-chip-mark" aria-hidden="true">{STATUS_MARKS["error"][0]}</span>'
    elif chip.kind == "pending":
        lead = ""
    else:
        lead = '<span class="shep-dot" aria-hidden="true"></span>'
    words = html.escape(chip.text)
    short = html.escape(chip.short or chip.text)
    reason = f' data-reason="{html.escape(chip.reason)}"' if chip.reason else ""
    # The D8 chip always carries what its phrase opens (a phrase drawn by a page's answer may
    # meet a chip read on another tick): its `why`, or its whole ⓘ while nothing is refused.
    why = (f'<span id="{D8_WHY_ID}" hidden>{html.escape(chip.why or chip.detail)}</span>'
           if which == "d8" else "")
    return (
        f'<span class="shep-chip shep-chip-{which} shep-chip-{chip.kind}" '
        f'data-state="{chip.kind}"{reason}>{lead}'
        f'<span class="shep-chip-text" title="{words}">{words}</span>'
        f'<span class="shep-chip-short" aria-hidden="true">{short}</span>'
        f'{help_button(f"chip-{which}", title, describedby=text_id, extra_class="shep-i-chip")}'
        f'<span id="{text_id}" hidden>{html.escape(chip.detail)}</span>{why}</span>'
    )


def chips_html(d8: Chip, gpu: Chip) -> str:
    """Both chips, as the header shows them."""
    return (f'<div class="shep-chips" role="status" aria-live="polite">'
            f'{chip_html(d8, which="d8")}{chip_html(gpu, which="gpu")}</div>')


#: Shown until the first read after a page load (the app is built before the
#: server serves, so nothing is read at build time).
CHIPS_PLACEHOLDER = chips_html(
    Chip("pending", D8_PENDING, f"{NOT_READ_YET} Operator controls:\n{D8_SCOPE}\n\n{D8_HOW}"),
    Chip("pending", GPU_PENDING, gpu_detail(NOT_READ_YET)))


def chips_on_change(seen: Any, now: Any, request: Any) -> Any:
    """The chips' update for a page's poll that read the GPU job state: both
    chips read again, for this request and on this tick, when what the poll
    read differs from what it read on its last tick (or it has not read it
    yet); nothing sent otherwise. So the header follows a job's start or end on
    the tick the page sees it (M5-3: "GPU jobs: none" stood beside Training's
    run bar showing a test run, the two read on different timers), with no
    timer and no request of its own."""
    if seen is not None and seen == now:
        return gr.update()
    return read_chips(request)


def read_chips(request: gr.Request) -> str:
    """Both chips for the request that asked: the shell's load, timer and
    after-gated-act step call this with ``queue=False``. Gradio passes the
    request through the positional ``gr.Request`` parameter."""
    from src.api.services.training_manager import training_manager
    from src.webui.operator_access import operator_access

    try:
        access = operator_access(request)
    except Exception:  # noqa: BLE001 - the helper does not raise; a chip never does
        logger.exception("The D8 chip could not be read")
        access = OperatorAccess(False, "unreadable_request", "This request could not be read.")
    return chips_html(d8_chip(access),
                      read_gpu_chip(training_manager, operator=access.allowed))


__all__ = [
    "CHIPS_PLACEHOLDER",
    "Chip",
    "D8_HOW",
    "D8_WHY_ID",
    "D8_ON",
    "D8_ON_SHORT",
    "D8_READONLY_SHORT",
    "D8_SCOPE",
    "D8_SHORT",
    "GPU_HELD_SHORT",
    "GPU_INFERENCE",
    "GPU_INFERENCE_SHORT",
    "GPU_NONE",
    "GPU_LOCK_WHY_HIDDEN",
    "D8_PENDING",
    "GPU_BLOCKED",
    "GPU_NOT_CONFIGURED",
    "GPU_PENDING",
    "GPU_UNREADABLE",
    "GPU_SCOPE",
    "GPU_SCOPE_REF",
    "LOCK",
    "LOCK_UNUSABLE",
    "OPERATOR_ONLY",
    "STOP_INFERENCE_HERE",
    "busy_words",
    "chip_html",
    "chips_html",
    "chips_on_change",
    "d8_chip",
    "gated",
    "gpu_chip_from",
    "gpu_detail",
    "operator_only",
    "read_chips",
    "read_gpu_chip",
]
