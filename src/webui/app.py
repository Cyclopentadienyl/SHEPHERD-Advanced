"""
SHEPHERD-Advanced Gradio Dashboard
====================================
Main Gradio application with tabbed interface.

Module: src/webui/app.py
Absolute Path: /home/user/SHEPHERD-Advanced/src/webui/app.py

Purpose:
    Build and export the Gradio Blocks application for the SHEPHERD-Advanced
    dashboard, and mount it into the FastAPI app at /ui (`mount_dashboard`).

Layout (M5-2, UI-A): the shell (`src/webui/shell.py`) lays out two navigation
levels, "Diagnosis (clinical)" (the first screen), "Research (pre-clinical)"
with Datasets · Training · Fine-tune · Test · Models, and "⚙ Settings"; the
header's chips;
the shared timers; and gives each page builder the page context (the page
contract is the shell's docstring). The runtime line stays at the bottom.

Dependencies:
    - gradio==6.30.0 (pinned in pyproject.toml). From Gradio 6 a mounted app
      takes its theme, CSS, head and JS from gr.mount_gradio_app(), not from
      gr.Blocks(); `mount_dashboard` is the one place that passes them
      (`mount_options`: the theme, the CSS, and the head: every style sheet and
      the scripts of the display choices' early read, `display.DISPLAY_HEAD`,
      the shared ⓘ, the shell, the touch record,
      `training_console.TOUCH_HEAD`, Diagnosis' inputs generation,
      `diagnosis_panel.INPUTS_HEAD`, and its card's focus keeper,
      `diagnosis_panel.STOP_FOCUS_HEAD`, and the downloads',
      `exports.DOWNLOAD_HEAD`).

Called by:
    - src.api.main (`mount_dashboard`, at /ui)

Version: 1.0.0
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, List, Tuple

import gradio as gr

from src.utils.version_checker import (
    DEGRADED,
    NOTICE,
    SLOWER,
    Issue,
    format_runtime_line,
    issue_of,
    probe_runtime,
)
from src.webui import exports, shell
from src.webui.components import (
    datasets_page,
    diagnosis_panel,
    display,
    finetune_page,
    models_page,
    notify,
    runtime_settings,
    test_page,
    training_console,
)
from src.webui.components import renderers as r
from src.webui.components.datasets_page import create_datasets_page
from src.webui.components.diagnosis_panel import create_diagnosis_tab
from src.webui.components.help import HELP_CSS, HELP_HEAD, HelpRegistry
from src.webui.components.runtime_settings import create_runtime_settings_tab
from src.webui.components.training_console import create_training_tab
from src.webui.style import SHELL_CSS

if TYPE_CHECKING:
    from fastapi import FastAPI


#: The runtime line's words when every checked module imports (a normal state:
#: quiet, no mark; the WebUI skill's §6).
RUNTIME_OK = "Runtime: every checked module imports."
#: The footer's own failure (the probe raised): the consequence and where the error
#: is, never its text (the WebUI skill's §9b; LR2e).
RUNTIME_UNREAD = "Runtime status unavailable: the environment could not be probed."
#: Where that error is (its Details row).
RUNTIME_UNREAD_ROW = ("Error", "written to the service log")

logger = logging.getLogger(__name__)


def _and(names: List[str]) -> str:
    """"a", "a and b", "a, b and c"."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _summary_words(issues: List[Issue], *, also: bool) -> str:
    """**The issues that limit nothing here, said as one summary naming their kinds**
    (LR-D2; the WebUI skill's §6: slower, unavailable, never a bare count): "Also: slower
    PyG kernels, the CPU vector index and the GPU vector backend unavailable." Each is
    named, once, by what it is about (`Issue.name`); each is one row of the footer's
    "Details ›"."""
    slower = list(dict.fromkeys(i.name for i in issues if i.kind == SLOWER))
    gone = list(dict.fromkeys(i.name for i in issues if i.kind != SLOWER))
    groups = ([_and(slower)] if slower else []) + ([f"{_and(gone)} unavailable"] if gone else [])
    return f"{'Also' if also else 'Runtime'}: {', '.join(groups)}."


def _issue_row(issue: Issue) -> Tuple[str, str]:
    """An issue's row under the footer's "Details ›": what it is about, then, for one that
    limits (its lead already a line of the footer), its cause and technical rows; for one
    merged into the summary, its whole words and rows. Escaped; never an exception's text
    (the probe's issues hold none: `version_checker`)."""
    words = ([issue.cause] if issue.limits else [issue.said()]) + list(issue.details)
    term = issue.name[:1].upper() + issue.name[1:] if issue.name else "Runtime"
    return term, "".join(f"<div>{r.e(w)}</div>" for w in words if w)


def _runtime_footer() -> str:
    """The always-visible runtime line, as HTML every value of which is
    escaped.

    **What limits the reader stays, the rest is one summary, the versions under
    Details** (LR-D2, the WebUI skill's §6; LR2e): each issue that limits what a
    reader can do here (`Issue.limits`: GNN scoring cannot run, GPU training is
    unavailable, the runtime unknown) keeps its consequence line, led by the shared
    mark of an error (a degraded runtime) or of a condition to watch, with its step;
    the others merge into one summary line that names their kinds ("Also: slower
    PyG kernels, the CPU vector index unavailable."), never a bare count; one
    "Details ›" closes the last line, holding each issue's row and the versions
    (`format_runtime_line`). A runtime with no issue reads quietly, its versions
    under the same "Details ›". The colours are the status tokens, never a raw hex.

    **No exception's text, Details included** (the WebUI skill's §9b): the probe's
    issues carry none (`version_checker` logs them), and this footer's own failure
    says its consequence and where the error is, the exception going to the service
    log (`logger.exception`).

    Wrapped: this footer exists to report a broken environment, so it must not
    itself break in one. Its own failure is rendered rather than raised.
    """
    try:
        report = probe_runtime()
        line = format_runtime_line(report)
        status = report.get("status")
        parts = report.get("issue_parts")
        issues = [issue_of(x) for x in (parts if parts is not None else report.get("issues", []))]
    except Exception:  # noqa: BLE001 — a footer that raises reports nothing
        logger.exception("The runtime footer could not probe the environment")
        return ('<div class="shep-rt">' + r.marked_line("error", RUNTIME_UNREAD,
                                                         rows=[RUNTIME_UNREAD_ROW]) + "</div>")
    versions = ("Versions", r.e(line))
    if status not in (DEGRADED, NOTICE) or not issues:
        return f'<div class="shep-rt">{r.more_line(RUNTIME_OK, r.summary_list([versions]))}</div>'
    mark = "error" if status == DEGRADED else "warn"
    limiting = [i for i in issues if i.limits]
    others = [i for i in issues if not i.limits]
    lines = [(mark, " ".join(w for w in (i.lead, i.step) if w)) for i in limiting]
    if others:
        lines.append(("warn", _summary_words(others, also=bool(limiting))))
    rows = [_issue_row(i) for i in (*limiting, *others)]
    rows = [row for row in rows if row[1]] + [versions]
    drawn = [r.marked_line(kind, words) for kind, words in lines[:-1]]
    drawn.append(r.marked_line(*lines[-1], rows=rows))
    return f'<div class="shep-rt">{"".join(drawn)}</div>'


#: The dashboard's CSS: the IBM Plex font files (served by the API at /static,
#: so the page needs no network) and the polled panels' loading flash. Passed
#: to the mount (`mount_dashboard`).
DASHBOARD_CSS = """
    /* IBM Plex Sans — local font files (offline-safe), the type scale's two
       weights (400, 600; the WebUI skill's §2, R-17): a 500 or 700 asked for
       anywhere (Gradio's own CSS) is drawn in the nearest of these. */
    @font-face {
        font-family: 'IBM Plex Sans';
        src: url('/static/fonts/ibm-plex-sans-400.woff2') format('woff2');
        font-weight: 400;
        font-style: normal;
        font-display: swap;
    }
    @font-face {
        font-family: 'IBM Plex Sans';
        src: url('/static/fonts/ibm-plex-sans-600.woff2') format('woff2');
        font-weight: 600;
        font-style: normal;
        font-display: swap;
    }

    /* CSS fallback stack (not in theme font= to avoid Gradio trying to load them as files).
       Code, paths and identifiers keep the monospace token over this rule by a rule of two
       classes (style.py's `.gradio-container .shep-mono`, `code`). */
    .gradio-container, .gradio-container * {
        font-family: 'IBM Plex Sans', system-ui, sans-serif !important;
    }

    /* Suppress Gradio's opacity/loading flash on the polled resources line */
    #resource_display,
    #resource_display *,
    div:has(> #resource_display) {
        animation: none !important;
        transition: none !important;
        opacity: 1 !important;
    }
    #resource_display.pending,
    #resource_display.generating,
    div:has(> #resource_display).pending,
    div:has(> #resource_display).generating {
        opacity: 1 !important;
        pointer-events: auto !important;
    }
    #resource_display .eta-bar,
    div:has(> #resource_display) .eta-bar {
        display: none !important;
    }
"""

#: Each page's own style sheet (the page contract, `src/webui/shell.py`): a page
#: module's ``PAGE_CSS``, listed here beside its builder in `PAGES`.
PAGE_CSS = (
    datasets_page.PAGE_CSS,
    diagnosis_panel.PAGE_CSS,
    test_page.PAGE_CSS,
    models_page.PAGE_CSS,
    training_console.PAGE_CSS,
    finetune_page.PAGE_CSS,
    runtime_settings.PAGE_CSS,
)


def dashboard_head(page_css: tuple = PAGE_CSS) -> str:
    """The page's head (M5-2), given to the mount (`mount_options`):

    - **one ``<style>`` element: the shared ⓘ's, the shell's (with the research
      tab groups', `shell.TAB_GROUP_CSS`) and every page's style sheet**
      (`PAGE_CSS`). Gradio 6.30 rewrites the mount's ``css=``:
      inside an ``@media`` rule it keeps only a copy of each selector prefixed
      with ``.gradio-container … .contain``, so a media query there cannot
      reach the page frame above ``.contain`` (the one-screen layout needs
      ``body`` and Gradio's containers), and it drops ``@supports`` and
      ``@container`` rules. A style element in the head is applied as written;
    - **the head scripts**: the display choices' early read (this browser's
      saved choices written on the root element before anything is painted:
      `display.DISPLAY_HEAD`), the shared ⓘ (and Copy), the shell (always
      light, title, header row), the touch record's (every edit of a
      field whose touches a form records is that field's input, an emptied
      text box included, and is in the form's record before a click made
      after it goes out: `training_console.TOUCH_HEAD`), Diagnosis' inputs
      generation (each edit of an input an answer depends on counted in its
      own event, and the page's gate written for it:
      `diagnosis_panel.INPUTS_HEAD`), its card's focus keeper (a focus a
      drawing of the card hides goes to the card's next control:
      `diagnosis_panel.STOP_FOCUS_HEAD`) and the downloads' (a click on a
      link to the download route is a download, never a visit:
      `exports.DOWNLOAD_HEAD`). They run once per page load, before any
      component exists, so each works by document-level (or window-level)
      delegation.
    """
    return ("<style>" + HELP_CSS + SHELL_CSS + shell.TAB_GROUP_CSS + "".join(page_css) + "</style>"
            + display.DISPLAY_HEAD + HELP_HEAD + shell.SHELL_HEAD + training_console.TOUCH_HEAD
            + diagnosis_panel.INPUTS_HEAD + diagnosis_panel.STOP_FOCUS_HEAD
            + exports.DOWNLOAD_HEAD)


DASHBOARD_HEAD = dashboard_head()

#: Text sizes of the theme: nothing under 14 px, body 15 px (the approved look),
#: and only the type scale's three sizes (the WebUI skill's §2, R-17): keys and
#: meta 14, body and values 15 (a large button's text, Gradio's ``lg``, too),
#: a region's title 20 (a Markdown heading's ``xl`` and ``xxl``). In rem, as the
#: style sheet's tokens are (`style.SHELL_CSS`' ``--shep-*-size``; LR-S O4, LR2h):
#: those sizes at the browser's default 16 px, and every Gradio text the theme
#: sizes (labels, inputs, buttons, prose) follows the reader's setting with them.
TEXT_SIZE = gr.themes.Size(name="shepherd", xxs="0.875rem", xs="0.875rem", sm="0.875rem",
                           md="0.9375rem", lg="0.9375rem", xl="1.25rem", xxl="1.25rem")


#: The monospace faces Gradio's own pieces name (its ``--font-mono``): the
#: system's, as the style sheet's ``--shep-mono`` names them (no monospace
#: font file ships; `style.py`, M7).
FONT_MONO = ("ui-monospace", "Menlo", "Consolas", "DejaVu Sans Mono", "Liberation Mono", "monospace")


def _dashboard_theme() -> gr.themes.Base:
    """The Soft theme with IBM Plex Sans (its files are declared in DASHBOARD_CSS)
    and the system's monospace faces (`FONT_MONO`)."""
    return gr.themes.Soft(
        font=["IBM Plex Sans"],
        font_mono=list(FONT_MONO),
        text_size=TEXT_SIZE,
    )


#: Each page's builder, by the shell's page ids (the page contract; a page's
#: style sheet goes in `PAGE_CSS`).
PAGES = {
    shell.CLINICAL: create_diagnosis_tab,
    shell.DATASETS: create_datasets_page,
    shell.TRAINING: create_training_tab,
    shell.FINETUNE: finetune_page.create_finetune_page,
    shell.TEST: test_page.create_test_page,
    shell.MODELS: models_page.create_models_page,
    shell.SETTINGS: create_runtime_settings_tab,
}


def create_gradio_app() -> gr.Blocks:
    """
    Create the SHEPHERD-Advanced Gradio dashboard.

    Returns:
        gr.Blocks application instance. Mount it with `mount_dashboard`, which
        passes the theme, CSS, head script and switches (`mount_options`).
    """
    with gr.Blocks(
        # The first screen's title; the head script follows the location.
        title=shell.TITLES[shell.CLINICAL],
        # No usage analytics and no version check (owner, 2026-10-12). Left to
        # Gradio's default, building this app started a version check against
        # api.gradio.app and an analytics request through huggingface_hub, and
        # the API builds it at import, so every start of the service tried to
        # reach both. This is the one place the dashboard is built. It switches
        # off only Gradio's own requests, not every Hugging Face request.
        analytics_enabled=False,
        # The layout follows the browser's usable width, not a fixed cap.
        fill_width=True,
        # No ``delete_cache``: Gradio's cache holds no download file, each is
        # served by the dashboard's own route (`src/webui/exports.py`,
        # OPS-C-R4), and lives the download files' own lifetime (B56).
        # Theme and CSS are not set here: Gradio 6 drops them from a mounted
        # Blocks, with only a warning. `mount_dashboard` passes them.
    ) as app:
        registry = HelpRegistry()
        shell.build_shell(app, PAGES, help_registry=registry)
        # Every help text, once, escaped: after every page has registered its own.
        shell.help_texts(registry)

        # Runtime stack, always visible. Two jobs: say which torch/CUDA/PyG
        # combination is actually running, and make a degraded environment
        # impossible to miss. A deployment can lose its GNN without any error
        # appearing here, so absence has to be shown, not merely not-shown.
        shell.plain_html(_runtime_footer(), elem_id="runtime_footer")

    return app


#: The largest file Gradio's upload route accepts, per file (M5-1): a second
#: line of defence only. The dashboard uses no upload control: its files go the
#: other way (exports), and the server takes no file from a browser (the owner's
#: rule of 2026-12-01; its own receiver, ``POST /api/v1/uploads/{kind}``, was
#: retired on 2026-12-02). Gradio still registers its route, and CORS
#: does not stop a cross-origin multipart POST from reaching it (a "simple"
#: request needs no preflight), so the service refuses the route in front of
#: the mount before its body is read (`RefuseUnusedGradioRoutes`). This limit
#: bounds each file only, never how many a request carries (Gradio takes up to
#: 1000) or how many requests come, so it is not what stops such writes; it
#: holds should the route be reached, say on a mount without that guard. A
#: larger file is refused with 413 while it streams.
MAX_UPLOAD_SIZE = "1mb"


def mount_options() -> dict[str, Any]:
    """Everything `gr.mount_gradio_app` is given besides the app, the Blocks and the path.

    The look and the page's scripts: theme, CSS and ``head``
    (`DASHBOARD_HEAD`: every style sheet, and the scripts of the display
    choices' early read, `display.DISPLAY_HEAD`, the shared ⓘ,
    the shell, the touch record, `training_console.TOUCH_HEAD`, Diagnosis'
    inputs generation, `diagnosis_panel.INPUTS_HEAD`, and its card's focus
    keeper, `diagnosis_panel.STOP_FOCUS_HEAD`, and the downloads',
    `exports.DOWNLOAD_HEAD`); there is no ``js``. All of them belong here: Gradio 6 drops them from
    ``gr.Blocks``.

    The switches, each off whatever the environment says, because left to
    Gradio a ``GRADIO_*`` variable can turn it on:

    - ``run_history``: Gradio 6 records each event's inputs and outputs in the
      browser by default and offers to save them to a Hugging Face bucket.
      Diagnosis inputs are a patient's phenotypes; they are not kept in the
      browser nor offered to a cloud store. Off, the run-history page answers
      404 and its other routes are not registered.
    - ``enable_monitoring``: only ``False`` refuses ``/monitoring/summary``
      (left at None, it serves the queue's event analytics).
    - ``mcp_server``: would publish every event handler as an MCP tool.
    - ``ssr_mode``: server-side rendering starts a Node.js server process.
    - ``max_file_size``: `MAX_UPLOAD_SIZE` (below).
    - ``footer_links``: none. Gradio's footer offers its API page, "Built with
      Gradio" and its own "Settings" (a theme switch with a dark mode the
      dashboard's colours do not have, and screen recording), beside the
      dashboard's ⚙ Settings; it also takes height from the one-screen layout.
    - ``show_error``: off (the WebUI skill's §9b, LR2b). Left on (the mount's
      default), Gradio showed an uncaught listener exception's own text, a
      server path included, to the session in a red toast. An unexpected
      exception is the shared guard's (`mount_dashboard`,
      `notify.guard_listeners`): its text goes to the service log, the page
      draws what it knows and a queued event raises an Error toast in the
      page's words.

    And one route of the dashboard's own, ``app_kwargs`` (the mounted app's
    first): ``<mount>/download/<id>``, which serves each download file by an
    opaque id, never by its path (`exports.ROUTES`, OPS-C-R4).

    Two routes Gradio registers with no switch at all are refused in front of
    the mount: ``src/api/middleware/gradio_routes.py``.
    """
    return {
        "theme": _dashboard_theme(),
        "css": DASHBOARD_CSS,
        "head": DASHBOARD_HEAD,
        "run_history": False,
        "enable_monitoring": False,
        "mcp_server": False,
        "ssr_mode": False,
        "max_file_size": MAX_UPLOAD_SIZE,
        "footer_links": [],
        "show_error": False,
        "app_kwargs": {"routes": list(exports.ROUTES)},
    }


def mount_dashboard(app: FastAPI, path: str = "/ui") -> gr.Blocks:
    """Build the dashboard and mount it on ``app`` at ``path``; return the Blocks.

    Every listener is guarded before the mount (`notify.guard_listeners`, the WebUI
    skill's §9b): an unexpected exception goes to the service log with its traceback, never
    its text to the page, and the event answers with what the page knows (its own line, where
    it has one, and an Error toast from a queued event). With ``show_error`` off
    (`mount_options`), Gradio shows no exception text of its own either."""
    blocks = create_gradio_app()
    notify.guard_listeners(blocks)
    gr.mount_gradio_app(app, blocks, path=path, **mount_options())
    return blocks


__all__ = ["DASHBOARD_CSS", "DASHBOARD_HEAD", "MAX_UPLOAD_SIZE", "PAGES", "PAGE_CSS",
           "create_gradio_app", "dashboard_head", "mount_dashboard", "mount_options"]
