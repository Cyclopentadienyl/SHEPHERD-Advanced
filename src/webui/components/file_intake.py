"""
"This computer": the one control that sends a file from the browser to this server.
===================================================================================
The Datasets round (`docs/working/datasets-pipeline/INTERFACE_SPEC.md` §2.3, §4.4).
Every page that takes a file from the reader's computer builds this control
(`create_file_intake`): Datasets › Evaluation data for a case file, and
Datasets › Sources' Add a file for a source role's file. There is no other
browser path: Gradio's own upload route stays refused in front of the dashboard
(`src.api.middleware.gradio_routes`), and the file goes to the one receiver,
``POST /api/v1/uploads/{kind}`` (`src.api.routes.uploads`,
`src.api.services.uploads`).

**What the reader sees**:

- **Choose a file…** (a ``gr.Button``, so it is drawn and gated as every button
  is, `chips.gated`); beside it only why the page dims it (``why``: D8's phrase,
  R-WHY's place beside a dimmed control); under it, on its edge, how large a file
  of this kind may be ("Up to 64 MB.", from `uploads.UPLOAD_LIMITS` in the page's
  size words, `renderers.size_words`), with what follows ("Checked as MONDO
  before it is kept.") when the page gives it;
- while it is sent, under the limit: the spinner and "Sending cases.json"; the
  bar with its figures ("0.4 of 1.2 MB"); "Keep this page open until the file is
  sent."; and **Cancel sending**, drawn as every secondary button is. A refresh
  or a closed page ends the transfer, and the receiver keeps nothing of it.
  Choose a file… is dimmed meanwhile, and the sending line is drawn as the shared
  reason line (``shep-reason``: the dimmed button's reason, under it, as R-WHY
  draws a reason longer than a phrase; Sources' G4 walk, 2026-11-29). **Nothing
  but a short reason stands beside the button** (the fix stage's D1, D8 and D9,
  2026-11-29: the limit and the sending block stood in a column beside it, 146 px
  in from the panel's edge, with Cancel sending in a third button style; the CP0
  mockup S9 stacks them under it);
- once sent, "● cases.json sent, 1.2 MB." (drawn by the page from the
  receiver's record, `view_html`); refused, the receiver's own words, led by
  ✕. A file over the limit is refused here, before a byte is sent, in the
  same words as the limit. **The file the form holds stays said** while
  another is sent, and when that one is refused, fails or is cancelled: the
  form goes on using it (the phase B review's B-R2, 2026-11-29).

**Drawn once, then updated** (B-R1, 2026-11-29): a send's line is built when it
starts, and each progress event changes only the bar's width, its value and
its figures, so **Cancel sending** stays the node under the pointer or the
focus. The control's live region (``role=status``) says "Sending <name>" once
and the send's outcome; the figures, which change many times a second, are
the bar's (its ``aria-valuetext``), outside it.

**How the answer reaches the page**: the control's script posts the file's
bytes (an ``XMLHttpRequest``, for its progress) and hands the receiver's answer
to the page as the control's click (``trigger('click', {sent: …})``, the app's
one way from a page's script to its handler). The page's handler asks D8 again
on its own request, then takes the answer by the one step both pages share
(`take_sent`): only the upload id (`sent_id`), asked of the receiver for that
id (`uploads.resolve_upload`), so the name, size and digest it shows are the
server's, never the browser's. **A held file's life** is that step's too: a
file the receiver takes for the page replaces the one it held, which is
removed (`discard`); a refused answer leaves the page holding none.

Everything the script draws is built with ``createElement`` and
``textContent``; a file's name is never parsed as HTML.

Module: src/webui/components/file_intake.py
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Mapping, NamedTuple, Optional

import gradio as gr

from src.api.services import uploads
from src.api.services.uploads import UPLOAD_KINDS, UPLOAD_LIMITS
from src.webui.components import renderers as r
from src.webui.shell import plain_html

#: The button's words (§4.4).
CHOOSE = "Choose a file…"
#: What sending asks of the reader (§2.3: a refresh ends the transfer).
KEEP_OPEN = "Keep this page open until the file is sent."
#: The receiver, relative to the dashboard's mount: the page's ``<base href="./">``
#: is the mount (``/ui/``, `src.api.main.DASHBOARD_PATH`), one path segment under
#: the service's root, where the API is (``/api/v1``), behind a proxy prefix too.
ROUTE = "../api/v1/uploads/"
#: An upload id as the receiver gives it.
_UPLOAD_ID = re.compile(r"up-[0-9a-f]{32}")


class FileIntake(NamedTuple):
    """The control as a page wires it: its row (the page shows or hides it
    whole), its **Choose a file…** button (the page gates it), its view
    (``gr.HTML``: the file input, the limit, the sending line; its ``click``
    carries the receiver's answer, `sent_id`) and ``why`` (``gr.HTML``, beside
    the button: the page's phrase for why it dims the button, D8's "Operator
    controls only"; empty, it takes no room)."""

    row: Any
    choose: Any
    view: Any
    why: Any


def limit_words(kind: str, then: Optional[str] = None) -> str:
    """How large a file of `kind` may be, said before one is chosen ("Up to 64
    MB."), and what follows when the page says it ("Checked as MONDO before it
    is kept.")."""
    words = f"Up to {r.size_words(UPLOAD_LIMITS[kind])}."
    return f"{words} {then}" if then else words


def view_html(kind: str, *, sent: Optional[Mapping[str, Any]] = None,
              refused: Optional[str] = None, then: Optional[str] = None,
              choose: Optional[str] = None) -> str:
    """**The control's view for `kind`** (one of `UPLOAD_KINDS`): its file input,
    the limit beside the button (`limit_words`) and, for a file the receiver
    holds for this page (`sent`: its ``name`` and ``size_bytes``, as the server
    resolved them), "● <name> sent, <size>." (``shep-intake-held``, which the
    script keeps); and, for one its handler refused (`refused`, in the
    receiver's or D8's words), "✕ <words>" under it. The sending line is the
    script's (``shep-intake-sending``). `choose`: the elem_id of its **Choose a
    file…**, which the script dims while a file is sent."""
    if kind not in UPLOAD_KINDS:
        raise ValueError(f"{kind!r} is not a kind of file the receiver takes")
    limit = UPLOAD_LIMITS[kind]
    line = ""
    if sent:
        size = r.size_words(sent.get("size_bytes"))
        line = ('<p class="shep-intake-held">'
                + r.status_mark("ok", f"{sent.get('name')} sent" + (f", {size}." if size else "."))
                + "</p>")
    if refused:
        line += r.marked_line("error", refused)
    chooser = f' data-choose="{r.e(choose)}"' if choose else ""
    return (f'<div class="shep-intake" data-kind="{r.e(kind)}" data-url="{r.e(ROUTE + kind)}" '
            f'data-limit="{limit}" data-limit-words="{r.e(r.size_words(limit))}"{chooser}>'
            '<input type="file" class="shep-intake-input" tabindex="-1" aria-hidden="true" hidden>'
            f'<span class="shep-note shep-intake-limit">{r.e(limit_words(kind, then))}</span>'
            f'<div class="shep-intake-state" role="status" aria-live="polite">{line}</div>'
            '<div class="shep-intake-sending"></div></div>')


def sent_id(evt: Any) -> Optional[str]:
    """The upload id the control's click carries (the receiver's answer, as the
    page's script handed it over), or None for any other click or a value of
    another shape. Only the id is taken: the handler resolves it."""
    data = getattr(evt, "_data", None)
    sent = data.get("sent") if isinstance(data, Mapping) else None
    upload_id = sent.get("upload_id") if isinstance(sent, Mapping) else None
    return upload_id if isinstance(upload_id, str) and _UPLOAD_ID.fullmatch(upload_id) else None


class Taken(NamedTuple):
    """What the control's answer leaves the page holding (`take_sent`): the file
    the receiver holds for it (``held``: its ``upload_id``, ``name`` and
    ``size_bytes``, the server's), or None; and the receiver's refusal of the
    answer (``refused``, its own words), or None."""

    held: Optional[Dict[str, Any]]
    refused: Optional[str]


def discard(kind: str, held: Any) -> None:
    """**A file the page held for `kind`, removed by its receiver**
    (`uploads.discard_upload`): replaced by another, taken back, or its form
    closed. Only an operator's act calls it (the caller asked D8); a held value
    of another shape, or none, removes nothing."""
    upload_id = held.get("upload_id") if isinstance(held, Mapping) else None
    if upload_id:
        uploads.discard_upload(kind, upload_id)


def take_sent(kind: str, held: Any, evt: Any) -> Optional[Taken]:
    """**The control's answer taken by its page** (the step Evaluation data's case
    file and Sources' Add a file share), after the page's handler asked D8 on
    its own request: the upload id the click carries (`sent_id`; None for any
    other click: no answer, nothing changes), resolved by the receiver as a file
    of `kind` in the folder that kind is received into now
    (`uploads.resolve_upload`), so the name and size the page shows are the
    server's. It takes the place of the file the page held (`held`), which is
    removed when it is another (`discard`). Refused (an id of another kind, one
    the receiver does not know, a folder changed since it was sent), the
    receiver's words, and the page holds no sent file: the one it held is
    removed too. A send the browser refused, ended or cancelled never reaches
    this step, and the held file stays (the phase B review's B-R2)."""
    upload_id = sent_id(evt)
    if upload_id is None:
        return None
    previous = held.get("upload_id") if isinstance(held, Mapping) else None
    try:
        staged = uploads.resolve_upload(kind, upload_id)
    except uploads.UploadRefused as exc:
        discard(kind, held)
        return Taken(None, exc.words)
    if previous and previous != staged.upload_id:
        discard(kind, held)
    return Taken({"upload_id": staged.upload_id, "name": staged.name,
                  "size_bytes": staged.size_bytes}, None)


#: The control's script (its view's ``js_on_load``): the chosen file checked
#: against the limit, posted with its progress drawn (built once, then updated in
#: place), Cancel sending, and the answer handed to the page (module docstring).
#: Sizes in the page's words (`renderers.size_words`' rule, on whole numbers, so the same figures:
#: `test_evaluation_import.py::test_the_controls_size_words_are_the_pages`).
_VIEW_JS = r"""
(function () {
  var xhr = null, line = null;
  function words(n) {
    var units = [['GB', 1e9], ['MB', 1e6], ['kB', 1e3]];
    for (var i = 0; i < units.length; i++) {
      var s = units[i][1];
      if (n >= s) {
        if (n < 100 * s) {
          var tenths = Math.floor((n * 10 + s / 2) / s), tenth = tenths % 10;
          return Math.floor(tenths / 10) + (tenth ? '.' + tenth : '') + ' ' + units[i][0];
        }
        return Math.floor((n + s / 2) / s) + ' ' + units[i][0];
      }
    }
    return n + (n === 1 ? ' byte' : ' bytes');
  }
  function box() { return element.querySelector('.shep-intake'); }
  function part(cls) { var b = box(); return b ? b.querySelector('.' + cls) : null; }
  function chooser() {
    var b = box(), id = b && b.getAttribute('data-choose');
    var host = id ? document.getElementById(id) : null;
    return host ? (host.tagName === 'BUTTON' ? host : host.querySelector('button')) : null;
  }
  function node(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) { n.className = cls; }
    if (text !== undefined) { n.textContent = text; }
    return n;
  }
  function mark(kind, text) {
    var shapes = {ok: '●', error: '✕', neutral: '○'};
    var tokens = {ok: 'ok', error: 'error', neutral: 'neutral', running: 'info'};
    var span = node('span', 'shep-st shep-st-' + tokens[kind]);
    if (kind === 'running') {
      var spin = node('span', 'shep-spinner'); spin.setAttribute('aria-hidden', 'true'); span.appendChild(spin);
    } else {
      var shape = node('span', 'shep-st-shape', shapes[kind]); shape.setAttribute('aria-hidden', 'true');
      span.appendChild(shape); span.appendChild(node('span', 'shep-st-sp', ' '));
    }
    span.appendChild(node('span', 'shep-st-w', text));
    return span;
  }
  function empty(n) { while (n.firstChild) { n.removeChild(n.firstChild); } }
  // A line the control says (`say`), a shared reason line (`shep-reason`): while a file is sent
  // it is why Choose a file… is dimmed, beside it (R-WHY), as a refusal under it is the page's.
  function lead(kind, text) { var p = node('p', 'shep-intake-lead shep-reason'); p.appendChild(mark(kind, text)); return p; }
  // What the control says now, in its live region, under the file the form holds (the
  // server's line, which stays: a send that fails leaves that file the form's).
  function say(p) {
    var state = part('shep-intake-state'); if (!state) { return; }
    Array.prototype.slice.call(state.children).forEach(function (c) {
      if (!c.classList.contains('shep-intake-held')) { state.removeChild(c); }
    });
    state.appendChild(p);
  }
  function busy(on) {
    var b = box(), c = chooser();
    if (b) { b.toggleAttribute('data-sending', on); }
    if (!c) { return; }
    if (on) { c.setAttribute('data-shep-was', c.disabled ? '1' : ''); c.disabled = true; }
    else if (c.hasAttribute('data-shep-was')) {
      c.disabled = c.getAttribute('data-shep-was') === '1'; c.removeAttribute('data-shep-was');
    }
  }
  // A send's line: "Sending <name>" said once in the live region; the bar with its figures,
  // the note and Cancel sending outside it, built when the send starts (or when the page
  // drew the view afresh) and then only updated, so Cancel sending stays the node the
  // pointer or the focus is on.
  function sending(name, done, total) {
    if (!line || !line.bar.isConnected) {
      var block = part('shep-intake-sending'); if (!block) { return; }
      say(lead('running', 'Sending ' + name));
      var meter = node('p', 'shep-intake-meter'), bar = node('span', 'shep-intake-bar'), fill = node('i');
      bar.setAttribute('role', 'progressbar'); bar.setAttribute('aria-label', 'Sent');
      bar.setAttribute('aria-valuemin', '0'); bar.setAttribute('aria-valuemax', '100');
      bar.appendChild(fill); meter.appendChild(bar);
      // The bar's own value says the figures to a screen reader.
      var figures = node('span', 'shep-intake-figures'); figures.setAttribute('aria-hidden', 'true');
      meter.appendChild(figures);
      var row = node('p', 'shep-intake-act'), cancel = node('button', 'shep-btn', 'Cancel sending');
      cancel.type = 'button'; cancel.setAttribute('data-act', 'cancel'); row.appendChild(cancel);
      empty(block);
      [meter, node('p', 'shep-note', @KEEP_OPEN@), row].forEach(function (p) { block.appendChild(p); });
      line = {bar: bar, fill: fill, figures: figures};
    }
    var pct = total ? Math.min(100, Math.round(done * 100 / total)) : 0;
    var amount = words(done) + ' of ' + words(total);
    line.bar.setAttribute('aria-valuenow', String(pct)); line.bar.setAttribute('aria-valuetext', amount);
    line.fill.style.width = pct + '%'; line.figures.textContent = amount;
  }
  // A send's end, or a file refused before it is sent: its line goes, the outcome is said,
  // and the focus its Cancel sending held goes to Choose a file… (enabled again by then).
  function said(kind, text) {
    var block = part('shep-intake-sending'), focused = !!block && block.contains(document.activeElement);
    line = null;
    if (block) { empty(block); }
    say(lead(kind, text));
    var c = chooser();
    if (focused && c && !c.disabled) { c.focus(); }
  }
  function send(file) {
    var b = box(); if (!b || !file) { return; }
    var limit = Number(b.getAttribute('data-limit'));
    if (file.size > limit) {
      said('error', file.name + ' is ' + words(file.size) + ', over the ' + b.getAttribute('data-limit-words') +
           ' a file of this kind may be. Nothing was sent.');
      return;
    }
    if (file.size === 0) { said('error', file.name + ' is empty. Nothing was sent.'); return; }
    var url = new URL(b.getAttribute('data-url'), document.baseURI);
    url.searchParams.set('name', file.name);
    xhr = new XMLHttpRequest();
    xhr.open('POST', url.toString());
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.upload.onprogress = function (e) { sending(file.name, e.loaded, file.size); };
    xhr.onload = function () {
      var answer = null;
      try { answer = JSON.parse(xhr.responseText); } catch (err) { answer = null; }
      xhr = null; busy(false);
      if (this.status === 201 && answer && answer.upload_id) {
        said('ok', file.name + ' sent, checking it…');
        trigger('click', {sent: {upload_id: answer.upload_id}});
      } else {
        said('error', (answer && typeof answer.error === 'string') ? answer.error :
             'The server refused the file (' + this.status + '). Nothing was kept.');
      }
    };
    xhr.onerror = function () {
      xhr = null; busy(false);
      said('error', 'The connection to the server ended while ' + file.name + ' was sent. Nothing was kept.');
    };
    xhr.onabort = function () {
      xhr = null; busy(false); said('neutral', 'Sending ' + file.name + ' was cancelled. Nothing was kept.');
    };
    busy(true); sending(file.name, 0, file.size);
    xhr.send(file);
  }
  element.addEventListener('change', function (e) {
    var input = e.target;
    if (input && input.classList && input.classList.contains('shep-intake-input')) {
      var file = input.files && input.files[0];
      input.value = '';
      send(file);
    }
  });
  element.addEventListener('click', function (e) {
    var act = e.target.closest ? e.target.closest('[data-act="cancel"]') : null;
    if (act && xhr) { xhr.abort(); }
  });
})();
""".replace("@KEEP_OPEN@", json.dumps(KEEP_OPEN))


def choose_js(view_id: str) -> str:
    """**Choose a file…**'s script: the view's file input opened, in the
    reader's own click (a file chooser opens only so), unless a file is being
    sent."""
    return ("() => { const b = document.querySelector(" + json.dumps(f"#{view_id} .shep-intake")
            + "); const i = b && !b.hasAttribute('data-sending') && "
            "b.querySelector('.shep-intake-input'); if (i) { i.click(); } }")


def create_file_intake(kind: str, *, elem_id: str, then: Optional[str] = None,
                       visible: bool = True) -> FileIntake:
    """Build the control for `kind` in the current layout: **Choose a file…**
    (``<elem_id>-choose``) with its reason's place beside it (``<elem_id>-why``),
    and its view (`elem_id`) on the line under them, with the button opening the
    view's file input. The page wires the view's ``click`` (`sent_id`) and gates
    the button (`chips.gated`), its phrase in ``why``."""
    with gr.Row(elem_classes=["shep-intake-row"], visible=visible) as row:
        choose = gr.Button(CHOOSE, variant="secondary", scale=0, elem_id=f"{elem_id}-choose")
        why = plain_html("", elem_id=f"{elem_id}-why", elem_classes=["shep-intake-why"])
        view = plain_html(view_html(kind, then=then, choose=f"{elem_id}-choose"), elem_id=elem_id,
                          js_on_load=_VIEW_JS, elem_classes=["shep-intake-view"])
    choose.click(None, js=choose_js(elem_id))
    return FileIntake(row=row, choose=choose, view=view, why=why)


#: The control's style sheet (the Datasets page's, where both uses are: Evaluation
#: data's case file and Sources' Add a file).
CSS = """
/* Choose a file… and only its reason's phrase on one line; the view (the limit, the file held,
   a send) on the line under them, from the button's edge (the CP0 mockup S9; R-WHY). */
.shep-intake-row { align-items: center !important; gap: var(--shep-space-2) var(--shep-space-3) !important; flex-wrap: wrap !important; }
.shep-intake-row > .shep-intake-why { flex: 0 1 auto !important; width: auto !important; min-width: 0 !important; }
.shep-intake-row > .shep-intake-why:has(> .html-container > div:empty) { display: none !important; }
.gradio-container .shep-intake-why .shep-reason { margin: 0; }
.shep-intake-row > .shep-intake-view { flex: 1 1 100% !important; min-width: 0 !important; }
.shep-intake { display: flex; flex-direction: column; gap: var(--shep-space-1); }
.shep-intake-state:empty, .shep-intake-sending:empty { display: none; }
.shep-intake-state, .shep-intake-sending { display: flex; flex-direction: column; gap: var(--shep-space-1); max-width: var(--shep-measure); }
.gradio-container .shep-intake-state p, .gradio-container .shep-intake-sending p { margin: 0; }
.shep-intake-meter { display: flex; align-items: center; gap: var(--shep-space-2); }
.shep-intake-bar { display: block; flex: 0 1 16rem; min-width: 4rem; height: 8px; border-radius: 4px; background: var(--shep-grey-200); overflow: hidden; }
.shep-intake-figures { white-space: nowrap; font-variant-numeric: tabular-nums; }
.shep-intake-bar > i { display: block; height: 100%; background: var(--shep-accent); }
/* Cancel sending, built by the script, drawn as Gradio draws a secondary button (Choose a file…,
   Cancel download): one kind of control, one look, its line Gradio's (`--line-md`), not its
   paragraph's (a 21 px line drew it 1.5 px shorter than Choose a file…). */
.shep-intake-act { margin-top: var(--shep-space-1); }
.gradio-container .shep-intake button.shep-btn {
  height: auto; line-height: var(--line-md); border: var(--button-border-width) solid var(--button-secondary-border-color);
  border-radius: var(--button-large-radius); padding: var(--button-large-padding);
  font-weight: var(--button-large-text-weight); font-size: var(--button-large-text-size);
  background: var(--button-secondary-background-fill); color: var(--button-secondary-text-color);
  box-shadow: var(--button-secondary-shadow);
}
.gradio-container .shep-intake button.shep-btn:hover {
  background: var(--button-secondary-background-fill-hover); color: var(--button-secondary-text-color-hover);
  border-color: var(--button-secondary-border-color-hover); box-shadow: var(--button-secondary-shadow-hover);
}
.gradio-container .shep-intake button.shep-btn:focus-visible { outline: 2px solid var(--shep-accent); outline-offset: 2px; }
"""


__all__ = ["CSS", "FileIntake", "Taken", "create_file_intake", "discard", "sent_id", "take_sent",
           "view_html"]
