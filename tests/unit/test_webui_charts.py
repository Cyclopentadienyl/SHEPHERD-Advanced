"""
The dashboard's one chart component (M5-2, UI-C).
=================================================
`src/webui/components/charts.py` and `src/webui/static/js/shep_charts.js`.
What these pin (the browser behaviour itself is checked with Playwright, in
the package's scratch browser checks):

- **the vendored library**: uPlot 1.6.32's files byte-identical to the npm
  tarball (their SHA-256), its licence, a README naming the version, the
  tarball's integrity and each file's digest, and every asset the component
  loads served by the parent app's ``/static`` (200);
- **one component, one way to load it**: a ``gr.HTML`` with a static template
  (never ``${value}``), no prose CSS, no padding or container, the value a
  tiny token, the data from its server functions; the scripts in its own
  ``head=`` (the locale guard, uPlot, the module, in that order) and never in
  the mount's;
- **the data**: values rounded to 6 significant digits, gaps for anything not
  finite, a chart's scale "linear" or "log" only;
- **the module's lifecycle and the two 1.6.32 workarounds** (static, and in
  Node where it is installed: the log ticks for a minimum that is not a power
  of ten, the locale guard for ``en-US@posix``);
- **replies and the pending cue** (in Node, the real module mounted with
  Gradio 6.30's props, watch and server-function semantics emulated,
  `tests/fixtures/chart_host.cjs`, and the installed Gradio is that 6.30.0):
  a reply is drawn only for what the token asks now (the reviewer's P2-5: a
  selection cleared or changed, back to the run drawn included) and, of two
  calls for the same token, only the newer answer is drawn, a failed
  call is retried and said, never "no longer listed", and the figure is busy
  only while another run loads.

Module: tests/unit/test_webui_charts.py
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")

from src.webui.components import charts  # noqa: E402

STATIC = charts.STATIC_DIR
MODULE_JS = (STATIC / charts.MODULE).read_text(encoding="utf-8")


# --------------------------------------------------------------------------- the vendored library
def test_the_vendored_files_are_the_tarballs_byte_for_byte():
    assert charts.UPLOT_VERSION == "1.6.32"
    for relative, digest in charts.VENDORED.items():
        assert hashlib.sha256((STATIC / relative).read_bytes()).hexdigest() == digest, relative
    assert set(p.name for p in (STATIC / charts.UPLOT_DIR).iterdir()) == {
        "uPlot.iife.min.js", "uPlot.min.css", "LICENSE", "README.txt"}


def test_the_vendored_readme_names_the_version_the_integrity_and_each_digest():
    readme = (STATIC / charts.UPLOT_DIR / "README.txt").read_text(encoding="utf-8")
    assert "1.6.32" in readme and "MIT" in readme
    assert ("sha512-KIMVnG68zvu5XXUbC4LQEPnhwOxBuLyW1AHtpm6IKTXImkbLgkMy+jabjLgSLMasNuGGzQm"
            "/ep3tOkyTxpiQIw==") in readme
    assert "c800a63b432bad692d6d746f44f0882aa73a49ae" in readme
    for digest in charts.VENDORED.values():
        assert digest in readme
    licence = (STATIC / charts.UPLOT_DIR / "LICENSE").read_text(encoding="utf-8")
    assert licence.startswith("The MIT License (MIT)") and "Leon Sorokin" in licence


def _static_client():
    """The parent app's /static, as `src/api/main.py` mounts it."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from starlette.staticfiles import StaticFiles

    import src.api.main as main

    assert Path(main._static_dir).resolve() == STATIC.resolve()
    app = FastAPI()
    app.mount("/static", StaticFiles(directory=str(main._static_dir)), name="static")
    return TestClient(app)


def test_every_asset_the_component_loads_is_served():
    client = _static_client()
    urls = re.findall(r'(?:src|href)="(/static/[^"]+)"', charts.CHART_HEAD)
    assert len(urls) == 4
    for url in urls:
        response = client.get(url)
        assert response.status_code == 200, url
    for relative in charts.VENDORED:
        assert client.get(f"/static/{relative}").status_code == 200, relative


def test_the_head_loads_the_guard_then_uplot_then_the_module_and_versions_our_scripts():
    head = charts.CHART_HEAD
    guard = head.index(charts.LOCALE_GUARD)
    library = head.index("uPlot.iife.min.js")
    module = head.index(charts.MODULE)
    assert guard < library < module
    for relative in (charts.LOCALE_GUARD, charts.MODULE):
        digest = hashlib.sha256((STATIC / relative).read_bytes()).hexdigest()[:12]
        assert f"/static/{relative}?v={digest}" in head
    assert "cdn" not in head.lower() and "http" not in head


def test_the_scripts_are_never_in_the_mounts_head():
    """Gradio's dedupe skips, and does not await, a script already in the
    document: one in the mount's ``head=`` would race the component."""
    from src.webui.app import mount_options

    head = mount_options()["head"]
    for name in ("uPlot.iife.min.js", "shep_charts.js", "shep_charts_locale.js"):
        assert name not in head


# --------------------------------------------------------------------------- the component
def _figure():
    def series_fn(token):
        return token

    def csv_fn(token):
        return {"csv": ""}

    with gr.Blocks():
        figure = charts.chart_figure(key="k", elem_id="fig", series_fn=series_fn, csv_fn=csv_fn,
                                     help_key="training-charts")
    return figure


def test_the_figure_is_one_html_with_a_static_template_and_a_token_value():
    figure = _figure()
    assert isinstance(figure, gr.HTML)
    assert figure.apply_default_css is False and figure.padding is False
    assert figure.container is False
    assert "${" not in figure.html_template
    assert figure.value == {"run": None, "rev": 0}
    assert figure.head == charts.CHART_HEAD
    assert 'data-series-fn="series_fn"' in figure.html_template
    assert 'data-csv-fn="csv_fn"' in figure.html_template
    assert "window.ShepCharts.mount(element, props, watch, server, 'k')" in figure.js_on_load
    # The data comes through the component's server functions.
    assert getattr(figure, "series_fn")._is_server_fn is True
    assert getattr(figure, "csv_fn")._is_server_fn is True


def test_the_toolbar_offers_reset_export_zoom_and_the_gestures():
    template = _figure().html_template
    for act in ("reset", "csv", "zoom-in", "zoom-out", "follow"):
        assert f'data-chart-act="{act}"' in template
    # The gestures are the ⓘ's lead line, not text kept on the toolbar (the GB10
    # WebUI recheck: one line less over the plots); the ⓘ sits with the tools.
    assert charts.GESTURES not in template and "shep-charts-hint" not in template
    assert template.index('<span class="shep-charts-tools">') < template.index("shep-help-text-training-charts")
    assert "shep-charts-narrow" not in template and not hasattr(charts, "NARROW_NOTE")
    assert 'aria-describedby="shep-help-text-training-charts"' in template


def test_the_toolbar_says_when_newer_epochs_could_not_be_loaded_and_the_axis_once():
    """B41: a drawn run whose newer epochs fail RETRY_MAX times stayed at its
    older epochs with no word; the toolbar's note says so over the curves,
    as the shared amber ▲ with its words, hidden until the module shows it
    (the host's scenario `gave_up_on_new_epochs_says_so_over_the_curves`).
    R-54: the shared epoch axis is labelled once, under the grid, from the
    payload (each bottom chart said it)."""
    template = _figure().html_template
    note = template.split('<span class="shep-charts-stale" role="status" hidden>', 1)[1]
    assert note.startswith(charts.status_mark("warn", charts.STALE))
    assert template.index("shep-charts-stale") < template.index('<span class="shep-charts-tools">')
    assert charts.STALE == "Newer epochs could not be loaded: reload the page to try again."
    assert template.index('<div class="shep-charts-grid"></div>') < template.index(
        '<div class="shep-charts-xl" hidden></div>')
    assert "xLabel" not in charts.chart_spec("lr", "Learning rate", [1], [("lr", [0.1])])
    assert charts.figure_payload("r", 1, [], x_label="Epoch")["xLabel"] == "Epoch"
    css = charts.CHART_CSS
    assert ".shep-charts-stale[hidden] { display: none; }" in css
    assert ".shep-charts-xl[hidden] { display: none; }" in css
    assert ".shep-charts[aria-busy=\"true\"] .shep-charts-stale" in css
    assert "shep-chart-xl" not in css
    js = (STATIC / charts.MODULE).read_text(encoding="utf-8")
    assert "shep-chart-xl" not in js and "spec.xLabel" not in js


# --------------------------------------------------------------------------- the data
def test_values_are_rounded_and_what_is_not_a_finite_number_is_a_gap():
    assert charts.rounded(0.123456789) == 0.123457
    assert charts.rounded(1234567.89) == 1234570.0
    for gap in (float("nan"), float("inf"), None, True, "1.0"):
        assert charts.rounded(gap) is None
    spec = charts.chart_spec("lr", "Learning rate (log scale)", [1, 2, 3],
                             [("learning rate", [1e-4, 0.0, float("nan")])], y_scale="log")
    assert spec == {"id": "lr", "title": "Learning rate (log scale)", "x": [1.0, 2.0, 3.0],
                    "series": [{"label": "learning rate", "values": [0.0001, 0.0, None]}],
                    "yScale": "log"}
    json.dumps(spec)                 # plain lists, as the server function returns them
    with pytest.raises(ValueError):
        charts.chart_spec("x", "X", [], [], y_scale="symlog")


def test_the_token_and_the_payload():
    assert charts.token("ws/gat/r", 12) == {"run": "ws/gat/r", "rev": 12}
    assert charts.token(None, 0, empty="none") == {"run": None, "rev": 0, "empty": "none"}
    assert charts.token_from([{"run": "a"}]) == {"run": "a"}
    assert charts.token_from({"run": "a"}) == {"run": "a"}
    assert charts.token_from("ws/../x") == {}
    assert charts.figure_payload("r", 3, [], empty="e") == {"run": "r", "rev": 3, "charts": [],
                                                            "empty": "e"}
    assert charts.figure_payload("r", 3, [], x_label="Epoch") == {"run": "r", "rev": 3,
                                                                  "charts": [], "xLabel": "Epoch"}


def test_no_chart_text_is_under_14px():
    """Every chart text takes the type scale's tokens (LR2h: in rem, 14 px and up at the browser's
    default font size); the axes, drawn on the canvas, take the key size from the plot's own box,
    and the room the axes keep for their labels grows with it."""
    sizes = re.findall(r"font-size:\s*([^;]+);", charts.CHART_CSS)
    assert sizes and set(sizes) <= {"var(--shep-key-size)", "var(--shep-body-size)"}
    assert "font-size: var(--shep-key-size)" in re.search(r"\.shep-chart-plot \{[^}]*\}", charts.CHART_CSS).group(0)
    assert "getComputedStyle(st.plot).fontSize" in MODULE_JS
    assert 'font: px + "px " + FACE' in MODULE_JS and "14px" not in MODULE_JS


# --------------------------------------------------------------------------- the module
def test_the_module_cleans_up_after_itself():
    """One AbortController for every listener, all on the component's root;
    one ResizeObserver that destroys on detachment and skips a hidden (0-width)
    report; uPlot.destroy() on teardown; a re-mount destroys the instance it
    replaces; stale replies dropped; the value watched and read once now."""
    js = MODULE_JS
    assert "new AbortController()" in js and "signal: inst.ac.signal" in js
    assert "document.addEventListener" not in js and "window.addEventListener" not in js
    assert "new ResizeObserver" in js and "if (!element.isConnected) { inst.destroy(); return; }" in js
    assert "r.width > 0 && r.height > 0" in js
    assert "if (INST[key]) { INST[key].destroy(); }" in js
    assert "st.u.destroy()" in js and "inst.ac.abort()" in js and "inst.ro.disconnect()" in js
    assert "my !== inst.seq" in js
    assert 'watch("value", function () { refresh(inst); });' in js
    assert js.index('watch("value"') < js.index("    refresh(inst);\n    return inst;")
    assert "st.u.setData(st.data, false)" in js


def test_the_module_works_around_the_two_uplot_1632_defects_and_its_mousedown_leak():
    js = MODULE_JS
    assert "splits: logSplits" in js                                    # #1098
    assert "mousedown: function () { return null; }" in js            # destroy mid-press leak
    assert "mouseup: function () { return null; }" in js
    guard = (STATIC / charts.LOCALE_GUARD).read_text(encoding="utf-8")
    assert "new Intl.NumberFormat(navigator.language)" in guard        # #1053
    assert 'value: "en-US"' in guard


def test_the_module_shares_the_epoch_axis_and_keeps_the_view_per_run():
    js = MODULE_JS
    assert 'sync: { key: "shep-" + inst.key, scales: ["x", "y"]' in js
    assert "setSeries: false" in js
    assert "window.sessionStorage.setItem(storeKey(inst)" in js and "catch (err)" in js
    # a pending view is written for the run it belongs to before another run is shown
    assert "if (inst.saveTimer) { writeView(inst); }            // the run shown until now" in js
    # zoom limits: a minimum span, at most 1000x the data, data decades + 6 on log
    assert "if (axis === \"x\") { return 1; }" in js
    assert "(ex[1] - ex[0]) * 1000" in js and "span + 6" in js


def test_colours_are_assigned_by_label_and_the_second_is_dashed():
    js = MODULE_JS
    assert "function colourSlot(inst, chartId, label)" in js
    assert "if (!(label in m)) { m[label] = Object.keys(m).length; }" in js
    assert re.search(r"var DASHES = \[null, \[", js)


def test_the_chart_series_colours_show_at_three_to_one_on_the_plot():
    """R-33: two of the palette's colours, the orange #eb6834 and the aqua
    #1baf7a, measured 3.2:1 and 2.8:1 on the plot's white; every series
    colour is at least 3:1 now."""
    from tests.unit.test_webui_button_contrast import contrast

    js = MODULE_JS
    palette = re.findall(r"#[0-9a-fA-F]{6}", re.search(r"var PALETTE = \[([^\]]+)\]", js).group(1))
    assert len(palette) == 6 and "#1baf7a" not in palette and "#eb6834" not in palette
    for colour in palette:
        assert contrast(colour, "#ffffff") >= 3.0, colour


NODE = shutil.which("node")


def _node(script: str) -> str:
    result = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_log_ticks_return_for_minimums_that_hang_uplot_1632():
    """1.6.32's logAxisSplits loops forever (or throws) for these minimums
    (upstream #1098); ours returns finite, increasing ticks inside the range."""
    out = _node(
        "const vm=require('vm');const fs=require('fs');"
        "const ctx={window:{},console};vm.createContext(ctx);"
        f"vm.runInContext(fs.readFileSync({json.dumps(str(STATIC / charts.MODULE))},'utf8'),ctx);"
        "const f=ctx.window.ShepCharts.logSplits;const res={};"
        "for (const [lo,hi] of [[9.7e-5,3e-3],[9.99e-5,3e-3],[9.5e-6,3e-3],[0.99e-3,3e-3],"
        "[9.6255e-5,1e-3],[1.2e-7,1.4e-4],[3.1e-5,3.3e-5],[1e-12,1]]) {"
        "  const t=f(null,1,lo,hi);"
        "  res[lo+','+hi]=t.length>=2&&t.length<=40&&t.every((v,i)=>v>=lo&&v<=hi&&(i===0||v>t[i-1]));"
        "}"
        "res.empty=[f(null,1,0,1).length,f(null,1,-1,1).length,f(null,1,1,1).length];"
        "console.log(JSON.stringify(res));")
    res = json.loads(out)
    assert res.pop("empty") == [0, 0, 0]
    assert all(res.values()), res


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_each_legend_key_shows_its_series_own_dash_pattern():
    """Hits@1…@20 overlap (BACKLOG 27, the 2026-10-25 review): one "dashed"
    look for every dashed series told them apart by colour alone. Each key and
    each tooltip row draws its slot's own pattern, the one its line uses."""
    out = _node(
        "const vm=require('vm');const fs=require('fs');"
        "const ctx={window:{},console,JSON,Array,Object,String};vm.createContext(ctx);"
        f"vm.runInContext(fs.readFileSync({json.dumps(str(STATIC / charts.MODULE))},'utf8'),ctx);"
        "const K=ctx.window.ShepCharts._keys;"
        "const labels=['Hits@1','Hits@3','Hits@5','Hits@10','Hits@20'];"
        "const inst={key:'k-'+Date.now()};"
        "const html=K.html(inst,{id:'hits',series:labels.map(l=>({label:l}))});"
        "console.log(JSON.stringify({html,dashes:K.dashes,"
        "  evil:K.html(inst,{id:'x',series:[{label:'<img src=x onerror=1>'},{label:'b'}]})}));")
    res = json.loads(out)
    keys = res["html"].split('<button type="button" class="shep-chart-key"')[1:]
    assert len(keys) == 5
    patterns = []
    for slot, key in enumerate(keys):
        found = re.search(r'stroke-dasharray="([^"]+)"', key)
        dash = res["dashes"][slot]
        assert (found and found.group(1)) == (" ".join(map(str, dash)) if dash else None), key
        patterns.append(found and found.group(1))
    assert len(set(patterns)) == 5 and 'aria-hidden="true"' in keys[0]
    # Escaped (two series: a chart of one draws no key, R-54).
    assert "<img" not in res["evil"] and "&lt;img" in res["evil"]


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_the_locale_guard_lets_a_posix_locale_load_uplot():
    out = _node(
        "const vm=require('vm');const fs=require('fs');"
        "const nav={language:'en-US@posix'};"
        "const ctx={navigator:nav,Intl,Object,console};vm.createContext(ctx);"
        "let before='ok';try{new Intl.NumberFormat(nav.language)}catch(e){before='throws'}"
        f"vm.runInContext(fs.readFileSync({json.dumps(str(STATIC / charts.LOCALE_GUARD))},'utf8'),ctx);"
        "let after='ok';try{new Intl.NumberFormat(ctx.navigator.language)}catch(e){after='throws'}"
        "console.log(JSON.stringify([before, after, ctx.navigator.language]));")
    before, after, language = json.loads(out)
    assert after == "ok" and language in ("en-US", "en-US@posix")
    if before == "throws":
        assert language == "en-US"


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_each_run_keeps_its_own_view_in_the_tab():
    """Going back to a run shown earlier in the tab brings its view back (the
    last 20 runs are kept); a run never shown has none, so it fits its data;
    unreadable or blocked storage never throws."""
    out = _node(
        "const vm=require('vm');const fs=require('fs');"
        "const m=new Map();const store={getItem:k=>m.has(k)?m.get(k):null,setItem:(k,v)=>m.set(k,String(v))};"
        "const ctx={window:{sessionStorage:store},console,JSON,Array,Object,setTimeout,clearTimeout};vm.createContext(ctx);"
        f"vm.runInContext(fs.readFileSync({json.dumps(str(STATIC / charts.MODULE))},'utf8'),ctx);"
        "const V=ctx.window.ShepCharts._views;"
        "const inst=(run,x)=>({key:'training',run,xManual:!!x,x,frozenLast:null,charts:{},order:[]});"
        "V.write(inst('ws/gat/a',[3,9]));V.write(inst('ws/gat/b',null));"
        "const res={a:V.load(inst('ws/gat/a'),'ws/gat/a'),b:V.load(inst('ws/gat/b'),'ws/gat/b'),"
        "           never:V.load(inst('x'),'ws/gat/never')};"
        "for(let i=0;i<20;i++){V.write(inst('ws/gat/r'+i,[i,i+5]));}"
        "res.aAfter20=V.load(inst('x'),'ws/gat/a');res.r19=V.load(inst('x'),'ws/gat/r19');"
        "m.set('shep-charts-view-v2:training','{not json');res.corrupt=V.load(inst('x'),'ws/gat/r19');"
        "store.setItem=()=>{throw new Error('blocked')};store.getItem=()=>{throw new Error('blocked')};"
        "let threw=false;try{V.write(inst('ws/gat/c',[1,2]));res.blocked=V.load(inst('x'),'ws/gat/c');}catch(e){threw=true}"
        "res.threw=threw;console.log(JSON.stringify(res));")
    res = json.loads(out)
    assert res["a"]["x"] == [3, 9] and res["b"]["x"] is None and res["never"] is None
    assert res["aAfter20"] is None and res["r19"]["x"] == [19, 24]
    assert res["corrupt"] is None and res["blocked"] is None and res["threw"] is False


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_a_run_shown_next_fits_every_chart_unless_it_has_its_own_view():
    """A value-axis zoom on run A is never applied to run B (same chart ids):
    entering B clears every chart's value view and the epoch view; going back
    to A brings A's stored views back."""
    out = _node(
        "const vm=require('vm');const fs=require('fs');"
        "const m=new Map();const store={getItem:k=>m.has(k)?m.get(k):null,setItem:(k,v)=>m.set(k,String(v))};"
        "const ctx={window:{sessionStorage:store},console,JSON,Array,Object,setTimeout,clearTimeout};vm.createContext(ctx);"
        f"vm.runInContext(fs.readFileSync({json.dumps(str(STATIC / charts.MODULE))},'utf8'),ctx);"
        "const V=ctx.window.ShepCharts._views;"
        "const st=(id)=>({id,yManual:true,y:[0.6,1.2],data:[[]]});"
        "const inst={key:'training',run:'ws/gat/a',xManual:true,x:[3,9],frozenLast:9,"
        "            charts:{loss:st('loss'),lr:st('lr')},order:['loss','lr'],saveTimer:null};"
        "V.write(inst);"
        "V.enter(inst,'ws/gat/b');"
        "const b={run:inst.run,x:inst.x,xManual:inst.xManual,pending:inst.pendingYs,"
        "         loss:[inst.charts.loss.yManual,inst.charts.loss.y],lr:[inst.charts.lr.yManual,inst.charts.lr.y]};"
        "V.enter(inst,'ws/gat/a');"
        "const a={x:inst.x,xManual:inst.xManual,pending:inst.pendingYs};"
        "clearTimeout(inst.saveTimer);"
        "console.log(JSON.stringify({b,a}));")
    res = json.loads(out)
    assert res["b"] == {"run": "ws/gat/b", "x": None, "xManual": False, "pending": {},
                        "loss": [False, None], "lr": [False, None]}
    assert res["a"] == {"x": [3, 9], "xManual": True,
                        "pending": {"loss": [0.6, 1.2], "lr": [0.6, 1.2]}}


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_no_epoch_view_starts_below_epoch_0():
    """The GB10 acceptance saw the epoch axis go below 0. A zoom out or a pan
    left at the start, the auto range of a run with one epoch, and a view kept
    from before this rule (stored negative) all start at 0 with their width
    kept; a value axis is never bounded by it. (Follow, the keys and a drag
    set the view through the same `normX`; the browser check covers them.)"""
    out = _node(
        "const vm=require('vm');const fs=require('fs');"
        "const ctx={window:{},console,JSON,Array,Object,Math};vm.createContext(ctx);"
        f"vm.runInContext(fs.readFileSync({json.dumps(str(STATIC / charts.MODULE))},'utf8'),ctx);"
        "const X=ctx.window.ShepCharts._x;"
        "const xs=Array.from({length:100},(_,i)=>i+1);"
        "const st={id:'loss',yLog:false,yManual:true,y:[0,1],data:[xs,xs.map(v=>1/v)]};"
        "const inst={key:'training',run:'r',charts:{loss:st},order:['loss'],saveTimer:1,"
        "            xManual:true,x:[0,20]};"
        "const res={norm:[X.norm([-5,20]),X.norm([3,9])]};"
        "X.zoom(inst,st,'x',10,2);res.zoomOut=inst.x.slice();"
        "inst.x=[0,20];X.pan(inst,st,'x',-0.5);res.panLeft=inst.x.slice();"
        "inst.x=[-40,10];res.stored=X.view(inst);"
        "st.data=[[0],[1]];inst.xManual=false;res.auto=X.view(inst);"
        "X.zoom(inst,st,'y',10,0.5);res.y=st.y.slice();"
        "console.log(JSON.stringify(res));")
    res = json.loads(out)
    assert res["norm"] == [[0, 25], [3, 9]]
    assert res["zoomOut"] == [0, 200] and res["panLeft"] == [0, 20]
    assert res["stored"] == [0, 50] and res["auto"] == [0, 1]
    assert res["y"][0] < 0                                     # the value axis is not bounded


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_the_epoch_axis_and_zoom_note_name_whole_epochs():
    out = _node(
        "const vm=require('vm');const fs=require('fs');"
        "const ctx={window:{},console};vm.createContext(ctx);"
        f"vm.runInContext(fs.readFileSync({json.dumps(str(STATIC / charts.MODULE))},'utf8'),ctx);"
        "const E=ctx.window.ShepCharts._epochs;"
        "const a=E.axis({font:'f'});"
        "console.log(JSON.stringify({incrs:a.incrs||null,font:a.font,ticks:a.values(null,[1,2,10]),"
        "                            labels:[1.3,2.5,59.999,null].map(E.label)}));")
    res = json.loads(out)
    assert res["incrs"] and res["incrs"][0] == 1 and all(float(v).is_integer() for v in res["incrs"])
    assert res["font"] == "f" and res["ticks"] == ["1", "2", "10"]
    assert res["labels"] == ["1", "3", "60", ""]
    assert "epochAxis(axis, k)," in MODULE_JS                 # the chart's epoch axis
    assert '"zoomed: epochs " + wholeEpoch(inst.x[0])' in MODULE_JS


def test_the_loading_line_is_one_constant_and_the_busy_figure_is_hidden_by_visibility():
    """The line "Charts loading…" is said by the template before the module
    mounts and by `CHART_CSS` while the module marks the figure busy: one
    constant.
    The busy figure is hidden with ``visibility`` (``display: none`` would
    give the ResizeObserver 0 x 0 and a new run's charts would never be
    created), set as an attribute (``aria-busy``), not a class."""
    template = _figure().html_template
    assert f'<div class="shep-charts-msg">{charts.LOADING}</div>' in template
    assert f'.shep-charts-body::after {{ content: "{charts.LOADING}";' in charts.CHART_CSS
    assert "@LOADING@" not in charts.CHART_CSS and '"' not in charts.LOADING
    busy = [line for line in charts.CHART_CSS.splitlines() if 'aria-busy="true"' in line]
    assert len(busy) == 3 and all("display" not in line for line in busy)
    assert "visibility: hidden" in busy[0]
    for part in ("grid", "new", "zoom", "msg"):
        assert f'.shep-charts[aria-busy="true"] .shep-charts-{part}' in busy[0]
    assert 'inst.root.setAttribute("aria-busy", v)' in MODULE_JS
    assert "classList" not in MODULE_JS[MODULE_JS.index("function setPending"):
                                        MODULE_JS.index("function refresh")]


# --------------------------------------------------------------------------- replies and the selection
CHART_HOST = Path(__file__).resolve().parent.parent / "fixtures" / "chart_host.cjs"
REPLY_SCENARIOS = [
    # positive controls
    "control_new_epochs_are_drawn", "control_switch_runs", "control_superseded_rev_is_dropped",
    "control_real_not_listed", "control_zoom_survives_clear_and_return",
    # a reply for what the token no longer asks for is never drawn (P2-5)
    "reviewer_pending_then_cleared", "shown_A_pending_B_back_to_A", "shown_A_pending_B_then_cleared",
    "cleared_A_pending_B_pending_A_reply_late", "pending_cleared_then_same_run_again",
    # two calls for the identical token: the newer answer wins (the sequence number's own job)
    "same_token_newer_answer_not_listed", "same_token_older_read_answers_last",
    "reply_queued_before_the_watch_callback", "superseded_failure_after_clear_is_ignored",
    "superseded_failure_after_switch_back_is_ignored", "export_names_the_run_shown",
    # busy only while another run loads; never on a retry or new epochs of the run drawn
    "pending_while_another_run_loads", "pending_stays_while_no_reply_comes",
    "pending_replaces_the_cleared_line", "pending_on_first_load", "pending_view_buttons_do_nothing",
    "new_epochs_never_mark_pending", "retry_keeps_trying_again",
    # a failed call is a failure (retried, said), never "no longer listed" or another run's curves
    "failed_call_is_not_not_listed", "rejected_call_is_a_failure",
    "rejected_call_after_clear_is_ignored", "rejected_call_after_switch_back_is_ignored",
    "failed_switch_does_not_keep_old_run",
    "retry_budget_is_per_token", "failed_new_epochs_keep_the_run", "retry_cancelled_by_switch",
    # the run drawn that cannot get its newer epochs says so over its curves (B41)
    "gave_up_on_new_epochs_says_so_over_the_curves",
    # nothing drawn: nothing of the last run stays, and its last view is kept; an empty
    # chart says its own line, a figure with nothing its one (BACKLOG 69)
    "cleared_hides_zoom_note", "cleared_keeps_last_zoom_of_run",
    "empty_chart_says_its_line_and_the_blank_figure_its_one",
    # the shared epoch axis is labelled once, under the grid (R-54)
    "one_epoch_label_under_the_grid_while_a_chart_has_epochs",
    # another run's charts are titled by its own specs
    "another_runs_titles_replace_the_last_ones",
    # a legend key hides its series and shows it again, kept when the chart is rebuilt (R-33);
    # a chart of one series its title names draws no key (R-54)
    "legend_key_hides_and_shows_its_series", "a_chart_of_one_series_draws_no_key",
    # the axes' labels at the type scale's key size, their room growing with it (LR2h)
    "axes_take_the_key_size_from_the_plot",
]


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
@pytest.mark.parametrize("scenario", REPLY_SCENARIOS)
def test_a_reply_is_drawn_only_for_what_the_token_asks_for_now(scenario):
    result = subprocess.run([NODE, str(CHART_HOST), str(STATIC / charts.MODULE), scenario],
                            capture_output=True, encoding="utf-8", timeout=60)
    assert result.stdout, result.stderr
    out = json.loads(result.stdout)[scenario]
    assert out.pop("ok") is True, out


def test_every_scenario_of_the_host_is_run():
    names = re.findall(r"^S\.(\w+) = ", CHART_HOST.read_text(encoding="utf-8"), re.M)
    assert sorted(names) == sorted(REPLY_SCENARIOS)


def test_the_host_emulates_the_installed_gradio():
    """chart_host.cjs copies Gradio 6.30.0's props, watch and component_server
    behaviour (``props`` replaced before the watch is queued, a failed call
    resolving ``undefined``); an upgrade must re-check that copy against the
    new bundle before this test is moved to the new version."""
    assert gr.__version__ == "6.30.0"
    assert "gradio 6.30.0's" in CHART_HOST.read_text(encoding="utf-8")


def test_the_figures_buttons_keep_their_padding_under_gradios_button_rule():
    """Gradio's ``.gradio-container-<version> button { padding: 0 }`` (a
    class and an element) outranks a one-class rule: the figure's button
    rules name the figure too."""
    for cls in ("shep-charts-btn", "shep-charts-icon", "shep-charts-new"):
        assert re.search(rf"^\.shep-charts \.{cls} \{{", charts.CHART_CSS, re.M), cls
        assert not re.search(rf"^\.{cls} \{{", charts.CHART_CSS, re.M), cls


def test_the_charts_are_two_by_two_in_the_wide_layout_and_by_their_width_in_the_narrow():
    """The WebUI skill's §2. In the narrow layout (the page scrolls, each plot
    a fixed height) by the figure's own width (a container query), not the
    window's: two columns from `charts.TWO_COLUMNS_FROM`, one below. The wide
    layout's figure (at least about 895 px) has the window's height: it stays
    2 × 2, as before B1b (one column at 1440 x 900 put two of the four plots
    wholly out of view)."""
    css = charts.CHART_CSS
    assert 900 <= charts.TWO_COLUMNS_FROM <= 1000
    assert "container-type: inline-size;" in css.split(".shep-charts {", 1)[1].split("}", 1)[0]
    one_column = (f"@container (max-width: {charts.TWO_COLUMNS_FROM - 1}px) "
                  "{ .shep-charts-grid { grid-template-columns: minmax(0, 1fr); } }")
    from tests.unit.test_webui_shell import stack

    narrow = stack(css)
    assert css.count(one_column) == 1 and one_column in narrow and "height: 260px" in narrow
    assert (".shep-charts-grid { flex: 1 1 auto; min-height: 0; display: grid; "
            "grid-template-columns: repeat(2, minmax(0, 1fr));") in css


def test_an_empty_chart_gives_its_plot_and_axis_label_way_to_its_own_line():
    """BACKLOG 69: an empty chart kept its full height, an axis label alone
    under a blank box. A spec may carry its line (`chart_spec`'s ``empty``),
    which the module shows in place of the plot (the axis label is the
    figure's, under the grid: R-54); a figure with nothing to draw gives its
    cards and that label way to its one line."""
    spec = charts.chart_spec("mrr", "Pooled MRR", [], [], empty="Drawn once the run logs one.")
    assert spec["empty"] == "Drawn once the run logs one."
    assert "empty" not in charts.chart_spec("loss", "Loss", [1], [("train", [0.5])])
    css = charts.CHART_CSS
    assert ".shep-chart-empty .shep-chart-plot { display: none; }" in css
    assert ".shep-charts-blank .shep-charts-grid, .shep-charts-blank .shep-charts-xl { display: none; }" in css
    assert ".shep-chart-none[hidden] { display: none; }" in css
    js = (STATIC / charts.MODULE).read_text(encoding="utf-8")
    assert '<div class="shep-chart-none" hidden></div>' in js
    assert 'inst.root.classList.toggle("shep-charts-blank", specs.length > 0 && empty);' in js


def test_the_figures_one_line_is_drawn_in_the_flow_never_over_it():
    """The UI sweep of 2026-11-22 (B-05; the WebUI skill's §9: an empty state
    is in the flow, never an overlay): the figure's line ("No run in this
    workspace yet…", a cause's own words) was absolute, at 40 % of a body
    whose height came from the grid; with no chart drawn the body had none,
    and in a short window the charts' box, which clips, cut the line away
    (Training at 1536, 1366 and 1280 wide with no run). Now an empty grid
    takes no room and the line is the body's content: a box at the measure,
    centred where the body has room to spare and its own height where it has
    none, its lines start-aligned, the empty state's type and colour."""
    css = charts.CHART_CSS
    line = css.split(".shep-charts .shep-charts-msg {", 1)[1].split("}", 1)[0]
    assert "position: absolute" not in line and "inset" not in line
    for rule in ("flex: none;", "margin: auto 0;", "max-width: var(--shep-measure);",
                 "text-align: start;", "line-height: var(--shep-lh-prose);",
                 "color: var(--shep-text-2);"):
        assert rule in line, rule
    assert ".shep-charts-grid:empty { display: none; }" in css
    assert ".shep-charts .shep-charts-msg[hidden] { display: none; }" in css
    assert "position: absolute; inset: 40%" not in css.split(".shep-charts-body::after", 1)[0]
    # The busy figure still says it loads over its hidden content.
    assert f'.shep-charts-body::after {{ content: "{charts.LOADING}";' in css
