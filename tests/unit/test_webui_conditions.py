"""
The standard test conditions, produced and named (LR1e)
=======================================================
The layout-robustness PLAN's §5.1 (LR-D6, LR-S O4): each condition is one factor changed against
the baseline (the served IBM Plex asserted loaded, the one-issue stood-in footer, zoom 100 %,
Chromium, at `browser.LAYOUT_SIZES`), with its one crossing, and each stop names how it was
produced, never as real browser zoom (`tests.fixtures.conditions`). These tests hold that every
condition of §5.1 is there with the windows it names, that a stop says how it was produced, and
that `conditions.condition_problems` finds a condition the browser did not apply (synthetic
readbacks, a usable and a broken one each) and finds none where it was applied (a real walk of
first-use Training under each browser-side condition and the stood-in footers).

Module: tests/unit/test_webui_conditions.py
"""
from __future__ import annotations

import re

import pytest

from tests.fixtures import conditions as cf


def test_every_condition_of_the_plan_is_there_one_factor_at_a_time():
    """§5.1's table and its combination rule: the baseline at `LAYOUT_SIZES`; the zoom steps 110
    to 200 % of 1850 x 960 and 1280 x 720 and the reflow at 320 x 180 (scale 4), equivalent windows;
    200 % text by the browser's setting and by an injected style; WCAG's spacing set and the
    letters-only stress; DejaVu Sans, long names and Chinese at `LAYOUT_SIZES`; the footer of 0, 2
    and 4 issues at the two windows; the one crossing at its three. Each changes one factor (its
    other fields the baseline's), but the crossing, and none is produced as real zoom."""
    from tests.fixtures.browser import LAYOUT_SIZES

    by = cf.BY_NAME
    assert by["baseline"].windows == LAYOUT_SIZES and by["baseline"].footer == cf.BASELINE_FOOTER == 1
    for z in (110, 125, 150, 175, 200):
        cond = by[f"zoom-{z}"]
        assert (cond.produced, cond.windows, cond.zoom) == (cf.EQUIVALENT_WINDOW, (cf.OWNER, cf.FLOOR), z / 100)
    assert cf.viewport(by["zoom-150"], cf.OWNER) == (1233, 640)
    reflow = by["reflow-320"]
    assert (reflow.produced, reflow.zoom, cf.viewport(reflow, cf.FLOOR)) == (cf.EQUIVALENT_WINDOW, 4, (320, 180))
    assert (by["text-200"].produced, by["text-200"].font_size) == (cf.TEXT_SETTING, 32)
    assert (by["text-200-style"].produced, by["text-200-style"].double_type) == (cf.INJECTED_STYLE, True)
    assert by["spacing"].css == cf.SPACING_CSS and "0.12em" in cf.SPACING_CSS and "0.16em" in cf.SPACING_CSS
    assert "line-height: 1.5" in cf.SPACING_CSS and "margin-bottom: 2em" in cf.SPACING_CSS
    for name in ("dejavu", "long-names", "chinese"):
        assert by[name].windows == LAYOUT_SIZES, name
    assert (by["long-names"].produced, by["chinese"].produced) == (cf.SERVED_DATA, cf.INJECTED_TEXT)
    assert [by[f"footer-{n}"].footer for n in (0, 2, 4)] == [0, 2, 4]
    cross = by["dejavu-footer-4"]
    assert (cross.font, cross.footer, cross.windows) == ("dejavu", 4, (cf.OWNER, (1550, 830), cf.FLOOR))
    base = cf.BASELINE
    for cond in cf.CONDITIONS:
        assert cond.produced in cf.PRODUCED or cond is cross, cond
        assert "real zoom" not in cond.produced
        differs = [f for f in ("zoom", "font_size", "css", "double_type", "words", "font", "footer", "names")
                   if getattr(cond, f) != getattr(base, f)]
        assert len(differs) <= 1 or cond is cross or (cond.name == "dejavu" and differs == ["css", "font"]), \
            (cond.name, differs)


def test_each_stop_names_its_condition_and_how_it_was_produced():
    """A stop carries its condition, the window it stands for, its zoom and how it was produced
    (an equivalent window names its CSS viewport and device scale and says it is not real zoom);
    an ``act`` is the first stop's, the next ones only back at the top."""
    stops = cf.stops(cf.BY_NAME["zoom-150"], "training", act=[{"click": "#x"}], tag="t")
    assert [s["size"] for s in stops] == [[1233, 640], [853, 480]]
    assert [s["window"] for s in stops] == ["1850x960", "1280x720"]
    assert all(s["condition"] == "zoom-150" and s["zoom"] == 1.5 and s["tag"] == "t" for s in stops)
    assert stops[0]["produced"].startswith("equivalent window: 1233x640 CSS px at device scale 1.5 for 1850x960")
    assert "not real browser zoom" in stops[0]["produced"]
    assert stops[0]["act"] == [{"click": "#x"}] and stops[1]["act"] == [{"top": True}]
    with pytest.raises(ValueError):
        cf.walk_options(cf.BY_NAME["long-names"])
    assert cf.walk_options(cf.BY_NAME["long-names"], ["x-end"])["names"] == ["x-end"]


def test_the_stood_in_footer_and_the_stretched_names():
    """The footer's report has the first n of four issues (0: the quiet line, ``ok``), and nothing
    else; a stretched name is about 40 % longer, in a run or package name's characters, its tail
    ``-end``, a run directory keeping its date and id."""
    assert cf.footer_report(0) == {"status": "ok", "issues": []}
    assert cf.footer_report(4)["issues"] == list(cf.FOOTER_ISSUES) and cf.footer_report(2)["status"] == "notice"
    with pytest.raises(ValueError):
        cf.footer_report(5)
    run = "20261130-142000_disease-tuned_ef56ab"
    long = cf.stretch(run)
    assert long.startswith("20261130-142000_disease-tuned") and long.endswith("-end_ef56ab")
    assert 1.3 <= len(long) / len(run) <= 1.5
    name = long.split("_")[1]
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) and len(name) <= 40
    package = cf.stretch("lab-a-disease-20261202")
    assert package.endswith("-end") and 1.3 <= len(package) / len("lab-a-disease-20261202") <= 1.5


def _read(**over):
    """A readback of a stop as the browser gives it at the baseline (`browser.CONDITION_JS`)."""
    read = {"dpr": 1, "inner": [1850, 960], "medium": "16px", "plex": ["400 loaded", "600 loaded"],
            "text": {"at": "#x", "family": '"IBM Plex Sans", system-ui, sans-serif', "size": "14px",
                     "letter": "normal", "word": "0px", "line": "19.6px"},
            "style": False, "words": [], "footer": "▲ " + cf.FOOTER_ISSUES[0] + "Versions ›" + cf.FOOTER_VERSIONS}
    for k, v in over.items():
        if k == "text":
            read["text"] = {**read["text"], **v}
        else:
            read[k] = v
    return read


def _stop(cond, window, **over):
    w, h = cf.viewport(cf.BY_NAME[cond], window)
    return {"page": "training", "size": f"{w}x{h}", "condition": cond, "window": f"{window[0]}x{window[1]}",
            "read": _read(**over)}


def test_a_condition_not_produced_is_found_and_one_produced_is_not():
    """`condition_problems` reads each stop's readback against its condition: a usable readback of
    each passes; a broken one, each the way a walk can fail to apply its condition, is found."""
    ok = [
        _stop("baseline", cf.OWNER),
        _stop("zoom-150", cf.OWNER, dpr=1.5, inner=[1233, 640]),
        _stop("reflow-320", cf.FLOOR, dpr=4, inner=[320, 180]),
        _stop("text-200", cf.OWNER, medium="32px"),
        _stop("text-200-style", cf.OWNER, text={"size": "28px"},
              doubled={"rules": 300, "at": "#x", "before": "14px", "after": "28px"}),
        _stop("spacing", cf.OWNER, style=True, text={"letter": "1.68px", "word": "2.24px", "line": "21px"}),
        _stop("dejavu", cf.OWNER, style=True, text={"family": '"DejaVu Sans", sans-serif'}),
        _stop("chinese", cf.OWNER, words=[{"role": r} for r in ("label", "phrase", "message")]),
        _stop("long-names", cf.OWNER, names={"disease-tuned-long-long-end": True}),
        _stop("footer-0", cf.OWNER, footer="Runtime: every checked module imports.Versions ›"),
        _stop("footer-4", cf.OWNER, footer=" ".join(cf.FOOTER_ISSUES)),
        _stop("dejavu-footer-4", cf.OWNER, style=True, footer=" ".join(cf.FOOTER_ISSUES),
              text={"family": '"DejaVu Sans", sans-serif'}),
    ]
    assert cf.condition_problems(ok) == []
    broken = {
        "device scale": _stop("zoom-150", cf.OWNER, inner=[1233, 640]),
        "viewport": _stop("zoom-150", cf.OWNER, dpr=1.5),
        "not loaded": _stop("baseline", cf.OWNER, plex=["400 unloaded", "600 error"]),
        "not drawn in IBM Plex": _stop("baseline", cf.OWNER, text={"family": "Inter"}),
        "not 32px": _stop("text-200", cf.OWNER),
        "not doubled": _stop("text-200-style", cf.OWNER,
                             doubled={"rules": 300, "at": "#x", "before": "14px", "after": "14px"}),
        "injected style is not": _stop("spacing", cf.OWNER, text={"letter": "1.68px", "word": "2.24px",
                                                                 "line": "21px"}),
        "letter spacing": _stop("spacing", cf.OWNER, style=True),
        "not drawn in DejaVu": _stop("dejavu", cf.OWNER, style=True),
        "Chinese stand-ins": _stop("chinese", cf.OWNER, words=[{"role": "label"}]),
        "is not in the page": _stop("long-names", cf.OWNER, names={"x-end": False}),
        "no stretched name": _stop("long-names", cf.OWNER),
        "does not say": _stop("footer-4", cf.OWNER),
        "the footer says": _stop("footer-0", cf.OWNER),
        "no runtime footer": _stop("baseline", cf.OWNER, footer=None),
        "default 16px": _stop("baseline", cf.OWNER, medium="32px"),
    }
    for words, stop in broken.items():
        found = cf.condition_problems([stop])
        assert any(words in line for line in found), (words, found)
    assert cf.condition_problems([{"page": "x", "size": "1x1", "condition": "zoom-999"}]) == \
        ["x 1x1 [zoom-999]: no such condition"]
    assert "not read back" in cf.condition_problems([{"page": "x", "size": "1x1"}])[0]


#: The conditions a browser applies, walked on first-use Training at their first window: every kind
#: of production the walk does (an equivalent window, the browser's text setting, an injected style,
#: injected text) and the stood-in footer of the service (`served_page.served_service`).
_WALKED = ("baseline", "zoom-200", "reflow-320", "text-200", "text-200-style", "spacing", "dejavu",
           "chinese", "footer-0", "footer-4")


def test_in_a_browser_each_condition_is_produced_as_its_stop_names_it(tmp_path):
    """A real walk (first-use Training, the service with the stood-in footer) under each condition
    of `_WALKED` at its first window: the browser applied it (`condition_problems` empty: the device
    scale and viewport, Plex loaded and drawing or DejaVu Sans, the default font size 32 px under the
    browser's setting, every declared size doubled under the injected one, WCAG's spacing measured,
    the three stand-ins, the footer's issues), and each stop names how it was produced. Under the
    browser's text setting the page's type follows it since LR2h (the shared sizes in rem): the
    page's first words are twice the baseline's, and the walk's text floor, read relative to the
    reader's setting (0.875 of the default size: 28 px there), finds no text under it, where at
    LR1's base every px size stayed put and was found (F1; the rule's broken and usable variants are
    `test_the_text_floor_is_read_relative_to_the_readers_setting`'s); the baseline's 14 px text is at
    its floor. The broken variant: a baseline stop's real readback claimed as a zoom step's is found
    (its device scale and viewport are the baseline's)."""
    from tests.fixtures.browser import node_with_playwright, ui_findings, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    seen = []
    for name in _WALKED:
        cond = cf.BY_NAME[name]
        stops = cf.stops(cond, "training", windows=cond.windows[:1], focus=False, relations=False, toggles=False)
        seen += walk_state("first_use", tmp_path / name, stops, condition=cf.walk_options(cond), footer=cond.footer)
    assert [s["condition"] for s in seen] == list(_WALKED)
    assert cf.condition_problems(seen) == []
    by = {s["condition"]: s for s in seen}
    px = {name: float(by[name]["read"]["text"]["size"].removesuffix("px")) for name in ("baseline", "text-200")}
    assert by["text-200"]["read"]["medium"] == "32px" and px["text-200"] == 2 * px["baseline"], px
    floor = {name: ui_findings([by[name]], rules=("text-floor",))      # its stops walked no focus
             for name in ("baseline", "text-200", "text-200-style")}
    assert by["text-200"]["check"]["type"]["floor"] == 28 and by["baseline"]["check"]["type"]["floor"] == 14
    assert floor == {"baseline": [], "text-200": [], "text-200-style": []}, floor
    assert all(s["produced"].startswith(cf.BY_NAME[s["condition"]].produced) for s in seen)
    claimed = {**by["baseline"], "condition": "zoom-150", "window": "1850x960"}
    assert any("device scale 1, not 1.5" in line for line in cf.condition_problems([claimed]))


_WORDS_PAGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const LOOK_JS = __LOOK_JS__;
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 900, height: 600 } });
  await page.setContent(`<!doctype html><html><body style="font: 15px sans-serif">
    <div id="shep-nav"><div class="tab-wrapper"><button role="tab" aria-selected="true" data-tab-id="x">X</button></div></div>
    <div id="shep-tab-x"><div class="shep-page"><div class="shep-panel">
      <p><button id="zh-btn" disabled aria-describedby="zh-why">Start</button>
         <span id="zh-why">需要先设置工作区文件夹。</span></p>
      <p><button id="mark-btn" disabled aria-describedby="mark-why">Stop</button> <span id="mark-why">○</span></p>
    </div></div></div></body></html>`);
  await page.evaluate(LOOK_JS);
  console.log(JSON.stringify(await page.evaluate(async () => (await window.__shepLook.relations()).adjacency)));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_walk_reads_words_in_any_script(tmp_path):
    """LR1e's Chinese condition found the walk reading words as Latin letters and digits only
    (``[A-Za-z0-9]``): a dimmed control whose phrase was put in Chinese was found with "no words
    its aria-describedby names are drawn" (Models' Load, M1_foot), a test's misjudgement. The walk
    reads a letter or a digit of any script (``\\p{L}``, ``\\p{N}``): the Chinese phrase is words
    (``#zh-btn`` passes adjacency's words), a status mark alone is not (``#mark-btn`` is found)."""
    import json

    from tests.fixtures.browser import LOOK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    found = run_node(_WORDS_PAGE_JS.replace("__LOOK_JS__", json.dumps(LOOK_JS)), tmp_path)
    assert not any("#zh-btn" in line and "no words" in line for line in found), found
    assert any("#mark-btn" in line and "no words" in line for line in found), found


#: The doubled type's tokens (the review of LR1): a size in px, in rem, a custom property of each,
#: a size in em under a px one, and a size set on the element itself.
_DOUBLE_PAGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const LOOK_JS = __LOOK_JS__, CONDITION_JS = __CONDITION_JS__;
(async () => {
  const browser = await ENGINE.launch();
  const page = await browser.newPage({ viewport: { width: 900, height: 600 } });
  await page.setContent(`<!doctype html><html><head><style>
    :root { --t-px: 14px; --t-rem: 0.875rem; }
    body { font-family: sans-serif; }
    #px { font-size: 14px; } #rem { font-size: 0.875rem; } #var-px { font-size: var(--t-px); }
    #var-rem { font-size: var(--t-rem); } #em-in span { font-size: 1.25em; }
  </style></head><body>
    <div id="shep-nav"><div class="tab-wrapper"><button role="tab" aria-selected="true" data-tab-id="x">X</button></div></div>
    <div id="shep-tab-x"><div class="shep-page"><div class="shep-panel">
      <p id="px">Pixels</p><p id="rem">Root ems</p><p id="var-px">A token in pixels</p><p id="var-rem">A token in root ems</p>
      <p id="em-in" style="font-size: 14px">Set here <span id="em">and in ems</span></p>
    </div></div></div></body></html>`);
  await page.addScriptTag({ content: LOOK_JS });
  await page.addScriptTag({ content: CONDITION_JS });
  const ids = ['px', 'rem', 'var-px', 'var-rem', 'em-in', 'em'];
  const sizes = () => page.evaluate((all) => Object.fromEntries(all.map((id) =>
    [id, parseFloat(getComputedStyle(document.getElementById(id)).fontSize)])), ids);
  const before = await sizes();
  await page.evaluate(() => window.__shepCondition.apply({ doubleType: true }));
  const after = await sizes();
  const read = await page.evaluate(() => window.__shepCondition.read({ doubleType: true }));
  console.log(JSON.stringify({ before, after, read }));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_doubled_type_doubles_each_size_once(tmp_path):
    """The review of LR1 (`text-200-style`, `browser.CONDITION_JS`): every declared size is doubled
    once: px, rem, a custom property in px and one in rem (the root's 200 % already doubles it: it
    was doubled again by its rule, 4x), a size set on the element, and an em under it (it follows its
    parent). The readback holds each sampled role's sizes (`conditions.condition_problems` judges
    each); a role doubled twice is found there (the broken variant, the old 4x reading)."""
    import json

    from tests.fixtures.browser import CONDITION_JS, LOOK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    got = run_node(_DOUBLE_PAGE_JS.replace("__LOOK_JS__", json.dumps(LOOK_JS))
                   .replace("__CONDITION_JS__", json.dumps(CONDITION_JS)), tmp_path)
    for key, size in got["before"].items():
        assert got["after"][key] == pytest.approx(2 * size, abs=0.6), (key, got)
    roles = got["read"]["doubled"]["roles"]
    assert roles and all(cf._close(cf._px(r["after"]), 2 * cf._px(r["before"]), 0.6) for r in roles), roles
    stop = {"page": "x", "size": "1850x960", "condition": "text-200-style", "window": "1850x960",
            "read": {**got["read"], "dpr": 1, "inner": [1850, 960], "medium": "16px",
                     "style": True, "footer": "", "text": {"family": "'IBM Plex Sans'", "size": "28px"},
                     "plex": ["400 loaded"],
                     "doubled": {**got["read"]["doubled"],
                                 "roles": [*roles, {"at": "#var-rem", "before": "14px", "after": "56px"}]}}}
    assert [line for line in cf.condition_problems([stop]) if "#var-rem is 56px" in line], cf.condition_problems([stop])


#: The text floor relative to the reader's setting (the review of LR1): one page read in a browser
#: at its default font size and in one whose default is 32 px (Chromium's profile Preferences, as
#: the walk's ``text-200``; Firefox's ``font.size`` preferences).
_FLOOR_PAGE_JS = r"""
const ENGINE = require('playwright')[process.env.SHEP_WALK_BROWSER || 'chromium'];
const fs = require('fs');
const LOOK_JS = __LOOK_JS__, PROFILE = __PROFILE__, SOCKETS = __SOCKETS__;
(async () => {
  const html = `<!doctype html><html><head><style>button { font: inherit; }</style></head><body>
    <div id="shep-nav"><div class="tab-wrapper"><button role="tab" aria-selected="true" data-tab-id="x">X</button></div></div>
    <div id="shep-tab-x"><div class="shep-page"><p id="px" style="font-size: 14px">Fourteen pixels</p>
      <p id="rem" style="font-size: 0.875rem">Root relative</p></div></div></body></html>`;
  const read = async (page) => { await page.setContent(html); await page.addScriptTag({ content: LOOK_JS });
    return page.evaluate(() => window.__shepLook.typeScale(document.body)); };
  const plain = await ENGINE.launch();
  const out = { plain: await read(await plain.newPage()) };
  await plain.close();
  let ctx;
  if ((process.env.SHEP_WALK_BROWSER || 'chromium') === 'chromium') {
    fs.mkdirSync(`${PROFILE}/Default`, { recursive: true });
    fs.writeFileSync(`${PROFILE}/Default/Preferences`, JSON.stringify({ webkit: { webprefs: {
      default_font_size: 32, default_fixed_font_size: 26 } } }));
    ctx = await ENGINE.launchPersistentContext(PROFILE, { channel: 'chromium', headless: true,
                                                          env: { ...process.env, TMPDIR: SOCKETS } });
  } else {
    ctx = await ENGINE.launchPersistentContext(PROFILE, { firefoxUserPrefs: { 'font.size.variable.x-western': 32 } });
  }
  out.large = await read(ctx.pages()[0] || await ctx.newPage());
  await ctx.close();
  console.log(JSON.stringify(out));
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_the_text_floor_is_read_relative_to_the_readers_setting(tmp_path):
    """The review of LR1 (the PLAN's §5.2: "the 14 px floor read relative to the default size
    (0.875rem)"; the skill's §12): at the browser's default 16 px the floor is 14 px and neither a
    14 px nor a 0.875rem text is under it; with the reader's default at 32 px the floor is 28 px, the
    14 px text, which ignores the setting, is under it (the broken variant, passed by a fixed 14 px)
    and the 0.875rem one, which follows it, is not (the usable one)."""
    import json
    import tempfile

    from tests.fixtures.browser import LOOK_JS, node_with_playwright, run_node

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    here = tempfile.gettempdir()
    script = (_FLOOR_PAGE_JS.replace("__LOOK_JS__", json.dumps(LOOK_JS))
              .replace("__PROFILE__", json.dumps(str(tmp_path / "profile")))
              .replace("__SOCKETS__", json.dumps(here if len(here) <= 48 else "/tmp")))
    got = run_node(script, tmp_path)
    assert got["plain"]["floor"] == 14 and got["plain"]["small"] == [], got["plain"]
    assert got["large"]["floor"] == 28, got["large"]
    assert [t for t in got["large"]["small"] if "Fourteen pixels" in t], got["large"]
    assert not [t for t in got["large"]["small"] if "Root relative" in t], got["large"]
