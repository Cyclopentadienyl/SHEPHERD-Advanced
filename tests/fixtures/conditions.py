"""
The standard test conditions as walk stops (LR1e)
=================================================
The layout-robustness PLAN's §5.1 (LR-D6; the WebUI skill's §12, "Standard test conditions"):
the conditions a page is walked under, each **one factor changed against the baseline**, with
the one crossing the known defects need, and each stop naming **how its condition was
produced** (LR-S O4): an equivalent window, the browser's text setting, an injected style, an
injected text, served data or the stood-in footer, **never real browser zoom**, which Playwright
cannot set.

- **The baseline** (`BASELINE`): the served IBM Plex, asserted loaded at every stop that draws
  in it (`condition_problems`); the one-issue stood-in runtime footer (`footer_report`); page
  zoom 100 %; Chromium (`browser.WALK_BROWSER_ENV` names another engine); at `browser.LAYOUT_SIZES`.
- **The zoom steps** 110 to 200 % of 1850 x 960 and of 1280 x 720, and **the reflow** at 320 CSS
  px (1280 x 720 at 400 %): the viewport is the window divided by the zoom, at that device scale
  factor (an equivalent window).
- **200 % text**, two ways, each named: the browser's own default font size doubled
  (`text-200`, the browser text setting: Chromium reads it from its profile's Preferences,
  ``webkit.webprefs.default_font_size``, which its full build honours in headless mode and its
  headless shell does not; Firefox from ``font.size.variable.x-western``); today's ``px`` font
  sizes do not follow it, a known product defect LR2h fixes (the PLAN's O4), so the walk records
  the default size it set and the text it measured; and an injected style that doubles every
  declared font size (`text-200-style`, from the page's own style sheets), reported as an injection.
- **Text spacing**: WCAG 1.4.12's style sheet injected (`spacing`); letters +0.04em alone is an
  extra stress (`letters`).
- **DejaVu Sans**, the fallback, injected for the sans text (`dejavu`), the monospace left as served.
- **Long names**: run and package names stretched about 40 % (`stretch`), served as data
  (`long-names`), their tails marked ``-end`` so a cut shows at a glance.
- **Chinese**: stand-ins injected for one label, one phrase and one message of the page shown
  (`chinese`); real CJK rendering depends on the host's fonts.
- **The footer** of 0, 2 and 4 issues (`footer-0`, `footer-2`, `footer-4`), stood in.
- **The crossing**: DejaVu Sans with the four-issue footer at 1850 x 960, 1550 x 830 and
  1280 x 720 (BACKLOG 99 to 101 were found there).

A condition is walked by its own walk (`walk_options`, `browser.walk_ui`'s ``condition``): a
device scale factor or a browser profile is the browser context's, set when it starts. Each
stop (`stops`) carries the condition's name, the window it stands for and how it was produced;
the walk reads back what the browser did (`browser.CONDITION_JS`), and `condition_problems` says
where a condition was not produced as named, so a walk never reports a condition it did not
apply. The served conditions (the footer, long names) are the server's: `footer_report` and
`stood_in_app` (in-process), ``served_page.served_service(footer=)`` (the service).

Module: tests/fixtures/conditions.py
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: The owner's window and the display floor (the zoom steps' and the reflow's windows).
OWNER, FLOOR = (1850, 960), (1280, 720)
#: How a condition is produced (LR-S O4). Never "real zoom": Playwright cannot set it.
SERVED = "served as is"
EQUIVALENT_WINDOW = "equivalent window"
TEXT_SETTING = "browser text setting"
INJECTED_STYLE = "injected style"
INJECTED_TEXT = "injected text"
SERVED_DATA = "served data"
STOOD_IN_FOOTER = "stood-in footer"
PRODUCED = (SERVED, EQUIVALENT_WINDOW, TEXT_SETTING, INJECTED_STYLE, INJECTED_TEXT, SERVED_DATA, STOOD_IN_FOOTER)

#: **The runtime footer's issues, stood in** (§5.1's footer; Codex's recheck of 36c4f4d, item 1):
#: the probe's report, in its own words, from which the app draws its footer
#: (`app._runtime_footer`) when it is built, so the room the footer leaves is the walk's, never the
#: host's. The first is this container's own warning; the first two, Codex's host's (no CUDA device,
#: cuVS without cupy); all four, the several-line footer. The same words as the Datasets package
#: walk's `RUNTIME_FOOTERS` (test_webui_datasets_packages.py), which moves here in LR3c.
FOOTER_ISSUES = (
    "No CUDA device visible: GPU training is unavailable. torch is built for CUDA 13.0. "
    "Check the driver and CUDA libraries.",
    "The GPU vector backend cannot be constructed: cuVS is installed but cupy is missing "
    "(Voyager on the CPU is unaffected).",
    "PyG's native extensions do not import: graph sampling runs on the slower pure-Python "
    "path. Reinstall pyg-lib for this torch build.",
    "The accelerated attention kernels are not built for this GPU architecture: training "
    "falls back to the reference kernels.",
)
#: The versions line under the footer's Details (`app.format_runtime_line`), stood in.
FOOTER_VERSIONS = "Python 3.12 · torch 2.10.0"
#: The baseline's footer: one issue.
BASELINE_FOOTER = 1
#: The footers walked as stops of their own.
FOOTER_STOPS = (0, 2, 4)


def footer_report(issues: int) -> dict[str, Any]:
    """The runtime probe's report with the first `issues` of `FOOTER_ISSUES` (0: the quiet line)."""
    if not 0 <= issues <= len(FOOTER_ISSUES):
        raise ValueError(f"the stood-in footer has 0 to {len(FOOTER_ISSUES)} issues, not {issues}")
    return {"status": "notice" if issues else "ok", "issues": list(FOOTER_ISSUES[:issues])}


def footer_words(issues: int) -> tuple[list[str], list[str]]:
    """What the footer of `issues` must say and must not (`condition_problems`)."""
    from src.webui.app import RUNTIME_OK

    said = list(FOOTER_ISSUES[:issues]) or [RUNTIME_OK]
    return said, list(FOOTER_ISSUES[issues:]) + ([RUNTIME_OK] if issues else [])


def stood_in_app(issues: int, monkeypatch: Any) -> Any:
    """The dashboard as `app.create_gradio_app` builds it, its runtime footer the stood-in one of
    `issues` (drawn once, when the app is built), for a page served in this process
    (`served_page.served`)."""
    import src.webui.app as webui_app

    with monkeypatch.context() as mp:
        mp.setattr(webui_app, "probe_runtime", lambda: footer_report(issues))
        mp.setattr(webui_app, "format_runtime_line", lambda report=None: FOOTER_VERSIONS)
        return webui_app.create_gradio_app()


#: WCAG 1.4.12's text spacing, injected with enough weight to win over the page's own rules
#: (``:not(#…)`` gives an id's specificity): line height 1.5, paragraph spacing 2em, letters
#: 0.12em, words 0.16em.
SPACING_CSS = ("html:not(#shep-condition-none) body *, html:not(#shep-condition-none) body *::before, "
               "html:not(#shep-condition-none) body *::after { line-height: 1.5 !important; "
               "letter-spacing: 0.12em !important; word-spacing: 0.16em !important; }\n"
               "html:not(#shep-condition-none) body p { margin-bottom: 2em !important; }")
#: Letters +0.04em alone: an extra stress, never the WCAG test.
LETTERS_CSS = ("html:not(#shep-condition-none) body *, html:not(#shep-condition-none) body *::before, "
               "html:not(#shep-condition-none) body *::after { letter-spacing: 0.04em !important; }")
#: DejaVu Sans for the sans text, as the fallback draws it where Plex is not loaded; the monospace
#: (code, paths, fingerprints: `style.py`'s ``--shep-mono``) is left as served.
DEJAVU_CSS = ("html:not(#shep-condition-none) .gradio-container, "
              "html:not(#shep-condition-none) .gradio-container :not(code, .shep-mono, .shep-fpv, .shep-full, "
              ":is(code, .shep-mono) *) { font-family: 'DejaVu Sans', sans-serif !important; }")
#: The browser's default font size doubled (16 px is the browsers' own default).
TEXT_SIZE = 32
#: How much longer a stretched name is.
LONG_RATIO = 1.4


@dataclass(frozen=True)
class Condition:
    """One standard test condition: its `name`, the `factor` it changes against the baseline,
    how it is `produced` (`PRODUCED`), the `windows` it is walked at (the window each stop stands
    for: a zoom step's viewport is the window divided by `zoom`), and what the walk applies
    (`walk_options`): a device scale factor (`zoom`), the browser's default font size
    (`font_size`), an injected style (`css`), every declared font size doubled (`double_type`),
    the Chinese stand-ins (`words`); the font the sans text must be drawn in (`font`: the served
    Plex, asserted loaded, or DejaVu Sans), the stood-in footer's issues (`footer`) and the names
    served (`names`: plain or stretched)."""

    name: str
    factor: str
    produced: str
    windows: tuple[tuple[int, int], ...]
    zoom: float = 1.0
    font_size: int | None = None
    css: str | None = None
    double_type: bool = False
    words: bool = False
    font: str = "plex"
    footer: int = BASELINE_FOOTER
    names: str = "plain"
    note: str = field(default="", compare=False)


def _layout_sizes() -> tuple[tuple[int, int], ...]:
    from tests.fixtures.browser import LAYOUT_SIZES

    return LAYOUT_SIZES


def _conditions() -> tuple[Condition, ...]:
    sizes = _layout_sizes()
    return (
        Condition("baseline", "baseline", SERVED, sizes,
                  note="the served IBM Plex asserted loaded, the one-issue stood-in footer, page zoom 100 %"),
        *(Condition(f"zoom-{z}", "zoom", EQUIVALENT_WINDOW, (OWNER, FLOOR), zoom=z / 100,
                    note=f"page zoom {z} %: the viewport is the window / {z / 100:g} at device scale "
                         f"{z / 100:g}; not real browser zoom")
          for z in (110, 125, 150, 175, 200)),
        Condition("reflow-320", "reflow", EQUIVALENT_WINDOW, (FLOOR,), zoom=4.0,
                  note="320 x 180 CSS px at device scale 4 (1280 x 720 at 400 %); not real browser zoom"),
        Condition("text-200", "text", TEXT_SETTING, (OWNER, FLOOR), font_size=TEXT_SIZE,
                  note=f"the browser's default font size {TEXT_SIZE} px (Chromium's profile Preferences, "
                       "full Chromium in headless mode); today's px font sizes do not follow it (LR2h)"),
        Condition("text-200-style", "text", INJECTED_STYLE, (OWNER, FLOOR), double_type=True,
                  note="every declared font size doubled by an injected style sheet"),
        Condition("spacing", "spacing", INJECTED_STYLE, (OWNER, FLOOR), css=SPACING_CSS,
                  note="WCAG 1.4.12: line height 1.5, paragraphs 2em, letters 0.12em, words 0.16em"),
        Condition("letters", "spacing", INJECTED_STYLE, (OWNER, FLOOR), css=LETTERS_CSS,
                  note="letters +0.04em alone, an extra stress, never the WCAG test"),
        Condition("dejavu", "font", INJECTED_STYLE, sizes, css=DEJAVU_CSS, font="dejavu",
                  note="DejaVu Sans for the sans text, the monospace as served"),
        Condition("long-names", "names", SERVED_DATA, sizes, names="long",
                  note=f"run and package names about {LONG_RATIO:g} times as long, their tails '-end'"),
        Condition("chinese", "language", INJECTED_TEXT, sizes, words=True,
                  note="Chinese stand-ins for one label, one phrase and one message of the page shown"),
        *(Condition(f"footer-{n}", "footer", STOOD_IN_FOOTER, (OWNER, FLOOR), footer=n,
                    note=f"the stood-in runtime footer with {n} issues")
          for n in FOOTER_STOPS),
        Condition("dejavu-footer-4", "font and footer", f"{INJECTED_STYLE} and {STOOD_IN_FOOTER}",
                  (OWNER, (1550, 830), FLOOR), css=DEJAVU_CSS, font="dejavu", footer=4,
                  note="the one crossing: DejaVu Sans with the four-issue footer (BACKLOG 99 to 101)"),
    )


CONDITIONS: tuple[Condition, ...] = _conditions()
BY_NAME: dict[str, Condition] = {c.name: c for c in CONDITIONS}
BASELINE = BY_NAME["baseline"]

#: **The three pilots' pages and states** (the PLAN's LR3), walked under every condition first:
#: page -> (the states a walk serves, a note). Compare is not among `models_states.VIEWS` yet:
#: LR3b adds it.
PILOTS: dict[str, tuple[tuple[str, ...], str]] = {
    "training": (("first_use",), "first use, unconfigured (`browser.walk_state`)"),
    "models": (("M1_foot", "G2_parent", "T1_results", "T2_results_newest"),
               "search and detail (M1_foot: a search, a row chosen; G2_parent: its parent's facts "
               "unfolded), Results in both orders (`models_states.VIEWS`); Compare is not in VIEWS: LR3b"),
    "datasets": (("import-many",), "Datasets › Import package…, a package with many models chosen "
                 "(`package_states.walk_states`), the results box unticked and ticked"),
}


def viewport(cond: Condition, window: tuple[int, int]) -> tuple[int, int]:
    """The CSS viewport that stands for `window` under `cond` (the window divided by its zoom)."""
    return (round(window[0] / cond.zoom), round(window[1] / cond.zoom))


def describe(cond: Condition, window: tuple[int, int]) -> str:
    """How `cond` was produced at `window`, as its stop names it (never "real zoom")."""
    w, h = viewport(cond, window)
    where = (f"{w}x{h} CSS px at device scale {cond.zoom:g} for {window[0]}x{window[1]}"
             if cond.zoom != 1 else f"{window[0]}x{window[1]}")
    return f"{cond.produced}: {where}; {cond.note}"


def stops(cond: Condition, page: str, *, windows: tuple[tuple[int, int], ...] | None = None,
          **stop: Any) -> list[dict[str, Any]]:
    """`cond`'s stops of `page`, one per window (its own, or `windows`), each naming the condition,
    the window it stands for and how it was produced; `stop`'s keys (``tag``, ``act``, ``focus`` …)
    are each stop's, an ``act`` only the first's (the next stops are the same page resized)."""
    act = stop.pop("act", None)
    out = []
    for n, window in enumerate(windows or cond.windows):
        one = {"size": list(viewport(cond, window)), "page": page, "condition": cond.name,
               "window": f"{window[0]}x{window[1]}", "zoom": cond.zoom, "produced": describe(cond, window),
               **stop}
        if act and n == 0:
            one["act"] = act
        elif act:
            one["act"] = [{"top": True}]
        out.append(one)
    return out


def walk_options(cond: Condition, names: list[str] | tuple[str, ...] = ()) -> dict[str, Any]:
    """What `browser.walk_ui` applies for `cond` (its ``condition``): the device scale factor, the
    browser's default font size, an injected style, the doubled type, the Chinese stand-ins, and
    the font the sans text must be drawn in; `names`, the stretched names the server was given for
    a ``long-names`` walk, which the walk looks for in the page (`condition_problems`)."""
    if cond.names == "long" and not names:
        raise ValueError(f"{cond.name} serves stretched names: say which (`stretch`)")
    return {"name": cond.name, "deviceScale": cond.zoom, "fontSize": cond.font_size, "css": cond.css,
            "doubleType": cond.double_type, "words": cond.words, "font": cond.font, "names": list(names)}


def stretch(name: str, ratio: float = LONG_RATIO) -> str:
    """`name` about `ratio` times as long, in the characters a run or package name may hold (lower
    case letters, digits, single hyphens), its added part ending ``-end`` so a cut tail shows at a
    glance. A run directory's name (``<date>_<name>_<id>``) is stretched in its name part."""
    head, sep, rest = name.partition("_")
    if sep and "_" in rest:
        middle, _, run_id = rest.rpartition("_")
        return f"{head}_{stretch_part(middle, len(name), ratio)}_{run_id}"
    return stretch_part(name, len(name), ratio)


def stretch_part(part: str, whole: int, ratio: float = LONG_RATIO) -> str:
    """`part` grown by about ``(ratio - 1) * whole`` characters: ``-long`` pieces, then ``-end``."""
    grow = max(round((ratio - 1) * whole), len("-end"))
    filler = ("-long" * (grow // len("-long") + 1))[:max(grow - len("-end"), 0)].rstrip("-")
    return f"{part}{filler}-end"


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def _px(value: Any) -> float | None:
    try:
        return float(str(value).removesuffix("px"))
    except ValueError:
        return None


def condition_problems(seen: list[dict[str, Any]]) -> list[str]:
    """**Where a stop's condition was not produced as it names it**, one line each (empty: every
    condition was applied): read back from the browser at each stop (``read``,
    `browser.CONDITION_JS`), never assumed. The device scale factor and the viewport of a zoom step
    or the reflow; the served Plex loaded and drawing the sans text, or DejaVu Sans; the browser's
    default font size; the injected style present and in effect (WCAG's spacing measured on the
    text, the doubled type twice the size the page declares); the stood-in footer's issues said, and
    no others; the Chinese stand-ins put in; the stretched names served (`walk_options`) in the
    page's text."""
    out = []
    for stop in seen:
        name = stop.get("condition") or "baseline"
        cond = BY_NAME.get(name)
        where = f"{stop.get('page')} {stop.get('tag') or ''} {stop.get('size')} [{name}]".replace("  ", " ")
        if cond is None:
            out.append(f"{where}: no such condition")
            continue
        read = stop.get("read")
        if not read:
            out.append(f"{where}: the condition was not read back")
            continue
        want = viewport(cond, tuple(int(n) for n in stop["window"].split("x"))) if stop.get("window") else None
        if not _close(read.get("dpr", 0), cond.zoom, 0.01):
            out.append(f"{where}: device scale {read.get('dpr')}, not {cond.zoom:g}")
        if want and list(read.get("inner") or []) != list(want):
            out.append(f"{where}: viewport {read.get('inner')}, not {list(want)}")
        text = read.get("text") or {}
        family = (text.get("family") or "").replace('"', "'")
        if cond.font == "plex":
            if not any(f.split()[-1] == "loaded" for f in read.get("plex") or []):
                out.append(f"{where}: the served IBM Plex is not loaded: {read.get('plex')}")
            if not family.startswith("'IBM Plex Sans'"):
                out.append(f"{where}: the text is not drawn in IBM Plex Sans: {family!r} at {text.get('at')}")
        elif not family.startswith("'DejaVu Sans'"):
            out.append(f"{where}: the text is not drawn in DejaVu Sans: {family!r} at {text.get('at')}")
        if cond.font_size and _px(read.get("medium")) != cond.font_size:
            out.append(f"{where}: the browser's default font size is {read.get('medium')}, not {cond.font_size}px")
        if not cond.font_size and _px(read.get("medium")) != 16:
            out.append(f"{where}: the browser's default font size is {read.get('medium')}, not the default 16px")
        if cond.css and not read.get("style"):
            out.append(f"{where}: the injected style is not in the page")
        if cond.css == SPACING_CSS:
            size = _px(text.get("size")) or 0
            for key, em in (("letter", 0.12), ("word", 0.16), ("line", 1.5)):
                got = _px(text.get(key))
                if got is None or not _close(got, em * size, 0.6):
                    out.append(f"{where}: {key} spacing {text.get(key)} on {size}px text, not {em}em")
        if cond.double_type:
            doubled = read.get("doubled") or {}
            before, after = _px(doubled.get("before")), _px(doubled.get("after"))
            if not doubled.get("rules") or before is None or after is None or not _close(after, 2 * before, 0.6):
                out.append(f"{where}: the type is not doubled: {doubled}")
            # Every role read doubled once, never twice (the review of LR1: a custom property in
            # rem was doubled by its rule and the root's 200 % alike, 4x, while the one element
            # read was right).
            for role in doubled.get("roles") or ():
                b, a = _px(role.get("before")), _px(role.get("after"))
                if b is None or a is None or not _close(a, 2 * b, 0.6):
                    out.append(f"{where}: {role.get('at')} is {role.get('after')} under the doubled type, "
                               f"not twice its {role.get('before')}")
        said, unsaid = footer_words(cond.footer)
        footer = read.get("footer")
        if footer is None:
            out.append(f"{where}: no runtime footer drawn")
        else:
            out += [f"{where}: the footer does not say {w[:40]!r}…" for w in said if w not in footer]
            out += [f"{where}: the footer says {w[:40]!r}…" for w in unsaid if w in footer]
        if cond.words:
            roles = sorted({r["role"] for r in read.get("words") or []})
            if roles != ["label", "message", "phrase"]:
                out.append(f"{where}: Chinese stand-ins put in for {roles}, not a label, a phrase and a message")
        if cond.names == "long":
            found = read.get("names") or {}
            if not found:
                out.append(f"{where}: no stretched name was served")
            out += [f"{where}: the stretched name {n!r} is not in the page" for n, ok in found.items() if not ok]
    return out


__all__ = ["BASELINE", "BASELINE_FOOTER", "BY_NAME", "CONDITIONS", "Condition", "DEJAVU_CSS", "EQUIVALENT_WINDOW",
           "FLOOR", "FOOTER_ISSUES", "FOOTER_STOPS", "FOOTER_VERSIONS", "INJECTED_STYLE", "INJECTED_TEXT",
           "LETTERS_CSS", "LONG_RATIO", "OWNER", "PILOTS", "PRODUCED", "SERVED", "SERVED_DATA", "SPACING_CSS",
           "STOOD_IN_FOOTER", "TEXT_SETTING", "TEXT_SIZE", "condition_problems", "describe", "footer_report",
           "footer_words", "stood_in_app", "stops", "stretch", "stretch_part", "viewport", "walk_options"]
