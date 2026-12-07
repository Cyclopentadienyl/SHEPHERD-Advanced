"""
Primary buttons, field labels and checkboxes stay readable (M5-2, M5-3).
=========================================================================
The dashboard's theme (Gradio's Soft) draws a primary button white on indigo-500
(4.47:1) and, on hover and when disabled, on indigo-400 (2.98:1, measured on
Run Diagnosis); a field's label chip (HPO terms, Patient ID, Workspace)
indigo-500 on indigo-100 (3.63:1); and an unchecked checkbox's border grey-100
on a grey-50 fill (1.1:1 against the panel, so the box is nearly invisible;
grey-300 on hover). The shared stylesheet (`src/webui/style.py`) sets these
colours from the dashboard's own tokens and draws a disabled primary button
grey with grey text. These tests compute the contrast (WCAG 2.x) of what each
actually gets: the stylesheet's value where it sets one, the theme's
otherwise, so removing the stylesheet's rules fails them. Text needs 4.5:1;
the checkbox's border, a control's boundary, 3:1 against its fill and against
every background a checkbox sits on (WCAG 1.4.11). The status tokens
(``--shep-status-*``, K6 decision 2) are aliases of the tag colours and read as
text on every surface a status mark sits on.

Module: tests/unit/test_webui_button_contrast.py
"""
from __future__ import annotations

import re

import pytest

gr = pytest.importorskip("gradio")

from src.webui import style  # noqa: E402

_TOKEN = re.compile(r"(--shep-[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{6})")


def _tokens() -> dict:
    return dict(_TOKEN.findall(style.SHELL_CSS))


def _block(selector: str) -> str:
    """The declarations of every rule whose whole selector is `selector`."""
    rules = re.findall(r"(?m)^" + re.escape(selector) + r"\s*\{([^}]*)\}", style.SHELL_CSS)
    return ";".join(rules)


def _resolve(value: str, tokens: dict) -> str:
    """A declared value with its ``var(--shep-*)`` aliases followed to the
    end (a token may alias another: ``--shep-label-color`` is the text's)."""
    value = value.strip().removesuffix("!important").strip()
    declared = dict(re.findall(r"(--shep-[a-z0-9-]+)\s*:\s*([^;]+);", style.SHELL_CSS))
    found = re.fullmatch(r"var\((--shep-[a-z0-9-]+)\)", value)
    while found:
        value = tokens.get(found.group(1)) or declared[found.group(1)].strip()
        found = re.fullmatch(r"var\((--shep-[a-z0-9-]+)\)", value)
    return {"white": "#ffffff", "#fff": "#ffffff"}.get(value, value)


def _theme_value(name: str) -> str:
    from src.webui.app import _dashboard_theme

    theme = _dashboard_theme()
    value = getattr(theme, name)
    while isinstance(value, str) and value.startswith("*"):
        value = getattr(theme, value[1:])
    return {"white": "#ffffff"}.get(value, value)


def _effective(variable: str) -> str:
    """What a primary button gets for one of Gradio's button variables: the
    stylesheet's value on ``.gradio-container`` if it sets one, else the
    theme's."""
    declarations = {
        name.strip(): value.strip()
        for name, _, value in (part.partition(":") for part in _block(".gradio-container").split(";"))
        if name.strip()}
    if variable in declarations:
        return _resolve(declarations[variable], _tokens())
    return _theme_value(variable.removeprefix("--").replace("-", "_"))


def _luminance(hex_colour: str) -> float:
    def channel(c: int) -> float:
        s = c / 255
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def contrast(one: str, other: str) -> float:
    a, b = sorted((_luminance(one), _luminance(other)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def test_the_themes_own_primary_button_is_below_the_threshold():
    """Why the stylesheet sets them: the theme alone fails, at rest and on hover."""
    assert contrast("#ffffff", _theme_value("button_primary_background_fill")) < 4.5
    assert contrast("#ffffff", _theme_value("button_primary_background_fill_hover")) < 3.0


@pytest.mark.parametrize("background, text", [
    ("--button-primary-background-fill", "--button-primary-text-color"),
    ("--button-primary-background-fill-hover", "--button-primary-text-color-hover"),
])
def test_a_primary_buttons_text_has_at_least_four_and_a_half_to_one(background, text):
    assert contrast(_effective(text), _effective(background)) >= 4.5


#: The one rule every disabled button follows, primary, secondary or stop (M5-3:
#: a secondary button faded by Gradio beside a grey primary one was a second
#: disabled look, and the grey one read as almost enabled).
DISABLED_BUTTONS = (".gradio-container button.primary:disabled, "
                    ".gradio-container button.secondary:disabled, "
                    ".gradio-container button.stop:disabled")


def test_a_disabled_primary_button_is_grey_with_readable_grey_text():
    """Gradio draws a disabled primary button on the hover colour at half
    opacity, and a secondary one faded; the stylesheet draws every disabled
    button the same way: grey, opaque, with its text at 4.5:1."""
    rule = _block(DISABLED_BUTTONS)
    assert rule, "one rule draws every kind of disabled button"
    declarations = {name.strip(): value for name, _, value in
                    (part.partition(":") for part in rule.split(";")) if name.strip()}
    tokens = _tokens()
    background = _resolve(declarations["background"], tokens)
    text = _resolve(declarations["color"], tokens)
    assert contrast(text, background) >= 4.5
    assert "opacity" in declarations and declarations["opacity"].strip().startswith("1")


def test_the_themes_own_label_chip_and_checkbox_border_are_below_the_threshold():
    """Why the stylesheet sets them."""
    assert contrast(_theme_value("block_title_text_color"),
                    _theme_value("block_title_background_fill")) < 4.5
    assert contrast(_theme_value("checkbox_border_color"), "#ffffff") < 3.0
    assert contrast(_theme_value("checkbox_border_color_hover"), "#ffffff") < 3.0


def test_a_components_corner_label_has_at_least_four_and_a_half_to_one_on_its_chip():
    assert contrast(_effective("--block-label-text-color"),
                    _effective("--block-label-background-fill")) >= 4.5


def test_a_field_label_is_plain_text_with_four_and_a_half_to_one_where_fields_sit():
    """The WebUI skill's §3: a field's label is plain 14 px / 600 text (the label token,
    0.875rem: 14 px at the browser's default font size, LR2h), never
    a tinted chip (the theme's own fill, `--block-title-background-fill`, is
    the indigo-100 pill the dashboard drew on every page until the ops
    round's B5): no fill, no padding, and its text at 4.5:1 on every surface
    a field sits on."""
    assert _effective("--block-title-background-fill") == "transparent"
    assert _effective("--block-title-padding") == "0"
    assert (_effective("--block-title-text-size"), _effective("--block-title-text-weight")) == (
        "0.875rem", "600")
    tokens = _tokens()
    around = {"field": _effective("--input-background-fill"), "white": "#ffffff",
              "panel": tokens["--shep-panel"], "panel-2": tokens["--shep-panel-2"],
              "page": tokens["--shep-bg"]}
    for name, colour in around.items():
        assert contrast(_effective("--block-title-text-color"), colour) >= 4.5, name


#: Level 1's one selected look: the area switch's segment and Settings.
LEVEL1_SELECTED = ('#shep-nav > .tab-wrapper > .tab-container > button[role="tab"][aria-selected="true"],\n'
                   '#shep-nav > .tab-wrapper .right-tab-group > button[role="tab"][aria-selected="true"]')


def test_a_chosen_radios_label_reads_on_its_fill_and_is_not_the_level_1_look():
    """The round's closing browser check (axe color-contrast, serious): a
    chosen radio's label (Training's Device "auto", Fine-tune's Graph
    backbone "Trained") was white on the theme's indigo-500, 4.47:1. Its fix
    (3d85531) filled it with the accent, which made it the level-1 switch's
    exact look (R-20, NEW-shell-nav-theme-1). A chosen radio is now a tinted
    option, its text the body colour (at 4.5:1 on the tint) and its border and
    dot the accent (3:1 against the tint and the panel); level 1's selected
    item alone is the accent fill with white text."""
    assert contrast(_theme_value("checkbox_label_text_color_selected"),
                    _theme_value("checkbox_label_background_fill_selected")) < 4.5
    tokens = _tokens()
    fill = _effective("--checkbox-label-background-fill-selected")
    assert contrast(_effective("--checkbox-label-text-color-selected"), fill) >= 4.5
    for cue in ("--checkbox-label-border-color-selected", "--checkbox-background-color-selected"):
        assert contrast(_effective(cue), fill) >= 3.0 and contrast(_effective(cue), "#ffffff") >= 3.0
    level1 = {name.strip(): value.strip() for name, _, value in
              (part.partition(":") for part in _block(LEVEL1_SELECTED).split(";")) if name.strip()}
    assert _resolve(level1["background"], tokens) == tokens["--shep-accent"]
    assert contrast(_resolve(level1["color"], tokens), tokens["--shep-accent"]) >= 4.5
    assert fill != tokens["--shep-accent"], "a chosen radio never takes level 1's fill"
    assert _effective("--checkbox-label-text-color-selected") != "#ffffff"


def test_the_themes_own_info_line_and_placeholder_are_below_the_threshold():
    """Why the stylesheet sets them: the theme's subdued grey."""
    assert contrast(_theme_value("block_info_text_color"), "#ffffff") < 4.5
    assert contrast(_theme_value("input_placeholder_color"), "#ffffff") < 4.5
    assert contrast(_theme_value("body_text_color_subdued"), "#ffffff") < 4.5


#: The text colours the theme draws in its subdued grey and the stylesheet
#: sets: an info= line, a placeholder, and the subdued text of an empty
#: Dropdown's input or a value not among its choices (verification of
#: fcc3dea, V-AUD-3: axe color-contrast 2.53:1 on #shep-test-model-run,
#: #ft_run, #ft_checkpoint, #shep-rs-chosen; fails on fcc3dea).
@pytest.mark.parametrize("text", ["--block-info-text-color", "--input-placeholder-color",
                                  "--body-text-color-subdued"])
def test_an_info_line_and_a_placeholder_have_four_and_a_half_to_one_where_fields_sit(text):
    """A field's info= line carries a state set at runtime (the Reference
    cohort select's facts) and a placeholder is read as a hint: both are text,
    on a field or a panel."""
    tokens = _tokens()
    around = {"field": _effective("--input-background-fill"), "white": "#ffffff",
              "panel": tokens["--shep-panel"], "panel-2": tokens["--shep-panel-2"],
              "page": tokens["--shep-bg"]}
    for name, colour in around.items():
        assert contrast(_effective(text), colour) >= 4.5, name


@pytest.mark.parametrize("border", ["--checkbox-border-color", "--checkbox-border-color-hover"])
def test_an_unchecked_checkboxs_border_shows_against_its_fill_and_every_background(border):
    tokens = _tokens()
    around = {"its fill": _effective("--checkbox-background-color"), "white": "#ffffff",
              "panel": tokens["--shep-panel"], "panel-2": tokens["--shep-panel-2"],
              "page": tokens["--shep-bg"]}
    for name, colour in around.items():
        assert contrast(_effective(border), colour) >= 3.0, name


#: Gradio 6.30's own hover rules for a checkbox and a radio (its frontend
#: stylesheet): they ignore `disabled`, so a read-only box turned the accent on
#: hover exactly like one that can be clicked.
_GRADIO_HOVER = {
    "checkbox": ".gradio-container-6-30-0 .gradio-style input[type=checkbox]:hover",
    "radio": ".gradio-container-6-30-0 .gradio-style input[type=radio]:hover",
}


def _specificity(selector: str) -> tuple:
    """(ids, classes + attributes + pseudo-classes, elements) of a selector
    without pseudo-elements; `:not(x)` counts as x."""
    ids = len(re.findall(r"#[\w-]+", selector))
    classes = (len(re.findall(r"\.[A-Za-z_][\w-]*", selector))
               + len(re.findall(r"\[[^\]]*\]", selector))
               + len([p for p in re.findall(r":([\w-]+)", selector) if p != "not"]))
    elements = len(re.findall(r"(?:^|[\s>+~])([A-Za-z][\w-]*)", selector))
    return ids, classes, elements


def _rules() -> list:
    css = re.sub(r"/\*.*?\*/", "", style.SHELL_CSS, flags=re.S)
    return [([part.strip() for part in selectors.split(",")], body)
            for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)]


@pytest.mark.parametrize("kind", ["checkbox", "radio"])
def test_a_disabled_unchecked_box_does_not_answer_hover(kind):
    """Read-only, a disabled checkbox or radio keeps its resting border and
    fill on hover (only the not-allowed cursor answers); the stylesheet's rule
    outranks Gradio's hover rule, which ignores `disabled`. A checked one is
    left to Gradio's checked look (`:not(:checked)`)."""
    from pathlib import Path

    gradio_css = "".join(path.read_text(encoding="utf-8") for path in
                         (Path(gr.__file__).parent / "templates" / "frontend").rglob("*.css"))
    assert _GRADIO_HOVER[kind] + "{border-color:var(--checkbox-border-color-hover)" in gradio_css

    selector = f".gradio-container input[type={kind}]:disabled:not(:checked):hover"
    bodies = [body for selectors, body in _rules() if selector in selectors
              and f".gradio-container input[type={kind}]:disabled:not(:checked)" in selectors]
    assert bodies, f"no rule for {selector}"
    declarations = {name.strip(): value.strip() for name, _, value in
                    (part.partition(":") for part in ";".join(bodies).split(";")) if name.strip()}
    # The same off look at rest and on hover (NEW-settings-datasets-footer-3).
    assert declarations.get("border-color") == "var(--shep-disabled-border)"
    assert declarations.get("background-color") == "var(--shep-disabled-bg)"
    assert _specificity(selector) > _specificity(_GRADIO_HOVER[kind])


# --------------------------------------------------------------------------- status tokens
#: Each status token (the WebUI skill §6; K6 decision 2), the tag class whose
#: word colour it aliases, and that tag's tint.
STATUS_TOKENS = {
    "--shep-status-ok": (".shep-tag-ok", "--shep-green-800", "--shep-green-50"),
    "--shep-status-neutral": (".shep-tag-grey", "--shep-grey-800", "--shep-grey-50"),
    "--shep-status-warn": (".shep-tag-amber", "--shep-amber-800", "--shep-amber-50"),
    "--shep-status-error": (".shep-tag-red", "--shep-red-700", "--shep-red-50"),
    "--shep-status-info": (".shep-tag-accent", "--shep-accent-text", "--shep-accent-50"),
}


def test_the_status_tokens_alias_the_tag_colours_and_read_on_every_surface():
    """The five status tokens are aliases of the colours the tags already
    draw their words in (no new hex), and each reads as text (4.5:1, so a
    mark's 3:1 holds too) on the panel, the second panel, the page and its own
    tag's tint."""
    declared = dict(re.findall(r"(--shep-status-[a-z]+)\s*:\s*([^;]+);", style.SHELL_CSS))
    assert set(declared) == set(STATUS_TOKENS)
    tokens = _tokens()
    surfaces = {name: tokens[name] for name in ("--shep-panel", "--shep-panel-2", "--shep-bg")}
    for name, (tag, alias, tint) in STATUS_TOKENS.items():
        assert declared[name].strip() == f"var({alias})", f"{name} is an alias, never a new hex"
        assert f"color: var({alias})" in _block(tag), f"{tag} draws its word in {alias}"
        colour = _resolve(declared[name], tokens)
        for where, background in {**surfaces, tint: tokens[tint]}.items():
            assert contrast(colour, background) >= 4.5, (name, where)


# --------------------------------------------------------------------------- the shared tokens (T04, UI-10)
#: Every surface a field, a tab or a mark sits on.
def _surfaces() -> dict:
    tokens = _tokens()
    return {"field": _effective("--input-background-fill"), "white": "#ffffff",
            "panel": tokens["--shep-panel"], "panel-2": tokens["--shep-panel-2"],
            "page": tokens["--shep-bg"]}


def _alias(name: str) -> str:
    """A ``--shep-*`` token's colour, through the aliases it is declared as."""
    declared = dict(re.findall(r"(--shep-[a-z0-9-]+)\s*:\s*([^;]+);", style.SHELL_CSS))
    value = declared[name].strip()
    while value.startswith("var("):
        value = declared[value[4:-1]].strip()
    return value


def test_the_themes_own_field_border_is_below_three_to_one():
    """Why the stylesheet sets it (R-8+R-51): Gradio's Soft theme draws a
    field's border 0 px wide in #f9fafb, 1.05:1 on white."""
    assert contrast(_theme_value("input_border_color"), "#ffffff") < 3.0


@pytest.mark.parametrize("variable", ["--input-border-color", "--input-border-color-hover",
                                      "--input-border-color-focus"])
def test_a_fields_border_shows_at_three_to_one_where_fields_sit(variable):
    """R-8+R-51: text, number and text-area inputs and every select (its
    wrap) have a 1 px border in the control token, at least 3:1 on every
    surface a field sits on, at rest, on hover and focused; no theme shadow
    stands in for it."""
    assert _effective("--input-border-width") == "1px"
    assert _effective("--input-shadow") == "none"
    for name, colour in _surfaces().items():
        assert contrast(_effective(variable), colour) >= 3.0, (variable, name)


def test_a_selects_wrap_and_a_bare_text_box_carry_the_field_border():
    """Gradio 6.30 draws a select's wrap in its own grey (#e5e7eb, 1.24:1) by
    a rule as specific as the stylesheet's two-class one, and a text box
    without a container (Training's Run name) with no border: the shared rule
    names both, one element more specific than Gradio's."""
    rule = [body for selectors, body in _rules()
            if "body .gradio-container .wrap:has(> .wrap-inner)" in selectors]
    assert rule and "border: var(--input-border-width) solid var(--input-border-color)" in rule[0]
    assert any("input[type=text]:not([role=combobox])" in selector
               for selectors, _ in _rules() for selector in selectors if selector.startswith("body "))


def test_a_disabled_field_is_drawn_off_and_its_words_still_read():
    """NEW-settings-datasets-footer-3: a read-only viewer's disabled select
    and checkbox looked like enabled ones. A disabled field is the disabled
    fill and border with grey words, which still read at 4.5:1, and differ
    from an enabled field's white fill and control border."""
    tokens = _tokens()
    fill, line, words = (_alias("--shep-disabled-bg"), _alias("--shep-disabled-border"),
                         _alias("--shep-disabled-text"))
    assert contrast(words, fill) >= 4.5
    assert fill != _effective("--input-background-fill") and line != _alias("--shep-control-border")
    rule = [body for selectors, body in _rules()
            if ".gradio-container input:not([type=checkbox]):not([type=radio]):disabled" in selectors]
    assert rule and "var(--shep-disabled-bg)" in rule[0] and "var(--shep-disabled-text)" in rule[0]
    assert tokens["--shep-grey-50"] == fill


@pytest.mark.parametrize("cue, surfaces", [
    ("--shep-tab-selected-line", ("--shep-panel", "--shep-tab-hover-bg")),
    ("--shep-focus-ring", ("--shep-panel", "--shep-panel-2", "--shep-bg", "--shep-accent-50")),
    ("--shep-control-border", ("--shep-panel", "--shep-panel-2", "--shep-bg")),
    ("--shep-more-mark", ("--shep-panel", "--shep-panel-2", "--shep-bg")),
])
def test_the_cues_that_identify_a_tab_or_a_control_show_at_three_to_one(cue, surfaces):
    """D01's cues (the WebUI skill's §10; hover against rest has no 3:1 rule,
    the line that shows a tab is selected, a focus ring and a control's
    border do): each is an alias of an existing colour, at least 3:1 on the
    surfaces it is drawn on. A tab under the pointer has no line of its own
    (the stage-hint package's N7: its grey line made a second tab look
    selected), so its token is gone. The chevron a cut band draws (H01, the
    owner's direction of 2026-11-28) is a non-text mark too, on the ground a
    scroll region stands on (white panels in every state surveyed)."""
    declared = dict(re.findall(r"(--shep-[a-z0-9-]+)\s*:\s*([^;]+);", style.SHELL_CSS))
    assert declared[cue].strip().startswith("var(--shep-"), "an alias, never a new hex"
    for surface in surfaces:
        assert contrast(_alias(cue), _alias(surface)) >= 3.0, (cue, surface)
    assert "--shep-tab-hover-line" not in declared


def test_the_stage_hints_words_read_at_four_and_a_half_to_one():
    """The stage hint (the stage-hint package, N2): "Stage:" in the muted
    colour and the stage in the text colour, both tokens, each at 4.5:1 on
    the research row's panel, where it is drawn."""
    hint = _block("#shep-research-nav > .tab-wrapper > .shep-stage")
    value = _block("#shep-research-nav > .tab-wrapper > .shep-stage > .shep-stage-v")
    words = [re.search(r"(?<![-\w])color:\s*var\((--shep-[a-z0-9-]+)\)", rule).group(1) for rule in (hint, value)]
    assert words == ["--shep-muted", "--shep-text"]
    assert "background: var(--shep-panel)" in _block("#shep-research-nav > .tab-wrapper")
    for token in words:
        assert contrast(_alias(token), _alias("--shep-panel")) >= 4.5, token


def test_the_header_chips_marks_are_status_tokens_and_normal_states_are_quiet():
    """R-21: the normal "Operator controls: on" was an accent pill and every
    chip a bordered 999 px pill; the dot was raw #8a909b. A chip is plain text
    by default (no fill, no border), only a state to watch is a lozenge
    (read-only amber), and the marks are the status tokens."""
    chip = _block(".shep-chip")
    assert "background: none" in chip and "border: 1px solid transparent" in chip
    assert "var(--shep-amber-50)" in _block(".shep-chip-readonly")
    assert "var(--shep-amber-800)" in _block(".shep-chip-readonly")
    assert "var(--shep-status-ok)" in _block(".shep-chip-on .shep-dot")
    dots = re.findall(r"\.shep-dot[^{]*\{([^}]*)\}", style.SHELL_CSS)
    assert dots and not any(re.search(r"#[0-9a-fA-F]{3,6}\b", body) for body in dots)
    assert "#8a909b" not in style.SHELL_CSS
