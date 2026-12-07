# LR1e: the standard test conditions as walk stops

*2026-12-07, on `wt/lr` (LR1a to LR1d done, product code `c52db25`'s, unchanged). The PLAN's §5.1 and §7
(LR1e), the owner's supplement LR-S O4, O11 and O12. Self-checked; not reviewed or accepted.*

## What was built

- `tests/fixtures/conditions.py`: every §5.1 condition (`CONDITIONS`), each one factor against the baseline, its
  windows and how it is produced; `stops()` names the condition, the window it stands for and how it was produced
  on each stop; `walk_options()` is what the walk applies; `condition_problems()` reads back what the browser did
  and lists every stop whose condition was not produced as named.
- `browser.walk_ui(condition=)` and `CONDITION_JS`: the device scale, the browser profile, the injected styles,
  the doubled type and the Chinese stand-ins, applied per walk, read back per stop (`read`). `walk_state` and
  `served_page.served_service` serve the **stood-in runtime footer** (`footer=`, default one issue) through
  `tests/fixtures/stood_in_service.py`; `conditions.stood_in_app()` does the same for a page served in-process.
- `models_states.views()`: the Models views for any run name, so long names are served as data.
- Self-tests: `tests/unit/test_webui_conditions.py` (synthetic readbacks, a usable and a broken one each; a real
  walk of first-use Training under ten conditions; the walk's words in any script).

## The conditions and how each is produced

The baseline: the served IBM Plex, asserted loaded on every stop (`plex` faces read from `document.fonts`, the
text's family read back); the one-issue stood-in footer; page zoom 100 %; Chromium; `LAYOUT_SIZES`. No stop is
ever produced by real browser zoom: Playwright cannot set it.

| Condition | Windows | Produced as | Read back |
|---|---|---|---|
| `baseline` | `LAYOUT_SIZES` | served as is | Plex loaded, default size 16 px, footer's one issue |
| `zoom-110` … `zoom-200` | 1850 × 960, 1280 × 720 | equivalent window: viewport = window / zoom, device scale = zoom | `devicePixelRatio`, `innerWidth` × `innerHeight` |
| `reflow-320` | 1280 × 720 | equivalent window: 320 × 180 at device scale 4 | as above |
| `text-200` | 1850 × 960, 1280 × 720 | browser text setting: default font size 32 px | `font-size: medium` on a probe = 32 px |
| `text-200-style` | 1850 × 960, 1280 × 720 | injected style: every declared font size (px or a custom property) doubled at its own priority, the root at 200 % | one text's size with the sheet off and on |
| `spacing` | 1850 × 960, 1280 × 720 | injected style: WCAG 1.4.12 (line 1.5, paragraphs 2em, letters 0.12em, words 0.16em) | the measured spacings of a text |
| `letters` | 1850 × 960, 1280 × 720 | injected style: letters +0.04em (an extra stress only) | the style present |
| `dejavu` | `LAYOUT_SIZES` | injected style: DejaVu Sans for the sans text, monospace as served | the text's family |
| `long-names` | `LAYOUT_SIZES` | served data: run and package names about 1.4 × as long, tails `-end` (`stretch`) | the stretched names in the page's text |
| `chinese` | `LAYOUT_SIZES` | injected text: one label, one phrase, one message of the shown page, 0.55 CJK characters a letter | the three roles put in |
| `footer-0`, `footer-2`, `footer-4` | 1850 × 960, 1280 × 720 | stood-in footer | the footer says those issues and no others |
| `dejavu-footer-4` (the crossing) | 1850 × 960, 1550 × 830, 1280 × 720 | injected style and stood-in footer | both |

**200 % text in Chromium (answered).** Playwright's Chromium headless shell ignores the profile's font size.
Chromium's full build in new headless mode (`channel: 'chromium'`), launched as a persistent context whose
`Default/Preferences` set `webkit.webprefs.default_font_size: 32`, honours it: a `font-size: medium` probe reads
32 px and `0.875rem` reads 28 px. No CDP is used. Its singleton socket needs a short temporary path, so the walk
gives the browser `TMPDIR=/tmp` when its own is longer than 48 characters. Reproduced on this host
(`evidence/lr1/LR1e/probes/prefs_probe.js`; the self-test). **Today's px font sizes do not follow it**: under
the setting every label stays 14 px (Training, Models, Datasets; the self-test asserts it). This is a known
product defect, which LR2h fixes. Until then, `text-200-style` is what tests the layout under doubled text. For
Firefox the walk sets `font.size.variable.x-western` instead; that path has not been run here, and Firefox's
text-only zoom is not something Playwright can set.

**The footer.** `FOOTER_ISSUES` uses the four issue sentences of `RUNTIME_FOOTERS`. The shared walk
(`walk_state`) no longer shows the host's own footer. Per-test stand-ins still in place:

- `test_webui_datasets_packages.RUNTIME_FOOTERS`, which moves in LR3c;
- `test_webui_runtime_settings._TWO_LINE_RUNTIME`, which moves with Settings in LR4;
- the in-process `served(create_gradio_app())` tests, which keep the host's footer until their page moves.

## The pilots walked once at base (Chromium; evidence `evidence/lr1/LR1e/pilots/`)

Every stop's condition was produced (`condition_problems` empty), with one exception: Datasets' import-many under
`chinese`. That state shows no phrase (no dimmed control with words), so only a label and a message were put in.
The check reports this and is not weakened. This was after two fixes this step found:

- the Chinese stand-ins had accumulated over stops;
- the walk read words as Latin letters only, so a phrase in Chinese was "no words" (fixed in
  `LOOK_JS`, with a self-test).

What was walked:

- **Training**, first use: 17 conditions at every window each names, 61 stops.
- **Models**: every condition on M1_foot (search, row chosen) at its first window; T1_results under the baseline,
  zoom 200 %, the reflow, doubled type and long names; G2_parent under the baseline, DejaVu Sans and the crossing
  at its three windows (28 stops).
- **Datasets › Import package…**: import-many with the box ticked, every condition at its first window, the
  crossing at three windows (20 stops).
- Compare is not in `models_states.VIEWS`; LR3b adds it.

Base findings these stops gate (gate class; known roots, fixed in the steps named):

| Finding | Where | Fixed in |
|---|---|---|
| `adjacency`: Start and Continue… with Run name between them and their words | Training, every stop | LR3a |
| `page-sideways` by 11 to 544 px | Training and Models at zoom 150 % to 200 % of 1280 × 720 and the reflow; Datasets at the reflow (the 864 px stacked floor) | LR2g |
| below the floor (1280 × 640): the document scrolls, PageDown does not move it, and the parameters region is nested in it | Training | LR2g |
| `sliver` | Training's parameters body (1366 × 768, spacing, footer-2, the crossing); Models' detail body (zoom 125 %, DejaVu, footer-4, long names, the crossing); Datasets' import body (BACKLOG 101) at the baseline, footer-0, footer-2 and long names under the fade, and at zoom 125 % under the edge cue | LR2d |
| `in-view` and `scroll-relation` | Models' Results table at zoom 200 % and doubled type: drawn past the window in no region | LR2d |
| `chain-break` | Datasets, doubled type: "3f563f74bb04 Copy" | LR2a |
| `target-size` | Models G2_parent, DejaVu: Load's phrase meets an ⓘ | LR3b |
| `help-on-page` | every Models stop; pre-existing, exempted by test_webui_models_export.py | LR3b |

- **Visual review** (reported): `reason-place` on Training; `row-height`, `sep-end` and `type-scale` on Results;
  `lead-punct` at G2_parent under the crossing at 1550 × 830 and 1280 × 720 (BACKLOG 99).
- **Not reproduced on these stops**: BACKLOG 101 under DejaVu Sans with four footer issues at 1850 × 960. The
  body's room differs from the review's host.

## The served font (O11)

Evidence: `evidence/lr1/LR1e/font-coverage.json`, read from the served files and from Chromium on this host.
How each source counts:

- the cmap: read from the four served WOFF2 files (brotli-decoded); reproduced;
- which font draws a glyph: CDP `CSS.getPlatformFontsForNode`, a record only, never a verdict; reproduced in
  Chromium 153 on this host;
- a cross-browser width check: a lower bound only, because two stacks that both fall back to the same system
  font read the same.

**The served Plex.** Each weight (400, 500, 600, 700) is a Latin subset of 230 glyphs:

- U+0020–007E and U+00A0–00FF;
- a few more: ı Œ œ, spacing modifiers, combining accents;
- – — ‘ ’ ‚ “ ” „ • … ′ ″ ‹ › ⁄ ⁴ € ™ ↑ ↓ − ∕.

**Drawn by Plex:** › … · — × the quotes • ° § ± − ↑ and U+00A0.

**Drawn by a system font here, per character, through the stack's `system-ui, sans-serif`:**

| Glyphs | Font on this host |
|---|---|
| → ✓ ▲ ▼ ▶ ◀ ○ ● ■ ↻ ≥ ≤ η ⊖ | Inter (`system-ui` resolves to Inter through fontconfig) |
| ✕ ⚙ ▸ ▾ ⬇ | DejaVu Sans (not in Inter) |
| │ ◌ | Liberation Sans |
| ⓘ | WenQuanYi Zen Hei |
| 🔒 | Noto Color Emoji |
| CJK | WenQuanYi Zen Hei |

- **U+2009** (thin space) is not in the cmap; Chromium reports Plex for it (whitespace).
- **The monospace stack** (`--shep-mono`) resolves to DejaVu Sans Mono here.
- **With Plex not loaded**, the sans text is drawn in Inter on this host. On a host without Inter it is the host's
  own fallback, so it is **inferred, not reproduced**, that a host like the review's draws DejaVu Sans.

Plex is not required to draw every glyph (LR-S O11).

## The open points of O12

Each point below has an evidence level: reproduced, inferred from the code, or still to verify.

- **The real width of `#shep-mp-detail-hd h2` at the owner's windows**: reproduced (`o12/h2.json`; G2_parent, the
  one-issue footer, `text-wrap: balance`).

  | Window | IBM Plex | DejaVu Sans |
  |---|---|---|
  | 1850 × 960 | 557.5 px, 2 lines | 566.7 px, 4 lines |
  | 1550 × 830 | 466.7 px, 4 lines | 466.7 px, 5 lines |
- **Which cause produced BACKLOG 101's 2 px disagreement**:
  - *a fade left stale*: ruled out, reproduced (`o12/101.json`). The same six slivers ("Models" 7 of 18 px above
    the edge, …) are drawn after the layout pass is made to run again (a resize event, six frames) just before
    the stop is measured.
  - *the old walk counting only the lines whose own scroller is the region*: inferred from the code only, as the
    remaining cause.
  - Either way the disagreement is moot for the walk: since LR1d its `sliver` rule judges the line by its own
    geometry under either cue, and it does not compare with the pass.
  - The cut itself, which leaves those line tops over the edge, is fixed in LR2d.
- **Where 100 (a)'s line broke**: reproduced (LR1d, `evidence/lr1/LR1d/targeted-models.json`). At X7_failed and
  M3_choices under DejaVu Sans, the line breaks after the run's unit, inside the sentence's tail ("stay here." /
  "Details ›"). The run's words, a `shep-nowrap` unit, never split, and the markup reading reports nothing.
- **Real CJK rendering**:
  - Chinese stand-ins render in WenQuanYi Zen Hei on this host (reproduced, the `chinese` stops' screenshots);
  - real translations, and hosts with other CJK fonts, are still to verify.
- **Real browser zoom**: not produced here (Playwright cannot set it). Every zoom stop is an equivalent window.
  Still to verify on a real browser.
- **Training's phrase counted as `split-group`**: not found on any Training stop of the 17 conditions, so not
  reproduced in walked states. `split-group` is visual review since LR1a.
- **Settings' lock note beside its groups**: walked for a read-only viewer at first use, at 1850 × 960,
  1366 × 768 and 1280 × 720 (`o12/settings.json`).
  - Not reproduced: no `beside` and no `split-group` finding.
  - Reported as `reason-place`: every lock phrase comes before its control.
  - Found as a gate finding at 1366 × 768 and 1280 × 720: `adjacency`. Check and Save of the training evidence
    row are not seen together with their phrase when brought into view. This is a base finding on a page that
    moves in LR4.
  - Also found at 1366 × 768: `target-size`. Display's "About torch.compile ▼" toggle is 22 px tall and meets
    "Automatic".
- **Test's note form and its body overflowing together**: inferred from the code only. No walked state opens Test's
  note form. Still to verify in LR4's Test move, at 1280 × 720 with a long note.
- **The family graph's pan**: no `scroll-relation` or sideways finding on the Models stops that draw the family view
  (M1_foot, G2_parent, in all conditions walked). Not reproduced in walked states.
- **The "."-led place lines**: no `lead-punct` finding led by "." on any pilot stop. The only ones are BACKLOG 99's
  commas. Not reproduced in walked states.

## Running the conditions

- The pilots: `evidence/lr1/LR1e/pilot_conditions.py <evidence dir> training|models|datasets [conditions]`, through
  `$SLOT`.
- Firefox, not run here, on a host with Playwright's Firefox:
  `SHEP_WALK_BROWSER=firefox python -m pytest -q -p no:cacheprovider tests/unit/test_webui_conditions.py`.
  - The text setting there uses Firefox's preferences.
  - The rule self-tests on static pages still launch Chromium.
