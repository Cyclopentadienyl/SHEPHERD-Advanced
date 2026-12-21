"""
Research › Prepare › Datasets (M5-2, UI-A): the server's workspaces, and building one.
=======================================================================================
`src/webui/components/datasets_page.py`. What these pin:

- **the server's list, through WP1's one reader** (`list_workspaces`), drawn by
  the shared renderer: 12 hex in the table, the full 64 on Copy, more digits
  when two listed fingerprints share 12;
- **the markers**: "serving reads this workspace" from the status's
  ``current_data_dir`` (by resolved directory, through the server's list),
  "same dataset as served" for another workspace with the same **full**
  fingerprint, "in your Training run bar" from this session's selection, and
  "not trainable: <why>" rows still listed;
- **no absolute path, for any request**: a path under the root is cut to the
  part inside it, a link's target outside the root and any other absolute path
  read "a path outside the workspaces root", a refused root setting is said
  without its path, and no sentence reads "the workspaces root the workspaces
  root"; the details give the path relative to the root;
- **the details**: titled "Selected workspace" (the row beside it names it),
  its origin and record in the run bar's form; the fingerprint as 12 hex with
  Copy (named with the workspace), one fact per row, the manifest's files by
  plain names behind "Manifest contents (7 files) ›", no Path row; how the
  workspace compares with the others ("Same graph build as …, another cut",
  "Same dataset as …"); the manifests are read once per refresh;
- **"no split manifest"** when the file is absent, "no readable split
  manifest" when it is there but not read;
- **long names wrap** at every size, so the "In use" column stays in view;
- **Use for training ›** sets this session's run-bar workspace and opens
  Research › Training; nothing on the server changes; a workspace that is not
  trainable cannot be used;
- **everything escaped** (a workspace may be named with markup characters);
- **the header in plain words**: "Workspaces (N)", never the tab's name again
  and never "read-only" (D8's word for a refused request); its intro defines
  nothing, the fingerprint's ⓘ is on its column and the markers' on In use;
- **one line a row** (R-36): Built (UTC), the fingerprint, Sources ("none
  (synthetic)", never "—"), Train / val on one line, In use with no input-like
  box; in a browser each row is at most 40 px at 1850 x 960;
- **its data versions** (ops round B5): the registry's versions mapped against
  the chosen workspace's graph, read by Test's reader and compared by Test's
  comparison, each by its kind, role and the measurements its data admits
  (the data side of Test's one rule), in the selected row's details; read
  once per refresh; no row carries ``aria-selected``.

Module: tests/unit/test_webui_datasets.py
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")

from src.utils.fingerprint import file_sha256  # noqa: E402
from src.webui import style  # noqa: E402
from src.webui.components import datasets_page as dsp  # noqa: E402
from src.webui.components import evaluation_import as ev  # noqa: E402
from src.webui.components import renderers as r  # noqa: E402

ODD = "<b>odd&name"


@pytest.fixture(scope="module")
def built_workspaces(tmp_path_factory):
    from tests.fixtures.registered_cohort import write_demo_workspace

    base = tmp_path_factory.mktemp("dsbuild")
    return (write_demo_workspace(base / "demo"),
            write_demo_workspace(base / "resampled", sample_seed=7))


@pytest.fixture
def root(built_workspaces, tmp_path, monkeypatch):
    demo, resampled = built_workspaces
    root = tmp_path / "root"
    root.mkdir()
    shutil.copytree(demo, root / "demo")
    shutil.copytree(demo, root / "demo_copy")
    shutil.copytree(resampled, root / "resampled")
    shutil.copytree(demo, root / ODD)
    (root / "scratch_ws").mkdir()
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    return root


def _serving(monkeypatch, data_dir):
    monkeypatch.setattr(dsp, "read_status",
                        lambda: ({"initialized": True, "current_data_dir": data_dir}, None))


def _row(html: str, name: str) -> str:
    import html as htmllib

    key = htmllib.escape(name, quote=True)
    match = re.search(rf'<tr[^>]*data-key="{re.escape(key)}".*?</tr>', html, re.S)
    assert match, name
    return match.group(0)


def test_the_list_is_the_servers_with_the_markers(root, monkeypatch):
    _serving(monkeypatch, str(root / "demo"))
    data = dsp.read_datasets()
    assert [r["name"] for r in data["rows"]] == sorted([ODD, "demo", "demo_copy", "resampled",
                                                         "scratch_ws"])
    assert data["serving"] == "demo"
    html = dsp.table_html(data, run_bar="resampled", selected="demo")
    assert "serving reads this workspace" in _row(html, "demo")
    assert "same dataset as served" in _row(html, "demo_copy")
    assert "same dataset as served" in _row(html, ODD)
    assert "in your Training run bar" in _row(html, "resampled")
    assert "same dataset" not in _row(html, "resampled")
    assert "not trainable: no split manifest" in _row(html, "scratch_ws")
    # A plain table's selected row is `aria-current`, never `aria-selected` (skill §8).
    assert 'aria-current="true"' in _row(html, "demo") and "aria-selected" not in html
    assert 'aria-current' not in _row(html, "resampled")
    fingerprint = file_sha256(root / "demo" / "split_manifest.json")
    assert f'title="{fingerprint}">{fingerprint[:12]}</code>' in _row(html, "demo")
    assert f'data-copy="{fingerprint}"' in _row(html, "demo")
    assert 'aria-label="Copy the full dataset fingerprint of demo"' in _row(html, "demo")


def test_an_unreadable_manifest_is_told_apart_from_an_absent_one(root, monkeypatch):
    _serving(monkeypatch, None)
    (root / "broken").mkdir()
    (root / "broken" / "split_manifest.json").write_text("{not json")
    data = dsp.read_datasets()
    states = {r["name"]: r["manifest"] for r in data["rows"]}
    assert states["scratch_ws"] == "absent" and states["broken"] == "unreadable"
    assert states["demo"] == "read"
    html = dsp.table_html(data, None, None)
    assert "not trainable: no readable split manifest" in _row(html, "broken")
    assert "not trainable: no split manifest" in _row(html, "scratch_ws")
    # The fingerprint and sources cells say each missing state in its own
    # words (the WebUI skill §6), never one "—" or "not verified"; one word
    # for the one cause (B0a review: the record cell said "Not read"): no
    # manifest is "Not recorded", a manifest not read "Unknown".
    from src.webui.components import renderers as r

    for name, word in (("scratch_ws", r.NOT_RECORDED), ("broken", r.UNKNOWN)):
        row = _row(html, name)
        assert row.count(r.status_mark("neutral", word)) == 2, name    # fingerprint, sources
        assert r.NO_VALUE not in row.split("shep-ds-use")[0], name
        assert "not verified" not in row and "Not read" not in row, name


def test_serving_is_matched_through_the_list_by_resolved_directory(root, monkeypatch):
    (root / "alias").symlink_to(root / "resampled", target_is_directory=True)
    _serving(monkeypatch, str(root / "resampled"))
    data = dsp.read_datasets()
    # A listed link inside the root resolves to the same directory: the first
    # listed name that resolves there is the one marked.
    assert data["serving"] in ("alias", "resampled")
    _serving(monkeypatch, "/somewhere/else")
    assert dsp.read_datasets()["serving"] is None
    monkeypatch.setattr(dsp, "read_status", lambda: (None, "the pipeline status could not be read"))
    data = dsp.read_datasets()
    assert data["serving"] is None and data["status_read"] is False
    assert "serving reads" not in dsp.table_html(data, None, None)


def test_no_absolute_path_is_shown(root, monkeypatch):
    _serving(monkeypatch, str(root / "demo"))
    data = dsp.read_datasets()
    scratch = next(r for r in data["rows"] if r["name"] == "scratch_ws")
    assert str(root) not in (scratch["not_trainable"] or "")
    page = (dsp.header_html(data) + dsp.table_html(data, None, None)
            + "".join(dsp.details_html(data, r["name"]) for r in data["rows"]))
    assert str(root) not in page and str(Path(root).resolve()) not in page
    assert dsp.redact(f"{root}/scratch_ws/split_manifest.json is missing", root) == (
        "scratch_ws/split_manifest.json is missing")
    assert dsp.redact(f"cannot list {root}", root) == "cannot list the workspaces root"
    assert dsp.redact(f"the workspaces root {root} cannot be listed", root) == (
        "the workspaces root cannot be listed")
    assert dsp.redact(f"{root}2/x and /etc/passwd and C:\\data\\ws", root) == (
        f"{dsp.OUTSIDE_PATH} and {dsp.OUTSIDE_PATH} and {dsp.OUTSIDE_PATH}")
    assert dsp.redact("train / val and and/or", root) == "train / val and and/or"


def test_a_link_outside_the_root_shows_no_absolute_path(root, tmp_path, monkeypatch):
    """A workspace that is a link to a directory outside the root: WP1 names
    its target; the page, to any request, does not."""
    away = tmp_path / "outside-mount" / "secret-place" / "bigws"
    away.mkdir(parents=True)
    (root / "big").symlink_to(away, target_is_directory=True)
    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    big = next(r for r in data["rows"] if r["name"] == "big")
    assert big["not_trainable"].startswith("big resolves outside the workspaces root, so it is")
    page = (dsp.table_html(data, None, "big") + dsp.details_html(data, "big"))
    assert str(away) not in page and "secret-place" not in page and str(tmp_path) not in page
    assert "the workspaces root the workspaces root" not in page


def test_a_refused_root_setting_is_said_without_its_path(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "secret-place" / "missing"))
    monkeypatch.setattr(dsp, "read_status", lambda: (None, "x"))
    data = dsp.read_datasets()
    assert data["rows"] == [] and data["problem"] == dsp.ROOT_REFUSED
    assert "secret-place" not in dsp.table_html(data, None, None)


def test_the_details_say_which_tasks_the_workspace_can_be_fine_tuned_for(root, monkeypatch):
    """A20 (T08, 2026-11-30; the mockup W3, H04): a built workspace's details had no task
    row, so which tasks it is ready for was seen only on Fine-tune. They say it in
    Fine-tune's words, from its own answer (`server_lists.task_readiness`)."""
    from src.api.services import server_lists

    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    row = next(x for x in data["rows"] if x["name"] == "demo")
    assert row["tasks"] == server_lists.task_readiness("demo")
    html = dsp.details_html(data, "demo")
    assert f'<dt class="shep-k">{dsp.TASKS_TITLE}</dt>' in html
    assert r.tasks_readiness_words(row["tasks"]) in _text(html)
    assert "Disease is ready." in _text(html)


def test_the_details_show_what_the_manifest_binds(root, monkeypatch):
    """R-35: on ba6e85e the details led with the full 64-hex fingerprint
    under "SHA-256 of split_manifest.json", then a bordered card inside the
    panel of seven digests under snake_case keys, then two rows of facts
    joined by " · ", and a Path row that repeated the name. Now the
    fingerprint is 12 hex with Copy (its whole value in its title and on
    Copy), one fact per row, the manifest's files by plain names behind
    "Manifest contents (7 files) ›" with no inner card, and no Path row."""
    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    html = dsp.details_html(data, "demo")
    fingerprint = file_sha256(root / "demo" / "split_manifest.json")
    assert (f'<dt class="shep-k">Dataset fingerprint</dt><dd class="shep-v"><code class="shep-fpv" '
            f'title="{fingerprint}">{fingerprint[:12]}</code>') in html
    assert f'data-copy="{fingerprint}"' in html and f">{fingerprint}<" not in html
    assert 'aria-label="Copy the full dataset fingerprint of demo"' in html
    assert "shep-card" not in html and " · " not in html
    assert "SHA-256" not in html and "split_manifest" not in html and "node_features" not in html
    manifest = re.search(r'<details class="shep-more shep-ds-manifest"><summary>Manifest contents '
                         r'\(7 files\) ›</summary>(.*?)</details>', html, re.S)
    assert manifest, html
    for label in ("Graph", "Node features", "Edge index", "Node counts", "Train samples",
                  "Val samples", "Dataset record"):
        assert re.search(rf'<dt class="shep-k">{label}</dt><dd class="shep-v"><code class="shep-fpv" '
                         rf'title="[0-9a-f]{{64}}">[0-9a-f]{{12}}</code></dd>', manifest.group(1)), label
    assert '<dt class="shep-k">Allocation seed</dt><dd class="shep-v">42</dd>' in html
    assert re.search(r'<dt class="shep-k">Diseases \(train / val\)</dt><dd class="shep-v">'
                     r'\d+ / \d+</dd>', html)
    assert '<dt class="shep-k">Feature seed</dt>' in html
    # Beside its row: no Path row (it is the name), nor what the selected row
    # shows (built, sources, samples; the skill's §1.2). Built and Sources,
    # the columns a narrow table drops, are drawn here only while it drops
    # them (`optional_html`, `PAGE_CSS`).
    optional = dsp.optional_html(next(x for x in data["rows"] if x["name"] == "demo"))
    assert optional in html
    rest = html.replace(optional, "")
    for key in ("Path", "Built (UTC)", "Sources", "Samples (train / val)"):
        assert f'<dt class="shep-k">{key}</dt>' not in rest, key
    assert re.findall(r'<dt class="shep-k">([^<]+)</dt>', optional) == ["Built (UTC)", "Sources"]
    assert "workspace root" not in html
    assert "Select a dataset" in dsp.details_html(data, None)


def test_the_details_say_how_a_workspace_compares_with_the_others(root, monkeypatch):
    """"resampled" is the same graph build as "demo" cut with another seed;
    "demo_copy" is the same dataset as "demo" (the mockup's sentence)."""
    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    html = dsp.details_html(data, "demo")
    assert ("Same dataset as <b>&lt;b&gt;odd&amp;name</b>, <b>demo_copy</b>: the same full "
            "fingerprint, so the same recorded build.") in html
    assert ("Same graph build as <b>resampled</b> (graph, tensors and record identical), "
            "another cut: the allocation seed differs, so the samples and the dataset "
            "fingerprints differ.") in html
    assert "Same graph build as" not in dsp.details_html(data, "scratch_ws")


def test_the_manifests_are_read_once_per_refresh_not_on_each_selection(root, monkeypatch):
    import src.kg.artifacts as artifacts

    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    monkeypatch.setattr(artifacts, "read_split_manifest",
                        lambda *a, **k: pytest.fail("a selection read a manifest"))
    assert '<dt class="shep-k">Allocation seed</dt><dd class="shep-v">42</dd>' in (
        dsp.details_html(data, "demo"))


def test_the_first_panel_is_titled_by_its_content_and_defines_nothing(root, monkeypatch):
    """R-30 and R-34: on ba6e85e the first panel was titled "Datasets" right
    under the selected "Datasets" tab, its intro defined the fingerprint by a
    file name ("the SHA-256 of each workspace's split manifest
    (split_manifest.json)"), a three-line footnote under the table explained
    the markers and named current_data_dir and workspace_build.json, and the
    note beside Use for training ended "Start is the gated act". Now the title
    is "Workspaces (5)", the intro one plain line, the fingerprint's ⓘ on its
    column, the markers' ⓘ on In use (no file or field name), and the note
    says what the button does."""
    from src.webui.components import help as h

    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    header = dsp.header_html(data)
    assert '<h2>Workspaces <span class="shep-muted">(5)</span></h2>' in header
    assert "Datasets" not in header and "read-only" not in header
    intro = re.search(r'<p class="shep-intro">(.*?)</p>', header).group(1)
    assert intro == dsp.INTRO and "<" not in intro
    assert "SHA-256" not in intro and "split_manifest" not in intro and "fingerprint" not in intro
    table = dsp.table_html(data, None, "demo")
    head = re.search(r"<thead>(.*?)</thead>", table).group(1)
    assert re.findall(r'data-help="([^"]+)"', head) == ["dataset-fingerprint", "datasets-in-use"]
    assert 'data-help' not in header
    # The footnote is gone; its words are the In use ⓘ's, without a file or
    # field name, within the help budget (the skill's §7).
    assert not hasattr(dsp, "FOOTNOTE")
    text = dsp.PAGE_HELP["datasets-in-use"][1]
    from tests.fixtures.review import copy_review

    copy_review("help-budget", "help text datasets-in-use", h.budget_problems(text))
    for internal in ("current_data_dir", "workspace_build", ".json", "Ref:"):
        assert internal not in text, internal
    assert "gated" not in dsp.USE_NOTE and "Start" not in dsp.USE_NOTE


def test_a_row_is_one_line_and_in_use_is_no_input_box(root, monkeypatch):
    """R-36: on ba6e85e a row was two or three lines (75 px at 1850 x 960):
    "UTC" wrapped under the date, train and val were stacked, the record's
    mark and word split, and "in your Training run bar" was a white box with
    a grey border, the look of a text field. Now the columns are Name, Built
    (UTC), Dataset fingerprint, Sources, Train / val and In use, each cell one
    line; the run-bar marker is the shared OK mark (shape and word, no box);
    "not trainable" is the run bar's grey tag; Origin and Record moved to the
    details' header. The browser test below measures the rows."""
    from src.webui.components import renderers as r

    _serving(monkeypatch, str(root / "demo"))
    data = dsp.read_datasets()
    html = dsp.table_html(data, "resampled", "demo")
    heads = [re.sub(r"<[^>]+>", "", th) for th in re.findall(r"<th[^>]*>(.*?)</th>", html)]
    assert heads == ["Name", "Built (UTC)", "Dataset fingerprint", "Sources", "Train / val", "In use"]
    row = next(x for x in data["rows"] if x["name"] == "resampled")
    built = r.built_date(row["build"])
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d", built)
    cells = _row(html, "resampled")
    # A date and its time: one unit that parts only between them (LR4p3, LR-D1).
    assert dsp.cell_html(dsp.COLUMNS[1], r.bound_html(built)) in cells and "UTC" not in cells
    assert dsp.cell_html(dsp.COLUMNS[4], "20 / 5") in cells
    assert r.status_mark("ok", "in your Training run bar") in cells
    for retired in ("shep-mark-outline", "shep-mark-grey", "shep-mark-serve-same", "shep-ds-wide",
                    "shep-ds-narrow"):
        assert retired not in html, retired
    for retired in ("shep-ds-wide", "shep-ds-narrow"):      # nor a rule of the page's own sheet
        assert retired not in dsp.PAGE_CSS, retired
    for retired in ("shep-mark-outline", "shep-mark-grey", "shep-mark-serve-same"):  # nor a shared one
        assert retired not in style.SHELL_CSS, retired
    assert "<div" not in html.split("<tbody>")[1]                     # no second line in a cell
    assert '<span class="shep-sub">same dataset as served</span>' in _row(html, "demo_copy")
    scratch = next(x for x in data["rows"] if x["name"] == "scratch_ws")
    assert r.not_trainable_chip(scratch) in _row(html, "scratch_ws")
    assert r.not_trainable_chip(scratch) in r.dataset_identity_html(scratch)   # the run bar's form


def test_origin_record_and_sources_have_one_form_and_the_details_name_no_row(
        root, monkeypatch):
    """R-53 and B51-h: on ba6e85e "synthetic" was an amber chip in the table
    and muted text in the details header, the record "● Verified" in the
    table and a green "● record verified" chip in the header and the run
    bar, Sources "—" in the table and "none (synthetic)" in the details, and
    the details header repeated the selected row's name, record and origin
    beside it. Now origin and record show once, in the details' header, by
    the run bar's own renderer; Sources is one renderer and "none
    (synthetic)" is never "—"; the header names the row by its relation."""
    from src.webui.components import renderers as r

    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    row = next(x for x in data["rows"] if x["name"] == "demo")
    table, details = dsp.table_html(data, None, "demo"), dsp.details_html(data, "demo")
    marks = r.dataset_marks_html(row)
    assert marks == r.chip("synthetic", "amber") + r.record_chip(row)
    assert marks in r.dataset_identity_html(row)                             # the run bar
    head = re.search(r'<div class="shep-panel-hd">(.*?)</div>', details).group(1)
    assert head == f"<h2>{dsp.DETAILS_TITLE}</h2>{marks}" and "demo" not in head
    assert "synthetic" not in table.replace(r.SYNTHETIC_SOURCES, "")
    for record in ("record verified", "Verified", r.record_chip(row)):
        assert record not in table, record
    for name in ("demo", "resampled", ODD):
        assert (f'<td class="shep-ds-src shep-col-opt">{r.SYNTHETIC_SOURCES}</td>'
                in _row(table, name)), name
    # The row beside it says it; the details only while the table drops the column.
    assert r.SYNTHETIC_SOURCES not in details.replace(dsp.optional_html(row), "")


def test_what_the_run_bar_marker_means_is_said_once(root, monkeypatch):
    """B51-h: on ba6e85e the page said three times what "in your Training run
    bar" means (the marker, a footnote, and the note beside Use for
    training). The note beside the button says it now; the In use ⓘ names
    the button instead."""
    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    shown = (dsp.header_html(data) + dsp.table_html(data, "demo", "demo")
             + dsp.details_html(data, "demo") + dsp.use_note_html(data, "demo"))
    assert shown.count("browser tab") == 1 and dsp.USE_NOTE in shown
    assert "nothing on the server" not in shown.lower()
    table = dsp.table_html(data, "demo", "demo")
    assert table.count("in your Training run bar") == 1                        # the marker
    bubble = dsp.PAGE_HELP["datasets-in-use"][1]
    assert "browser tab" not in bubble and "Use for training ›" in bubble


def test_long_names_wrap_at_every_size_so_in_use_stays_in_view(root, monkeypatch):
    """A long name or source list wraps in its cell at every size, so In use
    stays in view. The sweep's L7 (SW-LK3): an 11.5em floor on a Name that
    could break anywhere held 173 px for "demo" and wrapped In use ("bar"
    alone) and the headers at 1850 x 960. A name now breaks only before its
    own separators (its narrowest is its longest piece, it never reads
    hyphenated), with no floor; a source list still wraps anywhere."""
    from src.webui.components import renderers as r

    css = dsp.PAGE_CSS
    rule = next(line for line in css.splitlines() if "td.shep-ds-src" in line)
    assert "overflow-wrap: anywhere" in rule
    assert not [line for line in css.splitlines() if "td.shep-ds-name" in line and "{" in line]
    _serving(monkeypatch, None)
    table = dsp.table_html(dsp.read_datasets(), None, None)
    assert '<td class="shep-ds-name shep-w600"><span class="shep-brk"><span>demo</span></span></td>' in table
    assert r.name_pieces_html("rare-cohort_2026") == (
        '<span class="shep-brk"><span>rare</span><wbr><span><span class="shep-nowrap">-c</span>'
        'ohort</span><wbr><span>_2026</span></span>')
    assert all(line.strip().startswith(("#shep-page-datasets", "@media", "}", ""))
               for line in css.splitlines())


def test_two_fingerprints_sharing_twelve_hex_get_more_digits(root, monkeypatch):
    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    first = data["rows"][1]["dataset_fingerprint"]
    data["rows"][2]["dataset_fingerprint"] = first[:12] + "f" * 52
    html = dsp.table_html(data, None, None)
    assert f">{first[:16]}</code>" in html


def test_a_markup_name_is_escaped_everywhere(root, monkeypatch):
    _serving(monkeypatch, str(root / ODD))
    data = dsp.read_datasets()
    page = dsp.table_html(data, ODD, ODD) + dsp.details_html(data, ODD)
    assert "<b>odd" not in page and "&lt;b&gt;odd&amp;name" in page


def _page():
    from src.webui.shell import standalone_context

    with gr.Blocks() as demo:
        ctx = standalone_context(demo)
        dsp.create_datasets_page(ctx)
    fns = {fn.name: fn for fn in demo.fns.values()}
    return demo, ctx, fns


def test_use_for_training_selects_the_workspace_in_this_session_and_opens_training(
        root, monkeypatch):
    _serving(monkeypatch, None)
    _demo, ctx, fns = _page()
    use = fns["_use"]
    # Its own line (`use_note`) is among its outputs, kept as drawn: the line its progress and an
    # unexpected error are drawn in (`shell.progress_on`; LR3c).
    assert _use_outputs(use) == [ctx.training_workspace, "shep-ds-use-note", *ctx.nav_outputs]
    data = dsp.read_datasets()
    name, note, outer, inner, shown = use.fn(data, "resampled")
    assert name == "resampled" and note == gr.update() and shown == "training"
    assert outer.selected == "research" and inner.selected == "training"
    # a workspace that is not trainable is not put in the run bar
    unchanged, note, *nav = use.fn(data, "scratch_ws")
    assert unchanged == gr.update() and note == gr.update() and nav == [gr.update()] * 3


def _use_outputs(use):
    """Use for training's outputs, its own line named by its id."""
    return [getattr(block, "elem_id", None) if getattr(block, "elem_id", None) == "shep-ds-use-note"
            else block for block in use.outputs]


def test_the_page_refreshes_when_opened_and_rows_select_their_details(root, monkeypatch):
    from tests.fixtures.operator_access import operator_request

    _serving(monkeypatch, str(root / "demo"))
    demo, ctx, fns = _page()
    refresh = fns["_refresh"]
    answer = refresh.fn(None, None, dsp.WORKSPACES, None, None, False,
                        operator_request(monkeypatch))
    data, chosen, allowed, back, handed, shown = answer[:6]
    # After the six writes and the four panels of the views (Workspaces' details' place is the
    # page's one step from the place, `column_updates`; checkpoint B's B1).
    header, table, details, use, note = answer[10:15]
    assert allowed["allowed"] is True and back is None and handed is None
    assert shown == dsp.WORKSPACES
    assert chosen == data["rows"][0]["name"]
    assert '<h2>Workspaces <span class="shep-muted">(5)</span></h2>' in header
    assert "read-only" not in header and "Datasets" not in header
    assert use["interactive"] is True and dsp.USE_NOTE in note
    select = fns["_select"]

    class Event:
        _data = {"key": "scratch_ws"}

    key, back, _header, table, details, use, note, shared, *_evaluation = select.fn(
        dsp.WORKSPACES, data, chosen, None, None, allowed, None, Event())
    assert key == "scratch_ws" and back is None and use["interactive"] is False
    # Its reason once in the details: the line that says the manifest was not
    # read, not again as a "Not trainable" row.
    why = next(x for x in data["rows"] if x["name"] == "scratch_ws")["not_trainable"]
    assert "The manifest was not read" in details and details.count(why) == 1
    # Disabled, with the reason as visible text (M5-3): a cause Export… shares, said once
    # under both and naming both (`use_lines`; the owner's answer 1 (b)), Use's own line empty.
    assert r.need_words("not trainable: no split manifest") in shared and note == ""
    assert f'data-for="{dsp.USE_ID} {dsp.dp.EXPORT_ID}"' in shared and dsp.USE_NOTE not in shared

    class Forged:
        _data = {"key": "../../etc"}

    # A key no row has writes nothing: every output, the place included (checkpoint B's B1:
    # the panels are no longer a row's, `column_updates`).
    assert select.fn(dsp.WORKSPACES, data, chosen, None, None, allowed, None,
                     Forged()) == [gr.update()] * len(select.outputs) == [gr.update()] * 21


def test_the_reason_beside_use_for_training_is_escaped_and_names_no_path(root, monkeypatch):
    _serving(monkeypatch, None)
    data = {"rows": [{"name": "<b>x", "trainable": False,
                      "not_trainable": "files <i>its</i> manifest binds are missing",
                      "manifest": "read", "dataset_fingerprint": "a" * 64}]}
    note = dsp.use_note_html(data, "<b>x")
    assert "<b>" not in note and "<i>" not in note and "&lt;i&gt;its" in note
    # Disabled with no row chosen: said in the shared form (the sweep's L7, SW-LK6).
    assert r.need_words("choose a workspace in the list first") in dsp.use_note_html(data, None)


def test_nothing_listed_says_why(monkeypatch):
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
    monkeypatch.setattr(dsp, "read_status", lambda: (None, "x"))
    data = dsp.read_datasets()
    assert data["rows"] == [] and "No workspaces folder is set" in data["problem"]
    assert "No workspaces folder is set" in dsp.table_html(data, None, None)


def test_at_first_use_the_list_says_its_cause_once_with_one_next_step(monkeypatch):
    """The UI sweep of 2026-11-22 (B-07, GB10-UI-02, the owner's screenshot
    03): with no workspaces folder the list's place drew the whole server
    sentence (296 characters, the variable inside it) as a reason with its
    own left edge, 16 px off the title's, and the build command 80 px below
    it in body text. Now it is the folder's one notice (`notice_block`,
    from the setting's parts, never from its words) on the panel's content
    edge: its state and its one next step, the link to Settings › Data
    locations; the variable only under Details ›. The details and Use for
    training say a relation, never the notice again; with a folder that lists
    nothing, the list's own words and its one next step, New workspace…
    (the Datasets round, T06: the command-line build words are retired, the
    GUI builds; INTERFACE_SPEC §5.6)."""
    from src.webui.components import renderers as r
    from src.webui.components.workspaces import notice_view
    from src.config.server_settings import WORKSPACES_ROOT_NOTICE

    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
    monkeypatch.setattr(dsp, "read_status", lambda: (None, "x"))
    data = dsp.read_datasets()
    assert data["notice"] == notice_view(WORKSPACES_ROOT_NOTICE)
    table = dsp.table_html(data, None, None)
    assert table == f'<div class="shep-ds-empty">{r.notice_block(data["notice"])}</div>'
    assert table.count('data-notice="workspaces_root"') == 1
    # One next step: the notice's link, no numbered list and no command (a token only under
    # its Details, the variable and the suggested folder).
    assert "shep-nb-steps" not in table
    assert "shep-tok" not in re.sub(r"<details.*?</details>", "", table, flags=re.S)
    assert table.count("data-shep-go=") == 1
    assert 'data-shep-go="settings" data-shep-focus="shep-dl"' in table
    lead = table
    # Only under Details (R-DETAILS: its "Details ›" closes the lead's line, its rows under it).
    assert "<details" in lead
    assert "SHEPHERD_" not in re.sub(r"<details.*?</details>|<[^>]+>", "", lead, flags=re.S)
    # Said once: the details and the button relate to it.
    screen = (dsp.header_html(data) + table + dsp.details_html(data, None)
              + dsp.use_note_html(data, None))
    assert screen.count("data-notice=") == 1 and screen.count("No workspaces folder is set.") == 1
    note = dsp.use_note_html(data, None)
    # One line for the cause Use for training › and Export… share (SPEC E.4, lane P5-D).
    assert note == r.phrase_line(data["notice"], control=f"{dsp.USE_ID} {dsp.dp.EXPORT_ID}")
    assert 'data-notice-rel="workspaces_root"' in note
    assert dsp.DETAILS_NONE in dsp.details_html(data, None)
    assert dsp.DETAILS_SELECT not in dsp.details_html(data, None)
    # A folder set that lists no workspace: its own words and its one next step, no notice.
    empty = {"rows": [], "notice": None, "problem": None}
    said = dsp.table_html(empty, None, None)
    assert dsp.NO_WORKSPACE_YET in said and r.e(dsp.BUILD_NEXT) in said
    assert "New workspace" in dsp.BUILD_NEXT and "shep-tok" not in said
    assert "data-notice" not in said and said.startswith('<div class="shep-ds-empty">')
    assert r.need_words("no workspace is listed yet") in dsp.use_note_html(empty, None)
    assert 'class="shep-reason"' in dsp.use_note_html(empty, None)
    # A folder set and not usable: its notice alone (the folder comes first, no build step).
    refused = {**data["notice"], "kind": "error", "summary": "The workspaces folder cannot be used."}
    assert "shep-nb-steps" not in dsp.table_html({"rows": [], "notice": refused}, None, None)
    # On the panel's content edge, as the title and the intro are.
    css = " ".join(dsp.PAGE_CSS.split())
    assert f"{dsp._PAGE} .shep-ds-empty {{ padding: var(--shep-space-2) var(--shep-inset) " in css


def test_the_model_lists_workspace_select_reads_the_same_list_the_same_way(root, monkeypatch):
    """One reader for every page that shows a workspace: the model list's
    select says "no split manifest" as Datasets does, and no reason holds an
    absolute path there either."""
    from src.webui.components import model_list as ml
    from tests.fixtures.operator_access import operator_request

    monkeypatch.setattr(ml, "read_status", lambda: (None, "x"))
    listing = ml.list_models(None, operator_request(monkeypatch))
    states = {w["name"]: w["manifest"] for w in listing["workspaces"]}
    assert states["scratch_ws"] == "absent" and states["demo"] == "read"
    from src.webui.components.renderers import workspace_choices

    labels = {name: label for label, name in workspace_choices(listing["workspaces"])}
    assert labels["scratch_ws"] == "scratch_ws · no split manifest"
    assert str(root) not in repr(listing["workspaces"])


def test_the_placeholder_script_is_retired_and_no_shipped_text_sends_an_operator_to_it():
    """K7 (X2): the empty ``scripts/preprocess_data.py`` placeholder is deleted.
    The guard stays: the dashboard, the scripts and both deployment guides never
    tell anyone to run it."""
    repo = Path(__file__).resolve().parents[2]
    assert not (repo / "scripts" / "preprocess_data.py").exists()
    places = [*(repo / "src").rglob("*.py"), *(repo / "scripts").rglob("*.py"),
              repo / "deployment-guide.md", repo / "deployment-guide.en.md"]
    naming = [str(p.relative_to(repo)) for p in places
              if "preprocess_data.py" in p.read_text(encoding="utf-8")]
    assert naming == []


def test_a_spaced_path_outside_the_root_is_replaced_whole(root):
    """SECURITY-4, on the Datasets wording: nothing of the path's tail."""
    out = dsp.redact("cannot read /mnt/clinic share/MRN 0012345/split_manifest.json now", root)
    assert out == f"cannot read {dsp.OUTSIDE_PATH} now"
    assert dsp.redact(f"{root}/my ws/split_manifest.json is missing", root) == (
        "my ws/split_manifest.json is missing")


def test_the_training_popover_and_datasets_show_one_details_body(root, monkeypatch):
    """M5-3 review ARCH-4: Training kept its own copy of the details markup
    (and imported the Datasets page for the manifest's facts); the copies
    already differed (Datasets said the disease counts, Training did not).
    Both now show the one body (`renderers.dataset_details_html`)."""
    from src.webui.components import renderers as r
    from src.webui.components import training_console as tc

    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    row = next(x for x in data["rows"] if x["name"] == "demo")
    body = r.dataset_details_html(row, row["facts"], problem=row["facts_problem"])
    assert "Diseases (train / val)" in body and "Manifest contents (7 files)" in body
    assert body in dsp.details_html(data, "demo")
    state = tc.workspace_state("demo")
    assert state["facts"] == row["facts"]
    popover = r.dataset_details_html(state["row"], state["facts"], popover=True)
    assert popover in tc.details_html(state)
    assert body == r.dataset_details_html(state["row"], state["facts"])
    # The one body, by where it stands: a popover, which stands alone, says
    # what Datasets' row shows beside its details, and lists the manifest's
    # files open (no disclosure inside a popover, the skill's §1.5) in the
    # same list.
    for key in ("Built (UTC)", "Sources", "Samples (train / val)"):
        assert f'<dt class="shep-k">{key}</dt>' in popover and key not in body, key
    assert "<details" not in popover and "<details" in body
    files = re.search(r'<dl class="shep-kv shep-kv-2">.*?</dl>', body, re.S).group(0)
    assert files in popover


def test_no_page_reaches_into_another_page_or_the_renderers_private_names():
    """The page contract (`src/webui/shell.py`): a page reaches nothing of
    another page; shared pieces live in renderers.py and workspaces.py. **The
    one exception, recorded in the contract**: Fine-tune is Training's second
    form (README §1) and uses training_console's public training-form pieces
    (as ``tc``), and no other page (K6 closing review: the guard did not check
    finetune_page at all)."""
    import ast

    from src.webui import shell

    pages = {"datasets_page", "diagnosis_panel", "training_console", "finetune_page",
             "test_page", "models_page", "runtime_settings"}
    allowed = {"finetune_page": {"training_console"}}
    assert "Fine-tune is Training's second form" in " ".join(shell.__doc__.split())
    folder = Path(dsp.__file__).parent
    for page in sorted(pages):
        source = (folder / f"{page}.py").read_text(encoding="utf-8")
        reached = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = {node.module.rsplit(".", 1)[-1], *(a.name for a in node.names)}
                reached |= names & (pages - {page})
            if isinstance(node, ast.Attribute) and node.attr.startswith("_") \
                    and isinstance(node.value, ast.Name) and node.value.id in ("r", "tc"):
                raise AssertionError(f"{page} uses {node.value.id}.{node.attr}")
        assert reached <= allowed.get(page, set()), (page, reached)
    assert "from src.webui.components import training_console as tc" in (
        folder / "finetune_page.py").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- data versions
@pytest.fixture
def registry(root, tmp_path, monkeypatch):
    """A registry holding a supplied cohort mapped against "demo"'s graph (and
    so against every listed workspace with the same graph and record) and the
    demo's generated validation split, through the importer's two steps."""
    from src.evaluation.cohort_registry import commit_import, prepare_generated_import
    from tests.fixtures.registered_cohort import graph_source_cases, import_version, write_source

    registry = tmp_path / "registry"
    registry.mkdir()
    import_version(registry, root / "demo",
                   write_source(tmp_path / "cases.json", graph_source_cases(root / "demo")),
                   label="ref-demo", role="demo")
    plan = prepare_generated_import(registry, root / "demo", "gen-val", "val")
    commit_import(plan, registry, plan.preview_id)
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))
    return registry


def test_the_details_list_the_versions_test_reads_by_the_same_comparison(
        root, registry, monkeypatch):
    """The versions under a workspace are the registry's, as Test lists them
    (`server_lists.list_cohort_versions`), bound to its graph by the one
    comparison Test and Diagnosis use (`workspace_binding`, `binding_state`),
    never a second registry or reader."""
    from src.api.services.server_lists import list_cohort_versions
    from src.webui.components.workspaces import (
        binding_state,
        read_workspaces,
        version_row,
        workspace_binding,
    )

    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    listed = read_workspaces()
    versions = [version_row(item) for item in list_cohort_versions(contents=True).items]
    assert [v["label"] for v in data["versions"]] == [v["label"] for v in versions]
    for row in listed["rows"]:
        mine = next(x for x in data["rows"] if x["name"] == row["name"])["versions"]
        if row["manifest"] != "read":
            assert mine["bound"] == [] and mine["problem"], row["name"]
            continue
        binding = workspace_binding(listed["directories"][row["name"]], row)
        assert mine["bound"] == [v["label"] for v in versions
                                 if binding_state(v, binding)[0] == "bound"], row["name"]
    html = dsp.details_html(data, "demo")
    assert "Data versions <span class=\"shep-muted\">(2)</span>" in html
    # Said once on the page (G11): the count here, each version in Evaluation data.
    assert "2 versions are mapped against this workspace’s graph. " + dsp.VERSIONS_THERE in html
    assert ">ref-demo<" not in html and "<table" not in html.split("Data versions", 1)[1]
    listed = ev.versions_table_html(data, "demo", None)
    assert "aria-selected" not in listed + dsp.table_html(data, None, "demo")
    # The version's label is kept whole (`renderers.whole_words`): its line breaks
    # only at a space, never at its own hyphen (the L6 check: "demo-" / "test-1").
    unit = '<span class="shep-unit"><span class="shep-brk">'
    supplied = re.search(r'<tr[^>]*data-key="ref-demo"[^>]*><td[^>]*>' + re.escape(unit)
                         + r'<span>ref</span>.*?</tr>', listed, re.S).group(0)
    assert "Supplied cohort version" in supplied and "<span>demo</span></code>" in supplied
    generated = re.search(r'<tr[^>]*data-key="gen-val"[^>]*><td[^>]*>' + re.escape(unit)
                          + r'<span>gen</span>.*?</tr>', listed, re.S).group(0)
    assert "Generated split" in generated and "<span>val</span></code>" in generated
    # Not mapped against its graph's record: "scratch_ws" has no manifest.
    assert "Not checked against the registry" in dsp.details_html(data, "scratch_ws")


def test_a_row_outside_the_root_is_not_checked_for_its_own_reason(
        root, registry, tmp_path, monkeypatch):
    """B5 review: a listed name that resolves outside the root has no
    directory, and its versions block said Test's words for an empty select,
    "no workspace is chosen", on the row that is chosen. It says the row's
    own reason, without a path."""
    away = tmp_path / "outside-mount" / "linked"
    shutil.copytree(root / "demo", away)
    (root / "linked_out").symlink_to(away, target_is_directory=True)
    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    row = next(x for x in data["rows"] if x["name"] == "linked_out")
    assert row["manifest"] == "not_checked"
    assert row["versions"]["problem"] == row["not_trainable"].rstrip(". ")
    html = dsp.details_html(data, "linked_out")
    assert "no workspace is chosen" not in html
    assert ("Not checked against the registry: linked_out resolves outside the workspaces "
            "root, so it is") in html
    assert str(away) not in html and "outside-mount" not in html


def test_the_versions_not_listed_under_a_workspace_are_counted_by_why(
        root, registry, tmp_path, monkeypatch):
    """The comparison's other answers are counted under the table: a version
    mapped against another graph (another graph export of the same graph),
    one whose kept files changed after its import (one byte of its
    samples.json: UI-12, B72-T3) and one that cannot be read (an interrupted
    import), never listed as bound and never dropped unsaid."""
    from tests.fixtures.registered_cohort import (
        DEFAULT_FEATURE_SEED,
        graph_source_cases,
        import_version,
        write_demo_workspace,
        write_source,
    )

    other = write_demo_workspace(tmp_path / "other-export",
                                 feature_seed=DEFAULT_FEATURE_SEED + 1)
    import_version(registry, other,
                   write_source(tmp_path / "other.json", graph_source_cases(other)),
                   label="ref-other", role="demo")
    import_version(registry, root / "demo",
                   write_source(tmp_path / "changed.json", graph_source_cases(root / "demo")),
                   label="ref-changed", role="demo")
    samples = registry / "versions" / "ref-changed" / "samples.json"
    data = bytearray(samples.read_bytes())
    data[len(data) // 2] ^= 0x01
    samples.write_bytes(bytes(data))
    (registry / "versions" / "broken-import").mkdir()
    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    assert {v["label"] for v in data["versions"]} == {
        "broken-import", "gen-val", "ref-changed", "ref-demo", "ref-other"}
    mine = next(x for x in data["rows"] if x["name"] == "demo")["versions"]
    assert mine == {"bound": ["gen-val", "ref-demo"], "another": 1, "changed": 1,
                    "unknown": 1, "problem": None}
    html = dsp.details_html(data, "demo")
    assert 'Data versions <span class="shep-muted">(2)</span>' in html
    assert ('<p class="shep-sub">Not listed here: 1 version mapped against another graph, '
            "1 whose files changed after the import, 1 that cannot be read or checked "
            "now.</p>") in html
    listed = ev.versions_table_html(data, "demo", None)
    assert "Not listed here: 1 mapped against another graph, 1 whose files changed" in listed
    for page in (html, listed):
        assert ">ref-other<" not in page and ">broken-import<" not in page
        assert ">ref-changed<" not in page


def test_each_version_says_the_measurements_its_data_admits_by_tests_rule(
        root, registry, monkeypatch):
    """What a version admits is the data side of Test's one rule
    (`protocols.inputs_refusal`): a measurement offered with no reason, and
    one that measures its kind but not its data with that reason, one click
    away; one that measures another kind is not named."""
    from src.evaluation import protocols
    from src.evaluation.caveats import MEASUREMENT_NAMES

    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    for version in data["versions"]:
        admitted, refused = r.admitted_measurements(version)
        kind, counts = version["kind"], version["counts"]
        assert admitted == [MEASUREMENT_NAMES[n] for n in protocols.names()
                            if protocols.inputs_refusal(n, kind, counts) is None]
        assert [why for _name, why in refused] == [
            protocols.inputs_refusal(n, kind, counts) for n in protocols.names()
            if protocols.inputs_refusal(n, kind, counts) is not None
            and kind in protocols.PROTOCOLS[n].data_kinds]
        assert "KG link prediction" not in admitted + [name for name, _ in refused]
    # Said in the chosen version's details, Evaluation data's (G11: one rendering).
    supplied = ev.details_html(data, "demo", "ref-demo").split("Measures", 1)[1]
    assert supplied.startswith('</dt><dd class="shep-v">Disease<details'), supplied[:80]
    label = re.search(r"<summary>(.*?)</summary>", supplied).group(1)
    assert re.sub(r"<[^>]+>", "", label) == "Not admitted: Gene, Patients-like-me\u00a0›"
    # A name never breaks at its own hyphen; the chevron never stands alone (SW-LK3): it is
    # inside the name's unit, after a no-break space (LR2a).
    assert label.endswith('<span><span class="shep-nowrap">-m</span>e\u00a0›</span></span></span>')
    assert label.count('<span class="shep-unit">') == 1
    assert "lists no causal genes" in supplied


def test_the_registry_is_read_once_per_refresh_and_its_absence_is_said(
        root, registry, monkeypatch):
    from src.api.services import server_lists

    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    monkeypatch.setattr(server_lists, "list_cohort_versions",
                        lambda *a, **k: pytest.fail("a selection read the registry"))
    assert "(2)" in dsp.details_html(data, "demo")
    assert "ref-demo" in ev.versions_table_html(data, "demo", None) + ev.details_html(
        data, "demo", "ref-demo")
    monkeypatch.undo()
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(root))
    monkeypatch.delenv("SHEPHERD_REGISTRY", raising=False)
    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    html = dsp.details_html(data, "demo")
    # The registry's notice (`notice_block`), said once, here: the workspaces
    # folder is set, so its link is this screen's one link to Data locations.
    from src.webui.components import renderers as r

    assert data["registry_notice"]["key"] == "registry" and data["notice"] is None
    versions = html.split("Data versions", 1)[1]
    assert r.notice_block(data["registry_notice"]) in versions
    assert 'data-notice="registry"' in versions and "No results registry is set." in versions
    assert "<table" not in versions and "No registry is listed" not in versions
    # With the workspaces folder's notice on the screen too, no second link.
    both = {**data, "notice": {"key": "workspaces_root"}}
    assert "data-shep-go" not in dsp.versions_html(both, data["rows"][0])


def test_a_workspace_no_version_was_mapped_against_says_where_versions_come_from(
        root, tmp_path, monkeypatch):
    registry = tmp_path / "empty-registry"
    registry.mkdir()
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))
    _serving(monkeypatch, None)
    data = dsp.read_datasets()
    html = dsp.details_html(data, "demo")
    assert dsp.NO_VERSION_YET in html and "Evaluation data" in html
    # The retired pointers to Test's drawer and the command line (N01).
    assert "Import a new version" not in html and "import_cohort.py" not in html


# --------------------------------------------------------------------------- in a browser
#: Research › Datasets in a browser at the owner's window (1850 x 960), then
#: narrow (1440 x 1600): a row chosen and put in the Training run bar ("Use for
#: training ›", then back), each step waited for by what it draws (the row's
#: `aria-current`, the Training tab selected, the marker drawn) and the page's
#: queue idle (`QUEUE_JS`), never by a fixed time.
_DATASETS_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await chromium.launch();
  const out = {};
  for (const [w, h] of [[1850, 960], [1440, 1600]]) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h } })).newPage();
    await page.addInitScript(QUEUE_JS);
    const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.inflight === 0
      && window.__shepQueue.joins.every((j) => j.event_id !== null), null, { timeout: 60000 });
    await page.goto(process.argv[2], { waitUntil: 'load' });
    await page.waitForSelector('#shep-tab-research-button', { timeout: 60000 });
    await idle();
    await page.click('#shep-tab-research-button');
    await page.click('#shep-page-datasets-button');
    await page.waitForSelector('#shep-ds-table tr[data-key="demo"]', { timeout: 60000 });
    await idle();
    // The name cell: a click on the row's Copy copies, it does not select.
    await page.click('#shep-ds-table tr[data-key="demo"] td:first-child');
    await page.waitForSelector('#shep-ds-table tr[data-key="demo"][aria-current="true"]');
    await idle();
    await page.waitForFunction(() => !document.querySelector('#shep-ds-use').disabled);
    await page.click('#shep-ds-use');
    await page.waitForSelector('#shep-page-training-button[aria-selected="true"]');
    await idle();
    await page.click('#shep-page-datasets-button');
    await page.waitForFunction(() => {
      const cell = document.querySelector('#shep-ds-table tr[data-key="demo"] td.shep-ds-use');
      return !!cell && cell.textContent.includes('in your Training run bar');
    }, null, { timeout: 60000 });
    await idle();
    out[w] = await page.evaluate(() => {
      const drawn = (e) => e.getClientRects().length > 0;
      const text = document.getElementById('shep-page-datasets').innerText;
      const boxes = [...document.querySelectorAll('#shep-ds-table td.shep-ds-use *')].filter((e) => {
        const cs = getComputedStyle(e);
        return drawn(e) && cs.backgroundColor === 'rgb(255, 255, 255)' && parseFloat(cs.borderTopWidth) > 0;
      }).map((e) => e.textContent);
      const head = document.querySelector('#shep-ds-details .shep-panel-hd');
      const sx = document.scrollingElement;
      return {
        rows: [...document.querySelectorAll('#shep-ds-table tr[data-key]')].map((tr) =>
          [tr.getAttribute('data-key'), tr.getBoundingClientRect().height]),
        boxes,
        title: document.querySelector('#shep-ds-header h2').innerText,
        tab: document.querySelector('#shep-page-datasets-button').innerText.trim(),
        head: head.innerText,
        tabMeaning: text.split('browser tab').length - 1,
        hex64: (text.match(/\b[0-9a-f]{64}\b/g) || []).length,
        cards: [...document.querySelectorAll('#shep-ds-details .shep-card')].filter(drawn).length,
        sideways: sx.scrollWidth - sx.clientWidth,
      };
    });
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_in_a_browser_rows_are_one_line_and_each_fact_is_said_once(root, tmp_path, monkeypatch):
    """R-36, R-30, R-35 and B51-h as the dashboard draws them (Node and
    Playwright, skipped without). On ba6e85e at 1850 x 960 a row was 62 to
    75 px, "in your Training run bar" a white box with a grey border, the
    first panel titled "Datasets" under the "Datasets" tab, the details
    header "demo ● record verified synthetic" beside the selected row, the
    full 64-hex fingerprint in a bordered card's panel, and what the run-bar
    marker means said three times. Now every row is at most 40 px, no In use
    mark is a white bordered box, the title is "Workspaces (5)", the details
    header names no row, no 64 hex and no inner card are drawn, the marker's
    meaning is said once, and the page never scrolls sideways (narrow
    too)."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    _serving(monkeypatch, None)
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_DATASETS_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")])
    wide = seen["1850"]
    assert len(wide["rows"]) == 5 and all(h <= 40 for _key, h in wide["rows"]), wide["rows"]
    for width, facts in seen.items():
        assert facts["boxes"] == [], (width, facts["boxes"])
        assert facts["title"] == "Workspaces (5)" and facts["tab"] not in facts["title"], width
        assert facts["head"].startswith(dsp.DETAILS_TITLE) and "demo" not in facts["head"], width
        assert facts["hex64"] == 0 and facts["cards"] == 0, width
        assert facts["tabMeaning"] == 1, width
        assert facts["sideways"] == 0, width


#: Datasets swept by window width (``__FLOOR_W__`` to 1700 px in 20 px steps), each step's facts:
#: the arrangement, the list's whole table at its narrowest (``need``), the room its box gives
#: (``room``) and the width the details hold beyond their own minimum (``spare``), the form drawn
#: (``narrow``), its sideways overflow, the optional columns drawn and whether the details say
#: them. Then the switch between the two forms in one-pixel steps (``edge``), and at the last of
#: those windows that draws the narrow form, the whole table set a fraction wider than the most
#: room the list can have (``fraction``: its first column's cells' padding changed so that
#: ``need`` is ``room + spare`` and 0.21875 px, the external review of ffb1483's 860.21875
#: against 860), the stand-in taken off after. Then, at the narrowest window side by side, a row
#: chosen (``picked``).
_SWITCH_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 } })).newPage();
  await page.addInitScript(QUEUE_JS);
  const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.inflight === 0
    && window.__shepQueue.joins.every((j) => j.event_id !== null), null, { timeout: 60000 });
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForSelector('#shep-tab-research-button', { timeout: 60000 });
  await idle();
  await page.click('#shep-tab-research-button');
  await page.click('#shep-page-datasets-button');
  await page.waitForSelector('#shep-ds-table tr[data-key="demo"]', { timeout: 60000 });
  await idle();
  const frames = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const facts = (w) => page.evaluate((w) => {
    const drawn = (e) => !!e && e.getClientRects().length > 0;
    const wrap = document.querySelector('#shep-ds-table .shep-tbl-wrap');
    const main = document.querySelector('.shep-ds-main').getBoundingClientRect();
    const details = document.querySelector('.shep-ds-details'), det = details.getBoundingClientRect();
    // The table's wide form at its narrowest (its marks taken off for the measure, as the shell's
    // fit measures it), the room its box gives, and the width the details hold beyond their own
    // minimum (what they could give the list).
    const table = wrap.querySelector('table'), marks = ['data-shep-narrow', 'data-shep-roomy'].filter((a) => wrap.hasAttribute(a));
    marks.forEach((a) => wrap.removeAttribute(a));
    const kept = table.getAttribute('style');
    table.setAttribute('style', 'position:absolute !important;visibility:hidden !important;width:min-content !important;'
      + 'min-width:0 !important;max-width:none !important;display:table !important;');
    const need = table.getBoundingClientRect().width;
    if (kept === null) { table.removeAttribute('style'); } else { table.setAttribute('style', kept); }
    marks.forEach((a) => wrap.setAttribute(a, ''));
    const ws = getComputedStyle(wrap), room = wrap.clientWidth - parseFloat(ws.paddingLeft) - parseFloat(ws.paddingRight);
    // The same room in fractions of a pixel (the box's own width less its borders, its scrollbar
    // and its padding; its client width is rounded to a whole pixel), and how far the table drawn
    // runs past it (over 0: cut, which the box's whole-pixel scroll width need not show).
    const bl = parseFloat(ws.borderLeftWidth), br = parseFloat(ws.borderRightWidth);
    const inner = wrap.getBoundingClientRect().width - bl - br - (wrap.offsetWidth - wrap.clientWidth - bl - br)
      - parseFloat(ws.paddingLeft) - parseFloat(ws.paddingRight);
    const past = table.getBoundingClientRect().width - inner;
    const spare = det.width - parseFloat(getComputedStyle(details).getPropertyValue('--shep-panel-min'));
    return { w, layout: document.documentElement.getAttribute('data-shep-layout'), need, room, inner, past, spare,
             mark: [...wrap.querySelectorAll('.shep-mark')].filter(drawn).map((m) => m.getClientRects().length),
             over: wrap.scrollWidth - wrap.clientWidth, narrow: wrap.hasAttribute('data-shep-narrow'),
             optional: [...wrap.querySelectorAll('.shep-col-opt')].filter(drawn).length,
             optkv: drawn(document.querySelector('#shep-ds-details .shep-ds-optkv')),
             beside: Math.abs(main.top - det.top) < 1 && det.left >= main.right };
  }, w);
  // The whole table set `more` px wider (its first column's cells' padding changed by that), the
  // shell's pass run; and put back.
  const cells = '#shep-ds-table table tr > :first-child';
  const widen = async (more) => {
    await page.evaluate(([cells, more]) => {
      window.__kept = new Map();
      for (const c of document.querySelectorAll(cells)) {
        window.__kept.set(c, c.getAttribute('style'));
        c.style.setProperty('padding-right', (parseFloat(getComputedStyle(c).paddingRight) + more) + 'px', 'important');
      }
      window.ShepShell.layOut();
    }, [cells, more]);
    await frames(); await page.evaluate(() => window.ShepShell.layOut()); await frames();
  };
  const putBack = async () => {
    await page.evaluate(() => {
      for (const [c, kept] of window.__kept) { if (kept === null) { c.removeAttribute('style'); } else { c.setAttribute('style', kept); } }
      window.ShepShell.layOut();
    });
    await frames();
  };
  const out = { sweep: [], edge: [], fraction: null, wider: [] };
  for (let w = __FLOOR_W__; w <= 1700; w += 20) {
    await page.setViewportSize({ width: w, height: 960 });
    // The shell lays the page out in the frame after a resize (`update`): two frames on, it has.
    await frames();
    out.sweep.push(await facts(w));
  }
  // The switch between the two forms, one pixel at a time.
  const lastNarrow = [...out.sweep].reverse().find((s) => s.narrow);
  const firstWhole = lastNarrow && out.sweep.find((s) => !s.narrow && s.w > lastNarrow.w);
  if (firstWhole) {
    for (let w = lastNarrow.w; w <= firstWhole.w; w += 1) {
      await page.setViewportSize({ width: w, height: 960 });
      await frames();
      out.edge.push(await facts(w));
    }
    // At the last window that draws the narrow form, the whole table set a fraction over the
    // most room the list can have, then put back.
    const at = [...out.edge].reverse().find((s) => s.narrow);
    if (at) {
      await page.setViewportSize({ width: at.w, height: 960 });
      await frames();
      const now = await facts(at.w);
      await widen(now.inner + now.spare - now.need + 0.21875);
      out.fraction = await facts(at.w);
      await putBack();
    }
    // And from the whole form: at the first windows of the scan that draw the whole table, the
    // table set from a fraction of a pixel to half of one over the most room the list can have
    // (that room in fractions, as the table is laid out in it), each then put back.
    for (const whole of out.edge.filter((s) => !s.narrow).slice(0, 3)) {
      for (const by of [1 / 64, 0.25, 0.5]) {
        await page.setViewportSize({ width: whole.w, height: 960 });
        await frames();
        const now = await facts(whole.w);
        await widen(now.inner + now.spare - now.need + by);
        out.wider.push({ by, ...(await facts(whole.w)) });
        await putBack();
      }
    }
  }
  // At the narrowest window that sets the page side by side, a row still opens its details.
  const first = out.sweep.find((s) => s.layout === 'side');
  if (first) {
    await page.setViewportSize({ width: first.w, height: 960 });
    await frames();
    await page.click('#shep-ds-table tr[data-key="resampled"] td:first-child');
    await page.waitForSelector('#shep-ds-table tr[data-key="resampled"][aria-current="true"]');
    await idle();
    await frames();
    out.picked = { ...(await facts(first.w)),
      head: await page.evaluate(() => document.querySelector('#shep-ds-details .shep-panel-hd h2').innerText),
      fingerprint: await page.evaluate(() => !!document.querySelector('#shep-ds-details .shep-fpv')) };
  }
  console.log(JSON.stringify(out));
  await browser.close();
})();
"""


#: Up to this under the most room the list can have, a table may be drawn whole or narrow (px):
#: the shell asks for a wide form's width in whole pixels (`shell.py`'s `want`, `Math.ceil`) while
#: the widths it compares are fractions of one, so just under that room either form is right.
#: Over it, only the narrow form is.
_FORM_BAND = 1


def test_in_a_browser_the_page_sits_side_by_side_from_the_narrow_tables_minimum(
        root, tmp_path, monkeypatch):
    """The layout rule puts Datasets side by side when its panels' minimum
    widths fit (`--shep-panel-min`). Before the UI sweep of 2026-11-22 the
    list's minimum was its whole six-column table's (912 px, whatever the
    list held: an empty list too), so the page stacked below about 1460 px of
    window (the owner's 1366 and 1280 laptops), and above it the table never
    scrolled sideways only because the minimum reserved all of it. Now the
    list's panel keeps the table with its optional columns dropped (Built,
    Sources; the shell's fit drops them while the whole table does not fit,
    and the selected row's details say them then). Swept from the display
    floor's width up (below it the page is drawn as at it; the switch lies
    there now): side by side at every width, the two panels beside each
    other; the table never scrolls sideways; while it drops its
    optional columns the details say them and while it draws them they do
    not; the page is side by side at windows where the whole table does not
    fit (so from the narrow table's minimum); and there a row still opens
    its details.
    The sweep's L7 check (K3): bound whole, the served workspace's mark made
    the whole table 5 px too wide for the list's share at 1366 x 768; it
    dropped Built and Sources into the details beside, which then scrolled,
    though the details held more than their minimum. With that mark drawn
    (on one line), the table drops its optional columns only where its whole
    form would not fit even with the details at their minimum.

    UI-SW-ER3 B (the external review of ffb1483): that check counted a whole
    table up to half a pixel wider than the most room the list can have as
    one that fits (its own tolerance, not the product's: the shell asks for
    the wide form's width in whole pixels, `Math.ceil`), so at 1440 x 960 on
    the reviewer's host a table 860.21875 px wide against 860 px drawn in its
    narrow form, nothing cut or lost, failed it. The test no longer decides
    the form for the product: where the whole table clearly fits (``need``
    at least `_FORM_BAND` under the most room) it is drawn; within the band
    under it either form passes, and at every step the form drawn is safe (no
    sideways overflow) and complete (the optional columns either in the
    table or said by the details, never both, never neither). The switch is
    also scanned one pixel at a time, and at the last window there that
    draws the narrow form the whole table is set 0.21875 px over the most
    room (its first column's padding changed), the reviewer's case: drawn
    safe and complete (on this host narrow, which the old check failed).

    Its other direction (the review of that fix): the shell judged the fit
    against the box's client width, rounded to a whole pixel, with half a
    pixel's slack, so a whole table up to half a pixel wider than its box
    was drawn whole and cut (at 1437 and 1438 px windows, not at 1439; at
    0.5 px over, a one-pixel sideways scroll). The room is now the box's own,
    in fractions of a pixel, with no slack (`shell.py`'s `roomOf`). Every
    step's room and the most room are read so too; over the most room only
    the narrow form is drawn; and the table drawn never runs past its box,
    by any fraction of a pixel (``past``; the box's whole-pixel scroll width
    does not show a fraction). At the first windows of the scan that draw
    the whole table, it is set from 1/64 px to half a pixel over the most
    room (a fraction its box's client width rounds away): drawn narrow and
    whole in its box. Fails before (whole, 1/64 px past its box)."""
    from src.webui.app import create_gradio_app, mount_options
    from src.webui.style import FLOOR_WIDTH
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    _serving(monkeypatch, str(root / "demo"))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_SWITCH_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
                        .replace("__FLOOR_W__", str(FLOOR_WIDTH)), tmp_path,
                        base[:-len("gradio_api")])
    sweep = seen["sweep"]
    layouts = [s["layout"] for s in sweep]
    assert set(layouts) == {"side"}, sweep
    side = sweep
    assert all(s["beside"] for s in side), side
    assert [s for s in side if s["over"] > 0] == [], side
    for s in sweep:
        assert (s["optional"] == 0) == s["narrow"] and s["optkv"] == s["narrow"], s
    assert any(s["narrow"] for s in side), side                 # side by side from the narrow table
    assert any(not s["narrow"] for s in side), side             # and whole where it fits
    # K3: the served mark is drawn, on one line; the table is narrow only where its whole form
    # would not fit even with the details at their minimum, and whole where it would.
    assert all(s["mark"] == [1] for s in side), [(s["w"], s["mark"]) for s in side]
    edge, fraction, wider = seen["edge"], seen["fraction"], seen["wider"]
    assert edge and fraction and wider, seen                    # the switch was scanned

    def excess(s):
        """The whole table against the most room the list can have (the details at their
        minimum), both in fractions of a pixel, as the table is laid out in it."""
        return s["need"] - (s["inner"] + s["spare"])

    for s in sweep + edge + [fraction] + wider:
        assert s["layout"] == "side" and s["beside"], s
        assert s["over"] <= 0 and s["past"] <= 0, s                                 # safe
        assert (s["optional"] == 0) == s["narrow"] and s["optkv"] == s["narrow"], s  # complete
        if excess(s) <= -_FORM_BAND:
            assert not s["narrow"], s                           # clearly fits: the whole table
        elif excess(s) > 0:
            assert s["narrow"], s                               # cannot fit: the narrow form
    # The controlled fractions lie over the most room, by no more than each was set.
    assert 0 < excess(fraction), fraction
    assert all(0 < excess(s) <= s["by"] for s in wider), wider
    picked = seen["picked"]
    assert picked["head"].startswith(dsp.DETAILS_TITLE) and picked["fingerprint"], picked
    assert picked["layout"] == "side" and picked["over"] == 0, picked
    assert picked["optkv"] == picked["narrow"], picked


_VERSIONS_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 } })).newPage();
  await page.addInitScript(QUEUE_JS);
  const idle = () => page.waitForFunction(() => window.__shepQueue && window.__shepQueue.inflight === 0
    && window.__shepQueue.joins.every((j) => j.event_id !== null), null, { timeout: 60000 });
  await page.goto(process.argv[2], { waitUntil: 'load' });
  await page.waitForSelector('#shep-tab-research-button', { timeout: 60000 });
  await idle();
  await page.click('#shep-tab-research-button');
  await page.click('#shep-page-datasets-button');
  await page.waitForSelector('#shep-ds-table tr[data-key="demo"]', { timeout: 60000 });
  await idle();
  await page.click('#shep-ds-table tr[data-key="demo"] td:first-child');
  await idle();
  await page.click("#shep-ds-view label:has(input[value='evaluation'])");
  await page.waitForSelector('#shep-ds-ev-table tr[data-key]', { timeout: 60000 });
  await idle();
  // The version whose measurements have a disclosure (one is not admitted).
  for (const key of await page.$$eval('#shep-ds-ev-table tr[data-key]', (rows) => rows.map((r) => r.dataset.key))) {
    await page.click(`#shep-ds-ev-table tr[data-key="${key}"] td:first-child`);
    await idle();
    if (await page.$('#shep-ds-ev-details summary')) { break; }
  }
  await page.waitForSelector('#shep-ds-ev-details summary', { timeout: 60000 });
  const frames = () => page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const out = [];
  for (const [w, h] of [[1850, 960], [1550, 830], [1366, 768], [1280, 720]]) {
    await page.setViewportSize({ width: w, height: h });
    await frames(); await frames();
    out.push(await page.evaluate((size) => {
      const box = document.querySelector('#shep-ds-ev-details'), frame = box.getBoundingClientRect();
      const label = box.querySelector('summary');
      const lines = [...label.getClientRects()];
      return { size, layout: document.documentElement.getAttribute('data-shep-layout'),
               over: box.scrollWidth - box.clientWidth,
               labelOver: Math.round(Math.max(...lines.map((q) => q.right)) - frame.right),
               lastLineEnds: label.textContent.trim().endsWith('\u203a') };
    }, `${w}x${h}`));
  }
  console.log(JSON.stringify(out));
  await browser.close();
})();
"""


def test_in_a_browser_the_versions_table_and_its_disclosure_fit_the_details(
        root, registry, tmp_path, monkeypatch):
    """The sweep's L7 (SW-LK3): side by side at 1366 x 768 the Data versions
    table was 12 px wider than its frame and scrolled sideways, its "Not
    admitted: Gene, Patients-like-me ›" cut at the chevron: a disclosure's
    label was never allowed to wrap (``width: max-content``), so a label built
    from data set its column's width. Side by side at the owner's windows and
    two laptops, the table and the label's every line end inside the table's
    frame, and the chevron ends the label. Since the Datasets round the versions
    are listed once, in Evaluation data (G11), and the label is its Selected
    version's: there the details never scroll sideways and the label ends
    inside them."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    _serving(monkeypatch, None)
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_VERSIONS_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")])
    side = [s for s in seen if s["layout"] == "side"]
    assert {s["size"] for s in side} >= {"1850x960", "1366x768"}, seen
    for s in side:
        assert s["over"] <= 1 and s["labelOver"] <= 1 and s["lastLineEnds"], s


def test_the_panels_are_sized_by_what_they_hold_and_the_table_drops_optional_columns(
        root, monkeypatch):
    """B-04 and R4 (the UI sweep of 2026-11-22): the two panels were given
    fixed shares (``scale=`` 17:10) and the list a minimum of its whole
    table's width in px, 912 px with nothing listed too. Now each panel
    grows from its own basis (the shared `shep-sized`, in rem), the list's
    minimum is the narrow table's while a table is drawn and only its words'
    measure otherwise (no px), and the table is the shell's fit box with
    Built and Sources its optional columns."""
    from src.webui.style import FIT, FIT_WIDE

    css = " ".join(dsp.PAGE_CSS.split())
    assert "912px" not in css and "495px" not in css and "min-height: 120px" not in css
    mins = dict(re.findall(r"(\.shep-panel\.shep-ds-main(?::has\(table\.shep-dstbl\))?) \{[^}]*"
                           r"--shep-panel-min: ([\d.]+)rem", css))
    empty, table = float(mins[".shep-panel.shep-ds-main"]), float(
        mins[".shep-panel.shep-ds-main:has(table.shep-dstbl)"])
    assert empty < table, mins
    assert re.search(r"\.shep-panel\.shep-ds-details \{[^}]*--shep-panel-basis: [\d.]+rem; "
                     r"--shep-panel-grow: 1; --shep-panel-min: [\d.]+rem", css)
    demo, _ctx, _fns = _page()
    columns = [b for b in demo.blocks.values()
               if {"shep-ds-main", "shep-ds-details", "shep-ds-details-panel"}
               & set(getattr(b, "elem_classes", None) or [])]
    # Workspaces' two panels, the build's and the package panel's (each in the details' place,
    # lane P5-D), Sources' list, details and source form, Evaluation data's list, details and
    # form.
    assert len(columns) == 10 and all("shep-sized" in b.elem_classes for b in columns)
    assert len({b.scale for b in columns}) == 1               # Gradio's default: no share of a window
    _serving(monkeypatch, None)
    html = dsp.table_html(dsp.read_datasets(), None, "demo")
    assert f'<div class="shep-tbl-wrap {FIT}">' in html and f'shep-dstbl {FIT_WIDE}"' in html
    heads = re.findall(r"<th([^>]*)>(.*?)</th>", html)
    optional = [re.sub(r"<[^>]+>", "", text) for attrs, text in heads if "shep-col-opt" in attrs]
    assert optional == ["Built (UTC)", "Sources"]
    for row in re.findall(r"<tr[^>]*data-key=.*?</tr>", html, re.S):
        assert row.count("shep-col-opt") == 2
    # The sweep's L7 check (D5): at 1550 x 830 "● in your" / "Training run bar", "Dataset
    # fingerprint" / "ⓘ" and "Train /" / "val" broke while Built (UTC) had room. The headers
    # and the run bar's fact read as one while the table has the room (`style.CELL_ROOMY`,
    # the layout pass's second measure), and wrap only where it would cost the table a column.
    from src.webui.style import CELL_ROOMY

    # Since K6 (2026-11-24) by each column's declared role: a fact's, a number's or a date's
    # header (LR4p3: Built is a date).
    roomy = [re.sub(r"<[^>]+>", "", text).strip() for attrs, text in heads if CELL_ROOMY in text]
    held = [c.head for c in dsp.COLUMNS if c.role in ("fact", "number", "date")]
    assert [x[:len(name)] for x, name in zip(roomy, held)] == held and len(roomy) == len(held), roomy
    marked = dsp.table_html(dsp.read_datasets(), "demo", "demo")
    assert f'<span class="{CELL_ROOMY}"><span class="shep-st shep-st-ok">' in marked


def test_roomy_cells_follow_the_columns_declared_role(root, monkeypatch):
    """K6 part 2 (the owner's decision of 2026-11-24: roles, never strings; amendment 1): the
    workspaces table marked the three headers that had broken ("Dataset fingerprint", "Train /
    val", "In use") and one mark of one cell (the run bar's) to read as one while the table has
    the room, a list of strings. Now the table declares each column's role (`COLUMNS`), and
    every header and cell takes its mark from it: a fact's header and each of its cells' facts
    carry `style.CELL_ROOMY`; a number's header carries it and its cells are whole always; a
    name's and the sources' carry neither. Built, the fingerprint and Train / val are numbers
    (read as facts, their cells wrapped in the wide form at 1366 x 768). Fails on 9adb3c4:
    Built's header carries no mark, and In use's "serving reads this workspace", "same
    dataset as served" and "not trainable" stand bare beside the run bar's marked one."""
    from html.parser import HTMLParser

    from src.webui.style import CELL_ROOMY

    roles = {"Name": "name", "Built (UTC)": "date", "Dataset fingerprint": "number",
             "Sources": "sources", "Train / val": "number", "In use": "fact"}

    class Cells(HTMLParser):
        """Each header and cell: its classes and its children's (a text a child of its own)."""

        def __init__(self):
            super().__init__()
            self.cells, self.depth, self.at = [], 0, None

        def handle_starttag(self, tag, attrs):
            if tag in ("br", "wbr", "img", "input"):
                return
            self.depth += 1
            if tag in ("th", "td"):
                self.at = self.depth
                self.cells.append({"tag": tag, "class": dict(attrs).get("class") or "",
                                   "kids": [], "html": ""})
            elif self.at is not None and self.depth == self.at + 1:
                self.cells[-1]["kids"].append(dict(attrs).get("class") or tag)
            if self.at is not None:
                self.cells[-1]["html"] += f"<{tag} {dict(attrs).get('class') or ''}>"

        def handle_endtag(self, tag):
            if tag in ("br", "wbr", "img", "input"):
                return
            if tag in ("th", "td"):
                self.at = None
            self.depth -= 1

        def handle_data(self, data):
            if self.at is not None and self.depth == self.at and data.strip():
                self.cells[-1]["kids"].append("text")

    _serving(monkeypatch, str(root / "demo"))
    parser = Cells()
    parser.feed(dsp.table_html(dsp.read_datasets(), "demo", "demo"))
    heads = [c for c in parser.cells if c["tag"] == "th"]
    rows = [c for c in parser.cells if c["tag"] == "td"]
    names = list(roles)
    assert [c.head for c in dsp.COLUMNS] == names and set(roles.values()) <= set(dsp.ROLES)
    assert {c.head: c.role for c in dsp.COLUMNS} == roles
    assert len(heads) == len(names) and len(rows) % len(names) == 0 and len(rows) >= 2 * len(names)
    marked = lambda cell: CELL_ROOMY in cell["html"]     # noqa: E731
    for name, head in zip(names, heads):
        held = roles[name] in ("fact", "number", "date")
        assert (head["kids"] == [CELL_ROOMY]) is held and marked(head) is held, (name, head)
    for index, cell in enumerate(rows):
        name = names[index % len(names)]
        role = roles[name]
        if role == "fact":
            # Each of its facts held whole while the table has the room, none bare.
            assert cell["kids"] and set(cell["kids"]) == {CELL_ROOMY}, (name, cell)
        else:
            assert not marked(cell), (name, cell)
        # A number whole always; a date a unit that parts only between it and its time
        # (`renderers.bound_html`, LR4p3), no cell held whole by the page.
        assert ("shep-nowrap" in cell["class"].split()) is (role == "number"), (name, cell)
    in_use = [cell for index, cell in enumerate(rows) if names[index % len(names)] == "In use"]
    assert max(len(cell["kids"]) for cell in in_use) >= 2, in_use     # several facts, each held


#: At first use, as drawn: how many notices the page draws; the notice against
#: the title, in the design's terms (the review of 88bbccd: a pixel figure here
#: read where a font draws the notice's mark): in the title's panel, drawn under
#: it, and on its edge as the shared edge rule reads both (`sameEdge`: the
#: notice by its mark's column, the title by its words); whether a command-line
#: build is drawn (retired, the Datasets round: a token naming a script); the
#: gap between the Use for training relation's mark and its words, in ems of its
#: line; and the Workspaces side foot (Use for training ›, its words, Export…):
#: whether the three fit one line of the foot (their own widths, the words' lines
#: summed, and the gaps the foot draws), and whether the words and Export… are
#: drawn on Use's line.
_FIRST_USE_JS = r"""() => {
  const q = (s) => document.querySelector(s), look = window.__shepLook;
  const drawn = (e) => !!e && e.getClientRects().length > 0;
  const page = q('#shep-page-datasets'), head = q('#shep-ds-header h2'), nb = q('#shep-ds-table .shep-nb');
  const mark = q('#shep-ds-side-note .shep-nb-mark'), words = q('#shep-ds-side-note .shep-nb-text');
  // Where the shape and the words are drawn: the glyphs, not their boxes (a grid column
  // stretches the mark's box).
  const ink = (e) => { const r = document.createRange(); r.selectNodeContents(e);
    return [...r.getClientRects()].filter((x) => x.width > 0); };
  const shape = mark ? ink(mark)[0] : null, text = words ? ink(words)[0] : null;
  const em = words ? parseFloat(getComputedStyle(words).fontSize) : null;
  const use = q('#shep-ds-use'), exp = q('#shep-ds-export'), says = q('#shep-ds-side-note');
  // Its words' own boxes, a line each (a range over an element also returns the boxes of
  // the elements in it, as wide as the foot).
  const glyphs = [];
  if (says) {
    const wk = document.createTreeWalker(says, NodeFilter.SHOW_TEXT);
    for (let n = wk.nextNode(); n; n = wk.nextNode()) { if (n.data.trim()) { glyphs.push(...ink(n)); } }
  }
  const lines = [];
  for (const g of glyphs.sort((a, b) => a.top - b.top)) {
    const at = lines.find((l) => g.top < l.b && g.bottom > l.t);
    if (at) { at.l = Math.min(at.l, g.left); at.r = Math.max(at.r, g.right); }
    else { lines.push({ t: g.top, b: g.bottom, l: g.left, r: g.right }); }
  }
  let foot = null;
  if (drawn(use) && drawn(exp) && lines.length) {
    const ft = use.closest('.shep-panel-ft'), cs = getComputedStyle(ft);
    const room = ft.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
    const u = use.getBoundingClientRect(), x = exp.getBoundingClientRect();
    const need = u.width + (parseFloat(cs.columnGap) || 0) + x.width;
    const onUse = (t, b) => (t + b) / 2 > u.top && (t + b) / 2 < u.bottom;
    foot = { fits: need <= room, need, room, exportOnUse: onUse(x.top, x.bottom),
             wordsUnder: lines[0].t >= Math.max(u.bottom, x.bottom) - 1,
             wordsAfter: !!(exp.compareDocumentPosition(says) & Node.DOCUMENT_POSITION_FOLLOWING) };
  }
  return { notices: [...page.querySelectorAll('[data-notice]')].filter(drawn).length,
           notice: nb && head ? { drawn: drawn(nb),
                                  panel: !!nb.closest('.shep-panel') && nb.closest('.shep-panel') === head.closest('.shep-panel'),
                                  under: nb.getBoundingClientRect().top >= head.getBoundingClientRect().bottom,
                                  edge: look.sameEdge(nb, head) } : null,
           build: [...page.querySelectorAll('.shep-tok')].filter(drawn).some((t) => /\.py\b/.test(t.textContent)),
           markGap: shape && text ? (text.left - shape.right) / em : null, foot };
}"""


def test_in_a_browser_at_first_use_the_cause_is_said_once_on_the_panels_edge(tmp_path):
    """B-07 and the owner's screenshot 03 as the dashboard draws them with no
    workspaces folder (the first-use walk's service): at every walked window
    the list's place holds the folder's one notice, drawn in the title's panel,
    under the title and on its edge as the shared edge rule reads both (it
    started 16 px left of it), no command-line build is drawn (the GUI builds:
    New workspace…), the page's layout rules find nothing, and the relation
    the side foot says keeps its mark beside its words, closer than an em of
    its line (it grew to the footer's width, its mark 56 px from them). While
    one line of the side foot holds Use for training › and Export…, the two
    share it (at bef8a5f a page rule dropped Export… to a third row), and the
    relation, a cause both share, stands under both, after them in reading
    order (checkpoint A's question 1, the owner's (b) of 2026-12-09: it stood
    between them, before Export…, the gate's ``adjacency`` at checkpoint B).

    Said in the design's terms, not pixel figures (the Codex review of 88bbccd:
    the edge was read at the mark's glyph, and a host whose fallback font draws
    ○ narrower read the notice +3 px off; the owner's pass conditions are
    relative to what is drawn)."""
    from tests.fixtures.browser import layout_problems, node_with_playwright, walk_state

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    sizes = ([1850, 960], [1550, 830], [1366, 768], [1280, 720], [1440, 1600])
    stops = [{"size": size, "page": "datasets", "focus": False} for size in sizes]
    shots = os.environ.get("SHEP_FIRST_USE_SHOTS")
    seen = walk_state("first_use", tmp_path, stops, extra_js=_FIRST_USE_JS,
                      shots=Path(shots) if shots else None)
    assert layout_problems(seen, pages=("datasets",)) == []
    for stop in seen:
        got = stop["extra"]
        assert got["notices"] == 1, stop
        assert got["notice"] == {"drawn": True, "panel": True, "under": True, "edge": True}, stop
        assert got["build"] is False, stop
        assert got["markGap"] is not None and 0 < got["markGap"] < 1, stop
        # The side foot by the shared rules alone (LR3c's finish review, F1): while one line
        # of the foot holds Use for training › and Export…, they share it; the cause both share
        # under both, after them (the owner's answer 1 (b); `datasets_page.SHARED_NOTE_ID`).
        foot = got["foot"]
        assert foot is not None, stop
        if foot["fits"]:
            assert foot["exportOnUse"], (stop["size"], foot)
        assert foot["wordsUnder"] and foot["wordsAfter"], (stop["size"], foot)


# --------------------------------------------------------------------------- the selection (G4)
def test_every_writer_of_the_selection_is_in_one_queued_group_of_one():
    """G4 (A18): the page's opening, a row's choice and the run bar's change each ran in a
    group of its own, so a slow opening (the registry's contents hashed on a first read) wrote
    back the row it had read over one clicked meanwhile. Every writer of the workspace selected
    or of the view shown, and every redraw of what they draw, now runs in one queued group of
    one (`DATASETS_SELECTION`), first asked first run, each from what the one before it wrote;
    the operator's choices join it each time they are asked ("multiple")."""
    demo, ctx, fns = _page()
    selected = fns["_select"].outputs[0]
    table = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "shep-ds-table")
    view = next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == "shep-ds-view")
    writers = [fn for fn in demo.fns.values()
               if {selected, table, view} & set(fn.outputs) and fn.fn is not None]
    names = sorted({fn.name for fn in writers})
    # A published import selects its workspace through `_built` too, and the package panel's
    # redraws write the table's mark (lane P5-D: no row marked beside the import form or a job).
    assert names == sorted(["_refresh", "_select", "_pick_workspace", "_switch",
                            "_run_bar_changed", "_built", "_pkg_redraw", "_pkg_opening",
                            "_on_import_open", "_on_export_open"]), names
    for fn in writers:
        assert fn.queue is not False, fn.name
        assert (fn.concurrency_id, fn.concurrency_limit) == (dsp.DATASETS_SELECTION, 1), fn.name
    for name in ("_select", "_pick_workspace", "_switch"):
        assert fns[name].trigger_mode == "multiple", name
    # The version chosen in Evaluation data and the read after an import are writers too.
    for name in ("_pick_version", "_after_import"):
        fn = next(f for f in demo.fns.values() if f.name == name)
        assert (fn.concurrency_id, fn.concurrency_limit) == (dsp.DATASETS_SELECTION, 1), name
    # The import itself runs in the server's one import group, never the selection's.
    for name in ("_on_preview", "_on_import"):
        fn = next(f for f in demo.fns.values() if f.name == name)
        assert (fn.concurrency_id, fn.concurrency_limit) == (ev.IMPORT_CONCURRENCY, 1), name


def test_a_view_another_page_asks_for_is_taken_once_as_the_page_opens(root, monkeypatch):
    """`PageContext.datasets_view` (Test's "Import a version…"): the page's opening shows that
    view on that workspace with its return, and clears the request, so a later opening keeps
    the reader's own view."""
    from tests.fixtures.operator_access import operator_request

    _serving(monkeypatch, None)
    demo, ctx, fns = _page()
    refresh = fns["_refresh"]
    return_to = refresh.outputs[3]
    assert ctx.datasets_view in refresh.inputs and ctx.datasets_view in refresh.outputs
    asked = {"view": dsp.EVALUATION, "workspace": "resampled", "return_to": "test"}
    answer = refresh.fn("demo", None, dsp.WORKSPACES, None, asked, False,
                        operator_request(monkeypatch))
    _data, chosen, _allowed, back, cleared, shown = answer[:6]
    assert (chosen, back, cleared, shown) == ("resampled", "test", None, dsp.EVALUATION)
    ws_main, ev_main, ev_side, ev_form = answer[6:10]
    assert ws_main["visible"] is False and ev_main["visible"] is True
    # Workspaces' details' place is the page's one step, on the view's change (checkpoint B's
    # B1): none of its panels on the view asked.
    ws_side, build_panel, pkg_panel = dsp.column_updates(shown, bf.DETAILS, _data, None, None,
                                                         None, _allowed, chosen)[:3]
    assert ws_side["visible"] is False and build_panel["visible"] is False
    assert pkg_panel["visible"] is False
    assert ev_side["visible"] is True and ev_form["visible"] is False
    # IE-8: the page opened again with no request (the reader left Datasets another way and
    # came back) keeps its view and workspace, and the return ended with the visit Test
    # opened: kept, "Back to Test ›" handed a version alone to a Test page that never asked.
    again = refresh.fn("resampled", None, dsp.EVALUATION, None, None, False,
                       operator_request(monkeypatch))
    assert again[5] == dsp.EVALUATION and again[1] == "resampled" and again[3] is None
    assert return_to not in refresh.inputs
    assert dsp.handed_view(None, dsp.WORKSPACES, "demo") == (dsp.WORKSPACES, "demo", None)


def _elem(demo, elem_id):
    return next(b for b in demo.blocks.values() if getattr(b, "elem_id", None) == elem_id)


def test_another_workspace_chosen_ends_the_return_to_test(root, monkeypatch):
    """IE-8: "Back to Test ›" hands Test a version alone, for Test's own workspace (Test keeps
    its workspace and checkpoint). The return was kept for the session, so with another
    workspace chosen in Datasets it handed that workspace's version to Test's old workspace,
    whose Start then refused it. Choosing another workspace (a row, the Workspace select) now
    ends the return: the primary reads "Open in Test ›" and hands the workspace too. The same
    workspace chosen again keeps it."""
    from tests.fixtures.operator_access import operator_request

    _serving(monkeypatch, None)
    demo, _ctx, fns = _page()
    request = operator_request(monkeypatch)
    asked = {"view": dsp.EVALUATION, "workspace": "demo", "return_to": "test"}
    data, chosen, allowed, back = fns["_refresh"].fn("demo", None, dsp.WORKSPACES, None, asked,
                                                     False, request)[:4]
    assert (chosen, back) == ("demo", "test")
    select, pick = fns["_select"], fns["_pick_workspace"]
    button = select.outputs.index(_elem(demo, ev.TEST_ID))

    class Row:
        def __init__(self, key):
            self._data = {"key": key}

    same = select.fn(dsp.WORKSPACES, data, "demo", None, None, allowed, back, Row("demo"))
    assert same[1] == "test" and same[button]["value"] == ev.BACK_TO_TEST
    other = select.fn(dsp.WORKSPACES, data, "demo", None, None, allowed, back, Row("resampled"))
    assert other[:2] == ["resampled", None] and other[button]["value"] == ev.OPEN_IN_TEST
    picked = pick.fn(data, "resampled", "demo", None, None, allowed, back)
    assert picked[:2] == ["resampled", None] and picked[button]["value"] == ev.OPEN_IN_TEST
    assert select.outputs[1] is pick.outputs[1] is fns["_refresh"].outputs[3]   # the return


def test_a_slow_opening_never_writes_back_the_selection_over_a_choice_made_meanwhile(
        root, monkeypatch):
    """A18 / G4, through the page served by Gradio (§5.5's test: the Datasets selection under
    a slow refresh with a click in between, the event order controlled, no sleep): the page's
    opening is held inside its read while a row is clicked, then while the Workspace select is
    picked. In the selection's one group the choice waits for the opening asked before it and
    is the last one written, its workspace's details drawn last. Each listener in a group of
    its own (the G4 defect), the choice ran during the held read and the opening, ending last,
    wrote back the workspace it had started from."""
    import threading

    from tests.fixtures.served_page import ServedSession, served

    _serving(monkeypatch, None)
    real = dsp.read_datasets
    hold, entered, release = threading.Event(), threading.Event(), threading.Event()

    def read_datasets(*args, **kwargs):
        if hold.is_set():
            hold.clear()
            entered.set()
            assert release.wait(30), "never released"
        return real(*args, **kwargs)

    monkeypatch.setattr(dsp, "read_datasets", read_datasets)
    demo, _ctx, fns = _page()
    refresh, select, pick = fns["_refresh"], fns["_select"], fns["_pick_workspace"]
    selected, details = select.outputs[0], _elem(demo, "shep-ds-details")
    workspace_select = _elem(demo, "shep-ds-ev-workspace")

    def opening():
        data = [None] * len(refresh.inputs)
        data[refresh.inputs.index(_elem(demo, "shep-ds-view"))] = dsp.WORKSPACES
        return browser.join(refresh, data)

    def held(act):
        """The opening asked and held in its read; `act` asked meanwhile and left 1.5 s to
        answer before the opening goes on (in the group it cannot: the opening came first)."""
        hold.set()
        entered.clear()
        release.clear()
        events = [opening()]
        assert entered.wait(30), "the held opening did not start"
        events.append(act())
        assert not browser.wait(events[1], timeout=1.5), "the choice ran beside the opening"
        release.set()
        assert browser.wait(*events)
        assert browser.order.index(events[0]) < browser.order.index(events[1])
        return browser.done[events[1]]["output"]["data"]

    with served(demo) as base:
        browser = ServedSession(base, demo)
        assert browser.wait(opening())
        first = browser.state(selected)
        other = "resampled" if first != "resampled" else "demo"
        drawn = held(lambda: browser.join(select, [None] * len(select.inputs), {"key": other}))
        assert browser.state(selected) == other, "the click was undone"
        assert r.keep_as(other) in drawn[select.outputs.index(details)]
        data = [None] * len(pick.inputs)
        data[pick.inputs.index(workspace_select)] = first
        drawn = held(lambda: browser.join(pick, data))
        assert browser.state(selected) == first, "the pick was undone"
        assert r.keep_as(first) in drawn[pick.outputs.index(details)]


# --------------------------------------------------------------------------- the build (G2)
# The Datasets round's T06, stage G2 (`src/webui/components/build_form.py`, the CP0 mockups
# B1-B5 and W1-W3): New workspace… opens the build form in the Workspaces view's details'
# place; Build workspace starts the build service with exactly the digests chosen; the build
# is drawn there as the build lane's stages; it ends failed (the form kept, Build again from
# the job's record), cancelled, interrupted or published (its workspace selected, "● New:
# your build published it."); the selected workspace's details list its four sources joined
# by digest to the source store's receipts.
from src.webui.components import build_form as bf  # noqa: E402

SOURCE_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "sources"
SOURCE_FILES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
                "genes_to_phenotype": "genes_to_phenotype.txt"}
BUILD_JOB = "build-20261129-075200-ab12cd"


@pytest.fixture(scope="module")
def source_world(tmp_path_factory):
    """The four synthetic source files (`tests/fixtures/sources`) kept in a source store by the
    real acquisition, a second, older MONDO kept beside them (two ready files: the reader
    chooses), and one workspace built from the first four by the one build, in process."""
    from src.evaluation.workspace_check import verify_workspace
    from src.kg import source_store
    from src.kg.acquire import AcquireItem, acquire
    from src.kg.workspace import SampleBudget
    from src.kg.workspace_build import SourceInput, WorkspaceBuildRequest, build_workspace
    from src.ontology.download import DestinationPolicy

    base = tmp_path_factory.mktemp("g2")
    root, sources, picked = base / "workspaces", base / "sources", base / "picked"
    for folder in (root, sources, picked):
        folder.mkdir()
    for name in SOURCE_FILES.values():
        shutil.copyfile(SOURCE_FIXTURE / name, picked / name)
    acquire(sources, [AcquireItem(role=role, method="server_file", path=picked / name)
                      for role, name in SOURCE_FILES.items()],
            job_id="sources-20261129-000000-abcdef", policy=DestinationPolicy())
    digests = {e.role: e.sha256 for e in source_store.list_store(sources)}
    paths = {role: source_store.resolve(sources, role, sha) for role, sha in digests.items()}
    build_workspace(WorkspaceBuildRequest(
        target=root / "fixture-2026-11",
        sources={role: SourceInput(paths[role], digests[role]) for role in SOURCE_FILES},
        feature_dim=64, samples=SampleBudget(num_train=200, num_val=50,
                                             val_disease_fraction=0.2, seed=42)),
        verify=verify_workspace)
    older = (SOURCE_FIXTURE / "mondo.obo").read_text(encoding="utf-8").replace(
        "2026-11-03", "2026-10-01")
    (picked / "mondo-older.obo").write_text(older, encoding="utf-8")
    acquire(sources, [AcquireItem(role="mondo", method="server_file",
                                  path=picked / "mondo-older.obo")],
            job_id="sources-20261129-010000-abcdef", policy=DestinationPolicy())
    older_sha = next(e.sha256 for e in source_store.list_store(sources)
                     if e.role == "mondo" and e.sha256 != digests["mondo"])
    return {"root": root, "sources": sources, "digests": digests, "older": older_sha}


@pytest.fixture
def built(source_world, monkeypatch):
    """The world in effect for this test, and no build or download running."""
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(source_world["root"]))
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(source_world["sources"]))
    monkeypatch.setattr(dsp, "read_status", lambda: (None, "x"))
    _no_build(monkeypatch)
    return source_world


def _no_build(monkeypatch, job=None, running=()):
    from src.api.services.training_manager import training_manager

    monkeypatch.setattr(training_manager, "last_job", lambda kind: job if kind == "build" else None)
    monkeypatch.setattr(training_manager, "running_jobs", lambda: list(running))
    monkeypatch.setattr(training_manager, "busy_reason", lambda resource="gpu": None)


def _build_job(status, digests, *, progress=None, error=None, ended=None, after_publish=False,
               job_id=BUILD_JOB, name="hpo-2026-11"):
    return {"job_id": job_id, "kind": "build", "noun": "A workspace build", "resource": "data",
            "status": status, "started": "2026-11-29T07:52:00Z", "ended": ended,
            "elapsed_seconds": 3.0, "exit_code": None, "error_message": error,
            "inputs": {"workspaces_root": "/srv/secret-root/ws", "sources_dir": "/srv/secret-src",
                       "files": {role: f"/srv/secret-src/{role}/x" for role in digests},
                       "form": {"name": name, "sources": dict(digests), "feature_dim": 128,
                                "num_train": 2400, "num_val": 600,
                                "val_disease_fraction": 0.15, "sample_seed": 42}},
            "progress": progress, "after_publish": after_publish}


def _slot(kind="build", job_id=BUILD_JOB):
    return [{"job_type": kind, "job_id": job_id, "status": "running", "resource": "data",
             "noun": "A workspace build" if kind == "build" else "A source download"}]


def _today_stamp():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _text(markup) -> str:
    import html

    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(markup))).replace("\u00a0", " ")
                    .split())


#: `build_form.draw`'s components by name, in its order.
_DRAWN = ("head", "lead", "fields", *bf.FIELDS, "name_note",
          *[f"note_{role}" for role in ("mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype")],
          "trio", "samples_note", "build", "cancel", "close", "foot", "drawn")
assert len(_DRAWN) == bf.DRAWN
#: `datasets_page.column_updates`' components by name, in its order: which panel shows and the
#: list's openers, the page's one step from the place (checkpoint B's B1).
_COLUMN = ("details", "panel", "pkg_panel", "new", "new_note", "both_note", "import",
           "import_note", "export", "export_note")

OPERATOR_ACCESS = {"allowed": True, "reason": None}
READ_ONLY_ACCESS = {"allowed": False, "reason": "forwarded by a proxy"}


def _draw(data, job=None, slot=None, place=bf.FORM, values=None, touched=(), access=None,
          said=None, fill=True):
    """What the page draws of the build's state: its panel (`build_form.draw`) and, from the
    same state, which panel shows and the list's openers (`datasets_page.column_updates`, the
    page's one step for the place)."""
    out = bf.draw(dsp.WORKSPACES, data, job, slot, place, values or bf.fresh_values(data),
                  list(touched), access or OPERATOR_ACCESS, said, fill=fill)
    column = dsp.column_updates(dsp.WORKSPACES, place, data, job, None, slot,
                                access or OPERATOR_ACCESS, None)
    return {**dict(zip(_COLUMN, column, strict=True)), **dict(zip(_DRAWN, out, strict=True))}


def test_the_cli_build_words_are_retired_and_the_empty_states_keep_one_next_step(built):
    """INTERFACE_SPEC §5.5/§5.6: the command-line build words (the build and the demo's
    commands, their rows and the lines naming them) stood under every empty or listed table
    until the GUI could build. They are retired with the build form, and nothing on the page
    names a build script; an empty folder's list says what to do with the one button that
    does it (New workspace…). Fails at f5f7f28: the page drew `BUILD_COMMAND` and its rows."""
    for name in ("BUILD_COMMAND", "DEMO_COMMAND", "COMMANDS", "commands_html", "BUILD_STEP",
                 "BUILD_LINE", "build_line_html"):
        assert not hasattr(dsp, name), name
    import inspect

    source = inspect.getsource(dsp)
    assert "build_knowledge_graph.py" not in source and "setup_demo.py" not in source
    data = dsp.read_datasets()
    screen = dsp.header_html(data) + dsp.table_html(data, None, None) + dsp.details_html(data, None)
    assert ".py" not in _text(screen)
    empty = dsp.table_html({"rows": [], "notice": None, "problem": None}, None, None)
    assert _text(empty) == f"{dsp.NO_WORKSPACE_YET} {dsp.BUILD_NEXT}"
    assert bf.NEW.rstrip("…") in dsp.BUILD_NEXT


def test_new_workspace_opens_a_form_with_each_roles_one_ready_file_chosen(built):
    """B1: the form names the new workspace, a ready file of each role (its option the
    declared release and the 12-hex digest, its value the full digest), and the samples under
    one line on the shared rules. A role with one ready file is chosen for the reader, one
    with several is not (a build never picks); a fresh form is no page of errors: the first
    need stands beside the dimmed Build, no field is red."""
    data = dsp.read_datasets()
    digests, older = built["digests"], built["older"]
    values = bf.fresh_values(data)
    assert values["mondo"] is None and values["num_train"] is None
    assert all(values[role] == digests[role] for role in ("hpo", "phenotype_hpoa",
                                                          "genes_to_phenotype"))
    choices = bf.pick_choices(data, "mondo")
    assert sorted(value for _label, value in choices) == sorted([digests["mondo"], older])
    labels = {value: label for label, value in choices}
    assert labels[digests["mondo"]] == f"2026-11-03 · {digests['mondo'][:12]}"
    assert labels[older] == f"2026-10-01 · {older[:12]}"
    assert bf.pick_choices(data, "genes_to_phenotype")[0][0].startswith(r.NOT_DECLARED + " · ")
    drawn = _draw(data, values=values)
    assert drawn["details"]["visible"] is False and drawn["panel"]["visible"] is True
    assert "<h2>New workspace</h2>" in drawn["head"] and drawn["lead"] == ""
    assert "2 files are ready: choose one. A build never picks for you." in drawn["note_mondo"]
    assert drawn["build"]["interactive"] is False and drawn["build"]["value"] == bf.BUILD
    assert _text(drawn["foot"]) == "○ Name the workspace first."
    assert "shep-st-error" not in "".join(str(drawn[k]) for k in _DRAWN if "note" in k)
    assert bf.SAMPLES_NOTE in drawn["samples_note"] and bf.NAME_NOTE in drawn["name_note"]
    assert drawn["mondo"]["value"] is None and drawn["hpo"]["value"] == digests["hpo"]


def test_a_dimmed_build_names_the_line_that_says_why(built):
    """**A dimmed Build is tied to the need beside it** (R-WHY; LR4p3, LR1's adjacency at
    9106553: "Build workspace dimmed with no aria-describedby: nothing tied to it says why"):
    a field's need and the data slot's each name Build (``data-for``), so the shell points
    its ``aria-describedby`` at the words."""
    data = dsp.read_datasets()
    fresh = _draw(data)
    assert fresh["build"]["interactive"] is False
    assert f'data-for="{bf.BUILD_ID}"' in fresh["foot"]
    busy = _draw(data, slot={"kind": bf.JOB_KIND, "status": "running"})
    assert busy["build"]["interactive"] is False
    assert f'data-for="{bf.BUILD_ID}"' in busy["foot"]


def test_a_fields_problem_is_the_services_and_stands_under_it_once_touched(built, monkeypatch):
    """A14 (B2): every problem known before the build starts comes from the one function
    (`workspace_builds.check_build_form`), stands under its field once the reader changed that
    field, and its need beside the dimmed Build. A name the list beside it shows is said in
    the page's words; any other problem in the service's words, with no server path and no
    semicolon."""
    from src.api.services import workspace_builds

    data = dsp.read_datasets()
    values = {**bf.fresh_values(data), "mondo": built["digests"]["mondo"],
              "name": "fixture-2026-11", "num_train": -1, "num_val": 50}
    touched = bf._touched({"values": bf.fresh_values(data)}, values, [])
    assert touched == ["name", "mondo", "num_train", "num_val"]
    drawn = _draw(data, values=values, touched=touched, fill=False)
    assert _text(drawn["name_note"]) == "✕ A workspace named fixture-2026-11 exists. Choose a new name."
    assert _text(drawn["foot"]) == "○ Choose a new name."
    # The rule's words, the field named by its label (T08, 2026-11-30, DS-9/D3: "Train
    # samples: num_train must be >= 0", the request's parameter under the field).
    assert "✕ Train samples must be >= 0, got -1." in _text(drawn["samples_note"])
    assert "num_train" not in _text(drawn["samples_note"])
    # The service's words, whatever they are: the one function decides, asked with the
    # page's labels.
    said = {"name": "the one rule; at /srv/secret-root/ws/x", "num_val": "Val samples too few"}
    asked = []
    monkeypatch.setattr(workspace_builds, "check_build_form",
                        lambda form, environ=None, names=None: asked.append(names) or said)
    drawn = _draw(data, values={**values, "name": "brand-new"}, touched=touched, fill=False)
    assert asked and all(names == bf.NUMBER_NAMES for names in asked)
    assert _text(drawn["name_note"]) == "✕ The one rule. At a server path."
    assert "✕ Val samples too few." in _text(drawn["samples_note"])
    # An untouched field's problem is not red: its need stands beside Build instead.
    drawn = _draw(data, values={**values, "name": "brand-new"}, touched=[], fill=False)
    assert "shep-st-error" not in drawn["name_note"] + drawn["samples_note"]
    assert _text(drawn["foot"]) == "○ Correct the name first."


def test_build_submits_exactly_the_digests_chosen_and_the_tab_owns_the_job(built, monkeypatch):
    """A18: Build workspace hands the service the form exactly as the screen holds it: the
    digest chosen for each role (here the older of two MONDO files), the name and the numbers,
    nothing defaulted on the way. Started, this tab owns the job and the details' place shows
    it; refused, the service's words beside Build and every field touched."""
    from src.api.services import workspace_builds
    from tests.fixtures.operator_access import operator_request

    asked = []

    def start_build(form, names=None):
        asked.append(form)
        return {"success": True, "job_id": BUILD_JOB, "status": "running", "error": None}

    monkeypatch.setattr(workspace_builds, "start_build", start_build)
    digests, older = built["digests"], built["older"]
    fields = ["fresh", older, digests["hpo"], digests["phenotype_hpoa"],
              digests["genes_to_phenotype"], 200, 50, 0.2, 7, 64.0]
    place, mine, touched, said = bf._on_build({"build": True}, *fields,
                                              operator_request(monkeypatch))
    assert (place, mine, touched, said) == (bf.JOB, BUILD_JOB, [], None)
    form = asked[0]
    assert form.sources == {"mondo": older, "hpo": digests["hpo"],
                            "phenotype_hpoa": digests["phenotype_hpoa"],
                            "genes_to_phenotype": digests["genes_to_phenotype"]}
    assert (form.name, form.num_train, form.num_val, form.val_disease_fraction,
            form.sample_seed, form.feature_dim) == ("fresh", 200, 50, 0.2, 7, 64)
    assert type(form.feature_dim) is int
    # Not drawn as pressable: nothing is asked.
    assert bf._on_build({"build": False}, *fields, operator_request(monkeypatch))[3] is None
    assert len(asked) == 1
    monkeypatch.setattr(workspace_builds, "start_build", lambda form, names=None: {
        "success": False, "job_id": None, "error": "A source download is running; job x at "
                                                  "/srv/secret-src.", "problems": {}})
    place, mine, touched, said = bf._on_build({"build": True}, *fields,
                                              operator_request(monkeypatch))
    assert place == gr.update() and touched == list(bf.FIELDS)
    assert ";" not in said["words"] and "/srv/secret-src" not in said["words"]


def test_every_build_handler_that_acts_refuses_a_request_d8_refuses(built, monkeypatch):
    """D8: New workspace…, a field's check, Build and Cancel build each ask `operator_access`
    first; refused, nothing is read, started or cancelled, and each answers as many updates
    as it writes. A read-only viewer sees every control locked with D8's phrase."""
    from src.api.services import workspace_builds
    from src.api.services.training_manager import training_manager
    from tests.fixtures.operator_access import gradio_request

    called = []
    monkeypatch.setattr(workspace_builds, "start_build", lambda form, names=None: called.append("start"))
    monkeypatch.setattr(workspace_builds, "check_build_form",
                        lambda form, environ=None, names=None: called.append("check") or {})
    monkeypatch.setattr(training_manager, "cancel_job", lambda job_id: called.append("cancel"))
    refused = gradio_request(server=("192.0.2.10", 8264))
    data = dsp.read_datasets()
    fields = [None] * len(bf.FIELDS)
    assert bf._on_new(dsp.WORKSPACES, data, OPERATOR_ACCESS, refused) == [gr.update()] * (5 + bf.DRAWN)
    assert bf._on_field(dsp.WORKSPACES, data, bf.FORM, [], {}, OPERATOR_ACCESS, *fields,
                        refused) == [gr.update()] * (3 + bf.DRAWN)
    from src.webui.operator_access import operator_access

    said = {"kind": "error", "words": operator_access(refused).refusal}
    assert bf._on_build({"build": True}, *fields, refused) == [gr.update()] * 3 + [said]
    assert bf._on_cancel({"job_id": BUILD_JOB}, refused) == said
    assert called == []
    locked = _draw(data, access=READ_ONLY_ACCESS)
    assert locked["build"]["interactive"] is False and "🔒" in locked["build"]["value"]
    assert "Operator controls only" in _text(locked["foot"])
    # D8 dims both list openers: said once, under both (the owner's answer 1 (b), LR1's A7).
    assert locked["new"]["interactive"] is False and locked["new_note"] == ""
    assert "Operator controls only" in _text(locked["both_note"])
    assert all(locked[key]["interactive"] is False for key in bf.FIELDS)
    running = _draw(data, _build_job("running", built["digests"], progress={"stage": "building"}),
                    _slot()[0], bf.JOB, access=READ_ONLY_ACCESS)
    assert running["cancel"]["interactive"] is False and "🔒" in running["cancel"]["value"]
    assert "Operator controls only" in _text(running["foot"])


def test_a_running_build_shows_its_stages_and_cancel_carries_its_id(built, monkeypatch):
    """B3 and A08: a running build in the details' place, the build lane's stages (done ●,
    the current one's spinner, the rest plain), that it runs on the server, and what the job
    was started from (its record's form: each role's release and 12-hex digest; no server
    path of its record). Cancel build carries the exact id drawn, never the build running
    when it is pressed."""
    from src.api.services.training_manager import training_manager

    data = dsp.read_datasets()
    digests = built["digests"]
    job = {**_build_job("running", digests, progress={"stage": "loading", "role": "hpo"}),
           "roots": []}
    drawn = _draw(data, job, _slot()[0], bf.JOB, fill=False)
    assert "<h2>Workspace build</h2>" in drawn["head"] and drawn["fields"]["visible"] is False
    stages = re.findall(r"<li>(.*?)</li>", drawn["lead"])
    assert [_text(s).lstrip("● ") for s in stages] == [w for _s, _r, w in bf.STAGES]
    assert "shep-st-ok" in stages[0] and "shep-st-ok" in stages[1]
    assert "shep-spinner" in stages[2] and "shep-ds-wait" in stages[3]
    assert bf.RUNNING_NOTE in _text(drawn["lead"])
    assert "hpo-2026-11" in drawn["lead"] and digests["mondo"][:12] in drawn["lead"]
    assert "2026-11-03" in _text(drawn["lead"]) and "secret" not in drawn["lead"]
    assert drawn["cancel"]["visible"] is True and drawn["cancel"]["interactive"] is True
    assert bf.CANCEL_NOTE in _text(drawn["foot"])
    assert drawn["build"]["visible"] is False and drawn["close"]["visible"] is False
    assert drawn["drawn"]["job_id"] == BUILD_JOB
    assert _text(drawn["new_note"]) == "○ A workspace build is running."
    assert drawn["new"]["interactive"] is False
    # A08: another build runs by the time Cancel is pressed: the one drawn is asked.
    asked = []
    monkeypatch.setattr(training_manager, "cancel_job",
                        lambda job_id: asked.append(job_id) or {"success": True})
    _no_build(monkeypatch, _build_job("running", digests, job_id="build-other"), _slot())
    from tests.fixtures.operator_access import operator_request

    assert bf._on_cancel(drawn["drawn"], operator_request(monkeypatch)) is None
    assert asked == [BUILD_JOB]
    stopping = _draw(data, {**job, "status": "stopping"}, _slot()[0], bf.JOB, fill=False)
    assert stopping["cancel"]["interactive"] is False
    assert "Cancelling the build." in _text(stopping["lead"])


def test_the_place_follows_the_runners_latest_build(built):
    """A08: what the details' place shows is decided again at every drawing from the runner's
    latest build (`settle`): a running build is shown on an opening and kept while shown, a
    workspace chosen meanwhile keeps its details; one that ended unpublished comes back on an
    opening the day it ended (or when this tab started it) until closed; one that published
    while this tab started or watched it gives way to its workspace, once."""
    d = built["digests"]
    running = _build_job("running", d)
    assert bf.settle(bf.DETAILS, running, None, None, opening=True) == (bf.JOB, None)
    assert bf.settle(bf.DETAILS, running, None, None, opening=False) == (bf.DETAILS, None)
    assert bf.settle(bf.JOB, running, None, None, opening=False) == (bf.JOB, None)
    failed = _build_job("failed", d, ended=_today_stamp())
    assert bf.settle(bf.DETAILS, failed, None, None, opening=True) == (bf.JOB, None)
    assert bf.settle(bf.DETAILS, failed, None, BUILD_JOB, opening=True) == (bf.DETAILS, None)
    assert bf.settle(bf.FORM, failed, None, None, opening=True) == (bf.FORM, None)
    old = _build_job("failed", d, ended="2026-01-02T03:04:05Z")
    assert bf.settle(bf.DETAILS, old, None, None, opening=True) == (bf.DETAILS, None)
    assert bf.settle(bf.DETAILS, old, BUILD_JOB, None, opening=True) == (bf.JOB, None)
    done = _build_job("completed", d)
    assert bf.settle(bf.JOB, done, None, None, opening=False) == (bf.DETAILS, "hpo-2026-11")
    assert bf.settle(bf.DETAILS, done, BUILD_JOB, None, opening=False) == (bf.DETAILS,
                                                                           "hpo-2026-11")
    assert bf.settle(bf.DETAILS, done, None, None, opening=True) == (bf.DETAILS, None)
    assert bf.settle(bf.JOB, done, BUILD_JOB, BUILD_JOB, opening=False) == (bf.DETAILS, None)
    # Interrupted after its publish is complete (§4.4): as done.
    late = _build_job("interrupted", d, after_publish=True)
    assert bf.settle(bf.JOB, late, None, None, opening=False) == (bf.DETAILS, "hpo-2026-11")
    assert bf.settle(bf.JOB, None, None, None, opening=False) == (bf.DETAILS, None)


def test_a_refusal_printed_after_a_traceback_is_the_builds_reason_alone():
    """The planner, 2026-12-08: a traceback in a job's output is one line in its tail
    (`training_manager.OutputTail`, R-INT1-2), so `build_reason` met that line, not a
    traceback, and joined it with the refusal the child printed after it ("An unexpected
    error, … Ref: UnpicklingError Not imported: …"). The refusal printed after it is the
    reason alone, as it was when the tail held the traceback; with nothing after it, the
    one line is. A record an older service kept with the traceback itself is read back by
    the same rule (`stored_output`; the recheck's RC-LEAK-2: it gave its last line, which is
    the exception's text where nothing followed): an interpreter's traceback ends at the
    program's own next line, so words printed after it with no log record's form are read as
    its message, as the live tail reads them. Read through the runner's own tail and failure
    words."""
    from src.api.services import training_manager as tm

    job = "package_import-20261208-071500-abc123"
    tail = tm.OutputTail(job)
    output = ["2026-12-08 07:15:00,100 - scripts.import_package - INFO - Reading the package",
              "2026-12-08 07:15:01,200 - scripts.import_package - WARNING - unreadable checkpoint",
              f"{tm.TRACEBACK_MARK}{tm.TRACEBACK_HEAD}",
              f'{tm.TRACEBACK_MARK}  File "/srv/secret/loader.py", line 3, in load',
              f"{tm.TRACEBACK_MARK}_pickle.UnpicklingError: invalid load key, '<' at /srv/secret/x.pt",
              "Not imported: the package's model.pt cannot be read as a checkpoint."]
    kept = [line for raw in output for line in tail.feed(raw)] + tail.close()
    assert kept[-2] == tm.unexpected_output_line(job, "UnpicklingError"), kept
    message = "Process exited with code 1\n\n--- Last output ---\n" + "\n".join(kept)
    assert bf.build_reason(message) == ("Not imported: the package's model.pt cannot be read as "
                                        "a checkpoint.")
    alone = "Process exited with code 1\n\n--- Last output ---\n" + "\n".join(kept[:-1])
    assert bf.build_reason(alone) == tm.unexpected_output_line(job, "UnpicklingError")
    older = tm.stored_output(job, "x\n\n--- Last output ---\nTraceback (most recent call last):\n"
                                  "  File \"a\"\nValueError: bad\nNot built: the selection is empty.")
    assert bf.build_reason(older) == tm.unexpected_output_line(job, "ValueError")


def test_a_failed_build_leads_with_its_reason_and_the_form_is_refilled_once(built, monkeypatch):
    """B4: a failed build's place leads with "✕ Not built: <its first sentence>", says that
    nothing was published and that the form keeps its values, its long reason, the stage it
    reached and its job behind one "Details ›"; the form is refilled from the job's record
    (`BuildForm.from_inputs`) the first time it is shown, never over the reader's edits after
    (a tick's redraw kept writing the record's values back), and the primary is Build again."""
    words = (" is 2,400, which cannot cover the 2,914 diseases allocated to training. Every "
             "allocated disease must receive at least one sample.")
    tail = ("Process exited with code 1\n\n--- Last output ---\n"
            "2026-11-29 07:53:01,100 - src.kg.workspace_build - INFO - Loading MONDO\n"
            f"num_train{words} Nothing was written: /srv/secret-root/ws/.build-x")
    # The child reports which number its refusal is about (`JobProgress.refused`), and the
    # page names it by its label (T08, 2026-11-30, DS-9/D3: the lead read "✕ Not built:
    # num_train=2400 cannot cover 2914 allocated diseases", the request's parameter).
    job = _build_job("failed", built["digests"],
                     progress={"stage": "writing", "refused": {"num_train": words}},
                     error=tail, ended=_today_stamp())
    assert bf.build_reason(tail).startswith("num_train is 2,400, which cannot cover")
    assert bf.build_reason("Process exited with code 1") == "Process exited with code 1"
    from src.api.services import training_manager as tm

    stored = tm.stored_output("workspace_build-20261129-075301-abc123",
                              "x\n\n--- Last output ---\nTraceback (most recent call last):\n"
                              "  File \"a\"\nValueError: bad")
    assert bf.build_reason(stored) == tm.unexpected_output_line(
        "workspace_build-20261129-075301-abc123", "ValueError")
    _no_build(monkeypatch, job)
    demo, ctx, fns = _page()
    opening = fns["_opening"]
    data = dsp.read_datasets()
    values = list(bf.values_of([None] * len(bf.FIELDS)).values())
    inputs = [dsp.WORKSPACES, data, bf.DETAILS, None, None, [], OPERATOR_ACCESS, None, {}, None,
              *values]
    out = opening.fn(*inputs)
    place, closed, touched, seen, done, *rest = out
    drawn = dict(zip(_DRAWN, rest))
    assert place == bf.JOB and done == gr.update() and touched == list(bf.FIELDS)
    lead = drawn["lead"]
    assert _text(lead).startswith("✕ Not built: Train samples is 2,400, which cannot cover "
                                  "the 2,914 diseases allocated to training. Nothing was "
                                  "published. The form keeps its values"), _text(lead)
    assert "num_train" not in _text(lead)
    assert "Write the files" in lead and BUILD_JOB in lead and "<details" in lead
    assert ";" not in _text(lead) and "secret" not in lead
    assert drawn["name"]["value"] == "hpo-2026-11" and drawn["num_train"]["value"] == 2400
    assert drawn["build"]["value"] == bf.BUILD_AGAIN and drawn["close"]["visible"] is True
    # The next tick: the reader has changed the name meanwhile; the record is not written back.
    again = opening.fn(dsp.WORKSPACES, data, place, None, closed, touched, OPERATOR_ACCESS,
                       None, drawn["drawn"], None,
                       *[("mine" if k == "name" else None) for k in bf.FIELDS])
    assert dict(zip(_DRAWN, again[5:]))["name"] == gr.update(interactive=True)
    # Cancelled and interrupted: a grey lead, nothing published, the form kept.
    for status, words in (("cancelled", "○ Cancelled at"), ("interrupted",
                                                           "○ Interrupted when the service stopped.")):
        ended = bf.ended_html({**job, "status": status})
        assert _text(ended).startswith(words) and "Nothing was published." in _text(ended)
        assert "shep-st-error" not in ended


def test_a_published_build_selects_its_workspace_and_changes_nothing_served(built, monkeypatch):
    """B5 and A19: a build this tab started or watched that published selects its new
    workspace in the list, whose details open with "● New: your build published it."; the
    primary stays Use for training ›, which writes this tab's run bar only. Neither the
    build's handlers nor the selection they write touch the served model."""
    demo, ctx, fns = _page()
    built_fn = fns["_built"]
    assert ctx.served_model_changed not in built_fn.outputs
    assert ctx.training_workspace not in built_fn.outputs
    out = built_fn.fn({"name": "fixture-2026-11", "at": 1}, None, None, OPERATOR_ACCESS, None)
    data, selected, fresh = out[:3]
    header, table, details = out[3:6]
    assert selected == fresh["name"] == "fixture-2026-11"
    assert _text(details).startswith(f"Selected workspace ● record verified ● {bf.NEW_LINE}")
    assert 'aria-current="true"' in re.search(r'<tr[^>]*data-key="fixture-2026-11"[^>]*>',
                                              table).group(0)
    # Another row chosen: its details have no New line.
    assert bf.NEW_LINE not in dsp.details_html(data, "other", dsp.fresh_line("fixture-2026-11"))
    for name in ("_on_new", "_on_field", "_on_build", "_on_cancel", "_built", "_opening",
                 "_redraw", "_use"):
        for fn in (f for f in demo.fns.values() if f.name == name):
            assert ctx.served_model_changed not in fn.outputs, name
    assert _use_outputs(fns["_use"]) == [ctx.training_workspace, "shep-ds-use-note",
                                         *ctx.nav_outputs]


def test_the_details_list_the_sources_joined_by_digest_to_the_receipts(built, tmp_path,
                                                                       monkeypatch):
    """W3: the selected workspace's Sources (4), by role in the order a build reads them, each
    its declared release, its 12-hex digest and how it was acquired, joined by digest to the
    source store's receipts. A file the store no longer keeps reads "Not kept here" for how
    it was acquired (review UX-5; and Unknown for an annotation file's version, whose release
    no record declares); a synthetic workspace names no source and draws no group."""
    from tests.fixtures.registered_cohort import write_demo_workspace

    data = dsp.read_datasets()
    html = dsp.sources_group_html(data, next(x for x in data["rows"]
                                             if x["name"] == "fixture-2026-11"))
    rows = [_text(row) for row in re.findall(r"<tr>(.*?)</tr>", html)][1:]
    d = built["digests"]
    # K01 part 2, fix round 2 (P2-1, 2026-12-21): the fixture's build named its files by path and
    # recorded the HPO trio it parsed, so its disease annotations read the release the build
    # parsed (2026-09-01), never the version they declare (2026-09-02).
    # K01 part 2, fix round 4 (D2, 2026-12-21): the gene file, of which its record holds no
    # release, says so first, then this server's receipt now (the record's words alone).
    assert rows == [f"MONDO 2026-11-03 {d['mondo'][:12]} From the import folder",
                    f"HPO 2026-09-01 {d['hpo'][:12]} From the import folder",
                    f"Disease annotations 2026-09-01 {d['phenotype_hpoa'][:12]} From the import folder",
                    f"Gene annotations ○ {dsp.NOT_RECORDED_AT_BUILD} · {dsp.KEPT_HERE_UNDECLARED} "
                    f"{d['genes_to_phenotype'][:12]} From the import folder"]
    assert _text(html).startswith("Sources (4)")
    # The store no longer holds the files: the record's releases, each file not kept here.
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(tmp_path))
    data = dsp.read_datasets()
    html = dsp.sources_group_html(data, data["rows"][0])
    rows = [_text(row) for row in re.findall(r"<tr>(.*?)</tr>", html)][1:]
    # K01 part 2, fix round 4 (D2, 2026-12-21): its record's release, as recorded at build.
    assert rows[0] == f"MONDO 2026-11-03, {dsp.RECORDED_AT_BUILD} {d['mondo'][:12]} ○ {r.NOT_KEPT_HERE}"
    # KG K01 commit 6 (D1.11): the fixture's build named its files by path, as its build record
    # says, so an annotation file no longer kept reads that no receipt said its version.
    # K01 part 2, fix round 2 (P2-1, 2026-12-21): after the release its record says it had.
    assert rows[2] == (f"Disease annotations 2026-09-01, {dsp.RECORDED_AT_BUILD} ○ {dsp.BUILT_BY_PATH} "
                       f"{d['phenotype_hpoa'][:12]} ○ {r.NOT_KEPT_HERE}")
    write_demo_workspace(tmp_path / "ws" / "demo")
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "ws"))
    data = dsp.read_datasets()
    assert dsp.sources_group_html(data, data["rows"][0]) == ""


def test_a_files_builds_table_cell_names_its_two_ontology_releases_each_whole(built):
    """§4.4: the Workspaces table's Sources cell names the two ontology releases, each by
    its release ("2026-09-01", the full declared version in the details), and each is one
    fact, never broken inside where its line holds it (the layout walk's chain-break: "HPO
    hp/releases/" / "2026-09-01"). The annotation files a build now records, whose releases
    none declares, are named in the details' Sources group, not here. Fails at f5f7f28: the
    cell read "MONDO releases/2026-11-03 · HPO hp/releases/2026-09-01 · PHENOTYPE_HPOA
    release not declared · GENES_TO_PHENOTYPE release not declared"."""
    data = dsp.read_datasets()
    row = next(x for x in data["rows"] if x["name"] == "fixture-2026-11")
    cell = r.sources_html(row)
    assert _text(cell) == "MONDO 2026-11-03 · HPO 2026-09-01"
    assert cell.count('class="shep-fact"') == 2
    assert r.sources_text(row["declared_releases"]) == "MONDO 2026-11-03 · HPO 2026-09-01"
    assert r.release_words("hp/releases/2026-09-01") == "2026-09-01"
    assert r.release_words("2026-09-02") == "2026-09-02" and r.release_words(None) == ""


def test_only_what_waits_on_the_data_slot_dims_while_a_data_job_runs(built):
    """A09: while a download holds the data slot, New workspace… and Build wait beside its
    need; the list, the details and Close stay usable. While a build runs and the details'
    place shows a workspace, the line beside New workspace… offers the build again."""
    data = dsp.read_datasets()
    values = {**bf.fresh_values(data), "name": "fresh", "mondo": built["digests"]["mondo"],
              "num_train": 200, "num_val": 50}
    ready = _draw(data, values=values)
    assert ready["build"]["interactive"] is True and ready["foot"] == ""
    assert ready["new"]["interactive"] is True and ready["new_note"] == ""
    download = _slot("sources", "sources-20261129-074500-abcdef")[0]
    slot = {"kind": "sources", "noun": "A source download", "job_id": download["job_id"],
            "status": "running"}
    waiting = _draw(data, slot=slot, values=values)
    assert waiting["build"]["interactive"] is False and waiting["close"]["visible"] is True
    assert _text(waiting["foot"]) == "○ A source download is running."
    assert _text(waiting["new_note"]) == "○ A source download is running."
    build_slot = {"kind": "build", "noun": "A workspace build", "job_id": BUILD_JOB,
                  "status": "running"}
    shown = _draw(data, _build_job("running", built["digests"]), build_slot, bf.DETAILS)
    assert _text(shown["new_note"]) == f"○ A workspace build is running. {bf.SHOW_BUILD}"
    assert 'data-act="show"' in shown["new_note"]
    assert shown["details"]["visible"] is True and shown["panel"]["visible"] is False


def test_new_workspace_waits_for_both_folders_beside_each_ones_phrase(tmp_path, monkeypatch):
    """§2.10: a build needs the workspaces folder and the source files folder. With either
    unset, New workspace… is dimmed beside that folder's phrase (R-WHY), never a form that
    can only be refused."""
    monkeypatch.setattr(dsp, "read_status", lambda: (None, "x"))
    monkeypatch.delenv("SHEPHERD_WORKSPACES_ROOT", raising=False)
    monkeypatch.delenv("SHEPHERD_SOURCES_DIR", raising=False)
    _no_build(monkeypatch)
    data = dsp.read_datasets()
    update, line = bf.new_state(data, None, None, bf.DETAILS, OPERATOR_ACCESS)
    assert update["interactive"] is False and "Needs a workspaces folder" in line
    (tmp_path / "ws").mkdir()
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "ws"))
    data = dsp.read_datasets()
    update, line = bf.new_state(data, None, None, bf.DETAILS, OPERATOR_ACCESS)
    assert update["interactive"] is False and "Needs a source files folder" in line
    (tmp_path / "src").mkdir()
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(tmp_path / "src"))
    data = dsp.read_datasets()
    assert bf.new_state(data, None, None, bf.DETAILS, OPERATOR_ACCESS) == (
        {"value": bf.NEW, "interactive": True}, "")
    # A role with no ready file says so under its select, and where to get one.
    note = bf.pick_note_html("mondo", bf.fresh_values(data), {}, [], data)
    assert _text(note) == "○ No MONDO file is ready. Get one in Sources."


@pytest.mark.parametrize("stage", ["folder", "folder_check"])
@pytest.mark.parametrize("errno_name", sorted(["EMFILE", "ENFILE", "EIO", "EACCES", "EPERM"]))
def test_a_kept_file_whose_role_folder_the_system_refuses_is_said_so_never_absent(
        built, monkeypatch, caplog, stage, errno_name):
    """**N3 fix round 2, N2** (BACKLOG 122; the probe of wt/n3's head 4f878690, 2026-12-20):
    the build form's choices and a workspace's Sources group read the source store's list
    by `build_form.read_source_files`, which kept its items only. A role whose folder the
    system refused to list or check (`Listing.unread`, fix round 1, F2; before it, every
    role, by the whole list's problem) was taken for one that holds nothing: the build form
    said "○ No HPO file is ready. Get one in Sources." (and Build's line "Get a HPO file in
    Sources first."), a Get of that role refused too, and the Sources group "○ Not kept
    here" with, for a workspace a package brought, "Import its workspace package with the
    source files to keep them here.", though the file is kept and a build resolves it. Now
    each says the folder at its stage, in the class's words, with the administrator's step,
    as Datasets › Sources says it (the root as "<sources>"): under the HPO select, Build's
    line "The HPO files cannot be read now.", the group's HPO row "✕ Cannot be read" and the
    words after the table, no package import offered; never the system's text or the root;
    the service log has the read once, with the exception; the next drawing, the fault
    gone, offers the file and reads its receipt."""
    import errno
    import logging
    from html import unescape

    from src.config.system_refusals import NEXT_STEP, words
    from tests.fixtures.refused_reads import CLASSES

    d, sources = built["digests"], built["sources"]
    folder = sources / "hpo"
    marker = f"N3_DATASETS_{stage}_{errno_name}"
    code = getattr(errno, errno_name)
    armed = {"on": True}
    real_iterdir, real_stat = Path.iterdir, Path.stat

    def listed(path):
        if armed["on"] and stage == "folder" and path == folder:
            raise OSError(code, marker, str(path))
        return real_iterdir(path)

    def stated(path, *args, **kwargs):
        if armed["on"] and stage == "folder_check" and path == folder:
            raise OSError(code, marker, str(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "iterdir", listed)
    monkeypatch.setattr(Path, "stat", stated)
    verb, at = {"folder": ("list", "cannot be listed"),
                "folder_check": ("check", "cannot be checked")}[stage]
    said = (f"<sources>/hpo {at} ({words(CLASSES[errno_name], verb)}). "
            f"{NEXT_STEP[CLASSES[errno_name]]}")
    def drawn():
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            data = dsp.read_datasets()
        logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
        values = {**bf.fresh_values(data), "name": "fresh", "mondo": d["mondo"],
                  "num_train": 200, "num_val": 50}
        row = dict(next(x for x in data["rows"] if x["name"] == "fixture-2026-11"))
        row["imported"] = {"imported_at": "2026-12-19T00:00:00Z"}
        parts = {"hpo": bf.pick_note_html("hpo", values, {}, [], data),
                 "mondo": bf.pick_note_html("mondo", bf.fresh_values(data), {}, [], data),
                 "build": bf.build_state(values, bf.problems_of(values, bf.form_roots()), None,
                                         data, OPERATOR_ACCESS)[1],
                 "group": dsp.sources_group_html(data, row)}
        shown = json.dumps({"unread": data.get("sources_unread"),
                            "files": data["source_files"]}) + "".join(parts.values())
        assert [text for text in (marker, "Errno", "OSError", str(sources)) if text in shown] == []
        return {key: unescape(_text(html)) for key, html in parts.items()}, data, len(logged)

    parts, data, logged = drawn()
    assert parts["hpo"] == f"✕ {said}"
    assert parts["mondo"] == "2 files are ready: choose one. A build never picks for you."
    assert parts["build"] == "○ The HPO files cannot be read now."
    group = parts["group"]
    # K01 part 2, fix round 2 (P2-1, 2026-12-21): the row is a package's workspace, so its HPO
    # cell reads the release its build record says, as recorded where it was built.
    hpo = f"HPO 2026-09-01, {dsp.RECORDED_THERE} {d['hpo'][:12]}"
    assert f"{hpo} ✕ {r.FOLDER_UNREAD}" in group, group
    # K01 part 2, fix round 4 (D2, 2026-12-21): MONDO, named by path, reads the release its
    # record's declaration gives, as recorded where it was built, as HPO does.
    assert f"MONDO 2026-11-03, {dsp.RECORDED_THERE} {d['mondo'][:12]} From the import folder" in group
    assert r.NOT_KEPT_HERE not in group and dsp.SOURCES_NOT_KEPT_NEXT not in group, group
    # The refusal ends the group's facts; Build from these sources… (KG K01 commit 6), locked
    # for this request's default access, closes the group after them.
    assert group.endswith(f"✕ {said} 🔒 {bf.BUILD_FROM} Operator controls only"), group
    assert [f["role"] for f in data["source_files"]].count("hpo") == 0
    assert logged == 1
    armed["on"] = False
    parts, data, logged = drawn()
    # KG K01 commit 6 (D1.8): the chosen file's facts under its select, once it is read.
    assert parts["hpo"] == "hp.obo · release declared · From the import folder"
    assert parts["build"] == ""
    assert f"{hpo} From the import folder" in parts["group"]
    assert not data.get("sources_unread") and logged == 0


@pytest.mark.parametrize("stage", ["receipt", "listing", "check", "digest_check"])
@pytest.mark.parametrize("errno_name", sorted(["EMFILE", "ENFILE", "EIO", "EACCES", "EPERM"]))
def test_a_kept_file_whose_own_read_the_system_refuses_is_said_so_never_absent(
        built, monkeypatch, caplog, stage, errno_name):
    """**N3 fix round 3, P3-1 to P3-3** (BACKLOG 122; the probe of wt/n3's head a648cd25,
    2026-12-20): N2's shape at a kept file's own reads (its receipt's read, its digest
    folder's listing, its file's check, its digest folder's check). The store listed the
    file with its refusal, and its readers took it for one not kept: the build form said "○
    No HPO file is ready. Get one in Sources." and Build's line "Get a HPO file in Sources
    first." (with the file chosen too, before the service's own words), the workspace's
    Sources group "○ Unknown", and Export…'s source files box "○ Not all 4 are kept here:
    HPO."; a refused check of its digest folder raised the system's error out of the build's
    check and out of Export…'s plan. Now each says the read at its stage, in the class's
    words, with the administrator's step, as Datasets › Sources says it (the root as
    "<sources>"), the box drawn as a refusal (✕, not ticked); never the system's text or the
    root; the log has the read once a drawing; the next drawing, the fault gone, offers the
    file and its export."""
    import errno
    import logging
    from html import unescape

    from src.config.system_refusals import NEXT_STEP, words
    from src.webui.components import datasets_packages as dpk
    from src.webui.components import package_panel as pp
    from tests.fixtures.refused_reads import CLASSES

    d, sources = built["digests"], built["sources"]
    directory = sources / "hpo" / d["hpo"]
    [receipt] = directory.glob("receipt-*.json")
    [kept] = [p for p in directory.iterdir() if not p.name.startswith("receipt-")]
    marker = f"N3_FIX3_DATASETS_{stage}_{errno_name}"
    code = getattr(errno, errno_name)
    armed = {"on": True}
    real_open, real_iterdir, real_lstat, real_stat = Path.open, Path.iterdir, Path.lstat, Path.stat

    def refused(path):
        raise OSError(code, marker, str(path))

    def opened(path, *args, **kwargs):
        if armed["on"] and stage == "receipt" and path == receipt:
            refused(path)
        return real_open(path, *args, **kwargs)

    def listed(path):
        if armed["on"] and stage == "listing" and path == directory:
            refused(path)
        return real_iterdir(path)

    def checked(path):
        if armed["on"] and stage == "check" and path == kept:
            refused(path)
        return real_lstat(path)

    def stated(path, *args, **kwargs):
        if armed["on"] and stage == "digest_check" and path == directory:
            refused(path)
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(Path, "iterdir", listed)
    monkeypatch.setattr(Path, "lstat", checked)
    monkeypatch.setattr(Path, "stat", stated)
    verb = {"receipt": "read", "listing": "list", "check": "check", "digest_check": "check"}[stage]
    step = NEXT_STEP[CLASSES[errno_name]]
    stage_words = f"({words(CLASSES[errno_name], verb)}). {step}"
    # K01 part 2, fix round 5 (the fifth probe's F4, 2026-12-21): the digest folder is named by
    # the file it holds, never by its path.
    folder = f"The directory for the hpo file {d['hpo'][:12]}"
    said = {"receipt": f"The receipt {receipt.name} cannot be read {stage_words}",
            "listing": f"{folder} cannot be listed {stage_words}",
            "check": f"{kept.name} cannot be checked {stage_words}",
            "digest_check": f"{folder} cannot be checked {stage_words}"}[stage]
    # After "HPO: " the store's words go on as written ("the receipt …").
    named = "HPO: " + (said[0].lower() + said[1:] if stage != "check" else said)

    def drawn():
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            data = dsp.read_datasets()
        logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
        values = {**bf.fresh_values(data), "name": "fresh", "mondo": d["mondo"],
                  "num_train": 200, "num_val": 50}
        # Build again's form: the kept file chosen, and touched.
        chosen = {**values, "hpo": d["hpo"]}
        problems = bf.problems_of(chosen, bf.form_roots())
        row = dict(next(x for x in data["rows"] if x["name"] == "fixture-2026-11"))
        row["imported"] = {"imported_at": "2026-12-19T00:00:00Z"}
        read = dpk.read_export("fixture-2026-11", {"sources": True})
        box = pp.sources_box(read["plan"], control=dpk.SOURCES_ID)
        parts = {"hpo": bf.pick_note_html("hpo", values, {}, [], data),
                 "chosen": bf.pick_note_html("hpo", chosen, problems, ["hpo"], data),
                 "build": bf.build_state(values, bf.problems_of(values, bf.form_roots()), None,
                                         data, OPERATOR_ACCESS)[1],
                 "group": dsp.sources_group_html(data, row),
                 "export": box.html}
        shown = json.dumps({"files": data["source_files"], "problems": problems,
                            "read": read["problem"]}) + "".join(parts.values())
        assert [text for text in (marker, "Errno", "OSError", str(sources)) if text in shown] == []
        return ({key: unescape(_text(html)) for key, html in parts.items()}, data, len(logged),
                problems, box)

    parts, data, logged, problems, box = drawn()
    assert parts["hpo"] == f"✕ {said}"
    assert parts["chosen"] == f"✕ {said}" and problems["hpo"] == named
    assert parts["build"] == "○ The HPO files cannot be read now."
    group = parts["group"]
    # K01 part 2, fix round 2 (P2-1, 2026-12-21): the row is a package's workspace, so its HPO
    # cell reads the release its build record says, as recorded where it was built.
    hpo = f"HPO 2026-09-01, {dsp.RECORDED_THERE} {d['hpo'][:12]}"
    assert f"{hpo} ✕ {r.FOLDER_UNREAD}" in group, group
    assert r.NOT_KEPT_HERE not in group and dsp.SOURCES_NOT_KEPT_NEXT not in group, group
    # The refusal ends the group's facts; Build from these sources… (KG K01 commit 6), locked
    # for this request's default access, closes the group after them.
    assert group.endswith(f"✕ {said} 🔒 {bf.BUILD_FROM} Operator controls only"), group
    assert not box.interactive and parts["export"] == f"✕ {named}", parts["export"]
    assert logged == 1
    armed["on"] = False
    parts, data, logged, problems, box = drawn()
    # KG K01 commit 6 (D1.8): the chosen file's facts under its select, once it is read.
    assert parts["hpo"] == "hp.obo · release declared · From the import folder"
    assert parts["build"] == "" and "hpo" not in problems
    assert f"{hpo} From the import folder" in parts["group"]
    assert box.interactive and parts["export"].startswith("The 4 files it was built from")
    assert logged == 0


def test_a_role_with_two_unread_files_one_with_two_refused_receipts_says_each_step_once(
        tmp_path, monkeypatch):
    """**N3 fix round 7, the sweep: the build form's note for a role** (BACKLOG 122,
    2026-12-21; `build_form.unread_words`): two kept HPO files, no ready one; the first has two
    receipts whose reads the system refuses by two classes (EIO, EACCES), the second one
    refused by the first class (EIO). The note said each file's words without its last step,
    found by the end of its words, so the first file's other step stayed inside its facts and
    the second file's step came again ("… service log … The receipt … service log …"). Now
    each file's facts and steps come from the store's field (`SourceItem.steps`): the facts,
    then each distinct step once."""
    import errno
    import hashlib
    from html import unescape

    from src.config.system_refusals import NEXT_STEP, words
    from src.kg import source_store

    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "sources"
    sources = tmp_path / "sources"
    sources.mkdir()
    data = (fixtures / "hp.obo").read_bytes()
    for number, content in enumerate((data, data + b"\n! another release\n")):
        staged = sources / f".stage-{number}"
        staged.write_bytes(content)
        source_store.publish(sources, "hpo", staged, source_store.Receipt(
            role="hpo", sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content),
            filename="hp.obo", declared_version=None, verification="buildable",
            method="server_file", locator="hp.obo", resolved=(), counts={"rows": 1},
            acquired_at="2026-12-20T00:00:00Z", job_id="sources-20261220-000000-abcdef"))
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(sources))
    two, one = sorted((sources / "hpo").iterdir())
    [first] = two.glob("receipt-*.json")
    second = first.with_name(first.name.replace("receipt-2", "receipt-3", 1))
    shutil.copyfile(first, second)
    [only] = one.glob("receipt-*.json")
    faults = {first: errno.EIO, second: errno.EACCES, only: errno.EIO}
    real_open = Path.open

    def opened(path, *args, **kwargs):
        if path in faults:
            raise OSError(faults[path], "N3_FIX7_FORM", str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    files, _notice, unread = bf.read_source_files()
    form = {"source_files": files, "sources_unread": unread}
    other, denied = words("other", "read"), words("permission", "read")
    expected = (f"The receipt {first.name} cannot be read ({other}). The receipt {second.name} "
                f"cannot be read ({denied}). The receipt {only.name} cannot be read ({other}). "
                f"{NEXT_STEP['other']} {NEXT_STEP['permission']}")
    assert bf.unread_words(form, "hpo") == expected, bf.unread_words(form, "hpo")
    note = unescape(_text(bf.pick_note_html("hpo", bf.fresh_values(form), {}, [], form)))
    assert note == f"✕ {expected}", note
    assert "N3_FIX7_FORM" not in json.dumps(files) + note


@pytest.mark.parametrize("read", ["record", "manifest"])
@pytest.mark.parametrize("errno_name", sorted(["EMFILE", "ENFILE", "EIO", "EACCES", "EPERM"]))
def test_export_s_source_files_box_says_a_refused_record_read_never_names_none(
        built, monkeypatch, read, errno_name):
    """**N3 fix round 4, P4-1** (BACKLOG 122; the probe of wt/n3's head 893de11f,
    2026-12-20): Export…'s Include the source files box said "○ It names no source files.",
    dimmed and unticked, for a workspace whose dataset record (R2) or manifest the system
    refused to read, while the same form's workspace line said R2's words. Now the box is a
    refusal (✕, not ticked) in the read's words without a server path, never that the
    workspace names no source files; the next drawing, the fault gone, offers the 4 files."""
    import errno
    from html import unescape

    from src.config.system_refusals import NEXT_STEP, words
    from src.webui.components import datasets_packages as dpk
    from src.webui.components import package_panel as pp
    from tests.fixtures.refused_reads import CLASSES

    ws = (built["root"] / "fixture-2026-11").resolve()
    target = ws / ("kg.provenance.json" if read == "record" else "split_manifest.json")
    marker = f"N3_FIX4_BOX_{read}_{errno_name}"
    code = getattr(errno, errno_name)
    armed = {"on": True}
    real_open = Path.open

    def opened(path, *args, **kwargs):
        if armed["on"] and os.path.realpath(path) == str(target):
            raise OSError(code, marker, str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    said, step = words(CLASSES[errno_name], "read"), NEXT_STEP[CLASSES[errno_name]]
    place = "<workspaces>/fixture-2026-11"
    expected = (f"✕ {place}/kg.provenance.json could not be read ({said}), so whether it is "
                f"the record {place}/split_manifest.json binds cannot be established "
                f"(unverifiable). {step}" if read == "record"
                else f"✕ {place}/split_manifest.json could not be read ({said}). {step}")
    box = pp.sources_box(dpk.read_export("fixture-2026-11", {"sources": True})["plan"],
                         control=dpk.SOURCES_ID)
    text = unescape(_text(box.html))
    assert text == expected, text
    assert not box.interactive
    assert [part for part in (marker, "Errno", "OSError", str(ws)) if part in box.html] == []
    armed["on"] = False
    box = pp.sources_box(dpk.read_export("fixture-2026-11", {"sources": True})["plan"],
                         control=dpk.SOURCES_ID)
    assert box.interactive and unescape(_text(box.html)).startswith("The 4 files it was built from")


def test_the_build_view_is_wired_in_the_selection_group_and_polls_off_the_queue(monkeypatch):
    """The build's writers of the page run in the Datasets selection group; Build and Cancel
    build in the data acts' one group (a start and a cancel never overlap, Get's included);
    the page's data views share one tick (each listener a tick is one more request on every
    page: a second one made the shared help walk's wait for a quiet page time out under
    load), which reads only the runner's memory off the queue and hands a change to the
    view shown; the opening and a view chosen are followed by the build's read (A08)."""
    from src.webui.components import sources_view as sv

    demo, ctx, fns = _page()
    # The build's own writers, by their module: another view's handler of the same name
    # (Evaluation data's Close, since L-intake-eval's phase B merged, 2026-11-29) is not one.
    builds = (bf.__name__, dsp.__name__)
    for name in ("_on_new", "_on_field", "_on_close", "_on_show", "_opening", "_redraw",
                 "_built"):
        found = [f for f in demo.fns.values() if f.name == name and f.fn.__module__ in builds]
        assert found, name
        for fn in found:
            assert (fn.concurrency_id, fn.concurrency_limit) == (dsp.DATASETS_SELECTION, 1), name
    for name in ("_on_build", "_on_cancel"):
        assert (fns[name].concurrency_id, fns[name].concurrency_limit) == (sv.ACT_CONCURRENCY, 1)
    # One listener a tick: the data views' poll with the package jobs' watch composed onto it
    # (`datasets_packages.watch_poll`, lane P5-D: the location, the view and three sights in,
    # three sights and hand-offs out).
    from src.webui.components import datasets_packages as dp

    # Since LR4p3 the page adds the data jobs' marks after them (`datasets_page.with_job_marks`).
    polls = [fn for fn in demo.fns.values() if fn.name in ("_poll", "_page_tick")
             and fn.fn.__module__ in (sv.__name__, dp.__name__, dsp.__name__)]
    assert len(polls) == 1 and polls[0].queue is False and polls[0].fn.__module__ == dsp.__name__
    assert polls[0].targets == [(ctx.timer_fast._id, "tick")]
    assert len(polls[0].inputs) == 5 and len(polls[0].outputs) == 7
    assert polls[0].outputs[-1].elem_id == dsp.JOB_MARKS_ID
    # Workspaces shown: the build's latest job is read and handed to the build view only.
    from src.api.services.training_manager import training_manager

    reads = []
    monkeypatch.setattr(training_manager, "last_job", lambda kind: reads.append(kind) or
                        _build_job("running", {}))
    monkeypatch.setattr(training_manager, "running_jobs", lambda: _slot())
    poll = sv.data_job_poll({sv.VIEW: sv.JOB_KIND, bf.VIEW: bf.JOB_KIND})
    out = poll(sv.PAGE, bf.VIEW, None, None)
    assert reads == ["build"] and out[:2] == [gr.update(), gr.update()]
    assert out[2]["job"][0] == BUILD_JOB and out[3]["at"]
    assert poll(sv.PAGE, bf.VIEW, None, out[2]) == [gr.update()] * 4
    assert poll("training", bf.VIEW, None, None) == [gr.update()] * 4
    openings = [fn for fn in demo.fns.values() if fn.name == "_opening"]
    assert len(openings) == 2     # the page's opening and a view chosen


def test_the_builds_new_public_names_have_production_callers():
    """A22: every public name G2 adds is called by the production code that needs it."""
    import inspect

    from src.webui.components import renderers as rr
    from src.webui.components import sources_view as sv
    from src.webui.components import workspaces as ws

    source = "".join(inspect.getsource(m) for m in (bf, dsp, sv, rr, ws))
    names = [*bf.__all__, "SOURCE_ROLE_NAMES", "ACQUIRED_WORDS", "job_state_html", "job_mark",
             "job_time", "source_row_html", "source_version_html", "acquired_words",
             "progress_words", "release_words", "record_sources", "server_words",
             "own_sentences", "data_job_poll", "data_slot"]
    for name in names:
        assert len(re.findall(rf"\b{re.escape(name)}\b", source)) >= 2, name


#: The build's parts as drawn (§12's geometry): the panel and its scroll body, Build, Cancel
#: build, New workspace…, the four selects' and five numbers' tops, the stages, the lead.
# --------------------------------------------------------------------------- races (A18)
# Through the page served by Gradio (`served_page.ServedSession`), the event order controlled
# by holding one handler inside its work until the test releases it, never by a sleep.
def _held(real, hold, entered, release):
    """`real`, held inside its call while `hold` is set (once), with its own signature, so
    Gradio still hands it the event and the request."""
    import functools

    @functools.wraps(real)
    def held(*args, **kwargs):
        if hold.is_set():
            hold.clear()
            entered.set()
            assert release.wait(30), "never released"
        return real(*args, **kwargs)

    return held


def test_build_right_after_a_source_change_submits_the_file_just_chosen(built, monkeypatch):
    """**A18: Build right after a source change** (controlled order, no sleep). The form holds
    a buildable choice (MONDO's newer file); the reader chooses the older one and presses
    Build workspace while that choice's check (`_on_field`, in the selection group) is still
    held. Build hands the service the older file's digest, exactly as chosen, with the other
    three as drawn: the form's values are the ones on the screen when Build is pressed, never
    the ones its last drawing kept (a Build reading the drawn values started the newer file:
    G3's mutations record)."""
    import threading

    from src.api.services import workspace_builds
    from tests.fixtures.datasets_states import clicked, join_data, listener
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import ServedSession, served

    operator_mode(monkeypatch)
    asked = []
    monkeypatch.setattr(workspace_builds, "start_build", lambda form, names=None: asked.append(form) or {
        "success": True, "job_id": BUILD_JOB, "status": "running", "error": None})
    hold, entered, release = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(bf, "_on_field", _held(bf._on_field, hold, entered, release))
    digests, older = built["digests"], built["older"]
    form = {bf.NAME_ID: "fresh", **{bf.pick_id(role): sha for role, sha in digests.items()},
            **{bf.number_id(key): value for key, value in (
                ("num_train", 200), ("num_val", 50), ("val_disease_fraction", 0.2),
                ("sample_seed", 7), ("feature_dim", 64))}}
    demo, _ctx, _fns = _page()
    with served(demo) as base:
        browser = ServedSession(base, demo)
        opening = listener(demo, "_refresh")
        assert browser.wait(browser.join(opening, join_data(opening, **{"shep-ds-view": dsp.WORKSPACES})))
        new = listener(demo, "_on_new")
        assert browser.wait(browser.join(new, join_data(new, **{"shep-ds-view": dsp.WORKSPACES})))
        field = listener(demo, "_on_field")
        assert browser.wait(browser.join(field, join_data(field, **{"shep-ds-view": dsp.WORKSPACES},
                                                          **form)))
        hold.set()
        changed = {**form, bf.pick_id("mondo"): older}
        checking = browser.join(field, join_data(field, **{"shep-ds-view": dsp.WORKSPACES}, **changed))
        assert entered.wait(30), "the choice's check did not start"
        steps = clicked(demo, bf.BUILD_ID)
        assert steps[0].name == "_on_build", [fn.name for fn in steps]
        assert browser.wait(browser.join(steps[0], join_data(steps[0], **changed)), timeout=30)
        release.set()
        assert browser.wait(checking)
    assert len(asked) == 1
    assert asked[0].sources == {**digests, "mondo": older}, asked[0].sources


def test_a_fast_workspace_switch_ends_on_the_last_workspace_chosen(root, monkeypatch):
    """**A18: a fast workspace switch** (controlled order, no sleep). The reader chooses a row
    in Workspaces, then another workspace in Evaluation data's Workspace select before the
    first choice is drawn (its details held inside their drawing): the two writers run in the
    selection's one group, the first one first, and the page ends on the second workspace, its
    details drawn last and the Workspace select on it, the one identity the three views share
    (A19). The row's choice outside the group, the pick ran beside it and the row's choice,
    ending last, wrote back its workspace over the pick (G3's mutations record)."""
    import threading

    from tests.fixtures.datasets_states import drawn, join_data, listener
    from tests.fixtures.served_page import ServedSession, served

    _serving(monkeypatch, None)
    hold, entered, release = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(dsp, "details_html", _held(dsp.details_html, hold, entered, release))
    demo, _ctx, fns = _page()
    select, pick = fns["_select"], fns["_pick_workspace"]
    selected = select.outputs[0]
    with served(demo) as base:
        browser = ServedSession(base, demo)
        opening = listener(demo, "_refresh")
        assert browser.wait(browser.join(opening, join_data(opening, **{"shep-ds-view": dsp.WORKSPACES})))
        hold.set()
        first = browser.join(select, join_data(select), {"key": "resampled"})
        assert entered.wait(30), "the first choice was not drawn"
        second = browser.join(pick, join_data(pick, **{"shep-ds-ev-workspace": "demo_copy"}))
        assert not browser.wait(second, timeout=1.5), "the second choice ran beside the first"
        release.set()
        assert browser.wait(first, second)
        assert browser.order.index(first) < browser.order.index(second)
        assert browser.state(selected) == "demo_copy"
        assert r.keep_as("demo_copy") in drawn(browser, second, pick, "shep-ds-details")
        assert drawn(browser, second, pick, "shep-ds-ev-workspace")["value"] == "demo_copy"


def test_the_three_views_share_one_workspace_and_no_act_changes_what_is_served():
    """**A19** over the whole page, every listener the Datasets page wires: the served model
    is never an output (only Diagnosis' Load writes `served_model_changed`), and no Datasets
    module reaches the serving lifecycle, so Use for training (this tab's run bar alone) and
    a new build change no served identity; the selected workspace is the one identity
    Workspaces and Evaluation data draw from (one State, written in the selection's group),
    and Sources takes none: raw source files are never shown as a workspace's (§2.10)."""
    import inspect

    from src.webui.components import build_form, evaluation_import, sources_view

    demo, ctx, fns = _page()
    selected = fns["_select"].outputs[0]
    for fn in demo.fns.values():
        assert ctx.served_model_changed not in fn.outputs, fn.name
        if fn.fn is not None and getattr(fn.fn, "__module__", "") == sources_view.__name__:
            assert selected not in fn.inputs, fn.name
    for module in (dsp, build_form, evaluation_import, sources_view):
        source = inspect.getsource(module)
        for serving in ("run_reload", "pipeline/reload", "run_stop", "served_model_changed"):
            assert serving not in source, (module.__name__, serving)
    readers = {fn.name for fn in demo.fns.values() if selected in fn.inputs}
    assert {"_select", "_pick_workspace", "_refresh", "_switch", "_use", "_to_test"} <= readers
    assert _use_outputs(fns["_use"]) == [ctx.training_workspace, "shep-ds-use-note",
                                         *ctx.nav_outputs]


#: Search, clear and paste in a select of the build form (A18), as a reader types: MONDO's
#: select searched by part of a release and the match taken with Enter; its text cleared
#: and the field left; then an option's whole words pasted and taken with Enter; then Build.
#: What the select shows and the options its search lists, after each step.
_SEARCH_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const [base, search, paste] = [process.argv[2], process.argv[3], process.argv[4]];
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 } });
  await page.addInitScript(QUEUE_JS);
  const quiet = async () => {
    await page.evaluate(() => window.__shepQueue.hold());
    await page.waitForFunction(() => window.__shepQueue && window.__shepQueue.held(), null,
                               { polling: 'raf', timeout: 60000 });
  };
  await page.goto(base);
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await page.click('#shep-tab-research-button', { force: true });
  await page.click('#shep-page-datasets-button', { force: true });
  await page.waitForSelector('#shep-ds-new:not([disabled])', { state: 'visible' });
  await quiet();
  await page.click('#shep-ds-new');
  await page.waitForSelector('#shep-ds-build-panel', { state: 'visible' });
  await quiet();
  await page.fill('#shep-ds-build-name input', 'fresh-a');
  for (const [key, value] of [['num-train', '200'], ['num-val', '50']]) {
    await page.fill(`#shep-ds-build-${key} input`, value);
  }
  await quiet();
  const input = page.locator('#shep-ds-pick-mondo input[role="combobox"]');
  const list = async () => { const id = await input.getAttribute('aria-controls');
    return page.$$eval(`#${id} [role=option]`, (os) => os.map((o) => o.getAttribute('aria-label') || o.textContent.trim()))
      .catch(() => []); };
  // The options as the select draws them for the text in its box: Gradio's Dropdown filters
  // in its keydown handler after `await tick()`, which in Svelte's async mode resolves at the
  // earlier of the next animation frame and a 0 ms timeout, so the list for the last key typed
  // is drawn a task after `keyboard.type` has resolved (the integration's FS-3, 2026-12-02:
  // read at once, it was the unfiltered list in 4 of 8 runs). Read once what is drawn names
  // the text (every option, or all `total` of them for none), or after 10 s whatever is drawn
  // then.
  const listFor = async (text, total) => {
    const id = await input.getAttribute('aria-controls');
    await page.waitForFunction(([id, text, total]) => {
      const os = [...document.querySelectorAll(`#${id} [role=option]`)]
        .map((o) => (o.getAttribute('aria-label') || o.textContent.trim()).toLowerCase());
      return text ? os.length > 0 && os.every((o) => o.includes(text.toLowerCase())) : os.length === total;
    }, [id, text, total], { polling: 'raf', timeout: 10000 }).catch(() => null);
    return list();
  };
  const out = {};
  await input.click();
  await page.keyboard.type(search);
  out.searched = await listFor(search, 0);
  await page.keyboard.press('Enter');
  await quiet();
  out.afterSearch = await input.inputValue();
  await input.click();
  await page.keyboard.press('Control+A');
  // The list drawn for the whole choice selected (its one option), so the full list read next
  // is the one drawn for the text cleared, never the one the focus drew before any key (the
  // integration's review, N1, 2026-12-02).
  out.selected = await listFor(out.afterSearch, 0);
  await page.keyboard.press('Backspace');
  out.whileCleared = await listFor('', Number(process.argv[5]));
  await page.keyboard.press('Tab');
  await quiet();
  out.afterClear = await input.inputValue();
  await input.click();
  await page.keyboard.press('Control+A');
  await page.keyboard.insertText(paste);
  await page.keyboard.press('Enter');
  await quiet();
  out.afterPaste = await input.inputValue();
  out.build = await page.$eval('#shep-ds-build', (b) => !b.disabled);
  out.why = await page.$eval('#shep-ds-build-note', (e) => e.textContent.replace(/\s+/g, ' ').trim());
  out.name = await page.inputValue('#shep-ds-build-name input');
  if (out.build) { await page.click('#shep-ds-build'); await quiet(); }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_in_a_browser_search_clear_and_paste_in_a_select_build_what_it_shows(built, tmp_path,
                                                                             monkeypatch):
    """**A18: search, clear and paste in the lists**, in a real browser (the build form's
    MONDO select, two ready files, none chosen for the reader): part of a release typed
    lists the one file it names and Enter takes it; the search text cleared and the field
    left keeps that file chosen (a select never reads half-typed words as a choice); an
    option's whole words pasted and Enter take that file; Build workspace then
    hands the service exactly the digest the select shows, never one typed or drawn before.
    The waits are the page's own requests answered (`QUEUE_JS`) and the list drawn for the
    text typed, never a sleep: the list was read as soon as the keys were typed, a task
    before the select filters for the last of them, and so was flaky (the integration's FS-3,
    2026-12-02); the list read while the text is cleared follows the one drawn for the whole
    choice selected, so it is the clear's, never the focus's (its review, N1)."""
    from src.api.services import workspace_builds
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    asked = []
    monkeypatch.setattr(workspace_builds, "start_build", lambda form, names=None: asked.append(form) or {
        "success": False, "job_id": None, "error": "Nothing was started.", "problems": {}})
    labels = dict((value, label) for label, value in bf.pick_choices(dsp.read_datasets(), "mondo"))
    newer, older = built["digests"]["mondo"], built["older"]
    assert set(labels) == {newer, older}, labels
    from src.webui.app import create_gradio_app, mount_options

    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_SEARCH_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], "2026-10", labels[newer], str(len(labels)),
                        timeout=300)
    assert seen["build"] is True, seen
    assert seen["searched"] == [labels[older]], seen
    assert seen["selected"] == [labels[older]], seen
    assert sorted(seen["whileCleared"]) == sorted(labels.values()), seen
    assert seen["afterSearch"] == labels[older], seen
    assert seen["afterClear"] == labels[older], seen
    assert seen["afterPaste"] == labels[newer], seen
    assert seen["build"] is True, seen
    assert len(asked) == 1 and asked[0].sources["mondo"] == newer, asked


_BUILD_JS = """() => {
  const rect = (e) => e && e.getClientRects().length ? e.getBoundingClientRect() : null;
  const at = (q) => q && { top: q.top, bottom: q.bottom, left: q.left, right: q.right };
  const one = (s) => at(rect(document.querySelector(s)));
  const all = (s) => [...document.querySelectorAll(s)].map((e) => at(rect(e))).filter(Boolean);
  const scroller = document.querySelector('#shep-ds-build-body');
  return { height: window.innerHeight, panel: one('#shep-ds-build-panel'),
           fits: !!scroller && scroller.scrollHeight <= scroller.clientHeight + 1,
           body: one('#shep-ds-build-body'), build: one('#shep-ds-build'),
           cancel: one('#shep-ds-build-cancel'), news: one('#shep-ds-new'),
           picks: all('.shep-ds-picks input'), nums: all('.shep-ds-nums input'),
           stages: all('.shep-ds-stages li'), lead: one('#shep-ds-build-lead .shep-nb, #shep-ds-build-lead p') };
}"""


def test_in_a_browser_the_build_fits_the_owners_window_and_a_laptop(built, tmp_path, monkeypatch):
    """§12 (the CP0 mockups B1, B3, B4, W1): the Workspaces view with its New workspace…, the
    form, a running build and a failed one, at the owner's window and a laptop, as an
    operator, through the real app: no shared UI or layout problem; the view's primary in
    view; on the form at the owner's window, the four selects two by two and the five
    numbers on one line, the whole form in its body (the first look: a two-line name rule,
    "Val disease fraction" wrapped and the numbers on two lines ran the form past its body);
    a running build's eight stages and Cancel build in view; a failed build's lead and Build
    again in view."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import (layout_problems, node_with_playwright, ui_problems,
                                        walk_ui)
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    from src.api.services.training_manager import training_manager

    state = {"job": None, "running": []}
    monkeypatch.setattr(training_manager, "last_job",
                        lambda kind: state["job"] if kind == "build" else None)
    monkeypatch.setattr(training_manager, "running_jobs", lambda: list(state["running"]))
    tail = ("Process exited with code 1\n\n--- Last output ---\n"
            "num_train is 2,400, which cannot cover the 2,914 diseases allocated to training. "
            "Every allocated disease must receive at least one sample. Nothing was written.")
    scenarios = {
        "list": (None, []),
        "form": (None, []),
        "running": (_build_job("running", built["digests"],
                               progress={"stage": "loading", "role": "hpo"}), _slot()),
        "failed": (_build_job("failed", built["digests"], progress={"stage": "writing"},
                              error=tail, ended=_today_stamp()), []),
    }
    shots = os.environ.get("SHEP_DS_SHOTS")
    seen = []
    with served(create_gradio_app(), **mount_options()) as base:
        for tag, (job, running) in scenarios.items():
            state["job"], state["running"] = job, running
            # The laptop first: each view is measured as it opens there (a focus walk at the
            # owner's window left the form's body scrolled for the next stop).
            stops = [{"size": list(size), "page": "datasets", "tag": tag}
                     for size in ((1280, 720), (1850, 960))]
            if tag == "form":
                for stop in stops:
                    stop["open"] = {"click": f"#{bf.NEW_ID}", "shown": "#shep-ds-build-panel"}
            folder = tmp_path / tag
            folder.mkdir()
            seen += walk_ui(base[:-len("gradio_api")], folder, stops, extra_js=_BUILD_JS,
                            shots=Path(shots) if shots else None)
    problems = ui_problems(seen) + layout_problems(seen, pages=("datasets",))
    assert not problems, "\n".join(problems)

    def in_view(part, stop):
        return part and part["top"] >= 0 and part["bottom"] <= stop["extra"]["height"] + 0.5

    for stop in seen:
        tag, size, extra = stop.get("tag"), stop["size"], stop["extra"]
        where = f"{tag} {size}"
        if tag == "list":
            assert in_view(extra["news"], stop) and extra["panel"] is None, where
            continue
        assert extra["panel"], where
        if tag == "form":
            assert in_view(extra["build"], stop), where
            if size == "1850x960":
                tops = [round(p["top"]) for p in extra["picks"]]
                assert len(tops) == 4 and len(set(tops)) == 2, (where, extra["picks"])
                assert len({round(n["top"]) for n in extra["nums"]}) == 1, (where, extra["nums"])
                assert extra["build"]["top"] >= extra["body"]["bottom"] - 0.5, where
                assert extra["fits"], (where, "the form scrolls in its body")
        if tag == "running":
            assert len(extra["stages"]) == len(bf.STAGES), where
            assert in_view(extra["cancel"], stop), where
            assert all(s["bottom"] <= extra["body"]["bottom"] + 0.5 for s in extra["stages"]), where
        if tag == "failed":
            assert in_view(extra["build"], stop) and in_view(extra["lead"], stop), where
            assert extra["lead"]["top"] < extra["body"]["bottom"], where


#: The page open at Workspaces, then Sources, while a build and then a download start
#: elsewhere (`flag`'s file: the runner's answers in the test flip when it exists): what the
#: line beside New workspace… and Sources' job line say before and after.
_HANDOFF_JS = r"""
const { chromium } = require('playwright');
const fs = require('fs');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const [base, flag] = [process.argv[2], process.argv[3]];
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 } });
  await page.addInitScript(QUEUE_JS);
  // The walk's wait (`QUEUE_JS`' held): none of the page's own requests asked or answered for
  // ten frames in a row, the timers' ticks aside. The opening's chain has ended, so what moves
  // the view after the runner's answer flips is the tick's hand-off alone.
  const quiet = async () => {
    await page.evaluate(() => window.__shepQueue.hold());
    await page.waitForFunction(() => window.__shepQueue && window.__shepQueue.held(), null,
                               { polling: 'raf', timeout: 60000 });
  };
  await page.goto(base);
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await page.click('#shep-tab-research-button', { force: true });
  await page.click('#shep-page-datasets-button', { force: true });
  await page.waitForSelector('#shep-ds-new', { state: 'visible' });
  const words = (sel) => page.$eval(sel, (e) => e.textContent.replace(/\s+/g, ' ').trim()).catch(() => '');
  // New workspace…'s line: its own, or the one under both list openers (LR1's A7).
  const lines = () => page.$$eval('#shep-ds-new-note, #shep-ds-both-note', (es) => es.map((e) =>
    e.textContent.replace(/\s+/g, ' ').trim()).filter(Boolean).join(' '));
  await quiet();
  const out = { build: [await lines()] };
  fs.writeFileSync(flag, 'build');
  await page.waitForFunction(() => /build is running/.test(
    [...document.querySelectorAll('#shep-ds-new-note, #shep-ds-both-note')].map((e) => e.textContent).join(' ')), null, { timeout: 20000 })
    .catch(() => {});
  out.build.push(await lines());
  await page.click('#shep-ds-view label:has-text("Sources")');
  await page.waitForSelector('#shep-ds-src-main', { state: 'visible' });
  await quiet();
  out.sources = [await words('#shep-ds-src-note')];
  fs.writeFileSync(flag, 'sources');
  await page.waitForFunction(() => /Downloading/.test(
    (document.querySelector('#shep-ds-src-note') || {}).textContent || ''), null, { timeout: 20000 })
    .catch(() => {});
  out.sources.push(await words('#shep-ds-src-note'));
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_in_a_browser_a_tick_hands_a_job_started_elsewhere_to_the_open_view(built, tmp_path,
                                                                           monkeypatch):
    """A08 and §2.10: while Datasets stays open, the shell's fast tick hands a data job's
    move to the view shown, which draws it at once: a build started from another tab puts
    "A workspace build is running. Show it ›" beside New workspace…, a download started
    elsewhere fills Sources' job line. Fails at 7e703f6 (G1) for Sources, and at this
    stage's first wiring for the build: the tick handed over through a ``gr.State``, whose
    ``.change`` the answer to a ``queue=False`` request never dispatches, so neither view
    moved until the reader acted (`sources_view.HANDOFF_ID`)."""
    from src.api.services.training_manager import training_manager
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    flag = tmp_path / "flag"
    build = _build_job("running", built["digests"], progress={"stage": "building"})
    download = {"job_id": "sources-20261129-074500-abcdef", "kind": "sources",
                "noun": "A source download", "resource": "data", "status": "running",
                "started": "2026-11-29T07:45:00Z", "ended": None, "elapsed_seconds": 3.0,
                "exit_code": None, "error_message": None,
                "inputs": {"sources_dir": "/srv/sources", "allowed_hosts": [],
                           "items": [{"role": "mondo", "choice": "configured",
                                      "urls": ["https://x.test/mondo.obo"]}]},
                "progress": {"stage": "receiving", "role": "mondo", "done": 5, "total": 10,
                             "items": {}}, "after_publish": False}

    def now():
        return flag.read_text() if flag.exists() else ""

    monkeypatch.setattr(training_manager, "last_job", lambda kind: (
        build if kind == "build" and now() == "build" else
        download if kind == "sources" and now() == "sources" else None))
    monkeypatch.setattr(training_manager, "running_jobs", lambda: (
        _slot() if now() == "build" else
        _slot("sources", download["job_id"]) if now() == "sources" else []))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_HANDOFF_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], str(flag), timeout=300)
    assert seen["build"][0] == "", seen
    assert seen["build"][1] == f"○ A workspace build is running. {bf.SHOW_BUILD}", seen
    assert "Downloading" not in seen["sources"][0], seen
    assert "Downloading" in seen["sources"][1], seen


# --------------------------------------------------------------------------- the fix stage (2026-11-29)
#: The nine panels the Datasets view switch shows and hides (each view's list, details and form
#: or build place).
_PANELS = ("shep-ds-ws-main", "shep-ds-ws-side", "shep-ds-build-panel", "shep-ds-src-main",
           "shep-ds-src-side", "shep-ds-src-form", "shep-ds-ev-main", "shep-ds-ev-side",
           "shep-ds-ev-form")


def test_every_writer_of_a_views_panels_reads_the_view_in_the_selection_group():
    """**A panel follows the view shown** (§2.10's one selection group; the fix stage's F1 and
    F2). Every listener that writes a panel's visibility runs in the Datasets selection group
    and takes the view switch as an input, so it writes after a view chosen before it and
    knows which view that is. At 2447217 Evaluation data's Import version…, Close and the
    read after an Import, Sources' Close and Change source…, and a row of Workspaces wrote
    their panels blind to the view (three of them outside the group): an answer that came
    after another view was chosen showed its form or its details in that view."""
    demo, _ctx, _fns = _page()
    panels = {b for b in demo.blocks.values() if getattr(b, "elem_id", None) in _PANELS}
    assert len(panels) == len(_PANELS)
    view = _elem(demo, "shep-ds-view")
    writers = [fn for fn in demo.fns.values() if fn.fn is not None and panels & set(fn.outputs)]
    blind = [f"{fn.fn.__module__}.{fn.name}" for fn in writers
             if (fn.concurrency_id, fn.concurrency_limit) != (dsp.DATASETS_SELECTION, 1)
             or view not in fn.inputs]
    assert blind == [], blind
    names = {f"{fn.fn.__module__.rsplit('.', 1)[-1]}.{fn.name}" for fn in writers}
    assert {"datasets_page._refresh", "datasets_page._switch", "datasets_page._column",
            "evaluation_import._panels", "sources_view._close", "sources_view._on_details_act",
            } <= names, names
    # Workspaces' details' place has one writer, the page's one step from the latest place
    # (checkpoint B's B1: a row, the build's and the package panel's answers each wrote it, and
    # one read before the page opened, delivered late, switched it back and left none shown).
    place = {b for b in demo.blocks.values()
             if getattr(b, "elem_id", None) in ("shep-ds-ws-side", "shep-ds-build-panel",
                                                "shep-ds-pkg-panel")}
    assert len(place) == 3
    assert [fn.name for fn in demo.fns.values()
            if fn.fn is not None and place & set(fn.outputs)] == ["_column"]


def test_a_views_act_asked_after_another_view_was_chosen_shows_none_of_its_panels(root,
                                                                                monkeypatch):
    """The panels' writers, asked with another view shown (the press came after the view was
    chosen): Change source… opens nothing, Sources' Close and a Workspaces row write no panel,
    and Evaluation data's panels step writes nothing; with their own view shown, each draws
    its panels."""
    from src.webui.components import sources_view as sv
    from tests.fixtures.operator_access import operator_request

    _serving(monkeypatch, None)
    demo, _ctx, fns = _page()
    request = operator_request(monkeypatch)
    data = dsp.read_datasets()

    class Row:
        _data = {"key": data["rows"][0]["name"]}

    allowed = {"allowed": True, "reason": None}
    # A row writes the place only; the page's one step draws the panels for the view shown
    # when it runs (checkpoint B's B1), the details on Workspaces only.
    side = _elem(demo, "shep-ds-ws-side")
    assert side not in fns["_select"].outputs and side in fns["_column"].outputs
    for shown, visible in ((dsp.SOURCES, False), (dsp.WORKSPACES, True)):
        out = fns["_select"].fn(shown, data, None, None, None, allowed, None, Row())
        assert out[-1] == bf.DETAILS     # the place
        column = dsp.column_updates(shown, bf.DETAILS, data, None, None, None, allowed, None)
        assert column[fns["_column"].outputs.index(side)]["visible"] is visible, shown
    assert ev._panels(dsp.SOURCES, True) == [gr.update(), gr.update()]
    side, form = ev._panels(dsp.EVALUATION, True)
    assert (side["visible"], form["visible"]) == (False, True)
    close = next(fn for fn in demo.fns.values() if fn.name == "_close"
                 and fn.fn.__module__ == sv.__name__)
    shut = close.fn(dsp.WORKSPACES, {}, "mondo", "", {})
    assert shut[1] == gr.update() and shut[2] == gr.update() and shut[0] is False
    shut = close.fn(sv.VIEW, {}, "mondo", "", {})
    assert shut[1]["visible"] is True and shut[2]["visible"] is False
    sources = sv.read_sources(operator=True)

    class Change:
        _data = {"act": "change"}

    assert all(u == gr.update() for u in sv._on_details_act(
        dsp.WORKSPACES, sources, "mondo", {}, {}, allowed, {}, Change(), request))
    opened = sv._on_details_act(sv.VIEW, sources, "mondo", {}, {}, allowed, {}, Change(),
                                request)
    assert opened[2] is True and opened[4]["visible"] is True


_RACE_JS = r"""
const { chromium } = require('playwright');
const fs = require('fs');
const QUEUE_JS = __QUEUE_JS__;
const PANELS = __PANELS__;
(async () => {
  const [base, dir, scenario, shot] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 } });
  await page.addInitScript(QUEUE_JS);
  const quiet = async () => {
    await page.evaluate(() => window.__shepQueue.hold());
    await page.waitForFunction(() => window.__shepQueue && window.__shepQueue.held(), null,
                               { polling: 'raf', timeout: 60000 });
  };
  const waitFile = async (p) => {
    for (let i = 0; i < 600; i++) { if (fs.existsSync(p)) { return; } await page.waitForTimeout(50); }
    throw new Error('never entered: ' + p);
  };
  const facts = () => page.evaluate((panels) => {
    const shown = (s) => { const e = document.querySelector('#' + s); return !!e && e.getClientRects().length > 0; };
    const on = document.querySelector('#shep-ds-view input:checked');
    const out = { view: on && on.value };
    for (const p of panels) { out[p] = shown(p); }
    return out;
  }, PANELS);
  const view = async (v, panel) => {
    await page.click(`#shep-ds-view label:has(input[value='${v}'])`);
    await page.waitForSelector(panel, { state: 'visible' });
  };
  // The act asked while a held step runs: then the view chosen, drawn, and the step released.
  // With no `gone` the held step is a writer of the selection group itself, so the switch
  // waits behind it (the group's order) and nothing is drawn before the release.
  const during = async (act, v, gone) => {
    fs.writeFileSync(dir + '/hold', '');
    await page.click(act);
    await waitFile(dir + '/entered');
    await page.click(`#shep-ds-view label:has(input[value='${v}'])`);
    if (gone) { await page.waitForSelector(gone, { state: 'detached' }); }
    else { await page.waitForTimeout(300); }
    fs.writeFileSync(dir + '/release', '');
  };
  // The view chosen while its switch is held, then the act pressed on the panel still drawn.
  const pending = async (v, act) => {
    fs.writeFileSync(dir + '/hold', '');
    await page.click(`#shep-ds-view label:has(input[value='${v}'])`);
    await waitFile(dir + '/entered');
    await page.click(act);
    await page.waitForTimeout(300);
    fs.writeFileSync(dir + '/release', '');
  };
  await page.goto(base);
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  await page.click('#shep-tab-research-button', { force: true });
  await page.click('#shep-page-datasets-button', { force: true });
  await page.waitForSelector('#shep-ds-view', { state: 'visible' });
  await quiet();
  if (scenario === 'open') {
    await view('evaluation', '#shep-ds-ev-main'); await quiet();
    await during('#shep-ds-ev-open', 'sources', '#shep-ds-ev-main');
  } else if (scenario === 'close') {
    await view('evaluation', '#shep-ds-ev-main'); await quiet();
    await page.click('#shep-ds-ev-open');
    await page.waitForSelector('#shep-ds-ev-form', { state: 'visible' }); await quiet();
    await during('#shep-ds-ev-close', 'sources', '#shep-ds-ev-form');
  } else if (scenario === 'srcclose') {
    await view('sources', '#shep-ds-src-main'); await quiet();
    await page.click('#shep-ds-src-details button[data-act="change"]');
    await page.waitForSelector('#shep-ds-src-form', { state: 'visible' }); await quiet();
    await during('#shep-ds-src-close', 'workspaces', null);
  } else if (scenario === 'change') {
    await view('sources', '#shep-ds-src-main'); await quiet();
    await pending('workspaces', '#shep-ds-src-details button[data-act="change"]');
  } else if (scenario === 'row') {
    await pending('sources', '#shep-ds-table tr[data-key] td:first-child');
  }
  await page.waitForTimeout(500);
  await quiet();
  const after = await facts();
  await page.screenshot({ path: shot });
  console.log(JSON.stringify(after));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def _hold_once(real, flags: Path):
    """`real`, held once while the flag file ``hold`` exists: it writes ``entered`` and waits
    for ``release`` (the browser script writes both ends), so the event order is the test's."""
    import functools
    import time

    @functools.wraps(real)
    def held(*args, **kwargs):
        hold = flags / "hold"
        if hold.exists():
            hold.unlink()
            (flags / "entered").write_text("")
            deadline = time.monotonic() + 30
            while not (flags / "release").exists():
                assert time.monotonic() < deadline, "never released"
                time.sleep(0.02)
        return real(*args, **kwargs)
    return held


#: Each race: what is held, the view shown after it, and the panels that view must not show.
_RACES = {
    "open": ("evaluation_import.read_intake", "sources", ("shep-ds-ev-form", "shep-ds-ev-side")),
    "close": ("evaluation_import.import_state", "sources", ("shep-ds-ev-side", "shep-ds-ev-form")),
    "srcclose": ("sources_view._unsaved", "workspaces", ("shep-ds-src-side", "shep-ds-src-form")),
    "change": ("datasets_page.view_updates", "workspaces", ("shep-ds-src-form", "shep-ds-src-side")),
    "row": ("datasets_page.view_updates", "sources", ("shep-ds-ws-side", "shep-ds-ws-main")),
}


@pytest.mark.parametrize("scenario", list(_RACES))
def test_in_a_browser_an_answer_after_a_view_chosen_shows_no_panel_of_another_view(
        scenario, tmp_path, monkeypatch):
    """**F1 and F2 of the fix stage, in a real browser** (the event order fixed by holding one
    server step on flag files, never a sleep): Evaluation data's Import version… answered
    after Sources was chosen (its import folder slow to list), its Close answered after
    Sources was chosen, Workspaces chosen while Sources' Close is held (Close is a writer of
    the selection group, so the switch is answered after it, in the group's order), Change source…
    pressed on Sources' details while the switch to Workspaces was still being drawn, and a
    Workspaces row clicked while the switch to Sources was. In each, the view chosen shows
    its own panels and none of the view left. At 2447217 each showed the left view's form or
    details as a third panel (the functional review's out/open.png, out/pendingswitch.png)."""
    import importlib

    from src.api.services.training_manager import training_manager
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.registered_cohort import (graph_source_cases, import_version,
                                                  write_demo_workspace, write_source)
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    roots = {k: tmp_path / k for k in ("workspaces", "registry", "intake", "sources")}
    for folder in roots.values():
        folder.mkdir()
    demo = write_demo_workspace(roots["workspaces"] / "demo")
    import_version(roots["registry"], demo,
                   write_source(tmp_path / "cases.json", graph_source_cases(demo)),
                   label="ref-demo", role="demo")
    write_source(roots["intake"] / "clinic-cases.json", graph_source_cases(demo))
    for key, name in (("workspaces", "SHEPHERD_WORKSPACES_ROOT"), ("registry", "SHEPHERD_REGISTRY"),
                      ("intake", "SHEPHERD_INTAKE_DIR"), ("sources", "SHEPHERD_SOURCES_DIR")):
        monkeypatch.setenv(name, str(roots[key]))
    operator_mode(monkeypatch)
    monkeypatch.setattr(training_manager, "last_job", lambda kind: None)
    monkeypatch.setattr(training_manager, "running_jobs", lambda: [])
    monkeypatch.setattr(training_manager, "busy_reason", lambda resource="gpu": None)
    monkeypatch.setattr(dsp, "read_status", lambda: (None, "x"))
    flags = tmp_path / "flags"
    flags.mkdir()
    held, shown, absent = _RACES[scenario]
    module, name = held.split(".")
    target = importlib.import_module(f"src.webui.components.{module}")
    monkeypatch.setattr(target, name, _hold_once(getattr(target, name), flags))
    shots = Path(os.environ.get("SHEP_SHOTS") or tmp_path / "shots")
    shots.mkdir(parents=True, exist_ok=True)
    script = (_RACE_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
              .replace("__PANELS__", json.dumps(list(_PANELS))))
    with served(create_gradio_app(), **mount_options()) as base:
        after = run_node(script, tmp_path, base[:-len("gradio_api")], str(flags), scenario,
                         str(shots / f"race-{scenario}.png"), timeout=300)
    assert after["view"] == shown, after
    assert not any(after[panel] for panel in absent), f"{scenario}: {after}"
    own = {"sources": "shep-ds-src-main", "workspaces": "shep-ds-ws-main"}[shown]
    assert after[own], after


def test_new_workspace_offers_a_file_kept_while_the_page_stays_open(built, tmp_path, monkeypatch):
    """**The build form reads the store where it is drawn** (the fix stage's F5). The page's
    data was read as it opened, before any source file was kept; the files are kept while
    Datasets stays open (a download ending). New workspace… offers them at once, each role's
    one ready file chosen, and writes the store as read back to the page's data (a field's
    check then sees the same files); so does the build's read when Workspaces is chosen. At
    2447217 every select was empty and said "No MONDO file is ready. Get one in Sources." until
    the page was reloaded (the functional review's r2-at-head.txt)."""
    from tests.fixtures.operator_access import operator_request

    empty = tmp_path / "no-files-yet"
    empty.mkdir()
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(empty))
    stale = dsp.read_datasets()
    assert stale["source_files"] == []
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(built["sources"]))      # now kept
    out = bf._on_new(dsp.WORKSPACES, stale, OPERATOR_ACCESS, operator_request(monkeypatch))
    drawn = dict(zip(_DRAWN, out[4:4 + bf.DRAWN]))
    digests = built["digests"]
    assert drawn["hpo"]["value"] == digests["hpo"], drawn["hpo"]
    assert sorted(v for _l, v in drawn["mondo"]["choices"]) == sorted([digests["mondo"],
                                                                         built["older"]])
    assert "No MONDO file is ready" not in _text(drawn["note_mondo"])
    assert {f["sha256"] for f in out[-1]["source_files"]} >= set(digests.values())
    demo, _ctx, fns = _page()
    opening = fns["_opening"]
    values = list(bf.values_of([None] * len(bf.FIELDS)).values())
    shown = opening.fn(dsp.WORKSPACES, stale, bf.DETAILS, None, None, [], OPERATOR_ACCESS, None,
                       {}, None, *values)
    assert {f["sha256"] for f in shown[-1]["source_files"]} >= set(digests.values())
    assert opening.outputs[-1] is fns["_refresh"].outputs[0]      # the page's data, written last


def test_a_built_workspaces_releases_are_said_once_in_its_details(built):
    """**Each fact once** (the fix stage's D2). A narrow table drops its Sources column and the
    details say the row's facts first (`optional_html`); a workspace built from files also
    draws its Sources group, which lists each release with its file, so the moved Sources row
    is drawn only for a workspace with no group (a synthetic one, its cell's words). At
    2447217 the details at 1280 x 720 said "MONDO 2026-11-03 · HPO 2026-09-01" just above the
    Sources (4) group that names the same releases."""
    data = dsp.read_datasets()
    details = dsp.details_html(data, "fixture-2026-11")
    moved = re.search(r'class="shep-ds-optkv">(.*?)</dl>', details, re.S).group(1)
    assert "Built (UTC)" in moved and "Sources" not in _text(moved), _text(moved)
    assert "2026-11-03" not in _text(moved)
    assert "Sources (4)" in _text(details) and "2026-11-03" in _text(details)
    row = next(x for x in data["rows"] if x["name"] == "fixture-2026-11")
    assert "Sources" in _text(dsp.optional_html(row))          # no group: the row says them
    assert "Sources" not in _text(dsp.optional_html(row, grouped=True))


#: The design review's geometry (the fix stage's D4-D8), read at each stop: Add a file's title,
#: the import folder's pick (whether its label is drawn, and its name), Add and the note under
#: them; the build form's group titles over the first label each heads; the build form's and
#: Change source…'s first field and its note; the workspaces table's marked row against a
#: plain one.
#: (Choose a file…, its line, a send under it and Cancel sending's look, D1 and D9, left with
#: the browser upload on 2026-12-02.)
_DESIGN_JS = r"""() => {
  const q = (s) => document.querySelector(s);
  const shown = (e) => !!e && e.getClientRects().length > 0 && getComputedStyle(e).display !== 'none';
  const box = (e) => { if (!shown(e)) { return null; } const r = e.getBoundingClientRect();
    return { l: r.left, t: r.top, r: r.right, b: r.bottom }; };
  const words = (e) => { if (!shown(e)) { return null; } const g = document.createRange(); g.selectNodeContents(e);
    const rs = [...g.getClientRects()].filter((x) => x.width > 1 && x.height > 1);
    return rs.length ? { l: Math.min(...rs.map((x) => x.left)), t: Math.min(...rs.map((x) => x.top)),
                         r: Math.max(...rs.map((x) => x.right)), b: Math.max(...rs.map((x) => x.bottom)) } : null; };
  const mark = (td) => { if (!shown(td)) { return null; } const s = getComputedStyle(td); return [s.backgroundColor, s.boxShadow]; };
  // Drawn to the eye: a box wider and taller than a pixel (a screen reader's text, Gradio's
  // ``sr-only``, is a 1 px box whose words still give rectangles).
  const drawn = (e) => { if (!shown(e)) { return false; } const r = e.getBoundingClientRect(); return r.width > 1 && r.height > 1; };
  const pickInput = q('#shep-ds-src-intake input');
  const tables = [...document.querySelectorAll('#shep-ds-src-details .shep-tbl-wrap')].filter(shown);
  return {
    title: words(q('#shep-ds-src-add-title h3')),
    above: tables.length ? box(tables[tables.length - 1]) : null,
    pickLabel: drawn(q('#shep-ds-src-intake .container > span')),
    pickName: pickInput ? pickInput.getAttribute('aria-label') : null,
    select: box(q('#shep-ds-src-intake .wrap:has(> .wrap-inner)')), add: box(q('#shep-ds-src-add')),
    addNote: words(q('#shep-ds-src-add-note')),
    addNoteText: shown(q('#shep-ds-src-add-note')) ? q('#shep-ds-src-add-note').innerText : null,
    heads: ['#shep-ds-build-sources-title', '#shep-ds-build-samples-title'].map((s) => {
      const b = q(s); if (!shown(b)) { return null; }
      let nx = b.nextElementSibling; while (nx && !shown(nx)) { nx = nx.nextElementSibling; }
      const t = words(b.querySelector('h3')), l = words(nx && nx.querySelector('.container > span'));
      return t && l ? l.t - t.b : null; }),
    name: box(q('#shep-ds-build-name .input-container')), nameNote: words(q('#shep-ds-build-name-note .shep-ds-sub2')),
    urls: box(q('#shep-ds-src-urls textarea')), urlsNote: words(q('#shep-ds-src-urls-note .shep-ds-sub2')),
    build: shown(q('#shep-ds-build-panel')),
    marked: [...document.querySelectorAll('#shep-ds-table tr.shep-on td:first-child')].map(mark).filter(Boolean),
    plain: mark(q('#shep-ds-table tbody tr:not(.shep-on) td:first-child')),
  };
}"""


def test_in_a_browser_the_datasets_controls_keep_their_edges_and_spacing(tmp_path):
    """**The design review's layout findings, measured in the real page** (the fix stage's D1,
    D4 to D9; the WebUI skill's §2, §3 and §12), at the owner's window and the display floor,
    with no layout finding or shared UI problem at any stop:

    - D5: Add's bottom is the import folder select's bottom (11 px lower);
    - D6: a group title sits the skill's 4 px to the in-group 8 px over the field it heads
      (the skill's §2: 4 px below a heading, 8 px or less inside a group): Add a file's over
      the pick itself, at most half as far as the files table above it, and the build form's
      Source files and Samples over their fields' labels (the lane's review PD-4, 2026-12-02:
      10.5 px each, and this check, loosened when From was retired, let it pass; its recheck
      NEW-2, the same day: with no floor but 0, a title squeezed onto its label passed too, as
      the rule's selector without ``.block.`` drew it, 2.5 px);
    - PD-4 (the recheck, 2026-12-02): Add a file is one title. The pick draws no label of its
      own under it, where "File in the import folder" stood as a second bold title, and keeps
      that as its name for a screen reader;
    - D8: a read-only viewer's "Operator controls only" for the dimmed 🔒 Add is the note
      under the pick bar, on its edge;
    - D7: a field's note sits the form's gap under its field (23 px, as far as the next title);
    - D4: while the build occupies the details' place, no row is marked (the mockups B1, B3).

    (D1 and D9, a send's block under Choose a file… and Cancel sending's look, and D6's From
    as far from the pick as from Choose a file…, left with the browser upload on 2026-12-02:
    Add a file is its title over the pick bar alone.)"""
    import os

    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import (READ_ONLY_HEADERS, UI_RULES_UNFOCUSED, layout_problems,
                                        node_with_playwright, ui_problems, walk_ui)
    from tests.fixtures.datasets_states import SOURCES, WORKSPACES, _role, build_world, use_state
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    shots = Path(os.environ.get("SHEP_SHOTS") or tmp_path / "shots")
    shots.mkdir(parents=True, exist_ok=True)
    sizes = ((1850, 960), (1280, 720))

    def stops(views):
        return [{"size": list(size), "page": "datasets", "tag": tag, "focus": False,
                 "act": [{"top": True}, *steps] if n == 0 else [{"top": True}]}
                for tag, steps in views for n, size in enumerate(sizes)]

    world = build_world(tmp_path / "world")
    seen = []
    with served(create_gradio_app(), **mount_options()) as base:
        page = base[:-len("gradio_api")]
        with use_state("partial", world):
            (tmp_path / "op").mkdir()
            seen += walk_ui(page, tmp_path / "op", stops((
                ("intake", [*SOURCES, *_role("mondo")]),
                ("source-form", [{"click": "#shep-ds-src-change"}, {"wait": "#shep-ds-src-form"}]),
                ("build-form", [*WORKSPACES, {"click": "#shep-ds-new"},
                                {"wait": "#shep-ds-build-panel"}]))),
                shots=shots / "operator", extra_js=_DESIGN_JS)
            (tmp_path / "ro").mkdir()
            seen += walk_ui(page, tmp_path / "ro", stops((
                ("ro-intake", [*SOURCES, *_role("mondo"), {"reveal": "#shep-ds-src-addbox"}]),)),
                shots=shots / "read_only", extra_js=_DESIGN_JS, headers=READ_ONLY_HEADERS)
    by = {(s["tag"], s["size"]): s["extra"] for s in seen}
    assert len(by) == 4 * len(sizes), sorted(by)
    found = []

    def check(name, ok, *facts):
        if not ok:
            found.append(f"{name}: {facts}")

    for w, h in sizes:
        size = f"{w}x{h}"
        g = by[("intake", size)]
        check(f"D5 {size} Add's bottom on the select's",
              abs(g["add"]["b"] - g["select"]["b"]) <= 1, g["add"], g["select"])
        title_gap = g["select"]["t"] - g["title"]["b"]
        check(f"D6 {size} Add a file's title within a group's gap of its content, at most half "
              "as far as the table above",
              4 <= title_gap <= 8 and title_gap <= (g["title"]["t"] - g["above"]["b"]) / 2,
              g["above"], g["title"], g["select"])
        check(f"PD-4 {size} Add a file one title: the pick draws no label, its name kept",
              g["pickLabel"] is False and g["pickName"] == "File in the import folder",
              g["pickLabel"], g["pickName"])
        g = by[("ro-intake", size)]
        check(f"D8 {size} Operator controls only under the pick bar, on its edge",
              g["addNote"] and "Operator controls only" in (g["addNoteText"] or "")
              and abs(g["addNote"]["l"] - g["select"]["l"]) <= 1
              and g["addNote"]["t"] >= g["select"]["b"], g["select"], g["addNote"])
        g = by[("source-form", size)]
        check(f"D7 {size} the addresses' note under its field",
              0 <= g["urlsNote"]["t"] - g["urls"]["b"] <= 10, g["urls"], g["urlsNote"])
        g = by[("build-form", size)]
        check(f"D7 {size} the name's note under its field",
              g["build"] and 0 <= g["nameNote"]["t"] - g["name"]["b"] <= 10,
              g["name"], g["nameNote"])
        check(f"D6 {size} the build form's group titles within a group's gap of their fields",
              len(g["heads"]) == 2 and all(gap is not None and 4 <= gap <= 8 for gap in g["heads"]),
              g["heads"])
        check(f"D4 {size} no row marked beside the build",
              g["marked"] and g["plain"] and all(m == g["plain"] for m in g["marked"]),
              g["marked"], g["plain"])
    assert found == [], "\n".join(found)
    assert ui_problems(seen, rules=UI_RULES_UNFOCUSED) == []     # no stop walks its focus (R2-PROBE-1)
    assert layout_problems(seen, pages=("datasets",)) == []


def test_a_data_job_that_ends_while_the_reader_is_elsewhere_is_a_toast_once(monkeypatch):
    """PLAN §6 and the skill's §9a (LR4p3): every Datasets job (a source download, a workspace
    build, which publishes it, a package's import and export) is on LR2b's mechanism for jobs
    that change elsewhere. The page's one tick, off the queue on every page, writes each kind's
    latest job and its state as the job marks (`notify.away_notices`' hidden box, whose one
    queued listener runs on its change only); a job read running that ends while the reader is
    on another page is announced once, by its kind, with Datasets to look at; on Datasets, at a
    first reading or with nothing changed, nothing is. Fails at `9106553`: no marks, no toast."""
    from src.api.services import training_manager as tm
    from src.webui.app import create_gradio_app
    from src.webui.components import notify

    demo = create_gradio_app()
    marks = [b for b in demo.blocks.values() if getattr(b, "elem_id", None) == dsp.JOB_MARKS_ID]
    assert len(marks) == 1 and not isinstance(marks[0], gr.State)
    writers = [fn for fn in demo.fns.values() if marks[0] in fn.outputs]
    assert len(writers) == 1 and writers[0].queue is False
    heard = [fn for fn in demo.fns.values() if (marks[0]._id, "change") in fn.targets]
    assert len(heard) == 1 and heard[0].queue is not False

    states = {bf.JOB_KIND: ("build-1", "running", False), "sources": ("sources-1", "running", False)}
    monkeypatch.setattr(tm.training_manager, "job_state",
                        lambda kind: states.get(kind, (None, "idle", False)))
    first = dsp.data_job_marks()
    assert notify.read_marks(first) == {"build:build-1": "running", "sources:sources-1": "running"}
    seen, events = notify.changes(first, None, "training", page="datasets", describe=dsp.JOB_EVENT)
    assert events == []                                    # the first reading: no event
    states.update({bf.JOB_KIND: ("build-1", "completed", False),
                   "sources": ("sources-1", "failed", False),
                   "package_import": ("package_import-1", "completed", False)})
    now = dsp.data_job_marks()
    _, here = notify.changes(now, seen, "datasets", page="datasets", describe=dsp.JOB_EVENT)
    assert here == []                                      # on Datasets its views show it
    seen, events = notify.changes(now, seen, "training", page="datasets", describe=dsp.JOB_EVENT)
    said = {notify.words(e): e.kind.level for e in events}
    assert said == {"The workspace build finished. Open Datasets to see the result.": notify.SUCCESS,
                    "The source download did not finish. Open Datasets to see why.": notify.ERROR}
    assert notify.changes(now, seen, "models", page="datasets", describe=dsp.JOB_EVENT)[1] == []


def test_a_date_and_its_time_part_only_between_them_and_no_page_rule_holds_a_tag_or_heading(
        root, monkeypatch):
    """LR-D1 and the skill's text roles (LR4p3): a date and its time are one unit that parts
    only between them (`renderers.bound_html`), never a ``nowrap`` bar the page sets: the
    workspaces table's Built cell, the narrow form's Built row and Imported (UTC). And the
    page keeps no rule of its own for what a shared component holds: no ``anywhere`` break of
    its headings and values (the shared ``.shep-kv > .shep-v`` breaks a value; a heading wraps
    at its spaces) and no wrapping of the shared tag, whose short fixed cause stays whole."""
    data = dsp.read_datasets()
    row = next(x for x in data["rows"] if r.built_date(x.get("build")))
    built = r.built_date(row["build"])
    table = dsp.table_html(data, None, row["name"])
    assert r.bound_html(built) in table and " " in built
    assert not re.search(r'<td class="[^"]*shep-nowrap[^"]*">' + re.escape(r.bound_html(built)),
                         table)
    assert r.bound_html(built) in dsp.optional_html(row)
    when = "2026-12-02T08:10:00Z"
    imported = dsp.imported_html({**row, "imported": {"imported_at": when, "package": "p"}},
                                 said=False)
    assert r.bound_html("2026-12-02 08:10") in imported
    own = dsp.PAGE_CSS.split("Evaluation data's own rules")[0]
    assert not re.search(r"\.shep-panel-hd h2[^{]*\{[^}]*anywhere", own)
    assert not re.search(r"#shep-ds-details \.shep-v[^{]*\{", own)
    assert ".shep-tag" not in dsp.PAGE_CSS


def test_sources_get_a_release_is_wired_in_the_selection_group_and_writes_only_with_its_view():
    """KG K01 commit 5 (BACKLOG 123, 2026-12-21; the K01-K03 design, D1.7): Get a release…'s
    opener, Choose and Close write their fields in the Datasets selection group, the opener and
    Close only while Sources is the view shown (as Change source… and Close do); Choose spends
    nothing and starts nothing: it writes the role's choice, its tick and the view's drawing,
    and the focus goes back to the opener once the fields are gone; a role chosen in the list
    closes the fields it opened for another."""
    from src.webui.components import sources_view as sv
    from tests.fixtures.datasets_states import clicked

    demo, _ctx, fns = _page()
    fields = _elem(demo, sv.REL_FIELDS_ID)
    view = _elem(demo, "shep-ds-view")
    writers = {fn.name: fn for fn in demo.fns.values() if fn.fn is not None and fields in fn.outputs}
    assert set(writers) == {"_on_release_open", "_on_release_choose", "_on_release_close", "_on_row"}
    for name, fn in writers.items():
        assert (fn.concurrency_id, fn.concurrency_limit) == (dsp.DATASETS_SELECTION, 1), name
    assert view in writers["_on_release_open"].inputs and view in writers["_on_release_close"].inputs
    assert sv._on_release_close(dsp.WORKSPACES) == gr.update()
    assert sv._on_release_close(sv.VIEW) == gr.update(visible=False)
    choose = [fn.name for fn in clicked(demo, sv.REL_CHOOSE_ID)]
    assert choose[0] == "_on_release_choose" and "_on_get" not in choose
    steps = [fn for fn in demo.fns.values() if fn.fn is None and fn.js == sv.RELEASE_CLOSED_JS]
    assert len(steps) == 2      # after Choose and after Close
    # The draw's three new outputs are the group's box, its opener and the opener's phrase.
    box, opener = _elem(demo, "shep-ds-src-relbox"), _elem(demo, sv.REL_OPEN_ID)
    assert box in fns["_on_add"].outputs and opener in fns["_on_add"].outputs


# --------------------------------------------------------------------------- releases (K01 commit 6)
# KG K01 commit 6 (BACKLOG 123, 2026-12-21; the K01-K03 design, revision 3, D1.8-D1.12, §3.4's
# Workspaces rows, §3.6's PLAN:38 cases the build form and the details reach): a store of the
# synthetic fixtures whose receipts are written by the store's own publish, some with K01's
# release facts and some as receipts written before K01 (the 13 fields only).
ODD_MARKUP = "<img src=x onerror=alert(1)>"


def _keep(store, role, data, *, version, at, job, method="download", locator=None, form=None,
          release=None, basis=None, request=None, product=None, k01=True):
    import hashlib

    from src.kg import source_store

    sha = hashlib.sha256(data).hexdigest()
    staged = store / f".stage-{role}-{sha[:8]}-{job[-6:]}"
    staged.write_bytes(data)
    facts = {"release": release, "release_basis": basis, "release_request": request,
             "product": product, "release_rule": "release-of/1"} if k01 else {}
    source_store.publish(store, role, staged, source_store.Receipt(
        role=role, sha256=sha, size_bytes=len(data),
        filename=source_store.canonical_name(role, form or ("obo" if role in ("hpo", "mondo") else None)),
        declared_version=version, verification="buildable", method=method, locator=locator,
        resolved=(), counts={"rows": 12} if role in ("phenotype_hpoa", "genes_to_phenotype")
        else {"terms": 15}, acquired_at=at, job_id=job, **facts))
    return sha


@pytest.fixture(scope="module")
def release_store(tmp_path_factory):
    """Two HPO releases side by side, an obo and an owl of one release, a disease annotations
    file got twice (a release Get and the import folder: one digest folder, two receipts), one
    got before K01 whose head says HPO 2026-08-01, MONDO got before K01, and two gene files
    (one a release Get kept as asked, one from before K01)."""
    store = tmp_path_factory.mktemp("k01c6") / "sources"
    store.mkdir()
    fix = SOURCE_FIXTURE
    hp = (fix / "hp.obo").read_bytes()
    hpoa = (fix / "phenotype.hpoa").read_bytes()
    genes = (fix / "genes_to_phenotype.txt").read_bytes()
    url = "https://purl.obolibrary.org/obo"
    d = {}
    d["hp"] = _keep(store, "hpo", hp, version="hp/releases/2026-09-01", at="2026-12-21T07:40:00Z",
                    job="sources-20261221-074000-d4d4d4", locator=f"{url}/hp/releases/2026-09-01/hp.obo",
                    release="2026-09-01", basis="declared", request="2026-09-01", product="hp.obo")
    d["hp_june"] = _keep(store, "hpo", hp.replace(b"2026-09-01", b"2026-06-01"),
                         version="hp/releases/2026-06-01", at="2026-12-10T08:00:00Z",
                         job="sources-20261210-080000-a1a1a1", release="2026-06-01", basis="declared",
                         request="2026-06-01", product="hp.obo",
                         locator=f"{url}/hp/releases/2026-06-01/hp.obo")
    d["hp_owl"] = _keep(store, "hpo", hp + b"! the owl form, synthetic\n", form="owl",
                        version="hp/releases/2026-09-01", at="2026-12-19T08:00:00Z",
                        job="sources-20261219-080000-b2b2b2", locator=f"{url}/hp.owl",
                        release="2026-09-01", basis="declared", product="hp.owl")
    d["mondo"] = _keep(store, "mondo", (fix / "mondo.obo").read_bytes(), version="releases/2026-11-03",
                       at="2026-11-29T07:44:00Z", job="sources-20261129-074400-e5e5e5",
                       locator=f"{url}/mondo.obo", k01=False)
    d["hpoa"] = _keep(store, "phenotype_hpoa", hpoa, version="2026-09-02", at="2026-12-20T07:41:00Z",
                      job="sources-20261220-074100-a7a7a7",
                      locator=f"{url}/hp/releases/2026-09-01/phenotype.hpoa", release="2026-09-01",
                      basis="declared", request="2026-09-01", product="phenotype.hpoa")
    assert _keep(store, "phenotype_hpoa", hpoa, version="2026-09-02", at="2026-12-21T07:41:00Z",
                 job="sources-20261221-074100-c9c9c9", method="server_file", locator="phenotype.hpoa",
                 release="2026-09-01", basis="declared", product="phenotype.hpoa") == d["hpoa"]
    d["hpoa_aug"] = _keep(store, "phenotype_hpoa",
                          hpoa.replace(b"releases/2026-09-01/hp.json", b"releases/2026-08-01/hp.json"),
                          version="2026-09-02", at="2026-11-29T07:45:00Z",
                          job="sources-20261129-074500-f6f6f6", locator=f"{url}/hp/hpoa/phenotype.hpoa",
                          k01=False)
    d["genes"] = _keep(store, "genes_to_phenotype", genes, version=None, at="2026-12-21T07:42:00Z",
                       job="sources-20261221-074200-b8b8b8", release="2026-09-01", basis="requested",
                       request="2026-09-01", product="genes_to_phenotype.txt",
                       locator=f"{url}/hp/releases/2026-09-01/genes_to_phenotype.txt")
    d["genes_old"] = _keep(store, "genes_to_phenotype", genes.replace(b"\tSeizure\t", b"\tSeizures\t", 1),
                           version=None, at="2026-11-29T07:46:00Z", job="sources-20261129-074600-b1b1b1",
                           locator=f"{url}/hp/hpoa/genes_to_phenotype.txt", k01=False)
    return {"store": store, "d": d}


@pytest.fixture
def releases(release_store, monkeypatch, tmp_path):
    """The release store in effect, a workspaces folder that lists none, nothing running."""
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(release_store["store"]))
    (tmp_path / "ws").mkdir()
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "ws"))
    monkeypatch.setattr(dsp, "read_status", lambda: (None, "x"))
    _no_build(monkeypatch)
    return release_store["d"]


def _trio(markup) -> str:
    """The trio's lines, without the Match line under them."""
    return _text(str(markup).split('<p class="shep-ds-matchline">')[0])


def _match(markup) -> str:
    """Match the HPO release's line and the words under it."""
    parts = str(markup).split('<p class="shep-ds-matchline">')
    return _text('<p class="shep-ds-matchline">' + parts[1]) if len(parts) > 1 else ""


def _values(**chosen):
    values = {"name": "", "mondo": None, "hpo": None, "phenotype_hpoa": None,
              "genes_to_phenotype": None, "num_train": 200, "num_val": 50,
              "val_disease_fraction": 0.2, "sample_seed": 42, "feature_dim": 64}
    values.update(chosen)
    return values


def test_the_build_form_names_each_file_by_its_release_and_says_the_chosen_files_facts(releases):
    """**D1.8**: a select's option is the file's release when one is known (recorded, or read
    now from a receipt written before K01, D1.12), else its declared version as before, with
    its 12-hex; the chosen file's product, how its release is known and how it was got stand
    under the select, never in its option; a role with one ready file is still the only one
    chosen for the reader. PLAN:38: two releases of HPO side by side are two options, neither
    chosen; an obo and an owl of one release are two options told apart by their digests and
    products; one file got twice (a release Get, then the import folder) is one option with
    one release. Fails at dc3a42a0: the disease annotations read their own "#version:"
    (2026-09-02) and nothing stood under a chosen select."""
    d = releases
    data = bf.fresh_files({})
    labels = {role: {value: label for label, value in bf.pick_choices(data, role)}
              for role in ("mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype")}
    assert labels["hpo"] == {d["hp"]: f"2026-09-01 · {d['hp'][:12]}",
                             d["hp_owl"]: f"2026-09-01 · {d['hp_owl'][:12]}",
                             d["hp_june"]: f"2026-06-01 · {d['hp_june'][:12]}"}
    assert labels["phenotype_hpoa"] == {d["hpoa"]: f"2026-09-01 · {d['hpoa'][:12]}",
                                        d["hpoa_aug"]: f"2026-08-01 · {d['hpoa_aug'][:12]}"}
    assert labels["mondo"] == {d["mondo"]: f"2026-11-03 · {d['mondo'][:12]}"}
    assert labels["genes_to_phenotype"] == {d["genes"]: f"2026-09-01 · {d['genes'][:12]}",
                                            d["genes_old"]: f"{r.NOT_DECLARED} · {d['genes_old'][:12]}"}
    assert all("latest" not in label.lower() for found in labels.values() for label in found.values())
    fresh = bf.fresh_values(data)
    assert fresh["mondo"] == d["mondo"]
    assert [fresh[role] for role in ("hpo", "phenotype_hpoa", "genes_to_phenotype")] == [None] * 3
    values = _values(mondo=d["mondo"], hpo=d["hp_owl"], phenotype_hpoa=d["hpoa"],
                     genes_to_phenotype=d["genes"])
    drawn = _draw(data, values=values)
    assert _text(drawn["note_mondo"]) == "Release read now · Downloaded"
    assert _text(drawn["note_hpo"]) == "hp.owl · release declared · Downloaded"
    assert _text(drawn["note_phenotype_hpoa"]) == "phenotype.hpoa · release declared · From the import folder"
    assert _text(drawn["note_genes_to_phenotype"]) == "genes_to_phenotype.txt · release asked · Downloaded"
    old = _draw(data, values=_values(hpo=d["hp"], phenotype_hpoa=d["hpoa_aug"],
                                     genes_to_phenotype=d["genes_old"]))
    assert _text(old["note_hpo"]) == "hp.obo · release declared · Downloaded"
    assert _text(old["note_phenotype_hpoa"]) == "Release read now · Downloaded"
    assert _text(old["note_genes_to_phenotype"]) == "Release not known · Downloaded"
    # Every value escaped: a product recorded with markup reads as its literal text.
    item = dict(next(f for f in data["source_files"] if f["sha256"] == d["hp"]))
    item["receipts"] = [dict(x, product=ODD_MARKUP) for x in item["receipts"]]
    said = bf.chosen_facts_html("hpo", item)
    assert "<img" not in said and "&lt;img src=x onerror=alert" in said


def test_the_hpo_trio_line_says_one_release_a_mixed_trio_and_what_is_not_known(releases,
                                                                              monkeypatch):
    """**D1.9, D1.12**: under the selects, "● One HPO release: 2026-09-01" when the ontology and
    the annotation files name one release (the gene file's asked release among them); "▲ The
    disease annotations were made with HPO 2026-08-01 (read now); the ontology is 2026-09-01"
    for a file of another release, which the form never refuses (Build waits only on what the
    service checks); "○ Gene annotations: release not known". A disease annotations file whose
    receipts record no release is read now by one bounded head read of the stored file, once a
    fresh read and only for such a file; a read the system refuses reads "release not known"
    by its class and step, never the system's text. Fails at dc3a42a0: no trio line."""
    from src.data_sources import hpo_annotations

    d = releases
    reads = []
    real = hpo_annotations.head_lines_of
    monkeypatch.setattr(hpo_annotations, "head_lines_of",
                        lambda path: reads.append(Path(path).parent.name) or real(path))
    data = bf.fresh_files({})
    assert reads == [d["hpoa_aug"]], "one head read, of the one file whose receipts record none"
    one = _draw(data, values=_values(name="w", mondo=d["mondo"], hpo=d["hp"],
                                     phenotype_hpoa=d["hpoa"], genes_to_phenotype=d["genes"]))
    assert _trio(one["trio"]) == "● One HPO release: 2026-09-01"
    assert reads == [d["hpoa_aug"]], "drawing reads no file"
    mixed = _draw(data, values=_values(name="w", mondo=d["mondo"], hpo=d["hp"],
                                       phenotype_hpoa=d["hpoa_aug"],
                                       genes_to_phenotype=d["genes_old"]))
    assert _trio(mixed["trio"]) == ("▲ The disease annotations were made with HPO 2026-08-01 (read "
                                   "now); the ontology is 2026-09-01 ○ Gene annotations: release "
                                   "not known")
    assert "shep-st-warn" in mixed["trio"] and "shep-st-neutral" in mixed["trio"]
    assert mixed["build"]["interactive"] is True, "a mixed trio is said, never refused"
    june = _draw(data, values=_values(hpo=d["hp_june"], phenotype_hpoa=d["hpoa"]))
    assert _trio(june["trio"]) == ("▲ The disease annotations were made with HPO 2026-09-01; the "
                                  "ontology is 2026-06-01")
    assert _trio(_draw(data, values=_values(hpo=d["hp"]))["trio"]) == ""
    # A read the system refuses: its class and step, the exception logged, never its text.
    monkeypatch.setattr(hpo_annotations, "head_lines_of", lambda path: (_ for _ in ()).throw(
        PermissionError(13, "Permission denied", "/srv/secret/sources/phenotype.hpoa")))
    refused = bf.fresh_files({})
    line = _draw(refused, values=_values(hpo=d["hp"], phenotype_hpoa=d["hpoa_aug"]))
    assert _trio(line["trio"]) == (
        "○ Disease annotations: release not known (permission to read it is denied). Ask the "
        "administrator to check the file's permissions, then try again.")
    assert _text(line["note_phenotype_hpoa"]) == "Release not known · Downloaded"
    for words in (line["trio"], line["note_phenotype_hpoa"]):
        assert "Permission denied" not in words and "/srv" not in words and "Errno" not in words
    assert "2026-08-01" not in str(bf.pick_choices(refused, "phenotype_hpoa"))


def test_the_trio_keeps_a_parts_disagreeing_receipts_a_warning(releases):
    """**K01 part 2, fix round 2 (F5; BACKLOG 123, 2026-12-21)**: a chosen file whose receipts record
    two releases (two release Gets of the same bytes) is "▲ Receipts disagree: release 2026-06-01 and
    release 2026-08-01" under its select; the trio says the same warning, "▲ Gene annotations:
    receipts disagree, release 2026-06-01 and release 2026-08-01", never the neutral "○ Gene
    annotations: release not known" (§6: summarising never demotes a warning); an HPO file whose
    receipts disagree alike, Match the HPO release dimmed and tied to that line. At ba21901c both
    read "○ … release not known" (the UI probe's F5)."""
    d = releases
    data = bf.fresh_files({})

    def torn(sha, first="2026-06-01", second="2026-08-01"):
        item = next(f for f in data["source_files"] if f["sha256"] == sha)
        receipt = item["receipts"][-1]
        return {**item, "receipts": [{**receipt, "release": first, "release_basis": "requested"},
                                     {**receipt, "release": second, "release_basis": "requested",
                                      "acquired_at": "2026-12-21T09:00:00Z"}]}

    genes = torn(d["genes"])
    mixed = {**data, "source_files": [f for f in data["source_files"] if f["sha256"] != d["genes"]]
             + [genes]}
    drawn = _draw(mixed, values=_values(name="w", mondo=d["mondo"], hpo=d["hp"],
                                        phenotype_hpoa=d["hpoa"], genes_to_phenotype=d["genes"]))
    line = ("▲ Gene annotations: receipts disagree, release 2026-06-01 and release 2026-08-01 ● One "
            "HPO release: 2026-09-01")
    assert _trio(drawn["trio"]) == line, drawn["trio"]
    assert "shep-st-warn" in drawn["trio"] and "shep-st-neutral" not in drawn["trio"]
    assert _text(drawn["note_genes_to_phenotype"]).startswith(
        "▲ Receipts disagree: release 2026-06-01 and release 2026-08-01")
    hpo = torn(d["hp"], "2026-06-01", "2026-09-01")
    both = {**data, "source_files": [f for f in data["source_files"] if f["sha256"] != d["hp"]]
            + [hpo]}
    drawn = _draw(both, values=_values(name="w", hpo=d["hp"], phenotype_hpoa=d["hpoa"]))
    assert _trio(drawn["trio"]) == "▲ HPO: receipts disagree, release 2026-06-01 and release 2026-09-01"
    assert f'data-for="{bf.MATCH_ID}"' in drawn["trio"]
    assert re.search(rf'<button[^>]*id="{bf.MATCH_ID}"[^>]*disabled', drawn["trio"]), drawn["trio"]


def test_match_the_hpo_release_fills_the_one_file_of_each_and_otherwise_says_how_many(
        releases, monkeypatch):
    """**D1.9**: Match the HPO release (operator only) sets each annotation select to the one
    ready file of the ontology's release (a release read now counts), and where there is none
    or several leaves the select as it is and says how many: no silent pick. It is dimmed
    beside its need while no HPO file of a known release is chosen, locked with D8's phrase
    for a request D8 refuses, whose handler changes nothing. Fails at dc3a42a0: no Match."""
    import types

    from tests.fixtures.operator_access import gradio_request, operator_request

    d = releases
    data = bf.fresh_files({})
    allowed = operator_request(monkeypatch)
    act = types.SimpleNamespace(_data={"act": bf.MATCH_ACT})
    mixed = _values(name="w", mondo=d["mondo"], hpo=d["hp"], phenotype_hpoa=d["hpoa_aug"],
                    genes_to_phenotype=d["genes_old"])
    fields = [mixed[key] for key in bf.FIELDS]
    out = bf._on_match(dsp.WORKSPACES, data, bf.FORM, [], OPERATOR_ACCESS, *fields, act, allowed)
    touched, matched, *drawn = out
    drawn = dict(zip(_DRAWN, drawn, strict=True))
    assert drawn["phenotype_hpoa"]["value"] == d["hpoa"]
    assert drawn["genes_to_phenotype"]["value"] == d["genes"]
    assert drawn["hpo"]["value"] == d["hp"] and drawn["mondo"]["value"] == d["mondo"]
    assert touched == ["phenotype_hpoa", "genes_to_phenotype"] and matched is None
    assert _trio(drawn["trio"]) == "● One HPO release: 2026-09-01"
    assert _match(drawn["trio"]) == bf.MATCH
    # No file of the ontology's release: each select stays as it was, and the words say so.
    june = _values(hpo=d["hp_june"], phenotype_hpoa=d["hpoa_aug"])
    _t, said, *drawn = bf._on_match(dsp.WORKSPACES, data, bf.FORM, [], OPERATOR_ACCESS,
                                    *[june[key] for key in bf.FIELDS], act, allowed)
    drawn = dict(zip(_DRAWN, drawn, strict=True))
    assert drawn["phenotype_hpoa"]["value"] == d["hpoa_aug"] and drawn["genes_to_phenotype"]["value"] is None
    assert said == ("No Disease annotations file of HPO 2026-06-01 is ready. No Gene annotations file "
                    "of HPO 2026-06-01 is ready.")
    assert _match(drawn["trio"]) == f"{bf.MATCH} ○ {said}"
    # Two of one release: how many, never a pick.
    twin = dict(next(f for f in data["source_files"] if f["sha256"] == d["hpoa"]),
                sha256="a" * 64)
    two = {**data, "source_files": [*data["source_files"], twin]}
    values, filled, words = bf.match_values(_values(hpo=d["hp"]), two)
    assert filled == ["genes_to_phenotype"] and values["phenotype_hpoa"] is None
    assert words == "2 Disease annotations files of HPO 2026-09-01 are ready: choose one."
    # An ontology whose release is not known: the trio's line says it, tied to the dimmed Match,
    # and is not said again under it.
    odd_hp = dict(next(f for f in data["source_files"] if f["sha256"] == d["hp"]), sha256="b" * 64,
                  declared_version="v2026-09-01")
    odd_hp["receipts"] = [dict(x, release=None, release_basis="unreadable",
                               declared_version="v2026-09-01") for x in odd_hp["receipts"]]
    unknown = _draw({**data, "source_files": [*data["source_files"], odd_hp]},
                    values=_values(hpo="b" * 64, phenotype_hpoa=d["hpoa"]))
    assert _trio(unknown["trio"]) == "○ HPO: release not known"
    assert f'data-for="{bf.MATCH_ID}"' in unknown["trio"].split("shep-ds-matchline")[0]
    assert _match(unknown["trio"]) == bf.MATCH
    # Dimmed beside its need; locked for a request D8 refuses, its handler changing nothing.
    none = _draw(data, values=_values())
    assert re.search(rf'<button[^>]*id="{bf.MATCH_ID}"[^>]*disabled', none["trio"])
    assert _match(none["trio"]) == f"{bf.MATCH} ○ Choose an HPO file first."
    assert f'data-for="{bf.MATCH_ID}"' in none["trio"]
    locked = _draw(data, values=mixed, access=READ_ONLY_ACCESS)
    assert re.search(rf'<button[^>]*id="{bf.MATCH_ID}"[^>]*disabled', locked["trio"])
    assert _match(locked["trio"]) == f"🔒 {bf.MATCH} Operator controls only"
    refused = gradio_request(server=("192.0.2.10", 8264))
    assert bf._on_match(dsp.WORKSPACES, data, bf.FORM, [], OPERATOR_ACCESS, *fields, act,
                        refused) == [gr.update()] * (2 + bf.DRAWN)
    other = types.SimpleNamespace(_data={"act": "show"})
    assert bf._on_match(dsp.WORKSPACES, data, bf.FORM, [], OPERATOR_ACCESS, *fields, other,
                        allowed) == [gr.update()] * (2 + bf.DRAWN)


def _words(markup) -> str:
    """`_text` with no space before a closing mark (a digest's markup ends before its full stop)."""
    return re.sub(r"\s+([.,:;)])", r"\1", _text(markup))


def _ws_row(d, *, name="w-a", genes=None, section=None, imported=None):
    """A listed workspace as `read_datasets` gives it: its dataset record's four sources, its
    build record's ``sources`` section (None: built before K01) and its newest import."""
    digests = {"mondo": d["mondo"], "hpo": d["hp"], "phenotype_hpoa": d["hpoa"],
               "genes_to_phenotype": genes or d["genes"]}
    return {"name": name, "trainable": True,
            "facts": {"sources": [{"role": role, "digest": sha,
                                   "declared_version": "hp/releases/2026-09-01" if role == "hpo"
                                   else "releases/2026-11-03" if role == "mondo" else None}
                                  for role, sha in digests.items()]},
            "build": {"state": "recorded", "sources": section}, "imported": imported}


def test_build_from_these_sources_opens_new_workspace_with_the_four_digests(releases,
                                                                           monkeypatch):
    """**D1.10**: a workspace's details close its Sources group with "Build from these
    sources…" (operator only): it opens New workspace with the four digests its dataset record
    names, while each is a ready file here (no new service: the form is the build's, and Build
    submits it as any other); otherwise it is dimmed beside which are not and why: "Not kept
    here: Gene annotations 64a4eda1bc53. Get it again, or import its package.", a file kept
    but not ready to build, and a role whose read the system refused by N3's "Cannot be read"
    (its class and step said by the group, once). Locked with D8's phrase for a request D8
    refuses, whose handler opens nothing. Fails at dc3a42a0: no such control."""
    import types

    from tests.fixtures.operator_access import gradio_request, operator_request

    d = releases
    data = {**dsp.read_datasets(), "rows": [_ws_row(d)]}
    row = data["rows"][0]
    html = dsp.sources_group_html(data, row, allowed=True)
    usable = re.search(rf'<button[^>]*id="{bf.BUILD_FROM_ID}"[^>]*>', html).group(0)
    assert "disabled" not in usable and f'data-act="{bf.BUILD_FROM_ACT}"' in usable
    assert _text(html).endswith(bf.BUILD_FROM)
    allowed = operator_request(monkeypatch)
    act = types.SimpleNamespace(_data={"act": bf.BUILD_FROM_ACT})
    out = bf._on_build_from(dsp.WORKSPACES, data, "w-a", OPERATOR_ACCESS, act, allowed)
    place, touched, said, matched, *drawn, data_out = out
    drawn = dict(zip(_DRAWN, drawn, strict=True))
    assert (place, touched, said, matched) == (bf.FORM, [], None, None)
    assert {role: drawn[role]["value"] for role in ("mondo", "hpo", "phenotype_hpoa",
                                                    "genes_to_phenotype")} == {
        "mondo": d["mondo"], "hpo": d["hp"], "phenotype_hpoa": d["hpoa"],
        "genes_to_phenotype": d["genes"]}
    assert drawn["name"]["value"] == "" and drawn["drawn"]["values"]["hpo"] == d["hp"]
    assert data_out["source_files"], "the store read again"
    # Another act of the details' clicks is not this one's; a request D8 refuses opens nothing.
    other = types.SimpleNamespace(_data={"act": "show-models"})
    assert bf._on_build_from(dsp.WORKSPACES, data, "w-a", OPERATOR_ACCESS, other,
                             allowed) == [gr.update()] * (5 + bf.DRAWN)
    refused = gradio_request(server=("192.0.2.10", 8264))
    assert bf._on_build_from(dsp.WORKSPACES, data, "w-a", OPERATOR_ACCESS, act,
                             refused) == [gr.update()] * (5 + bf.DRAWN)
    locked = dsp.sources_group_html(data, row, allowed=False)
    button = re.search(rf'<button[^>]*id="{bf.BUILD_FROM_ID}"[^>]*>(.*?)</button>', locked)
    assert "disabled" in button.group(0) and _text(button.group(1)) == f"🔒 {bf.BUILD_FROM}"
    assert _text(locked).endswith(f"🔒 {bf.BUILD_FROM} Operator controls only")
    # A file not kept here: which, and the two ways to keep it.
    gone = "64a4eda1bc53" + "0" * 52
    data_gone = {**data, "rows": [_ws_row(d, genes=gone)]}
    html = dsp.sources_group_html(data_gone, data_gone["rows"][0], allowed=True)
    assert re.search(rf'<button[^>]*id="{bf.BUILD_FROM_ID}"[^>]*disabled', html)
    assert _words(html).endswith(f"{bf.BUILD_FROM} ○ Not kept here: Gene annotations 64a4eda1bc53. "
                                 "Get it again, or import its package.")
    assert f'data-for="{bf.BUILD_FROM_ID}"' in html
    out = bf._on_build_from(dsp.WORKSPACES, data_gone, "w-a", OPERATOR_ACCESS, act, allowed)
    assert dict(zip(_DRAWN, out[4:-1], strict=True))["genes_to_phenotype"]["value"] is None, \
        "a file gone is left unchosen, never another picked"
    # A file kept but not ready to build, and a role whose folder the system refused.
    data_bad = {**data, "source_files": [dict(f, buildable=False) if f["sha256"] == d["hp"] else f
                                         for f in data["source_files"]],
                "sources_unread": {"genes_to_phenotype": "the gene folder cannot be listed "
                                                         "(permission to list it is denied); Ask the "
                                                         "administrator to check the file's "
                                                         "permissions, then try again."}}
    data_bad["source_files"] = [f for f in data_bad["source_files"]
                                if f["role"] != "genes_to_phenotype"]
    said = _words(bf.build_from_html(data_bad, row, allowed=True))
    assert said == (f"{bf.BUILD_FROM} ✕ Cannot be read: Gene annotations {d['genes'][:12]}. "
                    f"Not ready to build here: HPO {d['hp'][:12]}. Sources says why.")
    group = _text(dsp.sources_group_html(data_bad, row, allowed=True))
    assert group.count("permission to list it is denied") == 1
    assert bf.build_from_html(data, {"name": "s", "facts": {"sources": []}}, allowed=True) == ""


def test_an_annotation_file_no_longer_kept_reads_its_version_as_its_build_recorded_it(releases):
    """**D1.11**: an annotation file the store no longer keeps reads the version its build
    record's receipts said (K01 part 2, fix round 1, F1 and PI-3, 2026-12-21: the release they
    record, "2026-09-01", where the version it declares stood, and so for a kept file:
    `test_workspaces_sources_version_is_the_release_its_build_recorded_under_its_own_help`):
    "2026-09-02, recorded at build", "…, recorded where it was built"
    for a workspace a package brought (those receipts are the origin's, never joined to this
    store); a role the build named by path reads "Built from files named by path: no receipt";
    a workspace built before K01 (no ``sources`` section) keeps today's "○ Unknown", and so
    does a file the store keeps (its receipts as before). The list item's releases are
    unchanged. Every value escaped. Fails at dc3a42a0: "○ Unknown" in every case."""
    d = releases
    gone = "7574949228b2" + "0" * 52
    data = {**dsp.read_datasets()}

    def section(named_by="store", declared="2026-09-02", sha=gone):
        receipts = (None if named_by != "store" else
                    [{"name": "receipt-20261220T074100Z-sources-x.json", "method": "download",
                      "acquired_at": "2026-12-20T07:41:00Z", "declared_version": declared,
                      "release": "2026-09-01", "release_basis": "declared",
                      "release_request": None, "product": "phenotype.hpoa",
                      "release_rule": "release-of/1"}])
        return {"rule": "build-sources/1",
                "roles": {"phenotype_hpoa": {"sha256": sha, "filename": "phenotype.hpoa",
                                             "named_by": named_by, "receipts": receipts}}}

    def cell(row):
        html = dsp.sources_group_html({**data, "rows": [row]}, row)
        rows = [_text(x) for x in re.findall(r"<tr>(.*?)</tr>", html)][1:]
        return next(x for x in rows if x.startswith("Disease annotations"))

    def row(**kwargs):
        made = _ws_row(d, **{k: v for k, v in kwargs.items() if k != "hpoa"})
        made["facts"]["sources"][2]["digest"] = kwargs.get("hpoa", gone)
        return made

    # K01 part 2, fix round 1 (F1, PI-3, 2026-12-21): the release the record says (2026-09-01),
    # where the version the file declares (2026-09-02) stood; a kept file reads the record too.
    assert cell(row(section=section())) == (f"Disease annotations 2026-09-01, recorded at build "
                                            f"{gone[:12]} ○ {r.NOT_KEPT_HERE}")
    brought = {"imported_at": "2026-12-21T08:00:00Z", "package": "pkg"}
    assert cell(row(section=section(), imported=brought)).startswith(
        "Disease annotations 2026-09-01, recorded where it was built")
    assert cell(row(section=section(named_by="path"))).startswith(
        "Disease annotations ○ Built from files named by path: no receipt")
    assert cell(row(section=None)).startswith("Disease annotations ○ Unknown")
    assert cell(row(section=section(sha="f" * 64))).startswith("Disease annotations ○ Unknown")
    kept = row(section=section(sha=d["hpoa"]), hpoa=d["hpoa"])
    assert cell(kept) == f"Disease annotations 2026-09-01 {d['hpoa'][:12]} From the import folder"
    before_k01 = f"Disease annotations 2026-09-02 {d['hpoa'][:12]} From the import folder"
    assert cell(row(section=None, hpoa=d["hpoa"])) == before_k01, "built before K01"
    odd_section = section(declared=ODD_MARKUP)
    odd_section["roles"]["phenotype_hpoa"]["receipts"][0].update(release=None, release_basis="none")
    odd = dsp.sources_group_html({**data}, row(section=odd_section))
    assert "<img" not in odd and "&lt;img src=x onerror=alert" in odd
    assert "recorded at build" in _text(odd)
    listed = {"declared_releases": ({"role": "mondo", "declared_version": "releases/2026-11-03"},
                                    {"role": "hpo", "declared_version": "hp/releases/2026-09-01"})}
    assert _text(r.sources_html(listed)) == "MONDO 2026-11-03 · HPO 2026-09-01"


def test_build_from_and_match_are_wired_in_the_selection_group():
    """KG K01 commit 6: Build from these sources… is the details' click (their one click
    script, `SHOW_JS`) answered by the build's own listener in the Datasets selection group,
    which writes the place, the form and the page's data, then puts the focus on the form's
    first field; Match the HPO release, the trio block's click (the same script), writes the
    form in the same group, starts nothing and gives the focus back to Match."""
    from tests.fixtures.datasets_states import clicked

    demo, _ctx, fns = _page()
    details = _elem(demo, "shep-ds-details")
    on_details = [fn for fn in demo.fns.values() if fn.fn is not None
                  and any(t == (details._id, "click") for t in fn.targets)]
    assert sorted(fn.name for fn in on_details) == ["_on_build_from", "_show_models"]
    build_from = next(fn for fn in on_details if fn.name == "_on_build_from")
    assert (build_from.concurrency_id, build_from.concurrency_limit) == (dsp.DATASETS_SELECTION, 1)
    assert _elem(demo, bf.NAME_ID) in build_from.outputs
    after = [fn for fn in demo.fns.values() if fn.trigger_after == build_from._id]
    assert after and after[0].fn is None and after[0].js == bf.FOCUS_FORM_JS
    match = clicked(demo, bf.TRIO_ID)
    assert [fn.name for fn in match][0] == "_on_match" and match[1].js == bf.FOCUS_MATCH_JS
    assert (match[0].concurrency_id, match[0].concurrency_limit) == (dsp.DATASETS_SELECTION, 1)
    assert _elem(demo, bf.pick_id("phenotype_hpoa")) in match[0].outputs
    assert "_on_build" not in [fn.name for fn in match]


def test_through_the_served_page_k01s_three_controls_act_for_an_operator_alone(releases,
                                                                               monkeypatch):
    """Integration condition 5 (R14, 2026-12-21), claim (c): Get a release…'s Choose, Match the
    HPO release and Build from these sources… through the route the page uses, Gradio's queue on
    the served page, with the session's states as the page holds them and the page's own access
    state saying allowed (a client that sends what a dimmed control would): for a request D8
    refuses each changes none of the session's states; for an operator's each acts (Choose sets
    the role's release, Build from these sources… opens New workspace, Match draws the form
    again). Get with a release item, for a request D8 refuses, says D8's refusal and starts
    nothing."""
    import inspect

    from src.api.services import source_acquisition
    from src.webui.app import mount_options
    from src.webui.components import sources_view as sv
    from tests.fixtures.served_page import ServedSession, served

    d = releases
    started = []
    monkeypatch.setattr(source_acquisition, "start", lambda items: started.append(items))
    demo, _ctx, fns = _page()
    common = {"role": "hpo", "text": "2026-09-01", "url": "", "override": {}, "choices": {},
              "access": OPERATOR_ACCESS, "pick": None, "selected": "w-a", "touched": [],
              "name": "", "place": bf.FORM, "num_train": 200, "num_val": 50,
              "val_disease_fraction": 0.2, "sample_seed": 42, "feature_dim": 64,
              "drawn": {"act": "get", "items": [{"role": "hpo", "method": "release",
                                                 "release": "2026-09-01"}]}}
    data = {"_on_release_choose": sv.read_sources(operator=True),
            "_on_build_from": {**bf.fresh_files({}), "rows": [_ws_row(d)], "serving": None,
                               "problem": None},
            "_on_match": bf.fresh_files({}), "_on_get": {"roots": []}}
    events = {"_on_build_from": {"act": bf.BUILD_FROM_ACT}, "_on_match": {"act": bf.MATCH_ACT}}

    def act(browser, name):
        fn = fns[name]
        params = [p for p in inspect.signature(fn.fn).parameters if p not in ("request", "evt")]
        values = {**common, "data": data[name]}
        sent = []
        for param, block in zip(params, fn.inputs, strict=True):
            if isinstance(block, gr.State):
                if param in values:
                    browser.set_state(block, values[param])
                sent.append(None)
            else:
                sent.append(values.get(param))
        states = [b for b in fn.outputs if isinstance(b, gr.State)]
        before = [json.dumps(browser.state(b), sort_keys=True, default=str) for b in states]
        assert browser.wait(browser.join(fn, sent, events.get(name)))
        after = [json.dumps(browser.state(b), sort_keys=True, default=str) for b in states]
        return [i for i, (x, y) in enumerate(zip(before, after, strict=True)) if x != y], fn, states

    with served(demo, **mount_options()) as base:
        for allowed in (False, True):
            if allowed:
                monkeypatch.setenv("SHEPHERD_DEPLOYMENT_MODE", "M1")
            else:
                monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)
            browser = ServedSession(base, demo)
            close = fns["_on_release_close"]
            assert browser.wait(browser.join(close, [None] * len(close.inputs)))
            changed = {name: act(browser, name)
                       for name in ("_on_release_choose", "_on_build_from", "_on_match")}
            if not allowed:
                assert {name: c[0] for name, c in changed.items()} == dict.fromkeys(changed, [])
                changed_get, fn, states = act(browser, "_on_get")
                said = browser.state(fn.outputs[1])
                assert said["kind"] == "error" and said["words"].startswith("Refused: ")
                assert started == []
            else:
                assert all(c[0] for c in changed.values()), changed
                _, fn, states = changed["_on_release_choose"]
                assert browser.state(fn.outputs[0]) == {
                    "hpo": {"method": "release", "release": "2026-09-01"}}
                _, fn, states = changed["_on_build_from"]
                assert browser.state(fn.outputs[0]) == bf.FORM
            browser.close()


def _k01_section(d, *, genes_release="2026-08-01"):
    """A K01 build record's ``sources`` section as a ``--source`` build of the release store's
    files writes it: MONDO's receipt from before K01, HPO's and the disease annotations'
    releases declared, and the gene file's asked (`genes_release`)."""
    def receipt(**facts):
        return {"name": "receipt-20261221T074000Z-sources-x.json", "method": "download",
                "acquired_at": "2026-12-21T07:40:00Z", **facts}

    k01 = {"release_request": None, "release_rule": "release-of/1"}
    return {"rule": "build-sources/1", "roles": {
        "mondo": {"sha256": d["mondo"], "filename": "mondo.obo", "named_by": "store",
                  "receipts": [receipt(declared_version="releases/2026-11-03")]},
        "hpo": {"sha256": d["hp"], "filename": "hp.obo", "named_by": "store",
                "receipts": [receipt(declared_version="hp/releases/2026-09-01",
                                     release="2026-09-01", release_basis="declared",
                                     product="hp.obo", **k01)]},
        "phenotype_hpoa": {"sha256": d["hpoa"], "filename": "phenotype.hpoa", "named_by": "store",
                           "receipts": [receipt(declared_version="2026-09-02", release="2026-09-01",
                                                release_basis="declared", product="phenotype.hpoa",
                                                **k01)]},
        "genes_to_phenotype": {"sha256": d["genes"], "filename": "genes_to_phenotype.txt",
                               "named_by": "store",
                               "receipts": [receipt(declared_version=None, release=genes_release,
                                                    release_basis="requested",
                                                    product="genes_to_phenotype.txt",
                                                    **{**k01, "release_request": genes_release})]}}}


def test_workspaces_sources_version_is_the_release_its_build_recorded_under_its_own_help(releases):
    """**K01 part 2, fix round 1 (F1, PI-3; BACKLOG 123, 2026-12-21)**: a workspace's Sources (4)
    Version is the release each file had when the workspace was built, as its build record says
    (D1.11's facts; the design's §2.4: release facts travel inside ``workspace_build.json``, and
    an importing server shows them as recorded where the workspace was built), kept here or
    not, with how it is known ("(asked)", "(read now)") as Sources says it; ", recorded where it
    was built" for a workspace a package brought, whose files this server got again with none of
    those facts; ", recorded at build" for a file this server no longer keeps. A workspace built
    before K01 (no section) reads as before, the version each file declares. Its ⓘ is the
    column's own and says this; Sources' ⓘ is unchanged. At 50987eb9 a kept file read its
    declared version (disease annotations 2026-09-02, gene annotations ○ Not declared) under
    Sources' ⓘ ("The release a file belongs to, else …"), and the asked release reached no page
    of an importing server."""
    from src.webui.components import help as h
    from src.webui.components import sources_view as sv

    d = releases
    data = {**dsp.read_datasets()}

    def cells(row):
        html = dsp.sources_group_html({**data, "rows": [row]}, row)
        rows = [_words(y) for y in re.findall(r"<tr>(.*?)</tr>", html)[1:]]
        names = ("MONDO", "HPO", "Disease annotations", "Gene annotations")
        return html, {name: next(x for x in rows if x.startswith(name + " ")) for name in names}

    html, at_origin = cells(_ws_row(d, section=_k01_section(d)))
    assert at_origin["MONDO"] == f"MONDO 2026-11-03 (read now) {d['mondo'][:12]} Downloaded"
    assert at_origin["HPO"] == f"HPO 2026-09-01 {d['hp'][:12]} Downloaded"
    assert at_origin["Disease annotations"].startswith(f"Disease annotations 2026-09-01 {d['hpoa'][:12]}")
    assert at_origin["Gene annotations"] == f"Gene annotations 2026-08-01 (asked) {d['genes'][:12]} Downloaded"
    # The column's own ⓘ, which says what the cells are; Sources' is unchanged.
    head = re.search(r"<thead>.*?</thead>", html, re.S).group(0)
    assert 'data-help="ds-src-version"' not in head and f'data-help="{dsp.VERSION_HELP}"' in head
    title, text = dsp.PAGE_HELP[dsp.VERSION_HELP]
    lead = text.split("\n")[0]
    assert title == "Version" and "release each file had at build" in lead and "declares" in lead
    assert "recorded at build, or where it was built" in text and "(asked)" in text
    assert sv.TOPIC_HELP["ds-src-version"][1].startswith("The release a file belongs to")
    assert h.budget_problems(text, h.TEXT_BUDGET) == ()
    # A workspace a package brought: the facts as recorded where it was built.
    brought = {"imported_at": "2026-12-21T08:00:00Z", "package": "pkg"}
    _html, imported = cells(_ws_row(d, section=_k01_section(d), imported=brought))
    assert imported["Gene annotations"].startswith(
        f"Gene annotations 2026-08-01 (asked), recorded where it was built {d['genes'][:12]}")
    assert imported["Disease annotations"].startswith(
        "Disease annotations 2026-09-01, recorded where it was built")
    # Built before K01: the version each file declares, as before.
    _html, before = cells(_ws_row(d, section=None))
    assert before["Disease annotations"].startswith(f"Disease annotations 2026-09-02 {d['hpoa'][:12]}")
    assert before["Gene annotations"].startswith(f"Gene annotations ○ {r.NOT_DECLARED}")
    # Every value escaped.
    odd = _k01_section(d)
    odd["roles"]["genes_to_phenotype"]["receipts"][0]["declared_version"] = ODD_MARKUP
    odd["roles"]["phenotype_hpoa"]["receipts"][0]["release_basis"] = ODD_MARKUP
    html = dsp.sources_group_html(data, _ws_row(d, section=odd))
    assert "<img" not in html


def _record_trio(hpo="2026-09-01", hpoa=("2026-09-01", "declared"), genes=(None, "none")):
    """A K01 build record's ``hpo_trio`` as the build parsed it (`workspace_build.hpo_trio`)."""
    return {"release_rule": "release-of/1", "ontology": {"release": hpo, "basis": "declared"},
            "phenotype_hpoa": {"release": hpoa[0], "basis": hpoa[1]},
            "genes_to_phenotype": {"release": genes[0], "basis": genes[1]}, "verdict": "differs"}


def _named(d, how, *, receipts=None):
    """A K01 build record's ``sources`` section whose four files were named `how` (a role -> its
    ``named_by``), with no receipts for a file not named ``store`` (`receipts`: a role -> its)."""
    files = {"mondo": (d["mondo"], "mondo.obo"), "hpo": (d["hp"], "hp.obo"),
             "phenotype_hpoa": (d["hpoa"], "phenotype.hpoa"),
             "genes_to_phenotype": (d["genes"], "genes_to_phenotype.txt")}
    return {"rule": "build-sources/1", "roles": {
        role: {"sha256": sha, "filename": name, "named_by": how[role],
               "receipts": (receipts or {}).get(role) if how[role] == "store" else None}
        for role, (sha, name) in files.items()}}


def test_workspaces_version_reads_the_record_for_every_k01_built_file_whatever_named_it(releases):
    """**K01 part 2, fix round 2 (P2-1; BACKLOG 123, 2026-12-21)**: Workspaces details' Version
    ("the release each file had at build, as its build record says it") reads the build record's
    facts for every file of a workspace built at K01, whatever named the file and whatever its
    receipts hold: the HPO trio the build recorded (the release it parsed, or the one asked) for
    HPO, the disease annotations and the gene file, the receipts' for MONDO (its declared version
    where the record holds no receipt), in Sources' basis words; a workspace built before K01
    keeps today's words. One case
    per kind: named by ``--source``, by path flags (kept here), found by the build itself, built
    from receipts written before K01, and brought by a package. At ba21901c a file named by path
    and kept, and one whose receipts predate K01, read the version it declares (the second probe's
    P2-1: "Disease annotations 2026-09-02" beside a record whose trio says 2026-09-01, and
    2026-09-02 for annotations made with HPO 2026-08-01)."""
    d = releases
    data = {**dsp.read_datasets()}
    store = {"mondo": "store", "hpo": "store", "phenotype_hpoa": "store", "genes_to_phenotype": "store"}
    by_path = dict.fromkeys(store, "path")

    def cells(section, **row):
        made = _ws_row(d, section=section, **row)
        html = dsp.sources_group_html({**data, "rows": [made]}, made)
        rows = [_words(y) for y in re.findall(r"<tr>(.*?)</tr>", html)[1:]]
        names = ("MONDO", "HPO", "Disease annotations", "Gene annotations")
        return {name: next(x for x in rows if x.startswith(name + " ")) for name in names}

    def version(cell, name, digest):
        return cell.split(f"{name} ", 1)[1].split(f" {digest[:12]}")[0]

    def versions(section, **row):
        got = cells(section, **row)
        return [version(got["MONDO"], "MONDO", d["mondo"]), version(got["HPO"], "HPO", d["hp"]),
                version(got["Disease annotations"], "Disease annotations", d["hpoa"]),
                version(got["Gene annotations"], "Gene annotations", d["genes"])]

    # Named by --source, its receipts K01's: as fix round 1 had it, the trio agreeing.
    by_store = _k01_section(d)
    by_store["hpo_trio"] = _record_trio(genes=("2026-08-01", "requested"))
    assert versions(by_store) == ["2026-11-03 (read now)", "2026-09-01", "2026-09-01",
                                  "2026-08-01 (asked)"]
    # Named by path flags, every file kept here: the trio's releases; MONDO, whose record holds the
    # version it declared only, and the gene file, which declares none, read today's words.
    # K01 part 2, fix round 3 (the third probe's D, 2026-12-21): the two the record holds no release
    # of read as Sources reads the file kept here ("(read now)", "(asked)"), no longer the version
    # they declare alone ("2026-11-03", "○ Not declared").
    # K01 part 2, fix round 4 (the fourth probe's D2, 2026-12-21): the record alone. MONDO by the
    # release the version its dataset record holds gives (as the trio reads HPO's); the gene file,
    # of which the record holds no release, says so first, then this server's receipt now.
    assert versions(dict(_named(d, by_path), hpo_trio=_record_trio())) == [
        "2026-11-03", "2026-09-01", "2026-09-01",
        f"○ {dsp.NOT_RECORDED_AT_BUILD} · kept here as 2026-09-01 (asked)"]
    # Found by the build itself (the ontologies from the roots or the cache).
    found = dict(_named(d, {**by_path, "mondo": "found", "hpo": "found"}),
                 hpo_trio=_record_trio(hpo="2026-06-01"))
    assert versions(found)[:3] == ["2026-11-03", "2026-06-01", "2026-09-01"]
    # Built by --source from receipts written before K01 (no release facts): the release the
    # build parsed, the disease annotations' HPO 2026-08-01, never their own #version 2026-09-02.
    old = {"name": "receipt-20261201T000000Z-sources-x.json", "method": "download",
           "acquired_at": "2026-12-01T00:00:00Z"}
    pre_k01 = dict(_named(d, store, receipts={
        "mondo": [{**old, "declared_version": "releases/2026-11-03"}],
        "hpo": [{**old, "declared_version": "hp/releases/2026-09-01"}],
        "phenotype_hpoa": [{**old, "declared_version": "2026-09-02"}],
        "genes_to_phenotype": [{**old, "declared_version": None}]}),
        hpo_trio=_record_trio(hpoa=("2026-08-01", "declared")))
    assert versions(pre_k01) == ["2026-11-03 (read now)", "2026-09-01", "2026-08-01",
                                 f"○ {r.NOT_DECLARED}"]
    # Brought by a package: the same facts, as recorded where it was built.
    brought = {"imported_at": "2026-12-21T08:00:00Z", "package": "pkg"}
    assert versions(by_store, imported=brought) == [
        "2026-11-03 (read now), recorded where it was built",
        "2026-09-01, recorded where it was built", "2026-09-01, recorded where it was built",
        "2026-08-01 (asked), recorded where it was built"]
    # Named by path and not kept here: its release recorded at build, and that no receipt says
    # where it came from (P3-7); with no release recorded, that alone, as before.
    gone = "7574949228b2" + "0" * 52
    not_kept = _named(d, by_path)
    not_kept["roles"]["phenotype_hpoa"]["sha256"] = gone
    made = _ws_row(d, section=dict(not_kept, hpo_trio=_record_trio()))
    made["facts"]["sources"][2]["digest"] = gone
    cell = next(x for x in (_words(y) for y in re.findall(
        r"<tr>(.*?)</tr>", dsp.sources_group_html({**data, "rows": [made]}, made))[1:])
        if x.startswith("Disease annotations"))
    assert cell.startswith("Disease annotations 2026-09-01, recorded at build ○ Built from files "
                           "named by path: no receipt"), cell
    # Built before K01: the version each file declares, as before.
    assert versions(None)[2:] == ["2026-09-02", f"○ {r.NOT_DECLARED}"]
    # Escaped, whatever the record holds.
    odd = dict(_named(d, by_path), hpo_trio=_record_trio(hpo=ODD_MARKUP))
    html = dsp.sources_group_html(data, _ws_row(d, section=odd))
    assert "<img" not in html and "&lt;img src=x onerror=alert" in html



def test_a_k01_built_file_its_record_holds_no_release_of_says_so_then_what_is_kept_here(releases):
    """**K01 part 2, fix round 4 (the fourth probe's D2; BACKLOG 123, 2026-12-21; revises fix round
    3's D).** Workspaces details' Version reads the build record (D1.11: what was recorded at build).
    A file of a workspace built at K01 whose record holds no release for it (named by path flags or
    found by the build itself: no receipt in the record, and the gene file, which declares nothing,
    is not in the record's HPO trio with a release) and that this store keeps says that first, then
    the store's value as this server's receipt now: "○ Not recorded at build · kept here as
    2026-09-01 (asked)", never the store's value alone, as if the build had recorded it. An ontology
    so named reads the release the version its dataset record holds (recorded at build) gives by the
    release rule, as the build's HPO trio reads HPO's, kept here or not. At 182beac2 the gene file
    read "2026-09-01 (asked)", the store's receipt (asked before or after the build alike), while
    the record's trio says release None, and MONDO read the store's "2026-11-03 (read now)" kept
    here (a receipt written before K01) but "2026-11-03" with no word of the record not kept."""
    from src.webui.components import sources_view as sv

    d = releases
    data = {**dsp.read_datasets()}
    listed = {(f["role"], f["sha256"]): f for f in data["source_files"]}
    by_path = dict.fromkeys(("mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype"), "path")
    found = {**by_path, "mondo": "found", "hpo": "found"}
    for how in (by_path, found):
        made = _ws_row(d, section=dict(_named(d, how), hpo_trio=_record_trio()))
        html = dsp.sources_group_html({**data, "rows": [made]}, made)
        rows = [_words(y) for y in re.findall(r"<tr>(.*?)</tr>", html)[1:]]
        gene = next(x for x in rows if x.startswith("Gene annotations "))
        kept_now = _words(sv.release_html("genes_to_phenotype", listed[("genes_to_phenotype", d["genes"])]))
        assert kept_now == "2026-09-01 (asked)"
        assert gene.startswith(f"Gene annotations ○ Not recorded at build · kept here as {kept_now} "
                               f"{d['genes'][:12]}"), gene
        assert gene.count(" · ") == 1
        assert next(x for x in rows if x.startswith("MONDO")).startswith(f"MONDO 2026-11-03 {d['mondo'][:12]}")
    # MONDO and the gene file not kept here: the record's facts alone, as recorded at build.
    gone_mondo, gone_genes = "1" * 64, "2" * 64
    section = dict(_named(d, by_path), hpo_trio=_record_trio())
    section["roles"]["mondo"]["sha256"] = gone_mondo
    section["roles"]["genes_to_phenotype"]["sha256"] = gone_genes
    made = _ws_row(d, section=section, genes=gone_genes)
    made["facts"]["sources"][0]["digest"] = gone_mondo
    rows = [_words(y) for y in re.findall(r"<tr>(.*?)</tr>",
                                           dsp.sources_group_html({**data, "rows": [made]}, made))[1:]]
    assert next(x for x in rows if x.startswith("MONDO")).startswith(
        "MONDO 2026-11-03, recorded at build "), rows
    assert next(x for x in rows if x.startswith("Gene annotations")).startswith(
        f"Gene annotations ○ {dsp.BUILT_BY_PATH} {gone_genes[:12]}"), rows
    # A declaration the release rule does not read as a release, recorded at build: said as one.
    odd = _ws_row(d, section=dict(_named(d, by_path), hpo_trio=_record_trio()))
    odd["facts"]["sources"][0]["declared_version"] = "v2026-11-03"
    rows = [_words(y) for y in re.findall(r"<tr>(.*?)</tr>",
                                           dsp.sources_group_html({**data, "rows": [odd]}, odd))[1:]]
    assert next(x for x in rows if x.startswith("MONDO")).startswith(
        "MONDO Declares v2026-11-03 "), rows
    # The ⓘ says which kind of value each cell holds.
    text = dsp.PAGE_HELP[dsp.VERSION_HELP][1]
    assert "Not recorded at build · kept here as …: this server's receipt now" in text


def test_a_declared_version_the_release_rule_does_not_read_is_said_as_one_in_sources(releases):
    """**K01 part 2, fix round 4 (the fourth probe's D; BACKLOG 123, 2026-12-21).** Sources' Version
    says a version a file declares that the release rule does not read as a release as that, in
    D1.7's row words in the shortest form the one-line cell allows ("Declares 2026-09-02", the whole
    "…; not read as a release" its title), never as a release: the disease
    annotations kept from a receipt written before K01, whose release (its ``#hpo-version:``,
    2026-08-01) the listing never reads (D1.12). At 182beac2 its cell read "2026-09-02" under an ⓘ
    that says the release, where the build form and Workspaces said 2026-08-01. What reads releases
    only is unchanged: the role's "+N more" counts no such file, the marks take none, its option in
    the build form reads the release read now from its head, and the ⓘ says the cell's two kinds."""
    from src.webui.components import sources_view as sv

    d = releases
    data = sv.read_sources(operator=True)
    item = next(f for f in data["files"] if f["sha256"] == d["hpoa_aug"])
    cell = sv.release_html("phenotype_hpoa", item)
    assert _words(cell) == "Declares 2026-09-02"
    assert 'title="Declares 2026-09-02; not read as a release"' in cell
    files = sv.files_table_html(data, "phenotype_hpoa", {}, True)
    row = next(x for x in re.findall(r"<tr[^>]*>.*?</tr>", files, re.S) if d["hpoa_aug"][:12] in x)
    assert "Declares 2026-09-02" in _words(row) and "2026-08-01" not in _words(row)
    # The role's row: the newest ready file's release; no "+1 more" for a file of no known release.
    assert _words(sv.version_cell(data, "phenotype_hpoa")) == "2026-09-01"
    assert sv.marks_html(data, "phenotype_hpoa", item) == ""
    # The build form's option reads its release read now from its head, never the declaration.
    form = bf.fresh_files({})
    option = {value: label for label, value in bf.pick_choices(form, "phenotype_hpoa")}
    assert option[d["hpoa_aug"]] == f"2026-08-01 · {d['hpoa_aug'][:12]}"
    lead = sv.TOPIC_HELP["ds-src-version"][1].split("\n")[0]
    assert lead.startswith("The release a file belongs to") and "Declares …" in lead


def test_match_and_the_options_say_a_refused_release_read_and_pick_nothing_silently(
        release_store, monkeypatch, tmp_path):
    """**K01 part 2, fix round 1 (PI-5; BACKLOG 123, 2026-12-21)**: where the release of a ready
    file is read now (D1.12) and the system refuses the read, its release is not known: its
    option says "Not known" (never the version it declares, a date its release is not), and
    Match the HPO release picks no file of that role, since that file may be of the release
    asked, and says why by N3's class and step (no silent pick, D1.9). The other role is
    matched as before. Restored, Match says how many. At 50987eb9 Match picked the other file
    and said nothing of the refused one, and its option read its declared version
    (2026-09-02)."""
    from src.data_sources import hpo_annotations
    from src.webui.components import sources_view as sv

    store = tmp_path / "sources"
    shutil.copytree(release_store["store"], store)
    monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(store))
    (tmp_path / "ws").mkdir()
    monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(tmp_path / "ws"))
    monkeypatch.setattr(dsp, "read_status", lambda: (None, "x"))
    _no_build(monkeypatch)
    d = release_store["d"]
    hpoa = (SOURCE_FIXTURE / "phenotype.hpoa").read_bytes() + b"#a second copy, other bytes\n"
    b = _keep(store, "phenotype_hpoa", hpoa, version="2026-09-02", at="2026-11-29T07:45:30Z",
              job="sources-20261129-074530-f7f7f7", locator="https://x.test/phenotype.hpoa", k01=False)
    data = bf.fresh_files({})
    options = {v: k for k, v in bf.pick_choices(data, "phenotype_hpoa")}
    assert options[b] == f"2026-09-01 · {b[:12]}"
    values, filled, words = bf.match_values(_values(hpo=d["hp"]), data)
    assert values["phenotype_hpoa"] is None and filled == ["genes_to_phenotype"]
    assert words == "2 Disease annotations files of HPO 2026-09-01 are ready: choose one."
    # The read of B's head refused by the system.
    real = hpo_annotations.head_lines_of

    def refused(path):
        if Path(path).parent.name == b:
            raise PermissionError(13, "SYSMARKER", str(path))
        return real(path)
    monkeypatch.setattr(hpo_annotations, "head_lines_of", refused)
    data = bf.fresh_files({})
    options = {v: k for k, v in bf.pick_choices(data, "phenotype_hpoa")}
    assert options[b] == f"{sv.NOT_KNOWN} · {b[:12]}", options
    assert options[d["hpoa"]] == f"2026-09-01 · {d['hpoa'][:12]}"
    values, filled, words = bf.match_values(_values(hpo=d["hp"]), data)
    assert values["phenotype_hpoa"] is None, "no silent pick of the other file"
    assert filled == ["genes_to_phenotype"] and values["genes_to_phenotype"] == d["genes"]
    assert words == (f"No Disease annotations file is picked: the release of {b[:12]} is not known "
                     "(permission to read it is denied). Ask the administrator to check the file's "
                     "permissions, then try again.")
    for said in (words, str(bf.pick_choices(data, "phenotype_hpoa"))):
        assert "SYSMARKER" not in said and "Errno" not in said and "2026-09-02" not in said
