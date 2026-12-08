"""
Runtime status reporting must survive the failures it exists to report.
=======================================================================
A deployment once lost its GNN and kept serving: the pipeline fell back to path
reasoning, returned a full ranked result, and answered 200. That happened on a
real machine for a whole session. The signals existed — a tick turned into a
cross, one INFO line in the log — but neither was proportionate to the
consequence. Since K7 no diagnosis is answered without a model: a pipeline
without its GNN is refused at its build, and with none loaded the service
refuses every diagnosis.

Two surfaces were added for that, and both are tested here:

  - `src/utils/version_checker.py` and `GET /system/runtime`, which say which
    torch / CUDA / PyG stack the process is actually on;
  - the Diagnosis card, which says on every read when no model is loaded or a
    model is reported without its GNN.

The load-bearing test is `test_probe_survives_an_unimportable_torch`. A reporter
that raises when torch is broken reports nothing at exactly the moment it is
needed, which is worse than having no reporter — the page would fail to render
rather than render the bad news.
"""
import importlib
import re

import pytest

from src.utils import version_checker
from src.utils.version_checker import (
    DEGRADED,
    NOTICE,
    OK,
    format_runtime_line,
    probe_runtime,
)

LIBNCCL_ERROR = "libnccl.so.2: cannot open shared object file: No such file or directory"


@pytest.fixture(autouse=True)
def _clear_probe_cache():
    """probe_runtime caches for the life of the process; tests must not inherit it."""
    version_checker._cached = None
    yield
    version_checker._cached = None


def _block_imports(monkeypatch, blocked, error=LIBNCCL_ERROR):
    """Make the named top-level packages fail to import, as a broken install does."""
    real = importlib.import_module

    def fake(name, *args, **kwargs):
        if name.split(".")[0] in blocked:
            raise ImportError(error)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(version_checker.importlib, "import_module", fake)


# ---------------------------------------------------------------------------
# The reporter itself
# ---------------------------------------------------------------------------
def test_probe_reports_a_status_and_never_raises():
    report = probe_runtime(force=True)
    assert report["status"] in (OK, NOTICE, DEGRADED)
    assert isinstance(report["issues"], list)
    for key in ("python", "platform", "torch", "torch_geometric", "pyg_native", "retrieval"):
        assert key in report


def test_probe_survives_an_unimportable_torch(monkeypatch, caplog):
    """The case this module exists for, using the error a real machine produced. **The import's
    own error is in the service log, never in the report** (the review of LR2b, R0-RV-SE-4: the
    open API, ``GET /api/v1/system/runtime``, returned it as each module's ``error``, a shared
    library's path among them; fails on eff7330)."""
    _block_imports(monkeypatch, {"torch", "torch_geometric"})

    with caplog.at_level("INFO", logger=version_checker.__name__):
        report = probe_runtime(force=True)  # must not raise

    assert report["status"] == DEGRADED
    assert report["torch"]["available"] is False
    assert report["torch"]["error"] == report["torch_geometric"]["error"] \
        == version_checker.NOT_IMPORTABLE
    assert LIBNCCL_ERROR not in repr(report) and LIBNCCL_ERROR in caplog.text
    assert any("torch is not importable" in i for i in report["issues"])


def test_probe_reports_its_own_failure_rather_than_raising(monkeypatch, caplog):
    """Defence in depth for the unforeseen.

    Each individual probe already catches, so this covers the outer guard: if
    anything in the report builder fails in a way not anticipated, the caller
    still receives a report saying so instead of an exception. It says the
    consequence and where the error is, never the exception's text, which goes
    to the service log with its traceback (LR2e; the WebUI skill's §9b).
    """
    def exploding(*a, **k):
        raise RuntimeError("unforeseen")

    monkeypatch.setattr(version_checker, "_build_report", exploding)

    with caplog.at_level("WARNING", logger=version_checker.__name__):
        report = probe_runtime(force=True)  # must not raise

    assert report["status"] == DEGRADED
    assert report["issues"] == ["Runtime state unknown: the runtime probe failed."]
    assert "unforeseen" not in repr(report)
    (logged,) = [rec for rec in caplog.records if rec.exc_info]
    assert "unforeseen" in str(logged.exc_info[1])


def test_missing_torch_geometric_alone_is_degraded(monkeypatch):
    """torch alone is not enough — GNN scoring needs PyG."""
    pytest.importorskip("torch")
    _block_imports(monkeypatch, {"torch_geometric"}, error="No module named 'torch_geometric'")

    report = probe_runtime(force=True)

    assert report["status"] == DEGRADED
    assert any("torch_geometric" in i for i in report["issues"])


def _fake_probes(monkeypatch, overrides):
    """Replace specific probe targets, leaving the rest real.

    Keyed by the *import target*, not the report key — which is the distinction
    the cuVS probe got wrong: `import cuvs` succeeding says nothing about
    `cuvs.neighbors`, and it is the latter the backend needs.
    """
    real = version_checker._probe_module
    monkeypatch.setattr(
        version_checker, "_probe_module", lambda name: overrides.get(name) or real(name)
    )


_PRESENT = {"available": True, "version": "25.2", "error": None}


def _absent(msg):
    return {"available": False, "version": None, "error": msg}


def test_cuvs_without_cupy_is_a_notice_not_a_failure(monkeypatch):
    """The state observed on a real deployment: importable, unusable, not fatal."""
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    _fake_probes(monkeypatch, {
        "cuvs": _PRESENT,
        "cuvs.neighbors": _PRESENT,
        "cupy": _absent("No module named 'cupy'"),
    })

    report = probe_runtime(force=True)

    assert report["status"] == NOTICE
    assert any("cupy is missing" in i for i in report["issues"])


def test_cuvs_installed_but_neighbors_broken_is_not_silent(monkeypatch):
    """`import cuvs` succeeding is not evidence the backend can be constructed.

    CuVSIndex needs `from cuvs.neighbors import ivf_flat, ivf_pq`
    (cuvs_backend.py:126). Probing the top-level package and reporting the deeper
    capability is precisely the defect this reporter exists to expose, so it must
    not commit it.
    """
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    _fake_probes(monkeypatch, {
        "cuvs": _PRESENT,
        "cuvs.neighbors": _absent("libcuvs.so: cannot open shared object file"),
        "cupy": _PRESENT,
    })

    report = probe_runtime(force=True)

    assert report["retrieval"]["cuvs"]["available"] is False
    assert report["status"] in (NOTICE, DEGRADED)
    assert any("cuvs.neighbors is not importable" in i for i in report["issues"])
    # And it must not be presented as a working backend.
    line = format_runtime_line(report)
    assert "cuVS" not in line


def test_missing_voyager_is_named_not_omitted(monkeypatch):
    """Voyager is a hard dependency; validate_installation treats its absence as
    an error. It is detached from diagnosis, so this is a notice rather than
    degraded — but silence would break this module's own rule that a missing
    piece is named rather than left out."""
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    _fake_probes(monkeypatch, {"voyager": _absent("No module named 'voyager'")})

    report = probe_runtime(force=True)

    assert report["status"] == NOTICE, "retrieval is detached — it must not mark diagnosis degraded"
    assert any("Voyager is not importable" in i for i in report["issues"])
    assert "Voyager MISSING" in format_runtime_line(report)


def test_line_names_what_is_missing_rather_than_omitting_it(monkeypatch):
    """An absent entry reads as "not shown"; a named one reads as "not there"."""
    _block_imports(monkeypatch, {"torch", "torch_geometric"})

    line = format_runtime_line(probe_runtime(force=True))

    assert "torch MISSING" in line
    assert "PyG MISSING" in line


# ---------------------------------------------------------------------------
# The API surface
# ---------------------------------------------------------------------------
def test_runtime_endpoint_returns_the_report():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.api.main import app

    response = TestClient(app).get("/api/v1/system/runtime")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] in (OK, NOTICE, DEGRADED)
    assert "torch" in body and "pyg_native" in body


# ---------------------------------------------------------------------------
# The WebUI surfaces
# ---------------------------------------------------------------------------
def _status() -> dict:
    """A disease task model read from its checkpoint (a pipeline without its
    model is refused at its build, so none is ever reported)."""
    return {
        "initialized": True,
        "gnn_ready": True,
        "scoring_mode": "disease_task",
        "kg_nodes": 100,
        "kg_edges": 200,
        "served_identity": {"scoring_mode": "disease_task",
                            "checkpoint": {"state": "verified", "sha256": "a" * 64},
                            "graph": {"state": "verified", "kg_sha256": "b" * 64,
                                      "split_manifest_sha256": "c" * 64},
                            "shortest_paths": {"state": "absent"},
                            "dataset_record": {"state": "verified", "origin": "files"}},
        # The lifecycle's fields, which the status route always carries.
        "serving": "serving", "loading": False, "in_flight": 0, "holds_gpu_lock": False,
        "not_serving_reason": None,
    }


#: Nothing loaded, as the status route answers it (`PipelineStatusResponse`
#: and `AppState.not_serving_reason`).
_NOT_LOADED = {"initialized": False, "serving": "not_loaded", "loading": False, "in_flight": 0,
               "holds_gpu_lock": False,
               "not_serving_reason": "No model is loaded, so no diagnosis can be produced."}


def _card(status):
    from datetime import datetime

    from src.webui.components import diagnosis_card as card

    return card.advance(None, status, None, now=datetime(2026, 10, 20), operator=True,
                        d8_short=None, open_checkpoints=False, facts=lambda s, **k: {
                            "key": card.served_key(s), "operator": True, "workspaces": [],
                            "serving": None, "item": None, "item_problem": None,
                            "recorded": None, "trained": None})


def test_the_card_says_no_model_serves_for_as_long_as_it_is_true():
    """No model loaded: the Diagnosis card says so every time it is read (it
    is not a toast that is seen once), and not otherwise. There is no
    path-reasoning state to say (K7), and no model is served without its
    network (refused at its build), so the card has no such state either."""
    pytest.importorskip("gradio")
    from src.webui.components import diagnosis_card as card

    without = card.body_html(_card(_NOT_LOADED))
    served = card.body_html(_card(_status()))

    assert "Not loaded" in without and "path reasoning" not in without
    assert "Not loaded" not in served and "shep-tag-red" not in served


def test_reading_the_card_raises_no_toast(monkeypatch):
    """The card is read on load, on the timer and after each diagnosis; a
    warning toast there would repeat, and a toast that repeats is one people
    learn to dismiss unread."""
    pytest.importorskip("gradio")
    from src.webui.components import diagnosis_card as card

    warnings = []
    monkeypatch.setattr(card, "logger", card.logger)
    import gradio as gr

    monkeypatch.setattr(gr, "Warning", lambda msg, **kw: warnings.append(msg))
    card.body_html(_card(_status()))
    card.served_facts_html(_card(_status()))

    assert warnings == []


#: An exception's text as an unexpected failure can carry it: a server path and markup.
SECRET = "/home/secret/path/libvoyager.so: cannot open <img src=x onerror=alert(1)>"


def _runtime(monkeypatch, *, native=(), cuda=False, voyager=None, cuvs=None):
    """The real probe (`version_checker._build_report`) over a stack faked at its
    imports: the PyG native extensions `native` missing, a CUDA build with no device
    (`cuda`), Voyager failing to import with `voyager`'s text, cuVS installed with its
    neighbors failing with `cuvs`'s. Each failure is raised, as an import raises it."""
    from types import SimpleNamespace

    real = version_checker._probe_module

    def probe(name):
        failing = {"voyager": voyager, "cuvs.neighbors": cuvs}.get(name)
        if failing is not None:
            try:
                raise ImportError(failing)
            except ImportError as exc:
                version_checker._failures[name] = exc
                return {"available": False, "version": None, "error": str(exc)}
        if name == "cuvs" and cuvs is not None:
            return {"available": True, "version": "25.2", "error": None}
        if name in ("cuvs", "cupy"):
            return {"available": False, "version": None, "error": "not installed"}
        return real(name) if name != "voyager" else {"available": True, "version": "2",
                                                       "error": None}

    monkeypatch.setattr(version_checker, "_probe_module", probe)
    monkeypatch.setattr(version_checker, "_probe_torch", lambda: {
        "available": True, "version": "2.10.0", "error": None,
        "cuda_build": "13.0" if cuda else None, "cuda_available": False, "device_name": None})
    monkeypatch.setattr(version_checker, "check_pyg_native_extensions", lambda force=False: {
        name: SimpleNamespace(available=name not in native, version=None, error=None)
        for name in ("pyg_lib", "torch_scatter", "torch_sparse")})
    monkeypatch.setattr(version_checker, "_cached", None)


def _footer_lines(html):
    """The footer as a reader meets it: each line's words before its "Details ›", and
    what is under it."""
    lead, _sep, details = html.partition("<summary>Details ›</summary>")
    lines = [re.sub(r"<[^>]+>", "", line) for line in
             re.findall(r'<(?:p|div) class="shep-reason">(.*?)(?=<details|</p>|</div>)', lead)]
    return [" ".join(line.replace("\u00a0", " ").split()) for line in lines], details


@pytest.mark.parametrize("count", [0, 1, 2, 4])
def test_the_footer_keeps_what_limits_the_reader_and_summarises_the_rest(monkeypatch, count):
    """LR2e (LR-D2; the WebUI skill's §6): the footer joined every issue into one mark
    (app.py's `" ".join(issues)`, one ▲ over four issues, exception text and all). An
    issue that limits what the reader can do keeps its consequence line; the others merge
    into one summary that names their kinds (slower, unavailable), never a bare count;
    "Details ›" closes the last line, each issue's row and the versions under it."""
    pytest.importorskip("gradio")
    import torch_geometric  # noqa: F401  (the probe's PyG import is real)

    from src.webui import app as webui_app

    stack = [dict(), dict(cuda=True), dict(cuda=True, native=("pyg_lib",)),
             dict(cuda=True, native=("pyg_lib", "torch_scatter"), voyager="No module named 'voyager'",
                  cuvs="libcuvs.so: cannot open shared object file")][[0, 1, 2, 4].index(count)]
    _runtime(monkeypatch, **stack)
    report = probe_runtime(force=True)
    assert len(report["issues"]) == count == len(report["issue_parts"])
    html = webui_app._runtime_footer()
    lines, details = _footer_lines(html)
    assert html.count("<summary>Details ›</summary>") == 1 and "torch 2.10.0" in details
    assert "Warnings" not in html and not re.search(r"\b\d+ (?:warnings|issues)\b", html)
    if count == 0:
        assert lines == [webui_app.RUNTIME_OK] and "shep-st" not in html
        return
    # Each line leads with the shared mark of a condition to watch (`renderers.STATUS_MARKS`, the
    # one every status line draws), whatever its shape (LR-S2's test rule: no symbol pinned).
    from src.webui.components.renderers import STATUS_MARKS

    warn = STATUS_MARKS["warn"][0]
    cuda = "No CUDA device visible: GPU training is unavailable. Check the driver and CUDA libraries."
    assert lines[0] == f"{warn} {cuda}", lines
    assert "torch is built for CUDA 13.0." in details
    if count == 1:
        assert len(lines) == 1
        return
    assert len(lines) == 2, lines
    if count == 2:
        assert lines[1] == f"{warn} Also: slower PyG kernels.", lines
    else:
        assert lines[1] == (f"{warn} Also: slower PyG kernels, the CPU vector index and the GPU vector "
                            "backend unavailable."), lines
        for name in ("Slower PyG kernels", "The CPU vector index", "The GPU vector backend"):
            assert f">{name}</dt>" in details, name
        assert "pyg_lib, torch_scatter" in details


def test_no_exception_text_reaches_the_footer_and_each_is_logged(monkeypatch, caplog):
    """LR2e (O10; the WebUI skill's §9b): an exception's text, a server path and markup in
    it, reaches no part of the footer, its "Details ›" included, neither raw nor escaped;
    the footer says the consequence and where the error is, and the exception goes to the
    service log with its traceback. The same for the footer's own failure."""
    pytest.importorskip("gradio")
    import torch_geometric  # noqa: F401

    from src.webui import app as webui_app

    _runtime(monkeypatch, cuda=True, native=("pyg_lib",), voyager=SECRET, cuvs=f"{SECRET} (cuvs)")
    with caplog.at_level("WARNING"):
        html = webui_app._runtime_footer()
    for said in ("/home/secret/path", "<img", "&lt;img", "onerror", "libvoyager"):
        assert said not in html, said
    lines, details = _footer_lines(html)
    assert "Voyager is not importable" not in lines[-1]          # merged into the summary, named
    assert details.count("Error: written to the service log") == 2  # where each error is
    logged = [rec for rec in caplog.records if rec.exc_info and SECRET in str(rec.exc_info[1])]
    assert len(logged) == 2, [rec.getMessage() for rec in caplog.records]

    def exploding(*a, **k):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(webui_app, "probe_runtime", exploding)
    caplog.clear()
    with caplog.at_level("ERROR"):
        failed = webui_app._runtime_footer()  # must not raise
    for said in ("/home/secret/path", "<img", "&lt;img", "onerror"):
        assert said not in failed, said
    assert webui_app.RUNTIME_UNREAD in failed and "shep-st-error" in failed
    assert any(rec.exc_info and SECRET in str(rec.exc_info[1]) for rec in caplog.records)


def test_footer_is_red_when_a_capability_is_gone(monkeypatch):
    """A capability gone leads the line with the shared mark of an error, in
    its status token's class, never a raw hex colour; the versions after it,
    under its "Details ›"."""
    pytest.importorskip("gradio")
    from src.webui import app as webui_app

    issue = version_checker.Issue("torch", version_checker.UNAVAILABLE, True, "GNN scoring",
                                  "GNN scoring cannot run: torch is not importable.",
                                  details=(version_checker.IN_LOG,))
    monkeypatch.setattr(
        webui_app,
        "probe_runtime",
        lambda *a, **k: {"status": DEGRADED, "issues": [issue.said()],
                         "issue_parts": [issue._asdict()]},
    )
    monkeypatch.setattr(webui_app, "format_runtime_line", lambda r: "torch MISSING")

    footer = webui_app._runtime_footer()

    assert "shep-st-error" in footer and "✕" in footer
    assert footer.index("GNN scoring cannot run") < footer.index("Details ›") < footer.index(
        "torch MISSING")
    assert not re.search(r"#[0-9a-fA-F]{3,6}\b", footer), "no raw hex colour"


def test_footer_leads_with_the_consequence_and_keeps_versions_one_click_away(monkeypatch):
    """The skill's §6: an environment warning leads with what the operator
    loses ("No CUDA device visible: GPU training is unavailable"), marked as a
    condition to watch; the versions sit behind "Details ›"; a runtime with
    no issue reads quietly, with no mark."""
    pytest.importorskip("gradio")
    import torch

    from src.webui import app as webui_app

    monkeypatch.setattr(version_checker, "_probe_torch", lambda: {
        "available": True, "version": torch.__version__, "error": None,
        "cuda_build": "13.0", "cuda_available": False, "device_name": None})
    report = probe_runtime(force=True)
    (issue,) = [i for i in report["issues"] if "CUDA" in i]
    assert issue.startswith("No CUDA device visible: GPU training is unavailable.")
    # One fact a sentence, no semicolon (TEXT_BRIEF §1; the sweep's L7, SW-LK9).
    assert "; " not in issue and issue.endswith("Check the driver and CUDA libraries."), issue
    footer = webui_app._runtime_footer()
    assert "shep-st-warn" in footer and "▲" in footer
    lead, versions = footer.split("<summary>Details ›</summary>")
    assert "No CUDA device visible: GPU training is unavailable." in lead
    assert torch.__version__ not in lead and f"torch {torch.__version__}" in versions
    monkeypatch.setattr(webui_app, "probe_runtime",
                        lambda *a, **k: {"status": OK, "issues": []})
    quiet = webui_app._runtime_footer()
    assert webui_app.RUNTIME_OK in quiet and "shep-st" not in quiet


def test_footer_shows_markup_in_a_callers_words_as_literal_text(monkeypatch):
    """Every value the footer shows is escaped: markup in a report's words that come
    whole (a caller's own report, ``issues`` only) or in a version reads as literal text."""
    pytest.importorskip("gradio")
    from src.webui import app as webui_app

    hostile = "<img src=x onerror=alert(1)>"
    monkeypatch.setattr(webui_app, "probe_runtime",
                        lambda *a, **k: {"status": NOTICE, "issues": [f"Slower kernels: {hostile}"]})
    monkeypatch.setattr(webui_app, "format_runtime_line", lambda r: f"torch {hostile}")
    footer = webui_app._runtime_footer()
    assert hostile not in footer and footer.count("&lt;img src=x onerror=alert(1)&gt;") == 2
