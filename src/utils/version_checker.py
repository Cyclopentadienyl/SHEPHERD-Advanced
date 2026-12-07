"""
Runtime stack report — what is actually installed and usable.
=============================================================
Answers one question for the operator: *what is this process running on?*
Interpreter, platform, torch and its CUDA line, PyTorch Geometric, the PyG native
extensions, and the retrieval backends — with a severity so a caller can colour
the answer without re-deriving the rules.

Why it exists. A deployment can degrade in ways that produce no error and no
missing output: the GNN silently unavailable, native kernels silently replaced by
slower fallbacks, cuVS installed but unusable. Each is visible somewhere in a log,
and each has in practice been missed, because the signal was not proportionate to
the consequence. This turns those into one structured answer that the UI can show
continuously.

**This module must never raise.** It is the thing that reports "torch is broken",
so a broken torch has to come back as data, not as a traceback — otherwise it
disappears exactly when it is needed. Every probe is wrapped, and so is the
public entry point.

Each issue leads with its consequence ("No CUDA device visible: GPU training
is unavailable. …"), then the cause, so the one sentence a page shows first
says what the operator loses (the WebUI skill's §6). **Each issue comes in its
parts** (`Issue`, the report's ``issue_parts``; LR2b, LR2e): what it does to the
reader (`kind`, whether it `limits` what can be done here), its lead, the step
and the technical rows, from which the whole sentence the API keeps (``issues``)
is built, so the two never drift. **No exception's text is in an issue**: the
import or probe failure goes to the service log (`logger`, with its traceback),
and the issue says where it is (the WebUI skill's §9b). Nor is it in the per-module
``error`` fields, which an open API returns (``GET /api/v1/system/runtime``): each says
`NOT_IMPORTABLE`, and the import's own error goes to the service log (the review of LR2b,
R0-RV-SE-4: it named a shared library or a site-packages path).

Severity levels:
  ok        everything present
  notice    optional or performance-only: native extensions on fallback kernels,
            cuVS present without cupy, a CUDA build with no visible device
  degraded  a capability is gone: torch or torch_geometric will not import, so
            GNN scoring cannot run at all

Scope, stated so the module is not mistaken for more than it is. This reports
**what is installed**. It does not yet check installed versions against what the
project requires, which is the other half of what this file was reserved for, and
the seven sites that inspect versions their own way — among them
``src/utils/pyg_native_check.py``, ``src/retrieval/backends/voyager_backend.py``,
``scripts/validate_installation.py`` and ``scripts/validate_pyg_ext.py`` — are
untouched. Consolidating them is separate work.

Three layers of check, kept distinct because conflating them is how "installed"
gets mistaken for "works":
  - this module and the import probe of ``src/utils/pyg_native_check.py``
    (``check_pyg_native_extensions``) — import/presence only, cheap enough to
    run on every page load. That module's install identity (the SHA-256 of
    wheels and installed native libraries, and the source receipt; BACKLOG 70,
    71) reads and hashes files, so it runs at deploy time and once per run in
    the run environment collector (``src/utils/run_environment.py``), and
    nothing here calls it (tests/unit/test_pyg_install_identity.py);
  - ``scripts/validate_pyg_ext.py`` — functional: it executes each compiled
    kernel and verifies the numbers.
Nothing here claims native-kernel correctness; only that the modules import.

Module: src/utils/version_checker.py
"""
from __future__ import annotations

import importlib
import logging
import platform
import sys
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from src.utils.pyg_native_check import check_pyg_native_extensions

# Retrieval-side packages, mapped to what the *backend* actually imports rather
# than to the package name. CuVSIndex construction needs
# ``from cuvs.neighbors import ivf_flat, ivf_pq`` plus cupy
# (``src/retrieval/backends/cuvs_backend.py:126-127``); a top-level ``import
# cuvs`` succeeding proves neither. Probing the shallower thing and reporting the
# deeper capability is the exact defect this reporter exists to expose.
_RETRIEVAL_PROBES = {
    "voyager": "voyager",
    "cuvs": "cuvs.neighbors",
    "cupy": "cupy",
}

OK = "ok"
NOTICE = "notice"
DEGRADED = "degraded"

_cached: Optional[Dict[str, Any]] = None

logger = logging.getLogger(__name__)

#: **What an issue does to the reader** (`Issue.kind`; the footer's summary names it, the
#: WebUI skill's §6: slower, unavailable, never a bare count).
UNAVAILABLE = "unavailable"
SLOWER = "slower"
UNKNOWN_STATE = "unknown"
#: Where an issue's error is (a Details row): never its text, which only the log keeps.
IN_LOG = "Error: written to the service log"
#: A module's ``error`` field in the report when it does not import: never the import's own
#: text (a library or a site-packages path), which goes to the service log.
NOT_IMPORTABLE = "not importable (the import error is written to the service log)"

#: The failures this probe caught, by import target, for the log (`_logged`): never in the
#: report, which an open API returns.
_failures: Dict[str, BaseException] = {}


class Issue(NamedTuple):
    """**One runtime issue in the message shape's parts** (the WebUI skill's §2 and §6;
    LR2b, LR2e).

    - `key`: what it is about (``torch``, ``torch_geometric``, ``pyg_native``, ``cuda``,
      ``voyager``, ``cuvs``, ``cupy``, ``probe``);
    - `kind`: what it does to the reader (`UNAVAILABLE`, `SLOWER`, `UNKNOWN_STATE`);
    - `limits`: it limits what a reader can do in this dashboard (GNN scoring, GPU
      training, the runtime unknown), so the footer keeps its consequence line; the
      others merge into one summary naming their kinds;
    - `name`: what it is about as that summary names it ("slower PyG kernels");
    - `lead`: the consequence first, then the cause, one sentence;
    - `cause`: a further sentence of fact ("" for none);
    - `step`: what the operator can do ("" for none);
    - `details`: term rows (``"Term: text"``), technical, never an exception's text.
    """

    key: str
    kind: str
    limits: bool
    name: str
    lead: str
    cause: str = ""
    step: str = ""
    details: Tuple[str, ...] = ()

    def said(self) -> str:
        """The whole sentence the API keeps (``issues``): lead, cause, step."""
        return " ".join(part for part in (self.lead, self.cause, self.step) if part)


def _logged(issue: Issue, target: str) -> Issue:
    """`issue`, its failure written to the service log with its traceback (the exception
    this probe caught importing `target`), never into the issue's words."""
    logger.warning("Runtime issue: %s", issue.lead, exc_info=_failures.get(target))
    return issue


def _probe_module(name: str) -> Dict[str, Any]:
    """Import a module and report the outcome. A broken build can raise things
    other than ImportError, so this catches broadly — any failure means the
    module is not usable, which is what the caller needs to know."""
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 — any failure means "not usable"
        # Its text to the service log, never into the report (an open API returns it).
        _failures[name] = exc
        logger.info("%s is not importable: %s", name, exc)
        return {"available": False, "version": None, "error": NOT_IMPORTABLE}
    return {
        "available": True,
        "version": getattr(module, "__version__", None),
        "error": None,
    }


def _probe_torch() -> Dict[str, Any]:
    """torch, its CUDA build, and whether a device is actually visible.

    A CUDA-built torch that reports no device is worth surfacing: it usually
    means a driver or library problem rather than a deliberate CPU deployment.
    """
    info = _probe_module("torch")
    info.update({"cuda_build": None, "cuda_available": None, "device_name": None})
    if not info["available"]:
        return info
    try:
        import torch

        info["cuda_build"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["device_name"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001 — reporting must survive a broken CUDA stack
        # The exception to the service log, never into the report's words (LR2e).
        logger.warning("torch imported but its CUDA probe failed", exc_info=True)
        info["error"] = "torch imported but its CUDA probe failed. The error is in the service log."
    return info


def probe_runtime(force: bool = False) -> Dict[str, Any]:
    """Structured report of the runtime stack. Never raises.

    Cached after the first call — repeated UI polls should cost nothing.
    ``force=True`` re-probes, e.g. after a deliberate reinstall.
    """
    global _cached
    if _cached is not None and not force:
        return _cached

    try:
        report = _build_report(force=force)
    except Exception:  # noqa: BLE001 — a reporter that dies reports nothing
        # The probe's own failure: its exception to the service log, the report says the
        # consequence and where the error is, never its text (LR2e; the WebUI skill's §9b).
        logger.exception("The runtime probe failed")
        issue = Issue("probe", UNKNOWN_STATE, True, "the runtime state",
                      "Runtime state unknown: the runtime probe failed.", details=(IN_LOG,))
        report = {
            "status": DEGRADED,
            "issues": [issue.said()],
            "issue_parts": [_as_data(issue)],
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
            "torch": {"available": False, "version": None,
                      "error": "the runtime probe failed (the error is in the service log)"},
            "torch_geometric": {"available": False, "version": None, "error": None},
            "pyg_native": {},
            "retrieval": {},
        }
    _cached = report
    return report


def _build_report(force: bool = False) -> Dict[str, Any]:
    torch_info = _probe_torch()
    pyg_info = _probe_module("torch_geometric")

    statuses = check_pyg_native_extensions(force=force)
    native = {
        name: {
            "available": status.available,
            "version": status.version,
            "error": None if status.available else NOT_IMPORTABLE,
        }
        for name, status in statuses.items()
    }
    for name, status in statuses.items():
        if not status.available:
            logger.info("PyG native extension %s is not importable: %s", name, status.error)
    retrieval = {key: _probe_module(target) for key, target in _RETRIEVAL_PROBES.items()}
    # Separately: is cuVS installed at all? Distinguishes "not installed"
    # (optional, silent) from "installed but its neighbors module is broken"
    # (worth saying, because the operator believes they have a GPU backend).
    cuvs_package = _probe_module("cuvs")

    issues: List[Issue] = []
    status = OK

    if not torch_info["available"]:
        status = DEGRADED
        issues.append(_logged(Issue(
            "torch", UNAVAILABLE, True, "GNN scoring",
            "GNN scoring cannot run: torch is not importable.", details=(IN_LOG,)), "torch"))
    elif not pyg_info["available"]:
        status = DEGRADED
        issues.append(_logged(Issue(
            "torch_geometric", UNAVAILABLE, True, "GNN scoring",
            "GNN scoring cannot run: torch_geometric is not importable.", details=(IN_LOG,)),
            "torch_geometric"))
    else:
        missing = [n for n, s in native.items() if not s["available"]]
        if missing:
            status = NOTICE
            issues.append(Issue(
                "pyg_native", SLOWER, False, "slower PyG kernels",
                "Slower kernels: the PyG native extensions " + ", ".join(missing) + " are "
                "missing, so the affected kernels fall back to slower implementations.",
                details=(f"Missing: {', '.join(missing)}",)))
        if torch_info["cuda_build"] and not torch_info["cuda_available"]:
            status = NOTICE
            issues.append(Issue(
                "cuda", UNAVAILABLE, True, "GPU training",
                "No CUDA device visible: GPU training is unavailable.",
                f"torch is built for CUDA {torch_info['cuda_build']}.",
                "Check the driver and CUDA libraries."))

    # Retrieval backends do not depend on torch, and the subsystem is detached
    # from diagnosis — so these never make the runtime DEGRADED, but they must
    # still be said. They are checked outside the torch branch above because a
    # broken torch tells you nothing about whether Voyager imports.
    def _note(issue: Issue) -> None:
        nonlocal status
        if status == OK:
            status = NOTICE
        issues.append(issue)

    # The retrieval backends limit nothing a reader does in the dashboard (detached from
    # diagnosis): they merge into the footer's summary, each still named.
    if not retrieval["voyager"]["available"]:
        # A hard project dependency: validate_installation treats its absence as
        # an error. Detached from diagnosis, so a notice rather than degraded —
        # but never silence, which is what omitting it from the line amounted to.
        _note(_logged(Issue(
            "voyager", UNAVAILABLE, False, "the CPU vector index",
            "The CPU vector-index backend is unavailable: Voyager is not importable.",
            details=(IN_LOG,)), "voyager"))
    if cuvs_package["available"] and not retrieval["cuvs"]["available"]:
        _note(_logged(Issue(
            "cuvs", UNAVAILABLE, False, "the GPU vector backend",
            "The GPU vector backend cannot be constructed: cuVS is installed but "
            "cuvs.neighbors is not importable.", details=(IN_LOG,)), "cuvs.neighbors"))
    elif retrieval["cuvs"]["available"] and not retrieval["cupy"]["available"]:
        _note(Issue(
            "cupy", UNAVAILABLE, False, "the GPU vector backend",
            "The GPU vector backend cannot be constructed: cuVS is installed but cupy is "
            "missing.", "Voyager on the CPU is unaffected."))

    return {
        "status": status,
        "issues": [issue.said() for issue in issues],
        "issue_parts": [_as_data(issue) for issue in issues],
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "torch": torch_info,
        "torch_geometric": pyg_info,
        "pyg_native": native,
        "retrieval": retrieval,
    }


def _as_data(issue: Issue) -> Dict[str, Any]:
    """An issue as the report's JSON-ready data (``issue_parts``)."""
    return {**issue._asdict(), "details": list(issue.details)}


def issue_of(data: Any) -> Issue:
    """An ``issue_parts`` entry as an `Issue` again (the footer's reader); a report that
    holds only the whole sentences (``issues``, a caller's own report) gives each as an
    issue that limits, so nothing is merged away unread."""
    if isinstance(data, Issue):
        return data
    if isinstance(data, dict):
        known = {key: data[key] for key in Issue._fields if key in data}
        known["details"] = tuple(str(row) for row in known.get("details") or ())
        try:
            return Issue(**known)
        except TypeError:
            pass
    return Issue("", UNAVAILABLE, True, "", str(data))


def format_runtime_line(report: Optional[Dict[str, Any]] = None) -> str:
    """One-line summary for a status bar, e.g.

        torch 2.10.0+cu130 · CUDA 13.0 · PyG 2.8.0 · pyg_lib 0.6.0 · Voyager

    Missing pieces are named rather than omitted — an absent entry reads as
    "not shown", a named one reads as "not there", and only the second is true.
    """
    report = report or probe_runtime()
    parts: List[str] = []

    torch_info = report.get("torch", {})
    if torch_info.get("available"):
        parts.append(f"torch {torch_info.get('version') or '?'}")
        if torch_info.get("cuda_available"):
            parts.append(f"CUDA {torch_info.get('cuda_build') or '?'}")
        elif torch_info.get("cuda_build"):
            parts.append(f"CUDA {torch_info['cuda_build']} (no device)")
        else:
            parts.append("CPU")
    else:
        parts.append("torch MISSING")

    pyg = report.get("torch_geometric", {})
    parts.append(f"PyG {pyg.get('version') or '?'}" if pyg.get("available") else "PyG MISSING")

    native = report.get("pyg_native", {})
    missing = [n for n, s in native.items() if not s.get("available")]
    if native and not missing:
        parts.append("native ext OK")
    elif missing:
        parts.append("native ext missing: " + ", ".join(missing))

    retrieval = report.get("retrieval", {})
    if retrieval.get("voyager", {}).get("available"):
        parts.append("Voyager")
    elif "voyager" in retrieval:
        parts.append("Voyager MISSING")
    if retrieval.get("cuvs", {}).get("available"):
        parts.append("cuVS" if retrieval.get("cupy", {}).get("available") else "cuVS (no cupy)")

    return " · ".join(parts)


__all__ = ["probe_runtime", "format_runtime_line", "issue_of", "Issue", "OK", "NOTICE",
           "DEGRADED", "UNAVAILABLE", "SLOWER", "UNKNOWN_STATE", "IN_LOG", "NOT_IMPORTABLE"]
