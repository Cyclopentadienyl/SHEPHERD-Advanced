"""
Shared logging configuration: a job script's set-up, the rest reserved
======================================================================
The home for the project's *logging setup*: handler, format and level
policy applied once per process.

This is deliberately NOT about obtaining a logger. The live idiom for that is
stdlib ``logging.getLogger(__name__)``, used directly by the modules under
``src/``, and it is correct as it stands — this module would not replace it.

**A job script's set-up** (`job_logging`; the review of lane G, LR2G-TAIL-1,
2026-12-08). The scripts the job runner starts (`training_manager.JOB_TYPES`:
``train_model``, ``measure_scorer``, ``acquire_sources``,
``build_knowledge_graph``, ``export_package``, ``import_package``) write their
own lines, their ``logging`` records and any traceback to one pipe, which the
runner reads line by line (`TrainingManager._drain`); the runner's tail keeps
the job's own lines and says a traceback in one line (`OutputTail`; PLAN §6,
R-INT1-2; LR-S 三). A traceback the interpreter prints as the program dies
ends the output, but one a script logs with ``exc_info`` and goes on after
does not, and its exception's message may run on over more lines, so nothing
in the next line said whether it was still that message or the script's own
words again ("Not exported: …" after `package_transfer`'s warning about a
checkpoint torch cannot read): the tail dropped the refusal. `JobLogFormatter`
draws every line of a logged traceback after `TRACEBACK_MARK`, so where it
ends is the first line without the mark; each job script sets its logging up
with `job_logging`, with its own format as before.

What remains reserved: ``logging.basicConfig(...)`` still appears in
``src/api/main.py`` and the entry-point scripts no job runs (``build_index``,
``derive_task_fixture``, ``import_cohort``, ``probe_deployment``,
``record_evaluation``, ``setup_demo`` and the ``audit_*`` scripts), each with
its own format string and level; no module owns that policy yet.

Module: src/utils/logger.py
"""
from __future__ import annotations

import logging
from typing import IO, Optional

#: What every line of a traceback a job script logs starts with
#: (`JobLogFormatter`): no line a job script prints of its own starts so, so
#: the runner's tail (`training_manager.OutputTail`) knows the traceback ends
#: at the first line without it.
TRACEBACK_MARK = "| "


def marked(text: str) -> str:
    """`text` (a formatted traceback or stack) with `TRACEBACK_MARK` before
    each of its lines, its blank lines included."""
    return "\n".join(TRACEBACK_MARK + line for line in text.split("\n"))


class JobLogFormatter(logging.Formatter):
    """A ``logging`` formatter whose records' tracebacks and stacks are drawn
    after `TRACEBACK_MARK`, line by line; the record's own line is its format's,
    unchanged."""

    def formatException(self, ei) -> str:  # noqa: N802 - logging's own name
        return marked(super().formatException(ei))

    def formatStack(self, stack_info: str) -> str:  # noqa: N802 - logging's own name
        return marked(super().formatStack(stack_info))


def job_logging(fmt: str, *, level: int = logging.INFO, stream: Optional[IO[str]] = None) -> None:
    """**A job script's logging set-up**: one handler on `stream` (stderr when
    None) with `fmt` through `JobLogFormatter`, at `level`, as
    ``logging.basicConfig`` sets one up (nothing is done when the root logger
    already has a handler)."""
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JobLogFormatter(fmt))
    logging.basicConfig(level=level, handlers=[handler])


__all__ = ["TRACEBACK_MARK", "JobLogFormatter", "job_logging", "marked"]
