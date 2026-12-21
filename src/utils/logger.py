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

**A refusal a job says by its class, and logs once** (K01 part 2, fix round 2, P1-1;
BACKLOG 123, 2026-12-21): a read the system refused, which the job's own last words say by
N3's class and step (`src.config.system_refusals`), is logged with its exception for the
service log (``extra={SAID: True}``); its traceback is drawn after `SAID_MARK`, which the
runner's tail keeps out of the tail with no line of its own (`OutputTail`): the job says it,
so it is not "An unexpected error", and its text reaches the service log alone. A job record,
its status and a page then read the class words, never the runner's line for a traceback.
*Fix round 5 (the fifth probe's F5, 2026-12-21): the record's own line is drawn after the mark
too, since it names the refused file by its server path.*

What remains reserved: ``logging.basicConfig(...)`` still appears in
``src/api/main.py`` and the entry-point scripts no job runs (``build_index``,
``derive_task_fixture``, ``import_cohort``, ``probe_deployment``,
``record_evaluation``, ``setup_demo`` and the ``audit_*`` scripts), each with
its own format string and level; no module owns that policy yet.

Module: src/utils/logger.py
"""
from __future__ import annotations

import logging
from typing import IO

from src.config.system_refusals import SAID

#: What every line of a traceback a job script logs starts with
#: (`JobLogFormatter`): no line a job script prints of its own starts so, so
#: the runner's tail (`training_manager.OutputTail`) knows the traceback ends
#: at the first line without it.
TRACEBACK_MARK = "| "
#: **What every line of a traceback starts with when the record that logged it is a refusal the
#: job says itself, by its class** (``extra={SAID: True}``; K01 part 2, fix round 2, P1-1,
#: 2026-12-21): no line a job script prints of its own starts so either, and the runner's tail
#: keeps these lines out, saying nothing for them (`training_manager.OutputTail`); the service log
#: keeps them whole. **ASCII, as `TRACEBACK_MARK` is** (K01 part 2, fix round 3, the third probe's C;
#: BACKLOG 123, 2026-12-21): a job's standard error is written in its locale's encoding, so a mark
#: that encoding lacks reaches the runner as other text and the tail keeps the traceback. Until then it
#: was "¦ " (U+00A6), which an ASCII locale (``LC_ALL=C`` without Python's UTF-8 mode) and Windows'
#: cp950, cp936, cp932 and cp949 write as "\xa6 ": the job's record, status and the build form's "Not
#: built" line showed Python's traceback. A line drawn after `TRACEBACK_MARK` never starts with it,
#: nor it with that mark.
SAID_MARK = "|: "
# `SAID`, the record attribute that marks such a record (``logger.warning(..., exc_info=exc,
# extra={SAID: True})``), is `src.config.system_refusals.SAID`, imported above and exported from
# here as before (K01 part 2, fix round 4, 2026-12-21: moved below `src.config`'s folder checks,
# which log such refusals too and cannot import this module).


def marked(text: str, mark: str = TRACEBACK_MARK) -> str:
    """`text` (a formatted traceback or stack) with `mark` (`TRACEBACK_MARK`, or
    `SAID_MARK`) before each of its lines, its blank lines included."""
    return "\n".join(mark + line for line in text.split("\n"))


class JobLogFormatter(logging.Formatter):
    """A ``logging`` formatter whose records' tracebacks and stacks are drawn
    after `TRACEBACK_MARK`, line by line; the record's own line is its format's,
    unchanged. **A record marked `SAID` is drawn whole after `SAID_MARK`**, its
    line and its traceback (K01 part 2, fix round 5, the fifth probe's F5; BACKLOG
    123, 2026-12-21): such a record is the service log's, since the job says the
    refusal in its own words, and its line names the file or folder by its server
    path ("… WARNING - /…/hpo/<sha256>/hp.obo cannot be read (…)."), which every
    refused build's job record, status and tail held above those words. Until then
    only its traceback was marked."""

    def format(self, record: logging.LogRecord) -> str:
        if not getattr(record, SAID, False):
            return super().format(record)
        # The record's line as its format draws it, then its traceback, all after `SAID_MARK`
        # (never cached on the record, so another handler draws it its own way).
        exc_info, exc_text = record.exc_info, record.exc_text
        record.exc_info, record.exc_text = None, None
        try:
            line = super().format(record)
        finally:
            record.exc_info, record.exc_text = exc_info, exc_text
        if not exc_info:
            return marked(line, SAID_MARK)
        return marked(f"{line}\n{super().formatException(exc_info)}", SAID_MARK)

    def formatException(self, ei) -> str:  # noqa: N802 - logging's own name
        return marked(super().formatException(ei))

    def formatStack(self, stack_info: str) -> str:  # noqa: N802 - logging's own name
        return marked(super().formatStack(stack_info))


def job_logging(fmt: str, *, level: int = logging.INFO, stream: IO[str] | None = None) -> None:
    """**A job script's logging set-up**: one handler on `stream` (stderr when
    None) with `fmt` through `JobLogFormatter`, at `level`, as
    ``logging.basicConfig`` sets one up (nothing is done when the root logger
    already has a handler)."""
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JobLogFormatter(fmt))
    logging.basicConfig(level=level, handlers=[handler])


__all__ = ["SAID", "SAID_MARK", "TRACEBACK_MARK", "JobLogFormatter", "job_logging", "marked"]
