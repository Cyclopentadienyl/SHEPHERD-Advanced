"""
A training job's logs as the real MetricsLogger writes them (GB10, 2026-12-17)
==============================================================================
`LoggedRun` makes one training job the latest of a `TrainingManager` (its job,
run directory, configuration and Fine-tune start, as a start sets them under
the runner's lock) and drives the real `MetricsLogger` callbacks to write that
run's ``logs/progress.json`` and its metrics history: an epoch begun at a batch,
an epoch completed, the end that ``on_train_end`` writes after a finish, a stop
or a failure alike. No model, no process: what the status service reads is
what training writes. The runner's own record (the job's status, its error)
is set as its monitor sets it. `log_epochs` writes an ended run's logs for a
job the runner itself started (its process a stand-in).

The cases of the GB10 report (`BACKLOG` 117: the running epoch was one short)
use it in `tests/unit/test_training_api.py` (the service and the route) and
`tests/unit/test_training_page.py` (the pill, the Viewing caption, the bar and
the banner).

Module: tests/fixtures/logged_run.py
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.api.services.training_manager import (
    JOB_TYPES,
    FinetuneInputs,
    TrainingManager,
    _Child,
    _Finetune,
    _Job,
)
from src.training.callbacks import MetricsLogger, MetricsLoggerConfig
from src.utils.checkpoint_paths import run_log_dir

#: The report's cases, each ``(name, how the run was started, its first epoch
#: (0 for a new run, the parent's count for a continued one), the epoch in
#: progress counted from 1, the run's target, its batches per epoch, the
#: batches done in the epoch in progress)``.
TABLE = [
    ("first epoch of a new job", "new", 0, 1, 100, 112, 64),
    ("a later epoch of a new job", "new", 0, 2, 100, 112, 9),
    ("the disease child at 202 of 625", "child", 0, 3, 100, 625, 202),
    ("a branch at batch 0 of its third epoch", "branch", 0, 3, 4, 8, 0),
    ("a continued run's first epoch", "resume", 7, 8, 12, 8, 2),
    ("a continued run's next epoch", "resume", 7, 9, 12, 8, 2),
    ("an extended run at 42 of 45", "extend", 40, 42, 45, 8, 3),
    ("a one-epoch job at batch 0", "new", 0, 1, 1, 8, 0),
    ("the last epoch of three", "new", 0, 3, 3, 8, 1),
]


class LoggedRun:
    """One training job of `manager` in `run_dir`, its logs written by the
    real `MetricsLogger` (`on_train_begin` when made: the history's empty file
    and the "initializing" reading)."""

    def __init__(self, manager: TrainingManager, run_dir: Path, *, job_id: str, total: int,
                 batches: int, mode: str = "new", workspace: Path | None = None) -> None:
        self.manager, self.run_dir = manager, Path(run_dir)
        stage = "finetune" if mode in ("child", "extend") else "base"
        self.config: dict[str, Any] = {"learning_stage": stage, "num_epochs": total,
                                       "run_dir": str(self.run_dir)}
        self.job = _Job(JOB_TYPES["training"], job_id, datetime.now(), run_dir=self.run_dir)
        # The job's own request, as the runner records it with the job.
        self.job.config = self.config
        self.finetune: _Finetune | None = None
        if mode in ("resume", "extend"):
            self.config["resume_from"] = "parent.pt"
            if mode == "extend":
                # An extension names its extra epochs, not the run's count.
                del self.config["num_epochs"]
                self.config["extend_epochs"] = 5
        elif mode == "branch":
            self.config["branch_from"] = "parent.pt"
        elif mode == "child":
            self.config["task"] = "disease"
            self.job.child = _Child("disease", "running", job_id, str(self.run_dir))
            self.finetune = _Finetune(
                FinetuneInputs(str(workspace or self.run_dir.parent), "base.pt", ("disease",)),
                "a" * 64, "gatv2", [self.job.child])
        self.trainer = SimpleNamespace(state=SimpleNamespace(epoch=0), stage_end=lambda: total,
                                       train_dataloader=range(batches))
        self.logger = MetricsLogger(MetricsLoggerConfig(log_dir=str(run_log_dir(self.run_dir)),
                                                        log_to_console=False))
        self.take()
        self.logger.on_train_begin(self.trainer)

    @property
    def progress_file(self) -> Path:
        return run_log_dir(self.run_dir) / "progress.json"

    @property
    def history_file(self) -> Path:
        return Path(self.logger.log_file)

    def take(self) -> None:
        """Make this job the manager's latest, as a start does, under its lock."""
        with self.manager._lock:
            self.manager.run_dir = self.run_dir
            self.manager._config = self.config
            self.manager._last["training"] = self.job
            self.manager._finetune = self.finetune

    def begin(self, epoch: int, batch: int = 0) -> None:
        """Epoch `epoch` (0-based) begun, `batch` batches done (the reading of
        the last batch callback; a new epoch's own reading at 0)."""
        self.trainer.state.epoch = epoch
        self.logger.on_epoch_begin(self.trainer, epoch)
        if batch:
            self.logger.on_batch_end(self.trainer, batch - 1, {"batch_loss": 0.5})

    def validate(self) -> None:
        """The epoch's validation: logged in memory, saved with the epoch's end."""
        self.logger.on_validation_end(self.trainer, {"val_loss": 0.4})

    def finish(self) -> None:
        """The epoch in progress completed: it joins the history."""
        self.logger.on_epoch_end(self.trainer, self.trainer.state.epoch, {"train_loss": 0.5})

    def reach(self, start: int, ordinal: int, batch: int, batches: int) -> None:
        """Epochs `start` .. `ordinal - 2` (0-based) completed, then epoch
        `ordinal` (counted from 1) begun at `batch`."""
        for epoch in range(start, ordinal - 1):
            self.begin(epoch, batches)
            self.finish()
        self.begin(ordinal - 1, batch)

    def end(self, status: str, error: str | None = None) -> None:
        """The trainer's cleanup (``on_train_end``: "completed" whatever ended
        it), then the runner's record of how the job ended."""
        self.logger.on_train_end(self.trainer)
        with self.manager._lock:
            self.job.status = status
            self.job.stop_requested = status == "stopped"
            self.job.ended = datetime.now()
            self.job.exit_code = 0 if status == "completed" else 1
            self.job.error_message = error
            if self.job.child is not None:
                self.job.child.status = status


def log_epochs(run_dir: Path, *, total: int, batches: int, completed: int) -> None:
    """The logs of a run in `run_dir` that completed `completed` epochs of
    `total` and ended, as the real `MetricsLogger` writes them (a job the
    runner started, its process a stand-in)."""
    trainer = SimpleNamespace(state=SimpleNamespace(epoch=0), stage_end=lambda: total,
                              train_dataloader=range(batches))
    logger = MetricsLogger(MetricsLoggerConfig(log_dir=str(run_log_dir(Path(run_dir))),
                                               log_to_console=False))
    logger.on_train_begin(trainer)
    for epoch in range(completed):
        trainer.state.epoch = epoch
        logger.on_epoch_begin(trainer, epoch)
        logger.on_batch_end(trainer, batches - 1, {"batch_loss": 0.5})
        logger.on_epoch_end(trainer, epoch, {"train_loss": 0.5})
    logger.on_train_end(trainer)


def end_as(run: LoggedRun, how: str) -> None:
    """`run` (of 100 epochs, of 3 for "finished") ended `how`: "finished" and
    "stopped early" after completing three epochs, "stopped in epoch 3" and
    "failed in epoch 3" at batch 202 of 625 of its third, "stopped in epoch 1"
    and "failed in epoch 1" with none completed; its logs as training left
    them."""
    if how in ("finished", "stopped early"):
        run.reach(0, 3, 8, 8)
        run.finish()
        run.end("completed")
    elif how in ("stopped in epoch 3", "failed in epoch 3"):
        run.reach(0, 3, 202, 625)
        run.end("stopped" if how.startswith("stopped") else "failed",
                None if how.startswith("stopped") else "synthetic failure")
    elif how in ("stopped in epoch 1", "failed in epoch 1"):
        run.reach(0, 1, 5, 625)
        run.end("stopped" if how.startswith("stopped") else "failed",
                None if how.startswith("stopped") else "synthetic failure")
    else:
        raise ValueError(how)
