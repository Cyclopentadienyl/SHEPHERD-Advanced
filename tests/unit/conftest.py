"""
Shared fixtures for the unit tests.

Module: tests/unit/conftest.py
"""
import signal

import pytest

# The service's app state put back after every unit test (shared with the
# integration modules that drive the service in process; S5-T1).
from tests.fixtures.app_state import _app_state_flags_are_per_test  # noqa: F401


@pytest.fixture(autouse=True)
def _sigint_handler_is_per_test():
    """**The process's SIGINT handler is put back after every test.** A data
    job's commit holds SIGINT from its last check on (`workspace_build.hold_cancel`:
    a build's publish, a package export's rename, an import's publishes), and after
    a publish it keeps the hold for the rest of the process, which is a job's child
    there. A build, export or import run in process with a progress therefore left
    its handler on the test process: every later test saw it, and the probe's check
    that a runner job's signals reach the test process as they reach a child
    (`test_probe_m5_acceptance`) failed in the full suite's order only (the
    integration's FS-2, 2026-12-02: `test_package_import`'s import with no test
    results was the first to leave it). Put back here for every test, not by each
    test that remembers to ask (the module's own fixture did that for some)."""
    before = signal.getsignal(signal.SIGINT)
    yield
    if before is not None and signal.getsignal(signal.SIGINT) is not before:
        signal.signal(signal.SIGINT, before)


#: **The fixtures' day**: the date of the fixed stamps the package and Models states write
#: (`tests/fixtures/package_states.py`, `tests/fixtures/models_states.py`:
#: "2026-12-02T07:44:00Z" and the like).
FIXTURE_DAY = "2026-12-02"


@pytest.fixture
def fixture_day(monkeypatch):
    """**The pages' today held on the fixtures' day** (`FIXTURE_DAY`), for every test that
    compares a drawn time with a fixture's fixed stamp: the one reader of the day
    (`renderers.utc_today`) answers it, so a job's time is drawn as on the day the fixture
    was written ("07:44 UTC", no " on 2026-12-02") and a job that ended that day is today's,
    whatever day the test runs (Codex's PK-T2, 2026-12-06: three tests passed only on
    2026-12-02). Returns the day."""
    from src.webui.components import renderers

    monkeypatch.setattr(renderers, "utc_today", lambda: FIXTURE_DAY)
    return FIXTURE_DAY
