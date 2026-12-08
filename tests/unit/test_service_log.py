"""
The service log takes any text a record holds
=============================================
The service's one logging setup is `src/api/main.py`'s ``logging.basicConfig``:
one ``StreamHandler`` on the process's stderr, which the launcher points at
the launch log (`shep_launch.send_output_to_log`: the file on fds 1 and 2,
then the server is exec'd), systemd at the journal, a shell at the terminal
or its redirect. Python opens stderr with ``errors="backslashreplace"``
whatever it is (a terminal, a pipe or a file), so a record whose text holds a
lone surrogate is written with the surrogate as its escape (``\\udc80``),
never dropped with ``--- Logging error ---``. Such a record exists: since LR-S
三 a refused checkpoint read logs the loader's text (`checkpoint_paths`), and
torch names a legacy file's protocol value in it, which may be any string
(`test_checkpoint_paths`' lone-surrogate case). Checked 2026-12-08 (LR2b log,
the integration recheck's note on that case): nothing to fix, this pins it.

Module: tests/unit/test_service_log.py
"""
from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

#: The service's setup, then one refused read whose loader text holds a lone
#: surrogate, with stderr a file as the launcher makes it.
_SERVICE = """
import logging, sys
from pathlib import Path
import src.api.main  # noqa: F401 - the service's one logging setup
from src.utils.checkpoint_paths import read_run_checkpoints
root = Path(sys.argv[1])
rows = {e.path.name: e for e in read_run_checkpoints(root, within=root)}
print(rows["legacy.pt"].problem)
"""


def test_a_records_lone_surrogate_reaches_the_service_log_as_its_escape(tmp_path):
    """The refused read's whole text reaches the service log through the
    service's own handler, its lone surrogate escaped, and nothing is
    dropped; what the list says names the exception's kind only."""
    run = tmp_path / "runs" / "gatv2" / "20261001-000000_a_111111" / "checkpoints"
    run.mkdir(parents=True)
    (run / "legacy.pt").write_bytes(pickle.dumps(0x1950A86A20F9469CFC6C, protocol=2)
                                    + pickle.dumps("\udc80proto", protocol=2))
    log = tmp_path / "service.log"
    with open(log, "wb") as stderr:
        done = subprocess.run([sys.executable, "-c", _SERVICE, str(tmp_path)], cwd=REPO,
                              stdout=subprocess.PIPE, stderr=stderr, timeout=300)
    written = log.read_bytes().decode("utf-8")
    assert done.returncode == 0, written[-2000:]
    assert "--- Logging error ---" not in written and "UnicodeEncodeError" not in written
    refused = [line for line in written.splitlines() if "legacy.pt" in line]
    assert refused and any("\\udc80proto" in line for line in written.splitlines()), written[-2000:]
    assert done.stdout.decode().strip() == "the file cannot be read as a checkpoint; Ref: RuntimeError"
