"""
The golden generator never rewrites a strict golden.
====================================================
`tests/fixtures/goldens/generate.py`'s `main` writes the goldens it is asked
for from the code under test. A strict golden (`goldens.STRICT`: the P0-1
records and keys, base validation, the supplied importer's `cohort.json`
bytes) never changes this round (`docs/working/research-comparison/README.md`
§4 invariant 1, §5 Stages 1 and 4), so when what the code computes differs
from one, or one is missing, `main` refuses: it names the file and its rule,
writes nothing at all and exits 1. A run after a product change therefore
cannot replace a strict golden and make its test pass. Other goldens are
written when they differ and left untouched when they do not.

The writers are stand-ins and the golden directory a temporary one, so these
tests run `main`'s own decision, not the goldens' computation; the last runs
the P0-4 writer itself, in a process of its own on another CPU kernel.

Module: tests/unit/test_golden_generator.py
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys

import pytest

from tests.fixtures.goldens import GOLDENS, STRICT, generate

#: A strict golden and one that is not.
STRICT_NAME = "p0_1_records.json"
OTHER_NAME = "p0_1_views.json"


@pytest.fixture()
def goldens(tmp_path, monkeypatch):
    """A golden directory holding a committed strict and other golden, and
    `main` writing into it from one stand-in writer whose outputs a test
    sets."""
    (tmp_path / STRICT_NAME).write_bytes(b"strict, committed\n")
    (tmp_path / OTHER_NAME).write_bytes(b"other, committed\n")
    outputs: dict[str, bytes] = {}
    monkeypatch.setattr(generate, "GOLDENS", tmp_path)
    monkeypatch.setattr(generate, "GOLDEN_WRITERS", {"p0_1": lambda scratch: dict(outputs)})
    return tmp_path, outputs


def test_the_declared_strict_goldens_are_committed_and_include_the_p0_1_records():
    """`STRICT` names committed goldens, the P0-1 records among them (README §4
    invariant 1), and says each one's rule."""
    assert STRICT_NAME in STRICT and OTHER_NAME not in STRICT
    for filename, rule in STRICT.items():
        assert (GOLDENS / filename).is_file(), filename
        assert rule.startswith("README §"), filename


def test_a_strict_golden_that_would_change_is_refused_and_nothing_is_written(goldens, capsys):
    """The default run (every golden): a strict golden whose computed bytes
    differ is refused, named with its rule, and no golden of the run is
    written, not even one that is not strict."""
    directory, outputs = goldens
    outputs.update({STRICT_NAME: b"strict, changed\n", OTHER_NAME: b"other, changed\n"})
    assert generate.main([]) == 1
    assert (directory / STRICT_NAME).read_bytes() == b"strict, committed\n"
    assert (directory / OTHER_NAME).read_bytes() == b"other, committed\n"
    err = capsys.readouterr().err
    assert f"refused: {STRICT_NAME} would change" in err
    assert STRICT[STRICT_NAME] in err
    assert "nothing was written" in err


def test_a_missing_strict_golden_is_refused_not_regenerated(goldens, capsys):
    """A strict golden that is not there is not written from today's code
    either: it is restored from the repository, not regenerated."""
    directory, outputs = goldens
    (directory / STRICT_NAME).unlink()
    outputs.update({STRICT_NAME: b"strict, changed\n"})
    assert generate.main(["p0_1"]) == 1
    assert not (directory / STRICT_NAME).exists()
    assert f"refused: {STRICT_NAME} is missing" in capsys.readouterr().err


def test_an_unchanged_strict_golden_lets_another_golden_be_written(goldens, capsys):
    """A named change to a golden that is not strict (a view addition) is
    written while the strict golden computed with it is unchanged, which is
    left as it is."""
    directory, outputs = goldens
    outputs.update({STRICT_NAME: b"strict, committed\n", OTHER_NAME: b"other, changed\n"})
    assert generate.main(["p0_1"]) == 0
    assert (directory / STRICT_NAME).read_bytes() == b"strict, committed\n"
    assert (directory / OTHER_NAME).read_bytes() == b"other, changed\n"
    out = capsys.readouterr().out
    assert f"unchanged {STRICT_NAME}" in out and f"wrote {OTHER_NAME}" in out


#: The P0-4 goldens (`generate._p0_4`), the two strict among them.
P0_4_NAMES = ("p0_4_registry.json", "p0_4_cohort_graph.json", "p0_4_cohort_genes.json")

#: `main` asked for P0-4 alone, over the golden directory named by its argument.
_P0_4_DRIVER = ("import sys; from pathlib import Path; from tests.fixtures.goldens import generate; "
                "generate.GOLDENS = Path(sys.argv[1]); sys.exit(generate.main(['p0_4']))")


def test_p0_4_on_another_cpu_kernel_is_unchanged_as_its_test_reads_it(tmp_path):
    """R12T-2 (the review of the fix of the Codex review of 88bbccd, DS-T1):
    torch draws the demo workspace's node features through a CPU kernel it
    picks per host, so the scalar kernel (an aarch64 host's, or this one's with
    ``ATEN_CPU_CAPABILITY=default``) writes other ``node_features.pt`` bytes,
    and other digests of every file holding its digest, than the x86 host that
    took the goldens. The P0-4 test reads them as the golden's CPU wrote them;
    the generator compared this host's bytes and refused, blaming a change of
    the code, while the test passed on the same host. Both now read P0-4 by
    one helper (`values.p0_4_values_as_the_goldens_cpu_wrote`): on that
    kernel, over a copy of the committed goldens, the generator writes nothing
    and finds each P0-4 golden unchanged."""
    pytest.importorskip("torch")
    goldens = tmp_path / "goldens"
    goldens.mkdir()
    for name in P0_4_NAMES:
        shutil.copyfile(GOLDENS / name, goldens / name)
    done = subprocess.run(
        [sys.executable, "-c", _P0_4_DRIVER, str(goldens)], cwd=GOLDENS.parents[2],
        env={**os.environ, "ATEN_CPU_CAPABILITY": "default"}, capture_output=True, text=True,
        timeout=600, check=False)
    assert done.returncode == 0, done.stderr[-1500:]
    for name in P0_4_NAMES:
        assert f"unchanged {name}" in done.stdout, done.stdout
        assert (goldens / name).read_bytes() == (GOLDENS / name).read_bytes(), name
