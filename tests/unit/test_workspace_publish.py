"""A workspace is published whole under a name nothing holds, or not at all.

The Datasets round (T04; `docs/working/datasets-pipeline/INTERFACE_SPEC.md`
§2.8, §5.4). The build writes into a hidden staging directory beside its
target and publishes it with one rename that never replaces anything
(`src.utils.file_modes.publish_directory`); every producer goes through it
(`src.kg.workspace_build.write_and_publish`). These are the tests of that
guarantee, through the real build entry and real processes:

- two processes publishing one name: exactly one wins, nothing is replaced;
- an existing workspace, one with checkpoints, an empty directory or a file
  at the name: refused before anything is read, and left as it was (at
  `f5f7f28` the build rebuilt a checkpoint-free workspace in place and wrote
  into an empty directory);
- a failure, a full disk and a SIGINT in the middle of the build: nothing
  under the name, no staging left (at `f5f7f28` a half workspace stayed under
  the final name);
- an annotation file replaced right after the parser read it: the record
  holds the digest of the bytes parsed (at `f5f7f28` it recorded the
  replacement);
- the same files still build the same graph (the digests recorded at
  `f5f7f28`, pinned; the node features by the f5f7f28 rule, drawn in the
  same process);
- the probe's phase F into a re-used work directory: its `real_workspace` is
  refused by name, not rebuilt in place.

Module: tests/unit/test_workspace_publish.py
"""
from __future__ import annotations

import errno
import functools
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("pronto")

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
FIXTURE = REPO / "tests" / "fixtures" / "sources"
SCRIPT = REPO / "scripts" / "build_knowledge_graph.py"
#: The fixture's budget (tests/fixtures/sources/README.md).
BUDGET = dict(generate_samples=True, num_train=200, num_val=50, val_disease_fraction=0.2,
              sample_seed=42, feature_dim=64)
GRAPH_FILES = ("kg.json", "node_features.pt", "edge_indices.pt", "num_nodes.json")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _tree(root: Path) -> dict:
    """Every entry under `root`: a file by size, digest and mtime, a
    directory by presence; {} when `root` is not there."""
    root = Path(root)
    if not os.path.lexists(root):
        return {}
    if root.is_file() or root.is_symlink():
        return {".": (root.lstat().st_size, root.lstat().st_mtime_ns)}
    out = {}
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        out[rel] = ((path.stat().st_size, _sha(path), path.stat().st_mtime_ns)
                    if path.is_file() else "<dir>")
    return out


def _sources(tmp_path: Path) -> dict:
    """The fixture's four files: the annotations copied into an external
    directory of this test's own (the CLI's fixed names), the ontologies by
    path, as an operator names them."""
    external = tmp_path / "external"
    external.mkdir(parents=True, exist_ok=True)
    for name in ("phenotype.hpoa", "genes_to_phenotype.txt"):
        shutil.copyfile(FIXTURE / name, external / name)
    return dict(external_dir=external, mondo_path=FIXTURE / "mondo.obo",
                hpo_path=FIXTURE / "hp.obo")


def _build(target: Path, sources: dict, **overrides) -> None:
    from scripts.build_knowledge_graph import build_knowledge_graph

    build_knowledge_graph(workspace=target, **{**sources, **BUDGET, **overrides})


def _no_staging(parent: Path) -> list:
    return sorted(p.name for p in Path(parent).iterdir() if p.name.startswith(".build-"))


# ---------------------------------------------------------------------------
# publish_directory: the kernel's no-replace rename, and its fallback
# ---------------------------------------------------------------------------
@pytest.fixture(params=["renameat2", "fallback"])
def publish_path(request, monkeypatch):
    """Both ways `publish_directory` places a directory: the kernel's
    no-replace rename, and the claim-then-rename fallback used where that is
    missing (a filesystem without the flag)."""
    from src.utils import file_modes

    if request.param == "fallback":
        monkeypatch.setattr(file_modes, "_renameat2", lambda: None)
    elif file_modes._renameat2() is None:
        pytest.skip("no renameat2 here")
    return request.param


def _staged(parent: Path, marker: str) -> Path:
    staged = parent / f".staged-{marker}"
    (staged / "inner").mkdir(parents=True)
    (staged / "marker.txt").write_text(marker)
    (staged / "inner" / "data.bin").write_bytes(os.urandom(64))
    return staged


@pytest.mark.parametrize("squatter", ["empty directory", "full directory", "file",
                                      "dangling link"])
def test_nothing_at_the_name_is_ever_replaced(tmp_path, publish_path, squatter):
    """`os.rename` silently replaces an empty directory: a staged workspace
    renamed onto a name an empty directory held took it over. Whatever is at
    the name, nothing is replaced, the staged directory is left for its
    owner, and the refusal names the target."""
    from src.utils.file_modes import publish_directory

    target = tmp_path / "ws"
    if squatter == "empty directory":
        target.mkdir()
    elif squatter == "full directory":
        target.mkdir()
        (target / "kg.json").write_text("someone else's")
    elif squatter == "file":
        target.write_text("a file")
    else:
        target.symlink_to(tmp_path / "nowhere")
    before = _tree(target)
    staged = _staged(tmp_path, "mine")
    staged_before = _tree(staged)

    with pytest.raises(FileExistsError) as refused:
        publish_directory(staged, target)

    assert refused.value.errno == errno.EEXIST and refused.value.filename == str(target)
    assert _tree(target) == before, "the name's holder was changed"
    assert os.path.lexists(target)
    assert _tree(staged) == staged_before, "the staged directory was touched"


def test_a_free_name_gets_the_whole_directory(tmp_path, publish_path):
    from src.utils.file_modes import publish_directory

    staged = _staged(tmp_path, "mine")
    expected = _tree(staged)
    publish_directory(staged, tmp_path / "ws")

    assert _tree(tmp_path / "ws") == expected and not staged.exists()


_PUBLISHER = textwrap.dedent('''
    import os, sys, time
    from pathlib import Path
    sys.path.insert(0, sys.argv[1])
    from src.utils import file_modes
    if sys.argv[5] == "fallback":
        file_modes._renameat2 = lambda: None
    staged, target, go = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    while not go.exists():
        time.sleep(0.001)
    try:
        file_modes.publish_directory(staged, target)
    except FileExistsError:
        print("refused")
    else:
        print("published")
''')


@pytest.mark.parametrize("way", ["renameat2", "fallback"])
def test_of_concurrent_publishers_to_one_name_exactly_one_wins(tmp_path, way):
    """**Real processes**, each with a staged directory of its own, released
    together onto one name: exactly one publishes, every other is refused,
    and the name holds the winner's directory whole (A13)."""
    from src.utils import file_modes

    if way == "renameat2" and file_modes._renameat2() is None:
        pytest.skip("no renameat2 here")
    go = tmp_path / "go"
    target = tmp_path / "ws"
    staged = {n: _staged(tmp_path, f"p{n}") for n in range(8)}
    expected = {n: _tree(path) for n, path in staged.items()}
    procs = {n: subprocess.Popen([sys.executable, "-c", _PUBLISHER, str(REPO), str(path),
                                  str(target), str(go), way],
                                 stdout=subprocess.PIPE, text=True)
             for n, path in staged.items()}
    time.sleep(1.0)
    go.touch()
    said = {n: proc.communicate(timeout=60)[0].strip() for n, proc in procs.items()}

    winners = [n for n, word in said.items() if word == "published"]
    assert len(winners) == 1, said
    assert sorted(said.values()) == ["published"] + ["refused"] * 7
    (winner,) = winners
    assert (target / "marker.txt").read_text() == f"p{winner}"
    assert _tree(target) == expected[winner], "the name holds a mixture"
    for n, path in staged.items():
        if n != winner:
            assert _tree(path) == expected[n], "a refused publisher's directory was touched"


# ---------------------------------------------------------------------------
# Through the build entry
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("squatter", ["a workspace", "a workspace with checkpoints",
                                      "an empty directory"])
def test_an_existing_name_is_refused_before_anything_is_read(tmp_path, monkeypatch,
                                                              squatter):
    """A13. At `f5f7f28` a checkpoint-free workspace was rebuilt in place (its
    files rewritten under whatever read them), an empty directory was written
    into, and only a workspace holding checkpoints was refused, by the
    generator's check. Each is now refused by the build before any source is
    read, and left byte for byte as it was."""
    from src.ontology.loader import OntologyLoader

    sources = _sources(tmp_path)
    target = tmp_path / "ws"
    if squatter == "an empty directory":
        target.mkdir()
    else:
        _build(target, sources)
        if squatter == "a workspace with checkpoints":
            (target / "runs" / "gatv2" / "r1" / "checkpoints").mkdir(parents=True)
            (target / "runs" / "gatv2" / "r1" / "checkpoints" / "last.pt").write_bytes(b"x")
    before = _tree(target)

    def read(*args, **kwargs):
        raise AssertionError("a source was read for a build whose name is taken")

    monkeypatch.setattr(OntologyLoader, "load", read)
    with pytest.raises(SystemExit) as refused:
        _build(target, sources)

    assert refused.value.__cause__.reason == "name_taken"
    assert "already there, and a build never replaces anything" in str(refused.value)
    assert _tree(target) == before
    assert _no_staging(tmp_path) == []


@pytest.mark.parametrize("failure", ["an OSError", "a full disk"])
def test_a_failure_in_the_tensor_write_leaves_nothing_under_the_name(tmp_path, monkeypatch,
                                                                    failure):
    """A13. The tensors are written after `kg.json`; a failure there used to
    leave a half workspace under the final name, a directory that lists as a
    workspace and is not one. Now the staging is removed and the name stays
    free; a full disk is refused in its own words."""
    import src.kg.graph as graph

    sources = _sources(tmp_path)
    target = tmp_path / "ws"

    def failing(data, directory, *args, **kwargs):
        (Path(directory) / "node_features.pt").write_bytes(b"half a tensor")
        code = errno.ENOSPC if failure == "a full disk" else errno.EIO
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(graph, "write_graph_data", failing)
    with pytest.raises((SystemExit, OSError)) as caught:
        _build(target, sources)

    assert not os.path.lexists(target), "a half workspace was left under the name"
    assert _no_staging(tmp_path) == []
    if failure == "a full disk":
        assert isinstance(caught.value, SystemExit)
        assert caught.value.__cause__.reason == "no_space"
        assert "filled while the build wrote its files" in str(caught.value)
    else:
        assert isinstance(caught.value, OSError) and caught.value.errno == errno.EIO


_PAUSED_BUILD = textwrap.dedent('''
    import runpy, sys, time
    from pathlib import Path
    sys.path.insert(0, sys.argv[1])
    import src.kg.graph as graph
    real, ready = graph.write_graph_data, Path(sys.argv[2])
    def paused(*args, **kwargs):
        ready.touch()
        time.sleep(120)
        return real(*args, **kwargs)
    graph.write_graph_data = paused
    sys.argv = [sys.argv[3], *sys.argv[4:]]
    runpy.run_path(sys.argv[0], run_name="__main__")
''')


def _cli_args(target: Path, sources: dict) -> list:
    return ["--workspace", str(target), "--external-dir", str(sources["external_dir"]),
            "--mondo-path", str(sources["mondo_path"]), "--hpo-path", str(sources["hpo_path"]),
            "--generate-samples", "--num-train", "200", "--num-val", "50",
            "--val-disease-fraction", "0.2", "--feature-dim", "64"]


def test_a_sigint_in_the_middle_of_the_build_leaves_nothing(tmp_path):
    """A13, a real process: the build CLI interrupted (SIGINT, as a cancel or
    Ctrl-C sends it) after `kg.json` is written and while the tensors are.
    It exits 130, nothing is under the name and no staging is left. At
    `f5f7f28` the interrupt left `kg.json` under the final name."""
    sources = _sources(tmp_path)
    target = tmp_path / "ws"
    ready = tmp_path / "ready"
    proc = subprocess.Popen([sys.executable, "-c", _PAUSED_BUILD, str(REPO), str(ready),
                             str(SCRIPT), *_cli_args(target, sources)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 120
        while not ready.exists():
            assert proc.poll() is None, proc.communicate()
            assert time.monotonic() < deadline, "the build never reached its tensor write"
            time.sleep(0.05)
        os.kill(proc.pid, signal.SIGINT)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert proc.returncode == 130, (proc.returncode, err[-2000:])
    assert not os.path.lexists(target), "a half workspace was left under the name"
    assert _no_staging(tmp_path) == []
    assert "Cancelled: nothing was published" in err


#: The build CLI run by hand, with a SIGINT sent at one point after its
#: publish's rename: right after the rename (`publish_directory`'s fsync of the
#: parent) or while the summary is printed (`training_step_lines`); to the
#: process, as Ctrl-C does, or to a thread started before the build (a signal
#: mask held in the main thread alone does not hold it there).
_INTERRUPTED_AFTER_PUBLISH = textwrap.dedent('''
    import os, runpy, signal, sys, threading, time
    sys.path.insert(0, sys.argv[1])
    where, how = sys.argv[2], sys.argv[3]
    helper = threading.Thread(target=threading.Event().wait, daemon=True)
    helper.start()
    def interrupt():
        if how == "thread":
            signal.pthread_kill(helper.ident, signal.SIGINT)
        else:
            os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.5)
    if where == "rename":
        from src.utils import file_modes
        real = file_modes._sync_directory
        def synced(directory):
            real(directory)
            interrupt()
        file_modes._sync_directory = synced
    else:
        import src.utils.gpu_lock as gpu_lock
        real = gpu_lock.training_step_lines
        def lines(*args, **kwargs):
            interrupt()
            return real(*args, **kwargs)
        gpu_lock.training_step_lines = lines
    sys.argv = [sys.argv[4], *sys.argv[5:]]
    runpy.run_path(sys.argv[0], run_name="__main__")
''')


@pytest.mark.parametrize("where, how", [("rename", "process"), ("rename", "thread"),
                                        ("summary", "process")])
def test_a_sigint_after_the_publish_is_not_called_a_cancel(tmp_path, where, how):
    """Review of wt/build (BUILD-R5, 2026-11-29): a CLI run by hand that took
    a Ctrl-C after its publish's rename (the parent's fsync, the stage, the
    summary) said "Cancelled: nothing was published" and exited 130, while
    the workspace stood published under its name. The publish is the commit
    point for every CLI build, by hand as for a job: a SIGINT from the last
    check before it on is held, so the build ends as published (exit 0,
    its summary printed) and is never called cancelled."""
    sources = _sources(tmp_path)
    target = tmp_path / "root" / "ws"
    proc = subprocess.run([sys.executable, "-c", _INTERRUPTED_AFTER_PUBLISH, str(REPO), where,
                           how, str(SCRIPT), *_cli_args(target, sources)],
                          capture_output=True, text=True, timeout=300)

    assert "nothing was published" not in proc.stderr, proc.stderr[-2000:]
    assert proc.returncode == 0, (proc.returncode, proc.stderr[-2000:])
    assert "Knowledge Graph Construction Complete" in proc.stdout
    from src.evaluation.workspace_check import verify_workspace

    verify_workspace(target)
    assert _no_staging(target.parent) == []


def test_an_annotation_file_replaced_after_its_parse_is_not_what_is_recorded(tmp_path,
                                                                          monkeypatch):
    """A12, through the real build entry. Each annotation file is replaced by
    other valid bytes right after the parser has read and parsed it, before
    the record is written. The record holds the digest of the bytes the
    graph was built from. At `f5f7f28` the build hashed the path afterwards
    (`file_sha256`), so it recorded the replacement."""
    import json

    from src.data_sources.hpo_annotations import HPOAnnotationParser
    from src.kg.provenance import PROVENANCE_FILENAME

    sources = _sources(tmp_path)
    external = sources["external_dir"]
    parsed = {name: _sha(external / name) for name in ("phenotype.hpoa",
                                                       "genes_to_phenotype.txt")}
    real_hpoa = HPOAnnotationParser.parse_phenotype_hpoa
    real_g2p = HPOAnnotationParser.parse_genes_to_phenotype

    def replaced_after(real, name):
        def parse(self, path, *args, **kwargs):
            result = real(self, path, *args, **kwargs)
            Path(path).write_bytes(Path(path).read_bytes() + b"# replaced after the read\n")
            return result
        return parse

    monkeypatch.setattr(HPOAnnotationParser, "parse_phenotype_hpoa",
                        replaced_after(real_hpoa, "phenotype.hpoa"))
    monkeypatch.setattr(HPOAnnotationParser, "parse_genes_to_phenotype",
                        replaced_after(real_g2p, "genes_to_phenotype.txt"))
    target = tmp_path / "ws"
    _build(target, sources)

    record = json.loads((target / PROVENANCE_FILENAME).read_text())
    by_role = {entry["role"]: entry["digest"] for entry in record["sources"]}
    assert _sha(external / "phenotype.hpoa") != parsed["phenotype.hpoa"], "not replaced"
    assert by_role["phenotype_hpoa"] == parsed["phenotype.hpoa"]
    assert by_role["genes_to_phenotype"] == parsed["genes_to_phenotype.txt"]


# ---------------------------------------------------------------------------
# G8, T04.4: the same files build the same graph
# ---------------------------------------------------------------------------
#: The graph digests `scripts/build_knowledge_graph.py` wrote at `f5f7f28`
#: for two input sets, graph-only and with the fixture's budget (computed on
#: the baseline tree with this test's own inputs; the evidence keeps the run).
#: The same-read parser (BACKLOG 19.13) keeps today's row rule exactly, so the
#: build must give these bytes still. These three files hold text and integer
#: tensors: the same bytes on every host. ``node_features.pt`` is not pinned
#: by a digest: its floats are drawn through the CPU kernel torch picks on the
#: host (the Codex review of 88bbccd, DS-T1: an aarch64 host wrote other bytes
#: for the same build, at `f5f7f28` as at 88bbccd), so it is compared with the
#: f5f7f28 rule drawn in this process (`tests.fixtures.node_features`).
PINNED_AT_F5F7F28 = {
    "sources fixture": {
        "kg.json": "e0527e983fc424264e0c05a8948697f901d4bc4284e498e02a7f4faf9aede6e1",
        "edge_indices.pt": "64de7d808b531e0b47a76786fd53aa78501a40735d27d320961058d3a8f49c6e",
        "num_nodes.json": "d6bae9db5b9ac1fdf862b7a90cd85a152f7034a6ac4ad6eece97eb46be23913c",
    },
    "pipeline fixture, CRLF and padded": {
        "kg.json": "3bfb59ac6382bb8e4fc4fb7a343dcd6292937fcfbef513ee5f2d4c34d1023552",
        "edge_indices.pt": "1b115e81bd391a0a0521b012659abf5bea1be94eab08bfd1286a2d57d9b2caa8",
        "num_nodes.json": "d0a6b19244e2ddf17fa0ab4d710adf45d4cd0eabc0fe18646a019284430636ba",
    },
}

#: test_data_pipeline's annotation fixtures, written with CRLF line ends and a
#: padded field, so the row rule's ``strip()`` decides what is read.
_PIPELINE_HPOA = (
    "#description: HPO annotations test fixture\r\n#date: 2026-01-01\r\n"
    "database_id\tdisease_name\tqualifier\thpo_id\treference\tevidence\tonset\tfrequency\tsex\t"
    "modifier\taspect\tbiocuration\r\n"
    "OMIM:607208\tDravet syndrome\t\tHP:0001250\tPMID:123\tPCS\t\tHP:0040281\t\t\tP\t"
    "HPO:test[2026-01-01]\r\n"
    "OMIM:607208\tDravet syndrome\t\tHP:0001263\tPMID:123\tPCS\t\tHP:0040282\t\t\tP\t"
    "HPO:test[2026-01-01]   \r\n"
    "OMIM:607208\tDravet syndrome\tNOT\tHP:0000256\tPMID:456\tPCS\t\t\t\t\tP\t"
    "HPO:test[2026-01-01]\r\n"
    "OMIM:312750\tRett syndrome\t\tHP:0001252\tPMID:789\tPCS\t\t50%\t\t\tP\t"
    "HPO:test[2026-01-01]\r\n"
    "ORPHA:1934\tCDKL5 deficiency disorder\t\tHP:0001250\tPMID:000\tPCS\t\t\t\t\tP\t"
    "HPO:test[2026-01-01]\r\n"
)
_PIPELINE_G2P = (
    "gene_id\tgene_symbol\thpo_id\thpo_name\tfrequency\tdisease_id\r\n"
    "6323\tSCN1A\tHP:0001250\tSeizure\t-\tOMIM:607208\r\n"
    "6323\tSCN1A\tHP:0001263\tGlobal developmental delay\t-\tOMIM:607208  \r\n"
    "4204\tMECP2\tHP:0001252\tHypotonia\t-\tOMIM:312750\r\n"
    "4204\tMECP2\tHP:0001263\tGlobal developmental delay\t-\tOMIM:312750\r\n"
    "999999\tFAKEGENE\tHP:0001250\tSeizure\t-\tOMIM:999999\r\n"
)


def _pin_inputs(tmp_path: Path, which: str) -> dict:
    sources = _sources(tmp_path / which.replace(" ", "_").replace(",", ""))
    if which.startswith("pipeline"):
        external = sources["external_dir"]
        (external / "phenotype.hpoa").write_bytes(_PIPELINE_HPOA.encode("utf-8"))
        (external / "genes_to_phenotype.txt").write_bytes(_PIPELINE_G2P.encode("utf-8"))
    return sources


@pytest.mark.parametrize("which", sorted(PINNED_AT_F5F7F28))
def test_the_same_files_build_the_graph_recorded_at_f5f7f28(tmp_path, which):
    """G8, T04.4: the move of the orchestration and the same-read parser keep
    every row: the graph digests are the ones the build wrote at `f5f7f28`
    for the same files. (It passes there by design; it fails against a
    parser that drops the row rule's ``strip()``, which the evidence
    records.)

    The node features are the f5f7f28 rule's for this graph, byte for byte:
    one generator seeded with 20260909 drawing each type's nodes at the
    requested width in the pinned ``num_nodes.json``'s order, drawn in this
    process, the build's (in this process too), so through the same CPU
    kernel. That holds on any host and fails when the build changes its
    feature rule, its seed, the width or the types' counts or order (the
    review of 88bbccd, DS-T1: the digest pinned here before was this x86
    host's vectorised kernel's, and an aarch64 host's build of the same
    graph failed on it)."""
    import json

    from tests.fixtures.node_features import features_file_by_rule

    sources = _pin_inputs(tmp_path, which)
    target = tmp_path / "ws"
    _build(target, sources, generate_samples=False, num_train=None, num_val=None)

    assert {name: _sha(target / name) for name in GRAPH_FILES
            if name != "node_features.pt"} == PINNED_AT_F5F7F28[which]
    counts = json.loads((target / "num_nodes.json").read_text(encoding="utf-8"))
    by_rule = features_file_by_rule(counts, BUDGET["feature_dim"])
    assert (target / "node_features.pt").read_bytes() == by_rule, (
        "node_features.pt is not what the f5f7f28 feature rule draws for this graph here")


# ---------------------------------------------------------------------------
# What KG K01-K03 must keep (a default build's graph and relations), and what
# moves only in a recorded change (its dataset record and fingerprint)
# ---------------------------------------------------------------------------
HISTORY = REPO / "tests" / "fixtures" / "history" / "4f634d2" / "workspace"
#: The annotation cases' default build (tests/fixtures/annotation_cases, the sources fixture's budget), written at
#: 348575cb and the same at 4f634d2, 232fa6be and 768e217f (2026-12-20): `kg.json`'s digest, and the dataset
#: fingerprint with `node_features.pt` as an x86_64 host draws it (its digest below; `_fingerprint_as_drawn_on`).
CASES_KG_JSON = "e885711a9bcd2638c3788c5c54cff1f927a911ca6d0251a26db2405fd4a7436a"
CASES_FINGERPRINT = "253ebeb48cd3cb2961296d38e5bea2700453e84e9d9b8ab015a484d15ed1a4a8"
CASES_FEATURES_X86_64 = "dd1bb012eec5382d1c26183128d13f9a75ddfb4d7426fed3cb790cb9244cb8f8"


@pytest.fixture(scope="module")
def default_builds(tmp_path_factory) -> dict:
    """The default build of the K00 fixture's store (the files `4f634d2` stored) and of the annotation cases,
    each once, with the sources fixture's budget (`tests.fixtures.relations_today`)."""
    from tests.fixtures.relations_today import FIXTURES, build, fixture_files

    root = tmp_path_factory.mktemp("default-builds")
    return {which: build(fixture_files(which), root / which) for which in FIXTURES}


def _fingerprint_as_drawn_on(workspace: Path, features_digest: str) -> str:
    """The dataset fingerprint (`split_manifest.json`'s SHA-256) the workspace has where `node_features.pt` is
    drawn as `features_digest` records: the manifest's bytes with this host's features digest replaced by it.
    The features are floats drawn through the CPU kernel torch picks on the host (DS-T1, above), so every other
    byte of the manifest is compared on any host; the features themselves are compared with the f5f7f28 rule
    drawn in this process."""
    raw = (workspace / "split_manifest.json").read_bytes()
    here = _sha(workspace / "node_features.pt").encode()
    assert raw.count(here) == 1, "the manifest binds node_features.pt's digest once"
    return hashlib.sha256(raw.replace(here, features_digest.encode())).hexdigest()


def _features_by_rule(workspace: Path) -> bytes:
    import json

    from tests.fixtures.node_features import features_file_by_rule

    counts = json.loads((workspace / "num_nodes.json").read_text(encoding="utf-8"))
    return features_file_by_rule(counts, BUDGET["feature_dim"])


def test_the_k00_store_still_builds_the_graph_4f634d2_wrote(default_builds):
    """**An invariant K01-K03 keep** (2026-12-20). The four files `4f634d2` stored (the K00 fixture), built with
    today's default build and the budget `4f634d2` built them with, give the `kg.json` `4f634d2` wrote, byte for
    byte, the node features by rule and only today's ten relation keys in the tensors. K01 (source versions), K02
    (mappings as data) and K03 (raw relations kept apart) put what they add beside the graph, never into its bytes
    or its tensors; every OMIM and Orphanet cross-reference of this MONDO names one term, so a mapping read as
    data gives these files the same graph. A change here is a change of every such workspace's graph. The
    dataset record and fingerprint are not in this invariant: they may move, in a recorded change (the next
    test)."""
    from tests.fixtures.relations_today import TODAY_RELATIONS, tensor_relations

    workspace = default_builds["k00"]
    assert (workspace / "kg.json").read_bytes() == (HISTORY / "kg.json").read_bytes()
    assert (workspace / "node_features.pt").read_bytes() == _features_by_rule(workspace)
    assert set(tensor_relations(workspace)) == TODAY_RELATIONS


def test_the_k00_store_still_builds_the_dataset_record_and_fingerprint_4f634d2_wrote(default_builds):
    """**A pin that detects change, not an invariant** (2026-12-20). The same build gives the dataset record
    (`kg.provenance.json`) `4f634d2` wrote, byte for byte, and the dataset fingerprint it recorded
    (`fc3af7adba2b…`, its features digest taken as recorded). K00 and Codex R9 name changes that move both:
    phenotype.hpoa's declared version in its source entry (K09: K00 §7 item 3, "K09 decides"; triage row 3 keeps
    the older records' null), which K01 leaves null (BACKLOG 123), and counters by reason, the gene file's and the
    phenotype.hpoa parse's (a count of the duplicate rows it drops) among them (K00 §6.2 and §7 item 4; triage row
    4). K02 and K03 add no counter: K02 changes no key of the record, and a counter's value only for an input with
    an ambiguous ID, which neither fixture has; its accounts go to `derived/mapping/` and K03's evidence to
    `derived/evidence/` (BACKLOG 124 and 125; the K01-K03 design, revision 3, §2.1). So on these fixtures no
    K01-K03 step moves this pin. Whichever item makes such a change moves it only in a recorded change: the commit
    that makes it updates the pin and says why (Codex R9: "重建位元組或指紋變動必須明示")."""
    import json

    workspace = default_builds["k00"]
    assert (workspace / "kg.provenance.json").read_bytes() == (HISTORY / "kg.provenance.json").read_bytes()
    recorded = (HISTORY / "split_manifest.json").read_bytes()
    features = json.loads(recorded)["artifacts"]["node_features"]
    assert _fingerprint_as_drawn_on(workspace, features) == hashlib.sha256(recorded).hexdigest() == (
        "fc3af7adba2b7e0a0728150f003f546a62faf1a5221fcd9abe5c9c9d0c9a788b")


def test_the_annotation_cases_build_the_pinned_graph(default_builds):
    """**An invariant K01-K03 keep** (2026-12-20). The annotation cases, every kind of evidence today's graph cannot
    tell apart (a NOT row, Excluded, 0/n, 0.5 % and 1/200, a low positive, missing, unparsable and a true 100 %, a
    conflict, one pair from two rows, a gene with no mapped disease), give the pinned `kg.json`, the node features
    by rule and only today's ten relation keys. K03 keeps their raw rows apart from this graph, and keeps the
    parse's first-seen rule, by which the pair from two source rows gets its weight (BACKLOG 125: the positive
    graph, its weights and its first-row rule stay byte for byte; the strict xfail in test_data_pipeline.py). A
    rule that gives that pair one edge in either order would be a new, recorded build rule, which no K01-K03 step
    makes: one that gives the pair 0.0 (its first row's, as today) leaves `kg.json`, one that gives 0.9 moves it.
    The dataset fingerprint is the next test's."""
    from tests.fixtures.relations_today import TODAY_RELATIONS, tensor_relations

    workspace = default_builds["cases"]
    assert _sha(workspace / "kg.json") == CASES_KG_JSON
    assert (workspace / "node_features.pt").read_bytes() == _features_by_rule(workspace)
    assert set(tensor_relations(workspace)) == TODAY_RELATIONS


def test_the_annotation_cases_build_the_pinned_dataset_fingerprint(default_builds):
    """**A pin that detects change, not an invariant** (2026-12-20). The annotation cases' dataset fingerprint
    binds their dataset record, which the changes the K00 store's pin names move (above), and their `kg.json`,
    which a new rule for a pair from two rows may move (above). No K01-K03 step makes either change on these files
    (above). Each moves it only in a recorded change that updates this pin and says why."""
    workspace = default_builds["cases"]
    assert _fingerprint_as_drawn_on(workspace, CASES_FEATURES_X86_64) == CASES_FINGERPRINT


@pytest.mark.parametrize("which", ["k00", "cases"])
def test_no_relation_outside_todays_edge_types_is_in_the_tensors(default_builds, which):
    """**An invariant for KG K03** (2026-12-20). Every relation key a default build writes to `edge_indices.pt`
    is a relation `EdgeType` named at 348575cb, or its ``rev_`` twin, between today's three node types. Training,
    measurement and the graph view take every relation in the tensors without checking it (K00 §6.3), at every
    version since `4f634d2`: a negative or raw-evidence relation that reached them would be trained and measured
    on as an ordinary neighbour by the older A/B slot."""
    from tests.fixtures.relations_today import TODAY_EDGE_TYPES, tensor_relations

    for key in tensor_relations(default_builds[which]):
        source, relation, target = key.split("|")
        assert {source, target} <= {"disease", "gene", "phenotype"}, key
        assert relation.removeprefix("rev_") in TODAY_EDGE_TYPES, key


#: The tests above that K01-K03 keep green, and those that detect a change to the dataset record, which moves them
#: only in a recorded change, each called with the default builds.
KEPT_BY_K01_TO_K03 = (
    test_the_k00_store_still_builds_the_graph_4f634d2_wrote,
    test_the_annotation_cases_build_the_pinned_graph,
    *(functools.partial(test_no_relation_outside_todays_edge_types_is_in_the_tensors, which=which)
      for which in ("k00", "cases")),
)
DETECT_A_RECORDED_CHANGE = (
    test_the_k00_store_still_builds_the_dataset_record_and_fingerprint_4f634d2_wrote,
    test_the_annotation_cases_build_the_pinned_dataset_fingerprint,
)
#: A declared version neither fixture's phenotype.hpoa declares (the K00 store's says ``#version: 2026-09-02``,
#: the cases' ``2026-12-20``), so a source entry that carries it differs from the build's own whether the build
#: records none, as today and after K01 (BACKLOG 123), or a version a recorded change fills (K09).
VERSION_NO_FIXTURE_DECLARES = "2000-01-01"


@pytest.mark.parametrize("change", ["phenotype.hpoa's declared version", "a count of the gene file's rows",
                                    "a count of the phenotype.hpoa rows its parse drops"])
def test_a_change_to_the_dataset_record_keeps_the_invariants_and_is_detected(tmp_path, monkeypatch, change):
    """**The probes of `296595f2` (F1), `d0f01b91` (G1, G3), `4cb55cc1` (K-1) and `a6c2a138` (L-1)** (2026-12-20).
    A change to the dataset record that K00 and Codex R9 name, made by the default build itself (patched in here;
    the product is untouched): phenotype.hpoa's declared version in its source entry (K09; K00 §7 item 3, triage
    row 3), a counter of the gene file's rows or of the phenotype.hpoa rows its parse drops, the duplicate rows
    among them (both K00 §7 item 4, triage row 4). The counters and their names are made up here: K02 and K03 add
    no counter to the record (BACKLOG 124 and 125: K02's accounts go to `derived/mapping/`, K03's evidence to
    `derived/evidence/`). Both fixtures built with it keep every invariant K01-K03 keep, and every pin that
    detects change catches it.

    The version written is one neither fixture declares, so it is a change whether the build records none, as
    today and after K01 (BACKLOG 123), or a version a recorded change fills and the pins take up (K09). At
    `d0f01b91` it was written only where the build gave none, so once a build filled it the case no longer changed
    the record and stopped raising (G3); and the case of the parse's counter was missing, while the pins' words
    let only two items move them (G1). At `296595f2` the invariants held the record's bytes and the fingerprint,
    so such a change failed them (F1). At `4cb55cc1` these words gave the version to K01, which K00 gives to K09
    (K-1); at `a6c2a138` they gave the counters to K02 and K03, which BACKLOG 124 and 125 keep out of the record
    (L-1)."""
    import src.kg.provenance as provenance
    import src.kg.workspace_build as workspace_build
    from src.data_sources.hpo_annotations import HPOAnnotationParser
    from tests.fixtures.relations_today import FIXTURES, build, fixture_files

    if change == "phenotype.hpoa's declared version":
        entry = provenance.source_entry

        def source_entry(role, path, digest, declared_version=None, **more):
            if role == "phenotype_hpoa":  # whatever the build gives: none today, or a version K09 fills
                declared_version = VERSION_NO_FIXTURE_DECLARES
            return entry(role=role, path=path, digest=digest, declared_version=declared_version, **more)

        monkeypatch.setattr(provenance, "source_entry", source_entry)
    elif change == "a count of the gene file's rows":
        write = workspace_build.write_workspace

        def write_workspace(*args, source_counters, **kwargs):
            counters = {**source_counters, "genes_to_phenotype_rows_skipped_no_mapped_disease": 1}
            return write(*args, source_counters=counters, **kwargs)

        monkeypatch.setattr(workspace_build, "write_workspace", write_workspace)
    else:
        parse = HPOAnnotationParser.parse_phenotype_hpoa

        def parse_phenotype_hpoa(self, path):
            annotations = parse(self, path)
            self.last_hpoa_counts = {**self.last_hpoa_counts, "rows_skipped_duplicate_pair": 1}
            return annotations

        monkeypatch.setattr(HPOAnnotationParser, "parse_phenotype_hpoa", parse_phenotype_hpoa)
    changed = {which: build(fixture_files(which), tmp_path / which) for which in FIXTURES}
    for kept in KEPT_BY_K01_TO_K03:
        kept(changed)
    for detector in DETECT_A_RECORDED_CHANGE:
        with pytest.raises(AssertionError):
            detector(changed)


def test_the_record_pin_and_case_give_the_declared_version_to_the_item_k00_names():
    """**The probe of `4cb55cc1` (K-1)** (2026-12-20). Whether phenotype.hpoa's declared version is filled in the
    dataset record is decided by the item the K00 inventory's §7 item 3 names ("K09 decides"); K01 never changes
    provenance (BACKLOG 123). So where the record pin, the record-change case and its version name an item in a
    parenthesis after a mention of the version, they name that item and no other, and each of the three names it.
    At `4cb55cc1` all three named K01 there, and two of them cited that same item for it."""
    import re

    inventory = (REPO / "docs" / "working" / "KG_K00_INVENTORY.md").read_text(encoding="utf-8")
    item = re.search(r"^3\. \*\*phenotype\.hpoa's declared version.*?(?=^4\. )", inventory, re.M | re.S)
    (decides,) = re.findall(r"\b(K\d\d) decides\.", item.group(0))
    note = re.search(r"((?:^#:.*\n)+)VERSION_NO_FIXTURE_DECLARES = ", Path(__file__).read_text(encoding="utf-8"),
                     re.M).group(1)
    for words in (test_the_k00_store_still_builds_the_dataset_record_and_fingerprint_4f634d2_wrote.__doc__,
                  test_a_change_to_the_dataset_record_keeps_the_invariants_and_is_detected.__doc__, note):
        words = " ".join(words.replace("#:", " ").split())
        named = [set(re.findall(r"\bK\d\d\b", group)) - {"K00"}
                 for group in re.findall(r"version[^()]*\(([^()]*)\)", words)]
        assert any(named) and all(items <= {decides} for items in named), (named, words)


def test_the_pins_and_cases_give_no_counter_or_pair_rule_to_an_item_whose_row_keeps_it_out():
    """**The probe of `a6c2a138` (L-1)** (2026-12-20). The item of BACKLOG 124 never changes provenance's keys, and
    the item of BACKLOG 125 keeps the positive graph's first-row rule byte for byte; their accounts and evidence go
    to `derived/`. So on these fixtures no K01-K03 step moves a pin that detects change or the cases' `kg.json`,
    and the words that say what would move them (the two pins and the record-change case here; the duplicate and
    gene pins, their meta test, the strict xfail and its reason, and the different-pairs pin in
    test_data_pipeline.py; the fixture README's "Who reads it") name either item only in a sentence that cites its
    row. The record pin and the record-change case cite both rows, and the cases graph pin cites the row that keeps
    the first-row rule. At `a6c2a138` these words gave counters in the record to both items and a move of the cases'
    `kg.json` to the second, citing K00 §7 item 4 and triage row 4 instead, and the test above read only the
    version.

    **The probe of `7dc2ce62` (N-1)** (2026-12-21). It also reads the relation pin's fixture,
    `tests/fixtures/relations_today.py`: its docstring, with the owner's quoted words left out, by the same rule,
    and the notes on the reference set and the negative control. The items of BACKLOG 123 and 124 change no
    tensor, and the item of BACKLOG 125 lets no relation into them, so those two notes name none of the three. At
    `7dc2ce62` the reference set's note said the item of BACKLOG 125 may declare a new value, the control's note
    named the control as that item's NOT relation might be named, and the docstring spoke of a relation that item
    adds to the tensors."""
    import ast
    import re

    backlog = (REPO / "docs" / "working" / "BACKLOG.md").read_text(encoding="utf-8")
    never = {item: (row, words) for row, item, words in re.findall(
        r"^\| \*\*(\d+)\*\* \| \*\*KG (K\d\d): [^\n]*?\*Never changes:\*([^*]*)", backlog, re.M)}
    assert "provenance's keys" in never["K02"][1] and "first-row rule" in never["K03"][1], never
    assert "no relation enters" in never["K03"][1] and {"K01", "K02", "K03"} <= never.keys(), never
    rows = {item: never[item][0] for item in ("K02", "K03")}

    def texts(path):
        found = {}
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef):
                found[node.name] = ast.get_docstring(node) or ""
                found.update({f"{node.name}.reason": word.value.value for mark in node.decorator_list
                              for word in getattr(mark, "keywords", ())
                              if word.arg == "reason" and isinstance(word.value, ast.Constant)})
        return found

    def cited(text):
        return {row for ref in re.findall(r"BACKLOG (\d+(?:(?:,? and |, )\d+)*)", text)
                for row in re.findall(r"\d+", ref)}

    here, pipeline = texts(Path(__file__)), texts(Path(__file__).with_name("test_data_pipeline.py"))
    record_pin, graph_pin, case = (test_the_k00_store_still_builds_the_dataset_record_and_fingerprint_4f634d2_wrote,
                                   test_the_annotation_cases_build_the_pinned_graph,
                                   test_a_change_to_the_dataset_record_keeps_the_invariants_and_is_detected)
    words = {test.__name__: here[test.__name__] for test in (
        record_pin, graph_pin, case, test_the_annotation_cases_build_the_pinned_dataset_fingerprint)}
    words.update((name, pipeline[name]) for name in (
        "test_one_pair_from_two_source_rows_keeps_the_first_rows_frequency_and_drops_the_other_uncounted",
        "test_swapping_two_source_rows_of_one_pair_gives_the_same_graph",
        "test_swapping_two_source_rows_of_one_pair_gives_the_same_graph.reason",
        "test_a_gene_with_no_mapped_disease_loses_its_phenotype_rows_uncounted",
        "test_each_counter_pin_fails_for_a_count_of_its_own_rows_only",
        "test_rows_of_two_different_pairs_swapped_move_kg_json_bytes_but_no_edge"))
    readme = (REPO / "tests" / "fixtures" / "annotation_cases" / "README.md").read_text(encoding="utf-8")
    words["README"] = re.search(r"\*\*Who reads it\.\*\*.*?(?=\n\n)", readme, re.S).group(0)
    relations = (REPO / "tests" / "fixtures" / "relations_today.py").read_text(encoding="utf-8")
    words["relations_today"] = re.sub(r'"[^"]*"', " ", ast.get_docstring(ast.parse(relations)))
    notes = ("TODAY_EDGE_TYPES", "UNKNOWN_RELATION")
    words.update((note, re.search(rf"((?:^#:.*\n)+){note} = ", relations, re.M).group(1).replace("#:", " "))
                 for note in notes)
    for name, text in words.items():
        words[name] = text = " ".join(text.split())
        for sentence in re.split(r"(?<=\.)\s+", text):
            alone = set(re.findall(r"\bK\d\d\b", re.sub(r"\bK\d\d\s*(?:-|–|to)\s*K\d\d\b", " ", sentence)))
            assert {rows[item] for item in alone & rows.keys()} <= cited(sentence), (name, sentence)
    assert set(rows.values()) <= cited(words[record_pin.__name__]) & cited(words[case.__name__]), words
    assert rows["K03"] in cited(words[graph_pin.__name__]) and "first-row rule" in words[graph_pin.__name__]
    for note in notes:
        assert not set(re.findall(r"\bK\d\d\b", words[note])) & never.keys(), (note, words[note])


def test_each_dated_line_of_backlog_121_ends_with_a_full_stop():
    """**The probes of `4cb55cc1` and `a6c2a138` (K-2)** (2026-12-20). BACKLOG 121, the row these regressions
    belong to, ends each dated line with a full stop before the next one begins. At `a6c2a138` fix round 1's
    line ended "Tests only" and ran into fix round 2's.

    **The probe of `7dc2ce62` (N-3)** (2026-12-21). It finds every dated line, with or without a space before
    it, and their number is the row's. At `7dc2ce62` it found only the lines with a space before them and asked
    for at least eight of nine, so a line that lost its full stop and that space was not seen."""
    import re

    backlog = (REPO / "docs" / "working" / "BACKLOG.md").read_text(encoding="utf-8")
    (row,) = re.findall(r"^\| \*\*121\*\* \|.*$", backlog, re.M)
    dated = re.findall(r"\*\d{4}-\d\d-\d\d\b", row)
    ends = re.findall(r"(\S)\s*\*\d{4}-\d\d-\d\d\b", row)
    assert len(ends) == len(dated) >= 9 and set(ends) == {"."}, (len(dated), ends)


# ---------------------------------------------------------------------------
# The deployment probe's phase F
# ---------------------------------------------------------------------------
def _probe():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "probe_deployment", REPO / "scripts" / "probe_deployment.py")
    probe = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = probe
    try:
        spec.loader.exec_module(probe)
    finally:
        sys.modules.pop(spec.name, None)
    return probe


def test_probe_phase_f_into_a_re_used_work_directory_refuses_its_real_workspace(tmp_path):
    """A13. Into a fresh `--work-dir` phase F builds and verifies as before.
    Into a re-used one its `real_workspace` from the earlier run is refused by
    name before anything is read, and the probe reports the refusal by its
    reason instead of rebuilding in place (as it did at `f5f7f28`) or ending
    the whole run (a `SystemExit` is not an `Exception`)."""
    probe = _probe()
    sources = _sources(tmp_path)
    work = tmp_path / "work"
    work.mkdir()

    def run():
        report = probe.Report()
        probe.phase_real_build(report, work, sources["external_dir"], 200, 50,
                               mondo_path=sources["mondo_path"],
                               hpo_path=sources["hpo_path"])
        return {p.probe_id: p for p in report.probes}

    first = run()
    assert first["F1"].status == "passed", first["F1"].detail
    before = _tree(work / "real_workspace")

    again = run()
    assert again["F1"].status == "failed"
    assert again["F1"].facts == {"outcome": "refused", "reason": "name_taken"}
    assert "fresh --work-dir" in again["F1"].detail
    assert _tree(work / "real_workspace") == before, "the earlier workspace was rewritten"
    assert _no_staging(work) == []
    assert again["F2"].status == "skipped", (again["F2"].status, again["F2"].detail)

    # Review of wt/build (BUILD-R6, 2026-11-29): with the earlier run's second
    # workspace gone and an annotation file changed since, F2 compared a fresh
    # build with the earlier run's `real_workspace` and reported the two
    # different builds as non-reproducible. F2 compares only a first build of
    # this run, so it is skipped when F1 did not build.
    shutil.rmtree(work / "real_workspace_again")
    hpoa = sources["external_dir"] / "phenotype.hpoa"
    hpoa.write_bytes(b"".join(hpoa.read_bytes().splitlines(keepends=True)[:-1]))
    changed = run()
    assert changed["F1"].status == "failed"
    assert changed["F2"].status == "skipped", (changed["F2"].status, changed["F2"].detail)
    assert "this run" in changed["F2"].detail
    assert not (work / "real_workspace_again").exists()


def test_a_refusal_reason_is_one_of_the_listed_reasons():
    """A22 audit (2026-11-30): `REFUSAL_REASONS`, the set a caller compares a refusal's
    reason against (the probe's phase F reads ``name_taken``), had no reader, so a reason
    outside it would have been raised unnoticed. A refusal now takes only a listed reason,
    and every reason the build raises is listed."""
    import ast

    from src.kg import workspace_build
    from src.kg.workspace_build import REFUSAL_REASONS, BuildRefused

    with pytest.raises(ValueError, match="not a build refusal reason"):
        BuildRefused("words", reason="taken")
    assert BuildRefused("words", reason="name_taken").reason == "name_taken"
    raised = set()
    tree = ast.parse(Path(workspace_build.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "reason" and isinstance(node.value,
                                                                                ast.Constant):
            raised.add(node.value.value)
    assert raised and raised <= set(REFUSAL_REASONS), raised - set(REFUSAL_REASONS)


def test_need_bytes_are_kept_free_with_the_floor_beyond_them(tmp_path, monkeypatch):
    """`write_and_publish(need_bytes=)` (the package round, 2026-12-01; SPEC.md
    D.3): a package import needs the bytes it writes there and
    `MIN_FREE_BYTES` beyond them, refused before anything is written; a build
    passes 0, and its rule and words are as before."""
    from src.kg import workspace_build as wb

    def free(amount):
        usage = shutil._ntuple_diskusage(total=10 ** 13, used=10 ** 13 - amount, free=amount)
        monkeypatch.setattr(wb.shutil, "disk_usage", lambda path: usage)

    written = []
    free(wb.MIN_FREE_BYTES + 100)
    wb.write_and_publish(tmp_path / "enough", written.append, need_bytes=100)
    assert len(written) == 1
    with pytest.raises(wb.BuildRefused) as caught:
        wb.write_and_publish(tmp_path / "short", written.append, need_bytes=101)
    assert caught.value.reason == "no_space" and len(written) == 1
    assert "GB is to be written there with 1 GB kept free beyond it" in str(caught.value)
    assert sorted(os.listdir(tmp_path)) == ["enough"]
    free(wb.MIN_FREE_BYTES - 1)
    with pytest.raises(wb.BuildRefused) as build:
        wb.write_and_publish(tmp_path / "build", written.append)
    assert "a build starts only with at least 1 GB free" in str(build.value)
