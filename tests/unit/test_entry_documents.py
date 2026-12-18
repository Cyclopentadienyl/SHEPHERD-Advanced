"""
README and the training playbook work as written (BACKLOG 45).
==============================================================
`README.md` and `docs/TRAINING_PIPELINE_PLAYBOOK.md` are the operator's entry
documents. They used to start a bare `launch_shepherd.sh` (read-only, no
dataset listed, every job refused), send the operator to the retired "Training
Console" and its "Data Dir", and give `measure_scorer.py` without the arguments
it requires. What these pin, through the code itself:

- **every command they give parses** with its script's own argument parser,
  the script's checks after argparse's included (`measure_scorer.parse_args`);
- **every page and field they name is the dashboard's**: the navigation of the
  built app (`create_gradio_app`), the research groups the shell states, the
  Training page's labels and buttons; the retired names appear nowhere; the
  guides say what a reload opens (the page shown);
- **a section that gives a command needing the service's settings points to
  the deployment guide for them**: the launcher to Settings › Data locations,
  where they are chosen, and to §4.12 (since UI-06, 2026-11-16: a start needs
  nothing set first; until then the launcher's section had to name
  `SHEPHERD_DEPLOYMENT_MODE` and `SHEPHERD_WORKSPACES_ROOT`), a script that
  takes the GPU lock (`take_gpu_lock` in its source; §4.11, the workspaces
  root), a registration or a `--cohort` measurement (§4.11, the registry),
  naming the variable. The rules themselves stay in the guide, in one place,
  and the guide's sections cited hold them;
- **the playbook's safety net is the load's refusal** (contract M2.4): the
  refusals it quotes are what serving raises for a checkpoint of another graph
  and for one with no record; the structural fingerprint, which it used to call
  the safety net, is compared by nothing at load (K8-4).

Module: tests/unit/test_entry_documents.py
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import re
import shlex
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

from src.config import server_settings as ss

REPO = Path(__file__).resolve().parents[2]
DOCUMENTS = ("README.md", "docs/TRAINING_PIPELINE_PLAYBOOK.md")

_SCRIPT = re.compile(r"(?:^|/)scripts/(\w+)\.py$")
_LAUNCHER = re.compile(r"(?:^|/)launch_shepherd\.(?:sh|cmd)$")
_SPAN = re.compile(r"`([^`\n]+)`")


def _text(document: str) -> str:
    return (REPO / document).read_text(encoding="utf-8")


def _sections(text: str) -> List[Tuple[str, str]]:
    """(heading, body) for each `##` section, its subsections included; the
    text before the first is the section ''."""
    parts = re.split(r"^(## .*)$", text, flags=re.MULTILINE)
    out = [("", parts[0])]
    out += [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts) - 1, 2)]
    return out


def _tokens(line: str) -> List[str]:
    """A command line's words as a shell splits them, without its comment;
    `[...]`, the documents' optional part, is given as written inside."""
    try:
        return shlex.split(line.replace("[", " ").replace("]", " "), comments=True)
    except ValueError:  # an unbalanced quote: not a command line
        return []


#: A fenced block: its language and its text. A shell block is a command
#: block; an untagged one (the pipeline diagrams) is not.
_FENCE = re.compile(r"^[ \t]*```(\w*)[^\n]*\n(.*?)^[ \t]*```", re.MULTILINE | re.DOTALL)
_SHELL = {"bash", "sh", "shell", "console", "cmd", "bat"}


def _command_lines(body: str) -> List[Tuple[List[str], bool]]:
    """The command lines of a section, each with whether it is in a fenced
    block: each line of a shell block (its `\\` continuations joined), and
    each inline code span outside the blocks."""
    lines: List[Tuple[List[str], bool]] = []
    for language, block in _FENCE.findall(body):
        if language in _SHELL:
            lines += [(_tokens(line), True)
                      for line in block.replace("\\\n", " ").splitlines()]
    outside = _FENCE.sub("", body)
    lines += [(_tokens(span), False) for span in _SPAN.findall(outside)]
    return [(line, block) for line, block in lines if line]


def _script_commands(body: str) -> List[Tuple[str, List[str]]]:
    """(script name, its arguments) for each command line naming a script: a
    line of a fenced block, or an inline span that gives the script something
    (a bare `scripts/x.py` in the text is a reference, not a command)."""
    found = []
    for line, block in _command_lines(body):
        for i, token in enumerate(line):
            match = _SCRIPT.search(token)
            if match:
                if block or line[i + 1:]:
                    found.append((match.group(1), line[i + 1:]))
                break
    return found


def _launches(body: str) -> bool:
    return any(_LAUNCHER.search(token) for line, _block in _command_lines(body) for token in line)


def _all_commands() -> List[Tuple[str, str, List[str]]]:
    return [(document, script, argv)
            for document in DOCUMENTS
            for _heading, body in _sections(_text(document))
            for script, argv in _script_commands(body)]


class _Parsed(Exception):
    """Raised by argparse's own parse, once it has accepted the arguments, to
    stop a script whose parser is built inside its `main`."""


def _parse(script: str, argv: List[str], monkeypatch) -> object:
    """The script's own parse of `argv`: its `parse_args` (with `argv`, or
    from `sys.argv` when it reads that), else its `main` stopped right after
    argparse accepted the arguments. argparse's refusal is `SystemExit(2)`."""
    source = (REPO / "scripts" / f"{script}.py").read_text(encoding="utf-8")
    if "ArgumentParser" not in source:
        assert argv == [], f"scripts/{script}.py takes no arguments, given {argv}"
        return None
    module = importlib.import_module(f"scripts.{script}")
    monkeypatch.setattr(sys, "argv", [f"scripts/{script}.py", *argv])
    entry = getattr(module, "parse_args", None)
    if entry is None:
        original = argparse.ArgumentParser.parse_args

        def parse_then_stop(self, args=None, namespace=None):
            raise _Parsed(original(self, args, namespace))

        monkeypatch.setattr(argparse.ArgumentParser, "parse_args", parse_then_stop)
        entry = module.main
    try:
        return entry(argv) if inspect.signature(entry).parameters else entry()
    except _Parsed as parsed:
        return parsed.args[0]


COMMANDS = _all_commands()


def test_the_documents_give_the_commands_they_are_checked_for():
    """The commands BACKLOG 45 named are among those parsed below, each with
    the arguments its parser requires."""
    given = {(script, argv[0] if argv else "") for _doc, script, argv in COMMANDS}
    for script, first in (("train_model", "--data-dir"), ("measure_scorer", "--checkpoint"),
                          ("import_cohort", "--registry"), ("record_evaluation", "--report")):
        assert (script, first) in given, (script, first, sorted(given))


@pytest.mark.parametrize("document, script, argv", COMMANDS,
                         ids=[f"{d}:{s}:{' '.join(a)}" for d, s, a in COMMANDS])
def test_every_command_parses_with_its_script_s_own_parser(document, script, argv, monkeypatch):
    try:
        _parse(script, argv, monkeypatch)
    except SystemExit as exc:
        pytest.fail(f"{document}: scripts/{script}.py {' '.join(argv)} is refused by its "
                    f"parser (exit {exc.code})")


#: The deployment guides, whose importer commands are parsed too: §4.9 gives
#: every kind of import (research comparison §5 Stage 4).
GUIDES = ("deployment-guide.en.md", "deployment-guide.md")

GUIDE_IMPORTS = [(document, argv)
                 for document in GUIDES
                 for _heading, body in _sections(_text(document))
                 for script, argv in _script_commands(body) if script == "import_cohort"]


def _readings(argv: List[str]) -> List[List[str]]:
    """Each reading of a command whose optional part offers alternatives
    (``keep|exclude``): one argument list per alternative, every such token
    expanded."""
    for i, token in enumerate(argv):
        if "|" in token and not token.startswith("<"):
            return [reading for choice in token.split("|")
                    for reading in _readings([*argv[:i], choice, *argv[i + 1:]])]
    return [argv]


def test_the_guides_give_every_kind_of_import():
    from src.evaluation.cohort_registry import VERSION_KINDS

    for document in GUIDES:
        kinds = {argv[argv.index("--kind") + 1] if "--kind" in argv else "supplied"
                 for given, argv in GUIDE_IMPORTS if given == document}
        assert kinds == set(VERSION_KINDS) == {"supplied", "kg_edges", "generated"}, (
            document, kinds)


@pytest.mark.parametrize("document, argv", GUIDE_IMPORTS,
                         ids=[f"{d}:{' '.join(a)}" for d, a in GUIDE_IMPORTS])
def test_every_import_command_in_the_guides_parses_with_the_importer_s_parser(
        document, argv, monkeypatch):
    for reading in _readings(argv):
        try:
            _parse("import_cohort", reading, monkeypatch)
        except SystemExit as exc:
            pytest.fail(f"{document}: scripts/import_cohort.py {' '.join(reading)} is refused "
                        f"by its parser (exit {exc.code})")


# ---------------------------------------------------------------------------
# The pages and fields they name
# ---------------------------------------------------------------------------
#: The Training and Fine-tune pages' fields and actions the playbook names, as
#: `**name**` (K6: the base form's labels; the ShepherdGNN form's are gone).
TRAINING_NAMES = ("Dataset", "Run name", "Epochs", "Learning rate", "Batch size", "Seed",
                  "Continue…", "Check checkpoint", "Continue Training", "Stop", "Tasks")
#: Names of the retired ShepherdGNN form the documents no longer teach (K6).
RETIRED_FORM = ("GNN Conv Type", "Max Subgraph Nodes", "Batch Size")
#: Names of what the dashboard no longer has (M5-2).
RETIRED = ("training console", "data dir", "diagnosis panel")


@pytest.fixture(scope="module")
def shown():
    """Every label and value the built dashboard shows (its tabs, fields and
    buttons)."""
    pytest.importorskip("gradio")
    from src.webui.app import create_gradio_app

    texts = []
    for block in create_gradio_app().blocks.values():
        for attribute in ("label", "value"):
            value = getattr(block, attribute, None)
            if isinstance(value, str):
                texts.append(value.strip())
    return texts


def _research_groups() -> Dict[str, List[str]]:
    from src.webui import shell

    return {group: [page.strip() for page in pages.split(",")]
            for group, pages in re.findall(r"(\w+) \(([^)]*)\)", shell.RESEARCH_TABLIST_LABEL)}


@pytest.mark.parametrize("document", DOCUMENTS)
def test_no_retired_page_or_field_is_named(document):
    text = _text(document).lower()
    assert [name for name in RETIRED if name in text] == []


@pytest.mark.parametrize("document", DOCUMENTS)
def test_every_research_page_named_is_the_dashboard_s(document, shown):
    groups = _research_groups()
    plain = _text(document).replace("**", "")
    # A page name may hold a hyphen ("Fine-tune").
    named = re.findall(r"Research(?: \(pre-clinical\))? › (\w+) › ([\w-]+)", plain)
    assert named, f"{document} names no research page"
    for group, page in named:
        assert page in groups.get(group, []), (document, group, page, groups)
        assert page in shown, page
    for page in re.findall(r"\*\*(Research \(pre-clinical\)|Diagnosis \(clinical\))\*\*", _text(document)):
        assert page in shown, page


def test_the_training_page_s_names_in_the_playbook_are_its_labels_and_buttons(shown):
    playbook = _text("docs/TRAINING_PIPELINE_PLAYBOOK.md")
    for name in TRAINING_NAMES:
        assert re.search(rf"\*\*{re.escape(name)}(?: = [^*]*)?\*\*", playbook), name
        assert any(text == name or text.endswith(f" {name}") for text in shown), name
    for name in RETIRED_FORM:
        assert f"**{name}" not in playbook, name
        assert name not in shown, name


def test_the_architecture_names_the_dashboard_s_pages_and_no_retired_control():
    """`docs/ARCHITECTURE.md` describes the dashboard as built: its "WebUI
    pages" row names every page module the app mounts (K6 added Fine-tune),
    and it names no slider, a control the dashboard no longer has (the
    Training page's loss-weight sliders went with the ShepherdGNN form, K6)."""
    pytest.importorskip("gradio")
    from src.webui.app import PAGES

    text = _text("docs/ARCHITECTURE.md")
    (row,) = [line for line in text.splitlines() if line.startswith("| WebUI pages |")]
    for builder in PAGES.values():
        assert f"`{builder.__module__.rsplit('.', 1)[-1]}.py`" in row, builder.__module__
    assert "slider" not in text.lower()


@pytest.mark.parametrize("guide, says, withdrawn", [
    ("deployment-guide.en.md", "Reloading the page comes back on the page shown, with its stage",
     "Reloading the page opens Diagnosis again"),
    ("deployment-guide.md", "頁面會回到目前顯示的頁面，連同它的階段說明", "頁面會再次打開 Diagnosis"),
])
def test_the_guides_say_a_reload_comes_back_on_the_page_shown(guide, says, withdrawn):
    """UI-14 and the stage-hint package's N03: the shell keeps the page shown
    for the browser tab and a reload opens it again, its stage hint with it
    (`tests/unit/test_webui_shell.py::test_a_reload_comes_back_on_the_page_shown`).
    Both guides' navigation lists say so; neither still says a reload opens
    Diagnosis (the external review of b0d5fba: that sentence, false since
    UI-14, stood under the stage hint's, which says the hint follows the page
    shown however it was opened)."""
    text = _text(guide)
    assert says in text
    assert withdrawn not in text


@pytest.mark.parametrize("guide, says, withdrawn", [
    ("deployment-guide.en.md",
     ("a desktop automount (`/media/<account>/<label>`) or a folder on the drive below a fixed "
      "mount point", "A fixed mount point itself stays when the drive is out, empty: it passes "
      "every check and is this server's own disk"),
     'a folder that is not there now (the drive unplugged) stays set and reads "Not there now"'),
    ("deployment-guide.md",
     ("桌面自動掛載的 `/media/<account>/<label>`，或固定掛載點底下、位於隨身碟上的資料夾",
      "固定掛載點本身在隨身碟拔出後仍然存在、是空的：它通過所有檢查，且是這台伺服器自己的磁碟"),
     "資料夾目前不在（隨身碟已拔出）時設定保留"),
])
def test_the_guides_say_an_empty_fixed_mount_point_is_the_server_s_own_disk(guide, says,
                                                                           withdrawn):
    """Review P2R-2 (2026-12-01; SPEC D.2): "Not there now" is a folder that goes with the
    drive (a desktop automount, a folder on the drive below a fixed mount point); a fixed
    mount point with the drive out stays, empty, passes every check and is the server's own
    disk, which Check says in the page's own words (`data_locations.OWN_DISK`). Neither
    guide still ties "Not there now" to any unplugged drive under the fixed mount point it
    recommends."""
    pytest.importorskip("gradio")
    from src.webui.components.data_locations import OWN_DISK

    text = _text(guide)
    for part in says:
        assert part in text, part
    assert OWN_DISK in text
    assert withdrawn not in text


# ---------------------------------------------------------------------------
# The settings: pointed to, not copied
# ---------------------------------------------------------------------------
def _takes_the_gpu_lock(script: str) -> bool:
    path = REPO / "scripts" / f"{script}.py"
    return path.exists() and "take_gpu_lock(" in path.read_text(encoding="utf-8")


def _needs_the_registry(script: str, argv: List[str]) -> bool:
    return (script == "record_evaluation" and "--report" in argv) or (
        script == "measure_scorer" and ("--cohort" in argv or "--record" in argv))


def _needs(body: str) -> Dict[str, set]:
    """The variables a section's commands need, each with the guide section
    stating it."""
    needs: Dict[str, set] = {}
    if _launches(body):
        # A start needs nothing set first (UI-06): the section says where the
        # data locations are chosen, and points to the guide's rules.
        needs.setdefault("§4.12", set()).add(ss.DATA_LOCATIONS)
    for script, argv in _script_commands(body):
        if _takes_the_gpu_lock(script):
            needs.setdefault("§4.11", set()).add(ss.ENV_WORKSPACES_ROOT)
        if _needs_the_registry(script, argv):
            needs.setdefault("§4.11", set()).add(ss.ENV_REGISTRY)
    return needs


@pytest.mark.parametrize("document", DOCUMENTS)
def test_a_command_that_needs_the_service_s_settings_points_to_the_guide(document):
    checked = 0
    for heading, body in _sections(_text(document)):
        for section, variables in _needs(body).items():
            checked += 1
            assert section in body, f"{document} {heading!r} does not point to the guide's {section}"
            missing = sorted(v for v in variables if v not in body)
            assert missing == [], f"{document} {heading!r} does not name {missing}"
    assert checked, f"{document}: no command needing the settings was found"


@pytest.mark.parametrize("guide", ["deployment-guide.en.md", "deployment-guide.md"])
def test_the_guide_s_sections_cited_state_those_settings(guide):
    """The pointers lead to the rules: §4.11 states the workspaces root and the
    registry for the shell, §4.12 the service's settings."""
    sections = {heading.split()[1]: body for heading, body in _sections(_text(guide))
                if re.match(r"## 4\.1[12] ", heading)}
    assert set(sections) == {"4.11", "4.12"}, sorted(sections)
    assert ss.ENV_WORKSPACES_ROOT in sections["4.11"] and ss.ENV_REGISTRY in sections["4.11"]
    for variable in (ss.ENV_DEPLOYMENT_MODE, ss.ENV_WORKSPACES_ROOT, ss.ENV_REGISTRY):
        assert variable in sections["4.12"], variable
    # Where they are chosen since UI-06, and the saved file's place.
    assert "Settings › Data locations" in sections["4.12"]
    assert "deployment.json" in sections["4.12"] and "SHEPHERD_SETTINGS_FILE" in sections["4.12"]


# ---------------------------------------------------------------------------
# The safety net: what a load does with a checkpoint of another graph
# ---------------------------------------------------------------------------
def _safety_net() -> str:
    """The playbook's safety-net section, its lines joined."""
    body = next((body for heading, body in _sections(_text("docs/TRAINING_PIPELINE_PLAYBOOK.md"))
                 if heading.startswith("## The safety net")), None)
    assert body is not None, "the playbook has no section '## The safety net…'"
    return " ".join(body.split())


def test_the_playbook_s_safety_net_is_the_load_s_refusal_in_the_code_s_words(
        tmp_path, trained_disease_child):
    """Since contract M2.4 a load refuses, before any model is built, a
    checkpoint whose record names another graph or none. The playbook said the
    structural fingerprint's warnings were the safety net and that old
    checkpoints "will warn" after a rebuild; the fingerprint is compared by
    nothing at load since K8-4. What it quotes now is what the real load raises
    for both cases. "Another graph" serves the session's disease child over a
    same-shaped other demo workspace (K8-2a). "No record" keeps a pre-contract
    file written before the model spec: `verify_training_record` refuses it
    first, before the model spec is read."""
    pytest.importorskip("torch")
    from src.api import main as service
    from src.inference.pipeline import PipelineBuildError
    from src.kg.artifacts import GRAPH_ARTIFACTS
    from src.webui.components import model_list
    from tests.unit import test_training_record as record

    text = _safety_net()
    child = trained_disease_child["disease"]
    old_dir, old_checkpoint = record.build_workspace(tmp_path / "a")
    refused = {}
    for case, workspace, served in (
            ("another graph", record._same_shaped_demo(tmp_path / "b"), child),
            ("no record", old_dir, record._pre_contract(old_checkpoint, tmp_path / "old.pt"))):
        with pytest.raises(PipelineBuildError) as refusal:
            record._serve(workspace, served)
        refused[case] = str(refusal.value)
    for case, quoted in (("another graph", "does not match this workspace's graph"),
                         ("another graph", "node_features differs"),
                         ("no record", "records no training_input_digests")):
        assert quoted in refused[case], (case, refused[case])
        assert quoted in text, quoted
    assert "refused before any model is built" in text
    assert all(f"`{name}`" in text for name in GRAPH_ARTIFACTS.values()), GRAPH_ARTIFACTS
    assert "Startup failed" in inspect.getsource(service.lifespan)
    assert "Not reloaded. The model in use is unchanged." in text
    assert "Not reloaded. The model in use is unchanged." in inspect.getsource(model_list)

    # Troubleshooting sends a rebuild's old checkpoint to that refusal, not to
    # the fingerprint's warnings.
    rows = [row for row in _text("docs/TRAINING_PIPELINE_PLAYBOOK.md").splitlines()
            if row.startswith("|") and "rebuild" in row.split("|")[1]]
    assert rows and all("does not match this workspace's graph" in row for row in rows), rows


@pytest.mark.parametrize("guide, says", [
    ("deployment-guide.en.md", ("Since K8-6r.2 these values only describe",
                                "Runs that differ are kept and described, never refused",
                                "Another run's report never blocks a registration",
                                "Schema 3 and 4 are both read")),
    ("deployment-guide.md", ("自 K8-6r.2 起這些值只做描述",
                             "結果不同的執行都會保留並加以描述，從不拒絕",
                             "其他執行的報告從不擋下一次登錄",
                             "schema 3 與 4 都照原樣讀取")),
])
def test_the_guides_say_the_state_names_changed_meaning_and_no_run_blocks_another(guide, says):
    """G9 (K8-6r.2, Decision 3): both guides say the state names stayed as
    values with a new meaning that decides nothing, that runs that differ are
    kept, that another run's report never blocks a registration, and that the
    ledger reads schema 3 and 4; neither still states the withdrawn rules as
    current. HEAD: "Runs that disagree block their key"."""
    text = _text(guide)
    for said in says:
        assert said in text, said
    assert "Runs that disagree block their key" not in text
    assert "結果不一致的執行會封鎖其鍵" not in text


@pytest.mark.parametrize("guide, says, withdrawn", [
    ("deployment-guide.en.md",
     ("A report from `--split` is not, because it has no registered version",
      "not because such a result counts for less",
      "*Superseded by K8-6r.4 (2026-11-07):* neither file ever\n  replaces one",
      "a claimed place whose publication failed, not a report",
      "an interrupted publication, not a result",
      "a report at `--output` is refused before that, because no registry's report store holds",
      "That\n  rename is itself an overwriting call: it overwrites no other run's file only while "
      "the target is\n  still the empty file this run has just claimed"),
     ("A generated split's report is not registrable",
      "That rename replaces\n  only the empty file this run has just claimed",
      "Only a **registered cohort version's** report is recorded")),
    ("deployment-guide.md",
     ("`--split` 的報告不會，原因是它沒有已登錄的版本",
      "而不是這樣的結果比較不重要",
      "*已由 K8-6r.4（2026-11-07）取代：* 兩個檔案都絕不取代既有檔案",
      "發佈失敗的已佔用位置，不是報告",
      "一次中斷的發佈，不是\n  結果",
      "`--output` 上的報告會更早被拒絕，\n  因為沒有任何 registry 的報告存放處持有它",
      "這次改名本身就是會覆寫的呼叫：只有在目標仍是這次執行剛佔用的那個空檔案\n  時，它才不會覆寫"
      "其他執行的檔案"),
     ("產生的 split 的報告不可登錄", "這次改名只取代這次執行剛佔用的那個空檔案",
      "只有**已登錄 cohort 版本**的報告會被登錄")),
])
def test_the_guides_say_why_a_generated_report_is_not_registered_and_that_it_is_kept(
        guide, says, withdrawn):
    """K8-6r.4 (Decisions 9 and 12): both guides give the reason a generated
    split's report is not registered, not a lesser result (since research
    comparison Stage 6: it has no registered version, and a report of a
    registered version of any kind is recorded; HEAD of Stage 6: "Only a
    registered cohort version's report is recorded"),
    and say that a report at `--output` meets the report store's refusal first;
    mark "an existing `--output` is still replaced" as superseded; name an
    empty claimed file and ranks with no report as failed publications; and
    state the fallback's rename as an overwriting call that is safe only while
    the target is still this run's claim (Decision 9: the limit stated without
    overclaiming). HEAD: "A generated split's report is not registrable", and
    the output replaced."""
    text = _text(guide)
    for said in says:
        assert said in text, said
    for gone in withdrawn:
        assert gone not in text, gone


@pytest.mark.parametrize("guide, says", [
    ("deployment-guide.en.md",
     ("`evidence_mode` keeps its earlier meaning: `direct_path` when the package\nlists a path of "
      "any kind or length (the earlier rule's name, not a direct annotation),\n`insufficient` "
      "when it lists none, whatever the reason `evidence_label` gives",
      "`mode` keeps its meaning: `direct_path` when a path of any kind or length is\n  listed, "
      "`insufficient` when none is",
      "`direct_paths` (five, of any kind, each\nnode sequence once")),
    ("deployment-guide.md",
     ("`evidence_mode` 沿用原義：證據包列出任何類型或長度的路徑時為 `direct_path`（舊規則的名稱，"
      "不代表\n直接註記），沒有列出時為 `insufficient`，原因見 `evidence_label`",
      "`mode` 沿用原義：列出任何類型或長度的路徑時為\n  `direct_path`，沒有列出時為 "
      "`insufficient`",
      "`direct_paths`（五條，任何\n類型，每個節點序列一次")),
])
def test_the_guides_say_what_evidence_mode_keeps_beside_the_new_words(guide, says):
    """BACKLOG 118, fix round 2 (N3): the guides gave every evidence column's
    new meaning but `evidence_mode`'s, which kept the earlier rule's ("Mode
    A": a path of any kind listed, or none) beside the new words, so
    "direct_path" sat beside "Via gene, direct 0/1" and "insufficient" beside
    "Search limited, nothing found yet". A field with a contract keeps its
    meaning (Codex's handoff, 02_DESIGN), and the pinned CSV holds both values
    (`tests/fixtures/diagnosis_csv_pin.json`); both guides say what it means,
    and that the five node lists list each sequence once (N2). The package
    still writes these two values."""
    from src.reasoning.evidence_panel import EvidenceMode

    text = _text(guide)
    for said in says:
        assert said in text, said
    assert {mode.value for mode in EvidenceMode} == {"direct_path", "insufficient"}
