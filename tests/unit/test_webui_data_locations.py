"""
⚙ Settings › Data locations (UI-06): chosen and saved in the dashboard.
=======================================================================
The owner's decision of 2026-11-16 withdrew "deployment settings come only
from environment variables". Before it, Settings had no way to set a data
location: a clinician who started the dashboard by double click saw no
dataset and every job refused, with words telling them to set ``SHEPHERD_*``
variables before the start. These pin the panel that replaced that:

- a first start opens with nothing set, says so once, and offers a suggested
  folder per required row, created only on its click (0700 for the registry);
- Save writes the saved file through the one writer, applies it at once, and
  the server's own lists (Datasets) read it with no restart;
- a row the environment sets keeps its box and Save (they change the saved
  value only) and never calls the saved value in effect;
- a pending change says why, with Apply; an unreadable file has one notice
  and Replace, Save off and Create hidden;
- a read-only request sees no path, every control locked with D8's reason;
- every value shown is escaped; Stop service asks before it stops;
- the transfer folder (the package round, 2026-12-01, lane P2): a folder not
  there now (its drive unplugged) reads in neutral words with its next step,
  never "Not usable", and a page says it by its own notice and phrase.

Every test reads and writes a settings file and folders of its own
(`tests/conftest.py` points ``SHEPHERD_SETTINGS_FILE`` at an empty directory;
``HOME`` here is the test's own).

Module: tests/unit/test_webui_data_locations.py
"""
from __future__ import annotations

import json
import os
import re
import stat

import pytest

gr = pytest.importorskip("gradio")

from src.config import server_settings  # noqa: E402
from src.config.deployment_settings import ENV_SETTINGS_FILE, SUGGESTED  # noqa: E402
from tests.fixtures.operator_access import gradio_request, operator_request  # noqa: E402

KEYS = ("workspaces_root", "registry", "intake_dir", "sources_dir", "transfer_dir",
        "training_evidence_dirs")
ENV = {"workspaces_root": "SHEPHERD_WORKSPACES_ROOT", "registry": "SHEPHERD_REGISTRY",
       "intake_dir": "SHEPHERD_INTAKE_DIR", "sources_dir": "SHEPHERD_SOURCES_DIR",
       "transfer_dir": "SHEPHERD_TRANSFER_DIR",
       "training_evidence_dirs": "SHEPHERD_TRAINING_EVIDENCE_DIRS"}


@pytest.fixture
def dl(monkeypatch, tmp_path):
    """The panel with nothing set: no data location in the environment, a
    home of the test's own (where Create suggests its folders), no GPU job."""
    import src.webui.components.data_locations as module
    from src.api.services import data_locations as service
    from src.api.services.training_manager import RESOURCES

    for variable in ENV.values():
        monkeypatch.delenv(variable, raising=False)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

    class Idle:
        """The runner's two slots as `data_locations` reads them
        (`run_with_slots`, `busy_reason(resource)`): `busy` is the GPU slot's
        reason (a string) or each resource's (a mapping). A resource the
        runner has not is refused, as the runner refuses it (§2.7)."""

        busy = None

        def run_with_slots(self, action):
            return action(self.busy_reason)

        def busy_reason(self, resource="gpu"):
            if resource not in RESOURCES:
                raise ValueError(f"{resource!r} is not a resource of the job runner")
            if isinstance(self.busy, dict):
                return self.busy.get(resource)
            return self.busy if resource == "gpu" else None

    monkeypatch.setattr(service, "training_manager", Idle())
    return module


def _parts(module, outputs):
    """The panel's outputs by row and part (`ROW_PARTS`, `PANEL_PARTS`)."""
    rows, index = {}, 0
    for key in KEYS:
        rows[key] = {}
        for part in module.ROW_PARTS:
            rows[key][part] = outputs[index]
            index += 1
    panel = {name: outputs[index + i] for i, name in enumerate(module.PANEL_PARTS)}
    assert index + len(module.PANEL_PARTS) == len(outputs)
    return rows, panel


def _saved_file():
    return json.loads(open(os.environ[ENV_SETTINGS_FILE], encoding="utf-8").read())


def test_the_settings_page_has_the_data_locations_panel_beside_runtime_settings():
    """The page Settings is: Data locations on the left, Runtime settings on
    the right, in one row; each row's box, Check and Save; one Apply and one
    Replace for the panel; the panel read when Settings is shown. Since the
    owner's revision of D9 (2026-11-25) a third panel shares Runtime settings'
    column: Display, this browser's own choices (`runtime_settings._display_panel`),
    so Data locations keeps its share of the row."""
    from src.webui.app import create_gradio_app

    app = create_gradio_app()
    ids = {getattr(b, "elem_id", None) for b in app.blocks.values()}
    for key in KEYS:
        assert {f"dl_box_{key}", f"dl_check_{key}", f"dl_save_{key}",
                f"dl_state_{key}"} <= ids, key
    assert {"dl_create_workspaces_root", "dl_create_registry", "dl_create_intake_dir",
            "dl_apply", "dl_repair", "dl_notice", "runtime_stop"} <= ids
    cols = next(b for b in app.blocks.values() if getattr(b, "elem_id", None) == "shep-settings-cols")
    shown = [child.elem_id for child in cols.children if not isinstance(child, gr.State)]
    assert shown == ["shep-dl", "shep-settings-side"]
    pair = next(b for b in app.blocks.values() if getattr(b, "elem_id", None) == "shep-settings-pair")
    assert [child.elem_id for child in pair.children] == ["shep-settings", "shep-display"]
    tab = next(b for b in app.blocks.values()
               if isinstance(b, gr.Tab) and b.elem_id == "shep-tab-settings")
    opens = [fn for fn in app.fns.values() if (tab._id, "select") in fn.targets
             and fn.name == "_on_locations_open"]
    assert len(opens) == 1 and opens[0].queue is False


def test_a_row_reads_top_to_bottom_and_check_and_save_move_together(dl):
    """The UI sweep of 2026-11-22: each row's name and what needs it stood in
    a column beside its box and buttons (the registry's 120 characters beside
    its box at 1850 x 960: a message never shares a row with fields or
    buttons); at 390 x 844 Save wrapped alone and Check stood centred in a
    row three lines tall; a window media query (899 px) chose the narrow
    form. Now the name and its words are above the row's facts, Check and
    Save are one group that wraps whole (no window media query), and the
    panel's heading is
    the go link's focus target (``#shep-dl`` and its ``h2``, a heading that
    takes focus, no control).
    The sweep's L7 (SW-LK1): the name took a line of its own above the facts
    at every width, the right half of it empty, and Create a line of its own
    under the buttons: the four rows no longer fit the owner's window (1850 x
    960, 223 px under the panel's foot at first use). Each row's head now
    holds its name and, beside it, what is in effect and its "Advanced:
    source ›" (words and a disclosure, no field or button); Create and its
    suggestion are one more whole group of the Set-to bar, after Check and
    Save. The sweep's L7 check (C3): the rows share their columns, Create after Save where the
    bar holds a box of `SET_BOX` and its buttons, else under the box
    (`test_in_a_browser_the_rows_share_their_columns_and_a_path_reads`)."""
    from src.webui.app import create_gradio_app

    css = " ".join(dl.PAGE_CSS.split())
    assert "@media" not in css
    assert (f"{dl._PAGE} .shep-dl-row > :is(.shep-dl-head, .shep-dl-main) "
            "{ flex: 1 1 100% !important;") in css
    # The key above its box in a panel under 27em served windows under the display floor only
    # (the panel is about 700 px wide at the floor): retired. The one container query is the
    # Set-to bar's own width, where every row's box is one width (the sweep's L7, C3).
    assert not hasattr(dl, "DL_NARROW")
    assert re.findall(r"@container \(([^)]*)\)", css) == [f"min-width: {dl.SET_WIDE}"]
    assert (f'.shep-dl-field > .block {{ flex: 0 1 {dl.SET_BOX} '
            "!important; }") in css
    app = create_gradio_app()
    blocks = {getattr(b, "elem_id", None): b for b in app.blocks.values()}
    for key in KEYS:
        check, save = blocks[f"dl_check_{key}"], blocks[f"dl_save_{key}"]
        group = check.parent
        assert group is save.parent and {"shep-dl-acts", "shep-grp"} <= set(group.elem_classes)
        # A read-only row's short phrase is the last item of Check and Save's group, the words
        # after the controls they explain (`shep-beside`), beside them while one line holds
        # them, else right under them (the owner's answer 1 (b) of 2026-12-09, S-A: a group of
        # the bar of its own, it went under the box, a line below them).
        bar = group.parent
        lock = blocks[f"dl_lock_{key}"]
        assert lock.parent is group and group.children[-1] is lock
        assert "shep-beside" in lock.elem_classes
        assert blocks[f"dl_box_{key}"].parent is bar      # the box beside the group
        create = blocks[f"dl_create_{key}"].parent
        assert create.parent is bar and {"shep-dl-create", "shep-grp"} <= set(create.elem_classes)
        assert blocks[f"dl_suggest_{key}"].parent is create
        # Where Create is offered, the phrase is its group's last item, after every control it
        # names (checkpoint B's run: beside Save, it came before Create, the gate's `adjacency`).
        create_lock = blocks[f"dl_create_lock_{key}"]
        assert create.children[-1] is create_lock and "shep-beside" in create_lock.elem_classes
        facts = blocks[f"dl_state_{key}"].parent
        assert blocks[f"dl_adv_{key}"].parent is facts and "shep-dl-facts" in facts.elem_classes
        head = facts.parent
        assert "shep-dl-head" in head.elem_classes and head.parent is blocks[f"dl_row_{key}"]
        assert ["shep-dl-left" in (c.elem_classes or []) for c in head.children] == [True, False]
    head = blocks["shep-dl-hd"].value
    assert '<h2 tabindex="-1">Data locations</h2>' in head
    assert blocks["shep-dl-hd"].parent is blocks["shep-dl"]


def test_a_first_start_says_nothing_is_set_and_offers_the_suggested_folders(dl, monkeypatch):
    rows, panel = _parts(dl, dl._on_locations_open(operator_request(monkeypatch)))
    assert dl.NOTHING_SET in panel["notice"]["value"]
    assert panel["apply"]["visible"] is False and panel["repair"]["visible"] is False
    for key in ("workspaces_root", "registry", "intake_dir"):
        row = rows[key]
        assert "Not set" in row["state"]["value"], key
        assert row["create"]["visible"] is True and row["create"]["interactive"] is True
        assert row["create"]["value"] == dl.CREATE_LABEL
        assert f"~/SHEPHERD-data/{SUGGESTED[key]}" in re.sub(r"<[^>]+>", "", row["suggest"]["value"])
        assert row["box"]["interactive"] is True and row["save"]["interactive"] is True
        assert ">Set to<" in row["key"]["value"]
        assert row["lock"]["value"] == ""          # an operator: no lock, no reason
    evidence = rows["training_evidence_dirs"]
    assert dl.EVIDENCE_NONE in evidence["state"]["value"]
    assert evidence["create"]["visible"] is False
    # The variable is named only under Advanced, never in the row's facts.
    assert "SHEPHERD_REGISTRY" not in rows["registry"]["state"]["value"]
    assert "Advanced: source" in rows["registry"]["adv"]["value"]
    assert "SHEPHERD_REGISTRY" in rows["registry"]["adv"]["value"]
    # Nothing was created or saved by opening the page.
    assert not (os.path.exists(os.environ[ENV_SETTINGS_FILE])
                or os.path.exists(os.path.join(os.environ["HOME"], "SHEPHERD-data")))


def test_the_first_start_notice_says_its_state_and_keeps_the_rest_one_click_away(dl, monkeypatch):
    """The spec's B (R-LOAD: adjacent text without a control between it stays within 3 lines at
    the measure). Settings' first-use intro and notice took 4 lines (39 words): the notice's
    line added "and Settings and every other page open as usual". The notice is the one notice
    (`renderers.notice_block`): its line says the state and what it means here, and that rest
    is one click away under its "Details ›", at the end of the line. Fails on eb2d64e: the
    clause is on the line, and there is no Details."""
    _rows, panel = _parts(dl, dl._on_locations_open(operator_request(monkeypatch)))
    notice = panel["notice"]["value"]
    line = re.search(r'<div class="shep-nb-line">(.*?)<details', notice, re.S)
    assert line, notice
    words = " ".join(re.sub(r"<[^>]+>", " ", line.group(1)).split())
    assert words == f"○ {dl.NOTHING_SET} {dl.NOTHING_SET_THEN}", words
    assert "every other page" not in words
    more = re.search(r'<details class="[^"]*shep-nb-more[^"]*">(.*?)</details>', notice, re.S)
    assert more, notice
    said = " ".join(re.sub(r"<[^>]+>", " ", more.group(1)).split())
    assert said.startswith("Details ›") and "every other page open as usual" in said, said


def test_the_not_set_words_name_the_folder_settings_suggests(dl, monkeypatch):
    """T08 (first run): the pages that need a workspaces folder said "for
    example this repository's data/workspaces" while Settings offered Create
    suggested folder ~/SHEPHERD-data/workspaces: two folders for one choice.
    The words Datasets shows with no folder set (the server's own reason,
    `read_workspaces`) and setup_demo.py's refusal (which quotes them) now
    name the folder the panel offers, drawn from one statement in the config
    layer, and no other."""
    import re

    from src.webui.components.workspaces import read_workspaces

    rows, _panel = _parts(dl, dl._on_locations_open(operator_request(monkeypatch)))
    offered = re.sub(r"<[^>]+>", "", rows["workspaces_root"]["suggest"]["value"])
    assert offered == "~/SHEPHERD-data/workspaces"
    said = read_workspaces()["problem"]
    assert "No workspaces folder is set" in said
    # The same folder, in words the page's path redaction leaves whole.
    assert "SHEPHERD-data/workspaces in the service account's home folder" in said
    assert offered[len("~/"):] in said and "path outside" not in said
    assert "data/workspaces" not in said.replace("SHEPHERD-data/workspaces", "")
    assert "repository" not in said
    # The Create button makes that very folder, under this account's home.
    _parts(dl, dl._on_create("workspaces_root", operator_request(monkeypatch)))
    assert (os.path.join(os.environ["HOME"], "SHEPHERD-data", "workspaces")
            == str(server_settings.workspaces_root().value))


def test_create_makes_the_suggested_folder_on_its_click_saves_and_applies_it(dl, monkeypatch):
    request = operator_request(monkeypatch)
    rows, panel = _parts(dl, dl._on_create("registry", request))
    folder = os.path.join(os.environ["HOME"], "SHEPHERD-data", "registry")
    assert stat.S_IMODE(os.stat(folder).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(os.path.dirname(folder)).st_mode) == 0o700
    assert "Created ~/SHEPHERD-data/registry (only this account can open it)" in (
        rows["registry"]["result"]["value"])
    assert "Saved and in effect" in rows["registry"]["result"]["value"]
    assert _saved_file()["applied"]["registry"] == folder
    setting = server_settings.cohort_registry()
    assert setting.source == "saved" and str(setting.value) == os.path.realpath(folder)
    assert "Saved in Settings" in rows["registry"]["state"]["value"]
    assert rows["registry"]["create"]["visible"] is False
    # The workspaces folder is not patient-level data: the account's umask.
    _parts(dl, dl._on_create("workspaces_root", request))
    assert os.path.isdir(os.path.join(os.environ["HOME"], "SHEPHERD-data", "workspaces"))


def test_a_saved_workspaces_folder_is_listed_by_datasets_with_no_restart(dl, monkeypatch,
                                                                       tmp_path):
    """The Done-when of FL-UI-06: chosen in Settings, saved, and the server's
    own list (the one Datasets reads) has it, from the saved file alone."""
    from src.webui.components.workspaces import read_workspaces

    root = tmp_path / "data" / "workspaces"
    (root / "demo").mkdir(parents=True)
    request = operator_request(monkeypatch)
    rows, _panel = _parts(dl, dl._on_check("workspaces_root", f"  {root}  ", request))
    said = rows["workspaces_root"]["result"]["value"]
    assert "Usable" in said and str(root) in said and "1 workspace" in said
    assert not os.path.exists(os.environ[ENV_SETTINGS_FILE])  # Check saves nothing
    rows, panel = _parts(dl, dl._on_save("workspaces_root", str(root), request))
    assert "Saved and in effect" in rows["workspaces_root"]["result"]["value"]
    assert rows["workspaces_root"]["box"]["value"] == ""
    assert ">Change to<" in rows["workspaces_root"]["key"]["value"]
    assert [row["name"] for row in read_workspaces()["rows"]] == ["demo"]
    assert dl.NOTHING_SET not in panel["notice"]["value"]


def test_a_refused_value_is_not_saved_and_says_why(dl, monkeypatch, tmp_path):
    request = operator_request(monkeypatch)
    rows, _ = _parts(dl, dl._on_save("registry", "relative/dir", request))
    assert "Not saved" in rows["registry"]["result"]["value"]
    assert "not an absolute path" in rows["registry"]["result"]["value"]
    assert not os.path.exists(os.environ[ENV_SETTINGS_FILE])
    rows, _ = _parts(dl, dl._on_check("intake_dir", str(tmp_path / "missing"), request))
    assert "Not usable" in rows["intake_dir"]["result"]["value"]
    rows, _ = _parts(dl, dl._on_save("workspaces_root", "   ", request))
    assert "Nothing saved" in rows["workspaces_root"]["result"]["value"]


def test_an_environment_override_keeps_the_box_and_never_claims_the_saved_value(dl, monkeypatch,
                                                                              tmp_path):
    """Syncthing's form: the start-up setting wins and the page says so; the
    box and Save change the saved value only, which applies once the setting
    is removed. An environment-configured deployment works unchanged.

    Not applied while the setting is in place (T03 review, P2): applied, a
    command run by hand with no variable would read the saved folder while
    the service reads its own, and for the workspaces folder take another
    GPU lock. So the panel offers no Apply for it, and a start without the
    setting applies it."""
    from src.api.services import data_locations as service

    started, chosen = tmp_path / "started", tmp_path / "chosen"
    started.mkdir()
    chosen.mkdir()
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(started))
    request = operator_request(monkeypatch)
    rows, panel = _parts(dl, dl._on_save("registry", str(chosen), request))
    assert "start-up setting stays in effect" in rows["registry"]["result"]["value"]
    state = re.sub(r"<(?!/?dt)[^>]+>", "", rows["registry"]["state"]["value"])
    effect, saved = state.split(">Saved<")
    assert str(started) in effect and "Set when the service started" in effect
    assert str(chosen) in saved and dl.OVERRIDDEN in saved
    assert rows["registry"]["box"]["interactive"] is True
    assert rows["registry"]["save"]["interactive"] is True
    assert panel["apply"]["visible"] is False
    assert "Saved, not in effect yet" not in panel["notice"]["value"]
    assert server_settings.cohort_registry().value == started.resolve()
    without = {ENV_SETTINGS_FILE: os.environ[ENV_SETTINGS_FILE]}
    assert server_settings.cohort_registry(without).unset     # a hand command: unchanged
    monkeypatch.delenv("SHEPHERD_REGISTRY")
    assert service.apply_saved().applied                      # a start without it
    assert server_settings.cohort_registry().value == chosen.resolve()


def test_a_refused_value_is_never_quoted_to_a_read_only_request(dl, monkeypatch, tmp_path):
    """T03 review (P3): a relative or ``~`` value set at start was quoted in
    its row's Problem to a read-only request, since the redaction finds only
    an absolute path. Hidden, the row says it is refused in fixed words."""
    monkeypatch.setenv("SHEPHERD_REGISTRY", "clinic/MRN 0012345/registry")
    monkeypatch.setenv("SHEPHERD_INTAKE_DIR", "~/intake/Jane Doe")
    outputs = dl._on_locations_open(gradio_request(server=("192.0.2.10", 8264)))
    said = json.dumps(outputs, ensure_ascii=False)
    for given in ("clinic", "MRN", "Jane", "Doe"):
        assert given not in said, given
    rows, _ = _parts(dl, outputs)
    assert ("Results registry set when the service started is refused: an operator sees why "
            "in Settings › Data locations.") in rows["registry"]["state"]["value"]
    assert "Not usable" in rows["intake_dir"]["state"]["value"]
    operator = _parts(dl, dl._on_locations_open(operator_request(monkeypatch)))[0]
    assert "is not an absolute path" in operator["registry"]["state"]["value"]


def test_a_change_waits_while_the_old_gpu_lock_is_held_and_apply_applies_it(dl, monkeypatch,
                                                                           tmp_path):
    from src.utils.gpu_lock import LOCK_FILE_NAME, GpuLock

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    request = operator_request(monkeypatch)
    _parts(dl, dl._on_save("workspaces_root", str(old), request))
    with GpuLock(old / LOCK_FILE_NAME, job_type="training", command="by hand").acquire():
        rows, panel = _parts(dl, dl._on_save("workspaces_root", str(new), request))
        # The reason is said once, in the notice; the save's line points to it.
        assert dl.WAITS_ABOVE in rows["workspaces_root"]["result"]["value"]
        assert "Saved, not in effect yet" in rows["workspaces_root"]["state"]["value"]
        assert "Saved, not in effect yet: Workspaces folder" in panel["notice"]["value"]
        assert (f"The GPU lock {old.resolve() / LOCK_FILE_NAME} is held by a training job (by "
                "hand") in panel["notice"]["value"]
        assert panel["apply"]["visible"] is True and panel["apply"]["interactive"] is True
        assert server_settings.workspaces_root().value == old.resolve()
        rows, panel = _parts(dl, dl._on_apply_saved(request))
        assert dl.WAITS_ABOVE in panel["status"]["value"]
        assert "is held by a training job" in panel["notice"]["value"]
    rows, panel = _parts(dl, dl._on_apply_saved(request))
    assert "Applied" in panel["status"]["value"] and panel["apply"]["visible"] is False
    assert server_settings.workspaces_root().value == new.resolve()


def test_the_pending_notice_says_the_reason_apply_would_give(dl, monkeypatch, tmp_path):
    """T03 review leftover: the notice read the GPU lock only, so while this
    service's job runner held a job whose process had not taken the lock yet
    (or was stopping after it gave it back), or the backend was stopping, it
    said "press Apply" beside a Save and an Apply refused for that job. It now
    says the reason from the same check Apply makes (`data_locations.view`:
    the runner's slot, then the old values' GPU locks), in Apply's words."""
    from src.api.services import data_locations as service

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    request = operator_request(monkeypatch)
    _parts(dl, dl._on_save("workspaces_root", str(old), request))
    busy = "training is running in this service's job runner (job training-1)"
    monkeypatch.setattr(service.training_manager, "busy", busy)
    rows, panel = _parts(dl, dl._on_save("workspaces_root", str(new), request))
    said = ("Training is running in this service&#x27;s job runner (job training-1), so the "
            "change applies when it ends: press Apply then, or it applies at the next start.")
    assert said in panel["notice"]["value"], panel["notice"]["value"]
    assert "Press Apply, or it applies" not in panel["notice"]["value"]
    assert dl.WAITS_ABOVE in rows["workspaces_root"]["result"]["value"]
    rows, panel = _parts(dl, dl._on_apply_saved(request))
    assert said in panel["notice"]["value"] and dl.WAITS_ABOVE in panel["status"]["value"]
    # The route says the same reason (read-only: no path in it to hide).
    from src.utils.deployment_view import as_dict

    assert as_dict(service.view(), paths_shown=False)["pending_reason"] == said.replace(
        "&#x27;", "'")
    monkeypatch.setattr(service.training_manager, "busy", None)
    rows, panel = _parts(dl, dl._on_apply_saved(request))
    assert "Applied" in panel["status"]["value"]
    assert server_settings.workspaces_root().value == new.resolve()


def test_a_rows_outcome_is_its_own_key_in_the_apply_key_by_key(dl):
    """The lane's review, S6: an apply is key by key (`settings_store.APPLY_GATES`), and its
    outcome says which keys it applied (`applied_keys`) and why each other waits
    (`pending_reasons`), but a row's outcome line read only the apply's two booleans: given an
    apply that made another key current and left this row's waiting, the row said "Saved and
    in effect". It reads its own key: in effect, or waiting for its own reason; an apply that
    waits as a whole (the file's lock busy) names no key and says why in its message."""
    from src.api.services.data_locations import SaveAndApply
    from src.utils.settings_store import ApplyOutcome, SaveOutcome
    from src.webui.components import renderers

    saved = SaveOutcome(True, "Saved.")
    gpu = "training is running in this service's job runner (job training-1), so it applies later"
    mixed = SaveAndApply(saved, ApplyOutcome(
        True, True, "Applied: the saved data locations are now in use, but not all: …",
        ("registry",), {"workspaces_root": gpu}))
    mine = dl._outcome_words(mixed, "workspaces_root")
    assert "Saved and in effect" not in mine and "job training-1" in mine, mine
    assert dl._outcome_words(mixed, "registry") == renderers.status_mark("ok", "Saved and in effect")
    whole = SaveAndApply(saved, ApplyOutcome(
        False, True, "Saved, not applied yet: the settings file is busy, press Apply again."))
    assert "the settings file is busy" in dl._outcome_words(whole, "workspaces_root")
    # A save with nothing more to say: no line, the act said by a toast (`_saved_line`).
    assert dl._outcome_words(SaveAndApply(saved, None), "registry") is None


def test_an_unreadable_file_has_one_notice_and_replace_keeps_a_copy(dl, monkeypatch, tmp_path):
    path = os.environ[ENV_SETTINGS_FILE]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("{not json")
    request = operator_request(monkeypatch)
    rows, panel = _parts(dl, dl._on_locations_open(request))
    assert dl.UNREADABLE in panel["notice"]["value"] and path in panel["notice"]["value"]
    assert panel["repair"]["visible"] is True and panel["repair"]["value"] == dl.REPAIR_LABEL
    for key in KEYS:
        assert rows[key]["save"]["interactive"] is False, key
        assert rows[key]["create"]["visible"] is False, key
        # Said once, in the notice; the rows say only that it is unknown.
        assert "cannot be read (" not in rows[key]["state"]["value"], key
    assert dl.UNKNOWN in rows["workspaces_root"]["state"]["value"]
    rows, panel = _parts(dl, dl._on_replace_unreadable(request))
    assert "renamed to" in panel["status"]["value"]
    kept = [name for name in os.listdir(os.path.dirname(path)) if ".unreadable-" in name]
    assert len(kept) == 1
    assert open(os.path.join(os.path.dirname(path), kept[0])).read() == "{not json"
    assert rows["registry"]["save"]["interactive"] is True
    assert dl.NOTHING_SET in panel["notice"]["value"]


@pytest.mark.parametrize("errno_name, step", [
    ("EMFILE", "Ask the administrator to check the open-file limit, then try again."),
    ("EIO", "Ask the administrator to check the service log for the cause, then try again."),
    ("EACCES", "Ask the administrator to check the file's permissions, then try again."),
])
def test_a_read_the_system_refuses_has_its_class_in_the_notice_and_no_replace(
        dl, monkeypatch, tmp_path, errno_name, step):
    """BACKLOG 120 (Codex's review of 2026-12-19, CHECKS §1): the notice said the system's
    text, "The saved settings file <path> cannot be read (OSError: <strerror>). It cannot be
    opened: correct its permissions or the disk where it is. …", under "Save is off until
    the file is replaced", for a shortage of open files too. The notice says the class's
    words and its next step for the administrator, Save is off until the server can read
    the file, nothing offers to replace it, a read-only viewer reads no path and no text of
    the system's, and the next read, the cause gone, is the file's, from the same file."""
    import errno
    import html

    from tests.fixtures.refused_reads import RefusedReads, identity

    marker = f"S120_SYNTHETIC_PAGE_{errno_name}"
    root = tmp_path / "ws-saved"
    root.mkdir()
    path = os.environ[ENV_SETTINGS_FILE]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"format": "shepherd-deployment-settings/1",
                   "applied": {"workspaces_root": str(root)},
                   "saved": {"workspaces_root": str(root)}}, handle)
    before = identity(path)
    refused = RefusedReads(monkeypatch, path, getattr(errno, errno_name), marker)
    request = operator_request(monkeypatch)
    rows, panel = _parts(dl, dl._on_locations_open(request))
    notice = panel["notice"]["value"]
    assert marker not in json.dumps([rows, panel], default=str), "never the system's text"
    words = {"EMFILE": "the server has too many open files",
             "EIO": "the system could not read it",
             "EACCES": "permission to read it is denied"}[errno_name]
    assert ("Settings file cannot be read: the folders saved in it are unknown and not used. "
            "Save is off until the server can read it. Folders set when the service started "
            "still apply.") in notice
    assert html.escape(f"The saved settings file {path} cannot be read ({words}). {step}",
                       quote=True) in notice
    assert "replaced" not in notice and "permissions or the disk" not in notice
    assert panel["repair"]["visible"] is False
    assert all(rows[key]["save"]["interactive"] is False for key in KEYS)
    monkeypatch.delenv("SHEPHERD_DEPLOYMENT_MODE", raising=False)
    hidden = _parts(dl, dl._on_locations_open(gradio_request()))
    said = {"operator": json.dumps([rows, panel], default=str),
            "read-only": json.dumps(hidden, default=str)}
    assert [access for access, text in said.items()
            if marker in text or "Errno" in text or "OSError" in text] == []
    assert path not in said["read-only"]
    refused.armed = False
    rows, panel = _parts(dl, dl._on_locations_open(operator_request(monkeypatch)))
    assert "cannot be read" not in panel["notice"]["value"]
    assert str(root.resolve()) in re.sub(r"<[^>]+>", "", rows["workspaces_root"]["state"]["value"])
    assert identity(path) == before


def _saved_folders(tmp_path) -> tuple:
    """The workspaces and source files folders saved and applied in Settings, the settings
    file just written by a new inode (a cold cache, as Settings' Save leaves it)."""
    from tests.fixtures.refused_reads import rewrite

    folders = {"workspaces_root": tmp_path / "ws-saved", "sources_dir": tmp_path / "src-saved"}
    for folder in folders.values():
        folder.mkdir()
    path = os.environ[ENV_SETTINGS_FILE]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    values = {key: str(folder) for key, folder in folders.items()}
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"format": "shepherd-deployment-settings/1", "applied": values,
                   "saved": values}, handle)
    rewrite(path)
    return path, folders


@pytest.mark.parametrize("errno_name, words, step", [
    ("EMFILE", "the server has too many open files", "check the open-file limit"),
    ("EIO", "the system could not read it", "check the service log for the cause"),
    ("EACCES", "permission to read it is denied", "check the file's permissions"),
])
def test_a_check_whose_folders_kept_apart_are_not_known_cannot_be_checked(
        dl, monkeypatch, tmp_path, errno_name, words, step):
    """BACKLOG 120, fix round 1, F1: with the workspaces folder saved in Settings and the
    settings file's read refused, Check of a source files folder inside it said "● Usable",
    comparing it with no folder saved, though the Save after it is refused and, with the
    file read, the same Check says "Not usable". It says the folder cannot be checked, in
    the read's class and next step, never the system's text; the cause gone, the rule's
    own answer."""
    import errno
    import html

    from tests.fixtures.refused_reads import RefusedReads

    marker = f"S120_SYNTHETIC_CHECK_{errno_name}"
    path, folders = _saved_folders(tmp_path)
    inside = folders["workspaces_root"] / "in-src"
    inside.mkdir()
    refused = RefusedReads(monkeypatch, path, getattr(errno, errno_name), marker)
    request = operator_request(monkeypatch)

    def result() -> str:
        rows, _ = _parts(dl, dl._on_check("sources_dir", str(inside), request))
        return " ".join(html.unescape(re.sub(r"<[^>]+>", "", rows["sources_dir"]["result"][
            "value"])).replace("\xa0", " ").split())

    said = result()
    assert "Usable" not in said and marker not in said and "Errno" not in said
    assert said.startswith(
        f"○ Cannot be checked: The saved settings file {path} cannot be read ({words}): the "
        "workspaces folder saved in it is not known."), said
    assert step in said
    refused.armed = False
    said = result()
    assert said.startswith(f"✕ Not usable: the source files folder {inside.resolve()} lies "
                           "inside the workspaces folder"), said


@pytest.mark.parametrize("errno_name", ["EMFILE", "EIO"])
def test_one_open_of_the_panel_reads_the_settings_file_once(dl, monkeypatch, tmp_path,
                                                            errno_name):
    """BACKLOG 120, fix round 1, F3: a refused read of the settings file is no longer
    cached, and the panel read the file once for its notice and again for each row, so a
    fault that cleared within one open drew "✕ Settings file cannot be read: … Save is
    off …" above rows "In effect <the saved folder>". One open is one reading: the notice
    and every row agree; the next open reads the file again."""
    import errno

    from tests.fixtures.refused_reads import RefusedReads

    path, folders = _saved_folders(tmp_path)
    refused = RefusedReads(monkeypatch, path, getattr(errno, errno_name),
                           f"S120_SYNTHETIC_ONCE_{errno_name}", shots=1)
    rows, panel = _parts(dl, dl._on_locations_open(operator_request(monkeypatch)))
    assert refused.hits == 1 and not refused.armed
    assert "Settings file cannot be read" in panel["notice"]["value"]
    states = {key: re.sub(r"<[^>]+>", "", rows[key]["state"]["value"]) for key in KEYS}
    assert [key for key, state in states.items()
            if any(str(folder.resolve()) in state for folder in folders.values())] == []
    assert all("Unknown: the settings file cannot be read" in states[key]
               for key in folders), states
    rows, panel = _parts(dl, dl._on_locations_open(operator_request(monkeypatch)))
    assert "cannot be read" not in panel["notice"]["value"]
    assert str(folders["sources_dir"].resolve()) in re.sub(r"<[^>]+>", "", rows["sources_dir"][
        "state"]["value"])


def test_a_read_only_request_sees_no_path_and_every_control_locked(dl, monkeypatch, tmp_path):
    """Read-only: what is set and from where stay; no path, no problem text
    naming one; every box and button off with the lock; D8's reason once,
    and each row's short phrase (`ROW_LOCKED`) beside its locked buttons."""
    root, registry = tmp_path / "ws-secret", tmp_path / "reg-secret"
    root.mkdir()
    registry.mkdir()
    request = operator_request(monkeypatch)
    _parts(dl, dl._on_save("workspaces_root", str(root), request))
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))
    refused = gradio_request(server=("192.0.2.10", 8264))
    outputs = dl._on_locations_open(refused)
    said = json.dumps(outputs, ensure_ascii=False)
    assert str(tmp_path) not in said and "secret" not in said
    rows, panel = _parts(dl, outputs)
    assert dl.PATHS_OPERATOR_ONLY in panel["notice"]["value"]
    assert dl.PATH_HIDDEN in rows["workspaces_root"]["state"]["value"]
    assert "Saved in Settings" in rows["workspaces_root"]["state"]["value"]
    assert "Set when the service started" in rows["registry"]["state"]["value"]
    for key in KEYS:
        row = rows[key]
        assert row["box"]["interactive"] is False and row["box"]["value"] == ""
        for part, label in (("check", dl.CHECK_LABEL), ("save", dl.SAVE_LABEL)):
            assert (row[part]["value"], row[part]["interactive"]) == (f"🔒 {label}", False)
        # Its one phrase, naming the row's controls it dims (beside Check and Save on a row with
        # nothing set, beside its locked Change… on a set one).
        here = row["key"]["value"] + row["lock"]["value"] + row["create_lock"]["value"]
        assert here.count(dl.ROW_LOCKED) == 1 and f'data-for="dl_box_{key} ' in here, (key, row)
        # After Create where it is offered, else after Check and Save.
        assert bool(row["create_lock"]["value"]) == (row["create"]["visible"] is True), (key, row)
    assert rows["intake_dir"]["create"]["value"] == f"🔒 {dl.CREATE_LABEL}"
    # Cancel puts back what the panel set in the box: for a refused request, nothing.
    _parts(dl, dl._on_save("training_evidence_dirs", str(root), request))
    assert dl._on_cancel("training_evidence_dirs", request)[0]["value"] == str(root)
    assert str(tmp_path) not in json.dumps(dl._on_cancel("training_evidence_dirs", refused))
    # Each act checks its own request: refused, nothing read or written.
    before = _saved_file()
    for act in (lambda: dl._on_save("workspaces_root", str(registry), refused),
                lambda: dl._on_check("workspaces_root", str(registry), refused),
                lambda: dl._on_create("intake_dir", refused),
                lambda: dl._on_apply_saved(refused),
                lambda: dl._on_replace_unreadable(refused)):
        assert "Refused: " in json.dumps(act(), ensure_ascii=False)
    assert _saved_file() == before
    assert not os.path.exists(os.path.join(os.environ["HOME"], "SHEPHERD-data"))


def _buttons(html: str) -> list:
    """Each ``<button>`` of `html`: its attributes and its words."""
    from html.parser import HTMLParser

    class Buttons(HTMLParser):
        def __init__(self):
            super().__init__()
            self.found, self.open = [], None

        def handle_starttag(self, tag, attrs):
            if tag == "button":
                self.open = {"attrs": {k: v or "" for k, v in attrs}, "text": ""}
                self.found.append(self.open)

        def handle_endtag(self, tag):
            if tag == "button":
                self.open = None

        def handle_data(self, data):
            if self.open is not None:
                self.open["text"] += data

    parser = Buttons()
    parser.feed(html)
    return parser.found


def _kept_as(html: str) -> str:
    found = re.search(r'data-keep="([^"]+)"', html)
    return found.group(1) if found else ""


def test_a_set_row_shows_change_and_an_unset_row_its_box(dl, monkeypatch, tmp_path):
    """The owner's "Set to / Change to" decision of 2026-11-24: the function is kept (the only
    GUI way to change each location: type a path, Check, Save), but not as an always-open box
    on every row. A row with nothing set keeps its box open, the next step; a set row shows its
    value and, in the box's place, "Change…": a button that opens the row's box (its
    ``aria-expanded`` and ``aria-controls`` name the "Change to" key it shows, inside its own
    HTML, so the shared keeper holds it open across the panel's redraws), and Cancel to close
    it. A read-only viewer sees the value and a locked "🔒 Change…" with the d8 phrase. Each
    row's one phrase names every control of that row it dims (``data-for``: box, Check, Save,
    then Change… or Create where offered), so each is described by it (S1-check S1C-7: the four
    phrases named none, and 12 locked controls had no description). Fails before: every row
    drew its box, and no row a Change…."""
    root, registry, other = tmp_path / "ws", tmp_path / "registry", tmp_path / "other"
    for folder in (root, registry, other):
        folder.mkdir()
    request = operator_request(monkeypatch)
    _parts(dl, dl._on_save("workspaces_root", str(root), request))   # saved in Settings
    monkeypatch.setenv(ENV["registry"], str(registry))                # set when the service started
    rows, _panel = _parts(dl, dl._on_locations_open(request))
    set_rows, unset_rows = ("workspaces_root", "registry"), ("intake_dir", "training_evidence_dirs")
    css = " ".join(dl.PAGE_CSS.split())
    # A closed Change… stands in its box's place: the row's box and buttons are not drawn.
    assert (f'{dl._PAGE} .shep-dl-set:has(.shep-dl-change:not([aria-expanded="true"])) '
            "> .shep-dl-field { display: none !important; }") in css
    for key in set_rows:
        row = rows[key]
        (change,) = _buttons(row["key"]["value"])
        attrs = change["attrs"]
        assert change["text"] == dl.CHANGE_LABEL and "disabled" not in attrs, (key, change)
        assert attrs["id"] == f"dl_change_{key}" and "shep-dl-change" in attrs["class"]
        assert attrs["aria-expanded"] == "false", (key, attrs)
        shown = re.search(rf'<span[^>]*id="{attrs["aria-controls"]}"[^>]*>([^<]*)</span>',
                          row["key"]["value"])
        assert shown and shown.group(1) == "Change to" and " hidden" in shown.group(0), (key, row)
        assert row["box"]["interactive"] is True and row["check"]["interactive"] is True
        assert row["cancel"]["visible"] is True
        assert row["lock"]["value"] == "" and row["create"]["visible"] is False
    for key in unset_rows:
        row = rows[key]
        assert _buttons(row["key"]["value"]) == [] and ">Set to<" in row["key"]["value"], key
        assert row["cancel"]["visible"] is False and row["box"]["interactive"] is True
    # A Save that changes the row's value draws its Change… as another one (`renderers.keep_as`:
    # the keeper keeps it open only while the row says the same), so the box closes on it; any
    # other act leaves it as the reader left it.
    kept = _kept_as(rows["workspaces_root"]["key"]["value"])
    saved = _parts(dl, dl._on_save("workspaces_root", str(other), request))[0]
    assert kept and _kept_as(saved["workspaces_root"]["key"]["value"]) not in ("", kept)
    checked = _parts(dl, dl._on_check("registry", "", request))[0]
    assert _kept_as(checked["workspaces_root"]["key"]["value"]) == _kept_as(
        saved["workspaces_root"]["key"]["value"])
    # Read-only: the value, a locked Change…, and each row's one phrase naming what it dims.
    hidden = _parts(dl, dl._on_locations_open(gradio_request(server=("192.0.2.10", 8264))))[0]
    for key in KEYS:
        row = hidden[key]
        buttons = _buttons(row["key"]["value"] + row["lock"]["value"] + row["create_lock"]["value"])
        phrases = [b for b in buttons if "shep-why" in b["attrs"].get("class", "")]
        assert [p["text"] for p in phrases] == [dl.ROW_LOCKED], (key, buttons)
        named = phrases[0]["attrs"]["data-for"].split()
        assert named[:3] == [f"dl_box_{key}", f"dl_check_{key}", f"dl_save_{key}"], (key, named)
        if key in set_rows:
            (change,) = [b for b in buttons if "shep-dl-change" in b["attrs"].get("class", "")]
            assert change["text"] == f"🔒 {dl.CHANGE_LABEL}" and "disabled" in change["attrs"]
            assert "aria-expanded" not in change["attrs"] and row["lock"]["value"] == ""
            assert named[3:] == [f"dl_change_{key}"], (key, named)
        else:
            assert "shep-dl-change" not in row["key"]["value"] and ">Set to<" in row["key"]["value"]
            assert named[3:] == ([f"dl_create_{key}"] if row["create"]["visible"] else []), (key, named)
        assert row["cancel"]["visible"] is False, key
    assert hidden["intake_dir"]["create"]["visible"] is True       # Create offered, and named


def _cells_text(html: str) -> dict:
    """A summary list's values as text, by key, read from the HTML alone (no
    style sheet): the text nodes as they come, a ``<br>`` a line break, as
    find-in-page, a copy and a screen reader read them; spaces collapsed."""
    from html.parser import HTMLParser

    class Cells(HTMLParser):
        def __init__(self):
            super().__init__()
            self.cells, self.key, self.cell, self.text = {}, None, None, []

        def handle_starttag(self, tag, attrs):
            if tag in ("dt", "dd"):
                self.cell, self.text = tag, []
            elif tag == "br":
                self.text.append("\n")

        def handle_endtag(self, tag):
            if tag == "dt":
                self.key = "".join(self.text).strip()
            elif tag == "dd":
                lines = "".join(self.text).split("\n")
                self.cells[self.key] = "\n".join(" ".join(line.split()) for line in lines)
            if tag in ("dt", "dd"):
                self.cell = None

        def handle_data(self, data):
            if self.cell:
                self.text.append(data)

    parser = Cells()
    parser.feed(html)
    return parser.cells


def test_the_value_in_effect_and_its_source_read_as_two_facts(dl, monkeypatch, tmp_path):
    """T08 flow (T08-flow-10): the In effect cell joined the path's span and
    its source's with nothing between them, the gap on screen being the
    path's CSS margin, so its text read "…/existing-wsrootSaved in
    Settings" and "…/ws-overrideSet when the service started" to a copy,
    find-in-page and a screen reader. Read from the HTML alone, the value
    in effect (a path, a list of them, a refused value, a hidden one) and its
    source are two facts; the Saved row's value and its mark are too."""
    root, registry, chosen = tmp_path / "ws-root", tmp_path / "ws-registry", tmp_path / "chosen"
    for folder in (root, registry, chosen):
        folder.mkdir()
    evidence = [tmp_path / "ev-a", tmp_path / "ev-b"]
    for folder in evidence:
        folder.mkdir()
    request = operator_request(monkeypatch)
    _parts(dl, dl._on_save("workspaces_root", str(root), request))
    _parts(dl, dl._on_save("registry", str(chosen), request))
    monkeypatch.setenv("SHEPHERD_REGISTRY", str(registry))
    monkeypatch.setenv("SHEPHERD_INTAKE_DIR", str(tmp_path / "gone"))
    monkeypatch.setenv("SHEPHERD_TRAINING_EVIDENCE_DIRS", os.pathsep.join(map(str, evidence)))
    rows, _ = _parts(dl, dl._on_locations_open(request))
    cells = {key: _cells_text(rows[key]["state"]["value"]) for key in KEYS}
    saved, started = "Saved in Settings", "Set when the service started"
    # After a path its source starts a line of its own (the sweep's L7, D13: it ran on after the
    # path's last line at 1080 x 1920); after words it follows on their line.
    assert cells["workspaces_root"]["In effect"] == f"{root.resolve()}\n{saved}"
    assert cells["registry"]["In effect"] == f"{registry.resolve()}\n{started}"
    assert cells["registry"]["Saved"] == f"{chosen}\n{dl.OVERRIDDEN}"
    assert cells["intake_dir"]["In effect"].endswith(f"Not usable {tmp_path / 'gone'}\n{started}")
    assert cells["training_evidence_dirs"]["In effect"] == (
        f"{evidence[0].resolve()}\n{evidence[1].resolve()}\n{started}")
    hidden = _parts(dl, dl._on_locations_open(gradio_request(server=("192.0.2.10", 8264))))[0]
    assert _cells_text(hidden["workspaces_root"]["state"]["value"])["In effect"] == (
        f"{dl.PATH_HIDDEN} {saved}")


def test_a_checked_empty_folder_says_its_state_then_where_its_contents_appear(dl, tmp_path):
    """The owner's decision of 2026-11-24 on "(no workspace yet…)": Check's answer for an empty
    folder put its state in a parenthesis after the path ("(no workspace yet: Datasets lists
    each one built in it)"). Now the answer's first line says the folder is usable, and a line
    of its own says what it holds, then, while it holds nothing, where its contents will
    appear: no parenthesis, a state and a next step, the same shape for the registry and the
    import folder. A folder that holds something says how much, with no next step. Fails on
    9adb3c4: the parenthesis. (Since the Datasets round, 2026-11-29, the GUI builds a
    workspace, so these words no longer have to name no builder: that check is retired with
    `HOLDS`' old reason, INTERFACE_SPEC §5.2. And since that round's import flow, 2026-11-29,
    a version is imported, and a case file placed in the import folder offered, in Datasets ›
    Evaluation data: the words named Research › Test and Test › Import, the retired drawer,
    §5.8.) The source files folder answers the same way since stage G2, 2026-11-29: it held
    no `HOLDS` entry, so an empty one said nothing of what it holds or where its files
    appear."""
    from html.parser import HTMLParser

    class Lines(HTMLParser):
        """The answer's block elements, as their words."""

        def __init__(self):
            super().__init__()
            self.lines, self.depth = [], 0

        def handle_starttag(self, tag, attrs):
            if tag in ("p", "div"):
                self.lines.append({"class": dict(attrs).get("class", ""), "text": ""})

        def handle_data(self, data):
            if self.lines:
                self.lines[-1]["text"] += data

    places = {"workspaces_root": "Datasets", "registry": "Datasets › Evaluation data",
              "intake_dir": "Datasets › Evaluation data", "sources_dir": "Datasets › Sources"}
    for key, place in places.items():
        folder = tmp_path / f"empty-{key}"
        folder.mkdir(mode=0o700)
        said = dl.check_words(key, str(folder))
        parser = Lines()
        parser.feed(said)
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", said))
        assert "(" not in text and ")" not in text, (key, text)
        assert [" ".join(line["text"].split()) for line in parser.lines][:1] == [
            f"● Usable {folder}"], (key, parser.lines)
        holds = [line for line in parser.lines if "shep-dl-holds" in line["class"]]
        assert len(holds) == 1, (key, parser.lines)
        state, _, step = " ".join(holds[0]["text"].split()).partition(". ")
        assert state.startswith("Holds no ") and step.endswith(f"appears in {place}."), (key, holds)
    (tmp_path / "full" / "demo").mkdir(parents=True)
    said = dl.check_words("workspaces_root", str(tmp_path / "full"))
    holds = re.findall(r'<p class="shep-dl-holds">(.*?)</p>', said)
    assert holds == ["Holds 1 workspace."], said


def test_a_checked_transfer_folder_says_its_packages_and_whether_it_is_the_server_s_disk(
        dl, monkeypatch, tmp_path):
    """The package round (2026-12-01, E.11, D.2; lane P4): Check of the transfer folder says
    what it holds by the server's own list of packages (`server_lists.list_packages`), and
    while it holds none, where they appear; a line under it warns, never refuses, when the
    folder is on the server's own disk (the device of ``/`` or of the workspaces root,
    `packages.folder_facts`), and says nothing for a drive."""
    import hashlib
    import html

    import src.api.services.packages as packages
    from src.kg import package_format as pf

    drive = tmp_path / "drive"
    drive.mkdir()

    def lines(said):
        """Each block's words, entities read and every space one space."""
        return [" ".join(html.unescape(re.sub(r"<[^>]+>", " ", part)).split())
                for part in re.findall(r"<(?:p|div)[^>]*>(.*?)</(?:p|div)>", said)]

    monkeypatch.setattr(packages, "own_disk", lambda folder, root: False)
    said = dl.check_words("transfer_dir", str(drive))
    assert lines(said)[1:] == ["Holds no package yet. Each package written here or brought on "
                               "a drive is offered by Import package\u2026 in "
                               "Datasets \u203a Workspaces."], said
    files = {path: path.encode() for path in pf.workspace_paths(build_record=False,
                                                               fixture=False)}
    digest = {path: hashlib.sha256(data).hexdigest() for path, data in files.items()}

    def package(name):
        for path, data in files.items():
            (drive / name / path).parent.mkdir(parents=True, exist_ok=True)
            (drive / name / path).write_bytes(data)
        (drive / name / pf.MANIFEST_NAME).write_bytes(pf.encode_manifest(pf.Manifest(
            created_at="2026-12-01T09:30:00Z", contents="workspace", revision=None, dirty=None,
            exporter_job_id="package_export-20261201-093000-abcdef", workspace_name="demo",
            fingerprint=digest["workspace/split_manifest.json"], gene_fixture=False,
            built_at=None, model=None, runs=(), sources=(), lineage=(), results=None,
            members=tuple(pf.Member(path, len(data), digest[path])
                          for path, data in sorted(files.items())))))

    for name in ("demo-20261201", "demo-20261202"):
        package(name)
    (drive / "photos").mkdir()
    assert lines(dl.check_words("transfer_dir", str(drive)))[1:] == ["Holds 2 packages."]
    monkeypatch.setattr(packages, "own_disk", lambda folder, root: True)
    said = dl.check_words("transfer_dir", str(drive))
    assert lines(said)[1:] == ["Holds 2 packages.", f"\u25b2 {dl.OWN_DISK}"], said
    assert dl.OWN_DISK == "On this server's own disk: no drive is mounted there."
    assert dl.own_disk_words("sources_dir", drive) is None
    # Review P4-R2: past the packages the list judges (`server_lists.MAX_PACKAGES`), the
    # rest counted in `Listing.more`, the line counts every package in the folder.
    from src.api.services.server_lists import MAX_PACKAGES, list_packages

    for index in range(MAX_PACKAGES + 3):
        package(f"more-{index:03d}")
    listing = list_packages(environ={"SHEPHERD_TRANSFER_DIR": str(drive)})
    assert (len(listing.items), listing.more) == (MAX_PACKAGES, 5)
    assert dl.holds_words("transfer_dir", drive) == (f"Holds {MAX_PACKAGES + 5} packages.", None)


#: The roles `_kept_sources` keeps, each with its synthetic file (`tests/fixtures/sources`), in
#: the order the store lists them (`kg_sources.SOURCE_ROLES`).
KEPT_SOURCES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa"}


def _kept_sources(root):
    """A source files folder holding an HPO, a MONDO and a disease annotations file, each
    kept by the store's own publish with a receipt that says it is ready to build."""
    import hashlib
    from pathlib import Path

    from src.kg import source_store

    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "sources"
    root.mkdir()
    for role, name in KEPT_SOURCES.items():
        data = (fixtures / name).read_bytes()
        staged = root / f".stage-{role}"
        staged.write_bytes(data)
        source_store.publish(root, role, staged, source_store.Receipt(
            role=role, sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data),
            filename=source_store.canonical_name(role, "obo" if role in ("hpo", "mondo")
                                                 else None),
            declared_version=None, verification="buildable", method="server_file",
            locator=name, resolved=(), counts={"rows": 1}, acquired_at="2026-12-20T00:00:00Z",
            job_id="sources-20261220-000000-abcdef"))


@pytest.mark.parametrize("stage", ["folder", "folder_check"])
@pytest.mark.parametrize("errno_name", sorted(["EMFILE", "ENFILE", "EIO", "EACCES", "EPERM"]))
def test_a_checked_source_files_folder_whose_role_folders_the_system_refuses_never_counts_them(
        dl, monkeypatch, tmp_path, caplog, stage, errno_name):
    """**N3 fix round 2, N1** (BACKLOG 122; the probe of wt/n3's head 4f878690, 2026-12-20):
    since fix round 1 a role's folder the system refused to list or check is named in
    `Listing.unread`, not in the list's problem, and Check's Holds line (`holds_words`) read
    the items and the problem only. So a folder whose every role folder was refused said
    "Holds no source file yet. Each file got or added appears in Datasets › Sources." (real
    descriptor exhaustion too), and one with one role refused "Holds 2 source files.", the
    third not said; before fix round 1 the line said the folder "cannot be listed". Now the
    line says each refused folder at its stage, in the class's words, then the class's step
    once, after "Holds at least <n> …" while some files are listed, never a count of the
    folder, a "no file yet" or a step that does not apply; never the system's text; the
    service log has each read once, with the exception; the next Check, the fault gone,
    counts them all."""
    import errno
    import logging
    from html import unescape
    from pathlib import Path

    from src.config.system_refusals import NEXT_STEP, words
    from tests.fixtures.refused_reads import CLASSES

    root = tmp_path / "sources"
    _kept_sources(root)
    marker = f"N3_HOLDS_{stage}_{errno_name}"
    code = getattr(errno, errno_name)
    refused: set = set()
    real_iterdir, real_stat = Path.iterdir, Path.stat

    def listed(path):
        if stage == "folder" and path in refused:
            raise OSError(code, marker, str(path))
        return real_iterdir(path)

    def stated(path, *args, **kwargs):
        if stage == "folder_check" and path in refused:
            raise OSError(code, marker, str(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "iterdir", listed)
    monkeypatch.setattr(Path, "stat", stated)
    verb, at = {"folder": ("list", "cannot be listed"),
                "folder_check": ("check", "cannot be checked")}[stage]
    said, step = words(CLASSES[errno_name], verb), NEXT_STEP[CLASSES[errno_name]]

    def holds() -> str:
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            answer = dl.check_words("sources_dir", str(root))
        assert [text for text in (marker, "Errno", "OSError") if text in answer] == [], answer
        [line] = re.findall(r'<p class="shep-dl-holds">(.*?)</p>', answer)
        logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
        assert len(logged) == len(refused), [rec.getMessage() for rec in caplog.records]
        assert all(str(rec.exc_info[1].filename) in rec.getMessage() for rec in logged)
        return unescape(" ".join(line.split()))

    refused.add(root / "hpo")
    assert holds() == f"Holds at least 2 source files: {root / 'hpo'} {at} ({said}). {step}"
    assert dl.holds_words("sources_dir", root)[1] == step
    refused.update(root / role for role in KEPT_SOURCES)
    assert holds() == ("Its contents cannot be listed: "
                       + "; ".join(f"{root / role} {at} ({said})" for role in KEPT_SOURCES)
                       + f". {step}")
    refused.clear()
    assert holds() == "Holds 3 source files."


@pytest.mark.parametrize("stage", ["receipt", "listing", "check", "digest_check"])
@pytest.mark.parametrize("errno_name", sorted(["EMFILE", "ENFILE", "EIO", "EACCES", "EPERM"]))
def test_a_checked_source_files_folder_says_a_kept_file_whose_own_read_the_system_refuses(
        dl, monkeypatch, tmp_path, caplog, stage, errno_name):
    """**N3 fix round 5, P4-4** (BACKLOG 122; the probe of wt/n3's head 893de11f): Check's
    Holds line (`holds_words`) read the role folders the system refused (`Listing.unread`,
    N1) and counted the files, so a kept HPO file whose own read was refused (its receipt's
    read, its digest folder's listing or check, the file's check; `SourceItem.refused`) said
    "Holds 3 source files." and nothing of the refusal. Now it is said as N1 says a refused
    role folder: "Holds at least 3 source files: <that read, at its stage, in the class's
    words>." and the class's step; never the system's text; each read logged once; the next
    Check, the fault gone, says "Holds 3 source files."."""
    import errno
    import logging
    from html import unescape
    from pathlib import Path

    from src.config.system_refusals import NEXT_STEP, words
    from tests.fixtures.refused_reads import CLASSES

    root = tmp_path / "sources"
    _kept_sources(root)
    directory = next((root / "hpo").iterdir())
    [receipt] = directory.glob("receipt-*.json")
    kept = directory / "hp.obo"
    marker = f"N3R5_HOLDS_{stage}_{errno_name}"
    code, refused = getattr(errno, errno_name), CLASSES[errno_name]
    armed = {"on": True}
    real = {"open": Path.open, "iterdir": Path.iterdir, "lstat": Path.lstat, "stat": Path.stat}

    def fault(path, at):
        if armed["on"] and stage == at[0] and path == at[1]:
            raise OSError(code, marker, str(path))

    def opened(path, *args, **kwargs):
        fault(path, ("receipt", receipt))
        return real["open"](path, *args, **kwargs)

    def listed(path):
        fault(path, ("listing", directory))
        return real["iterdir"](path)

    def checked(path):
        fault(path, ("check", kept))
        return real["lstat"](path)

    def stated(path, *args, **kwargs):
        fault(path, ("digest_check", directory))
        return real["stat"](path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(Path, "iterdir", listed)
    monkeypatch.setattr(Path, "lstat", checked)
    monkeypatch.setattr(Path, "stat", stated)
    verb = {"receipt": "read", "listing": "list", "check": "check", "digest_check": "check"}[stage]
    said = words(refused, verb)
    head = {"receipt": f"the receipt {receipt.name} cannot be read ({said})",
            "listing": f"{directory} cannot be listed ({said})",
            "check": f"{kept.name} cannot be checked ({said})",
            "digest_check": f"{directory} cannot be checked ({said})"}[stage]
    with caplog.at_level(logging.WARNING):
        answer = dl.check_words("sources_dir", str(root))
    logged = [rec for rec in caplog.records if rec.exc_info and marker in str(rec.exc_info[1])]
    assert len(logged) == 1, [rec.getMessage() for rec in caplog.records]
    assert [text for text in (marker, "Errno", "OSError") if text in answer] == [], answer
    [line] = re.findall(r'<p class="shep-dl-holds">(.*?)</p>', answer)
    assert unescape(" ".join(line.split())) == (f"Holds at least 3 source files: {head}. "
                                                f"{NEXT_STEP[refused]}"), line
    assert dl.holds_words("sources_dir", root) == (f"Holds at least 3 source files: {head}.",
                                                   NEXT_STEP[refused])
    armed["on"] = False
    assert dl.holds_words("sources_dir", root) == ("Holds 3 source files.", None)


def test_a_checked_source_files_folder_with_no_free_descriptor_says_so_never_no_file_yet(
        dl, tmp_path):
    """**N3 fix round 2, N1, under real descriptor exhaustion** (the probe's
    starved_holds.py, k = 0): every role folder's listing is refused (EMFILE), and Check's
    Holds line said "Holds no source file yet." with the step "Each file got or added appears
    in Datasets › Sources."; it says the folders cannot be listed (the server has too many
    open files) and the administrator's step, and once descriptors are free, the count."""
    import sys

    from src.config.system_refusals import NEXT_STEP, OPEN_FILES
    from tests.fixtures.refused_reads import NoFreeDescriptors

    if not sys.platform.startswith("linux"):
        pytest.skip("RLIMIT_NOFILE and /proc/self/fd")
    root = tmp_path / "sources"
    _kept_sources(root)
    assert dl.holds_words("sources_dir", root) == ("Holds 3 source files.", None)
    with NoFreeDescriptors():
        state, step = dl.holds_words("sources_dir", root)
    assert state == ("Its contents cannot be listed: "
                     + "; ".join(f"{root / role} cannot be listed (the server has too many open "
                                 "files)" for role in KEPT_SOURCES) + "."), state
    assert step == NEXT_STEP[OPEN_FILES]
    assert dl.holds_words("sources_dir", root) == ("Holds 3 source files.", None)


@pytest.mark.parametrize("pair, folder", [(("EIO", "EACCES"), None),
                                           (("EMFILE", "EACCES"), None),
                                           (("EIO", "EIO"), None),
                                           (("EIO", "EACCES"), "EACCES")],
                         ids=["EIO+EACCES", "EMFILE+EACCES", "EIO+EIO", "mondo-folder+EIO+EACCES"])
def test_a_checked_source_files_folder_says_two_refused_receipts_of_one_file_each_step_once(
        dl, monkeypatch, tmp_path, caplog, pair, folder):
    """**N3 fix round 7, P6-4** (BACKLOG 122; probes 6 and 7 of wt/n3, 2026-12-21): a kept HPO
    file with two receipts whose reads the system refuses by two classes. Check's Holds line
    (`_unread_words`) took the last "; " piece of the store's words as the step, so it ended
    "…then try again.." with one step inside the facts and the other as the step. Now it reads
    each refusal's steps from its field (`SourceItem.steps`, `Listing.unread`'s third), the
    facts without them (`system_refusals.facts_of`): "Holds at least 3 source files: <the
    facts>." and each distinct step once, its own sentence, as the step; with a role folder
    refused too (MONDO's listing), its words first; never the system's text; the next Check,
    the fault gone, says "Holds 3 source files."."""
    import errno
    import logging
    import shutil
    from html import unescape
    from pathlib import Path

    from src.config.system_refusals import NEXT_STEP, words
    from tests.fixtures.refused_reads import CLASSES

    root = tmp_path / "sources"
    _kept_sources(root)
    directory = next((root / "hpo").iterdir())
    [first] = directory.glob("receipt-*.json")
    second = first.with_name(first.name.replace("receipt-2", "receipt-3", 1))
    assert second != first
    shutil.copyfile(first, second)
    mondo = root / "mondo"
    marker = "N3R7_HOLDS_" + "_".join(pair)
    faults = {first: getattr(errno, pair[0]), second: getattr(errno, pair[1])}
    armed = {"on": True}
    real_open, real_iterdir = Path.open, Path.iterdir

    def opened(path, *args, **kwargs):
        if armed["on"] and path in faults:
            raise OSError(faults[path], marker, str(path))
        return real_open(path, *args, **kwargs)

    def listed(path):
        if armed["on"] and folder and path == mondo:
            raise OSError(getattr(errno, folder), marker, str(path))
        return real_iterdir(path)

    monkeypatch.setattr(Path, "open", opened)
    monkeypatch.setattr(Path, "iterdir", listed)
    classes = [CLASSES[name] for name in pair]
    facts = [f"the receipt {receipt.name} cannot be read ({words(refused, 'read')})"
             for receipt, refused in zip((first, second), classes, strict=True)]
    steps = [NEXT_STEP[refused] for refused in classes]
    if folder:
        facts.insert(0, f"{mondo} cannot be listed ({words(CLASSES[folder], 'list')})")
        steps.insert(0, NEXT_STEP[CLASSES[folder]])
    step = " ".join(dict.fromkeys(steps))
    state = f"Holds at least {2 if folder else 3} source files: {'; '.join(facts)}."
    with caplog.at_level(logging.WARNING):
        assert dl.holds_words("sources_dir", root) == (state, step)
        answer = dl.check_words("sources_dir", str(root))
    [line] = re.findall(r'<p class="shep-dl-holds">(.*?)</p>', answer)
    assert unescape(" ".join(line.split())) == f"{state} {step}", line
    assert ".." not in unescape(line) and ".;" not in unescape(line), line
    assert [text for text in (marker, "Errno", "OSError") if text in answer] == [], answer
    armed["on"] = False
    assert dl.holds_words("sources_dir", root) == ("Holds 3 source files.", None)


@pytest.mark.parametrize("errno_name", ["EMFILE", "EIO", "EACCES"])
def test_a_checked_workspaces_folder_counts_a_workspace_whose_dataset_read_is_refused(
        dl, monkeypatch, tmp_path, errno_name):
    """**N3 fix round 7, found beside P6-4** (BACKLOG 122, 2026-12-21): fix round 6 gave a
    workspace whose split_manifest.json read the system refused its class
    (`WorkspaceItem.refused`), and Check's Holds line took every item with that field for a
    refused source file (fix round 5, P4-4: `item.role`, `item.problem`), so Check of the
    workspaces folder raised `AttributeError` and said nothing. The folder holds that
    workspace (its own row says its read): "Holds 1 workspace.", never the system's text."""
    import errno
    from pathlib import Path

    root = tmp_path / "ws"
    (root / "demo").mkdir(parents=True)
    manifest = root / "demo" / "split_manifest.json"
    manifest.write_text("{}")
    marker = f"N3R7_WS_{errno_name}"
    real_open = Path.open

    def opened(path, *args, **kwargs):
        if path == manifest:
            raise OSError(getattr(errno, errno_name), marker, str(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    assert dl.holds_words("workspaces_root", root) == ("Holds 1 workspace.", None)
    answer = dl.check_words("workspaces_root", str(root))
    assert re.findall(r'<p class="shep-dl-holds">(.*?)</p>', answer) == ["Holds 1 workspace."]
    assert [text for text in (marker, "Errno", "OSError") if text in answer] == [], answer


def test_every_value_the_panel_shows_is_escaped(dl, monkeypatch, tmp_path):
    hostile = "<img src=x onerror=alert(1)>"
    folder = tmp_path / hostile.replace("/", "")
    folder.mkdir()
    request = operator_request(monkeypatch)
    for outputs in (dl._on_check("workspaces_root", str(folder), request),
                    dl._on_save("workspaces_root", str(folder), request),
                    dl._on_check("registry", f"rel/{hostile}", request)):
        said = json.dumps(outputs, ensure_ascii=False)
        assert "<img" not in said and "&lt;img src=x onerror=alert(1)&gt;" in said


def test_the_evidence_folders_are_saved_as_a_list_one_per_line(dl, monkeypatch, tmp_path):
    first, second = tmp_path / "e1", tmp_path / "e2"
    first.mkdir()
    second.mkdir()
    request = operator_request(monkeypatch)
    rows, _ = _parts(dl, dl._on_save("training_evidence_dirs", f"{first}\n\n {second} \n",
                                     request))
    assert _saved_file()["applied"]["training_evidence_dirs"] == [str(first), str(second)]
    assert rows["training_evidence_dirs"]["box"]["value"] == f"{first}\n{second}"
    assert server_settings.training_evidence_dirs().value == (first.resolve(), second.resolve())
    _parts(dl, dl._on_save("training_evidence_dirs", "", request))
    assert server_settings.training_evidence_dirs().value == ()


def test_stop_service_asks_once_then_stops_through_the_orderly_stop(monkeypatch):
    """Stop service asks in the panel's one question row (`_ask`, shared with
    Restart Backend since R-12): its own question and its own confirming
    button, never Restart's."""
    import src.webui.components.runtime_settings as rs

    stops = []
    monkeypatch.setattr(rs, "stop_backend", lambda: stops.append(1) or {"success": True})
    monkeypatch.setattr(rs, "is_training_active", lambda: False)
    request = operator_request(monkeypatch)
    row, question, restart_now, stop_now, status = rs._on_stop_service_request(request)
    assert row["visible"] is True and status == "" and stops == []
    assert "Stop the service?" in question["value"]
    assert (restart_now["visible"], stop_now["visible"]) == (False, True)
    assert rs._on_confirm_cancel()[0]["visible"] is False and stops == []
    row, *_parts, status = rs._on_stop_service(request)
    assert stops == [1] and row["visible"] is False and rs.STOP_DONE in status
    monkeypatch.setattr(rs, "is_training_active", lambda: True)
    monkeypatch.setattr(rs, "running_job_names", lambda: [rs.GPU_JOB_NAME])
    row, *_parts, status = rs._on_stop_service_request(request)
    assert row["visible"] is False and rs.RESTART_BUSY in status
    refused = gradio_request(server=("192.0.2.10", 8264))
    for act in (rs._on_stop_service_request, rs._on_stop_service):
        row, *_parts, status = act(refused)
        assert row["visible"] is False and "Refused: " in status
    assert stops == [1]


#: Settings at a phone's width and at the owner's window: each data
#: location's box, how wide it is and whether its placeholder fits in it,
#: and each of its row's buttons shown (Check, Save, Create): whether it lies
#: inside its row's content box.
_BOXES_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await chromium.launch();
  const out = {};
  for (const [w, h] of [[1280, 720], [1440, 1600], [1850, 960]]) {
    const page = await browser.newPage({ viewport: { width: w, height: h } });
    await page.addInitScript(QUEUE_JS);
    await page.goto(process.argv[2]);
    await page.click('#shep-tab-settings-button');
    await page.waitForSelector('#dl_box_workspaces_root textarea, #dl_box_workspaces_root input',
                               { state: 'visible', timeout: 60000 });
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
    out[`${w}x${h}`] = await page.evaluate(() => {
      const boxes = {};
      for (const key of ['workspaces_root', 'registry', 'intake_dir', 'training_evidence_dirs']) {
        const f = document.querySelector(`#dl_box_${key} textarea, #dl_box_${key} input`);
        const r = f.getBoundingClientRect();
        const c = document.createElement('canvas').getContext('2d');
        c.font = getComputedStyle(f).font;
        const s = getComputedStyle(f);
        const room = f.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight);
        boxes[key] = { width: Math.round(r.width),
                       hint_fits: c.measureText(f.placeholder.split('\n')[0]).width <= room + 0.5 };
        const row = document.getElementById(`dl_row_${key}`);
        const rs = getComputedStyle(row), rr = row.getBoundingClientRect();
        const left = rr.left + parseFloat(rs.paddingLeft), right = rr.right - parseFloat(rs.paddingRight);
        boxes[key].buttons = [];
        for (const part of ['check', 'save', 'create']) {
          const b = document.getElementById(`dl_${part}_${key}`);
          const br = b ? b.getBoundingClientRect() : null;
          if (!br || br.width === 0 || b.offsetParent === null) { continue; }
          boxes[key].buttons.push({ part, left: br.left, right: br.right, row_left: left, row_right: right,
                                    inside: br.left >= left - 0.5 && br.right <= right + 0.5 });
        }
      }
      return { boxes, sideways: document.documentElement.scrollWidth > document.documentElement.clientWidth };
    });
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_every_path_box_keeps_room_for_a_path_at_every_window(dl, tmp_path, monkeypatch):
    """Verification of fcc3dea (V-RA-1): at 390x844 each "Set to" box was
    40 px wide in every state, its placeholder drawn as "Fc", since the set
    row never wrapped and the box took what its key and buttons left. A box
    now keeps room for a path (16em, or its whole row), its buttons wrapping
    under it where the row cannot hold them; at 960x1080 and 1850x960 the
    row stays one line (an operator's Settings, every answer in). Fails on
    fcc3dea. The review of 5188b4e (2026-11-19): at 390x844 Create, indented
    by the key column's 8em as if its box sat beside the key, ended at x 381
    past its row's 357; every button shown now lies inside its row (fails on
    5188b4e)."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "settings.json"))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_BOXES_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")])
    for size, at in seen.items():
        assert at["sideways"] is False, (size, at)
        for key, box in at["boxes"].items():
            assert box["hint_fits"] and box["width"] >= 200, (size, key, box)
            assert box["buttons"] and all(b["inside"] for b in box["buttons"]), (size, key, box)


#: Settings for an operator: drafts typed in the evidence folders box and in
#: the registry box, then another row's Check and Save, a refused Save, a
#: return to Settings, and the evidence row's own Save: what each box holds
#: after each answer (each step waits for its own answer's words, then for
#: every request to be answered).
_DRAFTS_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const [url, ws, draft] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 } })).newPage();
  await page.addInitScript(QUEUE_JS);
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  const box = (key) => `#dl_box_${key} textarea, #dl_box_${key} input`;
  const idle = () => page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 30000 });
  const said = (key, words) => page.waitForFunction(([key, words]) => {
    const line = document.querySelector(`#dl_result_${key}`);
    return !!line && line.innerText.includes(words); }, [key, words], { timeout: 30000 });
  const boxes = async () => { const out = {};
    for (const key of ['workspaces_root', 'registry', 'training_evidence_dirs']) {
      out[key] = await page.inputValue(box(key)); }
    return out; };
  const seen = {};
  await page.click('#shep-tab-settings-button');
  // The evidence folders are set (their saved list): the row's Change… opens their box.
  await page.waitForSelector('#dl_change_training_evidence_dirs', { state: 'visible', timeout: 30000 });
  await idle();
  await page.click('#dl_change_training_evidence_dirs');
  await page.waitForSelector('#dl_box_training_evidence_dirs textarea:enabled', { timeout: 30000 });
  seen.opened = await boxes();
  await page.fill(box('training_evidence_dirs'), draft);
  await page.fill(box('registry'), 'relative/registry-draft');
  await page.fill(box('workspaces_root'), ws);
  await page.click('#dl_check_workspaces_root');
  await said('workspaces_root', 'Usable');
  await idle();
  seen.otherCheck = await boxes();
  await page.click('#dl_save_workspaces_root');
  await said('workspaces_root', 'Saved');
  await idle();
  seen.otherSave = await boxes();
  await page.click('#dl_save_registry');
  await said('registry', 'Not saved');
  await idle();
  seen.refusedSave = await boxes();
  // Settings shown again (its open reads the panel again, every result line emptied).
  await page.click('#shep-tab-research-button');
  await idle();
  await page.click('#shep-tab-settings-button');
  await page.waitForFunction(() => document.querySelector('#dl_result_registry').innerText.trim() === '',
                             null, { timeout: 30000 });
  await idle();
  seen.shownAgain = await boxes();
  await page.fill(box('training_evidence_dirs'), `  ${draft}  \n\n`);
  await page.click('#dl_save_training_evidence_dirs');
  await said('training_evidence_dirs', 'Saved');
  await idle();
  seen.ownSave = await boxes();
  console.log(JSON.stringify(seen));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_draft_survives_every_other_rows_check_and_save(dl, tmp_path, monkeypatch):
    """OPS-C-R5 (the external review of 6a2d52e): every answer of the panel
    set the evidence folders box back to the saved list, so a draft typed
    there was lost when another row's Check answered. In a real browser, for
    an operator: a box's value is set when the panel first opens and when its
    own row's Save succeeds; another row's Check and Save, a refused Save and
    Settings shown again leave every draft as typed (the registry's too);
    the evidence row's own Save shows the list as saved. Fails on 6a2d52e
    (the evidence box reads the saved folder after the workspaces Check). The evidence folders
    are set, so their box is opened by the row's Change… (the owner's decision of 2026-11-24),
    and it stays open, its draft as typed, through every other act."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    ws, old, draft = tmp_path / "ws", tmp_path / "old_evidence", tmp_path / "draft_evidence"
    for folder in (ws, old, draft):
        folder.mkdir()
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "settings.json"))
    _parts(dl, dl._on_save("training_evidence_dirs", str(old), operator_request(monkeypatch)))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_DRAFTS_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], str(ws), str(draft))
    assert seen["opened"] == {"workspaces_root": "", "registry": "",
                              "training_evidence_dirs": str(old)}, seen
    drafts = {"registry": "relative/registry-draft", "training_evidence_dirs": str(draft)}
    assert seen["otherCheck"] == {"workspaces_root": str(ws), **drafts}, seen
    for step in ("otherSave", "refusedSave", "shownAgain"):
        # The workspaces box was emptied by its own Save, and only by it.
        assert seen[step] == {"workspaces_root": "", **drafts}, (step, seen)
    assert seen["ownSave"] == {"workspaces_root": "", **drafts}, seen
    assert _saved_file()["applied"]["training_evidence_dirs"] == [str(draft)]


#: Settings for an operator at the owner's window, the workspaces folder's change pending: a draft
#: typed in the import folder's box, then the registry's own Save. What each row says and holds after.
_OWN_ROW_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const [url, registry, draft] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 } })).newPage();
  await page.addInitScript(QUEUE_JS);
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  const box = (key) => `#dl_box_${key} textarea, #dl_box_${key} input`;
  const idle = () => page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 30000 });
  const look = () => page.evaluate(() => ({
    workspaces: document.getElementById('dl_state_workspaces_root').innerText,
    registry: document.getElementById('dl_state_registry').innerText,
    result: document.getElementById('dl_result_registry').innerText,
    notice: document.getElementById('dl_notice').innerText,
    intake: document.querySelector('#dl_box_intake_dir input').value }));
  const seen = {};
  await page.click('#shep-tab-settings-button');
  await page.waitForSelector('#dl_box_registry input:enabled', { timeout: 30000 });
  await idle();
  seen.before = await look();
  await page.fill(box('intake_dir'), draft);
  await page.fill(box('registry'), registry);
  await page.click('#dl_save_registry');
  await page.waitForFunction(() => document.querySelector('#dl_result_registry').innerText.includes('Saved'),
                             null, { timeout: 30000 });
  await idle();
  seen.after = await look();
  console.log(JSON.stringify(seen));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_a_rows_save_applies_that_row_only_and_keeps_another_rows_draft(dl, tmp_path, monkeypatch):
    """The Datasets round (C9, A03): a save applied every pending key, so a workspaces folder
    saved while a GPU job ran was applied by the next Save of another row once the job had
    ended, with no Apply pressed. In a real browser, for an operator: the registry's Save
    applies the registry only; the workspaces folder's change still waits for Apply, its
    notice and its row say so, and the draft typed in the import folder's box stays."""
    from src.api.services import data_locations as service
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    old, new, registry = tmp_path / "ws_old", tmp_path / "ws_new", tmp_path / "registry"
    for folder in (old, new, registry):
        folder.mkdir()
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "settings.json"))
    request = operator_request(monkeypatch)
    _parts(dl, dl._on_save("workspaces_root", str(old), request))
    monkeypatch.setattr(service.training_manager, "busy",
                        "training is running in this service's job runner (job training-1)")
    _parts(dl, dl._on_save("workspaces_root", str(new), request))
    monkeypatch.setattr(service.training_manager, "busy", None)   # the job ended
    assert _saved_file()["applied"]["workspaces_root"] == str(old)
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_OWN_ROW_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], str(registry), "relative/intake-draft")
    assert "Saved, not in effect yet" in seen["before"]["workspaces"], seen
    assert "Saved and in effect" in seen["after"]["result"], seen
    assert str(registry.resolve()) in seen["after"]["registry"], seen
    assert "Saved, not in effect yet" in seen["after"]["workspaces"], seen
    assert "Saved, not in effect yet: Workspaces folder" in seen["after"]["notice"], seen
    assert seen["after"]["intake"] == "relative/intake-draft", seen
    applied = _saved_file()["applied"]
    assert applied["workspaces_root"] == str(old) and applied["registry"] == str(registry)
    assert _saved_file()["saved"]["workspaces_root"] == str(new)


#: Settings for an operator at the owner's window, the workspaces folder saved (a set row) and the
#: registry not set (its box open): the set row as drawn closed, then after each act on it (Change…
#: clicked, a draft typed and another row's act answered, Cancel, Change… by Enter and Escape, then
#: Change… and its own Save of a new folder): its box, its buttons, its Change…, the registry's
#: box, where the focus is and what the box holds.
_CHANGE_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const [url, draft, next] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await (await browser.newContext({ viewport: { width: 1850, height: 960 } })).newPage();
  await page.addInitScript(QUEUE_JS);
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
  const idle = () => page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 30000 });
  const box = '#dl_box_workspaces_root input', change = '#dl_change_workspaces_root';
  const said = (key, words) => page.waitForFunction(([key, words]) =>
    document.querySelector(`#dl_result_${key}`).innerText.includes(words), [key, words], { timeout: 30000 });
  const look = () => page.evaluate(() => {
    const rect = (e) => (e && e.getClientRects().length ? e.getBoundingClientRect() : null);
    const at = (q) => q && { left: q.left, right: q.right, top: q.top, bottom: q.bottom, height: q.height };
    const input = document.querySelector('#dl_box_workspaces_root input');
    const button = document.getElementById('dl_change_workspaces_root');
    const a = document.activeElement;
    return { row: at(rect(document.getElementById('dl_row_workspaces_root'))), box: at(rect(input)),
             value: input.value, change: at(rect(button)), expanded: button.getAttribute('aria-expanded'),
             check: at(rect(document.getElementById('dl_check_workspaces_root'))),
             save: at(rect(document.getElementById('dl_save_workspaces_root'))),
             cancel: at(rect(document.getElementById('dl_cancel_workspaces_root'))),
             other: at(rect(document.querySelector('#dl_box_registry input'))),
             focus: a === input ? 'box' : a === button ? 'change' : (a && (a.id || a.tagName)),
             effect: document.getElementById('dl_state_workspaces_root').innerText };
  });
  const seen = {};
  await page.click('#shep-tab-settings-button');
  await page.waitForSelector(change, { state: 'visible', timeout: 30000 });
  await idle();
  seen.closed = await look();
  await page.click(change);
  await page.waitForSelector(box, { state: 'visible', timeout: 10000 });
  seen.opened = await look();
  await page.keyboard.type(draft);
  // Another row's act redraws the whole panel: the open row stays open, its draft as typed.
  await page.click('#dl_check_registry');
  await said('registry', 'Nothing to check');
  await idle();
  seen.otherAct = await look();
  await page.click('#dl_cancel_workspaces_root');
  await page.waitForSelector(box, { state: 'hidden', timeout: 10000 });
  await idle();
  seen.cancelled = await look();
  // By the keyboard: Enter on Change… opens it, Escape in the box closes it.
  await page.focus(change);
  await page.keyboard.press('Enter');
  await page.waitForSelector(box, { state: 'visible', timeout: 10000 });
  seen.reopened = await look();
  await page.keyboard.type(draft);
  await page.keyboard.press('Escape');
  await page.waitForSelector(box, { state: 'hidden', timeout: 10000 });
  await idle();
  seen.escaped = await look();
  // Its own Save of a new folder: in effect, and the row closes on its new value.
  await page.click(change);
  await page.waitForSelector(box, { state: 'visible', timeout: 10000 });
  await page.keyboard.type(next);
  await page.click('#dl_save_workspaces_root');
  await said('workspaces_root', 'Saved');
  await idle();
  seen.saved = await look();
  console.log(JSON.stringify(seen));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_change_opens_the_box_in_place_with_the_focus_and_cancel_closes_it(dl, tmp_path, monkeypatch):
    """The owner's "Set to / Change to" decision of 2026-11-24, as an operator uses it at the
    owner's window: a set row draws "Change…" in its box's place (on the box column of a row
    with nothing set), no box and no buttons, and is shorter than the same row open. Change…
    opens the box there, the focus in it, Check, Save and Cancel on its line; another row's act
    redraws the panel and leaves it open with the draft as typed (the shared keeper); Cancel
    closes it, drops the draft and gives the focus back to Change…, and so does Escape after
    Enter opened it; the row's own Save of a new folder puts it in effect and closes the row.
    Fails before: the set row draws its box open and no Change…."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    ws, draft, nxt = tmp_path / "ws", tmp_path / "a-draft-folder", tmp_path / "next-folder"
    for folder in (ws, nxt):
        folder.mkdir()
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "settings.json"))
    _parts(dl, dl._on_save("workspaces_root", str(ws), operator_request(monkeypatch)))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_CHANGE_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], str(draft), str(nxt))
    closed, opened = seen["closed"], seen["opened"]
    beside = lambda a, b: a["top"] < b["bottom"] and a["bottom"] > b["top"]   # noqa: E731
    # Closed: Change… alone, in the box's place (the box column of the registry's open row).
    assert closed["box"] is None and closed["check"] is None and closed["cancel"] is None, closed
    assert closed["change"] and closed["expanded"] == "false", closed
    assert abs(closed["change"]["left"] - closed["other"]["left"]) <= 1, closed
    # Open: the box where Change… was, the focus in it, Check, Save and Cancel on its line.
    assert opened["expanded"] == "true" and opened["change"] is None and opened["focus"] == "box", opened
    assert abs(opened["box"]["left"] - closed["change"]["left"]) <= 1, (closed, opened)
    for part in ("check", "save", "cancel"):
        assert opened[part] and beside(opened[part], opened["box"]), (part, opened)
    assert closed["row"]["height"] < opened["row"]["height"], (closed["row"], opened["row"])
    # Another row's act: still open, the draft as typed.
    assert seen["otherAct"]["box"] and seen["otherAct"]["value"] == str(draft), seen["otherAct"]
    for step in ("cancelled", "escaped"):
        at = seen[step]
        assert at["box"] is None and at["value"] == "" and at["expanded"] == "false", (step, at)
        assert at["focus"] == "change", (step, at)
    assert seen["reopened"]["focus"] == "box" and seen["reopened"]["value"] == "", seen["reopened"]
    saved = seen["saved"]
    assert saved["box"] is None and saved["expanded"] == "false" and saved["value"] == "", saved
    assert str(nxt.resolve()) in saved["effect"].replace("\n", ""), saved


#: Settings at the owner's window and a phone's, the panel's page open
#: answered: for each row's visible locked button (Check, Save, Create
#: suggested folder), brought into view as a reader scrolls to it, the line in
#: the panel that says why it is locked (the lock mark, then words, in no
#: button) nearest it: the one in its own row when there is one, else any.
#: How far its drawn words are from the button, down the page (``dy``, the
#: gap between their boxes) and across (``dx``), and whether both are wholly
#: on screen; and how often the panel's long reason is said on the page.
_ROW_LOCKS_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await chromium.launch();
  const out = {};
  for (const [w, h, wider] of [[1850, 960, false], [1280, 720, false], [1280, 720, true]]) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h } })).newPage();
    await page.addInitScript(QUEUE_JS);
    await page.goto(process.argv[2], { waitUntil: 'load' });
    await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
    await page.click('#shep-tab-settings-button');
    // The page's open answered: the rows' buttons drawn for this request.
    await page.waitForFunction(() => {
      const b = document.getElementById('dl_check_workspaces_root');
      return !!b && b.offsetParent !== null; }, null, { timeout: 30000 });
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 30000 });
    if (wider) {
      // Another host's wider text (the recheck of d4209c4 read Create 30 px
      // from its row's phrase at 390 x 844, below the display floor; walked at the floor since):
      // the panel's words 0.04em apart.
      await page.addStyleTag({ content: '#shep-dl { letter-spacing: 0.04em !important; }' });
      await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 30000 });
    }
    out[w + 'x' + h + (wider ? '-wider' : '')] = await page.evaluate(async () => {
      const frame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const T = (e) => (e.innerText || '').replace(/\s+/g, ' ').trim();
      const box = (e) => e.getBoundingClientRect();
      const clip = (e) => { let x = { left: 0, top: 0, right: innerWidth, bottom: innerHeight };
        for (let a = e.parentElement; a; a = a.parentElement) { const s = getComputedStyle(a);
          if (/(auto|scroll|hidden|clip)/.test(s.overflowY + s.overflowX)) { const p = box(a);
            x = { left: Math.max(x.left, p.left), top: Math.max(x.top, p.top),
                  right: Math.min(x.right, p.right), bottom: Math.min(x.bottom, p.bottom) }; } }
        return x; };
      const whole = (e) => { const q = box(e), x = clip(e);
        return q.left >= x.left - 1 && q.top >= x.top - 1 && q.right <= x.right + 1 && q.bottom <= x.bottom + 1; };
      // A line's drawn words, not its block's width.
      const words = (e) => { const r = document.createRange(); r.selectNodeContents(e);
        return r.getBoundingClientRect(); };
      // Where a button's phrase lies from it: in its column (their spans across overlap),
      // and on the line next to it (no more than the button's own height between them).
      const gaps = (a, b) => { const p = box(a), q = words(b);
        const dy = Math.max(0, p.top - q.bottom, q.top - p.bottom);
        const bar = a.closest('.shep-bar'), grp = a.closest('.shep-grp') || bar, s = getComputedStyle(grp);
        const start = box(grp).left + grp.clientLeft + parseFloat(s.paddingLeft);
        return { column: q.left < p.right && q.right > p.left, nextLine: dy <= p.height,
                 line: q.top < p.bottom && q.bottom > p.top, after: q.left >= p.right - 1, below: q.top >= p.bottom - 1,
                 bar: bar.contains(b), edge: Math.abs(q.left - start) <= 1 || Math.abs(box(b).left - start) <= 1,
                 dy: Math.round(dy) }; };
      // Whether a row's box and its Check and Save share a line, and whether the bar holds the
      // box at its least width with both buttons beside it.
      const besideBox = (key) => { const bx = document.getElementById(`dl_box_${key}`);
        const c = document.getElementById(`dl_check_${key}`), v = document.getElementById(`dl_save_${key}`);
        const bar = c.closest('.shep-bar'), s = getComputedStyle(bar), gap = parseFloat(s.columnGap) || 0;
        const room = bar.clientWidth - parseFloat(s.paddingLeft) - parseFloat(s.paddingRight);
        const least = parseFloat(getComputedStyle(bx).minWidth) || 0;
        const acts = c.closest('.shep-grp'), ag = parseFloat(getComputedStyle(acts).columnGap) || 0;
        const need = least + gap + box(c).width + ag + box(v).width;
        const p = box(bx), q = box(c);
        return { fits: need <= room + 0.5, line: q.top < p.bottom && q.bottom > p.top }; };
      const rowOf = (e) => e.closest('.shep-dl-row');
      const panel = document.getElementById('shep-dl');
      // The lines that say why: the lock mark, then words, in no button.
      const reasons = [...panel.querySelectorAll('*')].filter((e) =>
        T(e) === '🔒' && !e.closest('button') && e.offsetParent !== null).map((e) => e.parentElement);
      const rows = {};
      for (const key of ['workspaces_root', 'registry', 'intake_dir', 'training_evidence_dirs']) {
        rows[key] = {};
        for (const part of ['check', 'save', 'create']) {
          const b = document.getElementById(`dl_${part}_${key}`);
          if (!b || b.offsetParent === null) { continue; }
          // Brought to the middle of the view (the panel scrolls since its rows read top to bottom).
          b.scrollIntoView({ block: 'center' });
          await frame();
          const own = reasons.filter((e) => rowOf(e) === rowOf(b));
          const near = (own.length ? own : reasons).map((e) => [gaps(b, e), e])
            .sort((x, y) => x[0].dy - y[0].dy)[0];
          rows[key][part] = { text: T(b), disabled: b.disabled, ...(near ? near[0] : {}),
                              sameRow: own.length > 0, reason: near ? T(near[1]) : null,
                              whole: whole(b), reasonWhole: near ? whole(near[1]) : false,
                              ...(part === 'check' ? { box: besideBox(key) } : {}) };
        }
      }
      // **The row's one phrase and the controls it names** (Codex's answer 2 on checkpoint B,
      // its accepted Fix 5): each named control described by it (`aria-describedby`, the shell's
      // R-WHY script from its `data-for`), each before it in the reading order, and no control
      // between them that it does not name.
      const FOCUSABLE = 'button, input, textarea, select, a[href], [tabindex]';
      const ties = {};
      for (const key of Object.keys(rows)) {
        const row = document.getElementById(`dl_row_${key}`);
        const why = [...row.querySelectorAll('.shep-reason .shep-why[data-for]')]
          .find((e) => e.offsetParent !== null);
        if (!why) { ties[key] = null; continue; }
        const named = why.getAttribute('data-for').split(/\s+/).filter(Boolean);
        const hosts = named.map((id) => document.getElementById(id)).filter(Boolean);
        const shown = [...document.querySelectorAll(FOCUSABLE)].filter((e) =>
          e.offsetParent !== null && !e.closest('.shep-reason'));
        const follows = (a, b) => !!(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);
        const each = {};
        for (const id of named) {
          const host = document.getElementById(id);
          if (!host || host.offsetParent === null) { each[id] = null; continue; }
          const c = host.matches('button, input, textarea, select') ? host
            : (host.querySelector('input:not([type=hidden]), textarea, select') || host);
          each[id] = {
            described: (c.getAttribute('aria-describedby') || '').split(/\s+/).includes(why.id),
            before: follows(c, why),
            between: shown.filter((e) => follows(c, e) && follows(e, why)
                                  && !hosts.some((h) => h === e || h.contains(e)))
              .map((e) => e.id || e.tagName) };
        }
        ties[key] = { named, each };
      }
      const said = (words) => (document.body.innerText.split(words).length - 1);
      return { rows, ties, locks: (T(panel).match(/🔒/g) || []).length, reasons: reasons.map(T),
               longSaid: said(__NOTICE__),
               sideways: document.documentElement.scrollWidth > document.documentElement.clientWidth };
    });
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.mark.parametrize("operator", [False, True], ids=["read-only", "operator"])
def test_each_rows_locked_buttons_say_why_beside_them(dl, tmp_path, monkeypatch, operator):
    """Owner's decision 3 of 2026-11-19 (the recheck of d7ebfc3, section 7.3):
    for a read-only viewer the panel said why once, above its rows, so a
    row's locked Check, Save and Create were 37-375 px below that line at
    1850 x 960 and up to 1,312 px at 390 x 844 (the reviewer's figures; with
    Create offered here, 38-556 and 190-1,371). In a real browser, nothing
    set (Create offered), a request D8 refuses: each row's visible locked
    button has the short phrase (`ROW_LOCKED`, the lock and "Operator
    controls only") in its own row, after it, on the line next to the last
    control it names (no more than that button's own height above or below
    it), both wholly on screen when the
    button is brought to the middle of the view (the UI sweep of 2026-11-22
    laid each row out top to bottom, so the panel scrolls at 1850 x 960 and
    a button brought only as far as the view's edge left its phrase under
    it out of view); the panel's long reason is said once on the
    page; beside Check and Save, a group of their bar on their line after
    Save where the line holds it, else the line under them on the bar's edge
    (the sweep's L7 check, D6: as a line of its own under them it made
    each read-only row a line taller than an operator's, and the panel's
    last line fell under its body's edge at 1850 x 960; the UI sweep's
    shared reason grid had once put it under the label column, 500 px from
    them), from their group's start since the owner's answer 1 (b) of
    2026-12-09 (S-A: grouped with the controls it is for), and after Create,
    the last control it names, where Create is offered (82fcfe0b; this test
    still read it beside Save there until checkpoint B's fix lane, 2026-12-11);
    Check and Save on the box's line wherever the bar holds the box
    at its least width and both beside it (K4: bound into their group, the
    phrase took them off it from 1550 x 830 down). An operator sees
    no lock and no phrase. Fails on d7ebfc3. The
    recheck of d4209c4 read Create 30 px from its row's phrase at 390 x 844
    on its host: Create was centred against a suggestion that wrapped to
    more lines. A pass with the panel's words 0.04em apart (another host's
    metrics) reads the same 30 px on d4209c4; Create now shares its
    suggestion's first baseline."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import DEPLOYMENT_MODE, operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    if operator:
        operator_mode(monkeypatch)
    else:
        monkeypatch.delenv(DEPLOYMENT_MODE, raising=False)
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "settings.json"))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_ROW_LOCKS_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS))
                        .replace("__NOTICE__", json.dumps(dl.PATHS_OPERATOR_ONLY)), tmp_path,
                        base[:-len("gradio_api")])
    phrase = "Operator controls only"
    for size, at in seen.items():
        assert at["sideways"] is False, (size, at)
        if operator:
            assert at["locks"] == 0 and at["reasons"] == [] and at["longSaid"] == 0, (size, at)
            continue
        assert at["longSaid"] == 1, (size, at)
        assert at["rows"]["workspaces_root"].get("create"), (size, at)       # Create offered
        for key, buttons in at["rows"].items():
            assert {"check", "save"} <= set(buttons), (size, key, buttons)
            for part, button in buttons.items():
                assert button["text"].startswith("🔒 ") and button["disabled"], (size, key, part)
                assert button["reason"] == f"🔒 {phrase}", (size, key, part, button)
                assert button["sameRow"] and button["bar"], (size, key, part, button)
                last = ("create",) if "create" in buttons else ("check", "save")
                if part not in last:
                    # A control before the last it names: the phrase after it in the reading
                    # order, on its line after it or under it (said once, grouped with the
                    # controls it is for; the walk's `adjacency` reads them seen together).
                    assert (button["line"] and button["after"]) or button["below"], (size, key, part, button)
                else:
                    assert button["nextLine"], (size, key, part, button)
                    # After the last control it names (the owner's word, 2026-11-19; answer 1
                    # (b), 2026-12-09): Check and Save's, or Create's where Create is offered
                    # (82fcfe0b; beside Save it came before Create). On their line after them
                    # where it holds it (the sweep's L7 check, D6: a line of its own under them
                    # made each read-only row a line taller, and "Where these are kept ›" fell
                    # under the body's edge at 1850 x 960), else the line under them, from
                    # their group's start.
                    assert (button["line"] and (part == "check" or button["after"])) or (
                        button["edge"] and button["nextLine"]), (size, key, part, button)
                if part == "check":
                    # Check and Save stand on the box's line wherever the bar holds the box at its
                    # least width and both beside it, as an operator's do: the phrase never takes
                    # them off it (K4: bound into their group, it did from 1550 x 830 down).
                    beside = button["box"]
                    assert beside["line"] or not beside["fits"], (size, key, part, button)
                assert button["whole"] and button["reasonWhole"], (size, key, part, button)
        # Each locked control of the row, its box included, is described by the one phrase and
        # comes before it in the reading order, no other control between them: the phrase said
        # once after the last control it names (Create where offered) stays tied to every one
        # (Codex's answer 2 on checkpoint B, accepting Fix 5, 2026-12-15).
        for key, tie in at["ties"].items():
            want = {f"dl_{part}_{key}" for part in ("box", *at["rows"][key])}
            assert tie is not None and set(tie["named"]) == want, (size, key, tie)
            for control, each in tie["each"].items():
                assert each == {"described": True, "before": True, "between": []}, \
                    (size, key, control, each)


#: Settings with nothing set (Create offered on each required row), the
#: panel's page open answered, at the owner's window, a laptop's, a phone's
#: and the narrowest, the panel's words as drawn and 0.04em apart (another
#: host's wider metrics): for each row's Create brought into view, its
#: suggested folder as drawn. Its words (each character's line), the width the
#: suggestion is given, the width of each piece of its path up to and with a
#: separator, drawn on one line (``~/``, ``SHEPHERD-data/``, ``workspaces``),
#: the room beside Create, and where the suggestion lies (beside Create or
#: under it); Create's gap to its row's phrase (read-only); whether Create,
#: the suggestion and its drawn lines lie inside the row's content box.
_SUGGEST_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await chromium.launch();
  const out = {};
  for (const [w, h] of [[1850, 960], [1366, 768], [1280, 720]]) for (const spacing of [0, 0.04]) {
    const page = await (await browser.newContext({ viewport: { width: w, height: h } })).newPage();
    await page.addInitScript(QUEUE_JS);
    await page.goto(process.argv[2], { waitUntil: 'load' });
    await page.waitForSelector('#shep-chips .shep-chip', { timeout: 60000 });
    await page.click('#shep-tab-settings-button');
    await page.waitForFunction(() => {
      const b = document.getElementById('dl_create_workspaces_root');
      return !!b && b.offsetParent !== null; }, null, { timeout: 30000 });
    await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 30000 });
    if (spacing) {
      await page.addStyleTag({ content: `#shep-dl { letter-spacing: ${spacing}em !important; }` });
      await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 30000 });
    }
    out[`${w}x${h}@${spacing}em`] = await page.evaluate(async () => {
      const frame = () => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
      const box = (e) => e.getBoundingClientRect();
      const words = (e) => { const r = document.createRange(); r.selectNodeContents(e);
        return r.getBoundingClientRect(); };
      // A text as one line in the suggestion's own type (laid out apart, out of flow).
      const oneLine = (code, text) => { const m = document.createElement('span');
        m.style.cssText = 'position: absolute; visibility: hidden; white-space: nowrap; padding: 0';
        m.textContent = text; code.appendChild(m); const width = box(m).width; m.remove(); return width; };
      const rows = {};
      for (const key of ['workspaces_root', 'registry', 'intake_dir']) {
        const b = document.getElementById(`dl_create_${key}`);
        if (!b || b.offsetParent === null) { continue; }
        b.scrollIntoView({ block: 'nearest' });
        await frame();
        const row = document.getElementById(`dl_row_${key}`), crow = b.closest('.shep-dl-create');
        const rs = getComputedStyle(row), rr = box(row);
        const left = rr.left + parseFloat(rs.paddingLeft), right = rr.right - parseFloat(rs.paddingRight);
        const inside = (q) => q.left >= left - 0.5 && q.right <= right + 0.5;
        const sug = document.getElementById(`dl_suggest_${key}`), code = sug.querySelector('code');
        const text = code.textContent;
        // Each character's line, and the lines the words are drawn on.
        const chars = [], drawn = [];
        const walk = document.createTreeWalker(code, NodeFilter.SHOW_TEXT);
        for (let n = walk.nextNode(); n; n = walk.nextNode()) {
          for (let i = 0; i < n.length; i++) { const g = document.createRange();
            g.setStart(n, i); g.setEnd(n, i + 1);
            const q = [...g.getClientRects()].find((x) => x.width > 0);
            chars.push({ c: n.data[i], top: q ? Math.round(q.top) : null });
            if (q) { drawn.push(q); } } }
        const inWord = /[\p{L}\p{N}]/u;
        const breaks = [];
        for (let i = 1; i < chars.length; i++) {
          if (inWord.test(chars[i - 1].c) && inWord.test(chars[i].c) && chars[i - 1].top !== chars[i].top) {
            breaks.push(text.slice(0, i) + '|' + text.slice(i)); } }
        const pieces = (text.match(/[^/]*\/|[^/]+$/g) || []).map((p) => ({ p, width: oneLine(code, p) }));
        const bb = box(b), sb = box(sug), cs = getComputedStyle(crow);
        const others = [...crow.children].filter((e) => e !== b && e.offsetParent !== null && box(e).height > 0);
        const phrase = document.querySelector(`#dl_lock_${key} .shep-reason, #dl_create_lock_${key} .shep-reason`);
        const pq = phrase && phrase.offsetParent !== null ? words(phrase) : null;
        rows[key] = {
          text, breaks, pieces, lines: new Set(chars.map((x) => x.top).filter((t) => t !== null)).size,
          longest: Math.max(...pieces.map((x) => x.width)),
          width: sug.clientWidth,
          room: right - bb.right - parseFloat(cs.columnGap),
          under: sb.top >= bb.bottom, beside: sb.left >= bb.right && sb.top < bb.bottom,
          firstLine: others.every((e) => box(e).bottom > bb.top),
          phraseDy: pq ? Math.round(Math.max(0, bb.top - pq.bottom, pq.top - bb.bottom)) : null,
          cut: sug.scrollWidth > sug.clientWidth || drawn.length !== text.length,
          inside: { create: inside(bb), suggestion: inside(sb), lines: drawn.every(inside),
                    phrase: pq ? inside(pq) : null } };
      }
      return { rows, sideways: document.documentElement.scrollWidth > document.documentElement.clientWidth };
    });
    await page.close();
  }
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.mark.parametrize("operator", [False, True], ids=["read-only", "operator"])
def test_the_suggested_folder_is_whole_beside_or_under_create(dl, tmp_path, monkeypatch, operator):
    """OPS-RECHECK-DL1 (the lanes' review of c2a64ac): the suggested folder
    beside Create got only what the row's 8em indent and the 220 px button
    left (83 px at 1366 x 768, 96 at 390 x 844, 26 at 320 x 640), so
    "~/SHEPHERD-data/workspaces" broke inside its words over 4 lines (9 to
    14 at 320 x 640): the create row never let it go under Create. In a real
    browser, nothing set, at 1850 x 960, 1366 x 768 and the display floor's 1280 x 720 (390 x 844
    and 320 x 640, where it was found, are below the floor, drawn as at it),
    the panel's words as drawn and 0.04em apart, for a read-only viewer and
    an operator: each Create offered has its suggestion whole (every
    character drawn, nothing cut) with no line break inside a word, given at
    least the width of its path's longest piece (up to and with a separator);
    under Create wherever the room beside Create is narrower than that;
    Create on its row's first line, its words at most 24 px from its row's
    phrase (read-only; `test_each_rows_locked_buttons_say_why_beside_them`'s
    limit); Create, the suggestion and its lines inside the row; no sideways
    page scroll. Fails on 490587c (at 1366 x 768 the suggestion is 83 px
    wide, broken as "~/SHEPHER|D-data/work|spaces")."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import DEPLOYMENT_MODE, operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    if operator:
        operator_mode(monkeypatch)
    else:
        monkeypatch.delenv(DEPLOYMENT_MODE, raising=False)
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "settings.json"))
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_SUGGEST_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")])
    assert len(seen) == 6, seen
    problems = []
    for size, at in seen.items():
        if at["sideways"]:
            problems.append(f"{size}: the page scrolls sideways")
        if set(at["rows"]) != {"workspaces_root", "registry", "intake_dir"}:
            problems.append(f"{size}: Create offered on {sorted(at['rows'])}")
        for key, row in at["rows"].items():
            where = f"{size} {key}"
            if row["text"] != f"~/SHEPHERD-data/{SUGGESTED[key]}" or row["cut"]:
                problems.append(f"{where}: suggestion not whole: {row['text']!r}")
            if row["breaks"]:
                problems.append(f"{where}: broken inside a word: {row['breaks']}")
            if row["width"] < row["longest"]:
                problems.append(f"{where}: {row['width']} px for a piece of {row['longest']:.1f} px "
                                f"({row['lines']} lines)")
            if row["room"] < row["longest"] and not row["under"]:
                problems.append(f"{where}: beside Create in {row['room']:.1f} px, not under it")
            if not (row["under"] or row["beside"]):
                problems.append(f"{where}: neither beside nor under Create")
            if not row["firstLine"]:
                problems.append(f"{where}: Create is not on its row's first line")
            if operator and row["phraseDy"] is not None:
                problems.append(f"{where}: an operator sees a lock phrase")
            if not operator and (row["phraseDy"] is None or row["phraseDy"] > 24):
                problems.append(f"{where}: Create {row['phraseDy']} px from its row's phrase")
            outside = [part for part, ok in row["inside"].items() if ok is False]
            if outside:
                problems.append(f"{where}: past the row's edge: {outside}")
    assert not problems, "\n".join(problems)


def test_in_a_browser_no_row_of_settings_puts_words_beside_its_fields(dl, tmp_path, monkeypatch):
    """The first-use walk's Settings findings (the UI sweep of 2026-11-22),
    as the dashboard draws them for an operator with nothing set, at the
    walk's windows (the owner's, his Firefox width, the laptops, a portrait
    column and a phone): no control cut, overlapped or squeezed (the layout
    rules' gate). Their shapes are visual review since LR1a and LR1f (the
    PLAN's §5.2; reported with the stop's screenshot, never failed): no text
    block of 100 characters or more beside a field or button (the registry's
    words beside its box at 1850 x 960), no control centred in a row much
    taller than itself (Check in the 115 px set row at 390 x 844), no group
    split over lines; in every row the name's words end above the row's box,
    Check and Save share one line, and a line with nothing to say (no
    result, no lock) is not drawn (its rule looked for an empty container
    that always holds the block's own element, so each empty line was drawn
    0 px tall and still took a gap; ``shape-pin``). Was a failure on 8e4c7b6."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import layout_problems, node_with_playwright, walk_ui
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "settings.json"))
    rows_js = """() => [...document.querySelectorAll('.shep-dl-row')].map((row) => {
      const box = (s) => { const e = row.querySelector(s); return e && e.getClientRects().length
        ? e.getBoundingClientRect() : null; };
      const name = box('.shep-dl-name p'), field = box('input, textarea');
      const check = box('[id^="dl_check_"]'), save = box('[id^="dl_save_"]');
      // A line with nothing to say takes no room (its block drawn 0 px tall still took a gap).
      const empties = [...row.querySelectorAll('.shep-dl-main > *')].filter((e) =>
        e.getClientRects().length && e.getBoundingClientRect().height < 0.5).map((e) => e.id || e.className);
      return { id: row.id, above: !!name && !!field && name.bottom <= field.top + 0.5,
               oneLine: !!check && !!save && Math.abs(check.top - save.top) < 1, empties };
    })"""
    sizes = ([1850, 960], [1550, 830], [1366, 768], [1280, 720], [1440, 1600])
    stops = [{"size": size, "page": "settings", "focus": False} for size in sizes]
    with served(create_gradio_app(), **mount_options()) as base:
        seen = walk_ui(base[:-len("gradio_api")], tmp_path, stops, extra_js=rows_js)
    rules = ("beside", "narrow-box", "overlap", "orphan", "centred", "split-group", "clipped")
    from tests.fixtures.review import finding, record

    # The rows' shapes are reported before the gate is asserted (the review of LR1: recorded after
    # it, a gate failure skipped them).
    for stop in seen:
        record([finding("shape-pin", f"{row['id']}: " + ", ".join(
                    words for words, off in (("the name's words not above the row's box", not row["above"]),
                                             ("Check and Save not on one line", not row["oneLine"]),
                                             (f"lines with nothing to say drawn: {row['empties']}", row["empties"]))
                    if off), where=f"settings {stop['size']}", stop=stop)
                for row in stop["extra"] if not (row["above"] and row["oneLine"] and row["empties"] == [])])
    found = layout_problems(seen, rules=rules)
    for stop in seen:
        assert len(stop["extra"]) == len(KEYS), stop
    assert found == [], found


#: Each Data locations row as drawn: its Set-to box, Check, Save and Create (when offered), the
#: path in effect (its lines and left edge), the name column and the facts (read by what is in
#: effect, their first part: their left edge, width and top, also where a set row's grid draws
#: no box for the facts' column); and the panel's body and "Where these are kept ›".
_COLUMNS_JS = """() => {
  const rect = (e) => e && e.getClientRects().length ? e.getBoundingClientRect() : null;
  const lines = (e) => { const r = document.createRange(); r.selectNodeContents(e);
    return new Set([...r.getClientRects()].filter((q) => q.width > 1).map((q) => Math.round(q.bottom))).size; };
  const at = (q) => q && { left: q.left, right: q.right, top: q.top, bottom: q.bottom };
  const rows = [...document.querySelectorAll('.shep-dl-row')].map((row) => {
    const path = row.querySelector('.shep-dl-facts .shep-dl-path');
    return { id: row.id, box: at(rect(row.querySelector('[id^="dl_box_"] :is(input, textarea)'))),
             change: at(rect(row.querySelector('.shep-dl-change'))),
             check: at(rect(row.querySelector('[id^="dl_check_"]'))),
             save: at(rect(row.querySelector('[id^="dl_save_"]'))),
             create: at(rect(row.querySelector('[id^="dl_create_"]'))),
             name: at(rect(row.querySelector('.shep-dl-left'))),
             facts: at(rect(row.querySelector('[id^="dl_state_"]'))),
             path: path && { lines: lines(path), left: rect(path).left } };
  });
  const body = document.querySelector('#shep-dl-bd');
  return { rows, body: at(rect(body)), where: at(rect(document.querySelector('#dl_where summary'))),
           cue: !!body && (body.hasAttribute('data-shep-more') || !!body.closest('[data-shep-more]')
                           || !!body.querySelector('[data-shep-more]')) };
}"""


def _columns_problems(stop) -> list:
    """**The rows share their columns** (the sweep's L7, C3): every row's box starts and ends
    where the other rows' do (a set row's Change… starts there, in its box's place: the owner's
    decision of 2026-11-24), and its Check and Save start where theirs do; each Create starts
    at its box's left edge (a line of its own under it) or where every other Create beside Save
    starts. Facts that hold a path in effect are never narrower than the name beside them
    (LOOK2-2: 288 px beside a name of 504 at 1550 x 830, the path 8 lines a row): beside it
    or under it, where the path starts on the box's edge."""
    problems, where = [], stop["size"]
    rows = stop["extra"]["rows"]
    for part in ("box", "check", "save"):
        for edge in (("left", "right") if part == "box" else ("left",)):
            xs = {row["id"]: round(row[part][edge]) for row in rows if row[part]}
            if (part, edge) == ("box", "left"):
                # A set row's Change… stands in its box's place (the owner's decision of 2026-11-24).
                xs.update({row["id"]: round(row["change"]["left"]) for row in rows
                           if not row["box"] and row["change"]})
            if len(xs) > 1 and max(xs.values()) - min(xs.values()) > 1:
                problems.append(f"{where}: the rows' {part} {edge} edges differ: {xs}")
    beside = {row["id"]: round(row["create"]["left"]) for row in rows
              if row["create"] and row["box"] and row["create"]["top"] < row["box"]["bottom"]}
    if beside and max(beside.values()) - min(beside.values()) > 1:
        problems.append(f"{where}: Create beside Save starts at {beside}")
    for row in rows:
        if row["create"] and row["id"] not in beside and abs(row["create"]["left"] - row["box"]["left"]) > 1:
            problems.append(f"{where} {row['id']}: Create under its box starts off its edge")
        path, facts, name = row["path"], row["facts"], row["name"]
        side = bool(path) and facts["left"] >= name["right"] and facts["top"] < name["bottom"]
        if side and facts["right"] - facts["left"] < name["right"] - name["left"] - 0.5:
            problems.append(f"{where} {row['id']}: the path's facts are narrower than the name beside "
                            f"them ({path['lines']} lines)")
        start = row["box"] or row["change"]
        if path and not side and abs(path["left"] - start["left"]) > 1:
            problems.append(f"{where} {row['id']}: the path under the name starts off the box's edge")
    return problems


@pytest.mark.parametrize("operator", [True, False], ids=["operator", "read-only"])
def test_in_a_browser_the_rows_share_their_columns_and_a_path_reads(dl, tmp_path, monkeypatch,
                                                                    operator):
    """The sweep's L7 check (C3, a regression of a4dc77d): each row's Set-to box took what
    Create and its suggestion left on its line, so at 1850 x 960 the four boxes ended at 425,
    441, 457 and 845 px (nothing set) and the Import row's at 458 against 846 (configured), and
    Check and Save stood at a different x in every row (d3040ca: one column). LOOK2-2: with a
    path in effect, the facts beside the name got what the name's 56ch left: 159 px at 1550 x
    830, the path 8 lines a row and two rows in view. For an operator, the results registry
    set at start (a long path) and the other folders not set (Create offered), at the owner's
    windows, a laptop and the display floor: the rows share their columns
    (`_columns_problems`), and at the owner's window all its rows and "Where these are kept
    ›" stay in the panel's body or the body says more is below (SW-LK1's done-when; five rows,
    which run past it, since the Datasets round's source files folder, 2026-11-29; six since
    the package round's transfer folder, 2026-12-01, here set at start and not there now, its
    path under "○ Not there now" read as the registry's is). The same
    for a read-only viewer, whose paths are
    hidden and whose rows say why they are locked (the sweep's L7 check, D6: each row's lock
    line under its buttons made the body 28 px taller than its room at 1850 x 960)."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import node_with_playwright, walk_ui
    from tests.fixtures.operator_access import DEPLOYMENT_MODE, operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    if operator:
        operator_mode(monkeypatch)
    else:
        monkeypatch.delenv(DEPLOYMENT_MODE, raising=False)
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "settings.json"))
    registry = tmp_path / "a-results-registry-folder-kept-on-the-server" / "for-the-cohort-versions" / "registry"
    registry.mkdir(parents=True, mode=0o700)
    monkeypatch.setenv(ENV["registry"], str(registry))
    # The package round (2026-12-01): a transfer folder set at start whose drive is unplugged.
    monkeypatch.setenv(ENV["transfer_dir"], str(tmp_path / "media" / "usb-drive-unplugged"))
    sizes = ([1850, 960], [1550, 830], [1366, 768], [1280, 720])
    stops = [{"size": size, "page": "settings", "focus": False} for size in sizes]
    with served(create_gradio_app(), **mount_options()) as base:
        seen = walk_ui(base[:-len("gradio_api")], tmp_path, stops, extra_js=_COLUMNS_JS)
    problems = []
    for stop in seen:
        rows = stop["extra"]["rows"]
        assert len(rows) == len(KEYS) and all((row["box"] and row["check"]) or row["change"]
                                              for row in rows), stop
        assert [row["id"] for row in rows if row["path"]] == (
            ["dl_row_registry", "dl_row_transfer_dir"] if operator else []), stop
        assert [row["id"] for row in rows if row["create"]] == [
            "dl_row_workspaces_root", "dl_row_intake_dir", "dl_row_sources_dir"], stop
        problems += _columns_problems(stop)
        if stop["size"] == "1850x960":
            # SW-LK1's done-when: every row and its links in view, or the region says more is
            # below (the shared scroll cue). Five rows since the source files folder (the
            # Datasets round, 2026-11-29), six since the transfer folder (2026-12-01), run past
            # the owner's window, with the cue.
            body, last = stop["extra"]["body"], stop["extra"]["where"]
            if last["bottom"] > body["bottom"] + 0.5 and not stop["extra"]["cue"]:
                problems.append(f"1850x960: Where these are kept › ends at {last['bottom']}, the body at "
                                f"{body['bottom']}, with no scroll cue")
    assert not problems, "\n".join(problems)


#: Each Data locations row as drawn: its Change… and its "Advanced: source ›" (each line's first
#: glyph box and its baseline: the box's top plus its font's ascent), a read-only row's phrase
#: beside "🔒 Change…", the name, what is in effect, the line Change… stands in, the bottom of
#: the row's content, and the row's height as drawn and, for a marked row, as drawn without
#: its mark (`__BESIDE__`, `data_locations.BESIDE`, put back before anything is painted): the
#: head, then Change… on a line of its own.
_SHARED_LINE_JS = """() => {
  const pen = document.createElement('canvas').getContext('2d');
  const rect = (e) => e && e.getClientRects().length ? e.getBoundingClientRect() : null;
  const at = (q) => q && { left: q.left, right: q.right, top: q.top, bottom: q.bottom };
  const line = (e) => { const q = rect(e); if (!q) { return null; }
    const range = document.createRange(); range.selectNodeContents(e);
    const glyph = [...range.getClientRects()].find((r) => r.width > 0), s = getComputedStyle(e);
    pen.font = `${s.fontWeight} ${s.fontSize} ${s.fontFamily}`;
    return { ...at(q), text: glyph.top, base: glyph.top + pen.measureText('Hg').fontBoundingBoxAscent }; };
  return [...document.querySelectorAll('.shep-dl-row')].map((row) => {
    const s = getComputedStyle(row);
    const seen = { id: row.id, change: line(row.querySelector('button.shep-dl-change')),
                   phrase: at(rect(row.querySelector('.shep-dl-chg .shep-reason'))),
                   adv: line(row.querySelector('[id^="dl_adv_"] summary')),
                   advBlock: at(rect(row.querySelector('[id^="dl_adv_"]'))),
                   name: at(rect(row.querySelector('.shep-dl-head > .shep-dl-left'))),
                   state: at(rect(row.querySelector('[id^="dl_state_"]'))),
                   set: at(rect(row.querySelector('.shep-dl-set'))),
                   end: rect(row).bottom - parseFloat(s.paddingBottom) - parseFloat(s.borderBottomWidth),
                   height: rect(row).height };
    if (row.hasAttribute('__BESIDE__')) {
      row.removeAttribute('__BESIDE__');
      seen.unmarked = rect(row).height;
      row.setAttribute('__BESIDE__', '');
    }
    return seen;
  });
}"""


def _shared_line_problems(stop) -> list:
    """**A set row's actions share the line its facts end on** (the owner's request of
    2026-11-25): where the facts stand beside the name and the name column holds Change… (a
    read-only row's "🔒 Change…" with its phrase) on one line, Change… (on the boxes' column, one
    x in every row) and "Advanced: source ›" stand on one line (tops within 2 px, one baseline)
    under both parts above them, and that line is the row's last; elsewhere (the facts under
    the name, or a name column too narrow for Change… and its phrase) Change… stays under
    "Advanced: source ›", as before. In every row "🔒 Change…" and its phrase share a line, and
    no row is taller than it is drawn without the shared line (DL-1: from 1280 to 1350 wide a
    read-only row's phrase went under "🔒 Change…" in the name column, each row 15 to 24 px
    taller, and at 1340 x 800 the panel's last line fell out of view)."""
    problems, where = [], stop["size"]
    rows = [row for row in stop["extra"] if row["change"]]
    lefts = {row["id"]: round(row["change"]["left"]) for row in rows}
    if len(set(lefts.values())) > 1:
        problems.append(f"{where}: Change… starts at {lefts}")
    for row in rows:
        change, adv, name, state, phrase = (row["change"], row["adv"], row["name"], row["state"],
                                            row["phrase"])
        if row.get("unmarked") is not None and row["height"] > row["unmarked"] + 0.5:
            problems.append(f"{where} {row['id']}: {row['height']:.0f} px tall, "
                            f"{row['unmarked']:.0f} px without the shared line")
        if phrase and not (phrase["top"] < change["bottom"] - 0.5
                           and change["top"] < phrase["bottom"] - 0.5):
            problems.append(f"{where} {row['id']}: its phrase (top {phrase['top']:.1f}) is not on "
                            f"the line of 🔒 Change… (top {change['top']:.1f})")
            continue
        # The name column holds Change… and its phrase: they end within its right edge.
        holds = max(change["right"], phrase["right"] if phrase else 0) <= name["right"] + 0.5
        beside = state["left"] >= name["right"] - 1 and state["top"] < name["bottom"] - 1
        if not (beside and holds):
            if change["top"] < adv["bottom"] - 0.5:
                problems.append(f"{where} {row['id']}: drawn as before, Change… is not under "
                                "Advanced")
            continue
        if abs(change["text"] - adv["text"]) > 2 or abs(change["base"] - adv["base"]) > 1:
            problems.append(f"{where} {row['id']}: Change… (top {change['text']:.1f}, baseline "
                            f"{change['base']:.1f}) and Advanced (top {adv['text']:.1f}, baseline "
                            f"{adv['base']:.1f}) are not on one line")
        if change["top"] < name["bottom"] - 0.5 or row["advBlock"]["top"] < state["bottom"] - 0.5:
            problems.append(f"{where} {row['id']}: the shared line is not under both parts")
        if row["end"] > max(row["set"]["bottom"], row["advBlock"]["bottom"]) + 0.5:
            problems.append(f"{where} {row['id']}: the row goes on under its shared line")
    return problems


@pytest.mark.parametrize("operator", [True, False], ids=["operator", "read-only"])
def test_a_set_rows_change_shares_the_line_its_facts_end_on(dl, tmp_path, monkeypatch, operator):
    """The owner's request of 2026-11-25 (LOOK5's "Change…"): in a set row whose facts stand
    beside its name, "Change…" on the left (the boxes' column) stood a line under "Advanced:
    source ›" on the right, the last line of each part, so each set row took a line more than it
    needed. Every row set (the workspaces folder and the registry when the service started, the
    import, source files, transfer and evidence folders saved here), for an operator and a
    read-only viewer ("🔒
    Change…" with its phrase), at the owner's window, his Firefox width, 1340 x 800 (a read-only
    name column too narrow for "🔒 Change…" and its phrase) and the display floor: beside, the
    two stand on one line under both parts and end the row; stacked (configured at 1340 and at
    the floor, two read-only rows there) or where the name column cannot hold Change… and its
    phrase, Change… stays under "Advanced: source ›" (`_shared_line_problems`). Fails on
    19785e1, which has no shared line (Change… a line, 29 px, under Advanced), and on 12d60bc
    (DL-1): at 1340 x 800 and 1280 x 720 the read-only phrase went under "🔒 Change…", each such
    row 15 to 24 px taller than without the shared line."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import node_with_playwright, walk_ui
    from tests.fixtures.operator_access import DEPLOYMENT_MODE
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "settings.json"))
    folders = {key: tmp_path / "data-locations" / key for key in KEYS}
    for folder in folders.values():
        folder.mkdir(parents=True, mode=0o700)
    for key in ("workspaces_root", "registry"):
        monkeypatch.setenv(ENV[key], str(folders[key]))
    request = operator_request(monkeypatch)
    for key in ("intake_dir", "sources_dir", "transfer_dir", "training_evidence_dirs"):
        _parts(dl, dl._on_save(key, str(folders[key]), request))
    if not operator:
        monkeypatch.delenv(DEPLOYMENT_MODE)
    sizes = ([1850, 960], [1550, 830], [1340, 800], [1280, 720])
    stops = [{"size": size, "page": "settings", "focus": False} for size in sizes]
    with served(create_gradio_app(), **mount_options()) as base:
        seen = walk_ui(base[:-len("gradio_api")], tmp_path, stops,
                       extra_js=_SHARED_LINE_JS.replace("__BESIDE__", dl.BESIDE))
    problems = []
    for stop in seen:
        assert [row["id"] for row in stop["extra"] if row["change"]] == [f"dl_row_{k}" for k in KEYS], stop
        if stop["size"] in ("1850x960", "1550x830"):
            # The owner's window and his Firefox width: every row's facts beside its name.
            assert all(row["state"]["top"] < row["name"]["bottom"] for row in stop["extra"]), stop
        problems += _shared_line_problems(stop)
    assert not problems, "\n".join(problems)


#: Settings left for Diagnosis and opened again, each set row read as it stood before (settled)
#: and at each of the first eight frames of the new open: drawn or not, its mark
#: (`__BESIDE__`), its height and where its Change… stands in it.
_REOPEN_JS = """async () => {
  const read = () => [...document.querySelectorAll('.shep-dl-row')]
    .filter((row) => row.querySelector('button.shep-dl-change'))
    .map((row) => { const drawn = row.getClientRects().length > 0, r = row.getBoundingClientRect();
      return { id: row.id, drawn, beside: row.hasAttribute('__BESIDE__'), height: drawn ? r.height : null,
               change: drawn ? row.querySelector('button.shep-dl-change').getBoundingClientRect().top - r.top : null }; });
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const before = read();
  document.querySelector('#shep-tab-clinical-button').click();
  for (let i = 0; i < 250 && document.querySelector('.shep-dl-row').getClientRects().length; i++) { await wait(20); }
  await wait(600);
  const hidden = read();
  const frames = await new Promise((done) => {
    const out = []; let n = 0;
    const tick = () => { out.push(read()); if (++n < 8) { requestAnimationFrame(tick); } else { done(out); } };
    document.querySelector('#shep-tab-settings-button').click();
    requestAnimationFrame(tick);
  });
  return { before, hidden, frames };
}"""


@pytest.mark.parametrize("operator", [True, False], ids=["operator", "read-only"])
def test_settings_opened_again_paints_the_set_rows_as_they_were_from_the_first_frame(
        dl, tmp_path, monkeypatch, operator):
    """DL-2 (the L8 close's final check, F1): while Settings was hidden each set row's mark (its
    facts beside its name, its Change… on the line of "Advanced: source ›") was dropped, as a row
    not drawn measured as not beside, and put back a frame after the row was drawn again, so on
    every open of Settings the rows were painted twice in the stacked arrangement and then
    jumped (30 px for an operator, 43 px read-only, at the owner's window). A row not drawn keeps
    its mark: every frame of the new open shows each set row as it stood before Settings was
    left (its mark, height and Change…'s place). Fails on bdc18b8: frames 0 and 1 unmarked."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import node_with_playwright, walk_ui
    from tests.fixtures.operator_access import DEPLOYMENT_MODE
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "settings.json"))
    folders = {key: tmp_path / "data-locations" / key for key in KEYS}
    for folder in folders.values():
        folder.mkdir(parents=True, mode=0o700)
    for key in ("workspaces_root", "registry"):
        monkeypatch.setenv(ENV[key], str(folders[key]))
    request = operator_request(monkeypatch)
    for key in ("intake_dir", "sources_dir", "transfer_dir", "training_evidence_dirs"):
        _parts(dl, dl._on_save(key, str(folders[key]), request))
    if not operator:
        monkeypatch.delenv(DEPLOYMENT_MODE)
    stops = [{"size": [1850, 960], "page": "settings", "focus": False}]
    with served(create_gradio_app(), **mount_options()) as base:
        (stop,) = walk_ui(base[:-len("gradio_api")], tmp_path, stops,
                          extra_js=_REOPEN_JS.replace("__BESIDE__", dl.BESIDE))
    seen = stop["extra"]
    before = {row["id"]: row for row in seen["before"]}
    # The owner's window: the set rows' facts beside their names, Change… on Advanced's line.
    assert len(before) == len(KEYS) and any(row["beside"] for row in before.values()), seen["before"]
    assert not any(row["drawn"] for row in seen["hidden"]), seen["hidden"]
    problems = []
    for n, frame in enumerate(seen["frames"]):
        for row in frame:
            if not row["drawn"]:
                continue
            was = before[row["id"]]
            if (row["beside"] != was["beside"] or abs(row["height"] - was["height"]) > 0.5
                    or abs(row["change"] - was["change"]) > 0.5):
                problems.append(f"frame {n} {row['id']}: beside {row['beside']}, {row['height']:.0f} px tall, "
                                f"Change… at {row['change']:.0f} (before: {was['beside']}, "
                                f"{was['height']:.0f} px, {was['change']:.0f})")
    assert any(row["drawn"] for frame in seen["frames"] for row in frame), seen["frames"]
    assert not problems, "\n".join(problems)


def test_the_settings_help_texts_meet_the_text_budget():
    """The UI sweep of 2026-11-22 (the text brief's §11): Settings' two help
    texts (Runtime settings' allocator and torch.compile) ran over the text
    layout's budget (items of 136 and 147 characters, a semicolon); every
    fact is kept as a term row of two bubble lines at most."""
    from src.webui.components import help as h
    from src.webui.components import runtime_settings as rs
    from tests.fixtures.review import copy_review

    # The budget is copy review (LR-S O1): reported, never failing; every fact kept is the gate's.
    for key, (_title, text) in rs.FIELD_HELP.items():
        copy_review("help-budget", f"help text {key}", h.budget_problems(text, h.TEXT_BUDGET))
    allocator, compile_ = rs.FIELD_HELP["allocator_preset"][1], rs.FIELD_HELP["torch_compile"][1]
    for fact in ("Restart Backend", "launch environment", "CPU run", "diagnosis"):
        assert fact.lower() in allocator.lower(), fact
    for fact in ("graph-break", "eager", "GATv2, the one architecture built today", "Restart"):
        assert fact in compile_, fact


# ---------------------------------------------------------------------------
# The transfer folder (the package round, 2026-12-01, lane P2: SPEC D.2, E.11)
# ---------------------------------------------------------------------------
def test_a_transfer_folder_not_there_now_reads_neutral_with_its_next_step(dl, monkeypatch,
                                                                         tmp_path):
    """D.2, E.11: a transfer folder saved while its USB drive was mounted and not there now (the
    drive unplugged) is a state of its own, never "Not usable": ○ Not there now with the folder
    set and its source, and the next step in the Problem's place, no refusal quoted; its box
    stays open ("Change to") to choose another folder, and the saved value stays. A read-only
    viewer reads the same state with the path hidden. Plugged in again, the row reads it in
    effect with no restart. A transfer folder refused for another reason (a file at its path)
    still reads ✕ Not usable with its Problem: told apart by the reader's flag
    (`FieldView.missing`), never by the words."""
    usb = tmp_path / "media" / "usb"
    usb.mkdir(parents=True)
    request = operator_request(monkeypatch)
    _parts(dl, dl._on_save("transfer_dir", str(usb), request))
    usb.rmdir()                                        # the drive is unplugged
    row = _parts(dl, dl._on_locations_open(request))[0]["transfer_dir"]
    state, saved = row["state"]["value"], "Saved in Settings"
    cells = _cells_text(state)
    assert cells["In effect"].endswith(f"{dl.NOT_THERE} {usb}\n{saved}"), cells
    assert "shep-st-neutral" in state and "shep-st-error" not in state
    assert cells[dl.NEXT_STEP] == dl.NOT_THERE_STEP and "Problem" not in cells, cells
    assert not any(word in state for word in ("Not usable", "does not exist", "refused"))
    assert ">Change to<" in row["key"]["value"] and "shep-dl-change" not in row["key"]["value"]
    assert row["box"]["interactive"] is True and row["save"]["interactive"] is True
    assert row["create"]["visible"] is False                # no suggested folder for it
    assert _saved_file()["applied"]["transfer_dir"] == str(usb)
    # Read-only: the same state, the path hidden.
    hidden = _parts(dl, dl._on_locations_open(gradio_request(server=("192.0.2.10", 8264))))[0]
    seen = _cells_text(hidden["transfer_dir"]["state"]["value"])
    assert seen["In effect"].endswith(f"{dl.NOT_THERE} {dl.PATH_HIDDEN} {saved}"), seen
    assert seen[dl.NEXT_STEP] == dl.NOT_THERE_STEP
    assert str(tmp_path) not in json.dumps(hidden["transfer_dir"], default=str)
    # Plugged in again: in effect, with no restart.
    usb.mkdir()
    cells = _cells_text(_parts(dl, dl._on_locations_open(request))[0]["transfer_dir"]["state"]
                        ["value"])
    assert cells["In effect"] == f"{usb.resolve()}\n{saved}" and dl.NEXT_STEP not in cells
    # Something else at its path: refused as any folder is.
    usb.rmdir()
    usb.write_text("not a folder")
    state = _parts(dl, dl._on_locations_open(request))[0]["transfer_dir"]["state"]["value"]
    cells = _cells_text(state)
    assert cells["In effect"].endswith(f"Not usable {usb}\n{saved}") and "shep-st-error" in state
    assert "not a directory" in cells["Problem"] and dl.NEXT_STEP not in cells


def test_a_page_says_the_transfer_folder_by_its_state_and_names_it_transfer(tmp_path):
    """D.2, D.6: `workspaces.setting_notice` chooses the transfer folder's notice by the
    reader's flags, never its words: unset, its setup notice; not there now (`missing`), its
    own neutral notice, whose cause and phrase are their own (`renderers.REASONS`: "Transfer
    folder not found"); refused for another reason, "The transfer folder cannot be used." (kind
    error) with its own phrase; usable, none. A server text that names a path in it is shown
    under ``<transfer>`` (`workspaces.path_roots`), never as "a server path"."""
    from src.webui.components import renderers as r
    from src.webui.components import workspaces as w

    usb = tmp_path / "usb"
    environ = {"SHEPHERD_TRANSFER_DIR": str(usb)}
    unset = w.setting_notice(server_settings.transfer_directory({}))
    assert (unset["key"], unset["kind"], r.reason_key(unset)) == (
        "transfer_dir", "neutral", "transfer_dir")
    assert r.REASON_PHRASES["transfer_dir"] == "Needs a transfer folder"
    gone = w.setting_notice(server_settings.transfer_directory(environ))
    assert (gone["key"], gone["kind"], r.reason_key(gone)) == (
        "transfer_dir_missing", "neutral", "transfer_dir_missing")
    assert (gone["summary"], gone["action"]) == (
        server_settings.TRANSFER_DIR_MISSING_NOTICE.summary,
        server_settings.TRANSFER_DIR_MISSING_NOTICE.action)
    assert r.REASON_PHRASES["transfer_dir_missing"] == "Transfer folder not found"
    assert ">Transfer folder not found<" in r.reason_phrase(gone, control="shep-pk-import")
    usb.write_text("not a folder")
    broken = w.setting_notice(server_settings.transfer_directory(environ))
    assert (broken["kind"], broken["summary"], r.reason_key(broken)) == (
        "error", "The transfer folder cannot be used.", "transfer_dir_unusable")
    assert r.REASON_PHRASES["transfer_dir_unusable"] == "Transfer folder not usable"
    usb.unlink()
    usb.mkdir()
    assert w.setting_notice(server_settings.transfer_directory(environ)) is None
    said = w.redact_server(f"Not exported: {usb / 'demo-20261201'} is there already.",
                           w.path_roots(environ))
    assert said == "Not exported: <transfer>/demo-20261201 is there already.", said


def test_a_save_with_nothing_more_to_say_is_a_toast_and_its_row_draws_no_line(dl, monkeypatch,
                                                                                tmp_path):
    """**Data locations' bare "Saved"** (PLAN §6, the toast-only list; LR4, 2026-12-09). A Save
    or a Create whose outcome is only that the value was saved (no apply to report) said "Saved"
    as the row's outcome line, while the row's own facts show the saved value. It is a toast now,
    through the one entry point (Success, the subject the row's name), and the row draws no line;
    an outcome with more to say ("Saved and in effect", a wait and its reason, a refusal) stays
    in the row and raises no toast."""
    from src.api.services import data_locations as service
    from src.api.services.data_locations import SaveAndApply
    from src.utils.settings_store import ApplyOutcome, SaveOutcome
    from src.webui.components import notify

    raised = []
    monkeypatch.setattr(notify, "toast", lambda level, message: raised.append((level, message)))
    request = operator_request(monkeypatch)
    folder = tmp_path / "ws"
    folder.mkdir()
    monkeypatch.setattr(service, "save_and_apply",
                        lambda values, environ=None: SaveAndApply(SaveOutcome(True, "Saved."), None))
    rows, _ = _parts(dl, dl._on_save("workspaces_root", str(folder), request))
    assert rows["workspaces_root"]["result"]["value"] == ""
    assert raised == [(notify.SUCCESS, "Workspaces folder saved.")]
    # More to say: the row's line, no toast.
    raised.clear()
    monkeypatch.setattr(service, "save_and_apply", lambda values, environ=None: SaveAndApply(
        SaveOutcome(True, "Saved."), ApplyOutcome(True, True, "Applied.", ("workspaces_root",), {})))
    rows, _ = _parts(dl, dl._on_save("workspaces_root", str(folder), request))
    assert "Saved and in effect" in rows["workspaces_root"]["result"]["value"] and raised == []


def test_in_a_browser_a_read_only_rows_locked_buttons_and_their_phrase_are_seen_together(
        dl, tmp_path, monkeypatch):
    """**S-A** (LR1's recheck; checkpoint A, the owner's answer 1 (b) of 2026-12-09: the reader
    must see which control a phrase explains, a reason several controls share said once, grouped
    with them). Read-only, each row with nothing set draws its locked box, Check and Save and the
    phrase "Operator controls only" that names them. The phrase was a group of the row's bar of
    its own, so where Check and Save stood beside the box it went under the box, from its edge:
    on the evidence folders' row (a box of two lines) a line under Check and Save, and brought
    into view the two were not seen together (1550 x 830 to 1280 x 640, 9106553). In a real
    browser, a request D8 refuses, at the owner's windows, the display floor, a short window and
    a phone: no locked control of Data locations and its words fail the gate's ``adjacency``."""
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import READ_ONLY_HEADERS, layout_problems, node_with_playwright, walk_ui
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "settings.json"))
    sizes = ([1850, 960], [1550, 830], [1366, 768], [1280, 720], [1280, 640], [320, 568])
    stops = [{"size": size, "page": "settings", "focus": False} for size in sizes]
    locked_js = """() => [...document.querySelectorAll('button[id^="dl_check_"]')]
      .filter((b) => b.disabled && b.innerText.includes('🔒')).length"""
    with served(create_gradio_app(), **mount_options()) as base:
        seen = walk_ui(base[:-len("gradio_api")], tmp_path, stops, headers=READ_ONLY_HEADERS,
                       extra_js=locked_js)
    assert all(s["extra"] == len(KEYS) for s in seen), [s["extra"] for s in seen]
    found = [line for line in layout_problems(seen, rules=("adjacency",)) if "#dl_" in line]
    assert found == [], "\n".join(found)


#: Settings › Data locations at the owner's window for an operator, the first row's In effect
#: cell drawn with each of ``process.argv[3]``'s cells (JSON, ``[name, html]``: `effect_html`'s
#: own words): a path's lines where the cell is as wide as the path's one line and 4 px, and the
#: gap between a value and the source after it on its line.
_EFFECT_LINE_JS = r"""
const { chromium } = require('playwright');
const QUEUE_JS = __QUEUE_JS__;
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1850, height: 960 } });
  await page.addInitScript(QUEUE_JS);
  await page.goto(process.argv[2]);
  await page.click('#shep-tab-settings-button');
  await page.waitForSelector('#dl_state_workspaces_root dd', { state: 'visible', timeout: 60000 });
  await page.waitForFunction(() => window.__shepQueue.idle(), null, { timeout: 60000 });
  const out = await page.evaluate((cells) => {
    const dd = document.querySelector('#dl_state_workspaces_root dd'), seen = {};
    const lines = (e) => new Set([...e.getClientRects()].filter((q) => q.width > 0.5)
      .map((q) => Math.round(q.top))).size;
    for (const [name, html] of cells) {
      dd.innerHTML = html;
      dd.style.width = '4000px';
      const code = dd.querySelector('code'), value = dd.querySelector('.shep-dl-v'), source = dd.querySelector('.shep-dl-src');
      const one = code ? code.getBoundingClientRect().width : null;
      const gap = source ? source.getBoundingClientRect().left - value.getBoundingClientRect().right : null;
      if (code) { dd.style.width = `${one + 4}px`; }
      seen[name] = { one, gap, lines: code ? lines(code) : null };
    }
    return seen;
  }, JSON.parse(process.argv[3]));
  console.log(JSON.stringify(out));
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
"""


def test_in_a_browser_a_path_in_effect_that_fits_its_cell_is_drawn_on_one_line(dl, tmp_path, monkeypatch):
    """**A path broken though it fits** (checkpoint B, 2026-12-11, the gate's ``token-break``):
    at 2560 x 1440 the empty state's registry path In effect, 770 px of glyphs in a 774 px cell,
    was drawn over two lines, its last piece alone on the second: the value's 8 px gap before
    its source (39c33b72) stayed after a path whose source starts a line of its own (D13), and
    after a value with no source, so the line needed 8 px past the path. The gap is drawn only
    where the source follows on the value's line. In a real browser, In effect's cell as wide as
    its path's one line and 4 px: the path on one line, with its source under it and alone; a
    value in words keeps its gap before its source (fails on 366ed90: two lines)."""
    import src.webui.components.data_locations as dlm
    from src.webui.app import create_gradio_app, mount_options
    from tests.fixtures.browser import QUEUE_JS, node_with_playwright, run_node
    from tests.fixtures.operator_access import operator_mode
    from tests.fixtures.served_page import served

    if node_with_playwright() is None:
        pytest.skip("Node with Playwright is not installed")
    operator_mode(monkeypatch)
    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "settings.json"))
    path = dlm._value_html("/srv/shepherd/a-long-folder-name/data/registry")
    source = f'<span class="shep-dl-src">{dlm.SOURCE_WORDS[server_settings.SOURCE_ENVIRONMENT]}</span>'
    cells = [["path, source", dlm.effect_html(path, source, path=True)],
             ["path alone", dlm.effect_html(path, "", path=True)],
             ["words, source", dlm.effect_html(dlm.PATH_HIDDEN, source, path=False)]]
    with served(create_gradio_app(), **mount_options()) as base:
        seen = run_node(_EFFECT_LINE_JS.replace("__QUEUE_JS__", json.dumps(QUEUE_JS)), tmp_path,
                        base[:-len("gradio_api")], json.dumps(cells))
    assert seen["path, source"]["lines"] == 1 and seen["path alone"]["lines"] == 1, seen
    assert seen["words, source"]["gap"] >= 8, seen
