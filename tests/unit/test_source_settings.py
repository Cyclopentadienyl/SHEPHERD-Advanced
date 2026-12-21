"""
The Datasets round's settings (T01): source URLs, the source files folder, a per-key apply
=========================================================================================
`docs/working/datasets-pipeline/INTERFACE_SPEC.md` §2.1 and §5.2. What these pin:

- **a source URL carries no credentials** (`src.config.kg_sources.check_source_url`): no user
  name or password, query or fragment, http or https only, at most four per role and 2,048
  characters each, every refusal naming the role and the URL without what it refuses;
- **four layers, each attributed** (`load_ontology_settings`, `OntologySettings.url_layers`):
  an explicit ``config_path`` over the URLs saved in Datasets, those over the default YAML,
  the YAML over the built-in list; a role an explicit YAML leaves out falls back; a saved
  settings file that cannot be read refuses the read;
- **the source files folder** (`sources_dir`, ``SHEPHERD_SOURCES_DIR``): resolved as every data
  location is (the environment at start wins, its saved value held back), outside the
  repository, and **kept apart** from the workspaces folder and the registry;
- **an apply is key by key** (`settings_store.APPLY_GATES`): a source URL is applied while a
  GPU job holds the slot and a CUDA holder holds the GPU lock; saving one location leaves
  another's pending change pending; the workspaces folder waits for a data job; every
  existing key keeps every GPU check it had;
- **public shapes are kept**: `ApplyOutcome.applied/.pending/.message` and the view's
  ``pending_reason`` (the route, ``deployment_settings.py --json``), with ``applied_keys`` and
  ``pending_reasons`` added;
- **one file, read alike**: concurrent saves of URL and path keys from real processes lose
  nothing (the file's real ``flock``), and a new process reads what was saved;
- **the transfer folder is kept apart** (the package round, 2026-12-01, lane P2, D.5) from the
  workspaces, import and source files folders and the registry, both ways, each pair said in
  the words of its newer key (`server_settings.APART_WHY`), and its change waits for a data
  job only.

The tests marked "needs the job runner's slots" drive the real `TrainingManager` through
`run_with_slots` and `busy_reason(resource)` (§2.7, the jobs lane), its processes stand-ins:
a GPU job, a data job, and slots a restart has closed. The others stand a runner in that
answers the same two calls, and refuses a resource the runner has not, as it does.

Every test reads and writes a settings file of its own (`tests/conftest.py` points
``SHEPHERD_SETTINGS_FILE`` at an empty directory of its own).

Module: tests/unit/test_source_settings.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.config import deployment_settings as ds
from src.config import kg_sources
from src.config import server_settings as ss
from src.config.deployment_settings import ENV_SETTINGS_FILE, FORMAT

REPO = Path(__file__).resolve().parents[2]
HPO = "https://purl.obolibrary.org/obo/hp.obo"
MONDO = "https://purl.obolibrary.org/obo/mondo.obo"
MIRROR = "https://mirror.example.org/obo"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _settings_path() -> Path:
    return Path(os.environ[ENV_SETTINGS_FILE])


def _write(applied: dict, saved: dict | None = None, path: Path | None = None) -> Path:
    """A saved settings file as the one writer writes it."""
    path = path or _settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": FORMAT, "applied": applied,
                                "saved": dict(applied) if saved is None else saved}),
                    encoding="utf-8")
    return path


def _read() -> dict:
    return json.loads(_settings_path().read_text(encoding="utf-8"))


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """A folder outside the repository for each data location, none set in the environment."""
    for variable in ss.SAVED_VARIABLES.values():
        monkeypatch.delenv(variable, raising=False)
    made = {}
    for name in ("workspaces", "registry", "intake", "sources", "transfer", "other", "evidence"):
        (tmp_path / name).mkdir()
        made[name] = (tmp_path / name).resolve()
    return made


class Slots:
    """The job runner's two slots as `data_locations` asks them (`run_with_slots`,
    `busy_reason(resource)`, §2.7): `busy` maps a resource to its reason. A resource
    the runner has not is refused, as the runner refuses it, so a gate it cannot
    answer never passes."""

    def __init__(self):
        self.busy = {}
        self.asked = []

    def run_with_slots(self, action):
        return action(self.busy_reason)

    def busy_reason(self, resource="gpu"):
        from src.api.services import training_manager as tm

        if resource not in tm.RESOURCES:
            raise ValueError(f"{resource!r} is not a resource of the job runner")
        self.asked.append(resource)
        return self.busy.get(resource)


@pytest.fixture
def service(monkeypatch):
    """`src.api.services.data_locations` with a stand-in runner (`Slots`)."""
    from src.api.services import data_locations

    slots = Slots()
    monkeypatch.setattr(data_locations, "training_manager", slots)
    data_locations.slots = slots
    return data_locations


GPU_JOB = "training is running in this service's job runner (job training-1)"
DATA_JOB = "a workspace build is running in this service's job runner (job build-1)"


# ---------------------------------------------------------------------------
# A source URL carries no credentials (A06)
# ---------------------------------------------------------------------------
class TestTheSourceUrlRule:

    @pytest.mark.parametrize("url, says, hidden", [
        ("https://alice:s3cret@mirror.example.org/hp.obo", "a user name or password",
         ("alice", "s3cret")),
        ("https://alice@mirror.example.org/hp.obo", "a user name or password", ("alice",)),
        ("https://:s3cret@mirror.example.org/hp.obo", "a user name or password", ("s3cret",)),
        ("https://mirror.example.org/hp.obo?X-Amz-Signature=abc123", "a query",
         ("X-Amz", "abc123")),
        ("https://mirror.example.org/hp.obo?", "a query", ()),
        ("https://mirror.example.org/hp.obo#token=abc123", "a fragment", ("abc123",)),
        ("https://u:p@mirror.example.org/hp.obo?sig=abc123#xyz789",
         "a user name or password, a query and a fragment", ("u:p", "abc123", "xyz789")),
    ], ids=["user-password", "user", "password", "query", "empty-query", "fragment", "all"])
    def test_credentials_a_query_and_a_fragment_are_refused_never_quoted(self, url, says, hidden):
        with pytest.raises(ValueError) as caught:
            kg_sources.normalise_source_urls({"hpo": [HPO, url]})
        words = str(caught.value)
        assert words.startswith("the source URL for hpo is refused: "), words
        assert "https://mirror.example.org/hp.obo carries " + says in words, words
        for secret in hidden:
            assert secret not in words, secret

    @pytest.mark.parametrize("url, says", [
        ("ftp://mirror.example.org/hp.obo", "has the scheme 'ftp'"),
        ("file:///srv/hp.obo", "has the scheme 'file'"),
        ("mirror.example.org/hp.obo", "has the scheme '(none)'"),
        ("https:///hp.obo", "names no host"),
        ("https://mirror.example.org/h p.obo", "holds a space or a control character"),
        ("http://[::1/hp.obo", "is not a well-formed URL"),
        ("", "is empty"),
    ], ids=["ftp", "file", "no-scheme", "no-host", "space", "malformed", "empty"])
    def test_another_scheme_no_host_or_a_broken_url_is_refused(self, url, says):
        with pytest.raises(ValueError, match="the source URL for mondo is refused") as caught:
            kg_sources.normalise_source_urls({"mondo": [url]})
        assert says in str(caught.value)

    @pytest.mark.parametrize("url", [
        "https://alice:s3cret@mirror.example\u2100org/hp.obo",
        "https://alice:s3cret@mirror.example.org\uff0fhp.obo",
        "https://alice:s3cret@mirror.example.org\uff1a8443/hp.obo",
        "https://alice:s3c[ret]@mirror.example.org/hp.obo",
        "https://alice:s3cret@[mirror.example.org/hp.obo",
        "https://alice:s3cret@mirror.example.org:99999/hp.obo",
        "https://alice:s3cret@mirror.example.org:x/hp.obo",
    ], ids=["nfkc-host", "full-width-slash", "full-width-colon", "bracket-in-password",
            "open-bracket", "port-out-of-range", "port-not-a-number"])
    def test_a_url_that_cannot_be_read_is_refused_never_quoting_its_credentials(self, folders,
                                                                                url):
        """The lane's review, S4: a URL the parser cannot read was refused with the parser's
        own words, which quote the whole netloc for a host NFKC normalisation changes (a
        full-width colon or slash, as an input method types it), user name and password
        included, and that text reached the Settings save's refusal and the saved file's read.
        The words are this module's: the reason, and the URL only as `_named` gives it."""
        from src.utils import settings_store

        refusals = []
        for refuse in (kg_sources.check_source_url, kg_sources.check_url_scheme,
                       lambda u: kg_sources.normalise_source_urls({"hpo": [u]})):
            with pytest.raises(ValueError) as caught:
                refuse(url)
            refusals.append(str(caught.value))
        outcome = settings_store.save({"source_urls": {"hpo": [url]}})
        assert not outcome.saved
        refusals += [outcome.message, *outcome.refusals.values()]
        _write({"source_urls": {"hpo": [url]}})
        refusals.append(ds.read_saved().problem)
        for words in refusals:
            assert "is not a well-formed URL" in words, words
            assert "alice" not in words and "s3c" not in words, words

    def test_a_fifth_url_and_a_2049_character_one_are_refused(self):
        five = [f"{MIRROR}/{n}/mondo.obo" for n in range(5)]
        with pytest.raises(ValueError, match="mondo lists 5 source URLs; a role lists at most 4"):
            kg_sources.normalise_source_urls({"mondo": five})
        assert kg_sources.normalise_source_urls({"mondo": five[:4]}) == {"mondo": tuple(five[:4])}
        base = "https://mirror.example.org/"
        longest = base + "a" * (kg_sources.MAX_URL_CHARS - len(base))
        assert len(longest) == 2048
        assert kg_sources.check_source_url(longest) == longest
        with pytest.raises(ValueError) as caught:
            kg_sources.normalise_source_urls({"hpo": [longest + "a"]})
        words = str(caught.value)
        assert "the source URL for hpo is refused" in words and "2,049 characters long" in words
        assert len(words) < 400, "a refusal never quotes the whole long URL"

    def test_the_shape_of_the_setting(self):
        assert kg_sources.normalise_source_urls(None) == {}
        assert kg_sources.normalise_source_urls({"hpo": []}) == {}, "an empty list is never stored"
        assert kg_sources.normalise_source_urls(
            {"genes_to_phenotype": [f" {MIRROR}/g.txt "], "hpo": [HPO]}) == {
            "hpo": (HPO,), "genes_to_phenotype": (f"{MIRROR}/g.txt",)}, "roles in role order"
        for value, says in (({"hp": [HPO]}, "'hp', which is not a source role"),
                            ({"hpo": HPO}, "must be a list of URLs, not str"),
                            ([HPO], "must be a mapping of a role"),
                            ({"hpo": [HPO, HPO + " "]}, f"hpo lists {HPO} twice")):
            with pytest.raises(ValueError) as caught:
                kg_sources.normalise_source_urls(value)
            assert says in str(caught.value), (value, str(caught.value))

    @pytest.mark.parametrize("url", [
        "https://u:p@h.example:8443/a/b.obo?q=1#f", "http://[::1]:8080/x", "https://H.Example/x",
        "https://h.example/x?", "https://h.example", "http://h.example:0/x",
    ])
    def test_a_refusal_names_a_url_by_the_one_credential_rule(self, url):
        """A URL is named without its credentials by one rule (`strip_credentials`, here),
        which the install records' module re-exports: not two copies a test holds equal
        (A22 audit, 2026-11-30; RETIREMENT N03)."""
        from src.utils import pyg_native_check

        assert pyg_native_check.strip_credentials is kg_sources.strip_credentials
        assert kg_sources._named(url) == kg_sources.strip_credentials(url)

    def test_one_definition_of_the_roles_and_the_schemes(self):
        """The roles, their two kinds and their names are defined here once, and every
        reader imports them: the parser, the acquisition, the build, its CLI, the build
        form's service and the page (A22 audit, 2026-11-30: `ONTOLOGY_ROLES` was defined
        twice, and the annotation roles, the CLI's roles and the role names copied)."""
        import importlib.util

        from src.api.services import workspace_builds
        from src.data_sources import hpo_annotations
        from src.kg import acquire, provenance, workspace_build
        from src.ontology import download
        from src.webui.components import renderers

        assert kg_sources.SOURCE_ROLES == ("mondo", "hpo", "phenotype_hpoa",
                                           "genes_to_phenotype")
        assert kg_sources.SOURCE_ROLES == kg_sources.ONTOLOGY_ROLES + kg_sources.ANNOTATION_ROLES
        assert tuple(provenance.SOURCE_ROLES) == kg_sources.SOURCE_ROLES
        assert tuple(download.ALLOWED_SCHEMES) == kg_sources.ALLOWED_SCHEMES
        assert hpo_annotations.ANNOTATION_ROLES is kg_sources.ANNOTATION_ROLES
        assert renderers.ANNOTATION_ROLES is kg_sources.ANNOTATION_ROLES
        assert renderers.SOURCE_ROLE_NAMES is kg_sources.ROLE_NAMES
        for module in (acquire, workspace_build):
            assert module.ONTOLOGY_ROLES is kg_sources.ONTOLOGY_ROLES, module.__name__
            assert module.ANNOTATION_ROLES is kg_sources.ANNOTATION_ROLES, module.__name__
        assert workspace_builds.ROLE_NAMES is kg_sources.ROLE_NAMES
        spec = importlib.util.spec_from_file_location(
            "build_cli_roles", REPO / "scripts" / "build_knowledge_graph.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        assert cli.SOURCE_ROLES is kg_sources.SOURCE_ROLES and not hasattr(cli, "_ROLES")

    def test_a_url_with_credentials_is_never_saved(self, folders):
        from src.utils import settings_store

        outcome = settings_store.save(
            {"source_urls": {"hpo": ["https://alice:s3cret@mirror.example.org/hp.obo"]}})
        assert not outcome.saved and not _settings_path().exists()
        assert "s3cret" not in outcome.message and "alice" not in outcome.message
        assert outcome.refusals["source_urls"].startswith("the source URL for hpo is refused")

    def test_a_saved_file_holding_one_is_unreadable_never_used(self, folders):
        """A hand-edited file is read by the same rule: refused as a whole, as a value of the
        wrong shape is, and never passed to a job."""
        from src.ontology.settings import OntologySettingsError, load_ontology_settings

        _write({"source_urls": {"hpo": ["https://alice:s3cret@mirror.example.org/hp.obo"]}})
        read = ds.read_saved()
        assert read.problem and read.repairable and "s3cret" not in read.problem
        assert "the source URL for hpo is refused" in read.problem
        with pytest.raises(OntologySettingsError, match="cannot be read"):
            load_ontology_settings()


# ---------------------------------------------------------------------------
# Four layers, each attributed (A03)
# ---------------------------------------------------------------------------
class TestTheFourLayers:

    @pytest.fixture
    def layers(self, tmp_path, monkeypatch, folders):
        """GUI-applied URLs for hpo and mondo (and one saved, not applied, for
        genes_to_phenotype); a default YAML setting hpo and phenotype_hpoa; an explicit YAML
        setting mondo only."""
        from src.ontology import settings as settings_module

        _write({"source_urls": {"hpo": [f"{MIRROR}/gui/hp.obo"],
                                "mondo": [f"{MIRROR}/gui/mondo.obo"]}},
               saved={"source_urls": {"hpo": [f"{MIRROR}/gui/hp.obo"],
                                      "mondo": [f"{MIRROR}/gui/mondo.obo"],
                                      "genes_to_phenotype": [f"{MIRROR}/pending/g.txt"]}})
        default = tmp_path / "default.yaml"
        default.write_text("ontology:\n  sources:\n"
                           f"    hp:\n      - {MIRROR}/yaml/hp.obo\n"
                           f"    phenotype_hpoa:\n      - {MIRROR}/yaml/phenotype.hpoa\n")
        monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", default)
        explicit = tmp_path / "explicit.yaml"
        explicit.write_text("ontology:\n  sources:\n"
                            f"    mondo:\n      - {MIRROR}/explicit/mondo.obo\n")
        return settings_module, explicit

    def test_each_role_comes_from_its_first_layer_and_says_which(self, layers):
        settings_module, explicit = layers
        default = settings_module.load_ontology_settings()
        built_in = settings_module.DEFAULT_ONTOLOGY_SOURCES
        table = {   # role: (URLs, layer) with no config_path, then with the explicit one
            "hpo": ((f"{MIRROR}/gui/hp.obo",), "settings"),          # GUI over the YAML
            "mondo": ((f"{MIRROR}/gui/mondo.obo",), "settings"),
            "phenotype_hpoa": ((f"{MIRROR}/yaml/phenotype.hpoa",), "deployment.yaml"),
            "genes_to_phenotype": (built_in["genes_to_phenotype"], "built-in"),  # saved: pending
        }
        for role, (urls, layer) in table.items():
            assert (default.urls_for(role), default.url_layers[role]) == (urls, layer), role
        given = settings_module.load_ontology_settings(explicit)
        table = {
            "mondo": ((f"{MIRROR}/explicit/mondo.obo",), "config_path"),   # explicit over GUI
            "hpo": ((f"{MIRROR}/gui/hp.obo",), "settings"),       # left out: the GUI's
            "phenotype_hpoa": (built_in["phenotype_hpoa"], "built-in"),   # default YAML not read
            "genes_to_phenotype": (built_in["genes_to_phenotype"], "built-in"),
        }
        for role, (urls, layer) in table.items():
            assert (given.urls_for(role), given.url_layers[role]) == (urls, layer), role
        assert given.config_path == explicit and default.config_path is not None

    def test_with_nothing_saved_the_yaml_and_the_built_in_list_answer(self, layers):
        settings_module, _ = layers
        _settings_path().unlink()
        read = settings_module.load_ontology_settings()
        assert read.url_layers["hpo"] == "deployment.yaml"
        assert read.urls_for("hpo") == (f"{MIRROR}/yaml/hp.obo",)
        assert read.url_layers["mondo"] == "built-in"
        assert read.urls_for("mondo") == settings_module.DEFAULT_ONTOLOGY_SOURCES["mondo"]

    def test_the_built_in_list_has_every_role_over_https(self):
        from src.ontology.settings import DEFAULT_ONTOLOGY_SOURCES

        for role in kg_sources.SOURCE_ROLES:
            assert DEFAULT_ONTOLOGY_SOURCES[role], role
        assert DEFAULT_ONTOLOGY_SOURCES["phenotype_hpoa"] == (
            "https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa",)
        assert DEFAULT_ONTOLOGY_SOURCES["genes_to_phenotype"] == (
            "https://purl.obolibrary.org/obo/hp/hpoa/genes_to_phenotype.txt",)
        for urls in DEFAULT_ONTOLOGY_SOURCES.values():
            for url in urls:
                assert kg_sources.check_source_url(url) == url and url.startswith("https://")

    @pytest.mark.parametrize("content", [b"{ not json", b'{"format": "other/1"}'],
                             ids=["not-json", "other-format"])
    def test_an_unreadable_settings_file_refuses_the_url_read(self, folders, content):
        """Fail closed: a URL saved in Datasets that cannot be read is never replaced by the
        YAML's or the built-in one."""
        from src.ontology.settings import OntologySettingsError, load_ontology_settings

        path = _settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        with pytest.raises(OntologySettingsError) as caught:
            load_ontology_settings()
        assert str(path) in str(caught.value)
        assert "the source URLs saved in Datasets are not known" in str(caught.value)

    @pytest.mark.parametrize("errno_name, step", [
        ("EMFILE", "Ask the administrator to check the open-file limit, then try again"),
        ("EIO", "Ask the administrator to check the service log for the cause, then try again"),
        ("EACCES", "Ask the administrator to check the file's permissions, then try again"),
    ])
    def test_a_read_the_system_refuses_refuses_the_urls_in_its_class_and_the_next_reads_again(
            self, folders, monkeypatch, errno_name, step):
        """BACKLOG 120 (Codex's review of 2026-12-19, CHECKS §1): a read of the saved file
        the system refused said "(OSError: <the system's text>), so the source URLs saved in
        Datasets are not known. Fix it in Settings › Data locations" in every role of
        Datasets › Sources and in a Get's refusal, and kept saying it from the cache. Still
        fail closed (never the YAML's or the built-in URLs), in the class's words with its
        next step and never the system's text; the next read, the cause gone, is the file's."""
        import errno

        from src.api.services import data_locations as service
        from src.api.services import source_acquisition
        from src.ontology.settings import OntologySettingsError, load_ontology_settings
        from tests.fixtures.refused_reads import RefusedReads, rewrite

        marker = f"S120_SYNTHETIC_SOURCES_{errno_name}"
        path = _write({"source_urls": {"hpo": [f"{MIRROR}/hp.obo"]},
                       "sources_dir": str(folders["sources"])})
        rewrite(path)
        refused = RefusedReads(monkeypatch, path, getattr(errno, errno_name), marker)
        with pytest.raises(OntologySettingsError) as caught:
            load_ontology_settings()
        view = service.source_settings_view()
        get = source_acquisition.start([source_acquisition.RequestItem("hpo", "configured")])
        assert get["success"] is False and get["error"]
        said = [str(caught.value), get["error"]] + [row.problem for row in view.values()]
        assert [text for text in said if marker in text or "Errno" in text
                or "OSError" in text or "Fix it in" in text] == []
        assert str(caught.value).endswith(
            "so the source URLs saved in Datasets are not known. " + step)
        assert all(row.problem == str(caught.value) and row.urls == () for row in view.values())
        refused.armed = False
        assert load_ontology_settings().urls_for("hpo") == (f"{MIRROR}/hp.obo",)
        assert service.source_settings_view()["hpo"].problem is None

    @pytest.mark.parametrize("errno_name, words, step", [
        ("EMFILE", "the server has too many open files", "check the open-file limit"),
        ("ENFILE", "the server has too many open files", "check the open-file limit"),
        ("EIO", "the system could not read it", "check the service log for the cause"),
        ("EACCES", "permission to read it is denied", "check the file's permissions"),
        ("EPERM", "permission to read it is denied", "check the file's permissions"),
    ])
    def test_a_yaml_read_the_system_refuses_says_its_class_to_both_levels_and_the_next_reads(
            self, folders, tmp_path, monkeypatch, caplog, errno_name, words, step):
        """**N3, configs/deployment.yaml** (BACKLOG 122; Codex's R9 review of 2026-12-20; the
        probe of wt/s120, O1): a read of the deployment YAML the system refused made
        `load_ontology_settings` say "<file> is present and could not be read (OSError:
        [Errno 24] Too many open files: '<file>')", the system's text in every role of
        Datasets › Sources, for an operator and a read-only viewer alike, and in a Get's
        refusal. It says the class in our words with the next step for the administrator,
        still fails closed (no role takes the saved or the built-in URLs instead), the
        service log has the file and the exception, and the next read, the cause gone, is
        the file's; a YAML that is not valid keeps its own words."""
        import errno
        import logging

        from src.api.services import data_locations as service
        from src.api.services import source_acquisition
        from src.api.services.training_manager import training_manager as runner
        from src.ontology import settings as settings_module
        from src.webui.components import sources_view as sv

        monkeypatch.setattr(runner, "last_job", lambda kind: None)
        monkeypatch.setattr(runner, "running_jobs", lambda: [])
        monkeypatch.setattr(runner, "busy_reason", lambda resource="gpu": None)
        marker = f"N3_SYNTHETIC_YAML_{errno_name}"
        _write({"source_urls": {"hpo": [f"{MIRROR}/hp.obo"]},
                "sources_dir": str(folders["sources"])})
        legacy = tmp_path / "deployment.yaml"
        legacy.write_text(f"ontology:\n  sources:\n    mondo:\n      - {MIRROR}/yaml/mondo.obo\n")
        monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", legacy)
        real = Path.open
        armed = {"on": True}

        def refused_open(path, *args, **kwargs):
            if armed["on"] and Path(path) == legacy:
                raise OSError(getattr(errno, errno_name), marker, str(path))
            return real(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", refused_open)
        with caplog.at_level(logging.WARNING):
            with pytest.raises(settings_module.OntologySettingsError) as caught:
                settings_module.load_ontology_settings()
            view = service.source_settings_view()
            get = source_acquisition.start([source_acquisition.RequestItem("hpo", "configured")])
            pages = {operator: sv.read_sources(operator=operator) for operator in (False, True)}
            html = {operator: "".join(sv.details_html(data, role, {}, operator)
                                      for role in kg_sources.SOURCE_ROLES)
                    for operator, data in pages.items()}
        said = [str(caught.value), get["error"], *(row.problem for row in view.values()),
                *(json.dumps(data["sources"], default=str) for data in pages.values()),
                *html.values()]
        assert [text for text in said if marker in text or "Errno" in text
                or "OSError" in text] == []
        assert str(caught.value) == (f"{legacy} is present and could not be read ({words}). "
                                     f"Ask the administrator to {step}, then try again")
        assert all(row.problem == str(caught.value) and row.urls == () for row in view.values())
        assert (get["success"], get["error"]) == (
            False, f"The source settings cannot be read: {caught.value}.")
        for operator, data in pages.items():
            shown = data["sources"]["hpo"]["problem"]
            assert shown.endswith(f"is present and could not be read ({words}). Ask the "
                                  f"administrator to {step}, then try again."), (operator, shown)
            assert str(tmp_path) not in shown and str(tmp_path) not in html[operator]
        assert marker in caplog.text and str(legacy) in caplog.text
        armed["on"] = False
        settings = settings_module.load_ontology_settings()
        assert settings.urls_for("mondo") == (f"{MIRROR}/yaml/mondo.obo",)
        assert service.source_settings_view()["hpo"].problem is None
        legacy.write_text("ontology: [\n")
        with pytest.raises(settings_module.OntologySettingsError,
                           match=r"is present and is not valid YAML \("):
            settings_module.load_ontology_settings()

    @pytest.mark.parametrize("errno_name, words, step", [
        ("EMFILE", "the server has too many open files", "check the open-file limit"),
        ("ENFILE", "the server has too many open files", "check the open-file limit"),
        ("EIO", "the system could not check it", "check the service log for the cause"),
        ("EACCES", "permission to check it is denied", "check the file's permissions"),
        ("EPERM", "permission to check it is denied", "check the file's permissions"),
    ])
    def test_a_yaml_check_the_system_refuses_says_its_class_to_both_levels_and_the_next_reads(
            self, folders, tmp_path, monkeypatch, caplog, errno_name, words, step):
        """**N3 fix round 1, F3** (BACKLOG 122, 2026-12-20; the probe of wt/n3's head
        7e7f3435): `load_ontology_settings` checked that configs/deployment.yaml is there
        before its read's catch, so a check the system refused (a folder the service's
        account cannot search, an I/O error) raised the system's own error out of it, of the
        source settings' view, of Datasets › Sources for both levels and of a Get; the page
        said a bare "Error", no role's files were drawn and the service log never had our
        line. The check is said at its stage, by its class and the administrator's step, in
        every role's address for both levels and in a Get's refusal; it still fails closed
        (no role takes the saved or built-in URLs), the store's files stay listed, the log
        has the file and the exception once a read, and the next read, the cause gone, is the
        file's."""
        import errno
        import logging

        from src.api.services import data_locations as service
        from src.api.services import source_acquisition
        from src.api.services.training_manager import training_manager as runner
        from src.ontology import settings as settings_module
        from src.webui.components import sources_view as sv

        monkeypatch.setattr(runner, "last_job", lambda kind: None)
        monkeypatch.setattr(runner, "running_jobs", lambda: [])
        monkeypatch.setattr(runner, "busy_reason", lambda resource="gpu": None)
        marker = f"N3_SYNTHETIC_YAML_CHECK_{errno_name}"
        _write({"source_urls": {"hpo": [f"{MIRROR}/hp.obo"]},
                "sources_dir": str(folders["sources"])})
        legacy = tmp_path / "deployment.yaml"
        legacy.write_text(f"ontology:\n  sources:\n    mondo:\n      - {MIRROR}/yaml/mondo.obo\n")
        monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", legacy)
        (folders["sources"] / "hpo" / ("a" * 64)).mkdir(parents=True)
        real = Path.stat
        armed = {"on": True}

        def refused_stat(path, *args, **kwargs):
            if armed["on"] and Path(path) == legacy:
                raise OSError(getattr(errno, errno_name), marker, str(path))
            return real(path, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", refused_stat)
        with caplog.at_level(logging.WARNING):
            with pytest.raises(settings_module.OntologySettingsError) as caught:
                settings_module.load_ontology_settings()
            assert [rec for rec in caplog.records
                    if marker in str(rec.exc_info and rec.exc_info[1])
                    and str(legacy) in rec.getMessage()] != []
            assert len(caplog.records) == 1, "logged once, where it is caught"
            view = service.source_settings_view()
            get = source_acquisition.start([source_acquisition.RequestItem("hpo", "configured")])
            pages = {operator: sv.read_sources(operator=operator) for operator in (False, True)}
            html = {operator: "".join(sv.details_html(data, role, {}, operator)
                                      for role in kg_sources.SOURCE_ROLES)
                    for operator, data in pages.items()}
        said = [str(caught.value), get["error"], *(row.problem for row in view.values()),
                *(json.dumps(data["sources"], default=str) for data in pages.values()),
                *html.values()]
        assert [text for text in said if marker in text or "Errno" in text
                or "OSError" in text or "Error:" in text] == []
        assert str(caught.value) == (f"{legacy} could not be checked ({words}). "
                                     f"Ask the administrator to {step}, then try again")
        assert all(row.problem == str(caught.value) and row.urls == () for row in view.values())
        assert (get["success"], get["error"]) == (
            False, f"The source settings cannot be read: {caught.value}.")
        for operator, data in pages.items():
            shown = data["sources"]["hpo"]["problem"]
            assert shown.endswith(f"could not be checked ({words}). Ask the administrator to "
                                  f"{step}, then try again."), (operator, shown)
            assert str(tmp_path) not in shown and str(tmp_path) not in html[operator]
            assert (data["problem"], [f["role"] for f in data["files"]]) == (None, ["hpo"])
        armed["on"] = False
        settings = settings_module.load_ontology_settings()
        assert settings.urls_for("mondo") == (f"{MIRROR}/yaml/mondo.obo",)
        assert service.source_settings_view()["hpo"].problem is None

    @pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="RLIMIT_NOFILE, /proc/self/fd")
    def test_a_yaml_read_with_no_descriptor_free_says_the_open_file_words(self, folders,
                                                                          tmp_path, monkeypatch):
        """N3, configs/deployment.yaml by real exhaustion (BACKLOG 122; the probe of wt/s120,
        O1, k=0): the read said "(OSError: [Errno 24] Too many open files: …)"."""
        import errno

        from src.ontology import settings as settings_module
        from tests.fixtures.refused_reads import NoFreeDescriptors

        legacy = tmp_path / "deployment.yaml"
        legacy.write_text(f"ontology:\n  sources:\n    mondo:\n      - {MIRROR}/yaml/mondo.obo\n")
        monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", legacy)
        caught = None
        with NoFreeDescriptors():
            try:
                settings_module.load_ontology_settings()
            except settings_module.OntologySettingsError as exc:
                caught = exc
        assert str(caught) == (f"{legacy} is present and could not be read (the server has too "
                               "many open files). Ask the administrator to check the open-file "
                               "limit, then try again")
        assert os.strerror(errno.EMFILE) not in str(caught)
        assert settings_module.load_ontology_settings().urls_for("mondo") == (
            f"{MIRROR}/yaml/mondo.obo",)

    @pytest.mark.parametrize("errno_name", ["EMFILE", "EIO"])
    def test_one_view_of_the_urls_is_one_reading_of_the_file(self, folders, monkeypatch,
                                                             errno_name):
        """BACKLOG 120, fix round 1, F3: the view read the file for each role's saved
        part, then again for the URLs, so a refused read that cleared in between lost the
        saved part and showed the URLs with no problem. One view is one reading: the
        refused read is every role's problem, with no URL; the next view, the file's."""
        import errno

        from src.api.services import data_locations as service
        from tests.fixtures.refused_reads import RefusedReads, rewrite

        path = _write({"source_urls": {"hpo": [f"{MIRROR}/hp.obo"]},
                       "sources_dir": str(folders["sources"])},
                      saved={"source_urls": {"hpo": [f"{MIRROR}/hp-next.obo"]}})
        rewrite(path)
        refused = RefusedReads(monkeypatch, path, getattr(errno, errno_name),
                               f"S120_SYNTHETIC_URLS_{errno_name}", shots=1)
        view = service.source_settings_view()
        assert refused.hits == 1 and not refused.armed
        assert all(row.problem and row.problem.startswith("The saved settings file ")
                   and row.urls == () for row in view.values()), view
        again = service.source_settings_view()["hpo"]
        assert (again.problem, again.urls, again.pending) == (None, (f"{MIRROR}/hp.obo",), True)

    def test_a_refused_settings_file_name_refuses_the_url_read(self, monkeypatch):
        from src.ontology.settings import OntologySettingsError, load_ontology_settings

        monkeypatch.setenv(ENV_SETTINGS_FILE, "relative/deployment.json")
        with pytest.raises(OntologySettingsError, match="is not an absolute path"):
            load_ontology_settings()


# ---------------------------------------------------------------------------
# The source files folder (A03; fail closed)
# ---------------------------------------------------------------------------
class TestTheSourceFilesFolder:

    def test_unset_it_says_so_and_the_suggested_folder(self, folders):
        setting = ss.sources_directory()
        assert setting.value is None and setting.unset and setting.problem == ss.SOURCES_DIR_NOT_SET
        assert ds.SUGGESTED["sources_dir"] == "sources"
        assert ds.suggested_folder("sources_dir", Path("/home/u")) == Path(
            "/home/u/SHEPHERD-data/sources")

    def test_the_environment_at_start_provides_it_and_a_saved_value_is_held_back(
            self, folders, monkeypatch, service):
        """``SHEPHERD_SOURCES_DIR`` at start: `sources_directory()`, as the Sources view reads
        it, and the Data locations row say the environment provides it (the variable named
        only as a reference, never as an instruction); a value saved in Settings is held back
        as for the other folders, and applies at a start without the variable."""
        from src.utils import deployment_view, settings_store

        monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(folders["sources"]))
        setting = ss.sources_directory()
        assert (setting.value, setting.source) == (folders["sources"], "environment")
        done = service.save_and_apply({"sources_dir": str(folders["other"])})
        assert done.save.saved and not done.apply.applied and done.apply.pending
        assert ("a start-up setting sets the source files folder for this service"
                in done.apply.pending_reasons["sources_dir"])
        assert ss.sources_directory().value == folders["sources"]
        field = deployment_view.deployment_view().field("sources_dir")
        assert field.source == "environment" and field.overridden and field.pending
        gr = pytest.importorskip("gradio")  # noqa: F841 - the row is the WebUI's
        from src.webui.components import data_locations as panel

        view = service.view()
        state = panel.state_html(view.field("sources_dir"), view, shown=True)
        assert "Set when the service started" in state and panel.OVERRIDDEN in state
        assert "SHEPHERD_SOURCES_DIR" not in state, "the variable is named under Advanced only"
        advanced = panel.advanced_html(view.field("sources_dir"))
        assert "<code>SHEPHERD_SOURCES_DIR</code> set" in advanced
        refused = ss.sources_directory({"SHEPHERD_SOURCES_DIR": "relative/sources"})
        assert refused.problem.startswith("The source files folder set at start "
                                          "(Ref: SHEPHERD_SOURCES_DIR) is refused: ")
        monkeypatch.delenv("SHEPHERD_SOURCES_DIR")
        assert settings_store.apply_saved().applied
        assert ss.sources_directory().value == folders["other"]

    def test_it_lies_outside_the_repository(self, folders):
        from src.utils import settings_store

        outcome = settings_store.save({"sources_dir": str(REPO / "data")})
        assert not outcome.saved and "inside the repository" in outcome.refusals["sources_dir"]

    @pytest.mark.parametrize("where, relation", [
        (lambda f: f["workspaces"], "is"),
        (lambda f: f["workspaces"] / "store", "lies inside"),
        (lambda f: f["workspaces"].parent, "contains"),
    ], ids=["is", "inside", "contains"])
    @pytest.mark.parametrize("other", ["workspaces_root", "registry"])
    @pytest.mark.parametrize("held", ["saved", "applied", "environment", "same save"])
    def test_it_is_kept_apart_from_the_workspaces_folder_and_the_registry(
            self, folders, monkeypatch, where, relation, other, held):
        """Inside the workspaces folder it would list as a broken workspace: refused at its
        own save against the other folder saved, applied, set at start or given in the same
        save; nothing is written."""
        from src.utils import settings_store

        target = folders["workspaces"]          # the other folder, whichever key holds it
        sources = where(folders)
        sources.mkdir(exist_ok=True)
        values = {"sources_dir": str(sources)}
        if held == "saved":
            _write({}, saved={other: str(target)})
        elif held == "applied":
            _write({other: str(target)}, saved={})
        elif held == "environment":
            monkeypatch.setenv(ss.SAVED_VARIABLES[other], str(target))
        else:
            values[other] = str(target)
        before = _settings_path().read_bytes() if _settings_path().exists() else None
        outcome = settings_store.save(values)
        assert not outcome.saved, outcome.message
        words = outcome.refusals["sources_dir"]
        name = ss.FIELD_NAMES[other]
        assert f"the source files folder {sources} {relation} {name} {target}." in words, words
        assert "kept apart from the workspaces folder and the results registry" in words
        after = _settings_path().read_bytes() if _settings_path().exists() else None
        assert after == before

    @pytest.mark.parametrize("other", ["workspaces_root", "registry"])
    @pytest.mark.parametrize("held", ["saved", "applied", "environment"])
    def test_the_other_folders_save_is_refused_while_a_sources_folder_is_set(
            self, folders, monkeypatch, other, held):
        from src.utils import settings_store

        inside = folders["sources"] / "nested"
        inside.mkdir()
        if held == "saved":
            _write({}, saved={"sources_dir": str(folders["sources"])})
        elif held == "applied":
            _write({"sources_dir": str(folders["sources"])}, saved={})
        else:
            monkeypatch.setenv("SHEPHERD_SOURCES_DIR", str(folders["sources"]))
        for value, relation in ((folders["sources"], "is"), (inside, "lies inside"),
                                (folders["sources"].parent, "contains")):
            outcome = settings_store.save({other: str(value)})
            assert not outcome.saved, (value, outcome.message)
            assert (f"{ss.FIELD_NAMES[other]} {value} {relation} the source files folder "
                    f"{folders['sources']}." in outcome.refusals[other]), outcome.refusals
        assert settings_store.save({other: str(folders["other"])}).saved

    def test_apart_folders_are_saved_and_check_says_the_same_as_save(self, folders, monkeypatch):
        from src.utils import settings_store

        assert settings_store.save({"workspaces_root": str(folders["workspaces"]),
                                    "registry": str(folders["registry"]),
                                    "sources_dir": str(folders["sources"])}).saved
        gr = pytest.importorskip("gradio")  # noqa: F841 - Check is the WebUI's
        from src.webui.components.data_locations import check_words

        assert "Usable" in check_words("sources_dir", str(folders["other"]))
        (folders["workspaces"] / "x").mkdir()
        said = check_words("sources_dir", str(folders["workspaces"] / "x"))
        assert "Not usable" in said and "lies inside the workspaces folder" in said
        said = check_words("workspaces_root", str(folders["sources"]))
        assert "Not usable" in said and "is the source files folder" in said
        # L-gui's Holds entry for the folder (INTERFACE_SPEC §5.8; its pin is in
        # test_webui_data_locations.py): an empty folder says where its files will appear.
        # *2026-11-30 (T08): this line still said "no Holds line" from before that entry.*
        assert "Holds no source file yet. Each file got or added appears in Datasets" in (
            check_words("sources_dir", str(folders["other"])))

    def test_a_read_refuses_an_overlap_a_start_up_setting_made(self, folders, monkeypatch):
        """A save cannot see a variable set at a later start: the read refuses the overlap
        itself, so nothing ever writes source files into a listed workspace."""
        _write({"sources_dir": str(folders["workspaces"] / "store")})
        (folders["workspaces"] / "store").mkdir()
        assert ss.sources_directory().value == folders["workspaces"] / "store"
        monkeypatch.setenv("SHEPHERD_WORKSPACES_ROOT", str(folders["workspaces"]))
        refused = ss.sources_directory()
        assert refused.value is None and refused.source == "saved"
        assert refused.problem.startswith("The source files folder saved in Settings is "
                                          "refused: the source files folder ")
        assert "lies inside the workspaces folder" in refused.problem


# ---------------------------------------------------------------------------
# The transfer folder is kept apart (the package round, 2026-12-01, lane P2: SPEC D.5)
# ---------------------------------------------------------------------------
#: Each folder the transfer folder is kept apart from, by key, and its folder here.
OLDER = {"workspaces_root": "workspaces", "registry": "registry", "intake_dir": "intake",
         "sources_dir": "sources"}


class TestTheTransferFolderIsKeptApart:
    """Inside the workspaces folder every package would list as a broken workspace; inside the
    import folder, packages would sit among patient-level files (D.5). `KEPT_APART` keeps the
    transfer folder from the four, and each of the four from it; an overlap is refused at the
    save of either, against the other saved, applied, set at start or given in the same save,
    in the transfer folder's words (the pair's newer key, `APART_WHY`); nothing is written."""

    def test_the_table_keeps_each_pair_both_ways_with_one_sentence_per_newer_key(self):
        assert ss.KEPT_APART["transfer_dir"] == tuple(OLDER)
        for key, others in ss.KEPT_APART.items():
            for other in others:
                assert key in ss.KEPT_APART[other], (key, other)
        assert set(ss.APART_WHY) == {"sources_dir", "transfer_dir"}
        assert ss.APART_WHY["transfer_dir"] == (
            "The transfer folder is kept apart from the other data folders, so no package lands "
            "among their files: give a folder outside each.")

    @pytest.mark.parametrize("where, relation", [
        (lambda other: other, "is"),
        (lambda other: other / "usb", "lies inside"),
        (lambda other: other.parent, "contains"),
    ], ids=["is", "inside", "contains"])
    @pytest.mark.parametrize("other", list(OLDER))
    @pytest.mark.parametrize("held", ["saved", "environment", "same save"])
    def test_its_save_is_refused_against_each_of_the_four(self, folders, monkeypatch, where,
                                                          relation, other, held):
        from src.utils import settings_store

        target = folders[OLDER[other]]
        transfer = where(target)
        transfer.mkdir(exist_ok=True)
        values = {"transfer_dir": str(transfer)}
        if held == "saved":
            _write({}, saved={other: str(target)})
        elif held == "environment":
            monkeypatch.setenv(ss.SAVED_VARIABLES[other], str(target))
        else:
            values[other] = str(target)
        before = _settings_path().read_bytes() if _settings_path().exists() else None
        outcome = settings_store.save(values)
        assert not outcome.saved, outcome.message
        words = outcome.refusals["transfer_dir"]
        assert (f"the transfer folder {transfer} {relation} {ss.FIELD_NAMES[other]} "
                f"{target}. {ss.APART_WHY['transfer_dir']}") in words, words
        after = _settings_path().read_bytes() if _settings_path().exists() else None
        assert after == before

    @pytest.mark.parametrize("other", list(OLDER))
    @pytest.mark.parametrize("held", ["saved", "applied", "environment"])
    def test_the_other_folders_save_is_refused_while_a_transfer_folder_is_set(
            self, folders, monkeypatch, other, held):
        """Both ways: the save of each of the four is refused against the transfer folder, in
        the transfer folder's words (the newer key of the pair, the source files folder's
        pair too)."""
        from src.utils import settings_store

        transfer = folders["transfer"]
        inside = transfer / "nested"
        inside.mkdir()
        if held == "saved":
            _write({}, saved={"transfer_dir": str(transfer)})
        elif held == "applied":
            _write({"transfer_dir": str(transfer)}, saved={})
        else:
            monkeypatch.setenv("SHEPHERD_TRANSFER_DIR", str(transfer))
        for value, relation in ((transfer, "is"), (inside, "lies inside"),
                                (transfer.parent, "contains")):
            outcome = settings_store.save({other: str(value)})
            assert not outcome.saved, (value, outcome.message)
            assert (f"{ss.FIELD_NAMES[other]} {value} {relation} the transfer folder {transfer}. "
                    f"{ss.APART_WHY['transfer_dir']}") in outcome.refusals[other], outcome.refusals
        assert settings_store.save({other: str(folders["other"])}).saved

    def test_apart_folders_are_saved_and_check_says_the_same_as_save(self, folders):
        from src.utils import settings_store

        assert settings_store.save({key: str(folders[name]) for key, name in OLDER.items()}
                                   | {"transfer_dir": str(folders["transfer"])}).saved
        assert ds.read_saved().saved["transfer_dir"] == str(folders["transfer"])
        pytest.importorskip("gradio")  # Check is the WebUI's
        from src.webui.components.data_locations import check_words

        said = check_words("transfer_dir", str(folders["other"]))
        # Lane P4's Holds line, here for an empty folder (it said none before P4 added it).
        assert "Usable" in said and "Holds no package yet." in said
        (folders["intake"] / "usb").mkdir()
        said = check_words("transfer_dir", str(folders["intake"] / "usb"))
        assert "Not usable" in said and "lies inside the import folder" in said
        said = check_words("intake_dir", str(folders["transfer"]))
        assert "Not usable" in said and "is the transfer folder" in said


# ---------------------------------------------------------------------------
# A per-key apply (A03, C9)
# ---------------------------------------------------------------------------
class TestAnApplyIsKeyByKey:

    def test_a_source_url_is_applied_while_a_gpu_job_and_a_cuda_holder_hold_on(
            self, folders, service):
        """A URL waits for nothing: the next job snapshots it. A GPU job in the slot and this
        service's CUDA inference holding the GPU lock keep the workspaces folder's change
        pending, never the URL's."""
        from src.ontology.settings import load_ontology_settings
        from src.utils.gpu_lock import GpuLock

        _write({"workspaces_root": str(folders["workspaces"])},
               saved={"workspaces_root": str(folders["other"])})
        service.slots.busy = {"gpu": GPU_JOB}
        lock = folders["workspaces"] / ss.GPU_LOCK_FILE_NAME
        with GpuLock(lock, job_type="inference", command="this service's CUDA model").acquire():
            done = service.save_source_urls("hpo", [f"{MIRROR}/hp.obo"])
            assert done.save.saved and done.apply.applied and not done.apply.pending, (
                done.apply.message)
            assert done.apply.applied_keys == ("source_urls",)
            assert done.apply.message == "Applied: the saved source URLs are now in use."
            assert load_ontology_settings().urls_for("hpo") == (f"{MIRROR}/hp.obo",)
            assert load_ontology_settings().url_layers["hpo"] == "settings"
            assert ds.read_saved().pending == ("workspaces_root",)
            everything = service.apply_saved()
            assert not everything.applied and everything.pending
            assert everything.pending_reasons == {
                "workspaces_root": f"{GPU_JOB}, so {_applies_later()}"}
            service.slots.busy = {}
            everything = service.apply_saved()
            assert not everything.applied and "this service's CUDA model" in everything.message
        assert service.apply_saved().applied_keys == ("workspaces_root",)

    def test_saving_one_location_leaves_another_rows_pending_change_pending(
            self, folders, service):
        """C9: a save applied every pending key, so the workspaces folder saved while a GPU job
        ran was applied by the next save of another row, the job's own folder moved under it
        once it had ended, with no Apply pressed."""
        _write({"workspaces_root": str(folders["workspaces"])})
        service.slots.busy = {"gpu": GPU_JOB}
        waits = service.save_and_apply({"workspaces_root": str(folders["other"])})
        assert waits.save.saved and waits.apply.pending and not waits.apply.applied
        service.slots.busy = {}
        done = service.save_and_apply({"registry": str(folders["registry"])})
        assert done.apply.applied and done.apply.applied_keys == ("registry",)
        assert not done.apply.pending, "the registry's own change waits for nothing"
        assert ss.workspaces_root().value == folders["workspaces"]
        assert ds.read_saved().pending == ("workspaces_root",)
        assert service.apply_saved().applied_keys == ("workspaces_root",)
        assert ss.workspaces_root().value == folders["other"]

    def test_the_workspaces_folder_waits_for_a_data_job_and_the_sources_folder_too(
            self, folders, service):
        _write({"workspaces_root": str(folders["workspaces"]),
                "sources_dir": str(folders["sources"])},
               saved={"workspaces_root": str(folders["other"]),
                      "sources_dir": str(folders["intake"]),
                      "intake_dir": str(folders["evidence"])})
        service.slots.busy = {"data": DATA_JOB}
        outcome = service.apply_saved()
        # Packages I.3.8 (lane Q5, 2026-12-02): the registry waits for a data job too
        # (`test_server_settings`), so the key applied beside them is the intake folder.
        assert outcome.applied and outcome.applied_keys == ("intake_dir",)
        assert outcome.pending_reasons == {
            "workspaces_root": f"{DATA_JOB}, so {_applies_later()}",
            "sources_dir": f"{DATA_JOB}, so {_applies_later()}"}
        assert outcome.message == ("Applied: the saved data locations are now in use, but not "
                                   f"all: {DATA_JOB}, so {_applies_later()}.")
        view = service.view()
        assert view.pending == ("workspaces_root", "sources_dir")
        assert view.pending_reasons == outcome.pending_reasons
        service.slots.busy = {}
        assert service.apply_saved().applied_keys == ("workspaces_root", "sources_dir")

    def test_the_transfer_folder_waits_for_a_data_job_only(self, folders, service):
        """D.5: a package export writes into the transfer folder and an import reads from it,
        both data jobs, so its change waits for the data slot and for nothing else: not for a
        GPU job, nor for a GPU lock the old values name."""
        from src.utils.gpu_lock import GpuLock

        _write({"workspaces_root": str(folders["workspaces"]),
                "transfer_dir": str(folders["transfer"])},
               saved={"workspaces_root": str(folders["workspaces"]),
                      "transfer_dir": str(folders["other"])})
        service.slots.busy = {"data": DATA_JOB}
        outcome = service.apply_saved()
        assert not outcome.applied and outcome.pending_reasons == {
            "transfer_dir": f"{DATA_JOB}, so {_applies_later()}"}
        assert service.view().pending_reasons == outcome.pending_reasons
        service.slots.busy = {"gpu": GPU_JOB}
        lock = folders["workspaces"] / ss.GPU_LOCK_FILE_NAME
        with GpuLock(lock, job_type="training", command="train_model.py by hand").acquire():
            outcome = service.apply_saved()
        assert outcome.applied_keys == ("transfer_dir",) and not outcome.pending
        assert ss.transfer_directory().value == folders["other"]

    @pytest.mark.parametrize("key, folder", [
        ("workspaces_root", "other"), ("registry", "registry"), ("intake_dir", "intake"),
        ("training_evidence_dirs", "evidence")])
    def test_every_existing_key_keeps_every_gpu_check(self, folders, service, key, folder):
        """Regression: each existing location still waits for a GPU job in the slot and for a
        GPU lock the old values name; the source files folder and a URL wait for neither."""
        from src.utils.gpu_lock import GpuLock

        value = [str(folders[folder])] if key == "training_evidence_dirs" else str(folders[folder])
        _write({"workspaces_root": str(folders["workspaces"])},
               saved={"workspaces_root": str(folders["workspaces"]), key: value,
                      "sources_dir": str(folders["sources"])}
               if key != "workspaces_root" else
               {"workspaces_root": value, "sources_dir": str(folders["sources"])})
        service.slots.busy = {"gpu": GPU_JOB}
        outcome = service.apply_saved()
        assert outcome.applied_keys == ("sources_dir",)
        assert outcome.pending_reasons == {key: f"{GPU_JOB}, so {_applies_later()}"}
        service.slots.busy = {}
        lock = folders["workspaces"] / ss.GPU_LOCK_FILE_NAME
        with GpuLock(lock, job_type="training", command="train_model.py by hand").acquire():
            outcome = service.apply_saved()
            assert not outcome.applied and "train_model.py by hand" in outcome.pending_reasons[key]
            view = service.view()
            assert "train_model.py by hand" in view.pending_reasons[key]
            assert "train_model.py by hand" in view.pending_reason
        assert service.apply_saved().applied_keys == (key,)

    def test_the_view_names_each_row_when_their_reasons_differ(self, folders, service):
        _write({"workspaces_root": str(folders["workspaces"])},
               saved={"workspaces_root": str(folders["other"]),
                      "sources_dir": str(folders["sources"])})
        service.slots.busy = {"gpu": GPU_JOB}
        view = service.view()
        assert view.pending == ("workspaces_root", "sources_dir")
        assert view.pending_reasons == {"workspaces_root": f"{GPU_JOB}, so {_applies_later()}",
                                        "sources_dir": "press Apply, or it applies at the next "
                                                       "start"}
        assert view.pending_reason == (
            f"Workspaces folder: {GPU_JOB}, so {_applies_later()}. Source files folder: press "
            "Apply, or it applies at the next start.")
        service.slots.busy = {"gpu": GPU_JOB, "data": GPU_JOB}
        assert service.view().pending_reason == f"{GPU_JOB[:1].upper()}{GPU_JOB[1:]}, so " \
                                                f"{_applies_later()}."

    def test_source_urls_are_saved_role_by_role(self, folders, service):
        assert service.save_source_urls("hpo", [f"{MIRROR}/hp.obo", f"{MIRROR}/hp.owl"]).apply.applied
        assert service.save_source_urls("mondo", [f"{MIRROR}/mondo.obo"]).apply.applied
        assert _read()["applied"]["source_urls"] == {"mondo": [f"{MIRROR}/mondo.obo"],
                                                     "hpo": [f"{MIRROR}/hp.obo", f"{MIRROR}/hp.owl"]}
        cleared = service.save_source_urls("hpo", [])
        assert cleared.save.saved and cleared.apply.applied
        assert _read()["applied"]["source_urls"] == {"mondo": [f"{MIRROR}/mondo.obo"]}
        assert service.save_source_urls("mondo", []).save.saved
        assert "source_urls" not in _read()["applied"], "an empty mapping is never stored"
        refused = service.save_source_urls("hp", [HPO])
        assert not refused.save.saved and "'hp' is not a source role" in refused.save.message
        refused = service.save_source_urls("hpo", ["ftp://mirror.example.org/hp.obo"])
        assert not refused.save.saved and refused.apply is None

    def test_the_source_view_says_each_roles_urls_layer_and_problem(self, folders, service,
                                                                    tmp_path, monkeypatch):
        from src.ontology import settings as settings_module

        legacy = tmp_path / "legacy.yaml"
        legacy.write_text("ontology:\n  sources:\n    genes_to_phenotype:\n"
                          "      - https://bob:pw@mirror.example.org/g.txt?sig=1\n")
        monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", legacy)
        _write({"source_urls": {"hpo": [f"{MIRROR}/hp.obo"]}},
               saved={"source_urls": {"hpo": [f"{MIRROR}/hp.obo"],
                                      "mondo": [f"{MIRROR}/mondo.obo"]}})
        view = service.source_settings_view()
        assert list(view) == list(kg_sources.SOURCE_ROLES)
        assert (view["hpo"].urls, view["hpo"].layer, view["hpo"].pending) == (
            (f"{MIRROR}/hp.obo",), "settings", False)
        assert view["mondo"].layer == "built-in" and view["mondo"].pending
        assert view["mondo"].saved == (f"{MIRROR}/mondo.obo",)
        legacy_row = view["genes_to_phenotype"]
        assert legacy_row.layer == "deployment.yaml"
        assert legacy_row.urls == ("https://mirror.example.org/g.txt",)
        assert legacy_row.problem.startswith("The source URL for genes_to_phenotype is refused")
        assert "bob" not in repr(legacy_row) and "pw@" not in repr(legacy_row)
        assert "sig=1" not in repr(legacy_row)
        assert view["phenotype_hpoa"].problem is None

    @pytest.mark.parametrize("allowed", [(), ("127.0.0.1",)])
    def test_the_source_view_says_what_the_next_get_will_not_fetch_with_no_lookup(
            self, folders, service, tmp_path, monkeypatch, allowed):
        """BACKLOG 83 (the owner's decision of 2026-12-01; A20-F1): a loopback source saved in
        Datasets (A20's fixture route) was refused only by the Get ("4 of 4 files not kept").
        Each role's addresses are now judged as the Get judges them, by the download's own
        rule with the configured allowed hosts (`judge_source_urls`), with no lookup: an
        address on the server's own network that the configuration does not allow is
        ``unfetched``, a name is ``by_name`` (judged when it is fetched), and the hosts the
        configuration allows are fetched. Fails on f219a9e: no such fields."""
        import socket

        from src.ontology import settings as settings_module

        def refuse(*args, **kwargs):
            raise AssertionError(f"a lookup was made: {args}")

        monkeypatch.setattr(socket, "getaddrinfo", refuse)
        legacy = tmp_path / "legacy.yaml"
        legacy.write_text("ontology:\n  allowed_hosts:\n"
                          + "".join(f"    - {host}\n" for host in allowed) if allowed else "{}\n")
        monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", legacy)
        fixture = "http://127.0.0.1:18931/mondo.obo"
        assert service.save_source_urls("mondo", [fixture, f"{MIRROR}/mondo.owl"]).apply.applied
        assert service.save_source_urls("hpo", ["http://10.1.2.3/hp.obo"]).apply.applied
        view = service.source_settings_view()
        assert view["mondo"].urls == (fixture, f"{MIRROR}/mondo.owl")
        assert view["mondo"].by_name == (f"{MIRROR}/mondo.owl",)
        assert view["mondo"].unfetched == (() if allowed else (fixture,))
        assert view["hpo"].unfetched == ("http://10.1.2.3/hp.obo",) and view["hpo"].by_name == ()
        assert view["phenotype_hpoa"].unfetched == () and view["phenotype_hpoa"].by_name

    @pytest.mark.parametrize("yaml_text, says", [
        ("ontology:\n  sources:\n    genes_to_phenotype:\n"
         "      - ftp://bob:pw123@mirror.example.org/g.txt\n",
         "ontology.sources.genes_to_phenotype: ftp://mirror.example.org/g.txt has the scheme 'ftp'"),
        ("ontology:\n  sources:\n    genes_to_phenotype:\n      - https://bob:pw123@[mirror/g.txt\n",
         "ontology.sources.genes_to_phenotype: an address whose host cannot be read"),
        ("ontology:\n  sources:\n    hpo:\n      - https://bob:pw123@mirror.example.org\uff0fhp.obo\n",
         "ontology.sources.hpo: an address whose host cannot be read"),
        ("ontology:\n  sources:\n    hpo:\n      - https://bob:pw123@mirror.example.org:x/hp.obo\n",
         "ontology.sources.hpo: https://mirror.example.org/hp.obo is not a well-formed URL: its port"),
        ("ontology:\n  sources:\n    hpo: [https://bob:pw123@mirror.example.org/hp.obo\n",
         "is not valid YAML (expected ',' or ']', but got '<stream end>' at line 4, column 1)"),
        ("ontology:\n  sources:\n    hpo:\n      - https://bob:pw123@mirror.example.org/hp.obo:\n",
         "ontology.sources.hpo contains a dict, which is not a name"),
        ("ontology:\n  allowed_hosts:\n    - https://bob:pw123@mirror.example.org/\n",
         "ontology.allowed_hosts lists '…@mirror.example.org/', which a request's host"),
    ], ids=["ftp", "open-bracket", "full-width-slash", "port", "not-yaml", "mapping", "allow-list"])
    def test_a_legacy_yaml_refusal_never_shows_its_credentials(self, folders, service, tmp_path,
                                                               monkeypatch, yaml_text, says):
        """The lane's review, S1: when the legacy configs/deployment.yaml cannot be used, every
        role's problem in the Sources view is the reader's refusal, and it quoted the YAML's URL
        whole (another scheme, a host the parser cannot read, with the parser's own words), so a
        mirror's password reached a page read-only viewers open; a file that is not valid YAML
        escaped the view as the parser's error, its text quoting the URL's line. Each refusal,
        the view's and the CLI build's read alike, names no user name or password and still
        says what is wrong and where."""
        from src.ontology import settings as settings_module

        legacy = tmp_path / "legacy.yaml"
        legacy.write_text(yaml_text, encoding="utf-8")
        monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", legacy)
        view = service.source_settings_view()
        assert list(view) == list(kg_sources.SOURCE_ROLES)
        for row in view.values():
            assert row.layer is None and row.urls == () and says in row.problem, row
            assert "bob" not in repr(row) and "pw123" not in repr(row), row
        with pytest.raises(settings_module.OntologySettingsError) as caught:
            settings_module.load_ontology_settings(legacy)
        assert says in str(caught.value)
        assert "bob" not in str(caught.value) and "pw123" not in str(caught.value)

    @pytest.mark.parametrize("yaml_text, says", [
        ('ontology:\n  sources:\n    mondo:\n      - "https://mirror.example.org/m\\ud800.obo"\n',
         "ontology.sources.mondo[0] is not text: character 28 is a lone surrogate"),
        ('ontology:\n  sources:\n    "mon\\ud800do":\n      - https://mirror.example.org/m.obo\n',
         "ontology.sources has a key that is not text: character 3 is a lone surrogate"),
        ('ontology:\n  allowed_hosts:\n    - "mirror\\udc80.internal"\n',
         "ontology.allowed_hosts[0] is not text: character 6 is a lone surrogate"),
        ('paths:\n  ontology_roots:\n    - "data/onto\\ud800logies"\n',
         "paths.ontology_roots[0] is not text: character 9 is a lone surrogate"),
        ("ontology:\n  sources:\n    mondo:\n      - 2026-11-29\n",
         "ontology.sources.mondo[0] is a date, not plain data"),
    ], ids=["source-url", "role-name", "allowed-host", "ontology-root", "date"])
    def test_what_the_legacy_yaml_gives_is_plain_data_or_the_file_is_refused(
            self, folders, service, tmp_path, monkeypatch, yaml_text, says):
        """Review fix R12S-R1 (2026-12-01): R12S-2 held the saved settings file to the
        plain-data rule (`src.config.plain_data`), and the Sources view's other configured-URL
        reader, this legacy YAML, was left out: PyYAML reads a double-quoted ``\\ud800`` as a
        lone surrogate, the scheme check passed it, and the view's answer failed for every
        role. Now each value this reader takes from the file (``ontology.sources``,
        ``ontology.allowed_hosts``, ``paths.ontology_roots``) is held to the same rule once,
        at its one reader, and one that is not plain data is refused with the reader's own
        refusal, naming its place and never its value: the CLI build's read and the view's
        alike."""
        from src.ontology import settings as settings_module

        legacy = tmp_path / "legacy.yaml"
        legacy.write_text(yaml_text, encoding="utf-8")
        with pytest.raises(settings_module.OntologySettingsError) as caught:
            settings_module.load_ontology_settings(legacy)
        assert str(caught.value) == f"{legacy} holds a value that is not plain data: {says}"
        monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", legacy)
        view = service.source_settings_view()
        for row in view.values():
            assert row.layer is None and row.urls == () and says in row.problem, row
            row.problem.encode("utf-8")  # no lone surrogate is quoted

    def test_a_few_lines_of_nested_aliases_are_refused_at_the_bound_at_once(
            self, folders, service, tmp_path, monkeypatch):
        """Review fix R12S-R3-N1 (2026-12-01): YAML, unlike JSON, shares parts through anchors
        and aliases, and R12S-R1's walk held what this reader takes to the plain-data rule with
        no bound. The reviewer's file of ten addresses nested by aliases ten wide (ten million
        values) was walked value by value before any shape check: about ten seconds and 860 MB
        at every drawing of the Sources view, every job snapshot and every CLI build, and each
        more level ten times that. The file below nests them seven levels deep: 11 lines and
        818 bytes that hold a hundred million addresses (R12S-R4-N2). Now the walk has the
        bounds of a loader that shares parts (`plain_data.PLAIN_DEPTH`, `PLAIN_VALUES`, the
        checkpoint readers' own), so the file is refused at the bound, at once, with the
        reader's own refusal, and the view draws."""
        import time

        from src.config.plain_data import PLAIN_VALUES
        from src.ontology import settings as settings_module

        lines = ["l0: &l0 [" + ", ".join(f'"https://mirror.example.org/{n}.obo"'
                                         for n in range(10)) + "]"]
        lines += [f"l{level}: &l{level} [" + ", ".join([f"*l{level - 1}"] * 10) + "]"
                  for level in range(1, 8)]
        legacy = tmp_path / "laughs.yaml"
        legacy.write_text("\n".join(lines) + "\nontology:\n  sources:\n    mondo: *l7\n",
                          encoding="utf-8")
        assert legacy.stat().st_size < 1024  # 11 lines hold 10**8 addresses

        started = time.monotonic()
        with pytest.raises(settings_module.OntologySettingsError) as caught:
            settings_module.load_ontology_settings(legacy)
        assert str(caught.value) == (f"{legacy} holds a value that is not plain data: "
                                     f"ontology.sources holds more than {PLAIN_VALUES} values")
        monkeypatch.setattr(settings_module, "DEFAULT_CONFIG_PATH", legacy)
        view = service.source_settings_view()
        assert all(f"more than {PLAIN_VALUES} values" in row.problem for row in view.values())
        # Both reads walk at most the bound: milliseconds, where the unbounded walk took ~10 s.
        assert time.monotonic() - started < 2.0

    def test_a_part_of_the_yaml_this_reader_never_takes_is_not_held_to_its_rule(
            self, folders, service, tmp_path):
        """R12S-R1's scope: the YAML is shared (the launcher reads its ``defaults`` and
        ``platforms``), so only what this reader takes is held to the rule. A date, or a
        number as a key, anywhere else (YAML reads each as such, and this reader gives
        neither to any answer) refuses nothing here."""
        from src.ontology import settings as settings_module

        legacy = tmp_path / "legacy.yaml"
        legacy.write_text("reviewed: 2026-11-29\n1: one\nfeatures:\n  since: 2026-11-29\n"
                          "paths:\n  checked: 2026-11-29\n"
                          "ontology:\n  checked: 2026-11-29\n  sources:\n    mondo:\n"
                          "      - https://mirror.example.org/mondo.obo\n", encoding="utf-8")
        loaded = settings_module.load_ontology_settings(legacy)
        assert loaded.urls_for("mondo") == ("https://mirror.example.org/mondo.obo",)
        assert loaded.url_layers["mondo"] == settings_module.LAYER_CONFIG_PATH

    def test_the_outcome_and_the_views_keep_their_shapes(self, folders, service):
        """Regression: `ApplyOutcome` keeps `applied`, `pending` and `message` first (the
        startup apply, `main._apply_saved_settings`), and the view keeps its one
        `pending_reason` sentence (the route, the CLI), with the new fields after them."""
        from src.utils.deployment_view import as_dict
        from src.utils.settings_store import ApplyOutcome

        assert ApplyOutcome._fields[:3] == ("applied", "pending", "message")
        assert ApplyOutcome._fields[3:] == ("applied_keys", "pending_reasons")
        legacy = ApplyOutcome(True, False, "Applied.")
        assert legacy.applied_keys == () and legacy.pending_reasons == {}
        _write({"workspaces_root": str(folders["workspaces"])},
               saved={"workspaces_root": str(folders["other"])})
        service.slots.busy = {"gpu": GPU_JOB}
        answer = as_dict(service.view(), paths_shown=False)
        assert answer["pending"] == ["workspaces_root"]
        assert answer["pending_reason"] == (f"{GPU_JOB[:1].upper()}{GPU_JOB[1:]}, so "
                                            f"{_applies_later()}.")
        assert answer["pending_reasons"] == {"workspaces_root": f"{GPU_JOB}, so {_applies_later()}"}

    def test_the_route_and_the_cli_carry_pending_reason_and_pending_reasons(
            self, folders, service, monkeypatch):
        pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient

        from src.api.main import app

        _write({"workspaces_root": str(folders["workspaces"])},
               saved={"workspaces_root": str(folders["other"])})
        answer = TestClient(app, base_url="http://127.0.0.1:8264").get(
            "/api/v1/settings/deployment").json()
        assert answer["pending_reason"] == "Press Apply, or it applies at the next start."
        assert answer["pending_reasons"] == {
            "workspaces_root": "press Apply, or it applies at the next start"}
        done = subprocess.run([sys.executable, "scripts/deployment_settings.py", "show", "--json"],
                              cwd=REPO, capture_output=True, text=True, timeout=120,
                              env={**os.environ})
        assert done.returncode == 0, done.stderr
        shown = json.loads(done.stdout)
        assert shown["pending_reason"] == answer["pending_reason"]
        assert shown["pending_reasons"] == answer["pending_reasons"]


def _applies_later() -> str:
    from src.utils.settings_store import APPLIES_LATER

    return APPLIES_LATER


# ---------------------------------------------------------------------------
# What an older slot reads of the settings file (KG K01 commit 1)
# ---------------------------------------------------------------------------
class _Starts:
    """A stand-in job runner for a start's settings reads: each start is recorded and answered as started,
    and nothing runs."""

    def __init__(self):
        self.started = []

    def new_job_id(self, kind):
        return f"{kind}-20261220-000000-{len(self.started):06x}"

    def start_data_job(self, kind, **kwargs):
        self.started.append((kind, kwargs))
        return {"success": True, "job_id": kwargs["job_id"], "status": "running", "error": None}

    def job_status(self, job_id):
        return {"job_id": job_id, "kind": "sources", "noun": "A source download", "status": "failed",
                "inputs": {"items": [{"role": "hpo", "choice": "server_file", "intake_name": "hp.obo"}]},
                "progress": {"items": {"hpo": {"level": "none", "reason": "not there"}}}}


class TestOlderSlotsStillReadTheSettingsFile:
    """**The saved settings file an older slot shares, pinned before K01** (BACKLOG 123, 2026-12-20; the K01-K03
    design, revision 3, D1.1, F1, §3.5). The A/B slots and an in-place rollback read one file. An older version
    keeps an unknown key beside `source_urls` when it rewrites the file, and refuses the whole file for a new
    role or a new shape of `source_urls`, losing every data location it reads from there. So K01 adds no key and
    no shape: a release is chosen per Get and recorded in the job's record and the receipt. These pins hold before
    and after K01."""

    def test_the_settings_contract_is_768e217fs(self):
        assert FORMAT == "shepherd-deployment-settings/1"
        assert ds.SETTING_KEYS == ("workspaces_root", "registry", "intake_dir", "sources_dir", "transfer_dir",
                                   "training_evidence_dirs", "source_urls")
        assert kg_sources.SOURCE_ROLES == ("mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype")

    def test_an_unknown_sibling_key_survives_save_apply_and_a_cleared_role(self, folders, service):
        later = {"hpo": {"release": "2026-09-01", "for": [HPO]}}
        _write({"source_urls": {"hpo": [HPO]}, "a_later_key": later})

        assert service.save_source_urls("mondo", [f"{MIRROR}/mondo.obo"]).apply.applied
        assert {part: _read()[part]["a_later_key"] for part in ("saved", "applied")} == {
            "saved": later, "applied": later}
        cleared = service.save_source_urls("hpo", [])
        assert cleared.save.saved and cleared.apply.applied
        assert _read()["applied"]["source_urls"] == {"mondo": [f"{MIRROR}/mondo.obo"]}
        assert service.save_and_apply({"sources_dir": str(folders["sources"])}).apply.applied
        assert {part: _read()[part]["a_later_key"] for part in ("saved", "applied")} == {
            "saved": later, "applied": later}
        assert ds.read_saved().problem is None

    @pytest.mark.parametrize("source_urls", [
        {"hpo": [HPO], "hpo_release": [HPO]},
        {"hpo": {"urls": [HPO], "release": "2026-09-01"}},
        {"hpo": [{"url": HPO, "release": "2026-09-01"}]},
    ], ids=["a-new-role", "a-mapping-for-a-role", "an-item-that-is-not-a-url"])
    def test_a_new_role_or_shape_of_source_urls_makes_the_whole_file_unreadable(self, folders, source_urls):
        """F1: why K01 never writes a release into `source_urls`. The whole file is refused, so the folders it
        also holds are lost to that reader."""
        _write({"sources_dir": str(folders["sources"]), "source_urls": source_urls})
        read = ds.read_saved()
        assert read.problem and read.repairable
        assert "sources_dir" not in read.applied

    def test_a_get_its_retry_and_a_build_leave_the_settings_file_as_it_was(self, folders, service,
                                                                          monkeypatch):
        """A Get, a Retry and a build read the settings once and write nothing to the file: its bytes are the
        same after each start, an unknown sibling key among them."""
        from src.api.services import source_acquisition, workspace_builds
        from src.api.services.source_acquisition import RequestItem

        (folders["intake"] / "hp.obo").write_bytes((REPO / "tests" / "fixtures" / "sources" / "hp.obo")
                                                   .read_bytes())
        path = _write({"source_urls": {"hpo": [HPO]}, "a_later_key": {"kept": True},
                       "sources_dir": str(folders["sources"]), "intake_dir": str(folders["intake"]),
                       "workspaces_root": str(folders["workspaces"])})
        before = path.read_bytes()
        starts = _Starts()
        monkeypatch.setattr(source_acquisition, "training_manager", starts)
        monkeypatch.setattr(workspace_builds, "training_manager", starts)

        assert source_acquisition.start([RequestItem("hpo", "configured"),
                                         RequestItem("mondo", "url", url=f"{MIRROR}/mondo.obo")])["success"]
        assert path.read_bytes() == before
        assert source_acquisition.retry("sources-20261220-000000-000000")["success"]
        assert path.read_bytes() == before
        answer = workspace_builds.start_build(workspace_builds.BuildForm("fresh", {}))
        assert not answer["success"] and set(answer["problems"]) >= set(kg_sources.SOURCE_ROLES)
        assert path.read_bytes() == before
        assert [kind for kind, _ in starts.started] == ["sources", "sources"]

    def test_a_release_get_and_its_retry_leave_the_settings_file_as_it_was(self, folders, service,
                                                                          monkeypatch):
        """K01 commit 4 (2026-12-20): a release is chosen per Get and recorded in the job's record, never saved.
        A release Get of the configured source and its Retry (from the recorded address) leave the file's bytes
        as they were, an unknown sibling key among them."""
        from src.api.services import source_acquisition
        from src.api.services.source_acquisition import RequestItem

        address = "https://purl.obolibrary.org/obo/hp/releases/2026-09-01/hp.obo"
        path = _write({"source_urls": {"hpo": [HPO]}, "a_later_key": {"kept": True},
                       "sources_dir": str(folders["sources"]), "intake_dir": str(folders["intake"]),
                       "workspaces_root": str(folders["workspaces"])})
        before = path.read_bytes()

        class _Released(_Starts):
            def job_status(self, job_id):
                return {"job_id": job_id, "kind": "sources", "noun": "A source download", "status": "failed",
                        "inputs": {"items": [{"role": "hpo", "choice": "release", "release": "2026-09-01",
                                              "urls": [address], "address": "configured", "retry_of": None}]},
                        "progress": {"items": {"hpo": {"level": "none", "reason": "404"}}}}

        starts = _Released()
        monkeypatch.setattr(source_acquisition, "training_manager", starts)
        assert source_acquisition.start([RequestItem("hpo", "release", release="2026-09-01")])["success"]
        assert path.read_bytes() == before
        assert source_acquisition.retry("sources-20261220-000000-000000")["success"]
        assert path.read_bytes() == before
        assert [(kw["inputs"]["items"][0]["address"], kw["inputs"]["items"][0]["urls"])
                for _, kw in starts.started] == [("configured", [address]), ("recorded", [address])]


# ---------------------------------------------------------------------------
# One file, read alike (A02, A03)
# ---------------------------------------------------------------------------
_SAVER = r"""
import sys
from src.utils import settings_store
key, value, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])
for n in range(rounds):
    if key == "source_urls":
        role, url = value.split("=", 1)
        outcome = settings_store.save({"source_urls": {role: [f"{url}/{n}"]}})
    else:
        outcome = settings_store.save({key: value})
    if not outcome.saved:
        print(outcome.message)
        sys.exit(3)
"""


def test_concurrent_saves_of_url_and_path_keys_lose_nothing(folders):
    """Four processes save at once, two roles' URLs and two folders, each read-modify-write
    under the file's real ``flock``: every last value is kept, the file always whole."""
    rounds = 12
    jobs = [("source_urls", f"hpo={MIRROR}/hp"), ("source_urls", f"mondo={MIRROR}/mondo"),
            ("registry", str(folders["registry"])), ("sources_dir", str(folders["sources"]))]
    processes = [subprocess.Popen([sys.executable, "-c", _SAVER, key, value, str(rounds)],
                                  cwd=REPO, env={**os.environ}, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
                 for key, value in jobs]
    for process in processes:
        out, _ = process.communicate(timeout=300)
        assert process.returncode == 0, out
    read = ds.read_file(_settings_path())
    assert read.problem is None
    assert read.saved == {"registry": str(folders["registry"]),
                          "sources_dir": str(folders["sources"]),
                          "source_urls": {"mondo": (f"{MIRROR}/mondo/{rounds - 1}",),
                                          "hpo": (f"{MIRROR}/hp/{rounds - 1}",)}}


def test_a_new_process_reads_what_was_saved_and_applied(folders, service):
    """What a restart reads (the launcher's half is the integration lane's A02): a new
    process, with no ``SHEPHERD_*`` location set, reads the same folder and URLs from the one
    file this process applied."""
    assert service.save_and_apply({"sources_dir": str(folders["sources"])}).apply.applied
    assert service.save_source_urls("mondo", [f"{MIRROR}/mondo.obo"]).apply.applied
    script = ("from src.config import server_settings as ss\n"
              "from src.ontology.settings import load_ontology_settings as load\n"
              "s = load()\n"
              "print(ss.sources_directory().value)\n"
              "print(s.urls_for('mondo')[0], s.url_layers['mondo'])\n")
    done = subprocess.run([sys.executable, "-c", script], cwd=REPO, capture_output=True,
                          text=True, timeout=120, env={**os.environ})
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [str(folders["sources"]),
                                        f"{MIRROR}/mondo.obo settings"]


# ---------------------------------------------------------------------------
# Needs the job runner's slots (§2.7: the jobs lane's run_with_slots and busy_reason)
# ---------------------------------------------------------------------------
@pytest.fixture
def runner(monkeypatch):
    """The real job runner, its processes stand-ins (`FakeProcess`), in place of the
    service's singleton: a GPU job and a data job run in their own slots."""
    from unittest.mock import patch

    from src.api.services import data_locations
    from src.api.services import training_manager as tm
    from tests.fixtures.job_processes import FakeProcess

    manager = tm.TrainingManager()
    monkeypatch.setattr(data_locations, "training_manager", manager)
    processes = []

    def popen(*args, **kwargs):
        processes.append(FakeProcess(pid=4321 + len(processes)))
        return processes[-1]

    with patch("subprocess.Popen", side_effect=popen):
        yield manager, processes
    for process in processes:
        process.finish(0)


def _data_job(manager, monkeypatch, tmp_path):
    """A data job of a test type (``resource=DATA``) through the runner's real start."""
    from src.api.services import training_manager as tm

    kind = tm.JobType("probe", "A probe data job", "No probe data job is running",
                      "scripts/deployment_settings.py", "cancelled", resource=tm.DATA)
    monkeypatch.setitem(tm.JOB_TYPES, "probe", kind)
    started = manager.start_data_job("probe", job_id=manager.new_job_id("probe"), args=["show"],
                                     inputs={}, owned_paths=[], folders={})
    assert started["success"], started
    return started


def test_with_the_runner_a_url_applies_while_a_gpu_job_runs_and_a_cuda_holder_holds(
        folders, runner, monkeypatch, tmp_path):
    """A03 through the real runner (needs the job runner's slots)."""
    from src.api.services import data_locations
    from src.utils.gpu_lock import GpuLock

    manager, _ = runner
    _write({"workspaces_root": str(folders["workspaces"])},
           saved={"workspaces_root": str(folders["other"])})
    assert manager.start_training({"data_dir": str(tmp_path / "ws"), "learning_stage": "base",
                                   "device": "cpu"})["success"]
    with GpuLock(folders["workspaces"] / ss.GPU_LOCK_FILE_NAME, job_type="inference",
                 command="this service's CUDA model").acquire():
        done = data_locations.save_source_urls("hpo", [f"{MIRROR}/hp.obo"])
        assert done.save.saved and done.apply.applied, done.apply.message
        outcome = data_locations.apply_saved()
        assert not outcome.applied
        assert "training is running" in outcome.pending_reasons["workspaces_root"].lower()


def test_with_the_runner_the_workspaces_folder_waits_while_a_data_job_runs(
        folders, runner, monkeypatch, tmp_path):
    """A03 through the real runner (needs the job runner's slots): a data job does not take
    the GPU slot, yet the workspaces folder a build writes into waits for it, and the
    results registry a package import stages into does too (packages I.3.8, lane Q5,
    2026-12-02); the intake folder does not."""
    from src.api.services import data_locations

    manager, processes = runner
    _write({"workspaces_root": str(folders["workspaces"])},
           saved={"workspaces_root": str(folders["other"]), "registry": str(folders["registry"]),
                  "intake_dir": str(folders["intake"])})
    _data_job(manager, monkeypatch, tmp_path)
    assert manager.busy_reason("gpu") is None and manager.busy_reason("data")
    outcome = data_locations.apply_saved()
    assert outcome.applied_keys == ("intake_dir",)
    assert "a probe data job" in outcome.pending_reasons["workspaces_root"].lower()
    assert data_locations.view().pending_reasons == {
        "workspaces_root": outcome.pending_reasons["workspaces_root"],
        "registry": outcome.pending_reasons["workspaces_root"]}
    processes[-1].finish(0)
    deadline = time.monotonic() + 10
    while manager.busy_reason("data") is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert data_locations.apply_saved().applied_keys == ("workspaces_root", "registry")
    assert ss.workspaces_root().value == folders["other"]


def test_with_the_runner_the_source_files_folder_waits_while_the_slots_are_closed(
        folders, runner):
    """The source files folder waits for the data slot only, and a restart or a stop closes
    every slot (`busy_reason`, the runner's words for each resource): while they are closed
    its change stays pending, in the view as Apply says it, and a source URL saved meanwhile
    is applied. Once the slots open again it applies (needs the job runner's slots)."""
    from src.api.services import data_locations

    manager, _ = runner
    _write({"sources_dir": str(folders["sources"])}, saved={"sources_dir": str(folders["other"])})
    assert manager.close_if_idle()
    try:
        assert manager.busy_reason("gpu") == manager.busy_reason("data") is not None
        done = data_locations.save_source_urls("hpo", [f"{MIRROR}/hp.obo"])
        assert done.apply.applied_keys == ("source_urls",), done.apply.message
        outcome = data_locations.apply_saved()
        assert outcome.applied_keys == () and outcome.pending
        assert outcome.pending_reasons["sources_dir"].startswith(
            "the backend is stopping or restarting, so ")
        assert data_locations.view().pending_reasons == outcome.pending_reasons
        assert ss.sources_directory().value == folders["sources"]
    finally:
        manager.open(closed_by=manager.CLOSED_BY_RESTART)
    assert data_locations.apply_saved().applied_keys == ("sources_dir",)
    assert ss.sources_directory().value == folders["other"]
