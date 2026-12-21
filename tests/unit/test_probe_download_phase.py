"""The deployment probe's download phase (G), without a network.

Phase G exists to show that a deployment machine can complete the production
fetch path — configured sources, destination rules, staging, the imports and
role checks, publish — on its real network. These tests replace only the
transfer (`download_ontology`) and DNS, and check the three things the phase
owes its reader:

  * the category it reports is the one the production path decided, for a
    success and for each kind of failure — a transfer that succeeded is not a
    pass unless the file loaded, passed both checks and was published as the
    bytes that were verified;
  * nothing outside `--work-dir` is written, and a write there is caught;
  * the report carries no path, no source host and no proxy credential.

**Phase K, the Datasets round's data flow (T08)**, is tested here too, for
real: the two commands as their own processes, given the job runner's
progress file, the synthetic source set served on 127.0.0.1, every folder
under the test's own directory (HOME included: the builds make the ontology
loader's empty default cache there). It passes, with its facts held to each
other and no path or host in the report; it runs in every run but a
download-only one; and each of K1-K4 fails against a deliberately broken
variant of what it checks (`BROKEN`), a command stood in for, its arguments
changed, or its output changed after it ran.

Module: tests/unit/test_probe_download_phase.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import socket
import sys
from pathlib import Path

import pytest

pytest.importorskip("pronto")

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MONDO = (b"format-version: 1.2\ndata-version: releases/2026-09-01\nontology: mondo\n\n"
         b"[Term]\nid: MONDO:0000001\nname: d\n\n[Term]\nid: MONDO:0000002\nname: e\n")
HPO = (b"format-version: 1.2\ndata-version: hp/releases/2026-09-01\nontology: hp\n\n"
       b"[Term]\nid: HP:0000001\nname: p\n")
MONDO_OWL = (
    b'<?xml version="1.0"?>\n<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
    b'xmlns:owl="http://www.w3.org/2002/07/owl#">\n'
    b'<owl:Ontology rdf:about="http://purl.obolibrary.org/obo/mondo.owl"/>\n'
    b'<owl:Class rdf:about="http://purl.obolibrary.org/obo/MONDO_0000001"/>\n</rdf:RDF>\n'
)
SOURCES = {
    "mondo": ("https://purl.example/obo/mondo.obo", "https://purl.example/obo/mondo.owl"),
    "hpo": ("https://purl.example/obo/hp.obo",),
    "go": (), "mp": (),
}


def _probe():
    spec = importlib.util.spec_from_file_location(
        "probe_deployment", REPO / "scripts" / "probe_deployment.py")
    module = importlib.util.module_from_spec(spec)
    # Its dataclasses resolve their own module by name while being built.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A configured root and a default cache that must stay untouched, no
    network at all, and a transfer the test decides."""
    import src.ontology.download as download_module
    import src.ontology.loader as loader_module
    import src.ontology.settings as settings_module

    for name in ("http_proxy", "https_proxy", "ftp_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)

    def no_network(*args, **kwargs):
        raise socket.gaierror(socket.EAI_NONAME, "no network in a unit test")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)

    root = tmp_path / "configured_root"
    root.mkdir()
    (root / "mondo.obo").write_bytes(MONDO.replace(b"2026-09-01", b"2025-01-01"))
    home_cache = tmp_path / "home_cache"
    home_cache.mkdir()
    (home_cache / "hpo.obo").write_bytes(HPO)
    monkeypatch.setattr(loader_module, "default_cache_dir", lambda: home_cache)

    settings = {"value": settings_module.OntologySettings(roots=(root,), sources=dict(SOURCES))}
    monkeypatch.setattr(settings_module, "load_ontology_settings",
                        lambda config_path=None: settings["value"])

    plan = {"mondo.obo": MONDO, "mondo.owl": MONDO_OWL, "hp.obo": HPO}
    calls = []

    def transfer(url, destination, **kwargs):
        calls.append(url)
        outcome = plan[url.rsplit("/", 1)[-1]]
        if isinstance(outcome, BaseException):
            raise outcome
        Path(destination).write_bytes(outcome)
        return Path(destination)

    monkeypatch.setattr(download_module, "download_ontology", transfer)
    work = tmp_path / "work"
    work.mkdir()
    return {"plan": plan, "calls": calls, "root": root, "home_cache": home_cache,
            "work": work, "settings": settings, "settings_module": settings_module}


def _run_phase(world):
    probe = _probe()
    report = probe.Report()
    probe.phase_download(report, world["work"])
    return {p.probe_id: p for p in report.probes}


class TestASuccessIsMoreThanATransfer:

    def test_both_ontologies_are_published_as_the_bytes_that_were_verified(self, world):
        probes = _run_phase(world)

        assert {k: p.status for k, p in probes.items()} == {
            "G0": "passed", "G1": "passed", "G2": "passed", "G9": "passed"}
        mondo, hpo = probes["G1"].facts, probes["G2"].facts
        assert mondo["outcome"] == hpo["outcome"] == "published"
        assert mondo["source_digest"] == hashlib.sha256(MONDO).hexdigest()
        assert hpo["source_digest"] == hashlib.sha256(HPO).hexdigest()
        assert mondo["data_version"] == "releases/2026-09-01"
        assert mondo["attempts"] == [{"index": 1, "format": "obo", "outcome": "delivered"}]
        assert mondo["term_count"] == 2 and mondo["format"] == "obo"
        cache = world["work"] / "download_cache"
        assert sorted(p.name for p in cache.iterdir()) == ["hpo.obo", "mondo.obo"]

    def test_it_forces_a_download_even_with_candidates_on_disk(self, world):
        """The configured root holds a MONDO and the default cache an HPO; a
        phase that selected them would report a download that never happened."""
        _run_phase(world)

        assert world["calls"] == ["https://purl.example/obo/mondo.obo",
                                  "https://purl.example/obo/hp.obo"]

    def test_a_fallback_is_recorded_source_by_source(self, world):
        from src.ontology.download import OntologyHostUnresolved

        world["plan"]["mondo.obo"] = OntologyHostUnresolved("no answer")

        mondo = _run_phase(world)["G1"].facts

        assert mondo["outcome"] == "published" and mondo["format"] == "owl"
        assert mondo["attempts"] == [
            {"index": 1, "format": "obo", "outcome": "host_unresolved"},
            {"index": 2, "format": "owl", "outcome": "delivered"},
        ]

    def test_the_network_is_described_per_source_without_hosts(self, world):
        mondo = _run_phase(world)["G1"].facts

        assert mondo["network_at_probe_time"] == [
            {"index": 1, "scheme": "https", "host_resolves_here": False,
             "goes_through_proxy": False, "host_allow_listed": False},
            {"index": 2, "scheme": "https", "host_resolves_here": False,
             "goes_through_proxy": False, "host_allow_listed": False},
        ]
        assert mondo["sources_configured"] == 2
        assert mondo["sources_are_project_defaults"] is False


class TestEachFailureIsNamedByWhatDecidedIt:

    @pytest.mark.parametrize("make,outcome,attempt", [
        (lambda d: d.OntologyDestinationRefused("refused"), "refused_by_policy", "refused_by_policy"),
        (lambda d: d.OntologyHostUnresolved("no answer"), "transfer_failed", "host_unresolved"),
        (lambda d: d.OntologyTruncatedError("short"), "transfer_failed", "truncated"),
        (lambda d: d.OntologyDownloadError("reset"), "transfer_failed", "transfer_failed"),
    ], ids=["policy", "dns", "truncated", "transfer"])
    def test_a_fetch_that_delivered_nothing(self, world, make, outcome, attempt):
        import src.ontology.download as download_module

        world["plan"]["mondo.obo"] = make(download_module)
        world["plan"]["mondo.owl"] = make(download_module)

        g1 = _run_phase(world)["G1"]

        assert g1.status == "failed"
        assert g1.facts["outcome"] == outcome
        assert [a["outcome"] for a in g1.facts["attempts"]] == [attempt, attempt]

    def test_the_loader_keeps_a_failed_fetchs_attempts_too(self, world):
        """`last_fetch_attempts` is documented as set on failure as well as
        success; the first version set it only on success."""
        import src.ontology.download as download_module
        from src.ontology.loader import OntologyFetchError, OntologyLoader

        world["plan"]["mondo.obo"] = download_module.OntologyDownloadError("reset")
        world["plan"]["mondo.owl"] = download_module.OntologyDownloadError("reset")
        loader = OntologyLoader(cache_dir=world["work"] / "c")

        with pytest.raises(OntologyFetchError) as caught:
            loader.fetch_ontology("mondo", force_download=True, roots=[])

        assert loader.last_fetch_attempts == caught.value.attempts
        assert [a.outcome for a in loader.last_fetch_attempts] == ["transfer_failed"] * 2

    @pytest.mark.parametrize("body,outcome", [
        (HPO, "wrong_ontology"),
        (MONDO.replace(b"ontology: mondo\n", b"ontology: mondo\nimport: http://x.invalid/y.obo\n"),
         "imports_declared"),
        (b"format-version: 1.2\n[Term\nthis is not obo\n", "failed_otherwise"),
    ], ids=["role", "imports", "unparseable"])
    def test_a_transfer_that_succeeded_is_not_a_pass(self, world, body, outcome):
        world["plan"]["mondo.obo"] = body

        g1 = _run_phase(world)["G1"]

        assert g1.status == "failed"
        assert g1.facts["outcome"] == outcome
        assert g1.facts["attempts"] == [{"index": 1, "format": "obo", "outcome": "delivered"}]
        cache = world["work"] / "download_cache"
        assert not (cache / "mondo.obo").exists(), "a rejected download was published"
        assert not [p for p in cache.iterdir() if p.name.endswith(".staged")]

    @pytest.mark.parametrize("refused", ["folder", "listing", "staging"])
    def test_a_cache_the_system_refuses_is_the_local_file_systems_outcome(
            self, world, monkeypatch, refused):
        """K01 part 2 close-out, R1 (2026-12-21): since fix round 4 (529921a6) the build says a
        refusal of the download's cache (its folder made, its listing, a staging file created)
        as `BuildRefused` by its class (`workspace_build._selected`), so this phase read it as
        "the delivered file could not be loaded" (``failed_otherwise``) with nothing fetched; at
        182beac2 it was the OSError, "the work directory could not be written"
        (``local_filesystem_error``). The type and the closed reason only: no path, no text."""
        import errno

        import src.ontology.loader as loader_module

        text = "REFUSED_BY_THE_SYSTEM_TEXT"
        cache = world["work"] / "download_cache"
        if refused == "folder":
            real_mkdir = Path.mkdir

            def mkdir(self, *args, **kwargs):
                if self == cache:
                    raise PermissionError(errno.EACCES, text, str(self))
                return real_mkdir(self, *args, **kwargs)

            monkeypatch.setattr(Path, "mkdir", mkdir)
        elif refused == "listing":
            cache.mkdir()
            real_iterdir = Path.iterdir

            def iterdir(self):
                if self == cache:
                    raise PermissionError(errno.EACCES, text, str(self))
                return real_iterdir(self)

            monkeypatch.setattr(Path, "iterdir", iterdir)
        else:
            real_create = loader_module.create_staging_file

            def create(target, *args, **kwargs):
                if Path(target).parent == cache:
                    raise PermissionError(errno.EACCES, text, f"{cache}/.x.staged")
                return real_create(target, *args, **kwargs)

            monkeypatch.setattr(loader_module, "create_staging_file", create)

        probes = _run_phase(world)

        for key, name in (("G1", "mondo"), ("G2", "hpo")):
            probe = probes[key]
            assert probe.status == "failed"
            assert probe.detail == f"{name}: the work directory could not be written"
            assert probe.facts["outcome"] == "local_filesystem_error"
            assert probe.facts["error_type"] == "BuildRefused"
            assert probe.facts["reason"] == "kept_read_refused_permission"
            assert probe.facts["attempts"] == []
            said = json.dumps(probe.facts) + probe.detail
            assert text not in said and str(world["work"]) not in said
        assert world["calls"] == []

    def test_an_unreadable_configuration_is_said_once_and_the_rest_skip(self, world, monkeypatch):
        settings_module = world["settings_module"]

        def broken(config_path=None):
            raise settings_module.OntologySettingsError("ontology.allowed_hosts lists 'x://y'")

        monkeypatch.setattr(settings_module, "load_ontology_settings", broken)

        probes = _run_phase(world)

        assert probes["G0"].status == "failed"
        assert probes["G0"].facts == {"outcome": "configuration_invalid",
                                      "error_type": "OntologySettingsError"}
        assert {probes[k].status for k in ("G1", "G2", "G9")} == {"skipped"}

    def test_no_configured_source_is_its_own_category(self, world):
        world["settings"]["value"] = world["settings_module"].OntologySettings(
            roots=(world["root"],), sources={"mondo": (), "hpo": (), "go": (), "mp": ()})

        g1 = _run_phase(world)["G1"]

        assert g1.facts["outcome"] == "no_source" and g1.facts["attempts"] == []


class TestNothingOutsideTheWorkDirectory:

    def test_the_configured_root_and_the_default_cache_are_left_alone(self, world):
        before = {p: p.read_bytes() for d in (world["root"], world["home_cache"])
                  for p in d.iterdir()}

        assert _run_phase(world)["G9"].status == "passed"
        assert {p: p.read_bytes() for p in before} == before

    @pytest.mark.parametrize("where", ["root", "home_cache"])
    def test_a_write_there_is_caught(self, world, monkeypatch, where):
        """The check has to be able to fail, for each place it guards: a
        transfer that also drops a file there is reported, not passed."""
        import src.ontology.download as download_module

        stubbed = download_module.download_ontology

        def leaky(url, destination, **kwargs):
            (world[where] / "stray.obo").write_bytes(HPO)
            return stubbed(url, destination, **kwargs)

        monkeypatch.setattr(download_module, "download_ontology", leaky)

        g9 = _run_phase(world)["G9"]

        assert g9.status == "failed" and "created" in g9.detail


class TestThePhaseChecksWhatItReports:
    """Two claims a pass makes that the production path always satisfies, so
    only a broken production path can show the phase would notice."""

    def test_published_bytes_that_are_not_the_verified_ones_fail(self, world, monkeypatch):
        import src.ontology.loader as loader_module

        genuine = loader_module.os.replace

        def swap_on_publish(src, dst):
            genuine(src, dst)
            if str(dst).endswith("mondo.obo"):
                Path(dst).write_bytes(MONDO + b"\n")

        monkeypatch.setattr(loader_module.os, "replace", swap_on_publish)

        g1 = _run_phase(world)["G1"]

        assert g1.status == "failed" and "not the bytes that were verified" in g1.detail

    def test_a_staging_file_left_behind_fails(self, world, monkeypatch):
        import src.ontology.download as download_module

        stubbed = download_module.download_ontology

        def leaves_one(url, destination, **kwargs):
            (Path(destination).parent / ".mondo.obo.leftover.staged").write_bytes(b"")
            return stubbed(url, destination, **kwargs)

        monkeypatch.setattr(download_module, "download_ontology", leaves_one)

        g1 = _run_phase(world)["G1"]

        assert g1.status == "failed" and "staging file" in g1.detail


class TestTheCommandLine:

    def _quiet_phases(self, probe, monkeypatch, *, forbid=()):
        def explode(*args, **kwargs):
            raise AssertionError("a phase ran that the flags excluded")

        def environment(report, device, **kwargs):
            return {"resolved_device": "cpu"}

        monkeypatch.setattr(probe, "phase_environment", environment)
        for name in ("phase_writer", "phase_workspace", "phase_training", "phase_serving",
                     "phase_real_build", "phase_download", "phase_data_flow"):
            monkeypatch.setattr(probe, name, explode if name in forbid else (lambda *a, **k: None))

    def test_the_download_is_opt_in(self, tmp_path, monkeypatch):
        probe = _probe()
        self._quiet_phases(probe, monkeypatch, forbid=("phase_download",))

        assert probe.main(["--work-dir", str(tmp_path / "w"), "--report",
                           str(tmp_path / "r.json")]) == 0

    def test_download_only_runs_nothing_else(self, tmp_path, monkeypatch):
        probe = _probe()
        self._quiet_phases(probe, monkeypatch, forbid=(
            "phase_writer", "phase_workspace", "phase_training", "phase_serving",
            "phase_real_build", "phase_data_flow"))
        ran = []
        monkeypatch.setattr(probe, "phase_download", lambda report, work: ran.append(work))

        assert probe.main(["--work-dir", str(tmp_path / "w"), "--report",
                           str(tmp_path / "r.json"), "--download-only"]) == 0
        assert ran == [tmp_path / "w"]
        settings = json.loads((tmp_path / "r.json").read_text())["settings"]
        assert settings["download_only"] is True and settings["download_requested"] is True

    def test_the_data_flow_runs_in_every_run_but_a_download_only_one(self, tmp_path,
                                                                      monkeypatch):
        """Phase K (the Datasets round, T08) needs no flag, no network and no
        device, so a run without flags runs it, in its work directory."""
        probe = _probe()
        self._quiet_phases(probe, monkeypatch)
        ran = []
        monkeypatch.setattr(probe, "phase_data_flow", lambda report, work: ran.append(work))

        assert probe.main(["--work-dir", str(tmp_path / "w"), "--report",
                           str(tmp_path / "r.json")]) == 0
        assert ran == [tmp_path / "w"]

    def test_download_only_with_a_real_build_is_refused(self):
        with pytest.raises(SystemExit) as caught:
            _probe().parse_args(["--work-dir", "w", "--download-only", "--external-dir", "e"])

        assert caught.value.code == 2


def test_the_report_names_no_path_no_host_and_no_credential(world, tmp_path, monkeypatch):
    """End to end through `main`, with a proxy whose URL carries a password.
    The report may say a proxy was involved; it may not say which, or how to
    log in to it, and it may name no source host and no directory."""
    probe = _probe()
    monkeypatch.setattr(probe, "phase_environment",
                        lambda report, device, **kwargs: {"resolved_device": "cpu"})
    monkeypatch.setenv("https_proxy", "http://probe-user:s3cret@proxy.hospital.internal:3128")
    report_path = tmp_path / "report.json"

    status = probe.main(["--work-dir", str(tmp_path / "w"), "--report", str(report_path),
                         "--download-only"])

    text = report_path.read_text()
    payload = json.loads(text)
    assert status == 0, [(p["id"], p["status"], p["detail"]) for p in payload["probes"]]
    for forbidden in (str(tmp_path), "purl.example", "proxy.hospital.internal", "s3cret",
                      "probe-user", str(Path.home())):
        assert forbidden not in text, f"the report carries {forbidden!r}"
    g1 = next(p for p in payload["probes"] if p["id"] == "G1")
    assert g1["facts"]["network_at_probe_time"][0]["goes_through_proxy"] is True


# ---------------------------------------------------------------------------
# Review of cc91a89..f25d25a: the two P2s, through the real `main`
# ---------------------------------------------------------------------------

class TestDownloadOnlyIsNotAGpuVerdict:
    """`--download-only` ran the whole environment phase, whose A4 launches
    kernels: a GPU that is detected but cannot run this build's kernels failed
    the run although both downloads were published."""

    def test_a_broken_gpu_does_not_fail_a_download_only_run(self, world, tmp_path, monkeypatch):
        import torch

        probe = _probe()

        def no_kernels(*args, **kwargs):
            raise RuntimeError("no kernel image is available for execution on the device")

        # Detected, with plausible properties — and unable to run anything.
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 1))
        monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_90"])
        monkeypatch.setattr(torch.cuda, "get_device_properties",
                            lambda *a: type("P", (), {"total_memory": 128e9})())
        monkeypatch.setattr(torch.Tensor, "cuda", no_kernels)
        report_path = tmp_path / "report.json"

        status = probe.main(["--work-dir", str(tmp_path / "w"), "--report", str(report_path),
                             "--download-only"])

        payload = json.loads(report_path.read_text())
        ran = {p["id"]: p["status"] for p in payload["probes"]}
        assert status == 0, ran
        assert ran["G1"] == ran["G2"] == ran["G9"] == "passed"
        assert "A1" in ran and not {"A2", "A3", "A4"} & set(ran), (
            "a download-only run executed device checks"
        )
        assert payload["settings"]["device"] is None


class TestTheReportCarriesNoFileDeclaredSecrets:
    """`data-version` is text the file chooses, and G9's failure listed the
    names it found. Both went into the report verbatim."""

    @pytest.mark.parametrize("declared", [
        "https://probe-user:s3cret@mirror.hospital.internal/private/releases/2026-09-01/mondo.obo",
        "sensitive-directory/private-copy/2026-09-01",
        "C:\\\\Users\\\\clinician\\\\mondo 2026-09-01",
    ], ids=["url-with-credentials", "relative-path", "windows-path"])
    def test_a_version_that_is_not_a_release_label_is_withheld(self, world, tmp_path, declared):
        probe = _probe()
        world["plan"]["mondo.obo"] = MONDO.replace(b"releases/2026-09-01", declared.encode())
        report_path = tmp_path / "report.json"

        status = probe.main(["--work-dir", str(tmp_path / "w"), "--report", str(report_path),
                             "--download-only"])

        text = report_path.read_text()
        assert status == 0
        for fragment in ("s3cret", "probe-user", "hospital", "private", "sensitive", "clinician",
                         "Users"):
            assert fragment not in text, f"the report carries {fragment!r}"
        g1 = next(p for p in json.loads(text)["probes"] if p["id"] == "G1")["facts"]
        assert g1["data_version"] is None and g1["data_version_withheld"] is True
        assert g1["data_version_date"] == "2026-09-01"
        assert g1["source_digest"], "the exact identity must survive the withholding"

    @pytest.mark.parametrize("declared", [
        "releases/2026-09-01", "hp/releases/2026-09-01",
        "mondo/releases/2026-09-01/mondo-simple.owl", "releases/2026-08-25/mp.obo", "2026-09-01",
    ])
    def test_a_release_label_is_reported_as_it_is(self, declared):
        assert _probe()._reportable_version(declared) == {
            "data_version": declared, "data_version_withheld": False,
            "data_version_date": declared.split("/")[-2] if declared.endswith((".obo", ".owl"))
            else declared.rsplit("/", 1)[-1],
        }

    def test_a_g9_failure_names_no_file(self, world, tmp_path, monkeypatch):
        import src.ontology.download as download_module

        probe = _probe()
        stubbed = download_module.download_ontology

        def leaky(url, destination, **kwargs):
            stray = world["root"] / "sensitive-directory" / "private-copy.obo"
            stray.parent.mkdir(exist_ok=True)
            stray.write_bytes(HPO)
            return stubbed(url, destination, **kwargs)

        monkeypatch.setattr(download_module, "download_ontology", leaky)
        report_path = tmp_path / "report.json"

        status = probe.main(["--work-dir", str(tmp_path / "w"), "--report", str(report_path),
                             "--download-only"])

        text = report_path.read_text()
        assert status == 1
        assert "sensitive-directory" not in text and "private-copy" not in text
        g9 = next(p for p in json.loads(text)["probes"] if p["id"] == "G9")
        assert g9["status"] == "failed"
        assert g9["facts"]["changes"] == [
            {"location": 0, "kind": "configured root", "created": 1, "removed": 0, "rewritten": 0},
            {"location": 1, "kind": "default cache", "created": 0, "removed": 0, "rewritten": 0},
        ]


def test_g9_counts_a_rewritten_file_as_rewritten(world, monkeypatch):
    """An existing file changed in place is neither created nor removed."""
    import src.ontology.download as download_module

    stubbed = download_module.download_ontology

    def rewrites(url, destination, **kwargs):
        (world["root"] / "mondo.obo").write_bytes(MONDO + b"\n")
        return stubbed(url, destination, **kwargs)

    monkeypatch.setattr(download_module, "download_ontology", rewrites)

    g9 = _run_phase(world)["G9"]

    assert g9.status == "failed"
    assert g9.facts["changes"][0] == {"location": 0, "kind": "configured root",
                                      "created": 0, "removed": 0, "rewritten": 1}


# ---------------------------------------------------------------------------
# Phase K: the data flow (the Datasets round, T08), for real on loopback
# ---------------------------------------------------------------------------
@pytest.fixture
def data_flow(tmp_path, monkeypatch):
    """The probe module and a work directory, with a saved settings file of
    the test's own that does not exist, as the probe names one of its own for
    its run (`_probes_own_settings_file`), so no account's saved settings
    reach the two commands; and a HOME of the test's own, where the builds
    make the ontology loader's default cache (`phase_data_flow`'s docstring)."""
    from src.config.deployment_settings import ENV_SETTINGS_FILE

    monkeypatch.setenv(ENV_SETTINGS_FILE, str(tmp_path / "no-settings" / "deployment.json"))
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    work = tmp_path / "work"
    work.mkdir()
    return _probe(), work


def _run_data_flow(probe, work):
    report = probe.Report()
    probe.phase_data_flow(report, work)
    return {p.probe_id: p for p in report.probes}


def test_the_data_flow_passes_and_its_report_names_no_path_or_host(data_flow, tmp_path):
    """K1-K4 on the synthetic source set: every one passes, the digests the
    acquisition took are the ones the build's record names, each file has the
    download's receipt and the import folder's, each job's progress says how
    it ended (published, or the number fields its refusal is about), and
    nothing in the report names a directory, the loopback host or a port.
    Outside the work directory, HOME holds nothing: until 2026-12-15 it held
    the loader's empty default cache folder (T08 review R4), which a build
    naming every file no longer makes (Codex's review of 4b0e5b83, B4)."""
    probe, work = data_flow
    ran = _run_data_flow(probe, work)

    assert list(ran) == list(probe.DATA_FLOW_PROBES)
    assert {k: (p.status, p.detail) for k, p in ran.items()} == {
        k: ("passed", ran[k].detail) for k in ran}
    acquired = {role: facts["sha256"] for role, facts in ran["K1"].facts["sources"].items()}
    recorded = {role: entry["digest"]
                for role, entry in ran["K3"].facts["dataset_record"]["sources"].items()}
    assert acquired == recorded and len(acquired) == 4
    assert ran["K1"].facts["requests"] == 8
    assert {facts["method"] for facts in ran["K1"].facts["sources"].values()} == {"download"}
    assert ran["K2"].facts["receipts_per_file"] == 2
    assert ran["K3"].facts["dataset_record"]["origin"] == "files"
    assert (ran["K3"].facts["train_diseases"], ran["K3"].facts["val_diseases"]) == (4, 1)
    assert ran["K3"].facts["publish"]["judged"] is False
    assert [ran[k].facts["progress_stage"] for k in ("K1", "K2", "K3")] == ["published"] * 3
    assert ran["K4"].facts == {
        "taken": {"exit": 1, "written": False, "refused_fields": []},
        "not_chosen": {"exit": 1, "written": False, "refused_fields": []},
        "budget": {"exit": 1, "written": False, "refused_fields": ["num_train"]}}
    text = json.dumps([(p.detail, p.facts) for p in ran.values()])
    for forbidden in (str(tmp_path), "127.0.0.1", "localhost", "http://"):
        assert forbidden not in text, f"the report carries {forbidden!r}"
    workspaces = work / "k" / "workspaces"
    assert sorted(p.name for p in workspaces.iterdir()) == [probe.DATA_FLOW_WORKSPACE]
    # The runner's progress files, one per job, named as the runner names them.
    assert sorted(p.name for p in (work / "k").glob("*.progress.json")) == sorted(
        f"{job}.progress.json" for job in probe.DATA_FLOW_JOBS.values())
    home = tmp_path / "home"
    assert sorted(str(p.relative_to(home)) for p in home.rglob("*")) == []


def test_the_build_is_given_the_services_own_argument_list(data_flow, monkeypatch):
    """**One argument list for the service and the probe** (KG K01 commit 2, BACKLOG 123, 2026-12-20; the K01-K03
    design, D1.2, P2-1): phase K's build is given `workspace_builds.build_job_args`' list, the store by
    ``--sources-dir`` and each file by ``--source`` and its digest, never a path flag, then the runner's job id
    and progress file. Until then the probe kept its own copy of the job's path flags, which could drift."""
    from src.api.services.workspace_builds import BuildForm, build_job_args

    probe, work = data_flow
    real, seen = probe._data_flow_cli, {}

    def cli(script, argv):
        if "build-probe-k3" in argv:
            seen["argv"] = list(argv)
        return real(script, argv)

    monkeypatch.setattr(probe, "_data_flow_cli", cli)
    ran = _run_data_flow(probe, work)
    assert ran["K3"].status == "passed", ran["K3"].detail
    digests = {role: entry["digest"] for role, entry in ran["K3"].facts["dataset_record"]["sources"].items()}
    target = work / "k" / "workspaces" / probe.DATA_FLOW_WORKSPACE
    form = BuildForm(probe.DATA_FLOW_WORKSPACE, digests, **probe.DATA_FLOW_BUILD)
    assert seen["argv"] == [*build_job_args(target, work / "k" / "sources", digests, form),
                            *probe._as_job("build-probe-k3", work / "k")]
    assert not {"--mondo-path", "--hpo-path", "--phenotype-hpoa-path", "--genes-to-phenotype-path",
                "--expect-sha256"} & set(seen["argv"])


def _store_file(work, role):
    [path] = (work / "k" / "sources" / role).glob("*/" + _FIXTURE_NAMES[role])
    return path


_FIXTURE_NAMES = {"mondo": "mondo.obo", "hpo": "hp.obo", "phenotype_hpoa": "phenotype.hpoa",
                  "genes_to_phenotype": "genes_to_phenotype.txt"}


def _other_bytes(path):
    """`path` rewritten in place with as many bytes, one of them changed."""
    import os

    data = bytearray(path.read_bytes())
    data[-2] = ord("#") if data[-2] != ord("#") else ord("%")
    os.chmod(path, 0o644)
    path.write_bytes(bytes(data))


def _swap_link(work, role):
    """The import folder's file replaced by a link to the stored one, as a
    store that linked the user's file in would leave it."""
    import os

    given = work / "k" / "intake" / _FIXTURE_NAMES[role]
    given.unlink()
    os.link(_store_file(work, role), given)


def _rebuilt_in_place(probe, real, work, script, argv):
    """The rule before the Datasets round: a taken name rebuilt in place."""
    import shutil

    workspace = work / "k" / "workspaces" / probe.DATA_FLOW_WORKSPACE
    shutil.move(str(workspace), str(work / "moved-aside"))
    return real(script, argv)


def _another_mondo(work, argv):
    """The build pointed at a MONDO file with one other byte in its header,
    named by path instead of by the digest chosen: a build that read another
    file than the one chosen and recorded what it read. *KG K01 (2026-12-20):
    the job names each file by its digest (``--source``); until then this
    variant changed its ``--mondo-path`` and dropped its expected digest.*"""
    other = work / "other-mondo" / "mondo.obo"
    other.parent.mkdir()
    other.write_bytes(_store_file(work, "mondo").read_bytes().replace(b"2026-11-03", b"2026-11-04"))
    return _by_path(argv, "mondo", other)


def _by_path(argv, role, path):
    """`argv` with `role`'s ``--source ROLE=SHA256`` replaced by its own path
    flag naming `path`: a file named by path, whose bytes nothing compares with
    the digest chosen."""
    out = list(argv)
    at = next(i for i, a in enumerate(out) if a == "--source" and out[i + 1].startswith(role + "="))
    out[at:at + 2] = [f"--{role.replace('_', '-')}-path", str(path)]
    return out


def _without(argv, flag):
    """`argv` without `flag` and its value: a command run without that argument."""
    out = list(argv)
    at = out.index(flag)
    del out[at:at + 2]
    return out


def _progress_without_refusal(work, job):
    """Job `job`'s progress file rewritten without its ``refused`` key, as a
    build before 2605b12 left it: refused for a number, without saying which."""
    path = work / "k" / f"{job}.progress.json"
    progress = json.loads(path.read_text())
    progress.pop("refused", None)
    path.write_text(json.dumps(progress))


class _Done:
    returncode, stdout, stderr = 0, "", ""


class _Crashed:
    """A build that ended with exit 1 before writing anything, for a reason of
    its own: not a refusal (T08 review R2)."""
    returncode, stdout = 1, ""
    stderr = "Traceback (most recent call last):\n  ...\nMemoryError\n"


#: Each check's broken variants: the job whose command is changed, how (run,
#: then change its output; change its arguments; or stand in for it), the
#: probe expected to fail, the words its failure says, and the probes after it
#: that skip for want of what it should have left.
BROKEN = {
    "K1: a stored file that is not the bytes served": (
        "sources-probe-k1", "after", lambda probe, work: _other_bytes(_store_file(work, "hpo")),
        "K1", "is not the bytes served", ("K2", "K3", "K4")),
    "K1: the acquisition's staging left behind": (
        "sources-probe-k1", "after",
        lambda probe, work: (work / "k" / "sources" / ".incoming" / "sources-probe-k1").mkdir(),
        "K1", "left its staging behind", ("K2", "K3", "K4")),
    "K2: an acquisition that says it kept the files and kept nothing": (
        "sources-probe-k2", "instead", lambda *args: _Done(),
        "K2", "not the download's and then the import folder's", ()),
    "K2: the user's file linked into the store": (
        "sources-probe-k2", "after", lambda probe, work: _swap_link(work, "hpo"),
        "K2", "linked into the store, not copied", ()),
    "K3: a build that read another MONDO file than the one chosen": (
        "build-probe-k3", "argv", lambda probe, work, argv: _another_mondo(work, argv),
        "K3", "names other ['mondo'] files than the store's", ("K4",)),
    "K3: a published workspace that does not verify": (
        "build-probe-k3", "after",
        lambda probe, work: _other_bytes(
            work / "k" / "workspaces" / probe.DATA_FLOW_WORKSPACE / "train_samples.json"),
        "K3", "does not verify", ("K4",)),
    "K4: a taken name rebuilt in place": (
        "build-probe-k4-taken", "around", _rebuilt_in_place,
        "K4", "the build of taken ended with exit 0", ()),
    "K4: a file not chosen built anyway": (
        "build-probe-k4-not-chosen", "argv",
        lambda probe, work, argv: _by_path(argv, "mondo", _store_file(work, "mondo")),
        "K4", "the build of not chosen ended with exit 0", ()),
    # T08 review R2-R3 (2026-11-30): an exit 1 is not the refusal by itself,
    # and the job's progress is what its page reads.
    "K3: a build run without the runner's progress file": (
        "build-probe-k3", "argv", lambda probe, work, argv: _without(argv, "--progress-file"),
        "K3", "the build's progress does not say it published", ("K4",)),
    "K4: a build that crashed with exit 1 instead of refusing the taken name": (
        "build-probe-k4-taken", "instead", lambda *args: _Crashed(),
        "K4", "the build of taken ended with exit 1, not with the refusal it is for", ()),
    "K4: a budget refusal whose progress does not say which field": (
        "build-probe-k4-budget", "after",
        lambda probe, work: _progress_without_refusal(work, "build-probe-k4-budget"),
        "K4", "names [] as the number fields its refusal is about, not ['num_train']", ()),
}


@pytest.mark.parametrize("case", list(BROKEN))
def test_each_data_flow_check_fails_against_a_broken_variant(data_flow, monkeypatch, case):
    """**Each check can fail** (INTERFACE_SPEC's working rules: a new guard
    fails against a deliberately broken variant). One command of the phase is
    changed, by its job id; the probe that checks what it should have left
    fails with its own words, and only the probes that need its result skip."""
    probe, work = data_flow
    job, how, change, failing, words, skipped = BROKEN[case]
    real = probe._data_flow_cli

    def cli(script, argv):
        if job not in argv:
            return real(script, argv)
        if how == "instead":
            return change(script, argv)
        if how == "around":
            return change(probe, real, work, script, argv)
        if how == "argv":
            return real(script, change(probe, work, argv))
        done = real(script, argv)
        change(probe, work)
        return done

    monkeypatch.setattr(probe, "_data_flow_cli", cli)
    ran = _run_data_flow(probe, work)

    assert ran[failing].status == "failed", (ran[failing].status, ran[failing].detail)
    assert words in ran[failing].detail, ran[failing].detail
    assert {k for k, p in ran.items() if p.status == "skipped"} == set(skipped)
    assert {k for k, p in ran.items() if p.status == "error"} == set()
