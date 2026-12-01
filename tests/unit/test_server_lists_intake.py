"""
The server's lists for the Test page (M5-2, UI-D): import sources, one version, one run.
=======================================================================================
`src/api/services/server_lists.py`: `list_intake_files`, `resolve_intake_file`,
`resolve_cohort_version`, `cohort_version_item` and `resolve_report`. What these
pin:

- **import sources from the server's intake directory only** (D7): its
  ``*.json`` files by name, with size and modification time and no content
  read; hidden files and other kinds are not offered; an entry that is not a
  file, or a link that leaves the directory, is listed with why and never
  offered; no intake directory, no list, and why;
- **listed by kind** (the Datasets round, INTERFACE_SPEC §2.4): case files
  (``*.json``) by default, so every existing caller is unchanged, and a source
  file by its role's suffixes; a name resolves only within its kind, and a
  kind that is not one lists nothing and says why;
- **a name resolves only when the listing offers it**: any other name, a path
  (relative or absolute, a ``..`` among them) or a link leaving the directory
  is refused, and the path returned is the listed entry, so the version
  manifest records the name the operator chose;
- **one cohort version by its label**, through the registry's label rule and
  its one reader; a label the rule refuses, an unknown one or no registry is
  refused; one version's item carries its runs and the states the given reader
  says;
- **one run's report by its run id**, found among the version's listed run
  directories: an unknown id or the store's own files beside the runs are
  refused.

Module: tests/unit/test_server_lists_intake.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.api.services import server_lists as sl
from src.config import server_settings as ss


def _intake(directory: Path) -> dict:
    return {ss.ENV_INTAKE_DIR: str(directory)}


@pytest.fixture
def intake(tmp_path):
    """An intake directory with two sources, files that are not offered, a
    directory named like a source and links in and out of it."""
    directory = tmp_path / "intake"
    directory.mkdir()
    (directory / "b-cases.json").write_text('{"format": "shepherd-cases/1", "cases": []}')
    (directory / "a-cases.JSON").write_text("{}")
    (directory / "notes.txt").write_text("not a source")
    (directory / ".partial.json").write_text("{}")
    (directory / "folder.json").mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    (directory / "leaves.json").symlink_to(outside)
    (directory / "stays.json").symlink_to(directory / "b-cases.json")
    return directory


class TestIntakeListing:

    def test_no_intake_directory_no_list_and_why(self):
        listing = sl.list_intake_files(environ={})
        assert listing.items == () and "No import folder is set" in listing.problem
        assert listing.problem.endswith("Ref: SHEPHERD_INTAKE_DIR")

    def test_a_refused_setting_lists_nothing(self, tmp_path):
        listing = sl.list_intake_files(environ={ss.ENV_INTAKE_DIR: "relative/intake"})
        assert listing.items == () and "not an absolute path" in listing.problem
        listing = sl.list_intake_files(environ=_intake(tmp_path / "missing"))
        assert listing.items == () and "does not exist" in listing.problem

    def test_the_json_files_by_name_with_size_and_time(self, intake):
        items = {i.name: i for i in sl.list_intake_files(environ=_intake(intake)).items}
        assert sorted(items) == ["a-cases.JSON", "b-cases.json", "folder.json", "leaves.json",
                                 "stays.json"]
        offered = items["b-cases.json"]
        assert offered.problem is None
        assert offered.size_bytes == (intake / "b-cases.json").stat().st_size
        assert offered.modified_at.endswith("Z") and "T" in offered.modified_at
        assert items["a-cases.JSON"].problem is None
        assert items["stays.json"].problem is None, "a link inside the directory is offered"

    def test_an_entry_that_is_no_file_or_leaves_the_directory_is_never_offered(self, intake):
        items = {i.name: i for i in sl.list_intake_files(environ=_intake(intake)).items}
        leaves = items["leaves.json"]
        assert "outside the intake directory" in leaves.problem and leaves.size_bytes is None
        assert "is not a file" in items["folder.json"].problem

    def test_listing_reads_no_file(self, intake):
        from tests.fixtures.opens import count_opens

        with count_opens() as opens:
            sl.list_intake_files(environ=_intake(intake))
        assert opens.opens(intake / "b-cases.json") == 0

    @pytest.mark.parametrize("kind,raw", [("cases", b"odd\xff.json"), ("mondo", b"mondo\xff.obo")])
    def test_a_name_that_is_not_text_is_listed_escaped_and_never_offered(self, intake, kind, raw):
        """Review fix DS-R1: a name with a byte that is not UTF-8 is listed by
        the file system as a lone surrogate, which no answer can encode; one
        such file made the whole Sources view's answer (and Evaluation data's)
        fail. It is listed with backslash escapes and why, never offered, and
        no request can name it; every other file is listed as before."""
        routes = pytest.importorskip("gradio.routes")
        with open(os.fsencode(str(intake)) + b"/" + raw, "wb") as handle:
            handle.write(b"{}")
        listing = sl.list_intake_files(environ=_intake(intake), kind=kind)
        routes.ORJSONResponse({"data": [listing.as_dict("files")]})
        [odd] = [i for i in listing.items if "\\xff" in i.name]
        assert odd.name == raw.decode("utf-8", "backslashreplace")
        assert odd.problem.startswith(f"{odd.name} is not offered: its name is not valid text")
        assert odd.size_bytes is None
        if kind == "cases":
            assert {i.name for i in listing.items if not i.problem} == {
                "a-cases.JSON", "b-cases.json", "stays.json"}
        with pytest.raises(sl.ServerListRefused, match="not valid text"):
            sl.resolve_intake_file(os.fsdecode(raw), environ=_intake(intake), kind=kind)


class TestResolveIntakeFile:

    def test_a_listed_name_resolves_to_its_listed_entry(self, intake):
        path = sl.resolve_intake_file("b-cases.json", environ=_intake(intake))
        assert path == intake.resolve() / "b-cases.json"
        linked = sl.resolve_intake_file("stays.json", environ=_intake(intake))
        assert linked.name == "stays.json", "the manifest records the name the operator chose"

    @pytest.mark.parametrize("name", ["missing.json", "notes.txt", ".partial.json",
                                      "../outside.json", "sub/b-cases.json", None, 3])
    def test_any_other_name_or_a_path_is_refused(self, intake, name):
        with pytest.raises(sl.ServerListRefused, match="is not an import source the server"):
            sl.resolve_intake_file(name, environ=_intake(intake))

    def test_an_absolute_path_is_refused_even_inside_the_directory(self, intake):
        with pytest.raises(sl.ServerListRefused):
            sl.resolve_intake_file(str(intake / "b-cases.json"), environ=_intake(intake))

    def test_a_link_that_leaves_the_directory_or_a_folder_is_refused(self, intake):
        with pytest.raises(sl.ServerListRefused, match="outside the intake directory"):
            sl.resolve_intake_file("leaves.json", environ=_intake(intake))
        with pytest.raises(sl.ServerListRefused, match="is not a file"):
            sl.resolve_intake_file("folder.json", environ=_intake(intake))

    def test_no_intake_directory_refuses(self):
        with pytest.raises(sl.ServerListRefused, match="No import folder is set"):
            sl.resolve_intake_file("b-cases.json", environ={})


class TestIntakeByKind:

    @pytest.fixture
    def mixed(self, intake):
        for name in ("hp.obo", "mondo.OWL", "phenotype.hpoa", "genes_to_phenotype.txt",
                     "genes.tsv", ".hidden.obo", "archive.obo.gz"):
            (intake / name).write_text("x")
        return intake

    @pytest.mark.parametrize("kind,names", [
        ("cases", ["a-cases.JSON", "b-cases.json", "folder.json", "leaves.json", "stays.json"]),
        ("hpo", ["hp.obo", "mondo.OWL"]),
        ("mondo", ["hp.obo", "mondo.OWL"]),
        ("phenotype_hpoa", ["phenotype.hpoa"]),
        ("genes_to_phenotype", ["genes.tsv", "genes_to_phenotype.txt", "notes.txt"]),
    ])
    def test_each_kind_lists_its_suffixes_only(self, mixed, kind, names):
        listing = sl.list_intake_files(environ=_intake(mixed), kind=kind)
        assert listing.problem is None
        assert [item.name for item in listing.items] == names

    def test_the_default_kind_is_case_files(self, mixed):
        assert sl.list_intake_files(environ=_intake(mixed)) == \
            sl.list_intake_files(environ=_intake(mixed), kind="cases")

    def test_a_name_resolves_only_within_its_kind(self, mixed):
        assert sl.resolve_intake_file("hp.obo", environ=_intake(mixed), kind="hpo") == \
            mixed.resolve() / "hp.obo"
        with pytest.raises(sl.ServerListRefused, match="is not an import source the server"):
            sl.resolve_intake_file("hp.obo", environ=_intake(mixed), kind="phenotype_hpoa")
        with pytest.raises(sl.ServerListRefused, match="is not an import source the server"):
            sl.resolve_intake_file("hp.obo", environ=_intake(mixed))

    def test_a_kind_that_is_not_one(self, mixed):
        listing = sl.list_intake_files(environ=_intake(mixed), kind="go")
        assert listing.items == () and "not a kind of import file" in listing.problem
        with pytest.raises(sl.ServerListRefused, match="not a kind of import file"):
            sl.resolve_intake_file("hp.obo", environ=_intake(mixed), kind="go")


# ---------------------------------------------------------------------------
# One version, one run
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def registered(tmp_path_factory):
    from tests.fixtures.registered_cohort import build_registered_cohort

    return build_registered_cohort(tmp_path_factory.mktemp("one-version") / "c")


@pytest.fixture
def store(registered, tmp_path):
    """A copy of the registry with one run directory holding a report, an
    interrupted one, and the store's usage history beside them."""
    from tests.fixtures.registered_cohort import copy_registered_cohort

    cohort = copy_registered_cohort(registered, tmp_path / "root")
    reports = cohort.version.directory / "reports"
    sha12 = cohort.checkpoint_sha256[:12]
    kept = reports / f"20261020T101500Z-{sha12}-0000000a"
    kept.mkdir(parents=True)
    (kept / "report.json").write_text("{}")
    (reports / f"20261020T111500Z-{sha12}-0000000b").mkdir()
    (reports / "usage.jsonl").write_text("")
    return cohort, {ss.ENV_REGISTRY: str(cohort.registry)}


class TestOneVersion:

    def test_a_label_resolves_through_the_registrys_reader(self, store):
        cohort, environ = store
        version = sl.resolve_cohort_version("demo-test-1", environ=environ)
        assert version.identity.sha256 == cohort.version.identity.sha256

    @pytest.mark.parametrize("label", ["../demo-test-1", "missing-label", "", None, "a/b"])
    def test_another_label_is_refused(self, store, label):
        _cohort, environ = store
        with pytest.raises(sl.ServerListRefused):
            sl.resolve_cohort_version(label, environ=environ)

    def test_no_registry_refuses(self):
        with pytest.raises(sl.ServerListRefused, match="No results registry is set"):
            sl.resolve_cohort_version("demo-test-1", environ={})

    def test_one_versions_item_carries_its_runs_and_the_readers_states(self, store):
        cohort, environ = store
        asked = []

        def reader(run_directory):
            asked.append(Path(run_directory).name)
            return {"kept": "kept"}

        item = sl.cohort_version_item("demo-test-1", environ=environ, report_state=reader)
        assert item.label == "demo-test-1" and item.manifest_sha256 == cohort.version.identity.sha256
        runs = {r.run_id: r for r in item.reports}
        assert set(asked) == {name for name, r in runs.items() if r.problem is None}
        assert (cohort.version.directory / "reports" / "usage.jsonl").is_file()
        assert "usage.jsonl" not in runs, "the store's own file is not a run, so it is not listed"

    def test_a_listed_runs_report_path(self, store):
        cohort, environ = store
        sha12 = cohort.checkpoint_sha256[:12]
        run = f"20261020T101500Z-{sha12}-0000000a"
        path = sl.resolve_report("demo-test-1", run, environ=environ)
        assert path == cohort.version.directory / "reports" / run / "report.json"
        interrupted = f"20261020T111500Z-{sha12}-0000000b"
        assert sl.resolve_report("demo-test-1", interrupted, environ=environ).name == "report.json"

    @pytest.mark.parametrize("run", ["usage.jsonl", "20261020T999999Z-000000000000-00000000",
                                     "../reports", None])
    def test_another_run_is_refused(self, store, run):
        _cohort, environ = store
        with pytest.raises(sl.ServerListRefused):
            sl.resolve_report("demo-test-1", run, environ=environ)

    def test_a_run_directory_that_leaves_the_store_is_refused(self, store, tmp_path):
        cohort, environ = store
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        sha12 = cohort.checkpoint_sha256[:12]
        run = f"20261020T121500Z-{sha12}-0000000c"
        os.symlink(elsewhere, cohort.version.directory / "reports" / run)
        with pytest.raises(sl.ServerListRefused):
            sl.resolve_report("demo-test-1", run, environ=environ)
