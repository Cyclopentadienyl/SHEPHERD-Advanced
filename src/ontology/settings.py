"""
Where the ontology roots and sources are configured, and what reads them.
=========================================================================
`PLAN_ONTOLOGY_PHASE2.md` §3.2 and §3.6. Two settings move out of code:

- **`ontology_roots`** — the directories the resolver searches. The parent
  plan's §3.1 put them in `configs/deployment.yaml`'s `paths:` block, beside
  `workspaces_root` and `cache_root`, rather than in a new configuration file.
- **`ontology_sources`** — the curated download URLs, which were a class
  constant at `loader.py:45`. A PURL that stops resolving was therefore a code
  change. *Since the Datasets round (2026-11-29) the place to change one is
  Datasets › Sources (below); the YAML is read only for compatibility.*

**Where a source URL comes from** (the Datasets round, T01; INTERFACE_SPEC
§2.1), role by role, and each role's layer is said (`url_layers`):

1. **Explicit.** A one-job URL (Datasets' "Another URL…", the
   ``acquire_sources.py ROLE=URL`` command) wins for that job; it never
   passes through here. An explicit `config_path` is an explicit input too:
   the YAML it names gives the roles it sets (layer ``"config_path"``), and
   the default YAML is not read.
2. **Settings.** The URLs saved and applied in Datasets › Sources:
   ``source_urls`` in the saved settings file
   (`src.config.deployment_settings.read_saved`; layer ``"settings"``). A
   file that cannot be read raises `OntologySettingsError` naming it: a
   saved value is never ignored because it cannot be read.
3. **Legacy YAML.** ``ontology.sources.<role>`` in `configs/deployment.yaml`,
   read only for a deployment that set it (layer ``"deployment.yaml"``).
   Nothing writes it.
4. **Built-in.** `DEFAULT_ONTOLOGY_SOURCES` (layer ``"built-in"``).

A URL saved in Settings was checked by `src.config.kg_sources.
check_source_url` (no user name, password, query or fragment) when it was
saved and again when the file is read; a YAML URL is checked here for its
scheme only (`kg_sources.check_url_scheme`), as before, so the CLI build's own
download reads the YAML as it did. The acquisition checks every URL it
snapshots, so a legacy YAML URL that carries credentials is refused for a job
(`source_acquisition.start`). **A refusal here quotes no credential** either:
Datasets › Sources shows it to every viewer (`data_locations.
source_settings_view`), so a URL is named without its user name, password,
query or fragment, a value that is not text by its type, and a file that is
not valid YAML by the parser's problem and place, never its quoted lines.
*Since review fix R12S-R1 (2026-12-01): what this reader takes from the YAML
(``ontology.sources``, ``ontology.allowed_hosts``, ``paths.ontology_roots``) is
held to the plain-data rule (`src.config.plain_data`), as the settings file is
since R12S-2, and a value it refuses (a lone surrogate, YAML's ``"\\ud800"``,
which made the Sources view's answer fail for every role) refuses the file,
named by its place.*

**Why there is a reader here at all.** `src/config/config_validator.py` is an
intentionally empty reserved module — its own docstring says so, and nothing on
any runtime path imports it. So there was nowhere obvious to put this, and the
choice is deliberate: one small reader with a stated contract. It does **not**
revive a global configuration manager, which `docs/CONFIG_AUTHORITY.md` removed
on purpose, and it does not fill in the reserved validator.

**The contract, because a relative path means nothing without a base.**

- The file is `configs/deployment.yaml` at the repository root, unless a caller
  names another.
- **Relative paths in it resolve against the repository root**, not the current
  working directory and not the config file's directory. `paths:` already reads
  `data/workspaces/`, which only means anything under that rule, and a build
  run from a subdirectory has to find the same files as one run from the root.
- A missing file, a missing section or a missing key is **absence, not an
  error**: this configures optional behaviour, and a deployment that has not
  set roots simply has none.
- A key that is *present and malformed* **raises**. Absent and wrong are
  different states and only one of them is a deployment as intended.

Module: src/ontology/settings.py

Dependencies: the standard library and PyYAML.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from src.config import deployment_settings, kg_sources, system_refusals
from src.config.plain_data import PLAIN_DEPTH, PLAIN_VALUES, plain_data_problem

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_ONTOLOGY_SOURCES",
    "LAYER_BUILT_IN",
    "LAYER_CONFIG_PATH",
    "LAYER_SETTINGS",
    "LAYER_YAML",
    "OntologySettings",
    "OntologySettingsError",
    "RELEASE_ADDRESSES",
    "REPO_ROOT",
    "built_in_address",
    "load_ontology_settings",
    "release_address",
    "release_template",
]

#: The repository root. Relative paths in the configuration resolve against it.
REPO_ROOT = Path(__file__).resolve().parents[2]

#: The committed deployment configuration.
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "deployment.yaml"

#: What `ONTOLOGY_URLS` and `ONTOLOGY_OWL_URLS` held at `loader.py:45` and
#: `:53`. Kept as the fallback for a deployment that configures nothing, so
#: moving the list into configuration does not make an unconfigured install
#: stop working — and kept **here**, where the reader is, rather than back in
#: the loader, so there is one table and not two. *Since the Datasets round
#: (2026-11-29): the two annotation roles too, the products the HPO annotation
#: documentation names (checked live that day: each PURL redirects through
#: github.com to release-assets.githubusercontent.com in three hops), and every
#: entry https, since a plaintext first hop lets an on-path party redirect it
#: anywhere public; the https form gives the same chain.*
DEFAULT_ONTOLOGY_SOURCES: Dict[str, Tuple[str, ...]] = {
    "hpo": (
        "https://purl.obolibrary.org/obo/hp.obo",
        "https://purl.obolibrary.org/obo/hp.owl",
    ),
    "mondo": (
        "https://purl.obolibrary.org/obo/mondo.obo",
        "https://purl.obolibrary.org/obo/mondo.owl",
    ),
    "phenotype_hpoa": (
        "https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa",
    ),
    "genes_to_phenotype": (
        "https://purl.obolibrary.org/obo/hp/hpoa/genes_to_phenotype.txt",
    ),
    "go": (
        "https://purl.obolibrary.org/obo/go.obo",
        "https://purl.obolibrary.org/obo/go.owl",
    ),
    "mp": (
        "https://purl.obolibrary.org/obo/mp.obo",
        "https://purl.obolibrary.org/obo/mp.owl",
    ),
}


def built_in_address(name: str) -> str:
    """Where `name`'s file can be had by hand, for a refusal's words: the first
    address `DEFAULT_ONTOLOGY_SOURCES` holds for it, or "" for a name it holds
    none for. **The one lookup** for both refusals that name such a place: the
    loader's own download (`OntologyLoader._download_ontology`: no source
    configured, or every configured source failed) and a build's missing source
    file (`src.kg.workspace_build._where_to_get`). BACKLOG 90 retired the
    loader's own list of pages; each refusal then kept its own copy of this
    lookup (review R12S-5, 2026-12-01), so it is stated once, beside the list."""
    urls = DEFAULT_ONTOLOGY_SOURCES.get(name, ())
    return urls[0] if urls else ""


#: **Where one release of a built-in source is** (KG K01, BACKLOG 123, 2026-12-20; the
#: K01-K03 design, revision 3, D1.6, §3.3): for each source role, each built-in latest
#: URL of `DEFAULT_ONTOLOGY_SOURCES` with the address of one release, ``{release}`` its
#: ``YYYY-MM-DD`` (`kg_sources.RELEASE_TEXT`, checked before it is put in). A configured
#: URL matches only by its exact text; one the table does not know names no release
#: address, and a release Get then needs the release's address given. **Upstream's
#: convention, not verified here**: a wrong template only refuses (a 404, or a file that
#: declares another release, compared before anything is kept), never keeps another
#: release. Data the owner reviews before it ships: each entry's line says when it was
#: last checked against a real release on a networked machine (design §7 R2).
RELEASE_ADDRESSES: dict[str, dict[str, str]] = {
    "hpo": {
        # Not yet checked against a real release (2026-12-20: no network here).
        "https://purl.obolibrary.org/obo/hp.obo": "https://purl.obolibrary.org/obo/hp/releases/{release}/hp.obo",
        # Not yet checked against a real release (2026-12-20: no network here).
        "https://purl.obolibrary.org/obo/hp.owl": "https://purl.obolibrary.org/obo/hp/releases/{release}/hp.owl",
    },
    "mondo": {
        # Not yet checked against a real release (2026-12-20: no network here).
        "https://purl.obolibrary.org/obo/mondo.obo":
            "https://purl.obolibrary.org/obo/mondo/releases/{release}/mondo.obo",
        # Not yet checked against a real release (2026-12-20: no network here).
        "https://purl.obolibrary.org/obo/mondo.owl":
            "https://purl.obolibrary.org/obo/mondo/releases/{release}/mondo.owl",
    },
    "phenotype_hpoa": {
        # Not yet checked against a real release (2026-12-20: no network here).
        "https://purl.obolibrary.org/obo/hp/hpoa/phenotype.hpoa":
            "https://purl.obolibrary.org/obo/hp/releases/{release}/phenotype.hpoa",
    },
    "genes_to_phenotype": {
        # Not yet checked against a real release (2026-12-20: no network here).
        "https://purl.obolibrary.org/obo/hp/hpoa/genes_to_phenotype.txt":
            "https://purl.obolibrary.org/obo/hp/releases/{release}/genes_to_phenotype.txt",
    },
}


def release_address(role: str, configured: str | None, release: str) -> str | None:
    """**The address of `release` of `role`'s file for the configured URL
    `configured`** (`RELEASE_ADDRESSES`, by its exact text; KG K01, 2026-12-20): the
    release Get's one address when none is given. None when the table names none for
    that URL (a mirror, a URL changed in Settings): the Get is then refused at its plan,
    never sent to the latest URL instead.

    Raises:
        ValueError: `release` is not ``YYYY-MM-DD``, checked before it names anything.
    """
    if not isinstance(release, str) or not kg_sources.RELEASE_TEXT.fullmatch(release):
        raise ValueError("a release is written YYYY-MM-DD")
    template = release_template(role, configured)
    return template.replace("{release}", release) if template else None


def release_template(role: str, configured: str | None) -> str | None:
    """**The release address template of `role`'s configured URL `configured`**, by its
    exact text (`RELEASE_ADDRESSES`), with ``{release}`` in it; None when the table names
    none. The one lookup `release_address` fills, and that Datasets › Sources reads from
    the settings as a new job takes them (`data_locations.SourceSetting.release_template`;
    K01 part 2, fix round 1, F3, 2026-12-21), never from the URL the page shows, which a
    refused URL's credentials are removed from."""
    return RELEASE_ADDRESSES.get(role, {}).get(configured or "")


#: Where a role's URLs came from (`OntologySettings.url_layers`; the module
#: docstring's layers).
LAYER_CONFIG_PATH = "config_path"
LAYER_SETTINGS = "settings"
LAYER_YAML = "deployment.yaml"
LAYER_BUILT_IN = "built-in"


class OntologySettingsError(ValueError):
    """The configuration is present and does not say what it appears to say."""


@dataclass(frozen=True)
class OntologySettings:
    """What the deployment says about ontologies.

    `sources` maps an ontology name to the URLs to try, **in the order given**
    — which is an order of *attempts*, not of preference between files already
    on disk. Nothing about §3.1's refusal to rank candidates is weakened by a
    list of places to fetch from when there are no candidates at all.

    `url_layers` maps each name in `sources` to the layer its URLs came from
    (`LAYER_CONFIG_PATH`, `LAYER_SETTINGS`, `LAYER_YAML`, `LAYER_BUILT_IN`);
    a settings object made with `sources` given and no layers says none.
    """

    roots: Tuple[Path, ...] = ()
    sources: Dict[str, Tuple[str, ...]] = None  # type: ignore[assignment]
    allowed_hosts: Tuple[str, ...] = ()
    config_path: Optional[Path] = None
    url_layers: Mapping[str, str] = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.sources is None:
            object.__setattr__(self, "sources", dict(DEFAULT_ONTOLOGY_SOURCES))
            if self.url_layers is None:
                object.__setattr__(self, "url_layers",
                                   {name: LAYER_BUILT_IN for name in DEFAULT_ONTOLOGY_SOURCES})
        if self.url_layers is None:
            object.__setattr__(self, "url_layers", {})

    def urls_for(self, ontology: str) -> Tuple[str, ...]:
        return tuple(self.sources.get(_source_key(ontology), ()))


def _source_key(name: Any) -> str:
    """One spelling per ontology, the resolver's.

    `ontology.sources.hp` used to be accepted, scheme-checked and then never
    read, because the loader asks for `hpo` — the configured mirror was
    ignored and the public PURL fetched instead, while everywhere else in this
    project `hp` and `hpo` are one ontology.
    """
    from src.ontology.resolver import canonical_ontology_name

    return canonical_ontology_name(name) or str(name).strip().lower()


def _resolve(value: Any, *, key: str) -> Path:
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path)


def _string_list(value: Any, *, key: str) -> Tuple[str, ...]:
    """A YAML list of strings, or a refusal naming the key.

    A bare string is **not** silently wrapped into a one-element list: that
    would make `allowed_hosts: mirror.example` and
    `allowed_hosts: [mirror.example]` mean the same thing, and then a typo that
    produced a string where a list was meant would configure something rather
    than being reported.
    """
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)):
        raise OntologySettingsError(
            f"{key} must be a list; got {type(value).__name__}. A single entry "
            "is a list of one."
        )
    out: List[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            # A nested list or mapping is named by its type: it can hold a
            # URL, and a refusal quotes no credential (module docstring).
            shown = (f"a {type(item).__name__}" if isinstance(item, (dict, list, tuple))
                     else repr(item))
            raise OntologySettingsError(f"{key} contains {shown}, which is not a name")
        out.append(item.strip())
    return tuple(out)


def _require_plain_data(path: Path, taken: Mapping[str, Any]) -> None:
    """**What this reader takes from the YAML is plain data**, or the file is
    refused (review fix R12S-R1, 2026-12-01): each value in `taken`, by its
    key, held to `src.config.plain_data`, the one rule for a value read from a
    file that an answer carries, as `deployment_settings.parse` holds the
    settings file (R12S-2). PyYAML reads a double-quoted ``"\\ud800"`` as a lone
    surrogate, which no answer can encode; a source URL holding one passed the
    scheme check, and the Sources view's answer (`data_locations.
    source_settings_view`) failed for every role. Refused like any malformed
    key: named by its place, never its value. **Only what this reader takes**:
    the file is shared (the launcher reads its ``defaults`` and ``platforms``),
    and a YAML date or a number as a key elsewhere is nothing this reader
    gives to any answer. **Walked within the bounds of a loader that shares
    parts** (`PLAIN_DEPTH`, `PLAIN_VALUES`; review fix R12S-R3-N1, 2026-12-01):
    YAML's anchors and aliases let a few lines hold more values than any walk
    can read (seven levels of ten aliases each are ten million), and this
    reader runs at every drawing of the Sources view, every job snapshot and
    every CLI build. Such a file is refused at the bound, at once, never walked
    value by value."""
    for key, value in taken.items():
        problem = plain_data_problem(value, key, depth=PLAIN_DEPTH, values=PLAIN_VALUES)
        if problem is not None:
            raise OntologySettingsError(f"{path} holds a value that is not plain data: {problem}")


def _require_allowed_scheme(url: str, *, key: str) -> None:
    """The scheme rule, asked of the one definition
    (`kg_sources.check_url_scheme`) so there is one answer in one set of
    words, which name the URL without its user name, password, query or
    fragment and never quote the URL parser's own words (module docstring).
    A bare ValueError from the URL parser used to escape as-is, naming no key
    and no file."""
    try:
        kg_sources.check_url_scheme(url)
    except ValueError as exc:
        raise OntologySettingsError(f"{key}: {exc}") from None


def _require_matchable_host(entry: str, *, key: str) -> str:
    """An allow-list entry that a request's host can actually equal.

    The policy compares the request's bare host name. An entry written as a URL,
    with a port or with a path can never equal one, so it silently allowed
    nothing — and the operator who added the in-house mirror got refusals with
    no explanation.
    """
    import ipaddress

    value = entry.strip().lower()
    try:
        ipaddress.ip_address(value.strip("[]"))
        return value.strip("[]")
    except ValueError:
        pass
    if any(mark in value for mark in ("://", "/", "@", ":")) or " " in value:
        # Named without what precedes an "@": a pasted mirror URL's user name
        # and password (module docstring).
        shown = f"…@{entry.rpartition('@')[2]}" if "@" in entry else entry
        raise OntologySettingsError(
            f"{key} lists {shown!r}, which a request's host can never equal — "
            "list the bare host name, e.g. ontology-mirror.hospital.internal, "
            "with no scheme, port or path"
        )
    return value


def _saved_sources() -> Dict[str, Tuple[str, ...]]:
    """The source URLs saved and applied in Datasets › Sources (layer 2),
    from this process's saved settings file, each already checked by
    `kg_sources.normalise_source_urls` when the file was read.

    Raises:
        OntologySettingsError: the file, or its place, cannot be read; naming
            it, with where it is corrected: a read the system refused by its
            class's next step for the administrator (BACKLOG 120), anything
            else in Settings. A saved value is never ignored because it cannot
            be read."""
    saved = deployment_settings.read_saved()
    if saved.problem is not None:
        step = (saved.next_step or "Fix it in Settings › Data locations.").rstrip(".")
        raise OntologySettingsError(
            f"{saved.problem}, so the source URLs saved in Datasets are not known. {step}")
    return dict(saved.applied.get(deployment_settings.KEY_SOURCE_URLS) or {})


def _layered(yaml_sources: Mapping[str, Tuple[str, ...]], *, explicit: bool
             ) -> Tuple[Dict[str, Tuple[str, ...]], Dict[str, str]]:
    """Each name's URLs and their layer (the module docstring's order): the
    built-in ones, then the legacy YAML's and the saved ones in their order,
    an explicit `config_path`'s YAML over the saved ones."""
    sources = dict(DEFAULT_ONTOLOGY_SOURCES)
    layers = {name: LAYER_BUILT_IN for name in sources}
    saved = _saved_sources()
    yaml_layer = LAYER_CONFIG_PATH if explicit else LAYER_YAML
    order = ((saved, LAYER_SETTINGS), (yaml_sources, yaml_layer))
    for given, layer in (order if explicit else reversed(order)):
        for name, urls in given.items():
            sources[name] = tuple(urls)
            layers[name] = layer
    return sources, layers


def load_ontology_settings(config_path: Any = None) -> OntologySettings:
    """Read the ontology settings, or return the defaults.

    Args:
        config_path: the deployment configuration. Defaults to
            `configs/deployment.yaml` at the repository root. Given, it is an
            explicit input: the roles its sources set win over the URLs saved
            in Datasets, and the default YAML is not read (module docstring).

    Raises:
        OntologySettingsError: the file is present and a key in it is
            malformed, or the system refused its read or the check that it is
            there (said at that stage by the class and the next step,
            `src.config.system_refusals`; N3, BACKLOG 122, and its fix round 1),
            or the saved settings file cannot be read.
    """
    explicit = config_path is not None
    path = Path(config_path) if explicit else DEFAULT_CONFIG_PATH

    try:
        present = path.exists()
    except OSError as exc:
        # The check that the file is there, refused by the system (N3 fix round 1, F3,
        # 2026-12-20: a folder the service's account cannot search, an I/O error; Python's
        # `Path.exists` raises every errno but a missing file's). It escaped as the system's
        # own error out of every caller, Datasets › Sources for both levels and a Get among
        # them. Said at its stage, by its class, the next step for the administrator; the
        # file and the exception in the service log, once, here. Never the defaults instead.
        said, step = system_refusals.refused_words(exc, system_refusals.CHECK)
        logger.warning("%s could not be checked (%s).", path, said, exc_info=exc)
        raise OntologySettingsError(
            f"{path} could not be checked ({said}). {step.rstrip('.')}") from None
    if not present:
        logger.debug("no deployment configuration at %s; using defaults", path)
        sources, layers = _layered({}, explicit=explicit)
        return OntologySettings(config_path=None, sources=sources, url_layers=layers)

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - PyYAML is a hard dependency
        raise OntologySettingsError(
            f"{path} exists and PyYAML is not installed, so what it configures "
            "cannot be read — which is not the same as its configuring nothing"
        ) from exc

    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        # A read the system refused (N3, BACKLOG 122; the probe of wt/s120, O1): its class
        # and the next step for the administrator, never the system's text, which every
        # role of Datasets › Sources showed to both access levels; the file and the
        # exception in the service log, once, here. Never the defaults instead.
        said, step = system_refusals.refused_words(exc, system_refusals.READ)
        logger.warning("%s is present and could not be read (%s).", path, said, exc_info=exc)
        raise OntologySettingsError(
            f"{path} is present and could not be read ({said}). {step.rstrip('.')}") from None
    except ValueError as exc:
        raise OntologySettingsError(
            f"{path} is present and could not be read ({type(exc).__name__}: {exc})"
        ) from exc
    except yaml.YAMLError as exc:
        # Said by the parser's problem and place, never its own text, which
        # quotes the lines around the place (module docstring). It used to
        # escape as-is, as no settings error at all.
        mark = getattr(exc, "problem_mark", None)
        place = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        problem = getattr(exc, "problem", None) or type(exc).__name__
        raise OntologySettingsError(
            f"{path} is present and is not valid YAML ({problem}{place})") from None

    if document is None:
        sources, layers = _layered({}, explicit=explicit)
        return OntologySettings(config_path=path, sources=sources, url_layers=layers)
    if not isinstance(document, dict):
        raise OntologySettingsError(f"{path} is not a YAML mapping")

    paths_block = document.get("paths") or {}
    if not isinstance(paths_block, dict):
        raise OntologySettingsError(f"{path}: `paths` is not a mapping")
    ontology_block = document.get("ontology") or {}
    if not isinstance(ontology_block, dict):
        raise OntologySettingsError(f"{path}: `ontology` is not a mapping")
    _require_plain_data(path, {"paths.ontology_roots": paths_block.get("ontology_roots"),
                               "ontology.sources": ontology_block.get("sources"),
                               "ontology.allowed_hosts": ontology_block.get("allowed_hosts")})

    roots = tuple(
        _resolve(item, key="paths.ontology_roots")
        for item in _string_list(paths_block.get("ontology_roots"),
                                 key="paths.ontology_roots")
    )

    yaml_sources: Dict[str, Tuple[str, ...]] = {}
    configured = ontology_block.get("sources")
    if configured is not None:
        if not isinstance(configured, dict):
            raise OntologySettingsError(
                f"{path}: `ontology.sources` must be a mapping of ontology name "
                "to a list of URLs"
            )
        for name, urls in configured.items():
            key = f"ontology.sources.{name}"
            entries = _string_list(urls, key=key)
            # **Acceptance 21 — refused when the list is read, naming the
            # entry.** Necessary and not sufficient: §3.5 enforces the same rule
            # at the request boundary because a redirect arrives after this has
            # already passed. Both, because a bad entry should be reported when
            # someone edits the file, not at the first build that needs it.
            for entry in entries:
                _require_allowed_scheme(entry, key=key)
            yaml_sources[_source_key(name)] = entries

    allowed_hosts = tuple(
        _require_matchable_host(entry, key="ontology.allowed_hosts")
        for entry in _string_list(
            ontology_block.get("allowed_hosts"), key="ontology.allowed_hosts"
        )
    )

    sources, layers = _layered(yaml_sources, explicit=explicit)
    return OntologySettings(
        roots=roots,
        sources=sources,
        allowed_hosts=allowed_hosts,
        config_path=path,
        url_layers=layers,
    )
