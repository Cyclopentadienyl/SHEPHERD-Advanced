"""
Data locations: save, apply and repair the saved deployment settings
=====================================================================
UI-06 (the owner's decision of 2026-11-16). The service-side entry points the
Settings page, an HTTP route and the backend's startup call, over the file's
locked writes (`src/utils/settings_store.py`) and the job runner's slots:

- `save_and_apply`: save the chosen values (each checked by the rule its
  setting is read by), then try to apply **those keys only** at once, so
  another row's pending change stays pending (the Datasets round, C9);
- `apply_saved`: make the saved values the ones in use, **key by key, each
  only while nothing could be using its old value** (`settings_store.
  APPLY_GATES`): the runner's GPU slot and data slot, read under the
  runner's lock (`TrainingManager.run_with_slots`, as Restart Backend's
  `close_if_idle` checks them, so a start cannot slip in), for the registry a
  version being imported into it (`registry_imports.import_reason`, since
  2026-12-01; the registry's only since 2026-12-02, when the browser receiver
  that answered it for both folders was retired), and the holders of
  a GPU lock the old values name (a command started by hand, this service's
  CUDA inference; `settings_store.apply_saved`). A key that waits stays
  pending, with its own reason, and applies when Apply is pressed again or at
  the next start;
- `replace_unreadable`: rename a saved file whose content cannot be read,
  keeping it, so Settings can save again;
- `view`: the one view of the data locations (`src.utils.deployment_view`)
  as this service reads it, each pending reason from the same check
  `apply_saved` makes (the runner's slots, then the old values' GPU locks),
  so Settings and the route say the reason Apply would give;
- `save_source_urls` and `source_settings_view`: the source URLs of
  Datasets › Sources (the Datasets round, §2.1): saved role by role through
  the one writer and applied at once (a URL waits for nothing: the next job
  snapshots it), and each role's URLs in effect with the layer they come
  from (`src.ontology.settings.load_ontology_settings`), and those the next
  Get will not fetch, judged by the download's own destination rule with no
  lookup (`judge_source_urls`, BACKLOG 83).

The service reads its settings at each use (`src.config.server_settings`), so
an applied change needs no restart; a restart reads the file again, since
nothing writes a resolved value into the environment. Every caller of a
write is an operator control: it applies D8's check (`check_operator_access`)
before it calls one.

Module: src/api/services/data_locations.py
"""
from __future__ import annotations

from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
)

from src.api.services.training_manager import training_manager
from src.config import deployment_settings, kg_sources
from src.config.deployment_settings import KEY_SOURCE_URLS
from src.utils import deployment_view, settings_store
from src.utils.settings_store import ApplyOutcome, RepairOutcome, SaveOutcome

__all__ = ["SaveAndApply", "SourceSetting", "apply_saved", "judge_source_urls",
           "replace_unreadable", "save_and_apply", "save_source_urls", "source_settings_view",
           "view"]


class SaveAndApply(NamedTuple):
    """What a save from Settings did: the save, and the apply tried after it
    (None when nothing was saved)."""

    save: SaveOutcome
    apply: Optional[ApplyOutcome]


#: The gate an import writing into the results registry sets
#: (`settings_store.APPLY_GATES`, the registry's only), answered here
#: (`registry_imports`); every other resource is the runner's.
_IMPORTS = "imports"


def _with_imports(busy: Callable[[str], Optional[str]],
                  environ: Optional[Mapping[str, str]]) -> Callable[[str], Optional[str]]:
    """`busy` (the runner's answer, which refuses a resource it has not) with
    ``"imports"`` answered by `registry_imports.import_reason`: a version being
    imported into the registry in effect now (`registry_imports.importing`).
    It holds off the registry's Apply only, the one key whose gates name it
    (2026-12-02: it was the browser receiver's ``"uploads"``, which answered
    for the source files folder and the registry alike, until the owner's rule
    of 2026-12-01 retired that receiver)."""
    from src.api.services import registry_imports
    from src.config import server_settings

    def answer(resource: str) -> Optional[str]:
        if resource != _IMPORTS:
            return busy(resource)
        registry = server_settings.cohort_registry(environ)
        return registry_imports.import_reason(registry.value) if registry.available else None

    return answer


def apply_saved(environ: Optional[Mapping[str, str]] = None, *,
                keys: Optional[Iterable[str]] = None) -> ApplyOutcome:
    """Apply the saved values of `keys` (every pending key when None: the
    startup apply and the Apply button), each when nothing could be using its
    old value (module docstring); the others stay pending, each saying why."""
    # Always under the runner's lock: its slots are read there for each key's
    # gates, and the file is read again under its own lock by the apply, so a
    # save made meanwhile is never applied past this check.
    return training_manager.run_with_slots(
        lambda busy: settings_store.apply_saved(environ, keys=keys,
                                                busy=_with_imports(busy, environ)))


def view(environ: Optional[Mapping[str, str]] = None) -> deployment_view.DeploymentView:
    """The data locations as this service reads them, with why each pending
    change waits from the check `apply_saved` makes: this runner's slots
    (`busy_reason`, its words, by resource) and an import writing into the
    registry (`_with_imports`), then the GPU locks (module docstring)."""
    return deployment_view.deployment_view(
        environ, busy=_with_imports(training_manager.busy_reason, environ))


def save_and_apply(values: Mapping[str, Any],
                   environ: Optional[Mapping[str, str]] = None) -> SaveAndApply:
    """Save `values` (key of the saved file → value; None or empty clears it),
    then try to apply those keys at once (`apply_saved`), and no other."""
    saved = settings_store.save(values, environ)
    return SaveAndApply(saved, apply_saved(environ, keys=tuple(values)) if saved.saved else None)


def replace_unreadable(environ: Optional[Mapping[str, str]] = None) -> RepairOutcome:
    """Rename an unreadable saved settings file out of the way, keeping it
    (`settings_store.replace_unreadable`)."""
    return settings_store.replace_unreadable(environ)


# ---------------------------------------------------------------------------
# The source URLs (Datasets › Sources › Change source…)
# ---------------------------------------------------------------------------
def save_source_urls(role: str, urls: Sequence[str],
                     environ: Optional[Mapping[str, str]] = None) -> SaveAndApply:
    """Save `urls` as the source URLs of `role` (one of
    `kg_sources.SOURCE_ROLES`, tried in the order given), then apply them at
    once: a URL waits for nothing, since a job snapshots its URLs when it
    starts. An empty list removes the role's saved URLs, so the next layer
    gives them (`source_settings_view`). The other roles keep theirs (the
    save is role by role, under the file's lock). Each URL is checked by
    `kg_sources.check_source_url`; one refused refuses the save."""
    if role not in kg_sources.SOURCE_ROLES:
        refusal = f"{role!r} is not a source role ({', '.join(kg_sources.SOURCE_ROLES)})"
        return SaveAndApply(SaveOutcome(False, f"Nothing was saved: {refusal}.",
                                        {KEY_SOURCE_URLS: refusal}), None)
    return save_and_apply({KEY_SOURCE_URLS: {role: list(urls)}}, environ)


class SourceSetting(NamedTuple):
    """One role's source URLs as a new job would take them now.

    `urls`: the URLs in effect, in order (a refused one without its user
    name, password, query or fragment). `layer`: where they come from
    (`OntologySettings.url_layers`: ``"settings"``, ``"deployment.yaml"``,
    ``"built-in"``; None when they cannot be read). `saved`: the URLs saved in
    Datasets when they are not in effect yet (`pending`), else None.
    `problem`: why a job could not use them (the settings cannot be read, or a
    URL is refused by `kg_sources.check_source_url`: a legacy
    ``configs/deployment.yaml`` entry with credentials, say), else None.
    `unfetched`: the URLs the download's destination policy will refuse, as far
    as it judges them without a lookup (`judge_source_urls`: a loopback,
    private or link-local address the allowed hosts do not admit); `by_name`:
    the URLs naming a host, which it judges when they are fetched (BACKLOG
    83). **A release Get's address** (K01 part 2, fix round 1, F2 and F3,
    2026-12-21): `release_template`, the release address template of the first
    URL in effect as the settings hold it (`ontology.settings.release_template`,
    by its exact text: a refused URL, which `urls` shows without its
    credentials, names none, as the service's plan finds), None when it names
    none; `allowed_hosts`, the hosts the server's configuration lets a Get's
    child fetch from (`ontology.allowed_hosts`, as `source_acquisition` gives
    them), by which the page judges an address the way a Get will; `readable`,
    False when the settings cannot be read at all, which refuses every Get of
    a configured source, a release or an address given alike."""

    role: str
    urls: Tuple[str, ...]
    layer: Optional[str]
    saved: Optional[Tuple[str, ...]]
    pending: bool
    problem: Optional[str]
    unfetched: Tuple[str, ...] = ()
    by_name: Tuple[str, ...] = ()
    release_template: str | None = None
    allowed_hosts: tuple[str, ...] = ()
    readable: bool = True


def judge_source_urls(urls: Sequence[str], allowed_hosts: Sequence[str]
                      ) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """**Which of `urls` the next Get will not fetch, judged as it fetches but
    with no lookup** (BACKLOG 83, the owner's decision of 2026-12-01: no GUI
    control admits a private or loopback host, which only the server's own
    configuration does, `ontology.allowed_hosts`; and Save warns of an address
    that will be refused). Each URL goes through the download's own rule
    (`download.judge_destination`, `check_destination` stopped at the lookup)
    with the policy a Get gives its child, the configured allowed hosts
    (`source_acquisition.start`): ``(refused, by_name)``, the URLs it refuses
    now and those naming a host, which it judges when it fetches them. Nothing
    is sent to the network."""
    from src.ontology.download import (
        DestinationPolicy,
        OntologyDestinationRefused,
        judge_destination,
    )

    policy = DestinationPolicy(allowed_hosts=tuple(allowed_hosts))
    refused: List[str] = []
    by_name: List[str] = []
    for url in urls:
        try:
            if not judge_destination(url, policy):
                by_name.append(url)
        except OntologyDestinationRefused:
            refused.append(url)
    return tuple(refused), tuple(by_name)


def source_settings_view() -> Dict[str, SourceSetting]:
    """**Each source role's URLs in effect**, by `kg_sources.SOURCE_ROLES`, as
    the next job would snapshot them (`load_ontology_settings`: a URL saved
    here, else the legacy YAML's, else the built-in one), with the layer they
    come from, a saved change not applied yet, and why a job could not use
    them. A URL is never shown with credentials: one that carries any is
    shown without them, and its role's problem says it is refused; a
    settings error, said in every role's problem, quotes none either
    (`src.ontology.settings`' refusals). Read from this process's saved file,
    as `load_ontology_settings` reads it, **once for the whole view**
    (`deployment_settings.one_reading`; BACKLOG 120, fix round 1, F3): a read
    the system refused and the next one that worked never give the saved part
    from one and the URLs from the other."""
    with deployment_settings.one_reading():
        return _source_settings_view()


def _source_settings_view() -> dict[str, SourceSetting]:
    """`source_settings_view` from the one reading it holds."""
    from src.ontology.settings import (
        OntologySettingsError,
        load_ontology_settings,
        release_template,
    )
    from src.utils.pyg_native_check import strip_credentials

    saved_file = deployment_settings.read_saved()
    saved = ({} if saved_file.problem is not None
             else saved_file.saved.get(KEY_SOURCE_URLS) or {})
    applied = ({} if saved_file.problem is not None
               else saved_file.applied.get(KEY_SOURCE_URLS) or {})
    try:
        settings = load_ontology_settings()
    except OntologySettingsError as exc:
        return {role: SourceSetting(role, (), None, saved.get(role),
                                    saved.get(role) != applied.get(role), str(exc), readable=False)
                for role in kg_sources.SOURCE_ROLES}
    out: Dict[str, SourceSetting] = {}
    for role in kg_sources.SOURCE_ROLES:
        urls = tuple(settings.urls_for(role))
        # The service's own reading of a release Get's address (`source_acquisition._release_item`):
        # the table on the first URL as the settings hold it, credentials and all.
        template = release_template(role, urls[0]) if urls else None
        problem = None
        for url in urls:
            try:
                kg_sources.check_source_url(url)
            except ValueError as exc:
                problem = f"The source URL for {role} is refused: {exc}"
                break
        if problem is not None:
            urls = tuple(strip_credentials(url) for url in urls)
        elif not urls:
            problem = f"No source URL is configured for {role}"
        # What the next Get will not fetch, by its own destination rule (BACKLOG 83).
        unfetched, by_name = (((), ()) if problem is not None
                              else judge_source_urls(urls, settings.allowed_hosts))
        pending = saved.get(role) != applied.get(role)
        out[role] = SourceSetting(role, urls, settings.url_layers.get(role),
                                  saved.get(role) if pending else None, pending, problem,
                                  unfetched, by_name, template, tuple(settings.allowed_hosts))
    return out
