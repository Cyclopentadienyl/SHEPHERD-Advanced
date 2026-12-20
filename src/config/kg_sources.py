"""
The knowledge graph's source roles and the rule for a source URL
=================================================================
The Datasets round (T01, `docs/working/datasets-pipeline/INTERFACE_SPEC.md`
§2.1). A build reads four source files, one per **role**; Datasets gets each
from a URL or a file in the import folder (and, until the owner's rule of
2026-12-01 retired it on 2026-12-02, a file sent from the browser). This
module is the one definition of those roles and of what a source URL may be,
at the lowest layer, so the settings, the ontology readers and the graph code
import one answer:

- `SOURCE_ROLES`: the four roles a build consumes (`src.kg.provenance`
  re-exports it), the two ontologies (`ONTOLOGY_ROLES`) then the two
  annotation files (`ANNOTATION_ROLES`); and `ROLE_NAMES`, how the Datasets
  page and its services name each one (INTERFACE_SPEC §4.4);
- `ALLOWED_SCHEMES`: http and https (the download's request-time check and the
  configuration's read-time check name these);
- `check_url_scheme`: the part of the rule below that a legacy
  ``configs/deployment.yaml`` URL meets too (it can be read, and it is http
  or https), by which `src.ontology.settings` reads that file;
- `check_fetchable`: what any address this server sends a request to is,
  a redirect hop included (`src.ontology.download.check_destination` adds
  its host policy to it);
- `check_source_url`: one URL, by the rule below;
- `normalise_source_urls`: the ``source_urls`` setting
  (``{role: [url, ...]}``) as the saved settings file holds it, each URL
  checked;
- `RELEASE_RULE` (``release-of/1``), `release_of` and `release_now`: **which
  release a source file belongs to** (KG K01, BACKLOG 123, 2026-12-20; the
  K01-K03 design, revision 3, D1.5, D1.12), the one definition a receipt, the
  build record, the release Get and the GUI's words read (below).

**A source URL carries no credentials.** It is http or https with a host, at
most `MAX_URL_CHARS` characters, and carries no user name, no password, no
query and no fragment. The check runs wherever a URL enters this round's
paths (the Settings save, a one-off URL, ``acquire_sources.py ROLE=URL`` and
the acquisition's snapshot of every layer), so no argument list, job record,
progress file or child log can hold a credential, and nothing has to be
stripped after the fact. A refusal names the URL without the parts it refuses:
the scheme, host, port and path (`strip_credentials`, the one rule, which
`src.utils.pyg_native_check` re-exports for the install records). It never
carries the URL parser's own words, which quote what they cannot read, a user
name and password included (a full-width colon or slash in the host, as an
input method types it, is one such case).

Standard library only: the launcher reads the settings file, which this
module checks, before anything starts.

Module: src/config/kg_sources.py
"""
from __future__ import annotations

import re
import urllib.parse
from typing import Any, Dict, Iterable, Mapping, Tuple

#: The roles loaded as ontologies, in the order a build loads them.
ONTOLOGY_ROLES: Tuple[str, ...] = ("mondo", "hpo")
#: The roles read as annotation files, in the order a build parses them (the
#: parser's, `src.data_sources.hpo_annotations`).
ANNOTATION_ROLES: Tuple[str, ...] = ("phenotype_hpoa", "genes_to_phenotype")
#: The roles a build consumes, in the order a build and its record name them.
SOURCE_ROLES: Tuple[str, ...] = ONTOLOGY_ROLES + ANNOTATION_ROLES
#: **Each role by its name on the Datasets page** (INTERFACE_SPEC §4.4: front-loaded and
#: plain; the file name is secondary), which the build form's service words use too
#: (`src.api.services.workspace_builds`, `src.webui.components.renderers.SOURCE_ROLE_NAMES`).
ROLE_NAMES: Mapping[str, str] = dict(zip(SOURCE_ROLES, (
    "MONDO", "HPO", "Disease annotations", "Gene annotations")))
#: The schemes a source URL may have.
ALLOWED_SCHEMES: Tuple[str, ...] = ("http", "https")
#: How many URLs one role may list (tried in order), and how long one may be.
MAX_URLS_PER_ROLE = 4
MAX_URL_CHARS = 2048

__all__ = [
    "ALLOWED_SCHEMES",
    "ANNOTATION_ROLES",
    "MAX_URLS_PER_ROLE",
    "MAX_URL_CHARS",
    "ONTOLOGY_ROLES",
    "RELEASE_BASES",
    "RELEASE_RULE",
    "RELEASE_TEXT",
    "ROLE_NAMES",
    "SOURCE_ROLES",
    "check_fetchable",
    "check_source_url",
    "check_url_scheme",
    "hpo_version_line",
    "normalise_source_urls",
    "release_now",
    "release_of",
    "release_segment",
    "strip_credentials",
    "version_line",
]

#: **The release rule** (KG K01, BACKLOG 123, 2026-12-20; the K01-K03 design, revision
#: 3, D1.5): the name and version a receipt records beside the release it derived
#: (``release_rule``), so a later rule never reinterprets an older record. Under
#: ``release-of/1``: HPO and MONDO belong to the date of a ``releases/YYYY-MM-DD``
#: segment of their ``data-version``; phenotype.hpoa to the date of that segment of its
#: ``#hpo-version:`` line (the HPO release it was made with; its ``#version:`` stays its
#: declared version); the gene file declares nothing. A declaration present without
#: that segment (``v2026-09-01``, a bare date, a ``#version:`` with no
#: ``#hpo-version:``) is not read as a release, never guessed.
RELEASE_RULE = "release-of/1"
#: **How a release is known** (a receipt's ``release_basis``): ``declared`` (the rule
#: read it in the file), ``requested`` (the file declares nothing at all and a release
#: Get asked for it), ``unreadable`` (the file declares a version the rule cannot read as
#: a release; no release), ``none`` (nothing declared and nothing asked; no release).
RELEASE_BASES: tuple[str, ...] = ("declared", "requested", "unreadable", "none")
#: A release as text: ``YYYY-MM-DD``, checked before it names anything (an address
#: included: the release Get's templating, D1.6).
RELEASE_TEXT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
#: The release segment of a declaration: ``releases/YYYY-MM-DD`` as a whole path part.
_RELEASE_SEGMENT = re.compile(r"(?:^|/)releases/([0-9]{4}-[0-9]{2}-[0-9]{2})(?=/|$)")
#: The comment key of phenotype.hpoa's HPO release, compared in lower case.
_HPO_VERSION_KEY = "#hpo-version:"
#: The comment keys of phenotype.hpoa's own version, in the order the annotation parser
#: takes them (``#version:``, else ``#date:``), compared in lower case.
_VERSION_KEYS = ("#version:", "#date:")
#: How many head lines `hpo_version_line` reads at most (the annotation parser's own).
_HEAD_LINES = 64


def strip_credentials(url: str) -> str:
    """`url` with no user information (user name or password), query or
    fragment: what is left names the place, not who fetched from it or with
    which token. **The one rule** for naming a URL without them: a refusal
    here (`_named`), a download's words and log lines
    (`src.ontology.download`, `src.ontology.loader`, `src.kg.acquire`) and
    the install records (`src.utils.pyg_native_check`, which re-exports it).
    *A22 audit (2026-11-30): this layer kept its own copy, held to
    pyg_native_check's by a test.*

    Raises:
        ValueError: an address the URL parser cannot take apart.
    """
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    try:
        port = parts.port
    except ValueError:
        port = None
    netloc = host + (f":{port}" if port else "")
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def _named(url: str) -> str:
    """`url` as a refusal may name it (`strip_credentials`), or what it is
    when it cannot be taken apart."""
    try:
        return strip_credentials(url)
    except ValueError:
        return "an address that cannot be read"


def check_url_scheme(url: str) -> urllib.parse.SplitResult:
    """`url` split, when it can be read (its host and its port too) and its
    scheme is one of `ALLOWED_SCHEMES`: the part of the rule every source URL
    meets, a legacy ``configs/deployment.yaml`` one included
    (`src.ontology.settings` reads that file by this and no more, so the CLI
    build's own download reads the YAML as it did); `check_source_url` adds
    the rest.

    Raises:
        ValueError: naming the URL without its user name, password, query or
            fragment (`_named`) and saying why, never in the URL parser's own
            words, which quote what they cannot read, a user name and
            password included.
    """
    try:
        parts = urllib.parse.urlsplit(url)
        parts.hostname
    except ValueError:
        raise ValueError("an address whose host cannot be read is not a well-formed URL. Check "
                         "the brackets around an IPv6 host, and that each colon, slash and dot "
                         "in it is a plain one") from None
    try:
        parts.port
    except ValueError:
        raise ValueError(f"{_named(url)} is not a well-formed URL: its port is not a number from "
                         "0 to 65535") from None
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        raise ValueError(f"{_named(url)} has the scheme {scheme or '(none)'!r}; a source URL "
                         f"is {' or '.join(ALLOWED_SCHEMES)}")
    return parts


def check_fetchable(url: str) -> urllib.parse.SplitResult:
    """`url` split, when it is an address this server can send a request to:
    one piece, with no space or control character, read by
    `check_url_scheme`, and naming a host. **What every address fetched
    meets**, a source URL (`check_source_url` adds the rest of this module's
    rule) and each redirect hop alike (`src.ontology.download.check_destination`
    adds the host policy, and refuses a user name or password in a hop, which
    may carry a query). *A22 audit (2026-11-30): the download kept its own
    split, port, scheme and character checks beside these, and quoted the
    parser's own words for a hop it could not read.*

    Raises:
        ValueError: naming the URL without its credentials (`_named`) and why.
    """
    if any(ord(ch) < 0x21 or ord(ch) == 0x7F for ch in url):
        raise ValueError(f"{_named(url)} holds a space or a control character; give the "
                         "address as one piece")
    parts = check_url_scheme(url)
    if not parts.hostname:
        raise ValueError(f"{_named(url)} names no host")
    return parts


def check_source_url(url: str) -> str:
    """`url`, with the spaces around it removed, when it is a source URL by
    the rule of the module docstring.

    Raises:
        ValueError: naming the URL without what it refuses (`_named`) and why.
    """
    if not isinstance(url, str):
        raise ValueError(f"a source URL must be text, not {type(url).__name__}")
    text = url.strip()
    if not text:
        raise ValueError("a source URL is empty")
    if len(text) > MAX_URL_CHARS:
        raise ValueError(f"{_named(text)[:80]}… is {len(text):,} characters long; a source URL "
                         f"has at most {MAX_URL_CHARS:,}")
    parts = check_fetchable(text)
    refused = [what for what, present in (
        ("a user name or password", "@" in parts.netloc),
        ("a query", "?" in text),
        ("a fragment", "#" in text)) if present]
    if refused:
        said = refused[0] if len(refused) == 1 else ", ".join(refused[:-1]) + " and " + refused[-1]
        raise ValueError(f"{_named(text)} carries {said}; a source URL carries no credentials, "
                         "query or fragment, so none is ever stored, passed to a job or logged")
    return text


def normalise_source_urls(value: Any) -> Dict[str, Tuple[str, ...]]:
    """The ``source_urls`` setting as the saved settings file holds it:
    ``{role: (url, ...)}``, roles in `SOURCE_ROLES` order, each URL checked
    (`check_source_url`). None is no URL; a role with an empty list is no URL
    for that role, never stored (clearing a role removes it).

    Raises:
        ValueError: not a mapping of a role to a list of URLs; a role that is
            not one of `SOURCE_ROLES`; more than `MAX_URLS_PER_ROLE` URLs, or
            one listed twice; a URL `check_source_url` refuses. The words name
            the role and the URL without its credentials.
    """
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"source_urls must be a mapping of a role to a list of URLs, not "
                         f"{type(value).__name__}")
    unknown = [role for role in value if role not in SOURCE_ROLES]
    if unknown:
        raise ValueError(f"source_urls names {unknown[0]!r}, which is not a source role "
                         f"({', '.join(SOURCE_ROLES)})")
    out: Dict[str, Tuple[str, ...]] = {}
    for role in SOURCE_ROLES:
        urls = value.get(role)
        if urls is None:
            continue
        if isinstance(urls, str) or not isinstance(urls, (list, tuple)):
            raise ValueError(f"the source URLs for {role} must be a list of URLs, not "
                             f"{type(urls).__name__}")
        if len(urls) > MAX_URLS_PER_ROLE:
            raise ValueError(f"{role} lists {len(urls)} source URLs; a role lists at most "
                             f"{MAX_URLS_PER_ROLE}, tried in order")
        checked = []
        for url in urls:
            try:
                text = check_source_url(url)
            except ValueError as exc:
                raise ValueError(f"the source URL for {role} is refused: {exc}") from None
            if text in checked:
                raise ValueError(f"{role} lists {_named(text)} twice")
            checked.append(text)
        if checked:
            out[role] = tuple(checked)
    return out


def release_segment(declared: Any) -> str | None:
    """The date of the ``releases/YYYY-MM-DD`` segment of `declared` (a
    ``data-version``, an ``#hpo-version:`` address), or None when it has none
    (`RELEASE_RULE`'s reading of one declaration, the one definition of a
    release: the GUI's words read it first too)."""
    if not isinstance(declared, str):
        return None
    found = _RELEASE_SEGMENT.search(declared.strip())
    return found.group(1) if found else None


def hpo_version_line(lines: Iterable[str]) -> str | None:
    """phenotype.hpoa's ``#hpo-version:`` value, from its comment block at the
    top (`lines`: the file's first lines, as the annotation parser's head reader
    gives them; the block ends at the first line that is not a comment), or None
    when the block has no such line. The value is returned as written, so a
    declaration the rule cannot read stays one (`release_of`)."""
    for line in _comment_block(lines):
        if line.lower().startswith(_HPO_VERSION_KEY):
            return line[len(_HPO_VERSION_KEY):].strip()
    return None


def version_line(lines: Iterable[str]) -> str | None:
    """phenotype.hpoa's ``#version:`` value, else its ``#date:`` value, as written,
    from its comment block at the top (as `hpo_version_line` reads it), or None when
    the block has neither. A file that has one declares a version, whether or not the
    annotation parser takes it as its declared version (a plain date or label): with
    no ``#hpo-version:``, `release_of` reads it as ``unreadable``, never as declaring
    nothing (P2-4; K01 fix round 1, K01-P1-2, 2026-12-20)."""
    block = _comment_block(lines)
    for key in _VERSION_KEYS:
        for line in block:
            if line.lower().startswith(key):
                return line[len(key):].strip()
    return None


def _comment_block(lines: Iterable[str]) -> tuple[str, ...]:
    """The comment lines at the top of `lines`, at most `_HEAD_LINES`. A UTF-8
    byte-order mark before the first line is not part of it (K01 fix round 1,
    K01-P1-2, 2026-12-20: a block behind one was read as no block, so its
    declarations as none)."""
    block = []
    for number, line in enumerate(lines):
        if number == 0:
            line = line.removeprefix("\ufeff")
        if number >= _HEAD_LINES or not line.startswith("#"):
            break
        block.append(line)
    return tuple(block)


def release_of(role: str, declared_version: str | None, *,
               hpo_version: str | None = None) -> tuple[str | None, str]:
    """**`RELEASE_RULE` on what a file declares**: its release and how it is
    known (`RELEASE_BASES`), ``declared``, ``unreadable`` or ``none`` (a release
    Get turns ``none`` into ``requested``, never this rule). `declared_version`
    is what the file declares (an ontology's ``data-version``, phenotype.hpoa's
    ``#version:``); `hpo_version` phenotype.hpoa's ``#hpo-version:``
    (`hpo_version_line`).

    Raises:
        ValueError: `role` is not a source role.
    """
    if role not in SOURCE_ROLES:
        raise ValueError(f"{role!r} is not a source role ({', '.join(SOURCE_ROLES)})")
    if role == "genes_to_phenotype":
        return None, "none"
    declared = hpo_version if role == "phenotype_hpoa" else declared_version
    if declared is None:
        # phenotype.hpoa that declares a version but no HPO release: not read as one.
        return (None, "unreadable") if declared_version is not None else (None, "none")
    release = release_segment(declared)
    return (release, "declared") if release is not None else (None, "unreadable")


def release_now(role: str, *, declared_version: str | None = None,
                head_lines: Iterable[str] | None = None) -> tuple[str | None, str]:
    """**A release read now for a receipt that records none** (the K01-K03 design,
    D1.12): `RELEASE_RULE` applied at read time, **never written**. HPO and MONDO from
    the receipt's `declared_version` (no file read); phenotype.hpoa from `head_lines`,
    the stored file's first lines (its ``#hpo-version:``; a bounded head read its caller
    makes); the gene file declares nothing. Returns the release and ``read_now``, or
    None and ``unreadable`` (a declaration the rule cannot read) or ``none`` (nothing
    declared).

    Raises:
        ValueError: `role` is not a source role, or phenotype.hpoa with no head lines.
    """
    if role == "phenotype_hpoa":
        if head_lines is None:
            raise ValueError("phenotype.hpoa's release is read from its head lines")
        block = _comment_block(head_lines)
        hpo_version = hpo_version_line(block)
        if declared_version is None:
            # A file that declares a version (``#version:``, ``#date:``) but no HPO release.
            declared_version = version_line(block)
        release, basis = release_of(role, declared_version, hpo_version=hpo_version)
    else:
        release, basis = release_of(role, declared_version)
    return (release, "read_now") if release is not None else (None, basis)
