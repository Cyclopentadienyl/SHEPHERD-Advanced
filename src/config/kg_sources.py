"""
The knowledge graph's source roles and the rule for a source URL
=================================================================
The Datasets round (T01, `docs/working/datasets-pipeline/INTERFACE_SPEC.md`
§2.1). A build reads four source files, one per **role**; Datasets gets each
from a URL, a file sent from the browser or a file in the import folder. This
module is the one definition of those roles and of what a source URL may be,
at the lowest layer, so the settings, the ontology readers and the graph code
import one answer:

- `SOURCE_ROLES`: the four roles a build consumes (`src.kg.provenance`
  re-exports it);
- `ALLOWED_SCHEMES`: http and https (the download's request-time check and the
  configuration's read-time check name these);
- `check_url_scheme`: the part of the rule below that a legacy
  ``configs/deployment.yaml`` URL meets too (it can be read, and it is http
  or https), by which `src.ontology.settings` reads that file;
- `check_source_url`: one URL, by the rule below;
- `normalise_source_urls`: the ``source_urls`` setting
  (``{role: [url, ...]}``) as the saved settings file holds it, each URL
  checked.

**A source URL carries no credentials.** It is http or https with a host, at
most `MAX_URL_CHARS` characters, and carries no user name, no password, no
query and no fragment. The check runs wherever a URL enters this round's
paths (the Settings save, a one-off URL, ``acquire_sources.py ROLE=URL`` and
the acquisition's snapshot of every layer), so no argument list, job record,
progress file or child log can hold a credential, and nothing has to be
stripped after the fact. A refusal names the URL without the parts it refuses
(`_named`): the scheme, host, port and path, the rule
`src.utils.pyg_native_check.strip_credentials` keeps, which this layer cannot
import. It never carries the URL parser's own words, which quote what they
cannot read, a user name and password included (a full-width colon or slash
in the host, as an input method types it, is one such case).

Standard library only: the launcher reads the settings file, which this
module checks, before anything starts.

Module: src/config/kg_sources.py
"""
from __future__ import annotations

import urllib.parse
from typing import Any, Dict, Mapping, Tuple

#: The roles a build consumes, in the order a build and its record name them.
SOURCE_ROLES: Tuple[str, ...] = ("mondo", "hpo", "phenotype_hpoa", "genes_to_phenotype")
#: The schemes a source URL may have.
ALLOWED_SCHEMES: Tuple[str, ...] = ("http", "https")
#: How many URLs one role may list (tried in order), and how long one may be.
MAX_URLS_PER_ROLE = 4
MAX_URL_CHARS = 2048

__all__ = [
    "ALLOWED_SCHEMES",
    "MAX_URLS_PER_ROLE",
    "MAX_URL_CHARS",
    "SOURCE_ROLES",
    "check_source_url",
    "check_url_scheme",
    "normalise_source_urls",
]


def _named(url: str) -> str:
    """`url` as a refusal may name it: its scheme, host, port and path, with
    no user name, password, query or fragment (`strip_credentials`'s rule;
    `tests/unit/test_source_settings.py` holds the two to the same answer)."""
    try:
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
    if any(ord(ch) < 0x21 or ord(ch) == 0x7F for ch in text):
        raise ValueError(f"{_named(text)} holds a space or a control character; give the "
                         "address as one piece")
    parts = check_url_scheme(text)
    if not parts.hostname:
        raise ValueError(f"{_named(text)} names no host")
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
