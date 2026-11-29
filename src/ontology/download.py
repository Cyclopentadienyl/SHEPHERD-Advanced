"""
Where an ontology may be fetched from, and the one place that decides it.
=========================================================================
`PLAN_ONTOLOGY_PHASE2.md` §3.5 and §3.5.1. Two rules, both enforced **at the
request boundary** rather than where a setting is read, because every source
this project configures is a PURL and a PURL is a redirect:

1. **Scheme.** `http` and `https` only.
2. **Destination.** Every address the host resolves to must be globally
   routable, unless an administrator put that host on the allow list.

**Why the boundary and not the setting.** A check performed when the list is
read has already passed by the time a 302 arrives. Measured on CPython 3.13.9,
`HTTPRedirectHandler.http_error_302` permits redirect targets whose scheme is in
``('http', 'https', 'ftp', '')`` — so an `https` source that redirects to `ftp`
is followed, and a config-time allowlist never sees it.

**Why addresses and not hostnames.** A literal private IP in a URL has no
hostname to match against a list, and a name that resolves into the hospital's
network is inside it whatever it is called. `is_global` is one predicate over
both address families and covers loopback, private, link-local, reserved and
unspecified — so the rule is a fact about where a request would go rather than a
pattern over how it was spelled.

**The residual, stated rather than implied away.** This is check-then-connect:
the resolution this module sees is not the one the socket uses, so a name whose
answer changes between them is not covered. Closing that means connecting to a
pinned address while preserving the `Host` header, which is a larger change than
Phase 2 and **is not claimed here**. What this does cover is the ordinary
cases — a misconfigured URL, a redirect into the internal network, a literal
internal address — which is what a build tool fetching four known artifacts is
actually exposed to.

**What this is not.** Not a judgement that a destination is trustworthy: neither
`https` nor `is_global` says anything about what arrives. The imports policy
(§3.3) and the role check (§3.4) are what look at the content, and a permitted
destination does not excuse either.

**What one transfer reports, and what it may say** (the Datasets round,
2026-11-29; `docs/working/datasets-pipeline/INTERFACE_SPEC.md` §2.2). The
same function fetches every source file a build or a Datasets download takes,
an ontology or an annotation file, so its words name "the file", not "an
ontology". A caller may bound a transfer (`max_bytes`, `deadline_seconds`),
watch it (`progress`) and keep what it delivered (`TransferResult`: the
final address, the redirect hops, the size and the SHA-256 of the bytes
written, hashed as they are written through `DigestingFile`). Every failure is
an `OntologyDownloadError` whose `reason` (`DOWNLOAD_FAILURE_REASONS`) says
what happened without its words; a 4xx or 5xx answer carries its `status`.
**No address is ever said with its credentials**: every URL in a refusal, a
log line or a `TransferResult` goes through
`src.utils.pyg_native_check.strip_credentials`, so a redirect hop's signed
query (the last hop of a release asset) is never stored or shown. A cancel
needs no exception of its own: the runner's SIGINT (`KeyboardInterrupt`) and
an orphaned job's `JobOrphaned` are `BaseException`s, and the cleanup below
already removes the staging for those.

Module: src/ontology/download.py

Dependencies: the standard library, `src.config.kg_sources` (the schemes) and
`src.utils` (staging, digesting, credential stripping). No torch, no pronto.
"""
from __future__ import annotations

import errno
import ipaddress
import logging
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from src.config.kg_sources import ALLOWED_SCHEMES
from src.utils.file_modes import create_staging_file
from src.utils.fingerprint import DigestingFile
from src.utils.pyg_native_check import strip_credentials

logger = logging.getLogger(__name__)

__all__ = [
    "ALLOWED_SCHEMES",
    "DOWNLOAD_FAILURE_REASONS",
    "DestinationPolicy",
    "OntologyDestinationRefused",
    "OntologyDownloadError",
    "OntologyHostUnresolved",
    "OntologyTruncatedError",
    "TransferResult",
    "check_destination",
    "download_ontology",
]

# `ALLOWED_SCHEMES` is imported above from `src.config.kg_sources`, the one
# definition the settings' read-time check names too. The only schemes a source
# may use: `urlretrieve` itself would accept `file://`, `ftp://` and `data:` —
# its opener carries `FileHandler`, `FTPHandler` and `DataHandler` — so a field
# named "download URL" has to say what it means rather than inherit whatever
# the library supports.

#: How many redirects to follow before giving up. Bounded because each hop is a
#: fresh destination decision and an unbounded chain is an unbounded number of
#: them.
MAX_REDIRECTS = 5

#: How much one read of a response may return. A read returns what one receive
#: gave (`read1`), so the deadline and the progress hook see a slow server
#: between its packets, not only once a whole block has arrived.
_CHUNK = 1 << 20

#: Why a transfer delivered nothing, `OntologyDownloadError.reason`: decided by
#: what happened, never read back from the words.
DOWNLOAD_FAILURE_REASONS = (
    "refused_by_policy",   # the destination rule said no (`OntologyDestinationRefused`)
    "host_unresolved",     # no local answer for the name (`OntologyHostUnresolved`)
    "truncated",           # fewer bytes than the response declared (`OntologyTruncatedError`)
    "too_large",           # more than the caller's `max_bytes`, declared or received
    "timed_out",           # the whole transfer passed `deadline_seconds`, or a socket timed out
    "http_status",         # the server answered 4xx or 5xx (`status` holds the code)
    "no_space",            # the disk filled while the file was written
    "transfer_failed",     # anything else
)


def _named(url: str) -> str:
    """`url` as a refusal or a log line may name it: without its user name,
    password, query or fragment (`strip_credentials`). An address too
    malformed to take apart is named as such, never repeated."""
    try:
        return strip_credentials(str(url))
    except ValueError:
        return "(an address that cannot be read)"


class OntologyDownloadError(RuntimeError):
    """A fetch was refused or failed. Never a silent fallback to something else.

    `reason` is one of `DOWNLOAD_FAILURE_REASONS` (each subclass has its own);
    `status` is the HTTP status of a 4xx or 5xx answer, else None. Both are
    keyword arguments, so every existing ``OntologyDownloadError("words")``
    stays a ``transfer_failed``."""

    reason = "transfer_failed"

    def __init__(self, message: str = "", *, reason: Optional[str] = None,
                 status: Optional[int] = None):
        super().__init__(message)
        if reason is not None:
            if reason not in DOWNLOAD_FAILURE_REASONS:
                raise ValueError(f"{reason!r} is not one of {DOWNLOAD_FAILURE_REASONS}")
            self.reason = reason
        self.status = status


class OntologyDestinationRefused(OntologyDownloadError):
    """**Policy said no.** Its own type because the remedy is different.

    A transfer that failed may succeed on the next attempt or from another
    source, so a caller may reasonably carry on and use what it already has. A
    destination this server is not permitted to fetch from will be refused
    every time, and treating it as "could not fetch just now" turns a
    configuration error into a silent success on stale bytes — which is the
    defect this type exists to make impossible to write.
    """

    reason = "refused_by_policy"


class OntologyTruncatedError(OntologyDownloadError):
    """Fewer bytes arrived than the response declared."""

    reason = "truncated"


class OntologyHostUnresolved(OntologyDownloadError):
    """This host's resolver has no answer for the name. **Not a policy verdict.**

    It was typed as a refusal, which told an operator on an offline machine
    that the failure was "a configuration decision" and sent them to
    `allowed_hosts` — and, worse, refused every source on a network whose only
    egress is a proxy, where names are resolved by the proxy and not locally.
    `urlretrieve` fetched through that proxy without a local lookup; this
    downloader must not do less.
    """

    reason = "host_unresolved"


@dataclass
class TransferResult:
    """What one whole transfer delivered, filled by `download_ontology` once
    the file is in place (a caller passes an empty one as `result=`).

    `final_url` is the address that answered with the file and `hops` the
    redirect targets followed, in order; both through `strip_credentials`, so
    a signed query is never kept. `size_bytes` and `sha256` are of the bytes
    written, hashed as they were written (`DigestingFile`), never of the file
    read back. None until filled."""

    final_url: Optional[str] = None
    hops: Tuple[str, ...] = ()
    size_bytes: Optional[int] = None
    sha256: Optional[str] = None


@dataclass(frozen=True)
class DestinationPolicy:
    """What this server may fetch from.

    `allowed_hosts` is the administrator's exemption and the reason the default
    is not a blanket block on the hospital's own network: an in-house mirror is
    a legitimate and probably desirable source, reached by saying so on purpose.

    `resolver` exists so the rule can be tested without DNS. It is not a hook
    for relaxing the policy — it answers "what does this name resolve to", and
    everything the policy decides is decided from its answer.
    """

    allowed_hosts: Tuple[str, ...] = ()
    resolver: Optional[Callable[[str], Sequence[str]]] = field(default=None, compare=False)
    #: The proxies the request will go through, `urllib`'s own mapping of
    #: scheme to proxy URL. None means "whatever the environment configures",
    #: which is what the opener uses too; a test passes a mapping so both the
    #: rule and the opener see the same one. **Which hosts bypass the proxy is
    #: not in this mapping**: `ProxyHandler` reads that from the environment's
    #: `no_proxy` (or the operating system's settings) whatever mapping it was
    #: given, so a `"no"` entry here would be a list the opener never reads.
    proxies: Optional[Dict[str, str]] = field(default=None, compare=False)

    def permits_host(self, host: str) -> bool:
        return host.lower() in {item.lower() for item in self.allowed_hosts}

    def resolve(self, host: str) -> List[str]:
        try:
            if self.resolver is not None:
                return list(self.resolver(host))
            infos = socket.getaddrinfo(host, None)
        except OSError as exc:
            raise OntologyHostUnresolved(
                f"{host} could not be resolved here ({type(exc).__name__}: {exc})"
            ) from exc
        return [info[4][0] for info in infos]

    def routes_through_proxy(self, url: str) -> bool:
        """Will `urllib` hand this request to a proxy? **Decided as it decides.**

        `ProxyHandler.proxy_open` asks `proxy_bypass(req.host)` — the request's
        host **with its port**, against the environment's (or the operating
        system's) bypass list — and it asks that whatever proxy table it was
        built with. This used to decide on the bare host name, and on the
        mapping's own `"no"` entry when one was passed: with
        `no_proxy=unresolved.example:8080`, `http://unresolved.example:8080/`
        was exempted from the address check as "proxied" and then connected
        straight to the host. The exemption holds only if the request really
        goes to the proxy, so it is decided by the same function, on the same
        `Request` the opener will see.
        """
        request = urllib.request.Request(url)
        proxies = self.proxies if self.proxies is not None else urllib.request.getproxies()
        if request.type not in {str(key).lower() for key in proxies}:
            return False
        return not (request.host and urllib.request.proxy_bypass(request.host))


def check_destination(url: str, policy: DestinationPolicy, *, why: str = "source") -> None:
    """Refuse a URL this server may not fetch. **Both rules, in one place.**

    Called for the initial URL and again for every redirect target, which is the
    whole point: a gate that runs once has already been passed when the redirect
    arrives.

    Raises:
        OntologyDownloadError: naming the URL (without its credentials, query
            or fragment) and which rule refused it.
    """
    try:
        parts = urlsplit(url)
        host = parts.hostname
        parts.port  # raises for a port that is not a number
    except ValueError as exc:
        raise OntologyDestinationRefused(
            f"the {why} is not a well-formed URL ({exc})"
        ) from None
    named = _named(url)
    scheme = (parts.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise OntologyDestinationRefused(
            f"the {why} {named!r} uses the scheme {scheme or '(none)'!r}; only "
            f"{', '.join(ALLOWED_SCHEMES)} are permitted. urlretrieve would "
            "otherwise accept file://, ftp:// and data: URLs, which is more "
            "than a download URL should mean."
        )

    if not host:
        raise OntologyDestinationRefused(f"the {why} {named!r} names no host")

    if policy.permits_host(host):
        logger.info("%s: %s is on the configured allow list", why, host)
        return

    # **A literal address is already the answer, and is not looked up.**
    # `socket.getaddrinfo` happens to echo a literal back, so resolving one
    # works by accident — and a resolver that caches, rewrites or is supplied
    # for a test does not owe that behaviour. Relying on it made
    # `http://169.254.169.254/` pass whenever the resolver did not
    # special-case literals, which is precisely the address this rule exists
    # to refuse.
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        _require_global(literal, host, named, why)
        return

    try:
        addresses = policy.resolve(host)
    except OntologyHostUnresolved:
        if policy.routes_through_proxy(url):
            # **The proxy resolves it, not this host.** On a network whose only
            # egress is a proxy, external names have no local answer at all, so
            # there is no address here to judge and nothing on this host's own
            # network that the request could reach — it goes to the proxy the
            # operator configured. A name that *does* resolve locally is still
            # judged above, proxy or not. What the proxy itself will fetch is
            # its policy: recorded as a residual beside check-then-connect.
            logger.info(
                "%s: %s has no local answer and is fetched through the "
                "configured %s proxy, which resolves it",
                why, host, scheme,
            )
            return
        raise
    if not addresses:
        raise OntologyDestinationRefused(
            f"the {why} {named!r} resolved to no address at all, so where a "
            "request to it would go is unknown"
        )

    for raw in addresses:
        try:
            address = ipaddress.ip_address(raw)
        except ValueError:
            raise OntologyDestinationRefused(
                f"the {why} {named!r} resolved to {raw!r}, which is not an "
                "address this policy can classify"
            ) from None
        # **Every answer, not one of them.** A name resolving to a public
        # address and a private one is a name that can reach the private one,
        # and admitting it because the first answer was acceptable is the whole
        # gap in one line.
        _require_global(address, host, named, why)


def _declared_length(response: Any) -> Optional[int]:
    """`Content-Length`, when the response declares one that can be checked.

    Returns None for a chunked or identity-closed response, which declares no
    length — **the check is then not possible rather than passed**, and saying
    None is how that stays visible instead of becoming a zero that every
    transfer beats.
    """
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("Content-Length")
        encoding = headers.get("Transfer-Encoding") or ""
    except AttributeError:
        return None
    # **Transfer-Encoding overrides Content-Length** (RFC 9112 §6.1), and
    # `http.client` reads a chunked body by its chunks. A server sending both
    # would otherwise have a complete body compared with a length that does not
    # describe it, and refused.
    if "chunked" in str(encoding).lower():
        return None
    if raw is None:
        return None
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _require_global(address, host: str, url: str, why: str) -> None:
    """One classification, so a literal and a resolved answer are judged alike.
    `url` is already as a refusal names it (`_named`)."""
    if address.is_global:
        return
    raise OntologyDestinationRefused(
        f"the {why} {url!r} resolves to {address}, which is not a globally "
        "routable address (loopback, private, link-local or reserved). This "
        "server does not fetch from its own network unless an administrator "
        f"lists the host: add {host!r} to the ontology sources' allowed hosts "
        "if that is an in-house mirror."
    )


class _GuardedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Every redirect target goes through the same gate as the first URL.

    The stdlib handler permits `ftp` targets, so an `https` source can leave the
    allowed schemes without anything noticing. Subclassing rather than
    post-checking, because by the time a caller sees the final URL the requests
    have already been made.
    """

    def __init__(self, policy: DestinationPolicy):
        self._policy = policy
        self.hops: List[str] = []

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_destination(newurl, self._policy, why="redirect target")
        self.hops.append(newurl)
        if len(self.hops) > MAX_REDIRECTS:
            raise OntologyDownloadError(
                f"more than {MAX_REDIRECTS} redirects while fetching a source "
                "file; each hop is a separate destination decision and the "
                "chain is bounded on purpose"
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_ontology(
    url: str,
    destination: Any,
    *,
    policy: Optional[DestinationPolicy] = None,
    opener_factory: Optional[Callable[..., Any]] = None,
    timeout: float = 60.0,
    max_bytes: Optional[int] = None,
    deadline_seconds: Optional[float] = None,
    progress: Optional[Callable[[int, Optional[int]], None]] = None,
    result: Optional[TransferResult] = None,
) -> Path:
    """Fetch one source file through the one guarded path.

    **Every fetch goes through here**, the OBO attempt and the OWL fallback
    alike, an ontology or an annotation file. A fallback with its own fetch is
    the gate not existing: the rules would hold for the path that is usually
    taken and not for the one taken when something has already gone wrong.

    Written whole to a temporary file beside the destination and moved into
    place, so a failed or refused fetch leaves whatever was there untouched
    rather than truncated.

    Args:
        max_bytes: the most the file may be. A response that declares more is
            refused before its body is read, and one that sends more is
            stopped at the first byte past it (``reason="too_large"``).
        deadline_seconds: the most the whole transfer may take, redirects and
            body included (``reason="timed_out"``). Each socket operation then
            waits at most this long too, so a server that stops sending
            cannot hold the transfer past it.
        progress: called with ``(received, declared)`` once the response has
            arrived (``received`` 0) and after every read; ``declared`` is
            the response's length, or None when it declares none. Whatever it
            raises ends the transfer, with the staging removed.
        result: filled with what was delivered once the file is in place.

    Returns:
        The path written.

    Raises:
        OntologyDownloadError: refused by policy, or the transfer failed; its
            `reason` says which (`DOWNLOAD_FAILURE_REASONS`).
    """
    policy = policy or DestinationPolicy()
    destination = Path(destination)
    named = _named(url)

    check_destination(url, policy, why="source")

    handler = _GuardedRedirectHandler(policy)
    factory = opener_factory or urllib.request.build_opener
    handlers = [handler]
    if policy.proxies is not None:
        # The rule decided on these proxies; the request must use the same.
        handlers.append(urllib.request.ProxyHandler(policy.proxies))
    opener = factory(*handlers)

    deadline_at = None if deadline_seconds is None else time.monotonic() + deadline_seconds
    wait = timeout if deadline_seconds is None else min(timeout, deadline_seconds)

    destination.parent.mkdir(parents=True, exist_ok=True)
    # `NamedTemporaryFile` created this 0600, and `urlretrieve` before it wrote
    # with a plain open(), so the published file used to carry the umask's mode
    # and a second account reading a shared ontology root found it unreadable
    # and treated the root as empty. Staged the way open() would write it.
    handle, name = create_staging_file(destination, binary=True, suffix=".part")
    staged = Path(name)
    try:
        with handle:
            # **The digest is of the bytes written**, as they are written: the
            # file is never read back to be identified.
            sink = DigestingFile(handle)
            with opener.open(url, timeout=wait) as response:
                declared = _declared_length(response)
                if max_bytes is not None and declared is not None and declared > max_bytes:
                    raise OntologyDownloadError(
                        f"{named} declares {declared:,} bytes, more than the {max_bytes:,} "
                        "this file may be; nothing was kept",
                        reason="too_large",
                    )
                read = getattr(response, "read1", None) or response.read
                received = 0
                if progress is not None:
                    progress(0, declared)
                while True:
                    if deadline_at is not None and time.monotonic() > deadline_at:
                        raise OntologyDownloadError(
                            f"{named} did not arrive within {deadline_seconds:g} s "
                            f"({received:,} bytes had arrived); nothing was kept",
                            reason="timed_out",
                        )
                    chunk = read(_CHUNK)
                    if not chunk:
                        break
                    received += len(chunk)
                    if max_bytes is not None and received > max_bytes:
                        raise OntologyDownloadError(
                            f"{named} sent more than the {max_bytes:,} bytes this file may "
                            "be; the transfer was stopped and nothing was kept",
                            reason="too_large",
                        )
                    sink.write(chunk)
                    if progress is not None:
                        progress(received, declared)
                # urllib sets `url` on the response it returns: the address
                # that answered, after the redirects.
                final_url = getattr(response, "url", None) or url
            # **A short read ends the loop exactly like a complete one.**
            # `HTTPResponse.read(amt)` returns b"" when the connection closes
            # early; it does not raise. `urlretrieve`, which this replaced,
            # compared the bytes read against `Content-Length` and raised
            # `ContentTooShortError` — dropping that check made a truncated
            # transfer indistinguishable from a finished one, and temp-and-
            # replace then published it over a good file. The cut can land on a
            # stanza boundary, so the fragment parses, passes the role check,
            # and has its digest recorded as the input.
            if declared is not None and received < declared:
                raise OntologyTruncatedError(
                    f"{named} declared {declared} bytes and delivered {received}. "
                    "The transfer ended early; nothing has been written, and "
                    "whatever was already in place is untouched. A truncated "
                    "file can still parse — it would simply be missing "
                    "everything after the cut."
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staged, destination)
    except OntologyDownloadError:
        staged.unlink(missing_ok=True)
        raise
    except urllib.error.HTTPError as exc:
        staged.unlink(missing_ok=True)
        exc.close()
        raise OntologyDownloadError(
            f"{named} answered HTTP {exc.code} ({exc.reason}); nothing was kept",
            reason="http_status", status=exc.code,
        ) from None
    except Exception as exc:
        staged.unlink(missing_ok=True)
        cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        if isinstance(cause, TimeoutError):
            raise OntologyDownloadError(
                f"fetching {named} timed out (no answer within {wait:g} s); nothing was kept",
                reason="timed_out",
            ) from None
        if isinstance(cause, OSError) and cause.errno == errno.ENOSPC:
            raise OntologyDownloadError(
                f"the disk filled while {named} was written beside {destination}; "
                "nothing was kept",
                reason="no_space",
            ) from None
        raise OntologyDownloadError(
            f"fetching {named} failed ({type(exc).__name__}: {exc})"
        ) from exc
    except BaseException:
        # Ctrl-C mid-transfer (a runner's cancel) and an orphaned job's
        # `JobOrphaned` are not Exceptions; the `.part` file used to be left
        # behind.
        staged.unlink(missing_ok=True)
        raise

    if result is not None:
        result.final_url = _named(final_url)
        result.hops = tuple(_named(hop) for hop in handler.hops)
        result.size_bytes = received
        result.sha256 = sink.sha256
    logger.info("fetched %s to %s", named, destination)
    return destination
