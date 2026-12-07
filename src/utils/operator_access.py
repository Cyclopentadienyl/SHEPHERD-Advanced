"""
D8's check: may this request use an operator control?
======================================================
`docs/working/PLAN_TEST_RESULTS.md` D8 and §6 ("M5's boundaries"); SPEC_4 §3
(deployment mode M1). **The one check**: the FastAPI dependency
(`src/api/operator_access.py`) and the Gradio helper
(`src/webui/operator_access.py`) both call `check_operator_access`, each on the
request it was given, and nothing else decides.

An operator control (a reload, a configuration save, a restart, a training or
test job, a registration, the checkpoint list) is allowed only when **all** of
these hold, checked in this order; the first that fails is the one reported:

1. the deployment setting says `M1` (`server_settings.deployment_mode`, read
   now, never inferred);
2. the request can be read: an HTTP or WebSocket scope whose ``server`` is a
   (host, port) pair and whose headers are a list of byte pairs;
3. it arrived on a loopback socket: the scope's own ``server``, the local
   address of the socket that accepted it (127.0.0.0/8, ``::1``, or an
   IPv4-mapped form of one);
4. it carries no forwarding header (`FORWARDING_HEADERS`): M1 excludes a
   reverse proxy, behind which every request arrives on loopback;
5. its ``Host`` header, exactly one, names ``localhost``, ``127.0.0.1`` or
   ``[::1]``, with any port (an SSH forward's local port may differ). A
   browser that reached this server under another name -- DNS rebinding --
   sends that name;
6. its ``Origin`` header, when present (at most one), is ``http://<Host>`` or
   ``https://<Host>``: a browser puts the sending page's origin there on a
   POST and on any script's cross-origin request. A request with no Origin (a
   command-line client, a page loaded from the address bar) passes;
7. its ``Sec-Fetch-Site`` header, when present (at most one), is
   ``same-origin`` or ``none`` (a request the user started outside any web
   page: the address bar, a bookmark, a link opened from another program). A
   browser sends **no** Origin on a GET that another site's page makes with an
   image, a script, a stylesheet or a link, so condition 6 cannot see one;
   current browsers (Chrome and Edge 76, Firefox 90, Safari 16.4 and later)
   say where it came from here: ``cross-site``, or ``same-site`` for another
   port or subdomain of the same host. Command-line clients send none and
   pass. An older browser that sends neither header is not caught on such a
   GET.

**Never** ``scope["client"]``: uvicorn rewrites it from ``X-Forwarded-For``
when it trusts proxy headers, which is its default for a peer on 127.0.0.1.
The ``server`` field and the headers are the triggering request's own; the
address F1 records (`server_address.py`) is the latest of anyone's and is
never read here.

**Fails closed.** Anything that cannot be read -- no scope, a server field of
another shape, headers that are not byte pairs, any exception while reading --
is a refusal, never a pass.

**Refusals name the failed condition in words an operator can act on, and never
repeat a header's value**: a page may show the reason, and a header's value is
whatever the client sent. A forwarding header is named by its (fixed) name.
Each reason is plain words first and its codes in a trailing "Ref:"
(`REF_MARK`, `reason_parts`).

**What it is not.** Loopback is not authorisation (SPEC_4 §3): several SSH
forwards all arrive on loopback, which is why M1 names a verified
single-workspace deployment operated by its owner or a designated technician.
A silent same-host proxy, one that adds no forwarding header, is excluded by
the deployment guide, not detected. Nothing here authenticates anyone.

Pure: it reads the scope and the environment, writes nothing and keeps no
state. Platform: standard library only.

Module: src/utils/operator_access.py
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Tuple

from src.config import server_settings

#: The headers a proxy adds to say a request was forwarded (D8's list, with the
#: extensions the D8 map found in use). Compared by lowercased name.
FORWARDING_HEADERS: Tuple[str, ...] = (
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-real-ip",
    "x-original-forwarded-for",
    "cf-connecting-ip",
    "true-client-ip",
)

#: The host names a loopback Host header may carry, before its port: **the
#: check reads this set** (`_HOST` only splits a Host into its name and port).
LOOPBACK_HOST_NAMES: Tuple[str, ...] = ("localhost", "127.0.0.1", "[::1]")

#: A Host header split into its name (a bracketed IPv6 literal, or a name with no
#: colon) and an optional port; whether the name is loopback is
#: `LOOPBACK_HOST_NAMES`' to say.
_HOST = re.compile(r"^(\[[^\]]*\]|[^:\[\]]+)(?::([0-9]{1,5}))?$")

#: Each condition a decision can report, by the code `OperatorAccess.condition`
#: carries (the UI's chip and the tests read the code, people read the reason).
CONDITIONS: Tuple[str, ...] = (
    "enabled",
    "deployment_mode",
    "unreadable_request",
    "not_loopback",
    "forwarding_header",
    "host_not_loopback",
    "origin_mismatch",
    "cross_site",
)

#: What every operator control is called in the reasons below.
_CONTROLS = "operator controls"
#: What a refusal says it did (`OperatorAccess.refusal`, `refusal_parts`).
NOTHING_DONE = "Nothing was done."
#: The key of D8's refusal as a notice (`OperatorAccess.refusal_parts`; a page's
#: ``data-notice``).
REFUSAL_KEY = "operator_access"

#: **How every reason reads** (the WebUI skill's §5; the D8 chip's ⓘ shows it
#: and the API's refusal says it): the answer first, then what to do, in
#: sentences of at most 20 words with no code; the codes and the exact check
#: after it, in one trailing "Ref:" (`reason_parts` splits it off). Rewording
#: changes no condition, its order or what it refuses.
REF_MARK = " Ref: "

class Reason(NamedTuple):
    """**A reason in its parts** (the WebUI skill's §2, message shape; LR2b): what is so
    (`state`, whole sentences), what the reader can do (`step`, a sentence; "" where the
    reader has no step) and the codes behind it (`ref`). The whole sentence every other
    reader keeps (`OperatorAccess.reason`: the D8 chip's ⓘ, the API's refusal, the
    deployment guides) is built from these same strings (`said`), so no fact can drift
    between the dashboard's parts and the sentence."""

    state: str
    step: str
    ref: str

    def said(self) -> str:
        """The whole reason: its plain words, then its codes after `REF_MARK`."""
        return " ".join(part for part in (self.state, self.step) if part) + REF_MARK + self.ref


_UNREADABLE = Reason(
    "This request could not be read, so it is refused: a request that cannot be checked "
    "never passes.", "", "D8 fails closed")
_NOT_LOOPBACK = Reason(
    "This request did not arrive on this machine.",
    "Open the dashboard on the machine itself, or through an SSH forward to localhost.",
    "ssh -L 8264:localhost:8264 <server>, then http://localhost:8264/ui")
_HOST_NOT_LOOPBACK = Reason(
    "This request was not addressed to localhost.",
    "Open the dashboard as localhost, on the machine or through an SSH forward.",
    "exactly one Host header naming localhost, 127.0.0.1 or [::1]; a page reached under "
    "another name could be a DNS-rebinding attack")
_ORIGIN_MISMATCH = Reason(
    "This request was sent by a page at another address, as another website would send it.",
    "Use the operator controls from the dashboard itself.",
    "its Origin header does not match its Host")
_CROSS_SITE = Reason(
    "The browser says a page of another website sent this request, not this dashboard.",
    "Use the operator controls from the dashboard itself, or open the address directly.",
    "its Sec-Fetch-Site header is not same-origin or none (another site, port or subdomain)")


def _forwarded(name: str) -> Reason:
    """The forwarding refusal, naming the header by its fixed name (never its
    value)."""
    return Reason("This request came through a reverse proxy, behind which every request "
                  "looks local.",
                  "Use the operator controls on the machine or through an SSH forward.",
                  f"forwarding header ({name}); deployment mode M1 excludes a reverse proxy")


def _mode_reason(mode: Any) -> Reason:
    """The deployment mode's refusal in parts (`server_settings.deployment_mode`): its
    state (`MODE_OFF_STATE`), then why, its codes last, chosen by the setting's ``unset``
    flag, never by its words; a problem said otherwise is kept whole as its state."""
    why = server_settings.MODE_NOT_SET_WHY if mode.unset else server_settings.MODE_NOT_M1_WHY
    step, ref = reason_parts(why)
    parts = Reason(f"Operator controls are {server_settings.MODE_OFF_STATE}.", step, ref or "")
    if ref and parts.said() == mode.problem:
        return parts
    text, ref = reason_parts(mode.problem)
    return Reason(text, "", ref or "")


def reason_parts(reason: str) -> Tuple[str, Optional[str]]:
    """A reason's plain words and its trailing reference (`REF_MARK`), or None
    when it has none: the chip shows the reference as its bubble's last line
    and a refusal says it after its "Nothing was done."
    """
    text, mark, ref = str(reason).partition(REF_MARK)
    return (text, ref) if mark and ref else (str(reason), None)


#: The ``Sec-Fetch-Site`` values condition 7 allows: the dashboard's own page,
#: and a request the user started outside any web page (the address bar, a
#: bookmark, a link opened from another program).
_OWN_SITE = ("same-origin", "none")


class OperatorAccess(NamedTuple):
    """D8's answer for one request: `allowed`, the condition that decided it
    (`CONDITIONS`; ``"enabled"`` when allowed) and `reason`, a sentence an
    operator can act on that repeats no header value."""

    allowed: bool
    condition: str
    reason: str
    #: The reason in its parts (`Reason`), for a refusal this check made; None for one
    #: given whole (`refusal_parts` reads its plain words and its Ref then).
    parts: Optional[Reason] = None

    @property
    def refusal(self) -> Optional[str]:
        """The message a refused control shows, saying nothing was done;
        `None` when allowed."""
        if self.allowed:
            return None
        text, ref = reason_parts(self.reason)
        return f"Refused: {text} {NOTHING_DONE}" + (f"{REF_MARK}{ref}" if ref else "")

    @property
    def refusal_parts(self) -> Optional[server_settings.Notice]:
        """**The refusal in the message shape's parts** (the WebUI skill's §2; LR2b), for
        the shared notice to draw (`renderers.notice_block`); `None` when allowed. What
        happened and what it means first (`summary`: "Refused: <the state> Nothing was
        done."), then what the reader can do (`action`: the reason's step, "" for none,
        with no place in the GUI to lead to), then the codes (`ref`), which the notice
        keeps under its "Details ›". The same words as `refusal`, which the API and the
        CLI keep whole; which condition refuses is unchanged."""
        if self.allowed:
            return None
        parts = self.parts
        if parts is None:
            text, ref = reason_parts(self.reason)
            parts = Reason(text, "", ref or "")
        state = " ".join(parts.state.split())
        return server_settings.Notice(
            key=REFUSAL_KEY, summary=f"Refused: {state} {NOTHING_DONE}",
            short=state[:1].lower() + state[1:].rstrip("."), action=parts.step.rstrip("."),
            target="", details=(), ref=(parts.ref,) if parts.ref else ())

    def as_status(self) -> Dict[str, Any]:
        """The decision as JSON-ready data, for a read-only status (the UI's
        chip): ``enabled``, ``condition`` and ``reason``."""
        return {"enabled": self.allowed, "condition": self.condition, "reason": self.reason}


ENABLED = OperatorAccess(True, "enabled", (
    f"The {_CONTROLS} are enabled for this request: deployment mode M1, a loopback arrival "
    "with no forwarding header, a loopback Host, no foreign Origin and not sent from another "
    "site."))


def _refused(condition: str, reason: Reason) -> OperatorAccess:
    return OperatorAccess(False, condition, reason.said(), reason)


def _header_pairs(raw: Any) -> List[Tuple[str, str]]:
    """The scope's headers as (lowercased name, value) text pairs, in order.

    ASGI gives them as an iterable of two-item byte sequences, latin-1 by the
    HTTP rules. Anything else raises ``ValueError``, which the caller turns
    into a refusal.
    """
    if raw is None or isinstance(raw, (str, bytes, Mapping)):
        raise ValueError("the scope's headers are not a list of name and value pairs")
    pairs = []
    for item in raw:
        name, value = item  # a pair, or ValueError / TypeError
        if not isinstance(name, (bytes, bytearray)) or not isinstance(value, (bytes, bytearray)):
            raise ValueError("a header is not a pair of byte strings")
        pairs.append((bytes(name).decode("latin-1").lower(), bytes(value).decode("latin-1")))
    return pairs


def _values(pairs: Iterable[Tuple[str, str]], name: str) -> List[str]:
    return [value for key, value in pairs if key == name]


def check_operator_access(
    scope: Any, *, environ: Optional[Mapping[str, str]] = None
) -> OperatorAccess:
    """D8's decision for the request whose ASGI scope this is.

    `scope` is the triggering request's own (``request.scope`` in a route,
    ``request.request.scope`` in a Gradio handler); its ``headers`` are the
    raw pairs the server received, so a repeated header is seen as repeated.
    `environ` is the environment to read the deployment setting from (the
    process's when `None`). Never raises: whatever cannot be read is a
    refusal (`CONDITIONS`).
    """
    try:
        mode = server_settings.deployment_mode(environ)
        if not mode.available:
            return _refused("deployment_mode", _mode_reason(mode))
        return _check_request(scope)
    except Exception:  # noqa: BLE001 - D8 fails closed, whatever went wrong
        return _refused("unreadable_request", _UNREADABLE)


def _check_request(scope: Any) -> OperatorAccess:
    """Conditions 2 to 7, for a deployment in mode M1."""
    if not isinstance(scope, Mapping) or scope.get("type") not in ("http", "websocket"):
        return _refused("unreadable_request", _UNREADABLE)
    server = scope.get("server")
    if not (isinstance(server, (tuple, list)) and len(server) == 2
            and isinstance(server[0], str)):
        return _refused("unreadable_request", _UNREADABLE)
    try:
        headers = _header_pairs(scope.get("headers"))
    except (TypeError, ValueError):
        return _refused("unreadable_request", _UNREADABLE)

    if not server_settings.is_loopback_ip(server[0]):
        return _refused("not_loopback", _NOT_LOOPBACK)

    present = [name for name in FORWARDING_HEADERS if _values(headers, name)]
    if present:
        return _refused("forwarding_header", _forwarded(present[0]))

    hosts = _values(headers, "host")
    host = hosts[0].strip() if len(hosts) == 1 else None
    match = _HOST.match(host) if host is not None else None
    if (match is None or match.group(1).lower() not in LOOPBACK_HOST_NAMES
            or (match.group(2) is not None and int(match.group(2)) > 65535)):
        return _refused("host_not_loopback", _HOST_NOT_LOOPBACK)

    origins = _values(headers, "origin")
    if origins:
        allowed = {f"http://{host.lower()}", f"https://{host.lower()}"}
        if len(origins) != 1 or origins[0].strip().lower() not in allowed:
            return _refused("origin_mismatch", _ORIGIN_MISMATCH)

    sites = _values(headers, "sec-fetch-site")
    if sites and (len(sites) != 1 or sites[0].strip().lower() not in _OWN_SITE):
        return _refused("cross_site", _CROSS_SITE)
    return ENABLED


__all__ = ["CONDITIONS", "ENABLED", "FORWARDING_HEADERS", "LOOPBACK_HOST_NAMES", "NOTHING_DONE",
           "REF_MARK", "REFUSAL_KEY", "OperatorAccess", "Reason", "check_operator_access",
           "reason_parts"]
